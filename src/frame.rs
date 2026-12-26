//! Decoding of a single frame, from its header to blended samples.

use crate::bits::BitReader;
use crate::color::{ColorEncoding, ColorSpace, XybConverter};
use crate::error::{invalid, Error, Result};
use crate::headers::{
    parse_toc, BitDepth, ColorTransform, FrameDims, FrameHeader, FrameKind, ImageHeader, Size,
    FLAG_NOISE, FLAG_PATCHES, FLAG_SKIP_LF_SMOOTHING, FLAG_SPLINES, FLAG_USE_LF_FRAME,
};
use crate::memory::{Buffer, Charge, Memory};
use crate::modular::{self, Channel, Tree};
use crate::par;
use crate::render::blend::{blend_row, row_cost, Blend, Buffers};
use crate::render::filter::{self, SigmaMap};
use crate::render::noise::Noise;
use crate::render::patches::Patches;
use crate::render::splines::Splines;
use crate::render::upsample::upsample;
use crate::render::Plane;
use crate::vardct::{self, ColorCorrelation, GroupDecoder, HfGlobal, LfGroup, LfImage};
use std::sync::{Arc, Mutex};

/// A frame that later frames can refer to: three colour planes, then the extra channels.
#[derive(Clone, Debug)]
pub(crate) struct Reference {
    pub(crate) planes: Arc<Vec<Plane>>,
    /// Whether the colours are still in the internal colour space.
    pub(crate) before_transform: bool,
}

/// What is the same for all frames.
pub(crate) struct Context<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) header: &'a ImageHeader,
    /// Colour encoding of the output.
    pub(crate) target: ColorEncoding,
    pub(crate) threads: usize,
    /// Largest number of samples in a frame.
    pub(crate) max_samples: usize,
    pub(crate) memory: &'a Memory,
}

/// What frames leave behind for later ones.
#[derive(Default)]
pub(crate) struct State {
    references: [Option<Reference>; 4],
    lf_frames: [Option<Arc<Vec<Plane>>>; 4],
    visible_index: u32,
    hidden_index: u32,
}

/// Position of a frame in the file.
pub(crate) struct Located {
    pub(crate) header: FrameHeader,
    dims: FrameDims,
    sections: Buffer<(usize, usize)>,
    /// Where the next frame starts.
    pub(crate) end: usize,
}

impl Context<'_> {
    /// Reads the header of the frame that starts at byte `start`.
    pub(crate) fn locate(&self, start: usize, preview: Option<Size>) -> Result<Located> {
        self.memory.explain(self.read_header(start, preview))
    }

    fn read_header(&self, start: usize, preview: Option<Size>) -> Result<Located> {
        let data = self.data.get(start..).unwrap_or(&[]);
        let mut br = BitReader::new(data);
        let size = preview.unwrap_or(self.header.size);
        let header = FrameHeader::parse(&mut br, self.header, size, preview.is_some())?;
        let dims = FrameDims::new(&header);
        let channels = 3 + self.header.extra_channels.len();
        let samples =
            |size: Size| size.width.checked_mul(size.height).and_then(|n| n.checked_mul(channels));
        for size in [dims.full, size] {
            if samples(size).map_or(true, |n| n > self.max_samples) {
                return Err(Error::TooLarge);
            }
        }
        let (groups, lf_groups) = (dims.num_groups(), dims.num_lf_groups());
        let passes = header.passes.count;
        let entries = if groups == 1 && passes == 1 { 1 } else { 2 + lf_groups + groups * passes };
        let mut sections = parse_toc(&mut br, entries, self.memory)?;
        let start = start + br.bit_pos() / 8;
        let mut end = start;
        for (offset, size) in &mut sections {
            *offset = offset.saturating_add(start);
            end = end.max(offset.saturating_add(*size));
        }
        Ok(Located { header, dims, sections, end })
    }

    /// Decodes a frame. Returns `None` if it is not meant to be shown.
    pub(crate) fn decode(
        &self,
        located: &Located,
        state: &mut State,
        preview: Option<Size>,
    ) -> Result<Option<Arc<Vec<Plane>>>> {
        let header = &located.header;
        let shown = header.is_visible_kind() && (header.last || header.duration > 0);
        if shown && preview.is_none() {
            state.visible_index = state.visible_index.wrapping_add(1);
            state.hidden_index = 0;
        } else {
            state.hidden_index = state.hidden_index.wrapping_add(1);
        }
        let decode = |threads| {
            let dims = &located.dims;
            let mut decoder =
                FrameDecoder { context: self, header, dims, state, threads, global: None };
            self.memory.explain(decoder.decode(&located.sections))
        };
        let mut planes = match decode(self.threads) {
            // How much memory several threads need depends on chance. One thread needs the least.
            Err(Error::TooLarge) if self.threads > 1 => decode(1)?,
            result => result?,
        };

        if header.kind == FrameKind::LowFrequency {
            planes.truncate(3);
            state.lf_frames[header.lf_level as usize - 1] = Some(Arc::new(planes));
            return Ok(None);
        }
        let mut planes = Arc::new(planes);
        if header.can_be_referenced() && header.save_before_transform {
            let reference = Reference { planes: planes.clone(), before_transform: true };
            state.references[header.save_as_reference] = Some(reference);
            if !shown {
                return Ok(None);
            }
        }
        if Arc::get_mut(&mut planes).is_none() {
            planes = Arc::new(copy_planes(&planes, self.memory)?);
        }
        if let Some(planes) = Arc::get_mut(&mut planes) {
            self.transform_colors(header, planes)?;
        }
        let image_size = preview.unwrap_or(self.header.size);
        if header.needs_blending() {
            planes = Arc::new(self.blend(header, &planes, state, image_size)?);
        }
        if header.can_be_referenced() && !header.save_before_transform {
            let reference = Reference { planes: planes.clone(), before_transform: false };
            state.references[header.save_as_reference] = Some(reference);
        }
        if !shown {
            return Ok(None);
        }
        if (planes[0].w, planes[0].h) != (image_size.width, image_size.height) {
            return invalid("frame size");
        }
        Ok(Some(planes))
    }

    /// Converts from the internal colour space to that of the output.
    fn transform_colors(&self, header: &FrameHeader, planes: &mut [Plane]) -> Result<()> {
        let Some(colors) = planes.first_chunk_mut::<3>() else { return Ok(()) };
        let w = colors[0].w.max(1);
        match header.transform {
            ColorTransform::None => {}
            ColorTransform::YCbCr => {
                par::for_each(self.threads, crate::render::tasks3(colors), |(_, [cb, y, cr])| {
                    for ((cb, y), cr) in cb.iter_mut().zip(y).zip(cr) {
                        let luma = *y + 128.0 / 255.0;
                        let (blue, red) = (*cb, *cr);
                        *cb = luma + 1.402 * red;
                        *y = luma - 0.114 * 1.772 / 0.587 * blue - 0.299 * 1.402 / 0.587 * red;
                        *cr = luma + 1.772 * blue;
                    }
                });
            }
            ColorTransform::Xyb if self.target.space == ColorSpace::Xyb => {}
            ColorTransform::Xyb => {
                let converter = XybConverter::new(
                    &self.header.opsin,
                    &self.target,
                    self.header.tone_mapping.intensity_target,
                )?;
                par::for_each(self.threads, crate::render::tasks3(colors), |(_, [x, y, b])| {
                    let rows = x.chunks_mut(w).zip(y.chunks_mut(w)).zip(b.chunks_mut(w));
                    for ((x, y), b) in rows {
                        converter.convert_row(x, y, b);
                    }
                });
            }
        }
        Ok(())
    }

    /// Draws a frame on top of earlier ones. The result has the size of the image.
    fn blend(
        &self,
        header: &FrameHeader,
        planes: &[Plane],
        state: &State,
        size: Size,
    ) -> Result<Vec<Plane>> {
        let (w, h) = (size.width, size.height);
        let background = |c: usize, source: usize| match &state.references[source] {
            None => Plane::zeros(w, h, self.memory),
            Some(reference) if reference.before_transform && self.header.xyb_encoded => {
                invalid("blending with a frame in another colour space")
            }
            Some(reference) => {
                let plane = &reference.planes[c];
                if plane.w < w || plane.h < h {
                    return invalid("background is too small");
                }
                let mut plane = plane.copy(self.memory)?;
                plane.crop(w, h);
                Ok(plane)
            }
        };
        let mut canvas = Vec::with_capacity(planes.len());
        for c in 0..3 {
            canvas.push(background(c, header.blending.source)?);
        }
        for (i, info) in header.extra_blending.iter().enumerate() {
            canvas.push(background(3 + i, info.source)?);
        }
        let color = Blend::from(&header.blending);
        let extra: Vec<Blend> = header.extra_blending.iter().map(Blend::from).collect();
        // The part of the frame that is inside of the image
        let clip = |origin: i32, side: usize, limit: usize| {
            let origin = i64::from(origin);
            let start = origin.clamp(0, limit as i64);
            let end = (origin + side as i64).clamp(0, limit as i64);
            (start as usize, (start - origin) as usize, (end - start).max(0) as usize)
        };
        let (x, source_x, width) = clip(header.x0, planes[0].w, w);
        let (y, source_y, height) = clip(header.y0, planes[0].h, h);
        if width == 0 {
            return Ok(canvas);
        }
        let mut buffers = Buffers::default();
        let _charge = self.memory.charge(row_cost(planes.len(), width))?;
        for row in 0..height {
            let mut old: Vec<&mut [f32]> =
                canvas.iter_mut().map(|plane| &mut plane.row_mut(y + row)[x..][..width]).collect();
            let new: Vec<&[f32]> = planes
                .iter()
                .map(|plane| &plane.row(source_y + row)[source_x..][..width])
                .collect();
            let channels = &self.header.extra_channels;
            blend_row(&mut old, &new, color, &extra, channels, &mut buffers);
        }
        Ok(canvas)
    }
}

/// What the first section of a frame contains.
struct Global {
    patches: Option<Patches>,
    splines: Option<Splines>,
    noise: Option<Noise>,
    /// Quantisation steps of the low frequencies.
    lf_factors: [f32; 3],
    vardct: Option<vardct::Global>,
    tree: Option<Tree>,
    image: modular::Image,
    modular_header: modular::GroupHeader,
    sigma: Option<SigmaMap>,
}

struct FrameDecoder<'a> {
    context: &'a Context<'a>,
    header: &'a FrameHeader,
    dims: &'a FrameDims,
    state: &'a State,
    threads: usize,
    global: Option<Global>,
}

/// Position, size and shifts of a channel that is decoded in groups.
#[derive(Clone, Copy)]
struct ChannelShape {
    w: usize,
    h: usize,
    hshift: i32,
    vshift: i32,
}

/// The channels that did not fit into the first section.
struct GroupedChannels<'a> {
    shapes: Vec<ChannelShape>,
    channels: Mutex<&'a mut [Channel]>,
    tree: Option<&'a Tree>,
    memory: &'a Memory,
}

impl<'a> GroupedChannels<'a> {
    fn new(
        image: &'a mut modular::Image,
        tree: Option<&'a Tree>,
        group_dim: usize,
        memory: &'a Memory,
    ) -> Self {
        let channels = &mut image.channels[..];
        let first = (image.meta..channels.len())
            .find(|&i| channels[i].w.max(channels[i].h) > group_dim)
            .unwrap_or(channels.len());
        let channels = &mut channels[first..];
        let shapes = channels
            .iter()
            .map(|c| ChannelShape { w: c.w, h: c.h, hshift: c.hshift, vshift: c.vshift })
            .collect();
        GroupedChannels { shapes, channels: Mutex::new(channels), tree, memory }
    }

    /// Decodes the part of the channels in the square with the given position and size, for
    /// channels with a shift in the given range.
    fn decode(
        &self,
        br: &mut BitReader,
        stream: usize,
        (x, y): (usize, usize),
        side: usize,
        (min_shift, max_shift): (i32, i32),
        bit_depth: u32,
    ) -> Result<()> {
        let mut places = Vec::new();
        let mut channels = Vec::new();
        for (i, shape) in self.shapes.iter().enumerate() {
            if !(min_shift..=max_shift).contains(&shape.hshift.min(shape.vshift)) {
                continue;
            }
            let (Ok(hshift), Ok(vshift)) =
                (u32::try_from(shape.hshift), u32::try_from(shape.vshift))
            else {
                return invalid("channel shift");
            };
            let down = |value: usize, shift: u32| value.checked_shr(shift).unwrap_or(0);
            let (x, y) = (down(x, hshift), down(y, vshift));
            let w = down(side, hshift).min(shape.w.saturating_sub(x));
            let h = down(side, vshift).min(shape.h.saturating_sub(y));
            if w == 0 || h == 0 {
                continue;
            }
            places.push((i, x, y));
            channels.push(Channel::new(w, h, shape.hshift, shape.vshift));
        }
        let mut image = modular::Image::new(channels, bit_depth, self.memory)?;
        modular::decode(br, &mut image, stream, usize::MAX, self.tree)?
            .undo_transforms(&mut image, 1)?;
        if image.channels.len() != places.len() {
            return invalid("number of channels");
        }
        let Ok(mut out) = self.channels.lock() else { return invalid("channels") };
        for (channel, (i, x, y)) in image.channels.iter().zip(places) {
            let target = &mut out[i];
            for row in 0..channel.h {
                let start = (y + row) * target.w + x;
                target.data[start..start + channel.w].copy_from_slice(channel.row(row));
            }
        }
        Ok(())
    }
}

impl FrameDecoder<'_> {
    /// Returns the finished planes, still in the internal colour space.
    fn decode(&mut self, sections: &[(usize, usize)]) -> Result<Vec<Plane>> {
        let mut planes = self.decode_samples(sections)?;
        self.render(&mut planes)?;
        Ok(planes)
    }

    fn image_bits(&self) -> u32 {
        self.context.header.bit_depth.bits
    }

    fn parse_global(&self, br: &mut BitReader) -> Result<Global> {
        let (header, dims) = (self.header, self.dims);
        let memory = self.context.memory;
        let extra_channels = self.context.header.extra_channels.len();
        let xyb = header.transform == ColorTransform::Xyb;
        let mut patches = None;
        if header.has_flag(FLAG_PATCHES) {
            let size = (dims.blocks.width * 8, dims.blocks.height * 8);
            let parsed = Patches::parse(br, size, extra_channels, &self.state.references, memory)?;
            if header.upsampling != 1
                && header.extra_upsampling.iter().any(|&up| up != header.upsampling)
            {
                return invalid("patches with extra channels of another size");
            }
            patches = Some(parsed);
        }
        let splines = if header.has_flag(FLAG_SPLINES) {
            Some(Splines::parse(br, dims.size.width * dims.size.height, memory)?)
        } else {
            None
        };
        let noise = header.has_flag(FLAG_NOISE).then(|| Noise::parse(br));
        let mut lf_factors = [1.0 / 4096.0, 1.0 / 512.0, 1.0 / 256.0];
        if !br.bool() {
            for factor in &mut lf_factors {
                *factor = br.f16()? / 128.0;
                if *factor < 1e-8 {
                    return invalid("low frequency quantisation");
                }
            }
        }
        let vardct = if header.modular {
            None
        } else {
            // The colour correlation has the same default for all colour transforms.
            Some(vardct::Global::parse(br, lf_factors, memory)?)
        };
        br.check()?;

        let image_header = self.context.header;
        let gray = image_header.color.space == ColorSpace::Gray
            && header.transform == ColorTransform::None;
        let color_channels = if gray { 1 } else { 3 };
        let tree = if br.bool() {
            let pixels = dims.size.width * dims.size.height;
            let max_nodes = 1024 + pixels * (color_channels + extra_channels) / 16;
            Some(Tree::parse(br, max_nodes, memory)?)
        } else {
            None
        };
        let mut channels = Vec::new();
        if header.modular {
            if !xyb && self.image_bits() > 31 && !image_header.bit_depth.is_float() {
                return Err(Error::Unsupported("integers with 32 bits"));
            }
            for (hshift, vshift) in header.chroma_shift.into_iter().take(color_channels) {
                channels.push(Channel::new(
                    dims.size.width.div_ceil(1 << hshift),
                    dims.size.height.div_ceil(1 << vshift),
                    hshift as i32,
                    vshift as i32,
                ));
            }
        }
        for &up in &header.extra_upsampling {
            let size = dims.full.div_ceil(up as usize);
            let shift = up.trailing_zeros() as i32 - header.upsampling.trailing_zeros() as i32;
            channels.push(Channel::new(size.width, size.height, shift, shift));
        }
        let mut image = modular::Image::new(channels, self.image_bits(), memory)?;
        let modular_header = modular::decode(br, &mut image, 0, dims.group_dim, tree.as_ref())?;
        Ok(Global {
            patches,
            splines,
            noise,
            lf_factors,
            vardct,
            tree,
            image,
            modular_header,
            sigma: None,
        })
    }

    /// Decodes all sections. Returns the colour planes and the extra channels before filtering.
    fn decode_samples(&mut self, sections: &[(usize, usize)]) -> Result<Vec<Plane>> {
        let (header, dims) = (self.header, self.dims);
        let (threads, memory) = (self.threads, self.context.memory);
        let section = |i: usize| {
            let (start, size) = sections[i];
            self.context.data.get(start..start + size).map(BitReader::new).ok_or(Error::Truncated)
        };
        let single = sections.len() == 1;
        let mut first = section(0)?;
        let mut global = self.parse_global(&mut first)?;
        let (num_groups, num_lf_groups) = (dims.num_groups(), dims.num_lf_groups());
        let bits = self.image_bits();

        // Low frequencies and information about blocks
        let grouped =
            GroupedChannels::new(&mut global.image, global.tree.as_ref(), dims.group_dim, memory);
        let decode_lf_group = |br: &mut BitReader, i: usize| -> Result<Option<LfGroup>> {
            let mut group = match &global.vardct {
                Some(vardct) => Some(LfGroup::parse_lf(
                    br,
                    i,
                    header,
                    dims,
                    vardct,
                    global.tree.as_ref(),
                    !header.has_flag(FLAG_USE_LF_FRAME),
                    memory,
                )?),
                None => None,
            };
            let side = dims.group_dim * 8;
            let position = (i % dims.lf_groups.width * side, i / dims.lf_groups.width * side);
            let stream = 1 + num_lf_groups + i;
            grouped.decode(br, stream, position, side, (3, 1000), bits)?;
            if let Some(group) = &mut group {
                let stream = 1 + 2 * num_lf_groups + i;
                group.parse_metadata(br, stream, header, global.tree.as_ref(), memory)?;
            }
            br.check()?;
            Ok(group)
        };
        // The groups move through several lists.
        let _lf_groups = memory.list::<[LfGroup; 4]>(num_lf_groups)?;
        let lf_groups: Vec<Option<LfGroup>> = if single {
            vec![decode_lf_group(&mut first, 0)?]
        } else {
            par::map(threads, num_lf_groups, |i| decode_lf_group(&mut section(1 + i)?, i))
                .into_iter()
                .collect::<Result<_>>()?
        };
        let mut lf_groups: Vec<LfGroup> = lf_groups.into_iter().flatten().collect();

        let mut lf = LfImage::default();
        let mut hf = None;
        if let Some(vardct) = &global.vardct {
            if header.has_flag(FLAG_USE_LF_FRAME) {
                let Some(frame) =
                    self.state.lf_frames.get(header.lf_level as usize).and_then(Option::as_ref)
                else {
                    return invalid("low frequency frame is missing");
                };
                let size = (dims.blocks.width, dims.blocks.height);
                if frame.iter().any(|plane| (plane.w, plane.h) != size) {
                    return invalid("size of the low frequency frame");
                }
                for (out, plane) in lf.planes.iter_mut().zip(&**frame) {
                    *out = plane.data.copy(memory)?;
                }
                lf.widths = [size.0; 3];
            } else {
                lf = LfImage::new(header, dims, memory)?;
                for group in &mut lf_groups {
                    group.store_lf(vardct, header, &mut lf);
                }
                if !header.has_flag(FLAG_SKIP_LF_SMOOTHING) {
                    lf.smooth(vardct, header.chroma_shift != [(0, 0); 3], memory)?;
                }
            }
            let used = lf_groups.iter().fold(0, |used, group| used | group.used_strategies());
            let mut separate;
            let br = if single {
                &mut first
            } else {
                separate = section(1 + num_lf_groups)?;
                &mut separate
            };
            let tree = global.tree.as_ref();
            hf = Some(HfGlobal::parse(br, header, dims, vardct, tree, used, memory)?);
        }

        // High frequencies
        let shifts = header.chroma_shift;
        let mut planes = <[Plane; 3]>::default();
        if !header.modular {
            for (plane, (x, y)) in planes.iter_mut().zip(shifts) {
                let (w, h) = ((dims.blocks.width * 8) >> x, (dims.blocks.height * 8) >> y);
                *plane = Plane::zeros(w, h, memory)?;
            }
        }
        let decode_group = |readers: &mut [BitReader],
                            i: usize,
                            mut targets: [Vec<&mut [f32]>; 3]| {
            let (gx, gy) = (i % dims.groups.width, i / dims.groups.width);
            if let (Some(vardct), Some(hf)) = (&global.vardct, &hf) {
                let decoder = GroupDecoder {
                    header,
                    global: vardct,
                    hf,
                    lf: &lf,
                    quant_biases: self.context.header.opsin.quant_biases,
                    memory,
                };
                let lf_group = &lf_groups[gy / 8 * dims.lf_groups.width + gx / 8];
                decoder.decode(readers, gx * 32, gy * 32, lf_group, &mut targets)?;
            }
            let position = (gx * dims.group_dim, gy * dims.group_dim);
            for (pass, br) in readers.iter_mut().enumerate() {
                let stream = 1 + 3 * num_lf_groups + vardct::QUANT_TABLES + num_groups * pass + i;
                let bracket = header.passes.shift_bracket(pass);
                grouped.decode(br, stream, position, dims.group_dim, bracket, bits)?;
                br.check()?;
            }
            Ok(())
        };
        let (targets, _targets) =
            split_into_groups(&mut planes, num_groups, dims.groups.width, shifts, memory)?;
        if single {
            let mut readers = [first];
            for (i, targets) in targets.into_iter().enumerate() {
                decode_group(&mut readers, i, targets)?;
            }
        } else {
            let tasks: Vec<_> = targets.into_iter().enumerate().collect();
            par::try_for_each(threads, tasks, |(i, targets)| {
                let mut readers = (0..header.passes.count)
                    .map(|pass| section(2 + num_lf_groups + pass * num_groups + i))
                    .collect::<Result<Vec<_>>>()?;
                decode_group(&mut readers, i, targets)
            })?;
        }

        global.modular_header.undo_transforms(&mut global.image, threads)?;
        let mut channels = std::mem::take(&mut global.image.channels);
        let color_channels = channels.len() - header.extra_upsampling.len();
        let extra = channels.split_off(color_channels);
        let mut out: Vec<Plane>;
        if header.modular {
            out = self.modular_colors(channels, global.lf_factors)?;
        } else {
            out = planes.into();
            for (plane, (x, y)) in out.iter_mut().zip(shifts) {
                plane.crop(dims.size.width.div_ceil(1 << x), dims.size.height.div_ceil(1 << y));
            }
        }
        for (channel, info) in extra.into_iter().zip(&self.context.header.extra_channels) {
            out.push(to_plane(channel, info.bit_depth, memory)?);
        }

        if header.filter.epf_iterations > 0 {
            let width = dims.blocks.width;
            let mut values = memory.zeros(width * dims.blocks.height)?;
            values.fill(-1.171_572_9 / header.filter.epf_sigma_for_modular);
            if let Some(vardct) = &global.vardct {
                for group in &lf_groups {
                    group.store_sigma(&header.filter, vardct, &mut values, width);
                }
            }
            global.sigma = Some(SigmaMap { values, width });
        }
        self.global = Some(global);
        Ok(out)
    }

    /// Converts the colour channels of a frame in Modular mode.
    fn modular_colors(&self, channels: Vec<Channel>, factors: [f32; 3]) -> Result<Vec<Plane>> {
        let memory = self.context.memory;
        if self.header.transform == ColorTransform::Xyb {
            let [y, x, b] = &channels[..] else { return invalid("number of colour channels") };
            if y.data.len() != b.data.len() {
                return invalid("colour channels of different sizes");
            }
            let scale = |channel: &Channel, factor: f32| -> Result<Plane> {
                let data = memory.collect(channel.data.iter().map(|&v| v as f32 * factor))?;
                Ok(Plane { w: channel.w, h: channel.h, data })
            };
            let mut blue = scale(b, 1.0)?;
            for ((out, &b), &y) in blue.data.iter_mut().zip(&b.data).zip(&y.data) {
                *out = b.wrapping_add(y) as f32 * factors[2];
            }
            return Ok(vec![scale(x, factors[0])?, scale(y, factors[1])?, blue]);
        }
        let depth = self.context.header.bit_depth;
        let to_plane = |channel| to_plane(channel, depth, memory);
        let mut planes = channels.into_iter().map(to_plane).collect::<Result<Vec<_>>>()?;
        if planes.len() == 1 {
            planes.push(planes[0].copy(memory)?);
            planes.push(planes[0].copy(memory)?);
        }
        Ok(planes)
    }

    /// Applies filters and everything else that happens in the internal colour space.
    fn render(&mut self, planes: &mut Vec<Plane>) -> Result<()> {
        let (header, dims) = (self.header, self.dims);
        let (threads, memory) = (self.threads, self.context.memory);
        let Some(global) = &self.global else { return Ok(()) };
        let mut extra = planes.split_off(3);
        for (plane, (x, y)) in planes.iter_mut().zip(header.chroma_shift) {
            if x != 0 {
                *plane = filter::upsample_horizontal(plane, dims.size.width, memory)?;
            }
            if y != 0 {
                *plane = filter::upsample_vertical(plane, dims.size.height, memory)?;
            }
        }
        let Some(colors) = planes.first_chunk_mut::<3>() else { return Ok(()) };
        if colors.iter().any(|p| (p.w, p.h) != (dims.size.width, dims.size.height)) {
            return invalid("size of a colour channel");
        }
        if let Some(weights) = &header.filter.gaborish {
            filter::gaborish(colors, weights, threads, memory)?;
        }
        if let Some(sigma) = &global.sigma {
            filter::edge_preserving(colors, &header.filter, sigma, threads, memory)?;
        }

        let factor = header.upsampling;
        let weights = &self.context.header.upsampling;
        let full = (dims.full.width, dims.full.height);
        let late = factor != 1 && header.extra_upsampling.iter().all(|&up| up == factor);
        if !late {
            for (plane, &up) in extra.iter_mut().zip(&header.extra_upsampling) {
                if up != 1 {
                    *plane = upsample(plane, up as usize, weights, full, threads, memory)?;
                }
            }
        }
        planes.append(&mut extra);
        if let Some(patches) = &global.patches {
            let channels = &self.context.header.extra_channels;
            patches.draw(planes, channels, &self.state.references, memory)?;
        }
        let correlation =
            global.vardct.as_ref().map_or(ColorCorrelation::DEFAULT, |g| g.correlation.clone());
        if let (Some(splines), Some(colors)) = (&global.splines, planes.first_chunk_mut::<3>()) {
            splines.draw(colors, &correlation, full.0 * full.1, threads, memory)?;
        }
        if factor != 1 {
            let count = if late { planes.len() } else { 3 };
            for plane in &mut planes[..count] {
                *plane = upsample(plane, factor as usize, weights, full, threads, memory)?;
            }
        }
        if let (Some(noise), Some(colors)) = (&global.noise, planes.first_chunk_mut::<3>()) {
            let frame = (self.state.visible_index, self.state.hidden_index);
            noise.add(colors, dims.group_dim, frame, &correlation, threads, memory)?;
        }
        Ok(())
    }
}

/// The rows of a group in each of the three planes.
type GroupRows<'a> = [Vec<&'a mut [f32]>; 3];

/// Splits the planes into the rows of each group. The lists use the memory of the charge.
fn split_into_groups<'a>(
    planes: &'a mut [Plane; 3],
    count: usize,
    columns: usize,
    shifts: [(u32, u32); 3],
    memory: &Memory,
) -> Result<(Vec<GroupRows<'a>>, Charge)> {
    // The caller makes another list.
    let mut charge = memory.list::<[(usize, GroupRows); 2]>(count)?;
    let mut groups: Vec<GroupRows> = (0..count).map(|_| Default::default()).collect();
    for (c, (plane, (shift_x, shift_y))) in planes.iter_mut().zip(shifts).enumerate() {
        if plane.w == 0 {
            continue;
        }
        let (w, h) = (256 >> shift_x, 256 >> shift_y);
        charge.grow(plane.w.div_ceil(w) * plane.h * size_of::<&mut [f32]>())?;
        for (i, group) in groups.iter_mut().enumerate() {
            let rows = plane.h.saturating_sub(i / columns * h).min(h);
            group[c].reserve_exact(rows);
        }
        for (y, row) in plane.data.chunks_exact_mut(plane.w).enumerate() {
            let first = y / h * columns;
            for (x, piece) in row.chunks_mut(w).enumerate() {
                if let Some(group) = groups.get_mut(first + x) {
                    group[c].push(piece);
                }
            }
        }
    }
    Ok((groups, charge))
}

fn copy_planes(planes: &[Plane], memory: &Memory) -> Result<Vec<Plane>> {
    planes.iter().map(|plane| plane.copy(memory)).collect()
}

/// Converts integers to the sample values they stand for.
fn to_plane(channel: Channel, depth: BitDepth, memory: &Memory) -> Result<Plane> {
    let samples = channel.data.iter();
    let data = if depth.is_float() {
        memory.collect(samples.map(|&bits| int_to_float(bits as u32, depth)))?
    } else {
        let factor = 1.0 / ((1u64 << depth.bits) - 1) as f64;
        if depth.bits < 23 {
            let factor = factor as f32;
            memory.collect(samples.map(|&v| v as f32 * factor))?
        } else {
            memory.collect(samples.map(|&v| (f64::from(v) * factor) as f32))?
        }
    };
    Ok(Plane { w: channel.w, h: channel.h, data })
}

/// Expands a floating point number with fewer bits.
fn int_to_float(bits: u32, depth: BitDepth) -> f32 {
    if depth.bits == 32 {
        return f32::from_bits(bits);
    }
    let mantissa_bits = depth.bits - depth.exponent_bits - 1;
    let negative = bits >> (depth.bits - 1) & 1 != 0;
    let exponent = bits >> mantissa_bits & ((1 << depth.exponent_bits) - 1);
    let mantissa = bits & ((1 << mantissa_bits) - 1);
    let bias = (1 << (depth.exponent_bits - 1)) - 1;
    let fraction = f64::from(mantissa) / f64::from(1u32 << mantissa_bits);
    let magnitude = if exponent == (1 << depth.exponent_bits) - 1 {
        f32::from_bits(0xFF << 23 | mantissa << (23 - mantissa_bits))
    } else if exponent == 0 {
        (fraction * 2f64.powi(1 - bias)) as f32
    } else {
        ((1.0 + fraction) * 2f64.powi(exponent as i32 - bias)) as f32
    };
    if negative {
        -magnitude
    } else {
        magnitude
    }
}
