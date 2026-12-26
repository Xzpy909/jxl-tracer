//! The VarDCT mode: blocks of various sizes, transformed and quantised.

pub(crate) mod dct;
pub(crate) mod quant;
pub(crate) mod strategy;

use crate::bits::{ceil_log2, unpack_signed, BitReader, Dist};
use crate::entropy::{
    parse_context_map, read_permutation, Code, Reader, PERMUTATION_CONTEXTS, PERMUTATION_COST,
};
use crate::error::{invalid, Error, Result};
use crate::headers::{FrameDims, FrameHeader, LoopFilter};
use crate::memory::{Buffer, Charge, Memory};
use crate::modular::{self, Channel, Image, Tree};
use crate::tables::{COEFF_FREQ_CONTEXT, COEFF_NUM_NONZERO_CONTEXT, DEFAULT_BLOCK_CTX_MAP};
use dct::{Scratch, Target, MAX_BLOCK};
use quant::QuantTables;
use std::borrow::Cow;
use strategy::{natural_order, Strategy, ORDERS};
use Dist::{Bits, Val};

pub(crate) const QUANT_TABLES: usize = quant::TABLES;
/// Side of a group in blocks.
pub(crate) const GROUP: usize = 32;
/// Contexts for the number of nonzero coefficients, for each block context.
pub(crate) const NONZERO_CONTEXTS: usize = 37;
/// Contexts for coefficients, for each block context.
pub(crate) const COEFF_CONTEXTS: usize = 458;
/// Marks blocks that are covered by a transform which starts elsewhere.
const COVERED: u8 = 0x80;
const UNSET: u8 = 0xFF;

/// How the contexts of a block depend on its position and quantisation.
struct BlockContexts {
    lf_thresholds: [Vec<i32>; 3],
    quant_thresholds: Vec<u32>,
    map: Buffer<u8>,
    count: usize,
}

impl BlockContexts {
    fn parse(br: &mut BitReader, memory: &Memory) -> Result<Self> {
        if br.bool() {
            return Ok(BlockContexts {
                lf_thresholds: Default::default(),
                quant_thresholds: Vec::new(),
                map: DEFAULT_BLOCK_CTX_MAP.to_vec().into(),
                count: 15,
            });
        }
        let lf_thresholds = std::array::from_fn(|_| {
            let count = br.read(4);
            let dist = [Bits(4, 0), Bits(8, 16), Bits(16, 272), Bits(32, 65808)];
            (0..count).map(|_| unpack_signed(br.u32(dist))).collect::<Vec<i32>>()
        });
        let count = br.read(4);
        let dist = [Bits(2, 0), Bits(3, 4), Bits(5, 12), Bits(8, 44)];
        let quant_thresholds: Vec<u32> = (0..count).map(|_| br.u32(dist) + 1).collect();
        let lf_contexts: usize = lf_thresholds.iter().map(|t| t.len() + 1).product();
        let combinations = lf_contexts * (quant_thresholds.len() + 1);
        if combinations > 64 {
            return invalid("too many block contexts");
        }
        let (map, count) = parse_context_map(br, 3 * ORDERS * combinations, memory)?;
        if count > 16 {
            return invalid("too many block contexts");
        }
        Ok(BlockContexts { lf_thresholds, quant_thresholds, map, count })
    }

    fn lf_contexts(&self) -> usize {
        self.lf_thresholds.iter().map(|t| t.len() + 1).product()
    }

    /// Number of contexts for the coefficients of a frame.
    fn total(&self) -> usize {
        self.count * (NONZERO_CONTEXTS + COEFF_CONTEXTS)
    }

    fn get(&self, lf_index: u8, quant: u16, order: usize, c: usize) -> usize {
        let quant_index = self.quant_thresholds.iter().filter(|&&t| u32::from(quant) > t).count();
        let c = [1, 0, 2][c];
        let index = (c * ORDERS + order) * (self.quant_thresholds.len() + 1) + quant_index;
        usize::from(self.map[index * self.lf_contexts() + lf_index as usize])
    }
}

/// How the X and B channels are predicted from Y.
#[derive(Clone, Debug)]
pub(crate) struct ColorCorrelation {
    scale: f32,
    base_x: f32,
    base_b: f32,
    lf_x: i32,
    lf_b: i32,
}

impl ColorCorrelation {
    pub(crate) const DEFAULT: Self =
        ColorCorrelation { scale: 1.0 / 84.0, base_x: 0.0, base_b: 1.0, lf_x: 0, lf_b: 0 };

    fn parse(br: &mut BitReader) -> Result<Self> {
        if br.bool() {
            return Ok(Self::DEFAULT);
        }
        let factor = br.u32([Val(84), Val(256), Bits(8, 2), Bits(16, 258)]);
        let (base_x, base_b) = (br.f16()?, br.f16()?);
        if base_x.abs() > 4.0 || base_b.abs() > 4.0 {
            return invalid("colour correlation");
        }
        let lf_x = br.read(8) as i32 - 128;
        let lf_b = br.read(8) as i32 - 128;
        Ok(ColorCorrelation { scale: 1.0 / factor as f32, base_x, base_b, lf_x, lf_b })
    }

    pub(crate) fn x_from_y(&self, factor: i32) -> f32 {
        self.base_x + factor as f32 * self.scale
    }

    pub(crate) fn b_from_y(&self, factor: i32) -> f32 {
        self.base_b + factor as f32 * self.scale
    }
}

/// Parameters for a whole VarDCT frame, from the first section.
pub(crate) struct Global {
    /// Reciprocal of the scale that applies to all quantisation.
    inv_scale: f32,
    /// Step size of each low frequency channel.
    lf_steps: [f32; 3],
    contexts: BlockContexts,
    pub(crate) correlation: ColorCorrelation,
}

impl Global {
    pub(crate) fn parse(br: &mut BitReader, lf_factors: [f32; 3], memory: &Memory) -> Result<Self> {
        let scale = br.u32([Bits(11, 1), Bits(11, 2049), Bits(12, 4097), Bits(16, 8193)]);
        let quant_lf = br.u32([Val(16), Bits(5, 1), Bits(8, 1), Bits(16, 1)]);
        let inv_scale = 65536.0 / scale as f32;
        let contexts = BlockContexts::parse(br, memory)?;
        let correlation = ColorCorrelation::parse(br)?;
        br.check()?;
        Ok(Global {
            inv_scale,
            lf_steps: lf_factors.map(|f| f * inv_scale / quant_lf as f32),
            contexts,
            correlation,
        })
    }
}

/// What is known about the blocks of an LF group.
pub(crate) struct LfGroup {
    /// Position and size in blocks.
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    /// The quantised low frequencies of each channel, unless they come from another frame.
    lf: Option<[Channel; 3]>,
    /// Step sizes that go with `lf`.
    lf_scale: f32,
    /// Part of the context that depends on the low frequencies.
    lf_index: Vec<u8>,
    strategy: Vec<u8>,
    quant: Vec<u16>,
    sharpness: Vec<u8>,
    x_from_y: Vec<i8>,
    b_from_y: Vec<i8>,
    /// Accounts for everything but `lf`.
    _charge: Charge,
}

impl LfGroup {
    /// Reads the low frequencies.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn parse_lf(
        br: &mut BitReader,
        index: usize,
        header: &FrameHeader,
        dims: &FrameDims,
        global: &Global,
        tree: Option<&Tree>,
        has_lf: bool,
        memory: &Memory,
    ) -> Result<Self> {
        let side = dims.group_dim;
        let x0 = index % dims.lf_groups.width * side;
        let y0 = index / dims.lf_groups.width * side;
        let w = side.min(dims.blocks.width - x0);
        let h = side.min(dims.blocks.height - y0);
        // The vectors below, and those that `parse_metadata` adds
        let tiles = w.div_ceil(8) * h.div_ceil(8);
        let charge = memory.charge(w * h * (3 + size_of::<u16>()) + 2 * tiles)?;
        let mut group = LfGroup {
            x0,
            y0,
            w,
            h,
            lf: None,
            lf_scale: 1.0,
            lf_index: vec![0; w * h],
            strategy: vec![UNSET; w * h],
            quant: vec![0; w * h],
            sharpness: vec![0; w * h],
            x_from_y: Vec::new(),
            b_from_y: Vec::new(),
            _charge: charge,
        };
        if !has_lf {
            return Ok(group);
        }
        group.lf_scale = 1.0 / (1 << br.read(2)) as f32;
        let shift = header.chroma_shift;
        let channels = [1, 0, 2].map(|c| Channel::new(w >> shift[c].0, h >> shift[c].1, 0, 0));
        let mut image = Image::new(channels.into(), 8, memory)?;
        modular::decode(br, &mut image, 1 + index, usize::MAX, tree)?
            .undo_transforms(&mut image, 1)?;
        let Ok([y, x, b]) = <[Channel; 3]>::try_from(image.channels) else {
            return invalid("low frequency channels");
        };
        let channels = [x, y, b];
        let thresholds = &global.contexts.lf_thresholds;
        if global.contexts.lf_contexts() > 1 {
            let bucket = |c: usize, x: usize, y: usize| {
                let value = channels[c].row(y >> shift[c].1)[x >> shift[c].0];
                thresholds[c].iter().filter(|&&t| value > t).count()
            };
            for (i, out) in group.lf_index.iter_mut().enumerate() {
                let (x, y) = (i % w, i / w);
                let index = bucket(0, x, y) * (thresholds[2].len() + 1) + bucket(2, x, y);
                *out = (index * (thresholds[1].len() + 1) + bucket(1, x, y)) as u8;
            }
        }
        group.lf = Some(channels);
        Ok(group)
    }

    /// Reads which transforms are used where, and how they are quantised.
    pub(crate) fn parse_metadata(
        &mut self,
        br: &mut BitReader,
        stream: usize,
        header: &FrameHeader,
        tree: Option<&Tree>,
        memory: &Memory,
    ) -> Result<()> {
        let (w, h) = (self.w, self.h);
        let count = br.read(ceil_log2(w * h)) as usize + 1;
        let tiles = || Channel::new(w.div_ceil(8), h.div_ceil(8), 3, 3);
        let channels =
            vec![tiles(), tiles(), Channel::new(count, 2, 0, 0), Channel::new(w, h, 0, 0)];
        let mut image = Image::new(channels, 8, memory)?;
        modular::decode(br, &mut image, stream, usize::MAX, tree)?
            .undo_transforms(&mut image, 1)?;
        let [x_from_y, b_from_y, blocks, sharpness] = &image.channels[..] else {
            return invalid("block metadata");
        };
        let factors =
            |c: &Channel| c.data.iter().map(|&v| v.clamp(-128, 127) as i8).collect::<Vec<i8>>();
        self.x_from_y = factors(x_from_y);
        self.b_from_y = factors(b_from_y);
        let subsampled = header.chroma_shift != [(0, 0); 3];
        let mut blocks = blocks.row(0).iter().zip(blocks.row(1));
        for y in 0..h {
            for x in 0..w {
                let at = y * w + x;
                let sharp = sharpness.data[at];
                if !(0..8).contains(&sharp) {
                    return invalid("sharpness");
                }
                self.sharpness[at] = sharp as u8;
                if self.strategy[at] != UNSET {
                    continue;
                }
                let Some((&kind, &quant)) = blocks.next() else {
                    return invalid("too few blocks");
                };
                let Some(strategy) = Strategy::new(kind) else {
                    return invalid("block transform");
                };
                let (bw, bh) = strategy.size();
                if subsampled && bw * bh > 1 {
                    return invalid("large transform with chroma subsampling");
                }
                if x % GROUP + bw > GROUP || y % GROUP + bh > GROUP || x + bw > w || y + bh > h {
                    return invalid("transform crosses the border of its group");
                }
                for row in y..y + bh {
                    let covered = &mut self.strategy[row * w + x..][..bw];
                    if covered.iter().any(|&s| s != UNSET) {
                        return invalid("overlapping transforms");
                    }
                    covered.fill(kind as u8 | COVERED);
                    self.quant[row * w + x..][..bw].fill(1 + quant.clamp(0, 255) as u16);
                }
                self.strategy[at] = kind as u8;
            }
        }
        Ok(())
    }

    /// Adds the transforms that occur to a set of bits.
    pub(crate) fn used_strategies(&self) -> u32 {
        self.strategy.iter().fold(0, |used, &s| used | 1 << (s & !COVERED))
    }

    /// Writes the low frequencies into the planes of the frame.
    pub(crate) fn store_lf(&mut self, global: &Global, header: &FrameHeader, out: &mut LfImage) {
        let Some(channels) = self.lf.take() else { return };
        let steps = global.lf_steps.map(|step| step * self.lf_scale);
        let subsampled = header.chroma_shift != [(0, 0); 3];
        let cfl = [
            global.correlation.x_from_y(global.correlation.lf_x),
            0.0,
            global.correlation.b_from_y(global.correlation.lf_b),
        ];
        for (c, channel) in channels.iter().enumerate() {
            let (shift_x, shift_y) = header.chroma_shift[c];
            for y in 0..channel.h {
                let start = ((self.y0 >> shift_y) + y) * out.widths[c] + (self.x0 >> shift_x);
                let row = &mut out.planes[c][start..][..channel.w];
                for (out, &value) in row.iter_mut().zip(channel.row(y)) {
                    *out = value as f32 * steps[c];
                }
                if !subsampled && c != 1 {
                    for (out, &value) in row.iter_mut().zip(channels[1].row(y)) {
                        *out += value as f32 * steps[1] * cfl[c];
                    }
                }
            }
        }
    }

    /// Writes the reciprocal of the edge preserving filter's strength for each block.
    pub(crate) fn store_sigma(
        &self,
        filter: &LoopFilter,
        global: &Global,
        out: &mut [f32],
        stride: usize,
    ) {
        for y in 0..self.h {
            for x in 0..self.w {
                let at = y * self.w + x;
                let step = global.inv_scale / f32::from(self.quant[at]);
                out[(self.y0 + y) * stride + self.x0 + x] =
                    inverse_sigma(filter, step, self.sharpness[at]);
            }
        }
    }
}

/// The reciprocal of the edge preserving filter's strength for a block; always negative.
pub(crate) fn inverse_sigma(filter: &LoopFilter, step: f32, sharpness: u8) -> f32 {
    const INV_SIGMA: f32 = -1.171_572_9;
    let strength = filter.epf_quant_mul * step / INV_SIGMA;
    1.0 / (strength * filter.epf_sharp_lut[usize::from(sharpness)]).min(-1e-4)
}

/// One sample per block and channel.
#[derive(Default)]
pub(crate) struct LfImage {
    pub(crate) planes: [Buffer<f32>; 3],
    pub(crate) widths: [usize; 3],
}

impl LfImage {
    pub(crate) fn new(header: &FrameHeader, dims: &FrameDims, memory: &Memory) -> Result<Self> {
        let size = |c: usize| {
            let (x, y) = header.chroma_shift[c];
            (dims.blocks.width >> x, dims.blocks.height >> y)
        };
        let plane = |c| memory.zeros(size(c).0 * size(c).1);
        Ok(LfImage {
            planes: [plane(0)?, plane(1)?, plane(2)?],
            widths: [0, 1, 2].map(|c| size(c).0),
        })
    }

    /// Smooths the image where the difference could be due to quantisation.
    pub(crate) fn smooth(
        &mut self,
        global: &Global,
        subsampled: bool,
        memory: &Memory,
    ) -> Result<()> {
        // Two rows of each channel, and one more
        let _charge = memory.list::<[f32; 7]>(self.widths.into_iter().max().unwrap_or(0))?;
        if subsampled {
            for c in 0..3 {
                let width = self.widths[c];
                smooth([&mut self.planes[c]], width, [global.lf_steps[c]]);
            }
        } else {
            let width = self.widths[0];
            smooth(self.planes.each_mut().map(|plane| &mut plane[..]), width, global.lf_steps);
        }
        Ok(())
    }
}

/// Smooths low frequencies where the difference could be due to quantisation.
pub(crate) fn smooth<const N: usize>(planes: [&mut [f32]; N], width: usize, steps: [f32; N]) {
    const SIDE: f32 = 0.203_451_4;
    const CORNER: f32 = 0.033_482_92;
    const CENTRE: f32 = 1.0 - 4.0 * (SIDE + CORNER);
    if width <= 2 || planes[0].len() <= 2 * width {
        return;
    }
    let height = planes[0].len() / width;
    // Copies of the original rows above and at the current position.
    let mut above: [Vec<f32>; N] = std::array::from_fn(|c| planes[c][..width].to_vec());
    let mut smoothed: [Vec<f32>; N] = std::array::from_fn(|_| vec![0.0; width]);
    let mut gaps = vec![0.0f32; width];
    for y in 1..height - 1 {
        gaps.fill(0.5);
        for c in 0..N {
            let centre = &planes[c][y * width..][..width];
            let below = &planes[c][(y + 1) * width..][..width];
            let above = &above[c][..width];
            for x in 1..width - 1 {
                let side = above[x] + below[x] + centre[x - 1] + centre[x + 1];
                let corner = above[x - 1] + above[x + 1] + below[x - 1] + below[x + 1];
                let value = centre[x] * CENTRE + side * SIDE + corner * CORNER;
                smoothed[c][x] = value;
                gaps[x] = gaps[x].max(((centre[x] - value) / steps[c]).abs());
            }
        }
        for c in 0..N {
            let centre = &mut planes[c][y * width..][..width];
            above[c].copy_from_slice(centre);
            for x in 1..width - 1 {
                let factor = (3.0 - 4.0 * gaps[x]).max(0.0);
                centre[x] += (smoothed[c][x] - centre[x]) * factor;
            }
        }
    }
}

type Orders = [[Option<Cow<'static, [u16]>>; 3]; ORDERS];

/// Entropy codes and coefficient orders of one pass.
struct Pass {
    orders: Orders,
    code: Code,
    /// Accounts for the orders.
    _charge: Charge,
}

/// Parameters for the coefficients of a whole frame.
pub(crate) struct HfGlobal {
    tables: QuantTables,
    /// Number of sets of entropy codes.
    presets: usize,
    passes: Vec<Pass>,
}

impl HfGlobal {
    pub(crate) fn parse(
        br: &mut BitReader,
        header: &FrameHeader,
        dims: &FrameDims,
        global: &Global,
        tree: Option<&Tree>,
        used_strategies: u32,
        memory: &Memory,
    ) -> Result<Self> {
        let used = |test: &dyn Fn(Strategy) -> bool| {
            (0..27).filter(|&i| used_strategies >> i & 1 != 0).filter_map(Strategy::new).any(test)
        };
        let first_stream = 1 + 3 * dims.num_lf_groups();
        let is_used = |table| used(&|s| s.quant_table() == table);
        let tables = QuantTables::parse(br, first_stream, tree, is_used, memory)?;
        let presets = 1 + br.read(ceil_log2(dims.num_groups())) as usize;
        let mut passes = Vec::new();
        for _ in 0..header.passes.count {
            let changed = br.u32([Val(0x5F), Val(0x13), Val(0), Bits(13, 0)]);
            let code = if changed != 0 {
                Some(Code::parse(br, PERMUTATION_CONTEXTS, memory)?)
            } else {
                None
            };
            let mut reader = code.as_ref().map(|code| code.reader(br, 0));
            let mut orders = Orders::default();
            let mut charge = memory.charge(0)?;
            for (order, slots) in orders.iter_mut().enumerate() {
                let is_used = used(&|s| s.order() == order);
                let is_changed = changed >> order & 1 != 0;
                if !is_used && !is_changed {
                    continue;
                }
                let natural = natural_order(order);
                for slot in slots {
                    *slot = Some(match &mut reader {
                        Some(reader) if is_changed => {
                            charge.grow(size_of_val(natural))?;
                            let _lists = memory.charge(natural.len() * PERMUTATION_COST)?;
                            let permutation =
                                read_permutation(br, reader, natural.len() / 64, natural.len())?;
                            permutation.iter().map(|&i| natural[i as usize]).collect()
                        }
                        _ => Cow::Borrowed(natural),
                    });
                }
            }
            if let Some(reader) = reader {
                reader.finish()?;
            }
            let contexts = presets * global.contexts.total();
            if !br.has(1) {
                return Err(Error::Truncated);
            }
            let code = Code::parse(br, contexts, memory)?;
            passes.push(Pass { orders, code, _charge: charge });
        }
        br.check()?;
        Ok(HfGlobal { tables, presets, passes })
    }
}

/// Everything needed to decode a group of blocks.
pub(crate) struct GroupDecoder<'a> {
    pub(crate) header: &'a FrameHeader,
    pub(crate) global: &'a Global,
    pub(crate) hf: &'a HfGlobal,
    pub(crate) lf: &'a LfImage,
    pub(crate) quant_biases: [f32; 4],
    pub(crate) memory: &'a Memory,
}

/// State of one pass while decoding a group.
struct PassState<'a> {
    reader: Reader<'a>,
    clusters: &'a [u8],
    shift: u32,
    orders: &'a Orders,
    /// Number of nonzero coefficients of the blocks so far.
    nonzeros: [Vec<u8>; 3],
}

impl GroupDecoder<'_> {
    /// Decodes the group with the given position (in blocks), which lies in `lf_group`. `readers`
    /// has one reader per pass. `targets` has the rows of each channel in this group.
    pub(crate) fn decode(
        &self,
        readers: &mut [BitReader],
        x0: usize,
        y0: usize,
        lf_group: &LfGroup,
        targets: &mut [Vec<&mut [f32]>; 3],
    ) -> Result<()> {
        let contexts = &self.global.contexts;
        let mut passes = Vec::with_capacity(readers.len());
        for (i, (br, pass)) in readers.iter_mut().zip(&self.hf.passes).enumerate() {
            let preset = br.read(ceil_log2(self.hf.presets)) as usize;
            if preset >= self.hf.presets {
                return invalid("entropy code selector");
            }
            passes.push(PassState {
                reader: pass.code.reader(br, 0),
                clusters: &pass.code.context_map()[preset * contexts.total()..],
                shift: self.header.passes.shift[i],
                orders: &pass.orders,
                nonzeros: std::array::from_fn(|_| vec![0; GROUP * GROUP]),
            });
        }
        let shifts = self.header.chroma_shift;
        let inv_scale = self.global.inv_scale;
        let qm_scale = |scale: u32| 0.8f32.powi(scale as i32 - 2);
        let channel_scale =
            [qm_scale(self.header.x_qm_scale), 1.0, qm_scale(self.header.b_qm_scale)];
        // `scratch`, `quantised` and `coefficients`
        let _charge = self.memory.list::<[f32; 5]>(MAX_BLOCK)?;
        let mut scratch = Scratch::new();
        let mut quantised = vec![0i32; MAX_BLOCK];
        let mut coefficients: [Vec<f32>; 3] = Default::default();
        let (lx, ly) = (x0 - lf_group.x0, y0 - lf_group.y0);
        let (w, h) = (GROUP.min(lf_group.w - lx), GROUP.min(lf_group.h - ly));
        for by in 0..h {
            for br in readers.iter() {
                br.check()?;
            }
            for bx in 0..w {
                let at = (ly + by) * lf_group.w + lx + bx;
                let Some(strategy) = Strategy::new(i32::from(lf_group.strategy[at])) else {
                    continue;
                };
                let (bw, bh) = strategy.size();
                let size = 64 * bw * bh;
                let quant = lf_group.quant[at];
                let tables = self.hf.tables.get(strategy);
                let mut used = [false; 3];
                for c in [1, 0, 2] {
                    let (shift_x, shift_y) = shifts[c];
                    let (sx, sy) = (bx >> shift_x, by >> shift_y);
                    if sx << shift_x != bx || sy << shift_y != by {
                        continue;
                    }
                    used[c] = true;
                    let context = contexts.get(lf_group.lf_index[at], quant, strategy.order(), c);
                    let quantised = &mut quantised[..size];
                    quantised.fill(0);
                    for (pass, br) in passes.iter_mut().zip(readers.iter_mut()) {
                        pass.read_block(
                            br,
                            contexts.count,
                            context,
                            strategy,
                            c,
                            (sx, sy),
                            quantised,
                        )?;
                    }
                    let scale = inv_scale / f32::from(quant) * channel_scale[c];
                    let bias = self.quant_biases[c];
                    let bias_numerator = self.quant_biases[3];
                    let out = &mut coefficients[c];
                    out.clear();
                    out.extend(quantised.iter().zip(&tables[c * size..][..size]).map(
                        |(&value, &factor)| match value {
                            0 => 0.0,
                            1 => bias * factor * scale,
                            -1 => -bias * factor * scale,
                            _ => {
                                let value = value as f32;
                                (value - bias_numerator / value) * factor * scale
                            }
                        },
                    ));
                }
                if used == [true; 3] {
                    let tile = (ly + by) / 8 * lf_group.w.div_ceil(8) + (lx + bx) / 8;
                    let correlation = &self.global.correlation;
                    let from_y = [
                        correlation.x_from_y(i32::from(lf_group.x_from_y[tile])),
                        correlation.b_from_y(i32::from(lf_group.b_from_y[tile])),
                    ];
                    let [x, y, b] = &mut coefficients;
                    for (out, factor) in [x, b].into_iter().zip(from_y) {
                        if factor != 0.0 {
                            for (out, y) in out.iter_mut().zip(y.iter()) {
                                *out += y * factor;
                            }
                        }
                    }
                }
                for c in (0..3).filter(|&c| used[c]) {
                    let (shift_x, shift_y) = shifts[c];
                    let mut lf = [0.0; 32 * 32];
                    for (y, row) in lf[..bw * bh].chunks_exact_mut(bw).enumerate() {
                        let start = (((y0 + by) >> shift_y) + y) * self.lf.widths[c]
                            + ((x0 + bx) >> shift_x);
                        row.copy_from_slice(&self.lf.planes[c][start..][..bw]);
                    }
                    let block = &mut coefficients[c][..];
                    dct::lowest_frequencies(strategy, &mut lf, block);
                    let rows = &mut targets[c][(by >> shift_y) * 8..];
                    let target = Target { rows, x: (bx >> shift_x) * 8 };
                    dct::to_samples(strategy, block, target, &mut scratch);
                }
            }
        }
        passes.iter().try_for_each(|pass| pass.reader.finish())
    }
}

impl PassState<'_> {
    /// Adds the coefficients of a block to `out`.
    #[allow(clippy::too_many_arguments)]
    fn read_block(
        &mut self,
        br: &mut BitReader,
        block_contexts: usize,
        block_context: usize,
        strategy: Strategy,
        c: usize,
        (x, y): (usize, usize),
        out: &mut [i32],
    ) -> Result<()> {
        let (bw, bh) = strategy.size();
        let blocks = bw * bh;
        let log_blocks = blocks.trailing_zeros();
        let size = blocks * 64;
        let nonzeros = &mut self.nonzeros[c];
        let left = (x > 0).then(|| usize::from(nonzeros[y * GROUP + x - 1]));
        let top = (y > 0).then(|| usize::from(nonzeros[(y - 1) * GROUP + x]));
        let predicted = match (left, top) {
            (Some(left), Some(top)) => (left + top).div_ceil(2),
            (Some(value), None) | (None, Some(value)) => value,
            (None, None) => 32,
        };
        let bucket = if predicted < 8 { predicted } else { 4 + predicted.min(64) / 2 };
        let cluster = |context: usize| self.clusters.get(context).copied().unwrap_or(0);
        let mut remaining =
            self.reader.read_cluster(br, cluster(bucket * block_contexts + block_context)) as usize;
        if remaining > size - blocks {
            return invalid("number of coefficients");
        }
        let per_block = remaining.div_ceil(blocks) as u8;
        for row in y..y + bh {
            nonzeros[row * GROUP + x..][..bw].fill(per_block);
        }
        if remaining == 0 {
            return Ok(());
        }
        let Some(order) = &self.orders[strategy.order()][c] else {
            return invalid("coefficient order");
        };
        let start = block_contexts * NONZERO_CONTEXTS + COEFF_CONTEXTS * block_context;
        let mut previous = usize::from(remaining <= size / 16);
        for (k, &position) in order.iter().enumerate().take(size).skip(blocks) {
            let left = (remaining + blocks - 1) >> log_blocks;
            let context = COEFF_NUM_NONZERO_CONTEXT[left & 63] as usize
                + COEFF_FREQ_CONTEXT[(k >> log_blocks) & 63] as usize;
            let value = self.reader.read_cluster(br, cluster(start + context * 2 + previous));
            if value != 0 {
                let slot = &mut out[position as usize];
                *slot = slot.wrapping_add(unpack_signed(value).wrapping_shl(self.shift));
                previous = 1;
                remaining -= 1;
                if remaining == 0 {
                    return Ok(());
                }
            } else {
                previous = 0;
            }
        }
        invalid("too few coefficients")
    }
}
