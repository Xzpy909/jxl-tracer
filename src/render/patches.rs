//! Pieces of other frames that get copied into a frame, such as repeated letters.

use super::blend::{blend_row, row_cost, Blend, Buffers, Mode};
use super::Plane;
use crate::bits::{unpack_signed, BitReader};
use crate::entropy::Code;
use crate::error::{invalid, Error, Result};
use crate::frame::Reference;
use crate::headers::ExtraChannelInfo;
use crate::memory::{Buffer, Memory};

const CONTEXTS: usize = 10;

/// A rectangle of a reference frame.
#[derive(Clone, Debug)]
struct Source {
    reference: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

#[derive(Debug)]
struct Patch {
    source: usize,
    x: usize,
    y: usize,
}

#[derive(Debug)]
pub(crate) struct Patches {
    sources: Buffer<Source>,
    patches: Buffer<Patch>,
    /// For each patch, how to blend the colours and each extra channel.
    blends: Buffer<Blend>,
}

impl Patches {
    /// `w` and `h` are the size of the frame, rounded up to whole blocks.
    pub(crate) fn parse(
        br: &mut BitReader,
        (w, h): (usize, usize),
        extra_channels: usize,
        references: &[Option<Reference>; 4],
        memory: &Memory,
    ) -> Result<Self> {
        let code = Code::parse(br, CONTEXTS, memory)?;
        let mut reader = code.reader(br, 0);
        let pixels = w * h;
        let max_sources = 1024 + pixels / 4;
        let max_patches = 4 * max_sources;
        let count = reader.read(br, 0) as usize;
        if count > max_sources {
            return invalid("too many patches");
        }
        let mut out =
            Patches { sources: memory.empty(), patches: memory.empty(), blends: memory.empty() };
        let mut area = 0u64;
        for _ in 0..count {
            br.check()?;
            let mut read = |context| reader.read(br, context) as usize;
            let reference = read(1);
            let Some(frame) = references.get(reference).and_then(Option::as_ref) else {
                return invalid("patch from a missing frame");
            };
            if !frame.before_transform {
                return invalid("patch from a frame in another colour space");
            }
            let (x, y) = (read(3), read(3));
            let source = Source { reference, x, y, w: read(2) + 1, h: read(2) + 1 };
            let available = &frame.planes[0];
            if source.w > available.w
                || source.h > available.h
                || x > available.w - source.w
                || y > available.h - source.h
                || source.w > w
                || source.h > h
            {
                return invalid("patch outside of the picture");
            }
            let copies = read(7) + 1;
            if copies + out.patches.len() > max_patches {
                return invalid("too many patches");
            }
            area = area.saturating_add((source.w * source.h) as u64 * copies as u64);
            if area > 256 * pixels as u64 + (1 << 28) {
                return Err(Error::Unsupported("patches that cover the image many times"));
            }
            for copy in 0..copies {
                br.check()?;
                let mut read = |context| reader.read(br, context);
                let mut position = (read_position(&mut read, copy), 0);
                position.1 = read_position(&mut read, copy);
                if let Some(last) = out.patches.last().filter(|_| copy > 0) {
                    position.0 += last.x as i64;
                    position.1 += last.y as i64;
                }
                let (x, y) = position;
                if x < 0 || y < 0 || x > (w - source.w) as i64 || y > (h - source.h) as i64 {
                    return invalid("patch outside of the picture");
                }
                for _ in 0..=extra_channels {
                    let mode = match read(5) {
                        0 => Mode::None,
                        1 => Mode::Replace,
                        2 => Mode::Add,
                        3 => Mode::Mul,
                        4 => Mode::BlendAbove,
                        5 => Mode::BlendBelow,
                        6 => Mode::AddAbove,
                        7 => Mode::AddBelow,
                        _ => return invalid("patch blend mode"),
                    };
                    let uses_alpha =
                        !matches!(mode, Mode::None | Mode::Replace | Mode::Add | Mode::Mul);
                    let alpha = if uses_alpha && extra_channels > 1 { read(8) as usize } else { 0 };
                    if alpha > 0 && alpha >= extra_channels {
                        return invalid("alpha channel of a patch");
                    }
                    let clamp = (uses_alpha || mode == Mode::Mul) && read(9) != 0;
                    out.blends.push(Blend { mode, alpha, clamp })?;
                }
                let (x, y) = (x as usize, y as usize);
                out.patches.push(Patch { source: out.sources.len(), x, y })?;
            }
            out.sources.push(source)?;
        }
        br.check()?;
        reader.finish()?;
        Ok(out)
    }

    /// Whether extra channels are changed or needed.
    pub(crate) fn uses_extra_channels(&self, extra_channels: usize) -> bool {
        self.blends.iter().enumerate().any(|(i, blend)| match blend.mode {
            Mode::None => false,
            Mode::Replace | Mode::Add | Mode::Mul => i % (extra_channels + 1) > 0,
            _ => true,
        })
    }

    /// Draws the patches. `planes` has the colour channels, followed by the extra channels.
    pub(crate) fn draw(
        &self,
        planes: &mut [Plane],
        channels: &[ExtraChannelInfo],
        references: &[Option<Reference>; 4],
        memory: &Memory,
    ) -> Result<()> {
        let mut buffers = Buffers::default();
        // Without a need for them, extra channels may have another size.
        let used = if self.uses_extra_channels(channels.len()) { planes.len() } else { 3 };
        let planes = &mut planes[..used];
        let (w, h) = (planes[0].w, planes[0].h);
        let widest = self.sources.iter().map(|source| source.w).max().unwrap_or(0);
        let _charge = memory.charge(row_cost(used, widest))?;
        for (patch, blends) in self.patches.iter().zip(self.blends.chunks(channels.len() + 1)) {
            let source = &self.sources[patch.source];
            let Some(reference) = &references[source.reference] else { continue };
            let width = source.w.min(w.saturating_sub(patch.x));
            let height = source.h.min(h.saturating_sub(patch.y));
            if width == 0 {
                continue;
            }
            for y in 0..height {
                let mut old: Vec<&mut [f32]> = planes
                    .iter_mut()
                    .map(|plane| &mut plane.row_mut(patch.y + y)[patch.x..][..width])
                    .collect();
                let new: Vec<&[f32]> = reference.planes[..used]
                    .iter()
                    .map(|plane| &plane.row(source.y + y)[source.x..][..width])
                    .collect();
                blend_row(&mut old, &new, blends[0], &blends[1..], channels, &mut buffers);
            }
        }
        Ok(())
    }
}

/// Reads a coordinate; all but the first are relative to the previous copy.
fn read_position(read: &mut impl FnMut(usize) -> u32, copy: usize) -> i64 {
    if copy == 0 {
        i64::from(read(4))
    } else {
        i64::from(unpack_signed(read(6)))
    }
}
