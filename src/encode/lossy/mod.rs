//! Lossy encoding with the VarDCT mode.
//!
//! The way to encode follows libjxl, whose authors have tuned it with a lot of images: how finely
//! to quantise which blocks, which transforms to use, and what the filters should do.

mod activity;
mod blocks;
mod coefficients;
mod color;
mod correlation;
mod filters;
mod patches;
mod transform;
mod write;

use super::headers::{Frame, FrameHeader, Region};
use super::input::{Pixels, Samples};
use super::Effort;
use crate::error::Result;
use crate::headers::FLAG_PATCHES;
use crate::memory::Memory;
use crate::modular::Channel;
use crate::par;
use crate::render::Plane;
use crate::vardct::strategy::Strategy;
use crate::vardct::GROUP;
use blocks::{Chooser, Search, Tables, COVERED, TILE};
use coefficients::BlockQuantiser;
use patches::Patches;

pub(super) use color::ToXyb;

/// Blocks along the side of the areas that share a section for low frequencies.
const LF_GROUP: usize = 256;

/// Steps of the low frequencies per unit of X, Y and B, before other factors.
const LF_SCALE: [f32; 3] = [4096.0, 512.0, 256.0];
/// Low frequencies have one more bit if they are coarser than this.
const EXTRA_PRECISION: f32 = 30.0;

/// How quantised numbers relate to coefficients.
struct Quantiser {
    /// In units of 1 / 65536
    global: u32,
    lf: u32,
    /// Factors for how fine the high frequencies of each channel are
    channel_scale: [f32; 3],
}

impl Quantiser {
    /// Chooses numbers such that the quantisation of blocks fits into the range from 1 to 256.
    fn new(distance: f32, channel_scale: [f32; 3], planes: &[Plane; 3]) -> Self {
        // Errors in low frequencies become visible more slowly at larger distances.
        let lf_distance = (0.3 * (distance / 0.3).powf(0.83)).min(distance).max(0.5 * distance);
        let mut lf = (1.095_924 / lf_distance).min(50.0);
        // Very bright images need larger steps, since low frequencies have at most 16 bits.
        let largest = planes.iter().zip(LF_SCALE).fold(0.0, |largest: f32, (plane, scale)| {
            plane.data.iter().fold(largest, |largest, v| largest.max(v.abs() * scale))
        });
        if lf * largest > if lf < EXTRA_PRECISION { 15000.0 } else { 30000.0 } {
            lf = 15000.0 / largest;
        }
        let typical = 0.39 / distance;
        let global = (65536.0 * typical / 5.0).clamp(1.0, 32768.0) as u32;
        let global = global.min((lf * 4096.0 * 1.6) as u32).max(1);
        let lf = (lf * 65536.0 / global as f32 + 0.5).clamp(1.0, 65536.0) as u32;
        Quantiser { global, lf, channel_scale }
    }

    fn scale(&self) -> f32 {
        self.global as f32 / 65536.0
    }

    /// Step sizes of the low frequencies.
    fn lf_steps(&self) -> [f32; 3] {
        LF_SCALE.map(|v| 1.0 / (v * self.scale() * self.lf as f32))
    }
}

/// Everything about the blocks of a frame.
struct Blocks {
    /// Size of the frame in blocks
    w: usize,
    h: usize,
    /// Transforms, along with marks for blocks that belong to a transform that starts elsewhere
    kinds: Vec<u8>,
    quant: Vec<u16>,
    sharpness: Vec<u8>,
    /// Predictions of X and B from Y, for each tile
    x_from_y: Vec<i8>,
    b_from_y: Vec<i8>,
    /// Averages of the blocks for X, Y and B
    lf: [Vec<f32>; 3],
}

impl Blocks {
    fn tiles_per_row(&self) -> usize {
        self.w.div_ceil(TILE)
    }

    /// Factors for predicting X and B in a block.
    fn predictions(&self, x: usize, y: usize) -> [f32; 2] {
        let tile = y / TILE * self.tiles_per_row() + x / TILE;
        [f32::from(self.x_from_y[tile]) / 84.0, 1.0 + f32::from(self.b_from_y[tile]) / 84.0]
    }

    /// Position and size of a group in blocks.
    fn group(&self, index: usize) -> Region {
        self.part(index, GROUP)
    }

    fn part(&self, index: usize, side: usize) -> Region {
        let columns = self.w.div_ceil(side);
        let (x, y) = (index % columns * side, index / columns * side);
        Region { x, y, w: side.min(self.w - x), h: side.min(self.h - y) }
    }

    fn count(&self, side: usize) -> usize {
        self.w.div_ceil(side) * self.h.div_ceil(side)
    }

    /// Calls `f` with the position and the transform of each block in an area.
    fn for_each(&self, area: Region, mut f: impl FnMut(usize, usize, Strategy)) {
        for y in area.y..area.y + area.h {
            for x in area.x..area.x + area.w {
                let kind = self.kinds[y * self.w + x];
                if let Some(strategy) = Strategy::new(i32::from(kind)) {
                    f(x, y, strategy);
                }
            }
        }
    }
}

/// The quantised coefficients of a group; those of the blocks follow each other.
type Coefficients = [Vec<i32>; 3];

pub(super) struct Settings<'a> {
    pub(super) distance: f32,
    pub(super) effort: Effort,
    pub(super) threads: usize,
    pub(super) color: &'a ToXyb,
    /// The largest value of integer samples
    pub(super) largest: u32,
    /// Whether transparent pixels have a colour that can be ignored
    pub(super) hide_transparent: bool,
}

/// Encodes the sections of a frame, and changes the header accordingly. There may be another frame
/// that has to come first.
pub(super) fn sections(
    pixels: &Pixels,
    settings: &Settings,
    header: &mut FrameHeader,
) -> Result<(Option<Frame>, Vec<Vec<u8>>)> {
    let &Settings { distance, effort, threads, .. } = settings;
    let mut planes = settings.color.convert(pixels, settings.largest, threads);
    let Region { w, h, .. } = pixels.region;
    let alpha = header.alpha.then(|| alpha_channel(pixels));
    if let (Some(alpha), true) = (&alpha, settings.hide_transparent) {
        color::simplify_transparent(&mut planes, alpha);
    }
    let patches = Patches::extract(&mut planes, (w, h), distance, effort, header.alpha, threads);
    if patches.is_some() {
        header.flags |= FLAG_PATCHES;
    }
    planes.iter_mut().for_each(|plane| color::pad(plane, w, h));

    let (x_detail, b_detail) = match effort {
        Effort::Fast => (0, 0),
        _ => activity::chroma_detail(&planes, threads),
    };
    let coarser = [2.5, 5.5, 9.5].iter().filter(|&&limit| distance > limit).count() as u32;
    header.modular = false;
    header.xyb = true;
    header.x_qm_scale = (3 + coarser).max(2 + x_detail);
    header.b_qm_scale = 2 + b_detail;
    header.gaborish = distance > 0.5;
    header.epf_iterations =
        [0.7, 1.5, 4.0].iter().filter(|&&limit| distance >= limit).count() as u32;
    let channel_scale = [header.x_qm_scale, 2, header.b_qm_scale];
    let quantiser = Quantiser::new(
        distance,
        channel_scale.map(|scale| 1.25f32.powi(scale as i32 - 2)),
        &planes,
    );

    // Without the blur, the quantisation has to be finer.
    let quant_distance = if header.gaborish { distance } else { distance * 0.62 };
    let activity = activity::analyse(&planes, quant_distance, 0.765 / quant_distance, threads);
    let choose_sharpness = header.epf_iterations > 0 && effort != Effort::Fast;
    let original = if choose_sharpness {
        let memory = Memory::unlimited();
        let [x, y, b] = &planes;
        Some([x.copy(&memory)?, y.copy(&memory)?, b.copy(&memory)?])
    } else {
        None
    };
    if header.gaborish {
        activity::sharpen(&mut planes, threads);
    }

    let tables = Tables::new();
    let search = match effort {
        Effort::Fast => Search::Small,
        Effort::Balanced => Search::Full,
        Effort::Best => Search::Thorough,
    };
    let input = blocks::Input {
        planes: &planes,
        visibility: &activity.visibility,
        quant: &activity.quant,
        tables: &tables,
    };
    let mut blocks = divide(&input, distance, search, &quantiser, threads);
    let coefficients = quantise(&planes, &mut blocks, &quantiser, &tables, effort, threads);
    if let Some(original) = &original {
        let reference = filters::Reference { planes: original, visibility: &activity.visibility };
        filters::choose_sharpness(
            &reference,
            &mut blocks,
            &coefficients,
            &quantiser,
            &tables,
            (distance, header),
            threads,
        )?;
    }
    drop((planes, original, activity));
    let parts = write::Parts {
        patches: patches.as_ref(),
        blocks: &blocks,
        coefficients: &coefficients,
        quantiser: &quantiser,
        alpha: alpha.as_ref(),
    };
    let sections = write::sections(&parts, effort, distance, threads);
    Ok((patches.map(|patches| patches.frame), sections))
}

/// The alpha channel. Numbers with a fraction get turned into integers with 16 bits.
fn alpha_channel(pixels: &Pixels) -> Channel {
    let whole = Region { x: 0, y: 0, ..pixels.region };
    let mut channel = pixels.channel(pixels.channels - 1, whole);
    if matches!(pixels.samples, Samples::F32(_)) {
        for value in &mut channel.data {
            // Not a number becomes 0.
            *value = (f32::from_bits(*value as u32).clamp(0.0, 1.0) * 65535.0).round() as i32;
        }
    }
    channel
}

/// Divides the image into blocks and decides how finely to quantise them.
fn divide(
    input: &blocks::Input,
    distance: f32,
    search: Search,
    quantiser: &Quantiser,
    threads: usize,
) -> Blocks {
    let (w, h) = (input.planes[0].w / 8, input.planes[0].h / 8);
    let tiles = (w.div_ceil(TILE), h.div_ceil(TILE));
    let mut blocks = Blocks {
        w,
        h,
        kinds: vec![0; w * h],
        quant: vec![0; w * h],
        sharpness: vec![4; w * h],
        x_from_y: vec![0; tiles.0 * tiles.1],
        b_from_y: vec![0; tiles.0 * tiles.1],
        lf: [0, 1, 2].map(|_| vec![0.0; w * h]),
    };
    // For large transforms, a compromise between the largest and the average quantisation
    let mixer = (1.0 - (distance - 1.541_38).max(0.0) * 0.563_91).max(0.0);
    let rows: Vec<_> = blocks
        .kinds
        .chunks_mut(w * TILE)
        .zip(blocks.quant.chunks_mut(w * TILE))
        .zip(blocks.x_from_y.chunks_mut(tiles.0).zip(blocks.b_from_y.chunks_mut(tiles.0)))
        .enumerate()
        .collect();
    par::for_each(threads, rows, |(ty, ((kinds, quants), (x_from_y, b_from_y)))| {
        let mut chooser = Chooser::new(input, distance, search);
        let mut correlator = correlation::Correlator::new(input);
        for tx in 0..tiles.0 {
            let (x0, y0) = (tx * TILE, ty * TILE);
            let area = Region { x: x0, y: y0, w: TILE.min(w - x0), h: TILE.min(h - y0) };
            let mut from_y = [0.0, 1.0];
            if search != Search::Small {
                let (x, b) = correlator.tile(area, |_, _| (blocks::DCT8, 1.0));
                from_y = [f32::from(x) / 84.0, 1.0 + f32::from(b) / 84.0];
            }
            let tile = chooser.choose(x0, y0, [from_y[0], 0.0, from_y[1]]);
            for y in 0..area.h {
                kinds[y * w + x0..][..area.w].copy_from_slice(&tile[y][..area.w]);
                for x in 0..area.w {
                    let kind = tile[y][x];
                    if kind & COVERED != 0 {
                        continue;
                    }
                    let (bw, bh) = blocks::size(kind);
                    let count = bw * bh;
                    let desired =
                        (0..bh).flat_map(|row| &input.quant[(y0 + y + row) * w + x0 + x..][..bw]);
                    let mut quant = desired.clone().copied().fold(0.0, f32::max);
                    if count >= 4 {
                        let mean = desired.sum::<f32>() / count as f32;
                        quant = quant * mixer + mean * (1.0 - mixer);
                    }
                    let quant = (quant / quantiser.scale() + 0.5).clamp(1.0, 256.0) as u16;
                    for row in y..y + bh {
                        quants[row * w + x0 + x..][..bw].fill(quant);
                    }
                }
            }
            (x_from_y[tx], b_from_y[tx]) = correlator.tile(area, |x, y| {
                let quant = f32::from(quants[y * w + x0 + x]);
                (tile[y][x], quantiser.scale() * 128.0 * quant)
            });
        }
    });
    blocks
}

/// Quantises all coefficients. Also stores the low frequencies, and may change how finely blocks
/// are quantised.
fn quantise(
    planes: &[Plane; 3],
    blocks: &mut Blocks,
    quantiser: &Quantiser,
    tables: &Tables,
    effort: Effort,
    threads: usize,
) -> Vec<Coefficients> {
    let shared = &*blocks;
    let groups = par::map(threads, shared.count(GROUP), |index| {
        let area = shared.group(index);
        let block_quantiser = BlockQuantiser { tables, quantiser, adapt: effort != Effort::Fast };
        let mut scratch = transform::Scratch::new();
        let mut out: Coefficients = [0, 1, 2].map(|_| vec![0; area.w * area.h * 64]);
        let mut next = 0;
        let mut coefficients: [Vec<f32>; 3] = Default::default();
        let mut means = [0.0; TILE * TILE];
        let mut quants = Vec::new();
        let mut lf = [0, 1, 2].map(|_| vec![0.0; area.w * area.h]);
        shared.for_each(area, |x, y, strategy| {
            let (bw, bh) = strategy.size();
            let size = bw * bh * 64;
            for (plane, coefficients) in planes.iter().zip(&mut coefficients) {
                coefficients.resize(size, 0.0);
                let samples = &plane.data[(y * plane.w + x) * 8..];
                transform::from_samples(strategy, samples, plane.w, coefficients, &mut scratch);
            }
            let mut store_means = |c: usize, coefficients: &[f32]| {
                transform::averages(strategy, coefficients, &mut means);
                for (row, means) in means[..bw * bh].chunks_exact(bw).enumerate() {
                    let at = (y - area.y + row) * area.w + x - area.x;
                    lf[c][at..at + bw].copy_from_slice(means);
                }
            };
            (0..3).for_each(|c| store_means(c, &coefficients[c]));
            let mut quant = i32::from(shared.quant[y * shared.w + x]);
            let parts = out.each_mut().map(|out| &mut out[next..next + size]);
            let from_y = shared.predictions(x, y);
            block_quantiser.quantise(strategy, &mut quant, from_y, &mut coefficients, parts);
            next += size;
            quants.push(quant as u16);
        });
        (out, quants, lf)
    });
    let mut out = Vec::with_capacity(groups.len());
    for (index, (coefficients, quants, lf)) in groups.into_iter().enumerate() {
        let area = blocks.group(index);
        let mut places = Vec::with_capacity(quants.len());
        blocks.for_each(area, |x, y, strategy| places.push((x, y, strategy.size())));
        for ((x, y, (bw, bh)), quant) in places.into_iter().zip(quants) {
            for row in y..y + bh {
                blocks.quant[row * blocks.w + x..][..bw].fill(quant);
            }
        }
        for (all, lf) in blocks.lf.iter_mut().zip(&lf) {
            for (y, row) in lf.chunks_exact(area.w).enumerate() {
                all[(area.y + y) * blocks.w + area.x..][..area.w].copy_from_slice(row);
            }
        }
        out.push(coefficients);
    }
    out
}
