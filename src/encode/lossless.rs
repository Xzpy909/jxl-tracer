//! Lossless encoding with the Modular mode.

use super::bits::BitWriter;
use super::entropy;
use super::headers::Region;
use super::input::Pixels;
use super::modular::{self, Settings};
use super::Effort;
use crate::modular::Channel;
use crate::par;

/// Side of the groups that are encoded independently.
const GROUP_SIDE: usize = 1024;

const FAST: Settings = Settings {
    predictors: &[5],
    properties: &[0, 9],
    references: 0,
    threshold: 120.0,
    samples: 1 << 16,
    rcts: &[0, 6, 10],
    palette: 1024,
    weighted_params: 1,
    entropy: entropy::Settings::FAST,
};

const BALANCED: Settings = Settings {
    predictors: &[6, 5, 0, 1, 2, 4],
    properties: &[0, 15, 9, 10, 11, 12, 13, 6, 7],
    references: 1,
    threshold: 90.0,
    samples: 1 << 19,
    rcts: &[0, 6, 5, 10, 26, 40, 12, 19],
    palette: 4096,
    weighted_params: 1,
    entropy: entropy::Settings { configs: 7, lz77_chain: 8, thorough: true },
};

const BEST: Settings = Settings {
    predictors: &[6, 5, 0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13],
    properties: &[0, 15, 9, 10, 11, 12, 13, 14, 2, 3, 4, 5, 6, 7, 8],
    references: 3,
    threshold: 75.0,
    samples: 1 << 21,
    rcts: &[
        0, 6, 5, 10, 26, 40, 12, 19, 8, 4, 1, 2, 3, 13, 20, 27, 34, 41, 11, 18, 25, 32, 39, 9, 16,
    ],
    palette: 4096,
    weighted_params: 5,
    entropy: entropy::Settings { configs: 22, lz77_chain: 64, thorough: true },
};

pub(super) fn settings(effort: Effort) -> Settings {
    match effort {
        Effort::Fast => FAST,
        Effort::Balanced => BALANCED,
        Effort::Best => BEST,
    }
}

/// Encodes the sections of a frame.
pub(super) fn sections(pixels: &Pixels, settings: &Settings, threads: usize) -> Vec<Vec<u8>> {
    let Region { w, h, .. } = pixels.region;
    let colors = if pixels.channels > 2 { 3 } else { 1 };
    let channels = |part| (0..pixels.channels).map(|c| pixels.channel(c, part)).collect();
    sections_of((w, h), None, colors, channels, settings, threads)
}

/// Encodes the sections of a frame whose channels come from a function. `steps` are the step
/// sizes of X, Y and B if those are the colours.
pub(super) fn sections_of(
    (w, h): (usize, usize),
    steps: Option<[f32; 3]>,
    colors: usize,
    channels: impl Fn(Region) -> Vec<Channel> + Sync,
    settings: &Settings,
    threads: usize,
) -> Vec<Vec<u8>> {
    let mut first = BitWriter::default();
    first.bool(steps.is_none());
    for step in steps.into_iter().flatten() {
        first.f16(step * 128.0);
    }
    // No global tree
    first.bool(false);
    let encode = |x: usize, y: usize, out: &mut BitWriter| {
        let part = Region { x, y, w: GROUP_SIDE.min(w - x), h: GROUP_SIDE.min(h - y) };
        modular::write(channels(part), colors, settings, out);
    };
    if w.max(h) <= GROUP_SIDE {
        encode(0, 0, &mut first);
        return vec![first.finish()];
    }
    modular::write_empty(&mut first);
    let columns = w.div_ceil(GROUP_SIDE);
    let rows = h.div_ceil(GROUP_SIDE);
    let lf_groups = w.div_ceil(GROUP_SIDE * 8) * h.div_ceil(GROUP_SIDE * 8);
    let mut sections = vec![first.finish()];
    // Neither the sections for low frequencies nor the one for all groups have any content.
    sections.resize(2 + lf_groups, Vec::new());
    sections.extend(par::map(threads, columns * rows, |i| {
        let mut out = BitWriter::default();
        encode(i % columns * GROUP_SIDE, i / columns * GROUP_SIDE, &mut out);
        out.finish()
    }));
    sections
}
