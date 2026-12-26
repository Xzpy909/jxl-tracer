//! Transforms that make channels easier to compress.

use crate::bits::Dist;
use crate::encode::bits::BitWriter;
use crate::modular::Channel;
use std::collections::HashMap;

use Dist::{Bits, Val};

/// A transform that was applied to the channels.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Transform {
    /// Mixes three channels.
    Rct { begin: usize, kind: u32 },
    /// Replaces channels by the index of their combined value.
    Palette { begin: usize, count: usize, colors: usize },
}

impl Transform {
    pub(crate) fn write(self, out: &mut BitWriter) {
        let begin = [Bits(3, 0), Bits(6, 8), Bits(10, 72), Bits(13, 1096)];
        match self {
            Transform::Rct { begin: first, kind } => {
                out.write(2, 0);
                out.u32(begin, first as u32);
                out.u32([Val(6), Bits(2, 0), Bits(4, 2), Bits(6, 10)], kind);
            }
            Transform::Palette { begin: first, count, colors } => {
                out.write(2, 1);
                out.u32(begin, first as u32);
                out.u32([Val(1), Val(3), Val(4), Bits(13, 1)], count as u32);
                out.u32([Bits(8, 0), Bits(10, 256), Bits(12, 1280), Bits(16, 5376)], colors as u32);
                // No delta palette, and hence the predictor is of no use
                out.write(2, 0);
                out.write(4, 0);
            }
        }
    }
}

/// Where the inputs of a transform come from: the decoder puts its results there.
pub(super) fn permutation(kind: u32) -> [usize; 3] {
    let p = kind as usize / 7;
    [p % 3, (p + 1 + p / 3) % 3, (p + 2 - p / 3) % 3]
}

/// Mixes one sample of three permuted channels.
#[inline(always)]
pub(super) fn mix(kind: u32, [a, b, c]: [i32; 3]) -> [i32; 3] {
    let mix = kind % 7;
    if mix == 6 {
        // YCoCg
        let orange = a.wrapping_sub(c);
        let middle = c.wrapping_add(orange >> 1);
        let green = b.wrapping_sub(middle);
        return [middle.wrapping_add(green >> 1), orange, green];
    }
    let second = match mix >> 1 {
        1 => b.wrapping_sub(a),
        2 => b.wrapping_sub(a.wrapping_add(c) >> 1),
        _ => b,
    };
    [a, second, if mix & 1 != 0 { c.wrapping_sub(a) } else { c }]
}

pub(super) fn apply_rct(channels: &mut [Channel], kind: u32) {
    let mut inputs = permutation(kind).map(|i| std::mem::take(&mut channels[i]));
    let [a, b, c] = &mut inputs;
    for ((a, b), c) in a.data.iter_mut().zip(&mut b.data).zip(&mut c.data) {
        [*a, *b, *c] = mix(kind, [*a, *b, *c]);
    }
    for (channel, input) in channels.iter_mut().zip(inputs) {
        *channel = input;
    }
}

/// Numbers the different values of `N` channels, unless there are more than `limit`.
fn count_colors<const N: usize>(
    channels: [&Channel; N],
    limit: usize,
) -> Option<HashMap<[i32; N], u32>> {
    let mut colors: HashMap<[i32; N], u32> = HashMap::new();
    let mut last = None;
    for i in 0..channels[0].data.len() {
        let color = channels.map(|c| c.data[i]);
        if last != Some(color) {
            last = Some(color);
            *colors.entry(color).or_default() += 1;
            if colors.len() > limit {
                return None;
            }
        }
    }
    Some(colors)
}

/// Returns a channel with the palette and one with indices.
fn palette<const N: usize>(channels: [&Channel; N], limit: usize) -> Option<[Channel; 2]> {
    let colors = count_colors(channels, limit)?;
    let mut list: Vec<([i32; N], u32)> = colors.into_iter().collect();
    if N >= 3 {
        // Common colours from dark to bright, then rare ones from bright to dark
        let brightness = |color: &[i32; N]| {
            let weights = [0.299, 0.587, 0.114];
            let sum: f64 = color.iter().zip(weights).map(|(&v, w)| f64::from(v) * w).sum();
            sum * if N > 3 { 1.0 + f64::from(color[N - 1]) } else { 1.0 }
        };
        let key = |&(color, count): &([i32; N], u32)| {
            let rare = count <= 4;
            (rare, if rare { -brightness(&color) } else { brightness(&color) })
        };
        list.sort_by(|a, b| {
            let (x, y) = (key(a), key(b));
            x.0.cmp(&y.0).then(x.1.total_cmp(&y.1)).then(a.0.cmp(&b.0))
        });
    } else {
        list.sort_unstable();
    }
    let colors = (0..N).flat_map(|c| list.iter().map(move |(color, _)| color[c]));
    let table =
        Channel { data: colors.collect::<Vec<_>>().into(), ..Channel::new(list.len(), N, -1, -1) };
    let numbers: HashMap<[i32; N], i32> = list.iter().map(|l| l.0).zip(0..).collect();
    let first = channels[0];
    let mut indices = Channel::new(first.w, first.h, first.hshift, first.vshift);
    let mut last = None;
    indices.data = (0..first.data.len())
        .map(|i| {
            let color = channels.map(|c| c.data[i]);
            match last {
                Some((known, index)) if known == color => index,
                _ => {
                    let index = numbers[&color];
                    last = Some((color, index));
                    index
                }
            }
        })
        .collect::<Vec<_>>()
        .into();
    Some([table, indices])
}

/// Replaces all of the channels by a palette if there are few colours.
pub(super) fn combine(channels: &[Channel], limit: usize) -> Option<[Channel; 2]> {
    match channels {
        [a] => palette([a], limit),
        [a, b] => palette([a, b], limit),
        [a, b, c] => palette([a, b, c], limit),
        [a, b, c, d] => palette([a, b, c, d], limit),
        _ => None,
    }
}

/// Numbers the values of a channel if only a part of its range is in use.
pub(super) fn compact(channel: &Channel) -> Option<[Channel; 2]> {
    let first = *channel.data.first()?;
    let (min, max) = channel.data.iter().fold((first, first), |(a, b), &v| (a.min(v), b.max(v)));
    let range = (i64::from(max) - i64::from(min) + 1) as usize;
    // Palettes have a limited size, and they have to be worth it.
    let limit = (channel.data.len() / 16).min(1 << 16).min(range / 5 * 4);
    if limit == 0 {
        return None;
    }
    if range < 1 << 20 {
        // Much quicker than a map
        let mut seen = vec![false; range];
        for &v in &channel.data {
            seen[(i64::from(v) - i64::from(min)) as usize] = true;
        }
        if seen.iter().filter(|&&s| s).count() > limit {
            return None;
        }
    }
    palette([channel], limit)
}
