//! Reversible transforms of Modular channels.

use super::predict::{predict, Neighbours, Weighted, WeightedParams, PREDICTOR_COUNT};
use super::predict::{PREDICTOR_WEIGHTED, PREDICTOR_ZERO};
use super::{rows, Channel, Image, CHANNEL_COST};
use crate::bits::{BitReader, Dist};
use crate::error::{invalid, Error, Result};
use crate::memory::Memory;
use crate::par;
use crate::tables::DELTA_PALETTE;

use Dist::{Bits, Val};

/// More channels than any sensible file has after its transforms.
const MAX_CHANNELS: usize = 1 << 16;
const MAX_PALETTE_SAMPLES: usize = 1 << 26;

#[derive(Clone, Copy, Debug)]
pub(super) struct Squeeze {
    horizontal: bool,
    in_place: bool,
    begin: usize,
    count: usize,
}

#[derive(Debug)]
pub(super) enum Transform {
    /// Mixes and permutes three channels.
    Rct {
        begin: usize,
        kind: u32,
    },
    Palette {
        begin: usize,
        count: usize,
        colors: usize,
        deltas: usize,
        predictor: u8,
    },
    /// A Haar-like wavelet.
    Squeeze(Vec<Squeeze>),
}

fn begin_channel(br: &mut BitReader) -> usize {
    br.u32([Bits(3, 0), Bits(6, 8), Bits(10, 72), Bits(13, 1096)]) as usize
}

/// Checks that three or so channels exist, have the same size, and are all of the same sort.
fn check_equal(image: &Image, begin: usize, count: usize) -> Result<()> {
    let end = begin + count;
    if count == 0 || end > image.channels.len() || (begin < image.meta && end > image.meta) {
        return invalid("channel range of a transform");
    }
    let channels = &image.channels[begin..end];
    if channels.iter().any(|c| !c.same_layout(&channels[0])) {
        return invalid("transform of channels with different sizes");
    }
    Ok(())
}

impl Transform {
    pub(super) fn parse(br: &mut BitReader) -> Result<Self> {
        match br.read(2) {
            0 => {
                let begin = begin_channel(br);
                let kind = br.u32([Val(6), Bits(2, 0), Bits(4, 2), Bits(6, 10)]);
                if kind >= 42 {
                    return invalid("colour transform");
                }
                Ok(Transform::Rct { begin, kind })
            }
            1 => {
                let begin = begin_channel(br);
                let count = br.u32([Val(1), Val(3), Val(4), Bits(13, 1)]) as usize;
                let colors =
                    br.u32([Bits(8, 0), Bits(10, 256), Bits(12, 1280), Bits(16, 5376)]) as usize;
                let deltas = br.u32([Val(0), Bits(8, 1), Bits(10, 257), Bits(16, 1281)]) as usize;
                let predictor = br.read(4);
                if predictor >= PREDICTOR_COUNT {
                    return invalid("palette predictor");
                }
                let predictor = predictor as u8;
                Ok(Transform::Palette { begin, count, colors, deltas, predictor })
            }
            2 => {
                let count = br.u32([Val(0), Bits(4, 1), Bits(6, 9), Bits(8, 41)]);
                let steps = (0..count)
                    .map(|_| Squeeze {
                        horizontal: br.bool(),
                        in_place: br.bool(),
                        begin: begin_channel(br),
                        count: br.u32([Val(1), Val(2), Val(3), Bits(4, 4)]) as usize,
                    })
                    .collect();
                Ok(Transform::Squeeze(steps))
            }
            _ => invalid("transform type"),
        }
    }

    /// Changes the list of channels to what is stored in the file.
    pub(super) fn prepare(&mut self, image: &mut Image) -> Result<()> {
        match self {
            Transform::Rct { begin, .. } => check_equal(image, *begin, 3),
            Transform::Palette { begin, count, colors, deltas, .. } => {
                check_equal(image, *begin, *count)?;
                let width = *colors + *deltas;
                if width * *count > MAX_PALETTE_SAMPLES {
                    return Err(Error::Unsupported("huge palette"));
                }
                if *begin >= image.meta {
                    image.meta += 1;
                } else {
                    image.meta = image.meta + 2 - *count;
                }
                image.channels.drain(*begin + 1..*begin + *count);
                image.channels.insert(0, Channel::new(width, *count, -1, -1));
                Ok(())
            }
            Transform::Squeeze(steps) => {
                if steps.is_empty() {
                    *steps = default_squeezes(image)?;
                }
                steps.iter().try_for_each(|step| step.prepare(image))
            }
        }
    }

    /// Memory that the description of the transform takes up.
    pub(super) fn cost(&self) -> usize {
        let steps = if let Transform::Squeeze(steps) = self { steps.capacity() } else { 0 };
        2 * size_of::<Transform>() + steps * size_of::<Squeeze>()
    }

    pub(super) fn undo(
        &self,
        image: &mut Image,
        weighted: &WeightedParams,
        threads: usize,
    ) -> Result<()> {
        match self {
            Transform::Rct { begin, kind } => undo_rct(image, *begin, *kind, threads),
            Transform::Palette { begin, deltas, predictor, .. } => {
                undo_palette(image, *begin, *deltas, *predictor, weighted, threads)
            }
            Transform::Squeeze(steps) => {
                steps.iter().rev().try_for_each(|step| step.undo(image, threads))
            }
        }
    }
}

fn undo_rct(image: &mut Image, begin: usize, kind: u32, threads: usize) -> Result<()> {
    check_equal(image, begin, 3)?;
    let permutation = kind as usize / 7;
    let mix = kind % 7;
    let w = image.channels[begin].w;
    let [a, b, c] = &mut image.channels[begin..begin + 3] else { unreachable!() };
    if mix != 0 && w > 0 {
        let chunk = w * par::rows_per_task(w);
        let tasks = a
            .data
            .chunks_mut(chunk)
            .zip(b.data.chunks_mut(chunk))
            .zip(c.data.chunks_mut(chunk))
            .collect();
        par::for_each(threads, tasks, |((a, b), c): ((&mut [i32], &mut [i32]), &mut [i32])| {
            if mix == 6 {
                // YCoCg
                for ((a, b), c) in a.iter_mut().zip(b).zip(c) {
                    let (y, co, cg) = (*a, *b, *c);
                    let y = y.wrapping_sub(cg >> 1);
                    let green = cg.wrapping_add(y);
                    let blue = y.wrapping_sub(co >> 1);
                    (*a, *b, *c) = (blue.wrapping_add(co), green, blue);
                }
                return;
            }
            for ((a, b), c) in a.iter_mut().zip(b).zip(c) {
                if mix & 1 != 0 {
                    *c = c.wrapping_add(*a);
                }
                match mix >> 1 {
                    1 => *b = b.wrapping_add(*a),
                    2 => *b = b.wrapping_add(a.wrapping_add(*c) >> 1),
                    _ => {}
                }
            }
        });
    }
    // The three results go to these places.
    let places = [
        permutation % 3,
        (permutation + 1 + permutation / 3) % 3,
        (permutation + 2 - permutation / 3) % 3,
    ];
    let taken = [a, b, c].map(std::mem::take);
    for (channel, place) in taken.into_iter().zip(places) {
        image.channels[begin + place] = channel;
    }
    Ok(())
}

/// Looks up channel `c` of a palette entry, including the implicit ones.
fn palette_value(palette: &Channel, index: i32, c: usize, bit_depth: u32) -> i32 {
    let size = palette.w as i64;
    let index = i64::from(index);
    if (0..size).contains(&index) {
        return palette.data[c * palette.w + index as usize];
    }
    if c >= 3 {
        return 0;
    }
    if index < 0 {
        let index = (-(index + 1)) as usize % (1 + 2 * (DELTA_PALETTE.len() - 1));
        let value = DELTA_PALETTE[(index + 1) >> 1][c];
        let value = if index & 1 != 0 { value } else { -value };
        return value << bit_depth.saturating_sub(8);
    }
    let scale = |value: i64| ((value * ((1i64 << bit_depth) - 1)) >> 2) as i32;
    let index = index - size;
    if index < 64 {
        scale((index >> (2 * c)) & 3) + (1 << bit_depth.saturating_sub(3))
    } else {
        scale((index - 64) / [1, 5, 25][c] % 5)
    }
}

fn undo_palette(
    image: &mut Image,
    begin: usize,
    deltas: usize,
    predictor: u8,
    weighted: &WeightedParams,
    threads: usize,
) -> Result<()> {
    if image.meta < 1 || begin + 1 >= image.channels.len() {
        return invalid("palette without channel");
    }
    let palette = image.channels.remove(0);
    let indices = image.channels.remove(begin);
    let count = palette.h;
    let bit_depth = image.bit_depth.min(24);
    let (w, h) = (indices.w, indices.h);
    let simple = deltas == 0 && predictor == PREDICTOR_ZERO;
    let memory = &image.memory;
    let outputs = par::map(threads, count, |c| {
        let mut data = memory.zeros::<i32>(w * h)?;
        if w == 0 {
        } else if simple {
            for (out, &index) in data.iter_mut().zip(&indices.data) {
                let index = if count == 1 { index.clamp(0, palette.w as i32 - 1) } else { index };
                *out = palette_value(&palette, index, c, bit_depth);
            }
        } else {
            let mut state = match predictor {
                PREDICTOR_WEIGHTED => Some(Weighted::with_memory(weighted, w, memory)?),
                _ => None,
            };
            for y in 0..h {
                if let Some(state) = state.as_mut().filter(|_| y > 0) {
                    state.next_row();
                }
                let (row, north, north2) = rows(&mut data, w, y);
                for (x, &index) in indices.row(y).iter().enumerate() {
                    let mut value = palette_value(&palette, index, c, bit_depth);
                    let s = Neighbours::get(row, north, north2, x);
                    let guess = state.as_mut().map_or(0, |state| state.predict(x, &s).0);
                    if i64::from(index) < deltas as i64 {
                        value = value.wrapping_add(predict(predictor, &s, guess) as i32);
                    }
                    row[x] = value;
                    if let Some(state) = &mut state {
                        state.update(x, value);
                    }
                }
            }
        }
        Ok(Channel { data, ..Channel::new(w, h, indices.hshift, indices.vshift) })
    });
    let outputs = outputs.into_iter().collect::<Result<Vec<_>>>()?;
    image.meta = if begin + 1 >= image.meta { image.meta - 1 } else { image.meta + count - 2 };
    image.channels.splice(begin..begin, outputs);
    Ok(())
}

fn default_squeezes(image: &Image) -> Result<Vec<Squeeze>> {
    const MAX_PREVIEW: usize = 8;
    let begin = image.meta;
    let count = image.channels.len() - begin;
    let Some(first) = image.channels.get(begin) else {
        return invalid("squeeze without channels");
    };
    let (mut w, mut h) = (first.w, first.h);
    let mut steps = Vec::new();
    if count > 2 && image.channels[begin + 1].w == w && image.channels[begin + 1].h == h {
        for horizontal in [true, false] {
            steps.push(Squeeze { horizontal, in_place: false, begin: begin + 1, count: 2 });
        }
    }
    let mut push = |horizontal: bool, side: &mut usize| {
        if *side > MAX_PREVIEW {
            steps.push(Squeeze { horizontal, in_place: true, begin, count });
            *side = side.div_ceil(2);
        }
    };
    if w <= h {
        push(false, &mut h);
    }
    while w > MAX_PREVIEW || h > MAX_PREVIEW {
        push(true, &mut w);
        push(false, &mut h);
    }
    Ok(steps)
}

impl Squeeze {
    fn prepare(&self, image: &mut Image) -> Result<()> {
        let end = self.begin + self.count;
        if end > image.channels.len() || image.channels.len() + self.count > MAX_CHANNELS {
            return invalid("channel range of a squeeze");
        }
        if self.begin < image.meta {
            if end > image.meta || !self.in_place {
                return invalid("squeeze of palette channels");
            }
            image.meta += self.count;
        }
        image.charge.grow(self.count * CHANNEL_COST)?;
        let mut residuals = Vec::with_capacity(self.count);
        for channel in &mut image.channels[self.begin..end] {
            if channel.is_empty() || channel.hshift > 30 || channel.vshift > 30 {
                return invalid("squeeze of a tiny channel");
            }
            let mut residual = Channel::new(channel.w, channel.h, channel.hshift, channel.vshift);
            let (side, other, shift) = if self.horizontal {
                (&mut channel.w, &mut residual.w, &mut channel.hshift)
            } else {
                (&mut channel.h, &mut residual.h, &mut channel.vshift)
            };
            *other = *side / 2;
            *side = side.div_ceil(2);
            if *shift >= 0 {
                *shift += 1;
            }
            (residual.hshift, residual.vshift) = (channel.hshift, channel.vshift);
            residuals.push(residual);
        }
        let at = if self.in_place { end } else { image.channels.len() };
        image.channels.splice(at..at, residuals);
        Ok(())
    }

    fn undo(&self, image: &mut Image, threads: usize) -> Result<()> {
        let end = self.begin + self.count;
        let at = if self.in_place { end } else { image.channels.len().saturating_sub(self.count) };
        if at < end || at + self.count > image.channels.len() {
            return invalid("channel range of a squeeze");
        }
        if self.begin < image.meta {
            image.meta -= self.count;
        }
        let residuals: Vec<Channel> = image.channels.drain(at..at + self.count).collect();
        let memory = &image.memory;
        for (channel, residual) in image.channels[self.begin..end].iter_mut().zip(residuals) {
            *channel = if self.horizontal {
                unsqueeze_horizontal(channel, &residual, threads, memory)?
            } else {
                unsqueeze_vertical(channel, &residual, threads, memory)?
            };
        }
        Ok(())
    }
}

/// Guesses the difference of two samples from their average and the values around them.
#[inline(always)]
fn tendency(before: i32, average: i32, next: i32) -> i32 {
    let (b, a, n) = (i64::from(before), i64::from(average), i64::from(next));
    let mut diff = 0;
    if b >= a && a >= n {
        diff = (4 * b - 3 * n - a + 6) / 12;
        if diff - (diff & 1) > 2 * (b - a) {
            diff = 2 * (b - a) + 1;
        }
        if diff + (diff & 1) > 2 * (a - n) {
            diff = 2 * (a - n);
        }
    } else if b <= a && a <= n {
        diff = (4 * b - 3 * n - a - 6) / 12;
        if diff + (diff & 1) < 2 * (b - a) {
            diff = 2 * (b - a) - 1;
        }
        if diff - (diff & 1) < 2 * (a - n) {
            diff = 2 * (a - n);
        }
    }
    diff as i32
}

#[inline(always)]
fn unsqueeze(residual: i32, average: i32, next: i32, before: i32) -> (i32, i32) {
    let diff = residual.wrapping_add(tendency(before, average, next));
    let first = average.wrapping_add(diff / 2);
    (first, first.wrapping_sub(diff))
}

fn shift_down(shift: i32) -> i32 {
    if shift > 0 {
        shift - 1
    } else {
        shift
    }
}

fn unsqueeze_horizontal(
    average: &Channel,
    residual: &Channel,
    threads: usize,
    memory: &Memory,
) -> Result<Channel> {
    let w = average.w + residual.w;
    if average.w != w.div_ceil(2) || average.h != residual.h {
        return invalid("squeezed channel sizes");
    }
    let mut out = Channel::new(w, average.h, shift_down(average.hshift), average.vshift);
    out.allocate(memory)?;
    if w == 0 {
        return Ok(out);
    }
    let rows_per_task = par::rows_per_task(w);
    let tasks = out.data.chunks_mut(w * rows_per_task).enumerate().collect();
    par::for_each(threads, tasks, |(task, chunk): (usize, &mut [i32])| {
        for (i, row) in chunk.chunks_exact_mut(w).enumerate() {
            let y = task * rows_per_task + i;
            let averages = average.row(y);
            let mut before = averages[0];
            let mut pairs = row.chunks_exact_mut(2);
            for (x, (pair, &residual)) in (&mut pairs).zip(residual.row(y)).enumerate() {
                let next = averages.get(x + 1).copied().unwrap_or(averages[x]);
                let (first, second) = unsqueeze(residual, averages[x], next, before);
                pair[0] = first;
                pair[1] = second;
                before = second;
            }
            if let [last] = pairs.into_remainder() {
                *last = averages[average.w - 1];
            }
        }
    });
    Ok(out)
}

fn unsqueeze_vertical(
    average: &Channel,
    residual: &Channel,
    threads: usize,
    memory: &Memory,
) -> Result<Channel> {
    let h = average.h + residual.h;
    if average.h != h.div_ceil(2) || average.w != residual.w {
        return invalid("squeezed channel sizes");
    }
    let w = average.w;
    let mut out = Channel::new(w, h, average.hshift, shift_down(average.vshift));
    out.allocate(memory)?;
    if w == 0 {
        return Ok(out);
    }
    // Each pair of rows depends on the one above, so threads get blocks of columns.
    const COLUMNS: usize = 256;
    let _charge = memory.list::<&mut [i32]>(w.div_ceil(COLUMNS) * (h + 4))?;
    let mut tasks: Vec<Vec<&mut [i32]>> =
        (0..w.div_ceil(COLUMNS)).map(|_| Vec::with_capacity(h)).collect();
    for row in out.data.chunks_exact_mut(w) {
        for (task, piece) in tasks.iter_mut().zip(row.chunks_mut(COLUMNS)) {
            task.push(piece);
        }
    }
    let tasks = tasks.into_iter().enumerate().collect();
    par::for_each(threads, tasks, |(task, mut out): (usize, Vec<&mut [i32]>)| {
        let columns = task * COLUMNS..w.min((task + 1) * COLUMNS);
        let columns = || columns.clone();
        for y in 0..residual.h {
            let averages = &average.row(y)[columns()];
            let next = &average.row((y + 1).min(average.h - 1))[columns()];
            let residuals = &residual.row(y)[columns()];
            let (done, rest) = out.split_at_mut(2 * y);
            let before = done.last().map_or(averages, |row| &**row);
            let [first, second, ..] = rest else { return };
            let n = averages.len();
            let (next, residuals, before) = (&next[..n], &residuals[..n], &before[..n]);
            let (first, second) = (&mut first[..n], &mut second[..n]);
            for x in 0..n {
                (first[x], second[x]) = unsqueeze(residuals[x], averages[x], next[x], before[x]);
            }
        }
        if h % 2 == 1 {
            out[h - 1].copy_from_slice(&average.row(average.h - 1)[columns()]);
        }
    });
    Ok(out)
}
