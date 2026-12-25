//! Chooses the transforms of the blocks.
//!
//! The estimate of costs, the order of the search and the constants follow libjxl's
//! `enc_ac_strategy.cc`.

use super::transform::{self, MAX_BLOCK};
use crate::render::Plane;
use crate::vardct::dct;
use crate::vardct::quant::QuantTables;
use crate::vardct::strategy::Strategy;

/// Side of a tile in blocks. Transforms don't cross the borders of tiles.
pub(super) const TILE: usize = 8;

/// Marks blocks that belong to a transform which starts elsewhere.
pub(super) const COVERED: u8 = 0x80;

pub(super) const DCT8: u8 = 0;

/// The transforms of a tile.
pub(super) type Tile = [[u8; TILE]; TILE];

/// What the choice depends on.
pub(super) struct Input<'a> {
    pub(super) planes: &'a [Plane; 3],
    pub(super) visibility: &'a Plane,
    /// Desired quantisation of each block
    pub(super) quant: &'a [f32],
    pub(super) tables: &'a Tables,
}

/// Quantisation tables and their reciprocals.
pub(super) struct Tables {
    factors: QuantTables,
    reciprocals: Vec<Vec<f32>>,
}

impl Tables {
    pub(super) fn new() -> Self {
        let factors = QuantTables::library();
        let reciprocals = (0..=20)
            .filter_map(Strategy::new)
            .map(|strategy| {
                let mut table: Vec<f32> = factors.get(strategy).iter().map(|v| 1.0 / v).collect();
                let (cols, rows) = strategy.size();
                let (long, short) = (cols.max(rows), cols.min(rows));
                for channel in table.chunks_exact_mut(long * short * 64) {
                    channel
                        .chunks_exact_mut(long * 8)
                        .take(short)
                        .for_each(|r| r[..long].fill(0.0));
                }
                table
            })
            .collect();
        Tables { factors, reciprocals }
    }

    /// The factors that coefficients get multiplied with when decoding.
    pub(super) fn factors(&self, strategy: Strategy, c: usize) -> &[f32] {
        let table = self.factors.get(strategy);
        &table[c * table.len() / 3..][..table.len() / 3]
    }

    /// The reciprocals of `factors`, but 0 for the low frequencies, which are stored separately.
    pub(super) fn reciprocals(&self, strategy: Strategy, c: usize) -> &[f32] {
        let table = &self.reciprocals[strategy.index()];
        &table[c * table.len() / 3..][..table.len() / 3]
    }
}

/// Weights of the parts of the cost.
struct Costs {
    distance: f32,
    loss: f32,
    zeros: f32,
    delta: f32,
}

impl Costs {
    fn new(distance: f32) -> Self {
        const BIAS: f32 = 0.137_317_43;
        let ratio = (distance + BIAS) / (1.0 + BIAS);
        Costs {
            distance,
            loss: 1.2 * ratio.powf(0.336_778_07),
            zeros: 9.308_906 * ratio.powf(0.509_909_27),
            delta: 10.833_273 * ratio.powf(0.367_029_4),
        }
    }
}

/// How many possibilities to try.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd)]
pub(super) enum Search {
    /// A few ways to transform blocks of 8x8, and larger blocks up to 16x16
    Small,
    /// All ways for 8x8, and larger blocks up to 64x64
    Full,
    /// The same, with more possible positions for large blocks
    Thorough,
}

pub(super) struct Chooser<'a> {
    input: &'a Input<'a>,
    costs: Costs,
    search: Search,
    forward: transform::Scratch,
    inverse: dct::Scratch,
    coefficients: [Vec<f32>; 3],
    errors: [Vec<f32>; 3],
    pixels: Vec<f32>,
    /// Position of the tile and its size, in blocks
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    /// How X and B are predicted
    correlation: [f32; 3],
    tile: Tile,
    /// Cost of the transform that starts at a block
    estimates: [[f32; TILE]; TILE],
}

impl<'a> Chooser<'a> {
    pub(super) fn new(input: &'a Input<'a>, distance: f32, search: Search) -> Self {
        Chooser {
            input,
            costs: Costs::new(distance),
            search,
            forward: transform::Scratch::new(),
            inverse: dct::Scratch::new(),
            coefficients: [0, 1, 2].map(|_| vec![0.0; MAX_BLOCK]),
            errors: [0, 1, 2].map(|_| vec![0.0; MAX_BLOCK]),
            pixels: vec![0.0; MAX_BLOCK],
            x0: 0,
            y0: 0,
            w: 0,
            h: 0,
            correlation: [0.0; 3],
            tile: [[DCT8; TILE]; TILE],
            estimates: [[0.0; TILE]; TILE],
        }
    }

    /// Finds good transforms for the tile that starts at the block `x0`, `y0`.
    pub(super) fn choose(&mut self, x0: usize, y0: usize, correlation: [f32; 3]) -> Tile {
        let (bw, bh) = (self.input.planes[0].w / 8, self.input.planes[0].h / 8);
        (self.x0, self.y0) = (x0, y0);
        (self.w, self.h) = (TILE.min(bw - x0), TILE.min(bh - y0));
        self.correlation = correlation;
        self.tile = [[DCT8; TILE]; TILE];
        self.estimates = [[0.0; TILE]; TILE];
        let favour_small = 1.0 - 0.4 / (self.costs.distance + 1.4);
        for y in 0..self.h {
            for x in 0..self.w {
                let (kind, cost) = self.best_single(x, y);
                self.tile[y][x] = kind;
                self.estimates[y][x] = cost * favour_small;
            }
        }
        self.merge(2);
        if self.search < Search::Full {
            return self.tile;
        }
        self.merge(4);
        self.merge(8);
        for y in 0..self.h.saturating_sub(1) {
            for x in 0..self.w.saturating_sub(1) {
                if (x | y) % 2 != 0 {
                    self.divide(2, x, y);
                }
            }
        }
        let step = if self.search == Search::Thorough { 1 } else { 2 };
        for y in (0..self.h.saturating_sub(3)).step_by(step) {
            for x in (0..self.w.saturating_sub(3)).step_by(step) {
                if (x | y) % 4 != 0 {
                    self.divide(4, x, y);
                }
            }
        }
        self.tile
    }

    /// Tries to use larger transforms for each square of `side` blocks.
    fn merge(&mut self, side: usize) {
        let half = side / 2;
        for y in (0..self.h).step_by(side) {
            for x in (0..self.w).step_by(side) {
                if x + side <= self.w && y + side <= self.h {
                    self.divide(side, x, y);
                } else if x + side <= self.w && y + half <= self.h {
                    self.try_single(side, true, x, y);
                } else if x + half <= self.w && y + side <= self.h {
                    self.try_single(side, false, x, y);
                }
            }
        }
    }

    /// Uses one transform at the border of the image if that is better than what is there.
    fn try_single(&mut self, side: usize, wide: bool, x: usize, y: usize) {
        let [tall_kind, wide_kind, _] = kinds(side);
        let kind = if wide { wide_kind } else { tall_kind };
        let (w, h) = if wide { (side, side / 2) } else { (side / 2, side) };
        let present = self.total(x, y, w, h);
        let cost = self.cost(kind, multipliers(side).0, x, y, present);
        if cost < present {
            self.set(kind, cost, x, y, w, h);
        }
    }

    /// Cost of the present transforms of an area.
    fn total(&self, x: usize, y: usize, w: usize, h: usize) -> f32 {
        self.estimates[y..y + h].iter().flat_map(|row| &row[x..x + w]).sum()
    }

    fn set(&mut self, kind: u8, cost: f32, x: usize, y: usize, w: usize, h: usize) {
        for row in y..y + h {
            self.tile[row][x..x + w].fill(kind | COVERED);
            self.estimates[row][x..x + w].fill(0.0);
        }
        self.tile[y][x] = kind;
        self.estimates[y][x] = cost;
    }

    /// Finds out whether a transform crosses the line between the rows `y - 1` and `y`.
    fn crosses_row(&self, x: usize, y: usize, len: usize) -> bool {
        if y == 0 || y >= self.h {
            return false;
        }
        // Each covered block looks for the first row of its transform.
        (x..x + len).any(|x| {
            let kind = self.tile[y][x];
            kind & COVERED != 0 && self.origin(x, y).1 < y
        })
    }

    fn crosses_column(&self, x: usize, y: usize, len: usize) -> bool {
        if x == 0 || x >= self.w {
            return false;
        }
        (y..y + len).any(|y| {
            let kind = self.tile[y][x];
            kind & COVERED != 0 && self.origin(x, y).0 < x
        })
    }

    /// Where the transform that covers a block starts.
    fn origin(&self, x: usize, y: usize) -> (usize, usize) {
        let kind = self.tile[y][x] & !COVERED;
        let (w, h) = size(kind);
        for oy in (0..=y).rev().take(h) {
            for ox in (0..=x).rev().take(w) {
                if self.tile[oy][ox] == kind {
                    return (ox, oy);
                }
            }
        }
        (x, y)
    }

    /// Compares the present transforms of a square with a single one, and with halves.
    fn divide(&mut self, side: usize, x: usize, y: usize) {
        let half = side / 2;
        if self.crosses_row(x, y, side)
            || self.crosses_row(x, y + side, side)
            || self.crosses_column(x, y, side)
            || self.crosses_column(x + side, y, side)
        {
            return;
        }
        let allow_tall = !self.crosses_column(x + half, y, side);
        let allow_wide = !self.crosses_row(x, y + half, side);
        let [tall, wide, square] = kinds(side);
        let (mul_half, mul_square) = multipliers(side);
        let mut current = [[0.0; 2]; 2];
        for (i, row) in current.iter_mut().enumerate() {
            for (j, sum) in row.iter_mut().enumerate() {
                *sum = self.total(x + j * half, y + i * half, half, half);
            }
        }
        let columns = [0, 1].map(|i| current[0][i] + current[1][i]);
        let rows = [0, 1].map(|i| current[i][0] + current[i][1]);
        let mut talls = [f32::INFINITY; 2];
        let mut wides = [f32::INFINITY; 2];
        for i in 0..2 {
            if allow_tall && self.tile[y][x + i * half] != tall {
                talls[i] = self.cost(tall, mul_half, x + i * half, y, columns[i]);
            }
            if allow_wide && self.tile[y + i * half][x] != wide {
                wides[i] = self.cost(wide, mul_half, x, y + i * half, rows[i]);
            }
        }
        let cost_tall: f32 = (0..2).map(|i| talls[i].min(columns[i])).sum();
        let cost_wide: f32 = (0..2).map(|i| wides[i].min(rows[i])).sum();
        let limit = cost_tall.min(cost_wide);
        let single = self.cost(square, mul_square, x, y, limit);
        if single < cost_tall && single < cost_wide {
            self.set(square, single, x, y, side, side);
        } else if cost_tall < cost_wide {
            for i in 0..2 {
                if talls[i] < columns[i] {
                    self.set(tall, talls[i], x + i * half, y, half, side);
                }
            }
        } else {
            for i in 0..2 {
                if wides[i] < rows[i] {
                    self.set(wide, wides[i], x, y + i * half, side, half);
                }
            }
        }
    }

    /// The best transform for a single block, and its cost.
    fn best_single(&mut self, x: usize, y: usize) -> (u8, f32) {
        /// Transforms and their factors for the cost
        const KINDS: [(u8, f32); 10] = [
            (DCT8, 1.0),
            (3, 1.08 / 0.8),
            (2, 0.95 / 0.8),
            (1, 1.042_754_3 / 0.8),
            (12, 0.859_316_37 / 0.8),
            (13, 0.859_316_37 / 0.8),
            (14, 0.817_794_9 / 0.8),
            (15, 0.817_794_9 / 0.8),
            (16, 0.817_794_9 / 0.8),
            (17, 0.817_794_9 / 0.8),
        ];
        let distance = self.costs.distance;
        let count = if self.search < Search::Full { 4 } else { KINDS.len() };
        let mut best = (DCT8, f32::INFINITY);
        for &(kind, mut mul) in &KINDS[..count] {
            if matches!(kind, 1 | 2) {
                if distance < 5.0 {
                    mul -= 0.4 * (1.0 - distance / 5.0).powi(2);
                }
            } else if kind != DCT8 && distance > 4.0 {
                mul += if distance < 12.0 { 0.5 * 8.0 / (distance - 4.0) } else { 0.5 };
            }
            let cost = self.cost(kind, mul, x, y, best.1);
            if cost < best.1 {
                best = (kind, cost);
            }
        }
        best
    }

    /// Estimates bits and visible errors of a transform. Stops early if the cost is not less than
    /// `limit`; the result is infinite then.
    fn cost(&mut self, kind: u8, mul: f32, x: usize, y: usize, limit: f32) -> f32 {
        let Some(strategy) = Strategy::new(i32::from(kind)) else { return f32::INFINITY };
        let (cols, rows) = strategy.size();
        let blocks = cols * rows;
        let size = blocks * 64;
        let (x, y) = (self.x0 + x, self.y0 + y);
        let stride = self.input.planes[0].w;
        let quants = (0..rows)
            .flat_map(|row| &self.input.quant[(y + row) * (stride / 8) + x..][..cols])
            .copied();
        let quant = if blocks <= 2 {
            quants.fold(0.0, f32::max)
        } else {
            let sum: f32 = quants.map(|q| q.powi(16)).sum();
            (sum / blocks as f32).powf(1.0 / 16.0)
        };
        // Large blocks often have visible errors in the X channel.
        let penalty = |c: usize| {
            if c == 0 && blocks >= 2 {
                1.0 + (blocks as f32 / 8.0).min(3.0)
            } else {
                1.0
            }
        };

        let samples = (y * stride + x) * 8;
        let mut cost = 0.0;
        for c in [1, 0, 2] {
            transform::from_samples(
                strategy,
                &self.input.planes[c].data[samples..],
                stride,
                &mut self.coefficients[c][..size],
                &mut self.forward,
            );
            cost += mul * penalty(c) * self.bits(strategy, c, size, quant);
            if cost >= limit {
                return f32::INFINITY;
            }
        }
        let mut loss = 0.0;
        for c in [1, 0, 2] {
            // The eighth powers of 8.2, 1 and 1.03
            let weight = [20_441_408.0, 1.0, 1.266_770_1][c];
            loss += weight * penalty(c) * self.visible_errors(strategy, c, samples);
            let average = (loss / size as f32).powf(1.0 / 8.0);
            let total = cost + self.costs.loss * average * size as f32 / quant;
            if total >= limit {
                return f32::INFINITY;
            }
            if c == 2 {
                return total;
            }
        }
        f32::INFINITY
    }

    /// Quantises the coefficients of a channel. Returns an estimate of their bits, and stores the
    /// errors.
    fn bits(&mut self, strategy: Strategy, c: usize, size: usize, quant: f32) -> f32 {
        let factor = self.correlation[c];
        let tables = self.input.tables;
        let reciprocals = tables.reciprocals(strategy, c).chunks_exact(8);
        let factors = tables.factors(strategy, c).chunks_exact(8);
        let values = self.coefficients[c][..size].chunks_exact(8);
        let luma = self.coefficients[1][..size].chunks_exact(8);
        let mut roots = [0.0f32; 8];
        let mut nonzeros = [0.0f32; 8];
        for (((errors, values), luma), (reciprocals, factors)) in self.errors[c][..size]
            .chunks_exact_mut(8)
            .zip(values)
            .zip(luma)
            .zip(reciprocals.zip(factors))
        {
            for i in 0..8 {
                let value = (values[i] - luma[i] * factor) * reciprocals[i] * quant;
                let rounded = round(value);
                errors[i] = (value - rounded) * factors[i];
                let magnitude = rounded.abs();
                roots[i] += magnitude.sqrt();
                nonzeros[i] += if magnitude > 0.0 { 1.0 } else { 0.0 };
            }
        }
        let nonzeros = nonzeros.iter().sum::<f32>() as u32;
        // Bits for the number of nonzero coefficients
        let bits = log2_ceil(nonzeros + 1) + 1;
        self.costs.delta * roots.iter().sum::<f32>()
            + self.costs.zeros * (log2_ceil(bits + 17) + bits) as f32
    }

    /// The sum of the eighth powers of the errors of a channel after the inverse transform.
    /// `start` is the index of the first sample.
    fn visible_errors(&mut self, strategy: Strategy, c: usize, start: usize) -> f32 {
        let (cols, rows) = strategy.size();
        let (width, height) = (cols * 8, rows * 8);
        let mut targets: [&mut [f32]; 64] = std::array::from_fn(|_| &mut [][..]);
        for (slot, row) in targets.iter_mut().zip(self.pixels.chunks_exact_mut(width)) {
            *slot = row;
        }
        let target = dct::Target { rows: &mut targets[..height], x: 0 };
        dct::to_samples(strategy, &mut self.errors[c][..width * height], target, &mut self.inverse);
        let offset = [12.0, 0.0, 4.0][c];
        let mut sums = [0.0f32; 8];
        let visibility = self.input.visibility.data[start..].chunks(self.input.visibility.w);
        for (row, visibility) in self.pixels.chunks_exact(width).take(height).zip(visibility) {
            for (errors, visibility) in row.chunks_exact(8).zip(visibility.chunks_exact(8)) {
                for i in 0..8 {
                    let error = errors[i] * (visibility[i] + offset);
                    // Without the summand, powers of tiny errors would be subnormal, and slow.
                    let square = error * error + 1e-9;
                    let fourth = square * square;
                    sums[i] += fourth * fourth;
                }
            }
        }
        sums.iter().sum()
    }
}

/// Factors for the costs of the two halves of a square, and of the whole square.
fn multipliers(side: usize) -> (f32, f32) {
    match side {
        2 => (1.21, 1.34),
        4 => (1.49, 1.48),
        _ => (2.25, 2.25),
    }
}

/// The transforms for the tall and the wide half of a square of blocks, and for the square.
fn kinds(side: usize) -> [u8; 3] {
    match side {
        2 => [6, 7, 4],
        4 => [10, 11, 5],
        _ => [19, 20, 18],
    }
}

pub(super) fn size(kind: u8) -> (usize, usize) {
    Strategy::new(i32::from(kind & !COVERED)).map_or((1, 1), Strategy::size)
}

/// Rounds a number whose magnitude is less than 2^22.
#[inline(always)]
pub(super) fn round(v: f32) -> f32 {
    const SHIFT: f32 = 12_582_912.0;
    (v + SHIFT) - SHIFT
}

fn log2_ceil(v: u32) -> u32 {
    v.next_power_of_two().trailing_zeros()
}
