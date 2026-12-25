//! Inverse transforms from coefficients to samples.

use super::strategy::Strategy;
use crate::tables::AFV_BASIS;
use std::f64::consts::{PI, SQRT_2};
use std::sync::OnceLock;

/// The largest number of coefficients of a block.
pub(crate) const MAX_BLOCK: usize = 256 * 256;

/// Buffers for the transforms.
pub(crate) struct Scratch {
    block: Vec<f32>,
    lanes: Vec<[f32; 8]>,
    small: Vec<[f32; 4]>,
}

impl Scratch {
    pub(crate) fn new() -> Self {
        Scratch {
            block: vec![0.0; MAX_BLOCK],
            lanes: vec![[0.0; 8]; 256 * 3],
            small: vec![[0.0; 4]; 8 * 3],
        }
    }
}

/// `1 / (2 cos((i + 0.5) pi / n))` for `n = 2^(k + 1)`.
pub(crate) fn multipliers(n: usize) -> &'static [f32] {
    static TABLES: OnceLock<Vec<Vec<f32>>> = OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        (0..8)
            .map(|k| {
                let n = 2usize << k;
                let angle = |i: usize| (i as f64 + 0.5) * PI / n as f64;
                (0..n / 2).map(|i| (0.5 / angle(i).cos()) as f32).collect()
            })
            .collect()
    });
    &tables[n.trailing_zeros() as usize - 1]
}

/// `multipliers(4)`
#[inline(always)]
pub(crate) fn multipliers_4() -> [f32; 2] {
    [0.541_196_1, 1.306_563]
}

/// One-dimensional inverse DCT of several signals at once.
fn idct<const L: usize>(data: &mut [[f32; L]], tmp: &mut [[f32; L]]) {
    let n = data.len();
    if n <= 1 {
        return;
    }
    if n == 2 {
        for l in 0..L {
            let (a, b) = (data[0][l], data[1][l]);
            data[0][l] = a + b;
            data[1][l] = a - b;
        }
        return;
    }
    if let [a, b, c, d] = data {
        let muls = multipliers_4();
        for l in 0..L {
            let (x, y) = (a[l] + c[l], a[l] - c[l]);
            let (first, sum) = (b[l] * SQRT_2 as f32, d[l] + b[l]);
            let (u, v) = ((first + sum) * muls[0], (first - sum) * muls[1]);
            (a[l], b[l], c[l], d[l]) = (x + u, y + v, y - v, x - u);
        }
        return;
    }
    let half = n / 2;
    let (work, rest) = tmp.split_at_mut(n);
    let (even, odd) = work.split_at_mut(half);
    for (pair, (even, odd)) in data.chunks_exact(2).zip(even.iter_mut().zip(odd.iter_mut())) {
        *even = pair[0];
        *odd = pair[1];
    }
    for i in (1..half).rev() {
        let previous = odd[i - 1];
        for l in 0..L {
            odd[i][l] += previous[l];
        }
    }
    for value in &mut odd[0] {
        *value *= SQRT_2 as f32;
    }
    idct(even, rest);
    idct(odd, rest);
    let (first, second) = data.split_at_mut(half);
    let outputs = first.iter_mut().zip(second.iter_mut().rev());
    for (((first, second), (even, odd)), &mul) in
        outputs.zip(even.iter().zip(odd.iter())).zip(multipliers(n))
    {
        for l in 0..L {
            let odd = odd[l] * mul;
            first[l] = even[l] + odd;
            second[l] = even[l] - odd;
        }
    }
}

/// Inverse DCT of each column of `block`, which has `width` columns.
fn idct_columns(block: &mut [f32], width: usize, scratch: (&mut [[f32; 8]], &mut [[f32; 4]])) {
    if width % 8 == 0 {
        idct_columns_by(block, width, scratch.0);
    } else {
        idct_columns_by(block, width, scratch.1);
    }
}

fn idct_columns_by<const L: usize>(block: &mut [f32], width: usize, lanes: &mut [[f32; L]]) {
    let height = block.len() / width;
    let (column, tmp) = lanes.split_at_mut(height);
    for x in (0..width).step_by(L) {
        for (lane, row) in column.iter_mut().zip(block.chunks_exact(width)) {
            lane.copy_from_slice(&row[x..x + L]);
        }
        idct(column, tmp);
        for (lane, row) in column.iter().zip(block.chunks_exact_mut(width)) {
            row[x..x + L].copy_from_slice(lane);
        }
    }
}

pub(crate) fn transpose(from: &[f32], width: usize, to: &mut [f32]) {
    let height = from.len() / width;
    if width % 8 != 0 || height % 8 != 0 {
        for (y, row) in from.chunks_exact(width).enumerate() {
            for (x, &value) in row.iter().enumerate() {
                to[x * height + y] = value;
            }
        }
        return;
    }
    // Small tiles keep the memory accesses local.
    for (y0, rows) in from.chunks_exact(width * 8).enumerate() {
        for x0 in 0..width / 8 {
            let tile: [[f32; 8]; 8] = std::array::from_fn(|y| {
                let mut row = [0.0; 8];
                row.copy_from_slice(&rows[y * width + x0 * 8..][..8]);
                row
            });
            let out = &mut to[x0 * 8 * height + y0 * 8..][..7 * height + 8];
            for (x, out) in out.chunks_mut(height).enumerate() {
                let row: [f32; 8] = std::array::from_fn(|y| tile[y][x & 7]);
                out[..8].copy_from_slice(&row);
            }
        }
    }
}

/// Two-dimensional inverse DCT. The longer side of `block` is horizontal; the result has `rows`
/// rows. Overwrites the coefficients with the samples.
fn idct_2d(block: &mut [f32], rows: usize, cols: usize, scratch: &mut Scratch) {
    let Scratch { block: other, lanes, small } = scratch;
    let other = &mut other[..rows * cols];
    if rows < cols {
        transpose(block, cols, other);
        idct_columns(other, rows, (&mut *lanes, &mut *small));
        transpose(other, rows, block);
        idct_columns(block, cols, (lanes, small));
    } else {
        idct_columns(block, rows, (&mut *lanes, &mut *small));
        transpose(block, rows, other);
        idct_columns(other, cols, (lanes, small));
        block.copy_from_slice(other);
    }
}

/// Fills in the lowest frequencies of a block. `lf` holds one value per 8x8 block, row by row.
pub(crate) fn lowest_frequencies(strategy: Strategy, lf: &mut [f32], out: &mut [f32]) {
    let (cols, rows) = strategy.size();
    if rows * cols == 1 {
        out[0] = lf[0];
        return;
    }
    static MATRICES: OnceLock<Vec<Vec<f32>>> = OnceLock::new();
    let matrices = MATRICES.get_or_init(|| (0..6).map(|k| lf_matrix(1 << k)).collect());
    let horizontal = &matrices[cols.trailing_zeros() as usize];
    let vertical = &matrices[rows.trailing_zeros() as usize];
    // Horizontal pass
    let mut middle = [0.0f32; 32 * 32];
    for y in 0..rows {
        for u in 0..cols {
            let basis = &horizontal[u * cols..][..cols];
            middle[y * cols + u] =
                basis.iter().zip(&lf[y * cols..][..cols]).map(|(a, b)| a * b).sum();
        }
    }
    let stride = 8 * rows.max(cols);
    for v in 0..rows {
        let basis = &vertical[v * rows..][..rows];
        let mut sums = [0.0f32; 32];
        for (y, &factor) in basis.iter().enumerate() {
            for (sum, value) in sums[..cols].iter_mut().zip(&middle[y * cols..]) {
                *sum += factor * value;
            }
        }
        for (u, &sum) in sums[..cols].iter().enumerate() {
            let at = if rows < cols { v * stride + u } else { u * stride + v };
            out[at] = sum;
        }
    }
}

/// The matrix that turns averages of `n` blocks into the lowest frequencies of `8 n` samples.
fn lf_matrix(n: usize) -> Vec<f32> {
    let mut matrix = Vec::with_capacity(n * n);
    for u in 0..n {
        let angle = u as f64 * PI / (8 * n) as f64;
        let scale = 1.0 / ((angle / 2.0).cos() * angle.cos() * (2.0 * angle).cos());
        let norm = if u == 0 { 1.0 } else { SQRT_2 };
        for x in 0..n {
            let basis = ((x as f64 + 0.5) * u as f64 * PI / n as f64).cos();
            matrix.push((basis * norm * scale / n as f64) as f32);
        }
    }
    matrix
}

/// Where the samples of a block go.
pub(crate) struct Target<'a, 'b> {
    pub(crate) rows: &'a mut [&'b mut [f32]],
    pub(crate) x: usize,
}

impl Target<'_, '_> {
    fn put(&mut self, x: usize, y: usize, block: &[f32], width: usize) {
        for (row, samples) in self.rows[y..].iter_mut().zip(block.chunks_exact(width)) {
            row[self.x + x..][..width].copy_from_slice(samples);
        }
    }
}

/// Sums and differences of the four lowest coefficients.
fn hadamard(c: &[f32]) -> [f32; 4] {
    let (a, b, c, d) = (c[0], c[1], c[8], c[9]);
    [a + b + c + d, a + b - c - d, a - b + c - d, a - b - c + d]
}

/// Turns coefficients into samples. The coefficients get overwritten.
pub(crate) fn to_samples(
    strategy: Strategy,
    c: &mut [f32],
    mut target: Target,
    scratch: &mut Scratch,
) {
    match strategy.index() {
        1 => {
            // Coefficients are samples relative to one of them.
            let averages = hadamard(c);
            for (i, average) in averages.into_iter().enumerate() {
                let (x0, y0) = (i % 2, i / 2);
                let mut block: [f32; 16] =
                    std::array::from_fn(|k| c[(y0 + k / 4 * 2) * 8 + x0 + k % 4 * 2]);
                let base = average - block[1..].iter().sum::<f32>() / 16.0;
                block[0] = block[5];
                block[5] = 0.0;
                for value in &mut block {
                    *value += base;
                }
                target.put(x0 * 4, y0 * 4, &block, 4);
            }
        }
        2 => {
            for half in [1, 2, 4] {
                let mut out = [0.0; 64];
                for y in 0..half {
                    for x in 0..half {
                        let (a, b) = (c[y * 8 + x], c[y * 8 + half + x]);
                        let (d, e) = (c[(y + half) * 8 + x], c[(y + half) * 8 + half + x]);
                        out[y * 16 + x * 2] = a + b + d + e;
                        out[y * 16 + x * 2 + 1] = a + b - d - e;
                        out[y * 16 + 8 + x * 2] = a - b + d - e;
                        out[y * 16 + 8 + x * 2 + 1] = a - b - d + e;
                    }
                }
                for y in 0..2 * half {
                    c[y * 8..][..2 * half].copy_from_slice(&out[y * 8..][..2 * half]);
                }
            }
            target.put(0, 0, &c[..64], 8);
        }
        3 => {
            for (i, average) in hadamard(c).into_iter().enumerate() {
                let (x0, y0) = (i % 2, i / 2);
                let mut block: [f32; 16] =
                    std::array::from_fn(|k| c[(y0 + k / 4 * 2) * 8 + x0 + k % 4 * 2]);
                block[0] = average;
                idct_2d(&mut block, 4, 4, scratch);
                target.put(x0 * 4, y0 * 4, &block, 4);
            }
        }
        kind @ (12 | 13) => {
            for (i, average) in [c[0] + c[8], c[0] - c[8]].into_iter().enumerate() {
                let mut block: [f32; 32] = std::array::from_fn(|k| c[(i + k / 8 * 2) * 8 + k % 8]);
                block[0] = average;
                if kind == 12 {
                    idct_2d(&mut block, 4, 8, scratch);
                    target.put(0, i * 4, &block, 8);
                } else {
                    idct_2d(&mut block, 8, 4, scratch);
                    target.put(i * 4, 0, &block, 4);
                }
            }
        }
        kind @ 14..=17 => afv_to_samples(kind - 14, c, target, scratch),
        _ => {
            let (cols, rows) = strategy.size();
            idct_2d(c, rows * 8, cols * 8, scratch);
            target.put(0, 0, c, cols * 8);
        }
    }
}

/// A transform with one corner that is separate from the rest.
fn afv_to_samples(kind: usize, c: &[f32], mut target: Target, scratch: &mut Scratch) {
    let (right, bottom) = (kind % 2, kind / 2);
    // The corner
    let mut corner: [f32; 16] = std::array::from_fn(|k| c[k / 4 * 16 + k % 4 * 2]);
    corner[0] = (c[0] + c[8] + c[1]) * 4.0;
    let mut samples = [0.0f32; 16];
    for (&value, basis) in corner.iter().zip(&AFV_BASIS) {
        for (sample, factor) in samples.iter_mut().zip(basis) {
            *sample += value * factor;
        }
    }
    let flipped: [f32; 16] = std::array::from_fn(|k| {
        let x = if right == 1 { 3 - k % 4 } else { k % 4 };
        let y = if bottom == 1 { 3 - k / 4 } else { k / 4 };
        samples[y * 4 + x]
    });
    target.put(right * 4, bottom * 4, &flipped, 4);
    // The square next to it
    let mut square: [f32; 16] = std::array::from_fn(|k| c[k / 4 * 16 + k % 4 * 2 + 1]);
    square[0] = c[0] + c[8] - c[1];
    idct_2d(&mut square, 4, 4, scratch);
    target.put(4 - right * 4, bottom * 4, &square, 4);
    // The other half
    let mut half: [f32; 32] = std::array::from_fn(|k| c[(1 + k / 8 * 2) * 8 + k % 8]);
    half[0] = c[0] - c[8];
    idct_2d(&mut half, 4, 8, scratch);
    target.put(0, 4 - bottom * 4, &half, 8);
}
