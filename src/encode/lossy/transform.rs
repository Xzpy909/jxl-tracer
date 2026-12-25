//! Transforms from samples to coefficients: the inverse of `vardct::dct`.

use crate::tables::AFV_BASIS;
use crate::vardct::dct::{multipliers, multipliers_4, transpose};
use crate::vardct::strategy::Strategy;
use std::f64::consts::{PI, SQRT_2};
use std::sync::OnceLock;

/// The largest number of coefficients of the blocks that the encoder uses.
pub(super) const MAX_BLOCK: usize = 64 * 64;

/// Buffers for the transforms.
pub(super) struct Scratch {
    block: Vec<f32>,
    lanes: Vec<[f32; 8]>,
    small: Vec<[f32; 4]>,
}

impl Scratch {
    pub(super) fn new() -> Self {
        Scratch {
            block: vec![0.0; MAX_BLOCK],
            lanes: vec![[0.0; 8]; 64 * 3],
            small: vec![[0.0; 4]; 8 * 3],
        }
    }
}

/// One-dimensional DCT of several signals at once, without the factor `1 / n`.
fn dct<const L: usize>(data: &mut [[f32; L]], tmp: &mut [[f32; L]]) {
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
            let (x, u) = (a[l] + d[l], (a[l] - d[l]) * muls[0]);
            let (y, v) = (b[l] + c[l], (b[l] - c[l]) * muls[1]);
            let (sum, difference) = (u + v, u - v);
            a[l] = x + y;
            b[l] = sum * SQRT_2 as f32 + difference;
            c[l] = x - y;
            d[l] = difference;
        }
        return;
    }
    let half = n / 2;
    let (work, rest) = tmp.split_at_mut(n);
    let (even, odd) = work.split_at_mut(half);
    let (first, second) = data.split_at(half);
    let inputs = first.iter().zip(second.iter().rev());
    for (((first, second), (even, odd)), &mul) in
        inputs.zip(even.iter_mut().zip(odd.iter_mut())).zip(multipliers(n))
    {
        for l in 0..L {
            even[l] = first[l] + second[l];
            odd[l] = (first[l] - second[l]) * mul;
        }
    }
    dct(even, rest);
    dct(odd, rest);
    for value in &mut odd[0] {
        *value *= SQRT_2 as f32;
    }
    for i in 0..half - 1 {
        let next = odd[i + 1];
        for l in 0..L {
            odd[i][l] += next[l];
        }
    }
    for (pair, (even, odd)) in data.chunks_exact_mut(2).zip(even.iter().zip(odd.iter())) {
        pair[0] = *even;
        pair[1] = *odd;
    }
}

/// DCT of each column of `block`, which has `width` columns.
fn dct_columns(block: &mut [f32], width: usize, scratch: (&mut [[f32; 8]], &mut [[f32; 4]])) {
    if width % 8 == 0 {
        dct_columns_by(block, width, scratch.0);
    } else {
        dct_columns_by(block, width, scratch.1);
    }
}

fn dct_columns_by<const L: usize>(block: &mut [f32], width: usize, lanes: &mut [[f32; L]]) {
    let height = block.len() / width;
    let scale = 1.0 / height as f32;
    let (column, tmp) = lanes.split_at_mut(height);
    for x in (0..width).step_by(L) {
        for (lane, row) in column.iter_mut().zip(block.chunks_exact(width)) {
            lane.copy_from_slice(&row[x..x + L]);
        }
        dct(column, tmp);
        for (lane, row) in column.iter().zip(block.chunks_exact_mut(width)) {
            for (out, value) in row[x..x + L].iter_mut().zip(lane) {
                *out = value * scale;
            }
        }
    }
}

/// Two-dimensional DCT of a block with `rows` rows. The longer side of the result is horizontal.
fn dct_2d(block: &mut [f32], rows: usize, cols: usize, scratch: &mut Scratch) {
    let Scratch { block: other, lanes, small } = scratch;
    let other = &mut other[..rows * cols];
    dct_columns(block, cols, (&mut *lanes, &mut *small));
    transpose(block, cols, other);
    dct_columns(other, rows, (lanes, small));
    if rows < cols {
        transpose(other, rows, block);
    } else {
        block.copy_from_slice(other);
    }
}

/// Turns the averages of the four quarters of a block into the lowest coefficients.
fn store_averages([a, b, c, d]: [f32; 4], out: &mut [f32]) {
    out[0] = (a + b + c + d) * 0.25;
    out[1] = (a + b - c - d) * 0.25;
    out[8] = (a - b + c - d) * 0.25;
    out[9] = (a - b - c + d) * 0.25;
}

/// Computes the coefficients of the block at the start of `samples`, whose rows are `stride`
/// apart.
pub(super) fn from_samples(
    strategy: Strategy,
    samples: &[f32],
    stride: usize,
    out: &mut [f32],
    scratch: &mut Scratch,
) {
    let quarter = |i: usize| -> [f32; 16] {
        std::array::from_fn(|k| samples[(i / 2 * 4 + k / 4) * stride + i % 2 * 4 + k % 4])
    };
    match strategy.index() {
        1 => {
            let averages = std::array::from_fn(|i| {
                let block = quarter(i);
                let base = block[5];
                for (k, &value) in block.iter().enumerate() {
                    out[(i / 2 + k / 4 * 2) * 8 + i % 2 + k % 4 * 2] = value - base;
                }
                // The place of the sample that the others are relative to
                out[(i / 2 + 2) * 8 + i % 2 + 2] = block[0] - base;
                block.iter().sum::<f32>() / 16.0
            });
            store_averages(averages, out);
        }
        2 => {
            for (row, samples) in out.chunks_exact_mut(8).zip(samples.chunks(stride)) {
                row.copy_from_slice(&samples[..8]);
            }
            for half in [4, 2, 1] {
                let mut c = [0.0; 64];
                for y in 0..half {
                    for x in 0..half {
                        let at = y * 16 + x * 2;
                        let (a, b, d, e) = (out[at], out[at + 1], out[at + 8], out[at + 9]);
                        c[y * 8 + x] = (a + b + d + e) * 0.25;
                        c[y * 8 + half + x] = (a + b - d - e) * 0.25;
                        c[(y + half) * 8 + x] = (a - b + d - e) * 0.25;
                        c[(y + half) * 8 + half + x] = (a - b - d + e) * 0.25;
                    }
                }
                for y in 0..2 * half {
                    out[y * 8..][..2 * half].copy_from_slice(&c[y * 8..][..2 * half]);
                }
            }
        }
        3 => {
            let averages = std::array::from_fn(|i| {
                let mut block = quarter(i);
                dct_2d(&mut block, 4, 4, scratch);
                for (k, &value) in block.iter().enumerate() {
                    out[(i / 2 + k / 4 * 2) * 8 + i % 2 + k % 4 * 2] = value;
                }
                block[0]
            });
            store_averages(averages, out);
        }
        kind @ (12 | 13) => {
            let [a, b] = std::array::from_fn(|i| {
                let mut block: [f32; 32];
                if kind == 12 {
                    block = std::array::from_fn(|k| samples[(i * 4 + k / 8) * stride + k % 8]);
                    dct_2d(&mut block, 4, 8, scratch);
                } else {
                    block = std::array::from_fn(|k| samples[k / 4 * stride + i * 4 + k % 4]);
                    dct_2d(&mut block, 8, 4, scratch);
                }
                for (k, &value) in block.iter().enumerate() {
                    out[(i + k / 8 * 2) * 8 + k % 8] = value;
                }
                block[0]
            });
            out[0] = (a + b) * 0.5;
            out[8] = (a - b) * 0.5;
        }
        kind @ 14..=17 => {
            let (right, bottom) = ((kind - 14) % 2, (kind - 14) / 2);
            // The corner
            let block = quarter(bottom * 2 + right);
            let flipped: [f32; 16] = std::array::from_fn(|k| {
                let x = if right == 1 { 3 - k % 4 } else { k % 4 };
                let y = if bottom == 1 { 3 - k / 4 } else { k / 4 };
                block[y * 4 + x]
            });
            for (k, basis) in AFV_BASIS.iter().enumerate() {
                out[k / 4 * 16 + k % 4 * 2] = basis.iter().zip(&flipped).map(|(a, b)| a * b).sum();
            }
            let corner = out[0] * 0.25;
            // The square next to it
            let mut block = quarter(bottom * 2 + 1 - right);
            dct_2d(&mut block, 4, 4, scratch);
            for (k, &value) in block.iter().enumerate() {
                out[k / 4 * 16 + k % 4 * 2 + 1] = value;
            }
            let square = block[0];
            // The other half
            let y0 = 4 - bottom * 4;
            let mut block: [f32; 32] =
                std::array::from_fn(|k| samples[(y0 + k / 8) * stride + k % 8]);
            dct_2d(&mut block, 4, 8, scratch);
            for (k, &value) in block.iter().enumerate() {
                out[(1 + k / 8 * 2) * 8 + k % 8] = value;
            }
            let (near, far) = ((corner + square) * 0.5, block[0]);
            out[0] = (near + far) * 0.5;
            out[1] = (corner - square) * 0.5;
            out[8] = (near - far) * 0.5;
        }
        _ => {
            let (cols, rows) = strategy.size();
            let out = &mut out[..cols * rows * 64];
            for (row, samples) in out.chunks_exact_mut(cols * 8).zip(samples.chunks(stride)) {
                row.copy_from_slice(&samples[..cols * 8]);
            }
            dct_2d(out, rows * 8, cols * 8, scratch);
        }
    }
}

/// Computes the average of each 8x8 block from the coefficients, row by row: the inverse of
/// `vardct::dct::lowest_frequencies`.
pub(super) fn averages(strategy: Strategy, coefficients: &[f32], out: &mut [f32]) {
    let (cols, rows) = strategy.size();
    if rows * cols == 1 {
        out[0] = coefficients[0];
        return;
    }
    static MATRICES: OnceLock<Vec<Vec<f32>>> = OnceLock::new();
    let matrices = MATRICES.get_or_init(|| (0..4).map(|k| average_matrix(1 << k)).collect());
    let horizontal = &matrices[cols.trailing_zeros() as usize];
    let vertical = &matrices[rows.trailing_zeros() as usize];
    let stride = 8 * rows.max(cols);
    for y in 0..rows {
        for x in 0..cols {
            let mut sum = 0.0;
            for (v, &a) in vertical[y * rows..][..rows].iter().enumerate() {
                for (u, &b) in horizontal[x * cols..][..cols].iter().enumerate() {
                    let at = if rows < cols { v * stride + u } else { u * stride + v };
                    sum += a * b * coefficients[at];
                }
            }
            out[y * cols + x] = sum;
        }
    }
}

/// The matrix that turns the lowest frequencies of `8 n` samples into averages of `n` blocks.
fn average_matrix(n: usize) -> Vec<f32> {
    let mut matrix = Vec::with_capacity(n * n);
    for x in 0..n {
        for u in 0..n {
            let angle = u as f64 * PI / (8 * n) as f64;
            let scale = (angle / 2.0).cos() * angle.cos() * (2.0 * angle).cos();
            let norm = if u == 0 { 1.0 } else { SQRT_2 };
            let basis = ((x as f64 + 0.5) * u as f64 * PI / n as f64).cos();
            matrix.push((basis * norm * scale) as f32);
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vardct::dct;

    #[test]
    fn transforms_are_inverse() {
        let mut scratch = Scratch::new();
        let mut inverse = dct::Scratch::new();
        for strategy in (0..=20).filter_map(Strategy::new) {
            let (cols, rows) = strategy.size();
            let (w, h) = (cols * 8, rows * 8);
            let samples: Vec<f32> =
                (0..w * h).map(|i| (i * 7919 % 101) as f32 / 101.0 + i as f32 * 1e-3).collect();
            let mut coefficients = vec![0.0; w * h];
            from_samples(strategy, &samples, w, &mut coefficients, &mut scratch);

            let mut means = vec![0.0; cols * rows];
            averages(strategy, &coefficients, &mut means);
            let mut lowest = vec![0.0; w * h];
            dct::lowest_frequencies(strategy, &mut means, &mut lowest);
            let side = 8 * rows.max(cols);
            for i in 0..rows * cols {
                let at = i / rows.max(cols) * side + i % rows.max(cols);
                assert!((lowest[at] - coefficients[at]).abs() < 1e-4, "{strategy:?}");
            }

            let mut out = vec![0.0; w * h];
            let mut targets: Vec<&mut [f32]> = out.chunks_exact_mut(w).collect();
            let target = dct::Target { rows: &mut targets, x: 0 };
            dct::to_samples(strategy, &mut coefficients, target, &mut inverse);
            for (a, b) in out.iter().zip(&samples) {
                assert!((a - b).abs() < 1e-4, "{strategy:?}: {a} instead of {b}");
            }
        }
    }
}
