//! Finds out how the X and B channels can be predicted from Y.
//!
//! Follows libjxl's `enc_chroma_from_luma.cc`.

use super::blocks::{Input, COVERED};
use super::transform::{self, Scratch, MAX_BLOCK};
use crate::encode::headers::Region;
use crate::vardct::strategy::Strategy;

pub(super) struct Correlator<'a> {
    input: &'a Input<'a>,
    scratch: Scratch,
    coefficients: [Vec<f32>; 3],
    /// Y scaled like X, X, Y scaled like B, B
    values: [Vec<f32>; 4],
}

impl<'a> Correlator<'a> {
    pub(super) fn new(input: &'a Input<'a>) -> Self {
        Correlator {
            input,
            scratch: Scratch::new(),
            coefficients: [0, 1, 2].map(|_| vec![0.0; MAX_BLOCK]),
            values: Default::default(),
        }
    }

    /// Finds the best factors for X and B in an area. `block` tells the transform of a block and
    /// how finely it gets quantised.
    pub(super) fn tile(
        &mut self,
        area: Region,
        block: impl Fn(usize, usize) -> (u8, f32),
    ) -> (i8, i8) {
        self.values.iter_mut().for_each(Vec::clear);
        for y in 0..area.h {
            for x in 0..area.w {
                let (kind, scale) = block(x, y);
                if kind & COVERED != 0 {
                    continue;
                }
                let Some(strategy) = Strategy::new(i32::from(kind)) else { continue };
                let (cols, rows) = strategy.size();
                let size = cols * rows * 64;
                for (plane, out) in self.input.planes.iter().zip(&mut self.coefficients) {
                    let samples = &plane.data[((area.y + y) * plane.w + area.x + x) * 8..];
                    let out = &mut out[..size];
                    transform::from_samples(strategy, samples, plane.w, out, &mut self.scratch);
                }
                for (i, (c, table)) in [(1, 0), (0, 0), (1, 2), (2, 2)].into_iter().enumerate() {
                    let factors = self.input.tables.reciprocals(strategy, table);
                    let values = self.coefficients[c][..size].iter().zip(factors);
                    self.values[i].extend(values.map(|(v, factor)| v * factor * scale));
                }
            }
        }
        let [y_for_x, x, y_for_b, b] = &self.values;
        (best_factor(y_for_x, x, 0.0), best_factor(y_for_b, b, 1.0))
    }
}

fn best_factor(luma: &[f32], chroma: &[f32], base: f32) -> i8 {
    if luma.is_empty() {
        return 0;
    }
    const EPS: f32 = 100.0;
    let mut x = 0.0f32;
    // Newton's method; the derivatives are smoothed since the exact ones are noisy.
    for _ in 0..20 {
        let [d, above, below] = derivatives(luma, chroma, base, [x, x + EPS, x - EPS]);
        let second = (above - below) / (2.0 * EPS);
        let step = d / (second + 0.85);
        x -= step.clamp(-20.0, 20.0);
        if step.abs() < 3e-3 {
            break;
        }
    }
    // Small factors tend to do more harm than good.
    let magnitude = (x.abs() - 2.6).max(0.0);
    magnitude.copysign(x).round().clamp(-128.0, 127.0) as i8
}

/// Derivatives of the cost at three positions. The cost of a residual `r` is `(|r| + 1)^2 / 3`.
/// Coefficients whose residual is large at the first position don't count.
fn derivatives(luma: &[f32], chroma: &[f32], base: f32, at: [f32; 3]) -> [f32; 3] {
    const LIMIT: f32 = 100.0;
    let mut sums = [[0.0f32; 8]; 3];
    for (luma, chroma) in luma.chunks_exact(8).zip(chroma.chunks_exact(8)) {
        let slopes: [f32; 8] = std::array::from_fn(|i| luma[i] * (1.0 / 84.0));
        let offsets: [f32; 8] = std::array::from_fn(|i| base * luma[i] - chroma[i]);
        let counts: [bool; 8] =
            std::array::from_fn(|i| (slopes[i] * at[0] + offsets[i]).abs() < LIMIT);
        for (x, sums) in at.iter().zip(&mut sums) {
            for i in 0..8 {
                let v = slopes[i] * x + offsets[i];
                let d = 2.0 / 3.0 * slopes[i] * (v.abs() + 1.0);
                let d = if v < 0.0 { -d } else { d };
                sums[i] += if counts[i] { d } else { 0.0 };
            }
        }
    }
    let ridge = 2e-9 * luma.len() as f32;
    std::array::from_fn(|i| sums[i].iter().sum::<f32>() + ridge * at[i])
}
