//! Quantisation of coefficients.
//!
//! The thresholds and adjustments follow libjxl's `enc_group.cc`.

use super::blocks::{round, Tables};
use super::Quantiser;
use crate::color::OpsinInverse;
use crate::vardct::strategy::Strategy;

/// Coefficients that are smaller than this get dropped, for each quarter of a block.
type Thresholds = [f32; 4];

const LARGEST_QUANT: i32 = 256;

pub(super) struct BlockQuantiser<'a> {
    pub(super) tables: &'a Tables,
    pub(super) quantiser: &'a Quantiser,
    /// Whether to adapt the quantisation to the content of blocks
    pub(super) adapt: bool,
}

impl BlockQuantiser<'_> {
    /// Quantises the coefficients of a block into `out`. `quant` may change. `from_y` are the
    /// factors for the prediction of X and B, whose coefficients are changed accordingly.
    pub(super) fn quantise(
        &self,
        strategy: Strategy,
        quant: &mut i32,
        from_y: [f32; 2],
        coefficients: &mut [Vec<f32>; 3],
        out: [&mut [i32]; 3],
    ) {
        let mut thresholds = [0.56, 0.62, 0.62, 0.62];
        if self.adapt {
            let original = *quant;
            let mut largest = 0;
            for c in [1, 0, 2] {
                let mut current = [0.58, 0.64, 0.64, 0.64];
                let mut adjusted = original;
                self.adjust(strategy, c, &coefficients[c], &mut current, &mut adjusted);
                largest = largest.max(adjusted);
                if c == 1 {
                    thresholds = current;
                }
            }
            *quant = largest;
        }
        let [out_x, out_y, out_b] = out;
        self.apply(strategy, 1, *quant, &coefficients[1], thresholds, out_y);

        // X and B get predicted from what the decoder will see.
        let [_, bias, _, numerator] = OpsinInverse::DEFAULT.quant_biases;
        let scale = 1.0 / (self.quantiser.scale() * *quant as f32);
        let [xs, ys, bs] = coefficients;
        let factors = self.tables.factors(strategy, 1);
        for (i, (&value, factor)) in out_y.iter().zip(factors).enumerate() {
            let value = value as f32;
            let value = if value.abs() < 1.5 { value * bias } else { value - numerator / value };
            let y = value * factor * scale;
            ys[i] = y;
            xs[i] -= y * from_y[0];
            bs[i] -= y * from_y[1];
        }
        let (cols, rows) = strategy.size();
        let reduction = if cols * rows >= 4 { 0.007_44 * (cols * rows) as f32 } else { 0.0 };
        let thresholds = [0.58f32, 0.62, 0.62, 0.62].map(|t| (t - reduction).max(0.5));
        self.apply(strategy, 0, *quant, xs, thresholds, out_x);
        self.apply(strategy, 2, *quant, bs, thresholds, out_b);
    }

    fn apply(
        &self,
        strategy: Strategy,
        c: usize,
        quant: i32,
        coefficients: &[f32],
        thresholds: Thresholds,
        out: &mut [i32],
    ) {
        let scale = self.quantiser.scale() * quant as f32 * self.quantiser.channel_scale[c];
        let factors = self.tables.reciprocals(strategy, c);
        let (width, height) = dimensions(strategy);
        let rows = coefficients.chunks_exact(width).zip(factors.chunks_exact(width));
        for (y, (out, (values, factors))) in out.chunks_exact_mut(width).zip(rows).enumerate() {
            let quarter = if y >= height / 2 { 2 } else { 0 };
            for (x, (out, (value, factor))) in
                out.iter_mut().zip(values.iter().zip(factors)).enumerate()
            {
                let threshold = thresholds[quarter + usize::from(x >= width / 2)];
                let value = value * factor * scale;
                let rounded = if value.abs() < 4e6 { round(value) } else { value };
                *out = if value.abs() >= threshold { rounded as i32 } else { 0 };
            }
        }
    }

    /// Changes the quantisation of a block where experience shows that it helps.
    fn adjust(
        &self,
        strategy: Strategy,
        c: usize,
        coefficients: &[f32],
        thresholds: &mut Thresholds,
        quant: &mut i32,
    ) {
        if matches!(strategy.index(), 1..=3 | 12..=17) {
            return;
        }
        let (cols, rows) = strategy.size();
        let (cols, rows) = (cols.max(rows), cols.min(rows));
        let blocks = (cols * rows) as f32;
        let (width, height) = (cols * 8, rows * 8);
        if cols * rows > 1 {
            for threshold in thresholds.iter_mut() {
                *threshold = (*threshold - (0.003 * blocks).min(0.08)).max(0.54);
            }
        }
        let scale = self.quantiser.scale() * *quant as f32 * self.quantiser.channel_scale[c];
        let factors = self.tables.reciprocals(strategy, c);
        // Sums of the values in each quarter, and the largest one that gets dropped
        let mut sums = [0.0f32; 4];
        let mut largest_dropped = [0.0f32; 4];
        let mut highest = 0.0;
        let mut error_sum = 0.0;
        let values = coefficients.chunks_exact(width).zip(factors.chunks_exact(width));
        for (y, (values, factors)) in values.enumerate() {
            let first = if y < rows { cols } else { 0 };
            for x in first..width {
                let quarter = usize::from(y >= height / 2) * 2 + usize::from(x >= width / 2);
                let value = (values[x] * factors[x] * scale).abs();
                if value < thresholds[quarter] {
                    error_sum += value;
                    if c == 1 {
                        largest_dropped[quarter] = largest_dropped[quarter].max(value);
                    }
                    continue;
                }
                let rounded = if value < 4e6 { round(value) } else { value };
                error_sum += (value - rounded).abs();
                if rounded == 0.0 {
                    continue;
                }
                sums[quarter] += rounded;
                let in_corner = y >= 7 * rows && x >= 7 * cols;
                let on_border = y == height - 1 || x == width - 1;
                if in_corner || (on_border && x >= 4 * cols && y >= 4 * rows) {
                    highest += value;
                }
            }
        }
        let sum: f32 = sums.iter().sum();
        if c == 1 && sum * 8.0 < blocks {
            // Keep at least something of blocks that would be entirely flat.
            let lost = |i: usize| sums[i] == 0.0 && largest_dropped[i] > 0.46;
            let original = *quant as f32;
            if (1..4).any(lost) {
                *quant += 1;
            }
            let threshold = |value: f32| 0.9999 * value * *quant as f32 / original;
            if lost(3) {
                thresholds[3] = threshold(largest_dropped[3]);
            } else if lost(1) || lost(2) {
                thresholds[1] = threshold(largest_dropped[1].max(largest_dropped[2]));
                thresholds[2] = thresholds[1];
            } else if lost(0) {
                thresholds[0] = threshold(largest_dropped[0]);
            }
        }
        // High frequencies without lower ones that would hide errors
        let mul = [70.0, 30.0, 60.0][c];
        if mul * highest >= sum + 1.0 {
            *quant = quant.saturating_add((mul * highest / (sum + 1.0)) as i32);
        }
        if strategy.index() == 0 && sum < 11.0 {
            *quant += 1;
        }
        if cols * rows > 1 {
            const ERRORS: [[(f32, f32); 3]; 4] = [
                [
                    (0.220_806_16, 0.274_502_82),
                    (0.457_974_8, 1.125_576_7),
                    (0.298_592_36, 0.989_504_6),
                ],
                [
                    (0.701_094_87, 0.465_216_87),
                    (0.161_852_81, 0.409_458_08),
                    (0.143_876_92, 0.365_819),
                ],
                [
                    (0.114_985_964, 0.280_349_72),
                    (0.446_568_4, 0.918_265_3),
                    (0.105_876_58, 1.558_153_2),
                ],
                [
                    (0.468_496_65, 0.268_731_18),
                    (0.412_390_78, 0.688_637_1),
                    (0.088_667_41, 1.208_218_5),
                ],
            ];
            const NORMALISER: f32 = 2.294_270_8;
            let row = match strategy.index() {
                4 => 0,
                10 | 11 => 1,
                5 => 2,
                _ => 3,
            };
            let (mul_size, mul_sum) = ERRORS[row][c];
            let limit = mul_size * blocks * 64.0 + mul_sum * sum * NORMALISER;
            *quant += ((error_sum * NORMALISER / limit) as i32).clamp(0, 2);
        }
        // Errors are hard to see where a lot is going on.
        let least = sums.iter().copied().fold(f32::INFINITY, f32::min);
        let blocks = blocks as i32;
        let activity =
            if least < 15.0 * blocks as f32 { (least as i32 + blocks / 2) / blocks } else { 15 };
        if c == 1 {
            for threshold in &mut thresholds[1..] {
                *threshold += 0.01 * activity as f32;
            }
        }
        *quant = (*quant).min(LARGEST_QUANT - 1);
        *quant = (*quant - activity).max((*quant / 2).max(4));
    }
}

/// Width and height of the coefficients of a block, whose longer side is horizontal.
fn dimensions(strategy: Strategy) -> (usize, usize) {
    let (cols, rows) = strategy.size();
    (cols.max(rows) * 8, cols.min(rows) * 8)
}
