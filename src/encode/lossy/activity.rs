//! Decides how finely each block gets quantised, from how much detail hides errors there.
//!
//! The model and its constants come from libjxl's `enc_adaptive_quantization.cc`.

use crate::par;
use crate::render::{tasks3, Plane};

/// `ln(2)`
const LN2: f32 = std::f32::consts::LN_2;
const LIMIT_FOR_GAMMA: f32 = 1e5;
const GAMMA_NUMERATOR: f32 = 18.658_094 / 73.377_13 * LN2 * 3.0 * 226.772_16;
const GAMMA_DENOMINATOR: f32 = LN2 * 226.772_16;
const GAMMA_OFFSET: f32 = 7.782_599 * LN2 + 1e-2;

/// How fast the perceived brightness changes with a value of XYB.
#[inline(always)]
fn sensitivity(v: f32) -> f32 {
    let v = v.clamp(0.0, LIMIT_FOR_GAMMA);
    (GAMMA_DENOMINATOR * v * v * v + GAMMA_OFFSET) / (GAMMA_NUMERATOR * v * v + 1e-2)
}

pub(super) struct Activity {
    /// Desired quantisation of each block; larger is finer.
    pub(super) quant: Vec<f32>,
    /// How visible errors are at each sample
    pub(super) visibility: Plane,
}

/// `planes` are in XYB, and the size is a multiple of 8.
pub(super) fn analyse(planes: &[Plane; 3], distance: f32, scale: f32, threads: usize) -> Activity {
    let (w, h) = (planes[1].w, planes[1].h);
    let luma = &planes[1];
    let mut visibility = Plane::new(w, h);
    // Averages of 4x4 samples
    let mut detail = Plane::new(w / 4, h / 4);
    let tasks: Vec<_> =
        visibility.data.chunks_mut(w * 4).zip(detail.data.chunks_mut(w / 4)).enumerate().collect();
    par::for_each(threads, tasks, |(task, (visibility, detail))| {
        let mut sums = vec![0.0f32; w];
        for (i, out) in visibility.chunks_exact_mut(w).enumerate() {
            let y = task * 4 + i;
            let row = luma.row(y);
            let above = luma.row(y.saturating_sub(1));
            let below = luma.row((y + 1).min(h - 1));
            let mut set = |x: usize, left: f32, right: f32| {
                let base = 0.25 * (above[x] + below[x] + left + right);
                let difference = (sensitivity(row[x] + 0.019) * (row[x] - base)).abs();
                out[x] = difference;
                // Squares get large quickly, so there is a limit.
                let square = (difference * difference).min(0.2);
                sums[x] += 0.25 * (square * 145_487.35 + 27.505_837).sqrt();
            };
            set(0, row[0], row[1]);
            for (x, sides) in row.windows(3).enumerate() {
                set(x + 1, sides[0], sides[2]);
            }
            set(w - 1, row[w - 2], row[w - 1]);
            for value in out {
                *value = 1.0 / (value.ln_1p() + 0.01);
            }
        }
        for (out, sums) in detail.iter_mut().zip(sums.chunks_exact(4)) {
            *out = sums.iter().sum::<f32>() * 0.25;
        }
    });
    let mut planes_of_visibility = [visibility];
    let weights = Kernel::new([0.364_911_25, 0.05, 0.168_888_8, 0.221_069_18, 0.306_563_5]);
    blur(&mut planes_of_visibility, &weights, threads);
    let [visibility] = planes_of_visibility;

    let (bw, bh) = (w / 8, h / 8);
    let smooth = erode(&detail, distance);
    let mut quant = vec![0.0; bw * bh];
    let dampen = if distance >= 2.0 { (1.0 - (distance - 2.0) / 12.0).max(0.0) } else { 1.0 };
    let (mul, add) = (scale * dampen, (1.0 - dampen) * 0.48 * scale);
    let rows = quant.chunks_exact_mut(bw).enumerate().collect();
    par::for_each(threads, rows, |(by, row): (usize, &mut [f32])| {
        for (bx, out) in row.iter_mut().enumerate() {
            let exponent = exponent(planes, bx * 8, by * 8, smooth[by * bw + bx]);
            *out = (exponent * 1.442_695).exp2() * mul + add;
        }
    });
    Activity { quant, visibility }
}

/// Finds out whether there are smooth areas near each block, where errors would be visible.
/// `detail` has 2x2 values per block.
fn erode(detail: &Plane, distance: f32) -> Vec<f32> {
    const BASE: [f32; 4] = [0.125, 0.1, 0.09, 0.06];
    const LARGE: [f32; 4] = [0.0, -0.1, -0.09, -0.06];
    let mul = ((2.0 - distance) * 0.5).max(0.0);
    let mut factors: [f32; 4] = std::array::from_fn(|i| BASE[i] + mul * LARGE[i]);
    let sum: f32 = factors.iter().sum();
    factors = factors.map(|f| f * 0.299_597_06 / sum);
    let mut out = vec![0.0; detail.w / 2 * (detail.h / 2)];
    for y in 0..detail.h {
        let rows = [y.saturating_sub(1), y, (y + 1).min(detail.h - 1)].map(|y| detail.row(y));
        for x in 0..detail.w {
            let columns = [x.saturating_sub(1), x, (x + 1).min(detail.w - 1)];
            // The four smallest values nearby
            let mut smallest = [f32::INFINITY; 4];
            for row in rows {
                for column in columns {
                    let mut value = row[column];
                    for slot in &mut smallest {
                        if value < *slot {
                            std::mem::swap(slot, &mut value);
                        }
                    }
                }
            }
            let weighted: f32 = smallest.iter().zip(&factors).map(|(a, b)| a * b).sum();
            out[y / 2 * (detail.w / 2) + x / 2] += weighted;
        }
    }
    out
}

/// The logarithm of the quantisation for a block.
fn exponent(planes: &[Plane; 3], x: usize, y: usize, detail: f32) -> f32 {
    // Masking by detail
    let v = (detail * 0.800_617_6).max(1e-3);
    let mask = -0.7647
        + 9.470_874 / (v * v + 0.25 * 3.717_963_6)
        + 17.350_366 / (v + 302.595_88)
        + 6.794_325 / (v * v + 3.717_963_6);

    let row = |c: usize, dy: usize| &planes[c].row(y + dy)[x..][..8];
    let mut gamma = 0.0;
    let mut blue = 0.0;
    let mut differences = 0.0;
    const LARGEST_DIFFERENCE: f32 = 0.0206;
    const LARGEST_BLUE: f32 = 0.010_474_085;
    for dy in 0..8 {
        let (xs, ys, bs) = (row(0, dy), row(1, dy), row(2, dy));
        for dx in 0..8 {
            let l = ys[dx] + 0.16;
            gamma += 1.0 / sensitivity(l - xs[dx]) + 1.0 / sensitivity(l + xs[dx]);
            let excess = bs[dx] - (ys[dx] + 0.003_199_477 + xs[dx].abs());
            blue += excess.clamp(0.0, LARGEST_BLUE);
        }
        for pair in ys.windows(2) {
            differences += (pair[0] - pair[1]).abs().min(LARGEST_DIFFERENCE);
        }
        if dy < 7 {
            for (a, b) in ys.iter().zip(row(1, dy + 1)) {
                differences += (a - b).abs().min(LARGEST_DIFFERENCE);
            }
        }
    }
    let base = mask + 0.100_561_33 * (gamma * 0.5 / 64.0).log2();
    // A block that is all blue does not need more precision.
    if blue >= 32.0 * LARGEST_BLUE {
        blue = 64.0 * LARGEST_BLUE - blue;
    }
    let blue = blue.min(15.463_398 * LARGEST_BLUE) * 0.905_908_05;
    base + (0.42 - 0.38 * differences).min(blue)
}

/// Weights of a symmetric filter for 5x5 samples.
pub(super) struct Kernel {
    centre: f32,
    /// Weights at the distances (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)
    others: [f32; 5],
}

impl Kernel {
    /// The weight of the centre is 1 before normalisation.
    pub(super) fn new(others: [f32; 5]) -> Self {
        let [a, b, c, d, e] = others;
        let centre = 1.0 / (1.0 + 4.0 * (a + b + c + e + 2.0 * d));
        Kernel { centre, others: others.map(|v| v * centre) }
    }
}

/// Applies a filter to each plane.
pub(super) fn blur(planes: &mut [Plane], kernel: &Kernel, threads: usize) {
    let Kernel { centre, others: [side, corner, far, knight, far_corner] } = *kernel;
    for plane in planes {
        let input = plane.padded(2);
        let w = plane.w;
        let tasks = plane.tasks().collect();
        par::for_each(threads, tasks, |(y0, rows): (usize, &mut [f32])| {
            for (i, out) in rows.chunks_exact_mut(w).enumerate() {
                let [a, b, c, d, e] =
                    std::array::from_fn(|k| &input.row(y0 + i + k)[..w + 4]);
                for (x, out) in out.iter_mut().enumerate() {
                    let sides = b[x + 2] + d[x + 2] + c[x + 1] + c[x + 3];
                    let corners = b[x + 1] + b[x + 3] + d[x + 1] + d[x + 3];
                    let fars = a[x + 2] + e[x + 2] + c[x] + c[x + 4];
                    let far_corners = a[x] + a[x + 4] + e[x] + e[x + 4];
                    let knights = a[x + 1]
                        + a[x + 3]
                        + e[x + 1]
                        + e[x + 3]
                        + b[x]
                        + b[x + 4]
                        + d[x]
                        + d[x + 4];
                    *out = c[x + 2] * centre
                        + sides * side
                        + corners * corner
                        + fars * far
                        + knights * knight
                        + far_corners * far_corner;
                }
            }
        });
    }
}

/// Sharpens the image such that the blur of the decoder restores it.
pub(super) fn sharpen(planes: &mut [Plane; 3], threads: usize) {
    let weights =
        [-0.094_958_16, -0.041_031_725, 0.013_710_005, 0.006_510_206, -0.001_478_906_3];
    blur(planes, &Kernel::new(weights), threads);
}

/// Stronger quantisation of X and B is not suitable for images with fine coloured detail.
/// Returns how much finer the two channels have to be quantised, from 0 to 3.
pub(super) fn chroma_detail(planes: &[Plane; 3], threads: usize) -> (u32, u32) {
    let [xs, ys, bs] = planes;
    let w = xs.w;
    let parts = par::map(threads, (xs.h - 1).div_ceil(64), |i| {
        let (mut dx, mut db, mut exposed) = (0.0f32, 0.0f32, 0.0f32);
        for y in i * 64 + 1..((i + 1) * 64 + 1).min(xs.h) {
            let (x_row, x_above) = (xs.row(y), xs.row(y - 1));
            let (y_row, y_above) = (ys.row(y), ys.row(y - 1));
            let (b_row, b_above) = (bs.row(y), bs.row(y - 1));
            for x in 1..w {
                dx = dx.max((x_row[x] - x_row[x - 1]).abs()).max((x_row[x] - x_above[x]).abs());
                let difference = b_row[x] - y_row[x];
                db = db
                    .max((difference - (b_row[x - 1] - y_row[x - 1])).abs())
                    .max((difference - (b_above[x] - y_above[x])).abs());
                let change = (b_row[x] - b_row[x - 1]).abs() + (b_row[x] - b_above[x]).abs();
                exposed = exposed.max((b_row[x] - y_row[x] * 1.2) * change);
            }
        }
        (dx, db, exposed)
    });
    let (dx, db, exposed) = parts
        .into_iter()
        .fold((0.0f32, 0.0f32, 0.0f32), |a, b| (a.0.max(b.0), a.1.max(b.1), a.2.max(b.2)));
    let steps = |value: f32, limits: [f32; 3]| limits.iter().filter(|&&l| value >= l).count() as u32;
    let x = steps(dx, [0.015, 0.022, 0.026]);
    let add = u32::from(exposed >= 0.13);
    let b = match steps(db, [0.28, 0.33, 0.38]) {
        0 => 0,
        n => n - 1 + add,
    };
    (x, b)
}
