//! Decides how strong the edge preserving filter should be for each block.
//!
//! Follows `ComputeARHeuristics` in libjxl's `enc_heuristics.cc`.

use super::blocks::Tables;
use super::{Blocks, Coefficients, Quantiser};
use crate::color::OpsinInverse;
use crate::encode::headers::FrameHeader;
use crate::error::Result;
use crate::headers::LoopFilter;
use crate::memory::Memory;
use crate::par;
use crate::render::filter::{edge_preserving, gaborish, SigmaMap};
use crate::render::Plane;
use crate::vardct::dct::{lowest_frequencies, to_samples, Scratch, Target};
use crate::vardct::{inverse_sigma, smooth, GROUP};

/// What the decoded image should look like.
pub(super) struct Reference<'a> {
    pub(super) planes: &'a [Plane; 3],
    pub(super) visibility: &'a Plane,
}

/// Decodes the frame with several strengths and picks the best one for each block.
pub(super) fn choose_sharpness(
    reference: &Reference,
    blocks: &mut Blocks,
    coefficients: &[Coefficients],
    quantiser: &Quantiser,
    tables: &Tables,
    (distance, header): (f32, &FrameHeader),
    threads: usize,
) -> Result<()> {
    let memory = Memory::unlimited();
    let mut decoded = reconstruct(blocks, coefficients, quantiser, tables, threads);
    let filter = LoopFilter { epf_iterations: header.epf_iterations, ..LoopFilter::DEFAULT };
    if let (true, Some(weights)) = (header.gaborish, &filter.gaborish) {
        gaborish(&mut decoded, weights, threads, &memory)?;
    }
    let candidates: &[u8] = if distance > 4.5 { &[0, 4] } else { &[0, 2, 7] };
    let errors: Vec<Vec<f32>> = candidates
        .iter()
        .map(|&sharpness| {
            if sharpness == 0 {
                return Ok(block_errors(reference, &decoded, threads));
            }
            let sigma = |&quant: &u16| {
                inverse_sigma(&filter, 1.0 / (quantiser.scale() * f32::from(quant)), sharpness)
            };
            let values = memory.collect(blocks.quant.iter().map(sigma))?;
            let sigma = SigmaMap { values, width: blocks.w };
            let [x, y, b] = &decoded;
            let mut filtered = [x.copy(&memory)?, y.copy(&memory)?, b.copy(&memory)?];
            edge_preserving(&mut filtered, &filter, &sigma, threads, &memory)?;
            Ok(block_errors(reference, &filtered, threads))
        })
        .collect::<Result<_>>()?;

    // Indices into `candidates`
    let mut chosen = vec![0u8; blocks.w * blocks.h];
    let neighbours = |chosen: &[u8], i: usize| {
        let top = if i >= blocks.w { chosen[i - blocks.w] } else { 0 };
        let left = if i % blocks.w > 0 { chosen[i - 1] } else { 0 };
        (usize::from(top), usize::from(left))
    };
    let mut histograms = [[0u32; 3]; 9];
    for i in 0..chosen.len() {
        let (top, left) = neighbours(&chosen, i);
        let mut best = (0, errors[0][i] * 0.99);
        for (k, errors) in errors.iter().enumerate().skip(1) {
            if errors[i] < best.1 {
                best = (k, errors[i]);
            }
        }
        let (top_error, left_error) = (errors[top][i], errors[left][i]);
        // The same as in the neighbourhood is cheaper to encode.
        let value = if best.1 < top_error.min(left_error) {
            best.0
        } else if top_error < left_error {
            top
        } else {
            left
        };
        chosen[i] = value as u8;
        histograms[top * 3 + left][value] += 1;
    }
    // Do it again with a better idea of what is common.
    let distance = distance.min(5.0);
    let favour_sharp = 0.980_172f32.powf(distance).max(0.859_703_4);
    let factors = histograms.map(|histogram| {
        let total = 1 + histogram.iter().sum::<u32>();
        std::array::from_fn::<f32, 3, _>(|k| {
            let share = histogram[k] as f32 / total as f32;
            let factor = 1.0 / (1.0 + 0.108_769_04 * share.ln_1p() / distance);
            if k == 0 {
                factor * favour_sharp
            } else {
                factor
            }
        })
    });
    for i in 0..chosen.len() {
        let (top, left) = neighbours(&chosen, i);
        let mut best = (0, f32::INFINITY);
        for (k, errors) in errors.iter().enumerate() {
            let error = errors[i] * factors[top * 3 + left][k];
            if error < best.1 {
                best = (k, error);
            }
        }
        chosen[i] = best.0 as u8;
        blocks.sharpness[i] = candidates[best.0];
    }
    Ok(())
}

/// How visible the errors of each block are.
fn block_errors(reference: &Reference, decoded: &[Plane; 3], threads: usize) -> Vec<f32> {
    const WEIGHTS: [f32; 3] = [12.339_445, 1.0, 0.2];
    let (w, h) = (decoded[0].w / 8, decoded[0].h / 8);
    let rows = par::map(threads, h, |by| {
        let mut errors = vec![0.0f32; w];
        for y in by * 8..by * 8 + 8 {
            let visibility = reference.visibility.row(y);
            for (c, weight) in WEIGHTS.iter().enumerate() {
                let (a, b) = (reference.planes[c].row(y), decoded[c].row(y));
                let values = a.chunks_exact(8).zip(b.chunks_exact(8));
                for ((a, b), (visibility, error)) in
                    values.zip(visibility.chunks_exact(8).zip(&mut errors))
                {
                    for i in 0..8 {
                        let difference = (a[i] - b[i]) * visibility[i];
                        *error += weight * difference * difference;
                    }
                }
            }
        }
        errors
    });
    rows.concat()
}

/// Turns the coefficients back into samples, without any filters.
fn reconstruct(
    blocks: &Blocks,
    coefficients: &[Coefficients],
    quantiser: &Quantiser,
    tables: &Tables,
    threads: usize,
) -> [Plane; 3] {
    let steps = quantiser.lf_steps();
    let mut lf = blocks.lf.clone();
    for (plane, step) in lf.iter_mut().zip(steps) {
        plane.iter_mut().for_each(|v| *v = (*v / step).round() * step);
    }
    smooth(lf.each_mut().map(|plane| &mut plane[..]), blocks.w, steps);

    let [x_bias, y_bias, b_bias, numerator] = OpsinInverse::DEFAULT.quant_biases;
    let biases = [x_bias, y_bias, b_bias];
    let groups = par::map(threads, coefficients.len(), |index| {
        let area = blocks.group(index);
        let width = area.w * 8;
        let mut out = [0, 1, 2].map(|_| vec![0.0f32; width * area.h * 8]);
        let mut scratch = Scratch::new();
        let mut values: [Vec<f32>; 3] = Default::default();
        let mut means = [0.0; 64];
        let mut next = 0;
        blocks.for_each(area, |x, y, strategy| {
            let (bw, bh) = strategy.size();
            let size = bw * bh * 64;
            let step = 1.0 / (quantiser.scale() * f32::from(blocks.quant[y * blocks.w + x]));
            for (c, values) in values.iter_mut().enumerate() {
                let step = step / quantiser.channel_scale[c];
                let factors = tables.factors(strategy, c);
                values.clear();
                values.extend(coefficients[index][c][next..next + size].iter().zip(factors).map(
                    |(&v, factor)| {
                        let v = v as f32;
                        let v = if v.abs() < 1.5 { v * biases[c] } else { v - numerator / v };
                        v * factor * step
                    },
                ));
            }
            next += size;
            let [xs, ys, bs] = &mut values;
            for (out, factor) in [xs, bs].into_iter().zip(blocks.predictions(x, y)) {
                out.iter_mut().zip(ys.iter()).for_each(|(out, y)| *out += y * factor);
            }
            for (c, values) in values.iter_mut().enumerate() {
                for (row, means) in means[..bw * bh].chunks_exact_mut(bw).enumerate() {
                    means.copy_from_slice(&lf[c][(y + row) * blocks.w + x..][..bw]);
                }
                lowest_frequencies(strategy, &mut means, values);
                let start = (y - area.y) * 8 * width + (x - area.x) * 8;
                let mut rows: Vec<&mut [f32]> =
                    out[c][start..].chunks_mut(width).take(bh * 8).collect();
                to_samples(strategy, values, Target { rows: &mut rows, x: 0 }, &mut scratch);
            }
        });
        out
    });
    let mut planes = [0, 1, 2].map(|_| Plane::new(blocks.w * 8, blocks.h * 8));
    for (index, group) in groups.iter().enumerate() {
        let area = blocks.part(index, GROUP);
        for (plane, group) in planes.iter_mut().zip(group) {
            for (y, row) in group.chunks_exact(area.w * 8).enumerate() {
                plane.row_mut(area.y * 8 + y)[area.x * 8..][..area.w * 8].copy_from_slice(row);
            }
        }
    }
    planes
}
