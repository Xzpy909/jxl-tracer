//! Upsampling with a filter that adapts to the content.

use super::Plane;
use crate::error::Result;
use crate::headers::UpsamplingWeights;
use crate::memory::Memory;
use crate::par;

/// Makes a plane `factor` times as large and crops it to the given size.
pub(crate) fn upsample(
    plane: &Plane,
    factor: usize,
    weights: &UpsamplingWeights,
    (w, h): (usize, usize),
    threads: usize,
    memory: &Memory,
) -> Result<Plane> {
    let weights: &[f32] = match factor {
        2 => &weights.x2,
        4 => &weights.x4,
        _ => &weights.x8,
    };
    let kernels = kernels(weights, factor);
    let mut out = Plane::zeros(w, h, memory)?;
    if w == 0 {
        return Ok(out);
    }
    let input = plane.padded(2, memory)?;
    let _tasks = memory.list::<(usize, &mut [f32])>(h.div_ceil(factor))?;
    let tasks = out.data.chunks_mut(w * factor).enumerate().collect();
    par::for_each(threads, tasks, |(y, rows): (usize, &mut [f32])| {
        let inputs: [&[f32]; 5] = std::array::from_fn(|i| input.row(y + i));
        for x in 0..w.div_ceil(factor) {
            let mut window = [0.0f32; 25];
            for (out, input) in window.chunks_exact_mut(5).zip(inputs) {
                out.copy_from_slice(&input[x..x + 5]);
            }
            let min = window.iter().copied().fold(f32::INFINITY, f32::min);
            let max = window.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for (iy, row) in rows.chunks_exact_mut(w).enumerate() {
                let row = &mut row[x * factor..w.min((x + 1) * factor)];
                for (out, kernel) in row.iter_mut().zip(&kernels[iy * factor..]) {
                    let sum: f32 = window.iter().zip(kernel).map(|(a, b)| a * b).sum();
                    *out = sum.max(min).min(max);
                }
            }
        }
    });
    Ok(out)
}

/// Expands the symmetric weights into one kernel per output position.
fn kernels(weights: &[f32], factor: usize) -> Vec<[f32; 25]> {
    let half = factor / 2;
    let mut kernels = vec![[0.0; 25]; factor * factor];
    for (i, kernel) in kernels.iter_mut().enumerate() {
        let (kx, ky) = (i % factor, i / factor);
        for (j, out) in kernel.iter_mut().enumerate() {
            let (px, py) = (j % 5, j / 5);
            let fold = |k: usize, p: usize| {
                if k < half {
                    5 * k + p
                } else {
                    5 * (factor - 1 - k) + 4 - p
                }
            };
            let (a, b) = (fold(kx, px), fold(ky, py));
            let (low, high) = (a.min(b), a.max(b));
            *out = weights[5 * half * low + high - low * (low + 1) / 2];
        }
    }
    kernels
}
