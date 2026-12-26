//! Filters that hide the block structure, and upsampling of subsampled chroma.

use super::{tasks3, Plane};
use crate::error::Result;
use crate::headers::LoopFilter;
use crate::memory::{Buffer, Memory};
use crate::par;

/// Doubles the width of a plane; the result has `w` columns.
pub(crate) fn upsample_horizontal(plane: &Plane, w: usize, memory: &Memory) -> Result<Plane> {
    let mut out = Plane::zeros(w, plane.h, memory)?;
    if w == 0 {
        return Ok(out);
    }
    for (y, row) in out.data.chunks_exact_mut(w).enumerate() {
        let input = plane.row(y);
        for (x, pair) in row.chunks_mut(2).enumerate() {
            let centre = input[x] * 0.75;
            pair[0] = centre + 0.25 * input[x.saturating_sub(1)];
            if let Some(second) = pair.get_mut(1) {
                *second = centre + 0.25 * input[(x + 1).min(plane.w - 1)];
            }
        }
    }
    Ok(out)
}

/// Doubles the height of a plane; the result has `h` rows.
pub(crate) fn upsample_vertical(plane: &Plane, h: usize, memory: &Memory) -> Result<Plane> {
    let mut out = Plane::zeros(plane.w, h, memory)?;
    for y in 0..h {
        let near = plane.row(y / 2);
        let other =
            if y % 2 == 0 { (y / 2).saturating_sub(1) } else { (y / 2 + 1).min(plane.h - 1) };
        let far = plane.row(other);
        for ((out, near), far) in out.row_mut(y).iter_mut().zip(near).zip(far) {
            *out = near * 0.75 + far * 0.25;
        }
    }
    Ok(out)
}

/// Applies a slight blur, which undoes the sharpening of the encoder.
pub(crate) fn gaborish(
    planes: &mut [Plane; 3],
    weights: &[[f32; 2]; 3],
    threads: usize,
    memory: &Memory,
) -> Result<()> {
    for (plane, [side, corner]) in planes.iter_mut().zip(weights) {
        let norm = 1.0 / (1.0 + 4.0 * (side + corner));
        let (centre, side, corner) = (norm, side * norm, corner * norm);
        let input = plane.padded(1, memory)?;
        let w = plane.w;
        let tasks = plane.tasks().collect();
        par::for_each(threads, tasks, |(y0, rows): (usize, &mut [f32])| {
            for (i, out) in rows.chunks_exact_mut(w).enumerate() {
                let y = y0 + i;
                let above = &input.row(y)[..w + 2];
                let here = &input.row(y + 1)[..w + 2];
                let below = &input.row(y + 2)[..w + 2];
                for (x, out) in out.iter_mut().enumerate() {
                    let sides = above[x + 1] + below[x + 1] + here[x] + here[x + 2];
                    let corners = above[x] + above[x + 2] + below[x] + below[x + 2];
                    *out = here[x + 1] * centre + sides * side + corners * corner;
                }
            }
        });
    }
    Ok(())
}

/// Reciprocal filter strength for each block of 8x8 samples; always negative.
pub(crate) struct SigmaMap {
    pub(crate) values: Buffer<f32>,
    pub(crate) width: usize,
}

/// Runs all iterations of the edge preserving filter.
pub(crate) fn edge_preserving(
    planes: &mut [Plane; 3],
    filter: &LoopFilter,
    sigma: &SigmaMap,
    threads: usize,
    memory: &Memory,
) -> Result<()> {
    const FAR: [(isize, isize); 12] = [
        (0, -2),
        (-1, -1),
        (0, -1),
        (1, -1),
        (-2, 0),
        (-1, 0),
        (1, 0),
        (2, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (0, 2),
    ];
    const NEAR: [(isize, isize); 4] = [(0, -1), (-1, 0), (1, 0), (0, 1)];
    let mut pass = |offsets, plus, scale| {
        epf_pass(planes, filter, sigma, threads, memory, offsets, plus, scale)
    };
    if filter.epf_iterations >= 3 {
        pass(&FAR[..], true, filter.epf_pass0_sigma_scale)?;
    }
    if filter.epf_iterations >= 1 {
        pass(&NEAR[..], true, 1.0)?;
    }
    if filter.epf_iterations >= 2 {
        pass(&NEAR[..], false, filter.epf_pass2_sigma_scale)?;
    }
    Ok(())
}

/// Averages each sample with those at `offsets`, weighted by how similar they are. With `plus`,
/// their direct neighbours are compared as well.
#[allow(clippy::too_many_arguments)]
fn epf_pass(
    planes: &mut [Plane; 3],
    filter: &LoopFilter,
    sigma: &SigmaMap,
    threads: usize,
    memory: &Memory,
    offsets: &[(isize, isize)],
    plus: bool,
    scale: f32,
) -> Result<()> {
    // Below this, the filter would not change anything.
    const MIN_SIGMA: f32 = -3.905_243;
    let w = planes[0].w;
    if w == 0 {
        return Ok(());
    }
    let border = 3;
    let [a, b, c] = &*planes;
    let inputs = [a.padded(border, memory)?, b.padded(border, memory)?, c.padded(border, memory)?];
    let stride = inputs[0].w;
    let scale = scale * 1.65;
    let border_scale = scale * filter.epf_border_sad_mul;
    par::try_for_each(threads, tasks3(planes), |(y0, [out_x, out_y, out_b])| {
        let _charge = memory.list::<f32>((3 * offsets.len() + 3) * (w + 2))?;
        // For each offset, differences for three rows, with one extra column on both sides.
        let mut differences = vec![vec![0.0f32; 3 * (w + 2)]; offsets.len()];
        let fill = |differences: &mut Vec<Vec<f32>>, y: isize| {
            let slot = (y + 3) as usize % 3;
            for (row, &(dx, dy)) in differences.iter_mut().zip(offsets) {
                let row = &mut row[slot * (w + 2)..][..w + 2];
                row.fill(0.0);
                for (input, channel_scale) in inputs.iter().zip(filter.epf_channel_scale) {
                    let start = (y + border as isize) as usize * stride + border - 1;
                    let here = &input.data[start..][..w + 2];
                    let other = start as isize + dy * stride as isize + dx;
                    let there = &input.data[other as usize..][..w + 2];
                    for ((out, a), b) in row.iter_mut().zip(here).zip(there) {
                        *out += (a - b).abs() * channel_scale;
                    }
                }
            }
        };
        if plus {
            fill(&mut differences, y0 as isize - 1);
            fill(&mut differences, y0 as isize);
        }
        let mut strength = vec![0.0f32; w];
        let mut weight = vec![0.0f32; w];
        let mut total = vec![0.0f32; w];
        let rows = out_x
            .chunks_exact_mut(w)
            .zip(out_y.chunks_exact_mut(w))
            .zip(out_b.chunks_exact_mut(w))
            .enumerate();
        for (i, ((out_x, out_y), out_b)) in rows {
            let y = y0 + i;
            fill(&mut differences, y as isize + isize::from(plus));
            let sigma_row = &sigma.values[y / 8 * sigma.width..];
            let edge_row = matches!(y % 8, 0 | 7);
            for (chunk, &sigma) in strength.chunks_mut(8).zip(sigma_row) {
                for (x, out) in chunk.iter_mut().enumerate() {
                    let scale = if edge_row || x == 0 || x == 7 { border_scale } else { scale };
                    *out = if sigma < MIN_SIGMA { -1e30 } else { sigma * scale };
                }
            }
            total.fill(1.0);
            let slots = [y + 2, y, y + 1].map(|y| y % 3 * (w + 2));
            for (difference, &(dx, dy)) in differences.iter().zip(offsets) {
                let here = &difference[slots[1]..][..w + 2];
                if plus {
                    let above = &difference[slots[0]..][..w + 2];
                    let below = &difference[slots[2]..][..w + 2];
                    for x in 0..w {
                        let sum = here[x] + here[x + 1] + here[x + 2] + above[x + 1] + below[x + 1];
                        weight[x] = (1.0 + sum * strength[x]).max(0.0);
                    }
                } else {
                    for x in 0..w {
                        weight[x] = (1.0 + here[x + 1] * strength[x]).max(0.0);
                    }
                }
                for (total, weight) in total.iter_mut().zip(&weight) {
                    *total += weight;
                }
                let start = ((y + border) * stride + border) as isize + dy * stride as isize + dx;
                for (input, out) in inputs.iter().zip([&mut *out_x, &mut *out_y, &mut *out_b]) {
                    let there = &input.data[start as usize..][..w];
                    for ((out, there), weight) in out.iter_mut().zip(there).zip(&weight) {
                        *out += there * weight;
                    }
                }
            }
            for out in [out_x, out_y, out_b] {
                for (out, total) in out.iter_mut().zip(&total) {
                    *out /= total;
                }
            }
        }
        Ok(())
    })
}
