//! Synthetic film grain.

use super::{tasks3, Plane};
use crate::bits::BitReader;
use crate::error::Result;
use crate::memory::Memory;
use crate::par;
use crate::vardct::ColorCorrelation;

/// Strength of the noise for eight levels of brightness.
#[derive(Debug)]
pub(crate) struct Noise([f32; 8]);

impl Noise {
    pub(crate) fn parse(br: &mut BitReader) -> Self {
        Noise(std::array::from_fn(|_| br.read(10) as f32 / 1024.0))
    }

    fn strength(&self, brightness: f32) -> f32 {
        let position = (brightness * 6.0).max(0.0);
        let index = (position as usize).min(6);
        let fraction = (position - index as f32).min(1.0);
        let (low, high) = (self.0[index], self.0[index + 1]);
        ((high - low) * fraction + low).clamp(0.0, 1.0)
    }

    /// Adds noise to a frame in the XYB colour space. Groups of `tile` x `tile` samples have
    /// random numbers of their own, which depend on `frame`.
    pub(crate) fn add(
        &self,
        planes: &mut [Plane; 3],
        tile: usize,
        frame: (u32, u32),
        correlation: &ColorCorrelation,
        threads: usize,
        memory: &Memory,
    ) -> Result<()> {
        if self.0.iter().all(|&s| s.abs() < 1e-3) {
            return Ok(());
        }
        let (w, h) = (planes[0].w, planes[0].h);
        let mut random = random_planes(w, h, tile, frame, threads, memory)?;
        for plane in &mut random {
            *plane = plane.padded(2, memory)?;
        }
        let (x_from_y, b_from_y) = (correlation.x_from_y(0), correlation.b_from_y(0));
        par::try_for_each(threads, tasks3(planes), |(y0, [out_x, out_y, out_b])| {
            let _charge = memory.list::<f32>(3 * w)?;
            let mut noise = [(); 3].map(|()| vec![0.0f32; w]);
            let rows = out_x
                .chunks_exact_mut(w)
                .zip(out_y.chunks_exact_mut(w))
                .zip(out_b.chunks_exact_mut(w))
                .enumerate();
            for (i, ((out_x, out_y), out_b)) in rows {
                for (noise, random) in noise.iter_mut().zip(&random) {
                    let rows: [&[f32]; 5] = std::array::from_fn(|dy| random.row(y0 + i + dy));
                    for (x, out) in noise.iter_mut().enumerate() {
                        let sum: f32 =
                            rows.iter().map(|row| row[x..x + 5].iter().sum::<f32>()).sum();
                        // High-pass filter
                        *out = ((sum - rows[2][x + 2]) * 0.16 - rows[2][x + 2] * 3.84) * 0.22;
                    }
                }
                for x in 0..w {
                    let green = self.strength((out_y[x] - out_x[x]) * 0.5);
                    let red = self.strength((out_y[x] + out_x[x]) * 0.5);
                    let shared = noise[2][x] * (127.0 / 128.0);
                    let red = red * (noise[0][x] / 128.0 + shared);
                    let green = green * (noise[1][x] / 128.0 + shared);
                    let both = red + green;
                    out_x[x] += x_from_y * both + red - green;
                    out_y[x] += both;
                    out_b[x] += b_from_y * both;
                }
            }
            Ok(())
        })
    }
}

fn random_planes(
    w: usize,
    h: usize,
    tile: usize,
    frame: (u32, u32),
    threads: usize,
    memory: &Memory,
) -> Result<[Plane; 3]> {
    let zeros = || Plane::zeros(w, h, memory);
    let mut planes = [zeros()?, zeros()?, zeros()?];
    let columns = w.div_ceil(tile);
    // The tiles together are as large as the planes.
    let _samples = memory.list::<[f32; 3]>(w * h)?;
    let _tiles = memory.list::<[Vec<f32>; 3]>(3 * columns * h.div_ceil(tile))?;
    let tiles = par::map(threads, columns * h.div_ceil(tile), |i| {
        let (x0, y0) = (i % columns * tile, i / columns * tile);
        let (tile_w, tile_h) = (tile.min(w - x0), tile.min(h - y0));
        let mut generator = Generator::new(frame, (x0 as u32, y0 as u32));
        [(); 3].map(|()| {
            let mut data = vec![0.0; tile_w * tile_h];
            for row in data.chunks_exact_mut(tile_w) {
                for chunk in row.chunks_mut(16) {
                    chunk.copy_from_slice(&generator.next()[..chunk.len()]);
                }
            }
            data
        })
    });
    for (i, tile_planes) in tiles.iter().enumerate() {
        let (x0, y0) = (i % columns * tile, i / columns * tile);
        let tile_w = tile.min(w - x0);
        for (plane, data) in planes.iter_mut().zip(tile_planes) {
            for (y, row) in data.chunks_exact(tile_w).enumerate() {
                plane.row_mut(y0 + y)[x0..][..tile_w].copy_from_slice(row);
            }
        }
    }
    Ok(planes)
}

/// Eight interleaved xorshift128+ generators.
struct Generator([(u64, u64); 8]);

impl Generator {
    fn new(frame: (u32, u32), position: (u32, u32)) -> Self {
        let mix = |z: u64| {
            let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let seed = |(a, b): (u32, u32)| {
            mix((u64::from(a) << 32 | u64::from(b)).wrapping_add(0x9E37_79B9_7F4A_7C15))
        };
        let mut state = [(seed(frame), seed(position)); 8];
        for i in 1..8 {
            state[i] = (mix(state[i - 1].0), mix(state[i - 1].1));
        }
        Generator(state)
    }

    /// Returns numbers from 1 to 2.
    fn next(&mut self) -> [f32; 16] {
        let mut out = [0.0; 16];
        for (out, state) in out.chunks_exact_mut(2).zip(&mut self.0) {
            let (mut a, b) = *state;
            let bits = a.wrapping_add(b);
            a ^= a << 23;
            a ^= b ^ (a >> 18) ^ (b >> 5);
            *state = (b, a);
            let float = |bits: u32| f32::from_bits(bits >> 9 | 0x3F80_0000);
            out[0] = float(bits as u32);
            out[1] = float((bits >> 32) as u32);
        }
        out
    }
}
