//! Tables that tell how finely each coefficient was quantised.

use super::strategy::Strategy;
use crate::bits::BitReader;
use crate::error::{invalid, Result};
use crate::memory::{Buffer, Charge, Memory};
use crate::modular;
use crate::tables::*;
use std::sync::OnceLock;

pub(crate) const TABLES: usize = 17;
const SMALLEST: f32 = 1e-8;
const MAX_BANDS: usize = 17;

/// Shorter and longer side, in blocks.
const SIZES: [(usize, usize); TABLES] = [
    (1, 1),
    (1, 1),
    (1, 1),
    (1, 1),
    (2, 2),
    (4, 4),
    (1, 2),
    (1, 4),
    (2, 4),
    (1, 1),
    (1, 1),
    (8, 8),
    (4, 8),
    (16, 16),
    (8, 16),
    (32, 32),
    (16, 32),
];

/// Weights at increasing distances from the lowest frequency, for each channel.
#[derive(Debug)]
struct Bands {
    count: usize,
    values: [[f32; MAX_BANDS]; 3],
}

impl Bands {
    fn new<const N: usize>(table: &[[f32; N]; 3]) -> Self {
        let mut values = [[0.0; MAX_BANDS]; 3];
        for (out, bands) in values.iter_mut().zip(table) {
            out[..N].copy_from_slice(bands);
        }
        Bands { count: N, values }
    }

    fn parse(br: &mut BitReader) -> Result<Self> {
        let count = br.read(4) as usize + 1;
        let mut values = [[0.0; MAX_BANDS]; 3];
        for bands in &mut values {
            for band in &mut bands[..count] {
                *band = br.f16()?;
            }
            if bands[0] < SMALLEST {
                return invalid("quantisation band");
            }
            bands[0] *= 64.0;
        }
        Ok(Bands { count, values })
    }

    /// Computes a table with the given size, for one channel.
    fn weights(&self, c: usize, rows: usize, cols: usize) -> Result<Vec<f32>> {
        let bands = accumulate(&self.values[c][..self.count])?;
        let scale = (self.count - 1) as f32 / (std::f32::consts::SQRT_2 + 1e-6);
        let (col_scale, row_scale) = (scale / (cols - 1) as f32, scale / (rows - 1) as f32);
        let mut out = Vec::with_capacity(rows * cols);
        for y in 0..rows {
            let dy = y as f32 * row_scale;
            for x in 0..cols {
                let dx = x as f32 * col_scale;
                out.push(interpolate(&bands, (dx * dx + dy * dy).sqrt()));
            }
        }
        Ok(out)
    }
}

/// Turns relative steps between bands into absolute values.
fn accumulate(steps: &[f32]) -> Result<Vec<f32>> {
    let mut bands = vec![steps[0]];
    for &step in &steps[1..] {
        let factor = if step > 0.0 { 1.0 + step } else { 1.0 / (1.0 - step) };
        bands.push(bands[bands.len() - 1] * factor);
    }
    if bands.iter().any(|&band| band.is_nan() || band < SMALLEST) {
        return invalid("quantisation band");
    }
    Ok(bands)
}

fn interpolate(bands: &[f32], position: f32) -> f32 {
    let i = (position as usize).min(bands.len() - 1);
    let Some(next) = bands.get(i + 1) else { return bands[i] };
    bands[i] * (next / bands[i]).powf(position - i as f32)
}

/// How a table is described in the file.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
enum Encoding {
    Identity([[f32; 3]; 3]),
    Dct2([[f32; 6]; 3]),
    Dct4([[f32; 2]; 3], Bands),
    Dct4x8([f32; 3], Bands),
    Afv([[f32; 9]; 3], Bands, Bands),
    Dct(Bands),
    Raw(f32, Buffer<i32>),
}

fn library(table: usize) -> Encoding {
    match table {
        0 => Encoding::Dct(Bands::new(&QUANT_DCT)),
        1 => Encoding::Identity(QUANT_IDENTITY),
        2 => Encoding::Dct2(QUANT_DCT2X2),
        3 => Encoding::Dct4([[1.0; 2]; 3], Bands::new(&QUANT_DCT4X4)),
        4 => Encoding::Dct(Bands::new(&QUANT_DCT16X16)),
        5 => Encoding::Dct(Bands::new(&QUANT_DCT32X32)),
        6 => Encoding::Dct(Bands::new(&QUANT_DCT8X16)),
        7 => Encoding::Dct(Bands::new(&QUANT_DCT8X32)),
        8 => Encoding::Dct(Bands::new(&QUANT_DCT16X32)),
        9 => Encoding::Dct4x8([1.0; 3], Bands::new(&QUANT_DCT4X8)),
        10 => Encoding::Afv(QUANT_AFV0, Bands::new(&QUANT_DCT4X8), Bands::new(&QUANT_DCT4X4)),
        11 => Encoding::Dct(Bands::new(&QUANT_DCT64X64)),
        12 => Encoding::Dct(Bands::new(&QUANT_DCT32X64)),
        13 => Encoding::Dct(Bands::new(&QUANT_DCT128X128)),
        14 => Encoding::Dct(Bands::new(&QUANT_DCT64X128)),
        15 => Encoding::Dct(Bands::new(&QUANT_DCT256X256)),
        _ => Encoding::Dct(Bands::new(&QUANT_DCT128X256)),
    }
}

/// Reads weights for each channel, of which the first `scaled` are stored divided by 64.
fn parse_weights<const N: usize>(
    br: &mut BitReader,
    scaled: usize,
    positive: bool,
) -> Result<[[f32; N]; 3]> {
    let mut out = [[0.0f32; N]; 3];
    for weights in &mut out {
        for (i, weight) in weights.iter_mut().enumerate() {
            *weight = br.f16()?;
            if positive && weight.abs() < SMALLEST {
                return invalid("quantisation weight");
            }
            if i < scaled {
                *weight *= 64.0;
            }
        }
    }
    Ok(out)
}

impl Encoding {
    /// Returns `None` if the default table is to be used.
    fn parse(
        br: &mut BitReader,
        table: usize,
        stream: usize,
        tree: Option<&modular::Tree>,
        memory: &Memory,
    ) -> Result<Option<Self>> {
        let mode = br.read(3);
        if (1..=5).contains(&mode) && SIZES[table] != (1, 1) {
            return invalid("quantisation table for a large transform");
        }
        Ok(Some(match mode {
            0 => return Ok(None),
            1 => Encoding::Identity(parse_weights(br, 3, true)?),
            2 => Encoding::Dct2(parse_weights(br, 6, true)?),
            3 => Encoding::Dct4(parse_weights(br, 0, true)?, Bands::parse(br)?),
            4 => {
                let factors = parse_weights::<1>(br, 0, true)?.map(|[factor]| factor);
                Encoding::Dct4x8(factors, Bands::parse(br)?)
            }
            5 => Encoding::Afv(parse_weights(br, 6, false)?, Bands::parse(br)?, Bands::parse(br)?),
            6 => Encoding::Dct(Bands::parse(br)?),
            _ => {
                let denominator = br.f16()?;
                if denominator < SMALLEST {
                    return invalid("quantisation table denominator");
                }
                let (short, long) = SIZES[table];
                let channel = |_| modular::Channel::new(8 * short, 8 * long, 0, 0);
                let mut image = modular::Image::new((0..3).map(channel).collect(), 8, memory)?;
                modular::decode(br, &mut image, stream, usize::MAX, tree)?
                    .undo_transforms(&mut image, 1)?;
                let mut values = memory.empty();
                for channel in &image.channels {
                    values.extend_from_slice(&channel.data)?;
                }
                if values.iter().any(|&value| value <= 0) {
                    return invalid("quantisation table value");
                }
                Encoding::Raw(denominator, values)
            }
        }))
    }

    /// Computes the factors for coefficients of all three channels.
    fn compute(&self, table: usize) -> Result<Vec<f32>> {
        let (rows, cols) = (8 * SIZES[table].0, 8 * SIZES[table].1);
        let mut out = Vec::with_capacity(3 * rows * cols);
        for c in 0..3 {
            match self {
                Encoding::Identity(weights) => {
                    let mut table = [weights[c][0]; 64];
                    table[1] = weights[c][1];
                    table[8] = weights[c][1];
                    table[9] = weights[c][2];
                    out.extend(table);
                }
                Encoding::Dct2(weights) => out.extend((0..64).map(|i| {
                    let (x, y) = (i % 8, i / 8);
                    let level = [0, 0, 2, 2, 4, 4, 4, 4];
                    let half = [0, 1, 2, 2, 4, 4, 4, 4];
                    let level = usize::max(level[x], level[y]);
                    let both = half[x].min(half[y]) >= level.max(1);
                    weights[c][level + usize::from(both)]
                })),
                Encoding::Dct4(factors, bands) => {
                    let weights = bands.weights(c, 4, 4)?;
                    let start = out.len();
                    out.extend((0..64).map(|i| weights[i / 16 * 4 + i % 8 / 2]));
                    out[start + 1] /= factors[c][0];
                    out[start + 8] /= factors[c][0];
                    out[start + 9] /= factors[c][1];
                }
                Encoding::Dct4x8(factors, bands) => {
                    let weights = bands.weights(c, 4, 8)?;
                    let start = out.len();
                    out.extend((0..64).map(|i| weights[i / 16 * 8 + i % 8]));
                    out[start + 8] /= factors[c];
                }
                Encoding::Afv(weights, bands_4x8, bands_4x4) => {
                    out.extend(afv_table(
                        &weights[c],
                        &bands_4x8.weights(c, 4, 8)?,
                        &bands_4x4.weights(c, 4, 4)?,
                    )?);
                }
                Encoding::Dct(bands) => out.extend(bands.weights(c, rows, cols)?),
                Encoding::Raw(denominator, values) => out.extend(
                    values[c * rows * cols..][..rows * cols]
                        .iter()
                        .map(|&value| 1.0 / (denominator * value as f32)),
                ),
            }
        }
        for value in &mut out {
            if !(SMALLEST..1.0 / SMALLEST).contains(value) {
                return invalid("quantisation table");
            }
            *value = 1.0 / *value;
        }
        Ok(out)
    }
}

fn afv_table(weights: &[f32; 9], table_4x8: &[f32], table_4x4: &[f32]) -> Result<[f32; 64]> {
    const FREQUENCIES: [f32; 16] = [
        0.0,
        0.0,
        0.851_777_9,
        5.377_784_4, //
        0.0,
        0.0,
        4.734_748,
        5.449_245_5, //
        1.659_827,
        4.0,
        7.275_749,
        10.423_227, //
        2.662_932_4,
        7.630_658,
        8.962_389,
        12.971_662,
    ];
    let low = FREQUENCIES[2];
    let high = FREQUENCIES[15] - low + 1e-6;
    let bands = accumulate(&weights[5..9])?;
    let mut table = [1.0; 64];
    for i in 1..32 {
        table[(2 * (i / 8) + 1) * 8 + i % 8] = table_4x8[i];
    }
    for i in 1..16 {
        let (x, y) = (i % 4, i / 4);
        table[y * 16 + x * 2 + 1] = table_4x4[i];
        if x >= 2 || y >= 2 {
            table[y * 16 + x * 2] = interpolate(&bands, (FREQUENCIES[i] - low) * 3.0 / high);
        }
    }
    table[8] = weights[0];
    table[1] = weights[1];
    table[16] = weights[2];
    table[2] = weights[3];
    table[18] = weights[4];
    Ok(table)
}

/// The tables that apply to a frame.
pub(crate) struct QuantTables {
    /// Tables that the file defines.
    custom: Vec<Option<Vec<f32>>>,
    _charge: Charge,
}

impl QuantTables {
    /// `first_stream` is the number of the Modular stream of the first table.
    pub(crate) fn parse(
        br: &mut BitReader,
        first_stream: usize,
        tree: Option<&modular::Tree>,
        used: impl Fn(usize) -> bool,
        memory: &Memory,
    ) -> Result<Self> {
        let mut custom = vec![];
        let mut charge = memory.charge(0)?;
        if !br.bool() {
            for (table, (short, long)) in SIZES.into_iter().enumerate() {
                let encoding = Encoding::parse(br, table, first_stream + table, tree, memory)?;
                custom.push(match encoding {
                    Some(encoding) if used(table) => {
                        charge.grow(3 * 64 * short * long * size_of::<f32>())?;
                        Some(encoding.compute(table)?)
                    }
                    _ => None,
                });
            }
        }
        custom.resize(TABLES, None);
        Ok(QuantTables { custom, _charge: charge })
    }

    /// The tables that apply if the file doesn't define any.
    pub(crate) fn library() -> Self {
        QuantTables { custom: vec![None; TABLES], _charge: Charge::default() }
    }

    /// Factors for all coefficients of channel 0, then of 1, then of 2.
    pub(crate) fn get(&self, strategy: Strategy) -> &[f32] {
        static LIBRARY: [OnceLock<Vec<f32>>; TABLES] = [const { OnceLock::new() }; TABLES];
        let table = strategy.quant_table();
        self.custom[table].as_deref().unwrap_or_else(|| {
            LIBRARY[table].get_or_init(|| library(table).compute(table).unwrap_or_default())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_tables_are_valid() {
        for (table, (short, long)) in SIZES.iter().enumerate() {
            let values = library(table).compute(table).unwrap();
            assert_eq!(values.len(), 3 * 64 * short * long);
        }
    }
}
