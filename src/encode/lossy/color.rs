//! Conversion of samples to XYB.

use crate::color::{
    adapt_to_d50, apply, hlg_exponent, invert, multiply, rgb_to_xyz, ColorEncoding, ColorSpace,
    Matrix, Primaries, TransferFunction, WhitePoint, LUMINANCES, OPSIN_ABSORBANCE, OPSIN_BIAS,
};
use crate::encode::input::{Pixels, Samples};
use crate::error::{Error, Result};
use crate::modular::Channel;
use crate::par;
use crate::render::{tasks3, Plane};

/// Limit for light, relative to the brightest colour of ordinary images. Larger values are not
/// of any use, and would lead to numbers that decoders can't handle.
const BRIGHTEST: f32 = 1e4;

/// How the samples of a channel relate to light.
enum Curve {
    Function(TransferFunction),
    /// Equidistant values for samples from 0 to 1.
    Table(Vec<f32>),
    /// Function type and parameters of an ICC profile.
    Parametric(u16, [f32; 7]),
}

impl Curve {
    fn eval(&self, v: f32, intensity_target: f32) -> f32 {
        let v = if v.is_nan() { 0.0 } else { v.clamp(-1e4, 1e4) };
        let light = match self {
            Curve::Function(function) => to_linear(*function, v, intensity_target),
            Curve::Table(table) => {
                let position = v.clamp(0.0, 1.0) * (table.len() - 1) as f32;
                let index = (position as usize).min(table.len() - 2);
                let part = position - index as f32;
                table[index] * (1.0 - part) + table[index + 1] * part
            }
            Curve::Parametric(kind, [g, a, b, c, d, e, f]) => {
                let (high, offset, low) = match kind {
                    0 => (true, 0.0, 0.0),
                    1 => (v >= -b / a, 0.0, 0.0),
                    2 => (v >= -b / a, *c, *c),
                    3 => (v >= *d, 0.0, c * v),
                    _ => (v >= *d, *e, c * v + f),
                };
                let (a, b) = if *kind == 0 { (1.0, 0.0) } else { (*a, *b) };
                if high {
                    (a * v + b).max(0.0).powf(*g) + offset
                } else {
                    low
                }
            }
        };
        if light.is_nan() {
            0.0
        } else {
            light.clamp(-BRIGHTEST, BRIGHTEST)
        }
    }
}

/// The inverse of the functions in `XybConverter`. 1.0 stands for `intensity_target`.
fn to_linear(function: TransferFunction, v: f32, intensity_target: f32) -> f32 {
    let a = v.abs();
    let light = match function {
        TransferFunction::Linear | TransferFunction::Unknown => a,
        TransferFunction::Srgb if a <= 0.040_45 => a / 12.92,
        TransferFunction::Srgb => ((a + 0.055) / 1.055).powf(2.4),
        TransferFunction::Bt709 if a <= 0.081 => a / 4.5,
        TransferFunction::Bt709 => ((a + 0.099) / 1.099).powf(1.0 / 0.45),
        TransferFunction::Pq => {
            let p = f64::from(a.min(1.0)).powf(32.0 / 2523.0);
            let num = (p - 3424.0 / 4096.0).max(0.0);
            let den = 2413.0 / 128.0 - p * (2392.0 / 128.0);
            ((num / den).powf(16384.0 / 2610.0) * 1e4 / f64::from(intensity_target)) as f32
        }
        TransferFunction::Hlg if a <= 0.5 => a * a / 3.0,
        TransferFunction::Hlg => {
            const A: f32 = 0.178_832_77;
            const B: f32 = 1.0 - 4.0 * A;
            const C: f32 = 0.559_910_7;
            (((a.min(1.0) - C) / A).exp() + B) / 12.0
        }
        TransferFunction::Dci => a.powf(2.6),
        TransferFunction::Gamma(gamma) => a.powf(1.0 / gamma),
    };
    light.copysign(v)
}

/// Converts the samples of an image to XYB.
pub(crate) struct ToXyb {
    /// From light to the mix that the receptors of the eye see
    matrix: Matrix,
    curves: Vec<Curve>,
    /// Weights and exponent of the HLG system gamma
    hlg: Option<([f32; 3], f32)>,
    intensity_target: f32,
}

impl ToXyb {
    pub(crate) fn new(
        color: &ColorEncoding,
        icc: Option<&[u8]>,
        intensity_target: f32,
    ) -> Result<Self> {
        let d65 = WhitePoint::D65.chromaticity();
        let srgb_to_d50 = || -> Result<Matrix> {
            Ok(multiply(&adapt_to_d50(d65)?, &rgb_to_xyz(Primaries::Srgb.chromaticities(), d65)?))
        };
        let mut matrix = OPSIN_ABSORBANCE;
        let mut luminances = LUMINANCES;
        let mut hlg = None;
        let curves;
        if let Some(icc) = icc {
            let profile = Profile { data: icc };
            // With a table, matrix and curves are only an approximation.
            if profile.tag(b"A2B0").is_ok() || profile.tag(b"A2B1").is_ok() {
                return Err(COMPLEX);
            }
            if color.space == ColorSpace::Gray {
                curves = vec![profile.curve(b"kTRC")?];
            } else {
                let primaries = [b"rXYZ", b"gXYZ", b"bXYZ"].map(|tag| profile.xyz(tag));
                let [r, g, b] = primaries;
                let (r, g, b) = (r?, g?, b?);
                let to_xyz = std::array::from_fn(|i| [r[i], g[i], b[i]]);
                matrix = multiply(&matrix, &multiply(&invert(&srgb_to_d50()?)?, &to_xyz));
                curves = [b"rTRC", b"gTRC", b"bTRC"]
                    .into_iter()
                    .map(|tag| profile.curve(tag))
                    .collect::<Result<_>>()?;
            }
        } else {
            if color.space == ColorSpace::Rgb
                && (color.primaries != Primaries::Srgb || color.white_point != WhitePoint::D65)
            {
                let white = color.white_point.chromaticity();
                let to_xyz = rgb_to_xyz(color.primaries.chromaticities(), white)?;
                luminances = to_xyz[1];
                let to_d50 = multiply(&adapt_to_d50(white)?, &to_xyz);
                matrix = multiply(&matrix, &multiply(&invert(&srgb_to_d50()?)?, &to_d50));
            }
            curves = vec![Curve::Function(color.transfer)];
            if color.transfer == TransferFunction::Hlg {
                let exponent = 1.0 / hlg_exponent(intensity_target);
                if (exponent - 1.0).abs() > 0.01 {
                    hlg = Some((luminances, exponent - 1.0));
                }
            }
        }
        let scale = intensity_target / 255.0;
        let matrix = matrix.map(|row| row.map(|v| v * scale));
        Ok(ToXyb { matrix, curves, hlg, intensity_target })
    }

    /// Converts a part of an image. The result is padded to a multiple of 8 in both directions.
    pub(super) fn convert(&self, pixels: &Pixels, largest: u32, threads: usize) -> [Plane; 3] {
        let region = pixels.region;
        let (w, h) = (region.w.next_multiple_of(8), region.h.next_multiple_of(8));
        let mut planes = [0, 1, 2].map(|_| Plane::new(w, h));
        let bias_root = OPSIN_BIAS.cbrt();
        // Integers have few enough values for a table.
        let tables: Vec<Vec<f32>> = match pixels.samples {
            Samples::F32(_) => Vec::new(),
            _ => par::map(threads, self.curves.len(), |c| {
                let curve = &self.curves[c];
                let scale = 1.0 / largest as f32;
                (0..=largest).map(|v| curve.eval(v as f32 * scale, self.intensity_target)).collect()
            }),
        };
        let light = |at: usize, c: usize| {
            let curve = if self.curves.len() == 1 { 0 } else { c };
            match pixels.samples {
                Samples::U8(data) => tables[curve][usize::from(data[at])],
                Samples::U16(data) => tables[curve][usize::from(data[at])],
                Samples::F32(data) => {
                    self.curves[curve].eval(data[at], self.intensity_target).clamp(-1e6, 1e6)
                }
            }
        };
        let has_color = pixels.channels > 2;
        par::for_each(threads, tasks3(&mut planes), |(y0, [xs, ys, bs])| {
            let rows =
                xs.chunks_exact_mut(w).zip(ys.chunks_exact_mut(w)).zip(bs.chunks_exact_mut(w));
            for (y, ((xs, ys), bs)) in (y0..region.h).zip(rows) {
                let start = (region.y + y) * pixels.width + region.x;
                for x in 0..region.w {
                    let at = (start + x) * pixels.channels;
                    let mut rgb = [light(at, 0); 3];
                    if has_color {
                        rgb[1] = light(at + 1, 1);
                        rgb[2] = light(at + 2, 2);
                    }
                    if let Some((weights, exponent)) = self.hlg {
                        let sum: f32 = rgb.iter().zip(weights).map(|(v, w)| v * w).sum();
                        let ratio = if sum > 0.0 { sum.powf(exponent) } else { 0.0 };
                        rgb = rgb.map(|v| v * ratio);
                    }
                    let [l, m, s] = apply(&self.matrix, rgb)
                        .map(|v| (v + OPSIN_BIAS).max(0.0).cbrt() - bias_root);
                    xs[x] = 0.5 * (l - m);
                    ys[x] = 0.5 * (l + m);
                    bs[x] = s;
                }
            }
        });
        planes
    }
}

/// Gives transparent pixels a colour that is easy to encode: an average of those nearby.
pub(super) fn simplify_transparent(planes: &mut [Plane; 3], alpha: &Channel) {
    for plane in planes {
        let w = plane.w;
        for y in 0..alpha.h {
            for x in (0..alpha.w).filter(|&x| alpha.row(y)[x] == 0) {
                let (mut sum, mut weights) = (0.0, 0.0);
                let mut add = |dx: isize, dy: isize, weight: f32, weight_transparent: f32| {
                    let (x, y) = (x.checked_add_signed(dx), y.checked_add_signed(dy));
                    let (Some(x), Some(y)) = (x, y) else { return };
                    if x < alpha.w && y < alpha.h {
                        let opaque = alpha.row(y)[x] != 0;
                        let weight = if opaque { weight } else { weight_transparent };
                        sum += plane.data[y * w + x] * weight;
                        weights += weight;
                    }
                };
                // Those above and on the left have been simplified already.
                add(-1, 0, 2.0, 1.0);
                add(1, -1, 3.0, 1.0);
                add(1, 0, 2.0, 0.0);
                add(1, 1, 2.0, 0.0);
                add(0, -1, 2.0, 0.0);
                add(0, 1, 2.0, 0.0);
                plane.data[y * w + x] = if weights > 0.0 { sum / weights } else { 0.0 };
            }
        }
    }
}

/// Repeats the last column and row of the actual content.
pub(super) fn pad(plane: &mut Plane, w: usize, h: usize) {
    let stride = plane.w;
    for row in plane.data.chunks_exact_mut(stride).take(h) {
        let last = row[w - 1];
        row[w..].fill(last);
    }
    for y in h..plane.h {
        plane.data.copy_within((h - 1) * stride..h * stride, y * stride);
    }
}

/// Access to the parts of an ICC profile.
struct Profile<'a> {
    data: &'a [u8],
}

impl<'a> Profile<'a> {
    fn tag(&self, name: &[u8; 4]) -> Result<&'a [u8]> {
        let count = read_u32(self.data, 128).unwrap_or(0) as usize;
        let entries = self.data.get(132..).unwrap_or_default().chunks_exact(12);
        let entry = entries.take(count).find(|entry| entry[..4] == name[..]).ok_or(COMPLEX)?;
        let start = read_u32(entry, 4).unwrap_or(0) as usize;
        let size = read_u32(entry, 8).unwrap_or(0) as usize;
        self.data.get(start..).and_then(|data| data.get(..size)).ok_or(COMPLEX)
    }

    fn xyz(&self, name: &[u8; 4]) -> Result<[f32; 3]> {
        let tag = self.tag(name)?;
        let value = |i: usize| read_fixed(tag, 8 + 4 * i).ok_or(BROKEN);
        Ok([value(0)?, value(1)?, value(2)?])
    }

    fn curve(&self, name: &[u8; 4]) -> Result<Curve> {
        let tag = self.tag(name)?;
        match tag.get(..4) {
            Some(b"curv") => {
                let count = read_u32(tag, 8).ok_or(BROKEN)? as usize;
                let values: Vec<f32> = tag[12..]
                    .chunks_exact(2)
                    .take(count)
                    .map(|v| f32::from(u16::from_be_bytes([v[0], v[1]])))
                    .collect();
                match (count, &values[..]) {
                    (0, _) => Ok(Curve::Function(TransferFunction::Linear)),
                    (1, &[gamma]) if gamma > 0.0 => {
                        Ok(Curve::Function(TransferFunction::Gamma(256.0 / gamma)))
                    }
                    (2.., _) if values.len() == count => {
                        Ok(Curve::Table(values.iter().map(|v| v / 65535.0).collect()))
                    }
                    _ => Err(BROKEN),
                }
            }
            Some(b"para") => {
                let kind = read_u32(tag, 8).ok_or(BROKEN)? >> 16;
                let count = *[1, 3, 4, 5, 7].get(kind as usize).ok_or(BROKEN)?;
                let mut parameters = [0.0; 7];
                for (i, parameter) in parameters[..count].iter_mut().enumerate() {
                    *parameter = read_fixed(tag, 12 + 4 * i).ok_or(BROKEN)?;
                }
                Ok(Curve::Parametric(kind as u16, parameters))
            }
            _ => Err(BROKEN),
        }
    }
}

const COMPLEX: Error =
    Error::Unsupported("lossy encoding with an ICC profile other than a matrix and curves");
const BROKEN: Error = Error::InvalidInput("the ICC profile is damaged");

fn read_u32(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..)?.get(..4)?;
    Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn read_fixed(data: &[u8], at: usize) -> Option<f32> {
    read_u32(data, at).map(|v| v as i32 as f32 / 65536.0)
}
