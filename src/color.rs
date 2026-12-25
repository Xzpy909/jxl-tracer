//! Colour encodings and conversion from XYB.

use crate::bits::{unpack_signed, BitReader, Dist};
use crate::error::{invalid, Error, Result};

use Dist::Bits;

pub(crate) type Matrix = [[f32; 3]; 3];

/// Luminance of the sRGB primaries.
pub(crate) const LUMINANCES: [f32; 3] = [0.2126, 0.7152, 0.0722];
/// From linear sRGB to what the receptors of the eye see; the inverse of the default
/// `OpsinInverse::matrix`.
pub(crate) const OPSIN_ABSORBANCE: Matrix =
    [[0.3, 0.622, 0.078], [0.23, 0.692, 0.078], [0.243_422_69, 0.204_767_44, 0.551_809_87]];
pub(crate) const OPSIN_BIAS: f32 = 0.003_793_073_3;

/// What the colour channels stand for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColorSpace {
    /// Red, green and blue.
    Rgb,
    /// A single grey channel.
    Gray,
    /// The XYB space used inside JPEG XL.
    Xyb,
    /// Only described by the ICC profile, if there is one.
    Unknown,
}

/// CIE 1931 chromaticity coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chromaticity {
    /// The x coordinate.
    pub x: f32,
    /// The y coordinate.
    pub y: f32,
}

const fn xy(x: f32, y: f32) -> Chromaticity {
    Chromaticity { x, y }
}

/// The white point of a colour encoding.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum WhitePoint {
    /// CIE standard illuminant D65.
    D65,
    /// Equal energy.
    E,
    /// The projector white point of DCI-P3.
    Dci,
    /// Any other white point.
    Custom(Chromaticity),
}

impl WhitePoint {
    /// The coordinates of the white point.
    pub fn chromaticity(self) -> Chromaticity {
        match self {
            WhitePoint::D65 => xy(0.3127, 0.3290),
            WhitePoint::E => xy(1.0 / 3.0, 1.0 / 3.0),
            WhitePoint::Dci => xy(0.314, 0.351),
            WhitePoint::Custom(c) => c,
        }
    }
}

/// The red, green and blue primaries of a colour encoding.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Primaries {
    /// sRGB and BT.709.
    Srgb,
    /// BT.2020 and BT.2100.
    Bt2100,
    /// DCI-P3 and Display P3.
    P3,
    /// Any other red, green and blue.
    Custom([Chromaticity; 3]),
}

impl Primaries {
    /// The coordinates of red, green and blue.
    pub fn chromaticities(self) -> [Chromaticity; 3] {
        match self {
            Primaries::Srgb => [
                xy(0.639_998_7, 0.330_010_14),
                xy(0.300_003_8, 0.600_003_36),
                xy(0.150_002_05, 0.059_997_204),
            ],
            Primaries::Bt2100 => [xy(0.708, 0.292), xy(0.170, 0.797), xy(0.131, 0.046)],
            Primaries::P3 => [xy(0.680, 0.320), xy(0.265, 0.690), xy(0.150, 0.060)],
            Primaries::Custom(c) => c,
        }
    }
}

/// How sample values relate to light.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum TransferFunction {
    /// BT.709.
    Bt709,
    /// Proportional to light.
    Linear,
    /// sRGB.
    Srgb,
    /// Perceptual quantiser of BT.2100 (HDR).
    Pq,
    /// Gamma 2.6 of DCI-P3.
    Dci,
    /// Hybrid log-gamma of BT.2100 (HDR).
    Hlg,
    /// `sample = light ^ gamma`.
    Gamma(f32),
    /// Only described by the ICC profile, if there is one.
    Unknown,
}

/// How to treat colours a device can't show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum RenderingIntent {
    Perceptual,
    Relative,
    Saturation,
    Absolute,
}

/// The meaning of colour samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorEncoding {
    /// What the channels stand for.
    pub space: ColorSpace,
    /// White point; not meaningful for [`ColorSpace::Xyb`] and [`ColorSpace::Unknown`].
    pub white_point: WhitePoint,
    /// Primaries; only meaningful for [`ColorSpace::Rgb`].
    pub primaries: Primaries,
    /// Transfer function.
    pub transfer: TransferFunction,
    /// Rendering intent.
    pub intent: RenderingIntent,
}

impl ColorEncoding {
    /// Ordinary sRGB.
    pub const SRGB: ColorEncoding = ColorEncoding {
        space: ColorSpace::Rgb,
        white_point: WhitePoint::D65,
        primaries: Primaries::Srgb,
        transfer: TransferFunction::Srgb,
        intent: RenderingIntent::Relative,
    };

    /// Reads the encoding, and whether an ICC profile takes its place.
    pub(crate) fn parse(br: &mut BitReader) -> Result<(Self, bool)> {
        let mut color = Self::SRGB;
        if br.bool() {
            return Ok((color, false));
        }
        let want_icc = br.bool();
        color.space = match br.enumeration() {
            0 => ColorSpace::Rgb,
            1 => ColorSpace::Gray,
            2 => ColorSpace::Xyb,
            3 => ColorSpace::Unknown,
            _ => return invalid("colour space"),
        };
        if want_icc {
            color.transfer = TransferFunction::Unknown;
            return Ok((color, true));
        }
        if color.space != ColorSpace::Xyb {
            color.white_point = match br.enumeration() {
                1 => WhitePoint::D65,
                2 => WhitePoint::Custom(parse_xy(br)),
                10 => WhitePoint::E,
                11 => WhitePoint::Dci,
                _ => return invalid("white point"),
            };
            if color.space != ColorSpace::Gray {
                color.primaries = match br.enumeration() {
                    1 => Primaries::Srgb,
                    2 => Primaries::Custom([parse_xy(br), parse_xy(br), parse_xy(br)]),
                    9 => Primaries::Bt2100,
                    11 => Primaries::P3,
                    _ => return invalid("primaries"),
                };
            }
            color.transfer = if br.bool() {
                let gamma = br.read(24);
                if !(10_000_000 / 8192..=10_000_000).contains(&gamma) {
                    return invalid("gamma");
                }
                TransferFunction::Gamma(gamma as f32 * 1e-7)
            } else {
                match br.enumeration() {
                    1 => TransferFunction::Bt709,
                    8 => TransferFunction::Linear,
                    13 => TransferFunction::Srgb,
                    16 => TransferFunction::Pq,
                    17 => TransferFunction::Dci,
                    18 => TransferFunction::Hlg,
                    _ => return invalid("transfer function"),
                }
            };
        }
        color.intent = match br.enumeration() {
            0 => RenderingIntent::Perceptual,
            1 => RenderingIntent::Relative,
            2 => RenderingIntent::Saturation,
            3 => RenderingIntent::Absolute,
            _ => return invalid("rendering intent"),
        };
        if color.space == ColorSpace::Unknown {
            return invalid("colour space");
        }
        Ok((color, false))
    }
}

fn parse_xy(br: &mut BitReader) -> Chromaticity {
    let mut coordinate = || {
        let dist = [Bits(19, 0), Bits(19, 524_288), Bits(20, 1_048_576), Bits(21, 2_097_152)];
        unpack_signed(br.u32(dist)) as f32 * 1e-6
    };
    xy(coordinate(), coordinate())
}

/// Parameters for converting XYB to linear sRGB.
#[derive(Clone, Debug)]
pub(crate) struct OpsinInverse {
    matrix: Matrix,
    biases: [f32; 3],
    pub(crate) quant_biases: [f32; 4],
}

impl OpsinInverse {
    #[allow(clippy::excessive_precision)]
    pub(crate) const DEFAULT: OpsinInverse = OpsinInverse {
        matrix: [
            [11.031566901960783, -9.866943921568629, -0.16462299647058826],
            [-3.254147380392157, 4.418770392156863, -0.16462299647058826],
            [-3.6588512862745097, 2.7129230470588235, 1.9459282392156863],
        ],
        biases: [-0.0037930732552754493; 3],
        quant_biases: [
            1.0 - 0.05465007330715401,
            1.0 - 0.07005449891748593,
            1.0 - 0.049935103337343655,
            0.145,
        ],
    };

    pub(crate) fn parse(br: &mut BitReader) -> Result<Self> {
        let mut opsin = Self::DEFAULT;
        if br.bool() {
            return Ok(opsin);
        }
        for value in opsin.matrix.iter_mut().flatten() {
            *value = br.f16()?;
        }
        for value in opsin.biases.iter_mut().chain(&mut opsin.quant_biases) {
            *value = br.f16()?;
        }
        Ok(opsin)
    }
}

pub(crate) fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

pub(crate) fn apply(m: &Matrix, v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

pub(crate) fn invert(m: &Matrix) -> Result<Matrix> {
    let m = m.map(|row| row.map(f64::from));
    let cofactor = |r: usize, c: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (c1, c2) = ((c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let det: f64 = (0..3).map(|c| m[0][c] * cofactor(0, c)).sum();
    if det.abs() < 1e-10 {
        return invalid("primaries");
    }
    Ok(std::array::from_fn(|i| std::array::from_fn(|j| (cofactor(j, i) / det) as f32)))
}

fn white_xyz(white: Chromaticity) -> Result<[f32; 3]> {
    if !(0.0..=1.0).contains(&white.x) || white.y <= 0.0 || white.y > 1.0 {
        return invalid("white point");
    }
    Ok([white.x / white.y, 1.0, (1.0 - white.x - white.y) / white.y])
}

/// Matrix from linear RGB to XYZ.
pub(crate) fn rgb_to_xyz(primaries: [Chromaticity; 3], white: Chromaticity) -> Result<Matrix> {
    let [r, g, b] = primaries;
    let m = [[r.x, g.x, b.x], [r.y, g.y, b.y], [1.0 - r.x - r.y, 1.0 - g.x - g.y, 1.0 - b.x - b.y]];
    let scale = apply(&invert(&m)?, white_xyz(white)?);
    Ok(m.map(|row| [row[0] * scale[0], row[1] * scale[1], row[2] * scale[2]]))
}

/// Bradford adaptation from a white point to D50.
pub(crate) fn adapt_to_d50(white: Chromaticity) -> Result<Matrix> {
    const BRADFORD: Matrix =
        [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];
    let from = apply(&BRADFORD, white_xyz(white)?);
    let to = apply(&BRADFORD, [0.96422, 1.0, 0.82521]);
    if from.contains(&0.0) {
        return invalid("white point");
    }
    let scaled: Matrix = std::array::from_fn(|i| BRADFORD[i].map(|v| v * to[i] / from[i]));
    Ok(multiply(&invert(&BRADFORD)?, &scaled))
}

/// The inverse of the HLG system gamma.
pub(crate) fn hlg_exponent(intensity_target: f32) -> f32 {
    (1.0 / 1.2) * 1.111f32.powf(-(intensity_target * 1e-3).log2())
}

/// Converts XYB samples to a colour encoding.
pub(crate) struct XybConverter {
    matrix: Matrix,
    biases: [f32; 3],
    bias_roots: [f32; 3],
    transfer: TransferFunction,
    intensity_target: f32,
    /// Weights and exponent for undoing the HLG system gamma.
    hlg: Option<([f32; 3], f32)>,
}

impl XybConverter {
    /// `target` must have a known transfer function and be RGB or grey.
    pub(crate) fn new(
        opsin: &OpsinInverse,
        target: &ColorEncoding,
        intensity_target: f32,
    ) -> Result<Self> {
        if target.transfer == TransferFunction::Unknown {
            return Err(Error::Unsupported("transfer function"));
        }
        let mut matrix = opsin.matrix;
        let mut luminances = LUMINANCES;
        if target.space == ColorSpace::Gray {
            matrix = multiply(&[luminances; 3], &matrix);
        } else if target.primaries != Primaries::Srgb || target.white_point != WhitePoint::D65 {
            let white = target.white_point.chromaticity();
            let d65 = WhitePoint::D65.chromaticity();
            let srgb_to_xyz =
                multiply(&adapt_to_d50(d65)?, &rgb_to_xyz(Primaries::Srgb.chromaticities(), d65)?);
            let target_to_xyz = rgb_to_xyz(target.primaries.chromaticities(), white)?;
            luminances = target_to_xyz[1];
            let xyz_to_target = invert(&multiply(&adapt_to_d50(white)?, &target_to_xyz))?;
            matrix = multiply(&multiply(&xyz_to_target, &srgb_to_xyz), &matrix);
        }
        let scale = 255.0 / intensity_target;
        let mut hlg = None;
        if target.transfer == TransferFunction::Hlg {
            let gamma = hlg_exponent(intensity_target);
            if (gamma - 1.0).abs() > 0.01 {
                hlg = Some((luminances, gamma - 1.0));
            }
        }
        Ok(XybConverter {
            matrix: matrix.map(|row| row.map(|v| v * scale)),
            biases: opsin.biases,
            bias_roots: opsin.biases.map(f32::cbrt),
            transfer: target.transfer,
            intensity_target,
            hlg,
        })
    }

    /// Converts one row in place.
    pub(crate) fn convert_row(&self, xs: &mut [f32], ys: &mut [f32], bs: &mut [f32]) {
        for ((x, y), b) in xs.iter_mut().zip(ys.iter_mut()).zip(bs.iter_mut()) {
            let mix = [
                *y + *x - self.bias_roots[0],
                *y - *x - self.bias_roots[1],
                *b - self.bias_roots[2],
            ];
            let m: [f32; 3] = std::array::from_fn(|i| mix[i] * mix[i] * mix[i] + self.biases[i]);
            [*x, *y, *b] = apply(&self.matrix, m);
        }
        if let Some((weights, exponent)) = self.hlg {
            for ((r, g), b) in xs.iter_mut().zip(ys.iter_mut()).zip(bs.iter_mut()) {
                let luminance = weights[0] * *r + weights[1] * *g + weights[2] * *b;
                // Black, and rounding errors below it, have no useful ratio.
                let ratio = if luminance > 0.0 { luminance.powf(exponent).min(1e9) } else { 1.0 };
                for v in [r, g, b] {
                    *v *= ratio;
                }
            }
        }
        for row in [xs, ys, bs] {
            self.encode_row(row);
        }
    }

    fn encode_row(&self, row: &mut [f32]) {
        match self.transfer {
            TransferFunction::Linear | TransferFunction::Unknown => {}
            TransferFunction::Srgb => row.iter_mut().for_each(|v| *v = linear_to_srgb(*v)),
            TransferFunction::Bt709 => {
                map(row, |v| if v <= 0.018 { 4.5 * v } else { 1.099 * v.powf(0.45) - 0.099 })
            }
            TransferFunction::Pq => {
                let scale = f64::from(self.intensity_target) * 1e-4;
                map(row, |v| linear_to_pq(f64::from(v.abs()) * scale).copysign(v));
            }
            TransferFunction::Hlg => map(row, |v| linear_to_hlg(v.abs()).copysign(v)),
            TransferFunction::Dci => map(row, |v| power(v, 1.0 / 2.6)),
            TransferFunction::Gamma(gamma) => map(row, |v| power(v, gamma)),
        }
    }
}

fn map(row: &mut [f32], f: impl Fn(f32) -> f32) {
    for v in row {
        *v = f(*v);
    }
}

fn power(v: f32, gamma: f32) -> f32 {
    if v <= 1e-5 {
        0.0
    } else {
        v.powf(gamma)
    }
}

/// Rational approximation of the sRGB curve with an error of about 5e-7.
#[inline(always)]
fn linear_to_srgb(v: f32) -> f32 {
    const P: [f32; 5] = [-5.135_152_6e-4, 5.287_254_6e-3, 0.390_384_3, 1.474_205_3, 0.735_262_96];
    const Q: [f32; 5] = [1.004_519_6e-2, 0.303_667_54, 1.340_816_9, 0.925_848_2, 2.424_867_8e-2];
    let a = v.abs();
    let root = a.sqrt();
    let eval = |c: &[f32; 5]| (((c[4] * root + c[3]) * root + c[2]) * root + c[1]) * root + c[0];
    let curve = eval(&P) / eval(&Q);
    let magnitude = if a > 0.003_130_8 { curve } else { a * 12.92 };
    magnitude.copysign(v)
}

fn linear_to_pq(v: f64) -> f32 {
    if v == 0.0 {
        return 0.0;
    }
    let p = v.powf(2610.0 / 16384.0);
    let num = 3424.0 / 4096.0 + p * (2413.0 / 128.0);
    let den = 1.0 + p * (2392.0 / 128.0);
    (num / den).powf(2523.0 / 32.0) as f32
}

fn linear_to_hlg(v: f32) -> f32 {
    const A: f32 = 0.178_832_77;
    const B: f32 = 1.0 - 4.0 * A;
    const C: f32 = 0.559_910_7;
    if v <= 1.0 / 12.0 {
        (3.0 * v).sqrt()
    } else {
        A * (12.0 * v - B).ln() + C
    }
}
