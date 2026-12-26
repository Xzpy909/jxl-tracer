//! Image and frame headers.

use crate::bits::{unpack_signed, BitReader, Dist};
use crate::color::{ColorEncoding, OpsinInverse};
use crate::entropy::{read_permutation, Code, PERMUTATION_CONTEXTS, PERMUTATION_COST};
use crate::error::{invalid, Error, Result};
use crate::memory::{Buffer, Charge, Memory};
use crate::tables;

use Dist::{Bits, Val};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Size {
    pub(crate) width: usize,
    pub(crate) height: usize,
}

const RATIOS: [(u64, u64); 7] = [(1, 1), (12, 10), (4, 3), (3, 2), (16, 9), (5, 4), (2, 1)];

impl Size {
    fn new(width: Option<u32>, height: u32, ratio: u32) -> Self {
        let width = width.map_or_else(
            || {
                let (num, den) = RATIOS[ratio as usize - 1];
                (u64::from(height) * num / den) as usize
            },
            |w| w as usize,
        );
        Size { width, height: height as usize }
    }

    fn parse(br: &mut BitReader) -> Result<Self> {
        let small = br.bool();
        let side = |br: &mut BitReader| {
            if small {
                (br.read(5) + 1) * 8
            } else {
                br.u32([Bits(9, 1), Bits(13, 1), Bits(18, 1), Bits(30, 1)])
            }
        };
        let height = side(br);
        let ratio = br.read(3);
        let width = (ratio == 0).then(|| side(br));
        Self::new(width, height, ratio).checked()
    }

    fn parse_preview(br: &mut BitReader) -> Result<Self> {
        let div8 = br.bool();
        let side = |br: &mut BitReader| {
            if div8 {
                br.u32([Val(16), Val(32), Bits(5, 1), Bits(9, 33)]) * 8
            } else {
                br.u32([Bits(6, 1), Bits(8, 65), Bits(10, 321), Bits(12, 1345)])
            }
        };
        let height = side(br);
        let ratio = br.read(3);
        let width = (ratio == 0).then(|| side(br));
        Self::new(width, height, ratio).checked()
    }

    fn checked(self) -> Result<Self> {
        if self.width == 0 || self.height == 0 {
            return invalid("the image is empty");
        }
        Ok(self)
    }

    pub(crate) fn div_ceil(self, by: usize) -> Self {
        Size { width: self.width.div_ceil(by), height: self.height.div_ceil(by) }
    }
}

/// How samples are stored in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitDepth {
    /// Bits per sample.
    pub bits: u32,
    /// Bits of the exponent for floating point samples, 0 for integers.
    pub exponent_bits: u32,
}

impl BitDepth {
    pub(crate) const EIGHT: BitDepth = BitDepth { bits: 8, exponent_bits: 0 };

    /// Whether samples are floating point numbers.
    pub fn is_float(self) -> bool {
        self.exponent_bits != 0
    }

    fn parse(br: &mut BitReader) -> Result<Self> {
        if br.bool() {
            let bits = br.u32([Val(32), Val(16), Val(24), Bits(6, 1)]);
            let exponent_bits = br.read(4) + 1;
            let mantissa = bits as i32 - exponent_bits as i32 - 1;
            if !(2..=8).contains(&exponent_bits) || !(2..=23).contains(&mantissa) {
                return invalid("floating point format");
            }
            Ok(BitDepth { bits, exponent_bits })
        } else {
            let bits = br.u32([Val(8), Val(10), Val(12), Bits(6, 1)]);
            if bits > 31 {
                return invalid("bits per sample");
            }
            Ok(BitDepth { bits, exponent_bits: 0 })
        }
    }
}

/// What an extra channel holds.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum ExtraChannelKind {
    /// Opacity, 0 is transparent.
    Alpha {
        /// Whether the colour samples are already multiplied by the alpha channel.
        premultiplied: bool,
    },
    /// Distance from the camera.
    Depth,
    /// An additional ink.
    SpotColor {
        /// Colour of the ink.
        rgb: [f32; 3],
        /// Opacity of the ink.
        solidity: f32,
    },
    /// Selected area.
    SelectionMask,
    /// The K of CMYK; 0 is full ink, like the CMY channels.
    Black,
    /// Channel of a colour filter array.
    ColorFilterArray(u32),
    /// Temperature.
    Thermal,
    /// A channel that can be ignored.
    Optional,
}

/// Describes a channel besides the colour channels.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtraChannelInfo {
    /// What the channel holds.
    pub kind: ExtraChannelKind,
    /// How samples are stored in the file.
    pub bit_depth: BitDepth,
    /// Name of the channel, often empty.
    pub name: String,
    pub(crate) dim_shift: u32,
}

fn parse_name(br: &mut BitReader) -> Result<String> {
    let len = br.u32([Val(0), Bits(4, 0), Bits(5, 16), Bits(10, 48)]) as usize;
    if !br.has(len * 8) {
        return Err(Error::Truncated);
    }
    let bytes: Vec<u8> = (0..len).map(|_| br.read(8) as u8).collect();
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

impl ExtraChannelInfo {
    fn parse(br: &mut BitReader) -> Result<Self> {
        if br.bool() {
            return Ok(ExtraChannelInfo {
                kind: ExtraChannelKind::Alpha { premultiplied: false },
                bit_depth: BitDepth::EIGHT,
                name: String::new(),
                dim_shift: 0,
            });
        }
        let kind = br.enumeration();
        let bit_depth = BitDepth::parse(br)?;
        let dim_shift = br.u32([Val(0), Val(3), Val(4), Bits(3, 1)]);
        if dim_shift > 3 {
            return invalid("extra channel is scaled down too much");
        }
        let name = parse_name(br)?;
        let kind = match kind {
            0 => ExtraChannelKind::Alpha { premultiplied: br.bool() },
            1 => ExtraChannelKind::Depth,
            2 => ExtraChannelKind::SpotColor {
                rgb: [br.f16()?, br.f16()?, br.f16()?],
                solidity: br.f16()?,
            },
            3 => ExtraChannelKind::SelectionMask,
            4 => ExtraChannelKind::Black,
            5 => ExtraChannelKind::ColorFilterArray(br.u32([
                Val(1),
                Bits(2, 0),
                Bits(4, 3),
                Bits(8, 19),
            ])),
            6 => ExtraChannelKind::Thermal,
            16 => ExtraChannelKind::Optional,
            _ => return Err(Error::Unsupported("extra channel type")),
        };
        Ok(ExtraChannelInfo { kind, bit_depth, name, dim_shift })
    }

    pub(crate) fn is_alpha(&self) -> bool {
        matches!(self.kind, ExtraChannelKind::Alpha { .. })
    }

    pub(crate) fn is_premultiplied(&self) -> bool {
        matches!(self.kind, ExtraChannelKind::Alpha { premultiplied: true })
    }
}

/// Timing of an animation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Animation {
    /// Ticks per second, numerator.
    pub ticks_numerator: u32,
    /// Ticks per second, denominator.
    pub ticks_denominator: u32,
    /// How often the animation repeats, 0 for forever.
    pub loops: u32,
    pub(crate) timecodes: bool,
}

impl Animation {
    /// An animation with `numerator / denominator` ticks per second that repeats forever.
    pub fn new(numerator: u32, denominator: u32) -> Self {
        Animation {
            ticks_numerator: numerator,
            ticks_denominator: denominator,
            loops: 0,
            timecodes: false,
        }
    }
}

/// Brightness information for HDR images.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToneMapping {
    /// Brightness of the sample value 1.0 in nits.
    pub intensity_target: f32,
    /// Darkest value in nits.
    pub min_nits: f32,
    /// Whether `linear_below` is relative to the maximum brightness of the display.
    pub relative_to_max_display: bool,
    /// Tone mapping leaves values below this one unchanged.
    pub linear_below: f32,
}

impl ToneMapping {
    pub(crate) const DEFAULT: ToneMapping = ToneMapping {
        intensity_target: 255.0,
        min_nits: 0.0,
        relative_to_max_display: false,
        linear_below: 0.0,
    };

    fn parse(br: &mut BitReader) -> Result<Self> {
        if br.bool() {
            return Ok(Self::DEFAULT);
        }
        let intensity_target = br.f16()?;
        let min_nits = br.f16()?;
        let relative_to_max_display = br.bool();
        let linear_below = br.f16()?;
        if intensity_target <= 0.0
            || !(0.0..=intensity_target).contains(&min_nits)
            || linear_below < 0.0
            || (relative_to_max_display && linear_below > 1.0)
        {
            return invalid("tone mapping");
        }
        Ok(ToneMapping { intensity_target, min_nits, relative_to_max_display, linear_below })
    }
}

/// Kernel weights for 2x, 4x and 8x upsampling.
pub(crate) struct UpsamplingWeights {
    pub(crate) x2: [f32; 15],
    pub(crate) x4: [f32; 55],
    pub(crate) x8: [f32; 210],
}

/// The header of the whole image.
pub(crate) struct ImageHeader {
    pub(crate) size: Size,
    pub(crate) orientation: u32,
    pub(crate) intrinsic_size: Option<Size>,
    pub(crate) preview: Option<Size>,
    pub(crate) animation: Option<Animation>,
    pub(crate) bit_depth: BitDepth,
    pub(crate) extra_channels: Vec<ExtraChannelInfo>,
    pub(crate) xyb_encoded: bool,
    pub(crate) color: ColorEncoding,
    pub(crate) want_icc: bool,
    pub(crate) tone_mapping: ToneMapping,
    pub(crate) opsin: OpsinInverse,
    pub(crate) upsampling: UpsamplingWeights,
    /// Accounts for the extra channels, both here and in [`Info`](crate::Info).
    charge: Charge,
}

impl ImageHeader {
    pub(crate) fn parse(br: &mut BitReader, memory: &Memory) -> Result<Self> {
        if br.read(16) != 0x0AFF {
            return Err(Error::NotJxl);
        }
        let mut header = ImageHeader {
            size: Size::parse(br)?,
            orientation: 1,
            intrinsic_size: None,
            preview: None,
            animation: None,
            bit_depth: BitDepth::EIGHT,
            extra_channels: Vec::new(),
            xyb_encoded: true,
            color: ColorEncoding::SRGB,
            want_icc: false,
            tone_mapping: ToneMapping::DEFAULT,
            opsin: OpsinInverse::DEFAULT,
            upsampling: UpsamplingWeights {
                x2: tables::UPSAMPLING_WEIGHTS_2,
                x4: tables::UPSAMPLING_WEIGHTS_4,
                x8: tables::UPSAMPLING_WEIGHTS_8,
            },
            charge: memory.charge(0)?,
        };
        if !br.bool() {
            header.parse_metadata(br)?;
        }
        if !br.bool() {
            if header.xyb_encoded {
                header.opsin = OpsinInverse::parse(br)?;
            }
            let mask = br.read(3);
            let mut weights = |custom: bool, weights: &mut [f32]| -> Result<()> {
                if custom {
                    for weight in weights {
                        *weight = br.f16()?;
                    }
                }
                Ok(())
            };
            weights(mask & 1 != 0, &mut header.upsampling.x2)?;
            weights(mask & 2 != 0, &mut header.upsampling.x4)?;
            weights(mask & 4 != 0, &mut header.upsampling.x8)?;
        }
        br.check()?;
        Ok(header)
    }

    fn parse_metadata(&mut self, br: &mut BitReader) -> Result<()> {
        let extra_fields = br.bool();
        if extra_fields {
            self.orientation = br.read(3) + 1;
            if br.bool() {
                self.intrinsic_size = Some(Size::parse(br)?);
            }
            if br.bool() {
                self.preview = Some(Size::parse_preview(br)?);
            }
            if br.bool() {
                self.animation = Some(Animation {
                    ticks_numerator: br.u32([Val(100), Val(1000), Bits(10, 1), Bits(30, 1)]),
                    ticks_denominator: br.u32([Val(1), Val(1001), Bits(8, 1), Bits(10, 1)]),
                    loops: br.u32([Val(0), Bits(3, 0), Bits(16, 0), Bits(32, 0)]),
                    timecodes: br.bool(),
                });
            }
        }
        self.bit_depth = BitDepth::parse(br)?;
        // Whether 16 bit buffers are enough for Modular data; we always use 32 bits.
        br.bool();
        let count = br.u32([Val(0), Val(1), Bits(4, 2), Bits(12, 1)]);
        for _ in 0..count {
            br.check()?;
            let info = ExtraChannelInfo::parse(br)?;
            self.charge.grow(2 * info.name.len() + 4 * size_of::<ExtraChannelInfo>())?;
            self.extra_channels.push(info);
        }
        self.xyb_encoded = br.bool();
        (self.color, self.want_icc) = ColorEncoding::parse(br)?;
        if extra_fields {
            self.tone_mapping = ToneMapping::parse(br)?;
        }
        br.extensions()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameKind {
    Regular,
    /// A frame that provides the low frequencies of a later one.
    LowFrequency,
    ReferenceOnly,
    SkipProgressive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColorTransform {
    Xyb,
    None,
    YCbCr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlendMode {
    Replace,
    Add,
    Blend,
    AlphaWeightedAdd,
    Mul,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct BlendingInfo {
    pub(crate) mode: BlendMode,
    pub(crate) alpha_channel: usize,
    pub(crate) clamp: bool,
    pub(crate) source: usize,
}

impl BlendingInfo {
    const REPLACE: BlendingInfo =
        BlendingInfo { mode: BlendMode::Replace, alpha_channel: 0, clamp: false, source: 0 };

    fn parse(br: &mut BitReader, extra_channels: usize, partial: bool) -> Result<Self> {
        let mode = match br.u32([Val(0), Val(1), Val(2), Bits(2, 3)]) {
            0 => BlendMode::Replace,
            1 => BlendMode::Add,
            2 => BlendMode::Blend,
            3 => BlendMode::AlphaWeightedAdd,
            4 => BlendMode::Mul,
            _ => return invalid("blend mode"),
        };
        let mut info = BlendingInfo { mode, ..Self::REPLACE };
        let alpha =
            extra_channels > 0 && matches!(mode, BlendMode::Blend | BlendMode::AlphaWeightedAdd);
        if alpha {
            info.alpha_channel = br.u32([Val(0), Val(1), Val(2), Bits(3, 3)]) as usize;
            if info.alpha_channel >= extra_channels {
                return invalid("alpha channel for blending");
            }
        }
        if alpha || mode == BlendMode::Mul {
            info.clamp = br.bool();
        }
        if mode != BlendMode::Replace || partial {
            info.source = br.read(2) as usize;
        }
        Ok(info)
    }
}

/// Smoothing filters applied after decoding.
#[derive(Clone, Debug)]
pub(crate) struct LoopFilter {
    /// Weights of direct and diagonal neighbours per channel.
    pub(crate) gaborish: Option<[[f32; 2]; 3]>,
    pub(crate) epf_iterations: u32,
    pub(crate) epf_sharp_lut: [f32; 8],
    pub(crate) epf_channel_scale: [f32; 3],
    pub(crate) epf_quant_mul: f32,
    pub(crate) epf_pass0_sigma_scale: f32,
    pub(crate) epf_pass2_sigma_scale: f32,
    pub(crate) epf_border_sad_mul: f32,
    pub(crate) epf_sigma_for_modular: f32,
}

impl LoopFilter {
    pub(crate) const DEFAULT: Self = LoopFilter {
        gaborish: Some([[1.1 * 0.104_699_57, 1.1 * 0.055_680_54]; 3]),
        epf_iterations: 2,
        epf_sharp_lut: [0.0, 1.0 / 7.0, 2.0 / 7.0, 3.0 / 7.0, 4.0 / 7.0, 5.0 / 7.0, 6.0 / 7.0, 1.0],
        epf_channel_scale: [40.0, 5.0, 3.5],
        epf_quant_mul: 0.46,
        epf_pass0_sigma_scale: 0.9,
        epf_pass2_sigma_scale: 6.5,
        epf_border_sad_mul: 2.0 / 3.0,
        epf_sigma_for_modular: 1.0,
    };

    fn parse(br: &mut BitReader, modular: bool) -> Result<Self> {
        let mut lf = Self::DEFAULT;
        if br.bool() {
            return Ok(lf);
        }
        if !br.bool() {
            lf.gaborish = None;
        } else if br.bool() {
            let mut custom = [[0.0; 2]; 3];
            for weights in &mut custom {
                *weights = [br.f16()?, br.f16()?];
                if (1.0 + (weights[0] + weights[1]) * 4.0).abs() < 1e-8 {
                    return invalid("Gaborish weights");
                }
            }
            lf.gaborish = Some(custom);
        }
        lf.epf_iterations = br.read(2);
        if lf.epf_iterations > 0 {
            if !modular && br.bool() {
                for value in &mut lf.epf_sharp_lut {
                    *value = br.f16()?;
                }
            }
            if br.bool() {
                for value in &mut lf.epf_channel_scale {
                    *value = br.f16()?;
                }
                // Two values that decoders do not use.
                br.f16()?;
                br.f16()?;
            }
            if br.bool() {
                if !modular {
                    lf.epf_quant_mul = br.f16()?;
                }
                lf.epf_pass0_sigma_scale = br.f16()?;
                lf.epf_pass2_sigma_scale = br.f16()?;
                lf.epf_border_sad_mul = br.f16()?;
            }
            if modular {
                lf.epf_sigma_for_modular = br.f16()?;
                if lf.epf_sigma_for_modular < 1e-8 {
                    return invalid("edge preserving filter strength");
                }
            }
        }
        br.extensions()?;
        Ok(lf)
    }
}

/// How the coefficients are spread over passes.
#[derive(Clone, Debug)]
pub(crate) struct Passes {
    pub(crate) count: usize,
    pub(crate) shift: Vec<u32>,
    /// `(downsampling, last pass)` pairs.
    pub(crate) downsample: Vec<(u32, u32)>,
}

impl Passes {
    fn parse(br: &mut BitReader) -> Result<Self> {
        let count = br.u32([Val(1), Val(2), Val(3), Bits(3, 4)]) as usize;
        let mut passes = Passes { count, shift: vec![0; count], downsample: Vec::new() };
        if count == 1 {
            return Ok(passes);
        }
        let steps = br.u32([Val(0), Val(1), Val(2), Bits(1, 3)]) as usize;
        if steps >= count {
            return invalid("progressive passes");
        }
        for shift in &mut passes.shift[..count - 1] {
            *shift = br.read(2);
        }
        let factors: Vec<u32> =
            (0..steps).map(|_| br.u32([Val(1), Val(2), Val(4), Val(8)])).collect();
        let last: Vec<u32> =
            (0..steps).map(|_| br.u32([Val(0), Val(1), Val(2), Bits(3, 0)])).collect();
        if factors.windows(2).any(|w| w[1] >= w[0])
            || last.windows(2).any(|w| w[1] <= w[0])
            || last.iter().any(|&l| l as usize >= count)
        {
            return invalid("progressive passes");
        }
        passes.downsample = factors.into_iter().zip(last).collect();
        Ok(passes)
    }

    /// The range of channel shifts that Modular data of a pass covers.
    pub(crate) fn shift_bracket(&self, pass: usize) -> (i32, i32) {
        let mut max_shift = 2;
        let mut min_shift = 3;
        for i in 0..=pass {
            for &(factor, last) in &self.downsample {
                if last as usize == i {
                    min_shift = factor.trailing_zeros() as i32;
                }
            }
            if i + 1 == self.count {
                min_shift = 0;
            }
            if i == pass {
                break;
            }
            max_shift = min_shift - 1;
        }
        (min_shift, max_shift)
    }
}

pub(crate) const FLAG_NOISE: u64 = 1;
pub(crate) const FLAG_PATCHES: u64 = 2;
pub(crate) const FLAG_SPLINES: u64 = 16;
pub(crate) const FLAG_USE_LF_FRAME: u64 = 32;
pub(crate) const FLAG_SKIP_LF_SMOOTHING: u64 = 128;

pub(crate) struct FrameHeader {
    pub(crate) kind: FrameKind,
    pub(crate) modular: bool,
    pub(crate) flags: u64,
    pub(crate) transform: ColorTransform,
    /// Horizontal and vertical shift of each colour channel.
    pub(crate) chroma_shift: [(u32, u32); 3],
    pub(crate) upsampling: u32,
    pub(crate) extra_upsampling: Vec<u32>,
    pub(crate) group_size_shift: u32,
    pub(crate) x_qm_scale: u32,
    pub(crate) b_qm_scale: u32,
    pub(crate) passes: Passes,
    pub(crate) lf_level: u32,
    pub(crate) x0: i32,
    pub(crate) y0: i32,
    /// Size before upsampling is taken into account.
    pub(crate) size: Size,
    pub(crate) partial: bool,
    has_custom_size: bool,
    pub(crate) blending: BlendingInfo,
    pub(crate) extra_blending: Vec<BlendingInfo>,
    pub(crate) duration: u32,
    pub(crate) timecode: u32,
    pub(crate) last: bool,
    pub(crate) save_as_reference: usize,
    pub(crate) save_before_transform: bool,
    pub(crate) name: String,
    pub(crate) filter: LoopFilter,
}

impl FrameHeader {
    pub(crate) fn has_flag(&self, flag: u64) -> bool {
        self.flags & flag != 0
    }

    /// Whether the frame can be shown (as opposed to only being used by others).
    pub(crate) fn is_visible_kind(&self) -> bool {
        matches!(self.kind, FrameKind::Regular | FrameKind::SkipProgressive)
    }

    pub(crate) fn needs_blending(&self) -> bool {
        let replaces = |info: &BlendingInfo| info.mode == BlendMode::Replace;
        self.is_visible_kind()
            && (self.partial
                || self.has_custom_size
                || !replaces(&self.blending)
                || !self.extra_blending.iter().all(replaces))
    }

    pub(crate) fn can_be_referenced(&self) -> bool {
        !self.last
            && self.kind != FrameKind::LowFrequency
            && (self.duration == 0 || self.save_as_reference != 0)
    }

    pub(crate) fn parse(
        br: &mut BitReader,
        image: &ImageHeader,
        image_size: Size,
        preview: bool,
    ) -> Result<Self> {
        let extra = image.extra_channels.len();
        let all_default = br.bool();
        let mut h = FrameHeader {
            kind: FrameKind::Regular,
            modular: false,
            flags: 0,
            transform: if image.xyb_encoded { ColorTransform::Xyb } else { ColorTransform::None },
            chroma_shift: [(0, 0); 3],
            upsampling: 1,
            extra_upsampling: image.extra_channels.iter().map(|c| 1 << c.dim_shift).collect(),
            group_size_shift: 1,
            x_qm_scale: if image.xyb_encoded { 3 } else { 2 },
            b_qm_scale: 2,
            passes: Passes { count: 1, shift: vec![0], downsample: Vec::new() },
            lf_level: 0,
            x0: 0,
            y0: 0,
            size: image_size,
            partial: false,
            has_custom_size: false,
            blending: BlendingInfo::REPLACE,
            extra_blending: vec![BlendingInfo::REPLACE; extra],
            duration: 0,
            timecode: 0,
            last: true,
            save_as_reference: 0,
            save_before_transform: false,
            name: String::new(),
            filter: LoopFilter::parse(&mut BitReader::new(&[1]), false)?,
        };
        if all_default {
            return Ok(h);
        }
        h.kind = match br.read(2) {
            0 => FrameKind::Regular,
            1 => FrameKind::LowFrequency,
            2 => FrameKind::ReferenceOnly,
            _ => FrameKind::SkipProgressive,
        };
        if preview && h.kind != FrameKind::Regular {
            return invalid("preview frame type");
        }
        h.modular = br.bool();
        h.flags = br.u64();
        if !image.xyb_encoded && br.bool() {
            h.transform = ColorTransform::YCbCr;
        }
        let use_lf = h.has_flag(FLAG_USE_LF_FRAME);
        if h.transform == ColorTransform::YCbCr && !use_lf {
            let factors: [(u32, u32); 3] =
                std::array::from_fn(|_| [(0, 0), (1, 1), (1, 0), (0, 1)][br.read(2) as usize]);
            let max_h = factors.iter().map(|f| f.0).max().unwrap_or(0);
            let max_v = factors.iter().map(|f| f.1).max().unwrap_or(0);
            h.chroma_shift = factors.map(|(x, y)| (max_h - x, max_v - y));
        }
        if !use_lf {
            h.upsampling = br.u32([Val(1), Val(2), Val(4), Val(8)]);
            for (up, channel) in h.extra_upsampling.iter_mut().zip(&image.extra_channels) {
                *up = br.u32([Val(1), Val(2), Val(4), Val(8)]) << channel.dim_shift;
                if *up < h.upsampling || *up > 8 {
                    return invalid("upsampling of an extra channel");
                }
            }
        }
        if h.modular {
            h.group_size_shift = br.read(2);
        }
        if !h.modular && h.transform == ColorTransform::Xyb {
            h.x_qm_scale = br.read(3);
            h.b_qm_scale = br.read(3);
        } else {
            h.x_qm_scale = 2;
        }
        if h.kind != FrameKind::ReferenceOnly {
            h.passes = Passes::parse(br)?;
        }
        if h.kind == FrameKind::LowFrequency {
            h.lf_level = br.read(2) + 1;
            h.size = image_size.div_ceil(1 << (3 * h.lf_level));
        } else {
            h.has_custom_size = br.bool();
            if h.has_custom_size {
                let dist = [Bits(8, 0), Bits(11, 256), Bits(14, 2304), Bits(30, 18688)];
                if h.is_visible_kind() {
                    h.x0 = unpack_signed(br.u32(dist));
                    h.y0 = unpack_signed(br.u32(dist));
                }
                h.size = Size { width: br.u32(dist) as usize, height: br.u32(dist) as usize };
                if h.size.width == 0 || h.size.height == 0 {
                    return invalid("the frame is empty");
                }
                h.partial = h.is_visible_kind()
                    && (h.x0 > 0
                        || h.y0 > 0
                        || i64::from(h.x0) + (h.size.width as i64) < image_size.width as i64
                        || i64::from(h.y0) + (h.size.height as i64) < image_size.height as i64);
            }
        }
        if h.is_visible_kind() {
            h.blending = BlendingInfo::parse(br, extra, h.partial)?;
            for info in &mut h.extra_blending {
                *info = BlendingInfo::parse(br, extra, h.partial)?;
            }
            if preview && h.needs_blending() {
                return invalid("preview with blending");
            }
            if let Some(animation) = &image.animation {
                h.duration = br.u32([Val(0), Val(1), Bits(8, 0), Bits(32, 0)]);
                if animation.timecodes {
                    h.timecode = br.read(32);
                }
            }
            h.last = br.bool();
        } else {
            h.last = false;
        }
        if h.kind != FrameKind::LowFrequency && !h.last {
            h.save_as_reference = br.read(2) as usize;
        }
        match h.kind {
            FrameKind::LowFrequency => h.save_before_transform = true,
            FrameKind::ReferenceOnly => {
                h.save_before_transform = br.bool();
                if !h.save_before_transform
                    && (h.size.width < image_size.width || h.size.height < image_size.height)
                {
                    return invalid("reference frame is too small");
                }
            }
            _ => {
                if h.can_be_referenced() && h.blending.mode == BlendMode::Replace && !h.partial {
                    h.save_before_transform = br.bool();
                }
            }
        }
        h.name = parse_name(br)?;
        h.filter = LoopFilter::parse(br, h.modular)?;
        br.extensions()?;
        br.check()?;
        Ok(h)
    }
}

/// Dimensions of the parts of a frame.
#[derive(Clone, Debug)]
pub(crate) struct FrameDims {
    /// Size of the coded samples, before upsampling.
    pub(crate) size: Size,
    /// Size after upsampling.
    pub(crate) full: Size,
    /// Size in 8x8 blocks, rounded up for chroma subsampling.
    pub(crate) blocks: Size,
    pub(crate) group_dim: usize,
    pub(crate) groups: Size,
    pub(crate) lf_groups: Size,
}

impl FrameDims {
    pub(crate) fn new(h: &FrameHeader) -> Self {
        let size = h.size.div_ceil(h.upsampling as usize);
        let max_h = h.chroma_shift.iter().map(|s| s.0).max().unwrap_or(0);
        let max_v = h.chroma_shift.iter().map(|s| s.1).max().unwrap_or(0);
        let blocks = Size {
            width: size.width.div_ceil(8 << max_h) << max_h,
            height: size.height.div_ceil(8 << max_v) << max_v,
        };
        let group_dim = 128 << h.group_size_shift;
        FrameDims {
            size,
            full: h.size,
            blocks,
            group_dim,
            groups: size.div_ceil(group_dim),
            lf_groups: size.div_ceil(group_dim * 8),
        }
    }

    pub(crate) fn num_groups(&self) -> usize {
        self.groups.width * self.groups.height
    }

    pub(crate) fn num_lf_groups(&self) -> usize {
        self.lf_groups.width * self.lf_groups.height
    }
}

/// Reads the table of contents: position and size of each section after the header.
pub(crate) fn parse_toc(
    br: &mut BitReader,
    entries: usize,
    memory: &Memory,
) -> Result<Buffer<(usize, usize)>> {
    if entries > 65536 {
        return invalid("too many sections");
    }
    let _charge = memory.charge(entries * PERMUTATION_COST)?;
    let mut permutation = None;
    if br.bool() {
        if !br.has(entries * 12) {
            return Err(Error::Truncated);
        }
        let code = Code::parse(br, PERMUTATION_CONTEXTS, memory)?;
        let mut reader = code.reader(br, 0);
        permutation = Some(read_permutation(br, &mut reader, 0, entries)?);
        reader.finish()?;
    }
    br.align()?;
    if !br.has(entries * 12) {
        return Err(Error::Truncated);
    }
    let mut sections = memory.zeros(entries)?;
    let mut offset = 0usize;
    for section in &mut sections {
        let size =
            br.u32([Bits(10, 0), Bits(14, 1024), Bits(22, 17408), Bits(30, 4_211_712)]) as usize;
        *section = (offset, size);
        offset = offset.checked_add(size).ok_or(Error::Invalid("section sizes overflow"))?;
    }
    br.align()?;
    br.check()?;
    match permutation {
        Some(order) => memory.collect(order.into_iter().map(|i| sections[i as usize])),
        None => Ok(sections),
    }
}
