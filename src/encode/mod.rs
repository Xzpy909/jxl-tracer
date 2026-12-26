//! Encoding of images.

mod bits;
mod entropy;
mod headers;
mod icc;
mod input;
mod lossless;
mod lossy;
mod lz77;
mod modular;

use crate::color::{ColorEncoding, ColorSpace, TransferFunction};
use crate::error::{Error, Result};
use crate::headers::{Animation, BitDepth, ToneMapping};
use bits::BitWriter;
use headers::{Frame, FrameHeader, ImageHeader, Region};
use input::{Pixels, Previous};

pub use input::{Layout, Samples};

/// How close the encoded image should be to the original.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Quality {
    /// Keeps every sample exactly.
    Lossless,
    /// Lossy, with the given distance from the original. 1.0 is hard to tell from the original,
    /// higher numbers give smaller files. The range is from 0.01 to 25.
    ///
    /// An alpha channel is kept exactly, except that floating point numbers are rounded to 16
    /// bits. Pixels that are fully transparent get another colour, unless
    /// [`EncodeOptions::premultiplied_alpha`] is set.
    Distance(f32),
}

/// How much time to spend on making files small.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Effort {
    /// Several times as fast as `Balanced`, with larger files.
    Fast,
    /// A good compromise.
    #[default]
    Balanced,
    /// Slightly smaller files. This takes several times as long as `Balanced` for lossless
    /// images, and about as long for lossy ones.
    Best,
}

/// Settings for encoding, and properties of the image.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EncodeOptions {
    /// How close the encoded image should be to the original.
    pub quality: Quality,
    /// How much time to spend on making files small.
    pub effort: Effort,
    /// Number of threads to use; 0 stands for the number of processors.
    pub threads: usize,
    /// Number of bits in use for [`Samples::U16`], from 1 to 16. The largest sample value is
    /// `2^bit_depth - 1`. Other sample types ignore this.
    pub bit_depth: u32,
    /// What the colour samples mean. The colour space itself follows from the [`Layout`].
    pub color: ColorEncoding,
    /// An ICC profile that takes the place of `color`.
    ///
    /// Lossy encoding needs a profile that consists of a matrix and curves.
    pub icc: Option<Vec<u8>>,
    /// Whether the colour samples are already multiplied by the alpha channel.
    pub premultiplied_alpha: bool,
    /// How to rotate or mirror the image for display, with the same meaning as in Exif: 1 to 8.
    pub orientation: u32,
    /// Timing for images with several frames.
    pub animation: Option<Animation>,
    /// Brightness information for HDR images.
    pub tone_mapping: ToneMapping,
    /// Exif metadata, starting with a TIFF header.
    pub exif: Option<Vec<u8>>,
    /// XMP metadata.
    pub xml: Option<Vec<u8>>,
}

impl EncodeOptions {
    /// Settings that keep the image exactly as it is.
    pub fn lossless() -> Self {
        Self::new(Quality::Lossless)
    }

    /// Settings for a lossy image. See [`Quality::Distance`].
    pub fn lossy(distance: f32) -> Self {
        Self::new(Quality::Distance(distance))
    }

    fn new(quality: Quality) -> Self {
        EncodeOptions {
            quality,
            effort: Effort::default(),
            threads: 0,
            bit_depth: 16,
            color: ColorEncoding::SRGB,
            icc: None,
            premultiplied_alpha: false,
            orientation: 1,
            animation: None,
            tone_mapping: ToneMapping::DEFAULT,
            exif: None,
            xml: None,
        }
    }
}

/// Encodes a single image.
///
/// Samples are in rows from top to bottom, without gaps, and the samples of a pixel follow each
/// other.
///
/// ```
/// use jxl_tracer::{encode, EncodeOptions, Layout};
///
/// let pixels = [255u8, 0, 0, 0, 0, 255];
/// let file = encode(2, 1, Layout::Rgb, &pixels, &EncodeOptions::lossless())?;
/// assert_eq!(jxl_tracer::decode(&file)?.frames[0].to_rgba8()[..4], [255, 0, 0, 255]);
/// # Ok::<(), jxl_tracer::Error>(())
/// ```
pub fn encode<'a>(
    width: usize,
    height: usize,
    layout: Layout,
    samples: impl Into<Samples<'a>>,
    options: &EncodeOptions,
) -> Result<Vec<u8>> {
    let options = EncodeOptions { animation: None, ..options.clone() };
    let mut encoder = Encoder::new(width, height, layout, options)?;
    encoder.add_frame(samples, 0)?;
    encoder.finish()
}

/// Encodes an animation frame by frame. [`encode`] is simpler for a single image.
pub struct Encoder {
    width: usize,
    height: usize,
    layout: Layout,
    options: EncodeOptions,
    /// The type of samples, known after the first frame.
    depth: Option<BitDepth>,
    frames: Vec<u8>,
    /// Whether the last frame is the last one of all is only known later.
    pending: Option<Frame>,
    previous: Option<Previous>,
}

fn wrong<T>(what: &'static str) -> Result<T> {
    Err(Error::InvalidInput(what))
}

impl Encoder {
    /// Checks the options and prepares for encoding.
    pub fn new(
        width: usize,
        height: usize,
        layout: Layout,
        mut options: EncodeOptions,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return wrong("the image is empty");
        }
        if width.max(height) > 1 << 30 || width.saturating_mul(height) > 1 << 40 {
            return wrong("the image is too large");
        }
        if !(1..=16).contains(&options.bit_depth) {
            return wrong("bit depth");
        }
        if !(1..=8).contains(&options.orientation) {
            return wrong("orientation");
        }
        if let Quality::Distance(distance) = &mut options.quality {
            if distance.is_nan() {
                return wrong("distance");
            }
            *distance = distance.clamp(0.01, 25.0);
        }
        if let Some(animation) = &options.animation {
            if !(1..=1 << 30).contains(&animation.ticks_numerator)
                || !(1..=1024).contains(&animation.ticks_denominator)
            {
                return wrong("speed of the animation");
            }
        }
        let tone = &options.tone_mapping;
        if !(tone.intensity_target > 0.0 && tone.intensity_target < 65504.0)
            || !(0.0..=tone.intensity_target).contains(&tone.min_nits)
            || !(0.0..65504.0).contains(&tone.linear_below)
            || (tone.relative_to_max_display && tone.linear_below > 1.0)
        {
            return wrong("tone mapping");
        }
        options.color.space = if layout.has_color() { ColorSpace::Rgb } else { ColorSpace::Gray };
        if let Some(icc) = &options.icc {
            let space: &[u8] = if layout.has_color() { b"RGB " } else { b"GRAY" };
            if icc.len() > 1 << 28 || icc.get(16..20) != Some(space) {
                return wrong("the ICC profile does not fit the samples");
            }
        } else {
            check_color(&options.color)?;
        }
        if options.threads == 0 {
            options.threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        }
        Ok(Encoder {
            width,
            height,
            layout,
            options,
            depth: None,
            frames: Vec::new(),
            pending: None,
            previous: None,
        })
    }

    /// Adds a frame that is shown for `duration` ticks, at least 1. All frames need the same type
    /// of samples. Without [`EncodeOptions::animation`] there can only be one frame, and the
    /// duration is ignored.
    pub fn add_frame<'a>(&mut self, samples: impl Into<Samples<'a>>, duration: u32) -> Result<()> {
        let samples = samples.into();
        let channels = self.layout.channels();
        if Some(samples.len())
            != self.width.checked_mul(self.height).and_then(|n| n.checked_mul(channels))
        {
            return wrong("the number of samples does not fit the size");
        }
        let animated = self.options.animation.is_some();
        if self.pending.is_some() && !animated {
            return wrong("more than one frame without an animation");
        }
        let depth = samples.bit_depth(self.options.bit_depth);
        if *self.depth.get_or_insert(depth) != depth {
            return wrong("frames with different types of samples");
        }
        if let Samples::U16(data) = samples {
            let largest = u16::MAX >> (16 - depth.bits);
            if largest < u16::MAX && data.iter().any(|&v| v > largest) {
                return wrong("a sample is larger than the bit depth allows");
            }
        }
        if let Some(mut frame) = self.pending.take() {
            frame.header.last = false;
            frame.write(&mut self.frames);
        }

        let whole = Region { x: 0, y: 0, w: self.width, h: self.height };
        let mut region = whole;
        if let Some(previous) = &self.previous {
            region = previous.changed_region(samples, self.width, channels);
        }
        if animated {
            self.previous = Some(Previous::new(samples));
        }
        let pixels = Pixels { samples, width: self.width, channels, region };
        let mut header = FrameHeader {
            region: (region != whole).then_some(region),
            duration: animated.then_some(duration.max(1)),
            ..FrameHeader::modular(self.layout.has_alpha())
        };
        self.pending = Some(match self.options.quality {
            Quality::Lossless => {
                let settings = lossless::settings(self.options.effort);
                let sections = lossless::sections(&pixels, &settings, self.options.threads);
                Frame { header, sections }
            }
            Quality::Distance(distance) => {
                let icc = self.options.icc.as_deref();
                let brightest = self.options.tone_mapping.intensity_target;
                let settings = lossy::Settings {
                    distance,
                    effort: self.options.effort,
                    threads: self.options.threads,
                    color: &lossy::ToXyb::new(&self.options.color, icc, brightest)?,
                    largest: (1u32 << depth.bits.min(16)) - 1,
                    hide_transparent: !self.options.premultiplied_alpha,
                };
                let (patches, sections) = lossy::sections(&pixels, &settings, &mut header)?;
                if let Some(patches) = patches {
                    patches.write(&mut self.frames);
                }
                Frame { header, sections }
            }
        });
        Ok(())
    }

    /// Returns the finished file. There has to be at least one frame.
    pub fn finish(mut self) -> Result<Vec<u8>> {
        let (Some(frame), Some(depth)) = (self.pending.take(), self.depth) else {
            return wrong("there are no frames");
        };
        let lossless = self.options.quality == Quality::Lossless;
        let alpha_depth = if depth.is_float() && !lossless {
            BitDepth { bits: 16, exponent_bits: 0 }
        } else {
            depth
        };
        let premultiplied = self.options.premultiplied_alpha;
        let header = ImageHeader {
            width: self.width,
            height: self.height,
            orientation: self.options.orientation,
            animation: self.options.animation,
            bit_depth: depth,
            alpha: self.layout.has_alpha().then_some((alpha_depth, premultiplied)),
            xyb: !lossless,
            color: self.options.color,
            icc: self.options.icc.as_deref(),
            tone_mapping: self.options.tone_mapping,
        };
        let mut writer = BitWriter::default();
        header.write(&mut writer);
        let mut out = writer.finish();
        out.append(&mut self.frames);
        frame.write(&mut out);
        let (exif, xml) = (self.options.exif.as_deref(), self.options.xml.as_deref());
        Ok(headers::wrap(out, &header, exif, xml))
    }
}

fn check_color(color: &ColorEncoding) -> Result<()> {
    use crate::color::{Primaries, WhitePoint};
    if let TransferFunction::Gamma(gamma) = color.transfer {
        if !(1.0 / 8192.0 + 1e-6..=1.0).contains(&gamma) {
            return wrong("gamma");
        }
    }
    if color.transfer == TransferFunction::Unknown {
        return wrong("transfer function");
    }
    let mut points = Vec::new();
    if let WhitePoint::Custom(white) = color.white_point {
        points.push(white);
    }
    if let (Primaries::Custom(primaries), ColorSpace::Rgb) = (color.primaries, color.space) {
        points.extend(primaries);
    }
    if points.iter().any(|c| !(-2.0..=2.0).contains(&c.x) || !(-2.0..=2.0).contains(&c.y)) {
        return wrong("chromaticity");
    }
    Ok(())
}
