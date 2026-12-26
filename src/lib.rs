//! A JPEG XL decoder and encoder written in safe Rust, without dependencies.
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let data = std::fs::read("whiplash.jxl")?;
//! let image = jxl_tracer::decode(&data)?;
//! let frame = &image.frames[0];
//! let rgba: Vec<u8> = frame.to_rgba8();
//! assert_eq!(rgba.len(), frame.width * frame.height * 4);
//! # Ok(())
//! # }
//! ```
//!
//! Animations can be decoded one frame at a time with a [`Decoder`].
//!
//! [`encode()`] makes lossless and lossy files, and an [`Encoder`] makes animations:
//!
//! ```
//! use jxl_tracer::{encode, EncodeOptions, Layout};
//!
//! let (width, height) = (64, 48);
//! let rgb = vec![200u8; width * height * 3];
//! let lossless = encode(width, height, Layout::Rgb, &rgb, &EncodeOptions::lossless())?;
//! let lossy = encode(width, height, Layout::Rgb, &rgb, &EncodeOptions::lossy(1.0))?;
//! # Ok::<(), jxl_tracer::Error>(())
//! ```
//!
//! # Colours
//!
//! Samples are in the colour space given by [`Info::color`], or by [`Info::icc`] if there is a
//! profile; this crate does not convert between colour spaces. Most lossy files use an internal
//! colour space that can be converted to any other. If such a file has an ICC profile, the samples
//! are converted to sRGB instead of the space of the profile.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod bits;
mod color;
mod container;
mod encode;
mod entropy;
mod error;
mod frame;
mod headers;
mod icc;
mod memory;
mod modular;
mod output;
mod par;
mod render;
mod tables;
mod vardct;

use bits::BitReader;
use container::Codestream;
use frame::{Context, State};
use headers::{FrameKind, ImageHeader, Size};
use memory::{Charge, Memory};

pub use color::{
    Chromaticity, ColorEncoding, ColorSpace, Primaries, RenderingIntent, TransferFunction,
    WhitePoint,
};
pub use encode::{encode, Effort, EncodeOptions, Encoder, Layout, Quality, Samples};
pub use error::{Error, Result};
pub use headers::{Animation, BitDepth, ExtraChannelInfo, ExtraChannelKind, ToneMapping};
pub use output::Frame;

/// Settings for decoding.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Options {
    /// Largest number of samples (width times height times number of channels) to accept.
    ///
    /// The number of channels includes three for the colours.
    pub max_samples: usize,
    /// Largest number of bytes that a decoder may use at the same time; 0 stands for 16 bytes for
    /// each of `max_samples`, plus 64 MiB.
    ///
    /// This covers everything that depends on the file, including frames that later ones refer to.
    /// It leaves out the file itself, frames that [`Decoder::next_frame`] has returned, and a few
    /// megabytes for threads and constant tables. Decoding fails with [`Error::TooLarge`] rather
    /// than use more.
    ///
    /// Most images need 8 to 12 bytes per sample, and 4 more for each earlier frame that is still
    /// needed. If there is not enough memory for several threads, one has to do.
    pub max_memory: usize,
    /// Number of threads to use; 0 stands for the number of processors.
    pub threads: usize,
    /// Whether to draw spot colours on top of the image. Their channels are available either way.
    pub render_spot_colors: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { max_samples: 1 << 29, max_memory: 0, threads: 0, render_spot_colors: true }
    }
}

/// What is known about an image without decoding it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Info {
    /// Width in pixels, with the orientation taken into account.
    pub width: usize,
    /// Height in pixels, with the orientation taken into account.
    pub height: usize,
    /// Size at which the image should be displayed, if that is different.
    pub intrinsic_size: Option<(usize, usize)>,
    /// The orientation from the file, with the same meaning as in Exif. Frames are already
    /// rotated accordingly, so there is usually no need to look at this.
    pub orientation: u32,
    /// How colour samples were stored before compression.
    pub bit_depth: BitDepth,
    /// Colour encoding of the decoded samples. Not meaningful if there is an ICC profile.
    pub color: ColorEncoding,
    /// ICC profile of the decoded samples.
    pub icc: Option<Vec<u8>>,
    /// ICC profile of the original image, if samples were converted from it to `color`.
    pub original_icc: Option<Vec<u8>>,
    /// Channels besides the colours.
    pub extra_channels: Vec<ExtraChannelInfo>,
    /// Timing, if the image is an animation.
    pub animation: Option<Animation>,
    /// Size of the embedded preview.
    pub preview_size: Option<(usize, usize)>,
    /// Brightness information for HDR images.
    pub tone_mapping: ToneMapping,
    /// Exif metadata, starting with a TIFF header.
    pub exif: Option<Vec<u8>>,
    /// XMP metadata.
    pub xml: Option<Vec<u8>>,
}

impl Info {
    /// Whether there is an alpha channel.
    pub fn has_alpha(&self) -> bool {
        self.extra_channels.iter().any(ExtraChannelInfo::is_alpha)
    }
}

/// Whether the data looks like a JPEG XL file.
pub fn is_jxl(data: &[u8]) -> bool {
    container::has_signature(data) || data.starts_with(&[0xFF, 0x0A])
}

/// A completely decoded image.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Image {
    /// Properties of the image.
    pub info: Info,
    /// All frames; at least one. Images that are not animations have exactly one frame.
    pub frames: Vec<Frame>,
}

/// Decodes a file with the default [`Options`].
///
/// All frames of an animation are kept in memory, and count towards
/// [`max_memory`](Options::max_memory); a [`Decoder`] avoids that.
pub fn decode(data: &[u8]) -> Result<Image> {
    decode_all(Decoder::new(data)?)
}

fn decode_all(mut decoder: Decoder) -> Result<Image> {
    let mut frames = Vec::new();
    let mut charge = decoder.memory.charge(0)?;
    while let Some(frame) = decoder.next_frame()? {
        charge.grow(frame.bytes() + 2 * size_of::<Frame>() + frame.name.len())?;
        frames.push(frame);
    }
    Ok(Image { info: decoder.info, frames })
}

/// Decodes the frames of an image one by one.
pub struct Decoder<'a> {
    data: Codestream<'a>,
    header: ImageHeader,
    info: Info,
    options: Options,
    preview_start: Option<usize>,
    /// Where the next frame starts, or `None` at the end.
    position: Option<usize>,
    state: State,
    memory: Memory,
    /// Accounts for the metadata in `info`.
    _charge: Charge,
}

impl<'a> Decoder<'a> {
    /// Reads the headers of a file.
    pub fn new(data: &'a [u8]) -> Result<Self> {
        Self::with_options(data, Options::default())
    }

    /// Reads the headers of a file.
    pub fn with_options(data: &'a [u8], mut options: Options) -> Result<Self> {
        if options.threads == 0 {
            options.threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        }
        if options.max_memory == 0 {
            options.max_memory = options.max_samples.saturating_mul(16).saturating_add(64 << 20);
        }
        let memory = Memory::new(options.max_memory);
        memory.explain(Self::read_headers(data, options, &memory))
    }

    fn read_headers(data: &'a [u8], options: Options, memory: &Memory) -> Result<Self> {
        let container = container::parse(data, memory)?;
        let data = container.codestream;
        let mut br = BitReader::new(&data);
        let header = ImageHeader::parse(&mut br, memory)?;
        let icc = if header.want_icc { Some(icc::read(&mut br, memory)?) } else { None };
        br.align()?;
        br.check()?;
        let position = br.bit_pos() / 8;

        let mut color = header.color;
        let sizes =
            [icc.as_deref(), container.exif, container.xml].map(|data| data.map_or(0, <[u8]>::len));
        let charge = memory.charge(sizes.iter().sum())?;
        let (mut icc, mut original_icc) = (icc.map(|icc| icc.to_vec()), None);
        let convertible = !matches!(color.space, ColorSpace::Unknown)
            && color.transfer != TransferFunction::Unknown;
        if header.xyb_encoded && (icc.is_some() || !convertible) {
            original_icc = icc.take();
            color = ColorEncoding { space: color.space, ..ColorEncoding::SRGB };
            if color.space != ColorSpace::Gray {
                color.space = ColorSpace::Rgb;
            }
        }
        let swap = header.orientation > 4;
        let oriented = |s: Size| if swap { (s.height, s.width) } else { (s.width, s.height) };
        let (width, height) = oriented(header.size);
        let info = Info {
            width,
            height,
            intrinsic_size: header.intrinsic_size.map(oriented),
            orientation: header.orientation,
            bit_depth: header.bit_depth,
            color,
            icc,
            original_icc,
            extra_channels: header.extra_channels.clone(),
            animation: header.animation,
            preview_size: header.preview.map(oriented),
            tone_mapping: header.tone_mapping,
            exif: container.exif.map(<[u8]>::to_vec),
            xml: container.xml.map(<[u8]>::to_vec),
        };
        let mut decoder = Decoder {
            data,
            header,
            info,
            options,
            preview_start: None,
            position: Some(position),
            state: State::default(),
            memory: memory.clone(),
            _charge: charge,
        };
        if decoder.header.preview.is_some() {
            decoder.preview_start = Some(position);
            let end = decoder.context().locate(position, decoder.header.preview)?.end;
            decoder.position = Some(end);
        }
        Ok(decoder)
    }

    /// Properties of the image.
    pub fn info(&self) -> &Info {
        &self.info
    }

    fn context(&self) -> Context<'_> {
        Context {
            data: &self.data,
            header: &self.header,
            target: self.info.color,
            threads: self.options.threads,
            max_samples: self.options.max_samples,
            memory: &self.memory,
        }
    }

    /// Decodes the small preview that some files contain.
    pub fn preview(&self) -> Result<Option<Frame>> {
        let Some(start) = self.preview_start else { return Ok(None) };
        let context = self.context();
        let located = context.locate(start, self.header.preview)?;
        let planes = context.decode(&located, &mut State::default(), self.header.preview)?;
        planes.map(|planes| self.output(&located.header, planes)).transpose()
    }

    /// Decodes the next frame. Returns `None` after the last one.
    pub fn next_frame(&mut self) -> Result<Option<Frame>> {
        while let Some(start) = self.position.take() {
            let mut state = std::mem::take(&mut self.state);
            let context = self.context();
            let located = context.locate(start, None)?;
            let planes = context.decode(&located, &mut state, None)?;
            let header = &located.header;
            let frame = planes.map(|planes| self.output(header, planes)).transpose()?;
            self.state = state;
            if !header.last {
                self.position = Some(located.end);
            }
            if frame.is_some() {
                return Ok(frame);
            }
            if header.last && header.kind != FrameKind::Regular {
                return error::invalid("the last frame is not visible");
            }
        }
        Ok(None)
    }

    fn output(
        &self,
        header: &headers::FrameHeader,
        planes: std::sync::Arc<Vec<render::Plane>>,
    ) -> Result<Frame> {
        let spot_colors = self.options.render_spot_colors;
        Frame::new(header, planes, &self.info, spot_colors, &self.memory)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collected_frames_count() {
        let (w, h) = (100, 100);
        let mut options = EncodeOptions::lossless();
        options.animation = Some(Animation::new(10, 1));
        let mut encoder = Encoder::new(w, h, Layout::Gray, options).unwrap();
        for i in 0..50u8 {
            encoder.add_frame(&vec![i; w * h][..], 1).unwrap();
        }
        let file = encoder.finish().unwrap();
        let decoder = |frames: usize| {
            let options = Options { max_memory: frames * w * h * 4, ..Options::default() };
            Decoder::with_options(&file, options).unwrap()
        };
        // One by one, only a few frames are needed at a time.
        let mut single = decoder(20);
        let count = std::iter::from_fn(|| single.next_frame().unwrap()).count();
        assert_eq!(count, 50);
        assert_eq!(decode_all(decoder(20)).unwrap_err(), Error::TooLarge);
        assert_eq!(decode_all(decoder(70)).unwrap().frames.len(), 50);
    }
}
