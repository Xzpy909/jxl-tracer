//! Writes the headers of images and frames, and the container.

use super::bits::{pack_signed, BitWriter};
use crate::bits::Dist;
use crate::color::{
    Chromaticity, ColorEncoding, ColorSpace, Primaries, RenderingIntent, TransferFunction,
    WhitePoint,
};
use crate::container::SIGNATURE;
use crate::headers::{Animation, BitDepth, ToneMapping};

use Dist::{Bits, Val};

/// Position and size of a part of the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    pub(crate) x: usize,
    pub(crate) y: usize,
    pub(crate) w: usize,
    pub(crate) h: usize,
}

/// What is the same for all frames.
pub(crate) struct ImageHeader<'a> {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) orientation: u32,
    pub(crate) animation: Option<Animation>,
    pub(crate) bit_depth: BitDepth,
    /// Format of the alpha channel, and whether colours are multiplied by it.
    pub(crate) alpha: Option<(BitDepth, bool)>,
    pub(crate) xyb: bool,
    pub(crate) color: ColorEncoding,
    pub(crate) icc: Option<&'a [u8]>,
    pub(crate) tone_mapping: ToneMapping,
}

fn write_bit_depth(depth: BitDepth, out: &mut BitWriter) {
    out.bool(depth.is_float());
    if depth.is_float() {
        out.u32([Val(32), Val(16), Val(24), Bits(6, 1)], depth.bits);
        out.write(4, u64::from(depth.exponent_bits - 1));
    } else {
        out.u32([Val(8), Val(10), Val(12), Bits(6, 1)], depth.bits);
    }
}

fn write_size(width: usize, height: usize, out: &mut BitWriter) {
    let small = [width, height].iter().all(|side| side % 8 == 0 && *side <= 256);
    out.bool(small);
    let side = |side: usize, out: &mut BitWriter| {
        if small {
            out.write(5, side as u64 / 8 - 1);
        } else {
            out.u32([Bits(9, 1), Bits(13, 1), Bits(18, 1), Bits(30, 1)], side as u32);
        }
    };
    side(height, out);
    let equal = width == height;
    out.write(3, u64::from(equal));
    if !equal {
        side(width, out);
    }
}

fn write_xy(c: Chromaticity, out: &mut BitWriter) {
    for value in [c.x, c.y] {
        let value = pack_signed((value * 1e6).round() as i32);
        let dist = [Bits(19, 0), Bits(19, 524_288), Bits(20, 1_048_576), Bits(21, 2_097_152)];
        out.u32(dist, value.min(4_194_303));
    }
}

fn write_color(color: &ColorEncoding, icc: bool, out: &mut BitWriter) {
    let default = !icc && *color == ColorEncoding::SRGB;
    out.bool(default);
    if default {
        return;
    }
    out.bool(icc);
    let gray = color.space == ColorSpace::Gray;
    out.enumeration(u32::from(gray));
    if icc {
        return;
    }
    match color.white_point {
        WhitePoint::D65 => out.enumeration(1),
        WhitePoint::E => out.enumeration(10),
        WhitePoint::Dci => out.enumeration(11),
        WhitePoint::Custom(white) => {
            out.enumeration(2);
            write_xy(white, out);
        }
    }
    if !gray {
        match color.primaries {
            Primaries::Srgb => out.enumeration(1),
            Primaries::Bt2100 => out.enumeration(9),
            Primaries::P3 => out.enumeration(11),
            Primaries::Custom(primaries) => {
                out.enumeration(2);
                primaries.iter().for_each(|&primary| write_xy(primary, out));
            }
        }
    }
    let transfer = match color.transfer {
        TransferFunction::Gamma(gamma) => {
            out.bool(true);
            out.write(24, (gamma * 1e7).round() as u64);
            None
        }
        TransferFunction::Bt709 => Some(1),
        TransferFunction::Linear => Some(8),
        TransferFunction::Srgb | TransferFunction::Unknown => Some(13),
        TransferFunction::Pq => Some(16),
        TransferFunction::Dci => Some(17),
        TransferFunction::Hlg => Some(18),
    };
    if let Some(transfer) = transfer {
        out.bool(false);
        out.enumeration(transfer);
    }
    out.enumeration(match color.intent {
        RenderingIntent::Perceptual => 0,
        RenderingIntent::Relative => 1,
        RenderingIntent::Saturation => 2,
        RenderingIntent::Absolute => 3,
    });
}

impl ImageHeader<'_> {
    pub(crate) fn write(&self, out: &mut BitWriter) {
        out.write(16, 0x0AFF);
        write_size(self.width, self.height, out);
        let default_tone_mapping = self.tone_mapping == ToneMapping::DEFAULT;
        // Not everything has its default value.
        out.bool(false);
        let extra = self.orientation != 1 || self.animation.is_some() || !default_tone_mapping;
        out.bool(extra);
        if extra {
            out.write(3, u64::from(self.orientation - 1));
            // Neither an intrinsic size nor a preview
            out.write(2, 0);
            out.bool(self.animation.is_some());
            if let Some(animation) = &self.animation {
                let numerator = [Val(100), Val(1000), Bits(10, 1), Bits(30, 1)];
                out.u32(numerator, animation.ticks_numerator);
                let denominator = [Val(1), Val(1001), Bits(8, 1), Bits(10, 1)];
                out.u32(denominator, animation.ticks_denominator);
                out.u32([Val(0), Bits(3, 0), Bits(16, 0), Bits(32, 0)], animation.loops);
                out.bool(false);
            }
        }
        write_bit_depth(self.bit_depth, out);
        out.bool(self.small_numbers());
        out.u32([Val(0), Val(1), Bits(4, 2), Bits(12, 1)], u32::from(self.alpha.is_some()));
        if let Some((depth, premultiplied)) = self.alpha {
            let default = depth == BitDepth::EIGHT && !premultiplied;
            out.bool(default);
            if !default {
                out.enumeration(0);
                write_bit_depth(depth, out);
                // Full resolution and no name
                out.write(4, 0);
                out.bool(premultiplied);
            }
        }
        out.bool(self.xyb);
        write_color(&self.color, self.icc.is_some(), out);
        if extra {
            out.bool(default_tone_mapping);
            if !default_tone_mapping {
                out.f16(self.tone_mapping.intensity_target);
                out.f16(self.tone_mapping.min_nits);
                out.bool(self.tone_mapping.relative_to_max_display);
                out.f16(self.tone_mapping.linear_below);
            }
        }
        // No extensions, and default parameters of the colour transform and upsampling
        out.u64(0);
        out.bool(true);
        if let Some(icc) = self.icc {
            super::icc::write(icc, out);
        }
        out.align();
    }

    /// Whether 16 bits are enough for the Modular mode.
    fn small_numbers(&self) -> bool {
        let is_small = |depth: BitDepth| depth.bits <= 12;
        (self.xyb || is_small(self.bit_depth))
            && self.alpha.map_or(true, |(depth, _)| is_small(depth))
    }

    /// Whether the image exceeds the limits that every decoder has to support.
    fn needs_level_10(&self) -> bool {
        let (w, h) = (self.width, self.height);
        !self.small_numbers()
            || w.max(h) > 1 << 18
            || w.saturating_mul(h) > 1 << 28
            || self.icc.map_or(false, |icc| icc.len() > 1 << 22)
    }
}

/// The parts of a frame header that differ between images.
#[derive(Clone, Debug)]
pub(crate) struct FrameHeader {
    /// Where to store a frame that isn't shown. It has a region, whose position doesn't matter.
    pub(crate) reference_only: Option<u32>,
    pub(crate) modular: bool,
    pub(crate) xyb: bool,
    pub(crate) alpha: bool,
    pub(crate) flags: u64,
    pub(crate) group_size_shift: u32,
    pub(crate) x_qm_scale: u32,
    pub(crate) b_qm_scale: u32,
    pub(crate) gaborish: bool,
    pub(crate) epf_iterations: u32,
    /// Where the frame is if it doesn't cover the whole image. The rest is taken from the
    /// previous frame.
    pub(crate) region: Option<Region>,
    /// Duration of a frame in an animation
    pub(crate) duration: Option<u32>,
    pub(crate) last: bool,
}

/// Every frame of an animation gets stored in this place for the next one.
const REFERENCE: u64 = 1;

impl FrameHeader {
    /// A frame in the Modular mode that covers the whole image, without filters.
    pub(crate) fn modular(alpha: bool) -> Self {
        FrameHeader {
            reference_only: None,
            modular: true,
            xyb: false,
            alpha,
            flags: 0,
            group_size_shift: 3,
            x_qm_scale: 2,
            b_qm_scale: 2,
            gaborish: false,
            epf_iterations: 0,
            region: None,
            duration: None,
            last: true,
        }
    }

    fn write(&self, out: &mut BitWriter) {
        out.bool(false);
        let visible = self.reference_only.is_none();
        out.write(2, if visible { 0 } else { 2 });
        out.bool(self.modular);
        out.u64(self.flags);
        if !self.xyb {
            // No YCbCr
            out.bool(false);
        }
        // No upsampling
        out.write(2, 0);
        if self.alpha {
            out.write(2, 0);
        }
        if self.modular {
            out.write(2, u64::from(self.group_size_shift));
        } else if self.xyb {
            out.write(3, u64::from(self.x_qm_scale));
            out.write(3, u64::from(self.b_qm_scale));
        }
        if visible {
            // One pass
            out.write(2, 0);
        }
        out.bool(self.region.is_some());
        if let Some(region) = &self.region {
            let dist = [Bits(8, 0), Bits(11, 256), Bits(14, 2304), Bits(30, 18688)];
            if visible {
                out.u32(dist, pack_signed(region.x as i32));
                out.u32(dist, pack_signed(region.y as i32));
            }
            out.u32(dist, region.w as u32);
            out.u32(dist, region.h as u32);
        }
        if let Some(place) = self.reference_only {
            out.write(2, u64::from(place));
            // Store it before the conversion of colours.
            out.bool(true);
        } else {
            self.write_blending(out);
        }
        // No name
        out.write(2, 0);
        let default_filter = self.gaborish && self.epf_iterations == 2;
        out.bool(default_filter);
        if !default_filter {
            out.bool(self.gaborish);
            if self.gaborish {
                out.bool(false);
            }
            out.write(2, u64::from(self.epf_iterations));
            if self.epf_iterations > 0 {
                // Default parameters
                out.write(if self.modular { 2 } else { 3 }, 0);
                if self.modular {
                    out.f16(1.0);
                }
            }
            out.u64(0);
        }
        out.u64(0);
    }

    fn write_blending(&self, out: &mut BitWriter) {
        for _ in 0..1 + usize::from(self.alpha) {
            // Replaces what was there before.
            out.write(2, 0);
            if self.region.is_some() {
                out.write(2, REFERENCE);
            }
        }
        if let Some(duration) = self.duration {
            out.u32([Val(0), Val(1), Bits(8, 0), Bits(32, 0)], duration);
        }
        out.bool(self.last);
        if !self.last {
            out.write(2, REFERENCE);
            if self.region.is_none() {
                // Store it after the conversion of colours.
                out.bool(false);
            }
        }
    }
}

/// A frame that is ready to be written.
pub(crate) struct Frame {
    pub(crate) header: FrameHeader,
    pub(crate) sections: Vec<Vec<u8>>,
}

impl Frame {
    pub(crate) fn write(&self, out: &mut Vec<u8>) {
        let mut writer = BitWriter::default();
        self.header.write(&mut writer);
        // The sections are in their natural order.
        writer.bool(false);
        writer.align();
        for section in &self.sections {
            let dist = [Bits(10, 0), Bits(14, 1024), Bits(22, 17408), Bits(30, 4_211_712)];
            writer.u32(dist, section.len() as u32);
        }
        out.append(&mut writer.finish());
        for section in &self.sections {
            out.extend_from_slice(section);
        }
    }
}

fn write_box(kind: &[u8; 4], parts: &[&[u8]], out: &mut Vec<u8>) {
    let size = 8 + parts.iter().map(|part| part.len() as u64).sum::<u64>();
    match u32::try_from(size) {
        Ok(size) => {
            out.extend(size.to_be_bytes());
            out.extend_from_slice(kind);
        }
        Err(_) => {
            out.extend(1u32.to_be_bytes());
            out.extend_from_slice(kind);
            out.extend((size + 8).to_be_bytes());
        }
    }
    parts.iter().for_each(|part| out.extend_from_slice(part));
}

/// Wraps the image into a container if that is necessary.
pub(crate) fn wrap(
    codestream: Vec<u8>,
    header: &ImageHeader,
    exif: Option<&[u8]>,
    xml: Option<&[u8]>,
) -> Vec<u8> {
    let level_10 = header.needs_level_10();
    if !level_10 && exif.is_none() && xml.is_none() {
        return codestream;
    }
    let mut out = SIGNATURE.to_vec();
    write_box(b"ftyp", &[b"jxl \0\0\0\0jxl "], &mut out);
    if level_10 {
        write_box(b"jxll", &[&[10]], &mut out);
    }
    if let Some(exif) = exif {
        write_box(b"Exif", &[&[0; 4], exif], &mut out);
    }
    if let Some(xml) = xml {
        write_box(b"xml ", &[xml], &mut out);
    }
    write_box(b"jxlc", &[&codestream], &mut out);
    out
}
