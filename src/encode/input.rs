//! The pixels that callers pass in.

use super::headers::Region;
use crate::headers::BitDepth;
use crate::modular::Channel;

/// Which samples make up a pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum Layout {
    Gray,
    GrayAlpha,
    Rgb,
    Rgba,
}

impl Layout {
    /// Number of samples per pixel.
    pub fn channels(self) -> usize {
        match self {
            Layout::Gray => 1,
            Layout::GrayAlpha => 2,
            Layout::Rgb => 3,
            Layout::Rgba => 4,
        }
    }

    pub(super) fn has_color(self) -> bool {
        matches!(self, Layout::Rgb | Layout::Rgba)
    }

    pub(super) fn has_alpha(self) -> bool {
        matches!(self, Layout::GrayAlpha | Layout::Rgba)
    }
}

/// The samples of an image.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Samples<'a> {
    /// Integers from 0 to 255.
    U8(&'a [u8]),
    /// Integers from 0 to the limit given by [`EncodeOptions::bit_depth`](crate::EncodeOptions).
    U16(&'a [u16]),
    /// Numbers with a nominal range from 0 to 1.
    F32(&'a [f32]),
}

macro_rules! from {
    ($type:ty, $variant:ident) => {
        impl<'a> From<&'a [$type]> for Samples<'a> {
            fn from(samples: &'a [$type]) -> Self {
                Samples::$variant(samples)
            }
        }

        impl<'a> From<&'a Vec<$type>> for Samples<'a> {
            fn from(samples: &'a Vec<$type>) -> Self {
                Samples::$variant(samples)
            }
        }

        impl<'a, const N: usize> From<&'a [$type; N]> for Samples<'a> {
            fn from(samples: &'a [$type; N]) -> Self {
                Samples::$variant(samples)
            }
        }
    };
}

from!(u8, U8);
from!(u16, U16);
from!(f32, F32);

impl Samples<'_> {
    pub(super) fn len(self) -> usize {
        match self {
            Samples::U8(data) => data.len(),
            Samples::U16(data) => data.len(),
            Samples::F32(data) => data.len(),
        }
    }

    pub(super) fn bit_depth(self, bits: u32) -> BitDepth {
        match self {
            Samples::U8(_) => BitDepth::EIGHT,
            Samples::U16(_) => BitDepth { bits, exponent_bits: 0 },
            Samples::F32(_) => BitDepth { bits: 32, exponent_bits: 8 },
        }
    }
}

/// A part of an image that gets encoded.
pub(super) struct Pixels<'a> {
    pub(super) samples: Samples<'a>,
    /// Width of the whole image
    pub(super) width: usize,
    pub(super) channels: usize,
    pub(super) region: Region,
}

impl Channel {
    /// Copies a part.
    pub(super) fn crop(&self, part: Region) -> Channel {
        let rows = (part.y..part.y + part.h).flat_map(|y| &self.row(y)[part.x..][..part.w]);
        Channel {
            data: rows.copied().collect::<Vec<_>>().into(),
            ..Channel::new(part.w, part.h, 0, 0)
        }
    }
}

impl Pixels<'_> {
    /// Extracts one channel of a part of the region as integers.
    pub(super) fn channel(&self, c: usize, part: Region) -> Channel {
        let mut out = Vec::with_capacity(part.w * part.h);
        for y in 0..part.h {
            let first = (self.region.y + part.y + y) * self.width + self.region.x + part.x;
            let range = first * self.channels..(first + part.w) * self.channels;
            let step = self.channels;
            match self.samples {
                Samples::U8(data) => {
                    out.extend(data[range][c..].iter().step_by(step).map(|&v| i32::from(v)));
                }
                Samples::U16(data) => {
                    out.extend(data[range][c..].iter().step_by(step).map(|&v| i32::from(v)));
                }
                Samples::F32(data) => {
                    out.extend(data[range][c..].iter().step_by(step).map(|&v| v.to_bits() as i32));
                }
            }
        }
        Channel { data: out.into(), ..Channel::new(part.w, part.h, 0, 0) }
    }
}

/// A copy of the previous frame.
pub(super) enum Previous {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<f32>),
}

impl Previous {
    pub(super) fn new(samples: Samples) -> Self {
        match samples {
            Samples::U8(data) => Previous::U8(data.to_vec()),
            Samples::U16(data) => Previous::U16(data.to_vec()),
            Samples::F32(data) => Previous::F32(data.to_vec()),
        }
    }

    /// Finds the smallest rectangle with all differences; at least one pixel.
    pub(super) fn changed_region(&self, new: Samples, width: usize, channels: usize) -> Region {
        match (self, new) {
            (Previous::U8(old), Samples::U8(new)) => changed(old, new, width, channels),
            (Previous::U16(old), Samples::U16(new)) => changed(old, new, width, channels),
            (Previous::F32(old), Samples::F32(new)) => {
                let bits = |data: &[f32]| data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                changed(&bits(old), &bits(new), width, channels)
            }
            _ => Region { x: 0, y: 0, w: width, h: new.len() / (width * channels) },
        }
    }
}

fn changed<T: PartialEq>(old: &[T], new: &[T], width: usize, channels: usize) -> Region {
    let (mut left, mut right) = (width, 0);
    let (mut top, mut bottom) = (None, 0);
    let stride = width * channels;
    for (y, (old, new)) in old.chunks_exact(stride).zip(new.chunks_exact(stride)).enumerate() {
        let differs = |(a, b): (&T, &T)| a != b;
        if let Some(first) = old.iter().zip(new).position(differs) {
            let last = old.iter().zip(new).rposition(differs).unwrap_or(first);
            left = left.min(first / channels);
            right = right.max(last / channels + 1);
            top.get_or_insert(y);
            bottom = y + 1;
        }
    }
    match top {
        Some(y) => Region { x: left, y, w: right - left, h: bottom - y },
        None => Region { x: 0, y: 0, w: 1, h: 1 },
    }
}
