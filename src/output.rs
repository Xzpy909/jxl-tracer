//! Decoded frames and their conversion to common sample formats.

use crate::error::Result;
use crate::headers::{ExtraChannelInfo, ExtraChannelKind, FrameHeader};
use crate::memory::{Buffer, Memory};
use crate::render::Plane;
use crate::{ColorSpace, Info};
use std::sync::Arc;

/// A decoded frame.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Frame {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// One plane for grey images, else red, green and blue. Rows follow each other without gaps.
    ///
    /// Values are nominally from 0 to 1, but may lie outside of that range.
    pub color: Vec<Vec<f32>>,
    /// One plane for each of [`Info::extra_channels`], with values nominally from 0 to 1.
    pub extra: Vec<Vec<f32>>,
    /// How long to show the frame, in ticks of the [`Animation`](crate::Animation).
    pub duration: u32,
    /// Time code of the frame, 0 if there are none.
    pub timecode: u32,
    /// Name of the frame, often empty.
    pub name: String,
    alpha: Option<(usize, bool)>,
    black: Option<usize>,
}

impl Frame {
    pub(crate) fn new(
        header: &FrameHeader,
        planes: Arc<Vec<Plane>>,
        info: &Info,
        render_spot_colors: bool,
        memory: &Memory,
    ) -> Result<Self> {
        let mut planes = match Arc::try_unwrap(planes) {
            Ok(planes) => planes,
            Err(shared) => shared.iter().map(|plane| plane.copy(memory)).collect::<Result<_>>()?,
        };
        if render_spot_colors {
            for (i, channel) in info.extra_channels.iter().enumerate() {
                if let ExtraChannelKind::SpotColor { rgb, solidity } = channel.kind {
                    let (colors, spot) = planes.split_at_mut(3 + i);
                    for (plane, ink) in colors.iter_mut().zip(rgb) {
                        for (out, spot) in plane.data.iter_mut().zip(&spot[0].data) {
                            let amount = solidity * spot;
                            *out = amount * ink + (1.0 - amount) * *out;
                        }
                    }
                }
            }
        }
        let find =
            |test: &dyn Fn(&ExtraChannelInfo) -> bool| info.extra_channels.iter().position(test);
        let alpha = find(&ExtraChannelInfo::is_alpha);
        if info.color.space == ColorSpace::Gray {
            planes.drain(1..3);
        }
        let mut size = (0, 0);
        let mut rotated = Vec::with_capacity(planes.len());
        for plane in planes {
            let (w, h, data) = orient(plane, info.orientation, memory)?;
            size = (w, h);
            rotated.push(data);
        }
        // From here on, the memory belongs to the caller.
        let mut color: Vec<_> = rotated.into_iter().map(Buffer::into_vec).collect();
        let extra = color.split_off(color.len() - info.extra_channels.len());
        Ok(Frame {
            width: size.0,
            height: size.1,
            color,
            extra,
            duration: header.duration,
            timecode: header.timecode,
            name: header.name.clone(),
            alpha: alpha.map(|i| (i, info.extra_channels[i].is_premultiplied())),
            black: find(&|channel| channel.kind == ExtraChannelKind::Black),
        })
    }

    /// Number of bytes that the samples take up.
    pub(crate) fn bytes(&self) -> usize {
        let samples: usize = self.color.iter().chain(&self.extra).map(Vec::capacity).sum();
        samples * size_of::<f32>()
    }

    /// Returns red, green, blue and alpha of each pixel with 8 bits per sample.
    ///
    /// Alpha is not premultiplied. Grey images are expanded, images with a black ink are
    /// converted to RGB in a simple way. The colour space stays the same.
    pub fn to_rgba8(&self) -> Vec<u8> {
        self.to_rgba(|v| (v * 255.0 + 0.5) as u8)
    }

    /// Like [`to_rgba8`](Self::to_rgba8), but with 16 bits per sample.
    pub fn to_rgba16(&self) -> Vec<u16> {
        self.to_rgba(|v| (v * 65535.0 + 0.5) as u16)
    }

    /// Like [`to_rgba8`](Self::to_rgba8), but with floating point samples that are not limited to
    /// the range from 0 to 1.
    pub fn to_rgba_f32(&self) -> Vec<f32> {
        self.to_rgba(|v| v)
    }

    // The conversion to integers saturates.
    fn to_rgba<T: Copy>(&self, convert: impl Fn(f32) -> T) -> Vec<T> {
        let [red, green, blue] = [0, 1, 2].map(|c| &self.color[c.min(self.color.len() - 1)]);
        let black = self.black.map(|i| &self.extra[i]);
        let alpha = self.alpha.map(|(i, premultiplied)| (&self.extra[i], premultiplied));
        let mut out = Vec::with_capacity(4 * red.len());
        for (i, ((&r, &g), &b)) in red.iter().zip(green).zip(blue).enumerate() {
            let mut factor = black.map_or(1.0, |black| black[i]);
            let mut opacity = 1.0;
            if let Some((alpha, premultiplied)) = alpha {
                opacity = alpha[i];
                if premultiplied {
                    factor /= opacity.max(1.0 / (1 << 26) as f32);
                }
            }
            out.extend([r * factor, g * factor, b * factor, opacity].map(&convert));
        }
        out
    }
}

/// Applies an Exif orientation. Returns the new width, height and samples.
fn orient(plane: Plane, orientation: u32, memory: &Memory) -> Result<(usize, usize, Buffer<f32>)> {
    let Plane { w, h, data } = plane;
    if orientation <= 1 || data.is_empty() {
        return Ok((w, h, data));
    }
    let mut out = memory.zeros(data.len())?;
    if orientation <= 4 {
        for (y, out) in out.chunks_exact_mut(w).enumerate() {
            let y = if orientation == 2 { y } else { h - 1 - y };
            out.copy_from_slice(&data[y * w..][..w]);
            if orientation != 4 {
                out.reverse();
            }
        }
        return Ok((w, h, out));
    }
    for (x, out) in out.chunks_exact_mut(h).enumerate() {
        let x = if matches!(orientation, 5 | 6) { x } else { w - 1 - x };
        for (y, out) in out.iter_mut().enumerate() {
            let y = if matches!(orientation, 5 | 8) { y } else { h - 1 - y };
            *out = data[y * w + x];
        }
    }
    Ok((h, w, out))
}
