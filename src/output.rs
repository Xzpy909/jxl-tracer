//! Decoded frames and their conversion to common sample formats.

use crate::headers::{ExtraChannelInfo, ExtraChannelKind, FrameHeader};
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
    ) -> Self {
        let mut planes = Arc::try_unwrap(planes).unwrap_or_else(|shared| (*shared).clone());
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
        let mut size = (0, 0);
        let mut planes = planes.into_iter().map(|plane| {
            let (w, h, data) = orient(plane, info.orientation);
            size = (w, h);
            data
        });
        let mut color: Vec<_> = planes.by_ref().take(3).collect();
        let extra = planes.collect();
        if info.color.space == ColorSpace::Gray {
            color.truncate(1);
        }
        Frame {
            width: size.0,
            height: size.1,
            color,
            extra,
            duration: header.duration,
            timecode: header.timecode,
            name: header.name.clone(),
            alpha: alpha.map(|i| (i, info.extra_channels[i].is_premultiplied())),
            black: find(&|channel| channel.kind == ExtraChannelKind::Black),
        }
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
fn orient(plane: Plane, orientation: u32) -> (usize, usize, Vec<f32>) {
    let Plane { w, h, data } = plane;
    if orientation <= 1 || data.is_empty() {
        return (w, h, data);
    }
    let mut out = Vec::with_capacity(data.len());
    let rows = data.chunks_exact(w);
    match orientation {
        2 => rows.for_each(|row| out.extend(row.iter().rev())),
        3 => out.extend(data.iter().rev()),
        4 => rows.rev().for_each(|row| out.extend_from_slice(row)),
        _ => {
            for x in 0..w {
                let x = if matches!(orientation, 5 | 6) { x } else { w - 1 - x };
                if matches!(orientation, 5 | 8) {
                    out.extend((0..h).map(|y| data[y * w + x]));
                } else {
                    out.extend((0..h).rev().map(|y| data[y * w + x]));
                }
            }
            return (h, w, out);
        }
    }
    (w, h, out)
}
