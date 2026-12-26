//! Combining a picture with what is behind it.

use crate::headers::{BlendMode, BlendingInfo, ExtraChannelInfo};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Keeps the background.
    None,
    Replace,
    Add,
    Mul,
    /// Alpha blending with the new samples above or below the old ones.
    BlendAbove,
    BlendBelow,
    /// Adds the upper samples, multiplied with their alpha.
    AddAbove,
    AddBelow,
}

/// How to combine the samples of a channel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Blend {
    pub(crate) mode: Mode,
    pub(crate) alpha: usize,
    pub(crate) clamp: bool,
}

impl From<&BlendingInfo> for Blend {
    fn from(info: &BlendingInfo) -> Self {
        let mode = match info.mode {
            BlendMode::Replace => Mode::Replace,
            BlendMode::Add => Mode::Add,
            BlendMode::Blend => Mode::BlendAbove,
            BlendMode::AlphaWeightedAdd => Mode::AddAbove,
            BlendMode::Mul => Mode::Mul,
        };
        Blend { mode, alpha: info.alpha_channel, clamp: info.clamp }
    }
}

/// Buffers for [`blend_row`].
#[derive(Default)]
pub(crate) struct Buffers(Vec<Vec<f32>>);

/// Memory needed to blend rows of `w` samples of a number of planes.
pub(crate) fn row_cost(planes: usize, w: usize) -> usize {
    // Results, their buffers, and references to the old and new rows
    planes.saturating_mul(w * size_of::<f32>() + 3 * size_of::<Vec<f32>>())
}

/// Combines a row of `new` samples with the ones in `old`. Both have three colour channels,
/// followed by the extra channels.
pub(crate) fn blend_row(
    old: &mut [&mut [f32]],
    new: &[&[f32]],
    color: Blend,
    extra: &[Blend],
    channels: &[ExtraChannelInfo],
    buffers: &mut Buffers,
) {
    // The results depend on each other's inputs, so they must not be stored before all are known.
    buffers.0.resize(old.len(), Vec::new());
    let results = &mut buffers.0;
    let has_alpha = channels.iter().any(ExtraChannelInfo::is_alpha);
    for c in 0..old.len() {
        let mut blend = if c < 3 { color } else { extra[c - 3] };
        if c < 3 && !has_alpha {
            blend.mode = match blend.mode {
                Mode::BlendAbove | Mode::BlendBelow => Mode::Replace,
                Mode::AddAbove | Mode::AddBelow => Mode::Add,
                mode => mode,
            };
        }
        let alpha = 3 + blend.alpha;
        let (bottom, top): (&[&[f32]; 2], &[&[f32]; 2]) = {
            let old_pair = [&*old[c], old.get(alpha).map_or(&[][..], |row| &**row)];
            let new_pair = [new[c], new.get(alpha).copied().unwrap_or(&[])];
            match blend.mode {
                Mode::BlendBelow | Mode::AddBelow => (&new_pair.clone(), &old_pair.clone()),
                _ => (&old_pair.clone(), &new_pair.clone()),
            }
        };
        let premultiplied =
            channels.get(blend.alpha).is_some_and(ExtraChannelInfo::is_premultiplied);
        combine(&mut results[c], blend, bottom, top, c == alpha, premultiplied);
    }
    // Blending the colours also updates the alpha channel.
    if has_alpha && matches!(color.mode, Mode::BlendAbove | Mode::BlendBelow) {
        let alpha = 3 + color.alpha;
        let (bottom, top) = match color.mode {
            Mode::BlendAbove => (&*old[alpha], new[alpha]),
            _ => (new[alpha], &*old[alpha]),
        };
        let blend = Blend { mode: Mode::BlendAbove, ..color };
        combine(&mut results[alpha], blend, &[bottom; 2], &[top; 2], true, false);
    }
    for (old, result) in old.iter_mut().zip(results) {
        old.copy_from_slice(result);
    }
}

/// Each of `bottom` and `top` has the samples of a channel and the alpha values.
fn combine(
    out: &mut Vec<f32>,
    blend: Blend,
    bottom: &[&[f32]; 2],
    top: &[&[f32]; 2],
    is_alpha: bool,
    premultiplied: bool,
) {
    out.clear();
    let clamp = |v: f32| if blend.clamp { v.clamp(0.0, 1.0) } else { v };
    let pairs = bottom[0].iter().zip(top[0]);
    let alphas = bottom[1].iter().zip(top[1]);
    match blend.mode {
        Mode::None => out.extend_from_slice(bottom[0]),
        Mode::Replace => out.extend_from_slice(top[0]),
        Mode::Add => out.extend(pairs.map(|(b, t)| b + t)),
        Mode::Mul => out.extend(pairs.map(|(b, t)| b * clamp(*t))),
        Mode::BlendAbove | Mode::BlendBelow => {
            if is_alpha {
                out.extend(alphas.map(|(b, t)| 1.0 - (1.0 - clamp(*t)) * (1.0 - b)));
            } else if premultiplied {
                out.extend(pairs.zip(alphas).map(|((b, t), (_, ta))| t + b * (1.0 - clamp(*ta))));
            } else {
                out.extend(pairs.zip(alphas).map(|((b, t), (ba, ta))| {
                    let ta = clamp(*ta);
                    let alpha = 1.0 - (1.0 - ta) * (1.0 - ba);
                    let scale = if alpha > 0.0 { 1.0 / alpha } else { 0.0 };
                    (t * ta + b * ba * (1.0 - ta)) * scale
                }));
            }
        }
        Mode::AddAbove | Mode::AddBelow => {
            if is_alpha {
                out.extend_from_slice(bottom[0]);
            } else {
                out.extend(pairs.zip(alphas).map(|((b, t), (_, ta))| b + t * clamp(*ta)));
            }
        }
    }
}
