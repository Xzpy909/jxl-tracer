//! The optional box container around a codestream.

use crate::error::{invalid, Error, Result};
use crate::memory::{Buffer, Memory};
use std::ops::Deref;

pub(crate) const SIGNATURE: [u8; 12] =
    [0, 0, 0, 12, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A];

/// The compressed image, which may have been in several pieces.
pub(crate) enum Codestream<'a> {
    Whole(&'a [u8]),
    Joined(Buffer<u8>),
}

impl Deref for Codestream<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Codestream::Whole(data) => data,
            Codestream::Joined(data) => data,
        }
    }
}

/// The parts of a file that matter to the decoder.
pub(crate) struct Container<'a> {
    pub(crate) codestream: Codestream<'a>,
    pub(crate) exif: Option<&'a [u8]>,
    pub(crate) xml: Option<&'a [u8]>,
}

/// Whether `data` starts like a JPEG XL file.
pub(crate) fn has_signature(data: &[u8]) -> bool {
    data.starts_with(&[0xFF, 0x0A]) || data.starts_with(&SIGNATURE)
}

pub(crate) fn parse<'a>(data: &'a [u8], memory: &Memory) -> Result<Container<'a>> {
    if data.starts_with(&[0xFF, 0x0A]) {
        return Ok(Container { codestream: Codestream::Whole(data), exif: None, xml: None });
    }
    if !data.starts_with(&SIGNATURE) {
        let partial = !data.is_empty() && (SIGNATURE.starts_with(data) || data == [0xFF]);
        return Err(if partial { Error::Truncated } else { Error::NotJxl });
    }
    let mut whole: Option<&[u8]> = None;
    let mut parts = memory.empty::<u8>();
    let mut next_part = 0u32;
    let mut finished = false;
    let mut exif = None;
    let mut xml = None;
    let mut rest = &data[SIGNATURE.len()..];
    while !rest.is_empty() {
        let Some((kind, content, after)) = next_box(rest) else {
            // A damaged tail does not matter once the image itself is there.
            if whole.is_some() || finished {
                break;
            }
            return Err(Error::Truncated);
        };
        rest = after;
        match &kind {
            b"jxlc" if whole.is_none() && next_part == 0 => whole = Some(content),
            b"jxlp" if whole.is_none() && !finished => {
                let (index, part) = content.split_first_chunk::<4>().ok_or(Error::Truncated)?;
                let index = u32::from_be_bytes(*index);
                if index & 0x7FFF_FFFF != next_part {
                    return invalid("codestream boxes are out of order");
                }
                next_part += 1;
                finished = index >> 31 != 0;
                parts.extend_from_slice(part)?;
            }
            b"jxlc" | b"jxlp" => return invalid("more than one codestream"),
            // The Exif payload follows a four byte offset.
            b"Exif" if exif.is_none() => {
                exif = content.split_first_chunk::<4>().and_then(|(offset, payload)| {
                    payload.get(u32::from_be_bytes(*offset) as usize..)
                });
            }
            b"xml " if xml.is_none() => xml = Some(content),
            _ => {}
        }
    }
    let codestream = match whole {
        Some(content) => Codestream::Whole(content),
        None if next_part > 0 => Codestream::Joined(parts),
        None => return Err(Error::Truncated),
    };
    Ok(Container { codestream, exif, xml })
}

/// Splits off the first box as type, content and remaining data. A box that is cut short
/// keeps what is there.
fn next_box(data: &[u8]) -> Option<([u8; 4], &[u8], &[u8])> {
    let (head, rest) = data.split_first_chunk::<8>()?;
    let size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
    let kind = [head[4], head[5], head[6], head[7]];
    let (len, rest) = match size {
        0 => (rest.len(), rest),
        1 => {
            let (large, rest) = rest.split_first_chunk::<8>()?;
            (usize::try_from(u64::from_be_bytes(*large).checked_sub(16)?).ok()?, rest)
        }
        _ => ((size as usize).checked_sub(8)?, rest),
    };
    let len = len.min(rest.len());
    Some((kind, &rest[..len], &rest[len..]))
}
