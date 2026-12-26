//! Embedded ICC profiles.

use crate::bits::BitReader;
use crate::entropy::Code;
use crate::error::{invalid, Error, Result};
use crate::memory::{Buffer, Memory};

pub(crate) const CONTEXTS: usize = 41;
pub(crate) const HEADER_SIZE: usize = 128;
pub(crate) const MAX_SIZE: u64 = 1 << 28;

/// Reads the profile that follows the image header.
pub(crate) fn read(br: &mut BitReader, memory: &Memory) -> Result<Buffer<u8>> {
    let size = br.u64();
    if size > MAX_SIZE {
        return invalid("ICC profile is too large");
    }
    let code = Code::parse(br, CONTEXTS, memory)?;
    let mut reader = code.reader(br, 0);
    let mut data = memory.empty::<u8>();
    let start = br.bit_pos();
    let (mut b1, mut b2) = (0u8, 0u8);
    for i in 0..size {
        if i % 512 == 0 {
            br.check()?;
            // Guards against tiny files that claim a huge profile.
            if i > 0 && i % 65536 == 0 && i > (br.bit_pos() - start) as u64 * 32 {
                return invalid("ICC profile");
            }
        }
        let byte = reader.read(br, context(i as usize, b1, b2)) as u8;
        data.push(byte)?;
        (b2, b1) = (b1, byte);
    }
    br.check()?;
    reader.finish()?;
    unpredict(&data, memory)
}

/// Returns the context of byte `i`, which follows `b1`, which in turn follows `b2`.
pub(crate) fn context(i: usize, b1: u8, b2: u8) -> usize {
    if i <= HEADER_SIZE {
        0
    } else {
        1 + kind1(b1) + kind2(b2) * 8
    }
}

fn kind1(b: u8) -> usize {
    match b {
        b'a'..=b'z' | b'A'..=b'Z' => 0,
        b'0'..=b'9' | b'.' | b',' => 1,
        0 => 2,
        1 => 3,
        2..=15 => 4,
        255 => 6,
        241..=254 => 5,
        _ => 7,
    }
}

fn kind2(b: u8) -> usize {
    match b {
        b'a'..=b'z' | b'A'..=b'Z' => 0,
        b'0'..=b'9' | b'.' | b',' => 1,
        0..=15 => 2,
        241..=255 => 3,
        _ => 4,
    }
}

/// A part of the encoded profile that is consumed from the front.
struct Stream<'a>(&'a [u8]);

impl<'a> Stream<'a> {
    fn take(&mut self, n: u64) -> Result<&'a [u8]> {
        let n = usize::try_from(n).ok().filter(|&n| n <= self.0.len());
        let (head, tail) = self.0.split_at(n.ok_or(Error::Invalid("ICC profile"))?);
        self.0 = tail;
        Ok(head)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn varint(&mut self) -> Result<u64> {
        let mut value = 0;
        for i in 0..10 {
            let byte = self.byte()?;
            if i == 9 && byte > 1 {
                break;
            }
            value |= u64::from(byte & 0x7F) << (7 * i);
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        invalid("ICC profile")
    }

    fn varint32(&mut self) -> Result<u32> {
        u32::try_from(self.varint()?).or(invalid("ICC profile"))
    }
}

pub(crate) const TAGS: [&[u8; 4]; 17] = [
    b"cprt", b"wtpt", b"bkpt", b"rXYZ", b"gXYZ", b"bXYZ", b"kXYZ", b"rTRC", b"gTRC", b"bTRC",
    b"kTRC", b"chad", b"desc", b"chrm", b"dmnd", b"dmdd", b"lumi",
];

pub(crate) const TYPES: [&[u8; 4]; 8] =
    [b"XYZ ", b"desc", b"text", b"mluc", b"para", b"curv", b"sf32", b"gbd "];

/// What the header of a profile usually looks like.
pub(crate) fn initial_header(size: usize) -> [u8; HEADER_SIZE] {
    let mut header = [0u8; HEADER_SIZE];
    header[..4].copy_from_slice(&(size as u32).to_be_bytes());
    header[8] = 4;
    header[12..24].copy_from_slice(b"mntrRGB XYZ ");
    header[36..40].copy_from_slice(b"acsp");
    header[70] = 246;
    header[71] = 214;
    header[73] = 1;
    header[78] = 211;
    header[79] = 45;
    header
}

/// Improves the prediction when the first `i` bytes of a profile are known.
pub(crate) fn predict_header(header: &mut [u8; HEADER_SIZE], known: &[u8], i: usize) {
    match i {
        8 => header[80..84].copy_from_slice(&known[4..8]),
        41 if known[40] == b'A' => header[41..44].copy_from_slice(b"PPL"),
        41 if known[40] == b'M' => header[41..44].copy_from_slice(b"SFT"),
        42 if known[40..42] == *b"SG" => header[42..44].copy_from_slice(b"I "),
        42 if known[40..42] == *b"SU" => header[42..44].copy_from_slice(b"NW"),
        _ => {}
    }
}

pub(crate) fn unpredict(encoded: &[u8], memory: &Memory) -> Result<Buffer<u8>> {
    let mut data = Stream(encoded);
    let size = data.varint32()? as usize;
    let command_size = data.varint32()?;
    if size as u64 > MAX_SIZE || size + 65536 < encoded.len() {
        return invalid("ICC profile size");
    }
    let mut commands = Stream(data.take(u64::from(command_size))?);
    let mut out = memory.empty::<u8>();

    let mut header = initial_header(size);
    for i in 0..HEADER_SIZE {
        if out.len() == size {
            break;
        }
        predict_header(&mut header, &out, i);
        out.push(data.byte()?.wrapping_add(header[i]))?;
    }
    if out.len() == size {
        return if commands.0.is_empty() && data.0.is_empty() {
            Ok(out)
        } else {
            invalid("ICC profile has data left over")
        };
    }

    let tag_count = commands.varint()?;
    if tag_count != 0 {
        read_tags(&mut commands, &mut data, &mut out, tag_count - 1, size)?;
    }
    while !commands.0.is_empty() {
        if out.len() > size {
            return invalid("ICC profile size");
        }
        match commands.byte()? {
            1 => {
                let n = commands.varint()?;
                out.extend_from_slice(data.take(n)?)?;
            }
            command @ (2 | 3) => {
                let n = commands.varint()?;
                let width = if command == 2 { 2 } else { 4 };
                shuffle(data.take(n)?, width).try_for_each(|byte| out.push(byte))?;
            }
            4 => predict(&mut commands, &mut data, &mut out)?,
            10 => {
                out.extend_from_slice(b"XYZ \0\0\0\0")?;
                out.extend_from_slice(data.take(12)?)?;
            }
            command @ 16..=23 => {
                out.extend_from_slice(TYPES[command as usize - 16])?;
                out.extend_from_slice(&[0; 4])?;
            }
            _ => return invalid("ICC profile command"),
        }
    }
    if out.len() != size || !data.0.is_empty() {
        return invalid("ICC profile size");
    }
    Ok(out)
}

fn read_tags(
    commands: &mut Stream,
    data: &mut Stream,
    out: &mut Buffer<u8>,
    count: u64,
    size: usize,
) -> Result<()> {
    let overflow = || Error::Invalid("ICC profile tag");
    let count = u32::try_from(count).map_err(|_| overflow())?;
    out.extend_from_slice(&count.to_be_bytes())?;
    let mut start = u64::from(count) * 12 + HEADER_SIZE as u64;
    let mut length = 0u32;
    let push = |out: &mut Buffer<u8>, tag: &[u8], start: u64, length: u32| -> Result<()> {
        out.extend_from_slice(tag)?;
        out.extend_from_slice(&u32::try_from(start).map_err(|_| overflow())?.to_be_bytes())?;
        out.extend_from_slice(&length.to_be_bytes())
    };
    while !commands.0.is_empty() {
        if out.len() > size {
            return invalid("ICC profile size");
        }
        let command = commands.byte()?;
        let code = command & 63;
        let tag: &[u8] = match code {
            0 => break,
            1 => data.take(4)?,
            2 => b"rTRC",
            3 => b"rXYZ",
            _ => *TAGS.get(code as usize - 4).ok_or_else(overflow)?,
        };
        start += u64::from(length);
        if matches!(tag, b"rXYZ" | b"gXYZ" | b"bXYZ" | b"kXYZ" | b"wtpt" | b"bkpt" | b"lumi") {
            length = 20;
        }
        if command & 64 != 0 {
            start = u64::from(commands.varint32()?);
        }
        if command & 128 != 0 {
            length = commands.varint32()?;
        }
        push(out, tag, start, length)?;
        if code == 2 {
            push(out, b"gTRC", start, length)?;
            push(out, b"bTRC", start, length)?;
        } else if code == 3 {
            push(out, b"gXYZ", start + u64::from(length), length)?;
            push(out, b"bXYZ", start + u64::from(length) * 2, length)?;
        }
    }
    Ok(())
}

/// Turns `width` consecutive byte planes back into interleaved bytes.
fn shuffle(data: &[u8], width: usize) -> impl Iterator<Item = u8> + '_ {
    let height = data.len().div_ceil(width);
    (0..height).flat_map(move |row| data[row..].iter().step_by(height.max(1)).copied())
}

fn predict(commands: &mut Stream, data: &mut Stream, out: &mut Buffer<u8>) -> Result<()> {
    let flags = commands.byte()?;
    let width = (flags & 3) as usize + 1;
    let order = (flags >> 2) & 3;
    if width == 3 || order == 3 {
        return invalid("ICC profile predictor");
    }
    let stride = if flags & 16 != 0 { commands.varint()? } else { width as u64 };
    if stride < width as u64 || out.is_empty() || (((out.len() - 1) >> 2) as u64) < stride {
        return invalid("ICC profile predictor");
    }
    let stride = stride as usize;
    let n = commands.varint()?;
    let start = out.len();
    for (i, byte) in shuffle(data.take(n)?, width).enumerate() {
        let element = start + i / width * width;
        // Elements are big endian numbers of `width` bytes.
        let value = |back: usize| {
            out[element - stride * back..][..width]
                .iter()
                .fold(0u32, |acc, &b| (acc << 8) | u32::from(b))
        };
        let (p1, p2, p3) = (value(1), value(2), value(3));
        let predicted = match order {
            0 => p1,
            1 => p1.wrapping_mul(2).wrapping_sub(p2),
            _ => p1.wrapping_sub(p2).wrapping_mul(3).wrapping_add(p3),
        };
        let shift = 8 * (width - 1 - i % width);
        out.push(byte.wrapping_add((predicted >> shift) as u8))?;
    }
    Ok(())
}
