//! Compression of ICC profiles.

use super::bits::BitWriter;
use super::entropy::{self, Token};
use crate::icc::{self, HEADER_SIZE, TAGS, TYPES};

pub(crate) fn write(profile: &[u8], out: &mut BitWriter) {
    let data = predict(profile);
    out.u64(data.len() as u64);
    let byte = |i: usize, back: usize| if i >= back { data[i - back] } else { 0 };
    let tokens = data
        .iter()
        .enumerate()
        .map(|(i, &b)| Token::new(icc::context(i, byte(i, 1), byte(i, 2)), u32::from(b)))
        .collect();
    entropy::write_stream(tokens, icc::CONTEXTS, 0, entropy::Settings::SMALL, out);
}

fn varint(mut value: usize, out: &mut Vec<u8>) {
    while value > 127 {
        out.push(value as u8 | 128);
        value >>= 7;
    }
    out.push(value as u8);
}

fn read_u32(data: &[u8], pos: usize) -> Option<usize> {
    let bytes = data.get(pos..)?.first_chunk::<4>()?;
    Some(u32::from_be_bytes(*bytes) as usize)
}

/// Separates the bytes at even and odd places.
fn unshuffle(data: &[u8]) -> impl Iterator<Item = u8> + '_ {
    data.iter().step_by(2).chain(data.iter().skip(1).step_by(2)).copied()
}

/// Rewrites a profile as commands and data that compress better.
fn predict(profile: &[u8]) -> Vec<u8> {
    let size = profile.len();
    let mut data = Vec::new();
    let mut header = icc::initial_header(size);
    for (i, &byte) in profile.iter().take(HEADER_SIZE).enumerate() {
        icc::predict_header(&mut header, profile, i);
        data.push(byte.wrapping_sub(header[i]));
    }
    let mut commands = Vec::new();
    let mut pos = HEADER_SIZE;
    if size > HEADER_SIZE {
        pos = predict_tags(profile, &mut commands, &mut data);
    }
    // Bytes from here on are not yet part of a command.
    let mut start = pos;
    while pos + 20 <= size {
        let kind = &profile[pos..pos + 4];
        let known = TYPES.iter().position(|t| *t == kind);
        let (Some(index), Some(0)) = (known, read_u32(profile, pos + 4)) else {
            pos += 1;
            continue;
        };
        insert(&profile[start..pos], &mut commands, &mut data);
        pos += 8;
        if kind == b"XYZ " {
            commands.push(10);
            data.extend_from_slice(&profile[pos..pos + 12]);
            pos += 12;
        } else {
            commands.push(16 + index as u8);
            if kind == b"curv" {
                let entries = read_u32(profile, pos).unwrap_or(0);
                let length = entries.saturating_mul(2).saturating_add(4);
                if entries > 6 && length <= size - pos {
                    predict_curve(&profile[..pos + length], pos, &mut commands, &mut data);
                    pos += length;
                }
            } else if kind == b"mluc" {
                // Text with 16 bits per character, up to the next element
                let next = (pos + 4..size.saturating_sub(8)).step_by(4).find(|&i| {
                    TYPES.iter().any(|t| **t == profile[i..i + 4])
                        && profile[i + 4..i + 8] == [0; 4]
                });
                let end = next.unwrap_or(size);
                commands.push(2);
                varint(end - pos, &mut commands);
                data.extend(unshuffle(&profile[pos..end]));
                pos = end;
            }
        }
        start = pos;
    }
    insert(&profile[start.min(size)..], &mut commands, &mut data);

    let mut out = Vec::new();
    varint(size, &mut out);
    varint(commands.len(), &mut out);
    out.append(&mut commands);
    out.append(&mut data);
    out
}

fn insert(bytes: &[u8], commands: &mut Vec<u8>, data: &mut Vec<u8>) {
    if !bytes.is_empty() {
        commands.push(1);
        varint(bytes.len(), commands);
        data.extend_from_slice(bytes);
    }
}

/// Handles the list of tags and returns where it ends.
fn predict_tags(profile: &[u8], commands: &mut Vec<u8>, data: &mut Vec<u8>) -> usize {
    let end = |count: usize| count.checked_mul(12).map(|n| n + HEADER_SIZE + 4);
    let list = read_u32(profile, HEADER_SIZE)
        .and_then(|count| end(count).filter(|&end| end <= profile.len()).map(|_| count));
    let Some(count) = list else {
        // Not a proper profile
        commands.push(0);
        return HEADER_SIZE;
    };
    varint(count + 1, commands);
    let entry = |i: usize| {
        let at = &profile[HEADER_SIZE + 4 + 12 * i..][..12];
        let number = |i: usize| u32::from_be_bytes([at[i], at[i + 1], at[i + 2], at[i + 3]]);
        ([at[0], at[1], at[2], at[3]], number(4), number(8))
    };
    let mut predicted = (HEADER_SIZE + count * 12) as u64;
    let mut length = 0;
    let mut i = 0;
    while i < count {
        let first = i;
        let (tag, start, size) = entry(first);
        // Three entries in a row can have a common command.
        let follows = |tags: [&[u8; 4]; 2], distance: u64| {
            first + 2 < count
                && (1..3).all(|k| {
                    let (tag, s, l) = entry(first + k);
                    let expected = u64::from(start) + distance * k as u64;
                    tag == *tags[k - 1] && u64::from(s) == expected && l == size
                })
        };
        let known = TAGS.iter().position(|t| **t == tag);
        let mut code = known.map_or(1, |i| i as u8 + 4);
        i += 1;
        if tag == *b"rTRC" && follows([b"gTRC", b"bTRC"], 0) {
            code = 2;
        } else if tag == *b"rXYZ" && size == 20 && follows([b"gXYZ", b"bXYZ"], 20) {
            code = 3;
        }
        if code == 2 || code == 3 {
            i += 2;
        }
        predicted += u64::from(length);
        if matches!(&tag, b"rXYZ" | b"gXYZ" | b"bXYZ" | b"kXYZ" | b"wtpt" | b"bkpt" | b"lumi") {
            length = 20;
        }
        let new_start = predicted != u64::from(start);
        let new_length = length != size;
        commands.push(code | u8::from(new_start) << 6 | u8::from(new_length) << 7);
        if code == 1 {
            data.extend_from_slice(&tag);
        }
        if new_start {
            varint(start as usize, commands);
        }
        if new_length {
            varint(size as usize, commands);
        }
        (predicted, length) = (u64::from(start), size);
    }
    commands.push(0);
    HEADER_SIZE + 4 + 12 * count
}

/// Predicts 16 bit numbers from byte `pos` to the end by continuing lines.
fn predict_curve(profile: &[u8], pos: usize, commands: &mut Vec<u8>, data: &mut Vec<u8>) {
    let value = |i: usize| u16::from_be_bytes([profile[i], profile[i + 1]]);
    let residuals: Vec<u8> = (pos..profile.len())
        .step_by(2)
        .flat_map(|i| {
            let predicted = value(i - 2).wrapping_mul(2).wrapping_sub(value(i - 4)).to_be_bytes();
            [0, 1].map(|k| profile[i + k].wrapping_sub(predicted[k]))
        })
        .collect();
    commands.extend([4, 1 << 2 | 1]);
    varint(residuals.len(), commands);
    data.extend(unshuffle(&residuals));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn element(kind: &[u8; 4], content: &[u8]) -> Vec<u8> {
        [&kind[..], &[0; 4], content].concat()
    }

    /// Something that looks like a profile.
    fn profile() -> Vec<u8> {
        let curve: Vec<u8> = (0..256u16).flat_map(|i| (i * i).to_be_bytes()).collect();
        let text: Vec<u8> = "Moonforge".encode_utf16().flat_map(u16::to_be_bytes).collect();
        let elements = [
            (&b"wtpt"[..], element(b"XYZ ", &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])),
            (b"rTRC", element(b"curv", &[&[0, 0, 1, 0], &curve[..]].concat())),
            (b"desc", element(b"mluc", &[&[0; 20], &text[..], &[0; 2]].concat())),
            (b"test", vec![9; 37]),
        ];
        let mut out = vec![7; HEADER_SIZE];
        out.extend((elements.len() as u32 + 2).to_be_bytes());
        let mut start = HEADER_SIZE + 4 + 12 * (elements.len() + 2);
        let mut content = Vec::new();
        for (tag, element) in elements {
            let tags: &[&[u8]] = if tag == b"rTRC" { &[b"rTRC", b"gTRC", b"bTRC"] } else { &[tag] };
            for tag in tags {
                out.extend_from_slice(tag);
                out.extend((start as u32).to_be_bytes());
                out.extend((element.len() as u32).to_be_bytes());
            }
            start += element.len();
            content.extend(element);
        }
        out.extend(content);
        out
    }

    #[test]
    fn profiles_survive() {
        let memory = crate::memory::Memory::unlimited();
        let profile = profile();
        let mut out = BitWriter::default();
        write(&profile, &mut out);
        let data = out.finish();
        assert!(data.len() < 300, "{}", data.len());
        assert!(
            icc::read(&mut crate::bits::BitReader::new(&data), &memory).unwrap()[..] == profile
        );
        // Neither the content nor the size has to make sense.
        for length in 0..profile.len() {
            assert!(
                icc::unpredict(&predict(&profile[..length]), &memory).unwrap()[..]
                    == profile[..length]
            );
        }
        for i in HEADER_SIZE..HEADER_SIZE + 100 {
            let mut damaged = profile.clone();
            damaged[i] ^= 0x91;
            assert!(icc::unpredict(&predict(&damaged), &memory).unwrap()[..] == damaged);
        }
    }
}
