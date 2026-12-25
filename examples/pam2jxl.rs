//! Converts a PAM, PPM or PGM file to JPEG XL.

use jxl_tracer::{encode, Effort, EncodeOptions, Layout, Samples};
use std::error::Error;

const USAGE: &str = "usage: pam2jxl [-d distance] [-e fast|balanced|best] [-j threads] \
                     input.pam output.jxl\nWithout a distance, the file is lossless.";

fn main() -> Result<(), Box<dyn Error>> {
    let mut options = EncodeOptions::lossless();
    let mut files = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(USAGE);
        match arg.as_str() {
            "-d" => options.quality = jxl_tracer::Quality::Distance(value()?.parse()?),
            "-j" => options.threads = value()?.parse()?,
            "-e" => {
                options.effort = match value()?.as_str() {
                    "fast" => Effort::Fast,
                    "balanced" => Effort::Balanced,
                    "best" => Effort::Best,
                    _ => return Err(USAGE.into()),
                }
            }
            _ => files.push(arg),
        }
    }
    let [input, output] = &files[..] else { return Err(USAGE.into()) };
    let data = std::fs::read(input)?;
    let (header, samples) = parse_header(&data).ok_or("not a PAM, PPM or PGM file")?;
    let Header { width, height, layout, max } = header;
    let size = width * height * layout.channels();
    let file = if max < 256 {
        if max != 255 {
            return Err("only 8 bit and 16 bit samples are supported".into());
        }
        let samples = samples.get(..size).ok_or("the file is incomplete")?;
        encode(width, height, layout, samples, &options)?
    } else {
        let samples = samples.get(..size * 2).ok_or("the file is incomplete")?;
        let samples: Vec<u16> =
            samples.chunks_exact(2).map(|b| u16::from_be_bytes([b[0], b[1]])).collect();
        options.bit_depth = max.ilog2() + 1;
        encode(width, height, layout, Samples::U16(&samples), &options)?
    };
    std::fs::write(output, file)?;
    Ok(())
}

struct Header {
    width: usize,
    height: usize,
    layout: Layout,
    max: usize,
}

/// Returns the header and the samples.
fn parse_header(data: &[u8]) -> Option<(Header, &[u8])> {
    let mut rest = data;
    let mut word = || loop {
        let start = rest.iter().position(|b| !b.is_ascii_whitespace())?;
        rest = &rest[start..];
        if rest[0] == b'#' {
            rest = &rest[rest.iter().position(|&b| b == b'\n')?..];
            continue;
        }
        let end = rest.iter().position(u8::is_ascii_whitespace)?;
        let word = std::str::from_utf8(&rest[..end]).ok()?;
        // A single space ends the header.
        rest = &rest[end + 1..];
        return Some(word);
    };
    let (mut width, mut height, mut depth, mut max) = (0, 0, 0, 0);
    match word()? {
        kind @ ("P5" | "P6") => {
            depth = if kind == "P5" { 1 } else { 3 };
            for value in [&mut width, &mut height, &mut max] {
                *value = word()?.parse().ok()?;
            }
        }
        "P7" => loop {
            let value = match word()? {
                "ENDHDR" => break,
                "WIDTH" => &mut width,
                "HEIGHT" => &mut height,
                "DEPTH" => &mut depth,
                "MAXVAL" => &mut max,
                _ => {
                    word()?;
                    continue;
                }
            };
            *value = word()?.parse().ok()?;
        },
        _ => return None,
    }
    let layout = match depth {
        1 => Layout::Gray,
        2 => Layout::GrayAlpha,
        3 => Layout::Rgb,
        4 => Layout::Rgba,
        _ => return None,
    };
    Some((Header { width, height, layout, max }, rest))
}
