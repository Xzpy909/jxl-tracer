//! Decodes small files whose content is known. They show gradients made for these tests.

use jxl_tracer::{decode, is_jxl, ColorSpace, Decoder, Error, Frame, Options};

macro_rules! file {
    ($name:literal) => {
        include_bytes!(concat!("data/", $name, ".jxl"))
    };
}

/// The colour of a pixel in the original images.
fn original(x: usize, y: usize, w: usize, h: usize) -> [u8; 4] {
    let scale = |v: usize, max: usize| (v * 255 / max) as u8;
    [scale(x, w - 1), scale(y, h - 1), scale(x + y, w + h - 2), 255]
}

/// Compares a frame with an expected image; returns the average and the largest difference.
fn differences(frame: &Frame, expected: impl Fn(usize, usize) -> [u8; 4]) -> (f32, u8) {
    let pixels = frame.to_rgba8();
    assert_eq!(pixels.len(), frame.width * frame.height * 4);
    let (mut sum, mut largest) = (0, 0);
    for (i, pixel) in pixels.chunks_exact(4).enumerate() {
        let expected = expected(i % frame.width, i / frame.width);
        for (a, b) in pixel.iter().zip(expected) {
            sum += u32::from(a.abs_diff(b));
            largest = largest.max(a.abs_diff(b));
        }
    }
    (sum as f32 / pixels.len() as f32, largest)
}

fn single_frame(data: &[u8], w: usize, h: usize) -> Frame {
    assert!(is_jxl(data));
    let mut image = decode(data).unwrap();
    assert_eq!((image.info.width, image.info.height), (w, h));
    assert_eq!(image.frames.len(), 1);
    let frame = image.frames.remove(0);
    assert_eq!((frame.width, frame.height), (w, h));
    frame
}

#[test]
fn lossless() {
    for data in [&file!("lossless")[..], file!("squeeze")] {
        let frame = single_frame(data, 70, 50);
        assert_eq!(differences(&frame, |x, y| original(x, y, 70, 50)).1, 0);
    }
}

#[test]
fn alpha() {
    let frame = single_frame(file!("alpha"), 70, 50);
    assert_eq!(frame.extra.len(), 1);
    let expected = |x, y| {
        let [r, g, b, _] = original(x, y, 70, 50);
        [r, g, b, 255 - r]
    };
    assert_eq!(differences(&frame, expected).1, 0);
}

#[test]
fn gray_with_16_bits() {
    let image = decode(file!("gray16")).unwrap();
    assert_eq!(image.info.color.space, ColorSpace::Gray);
    assert_eq!(image.info.bit_depth.bits, 16);
    let frame = &image.frames[0];
    assert_eq!(frame.color.len(), 1);
    for (i, pixel) in frame.to_rgba16().chunks_exact(4).enumerate() {
        let gray = u16::from(original(i % 70, i / 70, 70, 50)[2]) * 257;
        assert_eq!(pixel, [gray, gray, gray, 65535]);
    }
}

#[test]
fn lossy() {
    let limits = [
        (&file!("lossy")[..], 70, 50, 1.0),
        (file!("lossy_modular"), 70, 50, 1.0),
        (file!("jpeg"), 70, 50, 1.0),
        (file!("large"), 300, 270, 1.0),
        (file!("progressive_dc"), 300, 270, 1.0),
        (file!("upsampled"), 300, 270, 4.0),
    ];
    for (i, (data, w, h, limit)) in limits.into_iter().enumerate() {
        let frame = single_frame(data, w, h);
        let (average, _) = differences(&frame, |x, y| original(x, y, w, h));
        assert!(average <= limit, "file {i} differs by {average}");
    }
}

#[test]
fn lossy_gray() {
    let frame = single_frame(file!("gray_lossy"), 70, 50);
    let expected = |x, y| {
        let gray = original(x, y, 70, 50)[2];
        [gray, gray, gray, 255]
    };
    assert!(differences(&frame, expected).0 <= 1.0);
}

#[test]
fn orientation() {
    let frame = single_frame(file!("rotated"), 50, 70);
    assert!(differences(&frame, |x, y| original(y, 49 - x, 70, 50)).0 <= 1.0);
}

#[test]
fn animation() {
    let image = decode(file!("animation")).unwrap();
    let animation = image.info.animation.unwrap();
    assert_eq!(animation.loops, 0);
    assert_eq!(image.frames.len(), 3);
    for (i, frame) in image.frames.iter().enumerate() {
        let gray = (i as u8 + 1) * 40;
        assert_eq!(differences(frame, |_, _| [gray, gray, gray, 255]).1, 0);
        assert_eq!(frame.duration, (i as u32 + 1) * 10);
    }
}

#[test]
fn number_of_threads_does_not_matter() {
    for data in [&file!("large")[..], file!("upsampled"), file!("progressive_dc")] {
        let results = [1, 3].map(|threads| {
            let mut options = Options::default();
            options.threads = threads;
            let mut decoder = Decoder::with_options(data, options).unwrap();
            decoder.next_frame().unwrap().unwrap().color
        });
        assert!(results[0] == results[1]);
    }
}

#[test]
fn size_limit() {
    let mut options = Options::default();
    options.max_samples = 70 * 50 * 3 - 1;
    let mut decoder = Decoder::with_options(file!("lossless"), options).unwrap();
    assert_eq!(decoder.next_frame().unwrap_err(), Error::TooLarge);
}

#[test]
fn not_jxl() {
    assert_eq!(decode(b"").unwrap_err(), Error::NotJxl);
    assert_eq!(decode(b"\x89PNG\r\n\x1a\n").unwrap_err(), Error::NotJxl);
}

/// Damaged files must give an error or a wrong image, but never a panic.
#[test]
fn damaged_files() {
    let files = [
        &file!("lossless")[..],
        file!("squeeze"),
        file!("alpha"),
        file!("gray16"),
        file!("lossy"),
        file!("lossy_modular"),
        file!("jpeg"),
        file!("gray_lossy"),
        file!("rotated"),
        file!("animation"),
    ];
    let try_decode = |data: &[u8]| {
        let mut options = Options::default();
        options.max_samples = 1 << 20;
        options.threads = 1;
        if let Ok(mut decoder) = Decoder::with_options(data, options) {
            while let Ok(Some(_)) = decoder.next_frame() {}
        }
    };
    let mut seed = 1u32;
    let mut random = |limit: usize| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as usize % limit
    };
    for file in files {
        for length in (0..file.len()).step_by(file.len() / 40 + 1) {
            assert!(decode(&file[..length]).is_err());
        }
        for _ in 0..150 {
            let mut data = file.to_vec();
            for _ in 0..=random(3) {
                data[random(file.len())] ^= 1 << random(8);
            }
            try_decode(&data);
        }
    }
}
