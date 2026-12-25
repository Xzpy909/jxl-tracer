//! Encodes made-up images and decodes them again.

use jxl_tracer::{
    decode, encode, Animation, Effort, EncodeOptions, Encoder, Error, Image, Layout,
    TransferFunction,
};

const EFFORTS: [Effort; 3] = [Effort::Fast, Effort::Balanced, Effort::Best];
const LAYOUTS: [Layout; 4] = [Layout::Gray, Layout::GrayAlpha, Layout::Rgb, Layout::Rgba];

/// A simple generator of random numbers.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as u32
    }
}

/// Smooth waves with a bit of noise, from 0 to 1.
fn waves(w: usize, h: usize, channels: usize) -> Vec<f32> {
    let mut random = Random(5);
    (0..w * h * channels)
        .map(|i| {
            let (x, y, c) = (i / channels % w, i / channels / w, i % channels);
            let wave = (x as f32 / 19.0 + c as f32 / 3.0).sin() * (y as f32 / 13.0).cos();
            0.5 + 0.45 * wave + 0.05 * (random.next() % 100) as f32 / 100.0
        })
        .collect()
}

fn to_u8(samples: &[f32]) -> Vec<u8> {
    samples.iter().map(|v| (v * 255.0).round() as u8).collect()
}

/// The samples of a frame in the order in which they were passed in.
fn samples(image: &Image, frame: usize) -> Vec<f32> {
    let frame = &image.frames[frame];
    let planes: Vec<_> = frame.color.iter().chain(&frame.extra).collect();
    (0..frame.width * frame.height).flat_map(|i| planes.iter().map(move |p| p[i])).collect()
}

/// The square root of the average squared difference.
fn error(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let sum: f64 = a.iter().zip(b).map(|(a, b)| f64::from(a - b).powi(2)).sum();
    (sum / a.len() as f64).sqrt() as f32
}

#[test]
fn lossless_integers() {
    for (w, h) in [(1, 1), (3, 200), (200, 3), (91, 77)] {
        for layout in LAYOUTS {
            let original = waves(w, h, layout.channels());
            for effort in EFFORTS {
                let mut options = EncodeOptions::lossless();
                options.effort = effort;
                let data = to_u8(&original);
                let image = decode(&encode(w, h, layout, &data, &options).unwrap()).unwrap();
                assert_eq!(to_u8(&samples(&image, 0)), data);

                options.bit_depth = 11;
                let data: Vec<u16> = original.iter().map(|v| (v * 2047.0) as u16).collect();
                let image = decode(&encode(w, h, layout, &data, &options).unwrap()).unwrap();
                let decoded = samples(&image, 0);
                assert!(decoded.iter().map(|v| (v * 2047.0).round() as u16).eq(data));
            }
        }
    }
}

#[test]
fn lossless_floats() {
    let mut data = waves(60, 50, 4);
    let special = [f32::INFINITY, f32::MIN, f32::MAX, -0.0, 1e-40, -3.5, 1e10];
    data.iter_mut().step_by(11).zip(special.iter().cycle()).for_each(|(v, &s)| *v = s);
    for effort in EFFORTS {
        let mut options = EncodeOptions::lossless();
        options.effort = effort;
        let image = decode(&encode(60, 50, Layout::Rgba, &data, &options).unwrap()).unwrap();
        assert!(samples(&image, 0)
            .iter()
            .map(|v| v.to_bits())
            .eq(data.iter().map(|v| v.to_bits())));
    }
}

#[test]
fn several_groups() {
    // More than one group in both modes
    let (w, h) = (1100, 300);
    let original = waves(w, h, 4);
    let data = to_u8(&original);
    let mut options = EncodeOptions::lossless();
    options.effort = Effort::Fast;
    let image = decode(&encode(w, h, Layout::Rgba, &data, &options).unwrap()).unwrap();
    assert_eq!(image.frames[0].to_rgba8(), data);

    let mut options = EncodeOptions::lossy(1.0);
    let image = decode(&encode(w, h, Layout::Rgba, &data, &options).unwrap()).unwrap();
    assert!(error(&samples(&image, 0), &original) < 0.02);
    // The result does not depend on the number of threads.
    let files = [1, 3].map(|threads| {
        options.threads = threads;
        encode(w, h, Layout::Rgba, &data, &options).unwrap()
    });
    assert!(files[0] == files[1]);
}

#[test]
fn lossy() {
    for (w, h) in [(1, 1), (3, 200), (200, 3), (91, 77), (256, 256)] {
        for layout in LAYOUTS {
            let original = waves(w, h, layout.channels());
            for effort in EFFORTS {
                let mut last = 0;
                for (distance, limit) in [(12.0, 0.07), (1.0, 0.03), (0.1, 0.01)] {
                    let mut options = EncodeOptions::lossy(distance);
                    options.effort = effort;
                    let file = encode(w, h, layout, &original, &options).unwrap();
                    let error = error(&samples(&decode(&file).unwrap(), 0), &original);
                    assert!(error < limit, "{w}x{h} {layout:?} {effort:?} {distance}: {error}");
                    assert!(w * h < 1000 || file.len() > last);
                    last = file.len();
                }
            }
        }
    }
}

#[test]
fn extreme_input() {
    let mut random = Random(77);
    let special = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN, 1e-40, 0.0, 1.0];
    let data: Vec<f32> =
        (0..70 * 45 * 4).map(|_| special[random.next() as usize % special.len()]).collect();
    let noise: Vec<u16> = (0..70 * 45 * 4).map(|_| (random.next() % 2) as u16 * 65535).collect();
    for distance in [0.01, 1.0, 25.0] {
        for effort in EFFORTS {
            let mut options = EncodeOptions::lossy(distance);
            options.effort = effort;
            decode(&encode(70, 45, Layout::Rgba, &data, &options).unwrap()).unwrap();
            decode(&encode(70, 45, Layout::Rgba, &noise, &options).unwrap()).unwrap();
        }
    }
}

/// Dark shapes on a bright background. There are `kinds` different ones.
fn letters(w: usize, h: usize, kinds: u32) -> Vec<u8> {
    let mut data = vec![230; w * h * 3];
    let mut random = Random(3);
    for y in (20..h - 20).step_by(16) {
        for x in (20..w - 20).step_by(12) {
            let mut shape = Random(u64::from(random.next() % kinds) + 1);
            (0..9).for_each(|_| {
                shape.next();
            });
            for i in 0..80 {
                // A stem holds the pixels together.
                if i % 8 == 3 || shape.next() % 2 == 0 {
                    let at = ((y + i / 8) * w + x + i % 8) * 3;
                    data[at..at + 3].copy_from_slice(&[20, 30, 90]);
                }
            }
        }
    }
    data
}

#[test]
fn repeated_shapes() {
    let (w, h) = (400, 300);
    let options = EncodeOptions::lossy(1.0);
    let sizes = [8, 1 << 30].map(|kinds| {
        let data = letters(w, h, kinds);
        let file = encode(w, h, Layout::Rgb, &data, &options).unwrap();
        let expected: Vec<f32> = data.iter().map(|&v| f32::from(v) / 255.0).collect();
        assert!(error(&samples(&decode(&file).unwrap(), 0), &expected) < 0.03);
        file.len()
    });
    assert!(sizes[0] * 5 < sizes[1], "{sizes:?}");
}

#[test]
fn animation() {
    for (mut options, limit) in
        [(EncodeOptions::lossless(), 1e-6), (EncodeOptions::lossy(1.0), 0.03)]
    {
        let (w, h) = (120, 90);
        options.animation = Some(Animation::new(25, 1));
        let mut encoder = Encoder::new(w, h, Layout::Rgba, options).unwrap();
        let mut data = to_u8(&waves(w, h, 4));
        let mut frames = Vec::new();
        for frame in 0..4 {
            // The last frame is the same as the one before.
            if frame < 3 {
                for y in 30..50 {
                    let start = (y * w + 20 * frame) * 4;
                    data[start..start + 60].fill(40 * frame as u8 + 60);
                }
            }
            encoder.add_frame(&data, frame as u32 + 1).unwrap();
            frames.push(data.iter().map(|&v| f32::from(v) / 255.0).collect::<Vec<_>>());
        }
        let image = decode(&encoder.finish().unwrap()).unwrap();
        assert_eq!(image.info.animation, Some(Animation::new(25, 1)));
        assert_eq!(image.frames.len(), 4);
        for (i, expected) in frames.iter().enumerate() {
            assert_eq!(image.frames[i].duration, i as u32 + 1);
            assert!(error(&samples(&image, i), expected) < limit);
        }
    }
}

#[test]
fn metadata() {
    let data = to_u8(&waves(30, 20, 3));
    for mut options in [EncodeOptions::lossless(), EncodeOptions::lossy(1.0)] {
        options.orientation = 6;
        options.exif = Some(b"II*\0\x08\0\0\0\0\0\0\0\0\0".to_vec());
        options.xml = Some(b"<x:xmpmeta/>".to_vec());
        options.color.transfer = TransferFunction::Pq;
        options.tone_mapping.intensity_target = 4000.0;
        let image = decode(&encode(30, 20, Layout::Rgb, &data, &options).unwrap()).unwrap();
        assert_eq!((image.info.width, image.info.height), (20, 30));
        assert_eq!(image.info.orientation, 6);
        assert_eq!(image.info.exif, options.exif);
        assert_eq!(image.info.xml, options.xml);
        assert_eq!(image.info.color, options.color);
        assert_eq!(image.info.tone_mapping, options.tone_mapping);
    }
}

/// An ICC profile with the primaries of sRGB and a gamma of 2.
fn profile() -> Vec<u8> {
    let xyz = |values: [f64; 3]| {
        let mut tag = b"XYZ \0\0\0\0".to_vec();
        tag.extend(values.iter().flat_map(|v| ((v * 65536.0).round() as i32).to_be_bytes()));
        tag
    };
    let curve = b"curv\0\0\0\0\0\0\0\x01\x02\0\0\0".to_vec();
    let tags = [
        (b"rXYZ", xyz([0.4360, 0.2225, 0.0139])),
        (b"gXYZ", xyz([0.3851, 0.7169, 0.0971])),
        (b"bXYZ", xyz([0.1431, 0.0606, 0.7142])),
        (b"wtpt", xyz([0.9642, 1.0, 0.8249])),
        (b"rTRC", curve.clone()),
        (b"gTRC", curve.clone()),
        (b"bTRC", curve),
    ];
    let mut out = vec![0; 128];
    out[8] = 4;
    out[12..24].copy_from_slice(b"mntrRGB XYZ ");
    out[36..40].copy_from_slice(b"acsp");
    out.extend((tags.len() as u32).to_be_bytes());
    let mut content: Vec<u8> = Vec::new();
    for (name, tag) in &tags {
        out.extend(*name);
        out.extend((132 + 12 * tags.len() as u32 + content.len() as u32).to_be_bytes());
        out.extend((tag.len() as u32).to_be_bytes());
        content.extend(tag);
    }
    out.extend(content);
    let size = out.len() as u32;
    out[..4].copy_from_slice(&size.to_be_bytes());
    out
}

#[test]
fn icc_profiles() {
    let original = waves(80, 60, 3);
    let mut options = EncodeOptions::lossless();
    options.icc = Some(profile());
    let file = encode(80, 60, Layout::Rgb, to_u8(&original).as_slice(), &options).unwrap();
    let image = decode(&file).unwrap();
    assert_eq!(image.info.icc, options.icc);
    assert_eq!(to_u8(&samples(&image, 0)), to_u8(&original));

    // Lossy files are decoded to sRGB.
    options.quality = EncodeOptions::lossy(0.2).quality;
    let image = decode(&encode(80, 60, Layout::Rgb, &original, &options).unwrap()).unwrap();
    assert_eq!(image.info.original_icc, options.icc);
    let expected: Vec<f32> =
        original.iter().map(|v| 1.055 * (v * v).powf(1.0 / 2.4) - 0.055).collect();
    assert!(error(&samples(&image, 0), &expected) < 0.015);

    // A profile without curves
    options.icc.as_mut().unwrap()[132 + 4 * 12] = b'x';
    let result = encode(80, 60, Layout::Rgb, &original, &options);
    assert!(matches!(result, Err(Error::Unsupported(_))));
}

#[test]
fn invalid_input() {
    let options = EncodeOptions::lossless();
    let invalid = |w, h, samples: &[u8], options: &EncodeOptions| {
        matches!(encode(w, h, Layout::Gray, samples, options), Err(Error::InvalidInput(_)))
    };
    assert!(!invalid(2, 2, &[0; 4], &options));
    assert!(invalid(2, 2, &[0; 5], &options));
    assert!(invalid(0, 2, &[], &options));
    assert!(invalid(usize::MAX, 2, &[0; 4], &options));
    assert!(invalid(2, 2, &[0; 4], &EncodeOptions::lossy(f32::NAN)));
    let mut turned = options.clone();
    turned.orientation = 9;
    assert!(invalid(2, 2, &[0; 4], &turned));
    let mut deep = options.clone();
    deep.bit_depth = 10;
    assert!(encode(1, 1, Layout::Gray, &[1023u16][..], &deep).is_ok());
    assert!(encode(1, 1, Layout::Gray, &[1024u16][..], &deep).is_err());
    let mut encoder = Encoder::new(1, 1, Layout::Gray, options.clone()).unwrap();
    encoder.add_frame(&[1u8][..], 0).unwrap();
    assert!(encoder.add_frame(&[1u8][..], 0).is_err());
    assert!(Encoder::new(1, 1, Layout::Gray, options).unwrap().finish().is_err());
}
