<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/jxl-tracer-logo-dark.svg">
    <img src="assets/jxl-tracer-logo-light.svg" alt="jxl-tracer" width="480">
  </picture>
</p>

# jxl-tracer
A JPEG XL decoder and encoder in safe Rust, without dependencies.

## Decoding

```rust
let data = std::fs::read("whiplash.jxl")?;
let image = jxl_tracer::decode(&data)?;
let frame = &image.frames[0];
let rgba: Vec<u8> = frame.to_rgba8();
```

`Decoder` reads the properties of an image without decoding it, and decodes animations one frame at a time. Frames have floating point samples; `to_rgba8`, `to_rgba16` and `to_rgba_f32` convert them to common layouts. `cargo run --release --example jxl2pam -- in.jxl out.pam` converts a file.

### Untrusted files

A tiny file can describe a huge image. `Options` therefore has two limits: `max_samples` for the size of the image and `max_memory` for the number of bytes in use at the same time during decoding. Files that need more give `Error::TooLarge`. Without a value for `max_memory`, it follows from `max_samples`: 16 bytes for each sample, plus 64 MiB.

```rust
let mut options = jxl_tracer::Options::default();
options.max_memory = 512 << 20;
let mut decoder = jxl_tracer::Decoder::with_options(&data, options)?;
```

The limit covers everything that depends on the file, such as frames that later ones refer to. It leaves out the file itself, frames that the decoder has already returned, and a few megabytes for threads and constant tables. The tests check it by counting what is really allocated.

### What is supported

- Files with and without the container format
- Lossless and lossy images: Modular and VarDCT mode with all transforms, predictors and block sizes
- JPEG files that were recompressed as JPEG XL, including subsampled chroma
- Integer samples of up to 31 bits, floating point samples of up to 32 bits
- Grey, RGB and CMYK images, alpha and other extra channels, spot colours
- Animations, layers with all blend modes, cropped frames, previews, orientation
- Progressive files, patches, splines, noise, upsampling, edge preserving filter
- Wide gamut and HDR colour spaces (PQ, HLG), ICC profiles, Exif and XMP metadata
- Several threads

### What is not supported

- Restoring the original JPEG file, bit by bit, from a recompressed one. The picture itself decodes normally.
- Metadata in Brotli-compressed boxes. It is ignored.
- Showing files that are only partly there. An incomplete file gives an error.
- Conversion between colour spaces. Samples stay in the colour space of the file, which comes with them as a description or as an ICC profile. The exception is lossy files with an ICC profile: they are decoded to sRGB instead of the space of the profile.
- Accurate conversion of CMYK to RGB. `to_rgba8` and its siblings use a simple formula; the original channels are available.
- Tone mapping of HDR images

### How it was checked

The 42 images of the [JPEG XL conformance suite](https://github.com/libjxl/conformance) were compared with their reference images. 41 are within the official limits; for five of these, lossy files with an ICC profile, the sRGB output was first converted to the profile with Little CMS. After the same conversion the last one, `progressive`, exceeds its limit; its sRGB output matches that of `djxl`.

155 other files, covering encoder settings, sizes and colour spaces, were compared with the output of `djxl` 0.13. All match except for two PQ files, which differ slightly in nearly black pixels.

Tens of thousands of damaged files were decoded with overflow checks turned on. The tests in this repository are a small selection with images made for the purpose.

Previews could not be compared with another decoder, because no file with one was at hand.

## Encoding

```rust
use jxl_tracer::{encode, EncodeOptions, Layout};

let file = encode(width, height, Layout::Rgb, &pixels, &EncodeOptions::lossy(1.0))?;
std::fs::write("whiplash.jxl", file)?;
```

`EncodeOptions::lossless()` keeps every sample. The number for `lossy` is the distance from the original: 1.0 is hard to tell from it, higher numbers give smaller files. `Encoder` makes animations. `cargo run --release --example pam2jxl -- -d 1 in.ppm out.jxl` converts a file; it is lossless without `-d`.

### What is supported

- Lossless and lossy images, with three levels of effort
- Grey and RGB with or without alpha; integer samples of 1 to 16 bits and 32-bit floating point samples
- Animations, where only the changed part of a frame is stored
- All colour spaces that the decoder knows, including PQ and HLG
- ICC profiles, Exif and XMP metadata, orientation
- Several threads

### What is not supported

- Lossless recompression of JPEG files. Their pixels can be encoded like any others.
- Lossy encoding with an ICC profile that has lookup tables instead of just a matrix and curves. This gives an error. Lossless encoding works with every profile.
- Progressive files, previews, layers, CMYK, and extra channels other than alpha
- Lossy compression of the alpha channel. It is always lossless.
- Splines and synthetic noise, which libjxl can use for lossy images

### Size and speed

Compared with `cjxl` 0.13 on 41 photos, drawings and screenshots, of which 38 were used for lossy encoding:

| | Compared with | Size |
| --- | --- | --- |
| Lossless, `Balanced` | default effort 7 | 7 % smaller |
| Lossless, `Fast` | effort 3 | 3 % larger |
| Lossy, `Balanced`, 26 photos | default effort 7 | 1 % smaller at distance 1 and at distance 4 |
| Lossy, `Balanced`, 12 screenshots and drawings | default effort 7 | 32 % smaller at distance 1, 8 % at distance 4 |

Lossy sizes are for equal quality as measured by SSIMULACRA 2; Butteraugli gives nearly the same numbers. The large difference for screenshots comes from repeated letters, which are stored once. `cjxl` can do that too, but left it out for several of these images at distance 1.

`cjxl` is faster: a photo with 2 megapixels takes 1.0 s with `Balanced` and 0.5 s with `Fast` for lossy encoding on 4 threads, while effort 7 of `cjxl` takes 0.4 s. Lossless encoding with `Balanced` takes about 3.5 times as long as effort 7.

### How it was checked

2,083 random images with odd sizes, all sample types and extreme values such as infinity were encoded with overflow checks turned on, and decoded with this library and `djxl` 0.13. Lossless images came back exactly. The two decoders agree on the lossy ones, except for a few HLG images with random, very saturated colours. The 41 images above are exact in both decoders after lossless encoding.

## Licence

The final text of the JPEG XL standard is not freely available, so [libjxl](https://github.com/libjxl/libjxl), the reference implementation, served as the description of the format. Constant tables and algorithms come from there. libjxl is under the BSD 3-clause licence in [LICENSE-libjxl](LICENSE-libjxl), which has to accompany copies of this library.

Everything else is available under either the [MIT licence](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), at your option.

[NOTICE](NOTICE) names the project, its copyright holder and the sources it uses. Please pass it on with copies of this library.
