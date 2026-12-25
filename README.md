<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/jxl-tracer-logo-dark.svg">
    <img src="assets/jxl-tracer-logo-light.svg" alt="jxl-tracer" width="480">
  </picture>
</p>

# jxl-tracer
A JPEG XL decoder in safe Rust, without dependencies.

```rust
let data = std::fs::read("whiplash.jxl")?;
let image = jxl_tracer::decode(&data)?;
let frame = &image.frames[0];
let rgba: Vec<u8> = frame.to_rgba8();
```

`Decoder` reads the properties of an image without decoding it, and decodes animations one frame at a time. Frames have floating point samples; `to_rgba8`, `to_rgba16` and `to_rgba_f32` convert them to common layouts. `cargo run --release --example jxl2pam -- in.jxl out.pam` converts a file.

## What is supported

- Files with and without the container format
- Lossless and lossy images: Modular and VarDCT mode with all transforms, predictors and block sizes
- JPEG files that were recompressed as JPEG XL, including subsampled chroma
- Integer samples of up to 31 bits, floating point samples of up to 32 bits
- Grey, RGB and CMYK images, alpha and other extra channels, spot colours
- Animations, layers with all blend modes, cropped frames, previews, orientation
- Progressive files, patches, splines, noise, upsampling, edge preserving filter
- Wide gamut and HDR colour spaces (PQ, HLG), ICC profiles, Exif and XMP metadata
- Several threads

## What is not supported

- Restoring the original JPEG file, bit by bit, from a recompressed one. The picture itself decodes normally.
- Metadata in Brotli-compressed boxes. It is ignored.
- Showing files that are only partly there. An incomplete file gives an error.
- Conversion between colour spaces. Samples stay in the colour space of the file, which comes with them as a description or as an ICC profile. The exception is lossy files with an ICC profile: they are decoded to sRGB instead of the space of the profile.
- Accurate conversion of CMYK to RGB. `to_rgba8` and its siblings use a simple formula; the original channels are available.
- Tone mapping of HDR images
- Encoding

## How it was checked

The 42 images of the [JPEG XL conformance suite](https://github.com/libjxl/conformance) were compared with their reference images. 41 are within the official limits; for five of these, lossy files with an ICC profile, the sRGB output was first converted to the profile with Little CMS. After the same conversion the last one, `progressive`, exceeds its limit; its sRGB output matches that of `djxl`.

155 other files, covering encoder settings, sizes and colour spaces, were compared with the output of `djxl` 0.13. All match except for two PQ files, which differ slightly in nearly black pixels.

Tens of thousands of damaged files were decoded with overflow checks turned on. The tests in this repository are a small selection with images made for the purpose.

Previews could not be compared with another decoder, because no file with one was at hand.

## Licence

The final text of the JPEG XL standard is not freely available, so [libjxl](https://github.com/libjxl/libjxl), the reference implementation, served as the description of the format. Constant tables and algorithms come from there. libjxl is under the BSD 3-clause licence in [LICENSE-libjxl](LICENSE-libjxl), which has to accompany copies of this library.

Everything else is available under either the [MIT licence](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), at your option.
