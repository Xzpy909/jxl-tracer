//! Measures how much memory the decoder really allocates, with small files made to need a lot.

use jxl_tracer::{encode, Decoder, EncodeOptions, Error, Layout, Options};
use std::alloc::{GlobalAlloc, Layout as Block, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grow(bytes: usize) {
    let now = CURRENT.fetch_add(bytes, Relaxed) + bytes;
    PEAK.fetch_max(now, Relaxed);
}

// SAFETY: every call is passed on to the allocator of the system.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, block: Block) -> *mut u8 {
        grow(block.size());
        System.alloc(block)
    }

    unsafe fn alloc_zeroed(&self, block: Block) -> *mut u8 {
        grow(block.size());
        System.alloc_zeroed(block)
    }

    unsafe fn dealloc(&self, pointer: *mut u8, block: Block) {
        CURRENT.fetch_sub(block.size(), Relaxed);
        System.dealloc(pointer, block);
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Measurements must not run at the same time.
static ALONE: Mutex<()> = Mutex::new(());

/// Small things that are not counted, such as threads and tables that all decoders share.
const SLACK: usize = 2 << 20;

/// Decodes all frames, dropping each before the next. Returns the largest amount of memory in
/// use at any time, and how it ended.
fn measure(data: &[u8], options: &Options) -> (usize, Result<usize, Error>) {
    let before = CURRENT.load(Relaxed);
    PEAK.store(before, Relaxed);
    let run = || {
        let mut decoder = Decoder::with_options(data, options.clone())?;
        let mut frames = 0;
        while decoder.next_frame()?.is_some() {
            frames += 1;
        }
        Ok(frames)
    };
    let result = run();
    (PEAK.load(Relaxed) - before, result)
}

/// Writes bits from least to most significant.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    count: usize,
}

impl Bits {
    fn put(&mut self, value: usize, bits: usize) -> &mut Self {
        for i in 0..bits {
            if self.count % 8 == 0 {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().unwrap() |= ((value >> i & 1) as u8) << (self.count % 8);
            self.count += 1;
        }
        self
    }

    fn align(&mut self) -> &mut Self {
        self.count = self.bytes.len() * 8;
        self
    }

    /// A prefix code whose only symbols are the given ones, which take no bits. `map` has the
    /// index of the symbol for each context.
    fn code(&mut self, map: &[usize], symbols: &[usize]) -> &mut Self {
        self.put(0, 1); // no LZ77
        if map.len() > 1 {
            self.put(1, 1).put(2, 2);
            map.iter().for_each(|&cluster| _ = self.put(cluster, 2));
        }
        self.put(1, 1); // prefix codes
        symbols.iter().for_each(|_| _ = self.put(15, 4));
        for &symbol in symbols {
            if symbol == 0 {
                self.put(0, 1);
            } else {
                self.put(1, 1).put(14, 4).put((1 << 14) - 1, 14);
            }
        }
        for &symbol in symbols.iter().filter(|&&symbol| symbol != 0) {
            self.put(1, 2).put(0, 2).put(symbol, 15);
        }
        self
    }

    /// A prediction tree that makes all samples 0 without reading anything.
    fn tree(&mut self) -> &mut Self {
        self.put(1, 1).code(&[0; 6], &[0]).code(&[0], &[0])
    }

    /// The header of Modular channels without transforms that use the global tree.
    fn plain_channels(&mut self) -> &mut Self {
        self.put(0b0011, 4)
    }
}

const REGULAR: usize = 0;
const REFERENCE: usize = 2;

const NOISE: usize = 1;
const PATCHES: usize = 2;
const SPLINES: usize = 16;

/// A file with black frames in one colour space.
struct File {
    out: Bits,
    xyb: bool,
    extra: usize,
}

impl File {
    fn new(w: usize, h: usize, extra: usize, xyb: bool) -> Self {
        let mut out = Bits::default();
        out.put(0x0AFF, 16).put(0, 1);
        out.put(3, 2).put(h - 1, 30).put(0, 3).put(3, 2).put(w - 1, 30);
        out.put(0, 2).put(0, 3).put(1, 1); // 8 bits per sample
        if extra == 0 {
            out.put(0, 2);
        } else {
            out.put(3, 2).put(extra - 1, 12);
        }
        (0..extra).for_each(|_| _ = out.put(1, 1));
        out.put(xyb.into(), 1).put(1, 1).put(0, 2).put(1, 1).align();
        File { out, xyb, extra }
    }

    /// `slot` is where the frame is stored; the last frame does without. With `add`, the frame
    /// is added to the one in slot 0.
    fn frame(
        &mut self,
        (kind, modular): (usize, bool),
        flags: usize,
        upsampling: usize,
        add: bool,
        slot: Option<usize>,
        sections: &[Bits],
    ) -> &mut Self {
        let out = &mut self.out;
        out.put(0, 1).put(kind, 2).put(modular.into(), 1);
        if flags == 0 {
            out.put(0, 2);
        } else {
            out.put(1, 2).put(flags - 1, 4);
        }
        if !self.xyb {
            out.put(0, 1);
        }
        (0..=self.extra).for_each(|_| _ = out.put(upsampling, 2));
        if modular {
            out.put(3, 2);
        } else {
            out.put(3, 3).put(2, 3);
        }
        if kind == REGULAR {
            out.put(0, 2); // one pass
        }
        out.put(0, 1);
        if kind == REGULAR {
            for _ in 0..=self.extra {
                if add {
                    out.put(1, 2).put(0, 2);
                } else {
                    out.put(0, 2);
                }
            }
            out.put(slot.is_none().into(), 1);
        }
        if let Some(slot) = slot {
            out.put(slot, 2).put(1, 1);
        }
        out.put(0, 2).put(1, 1).put(0, 2); // default filters
        out.put(0, 1).align();
        for section in sections {
            out.put(0, 2).put(section.bytes.len(), 10);
        }
        out.align();
        sections.iter().for_each(|section| out.bytes.extend(&section.bytes));
        out.align();
        self
    }

    fn finish(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.out.bytes)
    }
}

/// The only section of a black frame in Modular mode.
fn black() -> Bits {
    let mut out = Bits::default();
    out.put(1, 1).tree().plain_channels();
    out
}

/// The sections of a black frame in VarDCT mode.
fn black_vardct(w: usize, h: usize, noise: bool) -> Vec<Bits> {
    let log = |n: usize| n.next_power_of_two().trailing_zeros() as usize;
    let mut global = Bits::default();
    if noise {
        (0..8).for_each(|_| _ = global.put(1023, 10));
    }
    global.put(1, 1).put(0, 13).put(0, 2).put(1, 1).put(1, 1).tree();
    let mut sections = vec![global];
    let side = 256;
    let (columns, rows) = (w.div_ceil(8), h.div_ceil(8));
    for y in (0..rows).step_by(side) {
        for x in (0..columns).step_by(side) {
            let blocks = side.min(columns - x) * side.min(rows - y);
            let mut section = Bits::default();
            section.put(0, 2).plain_channels().put(blocks - 1, log(blocks)).plain_channels();
            sections.push(section);
        }
    }
    let groups = w.div_ceil(256) * h.div_ceil(256);
    let mut high = Bits::default();
    // As many sets of entropy codes as possible, all of which are the same
    high.put(1, 1).put(groups - 1, log(groups)).put(2, 2);
    high.put(0, 1).put(1, 1).put(0, 2).put(1, 1).put(15, 4).put(0, 1);
    sections.push(high);
    sections.extend((0..groups).map(|_| {
        let mut section = Bits::default();
        section.put(0, log(groups));
        section
    }));
    sections
}

/// Files that need much more memory than their size suggests, with their number of samples.
fn bombs() -> Vec<(&'static str, usize, Vec<u8>)> {
    let mut out = Vec::new();
    let side = 1024;

    let mut file = File::new(side, side, 0, false);
    for slot in 0..4 {
        file.frame((REFERENCE, true), 0, 0, false, Some(slot), &[black()]);
    }
    file.frame((REGULAR, true), 0, 0, true, None, &[black()]);
    out.push(("references", side * side * 3, file.finish()));

    let mut section = Bits::default();
    section.put(1, 1).tree().put(0b11, 2).put(1, 2);
    section.put(1, 2).put(0, 5).put(3, 2).put(482, 13);
    section.put(3, 2).put(65535, 16).put(3, 2).put(65535, 16).put(0, 4);
    let file =
        File::new(1, 1, 480, false).frame((REGULAR, true), 0, 0, false, None, &[section]).finish();
    out.push(("palette", 483, file));

    let mut section = Bits::default();
    section.code(&[1, 0, 0, 0, 0, 0, 0, 2, 0, 0], &[0, 32, 32767]);
    section.put(1, 1).tree().plain_channels();
    let file = File::new(side, side, 20, false)
        .frame((REFERENCE, true), 0, 0, false, Some(0), &[black()])
        .frame((REGULAR, true), PATCHES, 0, false, None, &[section])
        .finish();
    out.push(("patches", side * side * 23, file));

    let mut section = Bits::default();
    section.code(&[0, 0, 1, 0, 0, 0], &[0, 32767]);
    section.put(1, 1).tree().plain_channels();
    let file = File::new(side, side, 0, false)
        .frame((REGULAR, true), SPLINES, 0, false, None, &[section])
        .finish();
    out.push(("splines", side * side * 3, file));

    let side = 2048;
    for (name, noise) in [("contexts", false), ("noise", true)] {
        let sections = black_vardct(side, side, noise);
        let file = File::new(side, side, 0, true)
            .frame((REGULAR, false), usize::from(noise) * NOISE, 0, false, None, &sections)
            .finish();
        out.push((name, side * side * 3, file));
    }

    let side = 256;
    let file = File::new(side * 8, side * 8, 0, true)
        .frame((REGULAR, true), 0, 3, false, None, &[black()])
        .finish();
    out.push(("upsampling", side * side * 3 * 64, file));
    out
}

fn options(max_memory: usize, threads: usize) -> Options {
    let mut options = Options::default();
    options.max_memory = max_memory;
    options.threads = threads;
    options
}

/// Decodes a file with less and less memory. It has to work with slightly more than it needs, and
/// must never use more than allowed.
fn check(name: &str, data: &[u8]) {
    for threads in [1, 4] {
        let (needed, result) = measure(data, &options(usize::MAX, threads));
        let frames = result.unwrap_or_else(|error| panic!("{name}: {error}"));
        let (_, result) = measure(data, &options(needed + needed / 20 + SLACK, threads));
        assert_eq!(result, Ok(frames), "{name} with enough memory");
        for limit in [needed / 10 * 9, needed / 2, needed / 8, needed / 50, 1000] {
            let (peak, result) = measure(data, &options(limit, threads));
            assert!(peak <= limit + SLACK, "{name} used {peak} bytes instead of {limit}");
            assert!(
                matches!(result, Err(Error::TooLarge)),
                "{name} with {limit} bytes: {result:?}"
            );
        }
    }
}

#[test]
fn malicious_files_stay_within_the_limit() {
    let _alone = ALONE.lock();
    for (name, _, data) in bombs() {
        check(name, &data);
    }
}

#[test]
fn ordinary_files_stay_within_the_limit() {
    let _alone = ALONE.lock();
    let (w, h) = (700, 600);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * i / 977 + i / 5) as u8).collect();
    for (name, settings) in
        [("lossless", EncodeOptions::lossless()), ("lossy", EncodeOptions::lossy(1.0))]
    {
        check(name, &encode(w, h, Layout::Rgb, &rgb, &settings).unwrap());
    }
}

#[test]
fn profiles_count() {
    let _alone = ALONE.lock();
    let mut settings = EncodeOptions::lossless();
    let mut icc: Vec<u8> = (0..3_000_000u64).map(|i| (i * i / 977) as u8).collect();
    icc[16..20].copy_from_slice(b"RGB ");
    settings.icc = Some(icc);
    check("profile", &encode(1, 1, Layout::Rgb, &[1u8, 2, 3], &settings).unwrap());
}

/// Those who only limit the number of samples get a limit for the memory as well.
#[test]
fn samples_limit_memory() {
    let _alone = ALONE.lock();
    for (name, samples, data) in bombs() {
        let mut options = Options::default();
        options.max_samples = samples;
        let (peak, result) = measure(&data, &options);
        assert!(peak <= 16 * samples + (64 << 20) + SLACK, "{name} used {peak} bytes");
        if name == "palette" {
            assert_eq!(result, Err(Error::TooLarge));
        }
    }
}

#[test]
fn damaged_files_stay_within_the_limit() {
    let _alone = ALONE.lock();
    let files = [
        &include_bytes!("data/large.jxl")[..],
        include_bytes!("data/squeeze.jxl"),
        include_bytes!("data/progressive_dc.jxl"),
        include_bytes!("data/upsampled.jxl"),
        include_bytes!("data/jpeg.jxl"),
        include_bytes!("data/animation.jxl"),
    ];
    let mut seed = 1u32;
    let mut random = |limit: usize| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as usize % limit
    };
    for file in files {
        for _ in 0..200 {
            let mut data = file.to_vec();
            // Most of what matters is near the start.
            for _ in 0..=random(3) {
                data[random(file.len().min(200))] ^= 1 << random(8);
            }
            let limit = 1 << (16 + random(9));
            let (peak, _) = measure(&data, &options(limit, 1 + random(3)));
            assert!(peak <= limit + SLACK, "used {peak} bytes instead of {limit}");
        }
    }
}
