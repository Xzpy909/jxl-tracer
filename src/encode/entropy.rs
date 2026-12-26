//! Entropy coding: clustering of contexts, ANS and prefix codes.

use super::bits::BitWriter;
use super::lz77::{self, Lz77};
use crate::bits::ceil_log2;
use crate::entropy::{
    push_alias_table, UintConfig, ANS_FINAL_STATE, ANS_LOG_TAB_SIZE, ANS_TAB_SIZE, PREFIX_MAX_BITS,
};
use std::sync::OnceLock;

/// More clusters than this hardly ever pay off.
const MAX_CLUSTERS: usize = 128;
/// Marks a token as the length of an LZ77 copy.
const LENGTH_FLAG: u32 = 1 << 31;
/// Largest size of an alphabet for ANS.
const MAX_ALPHABET: usize = 256;

/// A number together with the context it is coded in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Token {
    context: u32,
    pub(crate) value: u32,
}

impl Token {
    #[inline(always)]
    pub(crate) fn new(context: usize, value: u32) -> Self {
        Token { context: context as u32, value }
    }

    pub(crate) fn length(context: usize, value: u32) -> Self {
        Token { context: context as u32 | LENGTH_FLAG, value }
    }

    #[inline(always)]
    pub(crate) fn context(self) -> usize {
        (self.context & !LENGTH_FLAG) as usize
    }

    #[inline(always)]
    fn is_length(self) -> bool {
        self.context & LENGTH_FLAG != 0
    }
}

impl UintConfig {
    pub(crate) const fn new(split_exponent: u32, msb: u32, lsb: u32) -> Self {
        UintConfig { split_exponent, msb, lsb }
    }

    /// Splits a number into a token, and the number and values of bits that follow it.
    #[inline(always)]
    pub(crate) fn split(self, value: u32) -> (u32, u32, u32) {
        let split = 1u32 << self.split_exponent;
        if value < split {
            return (value, 0, 0);
        }
        let n = value.ilog2();
        let in_token = self.msb + self.lsb;
        let bits = n - in_token;
        let high = (value ^ (1 << n)) >> (n - self.msb);
        let low = value & ((1 << self.lsb) - 1);
        let token = split + ((n - self.split_exponent) << in_token) + (high << self.lsb) + low;
        (token, bits, (value >> self.lsb) & ((1u32 << bits) - 1))
    }

    fn write(self, log_alpha: u32, out: &mut BitWriter) {
        out.write(ceil_log2(log_alpha as usize + 1), u64::from(self.split_exponent));
        if self.split_exponent != log_alpha {
            out.write(ceil_log2(self.split_exponent as usize + 1), u64::from(self.msb));
            let rest = (self.split_exponent - self.msb) as usize;
            out.write(ceil_log2(rest + 1), u64::from(self.lsb));
        }
    }
}

/// The configuration that statistics are collected with.
pub(crate) const DEFAULT_CONFIG: UintConfig = UintConfig::new(4, 2, 0);

/// `log2` of the numbers up to `ANS_TAB_SIZE`; 0 for 0.
fn log2_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| (0..=ANS_TAB_SIZE).map(|i| (i.max(1) as f32).log2()).collect())
}

/// `n log2 n`
#[inline(always)]
pub(crate) fn n_log_n(n: u32) -> f32 {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    let table =
        TABLE.get_or_init(|| (0..4096).map(|i| i as f32 * (i.max(1) as f32).log2()).collect());
    match table.get(n as usize) {
        Some(&value) => value,
        None => n as f32 * (n as f32).log2(),
    }
}

/// How often each symbol occurs.
#[derive(Clone, Debug, Default)]
pub(crate) struct Histogram {
    pub(crate) counts: Vec<u32>,
    pub(crate) total: u32,
    /// Bits needed for the symbols; only valid after [`Histogram::update`].
    entropy: f32,
    /// Rough number of bits needed to describe the histogram.
    description: f32,
}

impl Histogram {
    #[inline(always)]
    pub(crate) fn add(&mut self, symbol: u32, times: u32) {
        let symbol = symbol as usize;
        if symbol >= self.counts.len() {
            self.counts.resize((symbol + 16) & !15, 0);
        }
        self.counts[symbol] += times;
        self.total += times;
    }

    fn merge(&mut self, other: &Histogram) {
        if other.counts.len() > self.counts.len() {
            self.counts.resize(other.counts.len(), 0);
        }
        for (count, add) in self.counts.iter_mut().zip(&other.counts) {
            *count += add;
        }
        self.total += other.total;
        self.update();
    }

    fn update(&mut self) {
        (self.entropy, self.description) = cost(self.total, self.counts.iter().copied());
    }

    /// Bits needed for the symbols.
    pub(crate) fn bits(&self) -> f32 {
        cost(self.total, self.counts.iter().copied()).0
    }

    fn alphabet(&self) -> usize {
        self.counts.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1)
    }

    /// Number of bits by which coding both histograms together is worse.
    fn distance(&self, other: &Histogram, with_description: bool) -> f32 {
        let (long, short) =
            if self.counts.len() >= other.counts.len() { (self, other) } else { (other, self) };
        let (head, tail) = long.counts.split_at(short.counts.len());
        let sums = head.iter().zip(&short.counts).map(|(a, b)| a + b).chain(tail.iter().copied());
        let (entropy, description) = cost(self.total + other.total, sums);
        let mut distance = entropy - self.entropy - other.entropy;
        if with_description {
            distance += description - self.description - other.description;
        }
        distance
    }

    /// Bits by which coding this with the statistics of `other` is worse; infinite if a symbol is
    /// missing there.
    fn divergence(&self, other: &Histogram) -> f32 {
        let mut bits = 0.0;
        let total = (other.total as f32).log2();
        for (i, &count) in self.counts.iter().enumerate() {
            if count > 0 {
                match other.counts.get(i) {
                    None | Some(0) => return f32::INFINITY,
                    Some(&c) => bits += count as f32 * (total - (c as f32).log2()),
                }
            }
        }
        bits - self.entropy
    }
}

fn cost(total: u32, counts: impl Iterator<Item = u32>) -> (f32, f32) {
    if total == 0 {
        return (0.0, 0.0);
    }
    let mut sum = 0.0;
    let mut used = 0;
    let mut last = 0;
    for (i, count) in counts.enumerate() {
        if count != 0 {
            sum += n_log_n(count);
            used += 1;
            last = i;
        }
    }
    let description = match used {
        1 => 6.0,
        2 => 24.0,
        _ => 10.0 + 6.0 * used as f32 + (last + 1 - used) as f32,
    };
    ((n_log_n(total) - sum).max(0.0), description)
}

/// Puts similar histograms together. Returns the cluster of each histogram and the merged ones.
fn cluster(histograms: &[Histogram], thorough: bool) -> (Vec<u8>, Vec<Histogram>) {
    // Histograms that are merged if the difference is smaller are not worth a description.
    const DISTINCT: f32 = 48.0;
    let used: Vec<usize> = (0..histograms.len()).filter(|&i| histograms[i].total > 0).collect();
    let mut map = vec![0u8; histograms.len()];
    let Some(&largest) = used.iter().max_by_key(|&&i| histograms[i].total) else {
        return (map, vec![Histogram::default()]);
    };
    // Repeatedly start a cluster with the histogram that fits worst.
    let mut distances = vec![f32::INFINITY; used.len()];
    let mut centres: Vec<Histogram> = Vec::new();
    let mut assigned = vec![0usize; used.len()];
    let mut next = largest;
    loop {
        let centre = histograms[next].clone();
        let mut worst = (DISTINCT, None);
        for ((&i, distance), assigned) in used.iter().zip(&mut distances).zip(&mut assigned) {
            if i == next {
                *distance = 0.0;
                *assigned = centres.len();
            } else if *distance > 0.0 {
                let new = histograms[i].distance(&centre, false);
                if new < *distance {
                    *distance = new;
                    *assigned = centres.len();
                }
                if *distance > worst.0 {
                    worst = (*distance, Some(i));
                }
            }
        }
        centres.push(centre);
        match worst.1 {
            Some(i) if centres.len() < MAX_CLUSTERS => next = i,
            _ => break,
        }
    }
    let collect = |assigned: &[usize], count: usize| {
        let mut clusters = vec![Histogram::default(); count];
        for (&i, &cluster) in used.iter().zip(assigned) {
            let target = &mut clusters[cluster];
            for (symbol, &count) in histograms[i].counts.iter().enumerate().filter(|c| *c.1 > 0) {
                target.add(symbol as u32, count);
            }
        }
        clusters.iter_mut().for_each(Histogram::update);
        clusters
    };
    let mut clusters = collect(&assigned, centres.len());
    for _ in 0..if thorough { 3 } else { 1 } {
        for (&i, assigned) in used.iter().zip(&mut assigned) {
            let mut best = histograms[i].divergence(&clusters[*assigned]);
            for (c, cluster) in clusters.iter().enumerate() {
                if cluster.total > 0 {
                    let bits = histograms[i].divergence(cluster);
                    if bits < best {
                        best = bits;
                        *assigned = c;
                    }
                }
            }
        }
        clusters = collect(&assigned, centres.len());
    }

    // Merge clusters as long as that saves bits.
    let mut target: Vec<usize> = (0..clusters.len()).collect();
    let mut alive: Vec<usize> = target.iter().copied().filter(|&c| clusters[c].total > 0).collect();
    let count = clusters.len();
    let mut gains = vec![0.0f32; count * count];
    for (k, &a) in alive.iter().enumerate() {
        for &b in &alive[k + 1..] {
            gains[a * count + b] = clusters[a].distance(&clusters[b], true);
        }
    }
    loop {
        let mut best = (0.0, None);
        for (k, &a) in alive.iter().enumerate() {
            for &b in &alive[k + 1..] {
                if gains[a * count + b] < best.0 {
                    best = (gains[a * count + b], Some((a, b)));
                }
            }
        }
        let Some((a, b)) = best.1 else { break };
        let merged = std::mem::take(&mut clusters[b]);
        clusters[a].merge(&merged);
        target.iter_mut().filter(|t| **t == b).for_each(|t| *t = a);
        alive.retain(|&c| c != b);
        for &c in alive.iter().filter(|&&c| c != a) {
            gains[a.min(c) * count + a.max(c)] = clusters[a].distance(&clusters[c], true);
        }
    }

    // Number the clusters in the order in which contexts use them.
    let mut numbers = vec![None; count];
    let mut out = Vec::new();
    for (&i, &cluster) in used.iter().zip(&assigned) {
        let cluster = target[cluster];
        let number = *numbers[cluster].get_or_insert_with(|| {
            out.push(std::mem::take(&mut clusters[cluster]));
            out.len() - 1
        });
        map[i] = number as u8;
    }
    // Contexts without symbols can go anywhere; repeating the previous cluster is cheap.
    let mut previous = 0;
    for (cluster, histogram) in map.iter_mut().zip(histograms) {
        if histogram.total > 0 {
            previous = *cluster;
        } else {
            *cluster = previous;
        }
    }
    (map, out)
}

/// The numbers that occur in a cluster. Large ones are grouped if no configuration that is tried
/// distinguishes them.
struct Values {
    counts: Vec<u32>,
}

impl Values {
    const EXACT: u32 = 1 << 12;

    fn new() -> Self {
        Values { counts: vec![0; Self::EXACT as usize + 20 * 256] }
    }

    #[inline(always)]
    fn add(&mut self, value: u32) {
        let index = if value < Self::EXACT {
            value
        } else {
            let n = value.ilog2();
            Self::EXACT + (n - 12) * 256 + ((value >> (n - 3)) & 7) * 32 + (value & 31)
        };
        self.counts[index as usize] += 1;
    }

    /// The numbers, or representatives of them, with their counts.
    fn list(&self) -> Vec<(u32, u32)> {
        let value = |i: u32| {
            if i < Self::EXACT {
                return i;
            }
            let i = i - Self::EXACT;
            let n = i / 256 + 12;
            (8 | (i % 256 / 32)) << (n - 3) | (i % 32)
        };
        let counts = self.counts.iter().enumerate().filter(|c| *c.1 > 0);
        counts.map(|(i, &count)| (value(i as u32), count)).collect()
    }
}

/// Configurations to try; the first few are the most useful ones.
const CONFIGS: [UintConfig; 22] = [
    DEFAULT_CONFIG,
    UintConfig::new(4, 1, 2),
    UintConfig::new(0, 0, 0),
    UintConfig::new(2, 0, 1),
    UintConfig::new(5, 2, 2),
    UintConfig::new(4, 1, 0),
    UintConfig::new(6, 0, 0),
    UintConfig::new(4, 2, 1),
    UintConfig::new(4, 2, 2),
    UintConfig::new(5, 2, 0),
    UintConfig::new(5, 1, 0),
    UintConfig::new(5, 2, 1),
    UintConfig::new(5, 1, 2),
    UintConfig::new(3, 2, 0),
    UintConfig::new(3, 1, 0),
    UintConfig::new(3, 1, 2),
    UintConfig::new(4, 1, 3),
    UintConfig::new(5, 1, 4),
    UintConfig::new(5, 2, 3),
    UintConfig::new(6, 1, 5),
    UintConfig::new(7, 0, 0),
    UintConfig::new(8, 0, 0),
];

/// How much work to put into making a code small.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Settings {
    /// How many configurations to try for each cluster.
    pub(crate) configs: usize,
    /// Number of earlier positions to look at when searching for repetitions; 0 for no LZ77.
    pub(crate) lz77_chain: usize,
    pub(crate) thorough: bool,
}

impl Settings {
    pub(crate) const FAST: Settings = Settings { configs: 1, lz77_chain: 0, thorough: false };
    pub(crate) const SMALL: Settings = Settings { configs: 7, lz77_chain: 16, thorough: true };
}

/// How the symbols of a cluster are written.
enum Codes {
    /// Code and length for each symbol.
    Prefix(Vec<Vec<(u16, u8)>>),
    Ans(Vec<AnsCode>),
}

struct AnsCode {
    /// Frequency and where the positions of the symbol start in `positions`.
    symbols: Vec<(u16, u16)>,
    positions: Vec<u16>,
}

/// The codes of an entropy coded stream.
pub(crate) struct Encoder {
    map: Vec<u8>,
    configs: Vec<UintConfig>,
    lz77: Option<Lz77>,
    codes: Codes,
}

impl Encoder {
    /// Chooses codes for all of the token lists together and writes a description of them.
    /// Repetitions in the lists get replaced. `width` helps to find distances between them.
    pub(crate) fn new(
        streams: &mut [Vec<Token>],
        contexts: usize,
        width: usize,
        settings: Settings,
        out: &mut BitWriter,
    ) -> Self {
        let mut lz77 = None;
        if settings.lz77_chain > 0 {
            lz77 = lz77::apply(streams, contexts, width, settings.lz77_chain, settings.thorough);
        }
        let mut contexts = contexts;
        out.bool(lz77.is_some());
        if let Some(lz77) = &lz77 {
            lz77.write(out);
            contexts += 1;
        }
        let mut histograms = vec![Histogram::default(); contexts];
        let min_symbol = lz77.as_ref().map_or(0, |l| l.min_symbol);
        let length_symbol = |value: u32| min_symbol + lz77::LENGTH_CONFIG.split(value).0;
        for token in streams.iter().flatten() {
            let symbol = if token.is_length() {
                length_symbol(token.value)
            } else {
                DEFAULT_CONFIG.split(token.value).0
            };
            histograms[token.context()].add(symbol, 1);
        }
        histograms.iter_mut().for_each(Histogram::update);
        let (map, clusters) = if contexts > 1 {
            cluster(&histograms, settings.thorough)
        } else {
            (vec![0], histograms)
        };
        if contexts > 1 {
            write_context_map(&map, clusters.len(), out);
        }

        let mut configs = vec![DEFAULT_CONFIG; clusters.len()];
        let mut clusters = clusters;
        if settings.configs > 1 {
            let mut values: Vec<Values> = clusters.iter().map(|_| Values::new()).collect();
            let mut lengths = vec![Histogram::default(); clusters.len()];
            for token in streams.iter().flatten() {
                let cluster = usize::from(map[token.context()]);
                if token.is_length() {
                    lengths[cluster].add(length_symbol(token.value), 1);
                } else {
                    values[cluster].add(token.value);
                }
            }
            let limit = if lz77.is_some() { min_symbol as usize } else { MAX_ALPHABET };
            for (c, (values, lengths)) in values.iter().zip(&lengths).enumerate() {
                let list = values.list();
                let mut best = f32::INFINITY;
                for config in &CONFIGS[..settings.configs.min(CONFIGS.len())] {
                    let mut histogram = lengths.clone();
                    let mut extra = 0.0;
                    let mut largest = 0;
                    for &(value, count) in &list {
                        let (symbol, bits, _) = config.split(value);
                        largest = largest.max(symbol);
                        if largest as usize >= limit {
                            break;
                        }
                        histogram.add(symbol, count);
                        extra += (u64::from(bits) * u64::from(count)) as f32;
                    }
                    if largest as usize >= limit {
                        continue;
                    }
                    histogram.update();
                    let total = histogram.entropy + histogram.description + extra;
                    if total < best {
                        best = total;
                        configs[c] = *config;
                        clusters[c] = histogram;
                    }
                }
            }
        }

        // Prefix codes only pay off if there is very little data: they need no final state.
        let total: u64 = clusters.iter().map(|c| u64::from(c.total)).sum();
        let ans = AnsWriter::new(&clusters, settings.thorough);
        let ans_bits = 3.0 + ans.cost + 32.0 * streams.len() as f32;
        let constant = clusters.iter().all(|c| c.counts.iter().filter(|&&c| c > 0).count() <= 1);
        let mut prefix = None;
        if constant || total < 1000 {
            let codes: Vec<_> = clusters.iter().map(PrefixCode::new).collect();
            let bits: f32 = codes.iter().map(|code| code.cost).sum();
            if bits < ans_bits {
                prefix = Some(codes);
            }
        }
        out.bool(prefix.is_some());
        let log_alpha = if prefix.is_some() { PREFIX_MAX_BITS as u32 } else { ans.log_alpha };
        if prefix.is_none() {
            out.write(2, u64::from(log_alpha - 5));
        }
        for (config, cluster) in configs.iter_mut().zip(&clusters) {
            // Shorter to describe, and the same if there are no larger numbers.
            if cluster.alphabet() <= 1 {
                *config = UintConfig::new(0, 0, 0);
            }
            if config.split_exponent > log_alpha {
                *config = UintConfig::new(log_alpha, 0, 0);
            }
            config.write(log_alpha, out);
        }
        let codes = match prefix {
            Some(codes) => {
                for code in &codes {
                    write_var_len(4, code.alphabet as u32 - 1, out);
                }
                codes.iter().for_each(|code| out.append(&code.description));
                Codes::Prefix(codes.into_iter().map(|code| code.symbols).collect())
            }
            None => Codes::Ans(ans.finish(out)),
        };
        Encoder { map, configs, lz77, codes }
    }

    /// Writes one of the token lists that were given to [`Encoder::new`].
    pub(crate) fn write(&self, tokens: &[Token], out: &mut BitWriter) {
        let min_symbol = self.lz77.as_ref().map_or(0, |l| l.min_symbol);
        let split = |token: &Token| {
            let cluster = usize::from(self.map[token.context()]);
            let (symbol, bits, value) = if token.is_length() {
                let (symbol, bits, value) = lz77::LENGTH_CONFIG.split(token.value);
                (symbol + min_symbol, bits, value)
            } else {
                self.configs[cluster].split(token.value)
            };
            (cluster, symbol as usize, bits, value)
        };
        match &self.codes {
            Codes::Prefix(codes) => {
                for token in tokens {
                    let (cluster, symbol, bits, value) = split(token);
                    let (code, len) = codes[cluster][symbol];
                    out.write(u32::from(len) + bits, u64::from(code) | u64::from(value) << len);
                }
            }
            Codes::Ans(codes) => {
                // The decoder has to see the symbols in the opposite order.
                let mut chunks: Vec<(u64, u32)> = Vec::with_capacity(tokens.len() / 8 + 1);
                let (mut buf, mut count) = (0u64, 0u32);
                let mut push = |value: u32, bits: u32| {
                    if count + bits > 56 {
                        chunks.push((buf, count));
                        (buf, count) = (0, 0);
                    }
                    buf = buf << bits | u64::from(value);
                    count += bits;
                };
                let mut state = ANS_FINAL_STATE;
                for token in tokens.iter().rev() {
                    let (cluster, symbol, bits, value) = split(token);
                    push(value, bits);
                    let code = &codes[cluster];
                    let (freq, start) = code.symbols[symbol];
                    let freq = u32::from(freq);
                    if state >> (32 - ANS_LOG_TAB_SIZE) >= freq {
                        push(state & 0xFFFF, 16);
                        state >>= 16;
                    }
                    let position = code.positions[start as usize + (state % freq) as usize];
                    state = (state / freq) << ANS_LOG_TAB_SIZE | u32::from(position);
                }
                out.write(32, u64::from(state));
                out.write(count, buf);
                for &(buf, count) in chunks.iter().rev() {
                    out.write(count, buf);
                }
            }
        }
    }
}

/// Writes tokens in a single stream with codes of its own.
pub(crate) fn write_stream(
    mut tokens: Vec<Token>,
    contexts: usize,
    width: usize,
    settings: Settings,
    out: &mut BitWriter,
) {
    let streams = std::slice::from_mut(&mut tokens);
    let encoder = Encoder::new(streams, contexts, width, settings, out);
    encoder.write(&tokens, out);
}

pub(crate) fn write_context_map(map: &[u8], clusters: usize, out: &mut BitWriter) {
    let bits = ceil_log2(clusters);
    let mut simple = None;
    if bits <= 3 {
        let mut writer = BitWriter::default();
        writer.bool(true);
        writer.write(2, u64::from(bits));
        for &cluster in map {
            writer.write(bits, u64::from(cluster));
        }
        simple = Some(writer);
    }
    if clusters > 1 {
        let mut order: Vec<u8> = (0..=255).collect();
        let moved: Vec<Token> = map
            .iter()
            .map(|&cluster| {
                let index = order.iter().position(|&o| o == cluster).unwrap_or(0);
                order[..=index].rotate_right(1);
                Token::new(0, index as u32)
            })
            .collect();
        let plain = map.iter().map(|&cluster| Token::new(0, u32::from(cluster))).collect();
        // LZ77 is not allowed in tiny maps.
        let lz77_chain = if map.len() > 2 { Settings::SMALL.lz77_chain } else { 0 };
        for (move_to_front, tokens) in [(false, plain), (true, moved)] {
            let mut writer = BitWriter::default();
            writer.bool(false);
            writer.bool(move_to_front);
            write_stream(tokens, 1, 0, Settings { lz77_chain, ..Settings::SMALL }, &mut writer);
            if simple.as_ref().map_or(true, |best| writer.len() < best.len()) {
                simple = Some(writer);
            }
        }
    }
    if let Some(best) = simple {
        out.append(&best);
    }
}

fn write_var_len(bits: u32, value: u32, out: &mut BitWriter) {
    out.bool(value != 0);
    if value != 0 {
        let n = value.ilog2();
        out.write(bits, u64::from(n));
        out.write(n, u64::from(value - (1 << n)));
    }
}

/// A histogram scaled to sum up to `ANS_TAB_SIZE`.
struct Normalized {
    counts: Vec<u32>,
    /// The symbol whose count follows from the others.
    omitted: usize,
    shift: u32,
}

/// By how much a count can be increased: the bits below are not stored.
fn count_step(count: u32, shift: u32) -> u32 {
    let log = count.ilog2();
    let bits = log.min(shift.saturating_sub((ANS_LOG_TAB_SIZE - log) >> 1));
    1 << (log - bits)
}

fn normalize(histogram: &Histogram, shift: u32) -> Option<Normalized> {
    let log2 = log2_table();
    let alphabet = histogram.alphabet();
    let real = &histogram.counts[..alphabet];
    let mut omitted = (0..alphabet).rev().max_by_key(|&i| real[i])?;
    let factor = f64::from(ANS_TAB_SIZE) / f64::from(histogram.total);
    let mut counts = vec![0u32; alphabet];
    let mut adjustable = Vec::new();
    let mut rest = ANS_TAB_SIZE as i32;
    for (i, &count) in real.iter().enumerate() {
        if count == 0 || i == omitted {
            continue;
        }
        let target = f64::from(count) * factor;
        let scaled = (target.round() as u32).clamp(1, ANS_TAB_SIZE - 1);
        counts[i] = scaled & !(count_step(scaled, shift) - 1);
        rest -= counts[i] as i32;
        if target > 1.0 {
            adjustable.push(i);
        }
    }
    let main = real[omitted] as f32;
    for _ in 0..4 * ANS_TAB_SIZE {
        // The change that saves most bits per unit
        let mut best = (0.0, None);
        for &i in &adjustable {
            let (count, freq) = (counts[i], real[i] as f32);
            let step = count_step(count, shift);
            if rest > step as i32 {
                let gain = freq * (log2[(count + step) as usize] - log2[count as usize])
                    - main * (log2[rest as usize] - log2[rest as usize - step as usize]);
                let gain = gain / step as f32;
                if gain > best.0 {
                    best = (gain, Some((i, count + step)));
                }
            }
            if count > 1 {
                let lower = (count - 1) & !(count_step(count - 1, shift) - 1);
                let step = (count - lower) as i32;
                let mut gain = -freq * (log2[count as usize] - log2[lower as usize]);
                if rest > 0 {
                    if rest + step >= ANS_TAB_SIZE as i32 {
                        continue;
                    }
                    gain += main * (log2[(rest + step) as usize] - log2[rest as usize]);
                } else {
                    // The sum is too large, so something has to give.
                    gain += 1e12;
                }
                let gain = gain / step as f32;
                if gain > best.0 {
                    best = (gain, Some((i, lower)));
                }
            }
        }
        let Some((i, count)) = best.1 else { break };
        rest += counts[i] as i32 - count as i32;
        counts[i] = count;
    }
    if rest <= 0 {
        return None;
    }
    counts[omitted] = rest as u32;
    // The omitted count is recognised by having more bits than the ones before it.
    if let Some(i) = counts[..omitted].iter().position(|&c| c >= ANS_TAB_SIZE / 2) {
        counts.swap(i, omitted);
        omitted = i;
    }
    Some(Normalized { counts, omitted, shift })
}

impl Normalized {
    fn data_bits(&self, histogram: &Histogram) -> f32 {
        let log2 = log2_table();
        let bits = |(&real, &count): (&u32, &u32)| {
            real as f32 * (ANS_LOG_TAB_SIZE as f32 - log2[count as usize])
        };
        histogram.counts.iter().zip(&self.counts).map(bits).sum()
    }

    fn write(&self, out: &mut BitWriter) {
        out.write(2, 0);
        let method = self.shift + 1;
        let log = method.ilog2();
        out.write(log, (1 << log) - 1);
        if log != 3 {
            out.bool(false);
        }
        out.write(log, u64::from(method - (1 << log)));
        write_var_len(3, self.counts.len() as u32 - 3, out);
        // Bit lengths of the counts, with a code for repetitions
        let len = self.counts.len();
        let mut widths: Vec<u32> =
            self.counts.iter().map(|&c| if c == 0 { 0 } else { c.ilog2() + 1 }).collect();
        let before = widths[..self.omitted].iter().max().map_or(0, |w| w + 1);
        let after = widths[self.omitted + 1..].iter().max().copied().unwrap_or(0);
        widths[self.omitted] = before.max(after).max(10);
        let run = |start: usize| {
            if start == self.omitted {
                return 1;
            }
            let same = |i: &usize| *i != self.omitted && self.counts[*i] == self.counts[start];
            (start..len).take_while(same).count()
        };
        const CODES: [(u32, u64); 14] = [
            (5, 17),
            (4, 11),
            (4, 15),
            (4, 3),
            (4, 9),
            (4, 7),
            (3, 4),
            (3, 2),
            (3, 5),
            (3, 6),
            (3, 0),
            (6, 33),
            (7, 1),
            (7, 65),
        ];
        const SHORTEST_RUN: usize = 5;
        let mut starts = Vec::with_capacity(len);
        let mut i = 0;
        while i < len {
            starts.push(i);
            let (bits, code) = CODES[widths[i] as usize];
            out.write(bits, code);
            let run = run(i);
            if run >= SHORTEST_RUN {
                out.write(CODES[13].0, CODES[13].1);
                write_var_len(3, (run - SHORTEST_RUN) as u32, out);
                i += run;
            } else {
                i += 1;
            }
        }
        for i in starts {
            let count = self.counts[i];
            if count > 1 && i != self.omitted {
                let step = count_step(count, self.shift);
                let bits = count.ilog2() - step.ilog2();
                out.write(bits, u64::from(count / step - (1 << bits)));
            }
        }
    }
}

struct AnsWriter {
    counts: Vec<Vec<u32>>,
    descriptions: Vec<BitWriter>,
    log_alpha: u32,
    cost: f32,
}

impl AnsWriter {
    fn new(clusters: &[Histogram], thorough: bool) -> Self {
        let mut writer =
            AnsWriter { counts: Vec::new(), descriptions: Vec::new(), log_alpha: 5, cost: 0.0 };
        for histogram in clusters {
            let (counts, description, data_bits) = Self::describe(histogram, thorough);
            writer.cost += description.len() as f32 + data_bits;
            writer.log_alpha = writer.log_alpha.max(ceil_log2(counts.len()));
            writer.counts.push(counts);
            writer.descriptions.push(description);
        }
        writer
    }

    /// Finds the best way to store a histogram.
    fn describe(histogram: &Histogram, thorough: bool) -> (Vec<u32>, BitWriter, f32) {
        let mut out = BitWriter::default();
        let alphabet = histogram.alphabet();
        let symbols: Vec<usize> = (0..alphabet).filter(|&i| histogram.counts[i] > 0).collect();
        if symbols.len() <= 1 {
            let symbol = symbols.first().copied().unwrap_or(0);
            out.write(2, 1);
            write_var_len(3, symbol as u32, &mut out);
            let mut counts = vec![0; symbol + 1];
            counts[symbol] = ANS_TAB_SIZE;
            return (counts, out, 0.0);
        }
        // All symbols equally likely
        out.write(2, 2);
        write_var_len(3, alphabet as u32 - 1, &mut out);
        let n = alphabet as u32;
        let flat: Vec<u32> =
            (0..n).map(|i| ANS_TAB_SIZE / n + u32::from(i < ANS_TAB_SIZE % n)).collect();
        let bits = histogram.total as f32 * (n as f32).log2();
        let mut best = (flat, out, bits);
        if let [first, second] = symbols[..] {
            if let Some(normalized) = normalize(histogram, ANS_LOG_TAB_SIZE) {
                let mut out = BitWriter::default();
                out.write(2, 3);
                write_var_len(3, first as u32, &mut out);
                write_var_len(3, second as u32, &mut out);
                out.write(ANS_LOG_TAB_SIZE, u64::from(normalized.counts[first]));
                let bits = normalized.data_bits(histogram);
                if out.len() as f32 + bits < best.1.len() as f32 + best.2 {
                    best = (normalized.counts, out, bits);
                }
            }
            return best;
        }
        for shift in (0..=ANS_LOG_TAB_SIZE).step_by(if thorough { 1 } else { 2 }) {
            let Some(normalized) = normalize(histogram, shift) else { continue };
            let mut out = BitWriter::default();
            normalized.write(&mut out);
            let bits = normalized.data_bits(histogram);
            if out.len() as f32 + bits < best.1.len() as f32 + best.2 {
                best = (normalized.counts, out, bits);
            }
        }
        best
    }

    fn finish(self, out: &mut BitWriter) -> Vec<AnsCode> {
        self.descriptions.iter().for_each(|description| out.append(description));
        let log_entry = ANS_LOG_TAB_SIZE - self.log_alpha;
        let code = |counts: &Vec<u32>| {
            let mut table = Vec::new();
            // The histograms are valid, so there is always a table.
            let valid = push_alias_table(counts, self.log_alpha, &mut table).is_ok();
            debug_assert!(valid);
            let mut start = 0u32;
            let symbols: Vec<(u16, u16)> = counts
                .iter()
                .map(|&count| {
                    start += count;
                    (count as u16, (start - count) as u16)
                })
                .collect();
            let mut positions = vec![0u16; ANS_TAB_SIZE as usize];
            for slot in 0..ANS_TAB_SIZE {
                let (index, pos) = (slot >> log_entry, slot & ((1 << log_entry) - 1));
                let (symbol, _, offset) = table[index as usize].get(index, pos);
                let start = u32::from(symbols[symbol as usize].1);
                positions[(start + offset + pos) as usize] = slot as u16;
            }
            AnsCode { symbols, positions }
        };
        self.counts.iter().map(code).collect()
    }
}

struct PrefixCode {
    alphabet: usize,
    symbols: Vec<(u16, u8)>,
    description: BitWriter,
    /// Bits for the description and all symbols.
    cost: f32,
}

impl PrefixCode {
    fn new(histogram: &Histogram) -> Self {
        let alphabet = histogram.alphabet().max(1);
        let mut out = BitWriter::default();
        let mut lengths = vec![0u8; alphabet];
        let used: Vec<usize> =
            (0..alphabet).filter(|&i| histogram.counts.get(i).copied().unwrap_or(0) > 0).collect();
        if used.len() <= 4 {
            if alphabet > 1 {
                out.write(2, 1);
                out.write(2, used.len() as u64 - 1);
                let mut sorted = used.clone();
                sorted.sort_by_key(|&i| std::cmp::Reverse(histogram.counts[i]));
                let bits = ceil_log2(alphabet);
                sorted.iter().for_each(|&symbol| out.write(bits, symbol as u64));
                let count = |i: usize| histogram.counts[sorted[i]];
                let chosen: &[u8] = match sorted.len() {
                    1 => &[0],
                    2 => &[1, 1],
                    3 => &[1, 2, 2],
                    _ if count(0) > count(2) + count(3) => &[1, 2, 3, 3],
                    _ => &[2, 2, 2, 2],
                };
                if sorted.len() == 4 {
                    out.bool(chosen[0] == 1);
                }
                for (&symbol, &len) in sorted.iter().zip(chosen) {
                    lengths[symbol] = len;
                }
            }
        } else {
            lengths = code_lengths(&histogram.counts[..alphabet], PREFIX_MAX_BITS as u8);
            write_lengths(&lengths, &mut out);
        }
        let data: u64 =
            histogram.counts.iter().zip(&lengths).map(|(&c, &l)| u64::from(c) * u64::from(l)).sum();
        let extra = 2.0 * (alphabet as f32).log2() + 1.0;
        let cost = out.len() as f32 + data as f32 + extra;
        PrefixCode { alphabet, symbols: assign_codes(&lengths), description: out, cost }
    }
}

/// Lengths of an optimal prefix code, or a nearly optimal one if `limit` gets in the way.
fn code_lengths(counts: &[u32], limit: u8) -> Vec<u8> {
    let mut lengths = vec![0u8; counts.len()];
    let used: Vec<usize> = (0..counts.len()).filter(|&i| counts[i] > 0).collect();
    if used.len() < 2 {
        used.iter().for_each(|&i| lengths[i] = 1);
        return lengths;
    }
    let mut smallest = 1u32;
    loop {
        // Nodes are the symbols, then the inner nodes in the order of creation.
        let mut weights: Vec<u64> =
            used.iter().map(|&i| u64::from(counts[i].max(smallest))).collect();
        let mut order: Vec<usize> = (0..used.len()).collect();
        order.sort_by_key(|&i| weights[i]);
        let mut parents = vec![0usize; 2 * used.len() - 1];
        let (mut leaf, mut inner) = (0, used.len());
        for next in used.len()..2 * used.len() - 1 {
            let mut take = || {
                let use_leaf = leaf < order.len()
                    && (inner >= weights.len() || weights[order[leaf]] <= weights[inner]);
                if use_leaf {
                    leaf += 1;
                    order[leaf - 1]
                } else {
                    inner += 1;
                    inner - 1
                }
            };
            let (a, b) = (take(), take());
            parents[a] = next;
            parents[b] = next;
            weights.push(weights[a] + weights[b]);
        }
        let mut depths = vec![0u8; parents.len()];
        for i in (0..parents.len() - 1).rev() {
            depths[i] = depths[parents[i]] + 1;
        }
        if depths.iter().all(|&d| d <= limit) {
            for (&i, &depth) in used.iter().zip(&depths) {
                lengths[i] = depth;
            }
            return lengths;
        }
        smallest *= 2;
    }
}

/// Codes of a prefix code, with the first bit lowest.
fn assign_codes(lengths: &[u8]) -> Vec<(u16, u8)> {
    let mut codes = vec![(0u16, 0u8); lengths.len()];
    let mut code = 0u32;
    for len in 1..=PREFIX_MAX_BITS as u8 {
        code <<= 1;
        for (out, _) in codes.iter_mut().zip(lengths).filter(|(_, &l)| l == len) {
            *out = ((code as u16).reverse_bits() >> (16 - len), len);
            code += 1;
        }
    }
    codes
}

/// Writes the lengths of a prefix code with more than four symbols.
fn write_lengths(lengths: &[u8], out: &mut BitWriter) {
    // Length codes with their extra bits
    let mut codes: Vec<(u8, u8)> = Vec::new();
    let used = lengths.iter().rposition(|&l| l != 0).map_or(0, |i| i + 1);
    let mut previous = 8;
    let mut i = 0;
    while i < used {
        let len = lengths[i];
        let mut run = lengths[i..used].iter().take_while(|&&l| l == len).count();
        i += run;
        if len != 0 && len != previous {
            codes.push((len, 0));
            previous = len;
            run -= 1;
        }
        if run < 3 {
            codes.extend((0..run).map(|_| (len, 0)));
            continue;
        }
        let (code, bits) = if len == 0 { (17, 3) } else { (16, 2) };
        let start = codes.len();
        let mut rest = run - 3;
        loop {
            codes.push((code, (rest & ((1 << bits) - 1)) as u8));
            rest >>= bits;
            if rest == 0 {
                break;
            }
            rest -= 1;
        }
        codes[start..].reverse();
    }
    let mut counts = [0u32; 18];
    codes.iter().for_each(|&(code, _)| counts[code as usize] += 1);
    let code_lengths = code_lengths(&counts, 5);
    const ORDER: [usize; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    const LENGTH_CODES: [(u32, u64); 6] = [(2, 0), (4, 7), (3, 3), (2, 2), (2, 1), (4, 15)];
    let skip = match ORDER.map(|i| code_lengths[i]) {
        [0, 0, 0, ..] => 3,
        [0, 0, ..] => 2,
        _ => 0,
    };
    let single = counts.iter().filter(|&&c| c > 0).count() == 1;
    let end = if single {
        18
    } else {
        ORDER.iter().rposition(|&i| code_lengths[i] != 0).map_or(0, |i| i + 1)
    };
    out.write(2, skip as u64);
    for &i in &ORDER[skip..end] {
        let (bits, code) = LENGTH_CODES[code_lengths[i] as usize];
        out.write(bits, code);
    }
    let symbols = assign_codes(&code_lengths);
    for (code, extra) in codes {
        if !single {
            let (value, len) = symbols[code as usize];
            out.write(u32::from(len), u64::from(value));
        }
        match code {
            16 => out.write(2, u64::from(extra)),
            17 => out.write(3, u64::from(extra)),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;
    use crate::entropy::Code;
    use crate::memory::Memory;

    /// Encodes and decodes lists of tokens and returns the number of bytes.
    fn round_trip(
        streams: &[Vec<Token>],
        contexts: usize,
        width: usize,
        settings: Settings,
    ) -> usize {
        let mut out = BitWriter::default();
        let mut coded = streams.to_vec();
        let encoder = Encoder::new(&mut coded, contexts, width, settings, &mut out);
        coded.iter().for_each(|tokens| encoder.write(tokens, &mut out));
        let data = out.finish();
        let mut br = BitReader::new(&data);
        let code = Code::parse(&mut br, contexts, &Memory::unlimited()).unwrap();
        for tokens in streams {
            let mut reader = code.reader(&mut br, width);
            for (i, token) in tokens.iter().enumerate() {
                assert_eq!(reader.read(&mut br, token.context()), token.value, "token {i}");
            }
            reader.finish().unwrap();
        }
        br.check().unwrap();
        data.len()
    }

    fn random(seed: &mut u32) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *seed
    }

    #[test]
    fn tokens_survive() {
        let mut seed = 1;
        for size in [0, 1, 2, 5, 300, 6000] {
            for contexts in [1, 3, 50] {
                for spread in [0, 2, 12, 31] {
                    let tokens: Vec<Token> = (0..size)
                        .map(|_| {
                            let context = random(&mut seed) as usize % contexts;
                            let shift = 32 - (random(&mut seed) % (spread + 1)).max(1);
                            Token::new(context, random(&mut seed) >> shift >> (context % 3))
                        })
                        .collect();
                    let halves = [tokens[..size / 2].to_vec(), tokens[size / 2..].to_vec()];
                    let best = Settings { configs: 99, ..Settings::SMALL };
                    for settings in [Settings::FAST, Settings::SMALL, best] {
                        round_trip(&halves, contexts, 0, settings);
                        round_trip(&halves[..1], contexts, 17, settings);
                    }
                }
            }
        }
    }

    #[test]
    fn extreme_values() {
        let values = [0, 1, u32::MAX, u32::MAX - 1, 1 << 31, (1 << 31) - 1];
        let tokens: Vec<Token> =
            (0..3000).map(|i| Token::new(i % 2, values[i * i % values.len()])).collect();
        round_trip(std::slice::from_ref(&tokens), 2, 0, Settings::FAST);
        round_trip(&[tokens], 2, 0, Settings { configs: 99, ..Settings::SMALL });
    }

    #[test]
    fn repetitions_are_found() {
        let mut seed = 5;
        let row: Vec<u32> = (0..500).map(|_| random(&mut seed) & 0xFFFF).collect();
        let tokens: Vec<Token> = (0..20 * 500).map(|i| Token::new(0, row[i % 500])).collect();
        assert!(round_trip(std::slice::from_ref(&tokens), 1, 0, Settings::SMALL) < 1200);
        assert!(round_trip(&[tokens], 1, 500, Settings::SMALL) < 1200);
        let zeros = vec![Token::new(0, 0); 100_000];
        assert!(round_trip(&[zeros], 1, 0, Settings::SMALL) < 10);
    }

    #[test]
    fn skewed_prefix_codes() {
        // Fibonacci numbers lead to the longest codes.
        let mut counts = vec![1u32, 1];
        for i in 2..30 {
            counts.push(counts[i - 1] + counts[i - 2]);
        }
        let lengths = code_lengths(&counts, 15);
        assert!(lengths.iter().all(|&l| (1..=15).contains(&l)));
        assert_eq!(lengths.iter().map(|&l| 1 << (15 - l)).sum::<u32>(), 1 << 15);
    }
}
