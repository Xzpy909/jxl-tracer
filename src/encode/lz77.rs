//! Replaces repeated sequences of numbers by references to earlier ones.

use super::bits::BitWriter;
use super::entropy::{Histogram, Token, DEFAULT_CONFIG};
use crate::bits::Dist;
use crate::entropy::{UintConfig, LZ77_WINDOW};
use crate::tables::SPECIAL_DISTANCES;
use std::collections::HashMap;

/// How lengths are split into symbols.
pub(super) const LENGTH_CONFIG: UintConfig = UintConfig::new(0, 0, 0);
const MIN_SYMBOL: u32 = 224;
const MIN_LENGTH: usize = 3;
const NONE: u32 = u32::MAX;

/// Parameters of the references in a stream.
pub(super) struct Lz77 {
    /// First symbol that stands for a length instead of a number.
    pub(super) min_symbol: u32,
}

impl Lz77 {
    pub(super) fn write(&self, out: &mut BitWriter) {
        out.u32(
            [Dist::Val(224), Dist::Val(512), Dist::Val(4096), Dist::Bits(15, 8)],
            self.min_symbol,
        );
        out.u32(
            [Dist::Val(3), Dist::Val(4), Dist::Bits(2, 5), Dist::Bits(8, 9)],
            MIN_LENGTH as u32,
        );
        // Everything of `LENGTH_CONFIG` is zero, and only the first number is not implied.
        out.write(4, u64::from(LENGTH_CONFIG.split_exponent));
    }
}

/// Counts how many values at the start of two lists are the same.
#[inline(always)]
fn common_length(a: &[u32], b: &[u32]) -> usize {
    const CHUNK: usize = 16;
    let chunks = a.chunks_exact(CHUNK).zip(b.chunks_exact(CHUNK));
    let start = CHUNK * chunks.take_while(|(a, b)| a == b).count();
    start + a[start..].iter().zip(&b[start..]).take_while(|(a, b)| a == b).count()
}

fn cheapest(bits: &[f32]) -> f32 {
    bits.iter().copied().fold(f32::INFINITY, f32::min)
}

/// Estimates of the bits needed for symbols.
struct Costs {
    symbols: usize,
    bits: Vec<f32>,
    lengths: [f32; 32],
    distances: Vec<f32>,
    cheapest_distance: f32,
}

impl Costs {
    /// Estimates from the statistics without any references.
    fn new(streams: &[Vec<Token>], contexts: usize) -> Self {
        const SYMBOLS: usize = 128;
        let mut counts = vec![0u32; contexts * SYMBOLS];
        for token in streams.iter().flatten() {
            counts[token.context() * SYMBOLS + DEFAULT_CONFIG.split(token.value).0 as usize] += 1;
        }
        let mut bits = vec![0.0f32; counts.len()];
        for (counts, bits) in counts.chunks_exact(SYMBOLS).zip(bits.chunks_exact_mut(SYMBOLS)) {
            let total: u32 = counts.iter().sum();
            for (&count, bits) in counts.iter().zip(bits) {
                if count > 0 {
                    *bits = (total as f32 / count as f32).log2();
                }
            }
        }
        // Without better knowledge, short distances and lengths are more likely.
        let lengths = std::array::from_fn(|i| 4.0 + i as f32 * 0.3);
        let distances = (0..128).map(|i| if i < 4 { 3.0 } else { 6.0 }).collect();
        Costs { symbols: SYMBOLS, bits, lengths, distances, cheapest_distance: 3.0 }
    }

    /// Improves the estimates for references by those that were used.
    fn learn(&mut self, streams: &[Vec<Token>], contexts: usize) {
        let (mut lengths, mut distances) = (Histogram::default(), Histogram::default());
        let mut total = 0u32;
        for tokens in streams {
            for (i, token) in tokens.iter().enumerate() {
                if token.context() == contexts {
                    distances.add(DEFAULT_CONFIG.split(token.value).0, 1);
                    lengths.add(LENGTH_CONFIG.split(tokens[i - 1].value).0, 1);
                }
                total += 1;
            }
        }
        // How rare references are as such
        let rarity = (total as f32 / lengths.total.max(1) as f32).log2();
        let bits = |histogram: &Histogram, i: usize| {
            let count = histogram.counts.get(i).copied().unwrap_or(0) as f32;
            ((histogram.total as f32 + 16.0) / (count + 0.25)).log2()
        };
        self.lengths = std::array::from_fn(|i| rarity + bits(&lengths, i));
        self.distances = (0..128).map(|i| bits(&distances, i)).collect();
        self.cheapest_distance = cheapest(&self.distances);
    }

    fn token(&self, token: Token) -> f32 {
        let (symbol, bits, _) = DEFAULT_CONFIG.split(token.value);
        self.bits[token.context() * self.symbols + symbol as usize] + bits as f32
    }

    fn length(&self, length: usize) -> f32 {
        let (symbol, bits, _) = LENGTH_CONFIG.split((length - MIN_LENGTH) as u32);
        self.lengths[symbol as usize] + bits as f32
    }

    fn distance(&self, distance: u32) -> f32 {
        let (symbol, bits, _) = DEFAULT_CONFIG.split(distance);
        self.distances[symbol as usize] + bits as f32
    }
}

/// Finds the numbers that stand for distances.
struct Distances {
    special: HashMap<usize, u32>,
    offset: usize,
    /// The most common distances: to the left and the rows above.
    favourites: Vec<usize>,
}

impl Distances {
    fn new(width: usize) -> Self {
        let mut special = HashMap::new();
        if width == 0 {
            return Distances { special, offset: 0, favourites: vec![1] };
        }
        let distance =
            |&(dx, dy): &(i8, i8)| (i64::from(dx) + width as i64 * i64::from(dy)).max(1) as usize;
        for (i, entry) in SPECIAL_DISTANCES.iter().enumerate() {
            special.entry(distance(entry)).or_insert(i as u32);
        }
        let mut favourites: Vec<usize> = SPECIAL_DISTANCES[..8].iter().map(distance).collect();
        favourites.dedup();
        Distances { special, offset: SPECIAL_DISTANCES.len(), favourites }
    }

    fn code(&self, distance: usize) -> u32 {
        match self.special.get(&distance) {
            Some(&code) => code,
            None => (distance - 1 + self.offset) as u32,
        }
    }
}

#[derive(Clone, Copy)]
struct Match {
    length: usize,
    distance: u32,
    saving: f32,
}

struct Finder {
    values: Vec<u32>,
    /// Bits needed for all tokens before an index
    sums: Vec<f64>,
    /// Where a repetition that starts at an index has to end at least to be worth it
    ends: Vec<u32>,
    heads: Vec<u32>,
    previous: Vec<u32>,
    chain: usize,
    /// How many tokens a repetition needs to be found, except at common distances
    hashed: usize,
    hash_bits: u32,
    /// Distances of recent long repetitions and where they end, so that those that are not worth
    /// it do not get compared again and again
    known: [(u32, u32); 64],
}

impl Finder {
    fn hash(&self, i: usize) -> usize {
        let mut hash = 0u32;
        for value in &self.values[i..i + self.hashed] {
            hash = (hash.rotate_left(5) ^ value).wrapping_mul(0x9E37_79B1);
        }
        (hash >> (32 - self.hash_bits)) as usize
    }

    fn insert(&mut self, i: usize) {
        if i + self.hashed <= self.values.len() {
            let hash = self.hash(i);
            self.previous[i] = std::mem::replace(&mut self.heads[hash], i as u32);
        }
    }

    fn find(&mut self, i: usize, costs: &Costs, distances: &Distances) -> Option<Match> {
        let values = &self.values[..];
        let end = *self.ends.get(i)? as usize;
        // Tokens that take next to no space are not worth the time.
        if end > values.len().min(i + 1024) || i + MIN_LENGTH > values.len() {
            return None;
        }
        let searched = i + self.hashed <= values.len();
        let mut candidate = if searched { self.heads[self.hash(i)] } else { NONE };
        let known = &mut self.known;
        let sums = &self.sums;
        let mut best: Option<Match> = None;
        let mut check = |distance: usize| {
            // Nearer ones come first, so only longer matches are interesting.
            let end = end.max(i + best.map_or(0, |m| m.length) + 1);
            if end > values.len() || values[end - 1 - distance] != values[end - 1] {
                return;
            }
            let slot = &mut known[(distance ^ distance >> 5 ^ distance >> 9) % 64];
            let length = if slot.0 as usize == distance && slot.1 as usize > i {
                slot.1 as usize - i
            } else {
                common_length(&values[i - distance..], &values[i..])
            };
            if length > 32 {
                *slot = (distance as u32, (i + length) as u32);
            }
            if length < MIN_LENGTH || i + length < end {
                return;
            }
            let least = best.map_or(0.0, |m| m.saving);
            let saving = (sums[i + length] - sums[i]) as f32 - costs.length(length);
            // Finding the code of a distance takes time.
            if saving - costs.cheapest_distance <= least {
                return;
            }
            let code = distances.code(distance);
            let saving = saving - costs.distance(code);
            if saving > least {
                best = Some(Match { length, distance: code, saving });
            }
        };
        for &distance in &distances.favourites {
            if distance <= i.min(LZ77_WINDOW) {
                check(distance);
            }
        }
        for _ in 0..self.chain {
            if candidate == NONE || i - candidate as usize > LZ77_WINDOW {
                break;
            }
            check(i - candidate as usize);
            candidate = self.previous[candidate as usize];
        }
        best
    }
}

/// Replaces repetitions in one stream. Returns the new tokens and the bits saved.
fn replace(
    tokens: &[Token],
    contexts: usize,
    costs: &Costs,
    distances: &Distances,
    chain: usize,
) -> (Vec<Token>, f64) {
    let mut sums = Vec::with_capacity(tokens.len() + 1);
    let mut sum = 0.0;
    sums.push(0.0);
    for &token in tokens {
        sum += f64::from(costs.token(token));
        sums.push(sum);
    }
    // The cost of the cheapest reference
    let least = f64::from(cheapest(&costs.lengths) + costs.cheapest_distance);
    let mut end = 0;
    let ends = (0..tokens.len())
        .map(|i| {
            while end <= i || (end <= tokens.len() && sums[end] - sums[i] <= least) {
                end += 1;
            }
            end as u32
        })
        .collect();
    let hash_bits = tokens.len().max(1 << 10).ilog2().min(18);
    let mut finder = Finder {
        values: tokens.iter().map(|token| token.value).collect(),
        sums,
        ends,
        heads: vec![NONE; 1 << hash_bits],
        hashed: if tokens.len() < 1 << 13 { MIN_LENGTH } else { 6 },
        hash_bits,
        previous: vec![NONE; tokens.len()],
        chain,
        known: [(0, 0); 64],
    };
    let mut out = Vec::with_capacity(tokens.len());
    let mut saved = 0.0;
    let mut i = 0;
    let mut pending: Option<Match> = None;
    while i < tokens.len() {
        let current = match pending.take() {
            Some(found) => Some(found),
            None => finder.find(i, costs, distances),
        };
        finder.insert(i);
        let Some(current) = current else {
            out.push(tokens[i]);
            i += 1;
            continue;
        };
        // Starting one number later can be better.
        if current.length < 64 {
            if let Some(next) = finder.find(i + 1, costs, distances) {
                if next.saving > current.saving {
                    out.push(tokens[i]);
                    i += 1;
                    pending = Some(next);
                    continue;
                }
            }
        }
        let length = (current.length - MIN_LENGTH) as u32;
        out.push(Token::length(tokens[i].context(), length));
        out.push(Token::new(contexts, current.distance));
        saved += f64::from(current.saving);
        // Long repetitions would only fill the chains with equal entries.
        let step = if current.length > 1024 { 16 } else { 1 };
        for k in (i + 1..i + current.length).step_by(step) {
            finder.insert(k);
        }
        i += current.length;
    }
    (out, saved)
}

/// Replaces repetitions if that saves a noticeable amount of space.
pub(super) fn apply(
    streams: &mut [Vec<Token>],
    contexts: usize,
    width: usize,
    chain: usize,
    thorough: bool,
) -> Option<Lz77> {
    let total: usize = streams.iter().map(Vec::len).sum();
    if total < 2 * MIN_LENGTH {
        return None;
    }
    let distances = Distances::new(width);
    let mut costs = Costs::new(streams, contexts);
    let all: f64 = streams.iter().flatten().map(|&token| f64::from(costs.token(token))).sum();
    // Looking at a few parts is enough to recognise long data without repetitions.
    const PART: usize = 1 << 15;
    if total > 16 * PART {
        let (mut saved, mut bits) = (0.0, 0.0);
        for tokens in streams.iter() {
            for part in tokens.chunks(PART).step_by(total / (8 * PART)) {
                saved += replace(part, contexts, &costs, &distances, chain).1;
                bits += part.iter().map(|&token| f64::from(costs.token(token))).sum::<f64>();
            }
        }
        if saved < bits * 0.015 {
            return None;
        }
    }
    let mut result = None;
    for _ in 0..if thorough { 2 } else { 1 } {
        let mut saved = 0.0;
        let replaced: Vec<Vec<Token>> = streams
            .iter()
            .map(|tokens| {
                let (tokens, bits) = replace(tokens, contexts, &costs, &distances, chain);
                saved += bits;
                tokens
            })
            .collect();
        // Decoding is slower, and the larger alphabet takes space too.
        if saved < 40.0 + all * 0.02 {
            break;
        }
        costs.learn(&replaced, contexts);
        result = Some(replaced);
    }
    for (tokens, replaced) in streams.iter_mut().zip(result?) {
        *tokens = replaced;
    }
    Some(Lz77 { min_symbol: MIN_SYMBOL })
}
