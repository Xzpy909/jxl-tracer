//! Learns prediction trees from samples of the channels.

use crate::encode::bits::{pack_signed, BitWriter};
use crate::encode::entropy::{self, Token, DEFAULT_CONFIG};
use crate::modular::TREE_CONTEXTS;
use std::sync::OnceLock;

/// Largest number of ranges that the values of a property are divided into.
const MAX_BUCKETS: usize = 96;
/// Entries of the table that finds equal samples; a power of two.
const CACHE_SIZE: usize = 1 << 16;
const MAX_DEPTH: usize = 64;

/// What the learning of a tree can choose from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Choices<'a> {
    pub(crate) predictors: &'a [u8],
    /// Properties that nodes can look at, the most useful ones first.
    pub(crate) properties: &'a [u16],
    /// Bits that a split has to save.
    pub(crate) threshold: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Node {
    /// Goes to `greater` if the property is larger than `value`, else to `other`.
    Split { property: u16, value: i32, greater: u32, other: u32 },
    Leaf { context: u32, predictor: u8 },
}

/// A prediction tree; nodes are in the order in which they get written.
#[derive(Clone, Debug)]
pub(crate) struct Tree {
    pub(crate) nodes: Vec<Node>,
    pub(crate) contexts: usize,
}

/// A tree under construction, with children in any order.
#[derive(Clone, Debug)]
pub(crate) enum Branch {
    Split { property: u16, value: i32, greater: Box<Branch>, other: Box<Branch> },
    Leaf { predictor: u8 },
}

impl Branch {
    pub(crate) fn split(property: u16, value: i32, greater: Branch, other: Branch) -> Self {
        Branch::Split { property, value, greater: Box::new(greater), other: Box::new(other) }
    }

    /// A tree that divides the values of a property at each of the sorted `values`.
    pub(crate) fn ranges(property: u16, values: &[i32], predictor: u8) -> Self {
        if values.is_empty() {
            return Branch::Leaf { predictor };
        }
        let (low, high) = values.split_at(values.len() / 2);
        let greater = Self::ranges(property, &high[1..], predictor);
        Self::split(property, high[0], greater, Self::ranges(property, low, predictor))
    }
}

impl Tree {
    pub(crate) fn new(root: &Branch) -> Self {
        let mut queue = vec![root];
        let mut nodes = Vec::new();
        let mut contexts = 0;
        let mut i = 0;
        while i < queue.len() {
            nodes.push(match queue[i] {
                Branch::Split { property, value, greater, other } => {
                    let next = queue.len() as u32;
                    queue.extend([&**greater, &**other]);
                    let (property, value) = (*property, *value);
                    Node::Split { property, value, greater: next, other: next + 1 }
                }
                Branch::Leaf { predictor } => {
                    contexts += 1;
                    Node::Leaf { context: contexts - 1, predictor: *predictor }
                }
            });
            i += 1;
        }
        Tree { nodes, contexts: contexts as usize }
    }

    pub(crate) fn write(&self, out: &mut BitWriter) {
        let mut tokens = Vec::with_capacity(self.nodes.len() * 3);
        for node in &self.nodes {
            match *node {
                Node::Split { property, value, .. } => {
                    tokens.push(Token::new(1, u32::from(property) + 1));
                    tokens.push(Token::new(0, pack_signed(value)));
                }
                Node::Leaf { predictor, .. } => {
                    tokens.push(Token::new(1, 0));
                    tokens.push(Token::new(2, u32::from(predictor)));
                    // Neither an offset nor a multiplier
                    tokens.extend([3, 4, 5].map(|context| Token::new(context, 0)));
                }
            }
        }
        let settings = entropy::Settings { lz77_chain: 0, ..entropy::Settings::SMALL };
        entropy::write_stream(tokens, TREE_CONTEXTS, 0, settings, out);
    }

    /// Finds the context and the predictor for a sample.
    #[inline(always)]
    pub(crate) fn find(&self, properties: &[i32]) -> (u32, u8) {
        let mut index = 0;
        loop {
            match self.nodes[index as usize] {
                Node::Split { property, value, greater, other } => {
                    let larger = properties[usize::from(property)] > value;
                    index = if larger { greater } else { other };
                }
                Node::Leaf { context, predictor } => return (context, predictor),
            }
        }
    }
}

/// Divides the values of a property into ranges.
struct Buckets {
    /// Values above the n-th of these are in a range after the n-th.
    limits: Vec<i32>,
    small: Vec<u8>,
}

impl Buckets {
    const SMALL: i32 = 512;

    fn new(mut values: Vec<i32>) -> Self {
        values.sort_unstable();
        let total = values.len();
        let distinct = values.windows(2).filter(|w| w[0] != w[1]).count() + 1;
        let mut limits = Vec::new();
        let mut used = 0;
        for (i, pair) in values.windows(2).enumerate() {
            if pair[0] == pair[1] {
                continue;
            }
            // Everything gets a range of its own if possible, else ranges have equal size.
            let step = (total - used) / (MAX_BUCKETS - limits.len()).max(1);
            if distinct <= MAX_BUCKETS || i + 1 - used >= step {
                limits.push(pair[0]);
                used = i + 1;
                if limits.len() == MAX_BUCKETS - 1 {
                    break;
                }
            }
        }
        let find = |value: i32| limits.partition_point(|&limit| limit < value) as u8;
        let small = (-Self::SMALL..Self::SMALL).map(find).collect();
        Buckets { limits, small }
    }

    #[inline(always)]
    fn find(&self, value: i32) -> u8 {
        match self.small.get(value.wrapping_add(Self::SMALL) as u32 as usize) {
            Some(&bucket) => bucket,
            None => self.limits.partition_point(|&limit| limit < value) as u8,
        }
    }
}

/// Samples that a tree is learned from. Each is stored as the ranges of its properties and the
/// symbols for each predictor.
pub(crate) struct Samples<'a> {
    choices: Choices<'a>,
    buckets: Vec<Buckets>,
    rows: Vec<u8>,
    counts: Vec<u32>,
    row: Vec<u8>,
    cache: Vec<u32>,
}

impl<'a> Samples<'a> {
    /// `examples` has a few lists of properties that show which values are common.
    pub(crate) fn new(choices: Choices<'a>, examples: &[i32], stride: usize) -> Self {
        let values = |property: u16| {
            examples.chunks_exact(stride).map(|list| list[usize::from(property)]).collect()
        };
        let buckets: Vec<Buckets> =
            choices.properties.iter().map(|&property| Buckets::new(values(property))).collect();
        Samples {
            choices,
            row: vec![0; buckets.len() + choices.predictors.len()],
            buckets,
            rows: Vec::new(),
            counts: Vec::new(),
            cache: vec![u32::MAX; CACHE_SIZE],
        }
    }

    /// Adds a sample. `residual` tells the difference to each prediction.
    #[inline(always)]
    pub(crate) fn add(&mut self, properties: &[i32], residual: impl Fn(u8) -> i32) {
        let (ranges, symbols) = self.row.split_at_mut(self.buckets.len());
        for ((out, buckets), &property) in
            ranges.iter_mut().zip(&self.buckets).zip(self.choices.properties)
        {
            *out = buckets.find(properties[usize::from(property)]);
        }
        for (out, &predictor) in symbols.iter_mut().zip(self.choices.predictors) {
            *out = DEFAULT_CONFIG.split(pack_signed(residual(predictor))).0 as u8;
        }
        // Flat areas give many equal samples; most of them can be found again quickly.
        let mut hash = 0u64;
        for chunk in self.row.chunks(8) {
            let mut bytes = [0; 8];
            bytes[..chunk.len()].copy_from_slice(chunk);
            hash = (hash ^ u64::from_le_bytes(bytes)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            hash ^= hash >> 32;
        }
        let entry = &mut self.cache[hash as usize % CACHE_SIZE];
        let size = self.row.len();
        let known = *entry as usize;
        if known < self.counts.len() && self.rows[known * size..][..size] == self.row[..] {
            self.counts[known] += 1;
            return;
        }
        *entry = self.counts.len() as u32;
        self.rows.extend_from_slice(&self.row);
        self.counts.push(1);
    }

    /// Learns a tree. `fraction` tells how much of the data the samples are.
    pub(crate) fn learn(mut self, fraction: f32) -> Branch {
        self.cache = Vec::new();
        let threshold = f64::from(self.choices.threshold * (0.1 + 0.9 * fraction));
        let properties = self.buckets.len();
        let used = self.rows.chunks_exact(self.row.len()).flat_map(|row| &row[properties..]);
        let symbols = used.max().map_or(0, |&s| usize::from(s) + 1);
        let cells = properties * MAX_BUCKETS * self.choices.predictors.len() * symbols;
        let change = 800.0 / (100.0 + threshold);
        let mut learner = Learner { tables: vec![0; cells], symbols, threshold, change };
        let mut rows = std::mem::take(&mut self.rows);
        let mut counts = std::mem::take(&mut self.counts);
        learner.branch(&self, &mut rows, &mut counts, None, 0)
    }
}

/// `n log2 n`, with enough precision for long sums
#[inline(always)]
fn n_log_n(n: u32) -> f64 {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    let value = |n: u32| f64::from(n) * f64::from(n.max(1)).log2();
    match TABLE.get_or_init(|| (0..4096).map(value).collect()).get(n as usize) {
        Some(&value) => value,
        None => value(n),
    }
}

/// Bits that follow a symbol.
fn extra_bits(symbol: usize) -> u32 {
    if symbol < 16 {
        0
    } else {
        2 + (symbol as u32 - 16) / 4
    }
}

struct Learner {
    /// Number of samples for each property, range, predictor and symbol.
    tables: Vec<u32>,
    symbols: usize,
    threshold: f64,
    /// Bits a split into different predictors has to save on top
    change: f64,
}

struct Split {
    saving: f64,
    property: usize,
    range: u8,
    predictors: [usize; 2],
}

/// Statistics of a part of the samples for one predictor.
#[derive(Clone, Default)]
struct Part {
    counts: Vec<u32>,
    total: u32,
    /// Sum of `n_log_n` of the counts
    sum: f64,
    extra: u64,
}

impl Part {
    fn bits(&self) -> f64 {
        n_log_n(self.total) - self.sum + self.extra as f64
    }

    #[inline(always)]
    fn change(&mut self, symbol: usize, new: u32) {
        let count = &mut self.counts[symbol];
        self.sum += n_log_n(new) - n_log_n(*count);
        let extra = u64::from(extra_bits(symbol));
        self.extra = self.extra + extra * u64::from(new) - extra * u64::from(*count);
        self.total = self.total + new - *count;
        *count = new;
    }
}

impl Learner {
    fn branch(
        &mut self,
        samples: &Samples,
        rows: &mut [u8],
        counts: &mut [u32],
        predictor: Option<usize>,
        depth: usize,
    ) -> Branch {
        let Samples { choices, buckets, .. } = samples;
        let size = samples.row.len();
        let predictors = choices.predictors.len();
        let mut whole = vec![Part { counts: vec![0; self.symbols], ..Part::default() }; predictors];
        for (row, &count) in rows.chunks_exact(size).zip(&*counts) {
            for (part, &symbol) in whole.iter_mut().zip(&row[buckets.len()..]) {
                part.counts[usize::from(symbol)] += count;
            }
        }
        for part in &mut whole {
            let counts = std::mem::replace(&mut part.counts, vec![0; self.symbols]);
            for (symbol, count) in counts.into_iter().enumerate().filter(|c| c.1 > 0) {
                part.change(symbol, count);
            }
        }
        // The node's predictor was chosen by its parent.
        let predictor = predictor.unwrap_or_else(|| {
            let bits = |&k: &usize| whole[k].bits();
            (0..predictors).min_by(|a, b| bits(a).total_cmp(&bits(b))).unwrap_or(0)
        });
        let bits = whole[predictor].bits();
        let leaf = Branch::Leaf { predictor: choices.predictors[predictor] };
        if bits <= self.threshold || depth >= MAX_DEPTH || counts.len() < 2 {
            return leaf;
        }
        let Some(split) = self.best_split(samples, rows, counts, &whole, predictor, bits) else {
            return leaf;
        };

        // Move the samples with larger values to the end.
        let (mut low, mut high) = (0, counts.len());
        while low < high {
            if rows[low * size + split.property] <= split.range {
                low += 1;
            } else {
                high -= 1;
                if low != high {
                    counts.swap(low, high);
                    let (head, tail) = rows.split_at_mut(high * size);
                    head[low * size..][..size].swap_with_slice(&mut tail[..size]);
                }
            }
        }
        let (low_rows, high_rows) = rows.split_at_mut(low * size);
        let (low_counts, high_counts) = counts.split_at_mut(low);
        let [a, b] = split.predictors;
        let other = self.branch(samples, low_rows, low_counts, Some(a), depth + 1);
        let greater = self.branch(samples, high_rows, high_counts, Some(b), depth + 1);
        let value = buckets[split.property].limits[usize::from(split.range)];
        Branch::split(choices.properties[split.property], value, greater, other)
    }

    fn best_split(
        &mut self,
        samples: &Samples,
        rows: &[u8],
        counts: &[u32],
        whole: &[Part],
        predictor: usize,
        bits: f64,
    ) -> Option<Split> {
        let properties = samples.buckets.len();
        let predictors = whole.len();
        let step = self.symbols * predictors;
        self.tables.fill(0);
        let mut used = vec![[false; MAX_BUCKETS]; properties];
        for (row, &count) in rows.chunks_exact(samples.row.len()).zip(counts) {
            let (ranges, symbols) = row.split_at(properties);
            let tables = self.tables.chunks_exact_mut(step * MAX_BUCKETS);
            for ((&range, table), used) in ranges.iter().zip(tables).zip(&mut used) {
                let range = usize::from(range);
                used[range] = true;
                let table = &mut table[range * step..][..step];
                for (&symbol, table) in symbols.iter().zip(table.chunks_exact_mut(self.symbols)) {
                    table[usize::from(symbol)] += count;
                }
            }
        }
        let mut best: Option<Split> = None;
        let mut low = whole.to_vec();
        let mut high = whole.to_vec();
        for (property, used) in used.iter().enumerate() {
            let Some(last) = used.iter().rposition(|&u| u) else { continue };
            for (low, (high, whole)) in low.iter_mut().zip(high.iter_mut().zip(whole)) {
                low.counts.fill(0);
                *low = Part { counts: std::mem::take(&mut low.counts), ..Part::default() };
                high.clone_from(whole);
            }
            for range in (0..last).filter(|&range| used[range]) {
                let table = &self.tables[(property * MAX_BUCKETS + range) * step..][..step];
                let mut choice = [(f64::INFINITY, 0); 2];
                for (k, table) in table.chunks_exact(self.symbols).enumerate() {
                    for (symbol, &count) in table.iter().enumerate() {
                        if count > 0 {
                            let sum = low[k].counts[symbol] + count;
                            low[k].change(symbol, sum);
                            high[k].change(symbol, whole[k].counts[symbol] - sum);
                        }
                    }
                    let penalty = if k == predictor { 0.0 } else { self.change };
                    for (choice, part) in choice.iter_mut().zip([&low[k], &high[k]]) {
                        let bits = part.bits() + penalty;
                        if bits < choice.0 {
                            *choice = (bits, k);
                        }
                    }
                }
                let saving = bits - choice[0].0 - choice[1].0;
                if saving > best.as_ref().map_or(self.threshold, |b| b.saving) {
                    let predictors = [choice[0].1, choice[1].1];
                    best = Some(Split { saving, property, range: range as u8, predictors });
                }
            }
        }
        best
    }
}
