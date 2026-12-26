//! Entropy decoding: ANS and prefix codes, hybrid integers, LZ77 and context maps.

use crate::bits::{ceil_log2, BitReader, Dist};
use crate::error::{invalid, Error, Result};
use crate::memory::{Buffer, Charge, Memory};
use crate::tables::SPECIAL_DISTANCES;

pub(crate) const ANS_LOG_TAB_SIZE: u32 = 12;
pub(crate) const ANS_TAB_SIZE: u32 = 1 << ANS_LOG_TAB_SIZE;
pub(crate) const ANS_FINAL_STATE: u32 = 0x13_0000;
pub(crate) const PREFIX_MAX_BITS: usize = 15;
const HUFFMAN_ROOT_BITS: u32 = 8;
pub(crate) const LZ77_WINDOW: usize = 1 << 20;
const MAX_CLUSTERS: u32 = 256;

/// How a token expands to an integer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct UintConfig {
    pub(crate) split_exponent: u32,
    pub(crate) msb: u32,
    pub(crate) lsb: u32,
}

impl UintConfig {
    fn parse(br: &mut BitReader, log_alpha: u32) -> Result<Self> {
        let split_exponent = br.read(ceil_log2(log_alpha as usize + 1));
        let (mut msb, mut lsb) = (0, 0);
        if split_exponent != log_alpha {
            msb = br.read(ceil_log2(split_exponent as usize + 1));
            if msb > split_exponent {
                return invalid("integer coding parameters");
            }
            lsb = br.read(ceil_log2((split_exponent - msb) as usize + 1));
        }
        if split_exponent > log_alpha || msb + lsb > split_exponent {
            return invalid("integer coding parameters");
        }
        Ok(UintConfig { split_exponent, msb, lsb })
    }

    /// Reads the extra bits of `token`. At most 31 bits must be available.
    #[inline(always)]
    fn expand(self, token: u32, br: &mut BitReader) -> u32 {
        let split = 1u32 << self.split_exponent;
        if token < split {
            return token;
        }
        let in_token = self.msb + self.lsb;
        let bits = (self.split_exponent - in_token + ((token - split) >> in_token)) & 31;
        let low = token & ((1 << self.lsb) - 1);
        let high = (1 << self.msb) | ((token >> self.lsb) & ((1 << self.msb) - 1));
        let extra = br.peek(bits);
        br.consume(bits);
        ((((u64::from(high) << bits) | u64::from(extra)) << self.lsb) | u64::from(low)) as u32
    }
}

/// Entry of an alias table; `freq1`, `offset1` and `right` apply above `cutoff`.
#[derive(Clone, Copy, Default)]
pub(crate) struct AliasEntry {
    cutoff: u16,
    freq0: u16,
    freq1: u16,
    offset1: u16,
    right: u8,
}

impl AliasEntry {
    /// Looks up a position in the table. Returns the symbol, its frequency, and the offset that
    /// has to be added to `pos` to number the positions of the symbol.
    #[inline(always)]
    pub(crate) fn get(&self, index: u32, pos: u32) -> (u32, u16, u32) {
        if pos >= u32::from(self.cutoff) {
            (u32::from(self.right), self.freq1, u32::from(self.offset1))
        } else {
            (index, self.freq0, 0)
        }
    }
}

/// Two level lookup table of a prefix code.
#[derive(Clone, Default)]
struct Huffman {
    /// `(bits, value)`. In the root, `bits` above the root size point to a second table
    /// that starts at `value`.
    table: Vec<(u8, u16)>,
}

impl Huffman {
    fn single(value: u16) -> Self {
        Huffman { table: vec![(0, value); 1 << HUFFMAN_ROOT_BITS] }
    }

    /// Builds the table. The lengths must describe a complete code.
    fn from_lengths(lengths: &[u8]) -> Self {
        let mut sorted: Vec<u16> = (0..lengths.len() as u32)
            .filter(|&s| lengths[s as usize] != 0)
            .map(|s| s as u16)
            .collect();
        sorted.sort_by_key(|&s| lengths[s as usize]);
        if let [only] = sorted[..] {
            return Huffman::single(only);
        }
        let root = HUFFMAN_ROOT_BITS;
        let mut codes = Vec::with_capacity(sorted.len());
        let mut code = 0u32;
        let mut previous = 0u32;
        let mut sub_bits = [0u32; 1 << HUFFMAN_ROOT_BITS];
        for &symbol in &sorted {
            let len = u32::from(lengths[symbol as usize]);
            code <<= len - previous;
            previous = len;
            let reversed = (code << (32 - len)).reverse_bits();
            code += 1;
            codes.push((reversed, len, symbol));
            if len > root {
                let slot = &mut sub_bits[(reversed & ((1 << root) - 1)) as usize];
                *slot = (*slot).max(len - root);
            }
        }
        let second: usize = sub_bits.iter().filter(|&&bits| bits > 0).map(|bits| 1 << bits).sum();
        let mut table = Vec::with_capacity((1 << root) + second);
        table.resize(1 << root, (0u8, 0u16));
        for (slot, &bits) in sub_bits.iter().enumerate() {
            if bits > 0 {
                table[slot] = ((root + bits) as u8, table.len() as u16);
                table.resize(table.len() + (1 << bits), (0, 0));
            }
        }
        for (reversed, len, symbol) in codes {
            let (base, start, size, entry_bits, step) = if len <= root {
                (0, reversed, 1u32 << root, len, 1u32 << len)
            } else {
                let slot = (reversed & ((1 << root) - 1)) as usize;
                let (bits, base) = table[slot];
                let len = len - root;
                (base as usize, reversed >> root, 1 << (u32::from(bits) - root), len, 1 << len)
            };
            let mut i = start;
            while i < size {
                table[base + i as usize] = (entry_bits as u8, symbol);
                i += step;
            }
        }
        Huffman { table }
    }

    #[inline(always)]
    fn read(&self, br: &mut BitReader) -> u32 {
        let (bits, value) = self.table[br.peek(HUFFMAN_ROOT_BITS) as usize];
        let bits = u32::from(bits);
        if bits <= HUFFMAN_ROOT_BITS {
            br.consume(bits);
            return u32::from(value);
        }
        br.consume(HUFFMAN_ROOT_BITS);
        let index = br.peek(bits - HUFFMAN_ROOT_BITS);
        let (bits, value) = self.table[value as usize + index as usize];
        br.consume(u32::from(bits));
        u32::from(value)
    }

    fn parse(br: &mut BitReader, alphabet: usize) -> Result<Self> {
        let skip = br.read(2);
        if skip == 1 {
            return Self::parse_simple(br, alphabet);
        }
        const ORDER: [usize; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        const CODE: [(u32, u8); 16] = [
            (2, 0),
            (2, 4),
            (2, 3),
            (3, 2),
            (2, 0),
            (2, 4),
            (2, 3),
            (4, 1),
            (2, 0),
            (2, 4),
            (2, 3),
            (3, 2),
            (2, 0),
            (2, 4),
            (2, 3),
            (4, 5),
        ];
        let mut code_lengths = [0u8; 18];
        let mut space = 32i32;
        let mut count = 0;
        for &index in &ORDER[skip as usize..] {
            if space <= 0 {
                break;
            }
            br.refill();
            let (bits, value) = CODE[br.peek(4) as usize];
            br.consume(bits);
            code_lengths[index] = value;
            if value != 0 {
                space -= 32 >> value;
                count += 1;
            }
        }
        if count != 1 && space != 0 {
            return invalid("prefix code lengths");
        }
        let length_code = Huffman::from_lengths(&code_lengths);
        let mut lengths = vec![0u8; alphabet];
        let mut symbol = 0;
        let mut previous = 8u8;
        let mut repeat = 0usize;
        let mut repeat_len = 0u8;
        let mut space = 32768i64;
        while symbol < alphabet && space > 0 {
            br.refill();
            let len = length_code.read(br) as u8;
            if len < 16 {
                repeat = 0;
                lengths[symbol] = len;
                symbol += 1;
                if len != 0 {
                    previous = len;
                    space -= 32768 >> len;
                }
                continue;
            }
            let extra = u32::from(len) - 14;
            let new_len = if len == 16 { previous } else { 0 };
            if repeat_len != new_len {
                repeat = 0;
                repeat_len = new_len;
            }
            let old = repeat;
            if repeat > 0 {
                repeat = (repeat - 2) << extra;
            }
            repeat += br.read(extra) as usize + 3;
            let delta = repeat - old;
            if delta > alphabet - symbol {
                return invalid("prefix code lengths");
            }
            lengths[symbol..symbol + delta].fill(repeat_len);
            symbol += delta;
            if repeat_len != 0 {
                space -= (delta as i64) << (15 - repeat_len);
            }
        }
        if space != 0 {
            return invalid("prefix code lengths");
        }
        Ok(Huffman::from_lengths(&lengths))
    }

    fn parse_simple(br: &mut BitReader, alphabet: usize) -> Result<Self> {
        let bits = ceil_log2(alphabet);
        let count = br.read(2) as usize + 1;
        let mut symbols = [0u16; 4];
        for i in 0..count {
            let symbol = br.read(bits);
            if symbol as usize >= alphabet || symbols[..i].contains(&(symbol as u16)) {
                return invalid("prefix code symbols");
            }
            symbols[i] = symbol as u16;
        }
        let lengths: &[u8] = match count {
            1 => return Ok(Huffman::single(symbols[0])),
            2 => &[1, 1],
            3 => &[1, 2, 2],
            _ if br.bool() => &[1, 2, 3, 3],
            _ => &[2, 2, 2, 2],
        };
        // Symbols of equal length are ordered by value, which `from_lengths` takes care of.
        let mut all = vec![0u8; alphabet];
        for (&symbol, &len) in symbols.iter().zip(lengths) {
            all[symbol as usize] = len;
        }
        Ok(Huffman::from_lengths(&all))
    }
}

struct Lz77 {
    min_symbol: u32,
    min_length: u32,
    length_config: UintConfig,
    /// Cluster used for distances.
    distance_cluster: u8,
}

/// The codes of one entropy coded stream.
pub(crate) struct Code {
    context_map: Buffer<u8>,
    configs: Vec<UintConfig>,
    lz77: Option<Lz77>,
    /// Prefix codes; empty when ANS is used.
    huffman: Vec<Huffman>,
    alias: Vec<AliasEntry>,
    log_alpha: u32,
    memory: Memory,
    /// Accounts for the tables.
    _charge: Charge,
}

fn var_len(br: &mut BitReader, bits: u32) -> u32 {
    if !br.bool() {
        return 0;
    }
    let n = br.read(bits);
    br.read(n) + (1 << n)
}

impl Code {
    pub(crate) fn parse(br: &mut BitReader, contexts: usize, memory: &Memory) -> Result<Self> {
        Self::parse_nested(br, contexts, true, memory)
    }

    fn parse_nested(
        br: &mut BitReader,
        mut contexts: usize,
        allow_lz77: bool,
        memory: &Memory,
    ) -> Result<Self> {
        let mut lz77 = None;
        if br.bool() {
            if !allow_lz77 {
                return invalid("LZ77 in a short context map");
            }
            let min_symbol =
                br.u32([Dist::Val(224), Dist::Val(512), Dist::Val(4096), Dist::Bits(15, 8)]);
            let min_length =
                br.u32([Dist::Val(3), Dist::Val(4), Dist::Bits(2, 5), Dist::Bits(8, 9)]);
            let length_config = UintConfig::parse(br, 8)?;
            contexts += 1;
            lz77 = Some(Lz77 { min_symbol, min_length, length_config, distance_cluster: 0 });
        }
        let (context_map, clusters) = if contexts > 1 {
            parse_context_map(br, contexts, memory)?
        } else {
            (memory.zeros(1)?, 1)
        };
        if let Some(lz77) = &mut lz77 {
            lz77.distance_cluster = context_map[contexts - 1];
        }
        let prefix = br.bool();
        let log_alpha = if prefix { PREFIX_MAX_BITS as u32 } else { br.read(2) + 5 };
        let configs =
            (0..clusters).map(|_| UintConfig::parse(br, log_alpha)).collect::<Result<Vec<_>>>()?;
        let mut huffman = Vec::new();
        let mut alias = Vec::new();
        let mut charge = memory.charge(0)?;
        if prefix {
            let sizes: Vec<usize> = (0..clusters).map(|_| var_len(br, 4) as usize + 1).collect();
            for size in sizes {
                if size > 1 << PREFIX_MAX_BITS {
                    return invalid("prefix alphabet is too large");
                }
                br.check()?;
                // Lists of lengths and codes that building the table needs
                let _lists = memory.charge(20 * size)?;
                let code = if size > 1 { Huffman::parse(br, size)? } else { Huffman::single(0) };
                charge.grow(code.table.len() * size_of::<(u8, u16)>())?;
                huffman.push(code);
            }
        } else {
            charge.grow((clusters << log_alpha) * size_of::<AliasEntry>())?;
            alias.reserve_exact(clusters << log_alpha);
            for _ in 0..clusters {
                br.check()?;
                let counts = parse_histogram(br)?;
                push_alias_table(&counts, log_alpha, &mut alias)?;
            }
        }
        br.check()?;
        Ok(Code {
            context_map,
            configs,
            lz77,
            huffman,
            alias,
            log_alpha,
            memory: memory.clone(),
            _charge: charge,
        })
    }

    /// Cluster of a context, for use with [`Reader::read_cluster`].
    pub(crate) fn cluster(&self, context: usize) -> u8 {
        self.context_map[context]
    }

    /// The cluster of every context.
    pub(crate) fn context_map(&self) -> &[u8] {
        &self.context_map
    }

    #[allow(dead_code)]
    pub(crate) fn uses_lz77(&self) -> bool {
        self.lz77.is_some()
    }

    /// Starts decoding. `width` scales the vertical part of short LZ77 distances; 0 turns
    /// those off.
    pub(crate) fn reader(&self, br: &mut BitReader, width: usize) -> Reader<'_> {
        let state = if self.huffman.is_empty() { br.read(32) } else { ANS_FINAL_STATE };
        Reader {
            code: self,
            state,
            width: width.min(i32::MAX as usize / 16) as i64,
            window: self.memory.empty(),
            decoded: 0,
            to_copy: 0,
            copy_pos: 0,
            damaged: false,
        }
    }
}

pub(crate) fn parse_context_map(
    br: &mut BitReader,
    contexts: usize,
    memory: &Memory,
) -> Result<(Buffer<u8>, usize)> {
    let mut map = memory.zeros::<u8>(contexts)?;
    if br.bool() {
        let bits = br.read(2);
        if bits != 0 {
            for entry in &mut map {
                *entry = br.read(bits) as u8;
            }
        }
    } else {
        let move_to_front = br.bool();
        let code = Code::parse_nested(br, 1, contexts > 2, memory)?;
        let mut reader = code.reader(br, 0);
        for entry in &mut map {
            let value = reader.read(br, 0);
            if value >= MAX_CLUSTERS {
                return invalid("context cluster");
            }
            *entry = value as u8;
        }
        reader.finish()?;
        if move_to_front {
            let mut order: [u8; 256] = std::array::from_fn(|i| i as u8);
            for entry in &mut map {
                let index = *entry as usize;
                *entry = order[index];
                order[..=index].rotate_right(1);
            }
        }
    }
    br.check()?;
    let mut used = [false; 256];
    for &entry in &map {
        used[entry as usize] = true;
    }
    let clusters = used.iter().rposition(|&u| u).map_or(1, |i| i + 1);
    if used[..clusters].contains(&false) {
        return invalid("context map skips a cluster");
    }
    Ok((map, clusters))
}

fn parse_histogram(br: &mut BitReader) -> Result<Vec<u32>> {
    if br.bool() {
        // One or two symbols.
        let two = br.bool();
        let first = var_len(br, 3) as usize;
        if !two {
            let mut counts = vec![0; first + 1];
            counts[first] = ANS_TAB_SIZE;
            return Ok(counts);
        }
        let second = var_len(br, 3) as usize;
        if first == second {
            return invalid("histogram repeats a symbol");
        }
        let mut counts = vec![0; first.max(second) + 1];
        counts[first] = br.read(ANS_LOG_TAB_SIZE);
        counts[second] = ANS_TAB_SIZE - counts[first];
        return Ok(counts);
    }
    if br.bool() {
        let size = var_len(br, 3) + 1;
        let extra = ANS_TAB_SIZE % size;
        return Ok((0..size).map(|i| ANS_TAB_SIZE / size + u32::from(i < extra)).collect());
    }
    let mut log = 0;
    while log < 3 && br.bool() {
        log += 1;
    }
    let shift = (br.read(log) | (1 << log)) as i32 - 1;
    if shift > ANS_LOG_TAB_SIZE as i32 + 1 {
        return invalid("histogram precision");
    }
    let length = var_len(br, 3) as usize + 3;
    /// `(bits, value)` for the next 7 bits; the less common codes follow below.
    const SHORT: [(u32, u32); 16] = [
        (3, 10),
        (0, 0),
        (3, 7),
        (4, 3),
        (3, 6),
        (3, 8),
        (3, 9),
        (4, 5),
        (3, 10),
        (4, 4),
        (3, 7),
        (4, 1),
        (3, 6),
        (3, 8),
        (3, 9),
        (4, 2),
    ];
    let mut log_counts = vec![0u32; length];
    // Length of the run that starts at an entry.
    let mut runs = vec![0usize; length];
    let mut omitted: Option<usize> = None;
    let mut i = 0;
    while i < length {
        br.refill();
        let next = br.peek(7);
        let (bits, value) = match next & 15 {
            1 => match next >> 4 {
                0 => (7, 12),
                4 => (7, 13),
                2 | 6 => (6, 11),
                _ => (5, 0),
            },
            low => SHORT[low as usize],
        };
        br.consume(bits);
        log_counts[i] = value;
        if value == ANS_LOG_TAB_SIZE + 1 {
            let run = var_len(br, 3) as usize + 4;
            runs[i] = run;
            i += run;
            continue;
        }
        if value > omitted.map_or(0, |o| log_counts[o]) {
            omitted = Some(i);
        }
        i += 1;
    }
    let Some(omitted) = omitted.filter(|&o| log_counts.get(o + 1) != Some(&13)) else {
        return invalid("histogram without a largest count");
    };
    let mut counts = vec![0u32; length];
    let mut total = 0;
    let mut i = 0;
    while i < length {
        if runs[i] > 0 {
            let value = if i > 0 { counts[i - 1] } else { 0 };
            let end = (i + runs[i]).min(length);
            counts[i..end].fill(value);
            total += value * (end - i) as u32;
            i = end;
            continue;
        }
        if i != omitted && log_counts[i] > 0 {
            let log = log_counts[i] - 1;
            let bits =
                (log as i32).min(shift - ((ANS_LOG_TAB_SIZE - log) >> 1) as i32).max(0) as u32;
            counts[i] = (1 << log) + (br.read(bits) << (log - bits));
            total += counts[i];
        }
        i += 1;
    }
    if total >= ANS_TAB_SIZE {
        return invalid("histogram total");
    }
    counts[omitted] = ANS_TAB_SIZE - total;
    Ok(counts)
}

/// Appends the alias table for a histogram that sums to `ANS_TAB_SIZE`.
pub(crate) fn push_alias_table(
    counts: &[u32],
    log_alpha: u32,
    out: &mut Vec<AliasEntry>,
) -> Result<()> {
    let size = 1usize << log_alpha;
    let used = counts.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
    if used > size || counts.len() > size {
        return invalid("histogram has too many symbols");
    }
    let counts = &counts[..used];
    let entry_size = ANS_TAB_SIZE >> log_alpha;
    if let Some(symbol) = counts.iter().position(|&c| c == ANS_TAB_SIZE) {
        out.extend((0..size as u32).map(|i| AliasEntry {
            cutoff: 0,
            freq0: 0,
            freq1: ANS_TAB_SIZE as u16,
            offset1: (entry_size * i) as u16,
            right: symbol as u8,
        }));
        return Ok(());
    }
    let count = |i: usize| counts.get(i).copied().unwrap_or(0);
    let mut cutoffs: Vec<u32> = (0..size).map(count).collect();
    let mut right = vec![(0usize, 0u32); size];
    let mut under = Vec::new();
    let mut over = Vec::new();
    for (i, &cutoff) in cutoffs.iter().enumerate() {
        if cutoff > entry_size {
            over.push(i);
        } else if cutoff < entry_size {
            under.push(i);
        }
    }
    while let Some(o) = over.pop() {
        let u = under.pop().ok_or(Error::Invalid("histogram total"))?;
        cutoffs[o] -= entry_size - cutoffs[u];
        right[u] = (o, cutoffs[o]);
        if cutoffs[o] < entry_size {
            under.push(o);
        } else if cutoffs[o] > entry_size {
            over.push(o);
        }
    }
    for i in 0..size {
        let (symbol, offset, cutoff) = if cutoffs[i] == entry_size {
            (i, 0, 0)
        } else {
            (right[i].0, right[i].1.wrapping_sub(cutoffs[i]), cutoffs[i])
        };
        out.push(AliasEntry {
            cutoff: cutoff as u16,
            freq0: count(i) as u16,
            freq1: count(symbol) as u16,
            offset1: offset as u16,
            right: symbol as u8,
        });
    }
    Ok(())
}

/// Decodes integers with a [`Code`].
pub(crate) struct Reader<'c> {
    code: &'c Code,
    state: u32,
    width: i64,
    /// The last decoded values, as a ring buffer once it is full. Only kept with LZ77.
    window: Buffer<u32>,
    decoded: usize,
    to_copy: u32,
    copy_pos: usize,
    damaged: bool,
}

impl Reader<'_> {
    #[inline(always)]
    fn symbol(&mut self, br: &mut BitReader, cluster: usize) -> u32 {
        if self.code.huffman.is_empty() {
            let slot = self.state & (ANS_TAB_SIZE - 1);
            let log_entry = ANS_LOG_TAB_SIZE - self.code.log_alpha;
            let index = slot >> log_entry;
            let pos = slot & ((1 << log_entry) - 1);
            let entry = &self.code.alias[(cluster << self.code.log_alpha) + index as usize];
            let (symbol, freq, offset) = entry.get(index, pos);
            self.state = u32::from(freq)
                .wrapping_mul(self.state >> ANS_LOG_TAB_SIZE)
                .wrapping_add(offset)
                .wrapping_add(pos);
            if self.state < 1 << 16 {
                self.state = (self.state << 16) | br.peek(16);
                br.consume(16);
            }
            symbol
        } else {
            self.code.huffman[cluster].read(br)
        }
    }

    /// Reads an integer in the given context.
    #[inline]
    pub(crate) fn read(&mut self, br: &mut BitReader, context: usize) -> u32 {
        self.read_cluster(br, self.code.context_map[context])
    }

    /// Reads an integer in the given cluster.
    #[inline(always)]
    pub(crate) fn read_cluster(&mut self, br: &mut BitReader, cluster: u8) -> u32 {
        if self.code.lz77.is_some() {
            self.read_lz77(br, cluster)
        } else {
            self.read_plain(br, cluster)
        }
    }

    /// Like [`read_cluster`](Self::read_cluster) for a code known to have no LZ77.
    #[inline(always)]
    pub(crate) fn read_plain(&mut self, br: &mut BitReader, cluster: u8) -> u32 {
        br.refill();
        let token = self.symbol(br, cluster as usize);
        self.code.configs[cluster as usize].expand(token, br)
    }

    fn read_lz77(&mut self, br: &mut BitReader, cluster: u8) -> u32 {
        let code = self.code;
        let Some(lz77) = &code.lz77 else {
            return self.read_plain(br, cluster);
        };
        if self.to_copy == 0 {
            br.refill();
            let token = self.symbol(br, cluster as usize);
            if token < lz77.min_symbol {
                let value = code.configs[cluster as usize].expand(token, br);
                self.push(value);
                return value;
            }
            let length = lz77.length_config.expand(token - lz77.min_symbol, br);
            let Some(length) = length.checked_add(lz77.min_length) else {
                self.damaged = true;
                return 0;
            };
            let distance = self.read_plain(br, lz77.distance_cluster) as usize;
            let distance = if self.width == 0 {
                distance.saturating_add(1)
            } else if let Some(&(dx, dy)) = SPECIAL_DISTANCES.get(distance) {
                (i64::from(dx) + self.width * i64::from(dy)).max(1) as usize
            } else {
                distance - SPECIAL_DISTANCES.len() + 1
            };
            self.to_copy = length;
            self.copy_pos = self.decoded - distance.min(self.decoded).min(LZ77_WINDOW);
        }
        // Copying before anything was decoded yields zeros.
        let value = self.window.get(self.copy_pos % LZ77_WINDOW).copied().unwrap_or(0);
        self.copy_pos += 1;
        self.to_copy -= 1;
        self.push(value);
        value
    }

    #[inline]
    fn push(&mut self, value: u32) {
        if self.window.len() < LZ77_WINDOW {
            // Without memory for the window, the rest of the stream can't be decoded.
            self.damaged |= self.window.push(value).is_err();
        } else {
            self.window[self.decoded % LZ77_WINDOW] = value;
        }
        self.decoded += 1;
    }

    /// If every further symbol of `cluster` is the same value that needs no bits, returns it.
    pub(crate) fn constant(&self, cluster: u8) -> Option<u32> {
        let code = self.code;
        if code.lz77.is_some() {
            return None;
        }
        let symbol = if code.huffman.is_empty() {
            let entry = &code.alias[(cluster as usize) << code.log_alpha];
            if u32::from(entry.freq1) != ANS_TAB_SIZE {
                return None;
            }
            u32::from(entry.right)
        } else {
            let (bits, value) = code.huffman[cluster as usize].table[0];
            if bits != 0 {
                return None;
            }
            u32::from(value)
        };
        (symbol < 1 << code.configs[cluster as usize].split_exponent).then_some(symbol)
    }

    /// Checks that the stream ended in the state a valid stream ends in.
    pub(crate) fn finish(&self) -> Result<()> {
        if self.damaged || self.state != ANS_FINAL_STATE {
            return invalid("entropy coded data is damaged");
        }
        Ok(())
    }
}

/// Number of contexts of a permutation.
pub(crate) const PERMUTATION_CONTEXTS: usize = 8;

/// Memory that [`read_permutation`] needs for each element, including the result.
pub(crate) const PERMUTATION_COST: usize = 16;

/// Reads a permutation of `size` elements that keeps the first `skip` in place. The caller has to
/// account for the memory.
pub(crate) fn read_permutation(
    br: &mut BitReader,
    reader: &mut Reader,
    skip: usize,
    size: usize,
) -> Result<Vec<u32>> {
    let context = |value: u32| (32 - value.leading_zeros()).min(7) as usize;
    let count = reader.read(br, context(size as u32)) as usize;
    if count > size - skip {
        return invalid("permutation is too long");
    }
    let mut lehmer = Vec::with_capacity(count);
    let mut last = 0;
    for i in skip..skip + count {
        last = reader.read(br, context(last));
        if last as usize >= size - i {
            return invalid("permutation index");
        }
        lehmer.push(last);
    }
    br.check()?;
    let mut order: Vec<u32> = Vec::with_capacity(size);
    order.extend(0..skip as u32);
    // Finding the n-th unused element with a Fenwick tree of the unused ones.
    let n = size - skip;
    let mut tree: Vec<u32> = (0..=n).map(|i| (i & i.wrapping_neg()) as u32).collect();
    let mut used = vec![false; n];
    let top = if n == 0 { 0 } else { 1usize << (usize::BITS - 1 - n.leading_zeros()) };
    for &rank in &lehmer {
        let mut pos = 0;
        let mut rest = rank;
        let mut step = top;
        while step > 0 {
            if pos + step <= n && tree[pos + step] <= rest {
                pos += step;
                rest -= tree[pos];
            }
            step >>= 1;
        }
        used[pos] = true;
        order.push((pos + skip) as u32);
        let mut i = pos + 1;
        while i <= n {
            tree[i] -= 1;
            i += i & i.wrapping_neg();
        }
    }
    order.extend((0..n).filter(|&i| !used[i]).map(|i| (i + skip) as u32));
    Ok(order)
}
