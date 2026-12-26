//! Writes the sections of a VarDCT frame.

use super::patches::Patches;
use super::{Blocks, Coefficients, Quantiser, LF_GROUP};
use crate::bits::{ceil_log2, Dist};
use crate::encode::bits::{pack_signed, BitWriter};
use crate::encode::entropy::{self, Encoder, Token};
use crate::encode::headers::Region;
use crate::encode::modular::{self, Settings};
use crate::encode::{lossless, Effort};
use crate::entropy::PERMUTATION_CONTEXTS;
use crate::modular::predict::{Neighbours, Weighted, WeightedParams};
use crate::modular::Channel;
use crate::par;
use crate::tables::{COEFF_FREQ_CONTEXT, COEFF_NUM_NONZERO_CONTEXT, DEFAULT_BLOCK_CTX_MAP};
use crate::vardct::strategy::{natural_order, Strategy, ORDERS};
use crate::vardct::{COEFF_CONTEXTS, GROUP, NONZERO_CONTEXTS};
use Dist::{Bits, Val};

/// Coefficient orders of larger transforms are not worth describing.
const CUSTOM_ORDERS: usize = 7;

/// How to encode the low frequencies.
const LF: Settings = Settings {
    predictors: &[6],
    properties: &[0, 15, 9, 10, 11, 12, 13, 2, 3],
    references: 1,
    threshold: 60.0,
    samples: 1 << 18,
    rcts: &[],
    palette: 0,
    weighted_params: 1,
    entropy: entropy::Settings { configs: 7, lz77_chain: 0, thorough: true },
};

/// Another way, which is better for images with few details.
const LF_ALTERNATIVE: Settings = Settings {
    predictors: &[6, 5, 0, 1, 2, 4],
    entropy: entropy::Settings { configs: 22, lz77_chain: 0, thorough: true },
    ..LF
};

/// How to encode what is known about the blocks.
const METADATA: Settings = Settings {
    predictors: &[0, 5, 1, 2],
    properties: &[0, 2, 6, 7, 9, 3],
    references: 0,
    threshold: 60.0,
    samples: 1 << 18,
    rcts: &[],
    palette: 0,
    weighted_params: 1,
    entropy: entropy::Settings { configs: 7, lz77_chain: 0, thorough: true },
};

/// What a frame consists of.
pub(super) struct Parts<'a> {
    pub(super) patches: Option<&'a Patches>,
    pub(super) blocks: &'a Blocks,
    pub(super) coefficients: &'a [Coefficients],
    pub(super) quantiser: &'a Quantiser,
    pub(super) alpha: Option<&'a Channel>,
}

pub(super) fn sections(
    parts: &Parts,
    effort: Effort,
    distance: f32,
    threads: usize,
) -> Vec<Vec<u8>> {
    let &Parts { patches, blocks, coefficients, quantiser, alpha } = parts;
    let groups = coefficients.len();
    let contexts = BlockContexts::choose(blocks, distance);
    let alpha_settings = lossless::settings(effort);
    let alpha_part = |area: Region, out: &mut BitWriter| {
        if let Some(alpha) = alpha {
            let (x, y, side) = (area.x * 8, area.y * 8, GROUP * 8);
            let part = Region { x, y, w: side.min(alpha.w - x), h: side.min(alpha.h - y) };
            modular::write(vec![alpha.crop(part)], 0, &alpha_settings, out);
        }
    };

    let mut first = BitWriter::default();
    if let Some(patches) = patches {
        patches.write(&mut first);
    }
    // Default step sizes of the low frequencies
    first.bool(true);
    let dist = [Bits(11, 1), Bits(11, 2049), Bits(12, 4097), Bits(16, 8193)];
    first.u32(dist, quantiser.global);
    first.u32([Val(16), Bits(5, 1), Bits(8, 1), Bits(16, 1)], quantiser.lf);
    contexts.write(&mut first);
    // Default colour correlation, and no global tree
    first.bool(true);
    first.bool(false);
    if groups == 1 {
        alpha_part(blocks.group(0), &mut first);
    } else if alpha.is_some() {
        modular::write_empty(&mut first);
    }

    let lf = par::map(threads, blocks.count(LF_GROUP), |index| {
        let mut out = BitWriter::default();
        let area = blocks.part(index, LF_GROUP);
        write_lf(blocks, area, quantiser, effort, &mut out);
        write_metadata(blocks, area, &mut out);
        out
    });

    // High frequencies
    let mut global = BitWriter::default();
    // Default quantisation tables, and one set of entropy codes
    global.bool(true);
    global.write(ceil_log2(groups), 0);
    let orders = Orders::choose(blocks, coefficients, threads);
    orders.write(&mut global);
    let mut tokens = par::map(threads, groups, |index| {
        tokenise(blocks, blocks.group(index), &coefficients[index], &contexts, &orders)
    });
    let settings = entropy::Settings {
        configs: match effort {
            Effort::Fast => 1,
            Effort::Balanced => 7,
            Effort::Best => 22,
        },
        lz77_chain: 0,
        thorough: effort != Effort::Fast,
    };
    let total = contexts.count * (NONZERO_CONTEXTS + COEFF_CONTEXTS);
    let encoder = Encoder::new(&mut tokens, total, 0, settings, &mut global);
    let high = par::map(threads, groups, |index| {
        let mut out = BitWriter::default();
        encoder.write(&tokens[index], &mut out);
        if groups > 1 {
            alpha_part(blocks.group(index), &mut out);
        }
        out
    });

    let mut parts = vec![first];
    parts.extend(lf);
    parts.push(global);
    parts.extend(high);
    if groups == 1 {
        let mut all = BitWriter::default();
        parts.iter().for_each(|part| all.append(part));
        return vec![all.finish()];
    }
    parts.into_iter().map(BitWriter::finish).collect()
}

fn write_lf(
    blocks: &Blocks,
    area: Region,
    quantiser: &Quantiser,
    effort: Effort,
    out: &mut BitWriter,
) {
    // Numbers with more bits than usual could be too much for some decoders.
    let precision = u32::from(quantiser.scale() * (quantiser.lf as f32) < super::EXTRA_PRECISION);
    out.write(2, u64::from(precision));
    let steps = quantiser.lf_steps().map(|step| step / (1 << precision) as f32);
    let mut channels: Vec<Channel> = Vec::with_capacity(3);
    for c in [1, 0, 2] {
        let mut channel = Channel::new(area.w, area.h, 0, 0);
        channel.data = vec![0; area.w * area.h].into();
        let mut weighted = Weighted::new(&WeightedParams::DEFAULT, area.w);
        for y in 0..area.h {
            if y > 0 {
                weighted.next_row();
            }
            let values = &blocks.lf[c][(area.y + y) * blocks.w + area.x..][..area.w];
            let (above, rest) = channel.data.split_at_mut(y * area.w);
            let row = &mut rest[..area.w];
            let north = if y > 0 { &above[(y - 1) * area.w..] } else { &[] };
            let north2 = if y > 1 { &above[(y - 2) * area.w..][..area.w] } else { &[] };
            for (x, &value) in values.iter().enumerate() {
                let mut value = value;
                if c == 2 {
                    // B is predicted from Y.
                    value -= channels[0].row(y)[x] as f32 * steps[1];
                }
                let (guess, _) = weighted.predict(x, &Neighbours::get(row, north, north2, x));
                // Residuals with fewer different values need fewer bits.
                let residual = value / steps[c] - guess as f32;
                let residual = if residual.abs() < 0.62 {
                    0.0
                } else if residual.abs() < 2.5 || precision == 0 {
                    residual.round()
                } else {
                    (residual * 0.5).round() * 2.0
                };
                row[x] = guess as i32 + residual as i32;
                weighted.update(x, row[x]);
            }
        }
        channels.push(channel);
    }
    if effort == Effort::Best {
        let [a, b] = [LF, LF_ALTERNATIVE].map(|settings| {
            let mut out = BitWriter::default();
            let copy = |c: &Channel| c.crop(Region { x: 0, y: 0, w: c.w, h: c.h });
            modular::write(channels.iter().map(copy).collect(), 0, &settings, &mut out);
            out
        });
        out.append(if a.len() <= b.len() { &a } else { &b });
    } else {
        modular::write(channels, 0, &LF, out);
    }
}

/// Writes transforms, quantisation, predictions of colours and filter strengths.
fn write_metadata(blocks: &Blocks, area: Region, out: &mut BitWriter) {
    let tiles = |values: &[i8]| {
        let side = LF_GROUP / super::TILE;
        let all = Channel {
            data: values.iter().map(|&v| i32::from(v)).collect::<Vec<_>>().into(),
            ..Channel::new(blocks.tiles_per_row(), values.len() / blocks.tiles_per_row(), 0, 0)
        };
        let (x, y) = (area.x / super::TILE, area.y / super::TILE);
        all.crop(Region { x, y, w: side.min(all.w - x), h: side.min(all.h - y) })
    };
    let mut kinds = Vec::new();
    let mut quants = Vec::new();
    blocks.for_each(area, |x, y, strategy| {
        kinds.push(strategy.index() as i32);
        quants.push(i32::from(blocks.quant[y * blocks.w + x]) - 1);
    });
    let count = kinds.len();
    out.write(ceil_log2(area.w * area.h), count as u64 - 1);
    kinds.append(&mut quants);
    let mut sharpness = Channel::new(area.w, area.h, 0, 0);
    sharpness.data = (area.y..area.y + area.h)
        .flat_map(|y| &blocks.sharpness[y * blocks.w + area.x..][..area.w])
        .map(|&v| i32::from(v))
        .collect::<Vec<_>>()
        .into();
    let channels = vec![
        tiles(&blocks.x_from_y),
        tiles(&blocks.b_from_y),
        Channel { data: kinds.into(), ..Channel::new(count, 2, 0, 0) },
        sharpness,
    ];
    modular::write(channels, 0, &METADATA, out);
}

/// How the contexts of a block depend on its transform and quantisation.
struct BlockContexts {
    /// Blocks that are quantised more finely than this have different contexts.
    threshold: Option<u16>,
    map: Vec<u8>,
    count: usize,
}

impl BlockContexts {
    /// Uses separate contexts for what occurs often, like `FindBestBlockEntropyModel` in libjxl.
    fn choose(blocks: &Blocks, distance: f32) -> Self {
        let total = blocks.kinds.len();
        let unit = (1024.0 * distance) as usize;
        if total < unit {
            return BlockContexts { threshold: None, map: DEFAULT_BLOCK_CTX_MAP.into(), count: 15 };
        }
        let mut threshold = None;
        if total >= 8 * unit {
            let mut sorted = blocks.quant.clone();
            let (_, &mut median, _) = sorted.select_nth_unstable(total / 2);
            threshold = (median > 1).then(|| median - 1);
        }
        let parts = 1 + usize::from(threshold.is_some());
        let mut counts = vec![0usize; ORDERS * parts];
        for (&kind, &quant) in blocks.kinds.iter().zip(&blocks.quant) {
            let kind = i32::from(kind & !super::COVERED);
            let order = Strategy::new(kind).map_or(0, Strategy::order);
            counts[order * parts + usize::from(threshold.is_some_and(|t| quant > t))] += 1;
        }
        // The most common combinations get contexts of their own, the others share one.
        let clusters = (total / unit.max(1) / 2).clamp(2, 9);
        let chroma_clusters = (total / unit.max(1) / 3).clamp(1, 5);
        let mut sizes: Vec<(usize, Vec<usize>)> =
            counts.iter().enumerate().map(|(i, &count)| (count, vec![i])).collect();
        while sizes.len() > clusters {
            sizes.sort_by_key(|(count, _)| std::cmp::Reverse(*count));
            if let (Some(last), Some(other)) = (sizes.pop(), sizes.last_mut()) {
                other.0 += last.0;
                other.1.extend(last.1);
            }
        }
        sizes.sort_by_key(|(count, _)| std::cmp::Reverse(*count));
        let mut map = vec![0; 3 * counts.len()];
        for (cluster, (_, members)) in sizes.iter().enumerate() {
            for &i in members {
                map[i] = cluster as u8;
                for c in 1..3 {
                    map[c * counts.len() + i] =
                        (sizes.len() + cluster.min(chroma_clusters - 1)) as u8;
                }
            }
        }
        BlockContexts { threshold, map, count: sizes.len() + chroma_clusters.min(sizes.len()) }
    }

    fn get(&self, quant: u16, order: usize, c: usize) -> usize {
        let parts = 1 + usize::from(self.threshold.is_some());
        let fine = usize::from(self.threshold.is_some_and(|t| quant > t));
        usize::from(self.map[([1, 0, 2][c] * ORDERS + order) * parts + fine])
    }

    fn write(&self, out: &mut BitWriter) {
        let default = self.map == DEFAULT_BLOCK_CTX_MAP;
        out.bool(default);
        if default {
            return;
        }
        // They don't depend on the low frequencies.
        out.write(12, 0);
        out.write(4, u64::from(self.threshold.is_some()));
        if let Some(threshold) = self.threshold {
            let dist = [Bits(2, 0), Bits(3, 4), Bits(5, 12), Bits(8, 44)];
            out.u32(dist, u32::from(threshold) - 1);
        }
        entropy::write_context_map(&self.map, self.count, out);
    }
}

/// In which order the coefficients get written.
struct Orders {
    /// For each kind of order and channel; empty if there are no such blocks
    orders: Vec<[Vec<u16>; 3]>,
    /// Bits for the kinds that differ from the natural order
    changed: u32,
}

impl Orders {
    /// Puts coefficients that are often zero last.
    fn choose(blocks: &Blocks, coefficients: &[Coefficients], threads: usize) -> Self {
        let customise = blocks.w >= 5 || blocks.h >= 5;
        let counts = par::map(threads, coefficients.len(), |index| {
            let mut counts: Vec<[Vec<u32>; 3]> = vec![Default::default(); ORDERS];
            let mut next = 0;
            blocks.for_each(blocks.group(index), |_, _, strategy| {
                let (w, h) = strategy.size();
                let size = w * h * 64;
                let counts = &mut counts[strategy.order()];
                for (counts, values) in counts.iter_mut().zip(&coefficients[index]) {
                    counts.resize(size, 0);
                    for (count, &value) in counts.iter_mut().zip(&values[next..next + size]) {
                        *count += u32::from(value == 0);
                    }
                }
                next += size;
            });
            counts
        });
        let mut changed = 0;
        let orders = (0..ORDERS)
            .map(|order| {
                let used = counts.iter().any(|counts| !counts[order][0].is_empty());
                let natural = if used { natural_order(order) } else { &[] };
                std::array::from_fn(|c| {
                    if order >= CUSTOM_ORDERS || !customise {
                        return natural.to_vec();
                    }
                    let mut zeros = vec![0u64; natural.len()];
                    for counts in &counts {
                        for (sum, &count) in zeros.iter_mut().zip(&counts[order][c]) {
                            *sum += u64::from(count);
                        }
                    }
                    let mut sorted = natural.to_vec();
                    // Small differences are not worth the bits for describing the order.
                    let scale = 1.0 / (natural.len() as f64).sqrt();
                    let first = natural.len() / 64;
                    sorted[first..]
                        .sort_by_key(|&i| (zeros[usize::from(i)] as f64 * scale + 0.1) as u64);
                    if sorted != natural {
                        changed |= 1 << order;
                    }
                    sorted
                })
            })
            .collect();
        Orders { orders, changed }
    }

    fn write(&self, out: &mut BitWriter) {
        out.u32([Val(0x5F), Val(0x13), Val(0), Bits(13, 0)], self.changed);
        if self.changed == 0 {
            return;
        }
        let context = |value: u32| (32 - value.leading_zeros()).min(7) as usize;
        let mut tokens = Vec::new();
        for (kind, orders) in self.orders.iter().enumerate() {
            if self.changed >> kind & 1 == 0 {
                continue;
            }
            let natural = natural_order(kind);
            let mut places = vec![0u16; natural.len()];
            for (i, &position) in natural.iter().enumerate() {
                places[usize::from(position)] = i as u16;
            }
            for order in orders {
                let skip = order.len() / 64;
                // For each element, how many smaller ones are still to come
                let mut unused = vec![true; order.len()];
                unused[..skip].fill(false);
                let mut ranks: Vec<u32> = order[skip..]
                    .iter()
                    .map(|&position| {
                        let place = usize::from(places[usize::from(position)]);
                        unused[place] = false;
                        unused[..place].iter().map(|&u| u32::from(u)).sum()
                    })
                    .collect();
                while ranks.last() == Some(&0) {
                    ranks.pop();
                }
                tokens.push(Token::new(context(order.len() as u32), ranks.len() as u32));
                let mut last = 0;
                for rank in ranks {
                    tokens.push(Token::new(context(last), rank));
                    last = rank;
                }
            }
        }
        let settings = entropy::Settings { lz77_chain: 0, ..entropy::Settings::SMALL };
        entropy::write_stream(tokens, PERMUTATION_CONTEXTS, 0, settings, out);
    }
}

/// Turns the coefficients of a group into tokens, the way that `GroupDecoder` reads them.
fn tokenise(
    blocks: &Blocks,
    area: Region,
    coefficients: &Coefficients,
    contexts: &BlockContexts,
    orders: &Orders,
) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut nonzeros = [0, 1, 2].map(|_| vec![0u8; GROUP * GROUP]);
    let mut next = 0;
    blocks.for_each(area, |x, y, strategy| {
        let (bw, bh) = strategy.size();
        let covered = bw * bh;
        let log_covered = covered.trailing_zeros();
        let size = covered * 64;
        let quant = blocks.quant[y * blocks.w + x];
        let (x, y) = (x - area.x, y - area.y);
        for c in [1, 0, 2] {
            let context = contexts.get(quant, strategy.order(), c);
            let values = &coefficients[c][next..next + size];
            let order = &orders.orders[strategy.order()][c];
            let zigzag = || order[covered..].iter().map(|&i| values[usize::from(i)]);
            let mut remaining = zigzag().filter(|&v| v != 0).count();

            let nonzeros = &mut nonzeros[c];
            let left = (x > 0).then(|| usize::from(nonzeros[y * GROUP + x - 1]));
            let top = (y > 0).then(|| usize::from(nonzeros[(y - 1) * GROUP + x]));
            let predicted = match (left, top) {
                (Some(left), Some(top)) => (left + top).div_ceil(2),
                (Some(value), None) | (None, Some(value)) => value,
                (None, None) => 32,
            };
            let bucket = if predicted < 8 { predicted } else { 4 + predicted.min(64) / 2 };
            tokens.push(Token::new(bucket * contexts.count + context, remaining as u32));
            for row in y..y + bh {
                nonzeros[row * GROUP + x..][..bw].fill(remaining.div_ceil(covered) as u8);
            }

            let start = contexts.count * NONZERO_CONTEXTS + COEFF_CONTEXTS * context;
            let mut previous = usize::from(remaining <= size / 16);
            for (k, value) in (covered..).zip(zigzag()) {
                if remaining == 0 {
                    break;
                }
                let left = (remaining + covered - 1) >> log_covered;
                let context = usize::from(COEFF_NUM_NONZERO_CONTEXT[left & 63])
                    + usize::from(COEFF_FREQ_CONTEXT[(k >> log_covered) & 63]);
                tokens.push(Token::new(start + context * 2 + previous, pack_signed(value)));
                previous = usize::from(value != 0);
                remaining -= previous;
            }
        }
        next += size;
    });
    tokens
}
