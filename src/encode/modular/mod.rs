//! Encoder for the Modular mode: integer channels with adaptive prediction trees.

mod transform;
mod tree;

use super::bits::BitWriter;
use super::entropy::{self, Token};
use crate::bits::Dist;
use crate::encode::bits::pack_signed;
use crate::modular::predict::{
    clamped_gradient, predict, Neighbours, Weighted, WeightedParams, 
    PREDICTOR_WEIGHTED, PREDICTOR_ZERO,
};
use crate::modular::{Channel, BASE_PROPERTIES, PROPERTY_GRADIENT, PROPERTY_WEIGHTED};
use transform::Transform;
use tree::{Choices, Node, Samples};

pub(crate) use tree::{Branch, Tree};

/// How much work to put into making the data small.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Settings {
    pub(crate) predictors: &'static [u8],
    pub(crate) properties: &'static [u16],
    /// How many earlier channels the tree can refer to.
    pub(crate) references: usize,
    /// Bits that a split of the tree has to save.
    pub(crate) threshold: f32,
    /// Number of samples to learn a tree from.
    pub(crate) samples: usize,
    /// Colour transforms to try; the first one is the default.
    pub(crate) rcts: &'static [u32],
    /// Largest number of colours in a palette.
    pub(crate) palette: usize,
    /// How many parameter sets of the weighted predictor to try.
    pub(crate) weighted_params: usize,
    pub(crate) entropy: entropy::Settings,
}

/// Useful parameters for the weighted predictor.
const WEIGHTED_PARAMS: [WeightedParams; 5] = [
    WeightedParams::DEFAULT,
    WeightedParams { p1: 8, p2: 8, p3: [4, 0, 3, 23, 2], w: [13, 12, 12, 11] },
    WeightedParams { p1: 10, p2: 9, p3: [7, 0, 0, 16, 9], w: [13, 12, 13, 12] },
    WeightedParams { p1: 16, p2: 8, p3: [0, 16, 0, 23, 0], w: [13, 13, 12, 12] },
    WeightedParams { p1: 10, p2: 10, p3: [5, 5, 5, 12, 4], w: [13, 12, 12, 12] },
];

fn write_header(params: usize, transforms: &[Transform], out: &mut BitWriter) {
    // The tree is part of the data.
    out.bool(false);
    out.bool(params == 0);
    if params != 0 {
        let WeightedParams { p1, p2, p3, w } = &WEIGHTED_PARAMS[params];
        for &p in [p1, p2].into_iter().chain(p3) {
            out.write(5, p as u64);
        }
        for &w in w {
            out.write(4, u64::from(w));
        }
    }
    let count = [Dist::Val(0), Dist::Val(1), Dist::Bits(4, 2), Dist::Bits(8, 18)];
    out.u32(count, transforms.len() as u32);
    for transform in transforms {
        transform.write(out);
    }
}

/// Writes a header for channels that all follow in other sections.
pub(crate) fn write_empty(out: &mut BitWriter) {
    write_header(0, &[], out);
}

/// Writes channels, of which the first `colors` ones are colours. All of them need samples.
pub(crate) fn write(
    mut channels: Vec<Channel>,
    colors: usize,
    settings: &Settings,
    out: &mut BitWriter,
) {
    let transforms = transform_channels(&mut channels, colors, settings);
    let palettes = transforms.iter().filter(|t| matches!(t, Transform::Palette { .. })).count();
    let mut choices = Choices {
        predictors: settings.predictors,
        properties: settings.properties,
        threshold: settings.threshold,
    };
    let mut properties = settings.properties.to_vec();
    if settings.references > 0 && channels.len() > palettes + 1 {
        let references = settings.references.min(channels.len() - palettes - 1);
        properties
            .extend((0..references).flat_map(|i| [3, 1].map(|k| (BASE_PROPERTIES + 4 * i + k) as u16)));
    }
    choices.properties = &properties;

    let mut params = 0;
    let mut weighted = Vec::new();
    if choices.predictors.contains(&PREDICTOR_WEIGHTED)
        || choices.properties.contains(&PROPERTY_WEIGHTED)
    {
        if settings.weighted_params > 1 {
            params = choose_weighted_params(&channels, settings.weighted_params);
        }
        weighted = channels.iter().map(|c| weighted_predictions(c, params)).collect();
    }
    let source = Source { channels: &channels, weighted: &weighted };
    let tree = Tree::new(&source.learn(choices, settings.samples));
    write_header(params, &transforms, out);
    source.write(&tree, settings.entropy, out);
}

/// Writes channels with a known tree and without transforms.
pub(crate) fn write_with_tree(
    channels: &[Channel],
    tree: &Tree,
    settings: entropy::Settings,
    out: &mut BitWriter,
) {
    write_header(0, &[], out);
    if channels.iter().all(Channel::is_empty) {
        return;
    }
    let is_weighted = |node: &Node| {
        matches!(
            node,
            Node::Split { property: PROPERTY_WEIGHTED, .. }
                | Node::Leaf { predictor: PREDICTOR_WEIGHTED, .. }
        )
    };
    let mut weighted = Vec::new();
    if tree.nodes.iter().any(is_weighted) {
        weighted = channels.iter().map(|c| weighted_predictions(c, 0)).collect();
    }
    Source { channels, weighted: &weighted }.write(tree, settings, out);
}

/// Applies the transforms that seem to be useful.
fn transform_channels(
    channels: &mut Vec<Channel>,
    colors: usize,
    settings: &Settings,
) -> Vec<Transform> {
    let mut transforms = Vec::new();
    if settings.palette == 0 {
        return transforms;
    }
    let pixels = channels[0].data.len();
    let count = channels.len();
    let limit = settings.palette.min(pixels / 4);
    let equal = channels.iter().all(|c| c.same_layout(&channels[0]));
    // All channels, or only the colours if there is something else
    for count in [count, colors] {
        if count < 2 || !equal || !transforms.is_empty() {
            continue;
        }
        if let Some(indexed) = transform::combine(&channels[..count], limit) {
            let colors = indexed[0].w;
            transforms.push(Transform::Palette { begin: 0, count, colors });
            channels.splice(..count, indexed);
        }
    }
    let combined = !transforms.is_empty();
    let first = if combined { 2 } else { 0 };
    for c in 0..channels.len() - first {
        // The palettes so far precede the channels.
        let index = first + transforms.len() - usize::from(combined) + c;
        if let Some([table, indices]) = transform::compact(&channels[index]) {
            transforms.push(Transform::Palette { begin: index, count: 1, colors: table.w });
            channels[index] = indices;
            channels.insert(0, table);
        }
    }
    if !combined && colors == 3 {
        let begin = transforms.len();
        let kind = choose_rct(&channels[begin..begin + 3], settings.rcts);
        if kind != 0 {
            transform::apply_rct(&mut channels[begin..begin + 3], kind);
            transforms.push(Transform::Rct { begin, kind });
        }
    }
    transforms
}

/// Estimates the bits needed for numbers, given a rough class of their size.
#[derive(Default)]
struct Estimate {
    histograms: [entropy::Histogram; 4],
    extra: u64,
}

impl Estimate {
    #[inline(always)]
    fn add(&mut self, activity: u32, residual: i32) {
        let (symbol, bits, _) = entropy::DEFAULT_CONFIG.split(pack_signed(residual));
        self.histograms[((activity + 1).ilog2() / 2).min(3) as usize].add(symbol, 1);
        self.extra += u64::from(bits);
    }

    fn bits(&self) -> f32 {
        self.histograms.iter().map(entropy::Histogram::bits).sum::<f32>() + self.extra as f32
    }
}

fn choose_rct(channels: &[Channel], kinds: &[u32]) -> u32 {
    if kinds.len() < 2 {
        return kinds.first().copied().unwrap_or(0);
    }
    let (w, h) = (channels[0].w, channels[0].h);
    let step = if h > 64 { 4 } else { 1 };
    let mut best = (f32::INFINITY, 0);
    for &kind in kinds {
        let places = transform::permutation(kind);
        let mut estimates: [Estimate; 3] = Default::default();
        for y in (1..h).step_by(step) {
            let [above, row] = [y - 1, y].map(|y| places.map(|c| channels[c].row(y)));
            let mix = |row: &[&[i32]; 3], x: usize| transform::mix(kind, row.map(|r| r[x]));
            let (mut nw, mut west) = (mix(&above, 0), mix(&row, 0));
            for x in 1..w {
                let (n, value) = (mix(&above, x), mix(&row, x));
                for (c, estimate) in estimates.iter_mut().enumerate() {
                    let (a, b, d) = (i64::from(n[c]), i64::from(west[c]), i64::from(nw[c]));
                    let guess = clamped_gradient(a, b, d) as i32;
                    let activity = ((a - d).unsigned_abs() + (b - d).unsigned_abs()) >> 1;
                    estimate.add(activity as u32, value[c].wrapping_sub(guess));
                }
                (nw, west) = (n, value);
            }
        }
        let bits = estimates.iter().map(Estimate::bits).sum();
        if bits < best.0 {
            best = (bits, kind);
        }
    }
    best.1
}

/// The results of the weighted predictor for each sample: the prediction and the property.
type Predictions = Vec<(i32, i32)>;

fn weighted_predictions(channel: &Channel, params: usize) -> Predictions {
    let w = channel.w;
    let mut out = Vec::with_capacity(channel.data.len());
    let mut state = Weighted::new(&WEIGHTED_PARAMS[params], w);
    for y in 0..channel.h {
        if y > 0 {
            state.next_row();
        }
        let (row, north, north2) = neighbouring_rows(channel, y);
        for (x, &value) in row.iter().enumerate() {
            let (prediction, error) = state.predict(x, &Neighbours::get(row, north, north2, x));
            out.push((prediction as i32, error));
            state.update(x, value);
        }
    }
    out
}

fn neighbouring_rows(channel: &Channel, y: usize) -> (&[i32], &[i32], &[i32]) {
    let above = |by: usize| if y >= by { channel.row(y - by) } else { &[] };
    (channel.row(y), above(1), above(2))
}

fn choose_weighted_params(channels: &[Channel], count: usize) -> usize {
    let bits = |params: &usize| -> f32 {
        let estimate = |channel: &Channel| {
            let mut estimate = Estimate::default();
            let predictions = weighted_predictions(channel, *params);
            for (&value, (prediction, error)) in channel.data.iter().zip(predictions) {
                estimate.add(error.unsigned_abs() >> 2, value.wrapping_sub(prediction));
            }
            estimate.bits()
        };
        channels.iter().map(estimate).sum()
    };
    let all: Vec<f32> = (0..count.min(WEIGHTED_PARAMS.len())).map(|i| bits(&i)).collect();
    (0..all.len()).min_by(|&a, &b| all[a].total_cmp(&all[b])).unwrap_or(0)
}

/// Channels together with the results of the weighted predictor, if those are needed.
struct Source<'a> {
    channels: &'a [Channel],
    weighted: &'a [Predictions],
}

impl Source<'_> {
    /// Calls `f` with the properties, the neighbours and the weighted prediction of the samples of
    /// a channel. `skip` tells which samples to leave out.
    #[inline(always)]
    fn visit(
        &self,
        index: usize,
        references: usize,
        mut skip: impl FnMut() -> bool,
        mut f: impl FnMut(&[i32], &Neighbours, i32, i32),
    ) {
        let channel = &self.channels[index];
        let earlier: Vec<&Channel> = self.channels[..index]
            .iter()
            .rev()
            .filter(|c| c.same_layout(channel))
            .take(references)
            .collect();
        let mut properties = vec![0; BASE_PROPERTIES + 4 * references];
        properties[0] = index as i32;
        let weighted = self.weighted.get(index);
        for y in 0..channel.h {
            let (row, north, north2) = neighbouring_rows(channel, y);
            properties[2] = y as i32;
            properties[usize::from(PROPERTY_GRADIENT)] = 0;
            for (x, &value) in row.iter().enumerate() {
                let s = Neighbours::get(row, north, north2, x);
                let (prediction, error) = weighted.map_or((0, 0), |w| w[y * channel.w + x]);
                crate::modular::fill_properties(&mut properties, x, &s, error);
                if skip() {
                    continue;
                }
                for (reference, out) in
                    earlier.iter().zip(properties[BASE_PROPERTIES..].chunks_exact_mut(4))
                {
                    out.copy_from_slice(&crate::modular::reference_properties(reference, x, y));
                }
                f(&properties, &s, prediction, value);
            }
        }
    }

    fn learn(&self, choices: Choices, samples: usize) -> Branch {
        // Channels with a single value would only disturb the statistics of the others.
        let mut parts: Vec<(usize, Branch)> = Vec::new();
        let is_constant = |c: &Channel| c.data.windows(2).all(|w| w[0] == w[1]);
        let mut i = 0;
        while i < self.channels.len() {
            let start = i;
            if is_constant(&self.channels[i]) {
                i += 1;
                parts.push((start, Branch::Leaf { predictor: PREDICTOR_ZERO }));
                continue;
            }
            while i < self.channels.len() && !is_constant(&self.channels[i]) {
                i += 1;
            }
            parts.push((start, self.learn_part(choices, start..i, samples)));
        }
        while parts.len() > 1 {
            // Only the last value of a pair tells where it starts.
            let mut merged = Vec::with_capacity(parts.len().div_ceil(2));
            let mut rest = parts.into_iter();
            while let Some((start, other)) = rest.next() {
                merged.push(match rest.next() {
                    Some((middle, greater)) => {
                        (start, Branch::split(0, middle as i32 - 1, greater, other))
                    }
                    None => (start, other),
                });
            }
            parts = merged;
        }
        parts.pop().map_or(Branch::Leaf { predictor: PREDICTOR_ZERO }, |part| part.1)
    }

    fn learn_part(
        &self,
        choices: Choices,
        channels: std::ops::Range<usize>,
        samples: usize,
    ) -> Branch {
        let total: usize = self.channels[channels.clone()].iter().map(|c| c.data.len()).sum();
        let largest = choices.properties.iter().max().map_or(0, |&p| usize::from(p) + 1);
        let references = largest.saturating_sub(BASE_PROPERTIES).div_ceil(4);
        let stride = BASE_PROPERTIES + 4 * references;
        let mut seed = 1u32;
        // Whether to leave out a sample if `limit` of them are wanted
        let mut skip = |limit: usize| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            u64::from(seed) * total as u64 >= (limit as u64) << 32
        };
        let mut examples = Vec::new();
        for i in channels.clone() {
            let f = |p: &[i32], _: &Neighbours, _, _| examples.extend_from_slice(p);
            self.visit(i, references, || skip(1 << 15), f);
        }
        let mut chosen = Samples::new(choices, &examples, stride);
        for i in channels {
            self.visit(
                i,
                references,
                || skip(samples),
                |properties, s, weighted, value| {
                    chosen.add(properties, |predictor| {
                        value.wrapping_sub(predict(predictor, s, i64::from(weighted)) as i32)
                    });
                },
            );
        }
        chosen.learn((samples as f32 / total as f32).min(1.0))
    }

    fn write(&self, tree: &Tree, settings: entropy::Settings, out: &mut BitWriter) {
        tree.write(out);
        let mut largest = 0;
        for node in &tree.nodes {
            if let Node::Split { property, .. } = node {
                largest = largest.max(usize::from(*property) + 1);
            }
        }
        let references = largest.saturating_sub(BASE_PROPERTIES).div_ceil(4);
        let total = self.channels.iter().map(|c| c.data.len()).sum();
        let mut tokens = Vec::with_capacity(total);
        for i in 0..self.channels.len() {
            self.visit(
                i,
                references,
                || false,
                |properties, s, weighted, value| {
                    let (context, predictor) = tree.find(properties);
                    let guess = predict(predictor, s, i64::from(weighted)) as i32;
                    let residual = pack_signed(value.wrapping_sub(guess));
                    tokens.push(Token::new(context as usize, residual));
                },
            );
        }
        let coded = self.channels.iter().filter(|c| !c.is_empty());
        let width = coded.map(|c| c.w).max().unwrap_or(0);
        entropy::write_stream(tokens, tree.contexts, width, settings, out);
    }
}
