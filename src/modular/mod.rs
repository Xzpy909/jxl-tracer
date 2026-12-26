//! The Modular mode: integer channels coded with adaptive prediction trees.

pub(crate) mod predict;
mod transform;

use crate::bits::{unpack_signed, BitReader, Dist};
use crate::entropy::{Code, Reader};
use crate::error::{invalid, Error, Result};
use crate::memory::{Buffer, Charge, Memory};
use predict::{
    clamped_gradient, predict, Neighbours, Weighted, WeightedParams, PREDICTOR_COUNT,
    PREDICTOR_GRADIENT, PREDICTOR_WEIGHTED, PREDICTOR_ZERO,
};
use transform::Transform;

/// Properties that do not refer to earlier channels.
pub(crate) const BASE_PROPERTIES: usize = 16;
pub(crate) const PROPERTY_GRADIENT: u16 = 9;
pub(crate) const PROPERTY_WEIGHTED: u16 = 15;
pub(crate) const TREE_CONTEXTS: usize = 6;

/// A plane of integers.
#[derive(Debug, Default)]
pub(crate) struct Channel {
    pub(crate) w: usize,
    pub(crate) h: usize,
    /// Log2 of the subsampling; -1 for channels that are not part of the picture.
    pub(crate) hshift: i32,
    pub(crate) vshift: i32,
    pub(crate) data: Buffer<i32>,
}

impl Channel {
    /// Describes a channel; its samples get allocated when decoding starts.
    pub(crate) fn new(w: usize, h: usize, hshift: i32, vshift: i32) -> Self {
        Channel { w, h, hshift, vshift, data: Buffer::default() }
    }

    pub(crate) fn row(&self, y: usize) -> &[i32] {
        &self.data[y * self.w..][..self.w]
    }

    fn allocate(&mut self, memory: &Memory) -> Result<()> {
        self.data = memory.zeros(self.w.saturating_mul(self.h))?;
        Ok(())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0
    }

    pub(crate) fn same_layout(&self, other: &Channel) -> bool {
        (self.w, self.h, self.hshift, self.vshift) == (other.w, other.h, other.hshift, other.vshift)
    }
}

/// Memory for the description of a channel, in all the lists that it appears in.
const CHANNEL_COST: usize = 4 * size_of::<Channel>();

/// A set of channels that are coded together.
#[derive(Debug)]
pub(crate) struct Image {
    pub(crate) channels: Vec<Channel>,
    /// Number of leading channels that hold palettes instead of samples.
    pub(crate) meta: usize,
    pub(crate) bit_depth: u32,
    /// Where the samples get their memory from.
    memory: Memory,
    /// Accounts for the list of channels and the transforms.
    charge: Charge,
}

impl Image {
    pub(crate) fn new(channels: Vec<Channel>, bit_depth: u32, memory: &Memory) -> Result<Self> {
        let charge = memory.charge(channels.len() * CHANNEL_COST)?;
        Ok(Image { channels, meta: 0, bit_depth, memory: memory.clone(), charge })
    }
}

#[derive(Clone, Copy, Debug)]
struct Leaf {
    context: u32,
    predictor: u8,
    offset: i32,
    multiplier: i32,
}

#[derive(Clone, Copy, Debug)]
enum Node {
    /// Goes to `greater` if the property is larger than `value`, else to the next node.
    Split {
        property: u16,
        value: i32,
        greater: u32,
        other: u32,
    },
    Leaf(Leaf),
}

/// A decision tree together with the entropy code of its leaves.
pub(crate) struct Tree {
    nodes: Buffer<Node>,
    code: Code,
}

impl Tree {
    pub(crate) fn parse(br: &mut BitReader, max_nodes: usize, memory: &Memory) -> Result<Self> {
        let nodes = parse_nodes(br, max_nodes.min(1 << 22), memory)?;
        let code = Code::parse(br, nodes.len().div_ceil(2), memory)?;
        Ok(Tree { nodes, code })
    }
}

fn parse_nodes(br: &mut BitReader, max_nodes: usize, memory: &Memory) -> Result<Buffer<Node>> {
    let code = Code::parse(br, TREE_CONTEXTS, memory)?;
    let mut reader = code.reader(br, 0);
    let mut nodes = memory.empty();
    let mut leaves = 0;
    let mut pending = 1usize;
    while pending > 0 {
        br.check()?;
        if nodes.len() > max_nodes {
            return invalid("prediction tree is too large");
        }
        pending -= 1;
        let property = reader.read(br, 1);
        if property > 256 {
            return invalid("prediction tree property");
        }
        if property > 0 {
            let value = unpack_signed(reader.read(br, 0));
            let next = (nodes.len() + pending + 1) as u32;
            nodes.push(Node::Split {
                property: property as u16 - 1,
                value,
                greater: next,
                other: next + 1,
            })?;
            pending += 2;
            continue;
        }
        let predictor = reader.read(br, 2);
        if predictor >= PREDICTOR_COUNT {
            return invalid("predictor");
        }
        let offset = unpack_signed(reader.read(br, 3));
        let mul_log = reader.read(br, 4);
        if mul_log >= 31 {
            return invalid("prediction tree multiplier");
        }
        let mul_bits = reader.read(br, 5);
        if mul_bits >= (1 << (31 - mul_log)) - 1 {
            return invalid("prediction tree multiplier");
        }
        nodes.push(Node::Leaf(Leaf {
            context: leaves,
            predictor: predictor as u8,
            offset,
            multiplier: ((mul_bits + 1) << mul_log) as i32,
        }))?;
        leaves += 1;
    }
    br.check()?;
    reader.finish()?;
    validate_tree(&nodes)?;
    Ok(nodes)
}

/// Makes sure that every node can be reached and that the tree is not too deep.
fn validate_tree(nodes: &[Node]) -> Result<()> {
    const MAX_DEPTH: usize = 2048;
    enum Step {
        Visit(u32, usize),
        SetRange(u16, (i32, i32)),
    }
    let mut ranges = vec![(i32::MIN, i32::MAX); 256];
    let mut stack = vec![Step::Visit(0, 1)];
    while let Some(step) = stack.pop() {
        match step {
            Step::SetRange(property, range) => ranges[property as usize] = range,
            Step::Visit(index, depth) => {
                if depth >= MAX_DEPTH {
                    return invalid("prediction tree is too deep");
                }
                let Node::Split { property, value, greater, other } = nodes[index as usize] else {
                    continue;
                };
                let (low, high) = ranges[property as usize];
                if low > value || high <= value {
                    return invalid("prediction tree has an unreachable node");
                }
                stack.push(Step::SetRange(property, (low, high)));
                stack.push(Step::Visit(other, depth + 1));
                stack.push(Step::SetRange(property, (low, value)));
                stack.push(Step::Visit(greater, depth + 1));
                ranges[property as usize] = (value + 1, high);
            }
        }
    }
    Ok(())
}

/// The part of a tree that applies to one channel. Contexts are replaced by clusters.
struct ChannelTree {
    nodes: Vec<Node>,
    /// Whether any node needs the weighted predictor.
    weighted: bool,
    properties: usize,
    _charge: Charge,
}

impl ChannelTree {
    fn new(tree: &Tree, channel: i32, stream: i32, memory: &Memory) -> Result<Self> {
        // No node gets copied twice.
        let charge = memory.list::<Node>(tree.nodes.len())?;
        let settle = |mut index: u32| loop {
            match tree.nodes[index as usize] {
                Node::Split { property: property @ (0 | 1), value, greater, other } => {
                    let actual = if property == 0 { channel } else { stream };
                    index = if actual > value { greater } else { other };
                }
                node => break node,
            }
        };
        let mut nodes = Vec::with_capacity(tree.nodes.len());
        nodes.push(settle(0));
        let mut out = ChannelTree { nodes, weighted: false, properties: 0, _charge: charge };
        let mut i = 0;
        while i < out.nodes.len() {
            let mut node = out.nodes[i];
            match &mut node {
                Node::Split { property, greater, other, .. } => {
                    let (a, b) = (settle(*greater), settle(*other));
                    *greater = out.nodes.len() as u32;
                    *other = *greater + 1;
                    out.weighted |= *property == PROPERTY_WEIGHTED;
                    out.properties = out.properties.max(*property as usize + 1);
                    out.nodes.extend([a, b]);
                }
                Node::Leaf(leaf) => {
                    leaf.context = u32::from(tree.code.cluster(leaf.context as usize));
                    out.weighted |= leaf.predictor == PREDICTOR_WEIGHTED;
                }
            }
            out.nodes[i] = node;
            i += 1;
        }
        Ok(out)
    }

    #[inline(always)]
    fn find(&self, properties: &[i32]) -> Leaf {
        let mut index = 0;
        loop {
            match self.nodes[index as usize] {
                Node::Split { property, value, greater, other } => {
                    let larger = properties[property as usize] > value;
                    index = if larger { greater } else { other };
                }
                Node::Leaf(leaf) => return leaf,
            }
        }
    }

    /// If the tree only looks at `property` and always uses `predictor`, returns a table from
    /// property values to leaves.
    fn lookup_table(&self, property: u16, predictor: u8) -> Option<LookupTable> {
        let suitable = self.nodes.iter().all(|node| match *node {
            Node::Split { property: p, value, .. } => {
                p == property && (-LOOKUP_RANGE..LOOKUP_RANGE - 1).contains(&value)
            }
            Node::Leaf(leaf) => leaf.predictor == predictor,
        });
        if !suitable {
            return None;
        }
        let mut properties = [0; BASE_PROPERTIES];
        let leaves = (-LOOKUP_RANGE..LOOKUP_RANGE)
            .map(|value| {
                properties[property as usize] = value;
                self.find(&properties)
            })
            .collect();
        Some(LookupTable { leaves })
    }
}

const LOOKUP_RANGE: i32 = 1024;

struct LookupTable {
    leaves: Vec<Leaf>,
}

impl LookupTable {
    #[inline(always)]
    fn get(&self, value: i32) -> &Leaf {
        &self.leaves[(value.clamp(-LOOKUP_RANGE, LOOKUP_RANGE - 1) + LOOKUP_RANGE) as usize]
    }
}

/// The header of a group of channels, needed to undo the transforms after decoding.
#[derive(Debug)]
pub(crate) struct GroupHeader {
    weighted: WeightedParams,
    transforms: Vec<Transform>,
}

impl GroupHeader {
    /// Turns the decoded channels back into the original ones.
    pub(crate) fn undo_transforms(&self, image: &mut Image, threads: usize) -> Result<()> {
        for transform in self.transforms.iter().rev() {
            transform.undo(image, &self.weighted, threads)?;
        }
        Ok(())
    }
}

/// Reads the channels of `image`, up to the first that is larger than `max_size`. The transforms
/// still have to be undone.
pub(crate) fn decode(
    br: &mut BitReader,
    image: &mut Image,
    stream: usize,
    max_size: usize,
    global_tree: Option<&Tree>,
) -> Result<GroupHeader> {
    if image.channels.is_empty() {
        return Ok(GroupHeader { weighted: WeightedParams::DEFAULT, transforms: Vec::new() });
    }
    let use_global_tree = br.bool();
    let weighted = WeightedParams::parse(br);
    let count = br.u32([Dist::Val(0), Dist::Val(1), Dist::Bits(4, 2), Dist::Bits(8, 18)]);
    let mut transforms = Vec::new();
    for _ in 0..count {
        br.check()?;
        let mut transform = Transform::parse(br)?;
        transform.prepare(image)?;
        image.charge.grow(transform.cost())?;
        transforms.push(transform);
    }
    br.check()?;
    let end = (0..image.channels.len())
        .find(|&i| i >= image.meta && image.channels[i].w.max(image.channels[i].h) > max_size)
        .unwrap_or(image.channels.len());
    for channel in &mut image.channels {
        channel.allocate(&image.memory)?;
    }
    let header = GroupHeader { weighted, transforms };
    let coded = &image.channels[..end];
    if coded.iter().all(Channel::is_empty) {
        return Ok(header);
    }
    let local_tree;
    let tree = if use_global_tree {
        global_tree.ok_or(Error::Invalid("the global prediction tree is missing"))?
    } else {
        let samples: usize = coded.iter().map(|c| c.w * c.h).sum();
        local_tree = Tree::parse(br, (samples + 1024).min(1 << 20), &image.memory)?;
        &local_tree
    };
    let widest = coded.iter().filter(|c| !c.is_empty()).map(|c| c.w).max().unwrap_or(0);
    let mut reader = tree.code.reader(br, widest);
    for i in 0..end {
        let (earlier, rest) = image.channels.split_at_mut(i);
        if !rest[0].is_empty() {
            let channel_tree = ChannelTree::new(tree, i as i32, stream as i32, &image.memory)?;
            decode_channel(
                br,
                &mut reader,
                &channel_tree,
                &header.weighted,
                [i as i32, stream as i32],
                earlier,
                &mut rest[0],
                &image.memory,
            )?;
            br.check()?;
        }
    }
    reader.finish()?;
    Ok(header)
}

#[inline(always)]
fn reconstruct(leaf: &Leaf, residual: u32, prediction: i64) -> i32 {
    unpack_signed(residual)
        .wrapping_mul(leaf.multiplier)
        .wrapping_add(leaf.offset)
        .wrapping_add(prediction as i32)
}

/// Splits the samples of a channel into row `y` and the up to two rows before it.
#[inline(always)]
pub(crate) fn rows(data: &mut [i32], w: usize, y: usize) -> (&mut [i32], &[i32], &[i32]) {
    let (before, rest) = data.split_at_mut(y * w);
    let north = if y > 0 { &before[(y - 1) * w..] } else { &[] };
    let north2 = if y > 1 { &before[(y - 2) * w..(y - 1) * w] } else { &[] };
    (&mut rest[..w], north, north2)
}

/// Sets the properties that depend on the neighbours. Those of the sample to the left still have
/// to be there; `properties[9]` has to be 0 at the start of a row.
#[inline(always)]
pub(crate) fn fill_properties(properties: &mut [i32], x: usize, s: &Neighbours, error: i32) {
    let p: &mut [i32; BASE_PROPERTIES - 3] =
        (&mut properties[3..BASE_PROPERTIES]).try_into().unwrap_or_else(|_| unreachable!());
    let previous_gradient = p[6];
    let (nw, n, ne) = (s.nw as i32, s.n as i32, s.ne as i32);
    let west = s.w as i32;
    p[0] = x as i32;
    p[1] = n.wrapping_abs();
    p[2] = west.wrapping_abs();
    p[3] = n;
    p[4] = west;
    p[5] = west.wrapping_sub(previous_gradient);
    p[6] = west.wrapping_add(n).wrapping_sub(nw);
    p[7] = west.wrapping_sub(nw);
    p[8] = nw.wrapping_sub(n);
    p[9] = n.wrapping_sub(ne);
    p[10] = n.wrapping_sub(s.nn as i32);
    p[11] = west.wrapping_sub(s.ww as i32);
    p[12] = error;
}

/// The properties that look at the same place in an earlier channel.
#[inline(always)]
pub(crate) fn reference_properties(reference: &Channel, x: usize, y: usize) -> [i32; 4] {
    let current = reference.row(y);
    let value = i64::from(current[x]);
    let left = if x > 0 { i64::from(current[x - 1]) } else { 0 };
    let (mut top, mut top_left) = (left, left);
    if y > 0 {
        let above = reference.row(y - 1);
        top = i64::from(above[x]);
        if x > 0 {
            top_left = i64::from(above[x - 1]);
        }
    }
    let error = value - i64::from(clamped_gradient(left, top, top_left) as i32);
    [value.abs() as i32, value as i32, error.abs() as i32, error as i32]
}

#[allow(clippy::too_many_arguments)]
fn decode_channel(
    br: &mut BitReader,
    reader: &mut Reader,
    tree: &ChannelTree,
    weighted: &WeightedParams,
    fixed_properties: [i32; 2],
    earlier: &[Channel],
    channel: &mut Channel,
    memory: &Memory,
) -> Result<()> {
    let (w, h) = (channel.w, channel.h);
    if let [Node::Leaf(leaf)] = tree.nodes[..] {
        let cluster = leaf.context as u8;
        if leaf.predictor == PREDICTOR_ZERO {
            if let Some(value) = reader.constant(cluster) {
                channel.data.fill(reconstruct(&leaf, value, 0));
                return Ok(());
            }
            for row in channel.data.chunks_exact_mut(w) {
                br.check()?;
                for sample in row {
                    *sample = reconstruct(&leaf, reader.read_cluster(br, cluster), 0);
                }
            }
            return Ok(());
        }
        if leaf.predictor != PREDICTOR_WEIGHTED {
            for y in 0..h {
                br.check()?;
                let (row, north, north2) = rows(&mut channel.data, w, y);
                for x in 0..w {
                    let s = Neighbours::get(row, north, north2, x);
                    let residual = reader.read_cluster(br, cluster);
                    row[x] = reconstruct(&leaf, residual, predict(leaf.predictor, &s, 0));
                }
            }
            return Ok(());
        }
    }
    if w * h >= 4096 {
        if let Some(table) = tree.lookup_table(PROPERTY_GRADIENT, PREDICTOR_GRADIENT) {
            for y in 0..h {
                br.check()?;
                let (row, north, north2) = rows(&mut channel.data, w, y);
                for x in 0..w {
                    let s = Neighbours::get(row, north, north2, x);
                    let leaf = table.get((s.w + s.n - s.nw) as i32);
                    let residual = reader.read_cluster(br, leaf.context as u8);
                    row[x] = reconstruct(leaf, residual, s.gradient());
                }
            }
            return Ok(());
        }
        if let Some(table) = tree.lookup_table(PROPERTY_WEIGHTED, PREDICTOR_WEIGHTED) {
            let mut state = Weighted::with_memory(weighted, w, memory)?;
            for y in 0..h {
                br.check()?;
                if y > 0 {
                    state.next_row();
                }
                let (row, north, north2) = rows(&mut channel.data, w, y);
                for x in 0..w {
                    let s = Neighbours::get(row, north, north2, x);
                    let (prediction, error) = state.predict(x, &s);
                    let leaf = table.get(error);
                    let residual = reader.read_cluster(br, leaf.context as u8);
                    row[x] = reconstruct(leaf, residual, prediction);
                    state.update(x, row[x]);
                }
            }
            return Ok(());
        }
    }

    // Earlier channels with the same layout, nearest first, as far as the tree looks at them.
    let wanted = tree.properties.saturating_sub(BASE_PROPERTIES).div_ceil(4);
    let references: Vec<&Channel> =
        earlier.iter().rev().filter(|c| c.same_layout(channel)).take(wanted).collect();
    let mut properties = vec![0i32; BASE_PROPERTIES + 4 * wanted];
    properties[..2].copy_from_slice(&fixed_properties);
    let mut state = match tree.weighted {
        true => Some(Weighted::with_memory(weighted, w, memory)?),
        false => None,
    };
    for y in 0..h {
        br.check()?;
        if y > 0 {
            if let Some(state) = &mut state {
                state.next_row();
            }
        }
        properties[2] = y as i32;
        properties[9] = 0;
        let (row, north, north2) = rows(&mut channel.data, w, y);
        for x in 0..w {
            let s = Neighbours::get(row, north, north2, x);
            let mut guess = (0, 0);
            if let Some(state) = &mut state {
                guess = state.predict(x, &s);
            }
            fill_properties(&mut properties, x, &s, guess.1);
            for (reference, out) in
                references.iter().zip(properties[BASE_PROPERTIES..].chunks_exact_mut(4))
            {
                out.copy_from_slice(&reference_properties(reference, x, y));
            }
            let leaf = tree.find(&properties);
            let residual = reader.read_cluster(br, leaf.context as u8);
            let prediction = predict(leaf.predictor, &s, guess.0);
            row[x] = reconstruct(&leaf, residual, prediction);
            if let Some(state) = &mut state {
                state.update(x, row[x]);
            }
        }
    }
    Ok(())
}
