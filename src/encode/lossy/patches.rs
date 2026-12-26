//! Finds small shapes that occur more than once on a plain background, such as letters. They are
//! stored once in a frame of their own, and the other frame refers to them.

use crate::bits::half_to_f32;
use crate::encode::bits::{f32_to_half, pack_signed, BitWriter};
use crate::encode::entropy::{self, Token};
use crate::encode::headers::{Frame, FrameHeader, Region};
use crate::encode::{lossless, Effort};
use crate::modular::Channel;
use crate::render::Plane;
use std::collections::HashMap;

/// Side of the squares that have to be plain for being a background.
const SIDE: usize = 4;
/// Largest width and height of a shape.
const MAX_SIZE: usize = 32;
/// How far a background extends from a plain square.
const REACH: usize = 50;
/// Where the frame with the shapes is stored.
const REFERENCE: u32 = 3;
/// Differences that shapes may have while still counting as the same
const TOLERANCE: [f32; 3] = [0.01615, 0.08875, 0.1922];
const CONTEXTS: usize = 10;

/// How much colours differ to the eye.
fn difference(a: [f32; 3], b: [f32; 3]) -> f32 {
    30.0 * (a[0] - b[0]).abs() + 3.0 * (a[1] - b[1]).abs() + (a[2] - b[2]).abs()
}

struct Shape {
    w: usize,
    h: usize,
    /// Differences from the background
    samples: Vec<[f32; 3]>,
    /// Where it occurs
    places: Vec<(usize, usize)>,
    /// Position in the frame of shapes
    x: usize,
    y: usize,
}

/// The image as colours, without padding.
struct Image {
    w: usize,
    h: usize,
    colors: Vec<[f32; 3]>,
}

impl Image {
    fn new([x, y, b]: &[Plane; 3], w: usize, h: usize) -> Self {
        let mut colors = Vec::with_capacity(w * h);
        for ((x, y), b) in
            x.data.chunks(x.w).zip(y.data.chunks(y.w)).zip(b.data.chunks(b.w)).take(h)
        {
            colors.extend(x[..w].iter().zip(y).zip(b).map(|((&x, &y), &b)| [x, y, b]));
        }
        Image { w, h, colors }
    }

    /// Calls `f` for the pixels around another one.
    #[inline(always)]
    fn around(&self, at: usize, mut f: impl FnMut(usize)) {
        let (x, y) = (at % self.w, at / self.w);
        for y in y.saturating_sub(1)..(y + 2).min(self.h) {
            for x in x.saturating_sub(1)..(x + 2).min(self.w) {
                f(y * self.w + x);
            }
        }
    }

    /// Pixels of plain areas.
    fn seeds(&self) -> Vec<u32> {
        let (columns, rows) = (self.w / SIDE, self.h / SIDE);
        let mut out = Vec::new();
        for row in 1..rows.saturating_sub(1) {
            for column in 1..columns.saturating_sub(1) {
                let first = (row * self.w + column) * SIDE;
                let color = self.colors[first];
                let same = |at: usize| {
                    self.colors[at].iter().zip(&color).all(|(a, b)| (a - b).abs() <= 1e-4)
                };
                let mut square = (0..SIDE * SIDE).map(|i| first + i / SIDE * self.w + i % SIDE);
                if !square.clone().all(same) {
                    continue;
                }
                let corner = first - SIDE * self.w - SIDE;
                let nearby = (0..9).map(|i| corner + (i / 3 * self.w + i % 3) * SIDE);
                if nearby.filter(|&at| same(at)).count() >= 8 {
                    out.extend(square.by_ref().map(|at| at as u32));
                }
            }
        }
        out
    }

    /// For each pixel of a background, a pixel that has the background's colour. Others have
    /// `u32::MAX`.
    fn background(&self) -> Option<Vec<u32>> {
        let mut queue = self.seeds();
        if queue.is_empty() {
            return None;
        }
        let mut source = vec![u32::MAX; self.colors.len()];
        queue.iter().for_each(|&at| source[at as usize] = at);
        let mut next = 0;
        while let Some(&at) = queue.get(next) {
            next += 1;
            let from = source[at as usize];
            let (from_x, from_y) = (from as usize % self.w, from as usize / self.w);
            let color = self.colors[from as usize];
            self.around(at as usize, |at| {
                let distance = (at % self.w).abs_diff(from_x) + (at / self.w).abs_diff(from_y);
                if source[at] == u32::MAX
                    && distance <= REACH
                    && difference(color, self.colors[at]) <= 0.8
                {
                    source[at] = from;
                    queue.push(at as u32);
                }
            });
        }
        Some(source)
    }

    /// Finds the shapes. `limit` is the largest sample that can be stored.
    fn shapes(&self, limit: [f32; 3]) -> Vec<Shape> {
        let Some(background) = self.background() else { return Vec::new() };
        let mut found: HashMap<(usize, Vec<[i8; 3]>), Shape> = HashMap::new();
        let mut visited: Vec<bool> = background.iter().map(|&from| from != u32::MAX).collect();
        let mut stack = Vec::new();
        for start in 0..visited.len() {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            stack.push(start);
            let (mut left, mut right) = (start % self.w, start % self.w);
            let (top, mut bottom) = (start / self.w, start / self.w);
            let mut color = None;
            let mut plain = true;
            while let Some(at) = stack.pop() {
                let (x, y) = (at % self.w, at / self.w);
                left = left.min(x);
                right = right.max(x);
                bottom = bottom.max(y);
                self.around(at, |at| {
                    if background[at] != u32::MAX {
                        let new = self.colors[background[at] as usize];
                        plain &= difference(new, *color.get_or_insert(new)) <= 0.03;
                    } else if !visited[at] {
                        visited[at] = true;
                        stack.push(at);
                    }
                });
            }
            let Some(color) = color.filter(|_| plain) else { continue };
            let (w, h) = (right - left + 1, bottom - top + 1);
            if w > MAX_SIZE || h > MAX_SIZE {
                continue;
            }
            // The colour itself has to be close by.
            let rows = top.saturating_sub(2)..(bottom + 3).min(self.h);
            let columns = left.saturating_sub(2)..(right + 3).min(self.w);
            let mut near = rows.flat_map(|y| &self.colors[y * self.w..][columns.clone()]);
            if !near.any(|&other| difference(color, other) <= 0.03) {
                continue;
            }
            let rows = (top..=bottom).flat_map(|y| &self.colors[y * self.w..][left..=right]);
            let samples: Vec<[f32; 3]> =
                rows.map(|v| std::array::from_fn(|c| v[c] - color[c])).collect();
            let fits = |v: &[f32; 3]| (0..3).all(|c| v[c].abs() < limit[c]);
            let rounded: Vec<[i8; 3]> = samples
                .iter()
                .map(|v| std::array::from_fn(|c| (v[c] / TOLERANCE[c]) as i8))
                .collect();
            let faint = rounded.iter().flatten().all(|v| v.unsigned_abs() < 2);
            if faint || !samples.iter().all(fits) {
                continue;
            }
            let shape = || Shape { w, h, samples, places: Vec::new(), x: 0, y: 0 };
            found.entry((w, rounded)).or_insert_with(shape).places.push((left, top));
        }
        let mut shapes: Vec<Shape> =
            found.into_values().filter(|shape| shape.places.len() > 1).collect();
        if shapes.iter().all(|shape| shape.w * shape.h < 20) {
            shapes.clear();
        }
        // Similar heights next to each other. The first place makes the order unique.
        shapes.sort_unstable_by_key(|s| (std::cmp::Reverse((s.h, s.w)), s.places[0]));
        shapes
    }
}

/// Arranges shapes in rows, and returns the size of the frame that has them all.
fn arrange(shapes: &mut [Shape]) -> (usize, usize) {
    let area: usize = shapes.iter().map(|shape| shape.w * shape.h).sum();
    let width = ((area as f32).sqrt() * 1.05) as usize + 1;
    let width = shapes.iter().fold(width, |width, shape| width.max(shape.w));
    let (mut x, mut y, mut height) = (0, 0, 0);
    for shape in shapes {
        if x + shape.w > width {
            x = 0;
            y += height;
            height = 0;
        }
        (shape.x, shape.y) = (x, y);
        x += shape.w;
        height = height.max(shape.h);
    }
    (width, y + height)
}

/// The frame with the shapes, and how the image refers to it.
pub(super) struct Patches {
    pub(super) frame: Frame,
    shapes: Vec<Shape>,
    alpha: bool,
}

impl Patches {
    /// Finds repeated shapes in an image of `w` times `h` pixels and removes them.
    pub(super) fn extract(
        planes: &mut [Plane; 3],
        (w, h): (usize, usize),
        distance: f32,
        effort: Effort,
        alpha: bool,
        threads: usize,
    ) -> Option<Self> {
        // Step sizes for X, Y and B; they are written as half precision floats.
        let finest = [1.0 / 65536.0, 1.0 / 4096.0, 1.0 / 4096.0];
        let steps: [f32; 3] = std::array::from_fn(|c| {
            let step = finest[c] * (1.0 + [23.0, 14.0, 14.0][c] * distance);
            half_to_f32(f32_to_half(step * 128.0).into()) / 128.0
        });
        let limit = std::array::from_fn(|c| (steps[c] * 8000.0).min(TOLERANCE[c] * 127.0));
        let mut shapes = Image::new(planes, w, h).shapes(limit);
        if shapes.is_empty() {
            return None;
        }
        let (width, height) = arrange(&mut shapes);

        // Channels are Y, X, and the difference of B from Y.
        let empty = |_| Channel {
            data: vec![0; width * height].into(),
            ..Channel::new(width, height, 0, 0)
        };
        let mut channels: Vec<Channel> = (0..3 + usize::from(alpha)).map(empty).collect();
        for shape in &shapes {
            for (i, sample) in shape.samples.iter().enumerate() {
                let at = (shape.y + i / shape.w) * width + shape.x + i % shape.w;
                let [x, y, b]: [i32; 3] =
                    std::array::from_fn(|c| (sample[c] / steps[c]).round() as i32);
                channels[0].data[at] = y;
                channels[1].data[at] = x;
                channels[2].data[at] = b - y;
                let stored = [x, y, b];
                for &(left, top) in &shape.places {
                    for (c, plane) in planes.iter_mut().enumerate() {
                        let at = (top + i / shape.w) * plane.w + left + i % shape.w;
                        plane.data[at] -= stored[c] as f32 * steps[c];
                    }
                }
            }
        }
        let region = Region { x: 0, y: 0, w: width, h: height };
        let sections = lossless::sections_of(
            (width, height),
            Some(steps),
            3,
            |part| channels.iter().map(|channel| channel.crop(part)).collect(),
            &lossless::settings(effort),
            threads,
        );
        let header = FrameHeader {
            reference_only: Some(REFERENCE),
            xyb: true,
            region: Some(region),
            ..FrameHeader::modular(alpha)
        };
        Some(Patches { frame: Frame { header, sections }, shapes, alpha })
    }

    /// Writes where to draw which shape.
    pub(super) fn write(&self, out: &mut BitWriter) {
        let mut tokens = vec![Token::new(0, self.shapes.len() as u32)];
        let mut add = |context: usize, value: usize| tokens.push(Token::new(context, value as u32));
        for shape in &self.shapes {
            add(1, REFERENCE as usize);
            add(3, shape.x);
            add(3, shape.y);
            add(2, shape.w - 1);
            add(2, shape.h - 1);
            add(7, shape.places.len() - 1);
            let mut previous = None;
            for &(x, y) in &shape.places {
                match previous {
                    None => {
                        add(4, x);
                        add(4, y);
                    }
                    Some((old_x, old_y)) => {
                        add(6, pack_signed(x as i32 - old_x as i32) as usize);
                        add(6, pack_signed(y as i32 - old_y as i32) as usize);
                    }
                }
                previous = Some((x, y));
                // Gets added to the colours, and doesn't change the alpha channel.
                add(5, 2);
                if self.alpha {
                    add(5, 0);
                }
            }
        }
        let settings = entropy::Settings { configs: 7, lz77_chain: 0, thorough: true };
        entropy::write_stream(tokens, CONTEXTS, 0, settings, out);
    }
}
