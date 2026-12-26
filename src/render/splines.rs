//! Curves that are drawn on top of a frame.

use super::{tasks3, Plane};
use crate::bits::{unpack_signed, BitReader};
use crate::entropy::Code;
use crate::error::{invalid, Error, Result};
use crate::memory::{Buffer, Memory};
use crate::par;
use crate::vardct::ColorCorrelation;
use std::f32::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

const CONTEXTS: usize = 6;
const POSITION_LIMIT: i64 = 1 << 23;

type Dct = [f32; 32];
type Point = (f32, f32);

/// A spline as stored in the file.
#[derive(Debug)]
struct Quantised {
    start: (i64, i64),
    /// Second-order differences of the control points.
    points: Buffer<(i64, i64)>,
    /// Coefficients of the three colour channels and of the thickness.
    dct: [[i32; 32]; 4],
}

#[derive(Debug)]
pub(crate) struct Splines {
    quant_adjust: i32,
    splines: Buffer<Quantised>,
}

/// A dot of a spline.
struct Segment {
    x: f32,
    y: f32,
    radius: f32,
    inv_sigma: f32,
    intensity: f32,
    color: [f32; 3],
}

impl Splines {
    pub(crate) fn parse(br: &mut BitReader, pixels: usize, memory: &Memory) -> Result<Self> {
        let code = Code::parse(br, CONTEXTS, memory)?;
        let mut reader = code.reader(br, 0);
        let max_points = (pixels / 2).min(1 << 20);
        let count = reader.read(br, 2) as usize;
        if count >= max_points {
            return invalid("too many splines");
        }
        let count = count + 1;
        let mut starts = memory.empty();
        let mut last = (0, 0);
        for i in 0..count {
            br.check()?;
            let (x, y) = (reader.read(br, 1), reader.read(br, 1));
            last = if i == 0 {
                (i64::from(x), i64::from(y))
            } else {
                (last.0 + i64::from(unpack_signed(x)), last.1 + i64::from(unpack_signed(y)))
            };
            check_position(last)?;
            starts.push(last)?;
        }
        let quant_adjust = unpack_signed(reader.read(br, 0));
        let mut total = count;
        let mut splines = memory.empty();
        for &start in &starts {
            br.check()?;
            let count = reader.read(br, 3) as usize;
            total = total.saturating_add(count);
            if total > max_points {
                return invalid("too many control points");
            }
            let mut points = memory.empty();
            for _ in 0..count {
                br.check()?;
                let x = i64::from(unpack_signed(reader.read(br, 4)));
                let y = i64::from(unpack_signed(reader.read(br, 4)));
                if x.abs().max(y.abs()) >= 1 << 30 {
                    return invalid("spline position");
                }
                points.push((x, y))?;
            }
            let mut dct = [[0; 32]; 4];
            for value in dct.iter_mut().flatten() {
                *value = unpack_signed(reader.read(br, 5));
            }
            splines.push(Quantised { start, points, dct })?;
        }
        br.check()?;
        reader.finish()?;
        Ok(Splines { quant_adjust, splines })
    }

    /// Adds the splines to a frame. `pixels` is the size of the frame after upsampling.
    pub(crate) fn draw(
        &self,
        planes: &mut [Plane; 3],
        correlation: &ColorCorrelation,
        pixels: usize,
        threads: usize,
        memory: &Memory,
    ) -> Result<()> {
        let segments = self.segments(correlation, pixels, memory)?;
        let (w, h) = (planes[0].w, planes[0].h);
        if w == 0 {
            return Ok(());
        }
        par::for_each(threads, tasks3(planes), |(y0, mut rows)| {
            let y1 = y0 + rows[0].len() / w;
            for segment in &segments {
                let top = (segment.y - segment.radius).round() as i64;
                let bottom = (segment.y + segment.radius).round() as i64 + 1;
                let top = top.max(y0 as i64);
                let bottom = bottom.min(y1.min(h) as i64);
                for y in top..bottom {
                    segment.draw_row(&mut rows, (y - y0 as i64) as usize * w, w, y as f32);
                }
            }
        });
        Ok(())
    }

    fn segments(
        &self,
        correlation: &ColorCorrelation,
        pixels: usize,
        memory: &Memory,
    ) -> Result<Buffer<Segment>> {
        let pixels = pixels as u64;
        let limit = (1024 * pixels + (1 << 32)).min(1 << 42);
        let mut area = 0u64;
        let mut segments = memory.empty();
        let mut splines = memory.empty();
        for spline in &self.splines {
            let adjust = self.quant_adjust;
            splines.push(spline.dequantise(adjust, correlation, limit, &mut area, memory)?)?;
        }
        if area > (8 * pixels + (1 << 25)).min(1 << 30) {
            return Err(Error::Unsupported("very long or thick splines"));
        }
        for (points, dct) in &splines {
            let points = equally_spaced(&interpolate(points, memory)?, memory)?;
            let length = points.len() as f32 - 2.0 + points[points.len() - 1].1;
            if length <= 0.0 {
                continue;
            }
            for (i, &(point, multiplier)) in points.iter().enumerate() {
                let position = 31.0 * (i as f32 / length).min(1.0);
                let color = [0, 1, 2].map(|c| evaluate(&dct[c], position));
                let sigma = evaluate(&dct[3], position);
                if let Some(segment) = Segment::new(point, multiplier, color, sigma) {
                    segments.push(segment)?;
                }
            }
        }
        Ok(segments)
    }
}

fn check_position((x, y): (i64, i64)) -> Result<()> {
    if x.abs().max(y.abs()) >= POSITION_LIMIT {
        return invalid("spline position");
    }
    Ok(())
}

impl Quantised {
    /// Returns the control points and the coefficients. Adds an estimate of the work to `area`.
    fn dequantise(
        &self,
        quant_adjust: i32,
        correlation: &ColorCorrelation,
        limit: u64,
        area: &mut u64,
        memory: &Memory,
    ) -> Result<(Buffer<Point>, [Dct; 4])> {
        let mut position = self.start;
        let mut delta = (0, 0);
        let mut points = memory.empty();
        points.push((position.0 as f32, position.1 as f32))?;
        let mut length = 0u64;
        for &(x, y) in &self.points {
            delta = (delta.0 + x, delta.1 + y);
            check_position(delta)?;
            length += (delta.0.abs() + delta.1.abs()) as u64;
            position = (position.0 + delta.0, position.1 + delta.1);
            check_position(position)?;
            if delta == (0, 0) {
                return invalid("repeated control point of a spline");
            }
            points.push((position.0 as f32, position.1 as f32))?;
        }
        if length > limit {
            return invalid("spline is too long");
        }

        let adjust = quant_adjust as f32 / 8.0;
        let inv_quant = if adjust >= 0.0 { 1.0 / (1.0 + adjust) } else { 1.0 - adjust };
        const WEIGHTS: [f32; 4] = [0.0042, 0.075, 0.07, 0.3333];
        let mut dct = [[0.0; 32]; 4];
        for ((out, input), weight) in dct.iter_mut().zip(&self.dct).zip(WEIGHTS) {
            for (out, &value) in out.iter_mut().zip(input) {
                *out = value as f32 * weight * inv_quant;
            }
            out[0] *= FRAC_1_SQRT_2;
        }
        let (x_from_y, b_from_y) = (correlation.x_from_y(0), correlation.b_from_y(0));
        for i in 0..32 {
            dct[0][i] += x_from_y * dct[1][i];
            dct[2][i] += b_from_y * dct[1][i];
        }

        let magnitude = |v: &i32| f64::from((inv_quant * (*v as f32).abs()).ceil());
        let sums = [0, 1, 2].map(|c| self.dct[c].iter().map(magnitude).sum::<f64>());
        let largest = sums[1]
            .max(sums[0] + f64::from(x_from_y.abs().ceil()) * sums[1])
            .max(sums[2] + f64::from(b_from_y.abs().ceil()) * sums[1]);
        let log_color = (1.0 + largest).log2().ceil().max(1.0);
        let max_width = (limit as f64 / log_color / length.max(1) as f64).sqrt().ceil();
        let width: f64 =
            self.dct[3].iter().map(|v| magnitude(v).max(1.0).min(max_width).powi(2)).sum();
        *area = area.saturating_add((width * log_color * length as f64) as u64);
        if *area > limit {
            return invalid("splines are too large");
        }
        Ok((points, dct))
    }
}

/// Evaluates a series of cosines at a position from 0 to 31.
fn evaluate(dct: &Dct, position: f32) -> f32 {
    let angle = PI / 32.0 * (position + 0.5);
    dct.iter().enumerate().map(|(i, value)| SQRT_2 * value * (angle * i as f32).cos()).sum()
}

fn mix(a: Point, b: Point, t: f32) -> Point {
    (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
}

fn distance(a: Point, b: Point) -> f32 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}

/// Turns control points into a centripetal Catmull-Rom spline.
fn interpolate(points: &[Point], memory: &Memory) -> Result<Buffer<Point>> {
    const STEPS: usize = 16;
    let n = points.len();
    if n < 2 {
        return memory.collect(points.iter().copied());
    }
    let mut extended = memory.empty();
    extended.push(mix(points[0], points[1], -1.0))?;
    extended.extend_from_slice(points)?;
    extended.push(mix(points[n - 1], points[n - 2], -1.0))?;
    let mut out = memory.empty();
    for p in extended.windows(4) {
        out.push(p[1])?;
        let d = [0, 1, 2].map(|k| distance(p[k], p[k + 1]).sqrt());
        let t = [0.0, d[0], d[0] + d[1]];
        for i in 1..STEPS {
            let position = d[0] + i as f32 / STEPS as f32 * d[1];
            let a = [0, 1, 2].map(|k| mix(p[k], p[k + 1], (position - t[k]) / d[k]));
            let b = [0, 1].map(|k| mix(a[k], a[k + 1], (position - t[k]) / (d[k] + d[k + 1])));
            out.push(mix(b[0], b[1], (position - t[1]) / d[1]))?;
        }
    }
    out.push(points[n - 1])?;
    Ok(out)
}

/// Finds points at a distance of 1 along a line. Each comes with the length it stands for.
fn equally_spaced(points: &[Point], memory: &Memory) -> Result<Buffer<(Point, f32)>> {
    let mut current = points[0];
    let mut out = memory.empty();
    out.push((current, 1.0))?;
    let mut next = 0;
    loop {
        let mut previous = current;
        let mut length = 0.0;
        loop {
            let Some(&point) = points.get(next) else {
                out.push((previous, length))?;
                return Ok(out);
            };
            let step = distance(previous, point);
            if length + step >= 1.0 {
                current = mix(previous, point, (1.0 - length) / step);
                out.push((current, 1.0))?;
                break;
            }
            length += step;
            previous = point;
            next += 1;
        }
    }
}

/// An approximation of the error function.
fn erf(x: f32) -> f32 {
    let a = x.abs();
    let d =
        (((a * 7.773_944e-2 + 2.052_600_2e-4) * a + 2.321_202_2e-1) * a + 2.778_208e-1) * a + 1.0;
    let inv = 1.0 / (d * d);
    (1.0 - inv * inv).copysign(x)
}

impl Segment {
    fn new((x, y): Point, multiplier: f32, color: [f32; 3], sigma: f32) -> Option<Self> {
        let inv_sigma = 1.0 / sigma;
        if !sigma.is_finite() || !inv_sigma.is_finite() || !multiplier.is_finite() {
            return None;
        }
        // Beyond this distance, the spline is invisible.
        let brightest = color.iter().fold(0.01f32, |max, c| max.max((c * multiplier).abs()));
        let radius = (-2.0 * sigma * sigma * (0.1f32.ln() * 5.0 - brightest.ln())).sqrt();
        if !radius.is_finite() {
            return None;
        }
        let intensity = 0.25 * sigma * multiplier;
        Some(Segment { x, y, radius, inv_sigma, intensity, color })
    }

    /// Draws one row. The row starts at index `start` of each of `rows`.
    fn draw_row(&self, rows: &mut [&mut [f32]; 3], start: usize, w: usize, y: f32) {
        let left = ((self.x - self.radius).round() as i64).max(0);
        let right = ((self.x + self.radius).round() as i64 + 1).min(w as i64);
        let dy = y - self.y;
        for x in left..right {
            let dx = x as f32 - self.x;
            let distance = (dx * dx + dy * dy).sqrt();
            let factor = erf((distance * 0.5 + 0.353_553_4) * self.inv_sigma)
                - erf((distance * 0.5 - 0.353_553_4) * self.inv_sigma);
            let intensity = self.intensity * factor * factor;
            for (row, color) in rows.iter_mut().zip(self.color) {
                row[start + x as usize] += color * intensity;
            }
        }
    }
}
