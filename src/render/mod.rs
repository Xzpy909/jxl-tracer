//! Turning decoded planes into the final picture.

pub(crate) mod blend;
pub(crate) mod filter;
pub(crate) mod noise;
pub(crate) mod patches;
pub(crate) mod splines;
pub(crate) mod upsample;

use crate::error::Result;
use crate::memory::{Buffer, Memory};
use crate::par;

/// A channel of floating point samples.
#[derive(Debug, Default)]
pub(crate) struct Plane {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) data: Buffer<f32>,
}

impl Plane {
    /// A plane whose memory is not counted, for the encoder.
    pub(crate) fn new(w: usize, h: usize) -> Self {
        Plane { w, h, data: vec![0.0; w * h].into() }
    }

    pub(crate) fn zeros(w: usize, h: usize, memory: &Memory) -> Result<Self> {
        Ok(Plane { w, h, data: memory.zeros(w.saturating_mul(h))? })
    }

    pub(crate) fn copy(&self, memory: &Memory) -> Result<Self> {
        Ok(Plane { w: self.w, h: self.h, data: self.data.copy(memory)? })
    }

    pub(crate) fn row(&self, y: usize) -> &[f32] {
        &self.data[y * self.w..][..self.w]
    }

    pub(crate) fn row_mut(&mut self, y: usize) -> &mut [f32] {
        &mut self.data[y * self.w..][..self.w]
    }

    /// Drops columns on the right and rows at the bottom.
    pub(crate) fn crop(&mut self, w: usize, h: usize) {
        let (w, h) = (w.min(self.w), h.min(self.h));
        if w < self.w {
            for y in 0..h {
                self.data.copy_within(y * self.w..y * self.w + w, y * w);
            }
        }
        self.data.truncate(w * h);
        (self.w, self.h) = (w, h);
    }

    /// Copies the plane and adds a border that mirrors its content.
    pub(crate) fn padded(&self, border: usize, memory: &Memory) -> Result<Plane> {
        let (w, h) = (self.w + 2 * border, self.h + 2 * border);
        Ok(self.pad(border, Plane::zeros(w, h, memory)?))
    }

    /// Like [`padded`](Self::padded), for the encoder.
    pub(crate) fn padded_uncounted(&self, border: usize) -> Plane {
        self.pad(border, Plane::new(self.w + 2 * border, self.h + 2 * border))
    }

    fn pad(&self, border: usize, mut out: Plane) -> Plane {
        for y in 0..out.h {
            let row = self.row(mirror(y as isize - border as isize, self.h));
            let (left, rest) = out.row_mut(y).split_at_mut(border);
            let (centre, right) = rest.split_at_mut(self.w);
            centre.copy_from_slice(row);
            for (i, (left, right)) in left.iter_mut().zip(right).enumerate() {
                *left = row[mirror(i as isize - border as isize, self.w)];
                *right = row[mirror((self.w + i) as isize, self.w)];
            }
        }
        out
    }

    /// Splits the plane into tasks of several rows, along with the index of their first row.
    pub(crate) fn tasks(&mut self) -> impl Iterator<Item = (usize, &mut [f32])> {
        let rows_per_task = par::rows_per_task(self.w);
        let chunk = (self.w * rows_per_task).max(1);
        self.data.chunks_mut(chunk).enumerate().map(move |(i, rows)| (i * rows_per_task, rows))
    }
}

/// Reflects a coordinate outside of `0..size` at the borders.
fn mirror(mut x: isize, size: usize) -> usize {
    let size = size as isize;
    loop {
        if x < 0 {
            x = -x - 1;
        } else if x >= size {
            x = 2 * size - 1 - x;
        } else {
            return x as usize;
        }
    }
}

/// Splits three planes of the same size into tasks of several rows.
pub(crate) fn tasks3(planes: &mut [Plane; 3]) -> Vec<(usize, [&mut [f32]; 3])> {
    let [a, b, c] = planes;
    a.tasks()
        .zip(b.tasks())
        .zip(c.tasks())
        .map(|(((y, a), (_, b)), (_, c))| (y, [a, b, c]))
        .collect()
}
