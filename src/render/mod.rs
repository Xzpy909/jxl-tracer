//! Turning decoded planes into the final picture.

pub(crate) mod blend;
pub(crate) mod filter;
pub(crate) mod noise;
pub(crate) mod patches;
pub(crate) mod splines;
pub(crate) mod upsample;

/// Rows that are handed to a thread at once.
const ROWS_PER_TASK: usize = 32;

/// A channel of floating point samples.
#[derive(Clone, Debug, Default)]
pub(crate) struct Plane {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) data: Vec<f32>,
}

impl Plane {
    pub(crate) fn new(w: usize, h: usize) -> Self {
        Plane { w, h, data: vec![0.0; w * h] }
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
    pub(crate) fn padded(&self, border: usize) -> Plane {
        let mut out = Plane {
            w: self.w + 2 * border,
            h: self.h + 2 * border,
            data: Vec::with_capacity((self.w + 2 * border) * (self.h + 2 * border)),
        };
        let (left, right): (Vec<usize>, Vec<usize>) = (0..border)
            .map(|i| {
                let (i, border) = (i as isize, border as isize);
                (mirror(i - border, self.w), mirror(self.w as isize + i, self.w))
            })
            .unzip();
        for y in 0..out.h {
            let row = self.row(mirror(y as isize - border as isize, self.h));
            out.data.extend(left.iter().map(|&x| row[x]));
            out.data.extend_from_slice(row);
            out.data.extend(right.iter().map(|&x| row[x]));
        }
        out
    }

    /// Splits the plane into tasks of several rows, along with the index of their first row.
    pub(crate) fn tasks(&mut self) -> impl Iterator<Item = (usize, &mut [f32])> {
        let chunk = (self.w * ROWS_PER_TASK).max(1);
        self.data.chunks_mut(chunk).enumerate().map(|(i, rows)| (i * ROWS_PER_TASK, rows))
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
