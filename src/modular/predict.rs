//! Predictors of the Modular mode.

use crate::bits::BitReader;
use crate::error::Result;
use crate::memory::{Charge, Memory};

/// The samples around the one being decoded, named after compass directions.
#[derive(Clone, Copy)]
pub(crate) struct Neighbours {
    pub(crate) w: i64,
    pub(crate) n: i64,
    pub(crate) nw: i64,
    pub(crate) ne: i64,
    pub(crate) ww: i64,
    pub(crate) nn: i64,
    pub(crate) nee: i64,
}

impl Neighbours {
    /// `north` and `north2` are the previous rows; empty if there is none.
    #[inline(always)]
    pub(crate) fn get(row: &[i32], north: &[i32], north2: &[i32], x: usize) -> Self {
        let at = |row: &[i32], i: usize| row.get(i).map(|&v| i64::from(v));
        let w = if x > 0 { i64::from(row[x - 1]) } else { at(north, 0).unwrap_or(0) };
        let n = at(north, x).unwrap_or(w);
        let nw = if x > 0 { at(north, x - 1).unwrap_or(w) } else { w };
        let ne = at(north, x + 1).unwrap_or(n);
        let ww = if x > 1 { i64::from(row[x - 2]) } else { w };
        let nn = at(north2, x).unwrap_or(n);
        let nee = at(north, x + 2).unwrap_or(ne);
        Neighbours { w, n, nw, ne, ww, nn, nee }
    }

    #[inline(always)]
    pub(crate) fn gradient(&self) -> i64 {
        clamped_gradient(self.n, self.w, self.nw)
    }
}

#[inline(always)]
pub(crate) fn clamped_gradient(n: i64, w: i64, nw: i64) -> i64 {
    let (min, max) = (n.min(w), n.max(w));
    if nw < min {
        max
    } else if nw > max {
        min
    } else {
        n + w - nw
    }
}

pub(crate) const PREDICTOR_ZERO: u8 = 0;
pub(crate) const PREDICTOR_GRADIENT: u8 = 5;
pub(crate) const PREDICTOR_WEIGHTED: u8 = 6;
pub(crate) const PREDICTOR_COUNT: u32 = 14;

/// Applies a predictor. `weighted` is the result of the weighted predictor.
#[inline(always)]
pub(crate) fn predict(predictor: u8, s: &Neighbours, weighted: i64) -> i64 {
    match predictor {
        1 => s.w,
        2 => s.n,
        3 => (s.w + s.n) / 2,
        4 => {
            let p = s.w + s.n - s.nw;
            if (p - s.w).abs() < (p - s.n).abs() {
                s.w
            } else {
                s.n
            }
        }
        PREDICTOR_GRADIENT => s.gradient(),
        PREDICTOR_WEIGHTED => weighted,
        7 => s.ne,
        8 => s.nw,
        9 => s.ww,
        10 => (s.w + s.nw) / 2,
        11 => (s.nw + s.n) / 2,
        12 => (s.n + s.ne) / 2,
        13 => (6 * s.n - 2 * s.nn + 7 * s.w + s.ww + s.nee + 3 * s.ne + 8) / 16,
        _ => 0,
    }
}

/// Parameters of the weighted predictor.
#[derive(Clone, Debug)]
pub(crate) struct WeightedParams {
    pub(crate) p1: i64,
    pub(crate) p2: i64,
    pub(crate) p3: [i64; 5],
    pub(crate) w: [u32; 4],
}

impl WeightedParams {
    pub(crate) const DEFAULT: WeightedParams =
        WeightedParams { p1: 16, p2: 10, p3: [7, 7, 7, 0, 0], w: [13, 12, 12, 12] };

    pub(crate) fn parse(br: &mut BitReader) -> Self {
        if br.bool() {
            return Self::DEFAULT;
        }
        let mut p = || i64::from(br.read(5));
        WeightedParams {
            p1: p(),
            p2: p(),
            p3: [p(), p(), p(), p(), p()],
            w: std::array::from_fn(|_| br.read(4)),
        }
    }
}

/// `2^24 / (i + 1)`
const RECIPROCALS: [u32; 64] = {
    let mut table = [0; 64];
    let mut i = 0;
    while i < 64 {
        table[i] = (1 << 24) / (i as u32 + 1);
        i += 1;
    }
    table
};

/// State of the weighted predictor, which learns from its errors in the previous row.
pub(crate) struct Weighted<'a> {
    params: &'a WeightedParams,
    width: usize,
    /// Error of each of the four sub-predictors, for the previous and the current row.
    errors: [Vec<[u32; 4]>; 2],
    /// Signed error of the final prediction, for the previous and the current row.
    total: [Vec<i32>; 2],
    predictions: [i64; 4],
    prediction: i64,
    _charge: Charge,
}

impl<'a> Weighted<'a> {
    pub(crate) fn new(params: &'a WeightedParams, width: usize) -> Self {
        Weighted {
            params,
            width,
            errors: [vec![[0; 4]; width + 2], vec![[0; 4]; width + 2]],
            total: [vec![0; width + 2], vec![0; width + 2]],
            predictions: [0; 4],
            prediction: 0,
            _charge: Charge::default(),
        }
    }

    /// Like [`new`](Self::new), but accounts for the memory.
    pub(crate) fn with_memory(
        params: &'a WeightedParams,
        width: usize,
        memory: &Memory,
    ) -> Result<Self> {
        let charge = memory.list::<([u32; 4], i32)>(2 * (width + 2))?;
        Ok(Weighted { _charge: charge, ..Self::new(params, width) })
    }

    /// Has to be called before each row but the first.
    pub(crate) fn next_row(&mut self) {
        self.errors.swap(0, 1);
        self.total.swap(0, 1);
    }

    /// Returns the prediction and the largest neighbouring error.
    #[inline(always)]
    pub(crate) fn predict(&mut self, x: usize, s: &Neighbours) -> (i64, i32) {
        let ne = if x + 1 < self.width { x + 1 } else { x };
        let nw = x.saturating_sub(1);
        let p = self.params;
        let errors = &self.errors[0][..];
        let (e_n, e_ne, e_nw) = (&errors[x], &errors[ne], &errors[nw]);
        let mut weights = [0u32; 4];
        for i in 0..4 {
            let error = e_n[i].wrapping_add(e_ne[i]).wrapping_add(e_nw[i]);
            let shift = (u64::from(error) + 1).ilog2().saturating_sub(5);
            weights[i] = 4 + ((p.w[i] * RECIPROCALS[(error >> shift) as usize & 63]) >> shift);
        }
        let total = &self.total[0][..];
        let te_w = if x == 0 { 0 } else { i64::from(self.total[1][x - 1]) };
        let te_n = i64::from(total[x]);
        let te_nw = i64::from(total[nw]);
        let te_ne = i64::from(total[ne]);
        let mut largest = te_w;
        for error in [te_n, te_nw, te_ne] {
            if error.abs() > largest.abs() {
                largest = error;
            }
        }
        let (n, w, ne, nw, nn) = (s.n << 3, s.w << 3, s.ne << 3, s.nw << 3, s.nn << 3);
        let sum = te_n + te_w;
        self.predictions = [
            w + ne - n,
            n - (((sum + te_ne) * p.p1) >> 5),
            w - (((sum + te_nw) * p.p2) >> 5),
            n - ((te_nw * p.p3[0]
                + te_n * p.p3[1]
                + te_ne * p.p3[2]
                + (nn - n) * p.p3[3]
                + (nw - w) * p.p3[4])
                >> 5),
        ];
        let log = (weights[0] + weights[1] + weights[2] + weights[3]).ilog2() - 4;
        let mut weight_sum = 0;
        let mut acc = 0i64;
        for (weight, prediction) in weights.iter().zip(&self.predictions) {
            let weight = weight >> log;
            weight_sum += weight;
            acc = acc.wrapping_add(prediction.wrapping_mul(i64::from(weight)));
        }
        acc = acc.wrapping_add(i64::from(weight_sum >> 1) - 1);
        let reciprocal = i64::from(RECIPROCALS[(weight_sum - 1) as usize & 63]);
        let mut prediction = acc.wrapping_mul(reciprocal) >> 24;
        // Only trust the average outside the range of the neighbours if errors disagree.
        if ((te_n ^ te_w) | (te_n ^ te_nw)) <= 0 {
            prediction = prediction.min(w.max(ne).max(n)).max(w.min(ne).min(n));
        }
        self.prediction = prediction;
        ((prediction + 3) >> 3, largest as i32)
    }

    /// Records the actual sample value.
    #[inline(always)]
    pub(crate) fn update(&mut self, x: usize, value: i32) {
        let value = i64::from(value) << 3;
        self.total[1][x] = (self.prediction - value) as i32;
        let mut errors = [0u32; 4];
        for (error, prediction) in errors.iter_mut().zip(&self.predictions) {
            *error = ((prediction.wrapping_sub(value).wrapping_abs().wrapping_add(3)) >> 3) as u32;
        }
        self.errors[1][x] = errors;
        for (slot, error) in self.errors[0][x + 1].iter_mut().zip(errors) {
            *slot = slot.wrapping_add(error);
        }
    }
}
