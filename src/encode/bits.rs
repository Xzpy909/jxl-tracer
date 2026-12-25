//! Bit writer and the basic number codes of the headers.

use crate::bits::Dist;

/// Writes bits from least to most significant.
#[derive(Clone, Default)]
pub(crate) struct BitWriter {
    data: Vec<u8>,
    buf: u64,
    /// Number of valid bits in `buf`, always less than 8 between calls.
    count: u32,
}

impl BitWriter {
    /// Writes the lowest `n <= 56` bits of `value`. The bits above have to be zero.
    #[inline(always)]
    pub(crate) fn write(&mut self, n: u32, value: u64) {
        debug_assert!(n <= 56 && value >> n == 0);
        self.buf |= value << self.count;
        self.count += n;
        let bytes = self.count / 8;
        self.data.extend_from_slice(&self.buf.to_le_bytes()[..bytes as usize]);
        self.buf = if bytes == 8 { 0 } else { self.buf >> (bytes * 8) };
        self.count %= 8;
    }

    pub(crate) fn bool(&mut self, value: bool) {
        self.write(1, u64::from(value));
    }

    /// Writes a value with the first alternative that can represent it. There has to be one.
    pub(crate) fn u32(&mut self, dists: [Dist; 4], value: u32) {
        for (selector, dist) in dists.into_iter().enumerate() {
            match dist {
                Dist::Val(v) if v == value => {
                    self.write(2, selector as u64);
                    return;
                }
                Dist::Bits(n, offset)
                    if value >= offset && u64::from(value - offset) < 1u64 << n =>
                {
                    self.write(2, selector as u64);
                    self.write(n, u64::from(value - offset));
                    return;
                }
                _ => {}
            }
        }
        debug_assert!(false, "{value} can't be represented");
    }

    pub(crate) fn u64(&mut self, value: u64) {
        match value {
            0 => self.write(2, 0),
            1..=16 => {
                self.write(2, 1);
                self.write(4, value - 1);
            }
            17..=272 => {
                self.write(2, 2);
                self.write(8, value - 17);
            }
            _ => {
                self.write(2, 3);
                self.write(12, value & 0xFFF);
                let mut rest = value >> 12;
                let mut shift = 12;
                while rest > 0 {
                    self.bool(true);
                    let n = if shift == 60 { 4 } else { 8 };
                    self.write(n, rest & ((1 << n) - 1));
                    rest >>= n;
                    shift += 8;
                    if n == 4 {
                        return;
                    }
                }
                self.bool(false);
            }
        }
    }

    pub(crate) fn enumeration(&mut self, value: u32) {
        self.u32([Dist::Val(0), Dist::Val(1), Dist::Bits(4, 2), Dist::Bits(6, 18)], value);
    }

    /// Writes the closest half precision float.
    pub(crate) fn f16(&mut self, value: f32) {
        self.write(16, u64::from(f32_to_half(value)));
    }

    /// Fills up the last byte with zeros.
    pub(crate) fn align(&mut self) {
        if self.count > 0 {
            self.write(8 - self.count, 0);
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.data.len() * 8 + self.count as usize
    }

    pub(crate) fn append(&mut self, other: &BitWriter) {
        if self.count == 0 {
            self.data.extend_from_slice(&other.data);
        } else {
            for &byte in &other.data {
                self.write(8, u64::from(byte));
            }
        }
        self.write(other.count, other.buf);
    }

    /// Returns the bytes; the last one is filled up with zeros.
    pub(crate) fn finish(mut self) -> Vec<u8> {
        self.align();
        self.data
    }
}

/// Rounds to half precision; values that are too large become the largest finite number.
pub(crate) fn f32_to_half(value: f32) -> u16 {
    let sign = ((value.to_bits() >> 16) & 0x8000) as u16;
    let magnitude = value.abs().min(65504.0);
    if value.is_nan() || magnitude < 2f32.powi(-25) {
        return sign;
    }
    if magnitude < 2f32.powi(-14) {
        return sign | (magnitude * 2f32.powi(24)).round() as u16;
    }
    let bits = magnitude.to_bits() + (1 << 12);
    sign | (((bits >> 13) - (112 << 10)).min(0x7BFF)) as u16
}

/// Maps 0, -1, 1, -2, … to 0, 1, 2, 3, …
#[inline(always)]
pub(crate) fn pack_signed(value: i32) -> u32 {
    ((value << 1) ^ (value >> 31)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::{half_to_f32, unpack_signed, BitReader};

    #[test]
    fn numbers_survive() {
        let values =
            [0, 1, 16, 17, 272, 273, 4095, 4096, 1 << 20, (1 << 60) - 1, 1 << 60, u64::MAX];
        let mut out = BitWriter::default();
        for value in values {
            out.u64(value);
        }
        let data = out.finish();
        let mut br = BitReader::new(&data);
        for value in values {
            assert_eq!(br.u64(), value);
        }
    }

    #[test]
    fn half_floats() {
        for bits in (0..0x7C00).chain(0x8000..0xFC00) {
            assert_eq!(f32_to_half(half_to_f32(bits)), bits as u16);
        }
        assert_eq!(f32_to_half(1e9), 0x7BFF);
        assert_eq!(f32_to_half(f32::NAN), 0);
    }

    #[test]
    fn signed_numbers() {
        for value in [0, -1, 1, i32::MIN, i32::MAX] {
            assert_eq!(unpack_signed(pack_signed(value)), value);
        }
    }
}
