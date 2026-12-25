//! Bit reader and the basic number codes of the headers.

use crate::error::{invalid, Error, Result};

/// Reads bits from least to most significant.
///
/// Reading past the end yields zeros; callers find out with [`BitReader::check`].
#[derive(Clone)]
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    /// Next byte to load. Runs past `data.len()` when reading beyond the end.
    pos: usize,
    buf: u64,
    /// Number of valid bits in `buf`.
    count: u32,
}

/// One of the four alternatives of a `U32` field.
#[derive(Clone, Copy)]
pub(crate) enum Dist {
    Val(u32),
    /// `Bits(n, offset)`: n bits plus an offset.
    Bits(u32, u32),
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0, buf: 0, count: 0 }
    }

    /// Makes sure at least 56 bits can be peeked.
    #[inline(always)]
    pub(crate) fn refill(&mut self) {
        if let Some(chunk) = self.data.get(self.pos..self.pos + 8) {
            let word = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            self.buf |= word << self.count;
            self.pos += ((63 - self.count) >> 3) as usize;
            self.count |= 56;
        } else {
            self.refill_slow();
        }
    }

    #[cold]
    fn refill_slow(&mut self) {
        while self.count < 56 {
            let byte = self.data.get(self.pos).copied().unwrap_or(0);
            self.buf |= u64::from(byte) << self.count;
            self.pos += 1;
            self.count += 8;
        }
    }

    /// Returns the next `n <= 32` bits. Needs a [`refill`](Self::refill) at most 56 bits ago.
    #[inline(always)]
    pub(crate) fn peek(&self, n: u32) -> u32 {
        (self.buf & ((1u64 << n) - 1)) as u32
    }

    #[inline(always)]
    pub(crate) fn consume(&mut self, n: u32) {
        self.buf >>= n;
        self.count -= n;
    }

    /// Reads `n <= 32` bits.
    #[inline(always)]
    pub(crate) fn read(&mut self, n: u32) -> u32 {
        if self.count < n {
            self.refill();
        }
        let value = self.peek(n);
        self.consume(n);
        value
    }

    pub(crate) fn bool(&mut self) -> bool {
        self.read(1) != 0
    }

    pub(crate) fn u32(&mut self, dists: [Dist; 4]) -> u32 {
        match dists[self.read(2) as usize] {
            Dist::Val(v) => v,
            Dist::Bits(n, offset) => self.read(n).wrapping_add(offset),
        }
    }

    pub(crate) fn u64(&mut self) -> u64 {
        match self.read(2) {
            0 => 0,
            1 => 1 + u64::from(self.read(4)),
            2 => 17 + u64::from(self.read(8)),
            _ => {
                let mut value = u64::from(self.read(12));
                let mut shift = 12;
                while self.bool() {
                    if shift == 60 {
                        value |= u64::from(self.read(4)) << shift;
                        break;
                    }
                    value |= u64::from(self.read(8)) << shift;
                    shift += 8;
                }
                value
            }
        }
    }

    /// Reads an enumeration value.
    pub(crate) fn enumeration(&mut self) -> u32 {
        self.u32([Dist::Val(0), Dist::Val(1), Dist::Bits(4, 2), Dist::Bits(6, 18)])
    }

    /// Reads a half precision float; infinities and NaN are not allowed.
    pub(crate) fn f16(&mut self) -> Result<f32> {
        let bits = self.read(16);
        if (bits >> 10) & 0x1F == 31 {
            return invalid("header number is not finite");
        }
        Ok(half_to_f32(bits))
    }

    pub(crate) fn align(&mut self) -> Result<()> {
        let extra = self.count % 8;
        if self.read(extra) != 0 {
            return invalid("padding bits are not zero");
        }
        Ok(())
    }

    /// Skips the extension fields at the end of a header bundle.
    pub(crate) fn extensions(&mut self) -> Result<()> {
        let mask = self.u64();
        if mask == 0 {
            return Ok(());
        }
        let mut total = 0u64;
        for _ in 0..mask.count_ones() {
            total =
                total.checked_add(self.u64()).ok_or(Error::Invalid("extension size overflows"))?;
        }
        self.skip(total)
    }

    pub(crate) fn skip(&mut self, bits: u64) -> Result<()> {
        let target = (self.bit_pos() as u64)
            .checked_add(bits)
            .filter(|&t| t <= self.data.len() as u64 * 8)
            .ok_or(Error::Truncated)? as usize;
        self.pos = target / 8;
        self.buf = 0;
        self.count = 0;
        self.read((target % 8) as u32);
        Ok(())
    }

    /// Number of bits read so far.
    pub(crate) fn bit_pos(&self) -> usize {
        self.pos * 8 - self.count as usize
    }

    /// Fails if more bits were read than there are.
    pub(crate) fn check(&self) -> Result<()> {
        if self.bit_pos() > self.data.len() * 8 {
            Err(Error::Truncated)
        } else {
            Ok(())
        }
    }

    /// Whether at least `bits` more bits are available.
    pub(crate) fn has(&self, bits: usize) -> bool {
        self.data.len() * 8 >= self.bit_pos().saturating_add(bits)
    }
}

pub(crate) fn half_to_f32(bits: u32) -> f32 {
    let sign = (bits >> 15) & 1;
    let exp = (bits >> 10) & 0x1F;
    let mantissa = bits & 0x3FF;
    if exp == 0 {
        let v = mantissa as f32 / 16_777_216.0;
        return if sign != 0 { -v } else { v };
    }
    let exp32 = if exp == 31 { 255 } else { exp + 112 };
    f32::from_bits((sign << 31) | (exp32 << 23) | (mantissa << 13))
}

/// Maps 0, 1, 2, 3, … to 0, -1, 1, -2, …
#[inline(always)]
pub(crate) fn unpack_signed(value: u32) -> i32 {
    ((value >> 1) ^ (value & 1).wrapping_neg()) as i32
}

pub(crate) fn ceil_log2(value: usize) -> u32 {
    value.next_power_of_two().trailing_zeros()
}
