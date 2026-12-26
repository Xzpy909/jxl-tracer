//! Keeps track of the memory that a decoder uses, so that damaged or malicious files cannot make
//! it exceed a limit.
//!
//! Everything whose size depends on the file belongs in a [`Buffer`], or needs a [`Charge`] that
//! is taken before the allocation and lives as long.

use crate::error::{Error, Result};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

#[derive(Debug)]
struct Pool {
    limit: usize,
    used: AtomicUsize,
    /// Whether a request was turned down since the last look.
    refused: AtomicBool,
}

/// The memory that is available to a decoder. Clones share it.
#[derive(Clone, Debug)]
pub(crate) struct Memory(Arc<Pool>);

impl Memory {
    pub(crate) fn new(limit: usize) -> Self {
        Memory(Arc::new(Pool { limit, used: AtomicUsize::new(0), refused: AtomicBool::new(false) }))
    }

    /// For the encoder, which only works on trusted data.
    pub(crate) fn unlimited() -> Self {
        Self::new(usize::MAX)
    }

    fn take(&self, bytes: usize) -> Result<()> {
        let used = &self.0.used;
        let mut old = used.load(Ordering::Relaxed);
        loop {
            let Some(new) = old.checked_add(bytes).filter(|&new| new <= self.0.limit) else {
                self.0.refused.store(true, Ordering::Relaxed);
                return Err(Error::TooLarge);
            };
            match used.compare_exchange_weak(old, new, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Ok(()),
                Err(current) => old = current,
            }
        }
    }

    /// Reserves a number of bytes.
    pub(crate) fn charge(&self, bytes: usize) -> Result<Charge> {
        self.take(bytes)?;
        Ok(Charge { memory: Some(self.clone()), bytes })
    }

    /// Reserves memory for `count` elements.
    pub(crate) fn list<T>(&self, count: usize) -> Result<Charge> {
        self.charge(count.saturating_mul(size_of::<T>()))
    }

    /// An empty buffer.
    pub(crate) fn empty<T>(&self) -> Buffer<T> {
        Buffer { data: Vec::new(), charge: Charge { memory: Some(self.clone()), bytes: 0 } }
    }

    /// A buffer filled with zeros.
    pub(crate) fn zeros<T: Clone + Default>(&self, len: usize) -> Result<Buffer<T>> {
        let charge = self.list::<T>(len)?;
        Ok(Buffer { data: vec![T::default(); len], charge })
    }

    /// A buffer with the items of an iterator.
    pub(crate) fn collect<T>(&self, items: impl ExactSizeIterator<Item = T>) -> Result<Buffer<T>> {
        let charge = self.list::<T>(items.len())?;
        let mut data = Vec::with_capacity(items.len());
        data.extend(items);
        Ok(Buffer { data, charge })
    }

    /// Gives errors their real reason: running out of memory may first show up as something else,
    /// for example as damaged data.
    pub(crate) fn explain<T>(&self, result: Result<T>) -> Result<T> {
        let refused = self.0.refused.swap(false, Ordering::Relaxed);
        result.map_err(|error| if refused { Error::TooLarge } else { error })
    }
}

/// Reserved memory, which is available again when this is dropped. The default is to count
/// nothing, which is what the encoder needs.
#[derive(Debug, Default)]
pub(crate) struct Charge {
    memory: Option<Memory>,
    bytes: usize,
}

impl Charge {
    /// Reserves more.
    pub(crate) fn grow(&mut self, bytes: usize) -> Result<()> {
        if let Some(memory) = &self.memory {
            memory.take(bytes)?;
            self.bytes += bytes;
        }
        Ok(())
    }

    fn shrink(&mut self, bytes: usize) {
        if let Some(memory) = &self.memory {
            memory.0.used.fetch_sub(bytes, Ordering::Relaxed);
            self.bytes -= bytes;
        }
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.shrink(self.bytes);
    }
}

/// A vector whose memory is accounted for. One made from a [`Vec`] is not counted.
///
/// It can't be cloned in the usual way, because there may not be enough memory.
#[derive(Debug)]
pub(crate) struct Buffer<T> {
    data: Vec<T>,
    charge: Charge,
}

impl<T> Buffer<T> {
    #[inline]
    pub(crate) fn push(&mut self, value: T) -> Result<()> {
        if self.data.len() == self.data.capacity() {
            self.reserve(1)?;
        }
        self.data.push(value);
        Ok(())
    }

    pub(crate) fn extend_from_slice(&mut self, values: &[T]) -> Result<()>
    where
        T: Clone,
    {
        self.reserve(values.len())?;
        self.data.extend_from_slice(values);
        Ok(())
    }

    /// Makes space for more elements.
    #[cold]
    fn reserve(&mut self, count: usize) -> Result<()> {
        let old = self.data.capacity();
        let needed = self.data.len().saturating_add(count);
        if needed <= old {
            return Ok(());
        }
        // Both the old and the new memory are in use while the elements move.
        let new = needed.max(2 * old).max(4);
        self.charge.grow(new.saturating_mul(size_of::<T>()))?;
        self.data.reserve_exact(new - self.data.len());
        self.charge.shrink(old * size_of::<T>());
        Ok(())
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        self.data.truncate(len);
    }

    /// Copies the content, using memory from the given source.
    pub(crate) fn copy(&self, memory: &Memory) -> Result<Self>
    where
        T: Clone,
    {
        memory.collect(self.data.iter().cloned())
    }

    /// Hands out the vector, which is no longer counted then.
    pub(crate) fn into_vec(self) -> Vec<T> {
        self.data
    }
}

impl<T> Default for Buffer<T> {
    fn default() -> Self {
        Vec::new().into()
    }
}

impl<T> From<Vec<T>> for Buffer<T> {
    fn from(data: Vec<T>) -> Self {
        Buffer { data, charge: Charge::default() }
    }
}

impl<T> Deref for Buffer<T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        &self.data
    }
}

impl<T> DerefMut for Buffer<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.data
    }
}

impl<'a, T> IntoIterator for &'a Buffer<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.data.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut Buffer<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.data.iter_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn used(memory: &Memory) -> usize {
        memory.0.used.load(Ordering::Relaxed)
    }

    #[test]
    fn everything_is_returned() {
        let memory = Memory::new(100);
        let zeros = memory.zeros::<u32>(10).unwrap();
        let copy = zeros.copy(&memory).unwrap();
        assert_eq!(used(&memory), 80);
        assert_eq!(memory.charge(21).unwrap_err(), Error::TooLarge);
        drop(zeros);
        assert_eq!(copy.into_vec(), [0; 10]);
        assert_eq!(used(&memory), 0);
        assert!(memory.zeros::<u64>(usize::MAX).is_err());
        assert_eq!(used(&memory), 0);
    }

    #[test]
    fn growing_counts_both_copies() {
        let memory = Memory::new(47);
        let mut buffer = memory.empty::<u32>();
        (0..4).for_each(|i| buffer.push(i).unwrap());
        assert_eq!(used(&memory), 16);
        // 16 bytes are in use, and 32 more would be needed for a moment.
        assert_eq!(buffer.push(4).unwrap_err(), Error::TooLarge);
        assert_eq!(buffer[..], [0, 1, 2, 3]);
        assert_eq!(used(&memory), 16);
    }

    #[test]
    fn errors_are_explained_once() {
        let memory = Memory::new(0);
        assert!(memory.charge(1).is_err());
        let damaged: Result<()> = Err(Error::Truncated);
        assert_eq!(memory.explain(damaged.clone()), Err(Error::TooLarge));
        assert_eq!(memory.explain(damaged), Err(Error::Truncated));
    }
}
