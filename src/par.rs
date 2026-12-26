//! Small helpers for spreading work over threads.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// How many rows with `w` samples should be handed to a thread at once. Small images get larger
/// parts, so that the list of parts never takes up a noticeable amount of memory.
pub(crate) fn rows_per_task(w: usize) -> usize {
    (1usize << 14).div_ceil(w.max(1)).max(32)
}

/// Calls `f` for `0..count` and returns the results in order.
pub(crate) fn map<T: Send>(threads: usize, count: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = threads.min(count);
    if threads <= 1 {
        return (0..count).map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let results = Mutex::new((0..count).map(|_| None).collect::<Vec<Option<T>>>());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= count {
                    break;
                }
                let value = f(i);
                if let Ok(mut results) = results.lock() {
                    results[i] = Some(value);
                }
            });
        }
    });
    let results = results.into_inner().unwrap_or_else(|e| e.into_inner());
    results.into_iter().flatten().collect()
}

/// Calls `f` for every item.
pub(crate) fn for_each<T: Send>(threads: usize, items: Vec<T>, f: impl Fn(T) + Sync) {
    let threads = threads.min(items.len());
    if threads <= 1 {
        items.into_iter().for_each(f);
        return;
    }
    let queue = Mutex::new(items.into_iter());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let item = match queue.lock() {
                    Ok(mut queue) => queue.next(),
                    Err(_) => None,
                };
                match item {
                    Some(item) => f(item),
                    None => break,
                }
            });
        }
    });
}

/// Calls `f` for every item and returns the first error.
pub(crate) fn try_for_each<T: Send, E: Send>(
    threads: usize,
    items: Vec<T>,
    f: impl Fn(T) -> Result<(), E> + Sync,
) -> Result<(), E> {
    let error = Mutex::new(None);
    for_each(threads, items, |item| {
        let failed = error.lock().map_or(true, |error| error.is_some());
        if failed {
            return;
        }
        if let Err(e) = f(item) {
            if let Ok(mut error) = error.lock() {
                error.get_or_insert(e);
            }
        }
    });
    match error.into_inner() {
        Ok(Some(e)) => Err(e),
        _ => Ok(()),
    }
}
