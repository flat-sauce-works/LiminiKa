// name: substrate/interpretation/runtime/src/memory_trace.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fixed-capacity, zero-allocation public-zone `0x0405` memory-reference ring
//! ([`PublicMemoryRefRing`], `#![forbid(unsafe_code)]`, `0 float`, `0 std::fs`, WASM-compatible).
//!
//! Pre-allocates `1,024` [`TraceMemoryRefEntry`] slots (`48 KiB`) once on the heap (`Box<[T]>`,
//! `32 B` stack footprint on [`crate::Runtime`]), records strictly public cold `.lmnkb` node
//! digests with `0 B` hot-path allocation, and flags saturation fail-closed instead of silently
//! dropping references (`INV-09` zero confined entries, `INV-11` segment drain atomicity).

use liminika_codec::{MAX_LEVEL1_MEMORY_REFS, TraceMemoryRefEntry};

/// Fixed per-segment slot capacity of [`PublicMemoryRefRing`] (`4` nodes/turn x `256` turns =
/// `1,024` entries, `49,152 B` heap-boxed).
pub const MEMORY_REF_RING_CAPACITY: usize = MAX_LEVEL1_MEMORY_REFS;

/// Fixed-capacity `0`-alloc public-zone `0x0405` memory reference ring (`0` confined entries;
/// saturates fail-closed via [`Self::overflow_count`]).
#[derive(Debug, Clone)]
pub struct PublicMemoryRefRing {
    entries: Box<[TraceMemoryRefEntry]>,
    len: usize,
    overflow_count: u64,
}

impl Default for PublicMemoryRefRing {
    fn default() -> Self {
        Self::new()
    }
}

impl PublicMemoryRefRing {
    /// Allocates fixed-capacity public memory-reference slots directly on the heap once (`0`
    /// stack array staging and `0 B` per-turn heap growth thereafter).
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: vec![TraceMemoryRefEntry::empty(); MEMORY_REF_RING_CAPACITY]
                .into_boxed_slice(),
            len: 0,
            overflow_count: 0,
        }
    }

    /// Records one validated public [`TraceMemoryRefEntry`] with strictly `0 B` heap allocation.
    ///
    /// Rejects all-zero `node_blake3` or non-monotonic `step_index` without mutating state. When
    /// the `1,024`-slot segment ceiling is reached, increments `overflow_count` explicitly so
    /// [`crate::Runtime::drain_public_trace_segment`] stamps
    /// `TRACE_HEADER_FLAG_MEMORY_REFS_SATURATED` and replay fails closed.
    pub fn record(&mut self, entry: TraceMemoryRefEntry) -> bool {
        if entry.validate().is_err() {
            return false;
        }
        if self.len > 0 && entry.step_index < self.entries[self.len - 1].step_index {
            return false;
        }
        if self.len < self.entries.len() {
            self.entries[self.len] = entry;
            self.len += 1;
            true
        } else {
            self.overflow_count = self.overflow_count.saturating_add(1);
            false
        }
    }

    /// Returns the number of public memory references currently retained in this segment window.
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero public memory references have been recorded in this segment.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the count of public memory references rejected due to segment saturation (`0` when
    /// unsaturated).
    #[inline(always)]
    #[must_use]
    pub const fn overflow_count(&self) -> u64 {
        self.overflow_count
    }

    /// Borrows all retained public memory references in chronological order.
    #[inline(always)]
    #[must_use]
    pub fn entries(&self) -> &[TraceMemoryRefEntry] {
        &self.entries[..self.len]
    }

    /// Snapshots retained public memory references into an owned `Vec` for segment sealing.
    #[must_use]
    pub fn snapshot_entries(&self) -> Vec<TraceMemoryRefEntry> {
        self.entries[..self.len].to_vec()
    }

    pub(crate) fn clear_segment_window(&mut self) {
        self.len = 0;
        self.overflow_count = 0;
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PublicMemoryRefRing>();
    assert!(core::mem::size_of::<PublicMemoryRefRing>() <= 32);
};
