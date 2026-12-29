// name: substrate/interpretation/runtime/src/retained_trace.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fixed-capacity, zero-allocation public-zone `0x0405` retained-node reference ring
//! ([`PublicRetainedRefRing`], `#![forbid(unsafe_code)]`, `0 float`, `0 std::fs`,
//! WASM-compatible).
//!
//! Pre-allocates `1,024` [`TraceRetainedRefEntry`] slots (`48 KiB`) once on the heap (`Box<[T]>`,
//! `32 B` stack footprint on [`crate::Runtime`]), records strictly public cold `.lmnkb` node
//! digests with `0 B` hot-path allocation, and flags saturation fail-closed instead of silently
//! dropping references (`INV-09` zero confined entries, `INV-11` segment drain atomicity).

use liminika_codec::{MAX_LEVEL1_RETAINED_REFS, TraceRetainedRefEntry};

/// Fixed per-segment slot capacity of [`PublicRetainedRefRing`] (`4` nodes/turn x `256` turns =
/// `1,024` entries, `49,152 B` heap-boxed).
pub const RETAINED_REF_RING_CAPACITY: usize = MAX_LEVEL1_RETAINED_REFS;

/// Fixed-capacity `0`-alloc public-zone `0x0405` retained-node reference ring (`0` confined
/// entries; saturates fail-closed via [`Self::overflow_count`]).
#[derive(Debug, Clone)]
pub struct PublicRetainedRefRing {
    entries: Box<[TraceRetainedRefEntry]>,
    len: usize,
    overflow_count: u64,
}

impl Default for PublicRetainedRefRing {
    fn default() -> Self {
        Self::new()
    }
}

impl PublicRetainedRefRing {
    /// Allocates fixed-capacity public retained-reference slots directly on the heap once (`0`
    /// stack array staging and `0 B` per-turn heap growth thereafter).
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: vec![TraceRetainedRefEntry::empty(); RETAINED_REF_RING_CAPACITY]
                .into_boxed_slice(),
            len: 0,
            overflow_count: 0,
        }
    }

    /// Records one validated public [`TraceRetainedRefEntry`] with strictly `0 B` heap allocation.
    ///
    /// Rejects all-zero `node_blake3` or non-monotonic `step_index` without mutating state. When
    /// the `1,024`-slot segment ceiling is reached, increments `overflow_count` explicitly so
    /// [`crate::Runtime::drain_public_trace_segment`] stamps
    /// `TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED` and replay fails closed.
    pub fn record(&mut self, entry: TraceRetainedRefEntry) -> bool {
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

    /// Returns the number of public retained references currently retained in this segment window.
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero public retained references have been recorded in this segment.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the count of public retained references rejected due to segment saturation (`0`
    /// when unsaturated).
    #[inline(always)]
    #[must_use]
    pub const fn overflow_count(&self) -> u64 {
        self.overflow_count
    }

    /// Borrows all retained public cold-node references in chronological order.
    #[inline(always)]
    #[must_use]
    pub fn entries(&self) -> &[TraceRetainedRefEntry] {
        &self.entries[..self.len]
    }

    /// Snapshots retained public cold-node references into an owned `Vec` for segment sealing.
    #[must_use]
    pub fn snapshot_entries(&self) -> Vec<TraceRetainedRefEntry> {
        self.entries[..self.len].to_vec()
    }

    pub(crate) fn clear_segment_window(&mut self) {
        self.len = 0;
        self.overflow_count = 0;
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PublicRetainedRefRing>();
    assert!(core::mem::size_of::<PublicRetainedRefRing>() <= 32);
};
