// name: substrate/interpretation/runtime/src/trace.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zone-separated, fixed-capacity zero-allocation `Trace` stores ([`PublicTraceStore`] and
//! `EA-04` [`ConfinedTraceStore`] / [`ConfinedTraceBatch`]) (`#![forbid(unsafe_code)]`,
//! `0 float`, `0 std::fs`, WASM-compatible).
//!
//! Enforces the passive `Trace` root-domain laws:
//! - **Zero per-record heap allocation**: both `CriticalChannel` (`32` pinned slots) and
//!   `RoutineChannel` (`64` ring slots) are fixed-capacity buffers allocated once at store
//!   construction; recording on `Disabled` aborts allocates strictly `0 B`.
//! - **Zero emission on `Skip` / `Nominal`**: clean `Skip` and `Nominal` hops emit `0` records.
//! - **Non-dropping `CriticalChannel`**: critical records are pinned without silent overwrite;
//!   saturation increments `critical_overflow_count` explicitly.
//! - **Strict two-zone separation**: [`PublicTraceStore`] and [`ConfinedTraceStore`] share zero
//!   buffers or counters. [`ConfinedTraceStore`] is move-only, redacted in `Debug`, and scrubbed
//!   across full capacity on `Drop` and on [`crate::Runtime::lock_broadcast_profile`].

use core::hint::black_box;
use std::fmt;

use liminika_codec::{
    IngressSkeletonEntry, Level1TraceBundle, ShadowTraceRecord, TraceChannel,
    TraceProvenanceStatus, shadow_status_from_code,
};
use liminika_liminal::{ShadowStatus, scrub_bytes_in_place};

/// Fixed non-dropping pinned slot capacity of `CriticalChannel` (`32 * 64 B = 2,048 B`).
pub const TRACE_CRITICAL_CAPACITY: usize = 32;

/// Fixed bounded coalescing ring capacity of `RoutineChannel` (`64 * 64 B = 4,096 B`).
pub const TRACE_ROUTINE_CAPACITY: usize = 64;

/// Returns `true` iff a candidate trace record should be emitted.
///
/// Enforces the passive-domain rule that clean `Skip` and `Nominal` hops (`trace_flags == 0` and
/// `provenance_status == Valid`) emit `0` records (`0` CPU / `0` buffer writes).
#[inline(always)]
#[must_use]
pub const fn should_emit_trace_record(
    shadow_status: ShadowStatus,
    trace_flags: u8,
    provenance_status: TraceProvenanceStatus,
) -> bool {
    let is_quiet_status = matches!(shadow_status, ShadowStatus::Skip | ShadowStatus::Nominal);
    !(is_quiet_status
        && trace_flags == 0
        && matches!(provenance_status, TraceProvenanceStatus::Valid))
}

#[inline(always)]
fn scrub_trace_record(slot: &mut ShadowTraceRecord) {
    let mut zero_probe = [0u8; 8];
    scrub_bytes_in_place(&mut zero_probe);
    let _ = black_box(&zero_probe);
    *slot = black_box(ShadowTraceRecord::empty());
    let _ = black_box(&*slot);
}

fn collect_ordered_records(
    critical: &[ShadowTraceRecord],
    critical_len: usize,
    routine: &[ShadowTraceRecord],
    routine_len: usize,
    routine_head: usize,
) -> Vec<ShadowTraceRecord> {
    let mut out = Vec::with_capacity(critical_len + routine_len);
    out.extend_from_slice(&critical[..critical_len]);
    if routine_len > 0 {
        let start = if routine_len == TRACE_ROUTINE_CAPACITY {
            routine_head
        } else {
            0
        };
        for i in 0..routine_len {
            let idx = (start + i) % TRACE_ROUTINE_CAPACITY;
            out.push(routine[idx]);
        }
    }
    out.sort_by_key(|r| (r.step_index, r.space_id, r.channel));
    out
}

/// Fixed-capacity `0`-alloc public-zone trace store (`0` confined entries; invariant under
/// confined activity).
#[derive(Debug, Clone)]
pub struct PublicTraceStore {
    critical: Box<[ShadowTraceRecord]>,
    routine: Box<[ShadowTraceRecord]>,
    critical_len: usize,
    routine_len: usize,
    routine_head: usize,
    total_emitted: u64,
    critical_overflow_count: u64,
    routine_coalesced_count: u64,
}

impl Default for PublicTraceStore {
    fn default() -> Self {
        Self::new()
    }
}

impl PublicTraceStore {
    /// Allocates fixed-capacity public trace channels directly on the heap once (`~6 KiB`;
    /// zero stack array staging and `0` heap growth thereafter).
    #[must_use]
    pub fn new() -> Self {
        Self {
            critical: vec![ShadowTraceRecord::empty(); TRACE_CRITICAL_CAPACITY].into_boxed_slice(),
            routine: vec![ShadowTraceRecord::empty(); TRACE_ROUTINE_CAPACITY].into_boxed_slice(),
            critical_len: 0,
            routine_len: 0,
            routine_head: 0,
            total_emitted: 0,
            critical_overflow_count: 0,
            routine_coalesced_count: 0,
        }
    }

    /// Records a validated public-zone [`ShadowTraceRecord`] with strictly `0 B` heap allocation.
    ///
    /// Returns `false` without mutating any slot or counter when `rec` represents a quiet
    /// `Skip` / `Nominal` hop or fails wire validation.
    pub fn record(&mut self, rec: ShadowTraceRecord) -> bool {
        let Some(status) = shadow_status_from_code(rec.shadow_status) else {
            return false;
        };
        let Some(prov) = TraceProvenanceStatus::from_code(rec.provenance_status) else {
            return false;
        };
        if !should_emit_trace_record(status, rec.trace_flags, prov) {
            return false;
        }
        if rec.validate().is_err() {
            return false;
        }
        self.total_emitted = self.total_emitted.saturating_add(1);
        if rec.channel == TraceChannel::Critical.code() {
            if self.critical_len < TRACE_CRITICAL_CAPACITY {
                self.critical[self.critical_len] = rec;
                self.critical_len += 1;
            } else {
                self.critical_overflow_count = self.critical_overflow_count.saturating_add(1);
            }
        } else {
            self.routine[self.routine_head] = rec;
            self.routine_head = (self.routine_head + 1) % TRACE_ROUTINE_CAPACITY;
            if self.routine_len < TRACE_ROUTINE_CAPACITY {
                self.routine_len += 1;
            } else {
                self.routine_coalesced_count = self.routine_coalesced_count.saturating_add(1);
            }
        }
        true
    }

    /// Returns total public trace records emitted since construction.
    #[inline(always)]
    #[must_use]
    pub const fn total_emitted(&self) -> u64 {
        self.total_emitted
    }

    /// Returns the count of pinned `CriticalChannel` records (`0..=TRACE_CRITICAL_CAPACITY`).
    #[inline(always)]
    #[must_use]
    pub const fn critical_len(&self) -> usize {
        self.critical_len
    }

    /// Returns the count of retained `RoutineChannel` records (`0..=TRACE_ROUTINE_CAPACITY`).
    #[inline(always)]
    #[must_use]
    pub const fn routine_len(&self) -> usize {
        self.routine_len
    }

    /// Returns cumulative `CriticalChannel` overflow count (`0` unless pinned slots saturated).
    #[inline(always)]
    #[must_use]
    pub const fn critical_overflow_count(&self) -> u64 {
        self.critical_overflow_count
    }

    /// Returns cumulative `RoutineChannel` coalesced/overwritten record count.
    #[inline(always)]
    #[must_use]
    pub const fn routine_coalesced_count(&self) -> u64 {
        self.routine_coalesced_count
    }

    /// Borrows all pinned `CriticalChannel` records in insertion order (zero-copy).
    #[inline(always)]
    #[must_use]
    pub fn critical_records(&self) -> &[ShadowTraceRecord] {
        &self.critical[..self.critical_len]
    }

    /// Exports all retained public records ordered canonically by `(step_index, space_id, channel)`.
    #[must_use]
    pub fn snapshot_records(&self) -> Vec<ShadowTraceRecord> {
        collect_ordered_records(
            &self.critical,
            self.critical_len,
            &self.routine,
            self.routine_len,
            self.routine_head,
        )
    }

    /// Packages retained public trace records with an optional Level-1 ingress skeleton into a
    /// serializable [`Level1TraceBundle`].
    #[must_use]
    pub fn to_level1_bundle(
        &self,
        public_base_crc32: u32,
        ingress: Vec<IngressSkeletonEntry>,
    ) -> Level1TraceBundle {
        Level1TraceBundle {
            public_base_crc32,
            critical_overflow_count: self.critical_overflow_count,
            routine_coalesced_count: self.routine_coalesced_count,
            records: self.snapshot_records(),
            ingress,
        }
    }
}

/// Move-only, redacted, zero-scrubbing confined trace snapshot batch (`EA-04`).
///
/// ```compile_fail,E0599
/// use liminika_runtime::ConfinedTraceBatch;
///
/// fn cannot_clone(batch: ConfinedTraceBatch) {
///     let _ = batch.clone();
/// }
/// ```
pub struct ConfinedTraceBatch {
    records: Vec<ShadowTraceRecord>,
    critical_overflow_count: u64,
    routine_coalesced_count: u64,
}

impl ConfinedTraceBatch {
    /// Returns the number of confined trace records in this batch.
    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Returns `true` when this batch holds zero confined trace records.
    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Returns the confined [`ShadowTraceRecord`] at `index` (copying the `64 B` POD).
    #[inline(always)]
    #[must_use]
    pub fn record_at(&self, index: usize) -> Option<ShadowTraceRecord> {
        self.records.get(index).copied()
    }

    /// Copies up to `dst.len()` confined trace records into caller-owned `dst` and returns the
    /// number of copied records (never returning a raw `Vec` across the `EA-04` boundary).
    #[must_use]
    pub fn copy_into(&self, dst: &mut [ShadowTraceRecord]) -> usize {
        let count = self.records.len().min(dst.len());
        dst[..count].copy_from_slice(&self.records[..count]);
        count
    }

    /// Returns the confined `CriticalChannel` overflow count captured in this batch.
    #[inline(always)]
    #[must_use]
    pub const fn critical_overflow_count(&self) -> u64 {
        self.critical_overflow_count
    }

    /// Returns the confined `RoutineChannel` coalesced count captured in this batch.
    #[inline(always)]
    #[must_use]
    pub const fn routine_coalesced_count(&self) -> u64 {
        self.routine_coalesced_count
    }

    /// Deterministically scrubs every slot across the full allocated vector capacity.
    pub fn zero_scrub(&mut self) {
        let cap = self.records.capacity();
        self.records.resize(cap, ShadowTraceRecord::empty());
        for slot in &mut self.records {
            scrub_trace_record(slot);
        }
        self.records.clear();
        self.critical_overflow_count = 0;
        self.routine_coalesced_count = 0;
    }
}

impl fmt::Debug for ConfinedTraceBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedTraceBatch([REDACTED])")
    }
}

impl Drop for ConfinedTraceBatch {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

/// Move-only, fixed-capacity `0`-alloc confined-zone trace store (`EA-04`).
///
/// Scrubs every slot across full capacity on [`Drop`] and on
/// [`crate::Runtime::lock_broadcast_profile`].
///
/// ```compile_fail,E0599
/// use liminika_runtime::ConfinedTraceStore;
///
/// fn cannot_clone(store: ConfinedTraceStore) {
///     let _ = store.clone();
/// }
/// ```
pub struct ConfinedTraceStore {
    critical: Box<[ShadowTraceRecord]>,
    routine: Box<[ShadowTraceRecord]>,
    critical_len: usize,
    routine_len: usize,
    routine_head: usize,
    total_emitted: u64,
    critical_overflow_count: u64,
    routine_coalesced_count: u64,
}

impl Default for ConfinedTraceStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ConfinedTraceStore {
    /// Allocates fixed-capacity confined trace channels directly on the heap once (`~6 KiB`;
    /// zero stack array staging and `0` heap growth thereafter).
    #[must_use]
    pub fn new() -> Self {
        Self {
            critical: vec![ShadowTraceRecord::empty(); TRACE_CRITICAL_CAPACITY].into_boxed_slice(),
            routine: vec![ShadowTraceRecord::empty(); TRACE_ROUTINE_CAPACITY].into_boxed_slice(),
            critical_len: 0,
            routine_len: 0,
            routine_head: 0,
            total_emitted: 0,
            critical_overflow_count: 0,
            routine_coalesced_count: 0,
        }
    }

    /// Records a validated confined-zone [`ShadowTraceRecord`] with strictly `0 B` heap allocation.
    pub fn record(&mut self, rec: ShadowTraceRecord) -> bool {
        let Some(status) = shadow_status_from_code(rec.shadow_status) else {
            return false;
        };
        let Some(prov) = TraceProvenanceStatus::from_code(rec.provenance_status) else {
            return false;
        };
        if !should_emit_trace_record(status, rec.trace_flags, prov) {
            return false;
        }
        if rec.validate().is_err() {
            return false;
        }
        self.total_emitted = self.total_emitted.saturating_add(1);
        if rec.channel == TraceChannel::Critical.code() {
            if self.critical_len < TRACE_CRITICAL_CAPACITY {
                self.critical[self.critical_len] = rec;
                self.critical_len += 1;
            } else {
                self.critical_overflow_count = self.critical_overflow_count.saturating_add(1);
            }
        } else {
            self.routine[self.routine_head] = rec;
            self.routine_head = (self.routine_head + 1) % TRACE_ROUTINE_CAPACITY;
            if self.routine_len < TRACE_ROUTINE_CAPACITY {
                self.routine_len += 1;
            } else {
                self.routine_coalesced_count = self.routine_coalesced_count.saturating_add(1);
            }
        }
        true
    }

    /// Returns total confined trace records emitted since construction or last [`Self::zero_scrub`].
    #[inline(always)]
    #[must_use]
    pub const fn total_emitted(&self) -> u64 {
        self.total_emitted
    }

    /// Returns pinned confined `CriticalChannel` record count.
    #[inline(always)]
    #[must_use]
    pub const fn critical_len(&self) -> usize {
        self.critical_len
    }

    /// Returns retained confined `RoutineChannel` record count.
    #[inline(always)]
    #[must_use]
    pub const fn routine_len(&self) -> usize {
        self.routine_len
    }

    /// Snapshots all retained confined trace records into an `EA-04` [`ConfinedTraceBatch`].
    #[must_use]
    pub fn snapshot_batch(&self) -> ConfinedTraceBatch {
        ConfinedTraceBatch {
            records: collect_ordered_records(
                &self.critical,
                self.critical_len,
                &self.routine,
                self.routine_len,
                self.routine_head,
            ),
            critical_overflow_count: self.critical_overflow_count,
            routine_coalesced_count: self.routine_coalesced_count,
        }
    }

    /// Deterministically zeroes every slot in both channels across full fixed capacity and resets
    /// all counters (invoked on `Drop` and `BroadcastProfile::lock_broadcast_profile`).
    pub fn zero_scrub(&mut self) {
        for slot in self.critical.iter_mut() {
            scrub_trace_record(slot);
        }
        for slot in self.routine.iter_mut() {
            scrub_trace_record(slot);
        }
        self.critical_len = 0;
        self.routine_len = 0;
        self.routine_head = 0;
        self.total_emitted = 0;
        self.critical_overflow_count = 0;
        self.routine_coalesced_count = 0;
    }
}

impl fmt::Debug for ConfinedTraceStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedTraceStore([REDACTED])")
    }
}

impl Drop for ConfinedTraceStore {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_codec::{TRACE_FLAG_EGRESS_BLOCKED, TRACE_FLAG_RESIDENCY_RELEASE};
    use liminika_liminal::LACUNA_CODE_INTERIOR;

    #[test]
    fn trace_stores_suppress_skip_nominal_pin_critical_coalesce_routine_and_scrub() {
        let mut pub_store = PublicTraceStore::new();
        let mut conf_store = ConfinedTraceStore::new();

        // Quiet Skip and Nominal emit 0 records.
        let mut quiet_skip = ShadowTraceRecord::empty();
        quiet_skip.shadow_status = ShadowStatus::Skip.code();
        assert!(!pub_store.record(quiet_skip));
        let mut quiet_nom = ShadowTraceRecord::empty();
        quiet_nom.shadow_status = ShadowStatus::Nominal.code();
        quiet_nom.outcome_lacuna = LACUNA_CODE_INTERIOR;
        assert!(!pub_store.record(quiet_nom));
        assert_eq!(pub_store.total_emitted(), 0);

        // CriticalChannel pins all 32 slots without overwriting slot 0 on overflow.
        for i in 0..(TRACE_CRITICAL_CAPACITY + 5) {
            let mut rec = ShadowTraceRecord::empty();
            rec.step_index = i as u64;
            rec.space_id = i as u32;
            rec.channel = TraceChannel::Critical.code();
            rec.shadow_status = ShadowStatus::Undefined.code();
            rec.outcome_lacuna = 3;
            rec.trace_flags = TRACE_FLAG_EGRESS_BLOCKED;
            assert!(pub_store.record(rec));
        }
        assert_eq!(pub_store.critical_len(), TRACE_CRITICAL_CAPACITY);
        assert_eq!(pub_store.critical_overflow_count(), 5);
        assert_eq!(pub_store.critical_records()[0].step_index, 0);

        // RoutineChannel coalesces deterministically past 64 records.
        for i in 0..(TRACE_ROUTINE_CAPACITY + 10) {
            let mut rec = ShadowTraceRecord::empty();
            rec.step_index = 100 + i as u64;
            rec.space_id = 1;
            rec.channel = TraceChannel::Routine.code();
            rec.shadow_status = ShadowStatus::Evaluated.code();
            rec.outcome_lacuna = 1;
            rec.selected_slot = 0;
            assert!(pub_store.record(rec));
        }
        assert_eq!(pub_store.routine_len(), TRACE_ROUTINE_CAPACITY);
        assert_eq!(pub_store.routine_coalesced_count(), 10);

        // ConfinedTraceStore redacts Debug, snapshots into ConfinedTraceBatch, and scrubs cleanly.
        let mut conf_rec = ShadowTraceRecord::empty();
        conf_rec.step_index = 9;
        conf_rec.space_id = 4;
        conf_rec.channel = TraceChannel::Critical.code();
        conf_rec.shadow_status = ShadowStatus::Nominal.code();
        conf_rec.trace_flags = TRACE_FLAG_RESIDENCY_RELEASE;
        assert!(conf_store.record(conf_rec));
        assert_eq!(format!("{conf_store:?}"), "ConfinedTraceStore([REDACTED])");
        let batch = conf_store.snapshot_batch();
        assert_eq!(format!("{batch:?}"), "ConfinedTraceBatch([REDACTED])");
        assert_eq!(batch.len(), 1);
        assert_eq!(batch.record_at(0), Some(conf_rec));
        conf_store.zero_scrub();
        assert_eq!(conf_store.total_emitted(), 0);
        assert_eq!(conf_store.critical_len(), 0);
        assert!(conf_store.snapshot_batch().is_empty());
    }
}
