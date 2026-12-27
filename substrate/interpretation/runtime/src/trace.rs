// name: substrate/interpretation/runtime/src/trace.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zone-separated, fixed-capacity zero-allocation `Trace` stores ([`PublicTraceStore`] and
//! `EA-04` [`ConfinedTraceStore`] / [`ConfinedTraceBatch`]) (`#![forbid(unsafe_code)]`,
//! `0 float`, `0 std::fs`, WASM-compatible).
//!
//! Enforces the passive `Trace` root-domain laws:
//! - **Zero per-record heap allocation**: both `CriticalChannel` (`32` pinned slots) and
//!   `RoutineChannel` (`256` ring slots, matching `INGRESS_RING_DEFAULT_CAPACITY`) are
//!   fixed-capacity buffers allocated once at store construction; recording on `Disabled` aborts
//!   allocates strictly `0 B`.
//! - **Zero emission on `Skip` / `Nominal`**: clean `Skip` and `Nominal` hops emit `0` records.
//! - **Non-dropping `CriticalChannel`**: critical records are pinned without silent overwrite;
//!   saturation increments `critical_overflow_count` explicitly.
//! - **Strict two-zone separation**: [`PublicTraceStore`] and [`ConfinedTraceStore`] share zero
//!   buffers or counters. [`ConfinedTraceStore`] is move-only, redacted in `Debug`, and scrubbed
//!   across full capacity on `Drop` and on [`crate::Runtime::lock_broadcast_profile`].

use core::hint::black_box;
use std::fmt;

use liminika_codec::{
    IngressEventKind, IngressSkeletonEntry, Level1ShadowTraceBundle, Level1TraceBundle,
    ShadowIngressSkeletonEntry, ShadowTraceRecord, TraceChannel, TraceProvenanceStatus,
    shadow_status_from_code,
};
use liminika_liminal::{ShadowStatus, scrub_bytes_in_place};

/// Fixed non-dropping pinned slot capacity of `CriticalChannel` (`32 * 64 B = 2,048 B`).
pub const TRACE_CRITICAL_CAPACITY: usize = 32;

/// Fixed bounded coalescing ring capacity of `RoutineChannel` (`256 * 64 B = 16,384 B`, aligned
/// with [`INGRESS_RING_DEFAULT_CAPACITY`] so a full 256-step segment retains every Routine record).
pub const TRACE_ROUTINE_CAPACITY: usize = 256;

/// Default fixed ring capacity for [`PublicIngressRing`] and [`ConfinedIngressRing`]
/// (`256 * 32 B = 8,192 B` allocated once on the heap; `0` stack array staging).
pub const INGRESS_RING_DEFAULT_CAPACITY: usize = 256;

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

#[inline(always)]
fn scrub_ingress_entry(slot: &mut IngressSkeletonEntry) {
    let mut zero_probe = [0u8; 8];
    scrub_bytes_in_place(&mut zero_probe);
    let _ = black_box(&zero_probe);
    *slot = black_box(IngressSkeletonEntry::empty());
    let _ = black_box(&*slot);
}

fn collect_ordered_ingress(
    entries: &[IngressSkeletonEntry],
    len: usize,
    head: usize,
) -> Vec<IngressSkeletonEntry> {
    let cap = entries.len();
    if cap == 0 || len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(len);
    let start = if len == cap { head } else { 0 };
    for i in 0..len {
        let idx = (start + i) % cap;
        out.push(entries[idx]);
    }
    out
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

    /// Clears the active public segment window (`0` heap allocations; retains backing slices and
    /// cumulative `total_emitted` across segments).
    pub(crate) fn clear_segment_window(&mut self) {
        self.critical_len = 0;
        self.routine_len = 0;
        self.routine_head = 0;
        self.critical_overflow_count = 0;
        self.routine_coalesced_count = 0;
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

    /// Packages retained public trace records, `0x0402` ingress skeleton entries, paired `0x0403`
    /// width-4 public shadow ingress entries, and `TraceHeader` replay metadata into a complete
    /// [`Level1ShadowTraceBundle`].
    #[must_use]
    pub fn to_level1_shadow_bundle(
        &self,
        public_base_crc32: u32,
        ingress: Vec<IngressSkeletonEntry>,
        shadow_ingress: Vec<ShadowIngressSkeletonEntry>,
        decay_unit_sec: u32,
        header_flags: u8,
    ) -> Level1ShadowTraceBundle {
        Level1ShadowTraceBundle {
            base: self.to_level1_bundle(public_base_crc32, ingress),
            shadow_ingress,
            decay_unit_sec,
            header_flags,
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

/// Fixed-capacity `0`-alloc public-zone [`ShadowIngressSkeletonEntry`] ring buffer (`0` confined
/// entries; paired at identical capacity with [`PublicIngressRing`]).
///
/// Allocates its backing slice once on the heap via `vec![...; cap].into_boxed_slice()` (`0`
/// inline stack array on [`crate::Runtime`], `0 B` per-turn heap growth), ensuring every retained
/// `PublicShadow` entry in `0x0402` always retains its matching `0x0403` payload across arbitrary
/// wrap-around.
#[derive(Debug, Clone)]
pub struct PublicShadowIngressRing {
    entries: Box<[ShadowIngressSkeletonEntry]>,
    head: usize,
    len: usize,
    total_recorded: u64,
    dropped_count: u64,
}

impl Default for PublicShadowIngressRing {
    fn default() -> Self {
        Self::new()
    }
}

impl PublicShadowIngressRing {
    /// Allocates a fixed-capacity shadow ingress ring (`INGRESS_RING_DEFAULT_CAPACITY` slots).
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(INGRESS_RING_DEFAULT_CAPACITY)
    }

    /// Allocates a fixed-capacity shadow ingress ring with `capacity.max(1)` slots on the heap.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            entries: vec![ShadowIngressSkeletonEntry::empty(); cap].into_boxed_slice(),
            head: 0,
            len: 0,
            total_recorded: 0,
            dropped_count: 0,
        }
    }

    pub(crate) fn record_prevalidated(&mut self, entry: ShadowIngressSkeletonEntry) {
        let cap = self.entries.len();
        self.entries[self.head] = entry;
        self.head = (self.head + 1) % cap;
        self.total_recorded = self.total_recorded.saturating_add(1);
        if self.len < cap {
            self.len += 1;
        } else {
            self.dropped_count = self.dropped_count.saturating_add(1);
        }
    }

    /// Returns the fixed slot capacity of this shadow ingress ring.
    #[inline(always)]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    /// Returns the number of currently retained shadow entries (`0..=self.capacity()`).
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero public shadow ingress entries are retained.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns cumulative public shadow ingress entries recorded since construction.
    #[inline(always)]
    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Returns cumulative public shadow ingress entries overwritten due to wrap-around.
    #[inline(always)]
    #[must_use]
    pub const fn dropped_count(&self) -> u64 {
        self.dropped_count
    }

    pub(crate) fn clear_segment_window(&mut self) {
        self.head = 0;
        self.len = 0;
        self.dropped_count = 0;
    }

    /// Exports retained shadow entries with `step_index >= min_step_index` in chronological order.
    #[must_use]
    pub fn snapshot_from_step(&self, min_step_index: u64) -> Vec<ShadowIngressSkeletonEntry> {
        let cap = self.entries.len();
        if cap == 0 || self.len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.len);
        let start = if self.len == cap { self.head } else { 0 };
        for i in 0..self.len {
            let entry = self.entries[(start + i) % cap];
            if entry.step_index >= min_step_index {
                out.push(entry);
            }
        }
        out
    }
}

/// Fixed-capacity `0`-alloc public-zone [`IngressSkeletonEntry`] ring buffer (`0` confined entries;
/// strictly `0`-bit non-interfering under confined activity).
///
/// Allocates its backing slice and equal-capacity [`PublicShadowIngressRing`] once directly on the
/// heap via `vec![...; cap].into_boxed_slice()` (`0` stack staging, `0 B` per-turn heap growth),
/// maintains monotonic `dropped_count`, and exports entries in strict oldest-to-newest
/// chronological order with exact `0x0402`<->`0x0403` `step_index` bijection even after wrap-around.
#[derive(Debug, Clone)]
pub struct PublicIngressRing {
    entries: Box<[IngressSkeletonEntry]>,
    head: usize,
    len: usize,
    total_recorded: u64,
    dropped_count: u64,
    shadow: PublicShadowIngressRing,
}

impl Default for PublicIngressRing {
    fn default() -> Self {
        Self::new()
    }
}

impl PublicIngressRing {
    /// Allocates a fixed-capacity public ingress ring (`INGRESS_RING_DEFAULT_CAPACITY` slots).
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(INGRESS_RING_DEFAULT_CAPACITY)
    }

    /// Allocates a fixed-capacity public ingress ring and paired shadow ingress ring with
    /// `capacity.max(1)` slots directly on the heap (`0` stack staging).
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            entries: vec![IngressSkeletonEntry::empty(); cap].into_boxed_slice(),
            head: 0,
            len: 0,
            total_recorded: 0,
            dropped_count: 0,
            shadow: PublicShadowIngressRing::with_capacity(cap),
        }
    }

    /// Records one committed single-space public-zone [`IngressSkeletonEntry`] with strictly `0 B`
    /// heap allocation, stamping its public-zone-isolated `step_index`.
    ///
    /// Rejects [`IngressEventKind::PublicShadow`] fail-closed (returns `false` without mutation);
    /// width-4 public shadow turns must record atomically through [`Self::record_shadow`].
    pub fn record(&mut self, mut entry: IngressSkeletonEntry) -> bool {
        if entry.event_kind == IngressEventKind::PublicShadow {
            return false;
        }
        entry.step_index = self.total_recorded;
        if entry.validate().is_err() {
            return false;
        }
        let cap = self.entries.len();
        self.entries[self.head] = entry;
        self.head = (self.head + 1) % cap;
        self.total_recorded = self.total_recorded.saturating_add(1);
        if self.len < cap {
            self.len += 1;
        } else {
            self.dropped_count = self.dropped_count.saturating_add(1);
        }
        true
    }

    /// Atomically validates and records one [`IngressEventKind::PublicShadow`] header (`0x0402`)
    /// paired with its lossless [`ShadowIngressSkeletonEntry`] (`0x0403`) at identical
    /// `step_index`, strictly with `0 B` heap allocation and `INV-11` zero-mutation on failure.
    pub fn record_shadow(
        &mut self,
        mut entry: IngressSkeletonEntry,
        mut shadow: ShadowIngressSkeletonEntry,
    ) -> bool {
        if entry.event_kind != IngressEventKind::PublicShadow {
            return false;
        }
        let step_index = self.total_recorded;
        entry.step_index = step_index;
        shadow.step_index = step_index;
        if entry.validate().is_err()
            || shadow.validate().is_err()
            || entry.now_unix_sec != shadow.now_unix_sec
            || entry.hop_budget != shadow.hop_budget
        {
            return false;
        }
        let cap = self.entries.len();
        self.entries[self.head] = entry;
        self.head = (self.head + 1) % cap;
        self.total_recorded = self.total_recorded.saturating_add(1);
        if self.len < cap {
            self.len += 1;
        } else {
            self.dropped_count = self.dropped_count.saturating_add(1);
        }
        self.shadow.record_prevalidated(shadow);
        true
    }

    /// Borrows the paired fixed-capacity [`PublicShadowIngressRing`].
    #[inline(always)]
    #[must_use]
    pub const fn shadow_ring(&self) -> &PublicShadowIngressRing {
        &self.shadow
    }

    /// Exports all retained `0x0403` shadow ingress entries whose companion `0x0402` header is
    /// still retained in this ring (guaranteeing exact 1:1 `step_index` bijection with zero
    /// orphans even after ring wrap-around).
    #[must_use]
    pub fn snapshot_shadow_entries(&self) -> Vec<ShadowIngressSkeletonEntry> {
        let cap = self.entries.len();
        if cap == 0 || self.len == 0 {
            return Vec::new();
        }
        let start = if self.len == cap { self.head } else { 0 };
        let min_step = self.entries[start].step_index;
        self.shadow.snapshot_from_step(min_step)
    }

    /// Returns the fixed slot capacity of this ring.
    #[inline(always)]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    /// Returns the number of currently retained entries (`0..=self.capacity()`).
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero public ingress entries have been recorded.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns cumulative committed public ingress entries recorded since construction.
    #[inline(always)]
    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Returns the count of oldest entries overwritten due to ring wrap-around.
    #[inline(always)]
    #[must_use]
    pub const fn dropped_count(&self) -> u64 {
        self.dropped_count
    }

    /// Returns `true` iff no entry has ever been overwritten (`dropped_count == 0`), meaning
    /// [`Self::snapshot_entries`] covers the complete public history from step `0`.
    #[inline(always)]
    #[must_use]
    pub const fn is_complete_from_genesis(&self) -> bool {
        self.dropped_count == 0
    }

    /// Clears the active public ingress segment window (`0` heap allocations; retains backing
    /// slices and monotonic `total_recorded` so `step_index` remains continuous across segments).
    pub(crate) fn clear_segment_window(&mut self) {
        self.head = 0;
        self.len = 0;
        self.dropped_count = 0;
        self.shadow.clear_segment_window();
    }

    /// Exports all retained public ingress entries in strict oldest-to-newest chronological order.
    #[must_use]
    pub fn snapshot_entries(&self) -> Vec<IngressSkeletonEntry> {
        collect_ordered_ingress(&self.entries, self.len, self.head)
    }
}

/// Move-only, redacted, zero-scrubbing confined ingress snapshot batch (`EA-04`).
///
/// Never returns a raw `Vec` across the `EA-04-2` boundary; callers inspect entries via
/// [`Self::entry_at`] or copy into a caller-owned slice via [`Self::copy_into`].
///
/// ```compile_fail,E0599
/// use liminika_runtime::ConfinedIngressBatch;
///
/// fn cannot_clone(batch: ConfinedIngressBatch) {
///     let _ = batch.clone();
/// }
/// ```
pub struct ConfinedIngressBatch {
    entries: Vec<IngressSkeletonEntry>,
    total_recorded: u64,
    dropped_count: u64,
}

impl ConfinedIngressBatch {
    /// Returns the number of confined ingress entries in this batch.
    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when this batch holds zero confined ingress entries.
    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the confined [`IngressSkeletonEntry`] at chronological `index`.
    #[inline(always)]
    #[must_use]
    pub fn entry_at(&self, index: usize) -> Option<IngressSkeletonEntry> {
        self.entries.get(index).copied()
    }

    /// Copies up to `dst.len()` confined ingress entries in chronological order into `dst`.
    #[must_use]
    pub fn copy_into(&self, dst: &mut [IngressSkeletonEntry]) -> usize {
        let count = self.entries.len().min(dst.len());
        dst[..count].copy_from_slice(&self.entries[..count]);
        count
    }

    /// Returns cumulative confined entries recorded before this snapshot was taken.
    #[inline(always)]
    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Returns cumulative confined entries overwritten by wrap-around before this snapshot.
    #[inline(always)]
    #[must_use]
    pub const fn dropped_count(&self) -> u64 {
        self.dropped_count
    }

    /// Returns `true` iff zero confined ingress entries were dropped before this snapshot.
    #[inline(always)]
    #[must_use]
    pub const fn is_complete_from_genesis(&self) -> bool {
        self.dropped_count == 0
    }

    /// Deterministically scrubs every slot across the full allocated vector capacity.
    pub fn zero_scrub(&mut self) {
        let cap = self.entries.capacity();
        self.entries.resize(cap, IngressSkeletonEntry::empty());
        for slot in &mut self.entries {
            scrub_ingress_entry(slot);
        }
        self.entries.clear();
        self.total_recorded = 0;
        self.dropped_count = 0;
    }
}

impl fmt::Debug for ConfinedIngressBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedIngressBatch([REDACTED])")
    }
}

impl Drop for ConfinedIngressBatch {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

/// Move-only, fixed-capacity `0`-alloc confined-zone [`IngressSkeletonEntry`] ring (`EA-04`).
///
/// Strictly separated from [`PublicIngressRing`] and [`crate::Runtime`]'s `RuntimeObservableState`
/// (`INV-09`). Scrubs every slot across full fixed capacity on [`Drop`] and on
/// [`crate::Runtime::lock_broadcast_profile`].
///
/// ```compile_fail,E0599
/// use liminika_runtime::ConfinedIngressRing;
///
/// fn cannot_clone(ring: ConfinedIngressRing) {
///     let _ = ring.clone();
/// }
/// ```
pub struct ConfinedIngressRing {
    entries: Box<[IngressSkeletonEntry]>,
    head: usize,
    len: usize,
    total_recorded: u64,
    dropped_count: u64,
}

impl Default for ConfinedIngressRing {
    fn default() -> Self {
        Self::new()
    }
}

impl ConfinedIngressRing {
    /// Allocates a fixed-capacity confined ingress ring (`INGRESS_RING_DEFAULT_CAPACITY` slots).
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(INGRESS_RING_DEFAULT_CAPACITY)
    }

    /// Allocates a fixed-capacity confined ingress ring with `capacity.max(1)` slots directly on
    /// the heap (`0` stack staging).
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            entries: vec![IngressSkeletonEntry::empty(); cap].into_boxed_slice(),
            head: 0,
            len: 0,
            total_recorded: 0,
            dropped_count: 0,
        }
    }

    /// Records one committed confined-zone [`IngressSkeletonEntry`] with strictly `0 B` heap
    /// allocation, stamping its confined-zone-isolated `step_index`.
    pub fn record(&mut self, mut entry: IngressSkeletonEntry) -> bool {
        if entry.event_kind == IngressEventKind::PublicShadow {
            return false;
        }
        entry.step_index = self.total_recorded;
        if entry.validate().is_err() {
            return false;
        }
        let cap = self.entries.len();
        self.entries[self.head] = entry;
        self.head = (self.head + 1) % cap;
        self.total_recorded = self.total_recorded.saturating_add(1);
        if self.len < cap {
            self.len += 1;
        } else {
            self.dropped_count = self.dropped_count.saturating_add(1);
        }
        true
    }

    /// Returns the fixed slot capacity of this confined ring.
    #[inline(always)]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    /// Returns the number of currently retained confined entries (`0..=self.capacity()`).
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero confined ingress entries are retained.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns cumulative confined entries recorded since construction or last [`Self::zero_scrub`].
    #[inline(always)]
    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Returns cumulative confined entries overwritten by wrap-around.
    #[inline(always)]
    #[must_use]
    pub const fn dropped_count(&self) -> u64 {
        self.dropped_count
    }

    /// Returns `true` iff zero confined entries have been dropped since construction or scrub.
    #[inline(always)]
    #[must_use]
    pub const fn is_complete_from_genesis(&self) -> bool {
        self.dropped_count == 0
    }

    /// Snapshots all retained confined ingress entries in oldest-to-newest chronological order into
    /// an `EA-04` [`ConfinedIngressBatch`].
    #[must_use]
    pub fn snapshot_batch(&self) -> ConfinedIngressBatch {
        ConfinedIngressBatch {
            entries: collect_ordered_ingress(&self.entries, self.len, self.head),
            total_recorded: self.total_recorded,
            dropped_count: self.dropped_count,
        }
    }

    /// Deterministically zeroes every slot across full fixed capacity and resets all counters
    /// (invoked on `Drop`, `Runtime::new_public_in_memory`, and `Runtime::lock_broadcast_profile`).
    pub fn zero_scrub(&mut self) {
        for slot in self.entries.iter_mut() {
            scrub_ingress_entry(slot);
        }
        self.head = 0;
        self.len = 0;
        self.total_recorded = 0;
        self.dropped_count = 0;
    }
}

impl fmt::Debug for ConfinedIngressRing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedIngressRing([REDACTED])")
    }
}

impl Drop for ConfinedIngressRing {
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

        // RoutineChannel coalesces deterministically past TRACE_ROUTINE_CAPACITY (256) records.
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

    #[test]
    fn ingress_rings_preserve_chronological_wraparound_dropped_count_and_ea04_scrub() {
        let mut pub_ring = PublicIngressRing::with_capacity(4);
        assert!(pub_ring.is_empty());
        assert!(pub_ring.is_complete_from_genesis());
        assert_eq!(pub_ring.capacity(), 4);

        for i in 0..10u32 {
            let mut e = IngressSkeletonEntry::empty();
            e.now_unix_sec = 1_000 + u64::from(i);
            e.space_id = i;
            e.query_sig = 0xAA00 + i;
            assert!(pub_ring.record(e));
        }
        assert_eq!(pub_ring.len(), 4);
        assert_eq!(pub_ring.total_recorded(), 10);
        assert_eq!(pub_ring.dropped_count(), 6);
        assert!(!pub_ring.is_complete_from_genesis());

        let ordered = pub_ring.snapshot_entries();
        assert_eq!(ordered.len(), 4);
        for (idx, entry) in ordered.iter().enumerate() {
            let expected = 6 + idx as u64;
            assert_eq!(entry.step_index, expected);
            assert_eq!(entry.space_id, expected as u32);
            assert_eq!(entry.now_unix_sec, 1_000 + expected);
        }

        let mut conf_ring = ConfinedIngressRing::with_capacity(3);
        assert_eq!(format!("{conf_ring:?}"), "ConfinedIngressRing([REDACTED])");
        for i in 0..5u32 {
            let mut e = IngressSkeletonEntry::empty();
            e.now_unix_sec = 2_000 + u64::from(i);
            e.space_id = 10 + i;
            e.event_kind = liminika_codec::IngressEventKind::LocalConfined;
            assert!(conf_ring.record(e));
        }
        assert_eq!(conf_ring.len(), 3);
        assert_eq!(conf_ring.total_recorded(), 5);
        assert_eq!(conf_ring.dropped_count(), 2);
        assert!(!conf_ring.is_complete_from_genesis());

        let batch = conf_ring.snapshot_batch();
        assert_eq!(format!("{batch:?}"), "ConfinedIngressBatch([REDACTED])");
        assert_eq!(batch.len(), 3);
        assert_eq!(batch.total_recorded(), 5);
        assert_eq!(batch.dropped_count(), 2);
        assert!(!batch.is_complete_from_genesis());
        assert_eq!(batch.entry_at(0).map(|e| e.step_index), Some(2));
        assert_eq!(batch.entry_at(2).map(|e| e.step_index), Some(4));
        let mut dst = [IngressSkeletonEntry::empty(); 3];
        assert_eq!(batch.copy_into(&mut dst), 3);
        assert_eq!(dst[0].space_id, 12);
        assert_eq!(dst[2].space_id, 14);
        drop(batch);

        conf_ring.zero_scrub();
        assert!(conf_ring.is_empty());
        assert_eq!(conf_ring.total_recorded(), 0);
        assert_eq!(conf_ring.dropped_count(), 0);
        assert!(conf_ring.is_complete_from_genesis());
        assert!(conf_ring.snapshot_batch().is_empty());
    }

    #[test]
    fn shadow_ingress_ring_wraparound_atomic_reject_and_bijection() {
        use liminika_codec::ShadowBranchSkeleton;
        use liminika_kernel::KernelInput;

        let mut pub_ring = PublicIngressRing::with_capacity(4);
        assert_eq!(pub_ring.shadow_ring().capacity(), 4);
        assert!(pub_ring.shadow_ring().is_empty());

        // Bare `record` rejects PublicShadow without mutating either ring.
        let mut bare_shadow = IngressSkeletonEntry::empty();
        bare_shadow.event_kind = IngressEventKind::PublicShadow;
        assert!(!pub_ring.record(bare_shadow));
        assert_eq!(pub_ring.total_recorded(), 0);
        assert_eq!(pub_ring.shadow_ring().total_recorded(), 0);

        // ConfinedIngressRing also rejects PublicShadow.
        let mut conf_ring = ConfinedIngressRing::with_capacity(4);
        assert!(!conf_ring.record(bare_shadow));
        assert_eq!(conf_ring.total_recorded(), 0);

        // `record_shadow` rejects invalid shadow entry or mismatched timestamp atomically (INV-11).
        let empty_bad_sh = ShadowIngressSkeletonEntry::empty();
        assert!(!pub_ring.record_shadow(bare_shadow, empty_bad_sh));
        assert_eq!(pub_ring.total_recorded(), 0);
        assert_eq!(pub_ring.shadow_ring().total_recorded(), 0);

        let make_shadow = |ts: u64, space_id: u32, cost: u32| {
            let mut ing = IngressSkeletonEntry::empty();
            ing.now_unix_sec = ts;
            ing.space_id = space_id;
            ing.query_sig = 0x1000 + space_id;
            ing.event_kind = IngressEventKind::PublicShadow;
            ing.hop_budget = 4;

            let mut sh = ShadowIngressSkeletonEntry::empty();
            sh.now_unix_sec = ts;
            sh.branch_count = 1;
            sh.active_mask = 0b0001;
            sh.hop_budget = 4;
            sh.branches[0] = ShadowBranchSkeleton::from_public_branch_input(
                space_id,
                0x1000 + space_id,
                cost,
                700 + space_id,
                false,
                &KernelInput::empty(),
            );
            (ing, sh)
        };

        let (bad_ing, mut mismatch_sh) = make_shadow(1_000, 0, 10);
        mismatch_sh.now_unix_sec = 9_999;
        assert!(!pub_ring.record_shadow(bad_ing, mismatch_sh));
        assert_eq!(pub_ring.total_recorded(), 0);
        assert_eq!(pub_ring.shadow_ring().total_recorded(), 0);

        // Wrap around capacity=4 across 12 interleaved single-space and PublicShadow turns:
        // steps 0,2,4,6,8,10 are PublicShadow; steps 1,3,5,7,9,11 are PublicNominal.
        // Retained window is steps 8, 9, 10, 11 -> snapshot_shadow_entries MUST return strictly
        // steps 8 and 10 (zero orphans from steps 4, 6; zero missing payloads).
        for step in 0..12u32 {
            let ts = 2_000 + u64::from(step);
            if step % 2 == 0 {
                let (ing, sh) = make_shadow(ts, step % 3, 10 + step);
                assert!(pub_ring.record_shadow(ing, sh));
            } else {
                let mut ing = IngressSkeletonEntry::empty();
                ing.now_unix_sec = ts;
                ing.space_id = step % 3;
                ing.event_kind = IngressEventKind::PublicNominal;
                assert!(pub_ring.record(ing));
            }
        }

        assert_eq!(pub_ring.total_recorded(), 12);
        assert_eq!(pub_ring.dropped_count(), 8);
        assert_eq!(pub_ring.shadow_ring().total_recorded(), 6);
        assert_eq!(pub_ring.shadow_ring().dropped_count(), 2);
        assert_eq!(pub_ring.shadow_ring().len(), 4);

        let retained_ing = pub_ring.snapshot_entries();
        let retained_sh = pub_ring.snapshot_shadow_entries();
        assert_eq!(retained_ing.len(), 4);
        assert_eq!(retained_ing[0].step_index, 8);
        assert_eq!(retained_ing[3].step_index, 11);
        assert_eq!(retained_sh.len(), 2);
        assert_eq!(retained_sh[0].step_index, 8);
        assert_eq!(retained_sh[1].step_index, 10);
        assert_eq!(retained_sh[0].now_unix_sec, retained_ing[0].now_unix_sec);
        assert_eq!(retained_sh[1].now_unix_sec, retained_ing[2].now_unix_sec);
    }
}
