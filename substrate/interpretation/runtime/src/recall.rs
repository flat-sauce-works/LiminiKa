// name: substrate/interpretation/runtime/src/recall.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zone-separated disposable dormant-space recall indices ([`PublicRecallIndex`] and `EA-04`
//! [`ConfinedRecallIndex`]) (`#![forbid(unsafe_code)]`, `0 float`, `0 std::fs`, WASM-compatible).
//!
//! Strictly separates public and confined recall metadata into distinct structs and members:
//! - [`PublicRecallIndex`] indexes strictly public-eligible dormant spaces (`0` confined entries;
//!   invariant under confined churn and `0`-bit paired-world non-interference).
//! - [`ConfinedRecallIndex`] is governed by `EA-04`: strictly move-only (no `Clone`, no
//!   auto-derived `Debug`/`PartialEq`/`Eq`/`Hash`), manual constant-length redacted `Debug`
//!   (`"ConfinedRecallIndex([REDACTED])"`), full-capacity `0-unsafe` zero-scrubbing on `Drop` and
//!   on [`crate::Runtime::lock_broadcast_profile`].
//! - Both indices are strictly derived, disposable RAM caches: dropping and rebuilding them from
//!   [`TopologyGraph`] + [`DynamicSpaceTable`] never mutates `.lmnkl` persistence or resident RAM
//!   states.

use core::hint::black_box;
use std::fmt;

use liminika_liminal::scrub_bytes_in_place;

use crate::observer_index::ObserverIndex;
use crate::pager::count_matching_bands;
use crate::telemetry_map::{TelemetryScope, is_space_public_eligible};
use crate::topology_graph::{DynamicSpaceTable, SpaceId, TopologyGraph};

/// Bounded query specification for locating dormant spaces eligible for re-residency (`Copy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RecallQuery {
    /// Optional 4x8-bit locality signature to match against dormant spaces (`>= min_matching_bands`).
    pub locality_sig: Option<u32>,
    /// Optional exact `space_tag` filter.
    pub space_tag: Option<u16>,
    /// Optional exact [`SpaceId`] filter.
    pub space_id: Option<SpaceId>,
    /// Minimum matching 8-bit locality bands (`0..=4`) required when `locality_sig` is `Some`.
    pub min_matching_bands: u8,
    /// Maximum recall candidates returned (`0` yields an empty result).
    pub limit: usize,
}

impl RecallQuery {
    /// Builds a recall query matching dormant spaces by 4x8-bit locality signature.
    #[inline(always)]
    #[must_use]
    pub const fn by_locality_sig(locality_sig: u32, min_matching_bands: u8, limit: usize) -> Self {
        Self {
            locality_sig: Some(locality_sig),
            space_tag: None,
            space_id: None,
            min_matching_bands,
            limit,
        }
    }

    /// Builds a recall query matching dormant spaces by `space_tag`.
    #[inline(always)]
    #[must_use]
    pub const fn by_space_tag(space_tag: u16, limit: usize) -> Self {
        Self {
            locality_sig: None,
            space_tag: Some(space_tag),
            space_id: None,
            min_matching_bands: 0,
            limit,
        }
    }

    /// Builds a recall query matching a specific dormant [`SpaceId`].
    #[inline(always)]
    #[must_use]
    pub const fn by_space_id(space_id: SpaceId) -> Self {
        Self {
            locality_sig: None,
            space_tag: None,
            space_id: Some(space_id),
            min_matching_bands: 0,
            limit: 1,
        }
    }
}

/// Ranked dormant recall candidate returned by [`PublicRecallIndex`] or [`ConfinedRecallIndex`]
/// (`Copy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RecallEntry {
    /// Dormant candidate space identifier.
    pub space_id: SpaceId,
    /// Effective 4x8-bit locality signature (latest dormant pulse or blueprint hint).
    pub locality_sig: u32,
    /// Space classification tag (`BoundaryPulse::space_tag`).
    pub space_tag: u16,
    /// Number of matching 8-bit locality bands (`0..=4`).
    pub matching_bands: u8,
    /// Reserved alignment padding (`0`).
    pub reserved: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RecallRecord {
    space_id: SpaceId,
    locality_sig: u32,
    space_tag: u16,
    last_epoch: u32,
}

impl RecallRecord {
    #[inline(always)]
    const fn zeroed() -> Self {
        Self {
            space_id: SpaceId(0),
            locality_sig: 0,
            space_tag: 0,
            last_epoch: 0,
        }
    }
}

fn eval_recall_query(records: &[RecallRecord], query: RecallQuery) -> Vec<RecallEntry> {
    if query.limit == 0 {
        return Vec::new();
    }
    let min_bands = query.min_matching_bands.min(4);
    let mut ranked: Vec<(u8, u32, RecallEntry)> = Vec::new();
    for &rec in records {
        if let Some(target_id) = query.space_id
            && rec.space_id != target_id
        {
            continue;
        }
        if let Some(target_tag) = query.space_tag
            && rec.space_tag != target_tag
        {
            continue;
        }
        let bands = if let Some(sig) = query.locality_sig {
            let m = count_matching_bands(sig, rec.locality_sig);
            if m < min_bands {
                continue;
            }
            m
        } else {
            0
        };
        ranked.push((
            bands,
            rec.last_epoch,
            RecallEntry {
                space_id: rec.space_id,
                locality_sig: rec.locality_sig,
                space_tag: rec.space_tag,
                matching_bands: bands,
                reserved: 0,
            },
        ));
    }
    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.space_id.cmp(&b.2.space_id))
    });
    ranked.truncate(query.limit);
    ranked.into_iter().map(|(_, _, entry)| entry).collect()
}

/// Disposable recall index strictly for public-eligible dormant spaces (`0` confined entries).
#[derive(Debug, Clone, Default)]
pub struct PublicRecallIndex {
    entries: Vec<RecallRecord>,
}

impl PublicRecallIndex {
    /// Allocates an empty [`PublicRecallIndex`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Returns the count of indexed dormant public spaces.
    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when zero dormant public spaces are indexed.
    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Inserts or refreshes a dormant public space entry.
    pub(crate) fn upsert(
        &mut self,
        space_id: SpaceId,
        locality_sig: u32,
        space_tag: u16,
        last_epoch: u32,
    ) {
        let rec = RecallRecord {
            space_id,
            locality_sig,
            space_tag,
            last_epoch,
        };
        if let Some(slot) = self.entries.iter_mut().find(|e| e.space_id == space_id) {
            *slot = rec;
        } else {
            self.entries.push(rec);
        }
    }

    /// Removes `space_id` when it becomes resident or is permanently released.
    pub(crate) fn remove(&mut self, space_id: SpaceId) {
        if let Some(pos) = self.entries.iter().position(|e| e.space_id == space_id) {
            self.entries.swap_remove(pos);
        }
    }

    /// Queries dormant public spaces deterministically (`matching_bands DESC, epoch DESC, id ASC`).
    #[must_use]
    pub fn query(&self, query: RecallQuery) -> Vec<RecallEntry> {
        eval_recall_query(&self.entries, query)
    }

    /// Rebuilds this disposable index strictly from public-eligible dormant spaces (`0` touches of
    /// confined spaces via `graph.public_spaces()`).
    pub(crate) fn rebuild_from_dormant(
        &mut self,
        graph: &TopologyGraph,
        dynamic: &DynamicSpaceTable,
        observer: &ObserverIndex,
        is_resident: impl Fn(SpaceId) -> bool,
    ) {
        self.entries.clear();
        for &sid in graph.public_spaces() {
            if is_resident(sid) {
                continue;
            }
            let Some(node) = graph.node(sid) else {
                continue;
            };
            let pulse_sig = dynamic.pulse(sid).map_or(0, |p| p.locality_sig);
            let eff_sig = if pulse_sig != 0 {
                pulse_sig
            } else {
                node.locality_sig_hint
            };
            let epoch = observer.local_epoch(sid, TelemetryScope::PublicOnly).raw();
            self.entries.push(RecallRecord {
                space_id: sid,
                locality_sig: eff_sig,
                space_tag: node.space_tag,
                last_epoch: epoch,
            });
        }
    }
}

/// Move-only, `EA-04`-sealed recall candidate batch returned by [`ConfinedRecallIndex::query`]
/// and [`crate::Runtime::recall_confined_dormant`].
///
/// Redacts [`fmt::Debug`] to a constant-length string and zero-scrubs its entire allocated
/// capacity on [`Drop`] (`0 unsafe`).
pub struct ConfinedRecallBatch {
    entries: Vec<RecallEntry>,
}

impl fmt::Debug for ConfinedRecallBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedRecallBatch([REDACTED])")
    }
}

impl Drop for ConfinedRecallBatch {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

impl ConfinedRecallBatch {
    /// Borrows the ranked confined recall candidates (`&[RecallEntry]`).
    #[inline(always)]
    #[must_use]
    pub fn entries(&self) -> &[RecallEntry] {
        &self.entries
    }

    /// Returns the count of matched confined recall candidates.
    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when zero confined recall candidates matched.
    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn zero_scrub(&mut self) {
        let zero = RecallEntry {
            space_id: SpaceId(0),
            locality_sig: 0,
            space_tag: 0,
            matching_bands: 0,
            reserved: 0,
        };
        let cap = self.entries.capacity();
        self.entries.clear();
        if cap > 0 {
            self.entries.resize(cap, zero);
            for slot in &mut self.entries {
                *slot = zero;
                let _ = black_box(&*slot);
            }
            self.entries.clear();
        }
        self.entries.shrink_to_fit();
        let mut barrier = [0u8; 8];
        scrub_bytes_in_place(&mut barrier);
    }
}

/// Move-only, `EA-04`-sealed disposable recall index strictly for confined (`local_only` /
/// secret-tainted) dormant spaces.
///
/// Enforces constant-length redacted [`fmt::Debug`], forbids `Clone`/`PartialEq`/`Eq`/`Hash`,
/// and zero-scrubs its entire allocated capacity on [`Drop`] and on
/// [`crate::Runtime::lock_broadcast_profile`]:
///
/// ```compile_fail,E0599
/// use liminika_runtime::ConfinedRecallIndex;
///
/// fn reject_clone(idx: ConfinedRecallIndex) {
///     let _ = idx.clone();
/// }
/// ```
pub struct ConfinedRecallIndex {
    entries: Vec<RecallRecord>,
}

impl fmt::Debug for ConfinedRecallIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedRecallIndex([REDACTED])")
    }
}

impl Drop for ConfinedRecallIndex {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

impl ConfinedRecallIndex {
    /// Allocates an empty move-only [`ConfinedRecallIndex`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Returns the count of indexed dormant confined spaces.
    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when zero dormant confined spaces are indexed.
    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Deterministically overwrites every allocated slot (`0..capacity`) with zeroes through
    /// `core::hint::black_box` and `scrub_bytes_in_place`, then releases the buffer (`0 unsafe`).
    pub fn zero_scrub(&mut self) {
        let cap = self.entries.capacity();
        self.entries.clear();
        if cap > 0 {
            self.entries.resize(cap, RecallRecord::zeroed());
            for slot in &mut self.entries {
                *slot = RecallRecord::zeroed();
                let _ = black_box(&*slot);
            }
            self.entries.clear();
        }
        self.entries.shrink_to_fit();
        let mut barrier = [0u8; 8];
        scrub_bytes_in_place(&mut barrier);
    }

    pub(crate) fn upsert(
        &mut self,
        space_id: SpaceId,
        locality_sig: u32,
        space_tag: u16,
        last_epoch: u32,
    ) {
        let rec = RecallRecord {
            space_id,
            locality_sig,
            space_tag,
            last_epoch,
        };
        if let Some(slot) = self.entries.iter_mut().find(|e| e.space_id == space_id) {
            *slot = rec;
        } else {
            self.entries.push(rec);
        }
    }

    pub(crate) fn remove(&mut self, space_id: SpaceId) {
        if let Some(pos) = self.entries.iter().position(|e| e.space_id == space_id) {
            let last_idx = self.entries.len() - 1;
            self.entries.swap(pos, last_idx);
            self.entries[last_idx] = RecallRecord::zeroed();
            let _ = black_box(&self.entries[last_idx]);
            let _ = self.entries.pop();
        }
    }

    /// Queries dormant confined spaces deterministically (`matching_bands DESC, epoch DESC, id ASC`)
    /// inside an `EA-04`-sealed [`ConfinedRecallBatch`].
    #[must_use]
    pub fn query(&self, query: RecallQuery) -> ConfinedRecallBatch {
        ConfinedRecallBatch {
            entries: eval_recall_query(&self.entries, query),
        }
    }

    /// Rebuilds this disposable index strictly from confined dormant spaces after scrubbing prior
    /// entries.
    pub(crate) fn rebuild_from_dormant(
        &mut self,
        graph: &TopologyGraph,
        dynamic: &DynamicSpaceTable,
        observer: &ObserverIndex,
        is_resident: impl Fn(SpaceId) -> bool,
    ) {
        self.zero_scrub();
        for idx in 0..graph.len() {
            let sid = SpaceId(idx as u32);
            if is_resident(sid) {
                continue;
            }
            let Some(node) = graph.node(sid) else {
                continue;
            };
            if is_space_public_eligible(
                node.is_local_only,
                node.transitive_tags,
                node.transitive_restrict,
            ) {
                continue;
            }
            let pulse_sig = dynamic.pulse(sid).map_or(0, |p| p.locality_sig);
            let eff_sig = if pulse_sig != 0 {
                pulse_sig
            } else {
                node.locality_sig_hint
            };
            let epoch = observer
                .local_epoch(sid, TelemetryScope::LocalInclusive)
                .raw();
            self.entries.push(RecallRecord {
                space_id: sid,
                locality_sig: eff_sig,
                space_tag: node.space_tag,
                last_epoch: epoch,
            });
        }
    }
}

impl Default for ConfinedRecallIndex {
    fn default() -> Self {
        Self::new()
    }
}
