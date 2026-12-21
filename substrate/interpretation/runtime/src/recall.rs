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

const NO_RECALL_SLOT: u32 = u32::MAX;

#[inline]
fn lookup_sorted_space_idx(sorted_ids: &[SpaceId], space_id: SpaceId) -> Option<usize> {
    let dense_idx = space_id.index();
    if dense_idx < sorted_ids.len() && sorted_ids[dense_idx] == space_id {
        return Some(dense_idx);
    }
    sorted_ids.binary_search(&space_id).ok()
}

fn eval_single_record(rec: RecallRecord, query: RecallQuery) -> Option<RecallEntry> {
    if query.limit == 0 {
        return None;
    }
    if let Some(target_id) = query.space_id
        && rec.space_id != target_id
    {
        return None;
    }
    if let Some(target_tag) = query.space_tag
        && rec.space_tag != target_tag
    {
        return None;
    }
    let min_bands = query.min_matching_bands.min(4);
    let bands = if let Some(sig) = query.locality_sig {
        let m = count_matching_bands(sig, rec.locality_sig);
        if m < min_bands {
            return None;
        }
        m
    } else {
        0
    };
    Some(RecallEntry {
        space_id: rec.space_id,
        locality_sig: rec.locality_sig,
        space_tag: rec.space_tag,
        matching_bands: bands,
        reserved: 0,
    })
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

/// Disposable recall index strictly for public-eligible dormant spaces (`0` confined entries,
/// `0 B` RAM per confined space, `0 alloc` during steady-state turns, `O(1)` dense-prefix /
/// `O(log P)` sparse lookup).
#[derive(Debug, Clone, Default)]
pub struct PublicRecallIndex {
    /// Strictly public-eligible space identifiers sorted ascending (`0 B` per confined space).
    public_ids: Box<[SpaceId]>,
    /// Slot table mapping `public_ids[i]` -> index into `entries` (`NO_RECALL_SLOT` when absent).
    pub_slots: Box<[u32]>,
    entries: Vec<RecallRecord>,
}

impl PublicRecallIndex {
    /// Allocates an empty [`PublicRecallIndex`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            public_ids: Box::new([]),
            pub_slots: Box::new([]),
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

    /// Returns deterministic estimated heap bytes owned by this public recall index (`0 B` per
    /// confined space; strictly invariant under confined churn).
    #[inline]
    #[must_use]
    pub fn estimated_ram_bytes(&self) -> usize {
        self.public_ids.len() * core::mem::size_of::<SpaceId>()
            + self.pub_slots.len() * core::mem::size_of::<u32>()
            + self.entries.capacity() * core::mem::size_of::<RecallRecord>()
    }

    /// Inserts or refreshes a dormant public space entry (`0 alloc` once initialized by
    /// `rebuild_from_dormant`).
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
        if let Some(pub_idx) = lookup_sorted_space_idx(&self.public_ids, space_id) {
            let slot = self.pub_slots[pub_idx];
            if slot != NO_RECALL_SLOT {
                self.entries[slot as usize] = rec;
            } else {
                let new_slot = self.entries.len() as u32;
                self.entries.push(rec);
                self.pub_slots[pub_idx] = new_slot;
            }
            return;
        }
        if self.public_ids.is_empty() {
            if let Some(slot) = self.entries.iter_mut().find(|e| e.space_id == space_id) {
                *slot = rec;
            } else {
                self.entries.push(rec);
            }
        }
    }

    /// Removes `space_id` when it becomes resident or is permanently released (`0 alloc`).
    pub(crate) fn remove(&mut self, space_id: SpaceId) {
        if let Some(pub_idx) = lookup_sorted_space_idx(&self.public_ids, space_id) {
            let slot = self.pub_slots[pub_idx];
            if slot == NO_RECALL_SLOT {
                return;
            }
            let pos = slot as usize;
            self.entries.swap_remove(pos);
            self.pub_slots[pub_idx] = NO_RECALL_SLOT;
            if let Some(moved) = self.entries.get(pos)
                && let Some(moved_idx) = lookup_sorted_space_idx(&self.public_ids, moved.space_id)
            {
                self.pub_slots[moved_idx] = pos as u32;
            }
            return;
        }
        if self.public_ids.is_empty()
            && let Some(pos) = self.entries.iter().position(|e| e.space_id == space_id)
        {
            self.entries.swap_remove(pos);
        }
    }

    /// Queries dormant public spaces deterministically (`matching_bands DESC, epoch DESC, id ASC`).
    /// Direct `by_space_id` queries resolve via the indexed slot table without linear scans.
    #[must_use]
    pub fn query(&self, query: RecallQuery) -> Vec<RecallEntry> {
        if let Some(target_id) = query.space_id
            && !self.public_ids.is_empty()
        {
            let Some(pub_idx) = lookup_sorted_space_idx(&self.public_ids, target_id) else {
                return Vec::new();
            };
            let slot = self.pub_slots[pub_idx];
            if slot == NO_RECALL_SLOT {
                return Vec::new();
            }
            return eval_single_record(self.entries[slot as usize], query)
                .into_iter()
                .collect();
        }
        eval_recall_query(&self.entries, query)
    }

    /// Rebuilds this disposable index strictly from public-eligible dormant spaces (`0` touches of
    /// confined spaces via `graph.public_spaces()`), pre-allocating `entries` capacity so steady-
    /// state turns perform `0` heap allocations.
    pub(crate) fn rebuild_from_dormant(
        &mut self,
        graph: &TopologyGraph,
        dynamic: &DynamicSpaceTable,
        observer: &ObserverIndex,
        is_resident: impl Fn(SpaceId) -> bool,
    ) {
        let mut pub_ids: Vec<SpaceId> = graph.public_spaces().to_vec();
        pub_ids.sort_unstable();
        let pub_count = pub_ids.len();
        self.public_ids = pub_ids.into_boxed_slice();
        self.pub_slots = vec![NO_RECALL_SLOT; pub_count].into_boxed_slice();
        self.entries = Vec::with_capacity(pub_count);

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
            let slot = self.entries.len() as u32;
            self.entries.push(RecallRecord {
                space_id: sid,
                locality_sig: eff_sig,
                space_tag: node.space_tag,
                last_epoch: epoch,
            });
            if let Some(pub_idx) = lookup_sorted_space_idx(&self.public_ids, sid) {
                self.pub_slots[pub_idx] = slot;
            }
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
        scrub_vec_full_capacity(&mut self.entries, zero);
        let mut barrier = [0u8; 8];
        scrub_bytes_in_place(&mut barrier);
    }
}

fn scrub_vec_full_capacity<T: Copy>(buf: &mut Vec<T>, zero: T) {
    let cap = buf.capacity();
    buf.clear();
    if cap > 0 {
        buf.resize(cap, zero);
        for slot in buf.iter_mut() {
            *slot = zero;
            let _ = black_box(&*slot);
        }
        buf.clear();
    }
    buf.shrink_to_fit();
}

/// Move-only, `EA-04`-sealed disposable recall index strictly for confined (`local_only` /
/// secret-tainted) dormant spaces.
///
/// Enforces constant-length redacted [`fmt::Debug`], forbids `Clone`/`PartialEq`/`Eq`/`Hash`,
/// zero-overwrites displaced tail slots on `swap_remove`, and zero-scrubs all allocated capacities
/// on [`Drop`] and on [`crate::Runtime::lock_broadcast_profile`]:
///
/// ```compile_fail,E0599
/// use liminika_runtime::ConfinedRecallIndex;
///
/// fn reject_clone(idx: ConfinedRecallIndex) {
///     let _ = idx.clone();
/// }
/// ```
pub struct ConfinedRecallIndex {
    confined_ids: Vec<SpaceId>,
    confined_slots: Vec<u32>,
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
            confined_ids: Vec::new(),
            confined_slots: Vec::new(),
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

    /// Deterministically overwrites every allocated slot (`0..capacity`) across all index buffers
    /// with zeroes through `core::hint::black_box` and `scrub_bytes_in_place`, then releases them
    /// (`0 unsafe`).
    pub fn zero_scrub(&mut self) {
        scrub_vec_full_capacity(&mut self.entries, RecallRecord::zeroed());
        scrub_vec_full_capacity(&mut self.confined_ids, SpaceId(0));
        scrub_vec_full_capacity(&mut self.confined_slots, 0);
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
        if let Some(conf_idx) = lookup_sorted_space_idx(&self.confined_ids, space_id) {
            let slot = self.confined_slots[conf_idx];
            if slot != NO_RECALL_SLOT {
                self.entries[slot as usize] = rec;
            } else {
                let new_slot = self.entries.len() as u32;
                self.entries.push(rec);
                self.confined_slots[conf_idx] = new_slot;
            }
            return;
        }
        if self.confined_ids.is_empty() {
            if let Some(slot) = self.entries.iter_mut().find(|e| e.space_id == space_id) {
                *slot = rec;
            } else {
                self.entries.push(rec);
            }
        }
    }

    pub(crate) fn remove(&mut self, space_id: SpaceId) {
        let (pos, conf_idx) =
            if let Some(ci) = lookup_sorted_space_idx(&self.confined_ids, space_id) {
                let slot = self.confined_slots[ci];
                if slot == NO_RECALL_SLOT {
                    return;
                }
                (slot as usize, Some(ci))
            } else if self.confined_ids.is_empty() {
                let Some(p) = self.entries.iter().position(|e| e.space_id == space_id) else {
                    return;
                };
                (p, None)
            } else {
                return;
            };

        let last_idx = self.entries.len() - 1;
        self.entries.swap(pos, last_idx);
        if pos != last_idx
            && let Some(moved_idx) =
                lookup_sorted_space_idx(&self.confined_ids, self.entries[pos].space_id)
        {
            self.confined_slots[moved_idx] = pos as u32;
        }
        // Strictly zero-overwrite the displaced tail slot BEFORE `pop()` so zero duplicate bits
        // remain in `len..capacity`.
        self.entries[last_idx] = RecallRecord::zeroed();
        let _ = black_box(&self.entries[last_idx]);
        let _ = self.entries.pop();
        if let Some(ci) = conf_idx {
            self.confined_slots[ci] = NO_RECALL_SLOT;
        }
    }

    /// Queries dormant confined spaces deterministically (`matching_bands DESC, epoch DESC, id ASC`)
    /// inside an `EA-04`-sealed [`ConfinedRecallBatch`].
    #[must_use]
    pub fn query(&self, query: RecallQuery) -> ConfinedRecallBatch {
        if let Some(target_id) = query.space_id
            && !self.confined_ids.is_empty()
        {
            let Some(conf_idx) = lookup_sorted_space_idx(&self.confined_ids, target_id) else {
                return ConfinedRecallBatch {
                    entries: Vec::new(),
                };
            };
            let slot = self.confined_slots[conf_idx];
            if slot == NO_RECALL_SLOT {
                return ConfinedRecallBatch {
                    entries: Vec::new(),
                };
            }
            return ConfinedRecallBatch {
                entries: eval_single_record(self.entries[slot as usize], query)
                    .into_iter()
                    .collect(),
            };
        }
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
            self.confined_ids.push(sid);
        }
        let conf_count = self.confined_ids.len();
        self.confined_slots = vec![NO_RECALL_SLOT; conf_count];
        self.entries = Vec::with_capacity(conf_count);

        for ci in 0..conf_count {
            let sid = self.confined_ids[ci];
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
            let epoch = observer
                .local_epoch(sid, TelemetryScope::LocalInclusive)
                .raw();
            let slot = self.entries.len() as u32;
            self.entries.push(RecallRecord {
                space_id: sid,
                locality_sig: eff_sig,
                space_tag: node.space_tag,
                last_epoch: epoch,
            });
            self.confined_slots[ci] = slot;
        }
    }
}

impl Default for ConfinedRecallIndex {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confined_recall_remove_zeroes_displaced_tail_and_updates_slot_index() {
        let mut idx = ConfinedRecallIndex::new();
        idx.confined_ids = vec![SpaceId(10), SpaceId(20), SpaceId(30)];
        idx.confined_slots = vec![NO_RECALL_SLOT; 3];
        idx.entries = Vec::with_capacity(3);

        idx.upsert(SpaceId(10), 0x1111_1111, 1, 1);
        idx.upsert(SpaceId(20), 0x2222_2222, 2, 2);
        idx.upsert(SpaceId(30), 0x3333_3333, 3, 3);
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.confined_slots, vec![0, 1, 2]);

        // Removing middle entry (20) swaps tail (30) into slot 1, zeroes displaced tail, and
        // preserves exact `by_space_id` resolution for moved entry (30).
        idx.remove(SpaceId(20));
        assert_eq!(idx.len(), 2);
        assert_eq!(idx.confined_slots, vec![0, NO_RECALL_SLOT, 1]);
        let found_30 = idx.query(RecallQuery::by_space_id(SpaceId(30)));
        assert_eq!(found_30.len(), 1);
        assert_eq!(found_30.entries()[0].locality_sig, 0x3333_3333);
        assert!(idx.query(RecallQuery::by_space_id(SpaceId(20))).is_empty());

        // Full-capacity scrub clears and shrinks all three internal buffers.
        idx.zero_scrub();
        assert!(idx.is_empty());
        assert_eq!(idx.entries.capacity(), 0);
        assert_eq!(idx.confined_ids.capacity(), 0);
        assert_eq!(idx.confined_slots.capacity(), 0);
    }
}
