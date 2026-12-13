// name: crates/core/src/horizon_map.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic cross-turn unresolved seam bank ([`HorizonMap`], [`HorizonEntry`], [`HorizonMatch`])
//! built directly from `Lv.1` [`liminika_kernel::CutFace`], [`liminika_kernel::EnergyTrace`], and
//! [`liminika_kernel::SeamLink`] (`#![no_std]`, `0 alloc`, `0 float`, `0 unsafe`).
//!
//! Retains unresolved `Predicted` [`liminika_kernel::CutFace`] descriptors (including refined
//! `LatentEcho` syntheses carrying `SYNTH_DOMAIN_BIT`) across turns with guaranteed `-1 LSB` energy
//! decay. When a future turn delivers a matching `Actual` observation, [`HorizonMap::probe_actual`]
//! emits strictly a [`liminika_kernel::SeamLink<liminika_kernel::BridgedLink>`] that cannot
//! authorize external actions or persistent commits until explicitly verified:
//!
//! ```compile_fail,E0277
//! use liminika_core::HorizonMatch;
//! use liminika_kernel::seam::{ActionAuthorized, SeamLink};
//!
//! fn require_action<M: ActionAuthorized>(_: &SeamLink<M>) {}
//!
//! fn deny_unverified_horizon_match(hit: HorizonMatch) {
//!     require_action(&hit.link);
//! }
//! ```

#![deny(missing_docs)]

use core::mem::{align_of, size_of};

use liminika_kernel::{
    BridgedLink, CutFace, CutFaceRaw, EnergyTrace, SeamLink, SeamPolicy, match_bridged_with_energy,
};
use liminika_liminal::{
    Actual, LogicalEpoch, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, Predicted,
    restrict_blocks_egress,
};

use crate::invariants::{
    POD_SIZE_HORIZON_ENTRY, POD_SIZE_HORIZON_SLOT, POD_SIZE_RETENTION_VESSEL, U32_BYTES,
};

/// Compact 8-byte (`#[repr(C)]`, zero implicit padding) concrete retention vessel holding the
/// live decaying energy and birth epoch separately from the immutable `Predicted` [`CutFace`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetentionVessel {
    /// Turn-cadence consumptive energy decay tracker (`4` bytes).
    pub trace: EnergyTrace,
    /// Logical epoch when this hypothesis entered the horizon (`4` bytes).
    pub born_epoch: LogicalEpoch,
}

/// Compact 28-byte (`#[repr(C)]`, zero implicit padding) unresolved `Predicted` hypothesis entry
/// retained inside [`HorizonMap`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HorizonEntry {
    /// Retained virtual `Predicted` [`CutFace`] descriptor (`20` bytes, `align(4)`).
    pub face: CutFace<Predicted>,
    /// Concrete retention vessel owning the live decayed trace and birth epoch (`8` bytes).
    pub vessel: RetentionVessel,
}

impl HorizonEntry {
    /// Reconstructs a persisted [`HorizonEntry`] fail-closed, verifying that `trace` is valid,
    /// active (`level_q7 > 0`), floorless (`floor_q7 == 0`), and never exceeds the initial cut
    /// face energy (`trace.level_q7 <= face.raw().energy_q7`).
    #[inline(always)]
    #[must_use]
    pub const fn from_verified_parts(
        face: CutFace<Predicted>,
        trace: EnergyTrace,
        born_epoch: LogicalEpoch,
    ) -> Option<Self> {
        if !trace.is_valid()
            || trace.level_q7 == 0
            || trace.floor_q7 != 0
            || trace.level_q7 > face.raw().energy_q7
        {
            return None;
        }
        Some(Self {
            face,
            vessel: RetentionVessel { trace, born_epoch },
        })
    }
}

/// Cross-turn match emitted by [`HorizonMap::probe_actual`].
///
/// Carries strictly an unverified [`SeamLink<BridgedLink>`] (`!ActionAuthorized`,
/// `!CommitAuthorized`); callers must still invoke [`SeamLink::verify`] with positive
/// corroboration before any [`liminika_liminal::Clearance`] can be granted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HorizonMatch {
    /// Cross-turn `Actual x Predicted` bridged link pending explicit verification.
    pub link: SeamLink<BridgedLink>,
    /// Remaining hypothesis energy in Q0.7 at the moment of match (`1..=127`).
    pub remaining_energy_q7: u8,
    /// Logical epoch when the retained hypothesis was originally created.
    pub born_epoch: LogicalEpoch,
}

/// Fixed-capacity `#![no_std]` / `0 alloc` cross-turn map of unresolved `Predicted` [`CutFace`]
/// descriptors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HorizonMap<const N: usize> {
    entries: [Option<HorizonEntry>; N],
}

impl<const N: usize> Default for HorizonMap<N> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<const N: usize> HorizonMap<N> {
    /// Creates an empty [`HorizonMap`] with zero retained hypotheses.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            entries: [const { None }; N],
        }
    }

    /// Returns the number of currently active retained `Predicted` hypotheses.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        let mut count = 0usize;
        let mut i = 0usize;
        while i < N {
            if self.entries[i].is_some() {
                count += 1;
            }
            i += 1;
        }
        count
    }

    /// Returns `true` when zero hypotheses are retained.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows retained entry `idx` immutably when `idx < N`.
    #[inline(always)]
    #[must_use]
    pub const fn get(&self, idx: usize) -> Option<&HorizonEntry> {
        if idx < N {
            self.entries[idx].as_ref()
        } else {
            None
        }
    }

    /// Restores a persisted [`HorizonEntry`] directly into slot `idx` fail-closed, preserving
    /// decayed `trace.level_q7`, `born_epoch`, and exact slot index.
    ///
    /// Returns `false` without mutating the map when `idx >= N`, slot `idx` is already occupied,
    /// `entry` fails validation, or another slot already holds `entry.face.raw().channel_id`.
    #[inline]
    #[must_use]
    pub const fn restore_entry(&mut self, idx: usize, entry: HorizonEntry) -> bool {
        if idx >= N
            || self.entries[idx].is_some()
            || !entry.vessel.trace.is_valid()
            || entry.vessel.trace.level_q7 == 0
            || entry.vessel.trace.floor_q7 != 0
            || entry.vessel.trace.level_q7 > entry.face.raw().energy_q7
        {
            return false;
        }
        let target_ch = entry.face.raw().channel_id;
        let mut k = 0usize;
        while k < N {
            if let Some(existing) = self.entries[k]
                && existing.face.raw().channel_id == target_ch
            {
                return false;
            }
            k += 1;
        }
        self.entries[idx] = Some(entry);
        true
    }

    /// Retains an unresolved [`CutFace<Predicted>`] on the horizon for future cross-turn matching.
    ///
    /// Replaces an existing entry with the same `channel_id`, claims an empty slot, or
    /// deterministically evicts the lowest-energy (oldest on tie) hypothesis. Returns `false` if
    /// `N == 0` or `face` has zero energy.
    #[inline]
    pub const fn retain_predicted(
        &mut self,
        face: CutFace<Predicted>,
        epoch: LogicalEpoch,
    ) -> bool {
        let energy = face.raw().energy_q7;
        if N == 0 || energy == 0 {
            return false;
        }
        let channel_id = face.raw().channel_id;
        let entry = HorizonEntry {
            face,
            vessel: RetentionVessel {
                trace: EnergyTrace::new(energy, 0),
                born_epoch: epoch,
            },
        };

        // 1. Update matching `channel_id` in-place.
        let mut i = 0usize;
        while i < N {
            if let Some(existing) = self.entries[i]
                && existing.face.raw().channel_id == channel_id
            {
                self.entries[i] = Some(entry);
                return true;
            }
            i += 1;
        }

        // 2. Claim first empty slot.
        let mut j = 0usize;
        while j < N {
            if self.entries[j].is_none() {
                self.entries[j] = Some(entry);
                return true;
            }
            j += 1;
        }

        // 3. Evict weakest (lowest energy, then oldest `born_epoch`) hypothesis ONLY when the
        //    incoming hypothesis is strictly stronger (monotonic admission: weak noise cannot
        //    evict stronger live hypotheses).
        let mut victim = 0usize;
        let mut k = 1usize;
        while k < N {
            if let (Some(cand), Some(cur)) = (self.entries[k], self.entries[victim]) {
                let weaker = cand.vessel.trace.level_q7 < cur.vessel.trace.level_q7
                    || (cand.vessel.trace.level_q7 == cur.vessel.trace.level_q7
                        && cand.vessel.born_epoch.raw() < cur.vessel.born_epoch.raw());
                if weaker {
                    victim = k;
                }
            }
            k += 1;
        }
        if let Some(cur_victim) = self.entries[victim]
            && energy <= cur_victim.vessel.trace.level_q7
        {
            return false;
        }
        self.entries[victim] = Some(entry);
        true
    }

    /// Evaporates every retained hypothesis by `-1 LSB` minimum (`EnergyTrace::evaporate`) and
    /// automatically reaps entries whose energy reaches `0`, preventing unbounded growth and stale
    /// false triggers. Returns the count of reaped hypotheses.
    #[inline]
    pub const fn tick_decay(&mut self, decay_shift: u8) -> usize {
        let mut reaped = 0usize;
        let mut i = 0usize;
        while i < N {
            if let Some(mut entry) = self.entries[i] {
                entry.vessel.trace.evaporate(decay_shift, 0);
                if entry.vessel.trace.level_q7 == 0 {
                    self.entries[i] = None;
                    reaped += 1;
                } else {
                    self.entries[i] = Some(entry);
                }
            }
            i += 1;
        }
        reaped
    }

    /// Probes all live retained `Predicted` hypotheses against a newly arrived `Actual`
    /// [`CutFace`] under `policy`.
    ///
    /// Applies the live decayed `entry.vessel.trace.level_q7` into [`match_bridged_with_energy`]
    /// so `link.info().link_energy_q7` equals `min(incoming.raw().energy_q7, remaining_energy_q7)`.
    /// Selects the highest-overlap (tie-breaking on highest remaining energy) legal cross-turn
    /// match, consumes that hypothesis from the horizon, and returns [`HorizonMatch`] carrying
    /// strictly [`SeamLink<BridgedLink>`].
    #[inline]
    #[must_use]
    pub const fn probe_actual(
        &mut self,
        incoming: &CutFace<Actual>,
        policy: &SeamPolicy,
    ) -> Option<HorizonMatch> {
        let mut best_idx = N;
        let mut best_link: Option<SeamLink<BridgedLink>> = None;
        let mut best_overlap = 0u8;
        let mut best_energy = 0u8;
        let mut best_born = LogicalEpoch::ZERO;

        let mut i = 0usize;
        while i < N {
            if let Some(entry) = self.entries[i]
                && entry.vessel.trace.level_q7 > 0
                && let Some(link) = match_bridged_with_energy(
                    incoming,
                    &entry.face,
                    entry.vessel.trace.level_q7,
                    policy,
                )
            {
                let info = link.info();
                let egress_conflict = (restrict_blocks_egress(info.combined_restrict)
                    || info.combined_tags.has_any(POLICY_TAG_LOCAL_ONLY))
                    && info.combined_tags.has_any(POLICY_TAG_EGRESS_SINK);
                if egress_conflict {
                    i += 1;
                    continue;
                }
                let ov = info.overlap_bits;
                let en = entry.vessel.trace.level_q7;
                if best_idx == N || ov > best_overlap || (ov == best_overlap && en > best_energy) {
                    best_idx = i;
                    best_link = Some(link);
                    best_overlap = ov;
                    best_energy = en;
                    best_born = entry.vessel.born_epoch;
                }
            }
            i += 1;
        }

        let Some(link) = best_link else {
            return None;
        };
        self.entries[best_idx] = None;
        Some(HorizonMatch {
            link,
            remaining_energy_q7: best_energy,
            born_epoch: best_born,
        })
    }
}

/// Fixed-capacity 32-byte (`#[repr(C, align(4))]`, zero implicit padding) C-safe wire slot for
/// in-place [`HorizonMap`] operations (`0 alloc`, `0 copy`).
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HorizonSlot {
    /// Retained `Predicted` [`CutFaceRaw`] descriptor (`20` bytes, `align(4)`).
    pub face: CutFaceRaw,
    /// Turn-cadence consumptive energy decay tracker (`4` bytes).
    pub trace: EnergyTrace,
    /// Logical epoch when this hypothesis entered the horizon (`4` bytes).
    pub born_epoch: u32,
    /// Occupancy indicator (`0` = empty, `1` = occupied; values `> 1` rejected fail-closed).
    pub occupied: u8,
    /// Explicit zero-initialized reserved bytes (must be zero).
    pub reserved: [u8; crate::invariants::HORIZON_SLOT_RESERVED_LEN],
}

impl HorizonSlot {
    /// Returns an empty all-zero [`HorizonSlot`].
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            face: CutFaceRaw::empty(),
            trace: EnergyTrace::empty(),
            born_epoch: 0,
            occupied: 0,
            reserved: [0; crate::invariants::HORIZON_SLOT_RESERVED_LEN],
        }
    }

    #[inline(always)]
    const fn is_all_zero_empty(self) -> bool {
        let [r0, r1, r2] = self.reserved;
        let [sr0, sr1, sr2] = self.face.shape.reserved;
        self.occupied == 0
            && (r0 | r1 | r2) == 0
            && self.born_epoch == 0
            && self.trace.level_q7 == 0
            && self.trace.floor_q7 == 0
            && self.trace.deposit_count == 0
            && self.trace.emit_count == 0
            && self.face.channel_id == 0
            && self.face.polarity == 0
            && self.face.depth == 0
            && self.face.shape.channel_mask == 0
            && self.face.shape.required_mask == 0
            && self.face.shape.min_overlap_bits == 0
            && (sr0 | sr1 | sr2) == 0
            && self.face.policy_tag.raw() == 0
            && self.face.restrict_mask == 0
            && self.face.energy_q7 == 0
            && self.face.temporal_kind == 0
            && self.face.source_sig == 0
    }

    /// Decodes a verified occupied [`HorizonEntry`] or returns `None` if empty or invalid.
    #[inline(always)]
    const fn decode_verified_occupied(self) -> Option<HorizonEntry> {
        let [r0, r1, r2] = self.reserved;
        if self.occupied != 1 || (r0 | r1 | r2) != 0 {
            return None;
        }
        let Some(face) = CutFace::<Predicted>::from_raw_verified(self.face) else {
            return None;
        };
        HorizonEntry::from_verified_parts(face, self.trace, LogicalEpoch::new(self.born_epoch))
    }

    #[inline(always)]
    const fn from_entry(entry: HorizonEntry) -> Self {
        Self {
            face: entry.face.into_raw(),
            trace: entry.vessel.trace,
            born_epoch: entry.vessel.born_epoch.raw(),
            occupied: 1,
            reserved: [0; crate::invariants::HORIZON_SLOT_RESERVED_LEN],
        }
    }
}

/// Validates all [`HorizonSlot`] entries fail-closed in-place (rejecting non-zero reserved bytes,
/// dirty empty slots, malformed occupied slots, or duplicate occupied `channel_id`s).
#[inline]
#[must_use]
pub const fn horizon_slots_validate(slots: &[HorizonSlot]) -> bool {
    let n = slots.len();
    let mut i = 0usize;
    while i < n {
        let slot = slots[i];
        let [r0, r1, r2] = slot.reserved;
        if (r0 | r1 | r2) != 0 {
            return false;
        }
        if slot.occupied == 0 {
            if !slot.is_all_zero_empty() {
                return false;
            }
        } else if slot.occupied == 1 {
            if slot.decode_verified_occupied().is_none() {
                return false;
            }
            let ch = slot.face.channel_id;
            let mut k = 0usize;
            while k < i {
                if slots[k].occupied == 1 && slots[k].face.channel_id == ch {
                    return false;
                }
                k += 1;
            }
        } else {
            return false;
        }
        i += 1;
    }
    true
}

/// Counts occupied slots across a validated [`HorizonSlot`] slice.
#[inline]
#[must_use]
pub const fn horizon_slots_len(slots: &[HorizonSlot]) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;
    while i < slots.len() {
        if slots[i].occupied == 1 {
            count += 1;
        }
        i += 1;
    }
    count
}

/// In-place `retain_predicted` directly over a validated [`HorizonSlot`] slice (`0 alloc`, `0 copy`).
#[inline]
pub const fn horizon_slots_retain_predicted(
    slots: &mut [HorizonSlot],
    face: CutFace<Predicted>,
    epoch: LogicalEpoch,
) -> bool {
    let n = slots.len();
    let energy = face.raw().energy_q7;
    if n == 0 || energy == 0 {
        return false;
    }
    let channel_id = face.raw().channel_id;
    let new_slot = HorizonSlot::from_entry(HorizonEntry {
        face,
        vessel: RetentionVessel {
            trace: EnergyTrace::new(energy, 0),
            born_epoch: epoch,
        },
    });

    let mut i = 0usize;
    while i < n {
        if slots[i].occupied == 1 && slots[i].face.channel_id == channel_id {
            slots[i] = new_slot;
            return true;
        }
        i += 1;
    }
    let mut j = 0usize;
    while j < n {
        if slots[j].occupied == 0 {
            slots[j] = new_slot;
            return true;
        }
        j += 1;
    }
    let mut victim = 0usize;
    let mut k = 1usize;
    while k < n {
        let cand = slots[k];
        let cur = slots[victim];
        let weaker = cand.trace.level_q7 < cur.trace.level_q7
            || (cand.trace.level_q7 == cur.trace.level_q7 && cand.born_epoch < cur.born_epoch);
        if weaker {
            victim = k;
        }
        k += 1;
    }
    if energy <= slots[victim].trace.level_q7 {
        return false;
    }
    slots[victim] = new_slot;
    true
}

/// In-place `tick_decay` directly over a validated [`HorizonSlot`] slice (`0 alloc`, `0 copy`).
#[inline]
pub const fn horizon_slots_tick_decay(slots: &mut [HorizonSlot], decay_shift: u8) -> usize {
    let mut reaped = 0usize;
    let mut i = 0usize;
    while i < slots.len() {
        if slots[i].occupied == 1 {
            slots[i].trace.evaporate(decay_shift, 0);
            if slots[i].trace.level_q7 == 0 {
                slots[i] = HorizonSlot::empty();
                reaped += 1;
            }
        }
        i += 1;
    }
    reaped
}

/// In-place `probe_actual` directly over a validated [`HorizonSlot`] slice (`0 alloc`, `0 copy`).
#[inline]
#[must_use]
pub const fn horizon_slots_probe_actual(
    slots: &mut [HorizonSlot],
    incoming: &CutFace<Actual>,
    policy: &SeamPolicy,
) -> Option<HorizonMatch> {
    let n = slots.len();
    let mut best_idx = n;
    let mut best_link: Option<SeamLink<BridgedLink>> = None;
    let mut best_overlap = 0u8;
    let mut best_energy = 0u8;
    let mut best_born = LogicalEpoch::ZERO;

    let mut i = 0usize;
    while i < n {
        if let Some(entry) = slots[i].decode_verified_occupied()
            && entry.vessel.trace.level_q7 > 0
            && let Some(link) = match_bridged_with_energy(
                incoming,
                &entry.face,
                entry.vessel.trace.level_q7,
                policy,
            )
        {
            let info = link.info();
            let egress_conflict = (restrict_blocks_egress(info.combined_restrict)
                || info.combined_tags.has_any(POLICY_TAG_LOCAL_ONLY))
                && info.combined_tags.has_any(POLICY_TAG_EGRESS_SINK);
            if egress_conflict {
                i += 1;
                continue;
            }
            let ov = info.overlap_bits;
            let en = entry.vessel.trace.level_q7;
            if best_idx == n || ov > best_overlap || (ov == best_overlap && en > best_energy) {
                best_idx = i;
                best_link = Some(link);
                best_overlap = ov;
                best_energy = en;
                best_born = entry.vessel.born_epoch;
            }
        }
        i += 1;
    }

    let Some(link) = best_link else {
        return None;
    };
    slots[best_idx] = HorizonSlot::empty();
    Some(HorizonMatch {
        link,
        remaining_energy_q7: best_energy,
        born_epoch: best_born,
    })
}

const _: () = {
    assert!(size_of::<RetentionVessel>() == POD_SIZE_RETENTION_VESSEL);
    assert!(align_of::<RetentionVessel>() == U32_BYTES);
    assert!(size_of::<HorizonEntry>() == POD_SIZE_HORIZON_ENTRY);
    assert!(align_of::<HorizonEntry>() == U32_BYTES);
    assert!(size_of::<HorizonSlot>() == POD_SIZE_HORIZON_SLOT);
    assert!(align_of::<HorizonSlot>() == U32_BYTES);
};

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_kernel::{CutShape, MIN_OVERLAP_BITS, StepBudget, match_latent_echo};
    use liminika_liminal::{POLICY_TAG_PINNED_GUARD, PolicyTag};

    #[test]
    fn horizon_map_bridges_across_turns_and_reaps_decayed_hypotheses() {
        let policy = SeamPolicy::with_egress_triad();
        let mut budget = StepBudget::new(4);
        let shape = CutShape::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
        let a = CutFace::actual(1, shape, PolicyTag::NONE, 0, 20, 0).unwrap();
        let b = CutFace::actual(2, shape, PolicyTag::NONE, 0, 20, 0).unwrap();
        let p1 = a.abstract_upward(&mut budget, 2).unwrap();
        let p2 = b.abstract_upward(&mut budget, 2).unwrap();
        let echo = match_latent_echo(&p1, &p2, &policy).unwrap();
        let synth = echo.synthesize_predicted(&mut budget, 2).unwrap();

        let mut map: HorizonMap<4> = HorizonMap::empty();
        assert!(map.retain_predicted(synth, LogicalEpoch::new(10)));
        assert_eq!(map.len(), 1);

        // Two quiet turns decay energy without expiring.
        assert_eq!(map.tick_decay(2), 0);
        assert_eq!(map.tick_decay(2), 0);
        assert_eq!(map.len(), 1);

        // Later Actual observation triggers cross-turn BridgedLink and consumes entry.
        let anchor =
            CutFace::actual(3, shape, PolicyTag::new(POLICY_TAG_PINNED_GUARD), 0, 100, 0).unwrap();
        let hit = map.probe_actual(&anchor, &policy).unwrap();
        assert_eq!(hit.born_epoch, LogicalEpoch::new(10));
        assert!(map.is_empty());

        // Decayed hypothesis auto-reaps and never false-triggers later.
        assert!(map.retain_predicted(synth, LogicalEpoch::new(20)));
        for _ in 0..20 {
            let _ = map.tick_decay(1);
        }
        assert!(map.is_empty());
        assert!(map.probe_actual(&anchor, &policy).is_none());
    }

    #[test]
    fn horizon_map_restore_entry_preserves_decayed_energy_and_rejects_tamper() {
        let policy = SeamPolicy::with_egress_triad();
        let mut budget = StepBudget::new(4);
        let shape = CutShape::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
        let seed = CutFace::actual(5, shape, PolicyTag::NONE, 0, 64, 0xAABB_CCDD).unwrap();
        let pred = seed.abstract_upward(&mut budget, 2).unwrap();

        let mut live: HorizonMap<4> = HorizonMap::empty();
        assert!(live.retain_predicted(pred, LogicalEpoch::new(77)));
        assert_eq!(live.tick_decay(2), 0);
        assert_eq!(live.tick_decay(2), 0);
        let snap = *live.get(0).unwrap();
        assert!(snap.vessel.trace.level_q7 < snap.face.raw().energy_q7);

        let rebuilt_face = CutFace::<Predicted>::from_raw_verified(snap.face.into_raw()).unwrap();
        let rebuilt_entry = HorizonEntry::from_verified_parts(
            rebuilt_face,
            snap.vessel.trace,
            snap.vessel.born_epoch,
        )
        .unwrap();

        let mut restored: HorizonMap<4> = HorizonMap::empty();
        assert!(restored.restore_entry(0, rebuilt_entry));
        assert_eq!(restored, live);

        // Both decay identically and produce identical BridgedLink matches whose `link_energy_q7`
        // reflects the decayed vessel level rather than stale `face.raw().energy_q7`.
        assert_eq!(live.tick_decay(2), restored.tick_decay(2));
        let decayed_q7 = live.get(0).unwrap().vessel.trace.level_q7;
        assert!(decayed_q7 < pred.raw().energy_q7);
        let anchor =
            CutFace::actual(9, shape, PolicyTag::new(POLICY_TAG_PINNED_GUARD), 0, 100, 0).unwrap();
        let live_hit = live.probe_actual(&anchor, &policy).unwrap();
        let rest_hit = restored.probe_actual(&anchor, &policy).unwrap();
        assert_eq!(live_hit, rest_hit);
        assert_eq!(live_hit.remaining_energy_q7, decayed_q7);
        assert_eq!(live_hit.link.info().link_energy_q7, decayed_q7);

        // Tampered energy exceeding face energy or non-zero floor fails closed.
        let mut inflated = snap;
        inflated.vessel.trace.level_q7 = inflated.face.raw().energy_q7 + 1;
        assert!(!restored.restore_entry(0, inflated));
        let mut floored = snap;
        floored.vessel.trace.floor_q7 = 1;
        assert!(!restored.restore_entry(0, floored));
        assert!(!restored.restore_entry(4, snap));

        // Bulwark 4 & 6 (A-14): egress-conflicting probe does not consume retained entry,
        // weak hypothesis cannot evict stronger, and duplicate channel_id restore fails atomically.
        let mut hmap: HorizonMap<1> = HorizonMap::empty();
        assert!(hmap.retain_predicted(pred, LogicalEpoch::new(10)));
        let before_evict = hmap;
        let weak_seed = CutFace::actual(6, shape, PolicyTag::NONE, 0, 8, 0x1111_2222).unwrap();
        let weak_pred = weak_seed.abstract_upward(&mut budget, 1).unwrap();
        assert!(!hmap.retain_predicted(weak_pred, LogicalEpoch::new(11)));
        assert_eq!(hmap, before_evict);

        let egress_probe = CutFace::actual(
            8,
            shape,
            PolicyTag::new(POLICY_TAG_EGRESS_SINK),
            0,
            100,
            0xAABB_CCDD,
        )
        .unwrap();
        assert!(hmap.probe_actual(&egress_probe, &policy).is_none());
        assert_eq!(hmap, before_evict);

        let mut dup_map: HorizonMap<2> = HorizonMap::empty();
        assert!(dup_map.restore_entry(0, rebuilt_entry));
        let before_dup = dup_map;
        assert!(!dup_map.restore_entry(0, rebuilt_entry));
        assert!(!dup_map.restore_entry(1, rebuilt_entry));
        assert_eq!(dup_map, before_dup);
    }

    #[test]
    fn retention_vessel_and_horizon_entry_offsets_match_abi() {
        use core::mem::offset_of;
        assert_eq!(offset_of!(RetentionVessel, trace), 0);
        assert_eq!(offset_of!(RetentionVessel, born_epoch), 4);
        assert_eq!(offset_of!(HorizonEntry, face), 0);
        assert_eq!(offset_of!(HorizonEntry, vessel), 20);

        // Every reserved byte (0..3) on empty and occupied HorizonSlot must fail validation.
        for idx in 0..crate::invariants::HORIZON_SLOT_RESERVED_LEN {
            let mut empty_bad = HorizonSlot::default();
            empty_bad.reserved[idx] = 1;
            assert!(!horizon_slots_validate(&[empty_bad]));
            let mut occ_bad = HorizonSlot {
                face: CutFaceRaw {
                    channel_id: 1,
                    polarity: liminika_kernel::SEAM_POLARITY_PREDICTED,
                    depth: 1,
                    shape: liminika_kernel::CutShape::new(0b1111, 0, 2).unwrap(),
                    policy_tag: liminika_liminal::PolicyTag::NONE,
                    restrict_mask: 0,
                    energy_q7: 40,
                    temporal_kind: 0,
                    source_sig: 0x1122_3344,
                },
                trace: EnergyTrace::new(40, 0),
                born_epoch: 1,
                occupied: 1,
                reserved: [0; crate::invariants::HORIZON_SLOT_RESERVED_LEN],
            };
            assert!(horizon_slots_validate(&[occ_bad]));
            occ_bad.reserved[idx] = 1;
            assert!(!horizon_slots_validate(&[occ_bad]));
        }
    }
}
