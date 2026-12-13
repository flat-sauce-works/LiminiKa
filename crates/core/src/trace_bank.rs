// name: crates/core/src/trace_bank.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic long-term consumptive decay memory bank ([`TraceBank`], [`TraceSlot`]) built directly
//! from `Lv.1` [`liminika_kernel::EnergyTrace`] (`#![no_std]`, `0 alloc`, `0 float`, `0 unsafe`).

#![deny(missing_docs)]

use core::mem::size_of;

use liminika_kernel::{
    EnergyTrace, MIN_OVERLAP_BITS, SIG_BAND_BITS, SIG_BAND_COUNT, SIG_BAND_MASK,
};
use liminika_liminal::{
    AgeEpochs, POLICY_TAG_KNOWN_MASK, POLICY_TAG_LOCAL_ONLY, PolicyTag, RESTRICT_KNOWN_MASK,
    RESTRICT_LOCAL_ONLY, RESTRICT_PINNED,
};

use crate::invariants::{POD_SIZE_TRACE_SLOT, TRACE_SLOT_FLAG_OCCUPIED, TRACE_SLOT_KNOWN_FLAGS};

/// Compact 16-byte (`#[repr(C)]`, zero implicit padding) entry stored inside [`TraceBank`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TraceSlot {
    /// Domain-assigned unique record identifier.
    pub id: u32,
    /// 4x8-bit locality signature for band-overlap recall (never an integrity CRC32).
    pub locality_sig: u32,
    /// Underlying `Lv.1` consumptive [`EnergyTrace`] (`4` bytes).
    pub trace: EnergyTrace,
    /// Effective 8-bit [`PolicyTag`] carried by this memory record.
    pub policy_tag: PolicyTag,
    /// Static and confinement restriction bits (`RESTRICT_*`, including `RESTRICT_PINNED`).
    pub restrict_mask: u8,
    /// Saturating logical age in turns since last deposition (`0..=255`).
    pub age_epochs: AgeEpochs,
    /// Slot occupancy flags (`TRACE_SLOT_FLAG_*`).
    pub flags: u8,
}

impl TraceSlot {
    /// Returns an empty unoccupied [`TraceSlot`].
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            id: 0,
            locality_sig: 0,
            trace: EnergyTrace::empty(),
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
            age_epochs: AgeEpochs::ZERO,
            flags: 0,
        }
    }

    /// Returns `true` when this slot holds an occupied record.
    #[inline(always)]
    #[must_use]
    pub const fn is_occupied(self) -> bool {
        (self.flags & TRACE_SLOT_FLAG_OCCUPIED) != 0
    }

    /// Returns `true` when this slot is protected by `RESTRICT_PINNED`.
    #[inline(always)]
    #[must_use]
    pub const fn is_pinned(self) -> bool {
        (self.restrict_mask & RESTRICT_PINNED) != 0
    }

    /// Returns `true` when every member of this slot obeys occupancy, energy-trace, flag, and
    /// restriction invariants.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        if (self.flags & !TRACE_SLOT_KNOWN_FLAGS) != 0 {
            return false;
        }
        if !self.is_occupied() {
            self.id == 0
                && self.locality_sig == 0
                && self.trace.level_q7 == 0
                && self.trace.floor_q7 == 0
                && self.trace.deposit_count == 0
                && self.trace.emit_count == 0
                && self.policy_tag.raw() == 0
                && self.restrict_mask == 0
                && self.age_epochs.is_fresh()
        } else {
            self.trace.is_valid()
                && (self.policy_tag.raw() & !POLICY_TAG_KNOWN_MASK) == 0
                && (self.restrict_mask & !RESTRICT_KNOWN_MASK) == 0
        }
    }
}

/// Request descriptor for depositing energy into a [`TraceBank`] slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceDeposit {
    /// Unique record identifier (`id` matches update existing slot in-place).
    pub id: u32,
    /// 4x8-bit locality signature for recall matching.
    pub locality_sig: u32,
    /// Effective 8-bit [`PolicyTag`] attached to the record.
    pub policy_tag: PolicyTag,
    /// 5-bit `RESTRICT_*` mask (`RESTRICT_PINNED` protects floor and prevents eviction).
    pub restrict_mask: u8,
    /// Energy increment in Q0.7 (`0..=127`).
    pub amount_q7: u8,
    /// Protected lower floor in Q0.7 (`0..=127`).
    pub floor_q7: u8,
}

/// Result returned by [`TraceBank::recall_and_consume`] upon a consumptive locality recall.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceRecall {
    /// Index inside `TraceBank` (`0..N`).
    pub slot_index: usize,
    /// Matched record identifier.
    pub id: u32,
    /// Emitted Q0.7 energy prior to consumption (`> 0`).
    pub emitted_q7: u8,
    /// Number of matching 8-bit locality bands (`0..=4`).
    pub matched_bands: u8,
    /// Policy tag carried by the recalled slot.
    pub policy_tag: PolicyTag,
    /// Restriction mask carried by the recalled slot.
    pub restrict_mask: u8,
}

#[inline(always)]
const fn count_matching_sig_bands(a: u32, b: u32, sig_band_mask: u32) -> u8 {
    let mut matched = 0u8;
    let mut band = 0usize;
    while band < SIG_BAND_COUNT {
        let shift = (band as u32) * SIG_BAND_BITS;
        let bm = ((sig_band_mask >> shift) & SIG_BAND_MASK) << shift;
        if bm != 0 && (a & bm) == (b & bm) {
            matched += 1;
        }
        band += 1;
    }
    matched
}

/// Validates all `slots` fail-closed (valid individual slots and no duplicate occupied IDs).
#[inline]
#[must_use]
pub const fn trace_slots_validate(slots: &[TraceSlot]) -> bool {
    let n = slots.len();
    let mut i = 0usize;
    while i < n {
        let s = slots[i];
        if !s.is_valid() {
            return false;
        }
        if s.is_occupied() {
            let mut k = 0usize;
            while k < i {
                if slots[k].is_occupied() && slots[k].id == s.id {
                    return false;
                }
                k += 1;
            }
        }
        i += 1;
    }
    true
}

/// Counts `(active_count, pinned_count)` across `slots` in one pass.
#[inline]
#[must_use]
pub const fn trace_slots_counts(slots: &[TraceSlot]) -> (usize, usize) {
    let mut active = 0usize;
    let mut pinned = 0usize;
    let mut i = 0usize;
    while i < slots.len() {
        if slots[i].is_occupied() {
            active += 1;
            if slots[i].is_pinned() {
                pinned += 1;
            }
        }
        i += 1;
    }
    (active, pinned)
}

/// In-place deposit directly on a slice of [`TraceSlot`] entries (`0 alloc`, `0 copy`).
#[inline]
pub const fn trace_slots_deposit(slots: &mut [TraceSlot], req: TraceDeposit) -> Option<usize> {
    let n = slots.len();
    if n == 0
        || (req.policy_tag.raw() & !POLICY_TAG_KNOWN_MASK) != 0
        || (req.restrict_mask & !RESTRICT_KNOWN_MASK) != 0
    {
        return None;
    }
    let clean_restrict = req.restrict_mask;

    // 1. Update matching `id` in-place.
    let mut i = 0usize;
    while i < n {
        if slots[i].is_occupied() && slots[i].id == req.id {
            slots[i].locality_sig = req.locality_sig;
            slots[i].policy_tag = slots[i].policy_tag.union(req.policy_tag);
            slots[i].restrict_mask |= clean_restrict;
            if req.floor_q7 > slots[i].trace.floor_q7 {
                let updated = EnergyTrace::new(slots[i].trace.level_q7, req.floor_q7);
                slots[i].trace.floor_q7 = updated.floor_q7;
                slots[i].trace.level_q7 = updated.level_q7;
            }
            slots[i].trace.deposit(req.amount_q7);
            slots[i].age_epochs = AgeEpochs::ZERO;
            return Some(i);
        }
        i += 1;
    }

    if req.amount_q7 == 0 && req.floor_q7 == 0 {
        return None;
    }

    // 2. Claim first unoccupied slot.
    let mut empty_idx = n;
    let mut j = 0usize;
    while j < n {
        if !slots[j].is_occupied() {
            empty_idx = j;
            break;
        }
        j += 1;
    }

    // 3. Otherwise deterministically evict the weakest unpinned slot (lowest level, then oldest).
    let target = if empty_idx < n {
        empty_idx
    } else {
        let mut victim = n;
        let mut k = 0usize;
        while k < n {
            let s = slots[k];
            if !s.is_pinned() {
                if victim == n {
                    victim = k;
                } else {
                    let v = slots[victim];
                    let weaker = s.trace.level_q7 < v.trace.level_q7
                        || (s.trace.level_q7 == v.trace.level_q7
                            && s.age_epochs.raw() > v.age_epochs.raw());
                    if weaker {
                        victim = k;
                    }
                }
            }
            k += 1;
        }
        if victim >= n {
            return None;
        }
        victim
    };

    let mut trace = EnergyTrace::new(req.amount_q7, req.floor_q7);
    if req.amount_q7 > 0 {
        trace.deposit_count = 1;
    }
    slots[target] = TraceSlot {
        id: req.id,
        locality_sig: req.locality_sig,
        trace,
        policy_tag: req.policy_tag,
        restrict_mask: clean_restrict,
        age_epochs: AgeEpochs::ZERO,
        flags: TRACE_SLOT_FLAG_OCCUPIED,
    };
    Some(target)
}

/// In-place evaporation directly on a slice of [`TraceSlot`] entries (`0 alloc`, `0 copy`).
#[inline]
pub const fn trace_slots_decay_all(slots: &mut [TraceSlot], decay_shift: u8) -> usize {
    let mut reclaimed = 0usize;
    let mut i = 0usize;
    while i < slots.len() {
        if slots[i].is_occupied() {
            slots[i].age_epochs = slots[i].age_epochs.increment();
            if !slots[i].is_pinned() {
                let floor = slots[i].trace.floor_q7;
                slots[i].trace.decay(decay_shift, floor);
                if slots[i].trace.level_q7 == 0 && floor == 0 {
                    slots[i] = TraceSlot::empty();
                    reclaimed += 1;
                }
            }
        }
        i += 1;
    }
    reclaimed
}

/// In-place consumptive recall directly on a slice of [`TraceSlot`] entries (`0 alloc`, `0 copy`).
#[inline]
#[must_use]
pub const fn trace_slots_recall_and_consume(
    slots: &mut [TraceSlot],
    query_sig: u32,
    sig_band_mask: u32,
    threshold_q7: u8,
    emit_cost_q7: u8,
    forbid_tags: u8,
    forbid_restrict: u8,
) -> Option<TraceRecall> {
    let n = slots.len();
    let mut best_idx = n;
    let mut best_level = 0u8;
    let mut best_bands = 0u8;

    let mut i = 0usize;
    while i < n {
        let s = slots[i];
        if s.is_occupied() && s.trace.level_q7 > 0 && s.trace.level_q7 >= threshold_q7 {
            let eff_restrict = s.restrict_mask
                | if s.policy_tag.has_any(POLICY_TAG_LOCAL_ONLY) {
                    RESTRICT_LOCAL_ONLY
                } else {
                    0
                };
            if s.policy_tag.has_any(forbid_tags) || (eff_restrict & forbid_restrict) != 0 {
                i += 1;
                continue;
            }
            let bands = if sig_band_mask == 0 {
                MIN_OVERLAP_BITS
            } else {
                count_matching_sig_bands(s.locality_sig, query_sig, sig_band_mask)
            };
            if bands >= MIN_OVERLAP_BITS
                && (best_idx == n
                    || bands > best_bands
                    || (bands == best_bands && s.trace.level_q7 > best_level))
            {
                best_idx = i;
                best_level = s.trace.level_q7;
                best_bands = bands;
            }
        }
        i += 1;
    }

    if best_idx >= n {
        return None;
    }

    let emitted = slots[best_idx]
        .trace
        .emit_and_consume(threshold_q7, emit_cost_q7);
    if emitted == 0 {
        return None;
    }
    let s = slots[best_idx];
    if !s.is_pinned() && s.trace.level_q7 == 0 && s.trace.floor_q7 == 0 {
        slots[best_idx] = TraceSlot::empty();
    }
    Some(TraceRecall {
        slot_index: best_idx,
        id: s.id,
        emitted_q7: emitted,
        matched_bands: best_bands,
        policy_tag: s.policy_tag,
        restrict_mask: s.restrict_mask,
    })
}

/// Fixed-capacity `#![no_std]` / `0 alloc` long-term consumptive decay memory bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceBank<const N: usize> {
    slots: [TraceSlot; N],
}

impl<const N: usize> Default for TraceBank<N> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl<const N: usize> TraceBank<N> {
    /// Creates an empty [`TraceBank`] with all `N` slots unoccupied.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            slots: [TraceSlot::empty(); N],
        }
    }

    /// Borrows slot `idx` immutably when `idx < N`.
    #[inline(always)]
    #[must_use]
    pub const fn get(&self, idx: usize) -> Option<&TraceSlot> {
        if idx < N {
            Some(&self.slots[idx])
        } else {
            None
        }
    }

    /// Returns the number of currently occupied slots.
    #[inline]
    #[must_use]
    pub const fn active_count(&self) -> usize {
        trace_slots_counts(&self.slots).0
    }

    /// Returns the number of currently occupied pinned slots (`RESTRICT_PINNED`).
    #[inline]
    #[must_use]
    pub const fn pinned_count(&self) -> usize {
        trace_slots_counts(&self.slots).1
    }

    /// Restores a persisted [`TraceSlot`] directly into `idx` fail-closed, preserving exact slot
    /// index, `age_epochs`, `deposit_count`, `emit_count`, and occupancy flags.
    ///
    /// Returns `false` without mutating the bank when `idx >= N`, `!slot.is_valid()`, or an
    /// occupied `slot.id` duplicates another occupied slot.
    #[inline]
    #[must_use]
    pub const fn restore_slot(&mut self, idx: usize, slot: TraceSlot) -> bool {
        if idx >= N || !slot.is_valid() {
            return false;
        }
        if slot.is_occupied() {
            let mut k = 0usize;
            while k < N {
                if k != idx && self.slots[k].is_occupied() && self.slots[k].id == slot.id {
                    return false;
                }
                k += 1;
            }
        }
        self.slots[idx] = slot;
        true
    }

    /// Deposits energy into an existing slot matching `req.id`, or allocates an unoccupied /
    /// settled slot, or deterministically evicts the weakest (lowest-level, oldest) unpinned slot.
    ///
    /// Rejects unknown `restrict_mask` bits, zero-energy new deposits (`amount_q7 == 0 && floor_q7
    /// == 0`), and never evicts `RESTRICT_PINNED` slots (returns `None` fail-closed without
    /// mutating the bank).
    #[inline]
    pub const fn deposit(&mut self, req: TraceDeposit) -> Option<usize> {
        trace_slots_deposit(&mut self.slots, req)
    }

    /// Applies `-1 LSB` guaranteed evaporation across all occupied slots and advances logical age.
    ///
    /// Unpinned slots that evaporate down to `0` (`floor_q7 == 0 && level_q7 == 0`) are
    /// automatically reclaimed. Pinned slots (`RESTRICT_PINNED`) retain their protected floor and
    /// remain occupied. Returns the number of reclaimed slots.
    #[inline]
    pub const fn decay_all(&mut self, decay_shift: u8) -> usize {
        trace_slots_decay_all(&mut self.slots, decay_shift)
    }

    /// Recalls and consumes energy from the highest-energy occupied slot whose 4x8-bit
    /// `locality_sig` matches `query_sig` on at least `MIN_OVERLAP_BITS` (`2`) bands (or across
    /// all eligible slots when `sig_band_mask == 0`), excluding any slot carrying `forbid_tags`
    /// or `forbid_restrict` bits.
    ///
    /// Uses [`EnergyTrace::emit_and_consume`] so every recall strictly conserves trace energy, and
    /// immediately reclaims unpinned floorless slots depleted to `level_q7 == 0`.
    #[inline]
    #[must_use]
    pub const fn recall_and_consume(
        &mut self,
        query_sig: u32,
        sig_band_mask: u32,
        threshold_q7: u8,
        emit_cost_q7: u8,
        forbid_tags: u8,
        forbid_restrict: u8,
    ) -> Option<TraceRecall> {
        trace_slots_recall_and_consume(
            &mut self.slots,
            query_sig,
            sig_band_mask,
            threshold_q7,
            emit_cost_q7,
            forbid_tags,
            forbid_restrict,
        )
    }
}

const _: () = {
    assert!(size_of::<TraceSlot>() == POD_SIZE_TRACE_SLOT);
};

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;
    use liminika_kernel::FULL_SIG_MASK;

    #[test]
    fn trace_bank_evaporates_protects_pinned_and_conserves_recall_energy() {
        assert_eq!(offset_of!(TraceSlot, id), 0);
        assert_eq!(offset_of!(TraceSlot, locality_sig), 4);
        assert_eq!(offset_of!(TraceSlot, trace), 8);
        assert_eq!(offset_of!(TraceSlot, flags), 15);

        let mut bank: TraceBank<2> = TraceBank::empty();
        assert_eq!(
            bank.deposit(TraceDeposit {
                id: 1,
                locality_sig: 0xAA_BB_CC_DD,
                policy_tag: PolicyTag::NONE,
                restrict_mask: RESTRICT_PINNED,
                amount_q7: 60,
                floor_q7: 40,
            }),
            Some(0)
        );
        assert_eq!(
            bank.deposit(TraceDeposit {
                id: 2,
                locality_sig: 0x11_22_33_44,
                policy_tag: PolicyTag::NONE,
                restrict_mask: 0,
                amount_q7: 3,
                floor_q7: 0,
            }),
            Some(1)
        );
        assert_eq!(bank.active_count(), 2);
        assert_eq!(bank.pinned_count(), 1);

        // Evaporating 3 turns reclaims the unpinned trace while pinned trace remains untouched.
        for _ in 0..3 {
            let _ = bank.decay_all(2);
        }
        assert_eq!(bank.active_count(), 1);
        assert_eq!(bank.get(0).unwrap().trace.level_q7, 60);

        // Recall matches 2+ bands and deducts emit_cost_q7 down to protected floor.
        let rec = bank
            .recall_and_consume(0xAA_BB_00_00, FULL_SIG_MASK, 1, 30, 0, 0)
            .unwrap();
        assert_eq!(rec.id, 1);
        assert_eq!(rec.emitted_q7, 60);
        assert_eq!(rec.matched_bands, 2);
        assert_eq!(bank.get(0).unwrap().trace.level_q7, 40);
    }

    #[test]
    fn trace_bank_restore_slot_preserves_age_counts_index_and_rejects_tamper() {
        let mut live: TraceBank<3> = TraceBank::empty();
        assert_eq!(
            live.deposit(TraceDeposit {
                id: 10,
                locality_sig: 0xAA_BB_CC_DD,
                policy_tag: PolicyTag::NONE,
                restrict_mask: 0,
                amount_q7: 2,
                floor_q7: 0,
            }),
            Some(0)
        );
        assert_eq!(
            live.deposit(TraceDeposit {
                id: 20,
                locality_sig: 0x11_22_33_44,
                policy_tag: PolicyTag::NONE,
                restrict_mask: RESTRICT_PINNED,
                amount_q7: 80,
                floor_q7: 20,
            }),
            Some(1)
        );
        // Age and reclaim slot 0 while slot 1 stays at index 1 with non-zero age and emit_count.
        for _ in 0..3 {
            let _ = live.decay_all(2);
        }
        let _ = live
            .recall_and_consume(0x11_22_00_00, FULL_SIG_MASK, 1, 15, 0, 0)
            .unwrap();
        assert!(!live.get(0).unwrap().is_occupied());
        let snap1 = *live.get(1).unwrap();
        assert_eq!(snap1.age_epochs, AgeEpochs::new(3));
        assert_eq!(snap1.trace.emit_count, 1);

        let mut restored: TraceBank<3> = TraceBank::empty();
        for idx in 0..3 {
            assert!(restored.restore_slot(idx, *live.get(idx).unwrap()));
        }
        assert_eq!(restored, live);

        // Both live and restored continue identically on the next turn.
        assert_eq!(live.decay_all(2), restored.decay_all(2));
        assert_eq!(live, restored);

        // Fail-closed rejection of OOB index, unknown flags, bad trace, or dirty unoccupied slot.
        assert!(!restored.restore_slot(3, snap1));
        let mut bad_flags = snap1;
        bad_flags.flags |= 0x80;
        assert!(!restored.restore_slot(1, bad_flags));
        let mut bad_trace = snap1;
        bad_trace.trace.level_q7 = 10;
        bad_trace.trace.floor_q7 = 30;
        assert!(!restored.restore_slot(1, bad_trace));
        let mut dirty_empty = TraceSlot::empty();
        dirty_empty.age_epochs = AgeEpochs::new(1);
        assert!(!restored.restore_slot(0, dirty_empty));

        // Duplicate id across different slots must fail closed without mutating the bank.
        let before_dup = restored;
        assert!(!restored.restore_slot(0, snap1));
        assert_eq!(restored, before_dup);

        // Zero-energy new deposit and unknown restrict_mask fail closed atomically.
        let before_bad = restored;
        assert!(
            restored
                .deposit(TraceDeposit {
                    id: 99,
                    locality_sig: 0x11_22_33_44,
                    policy_tag: PolicyTag::NONE,
                    restrict_mask: 0,
                    amount_q7: 0,
                    floor_q7: 0,
                })
                .is_none()
        );
        assert!(
            restored
                .deposit(TraceDeposit {
                    id: 99,
                    locality_sig: 0x11_22_33_44,
                    policy_tag: PolicyTag::NONE,
                    restrict_mask: 0x80,
                    amount_q7: 30,
                    floor_q7: 0,
                })
                .is_none()
        );
        assert_eq!(restored, before_bad);

        // A-05 + A-15: forbid_tags/forbid_restrict filters out SECRET/LOCAL_ONLY and depleted
        // floorless slots are reclaimed immediately on recall.
        let mut fbank: TraceBank<2> = TraceBank::empty();
        assert_eq!(
            fbank.deposit(TraceDeposit {
                id: 1,
                locality_sig: 0xAA_BB_CC_DD,
                policy_tag: PolicyTag::new(liminika_liminal::POLICY_TAG_SECRET),
                restrict_mask: RESTRICT_LOCAL_ONLY,
                amount_q7: 100,
                floor_q7: 0,
            }),
            Some(0)
        );
        assert_eq!(
            fbank.deposit(TraceDeposit {
                id: 2,
                locality_sig: 0xAA_BB_00_00,
                policy_tag: PolicyTag::NONE,
                restrict_mask: 0,
                amount_q7: 20,
                floor_q7: 0,
            }),
            Some(1)
        );
        let pub_rec = fbank
            .recall_and_consume(
                0xAA_BB_CC_DD,
                FULL_SIG_MASK,
                1,
                25,
                liminika_liminal::POLICY_TAG_SECRET,
                RESTRICT_LOCAL_ONLY,
            )
            .unwrap();
        assert_eq!(pub_rec.id, 2);
        // Depleted floorless slot 1 is immediately cleared.
        assert!(!fbank.get(1).unwrap().is_occupied());
        assert_eq!(fbank.active_count(), 1);
    }
}
