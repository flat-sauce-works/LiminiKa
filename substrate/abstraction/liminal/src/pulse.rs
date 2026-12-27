// name: substrate/abstraction/liminal/src/pulse.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified 64-byte (one cache line, zero implicit padding) boundary pulse ([`BoundaryPulse`])
//! emitted at the outer edge of any `Lv.1` arbitration step.

use core::mem::{align_of, size_of};

use crate::axiom::{Lacuna, TensionKind};
use crate::epoch::LogicalEpoch;
use crate::invariants::{
    ATOMIC_FRAME_BYTES, LACUNA_CODE_UNDEFINED, MAX_LANES, NO_LANE_SELECTED, POLICY_TAG_KNOWN_MASK,
    PULSE_FLAG_FAULT, PULSE_FLAG_JUNCTION_ACTIVE, PULSE_FLAG_OBSERVED, PULSE_FLAGS_RESERVED_MASK,
    PULSE_RESERVED_LEN, PULSE_STATE_CLEARANCE_SHIFT, PULSE_STATE_LACUNA_MASK, PULSE_STATE_MASK,
    PULSE_TRIGGER_FAULT, PULSE_TRIGGER_NONE, Q7_MAX, Q7_UNIT, Q15_UNIT, RESTRICT_UPWARD_TAINT_MASK,
    TENSION_KIND_MAX, TENSION_KIND_NONE,
};

/// Packs a 2-bit `Lacuna` code and a 2-bit `CLEARANCE_CODE_*` into a 4-bit pulse state code.
#[inline(always)]
#[must_use]
pub const fn pack_pulse_state(lacuna_code: u8, clearance_code: u8) -> u8 {
    ((lacuna_code & PULSE_STATE_LACUNA_MASK)
        | ((clearance_code & PULSE_STATE_LACUNA_MASK) << PULSE_STATE_CLEARANCE_SHIFT))
        & PULSE_STATE_MASK
}

/// Unified 64-byte (`#[repr(C, align(64))]`, zero implicit padding) boundary pulse summarizing
/// one arbitration step for fractal parent folding or external telemetry.
///
/// [`BoundaryPulse::zeroed`] returns an inert, unobserved, zero-force pulse carrying
/// `active_lane_mask == 0` and `primary_lane == NO_LANE_SELECTED` (`0xFF`). Members are laid out
/// in strictly descending alignment order (`u32` -> `u16`/`i16` -> `u8`) with zero implicit
/// padding. The final `16` bytes (starting at 8-byte aligned offset `48..64`) are reserved and
/// must remain zero.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryPulse {
    /// Monotonic logical step or epoch counter (offset `0`).
    pub epoch_id: LogicalEpoch,
    /// 4x8-bit locality signature emitted across the outer boundary (offset `4`).
    pub locality_sig: u32,
    /// Saturating parent-epoch delta since this space's prior active step (offset `8`).
    pub parent_delta_epochs: u32,
    /// Active observed source ports in this step (offset `12`).
    pub source_port_mask: u16,
    /// Final resolved safe port wiring mask (offset `14`).
    pub selected_port_mask: u16,
    /// Ports dropped or vetoed by policy or confinement rules (offset `16`).
    pub dropped_port_mask: u16,
    /// Bitmask of fired `PolicyClause` entries (offset `18`).
    pub vetoed_clause_mask: u16,
    /// Ports blocked specifically by egress confinement (offset `20`).
    pub egress_blocked_mask: u16,
    /// Instantaneous normalized pressure in Q0.15 (`0..=32768`, offset `22`).
    pub pressure_q15: u16,
    /// Signed pressure delta relative to the EMA baseline in Q0.15 (offset `24`).
    pub pressure_delta_q15: i16,
    /// Bitwise OR of `PULSE_FLAG_*` summary indicators (offset `26`).
    pub pulse_flags: u16,
    /// Bitmask of ports participating in active non-veto boundary tension (offset `28`).
    pub tension_port_mask: u16,
    /// Optional domain classification tag attached by higher layers (`0` = unset, offset `30`).
    pub space_tag: u16,
    /// One-hot bitmask of the single adopted routing lane (`0` or `1 << primary_lane`, offset `32`).
    pub active_lane_mask: u8,
    /// Winning lane index (`0..8`, or sentinel `0xFF` when none, offset `33`).
    pub primary_lane: u8,
    /// Bitmask of fired `TagClause` entries (offset `34`).
    pub tag_violation_mask: u8,
    /// Collapsed active `PolicyTag` union across the step (offset `35`).
    pub active_tag_mask: u8,
    /// Propagated upward-restriction bits (`LOCAL_ONLY | NO_EGRESS | EPHEMERAL`, offset `36`).
    pub taint_restrict_mask: u8,
    /// Packed 4-bit state: dominant `Lacuna` code plus highest granted clearance code (offset `37`).
    pub state_code: u8,
    /// Active `PULSE_TRIGGER_*` reaction code (offset `38`).
    pub trigger_code: u8,
    /// Effective physical headroom in Q0.7 (`0..=128`, offset `39`).
    pub headroom_q7: u8,
    /// Effective scarcity in Q0.7 (`0..=128`, offset `40`).
    pub deficit_q7: u8,
    /// Peak observed conflict excess in Q0.7 (`0..=127`, offset `41`).
    pub conflict_q7: u8,
    /// Emitted consumptive residual energy in Q0.7 (`0..=127`, offset `42`).
    pub residual_q7: u8,
    /// Count of verified junction links (offset `43`).
    pub verified_link_count: u8,
    /// Remaining discrete exploration budget units at step end (offset `44`).
    pub budget_remaining: u8,
    /// Effective output confidence in Q0.7 (`0..=128`, offset `45`).
    pub confidence_q7: u8,
    /// Non-veto boundary tension magnitude in Q0.7 (`0..=127`, offset `46`).
    pub tension_q7: u8,
    /// Active `TENSION_KIND_*` discriminant (`0..=5`, offset `47`).
    pub tension_kind: u8,
    /// Zero-initialized reserved tail bytes (offset `48..64`).
    pub reserved: [u8; PULSE_RESERVED_LEN],
}

impl Default for BoundaryPulse {
    #[inline(always)]
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BoundaryPulse {
    /// Returns an inert, unobserved [`BoundaryPulse`] (`active_lane_mask == 0`,
    /// `primary_lane == NO_LANE_SELECTED`).
    #[inline(always)]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            epoch_id: LogicalEpoch::ZERO,
            locality_sig: 0,
            parent_delta_epochs: 0,
            source_port_mask: 0,
            selected_port_mask: 0,
            dropped_port_mask: 0,
            vetoed_clause_mask: 0,
            egress_blocked_mask: 0,
            pressure_q15: 0,
            pressure_delta_q15: 0,
            pulse_flags: 0,
            tension_port_mask: 0,
            space_tag: 0,
            active_lane_mask: 0,
            primary_lane: NO_LANE_SELECTED,
            tag_violation_mask: 0,
            active_tag_mask: 0,
            taint_restrict_mask: 0,
            state_code: 0,
            trigger_code: PULSE_TRIGGER_NONE,
            headroom_q7: 0,
            deficit_q7: 0,
            conflict_q7: 0,
            residual_q7: 0,
            verified_link_count: 0,
            budget_remaining: 0,
            confidence_q7: 0,
            tension_q7: 0,
            tension_kind: TENSION_KIND_NONE,
            reserved: [0; PULSE_RESERVED_LEN],
        }
    }

    /// Decodes `tension_kind` fail-closed into [`TensionKind`].
    #[inline(always)]
    #[must_use]
    pub const fn decoded_tension_kind(&self) -> Option<TensionKind> {
        TensionKind::from_code(self.tension_kind)
    }

    /// Returns the dominant [`Lacuna`] reading encoded in `state_code`.
    #[inline(always)]
    #[must_use]
    pub const fn lacuna(&self) -> Lacuna {
        Lacuna::from_code(self.state_code & PULSE_STATE_LACUNA_MASK)
    }

    /// Returns the highest granted `CLEARANCE_CODE_*` encoded in `state_code`.
    #[inline(always)]
    #[must_use]
    pub const fn clearance_code(&self) -> u8 {
        (self.state_code >> PULSE_STATE_CLEARANCE_SHIFT) & PULSE_STATE_LACUNA_MASK
    }

    /// Returns `true` when this pulse is inert (unobserved, zero junction and residual force).
    #[inline(always)]
    #[must_use]
    pub const fn is_inert(&self) -> bool {
        (self.pulse_flags & (PULSE_FLAG_OBSERVED | PULSE_FLAG_JUNCTION_ACTIVE | PULSE_FLAG_FAULT))
            == 0
            && !self.lacuna().observed()
            && self.residual_q7 == 0
            && self.confidence_q7 == 0
    }

    /// Returns `true` when a fault flag is set or the dominant reading is `Undefined`.
    #[inline(always)]
    #[must_use]
    pub const fn is_fault(&self) -> bool {
        ((self.pulse_flags & PULSE_FLAG_FAULT) != 0)
            | ((self.state_code & PULSE_STATE_LACUNA_MASK) == LACUNA_CODE_UNDEFINED)
    }

    /// Validates numeric ranges, lane consistency, known flag masks, and zeroed reserved bytes.
    #[inline(always)]
    #[must_use]
    pub const fn validate_invariants(&self) -> bool {
        let mut reserved_zero = true;
        let mut i = 0usize;
        while i < PULSE_RESERVED_LEN {
            reserved_zero &= self.reserved[i] == 0;
            i += 1;
        }
        let flags_ok = (self.pulse_flags & PULSE_FLAGS_RESERVED_MASK) == 0;
        let pressure_ok = self.pressure_q15 <= Q15_UNIT;
        let q7_unit_ok = (self.headroom_q7 <= Q7_UNIT)
            & (self.deficit_q7 <= Q7_UNIT)
            & (self.confidence_q7 <= Q7_UNIT);
        let q7_max_ok = (self.conflict_q7 <= Q7_MAX)
            & (self.residual_q7 <= Q7_MAX)
            & (self.tension_q7 <= Q7_MAX);
        let tension_ok = self.tension_kind <= TENSION_KIND_MAX;
        let active_tag_ok = (self.active_tag_mask & !POLICY_TAG_KNOWN_MASK) == 0;
        let taint_ok = (self.taint_restrict_mask & !RESTRICT_UPWARD_TAINT_MASK) == 0;
        let state_ok = (self.state_code & !PULSE_STATE_MASK) == 0;
        let trigger_ok = self.trigger_code <= PULSE_TRIGGER_FAULT;
        let lane_ok = if self.active_lane_mask == 0 {
            self.primary_lane == NO_LANE_SELECTED
        } else {
            ((self.primary_lane as usize) < MAX_LANES)
                && (self.active_lane_mask == (1u8 << self.primary_lane))
        };
        reserved_zero
            & flags_ok
            & pressure_ok
            & q7_unit_ok
            & q7_max_ok
            & tension_ok
            & active_tag_ok
            & taint_ok
            & state_ok
            & trigger_ok
            & lane_ok
    }
}

const _: () = {
    assert!(size_of::<BoundaryPulse>() == ATOMIC_FRAME_BYTES);
    assert!(align_of::<BoundaryPulse>() == ATOMIC_FRAME_BYTES);
};

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;
    use crate::invariants::{CLEARANCE_CODE_COMMIT, LACUNA_CODE_INTERIOR};

    #[test]
    fn boundary_pulse_layout_has_zero_implicit_padding_and_tail_reserve() {
        assert_eq!(offset_of!(BoundaryPulse, epoch_id), 0);
        assert_eq!(offset_of!(BoundaryPulse, locality_sig), 4);
        assert_eq!(offset_of!(BoundaryPulse, parent_delta_epochs), 8);
        assert_eq!(offset_of!(BoundaryPulse, source_port_mask), 12);
        assert_eq!(offset_of!(BoundaryPulse, selected_port_mask), 14);
        assert_eq!(offset_of!(BoundaryPulse, dropped_port_mask), 16);
        assert_eq!(offset_of!(BoundaryPulse, vetoed_clause_mask), 18);
        assert_eq!(offset_of!(BoundaryPulse, egress_blocked_mask), 20);
        assert_eq!(offset_of!(BoundaryPulse, pressure_q15), 22);
        assert_eq!(offset_of!(BoundaryPulse, pressure_delta_q15), 24);
        assert_eq!(offset_of!(BoundaryPulse, pulse_flags), 26);
        assert_eq!(offset_of!(BoundaryPulse, tension_port_mask), 28);
        assert_eq!(offset_of!(BoundaryPulse, space_tag), 30);
        assert_eq!(offset_of!(BoundaryPulse, active_lane_mask), 32);
        assert_eq!(offset_of!(BoundaryPulse, primary_lane), 33);
        assert_eq!(offset_of!(BoundaryPulse, tag_violation_mask), 34);
        assert_eq!(offset_of!(BoundaryPulse, state_code), 37);
        assert_eq!(offset_of!(BoundaryPulse, headroom_q7), 39);
        assert_eq!(offset_of!(BoundaryPulse, verified_link_count), 43);
        assert_eq!(offset_of!(BoundaryPulse, budget_remaining), 44);
        assert_eq!(offset_of!(BoundaryPulse, confidence_q7), 45);
        assert_eq!(offset_of!(BoundaryPulse, tension_q7), 46);
        assert_eq!(offset_of!(BoundaryPulse, tension_kind), 47);
        assert_eq!(offset_of!(BoundaryPulse, reserved), 48);
        assert_eq!(
            offset_of!(BoundaryPulse, reserved) + PULSE_RESERVED_LEN,
            ATOMIC_FRAME_BYTES
        );
    }

    #[test]
    fn pulse_state_packing_fault_detection_and_invariants() {
        let mut p = BoundaryPulse::zeroed();
        assert_eq!(p.active_lane_mask, 0);
        assert_eq!(p.primary_lane, NO_LANE_SELECTED);
        assert!(p.is_inert() && p.validate_invariants() && !p.is_fault());
        p.state_code = pack_pulse_state(LACUNA_CODE_INTERIOR, CLEARANCE_CODE_COMMIT);
        assert_eq!(p.lacuna(), Lacuna::Interior);
        assert_eq!(p.clearance_code(), CLEARANCE_CODE_COMMIT);
        assert!(p.validate_invariants() && !p.is_inert());
        p.state_code = pack_pulse_state(LACUNA_CODE_UNDEFINED, 0);
        assert!(p.is_fault());

        // Reserved upper pulse_flags bits (0xF000) and non-zero reserved tail fail closed.
        let mut bad_flags = BoundaryPulse::zeroed();
        bad_flags.pulse_flags = 1u16 << 12;
        assert!(!bad_flags.validate_invariants());
        let mut bad_tension = BoundaryPulse::zeroed();
        bad_tension.tension_kind = TENSION_KIND_MAX + 1;
        assert!(!bad_tension.validate_invariants());
        let mut bad_lane = BoundaryPulse::zeroed();
        bad_lane.primary_lane = MAX_LANES as u8;
        assert!(!bad_lane.validate_invariants());
        // Ambiguous no-lane representation (`active_lane_mask == 0` with `primary_lane == 0`) fails closed.
        let mut bad_ambiguous_lane = BoundaryPulse::zeroed();
        bad_ambiguous_lane.primary_lane = 0;
        assert!(!bad_ambiguous_lane.validate_invariants());
        let mut bad_lane_mask = BoundaryPulse::zeroed();
        bad_lane_mask.primary_lane = 0;
        bad_lane_mask.active_lane_mask = 1 << 1;
        assert!(!bad_lane_mask.validate_invariants());
        let mut bad_multi_lane = BoundaryPulse::zeroed();
        bad_multi_lane.primary_lane = 0;
        bad_multi_lane.active_lane_mask = 0b11;
        assert!(!bad_multi_lane.validate_invariants());
        let mut ok_selected_lane = BoundaryPulse::zeroed();
        ok_selected_lane.primary_lane = 0;
        ok_selected_lane.active_lane_mask = 1 << 0;
        assert!(ok_selected_lane.validate_invariants());

        // Undefined active_tag_mask bits outside POLICY_TAG_KNOWN_MASK (0xC0) must fail closed.
        let mut ok_tags = BoundaryPulse::zeroed();
        ok_tags.active_tag_mask = POLICY_TAG_KNOWN_MASK;
        assert!(ok_tags.validate_invariants());
        for bit in [0x40u8, 0x80u8, !POLICY_TAG_KNOWN_MASK] {
            let mut bad_tag = BoundaryPulse::zeroed();
            bad_tag.active_tag_mask = bit;
            assert!(!bad_tag.validate_invariants());
        }

        // Negative controls for remaining validate_invariants() clauses:
        // state_code upper bits, trigger_code bound, pressure_q15 bound, Q7_UNIT bounds,
        // Q7_MAX bounds, taint_restrict_mask forbidden bits, and NO_LANE_SELECTED + active mask.
        for bad_state in [0x10u8, 0x80u8, !PULSE_STATE_MASK] {
            let mut m = BoundaryPulse::zeroed();
            m.state_code = bad_state;
            assert!(!m.validate_invariants());
        }
        let mut bad_trigger = BoundaryPulse::zeroed();
        bad_trigger.trigger_code = PULSE_TRIGGER_FAULT + 1;
        assert!(!bad_trigger.validate_invariants());

        let mut ok_pressure = BoundaryPulse::zeroed();
        ok_pressure.pressure_q15 = Q15_UNIT;
        assert!(ok_pressure.validate_invariants());
        let mut bad_pressure = BoundaryPulse::zeroed();
        bad_pressure.pressure_q15 = Q15_UNIT + 1;
        assert!(!bad_pressure.validate_invariants());

        for mutate in [
            |m: &mut BoundaryPulse| m.headroom_q7 = Q7_UNIT + 1,
            |m: &mut BoundaryPulse| m.deficit_q7 = Q7_UNIT + 1,
            |m: &mut BoundaryPulse| m.confidence_q7 = Q7_UNIT + 1,
            |m: &mut BoundaryPulse| m.conflict_q7 = Q7_MAX + 1,
            |m: &mut BoundaryPulse| m.residual_q7 = Q7_MAX + 1,
            |m: &mut BoundaryPulse| m.tension_q7 = Q7_MAX + 1,
        ] {
            let mut m = BoundaryPulse::zeroed();
            mutate(&mut m);
            assert!(!m.validate_invariants());
        }

        let mut ok_taint = BoundaryPulse::zeroed();
        ok_taint.taint_restrict_mask = RESTRICT_UPWARD_TAINT_MASK;
        assert!(ok_taint.validate_invariants());
        for bad_taint in [!RESTRICT_UPWARD_TAINT_MASK, 0x01u8, 0x80u8] {
            if (bad_taint & !RESTRICT_UPWARD_TAINT_MASK) != 0 {
                let mut m = BoundaryPulse::zeroed();
                m.taint_restrict_mask = bad_taint;
                assert!(!m.validate_invariants());
            }
        }

        let mut ok_no_lane = BoundaryPulse::zeroed();
        ok_no_lane.primary_lane = NO_LANE_SELECTED;
        assert!(ok_no_lane.validate_invariants());
        let mut bad_no_lane = BoundaryPulse::zeroed();
        bad_no_lane.primary_lane = NO_LANE_SELECTED;
        bad_no_lane.active_lane_mask = 1;
        assert!(!bad_no_lane.validate_invariants());

        for idx in 0..PULSE_RESERVED_LEN {
            let mut bad_res = BoundaryPulse::zeroed();
            bad_res.reserved[idx] = 1;
            assert!(
                !bad_res.validate_invariants(),
                "non-zero BoundaryPulse::reserved[{idx}] must fail closed"
            );
        }
    }
}
