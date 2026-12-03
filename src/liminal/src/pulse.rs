// name: src/liminal/src/pulse.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified 64-byte (`1` cache line, zero implicit padding) domain-agnostic boundary pulse
//! ([`BoundaryPulse`]) emitted at the outer edge of any `Lv.1` arbitration step.
//!
//! Strictly `#![no_std]` and `#![forbid(unsafe_code)]`, `0 alloc`, `0` float arithmetic.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::{align_of, size_of};

use crate::invariants::{
    CUT_PHASE_BOTTOM, CUT_PHASE_SHIFT, CUT_REGION_SHIFT, CUT_REGION_UNMARKED, CUT_STATE_MASK,
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_SELF_REF, LACUNA_CODE_UNDEFINED, LACUNA_CODE_UNOBSERVED,
    POD_SIZE_BOUNDARY_PULSE, PULSE_FLAG_EXTERIOR_ALERT, PULSE_FLAG_FAULT, PULSE_FLAG_OBSERVED,
    PULSE_FLAG_SEAM_ACTIVE, PULSE_KNOWN_FLAGS, PULSE_RESERVED_LEN, PULSE_TRIGGER_FAULT,
    PULSE_TRIGGER_NONE, Q7_MAX, Q7_UNIT, Q15_UNIT, RESTRICT_UPWARD_TAINT_MASK, TWO_BIT_MASK,
};
use crate::partition::LacunaPartition8;
use crate::policy::TaintRestrict;
use crate::select::branchless_select_u8;

/// Packs `(origin, region, phase)` into a 6-bit [`BoundaryPulse::cut_state_code`].
#[inline(always)]
#[must_use]
pub const fn pack_cut_state_code(origin: u8, region: u8, phase: u8) -> u8 {
    (origin & TWO_BIT_MASK)
        | ((region & TWO_BIT_MASK) << CUT_REGION_SHIFT)
        | ((phase & TWO_BIT_MASK) << CUT_PHASE_SHIFT)
}

/// Extracts the 2-bit `CUT_ORIGIN_*` code from `cut_state_code`.
#[inline(always)]
#[must_use]
pub const fn unpack_cut_origin(code: u8) -> u8 {
    code & TWO_BIT_MASK
}

/// Extracts the 2-bit `CUT_REGION_*` code from `cut_state_code`.
#[inline(always)]
#[must_use]
pub const fn unpack_cut_region(code: u8) -> u8 {
    (code >> CUT_REGION_SHIFT) & TWO_BIT_MASK
}

/// Extracts the 2-bit `CUT_PHASE_*` code from `cut_state_code`.
#[inline(always)]
#[must_use]
pub const fn unpack_cut_phase(code: u8) -> u8 {
    (code >> CUT_PHASE_SHIFT) & TWO_BIT_MASK
}

/// Unified 64-byte (`#[repr(C, align(64))]`, 1 cache line, zero implicit padding) boundary pulse
/// summarizing one arbitration step for fractal parent folding or external telemetry.
///
/// All-zero memory represents an inert, unobserved (`Unmarked`), zero-force pulse.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryPulse {
    /// Monotonic logical step or epoch counter.
    pub epoch_id: u32,
    /// 4x8-bit locality signature emitted across the outer boundary.
    pub locality_sig: u32,
    /// Active observed source ports in this step (`16`-bit).
    pub source_port_mask: u16,
    /// Final resolved safe port wiring mask (`16`-bit).
    pub selected_port_mask: u16,
    /// Ports dropped or vetoed by policy or confinement rails (`16`-bit).
    pub dropped_port_mask: u16,
    /// Bitmask of fired `PolicyClause` entries (`16`-bit).
    pub vetoed_clause_mask: u16,
    /// Instantaneous normalized pressure in Q0.15 (`0..=32768`).
    pub pressure_q15: u16,
    /// Signed pressure delta relative to EMA baseline in Q0.15.
    pub pressure_delta_q15: i16,
    /// Bitmask of adopted routing lanes (`8`-bit).
    pub active_lane_mask: u8,
    /// Primary winning lane index (`0..8`, or sentinel `0xFF` when none).
    pub primary_lane: u8,
    /// Adopted ensemble width (`0..=4`).
    pub ensemble_k: u8,
    /// Bitmask of fired `TagClause` entries (`8`-bit).
    pub tag_violation_mask: u8,
    /// Collapsed active `PolicyTag` union across the step (`8`-bit).
    pub active_tag_mask: u8,
    /// Runtime propagated upward-taint restriction bits (`LOCAL_ONLY | NO_EGRESS | EPHEMERAL`).
    pub taint_restrict_mask: u8,
    /// Packed 6-bit cut coordinate (`origin | region<<2 | phase<<4`).
    pub cut_state_code: u8,
    /// Active `PULSE_TRIGGER_*` reaction code.
    pub trigger_code: u8,
    /// Effective physical headroom in Q0.7 (`0..=128`).
    pub headroom_q7: u8,
    /// Effective scarcity/deficit in Q0.7 (`0..=128`).
    pub deficit_q7: u8,
    /// Peak observed conflict excess in Q0.7 (`0..=127`).
    pub conflict_q7: u8,
    /// Emitted consumptive residual energy in Q0.7 (`0..=127`).
    pub residual_q7: u8,
    /// 16-byte 8-granule 4-state `Lacuna` partition (`align(16)`).
    pub partition: LacunaPartition8,
    /// Ports blocked specifically by egress confinement (`16`-bit).
    pub egress_blocked_mask: u16,
    /// Bitwise OR of `PULSE_FLAG_*` summary indicators.
    pub pulse_flags: u16,
    /// Count of `Actual x Actual` verified seam links.
    pub verified_link_count: u8,
    /// Count of `Actual x Predicted` bridged seam links.
    pub bridged_link_count: u8,
    /// Count of `Predicted x Predicted` latent echo couplings.
    pub latent_echo_count: u8,
    /// Remaining discrete exploration budget units at step end.
    pub budget_remaining: u8,
    /// Effective output confidence in Q0.7 (`0..=128`).
    pub confidence_q7: u8,
    /// Count of minted `ActionPermit` witnesses.
    pub action_permit_count: u8,
    /// Count of minted `GroundPermit` witnesses.
    pub ground_permit_count: u8,
    /// Explicit zero-initialized reserved tail bytes.
    pub reserved: [u8; PULSE_RESERVED_LEN],
}

impl Default for BoundaryPulse {
    #[inline(always)]
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BoundaryPulse {
    /// Returns an all-zero inert [`BoundaryPulse`].
    #[inline(always)]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            epoch_id: 0,
            locality_sig: 0,
            source_port_mask: 0,
            selected_port_mask: 0,
            dropped_port_mask: 0,
            vetoed_clause_mask: 0,
            pressure_q15: 0,
            pressure_delta_q15: 0,
            active_lane_mask: 0,
            primary_lane: 0,
            ensemble_k: 0,
            tag_violation_mask: 0,
            active_tag_mask: 0,
            taint_restrict_mask: 0,
            cut_state_code: 0,
            trigger_code: PULSE_TRIGGER_NONE,
            headroom_q7: 0,
            deficit_q7: 0,
            conflict_q7: 0,
            residual_q7: 0,
            partition: LacunaPartition8::zeroed(),
            egress_blocked_mask: 0,
            pulse_flags: 0,
            verified_link_count: 0,
            bridged_link_count: 0,
            latent_echo_count: 0,
            budget_remaining: 0,
            confidence_q7: 0,
            action_permit_count: 0,
            ground_permit_count: 0,
            reserved: [0; PULSE_RESERVED_LEN],
        }
    }

    /// Returns `true` when this pulse is inert (unobserved, unmarked, zero seam/residual force).
    #[inline(always)]
    #[must_use]
    pub const fn is_inert(&self) -> bool {
        (self.pulse_flags & (PULSE_FLAG_OBSERVED | PULSE_FLAG_SEAM_ACTIVE | PULSE_FLAG_FAULT)) == 0
            && unpack_cut_region(self.cut_state_code) == CUT_REGION_UNMARKED
            && self.residual_q7 == 0
            && self.confidence_q7 == 0
    }

    /// Returns `true` when any fault indicator is active.
    #[inline(always)]
    #[must_use]
    pub const fn is_fault(&self) -> bool {
        ((self.pulse_flags & PULSE_FLAG_FAULT) != 0)
            | (unpack_cut_phase(self.cut_state_code) == CUT_PHASE_BOTTOM)
            | self.partition.has_undefined_bottom()
            | ((self.partition.dominant_lacuna & TWO_BIT_MASK) == LACUNA_CODE_UNDEFINED)
    }

    /// Returns `true` when [`PULSE_FLAG_OBSERVED`] is set.
    #[inline(always)]
    #[must_use]
    pub const fn is_observed(&self) -> bool {
        (self.pulse_flags & PULSE_FLAG_OBSERVED) != 0
    }

    /// Returns `true` when exterior excursion or active conflict is signaled.
    #[inline(always)]
    #[must_use]
    pub const fn has_exterior_alert(&self) -> bool {
        ((self.pulse_flags & PULSE_FLAG_EXTERIOR_ALERT) != 0) | self.partition.has_exterior_gap()
    }

    /// Returns the runtime upward-taint restriction wrapper for this pulse.
    #[inline(always)]
    #[must_use]
    pub const fn taint_restrict(&self) -> TaintRestrict {
        TaintRestrict::from_raw_masked(self.taint_restrict_mask)
    }

    /// Monotonically propagates upward-taintable restriction bits from a child space into `self`.
    #[inline(always)]
    pub const fn propagate_child_taint(&mut self, child_taint: TaintRestrict) {
        self.taint_restrict_mask = self.taint_restrict().propagate_upward(child_taint).raw();
    }

    /// Branchlessly derives the canonical 2-bit `Lacuna` state code.
    #[inline(always)]
    #[must_use]
    pub const fn lacuna_code(&self) -> u8 {
        let dom = self.partition.dominant_lacuna & TWO_BIT_MASK;
        let is_fault = self.is_fault();
        let is_ext = self.has_exterior_alert() | (dom == LACUNA_CODE_EXTERIOR);
        let is_self = self.is_observed()
            | (self.partition.self_ref_mask != 0)
            | (dom == LACUNA_CODE_SELF_REF);
        let c1 = branchless_select_u8(is_self, LACUNA_CODE_SELF_REF, LACUNA_CODE_UNOBSERVED);
        let c2 = branchless_select_u8(is_ext, LACUNA_CODE_EXTERIOR, c1);
        branchless_select_u8(is_fault, LACUNA_CODE_UNDEFINED, c2)
    }

    /// Validates numeric ranges, known flag masks, and zeroed reserved bytes branchlessly.
    #[inline(always)]
    #[must_use]
    pub const fn validate_invariants(&self) -> bool {
        let mut res_zero = true;
        let mut i = 0usize;
        while i < PULSE_RESERVED_LEN {
            res_zero &= self.reserved[i] == 0;
            i += 1;
        }
        let flags_ok = (self.pulse_flags & !PULSE_KNOWN_FLAGS) == 0;
        let pressure_ok = self.pressure_q15 <= Q15_UNIT;
        let q7_unit_ok = (self.headroom_q7 <= Q7_UNIT)
            & (self.deficit_q7 <= Q7_UNIT)
            & (self.confidence_q7 <= Q7_UNIT);
        let q7_max_ok = (self.conflict_q7 <= Q7_MAX) & (self.residual_q7 <= Q7_MAX);
        let taint_ok = (self.taint_restrict_mask & !RESTRICT_UPWARD_TAINT_MASK) == 0;
        let cut_ok = (self.cut_state_code & !CUT_STATE_MASK) == 0;
        let trig_ok = self.trigger_code <= PULSE_TRIGGER_FAULT;
        res_zero & flags_ok & pressure_ok & q7_unit_ok & q7_max_ok & taint_ok & cut_ok & trig_ok
    }
}

const _: () = {
    assert!(size_of::<BoundaryPulse>() == POD_SIZE_BOUNDARY_PULSE);
    assert!(align_of::<BoundaryPulse>() == POD_SIZE_BOUNDARY_PULSE);
};

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;
    use crate::invariants::{
        CUT_ORIGIN_FROM_BOUNDARY, CUT_PHASE_GROUND_PERMIT, CUT_REGION_SHARED, RESTRICT_LOCAL_ONLY,
    };

    #[test]
    fn boundary_pulse_layout_has_zero_implicit_padding() {
        assert_eq!(offset_of!(BoundaryPulse, epoch_id), 0);
        assert_eq!(offset_of!(BoundaryPulse, locality_sig), 4);
        assert_eq!(offset_of!(BoundaryPulse, source_port_mask), 8);
        assert_eq!(offset_of!(BoundaryPulse, selected_port_mask), 10);
        assert_eq!(offset_of!(BoundaryPulse, dropped_port_mask), 12);
        assert_eq!(offset_of!(BoundaryPulse, vetoed_clause_mask), 14);
        assert_eq!(offset_of!(BoundaryPulse, pressure_q15), 16);
        assert_eq!(offset_of!(BoundaryPulse, pressure_delta_q15), 18);
        assert_eq!(offset_of!(BoundaryPulse, active_lane_mask), 20);
        assert_eq!(offset_of!(BoundaryPulse, primary_lane), 21);
        assert_eq!(offset_of!(BoundaryPulse, ensemble_k), 22);
        assert_eq!(offset_of!(BoundaryPulse, tag_violation_mask), 23);
        assert_eq!(offset_of!(BoundaryPulse, active_tag_mask), 24);
        assert_eq!(offset_of!(BoundaryPulse, taint_restrict_mask), 25);
        assert_eq!(offset_of!(BoundaryPulse, cut_state_code), 26);
        assert_eq!(offset_of!(BoundaryPulse, trigger_code), 27);
        assert_eq!(offset_of!(BoundaryPulse, headroom_q7), 28);
        assert_eq!(offset_of!(BoundaryPulse, deficit_q7), 29);
        assert_eq!(offset_of!(BoundaryPulse, conflict_q7), 30);
        assert_eq!(offset_of!(BoundaryPulse, residual_q7), 31);
        assert_eq!(offset_of!(BoundaryPulse, partition), 32);
        assert_eq!(offset_of!(BoundaryPulse, egress_blocked_mask), 48);
        assert_eq!(offset_of!(BoundaryPulse, pulse_flags), 50);
        assert_eq!(offset_of!(BoundaryPulse, verified_link_count), 52);
        assert_eq!(offset_of!(BoundaryPulse, bridged_link_count), 53);
        assert_eq!(offset_of!(BoundaryPulse, latent_echo_count), 54);
        assert_eq!(offset_of!(BoundaryPulse, budget_remaining), 55);
        assert_eq!(offset_of!(BoundaryPulse, confidence_q7), 56);
        assert_eq!(offset_of!(BoundaryPulse, action_permit_count), 57);
        assert_eq!(offset_of!(BoundaryPulse, ground_permit_count), 58);
        assert_eq!(offset_of!(BoundaryPulse, reserved), 59);
    }

    #[test]
    fn boundary_pulse_pack_unpack_and_invariants() {
        let mut p = BoundaryPulse::zeroed();
        assert!(p.is_inert());
        assert!(p.validate_invariants());
        let code = pack_cut_state_code(
            CUT_ORIGIN_FROM_BOUNDARY,
            CUT_REGION_SHARED,
            CUT_PHASE_GROUND_PERMIT,
        );
        assert_eq!(unpack_cut_origin(code), CUT_ORIGIN_FROM_BOUNDARY);
        assert_eq!(unpack_cut_region(code), CUT_REGION_SHARED);
        assert_eq!(unpack_cut_phase(code), CUT_PHASE_GROUND_PERMIT);
        p.cut_state_code = code;
        p.propagate_child_taint(TaintRestrict::from_raw_masked(RESTRICT_LOCAL_ONLY));
        assert!(p.taint_restrict().blocks_external_egress());
        assert!(p.validate_invariants());
    }
}
