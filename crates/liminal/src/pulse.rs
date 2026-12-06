// name: crates/liminal/src/pulse.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified 64-byte (one cache line, zero implicit padding) boundary pulse ([`BoundaryPulse`])
//! emitted at the outer edge of any `Lv.1` arbitration step.

use core::mem::{align_of, size_of};

use crate::axiom::Lacuna;
use crate::epoch::LogicalEpoch;
use crate::invariants::{
    ATOMIC_FRAME_BYTES, LACUNA_CODE_UNDEFINED, PULSE_FLAG_EXTERIOR_ALERT, PULSE_FLAG_FAULT,
    PULSE_FLAG_OBSERVED, PULSE_FLAG_SEAM_ACTIVE, PULSE_KNOWN_FLAGS, PULSE_RESERVED_LEN,
    PULSE_STATE_CLEARANCE_SHIFT, PULSE_STATE_LACUNA_MASK, PULSE_STATE_MASK, PULSE_TRIGGER_FAULT,
    PULSE_TRIGGER_NONE, Q7_MAX, Q7_UNIT, Q15_UNIT, RESTRICT_UPWARD_TAINT_MASK,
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
/// All-zero memory represents an inert, unobserved, zero-force pulse. The final `21` bytes are
/// reserved and must stay zero so a future continuation frame can claim them without growing the
/// 64-byte control frame.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryPulse {
    /// Monotonic logical step or epoch counter.
    pub epoch_id: LogicalEpoch,
    /// 4x8-bit locality signature emitted across the outer boundary.
    pub locality_sig: u32,
    /// Active observed source ports in this step.
    pub source_port_mask: u16,
    /// Final resolved safe port wiring mask.
    pub selected_port_mask: u16,
    /// Ports dropped or vetoed by policy or confinement rules.
    pub dropped_port_mask: u16,
    /// Bitmask of fired `PolicyClause` entries.
    pub vetoed_clause_mask: u16,
    /// Instantaneous normalized pressure in Q0.15 (`0..=32768`).
    pub pressure_q15: u16,
    /// Signed pressure delta relative to the EMA baseline in Q0.15.
    pub pressure_delta_q15: i16,
    /// Ports blocked specifically by egress confinement.
    pub egress_blocked_mask: u16,
    /// Bitwise OR of `PULSE_FLAG_*` summary indicators.
    pub pulse_flags: u16,
    /// Bitmask of adopted routing lanes.
    pub active_lane_mask: u8,
    /// Primary winning lane index (`0..8`, or sentinel `0xFF` when none).
    pub primary_lane: u8,
    /// Adopted ensemble width (`0..=4`).
    pub ensemble_k: u8,
    /// Bitmask of fired `TagClause` entries.
    pub tag_violation_mask: u8,
    /// Collapsed active `PolicyTag` union across the step.
    pub active_tag_mask: u8,
    /// Propagated upward-restriction bits (`LOCAL_ONLY | NO_EGRESS | EPHEMERAL`).
    pub taint_restrict_mask: u8,
    /// Packed 4-bit state: dominant `Lacuna` code plus highest granted clearance code.
    pub state_code: u8,
    /// Active `PULSE_TRIGGER_*` reaction code.
    pub trigger_code: u8,
    /// Effective physical headroom in Q0.7 (`0..=128`).
    pub headroom_q7: u8,
    /// Effective scarcity in Q0.7 (`0..=128`).
    pub deficit_q7: u8,
    /// Peak observed conflict excess in Q0.7 (`0..=127`).
    pub conflict_q7: u8,
    /// Emitted consumptive residual energy in Q0.7 (`0..=127`).
    pub residual_q7: u8,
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
    /// Count of granted `Action` clearances.
    pub action_clearance_count: u8,
    /// Count of granted `Commit` clearances.
    pub commit_clearance_count: u8,
    /// Zero-initialized reserved tail bytes.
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
            epoch_id: LogicalEpoch::ZERO,
            locality_sig: 0,
            source_port_mask: 0,
            selected_port_mask: 0,
            dropped_port_mask: 0,
            vetoed_clause_mask: 0,
            pressure_q15: 0,
            pressure_delta_q15: 0,
            egress_blocked_mask: 0,
            pulse_flags: 0,
            active_lane_mask: 0,
            primary_lane: 0,
            ensemble_k: 0,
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
            bridged_link_count: 0,
            latent_echo_count: 0,
            budget_remaining: 0,
            confidence_q7: 0,
            action_clearance_count: 0,
            commit_clearance_count: 0,
            reserved: [0; PULSE_RESERVED_LEN],
        }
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

    /// Returns `true` when this pulse is inert (unobserved, zero seam and residual force).
    #[inline(always)]
    #[must_use]
    pub const fn is_inert(&self) -> bool {
        (self.pulse_flags & (PULSE_FLAG_OBSERVED | PULSE_FLAG_SEAM_ACTIVE | PULSE_FLAG_FAULT)) == 0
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

    /// Returns `true` when exterior excursion or an exterior reading is signaled.
    #[inline(always)]
    #[must_use]
    pub const fn has_exterior_alert(&self) -> bool {
        ((self.pulse_flags & PULSE_FLAG_EXTERIOR_ALERT) != 0)
            | matches!(self.lacuna(), Lacuna::Exterior)
    }

    /// Validates numeric ranges, known flag masks, and zeroed reserved bytes.
    #[inline(always)]
    #[must_use]
    pub const fn validate_invariants(&self) -> bool {
        let mut reserved_zero = true;
        let mut i = 0usize;
        while i < PULSE_RESERVED_LEN {
            reserved_zero &= self.reserved[i] == 0;
            i += 1;
        }
        let flags_ok = (self.pulse_flags & !PULSE_KNOWN_FLAGS) == 0;
        let pressure_ok = self.pressure_q15 <= Q15_UNIT;
        let q7_unit_ok = (self.headroom_q7 <= Q7_UNIT)
            & (self.deficit_q7 <= Q7_UNIT)
            & (self.confidence_q7 <= Q7_UNIT);
        let q7_max_ok = (self.conflict_q7 <= Q7_MAX) & (self.residual_q7 <= Q7_MAX);
        let taint_ok = (self.taint_restrict_mask & !RESTRICT_UPWARD_TAINT_MASK) == 0;
        let state_ok = (self.state_code & !PULSE_STATE_MASK) == 0;
        let trigger_ok = self.trigger_code <= PULSE_TRIGGER_FAULT;
        reserved_zero
            & flags_ok
            & pressure_ok
            & q7_unit_ok
            & q7_max_ok
            & taint_ok
            & state_ok
            & trigger_ok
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
        assert_eq!(offset_of!(BoundaryPulse, source_port_mask), 8);
        assert_eq!(offset_of!(BoundaryPulse, vetoed_clause_mask), 14);
        assert_eq!(offset_of!(BoundaryPulse, pressure_q15), 16);
        assert_eq!(offset_of!(BoundaryPulse, egress_blocked_mask), 20);
        assert_eq!(offset_of!(BoundaryPulse, pulse_flags), 22);
        assert_eq!(offset_of!(BoundaryPulse, active_lane_mask), 24);
        assert_eq!(offset_of!(BoundaryPulse, state_code), 30);
        assert_eq!(offset_of!(BoundaryPulse, headroom_q7), 32);
        assert_eq!(offset_of!(BoundaryPulse, verified_link_count), 36);
        assert_eq!(offset_of!(BoundaryPulse, confidence_q7), 40);
        assert_eq!(offset_of!(BoundaryPulse, commit_clearance_count), 42);
        assert_eq!(offset_of!(BoundaryPulse, reserved), 43);
        assert_eq!(
            offset_of!(BoundaryPulse, reserved) + PULSE_RESERVED_LEN,
            ATOMIC_FRAME_BYTES
        );
    }

    #[test]
    fn pulse_state_packing_fault_detection_and_invariants() {
        let mut p = BoundaryPulse::zeroed();
        assert!(p.is_inert() && p.validate_invariants() && !p.is_fault());
        p.state_code = pack_pulse_state(LACUNA_CODE_INTERIOR, CLEARANCE_CODE_COMMIT);
        assert_eq!(p.lacuna(), Lacuna::Interior);
        assert_eq!(p.clearance_code(), CLEARANCE_CODE_COMMIT);
        assert!(p.validate_invariants() && !p.is_inert());
        p.state_code = pack_pulse_state(LACUNA_CODE_UNDEFINED, 0);
        assert!(p.is_fault());
        p.reserved[0] = 1;
        assert!(!p.validate_invariants());
    }
}
