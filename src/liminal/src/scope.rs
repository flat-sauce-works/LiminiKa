// name: src/liminal/src/scope.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Level 0 dynamic scope coordinates ([`ScopeFrame`]), compact 16-byte port observations
//! ([`PortObservation`] carrying `locality_sig: u32` strictly separated from integrity digests),
//! conservative cross-space pulse folding, and 4x4 workload projection ([`WorkloadMatrix`]).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::{align_of, size_of};

use crate::axiom::Lacuna;
use crate::invariants::{
    CROSS_SPACE_PROPAGATED_TAG_MASK, ENVELOPE_AXIS_COUNT, LACUNA_CODE_EXTERIOR,
    LACUNA_CODE_UNDEFINED, LACUNA_CODE_UNOBSERVED, LOW16_MASK, MAX_PORTS, NIBBLE_BITS, NIBBLE_MASK,
    NIBBLE_SHIFT_1, NIBBLE_SHIFT_2, NIBBLE_SHIFT_3, POD_SIZE_PORT_OBSERVATION,
    POD_SIZE_SCOPE_FRAME, POD_SIZE_WORKLOAD_MATRIX, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY,
    PORT_OBS_FLAG_CROSS_SPACE, PORT_OBS_FLAG_FAULT, PORT_OBS_FLAG_RESOLVED, PORT_OBS_FLAG_VETOED,
    PULSE_FLAG_OBSERVED, PULSE_FLAG_POLICY_VETO, PULSE_FLAG_SEAM_ACTIVE, Q7_UNIT,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_UPWARD_TAINT_MASK,
    SCOPE_FLAG_STRICT_READ_WRITE, SCOPE_KNOWN_FLAGS, WORKLOAD_COMPUTE_HEAVY, WORKLOAD_EXPLORATORY,
    WORKLOAD_EXTERNAL_IO, WORKLOAD_IDENTITY_RAW, WORKLOAD_KNOWN_MASK, WORKLOAD_LATENCY_SENSITIVE,
};
use crate::policy::{PolicyTag, TaintRestrict};
use crate::pulse::BoundaryPulse;
use crate::select::{branchless_min_u8, branchless_select_u8};

// ===================================================================
// 1. Dynamic Directed Scope Coordinate (`ScopeFrame`, 8 B)
// ===================================================================

/// Portable 8-byte (`#[repr(C)]`, zero implicit padding) runtime scope coordinate specifying
/// active focal port(s) and directed read/write masks across a 16-port composite space.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ScopeFrame {
    /// Bitmask of focal (perspective-origin) port(s) for this step.
    pub focal_mask: u16,
    /// Bitmask of ports read as inputs during this step (taint sources).
    pub read_mask: u16,
    /// Bitmask of ports written as targets during this step (egress/mutation sinks).
    pub write_mask: u16,
    /// Bitwise OR of `SCOPE_FLAG_*` behavioral flags.
    pub flags: u16,
}

impl ScopeFrame {
    /// Returns an empty inert [`ScopeFrame`].
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            focal_mask: 0,
            read_mask: 0,
            write_mask: 0,
            flags: 0,
        }
    }

    /// Constructs a [`ScopeFrame`] with explicit focal, read, write, and flag bitmasks.
    #[inline(always)]
    #[must_use]
    pub const fn new(focal_mask: u16, read_mask: u16, write_mask: u16, flags: u16) -> Self {
        Self {
            focal_mask,
            read_mask,
            write_mask,
            flags,
        }
    }

    /// Returns the union of all participating ports (`focal_mask | read_mask | write_mask`).
    #[inline(always)]
    #[must_use]
    pub const fn active_mask(self) -> u16 {
        self.focal_mask | self.read_mask | self.write_mask
    }

    /// Returns `true` when no port bits are active.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.active_mask() == 0
    }

    /// Validates structural invariants against a populated `valid_port_mask`.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self, valid_port_mask: u16) -> bool {
        let flags_ok = (self.flags & !SCOPE_KNOWN_FLAGS) == 0;
        let ports_ok = (self.active_mask() & !valid_port_mask) == 0;
        let strict = (self.flags & SCOPE_FLAG_STRICT_READ_WRITE) != 0;
        let strict_ok = !strict
            || ((self.read_mask != 0)
                & (self.write_mask != 0)
                & ((self.focal_mask & !(self.read_mask | self.write_mask)) == 0));
        flags_ok & ports_ok & strict_ok
    }

    /// Branchlessly aggregates upward-taintable restriction bits strictly across ports selected
    /// in `self.read_mask`.
    #[inline(always)]
    #[must_use]
    pub const fn propagated_read_taint(self, port_restricts: &[u8; MAX_PORTS]) -> TaintRestrict {
        let mut taint = 0u8;
        let mut i = 0usize;
        while i < MAX_PORTS {
            let bit = ((self.read_mask >> i) & 1) as u8;
            let mask = 0u8.wrapping_sub(bit);
            taint |= port_restricts[i] & mask;
            i += 1;
        }
        TaintRestrict::from_raw_masked(taint)
    }

    /// Returns `true` when `read_mask` carries `RESTRICT_NO_EGRESS` or `RESTRICT_LOCAL_ONLY`
    /// taint while `write_mask` targets at least one port tagged with [`POLICY_TAG_EGRESS_SINK`].
    #[inline(always)]
    #[must_use]
    pub const fn blocks_write_egress(
        self,
        port_restricts: &[u8; MAX_PORTS],
        port_tags: &[PolicyTag; MAX_PORTS],
    ) -> bool {
        let read_taint = self.propagated_read_taint(port_restricts);
        let no_egress =
            read_taint.blocks_external_egress() | read_taint.contains(RESTRICT_LOCAL_ONLY);
        let mut write_tags = 0u8;
        let mut i = 0usize;
        while i < MAX_PORTS {
            let bit = ((self.write_mask >> i) & 1) as u8;
            let mask = 0u8.wrapping_sub(bit);
            write_tags |= port_tags[i].raw() & mask;
            i += 1;
        }
        let targets_egress = (write_tags & POLICY_TAG_EGRESS_SINK) != 0;
        no_egress & targets_egress
    }
}

// ===================================================================
// 2. Compact 16-Byte Port Observation (`locality_sig` Only)
// ===================================================================

/// Portable 16-byte (`#[repr(C, align(4))]`, zero implicit padding) single-step port observation.
///
/// Carries strictly a 4x8-bit neighborhood locality signature (`locality_sig: u32`) for contact
/// imprinting; tamper-detection integrity digests (`CRC32` / `SHA-256`) belong exclusively to the
/// storage and integrity layers and never share this structure.
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PortObservation {
    /// 4x8-bit locality-preserving neighborhood signature for contact band matching.
    pub locality_sig: u32,
    /// Externally tare-subtracted instantaneous pressure excess in Q0.15 (`0..=32768`).
    pub pressure_q15: u16,
    /// Encoded [`Lacuna`] state (`0=Unobserved`, `1=SelfRef`, `2=Exterior`, `3=Undefined`).
    pub lacuna_code: u8,
    /// Effective 8-bit [`PolicyTag`] bitset.
    pub policy_tag: u8,
    /// Upward-taintable restriction bits (`RESTRICT_UPWARD_TAINT_MASK`).
    pub restrict_mask: u8,
    /// Externally tare-subtracted conflict excess in Q0.7 (`0..=127`).
    pub conflict_q7: u8,
    /// Externally tare-subtracted scarcity/deficit excess in Q0.7 (`0..=128`).
    pub deficit_q7: u8,
    /// Effective signal strength or confidence excess in Q0.7 (`0..=128`).
    pub confidence_q7: u8,
    /// Bitwise OR of `PORT_OBS_FLAG_*` provenance and fault indicators.
    pub obs_flags: u8,
    /// Saturating logical age in steps since emission (`0..=255`).
    pub age_epochs: u8,
    /// Low 16 bits of the emitting logical epoch identifier.
    pub source_epoch_low16: u16,
}

impl PortObservation {
    /// Returns an inert zero-aperture [`Lacuna::Unobserved`] observation.
    #[inline(always)]
    #[must_use]
    pub const fn unobserved() -> Self {
        Self {
            locality_sig: 0,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_UNOBSERVED,
            policy_tag: 0,
            restrict_mask: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: 0,
            obs_flags: 0,
            age_epochs: 0,
            source_epoch_low16: 0,
        }
    }

    /// Decodes `lacuna_code` fail-closed into [`Lacuna`].
    #[inline(always)]
    #[must_use]
    pub const fn lacuna(self) -> Lacuna {
        Lacuna::from_code(self.lacuna_code)
    }

    /// Returns the decoded [`PolicyTag`] bitset.
    #[inline(always)]
    #[must_use]
    pub const fn tags(self) -> PolicyTag {
        PolicyTag::new(self.policy_tag)
    }

    /// Returns the masked upward-taintable [`TaintRestrict`].
    #[inline(always)]
    #[must_use]
    pub const fn taint(self) -> TaintRestrict {
        TaintRestrict::from_raw_masked(self.restrict_mask)
    }

    /// Returns `true` when this observation crossed a space boundary.
    #[inline(always)]
    #[must_use]
    pub const fn is_cross_space(self) -> bool {
        (self.obs_flags & PORT_OBS_FLAG_CROSS_SPACE) != 0
    }

    /// Returns `true` when this observation carries a terminal fault or `Lacuna::Undefined`.
    #[inline(always)]
    #[must_use]
    pub const fn is_fault(self) -> bool {
        ((self.obs_flags & PORT_OBS_FLAG_FAULT) != 0) | (self.lacuna_code == LACUNA_CODE_UNDEFINED)
    }

    /// Conservatively folds a 64-byte [`BoundaryPulse`] and its emitted [`PolicyTag`] from an
    /// external space into a 16-byte [`PortObservation`] (`0 alloc`, branchless):
    /// - Faults map irreversibly to `Lacuna::Undefined` with zero confidence.
    /// - Observed cross-space pulses demote to `Lacuna::Exterior`.
    /// - Hazard tags and `LOCAL_ONLY` propagate monotonically while privilege qualifiers are stripped.
    #[inline(always)]
    #[must_use]
    pub const fn from_cross_space_pulse(
        pulse: &BoundaryPulse,
        emitted_tags: PolicyTag,
        age_epochs: u8,
    ) -> Self {
        let has_fault = pulse.is_fault();
        let is_observed = ((pulse.pulse_flags & PULSE_FLAG_OBSERVED) != 0) & !pulse.is_inert();

        let non_fault_lacuna =
            branchless_select_u8(is_observed, LACUNA_CODE_EXTERIOR, LACUNA_CODE_UNOBSERVED);
        let lacuna_code = branchless_select_u8(has_fault, LACUNA_CODE_UNDEFINED, non_fault_lacuna);

        let propagated_tags = emitted_tags.raw() & CROSS_SPACE_PROPAGATED_TAG_MASK;
        let local_taint = branchless_select_u8(
            (propagated_tags & POLICY_TAG_LOCAL_ONLY) != 0,
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            0,
        );
        let restrict_mask = (pulse.taint_restrict_mask | local_taint) & RESTRICT_UPWARD_TAINT_MASK;

        let active_conf = branchless_select_u8(is_observed, pulse.confidence_q7, 0);
        let confidence_q7 = branchless_select_u8(has_fault, 0, active_conf);

        let obs_flags = PORT_OBS_FLAG_CROSS_SPACE
            | branchless_select_u8(has_fault, PORT_OBS_FLAG_FAULT, 0)
            | branchless_select_u8(
                (pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0,
                PORT_OBS_FLAG_VETOED,
                0,
            )
            | branchless_select_u8(
                (pulse.pulse_flags & PULSE_FLAG_SEAM_ACTIVE) != 0,
                PORT_OBS_FLAG_RESOLVED,
                0,
            );

        Self {
            locality_sig: pulse.locality_sig,
            pressure_q15: pulse.pressure_q15,
            lacuna_code,
            policy_tag: propagated_tags,
            restrict_mask,
            conflict_q7: pulse.conflict_q7,
            deficit_q7: pulse.deficit_q7,
            confidence_q7,
            obs_flags,
            age_epochs,
            source_epoch_low16: (pulse.epoch_id & LOW16_MASK) as u16,
        }
    }
}

// ===================================================================
// 3. 4x4 Envelope-Axis to Workload-Class Projection (`WorkloadMatrix`, 2 B)
// ===================================================================

/// Compact 2-byte (`#[repr(transparent)]`) 4x4 bit matrix mapping 4 independent pressure axes
/// onto 4 port workload classes (`WORKLOAD_*`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorkloadMatrix(u16);

impl Default for WorkloadMatrix {
    #[inline(always)]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl WorkloadMatrix {
    /// Diagonal 1-to-1 identity coupling (`0x8421`).
    pub const IDENTITY: Self = Self::from_nibbles([
        WORKLOAD_COMPUTE_HEAVY,
        WORKLOAD_LATENCY_SENSITIVE,
        WORKLOAD_EXPLORATORY,
        WORKLOAD_EXTERNAL_IO,
    ]);

    /// Packs four 4-bit axis-to-workload masks into one 16-bit matrix.
    #[inline(always)]
    #[must_use]
    pub const fn from_nibbles(axis_masks: [u8; ENVELOPE_AXIS_COUNT]) -> Self {
        let mut packed = 0u16;
        let shifts = [0u32, NIBBLE_SHIFT_1, NIBBLE_SHIFT_2, NIBBLE_SHIFT_3];
        let mut i = 0usize;
        while i < ENVELOPE_AXIS_COUNT {
            packed |= ((axis_masks[i] & WORKLOAD_KNOWN_MASK) as u16) << shifts[i];
            i += 1;
        }
        Self(packed)
    }

    /// Wraps a raw 16-bit packed 4x4 matrix.
    #[inline(always)]
    #[must_use]
    pub const fn from_raw(raw: u16) -> Self {
        Self(raw)
    }

    /// Returns the raw packed 16-bit representation.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u16 {
        self.0
    }

    /// Returns the 4-bit `WORKLOAD_*` mask governed by `axis` (`0..4`; out-of-range returns `0`).
    #[inline(always)]
    #[must_use]
    pub const fn axis_mask(self, axis: usize) -> u8 {
        if axis < ENVELOPE_AXIS_COUNT {
            ((self.0 >> (axis * NIBBLE_BITS)) & NIBBLE_MASK) as u8
        } else {
            0
        }
    }

    /// Branchlessly computes the effective Q0.7 contraction (`0..=128`) for a port carrying
    /// `workload_bits` given 4 independent per-axis contraction scales.
    #[inline(always)]
    #[must_use]
    pub const fn effective_contraction_q7(
        self,
        workload_bits: u8,
        axis_contractions_q7: [u8; ENVELOPE_AXIS_COUNT],
    ) -> u8 {
        let masked_wl = workload_bits & WORKLOAD_KNOWN_MASK;
        let mut min_q7 = Q7_UNIT;
        let mut axis = 0usize;
        while axis < ENVELOPE_AXIS_COUNT {
            let governs = (self.axis_mask(axis) & masked_wl) != 0;
            let clamped = branchless_min_u8(axis_contractions_q7[axis], Q7_UNIT);
            let candidate = branchless_select_u8(governs, clamped, Q7_UNIT);
            min_q7 = branchless_min_u8(candidate, min_q7);
            axis += 1;
        }
        min_q7
    }
}

const _: () = {
    assert!(size_of::<ScopeFrame>() == POD_SIZE_SCOPE_FRAME);
    assert!(size_of::<PortObservation>() == POD_SIZE_PORT_OBSERVATION);
    assert!(align_of::<PortObservation>() == ENVELOPE_AXIS_COUNT);
    assert!(size_of::<WorkloadMatrix>() == POD_SIZE_WORKLOAD_MATRIX);
    assert!(WorkloadMatrix::IDENTITY.raw() == WORKLOAD_IDENTITY_RAW);
};

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;
    use crate::invariants::{
        POLICY_TAG_APPROVAL_GATE, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET,
        POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_FAULT, RESTRICT_PINNED,
    };

    #[test]
    fn scope_and_port_observation_layout_zero_padding() {
        assert_eq!(offset_of!(ScopeFrame, focal_mask), 0);
        assert_eq!(offset_of!(ScopeFrame, read_mask), 2);
        assert_eq!(offset_of!(ScopeFrame, write_mask), 4);
        assert_eq!(offset_of!(ScopeFrame, flags), 6);

        assert_eq!(offset_of!(PortObservation, locality_sig), 0);
        assert_eq!(offset_of!(PortObservation, pressure_q15), 4);
        assert_eq!(offset_of!(PortObservation, lacuna_code), 6);
        assert_eq!(offset_of!(PortObservation, policy_tag), 7);
        assert_eq!(offset_of!(PortObservation, restrict_mask), 8);
        assert_eq!(offset_of!(PortObservation, conflict_q7), 9);
        assert_eq!(offset_of!(PortObservation, deficit_q7), 10);
        assert_eq!(offset_of!(PortObservation, confidence_q7), 11);
        assert_eq!(offset_of!(PortObservation, obs_flags), 12);
        assert_eq!(offset_of!(PortObservation, age_epochs), 13);
        assert_eq!(offset_of!(PortObservation, source_epoch_low16), 14);
    }

    #[test]
    fn cross_space_folding_preserves_locality_sig_and_strips_privileges() {
        let mut pulse = BoundaryPulse::zeroed();
        pulse.epoch_id = 0x0001_002A;
        pulse.locality_sig = 0xA1B2_C3D4;
        pulse.pressure_q15 = 12_000;
        pulse.conflict_q7 = 30;
        pulse.deficit_q7 = 24;
        pulse.confidence_q7 = 112;
        pulse.taint_restrict_mask = RESTRICT_NO_EGRESS | RESTRICT_PINNED;
        pulse.pulse_flags = PULSE_FLAG_OBSERVED | PULSE_FLAG_SEAM_ACTIVE;

        let emitted = PolicyTag::new(
            POLICY_TAG_SECRET
                | POLICY_TAG_UNTRUSTED_IN
                | POLICY_TAG_LOCAL_ONLY
                | POLICY_TAG_APPROVAL_GATE
                | POLICY_TAG_PINNED_GUARD,
        );
        let obs = PortObservation::from_cross_space_pulse(&pulse, emitted, 2);
        assert_eq!(obs.lacuna(), Lacuna::Exterior);
        assert_eq!(obs.locality_sig, 0xA1B2_C3D4);
        assert_eq!(
            obs.policy_tag,
            POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_LOCAL_ONLY
        );
        assert_eq!(obs.restrict_mask, RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS);

        let mut faulty = pulse;
        faulty.pulse_flags |= PULSE_FLAG_FAULT;
        let obs_fault = PortObservation::from_cross_space_pulse(&faulty, emitted, 0);
        assert_eq!(obs_fault.lacuna(), Lacuna::Undefined);
        assert!(obs_fault.is_fault());
        assert_eq!(obs_fault.confidence_q7, 0);
    }

    #[test]
    fn workload_matrix_projects_independent_axes() {
        let mat = WorkloadMatrix::IDENTITY;
        let axes = [32u8, 128, 128, 128];
        assert_eq!(
            mat.effective_contraction_q7(WORKLOAD_COMPUTE_HEAVY, axes),
            32
        );
        assert_eq!(
            mat.effective_contraction_q7(WORKLOAD_EXPLORATORY, axes),
            128
        );
    }
}
