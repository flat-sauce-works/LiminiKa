// name: src/liminal/src/scope.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Level 0 dynamic scope coordinates ([`ScopeFrame`]), compact 16-byte port observations
//! ([`PortObservation`]), conservative cross-space pulse folding, and 4x4 workload-axis
//! projection ([`WorkloadMatrix`]).
//!
//! Strictly `#![no_std]` and `#![forbid(unsafe_code)]`, depending only on Rust `core` and Lv.0
//! `liminal` modules (`0 alloc`, `0` float arithmetic, constant-time bitwise evaluation).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::{align_of, offset_of, size_of};

use crate::axiom::lacuna::Lacuna;
use crate::composite::{
    MAX_COMPOSITE_SPACES, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_UPWARD_TAINT_MASK,
    TaintRestrict,
};
use crate::policy::{
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_HAZARD_MASK, POLICY_TAG_LOCAL_ONLY, PolicyTag,
};
use crate::pulse::{
    BoundaryPulse, CUT_PHASE_BOTTOM, PULSE_FLAG_EXCESS_VETO, PULSE_FLAG_FAULT,
    PULSE_FLAG_INTERVENED, PULSE_FLAG_OBSERVED, unpack_cut_phase,
};
use crate::select::branchless_select_u8;

// ===================================================================
// 1. Dynamic Directed Scope Coordinate (`ScopeFrame`, 8 B)
// ===================================================================

/// Scope flag bit `0`: permits runtime focal shift hints on the subsequent step (`0x0001`).
pub const SCOPE_FLAG_AUTOFOCUS_ALLOWED: u16 = 1 << 0;
/// Scope flag bit `1`: permits receiver-verified deterministic sub-space corroboration (`0x0002`).
pub const SCOPE_FLAG_TRUSTED_SUBSPACE_OK: u16 = 1 << 1;
/// Scope flag bit `2`: enforces non-empty `read_mask` and `write_mask` validation (`0x0004`).
pub const SCOPE_FLAG_STRICT_READ_WRITE: u16 = 1 << 2;
/// Bitmask of all defined `SCOPE_FLAG_*` bits (`0x0007`).
pub const SCOPE_KNOWN_FLAGS: u16 =
    SCOPE_FLAG_AUTOFOCUS_ALLOWED | SCOPE_FLAG_TRUSTED_SUBSPACE_OK | SCOPE_FLAG_STRICT_READ_WRITE;

/// Portable 8-byte (`#[repr(C)]`, zero implicit padding) runtime scope coordinate specifying
/// the active focal member(s) and directed read/write masks across a 16-port composite space.
///
/// Separating the directed per-step scope (`focal_mask`, `read_mask`, `write_mask`) from static
/// topology allows perspective shifts without mutating or re-stamping shared topology descriptors,
/// while bounding taint propagation strictly to `read_mask -> write_mask`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ScopeFrame {
    /// Bitmask of focal (perspective-origin) port(s) for this step (`offset 0..2`).
    pub focal_mask: u16,
    /// Bitmask of ports read as inputs during this step (taint sources, `offset 2..4`).
    pub read_mask: u16,
    /// Bitmask of ports written as targets during this step (egress/mutation sinks, `offset 4..6`).
    pub write_mask: u16,
    /// Bitwise OR of `SCOPE_FLAG_*` behavioral flags (`offset 6..8`).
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

    /// Validates structural invariants against a populated `valid_port_mask` (`0..16`).
    ///
    /// Rejects unknown flag bits, bits outside `valid_port_mask`, and (when
    /// [`SCOPE_FLAG_STRICT_READ_WRITE`] is set) empty read/write masks or focal bits outside
    /// `read_mask | write_mask`.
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
    /// in `self.read_mask` (avoiding over-tainting from unread ports in the same window).
    #[inline(always)]
    #[must_use]
    pub const fn propagated_read_taint(
        self,
        port_restricts: &[u8; MAX_COMPOSITE_SPACES],
    ) -> TaintRestrict {
        let mut taint = 0u8;
        let mut i = 0usize;
        while i < MAX_COMPOSITE_SPACES {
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
        port_restricts: &[u8; MAX_COMPOSITE_SPACES],
        port_tags: &[PolicyTag; MAX_COMPOSITE_SPACES],
    ) -> bool {
        let read_taint = self.propagated_read_taint(port_restricts);
        let no_egress =
            read_taint.blocks_external_egress() | read_taint.contains(RESTRICT_LOCAL_ONLY);
        let mut write_tags = 0u8;
        let mut i = 0usize;
        while i < MAX_COMPOSITE_SPACES {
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
// 2. Compact 16-Byte Port Observation & Cross-Space Folding
// ===================================================================

/// Observation flag bit `0`: signal originated from another space boundary (`0x01`).
pub const PORT_OBS_FLAG_CROSS_SPACE: u8 = 1 << 0;
/// Observation flag bit `1`: terminal fault / `Lacuna::Undefined` observed (`0x02`).
pub const PORT_OBS_FLAG_FAULT: u8 = 1 << 1;
/// Observation flag bit `2`: emitting boundary pulse carried an envelope excess veto (`0x04`).
pub const PORT_OBS_FLAG_VETOED: u8 = 1 << 2;
/// Observation flag bit `3`: emitting boundary pulse carried an active Ego intervention (`0x08`).
pub const PORT_OBS_FLAG_INTERVENED: u8 = 1 << 3;
/// Observation flag bit `4`: observation exceeded caller freshness horizon (`0x10`).
pub const PORT_OBS_FLAG_STALE: u8 = 1 << 4;
/// Bitmask of all defined `PORT_OBS_FLAG_*` bits (`0x1F`).
pub const PORT_OBS_KNOWN_FLAGS: u8 = PORT_OBS_FLAG_CROSS_SPACE
    | PORT_OBS_FLAG_FAULT
    | PORT_OBS_FLAG_VETOED
    | PORT_OBS_FLAG_INTERVENED
    | PORT_OBS_FLAG_STALE;

/// Hazard and confinement subset of [`PolicyTag`] that propagates monotonically across space
/// boundaries (`SECRET | UNTRUSTED_IN | EGRESS_SINK | DESTRUCTIVE | LOCAL_ONLY`).
///
/// Protective privilege qualifiers (`APPROVAL_GATE`, `SANDBOX_ISOLATED`, `PINNED_GUARD`) never
/// self-certify across space boundaries and are stripped during cross-space folding.
pub const CROSS_SPACE_PROPAGATED_TAG_MASK: u8 = POLICY_TAG_HAZARD_MASK | POLICY_TAG_LOCAL_ONLY;

/// Portable 16-byte (`#[repr(C, align(4))]`, zero implicit padding) single-step port observation
/// unifying direct local sensor inputs and folded cross-space [`BoundaryPulse`] packets.
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PortObservation {
    /// Content or delta CRC32 fingerprint for deterministic replay (`offset 0..4`).
    pub signal_crc32: u32,
    /// Instantaneous normalized pressure in Q0.15 (`0..=32768`, `offset 4..6`).
    pub pressure_q15: u16,
    /// Encoded [`Lacuna`] state (`0=Unobserved`, `1=SelfRef`, `2=Exterior`, `3=Undefined`, `offset 6`).
    pub lacuna_code: u8,
    /// Effective 8-bit [`PolicyTag`] bitset (`offset 7`).
    pub policy_tag: u8,
    /// Upward-taintable restriction bits (`RESTRICT_UPWARD_TAINT_MASK`, `offset 8`).
    pub restrict_mask: u8,
    /// Observed tension or conflict magnitude in Q0.7 (`0..=127`, `offset 9`).
    pub conflict_q7: u8,
    /// Observed epistemic deficit in Q0.7 (`0..=128`, `offset 10`).
    pub deficit_q7: u8,
    /// Effective signal strength / contraction in Q0.7 (`0..=128`, `offset 11`).
    pub confidence_q7: u8,
    /// Bitwise OR of `PORT_OBS_FLAG_*` provenance and fault indicators (`offset 12`).
    pub obs_flags: u8,
    /// Saturating logical age in steps since emission (`0..=255`, `offset 13`).
    pub age_epochs: u8,
    /// Low 16 bits of the emitting logical epoch identifier (`offset 14..16`).
    pub source_epoch_low16: u16,
}

impl PortObservation {
    /// Returns an inert zero-aperture [`Lacuna::Unobserved`] observation.
    #[inline(always)]
    #[must_use]
    pub const fn unobserved() -> Self {
        Self {
            signal_crc32: 0,
            pressure_q15: 0,
            lacuna_code: Lacuna::Unobserved as u8,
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
        ((self.obs_flags & PORT_OBS_FLAG_FAULT) != 0)
            | (self.lacuna_code == (Lacuna::Undefined as u8))
    }

    /// Conservatively folds a 64-byte [`BoundaryPulse`] and its aggregated [`PolicyTag`] from an
    /// external space into a 16-byte [`PortObservation`] (`0 alloc`, branchless):
    ///
    /// - **Irreversible fault propagation**: any fault flag, `CUT_PHASE_BOTTOM`, or non-zero
    ///   `partition.undefined_mask` maps strictly to [`Lacuna::Undefined`] with zero confidence.
    /// - **Zero-aperture preservation**: unobserved or inert pulses stay [`Lacuna::Unobserved`].
    /// - **Epistemic boundary demotion**: all other observed cross-space pulses are demoted to
    ///   [`Lacuna::Exterior`] regardless of the emitter's internal `SelfRef` or stationary status,
    ///   requiring receiver-side corroboration before elevation.
    /// - **Monotonic taint and non-escalating tags**: upward-taintable restrictions (`LOCAL_ONLY`,
    ///   `NO_EGRESS`, `EPHEMERAL`) and hazard tags propagate monotonically, while privilege guard
    ///   qualifiers (`APPROVAL_GATE`, `SANDBOX_ISOLATED`, `PINNED_GUARD`) are stripped.
    #[inline(always)]
    #[must_use]
    pub const fn from_cross_space_pulse(
        pulse: &BoundaryPulse,
        emitted_tags: PolicyTag,
        age_epochs: u8,
    ) -> Self {
        let has_fault = ((pulse.pulse_flags & PULSE_FLAG_FAULT) != 0)
            | (unpack_cut_phase(pulse.cut_state_code) == CUT_PHASE_BOTTOM)
            | (pulse.partition.undefined_mask != 0);
        let is_observed = ((pulse.pulse_flags & PULSE_FLAG_OBSERVED) != 0) & !pulse.is_inert();

        let non_fault_lacuna = branchless_select_u8(
            is_observed,
            Lacuna::Exterior as u8,
            Lacuna::Unobserved as u8,
        );
        let lacuna_code =
            branchless_select_u8(has_fault, Lacuna::Undefined as u8, non_fault_lacuna);

        let propagated_tags = emitted_tags.raw() & CROSS_SPACE_PROPAGATED_TAG_MASK;
        let local_taint = branchless_select_u8(
            (propagated_tags & POLICY_TAG_LOCAL_ONLY) != 0,
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            0,
        );
        let restrict_mask = (pulse.taint_restrict_mask | local_taint) & RESTRICT_UPWARD_TAINT_MASK;

        let conflict_q7 = branchless_select_u8(
            pulse.tension_after_q7 >= pulse.chatter_q7,
            pulse.tension_after_q7,
            pulse.chatter_q7,
        );
        let active_conf = branchless_select_u8(is_observed, pulse.contraction_q7, 0);
        let confidence_q7 = branchless_select_u8(has_fault, 0, active_conf);

        let obs_flags = PORT_OBS_FLAG_CROSS_SPACE
            | branchless_select_u8(has_fault, PORT_OBS_FLAG_FAULT, 0)
            | branchless_select_u8(
                (pulse.pulse_flags & PULSE_FLAG_EXCESS_VETO) != 0,
                PORT_OBS_FLAG_VETOED,
                0,
            )
            | branchless_select_u8(
                (pulse.pulse_flags & PULSE_FLAG_INTERVENED) != 0,
                PORT_OBS_FLAG_INTERVENED,
                0,
            );

        let signal_crc32 = if pulse.delta_digest_crc32 != 0 {
            pulse.delta_digest_crc32
        } else {
            pulse.spine_state_crc32
        };

        Self {
            signal_crc32,
            pressure_q15: pulse.pressure_q15,
            lacuna_code,
            policy_tag: propagated_tags,
            restrict_mask,
            conflict_q7,
            deficit_q7: pulse.epistemic_deficit_q7,
            confidence_q7,
            obs_flags,
            age_epochs,
            source_epoch_low16: (pulse.epoch_id & 0xFFFF) as u16,
        }
    }
}

// ===================================================================
// 3. 4x4 Envelope-Axis to Workload-Class Projection (`WorkloadMatrix`, 2 B)
// ===================================================================

/// Number of independent envelope pressure axes (`4`: resource, latency, entropy, depth).
pub const ENVELOPE_AXIS_COUNT: usize = 4;

/// Workload class bit `0`: compute- or memory-bandwidth-heavy port (`0x01`).
pub const WORKLOAD_COMPUTE_HEAVY: u8 = 1 << 0;
/// Workload class bit `1`: latency-sensitive interactive port (`0x02`).
pub const WORKLOAD_LATENCY_SENSITIVE: u8 = 1 << 1;
/// Workload class bit `2`: exploratory or speculative branch port (`0x04`).
pub const WORKLOAD_EXPLORATORY: u8 = 1 << 2;
/// Workload class bit `3`: external I/O or network-bound port (`0x08`).
pub const WORKLOAD_EXTERNAL_IO: u8 = 1 << 3;
/// Bitmask of all defined `WORKLOAD_*` classes (`0x0F`).
pub const WORKLOAD_KNOWN_MASK: u8 = WORKLOAD_COMPUTE_HEAVY
    | WORKLOAD_LATENCY_SENSITIVE
    | WORKLOAD_EXPLORATORY
    | WORKLOAD_EXTERNAL_IO;

/// Compact 2-byte (`#[repr(transparent)]`) 4x4 bit matrix mapping 4 independent envelope pressure
/// axes (`0..4`) onto 4 port workload classes (`WORKLOAD_*`).
///
/// Nibble `k` (`(raw >> (4 * k)) & 0x0F`) specifies the bitmask of workload classes governed by
/// envelope axis `k`. Evaluating a port's contraction takes the minimum Q0.7 scale across all
/// governing axes without collapsing unrelated axes into a single global scalar.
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
    /// Diagonal 1-to-1 identity coupling (`0x8421`):
    /// - Axis `0` (resource/VRAM) -> [`WORKLOAD_COMPUTE_HEAVY`]
    /// - Axis `1` (latency) -> [`WORKLOAD_LATENCY_SENSITIVE`]
    /// - Axis `2` (entropy) -> [`WORKLOAD_EXPLORATORY`]
    /// - Axis `3` (depth/expansion) -> [`WORKLOAD_EXTERNAL_IO`]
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
        let n0 = (axis_masks[0] & WORKLOAD_KNOWN_MASK) as u16;
        let n1 = ((axis_masks[1] & WORKLOAD_KNOWN_MASK) as u16) << 4;
        let n2 = ((axis_masks[2] & WORKLOAD_KNOWN_MASK) as u16) << 8;
        let n3 = ((axis_masks[3] & WORKLOAD_KNOWN_MASK) as u16) << 12;
        Self(n0 | n1 | n2 | n3)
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
            ((self.0 >> (axis * 4)) & 0x0F) as u8
        } else {
            0
        }
    }

    /// Branchlessly computes the effective Q0.7 contraction (`0..=128`) for a port carrying
    /// `workload_bits` (`WORKLOAD_*`) given 4 independent per-axis contraction scales.
    ///
    /// Axes whose nibble does not intersect `workload_bits` contribute unit scale (`128`), so an
    /// overload on an unrelated axis never contracts an unaffected workload class.
    #[inline(always)]
    #[must_use]
    pub const fn effective_contraction_q7(
        self,
        workload_bits: u8,
        axis_contractions_q7: [u8; ENVELOPE_AXIS_COUNT],
    ) -> u8 {
        let masked_wl = workload_bits & WORKLOAD_KNOWN_MASK;
        let mut min_q7 = 128u8;
        let mut axis = 0usize;
        while axis < ENVELOPE_AXIS_COUNT {
            let governs = (self.axis_mask(axis) & masked_wl) != 0;
            let clamped = branchless_select_u8(
                axis_contractions_q7[axis] <= 128,
                axis_contractions_q7[axis],
                128,
            );
            let candidate = branchless_select_u8(governs, clamped, 128);
            min_q7 = branchless_select_u8(candidate < min_q7, candidate, min_q7);
            axis += 1;
        }
        min_q7
    }
}

const _: () = {
    assert!(size_of::<ScopeFrame>() == 8);
    assert!(align_of::<ScopeFrame>() == 2);
    assert!(offset_of!(ScopeFrame, focal_mask) == 0);
    assert!(offset_of!(ScopeFrame, read_mask) == 2);
    assert!(offset_of!(ScopeFrame, write_mask) == 4);
    assert!(offset_of!(ScopeFrame, flags) == 6);

    assert!(size_of::<PortObservation>() == 16);
    assert!(align_of::<PortObservation>() == 4);
    assert!(offset_of!(PortObservation, signal_crc32) == 0);
    assert!(offset_of!(PortObservation, pressure_q15) == 4);
    assert!(offset_of!(PortObservation, lacuna_code) == 6);
    assert!(offset_of!(PortObservation, policy_tag) == 7);
    assert!(offset_of!(PortObservation, restrict_mask) == 8);
    assert!(offset_of!(PortObservation, conflict_q7) == 9);
    assert!(offset_of!(PortObservation, deficit_q7) == 10);
    assert!(offset_of!(PortObservation, confidence_q7) == 11);
    assert!(offset_of!(PortObservation, obs_flags) == 12);
    assert!(offset_of!(PortObservation, age_epochs) == 13);
    assert!(offset_of!(PortObservation, source_epoch_low16) == 14);

    assert!(size_of::<WorkloadMatrix>() == 2);
    assert!(align_of::<WorkloadMatrix>() == 2);
    assert!(WorkloadMatrix::IDENTITY.raw() == 0x8421);
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::composite::{RESTRICT_EPHEMERAL, RESTRICT_IMMUTABLE, RESTRICT_PINNED};
    use crate::policy::{
        POLICY_TAG_APPROVAL_GATE, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SANDBOX_ISOLATED,
        POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
    };
    use crate::pulse::{
        CUT_ORIGIN_FROM_BOUNDARY, CUT_PHASE_GROUNDED, CUT_REGION_SHARED,
        PULSE_FLAG_STATIONARY_READY, pack_cut_state_code,
    };

    #[test]
    fn test_scope_frame_validation_and_directed_taint_without_overtainting() {
        let mut restricts = [0u8; MAX_COMPOSITE_SPACES];
        restricts[0] = RESTRICT_IMMUTABLE;
        restricts[1] = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
        restricts[2] = RESTRICT_EPHEMERAL;

        let mut tags = [PolicyTag::NONE; MAX_COMPOSITE_SPACES];
        tags[3] = PolicyTag::new(POLICY_TAG_EGRESS_SINK);

        // Reading port 0 (public) and writing port 3 (egress sink) is NOT tainted by unread port 1.
        let safe_scope = ScopeFrame::new(1 << 0, 1 << 0, 1 << 3, SCOPE_FLAG_STRICT_READ_WRITE);
        assert!(safe_scope.is_valid(0x000F));
        assert!(!safe_scope.is_valid(0x0007)); // port 3 out of valid mask
        assert_eq!(safe_scope.propagated_read_taint(&restricts).raw(), 0);
        assert!(!safe_scope.blocks_write_egress(&restricts, &tags));

        // Reading port 1 (local_only | no_egress) and writing port 3 (egress) MUST block egress.
        let leaky_scope = ScopeFrame::new(
            1 << 0,
            (1 << 0) | (1 << 1),
            1 << 3,
            SCOPE_FLAG_STRICT_READ_WRITE,
        );
        assert!(leaky_scope.is_valid(0x000F));
        assert_eq!(
            leaky_scope.propagated_read_taint(&restricts).raw(),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS
        );
        assert!(leaky_scope.blocks_write_egress(&restricts, &tags));

        // Reading port 1 and writing port 2 (local non-egress target) is permitted (no egress sink).
        let local_scope = ScopeFrame::new(1 << 1, 1 << 1, 1 << 2, SCOPE_FLAG_STRICT_READ_WRITE);
        assert!(!local_scope.blocks_write_egress(&restricts, &tags));

        // Strict mode rejects unknown flags and focal outside read|write.
        let bad_flags = ScopeFrame::new(1 << 0, 1 << 0, 1 << 2, 0x8000);
        assert!(!bad_flags.is_valid(0x000F));
        let stray_focal = ScopeFrame::new(1 << 2, 1 << 0, 1 << 1, SCOPE_FLAG_STRICT_READ_WRITE);
        assert!(!stray_focal.is_valid(0x000F));
    }

    #[test]
    fn test_cross_space_pulse_demotes_to_exterior_strips_privileges_and_propagates_faults() {
        // 1. Observed, grounded, stationary emitter pulse with forged privilege tags.
        let mut pulse = BoundaryPulse::zeroed();
        pulse.epoch_id = 0x0001_002A;
        pulse.delta_digest_crc32 = 0xDEAD_BEEF;
        pulse.pressure_q15 = 12_000;
        pulse.contraction_q7 = 112;
        pulse.tension_after_q7 = 30;
        pulse.chatter_q7 = 12;
        pulse.epistemic_deficit_q7 = 24;
        pulse.taint_restrict_mask = RESTRICT_NO_EGRESS | RESTRICT_PINNED;
        pulse.cut_state_code = pack_cut_state_code(
            CUT_ORIGIN_FROM_BOUNDARY,
            CUT_REGION_SHARED,
            CUT_PHASE_GROUNDED,
        );
        pulse.pulse_flags =
            PULSE_FLAG_OBSERVED | PULSE_FLAG_STATIONARY_READY | PULSE_FLAG_INTERVENED;

        let emitted_tags = PolicyTag::new(
            POLICY_TAG_SECRET
                | POLICY_TAG_UNTRUSTED_IN
                | POLICY_TAG_LOCAL_ONLY
                | POLICY_TAG_APPROVAL_GATE
                | POLICY_TAG_SANDBOX_ISOLATED
                | POLICY_TAG_PINNED_GUARD,
        );

        let obs = PortObservation::from_cross_space_pulse(&pulse, emitted_tags, 2);
        // Must demote to Exterior (never trust emitter's internal SelfRef/Grounded status).
        assert_eq!(obs.lacuna(), Lacuna::Exterior);
        assert!(obs.is_cross_space());
        assert!(!obs.is_fault());
        assert_eq!(obs.signal_crc32, 0xDEAD_BEEF);
        assert_eq!(obs.pressure_q15, 12_000);
        assert_eq!(obs.conflict_q7, 30);
        assert_eq!(obs.deficit_q7, 24);
        assert_eq!(obs.confidence_q7, 112);
        assert_eq!(obs.age_epochs, 2);
        assert_eq!(obs.source_epoch_low16, 0x002A);
        assert_ne!(obs.obs_flags & PORT_OBS_FLAG_INTERVENED, 0);
        // Hazards + LOCAL_ONLY preserved; privilege qualifiers stripped!
        assert_eq!(
            obs.policy_tag,
            POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_LOCAL_ONLY
        );
        // Upward taint preserves NO_EGRESS and adds LOCAL_ONLY; strips non-taint PINNED.
        assert_eq!(obs.restrict_mask, RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS);

        // 2. Inert / unobserved pulse stays Unobserved with zero confidence.
        let inert = BoundaryPulse::zeroed();
        let obs_inert = PortObservation::from_cross_space_pulse(&inert, PolicyTag::NONE, 0);
        assert_eq!(obs_inert.lacuna(), Lacuna::Unobserved);
        assert_eq!(obs_inert.confidence_q7, 0);
        assert!(obs_inert.is_cross_space());
        assert!(!obs_inert.is_fault());

        // 3. Fault / Undefined propagates irreversibly with zero confidence.
        let mut faulty = pulse;
        faulty.pulse_flags |= PULSE_FLAG_FAULT | PULSE_FLAG_EXCESS_VETO;
        let obs_fault = PortObservation::from_cross_space_pulse(&faulty, emitted_tags, 0);
        assert_eq!(obs_fault.lacuna(), Lacuna::Undefined);
        assert!(obs_fault.is_fault());
        assert_eq!(obs_fault.confidence_q7, 0);
        assert_ne!(obs_fault.obs_flags & PORT_OBS_FLAG_VETOED, 0);
    }

    #[test]
    fn test_workload_matrix_independent_four_axis_projection() {
        let mat = WorkloadMatrix::IDENTITY;
        // Resource axis severely contracted (32/128), latency/entropy/depth healthy (128).
        let axes = [32u8, 128, 128, 128];
        assert_eq!(
            mat.effective_contraction_q7(WORKLOAD_COMPUTE_HEAVY, axes),
            32
        );
        // Unrelated exploratory and external-IO workloads stay at full 128!
        assert_eq!(
            mat.effective_contraction_q7(WORKLOAD_EXPLORATORY, axes),
            128
        );
        assert_eq!(
            mat.effective_contraction_q7(WORKLOAD_EXTERNAL_IO, axes),
            128
        );
        // Multi-class port takes the minimum across governing axes.
        let mixed_axes = [96u8, 120, 48, 128];
        assert_eq!(
            mat.effective_contraction_q7(WORKLOAD_COMPUTE_HEAVY | WORKLOAD_EXPLORATORY, mixed_axes),
            48
        );
        // Custom matrix coupling latency axis (axis 1) to both LATENCY_SENSITIVE and EXTERNAL_IO.
        let custom = WorkloadMatrix::from_nibbles([
            WORKLOAD_COMPUTE_HEAVY,
            WORKLOAD_LATENCY_SENSITIVE | WORKLOAD_EXTERNAL_IO,
            WORKLOAD_EXPLORATORY,
            WORKLOAD_EXTERNAL_IO,
        ]);
        assert_eq!(
            custom.effective_contraction_q7(WORKLOAD_EXTERNAL_IO, [128, 40, 128, 110]),
            40
        );
        assert_eq!(custom.effective_contraction_q7(0, [0, 0, 0, 0]), 128);
    }
}
