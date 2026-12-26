// name: substrate/abstraction/liminal/src/scope.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Level 0 common wire types: directed scope coordinate ([`ScopeFrame`], 8 B) and compact port
//! observation ([`PortObservation`], 16 B, `locality_sig` only, never an integrity digest).

use core::mem::{align_of, size_of};

use crate::axiom::Lacuna;
use crate::epoch::AgeEpochs;
use crate::invariants::{
    ATOMIC_OBSERVATION_BYTES, CROSS_SPACE_PROPAGATED_TAG_MASK, LACUNA_CODE_EXTERIOR,
    LACUNA_CODE_UNDEFINED, LACUNA_CODE_UNOBSERVED, MAX_PORTS, NESTING_FANOUT, POD_SIZE_SCOPE_FRAME,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_KNOWN_MASK, POLICY_TAG_LOCAL_ONLY,
    PORT_OBS_FLAG_CROSS_KIND_TENSION, PORT_OBS_FLAG_CROSS_SPACE, PORT_OBS_FLAG_FAULT,
    PORT_OBS_FLAG_RESOLVED, PORT_OBS_FLAG_TIMELESS_SOURCE, PORT_OBS_FLAG_VETOED,
    PORT_OBS_KNOWN_FLAGS, PULSE_FLAG_CROSS_KIND_TENSION, PULSE_FLAG_JUNCTION_ACTIVE,
    PULSE_FLAG_OBSERVED, PULSE_FLAG_POLICY_VETO, PULSE_FLAG_TIMELESS, Q7_FAULT_BIT, Q7_MAX,
    Q7_UNIT, Q15_UNIT, RESTRICT_KNOWN_MASK, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
};
use crate::policy::{PolicyTag, propagate_upward, restrict_blocks_egress};
use crate::pulse::BoundaryPulse;

/// Named directed port-mask descriptor preventing positional `(focal, read, write)` transposition
/// when constructing a [`ScopeFrame`] via [`ScopeFrame::from_masks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScopeMasks {
    /// Bitmask of focal (perspective-origin) port(s) for this step.
    pub focal: u16,
    /// Bitmask of ports read as inputs during this step (taint sources).
    pub read: u16,
    /// Bitmask of ports written as targets during this step (egress or mutation sinks).
    pub write: u16,
}

/// Portable 8-byte (`#[repr(C)]`, zero implicit padding) runtime scope coordinate specifying
/// focal port(s) and directed read/write masks across a 16-port space.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ScopeFrame {
    /// Bitmask of focal (perspective-origin) port(s) for this step.
    pub focal_mask: u16,
    /// Bitmask of ports read as inputs during this step (taint sources).
    pub read_mask: u16,
    /// Bitmask of ports written as targets during this step (egress or mutation sinks).
    pub write_mask: u16,
    /// Explicit zero-initialized reserved word (must be zero).
    pub reserved: u16,
}

impl ScopeFrame {
    /// Returns an empty inert [`ScopeFrame`].
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self::from_masks(ScopeMasks {
            focal: 0,
            read: 0,
            write: 0,
        })
    }

    /// Constructs a [`ScopeFrame`] from explicitly named [`ScopeMasks`], eliminating positional
    /// `(focal, read, write)` mask transposition at compile time while enforcing `reserved == 0`.
    #[inline(always)]
    #[must_use]
    pub const fn from_masks(masks: ScopeMasks) -> Self {
        Self {
            focal_mask: masks.focal,
            read_mask: masks.read,
            write_mask: masks.write,
            reserved: 0,
        }
    }

    /// Legacy positional constructor retained for compatibility; production workspace code must
    /// construct [`ScopeFrame`] via [`Self::from_masks`] with named [`ScopeMasks`].
    #[inline(always)]
    #[must_use]
    pub const fn new(focal_mask: u16, read_mask: u16, write_mask: u16) -> Self {
        Self::from_masks(ScopeMasks {
            focal: focal_mask,
            read: read_mask,
            write: write_mask,
        })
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

    /// Validates structural invariants against a populated `valid_port_mask` and zero `reserved`.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self, valid_port_mask: u16) -> bool {
        (self.reserved == 0) & ((self.active_mask() & !valid_port_mask) == 0)
    }

    /// Returns `true` when any read port carries `NO_EGRESS` or `LOCAL_ONLY` while the write set
    /// targets at least one port tagged [`POLICY_TAG_EGRESS_SINK`].
    #[inline(always)]
    #[must_use]
    pub const fn blocks_write_egress(
        self,
        port_restricts: &[u8; MAX_PORTS],
        port_tags: &[PolicyTag; MAX_PORTS],
    ) -> bool {
        let mut read_taint = 0u8;
        let mut write_tags = 0u8;
        let mut i = 0usize;
        while i < MAX_PORTS {
            if ((self.read_mask >> i) & 1) != 0 {
                read_taint = propagate_upward(read_taint, port_restricts[i]);
                if port_tags[i].has_any(POLICY_TAG_LOCAL_ONLY) {
                    read_taint |= RESTRICT_LOCAL_ONLY;
                }
            }
            if ((self.write_mask >> i) & 1) != 0 {
                write_tags |= port_tags[i].raw();
            }
            i += 1;
        }
        restrict_blocks_egress(read_taint) & ((write_tags & POLICY_TAG_EGRESS_SINK) != 0)
    }
}

/// Portable 16-byte (`#[repr(C, align(4))]`, zero implicit padding) single-step port observation.
///
/// Carries strictly a 4x8-bit neighborhood locality signature (`locality_sig`) for contact
/// channel projection; integrity digests belong exclusively to the storage layer and never share
/// this structure.
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PortObservation {
    /// 4x8-bit locality-preserving neighborhood signature for contact band matching (offset `0`).
    pub locality_sig: u32,
    /// Externally baseline-subtracted instantaneous pressure excess in Q0.15 (`0..=32768`, offset `4`).
    pub pressure_q15: u16,
    /// Explicit zero-initialized reserved word (must be zero, offset `6`).
    pub reserved: u16,
    /// Encoded [`Lacuna`] state (`0=Unobserved`, `1=Interior`, `2=Exterior`, `3=Undefined`, offset `8`).
    pub lacuna_code: u8,
    /// Effective 8-bit [`PolicyTag`] bitset (offset `9`).
    pub policy_tag: u8,
    /// Upward-taintable restriction bits (`RESTRICT_UPWARD_TAINT_MASK`, offset `10`).
    pub restrict_mask: u8,
    /// Externally baseline-subtracted conflict excess in Q0.7 (`0..=127`, offset `11`).
    pub conflict_q7: u8,
    /// Externally baseline-subtracted scarcity excess in Q0.7 (`0..=128`, offset `12`).
    pub deficit_q7: u8,
    /// Effective signal strength in Q0.7 (`0..=128`, offset `13`).
    pub confidence_q7: u8,
    /// Bitwise OR of `PORT_OBS_FLAG_*` provenance and fault indicators (offset `14`).
    pub obs_flags: u8,
    /// Saturating logical age in steps since emission (`0..=255`, offset `15`).
    pub age_epochs: AgeEpochs,
}

impl PortObservation {
    /// Returns an inert non-interfering [`Lacuna::Unobserved`] observation.
    #[inline(always)]
    #[must_use]
    pub const fn unobserved() -> Self {
        Self {
            locality_sig: 0,
            pressure_q15: 0,
            reserved: 0,
            lacuna_code: LACUNA_CODE_UNOBSERVED,
            policy_tag: 0,
            restrict_mask: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: 0,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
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

    /// Returns `true` iff every member satisfies its wire-encoding bounds and reserved-bit
    /// invariants without rejecting legitimate fault reports (`lacuna_code == 3 [Undefined]` or
    /// `PORT_OBS_FLAG_FAULT` remain wire-valid).
    #[inline(always)]
    #[must_use]
    pub const fn is_wire_valid(self) -> bool {
        (self.reserved == 0)
            & (self.lacuna_code <= LACUNA_CODE_UNDEFINED)
            & ((self.policy_tag & !POLICY_TAG_KNOWN_MASK) == 0)
            & ((self.restrict_mask & !RESTRICT_KNOWN_MASK) == 0)
            & ((self.obs_flags & !PORT_OBS_KNOWN_FLAGS) == 0)
            & (self.pressure_q15 <= Q15_UNIT)
            & (self.conflict_q7 <= Q7_MAX)
            & (self.deficit_q7 <= Q7_UNIT)
            & (self.confidence_q7 <= Q7_UNIT)
    }

    /// Returns `true` when this observation carries a terminal fault, `Lacuna::Undefined`,
    /// non-zero `reserved` bytes, out-of-range fixed-point values (`conflict_q7` fault bit /
    /// `> Q7_MAX`, `pressure_q15 > Q15_UNIT`, `deficit_q7 > Q7_UNIT`, `confidence_q7 > Q7_UNIT`),
    /// or unknown policy tag / restriction / reserved `obs_flags` bits.
    #[inline(always)]
    #[must_use]
    pub const fn is_fault(self) -> bool {
        (self.reserved != 0)
            | ((self.obs_flags & (PORT_OBS_FLAG_FAULT | !PORT_OBS_KNOWN_FLAGS)) != 0)
            | ((self.conflict_q7 & Q7_FAULT_BIT) != 0)
            | (self.pressure_q15 > Q15_UNIT)
            | (self.deficit_q7 > Q7_UNIT)
            | (self.confidence_q7 > Q7_UNIT)
            | ((self.policy_tag & !POLICY_TAG_KNOWN_MASK) != 0)
            | ((self.restrict_mask & !RESTRICT_KNOWN_MASK) != 0)
            | (self.lacuna_code >= LACUNA_CODE_UNDEFINED)
    }

    /// Returns `true` when this observation originated from a clockless `Timeless` domain.
    #[inline(always)]
    #[must_use]
    pub const fn is_timeless_source(self) -> bool {
        (self.obs_flags & PORT_OBS_FLAG_TIMELESS_SOURCE) != 0
    }

    /// Conservatively folds a 64-byte [`BoundaryPulse`] and its emitted [`PolicyTag`] from an
    /// external space into a 16-byte [`PortObservation`]:
    /// - Faults map irreversibly to `Lacuna::Undefined` with zero confidence.
    /// - Observed cross-space pulses demote to `Lacuna::Exterior`.
    /// - Hazard tags and `LOCAL_ONLY` propagate monotonically while privilege qualifiers are
    ///   stripped.
    #[inline(always)]
    #[must_use]
    pub const fn from_cross_space_pulse(
        pulse: &BoundaryPulse,
        emitted_tags: PolicyTag,
        age_epochs: AgeEpochs,
    ) -> Self {
        let has_fault = pulse.is_fault() || !pulse.validate_invariants();
        let is_observed =
            ((pulse.pulse_flags & PULSE_FLAG_OBSERVED) != 0) || pulse.lacuna().observed();
        let lacuna_code = if has_fault {
            LACUNA_CODE_UNDEFINED
        } else if is_observed {
            LACUNA_CODE_EXTERIOR
        } else {
            LACUNA_CODE_UNOBSERVED
        };
        let propagated_tags =
            (emitted_tags.raw() | pulse.active_tag_mask) & CROSS_SPACE_PROPAGATED_TAG_MASK;
        let local_taint = if (propagated_tags & POLICY_TAG_LOCAL_ONLY) != 0 {
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS
        } else {
            0
        };
        let mut obs_flags = PORT_OBS_FLAG_CROSS_SPACE;
        if has_fault {
            obs_flags |= PORT_OBS_FLAG_FAULT;
        }
        if (pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0 {
            obs_flags |= PORT_OBS_FLAG_VETOED;
        }
        if (pulse.pulse_flags & PULSE_FLAG_JUNCTION_ACTIVE) != 0 {
            obs_flags |= PORT_OBS_FLAG_RESOLVED;
        }
        if (pulse.pulse_flags & PULSE_FLAG_CROSS_KIND_TENSION) != 0 {
            obs_flags |= PORT_OBS_FLAG_CROSS_KIND_TENSION;
        }
        if (pulse.pulse_flags & PULSE_FLAG_TIMELESS) != 0 {
            obs_flags |= PORT_OBS_FLAG_TIMELESS_SOURCE;
        }
        let pressure_q15 = if pulse.pressure_q15 > Q15_UNIT {
            Q15_UNIT
        } else {
            pulse.pressure_q15
        };
        let conflict_q7 = if pulse.conflict_q7 > Q7_MAX {
            Q7_MAX
        } else {
            pulse.conflict_q7
        };
        let deficit_q7 = if pulse.deficit_q7 > Q7_UNIT {
            Q7_UNIT
        } else {
            pulse.deficit_q7
        };
        let confidence_q7 = if is_observed && !has_fault {
            if pulse.confidence_q7 > Q7_UNIT {
                Q7_UNIT
            } else {
                pulse.confidence_q7
            }
        } else {
            0
        };
        Self {
            locality_sig: pulse.locality_sig,
            pressure_q15,
            reserved: 0,
            lacuna_code,
            policy_tag: propagated_tags,
            restrict_mask: propagate_upward(pulse.taint_restrict_mask, local_taint),
            conflict_q7,
            deficit_q7,
            confidence_q7,
            obs_flags,
            age_epochs,
        }
    }
}

const _: () = {
    assert!(size_of::<ScopeFrame>() == POD_SIZE_SCOPE_FRAME);
    assert!(size_of::<PortObservation>() == ATOMIC_OBSERVATION_BYTES);
    assert!(align_of::<PortObservation>() == NESTING_FANOUT);
};

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;
    use crate::invariants::{
        POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_FAULT,
        RESTRICT_PINNED,
    };

    #[test]
    fn scope_and_port_observation_layout_zero_padding() {
        assert_eq!(offset_of!(ScopeFrame, write_mask), 4);
        assert_eq!(offset_of!(ScopeFrame, reserved), 6);
        assert_eq!(offset_of!(PortObservation, locality_sig), 0);
        assert_eq!(offset_of!(PortObservation, pressure_q15), 4);
        assert_eq!(offset_of!(PortObservation, reserved), 6);
        assert_eq!(offset_of!(PortObservation, lacuna_code), 8);
        assert_eq!(offset_of!(PortObservation, obs_flags), 14);
        assert_eq!(offset_of!(PortObservation, age_epochs), 15);
    }

    #[test]
    fn write_egress_requires_tainted_read_and_egress_target() {
        let mut restricts = [0u8; MAX_PORTS];
        let mut tags = [PolicyTag::NONE; MAX_PORTS];
        restricts[0] = RESTRICT_NO_EGRESS;
        tags[2] = PolicyTag::new(POLICY_TAG_EGRESS_SINK);
        let scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b1000,
            read: 0b0001,
            write: 0b0100,
        });
        assert_eq!(scope.focal_mask, 0b1000);
        assert_eq!(scope.read_mask, 0b0001);
        assert_eq!(scope.write_mask, 0b0100);
        assert_eq!(scope.reserved, 0);
        assert!(scope.blocks_write_egress(&restricts, &tags));
        assert!(
            !ScopeFrame::from_masks(ScopeMasks {
                focal: 0b1000,
                read: 0b0010,
                write: 0b0100,
            })
            .blocks_write_egress(&restricts, &tags)
        );
        assert!(
            !ScopeFrame::from_masks(ScopeMasks {
                focal: 0b1000,
                read: 0b0001,
                write: 0b0010,
            })
            .blocks_write_egress(&restricts, &tags)
        );
        assert!(scope.is_valid(0b1101));
        assert!(!scope.is_valid(0b0101));
        for bad_val in [0x0001u16, 0x0100u16, 0xFFFFu16] {
            let mut bad_scope = scope;
            bad_scope.reserved = bad_val;
            assert!(!bad_scope.is_valid(0b1101));
        }
    }

    #[test]
    fn cross_space_folding_preserves_locality_sig_and_strips_privileges() {
        let mut pulse = BoundaryPulse::zeroed();
        pulse.epoch_id = crate::epoch::LogicalEpoch::new(0x0001_002A);
        pulse.locality_sig = 0xA1B2_C3D4;
        pulse.confidence_q7 = 112;
        pulse.taint_restrict_mask = RESTRICT_NO_EGRESS;
        pulse.pulse_flags = PULSE_FLAG_OBSERVED
            | PULSE_FLAG_JUNCTION_ACTIVE
            | PULSE_FLAG_CROSS_KIND_TENSION
            | PULSE_FLAG_TIMELESS;
        let emitted = PolicyTag::new(
            POLICY_TAG_SECRET
                | POLICY_TAG_UNTRUSTED_IN
                | POLICY_TAG_LOCAL_ONLY
                | POLICY_TAG_PINNED_GUARD,
        );
        let obs = PortObservation::from_cross_space_pulse(&pulse, emitted, AgeEpochs::new(2));
        assert_eq!(obs.lacuna(), Lacuna::Exterior);
        assert_eq!(obs.locality_sig, 0xA1B2_C3D4);
        assert!(obs.is_timeless_source());
        assert_ne!(obs.obs_flags & PORT_OBS_FLAG_CROSS_KIND_TENSION, 0);
        assert_eq!(
            obs.policy_tag,
            POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_LOCAL_ONLY
        );
        assert_eq!(obs.restrict_mask, RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS);
        assert_eq!(obs.reserved, 0);

        // Out-of-range lacuna_code (>= 3), non-zero reserved, or reserved obs_flags triggers fault.
        let mut bad_lac = obs;
        bad_lac.lacuna_code = 4;
        assert_eq!(bad_lac.lacuna(), Lacuna::Undefined);
        assert!(bad_lac.is_fault());
        for bad_val in [0x0001u16, 0x0100u16, 0xFFFFu16] {
            let mut bad_res = obs;
            bad_res.reserved = bad_val;
            assert!(bad_res.is_fault());
        }
        let mut bad_flag = obs;
        bad_flag.obs_flags |= 0x80;
        assert!(bad_flag.is_fault());
        let mut bad_conflict = obs;
        bad_conflict.conflict_q7 = Q7_FAULT_BIT;
        assert!(bad_conflict.is_fault());
        let mut bad_pressure = obs;
        bad_pressure.pressure_q15 = Q15_UNIT + 1;
        assert!(bad_pressure.is_fault());
        let mut bad_deficit = obs;
        bad_deficit.deficit_q7 = Q7_UNIT + 1;
        assert!(bad_deficit.is_fault());
        let mut bad_conf = obs;
        bad_conf.confidence_q7 = Q7_UNIT + 1;
        assert!(bad_conf.is_fault());
        let mut bad_restrict = obs;
        bad_restrict.restrict_mask = 0x80;
        assert!(bad_restrict.is_fault());
        // Excised bit 3 (former immutable) and policy_tag bits 4..=5 fail closed.
        let mut bad_res_b3 = obs;
        bad_res_b3.restrict_mask = 1 << 3;
        assert!(bad_res_b3.is_fault());
        let mut bad_tag_b4 = obs;
        bad_tag_b4.policy_tag = 1 << 4;
        assert!(bad_tag_b4.is_fault());

        pulse.taint_restrict_mask |= RESTRICT_PINNED;
        pulse.pulse_flags |= PULSE_FLAG_FAULT;
        let fault = PortObservation::from_cross_space_pulse(&pulse, emitted, AgeEpochs::ZERO);
        assert_eq!(fault.lacuna(), Lacuna::Undefined);
        assert!(fault.is_fault());
        assert_eq!(fault.confidence_q7, 0);
        assert_eq!(fault.restrict_mask & RESTRICT_PINNED, 0);
    }

    #[test]
    fn cross_space_folding_propagates_pulse_active_tags_and_rejects_invalid_pulses() {
        // Hazard tags present on `pulse.active_tag_mask` must propagate even when `emitted_tags` is NONE.
        let mut pulse = BoundaryPulse::zeroed();
        pulse.pulse_flags = PULSE_FLAG_OBSERVED;
        pulse.active_tag_mask = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY | POLICY_TAG_PINNED_GUARD;
        pulse.confidence_q7 = 64;
        let obs =
            PortObservation::from_cross_space_pulse(&pulse, PolicyTag::NONE, AgeEpochs::new(1));
        assert_eq!(obs.lacuna(), Lacuna::Exterior);
        assert_eq!(obs.policy_tag, POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY);
        assert_eq!(obs.restrict_mask, RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS);

        // Corrupted pulse (invalid numeric bound or reserved flag) must fail closed as fault.
        let mut bad_pulse = BoundaryPulse::zeroed();
        bad_pulse.pulse_flags = PULSE_FLAG_OBSERVED | (1 << 12);
        bad_pulse.pressure_q15 = Q15_UNIT + 1;
        bad_pulse.confidence_q7 = 100;
        let fault =
            PortObservation::from_cross_space_pulse(&bad_pulse, PolicyTag::NONE, AgeEpochs::ZERO);
        assert!(fault.is_fault());
        assert_eq!(fault.lacuna(), Lacuna::Undefined);
        assert_eq!(fault.confidence_q7, 0);
        assert_eq!(fault.pressure_q15, Q15_UNIT);

        // Non-zero BoundaryPulse::reserved byte at first, middle, or tail position fails closed.
        for idx in [0usize, 7, 13] {
            let mut bad_res_pulse = BoundaryPulse::zeroed();
            bad_res_pulse.pulse_flags = PULSE_FLAG_OBSERVED;
            bad_res_pulse.confidence_q7 = 64;
            bad_res_pulse.reserved[idx] = 1;
            let res_fault = PortObservation::from_cross_space_pulse(
                &bad_res_pulse,
                PolicyTag::NONE,
                AgeEpochs::ZERO,
            );
            assert!(res_fault.is_fault());
            assert_eq!(res_fault.lacuna(), Lacuna::Undefined);
        }

        // `POLICY_TAG_LOCAL_ONLY` on a read port must block write egress even with `restrict_mask == 0`.
        let restricts = [0u8; MAX_PORTS];
        let mut tags = [PolicyTag::NONE; MAX_PORTS];
        tags[0] = PolicyTag::new(POLICY_TAG_LOCAL_ONLY);
        tags[2] = PolicyTag::new(POLICY_TAG_EGRESS_SINK);
        let scope = ScopeFrame::new(1, 0b01, 0b100);
        assert!(scope.blocks_write_egress(&restricts, &tags));
    }
}
