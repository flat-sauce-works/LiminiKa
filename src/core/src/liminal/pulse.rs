// name: src/core/src/liminal/pulse.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified 64-byte boundary, reaction, and Ego attribution pulse ([`BoundaryPulse`]) together with
//! pure Lv.0 information-flow taint propagation, external I/O aperture projection, and direct
//! `liminal::axiom` (`cut.rs` / `lacuna.rs`) typestate transitions.
//!
//! Strictly `#![forbid(unsafe_code)]`, depending only on Rust `core` and Lv.0 `liminal` modules.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::{align_of, offset_of, size_of};

use crate::liminal::axiom::{
    Active, FromBoundary, Indivisible, Scoped, ScopedCut, SpeculativeDiscovery,
};
use crate::liminal::boundary::{
    BOUNDARY_SIGNAL_FLAG_EXTERIOR_ALERT, BOUNDARY_SIGNAL_FLAG_FAULT, BOUNDARY_SIGNAL_FLAG_OBSERVED,
    BOUNDARY_SIGNAL_FLAG_STATIONARY_READY, BoundarySignal,
};
use crate::liminal::composite::{
    ActiveMapDigestDomain, DeltaDigestDomain, DomainDigest, EffectiveRestrict, LiminalSpaceMap,
    RESTRICT_NO_EGRESS, RESTRICT_UPWARD_TAINT_MASK, SpineStateDigestDomain, TaintRestrict,
};
use crate::liminal::constants::AttributionTag;
use crate::liminal::partition::LacunaPartition8;

// ===================================================================
// 1. Cut-State Encoding, Trigger Codes & Pulse Flags
// ===================================================================

/// Packed `cut.rs` origin code: unset / inert (`0`).
pub const CUT_ORIGIN_NONE: u8 = 0;
/// Packed `cut.rs` origin code: boundary-anchor origin (`FromBoundary`, `1`).
pub const CUT_ORIGIN_FROM_BOUNDARY: u8 = 1;
/// Packed `cut.rs` origin code: delta-observation origin (`FromDelta`, `2`).
pub const CUT_ORIGIN_FROM_DELTA: u8 = 2;

/// Packed `cut.rs` region code: zero-aperture unmarked space (`Unmarked`, `0`).
pub const CUT_REGION_UNMARKED: u8 = 0;
/// Packed `cut.rs` region code: self-exclusive interior (`Interior`, `1`).
pub const CUT_REGION_INTERIOR: u8 = 1;
/// Packed `cut.rs` region code: shared bridge (`Shared`, `2`).
pub const CUT_REGION_SHARED: u8 = 2;
/// Packed `cut.rs` region code: observed exterior (`Exterior`, `3`).
pub const CUT_REGION_EXTERIOR: u8 = 3;

/// Packed `cut.rs` phase code: still cuttable (`0`).
pub const CUT_PHASE_CUTTABLE: u8 = 0;
/// Packed `cut.rs` phase code: converged compute-only (`Active`, `1`).
pub const CUT_PHASE_ACTIVE: u8 = 1;
/// Packed `cut.rs` phase code: converged persistable (`Grounded`, `2`).
pub const CUT_PHASE_GROUNDED: u8 = 2;
/// Packed `cut.rs` phase code: terminal breakdown (`Bottom`, `3`).
pub const CUT_PHASE_BOTTOM: u8 = 3;

/// Packs `(origin, region, phase)` into a 6-bit [`BoundaryPulse::cut_state_code`].
#[inline(always)]
#[must_use]
pub const fn pack_cut_state_code(origin: u8, region: u8, phase: u8) -> u8 {
    (origin & 0x03) | ((region & 0x03) << 2) | ((phase & 0x03) << 4)
}

/// Extracts the 2-bit `CUT_ORIGIN_*` code from `cut_state_code`.
#[inline(always)]
#[must_use]
pub const fn unpack_cut_origin(code: u8) -> u8 {
    code & 0x03
}

/// Extracts the 2-bit `CUT_REGION_*` code from `cut_state_code`.
#[inline(always)]
#[must_use]
pub const fn unpack_cut_region(code: u8) -> u8 {
    (code >> 2) & 0x03
}

/// Extracts the 2-bit `CUT_PHASE_*` code from `cut_state_code`.
#[inline(always)]
#[must_use]
pub const fn unpack_cut_phase(code: u8) -> u8 {
    (code >> 4) & 0x03
}

/// Trigger code `0`: no intervention or special reaction fired.
pub const PULSE_TRIGGER_NONE: u8 = 0;
/// Trigger code `1`: Ego symmetry breaking on an unresolved symmetric conflict.
pub const PULSE_TRIGGER_SYMMETRY_BREAK: u8 = 1;
/// Trigger code `2`: Ego perturbation on passive stagnation.
pub const PULSE_TRIGGER_STAGNATION: u8 = 2;
/// Trigger code `3`: Deficit-driven bridge or external port probe.
pub const PULSE_TRIGGER_DEFICIT_BRIDGE: u8 = 3;
/// Trigger code `4`: Counter-basin resistance against attractor capture.
pub const PULSE_TRIGGER_COUNTER_BASIN: u8 = 4;
/// Trigger code `5`: Envelope anti-windup internal wall reflection.
pub const PULSE_TRIGGER_ANTI_WINDUP: u8 = 5;

/// Pulse flag bit `0`: observation channel produced a valid reading.
pub const PULSE_FLAG_OBSERVED: u16 = 1 << 0;
/// Pulse flag bit `1`: non-finite or terminal `Undefined` fault (`fail-closed`).
pub const PULSE_FLAG_FAULT: u16 = 1 << 1;
/// Pulse flag bit `2`: observed exterior excursion, conflict, or intentional rejection active.
pub const PULSE_FLAG_EXTERIOR_ALERT: u16 = 1 << 2;
/// Pulse flag bit `3`: stationary self-aligned state eligible for low-cost bypass.
pub const PULSE_FLAG_STATIONARY_READY: u16 = 1 << 3;
/// Pulse flag bit `4`: symmetric contradiction across immutable sources remains unresolved.
pub const PULSE_FLAG_CONFLICT_UNRESOLVED: u16 = 1 << 4;
/// Pulse flag bit `5`: Envelope reduced or vetoed the requested Ego intervention.
pub const PULSE_FLAG_ENVELOPE_CLIPPED: u16 = 1 << 5;
/// Pulse flag bit `6`: Excess safety dominance vetoed expansion or pinned-slot override.
pub const PULSE_FLAG_EXCESS_VETO: u16 = 1 << 6;
/// Pulse flag bit `7`: Ego actively intervened (`AttributionTag` carries `DriverKind::Ego`).
pub const PULSE_FLAG_INTERVENED: u16 = 1 << 7;
/// Bitmask of all defined `PULSE_FLAG_*` bits (`0x00FF`).
pub const PULSE_KNOWN_FLAGS: u16 = PULSE_FLAG_OBSERVED
    | PULSE_FLAG_FAULT
    | PULSE_FLAG_EXTERIOR_ALERT
    | PULSE_FLAG_STATIONARY_READY
    | PULSE_FLAG_CONFLICT_UNRESOLVED
    | PULSE_FLAG_ENVELOPE_CLIPPED
    | PULSE_FLAG_EXCESS_VETO
    | PULSE_FLAG_INTERVENED;

// ===================================================================
// 2. Unified 64-Byte BoundaryPulse POD (1 Cache Line, Zero Implicit Padding)
// ===================================================================

/// Unified 64-byte (`#[repr(C, align(64))]`, 1 cache line, zero implicit padding) stigmergic
/// boundary pulse carrying replay fingerprints, 16-slot pull/reject/veto masks, signed pressure
/// delta, 8-granule [`LacunaPartition8`], packed `cut.rs` state, runtime taint, and Ego/Envelope
/// attribution metrics.
///
/// All-zero memory represents an inert, unobserved (`Unmarked`), zero-force pulse.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryPulse {
    /// Monotonic logical step or turn generation (`offset 0..4`).
    pub epoch_id: u32,
    /// Bound `LiminalSpaceMap::active_map_crc32` (`offset 4..8`).
    pub active_map_crc32: u32,
    /// Pre-intervention Spine state digest for deterministic replay (`offset 8..12`).
    pub spine_state_crc32: u32,
    /// Applied delta vector digest for deterministic replay (`offset 12..16`).
    pub delta_digest_crc32: u32,
    /// Emitting space(s) or Spine scope mask across 16 composite slots (`offset 16..18`).
    pub source_space_mask: u16,
    /// Ego active pull target mask across 16 composite slots (`offset 18..20`).
    pub pull_space_mask: u16,
    /// Ego active reject / exterior isolation mask across 16 composite slots (`offset 20..22`).
    pub reject_space_mask: u16,
    /// Bits vetoed by `Envelope` or `RESTRICT_PINNED` floors (`offset 22..24`).
    pub envelope_vetoed_mask: u16,
    /// Normalized instantaneous pressure in Q0.15 (`0..=32768`, `offset 24..26`).
    pub pressure_q15: u16,
    /// Signed online pressure delta $\Delta r = r_{\mathrm{cur}} - r_{\mathrm{ema}}$ in Q0.15 (`offset 26..28`).
    pub pressure_delta_q15: i16,
    /// Deterministic Ego seed fingerprint (`offset 28..32`).
    pub ego_seed_hash: u32,
    /// 16-byte 8-granule 4-state `Lacuna` partition (`align(16)`, `offset 32..48`).
    pub partition: LacunaPartition8,
    /// Packed 6-bit `cut.rs` coordinate (`origin | region<<2 | phase<<4`, `offset 48`).
    pub cut_state_code: u8,
    /// 3-bit [`AttributionTag`] (`2 Primitives x 3 Drivers`, `offset 49`).
    pub attribution_tag: u8,
    /// Runtime propagated upward-taint bits (`LOCAL_ONLY | NO_EGRESS | EPHEMERAL`, `offset 50`).
    pub taint_restrict_mask: u8,
    /// Active `PULSE_TRIGGER_*` code (`offset 51`).
    pub trigger_code: u8,
    /// Envelope contraction scale in Q0.7 (`0..=128`; `0` = inert/full contraction, `offset 52`).
    pub contraction_q7: u8,
    /// Observed boundary chatter in Q0.7 (`0..=128`, `offset 53`).
    pub chatter_q7: u8,
    /// Epistemic deficit signal in Q0.7 (`0..=128`, `offset 54`).
    pub epistemic_deficit_q7: u8,
    /// Ego anti-mean center repulsion magnitude in Q0.7 (`0..=127`, `offset 55`).
    pub repulse_center_q7: u8,
    /// Ego requested intervention scale in Q0.7 (`0..=127`, `offset 56`).
    pub requested_scale_q7: u8,
    /// Effective intervention scale after Envelope clipping in Q0.7 (`0..=127`, `offset 57`).
    pub applied_scale_q7: u8,
    /// Pre-step `DistortionTension` magnitude in Q0.7 (`0..=127`, `offset 58`).
    pub tension_before_q7: u8,
    /// Post-step `DistortionTension` magnitude in Q0.7 (`0..=127`, `offset 59`).
    pub tension_after_q7: u8,
    /// Bitwise OR of `PULSE_FLAG_*` summary indicators (`offset 60..62`).
    pub pulse_flags: u16,
    /// Explicit zero-initialized extension bytes (`offset 62..64`).
    pub reserved: [u8; 2],
}

impl Default for BoundaryPulse {
    #[inline(always)]
    fn default() -> Self {
        Self::zeroed()
    }
}

impl BoundaryPulse {
    /// Returns an all-zero inert [`BoundaryPulse`] (`Unmarked`, unobserved, zero force).
    #[inline(always)]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            epoch_id: 0,
            active_map_crc32: 0,
            spine_state_crc32: 0,
            delta_digest_crc32: 0,
            source_space_mask: 0,
            pull_space_mask: 0,
            reject_space_mask: 0,
            envelope_vetoed_mask: 0,
            pressure_q15: 0,
            pressure_delta_q15: 0,
            ego_seed_hash: 0,
            partition: LacunaPartition8 {
                self_mask: 0,
                observed_mask: 0,
                self_ref_mask: 0,
                interior_mask: 0,
                exterior_mask: 0,
                unobserved_mask: 0,
                undefined_mask: 0,
                bridge_count: 0,
                boundary_sensitivity_q7: 0,
                exterior_concentration_q7: 0,
                exterior_density_q7: 0,
                partition_flags: 0,
                packed_lacuna_u16: 0,
                dominant_lacuna: 0,
                attribution_tag: 0,
            },
            cut_state_code: 0,
            attribution_tag: 0,
            taint_restrict_mask: 0,
            trigger_code: PULSE_TRIGGER_NONE,
            contraction_q7: 0,
            chatter_q7: 0,
            epistemic_deficit_q7: 0,
            repulse_center_q7: 0,
            requested_scale_q7: 0,
            applied_scale_q7: 0,
            tension_before_q7: 0,
            tension_after_q7: 0,
            pulse_flags: 0,
            reserved: [0; 2],
        }
    }

    /// Returns `true` when this pulse is inert (unobserved, unmarked, zero intervention force).
    #[inline(always)]
    #[must_use]
    pub const fn is_inert(&self) -> bool {
        (self.pulse_flags & (PULSE_FLAG_OBSERVED | PULSE_FLAG_INTERVENED | PULSE_FLAG_FAULT)) == 0
            && unpack_cut_region(self.cut_state_code) == CUT_REGION_UNMARKED
            && self.applied_scale_q7 == 0
            && self.contraction_q7 == 0
    }

    /// Returns the runtime upward-taint restriction wrapper for this pulse.
    #[inline(always)]
    #[must_use]
    pub const fn taint_restrict(&self) -> TaintRestrict {
        TaintRestrict::from_raw_masked(self.taint_restrict_mask)
    }

    /// Returns the domain-typed active-map digest if stamped (`!= 0`).
    #[inline(always)]
    #[must_use]
    pub const fn active_map_digest(&self) -> Option<DomainDigest<ActiveMapDigestDomain>> {
        DomainDigest::new(self.active_map_crc32)
    }

    /// Returns the domain-typed Spine-state digest if stamped (`!= 0`).
    #[inline(always)]
    #[must_use]
    pub const fn spine_state_digest(&self) -> Option<DomainDigest<SpineStateDigestDomain>> {
        DomainDigest::new(self.spine_state_crc32)
    }

    /// Returns the domain-typed delta digest if stamped (`!= 0`).
    #[inline(always)]
    #[must_use]
    pub const fn delta_digest(&self) -> Option<DomainDigest<DeltaDigestDomain>> {
        DomainDigest::new(self.delta_digest_crc32)
    }

    /// Propagates upward-taintable restrictions (`LOCAL_ONLY | NO_EGRESS | EPHEMERAL` only) from a
    /// child slot's static effective mask and child pulse taint into `self.taint_restrict_mask`.
    ///
    /// Never mutates static map structures and never propagates `IMMUTABLE` or `PINNED`.
    #[inline(always)]
    pub const fn propagate_child_taint(
        &mut self,
        child_effective: EffectiveRestrict,
        child_pulse_taint: TaintRestrict,
    ) {
        let combined = TaintRestrict::from_effective(child_effective)
            .propagate_upward(child_pulse_taint)
            .propagate_upward(self.taint_restrict());
        self.taint_restrict_mask = combined.raw() & RESTRICT_UPWARD_TAINT_MASK;
    }

    /// Validates numeric ranges, known flag masks, and zeroed reserved bytes on [`BoundaryPulse`]
    /// strictly branchlessly.
    #[inline(always)]
    #[must_use]
    pub const fn validate_invariants(&self) -> bool {
        let flags_ok = (self.pulse_flags & !PULSE_KNOWN_FLAGS) == 0;
        let reserved_ok = (self.reserved[0] == 0) & (self.reserved[1] == 0);
        let pressure_ok = self.pressure_q15 <= 32_768;
        let q7_128_ok = (self.contraction_q7 <= 128)
            & (self.chatter_q7 <= 128)
            & (self.epistemic_deficit_q7 <= 128);
        let q7_127_ok = (self.repulse_center_q7 <= 127)
            & (self.requested_scale_q7 <= 127)
            & (self.applied_scale_q7 <= 127)
            & (self.tension_before_q7 <= 127)
            & (self.tension_after_q7 <= 127);
        let taint_ok = (self.taint_restrict_mask & !RESTRICT_UPWARD_TAINT_MASK) == 0;
        let cut_ok = (self.cut_state_code & !0x3F) == 0;
        let trig_ok = self.trigger_code <= PULSE_TRIGGER_ANTI_WINDUP;
        let attr_ok = (self.attribution_tag & !0x07) == 0;
        flags_ok
            & reserved_ok
            & pressure_ok
            & q7_128_ok
            & q7_127_ok
            & taint_ok
            & cut_ok
            & trig_ok
            & attr_ok
    }

    /// Projects this 64-byte [`BoundaryPulse`] into an internal 32-byte [`BoundarySignal`]
    /// for Lv.3 `EnvelopeState::step` evaluation (`0 alloc`, `0 fdiv`).
    #[inline(always)]
    #[must_use]
    pub const fn to_boundary_signal(&self) -> BoundarySignal {
        let raw_delta = self.pressure_delta_q15.unsigned_abs();
        let delta_q15 = if raw_delta > 32_768 {
            32_768
        } else {
            raw_delta
        };
        let mut signal_flags = 0u8;
        if (self.pulse_flags & PULSE_FLAG_OBSERVED) != 0 {
            signal_flags |= BOUNDARY_SIGNAL_FLAG_OBSERVED;
        }
        if (self.pulse_flags & PULSE_FLAG_FAULT) != 0
            || unpack_cut_phase(self.cut_state_code) == CUT_PHASE_BOTTOM
        {
            signal_flags |= BOUNDARY_SIGNAL_FLAG_FAULT;
        }
        if (self.pulse_flags & PULSE_FLAG_EXTERIOR_ALERT) != 0 {
            signal_flags |= BOUNDARY_SIGNAL_FLAG_EXTERIOR_ALERT;
        }
        if (self.pulse_flags & PULSE_FLAG_STATIONARY_READY) != 0 {
            signal_flags |= BOUNDARY_SIGNAL_FLAG_STATIONARY_READY;
        }
        BoundarySignal {
            partition: self.partition,
            pressure_q15: if self.pressure_q15 > 32_768 {
                32_768
            } else {
                self.pressure_q15
            },
            delta_q15,
            attribution_tag: self.attribution_tag & 0x07,
            contraction_q7: if self.contraction_q7 > 128 {
                128
            } else {
                self.contraction_q7
            },
            chatter_q7: if self.chatter_q7 > 128 {
                128
            } else {
                self.chatter_q7
            },
            signal_flags,
            dominant_lane: 0,
            root_cause_code: 0,
            reserved: [0; 2],
            epoch_id: self.epoch_id,
        }
    }

    /// Summarizes an internal [`BoundarySignal`] and post-step contraction/tension metrics into a
    /// canonical 64-byte [`BoundaryPulse`] (`0 alloc`, `0 fdiv`).
    #[inline(always)]
    #[must_use]
    pub const fn from_boundary_signal(
        signal: &BoundarySignal,
        contraction_q7: u8,
        tension_after_q7: u8,
        trigger_code: u8,
    ) -> Self {
        let mut pulse = Self::zeroed();
        let pressure = if signal.pressure_q15 > 32_768 {
            32_768
        } else {
            signal.pressure_q15
        };
        let delta_i16 = if signal.delta_q15 > i16::MAX as u16 {
            i16::MAX
        } else {
            signal.delta_q15 as i16
        };
        let is_fault = signal.is_fault();
        let is_obs = (!is_fault) & signal.is_observed();
        let is_ext = (!is_fault) & signal.has_exterior_alert();
        let is_stat = (!is_fault) & signal.is_stationary_ready();

        let mut pulse_flags = 0u16;
        if is_obs {
            pulse_flags |= PULSE_FLAG_OBSERVED;
        }
        if is_fault {
            pulse_flags |= PULSE_FLAG_FAULT;
        }
        if is_ext {
            pulse_flags |= PULSE_FLAG_EXTERIOR_ALERT;
        }
        if is_stat {
            pulse_flags |= PULSE_FLAG_STATIONARY_READY;
        }
        let cut_state_code = if is_fault {
            pack_cut_state_code(
                CUT_ORIGIN_FROM_BOUNDARY,
                CUT_REGION_UNMARKED,
                CUT_PHASE_BOTTOM,
            )
        } else if is_ext {
            pack_cut_state_code(
                CUT_ORIGIN_FROM_BOUNDARY,
                CUT_REGION_EXTERIOR,
                CUT_PHASE_ACTIVE,
            )
        } else if is_stat {
            pack_cut_state_code(
                CUT_ORIGIN_FROM_BOUNDARY,
                CUT_REGION_SHARED,
                CUT_PHASE_GROUNDED,
            )
        } else if is_obs {
            pack_cut_state_code(
                CUT_ORIGIN_FROM_BOUNDARY,
                CUT_REGION_INTERIOR,
                CUT_PHASE_ACTIVE,
            )
        } else {
            pack_cut_state_code(
                CUT_ORIGIN_FROM_BOUNDARY,
                CUT_REGION_UNMARKED,
                CUT_PHASE_CUTTABLE,
            )
        };

        pulse.epoch_id = signal.epoch_id;
        pulse.pressure_q15 = pressure;
        pulse.pressure_delta_q15 = delta_i16;
        pulse.partition = signal.partition;
        pulse.cut_state_code = cut_state_code;
        pulse.attribution_tag = signal.attribution_tag & 0x07;
        pulse.trigger_code = if trigger_code > PULSE_TRIGGER_ANTI_WINDUP {
            PULSE_TRIGGER_NONE
        } else {
            trigger_code
        };
        pulse.contraction_q7 = if contraction_q7 > 128 {
            128
        } else {
            contraction_q7
        };
        pulse.chatter_q7 = if signal.chatter_q7 > 128 {
            128
        } else {
            signal.chatter_q7
        };
        pulse.tension_after_q7 = if tension_after_q7 > 127 {
            127
        } else {
            tension_after_q7
        };
        pulse.pulse_flags = pulse_flags;
        pulse
    }
}

// ===================================================================
// 3. Pure Lv.0 External Aperture Projection & `cut.rs` Bridge Transitions
// ===================================================================

/// Projects a slot's [`BoundaryPulse`] through an external I/O aperture.
///
/// Drops to `None` (`Unmarked`) whenever:
/// 1. `slot_idx` lies outside `0..map.public_count` (local suffix is invisible), or
/// 2. the slot's static effective mask carries `RESTRICT_NO_EGRESS`, or
/// 3. the pulse's runtime `taint_restrict_mask` carries `RESTRICT_NO_EGRESS` (closing indirect
///    side-channel leaks through public parent slots such as `answer`).
#[inline(always)]
#[must_use]
pub const fn project_pulse_for_external_io(
    map: &LiminalSpaceMap,
    slot_idx: usize,
    pulse: BoundaryPulse,
) -> Option<BoundaryPulse> {
    if !map.is_slot_public(slot_idx) {
        return None;
    }
    let Some(eff) = map.effective_restrict_at(slot_idx) else {
        return None;
    };
    if eff.contains(RESTRICT_NO_EGRESS) || pulse.taint_restrict().blocks_external_egress() {
        return None;
    }
    Some(pulse)
}

/// Evaluates a pure `Spine` (`FromBoundary`) boundary cut over `pulse` using `liminal::axiom::cut`.
///
/// - `observed == false`: returns [`ScopedCut::Unmarked`] (zero-aperture OOD non-observation).
/// - `conflict_delta_q7 <= eps_self_q7`: returns [`ScopedCut::SelfRef`] (`VerifiedAligned`, `Groundable`).
/// - `conflict_delta_q7 > eps_self_q7`: marks `PULSE_FLAG_CONFLICT_UNRESOLVED` and returns
///   [`ScopedCut::Exterior`] (`BoundaryViolation`, `!Groundable`).
#[inline]
#[must_use]
pub fn evaluate_spine_boundary(
    mut pulse: BoundaryPulse,
    observed: bool,
    conflict_delta_q7: u8,
    eps_self_q7: u8,
) -> ScopedCut<FromBoundary, BoundaryPulse> {
    pulse.attribution_tag = AttributionTag::LIMINAL_SYSTEM.raw();
    if !observed {
        pulse.cut_state_code = pack_cut_state_code(
            CUT_ORIGIN_FROM_BOUNDARY,
            CUT_REGION_UNMARKED,
            CUT_PHASE_CUTTABLE,
        );
        pulse.pulse_flags &= !(PULSE_FLAG_OBSERVED | PULSE_FLAG_CONFLICT_UNRESOLVED);
        return Scoped::from_boundary(pulse).cut_by_lacuna_q7(false, 0, eps_self_q7);
    }

    pulse.pulse_flags |= PULSE_FLAG_OBSERVED;
    if conflict_delta_q7 > eps_self_q7 {
        pulse.cut_state_code = pack_cut_state_code(
            CUT_ORIGIN_FROM_BOUNDARY,
            CUT_REGION_EXTERIOR,
            CUT_PHASE_CUTTABLE,
        );
        pulse.pulse_flags |= PULSE_FLAG_CONFLICT_UNRESOLVED | PULSE_FLAG_EXTERIOR_ALERT;
    } else {
        pulse.cut_state_code = pack_cut_state_code(
            CUT_ORIGIN_FROM_BOUNDARY,
            CUT_REGION_SHARED,
            CUT_PHASE_GROUNDED,
        );
        pulse.pulse_flags |= PULSE_FLAG_STATIONARY_READY;
    }
    Scoped::from_boundary(pulse).cut_by_lacuna_q7(true, conflict_delta_q7, eps_self_q7)
}

/// Parameters describing an outer Ego `rescope_from_delta()` intervention request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EgoRescopeRequest {
    /// Target spaces actively pulled by Ego (`16`-slot bitmask).
    pub pull_space_mask: u16,
    /// Target spaces intentionally rejected/isolated by Ego (`16`-slot bitmask).
    pub reject_space_mask: u16,
    /// Anti-mean center repulsion magnitude in Q0.7 (`0..=127`).
    pub repulse_center_q7: u8,
    /// Requested intervention amplitude in Q0.7 (`0..=127`).
    pub requested_scale_q7: u8,
    /// Active `PULSE_TRIGGER_*` reason code.
    pub trigger_code: u8,
    /// Deterministic Ego seed fingerprint.
    pub ego_seed_hash: u32,
    /// Domain-typed digest of the applied phase/weight delta vector.
    pub delta_digest: DomainDigest<DeltaDigestDomain>,
}

/// Re-observes a converged `Spine` [`Indivisible<Active, BoundaryPulse>`] from outside via
/// [`Indivisible::rescope_from_delta`] and emits a [`SpeculativeDiscovery<BoundaryPulse>`]
/// (`Activatable` and strictly `!Groundable`).
///
/// Rejected spaces remain explicitly marked `Exterior` (`PULSE_FLAG_EXTERIOR_ALERT`), never
/// spoofed as `Unmarked`.
///
/// ```compile_fail,E0277
/// use liminika_core::liminal::{
///     BoundaryPulse, Groundable, Grounded, Indivisible, Scoped, SpeculativeDiscovery,
/// };
///
/// fn promote_to_immutable<O: Groundable>(
///     p: Scoped<O, BoundaryPulse>,
/// ) -> Indivisible<Grounded, BoundaryPulse> {
///     p.into_grounded()
/// }
///
/// fn deny_speculative_laundering(spec: SpeculativeDiscovery<BoundaryPulse>) {
///     let _grounded = promote_to_immutable(spec);
/// }
/// ```
#[inline]
#[must_use]
pub fn propose_ego_rescope(
    spine_converged: Indivisible<Active, BoundaryPulse>,
    request: EgoRescopeRequest,
) -> SpeculativeDiscovery<BoundaryPulse> {
    let mut pulse = spine_converged.rescope_from_delta().into_inner();
    let req = request.requested_scale_q7.min(127);
    pulse.pull_space_mask = request.pull_space_mask;
    pulse.reject_space_mask = request.reject_space_mask;
    pulse.repulse_center_q7 = request.repulse_center_q7.min(127);
    pulse.requested_scale_q7 = req;
    pulse.applied_scale_q7 = req;
    pulse.trigger_code = request.trigger_code;
    pulse.ego_seed_hash = request.ego_seed_hash;
    pulse.delta_digest_crc32 = request.delta_digest.raw();
    pulse.attribution_tag = AttributionTag::LIMINAL_EGO.raw();
    pulse.cut_state_code =
        pack_cut_state_code(CUT_ORIGIN_FROM_DELTA, CUT_REGION_EXTERIOR, CUT_PHASE_ACTIVE);
    pulse.pulse_flags |= PULSE_FLAG_OBSERVED | PULSE_FLAG_INTERVENED | PULSE_FLAG_EXTERIOR_ALERT;

    match Scoped::from_delta(pulse).cut_by_lacuna_q7(true, 1, 0) {
        ScopedCut::Exterior(spec) => spec,
        _ => unreachable!("observed delta=1 with eps=0 always classifies as Exterior"),
    }
}

/// Applies `Envelope` physical safety clipping and `RESTRICT_PINNED` veto enforcement to an Ego
/// [`SpeculativeDiscovery<BoundaryPulse>`], converging strictly to [`Indivisible<Active, BoundaryPulse>`]
/// (never [`crate::liminal::Grounded`]).
#[inline]
#[must_use]
pub fn apply_envelope_clip(
    map: &LiminalSpaceMap,
    proposal: SpeculativeDiscovery<BoundaryPulse>,
    max_allowed_scale_q7: u8,
) -> Indivisible<Active, BoundaryPulse> {
    let mut pulse = proposal.into_inner();
    let pinned_mask = map.effective_pinned_mask();
    let vetoed = (pulse.pull_space_mask | pulse.reject_space_mask) & pinned_mask;
    pulse.pull_space_mask &= !vetoed;
    pulse.reject_space_mask &= !vetoed;
    pulse.envelope_vetoed_mask |= vetoed;

    let cap = max_allowed_scale_q7.min(127);
    let applied = if pulse.requested_scale_q7 > cap {
        cap
    } else {
        pulse.requested_scale_q7
    };
    let clipped = applied < pulse.requested_scale_q7;
    pulse.applied_scale_q7 = applied;
    if clipped || vetoed != 0 {
        pulse.pulse_flags |= PULSE_FLAG_ENVELOPE_CLIPPED;
    }
    if vetoed != 0 || (clipped && applied == 0) {
        pulse.pulse_flags |= PULSE_FLAG_EXCESS_VETO;
    }

    match Scoped::from_delta(pulse).cut_by_lacuna_q7(true, 1, 0) {
        ScopedCut::Exterior(spec) => spec.into_active(),
        _ => unreachable!("observed delta=1 with eps=0 always classifies as Exterior"),
    }
}

const _: () = {
    assert!(size_of::<BoundaryPulse>() == 64);
    assert!(align_of::<BoundaryPulse>() == 64);
    assert!(offset_of!(BoundaryPulse, epoch_id) == 0);
    assert!(offset_of!(BoundaryPulse, active_map_crc32) == 4);
    assert!(offset_of!(BoundaryPulse, spine_state_crc32) == 8);
    assert!(offset_of!(BoundaryPulse, delta_digest_crc32) == 12);
    assert!(offset_of!(BoundaryPulse, source_space_mask) == 16);
    assert!(offset_of!(BoundaryPulse, pull_space_mask) == 18);
    assert!(offset_of!(BoundaryPulse, reject_space_mask) == 20);
    assert!(offset_of!(BoundaryPulse, envelope_vetoed_mask) == 22);
    assert!(offset_of!(BoundaryPulse, pressure_q15) == 24);
    assert!(offset_of!(BoundaryPulse, pressure_delta_q15) == 26);
    assert!(offset_of!(BoundaryPulse, ego_seed_hash) == 28);
    assert!(offset_of!(BoundaryPulse, partition) == 32);
    assert!(offset_of!(BoundaryPulse, cut_state_code) == 48);
    assert!(offset_of!(BoundaryPulse, attribution_tag) == 49);
    assert!(offset_of!(BoundaryPulse, taint_restrict_mask) == 50);
    assert!(offset_of!(BoundaryPulse, trigger_code) == 51);
    assert!(offset_of!(BoundaryPulse, contraction_q7) == 52);
    assert!(offset_of!(BoundaryPulse, chatter_q7) == 53);
    assert!(offset_of!(BoundaryPulse, epistemic_deficit_q7) == 54);
    assert!(offset_of!(BoundaryPulse, repulse_center_q7) == 55);
    assert!(offset_of!(BoundaryPulse, requested_scale_q7) == 56);
    assert!(offset_of!(BoundaryPulse, applied_scale_q7) == 57);
    assert!(offset_of!(BoundaryPulse, tension_before_q7) == 58);
    assert!(offset_of!(BoundaryPulse, tension_after_q7) == 59);
    assert!(offset_of!(BoundaryPulse, pulse_flags) == 60);
    assert!(offset_of!(BoundaryPulse, reserved) == 62);
};
