// name: crates/kernel/src/imprint.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Ephemeral boundary channel projection ([`ContactLens`], [`UnmarkedResident`],
//! [`imprint_resident`], [`imprint_contacts`]) with zero global semantic dictionaries and no
//! empirical cutoff thresholds.
//!
//! Dormant residents remain wrapped in [`liminika_liminal::Indivisible`], carrying only their
//! static [`PortSpec`] and latest [`liminika_liminal::PortObservation`]. During evaluation,
//! [`ContactLens`] stamps local channel bits using a single `> 0` baseline-subtracted excess
//! criterion and 4x8-bit `locality_sig` band matching into a stack [`CutPool`].
//!
//! # Compile-Time Unmarked Isolation
//!
//! An [`UnmarkedResident`] cannot bypass contact imprinting into [`crate::seam::match_verified`]
//! (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_kernel::imprint::UnmarkedResident;
//! use liminika_kernel::seam::{SeamPolicy, match_verified};
//!
//! fn deny_unimprinted(a: &UnmarkedResident, b: &UnmarkedResident) {
//!     let _ = match_verified(a, b, &SeamPolicy::with_egress_triad());
//! }
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::{align_of, size_of};

use liminika_liminal::{
    Actual, Indivisible, Lacuna, MAX_PORTS, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY,
    POLICY_TAG_UNTRUSTED_IN, PolicyTag, PortObservation, Predicted, RESTRICT_EPHEMERAL,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_UPWARD_TAINT_MASK, TemporalKind,
};

use crate::bound::StepBudget;
use crate::invariants::{
    FULL_CHANNEL_MASK, FULL_SIG_MASK, IMPRINT_BAND_BASE_SHIFT, IMPRINT_CONFIDENT, IMPRINT_CONFLICT,
    IMPRINT_DEFICIT, IMPRINT_EXTERIOR, IMPRINT_FRESH, IMPRINT_INTERIOR, IMPRINT_OBSERVED,
    IMPRINT_PRESSURE, IMPRINT_ROLE_ANCHOR, IMPRINT_ROLE_RESIDUAL, IMPRINT_ROLE_TEMPORAL,
    IMPRINT_TAG_MATCH, LENS_FLAG_EXTERIOR_AS_PREDICTED, LENS_FLAG_STAMP_RESIDUAL, LENS_KNOWN_FLAGS,
    MIN_OVERLAP_BITS, POD_SIZE_CONTACT_LENS, POD_SIZE_RESIDENT_WINDOW, PORT_ROLE_RESIDUAL,
    RESIDUAL_DOMAIN_ID, SIG_BAND_BITS, SIG_BAND_COUNT, SIG_BAND_MASK,
};
use crate::seam::{CutFace, CutPool, CutShape};
use crate::topology::{PortSpec, SpaceTopology};
use crate::trace::EnergyTrace;

/// Raw 24-byte (`#[repr(C)]`, zero implicit padding) physical observation window of a dormant
/// resident. Carries zero pre-assigned semantic facet bits.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResidentWindow {
    /// Local port slot identifier.
    pub domain_id: u16,
    /// Explicit zero-initialized alignment padding.
    pub reserved: u16,
    /// Static port descriptor.
    pub spec: PortSpec,
    /// Latest 16-byte port observation (`locality_sig` only).
    pub obs: PortObservation,
}

/// Dormant resident wrapped as an unvalidated [`Indivisible<ResidentWindow>`].
pub type UnmarkedResident = Indivisible<ResidentWindow>;

/// Wraps a dormant port window into [`UnmarkedResident`].
#[inline(always)]
#[must_use]
pub const fn unmarked_resident(
    domain_id: u16,
    spec: PortSpec,
    obs: PortObservation,
) -> UnmarkedResident {
    Indivisible::new(ResidentWindow {
        domain_id,
        reserved: 0,
        spec,
        obs,
    })
}

/// Parameter-free 16-byte (`#[repr(C, align(4))]`, zero implicit padding) channel selector.
///
/// Carries strictly structural matching masks and 4x8-bit `locality_sig` band selectors; all
/// numeric observations are evaluated against the single externally baseline-subtracted `> 0`
/// excess criterion.
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContactLens {
    /// Visitor's 4x8-bit locality signature for band matching against `PortObservation::locality_sig`.
    pub reference_sig: u32,
    /// Bitmask selecting which signature bits participate in 4x8-bit band matching (`0` = disabled).
    pub sig_band_mask: u32,
    /// 16-bit exposure mask selecting which local imprint channels this visitor projects.
    pub channel_mask: u16,
    /// Optional required `PORT_ROLE_*` bitmask (`0` = accept any role).
    pub accept_roles: u8,
    /// Forbidden `PORT_ROLE_*` bitmask.
    pub forbid_roles: u8,
    /// Optional required `PolicyTag` bits stamped into `IMPRINT_TAG_MATCH` (`0` = unused).
    pub accept_tags: u8,
    /// Forbidden `PolicyTag` bits excluding a resident from contact.
    pub forbid_tags: u8,
    /// Bitwise OR of `LENS_FLAG_*` behavior flags.
    pub lens_flags: u8,
    /// Explicit zero-initialized reserved byte.
    pub reserved: u8,
}

impl ContactLens {
    /// Constructs a wide-open structural [`ContactLens`] targeting `reference_sig`.
    #[inline(always)]
    #[must_use]
    pub const fn open(reference_sig: u32, lens_flags: u8) -> Self {
        Self {
            reference_sig,
            sig_band_mask: if reference_sig == 0 { 0 } else { FULL_SIG_MASK },
            channel_mask: FULL_CHANNEL_MASK,
            accept_roles: 0,
            forbid_roles: 0,
            accept_tags: 0,
            forbid_tags: 0,
            lens_flags: lens_flags & LENS_KNOWN_FLAGS,
            reserved: 0,
        }
    }

    /// Validates structural flag and reserved invariants.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        (self.lens_flags & !LENS_KNOWN_FLAGS) == 0 && self.reserved == 0
    }
}

/// Polarity-preserving result of applying a [`ContactLens`] to one [`UnmarkedResident`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImprintedCut {
    /// Confirmed physical observation (`Actual` polarity).
    Actual(CutFace<Actual>),
    /// Virtual hypothesis or residual cut (`Predicted` polarity, strictly confined).
    Predicted(CutFace<Predicted>),
}

/// Computes local 16-bit channel mask from `(spec, obs)` under `lens` using the single
/// baseline-subtracted `> 0` excess criterion and 4x8-bit `locality_sig` band matching.
#[inline]
#[must_use]
pub const fn stamp_contact_channels(
    lens: &ContactLens,
    spec: PortSpec,
    obs: PortObservation,
) -> u16 {
    let lac = obs.lacuna();
    if !lac.observed() || obs.is_fault() {
        return 0;
    }
    if (spec.role_flags & lens.forbid_roles) != 0 {
        return 0;
    }
    if lens.accept_roles != 0 && (spec.role_flags & lens.accept_roles) == 0 {
        return 0;
    }
    let eff_tags = spec.policy_tag.union(obs.tags());
    if eff_tags.has_any(lens.forbid_tags) {
        return 0;
    }

    let mut bits = IMPRINT_OBSERVED;
    match lac {
        Lacuna::Interior => bits |= IMPRINT_INTERIOR,
        Lacuna::Exterior => bits |= IMPRINT_EXTERIOR,
        Lacuna::Unobserved | Lacuna::Undefined => return 0,
    }
    if obs.conflict_q7 > 0 {
        bits |= IMPRINT_CONFLICT;
    }
    if obs.deficit_q7 > 0 {
        bits |= IMPRINT_DEFICIT;
    }
    if obs.confidence_q7 > 0 {
        bits |= IMPRINT_CONFIDENT;
    }
    if obs.pressure_q15 > 0 {
        bits |= IMPRINT_PRESSURE;
    }
    if obs.age_epochs.is_fresh() {
        bits |= IMPRINT_FRESH;
    }
    if spec.is_anchor() {
        bits |= IMPRINT_ROLE_ANCHOR;
    }
    if spec.is_temporal() {
        bits |= IMPRINT_ROLE_TEMPORAL;
    }
    if spec.is_residual() {
        bits |= IMPRINT_ROLE_RESIDUAL;
    }
    if lens.accept_tags != 0 && eff_tags.has_any(lens.accept_tags) {
        bits |= IMPRINT_TAG_MATCH;
    }

    // 4x8-bit locality signature band comparison (bits 12..16).
    if lens.sig_band_mask != 0 {
        let mut band = 0usize;
        while band < SIG_BAND_COUNT {
            let shift = (band as u32) * SIG_BAND_BITS;
            let bm = ((lens.sig_band_mask >> shift) & SIG_BAND_MASK) << shift;
            if bm != 0 && (obs.locality_sig & bm) == (lens.reference_sig & bm) {
                bits |= 1u16 << (IMPRINT_BAND_BASE_SHIFT + (band as u32));
            }
            band += 1;
        }
    }

    bits & lens.channel_mask
}

/// Applies `lens` to one [`UnmarkedResident`], producing an ephemeral [`ImprintedCut`].
///
/// **Safety Invariant #2 (Guard 1)**: Live `POLICY_TAG_EGRESS_SINK` residents are physical
/// actuators and are NEVER downgraded into `Predicted` polarity.
#[inline]
#[must_use]
pub fn imprint_resident(
    lens: &ContactLens,
    resident: &UnmarkedResident,
    budget: &mut StepBudget,
) -> Option<ImprintedCut> {
    // Only an observed Lacuna reading lifts the resident out of Indivisible.
    let Ok(observed) = (*resident).imprint_with(|w| w.obs.lacuna()) else {
        return None;
    };
    let w = *observed.as_ref();
    let lac = w.obs.lacuna();
    if w.obs.is_fault() {
        return None;
    }
    let stamped = stamp_contact_channels(lens, w.spec, w.obs);
    if stamped == 0 {
        return None;
    }

    let eff_tags = w.spec.policy_tag.union(w.obs.tags());
    let eff_restrict = (w.spec.restrict_mask | w.obs.restrict_mask) & RESTRICT_UPWARD_TAINT_MASK;
    let energy = if w.obs.confidence_q7 > 0 {
        w.obs.confidence_q7
    } else {
        w.obs.conflict_q7
    };
    if energy == 0 {
        return None;
    }

    let temporal_kind = if w.spec.is_timeless() || w.obs.is_timeless_source() {
        TemporalKind::Timeless
    } else {
        TemporalKind::Temporal
    };

    let as_predicted = !eff_tags.has_any(POLICY_TAG_EGRESS_SINK)
        && (w.spec.is_residual()
            || (matches!(lac, Lacuna::Exterior)
                && (lens.lens_flags & LENS_FLAG_EXTERIOR_AS_PREDICTED) != 0));

    if as_predicted {
        let observed_channels = observed.map_observed(|_| stamped);
        let pred = CutFace::<Predicted>::from_observed_channels_with_kind(
            observed_channels,
            w.domain_id,
            (eff_tags, eff_restrict),
            (temporal_kind, energy),
            w.obs.locality_sig,
            budget,
        )?;
        Some(ImprintedCut::Predicted(pred))
    } else {
        let shape = CutShape::new(stamped, 0, MIN_OVERLAP_BITS)?;
        let act = CutFace::<Actual>::actual_with_kind(
            w.domain_id,
            shape,
            eff_tags,
            eff_restrict,
            energy,
            temporal_kind,
            w.obs.locality_sig,
        )?;
        Some(ImprintedCut::Actual(act))
    }
}

/// Presses `lens` onto every populated resident inside `topology` plus an optional emitted
/// residual [`EnergyTrace`], returning a stack-allocated [`CutPool`] (`0 alloc`, residents
/// untouched).
#[inline]
#[must_use]
pub fn imprint_contacts(
    lens: &ContactLens,
    topology: &SpaceTopology,
    observations: &[PortObservation; MAX_PORTS],
    emitted_residual: EnergyTrace,
    budget: &mut StepBudget,
) -> CutPool {
    imprint_contacts_scoped(
        lens,
        topology,
        observations,
        u16::MAX,
        emitted_residual,
        budget,
    )
}

/// Presses `lens` onto populated residents enabled in `active_mask` inside `topology` plus an
/// optional emitted residual [`EnergyTrace`], returning a stack-allocated [`CutPool`] (`0 alloc`,
/// residents untouched).
///
/// Out-of-scope observations (ports cleared in `active_mask`) are never imprinted and therefore
/// cannot mint clearances or contribute seam support energy.
#[inline]
#[must_use]
pub fn imprint_contacts_scoped(
    lens: &ContactLens,
    topology: &SpaceTopology,
    observations: &[PortObservation; MAX_PORTS],
    active_mask: u16,
    emitted_residual: EnergyTrace,
    budget: &mut StepBudget,
) -> CutPool {
    let mut pool = CutPool::empty();
    let limit = (topology.port_count as usize).min(MAX_PORTS);
    let limit_mask = ((1u32 << limit) - 1) as u16;
    let mut scan = active_mask & limit_mask;

    while scan != 0 {
        let i = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let res = unmarked_resident(i as u16, topology.ports[i], observations[i]);
        if let Some(cut) = imprint_resident(lens, &res, budget) {
            let raw = match cut {
                ImprintedCut::Actual(a) => a.into_raw(),
                ImprintedCut::Predicted(p) => p.into_raw(),
            };
            let _ = pool.push(raw);
        }
    }

    if (lens.lens_flags & LENS_FLAG_STAMP_RESIDUAL) != 0
        && (lens.forbid_roles & PORT_ROLE_RESIDUAL) == 0
        && emitted_residual.level_q7 > 0
    {
        let res_spec = PortSpec::new(
            PolicyTag::new(POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS | RESTRICT_EPHEMERAL,
            PORT_ROLE_RESIDUAL,
        );
        let mut res_obs = PortObservation::unobserved();
        res_obs.lacuna_code = Lacuna::Exterior.code();
        res_obs.confidence_q7 = emitted_residual.level_q7;
        res_obs.conflict_q7 = emitted_residual.level_q7;
        res_obs.locality_sig = lens.reference_sig;
        let stamped = stamp_contact_channels(lens, res_spec, res_obs);
        if let Some(shape) = CutShape::new(stamped, 0, MIN_OVERLAP_BITS)
            && let Some(pred) = CutFace::<Predicted>::from_energy_trace(
                RESIDUAL_DOMAIN_ID,
                shape,
                emitted_residual,
                lens.reference_sig,
                budget,
            )
        {
            let _ = pool.push(pred.into_raw());
        }
    }

    pool
}

const _: () = {
    assert!(size_of::<ResidentWindow>() == POD_SIZE_RESIDENT_WINDOW);
    assert!(size_of::<UnmarkedResident>() == POD_SIZE_RESIDENT_WINDOW);
    assert!(size_of::<ContactLens>() == POD_SIZE_CONTACT_LENS);
    assert!(align_of::<ContactLens>() == SIG_BAND_COUNT);
};

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;
    use crate::invariants::IMPRINT_SIGNATURE_BAND_MASK;

    #[test]
    fn contact_lens_matches_4x8bit_locality_bands_and_keeps_egress_actual() {
        assert_eq!(offset_of!(ContactLens, reference_sig), 0);
        assert_eq!(offset_of!(ContactLens, sig_band_mask), 4);
        assert_eq!(offset_of!(ContactLens, channel_mask), 8);
        assert_eq!(offset_of!(ContactLens, reserved), 15);

        let lens = ContactLens::open(0xAA_BB_CC_DD, LENS_FLAG_EXTERIOR_AS_PREDICTED);
        let mut obs = PortObservation::unobserved();
        obs.lacuna_code = Lacuna::Exterior.code();
        obs.confidence_q7 = 80;
        obs.locality_sig = 0xAA_00_CC_00; // bands 1 & 3 match (bits 13 and 15)

        let egress_spec = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
        let res = unmarked_resident(0, egress_spec, obs);
        let mut budget = StepBudget::new(4);
        let cut = imprint_resident(&lens, &res, &mut budget).unwrap();
        match cut {
            ImprintedCut::Actual(a) => {
                let bands = a.raw().shape.channel_mask & IMPRINT_SIGNATURE_BAND_MASK;
                assert_eq!(bands.count_ones(), 2);
            }
            ImprintedCut::Predicted(_) => panic!("egress sink must never downgrade to Predicted"),
        }
    }
}
