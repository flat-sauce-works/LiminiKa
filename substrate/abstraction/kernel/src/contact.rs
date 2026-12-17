// name: substrate/abstraction/kernel/src/contact.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Ephemeral boundary channel projection ([`ContactLens`], [`UnclassifiedInput`],
//! [`project_port_input`]) with zero global semantic dictionaries and no empirical cutoff
//! thresholds.
//!
//! Dormant port inputs remain wrapped in [`liminika_liminal::Unclassified`], carrying only their
//! static [`PortSpec`] and latest [`liminika_liminal::PortObservation`]. During evaluation,
//! [`ContactLens`] projects local channel bits using a single `> 0` baseline-subtracted excess
//! criterion and 4x8-bit `locality_sig` band matching into a stack [`ChannelPool`].
//!
//! # Compile-Time Unclassified Isolation
//!
//! An [`UnclassifiedInput`] cannot bypass contact channel projection into
//! [`crate::junction::match_verified`] (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_kernel::contact::UnclassifiedInput;
//! use liminika_kernel::junction::{JunctionPolicy, match_verified};
//!
//! fn deny_unclassified(a: &UnclassifiedInput, b: &UnclassifiedInput) {
//!     let _ = match_verified(a, b, &JunctionPolicy::with_egress_triad());
//! }
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::{align_of, size_of};

use liminika_liminal::{
    Actual, Lacuna, MAX_PORTS, POLICY_TAG_EGRESS_SINK, POLICY_TAG_KNOWN_MASK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_UNTRUSTED_IN, PolicyTag, PortObservation, Predicted, Q7_MAX,
    RESTRICT_EPHEMERAL, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_UPWARD_TAINT_MASK,
    TemporalKind, Unclassified,
};

use crate::bound::StepBudget;
use crate::invariants::{
    CHANNEL_BIT_BAND_BASE_SHIFT, CHANNEL_BIT_CONFIDENT, CHANNEL_BIT_CONFLICT, CHANNEL_BIT_DEFICIT,
    CHANNEL_BIT_EXTERIOR, CHANNEL_BIT_FRESH, CHANNEL_BIT_INTERIOR, CHANNEL_BIT_OBSERVED,
    CHANNEL_BIT_PRESSURE, CHANNEL_BIT_ROLE_ANCHOR, CHANNEL_BIT_ROLE_RESIDUAL,
    CHANNEL_BIT_ROLE_TEMPORAL, CHANNEL_BIT_TAG_MATCH, FULL_CHANNEL_MASK, FULL_SIG_MASK,
    LENS_FLAG_EXTERIOR_AS_PREDICTED, LENS_KNOWN_FLAGS, MIN_OVERLAP_BITS, POD_SIZE_CONTACT_LENS,
    POD_SIZE_PORT_WINDOW, PORT_ROLE_KNOWN_MASK, PORT_ROLE_RESIDUAL, RESIDUAL_DOMAIN_ID,
    SIG_BAND_BITS, SIG_BAND_COUNT, SIG_BAND_MASK,
};
use crate::junction::{ChannelFace, ChannelMaskSpec, ChannelPool};
use crate::topology::{PortSpec, SpaceTopology};
use crate::trace::EnergyTrace;

/// Raw 24-byte (`#[repr(C)]`, zero implicit padding) physical observation window of a dormant
/// port input. Carries zero pre-assigned semantic facet bits.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PortWindow {
    /// Local port slot identifier.
    pub domain_id: u16,
    /// Explicit zero-initialized alignment padding.
    pub reserved: u16,
    /// Static port descriptor.
    pub spec: PortSpec,
    /// Latest 16-byte port observation (`locality_sig` only).
    pub obs: PortObservation,
}

/// Dormant port input wrapped as an unvalidated [`Unclassified<PortWindow>`].
pub type UnclassifiedInput = Unclassified<PortWindow>;

/// Wraps a dormant port window into [`UnclassifiedInput`].
#[inline(always)]
#[must_use]
pub const fn unclassified_input(
    domain_id: u16,
    spec: PortSpec,
    obs: PortObservation,
) -> UnclassifiedInput {
    Unclassified::new(PortWindow {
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
    /// 16-bit exposure mask selecting which local contact channels this visitor projects.
    pub channel_mask: u16,
    /// Optional required `PORT_ROLE_*` bitmask (`0` = accept any role).
    pub accept_roles: u8,
    /// Forbidden `PORT_ROLE_*` bitmask.
    pub forbid_roles: u8,
    /// Optional required `PolicyTag` bits projected into `CHANNEL_BIT_TAG_MATCH` (`0` = unused).
    pub accept_tags: u8,
    /// Forbidden `PolicyTag` bits excluding an input from contact.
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

    /// Validates structural flag, known port-role mask, known policy-tag mask, and reserved
    /// invariants.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        (self.lens_flags & !LENS_KNOWN_FLAGS) == 0
            && (self.accept_roles & !PORT_ROLE_KNOWN_MASK) == 0
            && (self.forbid_roles & !PORT_ROLE_KNOWN_MASK) == 0
            && (self.accept_tags & !POLICY_TAG_KNOWN_MASK) == 0
            && (self.forbid_tags & !POLICY_TAG_KNOWN_MASK) == 0
            && self.reserved == 0
    }
}

/// Polarity-preserving result of applying a [`ContactLens`] to one [`UnclassifiedInput`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectedChannel {
    /// Confirmed physical observation (`Actual` polarity).
    Actual(ChannelFace<Actual>),
    /// Virtual hypothesis or residual channel (`Predicted` polarity, strictly confined).
    Predicted(ChannelFace<Predicted>),
}

/// Computes local 16-bit channel mask from `(spec, obs)` under `lens` using the single
/// baseline-subtracted `> 0` excess criterion and 4x8-bit `locality_sig` band matching.
#[inline]
#[must_use]
pub const fn project_contact_channels(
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

    let mut bits = CHANNEL_BIT_OBSERVED;
    match lac {
        Lacuna::Interior => bits |= CHANNEL_BIT_INTERIOR,
        Lacuna::Exterior => bits |= CHANNEL_BIT_EXTERIOR,
        Lacuna::Unobserved | Lacuna::Undefined => return 0,
    }
    if obs.conflict_q7 > 0 {
        bits |= CHANNEL_BIT_CONFLICT;
    }
    if obs.deficit_q7 > 0 {
        bits |= CHANNEL_BIT_DEFICIT;
    }
    if obs.confidence_q7 > 0 {
        bits |= CHANNEL_BIT_CONFIDENT;
    }
    if obs.pressure_q15 > 0 {
        bits |= CHANNEL_BIT_PRESSURE;
    }
    if obs.age_epochs.is_fresh() {
        bits |= CHANNEL_BIT_FRESH;
    }
    if spec.is_anchor() {
        bits |= CHANNEL_BIT_ROLE_ANCHOR;
    }
    if spec.is_temporal() {
        bits |= CHANNEL_BIT_ROLE_TEMPORAL;
    }
    if spec.is_residual() {
        bits |= CHANNEL_BIT_ROLE_RESIDUAL;
    }
    if lens.accept_tags != 0 && eff_tags.has_any(lens.accept_tags) {
        bits |= CHANNEL_BIT_TAG_MATCH;
    }

    // 4x8-bit locality signature band comparison (bits 12..16).
    if lens.sig_band_mask != 0 {
        let mut band = 0usize;
        while band < SIG_BAND_COUNT {
            let shift = (band as u32) * SIG_BAND_BITS;
            let bm = ((lens.sig_band_mask >> shift) & SIG_BAND_MASK) << shift;
            if bm != 0 && (obs.locality_sig & bm) == (lens.reference_sig & bm) {
                bits |= 1u16 << (CHANNEL_BIT_BAND_BASE_SHIFT + (band as u32));
            }
            band += 1;
        }
    }

    bits & lens.channel_mask
}

/// Applies `lens` to one [`UnclassifiedInput`], producing an ephemeral [`ProjectedChannel`].
///
/// **Safety Invariant #2 (Guard 1)**: Live `POLICY_TAG_EGRESS_SINK` inputs are physical
/// actuators and are NEVER downgraded into `Predicted` polarity.
#[inline]
#[must_use]
pub fn project_port_input(
    lens: &ContactLens,
    input: &UnclassifiedInput,
    budget: &mut StepBudget,
) -> Option<ProjectedChannel> {
    // Only an observed Lacuna reading lifts the input out of Unclassified.
    let Ok(observed) = (*input).classify_with(|w| w.obs.lacuna()) else {
        return None;
    };
    let w = *observed.as_ref();
    let lac = w.obs.lacuna();
    if w.obs.is_fault() {
        return None;
    }
    let projected = project_contact_channels(lens, w.spec, w.obs);
    if projected == 0 {
        return None;
    }

    let eff_tags = w.spec.policy_tag.union(w.obs.tags());
    let local_res = if eff_tags.has_any(POLICY_TAG_LOCAL_ONLY) {
        RESTRICT_LOCAL_ONLY
    } else {
        0
    };
    let eff_restrict =
        (w.spec.restrict_mask | w.obs.restrict_mask | local_res) & RESTRICT_UPWARD_TAINT_MASK;
    let raw_energy = if w.obs.confidence_q7 > 0 {
        w.obs.confidence_q7
    } else {
        w.obs.conflict_q7
    };
    let energy = if raw_energy > Q7_MAX {
        Q7_MAX
    } else {
        raw_energy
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
        let observed_channels = observed.map_observed(|_| projected);
        let pred = ChannelFace::<Predicted>::from_observed_channels_with_kind(
            observed_channels,
            w.domain_id,
            (eff_tags, eff_restrict),
            (temporal_kind, energy),
            w.obs.locality_sig,
            budget,
        )?;
        Some(ProjectedChannel::Predicted(pred))
    } else {
        let shape = ChannelMaskSpec::new(projected, 0, MIN_OVERLAP_BITS)?;
        let act = ChannelFace::<Actual>::actual_with_kind(
            w.domain_id,
            shape,
            eff_tags,
            eff_restrict,
            energy,
            temporal_kind,
            w.obs.locality_sig,
        )?;
        Some(ProjectedChannel::Actual(act))
    }
}

/// Applies `lens` onto populated port inputs enabled in `active_mask` inside `topology` plus an
/// optional emitted residual [`EnergyTrace`], returning a stack-allocated [`ChannelPool`]
/// (`0 alloc`, source windows untouched).
///
/// Out-of-scope observations (ports cleared in `active_mask`) are never projected and therefore
/// cannot mint clearances or contribute junction support energy.
#[inline]
#[must_use]
pub(crate) fn project_contacts_scoped(
    lens: &ContactLens,
    topology: &SpaceTopology,
    observations: &[PortObservation; MAX_PORTS],
    active_mask: u16,
    emitted_residual: EnergyTrace,
    budget: &mut StepBudget,
) -> ChannelPool {
    let mut pool = ChannelPool::empty();
    let limit = (topology.port_count as usize).min(MAX_PORTS);
    let limit_mask = ((1u32 << limit) - 1) as u16;
    let mut scan = active_mask & limit_mask;

    while scan != 0 {
        let i = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        let res = unclassified_input(i as u16, topology.ports[i], observations[i]);
        if let Some(ch) = project_port_input(lens, &res, budget) {
            let raw = match ch {
                ProjectedChannel::Actual(a) => a.into_raw(),
                ProjectedChannel::Predicted(p) => p.into_raw(),
            };
            let _ = pool.push(raw);
        }
    }

    if (lens.forbid_roles & PORT_ROLE_RESIDUAL) == 0 && emitted_residual.level_q7 > 0 {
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
        let projected = project_contact_channels(lens, res_spec, res_obs);
        if let Some(shape) = ChannelMaskSpec::new(projected, 0, MIN_OVERLAP_BITS)
            && let Some(pred) = ChannelFace::<Predicted>::from_energy_trace(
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
    assert!(size_of::<PortWindow>() == POD_SIZE_PORT_WINDOW);
    assert!(size_of::<UnclassifiedInput>() == POD_SIZE_PORT_WINDOW);
    assert!(size_of::<ContactLens>() == POD_SIZE_CONTACT_LENS);
    assert!(align_of::<ContactLens>() == SIG_BAND_COUNT);
};

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;
    use crate::invariants::CHANNEL_BIT_SIGNATURE_BAND_MASK;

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
        let res = unclassified_input(0, egress_spec, obs);
        let mut budget = StepBudget::new(4);
        let ch = project_port_input(&lens, &res, &mut budget).unwrap();
        match ch {
            ProjectedChannel::Actual(a) => {
                let bands = a.raw().shape.channel_mask & CHANNEL_BIT_SIGNATURE_BAND_MASK;
                assert_eq!(bands.count_ones(), 2);
            }
            ProjectedChannel::Predicted(_) => {
                panic!("egress sink must never downgrade to Predicted")
            }
        }
    }

    #[test]
    fn contact_lens_rejects_reserved_role_bits_fail_closed() {
        let mut valid = ContactLens::open(0, 0);
        valid.accept_roles = PORT_ROLE_KNOWN_MASK;
        valid.forbid_roles = PORT_ROLE_KNOWN_MASK;
        assert!(valid.is_valid());

        for bad_bit in [1u8 << 6, 1u8 << 7, !PORT_ROLE_KNOWN_MASK] {
            let mut bad_accept = ContactLens::open(0, 0);
            bad_accept.accept_roles = bad_bit;
            assert!(!bad_accept.is_valid());

            let mut bad_forbid = ContactLens::open(0, 0);
            bad_forbid.forbid_roles = bad_bit;
            assert!(!bad_forbid.is_valid());
        }
    }
}
