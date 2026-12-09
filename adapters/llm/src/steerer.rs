// name: adapters/llm/src/steerer.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Clearance-gated deep RoPE phase steering ([`DeepRopeSteerer`], [`SteeredPhaseOutcome`]).
//!
//! Strictly enforces `Lv.2` [`liminika_core::compose_authorized`] by requiring a borrowed
//! `Lv.1`-minted [`liminika_liminal::Clearance<Action, SeamMatchInfo>`] witness before any
//! per-head RoPE phase delta can be computed from a [`crate::prebake::PrebakeArtifact`].
//!
//! # Compile-Time Clearance Enforcement
//!
//! Passing an [`liminika_liminal::Observed`] clearance into [`DeepRopeSteerer::steer_authorized`]
//! is rejected at compile time (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_kernel::{KernelDecision, SeamMatchInfo};
//! use liminika_liminal::{Clearance, Observed};
//! use liminika_llm::prebake::PrebakeArtifact;
//! use liminika_llm::steerer::DeepRopeSteerer;
//!
//! fn deny_observed_steering(
//!     obs: &Clearance<Observed, SeamMatchInfo>,
//!     decision: &KernelDecision,
//!     artifact: &PrebakeArtifact,
//! ) {
//!     let _ = DeepRopeSteerer::steer_authorized(obs, decision, artifact);
//! }
//! ```

use liminika_core::{ComposedVector64, VECTOR_LEN, compose_authorized};
use liminika_kernel::{KernelDecision, MAX_LANES, SeamMatchInfo};
use liminika_liminal::{Action, Clearance};

use crate::math::{RopeGeometry, RopeLayout, composed_vector_phase_deltas_rad};
use crate::prebake::PrebakeArtifact;

/// Verified deep-steering output produced strictly under an active [`Clearance<Action, _>`]
/// witness and an attached [`PrebakeArtifact`].
#[derive(Debug, Clone, PartialEq)]
pub struct SteeredPhaseOutcome {
    /// Non-saturating `Lv.2` dual-precision composed vector (`q7` + `q15`).
    pub composed: ComposedVector64,
    /// Per-head norm-preserving RoPE phase deltas in radians (`len == num_q_heads`).
    pub phase_deltas_rad: Vec<f32>,
    /// Bitmask of CKA-selected transformer layers from [`PrebakeArtifact::layer_mask`].
    pub layer_mask: u64,
    /// Verified seam energy carried by the authorizing [`Clearance<Action, SeamMatchInfo>`].
    pub link_energy_q7: u8,
    /// Adopted safe lane bitmask from [`KernelDecision::ensemble`].
    pub active_lane_mask: u8,
}

/// Stateless deep RoPE steering gate enforcing [`compose_authorized`] over live `Lv.1`
/// [`Clearance<Action, SeamMatchInfo>`] witnesses.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeepRopeSteerer;

impl DeepRopeSteerer {
    /// Composes a `Lv.2` [`ComposedVector64`] strictly under a live
    /// [`Clearance<Action, SeamMatchInfo>`] witness via [`compose_authorized`].
    ///
    /// Returns `None` fail-closed if the clearance carries zero energy or `decision` is calm,
    /// faulted, vetoed, or has zero active lanes.
    #[inline]
    #[must_use]
    pub const fn compose_authorized_vector(
        clearance: &Clearance<Action, SeamMatchInfo>,
        decision: &KernelDecision,
        lane_vectors: &[[i8; VECTOR_LEN]; MAX_LANES],
    ) -> Option<ComposedVector64> {
        compose_authorized(clearance, decision, lane_vectors)
    }

    /// Computes norm-preserving per-head RoPE phase deltas strictly under a borrowed
    /// [`Clearance<Action, SeamMatchInfo>`] witness using `artifact.lane_steering`.
    #[must_use]
    pub fn steer_authorized(
        clearance: &Clearance<Action, SeamMatchInfo>,
        decision: &KernelDecision,
        artifact: &PrebakeArtifact,
    ) -> Option<SteeredPhaseOutcome> {
        let fp = artifact.fingerprint;
        let geom = RopeGeometry {
            layout: RopeLayout::HalfSplit,
            head_dim: usize::from(fp.rotary_dim),
            rotary_dim: usize::from(fp.rotary_dim),
            num_q_heads: usize::from(fp.num_q_heads),
            num_kv_heads: usize::from(fp.num_q_heads),
            num_layers: usize::from(fp.num_layers),
        };
        Self::steer_authorized_with_lanes(
            clearance,
            decision,
            &artifact.lane_steering,
            geom,
            artifact.steer_max_rad,
            artifact.layer_mask,
        )
    }

    /// Computes norm-preserving per-head RoPE phase deltas strictly under a borrowed
    /// [`Clearance<Action, SeamMatchInfo>`] witness with caller-supplied per-lane Q0.7 steering
    /// vectors (e.g., per-anchor dynamic corpus vectors).
    #[must_use]
    pub fn steer_authorized_with_lanes(
        clearance: &Clearance<Action, SeamMatchInfo>,
        decision: &KernelDecision,
        lane_vectors: &[[i8; VECTOR_LEN]; MAX_LANES],
        geom: RopeGeometry,
        steer_max_rad: f32,
        layer_mask: u64,
    ) -> Option<SteeredPhaseOutcome> {
        let composed = Self::compose_authorized_vector(clearance, decision, lane_vectors)?;
        let phase_deltas_rad = composed_vector_phase_deltas_rad(geom, &composed, steer_max_rad);
        Some(SteeredPhaseOutcome {
            composed,
            phase_deltas_rad,
            layer_mask,
            link_energy_q7: clearance.as_ref().link_energy_q7,
            active_lane_mask: decision.ensemble.active_lane_mask,
        })
    }

    /// Convenience entrypoint borrowing [`KernelDecision::action_clearance`] directly.
    ///
    /// Returns `None` fail-closed whenever `decision` carries no live `Action` clearance (calm
    /// early return, policy veto, fault, or unverified hypothesis).
    #[must_use]
    pub fn steer_decision(
        decision: &KernelDecision,
        artifact: &PrebakeArtifact,
    ) -> Option<SteeredPhaseOutcome> {
        let clearance = decision.action_clearance()?;
        Self::steer_authorized(clearance, decision, artifact)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge::{LANE_MEMORY_STEER, build_default_llm_topology};
    use crate::math::{RopeGeometry, RopeLayout};
    use crate::pooling::{
        BasePriorProfile, NullProbeSample, ScriptGroup, fit_null_envelope_from_probes,
    };
    use crate::prebake::PrebakeFingerprint;
    use crate::simhash::{DEFAULT_SIMHASH_SEED, SigMatchPolicy, SimHashProjection};
    use liminika_kernel::{
        ContactLens, KernelInput, KernelMode, KernelPolicy, KernelState, PhysicalBoundSpec,
        ResonancePolicy, SeamPolicy, step_kernel,
    };
    use liminika_liminal::{
        AgeEpochs, EpochLow16, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, POLICY_TAG_EGRESS_SINK,
        POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
        PortObservation, Q7_MAX, RESTRICT_EPHEMERAL, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
        ScopeFrame,
    };

    fn test_artifact() -> PrebakeArtifact {
        let dim = 64usize;
        let neutral: Vec<Vec<f32>> = (0..8)
            .map(|k| (0..dim).map(|d| ((k + d) as f32 * 0.07).sin()).collect())
            .collect();
        let base_prior = BasePriorProfile::fit(&neutral, 2);
        let neutral_refs: Vec<Vec<f32>> = neutral
            .iter()
            .map(|v| base_prior.residualize(v).0)
            .collect();
        let geom = RopeGeometry {
            layout: RopeLayout::HalfSplit,
            head_dim: 16,
            rotary_dim: 16,
            num_q_heads: 4,
            num_kv_heads: 2,
            num_layers: 4,
        };
        let samples: Vec<NullProbeSample> = (0..8)
            .map(|k| NullProbeSample {
                script: ScriptGroup::AsciiDominant,
                coherence: 0.1 + (k as f32) * 0.01,
                unexplained_ratio: 0.3 + (k as f32) * 0.01,
                guard_margin: -0.4 + (k as f32) * 0.01,
            })
            .collect();
        let envelope = fit_null_envelope_from_probes(&samples).unwrap();
        let mut lane_steering = [[0i8; VECTOR_LEN]; MAX_LANES];
        for (i, slot) in lane_steering[LANE_MEMORY_STEER].iter_mut().enumerate() {
            *slot = if i % 2 == 0 { 64 } else { -48 };
        }
        PrebakeArtifact {
            fingerprint: PrebakeFingerprint::new(0x57EE_CAFE, &["probe"], geom),
            layer_mask: 0b0110,
            simhash_seed: DEFAULT_SIMHASH_SEED,
            sig_policy: SigMatchPolicy::SUBBAND_4X4,
            steer_max_rad: 0.12,
            base_prior,
            envelope,
            neutral_refs,
            lane_steering,
            simhash_projection: SimHashProjection::RandomRademacher {
                seed: DEFAULT_SIMHASH_SEED,
            },
        }
    }

    #[test]
    fn steers_strictly_with_action_clearance_and_returns_none_on_veto_or_calm() {
        let topo = build_default_llm_topology();
        let artifact = test_artifact();
        let sig = 0x2468_ACE0;
        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(26_000, 2_000, 2, 16, 40),
            resonance: ResonancePolicy::new(KernelMode::Strict, 2, 8, 0),
            contact_lens: ContactLens::open(sig, 0),
            seam_policy: SeamPolicy::with_egress_triad(),
            step_budget_limit: 16,
            max_k: 2,
        };

        // 1. Authorized non-calm turn with verified Actual x Actual seam -> produces phase deltas.
        let mut st_auth = KernelState::new(4_000, 0);
        let mut in_auth = KernelInput::empty();
        in_auth.scope = ScopeFrame::new(1 << 1, (1 << 0) | (1 << 1) | (1 << 4), 0, 0);
        in_auth.observations[0] = PortObservation {
            locality_sig: sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_PINNED_GUARD,
            restrict_mask: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            source_epoch_low16: EpochLow16::ZERO,
        };
        in_auth.observations[1] = PortObservation {
            locality_sig: sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_UNTRUSTED_IN,
            restrict_mask: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: 96,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            source_epoch_low16: EpochLow16::ZERO,
        };
        in_auth.observations[4] = PortObservation {
            locality_sig: sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            policy_tag: POLICY_TAG_LOCAL_ONLY,
            restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_EPHEMERAL,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: 80,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            source_epoch_low16: EpochLow16::ZERO,
        };
        let dec_auth = step_kernel(&topo, &policy, &mut st_auth, &in_auth);
        let clearance = dec_auth
            .action_clearance()
            .expect("verified Actual x Actual seam must mint Action clearance");
        let steered = DeepRopeSteerer::steer_authorized(clearance, &dec_auth, &artifact)
            .expect("authorized steering must succeed");
        assert!(!steered.composed.is_zero());
        assert_eq!(steered.phase_deltas_rad.len(), 4);
        assert_eq!(steered.layer_mask, artifact.layer_mask);
        assert!(steered.phase_deltas_rad.iter().any(|&r| r.abs() > 1e-6));

        // 2. Calm turn -> zero clearance -> steer_decision returns None.
        let mut st_calm = KernelState::new(4_000, 0);
        let mut in_calm = KernelInput::empty();
        in_calm.scope = ScopeFrame::new(1 << 1, (1 << 0) | (1 << 1), 0, 0);
        in_calm.observations[0] = in_auth.observations[0];
        in_calm.observations[1] = in_auth.observations[1];
        let dec_calm = step_kernel(&topo, &policy, &mut st_calm, &in_calm);
        assert!(dec_calm.early_calm_return);
        assert!(dec_calm.action_clearance().is_none());
        assert!(DeepRopeSteerer::steer_decision(&dec_calm, &artifact).is_none());
        // Even presenting a foreign Action clearance against a calm decision fails closed (`None`).
        assert!(DeepRopeSteerer::steer_authorized(clearance, &dec_calm, &artifact).is_none());

        // 3. PolicyVeto (TAINTED_EGRESS_TRIAD) -> zero clearance -> steer_decision returns None.
        let mut st_veto = KernelState::new(4_000, 0);
        let mut in_veto = in_auth;
        in_veto.scope = ScopeFrame::new(1 << 1, (1 << 0) | (1 << 1) | (1 << 2), 1 << 3, 0);
        in_veto.observations[2] = PortObservation {
            locality_sig: sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
            restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            source_epoch_low16: EpochLow16::ZERO,
        };
        in_veto.observations[3] = PortObservation {
            locality_sig: sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_EGRESS_SINK,
            restrict_mask: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            source_epoch_low16: EpochLow16::ZERO,
        };
        let dec_veto = step_kernel(&topo, &policy, &mut st_veto, &in_veto);
        assert!(dec_veto.turn_taint_vetoed);
        assert!(dec_veto.action_clearance().is_none());
        assert!(DeepRopeSteerer::steer_decision(&dec_veto, &artifact).is_none());
        // Even presenting a foreign Action clearance against a vetoed decision fails closed (`None`).
        assert!(DeepRopeSteerer::steer_authorized(clearance, &dec_veto, &artifact).is_none());
    }
}
