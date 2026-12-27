// name: adapters/llm/src/steerer.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Clearance-gated deep RoPE phase steering ([`DeepRopeSteerer`], [`SteeredPhaseOutcome`]).
//!
//! Strictly enforces `Lv.2` [`liminika_core::scale_authorized`] by requiring a borrowed
//! `Lv.1`-minted [`liminika_liminal::Clearance<Action, JunctionMatchInfo>`] witness before any
//! per-head RoPE phase delta can be computed from a [`crate::calibration::CalibrationProfile`].
//!
//! # Compile-Time Clearance Enforcement
//!
//! Passing an [`liminika_liminal::Observed`] clearance into [`DeepRopeSteerer::steer_authorized`]
//! is rejected at compile time (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_kernel::{KernelDecision, JunctionMatchInfo};
//! use liminika_liminal::{Clearance, Observed};
//! use liminika_llm::calibration::CalibrationProfile;
//! use liminika_llm::steerer::DeepRopeSteerer;
//!
//! fn deny_observed_steering(
//!     obs: &Clearance<Observed, JunctionMatchInfo>,
//!     decision: &KernelDecision,
//!     artifact: &CalibrationProfile,
//! ) {
//!     let _ = DeepRopeSteerer::steer_authorized(obs, decision, artifact);
//! }
//! ```

use liminika_core::{ScaledVector64, VECTOR_LEN, scale_authorized};
use liminika_kernel::{JunctionMatchInfo, KernelDecision, MAX_LANES};
use liminika_liminal::{Action, Clearance};

use crate::calibration::CalibrationProfile;
use crate::math::{RopeGeometry, RopeLayout, scaled_vector_phase_deltas_rad};

/// Verified deep-steering output produced strictly under an active [`Clearance<Action, _>`]
/// witness and an attached [`CalibrationProfile`].
#[derive(Debug, Clone, PartialEq)]
pub struct SteeredPhaseOutcome {
    /// Non-saturating `Lv.2` dual-precision scaled vector (`q7` + `q15`).
    pub composed: ScaledVector64,
    /// Per-head norm-preserving RoPE phase deltas in radians (`len == num_q_heads`).
    pub phase_deltas_rad: Vec<f32>,
    /// Bitmask of CKA-selected transformer layers from [`CalibrationProfile::layer_mask`].
    pub layer_mask: u64,
    /// Verified junction energy carried by the authorizing [`Clearance<Action, JunctionMatchInfo>`].
    pub link_energy_q7: u8,
    /// Adopted safe lane bitmask from [`KernelDecision::lane`].
    pub active_lane_mask: u8,
}

/// Stateless deep RoPE steering gate enforcing [`scale_authorized`] over live `Lv.1`
/// [`Clearance<Action, JunctionMatchInfo>`] witnesses.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeepRopeSteerer;

impl DeepRopeSteerer {
    /// Scales a `Lv.2` [`ScaledVector64`] strictly under a live
    /// [`Clearance<Action, JunctionMatchInfo>`] witness via [`scale_authorized`].
    ///
    /// Returns `None` fail-closed if the clearance carries zero energy or `decision` is nominal,
    /// faulted, vetoed, or has zero active lanes.
    #[inline]
    #[must_use]
    pub const fn scale_authorized_vector(
        clearance: &Clearance<Action, JunctionMatchInfo>,
        decision: &KernelDecision,
        lane_vectors: &[[i8; VECTOR_LEN]; MAX_LANES],
    ) -> Option<ScaledVector64> {
        scale_authorized(clearance, decision, lane_vectors)
    }

    /// Computes norm-preserving per-head RoPE phase deltas strictly under a borrowed
    /// [`Clearance<Action, JunctionMatchInfo>`] witness using `artifact.lane_steering`.
    #[must_use]
    pub fn steer_authorized(
        clearance: &Clearance<Action, JunctionMatchInfo>,
        decision: &KernelDecision,
        artifact: &CalibrationProfile,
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
    /// [`Clearance<Action, JunctionMatchInfo>`] witness with caller-supplied per-lane Q0.7 steering
    /// vectors (e.g., per-anchor dynamic corpus vectors).
    #[must_use]
    pub fn steer_authorized_with_lanes(
        clearance: &Clearance<Action, JunctionMatchInfo>,
        decision: &KernelDecision,
        lane_vectors: &[[i8; VECTOR_LEN]; MAX_LANES],
        geom: RopeGeometry,
        steer_max_rad: f32,
        layer_mask: u64,
    ) -> Option<SteeredPhaseOutcome> {
        let composed = Self::scale_authorized_vector(clearance, decision, lane_vectors)?;
        let phase_deltas_rad = scaled_vector_phase_deltas_rad(geom, &composed, steer_max_rad);
        Some(SteeredPhaseOutcome {
            composed,
            phase_deltas_rad,
            layer_mask,
            link_energy_q7: clearance.as_ref().link_energy_q7,
            active_lane_mask: decision.lane.active_lane_mask,
        })
    }

    /// Convenience entrypoint borrowing [`KernelDecision::action_clearance`] directly.
    ///
    /// Returns `None` fail-closed whenever `decision` carries no live `Action` clearance (nominal
    /// early return, policy veto, fault, or unverified hypothesis).
    #[must_use]
    pub fn steer_decision(
        decision: &KernelDecision,
        artifact: &CalibrationProfile,
    ) -> Option<SteeredPhaseOutcome> {
        let clearance = decision.action_clearance()?;
        Self::steer_authorized(clearance, decision, artifact)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::CalibrationFingerprint;
    use crate::kernel_adapter::{LANE_MEMORY_STEER, build_confined_llm_topology};
    use crate::math::{RopeGeometry, RopeLayout};
    use crate::pooling::{NullProbeSample, ScriptGroup, fit_null_envelope_from_probes};
    use liminika_kernel::{
        ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
        PhysicalBoundSpec, ResidualPolicy, step_kernel,
    };
    use liminika_liminal::{
        AgeEpochs, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, POLICY_TAG_EGRESS_SINK,
        POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
        PortObservation, Q7_MAX, RESTRICT_EPHEMERAL, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
        ScopeFrame, ScopeMasks,
    };
    use liminika_projection::base_prior::BasePriorProfile;
    use liminika_projection::simhash::{DEFAULT_SIMHASH_SEED, SigMatchPolicy, SimHashProjection};

    fn test_artifact() -> CalibrationProfile {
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
        CalibrationProfile {
            fingerprint: CalibrationFingerprint::new(0x57EE_CAFE, [0u8; 32], &["probe"], geom),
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
    fn steers_strictly_with_action_clearance_and_returns_none_on_veto_or_nominal() {
        let topo = build_confined_llm_topology();
        let artifact = test_artifact();
        let sig = 0x2468_ACE0;
        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(26_000, 2_000, 2, 16, 40),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
            contact_lens: ContactLens::open(sig, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 16,
        };

        // 1. Authorized non-nominal turn with verified Actual x Actual junction -> phase deltas.
        let mut st_auth = KernelState::new(4_000, 0);
        let mut in_auth = KernelInput::empty();
        in_auth.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 1 << 1,
            read: (1 << 0) | (1 << 1) | (1 << 4),
            write: 0,
        });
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
            reserved: 0,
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
            reserved: 0,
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
            reserved: 0,
        };
        let dec_auth = step_kernel(&topo, &policy, &mut st_auth, &in_auth);
        let clearance = dec_auth
            .action_clearance()
            .expect("verified Actual x Actual junction must mint Action clearance");
        let steered = DeepRopeSteerer::steer_authorized(clearance, &dec_auth, &artifact)
            .expect("authorized steering must succeed");
        assert!(!steered.composed.is_zero());
        assert_eq!(steered.phase_deltas_rad.len(), 4);
        assert_eq!(steered.layer_mask, artifact.layer_mask);
        assert!(steered.phase_deltas_rad.iter().any(|&r| r.abs() > 1e-6));

        // 2. Nominal turn -> zero clearance -> steer_decision returns None.
        let mut st_nominal = KernelState::new(4_000, 0);
        let mut in_nominal = KernelInput::empty();
        in_nominal.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 1 << 1,
            read: (1 << 0) | (1 << 1),
            write: 0,
        });
        in_nominal.observations[0] = in_auth.observations[0];
        in_nominal.observations[1] = in_auth.observations[1];
        let dec_nominal = step_kernel(&topo, &policy, &mut st_nominal, &in_nominal);
        assert!(dec_nominal.early_nominal_return);
        assert!(dec_nominal.action_clearance().is_none());
        assert!(DeepRopeSteerer::steer_decision(&dec_nominal, &artifact).is_none());
        // Even presenting a foreign Action clearance against a nominal decision fails closed.
        assert!(DeepRopeSteerer::steer_authorized(clearance, &dec_nominal, &artifact).is_none());

        // 3. PolicyVeto (TAINTED_EGRESS_TRIAD) -> zero clearance -> steer_decision returns None.
        let mut st_veto = KernelState::new(4_000, 0);
        let mut in_veto = in_auth;
        in_veto.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 1 << 1,
            read: (1 << 0) | (1 << 1) | (1 << 2),
            write: 1 << 3,
        });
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
            reserved: 0,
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
            reserved: 0,
        };
        let dec_veto = step_kernel(&topo, &policy, &mut st_veto, &in_veto);
        assert!(dec_veto.turn_taint_vetoed);
        assert!(dec_veto.action_clearance().is_none());
        assert!(DeepRopeSteerer::steer_decision(&dec_veto, &artifact).is_none());
        // Even presenting a foreign Action clearance against a vetoed decision fails closed (`None`).
        assert!(DeepRopeSteerer::steer_authorized(clearance, &dec_veto, &artifact).is_none());
    }
}
