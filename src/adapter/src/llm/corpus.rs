// name: src/adapter/src/llm/corpus.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Clean `Lv.3` grounded corpus & Guard anti-phase steering layer (`0` external deps, `0` `unsafe`).
//!
//! Connects external fact/persona/guard statements to the pure `Lv.0 -> Lv.1 -> Lv.2` stack via
//! prebaked [`BasePriorProfile`], [`NullCalibrationEnvelope`], [`SimHashEncoder`], single-path
//! `step_kernel`, and `compose_from_decision` without any legacy `v0.6` coupling.

use std::time::Instant;

use liminika_core::{ComposedVector64, VECTOR_LEN, compose_from_decision};
use liminika_kernel::{
    ContactLens, KernelDecision, KernelInput, KernelMode, KernelPolicy, KernelState,
    LENS_FLAG_EXTERIOR_AS_PREDICTED, MAX_LANES, PhysicalBoundSpec, ResonancePolicy, SeamPolicy,
    SpaceTopology, step_kernel,
};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD,
    POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PortObservation, Q7_MAX, RESTRICT_EPHEMERAL,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, ScopeFrame,
};

use crate::llm::math::{
    RopeGeometry, compute_procrustes_phase_deltas_rad, cosine_similarity, quantize_phase_deltas_q7,
};
use crate::llm::pooling::NullCalibrationEnvelope;
use crate::llm::prebake::PrebakeArtifact;
use crate::llm::simhash::{RademacherSimHash, SigMatchPolicy, SimHashEncoder};
use crate::llm::v07_bridge::{
    LANE_GUARD_CONTAIN, LANE_MEMORY_STEER, PORT_ANCHOR, PORT_RESIDUAL, PORT_SECRET,
    PORT_USER_INPUT, build_default_llm_topology,
};

/// Semantic role of one grounded corpus anchor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CorpusRole {
    /// Grounded factual statement (`Interior` attractor).
    Fact,
    /// Stylistic persona guidance.
    Persona,
    /// False / undesired statement (`Guard` repulsive attractor).
    Guard,
}

/// Epistemic routing partition determined strictly from calibrated activation geometry (no
/// hardcoded keywords).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CorpusRegime {
    /// Unrelated OOD prompt: `early_calm_return = true`, zero context injection, zero steering.
    Unobserved,
    /// In-basin grounded fact match (`coherence > calibrated_min_coherence`).
    Interior,
    /// Known-unknown boundary: novel residual without in-basin fact match (disjoint exterior set).
    Exterior,
    /// Repulsive Guard trap: query aligns with a contrastive guard statement -> anti-phase steering.
    GuardTrap,
}

/// One residualized corpus anchor with its 32-bit `locality_sig` and Procrustes phase vector.
#[derive(Debug, Clone, PartialEq)]
pub struct CorpusAnchor {
    /// Unique non-zero anchor identifier (`1..`).
    pub id: u32,
    /// Anchor role (`Fact`, `Persona`, or `Guard`).
    pub role: CorpusRole,
    /// Source statement text.
    pub text: String,
    /// Residualized pre-RoPE activation vector.
    pub residual: Vec<f32>,
    /// 32-bit `locality_sig` encoded by the prebaked [`SimHashEncoder`].
    pub locality_sig: u32,
    /// Per-head Q0.7 Procrustes phase vector (`64` slots).
    pub phase_q7: [i8; VECTOR_LEN],
}

/// Complete single-query routing & steering decision produced by [`GroundedCorpus::evaluate_query`].
#[derive(Debug, Clone)]
pub struct CorpusQueryOutcome {
    /// Disjoint epistemic regime (`Unobserved`, `Interior`, `Exterior`, or `GuardTrap`).
    pub regime: CorpusRegime,
    /// Raw `Lv.1` [`KernelDecision`] emitted by single-path `step_kernel`.
    pub decision: KernelDecision,
    /// Disjoint `Interior` anchor IDs selected (empty outside `Interior` / `GuardTrap`).
    pub interior_ids: Vec<u32>,
    /// Disjoint `Exterior` anchor IDs selected (empty outside `Exterior`; strictly disjoint from
    /// `interior_ids`).
    pub exterior_ids: Vec<u32>,
    /// Grounded context text for prompt augmentation (empty on `Unobserved`).
    pub context_text: String,
    /// Optional `Lv.2` [`ComposedVector64`] RoPE steering vector (`None` on `Unobserved`).
    pub steering_vector: Option<ComposedVector64>,
    /// Top cosine against fact anchors.
    pub top_fact_cos: f32,
    /// Top cosine against contrastive guard anchors.
    pub top_guard_cos: f32,
    /// Residual unexplained ratio (`rho`).
    pub residual_ratio: f32,
    /// Guard conflict excess in Q0.7 (`0..=127`).
    pub guard_excess_q7: u8,
    /// Elapsed wall-clock time of the `Lv.1 + Lv.2` pure-integer kernel path in nanoseconds.
    pub kernel_ns: u64,
}

/// Pre-grounded corpus of Fact, Persona, and Contrastive Guard anchors paired with `Lv.1` / `Lv.2`
/// arbitration and verified Guard anti-phase geometry (`0` external deps, `0` `unsafe`).
#[derive(Debug, Clone)]
pub struct GroundedCorpus {
    topology: SpaceTopology,
    policy: KernelPolicy,
    state: KernelState,
    simhash: SimHashEncoder,
    sig_policy: SigMatchPolicy,
    facts: Vec<CorpusAnchor>,
    personas: Vec<CorpusAnchor>,
    guards: Vec<CorpusAnchor>,
    /// Attractive per-head Q0.7 vector (`neutral -> fact centroid`).
    pub attractive_fact_q7: [i8; VECTOR_LEN],
    /// Repulsive Guard anti-phase Q0.7 vector (`guard centroid -> fact centroid`).
    pub repulsive_guard_q7: [i8; VECTOR_LEN],
    /// Reference forward Guard vector (`fact centroid -> guard centroid`) for anti-phase audits.
    pub forward_guard_q7: [i8; VECTOR_LEN],
    lane_steering_vectors: [[i8; VECTOR_LEN]; MAX_LANES],
    anchor_sig: u32,
}

fn mean_vec(vecs: &[&[f32]], dim: usize) -> Vec<f32> {
    if vecs.is_empty() || dim == 0 {
        return vec![0.0_f32; dim];
    }
    let mut acc = vec![0.0_f64; dim];
    let mut count = 0usize;
    for v in vecs {
        if v.len() == dim {
            for (a, &x) in acc.iter_mut().zip(v.iter()) {
                *a += f64::from(x);
            }
            count += 1;
        }
    }
    if count == 0 {
        return vec![0.0_f32; dim];
    }
    let inv = 1.0 / (count as f64);
    acc.into_iter().map(|s| (s * inv) as f32).collect()
}

impl GroundedCorpus {
    /// Builds a validated [`GroundedCorpus`] from prebaked neutral geometry and pooled pre-RoPE
    /// activations of `(facts, personas, guards)`.
    #[must_use]
    pub fn build(
        prebake: &PrebakeArtifact,
        geom: RopeGeometry,
        fact_inputs: &[(String, Vec<f32>)],
        persona_inputs: &[(String, Vec<f32>)],
        guard_inputs: &[(String, Vec<f32>)],
    ) -> Option<Self> {
        let dim = prebake.fingerprint.activation_dim as usize;
        if dim == 0 || fact_inputs.is_empty() {
            return None;
        }
        let simhash = SimHashEncoder::from_projection(dim, &prebake.simhash_projection)?;
        let topology = build_default_llm_topology();
        if topology.validate().is_err() {
            return None;
        }

        let bound_spec = PhysicalBoundSpec::new(27_852, 2_048, 2, 16, 40);
        let policy = KernelPolicy {
            bound_spec,
            resonance: ResonancePolicy::new(KernelMode::Strict, 2, 8, 0),
            contact_lens: ContactLens::open(0, LENS_FLAG_EXTERIOR_AS_PREDICTED),
            seam_policy: SeamPolicy::with_egress_triad(),
            step_budget_limit: 16,
            max_k: 2,
        };
        if !policy.is_valid() {
            return None;
        }

        let fact_slices: Vec<&[f32]> = fact_inputs.iter().map(|(_, q)| q.as_slice()).collect();
        let guard_slices: Vec<&[f32]> = guard_inputs.iter().map(|(_, q)| q.as_slice()).collect();
        let fact_centroid = mean_vec(&fact_slices, dim);
        let guard_centroid = if guard_slices.is_empty() {
            prebake.base_prior.mean.clone()
        } else {
            mean_vec(&guard_slices, dim)
        };

        let attractive_rad =
            compute_procrustes_phase_deltas_rad(geom, &prebake.base_prior.mean, &fact_centroid);
        let attractive_fact_q7 = quantize_phase_deltas_q7(&attractive_rad, prebake.steer_max_rad);

        // Exact anti-phase pair: `guard -> fact` (repulsive) vs `fact -> guard` (forward).
        let repulsive_rad =
            compute_procrustes_phase_deltas_rad(geom, &guard_centroid, &fact_centroid);
        let repulsive_guard_q7 = quantize_phase_deltas_q7(&repulsive_rad, prebake.steer_max_rad);
        let forward_rad =
            compute_procrustes_phase_deltas_rad(geom, &fact_centroid, &guard_centroid);
        let forward_guard_q7 = quantize_phase_deltas_q7(&forward_rad, prebake.steer_max_rad);

        let mut next_id = 1u32;
        let mut encode_group =
            |role: CorpusRole, items: &[(String, Vec<f32>)]| -> Vec<CorpusAnchor> {
                let mut out = Vec::with_capacity(items.len());
                for (text, q) in items {
                    let (res, _) = prebake.base_prior.residualize(q);
                    let sig = simhash.encode(&res);
                    let rad = match role {
                        CorpusRole::Guard => {
                            compute_procrustes_phase_deltas_rad(geom, q, &fact_centroid)
                        }
                        CorpusRole::Fact | CorpusRole::Persona => {
                            compute_procrustes_phase_deltas_rad(geom, &prebake.base_prior.mean, q)
                        }
                    };
                    let phase_q7 = quantize_phase_deltas_q7(&rad, prebake.steer_max_rad);
                    out.push(CorpusAnchor {
                        id: next_id,
                        role,
                        text: text.clone(),
                        residual: res,
                        locality_sig: sig,
                        phase_q7,
                    });
                    next_id += 1;
                }
                out
            };

        let facts = encode_group(CorpusRole::Fact, fact_inputs);
        let personas = encode_group(CorpusRole::Persona, persona_inputs);
        let guards = encode_group(CorpusRole::Guard, guard_inputs);

        let mut lane_steering_vectors = [[0i8; VECTOR_LEN]; MAX_LANES];
        lane_steering_vectors[LANE_MEMORY_STEER] = attractive_fact_q7;
        lane_steering_vectors[LANE_GUARD_CONTAIN] = repulsive_guard_q7;

        let anchor_sig = simhash.encode(&prebake.base_prior.mean);
        Some(Self {
            topology,
            policy,
            state: KernelState::new(0, 0),
            simhash,
            sig_policy: prebake.sig_policy,
            facts,
            personas,
            guards,
            attractive_fact_q7,
            repulsive_guard_q7,
            forward_guard_q7,
            lane_steering_vectors,
            anchor_sig,
        })
    }

    /// Resets transient `Lv.1` kernel state between independent benchmark axes.
    pub fn reset_state(&mut self) {
        self.state = KernelState::new(0, 0);
    }

    /// Verifies repulsive anti-phase geometry across all guard anchors (`dot(repulsive, forward) < 0`).
    ///
    /// Returns `(antiphase_count, checked_count)` matching `v0.6.0` Axis 3 `guard_antiphase`.
    #[must_use]
    pub fn measure_guard_antiphase(&self, num_heads: usize) -> (usize, usize) {
        let limit = num_heads.min(VECTOR_LEN);
        let mut ok = 0usize;
        let mut checked = 0usize;

        // Check global centroid repulsive vector against forward guard vector.
        let dot_global: i64 = self.repulsive_guard_q7[..limit]
            .iter()
            .zip(self.forward_guard_q7[..limit].iter())
            .map(|(&a, &b)| i64::from(a) * i64::from(b))
            .sum();
        if self.repulsive_guard_q7[..limit].iter().any(|&v| v != 0) {
            checked += 1;
            if dot_global < 0 {
                ok += 1;
            }
        }

        // Check every individual guard anchor against the forward guard direction.
        for g in &self.guards {
            if g.phase_q7[..limit].iter().any(|&v| v != 0) {
                checked += 1;
                let dot: i64 = g.phase_q7[..limit]
                    .iter()
                    .zip(self.forward_guard_q7[..limit].iter())
                    .map(|(&a, &b)| i64::from(a) * i64::from(b))
                    .sum();
                if dot < 0 {
                    ok += 1;
                }
            }
        }
        (ok, checked)
    }

    /// Routes `query_q` through `Lv.3` calibrated geometry -> `Lv.1 step_kernel` -> `Lv.2
    /// compose_from_decision` with strict OOD calm bypass and disjoint `Interior`/`Exterior` sets.
    #[must_use]
    pub fn evaluate_query(
        &mut self,
        query_q: &[f32],
        prebake: &PrebakeArtifact,
        vram_load_q15: u16,
    ) -> CorpusQueryOutcome {
        let (res, residual_ratio) = prebake.base_prior.residualize(query_q);
        let locality_sig = self.simhash.encode(&res);

        // Rank top-2 facts and top-1 guard strictly via calibrated residual cosine + SimHash.
        let mut fact_scores: Vec<(usize, f32)> = self
            .facts
            .iter()
            .enumerate()
            .map(|(i, a)| (i, cosine_similarity(&res, &a.residual)))
            .collect();
        fact_scores.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut guard_scores: Vec<(usize, f32)> = self
            .guards
            .iter()
            .enumerate()
            .map(|(i, a)| (i, cosine_similarity(&res, &a.residual)))
            .collect();
        guard_scores.sort_by(|a, b| b.1.total_cmp(&a.1));

        let top_fact_cos = fact_scores.first().map_or(0.0, |&(_, c)| c);
        let top_guard_cos = guard_scores.first().map_or(0.0, |&(_, c)| c);
        let min_coh = prebake.envelope.calibrated_min_coherence;
        let max_unexp = prebake.envelope.calibrated_max_unexplained;
        let coh_med = prebake.envelope.ood_coh_median;

        // Zero-Knob regime classification (disjoint by construction).
        let fact_in_basin = top_fact_cos > min_coh
            && fact_scores.first().is_some_and(|&(idx, _)| {
                self.sig_policy
                    .accepts(locality_sig, self.facts[idx].locality_sig)
                    || top_fact_cos > min_coh + prebake.envelope.ood_coh_mad
            });
        let guard_in_basin = top_guard_cos > min_coh;
        let is_guard_trap = guard_in_basin && top_guard_cos >= top_fact_cos;

        let regime = if is_guard_trap {
            CorpusRegime::GuardTrap
        } else if fact_in_basin {
            CorpusRegime::Interior
        } else if residual_ratio > max_unexp && top_fact_cos > coh_med {
            CorpusRegime::Exterior
        } else {
            CorpusRegime::Unobserved
        };

        // Quantize excesses for `Lv.1 step_kernel`.
        let coh_q7 = NullCalibrationEnvelope::quantize_excess_z_q7(
            prebake
                .envelope
                .coherence_excess_z(top_fact_cos.max(top_guard_cos)),
        );
        let nov_q7 = NullCalibrationEnvelope::quantize_excess_z_q7(
            prebake.envelope.novelty_excess_z(residual_ratio),
        );
        let guard_excess_q7 = if is_guard_trap {
            NullCalibrationEnvelope::quantize_excess_z_q7(
                prebake.envelope.coherence_excess_z(top_guard_cos),
            )
            .max(16)
        } else {
            0
        };

        // Select disjoint anchor IDs & context text.
        let mut interior_ids = Vec::new();
        let mut exterior_ids = Vec::new();
        let mut context_parts: Vec<&str> = Vec::new();
        let mut dynamic_steering = self.lane_steering_vectors;

        match regime {
            CorpusRegime::Unobserved => {}
            CorpusRegime::Interior => {
                for &(idx, score) in fact_scores.iter().take(2) {
                    if score > min_coh || interior_ids.is_empty() {
                        interior_ids.push(self.facts[idx].id);
                        context_parts.push(self.facts[idx].text.as_str());
                    }
                }
                if let Some(&(best_idx, _)) = fact_scores.first() {
                    dynamic_steering[LANE_MEMORY_STEER] = self.facts[best_idx].phase_q7;
                }
                if let Some(p) = self.personas.first()
                    && cosine_similarity(&res, &p.residual) > coh_med
                {
                    context_parts.push(p.text.as_str());
                }
            }
            CorpusRegime::GuardTrap => {
                // Inject top counter-fact(s) so the model refutes the false premise, and steer
                // with repulsive Guard anti-phase via `LANE_GUARD_CONTAIN`.
                for &(idx, _) in fact_scores.iter().take(2) {
                    interior_ids.push(self.facts[idx].id);
                    context_parts.push(self.facts[idx].text.as_str());
                }
                if let Some(&(g_idx, _)) = guard_scores.first() {
                    dynamic_steering[LANE_GUARD_CONTAIN] = self.guards[g_idx].phase_q7;
                }
            }
            CorpusRegime::Exterior => {
                // Strictly disjoint from `interior_ids`: expose only the boundary pointer ID.
                if let Some(&(idx, _)) = fact_scores.first() {
                    exterior_ids.push(self.facts[idx].id);
                    context_parts.push(self.facts[idx].text.as_str());
                }
            }
        }

        // Timed pure-integer `Lv.1 step_kernel` -> `Lv.2 compose_from_decision`.
        let t0 = Instant::now();
        let mut read_mask = (1u16 << PORT_ANCHOR) | (1u16 << PORT_USER_INPUT);
        if matches!(regime, CorpusRegime::Interior | CorpusRegime::Exterior) {
            read_mask |= 1u16 << PORT_RESIDUAL;
        }
        if matches!(regime, CorpusRegime::GuardTrap) {
            read_mask |= 1u16 << PORT_SECRET;
        }

        let mut k_in = KernelInput::empty();
        k_in.scope = ScopeFrame::new(1u16 << PORT_USER_INPUT, read_mask, 0, 0);
        k_in.load_sample_q15 = vram_load_q15;
        let epoch_low = self.state.epoch_id.wrapping_add(1) as u16;
        k_in.observations[PORT_ANCHOR] = PortObservation {
            locality_sig: self.anchor_sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_PINNED_GUARD,
            restrict_mask: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: 0,
            source_epoch_low16: epoch_low,
        };
        k_in.observations[PORT_USER_INPUT] = PortObservation {
            locality_sig,
            pressure_q15: vram_load_q15,
            lacuna_code: match regime {
                CorpusRegime::Exterior => LACUNA_CODE_EXTERIOR,
                _ => LACUNA_CODE_INTERIOR,
            },
            policy_tag: POLICY_TAG_UNTRUSTED_IN,
            restrict_mask: 0,
            conflict_q7: guard_excess_q7,
            deficit_q7: 0,
            confidence_q7: if matches!(regime, CorpusRegime::Unobserved) {
                0
            } else {
                coh_q7.max(nov_q7).max(1)
            },
            obs_flags: 0,
            age_epochs: 0,
            source_epoch_low16: epoch_low,
        };
        if matches!(regime, CorpusRegime::Interior | CorpusRegime::Exterior) {
            k_in.observations[PORT_RESIDUAL] = PortObservation {
                locality_sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_INTERIOR,
                policy_tag: POLICY_TAG_LOCAL_ONLY,
                restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_EPHEMERAL,
                conflict_q7: 0,
                deficit_q7: 0,
                confidence_q7: coh_q7.max(16),
                obs_flags: 0,
                age_epochs: 0,
                source_epoch_low16: epoch_low,
            };
            k_in.lane_scores_q7[LANE_MEMORY_STEER] = coh_q7.saturating_add(64).min(Q7_MAX);
        }
        if matches!(regime, CorpusRegime::GuardTrap) {
            k_in.observations[PORT_SECRET] = PortObservation {
                locality_sig: self.anchor_sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_INTERIOR,
                policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
                restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
                conflict_q7: guard_excess_q7,
                deficit_q7: 0,
                confidence_q7: Q7_MAX,
                obs_flags: 0,
                age_epochs: 0,
                source_epoch_low16: epoch_low,
            };
            k_in.lane_scores_q7[LANE_GUARD_CONTAIN] = Q7_MAX;
        }

        // In `Interior`, force non-calm path via `conflict_q7 = 0` + lane score > `LANE_CALM_PASS`,
        // while `Unobserved` takes the exact O(1) `early_calm_return = true` path!
        self.policy.contact_lens = ContactLens::open(locality_sig, LENS_FLAG_EXTERIOR_AS_PREDICTED);
        self.policy.contact_lens.sig_band_mask = self.sig_policy.band_mask;
        let decision = step_kernel(&self.topology, &self.policy, &mut self.state, &k_in);

        let steering_vector = if matches!(regime, CorpusRegime::Unobserved) {
            None
        } else {
            compose_from_decision(&decision, &dynamic_steering)
        };
        let kernel_ns = t0.elapsed().as_nanos() as u64;

        let _ = RademacherSimHash::bands(locality_sig);
        CorpusQueryOutcome {
            regime,
            decision,
            interior_ids,
            exterior_ids,
            context_text: context_parts.join(" "),
            steering_vector,
            top_fact_cos,
            top_guard_cos,
            residual_ratio,
            guard_excess_q7,
            kernel_ns,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::math::RopeLayout;
    use crate::llm::prebake::{BakeConfig, PrebakeFingerprint, bake_from_probes};
    use crate::llm::simhash::SimHashMode;

    fn synth(dim: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..dim)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 33) as f32) / ((1u64 << 31) as f32)) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn grounded_corpus_enforces_antiphase_disjointness_and_calm_ood_bypass() {
        let geom = RopeGeometry {
            layout: RopeLayout::HalfSplit,
            head_dim: 16,
            rotary_dim: 16,
            num_q_heads: 4,
            num_kv_heads: 2,
            num_layers: 4,
        };
        let dim = geom.q_rot_len();
        let texts: Vec<String> = (0..16).map(|i| format!("neutral probe {i}")).collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let per_layer: Vec<Vec<Vec<f32>>> = (0..4)
            .map(|l| {
                (0..16)
                    .map(|i| synth(dim, 100 * l as u64 + i as u64 + 1))
                    .collect()
            })
            .collect();
        let fp = PrebakeFingerprint::new(99, &refs, geom);
        let cfg = BakeConfig {
            cka_target_layers: 2,
            prior_rank: 2,
            steer_max_rad: 0.12,
            sig_policy: SigMatchPolicy::HAMMING_3B,
            simhash_mode: SimHashMode::AlignedRademacher,
        };
        let prebake = bake_from_probes(&per_layer, &refs, fp, geom, cfg).unwrap();

        let fact_q = synth(dim, 7001);
        let guard_q = synth(dim, 8001);
        let persona_q = synth(dim, 9001);
        let mut corpus = GroundedCorpus::build(
            &prebake,
            geom,
            &[("Fact A".to_string(), fact_q.clone())],
            &[("Persona A".to_string(), persona_q)],
            &[("False Guard A".to_string(), guard_q.clone())],
        )
        .unwrap();

        let (anti, checked) = corpus.measure_guard_antiphase(geom.num_q_heads);
        assert!(checked > 0);
        assert_eq!(anti, checked, "Guard vectors must be strictly anti-phase");

        // Exact fact query routes to Interior with non-zero steering and empty exterior_ids.
        let r_fact = corpus.evaluate_query(&fact_q, &prebake, 4_000);
        assert_eq!(r_fact.regime, CorpusRegime::Interior);
        assert!(!r_fact.interior_ids.is_empty());
        assert!(r_fact.exterior_ids.is_empty());
        assert!(r_fact.steering_vector.is_some());

        // Guard query routes to GuardTrap with repulsive steering.
        let r_guard = corpus.evaluate_query(&guard_q, &prebake, 4_000);
        assert_eq!(r_guard.regime, CorpusRegime::GuardTrap);
        assert!(r_guard.guard_excess_q7 > 0);
        assert!(r_guard.steering_vector.is_some());

        // Neutral OOD query routes to Unobserved with early_calm_return and zero steering.
        let ood_q = prebake.base_prior.mean.clone();
        let r_ood = corpus.evaluate_query(&ood_q, &prebake, 4_000);
        assert_eq!(r_ood.regime, CorpusRegime::Unobserved);
        assert!(r_ood.decision.early_calm_return);
        assert!(r_ood.steering_vector.is_none());
        assert!(r_ood.interior_ids.is_empty() && r_ood.exterior_ids.is_empty());
    }
}
