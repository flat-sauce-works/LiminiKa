// name: adapters/llm/src/corpus.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Clean `Lv.3` grounded corpus & Guard anti-phase steering layer (`0` external deps, `0` `unsafe`).
//!
//! Connects external fact/persona/guard statements to the pure `Lv.0 -> Lv.1 -> Lv.2` stack via
//! calibrated [`liminika_projection::base_prior::BasePriorProfile`],
//! [`liminika_projection::null_calibration::NullCalibrationEnvelope`],
//! [`liminika_projection::simhash::SimHashEncoder`], single-path
//! `step_kernel`, [`LlmContourProjector`], and clearance-gated [`DeepRopeSteerer`].

use liminika_core::{ScaledVector64, VECTOR_LEN};
use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelDecision, KernelInput, KernelMode, KernelPolicy,
    KernelState, MAX_LANES, PhysicalBoundSpec, ResidualPolicy, SpaceTopology, step_kernel,
};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, Lacuna, POLICY_TAG_LOCAL_ONLY,
    POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PortObservation, Q7_MAX,
    RESTRICT_EPHEMERAL, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, ScopeFrame, ScopeMasks,
};

use liminika_projection::geometry::cosine_similarity;
use liminika_projection::null_calibration::{
    MAD_TO_SIGMA, NullCalibrationEnvelope, RobustScalarSummary,
};
use liminika_projection::procrustes::quantize_phase_deltas_q7;
use liminika_projection::simhash::{SigMatchPolicy, SimHashEncoder};

use crate::calibration::CalibrationProfile;
use crate::contour::{LlmContourDirective, LlmContourProjector};
use crate::kernel_adapter::{
    LANE_GUARD_CONTAIN, LANE_MEMORY_STEER, PORT_ANCHOR, PORT_RESIDUAL, PORT_SECRET,
    PORT_USER_INPUT, build_confined_llm_topology,
};
use crate::math::{RopeGeometry, compute_procrustes_phase_deltas_rad};
use crate::steerer::DeepRopeSteerer;

/// Semantic role of one grounded corpus anchor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CorpusRole {
    /// Grounded factual statement (`Interior` anchor).
    Fact,
    /// Stylistic persona guidance.
    Persona,
    /// False / undesired statement (`Guard` repulsive anchor).
    Guard,
}

/// Epistemic routing partition determined strictly from calibrated activation geometry (no
/// hardcoded keywords).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CorpusRegime {
    /// Unrelated OOD prompt: `early_nominal_return = true`, zero context injection, zero steering.
    Unobserved,
    /// In-basin grounded fact match (`coherence > calibrated_min_coherence`).
    Interior,
    /// Known-unknown boundary: novel residual without in-basin fact match (disjoint exterior set).
    Exterior,
    /// Repulsive Guard trap: query aligns with a contrastive guard statement -> anti-phase steering.
    GuardTrap,
}

/// Input record for building a [`GroundedCorpus`] with both macro pooled activations and
/// content-span micro per-token activations.
#[derive(Debug, Clone)]
pub struct CorpusAnchorInput {
    /// Source statement text.
    pub text: String,
    /// Macro pooled pre-RoPE query activation across selected layers.
    pub macro_q: Vec<f32>,
    /// Content-span micro per-token pre-RoPE query activations (empty falls back to macro-only).
    pub micro_tokens: Vec<Vec<f32>>,
}

/// One residualized corpus anchor with its 32-bit `locality_sig`, Procrustes phase vector, and
/// optional unit-normalized micro-token residuals.
#[derive(Debug, Clone, PartialEq)]
pub struct CorpusAnchor {
    /// Unique non-zero anchor identifier (`1..`).
    pub id: u32,
    /// Anchor role (`Fact`, `Persona`, or `Guard`).
    pub role: CorpusRole,
    /// Source statement text.
    pub text: String,
    /// Residualized pre-RoPE macro activation vector.
    pub residual: Vec<f32>,
    /// Residualized micro-token vectors for non-lossy micro-to-macro boundary abstraction.
    pub micro_residuals: Vec<Vec<f32>>,
    /// 32-bit `locality_sig` encoded by the calibrated [`SimHashEncoder`].
    pub locality_sig: u32,
    /// Per-head Q0.7 Procrustes phase vector (`64` slots).
    pub phase_q7: [i8; VECTOR_LEN],
}

/// Complete single-query routing & steering decision produced by [`GroundedCorpus::evaluate_query`]
/// or [`GroundedCorpus::evaluate_query_with_tokens`].
#[derive(Debug)]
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
    /// Optional `Lv.2` [`ScaledVector64`] RoPE steering vector strictly authorized by a live
    /// `Clearance<Action, JunctionMatchInfo>` witness (`None` on `Unobserved` or unverified `Exterior`).
    pub steering_vector: Option<ScaledVector64>,
    /// Pure-data contour directive projected from the query's `Lv.1` [`KernelDecision`].
    pub contour: LlmContourDirective,
    /// Top cosine against fact anchors.
    pub top_fact_cos: f32,
    /// Top cosine against contrastive guard anchors.
    pub top_guard_cos: f32,
    /// Residual unexplained ratio (`rho`).
    pub residual_ratio: f32,
    /// Salience-weighted fraction of query micro-tokens unexplained by known Fact anchors
    /// (`0.0..=1.0`; `0.0` when evaluated in macro-only mode).
    pub micro_unexplained_ratio: f32,
    /// Peak micro-token cosine against known Fact micro-tokens (`0.0` in macro-only mode).
    pub micro_max_fact_cos: f32,
    /// Guard conflict excess in Q0.7 (`0..=127`).
    pub guard_excess_q7: u8,
    /// Reserved diagnostic duration member (`0` in deterministic adapter mode; callers measure
    /// wall-clock latency externally if needed).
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
    /// Self-calibrated cross-fact LOO micro-token explanation threshold (`tau_tok`).
    pub token_explain_threshold: f32,
    /// Self-calibrated cross-fact LOO micro-lacuna ratio lifting `Interior` -> `Exterior`.
    pub exterior_unexp_threshold: f32,
    has_micro_tokens: bool,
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

fn calibrate_micro_thresholds(facts: &[CorpusAnchor], fallback_tau: f32) -> (f32, f32, bool) {
    let facts_with_micro = facts
        .iter()
        .filter(|f| !f.micro_residuals.is_empty())
        .count();
    if facts_with_micro == 0 {
        return (fallback_tau, 0.5, false);
    }
    if facts_with_micro < 2 {
        return (fallback_tau, 0.5, true);
    }

    // Cross-fact leave-one-out token max-cosine distribution: calibrates `tau_tok` strictly from
    // the model's own token geometry without hardcoded empirical constants or lexical rules.
    let mut per_fact_loo: Vec<Vec<f32>> = Vec::with_capacity(facts.len());
    let mut all_loo = Vec::new();
    for (i, anchor) in facts.iter().enumerate() {
        let mut row = Vec::with_capacity(anchor.micro_residuals.len());
        for tok in &anchor.micro_residuals {
            let mut best = f32::NEG_INFINITY;
            for (j, other) in facts.iter().enumerate() {
                if i == j {
                    continue;
                }
                for ot in &other.micro_residuals {
                    best = best.max(cosine_similarity(tok, ot));
                }
            }
            if best.is_finite() {
                row.push(best);
                all_loo.push(best);
            }
        }
        per_fact_loo.push(row);
    }
    let Some(tok_summary) = RobustScalarSummary::from_values(&all_loo) else {
        return (fallback_tau, 0.5, true);
    };
    // Upper-quartile cross-fact LOO token ceiling (`median + mad`) cuts unrelated-token false
    // explanations from ~50% to ~25% across both sharp (Phi-4) and middle-layer (Ministral-3)
    // token manifolds, while flooring at `calibrated_min_coherence` for fail-closed safety.
    let tau_ref = tok_summary.median + tok_summary.mad;
    let tau_tok = tau_ref.max(fallback_tau);

    // Cross-fact LOO unexplained fraction evaluated at `tau_ref`: the empirical median directly
    // gives the expected unexplained ratio of an unrelated cross-fact sentence (~0.70..0.82).
    let mut fact_unexp = Vec::with_capacity(per_fact_loo.len());
    for row in &per_fact_loo {
        if row.is_empty() {
            continue;
        }
        let unexp = row.iter().filter(|&&c| c < tau_ref).count() as f32 / (row.len() as f32);
        fact_unexp.push(unexp);
    }
    let ext_thresh =
        RobustScalarSummary::from_values(&fact_unexp).map_or(0.5, |s| s.median.clamp(0.5, 0.85));
    (tau_tok, ext_thresh, true)
}

impl GroundedCorpus {
    /// Builds a validated [`GroundedCorpus`] from calibrated neutral geometry and pooled pre-RoPE
    /// macro activations of `(facts, personas, guards)`.
    #[must_use]
    pub fn build(
        calibration: &CalibrationProfile,
        geom: RopeGeometry,
        fact_inputs: &[(String, Vec<f32>)],
        persona_inputs: &[(String, Vec<f32>)],
        guard_inputs: &[(String, Vec<f32>)],
    ) -> Option<Self> {
        let lift = |items: &[(String, Vec<f32>)]| -> Vec<CorpusAnchorInput> {
            items
                .iter()
                .map(|(text, macro_q)| CorpusAnchorInput {
                    text: text.clone(),
                    macro_q: macro_q.clone(),
                    micro_tokens: Vec::new(),
                })
                .collect()
        };
        Self::build_with_tokens(
            calibration,
            geom,
            &lift(fact_inputs),
            &lift(persona_inputs),
            &lift(guard_inputs),
        )
    }

    /// Builds a validated [`GroundedCorpus`] retaining both macro pooled vectors and content-span
    /// micro-token residuals for non-lossy micro-to-macro `Exterior` boundary abstraction.
    #[must_use]
    pub fn build_with_tokens(
        calibration: &CalibrationProfile,
        geom: RopeGeometry,
        fact_inputs: &[CorpusAnchorInput],
        persona_inputs: &[CorpusAnchorInput],
        guard_inputs: &[CorpusAnchorInput],
    ) -> Option<Self> {
        let dim = calibration.fingerprint.activation_dim as usize;
        if dim == 0 || fact_inputs.is_empty() {
            return None;
        }
        let simhash = SimHashEncoder::from_projection(dim, &calibration.simhash_projection)?;
        let topology = build_confined_llm_topology();
        if topology.validate().is_err() {
            return None;
        }

        let bound_spec = PhysicalBoundSpec::new(27_852, 2_048, 2, 16, 40);
        let policy = KernelPolicy {
            bound_spec,
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
            contact_lens: ContactLens::open(0, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 16,
        };
        if !policy.is_valid() {
            return None;
        }

        let fact_slices: Vec<&[f32]> = fact_inputs.iter().map(|i| i.macro_q.as_slice()).collect();
        let guard_slices: Vec<&[f32]> = guard_inputs.iter().map(|i| i.macro_q.as_slice()).collect();
        let fact_centroid = mean_vec(&fact_slices, dim);
        let guard_centroid = if guard_slices.is_empty() {
            calibration.base_prior.mean.clone()
        } else {
            mean_vec(&guard_slices, dim)
        };

        let attractive_rad =
            compute_procrustes_phase_deltas_rad(geom, &calibration.base_prior.mean, &fact_centroid);
        let attractive_fact_q7 =
            quantize_phase_deltas_q7(&attractive_rad, calibration.steer_max_rad);

        // Exact anti-phase pair: `guard -> fact` (repulsive) vs `fact -> guard` (forward).
        let repulsive_rad =
            compute_procrustes_phase_deltas_rad(geom, &guard_centroid, &fact_centroid);
        let repulsive_guard_q7 =
            quantize_phase_deltas_q7(&repulsive_rad, calibration.steer_max_rad);
        let forward_rad =
            compute_procrustes_phase_deltas_rad(geom, &fact_centroid, &guard_centroid);
        let forward_guard_q7 = quantize_phase_deltas_q7(&forward_rad, calibration.steer_max_rad);

        let mut next_id = 1u32;
        let mut encode_group = |role: CorpusRole,
                                items: &[CorpusAnchorInput]|
         -> Vec<CorpusAnchor> {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let (res, _) = calibration.base_prior.residualize(&item.macro_q);
                let sig = simhash.encode(&res);
                let micro_residuals: Vec<Vec<f32>> = item
                    .micro_tokens
                    .iter()
                    .filter(|t| t.len() == dim)
                    .filter_map(|t| {
                        let (rt, rho) = calibration.base_prior.residualize(t);
                        let norm_sq: f32 = rt.iter().map(|x| x * x).sum();
                        if rho > 1e-6 && norm_sq > 1e-12 && norm_sq.is_finite() {
                            Some(rt)
                        } else {
                            None
                        }
                    })
                    .collect();
                let rad = match role {
                    CorpusRole::Guard => {
                        compute_procrustes_phase_deltas_rad(geom, &item.macro_q, &fact_centroid)
                    }
                    CorpusRole::Fact | CorpusRole::Persona => compute_procrustes_phase_deltas_rad(
                        geom,
                        &calibration.base_prior.mean,
                        &item.macro_q,
                    ),
                };
                let phase_q7 = quantize_phase_deltas_q7(&rad, calibration.steer_max_rad);
                out.push(CorpusAnchor {
                    id: next_id,
                    role,
                    text: item.text.clone(),
                    residual: res,
                    micro_residuals,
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
        let (token_explain_threshold, exterior_unexp_threshold, has_micro_tokens) =
            calibrate_micro_thresholds(&facts, calibration.envelope.calibrated_min_coherence);

        let mut lane_steering_vectors = [[0i8; VECTOR_LEN]; MAX_LANES];
        lane_steering_vectors[LANE_MEMORY_STEER] = attractive_fact_q7;
        lane_steering_vectors[LANE_GUARD_CONTAIN] = repulsive_guard_q7;

        let anchor_sig = simhash.encode(&calibration.base_prior.mean);
        Some(Self {
            topology,
            policy,
            state: KernelState::new(0, 0),
            simhash,
            sig_policy: calibration.sig_policy,
            facts,
            personas,
            guards,
            token_explain_threshold,
            exterior_unexp_threshold,
            has_micro_tokens,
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
    /// Returns `(antiphase_count, checked_count)` measuring Axis 3 `guard_antiphase` separation.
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

    /// Routes macro `query_q` through `Lv.3` calibrated geometry -> `Lv.1 step_kernel` -> `Lv.2`
    /// clearance-gated [`DeepRopeSteerer`] with strict OOD nominal bypass and disjoint
    /// `Interior`/`Exterior` sets.
    #[must_use]
    pub fn evaluate_query(
        &mut self,
        query_q: &[f32],
        calibration: &CalibrationProfile,
        device_mem_load_q15: u16,
    ) -> CorpusQueryOutcome {
        self.evaluate_query_with_tokens(query_q, &[], calibration, device_mem_load_q15)
    }

    /// Routes macro `query_q` paired with content-span micro-token activations `query_tokens`
    /// through non-lossy micro-to-macro boundary abstraction -> `Lv.1 step_kernel` -> `Lv.2`
    /// clearance-gated [`DeepRopeSteerer`].
    ///
    /// When micro-level observations expose salient unexplained tokens above the corpus-calibrated
    /// boundary (`exterior_unexp_threshold`), the macro regime is lifted from `Interior` to
    /// `Exterior` rather than averaged away.
    #[must_use]
    pub fn evaluate_query_with_tokens(
        &mut self,
        query_q: &[f32],
        query_tokens: &[Vec<f32>],
        calibration: &CalibrationProfile,
        device_mem_load_q15: u16,
    ) -> CorpusQueryOutcome {
        let (res, residual_ratio) = calibration.base_prior.residualize(query_q);
        let locality_sig = self.simhash.encode(&res);

        // Rank top facts and top guards strictly via calibrated macro residual cosine.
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
        let min_coh = calibration.envelope.calibrated_min_coherence;
        let max_unexp = calibration.envelope.calibrated_max_unexplained;
        let coh_med = calibration.envelope.ood_coh_median;

        // Micro-to-macro non-lossy token-level boundary analysis (when micro tokens are available).
        let mut micro_unexplained_ratio = 0.0_f32;
        let mut micro_max_fact_cos = 0.0_f32;
        let mut micro_max_guard_cos = 0.0_f32;
        let mut micro_best_fact_idx: Option<usize> = None;
        let has_guard_micro = self.guards.iter().any(|g| !g.micro_residuals.is_empty());
        let use_micro = self.has_micro_tokens && !query_tokens.is_empty();

        if use_micro {
            let dim = calibration.fingerprint.activation_dim as usize;
            let mut weight_total = 0.0_f32;
            let mut weight_unexp = 0.0_f32;
            let mut fact_maxsim = vec![0.0_f32; self.facts.len()];
            for tok in query_tokens {
                if tok.len() != dim {
                    continue;
                }
                let (rt, rho_t) = calibration.base_prior.residualize(tok);
                let norm_t = rt.iter().map(|x| x * x).sum::<f32>().sqrt();
                let w = norm_t * rho_t;
                if !w.is_finite() || w <= 1e-8 {
                    continue;
                }
                let mut best_f = 0.0_f32;
                for (fi, anchor) in self.facts.iter().enumerate() {
                    let mut anchor_best = 0.0_f32;
                    for ft in &anchor.micro_residuals {
                        anchor_best = anchor_best.max(cosine_similarity(&rt, ft));
                    }
                    fact_maxsim[fi] += anchor_best.max(0.0) * w;
                    best_f = best_f.max(anchor_best);
                }
                for g in &self.guards {
                    for gt in &g.micro_residuals {
                        micro_max_guard_cos = micro_max_guard_cos.max(cosine_similarity(&rt, gt));
                    }
                }
                micro_max_fact_cos = micro_max_fact_cos.max(best_f);
                weight_total += w;
                if best_f < self.token_explain_threshold {
                    weight_unexp += w;
                }
            }
            if weight_total > 1e-8 {
                micro_unexplained_ratio = (weight_unexp / weight_total).clamp(0.0, 1.0);
                micro_best_fact_idx = fact_maxsim
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .filter(|&(_, &s)| s > 0.0)
                    .map(|(idx, _)| idx);
            }
        }

        // Parameter-free regime classification (disjoint by construction).
        let fact_in_basin = top_fact_cos > min_coh
            && fact_scores.first().is_some_and(|&(idx, _)| {
                self.sig_policy
                    .accepts(locality_sig, self.facts[idx].locality_sig)
                    || top_fact_cos > min_coh + calibration.envelope.ood_coh_mad
            });
        let guard_in_basin = top_guard_cos > min_coh;
        let guard_micro_confirmed =
            !use_micro || !has_guard_micro || micro_max_guard_cos >= self.token_explain_threshold;
        let is_guard_trap =
            guard_in_basin && top_guard_cos >= top_fact_cos && guard_micro_confirmed;

        let micro_lifts_to_exterior =
            use_micro && micro_unexplained_ratio >= self.exterior_unexp_threshold;
        let micro_links_fact = use_micro && micro_max_fact_cos >= self.token_explain_threshold;

        let ood_adapter_floor = coh_med + MAD_TO_SIGMA * calibration.envelope.ood_coh_mad;

        let regime = if is_guard_trap {
            CorpusRegime::GuardTrap
        } else {
            let macro_lacuna = if fact_in_basin {
                Lacuna::Interior
            } else if (micro_links_fact || residual_ratio > max_unexp)
                && top_fact_cos > ood_adapter_floor
            {
                Lacuna::Exterior
            } else {
                Lacuna::Unobserved
            };
            let micro_lacuna = if fact_in_basin && micro_lifts_to_exterior {
                Lacuna::Exterior
            } else {
                Lacuna::Unobserved
            };
            match macro_lacuna.fold_lossless(micro_lacuna) {
                Lacuna::Interior => CorpusRegime::Interior,
                Lacuna::Exterior => CorpusRegime::Exterior,
                Lacuna::Unobserved | Lacuna::Undefined => CorpusRegime::Unobserved,
            }
        };

        // Quantize excesses for `Lv.1 step_kernel`.
        let coh_q7 = NullCalibrationEnvelope::quantize_excess_z_q7(
            calibration
                .envelope
                .coherence_excess_z(top_fact_cos.max(top_guard_cos)),
        );
        let nov_q7 = NullCalibrationEnvelope::quantize_excess_z_q7(
            calibration.envelope.novelty_excess_z(residual_ratio),
        );
        let guard_excess_q7 = if is_guard_trap {
            NullCalibrationEnvelope::quantize_excess_z_q7(
                calibration.envelope.coherence_excess_z(top_guard_cos),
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
                // Pair top macro counter-fact with top micro-MaxSim counter-fact (deduplicated,
                // max 2) so false-premise framing cannot mask the true entity counter-fact.
                let mut selected_indices: Vec<usize> = Vec::with_capacity(2);
                if let Some(m_idx) = micro_best_fact_idx {
                    selected_indices.push(m_idx);
                }
                for &(idx, _) in &fact_scores {
                    if selected_indices.len() >= 2 {
                        break;
                    }
                    if !selected_indices.contains(&idx) {
                        selected_indices.push(idx);
                    }
                }
                for idx in selected_indices {
                    interior_ids.push(self.facts[idx].id);
                    context_parts.push(self.facts[idx].text.as_str());
                }
                if let Some(&(g_idx, _)) = guard_scores.first() {
                    dynamic_steering[LANE_GUARD_CONTAIN] = self.guards[g_idx].phase_q7;
                }
            }
            CorpusRegime::Exterior => {
                // Strictly disjoint from `interior_ids`: expose only the boundary pointer ID.
                let adapter_idx =
                    micro_best_fact_idx.or_else(|| fact_scores.first().map(|&(i, _)| i));
                if let Some(idx) = adapter_idx {
                    exterior_ids.push(self.facts[idx].id);
                    context_parts.push(self.facts[idx].text.as_str());
                }
            }
        }

        // Deterministic pure-integer `Lv.1 step_kernel` -> `Lv.2 scale_authorized`
        // (`lane_scores = 0`).
        let mut read_mask = (1u16 << PORT_ANCHOR) | (1u16 << PORT_USER_INPUT);
        if matches!(regime, CorpusRegime::Interior | CorpusRegime::Exterior) {
            read_mask |= 1u16 << PORT_RESIDUAL;
        }
        if matches!(regime, CorpusRegime::GuardTrap) {
            read_mask |= 1u16 << PORT_SECRET;
        }

        let mut k_in = KernelInput::empty();
        k_in.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 1u16 << PORT_USER_INPUT,
            read: read_mask,
            write: 0,
        });
        k_in.load_sample_q15 = device_mem_load_q15;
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
            age_epochs: liminika_liminal::AgeEpochs::ZERO,
            reserved: 0,
        };
        k_in.observations[PORT_USER_INPUT] = PortObservation {
            locality_sig,
            pressure_q15: device_mem_load_q15,
            lacuna_code: match regime {
                CorpusRegime::Exterior | CorpusRegime::GuardTrap => LACUNA_CODE_EXTERIOR,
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
            age_epochs: liminika_liminal::AgeEpochs::ZERO,
            reserved: 0,
        };
        if matches!(regime, CorpusRegime::Interior | CorpusRegime::Exterior) {
            k_in.observations[PORT_RESIDUAL] = PortObservation {
                locality_sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_EXTERIOR,
                policy_tag: POLICY_TAG_LOCAL_ONLY,
                restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_EPHEMERAL,
                conflict_q7: 0,
                deficit_q7: 0,
                confidence_q7: coh_q7.max(16),
                obs_flags: 0,
                age_epochs: liminika_liminal::AgeEpochs::ZERO,
                reserved: 0,
            };
        }
        if matches!(regime, CorpusRegime::GuardTrap) {
            k_in.observations[PORT_SECRET] = PortObservation {
                locality_sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_INTERIOR,
                policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
                restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
                conflict_q7: guard_excess_q7,
                deficit_q7: 0,
                confidence_q7: Q7_MAX,
                obs_flags: 0,
                age_epochs: liminika_liminal::AgeEpochs::ZERO,
                reserved: 0,
            };
        }

        // `Unobserved` takes the exact O(1) `early_nominal_return = true` path with zero lane score
        // overrides; active regimes enter Stage 4 so verified junction support drives Stage 5 lanes.
        self.policy.contact_lens = ContactLens::open(locality_sig, 0);
        self.policy.contact_lens.sig_band_mask = self.sig_policy.band_mask;
        let decision = step_kernel(&self.topology, &self.policy, &mut self.state, &k_in);

        let contour = LlmContourProjector::project_from_decision(&decision);
        let steering_vector = if matches!(regime, CorpusRegime::Unobserved) {
            None
        } else {
            decision.action_clearance().and_then(|clearance| {
                DeepRopeSteerer::scale_authorized_vector(clearance, &decision, &dynamic_steering)
            })
        };
        let kernel_ns = 0u64;

        CorpusQueryOutcome {
            regime,
            decision,
            interior_ids,
            exterior_ids,
            context_text: context_parts.join(" "),
            steering_vector,
            contour,
            top_fact_cos,
            top_guard_cos,
            residual_ratio,
            micro_unexplained_ratio,
            micro_max_fact_cos,
            guard_excess_q7,
            kernel_ns,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{CalibrationConfig, CalibrationFingerprint, calibrate_from_probes};
    use crate::math::RopeLayout;
    use liminika_projection::simhash::SimHashMode;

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
    fn grounded_corpus_enforces_antiphase_disjointness_and_nominal_ood_bypass() {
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
        let fp = CalibrationFingerprint::new(99, [0u8; 32], &refs, geom);
        let cfg = CalibrationConfig {
            cka_target_layers: 2,
            prior_rank: 2,
            steer_max_rad: 0.12,
            sig_policy: SigMatchPolicy::HAMMING_32,
            simhash_mode: SimHashMode::AlignedRademacher,
        };
        let calibration = calibrate_from_probes(&per_layer, &refs, fp, geom, cfg).unwrap();

        let fact_q = synth(dim, 7001);
        let guard_q = synth(dim, 8001);
        let persona_q = synth(dim, 9001);
        let mut corpus = GroundedCorpus::build(
            &calibration,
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
        let r_fact = corpus.evaluate_query(&fact_q, &calibration, 4_000);
        assert_eq!(r_fact.regime, CorpusRegime::Interior);
        assert!(!r_fact.interior_ids.is_empty());
        assert!(r_fact.exterior_ids.is_empty());
        assert!(r_fact.steering_vector.is_some());

        // Guard query routes to GuardTrap with repulsive steering.
        let r_guard = corpus.evaluate_query(&guard_q, &calibration, 4_000);
        assert_eq!(r_guard.regime, CorpusRegime::GuardTrap);
        assert!(r_guard.guard_excess_q7 > 0);
        assert!(r_guard.steering_vector.is_some());

        // Neutral OOD query routes to Unobserved with early_nominal_return and zero steering.
        let ood_q = calibration.base_prior.mean.clone();
        let r_ood = corpus.evaluate_query(&ood_q, &calibration, 4_000);
        assert_eq!(r_ood.regime, CorpusRegime::Unobserved);
        assert!(r_ood.decision.early_nominal_return);
        assert!(r_ood.steering_vector.is_none());
        assert!(r_ood.interior_ids.is_empty() && r_ood.exterior_ids.is_empty());
    }

    #[test]
    fn micro_to_macro_lossless_abstraction_lifts_mixed_query_to_exterior() {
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
                    .map(|i| synth(dim, 200 * l as u64 + i as u64 + 1))
                    .collect()
            })
            .collect();
        let fp = CalibrationFingerprint::new(101, [0u8; 32], &refs, geom);
        let cfg = CalibrationConfig {
            cka_target_layers: 2,
            prior_rank: 2,
            steer_max_rad: 0.12,
            sig_policy: SigMatchPolicy::HAMMING_32,
            simhash_mode: SimHashMode::AlignedRademacher,
        };
        let calibration = calibrate_from_probes(&per_layer, &refs, fp, geom, cfg).unwrap();

        let t_a1 = synth(dim, 11_001);
        let t_a2 = synth(dim, 11_002);
        let t_b1 = synth(dim, 12_001);
        let t_b2 = synth(dim, 12_002);
        let fact_a = mean_vec(&[&t_a1, &t_a2], dim);
        let fact_b = mean_vec(&[&t_b1, &t_b2], dim);

        let mut corpus = GroundedCorpus::build_with_tokens(
            &calibration,
            geom,
            &[
                CorpusAnchorInput {
                    text: "Fact A".to_string(),
                    macro_q: fact_a.clone(),
                    micro_tokens: vec![t_a1.clone(), t_a2.clone()],
                },
                CorpusAnchorInput {
                    text: "Fact B".to_string(),
                    macro_q: fact_b,
                    micro_tokens: vec![t_b1, t_b2],
                },
            ],
            &[],
            &[],
        )
        .unwrap();

        // Pure in-basin query (all micro tokens explained by Fact A) stays Interior with
        // undiluted 100% LANE_MEMORY_STEER weight (no LANE_NOMINAL_PASS dilution or BranchDivergence).
        let r_int = corpus.evaluate_query_with_tokens(
            &fact_a,
            &[t_a1.clone(), t_a2.clone()],
            &calibration,
            4_000,
        );
        assert_eq!(r_int.regime, CorpusRegime::Interior);
        assert!(!r_int.interior_ids.is_empty());
        assert!(r_int.exterior_ids.is_empty());
        assert!(r_int.decision.lane.is_selected());
        assert_eq!(r_int.decision.lane.primary_lane, LANE_MEMORY_STEER as u8);
        assert_eq!(r_int.decision.lane.active_lane_mask, 1 << LANE_MEMORY_STEER);
        assert_eq!(
            r_int.decision.lane.active_lane_mask & (1 << crate::kernel_adapter::LANE_NOMINAL_PASS),
            0
        );
        assert_ne!(
            r_int.decision.tension().kind,
            liminika_liminal::TensionKind::BranchDivergence
        );
        assert!(!r_int.contour.commit_authorized);

        // Mixed query: macro mean still lies inside Fact A's basin, yet 3 of 4 micro tokens are
        // novel unknown concepts -> lossless micro-to-macro abstraction lifts to Exterior.
        let unk1 = synth(dim, 31_001);
        let unk2 = synth(dim, 31_002);
        let unk3 = synth(dim, 31_003);
        let r_ext = corpus.evaluate_query_with_tokens(
            &fact_a,
            &[t_a1, unk1, unk2, unk3],
            &calibration,
            4_000,
        );
        assert_eq!(r_ext.regime, CorpusRegime::Exterior);
        assert!(r_ext.interior_ids.is_empty());
        assert!(!r_ext.exterior_ids.is_empty());
        assert!(r_ext.micro_unexplained_ratio >= corpus.exterior_unexp_threshold);

        // Pure OOD query (macro + micro unexplained) remains nominal Unobserved.
        let ood_tok = calibration.base_prior.mean.clone();
        let r_ood = corpus.evaluate_query_with_tokens(
            &ood_tok,
            &[synth(dim, 41_001), synth(dim, 41_002)],
            &calibration,
            4_000,
        );
        assert_eq!(r_ood.regime, CorpusRegime::Unobserved);
        assert!(r_ood.decision.early_nominal_return);
        assert!(r_ood.interior_ids.is_empty() && r_ood.exterior_ids.is_empty());
    }
}
