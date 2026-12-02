// name: src/adapter/src/llm/stratum/workers.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Feature-level and perspective-hubness recall strata (`LocalFeatureWorkerStratum`,
//! `HeadAngleWorkerStratum`, and `PerspectiveHubnessStratum`).

use super::{RecallStratum, StratumContext, StratumDirective, StratumSignal};
use crate::{
    AttractorBoundaryPerspective, AttractorPerspectiveContext, AttractorRole, TextAttractorCorpus,
};

/// Finite-sample shrinkage factor `sqrt(S / (S + 2))` attenuating noisy LOO viewing-angle
/// contrast boosts on very short queries (`S == 0` leaves single-vector callers unshrunk).
#[inline]
fn short_query_contrast_shrinkage(query_seq_len: usize) -> f32 {
    if query_seq_len == 0 {
        1.0
    } else {
        let s = query_seq_len as f32;
        (s / (s + 2.0)).sqrt()
    }
}

/// Parameters for [`apply_loo_top_k_contrast_on_indices`].
struct LooContrastParams<'a> {
    indices: &'a [usize],
    num_axes: usize,
    top_k: usize,
    gain: f32,
    multiply_weight: bool,
    weight_min: f32,
    weight_max: f32,
}

/// Applies leave-one-out top-k viewing-angle contrast across a subset of corpus `indices`
/// to eliminate `1/N` self-dilution bias across differently sized role populations.
fn apply_loo_top_k_contrast_on_indices(
    cos_matrix: &[Vec<f32>],
    params: LooContrastParams<'_>,
    signal: &mut StratumSignal,
) {
    let LooContrastParams {
        indices,
        num_axes,
        top_k,
        gain,
        multiply_weight,
        weight_min,
        weight_max,
    } = params;
    let n_sub = indices.len();
    if n_sub <= 1 || num_axes == 0 || top_k == 0 {
        return;
    }
    let mut axis_sum = vec![0.0_f32; num_axes];
    for &i in indices {
        for (a, &val) in cos_matrix[i].iter().enumerate().take(num_axes) {
            axis_sum[a] += val;
        }
    }
    let denom = (n_sub - 1) as f32;
    let k = top_k.min(num_axes);
    for &i in indices {
        let row = &cos_matrix[i];
        let mut diffs: Vec<f32> = (0..num_axes)
            .map(|a| {
                let loo_mean = (axis_sum[a] - row[a]) / denom;
                row[a] - loo_mean
            })
            .collect();
        diffs.sort_by(|a, b| b.total_cmp(a));
        let top_contrast = diffs[..k].iter().sum::<f32>() / (k as f32);
        let pos = signal.candidate_scores[i].max(0.0);
        signal.candidate_scores[i] += gain * pos * top_contrast;
        let base_w = if multiply_weight {
            signal.stigmergic_weights[i]
        } else {
            1.0
        };
        signal.stigmergic_weights[i] =
            (base_w * (1.0 + top_contrast)).clamp(weight_min, weight_max);
    }
}

/// Stratum 0 (`n = 0`): local feature worker extracting per-layer viewing-angle contrast relative
/// to the unified corpus manifold on common-mode-projected signatures and recording stigmergic weights.
#[derive(Debug, Clone, Copy)]
pub struct LocalFeatureWorkerStratum {
    /// Weight applied to top-layer viewing-angle contrast modulated by positive global support.
    pub layer_contrast_gain: f32,
}

impl Default for LocalFeatureWorkerStratum {
    fn default() -> Self {
        Self {
            layer_contrast_gain: 0.35,
        }
    }
}

impl RecallStratum for LocalFeatureWorkerStratum {
    fn name(&self) -> &'static str {
        "local_feature_worker"
    }

    fn infer_up(&self, ctx: &StratumContext<'_>, signal: &mut StratumSignal) -> Result<(), String> {
        let n_entries = ctx.entries.len();
        let expected = ctx.layer_chunk_dim;
        let use_projected = !ctx.query_sig.is_empty()
            && ctx.query_sig.len() == ctx.raw_sig.len()
            && ctx.projected_sig_dim == ctx.query_sig.len()
            && ctx.projected_sigs_flat.len() == n_entries.saturating_mul(ctx.projected_sig_dim);
        let query_vec = if use_projected {
            ctx.query_sig
        } else {
            ctx.raw_sig
        };

        if expected > 0 && query_vec.len() >= expected && query_vec.len() % expected == 0 {
            let num_steered = query_vec.len() / expected;
            if num_steered >= 2 {
                let mut layer_cos: Vec<Vec<f32>> = vec![vec![0.0_f32; num_steered]; n_entries];
                for (i, entry) in ctx.entries.iter().enumerate() {
                    let entry_vec: &[f32] = if use_projected {
                        ctx.projected_entry_sig(i).unwrap_or(&[])
                    } else {
                        &entry.residual_sig
                    };
                    if entry_vec.len() != query_vec.len() {
                        continue;
                    }
                    for (l, slot) in layer_cos[i].iter_mut().enumerate().take(num_steered) {
                        let start = l * expected;
                        let end = start + expected;
                        *slot = TextAttractorCorpus::cosine_f32(
                            &query_vec[start..end],
                            &entry_vec[start..end],
                        );
                    }
                }
                let top_l = (num_steered / 4).max(1);
                let eff_gain =
                    self.layer_contrast_gain * short_query_contrast_shrinkage(ctx.query_seq_len);
                for role in [
                    AttractorRole::Fact,
                    AttractorRole::Persona,
                    AttractorRole::Guard,
                ] {
                    let idxs = ctx.neighborhood_stats.role_indices(role);
                    apply_loo_top_k_contrast_on_indices(
                        &layer_cos,
                        LooContrastParams {
                            indices: idxs,
                            num_axes: num_steered,
                            top_k: top_l,
                            gain: eff_gain,
                            multiply_weight: false,
                            weight_min: 0.5,
                            weight_max: 1.5,
                        },
                        signal,
                    );
                }
            }
        }
        Ok(())
    }

    fn adjust_down(
        &self,
        _ctx: &StratumContext<'_>,
        directive: &mut StratumDirective,
        signal: &mut StratumSignal,
    ) {
        if directive.repulse_guard || directive.suppress_injection {
            for w in &mut signal.stigmergic_weights {
                *w *= 0.25;
            }
        } else {
            for w in &mut signal.stigmergic_weights {
                *w = (*w * directive.top_down_gain).clamp(0.25, 2.0);
            }
        }
    }
}

/// Stratum 0.5: multi-head viewing-angle worker treating each attention head (`0..num_q_heads`)
/// across steered layers as an independent perspective on common-mode-projected signatures so
/// specialized entity heads are not diluted by head-wide averaging or shared template framing.
#[derive(Debug, Clone, Copy)]
pub struct HeadAngleWorkerStratum {
    /// Gain applied to top-head viewing-angle contrast modulated by positive global support.
    pub head_contrast_gain: f32,
}

impl Default for HeadAngleWorkerStratum {
    fn default() -> Self {
        Self {
            head_contrast_gain: 0.40,
        }
    }
}

impl RecallStratum for HeadAngleWorkerStratum {
    fn name(&self) -> &'static str {
        "head_angle_worker"
    }

    fn infer_up(&self, ctx: &StratumContext<'_>, signal: &mut StratumSignal) -> Result<(), String> {
        let n_entries = ctx.entries.len();
        let expected = ctx.layer_chunk_dim;
        let n_heads = ctx.num_q_heads;
        let r_dim = ctx.rotary_dim;
        let use_projected = !ctx.query_sig.is_empty()
            && ctx.query_sig.len() == ctx.raw_sig.len()
            && ctx.projected_sig_dim == ctx.query_sig.len()
            && ctx.projected_sigs_flat.len() == n_entries.saturating_mul(ctx.projected_sig_dim);
        let query_vec = if use_projected {
            ctx.query_sig
        } else {
            ctx.raw_sig
        };

        if n_entries == 0
            || n_heads < 2
            || r_dim == 0
            || expected != n_heads * r_dim
            || query_vec.len() < expected
            || query_vec.len() % expected != 0
        {
            return Ok(());
        }
        let num_steered = query_vec.len() / expected;
        let mut head_cos: Vec<Vec<f32>> = vec![vec![0.0_f32; n_heads]; n_entries];
        for (i, entry) in ctx.entries.iter().enumerate() {
            let entry_vec: &[f32] = if use_projected {
                ctx.projected_entry_sig(i).unwrap_or(&[])
            } else {
                &entry.residual_sig
            };
            if entry_vec.len() != query_vec.len() {
                continue;
            }
            for (h, slot) in head_cos[i].iter_mut().enumerate() {
                let mut dot = 0.0_f64;
                let mut nq = 0.0_f64;
                let mut ne = 0.0_f64;
                for l in 0..num_steered {
                    let base = l * expected + h * r_dim;
                    for d in 0..r_dim {
                        let qv = f64::from(query_vec[base + d]);
                        let ev = f64::from(entry_vec[base + d]);
                        dot += qv * ev;
                        nq += qv * qv;
                        ne += ev * ev;
                    }
                }
                let denom = (nq * ne).sqrt();
                *slot = if denom > 1e-12 {
                    (dot / denom).clamp(-1.0, 1.0) as f32
                } else {
                    0.0
                };
            }
        }

        let top_k_heads = (n_heads / 6).max(2).min(n_heads);
        let eff_head_gain =
            self.head_contrast_gain * short_query_contrast_shrinkage(ctx.query_seq_len);
        for role in [
            AttractorRole::Fact,
            AttractorRole::Persona,
            AttractorRole::Guard,
        ] {
            let idxs = ctx.neighborhood_stats.role_indices(role);
            apply_loo_top_k_contrast_on_indices(
                &head_cos,
                LooContrastParams {
                    indices: idxs,
                    num_axes: n_heads,
                    top_k: top_k_heads,
                    gain: eff_head_gain,
                    multiply_weight: true,
                    weight_min: 0.4,
                    weight_max: 2.0,
                },
                signal,
            );
        }
        Ok(())
    }

    fn adjust_down(
        &self,
        _ctx: &StratumContext<'_>,
        directive: &mut StratumDirective,
        signal: &mut StratumSignal,
    ) {
        if directive.repulse_guard || directive.suppress_injection {
            for w in &mut signal.stigmergic_weights {
                *w *= 0.5;
            }
        }
    }
}

/// Stratum 1 (`n = 1`): evaluates role-scoped local neighborhood baselines and perspective-dependent
/// `Liminal` depths via an [`AttractorBoundaryPerspective`] trait object.
pub struct PerspectiveHubnessStratum<'a> {
    /// Perspective evaluator measuring `perspective_affinity` and `local_lacuna_depth`.
    pub perspective: &'a dyn AttractorBoundaryPerspective,
}

impl RecallStratum for PerspectiveHubnessStratum<'_> {
    fn name(&self) -> &'static str {
        "perspective_hubness_liminal_lacuna"
    }

    fn infer_up(&self, ctx: &StratumContext<'_>, signal: &mut StratumSignal) -> Result<(), String> {
        let (query_mean_cosine, query_std_cosine) = if signal.candidate_scores.is_empty() {
            (0.0_f32, 0.05_f32)
        } else {
            let n = signal.candidate_scores.len() as f32;
            let mean = signal.candidate_scores.iter().sum::<f32>() / n;
            let var = signal
                .candidate_scores
                .iter()
                .map(|&s| (s - mean) * (s - mean))
                .sum::<f32>()
                / n;
            (mean, var.sqrt())
        };

        for (idx, entry) in ctx.entries.iter().enumerate() {
            let stats = ctx.neighborhood_stats.entry_stats(idx);
            let reading = self.perspective.measure_perspective(
                &AttractorPerspectiveContext {
                    entry,
                    raw_cosine: signal.candidate_scores[idx],
                    neighbor_mean_cosine: stats.neighbor_mean_cosine,
                    neighbor_std_cosine: stats.neighbor_std_cosine,
                    global_neighbor_mean: ctx.neighborhood_stats.role_global_mean(entry.role),
                    query_mean_cosine,
                    query_std_cosine,
                },
                ctx.policy.min_coherence,
            );
            signal.candidate_scores[idx] = reading.perspective_affinity;
            signal.local_lacuna_depths[idx] = reading.local_lacuna_depth;
        }
        Ok(())
    }
}
