// name: tools/bench/src/diag.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Off-path diagnostic mathematical primitives (`NOMINAL_DIAG_HOST_AXIS`, `/completion` token
//! probability parsing, smoothed top-K KL, and symmetric JSD divergence).

use std::collections::{BTreeMap, BTreeSet};

use crate::json::JsonValue;
use crate::stats::round_digits;

/// Default smoothing epsilon used by [`compute_distribution_divergence`].
pub const DEFAULT_KL_EPS: f64 = 1e-12;

/// Maximum permitted GPU repeat noise floor in nats for off-path diagnostics.
pub const MAX_GPU_NOISE_FLOOR_KL_NATS: f64 = 1e-4;

/// Synthetic nominal non-pressured host axis used by `Lacuna::Unobserved` diagnostics so low live
/// free accelerator memory never causes false contraction mismatches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NominalDiagHostAxis {
    /// Full Q0.7 headroom (`128`).
    pub host_headroom_q7: u8,
    /// Unpressured indicator (`false`).
    pub host_pressured: bool,
    /// No ceiling or fault indicator (`false`).
    pub host_ceiling_or_fault: bool,
}

/// Canonical constant [`NominalDiagHostAxis`] for off-path diagnostic turns.
pub const NOMINAL_DIAG_HOST_AXIS: NominalDiagHostAxis = NominalDiagHostAxis {
    host_headroom_q7: 128,
    host_pressured: false,
    host_ceiling_or_fault: false,
};

impl NominalDiagHostAxis {
    /// Serializes this nominal host axis into JSON primitives.
    #[must_use]
    pub fn to_json(self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert(
            "host_headroom_q7".to_string(),
            JsonValue::Int(i64::from(self.host_headroom_q7)),
        );
        obj.insert(
            "host_pressured".to_string(),
            JsonValue::Bool(self.host_pressured),
        );
        obj.insert(
            "host_ceiling_or_fault".to_string(),
            JsonValue::Bool(self.host_ceiling_or_fault),
        );
        JsonValue::Object(obj)
    }
}

/// Parsed single-step token choice and top-K log-probability distribution.
pub type TokenProbStep = (String, BTreeMap<String, f64>);

fn entry_to_logprob(entry: &JsonValue) -> Option<f64> {
    if let Some(lp) = entry.get("logprob").and_then(JsonValue::as_f64) {
        return Some(lp.min(0.0));
    }
    if let Some(p) = entry.get("prob").and_then(JsonValue::as_f64)
        && p > 0.0
        && p <= 1.0 + 1e-6
    {
        return Some(p.min(1.0).ln().min(0.0));
    }
    None
}

/// Parses native `/completion` `n_probs` payload into `(selected_token, logprob_map)` steps.
///
/// # Errors
/// Returns an error if the root value is not a JSON object or lacks a `completion_probabilities`
/// / `probabilities` array.
pub fn parse_completion_token_probs(
    raw_response: &JsonValue,
) -> Result<Vec<TokenProbStep>, String> {
    if raw_response.as_object().is_none() {
        return Err("completion response must be a JSON object".to_string());
    }
    let holders = raw_response
        .get("completion_probabilities")
        .or_else(|| raw_response.get("probabilities"))
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "completion response missing completion_probabilities list".to_string())?;

    let mut steps = Vec::with_capacity(holders.len());
    for holder in holders {
        if holder.as_object().is_none() {
            continue;
        }
        let selected = ["content", "tok_str", "token"]
            .into_iter()
            .find_map(|k| holder.get(k).and_then(JsonValue::as_str))
            .unwrap_or("")
            .to_string();
        let prob_list = holder
            .get("top_logprobs")
            .or_else(|| holder.get("top_probs"))
            .or_else(|| holder.get("probs"))
            .and_then(JsonValue::as_array);
        let mut dist: BTreeMap<String, f64> = BTreeMap::new();
        if let Some(items) = prob_list {
            for item in items {
                if item.as_object().is_none() {
                    continue;
                }
                let tok = ["token", "tok_str", "content"]
                    .into_iter()
                    .find_map(|k| item.get(k).and_then(JsonValue::as_str))
                    .unwrap_or("")
                    .to_string();
                if let Some(lp) = entry_to_logprob(item) {
                    dist.entry(tok)
                        .and_modify(|prev| {
                            if lp > *prev {
                                *prev = lp;
                            }
                        })
                        .or_insert(lp);
                }
            }
        }
        if dist.is_empty()
            && let Some(lp) = entry_to_logprob(holder)
        {
            dist.insert(selected.clone(), lp);
        }
        steps.push((selected, dist));
    }
    Ok(steps)
}

fn normalize_step_probs(logprob_map: &BTreeMap<String, f64>) -> BTreeMap<String, f64> {
    if logprob_map.is_empty() {
        return BTreeMap::new();
    }
    let max_lp = logprob_map
        .values()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut weights = BTreeMap::new();
    let mut total = 0.0_f64;
    for (k, &v) in logprob_map {
        let w = (v - max_lp).exp();
        total += w;
        weights.insert(k.clone(), w);
    }
    if total <= 0.0 || !total.is_finite() {
        return BTreeMap::new();
    }
    weights.into_iter().map(|(k, w)| (k, w / total)).collect()
}

/// Divergence metrics returned by [`compute_distribution_divergence`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistributionDivergence {
    /// Total step positions compared (`max(len(p), len(q))`).
    pub steps_compared: usize,
    /// Steps where both sequences had non-empty probability support.
    pub scored_steps: usize,
    /// True iff selected token sequences match identically.
    pub token_sequence_exact_match: bool,
    /// True iff step counts and top-K token supports match at every step.
    pub support_exact_match: bool,
    /// Mean smoothed KL divergence in nats rounded to 9 decimal places.
    pub mean_kl_nats: f64,
    /// Maximum per-step KL divergence in nats rounded to 9 decimal places.
    pub max_kl_nats: f64,
    /// Mean symmetric Jensen-Shannon divergence in nats rounded to 9 decimal places.
    pub mean_jsd_nats: f64,
    /// Maximum absolute logprob difference across union support rounded to 9 decimal places.
    pub max_abs_logprob_diff: f64,
}

impl DistributionDivergence {
    /// Serializes this divergence report into canonical JSON primitives.
    #[must_use]
    pub fn to_json(self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert(
            "steps_compared".to_string(),
            JsonValue::Int(self.steps_compared as i64),
        );
        obj.insert(
            "scored_steps".to_string(),
            JsonValue::Int(self.scored_steps as i64),
        );
        obj.insert(
            "token_sequence_exact_match".to_string(),
            JsonValue::Bool(self.token_sequence_exact_match),
        );
        obj.insert(
            "support_exact_match".to_string(),
            JsonValue::Bool(self.support_exact_match),
        );
        obj.insert(
            "mean_kl_nats".to_string(),
            JsonValue::Float(self.mean_kl_nats),
        );
        obj.insert(
            "max_kl_nats".to_string(),
            JsonValue::Float(self.max_kl_nats),
        );
        obj.insert(
            "mean_jsd_nats".to_string(),
            JsonValue::Float(self.mean_jsd_nats),
        );
        obj.insert(
            "max_abs_logprob_diff".to_string(),
            JsonValue::Float(self.max_abs_logprob_diff),
        );
        JsonValue::Object(obj)
    }
}

/// Computes numerically safe token exactness, smoothed top-K KL, symmetric JSD, and max abs diff.
#[must_use]
pub fn compute_distribution_divergence(
    seq_p: &[TokenProbStep],
    seq_q: &[TokenProbStep],
    eps: f64,
) -> DistributionDivergence {
    let token_exact = seq_p.len() == seq_q.len()
        && seq_p
            .iter()
            .zip(seq_q.iter())
            .all(|((tp, _), (tq, _))| tp == tq);
    let n_steps = seq_p.len().max(seq_q.len());
    if n_steps == 0 {
        return DistributionDivergence {
            steps_compared: 0,
            scored_steps: 0,
            token_sequence_exact_match: false,
            support_exact_match: false,
            mean_kl_nats: 0.0,
            max_kl_nats: 0.0,
            mean_jsd_nats: 0.0,
            max_abs_logprob_diff: 0.0,
        };
    }

    let safe_eps = if eps.is_finite() && eps > 0.0 {
        eps
    } else {
        DEFAULT_KL_EPS
    };
    let mut support_exact = seq_p.len() == seq_q.len();
    let mut scored_steps = 0usize;
    let mut kl_values = Vec::new();
    let mut jsd_values = Vec::new();
    let mut max_abs_lp_diff = 0.0_f64;
    let eps_log = safe_eps.ln();
    let ln2 = 2.0_f64.ln();
    let empty_map = BTreeMap::new();

    for idx in 0..n_steps {
        let lp_p = seq_p.get(idx).map_or(&empty_map, |(_, m)| m);
        let lp_q = seq_q.get(idx).map_or(&empty_map, |(_, m)| m);
        if lp_p.is_empty() || lp_q.is_empty() {
            support_exact = false;
            continue;
        }
        scored_steps += 1;
        let same_keys = lp_p.len() == lp_q.len() && lp_p.keys().eq(lp_q.keys());
        if !same_keys {
            support_exact = false;
        }
        if same_keys && lp_p.iter().all(|(k, v)| lp_q.get(k) == Some(v)) {
            kl_values.push(0.0);
            jsd_values.push(0.0);
            continue;
        }

        let mut union_keys: BTreeSet<&str> = BTreeSet::new();
        for k in lp_p.keys() {
            union_keys.insert(k.as_str());
        }
        for k in lp_q.keys() {
            union_keys.insert(k.as_str());
        }

        let norm_p = normalize_step_probs(lp_p);
        let norm_q = normalize_step_probs(lp_q);
        let mut raw_p = Vec::with_capacity(union_keys.len());
        let mut raw_q = Vec::with_capacity(union_keys.len());
        let mut sum_p = 0.0_f64;
        let mut sum_q = 0.0_f64;
        for &k in &union_keys {
            let vp = norm_p.get(k).copied().unwrap_or(safe_eps).max(safe_eps);
            let vq = norm_q.get(k).copied().unwrap_or(safe_eps).max(safe_eps);
            sum_p += vp;
            sum_q += vq;
            raw_p.push((k, vp));
            raw_q.push(vq);
        }

        let mut step_kl = 0.0_f64;
        let mut step_jsd = 0.0_f64;
        for ((k, rp), rq) in raw_p.into_iter().zip(raw_q) {
            let pv = rp / sum_p;
            let qv = rq / sum_q;
            let mv = 0.5 * (pv + qv);
            if pv > 0.0 {
                step_kl += pv * (pv / qv).ln();
                step_jsd += 0.5 * pv * (pv / mv).ln();
            }
            if qv > 0.0 {
                step_jsd += 0.5 * qv * (qv / mv).ln();
            }
            let lp_a = lp_p.get(k).copied().unwrap_or(eps_log);
            let lp_b = lp_q.get(k).copied().unwrap_or(eps_log);
            let diff = (lp_a - lp_b).abs();
            if diff > max_abs_lp_diff {
                max_abs_lp_diff = diff;
            }
        }
        kl_values.push(step_kl.max(0.0));
        jsd_values.push(step_jsd.clamp(0.0, ln2));
    }

    if kl_values.is_empty() {
        return DistributionDivergence {
            steps_compared: n_steps,
            scored_steps: 0,
            token_sequence_exact_match: token_exact,
            support_exact_match: false,
            mean_kl_nats: 0.0,
            max_kl_nats: 0.0,
            mean_jsd_nats: 0.0,
            max_abs_logprob_diff: 0.0,
        };
    }

    let mean_kl = kl_values.iter().sum::<f64>() / (kl_values.len() as f64);
    let max_kl = kl_values.iter().copied().fold(0.0_f64, f64::max);
    let mean_jsd = jsd_values.iter().sum::<f64>() / (jsd_values.len() as f64);
    DistributionDivergence {
        steps_compared: n_steps,
        scored_steps,
        token_sequence_exact_match: token_exact,
        support_exact_match: support_exact,
        mean_kl_nats: round_digits(mean_kl, 9),
        max_kl_nats: round_digits(max_kl, 9),
        mean_jsd_nats: round_digits(mean_jsd, 9),
        max_abs_logprob_diff: round_digits(max_abs_lp_diff, 9),
    }
}
