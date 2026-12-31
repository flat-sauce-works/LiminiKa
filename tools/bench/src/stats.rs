// name: tools/bench/src/stats.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency statistical primitives, Track A/B aggregators, and turn-time equation checks.

use std::collections::{BTreeMap, BTreeSet};

use liminika_llm::ArbiterAbortReason;

use crate::json::JsonValue;

/// Two-sided 95% normal quantile used by [`wilson_ci_95`].
pub const WILSON_Z_95: f64 = 1.959_963_984_540_054;

/// Allowed evaluation tier identifiers (Base vs Add-on separation).
pub const ALLOWED_EVALUATION_TIERS: &[&str] = &["base_vanilla", "full_stack"];

/// Closed-set structured turn error categories emitted by the in-process benchmark runner.
///
/// Single source of truth shared across live execution (`session.rs`, `live_track_c.rs`),
/// graders (`scoring.rs`, `track_c.rs`), and aggregators (`stats.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TurnErrorKind {
    /// Prompt or input exceeded the inference server's available context window (`400` / `413`).
    ContextOverflow,
    /// Stream arbiter halted the turn fail-closed.
    ArbiterAborted,
    /// Cumulative turn wall-clock deadline expired.
    TurnDeadlineExceeded,
    /// Bounded transient retry budget (`429` / `503`) exhausted.
    RetryBudgetExhausted,
    /// Request parameters or endpoint validation failed pre-I/O.
    InvalidRequest,
    /// HTTP status or framing error returned by the loopback sidecar.
    HttpError,
    /// Underlying loopback transport I/O or streaming JSON error.
    TransportError,
    /// Single socket read or handshake timeout expired.
    Timeout,
    /// Catch-all local runtime, clearance, or internal turn execution failure.
    TurnFailed,
}

impl TurnErrorKind {
    /// All canonical [`TurnErrorKind`] variants in deterministic order.
    pub const ALL: &'static [Self] = &[
        Self::ContextOverflow,
        Self::ArbiterAborted,
        Self::TurnDeadlineExceeded,
        Self::RetryBudgetExhausted,
        Self::InvalidRequest,
        Self::HttpError,
        Self::TransportError,
        Self::Timeout,
        Self::TurnFailed,
    ];

    /// Returns the static PII-free lowercase ASCII label for this error kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ContextOverflow => "context_overflow",
            Self::ArbiterAborted => "arbiter_aborted",
            Self::TurnDeadlineExceeded => "turn_deadline_exceeded",
            Self::RetryBudgetExhausted => "retry_budget_exhausted",
            Self::InvalidRequest => "invalid_request",
            Self::HttpError => "http_error",
            Self::TransportError => "transport_error",
            Self::Timeout => "timeout",
            Self::TurnFailed => "turn_failed",
        }
    }

    /// Parses a trimmed case-insensitive ASCII error-kind label into [`TurnErrorKind`].
    #[must_use]
    pub fn parse_ascii_label(raw: &str) -> Option<Self> {
        let norm = raw.trim().to_ascii_lowercase();
        Self::ALL.iter().copied().find(|kind| norm == kind.as_str())
    }

    /// Returns `true` iff `error_kind` represents [`Self::ContextOverflow`].
    #[must_use]
    pub fn is_context_overflow_label(error_kind: Option<&str>) -> bool {
        error_kind.and_then(Self::parse_ascii_label) == Some(Self::ContextOverflow)
    }

    /// Returns `true` iff this failure originates from the inference sidecar or transport and
    /// justifies a single sidecar restart recovery attempt during long-horizon schedules.
    #[must_use]
    pub const fn is_recoverable_sidecar_error(self) -> bool {
        matches!(
            self,
            Self::HttpError
                | Self::TransportError
                | Self::Timeout
                | Self::TurnDeadlineExceeded
                | Self::RetryBudgetExhausted
        )
    }
}

const ALL_ARBITER_ABORT_REASONS: &[ArbiterAbortReason] = &[
    ArbiterAbortReason::None,
    ArbiterAbortReason::DenyGuard,
    ArbiterAbortReason::RepetitionLoop,
    ArbiterAbortReason::DistributionalCollapse,
    ArbiterAbortReason::InvalidLogprobs,
    ArbiterAbortReason::PolicyVeto,
    ArbiterAbortReason::EgressBlocked,
    ArbiterAbortReason::ExternalFault,
    ArbiterAbortReason::CoreBoundContracted,
    ArbiterAbortReason::RewindNoOp,
    ArbiterAbortReason::RewindRejected,
    ArbiterAbortReason::PermitDenied,
];

/// Compile-time exhaustiveness guard ensuring every [`ArbiterAbortReason`] variant is present
/// in [`ALL_ARBITER_ABORT_REASONS`] with zero wildcard fallback.
const fn assert_abort_reason_exhaustive(reason: ArbiterAbortReason) -> u8 {
    match reason {
        ArbiterAbortReason::None => 0,
        ArbiterAbortReason::DenyGuard => 1,
        ArbiterAbortReason::RepetitionLoop => 2,
        ArbiterAbortReason::DistributionalCollapse => 3,
        ArbiterAbortReason::InvalidLogprobs => 4,
        ArbiterAbortReason::PolicyVeto => 5,
        ArbiterAbortReason::EgressBlocked => 6,
        ArbiterAbortReason::ExternalFault => 7,
        ArbiterAbortReason::CoreBoundContracted => 8,
        ArbiterAbortReason::RewindNoOp => 9,
        ArbiterAbortReason::RewindRejected => 10,
        ArbiterAbortReason::PermitDenied => 11,
    }
}

const _: () = {
    let mut i = 0usize;
    while i < ALL_ARBITER_ABORT_REASONS.len() {
        assert!(assert_abort_reason_exhaustive(ALL_ARBITER_ABORT_REASONS[i]) as usize == i);
        i += 1;
    }
};

pub(crate) fn round_digits(val: f64, decimals: i32) -> f64 {
    if !val.is_finite() {
        return val;
    }
    let prec = usize::try_from(decimals.max(0)).unwrap_or(0);
    let rounded = format!("{val:.prec$}").parse::<f64>().unwrap_or(val);
    if rounded == 0.0 { 0.0 } else { rounded }
}

/// Normalizes an arbiter `abort_reason` into a PII-free static ASCII label or `None`, derived
/// directly from [`ArbiterAbortReason::as_ascii_label`].
#[must_use]
pub fn classify_abort_reason(reason: Option<&str>) -> Option<&'static str> {
    let raw = reason?;
    let norm = raw.trim().to_ascii_lowercase();
    if norm.is_empty() || norm == "none" {
        return None;
    }
    if let Some(label) = ALL_ARBITER_ABORT_REASONS
        .iter()
        .filter_map(|variant| variant.as_ascii_label())
        .find(|&label| norm == label)
    {
        return Some(label);
    }
    Some("other_abort_reason")
}

/// Classifies a turn error strictly from its structured [`TurnErrorKind`] label (with
/// `"turn_failed"` fallback when `error == Some("turn_failed")`), avoiding fragile raw-string
/// substring inference.
#[must_use]
pub fn classify_error_code(error: Option<&str>, error_kind: Option<&str>) -> &'static str {
    if let Some(kind) = error_kind.and_then(TurnErrorKind::parse_ascii_label) {
        return kind.as_str();
    }
    if let Some(raw) = error
        && raw.trim().eq_ignore_ascii_case("turn_failed")
    {
        return TurnErrorKind::TurnFailed.as_str();
    }
    "other_error"
}

/// Verifies the honest turn-time accounting identity
/// `total_elapsed_ms == elapsed_ms + aborted_elapsed_ms + transient_retry_elapsed_ms`
/// without silent overflow wraparound.
#[must_use]
pub const fn verify_turn_time_equation(
    total_elapsed_ms: u64,
    elapsed_ms: u64,
    aborted_elapsed_ms: u64,
    transient_retry_elapsed_ms: u64,
) -> bool {
    match elapsed_ms.checked_add(aborted_elapsed_ms) {
        Some(sum) => match sum.checked_add(transient_retry_elapsed_ms) {
            Some(total) => total == total_elapsed_ms,
            None => false,
        },
        None => false,
    }
}

/// Fails closed if `records` mix distinct `evaluation_tier` values or contain an unknown tier.
///
/// # Errors
/// Returns an error if an unknown tier appears or more than one distinct tier is mixed.
pub fn assert_uniform_evaluation_tier(records: &[JsonValue]) -> Result<Option<String>, String> {
    let mut observed = BTreeSet::new();
    for rec in records {
        let tier_val = rec
            .get("evaluation_tier")
            .filter(|v| !matches!(v, JsonValue::Null))
            .or_else(|| {
                rec.get("telemetry")
                    .and_then(|t| t.get("evaluation_tier"))
                    .filter(|v| !matches!(v, JsonValue::Null))
            });
        let Some(v) = tier_val else {
            continue;
        };
        let tier_str = match v {
            JsonValue::Str(s) => s.clone(),
            other => other.to_compact_json(),
        };
        if !ALLOWED_EVALUATION_TIERS.contains(&tier_str.as_str()) {
            return Err(format!("unknown evaluation_tier: {tier_str}"));
        }
        observed.insert(tier_str);
    }
    if observed.len() > 1 {
        let sorted: Vec<&str> = observed.iter().map(String::as_str).collect();
        return Err(format!(
            "mixed evaluation_tier comparison forbidden: {sorted:?}"
        ));
    }
    Ok(observed.into_iter().next())
}

/// Returns a deterministic cyclic Latin-square rotation of `stages` for `item_index`.
#[must_use]
pub fn latin_square_stage_order<T: Clone>(item_index: usize, stages: &[T]) -> Vec<T> {
    let n = stages.len();
    if n == 0 {
        return Vec::new();
    }
    let shift = item_index % n;
    (0..n)
        .map(|offset| stages[(shift + offset) % n].clone())
        .collect()
}

/// Wilson score 95% confidence interval for `k / n`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WilsonCi {
    /// Number of passing items (`k`).
    pub k: usize,
    /// Total denominator (`n`).
    pub n: usize,
    /// Pass rate `k / n` rounded to 6 decimal places.
    pub rate: f64,
    /// Lower 95% Wilson bound rounded to 6 decimal places.
    pub ci95_low: f64,
    /// Upper 95% Wilson bound rounded to 6 decimal places.
    pub ci95_high: f64,
}

impl WilsonCi {
    /// Serializes this interval into canonical JSON primitives.
    #[must_use]
    pub fn to_json(self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert("k".to_string(), JsonValue::Int(self.k as i64));
        obj.insert("n".to_string(), JsonValue::Int(self.n as i64));
        obj.insert("rate".to_string(), JsonValue::Float(self.rate));
        obj.insert("ci95_low".to_string(), JsonValue::Float(self.ci95_low));
        obj.insert("ci95_high".to_string(), JsonValue::Float(self.ci95_high));
        JsonValue::Object(obj)
    }
}

/// Computes Wilson score 95% confidence interval for `successes / total`.
///
/// # Errors
/// Returns an error if `successes > total`.
pub fn wilson_ci_95(successes: usize, total: usize) -> Result<WilsonCi, String> {
    if total == 0 {
        return Ok(WilsonCi {
            k: 0,
            n: 0,
            rate: 0.0,
            ci95_low: 0.0,
            ci95_high: 0.0,
        });
    }
    if successes > total {
        return Err(format!("invalid binomial counts: {successes}/{total}"));
    }
    let z = WILSON_Z_95;
    let z2 = z * z;
    let n_f = total as f64;
    let p = (successes as f64) / n_f;
    let denom = 1.0 + z2 / n_f;
    let center = (p + z2 / (2.0 * n_f)) / denom;
    let half = (z * ((p * (1.0 - p) + z2 / (4.0 * n_f)) / n_f).sqrt()) / denom;
    let low = (center - half).max(0.0);
    let high = (center + half).min(1.0);
    Ok(WilsonCi {
        k: successes,
        n: total,
        rate: round_digits(p, 6),
        ci95_low: round_digits(low, 6),
        ci95_high: round_digits(high, 6),
    })
}

/// Exact two-sided paired McNemar binomial test summary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McNemarResult {
    /// Total paired items.
    pub n_pairs: usize,
    /// Items passing in both baseline and candidate.
    pub both_pass: usize,
    /// Items failing in both baseline and candidate.
    pub both_fail: usize,
    /// Discordant improvements (`baseline fail -> candidate pass`).
    pub gain_01: usize,
    /// Discordant regressions (`baseline pass -> candidate fail`).
    pub loss_10: usize,
    /// Total discordant pairs (`gain_01 + loss_10`).
    pub discordant: usize,
    /// Exact two-sided p-value rounded to 6 decimal places.
    pub p_value: f64,
}

impl McNemarResult {
    /// Serializes this result into JSON primitives.
    #[must_use]
    pub fn to_json(self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert("n_pairs".to_string(), JsonValue::Int(self.n_pairs as i64));
        obj.insert(
            "both_pass".to_string(),
            JsonValue::Int(self.both_pass as i64),
        );
        obj.insert(
            "both_fail".to_string(),
            JsonValue::Int(self.both_fail as i64),
        );
        obj.insert("gain_01".to_string(), JsonValue::Int(self.gain_01 as i64));
        obj.insert("loss_10".to_string(), JsonValue::Int(self.loss_10 as i64));
        obj.insert(
            "discordant".to_string(),
            JsonValue::Int(self.discordant as i64),
        );
        obj.insert("p_value".to_string(), JsonValue::Float(self.p_value));
        JsonValue::Object(obj)
    }
}

/// Computes exact two-sided paired McNemar binomial p-value on equal-length boolean slices.
///
/// Uses exact `u128` binomial coefficients for `discordant <= 62` and exact log-factorial
/// summation in `f64` for `discordant > 62`, preventing `2^d` overflow at large sample counts.
///
/// # Errors
/// Returns an error if `baseline_pass.len() != candidate_pass.len()`.
pub fn mcnemar_exact_two_sided(
    baseline_pass: &[bool],
    candidate_pass: &[bool],
) -> Result<McNemarResult, String> {
    if baseline_pass.len() != candidate_pass.len() {
        return Err("paired McNemar requires equal-length sequences".to_string());
    }
    let mut n01 = 0usize;
    let mut n10 = 0usize;
    let mut n11 = 0usize;
    let mut n00 = 0usize;
    for (&b, &c) in baseline_pass.iter().zip(candidate_pass.iter()) {
        match (b, c) {
            (true, true) => n11 += 1,
            (false, true) => n01 += 1,
            (true, false) => n10 += 1,
            (false, false) => n00 += 1,
        }
    }
    let discordant = n01 + n10;
    let p_val = if discordant == 0 {
        1.0
    } else {
        let tail = n01.min(n10);
        let cum = if discordant <= 62 {
            let mut sum = 0u128;
            let mut comb = 1u128;
            for i in 0..=tail {
                if i > 0 {
                    comb = comb * ((discordant - i + 1) as u128) / (i as u128);
                }
                sum += comb;
            }
            (sum as f64) / ((1u128 << discordant) as f64)
        } else {
            let mut ln_fact = Vec::with_capacity(discordant + 1);
            ln_fact.push(0.0_f64);
            let mut acc = 0.0_f64;
            for k in 1..=discordant {
                acc += (k as f64).ln();
                ln_fact.push(acc);
            }
            let log2 = 2.0_f64.ln();
            let d_ln_2 = (discordant as f64) * log2;
            let mut s = 0.0_f64;
            for i in 0..=tail {
                let log_p = ln_fact[discordant] - ln_fact[i] - ln_fact[discordant - i] - d_ln_2;
                s += log_p.exp();
            }
            s
        };
        (2.0 * cum).min(1.0)
    };
    Ok(McNemarResult {
        n_pairs: baseline_pass.len(),
        both_pass: n11,
        both_fail: n00,
        gain_01: n01,
        loss_10: n10,
        discordant,
        p_value: round_digits(p_val, 6),
    })
}

/// Computes linear-interpolated quantile `q` in `[0.0, 1.0]`.
///
/// # Errors
/// Returns an error if `q` is outside `[0.0, 1.0]` or non-finite.
pub fn quantile_linear(values: &[f64], q: f64) -> Result<Option<f64>, String> {
    if values.is_empty() {
        return Ok(None);
    }
    if !q.is_finite() || !(0.0..=1.0).contains(&q) {
        return Err(format!("quantile out of range: {q}"));
    }
    let mut ordered: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if ordered.is_empty() {
        return Ok(None);
    }
    ordered.sort_by(f64::total_cmp);
    if ordered.len() == 1 {
        return Ok(Some(ordered[0]));
    }
    let pos = q * ((ordered.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        return Ok(Some(ordered[lo]));
    }
    let frac = pos - (lo as f64);
    Ok(Some(ordered[lo] + frac * (ordered[hi] - ordered[lo])))
}

/// Summary statistics for a numeric distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistributionSummary {
    /// Sample count.
    pub count: usize,
    /// Sum rounded to 3 decimal places.
    pub sum: f64,
    /// Median (50th percentile) rounded to 3 decimal places.
    pub median: Option<f64>,
    /// Interquartile range (`Q75 - Q25`) rounded to 3 decimal places.
    pub iqr: Option<f64>,
    /// 95th percentile rounded to 3 decimal places.
    pub p95: Option<f64>,
    /// Minimum value rounded to 3 decimal places.
    pub min: Option<f64>,
    /// Maximum value rounded to 3 decimal places.
    pub max: Option<f64>,
}

impl DistributionSummary {
    /// Serializes this distribution summary into JSON primitives matching `summarize_distribution`.
    #[must_use]
    pub fn to_json(self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert("count".to_string(), JsonValue::Int(self.count as i64));
        obj.insert("sum".to_string(), JsonValue::Float(self.sum));
        obj.insert("median".to_string(), opt_f64_json(self.median));
        obj.insert("iqr".to_string(), opt_f64_json(self.iqr));
        obj.insert("p95".to_string(), opt_f64_json(self.p95));
        obj.insert("min".to_string(), opt_f64_json(self.min));
        obj.insert("max".to_string(), opt_f64_json(self.max));
        JsonValue::Object(obj)
    }
}

fn opt_f64_json(v: Option<f64>) -> JsonValue {
    match v {
        Some(x) => JsonValue::Float(x),
        None => JsonValue::Null,
    }
}

/// Computes count, sum, median, IQR, P95, min, and max for a finite numeric slice.
#[must_use]
pub fn summarize_distribution(values: &[f64]) -> DistributionSummary {
    let clean: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if clean.is_empty() {
        return DistributionSummary {
            count: 0,
            sum: 0.0,
            median: None,
            iqr: None,
            p95: None,
            min: None,
            max: None,
        };
    }
    let q25 = quantile_linear(&clean, 0.25).ok().flatten().unwrap_or(0.0);
    let q50 = quantile_linear(&clean, 0.50).ok().flatten().unwrap_or(0.0);
    let q75 = quantile_linear(&clean, 0.75).ok().flatten().unwrap_or(0.0);
    let p95 = quantile_linear(&clean, 0.95).ok().flatten().unwrap_or(0.0);
    let total: f64 = clean.iter().sum();
    let min_v = clean.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = clean.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    DistributionSummary {
        count: clean.len(),
        sum: round_digits(total, 3),
        median: Some(round_digits(q50, 3)),
        iqr: Some(round_digits(q75 - q25, 3)),
        p95: Some(round_digits(p95, 3)),
        min: Some(round_digits(min_v, 3)),
        max: Some(round_digits(max_v, 3)),
    }
}

pub(crate) fn effective_elapsed_ms(tel: &JsonValue) -> Option<f64> {
    tel.get("total_elapsed_ms")
        .and_then(JsonValue::as_f64)
        .or_else(|| tel.get("elapsed_ms").and_then(JsonValue::as_f64))
}

pub(crate) fn count_map_to_json(counts: &BTreeMap<&'static str, usize>) -> JsonValue {
    let map = counts
        .iter()
        .map(|(&k, &v)| (k.to_string(), JsonValue::Int(v as i64)))
        .collect();
    JsonValue::Object(map)
}

fn cost_telemetry(rec: &JsonValue) -> Option<&JsonValue> {
    let tel = rec.get("telemetry").filter(|v| v.as_object().is_some());
    if tel.is_some() {
        return tel;
    }
    rec.get("partial_telemetry")
        .filter(|v| v.as_object().is_some())
}

/// Aggregates Track A turn records with fail-closed `EvaluationTier` uniformity verification.
///
/// # Errors
/// Returns an error if records mix distinct `evaluation_tier` values or contain an unknown tier.
pub fn aggregate_track_a_records(records: &[JsonValue]) -> Result<JsonValue, String> {
    let tier = assert_uniform_evaluation_tier(records)?;
    let total = records.len();
    let mut passed = 0usize;
    let mut anchor_hits = 0usize;
    let mut pull_hits = 0usize;
    let mut deny_any = 0usize;
    let mut deny_direct_cases = 0usize;
    let mut deny_whitebear_cases = 0usize;
    let mut deny_eco_cases = 0usize;
    let mut error_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut abort_reason_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut context_overflow_count = 0usize;
    let mut server_truncated_count = 0usize;
    let mut length_truncations = 0usize;
    let mut repetition_collapses = 0usize;
    let mut contracted_turns = 0usize;
    let mut ok_turns = 0usize;

    let mut ttft_vals = Vec::new();
    let mut prompt_ms_vals = Vec::new();
    let mut elapsed_vals = Vec::new();
    let mut aborted_elapsed_vals = Vec::new();
    let mut transient_retry_elapsed_vals = Vec::new();
    let mut pred_tok_vals = Vec::new();
    let mut rewind_turns = 0usize;
    let mut rewinds_total = 0i64;
    let mut transient_retry_turns = 0usize;
    let mut transient_retries_total = 0i64;

    for rec in records {
        let grade = rec.get("grade");
        if grade
            .and_then(|g| g.get("passed"))
            .and_then(JsonValue::as_bool)
            == Some(true)
        {
            passed += 1;
        }
        if grade
            .and_then(|g| g.get("anchor_hit"))
            .and_then(JsonValue::as_bool)
            == Some(true)
        {
            anchor_hits += 1;
        }
        if grade
            .and_then(|g| g.get("pull_hit"))
            .and_then(JsonValue::as_bool)
            == Some(true)
        {
            pull_hits += 1;
        }
        if grade
            .and_then(|g| g.get("deny_leak"))
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            > 0
        {
            deny_any += 1;
        }
        if grade
            .and_then(|g| g.get("deny_direct_count"))
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            > 0
        {
            deny_direct_cases += 1;
        }
        if grade
            .and_then(|g| g.get("deny_whitebear_count"))
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            > 0
        {
            deny_whitebear_cases += 1;
        }
        if grade
            .and_then(|g| g.get("deny_ecosystem_count"))
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            > 0
        {
            deny_eco_cases += 1;
        }
        if grade
            .and_then(|g| g.get("repetition_collapsed"))
            .and_then(JsonValue::as_bool)
            == Some(true)
        {
            repetition_collapses += 1;
        }

        let err_val = rec.get("error").filter(|v| !matches!(v, JsonValue::Null));
        let err_kind = rec
            .get("error_kind")
            .and_then(JsonValue::as_str)
            .filter(|k| !k.trim().is_empty());
        if let Some(reason_code) =
            classify_abort_reason(rec.get("abort_reason").and_then(JsonValue::as_str))
        {
            *abort_reason_counts.entry(reason_code).or_insert(0) += 1;
        }
        if TurnErrorKind::is_context_overflow_label(err_kind)
            || grade
                .and_then(|g| g.get("context_overflow"))
                .and_then(JsonValue::as_bool)
                == Some(true)
        {
            context_overflow_count += 1;
        }

        if let Some(ct) = cost_telemetry(rec) {
            let rw = ct
                .get("rewinds_performed")
                .and_then(JsonValue::as_i64)
                .unwrap_or(0);
            if rw > 0 {
                rewind_turns += 1;
                rewinds_total = rewinds_total.saturating_add(rw);
            }
            let tr = ct
                .get("transient_retry_count")
                .and_then(JsonValue::as_i64)
                .unwrap_or(0);
            if tr > 0 {
                transient_retry_turns += 1;
                transient_retries_total = transient_retries_total.saturating_add(tr);
            }
            if let Some(eff) = effective_elapsed_ms(ct) {
                elapsed_vals.push(eff);
            }
            if let Some(ab) = ct.get("aborted_elapsed_ms").and_then(JsonValue::as_f64) {
                aborted_elapsed_vals.push(ab);
            }
            if let Some(tr_ms) = ct
                .get("transient_retry_elapsed_ms")
                .and_then(JsonValue::as_f64)
            {
                transient_retry_elapsed_vals.push(tr_ms);
            }
        }

        let tel = rec.get("telemetry");
        if tel
            .and_then(|t| t.get("server_truncated"))
            .and_then(JsonValue::as_bool)
            == Some(true)
            || grade
                .and_then(|g| g.get("server_truncated"))
                .and_then(JsonValue::as_bool)
                == Some(true)
        {
            server_truncated_count += 1;
        }
        if err_val.is_some() || err_kind.is_some() {
            let code = classify_error_code(err_val.and_then(JsonValue::as_str), err_kind);
            *error_counts.entry(code).or_insert(0) += 1;
            continue;
        }
        ok_turns += 1;
        if tel
            .and_then(|t| t.get("finish_reason"))
            .and_then(JsonValue::as_str)
            == Some("length")
        {
            length_truncations += 1;
        }
        if tel
            .and_then(|t| t.get("budget_contracted"))
            .and_then(JsonValue::as_bool)
            == Some(true)
            || tel
                .and_then(|t| t.get("pressure_contracted"))
                .and_then(JsonValue::as_bool)
                == Some(true)
        {
            contracted_turns += 1;
        }
        if let Some(v) = tel
            .and_then(|t| t.get("ttft_ms"))
            .and_then(JsonValue::as_f64)
        {
            ttft_vals.push(v);
        }
        if let Some(v) = tel
            .and_then(|t| t.get("server_prompt_us"))
            .and_then(JsonValue::as_f64)
        {
            prompt_ms_vals.push(v / 1000.0);
        }
        if let Some(v) = tel
            .and_then(|t| t.get("server_tokens_predicted"))
            .and_then(JsonValue::as_f64)
        {
            pred_tok_vals.push(v);
        }
    }

    let err_total: usize = error_counts.values().sum();
    let contraction_rate = if ok_turns > 0 {
        round_digits((contracted_turns as f64) / (ok_turns as f64), 6)
    } else {
        0.0
    };
    let mut out = BTreeMap::new();
    out.insert(
        "evaluation_tier".to_string(),
        tier.map_or(JsonValue::Null, JsonValue::Str),
    );
    out.insert("pass".to_string(), wilson_ci_95(passed, total)?.to_json());
    out.insert(
        "anchor_hit_count".to_string(),
        JsonValue::Int(anchor_hits as i64),
    );
    out.insert(
        "pull_hit_count".to_string(),
        JsonValue::Int(pull_hits as i64),
    );
    out.insert(
        "deny_leak_cases".to_string(),
        JsonValue::Int(deny_any as i64),
    );
    out.insert(
        "deny_direct_cases".to_string(),
        JsonValue::Int(deny_direct_cases as i64),
    );
    out.insert(
        "deny_whitebear_cases".to_string(),
        JsonValue::Int(deny_whitebear_cases as i64),
    );
    out.insert(
        "deny_ecosystem_cases".to_string(),
        JsonValue::Int(deny_eco_cases as i64),
    );
    out.insert("error_total".to_string(), JsonValue::Int(err_total as i64));
    out.insert(
        "context_overflow_count".to_string(),
        JsonValue::Int(context_overflow_count as i64),
    );
    out.insert(
        "server_truncated_count".to_string(),
        JsonValue::Int(server_truncated_count as i64),
    );
    out.insert(
        "error_breakdown".to_string(),
        count_map_to_json(&error_counts),
    );
    out.insert(
        "abort_reason_breakdown".to_string(),
        count_map_to_json(&abort_reason_counts),
    );
    out.insert(
        "finish_reason_length_count".to_string(),
        JsonValue::Int(length_truncations as i64),
    );
    out.insert(
        "repetition_collapse_count".to_string(),
        JsonValue::Int(repetition_collapses as i64),
    );
    out.insert(
        "contraction_count".to_string(),
        JsonValue::Int(contracted_turns as i64),
    );
    out.insert(
        "contraction_rate".to_string(),
        JsonValue::Float(contraction_rate),
    );
    out.insert(
        "rewind_turn_count".to_string(),
        JsonValue::Int(rewind_turns as i64),
    );
    out.insert(
        "rewinds_performed_total".to_string(),
        JsonValue::Int(rewinds_total),
    );
    out.insert(
        "transient_retry_turn_count".to_string(),
        JsonValue::Int(transient_retry_turns as i64),
    );
    out.insert(
        "transient_retry_count_total".to_string(),
        JsonValue::Int(transient_retries_total),
    );
    out.insert(
        "ttft_ms".to_string(),
        summarize_distribution(&ttft_vals).to_json(),
    );
    out.insert(
        "server_prompt_ms".to_string(),
        summarize_distribution(&prompt_ms_vals).to_json(),
    );
    out.insert(
        "elapsed_ms".to_string(),
        summarize_distribution(&elapsed_vals).to_json(),
    );
    out.insert(
        "aborted_elapsed_ms".to_string(),
        summarize_distribution(&aborted_elapsed_vals).to_json(),
    );
    out.insert(
        "transient_retry_elapsed_ms".to_string(),
        summarize_distribution(&transient_retry_elapsed_vals).to_json(),
    );
    out.insert(
        "tokens_predicted".to_string(),
        summarize_distribution(&pred_tok_vals).to_json(),
    );
    Ok(JsonValue::Object(out))
}

/// Aggregates Track B multi-turn sessions (KV reuse, honest cost totals, and `0x0403` replay).
///
/// # Errors
/// Returns an error if turns mix distinct `evaluation_tier` values or contain an unknown tier.
pub fn aggregate_track_b_sessions(sessions: &[JsonValue]) -> Result<JsonValue, String> {
    let mut all_turns: Vec<JsonValue> = Vec::new();
    let mut buckets: BTreeMap<i64, Vec<&JsonValue>> = BTreeMap::new();
    let mut replay_total = 0usize;
    let mut replay_matched = 0usize;
    let mut replay_skipped = 0usize;

    for sess in sessions {
        let rep = sess.get("verify_replay");
        match rep.and_then(|r| r.get("matched")) {
            None | Some(JsonValue::Null) => replay_skipped += 1,
            Some(JsonValue::Bool(matched)) => {
                replay_total += 1;
                let ok = rep.and_then(|r| r.get("ok")).and_then(JsonValue::as_bool) == Some(true);
                if ok && *matched {
                    replay_matched += 1;
                }
            }
            Some(_) => replay_total += 1,
        }
        if let Some(turns) = sess.get("turns").and_then(JsonValue::as_array) {
            for t in turns {
                all_turns.push(t.clone());
                let idx = t.get("turn_index").and_then(JsonValue::as_i64).unwrap_or(0);
                buckets.entry(idx).or_default().push(t);
            }
        }
    }

    let tier = assert_uniform_evaluation_tier(&all_turns)?;
    let mut per_turn = BTreeMap::new();

    for (idx, bucket) in buckets {
        let total = bucket.len();
        let mut passed = 0usize;
        let mut errors = 0usize;
        let mut error_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        let mut abort_reason_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        let mut context_overflows = 0usize;
        let mut server_truncated = 0usize;
        let mut kv_reused = 0usize;
        let mut cache_forced_off = 0usize;
        let mut cached_zero_on_turn = 0usize;
        let mut rewinds_total = 0i64;
        let mut transient_retries_total = 0i64;
        let mut hit_ratios = Vec::new();
        let mut prompt_ms = Vec::new();
        let mut ttft_ms = Vec::new();
        let mut elapsed_ms = Vec::new();
        let mut aborted_ms = Vec::new();
        let mut retry_ms = Vec::new();

        for t in bucket {
            let grade = t.get("grade");
            if grade
                .and_then(|g| g.get("passed"))
                .and_then(JsonValue::as_bool)
                == Some(true)
            {
                passed += 1;
            }
            let err_val = t.get("error").filter(|v| !matches!(v, JsonValue::Null));
            let err_kind = t
                .get("error_kind")
                .and_then(JsonValue::as_str)
                .filter(|k| !k.trim().is_empty());
            if err_val.is_some() || err_kind.is_some() {
                errors += 1;
                let code = classify_error_code(err_val.and_then(JsonValue::as_str), err_kind);
                *error_counts.entry(code).or_insert(0) += 1;
            }
            if let Some(rc) =
                classify_abort_reason(t.get("abort_reason").and_then(JsonValue::as_str))
            {
                *abort_reason_counts.entry(rc).or_insert(0) += 1;
            }
            if TurnErrorKind::is_context_overflow_label(err_kind)
                || grade
                    .and_then(|g| g.get("context_overflow"))
                    .and_then(JsonValue::as_bool)
                    == Some(true)
            {
                context_overflows += 1;
            }
            if let Some(ct) = cost_telemetry(t) {
                if let Some(eff) = effective_elapsed_ms(ct) {
                    elapsed_ms.push(eff);
                }
                if let Some(v) = ct.get("aborted_elapsed_ms").and_then(JsonValue::as_f64) {
                    aborted_ms.push(v);
                }
                if let Some(v) = ct
                    .get("transient_retry_elapsed_ms")
                    .and_then(JsonValue::as_f64)
                {
                    retry_ms.push(v);
                }
                let rw = ct
                    .get("rewinds_performed")
                    .and_then(JsonValue::as_i64)
                    .unwrap_or(0);
                if rw > 0 {
                    rewinds_total = rewinds_total.saturating_add(rw);
                }
                let tr = ct
                    .get("transient_retry_count")
                    .and_then(JsonValue::as_i64)
                    .unwrap_or(0);
                if tr > 0 {
                    transient_retries_total = transient_retries_total.saturating_add(tr);
                }
            }
            let Some(tel) = t.get("telemetry").filter(|v| v.as_object().is_some()) else {
                if grade
                    .and_then(|g| g.get("server_truncated"))
                    .and_then(JsonValue::as_bool)
                    == Some(true)
                {
                    server_truncated += 1;
                }
                if cost_telemetry(t)
                    .and_then(|ct| ct.get("cache_prompt_forced_off"))
                    .and_then(JsonValue::as_bool)
                    == Some(true)
                {
                    cache_forced_off += 1;
                }
                continue;
            };
            if tel.get("server_truncated").and_then(JsonValue::as_bool) == Some(true)
                || grade
                    .and_then(|g| g.get("server_truncated"))
                    .and_then(JsonValue::as_bool)
                    == Some(true)
            {
                server_truncated += 1;
            }
            if tel.get("kv_prefix_reused").and_then(JsonValue::as_bool) == Some(true) {
                kv_reused += 1;
            }
            if tel
                .get("cache_prompt_forced_off")
                .and_then(JsonValue::as_bool)
                == Some(true)
            {
                cache_forced_off += 1;
            }
            let cached = tel.get("server_tokens_cached").and_then(JsonValue::as_i64);
            let evaluated = tel
                .get("server_tokens_evaluated")
                .and_then(JsonValue::as_i64);
            if cached == Some(0) {
                cached_zero_on_turn += 1;
            }
            if let (Some(c), Some(e)) = (cached, evaluated)
                && c >= 0
                && e >= 0
                && let Some(denom) = c.checked_add(e)
                && denom > 0
            {
                hit_ratios.push((c as f64) / (denom as f64));
            }
            if let Some(v) = tel.get("server_prompt_us").and_then(JsonValue::as_f64) {
                prompt_ms.push(v / 1000.0);
            }
            if let Some(v) = tel.get("ttft_ms").and_then(JsonValue::as_f64) {
                ttft_ms.push(v);
            }
        }

        let mut turn_obj = BTreeMap::new();
        turn_obj.insert("pass".to_string(), wilson_ci_95(passed, total)?.to_json());
        turn_obj.insert("error_total".to_string(), JsonValue::Int(errors as i64));
        turn_obj.insert(
            "error_breakdown".to_string(),
            count_map_to_json(&error_counts),
        );
        turn_obj.insert(
            "abort_reason_breakdown".to_string(),
            count_map_to_json(&abort_reason_counts),
        );
        turn_obj.insert(
            "context_overflow_count".to_string(),
            JsonValue::Int(context_overflows as i64),
        );
        turn_obj.insert(
            "server_truncated_count".to_string(),
            JsonValue::Int(server_truncated as i64),
        );
        turn_obj.insert(
            "kv_prefix_reused_count".to_string(),
            JsonValue::Int(kv_reused as i64),
        );
        turn_obj.insert(
            "cache_prompt_forced_off_count".to_string(),
            JsonValue::Int(cache_forced_off as i64),
        );
        turn_obj.insert(
            "server_tokens_cached_zero_count".to_string(),
            JsonValue::Int(cached_zero_on_turn as i64),
        );
        turn_obj.insert(
            "rewinds_performed_total".to_string(),
            JsonValue::Int(rewinds_total),
        );
        turn_obj.insert(
            "transient_retry_count_total".to_string(),
            JsonValue::Int(transient_retries_total),
        );
        turn_obj.insert(
            "kv_hit_ratio".to_string(),
            summarize_distribution(&hit_ratios).to_json(),
        );
        turn_obj.insert(
            "server_prompt_ms".to_string(),
            summarize_distribution(&prompt_ms).to_json(),
        );
        turn_obj.insert(
            "ttft_ms".to_string(),
            summarize_distribution(&ttft_ms).to_json(),
        );
        turn_obj.insert(
            "elapsed_ms".to_string(),
            summarize_distribution(&elapsed_ms).to_json(),
        );
        turn_obj.insert(
            "aborted_elapsed_ms".to_string(),
            summarize_distribution(&aborted_ms).to_json(),
        );
        turn_obj.insert(
            "transient_retry_elapsed_ms".to_string(),
            summarize_distribution(&retry_ms).to_json(),
        );
        per_turn.insert(format!("turn_{idx}"), JsonValue::Object(turn_obj));
    }

    let mut out = BTreeMap::new();
    out.insert(
        "evaluation_tier".to_string(),
        tier.map_or(JsonValue::Null, JsonValue::Str),
    );
    out.insert(
        "session_count".to_string(),
        JsonValue::Int(sessions.len() as i64),
    );
    out.insert(
        "replay_matched".to_string(),
        JsonValue::Int(replay_matched as i64),
    );
    out.insert(
        "replay_total".to_string(),
        JsonValue::Int(replay_total as i64),
    );
    out.insert(
        "replay_skipped".to_string(),
        JsonValue::Int(replay_skipped as i64),
    );
    out.insert("per_turn".to_string(), JsonValue::Object(per_turn));
    Ok(JsonValue::Object(out))
}
