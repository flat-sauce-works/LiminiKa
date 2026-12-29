// name: adapters/llm/src/json_event.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Streaming token event data types, full-capacity drop-scrubbing, and multi-subtoken
//! probability aggregation for [`crate::json_stream`] (`0 std::net`, `0 unsafe`, WASM).

use liminika_liminal::{scrub_option_in_place, scrub_slice_in_place, scrub_slot_in_place};

use crate::confinement::scrub_string_capacity;

/// Hard JSON object/array nesting ceiling enforced on every streaming chunk.
pub const MAX_JSON_DEPTH: usize = 32;

/// Maximum top-K logprob and candidate-token entries retained per token event.
pub const MAX_TOP_LOGPROBS: usize = 20;

/// Maximum UTF-8 byte length retained per candidate token string (`64 B`, DoS defense).
pub const MAX_CANDIDATE_TOKEN_BYTES: usize = 64;

/// Bounded candidate token alternative decoded from top-K logprob metadata (`<= 64 B`).
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateToken {
    /// Candidate token UTF-8 string clamped cleanly to `<= MAX_CANDIDATE_TOKEN_BYTES`.
    pub token: String,
    /// Finite natural log-probability of this candidate token.
    pub logprob: f64,
}

impl CandidateToken {
    /// Overwrites the candidate token string across its full allocated heap capacity (`0 unsafe`),
    /// releases the backing buffer, and zeroes the scalar log-probability so subsequent [`Drop`]
    /// calls execute in `O(1)`.
    pub fn scrub(&mut self) {
        let mut tok = core::mem::take(&mut self.token);
        if tok.capacity() > 0 {
            scrub_string_capacity(&mut tok);
        }
        if self.logprob != 0.0 || self.logprob.is_sign_negative() {
            scrub_slot_in_place(&mut self.logprob, 0.0);
        }
    }
}

impl Drop for CandidateToken {
    fn drop(&mut self) {
        self.scrub();
    }
}

/// Normalized terminal completion reason decoded from either supported dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FinishReason {
    /// Model emitted a natural stop token or stop sequence.
    Stop,
    /// Generation reached the requested token limit.
    Length,
    /// Downstream server content filter halted generation.
    ContentFilter,
    /// Downstream server stopped to request tool invocation.
    ToolCalls,
    /// Any other non-null server-specific terminal reason.
    Other,
}

impl FinishReason {
    /// Returns the static lowercase ASCII identifier for pure-integer telemetry serialization.
    #[inline(always)]
    #[must_use]
    pub const fn as_ascii_label(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ContentFilter => "content_filter",
            Self::ToolCalls => "tool_calls",
            Self::Other => "other",
        }
    }
}

/// Finite server-reported timing and cache metrics decoded from a native completion response.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ServerTimings {
    /// Prompt evaluation wall time in milliseconds.
    pub prompt_ms: Option<f64>,
    /// Token generation wall time in milliseconds.
    pub predicted_ms: Option<f64>,
    /// Mean milliseconds per generated token.
    pub predicted_per_token_ms: Option<f64>,
    /// Mean generated tokens per second.
    pub predicted_per_second: Option<f64>,
    /// Number of prompt tokens served from the server KV cache (`"tokens_cached"` / `"cache_n"`).
    pub tokens_cached: Option<u32>,
    /// Number of prompt tokens evaluated on this turn (`"tokens_evaluated"` / `"prompt_n"`).
    pub tokens_evaluated: Option<u32>,
    /// Number of generated tokens reported by the server (`"tokens_predicted"` / `"predicted_n"`).
    pub tokens_predicted: Option<u32>,
    /// `true` when the server flagged context truncation (`"truncated"`).
    pub truncated: Option<bool>,
}

fn quantize_non_negative_milli(val: Option<f64>) -> Option<u64> {
    let v = val?;
    if !v.is_finite() || v < 0.0 {
        return None;
    }
    if v >= (u64::MAX as f64) / 1_000.0 {
        return Some(u64::MAX);
    }
    let scaled = (v * 1_000.0).round();
    if !scaled.is_finite() || scaled < 0.0 {
        return None;
    }
    if scaled >= (u64::MAX as f64) {
        Some(u64::MAX)
    } else {
        Some(scaled as u64)
    }
}

#[inline]
fn is_valid_non_negative_timing(val: Option<f64>) -> bool {
    matches!(val, Some(v) if v.is_finite() && v >= 0.0)
}

impl ServerTimings {
    /// Merges valid non-`None` members from `incoming` into `self` so split streaming chunks never
    /// overwrite previously decoded server timing or cache counters with `None` or non-finite
    /// values.
    pub fn merge_from(&mut self, incoming: Self) {
        if is_valid_non_negative_timing(incoming.prompt_ms) {
            self.prompt_ms = incoming.prompt_ms.map(normalize_neg_zero);
        }
        if is_valid_non_negative_timing(incoming.predicted_ms) {
            self.predicted_ms = incoming.predicted_ms.map(normalize_neg_zero);
        }
        if is_valid_non_negative_timing(incoming.predicted_per_token_ms) {
            self.predicted_per_token_ms = incoming.predicted_per_token_ms.map(normalize_neg_zero);
        }
        if is_valid_non_negative_timing(incoming.predicted_per_second) {
            self.predicted_per_second = incoming.predicted_per_second.map(normalize_neg_zero);
        }
        if incoming.tokens_cached.is_some() {
            self.tokens_cached = incoming.tokens_cached;
        }
        if incoming.tokens_evaluated.is_some() {
            self.tokens_evaluated = incoming.tokens_evaluated;
        }
        if incoming.tokens_predicted.is_some() {
            self.tokens_predicted = incoming.tokens_predicted;
        }
        if incoming.truncated.is_some() {
            self.truncated = incoming.truncated;
        }
    }

    /// Quantizes [`Self::prompt_ms`] into non-negative microseconds (`round(ms * 1000)`) for
    /// `zero_float` consumers.
    #[inline]
    #[must_use]
    pub fn prompt_us(&self) -> Option<u64> {
        quantize_non_negative_milli(self.prompt_ms)
    }

    /// Quantizes [`Self::predicted_ms`] into non-negative microseconds (`round(ms * 1000)`) for
    /// `zero_float` consumers.
    #[inline]
    #[must_use]
    pub fn predicted_us(&self) -> Option<u64> {
        quantize_non_negative_milli(self.predicted_ms)
    }

    /// Quantizes [`Self::predicted_per_token_ms`] into non-negative microseconds
    /// (`round(ms * 1000)`) for `zero_float` consumers.
    #[inline]
    #[must_use]
    pub fn predicted_per_token_us(&self) -> Option<u64> {
        quantize_non_negative_milli(self.predicted_per_token_ms)
    }

    /// Quantizes [`Self::predicted_per_second`] into non-negative milli-tokens/sec
    /// (`round(tps * 1000)`) for `zero_float` consumers.
    #[inline]
    #[must_use]
    pub fn predicted_per_second_milli(&self) -> Option<u64> {
        quantize_non_negative_milli(self.predicted_per_second)
    }
}

/// Normalized single-chunk streaming event extracted without a JSON DOM tree.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TokenEvent {
    /// Incremental UTF-8 text fragment emitted for this token chunk.
    pub text: String,
    /// Selected token log-probability when supplied by the server.
    pub logprob: Option<f64>,
    /// Top-K candidate log-probabilities (`<= MAX_TOP_LOGPROBS`) for entropy/margin analysis.
    pub top_logprobs: Vec<f64>,
    /// Bounded top-K candidate token strings paired with finite logprobs (`<= MAX_TOP_LOGPROBS`,
    /// each token string `<= MAX_CANDIDATE_TOKEN_BYTES`).
    pub top_candidates: Vec<CandidateToken>,
    /// Terminal completion reason when this chunk closes the stream.
    pub finish_reason: Option<FinishReason>,
    /// `true` when synthesized from an SSE `data: [DONE]` sentinel.
    pub is_done_marker: bool,
    /// Optional server-reported KV slot identifier (`"id_slot"` or `"slot_id"`), including `-1`.
    pub id_slot: Option<i64>,
    /// Optional finite server-reported timing telemetry (`"timings"`).
    pub timings: Option<ServerTimings>,
}

impl TokenEvent {
    /// Quantizes [`Self::logprob`] into pure-integer milli-nats (`round(logprob * 1000)`) clamped
    /// to `i32` so downstream `zero_float` crates can inspect token confidence without `f64`.
    #[inline]
    #[must_use]
    pub fn logprob_milli_nats(&self) -> Option<i32> {
        let lp = self.logprob?;
        if !lp.is_finite() {
            return None;
        }
        if lp >= f64::from(i32::MAX) / 1_000.0 {
            return Some(i32::MAX);
        }
        if lp <= f64::from(i32::MIN) / 1_000.0 {
            return Some(i32::MIN);
        }
        let scaled = (lp * 1_000.0).round();
        Some(scaled.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32)
    }

    /// Overwrites owned token text, top-logprob scalars, and all candidate token buffers with
    /// zeroes across their full allocated capacity (`0 unsafe`) and releases the heap buffers so
    /// subsequent [`Drop`] invocations are `O(1)` idempotent.
    pub fn scrub(&mut self) {
        let mut text = core::mem::take(&mut self.text);
        if text.capacity() > 0 {
            scrub_string_capacity(&mut text);
        }
        let mut lps = core::mem::take(&mut self.top_logprobs);
        let lp_cap = lps.capacity();
        if lp_cap > 0 {
            lps.resize(lp_cap, 0.0);
            scrub_slice_in_place(lps.as_mut_slice(), 0.0);
        }
        let mut cands = core::mem::take(&mut self.top_candidates);
        let cand_cap = cands.capacity();
        if cand_cap > 0 {
            for cand in &mut cands {
                cand.scrub();
            }
            cands.clear();
            cands.resize_with(cand_cap, || CandidateToken {
                token: String::new(),
                logprob: 0.0,
            });
            let _ = core::hint::black_box(cands.as_mut_slice());
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
            cands.clear();
        }
        if self.logprob.is_some() {
            scrub_option_in_place(&mut self.logprob, 0.0);
        }
        if self.finish_reason.is_some() {
            scrub_option_in_place(&mut self.finish_reason, FinishReason::Stop);
        }
        if self.is_done_marker {
            scrub_slot_in_place(&mut self.is_done_marker, false);
        }
        if self.id_slot.is_some() {
            scrub_option_in_place(&mut self.id_slot, 0);
        }
        if self.timings.is_some() {
            scrub_option_in_place(&mut self.timings, ServerTimings::default());
        }
    }
}

impl Drop for TokenEvent {
    fn drop(&mut self) {
        self.scrub();
    }
}

#[inline]
pub(crate) fn normalize_neg_zero(val: f64) -> f64 {
    if val == 0.0 { 0.0 } else { val }
}

#[inline]
pub(crate) fn prob_to_logprob(p: f64) -> Option<f64> {
    if !p.is_finite() || p <= 0.0 || p > 1.0 + 1e-6 {
        return None;
    }
    let lp = p.min(1.0).ln();
    if lp.is_finite() {
        Some(normalize_neg_zero(lp))
    } else {
        None
    }
}

fn distribution_margin_score(top_logprobs: &[f64]) -> (usize, f64) {
    let mut best1 = f64::NEG_INFINITY;
    let mut best2 = f64::NEG_INFINITY;
    let mut count = 0usize;
    for &lp in top_logprobs {
        if !lp.is_finite() {
            continue;
        }
        count += 1;
        if lp >= best1 {
            best2 = best1;
            best1 = lp;
        } else if lp > best2 {
            best2 = lp;
        }
    }
    if count >= 2 {
        (2, (best1 - best2).max(0.0))
    } else if count == 1 {
        (1, best1)
    } else {
        (0, f64::INFINITY)
    }
}

pub(crate) fn merge_subtoken_probs(dst: &mut TokenEvent, sub: &mut TokenEvent) {
    match (dst.logprob, sub.logprob) {
        (Some(a), Some(b)) => {
            let sum = a + b;
            if sum.is_finite() {
                dst.logprob = Some(normalize_neg_zero(sum));
            }
        }
        (None, Some(b)) => dst.logprob = Some(b),
        _ => {}
    }
    if sub.top_logprobs.is_empty() {
        return;
    }
    if dst.top_logprobs.is_empty() {
        core::mem::swap(&mut dst.top_logprobs, &mut sub.top_logprobs);
        core::mem::swap(&mut dst.top_candidates, &mut sub.top_candidates);
        return;
    }
    let (dst_kind, dst_score) = distribution_margin_score(&dst.top_logprobs);
    let (sub_kind, sub_score) = distribution_margin_score(&sub.top_logprobs);
    let sub_more_uncertain =
        (sub_kind > dst_kind) || (sub_kind == dst_kind && sub_score < dst_score);
    if sub_more_uncertain {
        core::mem::swap(&mut dst.top_logprobs, &mut sub.top_logprobs);
        core::mem::swap(&mut dst.top_candidates, &mut sub.top_candidates);
    }
}

pub(crate) fn decode_finish_reason(raw: &str) -> FinishReason {
    match raw {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "content_filter" => FinishReason::ContentFilter,
        "tool_calls" => FinishReason::ToolCalls,
        _ => FinishReason::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_event_implements_drop_and_scrubs_full_capacity_without_unsafe() {
        assert!(core::mem::needs_drop::<TokenEvent>());
        assert!(core::mem::needs_drop::<CandidateToken>());

        let mut ev = TokenEvent::default();
        ev.text = String::with_capacity(64);
        ev.text.push_str("CONFINED_FRAGMENT_ALPHA");
        ev.logprob = Some(-0.25);
        ev.top_logprobs = Vec::with_capacity(8);
        ev.top_logprobs.extend_from_slice(&[-0.25, -1.5, -2.75]);
        ev.top_candidates = Vec::with_capacity(4);
        let mut cand_str = String::with_capacity(32);
        cand_str.push_str("CANDIDATE_SECRET");
        ev.top_candidates.push(CandidateToken {
            token: cand_str,
            logprob: -0.25,
        });

        ev.scrub();
        assert!(ev.text.is_empty());
        assert_eq!(ev.text.capacity(), 0);
        assert_eq!(ev.logprob, None);
        assert!(ev.top_logprobs.is_empty());
        assert_eq!(ev.top_logprobs.capacity(), 0);
        assert!(ev.top_candidates.is_empty());
        assert_eq!(ev.top_candidates.capacity(), 0);
        // Dropping `ev` invokes `impl Drop for TokenEvent` in O(1) idempotently.
        drop(ev);

        let mut merged = ServerTimings {
            tokens_cached: Some(128),
            truncated: Some(false),
            ..ServerTimings::default()
        };
        merged.merge_from(ServerTimings {
            prompt_ms: Some(12.345),
            predicted_ms: Some(45.6),
            predicted_per_token_ms: Some(15.2),
            predicted_per_second: Some(65.789),
            tokens_evaluated: Some(19),
            tokens_predicted: Some(3),
            ..ServerTimings::default()
        });
        assert_eq!(merged.tokens_cached, Some(128));
        assert_eq!(merged.tokens_evaluated, Some(19));
        assert_eq!(merged.truncated, Some(false));
        assert_eq!(merged.tokens_predicted, Some(3));
        assert_eq!(merged.prompt_us(), Some(12_345));
        assert_eq!(merged.predicted_us(), Some(45_600));
        assert_eq!(merged.predicted_per_token_us(), Some(15_200));
        assert_eq!(merged.predicted_per_second_milli(), Some(65_789));
        assert_eq!(FinishReason::Stop.as_ascii_label(), "stop");
        assert_eq!(FinishReason::Length.as_ascii_label(), "length");

        // Extreme finite floats saturate cleanly without overflowing to None, and merge_from
        // rejects non-finite or negative incoming floats without clobbering valid values.
        merged.merge_from(ServerTimings {
            prompt_ms: Some(f64::NAN),
            predicted_ms: Some(-5.0),
            predicted_per_token_ms: Some(f64::INFINITY),
            predicted_per_second: Some(f64::MAX),
            ..ServerTimings::default()
        });
        assert_eq!(merged.prompt_us(), Some(12_345));
        assert_eq!(merged.predicted_us(), Some(45_600));
        assert_eq!(merged.predicted_per_token_us(), Some(15_200));
        assert_eq!(merged.predicted_per_second_milli(), Some(u64::MAX));

        let mut extreme_ev = TokenEvent::default();
        extreme_ev.logprob = Some(-f64::MAX);
        assert_eq!(extreme_ev.logprob_milli_nats(), Some(i32::MIN));
        extreme_ev.logprob = Some(f64::MAX);
        assert_eq!(extreme_ev.logprob_milli_nats(), Some(i32::MAX));
        extreme_ev.logprob = Some(f64::NAN);
        assert_eq!(extreme_ev.logprob_milli_nats(), None);
    }
}
