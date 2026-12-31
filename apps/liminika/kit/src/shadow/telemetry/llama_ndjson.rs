// name: apps/liminika/kit/src/shadow/telemetry/llama_ndjson.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Production cold-path unified RFC 8259 NDJSON telemetry formatter for public `Shadow` x `Llama`
//! turns (`feature = "llama"`, `0` float, `0` direct OS I/O, `0` arbitrary user strings, `0` PII).
//!
//! Keeps the core `56 B` hot-path POD (`liminika_shadow::PublicShadowTelemetryEvent`) completely
//! unchanged while joining public `Shadow` turn metrics, resolved budget contraction flags,
//! client transport timings, quantized integer server timings, optional off-timer `0x0403`
//! [`Level1ReplayReport`] summaries, and optional anonymous numeric [`PublicHostAxisSnapshot`]
//! readings on `step_seq`.
//!
//! # `INV-09` Compile-Time Confinement
//! Confined turn types cannot be passed into [`UnifiedLlamaTurnTelemetry`] or
//! [`format_unified_llama_turn_ndjson`]:
//!
//! ```compile_fail,E0308
//! use liminika_kit::{UnifiedLlamaTurnTelemetry, format_unified_llama_turn_ndjson};
//! use liminika_llama::ConfinedTurnResult;
//!
//! fn reject_confined(confined: &ConfinedTurnResult) {
//!     let input = UnifiedLlamaTurnTelemetry::new(confined);
//!     let _ = format_unified_llama_turn_ndjson(&input);
//! }
//! ```
//!
//! ```compile_fail,E0308
//! use liminika_kit::{UnifiedLlamaTurnTelemetry, format_unified_llama_turn_ndjson};
//! use liminika_shadow::ConfinedContinuationPlan;
//!
//! fn reject_confined_plan(plan: &ConfinedContinuationPlan) {
//!     let input = UnifiedLlamaTurnTelemetry::new(plan);
//!     let _ = format_unified_llama_turn_ndjson(&input);
//! }
//! ```
//!
//! ```compile_fail,E0308
//! use liminika_kit::{ConfinedRetainedZone, ShadowLlamaTurnOutcome, UnifiedLlamaTurnTelemetry};
//!
//! fn reject_confined_retained_zone(
//!     outcome: &ShadowLlamaTurnOutcome,
//!     zone: &ConfinedRetainedZone,
//! ) {
//!     let _ = UnifiedLlamaTurnTelemetry::new(outcome).with_retained_stats(zone);
//! }
//! ```

use core::fmt::Write as _;

use liminika_llama::LlamaClientError;
use liminika_runtime::Level1ReplayReport;

use crate::error::KitError;
use crate::shadow::control::{
    PublicHostAxisSnapshot, PublicRetainedStatsSnapshot, ShadowAblationStage,
    ShadowLlamaTurnOutcome,
};
use crate::shadow::telemetry::format::ColdTelemetrySink;

/// Current schema version for unified public `Shadow` x `Llama` NDJSON telemetry records (`1`).
pub const UNIFIED_LLAMA_TELEMETRY_SCHEMA_VERSION: u32 = 1;

/// Mechanical separation between vanilla runtime evaluation (`BaseVanilla`: zero external
/// teacher contours, zero pre-baked contours, zero manual deny-term or answer-key injection) and
/// add-on full-stack runs (`FullStack`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EvaluationTier {
    /// Vanilla runtime profile forbidding manual deny-term injection and manual retained digests.
    #[default]
    BaseVanilla = 0,
    /// Full add-on profile permitting external contours and explicit manual expansion directives.
    FullStack = 1,
}

impl EvaluationTier {
    /// Returns the static lowercase ASCII identifier emitted into unified NDJSON telemetry.
    #[inline]
    #[must_use]
    pub const fn as_ascii_label(self) -> &'static str {
        match self {
            Self::BaseVanilla => "base_vanilla",
            Self::FullStack => "full_stack",
        }
    }

    /// Parses a strict lowercase ASCII evaluation tier identifier (`"base_vanilla"` or
    /// `"full_stack"`), failing closed (`None`) on any unknown string.
    #[inline]
    #[must_use]
    pub fn parse_ascii_label(raw: &str) -> Option<Self> {
        match raw {
            "base_vanilla" => Some(Self::BaseVanilla),
            "full_stack" => Some(Self::FullStack),
            _ => None,
        }
    }

    /// Fail-closed non-cheating guard enforcing that [`Self::BaseVanilla`] turns never accept
    /// manual `deny_guard_terms` overrides or manual `expand_retained_digests` lists.
    ///
    /// # Errors
    /// Returns [`KitError::Llama`] (`InvalidRequest`) when `self == BaseVanilla` and either count
    /// is non-zero.
    #[inline]
    pub const fn validate_turn_inputs(
        self,
        explicit_deny_terms_len: usize,
        manual_expand_digests_len: usize,
    ) -> Result<(), KitError> {
        if matches!(self, Self::BaseVanilla)
            && (explicit_deny_terms_len > 0 || manual_expand_digests_len > 0)
        {
            return Err(KitError::Llama(LlamaClientError::InvalidRequest));
        }
        Ok(())
    }
}

/// Borrowed strictly public bundle formatted into one RFC 8259 NDJSON telemetry line.
#[derive(Debug, Clone, Copy)]
pub struct UnifiedLlamaTurnTelemetry<'a> {
    /// Completed strictly public `Shadow` x `Llama` turn outcome.
    pub outcome: &'a ShadowLlamaTurnOutcome,
    /// Evaluation capability tier stamped into every unified NDJSON line.
    pub evaluation_tier: EvaluationTier,
    /// Optional off-timer `0x0403` Level-1 replay verification summary.
    pub replay_report: Option<&'a Level1ReplayReport>,
    /// Optional anonymous numeric public host-axis reading (`0` device names, `0` PII).
    pub host_axis: Option<&'a PublicHostAxisSnapshot>,
    /// Optional strictly public `4^d` folded retained store statistics (`0` confined bits).
    pub retained_stats: Option<&'a PublicRetainedStatsSnapshot>,
}

impl<'a> UnifiedLlamaTurnTelemetry<'a> {
    /// Constructs a unified telemetry input from a strictly public [`ShadowLlamaTurnOutcome`]
    /// defaulting to [`EvaluationTier::BaseVanilla`].
    #[inline]
    #[must_use]
    pub const fn new(outcome: &'a ShadowLlamaTurnOutcome) -> Self {
        Self {
            outcome,
            evaluation_tier: EvaluationTier::BaseVanilla,
            replay_report: None,
            host_axis: None,
            retained_stats: None,
        }
    }

    /// Stamps the explicit [`EvaluationTier`] onto this unified telemetry record.
    #[inline]
    #[must_use]
    pub const fn with_evaluation_tier(mut self, tier: EvaluationTier) -> Self {
        self.evaluation_tier = tier;
        self
    }

    /// Attaches an optional off-timer `0x0403` [`Level1ReplayReport`].
    #[inline]
    #[must_use]
    pub const fn with_replay_report(mut self, report: &'a Level1ReplayReport) -> Self {
        self.replay_report = Some(report);
        self
    }

    /// Attaches an optional anonymous numeric [`PublicHostAxisSnapshot`].
    #[inline]
    #[must_use]
    pub const fn with_host_axis(mut self, host_axis: &'a PublicHostAxisSnapshot) -> Self {
        self.host_axis = Some(host_axis);
        self
    }

    /// Attaches optional strictly public `4^d` retained store statistics (`INV-09`: public only).
    #[inline]
    #[must_use]
    pub const fn with_retained_stats(
        mut self,
        retained_stats: &'a PublicRetainedStatsSnapshot,
    ) -> Self {
        self.retained_stats = Some(retained_stats);
        self
    }
}

fn push_opt_u64(out: &mut String, val: Option<u64>) {
    match val {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

fn push_opt_u32(out: &mut String, val: Option<u32>) {
    match val {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

fn push_opt_u16(out: &mut String, val: Option<u16>) {
    match val {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

fn push_opt_u8(out: &mut String, val: Option<u8>) {
    match val {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

fn push_opt_i32(out: &mut String, val: Option<i32>) {
    match val {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

fn push_opt_bool(out: &mut String, val: Option<bool>) {
    match val {
        Some(true) => out.push_str("true"),
        Some(false) => out.push_str("false"),
        None => out.push_str("null"),
    }
}

fn push_opt_ascii_label(out: &mut String, val: Option<&'static str>) {
    match val {
        Some(s) => {
            out.push('"');
            out.push_str(s);
            out.push('"');
        }
        None => out.push_str("null"),
    }
}

/// Formats a strictly public [`UnifiedLlamaTurnTelemetry`] bundle into a single-line RFC 8259
/// JSON object joined on `step_seq`.
///
/// By construction, only fixed-width integers, booleans, `null`, and static lowercase ASCII
/// enum labels enter this formatter (`0` prompt text, `0` completion text, `0` host paths, `0`
/// hardware model strings).
#[must_use]
pub fn format_unified_llama_turn_ndjson(input: &UnifiedLlamaTurnTelemetry<'_>) -> String {
    let sh = &input.outcome.shadow;
    let ev = &sh.event;
    let plan = sh.effective_plan;
    let inf = &input.outcome.inference;
    let tr = inf.transport;
    let lat = inf.latency_sample;
    let srv = inf.server_timings;
    let stage_label = ShadowAblationStage::from_code(ev.ablation_code)
        .map_or("unknown", ShadowAblationStage::as_ascii_label);

    let mut out = String::with_capacity(1_024);
    let _ = write!(
        out,
        concat!(
            "{{\"schema_version\":{},\"record_kind\":\"shadow_llama_turn\",",
            "\"evaluation_tier\":\"{}\",",
            "\"step_seq\":{},\"ablation_code\":{},\"ablation_stage\":\"{}\",",
            "\"decision\":\"{}\",\"lacuna\":\"{}\",\"active_width\":{},",
            "\"max_depth_reached\":{},\"expanded_nodes\":{},\"pruned_nodes\":{},",
            "\"winner_effective_cost\":{},\"cost_margin\":{},\"tukey\":\"{}\",",
            "\"mediate_friction_q7\":{},\"denied_overlap_units\":{},",
            "\"pareto_frontier_count\":{},\"stable_prefix_digest\":{},\"flags\":{},",
            "\"runtime_committed\":{},\"sector_prior_hit\":{},",
            "\"effective_expand_width\":{},\"effective_expand_depth\":{},",
            "\"effective_max_nodes\":{},\"budget_contracted\":{},\"pressure_contracted\":{},",
            "\"attempts\":{},\"rewinds_performed\":{},",
            "\"aborted_attempts\":{},\"aborted_elapsed_ms\":{},",
            "\"aborted_events_emitted\":{},\"aborted_body_bytes\":{},",
            "\"transient_retry_count\":{},\"transient_retry_elapsed_ms\":{},\"total_elapsed_ms\":{},",
            "\"kv_tainted_by_confined\":{},\"cache_prompt_forced_off\":{},",
            "\"kv_prefix_reused\":{},\"top_candidates_observed\":{},",
            "\"http_status\":{},\"elapsed_ms\":{},\"events_emitted\":{},",
            "\"body_bytes\":{},\"aborted_early\":{},\"saw_terminal_marker\":{},",
            "\"id_slot_consistent\":{},",
            "\"latency_pressure_q15\":{},\"latency_headroom_q7\":{},",
            "\"latency_pressured\":{},\"latency_ceiling_or_fault\":{}"
        ),
        UNIFIED_LLAMA_TELEMETRY_SCHEMA_VERSION,
        input.evaluation_tier.as_ascii_label(),
        ev.step_seq,
        ev.ablation_code,
        stage_label,
        ev.decision_kind.as_ascii_label(),
        ev.lacuna_label(),
        ev.active_width,
        ev.max_depth_reached,
        ev.expanded_nodes,
        ev.pruned_nodes,
        ev.winner_effective_cost,
        ev.cost_margin,
        ev.tukey_label(),
        ev.mediate_friction_q7,
        ev.denied_overlap_units,
        ev.pareto_frontier_count,
        ev.stable_prefix_digest,
        ev.flags,
        sh.runtime_committed,
        sh.sector_prior_hit,
        plan.expand_width_cap(),
        plan.expand_depth_cap(),
        plan.max_nodes(),
        plan.budget_contracted(),
        plan.pressure_contracted(),
        inf.attempts,
        inf.rewinds_performed,
        inf.aborted_attempts,
        inf.aborted_elapsed_ms,
        inf.aborted_events_emitted,
        inf.aborted_body_bytes,
        inf.transient_retry_count,
        inf.transient_retry_elapsed_ms,
        inf.total_elapsed_ms,
        inf.kv_tainted_by_confined,
        inf.cache_prompt_forced_off,
        inf.kv_prefix_reused,
        inf.top_candidates_observed,
        tr.status,
        tr.elapsed_ms,
        tr.events_emitted,
        tr.body_bytes,
        tr.aborted_early,
        tr.saw_terminal_marker,
        tr.id_slot_consistent,
        lat.pressure_q15,
        lat.headroom_q7,
        lat.pressured,
        lat.ceiling_or_fault,
    );

    out.push_str(",\"ttft_ms\":");
    push_opt_u32(&mut out, tr.ttft_ms);
    out.push_str(",\"mean_itl_ms\":");
    push_opt_u32(&mut out, tr.mean_itl_ms);
    out.push_str(",\"observed_id_slot\":");
    push_opt_u32(&mut out, tr.observed_id_slot);
    out.push_str(",\"finish_reason\":");
    push_opt_ascii_label(&mut out, tr.finish_reason.map(|r| r.as_ascii_label()));
    out.push_str(",\"last_token_logprob_milli\":");
    push_opt_i32(&mut out, inf.last_token_logprob_milli);

    out.push_str(",\"server_prompt_us\":");
    push_opt_u64(&mut out, srv.and_then(|s| s.prompt_us()));
    out.push_str(",\"server_predicted_us\":");
    push_opt_u64(&mut out, srv.and_then(|s| s.predicted_us()));
    out.push_str(",\"server_predicted_per_token_us\":");
    push_opt_u64(&mut out, srv.and_then(|s| s.predicted_per_token_us()));
    out.push_str(",\"server_predicted_per_second_milli\":");
    push_opt_u64(&mut out, srv.and_then(|s| s.predicted_per_second_milli()));
    out.push_str(",\"server_tokens_cached\":");
    push_opt_u32(&mut out, srv.and_then(|s| s.tokens_cached));
    out.push_str(",\"server_tokens_evaluated\":");
    push_opt_u32(&mut out, srv.and_then(|s| s.tokens_evaluated));
    out.push_str(",\"server_tokens_predicted\":");
    push_opt_u32(&mut out, srv.and_then(|s| s.tokens_predicted));
    out.push_str(",\"server_truncated\":");
    push_opt_bool(&mut out, srv.and_then(|s| s.truncated));

    out.push_str(",\"replay_verified\":");
    push_opt_bool(&mut out, input.replay_report.map(|r| r.deterministic_match));
    out.push_str(",\"replay_steps_checked\":");
    push_opt_u64(
        &mut out,
        input.replay_report.map(|r| r.steps_replayed as u64),
    );
    out.push_str(",\"replay_first_divergence_step\":");
    push_opt_u64(
        &mut out,
        input
            .replay_report
            .and_then(|r| r.first_divergence.map(|c| c.step_index)),
    );

    let host = input.host_axis;
    out.push_str(",\"host_headroom_q7\":");
    push_opt_u8(&mut out, host.and_then(|h| h.effective_headroom_q7()));
    out.push_str(",\"host_pressured\":");
    push_opt_bool(&mut out, host.map(|h| h.any_observed_pressure));
    out.push_str(",\"host_ceiling_or_fault\":");
    push_opt_bool(&mut out, host.map(|h| h.ceiling_or_fault));
    out.push_str(",\"host_device_mem_used_mib\":");
    push_opt_u32(&mut out, host.and_then(|h| h.device_mem_used_mib));
    out.push_str(",\"host_device_mem_total_mib\":");
    push_opt_u32(&mut out, host.and_then(|h| h.device_mem_total_mib));
    out.push_str(",\"host_temp_c\":");
    push_opt_u16(&mut out, host.and_then(|h| h.host_temp_c));
    out.push_str(",\"host_ram_used_mib\":");
    push_opt_u32(&mut out, host.and_then(|h| h.ram_used_mib));
    out.push_str(",\"host_ram_total_mib\":");
    push_opt_u32(&mut out, host.and_then(|h| h.ram_total_mib));

    let ret = input.retained_stats;
    out.push_str(",\"retained_total_nodes_stored\":");
    push_opt_u64(&mut out, ret.map(|r| r.total_nodes_stored));
    out.push_str(",\"retained_cold_leaf_count\":");
    push_opt_u64(&mut out, ret.map(|r| r.cold_leaf_count));
    out.push_str(",\"retained_folded_rollup_nodes\":");
    push_opt_u64(&mut out, ret.map(|r| r.folded_rollup_nodes));
    out.push_str(",\"retained_active_leaf_records\":");
    push_opt_u32(&mut out, ret.map(|r| r.active_leaf_records));
    out.push_str(",\"retained_total_records_appended\":");
    push_opt_u64(&mut out, ret.map(|r| r.total_records_appended));
    out.push_str(",\"retained_frontier_ref_count\":");
    push_opt_u16(&mut out, ret.map(|r| r.frontier_ref_count));
    out.push_str(",\"retained_max_active_depth\":");
    push_opt_u8(&mut out, ret.map(|r| r.max_active_depth));
    out.push_str(",\"retained_active_constraint_scopes\":");
    push_opt_u32(&mut out, ret.map(|r| r.active_constraint_scopes));
    out.push_str(",\"retained_turn_expanded_nodes\":");
    push_opt_u16(&mut out, ret.map(|r| r.turn_expanded_nodes));
    out.push_str(",\"retained_turn_admitted_slots\":");
    push_opt_u16(&mut out, ret.map(|r| r.turn_admitted_slots));
    out.push_str(",\"retained_turn_filtered_out_records\":");
    push_opt_u32(&mut out, ret.map(|r| r.turn_filtered_out_records));

    out.push('}');
    out
}

/// Formats and emits one unified public `Shadow` x `Llama` NDJSON record into `sink` with
/// `INV-11` capacity preflighting and explicit flush, returning the emitted byte length.
///
/// # Errors
/// Returns [`KitError`] fail-closed if `sink` rejects capacity, line emission, or flush.
pub fn emit_unified_llama_turn_ndjson(
    sink: &mut dyn ColdTelemetrySink,
    input: &UnifiedLlamaTurnTelemetry<'_>,
) -> Result<usize, KitError> {
    let line = format_unified_llama_turn_ndjson(input);
    let len = line.len();
    sink.check_capacity(len)?;
    sink.emit_ndjson_line(&line)?;
    sink.flush()?;
    Ok(len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluation_tier_parses_strictly_and_blocks_base_vanilla_manual_injection() {
        assert_eq!(EvaluationTier::default(), EvaluationTier::BaseVanilla);
        assert_eq!(EvaluationTier::BaseVanilla.as_ascii_label(), "base_vanilla");
        assert_eq!(EvaluationTier::FullStack.as_ascii_label(), "full_stack");
        assert_eq!(
            EvaluationTier::parse_ascii_label("base_vanilla"),
            Some(EvaluationTier::BaseVanilla)
        );
        assert_eq!(
            EvaluationTier::parse_ascii_label("full_stack"),
            Some(EvaluationTier::FullStack)
        );
        assert_eq!(EvaluationTier::parse_ascii_label("vanilla"), None);
        assert_eq!(EvaluationTier::parse_ascii_label(""), None);

        assert!(
            EvaluationTier::BaseVanilla
                .validate_turn_inputs(0, 0)
                .is_ok()
        );
        assert_eq!(
            EvaluationTier::BaseVanilla.validate_turn_inputs(1, 0),
            Err(KitError::Llama(LlamaClientError::InvalidRequest))
        );
        assert_eq!(
            EvaluationTier::BaseVanilla.validate_turn_inputs(0, 1),
            Err(KitError::Llama(LlamaClientError::InvalidRequest))
        );
        assert!(EvaluationTier::FullStack.validate_turn_inputs(3, 2).is_ok());
    }
}
