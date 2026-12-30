// name: apps/liminika/llama/src/arbitration.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Public 3-stage stream-arbitrated turn orchestration extracted from [`crate::client`]
//! (`0 std::net`, `0 std::time`, `0 unsafe`, `0` float, `0` external deps).
//!
//! Enforces:
//! - Strictly public [`PublicStreamArbiter`] typing (compile-time exclusion of confined arbiters),
//! - Single committed-text SSOT inside [`PublicStreamArbiter`] (zero double accumulation) plus
//!   mandatory EOF / `[DONE]` / `stop: true` final inspection via [`PublicStreamArbiter::finalize_stream`],
//! - `DynamicTail`-only rewind hooks preserving `StablePrefix` (`system_prompt`, `slot_id`,
//!   `cache_prompt`, `n_keep`, `force_no_cache`, and `commit_plan`) across bounded rewinds,
//! - Fail-closed rejection of no-op / byte-identical repacks and control-token stitching on
//!   `AppendPartialPrefix`,
//! - Shared single logical-turn wall-clock deadline across retries and bounded rewinds,
//! - Exactly one [`liminika_llm::diagnostics::LatencyPressureFilter`] EMA observation per logical
//!   turn plus pure-integer aggregation of early-aborted attempt costs.

use liminika_llm::confinement::{PackScope, PublicText};
use liminika_llm::diagnostics::EventSink;
use liminika_llm::http::StreamControl;
use liminika_llm::json_stream::{FinishReason, ServerTimings};
use liminika_llm::packer::{
    BudgetHint, PackCandidate, PublicPackedContext, ScopedPackOutcome, truncate_to_budget,
};
use liminika_llm::stream_arbiter::{ArbiterAbortReason, ArbiterAction, PublicStreamArbiter};
use liminika_llm::wire::{
    GuidedPrefill, PublicCompletionRequest, validate_appended_partial_prefix,
};
use liminika_llm::wire_error::WireDialect;
use liminika_runtime::EgressPermit;

use crate::client::{
    LlamaSidecarClient, OutboundPayload, is_latency_fault, merge_server_timings,
    take_next_attempt_permit,
};
use crate::error::{HttpError, LlamaClientError};
use crate::loopback_target_to_endpoint;
use crate::session::{
    CompletionResumeMode, LoopbackAttemptPermit, MAX_TRANSIENT_RETRIES, PublicArbitratedTurnInput,
    PublicRewindContext, PublicTurnFailureTelemetry, PublicTurnResult, StreamTransport,
    TransportObservation, TransportTurnTiming,
};

impl<T: StreamTransport> LlamaSidecarClient<T> {
    /// Executes a public turn under [`PublicStreamArbiter`]:
    /// if Stage 3 emits [`ArbiterAction::EarlyAbortAndRepack`], the active socket is cut
    /// immediately (`StreamControl::AbortEarly`), candidates are repacked with
    /// `PackPriority::GuardRequired` strictly under `PackScope::PublicOnly`, and generation
    /// retries within the bounded rewind budget (`<= 2`) and single shared turn deadline.
    pub fn run_public_arbitrated_turn<F, S>(
        &mut self,
        base_request: &PublicCompletionRequest,
        candidates: &[PackCandidate],
        arbiter: &mut PublicStreamArbiter,
        permit: EgressPermit,
        token_counter: F,
        sink: &mut S,
    ) -> Result<PublicTurnResult, LlamaClientError>
    where
        F: FnMut(&str) -> usize,
        S: EventSink,
    {
        self.run_public_arbitrated_turn_with_prefix(
            PublicArbitratedTurnInput {
                request: base_request,
                prefix_hint: None,
                candidates,
            },
            arbiter,
            permit,
            token_counter,
            sink,
        )
    }

    /// Executes an arbitrated public turn with optional Public-only 1-slot `StablePrefix` KV
    /// sharing ([`crate::PublicStablePrefixHint`]) and non-destructive guard-priority repacking.
    pub fn run_public_arbitrated_turn_with_prefix<F, S>(
        &mut self,
        input: PublicArbitratedTurnInput<'_>,
        arbiter: &mut PublicStreamArbiter,
        permit: EgressPermit,
        mut token_counter: F,
        sink: &mut S,
    ) -> Result<PublicTurnResult, LlamaClientError>
    where
        F: FnMut(&str) -> usize,
        S: EventSink,
    {
        let candidates = input.candidates;
        self.run_public_arbitrated_turn_with_rewind(
            input.request,
            input.prefix_hint,
            arbiter,
            permit,
            |ctx, arb, ev_sink| {
                let repacked = arb.build_guard_recovery_pack(
                    ctx.budget_hint,
                    candidates,
                    &mut token_counter,
                    ev_sink,
                );
                let ScopedPackOutcome::Public { context, .. } = repacked else {
                    return None;
                };
                Some(merge_guard_repack_with_dynamic_tail(
                    context,
                    ctx.previous_dynamic_tail,
                    ctx.budget_hint,
                    &mut token_counter,
                ))
            },
            sink,
        )
    }

    /// Executes an arbitrated public turn with an explicit `DynamicTail`-only rewind callback.
    ///
    /// Type-system contract: `on_rewind` returns solely `Option<PublicPackedContext>`
    /// (`DynamicTail`), guaranteeing `StablePrefix` (`system_prompt`, `slot_id`, `cache_prompt`,
    /// `n_keep`, `force_no_cache`, and the prefix `commit_plan`) remains bit-for-bit invariant
    /// across bounded rewinds. Returning `None`, an empty tail without prefix progress, or a
    /// byte-identical tail without prefix progress fails closed immediately to prevent deterministic
    /// greedy retry loops.
    pub fn run_public_arbitrated_turn_with_rewind<R, S>(
        &mut self,
        base_request: &PublicCompletionRequest,
        prefix_hint: Option<crate::PublicStablePrefixHint>,
        arbiter: &mut PublicStreamArbiter,
        permit: EgressPermit,
        mut on_rewind: R,
        sink: &mut S,
    ) -> Result<PublicTurnResult, LlamaClientError>
    where
        R: FnMut(
            &PublicRewindContext<'_>,
            &PublicStreamArbiter,
            &mut S,
        ) -> Option<PublicPackedContext>,
        S: EventSink,
    {
        self.public_session.last_public_failure = None;
        if !permit.is_public_only() {
            self.public_session.last_public_failure = Some(PublicTurnFailureTelemetry {
                abort_reason: ArbiterAbortReason::PermitDenied,
                ..PublicTurnFailureTelemetry::default()
            });
            return Err(LlamaClientError::FailClosedAborted);
        }
        arbiter.reset_for_new_turn();
        let endpoint = loopback_target_to_endpoint(base_request.target)?;
        let kv_tainted = self.is_kv_tainted();
        let prepared = self.public_session.kv_prefix.prepare_public_request(
            base_request,
            prefix_hint,
            kv_tainted,
        )?;
        let mut active_req = prepared.request;
        let force_no_cache = prepared.force_no_cache;
        let commit_plan = prepared.commit_plan;
        let cache_prompt_forced_off = force_no_cache || !active_req.cache_prompt;
        let keep_committed = self.config.resume_mode == CompletionResumeMode::AppendPartialPrefix
            && active_req.dialect == WireDialect::NativeCompletion;
        let turn_budget_ms = self.transport.turn_deadline_ms();
        let mut attempt_state = ArbitratedAttemptState {
            spent_turn_ms: 0,
            transient_retry_count: 0,
            transient_retry_elapsed_ms: 0,
            permit_slot: Some(LoopbackAttemptPermit::Public(permit)),
            total_attempts: 0,
            permit_denied: false,
            last_failed_attempt_ms: 0,
        };
        let mut rewinds_performed = 0u8;
        let mut aborted_attempts = 0u8;
        let mut aborted_elapsed_ms = 0u32;
        let mut aborted_events_emitted = 0u32;
        let mut aborted_body_bytes = 0u64;
        let mut any_slot_drift = false;
        let mut last_committed_len = 0usize;

        loop {
            if let Some(total) = turn_budget_ms
                && total.saturating_sub(attempt_state.spent_turn_ms) == 0
            {
                self.public_session
                    .kv_prefix
                    .invalidate_for_slot(active_req.slot_id);
                let _ = self.record_latency(None, None, true, PackScope::PublicOnly, sink);
                self.public_session.last_public_failure = Some(PublicTurnFailureTelemetry {
                    attempts: attempt_state.total_attempts,
                    rewinds_performed,
                    aborted_attempts,
                    aborted_elapsed_ms,
                    transient_retry_count: attempt_state.transient_retry_count,
                    transient_retry_elapsed_ms: attempt_state.transient_retry_elapsed_ms,
                    total_elapsed_ms: aborted_elapsed_ms
                        .saturating_add(attempt_state.transient_retry_elapsed_ms),
                    abort_reason: ArbiterAbortReason::None,
                    cache_prompt_forced_off,
                });
                return Err(LlamaClientError::TurnDeadlineExceeded);
            }

            let plain_body = if self.auth_token.is_some() {
                None
            } else {
                match active_req.encode_json_body(force_no_cache) {
                    Ok(b) => Some(b),
                    Err(err) => {
                        self.public_session
                            .kv_prefix
                            .invalidate_for_slot(active_req.slot_id);
                        return Err(LlamaClientError::from(err));
                    }
                }
            };
            let confined_body = if self.auth_token.is_some() {
                match active_req.encode_confined_wire_body(force_no_cache) {
                    Ok(b) => Some(b),
                    Err(err) => {
                        self.public_session
                            .kv_prefix
                            .invalidate_for_slot(active_req.slot_id);
                        return Err(LlamaClientError::from(err));
                    }
                }
            } else {
                None
            };
            let payload = match (&plain_body, &confined_body) {
                (Some(b), _) => OutboundPayload::Plain(b),
                (_, Some(c)) => OutboundPayload::Confined(c),
                (None, None) => {
                    self.public_session
                        .kv_prefix
                        .invalidate_for_slot(active_req.slot_id);
                    return Err(LlamaClientError::InvalidRequest);
                }
            };

            let attempt = self.run_arbitrated_attempt_with_retries(
                ArbitratedAttemptRequest {
                    endpoint,
                    payload,
                    dialect: active_req.dialect,
                    turn_budget_ms,
                },
                &mut attempt_state,
                arbiter,
                sink,
            );
            drop(confined_body);

            let mut out = match attempt {
                Ok(v) => v,
                Err(err) => {
                    let failed_ms = attempt_state.last_failed_attempt_ms;
                    let abort_reason = if attempt_state.permit_denied {
                        ArbiterAbortReason::PermitDenied
                    } else {
                        ArbiterAbortReason::None
                    };
                    self.public_session
                        .kv_prefix
                        .invalidate_for_slot(active_req.slot_id);
                    if is_latency_fault(&err) {
                        let _ = self.record_latency(None, None, true, PackScope::PublicOnly, sink);
                    }
                    self.public_session.last_public_failure = Some(PublicTurnFailureTelemetry {
                        attempts: attempt_state.total_attempts,
                        rewinds_performed,
                        aborted_attempts,
                        aborted_elapsed_ms,
                        transient_retry_count: attempt_state.transient_retry_count,
                        transient_retry_elapsed_ms: attempt_state.transient_retry_elapsed_ms,
                        total_elapsed_ms: aborted_elapsed_ms
                            .saturating_add(attempt_state.transient_retry_elapsed_ms)
                            .saturating_add(failed_ms),
                        abort_reason,
                        cache_prompt_forced_off,
                    });
                    return Err(err);
                }
            };

            if !out.fail_closed && out.pending_repack.is_none() {
                match arbiter.finalize_stream(sink) {
                    ArbiterAction::Continue => {}
                    ArbiterAction::EarlyAbortAndRepack(hint) => {
                        out.pending_repack = Some(hint);
                        out.deny_guard_triggered = true;
                    }
                    ArbiterAction::FailClosedAbort => {
                        out.fail_closed = true;
                    }
                }
            }

            if out.fail_closed {
                aborted_attempts = aborted_attempts.saturating_add(1);
                aborted_elapsed_ms = aborted_elapsed_ms.saturating_add(out.timing.elapsed_ms);
                self.public_session
                    .kv_prefix
                    .invalidate_for_slot(active_req.slot_id);
                // Semantic arbiter abort is not a transport/server latency fault (`faulted = false`).
                let _ = self.record_latency(
                    out.timing.ttft_ms,
                    out.timing.mean_itl_ms,
                    false,
                    PackScope::PublicOnly,
                    sink,
                );
                self.public_session.last_public_failure = Some(PublicTurnFailureTelemetry {
                    attempts: attempt_state.total_attempts,
                    rewinds_performed,
                    aborted_attempts,
                    aborted_elapsed_ms,
                    transient_retry_count: attempt_state.transient_retry_count,
                    transient_retry_elapsed_ms: attempt_state.transient_retry_elapsed_ms,
                    total_elapsed_ms: aborted_elapsed_ms
                        .saturating_add(attempt_state.transient_retry_elapsed_ms),
                    abort_reason: arbiter.downward().last_abort_reason(),
                    cache_prompt_forced_off,
                });
                return Err(LlamaClientError::FailClosedAborted);
            }

            if let Some(repack_hint) = out.pending_repack {
                rewinds_performed = rewinds_performed.saturating_add(1);
                aborted_attempts = aborted_attempts.saturating_add(1);
                aborted_elapsed_ms = aborted_elapsed_ms.saturating_add(out.timing.elapsed_ms);
                aborted_events_emitted =
                    aborted_events_emitted.saturating_add(out.timing.stream.events_emitted);
                aborted_body_bytes =
                    aborted_body_bytes.saturating_add(out.timing.stream.body_bytes as u64);
                attempt_state.spent_turn_ms = attempt_state
                    .spent_turn_ms
                    .saturating_add(u64::from(out.timing.elapsed_ms));
                if !out.timing.stream.id_slot_consistent {
                    any_slot_drift = true;
                }

                if let Some(total) = turn_budget_ms
                    && total.saturating_sub(attempt_state.spent_turn_ms) == 0
                {
                    self.public_session
                        .kv_prefix
                        .invalidate_for_slot(active_req.slot_id);
                    let _ = self.record_latency(
                        out.timing.ttft_ms,
                        out.timing.mean_itl_ms,
                        true,
                        PackScope::PublicOnly,
                        sink,
                    );
                    self.public_session.last_public_failure = Some(PublicTurnFailureTelemetry {
                        attempts: attempt_state.total_attempts,
                        rewinds_performed,
                        aborted_attempts,
                        aborted_elapsed_ms,
                        transient_retry_count: attempt_state.transient_retry_count,
                        transient_retry_elapsed_ms: attempt_state.transient_retry_elapsed_ms,
                        total_elapsed_ms: aborted_elapsed_ms
                            .saturating_add(attempt_state.transient_retry_elapsed_ms),
                        abort_reason: arbiter.downward().last_abort_reason(),
                        cache_prompt_forced_off,
                    });
                    return Err(LlamaClientError::TurnDeadlineExceeded);
                }

                let prev_tail_text = active_req
                    .packed_context
                    .as_ref()
                    .map(|p| p.text.as_str().to_owned());
                let accepted_prefix_snapshot = if keep_committed {
                    arbiter.committed_text().to_owned()
                } else {
                    String::new()
                };
                let ctx = PublicRewindContext {
                    rewind_index: rewinds_performed,
                    budget_hint: repack_hint,
                    deny_guard_triggered: out.deny_guard_triggered,
                    repetition_detected: out.repetition_detected,
                    previous_dynamic_tail: active_req.packed_context.as_ref(),
                    accepted_prefix: &accepted_prefix_snapshot,
                };
                let Some(new_tail) = on_rewind(&ctx, &*arbiter, sink) else {
                    self.public_session
                        .kv_prefix
                        .invalidate_for_slot(active_req.slot_id);
                    let _ = self.record_latency(
                        out.timing.ttft_ms,
                        out.timing.mean_itl_ms,
                        false,
                        PackScope::PublicOnly,
                        sink,
                    );
                    self.public_session.last_public_failure = Some(PublicTurnFailureTelemetry {
                        attempts: attempt_state.total_attempts,
                        rewinds_performed,
                        aborted_attempts,
                        aborted_elapsed_ms,
                        transient_retry_count: attempt_state.transient_retry_count,
                        transient_retry_elapsed_ms: attempt_state.transient_retry_elapsed_ms,
                        total_elapsed_ms: aborted_elapsed_ms
                            .saturating_add(attempt_state.transient_retry_elapsed_ms),
                        abort_reason: ArbiterAbortReason::RewindRejected,
                        cache_prompt_forced_off,
                    });
                    return Err(LlamaClientError::FailClosedAborted);
                };

                let prefix_advanced =
                    keep_committed && accepted_prefix_snapshot.len() > last_committed_len;
                let tail_changed = prev_tail_text.as_deref() != Some(new_tail.text.as_str());
                if (!tail_changed && !prefix_advanced)
                    || (new_tail.text.is_empty() && !prefix_advanced)
                {
                    self.public_session
                        .kv_prefix
                        .invalidate_for_slot(active_req.slot_id);
                    let _ = self.record_latency(
                        out.timing.ttft_ms,
                        out.timing.mean_itl_ms,
                        false,
                        PackScope::PublicOnly,
                        sink,
                    );
                    self.public_session.last_public_failure = Some(PublicTurnFailureTelemetry {
                        attempts: attempt_state.total_attempts,
                        rewinds_performed,
                        aborted_attempts,
                        aborted_elapsed_ms,
                        transient_retry_count: attempt_state.transient_retry_count,
                        transient_retry_elapsed_ms: attempt_state.transient_retry_elapsed_ms,
                        total_elapsed_ms: aborted_elapsed_ms
                            .saturating_add(attempt_state.transient_retry_elapsed_ms),
                        abort_reason: ArbiterAbortReason::RewindNoOp,
                        cache_prompt_forced_off,
                    });
                    return Err(LlamaClientError::FailClosedAborted);
                }

                // Only `DynamicTail` (`packed_context`) mutates; `StablePrefix` (`system_prompt`,
                // `slot_id`, `cache_prompt`, `n_keep`, `force_no_cache`, `commit_plan`) stays fixed.
                active_req.packed_context = Some(new_tail);

                if keep_committed && !accepted_prefix_snapshot.is_empty() {
                    if validate_appended_partial_prefix(
                        base_request.user_prompt.as_str(),
                        base_request
                            .guided_prefill
                            .as_ref()
                            .map(GuidedPrefill::as_str),
                        &accepted_prefix_snapshot,
                    )
                    .is_err()
                    {
                        self.public_session
                            .kv_prefix
                            .invalidate_for_slot(active_req.slot_id);
                        let _ = self.record_latency(
                            out.timing.ttft_ms,
                            out.timing.mean_itl_ms,
                            false,
                            PackScope::PublicOnly,
                            sink,
                        );
                        self.public_session.last_public_failure =
                            Some(PublicTurnFailureTelemetry {
                                attempts: attempt_state.total_attempts,
                                rewinds_performed,
                                aborted_attempts,
                                aborted_elapsed_ms,
                                transient_retry_count: attempt_state.transient_retry_count,
                                transient_retry_elapsed_ms: attempt_state
                                    .transient_retry_elapsed_ms,
                                total_elapsed_ms: aborted_elapsed_ms
                                    .saturating_add(attempt_state.transient_retry_elapsed_ms),
                                abort_reason: ArbiterAbortReason::None,
                                cache_prompt_forced_off,
                            });
                        return Err(LlamaClientError::InvalidRequest);
                    }
                    let combined = match base_request.guided_prefill.as_ref() {
                        Some(gp) => {
                            active_req.guided_prefill = None;
                            format!(
                                "{}{}{}",
                                base_request.user_prompt.as_str(),
                                gp.as_str(),
                                accepted_prefix_snapshot
                            )
                        }
                        None => format!(
                            "{}{}",
                            base_request.user_prompt.as_str(),
                            accepted_prefix_snapshot
                        ),
                    };
                    active_req.user_prompt = PublicText::new(combined);
                    last_committed_len = accepted_prefix_snapshot.len();
                }

                arbiter.begin_rewind_attempt(keep_committed);
                continue;
            }

            // Exactly one EMA latency observation per completed logical turn.
            let sample = self.record_latency(
                out.timing.ttft_ms,
                out.timing.mean_itl_ms,
                false,
                PackScope::PublicOnly,
                sink,
            );
            let kv_prefix_reused = self.public_session.kv_prefix.commit_public_turn(
                active_req.dialect,
                commit_plan,
                out.timing.stream.observed_id_slot,
                out.timing.stream.id_slot_consistent && !any_slot_drift,
                out.server_timings.and_then(|t| t.tokens_cached),
                kv_tainted,
            );
            let final_text = arbiter.take_committed_text();
            let total_elapsed_ms = out
                .timing
                .elapsed_ms
                .saturating_add(aborted_elapsed_ms)
                .saturating_add(attempt_state.transient_retry_elapsed_ms);
            return Ok(PublicTurnResult {
                text: final_text,
                attempts: attempt_state.total_attempts,
                rewinds_performed,
                aborted_attempts,
                aborted_elapsed_ms,
                aborted_events_emitted,
                aborted_body_bytes,
                transient_retry_count: attempt_state.transient_retry_count,
                transient_retry_elapsed_ms: attempt_state.transient_retry_elapsed_ms,
                total_elapsed_ms,
                latency_sample: sample,
                kv_tainted_by_confined: kv_tainted,
                cache_prompt_forced_off: force_no_cache || !active_req.cache_prompt,
                kv_prefix_reused,
                top_candidates_observed: out.top_candidates_observed,
                server_timings: out.server_timings,
                last_token_logprob_milli: out.last_token_logprob_milli,
                transport: TransportObservation::from_timing(out.timing, out.finish_reason),
            });
        }
    }

    fn run_arbitrated_attempt_with_retries<S: EventSink>(
        &mut self,
        req: ArbitratedAttemptRequest<'_>,
        state: &mut ArbitratedAttemptState,
        arbiter: &mut PublicStreamArbiter,
        sink: &mut S,
    ) -> Result<ArbitratedAttemptCapture, LlamaClientError> {
        let mut retry_idx = 0u8;
        let max_retries = self.config.max_transient_retries.min(MAX_TRANSIENT_RETRIES);
        state.permit_denied = false;
        state.last_failed_attempt_ms = 0;
        loop {
            let remaining_deadline_ms = match req.turn_budget_ms {
                Some(total) => {
                    let rem = total.saturating_sub(state.spent_turn_ms);
                    if rem == 0 {
                        return Err(LlamaClientError::TurnDeadlineExceeded);
                    }
                    Some(rem)
                }
                None => None,
            };
            let attempt_permit = match take_next_attempt_permit(&mut state.permit_slot) {
                Ok(p) => p,
                Err(err) => {
                    state.permit_denied = true;
                    return Err(err);
                }
            };
            state.total_attempts = state.total_attempts.saturating_add(1);
            let mut pending_repack = None;
            let mut fail_closed = false;
            let mut deny_guard_triggered = false;
            let mut repetition_detected = false;
            let mut cand_count = 0u32;
            let mut latest_timings: Option<ServerTimings> = None;
            let mut last_logprob_milli: Option<i32> = None;
            let mut last_finish_reason: Option<FinishReason> = None;

            let res = self.send_sse_attempt(
                req.endpoint,
                req.payload,
                attempt_permit,
                req.dialect,
                remaining_deadline_ms,
                &mut |ev| {
                    if let Some(t) = ev.timings {
                        merge_server_timings(&mut latest_timings, t);
                    }
                    if let Some(lp) = ev.logprob_milli_nats() {
                        last_logprob_milli = Some(lp);
                    }
                    if let Some(fr) = ev.finish_reason {
                        last_finish_reason = Some(fr);
                    }
                    if ev.is_done_marker {
                        return Ok(StreamControl::Continue);
                    }
                    if ev.text.is_empty()
                        && ev.top_logprobs.is_empty()
                        && ev.logprob.is_none()
                        && ev.finish_reason.is_none()
                    {
                        return Ok(StreamControl::Continue);
                    }
                    cand_count = cand_count
                        .saturating_add(ev.top_candidates.len().min(u32::MAX as usize) as u32);
                    let step = arbiter.step_token(&ev, false, sink);
                    deny_guard_triggered |= step.upward.deny_guard_triggered;
                    repetition_detected |= step.upward.repetition_detected;
                    match step.action {
                        ArbiterAction::Continue => Ok(StreamControl::Continue),
                        ArbiterAction::EarlyAbortAndRepack(hint) => {
                            pending_repack = Some(hint);
                            Ok(StreamControl::AbortEarly)
                        }
                        ArbiterAction::FailClosedAbort => {
                            fail_closed = true;
                            Ok(StreamControl::AbortEarly)
                        }
                    }
                },
            );
            match res {
                Ok(timing) => {
                    return Ok(ArbitratedAttemptCapture {
                        pending_repack,
                        fail_closed,
                        deny_guard_triggered,
                        repetition_detected,
                        timing,
                        top_candidates_observed: cand_count,
                        server_timings: latest_timings,
                        last_token_logprob_milli: last_logprob_milli,
                        finish_reason: last_finish_reason,
                    });
                }
                Err(LlamaClientError::Http(HttpError::HttpStatus { status }))
                    if matches!(status, 429 | 503) =>
                {
                    let failed_ms = self.transport.last_attempt_elapsed_ms();
                    state.spent_turn_ms = state.spent_turn_ms.saturating_add(u64::from(failed_ms));
                    state.transient_retry_count = state.transient_retry_count.saturating_add(1);
                    state.transient_retry_elapsed_ms =
                        state.transient_retry_elapsed_ms.saturating_add(failed_ms);
                    if retry_idx >= max_retries {
                        return Err(LlamaClientError::RetryBudgetExhausted {
                            last_status: status,
                        });
                    }
                    retry_idx = retry_idx.saturating_add(1);
                }
                Err(err) => {
                    state.last_failed_attempt_ms = self.transport.last_attempt_elapsed_ms();
                    return Err(err);
                }
            }
        }
    }
}

struct ArbitratedAttemptState {
    spent_turn_ms: u64,
    transient_retry_count: u8,
    transient_retry_elapsed_ms: u32,
    permit_slot: Option<LoopbackAttemptPermit>,
    total_attempts: u8,
    permit_denied: bool,
    last_failed_attempt_ms: u32,
}

struct ArbitratedAttemptRequest<'a> {
    endpoint: liminika_platform_net::LoopbackEndpoint,
    payload: OutboundPayload<'a>,
    dialect: WireDialect,
    turn_budget_ms: Option<u64>,
}

struct ArbitratedAttemptCapture {
    pending_repack: Option<liminika_llm::packer::BudgetHint>,
    fail_closed: bool,
    deny_guard_triggered: bool,
    repetition_detected: bool,
    timing: TransportTurnTiming,
    top_candidates_observed: u32,
    server_timings: Option<ServerTimings>,
    last_token_logprob_milli: Option<i32>,
    finish_reason: Option<FinishReason>,
}

fn normalize_segment_key(seg: &str) -> String {
    let mut out = String::with_capacity(seg.len());
    let mut prev_ws = false;
    for ch in seg.trim().chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch.to_ascii_lowercase());
            prev_ws = false;
        }
    }
    out
}

fn merge_guard_repack_with_dynamic_tail<F>(
    repacked: PublicPackedContext,
    previous_tail: Option<&PublicPackedContext>,
    budget_hint: BudgetHint,
    token_counter: &mut F,
) -> PublicPackedContext
where
    F: FnMut(&str) -> usize,
{
    let Some(prev) = previous_tail else {
        return repacked;
    };
    if repacked.text.is_empty() || prev.text.is_empty() || prev.text == repacked.text {
        return repacked;
    }
    if budget_hint.max_bytes == 0 || budget_hint.max_chars == 0 || budget_hint.max_tokens == 0 {
        return repacked;
    }

    let mut seen_keys: Vec<String> = Vec::new();
    for line in repacked.text.as_str().lines() {
        let key = normalize_segment_key(line);
        if !key.is_empty() && !seen_keys.contains(&key) {
            seen_keys.push(key);
        }
    }
    for para in repacked.text.as_str().split("\n\n") {
        let key = normalize_segment_key(para);
        if !key.is_empty() && !seen_keys.contains(&key) {
            seen_keys.push(key);
        }
    }

    let mut merged = repacked.text.as_str().to_string();
    let sep = "\n\n";
    for raw_para in prev.text.as_str().split("\n\n") {
        let para = raw_para.trim();
        if para.is_empty() {
            continue;
        }
        let para_key = normalize_segment_key(para);
        if seen_keys.contains(&para_key) {
            continue;
        }
        // Filter out individual lines already present in `repacked` so reordered line-joined
        // repacks never duplicate guard clauses.
        let mut fresh_lines = Vec::new();
        for line in para.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let lkey = normalize_segment_key(trimmed);
            if !seen_keys.contains(&lkey) {
                seen_keys.push(lkey);
                fresh_lines.push(trimmed);
            }
        }
        if fresh_lines.is_empty() {
            continue;
        }
        let candidate_para = fresh_lines.join("\n");
        let cur_bytes = merged.len();
        let cur_chars = merged.chars().count();
        let cur_tokens = token_counter(&merged);
        let rem_bytes = budget_hint
            .max_bytes
            .saturating_sub(cur_bytes.saturating_add(sep.len()));
        let rem_chars = budget_hint
            .max_chars
            .saturating_sub(cur_chars.saturating_add(sep.len()));
        let rem_tokens = budget_hint.max_tokens.saturating_sub(cur_tokens);
        if rem_bytes == 0 || rem_chars == 0 || rem_tokens == 0 {
            break;
        }
        let clipped = truncate_to_budget(
            &candidate_para,
            rem_bytes,
            rem_chars,
            rem_tokens,
            &mut *token_counter,
        );
        if clipped.is_empty() {
            break;
        }
        let mut trial = String::with_capacity(cur_bytes + sep.len() + clipped.len());
        trial.push_str(&merged);
        trial.push_str(sep);
        trial.push_str(&clipped);
        if trial.len() <= budget_hint.max_bytes
            && trial.chars().count() <= budget_hint.max_chars
            && token_counter(&trial) <= budget_hint.max_tokens
        {
            merged = trial;
        } else {
            break;
        }
    }

    if merged == repacked.text.as_str() {
        return repacked;
    }
    let used_bytes = merged.len();
    let used_chars = merged.chars().count();
    let used_tokens = token_counter(&merged);
    PublicPackedContext {
        text: PublicText::new(merged),
        adopted: repacked.adopted,
        used_bytes,
        used_chars,
        used_tokens,
        dropped_over_budget: repacked.dropped_over_budget,
        effective_max_bytes: repacked.effective_max_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws_tokens(s: &str) -> usize {
        s.split_whitespace().count()
    }

    #[test]
    fn merge_guard_repack_deduplicates_reordered_lines_and_enforces_3axis_budget() {
        let repacked = PublicPackedContext {
            text: PublicText::new("Guard B\nGuard A"),
            adopted: Vec::new(),
            used_bytes: 15,
            used_chars: 15,
            used_tokens: 4,
            dropped_over_budget: 0,
            effective_max_bytes: 128,
        };
        let prev = PublicPackedContext {
            text: PublicText::new("Guard A\nGuard B\n\nExtra context one two three four five"),
            adopted: Vec::new(),
            used_bytes: 54,
            used_chars: 54,
            used_tokens: 11,
            dropped_over_budget: 0,
            effective_max_bytes: 128,
        };
        // Tight token budget (max_tokens = 6) must cap total tokens even when max_bytes is large.
        let hint = BudgetHint::nominal(256, 256, 6);
        let merged =
            merge_guard_repack_with_dynamic_tail(repacked, Some(&prev), hint, &mut ws_tokens);
        assert_eq!(
            merged.text.as_str().matches("Guard A").count(),
            1,
            "Guard A must not be duplicated: {:?}",
            merged.text.as_str()
        );
        assert_eq!(
            merged.text.as_str().matches("Guard B").count(),
            1,
            "Guard B must not be duplicated: {:?}",
            merged.text.as_str()
        );
        assert!(merged.used_bytes <= hint.max_bytes);
        assert!(merged.used_chars <= hint.max_chars);
        assert!(merged.used_tokens <= hint.max_tokens);
        assert!(merged.text.as_str().contains("Extra context"));
    }
}
