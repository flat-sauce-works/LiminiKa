// name: apps/liminika/llama/src/client.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Transport-agnostic sidecar client (`0 std::net`, `0 unsafe`, `0` external deps) orchestrating:
//! - KV cache taint latching (`kv_tainted_by_confined`) with post-confined `/slots/{id}?action=erase`
//!   and fail-closed `cache_prompt: false` fallback on `404` / `405` or transport failure,
//! - Bounded retries (`<= 2`) on transient `429` / `503` responses (including post-abort `503`),
//! - Pure `LatencyPressureFilter` telemetry conversion into `BoundBank`-compatible `AxisReading`,
//! - Bounded closed-loop streaming control with [`crate::stream_arbiter::PublicStreamArbiter`] and
//!   `EventSink` integration (extracted into `arbitration.rs`).

use core::fmt;

use liminika_liminal::{Lacuna, LogicalEpoch, TensionKind};
use liminika_llm::confinement::{ConfinedText, PackScope, REDACTED_LABEL};
use liminika_llm::diagnostics::{
    DiagnosticEventCode, EventSink, LatencyPressureSample, SanitizedEvent,
};
use liminika_llm::http::StreamControl;
use liminika_llm::json_stream::{FinishReason, ServerTimings, TokenEvent};
use liminika_llm::wire::{
    ConfinedOutboundBearerToken, ConfinedWireBody, LoopbackConfinedRequest, PublicCompletionRequest,
};
use liminika_llm::wire_error::{LoopbackTarget, WireDialect};
use liminika_runtime::{
    AxisReading, EgressPermit, LoopbackCleanupPermit, LoopbackConfinedPermit, LoopbackEndpoint,
};

use crate::error::{HttpError, LlamaClientError};
use crate::kv_prefix::PublicStablePrefixHint;
use crate::loopback_target_to_endpoint;
use crate::runtime_telemetry::latency_sample_to_axis_reading;
pub use crate::session::{
    CompletionResumeMode, LoopbackAttemptPermit, MAX_TRANSIENT_RETRIES, PublicArbitratedTurnInput,
    PublicRewindContext, PublicTurnFailureTelemetry, PublicTurnResult, SidecarClientConfig,
    SsePostParams, StreamTransport, TransportObservation, TransportTurnTiming,
};
use crate::session::{ConfinedSessionState, PublicSessionState};

/// Move-only outcome returned by [`LlamaSidecarClient::run_confined_turn`].
///
/// Seals the response payload inside [`ConfinedText`] (`0` `Clone`, `0` `PartialEq`/`Eq`/`Hash`,
/// constant `"[REDACTED]"` `Debug`/`Display`) so confined model responses cannot accidentally flow
/// into public result handlers, logs, or equality checks:
///
/// ```compile_fail,E0308
/// use liminika_llama::client::{ConfinedTurnResult, PublicTurnResult};
///
/// fn publish(_res: PublicTurnResult) {}
/// fn reject_confined(res: ConfinedTurnResult) {
///     publish(res);
/// }
/// ```
///
/// ```compile_fail,E0277
/// use liminika_llama::client::ConfinedTurnResult;
///
/// fn assert_clone<T: Clone>() {}
/// fn reject_clone() {
///     assert_clone::<ConfinedTurnResult>();
/// }
/// ```
pub struct ConfinedTurnResult {
    text: ConfinedText,
    /// Number of HTTP attempts executed (including transient retries).
    pub attempts: u8,
    /// Number of stream-arbiter rewinds performed (`0` for non-arbitrated confined turns).
    pub rewinds_performed: u8,
    /// Total wall-clock elapsed milliseconds for the completing confined attempt (local-only).
    pub elapsed_ms: u32,
    /// Latest confined-partition normalized latency pressure sample.
    pub latency_sample: LatencyPressureSample,
    /// Current state of the KV cache taint latch after this turn.
    pub kv_tainted_by_confined: bool,
    /// Always `true` (`cache_prompt: false` is locked at the type level for confined turns).
    pub cache_prompt_forced_off: bool,
}

impl ConfinedTurnResult {
    /// Borrows the sealed [`ConfinedText`] response payload.
    #[inline]
    #[must_use]
    pub fn text(&self) -> &ConfinedText {
        &self.text
    }

    /// Consumes this turn result and returns the sealed [`ConfinedText`] response payload.
    #[inline]
    #[must_use]
    pub fn into_text(self) -> ConfinedText {
        self.text
    }
}

impl fmt::Debug for ConfinedTurnResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ConfinedTurnResult {{ text: {:?}, attempts: {}, rewinds_performed: {}, \
             elapsed_ms: {}, latency_sample: {:?}, kv_tainted_by_confined: {}, \
             cache_prompt_forced_off: {} }}",
            REDACTED_LABEL,
            self.attempts,
            self.rewinds_performed,
            self.elapsed_ms,
            self.latency_sample,
            self.kv_tainted_by_confined,
            self.cache_prompt_forced_off,
        )
    }
}

impl fmt::Display for ConfinedTurnResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED_LABEL)
    }
}

/// Returns `true` when `err` represents a transport or server fault that should latch latency
/// pressure contraction (excludes `ContextOverflow`, pre-I/O `InvalidRequest` /
/// `ConfinedDialectUnsupported`, and semantic arbiter `FailClosedAborted`).
#[inline]
pub(crate) const fn is_latency_fault(err: &LlamaClientError) -> bool {
    !matches!(
        err,
        LlamaClientError::ContextOverflow { .. }
            | LlamaClientError::InvalidRequest
            | LlamaClientError::FailClosedAborted
            | LlamaClientError::ConfinedDialectUnsupported
    )
}

/// Draws the next affine single-attempt permit from `slot`, splitting a leaf retry permit while
/// extra budget remains and moving the final permit out on the last attempt.
#[inline]
pub(crate) fn take_next_attempt_permit(
    slot: &mut Option<LoopbackAttemptPermit>,
) -> Result<LoopbackAttemptPermit, LlamaClientError> {
    if let Some(current) = slot.as_mut()
        && let Some(leaf) = current.take_retry_permit()
    {
        return Ok(leaf);
    }
    slot.take().ok_or(LlamaClientError::FailClosedAborted)
}

/// Transport-agnostic sidecar client managing KV taint latching, retries, partitioned latency
/// telemetry, and bounded closed-loop stream arbitration.
///
/// Confined (`LoopbackConfinedRequest`) turns use physically partitioned state structs so
/// confined latency, retries, or faults achieve 0-bit non-interference with public `EventSink`
/// records, `latest_latency_sample()`, and `latest_axis_reading()`, and public session resets
/// can never clear confined KV taint latches.
pub struct LlamaSidecarClient<T: StreamTransport> {
    pub(crate) transport: T,
    pub(crate) config: SidecarClientConfig,
    pub(crate) auth_token: Option<ConfinedOutboundBearerToken>,
    pub(crate) public_session: PublicSessionState,
    confined_session: ConfinedSessionState,
}

impl<T: StreamTransport> LlamaSidecarClient<T> {
    /// Constructs a new sidecar client wrapping `transport` with clean KV latch state.
    #[must_use]
    pub const fn new(transport: T, config: SidecarClientConfig) -> Self {
        Self {
            transport,
            config,
            auth_token: None,
            public_session: PublicSessionState::new(config.latency_config),
            confined_session: ConfinedSessionState::new(config.latency_config),
        }
    }

    /// Attaches a validated, Move-only [`ConfinedOutboundBearerToken`] used to emit
    /// `Authorization: Bearer <token>` inside drop-scrubbed [`ConfinedWireBody`] frames.
    #[must_use]
    pub fn with_auth_token(mut self, token: ConfinedOutboundBearerToken) -> Self {
        self.auth_token = Some(token);
        self
    }

    /// Replaces or clears the client's [`ConfinedOutboundBearerToken`] (immediately drop-scrubbing any prior
    /// token).
    pub fn set_auth_token(&mut self, token: Option<ConfinedOutboundBearerToken>) {
        self.auth_token = token;
    }

    /// Returns `true` when an authenticated bearer token is configured on this client.
    #[inline]
    #[must_use]
    pub const fn has_auth_token(&self) -> bool {
        self.auth_token.is_some()
    }

    /// Returns the declared server [`liminika_llm::wire_error::WireDialectCapabilities`]
    /// governing pre-I/O fail-closed checks on this client.
    #[inline]
    #[must_use]
    pub const fn config_wire_capabilities(
        &self,
    ) -> liminika_llm::wire_error::WireDialectCapabilities {
        self.config.wire_capabilities
    }

    /// Returns `true` while a prior confined turn keeps the fail-closed KV taint latch active.
    #[inline]
    #[must_use]
    pub const fn is_kv_tainted(&self) -> bool {
        self.confined_session.is_tainted()
    }

    /// Returns `true` when an explicit OpenAI-dialect confined turn, an unverified/unknown slot,
    /// or multiple distinct tainted slots permanently locked the KV taint latch so single-slot
    /// `/slots/{id}?action=erase` can no longer clear it.
    #[inline]
    #[must_use]
    pub const fn is_kv_taint_permanent(&self) -> bool {
        self.confined_session.is_permanent()
    }

    /// Returns the currently tracked public 1-slot `StablePrefix` digest (`None` when cold,
    /// reset after mismatch, or invalidated by any confined turn).
    #[inline]
    #[must_use]
    pub const fn active_public_prefix_digest(&self) -> Option<u64> {
        self.public_session.kv_prefix.active_digest()
    }

    /// Returns the currently tracked shared public KV slot identifier, if any.
    #[inline]
    #[must_use]
    pub const fn active_public_kv_slot(&self) -> Option<u32> {
        self.public_session.kv_prefix.active_slot_id()
    }

    /// Returns the strictly `Copy` partial cost and cause summary from the most recent failed
    /// public turn (`None` when the latest public turn succeeded or after session reset).
    ///
    /// Physically isolated inside `public_session` (`INV-09` 0-bit non-interference with confined
    /// turns).
    #[inline]
    #[must_use]
    pub const fn last_public_failure_telemetry(&self) -> Option<PublicTurnFailureTelemetry> {
        self.public_session.last_public_failure
    }

    /// Clears any recorded partial failure telemetry from a prior public turn before a new turn
    /// begins (preventing pre-client failures from inheriting stale failure telemetry).
    #[inline]
    pub fn clear_public_failure_telemetry(&mut self) {
        self.public_session.last_public_failure = None;
    }

    /// Explicitly invalidates tracked public 1-slot `StablePrefix` KV reuse state and latches
    /// server slots dirty fail-closed until physically erased or overwritten cleanly.
    #[inline]
    pub fn invalidate_public_prefix_cache(&mut self) {
        self.public_session.kv_prefix.invalidate();
    }

    /// Atomically resets all public-zone per-session carryover (public latency pressure filter,
    /// tracked `StablePrefix` digest, failure telemetry, and public event epoch) between
    /// independent sessions without ever touching confined KV taint latches or confined telemetry
    /// (`INV-09`), while preserving the fail-closed dirty-slot latch when the server was already
    /// used without a physical `/slots/{id}?action=erase`.
    #[inline]
    pub fn reset_public_session(&mut self) {
        let mut next_kv = self.public_session.kv_prefix;
        next_kv.reset_for_session_boundary();
        self.public_session = PublicSessionState::new(self.config.latency_config);
        self.public_session.kv_prefix = next_kv;
    }

    /// Sends a strictly public `POST /slots/{slot_id}?action=erase` command gated by an affine
    /// public [`EgressPermit`], invalidating client-side public prefix tracking immediately.
    ///
    /// Fails closed on non-`2xx` HTTP status (including `404`/`405` when server `--slots` is
    /// disabled), redirect, timeout, or transport failure, and **never** clears confined KV taint
    /// latches (`kv_tainted_by_confined` / `kv_taint_permanent`).
    ///
    /// # Errors
    /// Returns [`LlamaClientError`] fail-closed if `permit` is not public-only, endpoint is
    /// disallowed, server returns non-`2xx`, or loopback transport fails.
    pub fn erase_public_kv_slot<S: EventSink>(
        &mut self,
        target: LoopbackTarget,
        slot_id: u32,
        permit: EgressPermit,
        sink: &mut S,
    ) -> Result<u16, LlamaClientError> {
        if self.config.wire_capabilities.slot_control == Lacuna::Unobserved {
            return Err(LlamaClientError::ConfinedDialectUnsupported);
        }
        if !permit.is_public_only() {
            return Err(LlamaClientError::FailClosedAborted);
        }
        let endpoint = loopback_target_to_endpoint(target)?;
        self.public_session
            .kv_prefix
            .invalidate_for_slot(Some(slot_id));
        let epoch = self.next_epoch_for_scope(PackScope::PublicOnly);
        match self.transport.post_public_slot_erase(
            endpoint,
            slot_id,
            self.auth_token.as_ref(),
            permit,
        ) {
            Ok(status) if (200..=299).contains(&status) => {
                self.public_session.kv_prefix.mark_slot_erased(slot_id);
                sink.record(
                    SanitizedEvent::new(
                        self.config.space_id_raw,
                        epoch,
                        Lacuna::Interior,
                        TensionKind::None,
                        PackScope::PublicOnly,
                        DiagnosticEventCode::KvSlotErased,
                    )
                    .with_metrics(128, status, slot_id),
                );
                Ok(status)
            }
            Ok(status) => {
                sink.record(
                    SanitizedEvent::new(
                        self.config.space_id_raw,
                        epoch,
                        Lacuna::Exterior,
                        TensionKind::None,
                        PackScope::PublicOnly,
                        DiagnosticEventCode::KvSlotEraseUnavailable,
                    )
                    .with_metrics(0, status, slot_id),
                );
                Err(LlamaClientError::Http(HttpError::HttpStatus { status }))
            }
            Err(err) => {
                sink.record(
                    SanitizedEvent::new(
                        self.config.space_id_raw,
                        epoch,
                        Lacuna::Undefined,
                        TensionKind::None,
                        PackScope::PublicOnly,
                        DiagnosticEventCode::KvSlotEraseUnavailable,
                    )
                    .with_metrics(0, 0, slot_id),
                );
                Err(err)
            }
        }
    }

    /// Returns the latest strictly public-partition normalized latency pressure sample (0-bit
    /// non-interference with confined turns).
    #[inline]
    #[must_use]
    pub const fn latest_latency_sample(&self) -> LatencyPressureSample {
        self.public_session.latency_filter.current_sample()
    }

    /// Returns the latest confined-partition normalized latency pressure sample for local-only
    /// diagnostics.
    #[inline]
    #[must_use]
    pub const fn confined_latency_sample(&self) -> LatencyPressureSample {
        self.confined_session.latency_filter.current_sample()
    }

    /// Exports the latest strictly public-partition latency pressure sample as an anonymous
    /// `BoundBank`-compatible [`AxisReading`].
    #[inline]
    #[must_use]
    pub const fn latest_axis_reading(&self) -> AxisReading {
        latency_sample_to_axis_reading(
            self.config.latency_axis,
            self.public_session.latency_filter.current_sample(),
        )
    }

    /// Borrows the underlying transport (useful for mock inspection in deterministic tests).
    #[inline]
    #[must_use]
    pub const fn transport(&self) -> &T {
        &self.transport
    }

    /// Executes a strictly public streaming turn (`PublicCompletionRequest`) after consuming an
    /// affine [`EgressPermit`], enforcing `cache_prompt: false` automatically whenever
    /// `kv_tainted_by_confined` is active.
    pub fn run_public_turn<S: EventSink>(
        &mut self,
        request: &PublicCompletionRequest,
        permit: EgressPermit,
        sink: &mut S,
    ) -> Result<PublicTurnResult, LlamaClientError> {
        self.run_public_turn_with_prefix(request, None, permit, sink)
    }

    /// Executes a strictly public streaming turn with optional Public-only 1-slot `StablePrefix`
    /// KV-cache sharing ([`PublicStablePrefixHint`]).
    ///
    /// When `prefix_hint` is `Some` on `/completion` or `/v1/chat/completions`:
    /// - Matching `(dialect, stable_prefix_digest, shared_slot_id)` reuses the slot with
    ///   `cache_prompt: true` (and `n_keep` on native `/completion`),
    /// - Mismatched digest or dialect resets slot reuse fail-closed (`cache_prompt: false`,
    ///   `n_keep: None`),
    /// - Any active `kv_tainted_by_confined` latch forces `cache_prompt: false` and clears state.
    pub fn run_public_turn_with_prefix<S: EventSink>(
        &mut self,
        request: &PublicCompletionRequest,
        prefix_hint: Option<PublicStablePrefixHint>,
        permit: EgressPermit,
        sink: &mut S,
    ) -> Result<PublicTurnResult, LlamaClientError> {
        self.public_session.last_public_failure = None;
        if !permit.is_public_only() {
            self.public_session.last_public_failure = Some(PublicTurnFailureTelemetry {
                abort_reason: liminika_llm::stream_arbiter::ArbiterAbortReason::PermitDenied,
                ..PublicTurnFailureTelemetry::default()
            });
            return Err(LlamaClientError::FailClosedAborted);
        }
        let endpoint = loopback_target_to_endpoint(request.target)?;
        let kv_tainted = self.is_kv_tainted();
        let prepared = self.public_session.kv_prefix.prepare_public_request(
            request,
            prefix_hint,
            kv_tainted,
        )?;
        let effective_req = prepared.request;
        let force_no_cache = prepared.force_no_cache;
        let commit_plan = prepared.commit_plan;
        let cache_prompt_forced_off = force_no_cache || !effective_req.cache_prompt;
        let permit_slot = LoopbackAttemptPermit::Public(permit);
        let outcome = if self.auth_token.is_some() {
            let wire_body = match effective_req.encode_confined_wire_body(force_no_cache) {
                Ok(b) => b,
                Err(err) => {
                    self.public_session
                        .kv_prefix
                        .invalidate_for_slot(effective_req.slot_id);
                    return Err(LlamaClientError::from(err));
                }
            };
            let res = self.execute_with_bounded_retry_public(
                endpoint,
                OutboundPayload::Confined(&wire_body),
                permit_slot,
                effective_req.dialect,
                cache_prompt_forced_off,
                sink,
            );
            drop(wire_body);
            res
        } else {
            let body = match effective_req.encode_json_body(force_no_cache) {
                Ok(b) => b,
                Err(err) => {
                    self.public_session
                        .kv_prefix
                        .invalidate_for_slot(effective_req.slot_id);
                    return Err(LlamaClientError::from(err));
                }
            };
            self.execute_with_bounded_retry_public(
                endpoint,
                OutboundPayload::Plain(&body),
                permit_slot,
                effective_req.dialect,
                cache_prompt_forced_off,
                sink,
            )
        };
        let (
            text,
            attempts,
            transient_retry_count,
            transient_retry_elapsed_ms,
            timing,
            top_candidates_observed,
            server_timings,
            last_token_logprob_milli,
            finish_reason,
        ) = match outcome {
            Ok(v) => v,
            Err(err) => {
                self.public_session
                    .kv_prefix
                    .invalidate_for_slot(effective_req.slot_id);
                return Err(err);
            }
        };
        let kv_prefix_reused = self.public_session.kv_prefix.commit_public_turn(
            effective_req.dialect,
            commit_plan,
            timing.stream.observed_id_slot,
            timing.stream.id_slot_consistent,
            server_timings.and_then(|t| t.tokens_cached),
            kv_tainted,
        );
        let sample = self.record_latency(
            timing.ttft_ms,
            timing.mean_itl_ms,
            false,
            PackScope::PublicOnly,
            sink,
        );
        let total_elapsed_ms = timing.elapsed_ms.saturating_add(transient_retry_elapsed_ms);
        Ok(PublicTurnResult {
            text,
            attempts,
            rewinds_performed: 0,
            aborted_attempts: 0,
            aborted_elapsed_ms: 0,
            aborted_events_emitted: 0,
            aborted_body_bytes: 0,
            transient_retry_count,
            transient_retry_elapsed_ms,
            total_elapsed_ms,
            latency_sample: sample,
            kv_tainted_by_confined: kv_tainted,
            cache_prompt_forced_off: force_no_cache || !effective_req.cache_prompt,
            kv_prefix_reused,
            top_candidates_observed,
            server_timings,
            last_token_logprob_milli,
            transport: TransportObservation::from_timing(timing, finish_reason),
        })
    }

    /// Executes a strictly loopback-only confined turn (`LoopbackConfinedRequest`):
    /// - Rejects OpenAI `/v1/chat/completions` dialect fail-closed unless explicit permanent-taint
    ///   opt-in is enabled (`allow_unverified_openai_dialect == true`),
    /// - Latches `kv_tainted_by_confined = true` before transmission (and `kv_taint_permanent =
    ///   true` on OpenAI opt-in),
    /// - Encodes into a redacted, zero-realloc, drop-scrubbed [`crate::wire::ConfinedWireBody`]
    ///   with `"cache_prompt": false` forced at the type level,
    /// - Clears `kv_tainted_by_confined` strictly when all four fail-closed conditions hold:
    ///   (1) native `/completion` dialect and `!kv_taint_permanent`, (2) explicit `dedicated_slot_id`
    ///   was pinned, (3) the stream succeeded with a consistent server-reported `id_slot` matching
    ///   `dedicated_slot_id`, and (4) `POST /slots/{id}?action=erase` returned HTTP `2xx`.
    pub fn run_confined_turn<S: EventSink>(
        &mut self,
        request: &LoopbackConfinedRequest,
        permit: LoopbackConfinedPermit,
        sink: &mut S,
    ) -> Result<ConfinedTurnResult, LlamaClientError> {
        let res = self.run_confined_turn_inner(request, permit, sink);
        // Clear cached transport timing on every exit (Ok or Err) so public callers reading
        // `transport().last_attempt_elapsed_ms()` observe 0 bits of confined timing (`INV-09`).
        self.transport.clear_last_attempt_elapsed_ms();
        res
    }

    fn run_confined_turn_inner<S: EventSink>(
        &mut self,
        request: &LoopbackConfinedRequest,
        permit: LoopbackConfinedPermit,
        sink: &mut S,
    ) -> Result<ConfinedTurnResult, LlamaClientError> {
        if self.config.wire_capabilities.cache_suppression == Lacuna::Unobserved
            || !request
                .dialect
                .allows_confined_turn(request.allow_unverified_openai_dialect)
        {
            return Err(LlamaClientError::ConfinedDialectUnsupported);
        }
        let endpoint = loopback_target_to_endpoint(request.target)?;
        let body = request.encode_confined_body()?;

        // Invalidate any tracked Public `StablePrefix` KV reuse state immediately before I/O so
        // `Confined -> Public` prefix reuse is structurally impossible even after slot erasure.
        self.public_session.kv_prefix.invalidate();
        self.confined_session
            .latch_for_turn(request.dialect, request.dedicated_slot_id);
        let latch_epoch = self.next_epoch_for_scope(PackScope::LocalInclusive);
        sink.record(SanitizedEvent::new(
            self.config.space_id_raw,
            latch_epoch,
            Lacuna::Interior,
            TensionKind::None,
            PackScope::LocalInclusive,
            DiagnosticEventCode::KvTaintLatched,
        ));

        let (inference_permit, mut erase_permit) = permit.split_for_turn();
        let mut observed_slots = ObservedConfinedSlots::new(request.dedicated_slot_id);
        let outcome = self.execute_with_bounded_retry_confined(
            endpoint,
            OutboundPayload::Confined(&body),
            LoopbackAttemptPermit::ConfinedInference(inference_permit),
            request.dialect,
            &mut observed_slots,
            sink,
        );
        drop(body);

        let observed_slot = match &outcome {
            Ok((_, _, timing)) if timing.stream.id_slot_consistent => {
                timing.stream.observed_id_slot
            }
            _ => None,
        };
        let slot_verified = request.dedicated_slot_id.is_some()
            && observed_slot == request.dedicated_slot_id
            && observed_slots.unexpected_slot.is_none()
            && !observed_slots.saw_negative_slot
            && matches!(
                &outcome,
                Ok((_, _, timing)) if timing.stream.id_slot_consistent
            );

        // Escalate permanent taint whenever any unexpected slot or negative `id_slot` was
        // observed across attempts/tokens (including drift back to the pinned slot or cross-retry
        // drift), or when a completed confined turn could not verify its pinned slot.
        let unexpected_slot = observed_slots
            .unexpected_slot
            .or_else(|| observed_slot.filter(|&actual| request.dedicated_slot_id != Some(actual)));
        if unexpected_slot.is_some()
            || observed_slots.saw_negative_slot
            || (outcome.is_ok() && !slot_verified)
        {
            self.confined_session.escalate_permanent();
        }
        let allow_clear = self.config.wire_capabilities.slot_control != Lacuna::Unobserved
            && request.dialect.capabilities().slot_control == Lacuna::Interior
            && slot_verified
            && request
                .dedicated_slot_id
                .is_some_and(|slot_id| self.confined_session.can_clear_slot(slot_id));

        if let Some(slot_id) = request.dedicated_slot_id {
            if let Some(actual_slot) = unexpected_slot {
                let secondary = erase_permit.take_secondary_cleanup_permit();
                self.try_erase_kv_slot(endpoint, slot_id, allow_clear, erase_permit, sink);
                if let Some(secondary_permit) = secondary {
                    // Best-effort cleanup of the unexpected slot the server actually used, while
                    // preserving the fail-closed permanent KV taint latch (`allow_clear = false`).
                    self.try_erase_kv_slot(endpoint, actual_slot, false, secondary_permit, sink);
                }
            } else {
                self.try_erase_kv_slot(endpoint, slot_id, allow_clear, erase_permit, sink);
            }
        } else if let Some(actual_slot) = observed_slot.or(observed_slots.last_non_negative) {
            // Even when no dedicated slot was pre-assigned (or the stream aborted mid-flight),
            // best-effort erase the server-assigned KV slot while preserving the fail-closed KV
            // taint latch (`allow_clear = false`).
            self.try_erase_kv_slot(endpoint, actual_slot, false, erase_permit, sink);
        }

        let (text, attempts, timing) = outcome?;
        let sample = self.record_latency(
            timing.ttft_ms,
            timing.mean_itl_ms,
            false,
            PackScope::LocalInclusive,
            sink,
        );
        Ok(ConfinedTurnResult {
            text,
            attempts,
            rewinds_performed: 0,
            elapsed_ms: timing.elapsed_ms,
            latency_sample: sample,
            kv_tainted_by_confined: self.confined_session.is_tainted(),
            cache_prompt_forced_off: true,
        })
    }

    pub(crate) fn send_sse_attempt(
        &mut self,
        endpoint: LoopbackEndpoint,
        payload: OutboundPayload<'_>,
        permit: LoopbackAttemptPermit,
        dialect: WireDialect,
        remaining_deadline_ms: Option<u64>,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
    ) -> Result<TransportTurnTiming, LlamaClientError> {
        let bytes = match payload {
            OutboundPayload::Plain(b) => b,
            // CONFINEMENT: Sole wire-bytes declassification gateway in `client.rs`; transmitted
            // strictly over validated numeric loopback and immediately drop-scrubbed by caller.
            OutboundPayload::Confined(body) => body.as_wire_bytes(),
        };
        self.transport.execute_sse_post(
            SsePostParams {
                endpoint,
                path: dialect.endpoint_path(),
                body: bytes,
                auth: self.auth_token.as_ref(),
                permit,
                dialect,
                max_response_bytes: self.config.max_response_bytes,
                remaining_deadline_ms,
            },
            on_event,
        )
    }

    fn execute_with_bounded_retry_public<S: EventSink>(
        &mut self,
        endpoint: LoopbackEndpoint,
        payload: OutboundPayload<'_>,
        permit: LoopbackAttemptPermit,
        dialect: WireDialect,
        cache_prompt_forced_off: bool,
        sink: &mut S,
    ) -> Result<PublicRetryCapture, LlamaClientError> {
        let max_retries = self.config.max_transient_retries.min(MAX_TRANSIENT_RETRIES);
        let turn_budget_ms = self.transport.turn_deadline_ms();
        let mut spent_turn_ms = 0u64;
        let mut transient_retry_count = 0u8;
        let mut transient_retry_elapsed_ms = 0u32;
        let mut permit_slot = Some(permit);
        let mut attempt = 0u8;
        loop {
            let remaining_deadline_ms = match turn_budget_ms {
                Some(total) => {
                    let rem = total.saturating_sub(spent_turn_ms);
                    if rem == 0 {
                        let _ = self.record_latency(None, None, true, PackScope::PublicOnly, sink);
                        self.public_session.last_public_failure =
                            Some(PublicTurnFailureTelemetry {
                                attempts: attempt,
                                transient_retry_count,
                                transient_retry_elapsed_ms,
                                total_elapsed_ms: transient_retry_elapsed_ms,
                                cache_prompt_forced_off,
                                ..PublicTurnFailureTelemetry::default()
                            });
                        return Err(LlamaClientError::TurnDeadlineExceeded);
                    }
                    Some(rem)
                }
                None => None,
            };
            attempt = attempt.saturating_add(1);
            let mut text = String::new();
            let mut cand_count = 0u32;
            let mut latest_timings: Option<ServerTimings> = None;
            let mut last_logprob_milli: Option<i32> = None;
            let mut last_finish_reason: Option<FinishReason> = None;
            let attempt_permit = match take_next_attempt_permit(&mut permit_slot) {
                Ok(p) => p,
                Err(err) => {
                    if is_latency_fault(&err) {
                        let _ = self.record_latency(None, None, true, PackScope::PublicOnly, sink);
                    }
                    self.public_session.last_public_failure = Some(PublicTurnFailureTelemetry {
                        attempts: attempt.saturating_sub(1),
                        transient_retry_count,
                        transient_retry_elapsed_ms,
                        total_elapsed_ms: transient_retry_elapsed_ms,
                        abort_reason:
                            liminika_llm::stream_arbiter::ArbiterAbortReason::PermitDenied,
                        cache_prompt_forced_off,
                        ..PublicTurnFailureTelemetry::default()
                    });
                    return Err(err);
                }
            };
            let res = self.send_sse_attempt(
                endpoint,
                payload,
                attempt_permit,
                dialect,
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
                    if !ev.is_done_marker {
                        text.push_str(&ev.text);
                        cand_count = cand_count
                            .saturating_add(ev.top_candidates.len().min(u32::MAX as usize) as u32);
                    }
                    Ok(StreamControl::Continue)
                },
            );
            match res {
                Ok(timing) => {
                    return Ok((
                        text,
                        attempt,
                        transient_retry_count,
                        transient_retry_elapsed_ms,
                        timing,
                        cand_count,
                        latest_timings,
                        last_logprob_milli,
                        last_finish_reason,
                    ));
                }
                Err(LlamaClientError::Http(HttpError::HttpStatus { status }))
                    if matches!(status, 429 | 503) =>
                {
                    let failed_ms = self.transport.last_attempt_elapsed_ms();
                    spent_turn_ms = spent_turn_ms.saturating_add(u64::from(failed_ms));
                    transient_retry_count = transient_retry_count.saturating_add(1);
                    transient_retry_elapsed_ms =
                        transient_retry_elapsed_ms.saturating_add(failed_ms);
                    if attempt > max_retries {
                        let _ = self.record_latency(None, None, true, PackScope::PublicOnly, sink);
                        self.public_session.last_public_failure =
                            Some(PublicTurnFailureTelemetry {
                                attempts: attempt,
                                transient_retry_count,
                                transient_retry_elapsed_ms,
                                total_elapsed_ms: transient_retry_elapsed_ms,
                                cache_prompt_forced_off,
                                ..PublicTurnFailureTelemetry::default()
                            });
                        return Err(LlamaClientError::RetryBudgetExhausted {
                            last_status: status,
                        });
                    }
                }
                Err(err) => {
                    let failed_ms = self.transport.last_attempt_elapsed_ms();
                    if is_latency_fault(&err) {
                        let _ = self.record_latency(None, None, true, PackScope::PublicOnly, sink);
                    }
                    self.public_session.last_public_failure = Some(PublicTurnFailureTelemetry {
                        attempts: attempt,
                        transient_retry_count,
                        transient_retry_elapsed_ms,
                        total_elapsed_ms: transient_retry_elapsed_ms.saturating_add(failed_ms),
                        cache_prompt_forced_off,
                        ..PublicTurnFailureTelemetry::default()
                    });
                    return Err(err);
                }
            }
        }
    }

    fn execute_with_bounded_retry_confined<S: EventSink>(
        &mut self,
        endpoint: LoopbackEndpoint,
        payload: OutboundPayload<'_>,
        permit: LoopbackAttemptPermit,
        dialect: WireDialect,
        observed_slots: &mut ObservedConfinedSlots,
        sink: &mut S,
    ) -> Result<(ConfinedText, u8, TransportTurnTiming), LlamaClientError> {
        let max_retries = self.config.max_transient_retries.min(MAX_TRANSIENT_RETRIES);
        let turn_budget_ms = self.transport.turn_deadline_ms();
        let mut spent_turn_ms = 0u64;
        let mut permit_slot = Some(permit);
        let mut attempt = 0u8;
        loop {
            let remaining_deadline_ms = match turn_budget_ms {
                Some(total) => {
                    let rem = total.saturating_sub(spent_turn_ms);
                    if rem == 0 {
                        let _ =
                            self.record_latency(None, None, true, PackScope::LocalInclusive, sink);
                        return Err(LlamaClientError::TurnDeadlineExceeded);
                    }
                    Some(rem)
                }
                None => None,
            };
            attempt = attempt.saturating_add(1);
            let mut text = ConfinedText::empty();
            let attempt_permit = match take_next_attempt_permit(&mut permit_slot) {
                Ok(p) => p,
                Err(err) => {
                    if is_latency_fault(&err) {
                        let _ =
                            self.record_latency(None, None, true, PackScope::LocalInclusive, sink);
                    }
                    return Err(err);
                }
            };
            let res = self.send_sse_attempt(
                endpoint,
                payload,
                attempt_permit,
                dialect,
                remaining_deadline_ms,
                &mut |ev| {
                    if let Some(raw_slot) = ev.id_slot {
                        observed_slots.observe(raw_slot);
                    }
                    if !ev.is_done_marker {
                        text.push_str_scrubbing(&ev.text);
                    }
                    Ok(StreamControl::Continue)
                },
            );
            match res {
                Ok(timing) => return Ok((text, attempt, timing)),
                Err(LlamaClientError::Http(HttpError::HttpStatus { status }))
                    if matches!(status, 429 | 503) =>
                {
                    spent_turn_ms = spent_turn_ms
                        .saturating_add(u64::from(self.transport.last_attempt_elapsed_ms()));
                    if attempt > max_retries {
                        let _ =
                            self.record_latency(None, None, true, PackScope::LocalInclusive, sink);
                        return Err(LlamaClientError::RetryBudgetExhausted {
                            last_status: status,
                        });
                    }
                }
                Err(err) => {
                    if is_latency_fault(&err) {
                        let _ =
                            self.record_latency(None, None, true, PackScope::LocalInclusive, sink);
                    }
                    return Err(err);
                }
            }
        }
    }

    #[inline]
    fn next_epoch_for_scope(&mut self, scope: PackScope) -> LogicalEpoch {
        let counter = match scope {
            PackScope::PublicOnly => &mut self.public_session.turn_epoch,
            PackScope::LocalInclusive => &mut self.confined_session.turn_epoch,
        };
        *counter = counter.saturating_add(1);
        LogicalEpoch::new(*counter)
    }

    fn try_erase_kv_slot<S: EventSink>(
        &mut self,
        endpoint: LoopbackEndpoint,
        slot_id: u32,
        allow_clear: bool,
        permit: LoopbackCleanupPermit,
        sink: &mut S,
    ) {
        let epoch = self.next_epoch_for_scope(PackScope::LocalInclusive);
        if self.config.wire_capabilities.slot_control == Lacuna::Unobserved {
            self.confined_session.escalate_permanent();
            sink.record(
                SanitizedEvent::new(
                    self.config.space_id_raw,
                    epoch,
                    Lacuna::Unobserved,
                    TensionKind::None,
                    PackScope::LocalInclusive,
                    DiagnosticEventCode::KvSlotEraseUnavailable,
                )
                .with_metrics(0, 0, slot_id),
            );
            return;
        }
        let erase_res =
            self.transport
                .post_slot_erase(endpoint, slot_id, self.auth_token.as_ref(), permit);
        match erase_res {
            Ok(status) if (200..=299).contains(&status) => {
                if allow_clear {
                    self.confined_session.clear_if_matching_slot(slot_id);
                }
                sink.record(
                    SanitizedEvent::new(
                        self.config.space_id_raw,
                        epoch,
                        if allow_clear {
                            Lacuna::Interior
                        } else {
                            Lacuna::Exterior
                        },
                        TensionKind::None,
                        PackScope::LocalInclusive,
                        if allow_clear {
                            DiagnosticEventCode::KvSlotErased
                        } else {
                            DiagnosticEventCode::KvSlotEraseUnavailable
                        },
                    )
                    .with_metrics(
                        if allow_clear { 128 } else { 0 },
                        status,
                        slot_id,
                    ),
                );
            }
            Ok(status) => {
                // `404` / `405` or non-2xx: preserve fail-closed taint latch without failing turn.
                sink.record(
                    SanitizedEvent::new(
                        self.config.space_id_raw,
                        epoch,
                        Lacuna::Exterior,
                        TensionKind::None,
                        PackScope::LocalInclusive,
                        DiagnosticEventCode::KvSlotEraseUnavailable,
                    )
                    .with_metrics(0, status, slot_id),
                );
            }
            Err(_) => {
                sink.record(
                    SanitizedEvent::new(
                        self.config.space_id_raw,
                        epoch,
                        Lacuna::Undefined,
                        TensionKind::None,
                        PackScope::LocalInclusive,
                        DiagnosticEventCode::KvSlotEraseUnavailable,
                    )
                    .with_metrics(0, 0, slot_id),
                );
            }
        }
    }

    pub(crate) fn record_latency<S: EventSink>(
        &mut self,
        ttft_ms: Option<u32>,
        itl_ms: Option<u32>,
        faulted: bool,
        scope: PackScope,
        sink: &mut S,
    ) -> LatencyPressureSample {
        let filter = match scope {
            PackScope::PublicOnly => &mut self.public_session.latency_filter,
            PackScope::LocalInclusive => &mut self.confined_session.latency_filter,
        };
        let was_pressured = filter.current_sample().pressured;
        let sample = filter.observe_ms(ttft_ms, itl_ms, faulted);
        let epoch = self.next_epoch_for_scope(scope);
        if faulted {
            sink.record(
                SanitizedEvent::new(
                    self.config.space_id_raw,
                    epoch,
                    Lacuna::Undefined,
                    TensionKind::None,
                    scope,
                    DiagnosticEventCode::ExternalFaultLatched,
                )
                .with_metrics(0, 0, ttft_ms.unwrap_or(0)),
            );
        } else if !was_pressured && sample.pressured {
            sink.record(
                SanitizedEvent::new(
                    self.config.space_id_raw,
                    epoch,
                    Lacuna::Exterior,
                    TensionKind::None,
                    scope,
                    DiagnosticEventCode::LatencyPressureElevated,
                )
                .with_metrics(sample.headroom_q7, 0, ttft_ms.unwrap_or(0)),
            );
        } else if was_pressured && !sample.pressured {
            sink.record(
                SanitizedEvent::new(
                    self.config.space_id_raw,
                    epoch,
                    Lacuna::Interior,
                    TensionKind::None,
                    scope,
                    DiagnosticEventCode::LatencyPressureRecovered,
                )
                .with_metrics(sample.headroom_q7, 0, ttft_ms.unwrap_or(0)),
            );
        }
        sample
    }
}

pub(crate) fn merge_server_timings(slot: &mut Option<ServerTimings>, incoming: ServerTimings) {
    slot.get_or_insert_with(ServerTimings::default)
        .merge_from(incoming);
}

type PublicRetryCapture = (
    String,
    u8,
    u8,
    u32,
    TransportTurnTiming,
    u32,
    Option<ServerTimings>,
    Option<i32>,
    Option<FinishReason>,
);

#[derive(Clone, Copy)]
struct ObservedConfinedSlots {
    dedicated: Option<u32>,
    last_non_negative: Option<u32>,
    unexpected_slot: Option<u32>,
    saw_negative_slot: bool,
}

impl ObservedConfinedSlots {
    #[inline]
    const fn new(dedicated: Option<u32>) -> Self {
        Self {
            dedicated,
            last_non_negative: None,
            unexpected_slot: None,
            saw_negative_slot: false,
        }
    }

    #[inline]
    fn observe(&mut self, raw_slot: i64) {
        match u32::try_from(raw_slot) {
            Ok(slot_u32) => {
                self.last_non_negative = Some(slot_u32);
                if self.dedicated.is_some_and(|pinned| pinned != slot_u32)
                    && self.unexpected_slot.is_none()
                {
                    self.unexpected_slot = Some(slot_u32);
                }
            }
            Err(_) => {
                self.saw_negative_slot = true;
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum OutboundPayload<'a> {
    Plain(&'a [u8]),
    Confined(&'a ConfinedWireBody),
}
