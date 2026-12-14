// name: bridges/llama/src/client.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Transport-agnostic sidecar client (`0 std::net`, `0 unsafe`, `0` external deps) orchestrating:
//! - KV cache taint latching (`kv_tainted_by_confined`) with post-confined `/slots/{id}?action=erase`
//!   and fail-closed `cache_prompt: false` fallback on `404` / `405` or transport failure,
//! - Bounded retries (`<= 2`) on transient `429` / `503` responses (including post-abort `503`),
//! - Pure `LatencyPressureFilter` telemetry conversion into `BoundBank`-compatible `AxisReading`,
//! - Bounded Gray-Box streaming control with [`crate::gray_box::GrayBoxPipeline`] and `EventSink`
//!   integration.

use liminika_host::{AxisId, AxisReading};
use liminika_liminal::{Lacuna, LogicalEpoch, TensionKind};
use liminika_llm::confinement::{PackScope, PublicText};
use liminika_llm::diagnostics::{
    DiagnosticEventCode, EventSink, LatencyPressureConfig, LatencyPressureFilter,
    LatencyPressureSample, SanitizedEvent,
};
use liminika_llm::packer::{PackCandidate, ScopedPackOutcome};

use crate::endpoint::LoopbackEndpoint;
use crate::error::{BridgeError, HttpError};
use crate::gray_box::{GrayBoxAction, GrayBoxPipeline};
use crate::host_bridge::latency_sample_to_axis_reading;
use crate::http::{DEFAULT_MAX_RESPONSE_BYTES, StreamCompletionSummary, StreamControl};
use crate::json_stream::TokenEvent;
use crate::wire::{InferenceDialect, LoopbackConfinedRequest, PublicCompletionRequest};

/// Hard ceiling on transient HTTP `429` / `503` retries per turn.
pub const MAX_TRANSIENT_RETRIES: u8 = 2;

/// Strategy used after a bounded Gray-Box early abort when regenerating the response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionResumeMode {
    /// Restart generation cleanly from scratch with the guard-prioritized repacked context
    /// (mandatory default for chat dialects and recommended baseline).
    RestartFromScratch,
    /// Explicit opt-in for `/completion` dialect only: append safe partial prefix before continuing.
    AppendPartialPrefix,
}

/// Measured timing metadata returned by a [`StreamTransport`] execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransportTurnTiming {
    /// Stream completion summary from HTTP/SSE decoding.
    pub stream: StreamCompletionSummary,
    /// Time-to-first-token in milliseconds (`None` if zero tokens arrived before close).
    pub ttft_ms: Option<u32>,
    /// Mean inter-token latency in milliseconds (`None` if `< 2` tokens arrived).
    pub mean_itl_ms: Option<u32>,
}

/// Abstract stream transport separating pure client logic (`0 std::net`) from physical loopback
/// TCP sockets ([`crate::transport::TcpLoopbackTransport`]).
pub trait StreamTransport {
    /// Sends a `POST` request with `body` to `endpoint` + `path` and streams decoded [`TokenEvent`]
    /// chunks to `on_event`.
    fn execute_sse_post(
        &mut self,
        endpoint: LoopbackEndpoint,
        path: &str,
        body: &[u8],
        dialect: InferenceDialect,
        max_response_bytes: usize,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, BridgeError>,
    ) -> Result<TransportTurnTiming, BridgeError>;

    /// Sends a `POST /slots/{slot_id}?action=erase` control call, returning the raw HTTP status.
    fn post_slot_erase(
        &mut self,
        endpoint: LoopbackEndpoint,
        slot_id: u32,
    ) -> Result<u16, BridgeError>;
}

/// Outcome returned by [`LlamaSidecarClient`] after completing a public or confined turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarTurnResult {
    /// Final accumulated response text from the completing attempt.
    pub text: String,
    /// Number of HTTP attempts executed (including transient retries and Gray-Box rewinds).
    pub attempts: u8,
    /// Number of Gray-Box rewinds performed (`<= 2`).
    pub rewinds_performed: u8,
    /// Latest normalized latency pressure sample derived from transport timings.
    pub latency_sample: LatencyPressureSample,
    /// Current state of the KV cache taint latch after this turn.
    pub kv_tainted_by_confined: bool,
    /// `true` when `cache_prompt: false` was enforced on the outgoing request.
    pub cache_prompt_forced_off: bool,
}

/// Configuration for [`LlamaSidecarClient`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SidecarClientConfig {
    /// Maximum response body byte ceiling enforced per HTTP attempt.
    pub max_response_bytes: usize,
    /// Maximum retries on transient HTTP `429` / `503` (clamped `<= MAX_TRANSIENT_RETRIES`).
    pub max_transient_retries: u8,
    /// Latency-to-pressure hysteresis filter configuration.
    pub latency_config: LatencyPressureConfig,
    /// Anonymous physical axis index (`0..8`) used when exporting [`AxisReading`].
    pub latency_axis: AxisId,
    /// Resume strategy on Gray-Box rewind (defaults to [`CompletionResumeMode::RestartFromScratch`]).
    pub resume_mode: CompletionResumeMode,
    /// Space identifier stamped into client-level [`SanitizedEvent`] records.
    pub space_id_raw: u32,
}

impl SidecarClientConfig {
    /// Constructs a conservative default configuration bound to `latency_axis`.
    #[inline]
    #[must_use]
    pub const fn new(latency_axis: AxisId) -> Self {
        Self {
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            max_transient_retries: MAX_TRANSIENT_RETRIES,
            latency_config: LatencyPressureConfig::consumer_floor(),
            latency_axis,
            resume_mode: CompletionResumeMode::RestartFromScratch,
            space_id_raw: 1,
        }
    }
}

/// Transport-agnostic sidecar client managing KV taint latching, retries, latency telemetry, and
/// bounded Gray-Box streaming.
pub struct LlamaSidecarClient<T: StreamTransport> {
    transport: T,
    config: SidecarClientConfig,
    latency_filter: LatencyPressureFilter,
    kv_tainted_by_confined: bool,
    turn_epoch: u32,
}

impl<T: StreamTransport> LlamaSidecarClient<T> {
    /// Constructs a new sidecar client wrapping `transport` with clean KV latch state.
    #[must_use]
    pub const fn new(transport: T, config: SidecarClientConfig) -> Self {
        Self {
            transport,
            config,
            latency_filter: LatencyPressureFilter::new(config.latency_config),
            kv_tainted_by_confined: false,
            turn_epoch: 0,
        }
    }

    /// Returns `true` while a prior confined turn keeps the fail-closed KV taint latch active.
    #[inline]
    #[must_use]
    pub const fn is_kv_tainted(&self) -> bool {
        self.kv_tainted_by_confined
    }

    /// Returns the latest normalized latency pressure sample.
    #[inline]
    #[must_use]
    pub const fn latest_latency_sample(&self) -> LatencyPressureSample {
        self.latency_filter.current_sample()
    }

    /// Exports the latest latency pressure sample as an anonymous `BoundBank`-compatible
    /// [`AxisReading`].
    #[inline]
    #[must_use]
    pub const fn latest_axis_reading(&self) -> AxisReading {
        latency_sample_to_axis_reading(
            self.config.latency_axis,
            self.latency_filter.current_sample(),
        )
    }

    /// Borrows the underlying transport (useful for mock inspection in deterministic tests).
    #[inline]
    #[must_use]
    pub const fn transport(&self) -> &T {
        &self.transport
    }

    /// Executes a strictly public streaming turn (`PublicCompletionRequest`), enforcing
    /// `cache_prompt: false` automatically whenever `kv_tainted_by_confined` is active.
    pub fn run_public_turn<S: EventSink>(
        &mut self,
        request: &PublicCompletionRequest,
        sink: &mut S,
    ) -> Result<SidecarTurnResult, BridgeError> {
        let force_no_cache = self.kv_tainted_by_confined;
        let body = request.encode_json_body(force_no_cache)?;
        let (text, attempts, timing) = self.execute_with_bounded_retry(
            request.endpoint,
            request.dialect.endpoint_path(),
            &body,
            request.dialect,
            PackScope::PublicOnly,
            sink,
        )?;
        let sample = self.record_latency(
            timing.ttft_ms,
            timing.mean_itl_ms,
            false,
            PackScope::PublicOnly,
            sink,
        );
        Ok(SidecarTurnResult {
            text,
            attempts,
            rewinds_performed: 0,
            latency_sample: sample,
            kv_tainted_by_confined: self.kv_tainted_by_confined,
            cache_prompt_forced_off: force_no_cache || !request.cache_prompt,
        })
    }

    /// Executes a strictly loopback-only confined turn (`LoopbackConfinedRequest`):
    /// - Latches `kv_tainted_by_confined = true` before transmission,
    /// - Encodes into a redacted, drop-scrubbed [`crate::wire::ConfinedWireBody`] with
    ///   `"cache_prompt": false` forced at the type level,
    /// - Attempts `/slots/{id}?action=erase` after the turn; on `404`/`405` or transport error,
    ///   preserves inference availability while keeping `kv_tainted_by_confined = true` fail-closed.
    pub fn run_confined_turn<S: EventSink>(
        &mut self,
        request: &LoopbackConfinedRequest,
        sink: &mut S,
    ) -> Result<SidecarTurnResult, BridgeError> {
        self.kv_tainted_by_confined = true;
        self.turn_epoch = self.turn_epoch.saturating_add(1);
        sink.record(SanitizedEvent::new(
            self.config.space_id_raw,
            LogicalEpoch::new(self.turn_epoch),
            Lacuna::Interior,
            TensionKind::None,
            PackScope::LocalInclusive,
            DiagnosticEventCode::KvTaintLatched,
        ));

        let body = request.encode_confined_body()?;
        let outcome = self.execute_with_bounded_retry(
            request.endpoint,
            request.dialect.endpoint_path(),
            body.as_wire_bytes(),
            request.dialect,
            PackScope::LocalInclusive,
            sink,
        );
        drop(body);

        if let Some(slot_id) = request.dedicated_slot_id {
            self.try_erase_kv_slot(request.endpoint, slot_id, sink);
        }

        let (text, attempts, timing) = outcome?;
        let sample = self.record_latency(
            timing.ttft_ms,
            timing.mean_itl_ms,
            false,
            PackScope::LocalInclusive,
            sink,
        );
        Ok(SidecarTurnResult {
            text,
            attempts,
            rewinds_performed: 0,
            latency_sample: sample,
            kv_tainted_by_confined: self.kv_tainted_by_confined,
            cache_prompt_forced_off: true,
        })
    }

    /// Executes a public turn under the full 3-stage [`GrayBoxPipeline`]:
    /// if the downward interpreter emits [`GrayBoxAction::EarlyAbortAndRepack`], the active socket
    /// is cut immediately (`StreamControl::AbortEarly`), candidates are repacked with
    /// `PackPriority::GuardRequired` strictly under `PackScope::PublicOnly`, and generation retries
    /// within the bounded rewind budget (`<= 2`).
    pub fn run_public_gray_box_turn<F, S>(
        &mut self,
        base_request: &PublicCompletionRequest,
        candidates: &[PackCandidate],
        pipeline: &mut GrayBoxPipeline,
        token_counter: F,
        sink: &mut S,
    ) -> Result<SidecarTurnResult, BridgeError>
    where
        F: Fn(&str) -> usize,
        S: EventSink,
    {
        if !pipeline.downward().scope().is_public_only() {
            return Err(BridgeError::InvalidRequest);
        }
        let mut active_req = base_request.clone();
        let mut total_attempts = 0u8;
        let mut rewinds_performed = 0u8;

        loop {
            let force_no_cache = self.kv_tainted_by_confined;
            let body = active_req.encode_json_body(force_no_cache)?;
            let mut retry_idx = 0u8;
            let max_retries = self.config.max_transient_retries.min(MAX_TRANSIENT_RETRIES);
            let (accumulated, pending_repack, fail_closed, timing) = loop {
                total_attempts = total_attempts.saturating_add(1);
                let mut accumulated = String::new();
                let mut pending_repack = None;
                let mut fail_closed = false;

                let res = self.transport.execute_sse_post(
                    active_req.endpoint,
                    active_req.dialect.endpoint_path(),
                    &body,
                    active_req.dialect,
                    self.config.max_response_bytes,
                    &mut |ev| {
                        if ev.is_done_marker {
                            return Ok(StreamControl::Continue);
                        }
                        let step = pipeline.step_token(&ev, false, sink);
                        match step.action {
                            GrayBoxAction::Continue => {
                                accumulated.push_str(&ev.text);
                                Ok(StreamControl::Continue)
                            }
                            GrayBoxAction::EarlyAbortAndRepack(hint) => {
                                pending_repack = Some(hint);
                                Ok(StreamControl::AbortEarly)
                            }
                            GrayBoxAction::FailClosedAbort => {
                                fail_closed = true;
                                Ok(StreamControl::AbortEarly)
                            }
                        }
                    },
                );
                match res {
                    Ok(t) => break (accumulated, pending_repack, fail_closed, t),
                    Err(BridgeError::Http(HttpError::HttpStatus { status }))
                        if matches!(status, 429 | 503) =>
                    {
                        if retry_idx >= max_retries {
                            let _ =
                                self.record_latency(None, None, true, PackScope::PublicOnly, sink);
                            return Err(BridgeError::RetryBudgetExhausted {
                                last_status: status,
                            });
                        }
                        retry_idx = retry_idx.saturating_add(1);
                    }
                    Err(err) => {
                        let _ = self.record_latency(None, None, true, PackScope::PublicOnly, sink);
                        return Err(err);
                    }
                }
            };

            let sample = self.record_latency(
                timing.ttft_ms,
                timing.mean_itl_ms,
                fail_closed,
                PackScope::PublicOnly,
                sink,
            );

            if fail_closed {
                return Err(BridgeError::FailClosedAborted);
            }
            if let Some(repack_hint) = pending_repack {
                rewinds_performed = rewinds_performed.saturating_add(1);
                let partial_prefix = pipeline.upward().generated_text().to_string();
                let repacked = pipeline.repack_for_guard_recovery(
                    repack_hint,
                    candidates,
                    &token_counter,
                    sink,
                );
                let ScopedPackOutcome::Public { context, .. } = repacked else {
                    return Err(BridgeError::InvalidRequest);
                };
                active_req.packed_context = Some(context);
                if self.config.resume_mode == CompletionResumeMode::AppendPartialPrefix
                    && active_req.dialect == InferenceDialect::LlamaCompletion
                    && !partial_prefix.is_empty()
                {
                    let combined =
                        format!("{}\n{}", base_request.user_prompt.as_str(), partial_prefix);
                    active_req.user_prompt = PublicText::new(combined);
                }
                continue;
            }

            return Ok(SidecarTurnResult {
                text: accumulated,
                attempts: total_attempts,
                rewinds_performed,
                latency_sample: sample,
                kv_tainted_by_confined: self.kv_tainted_by_confined,
                cache_prompt_forced_off: force_no_cache || !active_req.cache_prompt,
            });
        }
    }

    fn execute_with_bounded_retry<S: EventSink>(
        &mut self,
        endpoint: LoopbackEndpoint,
        path: &str,
        body: &[u8],
        dialect: InferenceDialect,
        scope: PackScope,
        sink: &mut S,
    ) -> Result<(String, u8, TransportTurnTiming), BridgeError> {
        let max_retries = self.config.max_transient_retries.min(MAX_TRANSIENT_RETRIES);
        let mut attempt = 0u8;
        loop {
            attempt = attempt.saturating_add(1);
            let mut text = String::new();
            let res = self.transport.execute_sse_post(
                endpoint,
                path,
                body,
                dialect,
                self.config.max_response_bytes,
                &mut |ev| {
                    if !ev.is_done_marker {
                        text.push_str(&ev.text);
                    }
                    Ok(StreamControl::Continue)
                },
            );
            match res {
                Ok(timing) => return Ok((text, attempt, timing)),
                Err(BridgeError::Http(HttpError::HttpStatus { status }))
                    if matches!(status, 429 | 503) =>
                {
                    if attempt > max_retries {
                        let _ = self.record_latency(None, None, true, scope, sink);
                        return Err(BridgeError::RetryBudgetExhausted {
                            last_status: status,
                        });
                    }
                }
                Err(err) => {
                    let _ = self.record_latency(None, None, true, scope, sink);
                    return Err(err);
                }
            }
        }
    }

    fn try_erase_kv_slot<S: EventSink>(
        &mut self,
        endpoint: LoopbackEndpoint,
        slot_id: u32,
        sink: &mut S,
    ) {
        self.turn_epoch = self.turn_epoch.saturating_add(1);
        match self.transport.post_slot_erase(endpoint, slot_id) {
            Ok(status) if (200..=299).contains(&status) => {
                self.kv_tainted_by_confined = false;
                sink.record(
                    SanitizedEvent::new(
                        self.config.space_id_raw,
                        LogicalEpoch::new(self.turn_epoch),
                        Lacuna::Interior,
                        TensionKind::None,
                        PackScope::LocalInclusive,
                        DiagnosticEventCode::KvSlotErased,
                    )
                    .with_metrics(128, status, slot_id),
                );
            }
            Ok(status) => {
                // `404` / `405` or non-2xx: preserve fail-closed taint latch without failing turn.
                self.kv_tainted_by_confined = true;
                sink.record(
                    SanitizedEvent::new(
                        self.config.space_id_raw,
                        LogicalEpoch::new(self.turn_epoch),
                        Lacuna::Exterior,
                        TensionKind::None,
                        PackScope::LocalInclusive,
                        DiagnosticEventCode::KvSlotEraseUnavailable,
                    )
                    .with_metrics(0, status, slot_id),
                );
            }
            Err(_) => {
                self.kv_tainted_by_confined = true;
                sink.record(
                    SanitizedEvent::new(
                        self.config.space_id_raw,
                        LogicalEpoch::new(self.turn_epoch),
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

    fn record_latency<S: EventSink>(
        &mut self,
        ttft_ms: Option<u32>,
        itl_ms: Option<u32>,
        faulted: bool,
        scope: PackScope,
        sink: &mut S,
    ) -> LatencyPressureSample {
        let was_pressured = self.latency_filter.current_sample().pressured;
        let sample = self.latency_filter.observe_ms(ttft_ms, itl_ms, faulted);
        self.turn_epoch = self.turn_epoch.saturating_add(1);
        if faulted {
            sink.record(
                SanitizedEvent::new(
                    self.config.space_id_raw,
                    LogicalEpoch::new(self.turn_epoch),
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
                    LogicalEpoch::new(self.turn_epoch),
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
                    LogicalEpoch::new(self.turn_epoch),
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
