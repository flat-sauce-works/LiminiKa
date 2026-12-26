// name: apps/liminika/llama/src/client.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Transport-agnostic sidecar client (`0 std::net`, `0 unsafe`, `0` external deps) orchestrating:
//! - KV cache taint latching (`kv_tainted_by_confined`) with post-confined `/slots/{id}?action=erase`
//!   and fail-closed `cache_prompt: false` fallback on `404` / `405` or transport failure,
//! - Bounded retries (`<= 2`) on transient `429` / `503` responses (including post-abort `503`),
//! - Pure `LatencyPressureFilter` telemetry conversion into `BoundBank`-compatible `AxisReading`,
//! - Bounded closed-loop streaming control with [`crate::stream_arbiter::StreamArbiter`] and
//!   `EventSink` integration.

use core::fmt;

use liminika_liminal::{Lacuna, LogicalEpoch, TensionKind};
use liminika_llm::confinement::{ConfinedText, PackScope, PublicText, REDACTED_LABEL};
use liminika_llm::diagnostics::{
    DiagnosticEventCode, EventSink, LatencyPressureConfig, LatencyPressureFilter,
    LatencyPressureSample, SanitizedEvent,
};
use liminika_llm::http::{DEFAULT_MAX_RESPONSE_BYTES, StreamCompletionSummary, StreamControl};
use liminika_llm::json_stream::{ServerTimings, TokenEvent};
use liminika_llm::packer::{PackCandidate, ScopedPackOutcome};
use liminika_llm::stream_arbiter::{ArbiterAction, StreamArbiter};
use liminika_llm::wire::{
    ConfinedAuthToken, ConfinedWireBody, LoopbackConfinedRequest, PublicCompletionRequest,
};
use liminika_llm::wire_error::WireDialect;
use liminika_platform_net::LoopbackEndpoint;
use liminika_runtime::{
    AxisId, AxisReading, EgressPermit, LoopbackConfinedPermit, LoopbackErasePermit,
    LoopbackInferencePermit,
};

use crate::error::{HttpError, LlamaClientError};
use crate::kv_prefix::{PublicKvPrefixState, PublicStablePrefixHint};
use crate::loopback_target_to_endpoint;
use crate::runtime_telemetry::latency_sample_to_axis_reading;

/// Hard ceiling on transient HTTP `429` / `503` retries per turn.
pub const MAX_TRANSIENT_RETRIES: u8 = 2;

/// Strategy used after a bounded stream-arbiter early abort when regenerating the response.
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

/// Move-only zone-typed affine permit authorizing one physical loopback connection attempt.
#[derive(Debug)]
pub enum LoopbackAttemptPermit {
    /// Public-zone loopback egress authorization.
    Public(EgressPermit),
    /// Confined numeric-loopback inference authorization.
    ConfinedInference(LoopbackInferencePermit),
}

impl LoopbackAttemptPermit {
    /// Splits off one single-use leaf permit from the conserved turn retry budget.
    #[inline]
    fn take_retry_permit(&mut self) -> Option<Self> {
        match self {
            Self::Public(p) => p.take_retry_permit().map(Self::Public),
            Self::ConfinedInference(p) => p.take_retry_permit().map(Self::ConfinedInference),
        }
    }
}

/// Draws the next affine single-attempt permit from `slot`, splitting a leaf retry permit while
/// extra budget remains and moving the final permit out on the last attempt.
#[inline]
fn take_next_attempt_permit(
    slot: &mut Option<LoopbackAttemptPermit>,
) -> Result<LoopbackAttemptPermit, LlamaClientError> {
    if let Some(current) = slot.as_mut()
        && let Some(leaf) = current.take_retry_permit()
    {
        return Ok(leaf);
    }
    slot.take().ok_or(LlamaClientError::FailClosedAborted)
}

/// Parameters for a single loopback HTTP/SSE `POST` attempt (consuming `permit` by value).
pub struct SsePostParams<'a> {
    /// Validated numeric loopback endpoint.
    pub endpoint: LoopbackEndpoint,
    /// HTTP request target path (e.g., `/completion` or `/v1/chat/completions`).
    pub path: &'a str,
    /// Serialized JSON request payload bytes.
    pub body: &'a [u8],
    /// Optional validated Move-only bearer authentication token.
    pub auth: Option<&'a ConfinedAuthToken>,
    /// Move-only zone-typed Clearance-minted permit authorizing this loopback socket connection.
    pub permit: LoopbackAttemptPermit,
    /// Target inference streaming dialect.
    pub dialect: WireDialect,
    /// Hard cumulative response byte ceiling.
    pub max_response_bytes: usize,
}

/// Abstract stream transport separating pure client logic (`0 std::net`) from physical loopback
/// TCP sockets ([`crate::transport::TcpLoopbackTransport`]).
pub trait StreamTransport: Send {
    /// Sends a `POST` request described by `params` (consuming a Clearance-minted
    /// [`LoopbackAttemptPermit`] by value and optional [`ConfinedAuthToken`]) and streams decoded
    /// [`TokenEvent`] chunks to `on_event`.
    fn execute_sse_post(
        &mut self,
        params: SsePostParams<'_>,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
    ) -> Result<TransportTurnTiming, LlamaClientError>;

    /// Sends a `POST /slots/{slot_id}?action=erase` control call by consuming a move-only
    /// [`LoopbackErasePermit`] with optional [`ConfinedAuthToken`] bearer header, returning the
    /// raw HTTP status.
    fn post_slot_erase(
        &mut self,
        endpoint: LoopbackEndpoint,
        slot_id: u32,
        auth: Option<&ConfinedAuthToken>,
        permit: LoopbackErasePermit,
    ) -> Result<u16, LlamaClientError>;
}

/// Borrowed input bundle for [`LlamaSidecarClient::run_public_arbitrated_turn_with_prefix`].
pub struct PublicArbitratedTurnInput<'a> {
    /// Base public completion request template.
    pub request: &'a PublicCompletionRequest,
    /// Optional Public-only 1-slot `StablePrefix` KV sharing hint.
    pub prefix_hint: Option<PublicStablePrefixHint>,
    /// Public context candidates available for guard-priority repacking on rewind.
    pub candidates: &'a [PackCandidate],
}

/// Outcome returned by [`LlamaSidecarClient`] after completing a strictly public turn
/// (`run_public_turn` or `run_public_arbitrated_turn`).
#[derive(Debug, Clone, PartialEq)]
pub struct PublicTurnResult {
    /// Final accumulated public response text from the completing attempt (including preserved
    /// accepted prefixes when [`CompletionResumeMode::AppendPartialPrefix`] rewound).
    pub text: String,
    /// Number of HTTP attempts executed (including transient retries and stream-arbiter rewinds).
    pub attempts: u8,
    /// Number of stream-arbiter rewinds performed (`<= 2`).
    pub rewinds_performed: u8,
    /// Latest normalized latency pressure sample derived from transport timings.
    pub latency_sample: LatencyPressureSample,
    /// Current state of the KV cache taint latch after this turn.
    pub kv_tainted_by_confined: bool,
    /// `true` when `cache_prompt: false` was enforced on the outgoing request.
    pub cache_prompt_forced_off: bool,
    /// `true` when this turn reused a matching public 1-slot `StablePrefix` KV boundary.
    pub kv_prefix_reused: bool,
    /// Cumulative bounded candidate token alternatives decoded across the completing attempt.
    pub top_candidates_observed: u32,
    /// Latest finite server-reported timing and cache metrics from the completing attempt.
    pub server_timings: Option<ServerTimings>,
    /// Last finite selected-token log-probability quantized in pure-integer milli-nats
    /// (`round(logprob * 1000)`), keeping `liminika-llama` strictly `zero_float`.
    pub last_token_logprob_milli: Option<i32>,
}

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
             latency_sample: {:?}, kv_tainted_by_confined: {}, cache_prompt_forced_off: {} }}",
            REDACTED_LABEL,
            self.attempts,
            self.rewinds_performed,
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
    /// Resume strategy on arbiter rewind (defaults to [`CompletionResumeMode::RestartFromScratch`]).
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

/// Transport-agnostic sidecar client managing KV taint latching, retries, partitioned latency
/// telemetry, and bounded closed-loop stream arbitration.
///
/// Confined (`LoopbackConfinedRequest`) turns use physically partitioned epoch counters and
/// latency-pressure filters so confined latency, retries, or faults achieve 0-bit non-interference
/// with public `EventSink` records, `latest_latency_sample()`, and `latest_axis_reading()`.
pub struct LlamaSidecarClient<T: StreamTransport> {
    transport: T,
    config: SidecarClientConfig,
    auth_token: Option<ConfinedAuthToken>,
    public_latency_filter: LatencyPressureFilter,
    confined_latency_filter: LatencyPressureFilter,
    kv_tainted_by_confined: bool,
    kv_taint_permanent: bool,
    public_kv_prefix: PublicKvPrefixState,
    public_turn_epoch: u32,
    confined_turn_epoch: u32,
}

impl<T: StreamTransport> LlamaSidecarClient<T> {
    /// Constructs a new sidecar client wrapping `transport` with clean KV latch state.
    #[must_use]
    pub const fn new(transport: T, config: SidecarClientConfig) -> Self {
        Self {
            transport,
            config,
            auth_token: None,
            public_latency_filter: LatencyPressureFilter::new(config.latency_config),
            confined_latency_filter: LatencyPressureFilter::new(config.latency_config),
            kv_tainted_by_confined: false,
            kv_taint_permanent: false,
            public_kv_prefix: PublicKvPrefixState::new(),
            public_turn_epoch: 0,
            confined_turn_epoch: 0,
        }
    }

    /// Attaches a validated, Move-only [`ConfinedAuthToken`] used to emit
    /// `Authorization: Bearer <token>` inside drop-scrubbed [`ConfinedWireBody`] frames.
    #[must_use]
    pub fn with_auth_token(mut self, token: ConfinedAuthToken) -> Self {
        self.auth_token = Some(token);
        self
    }

    /// Replaces or clears the client's [`ConfinedAuthToken`] (immediately drop-scrubbing any prior
    /// token).
    pub fn set_auth_token(&mut self, token: Option<ConfinedAuthToken>) {
        self.auth_token = token;
    }

    /// Returns `true` when an authenticated bearer token is configured on this client.
    #[inline]
    #[must_use]
    pub const fn has_auth_token(&self) -> bool {
        self.auth_token.is_some()
    }

    /// Returns `true` while a prior confined turn keeps the fail-closed KV taint latch active.
    #[inline]
    #[must_use]
    pub const fn is_kv_tainted(&self) -> bool {
        self.kv_tainted_by_confined
    }

    /// Returns `true` when an explicit OpenAI-dialect confined turn permanently locked the KV
    /// taint latch so `/slots/{id}?action=erase` can no longer clear it.
    #[inline]
    #[must_use]
    pub const fn is_kv_taint_permanent(&self) -> bool {
        self.kv_taint_permanent
    }

    /// Returns the currently tracked public 1-slot `StablePrefix` digest (`None` when cold,
    /// reset after mismatch, or invalidated by any confined turn).
    #[inline]
    #[must_use]
    pub const fn active_public_prefix_digest(&self) -> Option<u64> {
        self.public_kv_prefix.active_digest()
    }

    /// Returns the currently tracked shared public KV slot identifier, if any.
    #[inline]
    #[must_use]
    pub const fn active_public_kv_slot(&self) -> Option<u32> {
        self.public_kv_prefix.active_slot_id()
    }

    /// Explicitly invalidates tracked public 1-slot `StablePrefix` KV reuse state.
    #[inline]
    pub fn invalidate_public_prefix_cache(&mut self) {
        self.public_kv_prefix.invalidate();
    }

    /// Returns the latest strictly public-partition normalized latency pressure sample (0-bit
    /// non-interference with confined turns).
    #[inline]
    #[must_use]
    pub const fn latest_latency_sample(&self) -> LatencyPressureSample {
        self.public_latency_filter.current_sample()
    }

    /// Returns the latest confined-partition normalized latency pressure sample for local-only
    /// diagnostics.
    #[inline]
    #[must_use]
    pub const fn confined_latency_sample(&self) -> LatencyPressureSample {
        self.confined_latency_filter.current_sample()
    }

    /// Exports the latest strictly public-partition latency pressure sample as an anonymous
    /// `BoundBank`-compatible [`AxisReading`].
    #[inline]
    #[must_use]
    pub const fn latest_axis_reading(&self) -> AxisReading {
        latency_sample_to_axis_reading(
            self.config.latency_axis,
            self.public_latency_filter.current_sample(),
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
    /// When `prefix_hint` is `Some` on native `/completion`:
    /// - Matching `(stable_prefix_digest, shared_slot_id)` reuses the slot with
    ///   `cache_prompt: true` and `n_keep`,
    /// - Mismatched digest resets slot reuse fail-closed (`cache_prompt: false`, `n_keep: None`),
    /// - Any active `kv_tainted_by_confined` latch forces `cache_prompt: false` and clears state.
    pub fn run_public_turn_with_prefix<S: EventSink>(
        &mut self,
        request: &PublicCompletionRequest,
        prefix_hint: Option<PublicStablePrefixHint>,
        permit: EgressPermit,
        sink: &mut S,
    ) -> Result<PublicTurnResult, LlamaClientError> {
        if !permit.is_public_only() {
            return Err(LlamaClientError::FailClosedAborted);
        }
        let endpoint = loopback_target_to_endpoint(request.target)?;
        let prepared = self.public_kv_prefix.prepare_public_request(
            request,
            prefix_hint,
            self.kv_tainted_by_confined,
        )?;
        let effective_req = prepared.request;
        let force_no_cache = prepared.force_no_cache;
        let permit_slot = LoopbackAttemptPermit::Public(permit);
        let outcome = if self.auth_token.is_some() {
            let wire_body = match effective_req.encode_confined_wire_body(force_no_cache) {
                Ok(b) => b,
                Err(err) => {
                    self.public_kv_prefix.invalidate();
                    return Err(LlamaClientError::from(err));
                }
            };
            let res = self.execute_with_bounded_retry_public(
                endpoint,
                OutboundPayload::Confined(&wire_body),
                permit_slot,
                effective_req.dialect,
                sink,
            );
            drop(wire_body);
            res
        } else {
            let body = match effective_req.encode_json_body(force_no_cache) {
                Ok(b) => b,
                Err(err) => {
                    self.public_kv_prefix.invalidate();
                    return Err(LlamaClientError::from(err));
                }
            };
            self.execute_with_bounded_retry_public(
                endpoint,
                OutboundPayload::Plain(&body),
                permit_slot,
                effective_req.dialect,
                sink,
            )
        };
        let (
            text,
            attempts,
            timing,
            top_candidates_observed,
            server_timings,
            last_token_logprob_milli,
        ) = match outcome {
            Ok(v) => v,
            Err(err) => {
                self.public_kv_prefix.invalidate();
                return Err(err);
            }
        };
        self.public_kv_prefix.commit_public_turn(
            prepared.commit_on_success,
            timing.stream.observed_id_slot,
            timing.stream.id_slot_consistent,
            self.kv_tainted_by_confined,
        );
        let sample = self.record_latency(
            timing.ttft_ms,
            timing.mean_itl_ms,
            false,
            PackScope::PublicOnly,
            sink,
        );
        Ok(PublicTurnResult {
            text,
            attempts,
            rewinds_performed: 0,
            latency_sample: sample,
            kv_tainted_by_confined: self.kv_tainted_by_confined,
            cache_prompt_forced_off: force_no_cache || !effective_req.cache_prompt,
            kv_prefix_reused: prepared.kv_prefix_reused,
            top_candidates_observed,
            server_timings,
            last_token_logprob_milli,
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
        if request.dialect == WireDialect::OpenAiChatCompletions
            && !request.allow_unverified_openai_dialect
        {
            return Err(LlamaClientError::ConfinedDialectUnsupported);
        }
        let endpoint = loopback_target_to_endpoint(request.target)?;
        let body = request.encode_confined_body()?;

        // Invalidate any tracked Public `StablePrefix` KV reuse state immediately before I/O so
        // `Confined -> Public` prefix reuse is structurally impossible even after slot erasure.
        self.public_kv_prefix.invalidate();
        self.kv_tainted_by_confined = true;
        if request.dialect == WireDialect::OpenAiChatCompletions {
            self.kv_taint_permanent = true;
        }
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
        let mut last_observed_slot: Option<u32> = None;
        let outcome = self.execute_with_bounded_retry_confined(
            endpoint,
            OutboundPayload::Confined(&body),
            LoopbackAttemptPermit::ConfinedInference(inference_permit),
            request.dialect,
            &mut last_observed_slot,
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
            && matches!(
                &outcome,
                Ok((_, _, timing)) if timing.stream.id_slot_consistent
            );
        let allow_clear = !self.kv_taint_permanent
            && request.dialect == WireDialect::NativeCompletion
            && slot_verified;

        // Best-effort cleanup slot includes any server-reported non-negative slot observed prior
        // to a mid-stream failure (`AUD-15`), while `allow_clear` stays strictly `false`.
        let cleanup_slot = observed_slot.or(last_observed_slot);
        if let Some(slot_id) = request.dedicated_slot_id {
            if let Some(actual_slot) = cleanup_slot
                && actual_slot != slot_id
            {
                let secondary = erase_permit.take_secondary_erase_permit();
                self.try_erase_kv_slot(endpoint, slot_id, allow_clear, erase_permit, sink);
                if let Some(secondary_permit) = secondary {
                    // Best-effort cleanup of the unexpected slot the server actually used, while
                    // preserving the fail-closed KV taint latch (`allow_clear = false`).
                    self.try_erase_kv_slot(endpoint, actual_slot, false, secondary_permit, sink);
                }
            } else {
                self.try_erase_kv_slot(endpoint, slot_id, allow_clear, erase_permit, sink);
            }
        } else if let Some(actual_slot) = cleanup_slot {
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
            latency_sample: sample,
            kv_tainted_by_confined: self.kv_tainted_by_confined,
            cache_prompt_forced_off: true,
        })
    }

    /// Executes a public turn under the full 3-stage [`StreamArbiter`]:
    /// if the downward interpreter emits [`ArbiterAction::EarlyAbortAndRepack`], the active socket
    /// is cut immediately (`StreamControl::AbortEarly`), candidates are repacked with
    /// `PackPriority::GuardRequired` strictly under `PackScope::PublicOnly`, and generation retries
    /// within the bounded rewind budget (`<= 2`).
    pub fn run_public_arbitrated_turn<F, S>(
        &mut self,
        base_request: &PublicCompletionRequest,
        candidates: &[PackCandidate],
        arbiter: &mut StreamArbiter,
        permit: EgressPermit,
        token_counter: F,
        sink: &mut S,
    ) -> Result<PublicTurnResult, LlamaClientError>
    where
        F: Fn(&str) -> usize,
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
    /// sharing ([`PublicStablePrefixHint`]) and safe rewind (offending abort tokens are never
    /// re-injected and approved partial prefixes are preserved across bounded rewinds).
    pub fn run_public_arbitrated_turn_with_prefix<F, S>(
        &mut self,
        input: PublicArbitratedTurnInput<'_>,
        arbiter: &mut StreamArbiter,
        permit: EgressPermit,
        token_counter: F,
        sink: &mut S,
    ) -> Result<PublicTurnResult, LlamaClientError>
    where
        F: Fn(&str) -> usize,
        S: EventSink,
    {
        let base_request = input.request;
        let prefix_hint = input.prefix_hint;
        let candidates = input.candidates;
        if !permit.is_public_only() {
            return Err(LlamaClientError::FailClosedAborted);
        }
        if !arbiter.downward().scope().is_public_only()
            || arbiter.upward().is_confined_source_active()
        {
            return Err(LlamaClientError::InvalidRequest);
        }
        arbiter.reset_for_new_turn();
        let endpoint = loopback_target_to_endpoint(base_request.target)?;
        let prepared = self.public_kv_prefix.prepare_public_request(
            base_request,
            prefix_hint,
            self.kv_tainted_by_confined,
        )?;
        let mut active_req = prepared.request;
        let force_no_cache = prepared.force_no_cache;
        let mut accepted_prefix = String::new();
        let mut permit_slot = Some(LoopbackAttemptPermit::Public(permit));
        let mut total_attempts = 0u8;
        let mut rewinds_performed = 0u8;

        loop {
            let plain_body = if self.auth_token.is_some() {
                None
            } else {
                match active_req.encode_json_body(force_no_cache) {
                    Ok(b) => Some(b),
                    Err(err) => {
                        self.public_kv_prefix.invalidate();
                        let _ = self.record_latency(None, None, true, PackScope::PublicOnly, sink);
                        return Err(LlamaClientError::from(err));
                    }
                }
            };
            let confined_body = if self.auth_token.is_some() {
                match active_req.encode_confined_wire_body(force_no_cache) {
                    Ok(b) => Some(b),
                    Err(err) => {
                        self.public_kv_prefix.invalidate();
                        let _ = self.record_latency(None, None, true, PackScope::PublicOnly, sink);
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
                    self.public_kv_prefix.invalidate();
                    return Err(LlamaClientError::InvalidRequest);
                }
            };
            let mut retry_idx = 0u8;
            let max_retries = self.config.max_transient_retries.min(MAX_TRANSIENT_RETRIES);
            let (
                accumulated,
                pending_repack,
                fail_closed,
                timing,
                top_candidates_observed,
                server_timings,
                last_token_logprob_milli,
            ) = loop {
                total_attempts = total_attempts.saturating_add(1);
                let mut accumulated = String::new();
                let mut pending_repack = None;
                let mut fail_closed = false;
                let mut cand_count = 0u32;
                let mut latest_timings: Option<ServerTimings> = None;
                let mut last_logprob_milli: Option<i32> = None;
                let attempt_permit = match take_next_attempt_permit(&mut permit_slot) {
                    Ok(p) => p,
                    Err(err) => {
                        self.public_kv_prefix.invalidate();
                        let _ = self.record_latency(None, None, true, PackScope::PublicOnly, sink);
                        return Err(err);
                    }
                };

                let res = self.send_sse_attempt(
                    endpoint,
                    payload,
                    attempt_permit,
                    active_req.dialect,
                    &mut |ev| {
                        let ev_guard = ScrubTokenEventGuard(ev);
                        let ev_ref = &ev_guard.0;
                        if let Some(t) = ev_ref.timings {
                            latest_timings = Some(t);
                        }
                        if let Some(lp) = ev_ref.logprob_milli_nats() {
                            last_logprob_milli = Some(lp);
                        }
                        if ev_ref.is_done_marker {
                            return Ok(StreamControl::Continue);
                        }
                        cand_count = cand_count.saturating_add(
                            ev_ref.top_candidates.len().min(u32::MAX as usize) as u32,
                        );
                        let step = arbiter.step_token(ev_ref, false, sink);
                        match step.action {
                            ArbiterAction::Continue => {
                                accumulated.push_str(&ev_ref.text);
                                Ok(StreamControl::Continue)
                            }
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
                    Ok(t) => {
                        break (
                            accumulated,
                            pending_repack,
                            fail_closed,
                            t,
                            cand_count,
                            latest_timings,
                            last_logprob_milli,
                        );
                    }
                    Err(LlamaClientError::Http(HttpError::HttpStatus { status }))
                        if matches!(status, 429 | 503) =>
                    {
                        if retry_idx >= max_retries {
                            self.public_kv_prefix.invalidate();
                            let _ =
                                self.record_latency(None, None, true, PackScope::PublicOnly, sink);
                            return Err(LlamaClientError::RetryBudgetExhausted {
                                last_status: status,
                            });
                        }
                        retry_idx = retry_idx.saturating_add(1);
                    }
                    Err(err) => {
                        self.public_kv_prefix.invalidate();
                        let _ = self.record_latency(None, None, true, PackScope::PublicOnly, sink);
                        return Err(err);
                    }
                }
            };
            drop(confined_body);

            let sample = self.record_latency(
                timing.ttft_ms,
                timing.mean_itl_ms,
                fail_closed,
                PackScope::PublicOnly,
                sink,
            );

            if fail_closed {
                self.public_kv_prefix.invalidate();
                return Err(LlamaClientError::FailClosedAborted);
            }
            if let Some(repack_hint) = pending_repack {
                rewinds_performed = rewinds_performed.saturating_add(1);
                // Strictly use `accepted_text()` (tokens cleared by `ArbiterAction::Continue`
                // outside distress hold windows) so neither unstable hold tokens nor offending
                // abort tokens are re-injected (`AUD-14`).
                let clean_partial = arbiter.upward().accepted_text();
                if !clean_partial.is_empty() {
                    accepted_prefix.push_str(clean_partial);
                }
                let repacked = arbiter.repack_for_guard_recovery(
                    repack_hint,
                    candidates,
                    &token_counter,
                    sink,
                );
                let ScopedPackOutcome::Public { context, .. } = repacked else {
                    self.public_kv_prefix.invalidate();
                    return Err(LlamaClientError::InvalidRequest);
                };
                active_req.packed_context = Some(context);
                if self.config.resume_mode == CompletionResumeMode::AppendPartialPrefix
                    && active_req.dialect == WireDialect::NativeCompletion
                    && !accepted_prefix.is_empty()
                {
                    let combined = match base_request.guided_prefill.as_ref() {
                        Some(gp) => {
                            active_req.guided_prefill = None;
                            format!(
                                "{}{}{}",
                                base_request.user_prompt.as_str(),
                                gp.as_str(),
                                accepted_prefix
                            )
                        }
                        None => {
                            format!("{}{}", base_request.user_prompt.as_str(), accepted_prefix)
                        }
                    };
                    active_req.user_prompt = PublicText::new(combined);
                }
                continue;
            }

            self.public_kv_prefix.commit_public_turn(
                prepared.commit_on_success,
                timing.stream.observed_id_slot,
                timing.stream.id_slot_consistent,
                self.kv_tainted_by_confined,
            );
            let final_text = if self.config.resume_mode == CompletionResumeMode::AppendPartialPrefix
                && active_req.dialect == WireDialect::NativeCompletion
                && !accepted_prefix.is_empty()
            {
                format!("{accepted_prefix}{accumulated}")
            } else {
                accumulated
            };
            return Ok(PublicTurnResult {
                text: final_text,
                attempts: total_attempts,
                rewinds_performed,
                latency_sample: sample,
                kv_tainted_by_confined: self.kv_tainted_by_confined,
                cache_prompt_forced_off: force_no_cache || !active_req.cache_prompt,
                kv_prefix_reused: prepared.kv_prefix_reused,
                top_candidates_observed,
                server_timings,
                last_token_logprob_milli,
            });
        }
    }

    fn send_sse_attempt(
        &mut self,
        endpoint: LoopbackEndpoint,
        payload: OutboundPayload<'_>,
        permit: LoopbackAttemptPermit,
        dialect: WireDialect,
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
        sink: &mut S,
    ) -> Result<PublicRetryCapture, LlamaClientError> {
        let max_retries = self.config.max_transient_retries.min(MAX_TRANSIENT_RETRIES);
        let mut permit_slot = Some(permit);
        let mut attempt = 0u8;
        loop {
            attempt = attempt.saturating_add(1);
            let mut text = String::new();
            let mut cand_count = 0u32;
            let mut latest_timings: Option<ServerTimings> = None;
            let mut last_logprob_milli: Option<i32> = None;
            let attempt_permit = match take_next_attempt_permit(&mut permit_slot) {
                Ok(p) => p,
                Err(err) => {
                    let _ = self.record_latency(None, None, true, PackScope::PublicOnly, sink);
                    return Err(err);
                }
            };
            let res =
                self.send_sse_attempt(endpoint, payload, attempt_permit, dialect, &mut |ev| {
                    let ev_guard = ScrubTokenEventGuard(ev);
                    let ev_ref = &ev_guard.0;
                    if let Some(t) = ev_ref.timings {
                        latest_timings = Some(t);
                    }
                    if let Some(lp) = ev_ref.logprob_milli_nats() {
                        last_logprob_milli = Some(lp);
                    }
                    if !ev_ref.is_done_marker {
                        text.push_str(&ev_ref.text);
                        cand_count = cand_count.saturating_add(
                            ev_ref.top_candidates.len().min(u32::MAX as usize) as u32,
                        );
                    }
                    Ok(StreamControl::Continue)
                });
            match res {
                Ok(timing) => {
                    return Ok((
                        text,
                        attempt,
                        timing,
                        cand_count,
                        latest_timings,
                        last_logprob_milli,
                    ));
                }
                Err(LlamaClientError::Http(HttpError::HttpStatus { status }))
                    if matches!(status, 429 | 503) =>
                {
                    if attempt > max_retries {
                        let _ = self.record_latency(None, None, true, PackScope::PublicOnly, sink);
                        return Err(LlamaClientError::RetryBudgetExhausted {
                            last_status: status,
                        });
                    }
                }
                Err(err) => {
                    let _ = self.record_latency(None, None, true, PackScope::PublicOnly, sink);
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
        last_observed_slot: &mut Option<u32>,
        sink: &mut S,
    ) -> Result<(ConfinedText, u8, TransportTurnTiming), LlamaClientError> {
        let max_retries = self.config.max_transient_retries.min(MAX_TRANSIENT_RETRIES);
        let mut permit_slot = Some(permit);
        let mut attempt = 0u8;
        loop {
            attempt = attempt.saturating_add(1);
            let mut text = ConfinedText::empty();
            let attempt_permit = match take_next_attempt_permit(&mut permit_slot) {
                Ok(p) => p,
                Err(err) => {
                    let _ = self.record_latency(None, None, true, PackScope::LocalInclusive, sink);
                    return Err(err);
                }
            };
            let res =
                self.send_sse_attempt(endpoint, payload, attempt_permit, dialect, &mut |ev| {
                    let ev_guard = ScrubTokenEventGuard(ev);
                    let ev_ref = &ev_guard.0;
                    if let Some(raw_slot) = ev_ref.id_slot
                        && let Ok(slot_u32) = u32::try_from(raw_slot)
                    {
                        *last_observed_slot = Some(slot_u32);
                    }
                    if !ev_ref.is_done_marker {
                        text.push_str_scrubbing(&ev_ref.text);
                    }
                    Ok(StreamControl::Continue)
                });
            match res {
                Ok(timing) => return Ok((text, attempt, timing)),
                Err(LlamaClientError::Http(HttpError::HttpStatus { status }))
                    if matches!(status, 429 | 503) =>
                {
                    if attempt > max_retries {
                        let _ =
                            self.record_latency(None, None, true, PackScope::LocalInclusive, sink);
                        return Err(LlamaClientError::RetryBudgetExhausted {
                            last_status: status,
                        });
                    }
                }
                Err(err) => {
                    let _ = self.record_latency(None, None, true, PackScope::LocalInclusive, sink);
                    return Err(err);
                }
            }
        }
    }

    #[inline]
    fn next_epoch_for_scope(&mut self, scope: PackScope) -> LogicalEpoch {
        let counter = match scope {
            PackScope::PublicOnly => &mut self.public_turn_epoch,
            PackScope::LocalInclusive => &mut self.confined_turn_epoch,
        };
        *counter = counter.saturating_add(1);
        LogicalEpoch::new(*counter)
    }

    fn try_erase_kv_slot<S: EventSink>(
        &mut self,
        endpoint: LoopbackEndpoint,
        slot_id: u32,
        allow_clear: bool,
        permit: LoopbackErasePermit,
        sink: &mut S,
    ) {
        let epoch = self.next_epoch_for_scope(PackScope::LocalInclusive);
        let erase_res =
            self.transport
                .post_slot_erase(endpoint, slot_id, self.auth_token.as_ref(), permit);
        match erase_res {
            Ok(status) if (200..=299).contains(&status) => {
                if allow_clear {
                    self.kv_tainted_by_confined = false;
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
                self.kv_tainted_by_confined = true;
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
                self.kv_tainted_by_confined = true;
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

    fn record_latency<S: EventSink>(
        &mut self,
        ttft_ms: Option<u32>,
        itl_ms: Option<u32>,
        faulted: bool,
        scope: PackScope,
        sink: &mut S,
    ) -> LatencyPressureSample {
        let filter = match scope {
            PackScope::PublicOnly => &mut self.public_latency_filter,
            PackScope::LocalInclusive => &mut self.confined_latency_filter,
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

type PublicRetryCapture = (
    String,
    u8,
    TransportTurnTiming,
    u32,
    Option<ServerTimings>,
    Option<i32>,
);

#[derive(Clone, Copy)]
enum OutboundPayload<'a> {
    Plain(&'a [u8]),
    Confined(&'a ConfinedWireBody),
}

struct ScrubTokenEventGuard(TokenEvent);

impl Drop for ScrubTokenEventGuard {
    fn drop(&mut self) {
        self.0.scrub();
    }
}
