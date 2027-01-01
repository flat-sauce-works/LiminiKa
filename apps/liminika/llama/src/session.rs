// name: apps/liminika/llama/src/session.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Transport contract types, sanitized public/confined turn results, and physically isolated
//! public/confined per-session state structs for [`crate::client::LlamaSidecarClient`]
//! (`0 std::net`, `0 std::time`, `0 unsafe`, `0` float, `0` external deps).

use liminika_liminal::Lacuna;
use liminika_llm::diagnostics::{
    LatencyPressureConfig, LatencyPressureFilter, LatencyPressureSample,
};
use liminika_llm::http::{DEFAULT_MAX_RESPONSE_BYTES, StreamCompletionSummary, StreamControl};
use liminika_llm::json_stream::{FinishReason, ServerTimings, TokenEvent};
use liminika_llm::packer::{BudgetHint, PackCandidate, PublicPackedContext};
use liminika_llm::stream_arbiter::ArbiterAbortReason;
use liminika_llm::wire::{ConfinedOutboundBearerToken, PublicCompletionRequest};
use liminika_llm::wire_error::{WireDialect, WireDialectCapabilities};
use liminika_runtime::{
    AxisId, EgressPermit, LoopbackCleanupPermit, LoopbackEndpoint, LoopbackPrimaryPermit,
    scrub_slot_in_place,
};

use crate::error::LlamaClientError;
use crate::kv_prefix::{PublicKvPrefixState, PublicStablePrefixHint};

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
    /// Time-to-first-token in milliseconds (`None` if zero non-empty tokens arrived before close).
    pub ttft_ms: Option<u32>,
    /// Mean inter-token latency in milliseconds (`None` if `< 2` non-empty tokens arrived).
    pub mean_itl_ms: Option<u32>,
    /// Total wall-clock elapsed milliseconds for the completing HTTP/SSE attempt.
    pub elapsed_ms: u32,
}

/// Colorless, `Copy`, PII-zero transport observation summary exposed on [`PublicTurnResult`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransportObservation {
    /// Final HTTP status code of the completing attempt.
    pub status: u16,
    /// Time-to-first-non-empty-token in milliseconds (`None` if zero non-empty tokens arrived).
    pub ttft_ms: Option<u32>,
    /// Mean inter-token latency in milliseconds across non-empty tokens (`None` if `< 2`).
    pub mean_itl_ms: Option<u32>,
    /// Total wall-clock elapsed milliseconds for the completing HTTP/SSE attempt.
    pub elapsed_ms: u32,
    /// Total SSE events decoded during the completing attempt.
    pub events_emitted: u32,
    /// Cumulative HTTP response payload bytes read during the completing attempt.
    pub body_bytes: usize,
    /// `true` iff streaming halted early via `StreamControl::AbortEarly`.
    pub aborted_early: bool,
    /// `true` iff the server emitted an explicit terminal completion marker or `[DONE]`.
    pub saw_terminal_marker: bool,
    /// Server-reported non-negative KV slot identifier observed across the stream, if any.
    pub observed_id_slot: Option<u32>,
    /// `true` iff every non-negative `id_slot` observed on the stream agreed without drift.
    pub id_slot_consistent: bool,
    /// Last decoded terminal completion reason (`Stop`, `Length`, etc.), if reported by the server.
    pub finish_reason: Option<FinishReason>,
}

impl TransportObservation {
    /// Builds a fixed-width [`TransportObservation`] from a completed [`TransportTurnTiming`] and
    /// optional terminal [`FinishReason`].
    #[inline]
    #[must_use]
    pub const fn from_timing(
        timing: TransportTurnTiming,
        finish_reason: Option<FinishReason>,
    ) -> Self {
        Self {
            status: timing.stream.status,
            ttft_ms: timing.ttft_ms,
            mean_itl_ms: timing.mean_itl_ms,
            elapsed_ms: timing.elapsed_ms,
            events_emitted: timing.stream.events_emitted,
            body_bytes: timing.stream.body_bytes,
            aborted_early: timing.stream.aborted_early,
            saw_terminal_marker: timing.stream.saw_terminal_marker,
            observed_id_slot: timing.stream.observed_id_slot,
            id_slot_consistent: timing.stream.id_slot_consistent,
            finish_reason,
        }
    }
}

/// Move-only zone-typed affine permit authorizing one physical loopback connection attempt.
#[derive(Debug)]
pub enum LoopbackAttemptPermit {
    /// Public-zone loopback egress authorization.
    Public(EgressPermit),
    /// Confined numeric-loopback inference authorization.
    ConfinedInference(LoopbackPrimaryPermit),
}

impl LoopbackAttemptPermit {
    /// Splits off one single-use leaf permit from the conserved turn retry budget.
    #[inline]
    pub(crate) fn take_retry_permit(&mut self) -> Option<Self> {
        match self {
            Self::Public(p) => p.take_retry_permit().map(Self::Public),
            Self::ConfinedInference(p) => p.take_retry_permit().map(Self::ConfinedInference),
        }
    }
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
    pub auth: Option<&'a ConfinedOutboundBearerToken>,
    /// Move-only zone-typed Clearance-minted permit authorizing this loopback socket connection.
    pub permit: LoopbackAttemptPermit,
    /// Target inference streaming dialect.
    pub dialect: WireDialect,
    /// Hard cumulative response byte ceiling.
    pub max_response_bytes: usize,
    /// Optional remaining logical-turn deadline budget (milliseconds) shared across retries and
    /// bounded rewinds so a single logical turn cannot multiply wall-clock stall budgets.
    pub remaining_deadline_ms: Option<u64>,
}

/// Abstract stream transport separating pure client logic (`0 std::net`, WASM-compatible) from
/// physical loopback TCP sockets (`TcpLoopbackTransport`, `feature = "native"`).
pub trait StreamTransport: Send {
    /// Returns the per-logical-turn wall-clock deadline in milliseconds enforced across retries
    /// and bounded rewinds (`None` for transports that do not impose a shared turn ceiling).
    #[inline]
    fn turn_deadline_ms(&self) -> Option<u64> {
        None
    }

    /// Returns elapsed milliseconds consumed by the most recent [`Self::execute_sse_post`] call
    /// (including failed transient HTTP `429`/`503` attempts) so logical-turn deadline accounting
    /// stays accurate without exposing OS clocks outside `platform/net`.
    #[inline]
    fn last_attempt_elapsed_ms(&self) -> u32 {
        0
    }

    /// Clears the transport's cached per-attempt elapsed milliseconds back to `0` (invoked on
    /// every exit of `run_confined_turn` to preserve `INV-09` 0-bit non-interference from the
    /// public side).
    #[inline]
    fn clear_last_attempt_elapsed_ms(&mut self) {}

    /// Sends a `POST` request described by `params` (consuming a Clearance-minted
    /// [`LoopbackAttemptPermit`] by value and optional [`ConfinedOutboundBearerToken`]) and streams decoded
    /// [`TokenEvent`] chunks to `on_event`.
    fn execute_sse_post(
        &mut self,
        params: SsePostParams<'_>,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
    ) -> Result<TransportTurnTiming, LlamaClientError>;

    /// Sends a `POST /slots/{slot_id}?action=erase` control call by consuming a move-only
    /// [`LoopbackCleanupPermit`] with optional [`ConfinedOutboundBearerToken`] bearer header, returning the
    /// raw HTTP status.
    fn post_slot_erase(
        &mut self,
        endpoint: LoopbackEndpoint,
        slot_id: u32,
        auth: Option<&ConfinedOutboundBearerToken>,
        permit: LoopbackCleanupPermit,
    ) -> Result<u16, LlamaClientError>;

    /// Sends a strictly public `POST /slots/{slot_id}?action=erase` control call by consuming an
    /// affine public [`EgressPermit`] with optional [`ConfinedOutboundBearerToken`] bearer header,
    /// returning the raw HTTP status (never clears confined KV taint latches).
    fn post_public_slot_erase(
        &mut self,
        endpoint: LoopbackEndpoint,
        slot_id: u32,
        auth: Option<&ConfinedOutboundBearerToken>,
        permit: EgressPermit,
    ) -> Result<u16, LlamaClientError>;
}

/// Borrowed input bundle for [`crate::client::LlamaSidecarClient::run_public_arbitrated_turn_with_prefix`].
pub struct PublicArbitratedTurnInput<'a> {
    /// Base public completion request template.
    pub request: &'a PublicCompletionRequest,
    /// Optional Public-only 1-slot `StablePrefix` KV sharing hint.
    pub prefix_hint: Option<PublicStablePrefixHint>,
    /// Public context candidates available for guard-priority repacking on rewind.
    pub candidates: &'a [PackCandidate],
}

/// Read-only context supplied to a `DynamicTail`-only rewind callback in
/// [`crate::client::LlamaSidecarClient::run_public_arbitrated_turn_with_rewind`].
#[derive(Debug)]
pub struct PublicRewindContext<'a> {
    /// 1-based rewind attempt index (`1..=MAX_ARBITER_REWINDS`).
    pub rewind_index: u8,
    /// Guard-prioritized budget hint emitted by Stage 3 downward interpretation.
    pub budget_hint: BudgetHint,
    /// `true` when the trailing exclusion window triggered this early abort (`hold = 1`).
    pub deny_guard_triggered: bool,
    /// `true` when single-token, whitespace-flood, or `2..=16`-gram repetition tripped.
    pub repetition_detected: bool,
    /// Active `DynamicTail` (`packed_context`) before this rewind, if any.
    pub previous_dynamic_tail: Option<&'a PublicPackedContext>,
    /// Verified committed prefix retained for `AppendPartialPrefix` (empty on `RestartFromScratch`).
    pub accepted_prefix: &'a str,
}

/// Outcome returned by [`crate::client::LlamaSidecarClient`] after completing a strictly public
/// turn (`run_public_turn` or `run_public_arbitrated_turn`).
#[derive(Debug, Clone, PartialEq)]
pub struct PublicTurnResult {
    /// Final accumulated public response text from the completing attempt (including preserved
    /// accepted prefixes when [`CompletionResumeMode::AppendPartialPrefix`] rewound).
    pub text: String,
    /// Number of HTTP attempts executed (including transient retries and stream-arbiter rewinds).
    pub attempts: u8,
    /// Number of stream-arbiter rewinds performed (`<= 2`).
    pub rewinds_performed: u8,
    /// Count of early-aborted streaming attempts executed prior to the completing attempt.
    pub aborted_attempts: u8,
    /// Sum of wall-clock milliseconds spent across early-aborted attempts.
    pub aborted_elapsed_ms: u32,
    /// Sum of SSE events emitted across early-aborted attempts.
    pub aborted_events_emitted: u32,
    /// Sum of HTTP response payload bytes read across early-aborted attempts.
    pub aborted_body_bytes: u64,
    /// Count of failed transient HTTP `429` / `503` retry attempts executed before completion.
    pub transient_retry_count: u8,
    /// Sum of wall-clock milliseconds spent across failed transient HTTP `429` / `503` retries.
    pub transient_retry_elapsed_ms: u32,
    /// Combined logical-turn wall-clock milliseconds
    /// (`transport.elapsed_ms + aborted_elapsed_ms + transient_retry_elapsed_ms`, saturating).
    pub total_elapsed_ms: u32,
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
    /// Measured client-side transport timing and HTTP/SSE stream completion summary (`Copy`, `0`
    /// PII, `0` new OS clock dependencies).
    pub transport: TransportObservation,
}

/// Strictly `Copy`, zero-`String`, zero-secret partial cost and cause summary recorded on
/// [`crate::client::LlamaSidecarClient`] whenever a public turn fails (`FailClosedAborted`,
/// `TurnDeadlineExceeded`, `ContextOverflow`, `RetryBudgetExhausted`, or transport/wire failure).
///
/// Enables honest latency and rewind accounting on failed turns without enlarging
/// [`LlamaClientError`] or violating `EA-04` / `INV-09`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PublicTurnFailureTelemetry {
    /// Total HTTP attempts dispatched before the turn failed.
    pub attempts: u8,
    /// Number of bounded stream-arbiter rewinds initiated before failing closed.
    pub rewinds_performed: u8,
    /// Count of early-aborted or fail-closed streaming attempts executed on this turn.
    pub aborted_attempts: u8,
    /// Cumulative wall-clock milliseconds spent across aborted streaming attempts.
    pub aborted_elapsed_ms: u32,
    /// Count of failed transient HTTP `429` / `503` retry attempts before failing.
    pub transient_retry_count: u8,
    /// Cumulative wall-clock milliseconds spent across failed transient HTTP `429` / `503` retries.
    pub transient_retry_elapsed_ms: u32,
    /// Combined wall-clock milliseconds spent across all attempts on this failed logical turn.
    pub total_elapsed_ms: u32,
    /// Static `Copy` arbiter abort cause code (`ArbiterAbortReason::None` for non-arbiter errors).
    pub abort_reason: ArbiterAbortReason,
    /// `true` when `cache_prompt: false` was enforced on the outgoing request.
    pub cache_prompt_forced_off: bool,
}

/// Configuration for [`crate::client::LlamaSidecarClient`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SidecarClientConfig {
    /// Maximum response body byte ceiling enforced per HTTP attempt.
    pub max_response_bytes: usize,
    /// Maximum retries on transient HTTP `429` / `503` (clamped `<= MAX_TRANSIENT_RETRIES`).
    pub max_transient_retries: u8,
    /// Latency-to-pressure hysteresis filter configuration.
    pub latency_config: LatencyPressureConfig,
    /// Anonymous physical axis index (`0..8`) used when exporting [`liminika_runtime::AxisReading`].
    pub latency_axis: AxisId,
    /// Resume strategy on arbiter rewind (defaults to [`CompletionResumeMode::RestartFromScratch`]).
    pub resume_mode: CompletionResumeMode,
    /// Space identifier stamped into client-level [`liminika_llm::diagnostics::SanitizedEvent`] records.
    pub space_id_raw: u32,
    /// Server wire capabilities governing pre-I/O fail-closed checks for confined turns and
    /// physical KV slot erasure (defaults to [`WireDialect::NativeCompletion`]'s capabilities).
    pub wire_capabilities: WireDialectCapabilities,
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
            wire_capabilities: WireDialect::NativeCompletion.capabilities(),
        }
    }

    /// Overrides the declared server [`WireDialectCapabilities`].
    #[inline]
    #[must_use]
    pub const fn with_wire_capabilities(
        mut self,
        wire_capabilities: WireDialectCapabilities,
    ) -> Self {
        self.wire_capabilities = wire_capabilities;
        self
    }

    /// Constructs a configuration for strictly standard OpenAI `/v1/chat/completions` endpoints
    /// where server-side physical cache suppression and KV slot erasure are [`Lacuna::Unobserved`].
    #[inline]
    #[must_use]
    pub const fn for_standard_openai(latency_axis: AxisId) -> Self {
        Self::new(latency_axis)
            .with_wire_capabilities(WireDialect::OpenAiChatCompletionsStandard.capabilities())
    }
}

/// Physically isolated public-zone per-session state inside [`crate::client::LlamaSidecarClient`].
///
/// Grouping every mutable public session member into one struct guarantees that
/// [`crate::client::LlamaSidecarClient::reset_public_session`] clears all public carryover
/// atomically without ever touching [`ConfinedSessionState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PublicSessionState {
    pub(crate) latency_filter: LatencyPressureFilter,
    pub(crate) kv_prefix: PublicKvPrefixState,
    pub(crate) turn_epoch: u32,
    pub(crate) last_public_failure: Option<PublicTurnFailureTelemetry>,
}

impl PublicSessionState {
    #[inline]
    pub(crate) const fn new(latency_config: LatencyPressureConfig) -> Self {
        Self {
            latency_filter: LatencyPressureFilter::new(latency_config),
            kv_prefix: PublicKvPrefixState::new(),
            turn_epoch: 0,
            last_public_failure: None,
        }
    }
}

/// Monotonic KV taint latch preventing cross-slot taint clearing across turns.
#[derive(Clone, Copy, Default)]
enum KvTaintLatch {
    /// No confined KV taint is active.
    #[default]
    Clean,
    /// Exactly one dedicated server slot holds unverified/unerased confined KV state; erasing a
    /// *different* slot can never clear taint on this slot.
    SingleSlot(u32),
    /// Multiple distinct slots, an unknown/unverified slot, or an extended OpenAI opt-in confined
    /// turn was tainted; single-slot erasure can no longer clear taint.
    Permanent,
}

/// Physically isolated confined-zone state inside [`crate::client::LlamaSidecarClient`] holding
/// the fail-closed KV taint latches and confined-partition latency/epoch tracking (`0` derives,
/// non-cloneable, non-comparable per `EA-04-2`).
pub(crate) struct ConfinedSessionState {
    pub(crate) latency_filter: LatencyPressureFilter,
    taint_state: KvTaintLatch,
    pub(crate) turn_epoch: u32,
}

impl ConfinedSessionState {
    #[inline]
    pub(crate) const fn new(latency_config: LatencyPressureConfig) -> Self {
        Self {
            latency_filter: LatencyPressureFilter::new(latency_config),
            taint_state: KvTaintLatch::Clean,
            turn_epoch: 0,
        }
    }

    #[inline]
    pub(crate) const fn is_tainted(&self) -> bool {
        !matches!(self.taint_state, KvTaintLatch::Clean)
    }

    #[inline]
    pub(crate) const fn is_permanent(&self) -> bool {
        matches!(self.taint_state, KvTaintLatch::Permanent)
    }

    #[inline]
    pub(crate) fn latch_for_turn(&mut self, dialect: WireDialect, dedicated_slot_id: Option<u32>) {
        if dialect.capabilities().slot_control != Lacuna::Interior {
            self.taint_state = KvTaintLatch::Permanent;
            return;
        }
        let Some(slot_id) = dedicated_slot_id else {
            self.taint_state = KvTaintLatch::Permanent;
            return;
        };
        self.taint_state = match self.taint_state {
            KvTaintLatch::Clean => KvTaintLatch::SingleSlot(slot_id),
            KvTaintLatch::SingleSlot(prev) if prev == slot_id => KvTaintLatch::SingleSlot(slot_id),
            KvTaintLatch::SingleSlot(_) | KvTaintLatch::Permanent => KvTaintLatch::Permanent,
        };
    }

    #[inline]
    pub(crate) fn escalate_permanent(&mut self) {
        self.taint_state = KvTaintLatch::Permanent;
    }

    #[inline]
    pub(crate) const fn can_clear_slot(&self, slot_id: u32) -> bool {
        matches!(self.taint_state, KvTaintLatch::SingleSlot(s) if s == slot_id)
    }

    #[inline]
    pub(crate) fn clear_if_matching_slot(&mut self, slot_id: u32) {
        if self.can_clear_slot(slot_id) {
            self.taint_state = KvTaintLatch::Clean;
        }
    }

    /// Deterministically zeroes all confined-partition taint latches, latency filter state, and
    /// turn counters in place (`EA-04`, `black_box(&mut ...)` + `SeqCst` compiler fence).
    pub(crate) fn zero_scrub(&mut self) {
        scrub_slot_in_place(
            &mut self.latency_filter,
            LatencyPressureFilter::new(LatencyPressureConfig::default()),
        );
        scrub_slot_in_place(&mut self.taint_state, KvTaintLatch::Clean);
        scrub_slot_in_place(&mut self.turn_epoch, 0);
    }
}

impl Drop for ConfinedSessionState {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}
