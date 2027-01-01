// name: apps/liminika/llama/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin loopback HTTP/1.1 + SSE + stream-arbiter sidecar application shell (`liminika-llama`,
//! `#![forbid(unsafe_code)]`, `0` external crates.io dependencies).
//!
//! Pure HTTP/SSE/JSON framing, request confinement, and 3-stage `PublicStreamArbiter` /
//! `ConfinedStreamArbiter` live in
//! `adapters/llm` (`liminika-llm`, `--no-default-features`, WASM-compatible) and are re-exported
//! here alongside thin `R2` loopback TCP transport (`platform/net`) and KV taint-latched sidecar
//! orchestration (`0 std::net`, `0 std::fs`, `0 platform/fs`, `0 platform/crypto`,
//! `0 platform/process`, `0 unsafe`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Public stream-arbitrated turn orchestration with `DynamicTail`-only rewind hooks.
mod arbitration;
/// Transport-agnostic sidecar client with KV taint latching, retries, and stream arbitration.
pub mod client;
/// Sanitized zero-secret error types (`LlamaClientError`, `WireProtocolError`, `HttpError`, `JsonError`).
pub mod error;
/// Public-only 1-slot `StablePrefix` KV-cache sharing state machine.
pub mod kv_prefix;
/// Thin `liminika-runtime` <-> `liminika-llm` telemetry adapter helpers.
pub mod runtime_telemetry;
/// Transport contract types and physically separated public/confined session state.
pub(crate) mod session;
/// Loopback HTTP/SSE [`StreamTransport`] adapter wired over `liminika-platform-net`
/// (`feature = "native"`).
#[cfg(feature = "native")]
pub mod transport;

pub use liminika_llm::{http, json_stream, stream_arbiter, wire, wire_error};

pub use self::client::{
    CompletionResumeMode, ConfinedTurnResult, LlamaSidecarClient, LoopbackAttemptPermit,
    MAX_TRANSIENT_RETRIES, PublicArbitratedTurnInput, PublicRewindContext,
    PublicTurnFailureTelemetry, PublicTurnResult, SidecarClientConfig, SsePostParams,
    StreamTransport, TransportObservation, TransportTurnTiming,
};
pub use self::error::{HttpError, JsonError, LlamaClientError, WireProtocolError};
pub use self::kv_prefix::PublicStablePrefixHint;
pub use self::runtime_telemetry::{
    latency_sample_to_axis_reading, telemetry_scope_to_pack_scope,
    tighten_budget_with_axis_telemetry,
};
#[cfg(feature = "native")]
pub use self::transport::TcpLoopbackTransport;
pub use liminika_llm::http::{
    DEFAULT_MAX_RESPONSE_BYTES, MAX_HTTP_HEADER_BYTES, MAX_SSE_LINE_BYTES, StreamCompletionSummary,
    StreamControl, read_http_control_status, stream_http_sse, write_http_post_empty_with_auth,
    write_http_post_request_with_auth,
};
pub use liminika_llm::json_stream::{
    CandidateToken, FinishReason, MAX_CANDIDATE_TOKEN_BYTES, MAX_JSON_DEPTH, MAX_TOP_LOGPROBS,
    ServerTimings, TokenEvent, parse_sse_json_event,
};
pub use liminika_llm::stream_arbiter::{
    ArbiterAbortReason, ArbiterAction, ArbiterConfig, ArbiterStepOutput, ConfinedStreamArbiter,
    ConfinedUpwardInterpreter, DownwardInterpreter, LocalArbiterSession, MAX_ARBITER_REWINDS,
    MAX_DENY_GUARD_TERMS, MAX_DENY_TERM_BYTES, PORT_GROUNDED_ANCHOR, PORT_GUARD_CONSTRAINT,
    PORT_RESPONSE_EGRESS, PORT_STREAM_SIGNAL, PublicArbiterSession, PublicStreamArbiter,
    PublicUpwardInterpreter, TokenCountMode, UpwardTokenMetrics, compute_entropy_and_margin_milli,
    default_stream_arbiter_policy, default_stream_arbiter_topology,
};
pub use liminika_llm::wire::{
    ConfinedOutboundBearerToken, ConfinedWireBody, GbnfGrammar, GuidedPrefill,
    LoopbackConfinedRequest, MAX_GRAMMAR_BYTES, MAX_GUIDED_PREFILL_BYTES, MAX_STOP_SEQUENCE_BYTES,
    MAX_STOP_SEQUENCES, MAX_TEMPERATURE_MILLI, PublicCompletionRequest, StopSequences,
    validate_appended_partial_prefix,
};
pub use liminika_llm::wire_error::{
    LoopbackHostAddr, LoopbackTarget, WireDialect, WireDialectCapabilities,
};
#[cfg(feature = "native")]
pub use liminika_platform_net::LoopbackTransportConfig;
pub use liminika_runtime::{
    EgressPermit, LoopbackCleanupPermit, LoopbackConfinedPermit, LoopbackEndpoint, LoopbackHost,
    LoopbackPrimaryPermit,
};

/// Safe one-way projection from a validated physical [`LoopbackEndpoint`] to a pure `R1`
/// [`LoopbackTarget`] with zero re-parsing and zero differential interpretation.
///
/// # Errors
/// Returns [`LlamaClientError::DisallowedEndpoint`] if the endpoint invariants fail closed.
#[inline]
pub const fn loopback_endpoint_to_target(
    endpoint: LoopbackEndpoint,
) -> Result<LoopbackTarget, LlamaClientError> {
    let res = match endpoint.host().ipv4_octets() {
        Some(octets) => LoopbackTarget::from_ipv4_octets(octets, endpoint.port()),
        None => LoopbackTarget::ipv6_loopback(endpoint.port()),
    };
    match res {
        Ok(target) => Ok(target),
        Err(_) => Err(LlamaClientError::DisallowedEndpoint),
    }
}

/// Zero-allocation `const fn` projection from a pure `R1` [`LoopbackTarget`] to a physical
/// [`LoopbackEndpoint`] without re-parsing or intermediate heap strings.
///
/// # Errors
/// Returns [`LlamaClientError::DisallowedEndpoint`] if physical endpoint validation rejects it.
#[inline]
pub const fn loopback_target_to_endpoint(
    target: LoopbackTarget,
) -> Result<LoopbackEndpoint, LlamaClientError> {
    let host = match target.host().ipv4_octets() {
        Some(octets) => match LoopbackHost::from_ipv4_octets(octets) {
            Ok(h) => h,
            Err(_) => return Err(LlamaClientError::DisallowedEndpoint),
        },
        None => LoopbackHost::ipv6_loopback(),
    };
    match LoopbackEndpoint::from_host_and_port(host, target.port()) {
        Ok(ep) => Ok(ep),
        Err(_) => Err(LlamaClientError::DisallowedEndpoint),
    }
}
