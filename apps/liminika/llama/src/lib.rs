// name: apps/liminika/llama/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-external-dependency loopback HTTP/1.1 + SSE + StreamArbiter sidecar application wiring
//! (`liminika-llama`, `#![forbid(unsafe_code)]`, `0` external crates.io dependencies).
//!
//! Composes `liminika-llm` + `liminika-platform-net` + `liminika-platform-process` (`0 std::net`,
//! `0 std::fs`, `0 platform/fs`, `0 platform/crypto`, `0 unsafe`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Transport-agnostic sidecar client with KV taint latching, retries, and stream arbitration.
pub mod client;
/// Sanitized zero-secret error types (`LlamaClientError`, `HttpError`, `JsonError`).
pub mod error;
/// Zero-external-dependency HTTP/1.1 (`Connection: close`) + Chunked + SSE framing engine.
pub mod http;
/// Zero-DOM RFC 8259 streaming JSON extractor for `/completion` and `/v1/chat/completions`.
pub mod json_stream;
/// Thin `liminika-runtime` <-> `liminika-llm` telemetry adapter helpers.
pub mod runtime_telemetry;
/// Model-agnostic 3-stage stream arbiter (`UpwardInterpreter -> step_kernel_validated ->
/// DownwardInterpreter`) with bounded guard-priority repacking.
pub mod stream_arbiter;
/// Loopback HTTP/SSE [`StreamTransport`] adapter wired over `liminika-platform-net`.
pub mod transport;
/// Type-safe request boundaries (`PublicCompletionRequest`, `LoopbackConfinedRequest`,
/// `ConfinedWireBody`) and RFC 8259 JSON encoder.
pub mod wire;

pub use self::client::{
    CompletionResumeMode, ConfinedTurnResult, LlamaSidecarClient, MAX_TRANSIENT_RETRIES,
    PublicTurnResult, SidecarClientConfig, SsePostParams, StreamTransport, TransportTurnTiming,
};
pub use self::error::{HttpError, JsonError, LlamaClientError};
pub use self::http::{
    DEFAULT_MAX_RESPONSE_BYTES, MAX_HTTP_HEADER_BYTES, MAX_SSE_LINE_BYTES, StreamCompletionSummary,
    StreamControl, read_http_control_status, stream_http_sse, write_http_post_empty,
    write_http_post_empty_with_auth, write_http_post_request, write_http_post_request_with_auth,
};
pub use self::json_stream::{
    FinishReason, MAX_JSON_DEPTH, MAX_TOP_LOGPROBS, ServerTimings, TokenEvent, parse_sse_json_event,
};
pub use self::runtime_telemetry::{
    latency_sample_to_axis_reading, telemetry_scope_to_pack_scope,
    tighten_budget_with_axis_telemetry,
};
pub use self::stream_arbiter::{
    ArbiterAction, ArbiterConfig, ArbiterSession, ArbiterStepOutput, DownwardInterpreter,
    MAX_ARBITER_REWINDS, PORT_GROUNDED_ANCHOR, PORT_GUARD_CONSTRAINT, PORT_RESPONSE_EGRESS,
    PORT_STREAM_SIGNAL, StreamArbiter, UpwardInterpreter, UpwardTokenMetrics,
    compute_entropy_and_margin, default_stream_arbiter_policy, default_stream_arbiter_topology,
};
pub use self::transport::TcpLoopbackTransport;
pub use self::wire::{
    ConfinedAuthToken, ConfinedWireBody, InferenceDialect, LoopbackConfinedRequest,
    PublicCompletionRequest,
};
pub use liminika_platform_net::{LoopbackEndpoint, LoopbackHost, LoopbackTransportConfig};
pub use liminika_platform_process::VerifiedProcessLauncher;
