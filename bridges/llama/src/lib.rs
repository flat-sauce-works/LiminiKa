// name: bridges/llama/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-external-dependency loopback HTTP/1.1 + SSE + StreamArbiter sidecar bridge
//! (`liminika-bridge-llama`, `#![forbid(unsafe_code)]`, `0` external crates.io dependencies).
//!
//! Enforces strict three-role separation (`Abstraction` / `Interpretation` / `Realization`):
//! - Pure interpretation & contract modules (`endpoint`, `error`, `wire`, `json_stream`, `http`,
//!   `stream_arbiter`, `client`, `host_bridge`) carry strictly `0 std::net` and `0 unsafe`.
//! - All physical `std::net` loopback TCP I/O is confined exclusively to [`transport`].

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Transport-agnostic sidecar client with KV taint latching, retries, and stream arbitration.
pub mod client;
/// Strict numeric loopback-only endpoint validation (`127.x.y.z:<port>`, `[::1]:<port>`).
pub mod endpoint;
/// Sanitized zero-secret error types (`BridgeError`, `HttpError`, `JsonError`).
pub mod error;
/// Thin `liminika-host` <-> `--no-default-features` `liminika-llm` telemetry bridge helpers.
pub mod host_bridge;
/// Zero-external-dependency HTTP/1.1 (`Connection: close`) + Chunked + SSE framing engine.
pub mod http;
/// Zero-DOM RFC 8259 streaming JSON extractor for `/completion` and `/v1/chat/completions`.
pub mod json_stream;
/// Model-agnostic 3-stage stream arbiter (`UpwardInterpreter -> step_kernel_validated ->
/// DownwardInterpreter`) with bounded guard-priority repacking.
pub mod stream_arbiter;
/// Physical loopback TCP transport module (sole `std::net` locus inside `bridges/llama`).
pub mod transport;
/// Type-safe request boundaries (`PublicCompletionRequest`, `LoopbackConfinedRequest`,
/// `ConfinedWireBody`) and RFC 8259 JSON encoder.
pub mod wire;

pub use self::client::{
    CompletionResumeMode, ConfinedTurnResult, LlamaSidecarClient, MAX_TRANSIENT_RETRIES,
    PublicTurnResult, SidecarClientConfig, SsePostParams, StreamTransport, TransportTurnTiming,
};
pub use self::endpoint::{LoopbackEndpoint, LoopbackHost};
pub use self::error::{BridgeError, HttpError, JsonError};
pub use self::host_bridge::{
    latency_sample_to_axis_reading, telemetry_scope_to_pack_scope,
    tighten_budget_with_axis_telemetry,
};
pub use self::http::{
    DEFAULT_MAX_RESPONSE_BYTES, MAX_HTTP_HEADER_BYTES, MAX_SSE_LINE_BYTES, StreamCompletionSummary,
    StreamControl, read_http_control_status, stream_http_sse, write_http_post_empty,
    write_http_post_empty_with_auth, write_http_post_request, write_http_post_request_with_auth,
};
pub use self::json_stream::{
    FinishReason, MAX_JSON_DEPTH, MAX_TOP_LOGPROBS, ServerTimings, TokenEvent, parse_sse_json_event,
};
pub use self::stream_arbiter::{
    ArbiterAction, ArbiterConfig, ArbiterSession, ArbiterStepOutput, DownwardInterpreter,
    MAX_ARBITER_REWINDS, PORT_GROUNDED_ANCHOR, PORT_GUARD_CONSTRAINT, PORT_RESPONSE_EGRESS,
    PORT_STREAM_SIGNAL, StreamArbiter, UpwardInterpreter, UpwardTokenMetrics,
    compute_entropy_and_margin, default_stream_arbiter_policy, default_stream_arbiter_topology,
};
pub use self::transport::{LoopbackTransportConfig, TcpLoopbackTransport};
pub use self::wire::{
    ConfinedAuthToken, ConfinedWireBody, InferenceDialect, LoopbackConfinedRequest,
    PublicCompletionRequest,
};
