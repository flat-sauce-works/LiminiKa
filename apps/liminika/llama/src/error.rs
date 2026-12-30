// name: apps/liminika/llama/src/error.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sanitized, zero-secret error types for `liminika-llama` (`0 std::net`, `0 unsafe`).
//!
//! Pure wire errors ([`HttpError`], [`JsonError`], [`WireProtocolError`]) live in `liminika-llm`
//! and are re-exported here alongside the transport/client boundary error [`LlamaClientError`].

use core::fmt;

pub use liminika_llm::wire_error::{HttpError, JsonError, WireProtocolError};

/// Top-level sanitized error returned across `liminika-llama` boundaries.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlamaClientError {
    /// Non-loopback host, hostname/DNS input, port `0`, or malformed numeric endpoint rejected.
    DisallowedEndpoint,
    /// Invalid request parameter (e.g., empty target path, control chars, invalid budget).
    InvalidRequest,
    /// Confined request attempted an OpenAI-compatible dialect without explicit permanent-taint
    /// opt-in (native `/completion` is required by default to enforce `cache_prompt` and `id_slot`).
    ConfinedDialectUnsupported,
    /// Underlying HTTP/1.1 or SSE framing error.
    Http(HttpError),
    /// Prompt or input exceeded the inference server's available context window (`400` / `413`).
    ContextOverflow {
        /// HTTP status code (`400` or `413`) returned by the server.
        status: u16,
    },
    /// Underlying RFC 8259 streaming JSON error.
    Json(JsonError),
    /// Socket read/write timeout exceeded on a single chunk or handshake.
    ReadTimeout,
    /// Cumulative turn wall-clock deadline exceeded (slow-drip hang protection).
    TurnDeadlineExceeded,
    /// Bounded retry budget exhausted on transient `429` / `503` responses.
    RetryBudgetExhausted {
        /// Last HTTP status observed before failing closed.
        last_status: u16,
    },
    /// Transport I/O error mapped strictly to its sanitized [`std::io::ErrorKind`].
    Io {
        /// Sanitized OS I/O error kind (zero host path or message text).
        kind: std::io::ErrorKind,
    },
    /// Kernel topology or policy validation rejected fail-closed.
    InvalidTopology,
    /// Stream arbiter controller aborted fail-closed due to policy veto or latched external fault.
    FailClosedAborted,
}

impl From<HttpError> for LlamaClientError {
    #[inline]
    fn from(err: HttpError) -> Self {
        match err {
            HttpError::ContextOverflow { status } => Self::ContextOverflow { status },
            other => Self::Http(other),
        }
    }
}

impl From<JsonError> for LlamaClientError {
    #[inline]
    fn from(err: JsonError) -> Self {
        Self::Json(err)
    }
}

impl From<WireProtocolError> for LlamaClientError {
    #[inline]
    fn from(err: WireProtocolError) -> Self {
        match err {
            WireProtocolError::InvalidTarget => Self::DisallowedEndpoint,
            WireProtocolError::InvalidRequest => Self::InvalidRequest,
            WireProtocolError::ConfinedDialectUnsupported => Self::ConfinedDialectUnsupported,
            WireProtocolError::Http(e) => Self::from(e),
            WireProtocolError::Json(e) => Self::Json(e),
            WireProtocolError::Io { kind } => match kind {
                std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => Self::ReadTimeout,
                other => Self::Io { kind: other },
            },
            WireProtocolError::InvalidTopology => Self::InvalidTopology,
            _ => Self::InvalidRequest,
        }
    }
}

impl From<std::io::Error> for LlamaClientError {
    #[inline]
    fn from(err: std::io::Error) -> Self {
        match err.kind() {
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => Self::ReadTimeout,
            kind => Self::Io { kind },
        }
    }
}

impl From<liminika_runtime::NetError> for LlamaClientError {
    #[inline]
    fn from(err: liminika_runtime::NetError) -> Self {
        match err {
            liminika_runtime::NetError::InvalidEndpoint => Self::DisallowedEndpoint,
            liminika_runtime::NetError::DeadlineExceeded => Self::TurnDeadlineExceeded,
            liminika_runtime::NetError::EgressDenied => Self::FailClosedAborted,
            liminika_runtime::NetError::ConnectFailed(kind)
            | liminika_runtime::NetError::Io(kind) => match kind {
                std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => Self::ReadTimeout,
                other => Self::Io { kind: other },
            },
            _ => Self::FailClosedAborted,
        }
    }
}

impl fmt::Display for LlamaClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::DisallowedEndpoint => {
                f.write_str("disallowed endpoint (strict numeric loopback + non-zero port only)")
            }
            Self::InvalidRequest => f.write_str("invalid llama client request parameters"),
            Self::ConfinedDialectUnsupported => f.write_str(
                "confined request requires native /completion dialect unless permanent-taint opt-in is enabled",
            ),
            Self::Http(err) => write!(f, "llama client http error: {err}"),
            Self::ContextOverflow { status } => {
                write!(f, "llama client context overflow (status {status})")
            }
            Self::Json(err) => write!(f, "llama client json error: {err}"),
            Self::ReadTimeout => f.write_str("llama client transport read timeout"),
            Self::TurnDeadlineExceeded => f.write_str("llama client turn deadline exceeded"),
            Self::RetryBudgetExhausted { last_status } => {
                write!(
                    f,
                    "llama client retry budget exhausted (last status {last_status})"
                )
            }
            Self::Io { kind } => write!(f, "llama client transport io error ({kind:?})"),
            Self::InvalidTopology => f.write_str("llama client kernel topology rejected fail-closed"),
            Self::FailClosedAborted => f.write_str("llama client aborted fail-closed"),
        }
    }
}

impl std::error::Error for LlamaClientError {}
