// name: apps/liminika/llama/src/error.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sanitized, zero-secret error types for `liminika-llama` (`0 std::net`, `0 unsafe`).
//!
//! Every variant stores strictly structured codes, status numbers, or byte offsets — never raw
//! prompt strings, response excerpts, or payload fragments — so `Debug` and `Display` output can
//! never leak confined material.

use core::fmt;

/// Sanitized RFC 8259 streaming JSON parser and encoder errors (zero payload fragments).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonError {
    /// Unexpected end of JSON input at the given byte offset.
    UnexpectedEof {
        /// Byte offset inside the JSON payload.
        offset: usize,
    },
    /// Unexpected byte token encountered during lexing or structural parsing.
    UnexpectedByte {
        /// Byte offset inside the JSON payload.
        offset: usize,
    },
    /// Nesting depth exceeded the hard safety ceiling (`MAX_JSON_DEPTH = 32`).
    DepthExceeded {
        /// Byte offset where nesting crossed the ceiling.
        offset: usize,
    },
    /// Malformed string escape or lone/invalid UTF-16 surrogate pair.
    InvalidEscape {
        /// Byte offset of the invalid escape sequence.
        offset: usize,
    },
    /// Invalid or non-finite JSON number literal (including `NaN` / `Infinity`).
    InvalidNumber {
        /// Byte offset of the invalid number token.
        offset: usize,
    },
    /// Non-UTF-8 byte sequence encountered while decoding JSON text.
    InvalidUtf8 {
        /// Byte offset of the invalid UTF-8 sequence.
        offset: usize,
    },
    /// Non-finite floating-point value supplied to the JSON encoder.
    NonFiniteFloat,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnexpectedEof { offset } => write!(f, "json unexpected eof at byte {offset}"),
            Self::UnexpectedByte { offset } => write!(f, "json unexpected byte at byte {offset}"),
            Self::DepthExceeded { offset } => {
                write!(f, "json nesting depth exceeded at byte {offset}")
            }
            Self::InvalidEscape { offset } => {
                write!(f, "json invalid escape or surrogate at byte {offset}")
            }
            Self::InvalidNumber { offset } => {
                write!(f, "json invalid or non-finite number at byte {offset}")
            }
            Self::InvalidUtf8 { offset } => write!(f, "json invalid utf-8 at byte {offset}"),
            Self::NonFiniteFloat => f.write_str("json encoder rejected non-finite float"),
        }
    }
}

impl std::error::Error for JsonError {}

/// Sanitized HTTP/1.1 + chunked transfer + SSE wire errors (zero payload fragments).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpError {
    /// Malformed HTTP status line or invalid header syntax.
    MalformedHeader {
        /// Byte offset within the header section.
        offset: usize,
    },
    /// Header injection character (`\r`, `\n`, or `\0`) detected in an outgoing or incoming header.
    HeaderInjection,
    /// Conflicting `Content-Length` + `Transfer-Encoding` or duplicate `Content-Length` smuggling.
    SmugglingRejected,
    /// `3xx` redirect response rejected fail-closed (automatic redirects are forbidden).
    RedirectRejected {
        /// HTTP `3xx` status code returned by the server.
        status: u16,
    },
    /// HTTP header block exceeded the hard size ceiling (`16 KiB`).
    HeaderTooLarge {
        /// Observed header byte count when rejected.
        bytes: usize,
    },
    /// Single SSE line exceeded the hard size ceiling (`64 KiB`).
    SseLineTooLarge {
        /// Observed SSE line byte count when rejected.
        bytes: usize,
    },
    /// Total response body exceeded the configured hard byte ceiling.
    ResponseTooLarge {
        /// Observed cumulative body byte count when rejected.
        bytes: usize,
    },
    /// Invalid `Transfer-Encoding: chunked` framing or chunk-size line.
    InvalidChunkedEncoding {
        /// Byte offset where chunk framing failed.
        offset: usize,
    },
    /// Stream terminated (EOF / reset) before a valid completion `finish_reason` or `[DONE]`.
    IncompleteStream,
    /// Invalid UTF-8 encountered across chunk or SSE boundaries.
    InvalidUtf8,
    /// Non-2xx HTTP status returned by the inference server (`4xx` / `5xx`).
    HttpStatus {
        /// HTTP status code (e.g., `404`, `429`, `503`).
        status: u16,
    },
}

impl fmt::Display for HttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::MalformedHeader { offset } => {
                write!(f, "http malformed header at byte {offset}")
            }
            Self::HeaderInjection => f.write_str("http header injection rejected"),
            Self::SmugglingRejected => f.write_str("http framing smuggling rejected"),
            Self::RedirectRejected { status } => {
                write!(f, "http redirect {status} rejected fail-closed")
            }
            Self::HeaderTooLarge { bytes } => {
                write!(f, "http header size limit exceeded ({bytes} bytes)")
            }
            Self::SseLineTooLarge { bytes } => {
                write!(f, "sse line size limit exceeded ({bytes} bytes)")
            }
            Self::ResponseTooLarge { bytes } => {
                write!(f, "http response size limit exceeded ({bytes} bytes)")
            }
            Self::InvalidChunkedEncoding { offset } => {
                write!(f, "http invalid chunked framing at byte {offset}")
            }
            Self::IncompleteStream => {
                f.write_str("http stream ended without terminal finish_reason")
            }
            Self::InvalidUtf8 => f.write_str("http stream invalid utf-8"),
            Self::HttpStatus { status } => write!(f, "http error status {status}"),
        }
    }
}

impl std::error::Error for HttpError {}

/// Top-level sanitized error returned across `liminika-llama` boundaries.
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
        Self::Http(err)
    }
}

impl From<JsonError> for LlamaClientError {
    #[inline]
    fn from(err: JsonError) -> Self {
        Self::Json(err)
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
