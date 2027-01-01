// name: adapters/llm/src/wire_error.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` zero-secret protocol errors, wire dialects, and numeric loopback target validation
//! (`0 std::net`, `0 std::fs`, `0 unsafe`, `0` external deps, WASM-compatible).
//!
//! Every error variant stores strictly structured codes, status numbers, or byte offsets — never
//! raw prompt strings, response excerpts, or host paths — so `Debug` and `Display` output can
//! never leak confined material.

use core::fmt;

use liminika_liminal::Lacuna;

/// Sanitized RFC 8259 streaming JSON parser and encoder errors (zero payload fragments).
#[non_exhaustive]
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
#[non_exhaustive]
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
    /// Prompt or input exceeded the inference server's available context window (`400` / `413`).
    ContextOverflow {
        /// HTTP status code (`400` or `413`) returned by the server.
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
            Self::ContextOverflow { status } => {
                write!(f, "http context overflow error (status {status})")
            }
        }
    }
}

impl std::error::Error for HttpError {}

/// Pure `R1` sanitized wire-protocol and stream-arbiter error (`Copy`, zero raw strings).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireProtocolError {
    /// Non-loopback host, hostname/DNS input, port `0`, or malformed numeric target rejected.
    InvalidTarget,
    /// Invalid request parameter (e.g., zero `max_tokens`, invalid target path, or scope error).
    InvalidRequest,
    /// Confined request attempted an OpenAI-compatible dialect without explicit permanent-taint
    /// opt-in (native `/completion` is required by default to enforce `cache_prompt` and `id_slot`).
    ConfinedDialectUnsupported,
    /// Underlying HTTP/1.1 or SSE framing error.
    Http(HttpError),
    /// Underlying RFC 8259 streaming JSON error.
    Json(JsonError),
    /// Generic reader/writer I/O failure mapped strictly to its sanitized [`std::io::ErrorKind`].
    Io {
        /// Sanitized I/O error kind (zero host path or message text).
        kind: std::io::ErrorKind,
    },
    /// Kernel topology or arbiter threshold validation rejected fail-closed.
    InvalidTopology,
}

impl From<HttpError> for WireProtocolError {
    #[inline]
    fn from(err: HttpError) -> Self {
        Self::Http(err)
    }
}

impl From<JsonError> for WireProtocolError {
    #[inline]
    fn from(err: JsonError) -> Self {
        Self::Json(err)
    }
}

impl From<std::io::Error> for WireProtocolError {
    #[inline]
    fn from(err: std::io::Error) -> Self {
        Self::Io { kind: err.kind() }
    }
}

impl fmt::Display for WireProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidTarget => {
                f.write_str("invalid target (strict numeric loopback + non-zero port only)")
            }
            Self::InvalidRequest => f.write_str("invalid wire request parameters"),
            Self::ConfinedDialectUnsupported => f.write_str(
                "confined request requires native /completion dialect unless permanent-taint opt-in is enabled",
            ),
            Self::Http(err) => write!(f, "wire http error: {err}"),
            Self::Json(err) => write!(f, "wire json error: {err}"),
            Self::Io { kind } => write!(f, "wire io error ({kind:?})"),
            Self::InvalidTopology => f.write_str("stream arbiter topology rejected fail-closed"),
        }
    }
}

impl std::error::Error for WireProtocolError {}

/// Observed wire-level capabilities of a [`WireDialect`] mapped onto [`Lacuna`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WireDialectCapabilities {
    /// Physical KV cache suppression capability (`cache_prompt: false` on wire):
    /// - [`Lacuna::Interior`]: native `/completion` wire control with `id_slot` binding.
    /// - [`Lacuna::Exterior`]: extended `/v1/chat/completions` wire hint (requires explicit
    ///   permanent-taint opt-in for confined turns).
    /// - [`Lacuna::Unobserved`]: standard OpenAI `/v1/chat/completions` carries zero cache-control
    ///   wire keys; confined turns fail closed before transport I/O.
    pub cache_suppression: Lacuna,
    /// Physical KV slot pinning (`id_slot`) and erasure (`/slots/{id}?action=erase`) capability.
    pub slot_control: Lacuna,
    /// Whether the dialect emits `grammar` constrained-decoding extensions on requests.
    pub grammar_extension: bool,
}

/// Target streaming HTTP inference dialect supported by the pure `R1` wire codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WireDialect {
    /// Native `/completion` streaming endpoint supporting `cache_prompt` and `id_slot`.
    NativeCompletion,
    /// Extended `/v1/chat/completions` streaming endpoint emitting `cache_prompt`, `id_slot`, and
    /// `grammar` server extensions alongside standard OpenAI Chat Completions keys.
    OpenAiChatCompletions,
    /// Strictly standard OpenAI `/v1/chat/completions` streaming endpoint emitting zero
    /// server-specific cache/slot/grammar extensions (`cache_suppression` and `slot_control` are
    /// [`Lacuna::Unobserved`]; confined turns and physical slot erasures are rejected fail-closed
    /// prior to transport I/O).
    OpenAiChatCompletionsStandard,
}

impl WireDialect {
    /// Canonical HTTP request target path for this dialect.
    #[inline]
    #[must_use]
    pub const fn endpoint_path(self) -> &'static str {
        match self {
            Self::NativeCompletion => "/completion",
            Self::OpenAiChatCompletions | Self::OpenAiChatCompletionsStandard => {
                "/v1/chat/completions"
            }
        }
    }

    /// Returns the wire-level [`WireDialectCapabilities`] mapped onto [`Lacuna`].
    #[inline]
    #[must_use]
    pub const fn capabilities(self) -> WireDialectCapabilities {
        match self {
            Self::NativeCompletion => WireDialectCapabilities {
                cache_suppression: Lacuna::Interior,
                slot_control: Lacuna::Interior,
                grammar_extension: true,
            },
            Self::OpenAiChatCompletions => WireDialectCapabilities {
                cache_suppression: Lacuna::Exterior,
                slot_control: Lacuna::Exterior,
                grammar_extension: true,
            },
            Self::OpenAiChatCompletionsStandard => WireDialectCapabilities {
                cache_suppression: Lacuna::Unobserved,
                slot_control: Lacuna::Unobserved,
                grammar_extension: false,
            },
        }
    }

    /// Single SSOT gate deciding whether a confined turn may be encoded and transmitted under this
    /// dialect (`INV-09` fail-closed):
    /// - [`Self::NativeCompletion`] (`Lacuna::Interior`): permitted.
    /// - [`Self::OpenAiChatCompletions`] (`Lacuna::Exterior`): permitted only with explicit
    ///   `allow_unverified_openai_dialect == true` (latching permanent KV taint).
    /// - [`Self::OpenAiChatCompletionsStandard`] (`Lacuna::Unobserved`): unconditionally rejected
    ///   even when `allow_unverified_openai_dialect == true`.
    #[inline]
    #[must_use]
    pub const fn allows_confined_turn(self, allow_unverified_openai_dialect: bool) -> bool {
        match self.capabilities().cache_suppression {
            Lacuna::Interior => true,
            Lacuna::Exterior => allow_unverified_openai_dialect,
            Lacuna::Unobserved | Lacuna::Undefined => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum LoopbackHostAddrInner {
    V4([u8; 4]),
    V6,
}

/// Sealed, validated numeric loopback IP address (`0 std::net` value representation).
///
/// External callers cannot construct non-loopback IPv4 or IPv6 addresses:
///
/// ```compile_fail,E0599
/// use liminika_llm::wire_error::LoopbackHostAddr;
///
/// let _bad = LoopbackHostAddr::V4([8, 8, 8, 8]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoopbackHostAddr {
    inner: LoopbackHostAddrInner,
}

impl LoopbackHostAddr {
    /// Constructs a validated `127.x.y.z` loopback host address (`octets[0] == 127`).
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidTarget`] when `octets[0] != 127`.
    #[inline]
    pub const fn from_ipv4_octets(octets: [u8; 4]) -> Result<Self, WireProtocolError> {
        if octets[0] != 127 {
            return Err(WireProtocolError::InvalidTarget);
        }
        Ok(Self {
            inner: LoopbackHostAddrInner::V4(octets),
        })
    }

    /// Constructs the canonical `127.0.0.1` IPv4 loopback address.
    #[inline]
    #[must_use]
    pub const fn ipv4_localhost() -> Self {
        Self {
            inner: LoopbackHostAddrInner::V4([127, 0, 0, 1]),
        }
    }

    /// Constructs the canonical `::1` IPv6 loopback address.
    #[inline]
    #[must_use]
    pub const fn ipv6_loopback() -> Self {
        Self {
            inner: LoopbackHostAddrInner::V6,
        }
    }

    /// Returns the IPv4 octets when this host is `127.x.y.z`, or `None` for `::1`.
    #[inline]
    #[must_use]
    pub const fn ipv4_octets(self) -> Option<[u8; 4]> {
        match self.inner {
            LoopbackHostAddrInner::V4(octets) => Some(octets),
            LoopbackHostAddrInner::V6 => None,
        }
    }

    /// Returns `true` when this host is IPv6 loopback (`::1`).
    #[inline]
    #[must_use]
    pub const fn is_ipv6(self) -> bool {
        matches!(self.inner, LoopbackHostAddrInner::V6)
    }
}

/// Pure `R1` verified numeric loopback target (`127.0.0.0/8` or `[::1]` with non-zero port).
///
/// Mirrors `liminika-platform-net::LoopbackEndpoint` parsing semantics byte-for-byte without
/// depending on `std::net` or `platform/*`, preventing DNS rebinding, host-header injection,
/// and differential interpretation across `R1` framing and `R2` socket realization.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoopbackTarget {
    host: LoopbackHostAddr,
    port: u16,
}

impl LoopbackTarget {
    /// Constructs a validated `127.0.0.1:<port>` target (`port != 0`).
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidTarget`] when `port == 0`.
    #[inline]
    pub const fn ipv4_loopback(port: u16) -> Result<Self, WireProtocolError> {
        Self::from_ipv4_octets([127, 0, 0, 1], port)
    }

    /// Constructs a validated `127.x.y.z:<port>` target (`octets[0] == 127 && port != 0`).
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidTarget`] when `octets[0] != 127` or `port == 0`.
    #[inline]
    pub const fn from_ipv4_octets(octets: [u8; 4], port: u16) -> Result<Self, WireProtocolError> {
        if port == 0 {
            return Err(WireProtocolError::InvalidTarget);
        }
        let Ok(host) = LoopbackHostAddr::from_ipv4_octets(octets) else {
            return Err(WireProtocolError::InvalidTarget);
        };
        Ok(Self { host, port })
    }

    /// Constructs a validated `[::1]:<port>` target (`port != 0`).
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidTarget`] when `port == 0`.
    #[inline]
    pub const fn ipv6_loopback(port: u16) -> Result<Self, WireProtocolError> {
        if port == 0 {
            return Err(WireProtocolError::InvalidTarget);
        }
        Ok(Self {
            host: LoopbackHostAddr::ipv6_loopback(),
            port,
        })
    }

    /// Parses a literal numeric loopback target (`127.x.y.z:<port>` or `[::1]:<port>`).
    ///
    /// # Errors
    /// Returns [`WireProtocolError::InvalidTarget`] on hostnames (including `localhost`), schemes,
    /// paths, `@`, port `0`, leading-zero octets/ports, LAN/public IPs, whitespace, or control
    /// bytes.
    pub fn parse_numeric_loopback(raw: &str) -> Result<Self, WireProtocolError> {
        if raw.is_empty()
            || raw
                .bytes()
                .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
            || raw.contains('/')
            || raw.contains('@')
        {
            return Err(WireProtocolError::InvalidTarget);
        }

        if let Some(rest) = raw.strip_prefix('[') {
            let Some((ip_part, port_part)) = rest.split_once("]:") else {
                return Err(WireProtocolError::InvalidTarget);
            };
            let port = parse_nonzero_port(port_part)?;
            let _ = parse_ipv6_loopback_literal(ip_part)?;
            return Ok(Self {
                host: LoopbackHostAddr::ipv6_loopback(),
                port,
            });
        }

        let Some((ip_part, port_part)) = raw.rsplit_once(':') else {
            return Err(WireProtocolError::InvalidTarget);
        };
        if ip_part.contains(':') {
            return Err(WireProtocolError::InvalidTarget);
        }
        let port = parse_nonzero_port(port_part)?;
        let v4 = parse_ipv4_loopback_literal(ip_part)?;
        let host = LoopbackHostAddr::from_ipv4_octets(v4)?;
        Ok(Self { host, port })
    }

    /// Returns the validated numeric loopback host address.
    #[inline]
    #[must_use]
    pub const fn host(self) -> LoopbackHostAddr {
        self.host
    }

    /// Returns the non-zero TCP port number.
    #[inline]
    #[must_use]
    pub const fn port(self) -> u16 {
        self.port
    }

    /// Formats the canonical HTTP/1.1 `Host` header value (`127.0.0.1:8080` or `[::1]:8080`).
    #[must_use]
    pub fn host_header_value(self) -> String {
        match self.host.ipv4_octets() {
            Some([a, b, c, d]) => format!("{a}.{b}.{c}.{d}:{}", self.port),
            None => format!("[::1]:{}", self.port),
        }
    }
}

impl fmt::Debug for LoopbackTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LoopbackTarget({})", self.host_header_value())
    }
}

impl fmt::Display for LoopbackTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.host_header_value())
    }
}

fn parse_nonzero_port(raw: &str) -> Result<u16, WireProtocolError> {
    if raw.is_empty() || raw.len() > 5 || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(WireProtocolError::InvalidTarget);
    }
    if raw.len() > 1 && raw.starts_with('0') {
        return Err(WireProtocolError::InvalidTarget);
    }
    let port = raw
        .parse::<u16>()
        .map_err(|_| WireProtocolError::InvalidTarget)?;
    if port == 0 {
        return Err(WireProtocolError::InvalidTarget);
    }
    Ok(port)
}

fn parse_ipv4_loopback_literal(raw: &str) -> Result<[u8; 4], WireProtocolError> {
    let mut octets = [0u8; 4];
    let mut count = 0usize;
    for part in raw.split('.') {
        if count >= 4
            || part.is_empty()
            || part.len() > 3
            || !part.bytes().all(|b| b.is_ascii_digit())
            || (part.len() > 1 && part.starts_with('0'))
        {
            return Err(WireProtocolError::InvalidTarget);
        }
        octets[count] = part
            .parse::<u8>()
            .map_err(|_| WireProtocolError::InvalidTarget)?;
        count += 1;
    }
    if count != 4 || octets[0] != 127 {
        return Err(WireProtocolError::InvalidTarget);
    }
    Ok(octets)
}

fn parse_ipv6_loopback_literal(raw: &str) -> Result<[u8; 16], WireProtocolError> {
    if raw == "::1" || raw == "0:0:0:0:0:0:0:1" || raw == "0000:0000:0000:0000:0000:0000:0000:0001"
    {
        return Ok([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    }
    Err(WireProtocolError::InvalidTarget)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_target_validates_strict_numeric_loopback_and_formats_all_wire_errors() {
        let v4 = LoopbackTarget::parse_numeric_loopback("127.0.0.1:8080").expect("v4");
        assert_eq!(v4.host(), LoopbackHostAddr::ipv4_localhost());
        assert_eq!(v4.host().ipv4_octets(), Some([127, 0, 0, 1]));
        assert!(!v4.host().is_ipv6());
        assert_eq!(
            LoopbackHostAddr::from_ipv4_octets([8, 8, 8, 8]),
            Err(WireProtocolError::InvalidTarget)
        );
        assert_eq!(v4.port(), 8080);
        assert_eq!(v4.host_header_value(), "127.0.0.1:8080");
        assert_eq!(format!("{v4}"), "127.0.0.1:8080");

        let v6 = LoopbackTarget::parse_numeric_loopback("[::1]:9090").expect("v6");
        assert!(v6.host().is_ipv6());
        assert_eq!(v6.host().ipv4_octets(), None);
        assert_eq!(v6.port(), 9090);
        assert_eq!(v6.host_header_value(), "[::1]:9090");

        for bad in [
            "",
            "localhost:8080",
            "http://127.0.0.1:8080",
            "127.0.0.1:0",
            "[::1]:0",
            "0.0.0.0:8080",
            "192.168.1.10:8080",
            "127.0.0.1:8080\r\nX-Inject: 1",
            "127.0.0.1:08080",
            "127.0.0.01:8080",
            "user@127.0.0.1:8080",
        ] {
            assert_eq!(
                LoopbackTarget::parse_numeric_loopback(bad),
                Err(WireProtocolError::InvalidTarget),
                "expected rejection for `{bad}`"
            );
        }
        assert_eq!(
            LoopbackTarget::from_ipv4_octets([10, 0, 0, 1], 8080),
            Err(WireProtocolError::InvalidTarget)
        );
        assert_eq!(
            LoopbackTarget::ipv4_loopback(0),
            Err(WireProtocolError::InvalidTarget)
        );
        assert_eq!(
            LoopbackTarget::ipv6_loopback(0),
            Err(WireProtocolError::InvalidTarget)
        );

        // Real production WireProtocolError::Io path through HTTP request serialization.
        struct BrokenPipeWriter;
        impl std::io::Write for BrokenPipeWriter {
            fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "broken pipe",
                ))
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut writer = BrokenPipeWriter;
        assert_eq!(
            crate::http::write_http_post_request_with_auth(
                &mut writer,
                v4,
                "/completion",
                "application/json",
                None,
                b"{}",
            ),
            Err(WireProtocolError::Io {
                kind: std::io::ErrorKind::BrokenPipe,
            })
        );
    }
}
