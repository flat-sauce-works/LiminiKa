// name: apps/liminika/kit/src/gateway/http1.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `Read`/`Write` HTTP/1.1 Keep-Alive and Server-Sent Events (SSE) reference engine
//! (`0 std::net`, `0 std::time::Instant`, `0` external deps, `0 unsafe`, WASM-compatible).
//!
//! Strictly delegates all pre-body security decisions (`Host`, `Origin`, `Sec-Fetch-Site`,
//! constant-time Bearer auth, and body ceiling) to [`InboundSecurityPolicy::authorize_request`]
//! before reading a single byte of request body, rejects smuggling vectors fail-closed with
//! `Connection: close`, attaches mandatory security headers on every response, and scrubs both
//! header and body [`ConfinedByteBuffer`] allocations after every turn and on drop.

use std::io::{self, Write};

use crate::gateway::GatewayError;
use crate::gateway::port::InboundStream;
use crate::gateway::security::{
    AuthorizedRequestGuard, ConfinedByteBuffer, InboundRequestMeta, InboundSecurityPolicy,
    MANDATORY_SECURITY_HEADERS, is_rfc9110_tchar, validate_inbound_target,
    validate_outbound_header, validate_outbound_header_value, validate_sse_data,
    validate_sse_label,
};

/// Default maximum request-line length in bytes (`2 KiB`).
pub const DEFAULT_MAX_REQUEST_LINE_BYTES: usize = 2_048;

/// Default maximum HTTP header lines accepted per request (`32`).
pub const DEFAULT_MAX_HEADER_COUNT: usize = 32;

/// Default maximum total header block bytes including request line and terminator (`8 KiB`).
pub const DEFAULT_MAX_HEADER_BLOCK_BYTES: usize = 8_192;

/// Default maximum sequential Keep-Alive requests on one connection (`64`).
pub const DEFAULT_MAX_KEEPALIVE_REQUESTS: usize = 64;

/// Pre-formatted non-blocking `503 Service Unavailable` response emitted when the concurrency
/// ceiling is saturated (never spawns a worker thread, includes mandatory security headers).
pub const SATURATED_503_RESPONSE: &[u8] = concat!(
    "HTTP/1.1 503 Service Unavailable\r\n",
    "X-Content-Type-Options: nosniff\r\n",
    "Cache-Control: no-store\r\n",
    "Content-Length: 0\r\n",
    "Connection: close\r\n\r\n",
)
.as_bytes();

/// HTTP/1.1 protocol limits enforced by [`serve_http1_connection`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Http1Config {
    /// Maximum byte length of the HTTP request line (excluding trailing `\r\n`).
    pub max_request_line_bytes: usize,
    /// Maximum number of header lines permitted per request.
    pub max_header_count: usize,
    /// Maximum total bytes in the raw header block (request line + headers + `\r\n\r\n`).
    pub max_header_block_bytes: usize,
    /// Maximum Keep-Alive requests served on a single connection (`1..=256`).
    pub max_keepalive_requests: usize,
}

impl Default for Http1Config {
    fn default() -> Self {
        Self::conservative()
    }
}

impl Http1Config {
    /// Conservative anti-smuggling and resource-bounded HTTP/1.1 limits.
    #[inline]
    #[must_use]
    pub const fn conservative() -> Self {
        Self {
            max_request_line_bytes: DEFAULT_MAX_REQUEST_LINE_BYTES,
            max_header_count: DEFAULT_MAX_HEADER_COUNT,
            max_header_block_bytes: DEFAULT_MAX_HEADER_BLOCK_BYTES,
            max_keepalive_requests: DEFAULT_MAX_KEEPALIVE_REQUESTS,
        }
    }

    #[inline]
    const fn clamped_keepalive_cap(self) -> usize {
        if self.max_keepalive_requests == 0 {
            1
        } else if self.max_keepalive_requests > 256 {
            256
        } else {
            self.max_keepalive_requests
        }
    }
}

/// Supported HTTP/1.1 request methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HttpMethod {
    /// `GET` (bodyless query).
    Get,
    /// `POST` (bounded authenticated payload).
    Post,
    /// `HEAD` (bodyless metadata probe).
    Head,
}

/// Authenticated, validated HTTP/1.1 request passed to [`GatewayHandler::handle`].
pub struct GatewayRequest<'a> {
    method: HttpMethod,
    target: &'a str,
    body: &'a [u8],
    auth_guard: AuthorizedRequestGuard,
}

impl<'a> GatewayRequest<'a> {
    /// Returns the validated HTTP method.
    #[inline]
    #[must_use]
    pub const fn method(&self) -> HttpMethod {
        self.method
    }

    /// Returns the validated origin-form request target (always starts with `'/'`).
    #[inline]
    #[must_use]
    pub const fn target(&self) -> &'a str {
        self.target
    }

    /// Returns the authenticated request body bytes (`&[]` when `Content-Length == 0`).
    #[inline]
    #[must_use]
    pub const fn body(&self) -> &'a [u8] {
        self.body
    }

    /// Returns the sealed [`AuthorizedRequestGuard`] witness proving pre-body security verification.
    #[inline]
    #[must_use]
    pub const fn auth_guard(&self) -> AuthorizedRequestGuard {
        self.auth_guard
    }
}

/// Summary returned after [`serve_http1_connection`] finishes a connection cleanly or closes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnectionSummary {
    /// Number of authenticated requests dispatched to the handler on this connection.
    pub requests_handled: usize,
    /// Number of pre-body syntax or security rejections emitted before closing.
    pub rejections_emitted: usize,
}

/// Outbound Server-Sent Events (SSE) writer enforcing injection-free labels and `data:` framing.
pub struct SseStreamWriter<'a, W: Write> {
    writer: &'a mut W,
    finished: bool,
}

impl<W: Write> SseStreamWriter<'_, W> {
    /// Emits one SSE event block (`event:`, optional `id:`, line-prefixed `data:`, blank line)
    /// and flushes immediately.
    ///
    /// # Errors
    /// Returns [`GatewayError::HeaderInjection`] on CR/LF/NUL injection in `event`/`id` or CR/NUL
    /// in `data`, or [`GatewayError::Io`] / [`GatewayError::TimedOut`] on write failure.
    pub fn send_event(
        &mut self,
        event: Option<&str>,
        id: Option<&str>,
        data: &str,
    ) -> Result<(), GatewayError> {
        if let Some(ev) = event {
            validate_sse_label(ev)?;
        }
        if let Some(ev_id) = id {
            validate_sse_label(ev_id)?;
        }
        validate_sse_data(data)?;

        if let Some(ev) = event {
            write_all_mapped(self.writer, b"event: ")?;
            write_all_mapped(self.writer, ev.as_bytes())?;
            write_all_mapped(self.writer, b"\n")?;
        }
        if let Some(ev_id) = id {
            write_all_mapped(self.writer, b"id: ")?;
            write_all_mapped(self.writer, ev_id.as_bytes())?;
            write_all_mapped(self.writer, b"\n")?;
        }
        if data.is_empty() {
            write_all_mapped(self.writer, b"data:\n")?;
        } else {
            for line in data.split('\n') {
                write_all_mapped(self.writer, b"data: ")?;
                write_all_mapped(self.writer, line.as_bytes())?;
                write_all_mapped(self.writer, b"\n")?;
            }
        }
        write_all_mapped(self.writer, b"\n")?;
        flush_mapped(self.writer)
    }

    /// Flushes and marks the SSE stream finished.
    ///
    /// # Errors
    /// Propagates flush I/O or timeout errors.
    pub fn finish(mut self) -> Result<(), GatewayError> {
        self.finished = true;
        flush_mapped(self.writer)
    }
}

/// Per-request outbound responder preventing double responses, forbidding security-header override,
/// and automatically injecting [`MANDATORY_SECURITY_HEADERS`].
pub struct GatewayResponder<'a, S: InboundStream> {
    stream: &'a mut S,
    allow_keepalive: bool,
    method: HttpMethod,
    committed: bool,
    force_close: bool,
    marked_rejection: bool,
}

impl<'a, S: InboundStream> GatewayResponder<'a, S> {
    /// Forces `Connection: close` on the response committed by this responder without emitting a
    /// response yet (used e.g. on the final turn before bounded `--max-requests` shutdown).
    #[inline]
    pub fn force_connection_close(&mut self) {
        self.allow_keepalive = false;
        self.force_close = true;
    }

    /// Writes a fail-closed rejection response with `Connection: close` and accounts it under
    /// `rejections_emitted` rather than `requests_handled`.
    ///
    /// # Errors
    /// Returns [`GatewayError`] on double commit, header injection, timeout, or I/O error.
    pub fn send_rejection_and_close(
        &mut self,
        status: u16,
        reason: &str,
        content_type: &str,
        extra_headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<(), GatewayError> {
        self.marked_rejection = true;
        self.send_response_and_close(status, reason, content_type, extra_headers, body)
    }

    /// Writes one fixed-length HTTP/1.1 response with mandatory security headers and exact
    /// `Content-Length` framing.
    ///
    /// # Errors
    /// Returns [`GatewayError::ResponseAlreadyCommitted`], [`GatewayError::HeaderInjection`],
    /// [`GatewayError::TimedOut`], or [`GatewayError::Io`].
    pub fn send_response(
        &mut self,
        status: u16,
        reason: &str,
        content_type: &str,
        extra_headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<(), GatewayError> {
        if self.committed {
            return Err(GatewayError::ResponseAlreadyCommitted);
        }
        if !(100..=599).contains(&status) {
            return Err(GatewayError::HeaderInjection);
        }
        let is_bodyless = matches!(status, 100..=199 | 204 | 304);
        if is_bodyless && !body.is_empty() {
            return Err(GatewayError::HeaderInjection);
        }
        validate_sse_label(reason)?;
        if !is_bodyless && content_type.is_empty() {
            return Err(GatewayError::HeaderInjection);
        }
        if !content_type.is_empty() {
            validate_outbound_header_value(content_type)?;
        }
        for &(name, value) in extra_headers {
            validate_outbound_header(name, value)?;
        }

        let conn_val = if self.allow_keepalive {
            "keep-alive"
        } else {
            "close"
        };
        let mut head = format!("HTTP/1.1 {status} {reason}\r\n");
        if !content_type.is_empty() {
            head.push_str("Content-Type: ");
            head.push_str(content_type);
            head.push_str("\r\n");
        }
        // RFC 9110 §8.6: servers MUST NOT emit `Content-Length` on `1xx` or `204` responses.
        if !matches!(status, 100..=199 | 204) {
            head.push_str("Content-Length: ");
            head.push_str(&body.len().to_string());
            head.push_str("\r\n");
        }
        head.push_str("Connection: ");
        head.push_str(conn_val);
        head.push_str("\r\n");
        for &(k, v) in MANDATORY_SECURITY_HEADERS {
            head.push_str(k);
            head.push_str(": ");
            head.push_str(v);
            head.push_str("\r\n");
        }
        for &(k, v) in extra_headers {
            head.push_str(k);
            head.push_str(": ");
            head.push_str(v);
            head.push_str("\r\n");
        }
        head.push_str("\r\n");

        self.committed = true;
        write_all_mapped(self.stream, head.as_bytes())?;
        if !is_bodyless && self.method != HttpMethod::Head && !body.is_empty() {
            write_all_mapped(self.stream, body)?;
        }
        flush_mapped(self.stream)
    }

    /// Writes one fixed-length HTTP/1.1 response with mandatory security headers and forces
    /// `Connection: close` (used by handlers rejecting malformed or forbidden payloads).
    ///
    /// # Errors
    /// Returns [`GatewayError::ResponseAlreadyCommitted`], [`GatewayError::HeaderInjection`],
    /// [`GatewayError::TimedOut`], or [`GatewayError::Io`].
    pub fn send_response_and_close(
        &mut self,
        status: u16,
        reason: &str,
        content_type: &str,
        extra_headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<(), GatewayError> {
        self.allow_keepalive = false;
        self.force_close = true;
        self.send_response(status, reason, content_type, extra_headers, body)
    }

    /// Commits a `200 OK` `text/event-stream; charset=utf-8` SSE response (`Connection: close`
    /// with mandatory security headers) and switches the underlying stream into streaming mode.
    ///
    /// # Errors
    /// Returns [`GatewayError::ResponseAlreadyCommitted`], [`GatewayError::HeaderInjection`],
    /// [`GatewayError::TimedOut`], or [`GatewayError::Io`].
    pub fn begin_sse(
        &mut self,
        extra_headers: &[(&str, &str)],
    ) -> Result<SseStreamWriter<'_, S>, GatewayError> {
        if self.committed {
            return Err(GatewayError::ResponseAlreadyCommitted);
        }
        for &(name, value) in extra_headers {
            validate_outbound_header(name, value)?;
        }

        let mut head = String::from(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nConnection: close\r\n",
        );
        for &(k, v) in MANDATORY_SECURITY_HEADERS {
            head.push_str(k);
            head.push_str(": ");
            head.push_str(v);
            head.push_str("\r\n");
        }
        for &(k, v) in extra_headers {
            head.push_str(k);
            head.push_str(": ");
            head.push_str(v);
            head.push_str("\r\n");
        }
        head.push_str("\r\n");

        self.committed = true;
        self.force_close = true;
        self.stream.enter_streaming_mode();
        write_all_mapped(self.stream, head.as_bytes())?;
        flush_mapped(self.stream)?;
        Ok(SseStreamWriter {
            writer: self.stream,
            finished: false,
        })
    }
}

/// Domain-agnostic request handler invoked strictly AFTER pre-body security verification succeeds.
pub trait GatewayHandler: Sync {
    /// Handles one authenticated request and commits a response via `responder`.
    ///
    /// # Errors
    /// Returning an error aborts the connection cleanly (emitting `500` if uncommitted).
    fn handle<S: InboundStream>(
        &self,
        req: &GatewayRequest<'_>,
        responder: &mut GatewayResponder<'_, S>,
    ) -> Result<(), GatewayError>;
}

struct ParsedHeaders<'a> {
    method: HttpMethod,
    target: &'a str,
    host: Option<&'a str>,
    has_origin: bool,
    sec_fetch_site: Option<&'a str>,
    authorization: Option<&'a str>,
    content_length: usize,
    client_wants_close: bool,
}

/// Serves one inbound HTTP/1.1 Keep-Alive/SSE connection end-to-end over `stream`.
///
/// Reuses one `header_buf` and one `body_buf` (`ConfinedByteBuffer`), scrubbing full allocation
/// capacity after every turn, on every error, and on drop.
///
/// # Errors
/// Returns [`GatewayError`] only on unrecoverable handler or transport failure after emitting
/// applicable fail-closed HTTP responses.
pub fn serve_http1_connection<S: InboundStream, H: GatewayHandler>(
    stream: &mut S,
    policy: &InboundSecurityPolicy,
    config: Http1Config,
    handler: &H,
) -> Result<ConnectionSummary, GatewayError> {
    let mut summary = ConnectionSummary {
        requests_handled: 0,
        rejections_emitted: 0,
    };
    serve_http1_connection_inner(stream, policy, config, handler, &mut summary)?;
    Ok(summary)
}

/// Runs [`serve_http1_connection`] while always preserving completed Keep-Alive counts even when a
/// subsequent turn terminates with a handler or transport error.
pub(crate) fn serve_http1_connection_keep_stats<S: InboundStream, H: GatewayHandler>(
    stream: &mut S,
    policy: &InboundSecurityPolicy,
    config: Http1Config,
    handler: &H,
) -> ConnectionSummary {
    let mut summary = ConnectionSummary {
        requests_handled: 0,
        rejections_emitted: 0,
    };
    let _ = serve_http1_connection_inner(stream, policy, config, handler, &mut summary);
    summary
}

fn serve_http1_connection_inner<S: InboundStream, H: GatewayHandler>(
    stream: &mut S,
    policy: &InboundSecurityPolicy,
    config: Http1Config,
    handler: &H,
    summary: &mut ConnectionSummary,
) -> Result<(), GatewayError> {
    let keepalive_cap = config.clamped_keepalive_cap();
    let header_cap = config
        .max_header_block_bytes
        .clamp(256, DEFAULT_MAX_HEADER_BLOCK_BYTES * 4);
    let mut header_buf = ConfinedByteBuffer::with_capacity(header_cap.min(2_048));
    let mut body_buf = ConfinedByteBuffer::with_capacity(0);

    for turn_idx in 0..keepalive_cap {
        header_buf.scrub_and_reset();
        body_buf.scrub_and_reset();

        if !stream.begin_next_request()? {
            break;
        }

        match read_header_block(stream, &mut header_buf, header_cap) {
            Ok(HeaderReadOutcome::CleanEof) => break,
            Ok(HeaderReadOutcome::Complete) => {}
            Err(GatewayError::HeaderLimitExceeded) => {
                let _ = write_error_and_close(stream, 431, "Request Headers Too Large");
                summary.rejections_emitted += 1;
                break;
            }
            Err(GatewayError::TimedOut) => {
                // Idle Keep-Alive connections (turn_idx > 0 with 0 bytes received) close
                // cleanly without emitting a spurious `408 Request Timeout`.
                if turn_idx > 0 && header_buf.is_empty() {
                    break;
                }
                let _ = write_error_and_close(stream, 408, "Request Timeout");
                summary.rejections_emitted += 1;
                break;
            }
            Err(GatewayError::MalformedRequest) => {
                let _ = write_error_and_close(stream, 400, "Bad Request");
                summary.rejections_emitted += 1;
                break;
            }
            Err(err) => {
                // On idle Keep-Alive turns (turn_idx > 0 with 0 header bytes received), Windows
                // Winsock may report `ConnectionReset` / `ConnectionAborted` / `BrokenPipe` when
                // the peer drops the idle socket abruptly after reading the previous response.
                if turn_idx > 0
                    && header_buf.is_empty()
                    && matches!(
                        err,
                        GatewayError::Io(
                            io::ErrorKind::ConnectionReset
                                | io::ErrorKind::ConnectionAborted
                                | io::ErrorKind::BrokenPipe
                        )
                    )
                {
                    break;
                }
                header_buf.scrub_and_reset();
                body_buf.scrub_and_reset();
                return Err(err);
            }
        }

        let turn_outcome = header_buf.with_bytes(|raw_headers| {
            let parsed = match parse_http1_headers(raw_headers, config) {
                Ok(p) => p,
                Err(err) => {
                    let (code, reason) = map_parse_error_status(err);
                    let _ = write_error_and_close(stream, code, reason);
                    return Ok(TurnStep::Rejected);
                }
            };

            // Mandatory pre-body independent security boundary check (0 body bytes read so far).
            let meta = InboundRequestMeta {
                host: parsed.host,
                has_origin: parsed.has_origin,
                sec_fetch_site: parsed.sec_fetch_site,
                authorization: parsed.authorization,
                content_length: parsed.content_length,
            };
            let auth_guard = match policy.authorize_request(&meta) {
                Ok(guard) => guard,
                Err(reject) => {
                    let _ = write_error_and_close(
                        stream,
                        reject.http_status_code(),
                        reject.reason_phrase(),
                    );
                    return Ok(TurnStep::Rejected);
                }
            };

            // Read bounded body strictly AFTER pre-body verification passed.
            if parsed.content_length > 0
                && let Err(err) = body_buf.read_exact_from(stream, parsed.content_length)
            {
                match err {
                    GatewayError::TimedOut => {
                        let _ = write_error_and_close(stream, 408, "Request Timeout");
                        return Ok(TurnStep::Rejected);
                    }
                    GatewayError::MalformedRequest => {
                        let _ = write_error_and_close(stream, 400, "Bad Request");
                        return Ok(TurnStep::Rejected);
                    }
                    other => return Err(other),
                }
            }

            let is_last_allowed_turn = turn_idx + 1 >= keepalive_cap;
            let allow_keepalive = !parsed.client_wants_close && !is_last_allowed_turn;

            let (handler_res, committed, force_close, marked_rejection) =
                body_buf.with_bytes(|body_slice| {
                    let req = GatewayRequest {
                        method: parsed.method,
                        target: parsed.target,
                        body: body_slice,
                        auth_guard,
                    };
                    let mut responder = GatewayResponder {
                        stream,
                        allow_keepalive,
                        method: parsed.method,
                        committed: false,
                        force_close: false,
                        marked_rejection: false,
                    };
                    let res = handler.handle(&req, &mut responder);
                    (
                        res,
                        responder.committed,
                        responder.force_close,
                        responder.marked_rejection,
                    )
                });

            match handler_res {
                Ok(()) => {
                    if !committed {
                        let _ = write_error_and_close(stream, 500, "Internal Server Error");
                        return Ok(TurnStep::ClosedUncommitted);
                    }
                    if marked_rejection {
                        return Ok(TurnStep::Rejected);
                    }
                    let should_close = !allow_keepalive || force_close;
                    Ok(TurnStep::Handled { should_close })
                }
                Err(err) => {
                    if !committed {
                        let _ = write_error_and_close(stream, 500, "Internal Server Error");
                    }
                    Err(err)
                }
            }
        });

        // Scrub sensitive header & body buffers immediately after turn completes.
        header_buf.scrub_and_reset();
        body_buf.scrub_and_reset();

        match turn_outcome {
            Ok(TurnStep::Handled { should_close }) => {
                summary.requests_handled += 1;
                if should_close {
                    break;
                }
            }
            Ok(TurnStep::Rejected) => {
                summary.rejections_emitted += 1;
                break;
            }
            Ok(TurnStep::ClosedUncommitted) => break,
            Err(err) => return Err(err),
        }
    }

    header_buf.scrub_and_reset();
    body_buf.scrub_and_reset();
    Ok(())
}

enum TurnStep {
    Handled { should_close: bool },
    Rejected,
    ClosedUncommitted,
}

enum HeaderReadOutcome {
    CleanEof,
    Complete,
}

/// Reads strictly up to `\r\n\r\n` one byte at a time so zero body bytes are ever pulled from
/// `stream` prior to `InboundSecurityPolicy::authorize_request`.
fn read_header_block<S: InboundStream>(
    stream: &mut S,
    buf: &mut ConfinedByteBuffer,
    max_bytes: usize,
) -> Result<HeaderReadOutcome, GatewayError> {
    let mut one = [0u8; 1];
    loop {
        match stream.read(&mut one) {
            Ok(0) => {
                if buf.is_empty() {
                    return Ok(HeaderReadOutcome::CleanEof);
                }
                return Err(GatewayError::MalformedRequest);
            }
            Ok(1) => {
                let b = one[0];
                if b == 0 {
                    return Err(GatewayError::MalformedRequest);
                }
                buf.push_byte(b, max_bytes)?;
                let (bare_lf, done) = buf.with_bytes(|raw| {
                    let n = raw.len();
                    let bare_lf = b == b'\n' && (n < 2 || raw[n - 2] != b'\r');
                    let done = n >= 4 && &raw[n - 4..] == b"\r\n\r\n";
                    (bare_lf, done)
                });
                // Reject bare LF without preceding CR immediately (anti-smuggling).
                if bare_lf {
                    return Err(GatewayError::MalformedRequest);
                }
                if done {
                    return Ok(HeaderReadOutcome::Complete);
                }
            }
            Ok(_) => return Err(GatewayError::Io(io::ErrorKind::InvalidData)),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ) =>
            {
                return Err(GatewayError::TimedOut);
            }
            Err(err) => return Err(GatewayError::Io(err.kind())),
        }
    }
}

fn parse_http1_headers(raw: &[u8], config: Http1Config) -> Result<ParsedHeaders<'_>, GatewayError> {
    let trimmed = raw
        .strip_suffix(b"\r\n\r\n")
        .ok_or(GatewayError::MalformedRequest)?;
    let text = core::str::from_utf8(trimmed).map_err(|_| GatewayError::MalformedRequest)?;
    let mut lines = text.split("\r\n");
    let req_line = lines.next().ok_or(GatewayError::MalformedRequest)?;
    if req_line.is_empty() {
        return Err(GatewayError::MalformedRequest);
    }
    if req_line.len() > config.max_request_line_bytes {
        return Err(GatewayError::HeaderLimitExceeded);
    }
    if req_line.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
        return Err(GatewayError::MalformedRequest);
    }

    let mut parts = req_line.split(' ');
    let method_str = parts.next().ok_or(GatewayError::MalformedRequest)?;
    let target = parts.next().ok_or(GatewayError::MalformedRequest)?;
    let version = parts.next().ok_or(GatewayError::MalformedRequest)?;
    if parts.next().is_some() {
        return Err(GatewayError::MalformedRequest);
    }

    if method_str.is_empty() || !method_str.bytes().all(is_rfc9110_tchar) {
        return Err(GatewayError::MalformedRequest);
    }
    let method = match method_str {
        "GET" => HttpMethod::Get,
        "POST" => HttpMethod::Post,
        "HEAD" => HttpMethod::Head,
        _ => return Err(GatewayError::MethodNotAllowed),
    };

    validate_inbound_target(target)?;

    if version != "HTTP/1.1" {
        if version.starts_with("HTTP/") {
            return Err(GatewayError::UnsupportedHttpVersion);
        }
        return Err(GatewayError::MalformedRequest);
    }

    let mut host: Option<&str> = None;
    let mut has_origin = false;
    let mut sec_fetch_site: Option<&str> = None;
    let mut authorization: Option<&str> = None;
    let mut content_length: Option<usize> = None;
    let mut client_wants_close = false;
    let mut header_count = 0usize;

    for line in lines {
        header_count += 1;
        if header_count > config.max_header_count {
            return Err(GatewayError::HeaderLimitExceeded);
        }
        // Reject obs-fold (leading SP or HTAB) and bare CR/LF.
        if line.is_empty()
            || line.starts_with(' ')
            || line.starts_with('\t')
            || line.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
        {
            return Err(GatewayError::MalformedRequest);
        }
        let Some((name, raw_val)) = line.split_once(':') else {
            return Err(GatewayError::MalformedRequest);
        };
        if name.is_empty() || !name.bytes().all(is_rfc9110_tchar) {
            return Err(GatewayError::MalformedRequest);
        }
        let val = raw_val.trim_matches([' ', '\t']);
        if val.bytes().any(|b| (b < 0x20 && b != b'\t') || b == 0x7F) {
            return Err(GatewayError::MalformedRequest);
        }

        if name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(GatewayError::TransferEncodingUnsupported);
        }
        if name.eq_ignore_ascii_case("expect") {
            return Err(GatewayError::ExpectUnsupported);
        }
        if name.eq_ignore_ascii_case("host") {
            if host.is_some() {
                return Err(GatewayError::MalformedRequest);
            }
            host = Some(val);
        } else if name.eq_ignore_ascii_case("origin") {
            has_origin = true;
        } else if name.eq_ignore_ascii_case("sec-fetch-site") {
            if sec_fetch_site.is_some() {
                return Err(GatewayError::MalformedRequest);
            }
            sec_fetch_site = Some(val);
        } else if name.eq_ignore_ascii_case("authorization") {
            if authorization.is_some() {
                return Err(GatewayError::MalformedRequest);
            }
            authorization = Some(val);
        } else if name.eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                return Err(GatewayError::MalformedRequest);
            }
            if val.is_empty()
                || !val.bytes().all(|b| b.is_ascii_digit())
                || (val.len() > 1 && val.starts_with('0'))
            {
                return Err(GatewayError::MalformedRequest);
            }
            let parsed_len = val
                .parse::<usize>()
                .map_err(|_| GatewayError::MalformedRequest)?;
            content_length = Some(parsed_len);
        } else if name.eq_ignore_ascii_case("connection") {
            for tok in val.split(',') {
                if tok.trim_matches([' ', '\t']).eq_ignore_ascii_case("close") {
                    client_wants_close = true;
                }
            }
        }
    }

    let len = content_length.unwrap_or(0);
    if len > 0 && matches!(method, HttpMethod::Get | HttpMethod::Head) {
        return Err(GatewayError::MalformedRequest);
    }

    Ok(ParsedHeaders {
        method,
        target,
        host,
        has_origin,
        sec_fetch_site,
        authorization,
        content_length: len,
        client_wants_close,
    })
}

fn map_parse_error_status(err: GatewayError) -> (u16, &'static str) {
    match err {
        GatewayError::HeaderLimitExceeded => (431, "Request Headers Too Large"),
        GatewayError::UnsupportedHttpVersion => (505, "HTTP Version Not Supported"),
        GatewayError::MethodNotAllowed => (405, "Method Not Allowed"),
        GatewayError::TransferEncodingUnsupported => (501, "Not Implemented"),
        GatewayError::ExpectUnsupported => (417, "Expectation Failed"),
        _ => (400, "Bad Request"),
    }
}

fn write_error_and_close<W: Write>(
    writer: &mut W,
    status: u16,
    reason: &str,
) -> Result<(), GatewayError> {
    let mut head =
        format!("HTTP/1.1 {status} {reason}\r\nContent-Length: 0\r\nConnection: close\r\n");
    if status == 401 {
        head.push_str("WWW-Authenticate: Bearer\r\n");
    } else if status == 405 {
        head.push_str("Allow: GET, POST, HEAD\r\n");
    }
    for &(k, v) in MANDATORY_SECURITY_HEADERS {
        head.push_str(k);
        head.push_str(": ");
        head.push_str(v);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    write_all_mapped(writer, head.as_bytes())?;
    flush_mapped(writer)
}

fn write_all_mapped<W: Write>(writer: &mut W, mut buf: &[u8]) -> Result<(), GatewayError> {
    while !buf.is_empty() {
        match writer.write(buf) {
            Ok(0) => return Err(GatewayError::Io(io::ErrorKind::WriteZero)),
            Ok(n) => {
                let Some(rest) = buf.get(n..) else {
                    return Err(GatewayError::Io(io::ErrorKind::InvalidData));
                };
                buf = rest;
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ) =>
            {
                return Err(GatewayError::TimedOut);
            }
            Err(err) => return Err(GatewayError::Io(err.kind())),
        }
    }
    Ok(())
}

fn flush_mapped<W: Write>(writer: &mut W) -> Result<(), GatewayError> {
    loop {
        match writer.flush() {
            Ok(()) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ) =>
            {
                return Err(GatewayError::TimedOut);
            }
            Err(err) => return Err(GatewayError::Io(err.kind())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_http1_headers_returns_exact_protocol_errors_fail_closed() {
        let cfg = Http1Config {
            max_request_line_bytes: 32,
            max_header_count: 2,
            max_header_block_bytes: 256,
            max_keepalive_requests: 4,
        };
        assert_eq!(
            parse_http1_headers(b"GET /ok HTTP/1.0\r\nHost: 127.0.0.1:8080\r\n\r\n", cfg).err(),
            Some(GatewayError::UnsupportedHttpVersion)
        );
        assert_eq!(
            parse_http1_headers(b"PUT /ok HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n", cfg).err(),
            Some(GatewayError::MethodNotAllowed)
        );
        assert_eq!(
            parse_http1_headers(
                b"POST /ok HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",
                cfg
            )
            .err(),
            Some(GatewayError::TransferEncodingUnsupported)
        );
        assert_eq!(
            parse_http1_headers(b"POST /ok HTTP/1.1\r\nExpect: 100-continue\r\n\r\n", cfg).err(),
            Some(GatewayError::ExpectUnsupported)
        );
        assert_eq!(
            parse_http1_headers(
                b"GET /aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n",
                cfg
            )
            .err(),
            Some(GatewayError::HeaderLimitExceeded)
        );
        assert_eq!(
            parse_http1_headers(b"GET /ok HTTP/1.1\r\nH1: a\r\nH2: b\r\nH3: c\r\n\r\n", cfg).err(),
            Some(GatewayError::HeaderLimitExceeded)
        );
        assert_eq!(
            parse_http1_headers(b"GET //bad HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n", cfg).err(),
            Some(GatewayError::MalformedRequest)
        );
    }

    #[test]
    fn http1_propagates_header_and_body_io_errors_without_false_400_while_allowing_idle_rst() {
        use std::io::Read;

        use crate::gateway::security::{ConfinedInboundBearerToken, ExpectedLoopbackHost};

        struct ScriptedIoStream {
            input: Vec<u8>,
            pos: usize,
            fail_at: Option<(usize, io::ErrorKind)>,
            output: Vec<u8>,
        }

        impl ScriptedIoStream {
            fn new(input: Vec<u8>, fail_at: Option<(usize, io::ErrorKind)>) -> Self {
                Self {
                    input,
                    pos: 0,
                    fail_at,
                    output: Vec::new(),
                }
            }

            fn output_text(&self) -> String {
                String::from_utf8_lossy(&self.output).into_owned()
            }
        }

        impl Read for ScriptedIoStream {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if let Some((at, kind)) = self.fail_at
                    && self.pos >= at
                {
                    return Err(io::Error::new(kind, "synthetic stream I/O error"));
                }
                if self.pos >= self.input.len() {
                    return Ok(0);
                }
                let avail = (self.input.len() - self.pos).min(buf.len());
                let cap = if let Some((at, _)) = self.fail_at
                    && at > self.pos
                {
                    avail.min(at - self.pos)
                } else {
                    avail
                };
                buf[..cap].copy_from_slice(&self.input[self.pos..self.pos + cap]);
                self.pos += cap;
                Ok(cap)
            }
        }

        impl Write for ScriptedIoStream {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.output.extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        impl InboundStream for ScriptedIoStream {
            fn begin_next_request(&mut self) -> Result<bool, GatewayError> {
                Ok(true)
            }
            fn enter_streaming_mode(&mut self) {}
        }

        struct OkEchoHandler;
        impl GatewayHandler for OkEchoHandler {
            fn handle<S: InboundStream>(
                &self,
                req: &GatewayRequest<'_>,
                responder: &mut GatewayResponder<'_, S>,
            ) -> Result<(), GatewayError> {
                let _g = req.auth_guard();
                responder.send_response(200, "OK", "text/plain", &[], req.body())
            }
        }

        let host = ExpectedLoopbackHost::ipv4_loopback(8080).expect("host");
        let tok = ConfinedInboundBearerToken::from_str_checked("tok-io-check").expect("tok");
        let policy = InboundSecurityPolicy::new(host, tok, 128).expect("policy");
        let cfg = Http1Config::conservative();

        // 1. Header-read transport I/O error on turn 0 MUST propagate (never swallowed as Ok).
        let mut h0 = ScriptedIoStream::new(
            b"GET /ping HTTP/1.1\r\n".to_vec(),
            Some((6, io::ErrorKind::ConnectionReset)),
        );
        assert_eq!(
            serve_http1_connection(&mut h0, &policy, cfg, &OkEchoHandler),
            Err(GatewayError::Io(io::ErrorKind::ConnectionReset))
        );
        assert!(h0.output.is_empty());

        // 2. Body-read transport I/O error MUST propagate GatewayError::Io without emitting HTTP 400.
        let post_hdr = concat!(
            "POST /echo HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n",
            "Authorization: Bearer tok-io-check\r\nContent-Length: 10\r\n\r\nhello"
        );
        let mut b_io = ScriptedIoStream::new(
            post_hdr.as_bytes().to_vec(),
            Some((post_hdr.len(), io::ErrorKind::ConnectionReset)),
        );
        assert_eq!(
            serve_http1_connection(&mut b_io, &policy, cfg, &OkEchoHandler),
            Err(GatewayError::Io(io::ErrorKind::ConnectionReset))
        );
        assert!(
            b_io.output.is_empty(),
            "body transport I/O failure must not emit HTTP 400, got: {:?}",
            b_io.output_text()
        );

        // 3. Premature body EOF (client protocol truncation) still emits HTTP 400 Bad Request.
        let mut b_eof = ScriptedIoStream::new(post_hdr.as_bytes().to_vec(), None);
        let eof_sum =
            serve_http1_connection(&mut b_eof, &policy, cfg, &OkEchoHandler).expect("eof 400");
        assert_eq!(eof_sum.rejections_emitted, 1);
        assert!(b_eof.output_text().starts_with("HTTP/1.1 400 Bad Request"));

        // 4. Body read timeout still emits HTTP 408 Request Timeout.
        let mut b_to = ScriptedIoStream::new(
            post_hdr.as_bytes().to_vec(),
            Some((post_hdr.len(), io::ErrorKind::TimedOut)),
        );
        let to_sum =
            serve_http1_connection(&mut b_to, &policy, cfg, &OkEchoHandler).expect("timeout 408");
        assert_eq!(to_sum.rejections_emitted, 1);
        assert!(
            b_to.output_text()
                .starts_with("HTTP/1.1 408 Request Timeout")
        );

        // 5. Idle Keep-Alive turn-1 Winsock ConnectionReset (0 bytes read) closes cleanly,
        //    whereas a mid-header ConnectionReset after partial bytes propagates GatewayError::Io.
        let ok_get = concat!(
            "GET /ok HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n",
            "Authorization: Bearer tok-io-check\r\n\r\n"
        );
        let mut idle_rst = ScriptedIoStream::new(
            ok_get.as_bytes().to_vec(),
            Some((ok_get.len(), io::ErrorKind::ConnectionReset)),
        );
        let idle_sum =
            serve_http1_connection(&mut idle_rst, &policy, cfg, &OkEchoHandler).expect("idle rst");
        assert_eq!(idle_sum.requests_handled, 1);
        assert_eq!(idle_sum.rejections_emitted, 0);

        let partial_t2 = format!("{ok_get}GET /par");
        let mut mid_hdr_rst = ScriptedIoStream::new(
            partial_t2.as_bytes().to_vec(),
            Some((partial_t2.len(), io::ErrorKind::ConnectionReset)),
        );
        assert_eq!(
            serve_http1_connection(&mut mid_hdr_rst, &policy, cfg, &OkEchoHandler),
            Err(GatewayError::Io(io::ErrorKind::ConnectionReset))
        );

        // 6. Pathological stream returning `n > buf.len()` on 1-byte header read fails closed.
        struct OversizedHeaderReadStream;
        impl std::io::Read for OversizedHeaderReadStream {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                Ok(buf.len().saturating_add(1))
            }
        }
        impl std::io::Write for OversizedHeaderReadStream {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        impl InboundStream for OversizedHeaderReadStream {}
        let mut oversized_hdr = OversizedHeaderReadStream;
        assert_eq!(
            serve_http1_connection(&mut oversized_hdr, &policy, cfg, &OkEchoHandler),
            Err(GatewayError::Io(io::ErrorKind::InvalidData))
        );
    }
}
