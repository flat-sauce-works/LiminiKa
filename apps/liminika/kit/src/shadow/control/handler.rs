// name: apps/liminika/kit/src/shadow/control/handler.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Non-LLM `Shadow` [`GatewayHandler`] (`0` external deps, `0 std::net/fs/time`, `0` LLM
//! deps, `0 unsafe`, WASM-compatible) wiring the pre-body [`crate::InboundSecurityPolicy`]
//! onto [`ShadowCompositeBoard`].
//!
//! Security invariants enforced fail-closed:
//! - Every request enters strictly AFTER `InboundSecurityPolicy::authorize_request` mints an
//!   [`crate::AuthorizedRequestGuard`].
//! - External HTTP inputs are unconditionally stamped `Public` + `UNTRUSTED_IN` with zero
//!   `SealedConstraintHandle` construction and zero `Confined`-zone access.
//! - Flat zero-dependency JSON parsing uses a Positive-Only key whitelist, rejects unknown keys,
//!   duplicate keys, forbidden zone/secret escalation keys, floats, nested objects, control bytes,
//!   and trailing garbage with `400 Bad Request` (`Connection: close`) and static ASCII error
//!   JSON (`0` echoing of credentials, targets, or raw request payloads).
//! - SSE telemetry delivery emits a strictly finite snapshot of buffered public events followed
//!   by `event: snapshot_end` and closes cleanly so concurrency slots are never pinned.

use std::sync::Mutex;

use liminika_shadow::{
    ExternalScoreSlot, MAX_FRAGMENT_BYTES, NullContextProvider, PublicShadowTelemetryEvent,
    SHADOW_TELEMETRY_RING_CAPACITY, SHADOW_TREE_MAX_WIDTH, ShadowSearchError, UndirectedFragment,
};

use crate::error::KitError;
use crate::gateway::{
    AuthorizedRequestGuard, GatewayError, GatewayHandler, GatewayRequest, GatewayResponder,
    HttpMethod, InboundStream, MANDATORY_SECURITY_HEADERS, SecurityReject, validate_inbound_target,
    validate_sse_data, validate_sse_label,
};
use crate::shadow::control::ablation::{
    BoardStateSnapshot, CompositeBranchInput, CompositeTurnRequest, ShadowAblationStage,
};
use crate::shadow::control::board::ShadowCompositeBoard;
use crate::shadow::telemetry::format_telemetry_event_ndjson;

/// Canonical health endpoint path for [`ShadowGatewayHandler`].
pub const SHADOW_HEALTH_PATH: &str = "/v1/health";

/// Canonical public board state endpoint path for [`ShadowGatewayHandler`].
pub const SHADOW_STATE_PATH: &str = "/v1/state";

/// Canonical public `Shadow` step endpoint path for [`ShadowGatewayHandler`].
pub const SHADOW_STEP_PATH: &str = "/v1/shadow/step";

/// Canonical finite NDJSON telemetry snapshot path for [`ShadowGatewayHandler`].
pub const SHADOW_TELEMETRY_NDJSON_PATH: &str = "/v1/telemetry/ndjson";

/// Canonical finite safe SSE telemetry snapshot path for [`ShadowGatewayHandler`].
pub const SHADOW_TELEMETRY_SSE_PATH: &str = "/v1/telemetry/sse";

const MAX_STEP_JSON_KEYS: usize = 24;

/// Configuration governing [`ShadowGatewayHandler`] finite telemetry snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowHandlerConfig {
    /// Maximum buffered public telemetry events emitted in one `/v1/telemetry/sse` or
    /// `/v1/telemetry/ndjson` snapshot (`1..=64`).
    pub max_snapshot_events: usize,
}

impl Default for ShadowHandlerConfig {
    fn default() -> Self {
        Self::conservative()
    }
}

impl ShadowHandlerConfig {
    /// Conservative bounded snapshot configuration (`64` events max).
    #[inline]
    #[must_use]
    pub const fn conservative() -> Self {
        Self {
            max_snapshot_events: SHADOW_TELEMETRY_RING_CAPACITY,
        }
    }

    #[inline]
    const fn clamped_snapshot_cap(self) -> usize {
        if self.max_snapshot_events == 0 {
            1
        } else if self.max_snapshot_events > SHADOW_TELEMETRY_RING_CAPACITY {
            SHADOW_TELEMETRY_RING_CAPACITY
        } else {
            self.max_snapshot_events
        }
    }
}

/// Transport-agnostic authorized request passed into [`ShadowGatewayHandler::dispatch_authorized`].
///
/// Can only be constructed by presenting a sealed [`AuthorizedRequestGuard`] minted by
/// [`crate::InboundSecurityPolicy::authorize_request`], enforcing non-bypassable pre-body
/// authorization, target grammar, and payload ceilings at compile time.
///
/// ```compile_fail,E0451
/// use liminika_kit::{AuthorizedShadowRequest, HttpMethod};
///
/// let _forged = AuthorizedShadowRequest {
///     method: HttpMethod::Get,
///     target: "/v1/health",
///     body: &[],
///     auth_guard: panic!(),
/// };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct AuthorizedShadowRequest<'a> {
    method: HttpMethod,
    target: &'a str,
    body: &'a [u8],
    auth_guard: AuthorizedRequestGuard,
}

impl<'a> AuthorizedShadowRequest<'a> {
    /// Constructs a validated authorized request from a sealed [`AuthorizedRequestGuard`],
    /// rejecting malformed targets, bodies on `GET`/`HEAD`, and payloads exceeding the guard's
    /// enforced `max_body_bytes` ceiling fail-closed.
    ///
    /// # Errors
    /// Returns [`GatewayError::MalformedRequest`] or
    /// [`GatewayError::Security`] (`SecurityReject::PayloadTooLarge`).
    pub fn new(
        auth_guard: AuthorizedRequestGuard,
        method: HttpMethod,
        target: &'a str,
        body: &'a [u8],
    ) -> Result<Self, GatewayError> {
        validate_inbound_target(target)?;
        if matches!(method, HttpMethod::Get | HttpMethod::Head) && !body.is_empty() {
            return Err(GatewayError::MalformedRequest);
        }
        if body.len() > auth_guard.max_body_bytes() {
            return Err(GatewayError::Security(SecurityReject::PayloadTooLarge));
        }
        Ok(Self {
            method,
            target,
            body,
            auth_guard,
        })
    }

    /// Returns the validated HTTP method.
    #[inline]
    #[must_use]
    pub const fn method(&self) -> HttpMethod {
        self.method
    }

    /// Returns the validated origin-form request target.
    #[inline]
    #[must_use]
    pub const fn target(&self) -> &'a str {
        self.target
    }

    /// Returns the bounded request body bytes.
    #[inline]
    #[must_use]
    pub const fn body(&self) -> &'a [u8] {
        self.body
    }

    /// Returns the sealed [`AuthorizedRequestGuard`] witness.
    #[inline]
    #[must_use]
    pub const fn auth_guard(&self) -> AuthorizedRequestGuard {
        self.auth_guard
    }
}

/// Single validated SSE event frame emitted inside a finite [`ShadowDispatchBody::SseSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadowSseEvent {
    /// Optional SSE `event:` label (pre-validated against CR/LF/NUL/control injection).
    pub event: Option<&'static str>,
    /// Optional SSE `id:` value (pre-validated against CR/LF/NUL/control injection).
    pub id: Option<String>,
    /// SSE `data:` line payload (pre-validated against CR/NUL injection).
    pub data: String,
}

impl ShadowSseEvent {
    /// Formats this SSE event into a validated UTF-8 SSE wire frame (`event:` / `id:` /
    /// line-prefixed `data:` + `\n\n`), sharing the exact injection guards used by `http1.rs`.
    ///
    /// # Errors
    /// Returns [`GatewayError::HeaderInjection`] if any label or payload violates SSE safety rules.
    pub fn format_wire_frame(&self) -> Result<String, GatewayError> {
        if let Some(ev) = self.event {
            validate_sse_label(ev)?;
        }
        if let Some(id) = self.id.as_deref() {
            validate_sse_label(id)?;
        }
        validate_sse_data(&self.data)?;
        let mut out = String::new();
        if let Some(ev) = self.event {
            out.push_str("event: ");
            out.push_str(ev);
            out.push('\n');
        }
        if let Some(id) = self.id.as_deref() {
            out.push_str("id: ");
            out.push_str(id);
            out.push('\n');
        }
        for line in self.data.split('\n') {
            out.push_str("data: ");
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
        Ok(out)
    }
}

/// Response payload returned by [`ShadowGatewayHandler::dispatch_authorized`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShadowDispatchBody {
    /// Buffered JSON or NDJSON response bytes (`HEAD` callers should omit body on the wire).
    Bytes(Vec<u8>),
    /// Strictly finite ordered SSE snapshot ending in `event: snapshot_end`.
    SseSnapshot(Vec<ShadowSseEvent>),
}

/// Self-contained HTTP response contract emitted by [`ShadowGatewayHandler::dispatch_authorized`].
///
/// Unconditionally prepends [`MANDATORY_SECURITY_HEADERS`] (`X-Content-Type-Options: nosniff`,
/// `Cache-Control: no-store`) via [`Self::headers`] so external HTTP servers enforce the exact
/// same security-header, status, `Content-Type`, and connection-close contract as the built-in
/// HTTP/1.1 engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadowDispatchResponse {
    status: u16,
    reason: &'static str,
    content_type: &'static str,
    extra_headers: &'static [(&'static str, &'static str)],
    force_close: bool,
    body: ShadowDispatchBody,
}

impl ShadowDispatchResponse {
    fn ok_bytes(
        content_type: &'static str,
        extra_headers: &'static [(&'static str, &'static str)],
        body: Vec<u8>,
    ) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type,
            extra_headers,
            force_close: false,
            body: ShadowDispatchBody::Bytes(body),
        }
    }

    fn err_json(status: u16, reason: &'static str, body: &'static [u8]) -> Self {
        Self {
            status,
            reason,
            content_type: "application/json",
            extra_headers: &[],
            force_close: true,
            body: ShadowDispatchBody::Bytes(body.to_vec()),
        }
    }

    /// Returns the HTTP status code.
    #[inline]
    #[must_use]
    pub const fn status(&self) -> u16 {
        self.status
    }

    /// Returns the canonical HTTP/1.1 reason phrase.
    #[inline]
    #[must_use]
    pub const fn reason(&self) -> &'static str {
        self.reason
    }

    /// Returns the canonical `Content-Type` header value.
    #[inline]
    #[must_use]
    pub const fn content_type(&self) -> &'static str {
        self.content_type
    }

    /// Returns `true` when the transport must close the connection after sending this response.
    #[inline]
    #[must_use]
    pub const fn force_close(&self) -> bool {
        self.force_close
    }

    /// Iterates over every outbound header to emit: [`MANDATORY_SECURITY_HEADERS`] first, followed
    /// by route-specific extra headers (`0` CORS headers ever emitted).
    #[inline]
    pub fn headers(&self) -> impl Iterator<Item = (&'static str, &'static str)> {
        MANDATORY_SECURITY_HEADERS
            .iter()
            .copied()
            .chain(self.extra_headers.iter().copied())
    }

    /// Returns route-specific non-mandatory extra headers.
    #[inline]
    #[must_use]
    pub const fn extra_headers(&self) -> &'static [(&'static str, &'static str)] {
        self.extra_headers
    }

    /// Borrows the typed response body (`Bytes` or finite `SseSnapshot`).
    #[inline]
    #[must_use]
    pub const fn body(&self) -> &ShadowDispatchBody {
        &self.body
    }

    /// Consumes this response and returns its typed body.
    #[inline]
    #[must_use]
    pub fn into_body(self) -> ShadowDispatchBody {
        self.body
    }
}

/// Non-LLM `Shadow` HTTP/1.1 and finite safe SSE [`GatewayHandler`] backed by a
/// [`ShadowCompositeBoard`] (`Send + Sync`, WASM-compatible).
pub struct ShadowGatewayHandler {
    board: Mutex<ShadowCompositeBoard>,
    config: ShadowHandlerConfig,
}

impl ShadowGatewayHandler {
    /// Creates a new handler owning `board` under `config`.
    #[must_use]
    pub fn new(board: ShadowCompositeBoard, config: ShadowHandlerConfig) -> Self {
        Self {
            board: Mutex::new(board),
            config,
        }
    }

    /// Reads a fixed-width [`BoardStateSnapshot`] from the underlying board.
    ///
    /// # Errors
    /// Returns [`KitError::Io`] if the internal board mutex is poisoned.
    pub fn board_snapshot(&self) -> Result<BoardStateSnapshot, KitError> {
        let guard = self
            .board
            .lock()
            .map_err(|_| KitError::Io(std::io::ErrorKind::Other))?;
        Ok(guard.state_snapshot())
    }

    /// Grants scoped mutable access to the underlying [`ShadowCompositeBoard`] (for host
    /// composition, sink extraction, or paired-world `Confined` isolation testing).
    ///
    /// # Errors
    /// Returns [`KitError::Io`] if the internal board mutex is poisoned.
    pub fn with_board<R>(
        &self,
        f: impl FnOnce(&mut ShadowCompositeBoard) -> R,
    ) -> Result<R, KitError> {
        let mut guard = self
            .board
            .lock()
            .map_err(|_| KitError::Io(std::io::ErrorKind::Other))?;
        Ok(f(&mut guard))
    }

    fn snapshot_events_and_totals(
        &self,
    ) -> Result<(Vec<PublicShadowTelemetryEvent>, u64, u64), GatewayError> {
        let guard = self
            .board
            .lock()
            .map_err(|_| GatewayError::Io(std::io::ErrorKind::Other))?;
        let ring = guard.telemetry_ring();
        let cap = self.config.clamped_snapshot_cap().min(ring.len());
        let mut buf = vec![PublicShadowTelemetryEvent::zeroed(); cap];
        let written = ring.copy_ordered_snapshot(&mut buf);
        buf.truncate(written);
        Ok((buf, ring.total_recorded(), ring.dropped_count()))
    }
    /// Pure synchronous, transport-agnostic dispatch entry point for external HTTP servers and
    /// WASM hosts (`0 std::net`, `0` HTTP/1.1 wire parser coupling).
    ///
    /// Shares one single routing, Positive-Only JSON parsing, finite SSE snapshot, and error
    /// mapping implementation with the built-in [`GatewayHandler`] realization, requiring a
    /// pre-authorized [`AuthorizedShadowRequest`] minted strictly from
    /// [`crate::InboundSecurityPolicy::authorize_request`].
    ///
    /// # Errors
    /// Returns [`GatewayError::Io`] if the internal board mutex is poisoned.
    pub fn dispatch_authorized(
        &self,
        req: &AuthorizedShadowRequest<'_>,
    ) -> Result<ShadowDispatchResponse, GatewayError> {
        let _auth_guard = req.auth_guard();
        match req.target() {
            SHADOW_HEALTH_PATH => match req.method() {
                HttpMethod::Get | HttpMethod::Head => {
                    let snap = self
                        .board_snapshot()
                        .map_err(|_| GatewayError::Io(std::io::ErrorKind::Other))?;
                    let body = format!(
                        concat!(
                            "{{\"ok\":true,\"mode\":\"shadow\",\"ablation_code\":{},",
                            "\"ablation_stage\":\"{}\",\"telemetry_total\":{},",
                            "\"telemetry_buffered\":{},\"runtime_attached\":{}}}"
                        ),
                        snap.ablation_stage.code(),
                        snap.ablation_stage.as_ascii_label(),
                        snap.telemetry_total_recorded,
                        snap.telemetry_buffered,
                        snap.runtime_attached,
                    );
                    Ok(ShadowDispatchResponse::ok_bytes(
                        "application/json",
                        &[("X-Gateway-Mode", "shadow")],
                        body.into_bytes(),
                    ))
                }
                _ => Ok(ShadowDispatchResponse::err_json(
                    405,
                    "Method Not Allowed",
                    br#"{"error":"method_not_allowed"}"#,
                )),
            },
            SHADOW_STATE_PATH => match req.method() {
                HttpMethod::Get | HttpMethod::Head => {
                    let snap = self
                        .board_snapshot()
                        .map_err(|_| GatewayError::Io(std::io::ErrorKind::Other))?;
                    let latest_step = match snap.latest_step_seq {
                        Some(seq) => seq.to_string(),
                        None => "null".to_string(),
                    };
                    let body = format!(
                        concat!(
                            "{{\"ablation_code\":{},\"ablation_stage\":\"{}\",",
                            "\"mounted_anchor\":{},\"mounted_pull\":{},\"mounted_deny\":{},",
                            "\"sector_active_leaves\":{},\"fold_log_len\":{},",
                            "\"telemetry_total\":{},\"telemetry_buffered\":{},",
                            "\"telemetry_dropped\":{},\"latest_step_seq\":{},",
                            "\"latest_prefix_digest\":{},\"runtime_attached\":{}}}"
                        ),
                        snap.ablation_stage.code(),
                        snap.ablation_stage.as_ascii_label(),
                        snap.mounted_counts[0],
                        snap.mounted_counts[1],
                        snap.mounted_counts[2],
                        snap.sector_active_leaves,
                        snap.fold_log_len,
                        snap.telemetry_total_recorded,
                        snap.telemetry_buffered,
                        snap.telemetry_dropped,
                        latest_step,
                        snap.latest_prefix_digest,
                        snap.runtime_attached,
                    );
                    Ok(ShadowDispatchResponse::ok_bytes(
                        "application/json",
                        &[],
                        body.into_bytes(),
                    ))
                }
                _ => Ok(ShadowDispatchResponse::err_json(
                    405,
                    "Method Not Allowed",
                    br#"{"error":"method_not_allowed"}"#,
                )),
            },
            SHADOW_STEP_PATH => match req.method() {
                HttpMethod::Post => {
                    let parsed = match parse_public_step_json(req.body()) {
                        Ok(step_req) => step_req,
                        Err(_) => {
                            return Ok(ShadowDispatchResponse::err_json(
                                400,
                                "Bad Request",
                                br#"{"error":"invalid_request"}"#,
                            ));
                        }
                    };
                    let outcome = {
                        let mut guard = self
                            .board
                            .lock()
                            .map_err(|_| GatewayError::Io(std::io::ErrorKind::Other))?;
                        guard.step_public(&parsed, &NullContextProvider)
                    };
                    match outcome {
                        Ok(done) => {
                            let line = format_telemetry_event_ndjson(&done.event);
                            Ok(ShadowDispatchResponse::ok_bytes(
                                "application/json",
                                &[],
                                line.into_bytes(),
                            ))
                        }
                        Err(KitError::Shadow(ShadowSearchError::MediationUnsatisfiable)) => {
                            Ok(ShadowDispatchResponse::err_json(
                                422,
                                "Unprocessable Entity",
                                br#"{"error":"mediation_unsatisfiable"}"#,
                            ))
                        }
                        Err(KitError::Shadow(_)) => Ok(ShadowDispatchResponse::err_json(
                            400,
                            "Bad Request",
                            br#"{"error":"invalid_shadow_input"}"#,
                        )),
                        Err(_) => Ok(ShadowDispatchResponse::err_json(
                            500,
                            "Internal Server Error",
                            br#"{"error":"execution_failed"}"#,
                        )),
                    }
                }
                _ => Ok(ShadowDispatchResponse::err_json(
                    405,
                    "Method Not Allowed",
                    br#"{"error":"method_not_allowed"}"#,
                )),
            },
            SHADOW_TELEMETRY_NDJSON_PATH => match req.method() {
                HttpMethod::Get | HttpMethod::Head => {
                    let (events, _, _) = self.snapshot_events_and_totals()?;
                    let mut out = String::new();
                    for ev in &events {
                        out.push_str(&format_telemetry_event_ndjson(ev));
                        out.push('\n');
                    }
                    Ok(ShadowDispatchResponse::ok_bytes(
                        "application/x-ndjson; charset=utf-8",
                        &[],
                        out.into_bytes(),
                    ))
                }
                _ => Ok(ShadowDispatchResponse::err_json(
                    405,
                    "Method Not Allowed",
                    br#"{"error":"method_not_allowed"}"#,
                )),
            },
            SHADOW_TELEMETRY_SSE_PATH => match req.method() {
                HttpMethod::Get => {
                    let (events, total_recorded, dropped) = self.snapshot_events_and_totals()?;
                    let mut frames = Vec::with_capacity(events.len() + 1);
                    for ev in &events {
                        frames.push(ShadowSseEvent {
                            event: Some("shadow_telemetry"),
                            id: Some(ev.step_seq.to_string()),
                            data: format_telemetry_event_ndjson(ev),
                        });
                    }
                    let tail = format!(
                        "{{\"emitted\":{},\"total_recorded\":{},\"dropped\":{}}}",
                        events.len(),
                        total_recorded,
                        dropped,
                    );
                    frames.push(ShadowSseEvent {
                        event: Some("snapshot_end"),
                        id: None,
                        data: tail,
                    });
                    Ok(ShadowDispatchResponse {
                        status: 200,
                        reason: "OK",
                        content_type: "text/event-stream; charset=utf-8",
                        extra_headers: &[("X-Telemetry-Mode", "finite_snapshot")],
                        force_close: true,
                        body: ShadowDispatchBody::SseSnapshot(frames),
                    })
                }
                _ => Ok(ShadowDispatchResponse::err_json(
                    405,
                    "Method Not Allowed",
                    br#"{"error":"method_not_allowed"}"#,
                )),
            },
            _ => Ok(ShadowDispatchResponse::err_json(
                404,
                "Not Found",
                br#"{"error":"not_found"}"#,
            )),
        }
    }
}

impl GatewayHandler for ShadowGatewayHandler {
    fn handle<S: InboundStream>(
        &self,
        req: &GatewayRequest<'_>,
        responder: &mut GatewayResponder<'_, S>,
    ) -> Result<(), GatewayError> {
        let auth_req =
            AuthorizedShadowRequest::new(req.auth_guard(), req.method(), req.target(), req.body())?;
        let resp = self.dispatch_authorized(&auth_req)?;
        match resp.body() {
            ShadowDispatchBody::Bytes(bytes) => {
                if resp.force_close() {
                    responder.send_response_and_close(
                        resp.status(),
                        resp.reason(),
                        resp.content_type(),
                        resp.extra_headers(),
                        bytes,
                    )
                } else {
                    responder.send_response(
                        resp.status(),
                        resp.reason(),
                        resp.content_type(),
                        resp.extra_headers(),
                        bytes,
                    )
                }
            }
            ShadowDispatchBody::SseSnapshot(events) => {
                let mut sse = responder.begin_sse(resp.extra_headers())?;
                for ev in events {
                    sse.send_event(ev.event, ev.id.as_deref(), &ev.data)?;
                }
                sse.finish()
            }
        }
    }
}

#[inline(always)]
const fn is_disallowed_decoded_scalar(ch: char) -> bool {
    let code = ch as u32;
    matches!(
        code,
        0x0000..=0x0007
            | 0x000B
            | 0x000E..=0x001F
            | 0x007F..=0x009F
            | 0x00AD
            | 0x061C
            | 0x200B..=0x200F
            | 0x2028..=0x202E
            | 0x2060
            | 0x2066..=0x2069
            | 0xFEFF
            | 0xE0000..=0xE007F
    )
}

struct FlatJsonCursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> FlatJsonCursor<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), ()> {
        self.skip_ws();
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(())
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ()> {
        if self.pos.saturating_add(4) > self.bytes.len() {
            return Err(());
        }
        let mut val = 0u16;
        for _ in 0..4 {
            let d = match self.bytes[self.pos] {
                b'0'..=b'9' => u16::from(self.bytes[self.pos] - b'0'),
                b'a'..=b'f' => u16::from(self.bytes[self.pos] - b'a' + 10),
                b'A'..=b'F' => u16::from(self.bytes[self.pos] - b'A' + 10),
                _ => return Err(()),
            };
            val = (val << 4) | d;
            self.pos += 1;
        }
        Ok(val)
    }

    fn decode_unicode_escape(&mut self) -> Result<char, ()> {
        let code = self.parse_hex4()?;
        if (0xD800..=0xDBFF).contains(&code) {
            if self.pos.saturating_add(2) > self.bytes.len()
                || self.bytes[self.pos] != b'\\'
                || self.bytes[self.pos + 1] != b'u'
            {
                return Err(());
            }
            self.pos += 2;
            let low = self.parse_hex4()?;
            if !(0xDC00..=0xDFFF).contains(&low) {
                return Err(());
            }
            let combined =
                0x10000 + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
            char::from_u32(combined).ok_or(())
        } else if (0xDC00..=0xDFFF).contains(&code) {
            Err(())
        } else {
            char::from_u32(u32::from(code)).ok_or(())
        }
    }

    /// Strict `O(N)` RFC 8259 string decoder over pre-validated `&'a str`, supporting `\b`/`\f`
    /// and `\uXXXX` (including UTF-16 surrogate pairs) while applying identical NUL, control,
    /// invisible, BiDi, BOM, and lone-surrogate rejection to decoded scalars.
    fn parse_string(&mut self, max_bytes: usize) -> Result<String, ()> {
        self.skip_ws();
        if self.peek() != Some(b'"') {
            return Err(());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    if self.pos >= self.bytes.len() {
                        return Err(());
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    let ch = match esc {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\x08',
                        b'f' => '\x0C',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => self.decode_unicode_escape()?,
                        _ => return Err(()),
                    };
                    if is_disallowed_decoded_scalar(ch) {
                        return Err(());
                    }
                    let clen = ch.len_utf8();
                    if out.len().saturating_add(clen) > max_bytes {
                        return Err(());
                    }
                    out.push(ch);
                }
                0x00..=0x1F | 0x7F => return Err(()),
                _ if b < 0x80 => {
                    if out.len().saturating_add(1) > max_bytes {
                        return Err(());
                    }
                    out.push(b as char);
                    self.pos += 1;
                }
                _ => {
                    let ch = self.src[self.pos..].chars().next().ok_or(())?;
                    if is_disallowed_decoded_scalar(ch) {
                        return Err(());
                    }
                    let clen = ch.len_utf8();
                    if out.len().saturating_add(clen) > max_bytes {
                        return Err(());
                    }
                    out.push(ch);
                    self.pos += clen;
                }
            }
        }
        Err(())
    }

    fn parse_i64(&mut self) -> Result<i64, ()> {
        self.skip_ws();
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == digits_start {
            return Err(());
        }
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err(());
        }
        let slice = &self.src[start..self.pos];
        if (slice.starts_with('0') && slice.len() > 1)
            || (slice.starts_with("-0") && slice.len() > 2)
        {
            return Err(());
        }
        slice.parse::<i64>().map_err(|_| ())
    }

    fn parse_u32(&mut self) -> Result<u32, ()> {
        // Parse unsigned directly so `-0` is rejected uniformly alongside `parse_u64`.
        let v = self.parse_u64()?;
        u32::try_from(v).map_err(|_| ())
    }

    fn parse_u64(&mut self) -> Result<u64, ()> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start || matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err(());
        }
        let slice = &self.src[start..self.pos];
        if slice.starts_with('0') && slice.len() > 1 {
            return Err(());
        }
        slice.parse::<u64>().map_err(|_| ())
    }

    fn parse_bool(&mut self) -> Result<bool, ()> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(())
        }
    }

    fn parse_cost_array(&mut self) -> Result<[Option<CompositeBranchInput>; 4], ()> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut out = [None; SHADOW_TREE_MAX_WIDTH as usize];
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        let mut idx = 0usize;
        loop {
            if idx >= SHADOW_TREE_MAX_WIDTH as usize {
                return Err(());
            }
            let cost = self.parse_u32()?;
            out[idx] = Some(CompositeBranchInput::interior(cost));
            idx += 1;
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => return Err(()),
            }
        }
    }

    fn parse_i32_array(&mut self) -> Result<[Option<i32>; 4], ()> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut out = [None; SHADOW_TREE_MAX_WIDTH as usize];
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        let mut idx = 0usize;
        loop {
            if idx >= SHADOW_TREE_MAX_WIDTH as usize {
                return Err(());
            }
            let delta = i32::try_from(self.parse_i64()?).map_err(|_| ())?;
            out[idx] = Some(delta);
            idx += 1;
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => return Err(()),
            }
        }
    }
}

/// Positive-Only zero-dependency flat JSON parser for `POST /v1/shadow/step`.
///
/// Unconditionally stamps `untrusted_ingress = true`, rejects duplicate or unknown keys (including
/// any attempt to inject zone, secret, policy tag, or constraint handle parameters), and rejects
/// malformed or non-UTF-8 payloads fail-closed with [`GatewayError::MalformedRequest`].
///
/// # Errors
/// Returns [`GatewayError::MalformedRequest`] on invalid JSON, unknown/duplicate keys, disallowed
/// control/BiDi scalars, floats, nested objects, or out-of-range members.
pub fn parse_public_step_json(raw: &[u8]) -> Result<CompositeTurnRequest, GatewayError> {
    parse_public_step_json_inner(raw).map_err(|()| GatewayError::MalformedRequest)
}

fn parse_public_step_json_inner(raw: &[u8]) -> Result<CompositeTurnRequest, ()> {
    if raw.is_empty() || raw.contains(&0) {
        return Err(());
    }
    let src = core::str::from_utf8(raw).map_err(|_| ())?;
    let mut cur = FlatJsonCursor::new(src);
    cur.expect_byte(b'{')?;
    cur.skip_ws();

    let mut req = CompositeTurnRequest {
        untrusted_ingress: true,
        ..CompositeTurnRequest::default()
    };
    if cur.peek() == Some(b'}') {
        cur.pos += 1;
        cur.skip_ws();
        return if cur.pos == raw.len() {
            Ok(req)
        } else {
            Err(())
        };
    }

    let mut seen_keys: u32 = 0;
    let mut key_count = 0usize;
    let mut ext_delta: Option<i32> = None;
    let mut ext_conf: Option<u8> = None;
    let mut branch_ext_deltas: Option<[Option<i32>; 4]> = None;

    loop {
        if key_count >= MAX_STEP_JSON_KEYS {
            return Err(());
        }
        let key = cur.parse_string(64)?;
        cur.expect_byte(b':')?;
        key_count += 1;

        let bit: u32 = match key.as_str() {
            "ablation_stage" => {
                cur.skip_ws();
                let stage = if cur.peek() == Some(b'"') {
                    let s = cur.parse_string(32)?;
                    ShadowAblationStage::from_ascii_label(&s).ok_or(())?
                } else {
                    let code = u8::try_from(cur.parse_u32()?).map_err(|_| ())?;
                    ShadowAblationStage::from_code(code).ok_or(())?
                };
                req.ablation_stage = Some(stage);
                1 << 0
            }
            "locality_sig" => {
                req.locality_sig = cur.parse_u32()?;
                1 << 1
            }
            "root_base_cost" => {
                req.root_base_cost = cur.parse_u32()?;
                1 << 2
            }
            "conflict_q7" => {
                let v = u8::try_from(cur.parse_u32()?).map_err(|_| ())?;
                if v > 127 {
                    return Err(());
                }
                req.root_conflict_q7 = v;
                1 << 3
            }
            "deficit_q7" => {
                let v = u8::try_from(cur.parse_u32()?).map_err(|_| ())?;
                if v > 128 {
                    return Err(());
                }
                req.root_deficit_q7 = v;
                1 << 4
            }
            "pressure_q15" => {
                let v = u16::try_from(cur.parse_u32()?).map_err(|_| ())?;
                if v > 32_768 {
                    return Err(());
                }
                req.root_pressure_q15 = v;
                1 << 5
            }
            "confidence_q7" => {
                let v = u8::try_from(cur.parse_u32()?).map_err(|_| ())?;
                if v > 128 {
                    return Err(());
                }
                req.root_confidence_q7 = v;
                1 << 6
            }
            "external_delta_cost" => {
                ext_delta = Some(i32::try_from(cur.parse_i64()?).map_err(|_| ())?);
                1 << 7
            }
            "external_confidence_q7" => {
                let v = u8::try_from(cur.parse_u32()?).map_err(|_| ())?;
                if v > 128 {
                    return Err(());
                }
                ext_conf = Some(v);
                1 << 8
            }
            "anchor_fragment" => {
                let s = cur.parse_string(MAX_FRAGMENT_BYTES)?;
                req.anchor_fragment =
                    Some(UndirectedFragment::parse_bytes(s.as_bytes()).map_err(|_| ())?);
                1 << 9
            }
            "pull_fragment" => {
                let s = cur.parse_string(MAX_FRAGMENT_BYTES)?;
                req.pull_fragment =
                    Some(UndirectedFragment::parse_bytes(s.as_bytes()).map_err(|_| ())?);
                1 << 10
            }
            "deny_fragment" => {
                let s = cur.parse_string(MAX_FRAGMENT_BYTES)?;
                req.deny_fragment =
                    Some(UndirectedFragment::parse_bytes(s.as_bytes()).map_err(|_| ())?);
                1 << 11
            }
            "branch_costs" => {
                req.depth1_branches = cur.parse_cost_array()?;
                1 << 12
            }
            "depth2_costs" => {
                req.depth2_branches = cur.parse_cost_array()?;
                1 << 13
            }
            "branch_external_deltas" => {
                branch_ext_deltas = Some(cur.parse_i32_array()?);
                1 << 16
            }
            "commit_runtime" => {
                req.commit_runtime = cur.parse_bool()?;
                1 << 14
            }
            "now_unix_sec" => {
                req.now_unix_sec = cur.parse_u64()?;
                1 << 15
            }
            // Positive-Only whitelist: any unknown or zone/secret/constraint key fails closed.
            _ => return Err(()),
        };

        if (seen_keys & bit) != 0 {
            return Err(());
        }
        seen_keys |= bit;

        cur.skip_ws();
        match cur.peek() {
            Some(b',') => {
                cur.pos += 1;
            }
            Some(b'}') => {
                cur.pos += 1;
                break;
            }
            _ => return Err(()),
        }
    }

    cur.skip_ws();
    if cur.pos != raw.len() {
        return Err(());
    }

    let default_conf = ext_conf.unwrap_or(128);
    if let Some(delta) = ext_delta {
        req.root_external_score = ExternalScoreSlot {
            delta_cost: delta,
            confidence_q7: default_conf,
            signal_tag: 1,
        };
    } else if let Some(conf) = ext_conf {
        req.root_external_score = ExternalScoreSlot {
            delta_cost: 0,
            confidence_q7: conf,
            signal_tag: 0,
        };
    }
    if let Some(deltas) = branch_ext_deltas {
        for (slot, delta_opt) in deltas.iter().enumerate() {
            if let Some(delta) = *delta_opt {
                let Some(branch) = &mut req.depth1_branches[slot] else {
                    return Err(());
                };
                branch.external_score = ExternalScoreSlot {
                    delta_cost: delta,
                    confidence_q7: default_conf,
                    signal_tag: (slot as u16) + 1,
                };
            }
        }
    }

    Ok(req)
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ShadowHandlerConfig>();
    assert_send_sync::<ShadowGatewayHandler>();
};
