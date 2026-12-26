// name: apps/liminika/kit/src/shadow_board/handler.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Non-LLM `PureShadow` [`GatewayHandler`] (`0` external deps, `0 std::net/fs/time`, `0` LLM
//! deps, `0 unsafe`, WASM-compatible) wiring Step 3's pre-body [`crate::InboundSecurityPolicy`]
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
    GatewayError, GatewayHandler, GatewayRequest, GatewayResponder, HttpMethod, InboundStream,
};
use crate::shadow_board::telemetry_format::format_telemetry_event_ndjson;
use crate::shadow_board::{
    BoardStateSnapshot, CompositeBranchInput, CompositeTurnRequest, ShadowAblationStage,
    ShadowCompositeBoard,
};

/// Canonical health endpoint path for [`PureShadowGatewayHandler`].
pub const PURE_SHADOW_HEALTH_PATH: &str = "/v1/health";

/// Canonical public board state endpoint path for [`PureShadowGatewayHandler`].
pub const PURE_SHADOW_STATE_PATH: &str = "/v1/state";

/// Canonical public `Shadow` step endpoint path for [`PureShadowGatewayHandler`].
pub const PURE_SHADOW_STEP_PATH: &str = "/v1/shadow/step";

/// Canonical finite NDJSON telemetry snapshot path for [`PureShadowGatewayHandler`].
pub const PURE_SHADOW_TELEMETRY_NDJSON_PATH: &str = "/v1/telemetry/ndjson";

/// Canonical finite safe SSE telemetry snapshot path for [`PureShadowGatewayHandler`].
pub const PURE_SHADOW_TELEMETRY_SSE_PATH: &str = "/v1/telemetry/sse";

const MAX_STEP_JSON_KEYS: usize = 24;

/// Configuration governing [`PureShadowGatewayHandler`] finite telemetry snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PureShadowHandlerConfig {
    /// Maximum buffered public telemetry events emitted in one `/v1/telemetry/sse` or
    /// `/v1/telemetry/ndjson` snapshot (`1..=64`).
    pub max_snapshot_events: usize,
}

impl Default for PureShadowHandlerConfig {
    fn default() -> Self {
        Self::conservative()
    }
}

impl PureShadowHandlerConfig {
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

/// Non-LLM `PureShadow` HTTP/1.1 and finite safe SSE [`GatewayHandler`] backed by a
/// [`ShadowCompositeBoard`] (`Send + Sync`, WASM-compatible).
pub struct PureShadowGatewayHandler {
    board: Mutex<ShadowCompositeBoard>,
    config: PureShadowHandlerConfig,
}

impl PureShadowGatewayHandler {
    /// Creates a new handler owning `board` under `config`.
    #[must_use]
    pub fn new(board: ShadowCompositeBoard, config: PureShadowHandlerConfig) -> Self {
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
}

impl GatewayHandler for PureShadowGatewayHandler {
    fn handle<S: InboundStream>(
        &self,
        req: &GatewayRequest<'_>,
        responder: &mut GatewayResponder<'_, S>,
    ) -> Result<(), GatewayError> {
        let _auth_guard = req.auth_guard();
        match req.target() {
            PURE_SHADOW_HEALTH_PATH => match req.method() {
                HttpMethod::Get | HttpMethod::Head => {
                    let snap = self
                        .board_snapshot()
                        .map_err(|_| GatewayError::Io(std::io::ErrorKind::Other))?;
                    let body = format!(
                        concat!(
                            "{{\"ok\":true,\"mode\":\"pure_shadow\",\"ablation_code\":{},",
                            "\"ablation_stage\":\"{}\",\"telemetry_total\":{},",
                            "\"telemetry_buffered\":{},\"runtime_attached\":{}}}"
                        ),
                        snap.ablation_stage.code(),
                        snap.ablation_stage.as_ascii_label(),
                        snap.telemetry_total_recorded,
                        snap.telemetry_buffered,
                        snap.runtime_attached,
                    );
                    responder.send_response(
                        200,
                        "OK",
                        "application/json",
                        &[("X-Gateway-Mode", "pure_shadow")],
                        body.as_bytes(),
                    )
                }
                _ => responder.send_response_and_close(
                    405,
                    "Method Not Allowed",
                    "application/json",
                    &[],
                    br#"{"error":"method_not_allowed"}"#,
                ),
            },
            PURE_SHADOW_STATE_PATH => match req.method() {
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
                    responder.send_response(200, "OK", "application/json", &[], body.as_bytes())
                }
                _ => responder.send_response_and_close(
                    405,
                    "Method Not Allowed",
                    "application/json",
                    &[],
                    br#"{"error":"method_not_allowed"}"#,
                ),
            },
            PURE_SHADOW_STEP_PATH => match req.method() {
                HttpMethod::Post => {
                    let parsed = match parse_public_step_json(req.body()) {
                        Ok(step_req) => step_req,
                        Err(_) => {
                            return responder.send_response_and_close(
                                400,
                                "Bad Request",
                                "application/json",
                                &[],
                                br#"{"error":"invalid_request"}"#,
                            );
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
                            responder.send_response(
                                200,
                                "OK",
                                "application/json",
                                &[],
                                line.as_bytes(),
                            )
                        }
                        Err(KitError::Shadow(ShadowSearchError::MediationUnsatisfiable)) => {
                            responder.send_response_and_close(
                                422,
                                "Unprocessable Entity",
                                "application/json",
                                &[],
                                br#"{"error":"mediation_unsatisfiable"}"#,
                            )
                        }
                        Err(KitError::Shadow(_)) => responder.send_response_and_close(
                            400,
                            "Bad Request",
                            "application/json",
                            &[],
                            br#"{"error":"invalid_shadow_input"}"#,
                        ),
                        Err(_) => responder.send_response_and_close(
                            500,
                            "Internal Server Error",
                            "application/json",
                            &[],
                            br#"{"error":"execution_failed"}"#,
                        ),
                    }
                }
                _ => responder.send_response_and_close(
                    405,
                    "Method Not Allowed",
                    "application/json",
                    &[],
                    br#"{"error":"method_not_allowed"}"#,
                ),
            },
            PURE_SHADOW_TELEMETRY_NDJSON_PATH => match req.method() {
                HttpMethod::Get | HttpMethod::Head => {
                    let (events, _, _) = self.snapshot_events_and_totals()?;
                    let mut out = String::new();
                    for ev in &events {
                        out.push_str(&format_telemetry_event_ndjson(ev));
                        out.push('\n');
                    }
                    responder.send_response(
                        200,
                        "OK",
                        "application/x-ndjson; charset=utf-8",
                        &[],
                        out.as_bytes(),
                    )
                }
                _ => responder.send_response_and_close(
                    405,
                    "Method Not Allowed",
                    "application/json",
                    &[],
                    br#"{"error":"method_not_allowed"}"#,
                ),
            },
            PURE_SHADOW_TELEMETRY_SSE_PATH => match req.method() {
                HttpMethod::Get => {
                    let (events, total_recorded, dropped) = self.snapshot_events_and_totals()?;
                    let mut sse =
                        responder.begin_sse(&[("X-Telemetry-Mode", "finite_snapshot")])?;
                    for ev in &events {
                        let line = format_telemetry_event_ndjson(ev);
                        let id = ev.step_seq.to_string();
                        sse.send_event(Some("shadow_telemetry"), Some(&id), &line)?;
                    }
                    let tail = format!(
                        "{{\"emitted\":{},\"total_recorded\":{},\"dropped\":{}}}",
                        events.len(),
                        total_recorded,
                        dropped,
                    );
                    sse.send_event(Some("snapshot_end"), None, &tail)?;
                    sse.finish()
                }
                _ => responder.send_response_and_close(
                    405,
                    "Method Not Allowed",
                    "application/json",
                    &[],
                    br#"{"error":"method_not_allowed"}"#,
                ),
            },
            _ => responder.send_response_and_close(
                404,
                "Not Found",
                "application/json",
                &[],
                br#"{"error":"not_found"}"#,
            ),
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
    /// invisible, BiDi, BOM, and lone-surrogate rejection to decoded scalars (`AUD-19`).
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
        // AUD-40: Parse unsigned directly so `-0` is rejected uniformly alongside `parse_u64`.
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
/// malformed or non-UTF-8 payloads fail-closed.
fn parse_public_step_json(raw: &[u8]) -> Result<CompositeTurnRequest, ()> {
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
                req.ablation = Some(stage);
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
    assert_send_sync::<PureShadowHandlerConfig>();
    assert_send_sync::<PureShadowGatewayHandler>();
};
