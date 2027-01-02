// name: adapters/llm/src/http.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-external-dependency HTTP/1.1 (`Connection: close`) + Chunked + SSE framing engine over
//! generic `std::io::Read` / `std::io::Write` (`0 std::net`, `0 std::fs`, `0 unsafe`, WASM).
//!
//! Enforces strict fail-closed wire hygiene:
//! - Always sends `Connection: close` (zero Keep-Alive socket reuse),
//! - Rejects `3xx` redirects immediately (zero automatic redirects),
//! - Rejects `Content-Length` + `Transfer-Encoding` smuggling, duplicate `Content-Length`, and
//!   header CRLF / `\0` injection,
//! - Enforces hard size limits on headers (`16 KiB`), SSE lines (`64 KiB`), and total body bytes,
//! - Decodes UTF-8 incrementally across arbitrary 1-byte or chunked split boundaries,
//! - Requires a terminal `finish_reason` or `data: [DONE]` sentinel unless early-aborted by the
//!   stream-arbiter downward interpreter (EOF without termination returns
//!   [`HttpError::IncompleteStream`]),
//! - Overwrites temporary response-reading byte/text buffers with zeroes on [`Drop`] via safe Rust
//!   (`fill(0)` + `core::hint::black_box`, `0 unsafe`) on both normal completion and early `?` error
//!   returns.

use std::io::{Read, Write};

use liminika_liminal::ScrubBytesGuard;

use crate::confinement::{extend_vec_scrubbing, scrub_vec_capacity};
use crate::json_stream::{TokenEvent, parse_sse_json_event};
use crate::wire::{ConfinedOutboundBearerToken, encode_http_post_frame};
use crate::wire_error::{HttpError, LoopbackTarget, WireDialect, WireProtocolError};

/// Hard ceiling for incoming HTTP response header blocks (`16 KiB`).
pub const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;

/// Hard ceiling for a single incoming SSE line (`64 KiB`).
pub const MAX_SSE_LINE_BYTES: usize = 64 * 1024;

/// Hard ceiling for a single incoming chunk-size / chunk-extension line (`1 KiB`).
pub const MAX_CHUNK_LINE_BYTES: usize = 1024;

/// Default ceiling for cumulative HTTP response body bytes (`4 MiB`).
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Hard stack-bounded prefix probe length for classifying HTTP `400` / `413` context-overflow
/// errors (`<= 1 KiB`, zero heap allocation, full drop-scrubbed via `ScrubBytesGuard`).
const MAX_ERROR_BODY_PROBE_BYTES: usize = 1024;

/// Control directive returned by the streaming consumer callback after inspecting each [`TokenEvent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamControl {
    /// Continue reading subsequent SSE chunks.
    Continue,
    /// Abort streaming immediately so the transport layer drops the socket (`Connection: close`).
    AbortEarly,
}

/// Summary of a completed or intentionally early-aborted HTTP/SSE stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamCompletionSummary {
    /// HTTP 2xx status code received from the server.
    pub status: u16,
    /// Total decoded SSE JSON events delivered to the callback.
    pub events_emitted: u32,
    /// Total response body bytes consumed from the wire.
    pub body_bytes: usize,
    /// `true` when the consumer requested [`StreamControl::AbortEarly`].
    pub aborted_early: bool,
    /// `true` when the server delivered a terminal `finish_reason` or `data: [DONE]`.
    pub saw_terminal_marker: bool,
    /// Server-reported non-negative KV `id_slot` when consistent across all chunks reporting it.
    pub observed_id_slot: Option<u32>,
    /// `false` if any chunk reported a negative/invalid `id_slot` or conflicting `id_slot` values.
    pub id_slot_consistent: bool,
}

/// Safe-Rust RAII guard scrubbing a heap `Vec<u8>` buffer to zero on [`Drop`] (`0 unsafe`).
struct ScrubBytes(Vec<u8>);

impl ScrubBytes {
    #[inline]
    fn with_capacity(cap: usize) -> Self {
        Self(Vec::with_capacity(cap))
    }

    #[inline]
    fn from_vec(buf: Vec<u8>) -> Self {
        Self(buf)
    }

    fn push_byte_scrubbing(&mut self, byte: u8) {
        if self.0.len() == self.0.capacity() {
            let next_cap = self.0.capacity().saturating_mul(2).max(64);
            let mut grown = Vec::with_capacity(next_cap);
            grown.extend_from_slice(&self.0);
            grown.push(byte);
            let mut old = core::mem::replace(&mut self.0, grown);
            scrub_vec_capacity(&mut old);
        } else {
            self.0.push(byte);
        }
    }

    fn extend_scrubbing(&mut self, slice: &[u8]) {
        if self.0.len().saturating_add(slice.len()) > self.0.capacity() {
            let next_cap = self
                .0
                .capacity()
                .saturating_mul(2)
                .max(self.0.len().saturating_add(slice.len()));
            let mut grown = Vec::with_capacity(next_cap);
            grown.extend_from_slice(&self.0);
            grown.extend_from_slice(slice);
            let mut old = core::mem::replace(&mut self.0, grown);
            scrub_vec_capacity(&mut old);
        } else {
            self.0.extend_from_slice(slice);
        }
    }

    #[inline]
    fn scrub_and_clear(&mut self) {
        scrub_vec_capacity(&mut self.0);
    }
}

impl Drop for ScrubBytes {
    fn drop(&mut self) {
        self.scrub_and_clear();
    }
}

fn read_retry_eintr<R: Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<usize> {
    loop {
        match reader.read(buf) {
            Ok(n) if n > buf.len() => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "reader returned byte count exceeding buffer length",
                ));
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

#[inline]
fn observe_stream_id_slot(
    summary: &mut StreamCompletionSummary,
    saw_unassigned_slot: &mut bool,
    raw_slot: Option<i64>,
) {
    let Some(slot) = raw_slot else {
        return;
    };
    if slot == -1 {
        *saw_unassigned_slot = true;
        // Real llama-server may emit `"id_slot": -1` on intermediate chunks before slot
        // assignment settles; preserve `id_slot_consistent` unless a non-negative slot was
        // already established and later regressed to `-1`.
        if summary.observed_id_slot.is_some() {
            summary.id_slot_consistent = false;
            summary.observed_id_slot = None;
        }
        return;
    }
    let Ok(slot_u32) = u32::try_from(slot) else {
        summary.id_slot_consistent = false;
        summary.observed_id_slot = None;
        return;
    };
    if !summary.id_slot_consistent {
        return;
    }
    match summary.observed_id_slot {
        None => summary.observed_id_slot = Some(slot_u32),
        Some(prev) if prev == slot_u32 => {}
        Some(_) => {
            summary.id_slot_consistent = false;
            summary.observed_id_slot = None;
        }
    }
}

#[inline]
fn finalize_stream_id_slot(summary: &mut StreamCompletionSummary, saw_unassigned_slot: bool) {
    if saw_unassigned_slot && summary.observed_id_slot.is_none() {
        summary.id_slot_consistent = false;
    }
}

/// Writes an HTTP/1.1 `POST` request with mandatory `Connection: close`, strict header injection
/// checks, and optional drop-scrubbed `Authorization: Bearer <token>` framing.
pub fn write_http_post_request_with_auth<W: Write>(
    writer: &mut W,
    target: LoopbackTarget,
    path: &str,
    content_type: &str,
    auth: Option<&ConfinedOutboundBearerToken>,
    body: &[u8],
) -> Result<(), WireProtocolError> {
    let frame = encode_http_post_frame(target, path, content_type, auth, body)?;
    let res = frame.write_all_to(writer);
    drop(frame);
    res?;
    Ok(())
}

/// Writes an HTTP/1.1 `POST` control request with empty body and optional bearer authentication
/// (e.g., `/slots/{id}?action=erase`).
pub fn write_http_post_empty_with_auth<W: Write>(
    writer: &mut W,
    target: LoopbackTarget,
    path: &str,
    auth: Option<&ConfinedOutboundBearerToken>,
) -> Result<(), WireProtocolError> {
    write_http_post_request_with_auth(writer, target, path, "application/json", auth, &[])
}

/// Reads and validates the HTTP response status, headers, and bounded control body (empty or JSON,
/// `Content-Length` or `Transfer-Encoding: chunked`) for control requests such as
/// `/slots/{id}?action=erase`, rejecting framing smuggling, header DoS, truncated/corrupt framing,
/// and `3xx` redirects fail-closed.
pub fn read_http_control_status<R: Read>(reader: &mut R) -> Result<u16, WireProtocolError> {
    let (head, remainder) = read_response_head(reader)?;
    if (300..=399).contains(&head.status) {
        return Err(WireProtocolError::Http(HttpError::RedirectRejected {
            status: head.status,
        }));
    }
    if (200..=299).contains(&head.status) && head.status != 204 {
        let mut body_reader =
            BodyStreamReader::new(reader, remainder, head.framing, MAX_HTTP_HEADER_BYTES);
        let mut collected = ScrubBytes::with_capacity(128);
        let mut chunk = ScrubBytesGuard::<512>::zeroed();
        loop {
            let n = body_reader.read_decoded_chunk(chunk.as_mut_array())?;
            if n == 0 {
                break;
            }
            extend_vec_scrubbing(&mut collected.0, &chunk.as_slice()[..n]);
        }
        if !collected.0.is_empty() && core::str::from_utf8(&collected.0).is_err() {
            return Err(WireProtocolError::Http(HttpError::InvalidUtf8));
        }
    }
    Ok(head.status)
}

/// Streams and decodes an HTTP/1.1 + optional `Transfer-Encoding: chunked` + SSE + zero-DOM JSON
/// response over any [`Read`] source.
pub fn stream_http_sse<R: Read, E, F>(
    reader: &mut R,
    dialect: WireDialect,
    max_response_bytes: usize,
    mut on_event: F,
) -> Result<StreamCompletionSummary, E>
where
    E: From<WireProtocolError>,
    F: FnMut(TokenEvent) -> Result<StreamControl, E>,
{
    let (head, initial_body) = read_response_head(reader).map_err(E::from)?;
    if (300..=399).contains(&head.status) {
        return Err(E::from(WireProtocolError::Http(
            HttpError::RedirectRejected {
                status: head.status,
            },
        )));
    }
    if !(200..=299).contains(&head.status) {
        if matches!(head.status, 400 | 413)
            && probe_context_overflow_error_body(reader, &initial_body.0, head.framing)
        {
            return Err(E::from(WireProtocolError::Http(
                HttpError::ContextOverflow {
                    status: head.status,
                },
            )));
        }
        return Err(E::from(WireProtocolError::Http(HttpError::HttpStatus {
            status: head.status,
        })));
    }

    let mut body_reader =
        BodyStreamReader::new(reader, initial_body, head.framing, max_response_bytes);
    let mut sse = SseDecoder::new(dialect);
    let mut summary = StreamCompletionSummary {
        status: head.status,
        events_emitted: 0,
        body_bytes: 0,
        aborted_early: false,
        saw_terminal_marker: false,
        observed_id_slot: None,
        id_slot_consistent: true,
    };

    let close_delimited = head.framing == BodyFraming::CloseDelimited;
    let mut stop_close_delimited = false;
    let mut saw_unassigned_slot = false;
    let mut raw_buf = ScrubBytesGuard::<1024>::zeroed();
    loop {
        let n = body_reader
            .read_decoded_chunk(raw_buf.as_mut_array())
            .map_err(E::from)?;
        if n == 0 {
            break;
        }
        summary.body_bytes = body_reader.total_body_bytes();
        let control = sse.push_bytes(&raw_buf.as_slice()[..n], &mut |ev| {
            let is_done = ev.is_done_marker;
            let has_finish = ev.finish_reason.is_some();
            if has_finish || is_done {
                summary.saw_terminal_marker = true;
            }
            if close_delimited
                && (is_done || (dialect == WireDialect::NativeCompletion && has_finish))
            {
                stop_close_delimited = true;
            }
            observe_stream_id_slot(&mut summary, &mut saw_unassigned_slot, ev.id_slot);
            summary.events_emitted = summary.events_emitted.saturating_add(1);
            on_event(ev)
        })?;
        if control == StreamControl::AbortEarly {
            summary.aborted_early = true;
            finalize_stream_id_slot(&mut summary, saw_unassigned_slot);
            return Ok(summary);
        }
        if stop_close_delimited {
            finalize_stream_id_slot(&mut summary, saw_unassigned_slot);
            return Ok(summary);
        }
    }

    let final_control = sse.finish(&mut |ev| {
        if ev.finish_reason.is_some() || ev.is_done_marker {
            summary.saw_terminal_marker = true;
        }
        observe_stream_id_slot(&mut summary, &mut saw_unassigned_slot, ev.id_slot);
        summary.events_emitted = summary.events_emitted.saturating_add(1);
        on_event(ev)
    })?;
    if final_control == StreamControl::AbortEarly {
        summary.aborted_early = true;
        finalize_stream_id_slot(&mut summary, saw_unassigned_slot);
        return Ok(summary);
    }

    if !summary.saw_terminal_marker {
        return Err(E::from(WireProtocolError::Http(
            HttpError::IncompleteStream,
        )));
    }
    finalize_stream_id_slot(&mut summary, saw_unassigned_slot);
    Ok(summary)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyFraming {
    Chunked,
    ContentLength(usize),
    CloseDelimited,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedHead {
    status: u16,
    framing: BodyFraming,
}

fn read_response_head<R: Read>(
    reader: &mut R,
) -> Result<(ParsedHead, ScrubBytes), WireProtocolError> {
    let mut buf = ScrubBytes::with_capacity(512);
    let mut chunk = ScrubBytesGuard::<512>::zeroed();
    let header_end = loop {
        if let Some(pos) = find_header_end(&buf.0) {
            break pos;
        }
        if buf.0.len() > MAX_HTTP_HEADER_BYTES {
            return Err(WireProtocolError::Http(HttpError::HeaderTooLarge {
                bytes: buf.0.len(),
            }));
        }
        let n = read_retry_eintr(reader, chunk.as_mut_array())?;
        if n == 0 {
            return Err(WireProtocolError::Http(HttpError::MalformedHeader {
                offset: buf.0.len(),
            }));
        }
        buf.extend_scrubbing(&chunk.as_slice()[..n]);
        if buf.0.len() > MAX_HTTP_HEADER_BYTES && find_header_end(&buf.0).is_none() {
            return Err(WireProtocolError::Http(HttpError::HeaderTooLarge {
                bytes: buf.0.len(),
            }));
        }
    };

    if header_end > MAX_HTTP_HEADER_BYTES {
        return Err(WireProtocolError::Http(HttpError::HeaderTooLarge {
            bytes: header_end,
        }));
    }

    let head_bytes = &buf.0[..header_end];
    let remainder = ScrubBytes::from_vec(buf.0[header_end + 4..].to_vec());
    if head_bytes.contains(&0) {
        return Err(WireProtocolError::Http(HttpError::HeaderInjection));
    }
    let head_str = core::str::from_utf8(head_bytes)
        .map_err(|_| WireProtocolError::Http(HttpError::InvalidUtf8))?;

    let mut lines = head_str.split("\r\n");
    let Some(status_line) = lines.next() else {
        return Err(WireProtocolError::Http(HttpError::MalformedHeader {
            offset: 0,
        }));
    };
    let status = parse_status_line(status_line)?;

    let mut content_length: Option<usize> = None;
    let mut has_chunked = false;
    let mut offset = status_line.len() + 2;

    for line in lines {
        if line.is_empty() {
            offset += 2;
            continue;
        }
        if line.contains('\r') || line.contains('\n') {
            return Err(WireProtocolError::Http(HttpError::HeaderInjection));
        }
        let Some((raw_name, raw_val)) = line.split_once(':') else {
            return Err(WireProtocolError::Http(HttpError::MalformedHeader {
                offset,
            }));
        };
        if raw_name.is_empty() || raw_name.bytes().any(|b| b <= 0x20 || b >= 0x7F) {
            return Err(WireProtocolError::Http(HttpError::MalformedHeader {
                offset,
            }));
        }
        let name = raw_name;
        let val = raw_val.trim();
        if name.eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                return Err(WireProtocolError::Http(HttpError::SmugglingRejected));
            }
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(WireProtocolError::Http(HttpError::MalformedHeader {
                    offset,
                }));
            }
            let parsed = val
                .parse::<usize>()
                .map_err(|_| WireProtocolError::Http(HttpError::MalformedHeader { offset }))?;
            content_length = Some(parsed);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            if has_chunked {
                return Err(WireProtocolError::Http(HttpError::SmugglingRejected));
            }
            if val.eq_ignore_ascii_case("chunked") {
                has_chunked = true;
            } else {
                return Err(WireProtocolError::Http(HttpError::MalformedHeader {
                    offset,
                }));
            }
        }
        offset += line.len() + 2;
    }

    if has_chunked && content_length.is_some() {
        return Err(WireProtocolError::Http(HttpError::SmugglingRejected));
    }

    let framing = if has_chunked {
        BodyFraming::Chunked
    } else if let Some(len) = content_length {
        BodyFraming::ContentLength(len)
    } else {
        BodyFraming::CloseDelimited
    };

    Ok((ParsedHead { status, framing }, remainder))
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn parse_status_line(line: &str) -> Result<u16, WireProtocolError> {
    let rest = line
        .strip_prefix("HTTP/1.1 ")
        .or_else(|| line.strip_prefix("HTTP/1.0 "))
        .ok_or(WireProtocolError::Http(HttpError::MalformedHeader {
            offset: 0,
        }))?;
    if rest.len() < 3 {
        return Err(WireProtocolError::Http(HttpError::MalformedHeader {
            offset: 9,
        }));
    }
    let code_str = &rest[..3];
    if !code_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(WireProtocolError::Http(HttpError::MalformedHeader {
            offset: 9,
        }));
    }
    if rest.len() > 3 && !rest.as_bytes()[3].is_ascii_whitespace() {
        return Err(WireProtocolError::Http(HttpError::MalformedHeader {
            offset: 12,
        }));
    }
    code_str
        .parse::<u16>()
        .map_err(|_| WireProtocolError::Http(HttpError::MalformedHeader { offset: 9 }))
}

struct PrefixedReader<'a, R: Read> {
    inner: &'a mut R,
    prefix: ScrubBytes,
    prefix_pos: usize,
    read_buf: ScrubBytesGuard<1024>,
    buf_pos: usize,
    buf_len: usize,
}

impl<'a, R: Read> PrefixedReader<'a, R> {
    fn new(inner: &'a mut R, prefix: ScrubBytes) -> Self {
        Self {
            inner,
            prefix,
            prefix_pos: 0,
            read_buf: ScrubBytesGuard::<1024>::zeroed(),
            buf_pos: 0,
            buf_len: 0,
        }
    }

    fn read_raw(&mut self, out: &mut [u8]) -> Result<usize, WireProtocolError> {
        if self.prefix_pos < self.prefix.0.len() {
            let avail = self.prefix.0.len() - self.prefix_pos;
            let n = avail.min(out.len());
            out[..n].copy_from_slice(&self.prefix.0[self.prefix_pos..self.prefix_pos + n]);
            self.prefix_pos += n;
            return Ok(n);
        }
        if self.buf_pos < self.buf_len {
            let avail = self.buf_len - self.buf_pos;
            let n = avail.min(out.len());
            out[..n].copy_from_slice(&self.read_buf.as_slice()[self.buf_pos..self.buf_pos + n]);
            self.buf_pos += n;
            return Ok(n);
        }
        if out.len() >= self.read_buf.as_slice().len() {
            return Ok(read_retry_eintr(self.inner, out)?);
        }
        let n = read_retry_eintr(self.inner, self.read_buf.as_mut_array())?;
        if n == 0 {
            return Ok(0);
        }
        let take = n.min(out.len());
        out[..take].copy_from_slice(&self.read_buf.as_slice()[..take]);
        self.buf_pos = take;
        self.buf_len = n;
        Ok(take)
    }

    fn read_byte(&mut self) -> Result<Option<u8>, WireProtocolError> {
        if self.prefix_pos < self.prefix.0.len() {
            let b = self.prefix.0[self.prefix_pos];
            self.prefix_pos += 1;
            return Ok(Some(b));
        }
        if self.buf_pos < self.buf_len {
            let b = self.read_buf.as_slice()[self.buf_pos];
            self.buf_pos += 1;
            return Ok(Some(b));
        }
        let n = read_retry_eintr(self.inner, self.read_buf.as_mut_array())?;
        if n == 0 {
            return Ok(None);
        }
        self.buf_pos = 1;
        self.buf_len = n;
        Ok(Some(self.read_buf.as_slice()[0]))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkPhase {
    ReadSize,
    ReadData(usize),
    ReadDataCrlf,
    Done,
}

struct BodyStreamReader<'a, R: Read> {
    raw: PrefixedReader<'a, R>,
    framing: BodyFraming,
    remaining_cl: usize,
    chunk_phase: ChunkPhase,
    chunk_line_buf: ScrubBytes,
    total_body_bytes: usize,
    total_framing_bytes: usize,
    max_response_bytes: usize,
    raw_offset: usize,
}

impl<'a, R: Read> BodyStreamReader<'a, R> {
    fn new(
        inner: &'a mut R,
        initial: ScrubBytes,
        framing: BodyFraming,
        max_response_bytes: usize,
    ) -> Self {
        let remaining_cl = match framing {
            BodyFraming::ContentLength(n) => n,
            _ => 0,
        };
        Self {
            raw: PrefixedReader::new(inner, initial),
            framing,
            remaining_cl,
            chunk_phase: ChunkPhase::ReadSize,
            chunk_line_buf: ScrubBytes::with_capacity(64),
            total_body_bytes: 0,
            total_framing_bytes: 0,
            max_response_bytes,
            raw_offset: 0,
        }
    }

    #[inline]
    fn total_body_bytes(&self) -> usize {
        self.total_body_bytes
    }

    fn account_body_bytes(&mut self, n: usize) -> Result<(), WireProtocolError> {
        self.total_body_bytes = self.total_body_bytes.saturating_add(n);
        if self.total_body_bytes > self.max_response_bytes {
            return Err(WireProtocolError::Http(HttpError::ResponseTooLarge {
                bytes: self.total_body_bytes,
            }));
        }
        Ok(())
    }

    fn account_framing_bytes(&mut self, n: usize) -> Result<(), WireProtocolError> {
        self.total_framing_bytes = self.total_framing_bytes.saturating_add(n);
        let framing_cap = MAX_HTTP_HEADER_BYTES.max(self.max_response_bytes / 2);
        let wire_cap = self.max_response_bytes.saturating_add(framing_cap);
        let total_wire = self
            .total_body_bytes
            .saturating_add(self.total_framing_bytes);
        if total_wire > wire_cap || self.total_framing_bytes > framing_cap {
            return Err(WireProtocolError::Http(HttpError::ResponseTooLarge {
                bytes: total_wire,
            }));
        }
        Ok(())
    }

    fn read_decoded_chunk(&mut self, out: &mut [u8]) -> Result<usize, WireProtocolError> {
        match self.framing {
            BodyFraming::CloseDelimited => {
                let n = self.raw.read_raw(out)?;
                self.raw_offset = self.raw_offset.saturating_add(n);
                self.account_body_bytes(n)?;
                Ok(n)
            }
            BodyFraming::ContentLength(_) => {
                if self.remaining_cl == 0 {
                    return Ok(0);
                }
                let cap = out.len().min(self.remaining_cl);
                let n = self.raw.read_raw(&mut out[..cap])?;
                if n == 0 {
                    return Err(WireProtocolError::Http(HttpError::IncompleteStream));
                }
                self.remaining_cl -= n;
                self.raw_offset = self.raw_offset.saturating_add(n);
                self.account_body_bytes(n)?;
                Ok(n)
            }
            BodyFraming::Chunked => self.read_chunked(out),
        }
    }

    fn read_chunked(&mut self, out: &mut [u8]) -> Result<usize, WireProtocolError> {
        loop {
            match self.chunk_phase {
                ChunkPhase::Done => return Ok(0),
                ChunkPhase::ReadSize => {
                    let size = self.read_chunk_size_line()?;
                    if size == 0 {
                        let mut trailer_bytes = 0usize;
                        loop {
                            let tr_len = self.read_trailer_line_len()?;
                            if tr_len == 0 {
                                break;
                            }
                            trailer_bytes = trailer_bytes.saturating_add(tr_len + 2);
                            if trailer_bytes > MAX_HTTP_HEADER_BYTES {
                                return Err(WireProtocolError::Http(HttpError::HeaderTooLarge {
                                    bytes: trailer_bytes,
                                }));
                            }
                        }
                        self.chunk_phase = ChunkPhase::Done;
                        return Ok(0);
                    }
                    self.chunk_phase = ChunkPhase::ReadData(size);
                }
                ChunkPhase::ReadData(rem) => {
                    let cap = out.len().min(rem);
                    let n = self.raw.read_raw(&mut out[..cap])?;
                    if n == 0 {
                        return Err(WireProtocolError::Http(HttpError::IncompleteStream));
                    }
                    self.raw_offset = self.raw_offset.saturating_add(n);
                    self.account_body_bytes(n)?;
                    let left = rem - n;
                    self.chunk_phase = if left == 0 {
                        ChunkPhase::ReadDataCrlf
                    } else {
                        ChunkPhase::ReadData(left)
                    };
                    return Ok(n);
                }
                ChunkPhase::ReadDataCrlf => {
                    let b1 = self.raw.read_byte()?;
                    let b2 = self.raw.read_byte()?;
                    if b1 != Some(b'\r') || b2 != Some(b'\n') {
                        return Err(WireProtocolError::Http(HttpError::InvalidChunkedEncoding {
                            offset: self.raw_offset,
                        }));
                    }
                    self.raw_offset = self.raw_offset.saturating_add(2);
                    self.account_framing_bytes(2)?;
                    self.chunk_phase = ChunkPhase::ReadSize;
                }
            }
        }
    }

    fn fill_crlf_line(&mut self, max_len: usize) -> Result<(), WireProtocolError> {
        self.chunk_line_buf.scrub_and_clear();
        loop {
            let Some(b) = self.raw.read_byte()? else {
                return Err(WireProtocolError::Http(HttpError::InvalidChunkedEncoding {
                    offset: self.raw_offset,
                }));
            };
            self.raw_offset = self.raw_offset.saturating_add(1);
            self.account_framing_bytes(1)?;
            if b == b'\n' {
                if self.chunk_line_buf.0.last() != Some(&b'\r') {
                    return Err(WireProtocolError::Http(HttpError::InvalidChunkedEncoding {
                        offset: self.raw_offset,
                    }));
                }
                self.chunk_line_buf.0.pop();
                break;
            }
            self.chunk_line_buf.push_byte_scrubbing(b);
            if self.chunk_line_buf.0.len() > max_len {
                return Err(WireProtocolError::Http(HttpError::InvalidChunkedEncoding {
                    offset: self.raw_offset,
                }));
            }
        }
        if core::str::from_utf8(&self.chunk_line_buf.0).is_err() {
            return Err(WireProtocolError::Http(HttpError::InvalidUtf8));
        }
        Ok(())
    }

    fn read_chunk_size_line(&mut self) -> Result<usize, WireProtocolError> {
        self.fill_crlf_line(MAX_CHUNK_LINE_BYTES)?;
        let line = core::str::from_utf8(&self.chunk_line_buf.0)
            .map_err(|_| WireProtocolError::Http(HttpError::InvalidUtf8))?;
        let size_part = line.split(';').next().unwrap_or("").trim();
        let parsed = if size_part.is_empty()
            || size_part.len() > 16
            || !size_part.bytes().all(|b| b.is_ascii_hexdigit())
        {
            Err(WireProtocolError::Http(HttpError::InvalidChunkedEncoding {
                offset: self.raw_offset,
            }))
        } else {
            usize::from_str_radix(size_part, 16).map_err(|_| {
                WireProtocolError::Http(HttpError::InvalidChunkedEncoding {
                    offset: self.raw_offset,
                })
            })
        };
        self.chunk_line_buf.scrub_and_clear();
        parsed
    }

    fn read_trailer_line_len(&mut self) -> Result<usize, WireProtocolError> {
        self.fill_crlf_line(MAX_HTTP_HEADER_BYTES)?;
        let len = self.chunk_line_buf.0.len();
        self.chunk_line_buf.scrub_and_clear();
        Ok(len)
    }
}

struct SseDecoder {
    dialect: WireDialect,
    line_buf: ScrubBytes,
    data_buf: ScrubBytes,
    has_data: bool,
    pending_cr: bool,
    at_stream_start: bool,
}

impl SseDecoder {
    fn new(dialect: WireDialect) -> Self {
        Self {
            dialect,
            line_buf: ScrubBytes::with_capacity(256),
            data_buf: ScrubBytes::with_capacity(256),
            has_data: false,
            pending_cr: false,
            at_stream_start: true,
        }
    }

    fn push_bytes<E, F>(&mut self, bytes: &[u8], on_event: &mut F) -> Result<StreamControl, E>
    where
        E: From<WireProtocolError>,
        F: FnMut(TokenEvent) -> Result<StreamControl, E>,
    {
        for &b in bytes {
            if self.pending_cr {
                self.pending_cr = false;
                if b == b'\n' {
                    continue;
                }
            }
            if b == b'\r' {
                self.pending_cr = true;
                let ctrl = self.process_complete_line(on_event)?;
                self.line_buf.scrub_and_clear();
                if ctrl == StreamControl::AbortEarly {
                    return Ok(StreamControl::AbortEarly);
                }
            } else if b == b'\n' {
                let ctrl = self.process_complete_line(on_event)?;
                self.line_buf.scrub_and_clear();
                if ctrl == StreamControl::AbortEarly {
                    return Ok(StreamControl::AbortEarly);
                }
            } else {
                if self.line_buf.0.len() >= MAX_SSE_LINE_BYTES {
                    return Err(E::from(WireProtocolError::Http(
                        HttpError::SseLineTooLarge {
                            bytes: self.line_buf.0.len() + 1,
                        },
                    )));
                }
                self.line_buf.push_byte_scrubbing(b);
            }
        }
        Ok(StreamControl::Continue)
    }

    fn finish<E, F>(&mut self, on_event: &mut F) -> Result<StreamControl, E>
    where
        E: From<WireProtocolError>,
        F: FnMut(TokenEvent) -> Result<StreamControl, E>,
    {
        self.pending_cr = false;
        if !self.line_buf.0.is_empty() {
            let ctrl = self.process_complete_line(on_event)?;
            self.line_buf.scrub_and_clear();
            if ctrl == StreamControl::AbortEarly {
                return Ok(StreamControl::AbortEarly);
            }
        }
        self.flush_event(on_event)
    }

    fn process_complete_line<E, F>(&mut self, on_event: &mut F) -> Result<StreamControl, E>
    where
        E: From<WireProtocolError>,
        F: FnMut(TokenEvent) -> Result<StreamControl, E>,
    {
        if self.line_buf.0.is_empty() {
            self.at_stream_start = false;
            return self.flush_event(on_event);
        }
        let raw_line_str = core::str::from_utf8(&self.line_buf.0)
            .map_err(|_| E::from(WireProtocolError::Http(HttpError::InvalidUtf8)))?;
        let line_str = if self.at_stream_start {
            self.at_stream_start = false;
            raw_line_str
                .strip_prefix('\u{FEFF}')
                .unwrap_or(raw_line_str)
        } else {
            raw_line_str
        };
        if line_str.starts_with(':') {
            return Ok(StreamControl::Continue);
        }
        if let Some(rest) = line_str.strip_prefix("data:") {
            let payload = rest.strip_prefix(' ').unwrap_or(rest);
            let added = payload.len().saturating_add(usize::from(self.has_data));
            let next_len = self.data_buf.0.len().saturating_add(added);
            if next_len > MAX_SSE_LINE_BYTES {
                return Err(E::from(WireProtocolError::Http(
                    HttpError::SseLineTooLarge { bytes: next_len },
                )));
            }
            if self.has_data {
                self.data_buf.push_byte_scrubbing(b'\n');
            }
            self.data_buf.extend_scrubbing(payload.as_bytes());
            self.has_data = true;
        }
        Ok(StreamControl::Continue)
    }

    fn flush_event<E, F>(&mut self, on_event: &mut F) -> Result<StreamControl, E>
    where
        E: From<WireProtocolError>,
        F: FnMut(TokenEvent) -> Result<StreamControl, E>,
    {
        if !self.has_data {
            return Ok(StreamControl::Continue);
        }
        self.has_data = false;
        let parsed = {
            let payload_str = core::str::from_utf8(&self.data_buf.0)
                .map_err(|_| E::from(WireProtocolError::Http(HttpError::InvalidUtf8)))?;
            let trimmed = payload_str.trim();
            if trimmed == "[DONE]" {
                let mut done_ev = TokenEvent::default();
                done_ev.is_done_marker = true;
                Ok(done_ev)
            } else {
                parse_sse_json_event(self.dialect, trimmed.as_bytes())
                    .map_err(|e| E::from(WireProtocolError::from(e)))
            }
        };
        self.data_buf.scrub_and_clear();
        on_event(parsed?)
    }
}

fn contains_ascii_ignore_case(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|win| win.eq_ignore_ascii_case(needle))
}

fn contains_context_overflow_marker(bytes: &[u8]) -> bool {
    contains_ascii_ignore_case(bytes, b"exceed_context_size_error")
        || contains_ascii_ignore_case(bytes, b"exceeds the available context size")
}

struct StackErrorProbeReader<'a, R: Read> {
    reader: &'a mut R,
    initial: &'a [u8],
    initial_pos: usize,
}

impl<'a, R: Read> StackErrorProbeReader<'a, R> {
    fn new(reader: &'a mut R, initial: &'a [u8]) -> Self {
        Self {
            reader,
            initial,
            initial_pos: 0,
        }
    }

    fn read_some(&mut self, out: &mut [u8]) -> Option<usize> {
        if self.initial_pos < self.initial.len() {
            let avail = self.initial.len() - self.initial_pos;
            let take = avail.min(out.len());
            out[..take].copy_from_slice(&self.initial[self.initial_pos..self.initial_pos + take]);
            self.initial_pos += take;
            return Some(take);
        }
        read_retry_eintr(self.reader, out).ok()
    }

    fn read_byte(&mut self) -> Option<u8> {
        let mut b = [0u8; 1];
        match self.read_some(&mut b) {
            Some(1) => Some(b[0]),
            _ => None,
        }
    }
}

/// Bounded zero-heap, drop-scrubbed (`ScrubBytesGuard<1024>`) reader classifying HTTP `400`/`413`
/// context-overflow responses without retaining raw response bytes or hanging on open sockets.
fn probe_context_overflow_error_body<R: Read>(
    reader: &mut R,
    initial_body: &[u8],
    framing: BodyFraming,
) -> bool {
    let mut probe = ScrubBytesGuard::<MAX_ERROR_BODY_PROBE_BYTES>::zeroed();
    let mut src = StackErrorProbeReader::new(reader, initial_body);
    let mut filled = 0usize;

    match framing {
        BodyFraming::ContentLength(cl) => {
            let limit = cl.min(MAX_ERROR_BODY_PROBE_BYTES);
            while filled < limit {
                let Some(n) = src.read_some(&mut probe.as_mut_array()[filled..limit]) else {
                    break;
                };
                if n == 0 {
                    break;
                }
                filled += n;
                if contains_context_overflow_marker(&probe.as_slice()[..filled]) {
                    return true;
                }
            }
        }
        BodyFraming::CloseDelimited => {
            while filled < MAX_ERROR_BODY_PROBE_BYTES {
                let Some(n) =
                    src.read_some(&mut probe.as_mut_array()[filled..MAX_ERROR_BODY_PROBE_BYTES])
                else {
                    break;
                };
                if n == 0 {
                    break;
                }
                filled += n;
                if contains_context_overflow_marker(&probe.as_slice()[..filled]) {
                    return true;
                }
            }
        }
        BodyFraming::Chunked => {
            let mut line = ScrubBytesGuard::<64>::zeroed();
            while filled < MAX_ERROR_BODY_PROBE_BYTES {
                let mut line_len = 0usize;
                loop {
                    let Some(b) = src.read_byte() else {
                        return contains_context_overflow_marker(&probe.as_slice()[..filled]);
                    };
                    if b == b'\n' {
                        if line_len == 0 || line.as_slice()[line_len - 1] != b'\r' {
                            return contains_context_overflow_marker(&probe.as_slice()[..filled]);
                        }
                        line_len -= 1;
                        break;
                    }
                    if line_len >= line.as_slice().len() {
                        return contains_context_overflow_marker(&probe.as_slice()[..filled]);
                    }
                    line.as_mut_array()[line_len] = b;
                    line_len += 1;
                }
                let Ok(line_str) = core::str::from_utf8(&line.as_slice()[..line_len]) else {
                    break;
                };
                let size_part = line_str.split(';').next().unwrap_or("").trim();
                if size_part.is_empty()
                    || size_part.len() > 16
                    || !size_part.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    break;
                }
                let Ok(mut chunk_rem) = usize::from_str_radix(size_part, 16) else {
                    break;
                };
                if chunk_rem == 0 {
                    break;
                }
                while chunk_rem > 0 && filled < MAX_ERROR_BODY_PROBE_BYTES {
                    let want = chunk_rem.min(MAX_ERROR_BODY_PROBE_BYTES - filled);
                    let Some(n) = src.read_some(&mut probe.as_mut_array()[filled..filled + want])
                    else {
                        return contains_context_overflow_marker(&probe.as_slice()[..filled]);
                    };
                    if n == 0 {
                        return contains_context_overflow_marker(&probe.as_slice()[..filled]);
                    }
                    filled += n;
                    chunk_rem -= n;
                    if contains_context_overflow_marker(&probe.as_slice()[..filled]) {
                        return true;
                    }
                }
                if filled >= MAX_ERROR_BODY_PROBE_BYTES {
                    break;
                }
                let cr = src.read_byte();
                let lf = src.read_byte();
                if cr != Some(b'\r') || lf != Some(b'\n') {
                    break;
                }
            }
        }
    }

    contains_context_overflow_marker(&probe.as_slice()[..filled])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_400_and_413_context_overflow_classified_across_framings_without_raw_leak() {
        let body = concat!(
            r#"{"error":{"code":400,"#,
            r#""message":"request (4500 tokens) exceeds the available context size (4096 tokens)","#,
            r#""type":"exceed_context_size_error"}}"#,
        );
        let cl_resp = format!(
            "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let mut cursor = std::io::Cursor::new(cl_resp.as_bytes());
        let err = stream_http_sse::<_, WireProtocolError, _>(
            &mut cursor,
            WireDialect::OpenAiChatCompletions,
            DEFAULT_MAX_RESPONSE_BYTES,
            |_| Ok(StreamControl::Continue),
        )
        .unwrap_err();
        assert_eq!(
            err,
            WireProtocolError::Http(HttpError::ContextOverflow { status: 400 })
        );
        assert!(!format!("{err}").contains("4500"));

        // Chunked HTTP 413 with message-only match split across chunks.
        let p1 = r#"{"error":{"message":"input exceeds the "#;
        let p2 = r#"available context size limit"}}"#;
        let chunked_resp = format!(
            "HTTP/1.1 413 Payload Too Large\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
            p1.len(),
            p1,
            p2.len(),
            p2
        );
        let mut c2 = std::io::Cursor::new(chunked_resp.as_bytes());
        let err2 = stream_http_sse::<_, WireProtocolError, _>(
            &mut c2,
            WireDialect::NativeCompletion,
            DEFAULT_MAX_RESPONSE_BYTES,
            |_| Ok(StreamControl::Continue),
        )
        .unwrap_err();
        assert_eq!(
            err2,
            WireProtocolError::Http(HttpError::ContextOverflow { status: 413 })
        );

        // Generic HTTP 400 without overflow marker stays HttpStatus { status: 400 }.
        let generic =
            "HTTP/1.1 400 Bad Request\r\nContent-Length: 23\r\n\r\n{\"error\":\"bad_request\"}";
        let mut c3 = std::io::Cursor::new(generic.as_bytes());
        let err3 = stream_http_sse::<_, WireProtocolError, _>(
            &mut c3,
            WireDialect::OpenAiChatCompletions,
            DEFAULT_MAX_RESPONSE_BYTES,
            |_| Ok(StreamControl::Continue),
        )
        .unwrap_err();
        assert_eq!(
            err3,
            WireProtocolError::Http(HttpError::HttpStatus { status: 400 })
        );

        // Marker beyond 1 KiB cap is not read (bounded probe) -> falls back to HttpStatus.
        let huge_prefix = "x".repeat(MAX_ERROR_BODY_PROBE_BYTES + 32);
        let huge_body = format!("{huge_prefix}exceed_context_size_error");
        let huge_resp = format!(
            "HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\n\r\n{}",
            huge_body.len(),
            huge_body
        );
        let mut c4 = std::io::Cursor::new(huge_resp.as_bytes());
        let err4 = stream_http_sse::<_, WireProtocolError, _>(
            &mut c4,
            WireDialect::OpenAiChatCompletions,
            DEFAULT_MAX_RESPONSE_BYTES,
            |_| Ok(StreamControl::Continue),
        )
        .unwrap_err();
        assert_eq!(
            err4,
            WireProtocolError::Http(HttpError::HttpStatus { status: 400 })
        );
    }

    #[test]
    fn read_retry_eintr_rejects_byte_count_exceeding_buffer_len_without_panic() {
        struct OversizedCountReader<'a> {
            prefix: &'a [u8],
            pos: usize,
        }
        impl Read for OversizedCountReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.pos < self.prefix.len() {
                    let take = (self.prefix.len() - self.pos).min(buf.len());
                    buf[..take].copy_from_slice(&self.prefix[self.pos..self.pos + take]);
                    self.pos += take;
                    return Ok(take);
                }
                Ok(buf.len().saturating_add(1))
            }
        }

        // 1. Oversized count during response header read fails closed with Io(InvalidData).
        let mut head_bad = OversizedCountReader {
            prefix: b"",
            pos: 0,
        };
        assert_eq!(
            stream_http_sse::<_, WireProtocolError, _>(
                &mut head_bad,
                WireDialect::OpenAiChatCompletions,
                DEFAULT_MAX_RESPONSE_BYTES,
                |_| Ok(StreamControl::Continue),
            ),
            Err(WireProtocolError::Io {
                kind: std::io::ErrorKind::InvalidData,
            })
        );

        // 2. Oversized count during Content-Length body read fails closed without underflow/panic.
        let mut cl_bad = OversizedCountReader {
            prefix: b"HTTP/1.1 200 OK\r\nContent-Length: 32\r\n\r\n",
            pos: 0,
        };
        assert_eq!(
            stream_http_sse::<_, WireProtocolError, _>(
                &mut cl_bad,
                WireDialect::OpenAiChatCompletions,
                DEFAULT_MAX_RESPONSE_BYTES,
                |_| Ok(StreamControl::Continue),
            ),
            Err(WireProtocolError::Io {
                kind: std::io::ErrorKind::InvalidData,
            })
        );

        // 3. Oversized count during Chunked body read fails closed without underflow/panic.
        let mut chunked_bad = OversizedCountReader {
            prefix: b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n10\r\n",
            pos: 0,
        };
        assert_eq!(
            stream_http_sse::<_, WireProtocolError, _>(
                &mut chunked_bad,
                WireDialect::OpenAiChatCompletions,
                DEFAULT_MAX_RESPONSE_BYTES,
                |_| Ok(StreamControl::Continue),
            ),
            Err(WireProtocolError::Io {
                kind: std::io::ErrorKind::InvalidData,
            })
        );

        // 4. Oversized count during HTTP 400 error-body probe returns HttpStatus safely.
        let mut probe_bad = OversizedCountReader {
            prefix: b"HTTP/1.1 400 Bad Request\r\nContent-Length: 64\r\n\r\n",
            pos: 0,
        };
        assert_eq!(
            stream_http_sse::<_, WireProtocolError, _>(
                &mut probe_bad,
                WireDialect::OpenAiChatCompletions,
                DEFAULT_MAX_RESPONSE_BYTES,
                |_| Ok(StreamControl::Continue),
            ),
            Err(WireProtocolError::Http(HttpError::HttpStatus {
                status: 400
            }))
        );
    }
}
