// name: apps/liminika/llama/src/http.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-external-dependency HTTP/1.1 (`Connection: close`) + Chunked + SSE framing engine over
//! generic `std::io::Read` / `std::io::Write` (`0 std::net`, `0 unsafe`).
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
//!   returns. Note on compiler optimization limits: safe Rust without volatile assembly provides
//!   best-effort process-memory scrubbing; OS kernel socket buffers and downstream server memory
//!   remain outside this crate's process memory boundary.

use std::io::{Read, Write};

use liminika_liminal::scrub_bytes_in_place;
use liminika_llm::confinement::{scrub_string_capacity, scrub_vec_capacity};

use crate::error::{HttpError, LlamaClientError};
use crate::json_stream::{TokenEvent, parse_sse_json_event};
use crate::wire::{ConfinedAuthToken, InferenceDialect, encode_http_post_frame};
use liminika_platform_net::LoopbackEndpoint;

/// Hard ceiling for incoming HTTP response header blocks (`16 KiB`).
pub const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;

/// Hard ceiling for a single incoming SSE line (`64 KiB`).
pub const MAX_SSE_LINE_BYTES: usize = 64 * 1024;

/// Hard ceiling for a single incoming chunk-size / chunk-extension line (`1 KiB`).
pub const MAX_CHUNK_LINE_BYTES: usize = 1024;

/// Default ceiling for cumulative HTTP response body bytes (`4 MiB`).
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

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

/// Safe-Rust RAII guard scrubbing a fixed-size stack byte buffer to zero on [`Drop`] (`0 unsafe`).
struct ScrubStack<const N: usize>([u8; N]);

impl<const N: usize> ScrubStack<N> {
    #[inline]
    const fn zeroed() -> Self {
        Self([0u8; N])
    }
}

impl<const N: usize> Drop for ScrubStack<N> {
    fn drop(&mut self) {
        scrub_bytes_in_place(&mut self.0);
    }
}

/// Safe-Rust RAII guard scrubbing an owned UTF-8 `String` to zero on [`Drop`] (`0 unsafe`).
struct ScrubText(String);

impl ScrubText {
    #[inline]
    fn new() -> Self {
        Self(String::new())
    }

    #[inline]
    fn from_string(s: String) -> Self {
        Self(s)
    }

    fn push_str_scrubbing(&mut self, fragment: &str) {
        if self.0.len().saturating_add(fragment.len()) > self.0.capacity() {
            let next_cap = self
                .0
                .capacity()
                .saturating_mul(2)
                .max(self.0.len().saturating_add(fragment.len()));
            let mut grown = String::with_capacity(next_cap);
            grown.push_str(&self.0);
            grown.push_str(fragment);
            let mut old = core::mem::replace(&mut self.0, grown);
            scrub_string_capacity(&mut old);
        } else {
            self.0.push_str(fragment);
        }
    }

    #[inline]
    fn scrub_and_clear(&mut self) {
        scrub_string_capacity(&mut self.0);
    }
}

fn read_retry_eintr<R: Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<usize> {
    loop {
        match reader.read(buf) {
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

impl Drop for ScrubText {
    fn drop(&mut self) {
        self.scrub_and_clear();
    }
}

#[inline]
fn observe_stream_id_slot(summary: &mut StreamCompletionSummary, raw_slot: Option<i64>) {
    let Some(slot) = raw_slot else {
        return;
    };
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

/// Writes an HTTP/1.1 `POST` request with mandatory `Connection: close`, strict header injection
/// checks, and optional drop-scrubbed `Authorization: Bearer <token>` framing.
pub fn write_http_post_request_with_auth<W: Write>(
    writer: &mut W,
    endpoint: LoopbackEndpoint,
    path: &str,
    content_type: &str,
    auth: Option<&ConfinedAuthToken>,
    body: &[u8],
) -> Result<(), LlamaClientError> {
    let frame = encode_http_post_frame(endpoint, path, content_type, auth, body)?;
    let res = frame.write_all_to(writer);
    drop(frame);
    res?;
    Ok(())
}

/// Writes an HTTP/1.1 `POST` request with mandatory `Connection: close` and strict header
/// injection checks.
pub fn write_http_post_request<W: Write>(
    writer: &mut W,
    endpoint: LoopbackEndpoint,
    path: &str,
    content_type: &str,
    body: &[u8],
) -> Result<(), LlamaClientError> {
    write_http_post_request_with_auth(writer, endpoint, path, content_type, None, body)
}

/// Writes an HTTP/1.1 `POST` control request with empty body and optional bearer authentication
/// (e.g., `/slots/{id}?action=erase`).
pub fn write_http_post_empty_with_auth<W: Write>(
    writer: &mut W,
    endpoint: LoopbackEndpoint,
    path: &str,
    auth: Option<&ConfinedAuthToken>,
) -> Result<(), LlamaClientError> {
    write_http_post_request_with_auth(writer, endpoint, path, "application/json", auth, &[])
}

/// Writes an HTTP/1.1 `POST` control request with empty body (e.g., `/slots/{id}?action=erase`).
pub fn write_http_post_empty<W: Write>(
    writer: &mut W,
    endpoint: LoopbackEndpoint,
    path: &str,
) -> Result<(), LlamaClientError> {
    write_http_post_empty_with_auth(writer, endpoint, path, None)
}

/// Reads and validates the HTTP response status, headers, and bounded control body (empty or JSON,
/// `Content-Length` or `Transfer-Encoding: chunked`) for control requests such as
/// `/slots/{id}?action=erase`, rejecting framing smuggling, header DoS, truncated/corrupt framing,
/// and `3xx` redirects fail-closed.
pub fn read_http_control_status<R: Read>(reader: &mut R) -> Result<u16, LlamaClientError> {
    let (head, remainder) = read_response_head(reader)?;
    if (300..=399).contains(&head.status) {
        return Err(LlamaClientError::Http(HttpError::RedirectRejected {
            status: head.status,
        }));
    }
    if (200..=299).contains(&head.status) && head.status != 204 {
        let mut body_reader =
            BodyStreamReader::new(reader, remainder, head.framing, MAX_HTTP_HEADER_BYTES);
        let mut collected = ScrubBytes::with_capacity(128);
        let mut chunk = ScrubStack::<512>::zeroed();
        loop {
            let n = body_reader.read_decoded_chunk(&mut chunk.0)?;
            if n == 0 {
                break;
            }
            collected.0.extend_from_slice(&chunk.0[..n]);
        }
        if !collected.0.is_empty() && core::str::from_utf8(&collected.0).is_err() {
            return Err(LlamaClientError::Http(HttpError::InvalidUtf8));
        }
    }
    Ok(head.status)
}

/// Streams and decodes an HTTP/1.1 + optional `Transfer-Encoding: chunked` + SSE + zero-DOM JSON
/// response over any [`Read`] source.
pub fn stream_http_sse<R: Read, F>(
    reader: &mut R,
    dialect: InferenceDialect,
    max_response_bytes: usize,
    mut on_event: F,
) -> Result<StreamCompletionSummary, LlamaClientError>
where
    F: FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
{
    let (head, initial_body) = read_response_head(reader)?;
    if (300..=399).contains(&head.status) {
        return Err(LlamaClientError::Http(HttpError::RedirectRejected {
            status: head.status,
        }));
    }
    if !(200..=299).contains(&head.status) {
        return Err(LlamaClientError::Http(HttpError::HttpStatus {
            status: head.status,
        }));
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
    let mut raw_buf = ScrubStack::<1024>::zeroed();
    loop {
        let n = body_reader.read_decoded_chunk(&mut raw_buf.0)?;
        if n == 0 {
            break;
        }
        summary.body_bytes = body_reader.total_body_bytes();
        let control = sse.push_bytes(&raw_buf.0[..n], &mut |ev| {
            let is_done = ev.is_done_marker;
            let has_finish = ev.finish_reason.is_some();
            if has_finish || is_done {
                summary.saw_terminal_marker = true;
            }
            if close_delimited
                && (is_done || (dialect == InferenceDialect::LlamaCompletion && has_finish))
            {
                stop_close_delimited = true;
            }
            observe_stream_id_slot(&mut summary, ev.id_slot);
            summary.events_emitted = summary.events_emitted.saturating_add(1);
            on_event(ev)
        })?;
        if control == StreamControl::AbortEarly {
            summary.aborted_early = true;
            return Ok(summary);
        }
        if stop_close_delimited {
            return Ok(summary);
        }
    }

    let final_control = sse.finish(&mut |ev| {
        if ev.finish_reason.is_some() || ev.is_done_marker {
            summary.saw_terminal_marker = true;
        }
        observe_stream_id_slot(&mut summary, ev.id_slot);
        summary.events_emitted = summary.events_emitted.saturating_add(1);
        on_event(ev)
    })?;
    if final_control == StreamControl::AbortEarly {
        summary.aborted_early = true;
        return Ok(summary);
    }

    if !summary.saw_terminal_marker {
        return Err(LlamaClientError::Http(HttpError::IncompleteStream));
    }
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
) -> Result<(ParsedHead, ScrubBytes), LlamaClientError> {
    let mut buf = ScrubBytes::with_capacity(512);
    let mut chunk = ScrubStack::<512>::zeroed();
    let header_end = loop {
        if let Some(pos) = find_header_end(&buf.0) {
            break pos;
        }
        if buf.0.len() > MAX_HTTP_HEADER_BYTES {
            return Err(LlamaClientError::Http(HttpError::HeaderTooLarge {
                bytes: buf.0.len(),
            }));
        }
        let n = read_retry_eintr(reader, &mut chunk.0)?;
        if n == 0 {
            return Err(LlamaClientError::Http(HttpError::MalformedHeader {
                offset: buf.0.len(),
            }));
        }
        buf.extend_scrubbing(&chunk.0[..n]);
        if buf.0.len() > MAX_HTTP_HEADER_BYTES && find_header_end(&buf.0).is_none() {
            return Err(LlamaClientError::Http(HttpError::HeaderTooLarge {
                bytes: buf.0.len(),
            }));
        }
    };

    if header_end > MAX_HTTP_HEADER_BYTES {
        return Err(LlamaClientError::Http(HttpError::HeaderTooLarge {
            bytes: header_end,
        }));
    }

    let head_bytes = &buf.0[..header_end];
    let remainder = ScrubBytes::from_vec(buf.0[header_end + 4..].to_vec());
    if head_bytes.contains(&0) {
        return Err(LlamaClientError::Http(HttpError::HeaderInjection));
    }
    let head_str = core::str::from_utf8(head_bytes)
        .map_err(|_| LlamaClientError::Http(HttpError::InvalidUtf8))?;

    let mut lines = head_str.split("\r\n");
    let Some(status_line) = lines.next() else {
        return Err(LlamaClientError::Http(HttpError::MalformedHeader {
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
            return Err(LlamaClientError::Http(HttpError::HeaderInjection));
        }
        let Some((raw_name, raw_val)) = line.split_once(':') else {
            return Err(LlamaClientError::Http(HttpError::MalformedHeader {
                offset,
            }));
        };
        // RFC 9112 §5.1: reject any leading/trailing whitespace or control bytes in header names
        // BEFORE trimming to prevent smuggling via `Content-Length : 5`.
        if raw_name.is_empty() || raw_name.bytes().any(|b| b <= 0x20 || b >= 0x7F) {
            return Err(LlamaClientError::Http(HttpError::MalformedHeader {
                offset,
            }));
        }
        let name = raw_name;
        let val = raw_val.trim();
        if name.eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                return Err(LlamaClientError::Http(HttpError::SmugglingRejected));
            }
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(LlamaClientError::Http(HttpError::MalformedHeader {
                    offset,
                }));
            }
            let parsed = val
                .parse::<usize>()
                .map_err(|_| LlamaClientError::Http(HttpError::MalformedHeader { offset }))?;
            content_length = Some(parsed);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            // Strict RFC 9112 framing: only a single unambiguous `chunked` transfer coding is
            // accepted (rejects duplicate TE headers, `chunked, identity`, `gzip, chunked`, etc.).
            if has_chunked {
                return Err(LlamaClientError::Http(HttpError::SmugglingRejected));
            }
            if val.eq_ignore_ascii_case("chunked") {
                has_chunked = true;
            } else {
                return Err(LlamaClientError::Http(HttpError::MalformedHeader {
                    offset,
                }));
            }
        }
        offset += line.len() + 2;
    }

    if has_chunked && content_length.is_some() {
        return Err(LlamaClientError::Http(HttpError::SmugglingRejected));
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

fn parse_status_line(line: &str) -> Result<u16, LlamaClientError> {
    let rest = line
        .strip_prefix("HTTP/1.1 ")
        .or_else(|| line.strip_prefix("HTTP/1.0 "))
        .ok_or(LlamaClientError::Http(HttpError::MalformedHeader {
            offset: 0,
        }))?;
    if rest.len() < 3 {
        return Err(LlamaClientError::Http(HttpError::MalformedHeader {
            offset: 9,
        }));
    }
    let code_str = &rest[..3];
    if !code_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(LlamaClientError::Http(HttpError::MalformedHeader {
            offset: 9,
        }));
    }
    if rest.len() > 3 && !rest.as_bytes()[3].is_ascii_whitespace() {
        return Err(LlamaClientError::Http(HttpError::MalformedHeader {
            offset: 12,
        }));
    }
    code_str
        .parse::<u16>()
        .map_err(|_| LlamaClientError::Http(HttpError::MalformedHeader { offset: 9 }))
}

struct PrefixedReader<'a, R: Read> {
    inner: &'a mut R,
    prefix: ScrubBytes,
    prefix_pos: usize,
    read_buf: ScrubStack<1024>,
    buf_pos: usize,
    buf_len: usize,
}

impl<'a, R: Read> PrefixedReader<'a, R> {
    fn new(inner: &'a mut R, prefix: ScrubBytes) -> Self {
        Self {
            inner,
            prefix,
            prefix_pos: 0,
            read_buf: ScrubStack::<1024>::zeroed(),
            buf_pos: 0,
            buf_len: 0,
        }
    }

    fn read_raw(&mut self, out: &mut [u8]) -> Result<usize, LlamaClientError> {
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
            out[..n].copy_from_slice(&self.read_buf.0[self.buf_pos..self.buf_pos + n]);
            self.buf_pos += n;
            return Ok(n);
        }
        if out.len() >= self.read_buf.0.len() {
            return Ok(read_retry_eintr(self.inner, out)?);
        }
        let n = read_retry_eintr(self.inner, &mut self.read_buf.0)?;
        if n == 0 {
            return Ok(0);
        }
        let take = n.min(out.len());
        out[..take].copy_from_slice(&self.read_buf.0[..take]);
        self.buf_pos = take;
        self.buf_len = n;
        Ok(take)
    }

    fn read_byte(&mut self) -> Result<Option<u8>, LlamaClientError> {
        if self.prefix_pos < self.prefix.0.len() {
            let b = self.prefix.0[self.prefix_pos];
            self.prefix_pos += 1;
            return Ok(Some(b));
        }
        if self.buf_pos < self.buf_len {
            let b = self.read_buf.0[self.buf_pos];
            self.buf_pos += 1;
            return Ok(Some(b));
        }
        let n = read_retry_eintr(self.inner, &mut self.read_buf.0)?;
        if n == 0 {
            return Ok(None);
        }
        self.buf_pos = 1;
        self.buf_len = n;
        Ok(Some(self.read_buf.0[0]))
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

    fn account_body_bytes(&mut self, n: usize) -> Result<(), LlamaClientError> {
        self.total_body_bytes = self.total_body_bytes.saturating_add(n);
        if self.total_body_bytes > self.max_response_bytes {
            return Err(LlamaClientError::Http(HttpError::ResponseTooLarge {
                bytes: self.total_body_bytes,
            }));
        }
        Ok(())
    }

    fn account_framing_bytes(&mut self, n: usize) -> Result<(), LlamaClientError> {
        self.total_framing_bytes = self.total_framing_bytes.saturating_add(n);
        let framing_cap = MAX_HTTP_HEADER_BYTES.max(self.max_response_bytes / 2);
        let wire_cap = self.max_response_bytes.saturating_add(framing_cap);
        let total_wire = self
            .total_body_bytes
            .saturating_add(self.total_framing_bytes);
        if total_wire > wire_cap || self.total_framing_bytes > framing_cap {
            return Err(LlamaClientError::Http(HttpError::ResponseTooLarge {
                bytes: total_wire,
            }));
        }
        Ok(())
    }

    fn read_decoded_chunk(&mut self, out: &mut [u8]) -> Result<usize, LlamaClientError> {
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
                    return Err(LlamaClientError::Http(HttpError::IncompleteStream));
                }
                self.remaining_cl -= n;
                self.raw_offset = self.raw_offset.saturating_add(n);
                self.account_body_bytes(n)?;
                Ok(n)
            }
            BodyFraming::Chunked => self.read_chunked(out),
        }
    }

    fn read_chunked(&mut self, out: &mut [u8]) -> Result<usize, LlamaClientError> {
        loop {
            match self.chunk_phase {
                ChunkPhase::Done => return Ok(0),
                ChunkPhase::ReadSize => {
                    let line = self.read_crlf_line(MAX_CHUNK_LINE_BYTES)?;
                    let size_part = line.0.split(';').next().unwrap_or("").trim();
                    if size_part.is_empty()
                        || size_part.len() > 16
                        || !size_part.bytes().all(|b| b.is_ascii_hexdigit())
                    {
                        return Err(LlamaClientError::Http(HttpError::InvalidChunkedEncoding {
                            offset: self.raw_offset,
                        }));
                    }
                    let size = usize::from_str_radix(size_part, 16).map_err(|_| {
                        LlamaClientError::Http(HttpError::InvalidChunkedEncoding {
                            offset: self.raw_offset,
                        })
                    })?;
                    if size == 0 {
                        // Consume optional trailer lines until empty line.
                        let mut trailer_bytes = 0usize;
                        loop {
                            let tr = self.read_crlf_line(MAX_HTTP_HEADER_BYTES)?;
                            if tr.0.is_empty() {
                                break;
                            }
                            trailer_bytes = trailer_bytes.saturating_add(tr.0.len() + 2);
                            if trailer_bytes > MAX_HTTP_HEADER_BYTES {
                                return Err(LlamaClientError::Http(HttpError::HeaderTooLarge {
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
                        return Err(LlamaClientError::Http(HttpError::IncompleteStream));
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
                        return Err(LlamaClientError::Http(HttpError::InvalidChunkedEncoding {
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

    fn read_crlf_line(&mut self, max_len: usize) -> Result<ScrubText, LlamaClientError> {
        let mut line = ScrubBytes::with_capacity(32);
        loop {
            let Some(b) = self.raw.read_byte()? else {
                return Err(LlamaClientError::Http(HttpError::InvalidChunkedEncoding {
                    offset: self.raw_offset,
                }));
            };
            self.raw_offset = self.raw_offset.saturating_add(1);
            self.account_framing_bytes(1)?;
            if b == b'\n' {
                if line.0.last() != Some(&b'\r') {
                    return Err(LlamaClientError::Http(HttpError::InvalidChunkedEncoding {
                        offset: self.raw_offset,
                    }));
                }
                line.0.pop();
                break;
            }
            line.push_byte_scrubbing(b);
            if line.0.len() > max_len {
                return Err(LlamaClientError::Http(HttpError::InvalidChunkedEncoding {
                    offset: self.raw_offset,
                }));
            }
        }
        let raw = core::mem::take(&mut line.0);
        match String::from_utf8(raw) {
            Ok(s) => Ok(ScrubText::from_string(s)),
            Err(err) => {
                let _scrub = ScrubBytes::from_vec(err.into_bytes());
                Err(LlamaClientError::Http(HttpError::InvalidUtf8))
            }
        }
    }
}

struct SseDecoder {
    dialect: InferenceDialect,
    line_buf: ScrubBytes,
    data_buf: ScrubText,
    has_data: bool,
    pending_cr: bool,
    at_stream_start: bool,
}

impl SseDecoder {
    fn new(dialect: InferenceDialect) -> Self {
        Self {
            dialect,
            line_buf: ScrubBytes::with_capacity(256),
            data_buf: ScrubText::new(),
            has_data: false,
            pending_cr: false,
            at_stream_start: true,
        }
    }

    fn push_bytes<F>(
        &mut self,
        bytes: &[u8],
        on_event: &mut F,
    ) -> Result<StreamControl, LlamaClientError>
    where
        F: FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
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
                    return Err(LlamaClientError::Http(HttpError::SseLineTooLarge {
                        bytes: self.line_buf.0.len() + 1,
                    }));
                }
                self.line_buf.push_byte_scrubbing(b);
            }
        }
        Ok(StreamControl::Continue)
    }

    fn finish<F>(&mut self, on_event: &mut F) -> Result<StreamControl, LlamaClientError>
    where
        F: FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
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

    fn process_complete_line<F>(
        &mut self,
        on_event: &mut F,
    ) -> Result<StreamControl, LlamaClientError>
    where
        F: FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
    {
        if self.line_buf.0.is_empty() {
            self.at_stream_start = false;
            return self.flush_event(on_event);
        }
        let line_bytes = ScrubBytes::from_vec(core::mem::take(&mut self.line_buf.0));
        let raw_line_str = core::str::from_utf8(&line_bytes.0)
            .map_err(|_| LlamaClientError::Http(HttpError::InvalidUtf8))?;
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
                return Err(LlamaClientError::Http(HttpError::SseLineTooLarge {
                    bytes: next_len,
                }));
            }
            if self.has_data {
                self.data_buf.push_str_scrubbing("\n");
            }
            self.data_buf.push_str_scrubbing(payload);
            self.has_data = true;
        }
        Ok(StreamControl::Continue)
    }

    fn flush_event<F>(&mut self, on_event: &mut F) -> Result<StreamControl, LlamaClientError>
    where
        F: FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
    {
        if !self.has_data {
            return Ok(StreamControl::Continue);
        }
        let payload = ScrubText::from_string(core::mem::take(&mut self.data_buf.0));
        self.has_data = false;
        let trimmed = payload.0.trim();
        if trimmed == "[DONE]" {
            let done_ev = TokenEvent {
                is_done_marker: true,
                ..TokenEvent::default()
            };
            return on_event(done_ev);
        }
        let ev = parse_sse_json_event(self.dialect, trimmed.as_bytes())?;
        on_event(ev)
    }
}
