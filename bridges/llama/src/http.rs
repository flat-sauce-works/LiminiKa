// name: bridges/llama/src/http.rs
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
//!   Gray-Box downward interpreter (EOF without termination returns [`HttpError::IncompleteStream`]).

use std::io::{Read, Write};

use crate::endpoint::LoopbackEndpoint;
use crate::error::{BridgeError, HttpError};
use crate::json_stream::{TokenEvent, parse_sse_json_event};
use crate::wire::InferenceDialect;

/// Hard ceiling for incoming HTTP response header blocks (`16 KiB`).
pub const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;

/// Hard ceiling for a single incoming SSE line (`64 KiB`).
pub const MAX_SSE_LINE_BYTES: usize = 64 * 1024;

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
}

/// Writes an HTTP/1.1 `POST` request with mandatory `Connection: close` and strict header
/// injection checks.
pub fn write_http_post_request<W: Write>(
    writer: &mut W,
    endpoint: LoopbackEndpoint,
    path: &str,
    content_type: &str,
    body: &[u8],
) -> Result<(), BridgeError> {
    if path.is_empty()
        || !path.starts_with('/')
        || has_header_injection(path)
        || has_header_injection(content_type)
    {
        return Err(BridgeError::Http(HttpError::HeaderInjection));
    }
    let host = endpoint.host_header_value();
    if has_header_injection(&host) {
        return Err(BridgeError::Http(HttpError::HeaderInjection));
    }
    let header = format!(
        "POST {path} HTTP/1.1\r\n\
         Host: {host}\r\n\
         Content-Type: {content_type}\r\n\
         Accept: text/event-stream\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    writer.write_all(header.as_bytes())?;
    writer.write_all(body)?;
    writer.flush()?;
    Ok(())
}

/// Writes an HTTP/1.1 `POST` control request with empty body (e.g., `/slots/{id}?action=erase`).
pub fn write_http_post_empty<W: Write>(
    writer: &mut W,
    endpoint: LoopbackEndpoint,
    path: &str,
) -> Result<(), BridgeError> {
    write_http_post_request(writer, endpoint, path, "application/json", &[])
}

/// Reads strictly the HTTP response status and headers for control requests (e.g., slot erase),
/// returning the status code while rejecting framing smuggling, header DoS, and `3xx` redirects.
pub fn read_http_control_status<R: Read>(reader: &mut R) -> Result<u16, BridgeError> {
    let (head, _remainder) = read_response_head(reader)?;
    if (300..=399).contains(&head.status) {
        return Err(BridgeError::Http(HttpError::RedirectRejected {
            status: head.status,
        }));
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
) -> Result<StreamCompletionSummary, BridgeError>
where
    F: FnMut(TokenEvent) -> Result<StreamControl, BridgeError>,
{
    let (head, initial_body) = read_response_head(reader)?;
    if (300..=399).contains(&head.status) {
        return Err(BridgeError::Http(HttpError::RedirectRejected {
            status: head.status,
        }));
    }
    if !(200..=299).contains(&head.status) {
        return Err(BridgeError::Http(HttpError::HttpStatus {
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
    };

    let mut raw_buf = [0u8; 1024];
    loop {
        let n = body_reader.read_decoded_chunk(&mut raw_buf)?;
        if n == 0 {
            break;
        }
        summary.body_bytes = body_reader.total_body_bytes();
        let control = sse.push_bytes(&raw_buf[..n], &mut |ev| {
            if ev.finish_reason.is_some() || ev.is_done_marker {
                summary.saw_terminal_marker = true;
            }
            summary.events_emitted = summary.events_emitted.saturating_add(1);
            on_event(ev)
        })?;
        if control == StreamControl::AbortEarly {
            summary.aborted_early = true;
            return Ok(summary);
        }
    }

    let final_control = sse.finish(&mut |ev| {
        if ev.finish_reason.is_some() || ev.is_done_marker {
            summary.saw_terminal_marker = true;
        }
        summary.events_emitted = summary.events_emitted.saturating_add(1);
        on_event(ev)
    })?;
    if final_control == StreamControl::AbortEarly {
        summary.aborted_early = true;
        return Ok(summary);
    }

    if !summary.saw_terminal_marker {
        return Err(BridgeError::Http(HttpError::IncompleteStream));
    }
    Ok(summary)
}

#[inline]
fn has_header_injection(s: &str) -> bool {
    s.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0))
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

fn read_response_head<R: Read>(reader: &mut R) -> Result<(ParsedHead, Vec<u8>), BridgeError> {
    let mut buf = Vec::with_capacity(512);
    let mut chunk = [0u8; 512];
    let header_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() > MAX_HTTP_HEADER_BYTES {
            return Err(BridgeError::Http(HttpError::HeaderTooLarge {
                bytes: buf.len(),
            }));
        }
        let n = reader.read(&mut chunk)?;
        if n == 0 {
            return Err(BridgeError::Http(HttpError::MalformedHeader {
                offset: buf.len(),
            }));
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.len() > MAX_HTTP_HEADER_BYTES && find_header_end(&buf).is_none() {
            return Err(BridgeError::Http(HttpError::HeaderTooLarge {
                bytes: buf.len(),
            }));
        }
    };

    if header_end > MAX_HTTP_HEADER_BYTES {
        return Err(BridgeError::Http(HttpError::HeaderTooLarge {
            bytes: header_end,
        }));
    }

    let head_bytes = &buf[..header_end];
    let remainder = buf[header_end + 4..].to_vec();
    if head_bytes.contains(&0) {
        return Err(BridgeError::Http(HttpError::HeaderInjection));
    }
    let head_str =
        core::str::from_utf8(head_bytes).map_err(|_| BridgeError::Http(HttpError::InvalidUtf8))?;

    let mut lines = head_str.split("\r\n");
    let Some(status_line) = lines.next() else {
        return Err(BridgeError::Http(HttpError::MalformedHeader { offset: 0 }));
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
            return Err(BridgeError::Http(HttpError::HeaderInjection));
        }
        let Some((raw_name, raw_val)) = line.split_once(':') else {
            return Err(BridgeError::Http(HttpError::MalformedHeader { offset }));
        };
        let name = raw_name.trim();
        if name.is_empty() || name.bytes().any(|b| b <= 0x20 || b >= 0x7F) {
            return Err(BridgeError::Http(HttpError::MalformedHeader { offset }));
        }
        let val = raw_val.trim();
        if name.eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                return Err(BridgeError::Http(HttpError::SmugglingRejected));
            }
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(BridgeError::Http(HttpError::MalformedHeader { offset }));
            }
            let parsed = val
                .parse::<usize>()
                .map_err(|_| BridgeError::Http(HttpError::MalformedHeader { offset }))?;
            content_length = Some(parsed);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            let lower = val.to_ascii_lowercase();
            if lower.split(',').any(|part| part.trim() == "chunked") {
                has_chunked = true;
            } else {
                return Err(BridgeError::Http(HttpError::MalformedHeader { offset }));
            }
        }
        offset += line.len() + 2;
    }

    if has_chunked && content_length.is_some() {
        return Err(BridgeError::Http(HttpError::SmugglingRejected));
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

fn parse_status_line(line: &str) -> Result<u16, BridgeError> {
    let rest = line
        .strip_prefix("HTTP/1.1 ")
        .or_else(|| line.strip_prefix("HTTP/1.0 "))
        .ok_or(BridgeError::Http(HttpError::MalformedHeader { offset: 0 }))?;
    if rest.len() < 3 {
        return Err(BridgeError::Http(HttpError::MalformedHeader { offset: 9 }));
    }
    let code_str = &rest[..3];
    if !code_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(BridgeError::Http(HttpError::MalformedHeader { offset: 9 }));
    }
    if rest.len() > 3 && !rest.as_bytes()[3].is_ascii_whitespace() {
        return Err(BridgeError::Http(HttpError::MalformedHeader { offset: 12 }));
    }
    code_str
        .parse::<u16>()
        .map_err(|_| BridgeError::Http(HttpError::MalformedHeader { offset: 9 }))
}

struct PrefixedReader<'a, R: Read> {
    inner: &'a mut R,
    prefix: Vec<u8>,
    prefix_pos: usize,
}

impl<'a, R: Read> PrefixedReader<'a, R> {
    fn new(inner: &'a mut R, prefix: Vec<u8>) -> Self {
        Self {
            inner,
            prefix,
            prefix_pos: 0,
        }
    }

    fn read_raw(&mut self, out: &mut [u8]) -> Result<usize, BridgeError> {
        if self.prefix_pos < self.prefix.len() {
            let avail = self.prefix.len() - self.prefix_pos;
            let n = avail.min(out.len());
            out[..n].copy_from_slice(&self.prefix[self.prefix_pos..self.prefix_pos + n]);
            self.prefix_pos += n;
            return Ok(n);
        }
        Ok(self.inner.read(out)?)
    }

    fn read_byte(&mut self) -> Result<Option<u8>, BridgeError> {
        let mut b = [0u8; 1];
        let n = self.read_raw(&mut b)?;
        if n == 0 { Ok(None) } else { Ok(Some(b[0])) }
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
    max_response_bytes: usize,
    raw_offset: usize,
}

impl<'a, R: Read> BodyStreamReader<'a, R> {
    fn new(
        inner: &'a mut R,
        initial: Vec<u8>,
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
            max_response_bytes,
            raw_offset: 0,
        }
    }

    #[inline]
    fn total_body_bytes(&self) -> usize {
        self.total_body_bytes
    }

    fn account_body_bytes(&mut self, n: usize) -> Result<(), BridgeError> {
        self.total_body_bytes = self.total_body_bytes.saturating_add(n);
        if self.total_body_bytes > self.max_response_bytes {
            return Err(BridgeError::Http(HttpError::ResponseTooLarge {
                bytes: self.total_body_bytes,
            }));
        }
        Ok(())
    }

    fn read_decoded_chunk(&mut self, out: &mut [u8]) -> Result<usize, BridgeError> {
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
                    return Err(BridgeError::Http(HttpError::IncompleteStream));
                }
                self.remaining_cl -= n;
                self.raw_offset = self.raw_offset.saturating_add(n);
                self.account_body_bytes(n)?;
                Ok(n)
            }
            BodyFraming::Chunked => self.read_chunked(out),
        }
    }

    fn read_chunked(&mut self, out: &mut [u8]) -> Result<usize, BridgeError> {
        loop {
            match self.chunk_phase {
                ChunkPhase::Done => return Ok(0),
                ChunkPhase::ReadSize => {
                    let line = self.read_crlf_line(MAX_HTTP_HEADER_BYTES)?;
                    let size_part = line.split(';').next().unwrap_or("").trim();
                    if size_part.is_empty()
                        || size_part.len() > 16
                        || !size_part.bytes().all(|b| b.is_ascii_hexdigit())
                    {
                        return Err(BridgeError::Http(HttpError::InvalidChunkedEncoding {
                            offset: self.raw_offset,
                        }));
                    }
                    let size = usize::from_str_radix(size_part, 16).map_err(|_| {
                        BridgeError::Http(HttpError::InvalidChunkedEncoding {
                            offset: self.raw_offset,
                        })
                    })?;
                    if size == 0 {
                        // Consume optional trailer lines until empty line.
                        let mut trailer_bytes = 0usize;
                        loop {
                            let tr = self.read_crlf_line(MAX_HTTP_HEADER_BYTES)?;
                            if tr.is_empty() {
                                break;
                            }
                            trailer_bytes = trailer_bytes.saturating_add(tr.len() + 2);
                            if trailer_bytes > MAX_HTTP_HEADER_BYTES {
                                return Err(BridgeError::Http(HttpError::HeaderTooLarge {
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
                        return Err(BridgeError::Http(HttpError::IncompleteStream));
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
                        return Err(BridgeError::Http(HttpError::InvalidChunkedEncoding {
                            offset: self.raw_offset,
                        }));
                    }
                    self.raw_offset = self.raw_offset.saturating_add(2);
                    self.chunk_phase = ChunkPhase::ReadSize;
                }
            }
        }
    }

    fn read_crlf_line(&mut self, max_len: usize) -> Result<String, BridgeError> {
        let mut line = Vec::new();
        loop {
            let Some(b) = self.raw.read_byte()? else {
                return Err(BridgeError::Http(HttpError::InvalidChunkedEncoding {
                    offset: self.raw_offset,
                }));
            };
            self.raw_offset = self.raw_offset.saturating_add(1);
            if b == b'\n' {
                if line.last() != Some(&b'\r') {
                    return Err(BridgeError::Http(HttpError::InvalidChunkedEncoding {
                        offset: self.raw_offset,
                    }));
                }
                line.pop();
                break;
            }
            line.push(b);
            if line.len() > max_len {
                return Err(BridgeError::Http(HttpError::InvalidChunkedEncoding {
                    offset: self.raw_offset,
                }));
            }
        }
        String::from_utf8(line).map_err(|_| BridgeError::Http(HttpError::InvalidUtf8))
    }
}

struct SseDecoder {
    dialect: InferenceDialect,
    utf8_pending: Vec<u8>,
    line_buf: Vec<u8>,
    data_buf: String,
    has_data: bool,
}

impl SseDecoder {
    fn new(dialect: InferenceDialect) -> Self {
        Self {
            dialect,
            utf8_pending: Vec::with_capacity(4),
            line_buf: Vec::with_capacity(256),
            data_buf: String::new(),
            has_data: false,
        }
    }

    fn push_bytes<F>(
        &mut self,
        bytes: &[u8],
        on_event: &mut F,
    ) -> Result<StreamControl, BridgeError>
    where
        F: FnMut(TokenEvent) -> Result<StreamControl, BridgeError>,
    {
        for &b in bytes {
            if b == b'\n' {
                if self.line_buf.last() == Some(&b'\r') {
                    self.line_buf.pop();
                }
                let ctrl = self.process_complete_line(on_event)?;
                self.line_buf.clear();
                if ctrl == StreamControl::AbortEarly {
                    return Ok(StreamControl::AbortEarly);
                }
            } else {
                if self.line_buf.len() >= MAX_SSE_LINE_BYTES {
                    return Err(BridgeError::Http(HttpError::SseLineTooLarge {
                        bytes: self.line_buf.len() + 1,
                    }));
                }
                self.line_buf.push(b);
            }
        }
        Ok(StreamControl::Continue)
    }

    fn finish<F>(&mut self, on_event: &mut F) -> Result<StreamControl, BridgeError>
    where
        F: FnMut(TokenEvent) -> Result<StreamControl, BridgeError>,
    {
        if !self.line_buf.is_empty() {
            if self.line_buf.last() == Some(&b'\r') {
                self.line_buf.pop();
            }
            let ctrl = self.process_complete_line(on_event)?;
            self.line_buf.clear();
            if ctrl == StreamControl::AbortEarly {
                return Ok(StreamControl::AbortEarly);
            }
        }
        if !self.utf8_pending.is_empty() {
            return Err(BridgeError::Http(HttpError::InvalidUtf8));
        }
        self.flush_event(on_event)
    }

    fn decode_incremental_utf8(&mut self, bytes: &[u8]) -> Result<String, BridgeError> {
        let mut combined = Vec::with_capacity(self.utf8_pending.len() + bytes.len());
        combined.extend_from_slice(&self.utf8_pending);
        combined.extend_from_slice(bytes);
        self.utf8_pending.clear();

        match core::str::from_utf8(&combined) {
            Ok(valid) => Ok(valid.to_string()),
            Err(err) => {
                let valid_len = err.valid_up_to();
                let valid_part = core::str::from_utf8(&combined[..valid_len])
                    .map_err(|_| BridgeError::Http(HttpError::InvalidUtf8))?;
                if err.error_len().is_some() {
                    return Err(BridgeError::Http(HttpError::InvalidUtf8));
                }
                self.utf8_pending.extend_from_slice(&combined[valid_len..]);
                Ok(valid_part.to_string())
            }
        }
    }

    fn process_complete_line<F>(&mut self, on_event: &mut F) -> Result<StreamControl, BridgeError>
    where
        F: FnMut(TokenEvent) -> Result<StreamControl, BridgeError>,
    {
        if self.line_buf.is_empty() {
            if !self.utf8_pending.is_empty() {
                return Err(BridgeError::Http(HttpError::InvalidUtf8));
            }
            return self.flush_event(on_event);
        }
        let line_bytes = core::mem::take(&mut self.line_buf);
        let decoded = self.decode_incremental_utf8(&line_bytes)?;
        if !self.utf8_pending.is_empty() {
            return Err(BridgeError::Http(HttpError::InvalidUtf8));
        }
        if decoded.starts_with(':') {
            return Ok(StreamControl::Continue);
        }
        if let Some(rest) = decoded.strip_prefix("data:") {
            let payload = rest.strip_prefix(' ').unwrap_or(rest);
            if self.has_data {
                self.data_buf.push('\n');
            }
            self.data_buf.push_str(payload);
            self.has_data = true;
        }
        Ok(StreamControl::Continue)
    }

    fn flush_event<F>(&mut self, on_event: &mut F) -> Result<StreamControl, BridgeError>
    where
        F: FnMut(TokenEvent) -> Result<StreamControl, BridgeError>,
    {
        if !self.has_data {
            return Ok(StreamControl::Continue);
        }
        let payload = core::mem::take(&mut self.data_buf);
        self.has_data = false;
        let trimmed = payload.trim();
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
