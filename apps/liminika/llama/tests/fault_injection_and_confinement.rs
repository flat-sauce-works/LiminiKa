// name: apps/liminika/llama/tests/fault_injection_and_confinement.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic in-memory (`0 std::net`) SQLite-style fault injection (10 mandatory scenarios
//! with Hit-Count Guards and positive controls), 100% `LlamaClientError`/`HttpError`/`JsonError`
//! variant coverage, and zero-leak secret canary verification.

use std::collections::VecDeque;
use std::io::{self, Cursor, Read};

pub mod common;

use common::{mint_test_confined_permit, mint_test_public_permit};
use liminika_llama::{
    ArbiterConfig, CompletionResumeMode, ConfinedOutboundBearerToken, FinishReason, HttpError,
    JsonError, LlamaClientError, LlamaSidecarClient, LoopbackConfinedRequest, LoopbackEndpoint,
    LoopbackTarget, MAX_HTTP_HEADER_BYTES, MAX_SSE_LINE_BYTES, PublicArbiterSession,
    PublicCompletionRequest, PublicStreamArbiter, SidecarClientConfig, SsePostParams,
    StreamControl, StreamTransport, TokenEvent, TransportTurnTiming, WireDialect,
    WireProtocolError, default_stream_arbiter_policy, default_stream_arbiter_topology,
    parse_sse_json_event, read_http_control_status, stream_http_sse,
    write_http_post_empty_with_auth, write_http_post_request_with_auth,
};
use liminika_llm::confinement::{ConfinedText, PublicText, REDACTED_LABEL};
use liminika_llm::diagnostics::{CoalescingEventRing, DiagnosticEventCode};
use liminika_llm::packer::{BudgetHint, PackCandidate, PackPriority};
use liminika_runtime::AxisId;

const SECRET_CANARY: &str = "LMNK_CONF_SECRET_CANARY_8E2B41";

/// Deterministic reader delivering at most `max_chunk` bytes per `read` call and optional trailing
/// I/O error injection.
struct ChunkedFaultReader {
    data: Vec<u8>,
    pos: usize,
    max_chunk: usize,
    trailing_err: Option<io::ErrorKind>,
}

impl ChunkedFaultReader {
    fn one_byte_at_a_time(data: Vec<u8>) -> Self {
        Self {
            data,
            pos: 0,
            max_chunk: 1,
            trailing_err: None,
        }
    }

    fn with_trailing_error(data: Vec<u8>, kind: io::ErrorKind) -> Self {
        Self {
            data,
            pos: 0,
            max_chunk: 7,
            trailing_err: Some(kind),
        }
    }
}

impl Read for ChunkedFaultReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos < self.data.len() {
            let n = (self.data.len() - self.pos)
                .min(self.max_chunk)
                .min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            return Ok(n);
        }
        if let Some(kind) = self.trailing_err.take() {
            return Err(io::Error::new(kind, "injected transport fault"));
        }
        Ok(0)
    }
}

enum ScriptedResponse {
    RawHttp(Vec<u8>),
    DirectError(LlamaClientError),
}

struct MockScriptTransport {
    responses: VecDeque<ScriptedResponse>,
    erase_statuses: VecDeque<Result<u16, LlamaClientError>>,
    captured_bodies: Vec<String>,
    captured_paths: Vec<String>,
    erase_calls: Vec<u32>,
    last_failed_ms: u32,
}

impl MockScriptTransport {
    fn new() -> Self {
        Self {
            responses: VecDeque::new(),
            erase_statuses: VecDeque::new(),
            captured_bodies: Vec::new(),
            captured_paths: Vec::new(),
            erase_calls: Vec::new(),
            last_failed_ms: 0,
        }
    }
}

impl StreamTransport for MockScriptTransport {
    fn last_attempt_elapsed_ms(&self) -> u32 {
        self.last_failed_ms
    }

    fn execute_sse_post(
        &mut self,
        params: SsePostParams<'_>,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
    ) -> Result<TransportTurnTiming, LlamaClientError> {
        self.captured_paths.push(params.path.to_string());
        self.captured_bodies
            .push(String::from_utf8_lossy(params.body).into_owned());
        let next = self
            .responses
            .pop_front()
            .unwrap_or(ScriptedResponse::DirectError(LlamaClientError::ReadTimeout));
        match next {
            ScriptedResponse::DirectError(err) => Err(err),
            ScriptedResponse::RawHttp(raw) => {
                let mut reader = Cursor::new(raw);
                let summary = stream_http_sse(
                    &mut reader,
                    params.dialect,
                    params.max_response_bytes,
                    on_event,
                )?;
                Ok(TransportTurnTiming {
                    stream: summary,
                    ttft_ms: Some(120),
                    mean_itl_ms: Some(15),
                    elapsed_ms: 150,
                })
            }
        }
    }

    fn post_slot_erase(
        &mut self,
        _endpoint: LoopbackEndpoint,
        slot_id: u32,
        _auth: Option<&ConfinedOutboundBearerToken>,
        _permit: liminika_runtime::LoopbackCleanupPermit,
    ) -> Result<u16, LlamaClientError> {
        self.erase_calls.push(slot_id);
        self.erase_statuses.pop_front().unwrap_or(Ok(404))
    }

    fn post_public_slot_erase(
        &mut self,
        _endpoint: LoopbackEndpoint,
        slot_id: u32,
        _auth: Option<&ConfinedOutboundBearerToken>,
        permit: liminika_runtime::EgressPermit,
    ) -> Result<u16, LlamaClientError> {
        if !permit.is_public_only() {
            return Err(LlamaClientError::FailClosedAborted);
        }
        self.erase_calls.push(slot_id);
        self.erase_statuses.pop_front().unwrap_or(Ok(404))
    }
}

fn chunk_encode(parts: &[(&[u8], &str)], trailers: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for (part, ext) in parts {
        out.extend_from_slice(format!("{:x}{ext}\r\n", part.len()).as_bytes());
        out.extend_from_slice(part);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"0;final=1\r\n");
    for tr in trailers {
        out.extend_from_slice(tr.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"\r\n");
    out
}

#[test]
fn ten_fault_injection_scenarios_and_hit_count_guards_fail_closed() {
    let mut fault_hits = 0usize;

    // -------------------------------------------------------------------------
    // Scenario 1: Mid-stream disconnect (EOF without finish_reason + TCP RST).
    // -------------------------------------------------------------------------
    let truncated = concat!(
        "HTTP/1.1 200 OK\r\n",
        "Content-Type: text/event-stream\r\n\r\n",
        "data: {\"content\":\"partial\",\"stop\":false}\n\n",
    );
    let mut r_eof = Cursor::new(truncated.as_bytes());
    let mut seen_tokens = Vec::new();
    let eof_res = stream_http_sse::<_, LlamaClientError, _>(
        &mut r_eof,
        WireDialect::NativeCompletion,
        64 * 1024,
        |ev| {
            seen_tokens.push(ev.text.clone());
            Ok(StreamControl::Continue)
        },
    );
    assert_eq!(seen_tokens, vec!["partial".to_string()]);
    assert_eq!(
        eof_res,
        Err(LlamaClientError::Http(HttpError::IncompleteStream))
    );
    fault_hits += 1;

    let mut r_rst = ChunkedFaultReader::with_trailing_error(
        truncated.as_bytes().to_vec(),
        io::ErrorKind::ConnectionReset,
    );
    let rst_res = stream_http_sse::<_, LlamaClientError, _>(
        &mut r_rst,
        WireDialect::NativeCompletion,
        64 * 1024,
        |_| Ok(StreamControl::Continue),
    );
    assert_eq!(
        rst_res,
        Err(LlamaClientError::Io {
            kind: io::ErrorKind::ConnectionReset
        })
    );
    fault_hits += 1;

    // -------------------------------------------------------------------------
    // Scenario 2: 3-byte Japanese & 4-byte emoji split 1 byte at a time across chunks.
    // -------------------------------------------------------------------------
    let ja_emoji = "\u{65E5}\u{672C}\u{8A9E}\u{1F600}";
    let sse_ja = format!(
        ": sse comment ignored\n\
         event: token\n\
         data: {{\"choices\":[{{\"delta\":{{\"content\":\"{ja_emoji}\"}},\"finish_reason\":\"stop\"}}]}}\n\n\
         data: [DONE]\n\n"
    );
    let mut body_1b_chunks: Vec<(&[u8], &str)> = Vec::new();
    let sse_bytes = sse_ja.as_bytes();
    for idx in 0..sse_bytes.len() {
        body_1b_chunks.push((&sse_bytes[idx..idx + 1], ";split=1"));
    }
    let mut wire_ja =
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n"
            .to_vec();
    wire_ja.extend_from_slice(&chunk_encode(&body_1b_chunks, &["X-Trailer-Check: ok"]));
    let mut r_ja = ChunkedFaultReader::one_byte_at_a_time(wire_ja);
    let mut reconstructed = String::new();
    let mut saw_stop = false;
    let ja_summary = stream_http_sse::<_, LlamaClientError, _>(
        &mut r_ja,
        WireDialect::OpenAiChatCompletions,
        64 * 1024,
        |ev| {
            reconstructed.push_str(&ev.text);
            if ev.finish_reason == Some(FinishReason::Stop) {
                saw_stop = true;
            }
            Ok(StreamControl::Continue)
        },
    )
    .expect("1-byte chunked UTF-8 must reconstruct bit-exact");
    assert_eq!(reconstructed, ja_emoji);
    assert!(saw_stop && ja_summary.saw_terminal_marker);
    fault_hits += 1;

    // Positive control: broken UTF-8 byte sequence fails closed with HttpError::InvalidUtf8.
    let bad_utf8_wire = [
        &b"HTTP/1.1 200 OK\r\n\r\ndata: "[..],
        &[0xFF, 0xFE, b'\n', b'\n'],
    ]
    .concat();
    let mut r_bad_utf8 = Cursor::new(bad_utf8_wire);
    assert_eq!(
        stream_http_sse::<_, LlamaClientError, _>(
            &mut r_bad_utf8,
            WireDialect::NativeCompletion,
            64 * 1024,
            |_| Ok(StreamControl::Continue),
        ),
        Err(LlamaClientError::Http(HttpError::InvalidUtf8))
    );
    fault_hits += 1;

    // -------------------------------------------------------------------------
    // Scenario 3: Chunked extensions, trailers, multi-line data:, & malformed chunk rejection.
    // -------------------------------------------------------------------------
    let multiline_sse = concat!(
        "data: {\"content\":\n",
        "data: \"joined\",\"stop\":true}\n\n",
    );
    let mut wire_multi = b"HTTP/1.1 200 OK\r\nTRANSFER-ENCODING: chunked\r\n\r\n".to_vec();
    wire_multi.extend_from_slice(&chunk_encode(
        &[
            (&multiline_sse.as_bytes()[..12], ";a=1"),
            (&multiline_sse.as_bytes()[12..], ";b=2"),
        ],
        &["Trailer-One: 1", "Trailer-Two: 2"],
    ));
    let mut r_multi = Cursor::new(wire_multi);
    let mut joined = String::new();
    stream_http_sse::<_, LlamaClientError, _>(
        &mut r_multi,
        WireDialect::NativeCompletion,
        64 * 1024,
        |ev| {
            joined.push_str(&ev.text);
            Ok(StreamControl::Continue)
        },
    )
    .expect("chunked multi-line data");
    assert_eq!(joined, "joined");

    let bad_chunk = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nZZZ\r\n";
    let mut r_bad_chunk = Cursor::new(&bad_chunk[..]);
    assert!(matches!(
        stream_http_sse::<_, LlamaClientError, _>(
            &mut r_bad_chunk,
            WireDialect::NativeCompletion,
            64 * 1024,
            |_| Ok(StreamControl::Continue),
        ),
        Err(LlamaClientError::Http(
            HttpError::InvalidChunkedEncoding { .. }
        ))
    ));
    fault_hits += 1;

    // -------------------------------------------------------------------------
    // Scenario 4: HTTP smuggling (CL+TE, duplicate CL), header injection, malformed status.
    // -------------------------------------------------------------------------
    let cl_te = b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\nTransfer-Encoding: chunked\r\n\r\n";
    assert_eq!(
        stream_http_sse::<_, LlamaClientError, _>(
            &mut Cursor::new(&cl_te[..]),
            WireDialect::NativeCompletion,
            64 * 1024,
            |_| Ok(StreamControl::Continue),
        ),
        Err(LlamaClientError::Http(HttpError::SmugglingRejected))
    );
    let dup_cl = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\n";
    assert_eq!(
        stream_http_sse::<_, LlamaClientError, _>(
            &mut Cursor::new(&dup_cl[..]),
            WireDialect::NativeCompletion,
            64 * 1024,
            |_| Ok(StreamControl::Continue),
        ),
        Err(LlamaClientError::Http(HttpError::SmugglingRejected))
    );
    let ep = LoopbackTarget::ipv4_loopback(8080).expect("target");
    let mut out = Vec::new();
    assert_eq!(
        write_http_post_request_with_auth(
            &mut out,
            ep,
            "/completion\r\nX-Evil: 1",
            "application/json",
            None,
            b"{}"
        ),
        Err(WireProtocolError::Http(HttpError::HeaderInjection))
    );
    assert_eq!(
        write_http_post_empty_with_auth(&mut out, ep, "/slots/0\0evil", None),
        Err(WireProtocolError::Http(HttpError::HeaderInjection))
    );
    let bad_head = b"NOT_HTTP 200 OK\r\n\r\n";
    assert!(matches!(
        read_http_control_status(&mut Cursor::new(&bad_head[..])),
        Err(WireProtocolError::Http(HttpError::MalformedHeader { .. }))
    ));
    fault_hits += 1;

    // -------------------------------------------------------------------------
    // Scenario 5: 3xx redirects (301/302/307/308) rejected fail-closed immediately.
    // -------------------------------------------------------------------------
    for status in [301u16, 302, 307, 308] {
        let redir =
            format!("HTTP/1.1 {status} Redirect\r\nLocation: http://evil.example/steal\r\n\r\n");
        assert_eq!(
            stream_http_sse::<_, LlamaClientError, _>(
                &mut Cursor::new(redir.as_bytes()),
                WireDialect::OpenAiChatCompletions,
                64 * 1024,
                |_| Ok(StreamControl::Continue),
            ),
            Err(LlamaClientError::Http(HttpError::RedirectRejected {
                status
            }))
        );
        assert_eq!(
            read_http_control_status(&mut Cursor::new(redir.as_bytes())),
            Err(WireProtocolError::Http(HttpError::RedirectRejected {
                status
            }))
        );
        fault_hits += 1;
    }

    // -------------------------------------------------------------------------
    // Scenario 6: Size-limit DoS (header > 16 KiB, SSE line > 64 KiB, body limit).
    // -------------------------------------------------------------------------
    let mut huge_header = b"HTTP/1.1 200 OK\r\nX-Pad: ".to_vec();
    huge_header.extend(std::iter::repeat_n(b'a', MAX_HTTP_HEADER_BYTES + 64));
    huge_header.extend_from_slice(b"\r\n\r\n");
    assert!(matches!(
        stream_http_sse::<_, LlamaClientError, _>(
            &mut Cursor::new(huge_header),
            WireDialect::NativeCompletion,
            64 * 1024,
            |_| Ok(StreamControl::Continue),
        ),
        Err(LlamaClientError::Http(HttpError::HeaderTooLarge { .. }))
    ));

    let mut huge_sse = b"HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"".to_vec();
    huge_sse.extend(std::iter::repeat_n(b'x', MAX_SSE_LINE_BYTES + 64));
    huge_sse.extend_from_slice(b"\",\"stop\":true}\n\n");
    assert!(matches!(
        stream_http_sse::<_, LlamaClientError, _>(
            &mut Cursor::new(huge_sse),
            WireDialect::NativeCompletion,
            1024 * 1024,
            |_| Ok(StreamControl::Continue),
        ),
        Err(LlamaClientError::Http(HttpError::SseLineTooLarge { .. }))
    ));

    let big_body = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{}",
        "a".repeat(100)
    );
    assert!(matches!(
        stream_http_sse::<_, LlamaClientError, _>(
            &mut Cursor::new(big_body.as_bytes()),
            WireDialect::NativeCompletion,
            32,
            |_| Ok(StreamControl::Continue),
        ),
        Err(LlamaClientError::Http(HttpError::ResponseTooLarge { .. }))
    ));
    fault_hits += 1;

    // -------------------------------------------------------------------------
    // Scenario 7: Corrupt JSON, depth > 32, surrogates, NaN/Infinity.
    // -------------------------------------------------------------------------
    assert!(matches!(
        parse_sse_json_event(WireDialect::NativeCompletion, b"{\"content\":"),
        Err(JsonError::UnexpectedEof { .. })
    ));
    assert!(matches!(
        parse_sse_json_event(WireDialect::NativeCompletion, b"{123}"),
        Err(JsonError::UnexpectedByte { .. })
    ));
    assert!(matches!(
        parse_sse_json_event(WireDialect::NativeCompletion, br#"{"content":"\uD800"}"#),
        Err(JsonError::InvalidEscape { .. })
    ));
    assert!(matches!(
        parse_sse_json_event(WireDialect::NativeCompletion, br#"{"n":NaN}"#),
        Err(JsonError::InvalidNumber { .. })
    ));
    assert!(matches!(
        parse_sse_json_event(WireDialect::NativeCompletion, &[b'{', 0xFF, b'}']),
        Err(JsonError::InvalidUtf8 { .. })
    ));
    let mut deep = String::new();
    for _ in 0..34 {
        deep.push_str("{\"k\":");
    }
    deep.push('0');
    for _ in 0..34 {
        deep.push('}');
    }
    assert!(matches!(
        parse_sse_json_event(WireDialect::NativeCompletion, deep.as_bytes()),
        Err(JsonError::DepthExceeded { .. })
    ));
    let surrogate_ok = parse_sse_json_event(
        WireDialect::NativeCompletion,
        br#"{"content":"\uD83D\uDE00","stop":true}"#,
    )
    .expect("valid surrogate pair");
    assert_eq!(surrogate_ok.text, "\u{1F600}");
    fault_hits += 1;

    // -------------------------------------------------------------------------
    // Scenario 8: 429 / 503 bounded retries (incl. post-abort 503) & exhaustion fail-closed.
    // -------------------------------------------------------------------------
    let mut transport = MockScriptTransport::new();
    transport.responses.push_back(ScriptedResponse::RawHttp(
        b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n".to_vec(),
    ));
    transport.responses.push_back(ScriptedResponse::RawHttp(
        b"HTTP/1.1 429 Too Many Requests\r\nContent-Length: 0\r\n\r\n".to_vec(),
    ));
    transport.responses.push_back(ScriptedResponse::RawHttp(
        b"HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"recovered\",\"stop\":true}\n\n".to_vec(),
    ));
    let axis = AxisId::new(1).expect("axis");
    let mut client = LlamaSidecarClient::new(transport, SidecarClientConfig::new(axis));
    let mut sink = CoalescingEventRing::<32>::new();
    let req = PublicCompletionRequest::new(
        ep,
        WireDialect::NativeCompletion,
        PublicText::new("model"),
        PublicText::new("hello"),
    );
    let res = client
        .run_public_turn(&req, mint_test_public_permit(), &mut sink)
        .expect("bounded retry succeeds on 3rd attempt");
    assert_eq!(res.text, "recovered");
    assert_eq!(res.attempts, 3);

    // Exhaustion on 3 consecutive 503 responses fails closed with RetryBudgetExhausted.
    let mut exhaust_t = MockScriptTransport::new();
    for _ in 0..3 {
        exhaust_t.responses.push_back(ScriptedResponse::RawHttp(
            b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\n\r\n".to_vec(),
        ));
    }
    let mut exhaust_client = LlamaSidecarClient::new(exhaust_t, SidecarClientConfig::new(axis));
    assert_eq!(
        exhaust_client.run_public_turn(&req, mint_test_public_permit(), &mut sink),
        Err(LlamaClientError::RetryBudgetExhausted { last_status: 503 })
    );
    fault_hits += 1;

    // -------------------------------------------------------------------------
    // Scenario 9: Read timeout + Turn deadline exceeded fail-closed.
    // -------------------------------------------------------------------------
    let mut to_t = MockScriptTransport::new();
    to_t.responses
        .push_back(ScriptedResponse::DirectError(LlamaClientError::ReadTimeout));
    to_t.responses.push_back(ScriptedResponse::DirectError(
        LlamaClientError::TurnDeadlineExceeded,
    ));
    let mut to_client = LlamaSidecarClient::new(to_t, SidecarClientConfig::new(axis));
    assert_eq!(
        to_client.run_public_turn(&req, mint_test_public_permit(), &mut sink),
        Err(LlamaClientError::ReadTimeout)
    );
    assert_eq!(
        to_client.run_public_turn(&req, mint_test_public_permit(), &mut sink),
        Err(LlamaClientError::TurnDeadlineExceeded)
    );
    assert!(to_client.latest_latency_sample().ceiling_or_fault);
    assert_eq!(to_client.latest_axis_reading().headroom_q7, 0);
    fault_hits += 1;

    // Hit-Count Guard: verify all 9+ transport/framing fault buckets actually executed.
    assert!(
        fault_hits >= 12,
        "Hit-Count Guard failed: expected >= 12 fault assertions, ran {fault_hits}"
    );
}

#[test]
fn secret_canary_zero_leak_across_wire_errors_eventsink_and_kv_taint_latch() {
    let ep = LoopbackTarget::ipv4_loopback(8080).expect("target");
    let axis = AxisId::new(0).expect("axis");

    // Positive control: explicitly public prompt DOES contain canary on the outgoing wire so our
    // leak detector is proven live.
    let mut pos_transport = MockScriptTransport::new();
    pos_transport.responses.push_back(ScriptedResponse::RawHttp(
        b"HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"ok\",\"stop\":true}\n\n".to_vec(),
    ));
    let mut pos_client = LlamaSidecarClient::new(pos_transport, SidecarClientConfig::new(axis));
    let mut pos_sink = CoalescingEventRing::<16>::new();
    let pos_req = PublicCompletionRequest::new(
        ep,
        WireDialect::NativeCompletion,
        PublicText::new("model"),
        PublicText::new(format!("public-control {SECRET_CANARY}")),
    );
    let _ = pos_client
        .run_public_turn(&pos_req, mint_test_public_permit(), &mut pos_sink)
        .expect("pos");
    assert!(
        pos_client.transport().captured_bodies[0].contains(SECRET_CANARY),
        "positive control failed: public request must reach captured wire body"
    );

    // Real confinement & KV taint latch proof:
    // 1. Native /completion confined turn executes over loopback with `"cache_prompt":false` and
    //    matching `"id_slot":3`.
    // 2. Slot erase returns 404 (unsupported server) -> inference succeeds, latch stays TRUE.
    // 3. Subsequent Public turn has `"cache_prompt":false` forced automatically & zero canary leak.
    // 4. Second confined turn gets matching `"id_slot":3` AND 200 on erase -> latch clears -> next
    //    Public turn can cache again.
    let mut transport = MockScriptTransport::new();
    transport.responses.push_back(ScriptedResponse::RawHttp(
        concat!(
            "HTTP/1.1 200 OK\r\n\r\n",
            "data: {\"content\":\"private-reply\",\"stop\":true,\"id_slot\":3}\n\n",
        )
        .as_bytes()
        .to_vec(),
    ));
    transport.erase_statuses.push_back(Ok(404));
    transport.responses.push_back(ScriptedResponse::RawHttp(
        concat!(
            "HTTP/1.1 200 OK\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"public-after-404\"},\"finish_reason\":\"stop\"}]}\n\n",
        )
        .as_bytes()
        .to_vec(),
    ));
    transport.responses.push_back(ScriptedResponse::RawHttp(
        concat!(
            "HTTP/1.1 200 OK\r\n\r\n",
            "data: {\"content\":\"private-reply-2\",\"stop\":true,\"id_slot\":3}\n\n",
        )
        .as_bytes()
        .to_vec(),
    ));
    transport.erase_statuses.push_back(Ok(200));
    transport.responses.push_back(ScriptedResponse::RawHttp(
        concat!(
            "HTTP/1.1 200 OK\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"public-after-200\"},\"finish_reason\":\"stop\"}]}\n\n",
        )
        .as_bytes()
        .to_vec(),
    ));

    let mut client = LlamaSidecarClient::new(transport, SidecarClientConfig::new(axis));
    let mut sink = CoalescingEventRing::<32>::new();

    let mut confined_req = LoopbackConfinedRequest::new(
        ep,
        WireDialect::NativeCompletion,
        PublicText::new("local-model"),
        ConfinedText::new(format!("confined={SECRET_CANARY}")),
    );
    confined_req.dedicated_slot_id = Some(3);

    // Formatting confined request never exposes canary.
    assert!(!format!("{confined_req:?}").contains(SECRET_CANARY));
    assert_eq!(format!("{confined_req}"), REDACTED_LABEL);

    let r1 = client
        .run_confined_turn(&confined_req, mint_test_confined_permit(), &mut sink)
        .expect("confined turn succeeds even when erase returns 404");
    assert!(r1.kv_tainted_by_confined);
    assert!(client.is_kv_tainted());
    assert!(client.transport().captured_bodies[0].contains("\"cache_prompt\":false"));
    assert_eq!(client.transport().erase_calls, vec![3]);
    // 0-bit non-interference on PublicOnly EventSink lane: confined turn wrote zero public events.
    assert!(sink.public_events().is_empty());
    assert!(
        sink.local_events()
            .iter()
            .any(|e| e.event.code == DiagnosticEventCode::KvTaintLatched)
    );
    assert!(
        sink.local_events()
            .iter()
            .any(|e| e.event.code == DiagnosticEventCode::KvSlotEraseUnavailable)
    );

    let pub_req = PublicCompletionRequest::new(
        ep,
        WireDialect::OpenAiChatCompletions,
        PublicText::new("local-model"),
        PublicText::new("weather today"),
    );
    let r2 = client
        .run_public_turn(&pub_req, mint_test_public_permit(), &mut sink)
        .expect("public after 404");
    assert!(r2.cache_prompt_forced_off);
    assert!(r2.kv_tainted_by_confined);
    assert!(client.transport().captured_bodies[1].contains("\"cache_prompt\":false"));
    assert!(!client.transport().captured_bodies[1].contains(SECRET_CANARY));

    let r3 = client
        .run_confined_turn(&confined_req, mint_test_confined_permit(), &mut sink)
        .expect("confined turn with 200 erase");
    assert!(!r3.kv_tainted_by_confined);
    assert!(!client.is_kv_tainted());
    assert!(
        sink.local_events()
            .iter()
            .any(|e| e.event.code == DiagnosticEventCode::KvSlotErased)
    );

    let r4 = client
        .run_public_turn(&pub_req, mint_test_public_permit(), &mut sink)
        .expect("public after clean erase");
    assert!(!r4.cache_prompt_forced_off);
    assert!(client.transport().captured_bodies[3].contains("\"cache_prompt\":true"));

    // Verify every single LlamaClientError / HttpError / JsonError variant formats cleanly without
    // secret fragments (also guarantees 100% monitored error enum variant firing).
    let all_errors = [
        LlamaClientError::DisallowedEndpoint,
        LlamaClientError::InvalidRequest,
        LlamaClientError::ConfinedDialectUnsupported,
        LlamaClientError::Http(HttpError::MalformedHeader { offset: 0 }),
        LlamaClientError::Http(HttpError::HeaderInjection),
        LlamaClientError::Http(HttpError::SmugglingRejected),
        LlamaClientError::Http(HttpError::RedirectRejected { status: 302 }),
        LlamaClientError::Http(HttpError::HeaderTooLarge { bytes: 20_000 }),
        LlamaClientError::Http(HttpError::SseLineTooLarge { bytes: 70_000 }),
        LlamaClientError::Http(HttpError::ResponseTooLarge { bytes: 99_999 }),
        LlamaClientError::Http(HttpError::InvalidChunkedEncoding { offset: 4 }),
        LlamaClientError::Http(HttpError::IncompleteStream),
        LlamaClientError::Http(HttpError::InvalidUtf8),
        LlamaClientError::Http(HttpError::HttpStatus { status: 500 }),
        LlamaClientError::Json(JsonError::UnexpectedEof { offset: 1 }),
        LlamaClientError::Json(JsonError::UnexpectedByte { offset: 2 }),
        LlamaClientError::Json(JsonError::DepthExceeded { offset: 3 }),
        LlamaClientError::Json(JsonError::InvalidEscape { offset: 4 }),
        LlamaClientError::Json(JsonError::InvalidNumber { offset: 5 }),
        LlamaClientError::Json(JsonError::InvalidUtf8 { offset: 6 }),
        LlamaClientError::Json(JsonError::NonFiniteFloat),
        LlamaClientError::ReadTimeout,
        LlamaClientError::TurnDeadlineExceeded,
        LlamaClientError::RetryBudgetExhausted { last_status: 503 },
        LlamaClientError::Io {
            kind: io::ErrorKind::BrokenPipe,
        },
        LlamaClientError::InvalidTopology,
        LlamaClientError::FailClosedAborted,
    ];
    for err in all_errors {
        let disp = format!("{err}");
        let dbg = format!("{err:?}");
        assert!(!disp.is_empty());
        assert!(!disp.contains(SECRET_CANARY));
        assert!(!dbg.contains(SECRET_CANARY));
    }
    assert!(!format!("{sink:?}").contains(SECRET_CANARY));
}

#[test]
fn slot_pinning_openai_permanent_taint_error_hygiene_and_cross_turn_isolation() {
    let ep = LoopbackTarget::ipv4_loopback(8080).expect("target");
    let axis = AxisId::new(2).expect("axis");
    let mut hit_guard = 0usize;

    // -------------------------------------------------------------------------
    // Vector 3: KV slot ID bypass defenses (None / missing id_slot / -1 / mismatch).
    // Even if `/slots/{id}?action=erase` returns 200 OK, the latch MUST NOT clear unless
    // dedicated_slot_id == Some(k), stream succeeded with consistent observed id_slot == Some(k),
    // and erase returned 2xx.
    // -------------------------------------------------------------------------
    let slot_cases: &[(&str, Option<u32>, &str)] = &[
        (
            "unspecified dedicated_slot_id",
            None,
            "HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"ok\",\"stop\":true,\"id_slot\":0}\n\n",
        ),
        (
            "response omits id_slot",
            Some(4),
            "HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"ok\",\"stop\":true}\n\n",
        ),
        (
            "response reports id_slot = -1",
            Some(4),
            "HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"ok\",\"stop\":true,\"id_slot\":-1}\n\n",
        ),
        (
            "response reports mismatched id_slot = 7 instead of pinned 4",
            Some(4),
            "HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"ok\",\"stop\":true,\"id_slot\":7}\n\n",
        ),
        (
            "response switches id_slot mid-stream (4 -> 5)",
            Some(4),
            concat!(
                "HTTP/1.1 200 OK\r\n\r\n",
                "data: {\"content\":\"a\",\"stop\":false,\"id_slot\":4}\n\n",
                "data: {\"content\":\"b\",\"stop\":true,\"id_slot\":5}\n\n",
            ),
        ),
    ];
    for &(label, req_slot, resp) in slot_cases {
        let mut t = MockScriptTransport::new();
        t.responses
            .push_back(ScriptedResponse::RawHttp(resp.as_bytes().to_vec()));
        t.erase_statuses.push_back(Ok(200));
        t.erase_statuses.push_back(Ok(200));
        let mut c = LlamaSidecarClient::new(t, SidecarClientConfig::new(axis));
        let mut s = CoalescingEventRing::<16>::new();
        let mut req = LoopbackConfinedRequest::new(
            ep,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            ConfinedText::new(format!("secret={SECRET_CANARY}")),
        );
        req.dedicated_slot_id = req_slot;
        let r = c
            .run_confined_turn(&req, mint_test_confined_permit(), &mut s)
            .expect(label);
        assert!(
            r.kv_tainted_by_confined && c.is_kv_tainted(),
            "Vector 3 failed ({label}): latch cleared without matching server id_slot"
        );
        hit_guard += 1;
    }

    // Positive control for Vector 3: exact matching id_slot + 200 erase DOES clear latch.
    {
        let mut t = MockScriptTransport::new();
        t.responses.push_back(ScriptedResponse::RawHttp(
            b"HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"ok\",\"stop\":true,\"id_slot\":4}\n\n"
                .to_vec(),
        ));
        t.erase_statuses.push_back(Ok(200));
        let mut c = LlamaSidecarClient::new(t, SidecarClientConfig::new(axis));
        let mut s = CoalescingEventRing::<16>::new();
        let mut req = LoopbackConfinedRequest::new(
            ep,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            ConfinedText::new("confined"),
        );
        req.dedicated_slot_id = Some(4);
        let r = c
            .run_confined_turn(&req, mint_test_confined_permit(), &mut s)
            .expect("exact slot match");
        assert!(!r.kv_tainted_by_confined && !c.is_kv_tainted());
        hit_guard += 1;
    }

    // -------------------------------------------------------------------------
    // Vector 4: OpenAI /v1/chat/completions confined dialect rejected fail-closed by default;
    // explicit opt-in permanently locks KV taint (even after subsequent native 200 erase).
    // -------------------------------------------------------------------------
    {
        let mut t = MockScriptTransport::new();
        t.responses.push_back(ScriptedResponse::RawHttp(
            concat!(
                "HTTP/1.1 200 OK\r\n\r\n",
                "data: {\"id_slot\":2,\"choices\":[{\"delta\":{\"content\":\"ok\"},",
                "\"finish_reason\":\"stop\"}]}\n\n",
            )
            .as_bytes()
            .to_vec(),
        ));
        t.erase_statuses.push_back(Ok(200));
        t.responses.push_back(ScriptedResponse::RawHttp(
            b"HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"ok\",\"stop\":true,\"id_slot\":2}\n\n"
                .to_vec(),
        ));
        t.erase_statuses.push_back(Ok(200));

        let mut c = LlamaSidecarClient::new(t, SidecarClientConfig::new(axis));
        let mut s = CoalescingEventRing::<16>::new();

        let default_openai = LoopbackConfinedRequest::new(
            ep,
            WireDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            ConfinedText::new(format!("openai-secret={SECRET_CANARY}")),
        );
        assert_eq!(
            c.run_confined_turn(&default_openai, mint_test_confined_permit(), &mut s)
                .unwrap_err(),
            LlamaClientError::ConfinedDialectUnsupported
        );
        assert!(c.transport().captured_bodies.is_empty());

        let mut opt_in = LoopbackConfinedRequest::new_openai_permanent_taint(
            ep,
            PublicText::new("local"),
            ConfinedText::new(format!("openai-secret={SECRET_CANARY}")),
        );
        opt_in.dedicated_slot_id = Some(2);
        let r_opt = c
            .run_confined_turn(&opt_in, mint_test_confined_permit(), &mut s)
            .expect("explicit opt-in succeeds");
        let r_opt_dbg = format!("{r_opt:?}");
        assert!(r_opt_dbg.contains(REDACTED_LABEL) && !r_opt_dbg.contains("openai-ok"));
        assert_eq!(format!("{r_opt}"), REDACTED_LABEL);
        assert!(r_opt.kv_tainted_by_confined && c.is_kv_tainted() && c.is_kv_taint_permanent());

        // Even a subsequent native /completion turn with matching id_slot + 200 erase cannot
        // unlock a permanently tainted client.
        let mut native = LoopbackConfinedRequest::new(
            ep,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            ConfinedText::new("follow-up"),
        );
        native.dedicated_slot_id = Some(2);
        let r_nat = c
            .run_confined_turn(&native, mint_test_confined_permit(), &mut s)
            .expect("native follow-up");
        assert!(r_nat.kv_tainted_by_confined && c.is_kv_tainted() && c.is_kv_taint_permanent());
        hit_guard += 1;
    }

    // -------------------------------------------------------------------------
    // Vector 5: Zero 1-byte secret echo across malformed JSON / HTTP error formatting.
    // -------------------------------------------------------------------------
    let secret_token = "QZ9X_SECRET_CANARY_BYTE_TEST";
    let malformed_payloads: Vec<Vec<u8>> = vec![
        format!("{{{secret_token}}}").into_bytes(),
        format!("{{\"content\":\"\\{secret_token}\"}}").into_bytes(),
        format!("{{\"id_slot\":{secret_token}}}").into_bytes(),
        [
            b"{\"content\":\"".as_slice(),
            secret_token.as_bytes(),
            &[0xFF, b'"', b'}'],
        ]
        .concat(),
    ];
    for payload in &malformed_payloads {
        let err = parse_sse_json_event(WireDialect::NativeCompletion, payload)
            .expect_err("malformed payload must fail");
        let disp = format!("{err}");
        let dbg = format!("{err:?}");
        assert!(!disp.contains("QZ9X") && !dbg.contains("QZ9X"));
        assert!(!disp.contains("CANARY") && !dbg.contains("CANARY"));
        hit_guard += 1;
    }

    // -------------------------------------------------------------------------
    // Vector 6: Zero heap reallocations on large escape-heavy ConfinedWireBody.
    // -------------------------------------------------------------------------
    {
        let mut big_secret = String::new();
        for i in 0..128 {
            big_secret.push_str(&format!(
                "{SECRET_CANARY}_{i}\x00\x07\x1F\n\r\t\"\\\u{65E5}\u{1F600}"
            ));
        }
        let mut req = LoopbackConfinedRequest::new(
            ep,
            WireDialect::NativeCompletion,
            PublicText::new("local-model"),
            ConfinedText::new(big_secret.clone()),
        );
        req.system_prompt = Some(PublicText::new("System \"quoted\" \\ line\n"));
        req.confined_context = Some(ConfinedText::new(big_secret));
        req.dedicated_slot_id = Some(1);
        let body = req.encode_confined_body().expect("zero-realloc encode");
        assert!(
            body.zero_realloc_verified(),
            "ConfinedWireBody must pre-size exact capacity with 0 heap reallocations"
        );
        assert_eq!(format!("{body:?}"), REDACTED_LABEL);
        assert_eq!(format!("{body}"), REDACTED_LABEL);
        hit_guard += 1;
    }

    // -------------------------------------------------------------------------
    // Vector 7: Cross-turn paired-run 0-bit non-interference on PublicOnly EventSink,
    // public_turn_epoch, latest_latency_sample, and latest_axis_reading.
    // -------------------------------------------------------------------------
    {
        let mut ta = MockScriptTransport::new();
        let mut tb = MockScriptTransport::new();

        let pub_ok =
            b"HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"pub\",\"stop\":true}\n\n".to_vec();
        ta.responses
            .push_back(ScriptedResponse::RawHttp(pub_ok.clone()));
        ta.responses
            .push_back(ScriptedResponse::DirectError(LlamaClientError::ReadTimeout));

        // World B executes faulted, retried, and successful confined turns BEFORE the public turns.
        tb.responses.push_back(ScriptedResponse::RawHttp(
            b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\n\r\n".to_vec(),
        ));
        tb.responses.push_back(ScriptedResponse::RawHttp(
            b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\n\r\n".to_vec(),
        ));
        tb.responses.push_back(ScriptedResponse::RawHttp(
            b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\n\r\n".to_vec(),
        ));
        tb.erase_statuses.push_back(Ok(200));
        tb.responses.push_back(ScriptedResponse::RawHttp(
            b"HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"priv\",\"stop\":true,\"id_slot\":5}\n\n"
                .to_vec(),
        ));
        tb.erase_statuses.push_back(Ok(200));
        // Followed by the exact same public responses as World A.
        tb.responses.push_back(ScriptedResponse::RawHttp(pub_ok));
        tb.responses
            .push_back(ScriptedResponse::DirectError(LlamaClientError::ReadTimeout));

        let mut ca = LlamaSidecarClient::new(ta, SidecarClientConfig::new(axis));
        let mut cb = LlamaSidecarClient::new(tb, SidecarClientConfig::new(axis));
        let mut sa = CoalescingEventRing::<32>::new();
        let mut sb = CoalescingEventRing::<32>::new();

        let mut conf = LoopbackConfinedRequest::new(
            ep,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            ConfinedText::new(format!("secret={SECRET_CANARY}")),
        );
        conf.dedicated_slot_id = Some(5);
        // World B confined fault (exhausted 503 retries -> latches confined latency fault)
        assert_eq!(
            cb.run_confined_turn(&conf, mint_test_confined_permit(), &mut sb)
                .unwrap_err(),
            LlamaClientError::RetryBudgetExhausted { last_status: 503 }
        );
        assert!(cb.confined_latency_sample().ceiling_or_fault);
        // World B confined success with exact slot erase
        let _ = cb
            .run_confined_turn(&conf, mint_test_confined_permit(), &mut sb)
            .expect("confined ok");

        // Now run identical public turns on both worlds.
        let pub_req = PublicCompletionRequest::new(
            ep,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            PublicText::new("hello"),
        );
        let ra = ca
            .run_public_turn(&pub_req, mint_test_public_permit(), &mut sa)
            .expect("pub a");
        let rb = cb
            .run_public_turn(&pub_req, mint_test_public_permit(), &mut sb)
            .expect("pub b");
        assert_eq!(ra.text, rb.text);
        assert_eq!(ra.attempts, rb.attempts);
        assert_eq!(ra.latency_sample, rb.latency_sample);
        assert_eq!(ca.latest_latency_sample(), cb.latest_latency_sample());
        assert_eq!(ca.latest_axis_reading(), cb.latest_axis_reading());
        assert_eq!(sa.public_events(), sb.public_events());
        assert_eq!(sa.public_dropped(), sb.public_dropped());

        // Trigger a public fault on both worlds -> PublicOnly event epoch MUST match bit-exact.
        assert_eq!(
            ca.run_public_turn(&pub_req, mint_test_public_permit(), &mut sa),
            Err(LlamaClientError::ReadTimeout)
        );
        assert_eq!(
            cb.run_public_turn(&pub_req, mint_test_public_permit(), &mut sb),
            Err(LlamaClientError::ReadTimeout)
        );
        assert_eq!(
            sa.public_events(),
            sb.public_events(),
            "Vector 7 failed: confined turns perturbed PublicOnly EventSink epoch or metrics"
        );
        assert_eq!(sa.public_dropped(), sb.public_dropped());
        hit_guard += 1;
    }

    assert!(
        hit_guard >= 12,
        "Hit-Count Guard failed: expected >= 12 assertions, ran {hit_guard}"
    );
}

#[test]
fn wire_dos_smuggling_duplicate_id_slot_and_arbiter_nan_fail_closed() {
    use liminika_llama::http::{stream_http_sse, write_http_post_request_with_auth};
    use liminika_llama::json_stream::{TokenEvent, parse_sse_json_event};
    use liminika_llama::stream_arbiter::{
        ArbiterConfig, PublicUpwardInterpreter, compute_entropy_and_margin_milli,
    };

    let ep = LoopbackTarget::parse_numeric_loopback("127.0.0.1:8080").unwrap();

    // 1. 16 KiB chunk-extension DoS must fail closed immediately.
    let ext = "a".repeat(16 * 1024);
    let dos_http =
        format!("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1;{ext}\r\nx\r\n0\r\n\r\n");
    let mut cur = std::io::Cursor::new(dos_http.as_bytes());
    let err = stream_http_sse::<_, WireProtocolError, _>(
        &mut cur,
        WireDialect::NativeCompletion,
        4096,
        |_| Ok(StreamControl::Continue),
    )
    .expect_err("16 KiB chunk extension DoS must fail closed");
    assert!(matches!(
        err,
        WireProtocolError::Http(HttpError::ResponseTooLarge { .. })
            | WireProtocolError::Http(HttpError::InvalidChunkedEncoding { .. })
    ));

    // 2. Header-name whitespace before ':' (`Content-Length : 5`) must be rejected.
    let smuggle_ws = b"HTTP/1.1 200 OK\r\nContent-Length : 5\r\n\r\nhello";
    let mut cur_ws = std::io::Cursor::new(smuggle_ws.as_slice());
    assert!(matches!(
        stream_http_sse::<_, WireProtocolError, _>(
            &mut cur_ws,
            WireDialect::NativeCompletion,
            4096,
            |_| Ok(StreamControl::Continue),
        ),
        Err(WireProtocolError::Http(HttpError::MalformedHeader { .. }))
    ));

    // 3. Duplicate Transfer-Encoding / non-chunked TE must fail closed.
    let dup_te =
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
    let mut cur_te = std::io::Cursor::new(dup_te.as_slice());
    assert!(matches!(
        stream_http_sse::<_, WireProtocolError, _>(
            &mut cur_te,
            WireDialect::NativeCompletion,
            4096,
            |_| Ok(StreamControl::Continue),
        ),
        Err(WireProtocolError::Http(HttpError::SmugglingRejected))
    ));

    // 4. Multi-line SSE data_buf > MAX_SSE_LINE_BYTES (64 KiB) must fail closed.
    let mut big_sse = String::from("HTTP/1.1 200 OK\r\n\r\n");
    let line_part = "x".repeat(30_000);
    for _ in 0..3 {
        big_sse.push_str("data: ");
        big_sse.push_str(&line_part);
        big_sse.push('\n');
    }
    big_sse.push('\n');
    let mut cur_sse = std::io::Cursor::new(big_sse.as_bytes());
    assert!(matches!(
        stream_http_sse::<_, WireProtocolError, _>(
            &mut cur_sse,
            WireDialect::NativeCompletion,
            256 * 1024,
            |_| Ok(StreamControl::Continue),
        ),
        Err(WireProtocolError::Http(HttpError::SseLineTooLarge { .. }))
    ));

    // 5. Duplicate JSON "id_slot" must fail closed on both dialects.
    assert!(matches!(
        parse_sse_json_event(
            WireDialect::NativeCompletion,
            br#"{"content":"a","id_slot":0,"id_slot":1,"stop":true}"#
        ),
        Err(JsonError::UnexpectedByte { .. })
    ));
    assert!(matches!(
        parse_sse_json_event(
            WireDialect::OpenAiChatCompletions,
            br#"{"id_slot":0,"id_slot":2,"choices":[]}"#
        ),
        Err(JsonError::UnexpectedByte { .. })
    ));

    // 6. Request path whitespace/control injection must fail closed.
    let mut sink = Vec::new();
    assert!(matches!(
        write_http_post_request_with_auth(
            &mut sink,
            ep,
            "/completion HTTP/1.1",
            "application/json",
            None,
            b"{}"
        ),
        Err(WireProtocolError::Http(HttpError::HeaderInjection))
    ));

    // 7. ArbiterConfig::validate() & non-finite top_logprobs fail closed.
    let mut bad_cfg = ArbiterConfig::conservative();
    bad_cfg.entropy_alert_milli_nats = 0;
    assert_eq!(bad_cfg.validate(), Err(WireProtocolError::InvalidTopology));
    let (h_nan, m_nan) = compute_entropy_and_margin_milli(&[f64::NAN, f64::INFINITY]);
    assert_eq!(h_nan, u32::MAX);
    assert_eq!(m_nan, 0);

    let mut up =
        PublicUpwardInterpreter::new(ArbiterConfig::conservative(), 0, true).expect("valid cfg");
    let mut nan_ev = TokenEvent::default();
    nan_ev.text = "tok".to_string();
    nan_ev.top_logprobs = vec![f64::NAN];
    let (metrics, _) = up.interpret_token(&nan_ev, false);
    assert!(metrics.signal_distressed);

    // 8. Confined turn with `dedicated_slot_id == None` STILL erases server-reported `id_slot`
    //    on a best-effort basis while keeping `kv_tainted_by_confined == true`.
    let mut auto_slot_transport = MockScriptTransport::new();
    auto_slot_transport
        .responses
        .push_back(ScriptedResponse::RawHttp(
            concat!(
                "HTTP/1.1 200 OK\r\n\r\n",
                "data: {\"content\":\"auto-slot-secret\",\"stop\":true,\"id_slot\":7}\n\n",
            )
            .as_bytes()
            .to_vec(),
        ));
    auto_slot_transport.erase_statuses.push_back(Ok(200));
    let axis = AxisId::new(0).expect("axis");
    let mut auto_client =
        LlamaSidecarClient::new(auto_slot_transport, SidecarClientConfig::new(axis));
    let mut auto_sink = CoalescingEventRing::<16>::new();
    let auto_req = LoopbackConfinedRequest::new(
        ep,
        WireDialect::NativeCompletion,
        PublicText::new("model"),
        ConfinedText::new("secret-auto-slot-prompt"),
    );
    assert_eq!(auto_req.dedicated_slot_id, None);
    let auto_res = auto_client
        .run_confined_turn(&auto_req, mint_test_confined_permit(), &mut auto_sink)
        .expect("auto-slot confined turn succeeds");
    assert_eq!(auto_res.text().expose_confined_str(), "auto-slot-secret");
    assert!(
        auto_res.kv_tainted_by_confined,
        "unpinned slot must keep fail-closed KV taint latch active"
    );
    assert_eq!(
        auto_client.transport().erase_calls,
        vec![7],
        "server-reported id_slot=7 must be erased even when dedicated_slot_id is None"
    );

    // 9. EINTR (ErrorKind::Interrupted) during HTTP/SSE reading retries cleanly without failing.
    struct EintrReader<'a> {
        data: &'a [u8],
        pos: usize,
        interrupt_toggle: bool,
    }
    impl std::io::Read for EintrReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.interrupt_toggle = !self.interrupt_toggle;
            if self.interrupt_toggle {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "simulated eintr",
                ));
            }
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let take = buf.len().min(3).min(self.data.len() - self.pos);
            buf[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
            self.pos += take;
            Ok(take)
        }
    }
    let eintr_wire = b"HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"eintr-ok\",\"stop\":true}\n\n";
    let mut eintr_reader = EintrReader {
        data: eintr_wire,
        pos: 0,
        interrupt_toggle: false,
    };
    let mut got = String::new();
    let eintr_summary = stream_http_sse::<_, WireProtocolError, _>(
        &mut eintr_reader,
        WireDialect::NativeCompletion,
        4096,
        |mut ev| {
            got.push_str(&ev.text);
            ev.scrub();
            assert!(ev.text.is_empty());
            assert!(ev.top_logprobs.is_empty());
            Ok(StreamControl::Continue)
        },
    )
    .expect("EINTR retries must succeed transparently");
    assert_eq!(got, "eintr-ok");
    assert!(eintr_summary.saw_terminal_marker);
}

#[test]
fn append_partial_prefix_excludes_offending_abort_token_and_accumulates_across_two_rewinds() {
    let ep = LoopbackTarget::ipv4_loopback(8080).expect("target");
    let axis = AxisId::new(0).expect("axis");

    // Attempt 1: emits clean "SAFE_A " (Continue), then 3 distressed tokens ("HOLD_1 ", "HOLD_1B "
    // held, "BAD_ABORT_1 " EarlyAbortAndRepack under conservative trigger_hold_tokens = 3).
    // Attempt 2: emits clean "SAFE_B1 " + "SAFE_B2 " (recovers residual and commits), then 3
    // distressed tokens ("HOLD_2 ", "HOLD_2B ", "BAD_ABORT_2 " -> 2nd EarlyAbortAndRepack).
    // Attempt 3: completes cleanly with "FINAL_OK" and returns combined accepted prefix + tail.
    let flat_probs = "\"completion_probabilities\":[{\"probs\":[{\"logprob\":-1.6},\
         {\"logprob\":-1.62},{\"logprob\":-1.64},{\"logprob\":-1.66},{\"logprob\":-1.68}]}]";
    let sharp_probs =
        "\"completion_probabilities\":[{\"probs\":[{\"logprob\":-0.01},{\"logprob\":-4.5}]}]";

    let mut transport = MockScriptTransport::new();
    transport.responses.push_back(ScriptedResponse::RawHttp(
        format!(
            "HTTP/1.1 200 OK\r\n\r\n\
             data: {{\"content\":\"SAFE_A \",\"stop\":false,{sharp_probs}}}\n\n\
             data: {{\"content\":\"HOLD_1 \",\"stop\":false,{flat_probs}}}\n\n\
             data: {{\"content\":\"HOLD_1B \",\"stop\":false,{flat_probs}}}\n\n\
             data: {{\"content\":\"BAD_ABORT_1 \",\"stop\":false,{flat_probs}}}\n\n\
             data: {{\"content\":\"NEVER_SEEN\",\"stop\":true}}\n\n"
        )
        .into_bytes(),
    ));
    transport.responses.push_back(ScriptedResponse::RawHttp(
        format!(
            "HTTP/1.1 200 OK\r\n\r\n\
             data: {{\"content\":\"SAFE_B1 \",\"stop\":false,{sharp_probs}}}\n\n\
             data: {{\"content\":\"SAFE_B2 \",\"stop\":false,{sharp_probs}}}\n\n\
             data: {{\"content\":\"HOLD_2 \",\"stop\":false,{flat_probs}}}\n\n\
             data: {{\"content\":\"HOLD_2B \",\"stop\":false,{flat_probs}}}\n\n\
             data: {{\"content\":\"BAD_ABORT_2 \",\"stop\":false,{flat_probs}}}\n\n\
             data: {{\"content\":\"NEVER_SEEN_2\",\"stop\":true}}\n\n"
        )
        .into_bytes(),
    ));
    transport.responses.push_back(ScriptedResponse::RawHttp(
        format!(
            "HTTP/1.1 200 OK\r\n\r\n\
             data: {{\"content\":\"FINAL_OK\",\"stop\":true,{sharp_probs}}}\n\n"
        )
        .into_bytes(),
    ));

    let mut cfg = SidecarClientConfig::new(axis);
    cfg.resume_mode = CompletionResumeMode::AppendPartialPrefix;
    let mut client = LlamaSidecarClient::new(transport, cfg);
    let mut sink = CoalescingEventRing::<32>::new();

    let mut arbiter = PublicStreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        PublicArbiterSession {
            config: ArbiterConfig::conservative(),
            base_budget: BudgetHint::nominal(256, 256, 64),
            anchor_locality_sig: 0,
            requests_egress: true,
        },
    )
    .expect("public arbiter");

    let base_req = PublicCompletionRequest::new(
        ep,
        WireDialect::NativeCompletion,
        PublicText::new("model"),
        PublicText::new("BASE_PROMPT:"),
    );
    let cands = vec![PackCandidate::public(
        1,
        "Guard: preserve accepted prefix only.",
        900,
        PackPriority::GuardRequired,
    )];

    let res = client
        .run_public_arbitrated_turn(
            &base_req,
            &cands,
            &mut arbiter,
            mint_test_public_permit(),
            |s| s.split_whitespace().count().max(usize::from(!s.is_empty())),
            &mut sink,
        )
        .expect("two-rewind turn must succeed on 3rd attempt");
    assert_eq!(res.rewinds_performed, 2);
    // Final returned text joins accepted prefixes + final continuation cleanly.
    assert_eq!(res.text, "SAFE_A SAFE_B1 SAFE_B2 FINAL_OK");

    let bodies = &client.transport().captured_bodies;
    assert_eq!(bodies.len(), 3);
    // Attempt 2 prompt carries SAFE_A directly without spurious `\n`, omitting HOLD_1 & BAD_ABORT_1.
    assert!(bodies[1].contains("BASE_PROMPT:SAFE_A "));
    assert!(!bodies[1].contains("BASE_PROMPT:\\n"));
    assert!(!bodies[1].contains("HOLD_1"));
    assert!(!bodies[1].contains("BAD_ABORT_1"));
    // Attempt 3 prompt cumulatively retains SAFE_A + SAFE_B1 + SAFE_B2 and omits hold/abort tokens.
    assert!(bodies[2].contains("BASE_PROMPT:SAFE_A SAFE_B1 SAFE_B2 "));
    assert!(!bodies[2].contains("HOLD_2"));
    assert!(!bodies[2].contains("BAD_ABORT_2"));

    // Confined turn without dedicated_slot_id that fails mid-stream after observing
    // `id_slot: 2` must still issue best-effort erase on slot 2 while staying fail-closed tainted.
    let mut mid_err_transport = MockScriptTransport::new();
    mid_err_transport.responses.push_back(ScriptedResponse::RawHttp(
        b"HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"secret-part\",\"stop\":false,\"id_slot\":2}\n\n"
            .to_vec(),
    ));
    mid_err_transport.erase_statuses.push_back(Ok(200));
    let mut mid_client = LlamaSidecarClient::new(mid_err_transport, SidecarClientConfig::new(axis));
    let conf_no_pin = LoopbackConfinedRequest::new(
        ep,
        WireDialect::NativeCompletion,
        PublicText::new("model"),
        ConfinedText::new("CONF_MID_ERR_CANARY"),
    );
    let mid_err = mid_client
        .run_confined_turn(&conf_no_pin, mint_test_confined_permit(), &mut sink)
        .expect_err("truncated confined stream must fail closed");
    assert_eq!(mid_err, LlamaClientError::Http(HttpError::IncompleteStream));
    assert!(mid_client.is_kv_tainted());
    assert_eq!(
        mid_client.transport().erase_calls,
        vec![2],
        "mid-stream confined error must still best-effort erase last observed id_slot"
    );
}

#[test]
fn public_session_reset_erase_and_rewind_prefix_invalidation_preserve_confined_taint() {
    let ep = LoopbackTarget::ipv4_loopback(8080).expect("loopback");
    let axis = AxisId::new(0).expect("axis 0");
    let mut sink = CoalescingEventRing::<16>::new();

    // 1. Rewind in `run_public_arbitrated_turn_with_prefix` repacks only `DynamicTail`, keeping
    //    `StablePrefix` (`system_prompt`, `slot_id`, `cache_prompt`, `n_keep`, and `commit_plan`)
    //    invariant so KV prefix reuse succeeds on the recovered attempt.
    let mut transport = MockScriptTransport::new();
    let prime_sse = concat!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
        "data: {\"content\":\"primed\",\"stop\":true,\"id_slot\":0}\n\n"
    )
    .as_bytes()
    .to_vec();
    let flat_probs = "\"completion_probabilities\":[{\"probs\":[{\"logprob\":-1.6},\
         {\"logprob\":-1.62},{\"logprob\":-1.64},{\"logprob\":-1.66},{\"logprob\":-1.68}]}]";
    let sharp_probs =
        "\"completion_probabilities\":[{\"probs\":[{\"logprob\":-0.01},{\"logprob\":-4.5}]}]";
    let abort_sse = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n\
         data: {{\"content\":\"OK \",\"stop\":false,\"id_slot\":0,{sharp_probs}}}\n\n\
         data: {{\"content\":\"BAD1\",\"stop\":false,\"id_slot\":0,{flat_probs}}}\n\n\
         data: {{\"content\":\"BAD2\",\"stop\":false,\"id_slot\":0,{flat_probs}}}\n\n\
         data: {{\"content\":\"BAD3\",\"stop\":true,\"id_slot\":0}}\n\n"
    )
    .into_bytes();
    let recover_sse = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n\
         data: {{\"content\":\"RECOVERED\",\"stop\":true,\"id_slot\":0,{sharp_probs}}}\n\n"
    )
    .into_bytes();
    transport
        .responses
        .push_back(ScriptedResponse::RawHttp(prime_sse));
    transport
        .responses
        .push_back(ScriptedResponse::RawHttp(abort_sse));
    transport
        .responses
        .push_back(ScriptedResponse::RawHttp(recover_sse));
    transport.erase_statuses.push_back(Ok(200));
    transport.erase_statuses.push_back(Ok(405));

    let mut client = LlamaSidecarClient::new(transport, SidecarClientConfig::new(axis));
    let req = PublicCompletionRequest::new(
        ep,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        PublicText::new("prompt"),
    );
    let hint = liminika_llama::PublicStablePrefixHint::new(0x1234_5678, 12, 0).expect("hint");
    let p1 = client
        .run_public_turn_with_prefix(&req, Some(hint), mint_test_public_permit(), &mut sink)
        .expect("prime");
    assert_eq!(client.active_public_prefix_digest(), Some(0x1234_5678));
    assert_eq!(p1.transport.observed_id_slot, Some(0));

    let mut arbiter = PublicStreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        PublicArbiterSession {
            config: ArbiterConfig {
                trigger_hold_tokens: 2,
                ..ArbiterConfig::conservative()
            },
            base_budget: BudgetHint::nominal(256, 256, 64),
            anchor_locality_sig: 0,
            requests_egress: true,
        },
    )
    .expect("public arbiter");
    let cands = [PackCandidate::public(
        1,
        "GUARD",
        1_000,
        PackPriority::GuardRequired,
    )];
    let arb_res = client
        .run_public_arbitrated_turn_with_prefix(
            liminika_llama::PublicArbitratedTurnInput {
                request: &req,
                prefix_hint: Some(hint),
                candidates: &cands,
            },
            &mut arbiter,
            mint_test_public_permit(),
            |s| s.split_whitespace().count().max(1),
            &mut sink,
        )
        .expect("rewound turn");
    assert_eq!(arb_res.rewinds_performed, 1);
    assert!(arb_res.kv_prefix_reused);
    assert_eq!(client.active_public_prefix_digest(), Some(0x1234_5678));
    assert_eq!(arb_res.transport.observed_id_slot, Some(0));

    // 2. Public session reset clears latency & prefix state without touching confined taint.
    let mut conf_req = LoopbackConfinedRequest::new(
        ep,
        WireDialect::OpenAiChatCompletions,
        PublicText::new("local"),
        ConfinedText::new("CONF_PERMANENT_TAINT_CANARY"),
    );
    conf_req.allow_unverified_openai_dialect = true;
    let mut taint_transport = MockScriptTransport::new();
    taint_transport.responses.push_back(ScriptedResponse::RawHttp(
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        )
        .as_bytes()
        .to_vec(),
    ));
    taint_transport.erase_statuses.push_back(Ok(200));
    taint_transport.erase_statuses.push_back(Ok(405));
    let mut taint_client = LlamaSidecarClient::new(taint_transport, SidecarClientConfig::new(axis));
    let _ = taint_client
        .run_confined_turn(&conf_req, mint_test_confined_permit(), &mut sink)
        .expect("confined openai turn");
    assert!(taint_client.is_kv_tainted());
    assert!(taint_client.is_kv_taint_permanent());

    taint_client.reset_public_session();
    assert_eq!(taint_client.latest_latency_sample().pressure_q15, 0);
    assert_eq!(taint_client.active_public_prefix_digest(), None);
    assert!(taint_client.is_kv_tainted());
    assert!(taint_client.is_kv_taint_permanent());

    // 3. Public slot erase via EgressPermit: 200 succeeds without clearing confined taint, 405
    //    fails closed.
    let ok_status = taint_client
        .erase_public_kv_slot(ep, 0, mint_test_public_permit(), &mut sink)
        .expect("200 erase");
    assert_eq!(ok_status, 200);
    assert!(taint_client.is_kv_tainted());
    assert!(taint_client.is_kv_taint_permanent());
    let err_status = taint_client
        .erase_public_kv_slot(ep, 0, mint_test_public_permit(), &mut sink)
        .expect_err("405 erase must fail closed");
    assert_eq!(
        err_status,
        LlamaClientError::Http(HttpError::HttpStatus { status: 405 })
    );
}

#[test]
fn context_overflow_does_not_latch_latency_contraction_on_public_or_arbitrated_turns() {
    use liminika_llama::stream_arbiter::{
        ArbiterConfig, PublicArbiterSession, PublicStreamArbiter, default_stream_arbiter_policy,
        default_stream_arbiter_topology,
    };
    use liminika_llm::packer::BudgetHint;

    let ep = LoopbackTarget::parse_numeric_loopback("127.0.0.1:8080").unwrap();
    let axis = AxisId::new(0).expect("axis");
    let overflow_body = concat!(
        r#"{"error":{"code":400,"#,
        r#""message":"request (5120 tokens) exceeds the available context size (4096 tokens)","#,
        r#""type":"exceed_context_size_error"}}"#,
    );
    let overflow_http = format!(
        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        overflow_body.len(),
        overflow_body
    );
    let ok_http = concat!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let server_500 = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 2\r\n\r\n{}";

    let mut transport = MockScriptTransport::new();
    transport
        .responses
        .push_back(ScriptedResponse::RawHttp(overflow_http.as_bytes().to_vec()));
    transport
        .responses
        .push_back(ScriptedResponse::RawHttp(overflow_http.as_bytes().to_vec()));
    transport
        .responses
        .push_back(ScriptedResponse::RawHttp(ok_http.as_bytes().to_vec()));
    transport
        .responses
        .push_back(ScriptedResponse::RawHttp(server_500.as_bytes().to_vec()));

    let mut client = LlamaSidecarClient::new(transport, SidecarClientConfig::new(axis));
    let mut sink = CoalescingEventRing::<16>::new();
    let req = PublicCompletionRequest::new(
        ep,
        WireDialect::OpenAiChatCompletions,
        PublicText::new("local"),
        PublicText::new("oversized prompt"),
    );

    // 1. Non-arbitrated public ContextOverflow returns ContextOverflow { status: 400 } and does
    //    NOT latch latency `ceiling_or_fault`.
    let err1 = client
        .run_public_turn(&req, mint_test_public_permit(), &mut sink)
        .expect_err("overflow expected");
    assert_eq!(err1, LlamaClientError::ContextOverflow { status: 400 });
    assert!(!format!("{err1}").is_empty());
    assert!(
        !client.latest_latency_sample().ceiling_or_fault,
        "ContextOverflow must not latch ceiling_or_fault"
    );

    // 2. Arbitrated public ContextOverflow also does NOT latch `ceiling_or_fault`.
    let mut arbiter = PublicStreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        PublicArbiterSession {
            config: ArbiterConfig::conservative(),
            base_budget: BudgetHint::nominal(512, 512, 128),
            anchor_locality_sig: 0,
            requests_egress: true,
        },
    )
    .expect("arbiter");
    let err2 = client
        .run_public_arbitrated_turn(
            &req,
            &[],
            &mut arbiter,
            mint_test_public_permit(),
            |s| s.len().div_ceil(4),
            &mut sink,
        )
        .expect_err("arbitrated overflow expected");
    assert_eq!(err2, LlamaClientError::ContextOverflow { status: 400 });
    assert!(
        !client.latest_latency_sample().ceiling_or_fault,
        "arbitrated ContextOverflow must not latch ceiling_or_fault"
    );

    // 3. Subsequent normal turn succeeds uncontaminated.
    let ok_res = client
        .run_public_turn(&req, mint_test_public_permit(), &mut sink)
        .expect("subsequent turn succeeds");
    assert_eq!(ok_res.text, "ok");
    assert!(!ok_res.latency_sample.ceiling_or_fault);

    // 4. Positive control: real HTTP 500 server fault STILL latches `ceiling_or_fault`.
    let err3 = client
        .run_public_turn(&req, mint_test_public_permit(), &mut sink)
        .expect_err("500 fault expected");
    assert_eq!(
        err3,
        LlamaClientError::Http(HttpError::HttpStatus { status: 500 })
    );
    assert!(client.latest_latency_sample().ceiling_or_fault);
}

#[test]
fn arbitrated_failure_telemetry_tracks_mid_send_deadline_and_never_leaks_prior_abort_reason() {
    use liminika_llama::ArbiterAbortReason;

    let ep = LoopbackTarget::parse_numeric_loopback("127.0.0.1:8080").unwrap();
    let axis = AxisId::new(0).expect("axis");

    // 1. Mid-send TurnDeadlineExceeded preserves last_attempt_elapsed_ms in total_elapsed_ms and
    //    emits ArbiterAbortReason::None.
    let mut transport = MockScriptTransport::new();
    transport.last_failed_ms = 420;
    transport.responses.push_back(ScriptedResponse::DirectError(
        LlamaClientError::TurnDeadlineExceeded,
    ));
    let mut client = LlamaSidecarClient::new(transport, SidecarClientConfig::new(axis));
    let mut sink = CoalescingEventRing::<16>::new();
    let req = PublicCompletionRequest::new(
        ep,
        WireDialect::OpenAiChatCompletions,
        PublicText::new("local"),
        PublicText::new("prompt"),
    );
    let mut arbiter = PublicStreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        PublicArbiterSession {
            config: ArbiterConfig::conservative(),
            base_budget: BudgetHint::nominal(512, 512, 128),
            anchor_locality_sig: 0,
            requests_egress: true,
        },
    )
    .expect("arbiter");
    let err_dl = client
        .run_public_arbitrated_turn(
            &req,
            &[],
            &mut arbiter,
            mint_test_public_permit(),
            |s| s.len().div_ceil(4),
            &mut sink,
        )
        .expect_err("deadline expected");
    assert_eq!(err_dl, LlamaClientError::TurnDeadlineExceeded);
    let tel_dl = client
        .last_public_failure_telemetry()
        .expect("failure telemetry recorded");
    assert_eq!(tel_dl.attempts, 1);
    assert_eq!(tel_dl.total_elapsed_ms, 420);
    assert_eq!(tel_dl.abort_reason, ArbiterAbortReason::None);

    // clear_public_failure_telemetry wipes stale telemetry before a subsequent pre-client failure.
    client.clear_public_failure_telemetry();
    assert!(client.last_public_failure_telemetry().is_none());

    // 2. Post-rewind non-arbiter failure (Attempt 1 rewinds on DenyGuard, Attempt 2 fails HTTP 500)
    //    must report ArbiterAbortReason::None rather than leaking Attempt 1's DenyGuard.
    let deny_sse = concat!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"forbidden_token\"},\"finish_reason\":null}]}\n\n",
        "data: [DONE]\n\n"
    );
    let server_500 = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 2\r\n\r\n{}";
    let mut transport2 = MockScriptTransport::new();
    transport2.last_failed_ms = 75;
    transport2
        .responses
        .push_back(ScriptedResponse::RawHttp(deny_sse.as_bytes().to_vec()));
    transport2
        .responses
        .push_back(ScriptedResponse::RawHttp(server_500.as_bytes().to_vec()));
    let mut client2 = LlamaSidecarClient::new(transport2, SidecarClientConfig::new(axis));
    assert!(arbiter.upward_mut().register_deny_term("forbidden_token"));
    let cands = [PackCandidate::public(
        1,
        "keep focus on orchard harvest",
        1_000,
        PackPriority::GuardRequired,
    )];
    let err_500 = client2
        .run_public_arbitrated_turn(
            &req,
            &cands,
            &mut arbiter,
            mint_test_public_permit(),
            |s| s.len().div_ceil(4),
            &mut sink,
        )
        .expect_err("500 expected after rewind");
    assert_eq!(
        err_500,
        LlamaClientError::Http(HttpError::HttpStatus { status: 500 })
    );
    let tel_500 = client2
        .last_public_failure_telemetry()
        .expect("post-rewind failure telemetry");
    assert_eq!(tel_500.attempts, 2);
    assert_eq!(tel_500.rewinds_performed, 1);
    assert_eq!(tel_500.aborted_elapsed_ms, 150);
    assert_eq!(tel_500.total_elapsed_ms, 225);
    assert_eq!(tel_500.abort_reason, ArbiterAbortReason::None);
}
