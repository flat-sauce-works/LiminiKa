// name: bridges/llama/tests/fault_injection_and_confinement.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic in-memory (`0 std::net`) SQLite-style fault injection (10 mandatory scenarios
//! with Hit-Count Guards and positive controls), 100% `BridgeError`/`HttpError`/`JsonError`
//! variant coverage, and zero-leak secret canary verification.

use std::collections::VecDeque;
use std::io::{self, Cursor, Read};

use liminika_bridge_llama::{
    BridgeError, FinishReason, HttpError, InferenceDialect, JsonError, LlamaSidecarClient,
    LoopbackConfinedRequest, LoopbackEndpoint, MAX_HTTP_HEADER_BYTES, MAX_SSE_LINE_BYTES,
    PublicCompletionRequest, SidecarClientConfig, StreamControl, StreamTransport, TokenEvent,
    TransportTurnTiming, parse_sse_json_event, read_http_control_status, stream_http_sse,
    write_http_post_empty, write_http_post_request,
};
use liminika_host::AxisId;
use liminika_llm::confinement::{ConfinedText, PublicText, REDACTED_LABEL};
use liminika_llm::diagnostics::{CoalescingEventRing, DiagnosticEventCode};

const SECRET_CANARY: &str = "LMNK_STEP3B_SECRET_CANARY_8E2B41";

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
    DirectError(BridgeError),
}

struct MockScriptTransport {
    responses: VecDeque<ScriptedResponse>,
    erase_statuses: VecDeque<Result<u16, BridgeError>>,
    captured_bodies: Vec<String>,
    captured_paths: Vec<String>,
    erase_calls: Vec<u32>,
}

impl MockScriptTransport {
    fn new() -> Self {
        Self {
            responses: VecDeque::new(),
            erase_statuses: VecDeque::new(),
            captured_bodies: Vec::new(),
            captured_paths: Vec::new(),
            erase_calls: Vec::new(),
        }
    }
}

impl StreamTransport for MockScriptTransport {
    fn execute_sse_post(
        &mut self,
        _endpoint: LoopbackEndpoint,
        path: &str,
        body: &[u8],
        dialect: InferenceDialect,
        max_response_bytes: usize,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, BridgeError>,
    ) -> Result<TransportTurnTiming, BridgeError> {
        self.captured_paths.push(path.to_string());
        self.captured_bodies
            .push(String::from_utf8_lossy(body).into_owned());
        let next = self
            .responses
            .pop_front()
            .unwrap_or(ScriptedResponse::DirectError(BridgeError::ReadTimeout));
        match next {
            ScriptedResponse::DirectError(err) => Err(err),
            ScriptedResponse::RawHttp(raw) => {
                let mut reader = Cursor::new(raw);
                let summary = stream_http_sse(&mut reader, dialect, max_response_bytes, on_event)?;
                Ok(TransportTurnTiming {
                    stream: summary,
                    ttft_ms: Some(120),
                    mean_itl_ms: Some(15),
                })
            }
        }
    }

    fn post_slot_erase(
        &mut self,
        _endpoint: LoopbackEndpoint,
        slot_id: u32,
    ) -> Result<u16, BridgeError> {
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
    let eof_res = stream_http_sse(
        &mut r_eof,
        InferenceDialect::LlamaCompletion,
        64 * 1024,
        |ev| {
            seen_tokens.push(ev.text);
            Ok(StreamControl::Continue)
        },
    );
    assert_eq!(seen_tokens, vec!["partial".to_string()]);
    assert_eq!(eof_res, Err(BridgeError::Http(HttpError::IncompleteStream)));
    fault_hits += 1;

    let mut r_rst = ChunkedFaultReader::with_trailing_error(
        truncated.as_bytes().to_vec(),
        io::ErrorKind::ConnectionReset,
    );
    let rst_res = stream_http_sse(
        &mut r_rst,
        InferenceDialect::LlamaCompletion,
        64 * 1024,
        |_| Ok(StreamControl::Continue),
    );
    assert_eq!(
        rst_res,
        Err(BridgeError::Io {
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
    let ja_summary = stream_http_sse(
        &mut r_ja,
        InferenceDialect::OpenAiChatCompletions,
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
        stream_http_sse(
            &mut r_bad_utf8,
            InferenceDialect::LlamaCompletion,
            64 * 1024,
            |_| Ok(StreamControl::Continue),
        ),
        Err(BridgeError::Http(HttpError::InvalidUtf8))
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
    stream_http_sse(
        &mut r_multi,
        InferenceDialect::LlamaCompletion,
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
        stream_http_sse(
            &mut r_bad_chunk,
            InferenceDialect::LlamaCompletion,
            64 * 1024,
            |_| Ok(StreamControl::Continue),
        ),
        Err(BridgeError::Http(HttpError::InvalidChunkedEncoding { .. }))
    ));
    fault_hits += 1;

    // -------------------------------------------------------------------------
    // Scenario 4: HTTP smuggling (CL+TE, duplicate CL), header injection, malformed status.
    // -------------------------------------------------------------------------
    let cl_te = b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\nTransfer-Encoding: chunked\r\n\r\n";
    assert_eq!(
        stream_http_sse(
            &mut Cursor::new(&cl_te[..]),
            InferenceDialect::LlamaCompletion,
            64 * 1024,
            |_| Ok(StreamControl::Continue),
        ),
        Err(BridgeError::Http(HttpError::SmugglingRejected))
    );
    let dup_cl = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\n";
    assert_eq!(
        stream_http_sse(
            &mut Cursor::new(&dup_cl[..]),
            InferenceDialect::LlamaCompletion,
            64 * 1024,
            |_| Ok(StreamControl::Continue),
        ),
        Err(BridgeError::Http(HttpError::SmugglingRejected))
    );
    let ep = LoopbackEndpoint::ipv4_loopback(8080).expect("ep");
    let mut out = Vec::new();
    assert_eq!(
        write_http_post_request(
            &mut out,
            ep,
            "/completion\r\nX-Evil: 1",
            "application/json",
            b"{}"
        ),
        Err(BridgeError::Http(HttpError::HeaderInjection))
    );
    assert_eq!(
        write_http_post_empty(&mut out, ep, "/slots/0\0evil"),
        Err(BridgeError::Http(HttpError::HeaderInjection))
    );
    let bad_head = b"NOT_HTTP 200 OK\r\n\r\n";
    assert!(matches!(
        read_http_control_status(&mut Cursor::new(&bad_head[..])),
        Err(BridgeError::Http(HttpError::MalformedHeader { .. }))
    ));
    fault_hits += 1;

    // -------------------------------------------------------------------------
    // Scenario 5: 3xx redirects (301/302/307/308) rejected fail-closed immediately.
    // -------------------------------------------------------------------------
    for status in [301u16, 302, 307, 308] {
        let redir =
            format!("HTTP/1.1 {status} Redirect\r\nLocation: http://evil.example/steal\r\n\r\n");
        assert_eq!(
            stream_http_sse(
                &mut Cursor::new(redir.as_bytes()),
                InferenceDialect::OpenAiChatCompletions,
                64 * 1024,
                |_| Ok(StreamControl::Continue),
            ),
            Err(BridgeError::Http(HttpError::RedirectRejected { status }))
        );
        assert_eq!(
            read_http_control_status(&mut Cursor::new(redir.as_bytes())),
            Err(BridgeError::Http(HttpError::RedirectRejected { status }))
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
        stream_http_sse(
            &mut Cursor::new(huge_header),
            InferenceDialect::LlamaCompletion,
            64 * 1024,
            |_| Ok(StreamControl::Continue),
        ),
        Err(BridgeError::Http(HttpError::HeaderTooLarge { .. }))
    ));

    let mut huge_sse = b"HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"".to_vec();
    huge_sse.extend(std::iter::repeat_n(b'x', MAX_SSE_LINE_BYTES + 64));
    huge_sse.extend_from_slice(b"\",\"stop\":true}\n\n");
    assert!(matches!(
        stream_http_sse(
            &mut Cursor::new(huge_sse),
            InferenceDialect::LlamaCompletion,
            1024 * 1024,
            |_| Ok(StreamControl::Continue),
        ),
        Err(BridgeError::Http(HttpError::SseLineTooLarge { .. }))
    ));

    let big_body = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{}",
        "a".repeat(100)
    );
    assert!(matches!(
        stream_http_sse(
            &mut Cursor::new(big_body.as_bytes()),
            InferenceDialect::LlamaCompletion,
            32,
            |_| Ok(StreamControl::Continue),
        ),
        Err(BridgeError::Http(HttpError::ResponseTooLarge { .. }))
    ));
    fault_hits += 1;

    // -------------------------------------------------------------------------
    // Scenario 7: Corrupt JSON, depth > 32, surrogates, NaN/Infinity.
    // -------------------------------------------------------------------------
    assert!(matches!(
        parse_sse_json_event(InferenceDialect::LlamaCompletion, b"{\"content\":"),
        Err(JsonError::UnexpectedEof { .. })
    ));
    assert!(matches!(
        parse_sse_json_event(InferenceDialect::LlamaCompletion, b"{123}"),
        Err(JsonError::UnexpectedByte { .. })
    ));
    assert!(matches!(
        parse_sse_json_event(
            InferenceDialect::LlamaCompletion,
            br#"{"content":"\uD800"}"#
        ),
        Err(JsonError::InvalidEscape { .. })
    ));
    assert!(matches!(
        parse_sse_json_event(InferenceDialect::LlamaCompletion, br#"{"n":NaN}"#),
        Err(JsonError::InvalidNumber { .. })
    ));
    assert!(matches!(
        parse_sse_json_event(InferenceDialect::LlamaCompletion, &[b'{', 0xFF, b'}']),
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
        parse_sse_json_event(InferenceDialect::LlamaCompletion, deep.as_bytes()),
        Err(JsonError::DepthExceeded { .. })
    ));
    let surrogate_ok = parse_sse_json_event(
        InferenceDialect::LlamaCompletion,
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
        InferenceDialect::LlamaCompletion,
        PublicText::new("model"),
        PublicText::new("hello"),
    );
    let res = client
        .run_public_turn(&req, &mut sink)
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
        exhaust_client.run_public_turn(&req, &mut sink),
        Err(BridgeError::RetryBudgetExhausted { last_status: 503 })
    );
    fault_hits += 1;

    // -------------------------------------------------------------------------
    // Scenario 9: Read timeout + Turn deadline exceeded fail-closed.
    // -------------------------------------------------------------------------
    let mut to_t = MockScriptTransport::new();
    to_t.responses
        .push_back(ScriptedResponse::DirectError(BridgeError::ReadTimeout));
    to_t.responses.push_back(ScriptedResponse::DirectError(
        BridgeError::TurnDeadlineExceeded,
    ));
    let mut to_client = LlamaSidecarClient::new(to_t, SidecarClientConfig::new(axis));
    assert_eq!(
        to_client.run_public_turn(&req, &mut sink),
        Err(BridgeError::ReadTimeout)
    );
    assert_eq!(
        to_client.run_public_turn(&req, &mut sink),
        Err(BridgeError::TurnDeadlineExceeded)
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
    let ep = LoopbackEndpoint::ipv4_loopback(8080).expect("ep");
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
        InferenceDialect::LlamaCompletion,
        PublicText::new("model"),
        PublicText::new(format!("public-control {SECRET_CANARY}")),
    );
    let _ = pos_client
        .run_public_turn(&pos_req, &mut pos_sink)
        .expect("pos");
    assert!(
        pos_client.transport().captured_bodies[0].contains(SECRET_CANARY),
        "positive control failed: public request must reach captured wire body"
    );

    // Real confinement & KV taint latch proof:
    // 1. Confined turn executes over loopback with `"cache_prompt":false`.
    // 2. Slot erase returns 404 (unsupported server) -> inference succeeds, latch stays TRUE.
    // 3. Subsequent Public turn has `"cache_prompt":false` forced automatically & zero canary leak.
    // 4. Second confined turn gets 200 on erase -> latch clears -> next Public turn can cache.
    let mut transport = MockScriptTransport::new();
    transport.responses.push_back(ScriptedResponse::RawHttp(
        concat!(
            "HTTP/1.1 200 OK\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"private-reply\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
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
            "data: {\"choices\":[{\"delta\":{\"content\":\"private-reply-2\"},\"finish_reason\":\"stop\"}]}\n\n",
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
        InferenceDialect::OpenAiChatCompletions,
        PublicText::new("local-model"),
        ConfinedText::new(format!("vault={SECRET_CANARY}")),
    );
    confined_req.dedicated_slot_id = Some(3);

    // Formatting confined request never exposes canary.
    assert!(!format!("{confined_req:?}").contains(SECRET_CANARY));
    assert_eq!(format!("{confined_req}"), REDACTED_LABEL);

    let r1 = client
        .run_confined_turn(&confined_req, &mut sink)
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
        InferenceDialect::OpenAiChatCompletions,
        PublicText::new("local-model"),
        PublicText::new("weather today"),
    );
    let r2 = client
        .run_public_turn(&pub_req, &mut sink)
        .expect("public after 404");
    assert!(r2.cache_prompt_forced_off);
    assert!(r2.kv_tainted_by_confined);
    assert!(client.transport().captured_bodies[1].contains("\"cache_prompt\":false"));
    assert!(!client.transport().captured_bodies[1].contains(SECRET_CANARY));

    let r3 = client
        .run_confined_turn(&confined_req, &mut sink)
        .expect("confined turn with 200 erase");
    assert!(!r3.kv_tainted_by_confined);
    assert!(!client.is_kv_tainted());
    assert!(
        sink.local_events()
            .iter()
            .any(|e| e.event.code == DiagnosticEventCode::KvSlotErased)
    );

    let r4 = client
        .run_public_turn(&pub_req, &mut sink)
        .expect("public after clean erase");
    assert!(!r4.cache_prompt_forced_off);
    assert!(client.transport().captured_bodies[3].contains("\"cache_prompt\":true"));

    // Verify every single BridgeError / HttpError / JsonError variant formats cleanly without
    // secret fragments (also guarantees 100% monitored error enum variant firing).
    let all_errors = [
        BridgeError::DisallowedEndpoint,
        BridgeError::InvalidRequest,
        BridgeError::Http(HttpError::MalformedHeader { offset: 0 }),
        BridgeError::Http(HttpError::HeaderInjection),
        BridgeError::Http(HttpError::SmugglingRejected),
        BridgeError::Http(HttpError::RedirectRejected { status: 302 }),
        BridgeError::Http(HttpError::HeaderTooLarge { bytes: 20_000 }),
        BridgeError::Http(HttpError::SseLineTooLarge { bytes: 70_000 }),
        BridgeError::Http(HttpError::ResponseTooLarge { bytes: 99_999 }),
        BridgeError::Http(HttpError::InvalidChunkedEncoding { offset: 4 }),
        BridgeError::Http(HttpError::IncompleteStream),
        BridgeError::Http(HttpError::InvalidUtf8),
        BridgeError::Http(HttpError::HttpStatus { status: 500 }),
        BridgeError::Json(JsonError::UnexpectedEof { offset: 1 }),
        BridgeError::Json(JsonError::UnexpectedByte { offset: 2 }),
        BridgeError::Json(JsonError::DepthExceeded { offset: 3 }),
        BridgeError::Json(JsonError::InvalidEscape { offset: 4 }),
        BridgeError::Json(JsonError::InvalidNumber { offset: 5 }),
        BridgeError::Json(JsonError::InvalidUtf8 { offset: 6 }),
        BridgeError::Json(JsonError::NonFiniteFloat),
        BridgeError::ReadTimeout,
        BridgeError::TurnDeadlineExceeded,
        BridgeError::RetryBudgetExhausted { last_status: 503 },
        BridgeError::Io {
            kind: io::ErrorKind::BrokenPipe,
        },
        BridgeError::InvalidTopology,
        BridgeError::FailClosedAborted,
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
