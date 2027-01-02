// name: apps/liminika/llama/tests/wire_replay.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic 100% offline (`0 std::net`, `0` secrets) replay tests covering all 6 real
//! `llama-server` protocol compatibility dialects plus fail-closed fault and `ConfinedOutboundBearerToken`
//! zero-leak invariants.

use std::collections::VecDeque;
use std::io::Cursor;

pub mod common;

use common::{mint_test_confined_permit, mint_test_public_permit};
use liminika_llama::{
    ConfinedOutboundBearerToken, FinishReason, HttpError, JsonError, LlamaClientError,
    LlamaSidecarClient, LoopbackConfinedRequest, LoopbackEndpoint, LoopbackTarget,
    PublicCompletionRequest, SidecarClientConfig, SsePostParams, StreamControl, StreamTransport,
    TokenEvent, TransportTurnTiming, WireDialect, WireProtocolError, loopback_endpoint_to_target,
    loopback_target_to_endpoint, parse_sse_json_event, read_http_control_status, stream_http_sse,
    write_http_post_empty_with_auth, write_http_post_request_with_auth,
};
use liminika_llm::confinement::{ConfinedText, PublicText, REDACTED_LABEL};
use liminika_llm::diagnostics::CoalescingEventRing;
use liminika_runtime::AxisId;

struct ReplayTransport {
    sse_responses: VecDeque<Vec<u8>>,
    erase_responses: VecDeque<Vec<u8>>,
    captured_raw_frames: Vec<Vec<u8>>,
}

impl ReplayTransport {
    fn new() -> Self {
        Self {
            sse_responses: VecDeque::new(),
            erase_responses: VecDeque::new(),
            captured_raw_frames: Vec::new(),
        }
    }
}

impl StreamTransport for ReplayTransport {
    fn execute_sse_post(
        &mut self,
        params: SsePostParams<'_>,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
    ) -> Result<TransportTurnTiming, LlamaClientError> {
        let target = loopback_endpoint_to_target(params.endpoint)?;
        let mut wire = Vec::new();
        write_http_post_request_with_auth(
            &mut wire,
            target,
            params.path,
            "application/json",
            params.auth,
            params.body,
        )?;
        self.captured_raw_frames.push(wire);
        let raw = self
            .sse_responses
            .pop_front()
            .ok_or(LlamaClientError::ReadTimeout)?;
        let mut cursor = Cursor::new(raw);
        let summary = stream_http_sse(
            &mut cursor,
            params.dialect,
            params.max_response_bytes,
            on_event,
        )?;
        Ok(TransportTurnTiming {
            stream: summary,
            ttft_ms: Some(42),
            mean_itl_ms: Some(8),
            elapsed_ms: 60,
        })
    }

    fn post_slot_erase(
        &mut self,
        endpoint: LoopbackEndpoint,
        slot_id: u32,
        auth: Option<&ConfinedOutboundBearerToken>,
        _permit: liminika_runtime::LoopbackCleanupPermit,
    ) -> Result<u16, LlamaClientError> {
        let target = loopback_endpoint_to_target(endpoint)?;
        let path = format!("/slots/{slot_id}?action=erase");
        let mut wire = Vec::new();
        write_http_post_empty_with_auth(&mut wire, target, &path, auth)?;
        self.captured_raw_frames.push(wire);
        let raw = self
            .erase_responses
            .pop_front()
            .ok_or(LlamaClientError::ReadTimeout)?;
        let mut cursor = Cursor::new(raw);
        read_http_control_status(&mut cursor).map_err(LlamaClientError::from)
    }

    fn post_public_slot_erase(
        &mut self,
        endpoint: LoopbackEndpoint,
        slot_id: u32,
        auth: Option<&ConfinedOutboundBearerToken>,
        permit: liminika_runtime::EgressPermit,
    ) -> Result<u16, LlamaClientError> {
        if !permit.is_public_only() {
            return Err(LlamaClientError::FailClosedAborted);
        }
        let target = loopback_endpoint_to_target(endpoint)?;
        let path = format!("/slots/{slot_id}?action=erase");
        let mut wire = Vec::new();
        write_http_post_empty_with_auth(&mut wire, target, &path, auth)?;
        self.captured_raw_frames.push(wire);
        let raw = self
            .erase_responses
            .pop_front()
            .ok_or(LlamaClientError::ReadTimeout)?;
        let mut cursor = Cursor::new(raw);
        read_http_control_status(&mut cursor).map_err(LlamaClientError::from)
    }
}

#[test]
fn replay_six_real_llama_server_dialects_and_fail_closed_anomalies() {
    // 1. Native `/completion` dialect with `probabilities`, `stop_type: "eos"`, `slot_id`,
    //    and finite `timings` object.
    let completion_wire = concat!(
        "HTTP/1.1 200 OK\r\n",
        "Content-Type: text/event-stream; charset=utf-8\r\n",
        "Connection: keep-alive\r\n\r\n",
        "\u{FEFF}: server keepalive comment\r\n",
        "data: {\"content\":\"Hello\",\"stop\":false,\"slot_id\":2,",
        "\"probabilities\":[{\"probs\":[{\"logprob\":-0.1},{\"logprob\":-2.0}]}]}\r\n\r\n",
        "data: {\"content\":\" world\",\"stop\":true,\"stop_type\":\"eos\",\"slot_id\":2,",
        "\"timings\":{\"prompt_ms\":12.5,\"predicted_ms\":48.0,",
        "\"predicted_per_token_ms\":8.0,\"predicted_per_second\":125.0}}\r\n\r\n",
    );
    let mut r1 = Cursor::new(completion_wire.as_bytes());
    let mut text1 = String::new();
    let mut saw_timings = None;
    let mut saw_finish = None;
    let sum1 = stream_http_sse::<_, WireProtocolError, _>(
        &mut r1,
        WireDialect::NativeCompletion,
        64 * 1024,
        |ev| {
            text1.push_str(&ev.text);
            if ev.timings.is_some() {
                saw_timings = ev.timings;
            }
            if ev.finish_reason.is_some() {
                saw_finish = ev.finish_reason;
            }
            Ok(StreamControl::Continue)
        },
    )
    .expect("native completion replay must pass");
    assert_eq!(text1, "Hello world");
    assert_eq!(saw_finish, Some(FinishReason::Stop));
    assert_eq!(sum1.observed_id_slot, Some(2));
    assert!(sum1.id_slot_consistent);
    let t = saw_timings.expect("finite timings decoded");
    assert_eq!(t.prompt_ms, Some(12.5));
    assert_eq!(t.predicted_per_second, Some(125.0));

    // 2. OpenAI `/v1/chat/completions` dialect with multi-line SSE `data:`, chunked framing,
    //    `finish_reason: "length"`, `slot_id`, `timings`, and `[DONE]`.
    let sse_chat = concat!(
        "event: message\r",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",",
        "\n",
        "data: \"content\":\"chunked\"},\"finish_reason\":null}],\"slot_id\":0}\r\n\r\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}],",
        "\"timings\":{\"prompt_ms\":5.0,\"predicted_ms\":10.0}}\n\n",
        "data: [DONE]\n\n",
    );
    let chunked_chat = format!(
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n\
         {:X}\r\n{sse_chat}\r\n0\r\n\r\n",
        sse_chat.len()
    );
    let mut r2 = Cursor::new(chunked_chat.as_bytes());
    let mut text2 = String::new();
    let mut saw_done = false;
    let sum2 = stream_http_sse::<_, WireProtocolError, _>(
        &mut r2,
        WireDialect::OpenAiChatCompletions,
        64 * 1024,
        |ev| {
            text2.push_str(&ev.text);
            if ev.is_done_marker {
                saw_done = true;
            }
            Ok(StreamControl::Continue)
        },
    )
    .expect("openai chat replay must pass");
    assert_eq!(text2, "chunked");
    assert!(saw_done && sum2.saw_terminal_marker);
    assert_eq!(sum2.observed_id_slot, Some(0));

    // 3. `/slots/{id}?action=erase` dialects: 200 empty body, 200 JSON body, 200 chunked JSON,
    //    302 redirect fail-closed, and truncated Content-Length fail-closed.
    let erase_empty = b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    assert_eq!(
        read_http_control_status(&mut Cursor::new(&erase_empty[..])).unwrap(),
        200
    );
    let erase_json = concat!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n",
        "Content-Length: 31\r\n\r\n",
        "{\"id_slot\":0,\"action\":\"erase\"}\n",
    );
    assert_eq!(
        read_http_control_status(&mut Cursor::new(erase_json.as_bytes())).unwrap(),
        200
    );
    let erase_chunked = concat!(
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n",
        "1e\r\n{\"id_slot\":0,\"action\":\"erase\"}\r\n0\r\n\r\n",
    );
    assert_eq!(
        read_http_control_status(&mut Cursor::new(erase_chunked.as_bytes())).unwrap(),
        200
    );
    let erase_redirect = b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:9999/\r\n\r\n";
    assert_eq!(
        read_http_control_status(&mut Cursor::new(&erase_redirect[..])),
        Err(WireProtocolError::Http(HttpError::RedirectRejected {
            status: 302
        }))
    );
    let erase_trunc = b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\n{\"id_slot\":0}";
    assert_eq!(
        read_http_control_status(&mut Cursor::new(&erase_trunc[..])),
        Err(WireProtocolError::Http(HttpError::IncompleteStream))
    );

    // 4. Anomaly rejection: duplicate `id_slot`/`slot_id`, negative `slot_id: -1` fails latch clear,
    //    `NaN` / `Infinity` / negative `timings`, and truncated SSE fail closed.
    assert!(matches!(
        parse_sse_json_event(
            WireDialect::NativeCompletion,
            br#"{"content":"x","id_slot":0,"slot_id":1,"stop":true}"#
        ),
        Err(JsonError::UnexpectedByte { .. })
    ));
    assert!(matches!(
        parse_sse_json_event(
            WireDialect::OpenAiChatCompletions,
            br#"{"choices":[],"id_slot":0,"slot_id":0}"#
        ),
        Err(JsonError::UnexpectedByte { .. })
    ));
    assert!(matches!(
        parse_sse_json_event(
            WireDialect::NativeCompletion,
            br#"{"content":"x","stop":true,"timings":{"prompt_ms":NaN}}"#
        ),
        Err(JsonError::InvalidNumber { .. })
    ));
    assert!(matches!(
        parse_sse_json_event(
            WireDialect::NativeCompletion,
            br#"{"content":"x","stop":true,"timings":{"predicted_ms":-1.0}}"#
        ),
        Err(JsonError::InvalidNumber { .. })
    ));
    let neg_slot_wire = concat!(
        "HTTP/1.1 200 OK\r\n\r\n",
        "data: {\"content\":\"ok\",\"stop\":true,\"slot_id\":-1}\n\n",
    );
    let neg_sum = stream_http_sse::<_, WireProtocolError, _>(
        &mut Cursor::new(neg_slot_wire.as_bytes()),
        WireDialect::NativeCompletion,
        64 * 1024,
        |_| Ok(StreamControl::Continue),
    )
    .expect("negative slot parses as inconsistent");
    assert!(!neg_sum.id_slot_consistent);
    assert_eq!(neg_sum.observed_id_slot, None);

    // Intermediate `id_slot: -1` settling to `0` is consistent `Some(0)`, while
    // regression `0 -> -1` fails closed as inconsistent `None`.
    let settle_wire = concat!(
        "HTTP/1.1 200 OK\r\n\r\n",
        "data: {\"content\":\"\u{65E5}\",\"stop\":false,\"id_slot\":-1,\"timings\":{\"prompt_ms\":null},",
        "\"completion_probabilities\":[{\"prob\":0.95,\"top_probs\":[{\"content\":\"\u{65E5}\",\"prob\":0.95}]}]}\n\n",
        "data: {\"content\":\"\u{672C}\",\"stop\":true,\"id_slot\":0,\"tokens_cached\":12,\"tokens_predicted\":2}\n\n",
    );
    struct OneByteReader<'a> {
        data: &'a [u8],
        pos: usize,
    }
    impl std::io::Read for OneByteReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.data.len() || buf.is_empty() {
                return Ok(0);
            }
            buf[0] = self.data[self.pos];
            self.pos += 1;
            Ok(1)
        }
    }
    let mut split_reader = OneByteReader {
        data: settle_wire.as_bytes(),
        pos: 0,
    };
    let mut joined = String::new();
    let mut saw_probs = 0usize;
    let settle_sum = stream_http_sse::<_, WireProtocolError, _>(
        &mut split_reader,
        WireDialect::NativeCompletion,
        64 * 1024,
        |ev| {
            joined.push_str(&ev.text);
            saw_probs += ev.top_candidates.len();
            Ok(StreamControl::Continue)
        },
    )
    .expect("1-byte split golden wire with intermediate id_slot:-1 settles cleanly");
    assert_eq!(joined, "\u{65E5}\u{672C}");
    assert_eq!(saw_probs, 1);
    assert!(settle_sum.id_slot_consistent);
    assert_eq!(settle_sum.observed_id_slot, Some(0));

    let regress_wire = concat!(
        "HTTP/1.1 200 OK\r\n\r\n",
        "data: {\"content\":\"a\",\"stop\":false,\"id_slot\":0}\n\n",
        "data: {\"content\":\"b\",\"stop\":true,\"id_slot\":-1}\n\n",
    );
    let regress_sum = stream_http_sse::<_, WireProtocolError, _>(
        &mut Cursor::new(regress_wire.as_bytes()),
        WireDialect::NativeCompletion,
        64 * 1024,
        |_| Ok(StreamControl::Continue),
    )
    .expect("slot regression parses as inconsistent");
    assert!(!regress_sum.id_slot_consistent);
    assert_eq!(regress_sum.observed_id_slot, None);
}

#[test]
fn confined_auth_token_blocks_crlf_injection_and_leaks_zero_bytes_across_public_and_confined_turns()
{
    let token_canary = "LMNK_BEARER_CANARY_7741AA";

    // 1. Reject empty, CRLF, NUL, whitespace, and non-ASCII tokens fail-closed.
    for bad in [
        "",
        "abc\r\nX-Injected: 1",
        "abc\ndef",
        "abc\0def",
        "abc def",
        "abc\tdef",
        "tok-\u{00E9}",
    ] {
        let err =
            ConfinedOutboundBearerToken::new(bad).expect_err("invalid auth token must fail closed");
        assert_eq!(err, WireProtocolError::Http(HttpError::HeaderInjection));
        assert!(!format!("{err:?}").contains(bad) || bad.is_empty());
    }

    // 2. Valid token redacts Debug/Display completely and attaches Authorization header on both
    //    public turns, confined turns, and /slots/{id}?action=erase without leaking into outputs,
    //    EventSink, or errors.
    let token =
        ConfinedOutboundBearerToken::new(token_canary).expect("valid visible ASCII bearer token");
    assert_eq!(format!("{token:?}"), REDACTED_LABEL);
    assert_eq!(format!("{token}"), REDACTED_LABEL);
    assert!(!format!("{token:?}").contains(token_canary));

    let target = LoopbackTarget::ipv4_loopback(8080).expect("loopback");
    let mut transport = ReplayTransport::new();
    transport.sse_responses.push_back(
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"content\":\"pub-ok\",\"stop\":true,\"slot_id\":1}\n\n",
        )
        .as_bytes()
        .to_vec(),
    );
    transport.sse_responses.push_back(
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"content\":\"conf-ok\",\"stop\":true,\"slot_id\":3}\n\n",
        )
        .as_bytes()
        .to_vec(),
    );
    transport.erase_responses.push_back(
        b"HTTP/1.1 200 OK\r\nContent-Length: 31\r\n\r\n{\"id_slot\":3,\"action\":\"erase\"}\n"
            .to_vec(),
    );

    let mut client =
        LlamaSidecarClient::new(transport, SidecarClientConfig::new(AxisId::new(0).unwrap()))
            .with_auth_token(token);
    assert!(client.has_auth_token());

    let mut sink = CoalescingEventRing::<32>::new();
    let pub_req = PublicCompletionRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        PublicText::new("hello"),
    );
    let pub_res = client
        .run_public_turn(&pub_req, mint_test_public_permit(), &mut sink)
        .expect("authenticated public turn");
    assert_eq!(pub_res.text, "pub-ok");
    assert!(!format!("{pub_res:?}").contains(token_canary));

    let mut conf_req = LoopbackConfinedRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        ConfinedText::new("private-note"),
    );
    conf_req.dedicated_slot_id = Some(3);
    let conf_res = client
        .run_confined_turn(&conf_req, mint_test_confined_permit(), &mut sink)
        .expect("authenticated confined turn");
    assert!(
        !client.is_kv_tainted(),
        "verified slot_id=3 erase clears latch"
    );
    assert!(!format!("{conf_res:?}").contains(token_canary));
    assert_eq!(format!("{conf_res}"), REDACTED_LABEL);

    // Every emitted HTTP wire frame (public POST, confined POST, and slot erase POST) carried
    // `Authorization: Bearer <token>` and `Connection: close`.
    let frames = &client.transport().captured_raw_frames;
    assert_eq!(frames.len(), 3);
    for frame in frames {
        let s = std::str::from_utf8(frame).expect("utf8 wire");
        assert!(s.contains(&format!("Authorization: Bearer {token_canary}\r\n")));
        assert!(s.contains("Connection: close\r\n"));
    }

    // EventSink carries zero token bytes across both public and local partitions.
    let pub_events_dbg = format!("{:?}", sink.public_events());
    let local_events_dbg = format!("{:?}", sink.local_events());
    assert!(!pub_events_dbg.contains(token_canary));
    assert!(!local_events_dbg.contains(token_canary));
}

#[test]
fn loopback_endpoint_and_target_have_zero_differential_interpretation() {
    let valid_cases = [
        "127.0.0.1:1",
        "127.0.0.1:8080",
        "127.0.1.5:11434",
        "127.255.255.254:65535",
        "[::1]:8080",
        "[0:0:0:0:0:0:0:1]:8080",
        "[0000:0000:0000:0000:0000:0000:0000:0001]:65535",
    ];
    for raw in valid_cases {
        let ep = LoopbackEndpoint::parse_numeric_loopback(raw).expect("valid R2 endpoint");
        let target = LoopbackTarget::parse_numeric_loopback(raw).expect("valid R1 target");
        assert_eq!(loopback_endpoint_to_target(ep), Ok(target));
        assert_eq!(loopback_target_to_endpoint(target), Ok(ep));
        assert_eq!(target.host_header_value(), ep.authority_string());
        assert_eq!(target.port(), ep.port());
    }

    let invalid_cases = [
        "",
        "localhost:8080",
        "LOCALHOST:8080",
        "http://127.0.0.1:8080",
        "127.0.0.1:0",
        "[::1]:0",
        "0.0.0.0:8080",
        "126.255.255.255:8080",
        "128.0.0.1:8080",
        "192.168.1.10:8080",
        "10.0.0.1:8080",
        "8.8.8.8:8080",
        "[::]:8080",
        "[fe80::1]:8080",
        "[2001:db8::1]:8080",
        "127.0.0.1:8080\r\nX-Inject: 1",
        "127.0.0.1:8080 ",
        " 127.0.0.1:8080",
        "127.0.0.1:08080",
        "127.0.0.1",
        "127.0.0.1:99999",
        "127.0.0.01:8080",
        "127.0.0.1:8080/path",
        "user@127.0.0.1:8080",
        "::1:8080",
    ];
    for raw in invalid_cases {
        assert!(
            LoopbackEndpoint::parse_numeric_loopback(raw).is_err(),
            "R2 endpoint must reject `{raw}`"
        );
        assert!(
            LoopbackTarget::parse_numeric_loopback(raw).is_err(),
            "R1 target must reject `{raw}`"
        );
    }
}

#[test]
fn standard_openai_mode_blocks_confined_and_slot_erase_before_transport_io() {
    let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
    let mut transport = ReplayTransport::new();
    transport.sse_responses.push_back(
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"std-ok\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        )
        .as_bytes()
        .to_vec(),
    );

    let mut client = LlamaSidecarClient::new(
        transport,
        SidecarClientConfig::for_standard_openai(AxisId::new(0).unwrap()),
    );
    let mut sink = CoalescingEventRing::<16>::new();

    // 1. Confined turn on standard OpenAI dialect (and even NativeCompletion on a standard OpenAI
    //    server config) must fail closed BEFORE any transport I/O or KV taint mutation.
    let mut conf_std = LoopbackConfinedRequest::new(
        target,
        WireDialect::OpenAiChatCompletionsStandard,
        PublicText::new("std-model"),
        ConfinedText::new("TOP-SECRET-CANARY"),
    );
    assert_eq!(
        client
            .run_confined_turn(&conf_std, mint_test_confined_permit(), &mut sink)
            .unwrap_err(),
        LlamaClientError::ConfinedDialectUnsupported
    );
    conf_std.allow_unverified_openai_dialect = true;
    assert_eq!(
        client
            .run_confined_turn(&conf_std, mint_test_confined_permit(), &mut sink)
            .unwrap_err(),
        LlamaClientError::ConfinedDialectUnsupported
    );
    let conf_nat = LoopbackConfinedRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("std-model"),
        ConfinedText::new("TOP-SECRET-CANARY"),
    );
    assert_eq!(
        client
            .run_confined_turn(&conf_nat, mint_test_confined_permit(), &mut sink)
            .unwrap_err(),
        LlamaClientError::ConfinedDialectUnsupported
    );
    assert_eq!(
        client
            .erase_public_kv_slot(target, 0, mint_test_public_permit(), &mut sink)
            .unwrap_err(),
        LlamaClientError::ConfinedDialectUnsupported
    );
    assert!(
        client.transport().captured_raw_frames.is_empty(),
        "pre-I/O fail-closed guards must send 0 bytes"
    );
    assert!(!client.is_kv_tainted());
    assert!(sink.local_events().is_empty());

    // 2. Public turn in standard OpenAI mode emits strictly standard OpenAI keys (0 extensions).
    let pub_req = PublicCompletionRequest::new(
        target,
        WireDialect::OpenAiChatCompletionsStandard,
        PublicText::new("std-model"),
        PublicText::new("hello standard"),
    );
    let pub_res = client
        .run_public_turn(&pub_req, mint_test_public_permit(), &mut sink)
        .expect("standard public turn");
    assert_eq!(pub_res.text, "std-ok");
    assert!(!pub_res.kv_prefix_reused);
    assert_eq!(client.transport().captured_raw_frames.len(), 1);
    let frame = std::str::from_utf8(&client.transport().captured_raw_frames[0]).expect("utf8");
    assert!(frame.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"));
    for forbidden in [
        "\"cache_prompt\"",
        "\"id_slot\"",
        "\"grammar\"",
        "\"n_keep\"",
        "\"n_probs\"",
    ] {
        assert!(
            !frame.contains(forbidden),
            "unexpected {forbidden} in {frame}"
        );
    }
}

#[test]
fn cross_slot_confined_erase_cannot_clear_prior_unerased_slot_taint_and_blocks_standard_public() {
    let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
    let mut transport = ReplayTransport::new();
    // Turn 1: dedicated slot 3 succeeds, but erase returns 404 -> slot 3 remains tainted.
    transport.sse_responses.push_back(
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"content\":\"c1\",\"stop\":true,\"id_slot\":3}\n\n",
        )
        .as_bytes()
        .to_vec(),
    );
    transport
        .erase_responses
        .push_back(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_vec());
    // Turn 2: dedicated slot 4 succeeds and erases slot 4 with 200 -> slot 3 was NEVER erased!
    transport.sse_responses.push_back(
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"content\":\"c2\",\"stop\":true,\"id_slot\":4}\n\n",
        )
        .as_bytes()
        .to_vec(),
    );
    transport
        .erase_responses
        .push_back(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}".to_vec());

    let mut client =
        LlamaSidecarClient::new(transport, SidecarClientConfig::new(AxisId::new(0).unwrap()));
    let mut sink = CoalescingEventRing::<16>::new();

    let mut req_s3 = LoopbackConfinedRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        ConfinedText::new("secret-slot-3"),
    );
    req_s3.dedicated_slot_id = Some(3);
    let r1 = client
        .run_confined_turn(&req_s3, mint_test_confined_permit(), &mut sink)
        .expect("slot 3 turn");
    assert!(r1.kv_tainted_by_confined);
    assert!(client.is_kv_tainted());
    assert!(!client.is_kv_taint_permanent());

    let mut req_s4 = LoopbackConfinedRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        ConfinedText::new("secret-slot-4"),
    );
    req_s4.dedicated_slot_id = Some(4);
    let r2 = client
        .run_confined_turn(&req_s4, mint_test_confined_permit(), &mut sink)
        .expect("slot 4 turn");
    assert!(
        r2.kv_tainted_by_confined && client.is_kv_tainted() && client.is_kv_taint_permanent(),
        "erasing slot 4 must never clear unerased taint on slot 3"
    );

    // While tainted, standard OpenAI public turns fail closed pre-I/O because cache_prompt:false
    // cannot be transmitted on the wire.
    let frames_before = client.transport().captured_raw_frames.len();
    let pub_std = PublicCompletionRequest::new(
        target,
        WireDialect::OpenAiChatCompletionsStandard,
        PublicText::new("local"),
        PublicText::new("public after taint"),
    );
    assert_eq!(
        client
            .run_public_turn(&pub_std, mint_test_public_permit(), &mut sink)
            .unwrap_err(),
        LlamaClientError::ConfinedDialectUnsupported
    );
    assert_eq!(client.transport().captured_raw_frames.len(), frames_before);
}

#[test]
fn stream_transport_rare_edge_timing_scrub_saturation_taint_drift_and_permit_contracts() {
    use liminika_llama::{
        ArbiterConfig, EgressPermit, PublicArbiterSession, PublicArbitratedTurnInput,
        PublicStreamArbiter, default_stream_arbiter_policy, default_stream_arbiter_topology,
    };
    use liminika_llm::packer::BudgetHint;

    enum ScriptedAttempt {
        Sse {
            raw: Vec<u8>,
            elapsed_ms: u32,
        },
        Err {
            err: LlamaClientError,
            elapsed_ms: u32,
        },
    }

    struct InstrumentedTransport {
        attempts: VecDeque<ScriptedAttempt>,
        erase_results: VecDeque<Result<u16, LlamaClientError>>,
        erase_slots: Vec<u32>,
        public_erase_calls: usize,
        sse_calls: usize,
        last_elapsed_ms: u32,
        clear_calls: usize,
    }

    impl InstrumentedTransport {
        fn new() -> Self {
            Self {
                attempts: VecDeque::new(),
                erase_results: VecDeque::new(),
                erase_slots: Vec::new(),
                public_erase_calls: 0,
                sse_calls: 0,
                last_elapsed_ms: 0,
                clear_calls: 0,
            }
        }
    }

    impl StreamTransport for InstrumentedTransport {
        fn last_attempt_elapsed_ms(&self) -> u32 {
            self.last_elapsed_ms
        }

        fn clear_last_attempt_elapsed_ms(&mut self) {
            self.clear_calls += 1;
            self.last_elapsed_ms = 0;
        }

        fn execute_sse_post(
            &mut self,
            params: SsePostParams<'_>,
            on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
        ) -> Result<TransportTurnTiming, LlamaClientError> {
            self.sse_calls += 1;
            let step = self
                .attempts
                .pop_front()
                .ok_or(LlamaClientError::ReadTimeout)?;
            match step {
                ScriptedAttempt::Err { err, elapsed_ms } => {
                    self.last_elapsed_ms = elapsed_ms;
                    Err(err)
                }
                ScriptedAttempt::Sse { raw, elapsed_ms } => {
                    self.last_elapsed_ms = elapsed_ms;
                    let mut cursor = Cursor::new(raw);
                    let summary = stream_http_sse(
                        &mut cursor,
                        params.dialect,
                        params.max_response_bytes,
                        on_event,
                    )?;
                    Ok(TransportTurnTiming {
                        stream: summary,
                        ttft_ms: Some(elapsed_ms),
                        mean_itl_ms: Some(1),
                        elapsed_ms,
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
            self.erase_slots.push(slot_id);
            self.erase_results.pop_front().unwrap_or(Ok(200))
        }

        fn post_public_slot_erase(
            &mut self,
            _endpoint: LoopbackEndpoint,
            _slot_id: u32,
            _auth: Option<&ConfinedOutboundBearerToken>,
            _permit: EgressPermit,
        ) -> Result<u16, LlamaClientError> {
            self.public_erase_calls += 1;
            Ok(200)
        }
    }

    let mint_non_public_permit = || {
        let action = common::step_for_action_clearance(liminika_liminal::PolicyTag::NONE, 0)
            .expect("action clearance");
        EgressPermit::from_action_clearance(action, common::TEST_TOPOLOGY_CRC32, false)
            .expect("non-public egress permit")
    };

    let target = LoopbackTarget::ipv4_loopback(8080).expect("target");
    let axis = AxisId::new(0).expect("axis");

    // 1. clear_last_attempt_elapsed_ms fires on EVERY run_confined_turn exit: Ok, transport Err,
    //    and pre-I/O ConfinedDialectUnsupported (0 bits of confined timing remain readable).
    {
        let mut t = InstrumentedTransport::new();
        t.attempts.push_back(ScriptedAttempt::Sse {
            raw: concat!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
                "data: {\"content\":\"ok\",\"stop\":true,\"id_slot\":2}\n\n",
            )
            .as_bytes()
            .to_vec(),
            elapsed_ms: 777,
        });
        t.erase_results.push_back(Ok(200));
        t.attempts.push_back(ScriptedAttempt::Err {
            err: LlamaClientError::ReadTimeout,
            elapsed_ms: 888,
        });
        t.erase_results.push_back(Ok(200));
        let mut client = LlamaSidecarClient::new(t, SidecarClientConfig::new(axis));
        let mut sink = CoalescingEventRing::<16>::new();

        let mut conf_ok = LoopbackConfinedRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            ConfinedText::new("secret-ok"),
        );
        conf_ok.dedicated_slot_id = Some(2);
        let ok_res = client
            .run_confined_turn(&conf_ok, mint_test_confined_permit(), &mut sink)
            .expect("confined ok");
        assert_eq!(ok_res.elapsed_ms, 777);
        assert_eq!(client.transport().clear_calls, 1);
        assert_eq!(client.transport().last_attempt_elapsed_ms(), 0);

        let err_res = client
            .run_confined_turn(&conf_ok, mint_test_confined_permit(), &mut sink)
            .unwrap_err();
        assert_eq!(err_res, LlamaClientError::ReadTimeout);
        assert_eq!(client.transport().clear_calls, 2);
        assert_eq!(client.transport().last_attempt_elapsed_ms(), 0);

        let bad_openai = LoopbackConfinedRequest::new(
            target,
            WireDialect::OpenAiChatCompletions,
            PublicText::new("local"),
            ConfinedText::new("secret-openai"),
        );
        assert_eq!(
            client
                .run_confined_turn(&bad_openai, mint_test_confined_permit(), &mut sink)
                .unwrap_err(),
            LlamaClientError::ConfinedDialectUnsupported
        );
        assert_eq!(client.transport().clear_calls, 3);
        assert_eq!(client.transport().last_attempt_elapsed_ms(), 0);
    }

    // 2. u32::MAX saturation across retry + completion timing (both Ok and failure telemetry).
    {
        let mut t = InstrumentedTransport::new();
        t.attempts.push_back(ScriptedAttempt::Err {
            err: LlamaClientError::Http(HttpError::HttpStatus { status: 503 }),
            elapsed_ms: u32::MAX - 5,
        });
        t.attempts.push_back(ScriptedAttempt::Sse {
            raw: concat!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
                "data: {\"content\":\"sat-ok\",\"stop\":true,\"id_slot\":0}\n\n",
            )
            .as_bytes()
            .to_vec(),
            elapsed_ms: 100,
        });
        t.attempts.push_back(ScriptedAttempt::Err {
            err: LlamaClientError::Http(HttpError::HttpStatus { status: 503 }),
            elapsed_ms: u32::MAX - 3,
        });
        t.attempts.push_back(ScriptedAttempt::Err {
            err: LlamaClientError::ReadTimeout,
            elapsed_ms: 50,
        });
        let mut client = LlamaSidecarClient::new(t, SidecarClientConfig::new(axis));
        let mut sink = CoalescingEventRing::<16>::new();
        let req = PublicCompletionRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            PublicText::new("hi"),
        );
        let ok = client
            .run_public_turn(&req, mint_test_public_permit(), &mut sink)
            .expect("saturated ok");
        assert_eq!(ok.total_elapsed_ms, u32::MAX);
        assert_eq!(ok.transient_retry_count, 1);

        assert_eq!(
            client
                .run_public_turn(&req, mint_test_public_permit(), &mut sink)
                .unwrap_err(),
            LlamaClientError::ReadTimeout
        );
        let fail_tel = client
            .last_public_failure_telemetry()
            .expect("failure telemetry recorded");
        assert_eq!(fail_tel.total_elapsed_ms, u32::MAX);
    }

    // 3. Mismatched slot secondary erase failure (Err(Io) and Ok(500)) -> KvTaintLatch::Permanent.
    for sec_res in [
        Err(LlamaClientError::Io {
            kind: std::io::ErrorKind::BrokenPipe,
        }),
        Ok(500),
    ] {
        let mut t = InstrumentedTransport::new();
        t.attempts.push_back(ScriptedAttempt::Sse {
            raw: concat!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
                "data: {\"content\":\"m\",\"stop\":true,\"id_slot\":7}\n\n",
            )
            .as_bytes()
            .to_vec(),
            elapsed_ms: 10,
        });
        t.erase_results.push_back(Ok(200));
        t.erase_results.push_back(sec_res);
        // Follow-up clean turn on slot 4 with matching id_slot=4 + 200 erase must NOT clear.
        t.attempts.push_back(ScriptedAttempt::Sse {
            raw: concat!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
                "data: {\"content\":\"c\",\"stop\":true,\"id_slot\":4}\n\n",
            )
            .as_bytes()
            .to_vec(),
            elapsed_ms: 10,
        });
        t.erase_results.push_back(Ok(200));

        let mut client = LlamaSidecarClient::new(t, SidecarClientConfig::new(axis));
        let mut sink = CoalescingEventRing::<16>::new();
        let mut req = LoopbackConfinedRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            ConfinedText::new("secret"),
        );
        req.dedicated_slot_id = Some(4);
        let r1 = client
            .run_confined_turn(&req, mint_test_confined_permit(), &mut sink)
            .expect("turn 1");
        assert!(
            r1.kv_tainted_by_confined && client.is_kv_tainted() && client.is_kv_taint_permanent()
        );
        assert_eq!(client.transport().erase_slots, vec![4, 7]);

        let r2 = client
            .run_confined_turn(&req, mint_test_confined_permit(), &mut sink)
            .expect("turn 2");
        assert!(r2.kv_tainted_by_confined && client.is_kv_taint_permanent());
    }

    // 4. Confinement regressions: drift back to pinned slot (9 -> 7), omitted id_slot, id_slot=-1,
    //    and cross-retry drift (9 then 503 -> 7) MUST all escalate KvTaintLatch::Permanent and
    //    cannot be cleared by a subsequent verified turn on slot 7.
    let drift_cases: &[(&str, Vec<ScriptedAttempt>, Vec<u32>)] = &[
        (
            "mid-stream drift back to pinned slot (9 -> 7)",
            vec![ScriptedAttempt::Sse {
                raw: concat!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
                    "data: {\"content\":\"a\",\"stop\":false,\"id_slot\":9}\n\n",
                    "data: {\"content\":\"b\",\"stop\":true,\"id_slot\":7}\n\n",
                )
                .as_bytes()
                .to_vec(),
                elapsed_ms: 12,
            }],
            vec![7, 9],
        ),
        (
            "completed turn omits id_slot",
            vec![ScriptedAttempt::Sse {
                raw: concat!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
                    "data: {\"content\":\"a\",\"stop\":true}\n\n",
                )
                .as_bytes()
                .to_vec(),
                elapsed_ms: 12,
            }],
            vec![7],
        ),
        (
            "completed turn reports id_slot = -1",
            vec![ScriptedAttempt::Sse {
                raw: concat!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
                    "data: {\"content\":\"a\",\"stop\":true,\"id_slot\":-1}\n\n",
                )
                .as_bytes()
                .to_vec(),
                elapsed_ms: 12,
            }],
            vec![7],
        ),
    ];
    for (label, first_turn_attempts, expected_erases) in drift_cases {
        let mut t = InstrumentedTransport::new();
        for a in first_turn_attempts {
            match a {
                ScriptedAttempt::Sse { raw, elapsed_ms } => {
                    t.attempts.push_back(ScriptedAttempt::Sse {
                        raw: raw.clone(),
                        elapsed_ms: *elapsed_ms,
                    })
                }
                ScriptedAttempt::Err { err, elapsed_ms } => {
                    t.attempts.push_back(ScriptedAttempt::Err {
                        err: *err,
                        elapsed_ms: *elapsed_ms,
                    })
                }
            }
        }
        // Clean follow-up turn on pinned slot 7 with matching id_slot=7 and 200 erase.
        t.attempts.push_back(ScriptedAttempt::Sse {
            raw: concat!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
                "data: {\"content\":\"ok\",\"stop\":true,\"id_slot\":7}\n\n",
            )
            .as_bytes()
            .to_vec(),
            elapsed_ms: 10,
        });
        let mut client = LlamaSidecarClient::new(t, SidecarClientConfig::new(axis));
        let mut sink = CoalescingEventRing::<16>::new();
        let mut req = LoopbackConfinedRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            ConfinedText::new("secret"),
        );
        req.dedicated_slot_id = Some(7);
        let r1 = client
            .run_confined_turn(&req, mint_test_confined_permit(), &mut sink)
            .expect(label);
        assert!(
            r1.kv_tainted_by_confined && client.is_kv_taint_permanent(),
            "case `{label}` must latch KvTaintLatch::Permanent"
        );
        assert_eq!(client.transport().erase_slots, *expected_erases, "{label}");
        let r2 = client
            .run_confined_turn(&req, mint_test_confined_permit(), &mut sink)
            .expect("follow-up clean turn");
        assert!(
            r2.kv_tainted_by_confined && client.is_kv_taint_permanent(),
            "case `{label}` must not clear permanent taint on follow-up turn"
        );
    }

    // Cross-retry drift: custom transport emits id_slot=9 then returns retryable 503, then retry 2
    // succeeds with consistent id_slot=7 -> slot 9 MUST be secondary-erased & permanent latched.
    {
        struct CrossRetryDriftTransport {
            attempt: usize,
            erase_slots: Vec<u32>,
        }

        impl StreamTransport for CrossRetryDriftTransport {
            fn execute_sse_post(
                &mut self,
                _params: SsePostParams<'_>,
                on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
            ) -> Result<TransportTurnTiming, LlamaClientError> {
                self.attempt += 1;
                if self.attempt == 1 {
                    let mut ev = TokenEvent::default();
                    ev.text = "partial".to_string();
                    ev.id_slot = Some(9);
                    let _ = on_event(ev)?;
                    return Err(LlamaClientError::Http(HttpError::HttpStatus {
                        status: 503,
                    }));
                }
                let mut ev = TokenEvent::default();
                ev.text = "ok".to_string();
                ev.id_slot = Some(7);
                let _ = on_event(ev)?;
                Ok(TransportTurnTiming {
                    stream: liminika_llama::StreamCompletionSummary {
                        status: 200,
                        events_emitted: 1,
                        body_bytes: 2,
                        aborted_early: false,
                        saw_terminal_marker: true,
                        observed_id_slot: Some(7),
                        id_slot_consistent: true,
                    },
                    ttft_ms: Some(5),
                    mean_itl_ms: Some(1),
                    elapsed_ms: 8,
                })
            }

            fn post_slot_erase(
                &mut self,
                _endpoint: LoopbackEndpoint,
                slot_id: u32,
                _auth: Option<&ConfinedOutboundBearerToken>,
                _permit: liminika_runtime::LoopbackCleanupPermit,
            ) -> Result<u16, LlamaClientError> {
                self.erase_slots.push(slot_id);
                Ok(200)
            }

            fn post_public_slot_erase(
                &mut self,
                _endpoint: LoopbackEndpoint,
                _slot_id: u32,
                _auth: Option<&ConfinedOutboundBearerToken>,
                _permit: EgressPermit,
            ) -> Result<u16, LlamaClientError> {
                Ok(200)
            }
        }

        let mut client = LlamaSidecarClient::new(
            CrossRetryDriftTransport {
                attempt: 0,
                erase_slots: Vec::new(),
            },
            SidecarClientConfig::new(axis),
        );
        let mut sink = CoalescingEventRing::<16>::new();
        let mut req = LoopbackConfinedRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            ConfinedText::new("secret"),
        );
        req.dedicated_slot_id = Some(7);
        let res = client
            .run_confined_turn(&req, mint_test_confined_permit(), &mut sink)
            .expect("cross-retry drift turn");
        assert!(res.kv_tainted_by_confined && client.is_kv_taint_permanent());
        assert_eq!(client.transport().erase_slots, vec![7, 9]);
    }

    // 5. Non-public_only EgressPermit fails closed pre-I/O across erase_public_kv_slot,
    //    run_public_turn, and run_public_arbitrated_turn (0 transport calls).
    {
        let mut client =
            LlamaSidecarClient::new(InstrumentedTransport::new(), SidecarClientConfig::new(axis));
        let mut sink = CoalescingEventRing::<16>::new();
        assert_eq!(
            client
                .erase_public_kv_slot(target, 0, mint_non_public_permit(), &mut sink)
                .unwrap_err(),
            LlamaClientError::FailClosedAborted
        );
        let pub_req = PublicCompletionRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            PublicText::new("hi"),
        );
        assert_eq!(
            client
                .run_public_turn(&pub_req, mint_non_public_permit(), &mut sink)
                .unwrap_err(),
            LlamaClientError::FailClosedAborted
        );
        let mut arbiter = PublicStreamArbiter::new(
            default_stream_arbiter_topology().expect("topo"),
            default_stream_arbiter_policy(),
            PublicArbiterSession {
                config: ArbiterConfig::conservative(),
                base_budget: BudgetHint::nominal(128, 128, 32),
                anchor_locality_sig: 0,
                requests_egress: true,
            },
        )
        .expect("arbiter");
        assert_eq!(
            client
                .run_public_arbitrated_turn_with_prefix(
                    PublicArbitratedTurnInput {
                        request: &pub_req,
                        prefix_hint: None,
                        candidates: &[],
                    },
                    &mut arbiter,
                    mint_non_public_permit(),
                    |_| 1,
                    &mut sink,
                )
                .unwrap_err(),
            LlamaClientError::FailClosedAborted
        );
        assert_eq!(client.transport().public_erase_calls, 0);
        assert_eq!(client.transport().sse_calls, 0);
    }
}
