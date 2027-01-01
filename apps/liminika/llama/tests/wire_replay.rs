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
