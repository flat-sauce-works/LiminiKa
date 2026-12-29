// name: fuzz/fuzz_targets/llama_wire_parser.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! libFuzzer target exercising zero-DOM HTTP/chunked/SSE/JSON wire parsing and drop scrubbing.

#![no_main]
#![forbid(unsafe_code)]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use liminika_llama::{LoopbackEndpoint, loopback_endpoint_to_target};
use liminika_llm::http::{StreamControl, stream_http_sse, write_http_post_request_with_auth};
use liminika_llm::json_stream::{TokenEvent, parse_sse_json_event};
use liminika_llm::stream_arbiter::{
    ArbiterConfig, PublicUpwardInterpreter, compute_entropy_and_margin_milli,
};
use liminika_llm::wire_error::{LoopbackTarget, WireDialect, WireProtocolError};

fuzz_target!(|data: &[u8]| {
    // 1. Direct zero-DOM RFC 8259 streaming JSON fuzzing across both wire dialects.
    let _ = parse_sse_json_event(WireDialect::NativeCompletion, data);
    let _ = parse_sse_json_event(WireDialect::OpenAiChatCompletions, data);

    // 2. End-to-end HTTP/1.1 + chunked + SSE + JSON framing fuzzing (bounded response cap).
    for dialect in [
        WireDialect::NativeCompletion,
        WireDialect::OpenAiChatCompletions,
    ] {
        let mut cursor = Cursor::new(data);
        let mut count = 0u32;
        let _: Result<_, WireProtocolError> =
            stream_http_sse(&mut cursor, dialect, 128 * 1024, |_ev| {
                count = count.saturating_add(1);
                if count > 256 {
                    Ok(StreamControl::AbortEarly)
                } else {
                    Ok(StreamControl::Continue)
                }
            });
    }

    // 3. Zero-differential loopback parsing, HTTP request-line injection, and arbiter fuzzing.
    if let Ok(text) = core::str::from_utf8(data) {
        let r1_target = LoopbackTarget::parse_numeric_loopback(text);
        let r2_endpoint = LoopbackEndpoint::parse_numeric_loopback(text);
        assert_eq!(r1_target.is_ok(), r2_endpoint.is_ok());
        if let (Ok(t), Ok(ep)) = (r1_target, r2_endpoint) {
            assert_eq!(loopback_endpoint_to_target(ep), Ok(t));
            assert_eq!(t.host_header_value(), ep.host_header_value());
        }
        if let Ok(target) = LoopbackTarget::parse_numeric_loopback("127.0.0.1:8080") {
            let mut sink = Vec::new();
            let _ = write_http_post_request_with_auth(
                &mut sink,
                target,
                text,
                "application/json",
                None,
                b"{}",
            );
        }
        let logprobs: Vec<f64> = data
            .chunks_exact(8)
            .take(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        let _ = compute_entropy_and_margin_milli(&logprobs);
        if let Ok(mut up) = PublicUpwardInterpreter::new(ArbiterConfig::conservative(), 0, true) {
            let mut ev = TokenEvent::default();
            ev.text = text.chars().take(64).collect();
            ev.top_logprobs = logprobs;
            let _ = up.interpret_token(&ev, false);
        }
    }
});
