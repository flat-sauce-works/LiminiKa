// name: fuzz/fuzz_targets/bridge_llama_parser.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]
#![forbid(unsafe_code)]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use liminika_bridge_llama::http::write_http_post_request;
use liminika_bridge_llama::json_stream::TokenEvent;
use liminika_bridge_llama::stream_arbiter::{
    ArbiterConfig, UpwardInterpreter, compute_entropy_and_margin,
};
use liminika_bridge_llama::{
    InferenceDialect, LoopbackEndpoint, StreamControl, parse_sse_json_event, stream_http_sse,
};

fuzz_target!(|data: &[u8]| {
    // 1. Direct zero-DOM RFC 8259 streaming JSON fuzzing across both wire dialects.
    let _ = parse_sse_json_event(InferenceDialect::LlamaCompletion, data);
    let _ = parse_sse_json_event(InferenceDialect::OpenAiChatCompletions, data);

    // 2. End-to-end HTTP/1.1 + chunked + SSE + JSON framing fuzzing (bounded response cap).
    for dialect in [
        InferenceDialect::LlamaCompletion,
        InferenceDialect::OpenAiChatCompletions,
    ] {
        let mut cursor = Cursor::new(data);
        let mut count = 0u32;
        let _ = stream_http_sse(&mut cursor, dialect, 128 * 1024, |_ev| {
            count = count.saturating_add(1);
            if count > 256 {
                Ok(StreamControl::AbortEarly)
            } else {
                Ok(StreamControl::Continue)
            }
        });
    }

    // 3. Loopback endpoint, HTTP request-line injection, and stream arbiter non-finite fuzzing.
    if let Ok(text) = core::str::from_utf8(data) {
        let _ = LoopbackEndpoint::parse_numeric_loopback(text);
        if let Ok(ep) = LoopbackEndpoint::parse_numeric_loopback("127.0.0.1:8080") {
            let mut sink = Vec::new();
            let _ = write_http_post_request(&mut sink, ep, text, "application/json", b"{}");
        }
        let logprobs: Vec<f64> = data
            .chunks_exact(8)
            .take(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        let _ = compute_entropy_and_margin(&logprobs);
        let mut up = UpwardInterpreter::new(ArbiterConfig::conservative(), 0, false, true);
        let _ = up.interpret_token(
            &TokenEvent {
                text: text.chars().take(64).collect(),
                top_logprobs: logprobs,
                ..TokenEvent::default()
            },
            false,
        );
    }
});
