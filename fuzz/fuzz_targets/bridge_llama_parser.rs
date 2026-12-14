// name: fuzz/fuzz_targets/bridge_llama_parser.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]
#![forbid(unsafe_code)]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use liminika_bridge_llama::{
    InferenceDialect, StreamControl, parse_sse_json_event, stream_http_sse,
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
});
