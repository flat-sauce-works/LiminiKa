// name: fuzz/fuzz_targets/llama_wire_parser.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! libFuzzer target exercising zero-DOM HTTP/chunked/SSE/JSON wire parsing and drop scrubbing.

#![no_main]
#![forbid(unsafe_code)]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use liminika_llama::{LoopbackEndpoint, loopback_endpoint_to_target};
use liminika_llm::diagnostics::CoalescingEventRing;
use liminika_llm::http::{StreamControl, stream_http_sse, write_http_post_request_with_auth};
use liminika_llm::json_stream::{TokenEvent, parse_sse_json_event};
use liminika_llm::packer::BudgetHint;
use liminika_llm::stream_arbiter::{
    ArbiterConfig, PublicArbiterSession, PublicStreamArbiter, PublicUpwardInterpreter,
    compute_entropy_and_margin_milli, default_stream_arbiter_policy,
    default_stream_arbiter_topology,
};
use liminika_llm::wire::validate_appended_partial_prefix;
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

    // 3. Zero-differential loopback parsing, HTTP request-line injection, 3-way partial-prefix
    //    stitching, and full PublicStreamArbiter / TrailingDenyWindow fuzzing.
    if let Ok(text) = core::str::from_utf8(data) {
        let r1_target = LoopbackTarget::parse_numeric_loopback(text);
        let r2_endpoint = LoopbackEndpoint::parse_numeric_loopback(text);
        assert_eq!(r1_target.is_ok(), r2_endpoint.is_ok());
        if let (Ok(t), Ok(ep)) = (r1_target, r2_endpoint) {
            assert_eq!(loopback_endpoint_to_target(ep), Ok(t));
            assert_eq!(t.host_header_value(), ep.authority_string());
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
        // 3-way UTF-8-safe partial-prefix stitching check across arbitrary char splits.
        let mut split1 = text.len() / 3;
        while split1 > 0 && !text.is_char_boundary(split1) {
            split1 -= 1;
        }
        let mut split2 = (text.len() * 2) / 3;
        while split2 < text.len() && !text.is_char_boundary(split2) {
            split2 += 1;
        }
        if split1 <= split2 {
            let base = &text[..split1];
            let gp = &text[split1..split2];
            let partial = &text[split2..];
            let _ = validate_appended_partial_prefix(base, Some(gp), partial);
            let _ = validate_appended_partial_prefix(base, None, partial);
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
            ev.top_logprobs = logprobs.clone();
            let _ = up.interpret_token(&ev, false);
        }
        if let Ok(topo) = default_stream_arbiter_topology()
            && let Ok(mut arb) = PublicStreamArbiter::new(
                topo,
                default_stream_arbiter_policy(),
                PublicArbiterSession {
                    config: ArbiterConfig::conservative(),
                    base_budget: BudgetHint::nominal(256, 256, 64),
                    anchor_locality_sig: 0,
                    requests_egress: true,
                },
            )
        {
            let _ = arb.upward_mut().register_deny_term("AWS");
            let _ = arb
                .upward_mut()
                .register_deny_term("AWS\u{30AF}\u{30E9}\u{30A6}\u{30C9}");
            let _ = arb
                .upward_mut()
                .register_deny_term("\u{308A}\u{3093}\u{3054}");
            let mut sink = CoalescingEventRing::<16>::new();
            let mut ev_full = TokenEvent::default();
            // Feed unbounded UTF-8 chunks (including >= 512 B) to stress subchunk scanning.
            ev_full.text = text.to_string();
            ev_full.top_logprobs = logprobs;
            let _ = arb.step_token(&ev_full, false, &mut sink);
            let _ = arb.finalize_stream(&mut sink);
        }
    }
});
