// name: apps/liminika/llama/examples/live_smoke.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Opt-in manual live smoke binary for a locally running loopback `llama-server` (`0 unsafe`,
//! `0` direct `std::net` imports — invokes strictly the public `liminika-llama` API).
//!
//! Usage:
//! `cargo run --locked --manifest-path apps/liminika/llama/Cargo.toml --example live_smoke --`
//! `[127.0.0.1:8080]`
//!
//! Optional bearer token: set `LMNK_LLAMA_API_KEY` in the environment (sealed immediately inside
//! `ConfinedAuthToken` and never printed).

#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;

use liminika_llama::{
    ConfinedAuthToken, LlamaSidecarClient, LoopbackEndpoint, LoopbackTransportConfig,
    PublicCompletionRequest, SidecarClientConfig, TcpLoopbackTransport, WireDialect,
    loopback_endpoint_to_target,
};
use liminika_llm::confinement::PublicText;
use liminika_llm::diagnostics::CoalescingEventRing;
use liminika_runtime::AxisId;

fn main() -> ExitCode {
    let endpoint_arg = env::args()
        .nth(1)
        .unwrap_or_else(|| "127.0.0.1:8080".to_string());
    let endpoint = match LoopbackEndpoint::parse_numeric_loopback(&endpoint_arg) {
        Ok(ep) => ep,
        Err(err) => {
            eprintln!("invalid loopback endpoint: {err}");
            return ExitCode::from(2);
        }
    };

    let transport = TcpLoopbackTransport::new(LoopbackTransportConfig::conservative());
    let Some(axis) = AxisId::new(0) else {
        return ExitCode::FAILURE;
    };
    let mut client = LlamaSidecarClient::new(transport, SidecarClientConfig::new(axis));

    if let Ok(raw_key) = env::var("LMNK_LLAMA_API_KEY")
        && !raw_key.is_empty()
    {
        match ConfinedAuthToken::new(raw_key) {
            Ok(tok) => client.set_auth_token(Some(tok)),
            Err(err) => {
                eprintln!("rejected LMNK_LLAMA_API_KEY: {err}");
                return ExitCode::from(2);
            }
        }
    }

    let target = match loopback_endpoint_to_target(endpoint) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("invalid loopback target: {err}");
            return ExitCode::from(2);
        }
    };

    let mut req = PublicCompletionRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        PublicText::new("Reply with one short word: ok"),
    );
    req.max_tokens = 16;
    req.temperature = 0.0;

    let mut sink = CoalescingEventRing::<32>::new();
    match client.run_public_turn(&req, &mut sink) {
        Ok(res) => {
            println!(
                "LIVE_SMOKE_OK attempts={} kv_tainted={} text_len={}",
                res.attempts,
                res.kv_tainted_by_confined,
                res.text.len()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("LIVE_SMOKE_ERR {err}");
            ExitCode::FAILURE
        }
    }
}
