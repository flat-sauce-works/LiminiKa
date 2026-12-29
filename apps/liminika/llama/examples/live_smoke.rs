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
//! `ConfinedOutboundBearerToken` and never printed).

#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;

use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, ResidualPolicy,
    SpaceTopology, ValidatedTopology, step_kernel_validated,
};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, PolicyTag, PortObservation, Q7_MAX, ScopeFrame, ScopeMasks,
};
use liminika_llama::{
    ConfinedOutboundBearerToken, EgressPermit, LlamaSidecarClient, LoopbackEndpoint,
    LoopbackTransportConfig, PublicCompletionRequest, SidecarClientConfig, TcpLoopbackTransport,
    WireDialect, loopback_endpoint_to_target,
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
        match ConfinedOutboundBearerToken::new(raw_key) {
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

    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
    topo.lane_count = 1;
    topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
    topo.lanes[0] = LaneSpec::new(0b11, 0b10, 64, LANE_FLAG_BYPASS_OK);
    topo.recompute_masks();
    let Ok(validated) = ValidatedTopology::try_new(topo) else {
        return ExitCode::FAILURE;
    };
    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
        contact_lens: ContactLens::open(0x5566_7788, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 8,
    };
    let mut state = KernelState::new(0, 0);
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b11,
        read: 0b11,
        write: 0,
    });
    input.observations[0] = PortObservation {
        locality_sig: 0x5566_7788,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        conflict_q7: 64,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    input.observations[1] = input.observations[0];
    let decision = step_kernel_validated(validated.as_ref(), &policy, &mut state, &input);
    let Some(clearance) = decision.junctions.primary_action_clearance else {
        return ExitCode::FAILURE;
    };
    let Ok(permit) = EgressPermit::from_action_clearance(clearance, 0x5566_7788, true) else {
        return ExitCode::FAILURE;
    };

    let mut sink = CoalescingEventRing::<32>::new();
    match client.run_public_turn(&req, permit, &mut sink) {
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
