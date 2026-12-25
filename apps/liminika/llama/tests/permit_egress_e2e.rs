// name: apps/liminika/llama/tests/permit_egress_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end verification of `step_kernel_validated -> Clearance<Action, JunctionMatchInfo> ->
//! EgressPermit::from_action_clearance -> TcpLoopbackConnector::connect_with_permit`.
//!
//! Runs with zero test-only permit backdoors while keeping `liminika-platform-net` strictly
//! dependent on `liminika-codec` alone (`0 kernel`, `0 runtime`).

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;

use liminika_kernel::{
    ContactLens, JunctionMatchInfo, JunctionPolicy, KernelInput, KernelMode, KernelPolicy,
    KernelState, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec,
    ResidualPolicy, SpaceTopology, ValidatedTopology, step_kernel_validated,
};
use liminika_liminal::{
    Action, Clearance, LACUNA_CODE_EXTERIOR, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PolicyTag,
    PortObservation, Q7_MAX, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, ScopeFrame,
};
use liminika_platform_net::{LoopbackEndpoint, LoopbackTransportConfig, TcpLoopbackConnector};
use liminika_runtime::{EgressPermit, LoopbackConfinedPermit, NetError};

fn step_for_action_clearance(
    port_tags: PolicyTag,
    port_restrict: u8,
) -> Option<Clearance<Action, JunctionMatchInfo>> {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
    topo.lane_count = 1;
    topo.ports[0] = PortSpec::new(port_tags, port_restrict, PORT_ROLE_ANCHOR);
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
    topo.lanes[0] = LaneSpec::new(0b11, 0b10, 64, LANE_FLAG_BYPASS_OK);
    topo.recompute_masks();
    let validated = ValidatedTopology::try_new(topo).expect("valid topology");
    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
        contact_lens: ContactLens::open(0x5566_7788, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 8,
    };
    let mut state = KernelState::new(0, 0);
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(0b11, 0b11, 0);
    input.observations[0] = PortObservation {
        locality_sig: 0x5566_7788,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        conflict_q7: 64,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    input.observations[1] = PortObservation {
        locality_sig: 0x5566_7788,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        conflict_q7: 64,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    let decision = step_kernel_validated(validated.as_ref(), &policy, &mut state, &input);
    decision.junctions.primary_action_clearance
}

#[test]
fn real_kernel_action_clearance_gates_loopback_connect_and_blocks_internal_forgery() {
    // 1. Internal-memory spaces carrying SECRET / LOCAL_ONLY / RESTRICT_NO_EGRESS /
    //    RESTRICT_LOCAL_ONLY cannot forge an EgressPermit even though Lv.1 grants an internal
    //    Action clearance (no egress_sink port attached).
    for (tag, restrict) in [
        (PolicyTag::new(POLICY_TAG_SECRET), 0),
        (PolicyTag::new(POLICY_TAG_LOCAL_ONLY), 0),
        (PolicyTag::NONE, RESTRICT_NO_EGRESS),
        (PolicyTag::NONE, RESTRICT_LOCAL_ONLY),
    ] {
        let internal_action = step_for_action_clearance(tag, restrict)
            .expect("internal memory space mints internal Action clearance");
        assert_eq!(
            EgressPermit::from_action_clearance(internal_action, 0xCAFE_BABE, true).unwrap_err(),
            NetError::EgressDenied
        );
    }

    // 2. Zero topology_crc32 fails closed on BOTH EgressPermit and LoopbackConfinedPermit.
    let zero_crc_action =
        step_for_action_clearance(PolicyTag::NONE, 0).expect("clean action clearance");
    assert_eq!(
        EgressPermit::from_action_clearance(zero_crc_action, 0, true).unwrap_err(),
        NetError::EgressDenied
    );
    let zero_crc_confined = step_for_action_clearance(
        PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
    )
    .expect("confined action clearance");
    assert_eq!(
        LoopbackConfinedPermit::from_action_clearance(zero_crc_confined, 0).unwrap_err(),
        NetError::EgressDenied
    );

    // 3. Clean public Action clearance -> EgressPermit -> real loopback TCP connection succeeds,
    //    and local confined Action clearance -> LoopbackConfinedPermit -> real loopback TCP
    //    connection succeeds (separate permit type from EgressPermit).
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback listener");
    let port = listener.local_addr().expect("local addr").port();
    let server = thread::spawn(move || {
        for expected in [b"PING", b"CONF", b"ERAS"] {
            let (mut sock, _) = listener.accept().expect("accept loopback client");
            let mut buf = [0u8; 4];
            sock.read_exact(&mut buf).expect("read ping");
            assert_eq!(&buf, expected);
            sock.write_all(b"PONG").expect("write pong");
        }
    });

    let action = step_for_action_clearance(PolicyTag::NONE, 0).expect("clean action clearance");
    let permit = EgressPermit::from_action_clearance(action, 0xCAFE_BABE, true)
        .expect("clean action mints EgressPermit");
    assert!(permit.is_public_only());
    assert_eq!(permit.topology_crc32(), 0xCAFE_BABE);

    let conn = TcpLoopbackConnector::new(LoopbackTransportConfig::conservative());
    let ep = LoopbackEndpoint::ipv4_loopback(port).expect("valid loopback endpoint");
    let mut stream = conn
        .connect_with_permit(ep, permit)
        .expect("loopback connect with verified EgressPermit must succeed");
    stream.write_all(b"PING").expect("write ping");
    let mut reply = [0u8; 4];
    stream.read_exact(&mut reply).expect("read pong");
    assert_eq!(&reply, b"PONG");
    stream.shutdown_both();

    let confined_action = step_for_action_clearance(
        PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
    )
    .expect("confined action clearance");
    let confined_permit =
        LoopbackConfinedPermit::from_action_clearance(confined_action, 0xCAFE_BABE)
            .expect("confined action mints LoopbackConfinedPermit");
    assert_eq!(confined_permit.topology_crc32(), 0xCAFE_BABE);
    let (infer_permit, erase_permit) = confined_permit.split_for_turn();
    assert_eq!(infer_permit.topology_crc32(), 0xCAFE_BABE);
    assert_eq!(erase_permit.topology_crc32(), 0xCAFE_BABE);
    let mut conf_stream = conn
        .connect_confined_inference(ep, infer_permit)
        .expect("loopback connect with verified LoopbackInferencePermit must succeed");
    conf_stream.write_all(b"CONF").expect("write confined ping");
    conf_stream.read_exact(&mut reply).expect("read pong");
    assert_eq!(&reply, b"PONG");
    conf_stream.shutdown_both();

    let mut erase_stream = conn
        .connect_confined_erase(ep, erase_permit)
        .expect("loopback connect with verified LoopbackErasePermit must succeed");
    erase_stream.write_all(b"ERAS").expect("write erase ping");
    erase_stream.read_exact(&mut reply).expect("read pong");
    assert_eq!(&reply, b"PONG");
    erase_stream.shutdown_both();
    server.join().expect("server thread");

    // F-11: `run_public_turn` rejects an EgressPermit with `public_only == false` fail-closed
    // before opening any network connection.
    let non_public_action =
        step_for_action_clearance(PolicyTag::NONE, 0).expect("clean action clearance");
    let non_public_permit =
        EgressPermit::from_action_clearance(non_public_action, 0xCAFE_BABE, false)
            .expect("non-public egress permit");
    let target =
        liminika_llm::wire_error::LoopbackTarget::ipv4_loopback(port).expect("loopback target");
    let req = liminika_llm::wire::PublicCompletionRequest::new(
        target,
        liminika_llama::WireDialect::NativeCompletion,
        liminika_llm::confinement::PublicText::new("sys"),
        liminika_llm::confinement::PublicText::new("hi"),
    );
    let mut client = liminika_llama::LlamaSidecarClient::new(
        liminika_llama::TcpLoopbackTransport::new(LoopbackTransportConfig::conservative()),
        liminika_llama::SidecarClientConfig::new(liminika_runtime::AxisId::new(0).unwrap()),
    );
    let mut sink = liminika_llm::diagnostics::CoalescingEventRing::<8>::new();
    let err = client
        .run_public_turn(&req, non_public_permit, &mut sink)
        .expect_err("non-public permit must be rejected by run_public_turn");
    assert_eq!(err, liminika_llama::LlamaClientError::FailClosedAborted);
}
