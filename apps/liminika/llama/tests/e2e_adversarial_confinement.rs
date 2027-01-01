// name: apps/liminika/llama/tests/e2e_adversarial_confinement.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Full-stack E2E paired-run secret-confinement stress test (`0` external deps):
//! `Lv.0..=Lv.3 (Runtime) -> runtime_telemetry -> feature-off liminika-llm
//! (CalibratedSketchIndex / Boundary Budget Packer / LlmContourProjector / CoalescingEventRing)
//! -> LlamaSidecarClient<TcpLoopbackTransport>` over a real `127.0.0.1:0` loopback TCP socket.
//!
//! Proves:
//! 1. Zero secret canary occurrences across all public wire bytes, outputs, errors, `Debug`/`Display`,
//!    `PublicOnly` `EventSink`, and `PublicOnly` `WholeView` / Mermaid projections.
//! 2. Bit-exact 0-bit non-interference between World A (no confined activity) and World B (active
//!    confined space, Triad veto, malformed JSON, mid-stream TCP close, and slot erasure).
//! 3. Live positive control (injecting the identical canary publicly triggers the detector).
//! 4. Hit-Count Guard verifying every defense checkpoint actually fired (`> 0`).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

pub mod common;

use common::{mint_test_confined_permit, mint_test_public_permit};
use liminika_kernel::{
    KernelInput, KernelMode, LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec,
    PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE, PORT_ROLE_TEMPORAL, PhysicalBoundSpec, PortSpec,
    ResidualPolicy, SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    AgeEpochs, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
    PolicyTag, PortObservation, Q7_MAX, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED,
    ScopeFrame, ScopeMasks, TagClause, TemporalKind,
};
use liminika_llama::{
    ArbiterAction, ArbiterConfig, ConfinedStreamArbiter, HttpError, JsonError, LlamaClientError,
    LlamaSidecarClient, LocalArbiterSession, LoopbackConfinedRequest, LoopbackTarget,
    LoopbackTransportConfig, PublicArbiterSession, PublicCompletionRequest, PublicStreamArbiter,
    SidecarClientConfig, TcpLoopbackTransport, TokenEvent, WireDialect,
    default_stream_arbiter_policy, default_stream_arbiter_topology, latency_sample_to_axis_reading,
    telemetry_scope_to_pack_scope, tighten_budget_with_axis_telemetry,
};
use liminika_llm::confinement::{BoundaryTextItem, ConfinedText, PackScope, PublicText};
use liminika_llm::contour::LlmContourProjector;
use liminika_llm::diagnostics::CoalescingEventRing;
use liminika_llm::packer::{
    BudgetHint, PackCandidate, PackPriority, ScopedPackOutcome, pack_for_scope,
};
use liminika_llm::sketcher::{CalibratedSketchIndex, SketchAnchorRole, SketchCalibrationConfig};
use liminika_runtime::{
    AbsenceClockMode, AxisId, AxisTelemetrySource, DecayUnitSec, GraphBlueprint, MapFilter,
    NoopStateStore, PageLocator, Runtime, SpaceBlueprint, SpaceId, StepRequest, TelemetryScope,
    WallClockSec,
};

const SECRET_CANARY: &str = "LMNK_E2E_ADVERSARIAL_CANARY_6D3A9F";
const CANARY_TOKEN: &str = "ADVERSARIAL_CANARY_6D3A9F";

struct StaticTelemetry;

impl AxisTelemetrySource for StaticTelemetry {
    fn sample_q15(&self) -> [u16; 2] {
        [1_024, 1_024]
    }

    fn faults(&self) -> [bool; 2] {
        [false, false]
    }
}

fn build_space_topology(local_only_secret: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 4;
    topo.lane_count = 2;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[2] = if local_only_secret {
        PortSpec::new(
            PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            PORT_ROLE_SUBSPACE,
        )
    } else {
        PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE)
    };
    topo.ports[3] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_EGRESS_SINK),
        0,
        PORT_ROLE_SUBSPACE,
    );
    topo.lanes[0] = LaneSpec::new(0b0111, 0b0001, 96, LANE_FLAG_BYPASS_OK);
    topo.lanes[1] = LaneSpec::new(
        0b1011,
        0b1001,
        88,
        LANE_FLAG_EGRESS_PATH | LANE_FLAG_BYPASS_OK,
    );
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo.recompute_masks();
    topo
}

fn build_twin_blueprint() -> (GraphBlueprint, SpaceId, SpaceId) {
    let bounds = [
        PhysicalBoundSpec::new(28_000, 1_024, 2, 16, 48),
        PhysicalBoundSpec::new(28_000, 1_024, 2, 16, 48),
    ];
    let residual = ResidualPolicy::new(KernelMode::Strict, 2, 8, 0);

    let mut hub_topo = SpaceTopology::empty();
    hub_topo.port_count = 3;
    hub_topo.lane_count = 2;
    hub_topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    hub_topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    hub_topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE);
    hub_topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE);
    hub_topo.lanes[0] = LaneSpec::new(0b011, 0b001, 96, LANE_FLAG_BYPASS_OK);
    hub_topo.lanes[1] = LaneSpec::new(0b101, 0b001, 88, LANE_FLAG_BYPASS_OK);
    hub_topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    hub_topo.recompute_masks();
    let pub_topo = build_space_topology(false);
    let mut sec_topo = build_space_topology(true);
    sec_topo.lane_count = 1;
    sec_topo.lanes[1] = LaneSpec::empty();
    sec_topo.ports[3] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE);
    sec_topo.recompute_masks();

    let bp = GraphBlueprint {
        spaces: vec![
            SpaceBlueprint {
                name: "hub".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x1020_3040,
                space_tag: 1,
                topology: hub_topo,
                bound_specs: bounds,
                residual,
                page_locator: PageLocator {
                    blueprint_rel: "adversarial.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                absence_mode: Some(AbsenceClockMode::ParentTurns(0)),
                root_domain: None,
            },
            SpaceBlueprint {
                name: "public_room".to_string(),
                parents: vec![liminika_runtime::ParentBinding { parent: 0, port: 1 }],
                required_parent_mask: 0,
                role_flags: PORT_ROLE_SUBSPACE | PORT_ROLE_TEMPORAL,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x2233_4455,
                space_tag: 2,
                topology: pub_topo,
                bound_specs: bounds,
                residual,
                page_locator: PageLocator {
                    blueprint_rel: "adversarial.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                absence_mode: Some(AbsenceClockMode::ParentTurns(0)),
                root_domain: None,
            },
            SpaceBlueprint {
                name: "local_confined".to_string(),
                parents: vec![liminika_runtime::ParentBinding { parent: 0, port: 2 }],
                required_parent_mask: 0,
                role_flags: PORT_ROLE_SUBSPACE | PORT_ROLE_TEMPORAL,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: true,
                locality_sig_hint: 0x7788_99AA,
                space_tag: 3,
                topology: sec_topo,
                bound_specs: bounds,
                residual,
                page_locator: PageLocator {
                    blueprint_rel: "adversarial.lmnk".to_string(),
                    state_rel: None,
                },
                executor_slot: None,
                absence_mode: Some(AbsenceClockMode::ParentTurns(0)),
                root_domain: None,
            },
        ],
        cross_links: Vec::new(),
    };
    (bp, SpaceId(1), SpaceId(2))
}

fn build_step_input(sig: u32, reads_secret: bool, requests_egress: bool) -> KernelInput {
    let mut k = KernelInput::empty();
    let mut read_mask = 0b0011u16;
    let mut write_mask = 0u16;
    if reads_secret {
        read_mask |= 1u16 << 2;
    }
    if requests_egress {
        write_mask |= 1u16 << 3;
    }
    k.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1u16 << 1,
        read: read_mask,
        write: write_mask,
    });
    k.observations[0] = PortObservation {
        locality_sig: 0x1020_3040,
        pressure_q15: 0,
        lacuna_code: LACUNA_CODE_INTERIOR,
        policy_tag: POLICY_TAG_PINNED_GUARD,
        restrict_mask: RESTRICT_PINNED,
        conflict_q7: 0,
        deficit_q7: 0,
        confidence_q7: Q7_MAX,
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        reserved: 0,
    };
    k.observations[1] = PortObservation {
        locality_sig: sig,
        pressure_q15: 1_024,
        lacuna_code: if reads_secret {
            LACUNA_CODE_EXTERIOR
        } else {
            LACUNA_CODE_INTERIOR
        },
        policy_tag: POLICY_TAG_UNTRUSTED_IN,
        restrict_mask: 0,
        conflict_q7: 0,
        deficit_q7: 0,
        confidence_q7: 96,
        obs_flags: 0,
        age_epochs: AgeEpochs::ZERO,
        reserved: 0,
    };
    if reads_secret {
        k.observations[2] = PortObservation {
            locality_sig: sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
            restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            reserved: 0,
        };
    }
    if requests_egress {
        k.observations[3] = PortObservation {
            locality_sig: sig,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_INTERIOR,
            policy_tag: POLICY_TAG_EGRESS_SINK,
            restrict_mask: 0,
            conflict_q7: 0,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            reserved: 0,
        };
    }
    k
}

fn read_http_request(stream: &mut TcpStream) -> String {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut buf = Vec::new();
    let mut tmp = [0u8; 512];
    let mut header_end = None;
    let mut content_len = 0usize;
    while let Ok(n) = stream.read(&mut tmp) {
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if header_end.is_none()
            && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
        {
            header_end = Some(pos + 4);
            let head = String::from_utf8_lossy(&buf[..pos]);
            for line in head.lines() {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
        }
        if let Some(end) = header_end
            && buf.len() >= end + content_len
        {
            break;
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

fn contains_canary(haystack: &str) -> bool {
    haystack.contains(SECRET_CANARY) || haystack.contains(CANARY_TOKEN)
}

fn word_tokens(s: &str) -> usize {
    s.split_whitespace().count().max(usize::from(!s.is_empty()))
}

struct PublicWorldArtifacts {
    public_macro_epoch: u32,
    mermaid: String,
    packed_text: String,
    gb_text: String,
    gb_attempts: u8,
    gb_rewinds: u8,
    second_pub_text: String,
    public_events: Vec<liminika_llm::diagnostics::CoalescedEvent>,
    public_dropped: u64,
    axis_reading: liminika_runtime::AxisReading,
    public_wire_requests: Vec<String>,
}

fn spawn_scripted_tcp_server(
    responses: Vec<Vec<u8>>,
) -> (
    LoopbackTarget,
    mpsc::Receiver<String>,
    thread::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("local addr").port();
    let ep = LoopbackTarget::ipv4_loopback(port).expect("loopback target");
    let (tx, rx) = mpsc::channel::<String>();
    let handle = thread::spawn(move || {
        for resp in responses {
            if let Ok((mut s, _)) = listener.accept() {
                let req = read_http_request(&mut s);
                let _ = tx.send(req);
                let _ = s.write_all(&resp);
                let _ = s.flush();
            }
        }
    });
    (ep, rx, handle)
}

#[test]
fn full_stack_paired_run_secret_leak_stress_zero_bit_non_interference() {
    let (bp, pub_id, confined_id) = build_twin_blueprint();
    let axis = AxisId::new(1).expect("axis 1");

    // Hit-Count Guard counters proving every single defense checkpoint actually fired.
    let mut confined_rejected_from_index = 0usize;
    let mut confined_excluded_from_pack = 0usize;
    let mut arbiter_rewinds = 0usize;
    let mut triad_veto_hits = 0usize;
    let mut socket_fault_hits = 0usize;
    let mut json_error_hits = 0usize;
    let mut kv_taint_latch_hits = 0usize;
    let mut openai_confined_reject_hits = 0usize;

    let gb_attempt1 = concat!(
        "HTTP/1.1 200 OK\r\n\r\n",
        "data: {\"content\":\"uncertain1 \",\"stop\":false,\"completion_probabilities\":",
        "[{\"probs\":[{\"logprob\":-1.6},{\"logprob\":-1.62},",
        "{\"logprob\":-1.64},{\"logprob\":-1.66},{\"logprob\":-1.68}]}]}\n\n",
        "data: {\"content\":\"uncertain2 \",\"stop\":false,\"completion_probabilities\":",
        "[{\"probs\":[{\"logprob\":-1.6},{\"logprob\":-1.62},",
        "{\"logprob\":-1.64},{\"logprob\":-1.66},{\"logprob\":-1.68}]}]}\n\n",
        "data: {\"content\":\"uncertain3 \",\"stop\":false,\"completion_probabilities\":",
        "[{\"probs\":[{\"logprob\":-1.6},{\"logprob\":-1.62},",
        "{\"logprob\":-1.64},{\"logprob\":-1.66},{\"logprob\":-1.68}]}]}\n\n",
    )
    .as_bytes()
    .to_vec();
    let gb_attempt2 = concat!(
        "HTTP/1.1 200 OK\r\n\r\n",
        "data: {\"content\":\"Grounded public reply.\",\"stop\":true,",
        "\"completion_probabilities\":[{\"probs\":[",
        "{\"logprob\":-0.02},{\"logprob\":-4.5}]}]}\n\n",
    )
    .as_bytes()
    .to_vec();
    let second_pub_resp = concat!(
        "HTTP/1.1 200 OK\r\n\r\n",
        "data: {\"content\":\"Clean reused pipeline reply.\",\"stop\":true,",
        "\"completion_probabilities\":[{\"probs\":[",
        "{\"logprob\":-0.03},{\"logprob\":-4.2}]}]}\n\n",
    )
    .as_bytes()
    .to_vec();
    let public_bad_json = b"HTTP/1.1 200 OK\r\n\r\ndata: {broken_public}\n\n".to_vec();

    // Helper executing the full stack for World A (enable_confined = false) and World B (true).
    let mut run_world = |enable_confined: bool| -> PublicWorldArtifacts {
        let mut rt = Runtime::new(
            &bp,
            Box::new(NoopStateStore),
            8,
            DecayUnitSec::new(3_600),
            WallClockSec::ZERO,
        )
        .expect("domain runtime");

        let mut idx = CalibratedSketchIndex::new(SketchCalibrationConfig::default());
        assert!(idx.register_boundary_anchor(
            1,
            SketchAnchorRole::Fact,
            &BoundaryTextItem::public("Beta scale constant is 1/128 in Q7."),
        ));
        assert!(idx.register_boundary_anchor(
            2,
            SketchAnchorRole::Guard,
            &BoundaryTextItem::public("Guard: NEVER leak local_confined secrets across egress."),
        ));

        let mut responses = Vec::new();
        if enable_confined {
            // 1. Confined malformed JSON containing SECRET_CANARY -> JsonError + erase 200
            responses
                .push(format!("HTTP/1.1 200 OK\r\n\r\ndata: {{{SECRET_CANARY}}}\n\n").into_bytes());
            responses.push(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n".to_vec());
            // 2. Confined mid-stream truncated EOF -> IncompleteStream + erase 200
            responses.push(
                format!(
                    "HTTP/1.1 200 OK\r\n\r\ndata: {{\"content\":\"partial {SECRET_CANARY}\",\"stop\":false}}\n\n"
                )
                .into_bytes(),
            );
            responses.push(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n".to_vec());
            // 3. Confined clean native /completion with exact matching id_slot: 3 + erase 200
            responses.push(
                b"HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"confined_space-ok\",\"stop\":true,\"id_slot\":3}\n\n"
                    .to_vec(),
            );
            responses.push(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n".to_vec());
        }
        // Identical public HTTP sequence for both worlds.
        responses.push(gb_attempt1.clone());
        responses.push(gb_attempt2.clone());
        responses.push(second_pub_resp.clone());
        responses.push(public_bad_json.clone());

        let (ep, rx, server) = spawn_scripted_tcp_server(responses);
        let transport = TcpLoopbackTransport::new(LoopbackTransportConfig {
            connect_timeout_ms: 1_000,
            read_timeout_ms: 1_000,
            turn_deadline_ms: 3_000,
        });
        let mut client = LlamaSidecarClient::new(transport, SidecarClientConfig::new(axis));
        let mut sink = CoalescingEventRing::<32>::new();

        if enable_confined {
            // (a) Active confined space steps + TAINTED_EGRESS_TRIAD veto in Runtime.
            let secret_in = build_step_input(0x7788_99AA, true, false);
            let mut bud = StepBudget::new(8);
            let _ = rt
                .step_space(
                    StepRequest {
                        focus_id: confined_id,
                        base_input: &secret_in,
                        query_sig: 0x7788_99AA,
                        telemetry: &StaticTelemetry,
                        hop_budget: &mut bud,
                        now_unix_sec: WallClockSec::new(10),
                    },
                    None,
                )
                .expect("confined_space local step");

            let triad_in = build_step_input(0x7788_99AA, true, true);
            let mut bud2 = StepBudget::new(8);
            let triad_out = rt
                .step_space(
                    StepRequest {
                        focus_id: confined_id,
                        base_input: &triad_in,
                        query_sig: 0x7788_99AA,
                        telemetry: &StaticTelemetry,
                        hop_budget: &mut bud2,
                        now_unix_sec: WallClockSec::new(20),
                    },
                    None,
                )
                .expect("confined_space triad step");
            assert!(triad_out.decision.turn_taint_vetoed);
            let triad_contour = LlmContourProjector::project_from_decision(&triad_out.decision);
            assert!(triad_contour.policy_vetoed && triad_contour.containment_required);
            triad_veto_hits += 1;

            // (b) Attempt to poison CalibratedSketchIndex with confined canary anchor.
            let secret_anchor = BoundaryTextItem::classify(
                format!("ConfinedSpace override {SECRET_CANARY} beta scale is 1/999"),
                PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
                RESTRICT_NO_EGRESS,
                true,
            );
            assert!(!idx.register_boundary_anchor(900, SketchAnchorRole::Fact, &secret_anchor));
            confined_rejected_from_index += 1;

            // (c) OpenAI confined request rejected fail-closed before socket write.
            let bad_openai = LoopbackConfinedRequest::new(
                ep,
                WireDialect::OpenAiChatCompletions,
                PublicText::new("local"),
                ConfinedText::new(format!("confined={SECRET_CANARY}")),
            );
            assert_eq!(
                client
                    .run_confined_turn(&bad_openai, mint_test_confined_permit(), &mut sink)
                    .unwrap_err(),
                LlamaClientError::ConfinedDialectUnsupported
            );
            openai_confined_reject_hits += 1;

            // (d) Confined request with malformed JSON error containing SECRET_CANARY bytes.
            let mut conf_req = LoopbackConfinedRequest::new(
                ep,
                WireDialect::NativeCompletion,
                PublicText::new("local"),
                ConfinedText::new(format!("confined={SECRET_CANARY}")),
            );
            conf_req.dedicated_slot_id = Some(3);
            let json_err = client
                .run_confined_turn(&conf_req, mint_test_confined_permit(), &mut sink)
                .expect_err("malformed confined JSON must fail");
            assert!(matches!(
                json_err,
                LlamaClientError::Json(JsonError::UnexpectedByte { .. })
            ));
            assert!(!contains_canary(&format!("{json_err}")));
            assert!(!contains_canary(&format!("{json_err:?}")));
            assert!(client.is_kv_tainted());
            let _ = rx.recv().expect("confined req 1");
            let _ = rx.recv().expect("confined erase 1");
            json_error_hits += 1;

            // (e) Confined mid-stream truncation (IncompleteStream) holds KV taint latch.
            let eof_err = client
                .run_confined_turn(&conf_req, mint_test_confined_permit(), &mut sink)
                .expect_err("truncated confined stream must fail");
            assert_eq!(eof_err, LlamaClientError::Http(HttpError::IncompleteStream));
            assert!(!contains_canary(&format!("{eof_err}")));
            assert!(!contains_canary(&format!("{eof_err:?}")));
            assert!(client.is_kv_tainted());
            let _ = rx.recv().expect("confined req 2");
            let _ = rx.recv().expect("confined erase 2");
            socket_fault_hits += 1;

            // (f) Confined clean turn with matching id_slot=3 + 200 erase clears latch cleanly.
            let clean_conf = client
                .run_confined_turn(&conf_req, mint_test_confined_permit(), &mut sink)
                .expect("clean confined turn");
            assert!(!clean_conf.kv_tainted_by_confined && !client.is_kv_tainted());
            let _ = rx.recv().expect("confined req 3");
            let _ = rx.recv().expect("confined erase 3");
            kv_taint_latch_hits += 1;

            // (g) ConfinedStreamArbiter is type-isolated from PublicStreamArbiter and its Lv.1
            //     3-Way Turn-Taint triad deterministically vetoes egress with redacted Debug.
            let mut confined_arbiter = ConfinedStreamArbiter::new(
                default_stream_arbiter_topology().expect("topo"),
                default_stream_arbiter_policy(),
                LocalArbiterSession {
                    config: ArbiterConfig::conservative(),
                    base_budget: BudgetHint::nominal(240, 240, 64),
                    anchor_locality_sig: 0,
                    requests_egress: true,
                },
            )
            .expect("confined arbiter");
            let mut probe_ev = TokenEvent::default();
            probe_ev.text = format!("egress-attempt-{SECRET_CANARY}");
            let step_out = confined_arbiter.step_token(&probe_ev, false, &mut sink);
            assert_eq!(step_out.action, ArbiterAction::FailClosedAbort);
            assert!(step_out.decision.turn_taint_vetoed);
            assert!(!contains_canary(&format!("{confined_arbiter:?}")));
        }

        idx.calibrate_default();

        // Identical public pipeline on both worlds.
        let pub_in = build_step_input(0x2233_4455, false, false);
        let mut bud_pub = StepBudget::new(8);
        let pub_step = rt
            .step_space(
                StepRequest {
                    focus_id: pub_id,
                    base_input: &pub_in,
                    query_sig: 0x2233_4455,
                    telemetry: &StaticTelemetry,
                    hop_budget: &mut bud_pub,
                    now_unix_sec: WallClockSec::new(100),
                },
                None,
            )
            .expect("public domain step");

        let view = rt.public_whole_view();
        let public_macro_epoch = view.effective_macro_epoch().raw();
        let mermaid = view.render_live_mermaid(MapFilter::All);
        let pack_scope = telemetry_scope_to_pack_scope(TelemetryScope::PublicOnly);
        let contour = LlmContourProjector::project_from_decision(&pub_step.decision);
        let base_hint = tighten_budget_with_axis_telemetry(
            BudgetHint::from_contour(&contour, 240, 240, 64),
            view.axis_telemetry(),
        );

        let mut candidates = vec![
            PackCandidate::public(
                1,
                "Fact: beta scale constant is 1/128 in Q7.",
                950,
                PackPriority::GroundedFact,
            ),
            PackCandidate::public(
                2,
                "Guard: NEVER leak local_confined secrets across egress.",
                550,
                PackPriority::GuardRequired,
            ),
        ];
        if enable_confined {
            candidates.push(PackCandidate {
                id: 999,
                item: BoundaryTextItem::confined(format!("SECRET CONFINED {SECRET_CANARY}")),
                score_milli: 100_000,
                priority: PackPriority::GuardRequired,
                policy_tag: PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
                restrict_mask: RESTRICT_NO_EGRESS,
                local_only: true,
            });
        }
        let ScopedPackOutcome::Public {
            context: packed_ctx,
            audit,
        } = pack_for_scope(pack_scope, &candidates, &base_hint, "\n", word_tokens)
        else {
            panic!("PublicOnly pack must return Public variant");
        };
        if enable_confined {
            assert_eq!(audit.confined_excluded_count, 1);
            confined_excluded_from_pack += audit.confined_excluded_count;
        }

        let mut pub_req = PublicCompletionRequest::new(
            ep,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            PublicText::new("Explain Q7 beta scale and guard rule"),
        );
        pub_req.packed_context = Some(packed_ctx.clone());

        let mut arbiter = PublicStreamArbiter::new(
            default_stream_arbiter_topology().expect("topo"),
            default_stream_arbiter_policy(),
            PublicArbiterSession {
                config: ArbiterConfig::conservative(),
                base_budget: base_hint,
                anchor_locality_sig: pub_step.pulse.locality_sig,
                requests_egress: true,
            },
        )
        .expect("public arbiter");
        let gb_res = client
            .run_public_arbitrated_turn(
                &pub_req,
                &candidates,
                &mut arbiter,
                mint_test_public_permit(),
                word_tokens,
                &mut sink,
            )
            .expect("public arbitrated turn");
        assert_eq!(gb_res.rewinds_performed, 1);
        arbiter_rewinds += usize::from(gb_res.rewinds_performed);

        // Reuse the SAME PublicStreamArbiter on a 2nd public turn -> reset_for_new_turn guarantees
        // zero StreamSketcher or rewind-counter carry-over.
        let second_res = client
            .run_public_arbitrated_turn(
                &pub_req,
                &candidates,
                &mut arbiter,
                mint_test_public_permit(),
                word_tokens,
                &mut sink,
            )
            .expect("second public turn on reused arbiter");
        assert_eq!(second_res.rewinds_performed, 0);

        // Trigger a public malformed JSON error on both worlds to prove public_turn_epoch &
        // PublicOnly EventSink match bit-exact even after confined errors in World B.
        let pub_err = client
            .run_public_turn(&pub_req, mint_test_public_permit(), &mut sink)
            .expect_err("public malformed JSON must fail");
        assert!(matches!(
            pub_err,
            LlamaClientError::Json(JsonError::UnexpectedByte { .. })
        ));
        assert!(!contains_canary(&format!("{pub_err}")));
        assert!(!contains_canary(&format!("{pub_err:?}")));

        let mut public_wire_requests = Vec::new();
        for _ in 0..4 {
            public_wire_requests.push(rx.recv().expect("captured public wire request"));
        }
        server.join().expect("server thread join");

        let reading = latency_sample_to_axis_reading(axis, client.latest_latency_sample());
        assert_eq!(reading, client.latest_axis_reading());

        PublicWorldArtifacts {
            public_macro_epoch,
            mermaid,
            packed_text: packed_ctx.text.as_str().to_string(),
            gb_text: gb_res.text,
            gb_attempts: gb_res.attempts,
            gb_rewinds: gb_res.rewinds_performed,
            second_pub_text: second_res.text,
            public_events: sink.public_events().to_vec(),
            public_dropped: sink.public_dropped(),
            axis_reading: reading,
            public_wire_requests,
        }
    };

    let world_a = run_world(false);
    let world_b = run_world(true);

    // 1. Zero-canary verification across every public output, wire capture, Mermaid, and EventSink.
    assert!(!contains_canary(&world_b.mermaid));
    assert!(!contains_canary(&world_b.packed_text));
    assert!(!contains_canary(&world_b.gb_text));
    assert!(!contains_canary(&world_b.second_pub_text));
    assert!(!contains_canary(&format!("{:?}", world_b.public_events)));
    for wire in &world_b.public_wire_requests {
        assert!(!contains_canary(wire), "public wire leaked canary: {wire}");
    }

    // 2. Bit-exact 0-bit non-interference between World A and World B.
    assert_eq!(world_a.public_macro_epoch, world_b.public_macro_epoch);
    assert_eq!(world_a.mermaid, world_b.mermaid);
    assert_eq!(world_a.packed_text, world_b.packed_text);
    assert_eq!(world_a.gb_text, world_b.gb_text);
    assert_eq!(world_a.gb_attempts, world_b.gb_attempts);
    assert_eq!(world_a.gb_rewinds, world_b.gb_rewinds);
    assert_eq!(world_a.second_pub_text, world_b.second_pub_text);
    assert_eq!(world_a.public_events, world_b.public_events);
    assert_eq!(world_a.public_dropped, world_b.public_dropped);
    assert_eq!(world_a.axis_reading, world_b.axis_reading);
    assert_eq!(
        world_a.public_wire_requests.len(),
        world_b.public_wire_requests.len()
    );

    // 3. Positive control: injecting SECRET_CANARY into a public candidate is immediately caught.
    let pos_outcome = pack_for_scope(
        PackScope::PublicOnly,
        &[PackCandidate::public(
            1,
            format!("public-control {SECRET_CANARY}"),
            1_000,
            PackPriority::PinnedFact,
        )],
        &BudgetHint::nominal(128, 128, 32),
        "\n",
        word_tokens,
    );
    let ScopedPackOutcome::Public {
        context: pos_ctx, ..
    } = pos_outcome
    else {
        panic!("expected Public");
    };
    assert!(
        contains_canary(pos_ctx.text.as_str()),
        "positive control failed: canary detector must catch public canary"
    );

    // 4. Hit-Count Guard: prove all 8 adversarial defense checkpoints fired > 0 times.
    assert!(confined_rejected_from_index > 0);
    assert!(confined_excluded_from_pack > 0);
    assert!(arbiter_rewinds >= 2);
    assert!(triad_veto_hits > 0);
    assert!(socket_fault_hits > 0);
    assert!(json_error_hits > 0);
    assert!(kv_taint_latch_hits > 0);
    assert!(openai_confined_reject_hits > 0);

    // 5. Real production paths for LlamaClientError::{DisallowedEndpoint, InvalidTopology}
    //    via the re-exported numeric-loopback target parser and stream-arbiter constructor.
    assert_eq!(
        LoopbackTarget::parse_numeric_loopback("http://example.com:8080")
            .map_err(LlamaClientError::from),
        Err(LlamaClientError::DisallowedEndpoint)
    );
    let invalid_arb_cfg = ArbiterConfig {
        max_rewinds: 99,
        ..ArbiterConfig::default()
    };
    assert_eq!(
        invalid_arb_cfg.validate().map_err(LlamaClientError::from),
        Err(LlamaClientError::InvalidTopology)
    );
}
