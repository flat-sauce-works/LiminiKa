// name: apps/liminika/kit/tests/shadow_llama_composite_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Real loopback TCP (`127.0.0.1:0`, zero fixed `sleep`, explicit thread `join()`) E2E tests
//! verifying the thin `feature = "llama"` Shadow x Llama 6-stage composite bridge:
//! - Positive control: consecutive Public turns with invariant `StablePrefix` trigger
//!   `cache_prompt: true` + `id_slot: 0` + `n_keep` + 1-slot KV reuse, 6-stage ablation switching
//!   (`0..=5`), directionless `.txt` lane mounting (`Deny` pruning + automatic `Mediate`), and
//!   generic `PublicShadowTelemetryEvent` -> NDJSON emission,
//! - Rejection & isolation control: interleaved `Confined` turns force `cache_prompt: false`,
//!   issue `/slots/{id}?action=erase`, invalidate `Public` KV prefix state immediately, preserve
//!   strict 0-bit non-interference (`INV-09`) on public telemetry/NDJSON, and reject invalid
//!   `stop`, control/BiDi, unverified `GuidedPrefill`, and `HaltFailClosed` inputs fail-closed.

#![cfg(feature = "llama")]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Duration;

use liminika_kit::{
    ColdTelemetrySink, CompositeBranchInput, KitError, MemoryTelemetrySink, ShadowAblationStage,
    ShadowCompositeBoard, ShadowLaneFragment, ShadowLlamaConfinedInput, ShadowLlamaTurnInput,
    execute_shadow_llama_confined_turn, execute_shadow_llama_public_turn,
    open_loopback_llama_client,
};
use liminika_llama::{
    GbnfGrammar, GuidedPrefill, LlamaClientError, LoopbackConfinedRequest, LoopbackTarget,
    PublicCompletionRequest, SidecarClientConfig, StopSequences, WireDialect, WireProtocolError,
};
use liminika_llm::confinement::{ConfinedText, PublicText};
use liminika_llm::diagnostics::CoalescingEventRing;
use liminika_platform_net::LoopbackTransportConfig;
use liminika_runtime::{
    Action, AgeEpochs, AxisId, Clearance, DecayUnitSec, JunctionMatchInfo, KernelInput,
    LACUNA_CODE_EXTERIOR, NetError, NoopStateStore, POLICY_TAG_SECRET, PortObservation, Q7_MAX,
    Runtime, ScopeFrame, ScopeMasks, SpaceId, StaticTelemetrySource, StepBudget, StepRequest,
    WallClockSec, compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
};
use liminika_shadow::{
    ExpansionPolicy, ExternalScoreSlot, LocalFrameSpec, NullContextProvider, ObservationSignal,
    ShadowSearchError, TELEMETRY_FLAG_DENY_PRUNED, TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE,
    TELEMETRY_FLAG_MEDIATE_FIRED, TELEMETRY_FLAG_PARETO_ACTIVE, TELEMETRY_FLAG_PREFIX_REUSED,
};
use liminika_spec::parse_and_validate_lmnk;

const STEP5_BRIDGE_BLUEPRINT: &str = r#"// name: step5_bridge.lmnk
// SPDX-License-Identifier: MIT OR Apache-2.0

lmnk 1.0

space root_public {
    cadence = 1h

    port anchor_port {
        slot = 0
        role = anchor
        tags = pinned_guard
        restrict = pinned
    }

    port pub_port {
        slot = 1
        role = subspace
        restrict = pinned
    }

    port egress_port {
        slot = 2
        role = subspace
        tags = egress_sink
    }

    port local_port {
        slot = 3
        role = subspace
    }

    lane public_egress_lane {
        ports = anchor_port | pub_port | egress_port
        required = anchor_port | egress_port
        bypass_ok = true
        egress_path = true
    }

    lane local_lane {
        ports = anchor_port | pub_port | local_port
        required = anchor_port
        bypass_ok = true
    }
}

space confined_branch {
    parents = root_public:local_port
    zone = confined
    tags = secret
    cadence = 10m
}
"#;

#[derive(Clone)]
struct SharedNdjsonSink(Arc<Mutex<MemoryTelemetrySink>>);

impl SharedNdjsonSink {
    fn new() -> Self {
        Self(Arc::new(Mutex::new(MemoryTelemetrySink::new(64))))
    }

    fn snapshot(&self) -> Vec<String> {
        self.0.lock().expect("sink lock").snapshot_lines()
    }
}

impl ColdTelemetrySink for SharedNdjsonSink {
    fn emit_ndjson_line(&mut self, line: &str) -> Result<(), KitError> {
        self.0.lock().expect("sink lock").emit_ndjson_line(line)
    }

    fn flush(&mut self) -> Result<(), KitError> {
        self.0.lock().expect("sink lock").flush()
    }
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

struct ClearanceMintContext {
    rt: Runtime,
    root_id: SpaceId,
    confined_id: SpaceId,
    topology_crc32: u32,
    tick: u64,
}

impl ClearanceMintContext {
    fn new() -> Self {
        let ast = parse_and_validate_lmnk(STEP5_BRIDGE_BLUEPRINT).expect("parse blueprint");
        let bp = compile_spec_to_blueprint(
            &ast,
            "step5_bridge.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("compile blueprint");
        let rt = Runtime::with_default_lru(
            &bp,
            Box::new(NoopStateStore::new()),
            DecayUnitSec::DISABLED,
            WallClockSec::new(1_000),
        )
        .expect("runtime");
        let topology_crc32 = rt
            .graph()
            .node(SpaceId(0))
            .expect("root node")
            .topology_crc32;
        Self {
            rt,
            root_id: SpaceId(0),
            confined_id: SpaceId(1),
            topology_crc32,
            tick: 1_000,
        }
    }

    fn step_for_action(&mut self, focus_id: SpaceId) -> Clearance<Action, JunctionMatchInfo> {
        self.tick += 1;
        let node = *self.rt.graph().node(focus_id).expect("space node");
        let sig = node.locality_sig_hint;
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b0111,
            read: 0b0111,
            write: 0b0111,
        });
        for obs in input.observations.iter_mut().take(3) {
            *obs = PortObservation {
                locality_sig: sig,
                pressure_q15: 0,
                lacuna_code: LACUNA_CODE_EXTERIOR,
                policy_tag: 0,
                restrict_mask: 0,
                conflict_q7: 64,
                deficit_q7: 0,
                confidence_q7: Q7_MAX,
                obs_flags: 0,
                age_epochs: AgeEpochs::ZERO,
                reserved: 0,
            };
        }
        let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
        let mut budget = StepBudget::new(8);
        let mut outcome = self
            .rt
            .step_space(
                StepRequest {
                    focus_id,
                    base_input: &input,
                    query_sig: sig,
                    telemetry: &telemetry,
                    hop_budget: &mut budget,
                    now_unix_sec: WallClockSec::new(self.tick),
                },
                None,
            )
            .expect("step_space must succeed");
        outcome
            .decision
            .junctions
            .primary_action_clearance
            .take()
            .expect("action clearance")
    }

    fn mint_public(&mut self) -> Clearance<Action, JunctionMatchInfo> {
        self.step_for_action(self.root_id)
    }

    fn mint_confined(&mut self) -> Clearance<Action, JunctionMatchInfo> {
        self.step_for_action(self.confined_id)
    }
}

fn spawn_scripted_loopback_server(
    responses: Vec<String>,
) -> (
    LoopbackTarget,
    mpsc::Receiver<String>,
    thread::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
    let port = listener.local_addr().expect("local addr").port();
    let target = LoopbackTarget::ipv4_loopback(port).expect("loopback target");
    let (tx, rx) = mpsc::channel::<String>();
    let handle = thread::spawn(move || {
        for body in responses {
            if let Ok((mut stream, _)) = listener.accept() {
                let raw = read_http_request(&mut stream);
                let _ = tx.send(raw);
                let _ = stream.write_all(body.as_bytes());
                let _ = stream.flush();
            }
        }
    });
    (target, rx, handle)
}

#[test]
fn positive_shadow_llama_six_stages_kv_reuse_lanes_and_ndjson_telemetry() {
    let ok_sse = |content: &str, tok: &str| {
        format!(
            concat!(
                "HTTP/1.1 200 OK\r\n\r\n",
                "data: {{\"content\":\"{}\",\"stop\":true,\"id_slot\":0,",
                "\"completion_probabilities\":[{{\"probs\":[{{\"tok_str\":\"{}\",\"logprob\":-0.1}},",
                "{{\"tok_str\":\"alt\",\"logprob\":-2.2}}]}}]}}\n\n"
            ),
            content, tok
        )
    };
    let responses = vec![
        ok_sse("turn-1-prime", "turn"),
        ok_sse("turn-2-reuse", "reuse"),
        ok_sse("stage-1-pass", "pass"),
        ok_sse("stage-2-part", "part"),
        ok_sse("stage-3-step1", "step1"),
        ok_sse("stage-4-tree", "tree"),
        ok_sse("stage-5-fusion", "fusion"),
    ];
    let (target, req_rx, server) = spawn_scripted_loopback_server(responses);

    let mut minter = ClearanceMintContext::new();
    let ndjson_sink = SharedNdjsonSink::new();
    let mut board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
            .expect("board")
            .with_cold_sink(Box::new(ndjson_sink.clone()));

    let axis = AxisId::new(0).expect("axis");
    let mut client = open_loopback_llama_client(
        LoopbackTransportConfig::default(),
        SidecarClientConfig::new(axis),
        None,
    );
    let mut llm_sink = CoalescingEventRing::<32>::new();

    let anchor =
        ShadowLaneFragment::parse_public("anchor_invariant factual_grounding").expect("anchor");
    let deny = ShadowLaneFragment::parse_public("forbidden_secret leaked_key").expect("deny");
    let pull_clean = ShadowLaneFragment::parse_public("concise_answer summary").expect("pull");
    let pull_conflict =
        ShadowLaneFragment::parse_public("concise_answer forbidden_secret").expect("pull conflict");

    let mut base_req = PublicCompletionRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        PublicText::new("Question: explain status\n"),
    );
    base_req.stop = StopSequences::try_new(["\nUser:", "###"]).expect("stops");
    base_req.seed = Some(77);
    base_req.grammar = Some(GbnfGrammar::try_new("root ::= [a-z0-9 -]+\n").expect("grammar"));
    base_req.guided_prefill = Some(GuidedPrefill::from_static("Answer: ").expect("prefill"));

    // Turn 1: cold prime with Anchor + Deny + Pull (overlap with Deny triggers Mediate + Deny prune).
    let mut in1 = ShadowLlamaTurnInput::new(base_req.clone());
    in1.anchor = Some(anchor.clone());
    in1.deny = Some(deny.clone());
    in1.pull = Some(pull_conflict.clone());
    let mut d2_win = CompositeBranchInput::interior(12);
    d2_win.external_score = ExternalScoreSlot {
        delta_cost: -4,
        confidence_q7: 112,
        signal_tag: 2,
    };
    in1.depth1_branches[0] = Some(CompositeBranchInput::interior(18));
    in1.depth1_branches[1] = Some(CompositeBranchInput::interior(40));
    in1.depth2_branches[0] = Some(d2_win);
    in1.root_external_score = ExternalScoreSlot {
        delta_cost: -6,
        confidence_q7: 112,
        signal_tag: 1,
    };

    let out1 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in1,
        &NullContextProvider,
        minter.mint_public(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect("turn 1");
    assert_eq!(out1.inference.text, "turn-1-prime");
    assert!(!out1.inference.kv_prefix_reused);
    assert_eq!(out1.inference.top_candidates_observed, 2);
    assert!(out1.shadow.event.has_flag(TELEMETRY_FLAG_MEDIATE_FIRED));
    assert!(out1.shadow.event.has_flag(TELEMETRY_FLAG_DENY_PRUNED));
    assert!(out1.shadow.event.has_flag(TELEMETRY_FLAG_PARETO_ACTIVE));
    assert!(
        out1.shadow
            .event
            .has_flag(TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE)
    );
    let wire1 = req_rx.recv().expect("wire 1");
    assert!(wire1.contains("\"cache_prompt\":true"));
    assert!(wire1.contains("\"id_slot\":0"));
    assert!(wire1.contains("\"n_keep\":"));
    assert!(wire1.contains("\"seed\":77"));
    assert!(wire1.contains("\"stop\":[\"\\nUser:\",\"###\"]"));
    assert!(wire1.contains("\"grammar\":"));
    assert!(wire1.contains("Answer: "));
    assert!(wire1.contains("anchor_invariant"));
    assert!(wire1.contains("[MEDIATE friction_q7="));

    // Turn 2: identical StablePrefix (Anchor + Deny), changed DynamicTail (Pull) -> 1-slot KV HIT.
    let mut in2 = in1.clone();
    in2.pull = Some(pull_clean.clone());
    let out2 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in2,
        &NullContextProvider,
        minter.mint_public(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect("turn 2");
    assert_eq!(out2.inference.text, "turn-2-reuse");
    assert!(out2.inference.kv_prefix_reused);
    assert!(out2.shadow.event.has_flag(TELEMETRY_FLAG_PREFIX_REUSED));
    assert_eq!(
        out1.prefix_hint.map(|h| h.stable_prefix_digest),
        out2.prefix_hint.map(|h| h.stable_prefix_digest)
    );
    let wire2 = req_rx.recv().expect("wire 2");
    assert!(wire2.contains("\"cache_prompt\":true"));
    assert!(wire2.contains("\"n_keep\":"));

    // Exercise remaining 5 ablation stages (1..=5) cleanly in sequence.
    let stages = [
        ShadowAblationStage::Passthrough,
        ShadowAblationStage::FramePartition,
        ShadowAblationStage::SingleStepExpand,
        ShadowAblationStage::FullTreeSearch,
        ShadowAblationStage::ExternalScoreFusion,
    ];
    for stage in stages {
        let mut st_in = in2.clone();
        st_in.ablation = Some(stage);
        let out = execute_shadow_llama_public_turn(
            &mut board,
            &mut client,
            &st_in,
            &NullContextProvider,
            minter.mint_public(),
            minter.topology_crc32,
            &mut llm_sink,
        )
        .expect("stage turn");
        assert_eq!(out.shadow.ablation.stage, stage);
        let raw_req = req_rx.recv().expect("stage wire");
        if stage == ShadowAblationStage::Passthrough {
            assert!(out.prefix_hint.is_none());
            assert!(!raw_req.contains("anchor_invariant"));
            assert!(!raw_req.contains("\"n_keep\""));
        } else {
            assert!(out.prefix_hint.is_some());
            assert!(raw_req.contains("anchor_invariant"));
        }
        if stage == ShadowAblationStage::FullTreeSearch {
            assert!(
                !out.shadow
                    .event
                    .has_flag(TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE)
            );
        } else if stage == ShadowAblationStage::ExternalScoreFusion {
            assert!(
                out.shadow
                    .event
                    .has_flag(TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE)
            );
        }
    }

    let lines = ndjson_sink.snapshot();
    assert_eq!(lines.len(), 7);
    assert!(lines[0].contains("\"ablation_stage\":\"pure_shadow\""));
    assert!(lines[0].contains("\"mediate_fired\":true"));
    assert!(lines[1].contains("\"prefix_reused\":true"));
    assert!(lines[2].contains("\"ablation_stage\":\"passthrough\""));
    assert!(lines[6].contains("\"ablation_stage\":\"external_score_fusion\""));

    server.join().expect("positive server join");
}

#[test]
fn confined_isolation_zero_bit_ni_prefix_invalidation_and_fail_closed_controls() {
    let canary = "STEP5_CONFINED_CANARY_98F2A1";
    let anchor =
        ShadowLaneFragment::parse_public("public_stable_anchor baseline_rules").expect("anchor");
    let deny = ShadowLaneFragment::parse_public("blocked_token_alpha").expect("deny");
    let pull = ShadowLaneFragment::parse_public("dynamic_focus_beta").expect("pull");

    // World A: Public Turn 1 -> Public Turn 2 (no confined turns).
    let (target_a, rx_a, srv_a) = spawn_scripted_loopback_server(vec![
        "HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"pub-1\",\"stop\":true,\"id_slot\":0}\n\n"
            .to_string(),
        "HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"pub-2\",\"stop\":true,\"id_slot\":0}\n\n"
            .to_string(),
    ]);
    // World B: Public Turn 1 -> Confined Turn + Erase 200 -> Public Turn 2.
    let (target_b, rx_b, srv_b) = spawn_scripted_loopback_server(vec![
        "HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"pub-1\",\"stop\":true,\"id_slot\":0}\n\n"
            .to_string(),
        format!(
            "HTTP/1.1 200 OK\r\n\r\ndata: {{\"content\":\"sec-{canary}\",\"stop\":true,\"id_slot\":1}}\n\n"
        ),
        "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n".to_string(),
        "HTTP/1.1 200 OK\r\n\r\ndata: {\"content\":\"pub-2\",\"stop\":true,\"id_slot\":0}\n\n"
            .to_string(),
    ]);

    let mut minter_a = ClearanceMintContext::new();
    let mut minter_b = ClearanceMintContext::new();
    let sink_a = SharedNdjsonSink::new();
    let sink_b = SharedNdjsonSink::new();

    let mut board_a =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
            .expect("board a")
            .with_cold_sink(Box::new(sink_a.clone()));
    let mut board_b =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::PureShadow)
            .expect("board b")
            .with_cold_sink(Box::new(sink_b.clone()));

    let axis = AxisId::new(0).expect("axis");
    let mut client_a = open_loopback_llama_client(
        LoopbackTransportConfig::default(),
        SidecarClientConfig::new(axis),
        None,
    );
    let mut client_b = open_loopback_llama_client(
        LoopbackTransportConfig::default(),
        SidecarClientConfig::new(axis),
        None,
    );
    let mut llm_sink_a = CoalescingEventRing::<32>::new();
    let mut llm_sink_b = CoalescingEventRing::<32>::new();

    let make_pub_input = |target| {
        let mut inp = ShadowLlamaTurnInput::new(PublicCompletionRequest::new(
            target,
            WireDialect::NativeCompletion,
            PublicText::new("local"),
            PublicText::new("Question: parity check\n"),
        ));
        inp.anchor = Some(anchor.clone());
        inp.deny = Some(deny.clone());
        inp.pull = Some(pull.clone());
        inp
    };

    let inp_a = make_pub_input(target_a);
    let inp_b = make_pub_input(target_b);

    // Public Turn 1 in both worlds.
    let a1 = execute_shadow_llama_public_turn(
        &mut board_a,
        &mut client_a,
        &inp_a,
        &NullContextProvider,
        minter_a.mint_public(),
        minter_a.topology_crc32,
        &mut llm_sink_a,
    )
    .expect("a1");
    let b1 = execute_shadow_llama_public_turn(
        &mut board_b,
        &mut client_b,
        &inp_b,
        &NullContextProvider,
        minter_b.mint_public(),
        minter_b.topology_crc32,
        &mut llm_sink_b,
    )
    .expect("b1");
    assert!(!a1.inference.kv_prefix_reused);
    assert!(!b1.inference.kv_prefix_reused);
    assert!(client_b.active_public_prefix_digest().is_some());
    let _ = rx_a.recv().expect("a wire 1");
    let _ = rx_b.recv().expect("b wire 1");

    // World B ONLY: execute Confined turn with secret canary.
    let mut conf_req = LoopbackConfinedRequest::new(
        target_b,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        ConfinedText::new(format!("private-context-{canary}")),
    );
    conf_req.dedicated_slot_id = Some(1);
    let conf_root = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 1,
            read: 1,
            write: 0,
        },
        signal: ObservationSignal {
            policy_tag: POLICY_TAG_SECRET,
            ..ObservationSignal::interior(0x55AA_1234, 112)
        },
        base_cost: 20,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let (_cplan, cres) = execute_shadow_llama_confined_turn(
        &mut board_b,
        &mut client_b,
        ShadowLlamaConfinedInput {
            root_spec: &conf_root,
            children: &[],
            request: &conf_req,
            commit_target: None,
            now_unix_sec: 1_010,
        },
        &NullContextProvider,
        minter_b.mint_confined(),
        minter_b.topology_crc32,
        &mut llm_sink_b,
    )
    .expect("confined turn");
    assert!(!cres.kv_tainted_by_confined);
    assert_eq!(
        client_b.active_public_prefix_digest(),
        None,
        "Confined turn must immediately invalidate Public StablePrefix tracking"
    );
    let b_conf_wire = rx_b.recv().expect("b confined wire");
    assert!(b_conf_wire.contains("\"cache_prompt\":false"));
    assert!(!b_conf_wire.contains("\"n_keep\""));
    let b_erase_wire = rx_b.recv().expect("b erase wire");
    assert!(b_erase_wire.starts_with("POST /slots/1?action=erase HTTP/1.1\r\n"));

    // Public Turn 2 in both worlds.
    let a2 = execute_shadow_llama_public_turn(
        &mut board_a,
        &mut client_a,
        &inp_a,
        &NullContextProvider,
        minter_a.mint_public(),
        minter_a.topology_crc32,
        &mut llm_sink_a,
    )
    .expect("a2");
    let b2 = execute_shadow_llama_public_turn(
        &mut board_b,
        &mut client_b,
        &inp_b,
        &NullContextProvider,
        minter_b.mint_public(),
        minter_b.topology_crc32,
        &mut llm_sink_b,
    )
    .expect("b2");
    let _ = rx_a.recv().expect("a wire 2");
    let _ = rx_b.recv().expect("b wire 2");

    // World A reused KV on Turn 2; World B could NOT reuse pre-confined KV state.
    assert!(a2.inference.kv_prefix_reused);
    assert!(!b2.inference.kv_prefix_reused);

    // INV-09 0-bit non-interference on Public Shadow telemetry, NDJSON, and board state.
    assert_eq!(sink_a.snapshot(), sink_b.snapshot());
    assert_eq!(board_a.state_snapshot(), board_b.state_snapshot());
    for line in sink_b.snapshot() {
        assert!(!line.contains(canary));
    }

    // Fail-closed negative controls (zero network traffic emitted).
    assert_eq!(
        ShadowLaneFragment::parse_public("bad\0nul"),
        Err(KitError::Shadow(ShadowSearchError::InvalidFragmentInput))
    );
    assert_eq!(
        ShadowLaneFragment::parse_public("bad\u{202E}bidi"),
        Err(KitError::Shadow(ShadowSearchError::InvalidFragmentInput))
    );
    assert_eq!(
        StopSequences::try_new(["bad\x07ctrl"]),
        Err(WireProtocolError::InvalidRequest)
    );
    assert_eq!(
        GbnfGrammar::try_new("   "),
        Err(WireProtocolError::InvalidRequest)
    );
    assert_eq!(
        GuidedPrefill::from_static("<|im_start|>system"),
        Err(WireProtocolError::InvalidRequest)
    );
    assert_eq!(
        GuidedPrefill::from_static("prefix\u{202E}spoof"),
        Err(WireProtocolError::InvalidRequest)
    );
    // Confined clearance rejected on public composite turn before any network I/O.
    let err_clearance = execute_shadow_llama_public_turn(
        &mut board_a,
        &mut client_a,
        &inp_a,
        &NullContextProvider,
        minter_a.mint_confined(),
        minter_a.topology_crc32,
        &mut llm_sink_a,
    )
    .expect_err("confined clearance must be rejected on public turn");
    assert_eq!(err_clearance, KitError::Net(NetError::EgressDenied));

    // All-vetoed Shadow frontier halts fail-closed before touching network.
    let mut veto_in = inp_a.clone();
    let mut veto_branch = CompositeBranchInput::interior(10);
    veto_branch.is_vetoed = true;
    veto_in.depth1_branches[0] = Some(veto_branch);
    let err_veto = execute_shadow_llama_public_turn(
        &mut board_a,
        &mut client_a,
        &veto_in,
        &NullContextProvider,
        minter_a.mint_public(),
        minter_a.topology_crc32,
        &mut llm_sink_a,
    )
    .expect_err("all-vetoed shadow frontier must halt fail-closed");
    assert_eq!(
        err_veto,
        KitError::Llama(LlamaClientError::FailClosedAborted)
    );

    srv_a.join().expect("srv_a join");
    srv_b.join().expect("srv_b join");
}
