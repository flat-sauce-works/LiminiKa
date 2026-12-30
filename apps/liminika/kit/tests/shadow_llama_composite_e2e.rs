// name: apps/liminika/kit/tests/shadow_llama_composite_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Real loopback TCP (`127.0.0.1:0`, zero fixed `sleep`, explicit thread `join()`) Anti-Goodhart
//! E2E tests verifying the thin `feature = "llama"` Shadow x Llama 6-stage composite bridge:
//! - Stage `0` (`Autonomous`) fail-closed rejection with `0 B` TCP I/O and `0` telemetry mutation.
//! - Stage `1..=5` real wire JSON differential matrix on symmetric inputs (`Passthrough` vanilla
//!   vs `FramePartition` StablePrefix/n_keep/UTF-8 Japanese+ASCII Deny excision/clean zero-MEDIATE
//!   vs `SingleStepExpand` depth-1 branch context+prefill vs `FullTreeSearch` depth-2+Box-Pareto
//!   winner+`PublicSectorTree`/`PublicFoldLog` historical prior vs `ExternalScoreFusion` score
//!   flip), backed by real `llama-server` Golden Wire responses (`post_sampling_probs`
//!   `top_probs`/`prob`/`content`, `timings` with `null` `prompt_ms`, intermediate `id_slot: -1`
//!   settling to `0`), `commit_runtime: true` with `0x0403` trace verification, preserved
//!   `PublicPackedContext::adopted`, and public HTTP failure prefix invalidation.
//! - Paired-world `Confined` 0-bit non-interference (`INV-09`) across public telemetry, NDJSON,
//!   board state, and `0x0403` Level-1 trace container bytes.

#![cfg(feature = "llama")]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Duration;

use liminika_kit::{
    ColdTelemetrySink, CompositeBranchInput, CompositeTurnRequest, KitError,
    MemoryNdjsonTelemetrySink, ShadowAblationStage, ShadowCompositeBoard, ShadowLaneFragment,
    ShadowLlamaConfinedInput, ShadowLlamaTurnInput, execute_shadow_llama_confined_turn,
    execute_shadow_llama_public_turn, open_loopback_llama_client,
    reset_shadow_llama_public_session, verify_board_level1_replay,
};
use liminika_llama::{
    GbnfGrammar, GuidedPrefill, LlamaClientError, LoopbackConfinedRequest, LoopbackTarget,
    PublicCompletionRequest, SidecarClientConfig, StopSequences, WireDialect, WireProtocolError,
};
use liminika_llm::confinement::{ConfinedText, PublicText};
use liminika_llm::diagnostics::CoalescingEventRing;
use liminika_llm::packer::{PackPriority, PackedItemRef, PublicPackedContext};
use liminika_platform_crypto::AuditedCryptoProvider;
use liminika_platform_net::LoopbackTransportConfig;
use liminika_runtime::{
    Action, AgeEpochs, AxisId, Clearance, DecayUnitSec, JunctionMatchInfo, KernelInput,
    LACUNA_CODE_EXTERIOR, NetError, NoopStateStore, POLICY_TAG_SECRET, PortObservation, Q7_MAX,
    Runtime, ScopeFrame, ScopeMasks, SpaceId, StaticTelemetrySource, StepBudget, StepRequest,
    TelemetryScope, WallClockSec, compile_spec_to_blueprint, default_runtime_bounds,
    default_runtime_residual, encode_level1_shadow_trace_container,
};
use liminika_shadow::{
    ExpansionPolicy, ExternalScoreSlot, LocalFrameSpec, NullContextProvider, ObservationSignal,
    ShadowSearchError, TELEMETRY_FLAG_DENY_PRUNED, TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE,
    TELEMETRY_FLAG_MEDIATE_FIRED, TELEMETRY_FLAG_PARETO_ACTIVE, TELEMETRY_FLAG_PREFIX_REUSED,
    TELEMETRY_FLAG_RUNTIME_COMMITTED,
};
use liminika_spec::parse_and_validate_lmnk;

const SHADOW_LLAMA_BRIDGE_BLUEPRINT: &str = r#"// name: shadow_llama_bridge.lmnk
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

    lane public_lane {
        ports = anchor_port | pub_port
        required = anchor_port
        bypass_ok = true
    }

    lane local_lane {
        ports = anchor_port | local_port
        required = anchor_port | local_port
        bypass_ok = true
    }
}

space public_branch {
    parents = root_public:pub_port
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

    lane public_egress_lane {
        ports = anchor_port | pub_port | egress_port
        required = anchor_port | egress_port
        bypass_ok = true
        egress_path = true
    }

    lane public_lane {
        ports = anchor_port | pub_port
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
struct SharedNdjsonSink(Arc<Mutex<MemoryNdjsonTelemetrySink>>);

impl SharedNdjsonSink {
    fn new() -> Self {
        Self(Arc::new(Mutex::new(MemoryNdjsonTelemetrySink::new(64))))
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

fn extract_json_body(raw_http: &str) -> &str {
    raw_http
        .split_once("\r\n\r\n")
        .map_or(raw_http, |(_, body)| body)
}

fn build_bridge_runtime() -> Runtime {
    let ast = parse_and_validate_lmnk(SHADOW_LLAMA_BRIDGE_BLUEPRINT).expect("parse blueprint");
    let bp = compile_spec_to_blueprint(
        &ast,
        "shadow_llama_bridge.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile blueprint");
    Runtime::with_default_lru(
        &bp,
        Box::new(NoopStateStore::new()),
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_000),
    )
    .expect("runtime")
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
        let rt = build_bridge_runtime();
        let topology_crc32 = rt
            .graph()
            .node(SpaceId(1))
            .expect("public_branch node")
            .topology_crc32;
        Self {
            rt,
            root_id: SpaceId(1),
            confined_id: SpaceId(2),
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

fn golden_llama_sse(head: &str, tail: &str, tok: &str) -> String {
    // Real llama-server Golden Wire format: intermediate `id_slot: -1` settling to `0`,
    // `post_sampling_probs` (`top_probs` + `prob` + `content`), `timings` with `null` `prompt_ms`
    // and `-0.0` `predicted_per_second`, plus `tokens_cached`/`tokens_predicted`/`truncated`.
    format!(
        concat!(
            "HTTP/1.1 200 OK\r\n\r\n",
            "data: {{\"content\":\"{head}\",\"stop\":false,\"id_slot\":-1,",
            "\"completion_probabilities\":[{{\"content\":\"{tok}\",\"prob\":0.92,\"logprob\":null,",
            "\"top_probs\":[{{\"content\":\"{tok}\",\"prob\":0.92}},{{\"content\":\"alt\",\"prob\":0.05}}]}}]}}\n\n",
            "data: {{\"content\":\"{tail}\",\"stop\":true,\"id_slot\":0,\"truncated\":false,",
            "\"tokens_cached\":16,\"tokens_predicted\":2,",
            "\"timings\":{{\"prompt_ms\":null,\"predicted_ms\":14.5,\"predicted_per_token_ms\":null,",
            "\"predicted_per_second\":-0.0,\"cache_n\":16,\"predicted_n\":2}}}}\n\n"
        ),
        head = head,
        tail = tail,
        tok = tok,
    )
}

#[test]
fn positive_shadow_llama_stage0_reject_stage1_to_5_wire_diff_golden_wire_and_runtime_commit() {
    // Responses for 8 actual TCP requests:
    // 1. Stage 1 Passthrough (vanilla)
    // 2. Stage 2 FramePartition (cold prime + Japanese/ASCII Deny excision)
    // 3. Stage 2 FramePartition repeat (clean Pull -> KV HIT + zero [MEDIATE])
    // 4. Stage 3 SingleStepExpand (depth-1 branch context + prefill)
    // 5. Stage 4 FullTreeSearch (depth-2 + Box-Pareto winner overriding noisy d2[0] -> d2[1])
    // 6. Stage 4 repeat (PublicSectorTree / PublicFoldLog prior hit)
    // 7. Stage 5 ExternalScoreFusion (ExternalScoreSlot flips winner to d2[0] + commit_runtime)
    // 8. Public HTTP 500 failure (invalidates board prefix digest -> no false reuse)
    let responses = vec![
        golden_llama_sse("st1-", "pass", "pass"),
        golden_llama_sse("st2-", "prime", "prime"),
        golden_llama_sse("st2-", "reuse", "reuse"),
        golden_llama_sse("st3-", "step1", "step1"),
        golden_llama_sse("st4-", "pareto", "pareto"),
        golden_llama_sse("st4-", "prior", "prior"),
        golden_llama_sse("st5-", "fusion", "fusion"),
        "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n".to_string(),
    ];
    let (target, req_rx, server) = spawn_scripted_loopback_server(responses);

    let mut minter = ClearanceMintContext::new();
    let ndjson_sink = SharedNdjsonSink::new();
    let mut board =
        ShadowCompositeBoard::new(ExpansionPolicy::DEFAULT, ShadowAblationStage::Autonomous)
            .expect("board")
            .with_runtime(build_bridge_runtime(), SpaceId(1))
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
    let jp_secret = "\u{79D8}\u{5BC6}\u{9375}";
    let deny =
        ShadowLaneFragment::parse_public(format!("forbidden_secret {jp_secret}")).expect("deny");
    let pull_clean =
        ShadowLaneFragment::parse_public("anchor_invariant factual_grounding").expect("pull");
    let pull_conflict = ShadowLaneFragment::parse_public(format!(
        "concise_answer forbidden_secret \u{8981}\u{7D04}{jp_secret}\u{5B8C}\u{4E86}"
    ))
    .expect("pull conflict");

    let mut base_req = PublicCompletionRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        PublicText::new("Question: explain status\n"),
    );
    base_req.system_prompt = Some(PublicText::new("base_system_policy"));
    base_req.packed_context = Some(PublicPackedContext {
        text: PublicText::new("existing_ctx"),
        adopted: vec![PackedItemRef {
            id: 777,
            priority: PackPriority::GuardRequired,
            score_milli: 1_000,
            byte_len: 12,
            char_len: 12,
            token_len: 1,
        }],
        used_bytes: 12,
        used_chars: 12,
        used_tokens: 1,
        dropped_over_budget: 0,
        effective_max_bytes: 128,
    });
    base_req.stop = StopSequences::try_new(["\nUser:", "###"]).expect("stops");
    base_req.seed = Some(77);
    base_req.grammar = Some(GbnfGrammar::try_new("root ::= [a-z0-9 -]+\n").expect("grammar"));
    base_req.guided_prefill = Some(GuidedPrefill::from_static("Answer: ").expect("prefill"));

    // Symmetric rich turn input exercising depth-1, depth-2, Box-Pareto dominance, and Stage 5 flip:
    // - d1[0]: cost 18 (wins depth-1 in Stage 3 -> emits branch_d1_ctx_alpha + prefill "D1: ")
    // - d1[1]: cost 40
    // - d2[0]: cost 52, conflict_q7 = 0, confidence_q7 = 128, external_score = -48
    // - d2[1]: cost 18, conflict_q7 = 0, confidence_q7 = 128, external_score = 0
    // - Stage 4 (`FullTreeSearch`, external_score neutralized): d2[1] (cost 18) beats d2[0] (cost
    //   52) by margin 34 > 32 -> SpeculativeContinue on d2[1] ("PARETO: ", zero fusion ctx).
    // - Stage 5 (`ExternalScoreFusion`, external_score active): d2[0] drops to cost 4 < 18 and
    //   wins Box-Pareto rank #0 -> emits branch_d2_ctx_fusion + prefill "FUSION: ".
    let mut template = ShadowLlamaTurnInput::new(base_req);
    template.anchor = Some(anchor);
    template.deny = Some(deny);
    template.pull = Some(pull_conflict);
    template.depth1_branches[0] = Some(CompositeBranchInput::interior(18));
    template.depth1_branches[1] = Some(CompositeBranchInput::interior(60));
    let mut d2_fusion_ext = CompositeBranchInput::interior(52);
    d2_fusion_ext.confidence_q7 = 128;
    d2_fusion_ext.external_score = ExternalScoreSlot {
        delta_cost: -48,
        confidence_q7: 128,
        signal_tag: 5,
    };
    let mut d2_clean_pareto = CompositeBranchInput::interior(18);
    d2_clean_pareto.confidence_q7 = 128;
    template.depth2_branches[0] = Some(d2_fusion_ext);
    template.depth2_branches[1] = Some(d2_clean_pareto);
    template.depth1_branch_contexts[0] =
        Some(ShadowLaneFragment::parse_public("branch_d1_ctx_alpha").expect("d1 ctx"));
    template.depth2_branch_contexts[0] =
        Some(ShadowLaneFragment::parse_public("branch_d2_ctx_fusion").expect("d2 ctx 0"));
    template.depth2_branch_contexts[1] =
        Some(ShadowLaneFragment::parse_public("branch_d2_ctx_pareto").expect("d2 ctx 1"));
    template.depth1_branch_prefills[0] =
        Some(GuidedPrefill::from_static("D1: ").expect("d1 prefill"));
    template.depth2_branch_prefills[0] =
        Some(GuidedPrefill::from_static("FUSION: ").expect("d2 pf 0"));
    template.depth2_branch_prefills[1] =
        Some(GuidedPrefill::from_static("PARETO: ").expect("d2 pf 1"));

    // 0. Stage 0 (`Autonomous`) MUST fail closed with 0 bytes TCP I/O & 0 telemetry events.
    let err_stage0 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &template, // board default is Autonomous, input.ablation_stage is None
        &NullContextProvider,
        minter.mint_public(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect_err("Stage 0 Autonomous must not invoke LLM I/O");
    assert_eq!(
        err_stage0,
        KitError::Llama(LlamaClientError::InvalidRequest)
    );
    assert_eq!(board.state_snapshot().telemetry_total_recorded, 0);
    assert!(
        req_rx.try_recv().is_err(),
        "Stage 0 sent unexpected TCP bytes"
    );

    // 1. Stage 1 (`Passthrough`): vanilla request, cache_prompt:false, no n_keep, no Shadow text.
    let mut in_st1 = template.clone();
    in_st1.ablation_stage = Some(ShadowAblationStage::Passthrough);
    let out_st1 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in_st1,
        &NullContextProvider,
        minter.mint_public(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect("stage 1");
    assert_eq!(out_st1.inference.text, "st1-pass");
    assert!(!out_st1.inference.kv_prefix_reused);
    assert!(out_st1.prefix_hint.is_none());
    let timings1 = out_st1
        .inference
        .server_timings
        .expect("server timings exposed");
    assert_eq!(timings1.prompt_ms, None);
    assert_eq!(timings1.predicted_ms, Some(14.5));
    assert_eq!(timings1.tokens_cached, Some(16));
    assert_eq!(timings1.tokens_predicted, Some(2));
    assert_eq!(timings1.truncated, Some(false));
    assert_eq!(out_st1.inference.top_candidates_observed, 2);
    let wire_st1 = extract_json_body(&req_rx.recv().expect("wire 1")).to_string();
    assert!(wire_st1.contains("\"cache_prompt\":false"));
    assert!(!wire_st1.contains("\"n_keep\""));
    assert!(!wire_st1.contains("anchor_invariant"));
    assert!(!wire_st1.contains("branch_d1_ctx_alpha"));

    // 2. Stage 2 (`FramePartition` with conflict Pull): StablePrefix + n_keep over FULL
    // system_prompt + UTF-8 Japanese & ASCII Deny excision from Pull + Mediate marker.
    let mut in_st2 = template.clone();
    in_st2.ablation_stage = Some(ShadowAblationStage::FramePartition);
    let out_st2 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in_st2,
        &NullContextProvider,
        minter.mint_public(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect("stage 2 prime");
    assert_eq!(out_st2.inference.text, "st2-prime");
    assert!(!out_st2.inference.kv_prefix_reused);
    assert!(out_st2.shadow.event.has_flag(TELEMETRY_FLAG_MEDIATE_FIRED));
    assert!(out_st2.shadow.event.has_flag(TELEMETRY_FLAG_DENY_PRUNED));
    let wire_st2 = extract_json_body(&req_rx.recv().expect("wire 2")).to_string();
    // Immediately after an unhinted Stage 1 turn without erase_slot, the dirty-slot latch
    // forces `cache_prompt:false` and omits `n_keep` on Turn 2 while tracking Stage 2's prefix.
    assert!(wire_st2.contains("\"cache_prompt\":false"));
    assert!(wire_st2.contains("\"id_slot\":0"));
    assert!(!wire_st2.contains("\"n_keep\":"));
    assert!(wire_st2.contains("base_system_policy"));
    assert!(wire_st2.contains("anchor_invariant"));
    assert!(wire_st2.contains("existing_ctx"));
    // Deny excision removed both ASCII `forbidden_secret` and Japanese secret from DynamicTail
    // (still present once inside StablePrefix exclusion boundary, NOT duplicated in Pull section),
    // and fourth-lane IR lowering emits compact bracket-free framing without raw numeric tags.
    assert_eq!(wire_st2.matches("forbidden_secret").count(), 1);
    assert_eq!(wire_st2.matches(jp_secret).count(), 1);
    assert!(wire_st2.contains("Anchor:\\n"));
    assert!(wire_st2.contains("Exclude (do not use, blend, or mention; omit silently):\\n"));
    assert!(wire_st2.contains("Focus:\\n"));
    assert!(wire_st2.contains("Rule: Combine Anchor and Focus only"));
    assert!(!wire_st2.contains("[ANCHOR"));
    assert!(!wire_st2.contains("[EXCLUSION BOUNDARY"));
    assert!(!wire_st2.contains("[PULL"));
    assert!(!wire_st2.contains("[MEDIATE"));
    assert!(!wire_st2.contains("[BRANCH"));
    assert!(!wire_st2.contains("branch_d1_ctx_alpha"));
    assert!(wire_st2.contains("Answer: "));

    // 3. Stage 2 repeat with CLEAN Pull: 1-slot KV HIT + zero `Rule:` injection on clean turn.
    let mut in_st2_clean = in_st2.clone();
    in_st2_clean.pull = Some(pull_clean.clone());
    let out_st2_clean = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in_st2_clean,
        &NullContextProvider,
        minter.mint_public(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect("stage 2 clean reuse");
    assert_eq!(out_st2_clean.inference.text, "st2-reuse");
    assert!(out_st2_clean.inference.kv_prefix_reused);
    assert!(
        out_st2_clean
            .shadow
            .event
            .has_flag(TELEMETRY_FLAG_PREFIX_REUSED)
    );
    let wire_st2_clean = extract_json_body(&req_rx.recv().expect("wire 3")).to_string();
    assert!(wire_st2_clean.contains("\"cache_prompt\":true"));
    assert!(wire_st2_clean.contains("\"n_keep\":"));
    assert!(!wire_st2_clean.contains("Rule: "));
    assert!(!wire_st2_clean.contains("[MEDIATE"));

    // 4. Stage 3 (`SingleStepExpand`): expands depth-1 -> emits d1[0] context & "D1: " prefill.
    let mut in_st3 = in_st2_clean.clone();
    in_st3.ablation_stage = Some(ShadowAblationStage::SingleStepExpand);
    let out_st3 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in_st3,
        &NullContextProvider,
        minter.mint_public(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect("stage 3");
    assert_eq!(out_st3.inference.text, "st3-step1");
    assert!(out_st3.inference.kv_prefix_reused);
    let wire_st3 = extract_json_body(&req_rx.recv().expect("wire 4")).to_string();
    assert!(wire_st3.contains("branch_d1_ctx_alpha"));
    assert!(wire_st3.contains("D1: "));
    assert!(!wire_st3.contains("branch_d2_ctx_pareto"));
    assert!(!wire_st3.contains("branch_d2_ctx_fusion"));

    // 5. Stage 4 (`FullTreeSearch`): expands depth-2, Box-Pareto selects clean d2[1] ("PARETO: ")
    // while neutralizing external score deltas.
    let mut in_st4 = in_st2_clean.clone();
    in_st4.ablation_stage = Some(ShadowAblationStage::FullTreeSearch);
    let out_st4 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in_st4,
        &NullContextProvider,
        minter.mint_public(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect("stage 4");
    assert_eq!(out_st4.inference.text, "st4-pareto");
    assert!(out_st4.shadow.event.has_flag(TELEMETRY_FLAG_PARETO_ACTIVE));
    assert!(
        !out_st4
            .shadow
            .event
            .has_flag(TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE)
    );
    let wire_st4 = extract_json_body(&req_rx.recv().expect("wire 5")).to_string();
    assert!(wire_st4.contains("branch_d2_ctx_pareto"));
    assert!(wire_st4.contains("PARETO: "));
    assert!(!wire_st4.contains("branch_d2_ctx_fusion"));

    // 6. Stage 4 repeat: PublicSectorTree / PublicFoldLog lookup hits historical prior.
    let out_st4_b = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in_st4,
        &NullContextProvider,
        minter.mint_public(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect("stage 4 repeat");
    assert_eq!(out_st4_b.inference.text, "st4-prior");
    assert!(
        out_st4_b.shadow.sector_prior_hit,
        "Stage 4 repeat must hit PublicSectorTree/PublicFoldLog prior"
    );
    let _ = req_rx.recv().expect("wire 6");

    // 7. Stage 5 (`ExternalScoreFusion` + `commit_runtime: true`): external score flips winner to
    // d2[0] ("FUSION: ") and commits surviving frontier once into Runtime.
    let mut in_st5 = in_st2_clean.clone();
    in_st5.ablation_stage = Some(ShadowAblationStage::ExternalScoreFusion);
    in_st5.commit_runtime = true;
    let out_st5 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in_st5,
        &NullContextProvider,
        minter.mint_public(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect("stage 5");
    assert_eq!(out_st5.inference.text, "st5-fusion");
    assert!(out_st5.shadow.runtime_committed);
    assert!(
        out_st5
            .shadow
            .event
            .has_flag(TELEMETRY_FLAG_RUNTIME_COMMITTED)
    );
    assert!(
        out_st5
            .shadow
            .event
            .has_flag(TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE)
    );
    let wire_st5 = extract_json_body(&req_rx.recv().expect("wire 7")).to_string();
    assert!(wire_st5.contains("branch_d2_ctx_fusion"));
    assert!(wire_st5.contains("FUSION: "));

    // Assert every pair of Stages 1..5 produced genuinely distinct wire JSON payloads.
    let stage_wires = [&wire_st1, &wire_st2_clean, &wire_st3, &wire_st4, &wire_st5];
    for i in 0..stage_wires.len() {
        for j in (i + 1)..stage_wires.len() {
            assert_ne!(
                stage_wires[i],
                stage_wires[j],
                "Stage {} and Stage {} emitted identical wire JSON",
                i + 1,
                j + 1
            );
        }
    }

    // 8. Public HTTP 500 failure invalidates both client KV prefix AND board prefix digest.
    let err_500 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &in_st5,
        &NullContextProvider,
        minter.mint_public(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect_err("HTTP 500 must fail closed");
    assert!(matches!(
        err_500,
        KitError::Llama(LlamaClientError::Http(_))
    ));
    assert_eq!(client.active_public_prefix_digest(), None);
    assert_eq!(board.state_snapshot().latest_prefix_digest, 0);
    let _ = req_rx.recv().expect("wire 8");

    let lines = ndjson_sink.snapshot();
    assert_eq!(lines.len(), 8);
    assert!(lines[0].contains("\"ablation_stage\":\"passthrough\""));
    assert!(lines[1].contains("\"ablation_stage\":\"frame_partition\""));
    assert!(lines[3].contains("\"ablation_stage\":\"single_step_expand\""));
    assert!(lines[4].contains("\"ablation_stage\":\"full_tree_search\""));
    assert!(lines[6].contains("\"ablation_stage\":\"external_score_fusion\""));

    server.join().expect("positive server join");
}

#[test]
fn confined_isolation_zero_bit_ni_prefix_invalidation_0x0403_parity_and_fail_closed_controls() {
    let canary = "SHADOW_CONFINED_CANARY_98F2A1";
    let anchor =
        ShadowLaneFragment::parse_public("public_stable_anchor baseline_rules").expect("anchor");
    let deny = ShadowLaneFragment::parse_public("blocked_token_alpha").expect("deny");
    let pull =
        ShadowLaneFragment::parse_public("public_stable_anchor baseline_rules").expect("pull");

    // World A: Public Turn 1 -> Public Turn 2 (no confined turns).
    let (target_a, rx_a, srv_a) = spawn_scripted_loopback_server(vec![
        golden_llama_sse("pub-", "1", "pub"),
        golden_llama_sse("pub-", "2", "pub"),
    ]);
    // World B: Public Turn 1 -> Confined Turn + Erase 200 -> Public Turn 2.
    let (target_b, rx_b, srv_b) = spawn_scripted_loopback_server(vec![
        golden_llama_sse("pub-", "1", "pub"),
        format!(
            "HTTP/1.1 200 OK\r\n\r\ndata: {{\"content\":\"sec-{canary}\",\"stop\":true,\"id_slot\":1}}\n\n"
        ),
        "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n".to_string(),
        golden_llama_sse("pub-", "2", "pub"),
    ]);

    let mut minter_a = ClearanceMintContext::new();
    let mut minter_b = ClearanceMintContext::new();
    let sink_a = SharedNdjsonSink::new();
    let sink_b = SharedNdjsonSink::new();

    let mut board_a = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::ExternalScoreFusion,
    )
    .expect("board a")
    .with_runtime(build_bridge_runtime(), SpaceId(1))
    .with_cold_sink(Box::new(sink_a.clone()));
    let mut board_b = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::ExternalScoreFusion,
    )
    .expect("board b")
    .with_runtime(build_bridge_runtime(), SpaceId(1))
    .with_cold_sink(Box::new(sink_b.clone()));

    let axis = AxisId::new(0).expect("axis");
    // Keep wall-clock latency thresholds far above loopback jitter on this paired-world NI test
    // so an OS vCPU preemption between SSE chunks cannot desync `pressure_q15` across World A/B.
    let mut ni_client_cfg = SidecarClientConfig::new(axis);
    ni_client_cfg.latency_config.ttft_nominal_ms = 10_000;
    ni_client_cfg.latency_config.ttft_ceiling_ms = 20_000;
    ni_client_cfg.latency_config.itl_nominal_ms = 10_000;
    ni_client_cfg.latency_config.itl_ceiling_ms = 20_000;
    let mut client_a =
        open_loopback_llama_client(LoopbackTransportConfig::default(), ni_client_cfg, None);
    let mut client_b =
        open_loopback_llama_client(LoopbackTransportConfig::default(), ni_client_cfg, None);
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
        inp.commit_runtime = true;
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
    assert_eq!(a1.inference.text, "pub-1");
    assert_eq!(b1.inference.text, "pub-1");
    assert!(!a1.inference.kv_prefix_reused);
    assert!(!b1.inference.kv_prefix_reused);
    assert!(a1.shadow.runtime_committed && b1.shadow.runtime_committed);
    assert!(client_b.active_public_prefix_digest().is_some());
    let _ = rx_a.recv().expect("a wire 1");
    let _ = rx_b.recv().expect("b wire 1");

    // World B ONLY: execute Confined turn with secret canary and confined Runtime commit.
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
            commit_target: Some(SpaceId(2)),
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
    assert_eq!(a2.inference.text, "pub-2");
    assert_eq!(b2.inference.text, "pub-2");
    let _ = rx_a.recv().expect("a wire 2");
    let _ = rx_b.recv().expect("b wire 2");

    // World A reused KV on Turn 2; World B could NOT reuse pre-confined KV state.
    assert!(a2.inference.kv_prefix_reused);
    assert!(!b2.inference.kv_prefix_reused);

    // INV-09 0-bit non-interference on Public Shadow telemetry, NDJSON, board state, AND live
    // `0x0403` Level-1 trace container bytes exported from the paired attached Runtimes.
    assert_eq!(sink_a.snapshot(), sink_b.snapshot());
    assert_eq!(board_a.state_snapshot(), board_b.state_snapshot());
    let bundle_a = board_a
        .runtime()
        .expect("board_a runtime")
        .whole_view(TelemetryScope::PublicOnly)
        .to_level1_shadow_trace_bundle();
    let bundle_b = board_b
        .runtime()
        .expect("board_b runtime")
        .whole_view(TelemetryScope::PublicOnly)
        .to_level1_shadow_trace_bundle();
    assert!(!bundle_a.shadow_ingress.is_empty());
    let trace_a = encode_level1_shadow_trace_container(&bundle_a, &AuditedCryptoProvider)
        .expect("encode trace a");
    let trace_b = encode_level1_shadow_trace_container(&bundle_b, &AuditedCryptoProvider)
        .expect("encode trace b");
    assert!(!trace_a.is_empty());
    assert_eq!(
        trace_a, trace_b,
        "0x0403 Level-1 public trace bytes must be bit-identical across World A and World B"
    );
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

    // All-vetoed Shadow frontier halts fail-closed before touching network or Runtime.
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

#[test]
fn openai_chat_single_system_japanese_particles_hysteresis_reset_and_0x0403_replay() {
    let openai_ok = |tag: &str| {
        format!(
            concat!(
                "HTTP/1.1 200 OK\r\n\r\n",
                "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{tag}\"}},",
                "\"finish_reason\":\"stop\"}}],\"id_slot\":0,",
                "\"timings\":{{\"prompt_ms\":10.0,\"predicted_ms\":15.0,\"cache_n\":18,\"predicted_n\":1}}}}\n\n",
                "data: [DONE]\n\n"
            ),
            tag = tag,
        )
    };
    let canary = "OPENAI_CONFINED_CANARY_77AA11";
    let responses = vec![
        openai_ok("turn1-chat"),
        openai_ok("turn2-chat"),
        format!(
            concat!(
                "HTTP/1.1 200 OK\r\n\r\n",
                "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"sec-{canary}\"}},",
                "\"finish_reason\":\"stop\"}}],\"id_slot\":1}}\n\n",
                "data: [DONE]\n\n"
            ),
            canary = canary,
        ),
        "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n".to_string(),
        openai_ok("turn3-post-reset"),
    ];
    let (target, req_rx, server) = spawn_scripted_loopback_server(responses);

    let ast = parse_and_validate_lmnk(SHADOW_LLAMA_BRIDGE_BLUEPRINT).expect("parse bp");
    let bp = compile_spec_to_blueprint(
        &ast,
        "shadow_llama_bridge.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile bp");

    let mut minter = ClearanceMintContext::new();
    let ndjson_sink = SharedNdjsonSink::new();
    let mut board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("board")
    .with_runtime(build_bridge_runtime(), SpaceId(1))
    .with_cold_sink(Box::new(ndjson_sink.clone()));

    let axis = AxisId::new(0).expect("axis");
    let mut client = open_loopback_llama_client(
        LoopbackTransportConfig::default(),
        SidecarClientConfig::new(axis),
        None,
    );
    let mut llm_sink = CoalescingEventRing::<32>::new();

    let jp_phrase_deny = "\u{79D8}\u{5BC6}\u{306E}\u{9375}";
    let jp_pull = concat!(
        "\u{4ECA}\u{65E5}\u{306E}\u{5929}\u{6C17}\u{306E}\u{78BA}\u{8A8D} ",
        "\u{79D8}\u{5BC6}\u{306E}\u{9375}"
    );
    let mut chat_in = ShadowLlamaTurnInput::new_chat(
        target,
        PublicText::new("local"),
        PublicText::new("Status summary"),
    )
    .with_temperature_milli(200)
    .expect("milli temp");
    chat_in.request.system_prompt = Some(PublicText::new("base_sys_chat"));
    chat_in.anchor = Some(ShadowLaneFragment::parse_public("anchor_stable_chat").expect("anchor"));
    chat_in.deny = Some(ShadowLaneFragment::parse_public(jp_phrase_deny).expect("deny"));
    chat_in.pull = Some(ShadowLaneFragment::parse_public(jp_pull).expect("pull"));
    chat_in.commit_runtime = true;

    let out1 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &chat_in,
        &NullContextProvider,
        minter.mint_public(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect("chat turn 1");
    assert_eq!(out1.inference.text, "turn1-chat");
    assert!(out1.prefix_hint.is_some());
    assert!(!out1.inference.kv_prefix_reused);
    assert!(out1.shadow.runtime_committed);
    let raw1 = req_rx.recv().expect("raw 1");
    assert!(raw1.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"));
    let body1 = extract_json_body(&raw1);
    assert_eq!(body1.matches("\"role\":\"system\"").count(), 1);
    assert_eq!(body1.matches("\"role\":\"user\"").count(), 1);
    assert!(body1.contains("\"temperature\":0.2"));
    assert!(body1.contains("\"cache_prompt\":true"));
    assert!(body1.contains("\"id_slot\":0"));
    assert!(!body1.contains("\"n_keep\""));
    assert!(body1.contains("\u{4ECA}\u{65E5}\u{306E}\u{5929}\u{6C17}\u{306E}\u{78BA}\u{8A8D}"));
    assert_eq!(body1.matches(jp_phrase_deny).count(), 1);

    let out2 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &chat_in,
        &NullContextProvider,
        minter.mint_public(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect("chat turn 2");
    assert_eq!(out2.inference.text, "turn2-chat");
    assert!(out2.inference.kv_prefix_reused);
    assert!(out2.shadow.event.has_flag(TELEMETRY_FLAG_PREFIX_REUSED));
    let _ = req_rx.recv().expect("raw 2");

    // Off-timer OutOfExecution 0x0403 replay verification over attached board Runtime.
    let replay_report = verify_board_level1_replay(&bp, &board).expect("0x0403 replay");
    assert!(replay_report.deterministic_match);
    assert_eq!(replay_report.first_divergence, None);
    assert!(replay_report.steps_replayed >= 2);

    // Explicit OpenAI confined opt-in: single system + user, cache_prompt:false, permanent taint,
    // immediate public prefix invalidation, zero canary in public NDJSON.
    let mut conf_oai = LoopbackConfinedRequest::new_openai_permanent_taint(
        target,
        PublicText::new("local"),
        ConfinedText::new(format!("private-user-{canary}")),
    );
    conf_oai.system_prompt = Some(PublicText::new("conf_sys"));
    conf_oai.confined_context = Some(ConfinedText::new(format!("private-ctx-{canary}")));
    conf_oai.dedicated_slot_id = Some(1);
    let conf_root = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 1,
            read: 1,
            write: 0,
        },
        signal: ObservationSignal {
            policy_tag: POLICY_TAG_SECRET,
            ..ObservationSignal::interior(0x1122_3344, 112)
        },
        base_cost: 16,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let (_cplan, cres) = execute_shadow_llama_confined_turn(
        &mut board,
        &mut client,
        ShadowLlamaConfinedInput {
            root_spec: &conf_root,
            children: &[],
            request: &conf_oai,
            commit_target: Some(SpaceId(2)),
            now_unix_sec: 1_050,
        },
        &NullContextProvider,
        minter.mint_confined(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect("openai confined opt-in");
    assert!(cres.kv_tainted_by_confined && client.is_kv_taint_permanent());
    assert_eq!(client.active_public_prefix_digest(), None);
    let raw_conf = req_rx.recv().expect("conf wire");
    let body_conf = extract_json_body(&raw_conf);
    assert_eq!(body_conf.matches("\"role\":\"system\"").count(), 1);
    assert_eq!(body_conf.matches("\"role\":\"user\"").count(), 1);
    assert!(body_conf.contains("\"cache_prompt\":false"));
    let raw_erase = req_rx.recv().expect("erase wire");
    assert!(raw_erase.starts_with("POST /slots/1?action=erase HTTP/1.1\r\n"));

    // Public session reset clears board history and client prefix cache while keeping permanent
    // confined KV taint intact fail-closed.
    reset_shadow_llama_public_session(
        &mut board,
        &mut client,
        Some((build_bridge_runtime(), SpaceId(1))),
    );
    assert_eq!(board.state_snapshot().telemetry_total_recorded, 0);
    assert_eq!(board.state_snapshot().latest_prefix_digest, 0);
    assert!(client.is_kv_tainted() && client.is_kv_taint_permanent());

    let out3 = execute_shadow_llama_public_turn(
        &mut board,
        &mut client,
        &chat_in,
        &NullContextProvider,
        minter.mint_public(),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect("post-reset tainted public turn");
    assert_eq!(out3.inference.text, "turn3-post-reset");
    assert!(out3.inference.cache_prompt_forced_off);
    assert!(!out3.inference.kv_prefix_reused);
    let raw3 = req_rx.recv().expect("raw 3");
    assert!(extract_json_body(&raw3).contains("\"cache_prompt\":false"));
    for line in ndjson_sink.snapshot() {
        assert!(!line.contains(canary));
    }

    // Hysteresis preservation: `root_observed_pressure: true` at moderate headroom (`70 > 48`)
    // contracts expansion width from 4 -> 2 instead of ignoring the filter latch.
    let mut hyst_board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::SingleStepExpand,
    )
    .expect("hyst board");
    let mut hyst_req = CompositeTurnRequest {
        ablation_stage: Some(ShadowAblationStage::SingleStepExpand),
        root_pressure_q15: 15_000,
        root_deficit_q7: 58,
        root_observed_pressure: true,
        ..CompositeTurnRequest::default()
    };
    for (idx, slot) in hyst_req.depth1_branches.iter_mut().enumerate() {
        *slot = Some(CompositeBranchInput::interior(20 + idx as u32));
    }
    let hyst_out = hyst_board
        .step_public(&hyst_req, &NullContextProvider)
        .expect("hyst step");
    assert_eq!(hyst_out.event.active_width, 2);

    server.join().expect("openai server join");
}

#[test]
fn board_sector_coord_ssot_survives_splits_ni_replay_and_pareto_tukey_fires() {
    let bp_src = SHADOW_LLAMA_BRIDGE_BLUEPRINT;
    let doc = parse_and_validate_lmnk(bp_src).expect("parse blueprint");
    let bp = compile_spec_to_blueprint(
        &doc,
        "shadow_llama_bridge.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile blueprint");

    // 1. Paired-world boards: verify SectorCoord SSOT survives multi-level 4-Tree splits,
    //    never false-hits unrelated keys, preserves INV-09 0-bit NI under Confined turns,
    //    and passes 0x0403 Level-1 mirror replay.
    let mut board_a = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FullTreeSearch,
    )
    .expect("board A")
    .with_runtime(build_bridge_runtime(), SpaceId(1));
    let mut board_b = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FullTreeSearch,
    )
    .expect("board B")
    .with_runtime(build_bridge_runtime(), SpaceId(1));

    let make_req = |locality_sig: u32, now: u64| CompositeTurnRequest {
        ablation_stage: Some(ShadowAblationStage::FullTreeSearch),
        locality_sig,
        depth1_branches: [
            Some(CompositeBranchInput::interior(12)),
            Some(CompositeBranchInput::interior(20)),
            None,
            None,
        ],
        commit_runtime: true,
        now_unix_sec: now,
        ..CompositeTurnRequest::default()
    };

    let target_key = 0x1A2B_3C4D;
    let cold_a = board_a
        .step_public(&make_req(target_key, 2_000), &NullContextProvider)
        .expect("cold A");
    let cold_b = board_b
        .step_public(&make_req(target_key, 2_000), &NullContextProvider)
        .expect("cold B");
    assert!(!cold_a.sector_prior_hit);
    assert_eq!(cold_a, cold_b);

    // Interleave an isolated Confined turn strictly on World B (`INV-09` 0-bit NI).
    let conf_root = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0010,
            read: 0b0010,
            write: 0,
        },
        signal: ObservationSignal {
            policy_tag: POLICY_TAG_SECRET,
            ..ObservationSignal::interior(0xCAFE_BABE, 112)
        },
        base_cost: 9,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let _ = board_b
        .step_confined_isolated(
            &conf_root,
            &[],
            &NullContextProvider,
            Some(SpaceId(2)),
            2_005,
        )
        .expect("confined B");

    // Unrelated key on Turn 2 MUST NOT false-hit even before root leaf splits.
    let miss_a = board_a
        .step_public(&make_req(0x5566_7788, 2_010), &NullContextProvider)
        .expect("miss A");
    let miss_b = board_b
        .step_public(&make_req(0x5566_7788, 2_010), &NullContextProvider)
        .expect("miss B");
    assert!(!miss_a.sector_prior_hit);
    assert_eq!(miss_a, miss_b);

    // Insert 10 distinct keys to force PublicSectorTree multi-level splits (`active_leaves >= 4`).
    for idx in 0..10u32 {
        let sig = 0x7000_0001u32.wrapping_add(idx.wrapping_mul(0x0103_0507));
        let ra = board_a
            .step_public(
                &make_req(sig, 2_020 + u64::from(idx) * 5),
                &NullContextProvider,
            )
            .expect("split A");
        let rb = board_b
            .step_public(
                &make_req(sig, 2_020 + u64::from(idx) * 5),
                &NullContextProvider,
            )
            .expect("split B");
        assert_eq!(ra, rb);
    }
    assert!(
        board_a.state_snapshot().sector_active_leaves >= 4,
        "Sector 4-Tree must split before post-split lookup check"
    );

    // Re-query `target_key` AFTER multi-level splits: write & read SSOT coords match 1:1.
    let hit_a = board_a
        .step_public(&make_req(target_key, 2_100), &NullContextProvider)
        .expect("hit A");
    let hit_b = board_b
        .step_public(&make_req(target_key, 2_100), &NullContextProvider)
        .expect("hit B");
    assert!(hit_a.sector_prior_hit);
    assert!(hit_b.sector_prior_hit);
    assert_eq!(hit_a, hit_b);
    assert_eq!(board_a.state_snapshot(), board_b.state_snapshot());

    // `0x0403` Level-1 mirror replay matches 100% on both worlds.
    let rep_a = verify_board_level1_replay(&bp, &board_a).expect("replay A");
    let rep_b = verify_board_level1_replay(&bp, &board_b).expect("replay B");
    assert!(rep_a.deterministic_match && rep_b.deterministic_match && rep_a.steps_replayed >= 13);

    // 2. Stage 4 Box-Pareto Tukey activation inside `ShadowCompositeBoard`:
    //    4 depth-1 branches + 4 depth-2 branches -> 7 active leaves (4 frontier + 3 non-frontier
    //    sibling peers => |Rest| = 6 >= 4), so an extreme-conflict non-dominated outlier at
    //    lower cost (`5`) triggers `rest_high_outlier_axes >= 1` and is demoted below clean peers.
    let mut pareto_board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FullTreeSearch,
    )
    .expect("pareto board");
    let mut d1_win = CompositeBranchInput::interior(10);
    d1_win.conflict_q7 = 0;
    let mut d1_sib1 = CompositeBranchInput::interior(20);
    d1_sib1.conflict_q7 = 1;
    let mut d1_sib2 = CompositeBranchInput::interior(22);
    d1_sib2.conflict_q7 = 0;
    let mut d1_sib3 = CompositeBranchInput::interior(24);
    d1_sib3.conflict_q7 = 1;

    // `conflict_q7 = 15 <= eps_interior_q7 (16)` stays `Lacuna::Interior` and enters the top-4
    // frontier with the lowest cost (`5`), yet is an extreme Tukey `HighOutlier` against the 6
    // clean `[0, 1, 0, 1, 0, 1]` sibling peers (upper fence = 2.5 < 15).
    let mut d2_outlier = CompositeBranchInput::interior(5);
    d2_outlier.conflict_q7 = 15;
    let mut d2_clean0 = CompositeBranchInput::interior(11);
    d2_clean0.conflict_q7 = 0;
    let mut d2_clean1 = CompositeBranchInput::interior(12);
    d2_clean1.conflict_q7 = 1;
    let mut d2_clean2 = CompositeBranchInput::interior(13);
    d2_clean2.conflict_q7 = 0;

    let pareto_req = CompositeTurnRequest {
        ablation_stage: Some(ShadowAblationStage::FullTreeSearch),
        locality_sig: 0x0BAD_F00D,
        depth1_branches: [Some(d1_win), Some(d1_sib1), Some(d1_sib2), Some(d1_sib3)],
        depth2_branches: [
            Some(d2_outlier),
            Some(d2_clean0),
            Some(d2_clean1),
            Some(d2_clean2),
        ],
        ..CompositeTurnRequest::default()
    };
    let pareto_out = pareto_board
        .step_public(&pareto_req, &NullContextProvider)
        .expect("pareto step");
    let report = pareto_out.pareto.expect("pareto report");
    assert_eq!(report.admitted_count, 4);
    let outlier = report
        .ranked()
        .iter()
        .find(|e| e.axes[1] == 15)
        .expect("outlier candidate in frontier");
    assert_eq!(outlier.dominated_by_count, 0);
    assert!(
        outlier.rest_high_outlier_axes >= 1,
        "Tukey 1-vs-Rest must fire via non-frontier sibling peers"
    );
    let best = report.best().expect("best");
    assert_ne!(best.axes[1], 15);
    assert!(best.slot_index < 4);
    assert_eq!(pareto_out.selected_branch_depth, 2);
    assert_eq!(pareto_out.selected_branch_slot, Some(1));
}

#[test]
fn real_tcp_retained_mediation_ir_and_public_stream_arbiter_greedy_rewind_e2e() {
    use liminika_kit::{
        PublicIrText, RetainedContextSlot, ShadowLlamaCallContext, ShadowRetainedSession,
        UnifiedLlamaTurnTelemetry, erase_shadow_llama_public_retained_kv_slot,
        execute_shadow_llama_public_retained_turn, format_unified_llama_turn_ndjson,
        reset_shadow_llama_public_retained_session,
    };
    use liminika_llama::{
        ArbiterConfig, PublicArbiterSession, PublicStreamArbiter, default_stream_arbiter_policy,
        default_stream_arbiter_topology,
    };
    use liminika_llm::packer::BudgetHint;
    use liminika_runtime::{PublicRetainedStore, RetainedRecordKind, RetainedStoreConfig};

    let (target, rx, server) = spawn_scripted_loopback_server(vec![
        // Attempt 1: emits denied exclusion term "AWS " -> hold=1 immediate early abort!
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"id_slot\":0,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Use \"}}]}\n\n",
            "data: {\"id_slot\":0,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"AWS \"}}]}\n\n",
            "data: {\"id_slot\":0,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"NEVER\"}}]}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string(),
        // Attempt 2 (after DynamicTail-only rewind): completes cleanly with KV cache hit.
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"id_slot\":0,\"choices\":[{\"index\":0,",
            "\"delta\":{\"content\":\"Orchard plan confirmed.\"},",
            "\"finish_reason\":\"stop\"}],",
            "\"timings\":{\"cache_n\":32,\"prompt_n\":8,\"predicted_n\":4}}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string(),
        // Positive-control broken-arbiter attempt: returns forbidden term when arbiter is disabled.
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"id_slot\":0,\"choices\":[{\"index\":0,",
            "\"delta\":{\"content\":\"Use AWS directly.\"},",
            "\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string(),
        // Erase response for `erase_shadow_llama_public_retained_kv_slot`.
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}".to_string(),
    ]);

    let mut client = open_loopback_llama_client(
        LoopbackTransportConfig::default(),
        SidecarClientConfig::new(AxisId::new(0).expect("a")),
        None,
    );
    let mut llm_sink = CoalescingEventRing::<32>::new();
    let mut minter = ClearanceMintContext::new();

    let board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("board");
    let ret_store = PublicRetainedStore::new(
        0x5245_5401,
        minter.topology_crc32,
        "MIT OR Apache-2.0",
        "shadow-llama-e2e",
        RetainedStoreConfig::default(),
    )
    .expect("store");
    let conf_ret = liminika_runtime::ConfinedRetainedStore::new(
        0x5245_5403,
        [0x42u8; 32],
        RetainedStoreConfig::default(),
    )
    .expect("confined store");
    let mut session = ShadowRetainedSession::new(board, ret_store, Some(conf_ret));
    let mut arbiter = PublicStreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        PublicArbiterSession {
            config: ArbiterConfig::conservative(),
            base_budget: BudgetHint::nominal(1_024, 1_024, 256),
            anchor_locality_sig: 0x22,
            requests_egress: true,
        },
    )
    .expect("public arbiter");

    let mut input = ShadowLlamaTurnInput::new_chat(
        target,
        PublicText::new("local"),
        PublicText::new("Summarize the orchard plan."),
    )
    .with_temperature_milli(0)
    .expect("temp 0");
    input.anchor = Some(
        ShadowLaneFragment::parse_public("Orchard harvest planning and cider cold storage.")
            .expect("anchor"),
    );
    input.pull = Some(
        ShadowLaneFragment::parse_public("Focus on crate sorting and fresh harvest crates.")
            .expect("pull"),
    );
    input.deny = Some(ShadowLaneFragment::parse_public("AWS").expect("deny"));
    input.retained_slots.push(RetainedContextSlot {
        scope_key: 7,
        generation: 2,
        depth: 1,
        record_kind: RetainedRecordKind::Fact,
        content: PublicIrText::new("Prior orchard crate target is 300 crates."),
    });

    let outcome = execute_shadow_llama_public_retained_turn(
        &mut session,
        &mut client,
        Some(&mut arbiter),
        &input,
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: minter.step_for_action(minter.root_id),
            topology_crc32: minter.topology_crc32,
        },
        &mut llm_sink,
    )
    .expect("arbitrated retained turn");
    assert_eq!(outcome.inference.text, "Orchard plan confirmed.");
    assert_eq!(outcome.inference.rewinds_performed, 1);
    assert_eq!(outcome.inference.aborted_attempts, 1);
    assert_eq!(outcome.inference.transient_retry_count, 0);
    assert_eq!(outcome.inference.transient_retry_elapsed_ms, 0);
    assert_eq!(
        outcome.inference.total_elapsed_ms,
        outcome
            .inference
            .transport
            .elapsed_ms
            .saturating_add(outcome.inference.aborted_elapsed_ms)
            .saturating_add(outcome.inference.transient_retry_elapsed_ms)
    );

    let ndjson = format_unified_llama_turn_ndjson(&UnifiedLlamaTurnTelemetry::new(&outcome));
    assert!(ndjson.contains("\"aborted_attempts\":1"));
    assert!(ndjson.contains("\"transient_retry_count\":0"));
    assert!(ndjson.contains("\"transient_retry_elapsed_ms\":0"));
    assert!(ndjson.contains("\"total_elapsed_ms\":"));
    assert!(ndjson.contains("\"host_device_mem_used_mib\":null"));
    assert!(!ndjson.contains("host_vram_"));

    let wire1 = rx.recv().expect("wire 1");
    let wire2 = rx.recv().expect("wire 2");
    // Both attempts retain the new non-colliding `Retained:` heading and identical StablePrefix.
    assert!(wire1.contains("Retained:\\nPrior orchard crate target is 300 crates."));
    assert!(wire2.contains("Retained:\\nPrior orchard crate target is 300 crates."));
    assert!(wire2.contains("Recovery:"));
    assert!(!wire2.contains("Context:\\nPrior orchard"));
    // Positive control without arbiter lets the forbidden token through (proving non-vacuous guard).
    let unguarded = execute_shadow_llama_public_retained_turn(
        &mut session,
        &mut client,
        None,
        &input,
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: minter.step_for_action(minter.root_id),
            topology_crc32: minter.topology_crc32,
        },
        &mut llm_sink,
    )
    .expect("positive control unguarded turn");
    assert!(unguarded.inference.text.contains("AWS"));
    let _ = rx.recv().expect("wire 3");
    let erase_status = erase_shadow_llama_public_retained_kv_slot(
        &mut session,
        &mut client,
        target,
        0,
        minter.step_for_action(minter.root_id),
        minter.topology_crc32,
        &mut llm_sink,
    )
    .expect("erase retained kv slot");
    assert_eq!(erase_status, 200);
    let wire4 = rx.recv().expect("wire 4");
    assert!(wire4.starts_with("POST /slots/0?action=erase HTTP/1.1\r\n"));
    reset_shadow_llama_public_retained_session(&mut session, &mut client, None);
    assert_eq!(client.active_public_prefix_digest(), None);
    server.join().expect("server join");
}

#[test]
fn retained_autonomous_eval_tier_zero_logprobs_and_confined_retained_turn_e2e() {
    use liminika_kit::{
        EvaluationTier, ShadowLlamaCallContext, ShadowRetainedSession, UnifiedLlamaTurnTelemetry,
        WasmDeterministicCryptoBackend, execute_shadow_llama_confined_retained_turn,
        execute_shadow_llama_public_retained_turn, format_unified_llama_turn_ndjson,
    };
    use liminika_llama::{
        ArbiterConfig, PublicArbiterSession, PublicStreamArbiter, default_stream_arbiter_policy,
        default_stream_arbiter_topology,
    };
    use liminika_llm::packer::BudgetHint;
    use liminika_runtime::{
        BaseArtifactPolicy, MemoryBlobStore, PublicRetainedStore, RetainedRecordInput,
        RetainedRecordKind, RetainedStoreConfig, RetainedStoreError,
    };

    let (target, rx, server) = spawn_scripted_loopback_server(vec![
        // 1. Public turn with `top_logprobs = 0` + autonomous retained constraint + arbiter enabled.
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"id_slot\":0,\"choices\":[{\"index\":0,",
            "\"delta\":{\"content\":\"Cold-chain crate rule applied.\"},",
            "\"finish_reason\":\"stop\"}],\"truncated\":false}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string(),
        // 2. Confined diagnostic turn on native `/completion` with matching `id_slot: 0`.
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            "data: {\"content\":\"secret-reply\",\"stop\":true,\"id_slot\":0}\n\n"
        )
        .to_string(),
        // 3. Synchronous `/slots/0?action=erase` for the confined diagnostic turn.
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
            .to_string(),
    ]);

    let mut client = open_loopback_llama_client(
        LoopbackTransportConfig::default(),
        SidecarClientConfig::new(AxisId::new(0).expect("a")),
        None,
    );
    let mut llm_sink = CoalescingEventRing::<32>::new();
    let mut minter = ClearanceMintContext::new();
    let blob_store = MemoryBlobStore::new();
    let backend = WasmDeterministicCryptoBackend;

    let ast = parse_and_validate_lmnk(SHADOW_LLAMA_BRIDGE_BLUEPRINT).expect("ast");
    let bp = compile_spec_to_blueprint(
        &ast,
        "shadow_llama_bridge.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("bp");
    let board = ShadowCompositeBoard::new(
        ExpansionPolicy::DEFAULT,
        ShadowAblationStage::FramePartition,
    )
    .expect("board")
    .with_runtime(build_bridge_runtime(), SpaceId(1));
    let ret_store = PublicRetainedStore::new(
        0x5245_5402,
        minter.topology_crc32,
        "MIT OR Apache-2.0",
        "shadow-llama-auto-e2e",
        RetainedStoreConfig {
            leaf_record_capacity: 2,
            ..RetainedStoreConfig::default()
        },
    )
    .expect("store");
    let conf_ret = liminika_runtime::ConfinedRetainedStore::new(
        0x5245_5403,
        [0x42u8; 32],
        RetainedStoreConfig::default(),
    )
    .expect("confined store");
    let mut session = ShadowRetainedSession::new(board, ret_store, Some(conf_ret));
    let _ = session
        .append_public_retained_record(
            RetainedRecordInput {
                span_id: 1,
                epoch: 1,
                scope_key: 7,
                generation: 1,
                kind: RetainedRecordKind::Constraint,
                payload: b"Cold-chain crate cap is 300.",
            },
            &blob_store,
            &backend,
            None,
        )
        .expect("append constraint");
    let _ = session
        .append_public_retained_record(
            RetainedRecordInput {
                span_id: 2,
                epoch: 2,
                scope_key: 0,
                generation: 0,
                kind: RetainedRecordKind::Fact,
                payload: b"Harvest lot B ready.",
            },
            &blob_store,
            &backend,
            None,
        )
        .expect("flush leaf");

    let exp = session
        .expand_public_retained_autonomous(
            4,
            false,
            &blob_store,
            &BaseArtifactPolicy::RequireContentHash,
            &backend,
            &backend,
        )
        .expect("autonomous expand");
    assert_eq!(exp.slots.len(), 2);

    // EvaluationTier BaseVanilla rejects manual overrides while allowing clean autonomous turns.
    assert!(
        EvaluationTier::BaseVanilla
            .validate_turn_inputs(0, 0)
            .is_ok()
    );
    assert_eq!(
        EvaluationTier::BaseVanilla.validate_turn_inputs(1, 0),
        Err(KitError::Llama(LlamaClientError::InvalidRequest))
    );
    assert_eq!(
        EvaluationTier::parse_ascii_label("full_stack"),
        Some(EvaluationTier::FullStack)
    );

    let mut arbiter = PublicStreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        PublicArbiterSession {
            config: ArbiterConfig::conservative(),
            base_budget: BudgetHint::nominal(1_024, 1_024, 256),
            anchor_locality_sig: 0,
            requests_egress: true,
        },
    )
    .expect("arbiter");
    let mut input = ShadowLlamaTurnInput::new_chat(
        target,
        PublicText::new("local"),
        PublicText::new("Confirm crate cap."),
    );
    input.request.top_logprobs = 0;
    input.commit_runtime = true;
    input.retained_slots = exp.slots;

    let outcome = execute_shadow_llama_public_retained_turn(
        &mut session,
        &mut client,
        Some(&mut arbiter),
        &input,
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: minter.step_for_action(minter.root_id),
            topology_crc32: minter.topology_crc32,
        },
        &mut llm_sink,
    )
    .expect("top_logprobs=0 arbitrated turn");
    assert_eq!(outcome.inference.text, "Cold-chain crate rule applied.");
    assert_eq!(
        outcome.inference.server_timings.and_then(|t| t.truncated),
        Some(false)
    );
    let ndjson = format_unified_llama_turn_ndjson(
        &UnifiedLlamaTurnTelemetry::new(&outcome).with_evaluation_tier(EvaluationTier::BaseVanilla),
    );
    assert!(ndjson.contains("\"evaluation_tier\":\"base_vanilla\""));
    assert!(ndjson.contains("\"server_truncated\":false"));
    let wire1 = rx.recv().expect("wire1");
    assert!(!wire1.contains("\"logprobs\":true"));

    let rep = verify_board_level1_replay(&bp, session.board()).expect("verify replay");
    assert!(rep.deterministic_match);

    // Confined retained diagnostic turn succeeds with verified slot erasure, then fails closed
    // once broadcast lockout is latched.
    let mut conf_req = LoopbackConfinedRequest::new(
        target,
        WireDialect::NativeCompletion,
        PublicText::new("local"),
        ConfinedText::new("CANARY_DIAG_SECRET"),
    );
    conf_req.dedicated_slot_id = Some(0);
    conf_req.top_logprobs = 0;
    let confined_crc = minter
        .rt
        .graph()
        .node(minter.confined_id)
        .expect("confined node")
        .topology_crc32;
    let mut conf_sig = ObservationSignal::unobserved(0x7777);
    conf_sig.policy_tag = POLICY_TAG_SECRET;
    let conf_spec = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 1,
            read: 1,
            write: 0,
        },
        signal: conf_sig,
        base_cost: 8,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let (_plan, conf_res) = execute_shadow_llama_confined_retained_turn(
        &mut session,
        &mut client,
        ShadowLlamaConfinedInput {
            root_spec: &conf_spec,
            children: &[],
            request: &conf_req,
            commit_target: None,
            now_unix_sec: 1_500,
        },
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: minter.step_for_action(minter.confined_id),
            topology_crc32: confined_crc,
        },
        &mut llm_sink,
    )
    .expect("confined retained diag turn");
    assert!(!conf_res.kv_tainted_by_confined);
    let _ = rx.recv().expect("wire2");
    let wire3 = rx.recv().expect("wire3");
    assert!(wire3.starts_with("POST /slots/0?action=erase HTTP/1.1\r\n"));

    let _lock = session.lock_broadcast_irreversible();
    let locked_err = execute_shadow_llama_confined_retained_turn(
        &mut session,
        &mut client,
        ShadowLlamaConfinedInput {
            root_spec: &conf_spec,
            children: &[],
            request: &conf_req,
            commit_target: None,
            now_unix_sec: 1_501,
        },
        ShadowLlamaCallContext {
            provider: &NullContextProvider,
            clearance: minter.step_for_action(minter.confined_id),
            topology_crc32: confined_crc,
        },
        &mut llm_sink,
    )
    .expect_err("broadcast lockout must block confined retained turn");
    assert_eq!(
        locked_err,
        KitError::Retained(RetainedStoreError::BroadcastLockoutActive)
    );
    server.join().expect("server join");
}
