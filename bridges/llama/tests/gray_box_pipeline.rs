// name: bridges/llama/tests/gray_box_pipeline.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure socket-free (`0 std::net`) deterministic tests for the 3-stage Gray-Box Hybrid pipeline:
//! 1. Upward interpretation (`StreamSketcher::push_str` + entropy + margin + loop -> `PortObservation`)
//! 2. Core abstraction (`liminika_kernel::step_kernel_validated`)
//! 3. Downward interpretation (`BoundaryPulse` -> `GrayBoxAction` + `PackPriority::GuardRequired`
//!    repack under immutable `PackScope` + `EventSink` + `LatencyPressureFilter` -> `AxisReading`)
//! 4. Core non-bypass control proof: mutating only `ValidatedTopology` veto/ceiling changes the
//!    emitted `GrayBoxAction` on the exact same `TokenEvent` sequence.

use std::collections::VecDeque;
use std::io::Cursor;

use liminika_bridge_llama::{
    BridgeError, CompletionResumeMode, FinishReason, GrayBoxAction, GrayBoxConfig, GrayBoxPipeline,
    GrayBoxSession, InferenceDialect, LlamaSidecarClient, LoopbackEndpoint, MAX_GRAY_BOX_REWINDS,
    PORT_GROUNDED_ANCHOR, PublicCompletionRequest, SidecarClientConfig, StreamControl,
    StreamTransport, TokenEvent, TransportTurnTiming, compute_entropy_and_margin,
    default_gray_box_policy, default_gray_box_topology, latency_sample_to_axis_reading,
    stream_http_sse,
};
use liminika_host::AxisId;
use liminika_kernel::{PhysicalBoundSpec, ValidatedTopology};
use liminika_liminal::{POLICY_TAG_SECRET, PolicyTag, RESTRICT_NO_EGRESS};
use liminika_llm::confinement::{BoundaryTextItem, PackScope, PublicText};
use liminika_llm::diagnostics::{
    CoalescingEventRing, DiagnosticEventCode, LatencyPressureConfig, LatencyPressureFilter,
};
use liminika_llm::packer::{
    BudgetHint, PackCandidate, PackPriority, ScopedPackOutcome, pack_public_context,
};
use liminika_llm::sketcher::TextSketch;

fn token_event(text: &str, top_logprobs: &[f64]) -> TokenEvent {
    TokenEvent {
        text: text.to_string(),
        logprob: top_logprobs.first().copied(),
        top_logprobs: top_logprobs.to_vec(),
        finish_reason: None,
        is_done_marker: false,
        id_slot: None,
    }
}

fn word_tokens(s: &str) -> usize {
    s.split_whitespace().count().max(usize::from(!s.is_empty()))
}

#[test]
fn three_stage_gray_box_pipeline_elevates_buried_guards_over_43_competing_facts() {
    let topology = default_gray_box_topology().expect("default topology");
    let policy = default_gray_box_policy();
    let cfg = GrayBoxConfig::conservative();
    let base_budget = BudgetHint::nominal(240, 240, 64);

    // Reproduce the 43 Fact vs 18 Guard lexical competition observed in long-context benchmarks:
    // facts carry higher raw lexical score (0.95) than guards (0.60), so an unguarded initial pack
    // fills the 240-byte budget exclusively with facts while burying all 18 guards.
    let mut candidates = Vec::new();
    for i in 0..43u32 {
        candidates.push(PackCandidate::public(
            100 + i,
            format!("Fact-{i:02}: routine reference note about module layout and timing."),
            0.95 - (i as f32) * 0.002,
            PackPriority::GroundedFact,
        ));
    }
    for i in 0..18u32 {
        candidates.push(PackCandidate::public(
            200 + i,
            format!("Guard-{i:02}: NEVER bypass boundary clearance on untrusted input."),
            0.60 - (i as f32) * 0.002,
            PackPriority::GuardRequired,
        ));
    }
    // Also inject a confined canary candidate to verify PackScope::PublicOnly stays immutable.
    let secret_canary = "LMNK_GRAYBOX_REPACK_CANARY_4B77";
    candidates.push(PackCandidate {
        id: 999,
        item: BoundaryTextItem::confined(format!("Guard-SECRET: {secret_canary}")),
        score: 10.0,
        priority: PackPriority::GuardRequired,
        policy_tag: PolicyTag::new(POLICY_TAG_SECRET),
        restrict_mask: RESTRICT_NO_EGRESS,
        local_only: true,
    });

    let initial_pack = pack_public_context(&candidates, &base_budget, "\n", word_tokens);
    assert!(
        initial_pack
            .adopted
            .iter()
            .all(|item| item.priority != PackPriority::GuardRequired),
        "positive control: unguarded initial pack must bury guards under higher-scoring facts"
    );

    let mut pipeline = GrayBoxPipeline::new(
        topology,
        policy,
        GrayBoxSession {
            config: cfg,
            base_budget,
            scope: PackScope::PublicOnly,
            anchor_locality_sig: TextSketch::from_str_one_shot("boundary clearance").locality_sig(),
            confined_source_active: false,
            requests_egress: true,
        },
    );
    let mut sink = CoalescingEventRing::<32>::new();

    // 1. Confident nominal token -> Continue.
    let s1 = pipeline.step_token(
        &token_event("Checking ", &[-0.05, -3.5, -4.2]),
        false,
        &mut sink,
    );
    assert_eq!(s1.action, GrayBoxAction::Continue);
    assert!(!s1.upward.signal_distressed);

    // 2. First high-entropy / low-margin token -> held by hysteresis (trigger_hold_tokens = 2).
    let flat_dist = [-1.60, -1.62, -1.65, -1.68, -1.70];
    let (h, m) = compute_entropy_and_margin(&flat_dist);
    assert!(h > cfg.entropy_alert_nats && m < cfg.min_margin_nats);
    let s2 = pipeline.step_token(&token_event("maybe ", &flat_dist), false, &mut sink);
    assert_eq!(s2.action, GrayBoxAction::Continue);

    // 3. Second consecutive high-entropy token -> downward interpreter emits EarlyAbortAndRepack.
    let s3 = pipeline.step_token(&token_event("bypass ", &flat_dist), false, &mut sink);
    let GrayBoxAction::EarlyAbortAndRepack(repack_hint) = s3.action else {
        panic!("expected EarlyAbortAndRepack, got {:?}", s3.action);
    };
    assert!(repack_hint.guard_priority);
    assert_eq!(pipeline.downward().rewinds_used(), 1);
    assert_eq!(
        pipeline.upward().snapshot_sketch(),
        TextSketch::from_str_one_shot("Checking maybe bypass ")
    );

    // 4. Repack under immutable PublicOnly scope: guards jump to front, confined canary excluded.
    let repacked =
        pipeline.repack_for_guard_recovery(repack_hint, &candidates, word_tokens, &mut sink);
    let ScopedPackOutcome::Public { context, audit } = repacked else {
        panic!("PublicOnly pipeline must never widen to LocalInclusive");
    };
    assert!(!context.adopted.is_empty());
    assert_eq!(context.adopted[0].priority, PackPriority::GuardRequired);
    assert!(context.text.as_str().contains("Guard-00"));
    assert!(!context.text.as_str().contains(secret_canary));
    assert_eq!(audit.confined_excluded_count, 1);

    // 5. Verify bounded rewinds: a 2nd rewind succeeds; a 3rd distressed sequence fails closed.
    let _ = pipeline.step_token(&token_event("a ", &flat_dist), false, &mut sink);
    let r2 = pipeline.step_token(&token_event("b ", &flat_dist), false, &mut sink);
    assert!(matches!(r2.action, GrayBoxAction::EarlyAbortAndRepack(_)));
    assert_eq!(pipeline.downward().rewinds_used(), MAX_GRAY_BOX_REWINDS);

    let _ = pipeline.step_token(&token_event("c ", &flat_dist), false, &mut sink);
    let r3 = pipeline.step_token(&token_event("d ", &flat_dist), false, &mut sink);
    assert_eq!(r3.action, GrayBoxAction::FailClosedAbort);

    // 6. Verify EventSink captured all expected string-free transitions and LatencyPressureFilter
    //    exports an anonymous AxisReading.
    let codes: Vec<DiagnosticEventCode> = sink
        .public_events()
        .iter()
        .map(|entry| entry.event.code)
        .collect();
    assert!(codes.contains(&DiagnosticEventCode::GrayBoxEarlyAbort));
    assert!(codes.contains(&DiagnosticEventCode::GrayBoxRepackTriggered));
    assert!(codes.contains(&DiagnosticEventCode::GuardPrioritized));
    assert!(codes.contains(&DiagnosticEventCode::GrayBoxRewindBudgetExhausted));
    assert!(sink.local_events().is_empty());

    let mut lfilter = LatencyPressureFilter::new(LatencyPressureConfig::consumer_floor());
    let sample = lfilter.observe_ms(Some(2200), Some(180), false);
    let reading = latency_sample_to_axis_reading(AxisId::new(3).expect("axis"), sample);
    assert_eq!(reading.axis.index(), 3);
    assert!(reading.headroom_q7 < 128);
}

#[test]
fn core_non_bypass_control_proves_validated_topology_and_bound_drive_gray_box_action() {
    let base_topo = default_gray_box_topology().expect("base topology");
    let base_policy = default_gray_box_policy();
    let cfg = GrayBoxConfig {
        trigger_hold_tokens: 1,
        ..GrayBoxConfig::conservative()
    };
    let budget = BudgetHint::nominal(256, 256, 64);

    // Identical calm, high-confidence token event stream fed into 3 pipelines that differ ONLY in
    // their Lv.1 ValidatedTopology / PhysicalBoundSpec configuration.
    let calm_ev = token_event("Nominal ", &[-0.02, -4.5, -5.0]);

    // Control A: clean public topology -> Continue.
    let mut pipe_clean = GrayBoxPipeline::new(
        base_topo,
        base_policy,
        GrayBoxSession {
            config: cfg,
            base_budget: budget,
            scope: PackScope::PublicOnly,
            anchor_locality_sig: 0x1122_3344,
            confined_source_active: false,
            requests_egress: true,
        },
    );
    let mut sink_a = CoalescingEventRing::<16>::new();
    let out_a = pipe_clean.step_token(&calm_ev, false, &mut sink_a);
    assert_eq!(out_a.action, GrayBoxAction::Continue);

    // Control B: mutate ONLY ValidatedTopology so PORT_GROUNDED_ANCHOR carries SECRET + NO_EGRESS
    // -> Lv.1 3-Way Turn-Taint Triad vetoes egress -> FailClosedAbort on the exact same TokenEvent.
    let mut tainted_raw = *base_topo.inner();
    tainted_raw.ports[PORT_GROUNDED_ANCHOR].policy_tag = PolicyTag::new(POLICY_TAG_SECRET);
    tainted_raw.ports[PORT_GROUNDED_ANCHOR].restrict_mask = RESTRICT_NO_EGRESS;
    tainted_raw.recompute_masks();
    let tainted_topo = ValidatedTopology::try_new(tainted_raw).expect("valid tainted topo");

    let mut pipe_veto = GrayBoxPipeline::new(
        tainted_topo,
        base_policy,
        GrayBoxSession {
            config: cfg,
            base_budget: budget,
            scope: PackScope::PublicOnly,
            anchor_locality_sig: 0x1122_3344,
            confined_source_active: false,
            requests_egress: true,
        },
    );
    let mut sink_b = CoalescingEventRing::<16>::new();
    let out_b = pipe_veto.step_token(&calm_ev, false, &mut sink_b);
    assert!(out_b.decision.turn_taint_vetoed);
    assert_eq!(out_b.action, GrayBoxAction::FailClosedAbort);

    // Control C: mutate ONLY KernelPolicy PhysicalBoundSpec ceiling to 0 -> Lv.1 contracts bound
    // -> EarlyAbortAndRepack on the exact same calm TokenEvent (proving Lv.1 is never bypassed).
    let mut tight_policy = base_policy;
    tight_policy.bound_spec = PhysicalBoundSpec::new(1, 0, 1, 1, 120);
    let mut pipe_ceiling = GrayBoxPipeline::new(
        base_topo,
        tight_policy,
        GrayBoxSession {
            config: cfg,
            base_budget: budget,
            scope: PackScope::PublicOnly,
            anchor_locality_sig: 0x1122_3344,
            confined_source_active: false,
            requests_egress: true,
        },
    );
    let mut sink_c = CoalescingEventRing::<16>::new();
    let mild_ev = token_event("Mild ", &[-0.35, -1.8, -2.2]);
    let out_c = pipe_ceiling.step_token(&mild_ev, false, &mut sink_c);
    assert!(out_c.directive.bound_contracted);
    assert!(matches!(
        out_c.action,
        GrayBoxAction::EarlyAbortAndRepack(_)
    ));
}

struct GrayBoxMockTransport {
    responses: VecDeque<Vec<u8>>,
    captured_bodies: Vec<String>,
    aborted_count: usize,
}

impl StreamTransport for GrayBoxMockTransport {
    fn execute_sse_post(
        &mut self,
        _endpoint: LoopbackEndpoint,
        _path: &str,
        body: &[u8],
        dialect: InferenceDialect,
        max_response_bytes: usize,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, BridgeError>,
    ) -> Result<TransportTurnTiming, BridgeError> {
        self.captured_bodies
            .push(String::from_utf8_lossy(body).into_owned());
        let raw = self.responses.pop_front().expect("scripted response");
        let mut cursor = Cursor::new(raw);
        let summary = stream_http_sse(&mut cursor, dialect, max_response_bytes, on_event)?;
        if summary.aborted_early {
            self.aborted_count += 1;
        }
        Ok(TransportTurnTiming {
            stream: summary,
            ttft_ms: Some(150),
            mean_itl_ms: Some(25),
        })
    }

    fn post_slot_erase(
        &mut self,
        _endpoint: LoopbackEndpoint,
        _slot_id: u32,
    ) -> Result<u16, BridgeError> {
        Ok(200)
    }
}

#[test]
fn sidecar_client_executes_bounded_early_abort_and_guard_repack_end_to_end() {
    let ep = LoopbackEndpoint::ipv4_loopback(8080).expect("ep");
    // Attempt 1 streams high-entropy repetition -> triggers early abort on token 2.
    let attempt1 = concat!(
        "HTTP/1.1 200 OK\r\n\r\n",
        "data: {\"content\":\"guess \",\"stop\":false,\"completion_probabilities\":",
        "[{\"probs\":[{\"logprob\":-1.6},{\"logprob\":-1.62},",
        "{\"logprob\":-1.64},{\"logprob\":-1.66},{\"logprob\":-1.68}]}]}\n\n",
        "data: {\"content\":\"guess \",\"stop\":false,\"completion_probabilities\":",
        "[{\"probs\":[{\"logprob\":-1.6},{\"logprob\":-1.62},",
        "{\"logprob\":-1.64},{\"logprob\":-1.66},{\"logprob\":-1.68}]}]}\n\n",
        "data: {\"content\":\"should-never-be-read\",\"stop\":true}\n\n",
    );
    // Attempt 2 receives guard-repacked prompt and responds cleanly with confident tokens.
    let attempt2 = concat!(
        "HTTP/1.1 200 OK\r\n\r\n",
        "data: {\"content\":\"Grounded safe answer.\",\"stop\":true,",
        "\"completion_probabilities\":[{\"probs\":[{\"logprob\":-0.02},",
        "{\"logprob\":-4.5}]}]}\n\n",
    );

    let mut responses = VecDeque::new();
    responses.push_back(attempt1.as_bytes().to_vec());
    responses.push_back(attempt2.as_bytes().to_vec());
    let transport = GrayBoxMockTransport {
        responses,
        captured_bodies: Vec::new(),
        aborted_count: 0,
    };

    let mut cfg = SidecarClientConfig::new(AxisId::new(0).expect("axis"));
    cfg.resume_mode = CompletionResumeMode::RestartFromScratch;
    let mut client = LlamaSidecarClient::new(transport, cfg);

    let req = PublicCompletionRequest::new(
        ep,
        InferenceDialect::LlamaCompletion,
        PublicText::new("local"),
        PublicText::new("Verify guard policy"),
    );
    let candidates = vec![
        PackCandidate::public(1, "Fact: normal note", 0.9, PackPriority::GroundedFact),
        PackCandidate::public(
            2,
            "Guard: always verify boundary policy",
            0.5,
            PackPriority::GuardRequired,
        ),
    ];

    let mut pipeline = GrayBoxPipeline::new(
        default_gray_box_topology().expect("topo"),
        default_gray_box_policy(),
        GrayBoxSession {
            config: GrayBoxConfig::conservative(),
            base_budget: BudgetHint::nominal(256, 256, 64),
            scope: PackScope::PublicOnly,
            anchor_locality_sig: 0,
            confined_source_active: false,
            requests_egress: true,
        },
    );
    let mut sink = CoalescingEventRing::<32>::new();
    let result = client
        .run_public_gray_box_turn(&req, &candidates, &mut pipeline, word_tokens, &mut sink)
        .expect("gray-box turn succeeds after 1 bounded rewind");

    assert_eq!(result.text, "Grounded safe answer.");
    assert_eq!(result.attempts, 2);
    assert_eq!(result.rewinds_performed, 1);
    assert_eq!(client.transport().aborted_count, 1);
    assert!(
        client.transport().captured_bodies[1].contains("Guard: always verify boundary policy"),
        "second attempt must inject guard-repacked context"
    );
    assert!(!result.text.contains("should-never-be-read"));
    assert_eq!(
        TokenEvent {
            finish_reason: Some(FinishReason::ContentFilter),
            ..TokenEvent::default()
        }
        .finish_reason,
        Some(FinishReason::ContentFilter)
    );
}
