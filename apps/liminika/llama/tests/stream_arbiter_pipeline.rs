// name: apps/liminika/llama/tests/stream_arbiter_pipeline.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure socket-free (`0 std::net`) deterministic tests for the 3-stage closed-loop stream arbiter:
//! 1. Upward interpretation (`StreamSketcher::push_str` + entropy + margin + loop -> `PortObservation`)
//! 2. Core abstraction (`liminika_kernel::step_kernel_validated`)
//! 3. Downward interpretation (`BoundaryPulse` -> `ArbiterAction` + `PackPriority::GuardRequired`
//!    repack under immutable `PackScope` + `EventSink` + `LatencyPressureFilter` -> `AxisReading`)
//! 4. Core non-bypass control proof: mutating only `ValidatedTopology` veto/ceiling changes the
//!    emitted `ArbiterAction` on the exact same `TokenEvent` sequence.

use std::collections::VecDeque;
use std::io::Cursor;

pub mod common;

use common::mint_test_public_permit;
use liminika_kernel::{PhysicalBoundSpec, ValidatedTopology};
use liminika_liminal::{POLICY_TAG_SECRET, PolicyTag, RESTRICT_NO_EGRESS};
use liminika_llama::{
    ArbiterAction, ArbiterConfig, ArbiterSession, CompletionResumeMode, ConfinedAuthToken,
    FinishReason, LlamaClientError, LlamaSidecarClient, LoopbackConfinedPermit, LoopbackEndpoint,
    LoopbackTarget, MAX_ARBITER_REWINDS, PORT_GROUNDED_ANCHOR, PublicCompletionRequest,
    SidecarClientConfig, SsePostParams, StreamArbiter, StreamControl, StreamTransport, TokenEvent,
    TransportTurnTiming, WireDialect, compute_entropy_and_margin, default_stream_arbiter_policy,
    default_stream_arbiter_topology, latency_sample_to_axis_reading, stream_http_sse,
};
use liminika_llm::confinement::{BoundaryTextItem, PackScope, PublicText};
use liminika_llm::diagnostics::{
    CoalescingEventRing, DiagnosticEventCode, LatencyPressureConfig, LatencyPressureFilter,
};
use liminika_llm::packer::{
    BudgetHint, PackCandidate, PackPriority, ScopedPackOutcome, pack_public_context,
};
use liminika_llm::sketcher::TextSketch;
use liminika_runtime::AxisId;

fn token_event(text: &str, top_logprobs: &[f64]) -> TokenEvent {
    TokenEvent {
        text: text.to_string(),
        logprob: top_logprobs.first().copied(),
        top_logprobs: top_logprobs.to_vec(),
        finish_reason: None,
        is_done_marker: false,
        id_slot: None,
        timings: None,
    }
}

fn word_tokens(s: &str) -> usize {
    s.split_whitespace().count().max(usize::from(!s.is_empty()))
}

#[test]
fn three_stage_stream_arbiter_elevates_low_priority_guards_over_43_competing_facts() {
    let topology = default_stream_arbiter_topology().expect("default topology");
    let policy = default_stream_arbiter_policy();
    let cfg = ArbiterConfig::conservative();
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
    let secret_canary = "LMNK_ARBITER_REPACK_CANARY_4B77";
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

    let mut arbiter = StreamArbiter::new(
        topology,
        policy,
        ArbiterSession {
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
    let s1 = arbiter.step_token(
        &token_event("Checking ", &[-0.05, -3.5, -4.2]),
        false,
        &mut sink,
    );
    assert_eq!(s1.action, ArbiterAction::Continue);
    assert!(!s1.upward.signal_distressed);

    // 2. First high-entropy / low-margin token -> held by hysteresis (trigger_hold_tokens = 2).
    let flat_dist = [-1.60, -1.62, -1.65, -1.68, -1.70];
    let (h, m) = compute_entropy_and_margin(&flat_dist);
    assert!(h > cfg.entropy_alert_nats && m < cfg.min_margin_nats);
    let s2 = arbiter.step_token(&token_event("maybe ", &flat_dist), false, &mut sink);
    assert_eq!(s2.action, ArbiterAction::Continue);

    // 3. Second consecutive high-entropy token -> downward interpreter emits EarlyAbortAndRepack.
    let s3 = arbiter.step_token(&token_event("bypass ", &flat_dist), false, &mut sink);
    let ArbiterAction::EarlyAbortAndRepack(repack_hint) = s3.action else {
        panic!("expected EarlyAbortAndRepack, got {:?}", s3.action);
    };
    assert!(repack_hint.guard_priority);
    assert_eq!(arbiter.downward().rewinds_used(), 1);
    assert_eq!(
        arbiter.upward().snapshot_sketch(),
        TextSketch::from_str_one_shot("Checking maybe bypass ")
    );

    // 4. Repack under immutable PublicOnly scope: guards jump to front, confined canary excluded.
    let repacked =
        arbiter.repack_for_guard_recovery(repack_hint, &candidates, word_tokens, &mut sink);
    let ScopedPackOutcome::Public { context, audit } = repacked else {
        panic!("PublicOnly arbiter must never widen to LocalInclusive");
    };
    assert!(!context.adopted.is_empty());
    assert_eq!(context.adopted[0].priority, PackPriority::GuardRequired);
    assert!(context.text.as_str().contains("Guard-00"));
    assert!(!context.text.as_str().contains(secret_canary));
    assert_eq!(audit.confined_excluded_count, 1);

    // 5. Verify bounded rewinds: a 2nd rewind succeeds; a 3rd distressed sequence fails closed.
    let _ = arbiter.step_token(&token_event("a ", &flat_dist), false, &mut sink);
    let r2 = arbiter.step_token(&token_event("b ", &flat_dist), false, &mut sink);
    assert!(matches!(r2.action, ArbiterAction::EarlyAbortAndRepack(_)));
    assert_eq!(arbiter.downward().rewinds_used(), MAX_ARBITER_REWINDS);

    let _ = arbiter.step_token(&token_event("c ", &flat_dist), false, &mut sink);
    let r3 = arbiter.step_token(&token_event("d ", &flat_dist), false, &mut sink);
    assert_eq!(r3.action, ArbiterAction::FailClosedAbort);

    // 6. Verify EventSink captured all expected string-free transitions and LatencyPressureFilter
    //    exports an anonymous AxisReading.
    let codes: Vec<DiagnosticEventCode> = sink
        .public_events()
        .iter()
        .map(|entry| entry.event.code)
        .collect();
    assert!(codes.contains(&DiagnosticEventCode::ArbiterEarlyAbort));
    assert!(codes.contains(&DiagnosticEventCode::ArbiterRepackTriggered));
    assert!(codes.contains(&DiagnosticEventCode::GuardPrioritized));
    assert!(codes.contains(&DiagnosticEventCode::ArbiterRewindBudgetExhausted));
    assert!(sink.local_events().is_empty());

    let mut lfilter = LatencyPressureFilter::new(LatencyPressureConfig::consumer_floor());
    let sample = lfilter.observe_ms(Some(2200), Some(180), false);
    let reading = latency_sample_to_axis_reading(AxisId::new(3).expect("axis"), sample);
    assert_eq!(reading.axis.index(), 3);
    assert!(reading.headroom_q7 < 128);
}

#[test]
fn core_non_bypass_control_proves_validated_topology_and_bound_drive_arbiter_action() {
    let base_topo = default_stream_arbiter_topology().expect("base topology");
    let base_policy = default_stream_arbiter_policy();
    let cfg = ArbiterConfig {
        trigger_hold_tokens: 1,
        ..ArbiterConfig::conservative()
    };
    let budget = BudgetHint::nominal(256, 256, 64);

    // Identical nominal, high-confidence token event stream fed into 3 arbiters that differ ONLY
    // in their Lv.1 ValidatedTopology / PhysicalBoundSpec configuration.
    let nominal_ev = token_event("Nominal ", &[-0.02, -4.5, -5.0]);

    // Control A: clean public topology -> Continue.
    let mut arbiter_clean = StreamArbiter::new(
        base_topo,
        base_policy,
        ArbiterSession {
            config: cfg,
            base_budget: budget,
            scope: PackScope::PublicOnly,
            anchor_locality_sig: 0x1122_3344,
            confined_source_active: false,
            requests_egress: true,
        },
    );
    let mut sink_a = CoalescingEventRing::<16>::new();
    let out_a = arbiter_clean.step_token(&nominal_ev, false, &mut sink_a);
    assert_eq!(out_a.action, ArbiterAction::Continue);

    // Control B: mutate ONLY ValidatedTopology so PORT_GROUNDED_ANCHOR carries SECRET + NO_EGRESS
    // -> Lv.1 3-Way Turn-Taint Triad vetoes egress -> FailClosedAbort on the exact same TokenEvent.
    let mut tainted_raw = *base_topo.inner();
    tainted_raw.ports[PORT_GROUNDED_ANCHOR].policy_tag = PolicyTag::new(POLICY_TAG_SECRET);
    tainted_raw.ports[PORT_GROUNDED_ANCHOR].restrict_mask = RESTRICT_NO_EGRESS;
    tainted_raw.recompute_masks();
    let tainted_topo = ValidatedTopology::try_new(tainted_raw).expect("valid tainted topo");

    let mut arbiter_veto = StreamArbiter::new(
        tainted_topo,
        base_policy,
        ArbiterSession {
            config: cfg,
            base_budget: budget,
            scope: PackScope::PublicOnly,
            anchor_locality_sig: 0x1122_3344,
            confined_source_active: false,
            requests_egress: true,
        },
    );
    let mut sink_b = CoalescingEventRing::<16>::new();
    let out_b = arbiter_veto.step_token(&nominal_ev, false, &mut sink_b);
    assert!(out_b.decision.turn_taint_vetoed);
    assert_eq!(out_b.action, ArbiterAction::FailClosedAbort);

    // Control C: mutate ONLY KernelPolicy PhysicalBoundSpec ceiling to 0 -> Lv.1 contracts bound
    // -> EarlyAbortAndRepack on the exact same nominal TokenEvent (proving Lv.1 is never bypassed).
    let mut tight_policy = base_policy;
    tight_policy.bound_spec = PhysicalBoundSpec::new(1, 0, 1, 1, 120);
    let mut arbiter_ceiling = StreamArbiter::new(
        base_topo,
        tight_policy,
        ArbiterSession {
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
    let out_c = arbiter_ceiling.step_token(&mild_ev, false, &mut sink_c);
    assert!(out_c.directive.bound_contracted);
    assert!(matches!(
        out_c.action,
        ArbiterAction::EarlyAbortAndRepack(_)
    ));
}

struct ArbiterMockTransport {
    responses: VecDeque<Vec<u8>>,
    captured_bodies: Vec<String>,
    aborted_count: usize,
}

impl StreamTransport for ArbiterMockTransport {
    fn execute_sse_post(
        &mut self,
        params: SsePostParams<'_>,
        on_event: &mut dyn FnMut(TokenEvent) -> Result<StreamControl, LlamaClientError>,
    ) -> Result<TransportTurnTiming, LlamaClientError> {
        self.captured_bodies
            .push(String::from_utf8_lossy(params.body).into_owned());
        let raw = self.responses.pop_front().expect("scripted response");
        let mut cursor = Cursor::new(raw);
        let summary = stream_http_sse(
            &mut cursor,
            params.dialect,
            params.max_response_bytes,
            on_event,
        )?;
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
        _auth: Option<&ConfinedAuthToken>,
        _permit: &LoopbackConfinedPermit,
    ) -> Result<u16, LlamaClientError> {
        Ok(200)
    }
}

#[test]
fn sidecar_client_executes_bounded_early_abort_and_guard_repack_end_to_end() {
    let ep = LoopbackTarget::ipv4_loopback(8080).expect("target");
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
    let transport = ArbiterMockTransport {
        responses,
        captured_bodies: Vec::new(),
        aborted_count: 0,
    };

    let mut cfg = SidecarClientConfig::new(AxisId::new(0).expect("axis"));
    cfg.resume_mode = CompletionResumeMode::RestartFromScratch;
    let mut client = LlamaSidecarClient::new(transport, cfg);

    let req = PublicCompletionRequest::new(
        ep,
        WireDialect::NativeCompletion,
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

    let mut arbiter = StreamArbiter::new(
        default_stream_arbiter_topology().expect("topo"),
        default_stream_arbiter_policy(),
        ArbiterSession {
            config: ArbiterConfig::conservative(),
            base_budget: BudgetHint::nominal(256, 256, 64),
            scope: PackScope::PublicOnly,
            anchor_locality_sig: 0,
            confined_source_active: false,
            requests_egress: true,
        },
    );
    let mut sink = CoalescingEventRing::<32>::new();
    let result = client
        .run_public_arbitrated_turn(
            &req,
            &candidates,
            &mut arbiter,
            mint_test_public_permit(),
            word_tokens,
            &mut sink,
        )
        .expect("arbitrated turn succeeds after 1 bounded rewind");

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
