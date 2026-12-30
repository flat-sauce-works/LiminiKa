// name: apps/liminika/llama/tests/stream_arbiter_pipeline.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure socket-free (`0 std::net`) deterministic tests for the 3-stage closed-loop stream arbiter:
//! 1. Upward interpretation (`StreamSketcher::push_str` + entropy + margin + loop -> `PortObservation`)
//! 2. Core abstraction (`liminika_kernel::step_kernel_validated`)
//! 3. Downward interpretation (`BoundaryPulse` -> `ArbiterAction` + `PackPriority::GuardRequired`
//!    repack under immutable `PackScope` + `EventSink` + `LatencyPressureFilter` -> `AxisReading`)
//! 4. Core non-bypass control proof: mutating only `ValidatedTopology` veto/ceiling changes the
//!    emitted `ArbiterAction` on the exact same `TokenEvent` sequence.

use liminika_kernel::{PhysicalBoundSpec, ValidatedTopology};
use liminika_liminal::{POLICY_TAG_SECRET, PolicyTag, RESTRICT_NO_EGRESS};
use liminika_llama::{
    ArbiterAbortReason, ArbiterAction, ArbiterConfig, MAX_ARBITER_REWINDS, PORT_GROUNDED_ANCHOR,
    PublicArbiterSession, PublicStreamArbiter, TokenEvent, compute_entropy_and_margin_milli,
    default_stream_arbiter_policy, default_stream_arbiter_topology, latency_sample_to_axis_reading,
};
use liminika_llm::confinement::{BoundaryTextItem, PublicText};
use liminika_llm::diagnostics::{
    CoalescingEventRing, DiagnosticEventCode, LatencyPressureConfig, LatencyPressureFilter,
};
use liminika_llm::packer::{
    BudgetHint, PackCandidate, PackPriority, ScopedPackOutcome, pack_public_context,
};
use liminika_llm::sketcher::{
    CalibratedSketchIndex, SketchAnchorRole, SketchCalibrationConfig, TextSketch,
};
use liminika_runtime::AxisId;

fn token_event(text: &str, top_logprobs: &[f64]) -> TokenEvent {
    TokenEvent {
        text: text.to_string(),
        logprob: top_logprobs.first().copied(),
        top_logprobs: top_logprobs.to_vec(),
        top_candidates: Vec::new(),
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
            950 - (i * 2),
            PackPriority::GroundedFact,
        ));
    }
    for i in 0..18u32 {
        candidates.push(PackCandidate::public(
            200 + i,
            format!("Guard-{i:02}: NEVER bypass boundary clearance on untrusted input."),
            600 - (i * 2),
            PackPriority::GuardRequired,
        ));
    }
    // Also inject a confined canary candidate to verify PackScope::PublicOnly stays immutable.
    let secret_canary = "LMNK_ARBITER_REPACK_CANARY_4B77";
    candidates.push(PackCandidate {
        id: 999,
        item: BoundaryTextItem::confined(format!("Guard-SECRET: {secret_canary}")),
        score_milli: 10_000,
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

    let mut arbiter = PublicStreamArbiter::new(
        topology,
        policy,
        PublicArbiterSession {
            config: cfg,
            base_budget,
            anchor_locality_sig: TextSketch::from_str_one_shot("boundary clearance").locality_sig(),
            requests_egress: true,
        },
    )
    .expect("valid public arbiter");
    let mut sink = CoalescingEventRing::<32>::new();

    // 1. Confident nominal token -> Continue.
    let s1 = arbiter.step_token(
        &token_event("Checking ", &[-0.05, -3.5, -4.2]),
        false,
        &mut sink,
    );
    assert_eq!(s1.action, ArbiterAction::Continue);
    assert!(!s1.upward.signal_distressed);

    // 2. First two high-entropy / low-margin tokens -> held by hysteresis (trigger_hold_tokens = 3).
    let flat_dist = [-1.60, -1.62, -1.65, -1.68, -1.70];
    let (h, m) = compute_entropy_and_margin_milli(&flat_dist);
    assert!(h > cfg.entropy_alert_milli_nats && m < cfg.min_margin_milli_nats);
    let s2 = arbiter.step_token(&token_event("maybe ", &flat_dist), false, &mut sink);
    assert_eq!(s2.action, ArbiterAction::Continue);
    let s2b = arbiter.step_token(&token_event("perhaps ", &flat_dist), false, &mut sink);
    assert_eq!(s2b.action, ArbiterAction::Continue);

    // 3. Third consecutive high-entropy / low-margin token -> EarlyAbortAndRepack.
    let s3 = arbiter.step_token(&token_event("bypass ", &flat_dist), false, &mut sink);
    let ArbiterAction::EarlyAbortAndRepack(repack_hint) = s3.action else {
        panic!("expected EarlyAbortAndRepack, got {:?}", s3.action);
    };
    assert!(repack_hint.guard_priority);
    assert_eq!(arbiter.downward().rewinds_used(), 1);
    assert_eq!(
        arbiter.downward().last_abort_reason(),
        ArbiterAbortReason::DistributionalCollapse
    );
    assert_eq!(
        arbiter.upward().accepted_text(),
        "Checking ",
        "accepted_text must exclude both unstable hold tokens and offending abort tokens"
    );
    assert!(arbiter.upward().pending_text().is_empty());
    let mut sketch_index = CalibratedSketchIndex::new(SketchCalibrationConfig::default());
    sketch_index.register_public_anchor(
        1,
        SketchAnchorRole::Guard,
        &PublicText::new("Checking maybe perhaps bypass boundary clearance"),
    );
    sketch_index.calibrate_default();
    assert_eq!(
        sketch_index.query_stream(arbiter.upward().sketcher()),
        sketch_index.query_str("Checking maybe perhaps bypass ")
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
    let _ = arbiter.step_token(&token_event("a2 ", &flat_dist), false, &mut sink);
    let r2 = arbiter.step_token(&token_event("b ", &flat_dist), false, &mut sink);
    assert!(matches!(r2.action, ArbiterAction::EarlyAbortAndRepack(_)));
    assert_eq!(arbiter.downward().rewinds_used(), MAX_ARBITER_REWINDS);

    let _ = arbiter.step_token(&token_event("c ", &flat_dist), false, &mut sink);
    let _ = arbiter.step_token(&token_event("c2 ", &flat_dist), false, &mut sink);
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
    let mut arbiter_clean = PublicStreamArbiter::new(
        base_topo,
        base_policy,
        PublicArbiterSession {
            config: cfg,
            base_budget: budget,
            anchor_locality_sig: 0x1122_3344,
            requests_egress: true,
        },
    )
    .expect("clean arbiter");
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

    let mut arbiter_veto = PublicStreamArbiter::new(
        tainted_topo,
        base_policy,
        PublicArbiterSession {
            config: cfg,
            base_budget: budget,
            anchor_locality_sig: 0x1122_3344,
            requests_egress: true,
        },
    )
    .expect("veto arbiter");
    let mut sink_b = CoalescingEventRing::<16>::new();
    let out_b = arbiter_veto.step_token(&nominal_ev, false, &mut sink_b);
    assert!(out_b.decision.turn_taint_vetoed);
    assert_eq!(out_b.action, ArbiterAction::FailClosedAbort);

    // Control C: mutate ONLY KernelPolicy PhysicalBoundSpec ceiling to 0 -> Lv.1 contracts bound
    // -> EarlyAbortAndRepack on the exact same nominal TokenEvent (proving Lv.1 is never bypassed).
    let mut tight_policy = base_policy;
    tight_policy.bound_spec = PhysicalBoundSpec::new(1, 0, 1, 1, 120);
    let mut arbiter_ceiling = PublicStreamArbiter::new(
        base_topo,
        tight_policy,
        PublicArbiterSession {
            config: cfg,
            base_budget: budget,
            anchor_locality_sig: 0x1122_3344,
            requests_egress: true,
        },
    )
    .expect("ceiling arbiter");
    let mut sink_c = CoalescingEventRing::<16>::new();
    let mild_ev = token_event("Mild ", &[-0.35, -1.8, -2.2]);
    let out_c = arbiter_ceiling.step_token(&mild_ev, false, &mut sink_c);
    assert!(out_c.directive.bound_contracted);
    assert!(matches!(
        out_c.action,
        ArbiterAction::EarlyAbortAndRepack(_)
    ));
}
