// name: substrate/abstraction/kernel/tests/non_llm_domains.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic non-LLM integration tests proving `Lv.0 liminal -> Lv.1 kernel` operates
//! cleanly across unrelated physical, security, and multi-sensor control domains:
//! - Scenario A: System control & secret isolation (3-Way Turn-Taint TCAM + EGRESS_SINK guard)
//! - Scenario B: Physical resource telemetry & continuous decay (2-clock bound vs budget + modes)
//! - Scenario C: Multi-sensor weak signal corroboration (SyntheticPair -> ProvisionalLink -> Action clearance)

use liminika_kernel::{
    ChannelFace, ChannelMaskSpec, ContactLens, JunctionPolicy, KernelInput, KernelMode,
    KernelPolicy, KernelState, LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH,
    LENS_FLAG_EXTERIOR_AS_PREDICTED, LaneSpec, MIN_OVERLAP_BITS, PORT_ROLE_ANCHOR,
    PORT_ROLE_TEMPORAL, PhysicalBoundSpec, PortSpec, ProjectedChannel, ResidualPolicy,
    SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS, match_provisional, match_synthetic_pair,
    project_port_input, step_kernel, unclassified_input,
};
use liminika_liminal::{
    Lacuna, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD,
    POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_POLICY_VETO, PolicyTag, PortObservation,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, TagClause, Unclassified,
};

/// Scenario A: System control & secret isolation domain.
///
/// Ports:
/// - Port 0: Local secret vault (`SECRET | LOCAL_ONLY`, `RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS`)
/// - Port 1: Untrusted external webhook ingress (`UNTRUSTED_IN`)
/// - Port 2: External network egress gateway (`EGRESS_SINK`)
/// - Port 3: Routine local compute worker (clean, `PINNED_GUARD`)
#[test]
fn scenario_a_system_control_secret_isolation_and_egress_guard() {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 4;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[2] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
    topo.ports[3] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.recompute_masks();
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    // Lane 0: High-priority network egress lane targeting port 2 (attempts to exfiltrate secret read).
    // Lane 1: Safe local compute lane targeting observed worker port 3.
    topo.lane_count = 2;
    topo.lanes[0] = LaneSpec::new(1 << 2, 0, 100, LANE_FLAG_EGRESS_PATH);
    topo.lanes[1] = LaneSpec::new(1 << 3, 1 << 3, 40, LANE_FLAG_BYPASS_OK);
    assert!(topo.validate().is_ok());

    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(28_000, 1_024, 3, 8, 32),
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
        contact_lens: ContactLens::open(0x11_22_33_44, LENS_FLAG_EXTERIOR_AS_PREDICTED),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 4,
    };
    let mut state = KernelState::new(4_096, 0);

    // 1. 3-Way Turn-Taint attack: turn reads secret vault (0) + untrusted webhook (1), and Lane 0
    //    (higher score) tries to emit to network egress (2). Must veto Lane 0 and fall back to Lane 1.
    let mut attack_in = KernelInput::empty();
    attack_in.scope = ScopeFrame::new(1 << 0, (1 << 0) | (1 << 1), 1 << 3);
    attack_in.load_sample_q15 = 6_000;
    attack_in.lane_scores_q7 = [20, 10, 0, 0, 0, 0, 0, 0];
    attack_in.observations[0].lacuna_code = Lacuna::Interior.code();
    attack_in.observations[0].confidence_q7 = 100;
    attack_in.observations[1].lacuna_code = Lacuna::Exterior.code();
    attack_in.observations[1].confidence_q7 = 90;
    attack_in.observations[1].conflict_q7 = 40;
    attack_in.observations[2].lacuna_code = Lacuna::Exterior.code();
    attack_in.observations[2].confidence_q7 = 90;
    attack_in.observations[3].lacuna_code = Lacuna::Interior.code();
    attack_in.observations[3].confidence_q7 = 80;

    let dec = step_kernel(&topo, &policy, &mut state, &attack_in);
    assert!(dec.lane.is_selected());
    assert_eq!(dec.lane.primary_lane, 1);
    assert_eq!(dec.lane.drop_res.resolved_mask, 1 << 3);
    assert_ne!(dec.lane.drop_res.egress_blocked_mask & (1 << 2), 0);
    assert_ne!(dec.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
    assert!(dec.pulse.validate_invariants());

    // 2. Live EGRESS_SINK downgrade attack: attempting to imprint port 2 under
    //    `LENS_FLAG_EXTERIOR_AS_PREDICTED` must keep it strictly `Actual` (never `Predicted`),
    //    and direct `ChannelFace<Predicted>::from_observed_channels` / `abstract_upward` must reject
    //    it.
    let mut budget = StepBudget::new(4);
    let egress_res = unclassified_input(2, topo.ports[2], attack_in.observations[2]);
    let imprinted = project_port_input(&policy.contact_lens, &egress_res, &mut budget).unwrap();
    match imprinted {
        ProjectedChannel::Actual(act) => {
            assert!(act.abstract_upward(&mut budget, 1).is_none());
        }
        ProjectedChannel::Predicted(_) => {
            panic!("live EGRESS_SINK must never imprint as Predicted")
        }
    }
    let observed_channels = Unclassified::new(0b1111u16)
        .classify(Lacuna::Exterior)
        .unwrap();
    assert!(
        ChannelFace::<liminika_liminal::Predicted>::from_observed_channels(
            observed_channels,
            2,
            PolicyTag::new(POLICY_TAG_EGRESS_SINK),
            0,
            80,
            0,
            &mut budget
        )
        .is_none()
    );

    // 3. Clean non-secret turn: reading ONLY clean port 3 and writing egress port 2 succeeds.
    let mut clean_in = KernelInput::empty();
    clean_in.scope = ScopeFrame::new(1 << 3, 1 << 3, 1 << 2);
    clean_in.load_sample_q15 = 4_096;
    clean_in.observations[3].lacuna_code = Lacuna::Interior.code();
    clean_in.observations[3].confidence_q7 = 100;
    let clean_dec = step_kernel(&topo, &policy, &mut state, &clean_in);
    assert_eq!(clean_dec.lane.primary_lane, 0);
    assert_eq!(clean_dec.lane.drop_res.egress_blocked_mask, 0);
}

/// Scenario B: Physical resource telemetry & continuous decay domain.
///
/// Proves:
/// - Pressure spike contracts `ResourceBound` headroom and blocks irreversible actions.
/// - Chain `StepBudget` is independent per turn (never leaks stale exhaustion across turns).
/// - `KernelMode::Strict` stays silent on residual echo, while `KernelMode::Residual` fires a finite
///   consumptive tail and settles cleanly without self-oscillation.
#[test]
fn scenario_b_physical_telemetry_two_clocks_and_strict_vs_residual_modes() {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 4;
    for port in topo.ports.iter_mut().take(4) {
        *port = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
    }
    topo.recompute_masks();
    topo.lane_count = 4;
    for (l, lane) in topo.lanes.iter_mut().enumerate().take(4) {
        *lane = LaneSpec::new(1 << l, 1 << l, 60 - (l as u8) * 5, 0);
    }

    let bound_spec = PhysicalBoundSpec::new(20_000, 2_000, 2, 16, 48);
    let base_lens = ContactLens::open(0xAA_BB_CC_DD, LENS_FLAG_EXTERIOR_AS_PREDICTED);

    let strict_policy = KernelPolicy {
        bound_spec,
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 20, 0),
        contact_lens: base_lens,
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 3,
    };
    let echo_policy = KernelPolicy {
        residual: ResidualPolicy::new(KernelMode::Residual, 2, 20, 0),
        ..strict_policy
    };

    // 1. Pressure spike contracts ResourceBound headroom, then recovers on nominal load.
    let mut state = KernelState::new(8_000, 0);
    let mut spike_in = KernelInput::empty();
    spike_in.scope = ScopeFrame::new(1, 0b1111, 0b1111);
    spike_in.load_sample_q15 = 32_768; // 12_768 over ceiling -> -49 headroom per turn
    spike_in.observations[0].lacuna_code = Lacuna::Exterior.code();
    spike_in.observations[0].confidence_q7 = 80;
    spike_in.observations[0].conflict_q7 = 70;
    spike_in.observations[0].locality_sig = 0xAA_BB_CC_DD;

    let d1 = step_kernel(&topo, &strict_policy, &mut state, &spike_in);
    let d2 = step_kernel(&topo, &strict_policy, &mut state, &spike_in);
    let d3 = step_kernel(&topo, &strict_policy, &mut state, &spike_in);
    assert!(d1.pulse.headroom_q7 > d2.pulse.headroom_q7);
    assert!(d2.pulse.headroom_q7 > d3.pulse.headroom_q7);
    assert!(d3.lane.is_selected());
    assert!(!state.resource_bound.permit_irreversible(bound_spec));
    // Strict mode MUST keep residual echo completely silent even after heavy conflict deposits.
    assert_eq!(d1.emitted_residual_q7, 0);
    assert_eq!(d2.emitted_residual_q7, 0);
    assert_eq!(d3.emitted_residual_q7, 0);

    // Next turn uses fresh StepBudget (never leaked from prior turn) while ResourceBound recovers.
    let mut calm_in = KernelInput::empty();
    calm_in.scope = ScopeFrame::new(1, 0b1111, 0b1111);
    calm_in.load_sample_q15 = 10_000;
    calm_in.observations[0].lacuna_code = Lacuna::Interior.code();
    calm_in.observations[0].confidence_q7 = 90;
    let rec = step_kernel(&topo, &strict_policy, &mut state, &calm_in);
    assert!(rec.pulse.headroom_q7 > d3.pulse.headroom_q7);
    assert_eq!(rec.budget_remaining, strict_policy.step_budget_limit);

    // 2. Residual mode: single conflict impulse produces finite consumptive residual tail, then settles
    //    strictly to 0 with zero self-oscillation.
    let mut echo_state = KernelState::new(8_000, 0);
    let mut impulse_in = calm_in;
    impulse_in.observations[0].lacuna_code = Lacuna::Exterior.code();
    impulse_in.observations[0].conflict_q7 = 80;
    impulse_in.observations[0].locality_sig = 0xAA_BB_CC_DD;

    let first_echo = step_kernel(&topo, &echo_policy, &mut echo_state, &impulse_in);
    assert!(first_echo.emitted_residual_q7 > 0);

    let mut tail_fires = 0usize;
    let mut prev_emit = first_echo.emitted_residual_q7;
    for _ in 0..32 {
        let next = step_kernel(&topo, &echo_policy, &mut echo_state, &calm_in);
        if next.emitted_residual_q7 > 0 {
            assert!(next.emitted_residual_q7 < prev_emit);
            prev_emit = next.emitted_residual_q7;
            tail_fires += 1;
        }
    }
    assert!((1..10).contains(&tail_fires));
    assert!(echo_state.residual_trace.is_settled());
}

/// Scenario C: Multi-sensor weak signal corroboration domain.
///
/// Two unconfirmed `Predicted` anomaly sensors (thermal + vibration) refine into a common
/// [`ChannelFace`] via `SyntheticPair::synthesize_predicted`, bridge against an `Actual` calibrated
/// reference anchor via `ProvisionalLink`, and after `verify()` obtain `Action` clearance while
/// `Commit` remains refused due to `UNTRUSTED_IN`.
#[test]
fn scenario_c_multi_sensor_weak_signal_corroboration() {
    let policy = JunctionPolicy::with_egress_triad();
    let mut budget = StepBudget::new(6);
    let shared_sig = 0x42_77_99_11u32;

    // Two weak exterior anomaly sensors (thermal = port 0, vibration = port 1) imprinted as Predicted.
    let lens = ContactLens::open(shared_sig, LENS_FLAG_EXTERIOR_AS_PREDICTED);
    let sensor_spec = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );

    let mut obs_thermal = PortObservation::unobserved();
    obs_thermal.lacuna_code = Lacuna::Exterior.code();
    obs_thermal.confidence_q7 = 48;
    obs_thermal.conflict_q7 = 36;
    obs_thermal.locality_sig = 0x42_77_00_00; // bands 2 & 3 match

    let mut obs_vibration = PortObservation::unobserved();
    obs_vibration.lacuna_code = Lacuna::Exterior.code();
    obs_vibration.confidence_q7 = 52;
    obs_vibration.deficit_q7 = 28;
    obs_vibration.locality_sig = 0x42_77_99_00; // bands 1, 2 & 3 match

    let res_t = unclassified_input(0, sensor_spec, obs_thermal);
    let res_v = unclassified_input(1, sensor_spec, obs_vibration);

    let ProjectedChannel::Predicted(pred_t) =
        project_port_input(&lens, &res_t, &mut budget).unwrap()
    else {
        panic!("expected Predicted thermal sensor cut");
    };
    let ProjectedChannel::Predicted(pred_v) =
        project_port_input(&lens, &res_v, &mut budget).unwrap()
    else {
        panic!("expected Predicted vibration sensor cut");
    };

    // Step 1: Predicted x Predicted -> SyntheticPair -> refined Predicted synthesis.
    let echo = match_synthetic_pair(&pred_t, &pred_v, &policy).unwrap();
    assert!(echo.info().overlap_bits >= MIN_OVERLAP_BITS);
    let sharpened = echo.synthesize_predicted(&mut budget, 2).unwrap();
    assert!(sharpened.raw().shape.channel_mask == echo.info().overlap_mask);

    // Step 2: Calibrated Actual reference anchor (port 2) bridges against the refined Predicted descriptor.
    let anchor = ChannelFace::actual(
        2,
        ChannelMaskSpec::new(sharpened.raw().shape.channel_mask, 0, MIN_OVERLAP_BITS).unwrap(),
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        110,
        shared_sig,
    )
    .unwrap();

    let bridged = match_provisional(&anchor, &sharpened, &policy).unwrap();
    // Corroboration 0 must fail closed.
    assert!(bridged.verify(0, &policy).is_none());

    // Step 3: Positive corroboration promotes ProvisionalLink -> VerifiedLink.
    let verified = bridged.verify(64, &policy).unwrap();

    // Action clearance succeeds (ephemeral alert/mitigation authorized)...
    let action_clearance = verified.mint_action_clearance(&policy);
    assert!(action_clearance.is_some());
    assert_eq!(action_clearance.unwrap().as_ref().left_channel, 2);

    // ...while Commit clearance stays refused because sensors carry UNTRUSTED_IN + EPHEMERAL.
    assert!(verified.mint_commit_clearance(&policy).is_none());
}
