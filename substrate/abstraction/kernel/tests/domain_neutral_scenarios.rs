// name: substrate/abstraction/kernel/tests/domain_neutral_scenarios.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic integration tests proving `Lv.0 liminal -> Lv.1 kernel` operates
//! cleanly across unrelated physical, security, and multi-sensor control domains:
//! - Scenario A: System control & secret isolation (3-Way Turn-Taint TCAM + EGRESS_SINK guard)
//! - Scenario B: Physical resource telemetry & continuous decay (2-clock bound vs budget + modes)
//! - Scenario C: Multi-sensor signal corroboration (verified junction -> Action clearance;
//!   Commit refused on UNTRUSTED_IN)

use liminika_kernel::{
    ChannelFace, ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec, MIN_OVERLAP_BITS, PORT_ROLE_ANCHOR,
    PORT_ROLE_TEMPORAL, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology,
    TOPOLOGY_FLAG_ALLOW_BYPASS, project_port_input, step_kernel, unclassified_input,
};
use liminika_liminal::{
    Lacuna, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD,
    POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_POLICY_VETO, PolicyTag, PortObservation,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, ScopeMasks, TagClause,
};

/// Scenario A: System control & secret isolation domain.
///
/// Ports:
/// - Port 0: Local confined space (`SECRET | LOCAL_ONLY`, `RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS`)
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
        contact_lens: ContactLens::open(0x11_22_33_44, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 4,
    };
    let mut state = KernelState::new(4_096, 0);

    // 1. 3-Way Turn-Taint attack: turn reads confined space (0) + untrusted webhook (1), and Lane 0
    //    (higher score) tries to emit to network egress (2). Must veto Lane 0 and fall back to Lane 1.
    let mut attack_in = KernelInput::empty();
    attack_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1 << 0,
        read: (1 << 0) | (1 << 1),
        write: 1 << 3,
    });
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

    // 2. Direct step_kernel pairing of tainted secret+untrusted with egress must be vetoed
    //    fail-closed and mint zero Action or Commit clearances.
    let egress_res = unclassified_input(2, topo.ports[2], attack_in.observations[2]);
    let egress_face = project_port_input(&policy.contact_lens, &egress_res).unwrap();
    let _secret_face = ChannelFace::new(
        0,
        egress_face.raw().shape,
        PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN),
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        80,
        0,
    )
    .unwrap();
    let mut triad_in = KernelInput::empty();
    triad_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: (1 << 0) | (1 << 2),
        read: (1 << 0) | (1 << 1),
        write: 1 << 2,
    });
    triad_in.load_sample_q15 = 4_096;
    triad_in.observations[0].lacuna_code = Lacuna::Exterior.code();
    triad_in.observations[0].confidence_q7 = 90;
    triad_in.observations[0].conflict_q7 = 40;
    triad_in.observations[1].lacuna_code = Lacuna::Exterior.code();
    triad_in.observations[1].confidence_q7 = 90;
    triad_in.observations[1].conflict_q7 = 40;
    triad_in.observations[2].lacuna_code = Lacuna::Exterior.code();
    triad_in.observations[2].confidence_q7 = 90;
    triad_in.observations[2].conflict_q7 = 40;
    let triad_dec = step_kernel(&topo, &policy, &mut state, &triad_in);
    assert!(triad_dec.action_clearance().is_none());
    assert!(triad_dec.commit_clearance().is_none());
    assert!(triad_dec.junctions.vetoed_pairs > 0);

    // 3. Clean non-secret turn: reading ONLY clean port 3 and writing egress port 2 succeeds.
    let mut clean_in = KernelInput::empty();
    clean_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1 << 3,
        read: 1 << 3,
        write: 1 << 2,
    });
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
/// - `KernelMode::Strict` stays silent on residual signal, while `KernelMode::Residual` fires a finite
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
    let base_lens = ContactLens::open(0xAA_BB_CC_DD, 0);

    let strict_policy = KernelPolicy {
        bound_spec,
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 20, 0),
        contact_lens: base_lens,
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 3,
    };
    let residual_policy = KernelPolicy {
        residual: ResidualPolicy::new(KernelMode::Residual, 2, 20, 0),
        ..strict_policy
    };

    // 1. Pressure spike contracts ResourceBound headroom, then recovers on nominal load.
    let mut state = KernelState::new(8_000, 0);
    let mut spike_in = KernelInput::empty();
    spike_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1,
        read: 0b1111,
        write: 0b1111,
    });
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
    // Strict mode MUST keep residual signal completely silent even after heavy conflict deposits.
    assert_eq!(d1.emitted_residual_q7, 0);
    assert_eq!(d2.emitted_residual_q7, 0);
    assert_eq!(d3.emitted_residual_q7, 0);

    // Next turn uses fresh StepBudget (never leaked from prior turn) while ResourceBound recovers.
    let mut nominal_in = KernelInput::empty();
    nominal_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1,
        read: 0b1111,
        write: 0b1111,
    });
    nominal_in.load_sample_q15 = 10_000;
    nominal_in.observations[0].lacuna_code = Lacuna::Interior.code();
    nominal_in.observations[0].confidence_q7 = 90;
    let rec = step_kernel(&topo, &strict_policy, &mut state, &nominal_in);
    assert!(rec.pulse.headroom_q7 > d3.pulse.headroom_q7);
    assert_eq!(rec.budget_remaining, strict_policy.step_budget_limit);

    // 2. Residual mode: single conflict impulse produces finite consumptive residual tail, then settles
    //    strictly to 0 with zero self-oscillation.
    let mut residual_state = KernelState::new(8_000, 0);
    let mut impulse_in = nominal_in;
    impulse_in.observations[0].lacuna_code = Lacuna::Exterior.code();
    impulse_in.observations[0].conflict_q7 = 80;
    impulse_in.observations[0].locality_sig = 0xAA_BB_CC_DD;

    let first_residual = step_kernel(&topo, &residual_policy, &mut residual_state, &impulse_in);
    assert!(first_residual.emitted_residual_q7 > 0);

    let mut tail_fires = 0usize;
    let mut prev_emit = first_residual.emitted_residual_q7;
    for _ in 0..32 {
        let next = step_kernel(&topo, &residual_policy, &mut residual_state, &nominal_in);
        if next.emitted_residual_q7 > 0 {
            assert!(next.emitted_residual_q7 < prev_emit);
            prev_emit = next.emitted_residual_q7;
            tail_fires += 1;
        }
    }
    assert!((1..10).contains(&tail_fires));
    assert!(residual_state.residual_trace.is_settled());
}

/// Scenario C: Multi-sensor signal corroboration domain.
///
/// Two untrusted exterior anomaly sensors (thermal + vibration) project through `ContactLens` and
/// corroborate against a calibrated reference anchor inside `step_kernel`, obtaining `Action`
/// clearance while `Commit` remains refused due to `UNTRUSTED_IN`.
#[test]
fn scenario_c_multi_sensor_weak_signal_corroboration() {
    let shared_sig = 0x42_77_99_11u32;
    let mut topo = SpaceTopology::empty();
    topo.port_count = 3;
    topo.lane_count = 1;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    topo.ports[2] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.lanes[0] = LaneSpec::new(0b111, 0b111, 80, LANE_FLAG_BYPASS_OK);
    topo.recompute_masks();

    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
        contact_lens: ContactLens::open(shared_sig, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 4,
    };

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

    let mut obs_anchor = PortObservation::unobserved();
    obs_anchor.lacuna_code = Lacuna::Exterior.code();
    obs_anchor.confidence_q7 = 110;
    obs_anchor.conflict_q7 = 48;
    obs_anchor.locality_sig = shared_sig;

    let res_t = unclassified_input(0, topo.ports[0], obs_thermal);
    let res_v = unclassified_input(1, topo.ports[1], obs_vibration);
    let face_t = project_port_input(&policy.contact_lens, &res_t).unwrap();
    let face_v = project_port_input(&policy.contact_lens, &res_v).unwrap();
    assert!(
        face_t
            .raw()
            .shape
            .overlap(face_v.raw().shape)
            .is_some_and(|m| m.count_ones() >= u32::from(MIN_OVERLAP_BITS))
    );

    let mut state = KernelState::new(0, 0);
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b111,
        read: 0b111,
        write: 0,
    });
    input.observations[0] = obs_thermal;
    input.observations[1] = obs_vibration;
    input.observations[2] = obs_anchor;

    let mut dec = step_kernel(&topo, &policy, &mut state, &input);
    // Action clearance succeeds (ephemeral alert/mitigation authorized)...
    let action_clearance = dec.take_action_clearance();
    assert!(action_clearance.is_some());
    assert!(action_clearance.unwrap().as_ref().overlap_bits >= MIN_OVERLAP_BITS);

    // ...while Commit clearance stays refused because sensors carry UNTRUSTED_IN.
    assert!(dec.take_commit_clearance().is_none());
}
