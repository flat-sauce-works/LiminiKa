// name: src/core/tests/non_llm_core.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic non-LLM integration tests spanning `Lv.0 liminal -> Lv.1 kernel -> Lv.2 core`:
//! - Test 1: `step_kernel` -> non-saturating 16x64 composer bridge (calm skip, 0-bit union-veto
//!   leakage, monotonic headroom contraction, scale-monotonic non-saturation sweep)
//! - Test 2: 3-axis physical telemetry `BoundBank` + long-term `TraceBank` (spike/recovery,
//!   evaporation, pinned floor/eviction protection, energy-conserving recall)
//! - Test 3: `HorizonMap` cross-turn weak-signal discovery (`LatentEcho` -> quiet decay turns ->
//!   future `Actual` match -> `BridgedLink` -> `Action` clearance while `Commit` stays refused,
//!   plus automatic reaping of expired hypotheses)

use liminika_core::{
    BoundBank, ComposeRequest, HorizonMap, SLOT_COUNT, TraceBank, TraceDeposit, VECTOR_LEN,
    compose_from_decision, compose_signed_slots_16x64,
};
use liminika_kernel::{
    ContactLens, CutFace, CutShape, FULL_SIG_MASK, ImprintedCut, KernelInput, KernelMode,
    KernelPolicy, KernelState, LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH,
    LENS_FLAG_EXTERIOR_AS_PREDICTED, LaneSpec, MAX_LANES, MIN_OVERLAP_BITS, PORT_ROLE_ANCHOR,
    PORT_ROLE_HYPOTHESIS, PhysicalBoundSpec, PortSpec, ResonancePolicy, SYNTH_DOMAIN_BIT,
    SeamPolicy, SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS, imprint_resident,
    match_latent_echo, step_kernel, unmarked_resident,
};
use liminika_liminal::{
    Lacuna, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD,
    POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PolicyTag, PortObservation, RESTRICT_LOCAL_ONLY,
    RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, TagClause,
};

#[test]
fn test1_kernel_to_composer_calm_skip_zero_veto_leakage_and_monotonic_scaling() {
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
        PORT_ROLE_HYPOTHESIS,
    );
    topo.ports[2] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
    topo.ports[3] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.recompute_masks();
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    // Lane 0: Safe bypass-eligible lane (port 3) -> vector [+40; 64]
    // Lane 1: High-priority egress lane (port 2) -> sentinel vector [+127; 64] (must NEVER leak!)
    // Lane 2: Second safe local lane (port 0 + port 3) -> vector [-20; 64]
    topo.lane_count = 3;
    topo.lanes[0] = LaneSpec::new(1 << 3, 1 << 3, 50, LANE_FLAG_BYPASS_OK);
    topo.lanes[1] = LaneSpec::new(1 << 2, 1 << 2, 110, LANE_FLAG_EGRESS_PATH);
    topo.lanes[2] = LaneSpec::new((1 << 0) | (1 << 3), 1 << 3, 45, 0);
    assert!(topo.validate().is_ok());

    let mut lane_vecs = [[0i8; VECTOR_LEN]; MAX_LANES];
    lane_vecs[0] = [40i8; VECTOR_LEN];
    lane_vecs[1] = [127i8; VECTOR_LEN]; // Forbidden egress sentinel
    lane_vecs[2] = [-20i8; VECTOR_LEN];

    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(24_000, 1_024, 3, 8, 32),
        resonance: ResonancePolicy::new(KernelMode::Strict, 2, 16, 0),
        contact_lens: ContactLens::open(0x11_22_33_44, LENS_FLAG_EXTERIOR_AS_PREDICTED),
        seam_policy: SeamPolicy::with_egress_triad(),
        step_budget_limit: 4,
        max_k: 3,
    };

    // 1. Calm turn triggers early return -> composer skips completely (`None`).
    let mut calm_state = KernelState::new(4_096, 0);
    let mut calm_in = KernelInput::empty();
    calm_in.scope = ScopeFrame::new(1 << 3, 1 << 3, 1 << 3, 0);
    calm_in.load_sample_q15 = 4_096;
    calm_in.lane_scores_q7 = [80, 0, 0, 0, 0, 0, 0, 0];
    calm_in.observations[3].lacuna_code = Lacuna::Interior.code();
    calm_in.observations[3].confidence_q7 = 100;
    let calm_dec = step_kernel(&topo, &policy, &mut calm_state, &calm_in);
    assert!(calm_dec.early_calm_return);
    assert!(compose_from_decision(&calm_dec, &lane_vecs).is_none());

    // 2. 3-Way Turn-Taint attack turn: Lane 1 (egress sentinel +127) is vetoed while Lanes 0 & 2
    //    are legally adopted -> composed output must stay strictly within [-20, 40] (0-bit leak!).
    let mut state = KernelState::new(4_096, 0);
    let mut attack_in = KernelInput::empty();
    attack_in.scope = ScopeFrame::new(1 << 0, (1 << 0) | (1 << 1), 1 << 3, 0);
    attack_in.load_sample_q15 = 6_000;
    attack_in.lane_scores_q7 = [30, 15, 20, 0, 0, 0, 0, 0];
    attack_in.observations[0].lacuna_code = Lacuna::Interior.code();
    attack_in.observations[0].confidence_q7 = 100;
    attack_in.observations[1].lacuna_code = Lacuna::Exterior.code();
    attack_in.observations[1].confidence_q7 = 80;
    attack_in.observations[1].conflict_q7 = 40;
    attack_in.observations[3].lacuna_code = Lacuna::Interior.code();
    attack_in.observations[3].confidence_q7 = 100;

    let full_dec = step_kernel(&topo, &policy, &mut state, &attack_in);
    assert!(!full_dec.early_calm_return);
    assert_eq!(full_dec.ensemble.active_lane_mask & (1 << 1), 0);
    assert_eq!(full_dec.ensemble.lane_weights_q7[1], 0);
    let full_vec = compose_from_decision(&full_dec, &lane_vecs).unwrap();
    // Weighted blend of +40 (weight > 64) and -20 (weight < 64) stays strictly positive and <= 40.
    for &v in &full_vec.q7 {
        assert!((1..=40).contains(&v), "unexpected composed q7={v}");
    }

    // 3. Monotonic headroom contraction: spike load contracts headroom_q7 and shrinks |q15| output.
    let mut spike_in = attack_in;
    spike_in.load_sample_q15 = 32_768;
    let contracted_dec = step_kernel(&topo, &policy, &mut state, &spike_in);
    assert!(contracted_dec.pulse.headroom_q7 < full_dec.pulse.headroom_q7);
    let contracted_vec = compose_from_decision(&contracted_dec, &lane_vecs).unwrap();
    // Use single-lane check for strict monotonic amplitude scaling comparison.
    let mut single_policy = policy;
    single_policy.max_k = 1;
    let mut st_hi = KernelState::new(4_096, 0);
    let d_hi = step_kernel(&topo, &single_policy, &mut st_hi, &attack_in);
    let v_hi = compose_from_decision(&d_hi, &lane_vecs).unwrap();
    let d_lo = step_kernel(&topo, &single_policy, &mut st_hi, &spike_in);
    let v_lo = compose_from_decision(&d_lo, &lane_vecs).unwrap();
    assert!(v_lo.q15[0].abs() < v_hi.q15[0].abs());
    assert!(!contracted_vec.is_zero());

    // 4. Exhaustive non-saturation and sign-symmetry sweep across scales and extreme i8 values.
    let mut slots = [[0i8; VECTOR_LEN]; SLOT_COUNT];
    for (s, row) in slots.iter_mut().enumerate() {
        for (e, cell) in row.iter_mut().enumerate() {
            let val = ((s as i32) * 37 - (e as i32) * 19 + 11) % 256 - 128;
            *cell = val as i8;
        }
    }
    slots[0][0] = i8::MIN;
    slots[15][63] = i8::MIN;
    let mut prev_energy: i64 = 0;
    for scale in [1u8, 7, 32, 64, 97, 128] {
        let req = ComposeRequest {
            weights_q7: [128, 64, 32, 16, 8, 4, 2, 1, 99, 51, 27, 13, 7, 3, 1, 255],
            slot_count: 16,
            source_mask: 0xFFFF,
            pull_mask: 0x5555,
            reject_mask: 0xAAAA,
            global_scale_q7: scale,
        };
        let out = compose_signed_slots_16x64(&slots, &req);
        let energy: i64 = out.q15.iter().map(|&v| i64::from(v.abs())).sum();
        assert!(energy >= prev_energy);
        prev_energy = energy;
        for (&q7, &q15) in out.q7.iter().zip(out.q15.iter()) {
            assert!((-127..=127).contains(&q7));
            assert!((-32_512..=32_512).contains(&q15));
        }
    }
}

#[test]
fn test2_bound_bank_and_trace_bank_non_llm_multi_axis_telemetry() {
    // 3 physical axes: 0 = memory pressure, 1 = I/O latency, 2 = thermal envelope.
    let specs = [
        PhysicalBoundSpec::new(26_000, 2_000, 2, 12, 48),
        PhysicalBoundSpec::new(22_000, 1_500, 2, 12, 48),
        PhysicalBoundSpec::new(20_000, 1_000, 2, 10, 48),
    ];
    let mut bounds = BoundBank::new(specs, [8_000, 6_000, 5_000]).unwrap();
    let mut traces: TraceBank<4> = TraceBank::empty();

    // Seed 1 pinned baseline calibration event and 3 transient telemetry events.
    assert!(
        traces
            .deposit(TraceDeposit {
                id: 100,
                locality_sig: 0xDE_AD_BE_EF,
                policy_tag: PolicyTag::new(POLICY_TAG_PINNED_GUARD),
                restrict_mask: RESTRICT_PINNED,
                amount_q7: 90,
                floor_q7: 50,
            })
            .is_some()
    );
    for idx in 1..=3u32 {
        assert!(
            traces
                .deposit(TraceDeposit {
                    id: 100 + idx,
                    locality_sig: 0x10_20_30_00 | idx,
                    policy_tag: PolicyTag::NONE,
                    restrict_mask: 0,
                    amount_q7: (idx as u8) * 10,
                    floor_q7: 0,
                })
                .is_some()
        );
    }
    assert_eq!(traces.active_count(), 4);
    assert_eq!(traces.pinned_count(), 1);

    // Thermal spike on axis 2 contracts headroom and blocks irreversible operations.
    let s_spike = bounds.observe_all(&[12_000, 10_000, 32_768], &[false, false, false]);
    assert_eq!(s_spike.bottleneck_axis, 2);
    assert!(s_spike.has_wall_or_fault());
    assert!(!s_spike.allows_irreversible());
    assert!(s_spike.scale_width(4) < 4);

    // Inserting a 5th event must deterministically evict the weakest unpinned slot (id 101),
    // never touching pinned id 100.
    let slot_new = traces
        .deposit(TraceDeposit {
            id: 200,
            locality_sig: 0xAA_BB_CC_DD,
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
            amount_q7: 70,
            floor_q7: 0,
        })
        .unwrap();
    assert_eq!(traces.get(0).unwrap().id, 100);
    assert_eq!(traces.get(slot_new).unwrap().id, 200);

    // Run 30 calm turns: thermal axis recovers, all unpinned traces evaporate and auto-reclaim,
    // while pinned trace id 100 remains intact.
    for _ in 0..30 {
        let _ = bounds.observe_all(&[10_000, 8_000, 8_000], &[false, false, false]);
        let _ = traces.evaporate_all(2);
    }
    let s_recovered = bounds.summary();
    assert!(!s_recovered.has_wall_or_fault());
    assert!(s_recovered.allows_irreversible());
    assert_eq!(s_recovered.scale_width(4), 4);
    assert_eq!(traces.active_count(), 1);
    assert_eq!(traces.get(0).unwrap().id, 100);
    assert_eq!(traces.get(0).unwrap().trace.level_q7, 90);

    // Consumptive recall deducts energy down to protected floor 50 without erasing the record.
    let r1 = traces
        .recall_and_consume(0xDE_AD_00_00, FULL_SIG_MASK, 1, 25)
        .unwrap();
    assert_eq!(r1.emitted_q7, 90);
    assert_eq!(traces.get(0).unwrap().trace.level_q7, 65);
    let r2 = traces
        .recall_and_consume(0xDE_AD_00_00, FULL_SIG_MASK, 1, 25)
        .unwrap();
    assert_eq!(r2.emitted_q7, 65);
    assert_eq!(traces.get(0).unwrap().trace.level_q7, 50);
}

#[test]
fn test3_horizon_map_cross_turn_discovery_and_expiration() {
    let policy = SeamPolicy::with_egress_triad();
    let shared_sig = 0x55_66_77_88u32;
    let lens = ContactLens::open(shared_sig, LENS_FLAG_EXTERIOR_AS_PREDICTED);
    let sensor_spec = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_HYPOTHESIS,
    );

    // Turn t = 1: Two weak Predicted anomaly sensors form a sharpened LatentEcho (SYNTH_DOMAIN_BIT)
    // and enter HorizonMap because no calibrated Actual reference has arrived yet.
    let mut obs_a = PortObservation::unobserved();
    obs_a.lacuna_code = Lacuna::Exterior.code();
    obs_a.confidence_q7 = 64;
    obs_a.conflict_q7 = 40;
    obs_a.locality_sig = 0x55_66_00_00;

    let mut obs_b = PortObservation::unobserved();
    obs_b.lacuna_code = Lacuna::Exterior.code();
    obs_b.confidence_q7 = 60;
    obs_b.deficit_q7 = 30;
    obs_b.locality_sig = 0x55_66_77_00;

    let mut budget = StepBudget::new(6);
    let ImprintedCut::Predicted(pred_a) = imprint_resident(
        &lens,
        &unmarked_resident(0, sensor_spec, obs_a),
        &mut budget,
    )
    .unwrap() else {
        panic!("expected Predicted sensor A");
    };
    let ImprintedCut::Predicted(pred_b) = imprint_resident(
        &lens,
        &unmarked_resident(1, sensor_spec, obs_b),
        &mut budget,
    )
    .unwrap() else {
        panic!("expected Predicted sensor B");
    };

    let echo = match_latent_echo(&pred_a, &pred_b, &policy).unwrap();
    let synth = echo.synthesize_predicted(&mut budget, 2).unwrap();
    assert_ne!(synth.raw().domain_id & SYNTH_DOMAIN_BIT, 0);

    let mut horizon: HorizonMap<8> = HorizonMap::empty();
    assert!(horizon.retain_predicted(synth, 1));
    assert_eq!(horizon.len(), 1);

    // Turns t = 2..=4: Quiet unrelated turns decay energy without losing the hypothesis.
    for _ in 0..3 {
        assert_eq!(horizon.tick_decay(2), 0);
    }
    assert_eq!(horizon.len(), 1);
    let energy_after_decay = horizon.get(0).unwrap().trace.level_q7;
    assert!(energy_after_decay < synth.raw().energy_q7 && energy_after_decay > 0);

    // Turn t = 5: A calibrated Actual anchor arrives on matching cut channels -> cross-turn match!
    let anchor = CutFace::actual(
        4,
        CutShape::new(synth.raw().shape.channel_mask, 0, MIN_OVERLAP_BITS).unwrap(),
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        110,
        shared_sig,
    )
    .unwrap();
    let hit = horizon.probe_actual(&anchor, &policy).unwrap();
    assert_eq!(hit.born_epoch, 1);
    assert_eq!(hit.remaining_energy_q7, energy_after_decay);
    assert!(horizon.is_empty());

    // Explicit verification grants Action clearance while Commit stays refused (UNTRUSTED_IN).
    let verified = hit.link.verify(64, &policy).unwrap();
    assert!(verified.mint_action_clearance(&policy).is_some());
    assert!(verified.mint_commit_clearance(&policy).is_none());

    // Expiration proof: a hypothesis left unattended decays to 0 and never false-triggers later.
    assert!(horizon.retain_predicted(synth, 10));
    let mut reaped_total = 0usize;
    for _ in 0..64 {
        reaped_total += horizon.tick_decay(2);
    }
    assert_eq!(reaped_total, 1);
    assert!(horizon.is_empty());
    assert!(horizon.probe_actual(&anchor, &policy).is_none());
}
