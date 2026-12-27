// name: substrate/abstraction/core/tests/non_llm_core.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic non-LLM integration tests spanning `Lv.0 liminal -> Lv.1 kernel -> Lv.2 core`:
//! - Test 1: `step_kernel` -> non-saturating 64B vector scaler bridge (nominal skip, 0-bit veto
//!   leakage, monotonic headroom contraction, scale-monotonic non-saturation sweep)
//! - Test 2: 3-axis physical telemetry `BoundBank` + long-term `TraceBank` (spike/recovery,
//!   decay, pinned floor/eviction protection, energy-conserving recall)
//! - Test 3: 3-section reversible paging roundtrip (`KernelState`, `BoundBank`, `TraceBank`)

use liminika_core::{
    BoundBank, TraceBank, TraceDeposit, VECTOR_LEN, is_valid_section_kind, scale_authorized,
    scale_vector_64_q7,
};
use liminika_kernel::{
    ContactLens, FULL_SIG_MASK, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec, MAX_LANES, PORT_ROLE_ANCHOR,
    PORT_ROLE_TEMPORAL, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology,
    TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    Lacuna, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD,
    POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PolicyTag, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
    RESTRICT_PINNED, ScopeFrame, ScopeMasks, TagClause,
};

#[test]
fn test1_kernel_to_scaler_nominal_skip_zero_veto_leakage_and_monotonic_scaling() {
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

    // Lane 0: Safe bypass-eligible lane (port 3) -> vector [+40; 64]
    // Lane 1: High-priority egress lane (port 2) -> sentinel vector [+127; 64] (must never leak).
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
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
        contact_lens: ContactLens::open(0x11_22_33_44, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 4,
    };

    // 1. Nominal turn triggers early return -> composer skips completely (`None`).
    let mut nominal_state = KernelState::new(4_096, 0);
    let mut nominal_in = KernelInput::empty();
    nominal_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1 << 3,
        read: 1 << 3,
        write: 1 << 3,
    });
    nominal_in.load_sample_q15 = 4_096;
    nominal_in.lane_scores_q7 = [80, 0, 0, 0, 0, 0, 0, 0];
    nominal_in.observations[3].lacuna_code = Lacuna::Interior.code();
    nominal_in.observations[3].confidence_q7 = 100;
    let nominal_dec = step_kernel(&topo, &policy, &mut nominal_state, &nominal_in);
    assert!(nominal_dec.early_nominal_return);
    assert!(nominal_dec.action_clearance().is_none());

    // 2. 3-Way Turn-Taint attack turn: Lane 1 (egress sentinel +127) is vetoed while Lane 0
    //    is legally adopted as the single best safe lane -> composed output must equal +40 (0-bit leak).
    let mut state = KernelState::new(4_096, 0);
    let mut attack_in = KernelInput::empty();
    attack_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1 << 0,
        read: (1 << 0) | (1 << 1),
        write: 1 << 3,
    });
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
    assert!(!full_dec.early_nominal_return);
    assert!(full_dec.lane.is_selected());
    assert_eq!(full_dec.lane.primary_lane, 0);
    assert_eq!(full_dec.lane.active_lane_mask & (1 << 1), 0);
    let full_clearance = full_dec
        .action_clearance()
        .expect("verified anchor junction must mint Action clearance");
    // Even presenting a foreign Action clearance against a nominal decision fails closed (`None`).
    assert!(scale_authorized(full_clearance, &nominal_dec, &lane_vecs).is_none());
    let full_vec = scale_authorized(full_clearance, &full_dec, &lane_vecs).unwrap();
    // Single best safe lane (Lane 0: +40) at full headroom stays exact +40 with zero egress leakage.
    for &v in &full_vec.q7 {
        assert_eq!(v, 40, "unexpected composed q7={v}");
    }

    // 2B. Clean verified junction turn mints Action clearance and authorizes `scale_authorized`.
    let mut clean_state = KernelState::new(4_096, 0);
    let mut clean_in = KernelInput::empty();
    clean_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 1 << 3,
        read: (1 << 0) | (1 << 3),
        write: 1 << 3,
    });
    clean_in.load_sample_q15 = 4_096;
    clean_in.observations[0].lacuna_code = Lacuna::Exterior.code();
    clean_in.observations[0].confidence_q7 = 90;
    clean_in.observations[0].locality_sig = 0x11_22_33_44;
    clean_in.observations[3].lacuna_code = Lacuna::Interior.code();
    clean_in.observations[3].confidence_q7 = 100;
    clean_in.observations[3].locality_sig = 0x11_22_33_44;
    let auth_lens_policy = KernelPolicy {
        contact_lens: ContactLens::open(0x11_22_33_44, 0),
        ..policy
    };
    let auth_dec = step_kernel(&topo, &auth_lens_policy, &mut clean_state, &clean_in);
    let action_c = auth_dec
        .action_clearance()
        .expect("verified Actual x Actual junction must mint Action clearance");
    let auth_vec = scale_authorized(action_c, &auth_dec, &lane_vecs).unwrap();
    assert!(!auth_vec.is_zero());

    // 3. Monotonic headroom contraction: spike load contracts headroom_q7 and shrinks |q15| output.
    let mut spike_in = attack_in;
    spike_in.load_sample_q15 = 32_768;
    let contracted_dec = step_kernel(&topo, &policy, &mut state, &spike_in);
    assert!(contracted_dec.pulse.headroom_q7 < full_dec.pulse.headroom_q7);
    let contracted_vec = scale_authorized(
        contracted_dec
            .action_clearance()
            .expect("contracted turn still carries verified anchor junction"),
        &contracted_dec,
        &lane_vecs,
    )
    .unwrap();
    // Single-lane strict monotonic amplitude scaling comparison.
    let mut st_hi = KernelState::new(4_096, 0);
    let d_hi = step_kernel(&topo, &policy, &mut st_hi, &attack_in);
    let v_hi = scale_authorized(d_hi.action_clearance().unwrap(), &d_hi, &lane_vecs).unwrap();
    let d_lo = step_kernel(&topo, &policy, &mut st_hi, &spike_in);
    let v_lo = scale_authorized(d_lo.action_clearance().unwrap(), &d_lo, &lane_vecs).unwrap();
    assert!(v_lo.q15[0].abs() < v_hi.q15[0].abs());
    assert!(!contracted_vec.is_zero());

    // 4. Exhaustive non-saturation and sign-symmetry sweep across scales and extreme i8 values.
    let mut vec = [0i8; VECTOR_LEN];
    for (e, cell) in vec.iter_mut().enumerate() {
        let val = ((e as i32) * 37 - 19 + 11) % 256 - 128;
        *cell = val as i8;
    }
    vec[0] = i8::MIN;
    vec[63] = i8::MIN;
    let mut prev_energy: i64 = 0;
    for scale in [1u8, 7, 32, 64, 97, 128] {
        let out = scale_vector_64_q7(&vec, scale);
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
    assert!(s_spike.has_ceiling_or_fault());
    assert!(!s_spike.allows_irreversible());
    assert!(s_spike.min_headroom_q7 < 128);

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

    // Run 30 nominal turns: thermal axis recovers, all unpinned traces decay and auto-reclaim,
    // while pinned trace id 100 remains intact.
    for _ in 0..30 {
        let _ = bounds.observe_all(&[10_000, 8_000, 8_000], &[false, false, false]);
        let _ = traces.decay_all(2);
    }
    let s_recovered = bounds.summary();
    assert!(!s_recovered.has_ceiling_or_fault());
    assert!(s_recovered.allows_irreversible());
    assert_eq!(s_recovered.min_headroom_q7, 128);
    assert_eq!(traces.active_count(), 1);
    assert_eq!(traces.get(0).unwrap().id, 100);
    assert_eq!(traces.get(0).unwrap().trace.level_q7, 90);

    // Consumptive recall deducts energy down to protected floor 50 without erasing the record.
    let r1 = traces
        .recall_and_consume(0xDE_AD_00_00, FULL_SIG_MASK, 1, 25, 0, 0)
        .unwrap();
    assert_eq!(r1.emitted_q7, 90);
    assert_eq!(traces.get(0).unwrap().trace.level_q7, 65);
    let r2 = traces
        .recall_and_consume(0xDE_AD_00_00, FULL_SIG_MASK, 1, 25, 0, 0)
        .unwrap();
    assert_eq!(r2.emitted_q7, 65);
    assert_eq!(traces.get(0).unwrap().trace.level_q7, 50);
}

#[test]
fn test3_reserved_section_kinds_rejected_and_three_section_reversible_paging() {
    assert!(is_valid_section_kind(1));
    assert!(is_valid_section_kind(2));
    assert!(is_valid_section_kind(3));
    assert!(is_valid_section_kind(4));
    assert!(!is_valid_section_kind(5));
    assert!(!is_valid_section_kind(6));

    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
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
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, 0);

    let spec0 = PhysicalBoundSpec::new(24_000, 2_000, 2, 8, 32);
    let spec1 = PhysicalBoundSpec::new(20_000, 1_500, 2, 8, 32);
    let policy = KernelPolicy {
        bound_spec: spec0,
        residual: ResidualPolicy::new(KernelMode::Residual, 2, 4, 2),
        contact_lens: ContactLens::open(0x12_34_56_78, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 8,
    };

    // 1. Run all three state sections into non-trivial active states.
    let mut kstate_live = KernelState::new(8_000, 2);
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b10,
        read: 0b11,
        write: 0,
    });
    input.load_sample_q15 = 30_000;
    input.observations[0].lacuna_code = Lacuna::Interior.code();
    input.observations[0].confidence_q7 = 100;
    input.observations[1].lacuna_code = Lacuna::Exterior.code();
    input.observations[1].confidence_q7 = 72;
    input.observations[1].conflict_q7 = 48;
    input.observations[1].locality_sig = 0x12_34_56_78;
    let _ = step_kernel(&topo, &policy, &mut kstate_live, &input);
    let _ = step_kernel(&topo, &policy, &mut kstate_live, &input);

    let mut bbank_live = BoundBank::new([spec0, spec1], [8_000, 8_000]).unwrap();
    let _ = bbank_live.observe_all(&[29_000, 12_000], &[false, true]);

    let mut tbank_live: TraceBank<4> = TraceBank::empty();
    let _ = tbank_live.deposit(TraceDeposit {
        id: 1,
        locality_sig: 0xAA_BB_CC_DD,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
        amount_q7: 2,
        floor_q7: 0,
    });
    let _ = tbank_live.deposit(TraceDeposit {
        id: 2,
        locality_sig: 0x12_34_56_78,
        policy_tag: PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
        restrict_mask: RESTRICT_PINNED | RESTRICT_LOCAL_ONLY,
        amount_q7: 90,
        floor_q7: 16,
    });
    for _ in 0..3 {
        let _ = tbank_live.decay_all(2);
    }
    let _ = tbank_live
        .recall_and_consume(0x12_34_00_00, FULL_SIG_MASK, 1, 20, 0, 0)
        .unwrap();

    // 2. Page-out -> verified fail-closed page-in across all three state sections.
    let mut kstate_restored = KernelState::from_verified_parts(
        kstate_live.epoch_id,
        kstate_live.resource_bound,
        kstate_live.residual_trace,
    )
    .unwrap();
    let mut bbank_restored =
        BoundBank::from_parts(*bbank_live.specs(), *bbank_live.as_slice()).unwrap();
    let mut tbank_restored: TraceBank<4> = TraceBank::empty();
    for i in 0..4 {
        assert!(tbank_restored.restore_slot(i, *tbank_live.get(i).unwrap()));
    }

    assert_eq!(kstate_restored, kstate_live);
    assert_eq!(bbank_restored, bbank_live);
    assert_eq!(tbank_restored, tbank_live);

    // 3. Continued execution on original and restored state sections must match bit-for-bit.
    input.load_sample_q15 = 10_000;
    let d_live = step_kernel(&topo, &policy, &mut kstate_live, &input);
    let d_rest = step_kernel(&topo, &policy, &mut kstate_restored, &input);
    assert_eq!(d_live, d_rest);
    assert_eq!(kstate_live, kstate_restored);

    assert_eq!(
        bbank_live.observe_all(&[10_000, 10_000], &[false, false]),
        bbank_restored.observe_all(&[10_000, 10_000], &[false, false])
    );
    assert_eq!(bbank_live, bbank_restored);

    assert_eq!(tbank_live.decay_all(2), tbank_restored.decay_all(2));
    assert_eq!(tbank_live, tbank_restored);
}
