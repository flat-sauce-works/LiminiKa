// name: substrate/abstraction/kernel/src/step_tests.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unit tests for the single-path `step_kernel` arbitration pipeline (`CELL-11` veto witness).

#![cfg(test)]

use crate::bound::PhysicalBoundSpec;
use crate::contact::ContactLens;
use crate::invariants::{
    KERNEL_STATE_RESERVED_LEN, LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, PORT_ROLE_ANCHOR,
    PORT_ROLE_TEMPORAL, PORT_ROLE_TIMELESS, PORT_ROLE_TOPOLOGY_VIEW, TOPOLOGY_FLAG_ALLOW_BYPASS,
    TOPOLOGY_FLAG_TIMELESS,
};
use crate::junction::JunctionPolicy;
use crate::step::*;
use crate::topology::{
    KernelMode, LaneSpec, PortSpec, ResidualPolicy, SpaceTopology, ValidatedTopology,
};
use liminika_liminal::{
    AgeEpochs, CLEARANCE_CODE_OBSERVED, Lacuna, LogicalEpoch, MAX_PORTS, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
    PORT_OBS_FLAG_VETOED, PULSE_FLAG_CLOCK_DRIFT, PULSE_FLAG_CROSS_KIND_TENSION, PULSE_FLAG_FAULT,
    PULSE_FLAG_JUNCTION_ACTIVE, PULSE_FLAG_POLICY_VETO, PULSE_FLAG_TIMELESS,
    PULSE_FLAG_TOPOLOGY_VIEW, PULSE_TRIGGER_FAULT, PULSE_TRIGGER_JUNCTION_RESOLVED,
    PULSE_TRIGGER_POLICY_VETO, PolicyClause, PolicyTag, PortObservation, Q7_MAX, Q7_UNIT, Q15_UNIT,
    RESTRICT_EPHEMERAL, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame,
    ScopeMasks, TagClause, TensionKind,
};

fn mk_topo(flags: u8, ports: &[PortSpec], lanes: &[LaneSpec]) -> SpaceTopology {
    let mut t = SpaceTopology::empty();
    t.flags = flags;
    t.port_count = ports.len() as u8;
    for (i, &p) in ports.iter().enumerate() {
        t.ports[i] = p;
    }
    t.recompute_masks();
    t.lane_count = lanes.len() as u8;
    for (i, &l) in lanes.iter().enumerate() {
        t.lanes[i] = l;
    }
    t
}

fn mk_pol(sig: u32, budget: u8) -> KernelPolicy {
    KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
        contact_lens: ContactLens::open(sig, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: budget,
    }
}

fn set_obs(inp: &mut KernelInput, idx: usize, lac: Lacuna, conf: u8, sig: u32) {
    inp.observations[idx].lacuna_code = lac.code();
    inp.observations[idx].confidence_q7 = conf;
    inp.observations[idx].locality_sig = sig;
}

fn pt(tag: u8, restrict: u8, role: u8) -> PortSpec {
    PortSpec::new(PolicyTag::new(tag), restrict, role)
}

fn mk_in(focus: u16, obs: u16, wr: u16) -> KernelInput {
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: focus,
        read: obs,
        write: wr,
    });
    inp
}

fn step_fresh(t: &SpaceTopology, p: &KernelPolicy, i: &KernelInput) -> KernelDecision {
    step_kernel(t, p, &mut KernelState::new(4_096, 0), i)
}

#[test]
fn kernel_state_from_verified_parts_roundtrips_and_rejects_invalid_state() {
    let spec = PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32);
    let mut live = KernelState::new(8_192, 4);
    live.epoch_id = LogicalEpoch::new(42);
    live.resource_bound.observe_load(spec, 30_000, false);
    live.residual_trace.deposit(50);

    let restored =
        KernelState::from_verified_parts(live.epoch_id, live.resource_bound, live.residual_trace);
    assert_eq!(restored.unwrap(), live);

    let rej =
        |b, t| assert!(KernelState::from_verified_parts(LogicalEpoch::new(1), b, t).is_none());
    let mut bad_bound = live.resource_bound;
    bad_bound.status_flags |= crate::invariants::BOUND_FLAG_FAULT;
    bad_bound.headroom_q7 = 10;
    rej(bad_bound, live.residual_trace);

    let mut over_bound = live.resource_bound;
    over_bound.headroom_q7 = Q7_UNIT + 1;
    rej(over_bound, live.residual_trace);

    let mut bad_trace = live.residual_trace;
    (bad_trace.floor_q7, bad_trace.level_q7) = (60, 10);
    rej(live.resource_bound, bad_trace);

    for idx in 0..KERNEL_STATE_RESERVED_LEN {
        let mut bad = live;
        bad.reserved[idx] = 1;
        assert!(!bad.is_valid());
    }
    let mut bad_bspec = PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40);
    bad_bspec.reserved = 1;
    assert!(!bad_bspec.is_valid());
    for idx in 0..3 {
        let mut bad_rb = live.resource_bound;
        bad_rb.reserved[idx] = 1;
        assert!(!bad_rb.is_valid());
        let mut bad_shape = crate::junction::ChannelMaskSpec::new(0b1111, 0, 2).unwrap();
        bad_shape.reserved[idx] = 1;
        assert!(!bad_shape.is_valid());
    }
    let mut bad_lens = ContactLens::open(0x1122_3344, 0);
    bad_lens.reserved = 1;
    assert!(!bad_lens.is_valid());
    let mut bad_lens_flags = ContactLens::open(0x1122_3344, 0);
    bad_lens_flags.lens_flags = 0x80;
    assert!(!bad_lens_flags.is_valid());
}

#[test]
fn folded_sig_weighted_bit_majority_prevents_xor_cancellation() {
    let anc = pt(0, 0, PORT_ROLE_ANCHOR);
    let topo = mk_topo(0, &[anc, anc, anc], &[LaneSpec::new(0b111, 1, 64, 0)]);
    let policy = mk_pol(0xAA_BB_CC_DD, 4);
    let mut state = KernelState::new(4_096, 0);

    let mut two = mk_in(0b001, 0b011, 0);
    set_obs(&mut two, 0, Lacuna::Interior, 80, 0xAA_BB_CC_DD);
    set_obs(&mut two, 1, Lacuna::Interior, 80, 0xAA_BB_CC_DD);
    let d2 = step_kernel(&topo, &policy, &mut state, &two);
    assert_eq!(d2.pulse.locality_sig, 0xAA_BB_CC_DD);

    let mut three = two;
    three.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b001,
        read: 0b111,
        write: 0,
    });
    set_obs(&mut three, 2, Lacuna::Interior, 80, 0x55_44_33_22);
    let d3 = step_kernel(&topo, &policy, &mut state, &three);
    assert_eq!(d3.pulse.locality_sig, 0xAA_BB_CC_DD);
}

#[test]
fn nominal_three_state_branching_and_unobserved_gap_trigger_on_demand_timeless() {
    let topo = mk_topo(
        TOPOLOGY_FLAG_ALLOW_BYPASS,
        &[
            pt(0, RESTRICT_PINNED, PORT_ROLE_ANCHOR),
            pt(0, 0, PORT_ROLE_TIMELESS),
        ],
        &[LaneSpec::new(0b11, 1, 64, LANE_FLAG_BYPASS_OK)],
    );
    let policy = mk_pol(0x11_22_33_44, 4);
    let mut state = KernelState::new(4_096, 0);

    // (a) Idle scope: no early nominal return, zero budget consumed.
    let d_idle = step_kernel(&topo, &policy, &mut state, &KernelInput::empty());
    assert!(!d_idle.early_nominal_return);
    assert_eq!(d_idle.budget_remaining, policy.step_budget_limit);
    assert_eq!(d_idle.pulse.lacuna(), Lacuna::Unobserved);
    assert_eq!(d_idle.tension().kind, TensionKind::None);

    // (b) True nominal: concrete anchor observed Interior -> skips Timeless projection.
    let mut nom_in = mk_in(0b01, 0b11, 0);
    set_obs(&mut nom_in, 0, Lacuna::Interior, 100, 0);
    set_obs(&mut nom_in, 1, Lacuna::Interior, 100, 0);
    let d_nom = step_kernel(&topo, &policy, &mut state, &nom_in);
    assert!(d_nom.early_nominal_return && d_nom.lane.is_selected());
    assert!(d_nom.junctions.link_count == 0 && d_nom.pulse.validate_invariants());
    assert_eq!(d_nom.budget_remaining, policy.step_budget_limit);

    // (c) UnobservedGap: required port 0 Unobserved -> enters Stage 4 Timeless projection,
    // leaves lane unselected, clears junction flags, and revokes clearances.
    let mut gap_in = mk_in(0b01, 0b11, 0);
    set_obs(&mut gap_in, 1, Lacuna::Exterior, 90, 0x11_22_33_44);
    let d_gap = step_kernel(&topo, &policy, &mut state, &gap_in);
    assert!(!d_gap.early_nominal_return && !d_gap.lane.is_selected());
    assert!(d_gap.action_clearance().is_none() && d_gap.commit_clearance().is_none());
    assert!(d_gap.budget_remaining < policy.step_budget_limit);
    assert_eq!(d_gap.pulse.pulse_flags & PULSE_FLAG_JUNCTION_ACTIVE, 0);
    assert_eq!(d_gap.tension().kind, TensionKind::UnobservedGap);
    assert_ne!(d_gap.pulse.trigger_code, PULSE_TRIGGER_JUNCTION_RESOLVED);
    assert_ne!(d_gap.tension().port_mask & 1, 0);
    assert_eq!(d_gap.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
    assert_ne!(d_gap.pulse.pulse_flags & PULSE_FLAG_CROSS_KIND_TENSION, 0);
    assert!(d_gap.pulse.validate_invariants());
}

#[test]
fn cross_kind_tension_six_kinds_alignment_silence_and_policy_veto_separation() {
    let mut topo = mk_topo(
        0,
        &[
            pt(0, 0, PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL),
            pt(0, 0, PORT_ROLE_TIMELESS),
            pt(0, 0, PORT_ROLE_TIMELESS),
            pt(0, 0, PORT_ROLE_TOPOLOGY_VIEW),
            pt(POLICY_TAG_SECRET, 0, PORT_ROLE_ANCHOR),
            pt(POLICY_TAG_EGRESS_SINK, 0, 0),
        ],
        &[
            LaneSpec::new(0b00_0011, 0b00_0001, 50, 0),
            LaneSpec::new(0b00_0101, 0b00_0001, 50, 0),
            LaneSpec::new(0b11_0000, 0b01_0000, 90, 0),
        ],
    );
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    assert!(topo.validate().is_ok());
    let policy = mk_pol(0x12_34_56_78, 8);
    let mut state = KernelState::new(4_096, 0);

    // 1. Aligned Temporal + 2 Timeless -> TensionKind::None + TOPOLOGY_VIEW flag.
    let mut aligned_in = mk_in(0b00_0001, 0b00_1111, 0);
    for i in 0..4 {
        set_obs(&mut aligned_in, i, Lacuna::Interior, 100, 0x12_34_56_78);
    }
    let d_al = step_kernel(&topo, &policy, &mut state, &aligned_in);
    assert_eq!(d_al.tension().kind, TensionKind::None);
    assert_eq!(d_al.pulse.tension_q7, 0);
    assert_eq!(d_al.pulse.pulse_flags & PULSE_FLAG_CROSS_KIND_TENSION, 0);
    assert_ne!(d_al.pulse.pulse_flags & PULSE_FLAG_TOPOLOGY_VIEW, 0);

    // 2. TemporalTimeless.
    let mut tt_in = mk_in(0b00_0001, 0b00_0011, 0);
    set_obs(&mut tt_in, 0, Lacuna::Exterior, 90, 0x12_34_56_78);
    set_obs(&mut tt_in, 1, Lacuna::Interior, 85, 0x12_34_56_78);
    let d_tt = step_kernel(&topo, &policy, &mut state, &tt_in);
    assert!(d_tt.tension().kind == TensionKind::TemporalTimeless && d_tt.pulse.tension_q7 > 0);
    assert_eq!(d_tt.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
    assert_ne!(d_tt.pulse.pulse_flags & PULSE_FLAG_CROSS_KIND_TENSION, 0);

    // 3. InterTimeless.
    let mut it_in = tt_in;
    it_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b00_0001,
        read: 0b00_0111,
        write: 0,
    });
    it_in.observations[0].lacuna_code = Lacuna::Interior.code();
    it_in.observations[1].conflict_q7 = 60;
    set_obs(&mut it_in, 2, Lacuna::Interior, 80, 0x12_34_56_78);
    let d_it = step_kernel(&topo, &policy, &mut state, &it_in);
    assert_eq!(d_it.tension().kind, TensionKind::InterTimeless);
    assert_eq!(d_it.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
    assert_ne!(d_it.pulse.pulse_flags & PULSE_FLAG_CROSS_KIND_TENSION, 0);

    // 4. ClockDrift.
    let mut cd_in = mk_in(1, 1, 0);
    set_obs(&mut cd_in, 0, Lacuna::Interior, 100, 0);
    cd_in.observations[0].age_epochs = AgeEpochs::new(12);
    let d_cd = step_kernel(&topo, &policy, &mut state, &cd_in);
    assert_eq!(d_cd.tension().kind, TensionKind::ClockDrift);
    assert_eq!(d_cd.pulse.tension_q7, 12);
    assert_eq!(d_cd.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
    assert_ne!(d_cd.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT, 0);

    // 5. Single-lane purity (k = 1).
    let anc = pt(0, 0, PORT_ROLE_ANCHOR);
    let split_topo = mk_topo(
        0,
        &[anc, anc],
        &[LaneSpec::new(1, 1, 50, 0), LaneSpec::new(2, 2, 50, 0)],
    );
    let mut bd_in = mk_in(0b01, 0b11, 0);
    set_obs(&mut bd_in, 0, Lacuna::Interior, 100, 0);
    set_obs(&mut bd_in, 1, Lacuna::Interior, 100, 0);
    let d_bd = step_kernel(&split_topo, &policy, &mut state, &bd_in);
    assert!(d_bd.lane.is_selected() && d_bd.lane.primary_lane == 0);
    assert_eq!(d_bd.tension().kind, TensionKind::None);
    assert_eq!(d_bd.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);

    // 6. TAINTED_EGRESS_TRIAD PolicyVeto.
    let mut veto_in = mk_in(0b01_0000, 0b11_0000, 0b10_0000);
    set_obs(&mut veto_in, 4, Lacuna::Interior, 100, 0);
    veto_in.observations[4].policy_tag = POLICY_TAG_UNTRUSTED_IN;
    set_obs(&mut veto_in, 5, Lacuna::Interior, 100, 0);
    let d_veto = step_kernel(&topo, &policy, &mut state, &veto_in);
    assert_ne!(d_veto.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
    assert!(d_veto.action_clearance().is_none() && d_veto.commit_clearance().is_none());
}

#[test]
fn stage4_verified_junction_drives_stage5_and_commit_clearance_is_one_shot() {
    let anc = pt(0, 0, PORT_ROLE_ANCHOR);
    let topo = mk_topo(
        0,
        &[anc, anc, anc],
        &[
            LaneSpec::new(0b100, 0b100, 55, 0),
            LaneSpec::new(0b011, 0b001, 40, 0),
        ],
    );
    let mut input = mk_in(0b001, 0b111, 0);
    set_obs(&mut input, 0, Lacuna::Interior, 110, 0x12_34_56_78);
    set_obs(&mut input, 1, Lacuna::Interior, 105, 0x12_34_56_78);
    set_obs(&mut input, 2, Lacuna::Interior, 10, 0xAA_BB_CC_DD);

    let mut dec = step_fresh(&topo, &mk_pol(0x12_34_56_78, 6), &input);
    assert!(dec.lane.is_selected() && dec.lane.primary_lane == 1);
    assert_eq!(dec.junctions.port_verified_energy_q7[0..2], [105, 105]);
    assert_eq!(dec.action_clearance().unwrap().as_ref().link_energy_q7, 105);
    assert_eq!(dec.action_clearance().unwrap().as_ref().link_energy_q7, 105);
    assert!(dec.commit_clearance().is_some() && dec.take_commit_clearance().is_some());
    assert!(dec.take_commit_clearance().is_none() && dec.commit_clearance().is_none());
}

#[test]
fn folded_sig_prefers_dynamic_ports_over_anchor_and_falls_back_when_anchor_only() {
    let topo = mk_topo(
        TOPOLOGY_FLAG_ALLOW_BYPASS,
        &[
            pt(0, RESTRICT_PINNED, PORT_ROLE_ANCHOR),
            pt(0, 0, PORT_ROLE_TEMPORAL),
        ],
        &[LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK)],
    );
    let policy = mk_pol(0, 4);
    let mut state = KernelState::new(4_096, 0);

    let mut anc_only = KernelInput::empty();
    anc_only.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b01,
        read: 0b01,
        write: 0,
    });
    set_obs(&mut anc_only, 0, Lacuna::Interior, Q7_MAX, 0xAA_BB_CC_DD);
    assert_eq!(
        step_kernel(&topo, &policy, &mut state, &anc_only)
            .pulse
            .locality_sig,
        0xAA_BB_CC_DD
    );

    let mut with_dyn = anc_only;
    with_dyn.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b10,
        read: 0b11,
        write: 0,
    });
    set_obs(&mut with_dyn, 1, Lacuna::Exterior, 12, 0x11_22_33_44);
    assert_eq!(
        step_kernel(&topo, &policy, &mut state, &with_dyn)
            .pulse
            .locality_sig,
        0x11_22_33_44
    );
}

#[test]
fn untrusted_or_ephemeral_turn_revokes_commit_clearance_while_preserving_action() {
    let topo = mk_topo(
        TOPOLOGY_FLAG_ALLOW_BYPASS,
        &[
            pt(POLICY_TAG_PINNED_GUARD, RESTRICT_PINNED, PORT_ROLE_ANCHOR),
            pt(POLICY_TAG_UNTRUSTED_IN, 0, PORT_ROLE_TEMPORAL),
            pt(
                POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
                RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
                0,
            ),
            pt(POLICY_TAG_LOCAL_ONLY, RESTRICT_EPHEMERAL, 0),
        ],
        &[
            LaneSpec::new(1 << 0, 1 << 0, 8, LANE_FLAG_BYPASS_OK),
            LaneSpec::new(1 << 2, 1 << 2, 32, 0),
        ],
    );
    let policy = mk_pol(0x11_22_33_44, 8);
    let mut state = KernelState::new(4_096, 0);

    let mut guard_in = mk_in(2, 0b0111, 0);
    set_obs(&mut guard_in, 0, Lacuna::Interior, Q7_MAX, 0xAA_BB_CC_DD);
    set_obs(&mut guard_in, 1, Lacuna::Exterior, 80, 0x11_22_33_44);
    guard_in.observations[1].conflict_q7 = 50;
    set_obs(&mut guard_in, 2, Lacuna::Interior, Q7_MAX, 0x11_22_33_44);
    let du = step_kernel(&topo, &policy, &mut state, &guard_in);
    assert!(du.action_clearance().is_some() && du.commit_clearance().is_none());
    assert_eq!(du.junctions.commit_clearances, 0);
    assert!(du.lane.is_selected() && du.lane.primary_lane == 1);

    let mut eph_in = mk_in(4, 0b1101, 0);
    eph_in.observations[0] = guard_in.observations[0];
    eph_in.observations[2] = guard_in.observations[2];
    set_obs(&mut eph_in, 3, Lacuna::Exterior, 64, 0x11_22_33_44);
    let de = step_kernel(&topo, &policy, &mut state, &eph_in);
    assert!(de.action_clearance().is_some() && de.commit_clearance().is_none());
    assert_eq!(de.junctions.commit_clearances, 0);
}

#[test]
fn timeless_and_zero_weight_control_ports_do_not_pollute_folded_sig() {
    let topo = mk_topo(
        0,
        &[
            pt(0, RESTRICT_PINNED, PORT_ROLE_ANCHOR),
            pt(0, 0, PORT_ROLE_TEMPORAL),
            pt(0, 0, PORT_ROLE_TIMELESS),
            pt(0, 0, 0),
        ],
        &[LaneSpec::new(0b1111, 1, 64, 0)],
    );
    let policy = mk_pol(0, 4);

    let mut tl_in = mk_in(2, 0b0111, 0);
    set_obs(&mut tl_in, 0, Lacuna::Interior, Q7_MAX, 0xAA_BB_CC_DD);
    set_obs(&mut tl_in, 1, Lacuna::Exterior, 16, 0x11_22_33_44);
    set_obs(&mut tl_in, 2, Lacuna::Exterior, Q7_MAX, 0xEE_FF_EE_FF);
    tl_in.observations[2].obs_flags = liminika_liminal::PORT_OBS_FLAG_TIMELESS_SOURCE;
    assert_eq!(
        step_fresh(&topo, &policy, &tl_in).pulse.locality_sig,
        0x11_22_33_44
    );

    let mut zero_in = mk_in(1, 0b1001, 0);
    set_obs(&mut zero_in, 0, Lacuna::Interior, Q7_MAX, 0xAA_BB_CC_DD);
    set_obs(&mut zero_in, 3, Lacuna::Interior, 0, 0);
    assert_eq!(
        step_fresh(&topo, &policy, &zero_in).pulse.locality_sig,
        0xAA_BB_CC_DD
    );
}

#[test]
fn two_port_sig_bucket_short_circuit_matches_full_weighted_bit_majority() {
    let cases: [(u32, u8, u32, u8, u32); 5] = [
        (0xAA_55_FF_00, 80, 0x0F_F0_12_34, 40, 0x0F_F0_12_34),
        (0xAA_55_FF_00, 40, 0x0F_F0_12_34, 80, 0xAA_55_FF_00),
        (0xAA_55_FF_00, 64, 0x0F_F0_12_34, 64, 0xAA_55_FF_00),
        (0xAA_55_FF_00, 64, 0x0F_F0_12_34, 64, 0x0F_F0_12_34),
        (0xDE_AD_BE_EF, 0, 0xCA_FE_BA_BE, 0, 0x12_34_56_78),
    ];
    for (s0, w0, s1, w1, tie_sig) in cases {
        let mut obs = [PortObservation::unobserved(); MAX_PORTS];
        (obs[0].locality_sig, obs[0].confidence_q7) = (s0, w0);
        (obs[1].locality_sig, obs[1].confidence_q7) = (s1, w1);
        let mut bucket = SigBucket::empty();
        bucket.push(1, s0, observation_sig_weight(&obs[0]), 1);
        bucket.push(2, s1, observation_sig_weight(&obs[1]), 1);
        bucket.tie_sig = tie_sig;
        assert_eq!(
            bucket.fold(&obs),
            fold_locality_signatures_many(3, &obs, tie_sig)
        );
    }
}

#[test]
fn out_of_scope_observations_never_deposit_or_mint_clearances() {
    let topo = mk_topo(
        0,
        &[pt(0, 0, PORT_ROLE_ANCHOR), pt(0, 0, 0), pt(0, 0, 0)],
        &[LaneSpec::new(1, 1, 16, 0), LaneSpec::new(0b110, 2, 64, 0)],
    );
    let mut input = mk_in(1, 1, 0);
    set_obs(&mut input, 0, Lacuna::Interior, 100, 0xAA_BB_CC_DD);
    set_obs(&mut input, 1, Lacuna::Interior, 120, 0xAA_BB_CC_DD);
    input.observations[1].policy_tag = POLICY_TAG_UNTRUSTED_IN;
    set_obs(&mut input, 2, Lacuna::Interior, 120, 0xAA_BB_CC_DD);

    let dec = step_fresh(&topo, &mk_pol(0xAA_BB_CC_DD, 8), &input);
    assert_eq!(dec.junctions.link_count, 0);
    assert_eq!(dec.junctions.action_clearances, 0);
    assert_eq!(dec.junctions.commit_clearances, 0);
    assert!(dec.action_clearance().is_none() && dec.commit_clearance().is_none());
    assert_eq!(dec.junctions.port_verified_energy_q7[1..3], [0, 0]);
    assert_eq!(dec.pulse.primary_lane, 0);
    assert_eq!(dec.pulse.clearance_code(), CLEARANCE_CODE_OBSERVED);
}

#[test]
fn blocked_egress_port_revokes_clearance_counts_in_lockstep_with_pulse() {
    let topo = mk_topo(
        0,
        &[
            pt(POLICY_TAG_LOCAL_ONLY, RESTRICT_LOCAL_ONLY, PORT_ROLE_ANCHOR),
            pt(POLICY_TAG_EGRESS_SINK, 0, 0),
            pt(0, 0, 0),
        ],
        &[LaneSpec::new(1, 1, 24, 0), LaneSpec::new(0b11, 1, 64, 0)],
    );
    let mut input = mk_in(1, 0b11, 0b10);
    set_obs(&mut input, 0, Lacuna::Interior, 100, 0x11_22_33_44);
    set_obs(&mut input, 1, Lacuna::Interior, 100, 0x11_22_33_44);

    let dec = step_fresh(&topo, &mk_pol(0x11_22_33_44, 8), &input);
    assert!(!dec.turn_taint_vetoed && (dec.lane.drop_res.egress_blocked_mask & 2) != 0);
    assert!(dec.action_clearance().is_none() && dec.commit_clearance().is_none());
    assert_eq!(dec.junctions.action_clearances, 0);
    assert_eq!(dec.junctions.commit_clearances, 0);
    assert_eq!(dec.pulse.clearance_code(), CLEARANCE_CODE_OBSERVED);
}

#[test]
fn kernel_regressions_freeze_clamp_saturation_and_taint_monotonicity() {
    let base_pol = mk_pol(0x11_22_33_44, 8);
    let anc = pt(0, 0, PORT_ROLE_ANCHOR);

    // Pressure delta saturates at i16::MAX without signed wraparound.
    let t_sat = mk_topo(
        TOPOLOGY_FLAG_ALLOW_BYPASS,
        &[pt(0, RESTRICT_PINNED, PORT_ROLE_ANCHOR), PortSpec::empty()],
        &[LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK)],
    );
    let mut st_sat = KernelState::new(0, 0);
    let mut in_sat = mk_in(1, 1, 2);
    in_sat.load_sample_q15 = Q15_UNIT;
    set_obs(&mut in_sat, 0, Lacuna::Interior, 100, 0);
    assert_eq!(
        step_kernel(&t_sat, &mk_pol(0, 4), &mut st_sat, &in_sat)
            .pulse
            .pressure_delta_q15,
        i16::MAX
    );

    // Stage 3B nominal return must not mask a vetoed higher-priority lane.
    let mut t1 = mk_topo(
        TOPOLOGY_FLAG_ALLOW_BYPASS,
        &[
            anc,
            pt(POLICY_TAG_SECRET, 0, 0),
            pt(POLICY_TAG_EGRESS_SINK, 0, 0),
        ],
        &[
            LaneSpec::new(1, 1, 40, LANE_FLAG_BYPASS_OK),
            LaneSpec::new(7, 1, 90, 0),
        ],
    );
    t1.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    let mut in1 = mk_in(1, 7, 0);
    for i in 0..3 {
        set_obs(&mut in1, i, Lacuna::Interior, 100, 0x11_22_33_44);
    }
    in1.observations[0].policy_tag = POLICY_TAG_UNTRUSTED_IN;
    let d1 = step_fresh(&t1, &base_pol, &in1);
    assert!(!d1.early_nominal_return && (d1.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0);
    assert!(d1.lane.drop_res.dropped_mask != 0 && d1.lane.dropped_tag_violation_mask != 0);

    // PolicyClause-vetoed top junction pair revokes clearances even if safe lane survives.
    let mut t2 = mk_topo(
        0,
        &[anc, anc, anc],
        &[LaneSpec::new(1, 1, 30, 0), LaneSpec::new(6, 2, 90, 0)],
    );
    t2.policy_clauses[0] = PolicyClause::forbid_all(0b110);
    let mut in2 = mk_in(1, 7, 0);
    set_obs(&mut in2, 0, Lacuna::Interior, 10, 0xAA_BB_CC_DD);
    set_obs(&mut in2, 1, Lacuna::Interior, 120, 0x11_22_33_44);
    set_obs(&mut in2, 2, Lacuna::Interior, 120, 0x11_22_33_44);
    let d2 = step_fresh(&t2, &base_pol, &in2);
    assert!(d2.action_clearance().is_none() && d2.commit_clearance().is_none());
    assert_ne!(d2.pulse.vetoed_clause_mask & 1, 0);

    // Residual floor_q7 > 0 creates zero energy; idle active_mask == 0 only decays.
    let t4 = mk_topo(
        TOPOLOGY_FLAG_ALLOW_BYPASS,
        &[anc],
        &[LaneSpec::new(1, 1, 64, LANE_FLAG_BYPASS_OK)],
    );
    let floor_pol = KernelPolicy {
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 12),
        ..base_pol
    };
    let mut s4 = KernelState::new(4_096, 0);
    let mut nom4 = mk_in(1, 1, 0);
    set_obs(&mut nom4, 0, Lacuna::Interior, 100, 0);
    let d4 = step_kernel(&t4, &floor_pol, &mut s4, &nom4);
    assert_eq!((d4.pulse.residual_q7, s4.residual_trace.level_q7), (0, 0));
    s4.residual_trace.level_q7 = 42;
    let _ = step_kernel(&t4, &floor_pol, &mut s4, &KernelInput::empty());
    assert_eq!(s4.residual_trace.level_q7, 35);

    // POLICY_TAG_LOCAL_ONLY propagates RESTRICT_LOCAL_ONLY and blocks write egress.
    let p6 = [
        pt(POLICY_TAG_LOCAL_ONLY, 0, PORT_ROLE_ANCHOR),
        pt(POLICY_TAG_EGRESS_SINK, 0, 0),
    ];
    let t6 = mk_topo(0, &p6, &[LaneSpec::new(1, 1, 64, 0)]);
    let mut in6 = mk_in(1, 1, 2);
    set_obs(&mut in6, 0, Lacuna::Interior, 100, 0);
    set_obs(&mut in6, 1, Lacuna::Interior, 100, 0);
    let d6 = step_fresh(&t6, &base_pol, &in6);
    assert!((d6.pulse.taint_restrict_mask & RESTRICT_LOCAL_ONLY) != 0);
    assert!((d6.pulse.egress_blocked_mask & 2) != 0 && d6.action_clearance().is_none());

    // Corrupted KernelState or invalid JunctionPolicy fails closed with PULSE_FLAG_FAULT.
    let t8 = mk_topo(0, &[anc], &[LaneSpec::new(1, 1, 64, 0)]);
    let mut bad_st = KernelState::new(4_096, 0);
    bad_st.residual_trace.level_q7 = 200;
    let mut in8 = mk_in(1, 1, 0);
    set_obs(&mut in8, 0, Lacuna::Interior, 0, 0);
    let d8a = step_kernel(&t8, &base_pol, &mut bad_st, &in8);
    assert_ne!(d8a.pulse.pulse_flags & PULSE_FLAG_FAULT, 0);
    let mut bad_pol = base_pol;
    bad_pol.junction_policy.tag_clauses[0] = TagClause {
        watch_mask: 0,
        bad_pattern: 1,
    };
    let d8b = step_fresh(&t8, &bad_pol, &in8);
    assert_ne!(d8b.pulse.pulse_flags & PULSE_FLAG_FAULT, 0);

    // Pure Timeless domain with all active ports observed has no UnobservedGap.
    let p9 = [
        pt(0, 0, PORT_ROLE_ANCHOR | PORT_ROLE_TIMELESS),
        pt(0, 0, PORT_ROLE_TIMELESS),
    ];
    let t9 = mk_topo(TOPOLOGY_FLAG_TIMELESS, &p9, &[LaneSpec::new(3, 1, 64, 0)]);
    let mut in9 = mk_in(1, 3, 0);
    set_obs(&mut in9, 0, Lacuna::Interior, 100, 0);
    set_obs(&mut in9, 1, Lacuna::Interior, 100, 0);
    let d9 = step_fresh(&t9, &base_pol, &in9);
    assert_ne!(d9.tension().kind, TensionKind::UnobservedGap);
}

#[test]
fn timeless_freeze_floored_residual_convergence_and_clause_monotonicity() {
    let anc = pt(0, 0, PORT_ROLE_ANCHOR);

    // 1. Freeze Exactness: TIMELESS freezes ALL KernelState fields on load spikes & faults.
    let t1 = mk_topo(
        TOPOLOGY_FLAG_TIMELESS,
        &[anc, pt(0, 0, PORT_ROLE_TOPOLOGY_VIEW)],
        &[LaneSpec::new(1, 1, 64, 0)],
    );
    let p1 = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(20_000, 2_000, 2, 8, 32),
        residual: ResidualPolicy::new(KernelMode::Residual, 2, 8, 10),
        ..mk_pol(0x12_34_56_78, 4)
    };
    let mut s1 = KernelState::new(4_096, 10);
    s1.epoch_id = LogicalEpoch::new(77);
    let frozen = s1;
    let mut in1 = mk_in(1, 3, 0);
    in1.load_sample_q15 = Q15_UNIT;
    set_obs(&mut in1, 0, Lacuna::Exterior, 100, 0);
    in1.observations[0].conflict_q7 = 80;
    let d1 = step_kernel(&t1, &p1, &mut s1, &in1);
    assert!(
        s1 == frozen
            && d1.emitted_residual_q7 == 0
            && (d1.pulse.pulse_flags & PULSE_FLAG_TIMELESS) != 0
            && d1.pulse.validate_invariants()
    );
    in1.external_fault = true;
    let df = step_kernel(&t1, &p1, &mut s1, &in1);
    assert!(
        s1 == frozen
            && df.pulse.is_fault()
            && df.pulse.trigger_code == PULSE_TRIGGER_FAULT
            && (df.pulse.pulse_flags & PULSE_FLAG_TIMELESS) != 0
    );

    // 2. Convergence: Floored Residual mode converges finitely to nominal.
    let t2 = mk_topo(
        TOPOLOGY_FLAG_ALLOW_BYPASS,
        &[anc],
        &[LaneSpec::new(1, 1, 64, LANE_FLAG_BYPASS_OK)],
    );
    let p2 = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(24_000, 2_000, 2, 8, 32),
        residual: ResidualPolicy::new(KernelMode::Residual, 2, 8, 24),
        ..mk_pol(0, 4)
    };
    let mut s2 = KernelState::new(4_096, 24);
    s2.residual_trace.deposit(50);
    let mut nom2 = mk_in(1, 1, 0);
    nom2.load_sample_q15 = 4_096;
    set_obs(&mut nom2, 0, Lacuna::Interior, 100, 0);
    assert!((0..32).any(|_| {
        let d = step_kernel(&t2, &p2, &mut s2, &nom2);
        d.early_nominal_return && d.emitted_residual_q7 == 0
    }));

    // 3. Adversarial Monotonicity: illegal pair (2,3) never steals clearance from legal (0,1).
    let mut t3 = mk_topo(
        0,
        &[anc, anc, anc, anc],
        &[
            LaneSpec::new(0b0011, 1, 40, 0),
            LaneSpec::new(0b1100, 4, 90, 0),
        ],
    );
    t3.policy_clauses[0] = PolicyClause::forbid_all(0b1100);
    let mut in3 = mk_in(1, 0b1111, 0);
    for (p, conf) in [(0, 50u8), (1, 50), (2, 120), (3, 120)] {
        set_obs(&mut in3, p, Lacuna::Interior, conf, 0x11_22_33_44);
    }
    let d3 = step_fresh(&t3, &mk_pol(0x11_22_33_44, 8), &in3);
    assert_eq!(d3.lane.primary_lane, 0);
    let act = d3.action_clearance().expect("legal pair keeps clearance");
    assert_eq!(
        (act.as_ref().left_channel, act.as_ref().right_channel),
        (0, 1)
    );
    assert_eq!(act.bound_epoch(), Some(d3.pulse.epoch_id));
    assert_eq!(d3.junctions.port_verified_energy_q7[2..4], [50, 50]);
}

#[test]
fn step_kernel_validated_matches_step_kernel_across_all_pipeline_paths() {
    let p0 = pt(
        POLICY_TAG_PINNED_GUARD,
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL,
    );
    let ports = [
        p0,
        pt(POLICY_TAG_SECRET, 0, PORT_ROLE_TIMELESS),
        pt(POLICY_TAG_EGRESS_SINK, 0, 0),
        pt(0, 0, PORT_ROLE_ANCHOR),
    ];
    let lanes = [
        LaneSpec::new(0b1001, 1, 60, LANE_FLAG_BYPASS_OK),
        LaneSpec::new(0b0111, 1, 90, LANE_FLAG_EGRESS_PATH),
    ];
    let mut topo = mk_topo(TOPOLOGY_FLAG_ALLOW_BYPASS, &ports, &lanes);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    let vtopo = ValidatedTopology::try_new(topo).unwrap();
    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(24_000, 2_000, 2, 8, 32),
        residual: ResidualPolicy::new(KernelMode::Residual, 2, 8, 4),
        ..mk_pol(0x11_22_33_44, 4)
    };

    let mut scenarios = [KernelInput::empty(); 6];
    scenarios[0] = mk_in(1, 1, 0);
    set_obs(&mut scenarios[0], 0, Lacuna::Interior, 100, 0);
    scenarios[1] = mk_in(1, 0b1001, 0);
    set_obs(&mut scenarios[1], 0, Lacuna::Exterior, 100, 0x11_22_33_44);
    set_obs(&mut scenarios[1], 3, Lacuna::Interior, 96, 0x11_22_33_44);
    scenarios[2] = mk_in(1, 0b0111, 0b0100);
    set_obs(&mut scenarios[2], 0, Lacuna::Interior, 100, 0);
    set_obs(&mut scenarios[2], 1, Lacuna::Exterior, 90, 0);
    scenarios[2].observations[1].policy_tag = POLICY_TAG_UNTRUSTED_IN;
    set_obs(&mut scenarios[2], 2, Lacuna::Interior, 90, 0);
    scenarios[3] = mk_in(1, 1, 0);
    set_obs(&mut scenarios[3], 0, Lacuna::Interior, 100, 0);
    scenarios[3].observations[0].age_epochs = AgeEpochs::new(9);
    scenarios[4] = mk_in(1, 0b1001, 0);
    set_obs(&mut scenarios[4], 3, Lacuna::Exterior, 90, 0);
    scenarios[5] = scenarios[1];
    scenarios[5].external_fault = true;

    let (mut st_raw, mut st_val) = (KernelState::new(4_096, 4), KernelState::new(4_096, 4));
    for (idx, inp) in scenarios.iter().enumerate() {
        let dr = step_kernel(&topo, &policy, &mut st_raw, inp);
        let dv = step_kernel_validated(vtopo.as_ref(), &policy, &mut st_val, inp);
        assert_eq!((st_raw, dr.pulse, dr.lane), (st_val, dv.pulse, dv.lane));
        assert_eq!(dr.early_nominal_return, dv.early_nominal_return);
        assert_eq!(dr.turn_taint_vetoed, dv.turn_taint_vetoed);
        assert_eq!(dr.budget_remaining, dv.budget_remaining);
        if idx == 5 {
            assert!(dv.pulse.is_fault() && !dv.lane.is_selected());
        }
        if let Some(act) = dv.action_clearance() {
            assert_eq!(act.as_ref().match_flags, 0);
        }
    }

    let mut tl_topo = topo;
    tl_topo.flags = TOPOLOGY_FLAG_TIMELESS;
    let vtl = ValidatedTopology::try_new(tl_topo).unwrap();
    let zb = KernelPolicy {
        step_budget_limit: 0,
        ..policy
    };
    let (mut sr, mut sv) = (KernelState::new(4_096, 4), KernelState::new(4_096, 4));
    let dr = step_kernel(&tl_topo, &zb, &mut sr, &scenarios[1]);
    let dv = step_kernel_validated(vtl.as_ref(), &zb, &mut sv, &scenarios[1]);
    assert_eq!((sr, dr.pulse, dv.budget_remaining), (sv, dv.pulse, 0));
}

#[test]
fn bypass_ok_lane_loses_exact_tie_to_non_bypass_lane_under_cross_boundary_contact() {
    let topo = mk_topo(
        TOPOLOGY_FLAG_ALLOW_BYPASS,
        &[
            pt(0, 0, PORT_ROLE_ANCHOR),
            pt(0, 0, crate::PORT_ROLE_SUBSPACE),
            pt(0, 0, PORT_ROLE_TIMELESS),
        ],
        &[
            LaneSpec::new(1, 1, 24, LANE_FLAG_BYPASS_OK),
            LaneSpec::new(3, 2, 24, 0),
        ],
    );
    let policy = KernelPolicy {
        junction_policy: JunctionPolicy::default(),
        ..mk_pol(0, 4)
    };
    let mut input = mk_in(1, 7, 0);
    set_obs(&mut input, 0, Lacuna::Exterior, 127, 0xAA_BB_CC_DD);
    set_obs(&mut input, 1, Lacuna::Interior, 100, 0);
    set_obs(&mut input, 2, Lacuna::Exterior, 127, 0xAA_BB_CC_DD);
    input.observations[2].obs_flags = liminika_liminal::PORT_OBS_FLAG_TIMELESS_SOURCE;

    let dec = step_fresh(&topo, &policy, &input);
    assert!(dec.lane.is_selected() && dec.lane.primary_lane == 1 && !dec.lane.bypass_ok);
}

#[test]
fn prerequisite_policy_clause_evaluates_real_lane_wiring_without_turn_taint_misfire() {
    let mut topo = mk_topo(
        0,
        &[pt(0, 0, PORT_ROLE_ANCHOR), pt(0, 0, 0), pt(0, 0, 0)],
        &[LaneSpec::new(3, 1, 64, 0)],
    );
    topo.policy_clauses[0] = PolicyClause {
        watch_mask: 3,
        bad_pattern: 0,
    };
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    assert!(topo.validate().is_ok());
    let policy = mk_pol(0x1122_3344, 8);

    let mut in_ok = mk_in(3, 3, 0);
    for i in 0..2 {
        set_obs(&mut in_ok, i, Lacuna::Exterior, 100, 0x1122_3344);
        in_ok.observations[i].conflict_q7 = 32;
    }
    let d_ok = step_fresh(&topo, &policy, &in_ok);
    assert!(!d_ok.turn_taint_vetoed && d_ok.pulse.vetoed_clause_mask == 0);
    assert_eq!(d_ok.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
    assert!(d_ok.lane.is_selected() && d_ok.action_clearance().is_some());
    assert!(d_ok.commit_clearance().is_some());

    let mut topo_bad = topo;
    topo_bad.lanes[0] = LaneSpec::new(4, 4, 64, 0);
    let mut in_bad = mk_in(4, 4, 0);
    set_obs(&mut in_bad, 2, Lacuna::Exterior, 100, 0x1122_3344);
    let d_bad = step_fresh(&topo_bad, &policy, &in_bad);
    assert!(!d_bad.turn_taint_vetoed && d_bad.pulse.vetoed_clause_mask == 1);
    assert_ne!(d_bad.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
    assert!(!d_bad.lane.is_selected() && d_bad.action_clearance().is_none());
    assert!(d_bad.commit_clearance().is_none());

    let mut in_taint = in_ok;
    in_taint.observations[0].policy_tag = POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN;
    in_taint.observations[1].policy_tag = POLICY_TAG_EGRESS_SINK;
    let d_taint = step_fresh(&topo, &policy, &in_taint);
    assert!(d_taint.turn_taint_vetoed);
    assert_ne!(d_taint.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
    assert!(!d_taint.lane.is_selected() && d_taint.action_clearance().is_none());
    assert!(d_taint.commit_clearance().is_none());

    // PORT_OBS_FLAG_VETOED propagates PULSE_FLAG_POLICY_VETO, blocks nominal bypass,
    // and revokes all clearances without misclassifying as stage-2 TagClause turn_taint_vetoed.
    let mut in_obs_veto = in_ok;
    in_obs_veto.observations[0].obs_flags |= PORT_OBS_FLAG_VETOED;
    let d_obs_veto = step_fresh(&topo, &policy, &in_obs_veto);
    assert!(!d_obs_veto.turn_taint_vetoed);
    assert!(!d_obs_veto.early_nominal_return);
    assert_ne!(d_obs_veto.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
    assert_eq!(d_obs_veto.pulse.trigger_code, PULSE_TRIGGER_POLICY_VETO);
    assert!(d_obs_veto.action_clearance().is_none());
    assert!(d_obs_veto.commit_clearance().is_none());
}
