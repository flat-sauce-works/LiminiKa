// name: substrate/interpretation/runtime/tests/confinement.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Adversarial verification of `liminika_runtime::confinement`:
//! 1. Orthogonal Biba integrity pinning (`(public_base_crc32, base_macro_epoch)`) against
//!    cross-runtime handle injection and post-drift overlay stepping/promotion.
//! 2. Irreversible `BroadcastProfile` monotonic lockout (`PublicOnlyLockWitness`), confined
//!    operation denial, `LocalInclusive` clamping, and 0-bit paired-world non-interference.
//! 3. Opt-in `debug-inspector` feature verification (debug + `--features debug-inspector`) and
//!    `.lmnk` unknown-attribute fail-closed rejection.

use liminika_kernel::{
    ContactLens, JunctionMatchInfo, JunctionPolicy, KernelInput, KernelMode, KernelPolicy,
    KernelState, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec,
    ResidualPolicy, SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_TIMELESS,
    step_kernel,
};
use liminika_liminal::{
    BoundaryPulse, Clearance, Commit, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LogicalEpoch,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PULSE_FLAG_OBSERVED, PULSE_FLAG_TIMELESS, PolicyTag,
    PortObservation, Q7_MAX, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, ScopeFrame, TemporalKind,
};
use liminika_runtime::{
    AbsenceClockMode, AxisTelemetrySource, BibaIntegrityPin, BroadcastError, BroadcastProfile,
    DecayUnitSec, GraphBlueprint, MapFilter, NoopStateStore, OverlayError, OverlaySpawnRequest,
    PageLocator, RootDomain, Runtime, RuntimeError, SpaceBlueprint, SpaceId, StepRequest,
    TelemetryScope, WallClockSec, compile_lmnk_source_to_audited_blueprint,
};

struct StaticTelemetry([u16; 2]);

impl AxisTelemetrySource for StaticTelemetry {
    fn sample_q15(&self) -> [u16; 2] {
        self.0
    }

    fn faults(&self) -> [bool; 2] {
        [false, false]
    }
}

fn make_topo(is_local_only: bool, is_timeless: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 3;
    topo.lane_count = 1;
    topo.flags = if is_timeless {
        TOPOLOGY_FLAG_TIMELESS
    } else {
        TOPOLOGY_FLAG_ALLOW_BYPASS
    };
    let (tag, restrict) = if is_local_only {
        (
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        )
    } else {
        (PolicyTag::NONE, 0)
    };
    topo.ports[0] = PortSpec::new(tag, restrict, PORT_ROLE_ANCHOR);
    topo.ports[1] = PortSpec::new(tag, restrict, 0);
    topo.ports[2] = PortSpec::new(tag, restrict, 0);
    topo.lanes[0] = LaneSpec::new(0b011, 0b010, 64, LANE_FLAG_BYPASS_OK);
    topo.recompute_masks();
    topo
}

fn build_blueprint(root_name: &str, include_confined: bool) -> GraphBlueprint {
    let bounds = [PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40); 2];
    let residual = ResidualPolicy::new(KernelMode::Strict, 2, 8, 0);
    let mut spaces = vec![SpaceBlueprint {
        name: root_name.to_string(),
        parents: Vec::new(),
        required_parent_mask: 0,
        role_flags: PORT_ROLE_ANCHOR,
        temporal_kind: TemporalKind::Temporal,
        is_local_only: false,
        locality_sig_hint: 0x1122_3344,
        space_tag: 1,
        topology: make_topo(false, false),
        bound_specs: bounds,
        residual,
        page_locator: PageLocator {
            blueprint_rel: format!("{root_name}.lmnk"),
            state_rel: None,
        },
        executor_slot: None,
        absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::DISABLED)),
        root_domain: Some(RootDomain::State),
    }];
    if include_confined {
        spaces.push(SpaceBlueprint {
            name: "confined_mem".to_string(),
            parents: Vec::new(),
            required_parent_mask: 0,
            role_flags: PORT_ROLE_ANCHOR,
            temporal_kind: TemporalKind::Temporal,
            is_local_only: true,
            locality_sig_hint: 0x99AA_BBCC,
            space_tag: 2,
            topology: make_topo(true, false),
            bound_specs: bounds,
            residual,
            page_locator: PageLocator {
                blueprint_rel: format!("{root_name}.lmnk"),
                state_rel: None,
            },
            executor_slot: None,
            absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::DISABLED)),
            root_domain: Some(RootDomain::State),
        });
        spaces.push(SpaceBlueprint {
            name: "confined_timeless".to_string(),
            parents: Vec::new(),
            required_parent_mask: 0,
            role_flags: PORT_ROLE_ANCHOR,
            temporal_kind: TemporalKind::Timeless,
            is_local_only: true,
            locality_sig_hint: 0xAABB_CCDD,
            space_tag: 3,
            topology: make_topo(true, true),
            bound_specs: bounds,
            residual,
            page_locator: PageLocator {
                blueprint_rel: format!("{root_name}.lmnk"),
                state_rel: None,
            },
            executor_slot: None,
            absence_mode: None,
            root_domain: Some(RootDomain::State),
        });
    }
    GraphBlueprint {
        spaces,
        cross_links: Vec::new(),
    }
}

fn public_input(sig: u32) -> KernelInput {
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::new(0b01, 0b01, 0);
    inp.observations[0] = PortObservation {
        locality_sig: sig,
        lacuna_code: LACUNA_CODE_INTERIOR,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    inp
}

fn confined_input(sig: u32) -> KernelInput {
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::new(0b01, 0b01, 0);
    inp.observations[0] = PortObservation {
        locality_sig: sig,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
        restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        conflict_q7: 96,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    inp
}

fn mint_commit(epoch: LogicalEpoch) -> Clearance<Commit, JunctionMatchInfo> {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
    topo.lane_count = 1;
    topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
    topo.lanes[0] = LaneSpec::new(0b11, 0b10, 64, LANE_FLAG_BYPASS_OK);
    topo.recompute_masks();
    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
        contact_lens: ContactLens::open(0x1122_3344, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 8,
    };
    let mut state = KernelState::new(0, 0);
    state.epoch_id = LogicalEpoch::new(epoch.raw().wrapping_sub(1));
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(0b11, 0b11, 0);
    input.observations[0] = PortObservation {
        locality_sig: 0x1122_3344,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        conflict_q7: 64,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    input.observations[1] = PortObservation {
        locality_sig: 0x1122_3344,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        conflict_q7: 64,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    step_kernel(&topo, &policy, &mut state, &input)
        .take_commit_clearance()
        .expect("commit clearance")
}

#[test]
fn biba_integrity_pin_blocks_cross_runtime_handles_and_public_epoch_drift() {
    let bp_a = build_blueprint("alpha_root", true);
    let bp_b = build_blueprint("beta_root", true);
    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetry([2_048, 2_048]);

    let mut rt_a = Runtime::new(
        &bp_a,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_a");
    let mut rt_b = Runtime::new(
        &bp_b,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_b");
    assert_ne!(
        rt_a.graph().public_base_crc32(),
        rt_b.graph().public_base_crc32()
    );

    // Step public turn once in rt_a so public_macro_epoch == 1.
    let pub_inp = public_input(0x1122_3344);
    let mut b0 = StepBudget::new(4);
    rt_a.step_space(
        StepRequest {
            focus_id: SpaceId(0),
            base_input: &pub_inp,
            query_sig: 0x1122_3344,
            telemetry: &telemetry,
            hop_budget: &mut b0,
            now_unix_sec: origin.saturating_add_sec(1),
        },
        None,
    )
    .expect("public turn");

    // Spawn an overlay in rt_a and another in rt_b (both occupy slot 0, gen 1!).
    let mut req = OverlaySpawnRequest::for_local_space(SpaceId(1), 0x99AA_BBCC);
    req.min_strain_threshold = 0;
    let handle_a = rt_a.spawn_ephemeral_overlay(req).expect("spawn in rt_a");
    let handle_b = rt_b.spawn_ephemeral_overlay(req).expect("spawn in rt_b");
    assert_eq!(handle_a.slot_index(), 0);
    assert_eq!(handle_b.slot_index(), 0);
    assert_eq!(handle_a.generation(), handle_b.generation());
    assert_eq!(
        handle_a.biba_pin(),
        BibaIntegrityPin::capture(rt_a.graph().public_base_crc32(), 1)
    );
    assert_ne!(handle_a.biba_pin(), handle_b.biba_pin());

    // 1. Cross-runtime injection: passing handle_a into rt_b MUST fail closed on step, promote,
    //    delete, and snapshot even though slot 0 / generation 1 is live in rt_b!
    let conf_inp = confined_input(0x99AA_BBCC);
    assert_eq!(
        rt_b.step_ephemeral_overlay(handle_a, &conf_inp, &telemetry),
        Err(OverlayError::IntegrityPinMismatch {
            expected: handle_a.biba_pin(),
            observed: BibaIntegrityPin::capture(rt_b.graph().public_base_crc32(), 0),
        })
    );
    assert_eq!(
        rt_b.promote_ephemeral_overlay(
            handle_a,
            mint_commit(LogicalEpoch::new(1)),
            LogicalEpoch::new(1)
        ),
        Err(OverlayError::IntegrityPinMismatch {
            expected: handle_a.biba_pin(),
            observed: BibaIntegrityPin::capture(rt_b.graph().public_base_crc32(), 0),
        })
    );
    assert_eq!(
        rt_b.delete_ephemeral_overlay_state(handle_a),
        Err(OverlayError::IntegrityPinMismatch {
            expected: handle_a.biba_pin(),
            observed: BibaIntegrityPin::capture(rt_b.graph().public_base_crc32(), 0),
        })
    );
    assert!(
        rt_b.whole_view(TelemetryScope::LocalInclusive)
            .overlay_snapshot(handle_a)
            .is_none()
    );

    // 2. Public-plane epoch drift on rt_a: advancing the base public space from epoch 1 -> 2
    //    MUST fail closed on BOTH step and promote of handle_a, while still allowing explicit
    //    cleanup via delete_ephemeral_overlay_state on the owning runtime.
    let mut b1 = StepBudget::new(4);
    rt_a.step_space(
        StepRequest {
            focus_id: SpaceId(0),
            base_input: &pub_inp,
            query_sig: 0x1122_3344,
            telemetry: &telemetry,
            hop_budget: &mut b1,
            now_unix_sec: origin.saturating_add_sec(2),
        },
        None,
    )
    .expect("second public turn causes public_macro_epoch drift");

    let drifted_pin = BibaIntegrityPin::capture(rt_a.graph().public_base_crc32(), 2);
    let err_step = rt_a
        .step_ephemeral_overlay(handle_a, &conf_inp, &telemetry)
        .unwrap_err();
    assert_eq!(
        err_step,
        OverlayError::IntegrityPinMismatch {
            expected: handle_a.biba_pin(),
            observed: drifted_pin,
        }
    );
    assert!(!err_step.to_string().is_empty());

    let current_ep = rt_a
        .whole_view(TelemetryScope::LocalInclusive)
        .effective_macro_epoch();
    assert_eq!(
        rt_a.promote_ephemeral_overlay(handle_a, mint_commit(current_ep), current_ep),
        Err(OverlayError::IntegrityPinMismatch {
            expected: handle_a.biba_pin(),
            observed: drifted_pin,
        })
    );

    // Explicit cleanup on the owning runtime still scrubs the drifted slot cleanly.
    rt_a.delete_ephemeral_overlay_state(handle_a)
        .expect("owning runtime can scrub drifted overlay");
    assert_eq!(
        rt_a.whole_view(TelemetryScope::LocalInclusive)
            .has_overlay_residue(),
        Some(false)
    );
}

#[test]
fn broadcast_profile_enforces_irreversible_lockout_and_zero_bit_non_interference() {
    let bp_pub_only = build_blueprint("shared_root", false);
    let bp_mixed = build_blueprint("shared_root", true);
    let bp_other = build_blueprint("other_root", false);
    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetry([2_048, 2_048]);

    let mut rt_a = Runtime::new(
        &bp_pub_only,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_a");
    let mut rt_b = Runtime::new(
        &bp_mixed,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_b");
    let mut rt_other = Runtime::new(
        &bp_other,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_other");

    // Unlocked runtime rejects BroadcastProfile::from_locked_runtime.
    assert_eq!(
        BroadcastProfile::from_locked_runtime(&rt_b),
        Err(BroadcastError::RuntimeNotLocked)
    );

    // Drive confined activity AND spawn a live ephemeral overlay in World B before locking.
    let conf_inp = confined_input(0x99AA_BBCC);
    let mut b_conf = StepBudget::new(4);
    rt_b.step_space(
        StepRequest {
            focus_id: SpaceId(1),
            base_input: &conf_inp,
            query_sig: 0x99AA_BBCC,
            telemetry: &telemetry,
            hop_budget: &mut b_conf,
            now_unix_sec: origin.saturating_add_sec(1),
        },
        None,
    )
    .expect("pre-lock confined turn");
    let mut ov_req = OverlaySpawnRequest::for_local_space(SpaceId(1), 0x99AA_BBCC);
    ov_req.min_strain_threshold = 0;
    let pre_lock_handle = rt_b
        .spawn_ephemeral_overlay(ov_req)
        .expect("pre-lock overlay");

    // Irreversibly lock BroadcastProfile on both paired worlds.
    let profile_a = rt_a.lock_broadcast_profile();
    let profile_b = rt_b.lock_broadcast_profile();
    assert!(rt_a.is_public_only_locked());
    assert!(rt_b.is_public_only_locked());
    assert_eq!(profile_a.public_base_crc32(), profile_b.public_base_crc32());
    assert_eq!(profile_a.locked_at_public_epoch(), 0);
    assert_eq!(profile_b.locked_at_public_epoch(), 0);
    assert_eq!(profile_b.locked_at_macro_epoch(), 1);
    assert_eq!(
        BroadcastProfile::from_locked_runtime(&rt_b).expect("derive from locked"),
        profile_b
    );

    // 1. Confined execution, timeless seeding, topology mutation to confined, and all overlay ops
    //    fail closed while broadcast lockout is active.
    let mut b_denied = StepBudget::new(4);
    let err_step = rt_b
        .step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &conf_inp,
                query_sig: 0x99AA_BBCC,
                telemetry: &telemetry,
                hop_budget: &mut b_denied,
                now_unix_sec: origin.saturating_add_sec(2),
            },
            None,
        )
        .unwrap_err();
    assert_eq!(err_step, RuntimeError::BroadcastLockoutActive(SpaceId(1)));
    assert!(!err_step.to_string().is_empty());

    let mut seed = BoundaryPulse::zeroed();
    seed.pulse_flags = PULSE_FLAG_OBSERVED | PULSE_FLAG_TIMELESS;
    assert_eq!(
        rt_b.seed_timeless_pulse(SpaceId(2), seed),
        Err(RuntimeError::BroadcastLockoutActive(SpaceId(2)))
    );

    assert_eq!(
        rt_b.commit_topology_mutation(
            mint_commit(LogicalEpoch::new(1)),
            &bp_mixed,
            DecayUnitSec::DISABLED,
            None,
        ),
        Err(RuntimeError::BroadcastLockoutActive(SpaceId(1)))
    );

    let err_ov = rt_b.spawn_ephemeral_overlay(ov_req).unwrap_err();
    assert_eq!(err_ov, OverlayError::BroadcastLockoutActive);
    assert!(!err_ov.to_string().is_empty());
    assert_eq!(
        rt_b.step_ephemeral_overlay(pre_lock_handle, &conf_inp, &telemetry),
        Err(OverlayError::BroadcastLockoutActive)
    );
    assert_eq!(
        rt_b.promote_ephemeral_overlay(
            pre_lock_handle,
            mint_commit(LogicalEpoch::new(1)),
            LogicalEpoch::new(1)
        ),
        Err(OverlayError::BroadcastLockoutActive)
    );
    assert_eq!(
        rt_b.delete_ephemeral_overlay_state(pre_lock_handle),
        Err(OverlayError::BroadcastLockoutActive)
    );

    // 2. LocalInclusive whole_view and resident_state clamp strictly to PublicOnly under lockout.
    assert_eq!(
        rt_b.whole_view(TelemetryScope::LocalInclusive).scope(),
        TelemetryScope::PublicOnly
    );
    assert_eq!(
        rt_b.whole_view(TelemetryScope::LocalInclusive)
            .overlay_summary(),
        None
    );
    assert!(
        rt_b.resident_state(SpaceId(1), TelemetryScope::LocalInclusive)
            .is_none()
    );

    // 3. Cross-runtime profile/view mismatch fails closed with BroadcastError::GraphMismatch.
    assert_eq!(
        profile_b.view(&rt_other).unwrap_err(),
        BroadcastError::RuntimeNotLocked
    );
    let profile_other = rt_other.lock_broadcast_profile();
    assert_eq!(
        profile_b.view(&rt_other).unwrap_err(),
        BroadcastError::GraphMismatch {
            expected_crc32: profile_b.public_base_crc32(),
            observed_crc32: profile_other.public_base_crc32(),
        }
    );
    let other_view = profile_other.view(&rt_other).expect("other view");
    assert_eq!(
        profile_b
            .emit_frame(&other_view, MapFilter::All)
            .unwrap_err(),
        BroadcastError::GraphMismatch {
            expected_crc32: profile_b.public_base_crc32(),
            observed_crc32: profile_other.public_base_crc32(),
        }
    );

    // 4. Paired-world 0-bit non-interference across identical public turns under BroadcastProfile.
    let pub_inp = public_input(0x1122_3344);
    for t in 10..13u64 {
        for rt in [&mut rt_a, &mut rt_b] {
            let mut b = StepBudget::new(4);
            rt.step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &pub_inp,
                    query_sig: 0x1122_3344,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(t),
                },
                None,
            )
            .expect("public turn under broadcast lockout");
        }
        let view_a = profile_a.view(&rt_a).expect("view A");
        let view_b = profile_b.view(&rt_b).expect("view B");
        let frame_a = profile_a
            .emit_frame(&view_a, MapFilter::All)
            .expect("frame A");
        let frame_b = profile_b
            .emit_frame(&view_b, MapFilter::All)
            .expect("frame B");
        assert_eq!(frame_a, frame_b);
        assert_eq!(frame_a.visible_space_count, 1);
    }

    // 5. `.lmnk 1.0` strictly rejects any unknown `debug_inspector` specification attribute.
    let rogue_lmnk = "lmnk 1.0\nspace root {\n    debug_inspector = true\n}\n";
    let bounds = [PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40); 2];
    assert!(
        compile_lmnk_source_to_audited_blueprint(
            rogue_lmnk,
            "rogue.lmnk",
            bounds,
            ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
        )
        .is_err(),
        ".lmnk must reject unknown debug_inspector attribute fail-closed"
    );
}

#[cfg(all(debug_assertions, feature = "debug-inspector"))]
#[test]
fn debug_inspector_feature_tracks_live_overlays_and_lockout_read_only() {
    let bp = build_blueprint("dbg_root", true);
    let origin = WallClockSec::new(1_760_000_000);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt");

    let snap0 = liminika_runtime::confinement::debug_inspector::inspect_runtime_debug(&rt);
    assert_eq!(snap0, rt.debug_inspector_snapshot());
    assert!(!snap0.public_only_locked);
    assert_eq!(snap0.space_count, 3);
    assert_eq!(snap0.public_space_count, 1);
    assert_eq!(snap0.active_overlay_count, 0);

    let mut req = OverlaySpawnRequest::for_local_space(SpaceId(1), 0x99AA_BBCC);
    req.min_strain_threshold = 0;
    let _h = rt.spawn_ephemeral_overlay(req).expect("spawn overlay");
    let snap1 = rt.debug_inspector_snapshot();
    assert_eq!(snap1.active_overlay_count, 1);

    let _profile = rt.lock_broadcast_profile();
    let snap2 = rt.debug_inspector_snapshot();
    assert!(snap2.public_only_locked);
    assert_eq!(snap2.active_overlay_count, 0);
}
