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
    AbsenceClockMode, AxisTelemetrySource, BroadcastError, BroadcastProfile, DecayUnitSec,
    GraphBlueprint, MapFilter, NoopStateStore, OverlayError, OverlaySpawnRequest, PageLocator,
    ParentBinding, RootDomain, Runtime, RuntimeError, SimEvent, SimEventKind, SpaceBlueprint,
    SpaceId, StepRequest, TelemetryScope, WallClockSec, compile_lmnk_source_to_audited_blueprint,
    format_ddmin_map_json, format_ddmin_map_mermaid, simulate_blueprint_events,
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

    // Spawn an overlay in rt_a and another in rt_b (both occupy slot 0, gen 1).
    let mut req = OverlaySpawnRequest::for_local_space(SpaceId(1), 0x99AA_BBCC);
    req.min_strain_threshold = 0;
    let handle_a = rt_a.spawn_ephemeral_overlay(req).expect("spawn in rt_a");
    let handle_b = rt_b.spawn_ephemeral_overlay(req).expect("spawn in rt_b");
    assert_eq!(handle_a.slot_index(), 0);
    assert_eq!(handle_b.slot_index(), 0);
    assert_eq!(handle_a.generation(), handle_b.generation());
    assert_eq!(
        handle_a.biba_pin().public_base_crc32(),
        rt_a.graph().public_base_crc32()
    );
    assert_eq!(handle_a.biba_pin().public_macro_epoch(), 1);
    assert_ne!(handle_a.biba_pin(), handle_b.biba_pin());

    // 1. Cross-runtime injection (distinct blueprint): passing handle_a into rt_b MUST fail closed
    //    with `OverlayError::RuntimeMismatch` on step, promote, delete, and snapshot even though
    //    slot 0 / generation 1 is live in rt_b.
    let conf_inp = confined_input(0x99AA_BBCC);
    assert_eq!(
        rt_b.step_ephemeral_overlay(handle_a, &conf_inp, &telemetry),
        Err(OverlayError::RuntimeMismatch)
    );
    assert_eq!(
        rt_b.promote_ephemeral_overlay(
            handle_a,
            mint_commit(LogicalEpoch::new(1)),
            LogicalEpoch::new(1)
        ),
        Err(OverlayError::RuntimeMismatch)
    );
    assert_eq!(
        rt_b.delete_ephemeral_overlay_state(handle_a),
        Err(OverlayError::RuntimeMismatch)
    );
    assert!(!OverlayError::RuntimeMismatch.to_string().is_empty());
    assert!(
        rt_b.whole_view(TelemetryScope::LocalInclusive)
            .overlay_snapshot(handle_a)
            .is_none()
    );

    // 1b. Identical-blueprint cross-runtime injection: a second Runtime built from the exact same
    //     blueprint (`bp_a`) at the exact same `public_macro_epoch == 1` MUST reject `handle_a`
    //     on step, promote, delete, and snapshot via non-public `RuntimeId`.
    let mut rt_a_clone = Runtime::new(
        &bp_a,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_a_clone");
    let mut b_clone = StepBudget::new(4);
    rt_a_clone
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &pub_inp,
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b_clone,
                now_unix_sec: origin.saturating_add_sec(1),
            },
            None,
        )
        .expect("public turn on rt_a_clone");
    let _handle_a_clone = rt_a_clone
        .spawn_ephemeral_overlay(req)
        .expect("spawn in rt_a_clone");
    assert_eq!(
        rt_a.graph().public_base_crc32(),
        rt_a_clone.graph().public_base_crc32()
    );
    assert_eq!(
        rt_a_clone.step_ephemeral_overlay(handle_a, &conf_inp, &telemetry),
        Err(OverlayError::RuntimeMismatch)
    );
    assert_eq!(
        rt_a_clone.promote_ephemeral_overlay(
            handle_a,
            mint_commit(LogicalEpoch::new(1)),
            LogicalEpoch::new(1)
        ),
        Err(OverlayError::RuntimeMismatch)
    );
    assert_eq!(
        rt_a_clone.delete_ephemeral_overlay_state(handle_a),
        Err(OverlayError::RuntimeMismatch)
    );
    assert!(
        rt_a_clone
            .whole_view(TelemetryScope::LocalInclusive)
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

    let err_step = rt_a
        .step_ephemeral_overlay(handle_a, &conf_inp, &telemetry)
        .unwrap_err();
    assert_eq!(
        err_step,
        OverlayError::IntegrityPinMismatch {
            expected_crc32: rt_a.graph().public_base_crc32(),
            observed_crc32: rt_a.graph().public_base_crc32(),
            expected_macro_epoch: 1,
            observed_macro_epoch: 2,
        }
    );
    assert!(!err_step.to_string().is_empty());

    let current_ep = rt_a
        .whole_view(TelemetryScope::LocalInclusive)
        .effective_macro_epoch();
    assert_eq!(
        rt_a.promote_ephemeral_overlay(handle_a, mint_commit(current_ep), current_ep),
        Err(OverlayError::IntegrityPinMismatch {
            expected_crc32: rt_a.graph().public_base_crc32(),
            observed_crc32: rt_a.graph().public_base_crc32(),
            expected_macro_epoch: 1,
            observed_macro_epoch: 2,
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

    // Drive heavy confined activity (5 turns) AND spawn a live ephemeral overlay in World B before
    // locking; World A executes 0 confined turns.
    let conf_inp = confined_input(0x99AA_BBCC);
    for tick in 1..=5u64 {
        let mut b_conf = StepBudget::new(4);
        rt_b.step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &conf_inp,
                query_sig: 0x99AA_BBCC,
                telemetry: &telemetry,
                hop_budget: &mut b_conf,
                now_unix_sec: origin.saturating_add_sec(tick),
            },
            None,
        )
        .expect("pre-lock confined turn");
    }
    let mut ov_req = OverlaySpawnRequest::for_local_space(SpaceId(1), 0x99AA_BBCC);
    ov_req.min_strain_threshold = 0;
    let pre_lock_handle = rt_b
        .spawn_ephemeral_overlay(ov_req)
        .expect("pre-lock overlay");

    // Capture a valid persistent-release witness before lockout to prove post-lockout refusal.
    let pre_lock_release_witness = rt_b
        .authorize_persistent_release(SpaceId(1))
        .expect("pre-lock persistent witness");

    // Irreversibly lock BroadcastProfile on both paired worlds.
    let profile_a = rt_a.lock_broadcast_profile();
    let profile_b = rt_b.lock_broadcast_profile();
    assert!(rt_a.is_public_only_locked());
    assert!(rt_b.is_public_only_locked());
    // 0-bit paired-world non-interference on all public BroadcastProfile fields and Debug output.
    assert_eq!(profile_a.public_base_crc32(), profile_b.public_base_crc32());
    assert_eq!(profile_a.locked_at_public_epoch(), 0);
    assert_eq!(profile_b.locked_at_public_epoch(), 0);
    assert_eq!(format!("{profile_a:?}"), format!("{profile_b:?}"));
    assert!(!format!("{profile_a:?}").contains("runtime_id"));
    assert_eq!(
        BroadcastProfile::from_locked_runtime(&rt_b).expect("derive from locked"),
        profile_b
    );

    // 1. Confined execution, timeless seeding, ALL topology mutations (both confined and
    //    public-only), persistent release, confined residency release, and all overlay ops fail
    //    closed while broadcast lockout is active.
    let mut b_denied = StepBudget::new(4);
    let err_step = rt_b
        .step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &conf_inp,
                query_sig: 0x99AA_BBCC,
                telemetry: &telemetry,
                hop_budget: &mut b_denied,
                now_unix_sec: origin.saturating_add_sec(6),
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
        Err(RuntimeError::BroadcastLockoutActive(SpaceId(0)))
    );
    assert_eq!(
        rt_b.commit_topology_mutation(
            mint_commit(LogicalEpoch::new(1)),
            &bp_pub_only,
            DecayUnitSec::DISABLED,
            None,
        ),
        Err(RuntimeError::BroadcastLockoutActive(SpaceId(0)))
    );
    assert_eq!(
        rt_b.authorize_persistent_release(SpaceId(0)),
        Err(RuntimeError::BroadcastLockoutActive(SpaceId(0)))
    );
    assert_eq!(
        rt_b.release_persistent(pre_lock_release_witness),
        Err(RuntimeError::BroadcastLockoutActive(SpaceId(1)))
    );
    assert_eq!(
        rt_b.release_residency(SpaceId(1)),
        Err(RuntimeError::BroadcastLockoutActive(SpaceId(1)))
    );
    assert!(!rt_b.reset_fault_isolation(SpaceId(1)));
    assert_eq!(rt_b.tick_ephemeral_overlay_decay(), 0);
    assert!(
        rt_b.preview_surviving_banks(
            SpaceId(1),
            origin.saturating_add_sec(6),
            TelemetryScope::LocalInclusive,
        )
        .is_none()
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

    // 3. Cross-runtime profile/view mismatch fails closed with GraphMismatch (distinct CRC) AND
    //    RuntimeMismatch (identical public_base_crc32 across distinct Runtime instances).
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
    // Identical `public_base_crc32` between `rt_a` and `rt_b` still fails closed with RuntimeMismatch.
    assert_eq!(
        profile_a.view(&rt_b).unwrap_err(),
        BroadcastError::RuntimeMismatch
    );
    let view_b_tmp = profile_b.view(&rt_b).expect("view b");
    assert_eq!(
        profile_a
            .emit_frame(&view_b_tmp, MapFilter::All)
            .unwrap_err(),
        BroadcastError::RuntimeMismatch
    );
    assert!(!BroadcastError::RuntimeMismatch.to_string().is_empty());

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
        // Re-deriving BroadcastProfile after subsequent public turns preserves original lock epoch.
        assert_eq!(
            BroadcastProfile::from_locked_runtime(&rt_b)
                .expect("re-derive")
                .locked_at_public_epoch(),
            0
        );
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

#[test]
fn step_public_pathless_rejects_confined_and_secret_inputs_with_zero_mutation() {
    let bp = build_blueprint("pathless_root", true);
    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetry([2_048, 2_048]);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt");

    let snap_before = (
        rt.public_whole_view().effective_macro_epoch(),
        rt.whole_view(TelemetryScope::LocalInclusive)
            .effective_macro_epoch(),
        rt.public_whole_view().public_resident_space_count(),
        rt.whole_view(TelemetryScope::LocalInclusive)
            .confined_resident_space_count(),
        rt.public_trace_store().total_emitted(),
        rt.confined_trace_total_emitted(),
    );

    // 1. Confined space ID rejected fail-closed with zero state mutation.
    let pub_inp = public_input(0x1122_3344);
    let mut b1 = StepBudget::new(4);
    assert_eq!(
        rt.step_public_pathless(StepRequest {
            focus_id: SpaceId(1),
            base_input: &pub_inp,
            query_sig: 0x1122_3344,
            telemetry: &telemetry,
            hop_budget: &mut b1,
            now_unix_sec: origin.saturating_add_sec(1),
        }),
        Err(RuntimeError::ConfidentialInputInPortableSpace(SpaceId(1)))
    );

    // 2. Active confidential observation targeting portable space rejected with zero mutation.
    let conf_inp = confined_input(0x1122_3344);
    let mut b2 = StepBudget::new(4);
    assert_eq!(
        rt.step_public_pathless(StepRequest {
            focus_id: SpaceId(0),
            base_input: &conf_inp,
            query_sig: 0x1122_3344,
            telemetry: &telemetry,
            hop_budget: &mut b2,
            now_unix_sec: origin.saturating_add_sec(2),
        }),
        Err(RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0)))
    );

    // 3. Smuggled confidential observation on an inactive port slot also rejected with zero mutation.
    let mut smuggled = public_input(0x1122_3344);
    smuggled.observations[2].policy_tag = POLICY_TAG_SECRET;
    let mut b3 = StepBudget::new(4);
    assert_eq!(
        rt.step_public_pathless(StepRequest {
            focus_id: SpaceId(0),
            base_input: &smuggled,
            query_sig: 0x1122_3344,
            telemetry: &telemetry,
            hop_budget: &mut b3,
            now_unix_sec: origin.saturating_add_sec(3),
        }),
        Err(RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0)))
    );

    // 4. Transitively contaminated child under a local_only parent rejected fail-closed.
    let mut bp_trans = bp.clone();
    bp_trans.spaces.push(SpaceBlueprint {
        name: "tainted_child".to_string(),
        parents: vec![ParentBinding { parent: 1, port: 1 }],
        required_parent_mask: 0,
        role_flags: 0,
        temporal_kind: TemporalKind::Temporal,
        is_local_only: true,
        locality_sig_hint: 0x2233_4455,
        space_tag: 9,
        topology: make_topo(true, false),
        bound_specs: [PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40); 2],
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
        page_locator: PageLocator {
            blueprint_rel: "confinement.lmnk".to_string(),
            state_rel: None,
        },
        executor_slot: None,
        absence_mode: Some(AbsenceClockMode::DISABLED),
        root_domain: Some(RootDomain::State),
    });
    let mut rt_trans = Runtime::new(
        &bp_trans,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_trans");
    let mut b4 = StepBudget::new(4);
    assert_eq!(
        rt_trans.step_public_pathless(StepRequest {
            focus_id: SpaceId(3),
            base_input: &pub_inp,
            query_sig: 0x2233_4455,
            telemetry: &telemetry,
            hop_budget: &mut b4,
            now_unix_sec: origin.saturating_add_sec(4),
        }),
        Err(RuntimeError::ConfidentialInputInPortableSpace(SpaceId(3)))
    );

    // Verify 0-mutation INV-11 atomicity across all rejected calls on `rt`.
    let snap_after = (
        rt.public_whole_view().effective_macro_epoch(),
        rt.whole_view(TelemetryScope::LocalInclusive)
            .effective_macro_epoch(),
        rt.public_whole_view().public_resident_space_count(),
        rt.whole_view(TelemetryScope::LocalInclusive)
            .confined_resident_space_count(),
        rt.public_trace_store().total_emitted(),
        rt.confined_trace_total_emitted(),
    );
    assert_eq!(snap_before, snap_after);
    assert_eq!(b1.remaining(), 4);
    assert_eq!(b2.remaining(), 4);
    assert_eq!(b3.remaining(), 4);
}

#[test]
fn release_persistent_rejects_foreign_runtime_and_stale_epoch_witnesses() {
    let bp = build_blueprint("persist_root", true);
    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetry([2_048, 2_048]);
    let mut rt_a = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_a");
    let mut rt_b = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_b");

    // 1. Cross-runtime witness from identical blueprint fails closed with InvalidReleaseWitness.
    let w_a = rt_a
        .authorize_persistent_release(SpaceId(1))
        .expect("witness from rt_a");
    assert!(!format!("{w_a:?}").contains("runtime_id"));
    let err_foreign = rt_b
        .release_persistent(w_a)
        .expect_err("foreign runtime witness must fail closed");
    assert_eq!(err_foreign, RuntimeError::InvalidReleaseWitness(SpaceId(1)));
    assert!(!err_foreign.to_string().is_empty());
    assert_eq!(rt_b.session_lease_epoch(), 0);

    // 2. Stale witness after epoch advance fails closed with StaleReleaseWitness.
    let w_stale = rt_a
        .authorize_persistent_release(SpaceId(1))
        .expect("witness at epoch 0");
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
    .expect("advance epoch");
    let err_stale = rt_a
        .release_persistent(w_stale)
        .expect_err("stale witness must fail closed");
    assert_eq!(
        err_stale,
        RuntimeError::StaleReleaseWitness {
            space_id: SpaceId(1),
            issued_epoch: LogicalEpoch::ZERO,
            current_epoch: LogicalEpoch::new(1),
        }
    );
    assert!(!err_stale.to_string().is_empty());
    assert_eq!(rt_a.session_lease_epoch(), 0);

    // 3. Fresh matching witness succeeds cleanly.
    let w_fresh = rt_a
        .authorize_persistent_release(SpaceId(1))
        .expect("fresh witness at epoch 1");
    let rep = rt_a
        .release_persistent(w_fresh)
        .expect("valid persistent release");
    assert!(!rep.disk_preserved);
    assert_eq!(rep.session_lease_epoch, 1);
}

#[test]
fn four_way_public_only_zero_bit_non_interference_matrix() {
    let bp_a = build_blueprint("ni_matrix_root", false);
    let bp_b = build_blueprint("ni_matrix_root", true);
    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetry([2_048, 2_048]);
    let pub_inp = public_input(0x1122_3344);
    let conf_inp = confined_input(0x99AA_BBCC);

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

    // World B runs 6 confined turns + overlay before broadcast lock; World A runs 0 confined turns.
    for tick in 1..=6u64 {
        let mut bc = StepBudget::new(4);
        rt_b.step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &conf_inp,
                query_sig: 0x99AA_BBCC,
                telemetry: &telemetry,
                hop_budget: &mut bc,
                now_unix_sec: origin.saturating_add_sec(tick),
            },
            None,
        )
        .expect("world B confined turn");
    }
    let mut ov = OverlaySpawnRequest::for_local_space(SpaceId(1), 0x99AA_BBCC);
    ov.min_strain_threshold = 0;
    let _ = rt_b.spawn_ephemeral_overlay(ov).expect("world B overlay");

    // Path 1: BroadcastProfile + BroadcastFrame.
    let prof_a = rt_a.lock_broadcast_profile();
    let prof_b = rt_b.lock_broadcast_profile();
    assert_eq!(prof_a.public_base_crc32(), prof_b.public_base_crc32());
    assert_eq!(
        prof_a.locked_at_public_epoch(),
        prof_b.locked_at_public_epoch()
    );
    assert_eq!(format!("{prof_a:?}"), format!("{prof_b:?}"));

    // Path 2: step_public_pathless across identical public turns.
    let mut b_pa = StepBudget::new(4);
    let mut b_pb = StepBudget::new(4);
    let pulse_a = rt_a
        .step_public_pathless(StepRequest {
            focus_id: SpaceId(0),
            base_input: &pub_inp,
            query_sig: 0x1122_3344,
            telemetry: &telemetry,
            hop_budget: &mut b_pa,
            now_unix_sec: origin.saturating_add_sec(20),
        })
        .expect("pathless A");
    let pulse_b = rt_b
        .step_public_pathless(StepRequest {
            focus_id: SpaceId(0),
            base_input: &pub_inp,
            query_sig: 0x1122_3344,
            telemetry: &telemetry,
            hop_budget: &mut b_pb,
            now_unix_sec: origin.saturating_add_sec(20),
        })
        .expect("pathless B");
    assert_eq!(pulse_a.into_inner(), pulse_b.into_inner());

    // Path 1b: BroadcastFrame after public step.
    let frame_a = prof_a
        .emit_frame(&prof_a.view(&rt_a).expect("vA"), MapFilter::All)
        .expect("fA");
    let frame_b = prof_b
        .emit_frame(&prof_b.view(&rt_b).expect("vB"), MapFilter::All)
        .expect("fB");
    assert_eq!(frame_a, frame_b);

    // Path 3: WholeView PublicOnly parity (telemetry, strain, epoch, Mermaid, recall, trace).
    let wv_a = rt_a.public_whole_view();
    let wv_b = rt_b.public_whole_view();
    assert_eq!(wv_a.effective_macro_epoch(), wv_b.effective_macro_epoch());
    assert_eq!(wv_a.visible_space_count(), wv_b.visible_space_count());
    assert_eq!(wv_a.live_telemetry(), wv_b.live_telemetry());
    assert_eq!(wv_a.prior_telemetry(), wv_b.prior_telemetry());
    assert_eq!(wv_a.boundary_strain(), wv_b.boundary_strain());
    assert_eq!(
        wv_a.render_live_mermaid(MapFilter::All),
        wv_b.render_live_mermaid(MapFilter::All)
    );
    assert_eq!(rt_a.public_recall_count(), rt_b.public_recall_count());
    assert_eq!(
        wv_a.public_trace_store().total_emitted(),
        wv_b.public_trace_store().total_emitted()
    );

    // Path 4: ddmin --map JSON v1 + Mermaid under PublicOnly.
    let evs_a = vec![SimEvent {
        step_index: 0,
        space_index: 0,
        kind: SimEventKind::PublicNominal,
        conflict_q7: 0,
    }];
    let evs_b = vec![
        SimEvent {
            step_index: 0,
            space_index: 0,
            kind: SimEventKind::PublicNominal,
            conflict_q7: 0,
        },
        SimEvent {
            step_index: 1,
            space_index: 1,
            kind: SimEventKind::LocalConfined,
            conflict_q7: 96,
        },
        SimEvent {
            step_index: 2,
            space_index: 1,
            kind: SimEventKind::LocalOverlayProbe,
            conflict_q7: 0,
        },
    ];
    let rep_a = simulate_blueprint_events(&bp_a, &evs_a).expect("sim A");
    let rep_b = simulate_blueprint_events(&bp_b, &evs_b).expect("sim B");
    assert_eq!(
        format_ddmin_map_json(
            "ni_matrix.lmnk",
            rt_a.graph(),
            &rep_a,
            TelemetryScope::PublicOnly
        ),
        format_ddmin_map_json(
            "ni_matrix.lmnk",
            rt_b.graph(),
            &rep_b,
            TelemetryScope::PublicOnly
        )
    );
    assert_eq!(
        format_ddmin_map_mermaid(rt_a.graph(), &rep_a, TelemetryScope::PublicOnly),
        format_ddmin_map_mermaid(rt_b.graph(), &rep_b, TelemetryScope::PublicOnly)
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

#[test]
fn commit_topology_mutation_invalidates_stale_release_witness_and_release_evicts_overlays_ni() {
    use liminika_runtime::{ShadowBranchRequest, ShadowStepRequest};

    let bp = build_blueprint("topo_mut_a", true);
    let bp_next = build_blueprint("topo_mut_b", true);
    let origin = WallClockSec::new(1_760_000_500);
    let telemetry = StaticTelemetry([1_024, 1_024]);

    // 1. Stale HumanPersistentReleaseWitness minted before commit_topology_mutation MUST be
    //    rejected after topology replacement even when SpaceId(1) exists in the new graph.
    let mut rt_mut = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_mut");
    let stale_witness = rt_mut
        .authorize_persistent_release(SpaceId(1))
        .expect("authorize witness");
    let epoch_before = rt_mut
        .whole_view(TelemetryScope::LocalInclusive)
        .effective_macro_epoch();
    rt_mut
        .commit_topology_mutation(
            mint_commit(LogicalEpoch::new(1)),
            &bp_next,
            DecayUnitSec::DISABLED,
            None,
        )
        .expect("commit_topology_mutation succeeds");
    assert!(
        rt_mut
            .whole_view(TelemetryScope::LocalInclusive)
            .effective_macro_epoch()
            .raw()
            > epoch_before.raw(),
        "commit_topology_mutation must monotonically advance macro_epoch"
    );
    assert!(matches!(
        rt_mut.release_persistent(stale_witness),
        Err(RuntimeError::StaleReleaseWitness {
            space_id: SpaceId(1),
            ..
        })
    ));

    // 2. Paired-world 0-bit NI + anchor overlay eviction on `release_persistent(confined)`:
    //    world_a spawns an overlay anchored on SpaceId(1) and then releases SpaceId(1);
    //    world_b never spawns or releases any confined overlay. Both PublicOnly views stay
    //    bit-identical while world_a's overlay handle becomes stale with zero residue.
    let mut world_a = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world_a");
    let mut world_b = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world_b");
    let pub_inp = public_input(0x2222_3333);
    for rt in [&mut world_a, &mut world_b] {
        let mut b = StepBudget::new(4);
        rt.step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &pub_inp,
                query_sig: 0x2222_3333,
                telemetry: &telemetry,
                hop_budget: &mut b,
                now_unix_sec: origin.saturating_add_sec(1),
            },
            None,
        )
        .expect("public step");
        rt.focus_window_and_release(SpaceId(0), 2, TelemetryScope::PublicOnly)
            .expect("public focus_window");
    }

    let mut req = OverlaySpawnRequest::for_local_space(SpaceId(1), 0xABCD_1234);
    req.min_strain_threshold = 0;
    let ov_handle = world_a
        .spawn_ephemeral_overlay(req)
        .expect("spawn confined overlay");
    world_a
        .focus_window_and_release(SpaceId(1), 2, TelemetryScope::LocalInclusive)
        .expect("local focus_window");
    assert_eq!(
        world_a
            .whole_view(TelemetryScope::LocalInclusive)
            .has_overlay_residue(),
        Some(true)
    );

    let witness_a = world_a
        .authorize_persistent_release(SpaceId(1))
        .expect("authorize witness_a");
    world_a
        .release_persistent(witness_a)
        .expect("release confined space");
    assert_eq!(
        world_a
            .whole_view(TelemetryScope::LocalInclusive)
            .has_overlay_residue(),
        Some(false),
        "release_persistent must evict and scrub overlays anchored on the released space"
    );
    assert_eq!(
        world_a.step_ephemeral_overlay(ov_handle, &confined_input(0xABCD_1234), &telemetry),
        Err(OverlayError::StaleHandle(ov_handle))
    );
    assert!(
        world_a
            .active_window(TelemetryScope::LocalInclusive)
            .iter()
            .all(|e| e.space_id != SpaceId(1))
    );

    // 0-bit NI: PublicOnly WholeView, Mermaid, window entries, and macro_epoch remain identical.
    assert_eq!(
        world_a
            .whole_view(TelemetryScope::PublicOnly)
            .effective_macro_epoch(),
        world_b
            .whole_view(TelemetryScope::PublicOnly)
            .effective_macro_epoch()
    );
    assert_eq!(
        world_a
            .whole_view(TelemetryScope::PublicOnly)
            .render_live_mermaid(MapFilter::All),
        world_b
            .whole_view(TelemetryScope::PublicOnly)
            .render_live_mermaid(MapFilter::All)
    );
    assert_eq!(
        world_a.active_window(TelemetryScope::PublicOnly),
        world_b.active_window(TelemetryScope::PublicOnly)
    );

    // 3. Unselected Shadow verdict when slot 0 is None stamps the first active slot's
    //    focus SpaceId (NOT SpaceId(0)) into the trace record.
    let mut bad_inp = confined_input(0x5555_6666);
    bad_inp.external_fault = true;
    let mut b_sh = StepBudget::new(4);
    let _sh_out = world_a
        .step_shadow_confined(
            ShadowStepRequest {
                branches: [
                    None,
                    None,
                    Some(ShadowBranchRequest {
                        focus_id: SpaceId(2),
                        base_input: &bad_inp,
                        query_sig: 0x5555_6666,
                        cost: 5,
                        branch_tag: 99,
                        masked: false,
                    }),
                    None,
                ],
                required_mask: 0b0100,
                telemetry: &telemetry,
                hop_budget: &mut b_sh,
                now_unix_sec: origin.saturating_add_sec(2),
            },
            None,
        )
        .expect("confined shadow step with slot 0 absent");
    let batch = world_a
        .confined_trace_snapshot()
        .expect("confined trace snapshot");
    let last_rec = batch
        .record_at(batch.len().saturating_sub(1))
        .expect("unselected fault verdict must emit confined trace record");
    assert_eq!(
        last_rec.space_id, 2,
        "unselected shadow trace must record active slot 2 focus SpaceId(2), not SpaceId(0)"
    );
}
