// name: substrate/interpretation/runtime/tests/spatial_boundary_cut.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Spatial Boundary Cut property tests covering `Runtime` across ALL internal subsystems:
//! `fault_isolated`, `critical_fault_log`, `overlay_pool` (live + promoted), `public_window`,
//! `local_window`, `observer_index`, `telemetry_index`, `trace_store`, `ingress_ring`, and
//! `recall`.
//!
//! Verifies:
//! 1. `commit_topology_mutation` reusing numeric `SpaceId(0..4)` purges every stale canary and
//!    rejects pre-mutation `HumanPersistentReleaseWitness` handles fail-closed.
//! 2. `release_persistent` purges `observer_index`, `telemetry_index`, `overlay_pool`, windows,
//!    fault state, and recall for the deleted space while maintaining strict 0-bit
//!    non-interference on `PublicOnly` observations when releasing a `Confined` space.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use liminika_codec::{
    DecayUnitSec, DormantSpaceState, GraphBlueprint, PageLocator, ParentBinding, PersistenceMode,
    SpaceBindingSpec, SpaceBlueprint, SpaceId, SpaceStateStore, StateLoadExpectation,
    StateStoreError, WallClockSec,
};
use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_TEMPORAL, PhysicalBoundSpec,
    PortSpec, ResidualPolicy, SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPath, BoundaryPulse, Clearance, Commit, LACUNA_CODE_EXTERIOR,
    LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED, LogicalEpoch, POLICY_TAG_LOCAL_ONLY,
    POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, PULSE_FLAG_FAULT, PathBound, PolicyTag,
    PortObservation, Q7_MAX, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame,
    ScopeMasks, TemporalKind, pack_pulse_state,
};
use liminika_runtime::{
    AxisTelemetrySource, ChildFrame, FrameBoundary, OverlaySpawnRequest, ParentFrame, RecallQuery,
    Runtime, RuntimeError, SpaceOperationalStatus, StepRequest, TelemetryScope,
    default_runtime_bounds, default_runtime_residual,
};

#[derive(Default)]
struct InMemoryStore {
    slots: Arc<Mutex<BTreeMap<String, DormantSpaceState>>>,
}

impl SpaceStateStore for InMemoryStore {
    fn mode(&self) -> PersistenceMode {
        PersistenceMode::Persistent
    }

    fn compute_space_binding(&self, _spec: SpaceBindingSpec<'_>) -> [u8; 32] {
        [0x42u8; 32]
    }

    fn load_state(
        &self,
        rel_path: &str,
        _expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        Ok(self
            .slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(rel_path)
            .cloned())
    }

    fn save_state(
        &self,
        rel_path: &str,
        _space_binding_blake3: [u8; 32],
        state: &DormantSpaceState,
    ) -> Result<(), StateStoreError> {
        self.slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(rel_path.to_string(), state.clone());
        Ok(())
    }

    fn delete_state(&self, rel_path: &str) -> Result<(), StateStoreError> {
        self.slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(rel_path);
        Ok(())
    }
}

struct StaticTelemetry;

impl AxisTelemetrySource for StaticTelemetry {
    fn sample_q15(&self) -> [u16; 2] {
        [2_048, 2_048]
    }

    fn faults(&self) -> [bool; 2] {
        [false, false]
    }
}

fn build_space_topology(is_confined: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 4;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL,
    );
    let (tag, restrict) = if is_confined {
        (
            PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        )
    } else {
        (PolicyTag::NONE, 0)
    };
    for port in topo.ports.iter_mut().take(4).skip(1) {
        *port = PortSpec::new(tag, restrict, 0);
    }
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);
    topo
}

fn build_mixed_blueprint() -> GraphBlueprint {
    GraphBlueprint {
        spaces: vec![
            SpaceBlueprint {
                name: "pub_root".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x1000_0001,
                space_tag: 0,
                topology: build_space_topology(false),
                bound_specs: default_runtime_bounds(),
                residual: default_runtime_residual(),
                page_locator: PageLocator {
                    blueprint_rel: "mixed.lmnk".to_string(),
                    state_rel: Some("states/pub_root.lmnkl".to_string()),
                },
                executor_slot: None,
                absence_mode: None,
                root_domain: None,
            },
            SpaceBlueprint {
                name: "pub_child".to_string(),
                parents: vec![ParentBinding { parent: 0, port: 1 }],
                required_parent_mask: 0,
                role_flags: 0,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x1000_0002,
                space_tag: 0,
                topology: build_space_topology(false),
                bound_specs: default_runtime_bounds(),
                residual: default_runtime_residual(),
                page_locator: PageLocator {
                    blueprint_rel: "mixed.lmnk".to_string(),
                    state_rel: Some("states/pub_child.lmnkl".to_string()),
                },
                executor_slot: None,
                absence_mode: None,
                root_domain: None,
            },
            SpaceBlueprint {
                name: "confined_a".to_string(),
                parents: vec![ParentBinding { parent: 0, port: 2 }],
                required_parent_mask: 0,
                role_flags: 0,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: true,
                locality_sig_hint: 0xC0FF_EE01,
                space_tag: 0,
                topology: build_space_topology(true),
                bound_specs: default_runtime_bounds(),
                residual: default_runtime_residual(),
                page_locator: PageLocator {
                    blueprint_rel: "mixed.lmnk".to_string(),
                    state_rel: Some("states/confined_a.lmnkl".to_string()),
                },
                executor_slot: None,
                absence_mode: None,
                root_domain: None,
            },
            SpaceBlueprint {
                name: "confined_b".to_string(),
                parents: vec![ParentBinding { parent: 0, port: 3 }],
                required_parent_mask: 0,
                role_flags: 0,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: true,
                locality_sig_hint: 0xC0FF_EE02,
                space_tag: 0,
                topology: build_space_topology(true),
                bound_specs: default_runtime_bounds(),
                residual: default_runtime_residual(),
                page_locator: PageLocator {
                    blueprint_rel: "mixed.lmnk".to_string(),
                    state_rel: Some("states/confined_b.lmnkl".to_string()),
                },
                executor_slot: None,
                absence_mode: None,
                root_domain: None,
            },
        ],
        cross_links: Vec::new(),
    }
}

fn build_replacement_public_blueprint() -> GraphBlueprint {
    GraphBlueprint {
        spaces: (0..4u32)
            .map(|idx| SpaceBlueprint {
                name: format!("fresh_pub_{idx}"),
                parents: if idx == 0 {
                    Vec::new()
                } else {
                    vec![ParentBinding {
                        parent: 0,
                        port: idx as u8,
                    }]
                },
                required_parent_mask: 0,
                role_flags: if idx == 0 { PORT_ROLE_ANCHOR } else { 0 },
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x2000_0000 + idx,
                space_tag: 0,
                topology: build_space_topology(false),
                bound_specs: default_runtime_bounds(),
                residual: default_runtime_residual(),
                page_locator: PageLocator {
                    blueprint_rel: "fresh.lmnk".to_string(),
                    state_rel: Some(format!("states/fresh_pub_{idx}.lmnkl")),
                },
                executor_slot: None,
                absence_mode: None,
                root_domain: None,
            })
            .collect(),
        cross_links: Vec::new(),
    }
}

fn mint_real_commit_clearance_at(
    target_epoch: LogicalEpoch,
) -> Clearance<Commit, liminika_kernel::JunctionMatchInfo> {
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
        contact_lens: ContactLens::open(0x5566_7788, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 8,
    };
    let mut st = KernelState::new(0, 0);
    st.epoch_id = LogicalEpoch::new(target_epoch.raw().saturating_sub(1));
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b11,
        read: 0b11,
        write: 0,
    });
    for obs in inp.observations.iter_mut().take(2) {
        *obs = PortObservation {
            locality_sig: 0x5566_7788,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            conflict_q7: 64,
            confidence_q7: Q7_MAX,
            ..PortObservation::unobserved()
        };
    }
    step_kernel(&topo, &policy, &mut st, &inp)
        .take_commit_clearance()
        .expect("authentic Lv.1 Commit clearance")
}

fn make_exterior_input(sig: u32, confined: bool) -> KernelInput {
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b11,
        read: 0b11,
        write: 0,
    });
    inp.load_sample_q15 = 4_096;
    inp.observations[0] = PortObservation {
        locality_sig: sig,
        lacuna_code: LACUNA_CODE_INTERIOR,
        conflict_q7: 72,
        confidence_q7: 112,
        age_epochs: AgeEpochs::new(3),
        ..PortObservation::unobserved()
    };
    inp.observations[1] = PortObservation {
        locality_sig: sig,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        conflict_q7: 72,
        confidence_q7: 112,
        policy_tag: if confined {
            POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY
        } else {
            0
        },
        restrict_mask: if confined {
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS
        } else {
            0
        },
        ..PortObservation::unobserved()
    };
    inp
}

#[test]
fn spatial_boundary_cut_commit_topology_mutation_purges_all_subsystems_and_stale_witnesses() {
    let bp = build_mixed_blueprint();
    let origin = WallClockSec::new(1_770_000_000);
    let telemetry = StaticTelemetry;
    let mut rt = Runtime::new(
        &bp,
        Box::new(InMemoryStore::default()),
        16,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("init runtime");

    // 1. Populate public + confined spaces across every subsystem with high-signal canaries.
    let pub_inp = make_exterior_input(0x1111_2222, false);
    let conf_inp = make_exterior_input(0xDEAD_C0DE, true);
    for i in 0..2u32 {
        let mut b = StepBudget::new(8);
        rt.step_space(
            StepRequest {
                focus_id: SpaceId(i),
                base_input: &pub_inp,
                query_sig: 0x1111_2222,
                telemetry: &telemetry,
                hop_budget: &mut b,
                now_unix_sec: WallClockSec::new(origin.raw() + u64::from(i)),
            },
            None,
        )
        .expect("public step");
    }
    for i in 2..4u32 {
        let mut b = StepBudget::new(8);
        rt.step_space(
            StepRequest {
                focus_id: SpaceId(i),
                base_input: &conf_inp,
                query_sig: 0xDEAD_C0DE,
                telemetry: &telemetry,
                hop_budget: &mut b,
                now_unix_sec: WallClockSec::new(origin.raw() + 10 + u64::from(i)),
            },
            None,
        )
        .expect("confined step");
    }

    // Focus windows and rebuild recall indices.
    let _ = rt.focus_window_and_release(SpaceId(2), 2, TelemetryScope::LocalInclusive);
    let _ = rt.focus_window_and_release(SpaceId(1), 2, TelemetryScope::PublicOnly);
    rt.rebuild_recall_indices();

    // Spawn 2 confined overlays: keep one live, promote the other so `overlay_pool.promoted` is non-empty.
    let mut ov_req1 = OverlaySpawnRequest::for_local_space(SpaceId(2), 0xDEAD_C0DE);
    ov_req1.min_strain_threshold = 0;
    let ov_live = rt
        .spawn_ephemeral_overlay(ov_req1)
        .expect("spawn live overlay");
    let _ = rt.step_ephemeral_overlay(ov_live, &conf_inp, &telemetry);

    let mut ov_req2 = OverlaySpawnRequest::for_local_space(SpaceId(2), 0xBEEF_CAFE);
    ov_req2.min_strain_threshold = 0;
    let ov_prom = rt
        .spawn_ephemeral_overlay(ov_req2)
        .expect("spawn promoted overlay");
    let _ = rt.step_ephemeral_overlay(ov_prom, &conf_inp, &telemetry);
    let expected_ep = rt
        .whole_view(TelemetryScope::LocalInclusive)
        .effective_macro_epoch();
    let _ = rt
        .promote_ephemeral_overlay(
            ov_prom,
            mint_real_commit_clearance_at(expected_ep),
            expected_ep,
        )
        .expect("promote overlay");

    // Fault-isolate SpaceId(3) via FrameBoundary to populate BOTH `fault_isolated` and
    // `critical_fault_events`.
    let mut fault_pulse = BoundaryPulse::zeroed();
    fault_pulse.epoch_id = LogicalEpoch::new(3);
    fault_pulse.state_code = pack_pulse_state(LACUNA_CODE_UNDEFINED, 0);
    fault_pulse.pulse_flags = PULSE_FLAG_FAULT;
    let boundary = FrameBoundary::<ChildFrame, ParentFrame>::new();
    let _ = boundary
        .adapter_undefined_fault(
            &mut rt,
            PathBound::new(BoundaryPath::root(), fault_pulse),
            SpaceId(3),
            SpaceId(0),
        )
        .expect("latch SpaceId(3) fault-isolated");
    assert!(matches!(
        rt.space_operational_status(SpaceId(3)),
        SpaceOperationalStatus::Suspended(_)
    ));
    assert_eq!(rt.critical_fault_events().len(), 1);

    // Positive control: subsystems are populated prior to topology replacement.
    {
        let lv = rt.whole_view(TelemetryScope::LocalInclusive);
        assert_eq!(lv.overlay_summary().unwrap().active_count, 1);
        assert_eq!(lv.overlay_summary().unwrap().promoted_count, 1);
        assert!(lv.live_telemetry().active_tension_count > 0);
        assert!(!lv.space_epoch_header(SpaceId(2)).unwrap().is_unstepped());
    }

    // Authorize a persistent release witness BEFORE mutation (must be rejected after mutation).
    let stale_witness = rt
        .authorize_persistent_release(SpaceId(2))
        .expect("pre-mutation release witness");
    let epoch_before_mut = rt
        .whole_view(TelemetryScope::LocalInclusive)
        .effective_macro_epoch();

    // 2. Replace topology with a brand-new public graph reusing numeric `SpaceId(0..4)`.
    let fresh_bp = build_replacement_public_blueprint();
    rt.commit_topology_mutation(
        mint_real_commit_clearance_at(LogicalEpoch::new(1)),
        &fresh_bp,
        DecayUnitSec::new(60),
        None,
    )
    .expect("commit_topology_mutation succeeds");

    // 3. Verify EVERY subsystem is completely clean across all reused `SpaceId(0..4)`.
    assert!(
        rt.whole_view(TelemetryScope::LocalInclusive)
            .effective_macro_epoch()
            .raw()
            > epoch_before_mut.raw(),
        "commit_topology_mutation must monotonically advance macro_epoch"
    );
    assert!(
        matches!(
            rt.release_persistent(stale_witness),
            Err(RuntimeError::StaleReleaseWitness { .. })
        ),
        "pre-mutation HumanPersistentReleaseWitness must fail closed after topology mutation"
    );
    for i in 0..4u32 {
        let sid = SpaceId(i);
        assert_eq!(
            rt.space_operational_status(sid),
            SpaceOperationalStatus::Active,
            "stale fault_isolated on {sid:?}"
        );
        let lv = rt.whole_view(TelemetryScope::LocalInclusive);
        assert!(
            lv.space_epoch_header(sid).unwrap().is_unstepped(),
            "stale observer_index header on reused {sid:?}"
        );
        assert_eq!(lv.space_step_count(sid), Some(0));
    }
    let lv_after = rt.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(lv_after.overlay_summary().unwrap().active_count, 0);
    assert_eq!(lv_after.overlay_summary().unwrap().promoted_count, 0);
    assert!(lv_after.promoted_overlays().unwrap().is_empty());
    assert_eq!(lv_after.live_telemetry().active_tension_count, 0);
    assert_eq!(lv_after.prior_telemetry().active_tension_count, 0);
    assert!(rt.critical_fault_events().is_empty());
    assert!(rt.active_window(TelemetryScope::PublicOnly).is_empty());
    assert!(rt.active_window(TelemetryScope::LocalInclusive).is_empty());
    assert!(rt.to_level1_trace_bundle().records.is_empty());
    assert!(rt.to_level1_trace_bundle().ingress.is_empty());
    assert!(rt.confined_trace_snapshot().unwrap().is_empty());
    assert!(rt.confined_ingress_snapshot().unwrap().is_empty());
    assert!(
        rt.recall_public_dormant(RecallQuery::by_locality_sig(0x1111_2222, 1, 8))
            .is_empty()
    );
    assert!(
        rt.recall_confined_dormant(RecallQuery::by_locality_sig(0xDEAD_C0DE, 1, 8))
            .unwrap()
            .entries()
            .is_empty()
    );
}

#[test]
fn spatial_boundary_cut_release_persistent_purges_observer_telemetry_and_keeps_0bit_ni() {
    let bp = build_mixed_blueprint();
    let origin = WallClockSec::new(1_770_000_000);
    let telemetry = StaticTelemetry;

    // World A: never touches confined space `SpaceId(2)`.
    // World B: heavily populates `SpaceId(2)` (step, promoted overlay, recall, window), flushes
    //          to disk, then calls `release_persistent(SpaceId(2))`.
    let mut rt_a = Runtime::new(
        &bp,
        Box::new(InMemoryStore::default()),
        16,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("world A");
    let store_b_slots = Arc::new(Mutex::new(BTreeMap::new()));
    let mut rt_b = Runtime::new(
        &bp,
        Box::new(InMemoryStore {
            slots: Arc::clone(&store_b_slots),
        }),
        16,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("world B");

    let pub_inp = make_exterior_input(0x1111_2222, false);
    for rt in [&mut rt_a, &mut rt_b] {
        let mut b = StepBudget::new(8);
        rt.step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &pub_inp,
                query_sig: 0x1111_2222,
                telemetry: &telemetry,
                hop_budget: &mut b,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("identical public step");
        rt.focus_window_and_release(SpaceId(1), 2, TelemetryScope::PublicOnly)
            .expect("public focus window");
    }

    // Populate confined SpaceId(2) strictly in World B.
    let conf_inp = make_exterior_input(0xDEAD_C0DE, true);
    let mut cb = StepBudget::new(8);
    rt_b.step_space(
        StepRequest {
            focus_id: SpaceId(2),
            base_input: &conf_inp,
            query_sig: 0xDEAD_C0DE,
            telemetry: &telemetry,
            hop_budget: &mut cb,
            now_unix_sec: WallClockSec::new(origin.raw() + 5),
        },
        None,
    )
    .expect("world B confined step");
    let _ = rt_b.focus_window_and_release(SpaceId(2), 2, TelemetryScope::LocalInclusive);
    rt_b.rebuild_recall_indices();

    let mut ov_req = OverlaySpawnRequest::for_local_space(SpaceId(2), 0xDEAD_C0DE);
    ov_req.min_strain_threshold = 0;
    let ov_h = rt_b.spawn_ephemeral_overlay(ov_req).expect("spawn");
    let _ = rt_b.step_ephemeral_overlay(ov_h, &conf_inp, &telemetry);
    let ep2 = rt_b
        .whole_view(TelemetryScope::LocalInclusive)
        .effective_macro_epoch();
    let _ = rt_b
        .promote_ephemeral_overlay(ov_h, mint_real_commit_clearance_at(ep2), ep2)
        .expect("promote");
    let mut live_ov_req = OverlaySpawnRequest::for_local_space(SpaceId(2), 0xCAFE_1234);
    live_ov_req.min_strain_threshold = 0;
    let live_ov_h = rt_b
        .spawn_ephemeral_overlay(live_ov_req)
        .expect("spawn live overlay");
    assert_eq!(
        rt_b.whole_view(TelemetryScope::LocalInclusive)
            .has_overlay_residue(),
        Some(true)
    );
    let _ = rt_b.flush_all().expect("flush to backing store");
    assert!(
        store_b_slots
            .lock()
            .unwrap()
            .contains_key("states/confined_a.lmnkl"),
        "positive control: confined_a persisted before release"
    );
    assert!(
        rt_b.whole_view(TelemetryScope::LocalInclusive)
            .live_telemetry()
            .active_tensions()
            .iter()
            .any(|e| e.space_id == SpaceId(2)),
        "positive control: SpaceId(2) must appear in live_telemetry before release_persistent"
    );

    // Release confined SpaceId(2) persistently.
    let witness = rt_b
        .authorize_persistent_release(SpaceId(2))
        .expect("authorize release");
    let report = rt_b
        .release_persistent(witness)
        .expect("release_persistent succeeds");
    assert!(!report.disk_preserved);
    assert!(
        !store_b_slots
            .lock()
            .unwrap()
            .contains_key("states/confined_a.lmnkl"),
        "disk state must be removed"
    );

    // 1. SpaceId(2) must leave ZERO residual observer_index / telemetry_index / overlay / recall state.
    {
        let lv_b = rt_b.whole_view(TelemetryScope::LocalInclusive);
        assert!(
            lv_b.space_epoch_header(SpaceId(2)).unwrap().is_unstepped(),
            "release_persistent must clear observer_index header for SpaceId(2)"
        );
        assert!(
            !lv_b
                .live_telemetry()
                .active_tensions()
                .iter()
                .any(|e| e.space_id == SpaceId(2)),
            "release_persistent must clear SpaceId(2) from live_telemetry"
        );
        assert!(
            !lv_b
                .prior_telemetry()
                .active_tensions()
                .iter()
                .any(|e| e.space_id == SpaceId(2)),
            "release_persistent must clear SpaceId(2) from prior_telemetry"
        );
        assert_eq!(lv_b.overlay_summary().unwrap().active_count, 0);
        assert_eq!(lv_b.overlay_summary().unwrap().promoted_count, 0);
        assert_eq!(lv_b.has_overlay_residue(), Some(false));
    }
    assert_eq!(
        rt_b.step_ephemeral_overlay(live_ov_h, &conf_inp, &telemetry),
        Err(liminika_runtime::OverlayError::StaleHandle(live_ov_h))
    );
    assert!(
        rt_b.active_window(TelemetryScope::LocalInclusive)
            .iter()
            .all(|e| e.space_id != SpaceId(2))
    );
    assert!(
        rt_b.recall_confined_dormant(RecallQuery::by_locality_sig(0xDEAD_C0DE, 1, 8))
            .unwrap()
            .entries()
            .is_empty()
    );

    // 2. Strict 0-bit Non-Interference on `PublicOnly` between World A and World B.
    let pub_a = rt_a.public_whole_view();
    let pub_b = rt_b.public_whole_view();
    assert_eq!(pub_a.effective_macro_epoch(), pub_b.effective_macro_epoch());
    assert_eq!(pub_a.live_telemetry(), pub_b.live_telemetry());
    assert_eq!(pub_a.prior_telemetry(), pub_b.prior_telemetry());
    assert_eq!(pub_a.boundary_strain(), pub_b.boundary_strain());
    assert_eq!(pub_a.prior_boundary_strain(), pub_b.prior_boundary_strain());
    assert_eq!(pub_a.warm_pool_stats(), pub_b.warm_pool_stats());
    assert_eq!(pub_a.space_pulse(SpaceId(1)), pub_b.space_pulse(SpaceId(1)));
    assert_eq!(
        pub_a.render_live_mermaid(liminika_runtime::MapFilter::All),
        pub_b.render_live_mermaid(liminika_runtime::MapFilter::All)
    );
    assert_eq!(
        rt_a.active_window(TelemetryScope::PublicOnly),
        rt_b.active_window(TelemetryScope::PublicOnly)
    );

    // 3. Re-stepping the released confined space starts cleanly from epoch 1 with zero zombie state.
    let mut rb = StepBudget::new(8);
    let clean_restart = rt_b
        .step_space(
            StepRequest {
                focus_id: SpaceId(2),
                base_input: &make_exterior_input(0x3333_4444, true),
                query_sig: 0x3333_4444,
                telemetry: &telemetry,
                hop_budget: &mut rb,
                now_unix_sec: WallClockSec::new(origin.raw() + 20),
            },
            None,
        )
        .expect("re-step after release_persistent");
    assert_eq!(clean_restart.pulse.epoch_id, LogicalEpoch::new(1));

    // 4. Releasing a PUBLIC space (`SpaceId(1)`) clears BOTH local_plane AND public_plane.
    let pub_witness = rt_b
        .authorize_persistent_release(SpaceId(1))
        .expect("authorize public release");
    let _ = rt_b
        .release_persistent(pub_witness)
        .expect("release public SpaceId(1)");
    let pub_after = rt_b.public_whole_view();
    assert!(
        pub_after
            .space_epoch_header(SpaceId(1))
            .unwrap()
            .is_unstepped(),
        "public release_persistent must clear observer_index for SpaceId(1)"
    );
    assert!(
        !pub_after
            .live_telemetry()
            .active_tensions()
            .iter()
            .any(|e| e.space_id == SpaceId(1)),
        "public release_persistent must clear SpaceId(1) from public live_telemetry"
    );
    assert!(
        !pub_after
            .prior_telemetry()
            .active_tensions()
            .iter()
            .any(|e| e.space_id == SpaceId(1)),
        "public release_persistent must clear SpaceId(1) from public prior_telemetry"
    );
}
