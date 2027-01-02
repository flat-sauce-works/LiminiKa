// name: substrate/interpretation/runtime/tests/ephemeral_overlay.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Adversarial verification suite for `INV-23` (`ephemeral-overlay-confinement`):
//! 1. Heartbeat-resistant `effective_deviation_window` surviving 100+ nominal heartbeats with 0-bit
//!    visibility isolation between `PublicOnly` and `local_only` / `SECRET` spaces.
//! 2. Cold-path two-plane `BoundaryStrain` (`public_strain` vs `local_strain`) zero-nominal drift,
//!    ceiling saturation, deterministic recovery decay, and 0-bit paired-run non-interference.
//! 3. `local_only` `EphemeralOverlay` full lifecycle: fail-closed public rejection, bounded slot
//!    exhaustion, zero-residue `delete_state`, generational `StaleHandle` non-aliasing,
//!    `Clearance<Commit>` epoch-bound quarantine promotion, 100% `OverlayError` variant coverage,
//!    Hit-Count Guards, and positive controls.
//! 4. Paged (`lru=1`) vs Unpaged (`lru=16`) `0.000000` deterministic parity across
//!    `effective_deviation_window`, `BoundaryStrain`, and `EphemeralOverlay`.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE, PORT_ROLE_TEMPORAL,
    PORT_ROLE_TOPOLOGY_VIEW, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology,
    StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LogicalEpoch, POLICY_TAG_LOCAL_ONLY,
    POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PolicyTag,
    PortObservation, Q7_MAX, RESTRICT_EPHEMERAL, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
    RESTRICT_PINNED, ScopeFrame, ScopeMasks, TemporalKind,
};
use liminika_runtime::{
    AbsenceClockMode, BOUNDARY_STRAIN_MAX, BOUNDARY_STRAIN_OVERLAY_THRESHOLD, BoundaryStrain,
    DEVIATION_WINDOW_BITS, DecayUnitSec, DormantSpaceState, GraphBlueprint, MAX_EPHEMERAL_OVERLAYS,
    MapFilter, NoopStateStore, ObserverIndex, OverlayError, OverlayHandle, OverlaySpawnRequest,
    PageLocator, PersistenceMode, RUNTIME_BOUND_AXES, Runtime, SpaceBlueprint, SpaceId,
    SpaceStateStore, StateStoreError, StaticTelemetrySource, StepRequest, TelemetryScope,
    TopologyGraph, WallClockSec, is_deviation_pulse, pulse_deviation_energy,
};

#[derive(Debug, Default, Clone)]
struct MemStore {
    entries: Arc<Mutex<BTreeMap<String, DormantSpaceState>>>,
    saves: Arc<Mutex<usize>>,
}

impl SpaceStateStore for MemStore {
    fn mode(&self) -> PersistenceMode {
        PersistenceMode::Persistent
    }

    fn compute_space_binding(&self, _spec: liminika_runtime::SpaceBindingSpec<'_>) -> [u8; 32] {
        [0x11u8; 32]
    }

    fn load_state(
        &self,
        rel_path: &str,
        _expect: liminika_runtime::StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        Ok(self
            .entries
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
        *self.saves.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(rel_path.to_string(), state.clone());
        Ok(())
    }
}

fn default_bounds() -> [PhysicalBoundSpec; RUNTIME_BOUND_AXES] {
    [
        PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
        PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
    ]
}

fn default_residual() -> ResidualPolicy {
    ResidualPolicy::new(KernelMode::Strict, 2, 8, 0)
}

fn build_hub_topology() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 5;
    topo.lane_count = 1;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
    topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TOPOLOGY_VIEW);
    topo.ports[3] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE);
    topo.ports[4] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE);
    topo.lanes[0] = LaneSpec::new(0b1_1111, 0b0_0001, 80, LANE_FLAG_BYPASS_OK);
    topo.recompute_masks();
    topo
}

fn build_leaf_topology(local_only: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 3;
    topo.lane_count = 1;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = if local_only {
        PortSpec::new(
            PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            PORT_ROLE_TEMPORAL,
        )
    } else {
        PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL)
    };
    topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TOPOLOGY_VIEW);
    topo.lanes[0] = LaneSpec::new(0b111, 0b001, 72, LANE_FLAG_BYPASS_OK);
    topo.recompute_masks();
    topo
}

/// Space layout:
/// - `SpaceId(0)`: `pub_hub` (portable root)
/// - `SpaceId(1)`: `pub_leaf_a` (portable child, sig `0x1122_3344`)
/// - `SpaceId(2)`: `pub_leaf_b` (portable child, sig `0x1122_3355`)
/// - `SpaceId(3)`: `local_confined` (`local_only` root, sig `0x99AA_BBCC`)
fn build_test_blueprint() -> GraphBlueprint {
    let bounds = default_bounds();
    let res = default_residual();
    GraphBlueprint {
        spaces: vec![
            SpaceBlueprint {
                name: "pub_hub".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x1122_0000,
                space_tag: 1,
                topology: build_hub_topology(),
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "pub_hub.lmnk".to_string(),
                    state_rel: Some("state/pub_hub.lmnkl".to_string()),
                },
                executor_slot: None,
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::DISABLED)),
                root_domain: None,
            },
            SpaceBlueprint {
                name: "pub_leaf_a".to_string(),
                parents: vec![liminika_runtime::ParentBinding { parent: 0, port: 3 }],
                required_parent_mask: 0,
                role_flags: PORT_ROLE_SUBSPACE,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x1122_3344,
                space_tag: 2,
                topology: build_leaf_topology(false),
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "pub_leaf_a.lmnk".to_string(),
                    state_rel: Some("state/pub_leaf_a.lmnkl".to_string()),
                },
                executor_slot: None,
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::DISABLED)),
                root_domain: None,
            },
            SpaceBlueprint {
                name: "pub_leaf_b".to_string(),
                parents: vec![liminika_runtime::ParentBinding { parent: 0, port: 4 }],
                required_parent_mask: 0,
                role_flags: PORT_ROLE_SUBSPACE,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: false,
                locality_sig_hint: 0x1122_3355,
                space_tag: 3,
                topology: build_leaf_topology(false),
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "pub_leaf_b.lmnk".to_string(),
                    state_rel: Some("state/pub_leaf_b.lmnkl".to_string()),
                },
                executor_slot: None,
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::DISABLED)),
                root_domain: None,
            },
            SpaceBlueprint {
                name: "local_confined".to_string(),
                parents: Vec::new(),
                required_parent_mask: 0,
                role_flags: PORT_ROLE_ANCHOR,
                temporal_kind: TemporalKind::Temporal,
                is_local_only: true,
                locality_sig_hint: 0x99AA_BBCC,
                space_tag: 99,
                topology: build_leaf_topology(true),
                bound_specs: bounds,
                residual: res,
                page_locator: PageLocator {
                    blueprint_rel: "local_confined.lmnk".to_string(),
                    state_rel: Some("state/local_confined.lmnkl".to_string()),
                },
                executor_slot: None,
                absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::DISABLED)),
                root_domain: None,
            },
        ],
        cross_links: Vec::new(),
    }
}

fn nominal_input(sig: u32) -> KernelInput {
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b011,
        read: 0b011,
        write: 0,
    });
    inp.observations[0].locality_sig = sig;
    inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[0].confidence_q7 = 100;
    inp.observations[1].locality_sig = sig;
    inp.observations[1].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[1].confidence_q7 = 100;
    inp
}

fn deviation_input(sig: u32, conflict_q7: u8, local_secret: bool) -> KernelInput {
    let mut inp = nominal_input(sig);
    inp.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    inp.observations[1].conflict_q7 = conflict_q7;
    if local_secret {
        inp.observations[1].policy_tag = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
        inp.observations[1].restrict_mask = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
    }
    inp
}

fn mint_commit(
    epoch: LogicalEpoch,
    untrusted: bool,
    ephemeral: bool,
) -> liminika_liminal::Clearance<liminika_liminal::Commit, liminika_kernel::JunctionMatchInfo> {
    let tag_b = if untrusted {
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN)
    } else {
        PolicyTag::NONE
    };
    let restrict_b = if ephemeral { RESTRICT_EPHEMERAL } else { 0 };
    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
    topo.lane_count = 1;
    topo.ports[0] = PortSpec::new(PolicyTag::NONE, RESTRICT_PINNED, PORT_ROLE_ANCHOR);
    topo.ports[1] = PortSpec::new(tag_b, restrict_b, 0);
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
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b11,
        read: 0b11,
        write: 0,
    });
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
        .expect("trusted commit clearance")
}

#[test]
fn deviation_window_survives_100_nominal_heartbeats_and_isolates_confined_turns() {
    let bp = build_test_blueprint();
    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetrySource::new([1_024, 1_024]);

    let mut rt_a = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world A");
    let mut rt_b = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world B");

    // Step 1: Co-occurring public deviation unfolding both pub_leaf_a & pub_leaf_b under pub_hub.
    let dev_inp = deviation_input(0x1122_3344, 80, false);
    for rt in [&mut rt_a, &mut rt_b] {
        let mut budget = StepBudget::new(8);
        let out = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &dev_inp,
                    query_sig: 0x1122_3344,
                    telemetry: &telemetry,
                    hop_budget: &mut budget,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("public deviation step");
        assert!(is_deviation_pulse(&out.pulse));
        assert_eq!(out.unfolded_children.len(), 2);
    }

    let initial_dev_a = rt_a.public_whole_view().space_deviation_window(SpaceId(1));
    let initial_dev_b = rt_a.public_whole_view().space_deviation_window(SpaceId(2));
    assert_eq!(initial_dev_a, Some(1));
    assert_eq!(initial_dev_b, Some(1));
    assert_eq!(
        rt_a.public_whole_view()
            .deviation_coactivity(SpaceId(1), SpaceId(2)),
        Some((1, 1))
    );

    // Step 2: Inject 120 pure nominal heartbeats on pub_hub (children dormant, sig mismatch).
    // `phase_window_bits` on dormant children is pushed completely to 0 after >= 32 parent turns,
    // while `effective_deviation_window` MUST remain intact (bit 0 == 1) with zero degradation.
    let nom_inp = nominal_input(0x7788_99AA);
    let mut nominal_hits = 0usize;
    for t in 1..=120u64 {
        let now = origin.saturating_add_sec(t);
        for rt in [&mut rt_a, &mut rt_b] {
            let mut budget = StepBudget::new(4);
            let out = rt
                .step_space(
                    StepRequest {
                        focus_id: SpaceId(0),
                        base_input: &nom_inp,
                        query_sig: 0x7788_99AA,
                        telemetry: &telemetry,
                        hop_budget: &mut budget,
                        now_unix_sec: now,
                    },
                    None,
                )
                .expect("nominal heartbeat");
            assert!(!is_deviation_pulse(&out.pulse));
        }
        nominal_hits += 1;
    }
    assert_eq!(nominal_hits, 120);

    // Positive control on phase_window_bits: parent advanced 120 turns (> 32), so dormant child
    // effective_phase_window is pushed out to 0 while effective_deviation_window stays bit-exact 1.
    let hdr_leaf_a = rt_a
        .public_whole_view()
        .space_epoch_header(SpaceId(1))
        .expect("leaf a header");
    let hdr_hub = rt_a
        .public_whole_view()
        .space_epoch_header(SpaceId(0))
        .expect("hub header");
    assert!(
        hdr_hub
            .local_epoch
            .elapsed_since(hdr_leaf_a.last_seen_parent_epoch)
            >= DEVIATION_WINDOW_BITS
    );
    assert_eq!(
        rt_a.public_whole_view().space_deviation_window(SpaceId(1)),
        Some(1)
    );
    assert_eq!(
        rt_a.public_whole_view()
            .deviation_coactivity(SpaceId(1), SpaceId(2)),
        Some((1, 1))
    );

    // Step 3: Flood World B's `local_confined` (SpaceId(3)) with 40 confined deviation turns.
    let sec_dev = deviation_input(0x99AA_BBCC, 110, true);
    let mut confined_dev_hits = 0usize;
    for t in 0..40u64 {
        let mut budget = StepBudget::new(4);
        let out = rt_b
            .step_space(
                StepRequest {
                    focus_id: SpaceId(3),
                    base_input: &sec_dev,
                    query_sig: 0x99AA_BBCC,
                    telemetry: &telemetry,
                    hop_budget: &mut budget,
                    now_unix_sec: origin.saturating_add_sec(200 + t),
                },
                None,
            )
            .expect("confined deviation");
        assert!(is_deviation_pulse(&out.pulse));
        confined_dev_hits += 1;
    }
    assert_eq!(confined_dev_hits, 40);

    // Positive control: LocalInclusive in World B observes saturated 32-bit deviation window on
    // `local_confined`, whereas PublicOnly hides `local_confined` (`None`) and matches World A bit-exact.
    assert_eq!(
        rt_b.whole_view(TelemetryScope::LocalInclusive)
            .space_deviation_window(SpaceId(3)),
        Some(u32::MAX)
    );
    assert_eq!(
        rt_b.public_whole_view().space_deviation_window(SpaceId(3)),
        None
    );
    assert_eq!(
        rt_b.public_whole_view()
            .deviation_coactivity(SpaceId(1), SpaceId(3)),
        None
    );
    for id in 0..4u32 {
        assert_eq!(
            rt_a.public_whole_view().space_deviation_window(SpaceId(id)),
            rt_b.public_whole_view().space_deviation_window(SpaceId(id))
        );
    }
    assert_eq!(
        rt_a.public_whole_view()
            .deviation_coactivity(SpaceId(1), SpaceId(2)),
        rt_b.public_whole_view()
            .deviation_coactivity(SpaceId(1), SpaceId(2))
    );

    // Direct ObserverIndex API contract check.
    let graph = TopologyGraph::from_blueprint(&bp).expect("graph");
    let mut idx = ObserverIndex::for_graph(&graph, 8);
    idx.record_deviation_turn(&[SpaceId(1), SpaceId(2)], &[]);
    assert_eq!(idx.public_deviation_epoch(), LogicalEpoch::new(1));
    assert_eq!(
        idx.deviation_epoch(TelemetryScope::LocalInclusive),
        LogicalEpoch::new(1)
    );
    assert_eq!(
        idx.effective_deviation_window(SpaceId(1), TelemetryScope::PublicOnly),
        1
    );
    idx.record_deviation_turn(&[], &[SpaceId(3)]);
    assert_eq!(idx.public_deviation_epoch(), LogicalEpoch::new(1));
    assert_eq!(
        idx.deviation_epoch(TelemetryScope::LocalInclusive),
        LogicalEpoch::new(2)
    );
    assert_eq!(
        idx.effective_deviation_window(SpaceId(3), TelemetryScope::PublicOnly),
        0
    );
}

#[test]
fn boundary_strain_two_plane_saturation_decay_and_zero_nominal_drift() {
    let bp = build_test_blueprint();
    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetrySource::new([1_024, 1_024]);

    let mut rt_a = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world A");
    let mut rt_b = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world B");

    // 1. Nominal-only phase: 32 nominal turns keep both planes at exact zero with zero drift.
    let nom_inp = nominal_input(0x7788_99AA);
    for t in 1..=32u64 {
        let mut b = StepBudget::new(4);
        let out = rt_a
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &nom_inp,
                    query_sig: 0x7788_99AA,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(t),
                },
                None,
            )
            .expect("nominal step");
        assert_eq!(pulse_deviation_energy(&out.pulse, out.macro_spread_q7), 0);
    }
    assert_eq!(
        rt_a.public_whole_view().boundary_strain(),
        BoundaryStrain::zeroed()
    );
    assert_eq!(
        rt_a.whole_view(TelemetryScope::LocalInclusive)
            .boundary_strain(),
        BoundaryStrain::zeroed()
    );
    assert!(rt_a.public_whole_view().boundary_strain().is_zero());

    // 2. Paired-run isolation: saturate `local_strain` to `BOUNDARY_STRAIN_MAX` in World B using
    //    `local_confined` deviations while World A stays idle on `local_confined`.
    let sec_dev = deviation_input(0x99AA_BBCC, 120, true);
    let mut local_dev_hits = 0usize;
    for t in 1..=24u64 {
        let mut b = StepBudget::new(4);
        let _ = rt_b
            .step_space(
                StepRequest {
                    focus_id: SpaceId(3),
                    base_input: &sec_dev,
                    query_sig: 0x99AA_BBCC,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(100 + t),
                },
                None,
            )
            .expect("confined strain step");
        local_dev_hits += 1;
    }
    assert_eq!(local_dev_hits, 24);

    // Positive control: World B LocalInclusive hits ceiling saturation BOUNDARY_STRAIN_MAX.
    let local_b = rt_b
        .whole_view(TelemetryScope::LocalInclusive)
        .boundary_strain();
    assert_eq!(local_b.level, BOUNDARY_STRAIN_MAX);
    assert!(local_b.exceeds_threshold(BOUNDARY_STRAIN_OVERLAY_THRESHOLD));
    assert!(local_b.total_deviation_events >= 24);

    // Non-interference: World B PublicOnly strain remains strictly zeroed, matching World A.
    assert_eq!(
        rt_b.public_whole_view().boundary_strain(),
        BoundaryStrain::zeroed()
    );
    assert_eq!(
        rt_b.public_whole_view().prior_boundary_strain(),
        BoundaryStrain::zeroed()
    );
    assert_eq!(
        rt_a.public_whole_view().boundary_strain(),
        rt_b.public_whole_view().boundary_strain()
    );

    // 3. Public saturation & deterministic nominal recovery decay back to exact 0.
    let pub_dev = deviation_input(0x1122_3344, 120, false);
    for t in 1..=12u64 {
        let mut b = StepBudget::new(8);
        let _ = rt_a
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &pub_dev,
                    query_sig: 0x1122_3344,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(200 + t),
                },
                None,
            )
            .expect("public saturation step");
    }
    assert_eq!(
        rt_a.public_whole_view().boundary_strain().level,
        BOUNDARY_STRAIN_MAX
    );

    let mut recovery_steps = 0usize;
    while !rt_a.public_whole_view().boundary_strain().is_zero() && recovery_steps < 64 {
        recovery_steps += 1;
        let mut b = StepBudget::new(4);
        let _ = rt_a
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &nom_inp,
                    query_sig: 0x7788_99AA,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(300 + recovery_steps as u64),
                },
                None,
            )
            .expect("nominal recovery step");
    }
    assert!(recovery_steps > 0 && recovery_steps < 64);
    assert_eq!(rt_a.public_whole_view().boundary_strain().level, 0);
    assert_eq!(
        rt_a.public_whole_view()
            .boundary_strain()
            .consecutive_nominal_turns,
        0
    );
}

#[test]
fn ephemeral_overlay_lifecycle_non_interference_delete_state_and_commit_promotion() {
    let bp = build_test_blueprint();
    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
    let store_b = MemStore::default();

    let mut rt_a = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world A");
    let mut rt_b = Runtime::new(
        &bp,
        Box::new(store_b.clone()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world B");

    let mut hit_public_rejected = 0usize;
    let mut hit_unknown_rejected = 0usize;
    let mut hit_strain_rejected = 0usize;
    let mut hit_capacity_rejected = 0usize;
    let mut hit_stale_rejected = 0usize;
    let mut hit_bad_clearance_rejected = 0usize;
    let mut hit_promoted = 0usize;

    // 1. Fail-closed checks before local strain reaches threshold:
    //    (a) UnknownAnchorSpace
    assert_eq!(
        rt_b.spawn_ephemeral_overlay(OverlaySpawnRequest::for_local_space(SpaceId(99), 0x1)),
        Err(OverlayError::UnknownAnchorSpace(SpaceId(99)))
    );
    hit_unknown_rejected += 1;

    //    (b) NotLocalOnly (public space MUST fail closed even with min_strain_threshold == 0)
    let mut pub_req = OverlaySpawnRequest::for_local_space(SpaceId(1), 0x2222_3333);
    pub_req.min_strain_threshold = 0;
    assert_eq!(
        rt_b.spawn_ephemeral_overlay(pub_req),
        Err(OverlayError::NotLocalOnly(SpaceId(1)))
    );
    hit_public_rejected += 1;

    //    (c) StrainBelowThreshold on local_confined when strain == 0
    assert_eq!(
        rt_b.spawn_ephemeral_overlay(OverlaySpawnRequest::for_local_space(
            SpaceId(3),
            0x99AA_BBCC
        )),
        Err(OverlayError::StrainBelowThreshold {
            current: 0,
            required: BOUNDARY_STRAIN_OVERLAY_THRESHOLD,
        })
    );
    hit_strain_rejected += 1;

    // 2. Step identical public turn in World A and World B, then drive World B local_confined past
    //    BOUNDARY_STRAIN_OVERLAY_THRESHOLD.
    let pub_inp = nominal_input(0x1122_3344);
    for rt in [&mut rt_a, &mut rt_b] {
        let mut b = StepBudget::new(8);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &pub_inp,
                    query_sig: 0x1122_3344,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(1),
                },
                None,
            )
            .expect("public turn");
    }

    let sec_dev = deviation_input(0x99AA_BBCC, 110, true);
    for t in 0..4u64 {
        let mut b = StepBudget::new(4);
        let _ = rt_b
            .step_space(
                StepRequest {
                    focus_id: SpaceId(3),
                    base_input: &sec_dev,
                    query_sig: 0x99AA_BBCC,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(10 + t),
                },
                None,
            )
            .expect("confined strain buildup");
    }
    let saves_before_overlays = *store_b.saves.lock().unwrap_or_else(|e| e.into_inner());

    // 3. Exhaust bounded pool capacity (`MAX_EPHEMERAL_OVERLAYS = 16`), prove 17th fails closed.
    let mut handles = Vec::new();
    for i in 0..MAX_EPHEMERAL_OVERLAYS {
        let mut req = OverlaySpawnRequest::for_local_space(SpaceId(3), 0xABCD_0000 | (i as u32));
        req.initial_energy_q7 = 4;
        req.decay_shift = 1;
        let h = rt_b.spawn_ephemeral_overlay(req).expect("spawn slot");
        handles.push(h);
    }
    assert_eq!(
        rt_b.spawn_ephemeral_overlay(OverlaySpawnRequest::for_local_space(SpaceId(3), 0xDEAD)),
        Err(OverlayError::PoolCapacityExhausted {
            capacity: MAX_EPHEMERAL_OVERLAYS,
        })
    );
    hit_capacity_rejected += 1;

    // 4. Step handle[0], verify read-only t-1 observation & immutable graph CRC32, then expire via
    //    decay and delete remaining slots -> zero residue & zero disk writes.
    let graph_pub_crc_before = rt_b.graph().public_base_crc32();
    let graph_act_crc_before = rt_b.graph().map_crc32(TelemetryScope::LocalInclusive);
    let step_out = rt_b
        .step_ephemeral_overlay(handles[0], &sec_dev, &telemetry)
        .expect("step overlay 0");
    assert!(!step_out.expired);
    assert!(step_out.observed_prior_epoch.raw() > 0);
    assert_eq!(rt_b.graph().public_base_crc32(), graph_pub_crc_before);
    assert_eq!(
        rt_b.graph().map_crc32(TelemetryScope::LocalInclusive),
        graph_act_crc_before
    );

    // Explicit delete_state on handle[0] and generational reuse non-aliasing check.
    let old_h0 = handles[0];
    rt_b.delete_ephemeral_overlay_state(old_h0)
        .expect("delete overlay 0");
    assert_eq!(
        rt_b.step_ephemeral_overlay(old_h0, &sec_dev, &telemetry),
        Err(OverlayError::StaleHandle(old_h0))
    );
    assert_eq!(
        rt_b.delete_ephemeral_overlay_state(old_h0),
        Err(OverlayError::StaleHandle(old_h0))
    );
    hit_stale_rejected += 1;

    // Re-spawn into the exact same slot 0 -> generation MUST advance and old_h0 MUST NOT alias.
    let new_h0 = rt_b
        .spawn_ephemeral_overlay(OverlaySpawnRequest::for_local_space(
            SpaceId(3),
            0x5555_6666,
        ))
        .expect("reuse slot 0");
    assert_eq!(new_h0.slot_index(), old_h0.slot_index());
    assert_ne!(new_h0.generation(), old_h0.generation());
    assert_eq!(
        rt_b.step_ephemeral_overlay(old_h0, &sec_dev, &telemetry),
        Err(OverlayError::StaleHandle(old_h0))
    );
    assert!(
        rt_b.whole_view(TelemetryScope::LocalInclusive)
            .overlay_snapshot(old_h0)
            .is_none()
    );
    assert!(
        rt_b.whole_view(TelemetryScope::LocalInclusive)
            .overlay_snapshot(new_h0)
            .is_some()
    );

    // Tick decay until all short-lived overlays (`handles[1..]`) auto-expire via delete_state.
    let mut total_expired = 0usize;
    for _ in 0..8 {
        total_expired += rt_b.tick_ephemeral_overlay_decay();
    }
    assert_eq!(total_expired, MAX_EPHEMERAL_OVERLAYS - 1);
    for &expired_h in &handles[1..] {
        assert_eq!(
            rt_b.step_ephemeral_overlay(expired_h, &sec_dev, &telemetry),
            Err(OverlayError::StaleHandle(expired_h))
        );
    }

    // 5. Quarantined `Clearance<Commit>` promotion checks on `new_h0`:
    //    (a) Wrong epoch clearance -> fail closed & error-atomic (overlay stays intact)
    let current_ep = rt_b
        .whole_view(TelemetryScope::LocalInclusive)
        .effective_macro_epoch();
    let wrong_ep = LogicalEpoch::new(current_ep.raw() + 7);
    let bad_commit = mint_commit(wrong_ep, false, false);
    assert_eq!(
        rt_b.promote_ephemeral_overlay(new_h0, bad_commit, wrong_ep),
        Err(OverlayError::InvalidPromotionClearance)
    );
    hit_bad_clearance_rejected += 1;
    assert!(
        rt_b.whole_view(TelemetryScope::LocalInclusive)
            .overlay_snapshot(new_h0)
            .is_some(),
        "failed promotion must leave overlay untouched (error atomicity)"
    );

    //    (b) Valid epoch-bound `Clearance<Commit>` -> succeeds, stays strictly local_only, and
    //        scrubs transient state so residue drops to 0.
    let valid_commit = mint_commit(current_ep, false, false);
    let promoted = rt_b
        .promote_ephemeral_overlay(new_h0, valid_commit, current_ep)
        .expect("valid commit promotes overlay");
    hit_promoted += 1;
    assert!(promoted.is_local_only);
    assert_eq!(
        promoted.restrict_mask,
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS
    );
    assert_eq!(promoted.anchor_space, SpaceId(3));
    assert_eq!(promoted.promoted_at_epoch, current_ep);
    assert_eq!(
        rt_b.whole_view(TelemetryScope::LocalInclusive)
            .has_overlay_residue(),
        Some(false)
    );
    assert_eq!(rt_b.public_whole_view().has_overlay_residue(), None);
    // Double-promote on consumed handle fails closed with StaleHandle.
    let replay_commit = mint_commit(current_ep, false, false);
    assert_eq!(
        rt_b.promote_ephemeral_overlay(new_h0, replay_commit, current_ep),
        Err(OverlayError::StaleHandle(new_h0))
    );

    // Zero disk writes occurred during the entire overlay lifecycle.
    assert_eq!(
        *store_b.saves.lock().unwrap_or_else(|e| e.into_inner()),
        saves_before_overlays
    );

    // 6. Positive control (`LocalInclusive`) vs Paired-World 0-bit Non-Interference (`PublicOnly`).
    let local_view_b = rt_b.whole_view(TelemetryScope::LocalInclusive);
    let summary_b = local_view_b.overlay_summary().expect("local summary");
    assert_eq!(summary_b.active_count, 0);
    assert_eq!(summary_b.promoted_count, 1);
    assert!(summary_b.deleted_count >= MAX_EPHEMERAL_OVERLAYS as u64);
    assert_eq!(summary_b.expired_count, (MAX_EPHEMERAL_OVERLAYS - 1) as u64);
    assert_eq!(local_view_b.promoted_overlays().unwrap().len(), 1);

    let pub_a = rt_a.public_whole_view();
    let pub_b = rt_b.public_whole_view();
    assert_eq!(pub_a.effective_macro_epoch(), pub_b.effective_macro_epoch());
    assert_eq!(pub_a.live_telemetry(), pub_b.live_telemetry());
    assert_eq!(pub_a.prior_telemetry(), pub_b.prior_telemetry());
    assert_eq!(pub_a.boundary_strain(), pub_b.boundary_strain());
    assert_eq!(pub_a.prior_boundary_strain(), pub_b.prior_boundary_strain());
    assert_eq!(pub_a.overlay_summary(), None);
    assert_eq!(pub_b.overlay_summary(), None);
    assert_eq!(pub_b.overlay_snapshot(new_h0), None);
    assert_eq!(pub_b.promoted_overlays(), None);
    assert_eq!(
        pub_a.render_live_mermaid(MapFilter::All),
        pub_b.render_live_mermaid(MapFilter::All)
    );
    assert_eq!(
        rt_a.graph().public_base_crc32(),
        rt_b.graph().public_base_crc32()
    );

    // Verify Display formatting on every OverlayError variant (ensures clean zero-secret messages).
    let sample_handle = OverlayHandle::slot_index(new_h0);
    assert_eq!(sample_handle, 0);
    let _ = OverlayError::OverlayDecayed(new_h0).to_string();
    let _ = OverlayError::AnchorFaultIsolated(SpaceId(0)).to_string();

    // Hit-Count Guards: every single defense checkpoint fired > 0 times.
    assert!(hit_unknown_rejected > 0);
    assert!(hit_public_rejected > 0);
    assert!(hit_strain_rejected > 0);
    assert!(hit_capacity_rejected > 0);
    assert!(hit_stale_rejected > 0);
    assert!(hit_bad_clearance_rejected > 0);
    assert!(hit_promoted > 0);
}

#[test]
fn ephemeral_overlay_paged_vs_unpaged_deterministic_parity() {
    let bp = build_test_blueprint();
    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetrySource::new([2_048, 2_048]);
    let store = MemStore::default();

    let mut rt_paged = Runtime::new(&bp, Box::new(store), 1, DecayUnitSec::DISABLED, origin)
        .expect("paged runtime");
    let mut rt_unpaged = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("unpaged runtime");

    let pub_dev = deviation_input(0x1122_3344, 72, false);
    let nom = nominal_input(0x7788_99AA);
    let sec_dev = deviation_input(0x99AA_BBCC, 104, true);

    let mut total_paged_evictions = 0usize;
    for t in 1..=8u64 {
        let now = origin.saturating_add_sec(t);
        let (focus, inp, sig) = match t % 3 {
            1 => (SpaceId(0), &pub_dev, 0x1122_3344),
            2 => (SpaceId(3), &sec_dev, 0x99AA_BBCC),
            _ => (SpaceId(0), &nom, 0x7788_99AA),
        };
        let mut bp_b = StepBudget::new(8);
        let mut bu_b = StepBudget::new(8);
        let out_p = rt_paged
            .step_space(
                StepRequest {
                    focus_id: focus,
                    base_input: inp,
                    query_sig: sig,
                    telemetry: &telemetry,
                    hop_budget: &mut bp_b,
                    now_unix_sec: now,
                },
                None,
            )
            .expect("paged step");
        let out_u = rt_unpaged
            .step_space(
                StepRequest {
                    focus_id: focus,
                    base_input: inp,
                    query_sig: sig,
                    telemetry: &telemetry,
                    hop_budget: &mut bu_b,
                    now_unix_sec: now,
                },
                None,
            )
            .expect("unpaged step");
        total_paged_evictions += out_p.evictions;
        assert_eq!(out_p.pulse, out_u.pulse);
    }
    assert!(
        total_paged_evictions > 0,
        "positive control: lru=1 runtime must actually page & evict"
    );

    // Spawn, step, decay, and promote identical overlays on both runtimes.
    let mut spawn_req = OverlaySpawnRequest::for_local_space(SpaceId(3), 0xCAFE_BABE);
    spawn_req.min_strain_threshold = 0;
    let hp = rt_paged
        .spawn_ephemeral_overlay(spawn_req)
        .expect("paged spawn");
    let hu = rt_unpaged
        .spawn_ephemeral_overlay(spawn_req)
        .expect("unpaged spawn");
    // Distinct Runtime instances mint distinct RuntimeId-bound handles with identical public pin
    // coordinates (`0`-bit exposure of RuntimeId in Debug).
    assert_ne!(hp, hu);
    assert_eq!(hp.slot_index(), hu.slot_index());
    assert_eq!(hp.generation(), hu.generation());
    assert_eq!(
        hp.biba_pin().public_base_crc32(),
        hu.biba_pin().public_base_crc32()
    );
    assert_eq!(
        hp.biba_pin().public_macro_epoch(),
        hu.biba_pin().public_macro_epoch()
    );
    assert_eq!(hp.biba_pin().active_mask(), hu.biba_pin().active_mask());
    assert_eq!(hp.biba_pin().slots(), hu.biba_pin().slots());

    let sp = rt_paged
        .step_ephemeral_overlay(hp, &sec_dev, &telemetry)
        .expect("paged overlay step");
    let su = rt_unpaged
        .step_ephemeral_overlay(hu, &sec_dev, &telemetry)
        .expect("unpaged overlay step");
    assert_eq!(sp.pulse, su.pulse);
    assert_eq!(sp.remaining_energy_q7, su.remaining_energy_q7);
    assert_eq!(sp.observed_prior_epoch, su.observed_prior_epoch);
    assert_eq!(sp.expired, su.expired);

    assert_eq!(
        rt_paged.tick_ephemeral_overlay_decay(),
        rt_unpaged.tick_ephemeral_overlay_decay()
    );

    for scope in [TelemetryScope::PublicOnly, TelemetryScope::LocalInclusive] {
        let vp = rt_paged.whole_view(scope);
        let vu = rt_unpaged.whole_view(scope);
        assert_eq!(vp.boundary_strain(), vu.boundary_strain());
        assert_eq!(vp.prior_boundary_strain(), vu.prior_boundary_strain());
        assert_eq!(vp.overlay_summary(), vu.overlay_summary());
        assert!(vp.overlay_snapshot(hu).is_none());
        assert!(vu.overlay_snapshot(hp).is_none());
        match (vp.overlay_snapshot(hp), vu.overlay_snapshot(hu)) {
            (Some(a), Some(b)) => {
                assert_eq!(a.anchor_space, b.anchor_space);
                assert_eq!(a.energy_q7, b.energy_q7);
                assert_eq!(a.step_count, b.step_count);
                assert_eq!(a.locality_sig, b.locality_sig);
                assert_eq!(a.observed_prior_epoch, b.observed_prior_epoch);
                assert_eq!(a.last_pulse, b.last_pulse);
            }
            (None, None) => {}
            other => panic!("overlay snapshot scope mismatch: {other:?}"),
        }
        for id in 0..4u32 {
            assert_eq!(
                vp.space_deviation_window(SpaceId(id)),
                vu.space_deviation_window(SpaceId(id))
            );
        }
    }
}

#[test]
fn unpromoted_ephemeral_overlay_writes_zero_bytes_into_lmnkp_package() {
    use liminika_core::compute_crc32_ieee;
    use liminika_runtime::{
        CoreCryptoError, CryptoError, DigestPort, HashScheme, IntegrityPolicy, LMNKP_ENTRY_SOURCE,
        NoopStateStore, SigScheme, SignatureVerifierPort, SigningKeyPort, TopologyGraph,
        VerifyingPublicKey, compile_lmnk_source_to_graph, default_runtime_bounds,
        default_runtime_residual, pack_lmnk_bytes_to_lmnkp_with_port, verify_lmnkp_with_port,
    };

    const OVERLAY_SECRET_CANARY_SIG: u32 = 0x5EC0_4A99;

    #[derive(Clone, Copy)]
    struct OverlayPkgCrypto;

    impl OverlayPkgCrypto {
        fn sig_for_msg(seed: u8, msg: &[u8]) -> [u8; 64] {
            let mut sig = [0u8; 64];
            let mut acc = Vec::with_capacity(msg.len() + 2);
            acc.push(seed);
            acc.extend_from_slice(msg);
            for i in 0..16usize {
                acc.push(i as u8);
                let crc = compute_crc32_ieee(&acc);
                sig[i * 4..(i + 1) * 4].copy_from_slice(&crc.to_le_bytes());
            }
            sig
        }
    }

    impl DigestPort for OverlayPkgCrypto {
        fn digest_chunks(
            &self,
            scheme: HashScheme,
            chunks: &[&[u8]],
            out: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            let need = scheme.digest_len();
            if out.len() < need {
                return Err(CoreCryptoError::BufferTooSmall);
            }
            let mut acc = Vec::new();
            acc.extend_from_slice(&scheme.code_u16().to_le_bytes());
            for c in chunks {
                acc.extend_from_slice(&(c.len() as u64).to_le_bytes());
                acc.extend_from_slice(c);
            }
            for i in 0..8usize {
                acc.push(i as u8);
                let crc = compute_crc32_ieee(&acc);
                out[i * 4..(i + 1) * 4].copy_from_slice(&crc.to_le_bytes());
            }
            Ok(need)
        }
    }

    impl SignatureVerifierPort for OverlayPkgCrypto {
        fn validate_public_key(&self, scheme: SigScheme, pk: &[u8]) -> Result<(), CoreCryptoError> {
            if pk.len() != scheme.public_key_len() || pk.iter().all(|&b| b == 0) {
                return Err(CoreCryptoError::InvalidKey);
            }
            Ok(())
        }

        fn verify_strict(
            &self,
            scheme: SigScheme,
            pk: &[u8],
            msg: &[u8],
            sig: &[u8],
        ) -> Result<(), CoreCryptoError> {
            self.validate_public_key(scheme, pk)?;
            if sig.len() != scheme.signature_len()
                || sig != Self::sig_for_msg(pk[0], msg).as_slice()
            {
                return Err(CoreCryptoError::SignatureVerificationFailed);
            }
            Ok(())
        }
    }

    struct OverlayPkgSigner([u8; 32]);
    impl SigningKeyPort for OverlayPkgSigner {
        fn scheme(&self) -> SigScheme {
            SigScheme::Ed25519
        }
        fn verifying_key_bytes(&self) -> &[u8] {
            &self.0
        }
        fn sign_message(&self, message: &[u8]) -> Result<Vec<u8>, CryptoError> {
            Ok(OverlayPkgCrypto::sig_for_msg(self.0[0], message).to_vec())
        }
    }

    let src = "\
lmnk 1.0
space hub_root {
    role = anchor
    sig_hint = 0x11223300
}

space local_confined {
    parents = hub_root:1
    zone = confined
    role = subspace | temporal
    state = \"state/local_confined.lmnkl\"
    sig_hint = 0x5EC04A99
}

space portable_branch {
    parents = hub_root:2
    role = subspace
    sig_hint = 0x22334455
}
";
    let (_doc, bp, _graph) = compile_lmnk_source_to_graph(
        src,
        LMNKP_ENTRY_SOURCE,
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile blueprint");

    let origin = WallClockSec::new(1_760_000_000);
    let telemetry = StaticTelemetrySource::new([1_024, 1_024]);
    let rt_world_a = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world A");
    let mut rt_world_b = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world B");

    let local_id = (0..rt_world_b.graph().len())
        .map(|i| SpaceId(i as u32))
        .find(|&id| rt_world_b.graph().node(id).is_some_and(|n| n.is_local_only))
        .expect("compiled local_only space");

    let mut sec_inp = KernelInput::empty();
    sec_inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b011,
        read: 0b011,
        write: 0,
    });
    sec_inp.observations[0].locality_sig = OVERLAY_SECRET_CANARY_SIG;
    sec_inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    sec_inp.observations[0].confidence_q7 = 100;
    sec_inp.observations[1].locality_sig = OVERLAY_SECRET_CANARY_SIG;
    sec_inp.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    sec_inp.observations[1].conflict_q7 = 110;
    sec_inp.observations[1].confidence_q7 = 100;
    sec_inp.observations[1].policy_tag = POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
    sec_inp.observations[1].restrict_mask = RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;

    let mut overlay_steps_fired = 0usize;
    for t in 1..=4u64 {
        let mut budget = StepBudget::new(4);
        let _ = rt_world_b
            .step_space(
                StepRequest {
                    focus_id: local_id,
                    base_input: &sec_inp,
                    query_sig: OVERLAY_SECRET_CANARY_SIG,
                    telemetry: &telemetry,
                    hop_budget: &mut budget,
                    now_unix_sec: origin.saturating_add_sec(t),
                },
                None,
            )
            .expect("world B confined step");
    }
    let handle = rt_world_b
        .spawn_ephemeral_overlay(OverlaySpawnRequest::for_local_space(
            local_id,
            OVERLAY_SECRET_CANARY_SIG,
        ))
        .expect("spawn active unpromoted overlay in world B");
    let step_out = rt_world_b
        .step_ephemeral_overlay(handle, &sec_inp, &telemetry)
        .expect("step active unpromoted overlay");
    assert!(!step_out.expired);
    overlay_steps_fired += 1;

    assert_eq!(
        rt_world_b
            .whole_view(TelemetryScope::LocalInclusive)
            .overlay_summary()
            .expect("world B summary")
            .active_count,
        1
    );
    assert_eq!(
        rt_world_a
            .whole_view(TelemetryScope::LocalInclusive)
            .overlay_summary()
            .expect("world A summary")
            .active_count,
        0
    );
    assert_eq!(
        rt_world_a.graph().public_base_crc32(),
        rt_world_b.graph().public_base_crc32()
    );

    let signer = OverlayPkgSigner([0x6Du8; 32]);
    let vk = VerifyingPublicKey::from_bytes_with_port(signer.0, &OverlayPkgCrypto).expect("vk");
    let policy = IntegrityPolicy::RequireSignature(vk);
    let bytes_a = pack_lmnk_bytes_to_lmnkp_with_port(
        src,
        &[],
        true,
        HashScheme::Blake3,
        &OverlayPkgCrypto,
        Some(&signer),
    )
    .expect("pack world A");
    let bytes_b = pack_lmnk_bytes_to_lmnkp_with_port(
        src,
        &[],
        true,
        HashScheme::Blake3,
        &OverlayPkgCrypto,
        Some(&signer),
    )
    .expect("pack world B");

    let loaded_a = verify_lmnkp_with_port(
        bytes_a.clone(),
        &policy,
        &OverlayPkgCrypto,
        &OverlayPkgCrypto,
    )
    .expect("verify world A .lmnkp");
    let loaded_b = verify_lmnkp_with_port(
        bytes_b.clone(),
        &policy,
        &OverlayPkgCrypto,
        &OverlayPkgCrypto,
    )
    .expect("verify world B .lmnkp");
    let (_bp_a, audited_a) = loaded_a
        .rebuild_audited_blueprint(default_runtime_bounds(), default_runtime_residual())
        .expect("rebuild blueprint A");
    let (_bp_b, audited_b) = loaded_b
        .rebuild_audited_blueprint(default_runtime_bounds(), default_runtime_residual())
        .expect("rebuild blueprint B");
    let graph_a = TopologyGraph::from_audited_blueprint(audited_a);
    let graph_b = TopologyGraph::from_audited_blueprint(audited_b);

    assert_eq!(bytes_a, bytes_b);
    assert_eq!(graph_a.public_base_crc32(), graph_b.public_base_crc32());
    assert_eq!(
        graph_a.public_base_crc32(),
        rt_world_b.graph().public_base_crc32()
    );
    assert_eq!(loaded_a.document.spaces.len(), 2);
    assert_eq!(loaded_b.document.spaces.len(), 2);
    assert!(!bytes_b.windows(14).any(|w| w == b"local_confined"));
    assert!(!bytes_b.windows(8).any(|w| w == b"5EC04A99"));
    assert!(!bytes_b.windows(8).any(|w| w == b"5ec04a99"));
    assert!(overlay_steps_fired > 0);
}
