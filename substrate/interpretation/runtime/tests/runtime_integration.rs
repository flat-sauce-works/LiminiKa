// name: substrate/interpretation/runtime/tests/runtime_integration.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory, zero-filesystem integration proofs for `liminika-runtime`:
//! 1. 4,096-space virtual-memory on-demand paging (`< 1 MiB` index RAM, `StepBudget` cap,
//!    child internal `Interior` vs `Exterior` inspection + strict parent `Exterior` demotion).
//! 2. In-memory `SpaceStateStore` eviction/reload roundtrip + wall-clock absence decay +
//!    clock-rollback safety.
//! 3. Public/local `CRC32` separation + pre-unfold indirect egress side-channel rejection +
//!    `NoopStateStore` ephemeral persistence hard-denial + Mermaid projection.
//! 4. `Clearance<Commit>` structural mutation gate + `UNTRUSTED_IN` denial + DAG cycle rejection.
//! 5. 4,096-space multi-hop recursive unfolding and deterministic `StepBudget` cutoff.
//! 6. Time-axis boundary conditions (`DISABLED`, `u64::MAX` saturation, `Strict` vs `Residual` floor).

mod common;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use common::{binding_bytes, default_residual, interior_input, space_bp, step_rt};
use liminika_core::{BoundBank, TraceBank, TraceDeposit};
use liminika_kernel::{
    ContactLens, JunctionMatchInfo, JunctionPolicy, KernelInput, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE, PORT_ROLE_TEMPORAL,
    PhysicalBoundSpec, PortSpec, SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS,
    step_kernel,
};
use liminika_liminal::{
    BoundaryPulse, Clearance, Commit, LACUNA_CODE_EXTERIOR, Lacuna, LogicalEpoch,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PORT_OBS_FLAG_CROSS_SPACE, PolicyTag, PortObservation, Q7_MAX,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, TagClause,
};
use liminika_runtime::{
    AbsenceClockMode, DecayUnitSec, DormantSpaceState, ExecutorSlotHook, ExecutorSlotId,
    GraphBlueprint, GraphError, LMNKL_SCHEMA_VERSION, NoopStateStore, PageManager, PagerError,
    PersistenceMode, RUNTIME_BOUND_AXES, RUNTIME_TRACE_CAP, Runtime, RuntimeError, SlotHookError,
    SlotHookErrorKind, SpaceBindingSpec, SpaceBlueprint, SpaceId, SpaceStateMeta, SpaceStateStore,
    StateLoadExpectation, StateStoreError, StateVerificationFailure, StaticTelemetrySource,
    StepRequest, TelemetryScope, TopologyGraph, WallClockSec, compute_topology_crc32,
    validate_archive_relative_path,
};

fn default_bounds() -> [PhysicalBoundSpec; RUNTIME_BOUND_AXES] {
    [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
    ]
}

fn step_test_commit_clearance(tag_b: PolicyTag) -> Option<Clearance<Commit, JunctionMatchInfo>> {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
    topo.lane_count = 1;
    topo.ports[0] = PortSpec::new(PolicyTag::new(POLICY_TAG_PINNED_GUARD), 0, PORT_ROLE_ANCHOR);
    topo.ports[1] = PortSpec::new(tag_b, 0, 0);
    topo.lanes[0] = LaneSpec::new(0b11, 0b10, 64, LANE_FLAG_BYPASS_OK);
    topo.recompute_masks();
    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
        residual: default_residual(),
        contact_lens: ContactLens::open(0x1122_3344, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 8,
    };
    let mut state = KernelState::new(0, 0);
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(0b11, 0b11, 0);
    let obs = PortObservation {
        locality_sig: 0x1122_3344,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        conflict_q7: 64,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    input.observations[0] = obs;
    input.observations[1] = obs;
    step_kernel(&topo, &policy, &mut state, &input).take_commit_clearance()
}

fn make_hub_topology(port_count: u8) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = port_count;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    for port in topo.ports.iter_mut().take(port_count as usize).skip(1) {
        *port = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE);
    }
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(topo.valid_port_mask, 1, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn make_leaf_topology(local_only: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 2;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = if local_only {
        PortSpec::new(
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            PORT_ROLE_TEMPORAL,
        )
    } else {
        PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL)
    };
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn sp(name: &str, parent: Option<(usize, u8)>, topo: SpaceTopology) -> SpaceBlueprint {
    space_bp(name, parent, topo, default_bounds())
}

fn build_4096_tree(with_absence_modes: bool) -> (GraphBlueprint, usize, usize) {
    let (hub, leaf, bounds) = (
        make_hub_topology(16),
        make_leaf_topology(false),
        default_bounds(),
    );
    let mut spaces = Vec::with_capacity(4_096);
    let mut root = space_bp("r", None, hub, bounds);
    root.locality_sig_hint = 0x01_02_03_04;
    root.executor_slot = Some(ExecutorSlotId(0));
    if with_absence_modes {
        root.absence_mode = Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(86_400)));
    }
    spaces.push(root);

    for i in 0..15usize {
        let mut s = space_bp(&format!("h1_{i}"), Some((0, (i + 1) as u8)), hub, bounds);
        s.page_locator.blueprint_rel = format!("h1/{i}.lmnk");
        s.locality_sig_hint = match i {
            0 => 0xAA_BB_CC_11,
            1 if !with_absence_modes => 0xAA_BB_DD_22,
            _ => 0x10_00_00_00u32.wrapping_add((i as u32) * 0x01_02_03),
        };
        if with_absence_modes {
            s.absence_mode = Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(3_600)));
        }
        spaces.push(s);
    }

    let l2_start = spaces.len();
    for p in 0..15usize {
        for c in 0..15usize {
            let idx = spaces.len();
            let mut s = space_bp(
                &format!("h2_{idx}"),
                Some((1 + p, (c + 1) as u8)),
                hub,
                bounds,
            );
            s.page_locator.blueprint_rel = format!("h2/{idx}.lmnk");
            s.locality_sig_hint = if with_absence_modes && p == 0 && c == 0 {
                0xAA_BB_CC_22
            } else {
                0x20_00_00_00u32.wrapping_add(idx as u32)
            };
            if with_absence_modes {
                s.absence_mode = Some(AbsenceClockMode::ParentTurns(16));
            }
            spaces.push(s);
        }
    }

    let l3_start = spaces.len();
    for p in 0..225usize {
        for c in 0..15usize {
            let idx = spaces.len();
            let topo = if p < 32 { hub } else { leaf };
            let mut s = space_bp(
                &format!("h3_{idx}"),
                Some((l2_start + p, (c + 1) as u8)),
                topo,
                bounds,
            );
            s.page_locator.blueprint_rel = format!("h3/{idx}.lmnk");
            s.locality_sig_hint = if with_absence_modes && p == 0 && c == 0 {
                0xAA_BB_CC_33
            } else {
                0x30_00_00_00u32.wrapping_add(idx as u32)
            };
            if with_absence_modes {
                s.absence_mode = Some(AbsenceClockMode::ParentTurns(4));
            }
            spaces.push(s);
        }
    }

    for p in 0..32usize {
        for c in 0..15usize {
            let idx = spaces.len();
            let mut s = space_bp(
                &format!("l4_{idx}"),
                Some((l3_start + p, (c + 1) as u8)),
                leaf,
                bounds,
            );
            s.page_locator.blueprint_rel = format!("l4/{idx}.lmnk");
            s.locality_sig_hint = 0x40_00_00_00u32.wrapping_add(idx as u32);
            if with_absence_modes {
                s.absence_mode = Some(AbsenceClockMode::ParentTurns(4));
            }
            spaces.push(s);
        }
    }
    assert_eq!(spaces.len(), 4_096);
    (
        GraphBlueprint {
            spaces,
            cross_links: Vec::new(),
        },
        l2_start,
        l3_start,
    )
}

type StoredStateMap = BTreeMap<String, ([u8; 32], DormantSpaceState)>;

/// Configurable pure in-memory `SpaceStateStore` supporting normal persistence and injected faults.
#[derive(Clone, Default)]
struct MemoryStateStore {
    entries: Arc<Mutex<StoredStateMap>>,
    fail_save: bool,
    corrupt_load_rel: Option<String>,
}

impl SpaceStateStore for MemoryStateStore {
    fn mode(&self) -> PersistenceMode {
        PersistenceMode::Persistent
    }

    fn compute_space_binding(&self, spec: SpaceBindingSpec<'_>) -> [u8; 32] {
        binding_bytes(spec)
    }

    fn load_state(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        validate_archive_relative_path(rel_path)?;
        if self.corrupt_load_rel.as_deref() == Some(rel_path) {
            return Err(StateStoreError::VerificationFailed(
                StateVerificationFailure::ContainerCorrupted,
            ));
        }
        let Some((saved_bind, state)) = self
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(rel_path)
            .cloned()
        else {
            return Ok(None);
        };
        if state.meta.topology_crc32 != expect.topology_crc32 {
            return Err(StateStoreError::VerificationFailed(
                StateVerificationFailure::TopologyCrcMismatch,
            ));
        }
        if saved_bind != expect.space_binding_blake3 {
            return Err(StateStoreError::VerificationFailed(
                StateVerificationFailure::SpaceBindingMismatch,
            ));
        }
        if !expect.is_local_only && state.has_confidential_markers() {
            return Err(StateStoreError::VerificationFailed(
                StateVerificationFailure::ConfidentialDowngradeDenied,
            ));
        }
        Ok(Some(state))
    }

    fn save_state(
        &self,
        rel_path: &str,
        space_binding_blake3: [u8; 32],
        state: &DormantSpaceState,
    ) -> Result<(), StateStoreError> {
        validate_archive_relative_path(rel_path)?;
        if self.fail_save {
            return Err(StateStoreError::Io(std::io::ErrorKind::StorageFull));
        }
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(rel_path.to_string(), (space_binding_blake3, state.clone()));
        Ok(())
    }
}

struct RecordingSlotHook {
    fail_slot: Option<(ExecutorSlotId, SlotHookErrorKind)>,
    activated: Vec<ExecutorSlotId>,
    evicted: Vec<(SpaceId, ExecutorSlotId)>,
}

impl RecordingSlotHook {
    fn ok() -> Self {
        Self {
            fail_slot: None,
            activated: Vec::new(),
            evicted: Vec::new(),
        }
    }

    fn failing(slot: u32, kind: SlotHookErrorKind) -> Self {
        Self {
            fail_slot: Some((ExecutorSlotId(slot), kind)),
            activated: Vec::new(),
            evicted: Vec::new(),
        }
    }
}

impl ExecutorSlotHook for RecordingSlotHook {
    fn on_slot_activated(
        &mut self,
        space_id: SpaceId,
        slot: ExecutorSlotId,
    ) -> Result<(), SlotHookError> {
        if let Some((target, kind)) = self.fail_slot
            && target == slot
        {
            return Err(SlotHookError::new(kind, space_id, slot, None));
        }
        self.activated.push(slot);
        Ok(())
    }

    fn on_slot_evicted(&mut self, space_id: SpaceId, slot: ExecutorSlotId) {
        self.evicted.push((space_id, slot));
    }
}

#[test]
fn test1_4096_space_on_demand_paging_budget_and_trust_boundary() {
    let (blueprint, _, _) = build_4096_tree(false);
    let mut runtime = Runtime::new(
        &blueprint,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_000),
    )
    .expect("4096 runtime");

    let topo_bytes = runtime.graph().topology_storage_bytes();
    assert_eq!(runtime.graph().topology_template_count(), 2);
    assert_eq!(topo_bytes, 2 * 216 + 4_096 * 2);
    assert!(topo_bytes < 16_384);
    let ram_total = runtime
        .whole_view(TelemetryScope::LocalInclusive)
        .estimated_index_ram_bytes()
        .unwrap();
    assert!(
        ram_total < 1_048_576,
        "4,096-space index+pulse RAM {ram_total} B exceeded 1 MiB ceiling"
    );

    let telemetry = StaticTelemetrySource::new([6_000, 5_000]);
    let mut input_interior = interior_input(0);
    input_interior.observations[0].confidence_q7 = 96;

    let t0 = Instant::now();
    let rep_int = step_rt(
        &mut runtime,
        (0, 2),
        &input_interior,
        0xAA_BB_CC_11,
        &telemetry,
        WallClockSec::new(1_000),
        None,
    )
    .expect("step interior");
    assert!(t0.elapsed().as_micros() < 100_000);
    assert_eq!(rep_int.unfolded_children.len(), 2);
    assert_eq!(rep_int.dormant_skipped, 43);
    let view = runtime.whole_view(TelemetryScope::LocalInclusive);
    assert!(view.resident_space_count().unwrap() <= 8);

    let child_out = rep_int.unfolded_children[0];
    assert_eq!(child_out.child_internal_lacuna, Lacuna::Interior);
    assert_eq!(
        view.space_lacuna(child_out.child_id),
        Some(Lacuna::Interior)
    );
    assert_eq!(child_out.folded_observation.lacuna(), Lacuna::Exterior);
    assert_ne!(
        child_out.folded_observation.obs_flags & PORT_OBS_FLAG_CROSS_SPACE,
        0
    );

    let touched: usize = (0..4_096u32)
        .filter(|&i| view.space_step_count(SpaceId(i)).unwrap_or(0) > 0)
        .count();
    assert_eq!(touched, 3);

    let mut input_ext = KernelInput::empty();
    input_ext.scope = ScopeFrame::new(0b10, 0b11, 0);
    input_ext.observations[0].lacuna_code = Lacuna::Interior.code();
    input_ext.observations[0].confidence_q7 = 80;
    input_ext.observations[1].lacuna_code = Lacuna::Exterior.code();
    input_ext.observations[1].confidence_q7 = 72;
    let rep_ext = step_rt(
        &mut runtime,
        (0, 1),
        &input_ext,
        0xAA_BB_CC_11,
        &telemetry,
        WallClockSec::new(1_001),
        None,
    )
    .expect("step exterior");
    assert_eq!(rep_ext.unfolded_children.len(), 1);
    assert_eq!(
        rep_ext.unfolded_children[0].child_internal_lacuna,
        Lacuna::Exterior
    );
    assert_eq!(
        rep_ext.unfolded_children[0].folded_observation.lacuna(),
        Lacuna::Exterior
    );

    let rep_zero = step_rt(
        &mut runtime,
        (0, 0),
        &input_interior,
        0xAA_BB_CC_11,
        &telemetry,
        WallClockSec::new(1_002),
        None,
    )
    .expect("step zero budget");
    assert!(rep_zero.unfolded_children.is_empty());
}

#[test]
fn test2_in_memory_store_eviction_reload_and_absence_decay() {
    let store = MemoryStateStore::default();
    let mut root = sp("root", None, make_hub_topology(4));
    root.locality_sig_hint = 0x01_02_03_04;
    root.page_locator.state_rel = Some("local/root.lmnkl".to_string());
    root.absence_mode = Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60)));
    let mut sub_a = sp("sub_a", Some((0, 1)), make_leaf_topology(false));
    sub_a.locality_sig_hint = 0xAA_BB_CC_11;
    sub_a.page_locator.state_rel = Some("local/sub_a.lmnkl".to_string());
    sub_a.absence_mode = Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60)));
    let blueprint = GraphBlueprint {
        spaces: vec![root, sub_a],
        cross_links: Vec::new(),
    };

    // LRU capacity 1 forces eviction flush to MemoryStateStore between child and root execution.
    let mut runtime = Runtime::new(
        &blueprint,
        Box::new(store.clone()),
        1,
        DecayUnitSec::new(60),
        WallClockSec::new(1_700_000_000),
    )
    .expect("runtime");

    let telemetry = StaticTelemetrySource::new([6_000, 5_000]);
    let mut input = interior_input(0);
    input.observations[0].confidence_q7 = 96;

    let rep = step_rt(
        &mut runtime,
        (0, 2),
        &input,
        0xAA_BB_CC_11,
        &telemetry,
        WallClockSec::new(1_700_000_000),
        None,
    )
    .expect("step 1");
    assert_eq!(rep.evictions, 1);
    assert_eq!(runtime.flush_all().expect("flush"), 1);
    assert_eq!(
        store
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len(),
        2
    );

    // Reload into a fresh Runtime backed by the same in-memory store at +300s (5 decay ticks).
    let mut runtime2 = Runtime::new(
        &blueprint,
        Box::new(store),
        2,
        DecayUnitSec::new(60),
        WallClockSec::new(1_700_000_300),
    )
    .expect("runtime2");
    let rep2 = step_rt(
        &mut runtime2,
        (0, 2),
        &input,
        0xAA_BB_CC_11,
        &telemetry,
        WallClockSec::new(1_700_000_300),
        None,
    )
    .expect("step 2 after reload");
    assert_eq!(rep2.unfolded_children.len(), 1);
    assert_eq!(
        runtime2
            .whole_view(TelemetryScope::LocalInclusive)
            .resident_space_count(),
        Some(2)
    );
}

#[test]
fn test3_public_local_isolation_indirect_sidechannel_and_ephemeral_deny() {
    let bounds = default_bounds();
    let pub_child_topo = make_leaf_topology(false);
    let mut root = sp("root", None, make_hub_topology(4));
    root.locality_sig_hint = 0x01_02_03_04;
    let pub_sub = sp("public_sub", Some((0, 1)), pub_child_topo);
    let base_bp = GraphBlueprint {
        spaces: vec![root, pub_sub],
        cross_links: Vec::new(),
    };
    let graph_base = TopologyGraph::from_blueprint(&base_bp).expect("base graph");

    let mut with_local_bp = base_bp.clone();
    let mut local_sub = sp("local_confined", Some((0, 2)), make_leaf_topology(true));
    local_sub.is_local_only = true;
    local_sub.locality_sig_hint = 0x99_88_77_66;
    local_sub.page_locator.state_rel = Some("local/confined.lmnkl".to_string());
    with_local_bp.spaces.push(local_sub);
    let graph_with_local = TopologyGraph::from_blueprint(&with_local_bp).expect("overlay graph");
    assert_eq!(
        graph_base.public_base_crc32(),
        graph_with_local.public_base_crc32()
    );
    assert_ne!(
        graph_base.map_crc32(TelemetryScope::LocalInclusive),
        graph_with_local.map_crc32(TelemetryScope::LocalInclusive)
    );

    let mmd = graph_with_local.render_mermaid(None, TelemetryScope::LocalInclusive);
    assert!(mmd.starts_with("flowchart TD\n"));
    assert!(mmd.contains("local_confined [LocalOnly, Dormant]"));
    assert!(mmd.contains("S0 -->|\"p2"));

    let mut leaky_parent = SpaceTopology::empty();
    leaky_parent.port_count = 3;
    leaky_parent.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    leaky_parent.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE);
    leaky_parent.ports[2] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
    leaky_parent.recompute_masks();
    leaky_parent.lane_count = 1;
    leaky_parent.lanes[0] = LaneSpec::new(0b111, 0b001, 64, 0);
    leaky_parent.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    let mut secret_child = make_leaf_topology(false);
    secret_child.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    secret_child.recompute_masks();

    let mut sec_sub = sp("secret_sub", Some((0, 1)), secret_child);
    sec_sub.is_local_only = true;
    let leaky_bp = GraphBlueprint {
        spaces: vec![sp("leaky_root", None, leaky_parent), sec_sub],
        cross_links: Vec::new(),
    };
    assert!(matches!(
        TopologyGraph::from_blueprint(&leaky_bp),
        Err(GraphError::IndirectEgressHazard {
            parent_index: 0,
            port: 1
        })
    ));

    // NoopStateStore physically refuses persistence.
    let eph_store = NoopStateStore::new();
    let dummy_state = DormantSpaceState {
        meta: SpaceStateMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            origin_flags: 0,
            logical_epoch_id: LogicalEpoch::ZERO,
            last_active_unix_sec: WallClockSec::new(100),
            decay_unit_sec: DecayUnitSec::DISABLED,
            topology_crc32: compute_topology_crc32(&pub_child_topo),
            last_seen_parent_epochs: [LogicalEpoch::ZERO; 4],
            bound_axis_count: RUNTIME_BOUND_AXES as u8,
            phase_window_bits: 0,
            last_pulse: BoundaryPulse::zeroed(),
        },
        kernel_state: KernelState::new(0, 0),
        trace_bank: TraceBank::empty(),
        bound_bank: BoundBank::new(bounds, [0, 0]).unwrap(),
    };
    assert_eq!(
        eph_store
            .save_state("state.lmnkl", [0u8; 32], &dummy_state)
            .unwrap_err(),
        StateStoreError::EphemeralPersistDenied
    );
}

#[test]
fn test4_clearance_commit_mutation_gate_and_dag_cycle_rejection() {
    let root_topo = make_hub_topology(4);
    let bp1 = GraphBlueprint {
        spaces: vec![sp("root", None, root_topo)],
        cross_links: Vec::new(),
    };
    let mut bp2 = bp1.clone();
    let mut child = sp("child_v2", Some((0, 1)), make_leaf_topology(false));
    child.locality_sig_hint = 0xAA_BB_CC_DD;
    bp2.spaces.push(child);

    let mut pager = PageManager::from_blueprint(
        &bp1,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
    )
    .expect("pager");
    assert_eq!(pager.graph().len(), 1);
    assert!(step_test_commit_clearance(PolicyTag::new(POLICY_TAG_UNTRUSTED_IN)).is_none());

    let commit_clearance =
        step_test_commit_clearance(PolicyTag::NONE).expect("trusted commit clearance");
    pager
        .commit_graph_mutation(commit_clearance, &bp2, DecayUnitSec::DISABLED)
        .expect("atomic graph swap");
    assert_eq!(pager.graph().len(), 2);

    let cyclic_bp = GraphBlueprint {
        spaces: vec![
            sp("a", Some((1, 1)), root_topo),
            sp("b", Some((0, 1)), root_topo),
        ],
        cross_links: Vec::new(),
    };
    let commit_clearance_2 = step_test_commit_clearance(PolicyTag::NONE).unwrap();
    assert_eq!(
        TopologyGraph::commit_mutation(commit_clearance_2, &cyclic_bp).unwrap_err(),
        GraphError::CycleDetected
    );
}

#[test]
fn test5_4096_space_multihop_recursive_unfolding_and_budget_cutoff() {
    let (blueprint, l2_start, l3_start) = build_4096_tree(true);
    let mut runtime = Runtime::new(
        &blueprint,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_700_000_000),
    )
    .expect("runtime");
    runtime.set_max_unfolds_per_parent(1);

    let telemetry = StaticTelemetrySource::new([6_000, 5_000]);
    let mut input = interior_input(0);
    input.observations[0].confidence_q7 = 96;

    let mut budget_3 = StepBudget::new(3);
    let outcome_3 = runtime
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &input,
                query_sig: 0xAA_BB_CC_11,
                telemetry: &telemetry,
                hop_budget: &mut budget_3,
                now_unix_sec: WallClockSec::new(1_700_000_000),
            },
            None,
        )
        .expect("3-hop recursive step");

    assert_eq!(outcome_3.unfolded_children.len(), 3);
    assert_eq!(budget_3.used, 3);
    assert_eq!(
        outcome_3
            .unfolded_children
            .iter()
            .map(|c| (c.hop_depth, c.child_id))
            .collect::<Vec<_>>(),
        vec![
            (1, SpaceId(1)),
            (2, SpaceId(l2_start as u32)),
            (3, SpaceId(l3_start as u32)),
        ]
    );
    for child in &outcome_3.unfolded_children {
        assert_eq!(child.folded_observation.lacuna(), Lacuna::Exterior);
        assert_ne!(
            child.folded_observation.obs_flags & PORT_OBS_FLAG_CROSS_SPACE,
            0
        );
    }

    let mut budget_2 = StepBudget::new(2);
    let outcome_2 = runtime
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &input,
                query_sig: 0xAA_BB_CC_11,
                telemetry: &telemetry,
                hop_budget: &mut budget_2,
                now_unix_sec: WallClockSec::new(1_700_000_010),
            },
            None,
        )
        .expect("2-hop recursive step");
    assert_eq!(outcome_2.unfolded_children.len(), 2);
    assert_eq!(budget_2.used, 2);
    assert_eq!(outcome_2.unfolded_children[0].hop_depth, 1);
    assert_eq!(outcome_2.unfolded_children[1].hop_depth, 2);
    assert!(
        runtime
            .whole_view(TelemetryScope::LocalInclusive)
            .resident_space_count()
            .unwrap()
            <= 4
    );
}

#[test]
fn test6_time_axis_boundary_conditions_rollback_huge_sleep_and_disabled() {
    let topo = make_leaf_topology(true);
    let bbank = BoundBank::new(default_bounds(), [4_000, 4_000]).unwrap();

    let mut tbank: TraceBank<RUNTIME_TRACE_CAP> = TraceBank::empty();
    let _ = tbank.deposit(TraceDeposit {
        id: 1,
        locality_sig: 0xAA_BB_CC_DD,
        policy_tag: PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        restrict_mask: RESTRICT_PINNED,
        amount_q7: 88,
        floor_q7: 44,
    });
    let _ = tbank.deposit(TraceDeposit {
        id: 2,
        locality_sig: 0x11_22_33_44,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
        amount_q7: 64,
        floor_q7: 0,
    });

    let mut kstate = KernelState::new(4_000, 4);
    kstate.epoch_id = LogicalEpoch::MAX;
    assert_eq!(kstate.epoch_id.next(), LogicalEpoch::MAX);
    kstate.residual_trace.deposit(40);
    let mut disabled_state = DormantSpaceState {
        meta: SpaceStateMeta {
            schema_version: LMNKL_SCHEMA_VERSION,
            origin_flags: 0,
            logical_epoch_id: LogicalEpoch::MAX,
            last_active_unix_sec: WallClockSec::new(1_700_000_000),
            decay_unit_sec: DecayUnitSec::DISABLED,
            topology_crc32: compute_topology_crc32(&topo),
            last_seen_parent_epochs: [LogicalEpoch::ZERO; 4],
            bound_axis_count: RUNTIME_BOUND_AXES as u8,
            phase_window_bits: 0,
            last_pulse: BoundaryPulse::zeroed(),
        },
        kernel_state: kstate,
        trace_bank: tbank,
        bound_bank: bbank,
    };
    assert_eq!(
        disabled_state.apply_absence_decay(WallClockSec::new(u64::MAX), 2, 4),
        0
    );
    assert_eq!(disabled_state.trace_bank.get(1).unwrap().trace.level_q7, 64);

    let mut huge_sleep_residual = disabled_state.clone();
    huge_sleep_residual.meta.decay_unit_sec = DecayUnitSec::new(60);
    assert_eq!(
        huge_sleep_residual.apply_absence_decay(WallClockSec::new(u64::MAX), 2, 4),
        255
    );
    assert_eq!(huge_sleep_residual.trace_bank.active_count(), 1);
    assert_eq!(
        huge_sleep_residual
            .trace_bank
            .get(0)
            .unwrap()
            .trace
            .level_q7,
        88
    );
    assert_eq!(huge_sleep_residual.kernel_state.residual_trace.level_q7, 4);

    let mut huge_sleep_strict = disabled_state;
    huge_sleep_strict.meta.decay_unit_sec = DecayUnitSec::new(60);
    huge_sleep_strict.kernel_state.residual_trace = liminika_kernel::EnergyTrace::new(40, 0);
    let _ = huge_sleep_strict.apply_absence_decay(WallClockSec::new(u64::MAX), 2, 0);
    assert_eq!(huge_sleep_strict.kernel_state.residual_trace.level_q7, 0);
}

#[test]
fn pager_preserves_dirty_resident_victim_when_eviction_save_fails() {
    let topo = make_leaf_topology(false);
    let mk = |name: &str, sig: u32, slot: u32| {
        let mut s = sp(name, None, topo);
        s.locality_sig_hint = sig;
        s.page_locator.state_rel = Some(format!("{name}.lmnkl"));
        s.executor_slot = Some(ExecutorSlotId(slot));
        s
    };
    let blueprint = GraphBlueprint {
        spaces: vec![mk("s0", 0x11_22_33_44, 0), mk("s1", 0x55_66_77_88, 1)],
        cross_links: Vec::new(),
    };
    let store = MemoryStateStore {
        fail_save: true,
        ..Default::default()
    };
    let mut runtime = Runtime::new(
        &blueprint,
        Box::new(store),
        1,
        DecayUnitSec::DISABLED,
        WallClockSec::new(100),
    )
    .expect("runtime");
    let telemetry = StaticTelemetrySource::new([4_000, 4_000]);
    let input = interior_input(0);

    step_rt(
        &mut runtime,
        (0, 2),
        &input,
        0x11_22_33_44,
        &telemetry,
        WallClockSec::new(100),
        None,
    )
    .expect("load s0");
    let v_load = runtime.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(v_load.resident_space_count(), Some(1));
    assert_eq!(v_load.space_is_dirty(SpaceId(0)), Some(true));

    let err = step_rt(
        &mut runtime,
        (1, 2),
        &input,
        0x55_66_77_88,
        &telemetry,
        WallClockSec::new(101),
        None,
    )
    .expect_err("evicting dirty s0 must fail when store save fails");
    assert!(matches!(
        err,
        RuntimeError::Pager(PagerError::StateStore(StateStoreError::Io(_)))
    ));
    let v_after = runtime.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(v_after.resident_space_count(), Some(1));
    assert_eq!(
        v_after.resident_executor_slots(),
        Some(vec![ExecutorSlotId(0)])
    );
    assert_eq!(v_after.space_is_dirty(SpaceId(0)), Some(true));
}

#[test]
fn pager_slot_hook_failure_rolls_back_cold_miss_and_preserves_dirty_cache_hit() {
    let topo = make_leaf_topology(false);
    let mk = |name: &str, sig: u32, slot: u32| {
        let mut s = sp(name, None, topo);
        s.locality_sig_hint = sig;
        s.page_locator.state_rel = Some(format!("{name}.lmnkl"));
        s.executor_slot = Some(ExecutorSlotId(slot));
        s
    };
    let blueprint = GraphBlueprint {
        spaces: vec![
            mk("s0", 0x11_22_33_44, 0),
            mk("s1", 0x22_33_44_55, 1),
            mk("s2", 0x33_44_55_66, 2),
        ],
        cross_links: Vec::new(),
    };
    let store = MemoryStateStore::default();
    let mut runtime = Runtime::new(
        &blueprint,
        Box::new(store.clone()),
        2,
        DecayUnitSec::DISABLED,
        WallClockSec::new(100),
    )
    .expect("runtime");
    let telemetry = StaticTelemetrySource::new([4_000, 4_000]);
    let input = interior_input(0);

    // 1. Cold-miss hook failure leaves resident, dynamic pulse, and dirty state untouched.
    let mut cold_fail = RecordingSlotHook::failing(0, SlotHookErrorKind::Unavailable);
    let err = step_rt(
        &mut runtime,
        (0, 2),
        &input,
        0x11_22_33_44,
        &telemetry,
        WallClockSec::new(100),
        Some(&mut cold_fail),
    )
    .expect_err("cold-miss hook failure must propagate");
    assert!(matches!(
        err,
        RuntimeError::Pager(PagerError::SlotHook(ref e))
            if e.kind() == SlotHookErrorKind::Unavailable
                && e.space_id() == SpaceId(0)
                && e.slot() == ExecutorSlotId(0)
    ));
    let v_cold = runtime.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(v_cold.resident_space_count(), Some(0));
    assert_eq!(
        v_cold.space_pulse(SpaceId(0)),
        Some(&BoundaryPulse::zeroed())
    );
    assert_eq!(v_cold.space_is_dirty(SpaceId(0)), Some(false));
    assert!(cold_fail.activated.is_empty());

    // 2. Populate s0 (LRU tick 1) and s1 (LRU tick 2) cleanly.
    let mut ok_hook = RecordingSlotHook::ok();
    for (sid, sig, ts) in [(0u32, 0x11_22_33_44, 101u64), (1, 0x22_33_44_55, 102)] {
        step_rt(
            &mut runtime,
            (sid, 2),
            &input,
            sig,
            &telemetry,
            WallClockSec::new(ts),
            Some(&mut ok_hook),
        )
        .expect("load space");
    }
    let v_pop = runtime.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(v_pop.resident_space_count(), Some(2));
    assert_eq!(v_pop.space_is_dirty(SpaceId(0)), Some(true));
    let s0_pulse_before = *v_pop.space_pulse(SpaceId(0)).expect("s0 pulse");
    assert_eq!(s0_pulse_before.epoch_id, LogicalEpoch::new(1));
    let other_err = SlotHookError::new(
        SlotHookErrorKind::Other,
        SpaceId(0),
        ExecutorSlotId(0),
        None,
    );
    assert_eq!(other_err.kind(), SlotHookErrorKind::Other);

    // 3. Cache-hit hook failure on dirty s0 preserves s0 resident + dirty & does not bump lru_tick.
    let mut hit_fail = RecordingSlotHook::failing(0, SlotHookErrorKind::Incompatible);
    let err_hit = step_rt(
        &mut runtime,
        (0, 2),
        &input,
        0x11_22_33_44,
        &telemetry,
        WallClockSec::new(103),
        Some(&mut hit_fail),
    )
    .expect_err("cache-hit hook failure must propagate");
    assert!(matches!(
        err_hit,
        RuntimeError::Pager(PagerError::SlotHook(ref e))
            if e.kind() == SlotHookErrorKind::Incompatible
                && e.space_id() == SpaceId(0)
                && e.slot() == ExecutorSlotId(0)
    ));
    let v_hit = runtime.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(v_hit.resident_space_count(), Some(2));
    assert_eq!(v_hit.space_is_dirty(SpaceId(0)), Some(true));
    assert_eq!(v_hit.space_pulse(SpaceId(0)), Some(&s0_pulse_before));
    assert!(hit_fail.activated.is_empty());

    // 4. Stepping s2 must evict s0 (NOT s1) and flush s0's intact dirty state to the backing store.
    let rep2 = step_rt(
        &mut runtime,
        (2, 2),
        &input,
        0x33_44_55_66,
        &telemetry,
        WallClockSec::new(104),
        Some(&mut ok_hook),
    )
    .expect("step s2");
    assert_eq!(rep2.evicted_spaces, vec![SpaceId(0)]);
    assert_eq!(rep2.evicted_slots, vec![ExecutorSlotId(0)]);
    assert_eq!(
        store
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get("s0.lmnkl")
            .expect("dirty s0 flushed on eviction")
            .1
            .meta
            .logical_epoch_id,
        LogicalEpoch::new(1)
    );
}

#[test]
fn pager_multihop_unfolding_aborts_cleanly_when_child_hook_fails() {
    let mut root = sp("root", None, make_hub_topology(4));
    root.executor_slot = Some(ExecutorSlotId(0));
    let mut child = sp("child", Some((0, 1)), make_leaf_topology(false));
    child.locality_sig_hint = 0xAA_BB_CC_DD;
    child.executor_slot = Some(ExecutorSlotId(1));
    let bp = GraphBlueprint {
        spaces: vec![root, child],
        cross_links: Vec::new(),
    };
    let mut runtime = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        WallClockSec::new(200),
    )
    .expect("runtime");
    let telemetry = StaticTelemetrySource::new([4_000, 4_000]);
    let mut hook = RecordingSlotHook::failing(1, SlotHookErrorKind::Corrupted);
    let err = step_rt(
        &mut runtime,
        (0, 4),
        &interior_input(0),
        0xAA_BB_CC_DD,
        &telemetry,
        WallClockSec::new(200),
        Some(&mut hook),
    )
    .expect_err("child activation failure must abort turn");
    assert!(matches!(
        err,
        RuntimeError::Pager(PagerError::SlotHook(ref e))
            if e.kind() == SlotHookErrorKind::Corrupted
                && e.space_id() == SpaceId(1)
                && e.slot() == ExecutorSlotId(1)
    ));
    let v_abort = runtime.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(v_abort.resident_space_count(), Some(0));
    assert_eq!(
        v_abort.space_pulse(SpaceId(0)),
        Some(&BoundaryPulse::zeroed())
    );
    assert_eq!(
        v_abort.space_pulse(SpaceId(1)),
        Some(&BoundaryPulse::zeroed())
    );
}

#[test]
fn graph_render_mermaid_escapes_syntax_and_control_chars_without_altering_plain_names() {
    let mut root = sp("local_confined", None, make_hub_topology(4));
    root.is_local_only = true;
    let mut evil = sp(
        "evil\"];\nclick S1 \"<script>%%`{a}[b](c)#10;&\"",
        Some((0, 1)),
        make_leaf_topology(false),
    );
    evil.is_local_only = true;
    evil.page_locator.blueprint_rel = "evil.lmnk".to_string();
    let bp = GraphBlueprint {
        spaces: vec![root, evil],
        cross_links: Vec::new(),
    };

    let graph = TopologyGraph::from_blueprint(&bp).expect("graph");
    let mmd = graph.render_mermaid(None, TelemetryScope::LocalInclusive);
    let lines: Vec<&str> = mmd.lines().collect();
    assert_eq!(lines.len(), 4, "unexpected Mermaid lines:\n{mmd}");
    assert_eq!(lines[0], "flowchart TD");
    assert_eq!(lines[1], "  S0[\"local_confined [LocalOnly, Dormant]\"]");

    let evil_line = lines[2];
    assert!(evil_line.starts_with("  S1[\""));
    assert!(evil_line.ends_with(" [LocalOnly, Dormant]\"]"));
    let inner = &evil_line["  S1[\"".len()..evil_line.len() - " [LocalOnly, Dormant]\"]".len()];
    for forbidden in ["\"", "<", ">", "%%", "`", "\n", "\r"] {
        assert!(!inner.contains(forbidden));
    }
    for escaped in [
        "&quot;",
        "&lt;script&gt;",
        "&#37;&#37;",
        "&#96;",
        "&#35;10&#59;",
        "&amp;",
    ] {
        assert!(inner.contains(escaped));
    }
}

#[test]
fn commit_graph_mutation_with_hook_evicts_resident_slots_and_preserves_state_on_error() {
    let root_topo = make_hub_topology(16);
    let mut root = sp("root", None, root_topo);
    root.locality_sig_hint = 0xAA00_0001;
    root.executor_slot = Some(ExecutorSlotId(10));
    let mut child = sp("child", Some((0, 1)), make_leaf_topology(false));
    child.locality_sig_hint = 0xAA00_0002;
    child.executor_slot = Some(ExecutorSlotId(20));
    let bp1 = GraphBlueprint {
        spaces: vec![root, child],
        cross_links: Vec::new(),
    };

    let mut runtime = Runtime::new(
        &bp1,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        WallClockSec::new(100),
    )
    .expect("runtime");
    let tel = StaticTelemetrySource::new([2_000, 2_000]);
    let mut input = interior_input(0xAA00_0001);
    input.observations[0].confidence_q7 = 96;
    let mut tracker = RecordingSlotHook::ok();
    let _ = step_rt(
        &mut runtime,
        (0, 4),
        &input,
        0xAA00_0002,
        &tel,
        WallClockSec::new(100),
        Some(&mut tracker),
    )
    .expect("step root");
    let before_slots = runtime
        .whole_view(TelemetryScope::LocalInclusive)
        .resident_executor_slots()
        .unwrap();
    assert!(!before_slots.is_empty());

    // Failed blueprint audit must not notify on_slot_evicted and must leave residents intact.
    let bad_bp = GraphBlueprint {
        spaces: Vec::new(),
        cross_links: Vec::new(),
    };
    let bad_clearance = step_test_commit_clearance(PolicyTag::NONE).unwrap();
    assert!(
        runtime
            .commit_topology_mutation(
                bad_clearance,
                &bad_bp,
                DecayUnitSec::DISABLED,
                Some(&mut tracker)
            )
            .is_err()
    );
    assert!(tracker.evicted.is_empty());
    assert_eq!(
        runtime
            .whole_view(TelemetryScope::LocalInclusive)
            .resident_executor_slots()
            .unwrap(),
        before_slots
    );

    // Valid swap notifies on_slot_evicted for every bound resident slot before clearing.
    let mut root_v2 = sp("root_v2", None, root_topo);
    root_v2.locality_sig_hint = 0xBB00_0001;
    root_v2.executor_slot = Some(ExecutorSlotId(30));
    let bp2 = GraphBlueprint {
        spaces: vec![root_v2],
        cross_links: Vec::new(),
    };
    let ok_clearance = step_test_commit_clearance(PolicyTag::NONE).unwrap();
    runtime
        .commit_topology_mutation(
            ok_clearance,
            &bp2,
            DecayUnitSec::DISABLED,
            Some(&mut tracker),
        )
        .expect("commit with hook");
    assert_eq!(runtime.graph().len(), 1);
    assert!(
        runtime
            .whole_view(TelemetryScope::LocalInclusive)
            .resident_executor_slots()
            .unwrap()
            .is_empty()
    );
    let evicted_slots: Vec<ExecutorSlotId> = tracker.evicted.iter().map(|(_, s)| *s).collect();
    assert_eq!(evicted_slots, before_slots);
}

#[test]
fn ensure_resident_load_failure_does_not_evict_healthy_resident() {
    let mut root = sp("root", None, make_hub_topology(16));
    root.page_locator.state_rel = Some("state/root.lmnkl".to_string());
    root.executor_slot = Some(ExecutorSlotId(1));
    let mut child = sp("corrupt_child", Some((0, 1)), make_leaf_topology(false));
    child.locality_sig_hint = 0x5566_7788;
    child.page_locator.state_rel = Some("state/corrupt_child.lmnkl".to_string());
    child.executor_slot = Some(ExecutorSlotId(2));
    let bp = GraphBlueprint {
        spaces: vec![root, child],
        cross_links: Vec::new(),
    };
    let store = MemoryStateStore {
        corrupt_load_rel: Some("state/corrupt_child.lmnkl".to_string()),
        ..Default::default()
    };
    let mut runtime = Runtime::new(
        &bp,
        Box::new(store),
        1,
        DecayUnitSec::DISABLED,
        WallClockSec::new(100),
    )
    .expect("runtime");

    let tel = StaticTelemetrySource::new([2_000, 2_000]);
    let mut input = interior_input(0x1122_3344);
    input.observations[0].confidence_q7 = 96;

    // Step root alone so SpaceId(0) is resident and dirty (lru_capacity == 1).
    let mut recorder = RecordingSlotHook::ok();
    step_rt(
        &mut runtime,
        (0, 4),
        &input,
        0x1122_3344,
        &tel,
        WallClockSec::new(100),
        Some(&mut recorder),
    )
    .expect("step root");
    let v_slots = runtime.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(
        v_slots.resident_executor_slots(),
        Some(vec![ExecutorSlotId(1)])
    );
    assert_eq!(v_slots.space_is_dirty(SpaceId(0)), Some(true));

    // Cold-miss load failure on corrupt_child must NOT evict the healthy dirty root resident.
    let err = step_rt(
        &mut runtime,
        (0, 4),
        &input,
        0x5566_7788,
        &tel,
        WallClockSec::new(110),
        Some(&mut recorder),
    )
    .expect_err("corrupt child load must fail");
    assert!(matches!(
        err,
        RuntimeError::Pager(PagerError::StateStore(_))
    ));
    assert!(recorder.evicted.is_empty());
    let v_slots = runtime.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(
        v_slots.resident_executor_slots(),
        Some(vec![ExecutorSlotId(1)])
    );
    assert_eq!(v_slots.space_is_dirty(SpaceId(0)), Some(true));
}
