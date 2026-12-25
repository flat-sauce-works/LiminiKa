// name: substrate/interpretation/runtime/tests/runtime_lifecycle.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory `Runtime` integration proofs for `liminika-runtime`:
//! 1. Two-axis epoch clock counterexamples (same-frequency opposite-phase co-activity == 0,
//!    past-burst vs active regular separation, >= 35 s wall-clock invariance, NTP rollback safety,
//!    3-week sleep saturated decay + `ClockDrift` with `RESTRICT_PINNED` intact).
//! 2. Flagless freeze 4-guard invariants and bit-exact RAM LRU hit vs store reload parity.
//! 3. `TopologyGraph` CSR extensions: depth >= 2 physical-clock rejection, `Timeless` decay
//!    rejection, indirect egress taint audit across `CrossBoundaryLink` chains, and `O(K)`
//!    `MapFilter` subtree extraction.
//! 4. `Runtime` single gateway: nominal skip vs problem-triggered on-demand `Timeless`
//!    consultation with strict `local_epoch += 1` (zero double-step) and `Timeless` `+0`, initial
//!    anchor pulse, live `TraceBank` driving, prior-epoch (`t - 1`) self-excluded
//!    `PORT_ROLE_TOPOLOGY_VIEW`, affine `Clearance<Commit>` mutation, and 2-mode escaped Mermaid.

mod common;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use common::{binding_bytes, default_residual, interior_input, space_bp, step_rt};
use liminika_core::{TraceBank, TraceDeposit};
use liminika_kernel::{
    ContactLens, FULL_SIG_MASK, JunctionMatchInfo, JunctionPolicy, KernelInput, KernelPolicy,
    KernelState, LANE_FLAG_BYPASS_OK, LANE_FLAG_EGRESS_PATH, LaneSpec, PORT_ROLE_ANCHOR,
    PORT_ROLE_SUBSPACE, PORT_ROLE_TEMPORAL, PORT_ROLE_TIMELESS, PORT_ROLE_TOPOLOGY_VIEW,
    PhysicalBoundSpec, PortSpec, SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS,
    TOPOLOGY_FLAG_TIMELESS, step_kernel,
};
use liminika_liminal::{
    BoundaryPath, BoundaryPulse, CLEARANCE_CODE_NONE, CLEARANCE_CODE_OBSERVED, Clearance, Commit,
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED, Lacuna, LogicalEpoch,
    POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_BOUND_CEILING, PULSE_FLAG_CLOCK_DRIFT, PULSE_FLAG_FAULT,
    PULSE_FLAG_NOMINAL_RETURN, PULSE_FLAG_OBSERVED, PULSE_FLAG_POLICY_VETO, PULSE_FLAG_TIMELESS,
    PULSE_FLAG_TOPOLOGY_VIEW, PathBound, PolicyTag, PortObservation, Q7_MAX, RESTRICT_LOCAL_ONLY,
    RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, TENSION_KIND_TEMPORAL_TIMELESS, TagClause,
    TemporalKind, TensionKind, pack_pulse_state,
};
use liminika_runtime::{
    AbsenceClockMode, AxisId, AxisReading, AxisTelemetrySource, BrokerAction, BrokerActionPhase,
    BrokerClient, BrokerPolicy, BrokerRecencyView, ChildFrame, ClientId,
    CrossBoundaryLinkBlueprint, DecayUnitSec, DormantSpaceState, ExecutorSlotHook, ExecutorSlotId,
    FrameBoundary, FrameBoundaryError, GraphBlueprint, GraphError, HoldTicks, MapFilter,
    MapTelemetryIndex, MonotonicWallClock, NoopStateStore, ObserverIndex, OffloadTier,
    OverlayError, OverlaySpawnRequest, ParentFrame, PersistenceMode, PulseVisibility,
    RUNTIME_BOUND_AXES, RecallQuery, ReclaimResult, Runtime, RuntimeError, SlotHookError,
    SlotHookErrorKind, SpaceBindingSpec, SpaceBlueprint, SpaceId, SpaceOperationalStatus,
    SpaceStateStore, StateLoadExpectation, StateStoreError, StateVerificationFailure,
    StaticTelemetrySource, StepRequest, TELEMETRY_TOP_TENSION_CAP, TelemetryPulseUpdate,
    TelemetryScope, TopologyGraph, WallClockSec, validate_archive_relative_path,
};

fn default_bounds() -> [PhysicalBoundSpec; RUNTIME_BOUND_AXES] {
    [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
    ]
}

fn make_temporal_topo(port_count: u8, with_view_port: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = port_count;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL,
    );
    for (p, slot) in topo
        .ports
        .iter_mut()
        .enumerate()
        .take(port_count as usize)
        .skip(1)
    {
        let role = if with_view_port && p + 1 == port_count as usize {
            PORT_ROLE_TOPOLOGY_VIEW
        } else {
            PORT_ROLE_SUBSPACE
        };
        *slot = PortSpec::new(PolicyTag::NONE, 0, role);
    }
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(topo.valid_port_mask, 0b01, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn make_timeless_topo() -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS | TOPOLOGY_FLAG_TIMELESS;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR | PORT_ROLE_TIMELESS,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(topo.valid_port_mask, 0b01, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn make_space(
    name: &str,
    parent: Option<usize>,
    parent_port: u8,
    temporal_kind: TemporalKind,
    topology: SpaceTopology,
    absence_mode: Option<AbsenceClockMode>,
) -> SpaceBlueprint {
    let mut sp = space_bp(
        name,
        parent.map(|p| (p, parent_port)),
        topology,
        default_bounds(),
    );
    sp.temporal_kind = temporal_kind;
    if temporal_kind == TemporalKind::Timeless {
        sp.role_flags = PORT_ROLE_TIMELESS;
    }
    sp.page_locator.blueprint_rel = "test.lmnk".to_string();
    sp.absence_mode = absence_mode;
    sp
}

fn sp_t(
    name: &str,
    parent: Option<(usize, u8)>,
    ports: u8,
    abs: Option<AbsenceClockMode>,
) -> SpaceBlueprint {
    let (p, pp) = parent.map_or((None, 0), |(i, port)| (Some(i), port));
    make_space(
        name,
        p,
        pp,
        TemporalKind::Temporal,
        make_temporal_topo(ports, false),
        abs,
    )
}

fn sp_tl(name: &str, parent: Option<(usize, u8)>) -> SpaceBlueprint {
    let (p, pp) = parent.map_or((None, 0), |(i, port)| (Some(i), port));
    make_space(
        name,
        p,
        pp,
        TemporalKind::Timeless,
        make_timeless_topo(),
        None,
    )
}

fn bp_only(spaces: Vec<SpaceBlueprint>) -> GraphBlueprint {
    GraphBlueprint {
        spaces,
        cross_links: Vec::new(),
    }
}

fn eph_rt(bp: &GraphBlueprint, lru: usize, decay: DecayUnitSec, origin: WallClockSec) -> Runtime {
    Runtime::new(bp, Box::new(NoopStateStore::new()), lru, decay, origin).expect("rt")
}

fn mem_rt(
    bp: &GraphBlueprint,
    store: impl SpaceStateStore + 'static,
    lru: usize,
    decay: DecayUnitSec,
    origin: WallClockSec,
) -> Runtime {
    Runtime::new(bp, Box::new(store), lru, decay, origin).expect("rt")
}

fn lstep(
    rt: &mut Runtime,
    fb: (u32, u8),
    inp: &KernelInput,
    sig: u32,
    now: WallClockSec,
) -> Result<liminika_runtime::StepOutcome, RuntimeError> {
    let tel = StaticTelemetrySource::new([2_000, 2_000]);
    step_rt(rt, fb, inp, sig, &tel, now, None)
}

fn lstep_h(
    rt: &mut Runtime,
    fb: (u32, u8),
    inp: &KernelInput,
    sig: u32,
    now: WallClockSec,
    hook: Option<&mut dyn ExecutorSlotHook>,
) -> Result<liminika_runtime::StepOutcome, RuntimeError> {
    let tel = StaticTelemetrySource::new([1_000, 1_000]);
    step_rt(rt, fb, inp, sig, &tel, now, hook)
}

fn make_fault_bound(space_raw: u16, root_only: bool) -> PathBound<BoundaryPulse> {
    let mut p = BoundaryPulse::zeroed();
    p.epoch_id = LogicalEpoch::new(1);
    p.state_code = pack_pulse_state(
        LACUNA_CODE_UNDEFINED,
        if root_only {
            CLEARANCE_CODE_OBSERVED
        } else {
            CLEARANCE_CODE_NONE
        },
    );
    p.pulse_flags = if root_only {
        PULSE_FLAG_OBSERVED | PULSE_FLAG_FAULT
    } else {
        PULSE_FLAG_FAULT
    };
    let path = if root_only {
        BoundaryPath::root()
    } else {
        BoundaryPath::root()
            .push(space_raw, Lacuna::Undefined, 0b01)
            .expect("path")
    };
    PathBound::new(path, p)
}

fn step_commit_clearance(tag_b: PolicyTag) -> Option<Clearance<Commit, JunctionMatchInfo>> {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
    topo.lane_count = 1;
    topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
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

type StoredStateMap = BTreeMap<String, ([u8; 32], DormantSpaceState)>;

#[derive(Clone, Default)]
struct MemStateStore {
    files: Arc<Mutex<StoredStateMap>>,
    fail_delete: bool,
}

impl SpaceStateStore for MemStateStore {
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
        let guard = self.files.lock().unwrap_or_else(|e| e.into_inner());
        let Some((saved_bind, st)) = guard.get(rel_path) else {
            return Ok(None);
        };
        if st.meta.topology_crc32 != expect.topology_crc32 {
            return Err(StateStoreError::VerificationFailed(
                StateVerificationFailure::TopologyCrcMismatch,
            ));
        }
        if *saved_bind != expect.space_binding_blake3 {
            return Err(StateStoreError::VerificationFailed(
                StateVerificationFailure::SpaceBindingMismatch,
            ));
        }
        if !expect.is_local_only && st.has_confidential_markers() {
            return Err(StateStoreError::VerificationFailed(
                StateVerificationFailure::ConfidentialDowngradeDenied,
            ));
        }
        Ok(Some(st.clone()))
    }

    fn save_state(
        &self,
        rel_path: &str,
        space_binding_blake3: [u8; 32],
        state: &DormantSpaceState,
    ) -> Result<(), StateStoreError> {
        validate_archive_relative_path(rel_path)?;
        self.files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(rel_path.to_string(), (space_binding_blake3, state.clone()));
        Ok(())
    }

    fn delete_state(&self, rel_path: &str) -> Result<(), StateStoreError> {
        if self.fail_delete {
            return Err(StateStoreError::Io(std::io::ErrorKind::PermissionDenied));
        }
        validate_archive_relative_path(rel_path)?;
        self.files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(rel_path);
        Ok(())
    }
}

struct SimpleBrokerClient {
    id: ClientId,
    space: SpaceId,
    axis_mask: u8,
    slots: usize,
}

impl BrokerClient for SimpleBrokerClient {
    fn client_id(&self) -> ClientId {
        self.id
    }
    fn space_id(&self) -> SpaceId {
        self.space
    }
    fn axis_mask(&self) -> u8 {
        self.axis_mask
    }
    fn current_tier(&self) -> OffloadTier {
        OffloadTier::Tier0
    }
    fn is_focused(&self) -> bool {
        false
    }
    fn is_suspended(&self) -> bool {
        false
    }
    fn reclaim_one(&mut self, _axis: AxisId, _recency: BrokerRecencyView<'_>) -> ReclaimResult {
        if self.slots > 0 {
            self.slots -= 1;
            ReclaimResult::Freed
        } else {
            ReclaimResult::AlreadyAtFloor
        }
    }
    fn suspend_client(&mut self) -> bool {
        false
    }
    fn restore_one(&mut self, _axis: AxisId) -> bool {
        false
    }
}

struct FailOnSlotHook(ExecutorSlotId);

impl ExecutorSlotHook for FailOnSlotHook {
    fn on_slot_activated(
        &mut self,
        space_id: SpaceId,
        slot: ExecutorSlotId,
    ) -> Result<(), SlotHookError> {
        if slot == self.0 {
            return Err(SlotHookError::new(
                SlotHookErrorKind::Io,
                space_id,
                slot,
                None,
            ));
        }
        Ok(())
    }
    fn on_slot_evicted(&mut self, _space_id: SpaceId, _slot: ExecutorSlotId) {}
}

fn record_pub_pulse(
    idx: &mut MapTelemetryIndex,
    space_id: SpaceId,
    subtree_root: SpaceId,
    pulse: &BoundaryPulse,
    macro_spread_q7: u8,
) {
    idx.record_pulse(TelemetryPulseUpdate {
        space_id,
        subtree_root,
        temporal_kind: TemporalKind::Temporal,
        pulse,
        macro_spread_q7,
        visibility: PulseVisibility::Public,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
    });
}

fn exterior_problem_input(sig: u32) -> KernelInput {
    let mut input = interior_input(sig);
    input.scope = ScopeFrame::new(0b11, 0b11, 0);
    input.observations[1].locality_sig = sig;
    input.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    input.observations[1].conflict_q7 = 64;
    input.observations[1].confidence_q7 = 96;
    input
}

fn make_sibling_fail_blueprint() -> GraphBlueprint {
    let mut root_sp = sp_t("root", None, 4, None);
    root_sp.executor_slot = Some(ExecutorSlotId(1));
    let mk_child = |name: &str, port: u8, slot: u32| {
        let mut c = sp_t(
            name,
            Some((0, port)),
            2,
            Some(AbsenceClockMode::ParentTurns(1)),
        );
        c.locality_sig_hint = 0xAA_BB_CC_DD;
        c.executor_slot = Some(ExecutorSlotId(slot));
        c
    };
    bp_only(vec![
        root_sp,
        mk_child("child_a", 1, 2),
        mk_child("child_b", 2, 3),
    ])
}

#[test]
fn two_axis_clock_phase_counterexamples_and_ntp_rollback_3week_sleep() {
    let mut idx = ObserverIndex::new(8, 8);
    let (morning, evening, burst_old, steady) = (SpaceId(1), SpaceId(2), SpaceId(3), SpaceId(4));
    let loc = TelemetryScope::LocalInclusive;

    for turn in [10u32, 12, 14, 16] {
        let _ = idx.record_step(morning, Some(LogicalEpoch::new(turn)));
    }
    for turn in [11u32, 13, 15, 17] {
        let _ = idx.record_step(evening, Some(LogicalEpoch::new(turn)));
    }
    assert_eq!(
        idx.phase_coactivity(morning, evening, LogicalEpoch::new(17), loc),
        (0, 8)
    );

    for turn in 1..=4u32 {
        let _ = idx.record_step(burst_old, Some(LogicalEpoch::new(turn)));
    }
    let burst_before = *idx.header(burst_old, loc).unwrap();
    for turn in [40u32, 44, 48] {
        let _ = idx.record_step(steady, Some(LogicalEpoch::new(turn)));
    }
    assert_eq!(
        idx.effective_phase_window(burst_old, LogicalEpoch::new(48), loc),
        0
    );
    assert_eq!(*idx.header(burst_old, loc).unwrap(), burst_before);
    assert_eq!(
        idx.effective_phase_window(steady, LogicalEpoch::new(48), loc)
            .count_ones(),
        3
    );

    let origin = WallClockSec::new(1_700_000_000);
    let mut phys = MonotonicWallClock::new(origin);
    assert_eq!(phys.observe(origin.saturating_add_sec(45)), (45, 45));
    assert_eq!(
        idx.effective_phase_window(steady, LogicalEpoch::new(48), loc)
            .count_ones(),
        3
    );
    assert_eq!(phys.observe(origin.saturating_sub_sec(500)), (45, 0));
    assert_eq!(phys.high_water(), origin.saturating_add_sec(45));

    let mut root = sp_t(
        "root",
        None,
        2,
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
    );
    root.page_locator.state_rel = Some("local/root.lmnkl".to_string());
    let bp = bp_only(vec![root]);
    let store = MemStateStore::default();
    let mut rt = mem_rt(&bp, store.clone(), 4, DecayUnitSec::new(60), origin);
    let inp = interior_input(0x1122_3344);
    let out1 = lstep(&mut rt, (0, 4), &inp, 0x1122_3344, origin).expect("step 1");
    assert_eq!(
        (
            out1.absence_ticks,
            out1.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT
        ),
        (0, 0)
    );

    assert_eq!(rt.flush_all().expect("flush"), 1);
    {
        let mut guard = store.files.lock().unwrap_or_else(|e| e.into_inner());
        let (_, saved) = guard.get_mut("local/root.lmnkl").unwrap();
        let _ = saved.trace_bank.deposit(TraceDeposit {
            id: 777,
            locality_sig: 0xAABB_CCDD,
            policy_tag: PolicyTag::new(POLICY_TAG_PINNED_GUARD),
            restrict_mask: RESTRICT_PINNED,
            amount_q7: 90,
            floor_q7: 90,
        });
        let _ = saved.trace_bank.deposit(TraceDeposit {
            id: 888,
            locality_sig: 0x5566_7788,
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
            amount_q7: 80,
            floor_q7: 0,
        });
    }

    let mut rt_reload = mem_rt(&bp, store, 4, DecayUnitSec::new(60), origin);
    let out2 = lstep(
        &mut rt_reload,
        (0, 4),
        &inp,
        0x1122_3344,
        origin.saturating_add_sec(21 * 86_400),
    )
    .unwrap();
    assert_eq!(
        (out2.absence_ticks, out2.tension.kind),
        (255, TensionKind::ClockDrift)
    );
    assert_ne!(out2.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT, 0);

    let st = rt_reload.resident_state(SpaceId(0), loc).unwrap();
    let has_id = |id: u32, lvl: Option<u8>| {
        (0..16)
            .filter_map(|i| st.trace_bank.get(i))
            .any(|s| s.is_occupied() && s.id == id && lvl.is_none_or(|l| s.trace.level_q7 == l))
    };
    assert!(has_id(777, Some(90)) && !has_id(888, None));
}

#[test]
fn flagless_freeze_unstepped_guard_and_ram_vs_store_reload_bit_exact_parity() {
    let loc = TelemetryScope::LocalInclusive;
    let mut idx = ObserverIndex::new(4, 4);
    for _ in 0..500 {
        let _ = idx.record_step(SpaceId(0), None);
    }
    assert_eq!(idx.local_epoch(SpaceId(0), loc), LogicalEpoch::new(500));
    assert_eq!(
        idx.parent_delta_preview(SpaceId(1), Some(LogicalEpoch::new(500))),
        0
    );
    assert_eq!(idx.record_step(SpaceId(1), Some(LogicalEpoch::new(500))), 0);
    let hdr = idx.header(SpaceId(1), loc).unwrap();
    assert_eq!(
        (
            hdr.local_epoch,
            hdr.last_seen_parent_epoch,
            hdr.phase_window_bits
        ),
        (LogicalEpoch::new(1), LogicalEpoch::new(500), 1)
    );

    let mut root = sp_t(
        "root",
        None,
        4,
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
    );
    root.page_locator.state_rel = Some("local/root.lmnkl".to_string());
    let mut child = sp_t(
        "child",
        Some((0, 1)),
        2,
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
    );
    child.page_locator.state_rel = Some("local/child.lmnkl".to_string());
    let bp = bp_only(vec![root, child]);

    let t0 = WallClockSec::new(1_700_000_000);
    let tel = StaticTelemetrySource::new([3_000, 3_000]);
    let mut rt_ram = mem_rt(&bp, MemStateStore::default(), 4, DecayUnitSec::new(60), t0);
    let mut rt_disk = mem_rt(&bp, MemStateStore::default(), 1, DecayUnitSec::new(60), t0);

    let run_seq = |rt: &mut Runtime| {
        let (c_in, r_in) = (interior_input(0x2233_4455), interior_input(0x9988_7766));
        let _ = step_rt(rt, (1, 4), &c_in, 0x2233_4455, &tel, t0, None).unwrap();
        let _ = step_rt(
            rt,
            (0, 4),
            &r_in,
            0x9988_7766,
            &tel,
            t0.saturating_add_sec(30),
            None,
        )
        .unwrap();
        let out = step_rt(
            rt,
            (1, 4),
            &c_in,
            0x2233_4455,
            &tel,
            t0.saturating_add_sec(600),
            None,
        )
        .unwrap();
        let state = rt.resident_state(SpaceId(1), loc).unwrap().clone();
        let hdr = rt.whole_view(loc).space_epoch_header(SpaceId(1)).unwrap();
        (out, state, hdr)
    };

    let (out_ram, state_ram, hdr_ram) = run_seq(&mut rt_ram);
    let (out_disk, state_disk, hdr_disk) = run_seq(&mut rt_disk);
    assert_eq!((out_ram.evictions, out_disk.evictions), (0, 1));
    assert_eq!((out_ram.absence_ticks, out_disk.absence_ticks), (10, 10));
    assert_eq!(
        (out_ram.pulse, hdr_ram, state_ram),
        (out_disk.pulse, hdr_disk, state_disk)
    );
}

#[test]
fn graph_rejects_depth2_physical_clock_timeless_decay_and_cross_link_egress_taint() {
    let d0 = sp_t(
        "d0",
        None,
        4,
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(3600))),
    );
    let d1 = sp_t(
        "d1",
        Some((0, 1)),
        4,
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(600))),
    );
    let bad_d2 = sp_t(
        "d2_bad",
        Some((1, 1)),
        2,
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
    );
    assert_eq!(
        TopologyGraph::from_blueprint(&bp_only(vec![d0.clone(), d1.clone(), bad_d2])).unwrap_err(),
        GraphError::InvalidAbsenceClock {
            space_index: 2,
            depth: 2
        }
    );

    let mut bad_tl = sp_tl("tl_bad", Some((0, 2)));
    bad_tl.absence_mode = Some(AbsenceClockMode::ParentTurns(4));
    assert_eq!(
        TopologyGraph::from_blueprint(&bp_only(vec![d0.clone(), bad_tl])).unwrap_err(),
        GraphError::InvalidAbsenceClock {
            space_index: 1,
            depth: 1
        }
    );

    let mut egress_topo = SpaceTopology::empty();
    egress_topo.port_count = 3;
    egress_topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    egress_topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    egress_topo.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_EGRESS_SINK),
        0,
        PORT_ROLE_TEMPORAL,
    );
    egress_topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    egress_topo.recompute_masks();
    egress_topo.lane_count = 1;
    egress_topo.lanes[0] = LaneSpec::new(0b111, 0b001, 64, LANE_FLAG_BYPASS_OK);
    egress_topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    let mut observer = make_space(
        "local_egress_observer",
        None,
        0,
        TemporalKind::Temporal,
        egress_topo,
        None,
    );
    observer.is_local_only = true;
    let mut secret_target = sp_tl("secret_timeless", None);
    secret_target.is_local_only = true;
    secret_target.topology.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        PORT_ROLE_TIMELESS,
    );
    assert_eq!(
        TopologyGraph::from_blueprint(&GraphBlueprint {
            spaces: vec![observer, secret_target],
            cross_links: vec![CrossBoundaryLinkBlueprint {
                observer: 0,
                local_port: 2,
                target: 1
            }],
        })
        .unwrap_err(),
        GraphError::IndirectEgressHazard {
            parent_index: 0,
            port: 2
        }
    );

    let d2_ok = sp_t(
        "d2_ok",
        Some((1, 1)),
        2,
        Some(AbsenceClockMode::ParentTurns(4)),
    );
    let valid_bp = GraphBlueprint {
        spaces: vec![d0, d1, d2_ok, sp_tl("sibling", Some((0, 2)))],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 2,
            local_port: 1,
            target: 3,
        }],
    };
    let graph = TopologyGraph::from_blueprint(&valid_bp).expect("valid graph");
    assert_eq!(
        (
            graph.node(SpaceId(2)).unwrap().subtree_root,
            graph.node(SpaceId(2)).unwrap().depth
        ),
        (SpaceId(1), 2)
    );
    let rt_filter = eph_rt(
        &valid_bp,
        4,
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_700_000_000),
    );
    let vf = rt_filter.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(
        vf.filter_spaces(MapFilter::Subtree(SpaceId(1))),
        vec![SpaceId(1), SpaceId(2)]
    );
    assert_eq!(
        vf.filter_spaces(MapFilter::BoundedSubtree {
            root: SpaceId(0),
            max_depth: 1
        }),
        vec![SpaceId(0), SpaceId(1), SpaceId(3)]
    );
    assert_eq!(
        vf.filter_spaces(MapFilter::All),
        vec![SpaceId(0), SpaceId(1), SpaceId(2), SpaceId(3)]
    );
}

#[test]
fn runtime_nominal_skips_timeless_problem_reevaluates_once_and_drives_banks_and_whole_view() {
    let mut root = sp_t("root", None, 6, None);
    root.space_tag = 10;
    let mut topo_a = make_temporal_topo(4, true);
    topo_a.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    topo_a.recompute_masks();
    topo_a.lanes[0] = LaneSpec::new(topo_a.valid_port_mask, 0b01, 64, LANE_FLAG_BYPASS_OK);
    let mut peer_a = make_space("peer_a", Some(0), 1, TemporalKind::Temporal, topo_a, None);
    peer_a.space_tag = 21;
    let mut peer_b = make_space(
        "peer_b",
        Some(0),
        2,
        TemporalKind::Temporal,
        make_temporal_topo(4, true),
        None,
    );
    peer_b.space_tag = 22;
    let mut tl_ref = sp_tl("timeless_ref[inject]<script>;\"", Some((0, 3)));
    tl_ref.locality_sig_hint = 0x5566_7788;
    tl_ref.space_tag = 99;

    let bp = GraphBlueprint {
        spaces: vec![root, peer_a, peer_b, tl_ref],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 1,
            local_port: 2,
            target: 3,
        }],
    };
    let origin = WallClockSec::new(1_700_000_000);
    let t = |s| origin.saturating_add_sec(s);
    let mut rt = eph_rt(&bp, 8, DecayUnitSec::DISABLED, origin);

    let anchor = *rt
        .whole_view(TelemetryScope::LocalInclusive)
        .space_pulse(SpaceId(3))
        .unwrap();
    assert_eq!(
        (anchor.epoch_id, anchor.locality_sig),
        (LogicalEpoch::ZERO, 0x5566_7788)
    );
    assert_ne!(anchor.pulse_flags & PULSE_FLAG_TIMELESS, 0);

    let (nom, prob) = (
        interior_input(0x1122_3344),
        exterior_problem_input(0x5566_7788),
    );
    let nom_out = lstep(&mut rt, (1, 4), &nom, 0x1122_3344, origin).unwrap();
    assert_ne!(nom_out.pulse.pulse_flags & PULSE_FLAG_NOMINAL_RETURN, 0);
    assert_eq!(
        (
            nom_out.timeless_links_consulted,
            nom_out.pulse.epoch_id,
            nom_out.pulse.space_tag
        ),
        (0, LogicalEpoch::new(1), 21)
    );
    assert!(nom_out.trace_deposited);
    assert!(
        rt.resident_state(SpaceId(1), TelemetryScope::LocalInclusive)
            .unwrap()
            .trace_bank
            .active_count()
            >= 1
    );

    let prob_out = lstep(&mut rt, (1, 4), &prob, 0x5566_7788, t(1)).unwrap();
    assert_eq!(
        (prob_out.timeless_links_consulted, prob_out.pulse.epoch_id),
        (1, LogicalEpoch::new(2))
    );
    assert_eq!(
        rt.whole_view(TelemetryScope::LocalInclusive)
            .space_epoch_header(SpaceId(3))
            .unwrap()
            .local_epoch,
        LogicalEpoch::ZERO
    );
    assert_ne!(prob_out.tension.kind, TensionKind::None);

    let self_nom = lstep(&mut rt, (1, 4), &nom, 0x1122_3344, t(2)).unwrap();
    assert_ne!(self_nom.pulse.pulse_flags & PULSE_FLAG_NOMINAL_RETURN, 0);

    let _ = lstep(&mut rt, (1, 4), &prob, 0x5566_7788, t(3)).unwrap();
    let peer_b_out = lstep(
        &mut rt,
        (2, 4),
        &interior_input(0x9999_AAAA),
        0x9999_AAAA,
        t(4),
    )
    .unwrap();
    assert_ne!(peer_b_out.pulse.pulse_flags & PULSE_FLAG_TOPOLOGY_VIEW, 0);

    let local_view = rt.whole_view(TelemetryScope::LocalInclusive);
    let (m1, m2) = (
        local_view.render_static_mermaid(MapFilter::All),
        local_view.render_live_mermaid(MapFilter::All),
    );
    for mmd in [&m1, &m2] {
        assert!(mmd.starts_with("flowchart TD\n"));
        for tok in [
            "subgraph Temporal",
            "subgraph Timeless",
            "-->",
            "-.->",
            "&lt;script&gt;",
        ] {
            assert!(mmd.contains(tok));
        }
        assert!(!mmd.contains("<script>"));
    }
    assert!(m2.contains("TIMELESS") && (m2.contains("ACTIVE") || m2.contains("FROZEN")));

    let commit_clearance = step_commit_clearance(PolicyTag::NONE).unwrap();
    let next_bp = bp_only(vec![
        sp_t("root_v2", None, 2, None),
        sp_tl("tl_v2", Some((0, 1))),
    ]);
    rt.commit_topology_mutation(commit_clearance, &next_bp, DecayUnitSec::DISABLED, None)
        .expect("valid commit clearance must mutate graph");
    assert_eq!(
        (rt.graph().len(), rt.graph().name(SpaceId(0))),
        (2, Some("root_v2"))
    );
    assert!(step_commit_clearance(PolicyTag::new(POLICY_TAG_UNTRUSTED_IN)).is_none());
}

#[derive(Default)]
struct CountingSlotHook {
    activations: usize,
    evictions: usize,
}

impl ExecutorSlotHook for CountingSlotHook {
    fn on_slot_activated(&mut self, _: SpaceId, _: ExecutorSlotId) -> Result<(), SlotHookError> {
        self.activations += 1;
        Ok(())
    }
    fn on_slot_evicted(&mut self, _: SpaceId, _: ExecutorSlotId) {
        self.evictions += 1;
    }
}

#[test]
fn rollback_reevaluate_invokes_hook_once_and_clock_drift_syncs_pulse_tension_port_mask() {
    let mut root_sp = sp_t(
        "root",
        None,
        3,
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
    );
    root_sp.executor_slot = Some(ExecutorSlotId(7));
    let bp = GraphBlueprint {
        spaces: vec![root_sp, sp_tl("timeless_ethics", None)],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 0,
            local_port: 2,
            target: 1,
        }],
    };
    let origin = WallClockSec::new(1_700_000_000);
    let mut rt = eph_rt(&bp, 4, DecayUnitSec::new(60), origin);
    let mut hook = CountingSlotHook::default();
    let nominal = interior_input(0x1122_3344);

    let out1 = lstep_h(
        &mut rt,
        (0, 4),
        &nominal,
        0x1122_3344,
        origin,
        Some(&mut hook),
    )
    .unwrap();
    assert_eq!(
        (out1.pulse.epoch_id, hook.activations),
        (LogicalEpoch::new(1), 1)
    );

    let out2 = lstep_h(
        &mut rt,
        (0, 4),
        &nominal,
        0x1122_3344,
        origin.saturating_add_sec(60 * 300),
        Some(&mut hook),
    )
    .unwrap();
    assert_eq!(
        (
            out2.timeless_links_consulted,
            out2.pulse.epoch_id,
            hook.activations,
            out2.absence_ticks
        ),
        (1, LogicalEpoch::new(2), 2, 255)
    );
    assert_ne!(out2.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT, 0);
    assert_eq!(out2.pulse.tension_port_mask, out2.tension.port_mask);
    assert_ne!(out2.pulse.tension_port_mask, 0);
}

#[test]
fn map_telemetry_index_resets_subtree_peaks_on_clear_and_updates_longest_frozen_on_resume() {
    let mut idx = MapTelemetryIndex::new(4);
    let (root, child_a, child_b) = (SpaceId(0), SpaceId(1), SpaceId(2));
    let mk_p = |ep: u32, tension: u8, delta: u32| {
        let mut p = BoundaryPulse::zeroed();
        p.epoch_id = LogicalEpoch::new(ep);
        p.tension_q7 = tension;
        if tension > 0 {
            p.tension_kind = TENSION_KIND_TEMPORAL_TIMELESS;
        }
        p.parent_delta_epochs = delta;
        p
    };
    let snap_key = |i: &MapTelemetryIndex| {
        let s = i.live_snapshot(TelemetryScope::PublicOnly);
        let sub = s.active_subtrees()[0];
        (
            s.longest_frozen_space,
            s.longest_frozen_delta,
            sub.tension_count,
            sub.max_tension_q7,
            sub.max_spread_q7,
        )
    };

    record_pub_pulse(&mut idx, child_a, root, &mk_p(1, 80, 20), 40);
    record_pub_pulse(&mut idx, child_b, root, &mk_p(1, 30, 10), 10);
    assert_eq!(snap_key(&idx), (Some(child_a), 20, 2, 80, 40));

    record_pub_pulse(&mut idx, child_a, root, &mk_p(2, 0, 1), 0);
    assert_eq!(snap_key(&idx), (Some(child_b), 10, 1, 30, 10));

    let p_zero = mk_p(3, 0, 0);
    record_pub_pulse(&mut idx, child_a, root, &p_zero, 0);
    record_pub_pulse(&mut idx, child_b, root, &p_zero, 0);
    assert_eq!(snap_key(&idx), (None, 0, 0, 0, 0));
}

#[test]
fn map_telemetry_index_handles_more_than_16_frozen_and_tense_spaces_across_subtrees() {
    let mut idx = MapTelemetryIndex::new(32);
    let (sub_a, sub_b) = (SpaceId(0), SpaceId(1));

    for i in 0..20u32 {
        let mut p = BoundaryPulse::zeroed();
        p.epoch_id = LogicalEpoch::new(1);
        p.tension_q7 = 10 + (i as u8) * 2;
        p.tension_kind = TENSION_KIND_TEMPORAL_TIMELESS;
        p.parent_delta_epochs = 5 + i * 2;
        record_pub_pulse(
            &mut idx,
            SpaceId(i + 2),
            if i < 10 { sub_a } else { sub_b },
            &p,
            5 + i as u8,
        );
    }
    idx.commit_epoch(LogicalEpoch::new(1));
    assert_eq!(
        idx.project_topology_view_observation(SpaceId(21), TelemetryScope::PublicOnly)
            .pressure_q15,
        41u16 * 512
    );

    let mut nominal = BoundaryPulse::zeroed();
    nominal.epoch_id = LogicalEpoch::new(2);
    for i in 4..20u32 {
        record_pub_pulse(
            &mut idx,
            SpaceId(i + 2),
            if i < 10 { sub_a } else { sub_b },
            &nominal,
            0,
        );
    }
    let snap = idx.live_snapshot(TelemetryScope::PublicOnly);
    assert_eq!(
        (
            snap.longest_frozen_space,
            snap.longest_frozen_delta,
            snap.active_tension_count,
            snap.active_tensions()[0].space_id,
            snap.active_tensions()[0].tension_q7,
        ),
        (Some(SpaceId(5)), 11, 4, SpaceId(5), 16)
    );
    let sub_a_sum = snap
        .active_subtrees()
        .iter()
        .find(|s| s.subtree_root == sub_a)
        .expect("sub_a summary");
    assert_eq!(
        (
            sub_a_sum.tension_count,
            sub_a_sum.max_tension_q7,
            sub_a_sum.max_spread_q7
        ),
        (4, 16, 8)
    );
}

#[test]
fn runtime_broker_evicts_long_idle_high_epoch_space_before_recent_low_epoch_space() {
    let mut s_idle = sp_t("idle", Some((0, 1)), 2, None);
    s_idle.locality_sig_hint = 0xAA_00_00_00;
    let mut s_fresh = sp_t("fresh", Some((0, 2)), 2, None);
    s_fresh.locality_sig_hint = 0xBB_00_00_00;
    let bp = bp_only(vec![sp_t("root", None, 3, None), s_idle, s_fresh]);
    let origin = WallClockSec::new(1_700_000_000);
    let mut rt = eph_rt(&bp, 4, DecayUnitSec::DISABLED, origin)
        .with_broker_policy(BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(1),
            suspend_hold: HoldTicks::new(2),
            restore_hold: HoldTicks::new(1),
        })
        .unwrap();

    for (sid, sig, n) in [
        (1u32, 0x11_22_33_44, 100),
        (0, 0x55_66_77_88, 99),
        (2, 0x99_AA_BB_CC, 1),
    ] {
        let inp = interior_input(sig);
        for _ in 0..n {
            let _ = lstep(&mut rt, (sid, 2), &inp, sig, origin).unwrap();
        }
    }
    let view = rt.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(
        (
            view.effective_macro_epoch(),
            view.space_epoch_header(SpaceId(1)).unwrap().local_epoch,
            view.space_epoch_header(SpaceId(2)).unwrap().local_epoch,
        ),
        (
            LogicalEpoch::new(200),
            LogicalEpoch::new(100),
            LogicalEpoch::new(1)
        )
    );

    let mut domains = [
        SimpleBrokerClient {
            id: ClientId(1),
            space: SpaceId(1),
            axis_mask: 1,
            slots: 1,
        },
        SimpleBrokerClient {
            id: ClientId(2),
            space: SpaceId(2),
            axis_mask: 1,
            slots: 1,
        },
    ];
    let dec = rt.arbitrate_resources(
        &[AxisReading::new(AxisId::new(0).unwrap(), 10, true)],
        &mut domains,
    );
    assert_eq!(dec.actions.len(), 1);
    assert!(matches!(
        dec.actions[0],
        BrokerAction::EvictedElasticSlot { axis, client_id: ClientId(1), reason }
            if axis == AxisId::new(0).unwrap() && reason.is_ceiling_or_fault()
    ));
}

#[test]
fn signal_propagation_matrix_axis0_axis1_secret_timeless_egress_and_forbid_tags() {
    struct FixedTelemetry([u16; 2], [bool; 2]);
    impl AxisTelemetrySource for FixedTelemetry {
        fn sample_q15(&self) -> [u16; 2] {
            self.0
        }
        fn faults(&self) -> [bool; 2] {
            self.1
        }
    }

    let origin = WallClockSec::new(1_700_050_000);
    let t = |s| origin.saturating_add_sec(s);
    let mut sp_axis = sp_t("axis_probe", None, 2, None);
    sp_axis.bound_specs = [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(20_000, 1_500, 2, 16, 40),
    ];
    let mut tl_topo = SpaceTopology::empty();
    tl_topo.flags = TOPOLOGY_FLAG_TIMELESS;
    tl_topo.port_count = 1;
    tl_topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR | PORT_ROLE_TIMELESS);
    tl_topo.recompute_masks();
    tl_topo.lane_count = 1;
    tl_topo.lanes[0] = LaneSpec::new(0b1, 0b1, 64, 0);
    let sp_timeless = make_space(
        "timeless_probe",
        None,
        0,
        TemporalKind::Timeless,
        tl_topo,
        None,
    );

    let mut eg_topo = SpaceTopology::empty();
    eg_topo.port_count = 2;
    eg_topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        PORT_ROLE_ANCHOR,
    );
    eg_topo.ports[1] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
    eg_topo.recompute_masks();
    eg_topo.lane_count = 1;
    eg_topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, LANE_FLAG_EGRESS_PATH);
    let mut sp_egress = make_space(
        "egress_probe",
        None,
        0,
        TemporalKind::Temporal,
        eg_topo,
        None,
    );
    sp_egress.is_local_only = true;

    let bp = bp_only(vec![sp_axis, sp_timeless, sp_egress]);
    let mut rt = eph_rt(&bp, 8, DecayUnitSec::DISABLED, origin)
        .with_broker_policy(BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(1),
            suspend_hold: HoldTicks::new(2),
            restore_hold: HoldTicks::new(1),
        })
        .unwrap();
    let inp = interior_input(0);

    let out_a1 = step_rt(
        &mut rt,
        (0, 4),
        &inp,
        0x1122_3344,
        &FixedTelemetry([8_000, 21_500], [false, false]),
        t(1),
        None,
    )
    .unwrap();
    let out_a0 = step_rt(
        &mut rt,
        (0, 4),
        &inp,
        0x1122_3344,
        &FixedTelemetry([26_000, 6_000], [false, false]),
        t(2),
        None,
    )
    .unwrap();
    let out_tl = step_rt(
        &mut rt,
        (1, 4),
        &inp,
        0x1122_3344,
        &FixedTelemetry([30_000, 30_000], [false, false]),
        t(3),
        None,
    )
    .unwrap();
    assert!(out_a1.pulse.headroom_q7 < 128);
    assert_ne!(out_a1.pulse.pulse_flags & PULSE_FLAG_BOUND_CEILING, 0);
    assert_ne!(out_a0.pulse.pulse_flags & PULSE_FLAG_BOUND_CEILING, 0);
    let pub_p0 = rt.public_whole_view().space_pulse(SpaceId(0)).unwrap();
    assert_ne!(pub_p0.pulse_flags & PULSE_FLAG_BOUND_CEILING, 0);
    assert_eq!(out_tl.pulse.epoch_id, LogicalEpoch::ZERO);
    assert_ne!(out_tl.pulse.pulse_flags & PULSE_FLAG_TIMELESS, 0);

    let mut eg_in = interior_input(0);
    eg_in.scope = ScopeFrame::new(0b01, 0b01, 0b10);
    eg_in.observations[1].lacuna_code = LACUNA_CODE_INTERIOR;
    eg_in.observations[1].confidence_q7 = 100;
    let out_eg = step_rt(
        &mut rt,
        (2, 4),
        &eg_in,
        0x5566_7788,
        &FixedTelemetry([4_000, 4_000], [false, false]),
        t(4),
        None,
    )
    .unwrap();
    assert_ne!(out_eg.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
    assert_ne!(out_eg.pulse.egress_blocked_mask & (1 << 1), 0);
    assert!(rt.public_whole_view().space_pulse(SpaceId(2)).is_none());
    assert_ne!(
        rt.whole_view(TelemetryScope::LocalInclusive)
            .space_pulse(SpaceId(2))
            .unwrap()
            .egress_blocked_mask
            & (1 << 1),
        0
    );

    let mut tb: TraceBank<2> = TraceBank::empty();
    let _ = tb.deposit(TraceDeposit {
        id: 1,
        locality_sig: 0xAA_BB_CC_DD,
        policy_tag: PolicyTag::new(POLICY_TAG_SECRET),
        restrict_mask: RESTRICT_LOCAL_ONLY,
        amount_q7: 100,
        floor_q7: 0,
    });
    let _ = tb.deposit(TraceDeposit {
        id: 2,
        locality_sig: 0xAA_BB_00_00,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
        amount_q7: 40,
        floor_q7: 0,
    });
    assert_eq!(
        tb.recall_and_consume(
            0xAA_BB_CC_DD,
            FULL_SIG_MASK,
            1,
            10,
            POLICY_TAG_SECRET,
            RESTRICT_LOCAL_ONLY
        )
        .unwrap()
        .id,
        2
    );

    let (axis0, axis1) = (AxisId::new(0).unwrap(), AxisId::new(1).unwrap());
    let mut doms = [SimpleBrokerClient {
        id: ClientId(9),
        space: SpaceId(0),
        axis_mask: 0b11,
        slots: 1,
    }];
    let bdec = rt.arbitrate_resources(
        &[
            AxisReading::new(axis0, 32, false),
            AxisReading::new(axis1, 16, true),
        ],
        &mut doms,
    );
    assert_eq!(
        (
            bdec.actions.len(),
            bdec.actions[0].axis(),
            bdec.actions[0].reason().phase
        ),
        (1, axis1, BrokerActionPhase::UnfocusedElastic)
    );
    assert!(bdec.actions[0].reason().is_ceiling_or_fault());
}

#[test]
fn consecutive_parent_child_unfold_has_zero_lag_and_restart_restores_unloaded_parent_clock() {
    let origin = WallClockSec::new(1_700_000_000);
    let mut root = sp_t("root", None, 3, None);
    root.page_locator.state_rel = Some("local/root.lmnkl".to_string());
    let mut mid = sp_t("mid", Some((0, 1)), 3, None);
    mid.locality_sig_hint = 0x11_22_33_44;
    mid.page_locator.state_rel = Some("local/mid.lmnkl".to_string());
    let mut leaf = sp_t(
        "leaf",
        Some((1, 1)),
        2,
        Some(AbsenceClockMode::ParentTurns(1)),
    );
    leaf.locality_sig_hint = 0x11_22_33_44;
    leaf.page_locator.state_rel = Some("local/leaf.lmnkl".to_string());
    let bp = bp_only(vec![root, mid, leaf]);
    let store = MemStateStore::default();
    let mut rt = mem_rt(&bp, store.clone(), 4, DecayUnitSec::DISABLED, origin);

    let inp_res = interior_input(0x11_22_33_44);
    for _ in 0..2 {
        let out = lstep(&mut rt, (0, 8), &inp_res, 0x11_22_33_44, origin).expect("unfold");
        assert_eq!(out.unfolded_children.len(), 2);
        assert!(
            !rt.whole_view(TelemetryScope::LocalInclusive)
                .render_live_mermaid(MapFilter::All)
                .contains("FROZEN")
        );
    }
    let inp_other = interior_input(0x99_88_77_66);
    for _ in 0..40 {
        let _ = lstep(&mut rt, (1, 2), &inp_other, 0x99_88_77_66, origin).expect("mid");
    }
    assert!(rt.flush_all().expect("flush") >= 2);

    let mut rt_restart = mem_rt(&bp, store, 1, DecayUnitSec::DISABLED, origin);
    let out_leaf = lstep(&mut rt_restart, (2, 4), &inp_res, 0x11_22_33_44, origin).expect("leaf");
    assert_eq!(
        (out_leaf.absence_ticks, out_leaf.tension.kind),
        (40, TensionKind::ClockDrift)
    );
    assert_eq!(out_leaf.pulse.pulse_flags & PULSE_FLAG_NOMINAL_RETURN, 0);
    assert!(!out_leaf.decision.early_nominal_return);
    assert_eq!(
        rt_restart
            .whole_view(TelemetryScope::LocalInclusive)
            .resident_space_count(),
        Some(1)
    );
}

#[test]
fn wall_clock_drift_respects_fault_and_policy_veto_and_clears_nominal_flag() {
    let origin = WallClockSec::new(1_700_000_000);
    let t = |s| origin.saturating_add_sec(s);
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = 3;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::new(POLICY_TAG_SECRET), 0, PORT_ROLE_TEMPORAL);
    topo.ports[2] = PortSpec::new(PolicyTag::new(POLICY_TAG_EGRESS_SINK), 0, 0);
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b111, 0b001, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    let mut space = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        topo,
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(10))),
    );
    space.is_local_only = true;
    let bp = bp_only(vec![space]);
    let mut rt = eph_rt(&bp, 2, DecayUnitSec::new(10), origin);

    let nom = interior_input(0x11_22_33_44);
    let _ = lstep(&mut rt, (0, 4), &nom, 0x11_22_33_44, origin).expect("birth");

    let mut fault_in = nom;
    fault_in.external_fault = true;
    let out_fault = lstep(&mut rt, (0, 4), &fault_in, 0x11_22_33_44, t(100_000)).expect("fault");
    assert!(out_fault.pulse.is_fault());
    assert_eq!(
        (
            out_fault.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT,
            out_fault.tension.kind
        ),
        (0, TensionKind::None)
    );

    let mut veto_in = interior_input(0);
    veto_in.scope = ScopeFrame::new(0b010, 0b111, 0b100);
    veto_in.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    veto_in.observations[1].confidence_q7 = 100;
    veto_in.observations[1].policy_tag = POLICY_TAG_UNTRUSTED_IN;
    veto_in.observations[2].lacuna_code = LACUNA_CODE_INTERIOR;
    veto_in.observations[2].confidence_q7 = 100;
    let out_veto = lstep(&mut rt, (0, 4), &veto_in, 0x11_22_33_44, t(300_000)).expect("veto");
    assert_ne!(out_veto.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
    assert_eq!(
        (
            out_veto.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT,
            out_veto.tension.kind
        ),
        (0, TensionKind::None)
    );
}

#[test]
fn timeless_cross_link_preserves_focal_sig_and_cold_temporal_link_skips_zero_pulse() {
    let origin = WallClockSec::new(1_700_000_000);
    let mut root_topo = SpaceTopology::empty();
    root_topo.port_count = 4;
    root_topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    root_topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
    root_topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    root_topo.ports[3] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
    root_topo.recompute_masks();
    root_topo.lane_count = 1;
    root_topo.lanes[0] = LaneSpec::new(0b1111, 0b0001, 64, 0);

    let root = make_space("root", None, 0, TemporalKind::Temporal, root_topo, None);
    let mut tl = sp_tl("canon", None);
    tl.locality_sig_hint = 0xEE_FF_EE_FF;
    let bp = GraphBlueprint {
        spaces: vec![root, tl, sp_t("cold_peer", None, 2, None)],
        cross_links: vec![
            CrossBoundaryLinkBlueprint {
                observer: 0,
                target: 1,
                local_port: 2,
            },
            CrossBoundaryLinkBlueprint {
                observer: 0,
                target: 2,
                local_port: 3,
            },
        ],
    };
    let mut rt = eph_rt(&bp, 4, DecayUnitSec::DISABLED, origin);

    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::new(1 << 1, (1 << 0) | (1 << 1), 0);
    inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[0].confidence_q7 = 127;
    inp.observations[0].locality_sig = 0xAA_BB_CC_DD;
    inp.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    inp.observations[1].confidence_q7 = 24;
    inp.observations[1].conflict_q7 = 32;
    inp.observations[1].locality_sig = 0x12_34_56_78;

    let out = lstep(&mut rt, (0, 8), &inp, 0x12_34_56_78, origin).expect("step");
    assert_eq!(
        (out.timeless_links_consulted, out.pulse.locality_sig),
        (1, 0x12_34_56_78)
    );
    assert_ne!(out.tension.kind, TensionKind::UnobservedGap);
    let st = rt
        .resident_state(SpaceId(0), TelemetryScope::LocalInclusive)
        .expect("resident");
    assert!(
        (0..16)
            .filter_map(|i| st.trace_bank.get(i))
            .any(|s| s.is_occupied() && s.id == 0x12_34_56_78)
    );
}

#[test]
fn partial_sibling_failure_rolls_back_earlier_child_epochs_and_telemetry() {
    let origin = WallClockSec::new(1_700_000_000);
    let mut rt = eph_rt(
        &make_sibling_fail_blueprint(),
        4,
        DecayUnitSec::DISABLED,
        origin,
    );
    let inp = interior_input(0xAA_BB_CC_DD);

    let out1 = lstep_h(&mut rt, (0, 8), &inp, 0xAA_BB_CC_DD, origin, None).expect("turn 1");
    assert_eq!(out1.unfolded_children.len(), 2);
    let loc = TelemetryScope::LocalInclusive;
    let vb = rt.whole_view(loc);
    assert_eq!(vb.effective_macro_epoch(), LogicalEpoch::new(1));
    let before = (
        vb.space_epoch_header(SpaceId(1)).unwrap(),
        vb.space_last_active_macro_epoch(SpaceId(1)).unwrap(),
        vb.space_step_count(SpaceId(1)).unwrap(),
        *vb.live_telemetry(),
    );

    let mut fail_hook = FailOnSlotHook(ExecutorSlotId(3));
    let err = lstep_h(
        &mut rt,
        (0, 8),
        &inp,
        0xAA_BB_CC_DD,
        origin.saturating_add_sec(60),
        Some(&mut fail_hook),
    )
    .expect_err("sibling failure must fail the turn");
    assert!(matches!(err, RuntimeError::Pager(_)));

    let va = rt.whole_view(loc);
    assert_eq!(
        (
            va.effective_macro_epoch(),
            va.physical_clock().unwrap().high_water()
        ),
        (LogicalEpoch::new(1), origin)
    );
    assert_eq!(
        (
            va.space_epoch_header(SpaceId(1)).unwrap(),
            va.space_last_active_macro_epoch(SpaceId(1)).unwrap(),
            va.space_step_count(SpaceId(1)).unwrap(),
            *va.live_telemetry(),
        ),
        before
    );
    assert_eq!(
        rt.resident_state(SpaceId(1), loc)
            .unwrap()
            .meta
            .logical_epoch_id,
        LogicalEpoch::new(1)
    );
}

#[test]
fn preview_surviving_banks_hydrates_unloaded_parent_epoch_from_persisted_store() {
    let origin = WallClockSec::new(1_700_000_000);
    let mut root_sp = sp_t("root", None, 2, None);
    root_sp.page_locator.state_rel = Some("root.lmnkl".to_string());
    let mut child_sp = sp_t(
        "child",
        Some((0, 1)),
        2,
        Some(AbsenceClockMode::ParentTurns(1)),
    );
    child_sp.page_locator.state_rel = Some("child.lmnkl".to_string());
    child_sp.locality_sig_hint = 0x11_22_33_44;
    let bp = bp_only(vec![root_sp, child_sp]);
    let shared_store = MemStateStore::default();

    {
        let mut rt = mem_rt(&bp, shared_store.clone(), 4, DecayUnitSec::DISABLED, origin);
        let _ = lstep_h(
            &mut rt,
            (0, 8),
            &interior_input(0x11_22_33_44),
            0x11_22_33_44,
            origin,
            None,
        )
        .unwrap();
        let inp_p = interior_input(0x99_88_77_66);
        for _ in 0..40 {
            let _ = lstep_h(&mut rt, (0, 8), &inp_p, 0x99_88_77_66, origin, None).unwrap();
        }
        let _ = rt.flush_all().expect("flush");
    }

    struct FailRootOnceStore {
        inner: MemStateStore,
        fail_root: AtomicBool,
    }
    impl SpaceStateStore for FailRootOnceStore {
        fn mode(&self) -> PersistenceMode {
            self.inner.mode()
        }
        fn compute_space_binding(&self, spec: SpaceBindingSpec<'_>) -> [u8; 32] {
            self.inner.compute_space_binding(spec)
        }
        fn load_state(
            &self,
            state_rel: &str,
            expect: StateLoadExpectation,
        ) -> Result<Option<DormantSpaceState>, StateStoreError> {
            if state_rel == "root.lmnkl" && self.fail_root.swap(false, Ordering::SeqCst) {
                return Err(StateStoreError::Io(std::io::ErrorKind::Interrupted));
            }
            self.inner.load_state(state_rel, expect)
        }
        fn save_state(
            &self,
            state_rel: &str,
            bind: [u8; 32],
            state: &DormantSpaceState,
        ) -> Result<(), StateStoreError> {
            self.inner.save_state(state_rel, bind, state)
        }
    }

    let mut rt2 = mem_rt(
        &bp,
        FailRootOnceStore {
            inner: shared_store,
            fail_root: AtomicBool::new(true),
        },
        4,
        DecayUnitSec::DISABLED,
        origin,
    );
    let err = lstep_h(
        &mut rt2,
        (1, 8),
        &interior_input(0x11_22_33_44),
        0x11_22_33_44,
        origin,
        None,
    )
    .expect_err("transient parent load failure must error");
    assert!(matches!(err, RuntimeError::Pager(_)));
    let loc = TelemetryScope::LocalInclusive;
    assert_eq!(
        rt2.whole_view(loc)
            .space_epoch_header(SpaceId(0))
            .unwrap()
            .local_epoch,
        LogicalEpoch::ZERO
    );
    assert!(rt2.resident_state(SpaceId(1), loc).is_none());
    let preview_tb = rt2
        .preview_surviving_banks(SpaceId(1), origin, loc)
        .expect("cold preview");
    assert_eq!(preview_tb.active_count(), 0);
}

#[test]
fn map_telemetry_top_tensions_tie_break_matches_rebuild_on_full_ring_eviction() {
    let mut idx = MapTelemetryIndex::new(20);
    let root = SpaceId(0);
    let mut p = BoundaryPulse::zeroed();
    p.epoch_id = LogicalEpoch::new(1);
    p.tension_q7 = 40;
    p.tension_kind = TENSION_KIND_TEMPORAL_TIMELESS;
    for raw in 1..=(TELEMETRY_TOP_TENSION_CAP as u32) {
        record_pub_pulse(&mut idx, SpaceId(raw), root, &p, 0);
    }

    let top_ids = |i: &MapTelemetryIndex| -> Vec<SpaceId> {
        i.live_snapshot(TelemetryScope::PublicOnly)
            .active_tensions()
            .iter()
            .map(|e| e.space_id)
            .collect()
    };
    p.tension_q7 = 80;
    record_pub_pulse(&mut idx, SpaceId(17), root, &p, 0);
    let after_insert = top_ids(&idx);
    assert!(after_insert.contains(&SpaceId(1)) && !after_insert.contains(&SpaceId(16)));

    p.tension_q7 = 50;
    record_pub_pulse(&mut idx, SpaceId(17), root, &p, 0);
    assert_eq!(after_insert, top_ids(&idx));
}

#[test]
fn parent_upper_port_scope_bits_fail_closed_in_narrower_resonant_child_without_taint_bypass() {
    let mut parent = sp_t("wide_parent", None, 6, None);
    parent.is_local_only = true;
    let mut child = sp_t("narrow_child", Some((0, 5)), 4, None);
    child.is_local_only = true;
    let origin = WallClockSec::new(1_700_000_000);
    let mut rt = eph_rt(
        &bp_only(vec![parent, child]),
        4,
        DecayUnitSec::DISABLED,
        origin,
    );

    let mut inp = interior_input(0x1122_3344);
    inp.scope = ScopeFrame::new(0b00_0001, 0b01_0001, 0b00_1000);
    inp.observations[4].lacuna_code = LACUNA_CODE_EXTERIOR;
    inp.observations[4].confidence_q7 = 100;
    inp.observations[4].policy_tag = POLICY_TAG_SECRET;
    inp.observations[4].restrict_mask = RESTRICT_NO_EGRESS;

    let out = lstep(&mut rt, (0, 4), &inp, 0x1122_3344, origin).expect("step");
    assert_eq!(out.unfolded_children.len(), 1);
    assert!(out.unfolded_children[0].child_pulse.is_fault());
    assert!(out.decision.action_clearance().is_none() && out.decision.commit_clearance().is_none());
}

#[test]
fn tight_lru_mid_turn_sibling_failure_preserves_ephemeral_dormant_state_and_overlay_probe_clean() {
    let origin = WallClockSec::new(1_770_000_000);
    let telemetry = StaticTelemetrySource::new([1_000, 1_000]);
    let mut rt = eph_rt(
        &make_sibling_fail_blueprint(),
        2,
        DecayUnitSec::DISABLED,
        origin,
    );
    let inp = interior_input(0xAA_BB_CC_DD);

    lstep_h(&mut rt, (1, 4), &inp, 0xAA_BB_CC_DD, origin, None).expect("warm child_a");
    let pre = rt
        .resident_state(SpaceId(1), TelemetryScope::LocalInclusive)
        .unwrap()
        .clone();
    assert_eq!(pre.kernel_state.epoch_id, LogicalEpoch::new(1));

    let mut hook = FailOnSlotHook(ExecutorSlotId(3));
    let mut b_fail = StepBudget::new(8);
    let err = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &inp,
                query_sig: 0xAA_BB_CC_DD,
                telemetry: &telemetry,
                hop_budget: &mut b_fail,
                now_unix_sec: origin.saturating_add_sec(10),
            },
            Some(&mut hook),
        )
        .expect_err("sibling failure must roll back cleanly");
    assert!(matches!(err, RuntimeError::Pager(_)));
    assert_eq!(b_fail.remaining(), 8);
    let post = rt
        .resident_state(SpaceId(1), TelemetryScope::LocalInclusive)
        .unwrap();
    assert_eq!(
        (post.kernel_state.epoch_id, post.meta.last_pulse),
        (pre.kernel_state.epoch_id, pre.meta.last_pulse)
    );
}

#[test]
fn fault_isolated_blocks_unfolded_child_cross_link_and_overlays_preserving_inv09() {
    let origin = WallClockSec::new(1_770_000_000);
    let mut pub_child = sp_t(
        "pub_child",
        Some((0, 1)),
        2,
        Some(AbsenceClockMode::ParentTurns(1)),
    );
    pub_child.locality_sig_hint = 0xAA_BB_CC_DD;
    let mut confined_child = sp_t(
        "confined_child",
        Some((0, 2)),
        2,
        Some(AbsenceClockMode::ParentTurns(1)),
    );
    confined_child.is_local_only = true;
    confined_child.locality_sig_hint = 0xAA_BB_CC_DD;
    let bp = GraphBlueprint {
        spaces: vec![
            sp_t("root", None, 4, None),
            pub_child,
            confined_child,
            sp_tl("tl_anchor", None),
        ],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 0,
            target: 3,
            local_port: 3,
        }],
    };
    let telemetry = StaticTelemetrySource::new([1_000, 1_000]);
    let mut rt = eph_rt(&bp, 8, DecayUnitSec::DISABLED, origin);

    let fb = FrameBoundary::<ChildFrame, ParentFrame>::new();
    fb.adapter_undefined_fault(&mut rt, make_fault_bound(2, false), SpaceId(2), SpaceId(0))
        .unwrap();
    let mut ov_req = OverlaySpawnRequest::for_local_space(SpaceId(2), 0x1122_3344);
    ov_req.min_strain_threshold = 0;
    assert_eq!(
        rt.spawn_ephemeral_overlay(ov_req).unwrap_err(),
        OverlayError::AnchorFaultIsolated(SpaceId(2))
    );

    let inp = interior_input(0xAA_BB_CC_DD);
    let ok_pub = lstep_h(&mut rt, (0, 8), &inp, 0xAA_BB_CC_DD, origin, None).unwrap();
    assert_eq!(
        (
            ok_pub.unfolded_children.len(),
            ok_pub.unfolded_children[0].child_id
        ),
        (1, SpaceId(1))
    );

    assert!(rt.reset_fault_isolation(SpaceId(2)));
    let handle = rt.spawn_ephemeral_overlay(ov_req).expect("spawn overlay");
    fb.adapter_undefined_fault(&mut rt, make_fault_bound(2, false), SpaceId(2), SpaceId(0))
        .unwrap();
    assert_eq!(
        rt.step_ephemeral_overlay(handle, &inp, &telemetry)
            .unwrap_err(),
        OverlayError::AnchorFaultIsolated(SpaceId(2))
    );

    fb.adapter_undefined_fault(&mut rt, make_fault_bound(1, false), SpaceId(1), SpaceId(0))
        .unwrap();
    let check_iso =
        |r: &mut Runtime, inp: &KernelInput, sig: u32, bud: u8, dt: u64, exp: SpaceId| {
            let mut b = StepBudget::new(bud);
            let req = StepRequest {
                focus_id: SpaceId(0),
                base_input: inp,
                query_sig: sig,
                telemetry: &telemetry,
                hop_budget: &mut b,
                now_unix_sec: origin.saturating_add_sec(dt),
            };
            assert_eq!(
                r.step_space(req, None).unwrap_err(),
                RuntimeError::SpaceFaultIsolated(exp)
            );
            assert_eq!(b.remaining(), bud);
        };
    check_iso(&mut rt, &inp, 0xAA_BB_CC_DD, 6, 10, SpaceId(1));
    assert!(rt.reset_fault_isolation(SpaceId(1)));

    fb.adapter_undefined_fault(&mut rt, make_fault_bound(3, false), SpaceId(3), SpaceId(0))
        .unwrap();
    let mut alert_inp = KernelInput::empty();
    alert_inp.scope = ScopeFrame::new(0b01, 0b01, 0);
    alert_inp.observations[0].lacuna_code = LACUNA_CODE_EXTERIOR;
    alert_inp.observations[0].confidence_q7 = 100;
    alert_inp.observations[0].conflict_q7 = 64;
    check_iso(&mut rt, &alert_inp, 0, 5, 20, SpaceId(3));
}

#[test]
fn f01_f02_f09_f10_release_atomicity_mutation_reset_lockout_and_timeless_seed() {
    let origin = WallClockSec::new(1_770_000_000);
    let mut root_sp = sp_t("root", None, 2, None);
    root_sp.page_locator.state_rel = Some("spaces/root.lmnkl".to_string());
    let mut conf_sp = make_space(
        "conf",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(2, true),
        None,
    );
    conf_sp.is_local_only = true;
    let bp = bp_only(vec![root_sp, conf_sp, sp_tl("tl", None)]);

    let fail_del_store = MemStateStore {
        fail_delete: true,
        ..Default::default()
    };
    let mut rt = mem_rt(&bp, fail_del_store, 8, DecayUnitSec::DISABLED, origin);
    let _ = lstep_h(
        &mut rt,
        (0, 4),
        &interior_input(0),
        0x1122_3344,
        origin,
        None,
    )
    .unwrap();
    assert!(
        rt.resident_state(SpaceId(0), TelemetryScope::PublicOnly)
            .is_some()
    );

    // F-01 (INV-11): failed backing-store delete preserves RAM residency and session lease epoch.
    let lease_before = rt.session_lease_epoch();
    let witness = rt
        .authorize_persistent_release(SpaceId(0))
        .expect("witness");
    assert!(matches!(
        rt.release_persistent(witness).unwrap_err(),
        RuntimeError::Pager(_)
    ));
    assert!(
        rt.resident_state(SpaceId(0), TelemetryScope::PublicOnly)
            .is_some()
    );
    assert_eq!(rt.session_lease_epoch(), lease_before);

    // F-10: fault-isolated Timeless rejects seed_timeless_pulse; reset + seed refreshes PublicRecallIndex.
    let fb = FrameBoundary::<ChildFrame, ParentFrame>::new();
    let latch = |r: &mut Runtime, src: u32, dst: u32| {
        fb.adapter_undefined_fault(r, make_fault_bound(0, true), SpaceId(src), SpaceId(dst))
    };
    let _ = latch(&mut rt, 2, 0).unwrap();
    let mut new_seed = BoundaryPulse::zeroed();
    new_seed.locality_sig = 0xAB_CD_EF_01;
    assert_eq!(
        rt.seed_timeless_pulse(SpaceId(2), new_seed).unwrap_err(),
        RuntimeError::SpaceFaultIsolated(SpaceId(2))
    );
    assert!(rt.reset_fault_isolation(SpaceId(2)));
    rt.seed_timeless_pulse(SpaceId(2), new_seed)
        .expect("seed after reset");
    let q = RecallQuery::by_locality_sig(0xAB_CD_EF_01, 4, 8);
    assert!(
        rt.recall_public_dormant(q)
            .iter()
            .any(|e| e.space_id == SpaceId(2))
    );

    // F-09: lock_broadcast_profile scrubs confined critical_fault_log & denies confined dst_space.
    let _ = latch(&mut rt, 1, 0).unwrap();
    assert!(
        rt.critical_fault_events()
            .iter()
            .any(|g| g.source_space == SpaceId(1))
    );
    let mut rt_lock = eph_rt(&bp, 8, DecayUnitSec::DISABLED, origin);
    let _ = latch(&mut rt_lock, 1, 0).unwrap();
    let _profile = rt_lock.lock_broadcast_profile();
    assert!(rt_lock.critical_fault_events().is_empty());
    assert_eq!(
        latch(&mut rt_lock, 0, 1).unwrap_err(),
        FrameBoundaryError::Runtime(RuntimeError::BroadcastLockoutActive(SpaceId(1)))
    );

    // F-02: commit_topology_mutation clears fault_isolated & critical_fault_log.
    let mut rt_mut = eph_rt(&bp, 8, DecayUnitSec::DISABLED, origin);
    let _ = latch(&mut rt_mut, 0, 2).unwrap();
    assert!(matches!(
        rt_mut.space_operational_status(SpaceId(0)),
        SpaceOperationalStatus::Suspended(_)
    ));
    let commit_cl = step_commit_clearance(PolicyTag::NONE).expect("real Lv.1 commit clearance");
    rt_mut
        .commit_topology_mutation(commit_cl, &bp, DecayUnitSec::DISABLED, None)
        .unwrap();
    assert_eq!(
        rt_mut.space_operational_status(SpaceId(0)),
        SpaceOperationalStatus::Active
    );
    assert!(rt_mut.critical_fault_events().is_empty());
}
