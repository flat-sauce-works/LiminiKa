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

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use liminika_core::TraceDeposit;
use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE, PORT_ROLE_TEMPORAL,
    PORT_ROLE_TIMELESS, PORT_ROLE_TOPOLOGY_VIEW, PhysicalBoundSpec, PortSpec, ResidualPolicy,
    SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_TIMELESS, step_kernel,
};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LogicalEpoch, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_UNTRUSTED_IN,
    PULSE_FLAG_CLOCK_DRIFT, PULSE_FLAG_NOMINAL_RETURN, PULSE_FLAG_TOPOLOGY_VIEW, PolicyTag,
    PortObservation, Q7_MAX, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame,
    TagClause, TemporalKind, TensionKind,
};
use liminika_runtime::{
    AbsenceClockMode, CrossBoundaryLinkBlueprint, DecayUnitSec, DormantSpaceState,
    ExecutorSlotHook, ExecutorSlotId, GraphBlueprint, GraphError, MapFilter, MonotonicWallClock,
    NoopStateStore, ObserverIndex, PageLocator, PersistenceMode, RUNTIME_BOUND_AXES, Runtime,
    SlotHookError, SpaceBlueprint, SpaceId, SpaceStateStore, StateLoadExpectation, StateStoreError,
    StateVerificationFailure, StaticTelemetrySource, StepRequest, TelemetryScope, TopologyGraph,
    WallClockSec, validate_archive_relative_path,
};

fn default_bounds() -> [PhysicalBoundSpec; RUNTIME_BOUND_AXES] {
    [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
    ]
}

fn default_residual() -> ResidualPolicy {
    ResidualPolicy::new(KernelMode::Strict, 2, 8, 0)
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
    SpaceBlueprint {
        name: name.to_string(),
        parents: parent
            .map(|p| {
                vec![liminika_runtime::ParentBinding {
                    parent: p,
                    port: parent_port,
                }]
            })
            .unwrap_or_default(),
        required_parent_mask: 0,
        role_flags: if temporal_kind == TemporalKind::Timeless {
            PORT_ROLE_TIMELESS
        } else if parent.is_none() {
            PORT_ROLE_ANCHOR
        } else {
            PORT_ROLE_SUBSPACE
        },
        temporal_kind,
        is_local_only: false,
        locality_sig_hint: 0x1122_3344,
        space_tag: 0,
        topology,
        bound_specs: default_bounds(),
        residual: default_residual(),
        page_locator: PageLocator {
            blueprint_rel: "test.lmnk".to_string(),
            state_rel: None,
        },
        executor_slot: None,
        absence_mode,
        root_domain: None,
    }
}

type StoredStateMap = BTreeMap<String, ([u8; 32], DormantSpaceState)>;

#[derive(Clone, Default)]
struct MemStateStore {
    files: Arc<Mutex<StoredStateMap>>,
}

fn lifecycle_binding(spec: liminika_runtime::SpaceBindingSpec<'_>) -> [u8; 32] {
    let mut acc = Vec::new();
    acc.extend_from_slice(spec.blueprint_scope.as_bytes());
    acc.push(0);
    acc.extend_from_slice(spec.space_name.as_bytes());
    acc.push(spec.domain.code());
    acc.push(u8::from(spec.is_local_only));
    let mut out = [0u8; 32];
    for i in 0..8usize {
        acc.push(i as u8);
        let c = liminika_core::compute_crc32_ieee(&acc);
        out[i * 4..(i + 1) * 4].copy_from_slice(&c.to_le_bytes());
    }
    out
}

impl SpaceStateStore for MemStateStore {
    fn mode(&self) -> PersistenceMode {
        PersistenceMode::Persistent
    }

    fn compute_space_binding(&self, spec: liminika_runtime::SpaceBindingSpec<'_>) -> [u8; 32] {
        lifecycle_binding(spec)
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
}

fn nominal_input(sig: u32) -> KernelInput {
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(0b01, 0b01, 0);
    input.observations[0].locality_sig = sig;
    input.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    input.observations[0].confidence_q7 = 100;
    input
}

fn exterior_problem_input(sig: u32) -> KernelInput {
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(0b11, 0b11, 0);
    input.observations[0].locality_sig = sig;
    input.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    input.observations[0].confidence_q7 = 100;
    input.observations[1].locality_sig = sig;
    input.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    input.observations[1].conflict_q7 = 64;
    input.observations[1].confidence_q7 = 96;
    input
}

#[test]
fn two_axis_clock_phase_counterexamples_and_ntp_rollback_3week_sleep() {
    let mut idx = ObserverIndex::new(8, 8);
    let morning = SpaceId(1);
    let evening = SpaceId(2);
    let burst_old = SpaceId(3);
    let steady = SpaceId(4);

    // 1. Same frequency (every 2 parent turns), strictly opposite phase -> co-activity == 0.
    for turn in [10u32, 12, 14, 16] {
        let _ = idx.record_step(morning, Some(LogicalEpoch::new(turn)));
    }
    for turn in [11u32, 13, 15, 17] {
        let _ = idx.record_step(evening, Some(LogicalEpoch::new(turn)));
    }
    let now_pe = LogicalEpoch::new(17);
    let (both, either) =
        idx.phase_coactivity(morning, evening, now_pe, TelemetryScope::LocalInclusive);
    assert_eq!(both, 0, "opposite-phase siblings must have 0 co-activity");
    assert_eq!(either, 8, "union must retain all 8 active turns");

    // 2. Past burst (turns 1..=4) vs active steady space (turns 40, 44, 48) -> clean separation
    //    without mutating the dormant burst header.
    for turn in 1..=4u32 {
        let _ = idx.record_step(burst_old, Some(LogicalEpoch::new(turn)));
    }
    let burst_header_before = *idx
        .header(burst_old, TelemetryScope::LocalInclusive)
        .unwrap();
    for turn in [40u32, 44, 48] {
        let _ = idx.record_step(steady, Some(LogicalEpoch::new(turn)));
    }
    assert_eq!(
        idx.effective_phase_window(
            burst_old,
            LogicalEpoch::new(48),
            TelemetryScope::LocalInclusive
        ),
        0
    );
    assert_eq!(
        *idx.header(burst_old, TelemetryScope::LocalInclusive)
            .unwrap(),
        burst_header_before,
        "effective_phase_window must never mutate dormant header"
    );
    assert_eq!(
        idx.effective_phase_window(
            steady,
            LogicalEpoch::new(48),
            TelemetryScope::LocalInclusive
        )
        .count_ones(),
        3
    );

    // 3. >= 35 physical seconds elapsing without parent cut turns must NOT exhaust phase window.
    let origin = WallClockSec::new(1_700_000_000);
    let mut phys = MonotonicWallClock::new(origin);
    let (ep1, d1) = phys.observe(origin.saturating_add_sec(45));
    assert_eq!(ep1, 45);
    assert_eq!(d1, 45);
    // Parent still at epoch 48 -> steady's phase window stays completely intact.
    assert_eq!(
        idx.effective_phase_window(
            steady,
            LogicalEpoch::new(48),
            TelemetryScope::LocalInclusive
        )
        .count_ones(),
        3
    );

    // 4. NTP rollback yields delta_physical_sec == 0 and preserves high_water.
    let (ep_rb, d_rb) = phys.observe(origin.saturating_sub_sec(500));
    assert_eq!(ep_rb, 45);
    assert_eq!(d_rb, 0);
    assert_eq!(phys.high_water(), origin.saturating_add_sec(45));

    // 5. 3-week sleep saturates absence decay (255 ticks) + fires ClockDrift while
    //    keeping RESTRICT_PINNED TraceBank slots completely untouched.
    let mut root = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
    );
    root.page_locator.state_rel = Some("local/root.lmnkl".to_string());
    let bp = GraphBlueprint {
        spaces: vec![root],
        cross_links: Vec::new(),
    };
    let store = MemStateStore::default();
    let mut rt = Runtime::new(
        &bp,
        Box::new(store.clone()),
        4,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("runtime");
    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);
    let mut b1 = StepBudget::new(4);
    let out1 = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &nominal_input(0x1122_3344),
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b1,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("step 1");
    assert_eq!(out1.absence_ticks, 0);
    assert_eq!(out1.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT, 0);

    // Flush, inject a pinned slot + unpinned slot into persisted state, and wake after 3 weeks.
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

    let three_weeks_later = origin.saturating_add_sec(21 * 86_400);
    let mut rt_reload = Runtime::new(&bp, Box::new(store), 4, DecayUnitSec::new(60), origin)
        .expect("reloaded runtime");
    let mut b2 = StepBudget::new(4);
    let out2 = rt_reload
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &nominal_input(0x1122_3344),
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b2,
                now_unix_sec: three_weeks_later,
            },
            None,
        )
        .expect("step after 3 weeks");
    assert_eq!(out2.absence_ticks, 255);
    assert_ne!(out2.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT, 0);
    assert_eq!(out2.tension.kind, TensionKind::ClockDrift);

    let st = rt_reload
        .resident_state(SpaceId(0), TelemetryScope::LocalInclusive)
        .unwrap();
    let pinned_still_intact = (0..16)
        .filter_map(|i| st.trace_bank.get(i))
        .any(|s| s.is_occupied() && s.id == 777 && s.trace.level_q7 == 90);
    let unpinned_decayed = !(0..16)
        .filter_map(|i| st.trace_bank.get(i))
        .any(|s| s.is_occupied() && s.id == 888);
    assert!(
        pinned_still_intact,
        "RESTRICT_PINNED slot must survive 3-week sleep"
    );
    assert!(unpinned_decayed, "unpinned slot must decay completely");
}

#[test]
fn flagless_freeze_unstepped_guard_and_ram_vs_store_reload_bit_exact_parity() {
    // 1. Cold birth at parent_epoch = 500 must NOT emit false ClockDrift.
    let mut idx = ObserverIndex::new(4, 4);
    for _ in 0..500 {
        let _ = idx.record_step(SpaceId(0), None);
    }
    assert_eq!(
        idx.local_epoch(SpaceId(0), TelemetryScope::LocalInclusive),
        LogicalEpoch::new(500)
    );
    assert_eq!(
        idx.parent_delta_preview(SpaceId(1), Some(LogicalEpoch::new(500))),
        0
    );
    let cold_delta = idx.record_step(SpaceId(1), Some(LogicalEpoch::new(500)));
    assert_eq!(cold_delta, 0);
    let hdr = idx
        .header(SpaceId(1), TelemetryScope::LocalInclusive)
        .unwrap();
    assert_eq!(hdr.local_epoch, LogicalEpoch::new(1));
    assert_eq!(hdr.last_seen_parent_epoch, LogicalEpoch::new(500));
    assert_eq!(hdr.phase_window_bits, 1);

    // 2. RAM LRU hit vs store reload bit-exact parity (eliminates LRU-resident absence-decay skip bug).
    let mut root = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(4, false),
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
    );
    root.page_locator.state_rel = Some("local/root.lmnkl".to_string());
    let mut child = make_space(
        "child",
        Some(0),
        1,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
    );
    child.page_locator.state_rel = Some("local/child.lmnkl".to_string());
    let bp = GraphBlueprint {
        spaces: vec![root, child],
        cross_links: Vec::new(),
    };

    let t0 = WallClockSec::new(1_700_000_000);
    let telemetry = StaticTelemetrySource::new([3_000, 3_000]);

    // Runtime A: large LRU (2) -> child stays resident in RAM.
    let mut rt_ram = Runtime::new(
        &bp,
        Box::new(MemStateStore::default()),
        4,
        DecayUnitSec::new(60),
        t0,
    )
    .expect("rt_ram");

    // Runtime B: LRU = 1 -> stepping root evicts child to store, forcing reload on next step.
    let mut rt_disk = Runtime::new(
        &bp,
        Box::new(MemStateStore::default()),
        1,
        DecayUnitSec::new(60),
        t0,
    )
    .expect("rt_disk");

    let run_seq = |rt: &mut Runtime| {
        let mut b1 = StepBudget::new(4);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(1),
                    base_input: &nominal_input(0x2233_4455),
                    query_sig: 0x2233_4455,
                    telemetry: &telemetry,
                    hop_budget: &mut b1,
                    now_unix_sec: t0,
                },
                None,
            )
            .unwrap();
        // Step root at t0 + 30 (evicts child in rt_disk with LRU=1; child stays in RAM in rt_ram).
        let mut b2 = StepBudget::new(4);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &nominal_input(0x9988_7766),
                    query_sig: 0x9988_7766,
                    telemetry: &telemetry,
                    hop_budget: &mut b2,
                    now_unix_sec: t0.saturating_add_sec(30),
                },
                None,
            )
            .unwrap();
        // Step child at t0 + 600 (10 decay ticks elapsed since t0!).
        let mut b3 = StepBudget::new(4);
        let out = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(1),
                    base_input: &nominal_input(0x2233_4455),
                    query_sig: 0x2233_4455,
                    telemetry: &telemetry,
                    hop_budget: &mut b3,
                    now_unix_sec: t0.saturating_add_sec(600),
                },
                None,
            )
            .unwrap();
        let state = rt
            .resident_state(SpaceId(1), TelemetryScope::LocalInclusive)
            .unwrap()
            .clone();
        let hdr = rt
            .whole_view(TelemetryScope::LocalInclusive)
            .space_epoch_header(SpaceId(1))
            .unwrap();
        (out, state, hdr)
    };

    let (out_ram, state_ram, hdr_ram) = run_seq(&mut rt_ram);
    let (out_disk, state_disk, hdr_disk) = run_seq(&mut rt_disk);

    assert_eq!(out_ram.evictions, 0);
    assert_eq!(out_disk.evictions, 1);
    assert_eq!(out_ram.absence_ticks, 10);
    assert_eq!(out_disk.absence_ticks, 10);
    assert_eq!(out_ram.pulse, out_disk.pulse);
    assert_eq!(hdr_ram, hdr_disk);
    assert_eq!(state_ram, state_disk);
}

#[test]
fn graph_rejects_depth2_physical_clock_timeless_decay_and_cross_link_egress_taint() {
    // 1. Depth >= 2 WallClockSec rejected fail-closed.
    let d0 = make_space(
        "d0",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(4, false),
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(3600))),
    );
    let d1 = make_space(
        "d1",
        Some(0),
        1,
        TemporalKind::Temporal,
        make_temporal_topo(4, false),
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(600))),
    );
    let bad_d2 = make_space(
        "d2_bad",
        Some(1),
        1,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
    );
    let err = TopologyGraph::from_blueprint(&GraphBlueprint {
        spaces: vec![d0.clone(), d1.clone(), bad_d2],
        cross_links: Vec::new(),
    })
    .unwrap_err();
    assert_eq!(
        err,
        GraphError::InvalidAbsenceClock {
            space_index: 2,
            depth: 2,
        }
    );

    // 2. Timeless space with non-zero ParentTurns rejected fail-closed.
    let bad_tl = make_space(
        "tl_bad",
        Some(0),
        2,
        TemporalKind::Timeless,
        make_timeless_topo(),
        Some(AbsenceClockMode::ParentTurns(4)),
    );
    let err_tl = TopologyGraph::from_blueprint(&GraphBlueprint {
        spaces: vec![d0.clone(), bad_tl],
        cross_links: Vec::new(),
    })
    .unwrap_err();
    assert_eq!(
        err_tl,
        GraphError::InvalidAbsenceClock {
            space_index: 1,
            depth: 1,
        }
    );

    // 3. CrossBoundaryLink carrying LOCAL_ONLY taint into an EGRESS_SINK lane is rejected statically.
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

    let mut secret_target = make_space(
        "secret_timeless",
        None,
        0,
        TemporalKind::Timeless,
        make_timeless_topo(),
        None,
    );
    secret_target.is_local_only = true;
    secret_target.topology.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        PORT_ROLE_TIMELESS,
    );

    let err_leak = TopologyGraph::from_blueprint(&GraphBlueprint {
        spaces: vec![observer, secret_target],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 0,
            local_port: 2,
            target: 1,
        }],
    })
    .unwrap_err();
    assert_eq!(
        err_leak,
        GraphError::IndirectEgressHazard {
            parent_index: 0,
            port: 2,
        }
    );

    // 4. O(K) MapFilter extraction exact match on a 3-level tree.
    let d2_ok = make_space(
        "d2_ok",
        Some(1),
        1,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::ParentTurns(4)),
    );
    let sibling = make_space(
        "sibling",
        Some(0),
        2,
        TemporalKind::Timeless,
        make_timeless_topo(),
        None,
    );
    let valid_bp = GraphBlueprint {
        spaces: vec![d0, d1, d2_ok, sibling],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 2,
            local_port: 1,
            target: 3,
        }],
    };
    let graph = TopologyGraph::from_blueprint(&valid_bp).expect("valid graph");
    assert_eq!(graph.node(SpaceId(2)).unwrap().subtree_root, SpaceId(1));
    assert_eq!(graph.node(SpaceId(2)).unwrap().depth, 2);
    let rt_filter = Runtime::new(
        &valid_bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_700_000_000),
    )
    .expect("filter runtime");
    let view_filter = rt_filter.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(
        view_filter.filter_spaces(MapFilter::Subtree(SpaceId(1))),
        vec![SpaceId(1), SpaceId(2)]
    );
    assert_eq!(
        view_filter.filter_spaces(MapFilter::BoundedSubtree {
            root: SpaceId(0),
            max_depth: 1,
        }),
        vec![SpaceId(0), SpaceId(1), SpaceId(3)]
    );
    assert_eq!(
        view_filter.filter_spaces(MapFilter::All),
        vec![SpaceId(0), SpaceId(1), SpaceId(2), SpaceId(3)]
    );
}

#[test]
fn runtime_nominal_skips_timeless_problem_reevaluates_once_and_drives_banks_and_whole_view() {
    // Layout:
    //   0: root (Temporal, depth 0)
    //   1: peer_a (Temporal, depth 1, observes timeless_ref on port 2, has topology_view on port 3)
    //   2: peer_b (Temporal, depth 1, has topology_view on port 3)
    //   3: timeless_ref (Timeless, depth 1, never stepped directly)
    let mut root = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(6, false),
        None,
    );
    root.space_tag = 10;

    let mut topo_a = make_temporal_topo(4, true);
    topo_a.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    topo_a.recompute_masks();
    topo_a.lanes[0] = LaneSpec::new(topo_a.valid_port_mask, 0b01, 64, LANE_FLAG_BYPASS_OK);

    let mut peer_a = make_space("peer_a", Some(0), 1, TemporalKind::Temporal, topo_a, None);
    peer_a.space_tag = 21;

    let topo_b = make_temporal_topo(4, true);
    let mut peer_b = make_space("peer_b", Some(0), 2, TemporalKind::Temporal, topo_b, None);
    peer_b.space_tag = 22;

    let mut tl_ref = make_space(
        "timeless_ref[inject]<script>;\"",
        Some(0),
        3,
        TemporalKind::Timeless,
        make_timeless_topo(),
        None,
    );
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
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("runtime");

    // Verify Timeless initial anchor pulse was seeded at construction with epoch 0.
    let anchor = *rt
        .whole_view(TelemetryScope::LocalInclusive)
        .space_pulse(SpaceId(3))
        .unwrap();
    assert_eq!(anchor.epoch_id, LogicalEpoch::ZERO);
    assert_eq!(anchor.locality_sig, 0x5566_7788);
    assert_ne!(
        anchor.pulse_flags & liminika_liminal::PULSE_FLAG_TIMELESS,
        0
    );

    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);

    // 1. Nominal turn on peer_a: Timeless CrossBoundaryLink must NOT fire, topology_view must NOT
    //    block nominal fast path, and TraceBank records the observation.
    let mut b1 = StepBudget::new(4);
    let nominal_out = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &nominal_input(0x1122_3344),
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b1,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("nominal turn");
    assert_ne!(nominal_out.pulse.pulse_flags & PULSE_FLAG_NOMINAL_RETURN, 0);
    assert_eq!(nominal_out.timeless_links_consulted, 0);
    assert_eq!(nominal_out.pulse.epoch_id, LogicalEpoch::new(1));
    assert_eq!(nominal_out.pulse.space_tag, 21);
    assert!(nominal_out.trace_deposited);
    assert!(
        rt.resident_state(SpaceId(1), TelemetryScope::LocalInclusive)
            .unwrap()
            .trace_bank
            .active_count()
            >= 1
    );

    // 2. Problem turn (Exterior + Conflict) on peer_a: consults Timeless CrossBoundaryLink once,
    //    re-cuts cleanly from 20 B snapshot so local_epoch advances strictly +1 (1 -> 2, NOT 3!),
    //    and Timeless target's local_epoch stays strictly 0!
    let mut b2 = StepBudget::new(4);
    let prob_out = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &exterior_problem_input(0x5566_7788),
                query_sig: 0x5566_7788,
                telemetry: &telemetry,
                hop_budget: &mut b2,
                now_unix_sec: origin.saturating_add_sec(1),
            },
            None,
        )
        .expect("problem turn");
    assert_eq!(prob_out.timeless_links_consulted, 1);
    assert_eq!(
        prob_out.pulse.epoch_id,
        LogicalEpoch::new(2),
        "re-cut must roll back KernelState so local_epoch advances by strictly +1"
    );
    assert_eq!(
        rt.whole_view(TelemetryScope::LocalInclusive)
            .space_epoch_header(SpaceId(3))
            .unwrap()
            .local_epoch,
        LogicalEpoch::ZERO,
        "Timeless target local_epoch must never advance"
    );
    assert!(
        prob_out.tension.kind != TensionKind::None,
        "Timeless consultation against concrete Exterior must emit non-veto tension"
    );

    // 3. Self-exclusion & prior-epoch (t - 1) barrier on PORT_ROLE_TOPOLOGY_VIEW:
    //    - peer_a stepping nominally next turn does NOT see its own prior tension -> stays Nominal!
    let mut b3 = StepBudget::new(4);
    let self_nominal = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &nominal_input(0x1122_3344),
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b3,
                now_unix_sec: origin.saturating_add_sec(2),
            },
            None,
        )
        .expect("peer_a self-excluded nominal");
    assert_ne!(
        self_nominal.pulse.pulse_flags & PULSE_FLAG_NOMINAL_RETURN,
        0,
        "peer_a must exclude its own prior tension and remain nominal"
    );

    // Re-trigger tension on peer_a so turn t latches peer_a tension, then step peer_b on t + 1.
    let mut b4 = StepBudget::new(4);
    let _ = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &exterior_problem_input(0x5566_7788),
                query_sig: 0x5566_7788,
                telemetry: &telemetry,
                hop_budget: &mut b4,
                now_unix_sec: origin.saturating_add_sec(3),
            },
            None,
        )
        .unwrap();

    // peer_b reads t - 1 latch containing peer_a's tension -> PULSE_FLAG_TOPOLOGY_VIEW fires!
    let mut b5 = StepBudget::new(4);
    let peer_b_out = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(2),
                base_input: &nominal_input(0x9999_AAAA),
                query_sig: 0x9999_AAAA,
                telemetry: &telemetry,
                hop_budget: &mut b5,
                now_unix_sec: origin.saturating_add_sec(4),
            },
            None,
        )
        .expect("peer_b observes prior-epoch peer tension");
    assert_ne!(
        peer_b_out.pulse.pulse_flags & PULSE_FLAG_TOPOLOGY_VIEW,
        0,
        "peer_b must receive peer_a's t - 1 tension via PORT_ROLE_TOPOLOGY_VIEW"
    );

    // 4. Mode 1 & Mode 2 Mermaid outputs escape malicious characters, separate Temporal vs
    //    Timeless, draw solid ownership arrows and dashed cross-links, and show live badges.
    let local_view = rt.whole_view(TelemetryScope::LocalInclusive);
    let m1 = local_view.render_static_mermaid(MapFilter::All);
    let m2 = local_view.render_live_mermaid(MapFilter::All);
    for mmd in [&m1, &m2] {
        assert!(mmd.starts_with("flowchart TD\n"));
        assert!(mmd.contains("subgraph Temporal"));
        assert!(mmd.contains("subgraph Timeless"));
        assert!(mmd.contains("-->"));
        assert!(mmd.contains("-.->"));
        assert!(!mmd.contains("<script>"));
        assert!(mmd.contains("&lt;script&gt;"));
    }
    assert!(m2.contains("TIMELESS"));
    assert!(m2.contains("ACTIVE") || m2.contains("FROZEN"));

    // 5. Affine Clearance<Commit, JunctionMatchInfo> mutation consumes the witness by value.
    let step_commit = |tag_b: PolicyTag| {
        let mut topo = SpaceTopology::empty();
        topo.port_count = 2;
        topo.lane_count = 1;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(tag_b, 0, 0);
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
        step_kernel(&topo, &policy, &mut state, &input).take_commit_clearance()
    };
    let commit_clearance = step_commit(PolicyTag::NONE).unwrap();

    // Untrusted clearance cannot commit (verified via compile/runtime policy): move commit witness.
    let next_bp = GraphBlueprint {
        spaces: vec![
            make_space(
                "root_v2",
                None,
                0,
                TemporalKind::Temporal,
                make_temporal_topo(2, false),
                None,
            ),
            make_space(
                "tl_v2",
                Some(0),
                1,
                TemporalKind::Timeless,
                make_timeless_topo(),
                None,
            ),
        ],
        cross_links: Vec::new(),
    };
    rt.commit_topology_mutation(commit_clearance, &next_bp, DecayUnitSec::DISABLED, None)
        .expect("valid commit clearance must mutate graph");
    assert_eq!(rt.graph().len(), 2);
    assert_eq!(rt.graph().name(SpaceId(0)), Some("root_v2"));
    // Verify untrusted/ephemeral junction cannot mint commit clearance in the first place.
    assert!(step_commit(PolicyTag::new(POLICY_TAG_UNTRUSTED_IN)).is_none());
}

#[derive(Default)]
struct CountingSlotHook {
    activations: usize,
    evictions: usize,
}

impl ExecutorSlotHook for CountingSlotHook {
    fn on_slot_activated(
        &mut self,
        _space_id: SpaceId,
        _slot: ExecutorSlotId,
    ) -> Result<(), SlotHookError> {
        self.activations += 1;
        Ok(())
    }

    fn on_slot_evicted(&mut self, _space_id: SpaceId, _slot: ExecutorSlotId) {
        self.evictions += 1;
    }
}

#[test]
fn rollback_reevaluate_invokes_hook_once_and_clock_drift_syncs_pulse_tension_port_mask() {
    let mut root_sp = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(3, false),
        Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
    );
    root_sp.executor_slot = Some(ExecutorSlotId(7));
    let ethics_sp = make_space(
        "timeless_ethics",
        None,
        0,
        TemporalKind::Timeless,
        make_timeless_topo(),
        None,
    );
    let bp = GraphBlueprint {
        spaces: vec![root_sp, ethics_sp],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 0,
            local_port: 2,
            target: 1,
        }],
    };
    let origin = WallClockSec::new(1_700_000_000);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("runtime");
    let telemetry = StaticTelemetrySource::new([1_000, 1_000]);
    let mut hook = CountingSlotHook::default();

    // Turn 1: unstepped nominal step establishes logical_epoch == 1.
    let mut nominal = KernelInput::empty();
    nominal.scope = ScopeFrame::new(0b01, 0b01, 0);
    nominal.observations[0].locality_sig = 0x1122_3344;
    nominal.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    nominal.observations[0].confidence_q7 = 100;
    let mut b1 = StepBudget::new(4);
    let out1 = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &nominal,
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b1,
                now_unix_sec: origin,
            },
            Some(&mut hook),
        )
        .expect("turn 1");
    assert_eq!(out1.pulse.epoch_id, LogicalEpoch::new(1));
    assert_eq!(hook.activations, 1);

    // Turn 2: long physical absence triggers wall_clock_drift + on-demand Timeless rollback re-cut.
    // Hook activation must happen strictly once for turn 2 (total == 2), local_epoch must advance
    // strictly once (== 2), and pulse.tension_port_mask must match tension.port_mask.
    let after_long_gap = origin.saturating_add_sec(60 * 300);
    let mut b2 = StepBudget::new(4);
    let out2 = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &nominal,
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b2,
                now_unix_sec: after_long_gap,
            },
            Some(&mut hook),
        )
        .expect("turn 2 drift + rollback");
    assert_eq!(out2.timeless_links_consulted, 1);
    assert_eq!(out2.pulse.epoch_id, LogicalEpoch::new(2));
    assert_eq!(
        hook.activations, 2,
        "rollback re-cut must never double-invoke ExecutorSlotHook::on_slot_activated"
    );
    assert_eq!(out2.absence_ticks, 255);
    assert_ne!(out2.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT, 0);
    assert_eq!(
        out2.pulse.tension_port_mask, out2.tension.port_mask,
        "BoundaryPulse::tension_port_mask must remain synchronized with CrossKindTension::port_mask"
    );
    assert_ne!(out2.pulse.tension_port_mask, 0);
}

#[test]
fn map_telemetry_index_resets_subtree_peaks_on_clear_and_updates_longest_frozen_on_resume() {
    use liminika_liminal::{BoundaryPulse, PolicyTag, TENSION_KIND_TEMPORAL_TIMELESS};
    use liminika_runtime::{
        MapTelemetryIndex, PulseVisibility, TelemetryPulseUpdate, TelemetryScope,
    };

    let mut idx = MapTelemetryIndex::new(4);
    let root = SpaceId(0);
    let child_a = SpaceId(1);
    let child_b = SpaceId(2);

    // 1. child_a spikes tension=80, spread=40 and wakes after parent_delta=20.
    let mut p_a = BoundaryPulse::zeroed();
    p_a.epoch_id = LogicalEpoch::new(1);
    p_a.tension_q7 = 80;
    p_a.tension_kind = TENSION_KIND_TEMPORAL_TIMELESS;
    p_a.parent_delta_epochs = 20;
    idx.record_pulse(TelemetryPulseUpdate {
        space_id: child_a,
        subtree_root: root,
        temporal_kind: TemporalKind::Temporal,
        pulse: &p_a,
        macro_spread_q7: 40,
        visibility: PulseVisibility::Public,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
    });

    // 2. child_b spikes lower tension=30, spread=10 and wakes after parent_delta=10.
    let mut p_b = BoundaryPulse::zeroed();
    p_b.epoch_id = LogicalEpoch::new(1);
    p_b.tension_q7 = 30;
    p_b.tension_kind = TENSION_KIND_TEMPORAL_TIMELESS;
    p_b.parent_delta_epochs = 10;
    idx.record_pulse(TelemetryPulseUpdate {
        space_id: child_b,
        subtree_root: root,
        temporal_kind: TemporalKind::Temporal,
        pulse: &p_b,
        macro_spread_q7: 10,
        visibility: PulseVisibility::Public,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
    });

    let snap1 = idx.live_snapshot(TelemetryScope::PublicOnly);
    assert_eq!(snap1.longest_frozen_space, Some(child_a));
    assert_eq!(snap1.longest_frozen_delta, 20);
    assert_eq!(snap1.active_subtrees()[0].tension_count, 2);
    assert_eq!(snap1.active_subtrees()[0].max_tension_q7, 80);
    assert_eq!(snap1.active_subtrees()[0].max_spread_q7, 40);

    // 3. child_a clears tension & resumes stepping (parent_delta=1): peaks drop to child_b's values.
    let mut p_a_nominal = BoundaryPulse::zeroed();
    p_a_nominal.epoch_id = LogicalEpoch::new(2);
    p_a_nominal.parent_delta_epochs = 1;
    idx.record_pulse(TelemetryPulseUpdate {
        space_id: child_a,
        subtree_root: root,
        temporal_kind: TemporalKind::Temporal,
        pulse: &p_a_nominal,
        macro_spread_q7: 0,
        visibility: PulseVisibility::Public,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
    });

    let snap2 = idx.live_snapshot(TelemetryScope::PublicOnly);
    assert_eq!(snap2.longest_frozen_space, Some(child_b));
    assert_eq!(snap2.longest_frozen_delta, 10);
    assert_eq!(snap2.active_subtrees()[0].tension_count, 1);
    assert_eq!(snap2.active_subtrees()[0].max_tension_q7, 30);
    assert_eq!(snap2.active_subtrees()[0].max_spread_q7, 10);

    // 4. Both spaces clear tension & parent_delta=0: peaks and longest_frozen reset cleanly to 0/None.
    let mut p_zero = BoundaryPulse::zeroed();
    p_zero.epoch_id = LogicalEpoch::new(3);
    p_zero.parent_delta_epochs = 0;
    idx.record_pulse(TelemetryPulseUpdate {
        space_id: child_a,
        subtree_root: root,
        temporal_kind: TemporalKind::Temporal,
        pulse: &p_zero,
        macro_spread_q7: 0,
        visibility: PulseVisibility::Public,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
    });
    idx.record_pulse(TelemetryPulseUpdate {
        space_id: child_b,
        subtree_root: root,
        temporal_kind: TemporalKind::Temporal,
        pulse: &p_zero,
        macro_spread_q7: 0,
        visibility: PulseVisibility::Public,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
    });

    let snap3 = idx.live_snapshot(TelemetryScope::PublicOnly);
    assert_eq!(snap3.longest_frozen_space, None);
    assert_eq!(snap3.longest_frozen_delta, 0);
    assert_eq!(snap3.active_subtrees()[0].tension_count, 0);
    assert_eq!(snap3.active_subtrees()[0].max_tension_q7, 0);
    assert_eq!(snap3.active_subtrees()[0].max_spread_q7, 0);
}

#[test]
fn map_telemetry_index_handles_more_than_16_frozen_and_tense_spaces_across_subtrees() {
    use liminika_liminal::{BoundaryPulse, PolicyTag, TENSION_KIND_TEMPORAL_TIMELESS};
    use liminika_runtime::{
        MapTelemetryIndex, PulseVisibility, TelemetryPulseUpdate, TelemetryScope,
    };

    let mut idx = MapTelemetryIndex::new(32);
    let sub_a = SpaceId(0);
    let sub_b = SpaceId(1);

    // Populate 20 spaces (0..10 in sub_a, 10..20 in sub_b) with tension and frozen_delta.
    for i in 0..20u32 {
        let sid = SpaceId(i + 2);
        let sub = if i < 10 { sub_a } else { sub_b };
        let mut p = BoundaryPulse::zeroed();
        p.epoch_id = LogicalEpoch::new(1);
        p.tension_q7 = 10 + (i as u8) * 2;
        p.tension_kind = TENSION_KIND_TEMPORAL_TIMELESS;
        p.parent_delta_epochs = 5 + i * 2;
        idx.record_pulse(TelemetryPulseUpdate {
            space_id: sid,
            subtree_root: sub,
            temporal_kind: TemporalKind::Temporal,
            pulse: &p,
            macro_spread_q7: 5 + (i as u8),
            visibility: PulseVisibility::Public,
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
        });
    }
    idx.commit_epoch(LogicalEpoch::new(1));

    // Self-exclusion on longest frozen peer (SpaceId(21), delta=43) falls back to runner-up (41).
    let view_from_top =
        idx.project_topology_view_observation(SpaceId(21), TelemetryScope::PublicOnly);
    assert_eq!(view_from_top.pressure_q15, 41u16 * 512);

    // Clear the top 16 spaces (indices 4..20 -> SpaceId(6..22)): spaces 0..4 (SpaceId(2..6)) remain.
    let mut nominal = BoundaryPulse::zeroed();
    nominal.epoch_id = LogicalEpoch::new(2);
    for i in 4..20u32 {
        let sid = SpaceId(i + 2);
        let sub = if i < 10 { sub_a } else { sub_b };
        idx.record_pulse(TelemetryPulseUpdate {
            space_id: sid,
            subtree_root: sub,
            temporal_kind: TemporalKind::Temporal,
            pulse: &nominal,
            macro_spread_q7: 0,
            visibility: PulseVisibility::Public,
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
        });
    }

    let snap = idx.live_snapshot(TelemetryScope::PublicOnly);
    // SpaceId(5) (i=3) has frozen_delta = 5 + 3*2 = 11 and tension = 16, spread = 8.
    assert_eq!(snap.longest_frozen_space, Some(SpaceId(5)));
    assert_eq!(snap.longest_frozen_delta, 11);
    assert_eq!(snap.active_tension_count, 4);
    assert_eq!(snap.active_tensions()[0].space_id, SpaceId(5));
    assert_eq!(snap.active_tensions()[0].tension_q7, 16);

    let sub_a_sum = snap
        .active_subtrees()
        .iter()
        .find(|s| s.subtree_root == sub_a)
        .expect("sub_a summary");
    assert_eq!(sub_a_sum.tension_count, 4);
    assert_eq!(sub_a_sum.max_tension_q7, 16);
    assert_eq!(sub_a_sum.max_spread_q7, 8);
}

#[test]
fn runtime_broker_evicts_long_idle_high_epoch_space_before_recent_low_epoch_space() {
    use liminika_runtime::{
        AxisId, AxisReading, BrokerAction, BrokerClient, BrokerPolicy, ClientId, HoldTicks,
        OffloadTier, ReclaimResult,
    };

    struct SimpleClient {
        id: ClientId,
        space: SpaceId,
        slots: usize,
    }

    impl BrokerClient for SimpleClient {
        fn client_id(&self) -> ClientId {
            self.id
        }
        fn space_id(&self) -> SpaceId {
            self.space
        }
        fn axis_mask(&self) -> u8 {
            1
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
        fn reclaim_one(
            &mut self,
            _axis: AxisId,
            _recency: liminika_runtime::BrokerRecencyView<'_>,
        ) -> ReclaimResult {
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

    let root = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(3, false),
        None,
    );
    let mut s_idle = make_space(
        "idle",
        Some(0),
        1,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        None,
    );
    s_idle.locality_sig_hint = 0xAA_00_00_00;
    let mut s_fresh = make_space(
        "fresh",
        Some(0),
        2,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        None,
    );
    s_fresh.locality_sig_hint = 0xBB_00_00_00;
    let bp = GraphBlueprint {
        spaces: vec![root, s_idle, s_fresh],
        cross_links: Vec::new(),
    };
    let policy = BrokerPolicy {
        pressure_enter_headroom_q7: 40,
        pressure_exit_headroom_q7: 80,
        evict_hold: HoldTicks::new(1),
        suspend_hold: HoldTicks::new(2),
        restore_hold: HoldTicks::new(1),
    };
    let origin = WallClockSec::new(1_700_000_000);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .unwrap()
    .with_broker_policy(policy)
    .unwrap();
    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);

    // Step s_idle 100 times (local_epoch=100, last_active_macro_epoch=100).
    for _ in 0..100 {
        let mut b = StepBudget::new(2);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(1),
                    base_input: &nominal_input(0x11_22_33_44),
                    query_sig: 0x11_22_33_44,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin,
                },
                None,
            )
            .unwrap();
    }
    // Advance root 99 turns without touching s_idle (macro_epoch -> 199).
    for _ in 0..99 {
        let mut b = StepBudget::new(2);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &nominal_input(0x55_66_77_88),
                    query_sig: 0x55_66_77_88,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin,
                },
                None,
            )
            .unwrap();
    }
    // Step s_fresh once at macro_epoch = 200 (local_epoch = 1, last_active_macro_epoch = 200).
    let mut b = StepBudget::new(2);
    let _ = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(2),
                base_input: &nominal_input(0x99_AA_BB_CC),
                query_sig: 0x99_AA_BB_CC,
                telemetry: &telemetry,
                hop_budget: &mut b,
                now_unix_sec: origin,
            },
            None,
        )
        .unwrap();

    let view = rt.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(view.effective_macro_epoch(), LogicalEpoch::new(200));
    assert_eq!(
        view.space_epoch_header(SpaceId(1)).unwrap().local_epoch,
        LogicalEpoch::new(100)
    );
    assert_eq!(
        view.space_epoch_header(SpaceId(2)).unwrap().local_epoch,
        LogicalEpoch::new(1)
    );

    let mut domains = [
        SimpleClient {
            id: ClientId(1),
            space: SpaceId(1),
            slots: 1,
        },
        SimpleClient {
            id: ClientId(2),
            space: SpaceId(2),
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
        BrokerAction::EvictedElasticSlot {
            axis,
            client_id: ClientId(1),
            reason,
        } if axis == AxisId::new(0).unwrap() && reason.is_ceiling_or_fault()
    ));
}

#[test]
fn signal_propagation_matrix_axis0_axis1_secret_timeless_egress_and_forbid_tags() {
    use liminika_core::{TraceBank, TraceDeposit};
    use liminika_kernel::{
        FULL_SIG_MASK, LANE_FLAG_EGRESS_PATH, PORT_ROLE_TIMELESS, TOPOLOGY_FLAG_TIMELESS,
    };
    use liminika_liminal::{
        POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PULSE_FLAG_BOUND_CEILING,
        PULSE_FLAG_POLICY_VETO, PULSE_FLAG_TIMELESS, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
    };
    use liminika_runtime::{
        AxisId, AxisReading, AxisTelemetrySource, BrokerActionPhase, BrokerClient, BrokerPolicy,
        BrokerRecencyView, ClientId, HoldTicks, OffloadTier, ReclaimResult,
    };

    struct FixedTelemetry([u16; 2], [bool; 2]);
    impl AxisTelemetrySource for FixedTelemetry {
        fn sample_q15(&self) -> [u16; 2] {
            self.0
        }
        fn faults(&self) -> [bool; 2] {
            self.1
        }
    }

    // 1. Axis 0 (ceiling 24_000) vs Axis 1 (ceiling 20_000) standalone BOUND_FLAG_CEILING propagation:
    //    Neither axis may be masked by the other across Runtime -> step_kernel -> WholeView.
    let origin = WallClockSec::new(1_700_050_000);
    let mut sp_axis = make_space(
        "axis_probe",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        None,
    );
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

    let bp = GraphBlueprint {
        spaces: vec![sp_axis, sp_timeless, sp_egress],
        cross_links: Vec::new(),
    };
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .unwrap()
    .with_broker_policy(BrokerPolicy {
        pressure_enter_headroom_q7: 40,
        pressure_exit_headroom_q7: 80,
        evict_hold: HoldTicks::new(1),
        suspend_hold: HoldTicks::new(2),
        restore_hold: HoldTicks::new(1),
    })
    .unwrap();

    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::new(0b01, 0b01, 0);
    inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[0].confidence_q7 = 100;

    // Axis 1 alone breaches 20_000 (21_500 <= Axis 0's 24_000): MUST set PULSE_FLAG_BOUND_CEILING!
    let mut b1 = StepBudget::new(4);
    let out_a1 = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &inp,
                query_sig: 0x1122_3344,
                telemetry: &FixedTelemetry([8_000, 21_500], [false, false]),
                hop_budget: &mut b1,
                now_unix_sec: origin.saturating_add_sec(1),
            },
            None,
        )
        .unwrap();
    assert_ne!(
        out_a1.pulse.pulse_flags & PULSE_FLAG_BOUND_CEILING,
        0,
        "Axis 1 standalone BOUND_FLAG_CEILING must reach BoundaryPulse"
    );
    assert!(out_a1.pulse.headroom_q7 < 128);
    assert_ne!(
        rt.public_whole_view()
            .space_pulse(SpaceId(0))
            .unwrap()
            .pulse_flags
            & PULSE_FLAG_BOUND_CEILING,
        0
    );

    // Axis 0 alone breaches 24_000 (26_000, Axis 1 nominal at 6_000): MUST set PULSE_FLAG_BOUND_CEILING!
    let mut b0 = StepBudget::new(4);
    let out_a0 = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &inp,
                query_sig: 0x1122_3344,
                telemetry: &FixedTelemetry([26_000, 6_000], [false, false]),
                hop_budget: &mut b0,
                now_unix_sec: origin.saturating_add_sec(2),
            },
            None,
        )
        .unwrap();
    assert_ne!(
        out_a0.pulse.pulse_flags & PULSE_FLAG_BOUND_CEILING,
        0,
        "Axis 0 standalone BOUND_FLAG_CEILING must reach BoundaryPulse"
    );

    // Timeless space freezes epoch even under load spike and emits PULSE_FLAG_TIMELESS.
    let mut b_tl = StepBudget::new(4);
    let out_tl = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &inp,
                query_sig: 0x1122_3344,
                telemetry: &FixedTelemetry([30_000, 30_000], [false, false]),
                hop_budget: &mut b_tl,
                now_unix_sec: origin.saturating_add_sec(3),
            },
            None,
        )
        .unwrap();
    assert_eq!(out_tl.pulse.epoch_id, LogicalEpoch::ZERO);
    assert_ne!(out_tl.pulse.pulse_flags & PULSE_FLAG_TIMELESS, 0);

    // Secret + egress_blocked propagates to LocalInclusive view while PublicOnly redacts it.
    let mut eg_in = KernelInput::empty();
    eg_in.scope = ScopeFrame::new(0b01, 0b01, 0b10);
    eg_in.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    eg_in.observations[0].confidence_q7 = 100;
    eg_in.observations[1].lacuna_code = LACUNA_CODE_INTERIOR;
    eg_in.observations[1].confidence_q7 = 100;
    let mut b_eg = StepBudget::new(4);
    let out_eg = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(2),
                base_input: &eg_in,
                query_sig: 0x5566_7788,
                telemetry: &FixedTelemetry([4_000, 4_000], [false, false]),
                hop_budget: &mut b_eg,
                now_unix_sec: origin.saturating_add_sec(4),
            },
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

    // TraceBank forbid_tags blocks SECRET recall while allowing clean peer recall.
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
    let rec = tb
        .recall_and_consume(
            0xAA_BB_CC_DD,
            FULL_SIG_MASK,
            1,
            10,
            POLICY_TAG_SECRET,
            RESTRICT_LOCAL_ONLY,
        )
        .unwrap();
    assert_eq!(rec.id, 2);

    // BrokerActionReason propagates Axis 1 wall attribution ahead of Axis 0 mild pressure.
    struct MatrixDom {
        id: ClientId,
        slots: usize,
    }
    impl BrokerClient for MatrixDom {
        fn client_id(&self) -> ClientId {
            self.id
        }
        fn space_id(&self) -> SpaceId {
            SpaceId(0)
        }
        fn axis_mask(&self) -> u8 {
            0b11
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
    let axis0 = AxisId::new(0).unwrap();
    let axis1 = AxisId::new(1).unwrap();
    let mut doms = [MatrixDom {
        id: ClientId(9),
        slots: 1,
    }];
    let bdec = rt.arbitrate_resources(
        &[
            AxisReading::new(axis0, 32, false),
            AxisReading::new(axis1, 16, true),
        ],
        &mut doms,
    );
    assert_eq!(bdec.actions.len(), 1);
    assert_eq!(bdec.actions[0].axis(), axis1);
    assert!(bdec.actions[0].reason().is_ceiling_or_fault());
    assert_eq!(
        bdec.actions[0].reason().phase,
        BrokerActionPhase::UnfocusedElastic
    );
}

#[test]
fn consecutive_parent_child_unfold_has_zero_lag_and_restart_restores_unloaded_parent_clock() {
    use liminika_runtime::MapFilter;

    let origin = WallClockSec::new(1_700_000_000);
    let mut root = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(3, false),
        None,
    );
    root.page_locator.state_rel = Some("local/root.lmnkl".to_string());
    let mut mid = make_space(
        "mid",
        Some(0),
        1,
        TemporalKind::Temporal,
        make_temporal_topo(3, false),
        None,
    );
    mid.locality_sig_hint = 0x11_22_33_44;
    mid.page_locator.state_rel = Some("local/mid.lmnkl".to_string());
    let mut leaf = make_space(
        "leaf",
        Some(1),
        1,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::ParentTurns(1)),
    );
    leaf.locality_sig_hint = 0x11_22_33_44;
    leaf.page_locator.state_rel = Some("local/leaf.lmnkl".to_string());
    let bp = GraphBlueprint {
        spaces: vec![root, mid, leaf],
        cross_links: Vec::new(),
    };
    let store = MemStateStore::default();
    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);

    let mut rt = Runtime::new(
        &bp,
        Box::new(store.clone()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt");

    // Two consecutive unfolds of root -> mid -> leaf: live map must show ACTIVE (never FROZEN dt_p=1)
    // and consecutive active unfold must not apply spurious absence ticks.
    for _ in 0..2 {
        let mut b = StepBudget::new(8);
        let out = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &nominal_input(0x11_22_33_44),
                    query_sig: 0x11_22_33_44,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("unfold");
        assert_eq!(out.unfolded_children.len(), 2);
        let live_map = rt
            .whole_view(TelemetryScope::LocalInclusive)
            .render_live_mermaid(MapFilter::All);
        assert!(
            !live_map.contains("FROZEN"),
            "active unfolded children must not show spurious FROZEN lag:\n{live_map}"
        );
    }

    // Advance mid alone by 40 turns while leaf stays dormant, then flush all to store.
    for _ in 0..40 {
        let mut b = StepBudget::new(2);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(1),
                    base_input: &nominal_input(0x99_88_77_66),
                    query_sig: 0x99_88_77_66,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("mid step");
    }
    assert!(rt.flush_all().expect("flush") >= 2);

    // Cold restart with lru_capacity = 1: step leaf directly while mid is UNLOADED.
    // Runtime must peek mid's persisted epoch from store without evicting leaf,
    // applying ParentTurns absence decay and ClockDrift accurately.
    let mut rt_restart =
        Runtime::new(&bp, Box::new(store), 1, DecayUnitSec::DISABLED, origin).expect("restart");
    let mut b_leaf = StepBudget::new(4);
    let out_leaf = rt_restart
        .step_space(
            StepRequest {
                focus_id: SpaceId(2),
                base_input: &nominal_input(0x11_22_33_44),
                query_sig: 0x11_22_33_44,
                telemetry: &telemetry,
                hop_budget: &mut b_leaf,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("leaf post-restart");
    assert_eq!(out_leaf.absence_ticks, 40);
    assert_eq!(out_leaf.tension.kind, TensionKind::ClockDrift);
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
    use liminika_liminal::{
        POLICY_TAG_EGRESS_SINK, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_POLICY_VETO,
    };

    let origin = WallClockSec::new(1_700_000_000);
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
    let bp = GraphBlueprint {
        spaces: vec![space],
        cross_links: Vec::new(),
    };
    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        2,
        DecayUnitSec::new(10),
        origin,
    )
    .expect("rt");

    // Step 1: birth at origin.
    let mut b1 = StepBudget::new(4);
    let _ = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &nominal_input(0x11_22_33_44),
                query_sig: 0x11_22_33_44,
                telemetry: &telemetry,
                hop_budget: &mut b1,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("birth");

    // Step 2: huge wall-clock jump (+100_000s) + external_fault -> Fault must NOT get ClockDrift.
    let mut fault_in = nominal_input(0x11_22_33_44);
    fault_in.external_fault = true;
    let mut b2 = StepBudget::new(4);
    let out_fault = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &fault_in,
                query_sig: 0x11_22_33_44,
                telemetry: &telemetry,
                hop_budget: &mut b2,
                now_unix_sec: origin.saturating_add_sec(100_000),
            },
            None,
        )
        .expect("fault");
    assert!(out_fault.pulse.is_fault());
    assert_eq!(out_fault.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT, 0);
    assert_eq!(out_fault.tension.kind, TensionKind::None);

    // Step 3: huge jump (+200_000s) + TAINTED_EGRESS_TRIAD veto -> PolicyVeto must NOT get ClockDrift.
    let mut veto_in = KernelInput::empty();
    veto_in.scope = ScopeFrame::new(0b010, 0b111, 0b100);
    veto_in.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    veto_in.observations[0].confidence_q7 = 100;
    veto_in.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    veto_in.observations[1].confidence_q7 = 100;
    veto_in.observations[1].policy_tag = POLICY_TAG_UNTRUSTED_IN;
    veto_in.observations[2].lacuna_code = LACUNA_CODE_INTERIOR;
    veto_in.observations[2].confidence_q7 = 100;
    let mut b3 = StepBudget::new(4);
    let out_veto = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &veto_in,
                query_sig: 0x11_22_33_44,
                telemetry: &telemetry,
                hop_budget: &mut b3,
                now_unix_sec: origin.saturating_add_sec(300_000),
            },
            None,
        )
        .expect("veto");
    assert_ne!(out_veto.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO, 0);
    assert_eq!(out_veto.pulse.pulse_flags & PULSE_FLAG_CLOCK_DRIFT, 0);
    assert_eq!(out_veto.tension.kind, TensionKind::None);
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
    let mut tl = make_space(
        "canon",
        None,
        0,
        TemporalKind::Timeless,
        make_timeless_topo(),
        None,
    );
    tl.locality_sig_hint = 0xEE_FF_EE_FF;
    let cold_peer = make_space(
        "cold_peer",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        None,
    );

    let bp = GraphBlueprint {
        spaces: vec![root, tl, cold_peer],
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
    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt");

    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::new(1 << 1, (1 << 0) | (1 << 1), 0);
    inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[0].confidence_q7 = 127;
    inp.observations[0].locality_sig = 0xAA_BB_CC_DD;
    inp.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
    inp.observations[1].confidence_q7 = 24;
    inp.observations[1].conflict_q7 = 32;
    inp.observations[1].locality_sig = 0x12_34_56_78;

    let mut b = StepBudget::new(8);
    let out = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &inp,
                query_sig: 0x12_34_56_78,
                telemetry: &telemetry,
                hop_budget: &mut b,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("step");

    // Only the Timeless link was injected; the cold dormant Temporal peer was safely skipped.
    assert_eq!(out.timeless_links_consulted, 1);
    assert_eq!(out.pulse.locality_sig, 0x12_34_56_78);
    assert_ne!(out.tension.kind, TensionKind::UnobservedGap);
    let st = rt
        .resident_state(SpaceId(0), TelemetryScope::LocalInclusive)
        .expect("resident");
    let deposited_focal = (0..16)
        .filter_map(|i| st.trace_bank.get(i))
        .any(|s| s.is_occupied() && s.id == 0x12_34_56_78);
    assert!(
        deposited_focal,
        "TraceBank must deposit focal dynamic sig, not Timeless sig"
    );
}

#[test]
fn partial_sibling_failure_rolls_back_earlier_child_epochs_and_telemetry() {
    use liminika_runtime::{SlotHookError, SlotHookErrorKind};

    struct FailOnSlotHook {
        fail_slot: ExecutorSlotId,
    }
    impl ExecutorSlotHook for FailOnSlotHook {
        fn on_slot_activated(
            &mut self,
            space_id: SpaceId,
            slot: ExecutorSlotId,
        ) -> Result<(), SlotHookError> {
            if slot == self.fail_slot {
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

    let origin = WallClockSec::new(1_700_000_000);
    let mut root_sp = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(4, false),
        None,
    );
    root_sp.executor_slot = Some(ExecutorSlotId(1));

    let mut child_a = make_space(
        "child_a",
        Some(0),
        1,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::ParentTurns(1)),
    );
    child_a.locality_sig_hint = 0xAA_BB_CC_DD;
    child_a.executor_slot = Some(ExecutorSlotId(2));

    let mut child_b = make_space(
        "child_b",
        Some(0),
        2,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::ParentTurns(1)),
    );
    child_b.locality_sig_hint = 0xAA_BB_CC_DD;
    child_b.executor_slot = Some(ExecutorSlotId(3));

    let bp = GraphBlueprint {
        spaces: vec![root_sp, child_a, child_b],
        cross_links: Vec::new(),
    };
    let telemetry = StaticTelemetrySource::new([1_000, 1_000]);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("runtime");

    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::new(0b01, 0b01, 0);
    inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[0].confidence_q7 = 100;
    inp.observations[0].locality_sig = 0xAA_BB_CC_DD;

    // Turn 1 succeeds: root=1, child_a=1 (seen parent=1), child_b=1 (seen parent=1), macro=1.
    let mut b1 = StepBudget::new(8);
    let out1 = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &inp,
                query_sig: 0xAA_BB_CC_DD,
                telemetry: &telemetry,
                hop_budget: &mut b1,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("turn 1");
    assert_eq!(out1.unfolded_children.len(), 2);
    let view_before = rt.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(view_before.effective_macro_epoch(), LogicalEpoch::new(1));
    let a_hdr_before = view_before.space_epoch_header(SpaceId(1)).unwrap();
    let a_macro_before = view_before
        .space_last_active_macro_epoch(SpaceId(1))
        .unwrap();
    let a_step_before = view_before.space_step_count(SpaceId(1)).unwrap();
    let live_before = *view_before.live_telemetry();

    // Turn 2 fails when activating child_b (slot 3) AFTER child_a has already stepped.
    let mut fail_hook = FailOnSlotHook {
        fail_slot: ExecutorSlotId(3),
    };
    let mut b2 = StepBudget::new(8);
    let err = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &inp,
                query_sig: 0xAA_BB_CC_DD,
                telemetry: &telemetry,
                hop_budget: &mut b2,
                now_unix_sec: origin.saturating_add_sec(60),
            },
            Some(&mut fail_hook),
        )
        .expect_err("sibling failure must fail the turn");
    assert!(matches!(err, liminika_runtime::RuntimeError::Pager(_)));

    // Macro epoch, physical clock, child_a worldline/macro/dynamic state, and live telemetry
    // must all be rolled back cleanly to turn 1 state.
    let view_after = rt.whole_view(TelemetryScope::LocalInclusive);
    assert_eq!(view_after.effective_macro_epoch(), LogicalEpoch::new(1));
    assert_eq!(view_after.physical_clock().unwrap().high_water(), origin);
    assert_eq!(
        view_after.space_epoch_header(SpaceId(1)).unwrap(),
        a_hdr_before
    );
    assert_eq!(
        view_after
            .space_last_active_macro_epoch(SpaceId(1))
            .unwrap(),
        a_macro_before
    );
    assert_eq!(
        view_after.space_step_count(SpaceId(1)).unwrap(),
        a_step_before
    );
    assert_eq!(
        rt.resident_state(SpaceId(1), TelemetryScope::LocalInclusive)
            .unwrap()
            .meta
            .logical_epoch_id,
        LogicalEpoch::new(1)
    );
    assert_eq!(*view_after.live_telemetry(), live_before);
}

#[test]
fn preview_surviving_banks_hydrates_unloaded_parent_epoch_from_persisted_store() {
    let origin = WallClockSec::new(1_700_000_000);
    let mut root_sp = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        None,
    );
    root_sp.page_locator.state_rel = Some("root.lmnkl".to_string());

    let mut child_sp = make_space(
        "child",
        Some(0),
        1,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::ParentTurns(1)),
    );
    child_sp.page_locator.state_rel = Some("child.lmnkl".to_string());
    child_sp.locality_sig_hint = 0x11_22_33_44;

    let bp = GraphBlueprint {
        spaces: vec![root_sp, child_sp],
        cross_links: Vec::new(),
    };
    let telemetry = StaticTelemetrySource::new([1_000, 1_000]);
    let shared_store = MemStateStore::default();

    // Session 1: step child once at parent=1, then advance parent alone 40 more turns so child's
    // TraceBank will fully decay on next ParentTurns wake, then flush.
    {
        let mut rt = Runtime::new(
            &bp,
            Box::new(shared_store.clone()),
            4,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("rt1");
        let mut inp = KernelInput::empty();
        inp.scope = ScopeFrame::new(0b01, 0b01, 0);
        inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
        inp.observations[0].confidence_q7 = 100;
        inp.observations[0].locality_sig = 0x11_22_33_44;
        let mut b = StepBudget::new(8);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &inp,
                    query_sig: 0x11_22_33_44,
                    telemetry: &telemetry,
                    hop_budget: &mut b,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("initial unfold");
        // Advance parent alone with non-resonant sig so child stays at last_seen_parent=1.
        inp.observations[0].locality_sig = 0x99_88_77_66;
        for _ in 0..40 {
            let mut bp_step = StepBudget::new(8);
            let _ = rt
                .step_space(
                    StepRequest {
                        focus_id: SpaceId(0),
                        base_input: &inp,
                        query_sig: 0x99_88_77_66,
                        telemetry: &telemetry,
                        hop_budget: &mut bp_step,
                        now_unix_sec: origin,
                    },
                    None,
                )
                .expect("parent step");
        }
        let _ = rt.flush_all().expect("flush");
    }

    // Session 2 (cold restart): inject a single transient load error on `root.lmnkl` while loading
    // `child` into RAM. `child` becomes resident with its persisted pre-decay trace, while `root`
    // remains unloaded (`observer_index.local_epoch(root) == 0`). Once the transient error clears,
    // `preview_surviving_banks(child)` must peek persisted `root` (epoch 41) and report zero
    // surviving traces, matching `step_space` identically.
    struct FailRootOnceStore {
        inner: MemStateStore,
        fail_root: std::sync::atomic::AtomicBool,
    }
    impl SpaceStateStore for FailRootOnceStore {
        fn mode(&self) -> liminika_runtime::PersistenceMode {
            self.inner.mode()
        }
        fn compute_space_binding(&self, spec: liminika_runtime::SpaceBindingSpec<'_>) -> [u8; 32] {
            self.inner.compute_space_binding(spec)
        }
        fn load_state(
            &self,
            state_rel: &str,
            expect: StateLoadExpectation,
        ) -> Result<Option<liminika_runtime::DormantSpaceState>, liminika_runtime::StateStoreError>
        {
            if state_rel == "root.lmnkl"
                && self
                    .fail_root
                    .swap(false, std::sync::atomic::Ordering::SeqCst)
            {
                return Err(liminika_runtime::StateStoreError::Io(
                    std::io::ErrorKind::Interrupted,
                ));
            }
            self.inner.load_state(state_rel, expect)
        }
        fn save_state(
            &self,
            state_rel: &str,
            space_binding_blake3: [u8; 32],
            state: &liminika_runtime::DormantSpaceState,
        ) -> Result<(), liminika_runtime::StateStoreError> {
            self.inner
                .save_state(state_rel, space_binding_blake3, state)
        }
    }

    let mut rt2 = Runtime::new(
        &bp,
        Box::new(FailRootOnceStore {
            inner: shared_store,
            fail_root: std::sync::atomic::AtomicBool::new(true),
        }),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt2");
    let mut inp_child = KernelInput::empty();
    inp_child.scope = ScopeFrame::new(0b01, 0b01, 0);
    inp_child.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp_child.observations[0].confidence_q7 = 100;
    inp_child.observations[0].locality_sig = 0x11_22_33_44;

    let mut b_fail = StepBudget::new(8);
    let err = rt2
        .step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &inp_child,
                query_sig: 0x11_22_33_44,
                telemetry: &telemetry,
                hop_budget: &mut b_fail,
                now_unix_sec: origin,
            },
            None,
        )
        .expect_err("transient parent load failure must error");
    assert!(matches!(err, liminika_runtime::RuntimeError::Pager(_)));
    assert_eq!(
        rt2.whole_view(TelemetryScope::LocalInclusive)
            .space_epoch_header(SpaceId(0))
            .unwrap()
            .local_epoch,
        LogicalEpoch::ZERO,
        "parent must remain unloaded in ObserverIndex"
    );
    // Atomic CAS `Disabled` rollback must never leak `child` into RAM on parent load failure.
    assert!(
        rt2.resident_state(SpaceId(1), TelemetryScope::LocalInclusive)
            .is_none(),
        "aborted turn must not leak child into RAM residency"
    );

    let preview_tb = rt2
        .preview_surviving_banks(SpaceId(1), origin, TelemetryScope::LocalInclusive)
        .expect("cold persisted child preview");
    assert_eq!(
        preview_tb.active_count(),
        0,
        "preview_surviving_banks must peek persisted parent epoch (41) and fully decay stale trace"
    );
}

#[test]
fn map_telemetry_top_tensions_tie_break_matches_rebuild_on_full_ring_eviction() {
    use liminika_liminal::{BoundaryPulse, PolicyTag, TENSION_KIND_TEMPORAL_TIMELESS};
    use liminika_runtime::{
        MapTelemetryIndex, PulseVisibility, TELEMETRY_TOP_TENSION_CAP, TelemetryPulseUpdate,
        TelemetryScope,
    };

    let mut idx = MapTelemetryIndex::new(20);
    let root = SpaceId(0);

    // Fill all 16 slots with tension=40 for SpaceId(1..=16) in ascending order.
    for raw in 1..=(TELEMETRY_TOP_TENSION_CAP as u32) {
        let mut p = BoundaryPulse::zeroed();
        p.epoch_id = LogicalEpoch::new(1);
        p.tension_q7 = 40;
        p.tension_kind = TENSION_KIND_TEMPORAL_TIMELESS;
        idx.record_pulse(TelemetryPulseUpdate {
            space_id: SpaceId(raw),
            subtree_root: root,
            temporal_kind: TemporalKind::Temporal,
            pulse: &p,
            macro_spread_q7: 0,
            visibility: PulseVisibility::Public,
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
        });
    }

    // Insert SpaceId(17) with higher tension=80 -> must evict the highest tied SpaceId(16), NOT
    // the lowest SpaceId(1).
    let mut p_hi = BoundaryPulse::zeroed();
    p_hi.epoch_id = LogicalEpoch::new(1);
    p_hi.tension_q7 = 80;
    p_hi.tension_kind = TENSION_KIND_TEMPORAL_TIMELESS;
    idx.record_pulse(TelemetryPulseUpdate {
        space_id: SpaceId(17),
        subtree_root: root,
        temporal_kind: TemporalKind::Temporal,
        pulse: &p_hi,
        macro_spread_q7: 0,
        visibility: PulseVisibility::Public,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
    });

    let after_insert: Vec<SpaceId> = idx
        .live_snapshot(TelemetryScope::PublicOnly)
        .active_tensions()
        .iter()
        .map(|e| e.space_id)
        .collect();
    assert!(
        after_insert.contains(&SpaceId(1)),
        "lowest tied SpaceId(1) must survive full-ring eviction"
    );
    assert!(
        !after_insert.contains(&SpaceId(16)),
        "highest tied SpaceId(16) must be evicted first to match rebuild_top_tensions"
    );

    // Lower SpaceId(17) to 50 (still > 40) to trigger rebuild_top_tensions and verify 100% parity.
    p_hi.tension_q7 = 50;
    idx.record_pulse(TelemetryPulseUpdate {
        space_id: SpaceId(17),
        subtree_root: root,
        temporal_kind: TemporalKind::Temporal,
        pulse: &p_hi,
        macro_spread_q7: 0,
        visibility: PulseVisibility::Public,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
    });
    let after_rebuild: Vec<SpaceId> = idx
        .live_snapshot(TelemetryScope::PublicOnly)
        .active_tensions()
        .iter()
        .map(|e| e.space_id)
        .collect();
    assert_eq!(after_insert, after_rebuild);
}

#[test]
fn parent_upper_port_scope_bits_fail_closed_in_narrower_resonant_child_without_taint_bypass() {
    // Parent has 6 ports (`0..=5`); resonant Temporal child has 4 ports (`0..=3`, with egress on
    // port 3). Setting bit 4 in `base_input.scope` (carrying secret taint on port 4) must fail
    // closed inside the narrower child (`PULSE_FLAG_FAULT`, zero clearances) rather than silently
    // truncating upper-port taint.
    let parent_topo = make_temporal_topo(6, false);
    let child_topo = make_temporal_topo(4, false);

    let mut parent = make_space(
        "wide_parent",
        None,
        0,
        TemporalKind::Temporal,
        parent_topo,
        None,
    );
    parent.is_local_only = true;
    parent.locality_sig_hint = 0x1122_3344;
    let mut child = make_space(
        "narrow_child",
        Some(0),
        5,
        TemporalKind::Temporal,
        child_topo,
        None,
    );
    child.is_local_only = true;
    child.locality_sig_hint = 0x1122_3344;

    let bp = GraphBlueprint {
        spaces: vec![parent, child],
        cross_links: Vec::new(),
    };
    let origin = WallClockSec::new(1_700_000_000);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("runtime");

    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::new(0b00_0001, 0b01_0001, 0b00_1000);
    inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[0].confidence_q7 = 100;
    inp.observations[0].locality_sig = 0x1122_3344;
    inp.observations[4].lacuna_code = LACUNA_CODE_EXTERIOR;
    inp.observations[4].confidence_q7 = 100;
    inp.observations[4].policy_tag = liminika_liminal::POLICY_TAG_SECRET;
    inp.observations[4].restrict_mask = RESTRICT_NO_EGRESS;

    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);
    let mut budget = StepBudget::new(4);
    let out = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &inp,
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut budget,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("step domain");

    assert_eq!(out.unfolded_children.len(), 1);
    let child_out = &out.unfolded_children[0];
    assert!(
        child_out.child_pulse.is_fault(),
        "narrower resonant child must fail closed with PULSE_FLAG_FAULT when upper parent scope bits are set"
    );
    assert!(
        out.decision.action_clearance().is_none() && out.decision.commit_clearance().is_none(),
        "faulted child cascade + secret upper port must grant zero clearances"
    );
}

#[test]
fn tight_lru_mid_turn_sibling_failure_preserves_ephemeral_dormant_state_and_overlay_probe_clean() {
    use liminika_runtime::{SlotHookError, SlotHookErrorKind};

    struct FailSlot3 {
        armed: bool,
    }
    impl ExecutorSlotHook for FailSlot3 {
        fn on_slot_activated(
            &mut self,
            space_id: SpaceId,
            slot: ExecutorSlotId,
        ) -> Result<(), SlotHookError> {
            if self.armed && slot == ExecutorSlotId(3) {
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

    let origin = WallClockSec::new(1_770_000_000);
    let mut root_sp = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(4, false),
        None,
    );
    root_sp.executor_slot = Some(ExecutorSlotId(1));

    let mut child_a = make_space(
        "child_a",
        Some(0),
        1,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::ParentTurns(1)),
    );
    child_a.locality_sig_hint = 0xAA_BB_CC_DD;
    child_a.executor_slot = Some(ExecutorSlotId(2));

    let mut child_b = make_space(
        "child_b",
        Some(0),
        2,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::ParentTurns(1)),
    );
    child_b.locality_sig_hint = 0xAA_BB_CC_DD;
    child_b.executor_slot = Some(ExecutorSlotId(3));

    let bp = GraphBlueprint {
        spaces: vec![root_sp, child_a, child_b],
        cross_links: Vec::new(),
    };
    let telemetry = StaticTelemetrySource::new([1_000, 1_000]);
    // Tight LRU capacity = 2 with 3 active spaces (root + child_a + child_b) in Ephemeral mode.
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        2,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("runtime");

    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::new(0b01, 0b01, 0);
    inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[0].confidence_q7 = 100;
    inp.observations[0].locality_sig = 0xAA_BB_CC_DD;

    // Warm child_a directly so it has pre-turn resident Ephemeral DormantSpaceState at epoch 1.
    let mut b_warm = StepBudget::new(4);
    rt.step_space(
        StepRequest {
            focus_id: SpaceId(1),
            base_input: &inp,
            query_sig: 0xAA_BB_CC_DD,
            telemetry: &telemetry,
            hop_budget: &mut b_warm,
            now_unix_sec: origin,
        },
        None,
    )
    .expect("warm child_a");
    let pre_state = rt
        .resident_state(SpaceId(1), TelemetryScope::LocalInclusive)
        .expect("child_a resident before turn")
        .clone();
    assert_eq!(pre_state.kernel_state.epoch_id, LogicalEpoch::new(1));

    // Now step root with FailSlot3 armed: child_a succeeds, then child_b fails under tight LRU=2.
    let mut hook = FailSlot3 { armed: true };
    let mut b_fail = StepBudget::new(8);
    let err = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &inp,
                query_sig: 0xAA_BB_CC_DD,
                telemetry: &telemetry,
                hop_budget: &mut b_fail,
                now_unix_sec: WallClockSec::new(origin.raw() + 10),
            },
            Some(&mut hook),
        )
        .expect_err("sibling failure must roll back cleanly");
    assert!(matches!(err, liminika_runtime::RuntimeError::Pager(_)));

    // INV-11: child_a's pre-turn Ephemeral DormantSpaceState MUST still be resident & exact!
    // AND `*req.hop_budget` MUST be strictly restored to its pre-turn value (`8`) on rollback.
    assert_eq!(
        b_fail.remaining(),
        8,
        "INV-11: hop_budget must be restored on failed turn rollback"
    );
    let post_state = rt
        .resident_state(SpaceId(1), TelemetryScope::LocalInclusive)
        .expect("child_a pre-turn Ephemeral state must not be dropped on tight-LRU rollback");
    assert_eq!(
        post_state.kernel_state.epoch_id,
        pre_state.kernel_state.epoch_id
    );
    assert_eq!(post_state.meta.last_pulse, pre_state.meta.last_pulse);
}

#[test]
fn fault_isolated_blocks_unfolded_child_cross_link_and_overlays_preserving_inv09() {
    use liminika_liminal::{
        BoundaryPath, BoundaryPulse, CLEARANCE_CODE_NONE, LACUNA_CODE_UNDEFINED, Lacuna,
        PULSE_FLAG_FAULT, PathBound, pack_pulse_state,
    };
    use liminika_runtime::{
        ChildFrame, FrameBoundary, OverlayError, OverlaySpawnRequest, ParentFrame, RuntimeError,
    };

    let origin = WallClockSec::new(1_770_000_000);
    let root_sp = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(4, false),
        None,
    );
    let mut pub_child = make_space(
        "pub_child",
        Some(0),
        1,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::ParentTurns(1)),
    );
    pub_child.locality_sig_hint = 0xAA_BB_CC_DD;

    let mut confined_child = make_space(
        "confined_child",
        Some(0),
        2,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::ParentTurns(1)),
    );
    confined_child.is_local_only = true;
    confined_child.locality_sig_hint = 0xAA_BB_CC_DD;

    let tl_anchor = make_space(
        "tl_anchor",
        None,
        0,
        TemporalKind::Timeless,
        make_timeless_topo(),
        None,
    );

    let bp = GraphBlueprint {
        spaces: vec![root_sp, pub_child, confined_child, tl_anchor],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 0,
            target: 3,
            local_port: 3,
        }],
    };

    let telemetry = StaticTelemetrySource::new([1_000, 1_000]);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("runtime");

    let make_fault_bound = |space_raw: u16| {
        let mut p = BoundaryPulse::zeroed();
        p.epoch_id = LogicalEpoch::new(1);
        p.state_code = pack_pulse_state(LACUNA_CODE_UNDEFINED, CLEARANCE_CODE_NONE);
        p.pulse_flags = PULSE_FLAG_FAULT;
        let path = BoundaryPath::root()
            .push(space_raw, Lacuna::Undefined, 0b01)
            .expect("path");
        PathBound::new(path, p)
    };

    // 1. Fault-isolate `confined_child` (SpaceId(2)):
    //    - Overlay spawn on SpaceId(2) MUST fail closed with AnchorFaultIsolated.
    //    - Stepping portable `root` (SpaceId(0)) MUST still succeed with 0-bit INV-09
    //      non-interference because portable parent skips local_only children before fault check.
    let fb = FrameBoundary::<ChildFrame, ParentFrame>::new();
    fb.adapter_undefined_fault(&mut rt, make_fault_bound(2), SpaceId(2), SpaceId(0))
        .expect("latch fault on confined_child");

    let mut ov_req = OverlaySpawnRequest::for_local_space(SpaceId(2), 0x1122_3344);
    ov_req.min_strain_threshold = 0;
    assert_eq!(
        rt.spawn_ephemeral_overlay(ov_req).unwrap_err(),
        OverlayError::AnchorFaultIsolated(SpaceId(2))
    );

    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::new(0b01, 0b01, 0);
    inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[0].confidence_q7 = 100;
    inp.observations[0].locality_sig = 0xAA_BB_CC_DD;
    let mut budget_inv09 = StepBudget::new(8);
    let ok_pub = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &inp,
                query_sig: 0xAA_BB_CC_DD,
                telemetry: &telemetry,
                hop_budget: &mut budget_inv09,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("portable root must ignore fault-isolated local_only child (INV-09)");
    assert_eq!(ok_pub.unfolded_children.len(), 1);
    assert_eq!(ok_pub.unfolded_children[0].child_id, SpaceId(1));

    // Also prove active overlay step is blocked if anchor is fault-isolated after spawn.
    assert!(rt.reset_fault_isolation(SpaceId(2)));
    let handle = rt
        .spawn_ephemeral_overlay(ov_req)
        .expect("spawn overlay on recovered local_only anchor");
    fb.adapter_undefined_fault(&mut rt, make_fault_bound(2), SpaceId(2), SpaceId(0))
        .expect("re-latch fault on confined_child");
    assert_eq!(
        rt.step_ephemeral_overlay(handle, &inp, &telemetry)
            .unwrap_err(),
        OverlayError::AnchorFaultIsolated(SpaceId(2))
    );

    // 2. Fault-isolate unfolded portable child `pub_child` (SpaceId(1)):
    //    Stepping `root` MUST fail closed with SpaceFaultIsolated(SpaceId(1)) and restore budget.
    fb.adapter_undefined_fault(&mut rt, make_fault_bound(1), SpaceId(1), SpaceId(0))
        .expect("latch fault on pub_child");
    let mut budget_child = StepBudget::new(6);
    assert_eq!(
        rt.step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &inp,
                query_sig: 0xAA_BB_CC_DD,
                telemetry: &telemetry,
                hop_budget: &mut budget_child,
                now_unix_sec: WallClockSec::new(origin.raw() + 10),
            },
            None,
        )
        .unwrap_err(),
        RuntimeError::SpaceFaultIsolated(SpaceId(1))
    );
    assert_eq!(budget_child.remaining(), 6);
    assert!(rt.reset_fault_isolation(SpaceId(1)));

    // 3. Fault-isolate cross-link target `tl_anchor` (SpaceId(3)):
    //    Trigger a problem-triggered cross-link consultation on `root` (exterior alert) and verify
    //    it fails closed with SpaceFaultIsolated(SpaceId(3)) and restores hop_budget.
    fb.adapter_undefined_fault(&mut rt, make_fault_bound(3), SpaceId(3), SpaceId(0))
        .expect("latch fault on tl_anchor");
    let mut alert_inp = KernelInput::empty();
    alert_inp.scope = ScopeFrame::new(0b01, 0b01, 0);
    alert_inp.observations[0].lacuna_code = liminika_liminal::LACUNA_CODE_EXTERIOR;
    alert_inp.observations[0].confidence_q7 = 100;
    alert_inp.observations[0].conflict_q7 = 64;
    alert_inp.observations[0].locality_sig = 0x0000_0000;
    let mut budget_link = StepBudget::new(5);
    assert_eq!(
        rt.step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &alert_inp,
                query_sig: 0x0000_0000,
                telemetry: &telemetry,
                hop_budget: &mut budget_link,
                now_unix_sec: WallClockSec::new(origin.raw() + 20),
            },
            None,
        )
        .unwrap_err(),
        RuntimeError::SpaceFaultIsolated(SpaceId(3))
    );
    assert_eq!(budget_link.remaining(), 5);
}

#[test]
fn f01_f02_f09_f10_release_atomicity_mutation_reset_lockout_and_timeless_seed() {
    use liminika_kernel::{
        ContactLens, JunctionPolicy, KernelPolicy, KernelState, PhysicalBoundSpec, ResidualPolicy,
        step_kernel,
    };
    use liminika_liminal::{
        BoundaryPath, BoundaryPulse, CLEARANCE_CODE_OBSERVED, LACUNA_CODE_EXTERIOR,
        LACUNA_CODE_UNDEFINED, PULSE_FLAG_FAULT, PULSE_FLAG_OBSERVED, PathBound, PolicyTag,
        PortObservation, Q7_MAX, pack_pulse_state,
    };
    use liminika_runtime::{
        ChildFrame, DormantSpaceState, FrameBoundary, FrameBoundaryError, ParentFrame,
        PersistenceMode, RecallQuery, RuntimeError, SpaceBindingSpec, SpaceOperationalStatus,
        SpaceStateStore, StateLoadExpectation, StateStoreError,
    };

    struct FailDeleteStore;
    impl SpaceStateStore for FailDeleteStore {
        fn mode(&self) -> PersistenceMode {
            PersistenceMode::Persistent
        }
        fn compute_space_binding(&self, _spec: SpaceBindingSpec<'_>) -> [u8; 32] {
            [0x33; 32]
        }
        fn load_state(
            &self,
            _rel_path: &str,
            _expect: StateLoadExpectation,
        ) -> Result<Option<DormantSpaceState>, StateStoreError> {
            Ok(None)
        }
        fn save_state(
            &self,
            _rel_path: &str,
            _space_binding_blake3: [u8; 32],
            _state: &DormantSpaceState,
        ) -> Result<(), StateStoreError> {
            Ok(())
        }
        fn delete_state(&self, _rel_path: &str) -> Result<(), StateStoreError> {
            Err(StateStoreError::Io(std::io::ErrorKind::PermissionDenied))
        }
    }

    let origin = WallClockSec::new(1_770_000_000);
    let telemetry = StaticTelemetrySource::new([1_000, 1_000]);
    let mut root_sp = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        None,
    );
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
    let tl_sp = make_space(
        "tl",
        None,
        0,
        TemporalKind::Timeless,
        make_timeless_topo(),
        None,
    );
    let bp = GraphBlueprint {
        spaces: vec![root_sp, conf_sp, tl_sp],
        cross_links: Vec::new(),
    };

    let mut rt = Runtime::new(
        &bp,
        Box::new(FailDeleteStore),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("runtime");

    // Step root_sp so it becomes resident in RAM.
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::new(0b01, 0b01, 0);
    inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[0].confidence_q7 = 100;
    let mut b0 = StepBudget::new(4);
    let _ = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &inp,
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b0,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("step root");
    assert!(
        rt.resident_state(SpaceId(0), TelemetryScope::PublicOnly)
            .is_some()
    );

    // F-01 (`INV-11`): When backing-store delete fails, RAM residency and lease epoch remain intact.
    let lease_before = rt.session_lease_epoch();
    let witness = rt
        .authorize_persistent_release(SpaceId(0))
        .expect("witness");
    let del_err = rt
        .release_persistent(witness)
        .expect_err("disk delete failure must propagate");
    assert!(matches!(del_err, RuntimeError::Pager(_)));
    assert!(
        rt.resident_state(SpaceId(0), TelemetryScope::PublicOnly)
            .is_some(),
        "F-01: failed delete_persisted_state must leave RAM residency intact"
    );
    assert_eq!(rt.session_lease_epoch(), lease_before);

    // F-10: Fault-isolated Timeless space rejects seed_timeless_pulse; once reset, seed refreshes recall.
    let mut fault_pulse = BoundaryPulse::zeroed();
    fault_pulse.epoch_id = LogicalEpoch::new(1);
    fault_pulse.state_code = pack_pulse_state(LACUNA_CODE_UNDEFINED, CLEARANCE_CODE_OBSERVED);
    fault_pulse.pulse_flags = PULSE_FLAG_OBSERVED | PULSE_FLAG_FAULT;
    let fb = FrameBoundary::<ChildFrame, ParentFrame>::new();
    let _ = fb
        .adapter_undefined_fault(
            &mut rt,
            PathBound::new(BoundaryPath::root(), fault_pulse),
            SpaceId(2),
            SpaceId(0),
        )
        .expect("latch tl");
    let mut new_seed = BoundaryPulse::zeroed();
    new_seed.locality_sig = 0xAB_CD_EF_01;
    assert_eq!(
        rt.seed_timeless_pulse(SpaceId(2), new_seed).unwrap_err(),
        RuntimeError::SpaceFaultIsolated(SpaceId(2))
    );
    assert!(rt.reset_fault_isolation(SpaceId(2)));
    rt.seed_timeless_pulse(SpaceId(2), new_seed)
        .expect("seed succeeds after reset");
    let recall_hits = rt.recall_public_dormant(RecallQuery::by_locality_sig(0xAB_CD_EF_01, 4, 8));
    assert!(
        recall_hits.iter().any(|e| e.space_id == SpaceId(2)),
        "F-10: seed_timeless_pulse must refresh PublicRecallIndex"
    );

    // F-09: Latch confined SpaceId(1) -> critical_fault_log has confined entry; lock_broadcast_profile
    // scrubs confined fault entries and adapter_undefined_fault rejects confined dst_space under lockout.
    let _ = fb
        .adapter_undefined_fault(
            &mut rt,
            PathBound::new(BoundaryPath::root(), fault_pulse),
            SpaceId(1),
            SpaceId(0),
        )
        .expect("latch conf");
    assert!(
        rt.critical_fault_events()
            .iter()
            .any(|g| g.source_space == SpaceId(1))
    );
    let mut rt_lock = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_lock");
    let _ = fb
        .adapter_undefined_fault(
            &mut rt_lock,
            PathBound::new(BoundaryPath::root(), fault_pulse),
            SpaceId(1),
            SpaceId(0),
        )
        .expect("latch conf on rt_lock");
    let _profile = rt_lock.lock_broadcast_profile();
    assert!(
        rt_lock.critical_fault_events().is_empty(),
        "F-09: lock_broadcast_profile must scrub confined critical_fault_log entries"
    );
    let dst_denied = fb
        .adapter_undefined_fault(
            &mut rt_lock,
            PathBound::new(BoundaryPath::root(), fault_pulse),
            SpaceId(0),
            SpaceId(1),
        )
        .expect_err("confined dst_space must be denied under broadcast lockout");
    assert_eq!(
        dst_denied,
        FrameBoundaryError::Runtime(RuntimeError::BroadcastLockoutActive(SpaceId(1)))
    );

    // F-02: commit_topology_mutation clears fault_isolated and critical_fault_log so stale latches
    // never bleed onto reused SpaceIds in the new topology.
    let mut rt_mut = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt_mut");
    let _ = fb
        .adapter_undefined_fault(
            &mut rt_mut,
            PathBound::new(BoundaryPath::root(), fault_pulse),
            SpaceId(0),
            SpaceId(2),
        )
        .expect("latch SpaceId(0)");
    assert!(matches!(
        rt_mut.space_operational_status(SpaceId(0)),
        SpaceOperationalStatus::Suspended(_)
    ));
    let mut cl_topo = SpaceTopology::empty();
    cl_topo.port_count = 2;
    cl_topo.lane_count = 1;
    cl_topo.ports[0] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_ANCHOR);
    cl_topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
    cl_topo.lanes[0] = LaneSpec::new(0b11, 0b10, 64, LANE_FLAG_BYPASS_OK);
    cl_topo.recompute_masks();
    let cl_policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
        contact_lens: ContactLens::open(0x1122_3344, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 8,
    };
    let mut cl_state = KernelState::new(0, 0);
    let mut cl_in = KernelInput::empty();
    cl_in.scope = ScopeFrame::new(0b11, 0b11, 0);
    cl_in.observations[0] = PortObservation {
        locality_sig: 0x1122_3344,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        conflict_q7: 64,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    cl_in.observations[1] = cl_in.observations[0];
    let commit_cl = step_kernel(&cl_topo, &cl_policy, &mut cl_state, &cl_in)
        .take_commit_clearance()
        .expect("real Lv.1 commit clearance");
    rt_mut
        .commit_topology_mutation(commit_cl, &bp, DecayUnitSec::DISABLED, None)
        .expect("commit topology mutation");
    assert_eq!(
        rt_mut.space_operational_status(SpaceId(0)),
        SpaceOperationalStatus::Active,
        "F-02: commit_topology_mutation must clear stale fault_isolated latches"
    );
    assert!(rt_mut.critical_fault_events().is_empty());
}
