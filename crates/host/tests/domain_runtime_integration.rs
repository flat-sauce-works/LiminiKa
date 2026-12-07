// name: crates/host/tests/domain_runtime_integration.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory `DomainRuntime` integration proofs for `liminika-host`:
//! 1. Two-axis worldline clock counterexamples (same-frequency opposite-phase co-activity == 0,
//!    past-burst vs active regular separation, >= 35 s wall-clock invariance, NTP rollback safety,
//!    3-week sleep saturated evaporation + `ClockDrift` with `RESTRICT_PINNED` intact).
//! 2. Flagless freeze 4-guard invariants and bit-exact RAM LRU hit vs store reload parity.
//! 3. `TopologyAtlas` CSR extensions: depth >= 2 physical-clock rejection, `Timeless` decay
//!    rejection, indirect egress taint audit across `CrossBoundaryLink` chains, and `O(K)`
//!    `DomainMapFilter` subtree extraction.
//! 4. `DomainRuntime` single gateway: calm skip vs problem-triggered on-demand `Timeless`
//!    consultation with strict `local_epoch += 1` (zero double-step) and `Timeless` `+0`, initial
//!    anchor pulse, live `TraceBank`/`HorizonMap` driving, prior-epoch (`t - 1`) self-excluded
//!    `PORT_ROLE_TOPOLOGY_VIEW`, affine `Clearance<Commit>` mutation, and 2-mode escaped Mermaid.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use liminika_core::TraceDeposit;
use liminika_host::{
    AbsenceClockMode, AtlasBlueprint, AtlasError, CrossBoundaryLinkBlueprint, DomainMapFilter,
    DomainRuntime, DomainStepRequest, DormantSpaceState, EvaporationUnitSec, ExecutorSlotHook,
    ExecutorSlotId, HOST_BOUND_AXES, HostPhysicalClock, NoopStateStore, ObserverIndex, PageLocator,
    PersistenceMode, SlotHookError, SpaceBlueprint, SpaceId, SpaceStateStore, StateStoreError,
    StaticTelemetrySource, TopologyAtlas, WallClockSec, validate_archive_relative_path,
};
use liminika_kernel::{
    CutFace, CutShape, KernelInput, KernelMode, LANE_FLAG_BYPASS_OK, LaneSpec, MIN_OVERLAP_BITS,
    PORT_ROLE_ANCHOR, PORT_ROLE_HYPOTHESIS, PORT_ROLE_SUBSPACE, PORT_ROLE_TEMPORAL,
    PORT_ROLE_TIMELESS, PORT_ROLE_TOPOLOGY_VIEW, PhysicalBoundSpec, PortSpec, ResonancePolicy,
    SeamPolicy, SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_ALLOW_ZOOM,
    TOPOLOGY_FLAG_TIMELESS, match_verified,
};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LogicalEpoch, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_UNTRUSTED_IN,
    PULSE_FLAG_CALM_RETURN, PULSE_FLAG_CLOCK_DRIFT, PULSE_FLAG_TOPOLOGY_VIEW, PolicyTag,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, TagClause, TemporalKind,
    TensionKind,
};

fn default_bounds() -> [PhysicalBoundSpec; HOST_BOUND_AXES] {
    [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
    ]
}

fn default_resonance() -> ResonancePolicy {
    ResonancePolicy::new(KernelMode::Strict, 2, 8, 0)
}

fn make_temporal_topo(port_count: u8, with_view_port: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = port_count;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS | TOPOLOGY_FLAG_ALLOW_ZOOM;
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
        parent,
        parent_port,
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
        domain_tag: 0,
        topology,
        bound_specs: default_bounds(),
        resonance: default_resonance(),
        page_locator: PageLocator {
            blueprint_rel: "test.lmnk".to_string(),
            state_rel: None,
        },
        executor_slot: None,
        absence_mode,
    }
}

#[derive(Clone, Default)]
struct MemStateStore {
    files: Rc<RefCell<BTreeMap<String, DormantSpaceState>>>,
}

impl SpaceStateStore for MemStateStore {
    fn mode(&self) -> PersistenceMode {
        PersistenceMode::Persistent
    }

    fn load_state(
        &self,
        rel_path: &str,
        expected_topology_crc32: u32,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        validate_archive_relative_path(rel_path)?;
        let guard = self.files.borrow();
        let Some(st) = guard.get(rel_path) else {
            return Ok(None);
        };
        if st.meta.topology_crc32 != expected_topology_crc32 {
            return Err(StateStoreError::VerificationFailed(
                "crc mismatch".to_string(),
            ));
        }
        Ok(Some(st.clone()))
    }

    fn save_state(&self, rel_path: &str, state: &DormantSpaceState) -> Result<(), StateStoreError> {
        validate_archive_relative_path(rel_path)?;
        self.files
            .borrow_mut()
            .insert(rel_path.to_string(), state.clone());
        Ok(())
    }
}

fn calm_input(sig: u32) -> KernelInput {
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(0b01, 0b01, 0, 0);
    input.observations[0].locality_sig = sig;
    input.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    input.observations[0].confidence_q7 = 100;
    input
}

fn exterior_problem_input(sig: u32) -> KernelInput {
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::new(0b11, 0b11, 0, 0);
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
    let (both, either) = idx.phase_coactivity(morning, evening, now_pe);
    assert_eq!(both, 0, "opposite-phase siblings must have 0 co-activity");
    assert_eq!(either, 8, "union must retain all 8 active turns");

    // 2. Past burst (turns 1..=4) vs active steady space (turns 40, 44, 48) -> clean separation
    //    without mutating the dormant burst header.
    for turn in 1..=4u32 {
        let _ = idx.record_step(burst_old, Some(LogicalEpoch::new(turn)));
    }
    let burst_header_before = *idx.header(burst_old).unwrap();
    for turn in [40u32, 44, 48] {
        let _ = idx.record_step(steady, Some(LogicalEpoch::new(turn)));
    }
    assert_eq!(
        idx.effective_phase_window(burst_old, LogicalEpoch::new(48)),
        0
    );
    assert_eq!(
        *idx.header(burst_old).unwrap(),
        burst_header_before,
        "effective_phase_window must never mutate dormant header"
    );
    assert_eq!(
        idx.effective_phase_window(steady, LogicalEpoch::new(48))
            .count_ones(),
        3
    );

    // 3. >= 35 physical seconds elapsing without parent cut turns must NOT exhaust phase window.
    let origin = WallClockSec::new(1_700_000_000);
    let mut phys = HostPhysicalClock::new(origin);
    let (ep1, d1) = phys.observe(origin.saturating_add_sec(45));
    assert_eq!(ep1, 45);
    assert_eq!(d1, 45);
    // Parent still at epoch 48 -> steady's phase window stays completely intact.
    assert_eq!(
        idx.effective_phase_window(steady, LogicalEpoch::new(48))
            .count_ones(),
        3
    );

    // 4. NTP rollback yields delta_physical_sec == 0 and preserves high_water.
    let (ep_rb, d_rb) = phys.observe(origin.saturating_sub_sec(500));
    assert_eq!(ep_rb, 45);
    assert_eq!(d_rb, 0);
    assert_eq!(phys.high_water(), origin.saturating_add_sec(45));

    // 5. 3-week sleep saturates absence evaporation (255 ticks) + fires ClockDrift while
    //    keeping RESTRICT_PINNED TraceBank slots completely untouched.
    let mut root = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::HostPhysicalSec(EvaporationUnitSec::new(
            60,
        ))),
    );
    root.page_locator.state_rel = Some("local/root.lmnkl".to_string());
    let bp = AtlasBlueprint {
        spaces: vec![root],
        cross_links: Vec::new(),
    };
    let store = MemStateStore::default();
    let mut rt = DomainRuntime::new(
        &bp,
        Box::new(store.clone()),
        4,
        EvaporationUnitSec::new(60),
        origin,
    )
    .expect("runtime");
    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);
    let mut b1 = StepBudget::new(4);
    let out1 = rt
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &calm_input(0x1122_3344),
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
        let mut guard = store.files.borrow_mut();
        let saved = guard.get_mut("local/root.lmnkl").unwrap();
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
    let mut rt_reload =
        DomainRuntime::new(&bp, Box::new(store), 4, EvaporationUnitSec::new(60), origin)
            .expect("reloaded runtime");
    let mut b2 = StepBudget::new(4);
    let out2 = rt_reload
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &calm_input(0x1122_3344),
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

    let st = rt_reload.resident_state(SpaceId(0)).unwrap();
    let pinned_still_intact = (0..16)
        .filter_map(|i| st.trace_bank.get(i))
        .any(|s| s.is_occupied() && s.id == 777 && s.trace.level_q7 == 90);
    let unpinned_evaporated = !(0..16)
        .filter_map(|i| st.trace_bank.get(i))
        .any(|s| s.is_occupied() && s.id == 888);
    assert!(
        pinned_still_intact,
        "RESTRICT_PINNED slot must survive 3-week sleep"
    );
    assert!(
        unpinned_evaporated,
        "unpinned slot must evaporate completely"
    );
}

#[test]
fn flagless_freeze_cold_birth_guard_and_ram_vs_store_reload_bit_exact_parity() {
    // 1. Cold birth at parent_epoch = 500 must NOT emit false ClockDrift.
    let mut idx = ObserverIndex::new(4, 4);
    for _ in 0..500 {
        let _ = idx.record_step(SpaceId(0), None);
    }
    assert_eq!(idx.local_epoch(SpaceId(0)), LogicalEpoch::new(500));
    assert_eq!(
        idx.parent_delta_preview(SpaceId(1), Some(LogicalEpoch::new(500))),
        0
    );
    let cold_delta = idx.record_step(SpaceId(1), Some(LogicalEpoch::new(500)));
    assert_eq!(cold_delta, 0);
    let hdr = idx.header(SpaceId(1)).unwrap();
    assert_eq!(hdr.local_epoch, LogicalEpoch::new(1));
    assert_eq!(hdr.last_seen_parent_epoch, LogicalEpoch::new(500));
    assert_eq!(hdr.phase_window_bits, 1);

    // 2. RAM LRU hit vs store reload bit-exact parity (eliminates M4 LRU skip bug).
    let mut root = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(4, false),
        Some(AbsenceClockMode::HostPhysicalSec(EvaporationUnitSec::new(
            60,
        ))),
    );
    root.page_locator.state_rel = Some("local/root.lmnkl".to_string());
    let mut child = make_space(
        "child",
        Some(0),
        1,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::HostPhysicalSec(EvaporationUnitSec::new(
            60,
        ))),
    );
    child.page_locator.state_rel = Some("local/child.lmnkl".to_string());
    let bp = AtlasBlueprint {
        spaces: vec![root, child],
        cross_links: Vec::new(),
    };

    let t0 = WallClockSec::new(1_700_000_000);
    let telemetry = StaticTelemetrySource::new([3_000, 3_000]);

    // Runtime A: large LRU (2) -> child stays resident in RAM.
    let mut rt_ram = DomainRuntime::new(
        &bp,
        Box::new(MemStateStore::default()),
        4,
        EvaporationUnitSec::new(60),
        t0,
    )
    .expect("rt_ram");

    // Runtime B: LRU = 1 -> stepping root evicts child to store, forcing reload on next step.
    let mut rt_disk = DomainRuntime::new(
        &bp,
        Box::new(MemStateStore::default()),
        1,
        EvaporationUnitSec::new(60),
        t0,
    )
    .expect("rt_disk");

    let run_seq = |rt: &mut DomainRuntime| {
        let mut b1 = StepBudget::new(4);
        let _ = rt
            .step_domain(
                DomainStepRequest {
                    focus_id: SpaceId(1),
                    base_input: &calm_input(0x2233_4455),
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
            .step_domain(
                DomainStepRequest {
                    focus_id: SpaceId(0),
                    base_input: &calm_input(0x9988_7766),
                    query_sig: 0x9988_7766,
                    telemetry: &telemetry,
                    hop_budget: &mut b2,
                    now_unix_sec: t0.saturating_add_sec(30),
                },
                None,
            )
            .unwrap();
        // Step child at t0 + 600 (10 evaporation ticks elapsed since t0!).
        let mut b3 = StepBudget::new(4);
        let out = rt
            .step_domain(
                DomainStepRequest {
                    focus_id: SpaceId(1),
                    base_input: &calm_input(0x2233_4455),
                    query_sig: 0x2233_4455,
                    telemetry: &telemetry,
                    hop_budget: &mut b3,
                    now_unix_sec: t0.saturating_add_sec(600),
                },
                None,
            )
            .unwrap();
        let state = rt.resident_state(SpaceId(1)).unwrap().clone();
        let hdr = *rt.observer_index().header(SpaceId(1)).unwrap();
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
fn atlas_rejects_depth2_physical_clock_timeless_decay_and_cross_link_egress_taint() {
    // 1. Depth >= 2 HostPhysicalSec rejected fail-closed.
    let d0 = make_space(
        "d0",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(4, false),
        Some(AbsenceClockMode::HostPhysicalSec(EvaporationUnitSec::new(
            3600,
        ))),
    );
    let d1 = make_space(
        "d1",
        Some(0),
        1,
        TemporalKind::Temporal,
        make_temporal_topo(4, false),
        Some(AbsenceClockMode::HostPhysicalSec(EvaporationUnitSec::new(
            600,
        ))),
    );
    let bad_d2 = make_space(
        "d2_bad",
        Some(1),
        1,
        TemporalKind::Temporal,
        make_temporal_topo(2, false),
        Some(AbsenceClockMode::HostPhysicalSec(EvaporationUnitSec::new(
            60,
        ))),
    );
    let err = TopologyAtlas::from_blueprint(&AtlasBlueprint {
        spaces: vec![d0.clone(), d1.clone(), bad_d2],
        cross_links: Vec::new(),
    })
    .unwrap_err();
    assert_eq!(
        err,
        AtlasError::InvalidAbsenceClock {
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
    let err_tl = TopologyAtlas::from_blueprint(&AtlasBlueprint {
        spaces: vec![d0.clone(), bad_tl],
        cross_links: Vec::new(),
    })
    .unwrap_err();
    assert_eq!(
        err_tl,
        AtlasError::InvalidAbsenceClock {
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
        PORT_ROLE_HYPOTHESIS,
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

    let err_leak = TopologyAtlas::from_blueprint(&AtlasBlueprint {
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
        AtlasError::IndirectEgressHazard {
            parent_index: 0,
            port: 2,
        }
    );

    // 4. O(K) DomainMapFilter extraction exact match on a 3-level tree.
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
    let atlas = TopologyAtlas::from_blueprint(&AtlasBlueprint {
        spaces: vec![d0, d1, d2_ok, sibling],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 2,
            local_port: 1,
            target: 3,
        }],
    })
    .expect("valid atlas");
    assert_eq!(atlas.node(SpaceId(2)).unwrap().subtree_root, SpaceId(1));
    assert_eq!(atlas.node(SpaceId(2)).unwrap().depth, 2);
    assert_eq!(
        atlas.filter_spaces(DomainMapFilter::Subtree(SpaceId(1))),
        vec![SpaceId(1), SpaceId(2)]
    );
    assert_eq!(
        atlas.filter_spaces(DomainMapFilter::BoundedSubtree {
            root: SpaceId(0),
            max_depth: 1,
        }),
        vec![SpaceId(0), SpaceId(1), SpaceId(3)]
    );
    assert_eq!(
        atlas.filter_spaces(DomainMapFilter::All),
        vec![SpaceId(0), SpaceId(1), SpaceId(2), SpaceId(3)]
    );
}

#[test]
fn domain_runtime_calm_skips_timeless_problem_recuts_once_and_drives_banks_and_self_view() {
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
    root.domain_tag = 10;

    let mut topo_a = make_temporal_topo(4, true);
    topo_a.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    topo_a.recompute_masks();
    topo_a.lanes[0] = LaneSpec::new(topo_a.valid_port_mask, 0b01, 64, LANE_FLAG_BYPASS_OK);

    let mut peer_a = make_space("peer_a", Some(0), 1, TemporalKind::Temporal, topo_a, None);
    peer_a.domain_tag = 21;

    let topo_b = make_temporal_topo(4, true);
    let mut peer_b = make_space("peer_b", Some(0), 2, TemporalKind::Temporal, topo_b, None);
    peer_b.domain_tag = 22;

    let mut tl_ref = make_space(
        "timeless_ref[inject]<script>;\"",
        Some(0),
        3,
        TemporalKind::Timeless,
        make_timeless_topo(),
        None,
    );
    tl_ref.locality_sig_hint = 0x5566_7788;
    tl_ref.domain_tag = 99;

    let bp = AtlasBlueprint {
        spaces: vec![root, peer_a, peer_b, tl_ref],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 1,
            local_port: 2,
            target: 3,
        }],
    };
    let origin = WallClockSec::new(1_700_000_000);
    let mut rt = DomainRuntime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        8,
        EvaporationUnitSec::DISABLED,
        origin,
    )
    .expect("runtime");

    // Verify Timeless initial anchor pulse was seeded at construction with epoch 0.
    let anchor = rt.dynamic().pulse(SpaceId(3)).unwrap();
    assert_eq!(anchor.epoch_id, LogicalEpoch::ZERO);
    assert_eq!(anchor.locality_sig, 0x5566_7788);
    assert_ne!(
        anchor.pulse_flags & liminika_liminal::PULSE_FLAG_TIMELESS_DOMAIN,
        0
    );

    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);

    // 1. Calm turn on peer_a: Timeless CrossBoundaryLink must NOT fire, topology_view must NOT
    //    block calm fast path, and TraceBank records the observation.
    let mut b1 = StepBudget::new(4);
    let calm_out = rt
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(1),
                base_input: &calm_input(0x1122_3344),
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b1,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("calm turn");
    assert_ne!(calm_out.pulse.pulse_flags & PULSE_FLAG_CALM_RETURN, 0);
    assert_eq!(calm_out.timeless_links_consulted, 0);
    assert_eq!(calm_out.pulse.epoch_id, LogicalEpoch::new(1));
    assert_eq!(calm_out.pulse.domain_tag, 21);
    assert!(calm_out.trace_deposited);
    assert!(
        rt.resident_state(SpaceId(1))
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
        .step_domain(
            DomainStepRequest {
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
        rt.observer_index().local_epoch(SpaceId(3)),
        LogicalEpoch::ZERO,
        "Timeless target local_epoch must never advance"
    );
    assert!(
        prob_out.tension.kind != TensionKind::None,
        "Timeless consultation against concrete Exterior must emit non-veto tension"
    );

    // 3. Self-exclusion & prior-epoch (t - 1) barrier on PORT_ROLE_TOPOLOGY_VIEW:
    //    - peer_a stepping calmly next turn does NOT see its own prior tension -> stays Calm!
    let mut b3 = StepBudget::new(4);
    let self_calm = rt
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(1),
                base_input: &calm_input(0x1122_3344),
                query_sig: 0x1122_3344,
                telemetry: &telemetry,
                hop_budget: &mut b3,
                now_unix_sec: origin.saturating_add_sec(2),
            },
            None,
        )
        .expect("peer_a self-excluded calm");
    assert_ne!(
        self_calm.pulse.pulse_flags & PULSE_FLAG_CALM_RETURN,
        0,
        "peer_a must exclude its own prior tension and remain calm"
    );

    // Re-trigger tension on peer_a so turn t latches peer_a tension, then step peer_b on t + 1.
    let mut b4 = StepBudget::new(4);
    let _ = rt
        .step_domain(
            DomainStepRequest {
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
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(2),
                base_input: &calm_input(0x9999_AAAA),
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
    let m1 = rt.render_static_domain_map_mermaid(DomainMapFilter::All);
    let m2 = rt.render_live_domain_map_mermaid(DomainMapFilter::All);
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

    // 5. Affine Clearance<Commit, SeamMatchInfo> mutation consumes the witness by value.
    let policy = SeamPolicy::with_egress_triad();
    let shape = CutShape::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
    let fa = CutFace::actual(0, shape, PolicyTag::NONE, 0, 100, 0x1122_3344).unwrap();
    let fb = CutFace::actual(1, shape, PolicyTag::NONE, 0, 100, 0x1122_3344).unwrap();
    let link = match_verified(&fa, &fb, &policy).unwrap();
    let commit_clearance = link.mint_commit_clearance(&policy).unwrap();

    // Untrusted clearance cannot commit (verified via compile/runtime policy): move commit witness.
    let next_bp = AtlasBlueprint {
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
    rt.commit_topology_mutation(
        commit_clearance,
        &next_bp,
        EvaporationUnitSec::DISABLED,
        None,
    )
    .expect("valid commit clearance must mutate atlas");
    assert_eq!(rt.atlas().len(), 2);
    assert_eq!(rt.atlas().name(SpaceId(0)), Some("root_v2"));
    // Verify untrusted/ephemeral seam cannot mint commit clearance in the first place.
    let untrusted =
        CutFace::actual(2, shape, PolicyTag::new(POLICY_TAG_UNTRUSTED_IN), 0, 100, 0).unwrap();
    let link_u = match_verified(&fa, &untrusted, &policy).unwrap();
    assert!(link_u.mint_commit_clearance(&policy).is_none());
}

#[test]
fn domain_runtime_drives_horizon_map_synthesis_retention_decay_and_probe_actual() {
    // Space with 3 ports: slot 0 anchor, slots 1 & 2 hypothesis (Exterior -> Predicted -> LatentEcho
    // synthesizes `top_synthesized` on turn 1, then turn 2 delivers Actual Interior -> probe_actual!).
    let mut topo = SpaceTopology::empty();
    topo.port_count = 3;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_HYPOTHESIS);
    topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_HYPOTHESIS);
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b111, 0b001, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

    let bp = AtlasBlueprint {
        spaces: vec![make_space(
            "synth_space",
            None,
            0,
            TemporalKind::Temporal,
            topo,
            None,
        )],
        cross_links: Vec::new(),
    };
    let origin = WallClockSec::new(1_700_000_000);
    let mut rt = DomainRuntime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        EvaporationUnitSec::DISABLED,
        origin,
    )
    .expect("runtime");
    let telemetry = StaticTelemetrySource::new([1_000, 1_000]);

    // Turn 1: two Exterior observations with matching signature -> LatentEcho synthesizes a
    // Predicted CutFace (`top_synthesized`), which DomainRuntime retains in HorizonMap!
    let mut input1 = KernelInput::empty();
    input1.scope = ScopeFrame::new(0b110, 0b110, 0, 0);
    for p in [1usize, 2usize] {
        input1.observations[p].locality_sig = 0xAA_BB_CC_DD;
        input1.observations[p].lacuna_code = LACUNA_CODE_EXTERIOR;
        input1.observations[p].conflict_q7 = 48;
        input1.observations[p].confidence_q7 = 96;
    }
    let mut b1 = StepBudget::new(4);
    let out1 = rt
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &input1,
                query_sig: 0xAA_BB_CC_DD,
                telemetry: &telemetry,
                hop_budget: &mut b1,
                now_unix_sec: origin,
            },
            None,
        )
        .expect("turn 1 synthesis");
    assert!(
        out1.decision.seams.top_synthesized.is_some(),
        "two Exterior observations must synthesize a Predicted hypothesis"
    );
    assert_eq!(
        rt.resident_state(SpaceId(0)).unwrap().horizon_map.len(),
        1,
        "DomainRuntime must retain top_synthesized in HorizonMap"
    );

    // Turn 2: concrete Interior observation with matching signature triggers HorizonMap::probe_actual!
    let mut input2 = KernelInput::empty();
    input2.scope = ScopeFrame::new(0b011, 0b011, 0, 0);
    input2.observations[0].locality_sig = 0xAA_BB_CC_DD;
    input2.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    input2.observations[0].confidence_q7 = 100;
    input2.observations[1].locality_sig = 0xAA_BB_CC_DD;
    input2.observations[1].lacuna_code = LACUNA_CODE_INTERIOR;
    input2.observations[1].confidence_q7 = 100;
    let mut b2 = StepBudget::new(4);
    let out2 = rt
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &input2,
                query_sig: 0xAA_BB_CC_DD,
                telemetry: &telemetry,
                hop_budget: &mut b2,
                now_unix_sec: origin.saturating_add_sec(1),
            },
            None,
        )
        .expect("turn 2 probe");
    assert_eq!(
        out2.horizon_matches, 1,
        "DomainRuntime must probe and consume retained Predicted hypothesis against Actual Interior"
    );
    assert_eq!(
        rt.resident_state(SpaceId(0)).unwrap().horizon_map.len(),
        0,
        "matched hypothesis must be consumed from HorizonMap"
    );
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
fn rollback_recut_invokes_hook_once_and_clock_drift_syncs_pulse_tension_port_mask() {
    let mut root_sp = make_space(
        "root",
        None,
        0,
        TemporalKind::Temporal,
        make_temporal_topo(3, false),
        Some(AbsenceClockMode::HostPhysicalSec(EvaporationUnitSec::new(
            60,
        ))),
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
    let bp = AtlasBlueprint {
        spaces: vec![root_sp, ethics_sp],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 0,
            local_port: 2,
            target: 1,
        }],
    };
    let origin = WallClockSec::new(1_700_000_000);
    let mut rt = DomainRuntime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        4,
        EvaporationUnitSec::new(60),
        origin,
    )
    .expect("runtime");
    let telemetry = StaticTelemetrySource::new([1_000, 1_000]);
    let mut hook = CountingSlotHook::default();

    // Turn 1: cold-birth calm step establishes logical_epoch == 1.
    let mut calm = KernelInput::empty();
    calm.scope = ScopeFrame::new(0b01, 0b01, 0, 0);
    calm.observations[0].locality_sig = 0x1122_3344;
    calm.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    calm.observations[0].confidence_q7 = 100;
    let mut b1 = StepBudget::new(4);
    let out1 = rt
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &calm,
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

    // Turn 2: long physical absence triggers host_clock_drift + on-demand Timeless rollback re-cut.
    // Hook activation must happen strictly once for turn 2 (total == 2), local_epoch must advance
    // strictly once (== 2), and pulse.tension_port_mask must match tension.port_mask.
    let after_long_gap = origin.saturating_add_sec(60 * 300);
    let mut b2 = StepBudget::new(4);
    let out2 = rt
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &calm,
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
    use liminika_host::MapTelemetryIndex;
    use liminika_liminal::{BoundaryPulse, TENSION_KIND_TEMPORAL_TIMELESS};

    let mut idx = MapTelemetryIndex::new(4);
    let root = SpaceId(0);
    let child_a = SpaceId(1);
    let child_b = SpaceId(2);

    // 1. child_a spikes tension=80, spread=40 and wakes after parent_delta=20.
    let mut p_a = BoundaryPulse::zeroed();
    p_a.epoch_id = LogicalEpoch::new(1);
    p_a.tension_q7 = 80;
    p_a.tension_kind = TENSION_KIND_TEMPORAL_TIMELESS;
    p_a.ensemble_spread_q7 = 40;
    p_a.parent_delta_epochs = 20;
    idx.record_pulse(child_a, root, TemporalKind::Temporal, &p_a, 40);

    // 2. child_b spikes lower tension=30, spread=10 and wakes after parent_delta=10.
    let mut p_b = BoundaryPulse::zeroed();
    p_b.epoch_id = LogicalEpoch::new(1);
    p_b.tension_q7 = 30;
    p_b.tension_kind = TENSION_KIND_TEMPORAL_TIMELESS;
    p_b.ensemble_spread_q7 = 10;
    p_b.parent_delta_epochs = 10;
    idx.record_pulse(child_b, root, TemporalKind::Temporal, &p_b, 10);

    let snap1 = idx.live_snapshot();
    assert_eq!(snap1.longest_frozen_space, Some(child_a));
    assert_eq!(snap1.longest_frozen_delta, 20);
    assert_eq!(snap1.active_subtrees()[0].tension_count, 2);
    assert_eq!(snap1.active_subtrees()[0].max_tension_q7, 80);
    assert_eq!(snap1.active_subtrees()[0].max_spread_q7, 40);

    // 3. child_a clears tension & resumes stepping (parent_delta=1): peaks drop to child_b's values.
    let mut p_a_calm = BoundaryPulse::zeroed();
    p_a_calm.epoch_id = LogicalEpoch::new(2);
    p_a_calm.parent_delta_epochs = 1;
    idx.record_pulse(child_a, root, TemporalKind::Temporal, &p_a_calm, 0);

    let snap2 = idx.live_snapshot();
    assert_eq!(snap2.longest_frozen_space, Some(child_b));
    assert_eq!(snap2.longest_frozen_delta, 10);
    assert_eq!(snap2.active_subtrees()[0].tension_count, 1);
    assert_eq!(snap2.active_subtrees()[0].max_tension_q7, 30);
    assert_eq!(snap2.active_subtrees()[0].max_spread_q7, 10);

    // 4. Both spaces clear tension & parent_delta=0: peaks and longest_frozen reset cleanly to 0/None.
    let mut p_zero = BoundaryPulse::zeroed();
    p_zero.epoch_id = LogicalEpoch::new(3);
    p_zero.parent_delta_epochs = 0;
    idx.record_pulse(child_a, root, TemporalKind::Temporal, &p_zero, 0);
    idx.record_pulse(child_b, root, TemporalKind::Temporal, &p_zero, 0);

    let snap3 = idx.live_snapshot();
    assert_eq!(snap3.longest_frozen_space, None);
    assert_eq!(snap3.longest_frozen_delta, 0);
    assert_eq!(snap3.active_subtrees()[0].tension_count, 0);
    assert_eq!(snap3.active_subtrees()[0].max_tension_q7, 0);
    assert_eq!(snap3.active_subtrees()[0].max_spread_q7, 0);
}
