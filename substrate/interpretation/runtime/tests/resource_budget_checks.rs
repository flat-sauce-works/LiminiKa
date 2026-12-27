// name: substrate/interpretation/runtime/tests/resource_budget_checks.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic, zero-flake structural and spatial resource budget checks for the core wire PODs,
//! host indexing substrate (`TopologyGraph`, `ObserverIndex`, `PageManager`), and zero-copy
//! observation handles (`WholeView`, `BrokerRecencyView`).
//!
//! Strictly pure in-memory (`0 std::fs`, `0` external deps, `0` wall-clock timing thresholds).

use core::mem::{align_of, size_of};

use liminika_codec::SealedExportLease;
use liminika_core::{BoundBank, TraceBank};
use liminika_kernel::{
    KernelDecision, KernelInput, KernelMode, KernelState, LANE_FLAG_BYPASS_OK, LaneSpec,
    PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE, PhysicalBoundSpec, PortSpec, ResidualPolicy,
    SpaceTopology, StepBudget, TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    BoundaryPulse, LACUNA_CODE_INTERIOR, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, PolicyTag,
    PortObservation, RESTRICT_LOCAL_ONLY, RESTRICT_PINNED, ScopeFrame, ScopeMasks, TemporalKind,
};
use liminika_runtime::{
    AbsenceClockMode, AxisTelemetryEntry, AxisTelemetrySnapshot, AxisTelemetrySource,
    BroadcastProfile, BrokerActionReason, BrokerRecencyView, DecayUnitSec, GraphBlueprint,
    NoopStateStore, ObserverIndex, OverlayHandle, PageLocator, PublicBroadcastView, Runtime,
    SpaceBlueprint, SpaceEpochHeader, SpaceId, StepRequest, TelemetryScope, TopologyGraph,
    WallClockSec, WholeView,
};

struct ZeroLoadTelemetry;

impl AxisTelemetrySource for ZeroLoadTelemetry {
    fn sample_q15(&self) -> [u16; 2] {
        [0, 0]
    }

    fn faults(&self) -> [bool; 2] {
        [false, false]
    }
}

fn minimal_topology(local_only: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = if local_only {
        PortSpec::new(
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY,
            0,
        )
    } else {
        PortSpec::new(PolicyTag::NONE, 0, 0)
    };
    topo.recompute_masks();
    topo.lane_count = 1;
    topo.lanes[0] = LaneSpec::new(0b11, 0b01, 32, LANE_FLAG_BYPASS_OK);
    topo
}

#[test]
fn pod_wire_and_telemetry_size_budgets() {
    // Power-of-four core wire PODs (exact byte sizes and cache-line alignments).
    assert_eq!(size_of::<PortObservation>(), 16);
    assert_eq!(align_of::<PortObservation>(), 4);
    assert_eq!(size_of::<BoundaryPulse>(), 64);
    assert_eq!(align_of::<BoundaryPulse>(), 64);
    assert_eq!(size_of::<KernelState>(), 20);
    assert_eq!(align_of::<KernelState>(), 4);
    assert_eq!(size_of::<SpaceTopology>(), 216);
    assert_eq!(align_of::<SpaceTopology>(), 2);
    assert_eq!(size_of::<SpaceEpochHeader>(), 16);
    assert_eq!(align_of::<SpaceEpochHeader>(), 4);
    assert_eq!(size_of::<TraceBank<16>>(), 256);
    assert_eq!(size_of::<BoundBank<2>>(), 32);

    // Physical axis telemetry POD snapshot (<= 104 B) & BrokerActionReason (12 B) & KernelDecision (<= 256 B).
    assert_eq!(size_of::<AxisTelemetryEntry>(), 12);
    assert_eq!(size_of::<BrokerActionReason>(), 12);
    assert!(
        size_of::<KernelDecision>() <= 256,
        "KernelDecision exceeded 256 B budget (got {} B)",
        size_of::<KernelDecision>()
    );
    assert!(
        size_of::<AxisTelemetrySnapshot>() <= 104,
        "AxisTelemetrySnapshot exceeded 104 B budget (got {} B)",
        size_of::<AxisTelemetrySnapshot>()
    );

    // Compact Runtime stack footprint (<= 2 KiB) & pointer-sized observation handles.
    assert!(
        size_of::<Runtime>() <= 2_048,
        "Runtime exceeded 2,048 B stack budget (got {} B)",
        size_of::<Runtime>()
    );
    assert!(
        size_of::<WholeView<'_>>() <= 24,
        "WholeView exceeded 24 B handle budget (got {} B)",
        size_of::<WholeView<'_>>()
    );
    assert!(
        size_of::<PublicBroadcastView<'_>>() <= 32,
        "PublicBroadcastView exceeded 32 B handle budget (got {} B)",
        size_of::<PublicBroadcastView<'_>>()
    );
    assert!(
        size_of::<BrokerRecencyView<'_>>() <= 24,
        "BrokerRecencyView exceeded 24 B Copy handle budget (got {} B)",
        size_of::<BrokerRecencyView<'_>>()
    );
    assert!(
        size_of::<OverlayHandle>() <= 80,
        "OverlayHandle exceeded 80 B Copy handle budget (got {} B)",
        size_of::<OverlayHandle>()
    );
    println!(
        "POD budgets: PortObservation={}B, BoundaryPulse={}B, KernelState={}B, SpaceTopology={}B, \
         SpaceEpochHeader={}B, TraceBank<16>={}B, BoundBank<2>={}B, \
         AxisTelemetryEntry={}B, AxisTelemetrySnapshot={}B, Runtime={}B, WholeView={}B, \
         PublicBroadcastView={}B, BrokerRecencyView={}B, OverlayHandle={}B",
        size_of::<PortObservation>(),
        size_of::<BoundaryPulse>(),
        size_of::<KernelState>(),
        size_of::<SpaceTopology>(),
        size_of::<SpaceEpochHeader>(),
        size_of::<TraceBank<16>>(),
        size_of::<BoundBank<2>>(),
        size_of::<AxisTelemetryEntry>(),
        size_of::<AxisTelemetrySnapshot>(),
        size_of::<Runtime>(),
        size_of::<WholeView<'_>>(),
        size_of::<PublicBroadcastView<'_>>(),
        size_of::<BrokerRecencyView<'_>>(),
        size_of::<OverlayHandle>(),
    );
}

#[test]
fn runtime_core_handles_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<Runtime>();
    assert_send_sync::<BroadcastProfile>();
    assert_send_sync::<OverlayHandle>();
    assert_send_sync::<SealedExportLease>();
}

#[test]
fn scale_4096_spaces_graph_and_observer_index_ram_budgets() {
    const SPACE_COUNT: usize = 4_096;
    const CONFINED_COUNT: usize = 512;
    const WARM_POOL_CAP: usize = 64;
    const LRU_CAP: usize = 32;

    let pub_topo = minimal_topology(false);
    let sec_topo = minimal_topology(true);
    let bounds = [
        PhysicalBoundSpec::new(26_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(26_000, 2_000, 2, 16, 40),
    ];
    let residual = ResidualPolicy::new(KernelMode::Strict, 2, 8, 0);

    let mut spaces = Vec::with_capacity(SPACE_COUNT);
    for i in 0..SPACE_COUNT {
        let is_confined = i >= SPACE_COUNT - CONFINED_COUNT;
        spaces.push(SpaceBlueprint {
            name: format!("sp_{i}"),
            parents: Vec::new(),
            required_parent_mask: 0,
            role_flags: if i == 0 {
                PORT_ROLE_ANCHOR
            } else {
                PORT_ROLE_SUBSPACE
            },
            temporal_kind: TemporalKind::Temporal,
            is_local_only: is_confined,
            locality_sig_hint: (i as u32).wrapping_add(1),
            space_tag: (i % 64) as u16,
            topology: if is_confined { sec_topo } else { pub_topo },
            bound_specs: bounds,
            residual,
            page_locator: PageLocator {
                blueprint_rel: "scale.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: None,
            absence_mode: Some(AbsenceClockMode::WallClockSec(DecayUnitSec::new(60))),
            root_domain: None,
        });
    }
    let bp = GraphBlueprint {
        spaces,
        cross_links: Vec::new(),
    };

    let graph = TopologyGraph::from_blueprint(&bp).expect("4096-space graph");
    assert_eq!(graph.len(), SPACE_COUNT);
    assert_eq!(
        graph.topology_template_count(),
        2,
        "template interning must collapse 4,096 spaces onto 2 distinct topology templates"
    );

    // Budget ceiling: 4,096 spaces with interned templates must remain compact (<= 1 MiB).
    let graph_ram = graph.estimated_ram_bytes();
    assert!(
        graph_ram <= 1_024 * 1024,
        "4,096-space TopologyGraph RAM exceeded 1 MiB budget (got {graph_ram} B)"
    );

    // Partitioned Tier-2 warm-pool ObserverIndex must stay <= 128 KiB at 4,096 spaces.
    let observer = ObserverIndex::for_graph(&graph, WARM_POOL_CAP);
    let observer_ram = observer.estimated_ram_bytes();
    assert!(
        observer_ram <= 128 * 1024,
        "4,096-space ObserverIndex RAM exceeded 128 KiB budget (got {observer_ram} B)"
    );

    // Runtime with bounded LRU=32 keeps resident working set strictly <= 32 across 128
    // distinct spaces and hides index RAM telemetry under PublicOnly.
    let origin = WallClockSec::new(1_700_200_000);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore),
        LRU_CAP,
        DecayUnitSec::new(60),
        origin,
    )
    .expect("4096-space runtime");

    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b10,
        read: 0b11,
        write: 0,
    });
    inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[0].confidence_q7 = 100;
    inp.observations[1].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[1].confidence_q7 = 100;
    let telemetry = ZeroLoadTelemetry;

    for i in 0..128u32 {
        let mut budget = StepBudget::new(4);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(i),
                    base_input: &inp,
                    query_sig: i + 1,
                    telemetry: &telemetry,
                    hop_budget: &mut budget,
                    now_unix_sec: origin.saturating_add_sec(u64::from(i) + 1),
                },
                None,
            )
            .expect("step space");
    }

    let local_view = rt.whole_view(TelemetryScope::LocalInclusive);
    let public_view = rt.public_whole_view();
    assert!(
        public_view.public_resident_space_count() <= LRU_CAP,
        "public LRU partition must remain strictly <= lru_capacity"
    );
    assert!(
        local_view.confined_resident_space_count().unwrap() <= LRU_CAP,
        "confined LRU partition must remain strictly <= lru_capacity"
    );
    assert!(
        local_view.resident_space_count().unwrap() <= LRU_CAP * 2,
        "combined two-partition resident spaces must remain strictly <= 2 * lru_capacity"
    );
    assert!(public_view.resident_space_count().is_none());
    assert!(public_view.confined_resident_space_count().is_none());
    assert!(public_view.estimated_index_ram_bytes().is_none());
    let index_ram = local_view.estimated_index_ram_bytes().unwrap();
    assert!(
        index_ram <= 1_536 * 1024,
        "4,096-space graph+dynamic index RAM exceeded 1.5 MiB budget (got {index_ram} B)"
    );
    let public_recall_ram = rt.public_recall_ram_bytes();
    println!(
        "4096-space budgets: graph_ram={graph_ram}B, observer_ram={observer_ram}B, \
         index_ram={index_ram}B, public_recall_ram={public_recall_ram}B, resident={}",
        local_view.resident_space_count().unwrap()
    );
}
