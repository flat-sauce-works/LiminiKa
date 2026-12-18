// name: substrate/interpretation/runtime/tests/runtime_error_matrix.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic boundary error matrix exercising every reachable variant of [`PathGuardError`],
//! [`StateStoreError`], [`GraphError`], [`PagerError`], and [`DomainRuntimeError`] (`0 std::fs`,
//! `0 unsafe`).

#![forbid(unsafe_code)]

use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE, PORT_ROLE_TEMPORAL,
    PORT_ROLE_TIMELESS, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology, StepBudget,
    TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_TIMELESS, step_kernel,
};
use liminika_liminal::{
    BoundaryPulse, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, POLICY_TAG_LOCAL_ONLY,
    POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, PolicyTag,
    PortObservation, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame,
    TagClause, TemporalKind,
};
use liminika_runtime::{
    BrokerPolicy, CrossBoundaryLinkBlueprint, DecayUnitSec, DomainRuntime, DomainRuntimeError,
    DomainStepRequest, GraphBlueprint, GraphError, HoldTicks, NoopStateStore, PageLocator,
    PageManager, PagerError, PathGuardError, RUNTIME_BOUND_AXES, SpaceBlueprint, SpaceId,
    StateStoreError, StaticTelemetrySource, TopologyGraph, WallClockSec,
    validate_archive_relative_path, validate_path_segment,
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

fn valid_topo(with_subspace: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = if with_subspace { 3 } else { 2 };
    topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR | PORT_ROLE_TEMPORAL,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TEMPORAL);
    if with_subspace {
        topo.ports[2] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE | PORT_ROLE_TEMPORAL);
    }
    topo.recompute_masks();
    topo.lane_count = 1;
    let mask = if with_subspace { 0b111 } else { 0b011 };
    topo.lanes[0] = LaneSpec::new(mask, 0b001, 64, LANE_FLAG_BYPASS_OK);
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn make_space(
    name: &str,
    parent: Option<usize>,
    parent_port: u8,
    topo: SpaceTopology,
) -> SpaceBlueprint {
    SpaceBlueprint {
        name: name.to_string(),
        parent,
        parent_port,
        role_flags: if parent.is_none() {
            PORT_ROLE_ANCHOR
        } else {
            PORT_ROLE_SUBSPACE
        },
        temporal_kind: TemporalKind::Temporal,
        is_local_only: false,
        locality_sig_hint: 0x1122_3344,
        domain_tag: 1,
        topology: topo,
        bound_specs: default_bounds(),
        residual: default_residual(),
        page_locator: PageLocator {
            blueprint_rel: format!("{name}.lmnk"),
            state_rel: Some(format!("state/{name}.lmnkl")),
        },
        executor_slot: None,
        absence_mode: None,
    }
}

#[test]
fn path_policy_and_state_store_fire_all_host_path_guard_variants() {
    assert_eq!(
        validate_archive_relative_path(""),
        Err(PathGuardError::EmptyPath)
    );
    assert!(matches!(
        validate_archive_relative_path(&"a".repeat(300)),
        Err(PathGuardError::LengthExceeded { .. })
    ));
    assert!(matches!(
        validate_path_segment("bad\u{0007}seg"),
        Err(PathGuardError::DisallowedControlChar { .. })
    ));
    assert!(matches!(
        validate_archive_relative_path("../escape"),
        Err(PathGuardError::DisallowedPathSyntax(_))
    ));
    assert!(matches!(
        validate_path_segment("bad:char"),
        Err(PathGuardError::DisallowedCharacter { .. })
    ));
    assert!(matches!(
        validate_path_segment("trailing."),
        Err(PathGuardError::TrailingDotOrSpace { .. })
    ));
    assert!(matches!(
        validate_path_segment("CON.txt"),
        Err(PathGuardError::ReservedDeviceName { .. })
    ));

    // Confirm `From<PathGuardError> for StateStoreError` maps into `StateStoreError::PathGuard`.
    let store_err: StateStoreError = PathGuardError::MissingFileName.into();
    assert!(matches!(
        store_err,
        StateStoreError::PathGuard(PathGuardError::MissingFileName)
    ));
}

#[test]
fn graph_pager_and_runtime_fire_all_boundary_error_variants() {
    // 1. GraphError::EmptyBlueprint
    let empty_bp = GraphBlueprint {
        spaces: Vec::new(),
        cross_links: Vec::new(),
    };
    assert_eq!(
        TopologyGraph::from_blueprint(&empty_bp).unwrap_err(),
        GraphError::EmptyBlueprint
    );

    // 2. GraphError::InvalidTopology
    let mut bad_topo = valid_topo(false);
    bad_topo.flags = 0x80;
    let bad_topo_bp = GraphBlueprint {
        spaces: vec![make_space("root", None, 0, bad_topo)],
        cross_links: Vec::new(),
    };
    assert!(matches!(
        TopologyGraph::from_blueprint(&bad_topo_bp).unwrap_err(),
        GraphError::InvalidTopology { space_index: 0, .. }
    ));

    // 3. GraphError::InvalidPolicy
    let mut bad_pol_space = make_space("root", None, 0, valid_topo(false));
    bad_pol_space.residual = ResidualPolicy::new(KernelMode::Strict, 0, 8, 0);
    let bad_pol_bp = GraphBlueprint {
        spaces: vec![bad_pol_space],
        cross_links: Vec::new(),
    };
    assert!(matches!(
        TopologyGraph::from_blueprint(&bad_pol_bp).unwrap_err(),
        GraphError::InvalidPolicy { space_index: 0 }
    ));

    // 4. GraphError::InvalidLocator
    let mut bad_loc_space = make_space("root", None, 0, valid_topo(false));
    bad_loc_space.page_locator.blueprint_rel = "../escape.lmnk".to_string();
    let bad_loc_bp = GraphBlueprint {
        spaces: vec![bad_loc_space],
        cross_links: Vec::new(),
    };
    assert!(matches!(
        TopologyGraph::from_blueprint(&bad_loc_bp).unwrap_err(),
        GraphError::InvalidLocator { space_index: 0, .. }
    ));

    // 5. GraphError::InvalidParent (self-parent)
    let bad_parent_bp = GraphBlueprint {
        spaces: vec![make_space("root", Some(0), 0, valid_topo(false))],
        cross_links: Vec::new(),
    };
    assert!(matches!(
        TopologyGraph::from_blueprint(&bad_parent_bp).unwrap_err(),
        GraphError::InvalidParent {
            space_index: 0,
            parent_index: 0
        }
    ));

    // 6. GraphError::InvalidParentPort (out-of-range port on parent)
    let bad_pport_bp = GraphBlueprint {
        spaces: vec![
            make_space("root", None, 0, valid_topo(false)),
            make_space("child", Some(0), 9, valid_topo(false)),
        ],
        cross_links: Vec::new(),
    };
    assert!(matches!(
        TopologyGraph::from_blueprint(&bad_pport_bp).unwrap_err(),
        GraphError::InvalidParentPort {
            space_index: 1,
            parent_index: 0,
            port: 9
        }
    ));

    // 7. GraphError::InvalidCrossLink (self-link)
    let bad_xlink_bp = GraphBlueprint {
        spaces: vec![make_space("root", None, 0, valid_topo(true))],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 0,
            local_port: 2,
            target: 0,
        }],
    };
    assert!(matches!(
        TopologyGraph::from_blueprint(&bad_xlink_bp).unwrap_err(),
        GraphError::InvalidCrossLink {
            observer: 0,
            target: 0,
            port: 2
        }
    ));

    // 7b. GraphError::ConfidentialPortInPortableSpace
    let mut secret_port_topo = valid_topo(false);
    secret_port_topo.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
        RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        PORT_ROLE_TEMPORAL,
    );
    secret_port_topo.recompute_masks();
    let bad_conf_bp = GraphBlueprint {
        spaces: vec![make_space("portable_secret", None, 0, secret_port_topo)],
        cross_links: Vec::new(),
    };
    assert_eq!(
        TopologyGraph::from_blueprint(&bad_conf_bp).unwrap_err(),
        GraphError::ConfidentialPortInPortableSpace {
            space_index: 0,
            port: 1,
        }
    );

    // 8. GraphError::UntrustedMutationClearance (Commit clearance tainted by UNTRUSTED_IN)
    let good_bp = GraphBlueprint {
        spaces: vec![make_space("root", None, 0, valid_topo(true))],
        cross_links: Vec::new(),
    };
    let _graph = TopologyGraph::from_blueprint(&good_bp).expect("valid graph");
    let mut mut_topo = valid_topo(true);
    mut_topo.ports[1] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
        0,
        PORT_ROLE_TEMPORAL,
    );
    mut_topo.recompute_masks();
    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
        residual: default_residual(),
        contact_lens: ContactLens::open(0, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 4,
    };
    let mut kstate = KernelState::new(4_096, 0);
    let mut kinput = KernelInput::empty();
    kinput.scope = ScopeFrame::new(0b011, 0b011, 0);
    kinput.observations[0] = PortObservation {
        locality_sig: 0xAA_BB_CC_DD,
        lacuna_code: LACUNA_CODE_INTERIOR,
        confidence_q7: 100,
        ..PortObservation::unobserved()
    };
    kinput.observations[1] = PortObservation {
        locality_sig: 0xAA_BB_CC_DD,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        policy_tag: POLICY_TAG_UNTRUSTED_IN,
        confidence_q7: 96,
        conflict_q7: 32,
        ..PortObservation::unobserved()
    };
    let mut kdec = step_kernel(&mut_topo, &policy, &mut kstate, &kinput);
    assert!(
        kdec.take_commit_clearance().is_none(),
        "Lv.1 must refuse Commit clearance when UNTRUSTED_IN is present (defense-in-depth)"
    );
    // Clean trusted exterior turn DOES mint Commit clearance and succeeds in commit_mutation.
    let trusted_topo = valid_topo(true);
    let mut trusted_in = kinput;
    trusted_in.observations[1].policy_tag = 0;
    let mut trusted_dec = step_kernel(&trusted_topo, &policy, &mut kstate, &trusted_in);
    let commit = trusted_dec
        .take_commit_clearance()
        .expect("trusted non-egress exterior turn mints Commit clearance");
    assert!(TopologyGraph::commit_mutation(commit, &good_bp).is_ok());

    // 9. PagerError::Graph and PagerError::UnknownSpace
    let pager_graph_err = PageManager::from_blueprint(
        &empty_bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
    )
    .err()
    .expect("empty blueprint must return PagerError::Graph");
    assert!(matches!(
        pager_graph_err,
        PagerError::Graph(GraphError::EmptyBlueprint)
    ));

    // 10. DomainRuntimeError::{Pager(UnknownSpace), NotTimelessSpace, InvalidSeedPulse,
    //     InvalidBrokerPolicy}
    let origin = WallClockSec::new(1_760_000_000);
    let mut rt = DomainRuntime::new(
        &good_bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("valid runtime");

    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);
    let mut hop = StepBudget::new(2);
    let unk_err = rt
        .step_domain(
            DomainStepRequest {
                focus_id: SpaceId(99),
                base_input: &KernelInput::empty(),
                query_sig: 0,
                telemetry: &telemetry,
                hop_budget: &mut hop,
                now_unix_sec: origin,
            },
            None,
        )
        .expect_err("unknown space id must return PagerError::UnknownSpace");
    assert_eq!(
        unk_err,
        DomainRuntimeError::Pager(PagerError::UnknownSpace(SpaceId(99)))
    );

    let not_tl = rt
        .seed_timeless_pulse(SpaceId(0), BoundaryPulse::zeroed())
        .expect_err("seeding temporal space must return NotTimelessSpace");
    assert_eq!(not_tl, DomainRuntimeError::NotTimelessSpace(SpaceId(0)));

    let mut tl_topo = SpaceTopology::empty();
    tl_topo.flags = TOPOLOGY_FLAG_TIMELESS;
    tl_topo.port_count = 2;
    tl_topo.ports[0] = PortSpec::new(
        PolicyTag::new(POLICY_TAG_PINNED_GUARD),
        RESTRICT_PINNED,
        PORT_ROLE_ANCHOR | PORT_ROLE_TIMELESS,
    );
    tl_topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_TIMELESS);
    tl_topo.recompute_masks();
    tl_topo.lane_count = 1;
    tl_topo.lanes[0] = LaneSpec::new(0b11, 0b01, 64, 0);
    let mut tl_space = make_space("rules", None, 0, tl_topo);
    tl_space.temporal_kind = TemporalKind::Timeless;
    tl_space.role_flags = PORT_ROLE_ANCHOR | PORT_ROLE_TIMELESS;
    let tl_bp = GraphBlueprint {
        spaces: vec![tl_space],
        cross_links: Vec::new(),
    };
    let mut tl_rt = DomainRuntime::new(
        &tl_bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("timeless runtime");
    let mut bad_pulse = BoundaryPulse::zeroed();
    bad_pulse.reserved[0] = 0xFF;
    assert_eq!(
        tl_rt.seed_timeless_pulse(SpaceId(0), bad_pulse),
        Err(DomainRuntimeError::InvalidSeedPulse)
    );

    let mut conf_pulse = BoundaryPulse::zeroed();
    conf_pulse.active_tag_mask = POLICY_TAG_SECRET;
    assert_eq!(
        tl_rt.seed_timeless_pulse(SpaceId(0), conf_pulse),
        Err(DomainRuntimeError::ConfidentialInputInPortableSpace(
            SpaceId(0)
        ))
    );

    let bad_broker = BrokerPolicy {
        pressure_enter_headroom_q7: 80,
        pressure_exit_headroom_q7: 40, // exit <= enter is invalid
        evict_hold: HoldTicks::new(1),
        suspend_hold: HoldTicks::new(2),
        restore_hold: HoldTicks::new(1),
    };
    assert!(matches!(
        tl_rt.with_broker_policy(bad_broker),
        Err(DomainRuntimeError::InvalidBrokerPolicy)
    ));

    // 10b. DomainRuntimeError::ConfidentialInputInPortableSpace (step_domain)
    let mut secret_in = KernelInput::empty();
    secret_in.scope = ScopeFrame::new(0b11, 0b11, 0);
    secret_in.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    secret_in.observations[0].confidence_q7 = 100;
    secret_in.observations[1].lacuna_code = LACUNA_CODE_INTERIOR;
    secret_in.observations[1].confidence_q7 = 100;
    secret_in.observations[1].policy_tag = POLICY_TAG_SECRET;
    secret_in.observations[1].restrict_mask = RESTRICT_NO_EGRESS;
    let mut hop_conf = StepBudget::new(2);
    assert_eq!(
        rt.step_domain(
            DomainStepRequest {
                focus_id: SpaceId(0),
                base_input: &secret_in,
                query_sig: 0,
                telemetry: &telemetry,
                hop_budget: &mut hop_conf,
                now_unix_sec: origin.saturating_add_sec(10),
            },
            None,
        )
        .unwrap_err(),
        DomainRuntimeError::ConfidentialInputInPortableSpace(SpaceId(0))
    );

    // Cover SlotHookErrorKind::ResourceExhausted display and matching.
    let exhausted = liminika_runtime::SlotHookError::new(
        liminika_runtime::SlotHookErrorKind::ResourceExhausted,
        SpaceId(0),
        liminika_runtime::ExecutorSlotId(7),
        None,
    );
    assert!(matches!(
        exhausted.kind,
        liminika_runtime::SlotHookErrorKind::ResourceExhausted
    ));
    assert!(exhausted.to_string().contains("exhausted"));
}
