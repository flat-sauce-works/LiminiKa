// name: substrate/interpretation/runtime/tests/runtime_error_matrix.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic boundary error matrix exercising every reachable variant of [`PathGuardError`],
//! [`StateStoreError`], [`GraphError`], [`PagerError`], and [`RuntimeError`] (`0 std::fs`,
//! `0 unsafe`).

#![forbid(unsafe_code)]

use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE, PORT_ROLE_TEMPORAL,
    PORT_ROLE_TIMELESS, PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology, StepBudget,
    TOPOLOGY_FLAG_ALLOW_BYPASS, TOPOLOGY_FLAG_TIMELESS, step_kernel,
};
use liminika_liminal::{
    BoundaryPath, BoundaryPulse, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED,
    Lacuna, LogicalEpoch, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_PINNED_GUARD, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PULSE_FLAG_FAULT, PathBound, PolicyTag, PortObservation,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, ScopeFrame, ScopeMasks, TagClause,
    TemporalKind, pack_pulse_state,
};
use liminika_runtime::{
    BrokerPolicy, ChildFrame, CrossBoundaryLinkBlueprint, DecayUnitSec, FrameBoundary,
    FrameBoundaryError, GraphBlueprint, GraphError, HoldTicks, NoopStateStore, PageLocator,
    PageManager, PagerError, ParentFrame, PathGuardError, RUNTIME_BOUND_AXES, RootDomain, Runtime,
    RuntimeError, SpaceBlueprint, SpaceId, SpaceOperationalStatus, StateStoreError,
    StaticTelemetrySource, StepRequest, TopologyGraph, WallClockSec, compile_lmnk_source_to_graph,
    default_runtime_bounds, default_runtime_residual, validate_archive_relative_path,
    validate_path_segment,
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
        parents: parent
            .map(|p| {
                vec![liminika_runtime::ParentBinding {
                    parent: p,
                    port: parent_port,
                }]
            })
            .unwrap_or_default(),
        required_parent_mask: 0,
        role_flags: if parent.is_none() {
            PORT_ROLE_ANCHOR
        } else {
            PORT_ROLE_SUBSPACE
        },
        temporal_kind: TemporalKind::Temporal,
        is_local_only: false,
        locality_sig_hint: 0x1122_3344,
        space_tag: 1,
        topology: topo,
        bound_specs: default_bounds(),
        residual: default_residual(),
        page_locator: PageLocator {
            blueprint_rel: format!("{name}.lmnk"),
            state_rel: Some(format!("state/{name}.lmnkl")),
        },
        executor_slot: None,
        absence_mode: None,
        root_domain: None,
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
    kinput.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b011,
        read: 0b011,
        write: 0,
    });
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

    // 10. RuntimeError::{Pager(UnknownSpace), NotTimelessSpace, InvalidSeedPulse,
    //     InvalidBrokerPolicy}
    let origin = WallClockSec::new(1_760_000_000);
    let mut rt = Runtime::new(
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
        .step_space(
            StepRequest {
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
        RuntimeError::Pager(PagerError::UnknownSpace(SpaceId(99)))
    );

    let not_tl = rt
        .seed_timeless_pulse(SpaceId(0), BoundaryPulse::zeroed())
        .expect_err("seeding temporal space must return NotTimelessSpace");
    assert_eq!(not_tl, RuntimeError::NotTimelessSpace(SpaceId(0)));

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
    let mut tl_rt = Runtime::new(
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
        Err(RuntimeError::InvalidSeedPulse)
    );

    let mut conf_pulse = BoundaryPulse::zeroed();
    conf_pulse.active_tag_mask = POLICY_TAG_SECRET;
    assert_eq!(
        tl_rt.seed_timeless_pulse(SpaceId(0), conf_pulse),
        Err(RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0)))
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
        Err(RuntimeError::InvalidBrokerPolicy)
    ));

    // 10b. RuntimeError::ConfidentialInputInPortableSpace (step_space)
    let mut secret_in = KernelInput::empty();
    secret_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b11,
        read: 0b11,
        write: 0,
    });
    secret_in.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    secret_in.observations[0].confidence_q7 = 100;
    secret_in.observations[1].lacuna_code = LACUNA_CODE_INTERIOR;
    secret_in.observations[1].confidence_q7 = 100;
    secret_in.observations[1].policy_tag = POLICY_TAG_SECRET;
    secret_in.observations[1].restrict_mask = RESTRICT_NO_EGRESS;
    let mut hop_conf = StepBudget::new(2);
    assert_eq!(
        rt.step_space(
            StepRequest {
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
        RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0))
    );

    // Fire SlotHookErrorKind::ResourceExhausted through a real ExecutorSlotHook callback.
    struct ExhaustedSlotHook;
    impl liminika_runtime::ExecutorSlotHook for ExhaustedSlotHook {
        fn on_slot_activated(
            &mut self,
            space_id: SpaceId,
            slot: liminika_runtime::ExecutorSlotId,
        ) -> Result<(), liminika_runtime::SlotHookError> {
            Err(liminika_runtime::SlotHookError::new(
                liminika_runtime::SlotHookErrorKind::ResourceExhausted,
                space_id,
                slot,
                None,
            ))
        }
        fn on_slot_evicted(&mut self, _: SpaceId, _: liminika_runtime::ExecutorSlotId) {}
    }
    let mut slot_sp = make_space("slotted_root", None, 0, valid_topo(false));
    slot_sp.executor_slot = Some(liminika_runtime::ExecutorSlotId(7));
    let slot_bp = GraphBlueprint {
        spaces: vec![slot_sp],
        cross_links: Vec::new(),
    };
    let mut slot_rt = Runtime::new(
        &slot_bp,
        Box::new(NoopStateStore::new()),
        4,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("slotted runtime");
    let mut ex_in = KernelInput::empty();
    ex_in.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b01,
        read: 0b01,
        write: 0,
    });
    ex_in.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    ex_in.observations[0].confidence_q7 = 100;
    let mut ex_hook = ExhaustedSlotHook;
    let mut hop_ex = StepBudget::new(4);
    let ex_err = slot_rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &ex_in,
                query_sig: 0,
                telemetry: &telemetry,
                hop_budget: &mut hop_ex,
                now_unix_sec: origin.saturating_add_sec(11),
            },
            Some(&mut ex_hook),
        )
        .unwrap_err();
    match ex_err {
        RuntimeError::Pager(PagerError::SlotHook(e)) => {
            assert_eq!(
                e.kind(),
                liminika_runtime::SlotHookErrorKind::ResourceExhausted
            );
            assert_eq!(e.space_id(), SpaceId(0));
            assert_eq!(e.slot(), liminika_runtime::ExecutorSlotId(7));
            assert!(e.to_string().contains("exhausted"));
        }
        other => panic!("expected ResourceExhausted SlotHook error, got {other:?}"),
    }
}

#[test]
fn residency_vs_persistent_release_frame_boundary_and_public_in_memory_facade() {
    // 1. Runtime::new_public_in_memory rejects local_only blueprints and accepts public blueprints.
    let mut local_space = make_space("confined_space", None, 0, valid_topo(false));
    local_space.is_local_only = true;
    let local_bp = GraphBlueprint {
        spaces: vec![local_space],
        cross_links: Vec::new(),
    };
    assert_eq!(
        Runtime::new_public_in_memory(&local_bp).err(),
        Some(RuntimeError::ConfidentialInputInPortableSpace(SpaceId(0)))
    );

    let pub_bp = GraphBlueprint {
        spaces: vec![
            make_space("root", None, 0, valid_topo(true)),
            make_space("child", Some(0), 2, valid_topo(false)),
        ],
        cross_links: Vec::new(),
    };
    let mut rt = Runtime::new_public_in_memory(&pub_bp).expect("public in-memory runtime");
    assert!(rt.is_public_only_locked());

    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b01,
        read: 0b01,
        write: 0,
    });
    inp.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
    inp.observations[0].confidence_q7 = 100;

    // Step child and parent so both become resident; step_public_pathless strips BoundaryPath.
    let mut hop = StepBudget::new(2);
    let pathless_pulse = rt
        .step_public_pathless(StepRequest {
            focus_id: SpaceId(1),
            base_input: &inp,
            query_sig: 0,
            telemetry: &telemetry,
            hop_budget: &mut hop,
            now_unix_sec: WallClockSec::new(10),
        })
        .expect("public pathless step");
    assert_eq!(pathless_pulse.as_ref().lacuna(), Lacuna::Interior);

    let mut hop_root = StepBudget::new(2);
    let _ = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(0),
                base_input: &inp,
                query_sig: 0,
                telemetry: &telemetry,
                hop_budget: &mut hop_root,
                now_unix_sec: WallClockSec::new(11),
            },
            None,
        )
        .expect("root step");
    assert_eq!(rt.public_whole_view().public_resident_space_count(), 2);

    // 2. Residency Release on parent advances BOTH session_lease_epoch and base_local_epoch,
    //    scrubs RAM, and preserves disk (`disk_preserved == true`).
    let rel_parent = rt.release_residency(SpaceId(0)).expect("residency release");
    assert!(rel_parent.was_resident);
    assert!(rel_parent.disk_preserved);
    assert_eq!(rel_parent.session_lease_epoch, 1);
    assert_eq!(rel_parent.base_local_epoch, 1);
    assert_eq!(rt.session_lease_epoch(), 1);
    assert_eq!(rt.base_local_epoch(), 1);
    assert_eq!(rt.public_whole_view().public_resident_space_count(), 1);

    // 3. FrameBoundary<ChildFrame, ParentFrame>: rejects same-space and non-Undefined pulses,
    //    bridges Undefined -> Unobserved, scrubs child RAM, and latches Suspended(FaultIsolated).
    let boundary = FrameBoundary::<ChildFrame, ParentFrame>::new();
    let path = BoundaryPath::root()
        .push(1, Lacuna::Undefined, 0b01)
        .expect("path");
    let mut non_undef = BoundaryPulse::zeroed();
    non_undef.state_code = pack_pulse_state(LACUNA_CODE_INTERIOR, 1);
    assert_eq!(
        boundary.adapter_undefined_fault(
            &mut rt,
            PathBound::new(path, non_undef),
            SpaceId(1),
            SpaceId(0),
        ),
        Err(FrameBoundaryError::SourceNotUndefined(Lacuna::Interior))
    );

    let mut fault_pulse = BoundaryPulse::zeroed();
    fault_pulse.epoch_id = LogicalEpoch::new(7);
    fault_pulse.state_code = pack_pulse_state(LACUNA_CODE_UNDEFINED, 0);
    fault_pulse.pulse_flags = PULSE_FLAG_FAULT;
    assert_eq!(
        boundary.adapter_undefined_fault(
            &mut rt,
            PathBound::new(path, fault_pulse),
            SpaceId(1),
            SpaceId(1),
        ),
        Err(FrameBoundaryError::SameSpaceTransition(SpaceId(1)))
    );

    let gap = boundary
        .adapter_undefined_fault(
            &mut rt,
            PathBound::new(path, fault_pulse),
            SpaceId(1),
            SpaceId(0),
        )
        .expect("valid child->parent undefined bridge");
    assert_eq!(gap.source_space, SpaceId(1));
    assert_eq!(gap.destination_space, SpaceId(0));
    assert_eq!(gap.destination_lacuna, Lacuna::Unobserved);
    assert_eq!(rt.critical_fault_events().len(), 1);
    assert!(matches!(
        rt.space_operational_status(SpaceId(1)),
        SpaceOperationalStatus::Suspended(_)
    ));
    assert_eq!(rt.public_whole_view().public_resident_space_count(), 0);

    // Anti-DoS latch blocks unconditional auto-resume on SpaceId(1) until explicitly reset.
    let mut hop_blocked = StepBudget::new(2);
    assert_eq!(
        rt.step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &inp,
                query_sig: 0,
                telemetry: &telemetry,
                hop_budget: &mut hop_blocked,
                now_unix_sec: WallClockSec::new(12),
            },
            None,
        )
        .unwrap_err(),
        RuntimeError::SpaceFaultIsolated(SpaceId(1))
    );
    assert!(rt.reset_fault_isolation(SpaceId(1)));
    assert_eq!(
        rt.space_operational_status(SpaceId(1)),
        SpaceOperationalStatus::Active
    );

    // 4. Broadcast-locked in-memory runtime refuses Persistent Release fail-closed, while an
    //    unlocked runtime accepts an affine runtime- and epoch-bound witness (`disk_preserved=false`).
    assert_eq!(
        rt.authorize_persistent_release(SpaceId(1)),
        Err(RuntimeError::BroadcastLockoutActive(SpaceId(1)))
    );
    let mut rt_unlocked = Runtime::new(
        &pub_bp,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        WallClockSec::new(0),
    )
    .expect("unlocked runtime");
    let witness = rt_unlocked
        .authorize_persistent_release(SpaceId(1))
        .expect("authorize persistent release");
    let rel_persist = rt_unlocked
        .release_persistent(witness)
        .expect("persistent release");
    assert!(!rel_persist.disk_preserved);
    assert_eq!(rel_persist.session_lease_epoch, 1);
}

#[test]
fn four_root_domains_inherit_and_gate_active_only_cites_active() {
    // 1. Positive control: all 4 domains, child inheritance, Passive observing Active, and
    //    Active observing Active compile cleanly through both .lmnk and GraphBlueprint.
    let src = r#"
lmnk 1.0
space state_root {
    port p_anchor { slot = 0 role = anchor }
    port p_sub { slot = 1 role = subspace }
}
space state_child {
    parents = state_root:p_sub
    observes = contact_root
}
space contact_root {
    domain = contact
    port p_anchor { slot = 0 role = anchor }
}
space trace_root {
    domain = trace
    port p_anchor { slot = 0 role = anchor }
    port p_sub { slot = 1 role = subspace }
    port p_obs_state { slot = 2 role = timeless }
    port p_obs_contact { slot = 3 role = timeless }
    observes = state_root | contact_root
}
space trace_child {
    parents = trace_root:p_sub
}
space verify_root {
    domain = verify
    port p_anchor { slot = 0 role = anchor }
    port p_obs_trace { slot = 1 role = timeless }
    observes = trace_root
}
"#;
    let (_doc, _bp, graph) = compile_lmnk_source_to_graph(
        src,
        "domains.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("valid 4-root-domain blueprint must compile");
    assert_eq!(graph.root_domain(SpaceId(0)), Some(RootDomain::State));
    assert_eq!(graph.root_domain(SpaceId(1)), Some(RootDomain::State));
    assert_eq!(graph.root_domain(SpaceId(2)), Some(RootDomain::Contact));
    assert_eq!(graph.root_domain(SpaceId(3)), Some(RootDomain::Trace));
    assert_eq!(graph.root_domain(SpaceId(4)), Some(RootDomain::Trace));
    assert_eq!(graph.root_domain(SpaceId(5)), Some(RootDomain::Verify));
    assert_eq!(RootDomain::Trace.keyword(), "trace");
    assert!(RootDomain::Contact.is_active() && RootDomain::Verify.is_passive());

    // 2. Veto control A: Active child under Passive parent fails closed in GateEnvelope.
    let mut passive_parent = make_space("trace_p", None, 0, valid_topo(false));
    passive_parent.root_domain = Some(RootDomain::Trace);
    let mut active_child = make_space("active_c", Some(0), 1, valid_topo(false));
    active_child.root_domain = Some(RootDomain::Contact);
    let bad_parent_err = TopologyGraph::from_blueprint(&GraphBlueprint {
        spaces: vec![passive_parent, active_child],
        cross_links: Vec::new(),
    })
    .unwrap_err();
    assert_eq!(
        bad_parent_err,
        GraphError::ActiveCitesPassiveDomain {
            space_index: 1,
            target_index: 0,
        }
    );

    // 3. Veto control B: Active observer cross-linking to Passive target fails closed.
    let mut active_obs = make_space("state_obs", None, 0, valid_topo(false));
    active_obs.root_domain = Some(RootDomain::State);
    let mut passive_tgt = make_space("verify_tgt", None, 0, valid_topo(false));
    passive_tgt.root_domain = Some(RootDomain::Verify);
    let bad_link_err = TopologyGraph::from_blueprint(&GraphBlueprint {
        spaces: vec![active_obs, passive_tgt],
        cross_links: vec![CrossBoundaryLinkBlueprint {
            observer: 0,
            local_port: 1,
            target: 1,
        }],
    })
    .unwrap_err();
    assert_eq!(
        bad_link_err,
        GraphError::ActiveCitesPassiveDomain {
            space_index: 0,
            target_index: 1,
        }
    );
}
