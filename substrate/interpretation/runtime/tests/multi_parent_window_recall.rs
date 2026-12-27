// name: substrate/interpretation/runtime/tests/multi_parent_window_recall.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Integration verification of multi-parent DAG, window, and recall architectural boundaries:
//! - Multi-parent one-way DAG (`parents = a | b`, `required_parent_mask`), diamond-safe single
//!   visitation across CSR traversal and recursive unfold.
//! - Tree-Borrows width-4 [`ProvenancePin4`] (`ProtectedViolation` vs `Disabled` vs `BaseDrift`)
//!   and `required_parent_mask` fail-closed non-fallback blocking on `step_space` and `Shadow`.
//! - Active/Staging double-buffered `+-4` [`WindowFrame`] with `Undefined`/`FaultIsolated`
//!   short-circuit priority before `Residency Release` and `PublicOnly` 0-bit non-interference.
//! - Zone-separated disposable [`PublicRecallIndex`] and `EA-04` [`ConfinedRecallIndex`] with
//!   `BroadcastProfile` scrub lockout and `0`-bit paired-world non-interference.

use std::collections::BTreeSet;

use liminika_kernel::{
    KernelInput, KernelMode, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE,
    PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology, StepBudget,
    TOPOLOGY_FLAG_ALLOW_BYPASS,
};
use liminika_liminal::{
    BoundaryPath, BoundaryPulse, CLEARANCE_CODE_OBSERVED, LACUNA_CODE_EXTERIOR,
    LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED, LogicalEpoch, POLICY_TAG_LOCAL_ONLY,
    POLICY_TAG_SECRET, PULSE_FLAG_FAULT, PathBound, PolicyTag, PortObservation, Q7_MAX,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, ScopeFrame, ScopeMasks, TemporalKind,
    pack_pulse_state,
};
use liminika_runtime::{
    ChildFrame, ConfinedRecallIndex, DecayUnitSec, FrameBoundary, GraphBlueprint, GraphError,
    MapFilter, NoopStateStore, OverlayError, OverlaySpawnRequest, PageLocator, ParentBinding,
    ParentFrame, ProvenanceAccessMode, PublicRecallIndex, RecallQuery, RootDomain, Runtime,
    RuntimeError, ShadowBranchRequest, ShadowStepRequest, SpaceBlueprint, SpaceId,
    StaticTelemetrySource, StepRequest, TelemetryScope, WallClockSec, WindowFocusError,
    WindowFrame, audit_blueprint, compile_lmnk_source_to_audited_blueprint,
    compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
};

fn undefined_bound_pulse(epoch: u32) -> PathBound<BoundaryPulse> {
    let mut pulse = BoundaryPulse::zeroed();
    pulse.epoch_id = LogicalEpoch::new(epoch);
    pulse.state_code = pack_pulse_state(LACUNA_CODE_UNDEFINED, CLEARANCE_CODE_OBSERVED);
    pulse.pulse_flags = PULSE_FLAG_FAULT;
    PathBound::new(BoundaryPath::root(), pulse)
}

fn make_topo(ports: u8, local_only: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
    topo.port_count = ports;
    let (tag, restrict) = if local_only {
        (
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
        )
    } else {
        (PolicyTag::NONE, 0)
    };
    for (i, slot) in topo.ports.iter_mut().enumerate().take(usize::from(ports)) {
        let role = if i == 0 {
            PORT_ROLE_ANCHOR
        } else {
            PORT_ROLE_SUBSPACE
        };
        *slot = PortSpec::new(tag, restrict, role);
    }
    topo.recompute_masks();
    topo.lane_count = 1;
    let mask = if ports >= 16 {
        u16::MAX
    } else {
        (1u16 << ports) - 1
    };
    topo.lanes[0] = LaneSpec::new(mask, 0b01, 64, LANE_FLAG_BYPASS_OK);
    topo
}

fn nominal_input(sig: u32) -> KernelInput {
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b01,
        read: 0b01,
        write: 0,
    });
    inp.observations[0] = PortObservation {
        locality_sig: sig,
        lacuna_code: LACUNA_CODE_INTERIOR,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    inp
}

fn confined_deviating_input(sig: u32) -> KernelInput {
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b01,
        read: 0b01,
        write: 0,
    });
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

fn fault_input(sig: u32) -> KernelInput {
    let mut inp = KernelInput::empty();
    inp.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b01,
        read: 0b01,
        write: 0,
    });
    inp.external_fault = true;
    inp.observations[0] = PortObservation {
        locality_sig: sig,
        lacuna_code: LACUNA_CODE_UNDEFINED,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    inp
}

fn build_diamond_with_confined_blueprint() -> GraphBlueprint {
    let src = r#"
lmnk 1.0
space root_a {
    domain = state
    sig_hint = 0x10_20_30_40
}
space branch_b {
    parents = root_a
    sig_hint = 0x10_20_30_41
}
space branch_c {
    parents = root_a
    sig_hint = 0x10_20_30_42
}
space join_d {
    parents = branch_b | branch_c
    required_parents = branch_b
    parent_decay_epochs = 4
    sig_hint = 0x10_20_30_43
}
space conf_frozen_parent {
    domain = state
    zone = confined
    sig_hint = 0xAA_BB_CC_DC
}
space conf_root {
    domain = state
    zone = confined
    sig_hint = 0xAA_BB_CC_DD
}
space conf_merge {
    domain = state
    parents = conf_frozen_parent | conf_root
    required_parents = conf_root
    zone = confined
    parent_decay_epochs = 4
    sig_hint = 0xAA_BB_CC_DE
}
"#;
    let (_doc, bp, _aud) = compile_lmnk_source_to_audited_blueprint(
        src,
        "diamond.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile diamond blueprint");
    bp
}

#[test]
fn multi_parent_diamond_dag_single_visit_and_provenance_pin4_lifecycle() {
    let bp = build_diamond_with_confined_blueprint();
    let origin = WallClockSec::new(1_770_000_000);
    let tel = StaticTelemetrySource::new([2_048, 2_048]);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("diamond runtime");

    let root_a = SpaceId(0);
    let branch_b = SpaceId(1);
    let branch_c = SpaceId(2);
    let join_d = SpaceId(3);
    let conf_frozen = SpaceId(4);
    let conf_root = SpaceId(5);
    let conf_merge = SpaceId(6);

    // 1. Multi-parent CSR exact parent ordering, required_parent_mask, and layer_depth.
    assert_eq!(rt.graph().parents(join_d), &[branch_b, branch_c]);
    assert_eq!(rt.graph().required_parent_mask(join_d), 0b01);
    assert_eq!(rt.graph().layer_depth(root_a), 0);
    assert_eq!(rt.graph().layer_depth(branch_b), 1);
    assert_eq!(rt.graph().layer_depth(join_d), 2);
    assert_eq!(rt.graph().parents(conf_merge), &[conf_frozen, conf_root]);
    assert_eq!(rt.graph().required_parent_mask(conf_merge), 0b10);

    // 2. Diamond-safe traversal: zero duplicate visits across All, Subtree, BoundedSubtree, and PublicOnly.
    assert_eq!(rt.graph().public_spaces().len(), 4);
    assert_eq!(rt.public_whole_view().visible_space_count(), 4);
    assert_eq!(
        rt.whole_view(TelemetryScope::LocalInclusive)
            .visible_space_count(),
        7
    );
    for (filter, scope, expected_len) in [
        (MapFilter::All, TelemetryScope::PublicOnly, 4usize),
        (MapFilter::All, TelemetryScope::LocalInclusive, 7usize),
        (
            MapFilter::Subtree(root_a),
            TelemetryScope::PublicOnly,
            4usize,
        ),
        (
            MapFilter::Subtree(root_a),
            TelemetryScope::LocalInclusive,
            4usize,
        ),
        (
            MapFilter::BoundedSubtree {
                root: root_a,
                max_depth: 2,
            },
            TelemetryScope::PublicOnly,
            4usize,
        ),
        (
            MapFilter::Subtree(branch_c),
            TelemetryScope::PublicOnly,
            2usize,
        ),
    ] {
        let list = rt.graph().filter_spaces_scoped(filter, scope);
        let unique: BTreeSet<SpaceId> = list.iter().copied().collect();
        assert_eq!(
            list.len(),
            unique.len(),
            "duplicate visit in {filter:?}/{scope:?}"
        );
        assert_eq!(
            list.len(),
            expected_len,
            "unexpected count in {filter:?}/{scope:?}"
        );
    }

    // Mermaid renders BOTH parent edges into `join_d`.
    let mermaid = rt.public_whole_view().render_static_mermaid(MapFilter::All);
    assert!(mermaid.contains("S1 -->|"));
    assert!(mermaid.contains("S2 -->|"));
    assert!(mermaid.contains("| S3\n"));

    // 3. Recursive unfold across diamond `A -> {B, C} -> D` steps `join_d` strictly ONCE.
    rt.set_max_unfolds_per_parent(4);
    let mut budget = StepBudget::new(16);
    let unfold_out = rt
        .step_space(
            StepRequest {
                focus_id: root_a,
                base_input: &nominal_input(0x10_20_30_40),
                query_sig: 0x10_20_30_40,
                telemetry: &tel,
                hop_budget: &mut budget,
                now_unix_sec: origin.saturating_add_sec(1),
            },
            None,
        )
        .expect("diamond unfold");
    let d_occurrences = unfold_out
        .unfolded_children
        .iter()
        .filter(|u| u.child_id == join_d)
        .count();
    assert_eq!(d_occurrences, 1, "diamond join_d must unfold strictly once");
    assert_eq!(
        rt.public_whole_view()
            .space_epoch_header(join_d)
            .expect("join_d header")
            .local_epoch,
        LogicalEpoch::new(1),
        "join_d local_epoch must increment strictly once during diamond unfold"
    );

    // 4. `ProvenancePin4` PublicOnly isolation & OverlayHandle `Disabled` vs `ProtectedViolation`.
    assert!(
        rt.capture_provenance_pin(conf_merge, TelemetryScope::PublicOnly)
            .is_none(),
        "PublicOnly must never expose ProvenancePin4 for confined space"
    );
    let pub_pin = rt
        .capture_provenance_pin(join_d, TelemetryScope::PublicOnly)
        .expect("public provenance pin");
    assert_eq!(pub_pin.active_mask(), 0b11);
    assert_eq!(pub_pin.slots()[0].space_id(), branch_b);
    assert_eq!(pub_pin.slots()[0].mode(), ProvenanceAccessMode::Protected);
    assert_eq!(pub_pin.slots()[1].space_id(), branch_c);
    assert_eq!(pub_pin.slots()[1].mode(), ProvenanceAccessMode::Frozen);

    // Build enough local boundary strain on `conf_merge` to authorize overlay spawn.
    for tick in 2..=6u64 {
        let mut b = StepBudget::new(4);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: conf_merge,
                    base_input: &confined_deviating_input(0xAA_BB_CC_DE),
                    query_sig: 0xAA_BB_CC_DE,
                    telemetry: &tel,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(tick),
                },
                None,
            )
            .expect("confined strain turn");
    }

    // Spawn overlay #1 anchored at `conf_merge` (`slot 0 = branch_b [Frozen]`, `slot 1 = conf_root [Protected]`).
    let mut spawn_req = OverlaySpawnRequest::for_local_space(conf_merge, 0xAA_BB_CC_DE);
    spawn_req.min_strain_threshold = 0;
    let h_frozen = rt
        .spawn_ephemeral_overlay(spawn_req)
        .expect("spawn h_frozen");
    assert_eq!(h_frozen.biba_pin().active_mask(), 0b11);
    assert_eq!(
        h_frozen.biba_pin().slots()[0].mode(),
        ProvenanceAccessMode::Frozen
    );
    assert_eq!(
        h_frozen.biba_pin().slots()[1].mode(),
        ProvenanceAccessMode::Protected
    );

    // Advance `Frozen` parent `conf_frozen` -> stepping `h_frozen` fails with `ProvenanceDisabled`.
    let mut b_step = StepBudget::new(4);
    let _ = rt
        .step_space(
            StepRequest {
                focus_id: conf_frozen,
                base_input: &confined_deviating_input(0xAA_BB_CC_DC),
                query_sig: 0x99_99_99_99,
                telemetry: &tel,
                hop_budget: &mut b_step,
                now_unix_sec: origin.saturating_add_sec(10),
            },
            None,
        )
        .expect("step frozen parent conf_frozen");
    let err_dis = rt
        .step_ephemeral_overlay(h_frozen, &confined_deviating_input(0xAA_BB_CC_DE), &tel)
        .expect_err("Frozen parent drift must disable overlay");
    match err_dis {
        OverlayError::ProvenanceDisabled(m) => {
            assert_eq!(m.parent_slot, 0);
            assert_eq!(m.parent_id, conf_frozen);
            assert_eq!(m.mode, ProvenanceAccessMode::Frozen);
            assert!(m.observed_epoch > m.pinned_epoch);
        }
        other => panic!("expected ProvenanceDisabled, got {other:?}"),
    }
    assert!(err_dis.to_string().contains("disabled by parent"));
    rt.delete_ephemeral_overlay_state(h_frozen)
        .expect("same-runtime cleanup after drift succeeds");

    // Spawn overlay #2 anchored at `conf_merge` and advance `Protected` parent `conf_root`.
    let h_prot = rt.spawn_ephemeral_overlay(spawn_req).expect("spawn h_prot");
    let mut c_step = StepBudget::new(4);
    let _ = rt
        .step_space(
            StepRequest {
                focus_id: conf_root,
                base_input: &confined_deviating_input(0xAA_BB_CC_DD),
                query_sig: 0x99_99_99_99,
                telemetry: &tel,
                hop_budget: &mut c_step,
                now_unix_sec: origin.saturating_add_sec(11),
            },
            None,
        )
        .expect("step protected parent conf_root");
    let err_prot = rt
        .step_ephemeral_overlay(h_prot, &confined_deviating_input(0xAA_BB_CC_DE), &tel)
        .expect_err("Protected parent drift must trigger ProtectedParentViolation");
    match err_prot {
        OverlayError::ProtectedParentViolation(m) => {
            assert_eq!(m.parent_slot, 1);
            assert_eq!(m.parent_id, conf_root);
            assert_eq!(m.mode, ProvenanceAccessMode::Protected);
            assert!(m.observed_epoch > m.pinned_epoch);
        }
        other => panic!("expected ProtectedParentViolation, got {other:?}"),
    }
    assert!(err_prot.to_string().contains("protected parent"));
}

#[test]
fn required_parent_mask_blocks_child_and_shadow_without_fallback() {
    let bp = build_diamond_with_confined_blueprint();
    let origin = WallClockSec::new(1_770_000_000);
    let tel = StaticTelemetrySource::new([2_048, 2_048]);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("diamond runtime");

    let branch_b = SpaceId(1);
    let branch_c = SpaceId(2);
    let join_d = SpaceId(3);
    let conf_root = SpaceId(5);
    let conf_merge = SpaceId(6);

    // 1. Trigger `Lacuna::Undefined` on required parent `branch_b`.
    let mut b0 = StepBudget::new(4);
    let fault_out = rt
        .step_space(
            StepRequest {
                focus_id: branch_b,
                base_input: &fault_input(0x10_20_30_41),
                query_sig: 0x99_99_99_99,
                telemetry: &tel,
                hop_budget: &mut b0,
                now_unix_sec: origin.saturating_add_sec(1),
            },
            None,
        )
        .expect("fault step on branch_b");
    assert!(fault_out.pulse.is_fault());

    // Direct `step_space(join_d)` MUST fail closed with `RequiredParentUnavailable`.
    let mut b1 = StepBudget::new(4);
    let err_step = rt
        .step_space(
            StepRequest {
                focus_id: join_d,
                base_input: &nominal_input(0x10_20_30_43),
                query_sig: 0x10_20_30_43,
                telemetry: &tel,
                hop_budget: &mut b1,
                now_unix_sec: origin.saturating_add_sec(2),
            },
            None,
        )
        .expect_err("Undefined required parent must block child space");
    assert_eq!(
        err_step,
        RuntimeError::RequiredParentUnavailable {
            space_id: join_d,
            parent_id: branch_b,
        }
    );
    assert!(err_step.to_string().contains("required guard parent"));
    assert_eq!(
        rt.public_whole_view()
            .space_epoch_header(join_d)
            .unwrap()
            .local_epoch,
        LogicalEpoch::ZERO
    );

    // Public width-4 `Shadow` containing `[join_d, branch_c]` MUST NOT fall back to `branch_c`.
    let inp_d = nominal_input(0x10_20_30_43);
    let inp_c = nominal_input(0x10_20_30_42);
    let mut sh_budget = StepBudget::new(4);
    let err_sh = rt
        .step_shadow_public(
            ShadowStepRequest {
                branches: [
                    Some(ShadowBranchRequest {
                        focus_id: join_d,
                        base_input: &inp_d,
                        query_sig: 0x10_20_30_43,
                        cost: 1,
                        branch_tag: 10,
                        masked: false,
                    }),
                    Some(ShadowBranchRequest {
                        focus_id: branch_c,
                        base_input: &inp_c,
                        query_sig: 0x99_99_99_99,
                        cost: 2,
                        branch_tag: 20,
                        masked: false,
                    }),
                    None,
                    None,
                ],
                required_mask: 0b01,
                telemetry: &tel,
                hop_budget: &mut sh_budget,
                now_unix_sec: origin.saturating_add_sec(3),
            },
            None,
        )
        .expect_err(
            "Shadow must fail closed without falling back when required parent is Undefined",
        );
    assert_eq!(
        err_sh,
        RuntimeError::RequiredParentUnavailable {
            space_id: join_d,
            parent_id: branch_b,
        }
    );
    assert_eq!(
        rt.public_whole_view()
            .space_epoch_header(branch_c)
            .unwrap()
            .local_epoch,
        LogicalEpoch::ZERO,
        "fallback branch_c must remain untouched"
    );

    // 2. Also latch `conf_root` as `FaultIsolated` via `FrameBoundary` and verify `conf_merge`
    //    is blocked in both `step_space` and `step_shadow_confined`.
    let _gap = FrameBoundary::<ChildFrame, ParentFrame>::new()
        .adapter_undefined_fault(&mut rt, undefined_bound_pulse(1), conf_root, conf_merge)
        .expect("latch conf_root");
    let mut b2 = StepBudget::new(4);
    let err_conf = rt
        .step_space(
            StepRequest {
                focus_id: conf_merge,
                base_input: &confined_deviating_input(0xAA_BB_CC_DE),
                query_sig: 0xAA_BB_CC_DE,
                telemetry: &tel,
                hop_budget: &mut b2,
                now_unix_sec: origin.saturating_add_sec(4),
            },
            None,
        )
        .expect_err("fault-isolated required parent must block conf_merge");
    assert_eq!(
        err_conf,
        RuntimeError::RequiredParentUnavailable {
            space_id: conf_merge,
            parent_id: conf_root,
        }
    );

    // 3. Fire both new `GraphError` variants directly to maintain 100% monitored error coverage.
    let mut bad_mask_bp = bp.clone();
    bad_mask_bp.spaces[3].required_parent_mask = 0b0100;
    let gm_err = audit_blueprint(&bad_mask_bp).expect_err("invalid required_parent_mask");
    assert!(matches!(
        gm_err,
        GraphError::InvalidRequiredParentMask { .. }
    ));
    assert!(gm_err.to_string().contains("required_parent_mask"));

    let mut ambig_bp = bp;
    ambig_bp.spaces[1].root_domain = Some(RootDomain::State);
    ambig_bp.spaces[2].root_domain = Some(RootDomain::Contact);
    ambig_bp.spaces[3].root_domain = None;
    let amb_err = audit_blueprint(&ambig_bp).expect_err("heterogeneous domain omission");
    assert!(matches!(
        amb_err,
        GraphError::AmbiguousInheritedDomain { .. }
    ));
    assert!(amb_err.to_string().contains("heterogeneous parent domains"));
}

fn build_deep_window_world(confined_count: usize) -> GraphBlueprint {
    let bounds = [
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
    ];
    let res = ResidualPolicy::new(KernelMode::Strict, 2, 8, 0);
    let pub_topo = make_topo(16, false);
    let conf_topo = make_topo(2, true);
    let mk = |name: String, parents: Vec<ParentBinding>, is_local: bool, sig: u32, tag: u16| {
        SpaceBlueprint {
            name,
            parents,
            required_parent_mask: 0,
            role_flags: PORT_ROLE_ANCHOR,
            temporal_kind: TemporalKind::Temporal,
            is_local_only: is_local,
            locality_sig_hint: sig,
            space_tag: tag,
            topology: if is_local { conf_topo } else { pub_topo },
            bound_specs: bounds,
            residual: res,
            page_locator: PageLocator {
                blueprint_rel: "window.lmnk".to_string(),
                state_rel: None,
            },
            executor_slot: None,
            absence_mode: None,
            root_domain: Some(RootDomain::State),
        }
    };

    // Public 10-hop chain S0..S9 plus diamond bypass S3 -> S10 -> S5 (`11` public spaces).
    let mut spaces = Vec::with_capacity(11 + confined_count);
    for i in 0..10usize {
        let parents = if i == 0 {
            Vec::new()
        } else {
            vec![ParentBinding {
                parent: i - 1,
                port: 1,
            }]
        };
        spaces.push(mk(
            format!("pub_s{i}"),
            parents,
            false,
            0x11_22_33_00 | (i as u32),
            (i as u16) + 1,
        ));
    }
    // Diamond side branch S10: child of S3 (port 2), second parent of S5 (added below).
    spaces.push(mk(
        "pub_s10_diamond".to_string(),
        vec![ParentBinding { parent: 3, port: 2 }],
        false,
        0x11_22_33_AA,
        99,
    ));
    spaces[5].parents.push(ParentBinding {
        parent: 10,
        port: 1,
    });

    // Add `confined_count` independent confined spaces (sibling roots so public transitive_tags
    // stay 100% unperturbed across paired worlds 0 vs N).
    for c in 0..confined_count {
        spaces.push(mk(
            format!("conf_{c}"),
            Vec::new(),
            true,
            0xDD_EE_FF_00 | (c as u32),
            500 + (c as u16),
        ));
    }

    GraphBlueprint {
        spaces,
        cross_links: Vec::new(),
    }
}

#[test]
fn window_frame_double_buffer_short_circuit_and_zero_bit_non_interference() {
    let origin = WallClockSec::new(1_770_000_000);
    let tel = StaticTelemetrySource::new([2_048, 2_048]);
    let bp0 = build_deep_window_world(0);
    let bp64 = build_deep_window_world(64);
    let mut rt0 = Runtime::new(
        &bp0,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world 0");
    let mut rt64 = Runtime::new(
        &bp64,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world 64");

    // 1. Focus S5 with radius 4 in both worlds -> exact +-4 neighborhood, zero duplicates, 0-bit NI.
    let tr0 = rt0
        .focus_window_and_release(SpaceId(5), 4, TelemetryScope::PublicOnly)
        .expect("focus S5 world 0");
    let tr64 = rt64
        .focus_window_and_release(SpaceId(5), 4, TelemetryScope::PublicOnly)
        .expect("focus S5 world 64");
    assert_eq!(
        rt0.active_window(TelemetryScope::PublicOnly),
        rt64.active_window(TelemetryScope::PublicOnly),
        "PublicOnly +-4 WindowFrame must have 0-bit non-interference across 0 vs 64 confined spaces"
    );
    assert_eq!(tr0.active_count, 10); // S1..S9 + S10_diamond (excludes S0 at -5)
    assert_eq!(tr64.active_count, 10);
    let win_ids: BTreeSet<SpaceId> = rt0
        .active_window(TelemetryScope::PublicOnly)
        .iter()
        .map(|e| e.space_id)
        .collect();
    assert_eq!(win_ids.len(), 10, "diamond nodes must appear strictly once");
    assert!(
        !win_ids.contains(&SpaceId(0)),
        "S0 at depth -5 must be excluded"
    );
    assert!(win_ids.contains(&SpaceId(1)));
    assert!(win_ids.contains(&SpaceId(9)));
    assert!(win_ids.contains(&SpaceId(10)));
    for e in rt0.active_window(TelemetryScope::PublicOnly) {
        assert!((-4..=4).contains(&e.rel_depth));
    }

    // Make S5 and S9 resident so we can verify short-circuit vs valid Residency Release.
    for sid in [SpaceId(5), SpaceId(9)] {
        let mut b = StepBudget::new(4);
        let _ = rt64
            .step_space(
                StepRequest {
                    focus_id: sid,
                    base_input: &nominal_input(0x11_22_33_00 | sid.0),
                    query_sig: 0xAA_00_00_00,
                    telemetry: &tel,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(1),
                },
                None,
            )
            .expect("make resident");
    }
    let before_win = rt64.active_window(TelemetryScope::PublicOnly).to_vec();
    let before_res = rt64.public_whole_view().public_resident_space_count();
    assert_eq!(before_res, 2);

    // 2. All 4 fail-closed `WindowFocusError` short-circuits MUST leave `active` and residency untouched.
    let e_unk = rt64
        .focus_window_and_release(SpaceId(999), 4, TelemetryScope::PublicOnly)
        .expect_err("unknown focus");
    assert_eq!(e_unk, WindowFocusError::UnknownFocus(SpaceId(999)));
    assert!(!e_unk.to_string().is_empty());

    let e_scope = rt64
        .focus_window_and_release(SpaceId(11), 4, TelemetryScope::PublicOnly)
        .expect_err("confined focus under PublicOnly");
    assert_eq!(
        e_scope,
        WindowFocusError::FocusInaccessibleInScope(SpaceId(11))
    );
    assert!(!e_scope.to_string().is_empty());

    // Latch S2 as FaultIsolated -> short-circuits BEFORE any swap or residency release.
    let _ = FrameBoundary::<ChildFrame, ParentFrame>::new()
        .adapter_undefined_fault(&mut rt64, undefined_bound_pulse(1), SpaceId(2), SpaceId(3))
        .expect("latch S2");
    let e_fi = rt64
        .focus_window_and_release(SpaceId(2), 2, TelemetryScope::PublicOnly)
        .expect_err("fault-isolated focus");
    assert_eq!(e_fi, WindowFocusError::FocusFaultIsolated(SpaceId(2)));
    assert!(!e_fi.to_string().is_empty());

    // Emit `Lacuna::Undefined` on S1 -> short-circuits BEFORE any swap or residency release.
    let mut b_f = StepBudget::new(4);
    let _ = rt64
        .step_space(
            StepRequest {
                focus_id: SpaceId(1),
                base_input: &fault_input(0x11_22_33_01),
                query_sig: 0xAA_00_00_00,
                telemetry: &tel,
                hop_budget: &mut b_f,
                now_unix_sec: origin.saturating_add_sec(2),
            },
            None,
        )
        .expect("fault S1");
    let e_undef = rt64
        .focus_window_and_release(SpaceId(1), 2, TelemetryScope::PublicOnly)
        .expect_err("Undefined focus");
    assert_eq!(e_undef, WindowFocusError::FocusUndefined(SpaceId(1)));
    assert!(!e_undef.to_string().is_empty());

    assert_eq!(
        rt64.active_window(TelemetryScope::PublicOnly),
        before_win.as_slice(),
        "short-circuited focus switches must leave active window intact"
    );
    assert!(
        rt64.resident_state(SpaceId(5), TelemetryScope::PublicOnly)
            .is_some()
    );
    assert!(
        rt64.resident_state(SpaceId(9), TelemetryScope::PublicOnly)
            .is_some()
    );

    // 3. Valid switch to S0 (radius 2 -> {S0, S1, S2}) exits S5 & S9 and triggers RAM-only Residency Release.
    let sw = rt64
        .focus_window_and_release(SpaceId(0), 2, TelemetryScope::PublicOnly)
        .expect("switch to S0");
    assert!(sw.exited_spaces.contains(&SpaceId(5)));
    assert!(sw.exited_spaces.contains(&SpaceId(9)));
    assert!(sw.released_reports.iter().all(|r| r.disk_preserved));
    assert!(
        rt64.resident_state(SpaceId(5), TelemetryScope::PublicOnly)
            .is_none()
    );
    assert!(
        rt64.resident_state(SpaceId(9), TelemetryScope::PublicOnly)
            .is_none()
    );

    // Direct WindowFrame unit accessors (`active_focus` & `clear`).
    let mut standalone = WindowFrame::new(8);
    assert_eq!(standalone.active_focus(), None);
    standalone.clear();
}

#[test]
fn zone_separated_recall_ea04_scrub_and_zero_bit_non_interference() {
    let origin = WallClockSec::new(1_770_000_000);
    let tel = StaticTelemetrySource::new([2_048, 2_048]);
    let bp0 = build_deep_window_world(0);
    let bp64 = build_deep_window_world(64);
    let mut rt0 = Runtime::new(
        &bp0,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world 0");
    let mut rt64 = Runtime::new(
        &bp64,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("world 64");

    // Step and release S5 in both worlds, plus churn confined spaces in World 64 only.
    for rt in [&mut rt0, &mut rt64] {
        let mut b = StepBudget::new(4);
        let _ = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(5),
                    base_input: &nominal_input(0x11_22_33_05),
                    query_sig: 0xAA_00_00_00,
                    telemetry: &tel,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(1),
                },
                None,
            )
            .expect("step S5");
        let _ = rt.release_residency(SpaceId(5)).expect("release S5");
    }
    for c in 0..8u32 {
        let cid = SpaceId(11 + c);
        let mut b = StepBudget::new(4);
        let _ = rt64
            .step_space(
                StepRequest {
                    focus_id: cid,
                    base_input: &confined_deviating_input(0xDD_EE_FF_00 | c),
                    query_sig: 0xAA_00_00_00,
                    telemetry: &tel,
                    hop_budget: &mut b,
                    now_unix_sec: origin.saturating_add_sec(2 + u64::from(c)),
                },
                None,
            )
            .expect("step confined");
        let _ = rt64.release_residency(cid).expect("release confined");
    }

    // 1. 0-bit paired-world non-interference across all PublicRecallIndex queries, counts & RAM.
    assert_eq!(rt0.public_recall_count(), rt64.public_recall_count());
    assert_eq!(
        rt0.public_recall_ram_bytes(),
        rt64.public_recall_ram_bytes(),
        "PublicRecallIndex must allocate strictly 0 B per confined space"
    );
    let bp_256 = build_deep_window_world(256);
    let rt256 = Runtime::new(
        &bp_256,
        Box::new(NoopStateStore::new()),
        8,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("rt256");
    assert_eq!(
        rt0.public_recall_ram_bytes(),
        rt256.public_recall_ram_bytes(),
        "PublicRecallIndex RAM must remain 0-bit invariant between 0 and 256 confined spaces"
    );
    assert_eq!(rt0.public_recall_count(), rt256.public_recall_count());
    let q_sig = RecallQuery::by_locality_sig(0x11_22_33_05, 3, 16);
    let q_tag = RecallQuery::by_space_tag(6, 16);
    let q_id = RecallQuery::by_space_id(SpaceId(5));
    let r0_sig = rt0.recall_public_dormant(q_sig);
    let r64_sig = rt64.recall_public_dormant(q_sig);
    assert_eq!(r0_sig, r64_sig);
    assert_eq!(r0_sig[0].space_id, SpaceId(5));
    assert_eq!(r0_sig[0].matching_bands, 4);
    assert_eq!(
        rt0.recall_public_dormant(q_tag),
        rt64.recall_public_dormant(q_tag)
    );
    assert_eq!(
        rt0.recall_public_dormant(q_id),
        rt64.recall_public_dormant(q_id)
    );

    // 2. ConfinedRecallIndex returns strictly confined dormant spaces inside EA-04 ConfinedRecallBatch.
    let conf_batch = rt64
        .recall_confined_dormant(RecallQuery::by_locality_sig(0xDD_EE_FF_03, 3, 16))
        .expect("confined recall");
    assert_eq!(format!("{conf_batch:?}"), "ConfinedRecallBatch([REDACTED])");
    assert!(!conf_batch.is_empty());
    assert!(!conf_batch.is_empty());
    let conf_hits = conf_batch.entries().to_vec();
    assert_eq!(conf_hits[0].space_id, SpaceId(14));
    assert!(conf_hits.iter().all(|e| e.space_id.0 >= 11));
    drop(conf_batch);

    let empty_pub = PublicRecallIndex::new();
    assert!(empty_pub.is_empty());
    let mut standalone_conf = ConfinedRecallIndex::new();
    assert!(standalone_conf.is_empty());
    assert_eq!(
        format!("{standalone_conf:?}"),
        "ConfinedRecallIndex([REDACTED])"
    );
    standalone_conf.zero_scrub();

    // 3. Disposable rebuild produces identical results with zero resident disruption.
    rt64.rebuild_recall_indices();
    assert_eq!(rt64.recall_public_dormant(q_sig), r64_sig);
    assert_eq!(
        rt64.recall_confined_dormant(RecallQuery::by_locality_sig(0xDD_EE_FF_03, 3, 16))
            .unwrap()
            .entries(),
        conf_hits.as_slice()
    );

    // 4. `lock_broadcast_profile()` immediately zero-scrubs ConfinedRecallIndex and blocks queries.
    let _profile = rt64.lock_broadcast_profile();
    let blocked = rt64
        .recall_confined_dormant(RecallQuery::by_locality_sig(0xDD_EE_FF_03, 2, 4))
        .expect_err("broadcast lockout must deny confined recall");
    assert!(matches!(blocked, RuntimeError::BroadcastLockoutActive(_)));
    assert_eq!(rt64.recall_public_dormant(q_sig), r0_sig);

    // Also verify `examples/spec/multi_parent_dag.lmnk` compiles cleanly through `compile_spec_to_blueprint`.
    let dag_src = include_str!("../../../../examples/spec/multi_parent_dag.lmnk");
    let (doc, _full_bp, full_aud) = compile_lmnk_source_to_audited_blueprint(
        dag_src,
        "multi_parent_dag.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("compile multi_parent_dag.lmnk");
    let det_bp = compile_spec_to_blueprint(
        &doc.detach_local(),
        "multi_parent_dag.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .expect("detached multi_parent_dag");
    let det_aud = audit_blueprint(&det_bp).expect("detached audit");
    assert_eq!(full_aud.public_base_crc32(), det_aud.public_base_crc32());
}

#[test]
fn local_inclusive_window_focus_does_not_evict_public_residency() {
    let origin = WallClockSec::new(1_770_000_000);
    let tel = StaticTelemetrySource::new([2_048, 2_048]);
    let bp = build_deep_window_world(4);
    let mut rt = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        origin,
    )
    .expect("runtime");

    // Step public space S5 so it is resident in public RAM.
    let mut b = StepBudget::new(4);
    let _ = rt
        .step_space(
            StepRequest {
                focus_id: SpaceId(5),
                base_input: &nominal_input(0x11_22_33_05),
                query_sig: 0xAA_00_00_00,
                telemetry: &tel,
                hop_budget: &mut b,
                now_unix_sec: origin.saturating_add_sec(1),
            },
            None,
        )
        .expect("step S5");
    assert!(
        rt.resident_state(SpaceId(5), TelemetryScope::PublicOnly)
            .is_some()
    );
    let pub_traces_before = rt.public_trace_store().total_emitted();
    let pub_recall_before = rt.public_recall_count();

    // First focus LocalInclusive on S5, then move LocalInclusive focus to confined space S11
    // (exiting S5 from `local_window`). S5 MUST remain resident in public RAM with 0 public trace
    // or public recall perturbation (`INV-09`).
    let _ = rt
        .focus_window_and_release(SpaceId(5), 2, TelemetryScope::LocalInclusive)
        .expect("local focus S5");
    let tr = rt
        .focus_window_and_release(SpaceId(11), 2, TelemetryScope::LocalInclusive)
        .expect("local focus confined S11");
    assert!(tr.exited_spaces.contains(&SpaceId(5)));
    assert!(
        rt.resident_state(SpaceId(5), TelemetryScope::PublicOnly)
            .is_some(),
        "LocalInclusive window shift must never evict public space residency"
    );
    assert_eq!(rt.public_trace_store().total_emitted(), pub_traces_before);
    assert_eq!(rt.public_recall_count(), pub_recall_before);
}
