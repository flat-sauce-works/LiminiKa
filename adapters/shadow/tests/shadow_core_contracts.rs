// name: adapters/shadow/tests/shadow_core_contracts.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `Lv.0..2` integration tests for `liminika-shadow` (runs identically under both
//! `--no-default-features` and `--all-features`, `0` OS I/O, `0 float`).

use liminika_core::BoundSummary;
use liminika_liminal::{
    Lacuna, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, RESTRICT_NO_EGRESS,
    ScopeMasks, ShadowError, ShadowStatus,
};
use liminika_shadow::{
    ComposedLocalFrame, ConfinedShadowTree, ContextInjectionQuery, ContextProvider,
    ContinuationAction, ExpansionBudget, ExpansionPolicy, ExternalScoreSlot, HaltReason,
    InjectedContextFrame, LocalFrameSpec, NodeId, NullContextProvider, ObservationSignal,
    PruneReason, PublicShadowTree, RouteDirective, RouteLineage, SHADOW_TREE_MAX_DEPTH,
    SHADOW_TREE_MAX_NODES, SHADOW_TREE_MAX_WIDTH, SealedConstraintHandle, ShadowSearchError,
    SlotStrategy, SynthesisReason, TelemetryHeadroomInput, decide_confined_continuation,
    decide_public_continuation, derive_expansion_budget,
};

struct FixedContextProvider {
    resolved: InjectedContextFrame,
}

impl ContextProvider for FixedContextProvider {
    fn provide_context(&self, query: &ContextInjectionQuery) -> Option<InjectedContextFrame> {
        if query.remaining_nodes == 0 {
            return None;
        }
        Some(self.resolved)
    }
}

fn clean_frame(locality_sig: u32, cost: u32, conflict_q7: u8) -> LocalFrameSpec {
    LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0010,
            write: 0b0100,
        },
        signal: ObservationSignal {
            conflict_q7,
            ..ObservationSignal::interior(locality_sig, 96)
        },
        base_cost: cost,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    }
}

#[test]
fn lacuna_four_way_classification_lineage_packing_and_sealed_constraint_guard() {
    assert_eq!(SHADOW_TREE_MAX_WIDTH, 4);
    assert_eq!(SHADOW_TREE_MAX_DEPTH, 4);
    assert_eq!(SHADOW_TREE_MAX_NODES, 85);

    // 1. Exact 4-way Lacuna <-> RouteDirective bijection.
    let unobs = ObservationSignal::unobserved(0x1000);
    let (l_u, d_u) = unobs.classify(16).expect("unobs");
    assert_eq!(
        (l_u, d_u),
        (Lacuna::Unobserved, RouteDirective::RequestExternalContext)
    );
    assert_eq!(d_u.lacuna(), Lacuna::Unobserved);

    let inter = ObservationSignal::interior(0x2000, 100);
    let (l_i, d_i) = inter.classify(16).expect("interior");
    assert_eq!(
        (l_i, d_i),
        (Lacuna::Interior, RouteDirective::ConfirmSharedAnchor)
    );
    assert_eq!(d_i.lacuna(), Lacuna::Interior);

    let exter = ObservationSignal {
        conflict_q7: 40,
        ..ObservationSignal::interior(0x3000, 100)
    };
    let (l_e, d_e) = exter.classify(16).expect("exterior");
    assert_eq!(
        (l_e, d_e),
        (Lacuna::Exterior, RouteDirective::ExpandBranches)
    );
    assert_eq!(d_e.lacuna(), Lacuna::Exterior);

    let undef = ObservationSignal {
        external_fault: true,
        ..ObservationSignal::interior(0x4000, 100)
    };
    let (l_f, d_f) = undef.classify(16).expect("fault");
    assert_eq!(
        (l_f, d_f),
        (Lacuna::Undefined, RouteDirective::PruneViolation)
    );
    assert_eq!(d_f.lacuna(), Lacuna::Undefined);

    // 2. ExternalScoreSlot neutral vs saturating integer delta.
    assert_eq!(ExternalScoreSlot::NEUTRAL.apply_to_cost(50), 50);
    let bonus = ExternalScoreSlot {
        delta_cost: -20,
        confidence_q7: 64,
        signal_tag: 7,
    };
    assert_eq!(bonus.apply_to_cost(50), 30);
    let penalty = ExternalScoreSlot {
        delta_cost: 25,
        confidence_q7: 128,
        signal_tag: 8,
    };
    assert_eq!(penalty.apply_to_cost(50), 75);

    // 3. SealedConstraintHandle rejects zero ID, unknown tag bits, and UNTRUSTED_IN.
    assert_eq!(
        SealedConstraintHandle::try_mint_internal(0, 0x1234, 0),
        Err(ShadowSearchError::UntrustedConstraintSource)
    );
    assert_eq!(
        SealedConstraintHandle::try_mint_internal(1, 0x1234, POLICY_TAG_UNTRUSTED_IN),
        Err(ShadowSearchError::UntrustedConstraintSource)
    );
    assert_eq!(
        SealedConstraintHandle::try_mint_internal(1, 0x1234, 1 << 4),
        Err(ShadowSearchError::UntrustedConstraintSource)
    );
    let pub_handle = SealedConstraintHandle::try_mint_internal(99, 0xABCD_1234, 0).expect("pub");
    assert_eq!(pub_handle.handle_id(), 99);
    assert_eq!(pub_handle.scope_digest(), 0xABCD_1234);
    assert_eq!(pub_handle.policy_tag(), 0);
    assert!(!pub_handle.is_confined());

    let conf_handle =
        SealedConstraintHandle::try_mint_internal(100, 0x55AA_00FF, POLICY_TAG_SECRET)
            .expect("conf");
    assert!(conf_handle.is_confined());

    // 4. Fixed-width u32 RouteLineage pack/unpack roundtrip and Pathless stripping.
    let root = RouteLineage::root(0x1111_2222, Some(pub_handle));
    assert!(root.is_constraint_active());
    assert_eq!(root.depth(), 0);
    let d1 = root.extend(2, None, 0x3333_4444).expect("d1");
    let d2 = d1.extend(1, Some(0xDEAD_BEEF), 0x5555_6666).expect("d2");
    assert_eq!(d2.depth(), 2);
    assert_eq!(d2.slots(), [2, 1, 0, 0]);
    assert_eq!(d2.context_injected_mask(), 0b0010);
    assert_ne!(d2.origin_digest16(), 0);
    let packed = d2.pack_branch_tag();
    let unpacked = RouteLineage::unpack_branch_tag(packed).expect("unpack");
    assert_eq!(unpacked, d2);
    let pathless = d2.into_pathless_tag(Lacuna::Interior, 0b0111);
    assert_eq!(*pathless.as_ref(), packed);
    assert_eq!(pathless.into_inner(), packed);

    // Invalid wire tags (depth > 4 or non-zero trailing slot) fail closed.
    assert!(RouteLineage::unpack_branch_tag(5 << 8).is_none());
    assert!(RouteLineage::unpack_branch_tag((1 << 8) | (1 << 4)).is_none());

    // ComposedLocalFrame root smoke check.
    let comp = ComposedLocalFrame::compose_root(&clean_frame(0x77, 15, 0), None, 16)
        .expect("compose root");
    assert_eq!(comp.lacuna, Lacuna::Interior);
    assert_eq!(comp.directive, RouteDirective::ConfirmSharedAnchor);
    assert_eq!(comp.scope.focal_mask, 0b0001);
    assert_eq!(comp.scope.read_mask, 0b0010);
    assert_eq!(comp.scope.write_mask, 0b0100);
}

#[test]
fn budget_controller_preserves_unobserved_headroom_and_downgrades_pressure_or_confined() {
    let policy = ExpansionPolicy::default();

    // Unobserved telemetry MUST NOT crush width/depth/chunks, while keeping 1-slot sharing default.
    let unobs_pub = derive_expansion_budget(&policy, TelemetryHeadroomInput::UNOBSERVED, false)
        .expect("unobserved public");
    assert_eq!(unobs_pub.width, 4);
    assert_eq!(unobs_pub.depth, 4);
    assert_eq!(unobs_pub.max_chunks, 16);
    assert_eq!(unobs_pub.slot_strategy, SlotStrategy::SharedSingleSlot);
    assert!(!unobs_pub.confined_degraded);

    // High observed public headroom unlocks MultiSlotParallel.
    let high_pub = derive_expansion_budget(
        &policy,
        TelemetryHeadroomInput {
            observed_headroom_q7: Some(120),
            any_observed_pressure: false,
            bound_summary: None,
        },
        false,
    )
    .expect("high public");
    assert_eq!(
        high_pub.slot_strategy,
        SlotStrategy::MultiSlotParallel { max_slots: 4 }
    );

    // Tight headroom or observed pressure contracts width/depth and forces SharedSingleSlot.
    let tight_pub = derive_expansion_budget(
        &policy,
        TelemetryHeadroomInput {
            observed_headroom_q7: Some(40),
            any_observed_pressure: true,
            bound_summary: None,
        },
        false,
    )
    .expect("tight public");
    assert_eq!(tight_pub.width, 2);
    assert_eq!(tight_pub.depth, 2);
    assert_eq!(tight_pub.slot_strategy, SlotStrategy::SharedSingleSlot);

    // BoundSummary ceiling/fault contracts sharply to width=1, depth=1.
    let severe_pub = derive_expansion_budget(
        &policy,
        TelemetryHeadroomInput {
            observed_headroom_q7: Some(120),
            any_observed_pressure: false,
            bound_summary: Some(BoundSummary {
                min_headroom_q7: 16,
                max_deficit_q7: 112,
                bottleneck_axis: 0,
                any_ceiling_or_fault: 1,
                permit_irreversible: 0,
                reserved: [0; 3],
            }),
        },
        false,
    )
    .expect("severe");
    assert_eq!(severe_pub.width, 1);
    assert_eq!(severe_pub.depth, 1);
    assert_eq!(severe_pub.slot_strategy, SlotStrategy::SharedSingleSlot);

    // Confined zone ALWAYS forces SharedSingleSlot and width/depth <= 2 even at max headroom.
    let high_conf = derive_expansion_budget(
        &policy,
        TelemetryHeadroomInput {
            observed_headroom_q7: Some(128),
            any_observed_pressure: false,
            bound_summary: None,
        },
        true,
    )
    .expect("high confined");
    assert!(high_conf.confined_degraded);
    assert_eq!(high_conf.width, 2);
    assert_eq!(high_conf.depth, 2);
    assert_eq!(high_conf.slot_strategy, SlotStrategy::SharedSingleSlot);
}

#[test]
fn public_tree_zone_isolation_context_injection_promotion_and_continuation_decisions() {
    let pub_budget = derive_expansion_budget(
        &ExpansionPolicy::DEFAULT,
        TelemetryHeadroomInput::UNOBSERVED,
        false,
    )
    .expect("budget");
    let root = clean_frame(0x1010, 10, 0);
    let mut tree = PublicShadowTree::try_new(pub_budget, &root, None).expect("public tree");
    assert_eq!(tree.len(), 1);
    assert!(!tree.is_empty());
    assert_eq!(tree.budget(), pub_budget);

    // Confidential candidate or confidential injected context is rejected atomically.
    let secret_spec = LocalFrameSpec {
        signal: ObservationSignal {
            policy_tag: POLICY_TAG_SECRET,
            ..ObservationSignal::interior(0x9999, 100)
        },
        ..clean_frame(0x9999, 5, 0)
    };
    assert_eq!(
        tree.expand_child(NodeId::ROOT, 0, &secret_spec, &NullContextProvider),
        Err(ShadowSearchError::ZoneContamination)
    );
    assert_eq!(tree.len(), 1);

    let leak_provider = FixedContextProvider {
        resolved: InjectedContextFrame {
            frame_digest: 0xBAD0,
            resolved_signal: ObservationSignal {
                restrict_mask: RESTRICT_NO_EGRESS,
                ..ObservationSignal::interior(0x8888, 100)
            },
            added_cost: 5,
            scope_overlay: ScopeMasks {
                focal: 0,
                read: 0,
                write: 0,
            },
        },
    };
    let unobs_spec = LocalFrameSpec {
        signal: ObservationSignal::unobserved(0x7777),
        ..clean_frame(0x7777, 10, 0)
    };
    assert_eq!(
        tree.expand_child(NodeId::ROOT, 0, &unobs_spec, &leak_provider),
        Err(ShadowSearchError::ZoneContamination)
    );
    assert_eq!(tree.len(), 1);

    // Valid synchronous context injection resolves an Unobserved gap cleanly.
    let good_provider = FixedContextProvider {
        resolved: InjectedContextFrame {
            frame_digest: 0xA1B2_C3D4,
            resolved_signal: ObservationSignal::interior(0x2020, 110),
            added_cost: 4,
            scope_overlay: ScopeMasks {
                focal: 0,
                read: 0b1000,
                write: 0,
            },
        },
    };
    let c0 = tree
        .expand_child(NodeId::ROOT, 0, &unobs_spec, &good_provider)
        .expect("injected child");
    let rec0 = *tree.node(c0).expect("c0 record");
    assert!(rec0.context_injected);
    assert_eq!(rec0.lacuna, Lacuna::Interior);
    assert_eq!(rec0.effective_cost, 14);
    assert_eq!(rec0.scope.read_mask, 0b1010);

    // Weak-evidence avoidance candidate demotes to Unobserved (never sets VETOED) and loses naturally.
    let weak_spec = LocalFrameSpec {
        weak_evidence: true,
        ..clean_frame(0x3030, 1, 0)
    };
    let c1 = tree
        .expand_child(NodeId::ROOT, 1, &weak_spec, &NullContextProvider)
        .expect("weak child");
    let rec1 = tree.node(c1).expect("c1 record");
    assert_eq!(rec1.lacuna, Lacuna::Unobserved);
    assert!(!rec1.is_vetoed);

    // Vetoed non-required candidate is pruned and MUST NEVER enter synthesis inputs.
    let veto_spec = LocalFrameSpec {
        is_vetoed: true,
        ..clean_frame(0x4040, 1, 0)
    };
    let c2 = tree
        .expand_child(NodeId::ROOT, 2, &veto_spec, &NullContextProvider)
        .expect("vetoed child");
    assert_eq!(
        tree.node(c2).expect("c2").prune_reason,
        PruneReason::SecurityVeto
    );

    // Close Interior competitor triggers BoundedSynthesis (strictly excluding c2).
    let close_spec = clean_frame(0x5050, 20, 0);
    let c3 = tree
        .expand_child(NodeId::ROOT, 3, &close_spec, &NullContextProvider)
        .expect("close competitor");
    let lv0_verdict = tree
        .evaluate_children_lv0(NodeId::ROOT, false)
        .expect("lv0 eval");
    assert_eq!(lv0_verdict.selected_slot(), Some(0));

    let frontier = tree.extract_frontier();
    assert_eq!(frontier.count(), 3);
    let plan = decide_public_continuation(&frontier, &pub_budget).expect("public plan");
    match plan.action {
        ContinuationAction::BoundedSynthesis {
            input_slots,
            input_count,
            reason,
        } => {
            assert_eq!(reason, SynthesisReason::CloseCompetition);
            assert_eq!(input_count, 3);
            for slot_opt in input_slots.iter().take(input_count as usize) {
                let s = slot_opt.expect("slot");
                let cand = frontier.slots()[s as usize].expect("cand");
                assert!(!cand.is_vetoed && cand.lacuna != Lacuna::Undefined && !cand.is_masked);
                assert_ne!(cand.node_id, c2);
            }
        }
        other => panic!("expected BoundedSynthesis, got {other:?}"),
    }

    // Mark c3 budget-cutoff and verify clear single Interior winner triggers SpeculativeContinue.
    tree.mark_budget_cutoff(c3).expect("cutoff");
    assert_eq!(
        tree.node(c3).expect("c3").prune_reason,
        PruneReason::BudgetCutoff
    );
    let frontier2 = tree.extract_frontier();
    let plan2 = decide_public_continuation(&frontier2, &pub_budget).expect("speculative plan");
    match plan2.action {
        ContinuationAction::SpeculativeContinue {
            winner_node,
            branch_tag,
            ..
        } => {
            assert_eq!(winner_node, c0);
            assert_eq!(branch_tag, rec0.lineage.pack_branch_tag());
        }
        other => panic!("expected SpeculativeContinue, got {other:?}"),
    }

    // Irreversible Public -> Confined escalation consumes tree by value and downgrades budget.
    let mut conf_tree = tree.promote_to_confined();
    assert!(conf_tree.budget().confined_degraded);
    assert_eq!(
        conf_tree.budget().slot_strategy,
        SlotStrategy::SharedSingleSlot
    );
    assert_eq!(format!("{conf_tree:?}"), "ConfinedShadowTree([REDACTED])");
    let conf_frontier = conf_tree.extract_frontier();
    assert_eq!(format!("{conf_frontier:?}"), "ConfinedFrontier([REDACTED])");
    let conf_plan =
        decide_confined_continuation(&conf_frontier, &conf_tree.budget()).expect("conf plan");
    assert_eq!(
        format!("{conf_plan:?}"),
        "ConfinedContinuationPlan([REDACTED])"
    );
    assert_eq!(conf_plan.verdict().status(), ShadowStatus::Evaluated);
    let _ = conf_tree
        .evaluate_children_lv0(NodeId::ROOT, true)
        .expect("conf lv0");
}

#[test]
fn all_shadow_search_error_variants_and_halt_and_exterior_synthesis_fire_authentically() {
    // 1. InvalidBudget
    let bad_policy = ExpansionPolicy {
        max_width: 0,
        ..ExpansionPolicy::DEFAULT
    };
    assert_eq!(
        derive_expansion_budget(&bad_policy, TelemetryHeadroomInput::UNOBSERVED, false),
        Err(ShadowSearchError::InvalidBudget)
    );
    let bad_budget = ExpansionBudget {
        width: 5,
        depth: 1,
        max_nodes: 10,
        max_chunks: 4,
        slot_strategy: SlotStrategy::SharedSingleSlot,
        early_stop_margin: 10,
        eps_interior_q7: 16,
        confined_degraded: false,
    };
    assert_eq!(
        PublicShadowTree::try_new(bad_budget, &clean_frame(1, 1, 0), None).unwrap_err(),
        ShadowSearchError::InvalidBudget
    );

    // 2. UntrustedConstraintSource
    assert_eq!(
        SealedConstraintHandle::try_mint_internal(7, 1, POLICY_TAG_UNTRUSTED_IN),
        Err(ShadowSearchError::UntrustedConstraintSource)
    );

    // 3. ZoneContamination (on root constraint handle)
    let budget = derive_expansion_budget(
        &ExpansionPolicy::DEFAULT,
        TelemetryHeadroomInput::UNOBSERVED,
        false,
    )
    .expect("budget");
    let local_handle =
        SealedConstraintHandle::try_mint_internal(5, 9, POLICY_TAG_LOCAL_ONLY).expect("local");
    assert_eq!(
        PublicShadowTree::try_new(budget, &clean_frame(1, 1, 0), Some(local_handle)).unwrap_err(),
        ShadowSearchError::ZoneContamination
    );

    // 4. InvalidSignal
    let bad_sig = LocalFrameSpec {
        signal: ObservationSignal {
            pressure_q15: 40_000,
            ..ObservationSignal::interior(1, 96)
        },
        ..clean_frame(1, 1, 0)
    };
    assert_eq!(
        PublicShadowTree::try_new(budget, &bad_sig, None).unwrap_err(),
        ShadowSearchError::InvalidSignal
    );

    // 5. ShadowFrame(ShadowError::ConflictingBranchFlags)
    let conflict_spec = LocalFrameSpec {
        is_vetoed: true,
        is_masked: true,
        ..clean_frame(1, 1, 0)
    };
    assert_eq!(
        PublicShadowTree::try_new(budget, &conflict_spec, None).unwrap_err(),
        ShadowSearchError::ShadowFrame(ShadowError::ConflictingBranchFlags)
    );

    // 6. InvalidParentNode, DepthLimitReached, NodeBudgetExhausted
    let tiny_policy = ExpansionPolicy {
        max_width: 2,
        max_depth: 1,
        max_nodes: 2,
        ..ExpansionPolicy::DEFAULT
    };
    let tiny_budget =
        derive_expansion_budget(&tiny_policy, TelemetryHeadroomInput::UNOBSERVED, false)
            .expect("tiny");
    let mut tree =
        PublicShadowTree::try_new(tiny_budget, &clean_frame(1, 10, 0), None).expect("tiny tree");
    assert_eq!(
        tree.expand_child(
            NodeId::ROOT,
            2,
            &clean_frame(2, 10, 0),
            &NullContextProvider
        ),
        Err(ShadowSearchError::InvalidParentNode)
    );
    let c0 = tree
        .expand_child(
            NodeId::ROOT,
            0,
            &clean_frame(2, 10, 0),
            &NullContextProvider,
        )
        .expect("c0");
    assert_eq!(
        tree.expand_child(c0, 0, &clean_frame(3, 10, 0), &NullContextProvider),
        Err(ShadowSearchError::DepthLimitReached)
    );
    assert_eq!(
        tree.expand_child(
            NodeId::ROOT,
            1,
            &clean_frame(4, 10, 0),
            &NullContextProvider
        ),
        Err(ShadowSearchError::NodeBudgetExhausted)
    );

    // 7. ExteriorFriction synthesis + HaltReason::{RequiredGuardRejected, AllMasked, NoSurviving}
    let mut ext_tree =
        PublicShadowTree::try_new(budget, &clean_frame(1, 10, 32), None).expect("ext tree");
    let _ = ext_tree
        .expand_child(
            NodeId::ROOT,
            0,
            &clean_frame(2, 10, 40),
            &NullContextProvider,
        )
        .expect("e0");
    let _ = ext_tree
        .expand_child(
            NodeId::ROOT,
            1,
            &clean_frame(3, 90, 40),
            &NullContextProvider,
        )
        .expect("e1");
    let ext_plan = decide_public_continuation(&ext_tree.extract_frontier(), &budget).expect("ext");
    assert!(matches!(
        ext_plan.action,
        ContinuationAction::BoundedSynthesis {
            reason: SynthesisReason::ExteriorFriction,
            input_count: 2,
            ..
        }
    ));

    // Required guard fault -> HaltReason::RequiredGuardRejected
    let mut req_tree =
        PublicShadowTree::try_new(budget, &clean_frame(1, 10, 0), None).expect("req tree");
    let bad_req = LocalFrameSpec {
        is_required_guard: true,
        is_vetoed: true,
        ..clean_frame(2, 10, 0)
    };
    let _ = req_tree
        .expand_child(NodeId::ROOT, 0, &bad_req, &NullContextProvider)
        .expect("req veto");
    let _ = req_tree
        .expand_child(NodeId::ROOT, 1, &clean_frame(3, 5, 0), &NullContextProvider)
        .expect("clean");
    let req_plan = decide_public_continuation(&req_tree.extract_frontier(), &budget).expect("req");
    assert_eq!(
        req_plan.action,
        ContinuationAction::HaltFailClosed {
            reason: HaltReason::RequiredGuardRejected,
        }
    );

    // All masked -> HaltReason::AllMasked
    let mut mask_tree =
        PublicShadowTree::try_new(budget, &clean_frame(1, 10, 0), None).expect("mask tree");
    let masked = LocalFrameSpec {
        is_masked: true,
        ..clean_frame(2, 10, 0)
    };
    let _ = mask_tree
        .expand_child(NodeId::ROOT, 0, &masked, &NullContextProvider)
        .expect("masked");
    let mask_plan =
        decide_public_continuation(&mask_tree.extract_frontier(), &budget).expect("mask");
    assert_eq!(
        mask_plan.action,
        ContinuationAction::HaltFailClosed {
            reason: HaltReason::AllMasked,
        }
    );

    // Confined tree direct construction + empty frontier -> HaltReason::NoSurvivingCandidates
    let mut cut_tree =
        PublicShadowTree::try_new(budget, &clean_frame(1, 10, 0), None).expect("cut tree");
    cut_tree.mark_budget_cutoff(NodeId::ROOT).expect("cut root");
    let cut_plan = decide_public_continuation(&cut_tree.extract_frontier(), &budget).expect("cut");
    assert_eq!(
        cut_plan.action,
        ContinuationAction::HaltFailClosed {
            reason: HaltReason::NoSurvivingCandidates,
        }
    );

    let conf_budget = derive_expansion_budget(
        &ExpansionPolicy::DEFAULT,
        TelemetryHeadroomInput::UNOBSERVED,
        true,
    )
    .expect("conf budget");
    let conf_tree =
        ConfinedShadowTree::try_new(conf_budget, &clean_frame(1, 10, 0), None).expect("conf tree");
    assert_eq!(conf_tree.len(), 1);
    assert!(!conf_tree.is_empty());
}
