// name: adapters/shadow/tests/runtime_mirror_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Three-point asymmetric `Shadow` mirror differential E2E (`CELL-31`):
//! 1. Multi-depth `adapters/shadow` public tree with asymmetric non-zero masks, external context
//!    injection, and single-commit `Runtime::step_shadow_public` -> `0x0403` Level-1 container
//!    seal -> `replay_level1_skeleton` 0-bit match proof.
//! 2. Broken-mirror positive controls: 1-bit tamper on `branch_tag` lineage or `ScopeFrame` mask
//!    reliably triggers [`FirstDivergenceCell`].
//! 3. Independent `Lv.0` [`PublicShadowFrame`] reference model check + parallel `ConfinedShadowTree`
//!    0-bit paired-world non-interference (`INV-09`) on public `0x0403` binary bytes.

use liminika_kernel::{
    KernelMode, LANE_FLAG_EGRESS_PATH, LaneSpec, PORT_ROLE_ANCHOR, PORT_ROLE_SUBSPACE,
    PhysicalBoundSpec, PortSpec, ResidualPolicy, SpaceTopology, StepBudget,
};
use liminika_liminal::{
    LACUNA_CODE_EXTERIOR, POLICY_TAG_EGRESS_SINK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET,
    PolicyTag, PublicShadowFrame, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, SHADOW_MAX_BRANCHES,
    ScopeMasks, ShadowBranch, ShadowStatus, TagClause, TemporalKind,
};
use liminika_runtime::{
    CryptoError, DecayUnitSec, GraphBlueprint, HashAlgorithm, NoopStateStore, PageLocator,
    RootDomain, Runtime, SpaceBlueprint, SpaceId, StateSealCipher, StaticTelemetrySource,
    TelemetryScope, TxLifecycleState, WallClockSec, decode_level1_shadow_trace_container,
    encode_level1_shadow_trace_container, replay_level1_skeleton,
};
use liminika_shadow::{
    ConfinedFoldLog, ConfinedSectorTree, ConfinedShadowTree, ContextInjectionQuery,
    ContextProvider, EffectiveLaneKind, ExpansionPolicy, FoldRecord, InjectedContextFrame,
    LaneMountBoard, LocalFrameSpec, MountLaneKind, NodeId, NullContextProvider, ObservationSignal,
    PartitionBudget, PartitionItem, PublicFoldLog, PublicParetoCandidate, PublicSectorTree,
    PublicShadowTree, RouteLineage, SealedConstraintHandle, SectorCoord, SectorEntry,
    ShadowBridgeError, ShadowSearchError, SlotStrategy, UndirectedFragment,
    commit_confined_frontier, commit_public_frontier, derive_budget_from_whole_view,
    evaluate_public_box_pareto, plan_partition, telemetry_from_whole_view,
};

struct MirrorTestCipher;

fn fnv64(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

impl StateSealCipher for MirrorTestCipher {
    fn digest(&self, algo: HashAlgorithm, data: &[u8]) -> [u8; 32] {
        self.digest_chunks(algo, &[data])
    }

    fn digest_chunks(&self, _alg: HashAlgorithm, chunks: &[&[u8]]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (lane, dst) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let mut h = 0x517c_c1b7_2722_0a95u64.wrapping_add((lane as u64).wrapping_mul(0x9e37));
            for c in chunks {
                h = fnv64(h, c);
                h = fnv64(h, &(c.len() as u64).to_le_bytes());
            }
            dst.copy_from_slice(&h.to_le_bytes());
        }
        out
    }

    fn seal_aead_in_place(
        &self,
        _key: &[u8; 32],
        _nonce: &[u8; 24],
        _aad: &[u8],
        _buffer: &mut [u8],
    ) -> Result<[u8; 16], CryptoError> {
        Ok([0u8; 16])
    }

    fn open_aead_in_place(
        &self,
        _key: &[u8; 32],
        _nonce: &[u8; 24],
        _aad: &[u8],
        _buffer: &mut [u8],
        _tag: &[u8; 16],
    ) -> Result<(), CryptoError> {
        Ok(())
    }
}

struct MirrorContextProvider;

impl ContextProvider for MirrorContextProvider {
    fn provide_context(&self, query: &ContextInjectionQuery) -> Option<InjectedContextFrame> {
        if query.confined_zone {
            return Some(InjectedContextFrame {
                frame_digest: 0xC001_CAFE,
                resolved_signal: ObservationSignal {
                    policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
                    restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
                    ..ObservationSignal::interior(0xFACE_0001, 112)
                },
                added_cost: 3,
                scope_overlay: ScopeMasks {
                    focal: 0,
                    read: 0b0001,
                    write: 0,
                },
            });
        }
        Some(InjectedContextFrame {
            frame_digest: 0x7788_99AA,
            resolved_signal: ObservationSignal::interior(0x2244_6688, 116),
            added_cost: 4,
            scope_overlay: ScopeMasks {
                focal: 0,
                read: 0b0010,
                write: 0,
            },
        })
    }
}

fn make_topology(local_only: bool) -> SpaceTopology {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 4;
    topo.ports[0] = PortSpec::new(
        if local_only {
            PolicyTag::new(POLICY_TAG_LOCAL_ONLY | POLICY_TAG_SECRET)
        } else {
            PolicyTag::NONE
        },
        if local_only {
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS
        } else {
            0
        },
        PORT_ROLE_ANCHOR,
    );
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE);
    topo.ports[2] = PortSpec::new(
        if local_only {
            PolicyTag::NONE
        } else {
            PolicyTag::new(POLICY_TAG_EGRESS_SINK)
        },
        0,
        PORT_ROLE_SUBSPACE,
    );
    topo.ports[3] = PortSpec::new(PolicyTag::NONE, 0, PORT_ROLE_SUBSPACE);
    topo.recompute_masks();
    topo.lanes[0] = LaneSpec::new(0b0011, 0b01, 64, 0);
    topo.lanes[1] = LaneSpec::new(
        0b0101,
        0b01,
        64,
        if local_only { 0 } else { LANE_FLAG_EGRESS_PATH },
    );
    topo.lanes[2] = LaneSpec::new(0b1001, 0b01, 64, 0);
    topo.lane_count = 3;
    topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
    topo
}

fn make_blueprint() -> GraphBlueprint {
    let pub_topo = make_topology(false);
    let conf_topo = make_topology(true);
    let bound = [
        PhysicalBoundSpec::new(28_000, 2_000, 2, 16, 40),
        PhysicalBoundSpec::new(28_000, 2_000, 2, 16, 40),
    ];
    let residual = ResidualPolicy::new(KernelMode::Strict, 2, 8, 0);
    let mk_space = |id: u32, name: &str, local_only: bool, topo: SpaceTopology| SpaceBlueprint {
        name: name.to_string(),
        parents: Vec::new(),
        required_parent_mask: 0,
        role_flags: PORT_ROLE_ANCHOR,
        temporal_kind: TemporalKind::Temporal,
        is_local_only: local_only,
        locality_sig_hint: 0x1000 + id,
        space_tag: 1,
        topology: topo,
        bound_specs: bound,
        residual,
        page_locator: PageLocator {
            blueprint_rel: format!("{name}.lmnk"),
            state_rel: None,
        },
        executor_slot: None,
        absence_mode: None,
        root_domain: Some(RootDomain::State),
    };
    GraphBlueprint {
        spaces: vec![
            mk_space(0, "pub_alpha", false, pub_topo),
            mk_space(1, "pub_beta", false, pub_topo),
            mk_space(2, "conf_vault", true, conf_topo),
        ],
        cross_links: Vec::new(),
    }
}

fn make_runtime(bp: &GraphBlueprint) -> Runtime {
    Runtime::new(
        bp,
        Box::new(NoopStateStore),
        16,
        DecayUnitSec::new(60),
        WallClockSec::new(1_700_000_000),
    )
    .expect("runtime")
}

fn run_public_search_and_commit(
    rt: &mut Runtime,
    tel: &StaticTelemetrySource,
) -> (
    liminika_shadow::PublicFrontier,
    liminika_runtime::PublicShadowTurnOutcome,
) {
    let view = rt.whole_view(TelemetryScope::PublicOnly);
    let tel_in = telemetry_from_whole_view(&view, None);
    assert_eq!(tel_in.observed_headroom_q7, None);
    let budget = derive_budget_from_whole_view(&ExpansionPolicy::DEFAULT, &view, None, false)
        .expect("budget from unobserved view");
    assert_eq!(budget.width, 4);
    assert_eq!(budget.depth, 4);
    assert_eq!(budget.slot_strategy, SlotStrategy::SharedSingleSlot);

    let handle = SealedConstraintHandle::try_mint_internal(17, 0x5150_ABCD, 0).expect("handle");
    let root_spec = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0001,
            write: 0b1000,
        },
        signal: ObservationSignal::interior(0x1010_0001, 104),
        base_cost: 30,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let mut tree = PublicShadowTree::try_new(budget, &root_spec, Some(handle)).expect("tree");

    // Depth 1: slot 0 Unobserved -> synchronous ContextProvider injection resolves to Interior.
    let d1_unobs = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0001,
            write: 0b1000,
        },
        signal: ObservationSignal::unobserved(0x2020_0002),
        base_cost: 22,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let n1_0 = tree
        .expand_child(NodeId::ROOT, 0, &d1_unobs, &MirrorContextProvider)
        .expect("n1_0");

    // Depth 1: slot 1 Exterior branch with asymmetric masks (focal=1, read=2, write=4).
    let d1_ext = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0010,
            write: 0b0100,
        },
        signal: ObservationSignal {
            conflict_q7: 44,
            ..ObservationSignal::interior(0x3030_0003, 96)
        },
        base_cost: 12,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let _n1_1 = tree
        .expand_child(NodeId::ROOT, 1, &d1_ext, &NullContextProvider)
        .expect("n1_1");

    // Depth 2 under n1_0: slot 2 clean Interior lower-cost winner.
    let d2_win = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0010,
            write: 0b1000,
        },
        signal: ObservationSignal::interior(0x4040_0004, 120),
        base_cost: 8,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let _n2_2 = tree
        .expand_child(n1_0, 2, &d2_win, &NullContextProvider)
        .expect("n2_2");

    // Intermediate Lv.0 evaluation does NOT mutate Runtime.
    let mid_verdict = tree
        .evaluate_children_lv0(n1_0, false)
        .expect("intermediate lv0");
    assert_eq!(mid_verdict.selected_slot(), Some(2));
    assert_eq!(
        rt.whole_view(TelemetryScope::PublicOnly)
            .public_trace_store()
            .snapshot_records()
            .len(),
        0,
        "intermediate search depth must never touch Runtime"
    );

    let frontier = tree.extract_frontier();
    assert_eq!(frontier.count(), 2);

    // Single commit into Runtime::step_shadow_public.
    let mut hop_budget = StepBudget::new(8);
    let outcome = commit_public_frontier(
        rt,
        &frontier,
        &[SpaceId(0), SpaceId(1)],
        tel,
        &mut hop_budget,
        WallClockSec::new(1_700_000_060),
        None,
    )
    .expect("single public commit");
    (frontier, outcome)
}

#[test]
fn three_point_asymmetric_shadow_mirror_e2e_and_confined_zero_bit_ni() {
    let bp = make_blueprint();
    let tel = StaticTelemetrySource::new([8_000, 8_000]);

    // --- World A: public-only autonomous shadow search + single Runtime commit ---
    let mut rt_a = make_runtime(&bp);
    let (frontier, outcome_a) = run_public_search_and_commit(&mut rt_a, &tel);
    assert_eq!(outcome_a.lifecycle, TxLifecycleState::Active);
    assert_eq!(outcome_a.verdict.status(), ShadowStatus::Evaluated);
    let win_slot = outcome_a.verdict.selected_slot().expect("winner slot");
    let win_cand = frontier.slots()[win_slot as usize].expect("winning candidate");
    let unpacked_lineage = RouteLineage::unpack_branch_tag(outcome_a.verdict.selected_branch_tag())
        .expect("valid packed lineage");
    assert_eq!(unpacked_lineage, win_cand.lineage);
    assert_eq!(unpacked_lineage.depth(), 2);
    assert_eq!(unpacked_lineage.slots(), [0, 2, 0, 0]);
    assert_eq!(unpacked_lineage.context_injected_mask(), 0b0001);
    assert!(unpacked_lineage.is_constraint_active());

    // Point 3a: Independent Lv.0 PublicShadowFrame reference model check (non-circular).
    let mut ref_branches = [ShadowBranch::inactive(); SHADOW_MAX_BRANCHES];
    for (slot_ref, cand_opt) in ref_branches.iter_mut().zip(frontier.slots().iter()) {
        if let Some(c) = cand_opt {
            *slot_ref = ShadowBranch {
                lacuna: c.lacuna,
                flags: 0,
                cost: c.effective_cost,
                branch_tag: c.branch_tag,
            };
        }
    }
    let ref_verdict = PublicShadowFrame::try_new(
        ref_branches,
        frontier.active_mask(),
        frontier.required_mask(),
    )
    .expect("ref frame")
    .select_best();
    assert_eq!(
        outcome_a.verdict.selected_slot(),
        ref_verdict.selected_slot()
    );
    assert_eq!(
        outcome_a.verdict.selected_branch_tag(),
        ref_verdict.selected_branch_tag()
    );
    assert_eq!(
        outcome_a.verdict.selected_cost(),
        ref_verdict.selected_cost()
    );

    // Point 1: Seal 0x0403 Level-1 container -> replay_level1_skeleton proves 0-bit match.
    let bundle_a = rt_a
        .whole_view(TelemetryScope::PublicOnly)
        .to_level1_shadow_trace_bundle();
    assert_eq!(bundle_a.shadow_ingress.len(), 1);
    let wire_a =
        encode_level1_shadow_trace_container(&bundle_a, &MirrorTestCipher).expect("encode 0x0403");
    let replay_ok = replay_level1_skeleton(&bp, &wire_a, &MirrorTestCipher).expect("replay");
    assert!(replay_ok.deterministic_match);
    assert!(replay_ok.first_divergence.is_none());
    assert_eq!(replay_ok.steps_replayed, 1);

    // Point 2: Broken-mirror positive controls (tamper branch_tag and tamper scope mask).
    let (mut tampered_tag_bundle, _) =
        decode_level1_shadow_trace_container(&wire_a, &MirrorTestCipher).expect("decode");
    tampered_tag_bundle.shadow_ingress[0].branches[win_slot as usize].branch_tag ^= 0x0001_0000;
    let wire_bad_tag =
        encode_level1_shadow_trace_container(&tampered_tag_bundle, &MirrorTestCipher)
            .expect("re-encode bad tag");
    let replay_bad_tag =
        replay_level1_skeleton(&bp, &wire_bad_tag, &MirrorTestCipher).expect("replay bad tag");
    assert!(
        !replay_bad_tag.deterministic_match && replay_bad_tag.first_divergence.is_some(),
        "1-bit branch_tag tamper must trigger FirstDivergenceCell"
    );

    let (mut tampered_mask_bundle, _) =
        decode_level1_shadow_trace_container(&wire_a, &MirrorTestCipher).expect("decode 2");
    tampered_mask_bundle.shadow_ingress[0].branches[win_slot as usize].write_mask = 0b0100;
    tampered_mask_bundle.shadow_ingress[0].branches[win_slot as usize].observations[2] =
        tampered_mask_bundle.shadow_ingress[0].branches[win_slot as usize].observations[0];
    tampered_mask_bundle.shadow_ingress[0].branches[win_slot as usize].observations[2]
        .lacuna_code = LACUNA_CODE_EXTERIOR;
    tampered_mask_bundle.shadow_ingress[0].branches[win_slot as usize].observations[2]
        .conflict_q7 = 90;
    let wire_bad_mask =
        encode_level1_shadow_trace_container(&tampered_mask_bundle, &MirrorTestCipher)
            .expect("re-encode bad mask");
    let replay_bad_mask =
        replay_level1_skeleton(&bp, &wire_bad_mask, &MirrorTestCipher).expect("replay bad mask");
    assert!(
        !replay_bad_mask.deterministic_match && replay_bad_mask.first_divergence.is_some(),
        "scope mask + conflict tamper must trigger FirstDivergenceCell"
    );

    // Point 3b: Paired-world 0-bit NI with parallel ConfinedShadowTree commits.
    let mut rt_b = make_runtime(&bp);
    let conf_view = rt_b.whole_view(TelemetryScope::LocalInclusive);
    let conf_budget =
        derive_budget_from_whole_view(&ExpansionPolicy::DEFAULT, &conf_view, None, true)
            .expect("conf budget");
    let conf_root = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0001,
            write: 0b1000,
        },
        signal: ObservationSignal {
            policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
            restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            ..ObservationSignal::interior(0xDEAD_0001, 100)
        },
        base_cost: 15,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let mut conf_tree =
        ConfinedShadowTree::try_new(conf_budget, &conf_root, None).expect("confined tree");
    let conf_unobs = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0001,
            write: 0b1000,
        },
        signal: ObservationSignal::unobserved(0xDEAD_0002),
        base_cost: 10,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let _ = conf_tree
        .expand_child(NodeId::ROOT, 0, &conf_unobs, &MirrorContextProvider)
        .expect("conf child");
    let conf_frontier = conf_tree.extract_frontier();
    let mut conf_hop = StepBudget::new(8);
    let conf_out = commit_confined_frontier(
        &mut rt_b,
        &conf_frontier,
        &[SpaceId(2)],
        &tel,
        &mut conf_hop,
        WallClockSec::new(1_700_000_055),
        None,
    )
    .expect("confined commit");
    assert_eq!(conf_out.lifecycle(), TxLifecycleState::Active);

    let (_, _) = run_public_search_and_commit(&mut rt_b, &tel);
    let bundle_b = rt_b
        .whole_view(TelemetryScope::PublicOnly)
        .to_level1_shadow_trace_bundle();
    let wire_b =
        encode_level1_shadow_trace_container(&bundle_b, &MirrorTestCipher).expect("encode B");
    assert_eq!(
        wire_a, wire_b,
        "confined autonomous shadow tree commits must have 0-bit impact on public 0x0403 wire"
    );
}

#[test]
fn runtime_bridge_fail_closed_veto_and_all_bridge_error_variants() {
    let bp = make_blueprint();
    let mut rt = make_runtime(&bp);
    let tel = StaticTelemetrySource::new([8_000, 8_000]);

    // 1. ShadowBridgeError::Search
    let bad_policy = ExpansionPolicy {
        max_depth: 0,
        ..ExpansionPolicy::DEFAULT
    };
    let view = rt.whole_view(TelemetryScope::PublicOnly);
    assert_eq!(
        derive_budget_from_whole_view(&bad_policy, &view, None, false),
        Err(ShadowBridgeError::Search(ShadowSearchError::InvalidBudget))
    );

    // 2. ShadowBridgeError::EmptyFrontier
    let budget = derive_budget_from_whole_view(&ExpansionPolicy::DEFAULT, &view, None, false)
        .expect("budget");
    let root = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 1,
            read: 1,
            write: 0,
        },
        signal: ObservationSignal::interior(0x1111, 96),
        base_cost: 5,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let mut empty_tree = PublicShadowTree::try_new(budget, &root, None).expect("tree");
    empty_tree.mark_budget_cutoff(NodeId::ROOT).expect("cut");
    let empty_frontier = empty_tree.extract_frontier();
    let mut hop = StepBudget::new(4);
    assert_eq!(
        commit_public_frontier(
            &mut rt,
            &empty_frontier,
            &[SpaceId(0)],
            &tel,
            &mut hop,
            WallClockSec::new(1_700_000_010),
            None,
        )
        .unwrap_err(),
        ShadowBridgeError::EmptyFrontier
    );

    // 3. ShadowBridgeError::TargetSlotCountMismatch
    let live_tree = PublicShadowTree::try_new(budget, &root, None).expect("live");
    let live_frontier = live_tree.extract_frontier();
    assert_eq!(
        commit_public_frontier(
            &mut rt,
            &live_frontier,
            &[],
            &tel,
            &mut hop,
            WallClockSec::new(1_700_000_020),
            None,
        )
        .unwrap_err(),
        ShadowBridgeError::TargetSlotCountMismatch
    );

    // 4. ShadowBridgeError::Runtime (targeting confined SpaceId(2) via public commit fails closed).
    let err = commit_public_frontier(
        &mut rt,
        &live_frontier,
        &[SpaceId(2)],
        &tel,
        &mut hop,
        WallClockSec::new(1_700_000_030),
        None,
    )
    .unwrap_err();
    assert!(matches!(err, ShadowBridgeError::Runtime(_)));

    // 5. ShadowBridgeError::EmptyCandidateScope (AUD-16b): active unmasked candidate with empty
    //    scope mask fails closed before reaching Lv.1 sparse scan.
    let empty_scope_root = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0,
            read: 0,
            write: 0,
        },
        ..root
    };
    let empty_scope_tree =
        PublicShadowTree::try_new(budget, &empty_scope_root, None).expect("empty scope tree");
    let empty_scope_frontier = empty_scope_tree.extract_frontier();
    assert_eq!(
        commit_public_frontier(
            &mut rt,
            &empty_scope_frontier,
            &[SpaceId(0)],
            &tel,
            &mut hop,
            WallClockSec::new(1_700_000_035),
            None,
        )
        .unwrap_err(),
        ShadowBridgeError::EmptyCandidateScope
    );

    // 6. AUD-01: Vetoed required_guard candidate propagates PORT_OBS_FLAG_VETOED through Lv.1 ->
    //    Runtime::stage_slot -> Lv.0 ShadowFrame (Disabled, zero Active commit, matching Lv.0 &
    //    0x0403 offline replay bit-for-bit).
    let mut rt_veto = Runtime::new(
        &bp,
        Box::new(NoopStateStore::new()),
        16,
        DecayUnitSec::DISABLED,
        WallClockSec::new(1_700_000_000),
    )
    .expect("rt_veto");
    let mut vtree = PublicShadowTree::try_new(budget, &root, None).expect("vtree");
    let veto_req = LocalFrameSpec {
        is_required_guard: true,
        is_vetoed: true,
        base_cost: 3,
        ..root
    };
    let clean_peer = LocalFrameSpec {
        base_cost: 8,
        ..root
    };
    let _ = vtree
        .expand_child(NodeId::ROOT, 0, &veto_req, &NullContextProvider)
        .expect("veto child");
    let _ = vtree
        .expand_child(NodeId::ROOT, 1, &clean_peer, &NullContextProvider)
        .expect("clean child");
    let vfront = vtree.extract_frontier();
    let lv0_verdict = vfront.evaluate_lv0().expect("lv0 veto verdict");
    assert_eq!(lv0_verdict.status(), ShadowStatus::Undefined);
    let mut vhop = StepBudget::new(6);
    let vout = commit_public_frontier(
        &mut rt_veto,
        &vfront,
        &[SpaceId(0)],
        &tel,
        &mut vhop,
        WallClockSec::new(1_700_000_040),
        None,
    )
    .expect("vetoed required frontier returns Disabled outcome");
    assert_eq!(vout.lifecycle, TxLifecycleState::Disabled);
    assert!(vout.committed_outcome.is_none());
    assert_eq!(vout.verdict.status(), lv0_verdict.status());
    assert_eq!(vout.verdict.selected_slot(), None);
    assert_eq!(
        vout.verdict.why_rejected_mask(),
        lv0_verdict.why_rejected_mask()
    );
    let vbundle = rt_veto.to_level1_shadow_trace_bundle();
    let vcipher = MirrorTestCipher;
    let vl1 = encode_level1_shadow_trace_container(&vbundle, &vcipher).expect("encode veto L1");
    let vrep = replay_level1_skeleton(&bp, &vl1, &vcipher).expect("replay veto L1");
    assert!(vrep.deterministic_match);
    assert_eq!(vrep.replayed_records, vbundle.base.records);
}

#[test]
fn autonomous_step2b_lanes_pareto_partition_sector_mirrors_zero_bit_0x0403_and_ni() {
    let bp = make_blueprint();
    let tel = StaticTelemetrySource::new([8_000, 8_000]);

    // Derive 3+1 lane mediation verdict from directionless UTF-8 fragments.
    let f_anchor = UndirectedFragment::parse_bytes(b"grid steady anchor route").expect("anchor");
    let f_pull_clean = UndirectedFragment::parse_bytes(b"grid steady").expect("pull clean");
    let f_pull_fric = UndirectedFragment::parse_bytes(b"grid edge drift").expect("pull friction");
    let f_deny = UndirectedFragment::parse_bytes(b"forbidden").expect("deny");

    let mut board_clean = LaneMountBoard::new();
    board_clean
        .mount(MountLaneKind::Anchor, f_anchor)
        .expect("a");
    board_clean
        .mount(MountLaneKind::Pull, f_pull_clean)
        .expect("p");
    board_clean.mount(MountLaneKind::Deny, f_deny).expect("d");
    let verdict_clean = board_clean.derive_mediation(0).expect("clean mediation");

    let mut board_fric = LaneMountBoard::new();
    board_fric
        .mount(MountLaneKind::Anchor, f_anchor)
        .expect("a2");
    board_fric
        .mount(MountLaneKind::Pull, f_pull_fric)
        .expect("p2");
    board_fric.mount(MountLaneKind::Deny, f_deny).expect("d2");
    let verdict_fric = board_fric.derive_mediation(0).expect("fric mediation");

    // Partition 4 lanes into StablePrefix / DynamicTail under SharedSingleSlot.
    let part_items = [
        PartitionItem {
            item_id: 1,
            lane: EffectiveLaneKind::Deny,
            cost: 16,
            content_digest64: f_deny.content_digest64(),
            cache_stable: true,
            priority_rank: 0,
        },
        PartitionItem {
            item_id: 2,
            lane: EffectiveLaneKind::Anchor,
            cost: 24,
            content_digest64: f_anchor.content_digest64(),
            cache_stable: true,
            priority_rank: 0,
        },
        PartitionItem {
            item_id: 3,
            lane: EffectiveLaneKind::Pull,
            cost: 20,
            content_digest64: f_pull_clean.content_digest64(),
            cache_stable: false,
            priority_rank: 0,
        },
    ];
    let part_plan = plan_partition(
        &part_items,
        PartitionBudget {
            total_budget: 80,
            deny_reserved: 16,
            pull_reserved: 20,
            mediate_reserved: 8,
            slot_strategy: SlotStrategy::SharedSingleSlot,
        },
    )
    .expect("partition");
    assert_eq!(part_plan.stable_prefix().len(), 2);

    // Rank candidates via 1-vs-Rest Box-Pareto -> ExternalScoreSlot.
    let sig_a = verdict_clean.to_observation_signal(120);
    let sig_b = verdict_fric.to_observation_signal(96);
    let cand_a = PublicParetoCandidate::try_from_signal(
        1,
        0,
        part_plan.total_cost(),
        &sig_a,
        verdict_clean.mediate_lacuna,
        false,
    )
    .expect("cand a");
    let cand_b = PublicParetoCandidate::try_from_signal(
        2,
        1,
        part_plan.total_cost() + 10,
        &sig_b,
        verdict_fric.mediate_lacuna,
        false,
    )
    .expect("cand b");
    let pareto = evaluate_public_box_pareto(&[cand_b, cand_a]).expect("pareto");
    assert_eq!(pareto.best().expect("best").candidate_id, 1);

    let mut score_a = liminika_shadow::ExternalScoreSlot::NEUTRAL;
    let mut score_b = liminika_shadow::ExternalScoreSlot::NEUTRAL;
    for entry in pareto.ranked() {
        let slot = entry.to_external_score_slot(12, pareto.admitted_count);
        if entry.candidate_id == 1 {
            score_a = slot;
        } else {
            score_b = slot;
        }
    }

    let run_integrated = |rt: &mut Runtime| -> Vec<u8> {
        let view = rt.whole_view(TelemetryScope::PublicOnly);
        let budget = derive_budget_from_whole_view(&ExpansionPolicy::DEFAULT, &view, None, false)
            .expect("budget");
        let root_spec = LocalFrameSpec {
            scope_masks: ScopeMasks {
                focal: 0b0001,
                read: 0b0001,
                write: 0b1000,
            },
            signal: ObservationSignal::interior(part_plan.stable_prefix_digest as u32, 112),
            base_cost: 20,
            is_required_guard: false,
            is_vetoed: false,
            is_masked: false,
            weak_evidence: false,
        };
        let mut tree = PublicShadowTree::try_new(budget, &root_spec, None).expect("tree");
        let spec_a = LocalFrameSpec {
            scope_masks: ScopeMasks {
                focal: 0b0001,
                read: 0b0010,
                write: 0b1000,
            },
            signal: ObservationSignal {
                external_score: score_a,
                ..sig_a
            },
            base_cost: 18,
            is_required_guard: false,
            is_vetoed: false,
            is_masked: false,
            weak_evidence: false,
        };
        let spec_b = LocalFrameSpec {
            scope_masks: ScopeMasks {
                focal: 0b0001,
                read: 0b0010,
                write: 0b0100,
            },
            signal: ObservationSignal {
                external_score: score_b,
                ..sig_b
            },
            base_cost: 18,
            is_required_guard: false,
            is_vetoed: false,
            is_masked: false,
            weak_evidence: false,
        };
        let _ = tree
            .expand_child(NodeId::ROOT, 0, &spec_a, &NullContextProvider)
            .expect("expand a");
        let _ = tree
            .expand_child(NodeId::ROOT, 1, &spec_b, &NullContextProvider)
            .expect("expand b");
        let frontier = tree.extract_frontier();
        let mut hop = StepBudget::new(8);
        let out = commit_public_frontier(
            rt,
            &frontier,
            &[SpaceId(0), SpaceId(1)],
            &tel,
            &mut hop,
            WallClockSec::new(1_700_000_120),
            None,
        )
        .expect("commit");
        assert_eq!(out.lifecycle, TxLifecycleState::Active);
        assert_eq!(out.verdict.status(), ShadowStatus::Evaluated);

        // Record fold outcome into PublicSectorTree & PublicFoldLog.
        let mut sector_tree = PublicSectorTree::new();
        let win_slot = out.verdict.selected_slot().expect("winner");
        let win_cand = frontier.slots()[win_slot as usize].expect("win cand");
        let coord = SectorCoord::from_lineage(win_cand.lineage);
        let _ = sector_tree
            .insert_entry(SectorEntry::from_digest(
                win_cand.branch_tag,
                win_cand.effective_cost,
                win_cand.lacuna,
                1,
            ))
            .expect("sector entry");
        let mut fold_log = PublicFoldLog::new();
        fold_log.push(FoldRecord {
            turn_seq: 1,
            sector_coord: coord,
            branch_tag: win_cand.branch_tag,
            lacuna: win_cand.lacuna,
            effective_cost: win_cand.effective_cost,
            friction_q7: verdict_clean.friction_q7,
            confidence_q7: win_cand.signal.confidence_q7,
            dominated_count: 1,
        });
        assert_eq!(fold_log.len(), 1);

        let bundle = rt
            .whole_view(TelemetryScope::PublicOnly)
            .to_level1_shadow_trace_bundle();
        encode_level1_shadow_trace_container(&bundle, &MirrorTestCipher).expect("encode 0x0403")
    };

    // World A: Public integrated run + 0x0403 Level-1 replay 0-bit match.
    let mut rt_a = make_runtime(&bp);
    let wire_a = run_integrated(&mut rt_a);
    let rep = replay_level1_skeleton(&bp, &wire_a, &MirrorTestCipher).expect("replay");
    assert!(rep.deterministic_match);
    assert!(rep.first_divergence.is_none());
    assert_eq!(rep.steps_replayed, 1);

    // World B: Parallel ConfinedSectorTree + ConfinedFoldLog + ConfinedShadowTree commit -> 0-bit NI.
    let mut rt_b = make_runtime(&bp);
    let mut conf_sector = ConfinedSectorTree::new();
    let _ = conf_sector
        .insert_entry(SectorEntry::from_digest(
            0xCAFE_0001,
            42,
            liminika_liminal::Lacuna::Interior,
            1,
        ))
        .expect("conf sector");
    let mut conf_log = ConfinedFoldLog::new();
    conf_log.push(FoldRecord {
        turn_seq: 1,
        sector_coord: SectorCoord::ROOT,
        branch_tag: 0xDEAD_BEEF,
        lacuna: liminika_liminal::Lacuna::Interior,
        effective_cost: 42,
        friction_q7: 0,
        confidence_q7: 120,
        dominated_count: 0,
    });
    let conf_view = rt_b.whole_view(TelemetryScope::LocalInclusive);
    let conf_budget =
        derive_budget_from_whole_view(&ExpansionPolicy::DEFAULT, &conf_view, None, true)
            .expect("conf budget");
    let conf_root = LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0001,
            write: 0b1000,
        },
        signal: ObservationSignal {
            policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
            restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            ..ObservationSignal::interior(0xBEEF_0001, 100)
        },
        base_cost: 15,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    };
    let conf_tree = ConfinedShadowTree::try_new(conf_budget, &conf_root, None).expect("conf tree");
    let conf_frontier = conf_tree.extract_frontier();
    let mut conf_hop = StepBudget::new(8);
    let _ = commit_confined_frontier(
        &mut rt_b,
        &conf_frontier,
        &[SpaceId(2)],
        &tel,
        &mut conf_hop,
        WallClockSec::new(1_700_000_110),
        None,
    )
    .expect("conf commit");

    let wire_b = run_integrated(&mut rt_b);
    assert_eq!(
        wire_a, wire_b,
        "confined sector/fold/tree activity must have 0-bit impact on public 0x0403 wire"
    );
}
