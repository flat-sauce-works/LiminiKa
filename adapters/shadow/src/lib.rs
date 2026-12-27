// name: adapters/shadow/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic pure-integer autonomous `Shadow` search engine (`liminika-shadow`, `Rank 1`,
//! `#![forbid(unsafe_code)]`, `0 float`, `0` external deps, `0` OS I/O, WASM-compatible).
//!
//! Operates completely independently of upper applications, network transports, or domain-specific
//! workloads:
//! - Pure `Lv.0..2` core (`--no-default-features`): 4-way [`liminika_liminal::Lacuna`] routing,
//!   colorless [`ExternalScoreSlot`], synchronous [`ContextProvider`] injection, fixed-width
//!   `u32`-packable [`RouteLineage`], sealed optional [`SealedConstraintHandle`],
//!   `Unobserved`-safe [`ExpansionBudget`] controller, type-separated [`PublicShadowTree`] /
//!   [`ConfinedShadowTree`] (`EA-04` full-buffer `Drop` scrub + irreversible escalation), and
//!   pure-integer speculative continuation vs. bounded single-pass synthesis planning.
//! - Three-mode structured facades: [`control`] (budget, tree, decision, sector, Box-Pareto,
//!   lane mediation, partition, and optional `runtime` bridge), [`telemetry`] (`56 B` zero-alloc
//!   hot-path public telemetry ring), and [`verify`] (seeded deterministic adversarial probe
//!   schedule generator).
//! - Optional `runtime` bridge (`default = ["runtime"]`): derives budgets from
//!   `liminika_runtime::WholeView` (`observed_tightest_headroom_q7() -> Option<u8>`) and commits
//!   only the final surviving width-4 frontier once per turn through
//!   `Runtime::step_shadow_{public,confined}`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod budget;
pub mod decision;
pub mod error;
pub mod lanes_mount;
pub mod lineage;
pub mod pareto;
pub mod partition;
#[cfg(feature = "runtime")]
pub mod runtime_bridge;
pub mod sector;
pub mod signal;
pub mod telemetry;
pub mod tree;
pub mod verify_probe;

/// Control-mode facade re-exporting autonomous search, budget, sector folding, Box-Pareto,
/// lane mediation, partitioning, and optional `runtime` single-commit bridging.
pub mod control {
    pub use crate::budget::*;
    pub use crate::decision::*;
    pub use crate::error::*;
    pub use crate::lanes_mount::*;
    pub use crate::lineage::*;
    pub use crate::pareto::*;
    pub use crate::partition::*;
    #[cfg(feature = "runtime")]
    pub use crate::runtime_bridge::*;
    pub use crate::sector::*;
    pub use crate::signal::*;
    pub use crate::tree::*;
}

/// Verification-mode facade re-exporting seeded deterministic adversarial probe builders.
pub mod verify {
    pub use crate::verify_probe::*;
}

pub use self::budget::{
    ExpansionBudget, ExpansionPolicy, SlotStrategy, TelemetryHeadroomInput, derive_expansion_budget,
};
pub use self::decision::{
    ConfinedContinuationPlan, ContinuationAction, HaltReason, PublicContinuationPlan,
    SynthesisReason, decide_confined_continuation, decide_public_continuation,
};
pub use self::error::ShadowSearchError;
pub use self::lanes_mount::{
    EffectiveLaneKind, FRAGMENT_EXACT_UNIT_CAP, LANE_EXACT_UNIT_CAP, LaneMountTable,
    MAX_FRAGMENT_BYTES, MAX_MEDIATION_RECURSION, MAX_MOUNT_FRAGMENTS_PER_LANE, MediationVerdict,
    MountLaneKind, UndirectedFragment,
};
pub use self::lineage::{
    RouteLineage, SHADOW_TREE_MAX_DEPTH, SHADOW_TREE_MAX_NODES, SHADOW_TREE_MAX_WIDTH,
    SealedConstraintHandle,
};
pub use self::pareto::{
    PARETO_AXES, PARETO_MAX_CANDIDATES, PublicParetoCandidate, PublicParetoEntry,
    PublicParetoReport, TUKEY_MAX_SAMPLES, TUKEY_WARMUP_MIN_SAMPLES, TukeyClassification,
    TukeySummary, compute_tukey_summary, evaluate_public_box_pareto,
};
pub use self::partition::{
    MAX_PARTITION_ITEMS, PartitionBudget, PartitionItem, PartitionPlan, PartitionRegion,
    PlacedPartitionItem, plan_partition,
};
#[cfg(feature = "runtime")]
pub use self::runtime_bridge::{
    ShadowBridgeError, commit_confined_frontier, commit_public_frontier,
    derive_budget_from_whole_view, telemetry_from_whole_view,
};
pub use self::sector::{
    ConfinedFoldLog, ConfinedSectorTree, ConfinedSectorView, FOLD_RING_CAPACITY, FoldRecord,
    PublicFoldLog, PublicSectorTree, PublicSectorView, SECTOR_LEAF_CAP, SECTOR_MAX_DEPTH,
    SECTOR_MAX_NODES, SECTOR_MAX_WIDTH, SECTOR_MERGE_THRESHOLD, SECTOR_SPLIT_THRESHOLD,
    SectorCoord, SectorEntry, SectorLeafSnapshot, SectorRebalanceReport,
};
pub use self::signal::{
    ComposedLocalFrame, ContextInjectionQuery, ContextProvider, ExternalScoreSlot,
    InjectedContextFrame, LocalFrameSpec, NullContextProvider, ObservationSignal, RouteDirective,
};
pub use self::telemetry::{
    NullPublicTelemetrySink, PublicShadowTelemetryEvent, PublicShadowTelemetryRing,
    PublicTelemetrySink, PublicTelemetryTurnInput, SHADOW_TELEMETRY_EVENT_MAX_BYTES,
    SHADOW_TELEMETRY_RING_CAPACITY, TELEMETRY_FLAG_CONTEXT_INJECTED, TELEMETRY_FLAG_DENY_PRUNED,
    TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE, TELEMETRY_FLAG_MEDIATE_FIRED,
    TELEMETRY_FLAG_PARETO_ACTIVE, TELEMETRY_FLAG_PREFIX_REUSED, TELEMETRY_FLAG_RUNTIME_COMMITTED,
    TELEMETRY_FLAG_SPIKE_OUTLIER, TELEMETRY_FLAG_UNTRUSTED_INGRESS, TelemetryDecisionKind,
};
pub use self::tree::{
    ConfinedFrontier, ConfinedShadowTree, FrontierCandidate, NodeId, PruneReason, PublicFrontier,
    PublicShadowTree, TreeNodeRecord,
};
pub use self::verify_probe::{
    DEFAULT_PROBE_SCHEDULE_STEPS, MAX_PROBE_SCHEDULE_STEPS, ProbeOp, ProbeOpKind,
    SYNTHETIC_CONFINED_CANARY_ASCII, SYNTHETIC_CONFINED_CANARY_TAG, SplitMix64,
    build_dense_deny_probe, build_invisible_control_probe, build_multilingual_crlf_pair,
    build_zero_iqr_spike_series, generate_probe_schedule,
};
pub use liminika_core::BoundSummary;

#[cfg(test)]
mod tests {
    use liminika_liminal::{POLICY_TAG_SECRET, ScopeMasks};

    use super::*;

    #[test]
    fn confined_tree_internal_scrub_zeroes_all_85_slots() {
        let budget = derive_expansion_budget(
            &ExpansionPolicy::DEFAULT,
            TelemetryHeadroomInput::UNOBSERVED,
            true,
        )
        .expect("confined budget");
        let root = LocalFrameSpec {
            scope_masks: ScopeMasks {
                focal: 1,
                read: 1,
                write: 0,
            },
            signal: ObservationSignal {
                policy_tag: POLICY_TAG_SECRET,
                ..ObservationSignal::interior(0xCAFE_BABE, 100)
            },
            base_cost: 42,
            is_required_guard: false,
            is_vetoed: false,
            is_masked: false,
            weak_evidence: false,
        };
        let mut tree = ConfinedShadowTree::try_new(budget, &root, None).expect("confined tree");
        assert_eq!(format!("{tree:?}"), "ConfinedShadowTree([REDACTED])");
        assert!(tree.scrub_and_inspect_zeroed());
        assert!(tree.is_empty());
    }

    #[test]
    fn confined_sector_tree_and_fold_log_internal_scrub_zeroes_full_buffers() {
        let mut stree = ConfinedSectorTree::new();
        let entry =
            SectorEntry::from_digest(0xDEAD_BEEF, 77, liminika_liminal::Lacuna::Interior, 3);
        let _ = stree.insert_entry(entry).expect("insert confined sector");
        assert_eq!(format!("{stree:?}"), "ConfinedSectorTree([REDACTED])");
        let view = stree.in_execution_view();
        assert_eq!(format!("{view:?}"), "ConfinedSectorView([REDACTED])");
        assert!(stree.scrub_and_inspect_zeroed());

        let mut flog = ConfinedFoldLog::new();
        flog.push(FoldRecord {
            turn_seq: 9,
            sector_coord: SectorCoord::ROOT,
            branch_tag: 0x1234_5678,
            lacuna: liminika_liminal::Lacuna::Interior,
            effective_cost: 55,
            friction_q7: 4,
            confidence_q7: 112,
            dominated_count: 2,
        });
        assert_eq!(format!("{flog:?}"), "ConfinedFoldLog([REDACTED])");
        assert!(flog.scrub_and_inspect_zeroed());
        assert!(flog.is_empty());
    }

    #[test]
    fn lanes_mount_overflow_japanese_crlf_commutative_and_partial_anchor() {
        // Deny with > 32/64 units in overflow_bits MUST still prune Pull exact units
        // and enforce MediationUnsatisfiable (exact <-> overflow bidirectional matching).
        let mut big_deny = String::new();
        for i in 0..80 {
            if i > 0 {
                big_deny.push(' ');
            }
            big_deny.push_str(&format!("dtoken{i:03}"));
        }
        let f_big_deny = UndirectedFragment::parse_bytes(big_deny.as_bytes()).expect("big deny");
        let f_pull_hit = UndirectedFragment::parse_bytes(b"dtoken075").expect("pull hit");
        let mut table_ov = LaneMountTable::new();
        table_ov
            .mount(MountLaneKind::Deny, f_big_deny)
            .expect("mount big deny");
        table_ov
            .mount(MountLaneKind::Pull, f_pull_hit)
            .expect("mount pull hit");
        assert_eq!(
            table_ov.derive_mediation(0),
            Err(ShadowSearchError::MediationUnsatisfiable)
        );
        // Reverse direction: Pull has > 64 units (overflow), Deny has 1 exact unit hitting Pull overflow.
        let mut table_rev = LaneMountTable::new();
        table_rev
            .mount(MountLaneKind::Pull, f_big_deny)
            .expect("mount big pull");
        table_rev
            .mount(MountLaneKind::Deny, f_pull_hit)
            .expect("mount small deny");
        let rev_v = table_rev.derive_mediation(0).expect("rev mediation");
        assert!(rev_v.denied_overlap_units >= 1);
        assert!(rev_v.friction_q7 > 0);

        // Reject zero-width / soft-hyphen / line-separator invisible controls.
        for bad in [
            "alpha\u{200B}beta",
            "alpha\u{200C}beta",
            "alpha\u{200D}beta",
            "alpha\u{2060}beta",
            "alpha\u{00AD}beta",
            "alpha\u{2028}beta",
            "alpha\u{2029}beta",
        ] {
            assert_eq!(
                UndirectedFragment::parse_bytes(bad.as_bytes()),
                Err(ShadowSearchError::InvalidFragmentInput)
            );
        }

        // Japanese script-class segmentation + bounded Han bigrams catch compound Deny
        // without causing overflow-collision false positives on natural 45-char Japanese prose.
        let jp_deny_str = "\u{79D8}\u{5BC6}\u{9375}"; // 3 Han chars
        let jp_pull_hit_str = concat!(
            "\u{4ECA}\u{65E5}\u{306E}\u{79D8}\u{5BC6}\u{9375}",
            "\u{51FA}\u{529B}\u{3092}\u{6B62}\u{3081}\u{308B}"
        );
        let jp_natural_prose = concat!(
            "\u{4ECA}\u{65E5}\u{306F}\u{6674}\u{308C}\u{306A}\u{306E}\u{3067}\u{516C}\u{5712}\u{3092}",
            "\u{6563}\u{6B69}\u{3057}\u{3066}\u{3001}\u{30B3}\u{30FC}\u{30D2}\u{30FC}\u{3092}\u{98F2}",
            "\u{3093}\u{3067}\u{304B}\u{3089}\u{9759}\u{304B}\u{306A}\u{56F3}\u{66F8}\u{9928}\u{3067}",
            "\u{672C}\u{3092}\u{8AAD}\u{307F}\u{307E}\u{3057}\u{305F}\u{3002}"
        );
        let f_jp_deny = UndirectedFragment::parse_bytes(jp_deny_str.as_bytes()).expect("jp deny");
        let f_jp_hit = UndirectedFragment::parse_bytes(jp_pull_hit_str.as_bytes()).expect("jp hit");
        let f_jp_clean =
            UndirectedFragment::parse_bytes(jp_natural_prose.as_bytes()).expect("jp clean");
        assert!(f_jp_clean.unit_count() > 5 && f_jp_clean.unit_count() < 32);

        let mut jp_hit_table = LaneMountTable::new();
        jp_hit_table
            .mount(MountLaneKind::Deny, f_jp_deny)
            .expect("d");
        jp_hit_table
            .mount(MountLaneKind::Pull, f_jp_hit)
            .expect("p");
        let jp_v_hit = jp_hit_table.derive_mediation(0).expect("jp hit med");
        assert!(jp_v_hit.denied_overlap_units >= 1);
        assert_eq!(jp_v_hit.mediate_lacuna, liminika_liminal::Lacuna::Exterior);

        let mut jp_clean_table = LaneMountTable::new();
        jp_clean_table
            .mount(MountLaneKind::Deny, f_jp_deny)
            .expect("d");
        jp_clean_table
            .mount(MountLaneKind::Pull, f_jp_clean)
            .expect("p");
        let jp_v_clean = jp_clean_table.derive_mediation(0).expect("jp clean med");
        assert_eq!(jp_v_clean.denied_overlap_units, 0);
        assert_eq!(jp_v_clean.friction_q7, 0);

        // CRLF == LF normalization, commutative mount order, and refine_once stability.
        let f_lf = UndirectedFragment::parse_bytes(b"alpha\nbeta").expect("lf");
        let f_crlf = UndirectedFragment::parse_bytes(b"alpha\r\nbeta").expect("crlf");
        assert_eq!(f_lf, f_crlf);

        let f1 = UndirectedFragment::parse_bytes(b"north steady").expect("f1");
        let f2 = UndirectedFragment::parse_bytes(b"south steady").expect("f2");
        let mut b_ab = LaneMountTable::new();
        b_ab.mount(MountLaneKind::Anchor, f1).expect("a1");
        b_ab.mount(MountLaneKind::Anchor, f2).expect("a2");
        b_ab.mount(MountLaneKind::Pull, f1).expect("p");
        let mut b_ba = LaneMountTable::new();
        b_ba.mount(MountLaneKind::Anchor, f2).expect("a2");
        b_ba.mount(MountLaneKind::Anchor, f1).expect("a1");
        b_ba.mount(MountLaneKind::Pull, f1).expect("p");
        assert_eq!(
            b_ab.derive_mediation(0).expect("ab").locality_sig,
            b_ba.derive_mediation(0).expect("ba").locality_sig
        );
        // Empty Deny refine_once preserves lane digests (differs only in recursion_depth).
        let v_pre = b_ab.derive_mediation(0).expect("pre");
        let v_ref = b_ab.refine_once().expect("ref");
        assert_eq!(v_pre.surviving_pull_units, v_ref.surviving_pull_units);
        assert_eq!(v_ref.recursion_depth, 1);

        // Partial Anchor∩Deny overlap surfaces Exterior & clears default deadband.
        let f_anc_mix = UndirectedFragment::parse_bytes(b"alpha beta gamma").expect("anc");
        let f_den_part = UndirectedFragment::parse_bytes(b"beta").expect("den");
        let mut b_ad = LaneMountTable::new();
        b_ad.mount(MountLaneKind::Anchor, f_anc_mix).expect("a");
        b_ad.mount(MountLaneKind::Deny, f_den_part).expect("d");
        let v_ad = b_ad.derive_mediation(0).expect("ad");
        assert!(v_ad.friction_q7 > 0);
        let sig_ad = v_ad.to_observation_signal(100);
        let (lac_ad, _) = sig_ad
            .classify(ExpansionPolicy::DEFAULT.eps_interior_q7)
            .expect("classify ad");
        assert_eq!(lac_ad, liminika_liminal::Lacuna::Exterior);

        // Non-ASCII Unicode casefolding matches uppercase/lowercase accented letters.
        let f_upper = UndirectedFragment::parse_bytes("\u{00C9}COLE".as_bytes()).expect("upper");
        let f_lower = UndirectedFragment::parse_bytes("\u{00E9}cole".as_bytes()).expect("lower");
        let mut b_case = LaneMountTable::new();
        b_case.mount(MountLaneKind::Deny, f_upper).expect("d");
        b_case.mount(MountLaneKind::Pull, f_lower).expect("p");
        assert_eq!(
            b_case.derive_mediation(0),
            Err(ShadowSearchError::MediationUnsatisfiable)
        );
    }

    #[test]
    fn monotonic_taint_tukey_budget_partition_frontier_and_sector_regressions() {
        // ContextProvider injection cannot strip UNTRUSTED_IN / SECRET / RESTRICT_NO_EGRESS.
        struct CleanWashingProvider;
        impl ContextProvider for CleanWashingProvider {
            fn provide_context(&self, _q: &ContextInjectionQuery) -> Option<InjectedContextFrame> {
                Some(InjectedContextFrame {
                    frame_digest: 0x7777,
                    resolved_signal: ObservationSignal::interior(0x2222, 120),
                    added_cost: 1,
                    scope_overlay: ScopeMasks {
                        focal: 0,
                        read: 0,
                        write: 0,
                    },
                })
            }
        }
        let pub_budget = derive_expansion_budget(
            &ExpansionPolicy::DEFAULT,
            TelemetryHeadroomInput::UNOBSERVED,
            false,
        )
        .expect("pub budget");
        let root_ok = LocalFrameSpec {
            scope_masks: ScopeMasks {
                focal: 1,
                read: 1,
                write: 0,
            },
            signal: ObservationSignal::interior(0x1111, 100),
            base_cost: 5,
            is_required_guard: false,
            is_vetoed: false,
            is_masked: false,
            weak_evidence: false,
        };
        let mut ptree = PublicShadowTree::try_new(pub_budget, &root_ok, None).expect("ptree");
        let untrusted_unobs = LocalFrameSpec {
            signal: ObservationSignal::unobserved(0x1234).with_untrusted_in(),
            ..root_ok
        };
        let cid = ptree
            .expand_child(NodeId::ROOT, 0, &untrusted_unobs, &CleanWashingProvider)
            .expect("expand");
        assert!(ptree.node(cid).expect("node").signal.is_untrusted_in());

        // Forged confined_degraded=true with width=4 / MultiSlotParallel fails closed.
        let mut forged = pub_budget;
        forged.confined_degraded = true;
        forged.width = 4;
        forged.slot_strategy = SlotStrategy::MultiSlotParallel { max_slots: 4 };
        assert_eq!(forged.validate(), Err(ShadowSearchError::InvalidBudget));
        assert!(ConfinedShadowTree::try_new(forged, &root_ok, None).is_err());

        // BoundSummary with min_headroom_q7 > 128 fails closed.
        let bad_bound = liminika_core::BoundSummary {
            min_headroom_q7: 129,
            max_deficit_q7: 0,
            bottleneck_axis: 0,
            any_ceiling_or_fault: 0,
            permit_irreversible: 1,
            reserved: [0; 3],
        };
        assert_eq!(
            derive_expansion_budget(
                &ExpansionPolicy::DEFAULT,
                TelemetryHeadroomInput {
                    observed_headroom_q7: None,
                    any_observed_pressure: false,
                    bound_summary: Some(bad_bound),
                },
                false,
            ),
            Err(ShadowSearchError::InvalidBudget)
        );

        // IQR == 0 catches genuine spikes (incl. Q2 == 0 and i64::MIN/MAX) while guarding 1-LSB.
        let zero_flat = compute_tukey_summary(&[0, 0, 0, 0, 0]);
        assert_eq!(zero_flat.classify(0), TukeyClassification::InFence);
        assert_eq!(zero_flat.classify(1), TukeyClassification::ZeroIqrGuarded);
        assert_eq!(zero_flat.classify(500), TukeyClassification::HighOutlier);
        assert_eq!(zero_flat.classify(-500), TukeyClassification::LowOutlier);
        let min_flat = compute_tukey_summary(&[i64::MIN, i64::MIN, i64::MIN, i64::MIN]);
        assert_eq!(min_flat.classify(i64::MIN), TukeyClassification::InFence);
        assert_eq!(
            min_flat.classify(i64::MAX),
            TukeyClassification::HighOutlier
        );

        // Unobserved signal does NOT dominate observed Interior in Box-Pareto.
        let c_obs = PublicParetoCandidate::try_from_signal(
            1,
            0,
            20,
            &ObservationSignal::interior(0x1, 100),
            liminika_liminal::Lacuna::Interior,
            false,
        )
        .expect("obs");
        let c_unobs = PublicParetoCandidate::try_from_signal(
            2,
            1,
            20,
            &ObservationSignal::unobserved(0x2),
            liminika_liminal::Lacuna::Unobserved,
            false,
        )
        .expect("unobs");
        let prep = evaluate_public_box_pareto(&[c_unobs, c_obs]).expect("pareto");
        assert_eq!(prep.best().expect("best").candidate_id, 1);

        // Unplaceable Mediate does not starve Pull or leak holdback to Anchor; Deny overrun
        // preserves Pull > Mediate priority.
        let p_items = [
            PartitionItem {
                item_id: 1,
                lane: EffectiveLaneKind::Deny,
                cost: 40,
                content_digest64: 1,
                cache_stable: true,
                priority_rank: 0,
            },
            PartitionItem {
                item_id: 2,
                lane: EffectiveLaneKind::Pull,
                cost: 30,
                content_digest64: 2,
                cache_stable: false,
                priority_rank: 0,
            },
            PartitionItem {
                item_id: 3,
                lane: EffectiveLaneKind::Mediate,
                cost: 50,
                content_digest64: 3,
                cache_stable: false,
                priority_rank: 0,
            },
            PartitionItem {
                item_id: 4,
                lane: EffectiveLaneKind::Anchor,
                cost: 20,
                content_digest64: 4,
                cache_stable: true,
                priority_rank: 0,
            },
        ];
        let p_budget = PartitionBudget {
            total_budget: 70,
            deny_reserved: 20,
            pull_reserved: 30,
            mediate_reserved: 20,
            slot_strategy: SlotStrategy::SharedSingleSlot,
        };
        let p_plan = plan_partition(&p_items, p_budget).expect("partition");
        assert_eq!(p_plan.lane_costs[EffectiveLaneKind::Deny as usize], 40);
        assert_eq!(p_plan.lane_costs[EffectiveLaneKind::Pull as usize], 30);
        assert_eq!(p_plan.lane_costs[EffectiveLaneKind::Mediate as usize], 0);
        assert_eq!(p_plan.lane_costs[EffectiveLaneKind::Anchor as usize], 0);

        // All-rejected leaves preserve Undefined/why_rejected_mask instead of Skip;
        // BudgetCutoff children are not resurrected by evaluate_children_lv0.
        let mut rej_tree = PublicShadowTree::try_new(pub_budget, &root_ok, None).expect("rej");
        let veto_child = LocalFrameSpec {
            is_vetoed: true,
            ..root_ok
        };
        let _ = rej_tree
            .expand_child(NodeId::ROOT, 0, &veto_child, &NullContextProvider)
            .expect("v0");
        let rej_front = rej_tree.extract_frontier();
        let rej_v = rej_front.evaluate_lv0().expect("rej v");
        assert_eq!(rej_v.status(), liminika_liminal::ShadowStatus::Undefined);
        assert_ne!(rej_v.why_rejected_mask(), 0);

        let mut cut_tree = PublicShadowTree::try_new(pub_budget, &root_ok, None).expect("cut");
        let c0 = cut_tree
            .expand_child(NodeId::ROOT, 0, &root_ok, &NullContextProvider)
            .expect("c0");
        cut_tree.mark_budget_cutoff(c0).expect("mark cut");
        let cut_v = cut_tree
            .evaluate_children_lv0(NodeId::ROOT, false)
            .expect("eval cut");
        assert_eq!(cut_v.status(), liminika_liminal::ShadowStatus::Skip);

        // Tied Unobserved candidates select BoundedSynthesis with ranked input_slots.
        let mut unobs_tree = PublicShadowTree::try_new(pub_budget, &root_ok, None).expect("ut");
        let u_slow = LocalFrameSpec {
            signal: ObservationSignal::unobserved(0x10),
            base_cost: 15,
            ..root_ok
        };
        let u_fast = LocalFrameSpec {
            signal: ObservationSignal::unobserved(0x11),
            base_cost: 10,
            ..root_ok
        };
        let _ = unobs_tree
            .expand_child(NodeId::ROOT, 0, &u_slow, &NullContextProvider)
            .expect("u0");
        let _ = unobs_tree
            .expand_child(NodeId::ROOT, 1, &u_fast, &NullContextProvider)
            .expect("u1");
        let u_front = unobs_tree.extract_frontier();
        let u_plan = decide_public_continuation(&u_front, &pub_budget).expect("uplan");
        assert!(matches!(
            u_plan.action,
            ContinuationAction::BoundedSynthesis {
                input_count: 2,
                reason: SynthesisReason::CloseCompetition,
                ..
            }
        ));

        // SectorTree insert_or_evict_oldest evicts lowest fold_epoch when leaf full.
        let mut st = PublicSectorTree::new();
        for ep in 1..=(SECTOR_LEAF_CAP as u32) {
            let (_, ev) = st.insert_or_evict_oldest(SectorEntry::from_digest(
                0x1000 + ep,
                10,
                liminika_liminal::Lacuna::Interior,
                ep,
            ));
            assert!(ev.is_none());
        }
        let (_, evicted) = st.insert_or_evict_oldest(SectorEntry::from_digest(
            0x2000,
            10,
            liminika_liminal::Lacuna::Interior,
            99,
        ));
        assert_eq!(evicted.expect("evicted oldest").fold_epoch, 1);

        // Empty partition prefix does not set PREFIX_REUSED; Skip halt reports Unobserved.
        let empty_front = cut_tree.extract_frontier();
        let skip_plan = decide_public_continuation(&empty_front, &pub_budget).expect("skip");
        let empty_part = plan_partition(&[], p_budget).expect("empty part");
        let skip_ev = PublicShadowTelemetryEvent::from_public_turn(&PublicTelemetryTurnInput {
            step_seq: 1,
            ablation_code: 0,
            tree: &cut_tree,
            frontier: &empty_front,
            plan: &skip_plan,
            mediation: None,
            pareto: None,
            partition: Some(&empty_part),
            prev_effective_cost: None,
            prev_prefix_digest: Some(empty_part.stable_prefix_digest),
            tukey_class: TukeyClassification::Warmup,
            runtime_committed: false,
        });
        assert_eq!(skip_ev.lacuna_label(), "unobserved");
        assert!(!skip_ev.has_flag(TELEMETRY_FLAG_PREFIX_REUSED));
        assert!(skip_ev.route_lineage().is_none());
    }
}
