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

pub use self::budget::{
    ExpansionBudget, ExpansionPolicy, SlotStrategy, TelemetryHeadroomInput, derive_expansion_budget,
};
pub use self::decision::{
    ConfinedContinuationPlan, ContinuationAction, HaltReason, PublicContinuationPlan,
    SynthesisReason, decide_confined_continuation, decide_public_continuation,
};
pub use self::error::ShadowSearchError;
pub use self::lanes_mount::{
    EffectiveLaneKind, FRAGMENT_EXACT_UNIT_CAP, LANE_EXACT_UNIT_CAP, LaneMountBoard,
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
}
