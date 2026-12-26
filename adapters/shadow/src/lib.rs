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
pub mod lineage;
#[cfg(feature = "runtime")]
pub mod runtime_bridge;
pub mod signal;
pub mod tree;

pub use self::budget::{
    ExpansionBudget, ExpansionPolicy, SlotStrategy, TelemetryHeadroomInput, derive_expansion_budget,
};
pub use self::decision::{
    ConfinedContinuationPlan, ContinuationAction, HaltReason, PublicContinuationPlan,
    SynthesisReason, decide_confined_continuation, decide_public_continuation,
};
pub use self::error::ShadowSearchError;
pub use self::lineage::{
    RouteLineage, SHADOW_TREE_MAX_DEPTH, SHADOW_TREE_MAX_NODES, SHADOW_TREE_MAX_WIDTH,
    SealedConstraintHandle,
};
#[cfg(feature = "runtime")]
pub use self::runtime_bridge::{
    ShadowBridgeError, commit_confined_frontier, commit_public_frontier,
    derive_budget_from_whole_view, telemetry_from_whole_view,
};
pub use self::signal::{
    ComposedLocalFrame, ContextInjectionQuery, ContextProvider, ExternalScoreSlot,
    InjectedContextFrame, LocalFrameSpec, NullContextProvider, ObservationSignal, RouteDirective,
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
}
