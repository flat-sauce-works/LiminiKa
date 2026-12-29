// name: substrate/interpretation/runtime/src/shadow_tx/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Tree-Borrows-style monotonic CAS transaction engine (`Reserved -> Active | Disabled`),
//! zero-allocation stack [`InlineList`], zone-separated `PublicShadowArena` /
//! `ConfinedShadowArena`, and strict width-4 independent-speculation `Shadow` integration
//! (`0 unsafe`, `0 float`, `0 std::fs`, WASM-compatible).
//!
//! [`ConfinedShadowTurnOutcome`] exposes no implicit conversion into [`PublicShadowTurnOutcome`]
//! (`E0277`):
//!
//! ```compile_fail,E0277
//! use liminika_runtime::{ConfinedShadowTurnOutcome, PublicShadowTurnOutcome};
//!
//! fn leak_outcome(confined: ConfinedShadowTurnOutcome) -> PublicShadowTurnOutcome {
//!     confined.into()
//! }
//! ```

pub(crate) mod arena;
pub(crate) mod cas;
pub(crate) mod cas_stage;
pub(crate) mod inline_list;
pub(crate) mod shadow_turn;

use std::fmt;

use liminika_kernel::{KernelInput, StepBudget};
use liminika_liminal::{
    ConfinedShadowVerdict, PublicShadowVerdict, SHADOW_MAX_BRANCHES, scrub_slot_in_place,
};

use crate::clock::WallClockSec;
use crate::runtime::StepOutcome;
use crate::telemetry::AxisTelemetrySource;
use crate::topology_graph::SpaceId;

pub use self::arena::{CasPrecondition, TxLifecycleState};
pub use self::inline_list::{InlineList, STEP_OUTCOME_INLINE_CAP};

/// Borrowed speculative execution request for one active slot (`0..4`) inside a strict width-4
/// `Shadow` convergence turn.
pub struct ShadowBranchRequest<'a> {
    /// Target space evaluated independently against the live runtime snapshot.
    pub focus_id: SpaceId,
    /// Base `Lv.1` kernel observation packet for this candidate branch.
    pub base_input: &'a KernelInput,
    /// Query 4x8-bit locality signature for this branch.
    pub query_sig: u32,
    /// Pure integer evaluation cost forwarded to `Lv.0` `ShadowBranch::cost` (lower wins).
    pub cost: u32,
    /// `Pathless` opaque identifier forwarded to `Lv.0` `ShadowBranch::branch_tag`.
    pub branch_tag: u32,
    /// When `true`, marks this slot `SHADOW_BRANCH_FLAG_MASKED` (excluded as `Unobserved`
    /// without executing speculative work or forcing `Undefined`).
    pub masked: bool,
}

/// Borrowed request packet evaluating up to `4` independent speculative branches through `Lv.0`
/// width-4 `Shadow` convergence and committing at most one winning branch via 4-tuple CAS.
pub struct ShadowStepRequest<'a> {
    /// Up to 4 candidate branch slots (`Some` = active, `None` = inactive).
    pub branches: [Option<ShadowBranchRequest<'a>>; SHADOW_MAX_BRANCHES],
    /// 4-bit mask of required guard slots (must be a subset of active slots).
    pub required_mask: u8,
    /// Live host telemetry source feeding `BoundBank`.
    pub telemetry: &'a dyn AxisTelemetrySource,
    /// Shared recursive hop budget ceiling applied independently to each speculative branch;
    /// only the winning committed branch deducts its consumption from `hop_budget`.
    pub hop_budget: &'a mut StepBudget,
    /// Current host wall-clock timestamp in UNIX seconds.
    pub now_unix_sec: WallClockSec,
}

/// Outcome of [`crate::Runtime::step_shadow_public`].
#[derive(Debug)]
pub struct PublicShadowTurnOutcome {
    /// Deterministic `Lv.0` public-zone width-4 convergence verdict.
    pub verdict: PublicShadowVerdict,
    /// Winning branch [`StepOutcome`] when [`Self::lifecycle`] reached [`TxLifecycleState::Active`];
    /// `None` when [`Self::lifecycle`] terminated in [`TxLifecycleState::Disabled`] (`Skip`,
    /// all-masked, or fail-closed `Undefined` / `required_mask` abort).
    pub committed_outcome: Option<StepOutcome>,
    /// Final monotonic Tree-Borrows lifecycle state (`Active` or `Disabled`).
    pub lifecycle: TxLifecycleState,
}

/// Outcome of [`crate::Runtime::step_shadow_confined`] (manual constant-length redacted `Debug`;
/// exposes no conversion into [`PublicShadowTurnOutcome`]).
pub struct ConfinedShadowTurnOutcome {
    verdict: ConfinedShadowVerdict,
    committed_outcome: Option<StepOutcome>,
    lifecycle: TxLifecycleState,
}

impl ConfinedShadowTurnOutcome {
    #[inline(always)]
    pub(crate) fn new(
        verdict: ConfinedShadowVerdict,
        committed_outcome: Option<StepOutcome>,
        lifecycle: TxLifecycleState,
    ) -> Self {
        Self {
            verdict,
            committed_outcome,
            lifecycle,
        }
    }

    /// Borrows the redacted `Lv.0` confined-zone convergence verdict.
    #[inline(always)]
    #[must_use]
    pub const fn verdict(&self) -> &ConfinedShadowVerdict {
        &self.verdict
    }

    /// Borrows the committed winning [`StepOutcome`] when [`Self::lifecycle`] is
    /// [`TxLifecycleState::Active`].
    #[inline(always)]
    #[must_use]
    pub const fn committed_outcome(&self) -> Option<&StepOutcome> {
        self.committed_outcome.as_ref()
    }

    /// Consumes this confined outcome and extracts the committed [`StepOutcome`], if any
    /// (scrubbing the verdict and lifecycle members deterministically on drop).
    #[inline(always)]
    #[must_use]
    pub fn into_committed_outcome(mut self) -> Option<StepOutcome> {
        self.committed_outcome.take()
    }

    /// Returns the final monotonic Tree-Borrows lifecycle state (`Active` or `Disabled`).
    #[inline(always)]
    #[must_use]
    pub const fn lifecycle(&self) -> TxLifecycleState {
        self.lifecycle
    }

    /// Deterministically zeroes the confined verdict, any unconsumed committed outcome, and
    /// lifecycle state in place (`EA-04`, `black_box(&mut ...)` + `SeqCst`).
    pub fn zero_scrub(&mut self) {
        self.verdict.zero_scrub();
        if let Some(mut outcome) = self.committed_outcome.take() {
            outcome.zero_scrub();
        }
        scrub_slot_in_place(&mut self.lifecycle, TxLifecycleState::Disabled);
    }
}

impl fmt::Debug for ConfinedShadowTurnOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedShadowTurnOutcome([REDACTED])")
    }
}

impl Drop for ConfinedShadowTurnOutcome {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}
