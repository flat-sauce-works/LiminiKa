// name: apps/liminika/kit/src/shadow/control/ablation.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Six-stage colorless `Shadow` ablation selector, resolved capability profile, and fixed-width
//! composite turn request, outcome, and state snapshot types (`0` external deps, `0` OS I/O,
//! `0 unsafe`, WASM-compatible).

use liminika_shadow::{
    ExternalScoreSlot, MediationVerdict, PartitionPlan, PublicContinuationPlan, PublicParetoReport,
    PublicShadowTelemetryEvent, SHADOW_TREE_MAX_WIDTH, UndirectedFragment,
};

/// Default total abstract budget for the composite board's `StablePrefix`/`DynamicTail`
/// partitioner (`512` abstract capacity units).
pub const DEFAULT_COMPOSITE_PARTITION_BUDGET: u32 = 512;

/// Six colorless, domain-agnostic ablation stages controlling which autonomous `Shadow`
/// subsystems participate in each composite turn (`Copy`, `0` workload vocabulary).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum ShadowAblationStage {
    /// Stage `0` (`autonomous`): Standalone autonomous `Shadow` default enabling full 3+1 lane
    /// mediation, frame partitioning, multi-depth width-4 tree search, `Sector` folding,
    /// Box-Pareto ranking, and optional external integer score deltas (non-LLM).
    #[default]
    Autonomous = 0,
    /// Stage `1` (`passthrough`): Minimal root-only baseline bypassing lane mediation, frame
    /// partitioning, child branch expansion, `Sector` folding, Box-Pareto, and external scores.
    Passthrough = 1,
    /// Stage `2` (`frame_partition`): Enables 3+1 lane mediation and `StablePrefix`/`DynamicTail`
    /// partitioning while keeping root-only evaluation (`0` child branch expansion).
    FramePartition = 2,
    /// Stage `3` (`single_step_expand`): Enables depth-1 bounded width-4 expansion and `Lv.0`
    /// convergence over `FramePartition` (`0` multi-depth tree, `0` `Sector`, `0` Box-Pareto).
    SingleStepExpand = 3,
    /// Stage `4` (`full_tree_search`): Enables multi-depth tree search (`depth <= 4`), `Sector`
    /// 4-Tree folding, and 1-vs-Rest Box-Pareto ranking while neutralizing external score deltas.
    FullTreeSearch = 4,
    /// Stage `5` (`external_score_fusion`): Full tree search plus active colorless external
    /// integer score fusion ([`ExternalScoreSlot`]).
    ExternalScoreFusion = 5,
}

impl ShadowAblationStage {
    /// Exhaustive ordered list of all 6 colorless ablation stages (`0..=5`).
    pub const ALL: [Self; 6] = [
        Self::Autonomous,
        Self::Passthrough,
        Self::FramePartition,
        Self::SingleStepExpand,
        Self::FullTreeSearch,
        Self::ExternalScoreFusion,
    ];

    /// Returns the stable numeric code (`0..=5`) recorded in [`PublicShadowTelemetryEvent`].
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parses a numeric stage code (`0..=5`), returning `None` for unknown codes.
    #[inline(always)]
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Autonomous),
            1 => Some(Self::Passthrough),
            2 => Some(Self::FramePartition),
            3 => Some(Self::SingleStepExpand),
            4 => Some(Self::FullTreeSearch),
            5 => Some(Self::ExternalScoreFusion),
            _ => None,
        }
    }

    /// Returns the fixed lowercase ASCII label emitted in NDJSON telemetry and HTTP state.
    #[inline(always)]
    #[must_use]
    pub const fn as_ascii_label(self) -> &'static str {
        match self {
            Self::Autonomous => "autonomous",
            Self::Passthrough => "passthrough",
            Self::FramePartition => "frame_partition",
            Self::SingleStepExpand => "single_step_expand",
            Self::FullTreeSearch => "full_tree_search",
            Self::ExternalScoreFusion => "external_score_fusion",
        }
    }

    /// Parses a fixed lowercase ASCII stage label fail-closed.
    #[must_use]
    pub fn from_ascii_label(label: &str) -> Option<Self> {
        match label {
            "autonomous" => Some(Self::Autonomous),
            "passthrough" => Some(Self::Passthrough),
            "frame_partition" => Some(Self::FramePartition),
            "single_step_expand" => Some(Self::SingleStepExpand),
            "full_tree_search" => Some(Self::FullTreeSearch),
            "external_score_fusion" => Some(Self::ExternalScoreFusion),
            _ => None,
        }
    }
}

/// Resolved `Copy` capability matrix corresponding 1:1 to a [`ShadowAblationStage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShadowAblationProfile {
    /// Active colorless ablation stage.
    pub stage: ShadowAblationStage,
    /// When `true`, runs 3+1 lane mediation over mounted/turn fragments.
    pub use_lane_mediation: bool,
    /// When `true`, runs `StablePrefix` / `DynamicTail` budget partitioning.
    pub use_frame_partition: bool,
    /// Maximum child expansion depth admitted (`0` = root only, `1` = single step, `4` = full).
    pub max_expand_depth: u8,
    /// When `true`, folds winning turn records into `PublicSectorTree` and `PublicFoldLog`.
    pub use_sector_folding: bool,
    /// When `true`, evaluates surviving frontier candidates via 1-vs-Rest Box-Pareto.
    pub use_box_pareto: bool,
    /// When `true`, applies caller-supplied colorless [`ExternalScoreSlot`] deltas.
    pub use_external_score: bool,
}

impl ShadowAblationProfile {
    /// Builds the exact capability profile for `stage`.
    #[inline(always)]
    #[must_use]
    pub const fn from_stage(stage: ShadowAblationStage) -> Self {
        match stage {
            ShadowAblationStage::Autonomous | ShadowAblationStage::ExternalScoreFusion => Self {
                stage,
                use_lane_mediation: true,
                use_frame_partition: true,
                max_expand_depth: 4,
                use_sector_folding: true,
                use_box_pareto: true,
                use_external_score: true,
            },
            ShadowAblationStage::Passthrough => Self {
                stage,
                use_lane_mediation: false,
                use_frame_partition: false,
                max_expand_depth: 0,
                use_sector_folding: false,
                use_box_pareto: false,
                use_external_score: false,
            },
            ShadowAblationStage::FramePartition => Self {
                stage,
                use_lane_mediation: true,
                use_frame_partition: true,
                max_expand_depth: 0,
                use_sector_folding: false,
                use_box_pareto: false,
                use_external_score: false,
            },
            ShadowAblationStage::SingleStepExpand => Self {
                stage,
                use_lane_mediation: true,
                use_frame_partition: true,
                max_expand_depth: 1,
                use_sector_folding: false,
                use_box_pareto: false,
                use_external_score: false,
            },
            ShadowAblationStage::FullTreeSearch => Self {
                stage,
                use_lane_mediation: true,
                use_frame_partition: true,
                max_expand_depth: 4,
                use_sector_folding: true,
                use_box_pareto: true,
                use_external_score: false,
            },
        }
    }
}

impl Default for ShadowAblationProfile {
    #[inline(always)]
    fn default() -> Self {
        Self::from_stage(ShadowAblationStage::Autonomous)
    }
}

/// Colorless public candidate branch specification supplied to a composite turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CompositeBranchInput {
    /// Base pure-integer evaluation cost.
    pub base_cost: u32,
    /// Conflict intensity in Q0.7 (`0..=127`).
    pub conflict_q7: u8,
    /// Scarcity deficit in Q0.7 (`0..=128`).
    pub deficit_q7: u8,
    /// Pressure excess in Q0.15 (`0..=32,768`).
    pub pressure_q15: u16,
    /// Observation confidence in Q0.7 (`0..=128`).
    pub confidence_q7: u8,
    /// Optional colorless external integer score adjustment.
    pub external_score: ExternalScoreSlot,
    /// Marks a real security rejection (`VETOED`).
    pub is_vetoed: bool,
    /// Marks an explicitly masked candidate (`MASKED`).
    pub is_masked: bool,
    /// Demotes weak/ungrounded evidence cleanly to `Lacuna::Unobserved`.
    pub weak_evidence: bool,
    /// When `true`, submits `Lacuna::Unobserved` to trigger optional `ContextProvider` injection.
    pub unobserved: bool,
}

impl CompositeBranchInput {
    /// Constructs a clean public interior branch candidate with `base_cost`.
    #[inline(always)]
    #[must_use]
    pub const fn interior(base_cost: u32) -> Self {
        Self {
            base_cost,
            conflict_q7: 0,
            deficit_q7: 0,
            pressure_q15: 0,
            confidence_q7: 112,
            external_score: ExternalScoreSlot::NEUTRAL,
            is_vetoed: false,
            is_masked: false,
            weak_evidence: false,
            unobserved: false,
        }
    }
}

/// Colorless public turn input submitted to [`crate::ShadowCompositeBoard::step_public`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompositeTurnRequest {
    /// Optional per-turn ablation stage override (`None` uses the board's active stage).
    pub ablation_stage: Option<ShadowAblationStage>,
    /// Base locality signature (`0` falls back to mounted mediation digest or `1`).
    pub locality_sig: u32,
    /// Root base integer cost.
    pub root_base_cost: u32,
    /// Root conflict intensity in Q0.7 (`0..=127`).
    pub root_conflict_q7: u8,
    /// Root scarcity deficit in Q0.7 (`0..=128`).
    pub root_deficit_q7: u8,
    /// Root pressure excess in Q0.15 (`0..=32,768`).
    pub root_pressure_q15: u16,
    /// Hysteresis-confirmed pressure latch forwarded from an external telemetry filter.
    pub root_observed_pressure: bool,
    /// Ceiling-breach or external-fault pressure latch forwarded from an external telemetry filter.
    pub root_ceiling_or_fault: bool,
    /// Root observation confidence in Q0.7 (`0..=128`).
    pub root_confidence_q7: u8,
    /// Root colorless external integer score slot.
    pub root_external_score: ExternalScoreSlot,
    /// Optional turn-scoped undirected `Anchor` fragment.
    pub anchor_fragment: Option<UndirectedFragment>,
    /// Optional turn-scoped undirected `Pull` fragment.
    pub pull_fragment: Option<UndirectedFragment>,
    /// Optional turn-scoped undirected `Deny` fragment.
    pub deny_fragment: Option<UndirectedFragment>,
    /// Optional depth-1 candidate branches (`0..=4`).
    pub depth1_branches: [Option<CompositeBranchInput>; SHADOW_TREE_MAX_WIDTH as usize],
    /// Optional depth-2 candidate branches expanded beneath the winning depth-1 child (`0..=4`).
    pub depth2_branches: [Option<CompositeBranchInput>; SHADOW_TREE_MAX_WIDTH as usize],
    /// Stamps `POLICY_TAG_UNTRUSTED_IN` onto all signals when `true` (mandatory for HTTP ingress).
    pub untrusted_ingress: bool,
    /// When `true` and a `Runtime` is attached, commits final surviving frontier once via CAS.
    pub commit_runtime: bool,
    /// Logical wall-clock seconds forwarded to `Runtime::step_shadow_public` when committing.
    pub now_unix_sec: u64,
}

impl Default for CompositeTurnRequest {
    fn default() -> Self {
        Self {
            ablation_stage: None,
            locality_sig: 0x0001_0001,
            root_base_cost: 32,
            root_conflict_q7: 0,
            root_deficit_q7: 0,
            root_pressure_q15: 0,
            root_observed_pressure: false,
            root_ceiling_or_fault: false,
            root_confidence_q7: 112,
            root_external_score: ExternalScoreSlot::NEUTRAL,
            anchor_fragment: None,
            pull_fragment: None,
            deny_fragment: None,
            depth1_branches: [None; SHADOW_TREE_MAX_WIDTH as usize],
            depth2_branches: [None; SHADOW_TREE_MAX_WIDTH as usize],
            untrusted_ingress: false,
            commit_runtime: false,
            now_unix_sec: 1_000,
        }
    }
}

/// Deterministic public outcome produced by one [`crate::ShadowCompositeBoard::step_public`] turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompositeTurnOutcome {
    /// Resolved ablation capability profile used for this turn.
    pub ablation_profile: ShadowAblationProfile,
    /// Fixed-width (`56 B <= 64 B`) hot-path telemetry event recorded for this turn.
    pub event: PublicShadowTelemetryEvent,
    /// Continuation or bounded synthesis plan over the surviving width-4 frontier.
    pub plan: PublicContinuationPlan,
    /// Optional 3+1 lane mediation verdict (`Some` when lane mediation was active).
    pub mediation: Option<MediationVerdict>,
    /// Optional 1-vs-Rest Box-Pareto report (`Some` when Box-Pareto was active).
    pub pareto: Option<PublicParetoReport>,
    /// Optional `StablePrefix`/`DynamicTail` partition plan (`Some` when partitioning was active).
    pub partition: Option<PartitionPlan>,
    /// `true` iff the final surviving frontier committed into an attached [`liminika_runtime::Runtime`]
    /// with `TxLifecycleState::Active`.
    pub runtime_committed: bool,
    /// `true` iff Stage 4/5 `PublicSectorTree` / `PublicFoldLog` historical lookup matched the
    /// current locality sector and folded a prior signal into the turn.
    pub sector_prior_hit: bool,
    /// Depth (`0`, `1`, or `2`) of the winning candidate branch (Box-Pareto winner when active,
    /// otherwise `Lv.0` continuation winner).
    pub selected_branch_depth: u8,
    /// Slot index (`0..=3`) under its parent for the winning candidate branch (`None` on halt).
    pub selected_branch_slot: Option<u8>,
    /// Ranked surviving `(depth, slot_index)` coordinates (`0..ranked_branch_count`) ordered by
    /// Box-Pareto rank when active or `Lv.0` continuation ranking otherwise.
    pub ranked_branches: [(u8, u8); SHADOW_TREE_MAX_WIDTH as usize],
    /// Number of valid entries in `ranked_branches` (`0..=4`).
    pub ranked_branch_count: u8,
}

/// Fixed-width public state snapshot returned by [`crate::ShadowCompositeBoard::state_snapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BoardStateSnapshot {
    /// Active board ablation stage.
    pub ablation_stage: ShadowAblationStage,
    /// Persistent mounted fragment counts `[Anchor, Pull, Deny]`.
    pub mounted_counts: [u8; 3],
    /// Current active leaf count inside `PublicSectorTree`.
    pub sector_active_leaves: u16,
    /// Current entry count inside `PublicFoldLog`.
    pub fold_log_len: u8,
    /// Monotonic public telemetry event count recorded on this board.
    pub telemetry_total_recorded: u64,
    /// Current buffered public telemetry event count (`0..=64`).
    pub telemetry_buffered: u32,
    /// Overwritten public telemetry event count due to ring wraparound.
    pub telemetry_dropped: u64,
    /// Latest recorded public `step_seq`, if any.
    pub latest_step_seq: Option<u64>,
    /// Latest `StablePrefix` digest (`0` if none yet recorded).
    pub latest_prefix_digest: u64,
    /// `true` iff an optional [`liminika_runtime::Runtime`] is attached for single-commit execution.
    pub runtime_attached: bool,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ShadowAblationStage>();
    assert_send_sync::<ShadowAblationProfile>();
    assert_send_sync::<CompositeTurnRequest>();
    assert_send_sync::<CompositeTurnOutcome>();
    assert_send_sync::<BoardStateSnapshot>();
};
