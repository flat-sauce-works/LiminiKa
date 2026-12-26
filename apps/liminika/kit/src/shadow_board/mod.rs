// name: apps/liminika/kit/src/shadow_board/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! WASM-compatible colorless `Shadow` composite board (`0` external deps, `0 std::fs/net/time`,
//! `0` direct `Rank 0` deps, `0` domain/workload vocabulary) assembling:
//! - Six-stage colorless ablation control ([`ShadowAblationStage`] / [`ShadowAblationProfile`]).
//! - 3+1 lane mounting (`Anchor` / `Pull` / `Deny` -> automatic `Mediate`), `StablePrefix` /
//!   `DynamicTail` budget partitioning, zone-monotonic width-4 x depth-4 tree search, `Sector`
//!   4-Tree folding, 1-vs-Rest Box-Pareto ranking, and single-commit `Runtime` execution.
//! - Zero-allocation hot-path [`PublicShadowTelemetryRing`] and cold-path pure NDJSON
//!   [`ColdTelemetrySink`] emission with strict `Confined` 0-bit non-interference (`INV-09`).
//! - Pluggable non-LLM `PureShadow` HTTP/1.1 + finite safe SSE gateway handler ([`handler`]).

/// Non-LLM `PureShadow` HTTP/1.1 and finite safe SSE [`crate::GatewayHandler`] implementation.
pub mod handler;
/// Thin `Shadow` x `Llama` 6-stage composite bridge (`feature = "llama"`).
#[cfg(feature = "llama")]
pub mod llama_bridge;
/// Physical bounded owner-only NDJSON [`ColdTelemetrySink`] (`feature = "native"`).
#[cfg(feature = "native")]
pub mod native_telemetry;
/// Physical loopback `PureShadow` serve runner facade (`feature = "serve"`).
#[cfg(feature = "serve")]
pub mod serve_runner;
/// Cold-path pure NDJSON/summary formatters and pluggable [`ColdTelemetrySink`] port.
pub mod telemetry_format;

use liminika_runtime::{
    Runtime, ScopeMasks, SpaceId, StaticTelemetrySource, StepBudget, TelemetryScope, WallClockSec,
};
use liminika_shadow::{
    ConfinedContinuationPlan, ConfinedFoldLog, ConfinedSectorTree, ConfinedShadowTree,
    ContextProvider, EffectiveLaneKind, ExpansionPolicy, ExternalScoreSlot, FoldRecord,
    LaneMountBoard, LocalFrameSpec, MediationVerdict, MountLaneKind, NodeId, ObservationSignal,
    PartitionBudget, PartitionItem, PartitionPlan, PublicContinuationPlan, PublicFoldLog,
    PublicParetoCandidate, PublicParetoReport, PublicSectorTree, PublicShadowTelemetryEvent,
    PublicShadowTelemetryRing, PublicShadowTree, PublicTelemetrySink, PublicTelemetryTurnInput,
    SHADOW_TREE_MAX_WIDTH, SectorCoord, SectorEntry, SlotStrategy, TelemetryHeadroomInput,
    UndirectedFragment, commit_confined_frontier, commit_public_frontier,
    decide_confined_continuation, decide_public_continuation, derive_budget_from_whole_view,
    derive_expansion_budget, evaluate_public_box_pareto, plan_partition,
};

use crate::error::KitError;

pub use self::handler::*;
#[cfg(feature = "llama")]
pub use self::llama_bridge::*;
#[cfg(feature = "native")]
pub use self::native_telemetry::*;
#[cfg(feature = "serve")]
pub use self::serve_runner::*;
pub use self::telemetry_format::*;

/// Default total abstract budget for the composite board's `StablePrefix`/`DynamicTail`
/// partitioner (`512` abstract capacity units).
pub const DEFAULT_COMPOSITE_PARTITION_BUDGET: u32 = 512;

/// Six colorless, domain-agnostic ablation stages controlling which autonomous `Shadow`
/// subsystems participate in each composite turn (`Copy`, `0` workload vocabulary).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum ShadowAblationStage {
    /// Stage `0` (`pure_shadow`): Autonomous pure-`Shadow` default enabling full 3+1 lane
    /// mediation, frame partitioning, multi-depth width-4 tree search, `Sector` folding,
    /// Box-Pareto ranking, and optional external integer score deltas.
    #[default]
    PureShadow = 0,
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
        Self::PureShadow,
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
            0 => Some(Self::PureShadow),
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
            Self::PureShadow => "pure_shadow",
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
            "pure_shadow" => Some(Self::PureShadow),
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
            ShadowAblationStage::PureShadow | ShadowAblationStage::ExternalScoreFusion => Self {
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
        Self::from_stage(ShadowAblationStage::PureShadow)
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

/// Colorless public turn input submitted to [`ShadowCompositeBoard::step_public`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompositeTurnRequest {
    /// Optional per-turn ablation stage override (`None` uses the board's active stage).
    pub ablation: Option<ShadowAblationStage>,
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
            ablation: None,
            locality_sig: 0x0001_0001,
            root_base_cost: 32,
            root_conflict_q7: 0,
            root_deficit_q7: 0,
            root_pressure_q15: 0,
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

/// Deterministic public outcome produced by one [`ShadowCompositeBoard::step_public`] turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompositeTurnOutcome {
    /// Resolved ablation capability profile used for this turn.
    pub ablation: ShadowAblationProfile,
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
    /// `true` iff the final surviving frontier committed into an attached [`Runtime`].
    pub runtime_committed: bool,
}

/// Fixed-width public state snapshot returned by [`ShadowCompositeBoard::state_snapshot`].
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
    /// `true` iff an optional [`Runtime`] is attached for single-commit execution.
    pub runtime_attached: bool,
}

/// WASM-compatible colorless composite board assembling `adapters/shadow` subsystems, 6-stage
/// ablation profiles, hot-path `PublicShadowTelemetryRing`, optional cold-path
/// [`ColdTelemetrySink`], and optional single-commit [`Runtime`] execution.
pub struct ShadowCompositeBoard {
    policy: ExpansionPolicy,
    ablation: ShadowAblationProfile,
    partition_budget: PartitionBudget,
    lanes: LaneMountBoard,
    sector_tree: PublicSectorTree,
    fold_log: PublicFoldLog,
    telemetry_ring: PublicShadowTelemetryRing,
    cold_sink: Option<Box<dyn ColdTelemetrySink>>,
    runtime: Option<(Runtime, SpaceId)>,
    next_step_seq: u64,
    prev_effective_cost: Option<u32>,
    prev_prefix_digest: Option<u64>,
}

impl ShadowCompositeBoard {
    /// Creates a new colorless composite board configured with `policy` and `stage`.
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] if `policy` fails validation.
    pub fn new(policy: ExpansionPolicy, stage: ShadowAblationStage) -> Result<Self, KitError> {
        policy.validate()?;
        Ok(Self {
            policy,
            ablation: ShadowAblationProfile::from_stage(stage),
            partition_budget: PartitionBudget {
                total_budget: DEFAULT_COMPOSITE_PARTITION_BUDGET,
                deny_reserved: 64,
                pull_reserved: 64,
                mediate_reserved: 32,
                slot_strategy: SlotStrategy::SharedSingleSlot,
            },
            lanes: LaneMountBoard::new(),
            sector_tree: PublicSectorTree::new(),
            fold_log: PublicFoldLog::new(),
            telemetry_ring: PublicShadowTelemetryRing::new(),
            cold_sink: None,
            runtime: None,
            next_step_seq: 0,
            prev_effective_cost: None,
            prev_prefix_digest: None,
        })
    }

    /// Attaches an optional [`Runtime`] and focus [`SpaceId`] for single-commit frontier execution.
    #[must_use]
    pub fn with_runtime(mut self, runtime: Runtime, focus_space: SpaceId) -> Self {
        self.runtime = Some((runtime, focus_space));
        self
    }

    /// Attaches a pluggable cold-path [`ColdTelemetrySink`] receiving 1-line NDJSON on every
    /// public turn.
    #[must_use]
    pub fn with_cold_sink(mut self, sink: Box<dyn ColdTelemetrySink>) -> Self {
        self.cold_sink = Some(sink);
        self
    }

    /// Updates the default ablation stage for subsequent turns.
    pub fn set_ablation_stage(&mut self, stage: ShadowAblationStage) {
        self.ablation = ShadowAblationProfile::from_stage(stage);
    }

    /// Returns the currently configured [`ShadowAblationProfile`].
    #[inline]
    #[must_use]
    pub const fn ablation_profile(&self) -> ShadowAblationProfile {
        self.ablation
    }

    /// Mounts a validated directionless [`UndirectedFragment`] persistently onto `lane`.
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] if `lane` reached its per-lane capacity (`8`).
    pub fn mount_fragment(
        &mut self,
        lane: MountLaneKind,
        fragment: UndirectedFragment,
    ) -> Result<(), KitError> {
        self.lanes.mount(lane, fragment)?;
        Ok(())
    }

    /// Clears all persistently mounted lane fragments.
    pub fn clear_mounted_lanes(&mut self) {
        self.lanes = LaneMountBoard::new();
    }

    /// Borrows the zero-allocation hot-path public telemetry ring.
    #[inline]
    #[must_use]
    pub const fn telemetry_ring(&self) -> &PublicShadowTelemetryRing {
        &self.telemetry_ring
    }

    /// Borrows the public `Sector` 4-Tree.
    #[inline]
    #[must_use]
    pub const fn public_sector_tree(&self) -> &PublicSectorTree {
        &self.sector_tree
    }

    /// Borrows the public `FoldRecord` ring.
    #[inline]
    #[must_use]
    pub const fn public_fold_log(&self) -> &PublicFoldLog {
        &self.fold_log
    }

    /// Removes and returns the attached cold-path telemetry sink, if any.
    pub fn take_cold_sink(&mut self) -> Option<Box<dyn ColdTelemetrySink>> {
        self.cold_sink.take()
    }

    /// Returns a fixed-width public state snapshot (`0` secret or confined data).
    #[must_use]
    pub fn state_snapshot(&self) -> BoardStateSnapshot {
        BoardStateSnapshot {
            ablation_stage: self.ablation.stage,
            mounted_counts: [
                self.lanes.mounted_count(MountLaneKind::Anchor),
                self.lanes.mounted_count(MountLaneKind::Pull),
                self.lanes.mounted_count(MountLaneKind::Deny),
            ],
            sector_active_leaves: self.sector_tree.in_execution_view().active_leaves(),
            fold_log_len: self.fold_log.len(),
            telemetry_total_recorded: self.telemetry_ring.total_recorded(),
            telemetry_buffered: self.telemetry_ring.len() as u32,
            telemetry_dropped: self.telemetry_ring.dropped_count(),
            latest_step_seq: self.telemetry_ring.latest().map(|ev| ev.step_seq),
            latest_prefix_digest: self.prev_prefix_digest.unwrap_or(0),
            runtime_attached: self.runtime.is_some(),
        }
    }

    /// Executes one public-zone composite turn governed by `req` and the active (or overridden)
    /// 6-stage ablation profile, recording strictly public telemetry and optional cold NDJSON.
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`], [`KitError::ShadowBridge`], or [`KitError::Io`] fail-closed
    /// without polluting public telemetry on validation or mediation failure.
    pub fn step_public(
        &mut self,
        req: &CompositeTurnRequest,
        provider: &dyn ContextProvider,
    ) -> Result<CompositeTurnOutcome, KitError> {
        let profile = req
            .ablation
            .map_or(self.ablation, ShadowAblationProfile::from_stage);

        let mut turn_lanes = self.lanes;
        if let Some(frag) = req.anchor_fragment {
            turn_lanes.mount(MountLaneKind::Anchor, frag)?;
        }
        if let Some(frag) = req.pull_fragment {
            turn_lanes.mount(MountLaneKind::Pull, frag)?;
        }
        if let Some(frag) = req.deny_fragment {
            turn_lanes.mount(MountLaneKind::Deny, frag)?;
        }

        let has_any_lane = turn_lanes.mounted_count(MountLaneKind::Anchor) > 0
            || turn_lanes.mounted_count(MountLaneKind::Pull) > 0
            || turn_lanes.mounted_count(MountLaneKind::Deny) > 0;

        let mediation = if profile.use_lane_mediation && has_any_lane {
            Some(turn_lanes.derive_mediation(0)?)
        } else {
            None
        };

        let mut budget = if let Some((ref rt, _)) = self.runtime {
            let view = rt.whole_view(TelemetryScope::PublicOnly);
            derive_budget_from_whole_view(&self.policy, &view, None, false)?
        } else {
            derive_expansion_budget(&self.policy, TelemetryHeadroomInput::UNOBSERVED, false)?
        };
        if profile.max_expand_depth == 0 {
            budget.width = 1;
            budget.depth = 1;
        } else if budget.depth > profile.max_expand_depth {
            budget.depth = profile.max_expand_depth;
        }

        let partition = if profile.use_frame_partition {
            let part_budget = PartitionBudget {
                slot_strategy: budget.slot_strategy,
                ..self.partition_budget
            };
            let items = build_partition_items(req, mediation.as_ref());
            Some(plan_partition(&items, part_budget)?)
        } else {
            None
        };

        let root_spec = build_root_spec(req, mediation.as_ref(), profile.use_external_score);
        let mut tree = PublicShadowTree::try_new(budget, &root_spec, None)?;

        let mut d1_ids: [Option<NodeId>; SHADOW_TREE_MAX_WIDTH as usize] = [None; 4];
        if profile.max_expand_depth >= 1 {
            for (slot_idx, branch_opt) in req
                .depth1_branches
                .iter()
                .enumerate()
                .take(usize::from(budget.width))
            {
                if let Some(branch) = branch_opt {
                    let spec = build_branch_spec(
                        req.locality_sig ^ ((slot_idx as u32 + 1).wrapping_mul(0x9E37_79B9)),
                        branch,
                        profile.use_external_score,
                        req.untrusted_ingress,
                    );
                    let cid = tree.expand_child(NodeId::ROOT, slot_idx as u8, &spec, provider)?;
                    d1_ids[slot_idx] = Some(cid);
                }
            }
            if d1_ids.iter().any(Option::is_some) {
                let d1_verdict = tree.evaluate_children_lv0(NodeId::ROOT, false)?;
                if profile.max_expand_depth >= 2
                    && let Some(win_slot) = d1_verdict.selected_slot()
                    && let Some(parent_id) = d1_ids[usize::from(win_slot)]
                {
                    for (slot_idx, branch_opt) in req
                        .depth2_branches
                        .iter()
                        .enumerate()
                        .take(usize::from(budget.width))
                    {
                        if let Some(branch) = branch_opt {
                            let spec = build_branch_spec(
                                req.locality_sig
                                    ^ ((slot_idx as u32 + 17).wrapping_mul(0x85EB_CA6B)),
                                branch,
                                profile.use_external_score,
                                req.untrusted_ingress,
                            );
                            let _ =
                                tree.expand_child(parent_id, slot_idx as u8, &spec, provider)?;
                        }
                    }
                }
            }
        }

        let frontier = tree.extract_frontier();
        let pareto = if profile.use_box_pareto && frontier.count() > 0 {
            let mut cands = [PublicParetoCandidate::new_public(0, 0, [0; 4], true); 4];
            let mut count = 0usize;
            for (slot_idx, cand_opt) in frontier.slots().iter().enumerate() {
                if let Some(cand) = cand_opt {
                    cands[count] = PublicParetoCandidate::try_from_signal(
                        u32::from(cand.node_id.raw()) + 1,
                        slot_idx as u8,
                        cand.effective_cost,
                        &cand.signal,
                        cand.lacuna,
                        cand.is_vetoed,
                    )?;
                    count += 1;
                }
            }
            if count > 0 {
                Some(evaluate_public_box_pareto(&cands[..count])?)
            } else {
                None
            }
        } else {
            None
        };

        let plan = decide_public_continuation(&frontier, &budget)?;

        if profile.use_sector_folding
            && let Some(lead_slot) = plan.verdict.selected_slot()
            && let Some(cand) = frontier.slots()[usize::from(lead_slot)]
        {
            let coord = SectorCoord::from_lineage(cand.lineage);
            let fold_epoch = self.next_step_seq.min(u64::from(u32::MAX)) as u32;
            let entry = SectorEntry {
                key_digest: cand.branch_tag ^ cand.signal.locality_sig,
                routing_bits: coord.routing_bits(),
                cost: cand.effective_cost,
                lacuna: cand.lacuna,
                fold_epoch,
            };
            let _ = self.sector_tree.insert_entry(entry);
            let _ = self.sector_tree.rebalance_out_of_execution();
            let dom_count = pareto
                .and_then(|rep| rep.best())
                .map_or(0, |best| best.dominates_count);
            self.fold_log.push(FoldRecord {
                turn_seq: fold_epoch,
                sector_coord: coord,
                branch_tag: cand.branch_tag,
                lacuna: cand.lacuna,
                effective_cost: cand.effective_cost,
                friction_q7: mediation.map_or(cand.signal.conflict_q7, |m| m.friction_q7),
                confidence_q7: cand.signal.confidence_q7,
                dominated_count: dom_count,
            });
        }

        let mut runtime_committed = false;
        if req.commit_runtime
            && frontier.count() > 0
            && let Some((ref mut rt, focus_id)) = self.runtime
        {
            let telemetry_src = StaticTelemetrySource::new([1_024, 1_024]);
            let mut hop_budget = StepBudget::new(8);
            let _ = commit_public_frontier(
                rt,
                &frontier,
                &[focus_id],
                &telemetry_src,
                &mut hop_budget,
                WallClockSec::new(req.now_unix_sec),
                None,
            )?;
            runtime_committed = true;
        }

        let next_cost = plan
            .verdict
            .selected_slot()
            .and_then(|s| frontier.slots()[usize::from(s)])
            .map_or(0, |c| c.effective_cost);
        let tukey_class = self.telemetry_ring.classify_next_cost_spike(next_cost);

        let event = PublicShadowTelemetryEvent::from_public_turn(&PublicTelemetryTurnInput {
            step_seq: self.next_step_seq,
            ablation_code: profile.stage.code(),
            tree: &tree,
            frontier: &frontier,
            plan: &plan,
            mediation: mediation.as_ref(),
            pareto: pareto.as_ref(),
            partition: partition.as_ref(),
            prev_effective_cost: self.prev_effective_cost,
            prev_prefix_digest: self.prev_prefix_digest,
            tukey_class,
            runtime_committed,
        });

        self.telemetry_ring.record_public_event(event);
        self.next_step_seq = self.next_step_seq.saturating_add(1);
        if event.decision_kind != liminika_shadow::TelemetryDecisionKind::HaltFailClosed {
            self.prev_effective_cost = Some(event.winner_effective_cost);
        }
        if let Some(ref part) = partition
            && part.stable_prefix_digest != 0
        {
            self.prev_prefix_digest = Some(part.stable_prefix_digest);
        }

        if let Some(ref mut sink) = self.cold_sink {
            let line = format_telemetry_event_ndjson(&event);
            sink.emit_ndjson_line(&line)?;
            sink.flush()?;
        }

        Ok(CompositeTurnOutcome {
            ablation: profile,
            event,
            plan,
            mediation,
            pareto,
            partition,
            runtime_committed,
        })
    }

    /// Executes an isolated `Confined`-zone shadow turn strictly inside `ConfinedShadowTree`,
    /// `ConfinedSectorTree`, and `ConfinedFoldLog` without touching public telemetry, cold NDJSON
    /// sinks, public sector state, or public sequence counters (`INV-09` 0-bit non-interference).
    ///
    /// When `commit_target` is `Some(space_id)` and a [`Runtime`] is attached, commits the final
    /// surviving confined frontier once onto `space_id` via `commit_confined_frontier`.
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] or [`KitError::ShadowBridge`] fail-closed.
    pub fn step_confined_isolated(
        &mut self,
        root_spec: &LocalFrameSpec,
        children: &[LocalFrameSpec],
        provider: &dyn ContextProvider,
        commit_target: Option<SpaceId>,
        now_unix_sec: u64,
    ) -> Result<ConfinedContinuationPlan, KitError> {
        let budget =
            derive_expansion_budget(&self.policy, TelemetryHeadroomInput::UNOBSERVED, true)?;
        let mut tree = ConfinedShadowTree::try_new(budget, root_spec, None)?;
        for (idx, child) in children
            .iter()
            .enumerate()
            .take(usize::from(tree.budget().width))
        {
            let _ = tree.expand_child(NodeId::ROOT, idx as u8, child, provider)?;
        }
        let frontier = tree.extract_frontier();
        let plan = decide_confined_continuation(&frontier, &tree.budget())?;

        // Exercise isolated Confined sector/fold buffers (auto-scrubbed on Drop) without touching
        // any public ring, public fold log, or public sequence number.
        let mut confined_sectors = ConfinedSectorTree::new();
        let mut confined_folds = ConfinedFoldLog::new();
        if let Some(slot) = plan.verdict().selected_slot()
            && let Some(cand) = frontier.slots()[usize::from(slot)]
        {
            let coord = SectorCoord::from_lineage(cand.lineage);
            let _ = confined_sectors.insert_entry(SectorEntry {
                key_digest: cand.branch_tag,
                routing_bits: coord.routing_bits(),
                cost: cand.effective_cost,
                lacuna: cand.lacuna,
                fold_epoch: 0,
            });
            confined_folds.push(FoldRecord {
                turn_seq: 0,
                sector_coord: coord,
                branch_tag: cand.branch_tag,
                lacuna: cand.lacuna,
                effective_cost: cand.effective_cost,
                friction_q7: cand.signal.conflict_q7,
                confidence_q7: cand.signal.confidence_q7,
                dominated_count: 0,
            });
        }

        if let Some(target_space) = commit_target
            && frontier.count() > 0
            && let Some((ref mut rt, _)) = self.runtime
        {
            let telemetry_src = StaticTelemetrySource::new([1_024, 1_024]);
            let mut hop_budget = StepBudget::new(8);
            let _ = commit_confined_frontier(
                rt,
                &frontier,
                &[target_space],
                &telemetry_src,
                &mut hop_budget,
                WallClockSec::new(now_unix_sec),
                None,
            )?;
        }

        Ok(plan)
    }
}

fn build_partition_items(
    req: &CompositeTurnRequest,
    mediation: Option<&MediationVerdict>,
) -> Vec<PartitionItem> {
    let mut items = Vec::with_capacity(4);
    if let Some(frag) = req.deny_fragment {
        items.push(PartitionItem {
            item_id: 1,
            lane: EffectiveLaneKind::Deny,
            cost: u32::from(frag.unit_count()).clamp(1, 48),
            content_digest64: frag.content_digest64(),
            cache_stable: true,
            priority_rank: 0,
        });
    }
    let anchor_digest = req.anchor_fragment.map_or(
        u64::from(req.locality_sig) | 1,
        UndirectedFragment::content_digest64,
    );
    let anchor_cost = req
        .anchor_fragment
        .map_or(16, |f| u32::from(f.unit_count()).clamp(1, 128));
    items.push(PartitionItem {
        item_id: 2,
        lane: EffectiveLaneKind::Anchor,
        cost: anchor_cost,
        content_digest64: anchor_digest,
        cache_stable: true,
        priority_rank: 1,
    });
    if let Some(frag) = req.pull_fragment {
        items.push(PartitionItem {
            item_id: 3,
            lane: EffectiveLaneKind::Pull,
            cost: u32::from(frag.unit_count()).clamp(1, 64),
            content_digest64: frag.content_digest64(),
            cache_stable: false,
            priority_rank: 2,
        });
    }
    if let Some(med) = mediation {
        items.push(PartitionItem {
            item_id: 4,
            lane: EffectiveLaneKind::Mediate,
            cost: u32::from(med.friction_q7).clamp(1, 32),
            content_digest64: u64::from(med.locality_sig),
            cache_stable: false,
            priority_rank: 3,
        });
    }
    items
}

fn build_root_spec(
    req: &CompositeTurnRequest,
    mediation: Option<&MediationVerdict>,
    use_external_score: bool,
) -> LocalFrameSpec {
    let mut signal = match mediation {
        Some(med) => {
            let mut s = med.to_observation_signal(req.root_confidence_q7);
            if req.locality_sig != 0 {
                s.locality_sig = req.locality_sig ^ med.locality_sig;
            }
            if req.root_conflict_q7 > s.conflict_q7 {
                s.conflict_q7 = req.root_conflict_q7;
            }
            s.deficit_q7 = req.root_deficit_q7;
            s.pressure_q15 = req.root_pressure_q15;
            s
        }
        None => ObservationSignal {
            locality_sig: if req.locality_sig == 0 {
                1
            } else {
                req.locality_sig
            },
            pressure_q15: req.root_pressure_q15,
            conflict_q7: req.root_conflict_q7,
            deficit_q7: req.root_deficit_q7,
            confidence_q7: req.root_confidence_q7,
            observed: true,
            policy_tag: 0,
            restrict_mask: 0,
            external_fault: false,
            external_score: ExternalScoreSlot::NEUTRAL,
        },
    };
    if use_external_score {
        signal.external_score = req.root_external_score;
    }
    if req.untrusted_ingress {
        signal = signal.with_untrusted_in();
    }
    LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0001,
            write: 0,
        },
        signal,
        base_cost: req.root_base_cost,
        is_required_guard: false,
        is_vetoed: false,
        is_masked: false,
        weak_evidence: false,
    }
}

fn build_branch_spec(
    locality_sig: u32,
    branch: &CompositeBranchInput,
    use_external_score: bool,
    untrusted_ingress: bool,
) -> LocalFrameSpec {
    let mut signal = if branch.unobserved {
        ObservationSignal::unobserved(locality_sig)
    } else {
        ObservationSignal {
            locality_sig,
            pressure_q15: branch.pressure_q15,
            conflict_q7: branch.conflict_q7,
            deficit_q7: branch.deficit_q7,
            confidence_q7: branch.confidence_q7,
            observed: true,
            policy_tag: 0,
            restrict_mask: 0,
            external_fault: false,
            external_score: ExternalScoreSlot::NEUTRAL,
        }
    };
    if use_external_score {
        signal.external_score = branch.external_score;
    }
    if untrusted_ingress {
        signal = signal.with_untrusted_in();
    }
    LocalFrameSpec {
        scope_masks: ScopeMasks {
            focal: 0b0001,
            read: 0b0001,
            write: 0,
        },
        signal,
        base_cost: branch.base_cost,
        is_required_guard: false,
        is_vetoed: branch.is_vetoed,
        is_masked: branch.is_masked,
        weak_evidence: branch.weak_evidence,
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ShadowAblationStage>();
    assert_send_sync::<ShadowAblationProfile>();
    assert_send_sync::<CompositeTurnRequest>();
    assert_send_sync::<CompositeTurnOutcome>();
    assert_send_sync::<BoardStateSnapshot>();
};
