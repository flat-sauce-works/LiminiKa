// name: apps/liminika/kit/src/shadow/control/ablation.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Six-stage colorless `Shadow` ablation selector, resolved capability profile, and fixed-width
//! composite turn request, outcome, and state snapshot types (`0` external deps, `0` OS I/O,
//! `0 unsafe`, WASM-compatible).

use liminika_shadow::{
    BoundSummary, ExpansionBudget, ExpansionPolicy, ExternalScoreSlot, MediationVerdict,
    PartitionPlan, PublicContinuationPlan, PublicParetoReport, PublicShadowTelemetryEvent,
    SHADOW_TREE_MAX_WIDTH, ShadowSearchError, UndirectedFragment,
};

use crate::error::KitError;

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

/// Anonymous, pure-integer, PII-zero public host-axis telemetry snapshot (`Copy`, `0` float,
/// `0` device names/hostnames/paths, WASM-compatible).
///
/// Feeds optional host-side resource headroom and folded `Lv.2` [`BoundSummary`] into
/// [`crate::ShadowCompositeBoard`] budget derivation while keeping `substrate/*` and `adapters/*`
/// completely free of hardware-specific probe commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PublicHostAxisSnapshot {
    /// Tightest observed anonymous host headroom in Q0.7 (`0..=128`), or `None` when unobserved.
    pub observed_headroom_q7: Option<u8>,
    /// `true` iff an anonymous host axis is under sustained pressure.
    pub any_observed_pressure: bool,
    /// `true` iff an anonymous host axis breached a hard ceiling or fault threshold.
    pub ceiling_or_fault: bool,
    /// Optional folded `Lv.2` [`BoundSummary`] from a strictly public `BoundBank`.
    pub bound_summary: Option<BoundSummary>,
    /// Optional anonymous device memory used in MiB (`0` device names).
    pub device_mem_used_mib: Option<u32>,
    /// Optional anonymous device memory total in MiB (`0` device names).
    pub device_mem_total_mib: Option<u32>,
    /// Optional anonymous thermal reading in degrees Celsius.
    pub host_temp_c: Option<u16>,
    /// Optional anonymous system memory used in MiB.
    pub ram_used_mib: Option<u32>,
    /// Optional anonymous system memory total in MiB.
    pub ram_total_mib: Option<u32>,
}

/// Physical safety-margin free-memory floor (`2,048 MiB`) at or above which device memory
/// headroom reports nominal `Q7_UNIT` (`128`), avoiding false contraction on healthy loaded
/// workloads while staying independent of hardware model names.
pub const DEVICE_MEM_NOMINAL_FREE_MIB: u32 = 2_048;

/// Physical safety-margin critical free-memory floor (`512 MiB`) at or below which device memory
/// headroom drops to `0` to prevent host-memory paging thrashing.
pub const DEVICE_MEM_CRITICAL_FREE_MIB: u32 = 512;

/// Pure-integer physical safety-margin projection mapping anonymous free/total device memory in
/// MiB onto Q0.7 headroom (`0..=128`) without hardware-specific model tiers.
///
/// Uses `nominal_free = min(DEVICE_MEM_NOMINAL_FREE_MIB, total_mib / 2)` and
/// `critical_free = min(DEVICE_MEM_CRITICAL_FREE_MIB, nominal_free / 2)` so large and small
/// devices alike stay nominal while sufficient spill margin remains (`>= 2,048 MiB`) and contract
/// cleanly when free memory enters the spill danger band (`< ~1.1 GiB` for
/// `tight_headroom_q7 = 48`).
#[inline]
#[must_use]
pub const fn derive_device_mem_headroom_q7(
    device_mem_free_mib: u32,
    device_mem_total_mib: u32,
) -> u8 {
    if device_mem_total_mib == 0 {
        return 0;
    }
    let half_total = device_mem_total_mib / 2;
    let nominal_raw = if half_total < DEVICE_MEM_NOMINAL_FREE_MIB {
        half_total
    } else {
        DEVICE_MEM_NOMINAL_FREE_MIB
    };
    let nominal_free = if nominal_raw == 0 { 1 } else { nominal_raw };
    let half_nominal = nominal_free / 2;
    let critical_free = if half_nominal < DEVICE_MEM_CRITICAL_FREE_MIB {
        half_nominal
    } else {
        DEVICE_MEM_CRITICAL_FREE_MIB
    };
    if device_mem_free_mib >= nominal_free {
        return 128;
    }
    if device_mem_free_mib <= critical_free {
        return 0;
    }
    let span = nominal_free - critical_free;
    let above = device_mem_free_mib - critical_free;
    let scaled = ((above as u64) * 128) / (span as u64);
    if scaled > 128 { 128 } else { scaled as u8 }
}

impl PublicHostAxisSnapshot {
    /// Validates all bounded Q0.7 members fail-closed (`0..=128`).
    ///
    /// # Errors
    /// Returns [`KitError::Shadow`] (`InvalidBudget`) when any headroom member exceeds `128`.
    #[inline]
    pub const fn validate(&self) -> Result<(), KitError> {
        if let Some(hr) = self.observed_headroom_q7
            && hr > 128
        {
            return Err(KitError::Shadow(ShadowSearchError::InvalidBudget));
        }
        if let Some(s) = self.bound_summary
            && s.min_headroom_q7 > 128
        {
            return Err(KitError::Shadow(ShadowSearchError::InvalidBudget));
        }
        Ok(())
    }

    /// Resolves the authoritative Q0.7 headroom reading from this snapshot:
    /// - `ceiling_or_fault == true` -> `Some(0)`
    /// - Explicit `observed_headroom_q7` -> `Some(hr)`
    /// - Otherwise, if `(device_mem_used_mib, device_mem_total_mib)` are populated with
    ///   `total > 0` -> [`derive_device_mem_headroom_q7`] over `total.saturating_sub(used)`.
    #[inline]
    #[must_use]
    pub const fn effective_headroom_q7(&self) -> Option<u8> {
        if self.ceiling_or_fault {
            return Some(0);
        }
        if let Some(hr) = self.observed_headroom_q7 {
            return Some(hr);
        }
        if let (Some(used), Some(total)) = (self.device_mem_used_mib, self.device_mem_total_mib)
            && total > 0
        {
            return Some(derive_device_mem_headroom_q7(
                total.saturating_sub(used),
                total,
            ));
        }
        None
    }

    /// Returns `true` when at least one headroom, pressure, ceiling, device-memory margin, or
    /// `BoundSummary` control input is populated.
    #[inline]
    #[must_use]
    pub const fn has_control_signal(&self) -> bool {
        self.observed_headroom_q7.is_some()
            || self.any_observed_pressure
            || self.ceiling_or_fault
            || self.bound_summary.is_some()
            || (self.device_mem_used_mib.is_some()
                && match self.device_mem_total_mib {
                    Some(total) => total > 0,
                    None => false,
                })
    }
}

/// Single authoritative resolution of ideal [`ShadowAblationProfile`] ceilings against runtime
/// [`ExpansionBudget`] for one composite turn (`Copy`, `0` float).
///
/// Resolved once at turn entry so tree expansion, continuation planning, and request projection
/// consume one unified ceiling rather than mixing raw profile limits with contracted budgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EffectiveTurnPlan {
    budget: ExpansionBudget,
    expand_width_cap: u8,
    expand_depth_cap: u8,
    raw_budget_width: u8,
    raw_budget_depth: u8,
    budget_contracted: bool,
    pressure_contracted: bool,
}

impl EffectiveTurnPlan {
    /// Resolves `profile` and telemetry-derived `raw_budget` against `policy` into a single
    /// structurally consistent [`EffectiveTurnPlan`].
    #[must_use]
    pub const fn resolve(
        policy: &ExpansionPolicy,
        profile: ShadowAblationProfile,
        raw_budget: ExpansionBudget,
    ) -> Self {
        let budget = if profile.max_expand_depth == 0 {
            raw_budget.clamp_dimensions(1, 1)
        } else if raw_budget.depth > profile.max_expand_depth {
            raw_budget.clamp_dimensions(raw_budget.width, profile.max_expand_depth)
        } else {
            raw_budget
        };

        let (expand_width_cap, expand_depth_cap, nominal_expand_width, nominal_expand_depth) =
            if profile.max_expand_depth == 0 {
                (0u8, 0u8, 0u8, 0u8)
            } else {
                let eff_d = if budget.depth < profile.max_expand_depth {
                    budget.depth
                } else {
                    profile.max_expand_depth
                };
                let nom_d = if policy.max_depth < profile.max_expand_depth {
                    policy.max_depth
                } else {
                    profile.max_expand_depth
                };
                (budget.width, eff_d, policy.max_width, nom_d)
            };

        let budget_contracted =
            expand_width_cap < nominal_expand_width || expand_depth_cap < nominal_expand_depth;
        let pressure_contracted = raw_budget.width < policy.max_width
            || raw_budget.depth < policy.max_depth
            || raw_budget.max_nodes < policy.max_nodes
            || raw_budget.max_chunks < policy.max_chunks_per_branch;

        Self {
            budget,
            expand_width_cap,
            expand_depth_cap,
            raw_budget_width: raw_budget.width,
            raw_budget_depth: raw_budget.depth,
            budget_contracted,
            pressure_contracted,
        }
    }

    /// Returns the resolved, validated [`ExpansionBudget`] governing this turn.
    #[inline(always)]
    #[must_use]
    pub const fn budget(&self) -> ExpansionBudget {
        self.budget
    }

    /// Returns the effective child branching width cap (`0` for root-only stages, else `1..=4`).
    #[inline(always)]
    #[must_use]
    pub const fn expand_width_cap(&self) -> u8 {
        self.expand_width_cap
    }

    /// Returns the effective child expansion depth cap (`0` for root-only stages, else `1..=4`).
    #[inline(always)]
    #[must_use]
    pub const fn expand_depth_cap(&self) -> u8 {
        self.expand_depth_cap
    }

    /// Returns the active total node ceiling (`1..=85`).
    #[inline(always)]
    #[must_use]
    pub const fn max_nodes(&self) -> u16 {
        self.budget.max_nodes
    }

    /// Returns `true` iff child expansion at 1-based `depth` (`1` = depth-1, `2` = depth-2) is
    /// permitted by both the ablation profile and the contracted runtime budget.
    #[inline(always)]
    #[must_use]
    pub const fn allows_depth(&self, depth: u8) -> bool {
        depth >= 1 && depth <= self.expand_depth_cap
    }

    /// Returns `true` iff inserting one additional node remains within `self.max_nodes()`.
    #[inline(always)]
    #[must_use]
    pub const fn can_add_node(&self, current_nodes: usize) -> bool {
        current_nodes < (self.budget.max_nodes as usize)
    }

    /// Returns `true` strictly when load/headroom actually contracted the search width or depth
    /// permitted by the active ablation profile (`false` on nominal turns and root-only stages).
    #[inline(always)]
    #[must_use]
    pub const fn budget_contracted(&self) -> bool {
        self.budget_contracted
    }

    /// Returns `true` iff telemetry pressure contracted any raw budget dimension (`width`,
    /// `depth`, `max_nodes`, or `max_chunks`) below nominal `ExpansionPolicy` ceilings.
    #[inline(always)]
    #[must_use]
    pub const fn pressure_contracted(&self) -> bool {
        self.pressure_contracted
    }

    /// Returns the pre-profile telemetry-derived raw width (`1..=4`).
    #[inline(always)]
    #[must_use]
    pub const fn raw_budget_width(&self) -> u8 {
        self.raw_budget_width
    }

    /// Returns the pre-profile telemetry-derived raw depth (`1..=4`).
    #[inline(always)]
    #[must_use]
    pub const fn raw_budget_depth(&self) -> u8 {
        self.raw_budget_depth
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
    /// Optional anonymous public host-axis telemetry snapshot folded into budget derivation.
    pub host_axis: Option<PublicHostAxisSnapshot>,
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
            host_axis: None,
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
    /// Single-source-of-truth resolved turn budget and contraction state.
    pub effective_plan: EffectiveTurnPlan,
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

impl CompositeTurnOutcome {
    /// Returns `true` strictly when load/headroom contracted the profile's permitted expansion
    /// width or depth (`0` false positives on nominal turns and root-only stages).
    #[inline(always)]
    #[must_use]
    pub const fn budget_contracted(&self) -> bool {
        self.effective_plan.budget_contracted()
    }

    /// Returns `true` iff telemetry pressure contracted any raw budget dimension below nominal
    /// policy ceilings on this turn.
    #[inline(always)]
    #[must_use]
    pub const fn pressure_contracted(&self) -> bool {
        self.effective_plan.pressure_contracted()
    }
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
    assert_send_sync::<PublicHostAxisSnapshot>();
    assert_send_sync::<EffectiveTurnPlan>();
    assert_send_sync::<CompositeTurnRequest>();
    assert_send_sync::<CompositeTurnOutcome>();
    assert_send_sync::<BoardStateSnapshot>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shadow::control::ShadowCompositeBoard;
    use liminika_shadow::NullContextProvider;

    #[test]
    fn device_mem_headroom_curve_keeps_healthy_margin_nominal_and_contracts_on_real_crunch() {
        assert_eq!(derive_device_mem_headroom_q7(3_600, 12_282), 128);
        assert_eq!(derive_device_mem_headroom_q7(2_048, 12_282), 128);
        assert!(
            derive_device_mem_headroom_q7(1_536, 12_282)
                > ExpansionPolicy::DEFAULT.tight_headroom_q7
        );
        assert!(
            derive_device_mem_headroom_q7(1_024, 12_282)
                <= ExpansionPolicy::DEFAULT.tight_headroom_q7
        );
        assert!(
            derive_device_mem_headroom_q7(768, 12_282)
                <= ExpansionPolicy::DEFAULT.tight_headroom_q7 / 2
        );
        assert_eq!(derive_device_mem_headroom_q7(512, 12_282), 0);
        assert_eq!(derive_device_mem_headroom_q7(0, 12_282), 0);
        assert_eq!(derive_device_mem_headroom_q7(1_024, 2_048), 128);
        assert_eq!(derive_device_mem_headroom_q7(512, 2_048), 0);

        // Board budget derivation via device-memory MiB alone (without explicit
        // observed_headroom_q7): healthy 8.4/12.3 GiB workload stays nominal (0% contraction),
        // while 11.3/12.3 GiB (~1.0 GiB free) contracts cleanly and 11.8/12.3 GiB (<=512 MiB
        // free) hits severe 1x1.
        let mut board = ShadowCompositeBoard::new(
            ExpansionPolicy::DEFAULT,
            ShadowAblationStage::FullTreeSearch,
        )
        .expect("board");

        let nominal_req = CompositeTurnRequest {
            ablation_stage: Some(ShadowAblationStage::FullTreeSearch),
            host_axis: Some(PublicHostAxisSnapshot {
                device_mem_used_mib: Some(8_400),
                device_mem_total_mib: Some(12_282),
                ..PublicHostAxisSnapshot::default()
            }),
            ..CompositeTurnRequest::default()
        };
        let out_nom = board
            .step_public(&nominal_req, &NullContextProvider)
            .expect("nominal");
        assert!(!out_nom.pressure_contracted());
        assert!(!out_nom.budget_contracted());
        assert_eq!(out_nom.effective_plan.expand_width_cap(), 4);

        let crunch_req = CompositeTurnRequest {
            ablation_stage: Some(ShadowAblationStage::FullTreeSearch),
            host_axis: Some(PublicHostAxisSnapshot {
                device_mem_used_mib: Some(11_258),
                device_mem_total_mib: Some(12_282),
                ..PublicHostAxisSnapshot::default()
            }),
            ..CompositeTurnRequest::default()
        };
        let out_crunch = board
            .step_public(&crunch_req, &NullContextProvider)
            .expect("crunch");
        assert!(out_crunch.pressure_contracted());
        assert!(out_crunch.budget_contracted());
        assert_eq!(out_crunch.effective_plan.expand_width_cap(), 2);

        let spill_req = CompositeTurnRequest {
            ablation_stage: Some(ShadowAblationStage::FullTreeSearch),
            host_axis: Some(PublicHostAxisSnapshot {
                device_mem_used_mib: Some(11_800),
                device_mem_total_mib: Some(12_282),
                ..PublicHostAxisSnapshot::default()
            }),
            ..CompositeTurnRequest::default()
        };
        let out_spill = board
            .step_public(&spill_req, &NullContextProvider)
            .expect("spill");
        assert!(out_spill.pressure_contracted());
        assert_eq!(out_spill.effective_plan.expand_width_cap(), 1);
        assert_eq!(out_spill.effective_plan.expand_depth_cap(), 1);
    }
}
