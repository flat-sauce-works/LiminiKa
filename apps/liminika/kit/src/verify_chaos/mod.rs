// name: apps/liminika/kit/src/verify_chaos/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! WASM-compatible (`--no-default-features`) `Verify --chaos` adversarial conformance engine
//! (`0` external deps, `0` OS I/O, `0` LLM, `0 unsafe`, `0 float`):
//! - Pluggable [`VerifyTargetPort`] trait covering built-in `Runtime`, `ShadowCompositeBoard`,
//!   and `InboundGatewayPort` (`MemoryGatewayPort`) targets plus external user-defined targets.
//! - Three automated [`InvariantCheckKind`] classes (`ZeroBitNonInterference`,
//!   `MirrorReplayDeterminism`, `FailClosedConfinement`).
//! - Automatic bounded `ddmin` shrinking via `liminika_runtime::ddmin_minimize_bounded`.
//! - Harmless AI-consumable Schema v1 failure dossier JSON (`0` host paths, `0` real secrets,
//!   `0` raw confined payloads).

/// Pure Schema v1 JSON and text formatters for `Verify --chaos` reports and failure dossiers.
pub mod format;
/// Built-in WASM `MemoryGatewayPort` conformance target (`VerifyTargetPort`).
pub mod gateway_target;
/// Built-in `ShadowCompositeBoard` conformance target (`VerifyTargetPort`).
pub mod shadow_target;
/// Built-in `Runtime` conformance target and shared helpers (`VerifyTargetPort`).
pub mod targets;

use liminika_runtime::{
    FirstDivergenceCell, MAX_DDMIN_EVALUATIONS, RootDomain, TRACE_NO_SLOT, TraceProvenanceStatus,
    ddmin_minimize_bounded, find_host_path_fragment,
};
use liminika_shadow::generate_chaos_schedule;

pub use liminika_shadow::{
    ChaosOp, ChaosOpKind, DEFAULT_CHAOS_SCHEDULE_STEPS, MAX_CHAOS_SCHEDULE_STEPS,
};

pub use self::format::*;
pub use self::gateway_target::*;
pub use self::shadow_target::*;
pub use self::targets::*;

/// Current Schema version emitted in `Verify --chaos` failure dossier JSON (`1`).
pub const CHAOS_DOSSIER_SCHEMA_VERSION: u32 = 1;

/// Maximum seed count permitted in one bounded CLI/API chaos suite invocation (`1,024`).
pub const MAX_CHAOS_SEEDS: u64 = 1_024;

/// Default bounded `ddmin` predicate evaluation ceiling per discovered violation (`256`).
pub const DEFAULT_CHAOS_DDMIN_EVALS: usize = MAX_DDMIN_EVALUATIONS;

/// Target category verified by [`VerifyTargetPort`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChaosTargetKind {
    /// Dual-zone `Runtime` with `0x0403` Level-1 mirror replay and `Lv.0` cross-check.
    Runtime = 0,
    /// `ShadowCompositeBoard` (6-stage ablation, 3+1 lanes, `Sector`, Box-Pareto, NDJSON).
    ShadowBoard = 1,
    /// WASM `MemoryGatewayPort` + `InboundSecurityPolicy` + `PureShadowGatewayHandler`.
    Gateway = 2,
    /// External caller-supplied [`VerifyTargetPort`] implementation.
    Custom = 3,
}

impl ChaosTargetKind {
    /// All three built-in targets evaluated by `--target all`.
    pub const BUILTIN_ALL: [Self; 3] = [Self::Runtime, Self::ShadowBoard, Self::Gateway];

    /// Static lowercase ASCII identifier emitted in failure dossiers and reproduction commands.
    #[inline(always)]
    #[must_use]
    pub const fn as_ascii_label(self) -> &'static str {
        match self {
            Self::Runtime => "runtime",
            Self::ShadowBoard => "shadow",
            Self::Gateway => "gateway",
            Self::Custom => "custom",
        }
    }

    /// Parses a static ASCII built-in target label fail-closed.
    #[must_use]
    pub fn from_ascii_label(raw: &str) -> Option<Self> {
        match raw {
            "runtime" => Some(Self::Runtime),
            "shadow" => Some(Self::ShadowBoard),
            "gateway" => Some(Self::Gateway),
            _ => None,
        }
    }
}

/// CLI/API target selector admitting one built-in target or all three built-in targets.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ChaosTargetSelector {
    /// Run `Runtime` mirror conformance only.
    Runtime = 0,
    /// Run `ShadowCompositeBoard` conformance only.
    ShadowBoard = 1,
    /// Run `InboundGatewayPort` (`MemoryGatewayPort`) conformance only.
    Gateway = 2,
    /// Run all three built-in targets sequentially.
    #[default]
    All = 3,
}

impl ChaosTargetSelector {
    /// Parses `runtime | shadow | gateway | all` fail-closed.
    #[must_use]
    pub fn from_ascii_label(raw: &str) -> Option<Self> {
        match raw {
            "runtime" => Some(Self::Runtime),
            "shadow" => Some(Self::ShadowBoard),
            "gateway" => Some(Self::Gateway),
            "all" => Some(Self::All),
            _ => None,
        }
    }

    /// Static lowercase ASCII label for summaries and commands.
    #[inline(always)]
    #[must_use]
    pub const fn as_ascii_label(self) -> &'static str {
        match self {
            Self::Runtime => "runtime",
            Self::ShadowBoard => "shadow",
            Self::Gateway => "gateway",
            Self::All => "all",
        }
    }

    /// Expands this selector into the ordered slice of built-in [`ChaosTargetKind`] values.
    #[inline(always)]
    #[must_use]
    pub const fn targets(self) -> &'static [ChaosTargetKind] {
        match self {
            Self::Runtime => &[ChaosTargetKind::Runtime],
            Self::ShadowBoard => &[ChaosTargetKind::ShadowBoard],
            Self::Gateway => &[ChaosTargetKind::Gateway],
            Self::All => &ChaosTargetKind::BUILTIN_ALL,
        }
    }
}

/// Three automated invariant check classes enforced by `Verify --chaos`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InvariantCheckKind {
    /// Synthetic canary non-exposure and 0-bit paired-world public output identity (`INV-09`).
    ZeroBitNonInterference = 0,
    /// Live execution matches `replay_level1_skeleton` (`0x0403`) and independent `Lv.0` check.
    MirrorReplayDeterminism = 1,
    /// Vetoed required guards never commit, pre-body rejects read `0 B`, and zero host paths leak.
    FailClosedConfinement = 2,
}

impl InvariantCheckKind {
    /// Static lowercase ASCII identifier emitted in Schema v1 failure dossiers.
    #[inline(always)]
    #[must_use]
    pub const fn as_ascii_label(self) -> &'static str {
        match self {
            Self::ZeroBitNonInterference => "zero_bit_non_interference",
            Self::MirrorReplayDeterminism => "mirror_replay_determinism",
            Self::FailClosedConfinement => "fail_closed_confinement",
        }
    }
}

/// Fixed-width, zero-`String` first-divergence coordinate carried inside a failure dossier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChaosDivergenceCell {
    /// Step index where the invariant failed.
    pub step_index: u64,
    /// Space identifier involved (`0` when target-wide).
    pub space_id: u32,
    /// Root domain code (`0=state`, `1=contact`, `2=trace`, `3=verify`).
    pub domain_code: u8,
    /// Topological DAG layer depth (`0` when non-topological).
    pub layer_depth: u8,
    /// Observed epoch delta at divergence.
    pub epoch_delta: u32,
    /// Lower 4-bit rejected/vetoed branch mask (`0..=0x0F`).
    pub why_rejected_mask: u8,
    /// Provenance status code (`0=valid`, `1=disabled`, `2=protected_violation`, `3=base_drift`).
    pub provenance_code: u8,
    /// Diverged parent slot (`0..=3`, or `0xFF` when none).
    pub diverged_parent_slot: u8,
    /// Diverged parent space identifier (`0` when `diverged_parent_slot == 0xFF`).
    pub diverged_parent_id: u32,
    /// Stable numeric sub-code identifying the failed assertion class.
    pub failure_code: u16,
}

impl ChaosDivergenceCell {
    /// Converts a runtime [`FirstDivergenceCell`] plus numeric `failure_code`.
    #[must_use]
    pub fn from_first_divergence_cell(cell: FirstDivergenceCell, failure_code: u16) -> Self {
        let domain_code = match cell.domain {
            RootDomain::State => 0,
            RootDomain::Contact => 1,
            RootDomain::Trace => 2,
            RootDomain::Verify => 3,
        };
        let provenance_code = match cell.provenance_status {
            TraceProvenanceStatus::Valid => 0,
            TraceProvenanceStatus::Disabled => 1,
            TraceProvenanceStatus::ProtectedViolation => 2,
            TraceProvenanceStatus::BaseDrift => 3,
        };
        Self {
            step_index: cell.step_index,
            space_id: cell.space_id,
            domain_code,
            layer_depth: cell.layer_depth,
            epoch_delta: cell.epoch_delta,
            why_rejected_mask: cell.why_rejected_mask & 0x0F,
            provenance_code,
            diverged_parent_slot: cell.diverged_parent_slot,
            diverged_parent_id: cell.diverged_parent_id,
            failure_code,
        }
    }

    /// Constructs a fixed-width divergence coordinate for non-trace target violations.
    #[inline(always)]
    #[must_use]
    pub const fn synthetic(step_index: u64, space_id: u32, failure_code: u16) -> Self {
        Self {
            step_index,
            space_id,
            domain_code: 3,
            layer_depth: 0,
            epoch_delta: 0,
            why_rejected_mask: 0,
            provenance_code: 2,
            diverged_parent_slot: TRACE_NO_SLOT,
            diverged_parent_id: 0,
            failure_code,
        }
    }

    /// Static lowercase ASCII domain label (`state|contact|trace|verify`).
    #[inline(always)]
    #[must_use]
    pub const fn domain_label(self) -> &'static str {
        match self.domain_code {
            0 => "state",
            1 => "contact",
            2 => "trace",
            _ => "verify",
        }
    }

    /// Static lowercase ASCII provenance label.
    #[inline(always)]
    #[must_use]
    pub const fn provenance_label(self) -> &'static str {
        match self.provenance_code {
            0 => "valid",
            1 => "disabled",
            2 => "protected_violation",
            _ => "base_drift",
        }
    }
}

/// Violation reported by a [`VerifyTargetPort`] when an invariant fails on a schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChaosViolation {
    /// Invariant class that failed.
    pub invariant: InvariantCheckKind,
    /// Fixed-width divergence coordinate.
    pub divergence: ChaosDivergenceCell,
}

/// Non-vacuous execution counters proving built-in conformance targets actually exercised
/// shared confined interventions, non-empty `0x0403` mirror replays, pre-body `0 B` rejections,
/// independent `Lv.0` reference evaluations, and fail-closed veto boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChaosHitCounts {
    /// Real paired-world `Confined` interventions executed on shared boards or runtimes.
    pub shared_confined_interventions: u64,
    /// Non-empty `0x0403` `replay_level1_skeleton` verifications executed.
    pub non_empty_level1_replays: u64,
    /// Pre-body `0 B` rejections verified across auth/Host/Origin/Sec-Fetch/body caps.
    pub pre_body_zero_byte_rejects: u64,
    /// Independent `Lv.0` evaluation cross-checks executed.
    pub lv0_reference_checks: u64,
    /// Fail-closed veto, empty-scope, and unsatisfiable-mediation rejections verified.
    pub fail_closed_veto_checks: u64,
}

/// Pluggable conformance target port allowing both built-in LiminiKa engines and external custom
/// adapters to be verified, shrunk via `ddmin`, and reported as Schema v1 failure dossiers.
pub trait VerifyTargetPort {
    /// Returns the static target category label for dossiers and reproduction commands.
    fn target_kind(&self) -> ChaosTargetKind;

    /// Evaluates `ops` deterministically from a clean initial state under `seed`.
    ///
    /// # Errors
    /// Returns [`ChaosViolation`] on the first detected invariant failure.
    fn evaluate_schedule(&self, seed: u64, ops: &[ChaosOp]) -> Result<(), ChaosViolation>;

    /// Evaluates `ops` while recording non-vacuous execution counts into `hits`.
    ///
    /// Defaults to forwarding to [`Self::evaluate_schedule`] for external target implementations.
    ///
    /// # Errors
    /// Returns [`ChaosViolation`] on the first detected invariant failure.
    fn evaluate_schedule_with_hits(
        &self,
        seed: u64,
        ops: &[ChaosOp],
        _hits: &mut ChaosHitCounts,
    ) -> Result<(), ChaosViolation> {
        self.evaluate_schedule(seed, ops)
    }
}

/// Bounded `ddmin` shrinking summary embedded inside [`ChaosFailureDossier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChaosDdminSummary {
    /// Schedule length before shrinking.
    pub original_len: usize,
    /// Minimized reproducing schedule length.
    pub minimal_len: usize,
    /// Predicate evaluations executed during shrinking.
    pub probes_executed: u32,
    /// `true` iff shrinking hit the step or evaluation ceiling before full convergence.
    pub truncated: bool,
}

/// Harmless, AI-consumable Schema v1 failure dossier emitted when an invariant fails (`0` host
/// paths, `0` real secrets, `0` raw confined text).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChaosFailureDossier {
    /// Fixed schema version (`CHAOS_DOSSIER_SCHEMA_VERSION == 1`).
    pub schema_version: u32,
    /// Root `u64` seed that triggered the violation.
    pub seed: u64,
    /// Target category where the violation occurred.
    pub target_kind: ChaosTargetKind,
    /// Violated invariant category.
    pub violated_invariant: InvariantCheckKind,
    /// First divergence coordinate of the minimized schedule.
    pub first_divergence_cell: ChaosDivergenceCell,
    /// Bounded `ddmin` shrinking telemetry.
    pub ddmin: ChaosDdminSummary,
    /// Minimized reproducing operation subsequence.
    pub minimal_ops: Vec<ChaosOp>,
    /// Verified host-path-free ASCII CLI reproduction command.
    pub repro_command: String,
}

/// Bounded multi-seed chaos verification configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChaosSuiteConfig {
    /// Initial `u64` seed value.
    pub start_seed: u64,
    /// Number of consecutive seeds to evaluate (`1..=MAX_CHAOS_SEEDS`).
    pub seed_count: u64,
    /// Operations per seed (`1..=MAX_CHAOS_SCHEDULE_STEPS`).
    pub steps_per_seed: usize,
    /// Maximum `ddmin` predicate evaluations when shrinking a failure.
    pub ddmin_max_evals: usize,
}

impl Default for ChaosSuiteConfig {
    fn default() -> Self {
        Self {
            start_seed: 0,
            seed_count: 1,
            steps_per_seed: DEFAULT_CHAOS_SCHEDULE_STEPS,
            ddmin_max_evals: DEFAULT_CHAOS_DDMIN_EVALS,
        }
    }
}

/// Complete deterministic summary produced by [`run_builtin_chaos_suite`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChaosSuiteReport {
    /// `true` iff all selected targets passed all seeds with zero invariant violations.
    pub passed: bool,
    /// Target selector used for this run.
    pub selector: ChaosTargetSelector,
    /// Number of distinct targets configured for this run.
    pub targets_evaluated: usize,
    /// Initial seed configured for this run.
    pub start_seed: u64,
    /// Number of seeds evaluated before completion or first failure.
    pub seeds_evaluated: u64,
    /// Operations generated per seed.
    pub steps_per_seed: usize,
    /// Total schedule operations evaluated across targets and seeds prior to any shrinking.
    pub total_ops_executed: u64,
    /// Aggregate non-vacuous execution counts proving critical checks actually ran.
    pub hit_counts: ChaosHitCounts,
    /// First minimized Schema v1 failure dossier (`None` when `passed == true`).
    pub failure_dossier: Option<ChaosFailureDossier>,
}

fn build_verified_repro_command(target: ChaosTargetKind, seed: u64, steps: usize) -> String {
    let cmd = match target {
        ChaosTargetKind::Custom => format!("custom_target(seed={seed}, steps={steps})"),
        _ => format!(
            "liminika verify --chaos --target {} --seed {seed} --steps {steps} --json",
            target.as_ascii_label()
        ),
    };
    if find_host_path_fragment(&cmd).is_some() {
        return "[redacted_host_path]".to_string();
    }
    cmd
}

/// Runs a seeded adversarial schedule against any [`VerifyTargetPort`] and, upon detecting any
/// violation, automatically shrinks the failing operation sequence via [`ddmin_minimize_bounded`]
/// and returns a harmless Schema v1 [`ChaosFailureDossier`].
#[must_use]
pub fn run_chaos_for_target<T: VerifyTargetPort + ?Sized>(
    target: &T,
    seed: u64,
    steps: usize,
    ddmin_max_evals: usize,
) -> Option<ChaosFailureDossier> {
    let mut unused_hits = ChaosHitCounts::default();
    run_chaos_for_target_with_hits(target, seed, steps, ddmin_max_evals, &mut unused_hits)
}

/// Runs a seeded adversarial schedule against any [`VerifyTargetPort`], accumulating non-vacuous
/// execution counts into `hits`, and returns a `ddmin`-shrunk Schema v1 [`ChaosFailureDossier`]
/// if any invariant fails.
#[must_use]
pub fn run_chaos_for_target_with_hits<T: VerifyTargetPort + ?Sized>(
    target: &T,
    seed: u64,
    steps: usize,
    ddmin_max_evals: usize,
    hits: &mut ChaosHitCounts,
) -> Option<ChaosFailureDossier> {
    let clamped_steps = steps.clamp(1, MAX_CHAOS_SCHEDULE_STEPS);
    let schedule = generate_chaos_schedule(seed, clamped_steps);
    let initial_err = match target.evaluate_schedule_with_hits(seed, &schedule, hits) {
        Ok(()) => return None,
        Err(violation) => violation,
    };

    let target_kind = target.target_kind();
    let eval_cap = ddmin_max_evals.min(MAX_DDMIN_EVALUATIONS);
    let ddmin_rep =
        ddmin_minimize_bounded(
            &schedule,
            MAX_CHAOS_SCHEDULE_STEPS,
            eval_cap,
            |sub| match target.evaluate_schedule(seed, sub) {
                Err(v) => {
                    v.invariant == initial_err.invariant
                        && v.divergence.failure_code == initial_err.divergence.failure_code
                }
                Ok(()) => false,
            },
        );

    let (minimal_ops, minimal_violation, truncated) =
        match target.evaluate_schedule(seed, &ddmin_rep.minimal_events) {
            Err(v)
                if v.invariant == initial_err.invariant
                    && v.divergence.failure_code == initial_err.divergence.failure_code =>
            {
                (ddmin_rep.minimal_events, v, ddmin_rep.truncated)
            }
            _ => (schedule, initial_err, true),
        };

    let repro_command = build_verified_repro_command(target_kind, seed, clamped_steps);

    Some(ChaosFailureDossier {
        schema_version: CHAOS_DOSSIER_SCHEMA_VERSION,
        seed,
        target_kind,
        violated_invariant: minimal_violation.invariant,
        first_divergence_cell: minimal_violation.divergence,
        ddmin: ChaosDdminSummary {
            original_len: ddmin_rep.original_len,
            minimal_len: minimal_ops.len(),
            probes_executed: ddmin_rep.probes_executed,
            truncated,
        },
        minimal_ops,
        repro_command,
    })
}

/// Executes the built-in `Verify --chaos` conformance suite over the selected target(s) across
/// `cfg.seed_count` consecutive deterministic seeds, halting fail-closed with a `ddmin`-shrunk
/// Schema v1 dossier upon the first violation.
#[must_use]
pub fn run_builtin_chaos_suite(
    selector: ChaosTargetSelector,
    cfg: ChaosSuiteConfig,
) -> ChaosSuiteReport {
    let seed_count = cfg.seed_count.clamp(1, MAX_CHAOS_SEEDS);
    let steps = cfg.steps_per_seed.clamp(1, MAX_CHAOS_SCHEDULE_STEPS);
    let target_kinds = selector.targets();

    let runtime_target = RuntimeMirrorTarget::new();
    let shadow_target = ShadowBoardTarget::new();
    let gateway_target = GatewayMemoryTarget::new();

    let mut seeds_done = 0u64;
    let mut total_ops = 0u64;
    let mut hit_counts = ChaosHitCounts::default();

    for offset in 0..seed_count {
        let seed = cfg.start_seed.wrapping_add(offset);
        seeds_done += 1;
        for &kind in target_kinds {
            total_ops = total_ops.saturating_add(steps as u64);
            let dossier = match kind {
                ChaosTargetKind::Runtime => run_chaos_for_target_with_hits(
                    &runtime_target,
                    seed,
                    steps,
                    cfg.ddmin_max_evals,
                    &mut hit_counts,
                ),
                ChaosTargetKind::ShadowBoard => run_chaos_for_target_with_hits(
                    &shadow_target,
                    seed,
                    steps,
                    cfg.ddmin_max_evals,
                    &mut hit_counts,
                ),
                ChaosTargetKind::Gateway => run_chaos_for_target_with_hits(
                    &gateway_target,
                    seed,
                    steps,
                    cfg.ddmin_max_evals,
                    &mut hit_counts,
                ),
                ChaosTargetKind::Custom => None,
            };
            if let Some(failure) = dossier {
                return ChaosSuiteReport {
                    passed: false,
                    selector,
                    targets_evaluated: target_kinds.len(),
                    start_seed: cfg.start_seed,
                    seeds_evaluated: seeds_done,
                    steps_per_seed: steps,
                    total_ops_executed: total_ops,
                    hit_counts,
                    failure_dossier: Some(failure),
                };
            }
        }
    }

    ChaosSuiteReport {
        passed: true,
        selector,
        targets_evaluated: target_kinds.len(),
        start_seed: cfg.start_seed,
        seeds_evaluated: seeds_done,
        steps_per_seed: steps,
        total_ops_executed: total_ops,
        hit_counts,
        failure_dossier: None,
    }
}
