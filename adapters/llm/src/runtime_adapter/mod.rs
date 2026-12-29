// name: adapters/llm/src/runtime_adapter/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Upper-layer `ExecutorSlotId <-> LlmSlot` lifecycle adapter synchronizing
//! `liminika-runtime` [`liminika_runtime::Runtime`] (single state SSOT) and
//! [`liminika_runtime::ResourceBroker`] contention arbitration with a shared-model, byte-budgeted
//! CPU-RAM LRU <-> `.lmnkc` [`LlmSlotCache`].
//!
//! # Single State SSOT & Hybrid Two-Layer Boundary
//! - `Runtime` is the **sole authoritative owner** of per-space kernel state (`KernelState`,
//!   `BoundBank`, `TraceBank`, epoch clocks, and `MapTelemetryIndex`).
//! - [`LlmSlot`] holds strictly model-side calibration artifacts (`Arc<CalibrationProfile>`,
//!   `Arc<SimHashEncoder>`) and lightweight text lookup memory (`ShortTextMemory`) — zero
//!   duplicated kernel state banks.
//! - Every [`PagedLlmRuntime::step_space`] emits a `.lmnkc`-free [`LlmContourDirective`] via
//!   [`LlmContourProjector`] (usable directly by sidecar runtimes such as `llama.cpp`), while
//!   optional deep RoPE phase steering ([`SteeredPhaseOutcome`]) is produced strictly through
//!   [`DeepRopeSteerer`] under a live `Lv.1` `Clearance<Action, JunctionMatchInfo>` witness.
//! - Scaling from `16` to `4,096` spaces incurs **`0 B` device-memory growth**: all resident slots
//!   live in a byte-budgeted CPU RAM LRU working set backed by confined SSD `.lmnkc` caches.

mod broker_client;
mod slot_cache;
mod turn_pipeline;

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use liminika_kernel::{JunctionMatchInfo, StepBudget};
use liminika_liminal::{
    Clearance, Commit, Lacuna, POLICY_TAG_SECRET, PULSE_FLAG_POLICY_VETO, PolicyTag, Q15_UNIT,
    RESTRICT_NO_EGRESS,
};
use liminika_runtime::{
    AxisTelemetrySnapshot, DecayUnitSec, EXT_CACHE, ExecutorSlotId, GraphBlueprint,
    HumanPersistentReleaseWitness, PagerError, PathGuardError, ResidencyReleaseReport, Runtime,
    RuntimeError, SpaceId, StepOutcome, StepRequest, TelemetryScope, TopologyGraph, WallClockSec,
    WholeView,
};

use crate::calibration::CalibrationError;
use crate::confinement::{PackScope, REDACTED_LABEL, TextSensitivity, scrub_string_capacity};
use crate::contour::{LlmContourDirective, LlmContourProjector};
use crate::diagnostics::{DiagnosticEventCode, SanitizedEvent};
use crate::kernel_adapter::{
    DEFAULT_MEMORY_CAPACITY, LlmTurnInput, ShortTextEntry, ShortTextMemory,
};
use crate::packer::BudgetHint;
use crate::steerer::{DeepRopeSteerer, SteeredPhaseOutcome};

pub use self::broker_client::{
    DEFAULT_MAX_QUARANTINED_RESTORE_SLOTS, LlmBrokerClient, MAX_QUARANTINED_RESTORE_SLOTS,
    MAX_RESTORE_RETRIES,
};
pub use self::slot_cache::{LlmSlot, LlmSlotCache, LlmSlotStats, SlotMatchConfig};
pub use self::turn_pipeline::sidecar_text_locality_sig;

use self::turn_pipeline::{
    SlotSyncHook, TurnControlFlags, TurnTelemetrySource, build_topology_turn_input,
    prepare_sidecar_features, prepare_turn_features,
};

/// Guaranteed device-memory residency growth per additional paged LLM space (`0 B`).
pub const DEVICE_MEM_DELTA_BYTES: usize = 0;

impl SanitizedEvent {
    /// Constructs a [`SanitizedEvent`] directly from runtime [`SpaceId`] and [`TelemetryScope`].
    #[inline]
    #[must_use]
    pub const fn from_telemetry_scope(
        space_id: SpaceId,
        epoch: liminika_liminal::LogicalEpoch,
        lacuna: Lacuna,
        tension_kind: liminika_liminal::TensionKind,
        scope: TelemetryScope,
        code: DiagnosticEventCode,
    ) -> Self {
        let pack_scope = match scope {
            TelemetryScope::PublicOnly => PackScope::PublicOnly,
            TelemetryScope::LocalInclusive => PackScope::LocalInclusive,
        };
        Self::new(space_id.0, epoch, lacuna, tension_kind, pack_scope, code)
    }
}

impl From<TelemetryScope> for PackScope {
    #[inline]
    fn from(scope: TelemetryScope) -> Self {
        match scope {
            TelemetryScope::PublicOnly => Self::PublicOnly,
            TelemetryScope::LocalInclusive => Self::LocalInclusive,
        }
    }
}

impl BudgetHint {
    /// Tightens headroom and minimal-context hints from an observed runtime
    /// [`AxisTelemetrySnapshot`] (`observed_mask == 0` leaves `self` untouched).
    #[inline]
    #[must_use]
    pub const fn with_axis_telemetry(self, snapshot: &AxisTelemetrySnapshot) -> Self {
        self.with_observed_headroom(
            snapshot.observed_tightest_headroom_q7(),
            snapshot.any_observed_pressure(),
        )
    }
}

impl LlmContourProjector {
    /// Projects a [`LlmContourDirective`] directly from a full `Lv.3` [`StepOutcome`],
    /// incorporating macro spread, absence decay ticks, and on-demand `Timeless`
    /// cross-boundary consultations.
    #[must_use]
    pub fn project_from_outcome(outcome: &StepOutcome) -> LlmContourDirective {
        let timeless_count = outcome.timeless_links_consulted.min(usize::from(u16::MAX)) as u16;
        Self::project_from_decision_with_context(
            &outcome.decision,
            &outcome.pulse,
            outcome.tension,
            outcome.macro_spread_q7,
            outcome.absence_ticks,
            timeless_count,
        )
    }
}

/// Maximum allowed `.lmnkc` cache size read from SSD (`16 MiB`).
pub const MAX_LMNKC_BYTES: usize = 16 * 1024 * 1024;

/// Maximum protected focus-floor slot count (active focused space + immediate parent hub)
/// preserved against soft byte-budget or broker eviction to prevent multi-hop unfold thrashing.
pub const MAX_FOCUS_FLOOR_SLOTS: usize = 2;

/// Structured fail-closed error returned by [`LlmSlotCache`] and [`PagedLlmRuntime`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlmRuntimeError {
    /// Underlying `liminika-runtime` [`Runtime`] failure.
    Runtime(RuntimeError),
    /// Confined SSD path guard rejection.
    PathGuard(PathGuardError),
    /// `.lmnkc` calibration codec or model fingerprint mismatch failure for a bound slot (fail-closed).
    Calibration {
        /// Offending executor slot handle.
        slot: ExecutorSlotId,
        /// Underlying codec error (e.g., [`CalibrationError::FingerprintMismatch`]).
        error: CalibrationError,
    },
    /// Shared `.lmnkc` calibration codec failure not tied to a single executor slot (zero raw path
    /// payload).
    SharedCalibration {
        /// Underlying codec error.
        error: CalibrationError,
    },
    /// Space or direct slot lookup referenced an unregistered [`ExecutorSlotId`] or had no binding.
    UnregisteredSlot {
        /// Space identifier, when triggered in the context of a specific space.
        space: Option<SpaceId>,
        /// Missing slot identifier, if bound or explicitly requested.
        slot: Option<ExecutorSlotId>,
    },
    /// `.lmnkc` path did not use the universal `.lmnkc` extension (zero raw path payload).
    InvalidCacheExtension,
    /// Decoded [`crate::calibration::CalibrationProfile`] failed model-slot SimHash or dimension check.
    SlotConstructionFailed(ExecutorSlotId),
    /// Sanitized bounded filesystem I/O error (structured `ErrorKind` only; zero raw path text).
    Io {
        /// Sanitized OS I/O error kind.
        kind: std::io::ErrorKind,
        /// Optional executor slot identifier associated with the I/O failure.
        slot: Option<ExecutorSlotId>,
    },
}

impl fmt::Display for LlmRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Runtime(e) => write!(f, "domain runtime error: {e}"),
            Self::PathGuard(e) => write!(f, "cache path guard error: {e}"),
            Self::Calibration { slot, error } => {
                write!(f, "calibration cache fault for slot {}: {error}", slot.0)
            }
            Self::SharedCalibration { error } => {
                write!(f, "shared calibration cache fault: {error}")
            }
            Self::UnregisteredSlot { space, slot } => match (space, slot) {
                (Some(sp), Some(s)) => write!(
                    f,
                    "space {} references unregistered executor slot {}",
                    sp.0, s.0
                ),
                (Some(sp), None) => write!(f, "space {} has no bound executor slot", sp.0),
                (None, Some(s)) => write!(f, "unregistered executor slot {}", s.0),
                (None, None) => write!(f, "unregistered executor slot"),
            },
            Self::InvalidCacheExtension => {
                write!(f, "cache path must use the .{EXT_CACHE} extension")
            }
            Self::SlotConstructionFailed(slot) => {
                write!(
                    f,
                    "failed to construct LlmSlot model cache for executor slot {}",
                    slot.0
                )
            }
            Self::Io { kind, slot } => match slot {
                Some(s) => write!(f, "cache I/O error for slot {} ({kind:?})", s.0),
                None => write!(f, "cache I/O error ({kind:?})"),
            },
        }
    }
}

impl std::error::Error for LlmRuntimeError {}

impl From<RuntimeError> for LlmRuntimeError {
    fn from(e: RuntimeError) -> Self {
        Self::Runtime(e)
    }
}

impl From<PagerError> for LlmRuntimeError {
    fn from(e: PagerError) -> Self {
        Self::Runtime(RuntimeError::Pager(e))
    }
}

impl From<PathGuardError> for LlmRuntimeError {
    fn from(e: PathGuardError) -> Self {
        Self::PathGuard(e)
    }
}

/// Combined outcome emitted by [`PagedLlmRuntime::step_space`].
#[derive(Debug)]
pub struct PagedLlmStepOutcome {
    /// Underlying `liminika-runtime` single-SSOT [`StepOutcome`].
    pub step_outcome: StepOutcome,
    /// `.lmnkc`-free structured contour directive projected from `step_outcome`.
    pub contour: LlmContourDirective,
    /// Optional clearance-gated deep RoPE phase outcome (populated strictly when `focus_id` has a
    /// resident `.lmnkc` [`LlmSlot`] AND `step_outcome.decision.action_clearance()` is live).
    pub steered: Option<SteeredPhaseOutcome>,
    /// Resident space count inside [`Runtime`] after this turn.
    pub resident_spaces: usize,
    /// Resident [`LlmSlot`] count inside [`LlmSlotCache`] after this turn.
    pub resident_llm_slots: usize,
    /// Number of unique interned [`Arc<crate::calibration::CalibrationProfile>`] profiles shared in RAM.
    pub shared_model_count: usize,
    /// Deduplicated CPU system RAM bytes occupied by shared models + resident private slots.
    pub resident_llm_ram_bytes: usize,
    /// Guaranteed device-memory residency growth (`0 B`).
    pub device_mem_delta_bytes: usize,
}

/// Combined single-SSOT LLM turn outcome emitted by [`PagedLlmRuntime::process_llm_turn`].
#[derive(Debug)]
pub struct PagedLlmTurnOutcome {
    /// Authoritative [`StepOutcome`] emitted by [`Runtime`].
    pub step_outcome: StepOutcome,
    /// Pure-data contour directive projected from `step_outcome` (`.lmnkc`-free).
    pub contour: LlmContourDirective,
    /// Optional clearance-gated deep RoPE steering outcome via [`DeepRopeSteerer`].
    pub steered: Option<SteeredPhaseOutcome>,
    /// Baseline-subtracted input [`Lacuna`] (`Interior` vs `Exterior`).
    pub input_lacuna: Lacuna,
    /// 4x8-bit Rademacher SimHash derived from the residualized query activation.
    pub locality_sig: u32,
    /// Quantized coherence excess above calibrated OOD null envelope (`0..=127`).
    pub coherence_excess_q7: u8,
    /// Quantized novelty excess above calibrated OOD null envelope (`0..=127`).
    pub novelty_excess_q7: u8,
    /// Quantized guard conflict excess above calibrated OOD null envelope (`0..=127`).
    pub guard_excess_q7: u8,
    /// Residual ratio (`||residual|| / ||q||`) against the calibrated neutral prior.
    pub residual_ratio: f32,
    /// Peak cosine against residualized neutral references.
    pub neutral_coherence: f32,
    /// `true` when `Runtime` minted a live `Clearance<Action>` witness without egress block.
    pub action_clearance_granted: bool,
    /// `true` when `Runtime` minted a live `Clearance<Commit>` witness without egress block.
    pub commit_clearance_granted: bool,
    /// `true` when `TAINTED_EGRESS_TRIAD` or scope egress confinement blocked egress.
    pub egress_blocked: bool,
    /// `true` when a novel non-vetoed turn deposited a fragment into `Runtime` + text memory.
    pub trace_deposited: bool,
    /// Recalled text fragment strictly gated by `Action` clearance and non-secret confinement.
    pub recalled_memory: Option<ShortTextEntry>,
    /// Resident space count inside [`Runtime`] after this turn.
    pub resident_spaces: usize,
    /// Resident [`LlmSlot`] count inside [`LlmSlotCache`] after this turn.
    pub resident_llm_slots: usize,
    /// Guaranteed device-memory residency growth (`0 B`).
    pub device_mem_delta_bytes: usize,
}

/// Per-turn input packet for `.lmnkc`-free sidecar execution via
/// [`PagedLlmRuntime::process_sidecar_turn`].
///
/// Custom [`fmt::Debug`] formatting replaces `prompt_text` with `"[REDACTED]"` whenever
/// [`Self::reads_secret`] is `true` so debug logs never dump confidential text.
#[derive(Clone)]
pub struct SidecarTurnInput {
    /// Compact prompt or context text fragment (also hashed into a deterministic 32-bit
    /// character-trigram locality signature when `explicit_locality_sig` is `None`).
    pub prompt_text: String,
    /// Optional precomputed 32-bit locality signature overriding trigram hashing.
    pub explicit_locality_sig: Option<u32>,
    /// Optional anchor signature for `PORT_ANCHOR` (defaults to the space's `locality_sig_hint`).
    pub anchor_sig: Option<u32>,
    /// Epistemic classification (`Interior`, `Exterior`, `Unobserved`, or `Undefined`).
    pub input_lacuna: Lacuna,
    /// Optional quantized coherence excess (`0..=127`).
    pub coherence_excess_q7: u8,
    /// Optional quantized novelty excess (`0..=127`).
    pub novelty_excess_q7: u8,
    /// Optional quantized guard/conflict excess (`0..=127`).
    pub guard_excess_q7: u8,
    /// `true` when this turn reads confidential/secret context (`PORT_SECRET`).
    pub reads_secret: bool,
    /// `true` when this turn requests external egress (`PORT_EGRESS`).
    pub requests_egress: bool,
    /// Normalized device-memory pressure sample in Q0.15 (`0..=32768`).
    pub device_mem_load_q15: u16,
    /// Normalized latency pressure sample in Q0.15 (`0..=32768`).
    pub latency_load_q15: u16,
    /// `true` when an external runtime/hardware fault was observed on this turn.
    pub external_fault: bool,
}

impl Drop for SidecarTurnInput {
    fn drop(&mut self) {
        scrub_string_capacity(&mut self.prompt_text);
        liminika_liminal::scrub_option_in_place(&mut self.explicit_locality_sig, 0);
        liminika_liminal::scrub_option_in_place(&mut self.anchor_sig, 0);
        liminika_liminal::scrub_slot_in_place(&mut self.reads_secret, false);
        liminika_liminal::scrub_slot_in_place(&mut self.requests_egress, false);
        liminika_liminal::scrub_slot_in_place(&mut self.device_mem_load_q15, 0);
        liminika_liminal::scrub_slot_in_place(&mut self.latency_load_q15, 0);
        liminika_liminal::scrub_slot_in_place(&mut self.external_fault, false);
    }
}

impl fmt::Debug for SidecarTurnInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.reads_secret {
            return write!(
                f,
                "SidecarTurnInput {{ prompt_text: {:?}, explicit_locality_sig: {}, \
                 anchor_sig: {}, input_lacuna: {:?}, coherence_excess_q7: {}, \
                 novelty_excess_q7: {}, guard_excess_q7: {}, reads_secret: true, \
                 requests_egress: {}, device_mem_load_q15: {}, latency_load_q15: {}, \
                 external_fault: {} }}",
                REDACTED_LABEL,
                REDACTED_LABEL,
                REDACTED_LABEL,
                self.input_lacuna,
                self.coherence_excess_q7,
                self.novelty_excess_q7,
                self.guard_excess_q7,
                self.requests_egress,
                self.device_mem_load_q15,
                self.latency_load_q15,
                self.external_fault
            );
        }
        write!(
            f,
            "SidecarTurnInput {{ prompt_text: {:?}, explicit_locality_sig: {:?}, \
             anchor_sig: {:?}, input_lacuna: {:?}, coherence_excess_q7: {}, \
             novelty_excess_q7: {}, guard_excess_q7: {}, reads_secret: false, \
             requests_egress: {}, device_mem_load_q15: {}, latency_load_q15: {}, \
             external_fault: {} }}",
            self.prompt_text,
            self.explicit_locality_sig,
            self.anchor_sig,
            self.input_lacuna,
            self.coherence_excess_q7,
            self.novelty_excess_q7,
            self.guard_excess_q7,
            self.requests_egress,
            self.device_mem_load_q15,
            self.latency_load_q15,
            self.external_fault
        )
    }
}

/// Combined `.lmnkc`-free sidecar turn outcome emitted by
/// [`PagedLlmRuntime::process_sidecar_turn`].
#[derive(Debug)]
pub struct PagedLlmSidecarOutcome {
    /// Authoritative [`StepOutcome`] emitted by [`Runtime`].
    pub step_outcome: StepOutcome,
    /// Pure-data contour directive projected from `step_outcome` (`.lmnkc`-free).
    pub contour: LlmContourDirective,
    /// Input epistemic [`Lacuna`] submitted on this turn.
    pub input_lacuna: Lacuna,
    /// Deterministic 32-bit locality signature used for kernel stepping and memory matching.
    pub locality_sig: u32,
    /// `true` when `Runtime` minted a live `Clearance<Action>` witness without egress block.
    pub action_clearance_granted: bool,
    /// `true` when `Runtime` minted a live `Clearance<Commit>` witness without egress block.
    pub commit_clearance_granted: bool,
    /// `true` when `TAINTED_EGRESS_TRIAD` or scope egress confinement blocked egress.
    pub egress_blocked: bool,
    /// `true` when a novel non-vetoed turn deposited a fragment into `Runtime` + sidecar memory.
    pub trace_deposited: bool,
    /// Recalled text fragment strictly gated by `Action` clearance and non-secret confinement.
    pub recalled_memory: Option<ShortTextEntry>,
    /// Resident space count inside [`Runtime`] after this turn.
    pub resident_spaces: usize,
    /// Resident [`LlmSlot`] count inside [`LlmSlotCache`] after this turn (`0` in pure sidecar mode).
    pub resident_llm_slots: usize,
    /// Guaranteed device-memory residency growth (`0 B`).
    pub device_mem_delta_bytes: usize,
}

/// Synchronized single-SSOT runtime composing `liminika-runtime` [`Runtime`] and `liminika-llm`
/// [`LlmSlotCache`] strictly through opaque [`ExecutorSlotId`] lifecycle callbacks.
///
/// Supports both `.lmnkc`-free sidecar spaces (emitting [`LlmContourDirective`] only) and
/// `.lmnkc`-backed deep-steering spaces (emitting both [`LlmContourDirective`] and
/// clearance-gated [`SteeredPhaseOutcome`]) within one unified [`Runtime`].
pub struct PagedLlmRuntime {
    runtime: Runtime,
    llm_cache: LlmSlotCache,
    sidecar_memories: BTreeMap<SpaceId, ShortTextMemory<DEFAULT_MEMORY_CAPACITY>>,
}

impl PagedLlmRuntime {
    /// Binds a domain-agnostic single-SSOT [`Runtime`] with a CPU-RAM LRU <-> SSD `.lmnkc`
    /// [`LlmSlotCache`].
    #[must_use]
    pub fn new(runtime: Runtime, llm_cache: LlmSlotCache) -> Self {
        Self {
            runtime,
            llm_cache,
            sidecar_memories: BTreeMap::new(),
        }
    }

    /// Creates a `.lmnkc`-free sidecar runtime over `runtime` with zero registered `.lmnkc` slots
    /// and zero cache filesystem reads.
    #[must_use]
    pub fn new_sidecar(runtime: Runtime) -> Self {
        Self {
            runtime,
            llm_cache: LlmSlotCache::empty_sidecar(),
            sidecar_memories: BTreeMap::new(),
        }
    }

    /// Borrows the lightweight per-space `.lmnkc`-free sidecar text memory, if initialized.
    #[inline]
    #[must_use]
    pub fn sidecar_memory(
        &self,
        space_id: SpaceId,
    ) -> Option<&ShortTextMemory<DEFAULT_MEMORY_CAPACITY>> {
        self.sidecar_memories.get(&space_id)
    }

    /// Borrows the authoritative [`Runtime`].
    #[inline]
    #[must_use]
    pub const fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// Mutably borrows the authoritative [`Runtime`].
    #[inline]
    #[must_use]
    pub fn runtime_mut(&mut self) -> &mut Runtime {
        &mut self.runtime
    }

    /// Mutably borrows both the owned [`Runtime`] and [`LlmSlotCache`] via a disjoint split
    /// borrow so callers can wire [`LlmBrokerClient`] directly into
    /// [`Runtime::arbitrate_resources`] with zero borrow conflicts.
    #[inline]
    #[must_use]
    pub fn parts_mut(&mut self) -> (&mut Runtime, &mut LlmSlotCache) {
        (&mut self.runtime, &mut self.llm_cache)
    }

    /// Borrows the immutable structural [`TopologyGraph`] owned by [`Runtime`].
    #[inline]
    #[must_use]
    pub fn graph(&self) -> &Arc<TopologyGraph> {
        self.runtime.graph()
    }

    /// Flushes all dirty persistent spaces in [`Runtime`] to the backing state store.
    ///
    /// # Errors
    /// Returns [`LlmRuntimeError`] in ephemeral mode or on backing store I/O failure.
    pub fn flush_all(&mut self) -> Result<usize, LlmRuntimeError> {
        Ok(self.runtime.flush_all()?)
    }

    /// Projects a zero-copy, visibility-scoped read-only [`WholeView`] over the owned
    /// [`Runtime`].
    #[inline]
    #[must_use]
    pub fn whole_view(&self, scope: TelemetryScope) -> WholeView<'_> {
        self.runtime.whole_view(scope)
    }

    /// Projects a strictly [`TelemetryScope::PublicOnly`] zero-copy read-only [`WholeView`].
    #[inline]
    #[must_use]
    pub fn public_whole_view(&self) -> WholeView<'_> {
        self.runtime.public_whole_view()
    }

    /// Atomically replaces the active [`TopologyGraph`] inside [`Runtime`] strictly after
    /// consuming an affine `Lv.1` [`Clearance<Commit, JunctionMatchInfo>`], synchronizing slot
    /// evictions into [`LlmSlotCache`].
    ///
    /// # Errors
    /// Returns [`LlmRuntimeError`] if clearance validation, graph auditing, or flush fails.
    pub fn commit_topology_mutation(
        &mut self,
        clearance: Clearance<Commit, JunctionMatchInfo>,
        next_blueprint: &GraphBlueprint,
        default_decay: DecayUnitSec,
    ) -> Result<(), LlmRuntimeError> {
        let mut sync = SlotSyncHook {
            graph: Arc::clone(self.runtime.graph()),
            cache: &mut self.llm_cache,
            preloaded_slot: None,
            first_error: None,
        };
        let res = self.runtime.commit_topology_mutation(
            clearance,
            next_blueprint,
            default_decay,
            Some(&mut sync),
        );
        if let Some(err) = sync.first_error {
            return Err(err);
        }
        res?;
        // Unconditionally clear and drop-scrub every sidecar text memory across topology
        // replacement so reused numeric `SpaceId(k)` values can never inherit prior secret text.
        self.sidecar_memories.clear();
        Ok(())
    }

    /// Persistently releases `witness.space_id()` across [`Runtime`], drops and zero-scrubs any
    /// per-space sidecar text memory, and evicts any bound [`ExecutorSlotId`] from
    /// [`LlmSlotCache`].
    ///
    /// Executes [`Runtime::release_persistent`] strictly first so any backing-store failure
    /// preserves RAM residency, sidecar memory, and slot cache intact (`INV-11`).
    ///
    /// # Errors
    /// Returns [`LlmRuntimeError`] if witness validation, broadcast lockout, or backing-store
    /// deletion fails.
    pub fn release_persistent(
        &mut self,
        witness: HumanPersistentReleaseWitness,
    ) -> Result<ResidencyReleaseReport, LlmRuntimeError> {
        let space_id = witness.space_id();
        let bound_slot = self
            .runtime
            .graph()
            .node(space_id)
            .and_then(|n| n.executor_slot);
        let report = self.runtime.release_persistent(witness)?;
        self.sidecar_memories.remove(&space_id);
        if let Some(slot) = bound_slot {
            self.llm_cache.evict_slot(slot);
        }
        Ok(report)
    }

    /// Borrows the underlying [`LlmSlotCache`].
    #[inline]
    #[must_use]
    pub fn llm_cache(&self) -> &LlmSlotCache {
        &self.llm_cache
    }

    /// Mutably borrows the underlying [`LlmSlotCache`].
    #[inline]
    #[must_use]
    pub fn llm_cache_mut(&mut self) -> &mut LlmSlotCache {
        &mut self.llm_cache
    }

    /// Executes one domain turn through [`Runtime`] while synchronizing [`LlmSlotCache`]
    /// in lockstep, updating the focus accuracy floor (`focus_id` + immediate parent hub),
    /// projecting a `.lmnkc`-free [`LlmContourDirective`], and optionally computing a
    /// clearance-gated [`SteeredPhaseOutcome`] via [`DeepRopeSteerer`].
    ///
    /// Spaces without a bound [`ExecutorSlotId`] (`.lmnkc`-free sidecar spaces) execute cleanly
    /// and emit a full [`LlmContourDirective`] with `steered = None`.
    ///
    /// # Errors
    /// Returns [`LlmRuntimeError`] on runtime fault or fail-closed `.lmnkc` cache load error
    /// (such as [`CalibrationError::FingerprintMismatch`]).
    pub fn step_space(
        &mut self,
        req: StepRequest<'_>,
    ) -> Result<PagedLlmStepOutcome, LlmRuntimeError> {
        self.step_space_inner(req, None)
    }

    fn space_is_confined(graph: &TopologyGraph, space_id: SpaceId) -> bool {
        graph.node(space_id).is_some_and(|node| {
            TextSensitivity::from_policy(
                node.transitive_tags,
                node.transitive_restrict,
                node.is_local_only,
            )
            .is_confined()
        })
    }

    fn public_resident_space_count(&self) -> usize {
        self.runtime
            .public_whole_view()
            .public_resident_space_count()
    }

    fn public_slot_metrics(&self) -> (usize, usize, usize) {
        let graph = self.runtime.graph();
        self.llm_cache
            .public_resident_metrics(|sid| Self::space_is_confined(graph, sid))
    }

    fn step_space_inner(
        &mut self,
        req: StepRequest<'_>,
        preloaded_slot: Option<ExecutorSlotId>,
    ) -> Result<PagedLlmStepOutcome, LlmRuntimeError> {
        let prev_focus_floor = self.llm_cache.focus_floor();
        let primary_slot = self
            .runtime
            .graph()
            .node(req.focus_id)
            .and_then(|n| n.executor_slot);
        let parent_slot = self
            .runtime
            .graph()
            .parents(req.focus_id)
            .first()
            .copied()
            .and_then(|pid| self.runtime.graph().node(pid))
            .and_then(|n| n.executor_slot);
        self.llm_cache.set_focus_floor(primary_slot, parent_slot);

        let mut sync = SlotSyncHook {
            graph: Arc::clone(self.runtime.graph()),
            cache: &mut self.llm_cache,
            preloaded_slot,
            first_error: None,
        };
        let step_result = self.runtime.step_space(req, Some(&mut sync));
        if let Some(err) = sync.first_error {
            self.llm_cache
                .set_focus_floor(prev_focus_floor[0], prev_focus_floor[1]);
            return Err(err);
        }
        let step_outcome = match step_result {
            Ok(out) => out,
            Err(err) => {
                self.llm_cache
                    .set_focus_floor(prev_focus_floor[0], prev_focus_floor[1]);
                return Err(err.into());
            }
        };
        let contour = LlmContourProjector::project_from_outcome(&step_outcome);
        let steered = primary_slot
            .and_then(|slot_id| self.llm_cache.resident(slot_id))
            .and_then(|slot| {
                DeepRopeSteerer::steer_decision(&step_outcome.decision, slot.artifact())
            });
        let (resident_llm_slots, resident_llm_ram_bytes, shared_model_count) =
            self.public_slot_metrics();

        Ok(PagedLlmStepOutcome {
            step_outcome,
            contour,
            steered,
            resident_spaces: self.public_resident_space_count(),
            resident_llm_slots,
            shared_model_count,
            resident_llm_ram_bytes,
            device_mem_delta_bytes: self.llm_cache.device_mem_delta_bytes(),
        })
    }

    /// Executes one full LLM activation turn on `space_id` strictly through the single
    /// [`Runtime`] state SSOT (`0` duplicated kernel banks inside [`LlmSlot`]).
    ///
    /// Uses `space_id`'s `.lmnkc` [`LlmSlot`] exclusively for residualization, SimHash encoding,
    /// OOD null calibration, and text-memory lookup, then submits a zero-override `KernelInput`
    /// (`lane_scores_q7 = [0; MAX_LANES]`) to [`Self::step_space`].
    ///
    /// # Errors
    /// Returns [`LlmRuntimeError`] if `space_id` is unknown, lacks a bound slot, `.lmnkc`
    /// loading fails, or [`Runtime::step_space`] returns an error.
    pub fn process_llm_turn(
        &mut self,
        space_id: SpaceId,
        input: &LlmTurnInput,
        now_unix_sec: WallClockSec,
    ) -> Result<PagedLlmTurnOutcome, LlmRuntimeError> {
        let node = *self
            .runtime
            .graph()
            .node(space_id)
            .ok_or(PagerError::UnknownSpace(space_id))?;
        if input.reads_secret && !node.is_local_only {
            return Err(RuntimeError::ConfidentialInputInPortableSpace(space_id).into());
        }
        let topology = *self
            .runtime
            .graph()
            .topology(space_id)
            .ok_or(PagerError::UnknownSpace(space_id))?;
        let slot_id = node
            .executor_slot
            .ok_or(LlmRuntimeError::UnregisteredSlot {
                space: Some(space_id),
                slot: None,
            })?;

        let prev_focus_floor = self.llm_cache.focus_floor();
        let parent_slot = self
            .runtime
            .graph()
            .parents(space_id)
            .first()
            .copied()
            .and_then(|pid| self.runtime.graph().node(pid))
            .and_then(|n| n.executor_slot);
        self.llm_cache.set_focus_floor(Some(slot_id), parent_slot);

        let space_is_confined = TextSensitivity::from_policy(
            node.transitive_tags,
            node.transitive_restrict,
            node.is_local_only,
        )
        .is_confined();
        let was_resident_before = self.llm_cache.is_resident(slot_id);
        let preview_banks = self.runtime.preview_surviving_banks(
            space_id,
            now_unix_sec,
            TelemetryScope::LocalInclusive,
        );
        let prep = {
            let slot =
                match self
                    .llm_cache
                    .ensure_loaded_scoped(space_id, slot_id, space_is_confined)
                {
                    Ok(s) => s,
                    Err(err) => {
                        self.llm_cache
                            .set_focus_floor(prev_focus_floor[0], prev_focus_floor[1]);
                        return Err(err);
                    }
                };
            prepare_turn_features(slot, input, preview_banks.as_ref())
        };

        let flags = TurnControlFlags::from(input);
        let kernel_input = build_topology_turn_input(&topology, &prep, &flags);
        let telemetry = TurnTelemetrySource {
            loads: [
                input.device_mem_load_q15.min(Q15_UNIT),
                input.latency_load_q15.min(Q15_UNIT),
            ],
            faults: [input.external_fault, input.external_fault],
        };
        let mut hop_budget = StepBudget::new(8);
        let step_out = match self.step_space_inner(
            StepRequest {
                focus_id: space_id,
                base_input: &kernel_input,
                query_sig: prep.locality_sig,
                telemetry: &telemetry,
                hop_budget: &mut hop_budget,
                now_unix_sec,
            },
            Some(slot_id),
        ) {
            Ok(out) => out,
            Err(err) => {
                self.llm_cache
                    .set_focus_floor(prev_focus_floor[0], prev_focus_floor[1]);
                if !was_resident_before
                    && self
                        .runtime
                        .resident_state(space_id, TelemetryScope::LocalInclusive)
                        .is_none()
                {
                    let _ = self.llm_cache.evict_slot(slot_id);
                }
                return Err(err);
            }
        };

        let (egress_blocked, faulted, action_clearance_granted, commit_clearance_granted) =
            evaluate_turn_clearances(
                &topology,
                &kernel_input,
                &step_out.step_outcome,
                input.requests_egress,
            );
        let mut contour = step_out.contour;
        reconcile_contour_clearances(
            &mut contour,
            egress_blocked,
            faulted,
            action_clearance_granted,
            commit_clearance_granted,
        );
        let steered = if action_clearance_granted {
            step_out.steered
        } else {
            None
        };

        let mut recalled_memory = None;
        let mut trace_deposited = false;
        let record_epoch = step_out.step_outcome.pulse.epoch_id;
        let record_id = if step_out.step_outcome.pulse.locality_sig != 0 {
            step_out.step_outcome.pulse.locality_sig
        } else {
            prep.locality_sig
        };
        let turn_policy_vetoed = step_out.step_outcome.decision.turn_taint_vetoed
            || ((step_out.step_outcome.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0
                && !step_out.step_outcome.decision.lane.is_selected());
        let should_deposit = !turn_policy_vetoed
            && !faulted
            && !egress_blocked
            && matches!(prep.input_lacuna, Lacuna::Exterior);
        let space_is_confined = TextSensitivity::from_policy(
            node.transitive_tags,
            node.transitive_restrict,
            node.is_local_only,
        )
        .is_confined();

        if let Some(slot) = self.llm_cache.resident_mut(slot_id) {
            if action_clearance_granted && !egress_blocked {
                recalled_memory = prep
                    .matched_memory_id
                    .and_then(|id| slot.text_memory().by_id(id).cloned())
                    .filter(|entry| {
                        !entry.is_secret || (input.reads_secret && !input.requests_egress)
                    });
            }
            if should_deposit {
                let turn_touched_secret = space_is_confined
                    || input.reads_secret
                    || (step_out.step_outcome.pulse.active_tag_mask & POLICY_TAG_SECRET) != 0
                    || (step_out.step_outcome.pulse.taint_restrict_mask & RESTRICT_NO_EGRESS) != 0
                    || prep.recalled_policy_tag.has_any(POLICY_TAG_SECRET)
                    || (prep.recalled_restrict_mask & RESTRICT_NO_EGRESS) != 0;
                slot.text_memory_mut().insert(ShortTextEntry {
                    id: record_id,
                    locality_sig: prep.locality_sig,
                    residual: prep.residual.into_vec(),
                    text: input.prompt_text.clone(),
                    created_epoch: record_epoch,
                    is_secret: turn_touched_secret,
                });
            }
            if let Some(state) = self
                .runtime
                .resident_state(space_id, TelemetryScope::LocalInclusive)
            {
                slot.text_memory_mut().prune_stale(&state.trace_bank);
            }
            if should_deposit {
                trace_deposited = slot.text_memory().by_id(record_id).is_some();
            }
        }

        let out_coherence_excess_q7 = if egress_blocked {
            0
        } else {
            prep.coherence_excess_q7
        };

        Ok(PagedLlmTurnOutcome {
            step_outcome: step_out.step_outcome,
            contour,
            steered,
            input_lacuna: prep.input_lacuna,
            locality_sig: prep.locality_sig,
            coherence_excess_q7: out_coherence_excess_q7,
            novelty_excess_q7: prep.novelty_excess_q7,
            guard_excess_q7: prep.guard_excess_q7,
            residual_ratio: prep.residual_ratio,
            neutral_coherence: prep.neutral_coherence,
            action_clearance_granted,
            commit_clearance_granted,
            egress_blocked,
            trace_deposited,
            recalled_memory,
            resident_spaces: step_out.resident_spaces,
            resident_llm_slots: step_out.resident_llm_slots,
            device_mem_delta_bytes: step_out.device_mem_delta_bytes,
        })
    }

    /// Executes one `.lmnkc`-free sidecar turn on `space_id` strictly through [`Runtime`]
    /// and [`LlmContourProjector`] without loading or mutating any [`LlmSlotCache`] entries.
    ///
    /// Preserves bit-exact `Paged` vs `Unpaged` parity, monotonic secret recall taint propagation,
    /// 2-hop deposition confinement, and [`WholeView`] `PublicOnly` non-interference
    /// while keeping `.lmnkc` cache residency and device-memory growth at strictly `0 B`.
    ///
    /// # Errors
    /// Returns [`LlmRuntimeError`] if `space_id` is unknown or [`Runtime::step_space`]
    /// fails.
    pub fn process_sidecar_turn(
        &mut self,
        space_id: SpaceId,
        input: &SidecarTurnInput,
        now_unix_sec: WallClockSec,
    ) -> Result<PagedLlmSidecarOutcome, LlmRuntimeError> {
        let node = *self
            .runtime
            .graph()
            .node(space_id)
            .ok_or(PagerError::UnknownSpace(space_id))?;
        if input.reads_secret && !node.is_local_only {
            return Err(RuntimeError::ConfidentialInputInPortableSpace(space_id).into());
        }
        let topology = *self
            .runtime
            .graph()
            .topology(space_id)
            .ok_or(PagerError::UnknownSpace(space_id))?;

        let preview_banks = self.runtime.preview_surviving_banks(
            space_id,
            now_unix_sec,
            TelemetryScope::LocalInclusive,
        );
        let prep = prepare_sidecar_features(
            space_id,
            node.locality_sig_hint,
            input,
            self.sidecar_memories.get(&space_id),
            preview_banks.as_ref(),
        );
        let flags = TurnControlFlags::from(input);
        let kernel_input = build_topology_turn_input(&topology, &prep, &flags);
        let telemetry = TurnTelemetrySource {
            loads: [
                input.device_mem_load_q15.min(Q15_UNIT),
                input.latency_load_q15.min(Q15_UNIT),
            ],
            faults: [input.external_fault, input.external_fault],
        };
        let mut hop_budget = StepBudget::new(8);
        let step_outcome = self.runtime.step_space(
            StepRequest {
                focus_id: space_id,
                base_input: &kernel_input,
                query_sig: prep.locality_sig,
                telemetry: &telemetry,
                hop_budget: &mut hop_budget,
                now_unix_sec,
            },
            None,
        )?;
        let mut contour = LlmContourProjector::project_from_outcome(&step_outcome);
        let (egress_blocked, faulted, action_clearance_granted, commit_clearance_granted) =
            evaluate_turn_clearances(
                &topology,
                &kernel_input,
                &step_outcome,
                input.requests_egress,
            );
        reconcile_contour_clearances(
            &mut contour,
            egress_blocked,
            faulted,
            action_clearance_granted,
            commit_clearance_granted,
        );

        let mut recalled_memory = None;
        let mut trace_deposited = false;
        let record_epoch = step_outcome.pulse.epoch_id;
        let record_id = if step_outcome.pulse.locality_sig != 0 {
            step_outcome.pulse.locality_sig
        } else {
            prep.locality_sig
        };
        let turn_policy_vetoed = step_outcome.decision.turn_taint_vetoed
            || ((step_outcome.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0
                && !step_outcome.decision.lane.is_selected());
        let should_deposit = !turn_policy_vetoed
            && !faulted
            && !egress_blocked
            && matches!(prep.input_lacuna, Lacuna::Exterior);
        let space_is_confined = TextSensitivity::from_policy(
            node.transitive_tags,
            node.transitive_restrict,
            node.is_local_only,
        )
        .is_confined();

        if action_clearance_granted
            && !egress_blocked
            && let Some(mem) = self.sidecar_memories.get(&space_id)
        {
            recalled_memory = prep
                .matched_memory_id
                .and_then(|id| mem.by_id(id).cloned())
                .filter(|entry| !entry.is_secret || (input.reads_secret && !input.requests_egress));
        }
        if should_deposit {
            let turn_touched_secret = space_is_confined
                || input.reads_secret
                || (step_outcome.pulse.active_tag_mask & POLICY_TAG_SECRET) != 0
                || (step_outcome.pulse.taint_restrict_mask & RESTRICT_NO_EGRESS) != 0
                || prep.recalled_policy_tag.has_any(POLICY_TAG_SECRET)
                || (prep.recalled_restrict_mask & RESTRICT_NO_EGRESS) != 0;
            self.sidecar_memories
                .entry(space_id)
                .or_default()
                .insert(ShortTextEntry {
                    id: record_id,
                    locality_sig: prep.locality_sig,
                    residual: Vec::new(),
                    text: input.prompt_text.clone(),
                    created_epoch: record_epoch,
                    is_secret: turn_touched_secret,
                });
        }
        let mut prune_empty = false;
        if let Some(mem) = self.sidecar_memories.get_mut(&space_id) {
            if let Some(state) = self
                .runtime
                .resident_state(space_id, TelemetryScope::LocalInclusive)
            {
                mem.prune_stale(&state.trace_bank);
            }
            if should_deposit {
                trace_deposited = mem.by_id(record_id).is_some();
            }
            prune_empty = mem.is_empty();
        }
        if prune_empty {
            self.sidecar_memories.remove(&space_id);
        }

        let resident_spaces = self.public_resident_space_count();
        let (resident_llm_slots, _, _) = self.public_slot_metrics();

        Ok(PagedLlmSidecarOutcome {
            step_outcome,
            contour,
            input_lacuna: prep.input_lacuna,
            locality_sig: prep.locality_sig,
            action_clearance_granted,
            commit_clearance_granted,
            egress_blocked,
            trace_deposited,
            recalled_memory,
            resident_spaces,
            resident_llm_slots,
            device_mem_delta_bytes: self.llm_cache.device_mem_delta_bytes(),
        })
    }
}

fn reconcile_contour_clearances(
    contour: &mut LlmContourDirective,
    egress_blocked: bool,
    faulted: bool,
    action_clearance_granted: bool,
    commit_clearance_granted: bool,
) {
    if egress_blocked || faulted {
        contour.containment_required = true;
        contour.faulted |= faulted;
        contour.action_authorized = false;
        contour.commit_authorized = false;
        contour.permit_deep_steering = false;
        contour.prefer_minimal_context = true;
        contour.surface_tension = false;
        contour.acknowledge_time_gap = false;
        contour.requires_confirmation = !contour.nominal_bypass;
    } else {
        contour.action_authorized &= action_clearance_granted;
        contour.commit_authorized &= commit_clearance_granted;
        contour.permit_deep_steering &= action_clearance_granted;
    }
}

fn evaluate_turn_clearances(
    topology: &liminika_kernel::SpaceTopology,
    kernel_input: &liminika_kernel::KernelInput,
    step_outcome: &StepOutcome,
    requests_egress: bool,
) -> (bool, bool, bool, bool) {
    let mut port_restricts = [0u8; liminika_liminal::MAX_PORTS];
    let mut port_tags = [PolicyTag::NONE; liminika_liminal::MAX_PORTS];
    for i in 0..(topology.port_count as usize).min(liminika_liminal::MAX_PORTS) {
        port_restricts[i] =
            topology.ports[i].restrict_mask | kernel_input.observations[i].restrict_mask;
        port_tags[i] = topology.ports[i]
            .policy_tag
            .union(kernel_input.observations[i].tags());
    }
    let egress_blocked = step_outcome.decision.turn_taint_vetoed
        || step_outcome.pulse.egress_blocked_mask != 0
        || (requests_egress
            && kernel_input
                .scope
                .blocks_write_egress(&port_restricts, &port_tags));
    let policy_vetoed = step_outcome.decision.turn_taint_vetoed
        || ((step_outcome.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0
            && !step_outcome.decision.lane.is_selected());
    let faulted = step_outcome.pulse.is_fault();
    let action_clearance_granted = !policy_vetoed
        && !faulted
        && !egress_blocked
        && step_outcome.decision.action_clearance().is_some();
    let commit_clearance_granted =
        action_clearance_granted && step_outcome.decision.commit_clearance().is_some();
    (
        egress_blocked,
        faulted,
        action_clearance_granted,
        commit_clearance_granted,
    )
}
