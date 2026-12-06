// name: crates/host/src/pager.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Virtual-memory on-demand [`PageManager`] scaling from `16 -> 256 -> 4,096` spaces within a
//! fixed LRU working set (`0` CPU and `0` state-bank residency for dormant spaces).
//!
//! Only resonant subspace ports unfold within a bounded [`liminika_kernel::StepBudget`] (`2..=3`
//! hops max), run `Lv.1 step_kernel`, update the separated [`DynamicSpaceTable`]
//! `64 B BoundaryPulse` in O(1), and fold back into their parent strictly through `Lv.0`
//! [`liminika_liminal::PortObservation::from_cross_space_pulse`] (enforcing `Lacuna::Exterior`
//! demotion and privilege stripping across space boundaries).

use std::fmt;
use std::sync::Arc;

use liminika_core::{BoundBank, HorizonMap, TraceBank};
use liminika_kernel::{
    ContactLens, KernelDecision, KernelInput, KernelPolicy, KernelState,
    LENS_FLAG_EXTERIOR_AS_PREDICTED, PhysicalBoundSpec, ResonancePolicy, SeamMatchInfo, SeamPolicy,
    StepBudget, step_kernel,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPulse, Clearance, Commit, Lacuna, LogicalEpoch, MAX_PORTS, PortObservation,
    Q15_UNIT, TemporalKind,
};

use crate::atlas::{
    AtlasBlueprint, AtlasError, DynamicSpaceTable, ExecutorSlotId, SpaceId, TopologyAtlas,
};
use crate::clock::{AbsenceClockMode, EvaporationUnitSec, WallClockSec};
use crate::state_store::{
    DormantSpaceState, HOST_HORIZON_CAP, HOST_TRACE_CAP, HostMeta, LMNKL_SCHEMA_VERSION,
    PersistenceMode, SpaceStateStore, StateStoreError,
};
use crate::telemetry::{HOST_BOUND_AXES, HostTelemetrySource};

/// Default maximum number of active unfolded spaces kept resident in the LRU working set (`8`).
pub const DEFAULT_LRU_CAPACITY: usize = 8;

/// Default maximum resonant child subspaces unfolded per parent step (`2`).
pub const DEFAULT_MAX_UNFOLDS_PER_PARENT: usize = 2;

/// Minimum matching 8-bit `locality_sig` bands required to trigger an on-demand subspace unfold.
pub const RESONANCE_MIN_BANDS: u8 = 2;

/// Cold static policy retained for on-demand instantiation when a dormant space pages in.
///
/// The `216 B` [`liminika_kernel::SpaceTopology`] is interned inside [`TopologyAtlas`] (shared
/// template table + `u16` index per space) rather than duplicated per space here.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ColdSpaceSpec {
    pub(crate) bound_specs: [PhysicalBoundSpec; HOST_BOUND_AXES],
    pub(crate) resonance: ResonancePolicy,
    pub(crate) absence_mode: AbsenceClockMode,
}

/// Mutable eviction/activation trace accumulated during a paged turn.
#[derive(Debug, Default)]
pub(crate) struct ResidencyTrace {
    pub(crate) evictions: usize,
    pub(crate) evicted_spaces: Vec<SpaceId>,
    pub(crate) evicted_slots: Vec<ExecutorSlotId>,
    pub(crate) activated_slots: Vec<ExecutorSlotId>,
}

/// Active unfolded space resident inside the bounded LRU working set.
#[derive(Debug, Clone)]
struct ResidentSpace {
    id: SpaceId,
    lru_tick: u64,
    state: DormantSpaceState,
}

/// Summary of one child subspace unfolded during a paged hierarchical turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnfoldedChildOutcome {
    /// Child space identifier.
    pub child_id: SpaceId,
    /// Parent port index receiving the folded observation.
    pub parent_port: u8,
    /// Recursive hop depth from the turn's root space (`1` = direct child, `2` = grandchild, ...).
    pub hop_depth: u8,
    /// Child's lossless internal [`Lacuna`] inspected directly from its `64 B BoundaryPulse`.
    pub child_internal_lacuna: Lacuna,
    /// Strictly demoted `16 B` [`PortObservation`] delivered to the parent space.
    pub folded_observation: PortObservation,
    /// Resulting `64 B` [`BoundaryPulse`] recorded into [`DynamicSpaceTable`].
    pub child_pulse: BoundaryPulse,
}

/// Domain-agnostic category of a slot activation failure reported by [`ExecutorSlotHook`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotHookErrorKind {
    /// Target slot or backing artifact is missing or temporarily unavailable.
    Unavailable,
    /// Target slot artifact is incompatible with the active executor configuration or fingerprint.
    Incompatible,
    /// Target slot payload failed integrity, framing, or structural validation.
    Corrupted,
    /// Backing storage or transport I/O failed while preparing the slot.
    Io,
    /// Executor memory, handle, or capacity limits prevented slot activation.
    ResourceExhausted,
    /// Any other domain-specific activation failure.
    Other,
}

impl fmt::Display for SlotHookErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Unavailable => "unavailable",
            Self::Incompatible => "incompatible",
            Self::Corrupted => "corrupted",
            Self::Io => "io",
            Self::ResourceExhausted => "resource_exhausted",
            Self::Other => "other",
        };
        f.write_str(label)
    }
}

/// Structured error returned by [`ExecutorSlotHook::on_slot_activated`] when an executor fails
/// to prepare the slot for a space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotHookError {
    /// Domain-agnostic failure classification for programmatic branching.
    pub kind: SlotHookErrorKind,
    /// Space identifier whose activation failed.
    pub space_id: SpaceId,
    /// Executor slot handle bound to `space_id`.
    pub slot: ExecutorSlotId,
    /// Human-readable diagnostic message from the executor hook.
    pub detail: String,
}

impl SlotHookError {
    /// Creates a new [`SlotHookError`] describing a failed slot activation.
    #[must_use]
    pub fn new(
        kind: SlotHookErrorKind,
        space_id: SpaceId,
        slot: ExecutorSlotId,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            space_id,
            slot,
            detail: detail.into(),
        }
    }

    /// Returns the domain-agnostic error classification.
    #[inline(always)]
    #[must_use]
    pub const fn kind(&self) -> SlotHookErrorKind {
        self.kind
    }

    /// Returns the space identifier whose activation failed.
    #[inline(always)]
    #[must_use]
    pub const fn space_id(&self) -> SpaceId {
        self.space_id
    }

    /// Returns the opaque executor slot handle bound to the failing space.
    #[inline(always)]
    #[must_use]
    pub const fn slot(&self) -> ExecutorSlotId {
        self.slot
    }

    /// Returns the human-readable diagnostic detail.
    #[inline(always)]
    #[must_use]
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for SlotHookError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "slot hook {} for space {} (slot {}): {}",
            self.kind, self.space_id.0, self.slot.0, self.detail
        )
    }
}

impl std::error::Error for SlotHookError {}

/// Domain-agnostic lifecycle observer notified synchronously when [`PageManager`] activates or
/// evicts a space carrying an opaque [`ExecutorSlotId`].
///
/// Eviction callbacks fire strictly **before** the incoming space's activation callback so upper
/// domain runtimes can reclaim RAM caches before loading replacement working-set artifacts.
pub trait ExecutorSlotHook {
    /// Invoked when `space_id` bound to `slot` becomes resident or is refreshed in the LRU cache.
    ///
    /// Returning `Err(SlotHookError)` aborts activation before [`PageManager`] commits resident
    /// or LRU updates for the space:
    /// - On a cold miss, the space is not inserted into the resident working set and its dormant
    ///   pulse entry is left unchanged.
    /// - On a cache hit, the existing resident entry (including any unflushed dirty state) is
    ///   preserved intact while its LRU timestamp is not advanced.
    ///
    /// # Errors
    /// Returns [`SlotHookError`] when the executor cannot load, verify, or prepare `slot`.
    fn on_slot_activated(
        &mut self,
        space_id: SpaceId,
        slot: ExecutorSlotId,
    ) -> Result<(), SlotHookError>;

    /// Invoked immediately when `space_id` bound to `slot` is evicted from the LRU working set.
    ///
    /// Implementations must perform infallible in-memory or handle reclamation only; fallible
    /// state persistence is handled separately by [`SpaceStateStore::save_state`] prior to
    /// eviction.
    fn on_slot_evicted(&mut self, space_id: SpaceId, slot: ExecutorSlotId);
}

/// Borrowed inputs for one paged hierarchical turn executed by
/// [`PageManager::step_space_with_hook`].
pub struct PagedStepRequest<'a> {
    /// Root space identifier to execute.
    pub root_id: SpaceId,
    /// Base `Lv.1` kernel observation packet.
    pub base_input: &'a KernelInput,
    /// Query 4x8-bit locality signature for zero-unfold child resonance discovery.
    pub query_sig: u32,
    /// Live hardware telemetry source feeding `BoundBank`.
    pub telemetry: &'a dyn HostTelemetrySource,
    /// Shared recursive hop budget bounding subspace unfolding.
    pub hop_budget: &'a mut StepBudget,
    /// Current host wall-clock timestamp in UNIX seconds.
    pub now_unix_sec: WallClockSec,
}

/// Observable execution report returned by [`PageManager::step_space`].
#[derive(Debug)]
pub struct PagedStepReport {
    /// Root space decision emitted by `Lv.1 step_kernel`.
    pub root_decision: KernelDecision,
    /// Outcomes of every child subspace unfolded during this turn.
    pub unfolded_children: Vec<UnfoldedChildOutcome>,
    /// Number of dormant child spaces skipped without unfolding (`0 CPU`).
    pub dormant_skipped: usize,
    /// Number of LRU evictions performed while servicing this turn.
    pub evictions: usize,
    /// Remaining [`StepBudget`] hops at turn completion.
    pub budget_remaining: u8,
    /// Spaces evicted from the LRU working set during this turn (in eviction order).
    pub evicted_spaces: Vec<SpaceId>,
    /// Opaque [`ExecutorSlotId`] handles evicted during this turn (in eviction order).
    pub evicted_slots: Vec<ExecutorSlotId>,
    /// Opaque [`ExecutorSlotId`] handles activated or refreshed during this turn (in access order).
    pub activated_slots: Vec<ExecutorSlotId>,
}

/// Structured error returned by [`PageManager`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PagerError {
    /// Atlas compilation or mutation error.
    Atlas(AtlasError),
    /// Cold-storage persistence or verification error across [`SpaceStateStore`].
    StateStore(StateStoreError),
    /// Referenced [`SpaceId`] does not exist in the active [`TopologyAtlas`].
    UnknownSpace(SpaceId),
    /// Internal blueprint lacked a valid `BoundBank` configuration.
    InvalidBoundSpec(SpaceId),
    /// Executor slot activation hook rejected or failed to prepare the bound slot.
    SlotHook(SlotHookError),
}

impl fmt::Display for PagerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Atlas(e) => write!(f, "atlas error: {e}"),
            Self::StateStore(e) => write!(f, "state store error: {e}"),
            Self::UnknownSpace(id) => write!(f, "unknown space id {}", id.0),
            Self::InvalidBoundSpec(id) => {
                write!(f, "space {} has invalid bound specs", id.0)
            }
            Self::SlotHook(e) => write!(f, "executor slot hook error: {e}"),
        }
    }
}

impl std::error::Error for PagerError {}

impl From<AtlasError> for PagerError {
    fn from(e: AtlasError) -> Self {
        Self::Atlas(e)
    }
}

impl From<StateStoreError> for PagerError {
    fn from(e: StateStoreError) -> Self {
        Self::StateStore(e)
    }
}

impl From<SlotHookError> for PagerError {
    fn from(e: SlotHookError) -> Self {
        Self::SlotHook(e)
    }
}

/// Virtual-memory on-demand hierarchical space pager over immutable [`TopologyAtlas`] and
/// separated mutable [`DynamicSpaceTable`].
pub struct PageManager {
    atlas: Arc<TopologyAtlas>,
    dynamic: DynamicSpaceTable,
    cold_specs: Vec<ColdSpaceSpec>,
    store: Box<dyn SpaceStateStore>,
    lru_capacity: usize,
    max_unfolds_per_parent: usize,
    lru_clock: u64,
    resident: Vec<ResidentSpace>,
}

impl PageManager {
    /// Builds a [`PageManager`] from an [`AtlasBlueprint`] with all spaces initially dormant
    /// (`0` resident state banks until unfolded).
    ///
    /// # Errors
    /// Returns [`PagerError`] if blueprint validation or static taint auditing fails.
    pub fn from_blueprint(
        blueprint: &AtlasBlueprint,
        store: Box<dyn SpaceStateStore>,
        lru_capacity: usize,
        evaporation_unit_sec: EvaporationUnitSec,
    ) -> Result<Self, PagerError> {
        let atlas = TopologyAtlas::from_blueprint(blueprint)?;
        let dynamic = DynamicSpaceTable::for_atlas(&atlas);
        let cold_specs = build_cold_specs(&atlas, blueprint, evaporation_unit_sec);
        let cap = lru_capacity.max(1);
        Ok(Self {
            atlas,
            dynamic,
            cold_specs,
            store,
            lru_capacity: cap,
            max_unfolds_per_parent: DEFAULT_MAX_UNFOLDS_PER_PARENT,
            lru_clock: 0,
            resident: Vec::with_capacity(cap),
        })
    }

    /// Borrows the immutable structural [`TopologyAtlas`].
    #[inline(always)]
    #[must_use]
    pub fn atlas(&self) -> &Arc<TopologyAtlas> {
        &self.atlas
    }

    /// Borrows the separated mutable [`DynamicSpaceTable`].
    #[inline(always)]
    #[must_use]
    pub fn dynamic(&self) -> &DynamicSpaceTable {
        &self.dynamic
    }

    #[inline(always)]
    pub(crate) fn dynamic_mut(&mut self) -> &mut DynamicSpaceTable {
        &mut self.dynamic
    }

    #[inline(always)]
    pub(crate) fn cold_spec(&self, id: SpaceId) -> Option<ColdSpaceSpec> {
        self.cold_specs.get(id.index()).copied()
    }

    #[inline(always)]
    pub(crate) fn max_unfolds_per_parent(&self) -> usize {
        self.max_unfolds_per_parent
    }

    #[inline(always)]
    pub(crate) fn resident_state_mut(&mut self, res_idx: usize) -> &mut DormantSpaceState {
        &mut self.resident[res_idx].state
    }

    /// Borrows the live [`DormantSpaceState`] of `id` if it is currently resident in the LRU
    /// working set (`None` when dormant).
    #[must_use]
    pub fn resident_state(&self, id: SpaceId) -> Option<&DormantSpaceState> {
        self.resident.iter().find(|r| r.id == id).map(|r| &r.state)
    }

    /// Borrows the underlying [`SpaceStateStore`].
    #[inline(always)]
    #[must_use]
    pub fn store(&self) -> &dyn SpaceStateStore {
        self.store.as_ref()
    }

    /// Returns the number of spaces currently resident in the bounded LRU working set.
    #[inline(always)]
    #[must_use]
    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    /// Returns the configured maximum LRU working-set capacity.
    #[inline(always)]
    #[must_use]
    pub const fn lru_capacity(&self) -> usize {
        self.lru_capacity
    }

    /// Returns the opaque [`ExecutorSlotId`] handles currently resident in the LRU working set.
    #[must_use]
    pub fn resident_executor_slots(&self) -> Vec<ExecutorSlotId> {
        self.resident
            .iter()
            .filter_map(|r| self.atlas.node(r.id).and_then(|n| n.executor_slot))
            .collect()
    }

    /// Configures maximum resonant children unfolded per parent turn (`>= 1`).
    pub fn set_max_unfolds_per_parent(&mut self, max_unfolds: usize) {
        self.max_unfolds_per_parent = max_unfolds.max(1);
    }

    /// Atomically swaps the immutable [`TopologyAtlas`] only upon consuming a valid `Lv.1`
    /// [`Clearance<Commit, SeamMatchInfo>`], flushing and clearing the resident LRU working set.
    ///
    /// Callers synchronizing external executor slot caches should use
    /// [`Self::commit_atlas_mutation_with_hook`] so resident slots receive
    /// [`ExecutorSlotHook::on_slot_evicted`] notifications before the working set is cleared.
    ///
    /// # Errors
    /// Returns [`PagerError`] if clearance validation, new blueprint auditing, or flush fails.
    pub fn commit_atlas_mutation(
        &mut self,
        clearance: Clearance<Commit, SeamMatchInfo>,
        next_blueprint: &AtlasBlueprint,
        evaporation_unit_sec: EvaporationUnitSec,
    ) -> Result<(), PagerError> {
        self.commit_atlas_mutation_impl(clearance, next_blueprint, evaporation_unit_sec, None)
    }

    /// Atomically swaps the immutable [`TopologyAtlas`] upon consuming a valid `Lv.1`
    /// [`Clearance<Commit, SeamMatchInfo>`], notifying `hook` via
    /// [`ExecutorSlotHook::on_slot_evicted`] for every resident space bound to an
    /// [`ExecutorSlotId`] before clearing the LRU working set.
    ///
    /// # Errors
    /// Returns [`PagerError`] if clearance validation, new blueprint auditing, or flush fails.
    /// On error, `hook` is not notified and the current resident working set remains intact.
    pub fn commit_atlas_mutation_with_hook(
        &mut self,
        clearance: Clearance<Commit, SeamMatchInfo>,
        next_blueprint: &AtlasBlueprint,
        evaporation_unit_sec: EvaporationUnitSec,
        hook: &mut impl ExecutorSlotHook,
    ) -> Result<(), PagerError> {
        self.commit_atlas_mutation_impl(clearance, next_blueprint, evaporation_unit_sec, Some(hook))
    }

    pub(crate) fn commit_atlas_mutation_impl(
        &mut self,
        clearance: Clearance<Commit, SeamMatchInfo>,
        next_blueprint: &AtlasBlueprint,
        evaporation_unit_sec: EvaporationUnitSec,
        hook: Option<&mut (dyn ExecutorSlotHook + '_)>,
    ) -> Result<(), PagerError> {
        let next_atlas = TopologyAtlas::commit_mutation(clearance, next_blueprint)?;
        if self.store.mode() == PersistenceMode::Persistent {
            self.flush_all()?;
        }
        if let Some(h) = hook {
            for res in &self.resident {
                if let Some(slot) = self.atlas.node(res.id).and_then(|n| n.executor_slot) {
                    h.on_slot_evicted(res.id, slot);
                }
            }
        }
        self.resident.clear();
        self.dynamic = DynamicSpaceTable::for_atlas(&next_atlas);
        self.cold_specs = build_cold_specs(&next_atlas, next_blueprint, evaporation_unit_sec);
        self.atlas = next_atlas;
        Ok(())
    }

    /// Flushes all dirty resident spaces via the configured [`SpaceStateStore`].
    ///
    /// # Errors
    /// Returns [`PagerError`] in [`PersistenceMode::Ephemeral`] or on backing store failure.
    pub fn flush_all(&mut self) -> Result<usize, PagerError> {
        let mut flushed = 0usize;
        for slot in &self.resident {
            if self.dynamic.is_dirty(slot.id)
                && let Some(loc) = self.atlas.locator(slot.id)
                && let Some(ref state_rel) = loc.state_rel
            {
                self.store.save_state(state_rel, &slot.state)?;
                self.dynamic.clear_dirty(slot.id);
                flushed += 1;
            }
        }
        Ok(flushed)
    }

    /// Executes one multi-hop recursive hierarchical turn rooted at `root_id` with shared
    /// [`StepBudget`] on-demand unfolding (`16 -> 256 -> 4,096`), hardware telemetry contraction,
    /// and strict cross-space pulse folding at every hop.
    ///
    /// # Errors
    /// Returns [`PagerError`] if `root_id` is unknown or `.lmnkl` state reload fails closed.
    pub fn step_space(
        &mut self,
        root_id: SpaceId,
        base_input: &KernelInput,
        query_sig: u32,
        telemetry: &dyn HostTelemetrySource,
        hop_budget: &mut StepBudget,
        now_unix_sec: WallClockSec,
    ) -> Result<PagedStepReport, PagerError> {
        self.step_space_with_hook(
            PagedStepRequest {
                root_id,
                base_input,
                query_sig,
                telemetry,
                hop_budget,
                now_unix_sec,
            },
            None,
        )
    }

    /// Executes one multi-hop recursive hierarchical turn while synchronously notifying an
    /// optional domain-agnostic [`ExecutorSlotHook`] on every LRU eviction and slot activation.
    ///
    /// # Errors
    /// Returns [`PagerError`] if `req.root_id` is unknown, `.lmnkl` state reload fails closed, or
    /// [`ExecutorSlotHook::on_slot_activated`] returns [`SlotHookError`].
    pub fn step_space_with_hook(
        &mut self,
        req: PagedStepRequest<'_>,
        hook: Option<&mut dyn ExecutorSlotHook>,
    ) -> Result<PagedStepReport, PagerError> {
        if self.atlas.node(req.root_id).is_none() {
            return Err(PagerError::UnknownSpace(req.root_id));
        }

        let mut ctx = RecursiveStepCtx {
            base_input: req.base_input,
            query_sig: req.query_sig,
            telemetry: req.telemetry,
            hop_budget: req.hop_budget,
            now_unix_sec: req.now_unix_sec,
            unfolded: Vec::new(),
            dormant_skipped: 0,
            trace: ResidencyTrace::default(),
            hook,
        };
        let root_decision = self.step_space_recursive(req.root_id, 0, &mut ctx)?;

        Ok(PagedStepReport {
            root_decision,
            unfolded_children: ctx.unfolded,
            dormant_skipped: ctx.dormant_skipped,
            evictions: ctx.trace.evictions,
            budget_remaining: ctx.hop_budget.remaining(),
            evicted_spaces: ctx.trace.evicted_spaces,
            evicted_slots: ctx.trace.evicted_slots,
            activated_slots: ctx.trace.activated_slots,
        })
    }

    fn step_space_recursive(
        &mut self,
        space_id: SpaceId,
        depth: u8,
        ctx: &mut RecursiveStepCtx<'_, '_>,
    ) -> Result<KernelDecision, PagerError> {
        // 1. Discover resonant children using zero-unfold hints and dormant 64 B pulses.
        let children: Vec<SpaceId> = self.atlas.children(space_id).to_vec();
        let mut resonant_candidates: Vec<(SpaceId, u8, u8)> = Vec::new();
        for child_id in children {
            let Some(child_node) = self.atlas.node(child_id) else {
                continue;
            };
            let dormant_sig = self.dynamic.pulse(child_id).map_or(0, |p| p.locality_sig);
            let bands_hint = count_matching_bands(ctx.query_sig, child_node.locality_sig_hint);
            let bands_pulse = if dormant_sig == 0 {
                0
            } else {
                count_matching_bands(ctx.query_sig, dormant_sig)
            };
            let best_bands = bands_hint.max(bands_pulse);
            if best_bands >= RESONANCE_MIN_BANDS {
                resonant_candidates.push((child_id, child_node.parent_port, best_bands));
            } else {
                ctx.dormant_skipped += 1;
            }
        }

        // Highest-resonance first, deterministic tie-break by SpaceId.
        resonant_candidates.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

        let mut parent_input = *ctx.base_input;
        let mut unfolded_count = 0usize;

        // 2. Recursively unfold up to `max_unfolds_per_parent` resonant children bounded by shared
        //    `hop_budget` across `16 -> 256 -> 4,096` hierarchy levels.
        for (child_id, parent_port, _bands) in resonant_candidates {
            if unfolded_count >= self.max_unfolds_per_parent || !ctx.hop_budget.try_consume() {
                ctx.dormant_skipped += 1;
                continue;
            }
            let next_depth = depth.saturating_add(1);
            let insert_pos = ctx.unfolded.len();
            let child_decision = self.step_space_recursive(child_id, next_depth, ctx)?;
            unfolded_count += 1;

            let child_pulse = child_decision.pulse;
            let child_internal_lacuna = child_pulse.lacuna();
            let emitted_tags = self
                .atlas
                .node(child_id)
                .map_or(liminika_liminal::PolicyTag::NONE, |n| n.transitive_tags)
                .union(liminika_liminal::PolicyTag::new(
                    child_pulse.active_tag_mask,
                ));

            // Strict Lv.0 zero-trust cross-space fold (always demotes observed child to Exterior).
            let folded_obs = PortObservation::from_cross_space_pulse(
                &child_pulse,
                emitted_tags,
                AgeEpochs::ZERO,
            );
            let port_idx = parent_port as usize;
            if port_idx < MAX_PORTS {
                parent_input.observations[port_idx] = folded_obs;
                parent_input.scope.read_mask |= 1u16 << port_idx;
            }

            ctx.unfolded.insert(
                insert_pos,
                UnfoldedChildOutcome {
                    child_id,
                    parent_port,
                    hop_depth: next_depth,
                    child_internal_lacuna,
                    folded_observation: folded_obs,
                    child_pulse,
                },
            );
        }

        // 3. Execute current space with folded child observations and live telemetry.
        let decision = self.execute_single_space(space_id, &parent_input, ctx)?;
        Ok(decision)
    }

    fn execute_single_space(
        &mut self,
        id: SpaceId,
        input: &KernelInput,
        ctx: &mut RecursiveStepCtx<'_, '_>,
    ) -> Result<KernelDecision, PagerError> {
        let (res_idx, _) = self.ensure_resident_raw(
            id,
            ctx.now_unix_sec,
            ctx.hook.as_deref_mut(),
            &mut ctx.trace,
        )?;
        let topology = self
            .atlas
            .topology(id)
            .ok_or(PagerError::UnknownSpace(id))?;
        let cold = self.cold_specs[id.index()];
        let loads = ctx.telemetry.sample_q15();
        let faults = ctx.telemetry.faults();

        let slot = &mut self.resident[res_idx];
        // Unified RAM-hit / disk-reload absence catch-up (fixes LRU cache-hit evaporation skip).
        let _ = slot.state.apply_absence_for_mode(
            cold.absence_mode,
            ctx.now_unix_sec,
            0,
            cold.resonance.decay_shift,
            cold.resonance.floor_q7,
        );
        let summary = slot.state.bound_bank.observe_all(&loads, &faults);
        let peak_load = loads[0].max(loads[1]).min(Q15_UNIT);

        let mut live_input = *input;
        live_input.load_sample_q15 = live_input.load_sample_q15.max(peak_load).min(Q15_UNIT);
        live_input.external_fault = live_input.external_fault || faults[0] || faults[1];

        let policy = KernelPolicy {
            bound_spec: cold.bound_specs[0],
            resonance: cold.resonance,
            contact_lens: ContactLens::open(ctx.query_sig, LENS_FLAG_EXTERIOR_AS_PREDICTED),
            seam_policy: SeamPolicy::with_egress_triad(),
            step_budget_limit: 8,
            max_k: summary.scale_width(4),
        };
        let decision = step_kernel(topology, &policy, &mut slot.state.kernel_state, &live_input);
        slot.state.meta.logical_epoch_id = slot.state.kernel_state.epoch_id;
        slot.state.meta.last_active_unix_sec = slot
            .state
            .meta
            .last_active_unix_sec
            .high_water(ctx.now_unix_sec);
        slot.state.meta.last_pulse = decision.pulse;

        // O(1) update to separated mutable DynamicSpaceTable (immutable TopologyAtlas untouched).
        self.dynamic.record_pulse(id, decision.pulse);
        Ok(decision)
    }

    pub(crate) fn ensure_resident_raw(
        &mut self,
        id: SpaceId,
        now_unix_sec: WallClockSec,
        mut hook: Option<&mut (dyn ExecutorSlotHook + '_)>,
        trace: &mut ResidencyTrace,
    ) -> Result<(usize, bool), PagerError> {
        if let Some(pos) = self.resident.iter().position(|r| r.id == id) {
            let exec_slot = self.atlas.node(id).and_then(|n| n.executor_slot);
            if let Some(exec_slot) = exec_slot
                && let Some(h) = hook.as_deref_mut()
            {
                h.on_slot_activated(id, exec_slot)?;
            }
            self.lru_clock = self.lru_clock.saturating_add(1);
            self.resident[pos].lru_tick = self.lru_clock;
            if let Some(exec_slot) = exec_slot {
                trace.activated_slots.push(exec_slot);
            }
            return Ok((pos, false));
        }

        let cold = *self
            .cold_specs
            .get(id.index())
            .ok_or(PagerError::UnknownSpace(id))?;
        let node = self.atlas.node(id).ok_or(PagerError::UnknownSpace(id))?;
        let expected_crc = node.topology_crc32;
        let exec_slot = node.executor_slot;

        let loaded_opt = if let Some(loc) = self.atlas.locator(id)
            && let Some(ref state_rel) = loc.state_rel
        {
            self.store.load_state(state_rel, expected_crc)?
        } else {
            None
        };

        let (state, dormant_seed_pulse, loaded_from_store) = match loaded_opt {
            Some(persisted) => {
                let pulse = persisted.meta.last_pulse;
                (persisted, Some(pulse), true)
            }
            None => {
                let bound_bank = BoundBank::new(cold.bound_specs, [0; HOST_BOUND_AXES])
                    .ok_or(PagerError::InvalidBoundSpec(id))?;
                let evap_unit = match cold.absence_mode {
                    AbsenceClockMode::HostPhysicalSec(u) => u,
                    AbsenceClockMode::ParentTurns(_) => EvaporationUnitSec::DISABLED,
                };
                (
                    DormantSpaceState {
                        meta: HostMeta {
                            schema_version: LMNKL_SCHEMA_VERSION,
                            logical_epoch_id: LogicalEpoch::ZERO,
                            last_active_unix_sec: now_unix_sec,
                            evaporation_unit_sec: evap_unit,
                            topology_crc32: expected_crc,
                            last_seen_parent_epoch: LogicalEpoch::ZERO,
                            phase_window_bits: 0,
                            last_pulse: BoundaryPulse::zeroed(),
                        },
                        kernel_state: KernelState::new(0, cold.resonance.floor_q7),
                        trace_bank: TraceBank::<HOST_TRACE_CAP>::empty(),
                        bound_bank,
                        horizon_map: HorizonMap::<HOST_HORIZON_CAP>::empty(),
                    },
                    None,
                    false,
                )
            }
        };

        if self.resident.len() >= self.lru_capacity {
            let victim_pos = self
                .resident
                .iter()
                .enumerate()
                .min_by_key(|(_, r)| r.lru_tick)
                .map(|(i, _)| i)
                .unwrap_or(0);
            let victim_id = self.resident[victim_pos].id;
            if self.store.mode() == PersistenceMode::Persistent
                && self.dynamic.is_dirty(victim_id)
                && let Some(loc) = self.atlas.locator(victim_id)
                && let Some(ref state_rel) = loc.state_rel
            {
                self.store
                    .save_state(state_rel, &self.resident[victim_pos].state)?;
                self.dynamic.clear_dirty(victim_id);
            }
            let victim = self.resident.remove(victim_pos);
            trace.evictions += 1;
            trace.evicted_spaces.push(victim.id);
            if let Some(victim_slot) = self.atlas.node(victim.id).and_then(|n| n.executor_slot) {
                trace.evicted_slots.push(victim_slot);
                if let Some(h) = hook.as_deref_mut() {
                    h.on_slot_evicted(victim.id, victim_slot);
                }
            }
        }

        if let Some(exec_slot) = exec_slot
            && let Some(h) = hook
        {
            h.on_slot_activated(id, exec_slot)?;
        }

        if let Some(pulse) = dormant_seed_pulse {
            self.dynamic.seed_dormant_pulse(id, pulse);
        }
        self.lru_clock = self.lru_clock.saturating_add(1);
        self.resident.push(ResidentSpace {
            id,
            lru_tick: self.lru_clock,
            state,
        });
        if let Some(exec_slot) = exec_slot {
            trace.activated_slots.push(exec_slot);
        }
        Ok((self.resident.len() - 1, loaded_from_store))
    }
}

fn build_cold_specs(
    atlas: &TopologyAtlas,
    blueprint: &AtlasBlueprint,
    default_evap: EvaporationUnitSec,
) -> Vec<ColdSpaceSpec> {
    blueprint
        .spaces
        .iter()
        .enumerate()
        .map(|(idx, sp)| {
            let node = atlas.node(SpaceId(idx as u32));
            let absence_mode = if sp.temporal_kind == TemporalKind::Timeless {
                AbsenceClockMode::DISABLED
            } else if let Some(explicit) = sp.absence_mode {
                explicit
            } else if node.is_some_and(|n| n.depth <= 1) && !default_evap.is_disabled() {
                AbsenceClockMode::HostPhysicalSec(default_evap)
            } else {
                AbsenceClockMode::DISABLED
            };
            ColdSpaceSpec {
                bound_specs: sp.bound_specs,
                resonance: sp.resonance,
                absence_mode,
            }
        })
        .collect()
}

struct RecursiveStepCtx<'a, 'h> {
    base_input: &'a KernelInput,
    query_sig: u32,
    telemetry: &'a dyn HostTelemetrySource,
    hop_budget: &'a mut StepBudget,
    now_unix_sec: WallClockSec,
    unfolded: Vec<UnfoldedChildOutcome>,
    dormant_skipped: usize,
    trace: ResidencyTrace,
    hook: Option<&'h mut dyn ExecutorSlotHook>,
}

#[inline(always)]
pub(crate) fn count_matching_bands(a: u32, b: u32) -> u8 {
    if a == 0 || b == 0 {
        return 0;
    }
    let mut matched = 0u8;
    for band in 0..4u32 {
        let shift = band * 8;
        if ((a >> shift) & 0xFF) == ((b >> shift) & 0xFF) {
            matched += 1;
        }
    }
    matched
}
