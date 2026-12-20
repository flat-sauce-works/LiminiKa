// name: substrate/interpretation/runtime/src/pager.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Virtual-memory on-demand [`PageManager`] scaling from `16 -> 256 -> 4,096` spaces within a
//! fixed LRU working set (`0` CPU and `0` state-bank residency for dormant spaces).
//!
//! Only locality-matched subspace ports unfold within a bounded [`liminika_kernel::StepBudget`]
//! (`2..=3` hops max), run `Lv.1 step_kernel`, update the separated [`DynamicSpaceTable`]
//! `64 B BoundaryPulse` in O(1), and fold back into their parent strictly through `Lv.0`
//! [`liminika_liminal::PortObservation::from_cross_space_pulse`] (enforcing `Lacuna::Exterior`
//! demotion and privilege stripping across space boundaries).

use std::fmt;
use std::sync::Arc;

use liminika_core::{BoundBank, TraceBank};
use liminika_kernel::{JunctionMatchInfo, KernelState, PhysicalBoundSpec, ResidualPolicy};
use liminika_liminal::{
    BoundaryPulse, Clearance, Commit, Lacuna, LogicalEpoch, PortObservation, TemporalKind,
};

use crate::clock::{AbsenceClockMode, DecayUnitSec, WallClockSec};
use crate::state_store::{
    DormantSpaceState, LMNKL_SCHEMA_VERSION, PersistenceMode, RUNTIME_TRACE_CAP,
    STATE_META_FLAG_LOCAL_ONLY, SpaceBindingSpec, SpaceStateMeta, SpaceStateStore,
    StateLoadExpectation, StateStoreError,
};
use crate::telemetry::RUNTIME_BOUND_AXES;
use crate::telemetry_map::is_space_public_eligible;
use crate::topology_graph::{
    DynamicSpaceTable, ExecutorSlotId, GraphBlueprint, GraphError, SpaceId, TopologyGraph,
};

/// Default maximum number of active unfolded spaces kept resident in the LRU working set (`8`).
pub const DEFAULT_LRU_CAPACITY: usize = 8;

/// Default maximum locality-matched child subspaces unfolded per parent step (`2`).
pub const DEFAULT_MAX_UNFOLDS_PER_PARENT: usize = 2;

/// Minimum matching 8-bit `locality_sig` bands required to trigger an on-demand subspace unfold.
pub const MIN_SIG_BAND_MATCHES: u8 = 2;

/// Cold static policy retained for on-demand instantiation when a dormant space pages in.
///
/// The `216 B` [`liminika_kernel::SpaceTopology`] is interned inside [`TopologyGraph`] (shared
/// template table + `u16` index per space) rather than duplicated per space here.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ColdSpaceSpec {
    pub(crate) bound_specs: [PhysicalBoundSpec; RUNTIME_BOUND_AXES],
    pub(crate) residual: ResidualPolicy,
    pub(crate) absence_mode: AbsenceClockMode,
}

/// Mutable eviction/activation trace accumulated during a paged turn.
#[derive(Debug, Default)]
pub(crate) struct ResidencyTrace {
    pub(crate) evictions: usize,
    pub(crate) evicted_spaces: Vec<SpaceId>,
    pub(crate) evicted_slots: Vec<ExecutorSlotId>,
    pub(crate) activated_slots: Vec<ExecutorSlotId>,
    /// Uncommitted in-flight spaces evicted mid-turn under tight `lru_capacity`; flushed to
    /// persistent cold storage strictly upon atomic turn commit (never mid-turn).
    pub(crate) deferred_uncommitted_flushes: Vec<(SpaceId, DormantSpaceState)>,
}

/// Parameters bundled for [`PageManager::rollback_space_execution`].
pub(crate) struct SpaceRollbackRestore {
    pub(crate) id: SpaceId,
    pub(crate) prev_state: DormantSpaceState,
    pub(crate) prev_pulse: BoundaryPulse,
    pub(crate) prev_step_count: u32,
    pub(crate) prev_dirty: bool,
    pub(crate) was_resident_before_turn: bool,
}

/// Visibility partition of a resident LRU slot inside [`PageManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResidencyPartition {
    Public,
    Confined,
}

/// Partition-qualified handle referencing one active slot inside [`PageManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResidentSlotRef {
    pub(crate) partition: ResidencyPartition,
    pub(crate) index: usize,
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
/// to prepare the slot for a space (`Copy`, zero raw strings or host paths).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotHookError {
    /// Domain-agnostic failure classification for programmatic branching.
    pub kind: SlotHookErrorKind,
    /// Space identifier whose activation failed.
    pub space_id: SpaceId,
    /// Executor slot handle bound to `space_id`.
    pub slot: ExecutorSlotId,
    /// Optional coarse OS I/O error category when `kind == SlotHookErrorKind::Io`.
    pub io_kind: Option<std::io::ErrorKind>,
}

impl SlotHookError {
    /// Creates a new [`SlotHookError`] describing a failed slot activation.
    #[inline(always)]
    #[must_use]
    pub const fn new(
        kind: SlotHookErrorKind,
        space_id: SpaceId,
        slot: ExecutorSlotId,
        io_kind: Option<std::io::ErrorKind>,
    ) -> Self {
        Self {
            kind,
            space_id,
            slot,
            io_kind,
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

    /// Returns the coarse OS I/O error category when present.
    #[inline(always)]
    #[must_use]
    pub const fn io_kind(&self) -> Option<std::io::ErrorKind> {
        self.io_kind
    }
}

impl fmt::Display for SlotHookError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.io_kind {
            Some(io_kind) => write!(
                f,
                "slot hook {} for space {} (slot {}, io {:?})",
                self.kind, self.space_id.0, self.slot.0, io_kind
            ),
            None => write!(
                f,
                "slot hook {} for space {} (slot {})",
                self.kind, self.space_id.0, self.slot.0
            ),
        }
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
    ///   pulse entry is left unchanged. When LRU was already at `lru_capacity`, the victim slot
    ///   has already been flushed (in [`PersistenceMode::Persistent`]) and evicted prior to this
    ///   callback so peak slot residency never exceeds `lru_capacity`; in
    ///   [`PersistenceMode::Persistent`] zero persisted state is lost, whereas in
    ///   [`PersistenceMode::Ephemeral`] the unbacked victim state is dropped on eviction.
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

/// Structured error returned by [`PageManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagerError {
    /// Graph compilation or mutation error.
    Graph(GraphError),
    /// Cold-storage persistence or verification error across [`SpaceStateStore`].
    StateStore(StateStoreError),
    /// Referenced [`SpaceId`] does not exist in the active [`TopologyGraph`].
    UnknownSpace(SpaceId),
    /// Internal blueprint lacked a valid `BoundBank` configuration.
    InvalidBoundSpec(SpaceId),
    /// Executor slot activation hook rejected or failed to prepare the bound slot.
    SlotHook(SlotHookError),
}

impl fmt::Display for PagerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(e) => write!(f, "graph error: {e}"),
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

impl From<GraphError> for PagerError {
    fn from(e: GraphError) -> Self {
        Self::Graph(e)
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

/// Virtual-memory on-demand hierarchical space pager over immutable [`TopologyGraph`] and
/// separated mutable [`DynamicSpaceTable`].
///
/// Enforces two-partition LRU isolation: strictly public-eligible spaces reside in
/// `public_resident` (capacity `lru_capacity`) and confined (`local_only` / secret-tainted)
/// spaces reside in `confined_resident` (independent capacity `lru_capacity`) with separate LRU
/// clocks so confined churn never evicts or perturbs public residency.
pub struct PageManager {
    graph: Arc<TopologyGraph>,
    dynamic: DynamicSpaceTable,
    cold_specs: Vec<ColdSpaceSpec>,
    store: Box<dyn SpaceStateStore>,
    lru_capacity: usize,
    max_unfolds_per_parent: usize,
    public_lru_clock: u64,
    confined_lru_clock: u64,
    public_resident: Vec<ResidentSpace>,
    confined_resident: Vec<ResidentSpace>,
}

impl PageManager {
    /// Builds a [`PageManager`] from an [`GraphBlueprint`] using [`DEFAULT_LRU_CAPACITY`] (`8`).
    ///
    /// # Errors
    /// Returns [`PagerError`] if blueprint validation or static taint auditing fails.
    pub fn from_blueprint_with_default_lru(
        blueprint: &GraphBlueprint,
        store: Box<dyn SpaceStateStore>,
        decay_unit_sec: DecayUnitSec,
    ) -> Result<Self, PagerError> {
        Self::from_blueprint(blueprint, store, DEFAULT_LRU_CAPACITY, decay_unit_sec)
    }

    /// Builds a [`PageManager`] from an [`GraphBlueprint`] with all spaces initially dormant
    /// (`0` resident state banks until unfolded).
    ///
    /// # Errors
    /// Returns [`PagerError`] if blueprint validation or static taint auditing fails.
    pub fn from_blueprint(
        blueprint: &GraphBlueprint,
        store: Box<dyn SpaceStateStore>,
        lru_capacity: usize,
        decay_unit_sec: DecayUnitSec,
    ) -> Result<Self, PagerError> {
        let graph = TopologyGraph::from_blueprint(blueprint)?;
        let dynamic = DynamicSpaceTable::for_graph(&graph);
        let cold_specs = build_cold_specs(&graph, blueprint, decay_unit_sec);
        let cap = lru_capacity.max(1);
        Ok(Self {
            graph,
            dynamic,
            cold_specs,
            store,
            lru_capacity: cap,
            max_unfolds_per_parent: DEFAULT_MAX_UNFOLDS_PER_PARENT,
            public_lru_clock: 0,
            confined_lru_clock: 0,
            public_resident: Vec::with_capacity(cap),
            confined_resident: Vec::with_capacity(cap),
        })
    }

    /// Borrows the immutable structural [`TopologyGraph`].
    #[inline(always)]
    #[must_use]
    pub fn graph(&self) -> &Arc<TopologyGraph> {
        &self.graph
    }

    /// Borrows the separated mutable [`DynamicSpaceTable`].
    #[inline(always)]
    #[must_use]
    pub(crate) fn dynamic(&self) -> &DynamicSpaceTable {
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
    fn partition_for(&self, id: SpaceId) -> ResidencyPartition {
        match self.graph.node(id) {
            Some(node)
                if is_space_public_eligible(
                    node.is_local_only,
                    node.transitive_tags,
                    node.transitive_restrict,
                ) =>
            {
                ResidencyPartition::Public
            }
            _ => ResidencyPartition::Confined,
        }
    }

    #[inline(always)]
    pub(crate) fn resident_state_mut(&mut self, slot: ResidentSlotRef) -> &mut DormantSpaceState {
        match slot.partition {
            ResidencyPartition::Public => &mut self.public_resident[slot.index].state,
            ResidencyPartition::Confined => &mut self.confined_resident[slot.index].state,
        }
    }

    /// Rolls back a space's state and dynamic pulse table entry to their pre-execution values.
    ///
    /// Restores strictly inside `id`'s assigned visibility partition so rolling back a confined
    /// space never disturbs `public_resident` or `public_lru_clock`.
    pub(crate) fn rollback_space_execution(
        &mut self,
        restore: SpaceRollbackRestore,
        newly_loaded_spaces: &[SpaceId],
    ) {
        let SpaceRollbackRestore {
            id,
            prev_state,
            prev_pulse,
            prev_step_count,
            prev_dirty,
            was_resident_before_turn,
        } = restore;
        let partition = self.partition_for(id);
        let lru_cap = self.lru_capacity;
        let (vec, clock) = match partition {
            ResidencyPartition::Public => (&mut self.public_resident, &mut self.public_lru_clock),
            ResidencyPartition::Confined => {
                (&mut self.confined_resident, &mut self.confined_lru_clock)
            }
        };
        if let Some(slot) = vec.iter_mut().find(|r| r.id == id) {
            if was_resident_before_turn {
                slot.state = prev_state;
            } else if let Some(pos) = vec.iter().position(|r| r.id == id) {
                vec.remove(pos);
            }
        } else if was_resident_before_turn {
            if vec.len() >= lru_cap {
                let drop_pos = vec
                    .iter()
                    .position(|r| newly_loaded_spaces.contains(&r.id))
                    .unwrap_or(0);
                vec.remove(drop_pos);
            }
            *clock = clock.saturating_add(1);
            vec.push(ResidentSpace {
                id,
                lru_tick: *clock,
                state: prev_state,
            });
        }
        self.dynamic
            .restore_entry(id, prev_pulse, prev_step_count, prev_dirty);
    }

    fn space_binding_for(&self, id: SpaceId) -> Option<[u8; 32]> {
        let node = self.graph.node(id)?;
        let loc = self.graph.locator(id)?;
        let name = self.graph.name(id)?;
        Some(self.store.compute_space_binding(SpaceBindingSpec {
            blueprint_scope: &loc.blueprint_rel,
            space_name: name,
            domain: node.root_domain,
            is_local_only: node.is_local_only,
        }))
    }

    /// Flushes deferred uncommitted evictions to persistent cold storage right before atomic turn
    /// commit. Fails closed on store error so the caller can roll back cleanly.
    pub(crate) fn flush_deferred_evictions(
        &mut self,
        deferred: &[(SpaceId, DormantSpaceState)],
    ) -> Result<(), PagerError> {
        if self.store.mode() != PersistenceMode::Persistent {
            return Ok(());
        }
        for (id, state) in deferred {
            if self.public_resident.iter().any(|r| r.id == *id)
                || self.confined_resident.iter().any(|r| r.id == *id)
            {
                continue;
            }
            if let Some(loc) = self.graph.locator(*id)
                && let Some(ref state_rel) = loc.state_rel
                && let Some(binding) = self.space_binding_for(*id)
            {
                self.store.save_state(state_rel, binding, state)?;
                self.dynamic.clear_dirty(*id);
            }
        }
        Ok(())
    }

    /// Borrows the live [`DormantSpaceState`] of `id` if it is currently resident in the LRU
    /// working set (`None` when dormant).
    #[must_use]
    pub(crate) fn resident_state(&self, id: SpaceId) -> Option<&DormantSpaceState> {
        match self.partition_for(id) {
            ResidencyPartition::Public => self
                .public_resident
                .iter()
                .find(|r| r.id == id)
                .map(|r| &r.state),
            ResidencyPartition::Confined => self
                .confined_resident
                .iter()
                .find(|r| r.id == id)
                .map(|r| &r.state),
        }
    }

    pub(crate) fn peek_persisted_state(
        &self,
        id: SpaceId,
    ) -> Result<Option<DormantSpaceState>, PagerError> {
        let Some(node) = self.graph.node(id) else {
            return Ok(None);
        };
        if let Some(loc) = self.graph.locator(id)
            && let Some(ref state_rel) = loc.state_rel
            && let Some(binding) = self.space_binding_for(id)
        {
            let expect = StateLoadExpectation {
                topology_crc32: node.topology_crc32,
                space_binding_blake3: binding,
                is_local_only: node.is_local_only,
            };
            Ok(self.store.load_state(state_rel, expect)?)
        } else {
            Ok(None)
        }
    }

    /// Borrows the underlying [`SpaceStateStore`].
    #[inline(always)]
    #[must_use]
    pub fn store(&self) -> &dyn SpaceStateStore {
        self.store.as_ref()
    }

    /// Returns the number of spaces currently resident across both LRU partitions.
    #[inline(always)]
    #[must_use]
    pub(crate) fn resident_count(&self) -> usize {
        self.public_resident.len() + self.confined_resident.len()
    }

    /// Returns the number of strictly public-eligible spaces currently resident (`O(1)`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn public_resident_count(&self) -> usize {
        self.public_resident.len()
    }

    /// Returns the number of confined spaces currently resident (`O(1)`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn confined_resident_count(&self) -> usize {
        self.confined_resident.len()
    }

    /// Returns the configured per-partition maximum LRU working-set capacity.
    #[inline(always)]
    #[must_use]
    pub const fn lru_capacity(&self) -> usize {
        self.lru_capacity
    }

    /// Returns the opaque [`ExecutorSlotId`] handles currently resident across both partitions.
    #[must_use]
    pub(crate) fn resident_executor_slots(&self) -> Vec<ExecutorSlotId> {
        self.public_resident
            .iter()
            .chain(self.confined_resident.iter())
            .filter_map(|r| self.graph.node(r.id).and_then(|n| n.executor_slot))
            .collect()
    }

    /// Configures maximum locality-matched children unfolded per parent turn (`>= 1`).
    pub fn set_max_unfolds_per_parent(&mut self, max_unfolds: usize) {
        self.max_unfolds_per_parent = max_unfolds.max(1);
    }

    /// Atomically swaps the immutable [`TopologyGraph`] only upon consuming a valid `Lv.1`
    /// [`Clearance<Commit, JunctionMatchInfo>`], flushing and clearing the resident LRU working set.
    ///
    /// Callers synchronizing external executor slot caches should use
    /// [`Self::commit_graph_mutation_with_hook`] so resident slots receive
    /// [`ExecutorSlotHook::on_slot_evicted`] notifications before the working set is cleared.
    ///
    /// # Errors
    /// Returns [`PagerError`] if clearance validation, new blueprint auditing, or flush fails.
    pub fn commit_graph_mutation(
        &mut self,
        clearance: Clearance<Commit, JunctionMatchInfo>,
        next_blueprint: &GraphBlueprint,
        decay_unit_sec: DecayUnitSec,
    ) -> Result<(), PagerError> {
        self.commit_graph_mutation_impl(clearance, next_blueprint, decay_unit_sec, None)
    }

    /// Atomically swaps the immutable [`TopologyGraph`] upon consuming a valid `Lv.1`
    /// [`Clearance<Commit, JunctionMatchInfo>`], notifying `hook` via
    /// [`ExecutorSlotHook::on_slot_evicted`] for every resident space bound to an
    /// [`ExecutorSlotId`] before clearing the LRU working set.
    ///
    /// # Errors
    /// Returns [`PagerError`] if clearance validation, new blueprint auditing, or flush fails.
    /// On error, `hook` is not notified and the current resident working set remains intact.
    pub fn commit_graph_mutation_with_hook(
        &mut self,
        clearance: Clearance<Commit, JunctionMatchInfo>,
        next_blueprint: &GraphBlueprint,
        decay_unit_sec: DecayUnitSec,
        hook: &mut impl ExecutorSlotHook,
    ) -> Result<(), PagerError> {
        self.commit_graph_mutation_impl(clearance, next_blueprint, decay_unit_sec, Some(hook))
    }

    pub(crate) fn commit_graph_mutation_impl(
        &mut self,
        clearance: Clearance<Commit, JunctionMatchInfo>,
        next_blueprint: &GraphBlueprint,
        decay_unit_sec: DecayUnitSec,
        hook: Option<&mut (dyn ExecutorSlotHook + '_)>,
    ) -> Result<(), PagerError> {
        let next_graph = TopologyGraph::commit_mutation(clearance, next_blueprint)?;
        if self.store.mode() == PersistenceMode::Persistent {
            self.flush_all()?;
        }
        if let Some(h) = hook {
            for res in self
                .public_resident
                .iter()
                .chain(self.confined_resident.iter())
            {
                if let Some(slot) = self.graph.node(res.id).and_then(|n| n.executor_slot) {
                    h.on_slot_evicted(res.id, slot);
                }
            }
        }
        self.public_resident.clear();
        self.confined_resident.clear();
        self.dynamic = DynamicSpaceTable::for_graph(&next_graph);
        self.cold_specs = build_cold_specs(&next_graph, next_blueprint, decay_unit_sec);
        self.graph = next_graph;
        Ok(())
    }

    /// Flushes all dirty resident spaces via the configured [`SpaceStateStore`].
    ///
    /// # Errors
    /// Returns [`PagerError`] in [`PersistenceMode::Ephemeral`] or on backing store failure.
    pub fn flush_all(&mut self) -> Result<usize, PagerError> {
        let mut flushed = 0usize;
        for slot in self
            .public_resident
            .iter()
            .chain(self.confined_resident.iter())
        {
            if self.dynamic.is_dirty(slot.id)
                && let Some(loc) = self.graph.locator(slot.id)
                && let Some(ref state_rel) = loc.state_rel
                && let Some(binding) = self.space_binding_for(slot.id)
            {
                self.store.save_state(state_rel, binding, &slot.state)?;
                self.dynamic.clear_dirty(slot.id);
                flushed += 1;
            }
        }
        Ok(flushed)
    }

    /// Drops `id` from active RAM residency and explicitly zero-scrubs its [`DormantSpaceState`]
    /// while preserving any persisted `.lmnkl` disk slot intact (`Residency Release`).
    ///
    /// Returns `Ok(true)` if `id` was resident in RAM and scrubbed, or `Ok(false)` if already
    /// dormant.
    ///
    /// # Errors
    /// Returns [`PagerError::UnknownSpace`] if `id` is not registered in [`TopologyGraph`].
    pub(crate) fn release_residency(&mut self, id: SpaceId) -> Result<bool, PagerError> {
        if self.graph.node(id).is_none() {
            return Err(PagerError::UnknownSpace(id));
        }
        let partition = self.partition_for(id);
        let vec = match partition {
            ResidencyPartition::Public => &mut self.public_resident,
            ResidencyPartition::Confined => &mut self.confined_resident,
        };
        let was_resident = if let Some(pos) = vec.iter().position(|r| r.id == id) {
            let mut removed = vec.remove(pos);
            removed.state.zero_scrub();
            true
        } else {
            false
        };
        self.dynamic.clear_dirty(id);
        Ok(was_resident)
    }

    /// Permanently deletes `id`'s persisted `.lmnkl` slot (if configured) and resets its dormant
    /// dynamic pulse entry to [`BoundaryPulse::zeroed`] (`Persistent Release`).
    ///
    /// # Errors
    /// Returns [`PagerError`] on unknown space or backing store deletion failure.
    pub(crate) fn delete_persisted_state(&mut self, id: SpaceId) -> Result<(), PagerError> {
        if self.graph.node(id).is_none() {
            return Err(PagerError::UnknownSpace(id));
        }
        if let Some(loc) = self.graph.locator(id)
            && let Some(ref state_rel) = loc.state_rel
        {
            self.store.delete_state(state_rel)?;
        }
        self.dynamic
            .restore_entry(id, BoundaryPulse::zeroed(), 0, false);
        Ok(())
    }

    /// Returns `true` when `id` has at least one child subspace in [`TopologyGraph`].
    #[inline]
    #[must_use]
    pub(crate) fn has_children(&self, id: SpaceId) -> bool {
        !self.graph.children(id).is_empty()
    }

    pub(crate) fn ensure_resident_raw(
        &mut self,
        id: SpaceId,
        now_unix_sec: WallClockSec,
        protected_spaces: &[SpaceId],
        uncommitted_spaces: &[SpaceId],
        mut hook: Option<&mut (dyn ExecutorSlotHook + '_)>,
        trace: &mut ResidencyTrace,
    ) -> Result<(ResidentSlotRef, bool, bool), PagerError> {
        let partition = self.partition_for(id);
        let existing_pos = match partition {
            ResidencyPartition::Public => self.public_resident.iter().position(|r| r.id == id),
            ResidencyPartition::Confined => self.confined_resident.iter().position(|r| r.id == id),
        };
        if let Some(pos) = existing_pos {
            let exec_slot = self.graph.node(id).and_then(|n| n.executor_slot);
            if let Some(exec_slot) = exec_slot
                && let Some(h) = hook.as_deref_mut()
            {
                h.on_slot_activated(id, exec_slot)?;
            }
            match partition {
                ResidencyPartition::Public => {
                    self.public_lru_clock = self.public_lru_clock.saturating_add(1);
                    self.public_resident[pos].lru_tick = self.public_lru_clock;
                }
                ResidencyPartition::Confined => {
                    self.confined_lru_clock = self.confined_lru_clock.saturating_add(1);
                    self.confined_resident[pos].lru_tick = self.confined_lru_clock;
                }
            }
            if let Some(exec_slot) = exec_slot {
                trace.activated_slots.push(exec_slot);
            }
            return Ok((
                ResidentSlotRef {
                    partition,
                    index: pos,
                },
                false,
                true,
            ));
        }

        let cold = *self
            .cold_specs
            .get(id.index())
            .ok_or(PagerError::UnknownSpace(id))?;
        let node = *self.graph.node(id).ok_or(PagerError::UnknownSpace(id))?;
        let expected_crc = node.topology_crc32;
        let exec_slot = node.executor_slot;
        let binding = self.space_binding_for(id).unwrap_or([0u8; 32]);
        let expect = StateLoadExpectation {
            topology_crc32: expected_crc,
            space_binding_blake3: binding,
            is_local_only: node.is_local_only,
        };

        let loaded_opt = if let Some(loc) = self.graph.locator(id)
            && let Some(ref state_rel) = loc.state_rel
        {
            self.store.load_state(state_rel, expect)?
        } else {
            None
        };

        let (state, dormant_seed_pulse, loaded_from_store) = match loaded_opt {
            Some(persisted) => {
                let pulse = persisted.meta.last_pulse;
                (persisted, Some(pulse), true)
            }
            None => {
                let bound_bank = BoundBank::new(cold.bound_specs, [0; RUNTIME_BOUND_AXES])
                    .ok_or(PagerError::InvalidBoundSpec(id))?;
                let decay_unit = match cold.absence_mode {
                    AbsenceClockMode::WallClockSec(u) => u,
                    AbsenceClockMode::ParentTurns(_) => DecayUnitSec::DISABLED,
                };
                let origin_flags = if node.is_local_only {
                    STATE_META_FLAG_LOCAL_ONLY
                } else {
                    0
                };
                (
                    DormantSpaceState {
                        meta: SpaceStateMeta {
                            schema_version: LMNKL_SCHEMA_VERSION,
                            logical_epoch_id: LogicalEpoch::ZERO,
                            last_active_unix_sec: now_unix_sec,
                            decay_unit_sec: decay_unit,
                            topology_crc32: expected_crc,
                            last_seen_parent_epoch: LogicalEpoch::ZERO,
                            phase_window_bits: 0,
                            origin_flags,
                            last_pulse: BoundaryPulse::zeroed(),
                        },
                        kernel_state: KernelState::new(0, cold.residual.floor_q7),
                        trace_bank: TraceBank::<RUNTIME_TRACE_CAP>::empty(),
                        bound_bank,
                    },
                    None,
                    false,
                )
            }
        };

        let partition_len = match partition {
            ResidencyPartition::Public => self.public_resident.len(),
            ResidencyPartition::Confined => self.confined_resident.len(),
        };
        if partition_len >= self.lru_capacity {
            let victim_pos = {
                let vec = match partition {
                    ResidencyPartition::Public => &self.public_resident,
                    ResidencyPartition::Confined => &self.confined_resident,
                };
                vec.iter()
                    .enumerate()
                    .filter(|(_, r)| !protected_spaces.contains(&r.id))
                    .min_by_key(|(_, r)| r.lru_tick)
                    .or_else(|| vec.iter().enumerate().min_by_key(|(_, r)| r.lru_tick))
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            };
            let victim_id = match partition {
                ResidencyPartition::Public => self.public_resident[victim_pos].id,
                ResidencyPartition::Confined => self.confined_resident[victim_pos].id,
            };
            let victim_is_uncommitted = uncommitted_spaces.contains(&victim_id);
            if !victim_is_uncommitted
                && self.store.mode() == PersistenceMode::Persistent
                && self.dynamic.is_dirty(victim_id)
                && let Some(loc) = self.graph.locator(victim_id)
                && let Some(ref state_rel) = loc.state_rel
            {
                let victim_state = match partition {
                    ResidencyPartition::Public => &self.public_resident[victim_pos].state,
                    ResidencyPartition::Confined => &self.confined_resident[victim_pos].state,
                };
                if let Some(victim_binding) = self.space_binding_for(victim_id) {
                    self.store
                        .save_state(state_rel, victim_binding, victim_state)?;
                    self.dynamic.clear_dirty(victim_id);
                }
            }
            let victim = match partition {
                ResidencyPartition::Public => self.public_resident.remove(victim_pos),
                ResidencyPartition::Confined => self.confined_resident.remove(victim_pos),
            };
            if victim_is_uncommitted {
                trace
                    .deferred_uncommitted_flushes
                    .push((victim.id, victim.state));
            }
            trace.evictions += 1;
            trace.evicted_spaces.push(victim.id);
            if let Some(victim_slot) = self.graph.node(victim.id).and_then(|n| n.executor_slot) {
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
        let new_index = match partition {
            ResidencyPartition::Public => {
                self.public_lru_clock = self.public_lru_clock.saturating_add(1);
                self.public_resident.push(ResidentSpace {
                    id,
                    lru_tick: self.public_lru_clock,
                    state,
                });
                self.public_resident.len() - 1
            }
            ResidencyPartition::Confined => {
                self.confined_lru_clock = self.confined_lru_clock.saturating_add(1);
                self.confined_resident.push(ResidentSpace {
                    id,
                    lru_tick: self.confined_lru_clock,
                    state,
                });
                self.confined_resident.len() - 1
            }
        };
        if let Some(exec_slot) = exec_slot {
            trace.activated_slots.push(exec_slot);
        }
        Ok((
            ResidentSlotRef {
                partition,
                index: new_index,
            },
            loaded_from_store,
            false,
        ))
    }
}

fn build_cold_specs(
    graph: &TopologyGraph,
    blueprint: &GraphBlueprint,
    default_decay_unit: DecayUnitSec,
) -> Vec<ColdSpaceSpec> {
    blueprint
        .spaces
        .iter()
        .enumerate()
        .map(|(idx, sp)| {
            let node = graph.node(SpaceId(idx as u32));
            let absence_mode = if sp.temporal_kind == TemporalKind::Timeless {
                AbsenceClockMode::DISABLED
            } else if let Some(explicit) = sp.absence_mode {
                explicit
            } else if node.is_some_and(|n| n.depth <= 1) && !default_decay_unit.is_disabled() {
                AbsenceClockMode::WallClockSec(default_decay_unit)
            } else {
                AbsenceClockMode::DISABLED
            };
            ColdSpaceSpec {
                bound_specs: sp.bound_specs,
                residual: sp.residual,
                absence_mode,
            }
        })
        .collect()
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
