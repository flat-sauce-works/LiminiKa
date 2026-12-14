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

use liminika_core::{BoundBank, PendingMap, TraceBank};
use liminika_kernel::{JunctionMatchInfo, KernelState, PhysicalBoundSpec, ResidualPolicy};
use liminika_liminal::{
    BoundaryPulse, Clearance, Commit, Lacuna, LogicalEpoch, PortObservation, TemporalKind,
};

use crate::atlas::{
    AtlasBlueprint, AtlasError, DynamicSpaceTable, ExecutorSlotId, SpaceId, TopologyAtlas,
};
use crate::clock::{AbsenceClockMode, DecayUnitSec, WallClockSec};
use crate::state_store::{
    DormantSpaceState, HOST_PENDING_CAP, HOST_TRACE_CAP, HostMeta, LMNKL_SCHEMA_VERSION,
    PersistenceMode, SpaceStateStore, StateStoreError,
};
use crate::telemetry::HOST_BOUND_AXES;

/// Default maximum number of active unfolded spaces kept resident in the LRU working set (`8`).
pub const DEFAULT_LRU_CAPACITY: usize = 8;

/// Default maximum resonant child subspaces unfolded per parent step (`2`).
pub const DEFAULT_MAX_UNFOLDS_PER_PARENT: usize = 2;

/// Minimum matching 8-bit `locality_sig` bands required to trigger an on-demand subspace unfold.
pub const MIN_SIG_BAND_MATCHES: u8 = 2;

/// Cold static policy retained for on-demand instantiation when a dormant space pages in.
///
/// The `216 B` [`liminika_kernel::SpaceTopology`] is interned inside [`TopologyAtlas`] (shared
/// template table + `u16` index per space) rather than duplicated per space here.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ColdSpaceSpec {
    pub(crate) bound_specs: [PhysicalBoundSpec; HOST_BOUND_AXES],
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
    /// Builds a [`PageManager`] from an [`AtlasBlueprint`] using [`DEFAULT_LRU_CAPACITY`] (`8`).
    ///
    /// # Errors
    /// Returns [`PagerError`] if blueprint validation or static taint auditing fails.
    pub fn from_blueprint_with_default_lru(
        blueprint: &AtlasBlueprint,
        store: Box<dyn SpaceStateStore>,
        decay_unit_sec: DecayUnitSec,
    ) -> Result<Self, PagerError> {
        Self::from_blueprint(blueprint, store, DEFAULT_LRU_CAPACITY, decay_unit_sec)
    }

    /// Builds a [`PageManager`] from an [`AtlasBlueprint`] with all spaces initially dormant
    /// (`0` resident state banks until unfolded).
    ///
    /// # Errors
    /// Returns [`PagerError`] if blueprint validation or static taint auditing fails.
    pub fn from_blueprint(
        blueprint: &AtlasBlueprint,
        store: Box<dyn SpaceStateStore>,
        lru_capacity: usize,
        decay_unit_sec: DecayUnitSec,
    ) -> Result<Self, PagerError> {
        let atlas = TopologyAtlas::from_blueprint(blueprint)?;
        let dynamic = DynamicSpaceTable::for_atlas(&atlas);
        let cold_specs = build_cold_specs(&atlas, blueprint, decay_unit_sec);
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

    /// Rolls back a space's state and dynamic pulse table entry to their pre-execution values.
    ///
    /// If the space was resident prior to the failed turn (`was_resident_before_turn`) and was
    /// evicted mid-turn under tight `lru_capacity`, its exact pre-turn [`DormantSpaceState`] is
    /// restored back into `self.resident` (evicting a space newly loaded during the failed turn if
    /// needed to stay within `lru_capacity`), guaranteeing zero lost `Ephemeral` state and zero
    /// disk writes of uncommitted state.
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
        if let Some(slot) = self.resident.iter_mut().find(|r| r.id == id) {
            if was_resident_before_turn {
                slot.state = prev_state;
            } else if let Some(pos) = self.resident.iter().position(|r| r.id == id) {
                self.resident.remove(pos);
            }
        } else if was_resident_before_turn {
            if self.resident.len() >= self.lru_capacity {
                let drop_pos = self
                    .resident
                    .iter()
                    .position(|r| newly_loaded_spaces.contains(&r.id))
                    .unwrap_or(0);
                self.resident.remove(drop_pos);
            }
            self.lru_clock = self.lru_clock.saturating_add(1);
            self.resident.push(ResidentSpace {
                id,
                lru_tick: self.lru_clock,
                state: prev_state,
            });
        }
        self.dynamic
            .restore_entry(id, prev_pulse, prev_step_count, prev_dirty);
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
            if self.resident.iter().any(|r| r.id == *id) {
                continue;
            }
            if let Some(loc) = self.atlas.locator(*id)
                && let Some(ref state_rel) = loc.state_rel
            {
                self.store.save_state(state_rel, state)?;
                self.dynamic.clear_dirty(*id);
            }
        }
        Ok(())
    }

    /// Borrows the live [`DormantSpaceState`] of `id` if it is currently resident in the LRU
    /// working set (`None` when dormant).
    #[must_use]
    pub fn resident_state(&self, id: SpaceId) -> Option<&DormantSpaceState> {
        self.resident.iter().find(|r| r.id == id).map(|r| &r.state)
    }

    pub(crate) fn peek_persisted_state(
        &self,
        id: SpaceId,
    ) -> Result<Option<DormantSpaceState>, PagerError> {
        let Some(node) = self.atlas.node(id) else {
            return Ok(None);
        };
        if let Some(loc) = self.atlas.locator(id)
            && let Some(ref state_rel) = loc.state_rel
        {
            Ok(self.store.load_state(state_rel, node.topology_crc32)?)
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
    /// [`Clearance<Commit, JunctionMatchInfo>`], flushing and clearing the resident LRU working set.
    ///
    /// Callers synchronizing external executor slot caches should use
    /// [`Self::commit_atlas_mutation_with_hook`] so resident slots receive
    /// [`ExecutorSlotHook::on_slot_evicted`] notifications before the working set is cleared.
    ///
    /// # Errors
    /// Returns [`PagerError`] if clearance validation, new blueprint auditing, or flush fails.
    pub fn commit_atlas_mutation(
        &mut self,
        clearance: Clearance<Commit, JunctionMatchInfo>,
        next_blueprint: &AtlasBlueprint,
        decay_unit_sec: DecayUnitSec,
    ) -> Result<(), PagerError> {
        self.commit_atlas_mutation_impl(clearance, next_blueprint, decay_unit_sec, None)
    }

    /// Atomically swaps the immutable [`TopologyAtlas`] upon consuming a valid `Lv.1`
    /// [`Clearance<Commit, JunctionMatchInfo>`], notifying `hook` via
    /// [`ExecutorSlotHook::on_slot_evicted`] for every resident space bound to an
    /// [`ExecutorSlotId`] before clearing the LRU working set.
    ///
    /// # Errors
    /// Returns [`PagerError`] if clearance validation, new blueprint auditing, or flush fails.
    /// On error, `hook` is not notified and the current resident working set remains intact.
    pub fn commit_atlas_mutation_with_hook(
        &mut self,
        clearance: Clearance<Commit, JunctionMatchInfo>,
        next_blueprint: &AtlasBlueprint,
        decay_unit_sec: DecayUnitSec,
        hook: &mut impl ExecutorSlotHook,
    ) -> Result<(), PagerError> {
        self.commit_atlas_mutation_impl(clearance, next_blueprint, decay_unit_sec, Some(hook))
    }

    pub(crate) fn commit_atlas_mutation_impl(
        &mut self,
        clearance: Clearance<Commit, JunctionMatchInfo>,
        next_blueprint: &AtlasBlueprint,
        decay_unit_sec: DecayUnitSec,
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
        self.cold_specs = build_cold_specs(&next_atlas, next_blueprint, decay_unit_sec);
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

    pub(crate) fn ensure_resident_raw(
        &mut self,
        id: SpaceId,
        now_unix_sec: WallClockSec,
        protected_spaces: &[SpaceId],
        uncommitted_spaces: &[SpaceId],
        mut hook: Option<&mut (dyn ExecutorSlotHook + '_)>,
        trace: &mut ResidencyTrace,
    ) -> Result<(usize, bool, bool), PagerError> {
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
            return Ok((pos, false, true));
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
                let decay_unit = match cold.absence_mode {
                    AbsenceClockMode::HostPhysicalSec(u) => u,
                    AbsenceClockMode::ParentTurns(_) => DecayUnitSec::DISABLED,
                };
                (
                    DormantSpaceState {
                        meta: HostMeta {
                            schema_version: LMNKL_SCHEMA_VERSION,
                            logical_epoch_id: LogicalEpoch::ZERO,
                            last_active_unix_sec: now_unix_sec,
                            decay_unit_sec: decay_unit,
                            topology_crc32: expected_crc,
                            last_seen_parent_epoch: LogicalEpoch::ZERO,
                            phase_window_bits: 0,
                            last_pulse: BoundaryPulse::zeroed(),
                        },
                        kernel_state: KernelState::new(0, cold.residual.floor_q7),
                        trace_bank: TraceBank::<HOST_TRACE_CAP>::empty(),
                        bound_bank,
                        pending_map: PendingMap::<HOST_PENDING_CAP>::empty(),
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
                .filter(|(_, r)| !protected_spaces.contains(&r.id))
                .min_by_key(|(_, r)| r.lru_tick)
                .or_else(|| {
                    self.resident
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, r)| r.lru_tick)
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            let victim_id = self.resident[victim_pos].id;
            let victim_is_uncommitted = uncommitted_spaces.contains(&victim_id);
            if !victim_is_uncommitted
                && self.store.mode() == PersistenceMode::Persistent
                && self.dynamic.is_dirty(victim_id)
                && let Some(loc) = self.atlas.locator(victim_id)
                && let Some(ref state_rel) = loc.state_rel
            {
                self.store
                    .save_state(state_rel, &self.resident[victim_pos].state)?;
                self.dynamic.clear_dirty(victim_id);
            }
            let victim = self.resident.remove(victim_pos);
            if victim_is_uncommitted {
                trace
                    .deferred_uncommitted_flushes
                    .push((victim.id, victim.state));
            }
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
        Ok((self.resident.len() - 1, loaded_from_store, false))
    }
}

fn build_cold_specs(
    atlas: &TopologyAtlas,
    blueprint: &AtlasBlueprint,
    default_evap: DecayUnitSec,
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
