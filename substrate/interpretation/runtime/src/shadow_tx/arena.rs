// name: substrate/interpretation/runtime/src/shadow_tx/arena.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Monotonic Tree-Borrows-style transaction lifecycle ([`TxLifecycleState`]), 4-tuple CAS
//! precondition ([`CasPrecondition`]), zero-allocation stack [`InlineDelta`], and strictly
//! zone-separated [`PublicShadowArena`] / [`ConfinedShadowArena`] (`0 unsafe`, `0 float`,
//! WASM-compatible).

use core::sync::atomic::{Ordering, compiler_fence};
use std::fmt;

use liminika_codec::IngressSkeletonEntry;
use liminika_kernel::{JunctionResolution, KernelDecision, LaneSelection, StepBudget};
use liminika_liminal::{
    BoundaryPulse, LogicalEpoch, PolicyTag, SHADOW_MAX_BRANCHES, TemporalKind,
    scrub_option_in_place, scrub_slot_in_place,
};

use crate::clock::MonotonicWallClock;
use crate::observer_index::SpaceEpochHeader;
use crate::pager::{ResidencyPartition, UnfoldedChildOutcome};
use crate::state_store::DormantSpaceState;
use crate::telemetry_map::PulseVisibility;
use crate::topology_graph::{ExecutorSlotId, SpaceId};

use super::inline_list::{InlineList, STEP_OUTCOME_INLINE_CAP};

/// Monotonic Tree-Borrows-style lifecycle state for one speculative runtime transaction.
///
/// Only two terminal transitions are legal from [`Self::Reserved`]:
/// - `Reserved -> Active`: all fallible checks and the 4-tuple [`CasPrecondition`] passed and
///   staged deltas committed atomically.
/// - `Reserved -> Disabled`: error, policy veto, loser shadow branch, or `required_mask` abort
///   discarded and scrubbed all staged deltas with zero live state mutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TxLifecycleState {
    /// Speculative read-only staging phase; live `Runtime` state has not been mutated.
    Reserved,
    /// Single-point 4-tuple CAS commit completed atomically.
    Active,
    /// Transaction aborted or discarded as a losing shadow branch; all staged deltas scrubbed.
    Disabled,
}

impl TxLifecycleState {
    /// Transitions strictly from [`Self::Reserved`] to [`Self::Active`].
    #[inline(always)]
    pub(crate) fn mark_active(&mut self) -> bool {
        if *self == Self::Reserved {
            *self = Self::Active;
            true
        } else {
            false
        }
    }

    /// Transitions strictly from [`Self::Reserved`] to [`Self::Disabled`].
    #[inline(always)]
    pub(crate) fn mark_disabled(&mut self) -> bool {
        if *self == Self::Reserved {
            *self = Self::Disabled;
            true
        } else {
            false
        }
    }
}

/// Immutable 4-tuple CAS precondition captured at [`TxLifecycleState::Reserved`] entry and
/// verified immediately before the single infallible [`TxLifecycleState::Active`] commit point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CasPrecondition {
    /// Immutable `public_base_crc32` of the active [`crate::TopologyGraph`].
    pub public_base_crc32: u32,
    /// Global `Runtime` macro epoch observed at transaction start.
    pub macro_epoch: LogicalEpoch,
    /// Irreversible `PublicOnly` broadcast lockout flag observed at transaction start.
    pub broadcast_locked: bool,
    /// Focal space's `ObserverIndex` `local_epoch` observed at transaction start.
    pub focus_space_epoch: LogicalEpoch,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PendingTelemetryUpdate {
    pub(crate) space_id: SpaceId,
    pub(crate) subtree_root: SpaceId,
    pub(crate) temporal_kind: TemporalKind,
    pub(crate) pulse: BoundaryPulse,
    pub(crate) macro_spread_q7: u8,
    pub(crate) visibility: PulseVisibility,
    pub(crate) policy_tag: PolicyTag,
    pub(crate) restrict_mask: u8,
}

impl PendingTelemetryUpdate {
    #[inline(always)]
    pub(crate) const fn zeroed() -> Self {
        Self {
            space_id: SpaceId(0),
            subtree_root: SpaceId(0),
            temporal_kind: TemporalKind::Temporal,
            pulse: BoundaryPulse::zeroed(),
            macro_spread_q7: 0,
            visibility: PulseVisibility::Public,
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct StagedPulseUpdate {
    pub(crate) space_id: SpaceId,
    pub(crate) pulse: BoundaryPulse,
    /// `true` for a full `record_pulse` (increments `step_count` and sets `dirty = true`);
    /// `false` for a read-only `seed_dormant_pulse` hydration (`dirty = false`).
    pub(crate) is_step_record: bool,
}

impl StagedPulseUpdate {
    #[inline(always)]
    pub(crate) const fn zeroed() -> Self {
        Self {
            space_id: SpaceId(0),
            pulse: BoundaryPulse::zeroed(),
            is_step_record: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct StagedHeaderUpdate {
    pub(crate) space_id: SpaceId,
    pub(crate) header: SpaceEpochHeader,
    pub(crate) last_active_macro_epoch: LogicalEpoch,
}

impl StagedHeaderUpdate {
    #[inline(always)]
    pub(crate) const fn zeroed() -> Self {
        Self {
            space_id: SpaceId(0),
            header: SpaceEpochHeader::empty(),
            last_active_macro_epoch: LogicalEpoch::ZERO,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct StagedSpaceEntry {
    pub(crate) space_id: SpaceId,
    pub(crate) partition: ResidencyPartition,
    pub(crate) state: DormantSpaceState,
    pub(crate) lru_tick: u64,
    pub(crate) was_resident_before_turn: bool,
    pub(crate) evicted_mid_turn: bool,
    pub(crate) executed_in_turn: bool,
}

impl StagedSpaceEntry {
    pub(crate) fn zero_scrub(&mut self) {
        scrub_slot_in_place(&mut self.space_id, SpaceId(0));
        scrub_slot_in_place(&mut self.partition, ResidencyPartition::Public);
        self.state.zero_scrub();
        scrub_slot_in_place(&mut self.lru_tick, 0);
        scrub_slot_in_place(&mut self.was_resident_before_turn, false);
        scrub_slot_in_place(&mut self.evicted_mid_turn, false);
        scrub_slot_in_place(&mut self.executed_in_turn, false);
    }
}

#[derive(Debug, Clone)]
pub(crate) struct StagedEviction {
    pub(crate) victim_id: SpaceId,
    pub(crate) partition: ResidencyPartition,
    pub(crate) exec_slot: Option<ExecutorSlotId>,
    /// `true` when the evicted victim had prior-turn dirty state in `Persistent` mode that must
    /// be persisted before eviction.
    pub(crate) flush_prior_committed: bool,
    /// `Some` strictly when an in-turn uncommitted space was evicted mid-turn under tight
    /// `lru_capacity == 1` and must be flushed on commit if not re-resident.
    pub(crate) uncommitted_state: Option<DormantSpaceState>,
}

impl StagedEviction {
    pub(crate) fn zero_scrub(&mut self) {
        scrub_slot_in_place(&mut self.victim_id, SpaceId(0));
        scrub_slot_in_place(&mut self.partition, ResidencyPartition::Public);
        scrub_option_in_place(&mut self.exec_slot, ExecutorSlotId(0));
        scrub_slot_in_place(&mut self.flush_prior_committed, false);
        if let Some(ref mut st) = self.uncommitted_state {
            st.zero_scrub();
        }
        self.uncommitted_state = None;
        let _ = core::hint::black_box(&mut self.uncommitted_state);
        compiler_fence(Ordering::SeqCst);
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct StagedActivation {
    pub(crate) space_id: SpaceId,
    pub(crate) slot: ExecutorSlotId,
}

impl StagedActivation {
    #[inline(always)]
    pub(crate) const fn zeroed() -> Self {
        Self {
            space_id: SpaceId(0),
            slot: ExecutorSlotId(0),
        }
    }
}

#[derive(Debug)]
pub(crate) struct SingleSpaceExec {
    pub(crate) decision: KernelDecision,
    pub(crate) macro_spread_q7: u8,
    pub(crate) absence_ticks: u32,
    pub(crate) timeless_links_consulted: usize,
    pub(crate) trace_deposited: bool,
}

impl SingleSpaceExec {
    fn zero_scrub(&mut self) {
        scrub_slot_in_place(&mut self.decision.pulse, BoundaryPulse::zeroed());
        scrub_slot_in_place(&mut self.decision.lane, LaneSelection::empty());
        self.decision.junctions = JunctionResolution::empty();
        let _ = core::hint::black_box(&mut self.decision.junctions);
        scrub_slot_in_place(&mut self.decision.turn_taint_vetoed, false);
        scrub_slot_in_place(&mut self.decision.early_nominal_return, false);
        scrub_slot_in_place(&mut self.decision.emitted_residual_q7, 0);
        scrub_slot_in_place(&mut self.decision.budget_remaining, 0);
        scrub_slot_in_place(&mut self.macro_spread_q7, 0);
        scrub_slot_in_place(&mut self.absence_ticks, 0);
        scrub_slot_in_place(&mut self.timeless_links_consulted, 0);
        scrub_slot_in_place(&mut self.trace_deposited, false);
    }
}

/// Reusable staging buffer holding every speculative mutation for one turn or one width-4 `Shadow`
/// branch.
///
/// Stack-only on single-space nominal turns (`inline_space` populated, `extra_spaces` empty, all
/// `InlineList`s unspilled -> strictly `0 B` heap allocation). Multi-space unfolds spill
/// additional staged space states into `extra_spaces` inside the owning zone's arena.
pub(crate) struct StagedTurnDelta {
    pub(crate) lifecycle: TxLifecycleState,
    pub(crate) precondition: CasPrecondition,
    pub(crate) is_confined: bool,
    pub(crate) staged_clock: MonotonicWallClock,
    pub(crate) physical_sec_epoch: u32,
    pub(crate) turn_macro_epoch: LogicalEpoch,
    pub(crate) staged_budget: StepBudget,
    pub(crate) sim_public_lru_clock: u64,
    pub(crate) sim_confined_lru_clock: u64,
    pub(crate) dormant_skipped: usize,
    pub(crate) eviction_count: usize,
    /// Inline slot 0 avoids any heap `Vec<StagedSpaceEntry>` allocation on nominal 1-space turns.
    pub(crate) inline_space: Option<StagedSpaceEntry>,
    pub(crate) extra_spaces: Vec<StagedSpaceEntry>,
    /// Inline slot 0 avoids any heap `Vec<StagedEviction>` allocation on 1-eviction turns.
    pub(crate) inline_eviction: Option<StagedEviction>,
    pub(crate) extra_evictions: Vec<StagedEviction>,
    pub(crate) staged_activations: InlineList<StagedActivation, STEP_OUTCOME_INLINE_CAP>,
    pub(crate) staged_pulses: InlineList<StagedPulseUpdate, STEP_OUTCOME_INLINE_CAP>,
    pub(crate) staged_headers: InlineList<StagedHeaderUpdate, STEP_OUTCOME_INLINE_CAP>,
    pub(crate) pending_telemetry: InlineList<PendingTelemetryUpdate, STEP_OUTCOME_INLINE_CAP>,
    pub(crate) unfolded: InlineList<UnfoldedChildOutcome, STEP_OUTCOME_INLINE_CAP>,
    pub(crate) evicted_spaces: InlineList<SpaceId, STEP_OUTCOME_INLINE_CAP>,
    pub(crate) evicted_slots: InlineList<ExecutorSlotId, STEP_OUTCOME_INLINE_CAP>,
    pub(crate) activated_slots: InlineList<ExecutorSlotId, STEP_OUTCOME_INLINE_CAP>,
    pub(crate) protected_spaces: InlineList<SpaceId, STEP_OUTCOME_INLINE_CAP>,
    pub(crate) uncommitted_spaces: InlineList<SpaceId, STEP_OUTCOME_INLINE_CAP>,
    pub(crate) pending_parent_epochs: InlineList<(SpaceId, LogicalEpoch), STEP_OUTCOME_INLINE_CAP>,
    pub(crate) staged_ingress: IngressSkeletonEntry,
    pub(crate) focus_exec: Option<SingleSpaceExec>,
}

pub(crate) struct ReservedTurnInit {
    pub(crate) precondition: CasPrecondition,
    pub(crate) is_confined: bool,
    pub(crate) staged_clock: MonotonicWallClock,
    pub(crate) physical_sec_epoch: u32,
    pub(crate) turn_macro_epoch: LogicalEpoch,
    pub(crate) staged_budget: StepBudget,
    pub(crate) sim_public_lru_clock: u64,
    pub(crate) sim_confined_lru_clock: u64,
    pub(crate) staged_ingress: IngressSkeletonEntry,
}

impl StagedTurnDelta {
    /// Creates a stack-empty delta with zero heap allocations (`0 B` heap).
    #[must_use]
    pub(crate) fn empty_stack() -> Self {
        Self {
            lifecycle: TxLifecycleState::Disabled,
            precondition: CasPrecondition {
                public_base_crc32: 0,
                macro_epoch: LogicalEpoch::ZERO,
                broadcast_locked: false,
                focus_space_epoch: LogicalEpoch::ZERO,
            },
            is_confined: false,
            staged_clock: MonotonicWallClock::new(crate::clock::WallClockSec::new(0)),
            physical_sec_epoch: 0,
            turn_macro_epoch: LogicalEpoch::ZERO,
            staged_budget: StepBudget::new(0),
            sim_public_lru_clock: 0,
            sim_confined_lru_clock: 0,
            dormant_skipped: 0,
            eviction_count: 0,
            inline_space: None,
            extra_spaces: Vec::new(),
            inline_eviction: None,
            extra_evictions: Vec::new(),
            staged_activations: InlineList::with_fill(StagedActivation::zeroed()),
            staged_pulses: InlineList::with_fill(StagedPulseUpdate::zeroed()),
            staged_headers: InlineList::with_fill(StagedHeaderUpdate::zeroed()),
            pending_telemetry: InlineList::with_fill(PendingTelemetryUpdate::zeroed()),
            unfolded: InlineList::with_fill(UnfoldedChildOutcome::zeroed()),
            evicted_spaces: InlineList::with_fill(SpaceId(0)),
            evicted_slots: InlineList::with_fill(ExecutorSlotId(0)),
            activated_slots: InlineList::with_fill(ExecutorSlotId(0)),
            protected_spaces: InlineList::with_fill(SpaceId(0)),
            uncommitted_spaces: InlineList::with_fill(SpaceId(0)),
            pending_parent_epochs: InlineList::with_fill((SpaceId(0), LogicalEpoch::ZERO)),
            staged_ingress: IngressSkeletonEntry::empty(),
            focus_exec: None,
        }
    }

    /// Re-initializes this delta into [`TxLifecycleState::Reserved`] without reallocating buffers.
    pub(crate) fn begin_reserved(&mut self, init: ReservedTurnInit) {
        self.clear_fast();
        self.lifecycle = TxLifecycleState::Reserved;
        self.precondition = init.precondition;
        self.is_confined = init.is_confined;
        self.staged_clock = init.staged_clock;
        self.physical_sec_epoch = init.physical_sec_epoch;
        self.turn_macro_epoch = init.turn_macro_epoch;
        self.staged_budget = init.staged_budget;
        self.sim_public_lru_clock = init.sim_public_lru_clock;
        self.sim_confined_lru_clock = init.sim_confined_lru_clock;
        self.staged_ingress = init.staged_ingress;
    }

    pub(crate) fn clear_fast(&mut self) {
        self.lifecycle = TxLifecycleState::Disabled;
        self.dormant_skipped = 0;
        self.eviction_count = 0;
        self.inline_space = None;
        self.extra_spaces.clear();
        self.inline_eviction = None;
        self.extra_evictions.clear();
        self.staged_activations.clear();
        self.staged_pulses.clear();
        self.staged_headers.clear();
        self.pending_telemetry.clear();
        self.unfolded.clear();
        self.evicted_spaces.clear();
        self.evicted_slots.clear();
        self.activated_slots.clear();
        self.protected_spaces.clear();
        self.uncommitted_spaces.clear();
        self.pending_parent_epochs.clear();
        self.staged_ingress = IngressSkeletonEntry::empty();
        self.focus_exec = None;
    }

    /// Deterministically zeroes every staged state, pulse, header, telemetry update, and spare
    /// buffer capacity. When `release_heap` is `true`, shrinks all internal `Vec`s to `0` capacity.
    pub(crate) fn zero_scrub(&mut self, release_heap: bool) {
        scrub_slot_in_place(&mut self.lifecycle, TxLifecycleState::Disabled);
        scrub_slot_in_place(
            &mut self.precondition,
            CasPrecondition {
                public_base_crc32: 0,
                macro_epoch: LogicalEpoch::ZERO,
                broadcast_locked: false,
                focus_space_epoch: LogicalEpoch::ZERO,
            },
        );
        scrub_slot_in_place(&mut self.is_confined, false);
        scrub_slot_in_place(
            &mut self.staged_clock,
            MonotonicWallClock::new(crate::clock::WallClockSec::new(0)),
        );
        scrub_slot_in_place(&mut self.physical_sec_epoch, 0);
        scrub_slot_in_place(&mut self.turn_macro_epoch, LogicalEpoch::ZERO);
        scrub_slot_in_place(&mut self.staged_budget, StepBudget::new(0));
        scrub_slot_in_place(&mut self.sim_public_lru_clock, 0);
        scrub_slot_in_place(&mut self.sim_confined_lru_clock, 0);
        scrub_slot_in_place(&mut self.dormant_skipped, 0);
        scrub_slot_in_place(&mut self.eviction_count, 0);
        if let Some(ref mut exec) = self.focus_exec {
            exec.zero_scrub();
        }
        self.focus_exec = None;
        let _ = core::hint::black_box(&mut self.focus_exec);
        if let Some(ref mut sp) = self.inline_space {
            sp.zero_scrub();
        }
        self.inline_space = None;
        let _ = core::hint::black_box(&mut self.inline_space);
        for sp in &mut self.extra_spaces {
            sp.zero_scrub();
        }
        if self.extra_spaces.capacity() > self.extra_spaces.len()
            && let Some(zeroed_bounds) = liminika_core::BoundBank::new(
                [liminika_kernel::PhysicalBoundSpec::new(1, 0, 1, 1, 1);
                    liminika_codec::RUNTIME_BOUND_AXES],
                [0; liminika_codec::RUNTIME_BOUND_AXES],
            )
        {
            let zero_entry = StagedSpaceEntry {
                space_id: SpaceId(0),
                partition: ResidencyPartition::Public,
                state: DormantSpaceState {
                    meta: crate::state_store::SpaceStateMeta {
                        schema_version: 0,
                        logical_epoch_id: LogicalEpoch::ZERO,
                        last_active_unix_sec: crate::clock::WallClockSec::new(0),
                        decay_unit_sec: crate::clock::DecayUnitSec::DISABLED,
                        topology_crc32: 0,
                        phase_window_bits: 0,
                        origin_flags: 0,
                        last_seen_parent_epochs: [LogicalEpoch::ZERO;
                            liminika_codec::MAX_LAYER_PARENTS],
                        bound_axis_count: 0,
                        last_pulse: BoundaryPulse::zeroed(),
                    },
                    kernel_state: liminika_kernel::KernelState::default(),
                    trace_bank: liminika_core::TraceBank::empty(),
                    bound_bank: zeroed_bounds,
                },
                lru_tick: 0,
                was_resident_before_turn: false,
                evicted_mid_turn: false,
                executed_in_turn: false,
            };
            let cap = self.extra_spaces.capacity();
            self.extra_spaces.resize(cap, zero_entry);
            for sp in &mut self.extra_spaces {
                sp.zero_scrub();
            }
        }
        self.extra_spaces.clear();
        if release_heap {
            self.extra_spaces.shrink_to_fit();
        }
        if let Some(ref mut ev) = self.inline_eviction {
            ev.zero_scrub();
        }
        self.inline_eviction = None;
        let _ = core::hint::black_box(&mut self.inline_eviction);
        for ev in &mut self.extra_evictions {
            ev.zero_scrub();
        }
        if self.extra_evictions.capacity() > self.extra_evictions.len() {
            let cap = self.extra_evictions.capacity();
            self.extra_evictions.resize(
                cap,
                StagedEviction {
                    victim_id: SpaceId(0),
                    partition: ResidencyPartition::Public,
                    exec_slot: None,
                    flush_prior_committed: false,
                    uncommitted_state: None,
                },
            );
            for ev in &mut self.extra_evictions {
                ev.zero_scrub();
            }
        }
        self.extra_evictions.clear();
        if release_heap {
            self.extra_evictions.shrink_to_fit();
        }
        self.staged_activations
            .zero_scrub_with(StagedActivation::zeroed(), release_heap);
        self.staged_pulses
            .zero_scrub_with(StagedPulseUpdate::zeroed(), release_heap);
        self.staged_headers
            .zero_scrub_with(StagedHeaderUpdate::zeroed(), release_heap);
        self.pending_telemetry
            .zero_scrub_with(PendingTelemetryUpdate::zeroed(), release_heap);
        self.unfolded
            .zero_scrub_with(UnfoldedChildOutcome::zeroed(), release_heap);
        self.evicted_spaces
            .zero_scrub_with(SpaceId(0), release_heap);
        self.evicted_slots
            .zero_scrub_with(ExecutorSlotId(0), release_heap);
        self.activated_slots
            .zero_scrub_with(ExecutorSlotId(0), release_heap);
        self.protected_spaces
            .zero_scrub_with(SpaceId(0), release_heap);
        self.uncommitted_spaces
            .zero_scrub_with(SpaceId(0), release_heap);
        self.pending_parent_epochs
            .zero_scrub_with((SpaceId(0), LogicalEpoch::ZERO), release_heap);
        scrub_slot_in_place(&mut self.staged_ingress, IngressSkeletonEntry::empty());
    }

    pub(crate) fn push_space(&mut self, entry: StagedSpaceEntry) -> usize {
        if self.inline_space.is_none() && self.extra_spaces.is_empty() {
            self.inline_space = Some(entry);
            0
        } else {
            self.extra_spaces.push(entry);
            self.extra_spaces.len()
        }
    }

    pub(crate) fn space_count(&self) -> usize {
        usize::from(self.inline_space.is_some()) + self.extra_spaces.len()
    }

    pub(crate) fn space_at(&self, idx: usize) -> Option<&StagedSpaceEntry> {
        if idx == 0 {
            self.inline_space.as_ref()
        } else {
            self.extra_spaces.get(idx - 1)
        }
    }

    pub(crate) fn space_at_mut(&mut self, idx: usize) -> Option<&mut StagedSpaceEntry> {
        if idx == 0 {
            self.inline_space.as_mut()
        } else {
            self.extra_spaces.get_mut(idx - 1)
        }
    }

    pub(crate) fn find_active_staged_space(&self, id: SpaceId) -> Option<usize> {
        for idx in (0..self.space_count()).rev() {
            if let Some(sp) = self.space_at(idx)
                && sp.space_id == id
                && !sp.evicted_mid_turn
            {
                return Some(idx);
            }
        }
        None
    }

    pub(crate) fn push_eviction(&mut self, ev: StagedEviction) {
        if self.inline_eviction.is_none() && self.extra_evictions.is_empty() {
            self.inline_eviction = Some(ev);
        } else {
            self.extra_evictions.push(ev);
        }
    }

    pub(crate) fn eviction_count_entries(&self) -> usize {
        usize::from(self.inline_eviction.is_some()) + self.extra_evictions.len()
    }

    pub(crate) fn eviction_at(&self, idx: usize) -> Option<&StagedEviction> {
        if idx == 0 {
            self.inline_eviction.as_ref()
        } else {
            self.extra_evictions.get(idx - 1)
        }
    }

    pub(crate) fn lookup_staged_pulse(&self, id: SpaceId) -> Option<BoundaryPulse> {
        for upd in self.staged_pulses.as_slice().iter().rev() {
            if upd.space_id == id {
                return Some(upd.pulse);
            }
        }
        None
    }

    pub(crate) fn lookup_staged_header(&self, id: SpaceId) -> Option<StagedHeaderUpdate> {
        for upd in self.staged_headers.as_slice().iter().rev() {
            if upd.space_id == id {
                return Some(*upd);
            }
        }
        None
    }

    pub(crate) fn upsert_staged_header(
        &mut self,
        space_id: SpaceId,
        header: SpaceEpochHeader,
        last_active_macro_epoch: LogicalEpoch,
    ) {
        for upd in self.staged_headers.as_mut_slice().iter_mut().rev() {
            if upd.space_id == space_id {
                upd.header = header;
                upd.last_active_macro_epoch = last_active_macro_epoch;
                return;
            }
        }
        self.staged_headers.push(StagedHeaderUpdate {
            space_id,
            header,
            last_active_macro_epoch,
        });
    }
}

impl Drop for StagedTurnDelta {
    fn drop(&mut self) {
        if self.is_confined {
            self.zero_scrub(true);
        }
    }
}

/// Heap-allocates a single empty [`StagedTurnDelta`] in a non-inlined frame so arena construction
/// never stages `4 x StagedTurnDelta` (`~15 KiB`) on debug or WASM stacks.
#[inline(never)]
#[must_use]
fn alloc_boxed_delta() -> Box<StagedTurnDelta> {
    Box::new(StagedTurnDelta::empty_stack())
}

/// Reusable 4-slot public-zone speculative arena owned by [`crate::Runtime`].
///
/// Strictly isolated from [`ConfinedShadowArena`]: public turns and `step_shadow_public` touch
/// only this arena and never allocate inside or read from the confined arena. All four boxed slots
/// are pre-allocated once at construction and moved in/out by 8-byte pointer (`0 B` heap alloc and
/// `0` struct `memcpy` per turn).
pub(crate) struct PublicShadowArena {
    slots: [Option<Box<StagedTurnDelta>>; SHADOW_MAX_BRANCHES],
}

const _: () = assert!(
    core::mem::size_of::<PublicShadowArena>()
        <= SHADOW_MAX_BRANCHES * core::mem::size_of::<usize>()
);

impl PublicShadowArena {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            slots: [
                Some(alloc_boxed_delta()),
                Some(alloc_boxed_delta()),
                Some(alloc_boxed_delta()),
                Some(alloc_boxed_delta()),
            ],
        }
    }

    #[inline(always)]
    pub(crate) fn slot_mut(&mut self, index: usize) -> &mut StagedTurnDelta {
        self.slots[index]
            .get_or_insert_with(alloc_boxed_delta)
            .as_mut()
    }

    /// Moves the pre-allocated slot pointer out without allocating or copying (`8 B` pointer move).
    #[inline(always)]
    pub(crate) fn take_slot(&mut self, index: usize) -> Box<StagedTurnDelta> {
        self.slots[index].take().unwrap_or_else(alloc_boxed_delta)
    }

    /// Restores a previously taken slot pointer back into `index` (`0` alloc, `0` copy).
    #[inline(always)]
    pub(crate) fn restore_slot(&mut self, index: usize, slot: Box<StagedTurnDelta>) {
        self.slots[index] = Some(slot);
    }

    pub(crate) fn clear_all(&mut self) {
        for slot in self.slots.iter_mut().flatten() {
            slot.clear_fast();
        }
    }
}

/// Strictly isolated, move-only, drop-scrubbing 4-slot confined-zone speculative arena owned by
/// [`crate::Runtime`] (governed by `EA-04` [`crate::confinement`] zero-residue policy).
///
/// Scrubs all active elements and spare capacities after every confined turn (`Active` or
/// `Disabled`), upon irreversible [`crate::Runtime::lock_broadcast_profile`], and on [`Drop`].
/// Pre-allocates all four boxed slots once at construction (`0 B` alloc / `0` struct `memcpy` per
/// turn).
pub(crate) struct ConfinedShadowArena {
    slots: [Option<Box<StagedTurnDelta>>; SHADOW_MAX_BRANCHES],
}

const _: () = assert!(
    core::mem::size_of::<ConfinedShadowArena>()
        <= SHADOW_MAX_BRANCHES * core::mem::size_of::<usize>()
);

impl ConfinedShadowArena {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            slots: [
                Some(alloc_boxed_delta()),
                Some(alloc_boxed_delta()),
                Some(alloc_boxed_delta()),
                Some(alloc_boxed_delta()),
            ],
        }
    }

    #[inline(always)]
    pub(crate) fn slot_mut(&mut self, index: usize) -> &mut StagedTurnDelta {
        self.slots[index]
            .get_or_insert_with(alloc_boxed_delta)
            .as_mut()
    }

    /// Moves the pre-allocated confined slot pointer out without allocating or copying (`8 B`).
    #[inline(always)]
    pub(crate) fn take_slot(&mut self, index: usize) -> Box<StagedTurnDelta> {
        self.slots[index].take().unwrap_or_else(alloc_boxed_delta)
    }

    /// Restores a previously taken confined slot pointer back into `index` (`0` alloc, `0` copy).
    #[inline(always)]
    pub(crate) fn restore_slot(&mut self, index: usize, slot: Box<StagedTurnDelta>) {
        self.slots[index] = Some(slot);
    }

    /// Zero-scrubs all four speculative branch slots and releases all backing heap capacities to
    /// `0` (invoked on [`crate::Runtime::lock_broadcast_profile`] and [`Drop`]).
    pub(crate) fn zero_scrub(&mut self) {
        for slot in self.slots.iter_mut().flatten() {
            slot.zero_scrub(true);
        }
    }

    /// Returns total backing heap slot capacity currently retained across all 4 confined slots
    /// (verified `== 0` after `BroadcastProfile` lockout).
    #[cfg(test)]
    pub(crate) fn retained_heap_capacity(&self) -> usize {
        self.slots
            .iter()
            .flatten()
            .map(|s| s.extra_spaces.capacity() + s.extra_evictions.capacity())
            .sum()
    }
}

impl fmt::Debug for ConfinedShadowArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedShadowArena([REDACTED])")
    }
}

impl Drop for ConfinedShadowArena {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tx_lifecycle_transitions_are_strictly_monotonic_and_confined_arena_scrubs_capacity() {
        let mut s_active = TxLifecycleState::Reserved;
        assert!(s_active.mark_active());
        assert_eq!(s_active, TxLifecycleState::Active);
        assert!(!s_active.mark_disabled());
        assert!(!s_active.mark_active());

        let mut s_disabled = TxLifecycleState::Reserved;
        assert!(s_disabled.mark_disabled());
        assert_eq!(s_disabled, TxLifecycleState::Disabled);
        assert!(!s_disabled.mark_active());
        assert!(!s_disabled.mark_disabled());

        let mut arena = ConfinedShadowArena::new();
        assert_eq!(format!("{arena:?}"), "ConfinedShadowArena([REDACTED])");
        arena.slot_mut(0).extra_evictions.push(StagedEviction {
            victim_id: SpaceId(7),
            partition: ResidencyPartition::Confined,
            exec_slot: Some(ExecutorSlotId(3)),
            flush_prior_committed: false,
            uncommitted_state: None,
        });
        assert!(arena.retained_heap_capacity() >= 1);
        arena.zero_scrub();
        assert_eq!(arena.retained_heap_capacity(), 0);
    }
}
