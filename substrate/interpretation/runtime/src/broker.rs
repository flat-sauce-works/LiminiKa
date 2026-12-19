// name: substrate/interpretation/runtime/src/broker.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic telemetry-driven pressure gradient and single-broker contention arbiter
//! ([`ResourceBroker`], [`BrokerClient`], [`BrokerPolicy`], [`OffloadTier`],
//! [`BrokerRecencyView`], [`AxisTelemetrySnapshot`]).
//!
//! Strictly domain-agnostic and hardware-name-free (`liminika-runtime` only, no weight parameters):
//! - Observes anonymous `BoundBank`-compatible resource axes (`0..8`, `headroom_q7` in `0..=128`).
//! - Arbitrates multiple competing domains through a **single broker** to prevent synchronized
//!   oscillation or collateral eviction across disjoint resource axes (`axis_mask: u8`).
//! - Evicts elastic capacity **one slot at a time** strictly in `max Delta t` order (oldest
//!   [`crate::ObserverIndex::main_elapsed`], unfocused before focused), stopping immediately when
//!   headroom recovers.
//! - Enforces a unidirectional offload DAG (`Tier0 -> Tier1 -> Tier2`) gated by **two-axis
//!   hysteresis** (pressure width deadband x consecutive [`HoldTicks`] duration).
//! - Under sustained exogenous load exceeding combined accuracy floors, transitions the stalest
//!   unfocused domain cleanly into dormant suspension (`Tier2`) so the focused domain preserves
//!   its 100% accuracy floor.

use std::fmt;
use std::mem::size_of;

use liminika_core::BoundBank;
use liminika_liminal::{BOUND_BANK_MAX_AXES, LogicalEpoch, Q7_UNIT};

use crate::clock::HoldTicks;
use crate::observer_index::ObserverIndex;
use crate::topology_graph::SpaceId;

/// Maximum anonymous telemetry axes arbitrated by [`ResourceBroker`] (`BOUND_BANK_MAX_AXES = 8`).
pub const MAX_BROKER_AXES: usize = BOUND_BANK_MAX_AXES;

/// Validated anonymous resource axis identifier (`0..8`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AxisId(u8);

impl AxisId {
    /// Constructs a validated [`AxisId`] when `id < MAX_BROKER_AXES` (`8`).
    #[inline(always)]
    #[must_use]
    pub const fn new(id: u8) -> Option<Self> {
        if (id as usize) < MAX_BROKER_AXES {
            Some(Self(id))
        } else {
            None
        }
    }

    /// Returns the raw zero-based axis index (`0..8`).
    #[inline(always)]
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns the one-hot 8-bit mask for this axis.
    #[inline(always)]
    #[must_use]
    pub const fn bit(self) -> u8 {
        1u8 << self.0
    }
}

/// Unique identifier for a domain registered with [`ResourceBroker`].
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClientId(pub u32);

/// Unidirectional three-tier offload DAG (`Tier0` narrow upstream -> `Tier1` middle -> `Tier2`
/// wide downstream / dormant).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum OffloadTier {
    /// Narrow upstream tier (highest locality, tightest capacity).
    #[default]
    Tier0 = 0,
    /// Intermediate elastic backing tier.
    Tier1 = 1,
    /// Wide downstream dormant tier (full domain suspension).
    Tier2 = 2,
}

impl OffloadTier {
    /// Advances one step downstream along the unidirectional offload DAG (`Tier0 -> Tier1 -> Tier2`).
    #[inline(always)]
    #[must_use]
    pub const fn offload_next(self) -> Self {
        match self {
            Self::Tier0 => Self::Tier1,
            Self::Tier1 | Self::Tier2 => Self::Tier2,
        }
    }

    /// Returns `true` when `next` is a valid monotonic downstream offload transition (`next >= self`).
    #[inline(always)]
    #[must_use]
    pub const fn can_offload_to(self, next: Self) -> bool {
        (next as u8) >= (self as u8)
    }
}

/// Single-tick anonymous axis telemetry snapshot compatible with `Lv.2` [`BoundBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxisReading {
    /// Anonymous axis identifier (`0..8`).
    pub axis: AxisId,
    /// Remaining capacity headroom in Q0.7 (`0..=128`; `128` = full headroom, `0` = exhausted).
    pub headroom_q7: u8,
    /// `true` when the axis has breached its upper ceiling or latched a fault.
    pub ceiling_or_fault: bool,
}

impl AxisReading {
    /// Constructs a reading from raw Q0.7 headroom and ceiling-breach/fault state.
    #[inline(always)]
    #[must_use]
    pub const fn new(axis: AxisId, headroom_q7: u8, ceiling_or_fault: bool) -> Self {
        let clamped = if headroom_q7 > Q7_UNIT {
            Q7_UNIT
        } else {
            headroom_q7
        };
        Self {
            axis,
            headroom_q7: clamped,
            ceiling_or_fault,
        }
    }

    /// Extracts an [`AxisReading`] directly from axis `axis` of a `Lv.2` [`BoundBank`].
    #[inline]
    #[must_use]
    pub const fn from_bound_bank<const N: usize>(
        bank: &BoundBank<N>,
        axis: AxisId,
    ) -> Option<Self> {
        let Some(bound) = bank.axis(axis.index()) else {
            return None;
        };
        Some(Self::new(
            axis,
            bound.headroom_q7,
            bound.is_ceiling_or_fault(),
        ))
    }
}

/// Result returned by [`BrokerClient::reclaim_one`] upon a single-slot elastic reclamation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReclaimResult {
    /// Reclaimed exactly one elastic slot on the requested axis without crossing accuracy floor.
    Freed,
    /// No elastic slots remain; domain is already at its 100% accuracy floor on this axis.
    AlreadyAtFloor,
    /// Domain is unable to sustain operation on this axis and must enter dormant suspension (`Tier2`).
    MustSuspend,
}

/// Scoped read-only recency projection supplied by [`ResourceBroker`] during arbitration callbacks
/// so [`BrokerClient::reclaim_one`] can order internal elastic evictions by `max Delta t` without
/// retaining a long-lived `&ObserverIndex` borrow that conflicts with `&mut Runtime`.
///
/// Custom [`fmt::Debug`] emits only summary metadata (`now`, `space_count`) so formatting never
/// dumps raw [`ObserverIndex`] headers, confined bitmaps, or warm-pool internals.
#[derive(Clone, Copy)]
pub struct BrokerRecencyView<'a> {
    observer_index: &'a ObserverIndex,
    now: LogicalEpoch,
}

impl fmt::Debug for BrokerRecencyView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BrokerRecencyView {{ now: {:?}, space_count: {} }}",
            self.now,
            self.observer_index.space_count()
        )
    }
}

impl<'a> BrokerRecencyView<'a> {
    /// Creates a recency view pinned to `observer_index` at logical epoch `now`.
    #[inline(always)]
    #[must_use]
    pub const fn new(observer_index: &'a ObserverIndex, now: LogicalEpoch) -> Self {
        Self {
            observer_index,
            now,
        }
    }

    /// Returns the elapsed logical macro epochs (`Delta t`) since `space_id` was last active.
    #[inline(always)]
    #[must_use]
    pub fn main_elapsed(&self, space_id: SpaceId) -> u32 {
        self.observer_index.main_elapsed(space_id, self.now)
    }

    /// Returns the current logical macro epoch for this arbitration tick.
    #[inline(always)]
    #[must_use]
    pub const fn now_epoch(&self) -> LogicalEpoch {
        self.now
    }
}

/// Domain-agnostic participant arbitrated by [`ResourceBroker`].
pub trait BrokerClient {
    /// Stable identifier for deterministic tie-breaking and reporting.
    fn client_id(&self) -> ClientId;

    /// Bound [`SpaceId`] whose recency (`local_epoch`) is queried in [`ObserverIndex`].
    fn space_id(&self) -> SpaceId;

    /// Bitmask of anonymous axes (`0..8`) consumed by this domain (`AxisId::bit()`).
    fn axis_mask(&self) -> u8;

    /// Current tier along the unidirectional offload DAG (`Tier0..=Tier2`).
    fn current_tier(&self) -> OffloadTier;

    /// `true` when this domain holds active user/foreground focus (accuracy floor protected).
    fn is_focused(&self) -> bool;

    /// `true` when this domain is already dormant (`Tier2` suspended).
    fn is_suspended(&self) -> bool;

    /// Attempts to free one elastic slot on `axis` without degrading below accuracy floor.
    ///
    /// Receives a scoped [`BrokerRecencyView`] so multi-slot adapters can evict their stalest
    /// unfocused slot (`max Delta t`) without borrowing `&ObserverIndex` across
    /// `Runtime::arbitrate_resources`.
    fn reclaim_one(&mut self, axis: AxisId, recency: BrokerRecencyView<'_>) -> ReclaimResult;

    /// Transitions an unfocused domain into dormant suspension (`Tier2`), releasing upstream floor
    /// capacity for the focused domain. Returns `true` if the domain entered suspension.
    fn suspend_client(&mut self) -> bool;

    /// Restores at most one slot (or resumes from suspension) on `axis` during sustained nominal
    /// load. Returns `true` if a restoration step occurred.
    fn restore_one(&mut self, axis: AxisId) -> bool;
}

/// Externally injected two-axis hysteresis policy (pressure width deadband x [`HoldTicks`] hold).
///
/// Intentionally defines zero weight coefficients between domains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrokerPolicy {
    /// Axis enters pressure when `headroom_q7 <= pressure_enter_headroom_q7` or `ceiling_or_fault`.
    pub pressure_enter_headroom_q7: u8,
    /// Axis exits pressure only when `headroom_q7 >= pressure_exit_headroom_q7` and no breach/fault.
    pub pressure_exit_headroom_q7: u8,
    /// Consecutive pressure ticks required before fast elastic single-slot eviction fires.
    pub evict_hold: HoldTicks,
    /// Consecutive pressure ticks required before heavy unfocused-domain suspension fires.
    pub suspend_hold: HoldTicks,
    /// Consecutive nominal ticks required before gradual single-slot restoration fires.
    pub restore_hold: HoldTicks,
}

impl BrokerPolicy {
    /// Validates hysteresis deadband (`enter <= exit <= Q7_UNIT`) and duration monotonicity
    /// (`1 <= evict_hold <= suspend_hold`, `restore_hold >= 1`) fail-closed.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.pressure_enter_headroom_q7 <= self.pressure_exit_headroom_q7
            && self.pressure_exit_headroom_q7 <= Q7_UNIT
            && self.evict_hold.raw() >= 1
            && self.suspend_hold.raw() >= self.evict_hold.raw()
            && self.restore_hold.raw() >= 1
    }
}

/// Maximum domain count handled strictly on the stack inside [`ResourceBroker::arbitrate_tick`]
/// (`0` working heap allocations for `domains.len() <= 64`; larger slices fall back transparently).
const INLINE_BROKER_CLIENT_CAP: usize = 64;

/// Arbitration phase that emitted a [`BrokerAction`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BrokerActionPhase {
    /// Phase 1: reclaimed one elastic slot from an unfocused domain.
    UnfocusedElastic = 1,
    /// Phase 2a: suspended an unfocused `MustSuspend` domain (`Tier2`).
    UnfocusedMustSuspend = 2,
    /// Phase 2b: suspended an unfocused domain after `suspend_hold` was reached.
    UnfocusedSuspendHold = 3,
    /// Phase 3: reclaimed one elastic slot from the focused domain after unfocused suspension.
    FocusedElastic = 4,
    /// Phase 4: protected the focused domain's 100% accuracy floor with no unfocused domains left.
    FocusedFloorProtected = 5,
    /// Nominal phase: restored one slot (or resumed a dormant domain) after `restore_hold` was
    /// reached.
    NominalRestore = 6,
}

/// Compact 12-byte (`#[repr(C)]`, zero implicit padding, `Copy` POD) causal provenance attached to
/// every [`BrokerAction`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BrokerActionReason {
    /// Triggering anonymous physical axis identifier (`0..8`).
    pub axis: AxisId,
    /// Observed Q0.7 headroom on `axis` at arbitration time (`0..=128`).
    pub headroom_q7: u8,
    /// `1` when `axis` reported a ceiling breach or external fault (`ceiling_or_fault`), else `0`.
    pub ceiling_or_fault: u8,
    /// Arbitration phase that emitted the action.
    pub phase: BrokerActionPhase,
    /// Consecutive pressure hold ticks on `axis` (`0` on nominal restoration).
    pub pressure_hold: HoldTicks,
    /// Consecutive nominal hold ticks reached before window reset (`0` on pressure actions).
    pub nominal_hold: HoldTicks,
}

impl BrokerActionReason {
    /// Returns `true` when the triggering axis reported a ceiling breach or fault.
    #[inline(always)]
    #[must_use]
    pub const fn is_ceiling_or_fault(self) -> bool {
        self.ceiling_or_fault != 0
    }
}

/// Concrete arbitration action emitted by [`ResourceBroker::arbitrate_tick`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrokerAction {
    /// Reclaimed one elastic slot from `client_id` on `axis` (oldest `Delta t` first).
    EvictedElasticSlot {
        /// Contended anonymous axis.
        axis: AxisId,
        /// Target domain that freed one elastic slot.
        client_id: ClientId,
        /// Causal provenance for this reclamation.
        reason: BrokerActionReason,
    },
    /// Suspended an unfocused domain (`Tier2`) after sustained floor-overflow pressure.
    SuspendClient {
        /// Contended anonymous axis.
        axis: AxisId,
        /// Unfocused domain transitioned to dormant suspension.
        client_id: ClientId,
        /// Causal provenance for this suspension transition.
        reason: BrokerActionReason,
    },
    /// All unfocused domains on `axis` are already dormant while the focused domain sits at its
    /// accuracy floor; caller must relax external capacity rather than degrading accuracy.
    FocusedFloorProtected {
        /// Contended anonymous axis.
        axis: AxisId,
        /// Protected focused domain identifier.
        client_id: ClientId,
        /// Causal provenance for this floor protection alert.
        reason: BrokerActionReason,
    },
    /// Restored one slot (or resumed) for `client_id` on `axis` after sustained nominal hold.
    RestoredOneSlot {
        /// Recovered anonymous axis.
        axis: AxisId,
        /// Most-recent / focused domain restored by one step.
        client_id: ClientId,
        /// Causal provenance for this restoration step.
        reason: BrokerActionReason,
    },
}

impl BrokerAction {
    /// Returns the triggering anonymous [`AxisId`].
    #[inline(always)]
    #[must_use]
    pub const fn axis(self) -> AxisId {
        match self {
            Self::EvictedElasticSlot { axis, .. }
            | Self::SuspendClient { axis, .. }
            | Self::FocusedFloorProtected { axis, .. }
            | Self::RestoredOneSlot { axis, .. } => axis,
        }
    }

    /// Returns the target [`ClientId`].
    #[inline(always)]
    #[must_use]
    pub const fn client_id(self) -> ClientId {
        match self {
            Self::EvictedElasticSlot { client_id, .. }
            | Self::SuspendClient { client_id, .. }
            | Self::FocusedFloorProtected { client_id, .. }
            | Self::RestoredOneSlot { client_id, .. } => client_id,
        }
    }

    /// Returns the compact `Copy` [`BrokerActionReason`] causal provenance.
    #[inline(always)]
    #[must_use]
    pub const fn reason(self) -> BrokerActionReason {
        match self {
            Self::EvictedElasticSlot { reason, .. }
            | Self::SuspendClient { reason, .. }
            | Self::FocusedFloorProtected { reason, .. }
            | Self::RestoredOneSlot { reason, .. } => reason,
        }
    }
}

/// Per-axis two-axis hysteresis state maintained inside [`ResourceBroker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AxisHysteresisState {
    /// Whether this axis is currently latched inside the pressure band.
    pub under_pressure: bool,
    /// Consecutive ticks spent inside the pressure band.
    pub pressure_hold: HoldTicks,
    /// Consecutive ticks spent cleanly above the nominal exit band.
    pub nominal_hold: HoldTicks,
}

/// Compact per-axis physical headroom and hysteresis summary (`12 B`, `Copy` POD).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AxisTelemetryEntry {
    /// Last folded Q0.7 headroom (`0..=128`; `0` before first observation).
    pub headroom_q7: u8,
    /// `true` once this axis has received at least one [`AxisReading`] in `arbitrate_tick`.
    pub observed: bool,
    /// `true` when the latest folded reading reported a ceiling breach or external fault.
    pub ceiling_or_fault: bool,
    /// `true` when this axis is currently latched inside the pressure hysteresis band.
    pub under_pressure: bool,
    /// Consecutive ticks spent inside the pressure band.
    pub pressure_hold: HoldTicks,
    /// Consecutive ticks spent cleanly above the nominal exit band.
    pub nominal_hold: HoldTicks,
}

impl AxisTelemetryEntry {
    /// Returns a clean zeroed uninitialized-free entry (`observed == false`).
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            headroom_q7: 0,
            observed: false,
            ceiling_or_fault: false,
            under_pressure: false,
            pressure_hold: HoldTicks::ZERO,
            nominal_hold: HoldTicks::ZERO,
        }
    }
}

/// Fixed-size `Copy` POD summary of all `8` anonymous broker resource axes (`<= 104 B`), latched
/// in `O(1)` inside [`ResourceBroker::arbitrate_tick`].
///
/// Strictly domain-agnostic and space-identity-free: carries only shared anonymous physical axis
/// headroom and hysteresis counters, never space names, focus flags, or eviction identities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxisTelemetrySnapshot {
    /// Per-axis latched readings and hysteresis state (`8 x 12 B`).
    pub axes: [AxisTelemetryEntry; MAX_BROKER_AXES],
    /// Bitmask of axes observed at least once (`bit i` = `AxisId(i)`).
    pub observed_mask: u8,
    /// Bitmask of axes currently latched under pressure (`bit i` = `AxisId(i)`).
    pub pressured_mask: u8,
    /// Tightest observed axis across all observed axes (`None` before first tick).
    pub tightest_axis: Option<AxisId>,
    /// Q0.7 headroom of [`Self::tightest_axis`] (`0` when `observed_mask == 0`).
    pub tightest_headroom_q7: u8,
}

impl Default for AxisTelemetrySnapshot {
    #[inline(always)]
    fn default() -> Self {
        Self::empty()
    }
}

impl AxisTelemetrySnapshot {
    /// Returns a deterministic zeroed snapshot (`observed_mask == 0`, `tightest_axis == None`).
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            axes: [AxisTelemetryEntry::empty(); MAX_BROKER_AXES],
            observed_mask: 0,
            pressured_mask: 0,
            tightest_axis: None,
            tightest_headroom_q7: 0,
        }
    }

    /// Returns the latched [`AxisTelemetryEntry`] for `axis`.
    #[inline(always)]
    #[must_use]
    pub const fn entry(&self, axis: AxisId) -> AxisTelemetryEntry {
        self.axes[axis.index()]
    }

    /// Returns `true` if `axis` has been observed at least once.
    #[inline(always)]
    #[must_use]
    pub const fn is_observed(&self, axis: AxisId) -> bool {
        (self.observed_mask & axis.bit()) != 0
    }

    /// Returns `true` if `axis` is currently latched under pressure.
    #[inline(always)]
    #[must_use]
    pub const fn is_under_pressure(&self, axis: AxisId) -> bool {
        (self.pressured_mask & axis.bit()) != 0
    }

    /// Returns `true` when any axis in `axis_mask` is currently latched under pressure.
    #[inline(always)]
    #[must_use]
    pub const fn any_under_pressure_for_mask(&self, axis_mask: u8) -> bool {
        (self.pressured_mask & axis_mask) != 0
    }

    /// Returns the tightest observed [`AxisId`] among the axes selected by `axis_mask` in `O(1)`.
    ///
    /// Precedence (most urgent first):
    /// 1. `ceiling_or_fault == true` over `false`
    /// 2. `under_pressure == true` over `false`
    /// 3. Lower `headroom_q7` over higher `headroom_q7`
    /// 4. Lower [`AxisId`] index for deterministic tie-breaking.
    ///
    /// Returns `None` when no axis in `axis_mask` has been observed yet.
    #[must_use]
    pub const fn tightest_axis_for_mask(&self, axis_mask: u8) -> Option<AxisId> {
        let active = self.observed_mask & axis_mask;
        if active == 0 {
            return None;
        }
        let mut best_idx: usize = MAX_BROKER_AXES;
        let mut idx: usize = 0;
        while idx < MAX_BROKER_AXES {
            if ((active >> idx) & 1) != 0 {
                if best_idx == MAX_BROKER_AXES {
                    best_idx = idx;
                } else {
                    let cand = self.axes[idx];
                    let best = self.axes[best_idx];
                    if is_entry_tighter(cand, best) {
                        best_idx = idx;
                    }
                }
            }
            idx += 1;
        }
        if best_idx < MAX_BROKER_AXES {
            AxisId::new(best_idx as u8)
        } else {
            None
        }
    }

    /// Returns both the tightest observed [`AxisId`] and its [`AxisTelemetryEntry`] for
    /// `axis_mask` in `O(1)` (`None` when no masked axis has been observed yet).
    #[must_use]
    pub const fn tightest_entry_for_mask(
        &self,
        axis_mask: u8,
    ) -> Option<(AxisId, AxisTelemetryEntry)> {
        let Some(axis) = self.tightest_axis_for_mask(axis_mask) else {
            return None;
        };
        Some((axis, self.axes[axis.index()]))
    }

    /// Returns the minimum observed Q0.7 headroom across all observed axes in `axis_mask`
    /// (`None` when no masked axis has been observed yet).
    #[must_use]
    pub const fn min_headroom_q7_for_mask(&self, axis_mask: u8) -> Option<u8> {
        let active = self.observed_mask & axis_mask;
        if active == 0 {
            return None;
        }
        let mut min_hr = Q7_UNIT;
        let mut idx = 0usize;
        while idx < MAX_BROKER_AXES {
            if ((active >> idx) & 1) != 0 && self.axes[idx].headroom_q7 < min_hr {
                min_hr = self.axes[idx].headroom_q7;
            }
            idx += 1;
        }
        Some(min_hr)
    }

    #[inline(always)]
    const fn recompute_global_tightest(&mut self) {
        if let Some(axis) = self.tightest_axis_for_mask(u8::MAX) {
            self.tightest_axis = Some(axis);
            self.tightest_headroom_q7 = self.axes[axis.index()].headroom_q7;
        } else {
            self.tightest_axis = None;
            self.tightest_headroom_q7 = 0;
        }
    }
}

#[inline(always)]
const fn is_entry_tighter(cand: AxisTelemetryEntry, best: AxisTelemetryEntry) -> bool {
    if cand.ceiling_or_fault != best.ceiling_or_fault {
        return cand.ceiling_or_fault;
    }
    if cand.under_pressure != best.under_pressure {
        return cand.under_pressure;
    }
    cand.headroom_q7 < best.headroom_q7
}

const _: () = {
    assert!(size_of::<BrokerActionReason>() == 12);
    assert!(size_of::<AxisTelemetryEntry>() == 12);
    assert!(size_of::<AxisTelemetrySnapshot>() <= 104);
};

/// Summary returned by [`ResourceBroker::arbitrate_tick`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BrokerDecision {
    /// Ordered arbitration actions executed during this tick (at most one per axis).
    pub actions: Vec<BrokerAction>,
}

/// Single central contention arbiter coordinating arbitrary domain participants across up to `8`
/// anonymous resource axes with no numeric weight parameters.
#[derive(Debug, Clone)]
pub struct ResourceBroker {
    policy: BrokerPolicy,
    axis_states: [AxisHysteresisState; MAX_BROKER_AXES],
    telemetry_snapshot: AxisTelemetrySnapshot,
}

impl ResourceBroker {
    /// Constructs a validated [`ResourceBroker`], returning `None` fail-closed if `policy` fails
    /// hysteresis invariants.
    #[must_use]
    pub const fn new(policy: BrokerPolicy) -> Option<Self> {
        if !policy.is_valid() {
            return None;
        }
        Some(Self {
            policy,
            axis_states: [AxisHysteresisState {
                under_pressure: false,
                pressure_hold: HoldTicks::ZERO,
                nominal_hold: HoldTicks::ZERO,
            }; MAX_BROKER_AXES],
            telemetry_snapshot: AxisTelemetrySnapshot::empty(),
        })
    }

    /// Returns the active immutable [`BrokerPolicy`].
    #[inline(always)]
    #[must_use]
    pub const fn policy(&self) -> BrokerPolicy {
        self.policy
    }

    /// Borrows the live two-axis hysteresis state for `axis`.
    #[inline(always)]
    #[must_use]
    pub const fn axis_state(&self, axis: AxisId) -> AxisHysteresisState {
        self.axis_states[axis.index()]
    }

    /// Borrows the fixed-size `Copy` [`AxisTelemetrySnapshot`] latched on the most recent
    /// [`Self::arbitrate_tick`] (`observed_mask == 0`, `tightest_axis == None` prior to first
    /// tick).
    #[inline(always)]
    #[must_use]
    pub const fn telemetry_snapshot(&self) -> &AxisTelemetrySnapshot {
        &self.telemetry_snapshot
    }

    /// Executes one centralized arbitration tick over `readings`, consulting `observer_index` at
    /// `now` for deterministic `max Delta t` ordering across `domains`.
    ///
    /// Guarantees:
    /// - Duplicate readings for the same [`AxisId`] within one tick are conservatively folded
    ///   (`min(headroom_q7)` clamped to `Q7_UNIT`, logical OR of `ceiling_or_fault`) and processed in
    ///   canonical ascending axis order, keeping hysteresis counts and decisions invariant to
    ///   input ordering or repeated sensor reports.
    /// - Only domains whose `axis_mask` includes the contended axis are ever touched.
    /// - At most one elastic reclamation or suspension action executes per contended axis per tick.
    /// - Momentary spikes shorter than `evict_hold` produce zero evictions.
    /// - Focused domains never silently degrade below their accuracy floor.
    /// - Axes omitted from `readings` in a tick conservatively retain their prior `under_pressure`
    ///   latch and [`AxisTelemetryEntry`] (never silently clearing pressure on missing telemetry).
    pub fn arbitrate_tick<D: BrokerClient>(
        &mut self,
        readings: &[AxisReading],
        domains: &mut [D],
        observer_index: &ObserverIndex,
        now: LogicalEpoch,
    ) -> BrokerDecision {
        let mut decision = BrokerDecision::default();

        // Fold duplicate readings per axis conservatively into a fixed-size stack array so a
        // single tick can never advance hysteresis more than once per axis and output is
        // invariant to input ordering.
        let mut folded: [Option<AxisReading>; MAX_BROKER_AXES] = [None; MAX_BROKER_AXES];
        for &reading in readings {
            let idx = reading.axis.index();
            if idx >= MAX_BROKER_AXES {
                continue;
            }
            let clamped =
                AxisReading::new(reading.axis, reading.headroom_q7, reading.ceiling_or_fault);
            folded[idx] = Some(match folded[idx] {
                None => clamped,
                Some(existing) => AxisReading {
                    axis: existing.axis,
                    headroom_q7: existing.headroom_q7.min(clamped.headroom_q7),
                    ceiling_or_fault: existing.ceiling_or_fault || clamped.ceiling_or_fault,
                },
            });
        }

        // Pass 1: Update two-axis hysteresis for every reported axis first so cross-axis pressure
        // state (`pressured_mask`) is consistent regardless of axis numbering order.
        let mut trigger_evict = [false; MAX_BROKER_AXES];
        let mut trigger_nominal = [false; MAX_BROKER_AXES];
        let mut nominal_hold_fired = [HoldTicks::ZERO; MAX_BROKER_AXES];
        for (idx, maybe_reading) in folded.iter().enumerate() {
            let Some(reading) = *maybe_reading else {
                continue;
            };
            let st = &mut self.axis_states[idx];

            // 1. Update two-axis hysteresis (width deadband x consecutive HoldTicks).
            let enters = reading.ceiling_or_fault
                || reading.headroom_q7 <= self.policy.pressure_enter_headroom_q7;
            let exits = !reading.ceiling_or_fault
                && reading.headroom_q7 >= self.policy.pressure_exit_headroom_q7;

            if enters {
                st.under_pressure = true;
                st.pressure_hold = st.pressure_hold.increment();
                st.nominal_hold = HoldTicks::ZERO;
            } else if exits {
                st.under_pressure = false;
                st.pressure_hold = HoldTicks::ZERO;
                st.nominal_hold = st.nominal_hold.increment();
            } else if st.under_pressure {
                // Inside deadband while already under pressure -> remain latched, keep counting.
                st.pressure_hold = st.pressure_hold.increment();
                st.nominal_hold = HoldTicks::ZERO;
            } else {
                // Inside deadband while nominal -> remain nominal, do not advance restoration hold.
                st.nominal_hold = HoldTicks::ZERO;
            }

            let mut latched_nominal_hold = st.nominal_hold;
            if st.under_pressure {
                if st.pressure_hold.reached(self.policy.evict_hold) {
                    trigger_evict[idx] = true;
                }
            } else if st.nominal_hold.reached(self.policy.restore_hold) {
                // Capture pre-reset `nominal_hold` for causal telemetry before resetting the internal
                // window counter so failed loads never spin into every-tick retries.
                latched_nominal_hold = st.nominal_hold;
                nominal_hold_fired[idx] = st.nominal_hold;
                st.nominal_hold = HoldTicks::ZERO;
                trigger_nominal[idx] = true;
            }

            let bit = 1u8 << idx;
            self.telemetry_snapshot.observed_mask |= bit;
            self.telemetry_snapshot.axes[idx] = AxisTelemetryEntry {
                headroom_q7: reading.headroom_q7,
                observed: true,
                ceiling_or_fault: reading.ceiling_or_fault,
                under_pressure: st.under_pressure,
                pressure_hold: st.pressure_hold,
                nominal_hold: latched_nominal_hold,
            };
        }

        let mut pressured_mask = 0u8;
        for (idx, st) in self.axis_states.iter().enumerate() {
            if st.under_pressure {
                pressured_mask |= 1u8 << idx;
            }
        }
        self.telemetry_snapshot.pressured_mask = pressured_mask;
        self.telemetry_snapshot.recompute_global_tightest();

        // Pass 2: Order reported axes strictly by urgency (`is_entry_tighter`, tie-breaking by
        // lower axis index) on the stack so severe higher-index `ceiling_or_fault` axes arbitrate
        // before mild lower-index pressure.
        let mut axis_order = [0usize; MAX_BROKER_AXES];
        let mut order_len = 0usize;
        for (idx, maybe_reading) in folded.iter().enumerate() {
            if maybe_reading.is_some() {
                axis_order[order_len] = idx;
                order_len += 1;
            }
        }
        for i in 1..order_len {
            let key = axis_order[i];
            let key_entry = self.telemetry_snapshot.axes[key];
            let mut j = i;
            while j > 0 {
                let prev = axis_order[j - 1];
                let prev_entry = self.telemetry_snapshot.axes[prev];
                if is_entry_tighter(key_entry, prev_entry) {
                    axis_order[j] = prev;
                    j -= 1;
                } else {
                    break;
                }
            }
            axis_order[j] = key;
        }

        let mut restored_this_tick = [ClientId(0); MAX_BROKER_AXES];
        let mut restored_len = 0usize;
        for &idx in &axis_order[..order_len] {
            let Some(reading) = folded[idx] else {
                continue;
            };
            if trigger_evict[idx] {
                let hold = self.axis_states[idx].pressure_hold;
                if let Some(action) =
                    self.arbitrate_pressured_axis(reading, hold, domains, observer_index, now)
                {
                    decision.actions.push(action);
                }
            } else if trigger_nominal[idx]
                && let Some(action) = self.arbitrate_nominal_axis(
                    (reading, nominal_hold_fired[idx], pressured_mask),
                    &restored_this_tick[..restored_len],
                    domains,
                    observer_index,
                    now,
                )
            {
                if let BrokerAction::RestoredOneSlot { client_id, .. } = action
                    && restored_len < MAX_BROKER_AXES
                {
                    restored_this_tick[restored_len] = client_id;
                    restored_len += 1;
                }
                decision.actions.push(action);
            }
        }

        decision
    }

    fn arbitrate_pressured_axis<D: BrokerClient>(
        &self,
        reading: AxisReading,
        pressure_hold: HoldTicks,
        domains: &mut [D],
        observer_index: &ObserverIndex,
        now: LogicalEpoch,
    ) -> Option<BrokerAction> {
        let axis = reading.axis;
        let axis_bit = axis.bit();
        let make_reason = |phase: BrokerActionPhase| BrokerActionReason {
            axis,
            headroom_q7: reading.headroom_q7,
            ceiling_or_fault: u8::from(reading.ceiling_or_fault),
            phase,
            pressure_hold,
            nominal_hold: HoldTicks::ZERO,
        };

        let mut unf_inline = [(0usize, 0u32, ClientId(0)); INLINE_BROKER_CLIENT_CAP];
        let mut foc_inline = [(0usize, 0u32, ClientId(0)); INLINE_BROKER_CLIENT_CAP];
        let mut unf_len = 0usize;
        let mut foc_len = 0usize;
        let mut unf_heap: Vec<(usize, u32, ClientId)> = Vec::new();
        let mut foc_heap: Vec<(usize, u32, ClientId)> = Vec::new();
        let use_heap = domains.len() > INLINE_BROKER_CLIENT_CAP;

        for (i, d) in domains.iter().enumerate() {
            if (d.axis_mask() & axis_bit) == 0 || is_client_dormant(d) {
                continue;
            }
            let dt = observer_index.main_elapsed(d.space_id(), now);
            let entry = (i, dt, d.client_id());
            if d.is_focused() {
                if use_heap {
                    foc_heap.push(entry);
                } else {
                    foc_inline[foc_len] = entry;
                    foc_len += 1;
                }
            } else if use_heap {
                unf_heap.push(entry);
            } else {
                unf_inline[unf_len] = entry;
                unf_len += 1;
            }
        }

        type ClientOrderEntry = (usize, u32, ClientId);
        let (unfocused, focused): (&mut [ClientOrderEntry], &mut [ClientOrderEntry]) = if use_heap {
            (&mut unf_heap[..], &mut foc_heap[..])
        } else {
            (&mut unf_inline[..unf_len], &mut foc_inline[..foc_len])
        };

        if unfocused.is_empty() && focused.is_empty() {
            return None;
        }

        let order_stale_first =
            |a: &ClientOrderEntry, b: &ClientOrderEntry| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2));
        unfocused.sort_by(order_stale_first);
        focused.sort_by(order_stale_first);

        let recency = BrokerRecencyView::new(observer_index, now);

        // Phase 1: Reclaim one elastic slot from the stalest unfocused domain first.
        let mut any_must_suspend = false;
        let mut must_suspend_mask = 0u64;
        let mut must_suspend_inline = [(0usize, ClientId(0)); INLINE_BROKER_CLIENT_CAP];
        let mut must_suspend_len = 0usize;
        let mut must_suspend_heap: Vec<(usize, ClientId)> = Vec::new();
        for &(idx, _dt, client_id) in unfocused.iter() {
            match domains[idx].reclaim_one(axis, recency) {
                ReclaimResult::Freed => {
                    return Some(BrokerAction::EvictedElasticSlot {
                        axis,
                        client_id,
                        reason: make_reason(BrokerActionPhase::UnfocusedElastic),
                    });
                }
                ReclaimResult::AlreadyAtFloor => {}
                ReclaimResult::MustSuspend => {
                    any_must_suspend = true;
                    if use_heap {
                        must_suspend_heap.push((idx, client_id));
                    } else {
                        must_suspend_mask |= 1u64 << idx;
                        must_suspend_inline[must_suspend_len] = (idx, client_id);
                        must_suspend_len += 1;
                    }
                }
            }
        }

        let unfocused_must_suspend: &[(usize, ClientId)] = if use_heap {
            &must_suspend_heap[..]
        } else {
            &must_suspend_inline[..must_suspend_len]
        };
        let is_must_suspend = |idx: usize| -> bool {
            if use_heap {
                unfocused_must_suspend
                    .iter()
                    .any(|&(m_idx, _)| m_idx == idx)
            } else {
                ((must_suspend_mask >> idx) & 1) != 0
            }
        };

        // Phase 2: Transition eligible unfocused domains to dormant suspension (`Tier2`) BEFORE
        // touching any focused domain's elastic capacity. Explicit `MustSuspend` domains suspend
        // immediately; once `suspend_hold` is reached, all remaining active unfocused domains
        // suspend in `max Delta t` order.
        let suspend_hold_reached = pressure_hold.reached(self.policy.suspend_hold);
        for &(idx, client_id) in unfocused_must_suspend {
            if !is_client_dormant(&domains[idx]) && domains[idx].suspend_client() {
                return Some(BrokerAction::SuspendClient {
                    axis,
                    client_id,
                    reason: make_reason(BrokerActionPhase::UnfocusedMustSuspend),
                });
            }
        }
        if suspend_hold_reached {
            for &(idx, _dt, client_id) in unfocused.iter() {
                if !is_must_suspend(idx)
                    && !is_client_dormant(&domains[idx])
                    && domains[idx].suspend_client()
                {
                    return Some(BrokerAction::SuspendClient {
                        axis,
                        client_id,
                        reason: make_reason(BrokerActionPhase::UnfocusedSuspendHold),
                    });
                }
            }
        }

        let any_unfocused_pending_suspend =
            !suspend_hold_reached && unfocused.iter().any(|&(idx, _, _)| !is_must_suspend(idx));

        // Phase 3: Reclaim one elastic slot from the focused domain only after all eligible
        // unfocused elastic evictions and suspensions have been exhausted.
        for &(idx, _dt, client_id) in focused.iter() {
            match domains[idx].reclaim_one(axis, recency) {
                ReclaimResult::Freed => {
                    return Some(BrokerAction::EvictedElasticSlot {
                        axis,
                        client_id,
                        reason: make_reason(BrokerActionPhase::FocusedElastic),
                    });
                }
                ReclaimResult::AlreadyAtFloor => {}
                ReclaimResult::MustSuspend => {
                    any_must_suspend = true;
                }
            }
        }

        // Phase 4: Protect the focused domain's 100% accuracy floor when no active unfocused
        // domain can still be suspended.
        if !any_unfocused_pending_suspend
            && (suspend_hold_reached || any_must_suspend)
            && let Some(&(_, _, focused_id)) = focused.first()
        {
            return Some(BrokerAction::FocusedFloorProtected {
                axis,
                client_id: focused_id,
                reason: make_reason(BrokerActionPhase::FocusedFloorProtected),
            });
        }

        None
    }

    fn arbitrate_nominal_axis<D: BrokerClient>(
        &self,
        axis_ctx: (AxisReading, HoldTicks, u8),
        restored_this_tick: &[ClientId],
        domains: &mut [D],
        observer_index: &ObserverIndex,
        now: LogicalEpoch,
    ) -> Option<BrokerAction> {
        let (reading, nominal_hold, pressured_mask) = axis_ctx;
        let axis = reading.axis;
        let axis_bit = axis.bit();
        let reason = BrokerActionReason {
            axis,
            headroom_q7: reading.headroom_q7,
            ceiling_or_fault: u8::from(reading.ceiling_or_fault),
            phase: BrokerActionPhase::NominalRestore,
            pressure_hold: HoldTicks::ZERO,
            nominal_hold,
        };

        // Restore in reverse priority: focused first, then smallest `Delta t` (most recent), then
        // lowest `ClientId`. Never restore a domain while ANY axis in its `axis_mask` remains
        // under pressure (prevents cross-axis suspend/resume thrashing) and cap each domain to at
        // most one restoration step per tick across all axes.
        let mut cand_inline = [(0usize, false, 0u32, ClientId(0)); INLINE_BROKER_CLIENT_CAP];
        let mut cand_len = 0usize;
        let mut cand_heap: Vec<(usize, bool, u32, ClientId)> = Vec::new();
        let use_heap = domains.len() > INLINE_BROKER_CLIENT_CAP;

        for (i, d) in domains.iter().enumerate() {
            let mask = d.axis_mask();
            if (mask & axis_bit) == 0
                || (mask & pressured_mask) != 0
                || restored_this_tick.contains(&d.client_id())
            {
                continue;
            }
            let dt = observer_index.main_elapsed(d.space_id(), now);
            let entry = (i, d.is_focused(), dt, d.client_id());
            if use_heap {
                cand_heap.push(entry);
            } else {
                cand_inline[cand_len] = entry;
                cand_len += 1;
            }
        }

        let candidates: &mut [(usize, bool, u32, ClientId)] = if use_heap {
            &mut cand_heap[..]
        } else {
            &mut cand_inline[..cand_len]
        };

        candidates.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });

        for &(idx, _focused, _dt, client_id) in candidates.iter() {
            if domains[idx].restore_one(axis) {
                return Some(BrokerAction::RestoredOneSlot {
                    axis,
                    client_id,
                    reason,
                });
            }
        }
        None
    }
}

#[inline(always)]
fn is_client_dormant<D: BrokerClient>(domain: &D) -> bool {
    domain.is_suspended() || domain.current_tier() == OffloadTier::Tier2
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observer_index::ObserverChannel;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum ActionKind {
        Evict,
        Suspend,
        Floor,
        Restore,
    }

    fn summarize_actions(actions: &[BrokerAction]) -> Vec<(ActionKind, AxisId, ClientId)> {
        actions
            .iter()
            .map(|a| {
                let kind = match a {
                    BrokerAction::EvictedElasticSlot { .. } => ActionKind::Evict,
                    BrokerAction::SuspendClient { .. } => ActionKind::Suspend,
                    BrokerAction::FocusedFloorProtected { .. } => ActionKind::Floor,
                    BrokerAction::RestoredOneSlot { .. } => ActionKind::Restore,
                };
                (kind, a.axis(), a.client_id())
            })
            .collect()
    }

    #[derive(Debug, Clone)]
    struct MockClient {
        id: ClientId,
        space: SpaceId,
        mask: u8,
        focused: bool,
        tier: OffloadTier,
        elastic_slots: usize,
        max_elastic_slots: usize,
        floor_intact: bool,
    }

    impl MockClient {
        fn new(id: u32, space: u32, mask: u8, focused: bool, elastic_slots: usize) -> Self {
            Self {
                id: ClientId(id),
                space: SpaceId(space),
                mask,
                focused,
                tier: OffloadTier::Tier0,
                elastic_slots,
                max_elastic_slots: elastic_slots,
                floor_intact: true,
            }
        }
    }

    impl BrokerClient for MockClient {
        fn client_id(&self) -> ClientId {
            self.id
        }

        fn space_id(&self) -> SpaceId {
            self.space
        }

        fn axis_mask(&self) -> u8 {
            self.mask
        }

        fn current_tier(&self) -> OffloadTier {
            self.tier
        }

        fn is_focused(&self) -> bool {
            self.focused
        }

        fn is_suspended(&self) -> bool {
            self.tier == OffloadTier::Tier2
        }

        fn reclaim_one(&mut self, axis: AxisId, _recency: BrokerRecencyView<'_>) -> ReclaimResult {
            if (self.mask & axis.bit()) == 0 || self.is_suspended() {
                return ReclaimResult::AlreadyAtFloor;
            }
            if self.elastic_slots > 0 {
                self.elastic_slots -= 1;
                if self.tier == OffloadTier::Tier0 {
                    self.tier = self.tier.offload_next();
                }
                ReclaimResult::Freed
            } else {
                ReclaimResult::AlreadyAtFloor
            }
        }

        fn suspend_client(&mut self) -> bool {
            if self.is_suspended() {
                return false;
            }
            self.elastic_slots = 0;
            self.tier = OffloadTier::Tier2;
            true
        }

        fn restore_one(&mut self, axis: AxisId) -> bool {
            if (self.mask & axis.bit()) == 0 {
                return false;
            }
            if self.is_suspended() {
                self.tier = OffloadTier::Tier1;
                return true;
            }
            if self.elastic_slots < self.max_elastic_slots {
                self.elastic_slots += 1;
                if self.elastic_slots == self.max_elastic_slots {
                    self.tier = OffloadTier::Tier0;
                }
                return true;
            }
            false
        }
    }

    #[test]
    fn three_client_contention_respects_axis_mask_hysteresis_and_focused_floor() {
        let axis0 = AxisId::new(0).unwrap();
        let axis1 = AxisId::new(1).unwrap();
        let axis2 = AxisId::new(2).unwrap();
        assert!(AxisId::new(8).is_none());
        assert!(OffloadTier::Tier0.can_offload_to(OffloadTier::Tier1));
        assert!(OffloadTier::Tier1.can_offload_to(OffloadTier::Tier2));
        assert!(!OffloadTier::Tier2.can_offload_to(OffloadTier::Tier0));

        let policy = BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(2),
            suspend_hold: HoldTicks::new(4),
            restore_hold: HoldTicks::new(2),
        };
        let mut broker = ResourceBroker::new(policy).expect("valid policy");

        let mut obs = ObserverIndex::new(8, 8);
        let ch0 = ObserverChannel::new(0).unwrap();
        // ClientA (space 0, focused): newest (epoch 100), Axis0 only.
        // ClientB (space 1, unfocused): older (epoch 40), Axis0 only.
        // ClientC (space 2, unfocused): oldest (epoch 10), Axis1 | Axis2 only.
        obs.record_observation(SpaceId(0), ch0, LogicalEpoch::new(100));
        obs.record_observation(SpaceId(1), ch0, LogicalEpoch::new(40));
        obs.record_observation(SpaceId(2), ch0, LogicalEpoch::new(10));

        let mut domains = [
            MockClient::new(1, 0, axis0.bit(), true, 1),
            MockClient::new(2, 1, axis0.bit(), false, 1),
            MockClient::new(3, 2, axis1.bit() | axis2.bit(), false, 2),
        ];
        let now = LogicalEpoch::new(120);

        // Scenario 1: Momentary 1-tick spike on Axis0 is ignored by `evict_hold = 2`.
        let d_spike = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 20, true)],
            &mut domains,
            &obs,
            now,
        );
        assert!(d_spike.actions.is_empty());
        assert_eq!(domains[1].elastic_slots, 1);

        // Immediate recovery clears pressure_hold without any eviction.
        let d_recover = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 100, false)],
            &mut domains,
            &obs,
            now,
        );
        assert!(d_recover.actions.is_empty());
        assert_eq!(broker.axis_state(axis0).pressure_hold, HoldTicks::ZERO);

        // Scenario 2: Sustained Axis0 pressure evicts ClientB's elastic slot first (oldest on
        // Axis0), leaves ClientC (Axis1 | Axis2) 100% untouched, and stops after 1 slot.
        let _ = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 30, false)],
            &mut domains,
            &obs,
            now,
        ); // hold = 1
        let d_evict = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 30, false)],
            &mut domains,
            &obs,
            now,
        ); // hold = 2 -> evict 1 elastic slot from ClientB
        assert_eq!(
            summarize_actions(&d_evict.actions),
            vec![(ActionKind::Evict, axis0, ClientId(2))]
        );
        assert_eq!(
            d_evict.actions[0].reason().phase,
            BrokerActionPhase::UnfocusedElastic
        );
        assert_eq!(domains[0].elastic_slots, 1);
        assert_eq!(domains[1].elastic_slots, 0);
        assert_eq!(domains[2].elastic_slots, 2); // Disjoint axis_mask completely untouched!

        // Scenario 3: Axis1 pressure targets ONLY ClientC, never touching ClientA or ClientB.
        let _ = broker.arbitrate_tick(
            &[AxisReading::new(axis1, 16, true)],
            &mut domains,
            &obs,
            now,
        );
        let d_axis1 = broker.arbitrate_tick(
            &[AxisReading::new(axis1, 16, true)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            summarize_actions(&d_axis1.actions),
            vec![(ActionKind::Evict, axis1, ClientId(3))]
        );
        assert!(d_axis1.actions[0].reason().is_ceiling_or_fault());
        assert_eq!(domains[2].elastic_slots, 1);
        assert_eq!(domains[0].elastic_slots, 1);

        // Scenario 4: Exogenous load on Axis0 pushes through elastic slots to accuracy floor:
        // hold=3 frees ClientA's elastic slot; hold=4 suspends unfocused ClientB (Tier2),
        // preserving focused ClientA's 100% accuracy floor.
        let d_h3 = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 10, true)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            summarize_actions(&d_h3.actions),
            vec![(ActionKind::Evict, axis0, ClientId(1))]
        );
        assert_eq!(
            d_h3.actions[0].reason().phase,
            BrokerActionPhase::FocusedElastic
        );
        assert_eq!(domains[0].elastic_slots, 0);

        let d_h4 = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 10, true)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            summarize_actions(&d_h4.actions),
            vec![(ActionKind::Suspend, axis0, ClientId(2))]
        );
        assert_eq!(
            d_h4.actions[0].reason().phase,
            BrokerActionPhase::UnfocusedSuspendHold
        );
        assert!(domains[1].is_suspended());
        assert_eq!(domains[1].current_tier(), OffloadTier::Tier2);
        assert!(!domains[0].is_suspended());
        assert!(domains[0].floor_intact);

        // Continued extreme load with only focused ClientA awake reports FocusedFloorProtected
        // instead of degrading ClientA's accuracy floor.
        let d_h5 =
            broker.arbitrate_tick(&[AxisReading::new(axis0, 0, true)], &mut domains, &obs, now);
        assert_eq!(
            summarize_actions(&d_h5.actions),
            vec![(ActionKind::Floor, axis0, ClientId(1))]
        );
        assert_eq!(
            d_h5.actions[0].reason().phase,
            BrokerActionPhase::FocusedFloorProtected
        );

        // Sustained nominal load restores one slot at a time (focused ClientA first, then resumes
        // ClientB).
        let _ = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 120, false)],
            &mut domains,
            &obs,
            now,
        );
        let d_rest1 = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 120, false)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            summarize_actions(&d_rest1.actions),
            vec![(ActionKind::Restore, axis0, ClientId(1))]
        );
        assert_eq!(
            d_rest1.actions[0].reason().nominal_hold,
            policy.restore_hold
        );
        assert_eq!(
            broker.telemetry_snapshot().entry(axis0).nominal_hold,
            policy.restore_hold
        );
        assert_eq!(broker.axis_state(axis0).nominal_hold, HoldTicks::ZERO);
        assert_eq!(domains[0].elastic_slots, 1);
        assert_eq!(domains[0].current_tier(), OffloadTier::Tier0);

        // Next nominal hold window resumes ClientB one step (Tier2 -> Tier1).
        let _ = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 120, false)],
            &mut domains,
            &obs,
            now,
        );
        let d_rest2 = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 120, false)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            summarize_actions(&d_rest2.actions),
            vec![(ActionKind::Restore, axis0, ClientId(2))]
        );
        assert!(!domains[1].is_suspended());
        assert_eq!(domains[1].current_tier(), OffloadTier::Tier1);
    }

    #[test]
    fn broker_policy_rejects_invalid_deadband_or_zero_holds() {
        let bad_deadband = BrokerPolicy {
            pressure_enter_headroom_q7: 90,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(1),
            suspend_hold: HoldTicks::new(2),
            restore_hold: HoldTicks::new(1),
        };
        assert!(ResourceBroker::new(bad_deadband).is_none());

        let bad_holds = BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(3),
            suspend_hold: HoldTicks::new(2),
            restore_hold: HoldTicks::new(1),
        };
        assert!(ResourceBroker::new(bad_holds).is_none());

        // Direct BoundBank -> AxisReading integration check.
        let specs = [
            liminika_kernel::PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
            liminika_kernel::PhysicalBoundSpec::new(20_000, 1_000, 2, 16, 40),
        ];
        let mut bank = BoundBank::new(specs, [8_000, 8_000]).unwrap();
        let _ = bank.observe_all(&[32_000, 8_000], &[false, false]);
        let r0 = AxisReading::from_bound_bank(&bank, AxisId::new(0).unwrap()).unwrap();
        let r1 = AxisReading::from_bound_bank(&bank, AxisId::new(1).unwrap()).unwrap();
        assert!(r0.ceiling_or_fault);
        assert!(r0.headroom_q7 < Q7_UNIT);
        assert!(!r1.ceiling_or_fault);
        assert_eq!(r1.headroom_q7, Q7_UNIT);
        assert!(AxisReading::from_bound_bank(&bank, AxisId::new(2).unwrap()).is_none());
    }

    #[test]
    fn broker_waits_for_suspend_hold_before_reporting_focused_floor_protected() {
        let policy = BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(1),
            suspend_hold: HoldTicks::new(3),
            restore_hold: HoldTicks::new(2),
        };
        let mut broker = ResourceBroker::new(policy).expect("valid policy");
        let axis0 = AxisId::new(0).unwrap();
        let mut obs = ObserverIndex::new(8, 8);
        let ch0 = ObserverChannel::new(0).unwrap();
        obs.record_observation(SpaceId(0), ch0, LogicalEpoch::new(10));
        obs.record_observation(SpaceId(1), ch0, LogicalEpoch::new(2));
        let now = LogicalEpoch::new(10);

        // Both focused and unfocused domains are already at their accuracy floor (0 elastic slots).
        let mut domains = vec![
            MockClient::new(1, 0, axis0.bit(), true, 0),
            MockClient::new(2, 1, axis0.bit(), false, 0),
        ];

        // Ticks 1 and 2 (< suspend_hold=3): unfocused domain is still awake awaiting suspend_hold,
        // so broker must NOT prematurely report FocusedFloorProtected.
        for _ in 0..2 {
            let dec = broker.arbitrate_tick(
                &[AxisReading::new(axis0, 20, false)],
                &mut domains,
                &obs,
                now,
            );
            assert!(
                dec.actions.is_empty(),
                "expected no premature action before suspend_hold, got {:?}",
                dec.actions
            );
        }

        // Tick 3 (== suspend_hold): suspends unfocused domain cleanly.
        let dec3 = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 20, false)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            summarize_actions(&dec3.actions),
            vec![(ActionKind::Suspend, axis0, ClientId(2))]
        );
        assert!(domains[1].is_suspended());

        // Tick 4: no unfocused awake domain remains -> now emits FocusedFloorProtected.
        let dec4 = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 20, false)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            summarize_actions(&dec4.actions),
            vec![(ActionKind::Floor, axis0, ClientId(1))]
        );
    }

    #[test]
    fn duplicate_axis_readings_in_single_tick_fold_conservatively_and_order_invariantly() {
        let policy = BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(2),
            suspend_hold: HoldTicks::new(3),
            restore_hold: HoldTicks::new(2),
        };
        let axis0 = AxisId::new(0).unwrap();
        let axis1 = AxisId::new(1).unwrap();
        let mut obs = ObserverIndex::new(8, 8);
        let ch0 = ObserverChannel::new(0).unwrap();
        obs.record_observation(SpaceId(0), ch0, LogicalEpoch::new(10));
        obs.record_observation(SpaceId(1), ch0, LogicalEpoch::new(2));
        let now = LogicalEpoch::new(10);

        // 5 duplicate spike readings on Axis0 within one tick must advance pressure_hold by
        // strictly 1 tick and must NOT bypass evict_hold = 2.
        let mut broker = ResourceBroker::new(policy).expect("valid policy");
        let mut domains = vec![
            MockClient::new(1, 0, axis0.bit(), true, 1),
            MockClient::new(2, 1, axis0.bit(), false, 1),
        ];
        let dup_spikes = [
            AxisReading::new(axis0, 120, false),
            AxisReading::new(axis0, 25, false),
            AxisReading::new(axis0, 10, true),
            AxisReading::new(axis0, 90, false),
            AxisReading::new(axis0, 5, false),
        ];
        let dec1 = broker.arbitrate_tick(&dup_spikes, &mut domains, &obs, now);
        assert!(dec1.actions.is_empty());
        assert_eq!(broker.axis_state(axis0).pressure_hold, HoldTicks::new(1));
        assert!(broker.axis_state(axis0).under_pressure);
        assert_eq!(domains[1].elastic_slots, 1);

        // Permuting reading order across axes and duplicate entries yields identical decisions.
        let mut b_fwd = ResourceBroker::new(policy).expect("valid policy");
        let mut b_rev = ResourceBroker::new(policy).expect("valid policy");
        let mut d_fwd = vec![
            MockClient::new(1, 0, axis0.bit(), false, 1),
            MockClient::new(2, 1, axis1.bit(), false, 1),
        ];
        let mut d_rev = d_fwd.clone();

        let fwd_readings = [
            AxisReading::new(axis0, 110, false),
            AxisReading::new(axis0, 20, false),
            AxisReading::new(axis1, 100, false),
            AxisReading::new(axis1, 10, true),
        ];
        let rev_readings = [
            AxisReading::new(axis1, 10, true),
            AxisReading::new(axis0, 20, false),
            AxisReading::new(axis1, 100, false),
            AxisReading::new(axis0, 110, false),
        ];

        for _ in 0..2 {
            let out_fwd = b_fwd.arbitrate_tick(&fwd_readings, &mut d_fwd, &obs, now);
            let out_rev = b_rev.arbitrate_tick(&rev_readings, &mut d_rev, &obs, now);
            assert_eq!(out_fwd, out_rev);
            assert_eq!(b_fwd.axis_state(axis0), b_rev.axis_state(axis0));
            assert_eq!(b_fwd.axis_state(axis1), b_rev.axis_state(axis1));
        }
        assert_eq!(d_fwd[0].elastic_slots, 0);
        assert_eq!(d_fwd[1].elastic_slots, 0);
    }

    #[test]
    fn broker_resets_nominal_hold_on_restore_failure_and_handles_must_suspend_and_declined_suspend()
    {
        struct CustomClient {
            id: ClientId,
            space: SpaceId,
            mask: u8,
            focused: bool,
            sleeping: bool,
            force_must_suspend: bool,
            allow_sleep: bool,
            restore_attempts: usize,
        }

        impl BrokerClient for CustomClient {
            fn client_id(&self) -> ClientId {
                self.id
            }
            fn space_id(&self) -> SpaceId {
                self.space
            }
            fn axis_mask(&self) -> u8 {
                self.mask
            }
            fn current_tier(&self) -> OffloadTier {
                if self.sleeping {
                    OffloadTier::Tier2
                } else {
                    OffloadTier::Tier1
                }
            }
            fn is_focused(&self) -> bool {
                self.focused
            }
            fn is_suspended(&self) -> bool {
                self.sleeping
            }
            fn reclaim_one(
                &mut self,
                _axis: AxisId,
                _recency: BrokerRecencyView<'_>,
            ) -> ReclaimResult {
                if self.force_must_suspend {
                    ReclaimResult::MustSuspend
                } else {
                    ReclaimResult::AlreadyAtFloor
                }
            }
            fn suspend_client(&mut self) -> bool {
                if self.allow_sleep && !self.focused && !self.sleeping {
                    self.sleeping = true;
                    true
                } else {
                    false
                }
            }
            fn restore_one(&mut self, _axis: AxisId) -> bool {
                self.restore_attempts += 1;
                false
            }
        }

        let policy = BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(1),
            suspend_hold: HoldTicks::new(4),
            restore_hold: HoldTicks::new(3),
        };
        let axis0 = AxisId::new(0).unwrap();
        let mut obs = ObserverIndex::new(4, 4);
        obs.record_macro_activity(SpaceId(0), LogicalEpoch::new(10));
        obs.record_macro_activity(SpaceId(1), LogicalEpoch::new(2));
        let now = LogicalEpoch::new(10);

        // 1. Failing restore_one must reset nominal_hold (pacing retries to once per restore_hold=3).
        let mut b_nominal = ResourceBroker::new(policy).unwrap();
        let mut d_fail = [CustomClient {
            id: ClientId(1),
            space: SpaceId(0),
            mask: axis0.bit(),
            focused: true,
            sleeping: false,
            force_must_suspend: false,
            allow_sleep: false,
            restore_attempts: 0,
        }];
        for _ in 0..6 {
            let _ = b_nominal.arbitrate_tick(
                &[AxisReading::new(axis0, 120, false)],
                &mut d_fail,
                &obs,
                now,
            );
        }
        assert_eq!(d_fail[0].restore_attempts, 2);

        // 2. Unfocused MustSuspend suspends immediately before suspend_hold=4.
        let mut b_ms = ResourceBroker::new(policy).unwrap();
        let mut d_ms = [
            CustomClient {
                id: ClientId(1),
                space: SpaceId(0),
                mask: axis0.bit(),
                focused: true,
                sleeping: false,
                force_must_suspend: false,
                allow_sleep: false,
                restore_attempts: 0,
            },
            CustomClient {
                id: ClientId(2),
                space: SpaceId(1),
                mask: axis0.bit(),
                focused: false,
                sleeping: false,
                force_must_suspend: true,
                allow_sleep: true,
                restore_attempts: 0,
            },
        ];
        let dec_ms =
            b_ms.arbitrate_tick(&[AxisReading::new(axis0, 10, true)], &mut d_ms, &obs, now);
        assert_eq!(
            summarize_actions(&dec_ms.actions),
            vec![(ActionKind::Suspend, axis0, ClientId(2))]
        );
        assert_eq!(
            dec_ms.actions[0].reason().phase,
            BrokerActionPhase::UnfocusedMustSuspend
        );

        // 3. When unfocused declines suspend_client(), broker still protects focused floor.
        let mut b_decl = ResourceBroker::new(policy).unwrap();
        let mut d_decl = [
            CustomClient {
                id: ClientId(1),
                space: SpaceId(0),
                mask: axis0.bit(),
                focused: true,
                sleeping: false,
                force_must_suspend: false,
                allow_sleep: false,
                restore_attempts: 0,
            },
            CustomClient {
                id: ClientId(2),
                space: SpaceId(1),
                mask: axis0.bit(),
                focused: false,
                sleeping: false,
                force_must_suspend: false,
                allow_sleep: false,
                restore_attempts: 0,
            },
        ];
        let mut last = BrokerDecision::default();
        for _ in 0..4 {
            last =
                b_decl.arbitrate_tick(&[AxisReading::new(axis0, 10, true)], &mut d_decl, &obs, now);
        }
        assert_eq!(
            summarize_actions(&last.actions),
            vec![(ActionKind::Floor, axis0, ClientId(1))]
        );

        // 4. Before `suspend_hold`, only the specific unfocused domain that returned `MustSuspend`
        //    may be suspended; a staler unfocused `AlreadyAtFloor` peer must remain active.
        let mut obs_multi = ObserverIndex::new(3, 8);
        let _ = obs_multi.record_macro_activity(SpaceId(0), LogicalEpoch::new(100));
        let _ = obs_multi.record_macro_activity(SpaceId(1), LogicalEpoch::new(1)); // dt = 99
        let _ = obs_multi.record_macro_activity(SpaceId(2), LogicalEpoch::new(90)); // dt = 10
        let now_multi = LogicalEpoch::new(100);
        let mut b_target = ResourceBroker::new(policy).unwrap();
        let mut d_target = [
            CustomClient {
                id: ClientId(1),
                space: SpaceId(0),
                mask: axis0.bit(),
                focused: true,
                sleeping: false,
                force_must_suspend: false,
                allow_sleep: false,
                restore_attempts: 0,
            },
            CustomClient {
                id: ClientId(2),
                space: SpaceId(1),
                mask: axis0.bit(),
                focused: false,
                sleeping: false,
                force_must_suspend: false, // AlreadyAtFloor, staler (dt = 99)
                allow_sleep: true,
                restore_attempts: 0,
            },
            CustomClient {
                id: ClientId(3),
                space: SpaceId(2),
                mask: axis0.bit(),
                focused: false,
                sleeping: false,
                force_must_suspend: true, // MustSuspend, fresher (dt = 10)
                allow_sleep: true,
                restore_attempts: 0,
            },
        ];
        let dec_target = b_target.arbitrate_tick(
            &[AxisReading::new(axis0, 10, true)],
            &mut d_target,
            &obs_multi,
            now_multi,
        );
        assert_eq!(
            summarize_actions(&dec_target.actions),
            vec![(ActionKind::Suspend, axis0, ClientId(3))]
        );
        assert!(
            !d_target[1].sleeping,
            "staler AlreadyAtFloor peer must stay awake"
        );
        assert!(d_target[2].sleeping, "MustSuspend domain must sleep");
    }

    #[test]
    fn unfocused_must_suspend_takes_priority_over_focused_elastic_eviction() {
        struct MixedClient {
            id: ClientId,
            space: SpaceId,
            mask: u8,
            focused: bool,
            tier: OffloadTier,
            elastic_slots: usize,
            must_suspend: bool,
        }

        impl BrokerClient for MixedClient {
            fn client_id(&self) -> ClientId {
                self.id
            }
            fn space_id(&self) -> SpaceId {
                self.space
            }
            fn axis_mask(&self) -> u8 {
                self.mask
            }
            fn current_tier(&self) -> OffloadTier {
                self.tier
            }
            fn is_focused(&self) -> bool {
                self.focused
            }
            fn is_suspended(&self) -> bool {
                self.tier == OffloadTier::Tier2
            }
            fn reclaim_one(
                &mut self,
                axis: AxisId,
                _recency: BrokerRecencyView<'_>,
            ) -> ReclaimResult {
                if (self.mask & axis.bit()) == 0 || self.is_suspended() {
                    return ReclaimResult::AlreadyAtFloor;
                }
                if self.must_suspend {
                    return ReclaimResult::MustSuspend;
                }
                if self.elastic_slots > 0 {
                    self.elastic_slots -= 1;
                    if self.tier == OffloadTier::Tier0 {
                        self.tier = OffloadTier::Tier1;
                    }
                    ReclaimResult::Freed
                } else {
                    ReclaimResult::AlreadyAtFloor
                }
            }
            fn suspend_client(&mut self) -> bool {
                if self.focused || self.is_suspended() {
                    return false;
                }
                self.elastic_slots = 0;
                self.tier = OffloadTier::Tier2;
                true
            }
            fn restore_one(&mut self, _axis: AxisId) -> bool {
                false
            }
        }

        let policy = BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(1),
            suspend_hold: HoldTicks::new(4),
            restore_hold: HoldTicks::new(2),
        };
        let axis0 = AxisId::new(0).unwrap();
        let mut obs = ObserverIndex::new(4, 4);
        obs.record_macro_activity(SpaceId(0), LogicalEpoch::new(100));
        obs.record_macro_activity(SpaceId(1), LogicalEpoch::new(20));
        let now = LogicalEpoch::new(100);

        let mut broker = ResourceBroker::new(policy).unwrap();
        let mut domains = [
            MixedClient {
                id: ClientId(1),
                space: SpaceId(0),
                mask: axis0.bit(),
                focused: true,
                tier: OffloadTier::Tier0,
                elastic_slots: 2,
                must_suspend: false,
            },
            MixedClient {
                id: ClientId(2),
                space: SpaceId(1),
                mask: axis0.bit(),
                focused: false,
                tier: OffloadTier::Tier1,
                elastic_slots: 0,
                must_suspend: true,
            },
        ];

        // Tick 1: unfocused ClientId(2) signals MustSuspend while focused ClientId(1) still holds
        // elastic slots. Broker must suspend ClientId(2) BEFORE evicting focused elastic slots.
        let dec1 = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 10, true)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            summarize_actions(&dec1.actions),
            vec![(ActionKind::Suspend, axis0, ClientId(2))],
            "unfocused MustSuspend must preempt focused elastic eviction"
        );
        assert!(domains[1].is_suspended());
        assert_eq!(domains[0].elastic_slots, 2);

        // Tick 2: now that all unfocused domains are suspended, focused elastic reclamation
        // proceeds.
        let dec2 = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 10, true)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            summarize_actions(&dec2.actions),
            vec![(ActionKind::Evict, axis0, ClientId(1))]
        );
        assert_eq!(domains[0].elastic_slots, 1);
    }

    #[test]
    fn focused_only_and_multi_unfocused_suspend_order_and_asymmetric_axis_arbitration() {
        let axis0 = AxisId::new(0).unwrap();
        let axis1 = AxisId::new(1).unwrap();
        let axis2 = AxisId::new(2).unwrap();
        let mut obs = ObserverIndex::new(8, 8);
        obs.record_macro_activity(SpaceId(0), LogicalEpoch::new(100));
        obs.record_macro_activity(SpaceId(1), LogicalEpoch::new(20)); // dt = 80 (stalest)
        obs.record_macro_activity(SpaceId(2), LogicalEpoch::new(50)); // dt = 50
        obs.record_macro_activity(SpaceId(3), LogicalEpoch::new(10)); // dt = 90
        let now = LogicalEpoch::new(100);

        // (a) Zero unfocused domains: focused domain sheds elastic slots then enters
        // FocusedFloorProtected without ever suspending.
        let policy_solo = BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(1),
            suspend_hold: HoldTicks::new(2),
            restore_hold: HoldTicks::new(2),
        };
        let mut b_solo = ResourceBroker::new(policy_solo).unwrap();
        let mut d_solo = [MockClient::new(1, 0, axis0.bit(), true, 1)];
        let s1 = b_solo.arbitrate_tick(
            &[AxisReading::new(axis0, 10, false)],
            &mut d_solo,
            &obs,
            now,
        );
        assert_eq!(
            summarize_actions(&s1.actions),
            vec![(ActionKind::Evict, axis0, ClientId(1))]
        );
        assert_eq!(d_solo[0].elastic_slots, 0);
        let s2 = b_solo.arbitrate_tick(
            &[AxisReading::new(axis0, 10, false)],
            &mut d_solo,
            &obs,
            now,
        );
        assert_eq!(
            summarize_actions(&s2.actions),
            vec![(ActionKind::Floor, axis0, ClientId(1))]
        );
        assert!(!d_solo[0].is_suspended());

        // (b) Once suspend_hold is reached, ALL unfocused domains complete suspension in
        // max Delta t order BEFORE focused elastic reclamation starts (zero skips, zero loops).
        let policy_order = BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(1),
            suspend_hold: HoldTicks::new(1),
            restore_hold: HoldTicks::new(2),
        };
        let mut b_ord = ResourceBroker::new(policy_order).unwrap();
        let mut d_ord = [
            MockClient::new(1, 0, axis0.bit(), true, 2),
            MockClient::new(2, 1, axis0.bit(), false, 0), // dt = 80
            MockClient::new(3, 2, axis0.bit(), false, 0), // dt = 50
        ];
        let o1 = b_ord.arbitrate_tick(&[AxisReading::new(axis0, 8, true)], &mut d_ord, &obs, now);
        assert_eq!(
            summarize_actions(&o1.actions),
            vec![(ActionKind::Suspend, axis0, ClientId(2))]
        );
        assert_eq!(d_ord[0].elastic_slots, 2);

        let o2 = b_ord.arbitrate_tick(&[AxisReading::new(axis0, 8, true)], &mut d_ord, &obs, now);
        assert_eq!(
            summarize_actions(&o2.actions),
            vec![(ActionKind::Suspend, axis0, ClientId(3))]
        );
        assert!(d_ord[1].is_suspended() && d_ord[2].is_suspended());
        assert_eq!(d_ord[0].elastic_slots, 2);

        let o3 = b_ord.arbitrate_tick(&[AxisReading::new(axis0, 8, true)], &mut d_ord, &obs, now);
        assert_eq!(
            summarize_actions(&o3.actions),
            vec![(ActionKind::Evict, axis0, ClientId(1))]
        );
        assert_eq!(d_ord[0].elastic_slots, 1);

        // (c) Asymmetric axis pressure: Axis0 saturated while Axis1 & Axis2 have full headroom.
        // Domain 10 (mask 0b0011 = Axis0 | Axis1) steps cleanly Tier0 -> Tier1 -> Tier2 while
        // Domain 20 (mask 0b0110 = Axis1 | Axis2) stays 100% untouched at Tier0, then Domain 10
        // restores smoothly when Axis0 returns to nominal.
        let policy_asym = BrokerPolicy {
            pressure_enter_headroom_q7: 32,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(1),
            suspend_hold: HoldTicks::new(2),
            restore_hold: HoldTicks::new(2),
        };
        let mut b_asym = ResourceBroker::new(policy_asym).unwrap();
        let mut d_asym = [
            MockClient::new(10, 1, axis0.bit() | axis1.bit(), false, 1), // mask 0b0011
            MockClient::new(20, 3, axis1.bit() | axis2.bit(), false, 2), // mask 0b0110
        ];
        let asym_pressure = [
            AxisReading::new(axis0, 8, true),
            AxisReading::new(axis1, 120, false),
            AxisReading::new(axis2, 124, false),
        ];
        let a1 = b_asym.arbitrate_tick(&asym_pressure, &mut d_asym, &obs, now);
        assert_eq!(
            summarize_actions(&a1.actions),
            vec![(ActionKind::Evict, axis0, ClientId(10))]
        );
        assert_eq!(d_asym[0].current_tier(), OffloadTier::Tier1);
        assert_eq!(d_asym[1].current_tier(), OffloadTier::Tier0);
        assert_eq!(d_asym[1].elastic_slots, 2);

        let a2 = b_asym.arbitrate_tick(&asym_pressure, &mut d_asym, &obs, now);
        assert_eq!(
            summarize_actions(&a2.actions),
            vec![(ActionKind::Suspend, axis0, ClientId(10))]
        );
        assert_eq!(d_asym[0].current_tier(), OffloadTier::Tier2);
        assert!(d_asym[0].is_suspended());
        assert_eq!(d_asym[1].current_tier(), OffloadTier::Tier0);
        assert_eq!(d_asym[1].elastic_slots, 2);

        // Recovery on Axis0 wakes Domain 10 (Tier2 -> Tier1 -> Tier0) while Domain 20 stays idle.
        let asym_nominal = [
            AxisReading::new(axis0, 116, false),
            AxisReading::new(axis1, 120, false),
            AxisReading::new(axis2, 124, false),
        ];
        let _ = b_asym.arbitrate_tick(&asym_nominal, &mut d_asym, &obs, now);
        let r1 = b_asym.arbitrate_tick(&asym_nominal, &mut d_asym, &obs, now);
        assert_eq!(
            summarize_actions(&r1.actions),
            vec![(ActionKind::Restore, axis0, ClientId(10))]
        );
        assert!(!d_asym[0].is_suspended());
        assert_eq!(d_asym[0].current_tier(), OffloadTier::Tier1);

        let _ = b_asym.arbitrate_tick(&asym_nominal, &mut d_asym, &obs, now);
        let r2 = b_asym.arbitrate_tick(&asym_nominal, &mut d_asym, &obs, now);
        assert_eq!(
            summarize_actions(&r2.actions),
            vec![(ActionKind::Restore, axis0, ClientId(10))]
        );
        assert_eq!(d_asym[0].current_tier(), OffloadTier::Tier0);
        assert_eq!(d_asym[0].elastic_slots, 1);
        assert_eq!(d_asym[1].elastic_slots, 2);
    }

    #[test]
    fn axis_telemetry_snapshot_starts_zeroed_latches_each_tick_and_surfaces_tightest_axis_by_mask()
    {
        let axis0 = AxisId::new(0).unwrap();
        let axis1 = AxisId::new(1).unwrap();
        let axis2 = AxisId::new(2).unwrap();
        let axis5 = AxisId::new(5).unwrap();
        let policy = BrokerPolicy {
            pressure_enter_headroom_q7: 32,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(2),
            suspend_hold: HoldTicks::new(4),
            restore_hold: HoldTicks::new(2),
        };
        let mut broker = ResourceBroker::new(policy).expect("valid policy");
        let obs = ObserverIndex::new(4, 4);
        let mut domains: [MockClient; 0] = [];
        let now = LogicalEpoch::new(1);

        // Before first tick: deterministic zeroed state, never uninitialized or stale.
        let snap0 = *broker.telemetry_snapshot();
        assert_eq!(snap0.observed_mask, 0);
        assert_eq!(snap0.pressured_mask, 0);
        assert_eq!(snap0.tightest_axis, None);
        assert_eq!(snap0.tightest_headroom_q7, 0);
        assert_eq!(snap0.tightest_axis_for_mask(u8::MAX), None);
        assert_eq!(snap0.min_headroom_q7_for_mask(u8::MAX), None);
        assert!(!snap0.entry(axis0).observed);

        // Tick 1: Axis0 low headroom (10, no fault), Axis1 healthy (96), Axis2 faulted (50).
        let _ = broker.arbitrate_tick(
            &[
                AxisReading::new(axis0, 10, false),
                AxisReading::new(axis1, 96, false),
                AxisReading::new(axis2, 50, true),
            ],
            &mut domains,
            &obs,
            now,
        );
        let snap1 = *broker.telemetry_snapshot();
        assert_eq!(snap1.observed_mask, axis0.bit() | axis1.bit() | axis2.bit());
        assert_eq!(snap1.pressured_mask, axis0.bit() | axis2.bit());
        // ceiling_or_fault (Axis2) takes precedence over lower non-fault headroom (Axis0).
        assert_eq!(snap1.tightest_axis, Some(axis2));
        assert_eq!(snap1.tightest_headroom_q7, 50);
        assert_eq!(
            snap1.tightest_axis_for_mask(axis0.bit() | axis1.bit()),
            Some(axis0)
        );
        assert_eq!(
            snap1.tightest_axis_for_mask(axis1.bit() | axis2.bit()),
            Some(axis2)
        );
        assert_eq!(snap1.tightest_axis_for_mask(axis1.bit()), Some(axis1));
        assert_eq!(snap1.tightest_axis_for_mask(axis5.bit()), None);
        assert!(!snap1.any_under_pressure_for_mask(axis1.bit()));
        assert!(snap1.any_under_pressure_for_mask(axis0.bit() | axis1.bit()));
        assert_eq!(
            snap1.min_headroom_q7_for_mask(axis0.bit() | axis1.bit() | axis2.bit()),
            Some(10)
        );
        assert_eq!(
            snap1.entry(axis0).pressure_hold,
            broker.axis_state(axis0).pressure_hold
        );

        // Tick 2: Axis2 clears fault and exits pressure; Axis0 becomes globally tightest.
        let _ = broker.arbitrate_tick(
            &[
                AxisReading::new(axis0, 12, false),
                AxisReading::new(axis1, 100, false),
                AxisReading::new(axis2, 120, false),
            ],
            &mut domains,
            &obs,
            now,
        );
        let snap2 = *broker.telemetry_snapshot();
        assert_eq!(snap2.pressured_mask, axis0.bit());
        assert_eq!(snap2.tightest_axis, Some(axis0));
        assert_eq!(snap2.tightest_headroom_q7, 12);
        assert_eq!(
            snap2.tightest_axis_for_mask(axis1.bit() | axis2.bit()),
            Some(axis1)
        );
    }

    #[test]
    fn broker_recency_view_debug_redacts_observer_index_internals() {
        let mut obs = ObserverIndex::with_confined_spaces(4, 8, &[SpaceId(3)]);
        let now = LogicalEpoch::new(10);
        let ch0 = crate::observer_index::ObserverChannel::new(0).unwrap();
        let ch1 = crate::observer_index::ObserverChannel::new(1).unwrap();
        let _ = obs.record_step(SpaceId(3), None);
        let _ = obs.record_observation(SpaceId(3), ch0, now);
        let _ = obs.record_observation(SpaceId(3), ch1, now);

        let view = BrokerRecencyView::new(&obs, now);
        let dbg = format!("{view:?}");
        assert!(dbg.contains("BrokerRecencyView"));
        assert!(
            !dbg.contains("confined_bitmap"),
            "Debug leaked bitmap: {dbg}"
        );
        assert!(!dbg.contains("warm_pool"), "Debug leaked warm_pool: {dbg}");
        assert!(!dbg.contains("headers"), "Debug leaked headers: {dbg}");
        assert!(
            !dbg.contains("confined_warm_evictions"),
            "Debug leaked confined evictions: {dbg}"
        );
    }

    #[test]
    fn pass2_severity_ordering_attributes_higher_index_ceiling_before_mild_lower_axis() {
        let axis0 = AxisId::new(0).unwrap();
        let axis1 = AxisId::new(1).unwrap();
        let policy = BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(1),
            suspend_hold: HoldTicks::new(1),
            restore_hold: HoldTicks::new(1),
        };
        let mut broker = ResourceBroker::new(policy).unwrap();
        let obs = ObserverIndex::new(4, 4);
        let now = LogicalEpoch::new(10);
        // Domain 7 spans both Axis0 and Axis1 and has only 1 elastic slot.
        let mut domains = [MockClient::new(7, 0, axis0.bit() | axis1.bit(), false, 1)];

        // Axis0 has mild non-ceiling pressure (headroom 36); Axis1 hits BOUND_FLAG_CEILING (headroom 20, ceiling=true).
        // Severity-ordered Pass 2 MUST arbitrate Axis1 first and attribute the elastic eviction to Axis1.
        let dec = broker.arbitrate_tick(
            &[
                AxisReading::new(axis0, 36, false),
                AxisReading::new(axis1, 20, true),
            ],
            &mut domains,
            &obs,
            now,
        );
        assert!(!dec.actions.is_empty());
        assert_eq!(dec.actions[0].axis(), axis1);
        assert_eq!(dec.actions[0].client_id(), ClientId(7));
        let r0 = dec.actions[0].reason();
        assert_eq!(r0.axis, axis1);
        assert_eq!(r0.headroom_q7, 20);
        assert!(r0.is_ceiling_or_fault());
        assert_eq!(r0.phase, BrokerActionPhase::UnfocusedElastic);
        assert_eq!(r0.pressure_hold, HoldTicks::new(1));
    }
}
