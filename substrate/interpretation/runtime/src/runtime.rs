// name: substrate/interpretation/runtime/src/runtime.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single unified host execution gateway ([`Runtime`]) integrating [`PageManager`],
//! [`ObserverIndex`], [`ResourceBroker`], [`MonotonicWallClock`], and [`MapTelemetryIndex`].
//!
//! Enforces fractal macro synchronization with `Lv.0..=Lv.2` micro axioms:
//! 1. **Two-axis space-epoch clocks**: discrete turn `local_epoch` and 32-parent-turn
//!    `phase_window_bits` at all depths, paired with depth-0 monotonic [`MonotonicWallClock`] and
//!    depth `<= 1` physical absence decay (`depth >= 2` uses `ParentTurns` only).
//! 2. **Flagless freeze & RAM/SSD parity**: identical pre-step absence catch-up path for both
//!    LRU RAM hits and cold `.lmnkl` reloads, with unstepped guards suppressing false
//!    `ClockDrift` on first step.
//! 3. **Active state-bank driving**: updates `DormantSpaceState`'s `TraceBank`
//!    (`tick_decay`, `TraceBank::deposit`) in-step.
//! 4. **Problem-triggered on-demand `Timeless` consultation**: snapshots `KernelState` (`20 B`)
//!    before first step, skips `CrossBoundaryLink` completely on `PULSE_FLAG_NOMINAL_RETURN`, and on
//!    problem triggers consults non-unfolding targets without advancing their clocks before
//!    re-executing cleanly from the saved `KernelState` (`local_epoch += 1` strictly once).
//! 5. **Prior-epoch (`t - 1`) self-cognition & affine `Clearance<Commit>`**: projects self-excluded
//!    `t - 1` telemetry into `PORT_ROLE_TOPOLOGY_VIEW` ports and requires moving an affine
//!    `Clearance<Commit, JunctionMatchInfo>` for structural topology mutations.
//! 6. **Single read-only observation gateway ([`WholeView`])**: all external inspection of
//!    pulses, epoch headers, telemetry snapshots, pager residency, clocks, physical axis headroom,
//!    and write-only Mermaid diagrams routes strictly through [`Runtime::whole_view`] or
//!    [`Runtime::public_whole_view`].

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use liminika_core::TraceDeposit;
use liminika_kernel::{
    ContactLens, CrossKindTension, JunctionMatchInfo, JunctionPolicy, KernelDecision, KernelInput,
    KernelPolicy, KernelState, StepBudget, step_kernel_validated,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPath, BoundaryPulse, Clearance, Commit, LogicalEpoch, MAX_PORTS,
    PORT_OBS_FLAG_TIMELESS_SOURCE, PULSE_FLAG_CLOCK_DRIFT, PULSE_FLAG_CROSS_KIND_TENSION,
    PULSE_FLAG_EXTERIOR_ALERT, PULSE_FLAG_NOMINAL_RETURN, PULSE_FLAG_OBSERVED,
    PULSE_FLAG_POLICY_VETO, PULSE_FLAG_TIMELESS, PathBound, Pathless, PolicyTag, PortObservation,
    Q7_MAX, Q15_UNIT, TENSION_KIND_CLOCK_DRIFT, TemporalKind, TensionKind, propagate_upward,
};

use crate::broker::{AxisReading, BrokerClient, BrokerDecision, BrokerPolicy, ResourceBroker};
use crate::clock::{DecayUnitSec, HoldTicks, MonotonicWallClock, WallClockSec};
use crate::confinement::{BibaIntegrityPin, BroadcastProfile, PublicOnlyLockWitness};
use crate::frame_boundary::{
    FaultIsolatedGap, FaultIsolationRecord, HumanPersistentReleaseWitness, ResidencyReleaseReport,
    SpaceOperationalStatus,
};
use crate::observer_index::{
    DEFAULT_WARM_POOL_CAPACITY, ObserverIndex, PHASE_WINDOW_BITS, is_deviation_pulse,
};
use crate::overlay::{
    MAX_EPHEMERAL_OVERLAYS, OverlayError, OverlayHandle, OverlayPool, OverlaySpawnRequest,
    OverlayStepOutcome, OverlayStepParams, PromotedOverlayRecord,
};
use crate::pager::{
    DEFAULT_LRU_CAPACITY, ExecutorSlotHook, MIN_SIG_BAND_MATCHES, PageManager, PagerError,
    ResidencyTrace, UnfoldedChildOutcome, count_matching_bands,
};
use crate::state_store::{
    MAX_ABSENCE_TICKS, NoopStateStore, STATE_META_FLAG_EVER_CONFIDENTIAL,
    STATE_META_FLAG_LOCAL_ONLY, SpaceStateStore,
};
use crate::telemetry::AxisTelemetrySource;
use crate::telemetry_map::{
    MapTelemetryIndex, PulseVisibility, TelemetryPulseUpdate, TelemetryScope,
    is_pulse_public_eligible, is_space_public_eligible,
};
use crate::topology_graph::{ExecutorSlotId, GraphBlueprint, GraphError, SpaceId, TopologyGraph};
use crate::turn_tx::{
    PendingTelemetryUpdate, SingleSpaceExec, SpaceRollbackSnapshot, StepTxCtx,
    collect_active_input_taint, input_has_confidential_observation, rollback_space_turn,
    seed_all_timeless_anchors,
};
use crate::whole_view::{WholeView, WholeViewSources};

/// Compact, topology-aware probe parameters for bounded in-memory verification of a
/// [`Runtime`] without exposing `Lv.0`/`Lv.1` wire structs to thin outer shells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimulationProbe {
    /// Target space to step.
    pub focus_id: SpaceId,
    /// Query locality signature hint (`0` uses the target space's blueprint `locality_sig_hint`).
    pub query_sig: u32,
    /// Optional conflict intensity in Q0.7 (`0..=127`) injected on active ports.
    pub conflict_q7: u8,
    /// Inject `POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY` and `RESTRICT_LOCAL_ONLY |
    /// RESTRICT_NO_EGRESS` on the active read port.
    pub inject_secret: bool,
    /// Request an egress write against the first `egress_sink` port (or port `0` if none exists).
    pub request_egress: bool,
    /// Recursive hop budget (`1..=16`).
    pub hop_budget: u8,
    /// Synthetic wall-clock timestamp in UNIX seconds.
    pub now_unix_sec: WallClockSec,
}

/// Deterministic observable summary of a single [`Runtime::step_probe`] turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeStepReport {
    /// Target space stepped.
    pub focus_id: SpaceId,
    /// Whether the target space is statically marked `local_only`.
    pub is_local_only: bool,
    /// Whether `Lv.1` raised `PULSE_FLAG_POLICY_VETO` or `turn_taint_vetoed`.
    pub policy_vetoed: bool,
    /// Whether `Lv.1` raised `PULSE_FLAG_FAULT` on the focus or any unfolded child space.
    pub faulted: bool,
    /// Whether an egress write was authorized (`Action` clearance on an egress path/port).
    pub egress_authorized: bool,
    /// Whether the emitted pulse carries any secret or local-only policy tag / restriction.
    pub pulse_has_confidential_markers: bool,
    /// Resulting `pulse.tension_q7`.
    pub tension_q7: u8,
    /// Resulting `pulse.epoch_id` value.
    pub local_epoch: u32,
    /// Number of child spaces unfolded during this turn.
    pub unfolded_count: usize,
}

/// Borrowed request packet for one [`Runtime::step_space`] execution turn.
pub struct StepRequest<'a> {
    /// Focal space identifier to step.
    pub focus_id: SpaceId,
    /// Base `Lv.1` kernel observation packet.
    ///
    /// Fail-closed scope contract: `base_input.scope` is forwarded verbatim to locality-matched
    /// `Temporal` children during recursive unfolding so upper-port taint and `RESTRICT_*`
    /// assertions are never silently truncated. If `base_input.scope.active_mask()` sets any port
    /// bit `>= child.port_count`, `step_kernel` rejects the child fail-closed with
    /// `PULSE_FLAG_FAULT` and zero clearances. `Timeless` children never unfold and are unaffected.
    pub base_input: &'a KernelInput,
    /// Query 4x8-bit locality signature for zero-unfold child locality discovery.
    pub query_sig: u32,
    /// Live host telemetry source feeding `BoundBank`.
    pub telemetry: &'a dyn AxisTelemetrySource,
    /// Shared recursive hop budget bounding both child unfolds and on-demand cross-boundary links.
    pub hop_budget: &'a mut StepBudget,
    /// Current host wall-clock timestamp in UNIX seconds (observed at depth-0 gateway).
    pub now_unix_sec: WallClockSec,
}

/// Complete observable outcome emitted by [`Runtime::step_space`].
///
/// Intentionally non-`Copy` / non-`Clone` because [`Self::decision`] owns live affine
/// `Clearance<Action/Commit>` witnesses minted by `Lv.1`.
#[derive(Debug)]
pub struct StepOutcome {
    /// Full `Lv.1` kernel decision carrying live affine `Action`/`Commit` clearances.
    pub decision: KernelDecision,
    /// Final stamped `64 B` [`BoundaryPulse`] (including `parent_delta_epochs` and `space_tag`).
    pub pulse: BoundaryPulse,
    /// Resolved non-veto boundary tension for `focus_id`.
    pub tension: CrossKindTension,
    /// Macro spread in Q0.7 folded across competing locality-matched child subspaces (`0..=127`).
    pub macro_spread_q7: u8,
    /// Number of absence decay ticks applied to `focus_id` before stepping (`0..=255`).
    pub absence_ticks: u32,
    /// Number of non-unfolding `CrossBoundaryLink` targets consulted on demand (`0` on nominal).
    pub timeless_links_consulted: usize,
    /// Outcomes of matching `Temporal` child subspaces unfolded during this turn.
    pub unfolded_children: Vec<UnfoldedChildOutcome>,
    /// Number of dormant child spaces skipped without unfolding (`0 CPU`).
    pub dormant_skipped: usize,
    /// Number of LRU evictions performed during this turn.
    pub evictions: usize,
    /// Remaining [`StepBudget`] hops at turn completion.
    pub budget_remaining: u8,
    /// Current depth-0 monotonic relative physical-second epoch.
    pub physical_sec_epoch: u32,
    /// `true` when `focus_id` deposited a new or refreshed entry into its `TraceBank`.
    pub trace_deposited: bool,
    /// Spaces evicted from LRU during this turn (in eviction order).
    pub evicted_spaces: Vec<SpaceId>,
    /// Opaque executor slot handles evicted during this turn.
    pub evicted_slots: Vec<ExecutorSlotId>,
    /// Opaque executor slot handles activated or refreshed during this turn.
    pub activated_slots: Vec<ExecutorSlotId>,
}

/// Structured fail-closed error returned by [`Runtime`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeError {
    /// Underlying [`PageManager`] / graph / state store / slot hook error.
    Pager(PagerError),
    /// Space targeted by [`Runtime::seed_timeless_pulse`] is not `TemporalKind::Timeless`.
    NotTimelessSpace(SpaceId),
    /// Seeded `BoundaryPulse` failed `Lv.0` invariant validation.
    InvalidSeedPulse,
    /// Configured [`BrokerPolicy`] failed validation.
    InvalidBrokerPolicy,
    /// Confidential or egress-blocking input/seed targeted a portable (`!is_local_only`) space,
    /// rejected fail-closed before mutating clocks, telemetry, or residency.
    ConfidentialInputInPortableSpace(SpaceId),
    /// Target space is latched in `Suspended(FaultIsolated)` after emitting `Lacuna::Undefined`
    /// and cannot resume until explicitly reset via [`Runtime::reset_fault_isolation`].
    SpaceFaultIsolated(SpaceId),
    /// Irreversible `PublicOnly` broadcast lockout is active; confined spaces, confidential
    /// pulses, and non-public topology mutations are denied fail-closed.
    BroadcastLockoutActive(SpaceId),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pager(e) => write!(f, "domain runtime pager error: {e}"),
            Self::NotTimelessSpace(id) => {
                write!(f, "space {} is not TemporalKind::Timeless", id.0)
            }
            Self::InvalidSeedPulse => {
                f.write_str("seeded timeless BoundaryPulse failed invariants")
            }
            Self::InvalidBrokerPolicy => f.write_str("broker policy failed invariant validation"),
            Self::ConfidentialInputInPortableSpace(id) => write!(
                f,
                "portable space {} rejected confidential or egress-blocking input",
                id.0
            ),
            Self::SpaceFaultIsolated(id) => write!(
                f,
                "space {} is suspended under fault isolation until explicitly reset",
                id.0
            ),
            Self::BroadcastLockoutActive(id) => write!(
                f,
                "space {} operation denied while irreversible broadcast lockout is active",
                id.0
            ),
        }
    }
}

impl std::error::Error for RuntimeError {}

impl From<PagerError> for RuntimeError {
    fn from(e: PagerError) -> Self {
        Self::Pager(e)
    }
}

impl From<GraphError> for RuntimeError {
    fn from(e: GraphError) -> Self {
        Self::Pager(PagerError::Graph(e))
    }
}

const MAX_CRITICAL_FAULT_EVENTS: usize = 64;

/// Single authoritative runtime gateway integrating paging, epoch clocks, resource arbitration,
/// release lifecycle, fault-isolation latching, and prior-epoch typed telemetry.
pub struct Runtime {
    pub(crate) pager: PageManager,
    pub(crate) observer_index: ObserverIndex,
    broker: ResourceBroker,
    physical_clock: MonotonicWallClock,
    pub(crate) telemetry_index: MapTelemetryIndex,
    pub(crate) overlay_pool: OverlayPool,
    pub(crate) macro_epoch: LogicalEpoch,
    session_lease_epoch: u64,
    base_local_epoch: u64,
    public_only_lock: Option<PublicOnlyLockWitness>,
    pub(crate) fault_isolated: BTreeMap<SpaceId, FaultIsolationRecord>,
    critical_fault_log: Vec<FaultIsolatedGap>,
}

impl Runtime {
    /// Minimal public-only, zero-disk in-memory runtime facade (`ScopeFrame::PublicOnly` +
    /// [`NoopStateStore`] + affine [`PublicOnlyLockWitness`]).
    ///
    /// Rejects any blueprint containing a `local_only` or confidentially tainted space fail-closed.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if blueprint validation fails or any space is non-public.
    pub fn new_public_in_memory(blueprint: &GraphBlueprint) -> Result<Self, RuntimeError> {
        let mut rt = Self::new(
            blueprint,
            Box::new(NoopStateStore::new()),
            DEFAULT_LRU_CAPACITY,
            DecayUnitSec::DISABLED,
            WallClockSec::new(0),
        )?;
        for idx in 0..rt.pager.graph().len() {
            let sid = SpaceId(idx as u32);
            if let Some(node) = rt.pager.graph().node(sid)
                && !is_space_public_eligible(
                    node.is_local_only,
                    node.transitive_tags,
                    node.transitive_restrict,
                )
            {
                return Err(RuntimeError::ConfidentialInputInPortableSpace(sid));
            }
        }
        let pub_crc = rt.pager.graph().public_base_crc32();
        rt.public_only_lock = Some(PublicOnlyLockWitness::new(rt.macro_epoch.raw(), pub_crc));
        Ok(rt)
    }

    /// Constructs a [`Runtime`] using [`DEFAULT_LRU_CAPACITY`] (`8`) from a declarative
    /// [`GraphBlueprint`].
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if blueprint validation or static taint auditing fails.
    pub fn with_default_lru(
        blueprint: &GraphBlueprint,
        store: Box<dyn SpaceStateStore>,
        default_decay: DecayUnitSec,
        origin_unix_sec: WallClockSec,
    ) -> Result<Self, RuntimeError> {
        Self::new(
            blueprint,
            store,
            DEFAULT_LRU_CAPACITY,
            default_decay,
            origin_unix_sec,
        )
    }

    /// Constructs a [`Runtime`] from a declarative [`GraphBlueprint`], initializing all
    /// `Timeless` spaces with non-empty anchor pulses so first-turn cross-boundary consultations
    /// never miss.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if blueprint validation or static taint auditing fails.
    pub fn new(
        blueprint: &GraphBlueprint,
        store: Box<dyn SpaceStateStore>,
        lru_capacity: usize,
        default_decay: DecayUnitSec,
        origin_unix_sec: WallClockSec,
    ) -> Result<Self, RuntimeError> {
        let mut pager = PageManager::from_blueprint(blueprint, store, lru_capacity, default_decay)?;
        let space_count = pager.graph().len();
        let observer_index = ObserverIndex::for_graph(pager.graph(), DEFAULT_WARM_POOL_CAPACITY);
        let default_broker_policy = BrokerPolicy {
            pressure_enter_headroom_q7: 32,
            pressure_exit_headroom_q7: 64,
            evict_hold: HoldTicks::new(2),
            suspend_hold: HoldTicks::new(4),
            restore_hold: HoldTicks::new(2),
        };
        let broker =
            ResourceBroker::new(default_broker_policy).ok_or(RuntimeError::InvalidBrokerPolicy)?;
        let physical_clock = MonotonicWallClock::new(origin_unix_sec);
        let telemetry_index = MapTelemetryIndex::new(space_count);
        let overlay_pool = OverlayPool::new(MAX_EPHEMERAL_OVERLAYS);

        seed_all_timeless_anchors(&mut pager);

        Ok(Self {
            pager,
            observer_index,
            broker,
            physical_clock,
            telemetry_index,
            overlay_pool,
            macro_epoch: LogicalEpoch::ZERO,
            session_lease_epoch: 0,
            base_local_epoch: 0,
            public_only_lock: None,
            fault_isolated: BTreeMap::new(),
            critical_fault_log: Vec::new(),
        })
    }

    /// Returns `true` when this runtime has irreversibly latched the strict `PublicOnly` lock
    /// witness ([`Self::new_public_in_memory`] or [`Self::lock_broadcast_profile`]).
    #[inline(always)]
    #[must_use]
    pub fn is_public_only_locked(&self) -> bool {
        self.public_only_lock.is_some()
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn public_only_lock_witness(&self) -> Option<&PublicOnlyLockWitness> {
        self.public_only_lock.as_ref()
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn current_biba_pin(&self) -> BibaIntegrityPin {
        BibaIntegrityPin::capture(
            self.pager.graph().public_base_crc32(),
            self.telemetry_index.public_macro_epoch().raw(),
        )
    }

    /// Irreversibly latches `PublicOnly` broadcast confinement for the remainder of this
    /// [`Runtime`]'s lifetime, zero-scrubbing all active ephemeral overlays and releasing RAM
    /// residency of every non-public space (disk slots remain intact).
    ///
    /// Monotonic one-way latch: no unlock API exists on [`Runtime`] or [`BroadcastProfile`].
    #[must_use]
    pub fn lock_broadcast_profile(&mut self) -> BroadcastProfile {
        let pub_crc = self.pager.graph().public_base_crc32();
        if self.public_only_lock.is_none() {
            self.public_only_lock =
                Some(PublicOnlyLockWitness::new(self.macro_epoch.raw(), pub_crc));
        }
        self.overlay_pool.clear_all();
        let space_count = self.pager.graph().len();
        for idx in 0..space_count {
            let sid = SpaceId(idx as u32);
            let is_public = self.pager.graph().node(sid).is_some_and(|n| {
                is_space_public_eligible(n.is_local_only, n.transitive_tags, n.transitive_restrict)
            });
            if !is_public {
                let _ = self.pager.release_residency(sid);
            }
        }
        let locked_macro = self.public_only_lock.as_ref().map_or(
            self.macro_epoch.raw(),
            PublicOnlyLockWitness::base_macro_epoch,
        );
        BroadcastProfile::new(
            pub_crc,
            self.telemetry_index.public_macro_epoch().raw(),
            locked_macro,
        )
    }

    /// Returns the monotonic `session_lease_epoch` incremented on every residency/persistent
    /// release.
    #[inline(always)]
    #[must_use]
    pub const fn session_lease_epoch(&self) -> u64 {
        self.session_lease_epoch
    }

    /// Returns the monotonic `base_local_epoch` incremented whenever a parent space is released,
    /// invalidating dependent child caches immediately.
    #[inline(always)]
    #[must_use]
    pub const fn base_local_epoch(&self) -> u64 {
        self.base_local_epoch
    }

    /// Returns the current operational status ([`SpaceOperationalStatus::Active`] or
    /// [`SpaceOperationalStatus::Suspended`]) of `space_id`.
    #[must_use]
    pub fn space_operational_status(&self, space_id: SpaceId) -> SpaceOperationalStatus {
        match self.fault_isolated.get(&space_id) {
            Some(&rec) => SpaceOperationalStatus::Suspended(rec),
            None => SpaceOperationalStatus::Active,
        }
    }

    /// Explicitly clears a `Suspended(FaultIsolated)` latch on `space_id`, returning `true` if
    /// the space was previously latched.
    pub fn reset_fault_isolation(&mut self, space_id: SpaceId) -> bool {
        self.fault_isolated.remove(&space_id).is_some()
    }

    /// Returns the bounded critical-channel log of [`FaultIsolatedGap`] events emitted via
    /// [`crate::FrameBoundary::adapter_undefined_fault`].
    #[inline(always)]
    #[must_use]
    pub fn critical_fault_events(&self) -> &[FaultIsolatedGap] {
        &self.critical_fault_log
    }

    /// Releases active RAM residency for `space_id`, zero-scrubbing its [`crate::DormantSpaceState`]
    /// while leaving any persisted `.lmnkl` disk slot intact (`Residency Release`, autonomous
    /// safe). Advances `session_lease_epoch` (and `base_local_epoch` if `space_id` has children).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if `space_id` is unknown.
    pub fn release_residency(
        &mut self,
        space_id: SpaceId,
    ) -> Result<ResidencyReleaseReport, RuntimeError> {
        let was_resident = self.pager.release_residency(space_id)?;
        self.session_lease_epoch = self.session_lease_epoch.saturating_add(1);
        if self.pager.has_children(space_id) {
            self.base_local_epoch = self.base_local_epoch.saturating_add(1);
        }
        Ok(ResidencyReleaseReport {
            space_id,
            was_resident,
            session_lease_epoch: self.session_lease_epoch,
            base_local_epoch: self.base_local_epoch,
            disk_preserved: true,
        })
    }

    /// Permanently erases both RAM residency and persisted `.lmnkl` state for `witness.space_id()`,
    /// consuming an affine human-authorized [`HumanPersistentReleaseWitness`] (`Persistent
    /// Release`). Advances `session_lease_epoch` (and `base_local_epoch` if parent).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if `space_id` is unknown or backing-store deletion fails.
    pub fn release_persistent(
        &mut self,
        witness: HumanPersistentReleaseWitness,
    ) -> Result<ResidencyReleaseReport, RuntimeError> {
        let space_id = witness.space_id();
        let _issued = witness.issued_epoch();
        let was_resident = self.pager.release_residency(space_id)?;
        self.pager.delete_persisted_state(space_id)?;
        self.fault_isolated.remove(&space_id);
        self.session_lease_epoch = self.session_lease_epoch.saturating_add(1);
        if self.pager.has_children(space_id) {
            self.base_local_epoch = self.base_local_epoch.saturating_add(1);
        }
        Ok(ResidencyReleaseReport {
            space_id,
            was_resident,
            session_lease_epoch: self.session_lease_epoch,
            base_local_epoch: self.base_local_epoch,
            disk_preserved: false,
        })
    }

    /// Executes a public-only probe turn and strips the macro [`BoundaryPath`] before returning a
    /// path-free [`Pathless<BoundaryPulse>`] suitable for physical/external emission.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if `req.focus_id` is unknown, fault-isolated, or receives
    /// confidential input in a public space.
    pub fn step_public_pathless(
        &mut self,
        req: StepRequest<'_>,
    ) -> Result<Pathless<BoundaryPulse>, RuntimeError> {
        let focus = req.focus_id;
        let outcome = self.step_space(req, None)?;
        let path = BoundaryPath::root()
            .push(
                focus.0 as u16,
                outcome.pulse.lacuna(),
                outcome.pulse.source_port_mask,
            )
            .unwrap_or_else(BoundaryPath::root);
        Ok(PathBound::new(path, outcome.pulse).strip_path())
    }

    pub(crate) fn ensure_space_exists(&self, space_id: SpaceId) -> Result<(), RuntimeError> {
        if self.pager.graph().node(space_id).is_none() {
            return Err(RuntimeError::Pager(PagerError::UnknownSpace(space_id)));
        }
        Ok(())
    }

    pub(crate) fn latch_fault_isolated(
        &mut self,
        space_id: SpaceId,
        record: FaultIsolationRecord,
        gap: FaultIsolatedGap,
    ) {
        self.fault_isolated.insert(space_id, record);
        if self.critical_fault_log.len() >= MAX_CRITICAL_FAULT_EVENTS {
            self.critical_fault_log.remove(0);
        }
        self.critical_fault_log.push(gap);
    }

    /// Configures a custom [`BrokerPolicy`] on the owned [`ResourceBroker`].
    ///
    /// # Errors
    /// Returns [`RuntimeError::InvalidBrokerPolicy`] if `policy` fails validation.
    pub fn with_broker_policy(mut self, policy: BrokerPolicy) -> Result<Self, RuntimeError> {
        self.broker = ResourceBroker::new(policy).ok_or(RuntimeError::InvalidBrokerPolicy)?;
        Ok(self)
    }

    /// Configures maximum locality-matched children unfolded per parent turn (`>= 1`).
    pub fn set_max_unfolds_per_parent(&mut self, max_unfolds: usize) {
        self.pager.set_max_unfolds_per_parent(max_unfolds);
    }

    /// Explicitly seeds or updates the dormant anchor [`BoundaryPulse`] for a
    /// [`TemporalKind::Timeless`] space (strictly preserving `epoch_id == LogicalEpoch::ZERO`
    /// and `PULSE_FLAG_TIMELESS`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if `space_id` is unknown, not `Timeless`, or `pulse` fails
    /// `Lv.0` invariant validation.
    pub fn seed_timeless_pulse(
        &mut self,
        space_id: SpaceId,
        mut pulse: BoundaryPulse,
    ) -> Result<(), RuntimeError> {
        let node = self
            .pager
            .graph()
            .node(space_id)
            .ok_or(PagerError::UnknownSpace(space_id))?;
        if node.temporal_kind != TemporalKind::Timeless {
            return Err(RuntimeError::NotTimelessSpace(space_id));
        }
        let space_public = is_space_public_eligible(
            node.is_local_only,
            node.transitive_tags,
            node.transitive_restrict,
        );
        if self.is_public_only_locked() && (!space_public || !is_pulse_public_eligible(&pulse)) {
            return Err(RuntimeError::BroadcastLockoutActive(space_id));
        }
        if !node.is_local_only && !is_pulse_public_eligible(&pulse) {
            return Err(RuntimeError::ConfidentialInputInPortableSpace(space_id));
        }
        pulse.epoch_id = LogicalEpoch::ZERO;
        pulse.parent_delta_epochs = 0;
        pulse.space_tag = node.space_tag;
        pulse.pulse_flags |= PULSE_FLAG_TIMELESS;
        if !pulse.validate_invariants() {
            return Err(RuntimeError::InvalidSeedPulse);
        }
        self.pager.dynamic_mut().seed_dormant_pulse(space_id, pulse);
        Ok(())
    }

    /// Executes one full domain turn rooted at `req.focus_id` with unified RAM/disk absence
    /// catch-up, in-step `TraceBank` execution, prior-epoch (`t - 1`) self-map
    /// injection, and problem-triggered on-demand `Timeless` cross-boundary consultation.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if `focus_id` is unknown, `.lmnkl` reload fails closed, or
    /// an executor slot hook fails.
    pub fn step_space(
        &mut self,
        req: StepRequest<'_>,
        hook: Option<&mut dyn ExecutorSlotHook>,
    ) -> Result<StepOutcome, RuntimeError> {
        // Phase 0 read-only pre-validation before any clock, observer, or residency mutation.
        if self.fault_isolated.contains_key(&req.focus_id) {
            return Err(RuntimeError::SpaceFaultIsolated(req.focus_id));
        }
        let focus_node = *self
            .pager
            .graph()
            .node(req.focus_id)
            .ok_or(RuntimeError::Pager(PagerError::UnknownSpace(req.focus_id)))?;
        if self.pager.cold_spec(req.focus_id).is_none()
            || self
                .pager
                .graph()
                .validated_topology_owned(req.focus_id)
                .is_none()
        {
            return Err(RuntimeError::Pager(PagerError::UnknownSpace(req.focus_id)));
        }
        let turn_input_confidential = input_has_confidential_observation(req.base_input);
        if self.is_public_only_locked()
            && !is_space_public_eligible(
                focus_node.is_local_only,
                focus_node.transitive_tags,
                focus_node.transitive_restrict,
            )
        {
            return Err(RuntimeError::BroadcastLockoutActive(req.focus_id));
        }
        if turn_input_confidential && !focus_node.is_local_only {
            return Err(RuntimeError::ConfidentialInputInPortableSpace(req.focus_id));
        }

        let prev_clock = self.physical_clock;
        let prev_hop_budget = *req.hop_budget;
        let (physical_sec_epoch, _delta_phys) = self.physical_clock.observe(req.now_unix_sec);
        let turn_macro_epoch = self.macro_epoch.next();
        let mut ctx = StepTxCtx {
            base_input: req.base_input,
            query_sig: req.query_sig,
            telemetry: req.telemetry,
            hop_budget: req.hop_budget,
            prev_hop_budget,
            now_unix_sec: req.now_unix_sec,
            turn_macro_epoch,
            turn_input_confidential,
            pending_parent_epochs: Vec::new(),
            protected_spaces: Vec::new(),
            uncommitted_spaces: Vec::new(),
            newly_loaded_spaces: Vec::new(),
            unfolded: Vec::new(),
            dormant_skipped: 0,
            trace: ResidencyTrace::default(),
            pending_telemetry: Vec::new(),
            rollback_log: Vec::new(),
            hydrated_headers: Vec::new(),
            hydrated_pulses: Vec::new(),
            hook,
        };

        let step_result = self
            .step_space_recursive(req.focus_id, 0, &mut ctx)
            .and_then(|exec| {
                self.pager
                    .flush_deferred_evictions(&ctx.trace.deferred_uncommitted_flushes)?;
                Ok(exec)
            });

        let focus_exec = match step_result {
            Ok(exec) => exec,
            Err(err) => {
                rollback_space_turn(
                    &mut self.physical_clock,
                    prev_clock,
                    &mut self.observer_index,
                    &mut self.pager,
                    ctx,
                );
                return Err(err);
            }
        };

        // Commit turn `t` telemetry, heartbeat-resistant deviation window, & macro clock
        // atomically only after the entire recursive step succeeded, then latch into the
        // prior-epoch (`t - 1`) snapshot for turn `t + 1`.
        let mut public_deviating = Vec::new();
        let mut confined_deviating = Vec::new();
        for upd in ctx.pending_telemetry {
            if is_deviation_pulse(&upd.pulse) {
                if upd.visibility == PulseVisibility::Public
                    && !self.observer_index.is_confined_space(upd.space_id)
                {
                    public_deviating.push(upd.space_id);
                } else {
                    confined_deviating.push(upd.space_id);
                }
            }
            self.telemetry_index.record_pulse(TelemetryPulseUpdate {
                space_id: upd.space_id,
                subtree_root: upd.subtree_root,
                temporal_kind: upd.temporal_kind,
                pulse: &upd.pulse,
                macro_spread_q7: upd.macro_spread_q7,
                visibility: upd.visibility,
                policy_tag: upd.policy_tag,
                restrict_mask: upd.restrict_mask,
            });
        }
        self.observer_index
            .record_deviation_turn(&public_deviating, &confined_deviating);
        self.macro_epoch = turn_macro_epoch;
        self.telemetry_index.commit_epoch(self.macro_epoch);

        let pulse = focus_exec.decision.pulse;
        let tension = focus_exec.decision.tension();
        Ok(StepOutcome {
            decision: focus_exec.decision,
            pulse,
            tension,
            macro_spread_q7: focus_exec.macro_spread_q7,
            absence_ticks: focus_exec.absence_ticks,
            timeless_links_consulted: focus_exec.timeless_links_consulted,
            unfolded_children: ctx.unfolded,
            dormant_skipped: ctx.dormant_skipped,
            evictions: ctx.trace.evictions,
            budget_remaining: ctx.hop_budget.remaining(),
            physical_sec_epoch,
            trace_deposited: focus_exec.trace_deposited,
            evicted_spaces: ctx.trace.evicted_spaces,
            evicted_slots: ctx.trace.evicted_slots,
            activated_slots: ctx.trace.activated_slots,
        })
    }

    /// Atomically replaces the active [`TopologyGraph`] **only** after consuming an affine `Lv.1`
    /// [`Clearance<Commit, JunctionMatchInfo>`] by value.
    ///
    /// Flushes dirty persistent state, notifies `hook` of resident slot evictions, rebuilds
    /// `ObserverIndex` and `MapTelemetryIndex` for the new graph, and re-seeds `Timeless` anchors.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if clearance validation, new blueprint auditing, or flush
    /// fails.
    pub fn commit_topology_mutation(
        &mut self,
        clearance: Clearance<Commit, JunctionMatchInfo>,
        next_blueprint: &GraphBlueprint,
        default_decay_unit: DecayUnitSec,
        hook: Option<&mut (dyn ExecutorSlotHook + '_)>,
    ) -> Result<(), RuntimeError> {
        if self.is_public_only_locked() {
            for (idx, sp) in next_blueprint.spaces.iter().enumerate() {
                let mut agg_tags = PolicyTag::NONE;
                let mut agg_restrict = 0u8;
                let p_limit = (sp.topology.port_count as usize).min(MAX_PORTS);
                for port in sp.topology.ports.iter().take(p_limit) {
                    agg_tags = agg_tags.union(port.policy_tag);
                    agg_restrict = propagate_upward(agg_restrict, port.restrict_mask);
                }
                if !is_space_public_eligible(sp.is_local_only, agg_tags, agg_restrict) {
                    return Err(RuntimeError::BroadcastLockoutActive(SpaceId(idx as u32)));
                }
            }
        }
        self.pager.commit_graph_mutation_impl(
            clearance,
            next_blueprint,
            default_decay_unit,
            hook,
        )?;
        let space_count = self.pager.graph().len();
        self.observer_index =
            ObserverIndex::for_graph(self.pager.graph(), DEFAULT_WARM_POOL_CAPACITY);
        self.telemetry_index = MapTelemetryIndex::new(space_count);
        self.overlay_pool.clear_all();
        seed_all_timeless_anchors(&mut self.pager);
        Ok(())
    }

    /// Spawns a bounded `local_only` ephemeral overlay anchored to an existing `local_only` space
    /// when local-plane [`crate::BoundaryStrain`] meets `req.min_strain_threshold`.
    ///
    /// Never mutates immutable [`TopologyGraph`], `public_plane`, `public_macro_epoch`, or backing
    /// [`SpaceStateStore`] persistence. Stamps an orthogonal [`BibaIntegrityPin`] binding the
    /// handle to `(public_base_crc32, public_macro_epoch)`.
    ///
    /// # Errors
    /// Returns [`OverlayError`] if broadcast lockout is active, the anchor space is unknown,
    /// not `local_only`, fault-isolated, local strain is below threshold, or the pool is full.
    pub fn spawn_ephemeral_overlay(
        &mut self,
        req: OverlaySpawnRequest,
    ) -> Result<OverlayHandle, OverlayError> {
        if self.is_public_only_locked() {
            return Err(OverlayError::BroadcastLockoutActive);
        }
        if self.fault_isolated.contains_key(&req.anchor_space) {
            return Err(OverlayError::AnchorFaultIsolated(req.anchor_space));
        }
        let cold = self
            .pager
            .cold_spec(req.anchor_space)
            .ok_or(OverlayError::UnknownAnchorSpace(req.anchor_space))?;
        let local_strain = self
            .telemetry_index
            .live_strain(TelemetryScope::LocalInclusive);
        let prior_epoch = self
            .telemetry_index
            .prior_epoch_snapshot(TelemetryScope::LocalInclusive)
            .completed_epoch;
        let biba_pin = self.current_biba_pin();
        self.overlay_pool.spawn(
            self.pager.graph(),
            local_strain,
            cold.bound_specs,
            prior_epoch,
            biba_pin,
            req,
        )
    }

    /// Steps one active `local_only` ephemeral overlay against its anchor's immutable
    /// [`liminika_kernel::ValidatedTopology`] and committed prior-epoch (`t - 1`) `observes`
    /// telemetry without touching `TopologyGraph`, `PageManager`, `public_plane`, or disk storage.
    ///
    /// Automatically invokes zero-residue `delete_state` if [`liminika_kernel::EnergyTrace`]
    /// decays to `0` on this step.
    ///
    /// # Errors
    /// Returns [`OverlayError`] if broadcast lockout is active, `handle`'s [`BibaIntegrityPin`]
    /// disagrees with `(public_base_crc32, public_macro_epoch)`, the anchor is fault-isolated, or
    /// `handle` is stale.
    pub fn step_ephemeral_overlay(
        &mut self,
        handle: OverlayHandle,
        base_input: &KernelInput,
        telemetry: &dyn AxisTelemetrySource,
    ) -> Result<OverlayStepOutcome, OverlayError> {
        if self.is_public_only_locked() {
            return Err(OverlayError::BroadcastLockoutActive);
        }
        let current_pin = self.current_biba_pin();
        let anchor_space = self.overlay_pool.anchor_of(handle, current_pin)?;
        if self.fault_isolated.contains_key(&anchor_space) {
            return Err(OverlayError::AnchorFaultIsolated(anchor_space));
        }
        let node = *self
            .pager
            .graph()
            .node(anchor_space)
            .ok_or(OverlayError::UnknownAnchorSpace(anchor_space))?;
        let validated_topology = self
            .pager
            .graph()
            .validated_topology_owned(anchor_space)
            .ok_or(OverlayError::UnknownAnchorSpace(anchor_space))?;
        let cold = self
            .pager
            .cold_spec(anchor_space)
            .ok_or(OverlayError::UnknownAnchorSpace(anchor_space))?;
        let prior_view_obs = self
            .telemetry_index
            .project_topology_view_observation(anchor_space, TelemetryScope::LocalInclusive);
        let prior_epoch = self
            .telemetry_index
            .prior_epoch_snapshot(TelemetryScope::LocalInclusive)
            .completed_epoch;

        self.overlay_pool.step_overlay(
            handle,
            current_pin,
            OverlayStepParams {
                topology: validated_topology.as_ref(),
                bound_specs: cold.bound_specs,
                residual: cold.residual,
                space_tag: node.space_tag,
                base_input,
                telemetry,
                prior_view_obs,
                prior_epoch,
            },
        )
    }

    /// Applies one non-stalling [`liminika_kernel::EnergyTrace`] decay tick to every active
    /// unpromoted overlay, invoking zero-residue `delete_state` on any overlay that reaches `0`
    /// and returning the exact count expired.
    pub fn tick_ephemeral_overlay_decay(&mut self) -> usize {
        self.overlay_pool.decay_all()
    }

    /// Explicitly scrubs and removes all transient state for `handle`, advancing its slot
    /// generation so subsequent accesses fail closed with [`OverlayError::StaleHandle`].
    ///
    /// # Errors
    /// Returns [`OverlayError`] if broadcast lockout is active, `handle` belongs to a foreign
    /// graph (`public_base_crc32` mismatch), or `handle` is stale.
    pub fn delete_ephemeral_overlay_state(
        &mut self,
        handle: OverlayHandle,
    ) -> Result<(), OverlayError> {
        if self.is_public_only_locked() {
            return Err(OverlayError::BroadcastLockoutActive);
        }
        let current_pin = self.current_biba_pin();
        self.overlay_pool.delete_state(handle, current_pin)
    }

    /// Promotes an active `local_only` ephemeral overlay into the local-only promoted ledger
    /// **only** after consuming an affine, epoch-bound `Lv.1`
    /// [`Clearance<Commit, JunctionMatchInfo>`] free of `UNTRUSTED_IN` and `RESTRICT_EPHEMERAL`,
    /// and verifying exact [`BibaIntegrityPin`] parity.
    ///
    /// Error-atomic: any failed quarantine or integrity-pin check leaves the overlay slot
    /// untouched. On success, the promoted record remains strictly `local_only` and the transient
    /// slot is scrubbed via `delete_state`.
    ///
    /// # Errors
    /// Returns [`OverlayError`] on broadcast lockout, Biba pin mismatch, stale handle, decayed
    /// overlay, fault-isolated anchor, or invalid/mismatched clearance.
    pub fn promote_ephemeral_overlay(
        &mut self,
        handle: OverlayHandle,
        clearance: Clearance<Commit, JunctionMatchInfo>,
        expected_epoch: LogicalEpoch,
    ) -> Result<PromotedOverlayRecord, OverlayError> {
        if self.is_public_only_locked() {
            return Err(OverlayError::BroadcastLockoutActive);
        }
        let current_pin = self.current_biba_pin();
        let anchor_space = self.overlay_pool.anchor_of(handle, current_pin)?;
        if self.fault_isolated.contains_key(&anchor_space) {
            return Err(OverlayError::AnchorFaultIsolated(anchor_space));
        }
        self.overlay_pool.promote(
            self.pager.graph(),
            handle,
            current_pin,
            clearance,
            expected_epoch,
            self.macro_epoch,
        )
    }

    /// Returns `true` if any ephemeral overlay slot currently retains live transient state in RAM.
    #[inline]
    #[must_use]
    pub(crate) fn has_ephemeral_overlay_residue(&self) -> bool {
        self.overlay_pool.has_transient_residue()
    }

    /// Arbitrates elastic capacity across competing domains through the owned [`ResourceBroker`]
    /// using live [`ObserverIndex`] recency and the current macro epoch.
    pub fn arbitrate_resources<D: BrokerClient>(
        &mut self,
        readings: &[AxisReading],
        domains: &mut [D],
    ) -> BrokerDecision {
        self.broker
            .arbitrate_tick(readings, domains, &self.observer_index, self.macro_epoch)
    }

    /// Flushes all dirty resident spaces to the backing [`SpaceStateStore`].
    ///
    /// # Errors
    /// Returns [`RuntimeError`] in ephemeral mode or on backing store I/O failure.
    pub fn flush_all(&mut self) -> Result<usize, RuntimeError> {
        Ok(self.pager.flush_all()?)
    }

    /// Borrows the immutable structural [`TopologyGraph`] for trusted host/adapter wiring.
    ///
    /// All telemetry, epoch-header, pulse, pager occupancy, clock, and Mermaid inspection must route
    /// strictly through [`Self::whole_view`] or [`Self::public_whole_view`].
    #[inline(always)]
    #[must_use]
    pub fn graph(&self) -> &Arc<TopologyGraph> {
        self.pager.graph()
    }

    /// Borrows the live [`crate::state_store::DormantSpaceState`] of `id` when currently resident
    /// in the LRU working set and authorized by `scope` (`None` when dormant or hidden by `scope`).
    #[must_use]
    pub fn resident_state(
        &self,
        id: SpaceId,
        scope: TelemetryScope,
    ) -> Option<&crate::state_store::DormantSpaceState> {
        let effective_scope = if self.is_public_only_locked() {
            TelemetryScope::PublicOnly
        } else {
            scope
        };
        let node = self.pager.graph().node(id)?;
        let res = self.pager.resident_state(id)?;
        if effective_scope == TelemetryScope::PublicOnly
            && (!is_space_public_eligible(
                node.is_local_only,
                node.transitive_tags,
                node.transitive_restrict,
            ) || res.has_confidential_markers())
        {
            return None;
        }
        Some(res)
    }

    /// Projects a zero-copy, visibility-scoped read-only [`WholeView`] unifying structural
    /// topology, temporal/tension telemetry, epoch headers, residency state, and physical axis
    /// headroom.
    ///
    /// While [`Self::is_public_only_locked`] holds, `scope` is unconditionally clamped to
    /// [`TelemetryScope::PublicOnly`].
    #[inline(always)]
    #[must_use]
    pub fn whole_view(&self, scope: TelemetryScope) -> WholeView<'_> {
        let effective_scope = if self.is_public_only_locked() {
            TelemetryScope::PublicOnly
        } else {
            scope
        };
        WholeView::new(
            effective_scope,
            WholeViewSources {
                pager: &self.pager,
                observer_index: &self.observer_index,
                telemetry_index: &self.telemetry_index,
                axis_telemetry: self.broker.telemetry_snapshot(),
                overlay_pool: &self.overlay_pool,
                macro_epoch: self.macro_epoch,
                physical_clock: &self.physical_clock,
            },
        )
    }

    /// Projects a strictly [`TelemetryScope::PublicOnly`] zero-copy read-only [`WholeView`].
    #[inline(always)]
    #[must_use]
    pub fn public_whole_view(&self) -> WholeView<'_> {
        self.whole_view(TelemetryScope::PublicOnly)
    }

    fn step_space_recursive(
        &mut self,
        space_id: SpaceId,
        depth: u8,
        ctx: &mut StepTxCtx<'_, '_>,
    ) -> Result<SingleSpaceExec, RuntimeError> {
        if self.fault_isolated.contains_key(&space_id) {
            return Err(RuntimeError::SpaceFaultIsolated(space_id));
        }
        let (self_is_temporal, self_is_local_only) = self
            .pager
            .graph()
            .node(space_id)
            .map_or((false, false), |n| {
                (n.temporal_kind == TemporalKind::Temporal, n.is_local_only)
            });
        let children: Vec<SpaceId> = self.pager.graph().children(space_id).to_vec();
        let mut resonant_candidates: Vec<(SpaceId, u8, u8)> = Vec::new();
        for child_id in children {
            let Some(child_node) = self.pager.graph().node(child_id) else {
                continue;
            };
            // Timeless spaces are passive and never unfold during concrete temporal recursion.
            if child_node.temporal_kind == TemporalKind::Timeless {
                ctx.dormant_skipped += 1;
                continue;
            }
            // Two-zone confinement barrier: a portable parent never unfolds a `local_only` child
            // (so confidential child pulses never fold upward into a portable parent space).
            if !self_is_local_only && child_node.is_local_only {
                ctx.dormant_skipped += 1;
                continue;
            }
            let dormant_sig = self
                .pager
                .dynamic()
                .pulse(child_id)
                .map_or(0, |p| p.locality_sig);
            let bands_hint = count_matching_bands(ctx.query_sig, child_node.locality_sig_hint);
            let bands_pulse = if dormant_sig == 0 {
                0
            } else {
                count_matching_bands(ctx.query_sig, dormant_sig)
            };
            let best_bands = bands_hint.max(bands_pulse);
            if best_bands >= MIN_SIG_BAND_MATCHES {
                resonant_candidates.push((child_id, child_node.parent_port, best_bands));
            } else {
                ctx.dormant_skipped += 1;
            }
        }

        resonant_candidates.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

        // Compute macro multi-space competition spread across competing child subspaces (`0..=127`).
        let macro_spread_q7 = if resonant_candidates.len() >= 2 {
            let top = u16::from(resonant_candidates[0].2).max(1);
            let runner_up = u16::from(resonant_candidates[1].2);
            ((runner_up * u16::from(Q7_MAX)) / top).min(u16::from(Q7_MAX)) as u8
        } else {
            0
        };

        let mut parent_input = *ctx.base_input;
        let max_unfolds = self.pager.max_unfolds_per_parent();
        let mut unfolded_count = 0usize;

        // Publish this parent's in-flight target epoch (`current + 1`) and protect it from LRU
        // eviction while unfolding locality-matched children so children synchronize to the
        // parent's current turn rather than lagging 1 turn behind.
        let pushed_parent_epoch = if self_is_temporal && !resonant_candidates.is_empty() {
            let cur_parent_ep = self.resolve_temporal_local_epoch(space_id, ctx)?;
            ctx.pending_parent_epochs
                .push((space_id, cur_parent_ep.next()));
            true
        } else {
            false
        };
        let protected_mark = ctx.protected_spaces.len();
        ctx.protected_spaces.push(space_id);

        let unfold_res: Result<(), RuntimeError> = (|| {
            for (child_id, parent_port, _bands) in resonant_candidates {
                if unfolded_count >= max_unfolds || !ctx.hop_budget.try_consume() {
                    ctx.dormant_skipped += 1;
                    continue;
                }
                let next_depth = depth.saturating_add(1);
                let insert_pos = ctx.unfolded.len();
                let child_exec = self.step_space_recursive(child_id, next_depth, ctx)?;
                // Protect completed intra-turn siblings from premature mid-turn LRU eviction
                // while subsequent siblings and this parent finish executing.
                ctx.protected_spaces.push(child_id);
                unfolded_count += 1;

                let child_pulse = child_exec.decision.pulse;
                let child_internal_lacuna = child_pulse.lacuna();
                let emitted_tags = self
                    .pager
                    .graph()
                    .node(child_id)
                    .map_or(PolicyTag::NONE, |n| n.transitive_tags)
                    .union(PolicyTag::new(child_pulse.active_tag_mask));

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
            Ok(())
        })();

        ctx.protected_spaces.truncate(protected_mark);
        if pushed_parent_epoch {
            let _ = ctx.pending_parent_epochs.pop();
        }
        unfold_res?;

        let exec = self.execute_single_space(space_id, &parent_input, macro_spread_q7, ctx)?;
        Ok(exec)
    }

    fn execute_single_space(
        &mut self,
        id: SpaceId,
        input: &KernelInput,
        macro_spread_q7: u8,
        ctx: &mut StepTxCtx<'_, '_>,
    ) -> Result<SingleSpaceExec, RuntimeError> {
        let prev_pulse_pre_load = self
            .pager
            .dynamic()
            .pulse(id)
            .copied()
            .unwrap_or_else(BoundaryPulse::zeroed);
        let prev_step_pre_load = self.pager.dynamic().step_count(id);
        let prev_dirty_pre_load = self.pager.dynamic().is_dirty(id);
        let prev_header_pre_load = self
            .observer_index
            .header(id, TelemetryScope::LocalInclusive)
            .copied()
            .unwrap_or_default();
        let prev_macro_pre_load = self
            .observer_index
            .last_active_macro_epoch(id, TelemetryScope::LocalInclusive);

        let (res_idx, loaded_from_store, was_resident_before_turn) =
            self.pager.ensure_resident_raw(
                id,
                ctx.now_unix_sec,
                &ctx.protected_spaces,
                &ctx.uncommitted_spaces,
                ctx.hook.as_deref_mut(),
                &mut ctx.trace,
            )?;

        if !was_resident_before_turn {
            ctx.newly_loaded_spaces.push(id);
        }
        if loaded_from_store {
            ctx.hydrated_headers
                .push((id, prev_header_pre_load, prev_macro_pre_load));
            ctx.hydrated_pulses.push((
                id,
                prev_pulse_pre_load,
                prev_step_pre_load,
                prev_dirty_pre_load,
            ));
            let meta = self.pager.resident_state_mut(res_idx).meta;
            let _ = self.observer_index.restore_epoch_header(
                id,
                meta.logical_epoch_id,
                meta.last_seen_parent_epoch,
                meta.phase_window_bits,
            );
        }

        let node = *self
            .pager
            .graph()
            .node(id)
            .ok_or(PagerError::UnknownSpace(id))?;
        let validated_topology = self
            .pager
            .graph()
            .validated_topology_owned(id)
            .ok_or(PagerError::UnknownSpace(id))?;
        let topology = *validated_topology.inner();
        let cold = self
            .pager
            .cold_spec(id)
            .ok_or(PagerError::UnknownSpace(id))?;

        let (parent_epoch, parent_in_flight) = match node.parent_slice().first().copied() {
            Some(p) => {
                if let Some(&(_, target_ep)) = ctx
                    .pending_parent_epochs
                    .iter()
                    .rev()
                    .find(|&&(pid, _)| pid == p)
                {
                    (Some(target_ep), true)
                } else {
                    (Some(self.resolve_temporal_local_epoch(p, ctx)?), false)
                }
            }
            None => (None, false),
        };
        let parent_delta_preview = self.observer_index.parent_delta_preview(id, parent_epoch);
        let absent_parent_delta = if parent_in_flight {
            parent_delta_preview.saturating_sub(1)
        } else {
            parent_delta_preview
        };

        // Snapshot pre-execution state after load/header hydration so any subsequent sibling or
        // parent error can roll back this space cleanly without speculative epoch drift.
        let prev_state = self.pager.resident_state_mut(res_idx).clone();
        let prev_pulse = self
            .pager
            .dynamic()
            .pulse(id)
            .copied()
            .unwrap_or_else(BoundaryPulse::zeroed);
        let prev_step_count = self.pager.dynamic().step_count(id);
        let prev_dirty = self.pager.dynamic().is_dirty(id);
        let prev_header = self
            .observer_index
            .header(id, TelemetryScope::LocalInclusive)
            .copied()
            .unwrap_or_default();
        let prev_macro_epoch = self
            .observer_index
            .last_active_macro_epoch(id, TelemetryScope::LocalInclusive);
        ctx.uncommitted_spaces.push(id);
        ctx.rollback_log.push(SpaceRollbackSnapshot {
            space_id: id,
            prev_state,
            prev_pulse,
            prev_step_count,
            prev_dirty,
            prev_header,
            prev_macro_epoch,
            was_resident_before_turn,
        });

        let is_unstepped =
            self.pager.resident_state_mut(res_idx).meta.logical_epoch_id == LogicalEpoch::ZERO;

        // Unified RAM-hit / disk-reload absence catch-up (frozen on Timeless or unstepped).
        let absence_ticks = if node.temporal_kind == TemporalKind::Timeless {
            0
        } else {
            self.pager
                .resident_state_mut(res_idx)
                .apply_absence_for_mode(
                    cold.absence_mode,
                    ctx.now_unix_sec,
                    absent_parent_delta,
                    cold.residual.decay_shift,
                    cold.residual.floor_q7,
                )
        };

        let wall_clock_drift = !is_unstepped
            && node.temporal_kind == TemporalKind::Temporal
            && (absence_ticks >= MAX_ABSENCE_TICKS || parent_delta_preview >= PHASE_WINDOW_BITS);

        let loads = ctx.telemetry.sample_q15();
        let faults = ctx.telemetry.faults();
        let summary = if node.temporal_kind == TemporalKind::Timeless {
            self.pager.resident_state_mut(res_idx).bound_bank.summary()
        } else {
            self.pager
                .resident_state_mut(res_idx)
                .bound_bank
                .observe_all(&loads, &faults)
        };
        let bn_idx = (summary.bottleneck_axis as usize).min(cold.bound_specs.len() - 1);
        let bn_load = loads[bn_idx].min(Q15_UNIT);

        let mut live_input = *input;
        live_input.load_sample_q15 = live_input.load_sample_q15.max(bn_load).min(Q15_UNIT);
        live_input.external_fault = live_input.external_fault || faults[0] || faults[1];

        // Inject prior-epoch (`t - 1`), self-excluded, visibility-partitioned topology self-map
        // into PORT_ROLE_TOPOLOGY_VIEW. Portable spaces structurally read `PublicOnly` only;
        // local-only spaces read `LocalInclusive` with monotonic taint propagation.
        let view_scope = if node.is_local_only {
            TelemetryScope::LocalInclusive
        } else {
            TelemetryScope::PublicOnly
        };
        let p_limit = (topology.port_count as usize).min(MAX_PORTS);
        for p in 0..p_limit {
            if topology.ports[p].is_topology_view() {
                let view_obs = self
                    .telemetry_index
                    .project_topology_view_observation(id, view_scope);
                live_input.observations[p] = view_obs;
                if view_obs.lacuna().observed() {
                    live_input.scope.read_mask |= 1u16 << p;
                }
            } else if wall_clock_drift
                && topology.ports[p].is_temporal()
                && ((live_input.scope.active_mask() >> p) & 1) != 0
                && live_input.observations[p].lacuna().observed()
            {
                let drift_age = absence_ticks
                    .max(parent_delta_preview)
                    .min(u32::from(u8::MAX)) as u8;
                let existing = live_input.observations[p].age_epochs.raw();
                live_input.observations[p].age_epochs = AgeEpochs::new(existing.max(drift_age));
            }
        }

        let policy = KernelPolicy {
            bound_spec: cold.bound_specs[bn_idx],
            residual: cold.residual,
            contact_lens: ContactLens::open(ctx.query_sig, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };

        // Save 20 B KernelState snapshot before first-pass step so an on-demand Timeless re-step
        // advances `local_epoch` by strictly +1 with zero duplicate residual/bound mutation.
        let saved_kernel_state: KernelState = self.pager.resident_state_mut(res_idx).kernel_state;
        let mut decision = step_kernel_validated(
            validated_topology.as_ref(),
            &policy,
            &mut self.pager.resident_state_mut(res_idx).kernel_state,
            &live_input,
        );

        let mut timeless_links_consulted = 0usize;
        let is_nominal = (decision.pulse.pulse_flags & PULSE_FLAG_NOMINAL_RETURN) != 0;
        let problem_triggered = !decision.pulse.is_fault()
            && ((!is_nominal
                && ((decision.pulse.pulse_flags
                    & (PULSE_FLAG_EXTERIOR_ALERT
                        | PULSE_FLAG_CROSS_KIND_TENSION
                        | PULSE_FLAG_CLOCK_DRIFT))
                    != 0
                    || decision.pulse.conflict_q7 > 0
                    || decision.tension().kind != TensionKind::None))
                || wall_clock_drift);

        if problem_triggered {
            let links: Vec<_> = self.pager.graph().cross_links(id).to_vec();
            if !links.is_empty() {
                let mut enriched_input = live_input;
                for link in links {
                    let Some(target_node) = self.pager.graph().node(link.target).copied() else {
                        continue;
                    };
                    if !node.is_local_only && target_node.is_local_only {
                        continue;
                    }
                    if self.fault_isolated.contains_key(&link.target) {
                        return Err(RuntimeError::SpaceFaultIsolated(link.target));
                    }
                    if !ctx.hop_budget.try_consume() {
                        break;
                    }
                    let mut target_pulse = self
                        .pager
                        .dynamic()
                        .pulse(link.target)
                        .copied()
                        .unwrap_or_else(BoundaryPulse::zeroed);
                    if target_node.temporal_kind == TemporalKind::Temporal
                        && target_pulse.epoch_id == LogicalEpoch::ZERO
                        && (target_pulse.pulse_flags & PULSE_FLAG_OBSERVED) == 0
                    {
                        if let Some(persisted) = self.pager.peek_persisted_state(link.target)?
                            && persisted.meta.last_pulse.epoch_id != LogicalEpoch::ZERO
                        {
                            let prev_link_step = self.pager.dynamic().step_count(link.target);
                            let prev_link_dirty = self.pager.dynamic().is_dirty(link.target);
                            ctx.hydrated_pulses.push((
                                link.target,
                                target_pulse,
                                prev_link_step,
                                prev_link_dirty,
                            ));
                            target_pulse = persisted.meta.last_pulse;
                            self.pager
                                .dynamic_mut()
                                .seed_dormant_pulse(link.target, target_pulse);
                        } else {
                            // Do not inject an all-zero pulse from a cold dormant Temporal target
                            // (prevents spurious `UnobservedGap` on the observing space).
                            continue;
                        }
                    }
                    let emitted_tags = target_node
                        .transitive_tags
                        .union(PolicyTag::new(target_pulse.active_tag_mask));
                    let mut obs = PortObservation::from_cross_space_pulse(
                        &target_pulse,
                        emitted_tags,
                        AgeEpochs::ZERO,
                    );
                    if target_node.temporal_kind == TemporalKind::Timeless {
                        obs.obs_flags |= PORT_OBS_FLAG_TIMELESS_SOURCE;
                    }
                    let lp = link.local_port as usize;
                    if lp < MAX_PORTS {
                        enriched_input.observations[lp] = obs;
                        enriched_input.scope.read_mask |= 1u16 << lp;
                        timeless_links_consulted += 1;
                    }
                }
                if timeless_links_consulted > 0 {
                    // Roll back 20 B KernelState and execute a single clean re-step.
                    self.pager.resident_state_mut(res_idx).kernel_state = saved_kernel_state;
                    decision = step_kernel_validated(
                        validated_topology.as_ref(),
                        &policy,
                        &mut self.pager.resident_state_mut(res_idx).kernel_state,
                        &enriched_input,
                    );
                }
            }
        }

        // Reconcile multi-axis BoundBank summary conservatively onto BoundaryPulse so no secondary
        // axis headroom drop, deficit, or BOUND_FLAG_CEILING breach can be masked by another axis.
        if node.temporal_kind == TemporalKind::Temporal && !decision.pulse.is_fault() {
            decision.pulse.headroom_q7 = decision.pulse.headroom_q7.min(summary.min_headroom_q7);
            decision.pulse.deficit_q7 = decision.pulse.deficit_q7.max(summary.max_deficit_q7);
            if summary.has_ceiling_or_fault() {
                decision.pulse.pulse_flags |= liminika_liminal::PULSE_FLAG_BOUND_CEILING;
                decision.pulse.pulse_flags &= !PULSE_FLAG_NOMINAL_RETURN;
                decision.early_nominal_return = false;
                if decision.pulse.trigger_code == liminika_liminal::PULSE_TRIGGER_NONE {
                    decision.pulse.trigger_code = liminika_liminal::PULSE_TRIGGER_BOUND_CONTRACTED;
                }
            }
        }

        // Drive TraceBank on concrete Temporal spaces.
        let mut trace_deposited = false;
        if node.temporal_kind == TemporalKind::Temporal {
            let state = self.pager.resident_state_mut(res_idx);
            let _ = state.trace_bank.decay_all(cold.residual.decay_shift);

            if !decision.pulse.is_fault()
                && (decision.pulse.pulse_flags & PULSE_FLAG_OBSERVED) != 0
                && decision.pulse.locality_sig != 0
            {
                let dep_amount = decision
                    .pulse
                    .confidence_q7
                    .max(decision.emitted_residual_q7)
                    .min(Q7_MAX);
                if dep_amount > 0 {
                    let dep_req = TraceDeposit {
                        id: decision.pulse.locality_sig,
                        locality_sig: decision.pulse.locality_sig,
                        policy_tag: PolicyTag::new(decision.pulse.active_tag_mask),
                        restrict_mask: decision.pulse.taint_restrict_mask,
                        amount_q7: dep_amount,
                        floor_q7: 0,
                    };
                    if state.trace_bank.deposit(dep_req).is_some() {
                        trace_deposited = true;
                    }
                }
            }
        }

        // Stamp host epoch metadata onto BoundaryPulse & sync ObserverIndex + SpaceStateMeta.
        let _ = self
            .observer_index
            .record_macro_activity(id, ctx.turn_macro_epoch);
        if node.temporal_kind == TemporalKind::Temporal {
            let parent_delta = self.observer_index.record_step(id, parent_epoch);
            decision.pulse.parent_delta_epochs = parent_delta;
            decision.pulse.space_tag = node.space_tag;
            if wall_clock_drift
                && !decision.pulse.is_fault()
                && (decision.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) == 0
            {
                decision.pulse.pulse_flags &= !PULSE_FLAG_NOMINAL_RETURN;
                decision.early_nominal_return = false;
                decision.pulse.pulse_flags |=
                    PULSE_FLAG_CLOCK_DRIFT | PULSE_FLAG_CROSS_KIND_TENSION;
                let drift_mag = absence_ticks
                    .max(parent_delta_preview)
                    .min(u32::from(Q7_MAX)) as u8;
                let cur_kind = decision
                    .pulse
                    .decoded_tension_kind()
                    .unwrap_or(TensionKind::None);
                let lower_than_drift = matches!(
                    cur_kind,
                    TensionKind::None | TensionKind::BranchDivergence | TensionKind::UnobservedGap
                );
                if lower_than_drift {
                    decision.pulse.tension_kind = TENSION_KIND_CLOCK_DRIFT;
                    decision.pulse.tension_q7 = decision.pulse.tension_q7.max(drift_mag.max(1));
                    decision.pulse.tension_port_mask |= decision.pulse.source_port_mask;
                    decision.junctions.cross_kind_tension = CrossKindTension {
                        kind: TensionKind::ClockDrift,
                        magnitude_q7: decision.pulse.tension_q7,
                        port_mask: decision.pulse.tension_port_mask,
                    };
                }
            }

            let hdr = self
                .observer_index
                .header(id, TelemetryScope::LocalInclusive)
                .copied()
                .unwrap_or_default();
            let state = self.pager.resident_state_mut(res_idx);
            state.meta.logical_epoch_id = state.kernel_state.epoch_id;
            state.meta.last_active_unix_sec =
                state.meta.last_active_unix_sec.high_water(ctx.now_unix_sec);
            state.meta.last_seen_parent_epoch = hdr.last_seen_parent_epoch;
            state.meta.phase_window_bits = hdr.phase_window_bits;
            state.meta.last_pulse = decision.pulse;
            if node.is_local_only {
                state.meta.origin_flags |= STATE_META_FLAG_LOCAL_ONLY;
            }
            if ctx.turn_input_confidential
                || !is_pulse_public_eligible(&decision.pulse)
                || state.has_confidential_markers()
            {
                state.meta.origin_flags |= STATE_META_FLAG_EVER_CONFIDENTIAL;
            }
        } else {
            decision.pulse.parent_delta_epochs = 0;
            decision.pulse.space_tag = node.space_tag;
            let state = self.pager.resident_state_mut(res_idx);
            state.meta.last_pulse = decision.pulse;
            if node.is_local_only {
                state.meta.origin_flags |= STATE_META_FLAG_LOCAL_ONLY;
            }
            if ctx.turn_input_confidential
                || !is_pulse_public_eligible(&decision.pulse)
                || state.has_confidential_markers()
            {
                state.meta.origin_flags |= STATE_META_FLAG_EVER_CONFIDENTIAL;
            }
        }

        self.pager.dynamic_mut().record_pulse(id, decision.pulse);
        let (obs_tags, obs_restrict) = collect_active_input_taint(&live_input, p_limit);
        let combined_tags = node.transitive_tags.union(obs_tags);
        let combined_restrict = propagate_upward(node.transitive_restrict, obs_restrict);
        let space_public =
            is_space_public_eligible(node.is_local_only, combined_tags, combined_restrict);
        let visibility = if !ctx.turn_input_confidential
            && space_public
            && is_pulse_public_eligible(&decision.pulse)
        {
            PulseVisibility::Public
        } else {
            PulseVisibility::LocalOnly
        };
        ctx.pending_telemetry.push(PendingTelemetryUpdate {
            space_id: id,
            subtree_root: node.subtree_root,
            temporal_kind: node.temporal_kind,
            pulse: decision.pulse,
            macro_spread_q7,
            visibility,
            policy_tag: combined_tags,
            restrict_mask: combined_restrict,
        });

        Ok(SingleSpaceExec {
            decision,
            macro_spread_q7,
            absence_ticks,
            timeless_links_consulted,
            trace_deposited,
        })
    }
}
