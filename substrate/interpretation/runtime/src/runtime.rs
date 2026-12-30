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
//! 5. **Prior-epoch (`t - 1`) self-observation & affine `Clearance<Commit>`**: projects self-excluded
//!    `t - 1` telemetry into `PORT_ROLE_TOPOLOGY_VIEW` ports and requires moving an affine
//!    `Clearance<Commit, JunctionMatchInfo>` for structural topology mutations.
//! 6. **Single read-only observation gateway ([`WholeView`])**: all external inspection of
//!    pulses, epoch headers, telemetry snapshots, pager residency, clocks, physical axis headroom,
//!    and write-only Mermaid diagrams routes strictly through [`Runtime::whole_view`] or
//!    [`Runtime::public_whole_view`].

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use liminika_codec::{
    DigestPort, Level1ChainedSegmentBundle, Level1ShadowTraceBundle, Level1TraceBundle,
    ShadowTraceRecord, SigningKeyPort, TRACE_FLAG_RESIDENCY_RELEASE,
    TRACE_HEADER_FLAG_INGRESS_WRAPPED, TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED, TRACE_NO_SLOT,
    TraceChannel, TraceCodecError, TraceProvenanceStatus, TraceRetainedRefEntry,
    TraceSegmentChainMeta, encode_level1_chained_segment_container_signed_with_digest,
};
use liminika_kernel::{
    CrossKindTension, JunctionMatchInfo, KernelDecision, KernelInput, StepBudget,
};
use liminika_liminal::{
    BoundaryFacet, BoundaryPath, BoundaryPulse, Clearance, Commit, LogicalEpoch,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PULSE_FLAG_TIMELESS, PathBound, Pathless,
    ShadowError, ShadowStatus, TemporalKind, restrict_blocks_egress,
};

use crate::broker::{AxisReading, BrokerClient, BrokerDecision, BrokerPolicy, ResourceBroker};
use crate::clock::{DecayUnitSec, HoldTicks, MonotonicWallClock, WallClockSec};
use crate::confinement::biba::RuntimeId;
use crate::confinement::{
    BibaIntegrityPin, BroadcastProfile, ParentPinSlot, ProvenanceAccessMode, ProvenancePin4,
    PublicOnlyLockWitness,
};
use crate::frame_boundary::{
    FaultIsolatedGap, FaultIsolationRecord, HumanPersistentReleaseWitness, ResidencyReleaseReport,
    SpaceOperationalStatus,
};
use crate::observer_index::{DEFAULT_WARM_POOL_CAPACITY, ObserverIndex};
use crate::overlay::{
    MAX_EPHEMERAL_OVERLAYS, OverlayError, OverlayHandle, OverlayPool, OverlayPromoteParams,
    OverlaySpawnRequest, OverlayStepOutcome, OverlayStepParams, PromotedOverlayRecord,
};
use crate::pager::{
    DEFAULT_LRU_CAPACITY, ExecutorSlotHook, PageManager, PagerError, UnfoldedChildOutcome,
};
use crate::recall::{
    ConfinedRecallBatch, ConfinedRecallIndex, PublicRecallIndex, RecallEntry, RecallQuery,
};
use crate::retained_trace::PublicRetainedRefRing;
use crate::shadow_tx::arena::{ConfinedShadowArena, PublicShadowArena};
use crate::shadow_tx::shadow_turn::seed_all_timeless_anchors;
use crate::shadow_tx::{InlineList, STEP_OUTCOME_INLINE_CAP};
use crate::state_store::{NoopStateStore, SpaceStateStore};
use crate::telemetry::AxisTelemetrySource;
use crate::telemetry_map::{
    MapTelemetryIndex, TelemetryScope, is_pulse_public_eligible, is_space_public_eligible,
};
use crate::topology_graph::{ExecutorSlotId, GraphBlueprint, GraphError, SpaceId, TopologyGraph};
use crate::trace::{
    ConfinedIngressBatch, ConfinedIngressRing, ConfinedTraceBatch, ConfinedTraceStore,
    PublicIngressRing, PublicTraceStore,
};
use crate::whole_view::WholeView;
use crate::window_frame::{
    WINDOW_DEFAULT_MAX_ENTRIES, WindowEntry, WindowFocusError, WindowFrame, WindowTransition,
};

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
    /// Outcomes of matching `Temporal` child subspaces unfolded during this turn (`0 B` heap up to
    /// `4` children via [`InlineList`]).
    pub unfolded_children: InlineList<UnfoldedChildOutcome, STEP_OUTCOME_INLINE_CAP>,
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
    /// Spaces evicted from LRU during this turn in eviction order (`0 B` heap up to `4`).
    pub evicted_spaces: InlineList<SpaceId, STEP_OUTCOME_INLINE_CAP>,
    /// Opaque executor slot handles evicted during this turn (`0 B` heap up to `4`).
    pub evicted_slots: InlineList<ExecutorSlotId, STEP_OUTCOME_INLINE_CAP>,
    /// Opaque executor slot handles activated or refreshed during this turn (`0 B` heap up to `4`).
    pub activated_slots: InlineList<ExecutorSlotId, STEP_OUTCOME_INLINE_CAP>,
}

impl StepOutcome {
    /// Deterministically zeroes all pulse, decision, unfolded-child, and handle members in place
    /// (`black_box(&mut ...)` + `SeqCst` compiler fence).
    pub(crate) fn zero_scrub(&mut self) {
        use liminika_kernel::{JunctionResolution, LaneSelection};
        use liminika_liminal::scrub_slot_in_place;

        scrub_slot_in_place(&mut self.decision.pulse, BoundaryPulse::zeroed());
        scrub_slot_in_place(&mut self.decision.lane, LaneSelection::empty());
        self.decision.junctions = JunctionResolution::empty();
        let _ = core::hint::black_box(&mut self.decision.junctions);
        scrub_slot_in_place(&mut self.decision.turn_taint_vetoed, false);
        scrub_slot_in_place(&mut self.decision.early_nominal_return, false);
        scrub_slot_in_place(&mut self.decision.emitted_residual_q7, 0);
        scrub_slot_in_place(&mut self.decision.budget_remaining, 0);
        scrub_slot_in_place(&mut self.pulse, BoundaryPulse::zeroed());
        scrub_slot_in_place(&mut self.tension, CrossKindTension::none());
        scrub_slot_in_place(&mut self.macro_spread_q7, 0);
        scrub_slot_in_place(&mut self.absence_ticks, 0);
        scrub_slot_in_place(&mut self.timeless_links_consulted, 0);
        self.unfolded_children
            .zero_scrub_with(UnfoldedChildOutcome::zeroed(), true);
        scrub_slot_in_place(&mut self.dormant_skipped, 0);
        scrub_slot_in_place(&mut self.evictions, 0);
        scrub_slot_in_place(&mut self.budget_remaining, 0);
        scrub_slot_in_place(&mut self.physical_sec_epoch, 0);
        scrub_slot_in_place(&mut self.trace_deposited, false);
        self.evicted_spaces.zero_scrub_with(SpaceId(0), true);
        self.evicted_slots.zero_scrub_with(ExecutorSlotId(0), true);
        self.activated_slots
            .zero_scrub_with(ExecutorSlotId(0), true);
    }
}

/// Structured fail-closed error returned by [`Runtime`].
#[non_exhaustive]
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
    /// Width-4 `Shadow` frame validation error from `Lv.0`.
    Shadow(ShadowError),
    /// 4-tuple CAS precondition mismatch detected immediately prior to commit; staged deltas were
    /// discarded in `Disabled` with zero live state mutation.
    CasPreconditionFailed,
    /// A direct parent marked in `required_parent_mask` is `Suspended(FaultIsolated)` or
    /// `Lacuna::Undefined`; execution failed closed without falling back.
    RequiredParentUnavailable {
        /// Child space whose required guard parent failed.
        space_id: SpaceId,
        /// Fault-isolated or `Undefined` required parent space.
        parent_id: SpaceId,
    },
    /// [`HumanPersistentReleaseWitness`] originated from a different [`Runtime`] instance.
    InvalidReleaseWitness(SpaceId),
    /// [`HumanPersistentReleaseWitness`] was issued at a prior epoch and is now stale.
    StaleReleaseWitness {
        /// Target space identifier carried by the stale witness.
        space_id: SpaceId,
        /// Logical macro epoch at which the witness was issued.
        issued_epoch: LogicalEpoch,
        /// Current live runtime macro epoch.
        current_epoch: LogicalEpoch,
    },
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pager(e) => write!(f, "runtime pager error: {e}"),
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
            Self::Shadow(e) => write!(f, "shadow convergence error: {e}"),
            Self::CasPreconditionFailed => {
                f.write_str("4-tuple CAS precondition mismatch; transaction aborted fail-closed")
            }
            Self::RequiredParentUnavailable {
                space_id,
                parent_id,
            } => write!(
                f,
                "space {} blocked fail-closed: required guard parent {} is fault-isolated or Undefined",
                space_id.0, parent_id.0
            ),
            Self::InvalidReleaseWitness(id) => write!(
                f,
                "persistent release witness for space {} does not belong to this runtime",
                id.0
            ),
            Self::StaleReleaseWitness {
                space_id,
                issued_epoch,
                current_epoch,
            } => write!(
                f,
                "persistent release witness for space {} is stale (issued epoch {}, current {})",
                space_id.0,
                issued_epoch.raw(),
                current_epoch.raw()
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

/// Result of atomically draining one 256-slot hash-chained public Level-1 trace segment from
/// [`Runtime::drain_public_trace_segment`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrainedTraceSegment {
    /// Sealed `LMNK` (`CONTAINER_PROFILE_TRACE = 3`, `0x0400..=0x0405`, `0xFF01`, optional
    /// `0xFF02`) segment container bytes.
    pub container_bytes: Vec<u8>,
    /// Canonical `0xFF01` BLAKE3 digest of `container_bytes` (chaining into the next segment).
    pub segment_blake3: [u8; 32],
    /// Covered `0x0404` chain continuity metadata embedded in this segment.
    pub chain: TraceSegmentChainMeta,
    /// Number of public ingress steps drained into this segment.
    pub steps_drained: usize,
    /// Number of public trace records drained into this segment.
    pub records_drained: usize,
    /// Number of public `0x0405` retained references drained into this segment (`0` omits `0x0405`).
    pub retained_refs_drained: usize,
}

/// Read-only observable runtime state bundle referenced by [`WholeView`].
///
/// Strictly enforces `INV-09` type-level physical separation: `confined_trace_store`,
/// `confined_ingress_ring`, `confined_shadow_arena`, `confined_recall_index`, and `overlay_pool`
/// are forbidden here and live strictly as independent sibling members on [`Runtime`].
pub(crate) struct RuntimeObservableState {
    pub(crate) pager: PageManager,
    pub(crate) observer_index: ObserverIndex,
    pub(crate) broker: ResourceBroker,
    pub(crate) physical_clock: MonotonicWallClock,
    pub(crate) telemetry_index: MapTelemetryIndex,
    pub(crate) macro_epoch: LogicalEpoch,
    pub(crate) public_trace_store: PublicTraceStore,
    pub(crate) public_ingress_ring: PublicIngressRing,
    pub(crate) public_retained_ref_ring: PublicRetainedRefRing,
    pub(crate) public_segment_index: u32,
    pub(crate) public_segment_start_step: u64,
    pub(crate) public_prev_segment_blake3: [u8; 32],
}

impl RuntimeObservableState {
    pub(crate) fn clear_public_segment_window(&mut self) {
        self.public_trace_store.clear_segment_window();
        self.public_ingress_ring.clear_segment_window();
        self.public_retained_ref_ring.clear_segment_window();
    }

    pub(crate) fn reset_public_segment_chain(&mut self) {
        self.public_trace_store = PublicTraceStore::new();
        self.public_ingress_ring = PublicIngressRing::new();
        self.public_retained_ref_ring.clear_segment_window();
        self.public_segment_index = 0;
        self.public_segment_start_step = 0;
        self.public_prev_segment_blake3 = [0u8; 32];
    }
}

/// Single authoritative runtime gateway integrating paging, epoch clocks, resource arbitration,
/// release lifecycle, fault-isolation latching, and prior-epoch typed telemetry.
pub struct Runtime {
    runtime_id: RuntimeId,
    pub(crate) obs: RuntimeObservableState,
    pub(crate) overlay_pool: OverlayPool,
    session_lease_epoch: u64,
    base_local_epoch: u64,
    pub(crate) public_only_lock: Option<PublicOnlyLockWitness>,
    pub(crate) fault_isolated: BTreeMap<SpaceId, FaultIsolationRecord>,
    critical_fault_log: Vec<FaultIsolatedGap>,
    pub(crate) public_shadow_arena: PublicShadowArena,
    pub(crate) confined_shadow_arena: ConfinedShadowArena,
    public_window: WindowFrame,
    local_window: WindowFrame,
    pub(crate) public_recall_index: PublicRecallIndex,
    pub(crate) confined_recall_index: ConfinedRecallIndex,
    pub(crate) confined_trace_store: ConfinedTraceStore,
    pub(crate) confined_ingress_ring: ConfinedIngressRing,
    pub(crate) public_trace_seq: u64,
    pub(crate) confined_trace_seq: u64,
}

const _: () = assert!(core::mem::size_of::<Runtime>() <= 2048);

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
        for idx in 0..rt.obs.pager.graph().len() {
            let sid = SpaceId(idx as u32);
            if let Some(node) = rt.obs.pager.graph().node(sid)
                && !is_space_public_eligible(
                    node.is_local_only,
                    node.transitive_tags,
                    node.transitive_restrict,
                )
            {
                return Err(RuntimeError::ConfidentialInputInPortableSpace(sid));
            }
        }
        let pub_crc = rt.obs.pager.graph().public_base_crc32();
        rt.public_only_lock = Some(PublicOnlyLockWitness::new(
            rt.runtime_id,
            rt.obs.telemetry_index.public_macro_epoch().raw(),
            pub_crc,
        ));
        rt.confined_recall_index.zero_scrub();
        rt.confined_trace_store.zero_scrub();
        rt.confined_ingress_ring.zero_scrub();
        rt.confined_trace_seq = 0;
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

        let mut rt = Self {
            runtime_id: RuntimeId::next(),
            obs: RuntimeObservableState {
                pager,
                observer_index,
                broker,
                physical_clock,
                telemetry_index,
                macro_epoch: LogicalEpoch::ZERO,
                public_trace_store: PublicTraceStore::new(),
                public_ingress_ring: PublicIngressRing::new(),
                public_retained_ref_ring: PublicRetainedRefRing::new(),
                public_segment_index: 0,
                public_segment_start_step: 0,
                public_prev_segment_blake3: [0u8; 32],
            },
            overlay_pool,
            session_lease_epoch: 0,
            base_local_epoch: 0,
            public_only_lock: None,
            fault_isolated: BTreeMap::new(),
            critical_fault_log: Vec::new(),
            public_shadow_arena: PublicShadowArena::new(),
            confined_shadow_arena: ConfinedShadowArena::new(),
            public_window: WindowFrame::new(WINDOW_DEFAULT_MAX_ENTRIES),
            local_window: WindowFrame::new(WINDOW_DEFAULT_MAX_ENTRIES),
            public_recall_index: PublicRecallIndex::new(),
            confined_recall_index: ConfinedRecallIndex::new(),
            confined_trace_store: ConfinedTraceStore::new(),
            confined_ingress_ring: ConfinedIngressRing::new(),
            public_trace_seq: 0,
            confined_trace_seq: 0,
        };
        rt.rebuild_recall_indices();
        Ok(rt)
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
    pub(crate) const fn runtime_id(&self) -> RuntimeId {
        self.runtime_id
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
            self.runtime_id,
            self.obs.pager.graph().public_base_crc32(),
            self.obs.telemetry_index.public_macro_epoch().raw(),
        )
    }

    /// Captures a Tree-Borrows width-4 [`ProvenancePin4`] for `space_id` under `scope`, stamping
    /// `(public_base_crc32, public_macro_epoch)` and up to `4` direct parent epochs (`Protected`
    /// for `required_parent_mask` bits, `Frozen` for non-required parents).
    ///
    /// Under [`TelemetryScope::PublicOnly`] (or irreversible broadcast lockout), non-public spaces
    /// return `None` so confined parent epochs never enter public provenance pins.
    #[must_use]
    pub fn capture_provenance_pin(
        &self,
        space_id: SpaceId,
        scope: TelemetryScope,
    ) -> Option<ProvenancePin4> {
        let effective_scope = if self.is_public_only_locked() {
            TelemetryScope::PublicOnly
        } else {
            scope
        };
        let graph = self.obs.pager.graph();
        let node = graph.node(space_id)?;
        if effective_scope == TelemetryScope::PublicOnly
            && !is_space_public_eligible(
                node.is_local_only,
                node.transitive_tags,
                node.transitive_restrict,
            )
        {
            return None;
        }
        let parents = graph.parents(space_id);
        let req_mask = graph.required_parent_mask(space_id);
        let mut active_mask = 0u8;
        let mut slots = [ParentPinSlot::inactive(); crate::topology_graph::MAX_LAYER_PARENTS];
        for (i, &parent_id) in parents.iter().enumerate() {
            active_mask |= 1u8 << i;
            let mode = if ((req_mask >> i) & 1) != 0 {
                ProvenanceAccessMode::Protected
            } else {
                ProvenanceAccessMode::Frozen
            };
            let pinned_epoch = self
                .obs
                .observer_index
                .local_epoch(parent_id, effective_scope)
                .raw();
            slots[i] = ParentPinSlot::new(parent_id, pinned_epoch, mode);
        }
        ProvenancePin4::try_new(
            self.runtime_id,
            graph.public_base_crc32(),
            self.obs.telemetry_index.public_macro_epoch().raw(),
            active_mask,
            slots,
        )
    }

    /// Irreversibly latches `PublicOnly` broadcast confinement for the remainder of this
    /// [`Runtime`]'s lifetime, zero-scrubbing all active ephemeral overlays and releasing RAM
    /// residency of every non-public space (disk slots remain intact).
    ///
    /// Monotonic one-way latch: no unlock API exists on [`Runtime`] or [`BroadcastProfile`].
    #[must_use]
    pub fn lock_broadcast_profile(&mut self) -> BroadcastProfile {
        let pub_crc = self.obs.pager.graph().public_base_crc32();
        let pub_ep = self.obs.telemetry_index.public_macro_epoch().raw();
        if self.public_only_lock.is_none() {
            self.public_only_lock =
                Some(PublicOnlyLockWitness::new(self.runtime_id, pub_ep, pub_crc));
        }
        self.overlay_pool.clear_all();
        self.confined_shadow_arena.zero_scrub();
        self.local_window.clear();
        self.confined_recall_index.zero_scrub();
        self.confined_trace_store.zero_scrub();
        self.confined_ingress_ring.zero_scrub();
        self.confined_trace_seq = 0;
        let graph = self.obs.pager.graph();
        self.critical_fault_log.retain(|gap| {
            let src_pub = graph.node(gap.source_space).is_some_and(|n| {
                is_space_public_eligible(n.is_local_only, n.transitive_tags, n.transitive_restrict)
            });
            let dst_pub = graph.node(gap.destination_space).is_some_and(|n| {
                is_space_public_eligible(n.is_local_only, n.transitive_tags, n.transitive_restrict)
            });
            src_pub && dst_pub
        });
        let space_count = self.obs.pager.graph().len();
        for idx in 0..space_count {
            let sid = SpaceId(idx as u32);
            let is_public = self.obs.pager.graph().node(sid).is_some_and(|n| {
                is_space_public_eligible(n.is_local_only, n.transitive_tags, n.transitive_restrict)
            });
            if !is_public {
                let _ = self.obs.pager.release_residency(sid);
            }
        }
        let locked_pub_ep = self
            .public_only_lock
            .as_ref()
            .map_or(pub_ep, PublicOnlyLockWitness::locked_at_public_epoch);
        BroadcastProfile::new(self.runtime_id, pub_crc, locked_pub_ep)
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
    /// the space was previously latched. While irreversible broadcast lockout is active, non-public
    /// spaces cannot be mutated and return `false`.
    pub fn reset_fault_isolation(&mut self, space_id: SpaceId) -> bool {
        if self.is_public_only_locked() {
            let is_public = self.obs.pager.graph().node(space_id).is_some_and(|n| {
                is_space_public_eligible(n.is_local_only, n.transitive_tags, n.transitive_restrict)
            });
            if !is_public {
                return false;
            }
        }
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
    /// Returns [`RuntimeError`] if `space_id` is unknown or broadcast lockout blocks releasing a
    /// non-public space.
    pub fn release_residency(
        &mut self,
        space_id: SpaceId,
    ) -> Result<ResidencyReleaseReport, RuntimeError> {
        let node = self
            .obs
            .pager
            .graph()
            .node(space_id)
            .ok_or(PagerError::UnknownSpace(space_id))?;
        if self.is_public_only_locked()
            && !is_space_public_eligible(
                node.is_local_only,
                node.transitive_tags,
                node.transitive_restrict,
            )
        {
            return Err(RuntimeError::BroadcastLockoutActive(space_id));
        }
        let was_resident = self.obs.pager.release_residency(space_id)?;
        self.session_lease_epoch = self.session_lease_epoch.saturating_add(1);
        if self.obs.pager.has_children(space_id) {
            self.base_local_epoch = self.base_local_epoch.saturating_add(1);
        }
        self.index_dormant_space_for_recall(space_id);
        self.record_residency_release_trace(space_id);
        Ok(ResidencyReleaseReport {
            space_id,
            was_resident,
            session_lease_epoch: self.session_lease_epoch,
            base_local_epoch: self.base_local_epoch,
            disk_preserved: true,
        })
    }

    /// Issues an affine [`HumanPersistentReleaseWitness`] bound to this [`Runtime`] instance and
    /// its current live macro epoch for `space_id`.
    ///
    /// # Errors
    /// Returns [`RuntimeError::BroadcastLockoutActive`] when irreversible broadcast lockout is
    /// active, or [`RuntimeError::Pager`] (`UnknownSpace`) if `space_id` does not exist.
    pub fn authorize_persistent_release(
        &self,
        space_id: SpaceId,
    ) -> Result<HumanPersistentReleaseWitness, RuntimeError> {
        if self.is_public_only_locked() {
            return Err(RuntimeError::BroadcastLockoutActive(space_id));
        }
        self.ensure_space_exists(space_id)?;
        Ok(HumanPersistentReleaseWitness::authorize_for_runtime(
            self.runtime_id,
            space_id,
            self.obs.macro_epoch,
        ))
    }

    /// Permanently erases both RAM residency and persisted `.lmnkl` state for `witness.space_id()`,
    /// consuming an affine runtime- and epoch-bound [`HumanPersistentReleaseWitness`] (`Persistent
    /// Release`). Advances `session_lease_epoch` (and `base_local_epoch` if parent).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] fail-closed (with zero state mutation) if broadcast lockout is
    /// active, `witness` belongs to a different [`Runtime`], `witness.issued_epoch()` does not
    /// match the current live macro epoch, `space_id` is unknown, or backing-store deletion fails.
    pub fn release_persistent(
        &mut self,
        witness: HumanPersistentReleaseWitness,
    ) -> Result<ResidencyReleaseReport, RuntimeError> {
        let space_id = witness.space_id();
        if self.is_public_only_locked() {
            return Err(RuntimeError::BroadcastLockoutActive(space_id));
        }
        if witness.runtime_id() != self.runtime_id {
            return Err(RuntimeError::InvalidReleaseWitness(space_id));
        }
        if witness.issued_epoch() != self.obs.macro_epoch {
            return Err(RuntimeError::StaleReleaseWitness {
                space_id,
                issued_epoch: witness.issued_epoch(),
                current_epoch: self.obs.macro_epoch,
            });
        }
        self.ensure_space_exists(space_id)?;
        let space_public = self.obs.pager.graph().node(space_id).is_some_and(|n| {
            is_space_public_eligible(n.is_local_only, n.transitive_tags, n.transitive_restrict)
        });
        // `INV-11`: run fallible backing-store deletion strictly BEFORE releasing RAM
        // residency so any disk error leaves resident RAM and dirty flags intact.
        self.obs.pager.delete_persisted_state(space_id)?;
        let was_resident = self.obs.pager.release_residency_infallible(space_id);
        self.fault_isolated.remove(&space_id);
        self.critical_fault_log
            .retain(|g| g.source_space != space_id && g.destination_space != space_id);
        self.overlay_pool.evict_for_anchor(space_id);
        self.local_window.remove_space(space_id);
        if space_public {
            self.public_window.remove_space(space_id);
        }
        self.public_recall_index.remove(space_id);
        self.confined_recall_index.remove(space_id);
        self.record_residency_release_trace(space_id);
        self.obs.observer_index.clear_space(space_id);
        self.obs.telemetry_index.clear_space(space_id, space_public);
        self.session_lease_epoch = self.session_lease_epoch.saturating_add(1);
        if self.obs.pager.has_children(space_id) {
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

    /// Executes a strictly public-eligible probe turn and strips the macro [`BoundaryPath`] before
    /// returning a path-free [`Pathless<BoundaryPulse>`] suitable for physical/external emission.
    ///
    /// Fail-closed pre-validation rejects unknown spaces, non-public spaces (including transitively
    /// tainted ancestors), and any confidential or egress-blocking input observation with zero
    /// state mutation (`INV-11`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if `req.focus_id` is unknown, non-public, fault-isolated, or
    /// receives confidential/egress-blocking input.
    pub fn step_public_pathless(
        &mut self,
        req: StepRequest<'_>,
    ) -> Result<Pathless<BoundaryPulse>, RuntimeError> {
        let focus = req.focus_id;
        let focus_node = *self
            .obs
            .pager
            .graph()
            .node(focus)
            .ok_or(RuntimeError::Pager(PagerError::UnknownSpace(focus)))?;
        if !is_space_public_eligible(
            focus_node.is_local_only,
            focus_node.transitive_tags,
            focus_node.transitive_restrict,
        ) {
            return Err(RuntimeError::ConfidentialInputInPortableSpace(focus));
        }
        let any_confidential_obs = req.base_input.observations.iter().any(|obs| {
            obs.tags()
                .has_any(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)
                || restrict_blocks_egress(obs.restrict_mask)
        });
        if any_confidential_obs {
            return Err(RuntimeError::ConfidentialInputInPortableSpace(focus));
        }
        let outcome = self.step_space(req, None)?;
        if !is_pulse_public_eligible(&outcome.pulse) {
            return Err(RuntimeError::ConfidentialInputInPortableSpace(focus));
        }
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
        if self.obs.pager.graph().node(space_id).is_none() {
            return Err(RuntimeError::Pager(PagerError::UnknownSpace(space_id)));
        }
        Ok(())
    }

    pub(crate) fn ensure_space_public_under_lockout(
        &self,
        space_id: SpaceId,
    ) -> Result<(), RuntimeError> {
        let node = self
            .obs
            .pager
            .graph()
            .node(space_id)
            .ok_or(RuntimeError::Pager(PagerError::UnknownSpace(space_id)))?;
        if self.is_public_only_locked()
            && !is_space_public_eligible(
                node.is_local_only,
                node.transitive_tags,
                node.transitive_restrict,
            )
        {
            return Err(RuntimeError::BroadcastLockoutActive(space_id));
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
        self.obs.broker = ResourceBroker::new(policy).ok_or(RuntimeError::InvalidBrokerPolicy)?;
        Ok(self)
    }

    /// Configures maximum locality-matched children unfolded per parent turn (`>= 1`).
    pub fn set_max_unfolds_per_parent(&mut self, max_unfolds: usize) {
        self.obs.pager.set_max_unfolds_per_parent(max_unfolds);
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
            .obs
            .pager
            .graph()
            .node(space_id)
            .ok_or(PagerError::UnknownSpace(space_id))?;
        if node.temporal_kind != TemporalKind::Timeless {
            return Err(RuntimeError::NotTimelessSpace(space_id));
        }
        if self.fault_isolated.contains_key(&space_id) {
            return Err(RuntimeError::SpaceFaultIsolated(space_id));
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
        self.obs
            .pager
            .dynamic_mut()
            .seed_dormant_pulse(space_id, pulse);
        self.index_dormant_space_for_recall(space_id);
        Ok(())
    }

    /// Executes one full runtime turn rooted at `req.focus_id` through the unified Tree-Borrows
    /// two-phase CAS pipeline (`Reserved -> Active | Disabled`) with unified RAM/disk absence
    /// catch-up, in-step `TraceBank` execution, prior-epoch (`t - 1`) self-map injection, and
    /// problem-triggered on-demand `Timeless` cross-boundary consultation.
    ///
    /// Nominal single-space resident turns execute with strictly `0 B` heap allocation via stack
    /// `InlineDelta` and [`InlineList`].
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if `focus_id` is unknown, fault-isolated, broadcast-locked,
    /// receives confidential input in a portable space, `.lmnkl` reload fails closed, or an
    /// executor slot hook fails.
    pub fn step_space(
        &mut self,
        req: StepRequest<'_>,
        hook: Option<&mut dyn ExecutorSlotHook>,
    ) -> Result<StepOutcome, RuntimeError> {
        self.step_space_cas(req, hook)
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
            return Err(RuntimeError::BroadcastLockoutActive(SpaceId(0)));
        }
        self.obs.pager.commit_graph_mutation_impl(
            clearance,
            next_blueprint,
            default_decay_unit,
            hook,
        )?;
        let space_count = self.obs.pager.graph().len();
        self.obs.observer_index =
            ObserverIndex::for_graph(self.obs.pager.graph(), DEFAULT_WARM_POOL_CAPACITY);
        self.obs.telemetry_index = MapTelemetryIndex::new(space_count);
        self.obs.reset_public_segment_chain();
        self.fault_isolated.clear();
        self.critical_fault_log.clear();
        self.public_shadow_arena.clear_all();
        self.confined_shadow_arena.zero_scrub();
        self.confined_trace_store.zero_scrub();
        self.confined_ingress_ring.zero_scrub();
        self.public_trace_seq = 0;
        self.confined_trace_seq = 0;
        self.overlay_pool.clear_all();
        self.public_window.clear();
        self.local_window.clear();
        // Advance macro/session/local epochs monotonically on topology replacement so
        // pre-mutation `HumanPersistentReleaseWitness` authorizations cannot replay against a
        // different space occupying the same numeric `SpaceId(k)` on the new graph.
        self.obs.macro_epoch = LogicalEpoch::new(self.obs.macro_epoch.raw().saturating_add(1));
        self.session_lease_epoch = self.session_lease_epoch.saturating_add(1);
        self.base_local_epoch = self.base_local_epoch.saturating_add(1);
        seed_all_timeless_anchors(&mut self.obs.pager);
        self.rebuild_recall_indices();
        Ok(())
    }

    pub(crate) fn index_dormant_space_for_recall(&mut self, space_id: SpaceId) {
        let Some(node) = self.obs.pager.graph().node(space_id).copied() else {
            return;
        };
        let pulse_sig = self
            .obs
            .pager
            .dynamic()
            .pulse(space_id)
            .map_or(0, |p| p.locality_sig);
        let eff_sig = if pulse_sig != 0 {
            pulse_sig
        } else {
            node.locality_sig_hint
        };
        if is_space_public_eligible(
            node.is_local_only,
            node.transitive_tags,
            node.transitive_restrict,
        ) {
            let ep = self
                .obs
                .observer_index
                .local_epoch(space_id, TelemetryScope::PublicOnly)
                .raw();
            self.public_recall_index
                .upsert(space_id, eff_sig, node.space_tag, ep);
        } else if !self.is_public_only_locked() {
            let ep = self
                .obs
                .observer_index
                .local_epoch(space_id, TelemetryScope::LocalInclusive)
                .raw();
            self.confined_recall_index
                .upsert(space_id, eff_sig, node.space_tag, ep);
        }
    }

    /// Switches the Active/Staging double-buffered `+-4` [`WindowFrame`] to `focus_id` with hop
    /// radius `radius.min(4)` under `scope`, short-circuiting `FaultIsolated` / `Undefined` before
    /// any swap or release, and executing RAM-only `Residency Release` (disk `.lmnkl` preserved) on
    /// every space that exited the prior active window.
    ///
    /// # Errors
    /// Returns [`WindowFocusError`] while leaving both the active window and RAM residency
    /// untouched.
    pub fn focus_window_and_release(
        &mut self,
        focus_id: SpaceId,
        radius: u8,
        scope: TelemetryScope,
    ) -> Result<WindowTransition, WindowFocusError> {
        let effective_scope = if self.is_public_only_locked() {
            TelemetryScope::PublicOnly
        } else {
            scope
        };
        let graph = self.obs.pager.graph();
        let dynamic = self.obs.pager.dynamic();
        let faulted = &self.fault_isolated;
        let window = match effective_scope {
            TelemetryScope::PublicOnly => &mut self.public_window,
            TelemetryScope::LocalInclusive => &mut self.local_window,
        };
        let exited_spaces = window.stage_and_swap(
            graph,
            dynamic,
            |sid| faulted.contains_key(&sid),
            focus_id,
            radius,
            effective_scope,
        )?;
        let active_count = window.active_entries().len();
        let mut released_reports = Vec::with_capacity(exited_spaces.len());
        for &sid in &exited_spaces {
            // `INV-09`: `LocalInclusive` focus shifts must never evict public-eligible
            // residency or perturb `PublicOnly` observability.
            if effective_scope == TelemetryScope::LocalInclusive {
                let is_public = self.obs.pager.graph().node(sid).is_some_and(|n| {
                    is_space_public_eligible(
                        n.is_local_only,
                        n.transitive_tags,
                        n.transitive_restrict,
                    )
                });
                if is_public {
                    continue;
                }
            }
            if let Ok(report) = self.release_residency(sid) {
                released_reports.push(report);
            }
        }
        Ok(WindowTransition {
            focus_id,
            scope: effective_scope,
            active_count,
            exited_spaces,
            released_reports,
        })
    }

    /// Borrows the currently active `+-4` [`WindowEntry`] slice for `scope` (`PublicOnly` is
    /// strictly isolated from `LocalInclusive` and enforced under broadcast lockout).
    #[inline(always)]
    #[must_use]
    pub fn active_window(&self, scope: TelemetryScope) -> &[WindowEntry] {
        let effective_scope = if self.is_public_only_locked() {
            TelemetryScope::PublicOnly
        } else {
            scope
        };
        match effective_scope {
            TelemetryScope::PublicOnly => self.public_window.active_entries(),
            TelemetryScope::LocalInclusive => self.local_window.active_entries(),
        }
    }

    /// Queries the disposable [`PublicRecallIndex`] for public-eligible dormant spaces (`0`
    /// touches of confined spaces or [`ConfinedRecallIndex`]).
    #[must_use]
    pub fn recall_public_dormant(&self, query: RecallQuery) -> Vec<RecallEntry> {
        self.public_recall_index.query(query)
    }

    /// Returns the count of dormant spaces currently indexed in [`PublicRecallIndex`] (`0`-bit
    /// invariant under confined activity).
    #[inline(always)]
    #[must_use]
    pub fn public_recall_count(&self) -> usize {
        self.public_recall_index.len()
    }

    /// Returns the deterministic heap byte footprint owned by [`PublicRecallIndex`] (`0 B` per
    /// confined space; strictly `0`-bit invariant under confined churn).
    #[inline(always)]
    #[must_use]
    pub fn public_recall_ram_bytes(&self) -> usize {
        self.public_recall_index.estimated_ram_bytes()
    }

    /// Queries the `EA-04`-sealed [`ConfinedRecallIndex`] for confined dormant spaces.
    ///
    /// # Errors
    /// Returns [`RuntimeError::BroadcastLockoutActive`] when irreversible `PublicOnly` broadcast
    /// lockout is latched.
    pub fn recall_confined_dormant(
        &self,
        query: RecallQuery,
    ) -> Result<ConfinedRecallBatch, RuntimeError> {
        if self.is_public_only_locked() {
            return Err(RuntimeError::BroadcastLockoutActive(SpaceId(0)));
        }
        Ok(self.confined_recall_index.query(query))
    }

    /// Discards and deterministically rebuilds the disposable zone-separated recall indices from
    /// live graph dormancy without touching persisted `.lmnkl` files or resident RAM states.
    pub fn rebuild_recall_indices(&mut self) {
        let pager = &self.obs.pager;
        let graph = pager.graph();
        let dynamic = pager.dynamic();
        let observer = &self.obs.observer_index;
        self.public_recall_index
            .rebuild_from_dormant(graph, dynamic, observer, |sid| {
                pager.resident_state(sid).is_some()
            });
        if self.is_public_only_locked() {
            self.confined_recall_index.zero_scrub();
        } else {
            self.confined_recall_index
                .rebuild_from_dormant(graph, dynamic, observer, |sid| {
                    pager.resident_state(sid).is_some()
                });
        }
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
            .obs
            .pager
            .cold_spec(req.anchor_space)
            .ok_or(OverlayError::UnknownAnchorSpace(req.anchor_space))?;
        let local_strain = self
            .obs
            .telemetry_index
            .live_strain(TelemetryScope::LocalInclusive);
        let prior_epoch = self
            .obs
            .telemetry_index
            .prior_epoch_snapshot(TelemetryScope::LocalInclusive)
            .completed_epoch;
        let biba_pin = self
            .capture_provenance_pin(req.anchor_space, TelemetryScope::LocalInclusive)
            .ok_or(OverlayError::UnknownAnchorSpace(req.anchor_space))?;
        self.overlay_pool.spawn(
            self.obs.pager.graph(),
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
    /// Returns [`OverlayError`] if broadcast lockout is active, `handle`'s [`ProvenancePin4`]
    /// reports `BaseDrift`, `Disabled`, or `ProtectedViolation`, the anchor is fault-isolated, or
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
        let observer = &self.obs.observer_index;
        let faulted = &self.fault_isolated;
        let anchor_space = self.overlay_pool.anchor_of(handle, current_pin, |pid| {
            (
                observer
                    .local_epoch(pid, TelemetryScope::LocalInclusive)
                    .raw(),
                faulted.contains_key(&pid),
            )
        })?;
        if self.fault_isolated.contains_key(&anchor_space) {
            return Err(OverlayError::AnchorFaultIsolated(anchor_space));
        }
        let node = *self
            .obs
            .pager
            .graph()
            .node(anchor_space)
            .ok_or(OverlayError::UnknownAnchorSpace(anchor_space))?;
        let validated_topology = self
            .obs
            .pager
            .graph()
            .validated_topology(anchor_space)
            .ok_or(OverlayError::UnknownAnchorSpace(anchor_space))?;
        let cold = self
            .obs
            .pager
            .cold_spec(anchor_space)
            .ok_or(OverlayError::UnknownAnchorSpace(anchor_space))?;
        let prior_view_obs = self
            .obs
            .telemetry_index
            .project_topology_view_observation(anchor_space, TelemetryScope::LocalInclusive);
        let prior_epoch = self
            .obs
            .telemetry_index
            .prior_epoch_snapshot(TelemetryScope::LocalInclusive)
            .completed_epoch;

        let observer = &self.obs.observer_index;
        let faulted = &self.fault_isolated;
        self.overlay_pool.step_overlay(
            handle,
            current_pin,
            |pid| {
                (
                    observer
                        .local_epoch(pid, TelemetryScope::LocalInclusive)
                        .raw(),
                    faulted.contains_key(&pid),
                )
            },
            OverlayStepParams {
                topology: validated_topology,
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
    /// and returning the exact count expired (`0` while broadcast lockout is active).
    pub fn tick_ephemeral_overlay_decay(&mut self) -> usize {
        if self.is_public_only_locked() {
            return 0;
        }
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
        let observer = &self.obs.observer_index;
        let faulted = &self.fault_isolated;
        let anchor_space = self.overlay_pool.anchor_of(handle, current_pin, |pid| {
            (
                observer
                    .local_epoch(pid, TelemetryScope::LocalInclusive)
                    .raw(),
                faulted.contains_key(&pid),
            )
        })?;
        if self.fault_isolated.contains_key(&anchor_space) {
            return Err(OverlayError::AnchorFaultIsolated(anchor_space));
        }
        let observer = &self.obs.observer_index;
        let faulted = &self.fault_isolated;
        self.overlay_pool.promote(
            self.obs.pager.graph(),
            OverlayPromoteParams {
                handle,
                current_base: current_pin,
                clearance,
                expected_epoch,
                current_macro_epoch: self.obs.macro_epoch,
            },
            |pid| {
                (
                    observer
                        .local_epoch(pid, TelemetryScope::LocalInclusive)
                        .raw(),
                    faulted.contains_key(&pid),
                )
            },
        )
    }

    /// Returns `true` if any ephemeral overlay slot currently retains live transient state in RAM.
    #[inline]
    #[must_use]
    pub(crate) fn has_ephemeral_overlay_residue(&self) -> bool {
        self.overlay_pool.has_transient_residue()
    }

    /// Arbitrates elastic capacity across competing domains through the owned [`ResourceBroker`]
    /// using live [`ObserverIndex`] recency and the effective macro epoch (`PublicOnly` epoch
    /// while irreversible broadcast lockout is active).
    pub fn arbitrate_resources<D: BrokerClient>(
        &mut self,
        readings: &[AxisReading],
        domains: &mut [D],
    ) -> BrokerDecision {
        let effective_epoch = if self.is_public_only_locked() {
            self.obs.telemetry_index.public_macro_epoch()
        } else {
            self.obs.macro_epoch
        };
        self.obs
            .broker
            .arbitrate_tick(readings, domains, &self.obs.observer_index, effective_epoch)
    }

    /// Flushes all dirty resident spaces to the backing [`SpaceStateStore`].
    ///
    /// # Errors
    /// Returns [`RuntimeError`] in ephemeral mode or on backing store I/O failure.
    pub fn flush_all(&mut self) -> Result<usize, RuntimeError> {
        Ok(self.obs.pager.flush_all()?)
    }

    /// Borrows the immutable structural [`TopologyGraph`] for trusted host/adapter wiring.
    ///
    /// All telemetry, epoch-header, pulse, pager occupancy, clock, and Mermaid inspection must route
    /// strictly through [`Self::whole_view`] or [`Self::public_whole_view`].
    #[inline(always)]
    #[must_use]
    pub fn graph(&self) -> &Arc<TopologyGraph> {
        self.obs.pager.graph()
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
        let node = self.obs.pager.graph().node(id)?;
        let res = self.obs.pager.resident_state(id)?;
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

    /// Borrows the public-zone [`PublicTraceStore`] (`0` confined entries; `0`-bit non-interfering
    /// under confined activity).
    #[inline(always)]
    #[must_use]
    pub const fn public_trace_store(&self) -> &PublicTraceStore {
        &self.obs.public_trace_store
    }

    /// Borrows the public-zone [`PublicIngressRing`] (`0` confined entries; strictly `0`-bit
    /// non-interfering under confined activity).
    #[inline(always)]
    #[must_use]
    pub const fn public_ingress_ring(&self) -> &PublicIngressRing {
        &self.obs.public_ingress_ring
    }

    /// Borrows the fixed-capacity public-zone `0x0405` [`PublicRetainedRefRing`] (`0` confined
    /// entries; strictly `0`-bit non-interfering under confined activity).
    #[inline(always)]
    #[must_use]
    pub const fn public_retained_ref_ring(&self) -> &PublicRetainedRefRing {
        &self.obs.public_retained_ref_ring
    }

    /// Records one public cold `.lmnkb` retained node digest into the pre-allocated `0x0405` ring
    /// at the current public step index with strictly `0 B` heap allocation (`INV-09`: confined
    /// operations never invoke this method).
    pub fn record_public_retained_ref(&mut self, domain_tag: u64, node_blake3: [u8; 32]) -> bool {
        let step_index = self.obs.public_ingress_ring.total_recorded();
        self.obs
            .public_retained_ref_ring
            .record(TraceRetainedRefEntry {
                step_index,
                domain_tag,
                node_blake3,
            })
    }

    /// Packages the retained public trace records and automatically recorded public ingress
    /// skeleton ring into a deterministic [`Level1TraceBundle`] ready for legacy `0x0400..=0x0402`
    /// encoding.
    #[must_use]
    pub fn to_level1_trace_bundle(&self) -> Level1TraceBundle {
        self.obs.public_trace_store.to_level1_bundle(
            self.obs.pager.graph().public_base_crc32(),
            self.obs.public_ingress_ring.snapshot_entries(),
        )
    }

    /// Packages the retained public trace records, `0x0402` public ingress skeleton ring, and
    /// paired `0x0403` width-4 public shadow ingress entries into a complete
    /// [`Level1ShadowTraceBundle`] ready for Level-1 `LMNK (profile = 3)` encoding and offline
    /// skeleton replay.
    #[must_use]
    pub fn to_level1_shadow_trace_bundle(&self) -> Level1ShadowTraceBundle {
        let header_flags = if self.obs.public_ingress_ring.is_complete_from_genesis() {
            0
        } else {
            TRACE_HEADER_FLAG_INGRESS_WRAPPED
        };
        self.obs.public_trace_store.to_level1_shadow_bundle(
            self.obs.pager.graph().public_base_crc32(),
            self.obs.public_ingress_ring.snapshot_entries(),
            self.obs.public_ingress_ring.snapshot_shadow_entries(),
            self.obs.pager.decay_unit_sec().raw(),
            header_flags,
        )
    }

    /// Atomically encodes and drains the current public trace + ingress window into a sealed
    /// hash-chained Level-1 segment (`0x0400..=0x0404`, `0xFF01`, optional `0xFF02`).
    ///
    /// Enforces:
    /// - **`INV-09` Zero-Touch**: reads and clears strictly public trace/ingress buffers; confined
    ///   rings are never inspected or modified, and confined interleaving leaves drained bytes and
    ///   hash chains bit-identical.
    /// - **`INV-11` Atomicity**: encoding, hashing, and optional signing execute before any ring
    ///   reset or chain advancement; on error, all public buffers remain completely intact.
    /// - **Continuous State**: execution state, epochs, and [`PageManager`] residency continue
    ///   uninterrupted across segments (`0` wrap loss when drained every `<= 256` steps).
    ///
    /// # Errors
    /// Returns [`TraceCodecError::InvalidContainer`] if zero public ingress steps are buffered,
    /// [`TraceCodecError::LimitExceeded`] if `segment_index` would overflow `u32::MAX`, or any
    /// underlying sealing/signing [`TraceCodecError`] with zero state mutation.
    pub fn drain_public_trace_segment(
        &mut self,
        digest_port: &dyn DigestPort,
        signing_key: Option<&dyn SigningKeyPort>,
    ) -> Result<DrainedTraceSegment, TraceCodecError> {
        if self.obs.public_ingress_ring.is_empty() {
            return Err(TraceCodecError::InvalidContainer);
        }
        let next_segment_index = self
            .obs
            .public_segment_index
            .checked_add(1)
            .ok_or(TraceCodecError::LimitExceeded)?;

        let mut shadow = self.to_level1_shadow_trace_bundle();
        if self.obs.public_retained_ref_ring.overflow_count() > 0 {
            shadow.header_flags |= TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED;
        }
        let steps_drained = shadow.base.ingress.len();
        let records_drained = shadow.base.records.len();
        let retained_refs = self.obs.public_retained_ref_ring.snapshot_entries();
        let retained_refs_drained = retained_refs.len();
        let chain = TraceSegmentChainMeta {
            segment_index: self.obs.public_segment_index,
            start_step_index: self.obs.public_segment_start_step,
            prev_segment_blake3: self.obs.public_prev_segment_blake3,
        };
        let chained_bundle = Level1ChainedSegmentBundle {
            shadow,
            chain,
            retained_refs,
        };

        let (container_bytes, segment_blake3) =
            encode_level1_chained_segment_container_signed_with_digest(
                &chained_bundle,
                digest_port,
                signing_key,
            )?;

        // Commit ring drain and hash-chain advance strictly after encoding & hashing succeed.
        self.obs.public_segment_index = next_segment_index;
        self.obs.public_segment_start_step = self.obs.public_ingress_ring.total_recorded();
        self.obs.public_prev_segment_blake3 = segment_blake3;
        self.obs.clear_public_segment_window();

        Ok(DrainedTraceSegment {
            container_bytes,
            segment_blake3,
            chain,
            steps_drained,
            records_drained,
            retained_refs_drained,
        })
    }

    pub(crate) fn clear_public_segment_window_for_replay(&mut self) {
        self.obs.clear_public_segment_window();
    }

    /// Snapshots retained confined-zone ingress entries in oldest-to-newest chronological order
    /// into an `EA-04` [`ConfinedIngressBatch`] (`None` when irreversible `PublicOnly` broadcast
    /// lockout is active).
    #[must_use]
    pub fn confined_ingress_snapshot(&self) -> Option<ConfinedIngressBatch> {
        if self.is_public_only_locked() {
            return None;
        }
        Some(self.confined_ingress_ring.snapshot_batch())
    }

    /// Snapshots retained confined-zone trace records into an `EA-04` [`ConfinedTraceBatch`]
    /// (`None` when irreversible `PublicOnly` broadcast lockout is active).
    #[must_use]
    pub fn confined_trace_snapshot(&self) -> Option<ConfinedTraceBatch> {
        if self.is_public_only_locked() {
            return None;
        }
        Some(self.confined_trace_store.snapshot_batch())
    }

    /// Returns total confined trace records emitted (`0` while broadcast lockout is active).
    #[inline(always)]
    #[must_use]
    pub fn confined_trace_total_emitted(&self) -> u64 {
        if self.is_public_only_locked() {
            0
        } else {
            self.confined_trace_store.total_emitted()
        }
    }

    pub(crate) fn emit_public_trace(&mut self, mut rec: ShadowTraceRecord) {
        self.public_trace_seq = self.public_trace_seq.saturating_add(1);
        rec.step_index = self.public_trace_seq;
        let _ = self.obs.public_trace_store.record(rec);
    }

    pub(crate) fn emit_confined_trace(&mut self, mut rec: ShadowTraceRecord) {
        if self.is_public_only_locked() {
            return;
        }
        self.confined_trace_seq = self.confined_trace_seq.saturating_add(1);
        rec.step_index = self.confined_trace_seq;
        let _ = self.confined_trace_store.record(rec);
    }

    fn record_residency_release_trace(&mut self, space_id: SpaceId) {
        let Some(node) = self.obs.pager.graph().node(space_id).copied() else {
            return;
        };
        let is_public = is_space_public_eligible(
            node.is_local_only,
            node.transitive_tags,
            node.transitive_restrict,
        );
        let ep = self
            .obs
            .observer_index
            .local_epoch(
                space_id,
                if is_public {
                    TelemetryScope::PublicOnly
                } else {
                    TelemetryScope::LocalInclusive
                },
            )
            .raw();
        let mut rec = ShadowTraceRecord::empty();
        rec.space_id = space_id.0;
        rec.space_epoch = ep;
        rec.domain = node.root_domain.code();
        rec.layer_depth = node.depth;
        rec.channel = TraceChannel::Routine.code();
        rec.shadow_status = ShadowStatus::Nominal.code();
        rec.outcome_lacuna = 0;
        rec.selected_slot = TRACE_NO_SLOT;
        rec.provenance_status = TraceProvenanceStatus::Valid.code();
        rec.diverged_parent_slot = TRACE_NO_SLOT;
        rec.trace_flags = TRACE_FLAG_RESIDENCY_RELEASE;
        rec.set_boundary_facet(BoundaryFacet::RESOURCE, 0);
        if is_public {
            self.emit_public_trace(rec);
        } else {
            self.emit_confined_trace(rec);
        }
    }

    /// Projects a zero-copy, visibility-scoped read-only [`WholeView`] unifying structural
    /// topology, temporal/tension telemetry, epoch headers, residency state, and physical axis
    /// headroom.
    ///
    /// While [`Self::is_public_only_locked`] holds, `scope` is unconditionally clamped to
    /// [`TelemetryScope::PublicOnly`] and zero reference to `overlay_pool` is passed (`None`).
    #[inline(always)]
    #[must_use]
    pub fn whole_view(&self, scope: TelemetryScope) -> WholeView<'_> {
        let effective_scope = if self.is_public_only_locked() {
            TelemetryScope::PublicOnly
        } else {
            scope
        };
        let overlay_pool = match effective_scope {
            TelemetryScope::PublicOnly => None,
            TelemetryScope::LocalInclusive => Some(&self.overlay_pool),
        };
        WholeView::new(&self.obs, overlay_pool)
    }

    /// Projects a strictly [`TelemetryScope::PublicOnly`] zero-copy read-only [`WholeView`].
    #[inline(always)]
    #[must_use]
    pub fn public_whole_view(&self) -> WholeView<'_> {
        self.whole_view(TelemetryScope::PublicOnly)
    }
}
