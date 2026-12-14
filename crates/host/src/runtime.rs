// name: crates/host/src/runtime.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single unified host execution gateway ([`DomainRuntime`]) integrating [`PageManager`],
//! [`ObserverIndex`], [`ResourceBroker`], [`HostPhysicalClock`], and [`MapTelemetryIndex`].
//!
//! Enforces fractal macro synchronization with `Lv.0..=Lv.2` micro axioms:
//! 1. **Two-axis space-epoch clocks**: discrete turn `local_epoch` and 32-parent-turn
//!    `phase_window_bits` at all depths, paired with depth-0 monotonic [`HostPhysicalClock`] and
//!    depth `<= 1` physical absence decay (`depth >= 2` uses `ParentTurns` only).
//! 2. **Flagless freeze & RAM/SSD parity**: identical pre-step absence catch-up path for both
//!    LRU RAM hits and cold `.lmnkl` reloads, with unstepped guards suppressing false
//!    `ClockDrift` on first step.
//! 3. **Active state-bank driving**: updates `DormantSpaceState`'s `TraceBank` and `PendingMap`
//!    (`tick_decay`, `probe_actual`, `top_synthesized` retention, `TraceBank::deposit`) in-step.
//! 4. **Problem-triggered on-demand `Timeless` consultation**: snapshots `KernelState` (`20 B`)
//!    before first step, skips `CrossBoundaryLink` completely on `PULSE_FLAG_NOMINAL_RETURN`, and on
//!    problem triggers consults non-unfolding targets without advancing their clocks before
//!    re-executing cleanly from the saved `KernelState` (`local_epoch += 1` strictly once).
//! 5. **Prior-epoch (`t - 1`) self-cognition & affine `Clearance<Commit>`**: projects self-excluded
//!    `t - 1` telemetry into `PORT_ROLE_TOPOLOGY_VIEW` ports and requires moving an affine
//!    `Clearance<Commit, JunctionMatchInfo>` for structural topology mutations.
//! 6. **Single read-only observation gateway ([`DomainWholeView`])**: all external inspection of
//!    pulses, epoch headers, telemetry snapshots, pager residency, clocks, physical axis headroom,
//!    and write-only Mermaid diagrams routes strictly through [`DomainRuntime::whole_view`] or
//!    [`DomainRuntime::public_whole_view`].

use std::fmt;
use std::sync::Arc;

use liminika_core::{PendingMap, TraceBank, TraceDeposit};
use liminika_kernel::{
    ContactLens, CrossKindTension, JunctionMatchInfo, JunctionPolicy, KernelDecision, KernelInput,
    KernelPolicy, KernelState, LANE_FLAG_EGRESS_PATH, LENS_FLAG_EXTERIOR_AS_PREDICTED,
    ProjectedChannel, StepBudget, project_port_input, step_kernel_validated, unclassified_input,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPulse, CLEARANCE_CODE_OBSERVED, Clearance, Commit, LACUNA_CODE_EXTERIOR,
    LACUNA_CODE_INTERIOR, Lacuna, LogicalEpoch, MAX_PORTS, POLICY_TAG_EGRESS_SINK,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
    PORT_OBS_FLAG_TIMELESS_SOURCE, PULSE_FLAG_CLOCK_DRIFT, PULSE_FLAG_CROSS_KIND_TENSION,
    PULSE_FLAG_EXTERIOR_ALERT, PULSE_FLAG_FAULT, PULSE_FLAG_NOMINAL_RETURN, PULSE_FLAG_OBSERVED,
    PULSE_FLAG_POLICY_VETO, PULSE_FLAG_TIMELESS_DOMAIN, PolicyTag, PortObservation, Q7_MAX,
    Q7_UNIT, Q15_UNIT, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_UPWARD_TAINT_MASK,
    ScopeFrame, TENSION_KIND_CLOCK_DRIFT, TemporalKind, TensionKind, pack_pulse_state,
    propagate_upward, restrict_blocks_egress,
};

use crate::atlas::{AtlasBlueprint, AtlasError, ExecutorSlotId, SpaceId, TopologyAtlas};
use crate::broker::{AxisReading, BrokerDecision, BrokerDomain, BrokerPolicy, ResourceBroker};
use crate::clock::{AbsenceClockMode, DecayUnitSec, HoldTicks, HostPhysicalClock, WallClockSec};
use crate::domain_map::{
    MapTelemetryIndex, PulseVisibility, TelemetryPulseUpdate, TelemetryScope,
    is_pulse_public_eligible, is_space_public_eligible,
};
use crate::observer_index::{
    DEFAULT_WARM_POOL_CAPACITY, ObserverIndex, PHASE_WINDOW_BITS, SpaceEpochHeader,
    is_deviation_pulse,
};
use crate::overlay::{
    MAX_EPHEMERAL_OVERLAYS, OverlayError, OverlayHandle, OverlayPool, OverlaySpawnRequest,
    OverlayStepOutcome, OverlayStepParams, PromotedOverlayRecord,
};
use crate::pager::{
    DEFAULT_LRU_CAPACITY, ExecutorSlotHook, MIN_SIG_BAND_MATCHES, PageManager, PagerError,
    ResidencyTrace, SpaceRollbackRestore, UnfoldedChildOutcome, count_matching_bands,
};
use crate::state_store::{
    DormantSpaceState, HOST_PENDING_CAP, HOST_TRACE_CAP, MAX_ABSENCE_TICKS, SpaceStateStore,
};
use crate::telemetry::HostTelemetrySource;
use crate::whole_view::{DomainWholeView, WholeViewSources};

/// Compact, topology-aware probe parameters for bounded in-memory verification of a
/// [`DomainRuntime`] without exposing `Lv.0`/`Lv.1` wire structs to thin outer shells.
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

/// Deterministic observable summary of a single [`DomainRuntime::step_probe`] turn.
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

/// Borrowed request packet for one [`DomainRuntime::step_domain`] execution turn.
pub struct DomainStepRequest<'a> {
    /// Focal space identifier to step.
    pub focus_id: SpaceId,
    /// Base `Lv.1` kernel observation packet.
    ///
    /// Fail-closed scope contract: `base_input.scope` is forwarded verbatim to resonant `Temporal`
    /// children during recursive unfolding so upper-port taint and `RESTRICT_*` assertions are
    /// never silently truncated. If `base_input.scope.active_mask()` sets any port bit
    /// `>= child.port_count`, `step_kernel` rejects the child fail-closed with `PULSE_FLAG_FAULT`
    /// and zero clearances. `Timeless` children never unfold and are unaffected.
    pub base_input: &'a KernelInput,
    /// Query 4x8-bit locality signature for zero-unfold child resonance discovery.
    pub query_sig: u32,
    /// Live host telemetry source feeding `BoundBank`.
    pub telemetry: &'a dyn HostTelemetrySource,
    /// Shared recursive hop budget bounding both child unfolds and on-demand cross-boundary links.
    pub hop_budget: &'a mut StepBudget,
    /// Current host wall-clock timestamp in UNIX seconds (observed at depth-0 gateway).
    pub now_unix_sec: WallClockSec,
}

/// Complete observable outcome emitted by [`DomainRuntime::step_domain`].
///
/// Intentionally non-`Copy` / non-`Clone` because [`Self::decision`] owns live affine
/// `Clearance<Action/Commit>` witnesses minted by `Lv.1`.
#[derive(Debug)]
pub struct DomainStepOutcome {
    /// Full `Lv.1` kernel decision carrying live affine `Action`/`Commit` clearances.
    pub decision: KernelDecision,
    /// Final stamped `64 B` [`BoundaryPulse`] (including `parent_delta_epochs` and `domain_tag`).
    pub pulse: BoundaryPulse,
    /// Resolved non-veto boundary tension for `focus_id`.
    pub tension: CrossKindTension,
    /// Macro spread in Q0.7 folded across competing resonant child subspaces (`0..=127`).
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
    /// Number of cross-turn [`liminika_core::PendingMap`] matches on `focus_id`.
    pub pending_matches: usize,
    /// `true` when `focus_id` deposited a new or refreshed entry into its `TraceBank`.
    pub trace_deposited: bool,
    /// Spaces evicted from LRU during this turn (in eviction order).
    pub evicted_spaces: Vec<SpaceId>,
    /// Opaque executor slot handles evicted during this turn.
    pub evicted_slots: Vec<ExecutorSlotId>,
    /// Opaque executor slot handles activated or refreshed during this turn.
    pub activated_slots: Vec<ExecutorSlotId>,
}

/// Structured fail-closed error returned by [`DomainRuntime`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DomainRuntimeError {
    /// Underlying [`PageManager`] / atlas / state store / slot hook error.
    Pager(PagerError),
    /// Space targeted by [`DomainRuntime::seed_timeless_pulse`] is not `TemporalKind::Timeless`.
    NotTimelessSpace(SpaceId),
    /// Seeded `BoundaryPulse` failed `Lv.0` invariant validation.
    InvalidSeedPulse,
    /// Configured [`BrokerPolicy`] failed validation.
    InvalidBrokerPolicy,
}

impl fmt::Display for DomainRuntimeError {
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
        }
    }
}

impl std::error::Error for DomainRuntimeError {}

impl From<PagerError> for DomainRuntimeError {
    fn from(e: PagerError) -> Self {
        Self::Pager(e)
    }
}

impl From<AtlasError> for DomainRuntimeError {
    fn from(e: AtlasError) -> Self {
        Self::Pager(PagerError::Atlas(e))
    }
}

/// Single authoritative host runtime gateway integrating paging, epoch clocks, resource
/// arbitration, and prior-epoch typed telemetry.
pub struct DomainRuntime {
    pager: PageManager,
    observer_index: ObserverIndex,
    broker: ResourceBroker,
    physical_clock: HostPhysicalClock,
    telemetry_index: MapTelemetryIndex,
    overlay_pool: OverlayPool,
    macro_epoch: LogicalEpoch,
}

impl DomainRuntime {
    /// Constructs a [`DomainRuntime`] using [`DEFAULT_LRU_CAPACITY`] (`8`) from a declarative
    /// [`AtlasBlueprint`].
    ///
    /// # Errors
    /// Returns [`DomainRuntimeError`] if blueprint validation or static taint auditing fails.
    pub fn with_default_lru(
        blueprint: &AtlasBlueprint,
        store: Box<dyn SpaceStateStore>,
        default_decay: DecayUnitSec,
        origin_unix_sec: WallClockSec,
    ) -> Result<Self, DomainRuntimeError> {
        Self::new(
            blueprint,
            store,
            DEFAULT_LRU_CAPACITY,
            default_decay,
            origin_unix_sec,
        )
    }

    /// Constructs a [`DomainRuntime`] from a declarative [`AtlasBlueprint`], initializing all
    /// `Timeless` spaces with non-empty anchor pulses so first-turn cross-boundary consultations
    /// never miss.
    ///
    /// # Errors
    /// Returns [`DomainRuntimeError`] if blueprint validation or static taint auditing fails.
    pub fn new(
        blueprint: &AtlasBlueprint,
        store: Box<dyn SpaceStateStore>,
        lru_capacity: usize,
        default_decay: DecayUnitSec,
        origin_unix_sec: WallClockSec,
    ) -> Result<Self, DomainRuntimeError> {
        let mut pager = PageManager::from_blueprint(blueprint, store, lru_capacity, default_decay)?;
        let space_count = pager.atlas().len();
        let observer_index = ObserverIndex::for_atlas(pager.atlas(), DEFAULT_WARM_POOL_CAPACITY);
        let default_broker_policy = BrokerPolicy {
            pressure_enter_headroom_q7: 32,
            pressure_exit_headroom_q7: 64,
            evict_hold: HoldTicks::new(2),
            suspend_hold: HoldTicks::new(4),
            restore_hold: HoldTicks::new(2),
        };
        let broker = ResourceBroker::new(default_broker_policy)
            .ok_or(DomainRuntimeError::InvalidBrokerPolicy)?;
        let physical_clock = HostPhysicalClock::new(origin_unix_sec);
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
        })
    }

    /// Configures a custom [`BrokerPolicy`] on the owned [`ResourceBroker`].
    ///
    /// # Errors
    /// Returns [`DomainRuntimeError::InvalidBrokerPolicy`] if `policy` fails validation.
    pub fn with_broker_policy(mut self, policy: BrokerPolicy) -> Result<Self, DomainRuntimeError> {
        self.broker = ResourceBroker::new(policy).ok_or(DomainRuntimeError::InvalidBrokerPolicy)?;
        Ok(self)
    }

    /// Configures maximum resonant children unfolded per parent turn (`>= 1`).
    pub fn set_max_unfolds_per_parent(&mut self, max_unfolds: usize) {
        self.pager.set_max_unfolds_per_parent(max_unfolds);
    }

    /// Explicitly seeds or updates the dormant anchor [`BoundaryPulse`] for a
    /// [`TemporalKind::Timeless`] space (strictly preserving `epoch_id == LogicalEpoch::ZERO`
    /// and `PULSE_FLAG_TIMELESS_DOMAIN`).
    ///
    /// # Errors
    /// Returns [`DomainRuntimeError`] if `space_id` is unknown, not `Timeless`, or `pulse` fails
    /// `Lv.0` invariant validation.
    pub fn seed_timeless_pulse(
        &mut self,
        space_id: SpaceId,
        mut pulse: BoundaryPulse,
    ) -> Result<(), DomainRuntimeError> {
        let node = self
            .pager
            .atlas()
            .node(space_id)
            .ok_or(PagerError::UnknownSpace(space_id))?;
        if node.temporal_kind != TemporalKind::Timeless {
            return Err(DomainRuntimeError::NotTimelessSpace(space_id));
        }
        pulse.epoch_id = LogicalEpoch::ZERO;
        pulse.parent_delta_epochs = 0;
        pulse.domain_tag = node.domain_tag;
        pulse.pulse_flags |= PULSE_FLAG_TIMELESS_DOMAIN;
        if !pulse.validate_invariants() {
            return Err(DomainRuntimeError::InvalidSeedPulse);
        }
        self.pager.dynamic_mut().seed_dormant_pulse(space_id, pulse);
        Ok(())
    }

    /// Executes one full domain turn rooted at `req.focus_id` with unified RAM/disk absence
    /// catch-up, in-step `TraceBank`/`PendingMap` execution, prior-epoch (`t - 1`) self-map
    /// injection, and problem-triggered on-demand `Timeless` cross-boundary consultation.
    ///
    /// # Errors
    /// Returns [`DomainRuntimeError`] if `focus_id` is unknown, `.lmnkl` reload fails closed, or
    /// an executor slot hook fails.
    pub fn step_domain(
        &mut self,
        req: DomainStepRequest<'_>,
        hook: Option<&mut dyn ExecutorSlotHook>,
    ) -> Result<DomainStepOutcome, DomainRuntimeError> {
        // Phase 0 read-only pre-validation before any clock, observer, or residency mutation.
        if self.pager.atlas().node(req.focus_id).is_none()
            || self.pager.cold_spec(req.focus_id).is_none()
            || self
                .pager
                .atlas()
                .validated_topology_owned(req.focus_id)
                .is_none()
        {
            return Err(DomainRuntimeError::Pager(PagerError::UnknownSpace(
                req.focus_id,
            )));
        }

        let prev_clock = self.physical_clock;
        let (physical_sec_epoch, _delta_phys) = self.physical_clock.observe(req.now_unix_sec);
        let turn_macro_epoch = self.macro_epoch.next();
        let turn_input_confidential = input_has_confidential_observation(req.base_input);
        let mut ctx = DomainStepCtx {
            base_input: req.base_input,
            query_sig: req.query_sig,
            telemetry: req.telemetry,
            hop_budget: req.hop_budget,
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
                // Roll back all partially executed child/sibling mutations AND speculative epoch/
                // pulse hydrations so a failed turn leaves zero persistent or in-memory drift.
                self.physical_clock = prev_clock;
                for snap in ctx.rollback_log.into_iter().rev() {
                    self.observer_index.restore_exact(
                        snap.space_id,
                        snap.prev_header,
                        snap.prev_macro_epoch,
                    );
                    self.pager.rollback_space_execution(
                        SpaceRollbackRestore {
                            id: snap.space_id,
                            prev_state: snap.prev_state,
                            prev_pulse: snap.prev_pulse,
                            prev_step_count: snap.prev_step_count,
                            prev_dirty: snap.prev_dirty,
                            was_resident_before_turn: snap.was_resident_before_turn,
                        },
                        &ctx.newly_loaded_spaces,
                    );
                }
                for (space_id, prev_pulse, prev_step_count, prev_dirty) in
                    ctx.hydrated_pulses.into_iter().rev()
                {
                    self.pager.dynamic_mut().restore_entry(
                        space_id,
                        prev_pulse,
                        prev_step_count,
                        prev_dirty,
                    );
                }
                for (space_id, prev_header, prev_macro_epoch) in
                    ctx.hydrated_headers.into_iter().rev()
                {
                    self.observer_index
                        .restore_exact(space_id, prev_header, prev_macro_epoch);
                }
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
        Ok(DomainStepOutcome {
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
            pending_matches: focus_exec.pending_matches,
            trace_deposited: focus_exec.trace_deposited,
            evicted_spaces: ctx.trace.evicted_spaces,
            evicted_slots: ctx.trace.evicted_slots,
            activated_slots: ctx.trace.activated_slots,
        })
    }

    /// Atomically replaces the active [`TopologyAtlas`] **only** after consuming an affine `Lv.1`
    /// [`Clearance<Commit, JunctionMatchInfo>`] by value.
    ///
    /// Flushes dirty persistent state, notifies `hook` of resident slot evictions, rebuilds
    /// `ObserverIndex` and `MapTelemetryIndex` for the new atlas, and re-seeds `Timeless` anchors.
    ///
    /// # Errors
    /// Returns [`DomainRuntimeError`] if clearance validation, new blueprint auditing, or flush
    /// fails.
    pub fn commit_topology_mutation(
        &mut self,
        clearance: Clearance<Commit, JunctionMatchInfo>,
        next_blueprint: &AtlasBlueprint,
        default_evap: DecayUnitSec,
        hook: Option<&mut (dyn ExecutorSlotHook + '_)>,
    ) -> Result<(), DomainRuntimeError> {
        self.pager
            .commit_atlas_mutation_impl(clearance, next_blueprint, default_evap, hook)?;
        let space_count = self.pager.atlas().len();
        self.observer_index =
            ObserverIndex::for_atlas(self.pager.atlas(), DEFAULT_WARM_POOL_CAPACITY);
        self.telemetry_index = MapTelemetryIndex::new(space_count);
        self.overlay_pool.clear_all();
        seed_all_timeless_anchors(&mut self.pager);
        Ok(())
    }

    /// Spawns a bounded `local_only` ephemeral overlay anchored to an existing `local_only` space
    /// when local-plane [`crate::BoundaryStrain`] meets `req.min_strain_threshold`.
    ///
    /// Never mutates immutable [`TopologyAtlas`], `public_plane`, `public_macro_epoch`, or backing
    /// [`SpaceStateStore`] persistence.
    ///
    /// # Errors
    /// Returns [`OverlayError`] if the anchor space is unknown, not `local_only`, local strain is
    /// below threshold, or the bounded overlay pool is full.
    pub fn spawn_ephemeral_overlay(
        &mut self,
        req: OverlaySpawnRequest,
    ) -> Result<OverlayHandle, OverlayError> {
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
        self.overlay_pool.spawn(
            self.pager.atlas(),
            local_strain,
            cold.bound_specs,
            prior_epoch,
            req,
        )
    }

    /// Steps one active `local_only` ephemeral overlay against its anchor's immutable
    /// [`liminika_kernel::ValidatedTopology`] and committed prior-epoch (`t - 1`) `observes`
    /// telemetry without touching `TopologyAtlas`, `PageManager`, `public_plane`, or disk storage.
    ///
    /// Automatically invokes zero-residue `delete_state` if [`liminika_kernel::EnergyTrace`]
    /// decays to `0` on this step.
    ///
    /// # Errors
    /// Returns [`OverlayError::StaleHandle`] if `handle` is stale, expired, or generation-mismatched.
    pub fn step_ephemeral_overlay(
        &mut self,
        handle: OverlayHandle,
        base_input: &KernelInput,
        telemetry: &dyn HostTelemetrySource,
    ) -> Result<OverlayStepOutcome, OverlayError> {
        let anchor_space = self.overlay_pool.anchor_of(handle)?;
        let node = *self
            .pager
            .atlas()
            .node(anchor_space)
            .ok_or(OverlayError::UnknownAnchorSpace(anchor_space))?;
        let validated_topology = self
            .pager
            .atlas()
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
            OverlayStepParams {
                topology: validated_topology.as_ref(),
                bound_specs: cold.bound_specs,
                residual: cold.residual,
                domain_tag: node.domain_tag,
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
    /// Returns [`OverlayError::StaleHandle`] if `handle` is already deleted, expired, or mismatched.
    pub fn delete_ephemeral_overlay_state(
        &mut self,
        handle: OverlayHandle,
    ) -> Result<(), OverlayError> {
        self.overlay_pool.delete_state(handle)
    }

    /// Promotes an active `local_only` ephemeral overlay into the local-only promoted ledger
    /// **only** after consuming an affine, epoch-bound `Lv.1`
    /// [`Clearance<Commit, JunctionMatchInfo>`] free of `UNTRUSTED_IN` and `RESTRICT_EPHEMERAL`.
    ///
    /// Error-atomic: any failed quarantine check leaves the overlay slot untouched. On success,
    /// the promoted record remains strictly `local_only` and the transient slot is scrubbed via
    /// `delete_state`.
    ///
    /// # Errors
    /// Returns [`OverlayError`] on stale handle, decayed overlay, or invalid/mismatched clearance.
    pub fn promote_ephemeral_overlay(
        &mut self,
        handle: OverlayHandle,
        clearance: Clearance<Commit, JunctionMatchInfo>,
        expected_epoch: LogicalEpoch,
    ) -> Result<PromotedOverlayRecord, OverlayError> {
        self.overlay_pool.promote(
            self.pager.atlas(),
            handle,
            clearance,
            expected_epoch,
            self.macro_epoch,
        )
    }

    /// Returns `true` if any ephemeral overlay slot currently retains live transient state in RAM.
    #[inline]
    #[must_use]
    pub fn has_ephemeral_overlay_residue(&self) -> bool {
        self.overlay_pool.has_transient_residue()
    }

    /// Arbitrates elastic capacity across competing domains through the owned [`ResourceBroker`]
    /// using live [`ObserverIndex`] recency and the current macro epoch.
    pub fn arbitrate_resources<D: BrokerDomain>(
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
    /// Returns [`DomainRuntimeError`] in ephemeral mode or on backing store I/O failure.
    pub fn flush_all(&mut self) -> Result<usize, DomainRuntimeError> {
        Ok(self.pager.flush_all()?)
    }

    /// Borrows the immutable structural [`TopologyAtlas`] for trusted host/adapter wiring.
    ///
    /// All telemetry, epoch-header, pulse, pager occupancy, clock, and Mermaid inspection must route
    /// strictly through [`Self::whole_view`] or [`Self::public_whole_view`].
    #[inline(always)]
    #[must_use]
    pub fn atlas(&self) -> &Arc<TopologyAtlas> {
        self.pager.atlas()
    }

    /// Borrows the live [`crate::state_store::DormantSpaceState`] of `id` when currently resident
    /// in the LRU working set (`None` when dormant).
    #[must_use]
    pub fn resident_state(&self, id: SpaceId) -> Option<&crate::state_store::DormantSpaceState> {
        self.pager.resident_state(id)
    }

    /// Non-mutating preview of `id`'s surviving `TraceBank` and `PendingMap` after applying the
    /// exact absence catch-up and active-turn decay ticks that `step_domain` will execute at
    /// `now_unix_sec`.
    ///
    /// Consults resident RAM state first and falls back read-only to persisted cold state
    /// (`PersistenceMode::Persistent`) without mutating LRU residency (`None` only when `id` is
    /// unknown, unstepped with no persisted snapshot, or unbacked in `PersistenceMode::Ephemeral`).
    #[must_use]
    pub fn preview_surviving_banks(
        &self,
        id: SpaceId,
        now_unix_sec: WallClockSec,
    ) -> Option<(TraceBank<HOST_TRACE_CAP>, PendingMap<HOST_PENDING_CAP>)> {
        let persisted_fallback;
        let res = match self.pager.resident_state(id) {
            Some(r) => r,
            None => {
                persisted_fallback = self.pager.peek_persisted_state(id).ok().flatten()?;
                &persisted_fallback
            }
        };
        let node = self.pager.atlas().node(id)?;
        let cold = self.pager.cold_spec(id)?;
        let mut trace_bank = res.trace_bank;
        let mut pending_map = res.pending_map;
        if node.temporal_kind == TemporalKind::Temporal
            && res.meta.logical_epoch_id != LogicalEpoch::ZERO
        {
            let parent_epoch = node.parent.map(|p| {
                let ep = self.observer_index.local_epoch(p);
                if ep != LogicalEpoch::ZERO {
                    ep
                } else if let Some(p_res) = self.pager.resident_state(p)
                    && p_res.meta.logical_epoch_id != LogicalEpoch::ZERO
                {
                    p_res.meta.logical_epoch_id
                } else if let Ok(Some(persisted)) = self.pager.peek_persisted_state(p) {
                    persisted.meta.logical_epoch_id
                } else {
                    LogicalEpoch::ZERO
                }
            });
            let parent_delta = if self.observer_index.local_epoch(id) != LogicalEpoch::ZERO {
                self.observer_index.parent_delta_preview(id, parent_epoch)
            } else {
                parent_epoch.map_or(0, |pe| pe.elapsed_since(res.meta.last_seen_parent_epoch))
            };
            let absence_ticks = if cold.absence_mode.is_disabled() {
                0
            } else {
                match cold.absence_mode {
                    AbsenceClockMode::HostPhysicalSec(_) => cold.absence_mode.physical_sec_ticks(
                        now_unix_sec,
                        res.meta.last_active_unix_sec,
                        MAX_ABSENCE_TICKS,
                    ),
                    AbsenceClockMode::ParentTurns(_) => cold
                        .absence_mode
                        .parent_turn_ticks(parent_delta, MAX_ABSENCE_TICKS),
                }
            };
            let total_ticks = absence_ticks.saturating_add(1);
            for _ in 0..total_ticks {
                let _ = trace_bank.decay_all(cold.residual.decay_shift);
                let _ = pending_map.tick_decay(cold.residual.decay_shift);
            }
        }
        Some((trace_bank, pending_map))
    }

    /// Projects a zero-copy, visibility-scoped read-only [`DomainWholeView`] unifying structural
    /// topology, temporal/tension telemetry, worldline headers, residency state, and physical axis
    /// headroom.
    #[inline(always)]
    #[must_use]
    pub fn whole_view(&self, scope: TelemetryScope) -> DomainWholeView<'_> {
        DomainWholeView::new(
            scope,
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

    /// Projects a strictly [`TelemetryScope::PublicOnly`] zero-copy read-only [`DomainWholeView`].
    #[inline(always)]
    #[must_use]
    pub fn public_whole_view(&self) -> DomainWholeView<'_> {
        self.whole_view(TelemetryScope::PublicOnly)
    }

    /// Executes a bounded, topology-aware simulation probe against `probe.focus_id` using the live
    /// [`Self::step_domain`] pipeline (`0` mock logic).
    ///
    /// # Errors
    /// Returns [`DomainRuntimeError`] if `probe.focus_id` is unknown or stepping fails.
    pub fn step_probe(
        &mut self,
        probe: &SimulationProbe,
        telemetry: &dyn HostTelemetrySource,
    ) -> Result<ProbeStepReport, DomainRuntimeError> {
        let node = *self
            .pager
            .atlas()
            .node(probe.focus_id)
            .ok_or(DomainRuntimeError::Pager(PagerError::UnknownSpace(
                probe.focus_id,
            )))?;
        let topo = *self
            .pager
            .atlas()
            .validated_topology_owned(probe.focus_id)
            .ok_or(DomainRuntimeError::Pager(PagerError::UnknownSpace(
                probe.focus_id,
            )))?
            .inner();
        let port_count = usize::from(topo.port_count).min(MAX_PORTS);
        let eff_sig = if probe.query_sig == 0 {
            node.locality_sig_hint
        } else {
            probe.query_sig
        };

        let mut egress_port_mask = 0u16;
        let mut first_egress_slot: Option<usize> = None;
        for (slot, port) in topo.ports.iter().enumerate().take(port_count) {
            if port.policy_tag.has_any(POLICY_TAG_EGRESS_SINK) {
                egress_port_mask |= 1u16 << slot;
                if first_egress_slot.is_none() {
                    first_egress_slot = Some(slot);
                }
            }
        }

        let read_mask: u16 = if port_count > 0 { 1u16 } else { 0u16 };
        let write_mask: u16 = if probe.request_egress {
            match first_egress_slot {
                Some(slot) => 1u16 << slot,
                None if port_count > 0 => 1u16,
                None => 0u16,
            }
        } else {
            0u16
        };

        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::new(read_mask, write_mask, 0);
        let conflict = probe.conflict_q7.min(Q7_MAX);
        let lacuna_code = if conflict > 0 {
            LACUNA_CODE_EXTERIOR
        } else {
            LACUNA_CODE_INTERIOR
        };
        for slot in 0..port_count {
            input.observations[slot] = PortObservation {
                locality_sig: eff_sig,
                pressure_q15: 0,
                lacuna_code,
                policy_tag: topo.ports[slot].policy_tag.raw(),
                restrict_mask: topo.ports[slot].restrict_mask,
                conflict_q7: conflict,
                deficit_q7: 0,
                confidence_q7: Q7_MAX,
                obs_flags: 0,
                age_epochs: AgeEpochs::ZERO,
                reserved: 0,
            };
        }
        if probe.inject_secret && port_count > 0 {
            input.observations[0].policy_tag |= POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
            input.observations[0].restrict_mask |= RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS;
            if port_count >= 2 {
                input.observations[1].policy_tag |= POLICY_TAG_UNTRUSTED_IN;
                input.scope = ScopeFrame::new(read_mask | 0b0010, write_mask, 0);
            }
        }

        let mut hop_budget = StepBudget::new(probe.hop_budget.clamp(1, 16));
        let outcome = self.step_domain(
            DomainStepRequest {
                focus_id: probe.focus_id,
                base_input: &input,
                query_sig: eff_sig,
                telemetry,
                hop_budget: &mut hop_budget,
                now_unix_sec: probe.now_unix_sec,
            },
            None,
        )?;

        let primary = usize::from(outcome.decision.lane.primary_lane);
        let selected_lane_is_egress = primary < usize::from(topo.lane_count)
            && (topo.lanes[primary].lane_flags & LANE_FLAG_EGRESS_PATH) != 0;
        let egress_authorized = outcome.decision.action_clearance().is_some()
            && (selected_lane_is_egress || (write_mask & egress_port_mask) != 0);
        let policy_vetoed = outcome.decision.turn_taint_vetoed
            || (outcome.pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0;
        let faulted = (outcome.pulse.pulse_flags & PULSE_FLAG_FAULT) != 0
            || outcome
                .unfolded_children
                .iter()
                .any(|c| (c.child_pulse.pulse_flags & PULSE_FLAG_FAULT) != 0);
        let pulse_has_confidential_markers =
            (outcome.pulse.active_tag_mask & (POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)) != 0
                || (outcome.pulse.taint_restrict_mask & (RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS))
                    != 0;

        Ok(ProbeStepReport {
            focus_id: probe.focus_id,
            is_local_only: node.is_local_only,
            policy_vetoed,
            faulted,
            egress_authorized,
            pulse_has_confidential_markers,
            tension_q7: outcome.pulse.tension_q7,
            local_epoch: outcome.pulse.epoch_id.raw(),
            unfolded_count: outcome.unfolded_children.len(),
        })
    }

    /// Spawns, steps once, and deterministically scrubs a bounded `local_only` ephemeral overlay
    /// anchored to `anchor_space`, verifying zero transient residue on return.
    ///
    /// # Errors
    /// Returns [`OverlayError`] if `anchor_space` is unknown, not `local_only`, or overlay stepping
    /// fails.
    pub fn probe_local_overlay_lifecycle(
        &mut self,
        anchor_space: SpaceId,
        telemetry: &dyn HostTelemetrySource,
    ) -> Result<bool, OverlayError> {
        let handle = self.spawn_ephemeral_overlay(OverlaySpawnRequest::for_local_space(
            anchor_space,
            0x00A1_B2C3,
        ))?;
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::new(1, 0, 0);
        input.observations[0] = PortObservation {
            locality_sig: 0x00A1_B2C3,
            pressure_q15: 0,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            policy_tag: POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY,
            restrict_mask: RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            conflict_q7: 64,
            deficit_q7: 0,
            confidence_q7: Q7_MAX,
            obs_flags: 0,
            age_epochs: AgeEpochs::ZERO,
            reserved: 0,
        };
        match self.step_ephemeral_overlay(handle, &input, telemetry) {
            Ok(outcome) => {
                if !outcome.expired {
                    self.delete_ephemeral_overlay_state(handle)?;
                }
                Ok(!self.has_ephemeral_overlay_residue())
            }
            Err(err) => {
                let _ = self.delete_ephemeral_overlay_state(handle);
                Err(err)
            }
        }
    }

    fn resolve_temporal_local_epoch(
        &mut self,
        id: SpaceId,
        ctx: &mut DomainStepCtx<'_, '_>,
    ) -> Result<LogicalEpoch, DomainRuntimeError> {
        let cur = self.observer_index.local_epoch(id);
        if cur != LogicalEpoch::ZERO {
            return Ok(cur);
        }
        if let Some(res) = self.pager.resident_state(id) {
            let meta = res.meta;
            if meta.logical_epoch_id != LogicalEpoch::ZERO {
                let prev_hdr = self.observer_index.header(id).copied().unwrap_or_default();
                let prev_macro = self.observer_index.last_active_macro_epoch(id);
                ctx.hydrated_headers.push((id, prev_hdr, prev_macro));
                let _ = self.observer_index.restore_epoch_header(
                    id,
                    meta.logical_epoch_id,
                    meta.last_seen_parent_epoch,
                    meta.phase_window_bits,
                );
                return Ok(meta.logical_epoch_id);
            }
        }
        if let Some(persisted) = self.pager.peek_persisted_state(id)? {
            let meta = persisted.meta;
            let prev_hdr = self.observer_index.header(id).copied().unwrap_or_default();
            let prev_macro = self.observer_index.last_active_macro_epoch(id);
            ctx.hydrated_headers.push((id, prev_hdr, prev_macro));
            let _ = self.observer_index.restore_epoch_header(
                id,
                meta.logical_epoch_id,
                meta.last_seen_parent_epoch,
                meta.phase_window_bits,
            );
            if meta.last_pulse.epoch_id != LogicalEpoch::ZERO {
                let prev_pulse = self
                    .pager
                    .dynamic()
                    .pulse(id)
                    .copied()
                    .unwrap_or_else(BoundaryPulse::zeroed);
                let prev_step = self.pager.dynamic().step_count(id);
                let prev_dirty = self.pager.dynamic().is_dirty(id);
                ctx.hydrated_pulses
                    .push((id, prev_pulse, prev_step, prev_dirty));
                self.pager
                    .dynamic_mut()
                    .seed_dormant_pulse(id, meta.last_pulse);
            }
            return Ok(meta.logical_epoch_id);
        }
        Ok(LogicalEpoch::ZERO)
    }

    fn step_space_recursive(
        &mut self,
        space_id: SpaceId,
        depth: u8,
        ctx: &mut DomainStepCtx<'_, '_>,
    ) -> Result<SingleSpaceExec, DomainRuntimeError> {
        let self_is_temporal = self
            .pager
            .atlas()
            .node(space_id)
            .is_some_and(|n| n.temporal_kind == TemporalKind::Temporal);
        let children: Vec<SpaceId> = self.pager.atlas().children(space_id).to_vec();
        let mut resonant_candidates: Vec<(SpaceId, u8, u8)> = Vec::new();
        for child_id in children {
            let Some(child_node) = self.pager.atlas().node(child_id) else {
                continue;
            };
            // Timeless spaces are passive and never unfold during concrete temporal recursion.
            if child_node.temporal_kind == TemporalKind::Timeless {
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
        // eviction while unfolding resonant children so children synchronize to the parent's current
        // turn rather than lagging 1 turn behind.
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

        let unfold_res: Result<(), DomainRuntimeError> = (|| {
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
                    .atlas()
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
        ctx: &mut DomainStepCtx<'_, '_>,
    ) -> Result<SingleSpaceExec, DomainRuntimeError> {
        let prev_pulse_pre_load = self
            .pager
            .dynamic()
            .pulse(id)
            .copied()
            .unwrap_or_else(BoundaryPulse::zeroed);
        let prev_step_pre_load = self.pager.dynamic().step_count(id);
        let prev_dirty_pre_load = self.pager.dynamic().is_dirty(id);
        let prev_header_pre_load = self.observer_index.header(id).copied().unwrap_or_default();
        let prev_macro_pre_load = self.observer_index.last_active_macro_epoch(id);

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
            .atlas()
            .node(id)
            .ok_or(PagerError::UnknownSpace(id))?;
        let validated_topology = self
            .pager
            .atlas()
            .validated_topology_owned(id)
            .ok_or(PagerError::UnknownSpace(id))?;
        let topology = *validated_topology.inner();
        let cold = self
            .pager
            .cold_spec(id)
            .ok_or(PagerError::UnknownSpace(id))?;

        let (parent_epoch, parent_in_flight) = match node.parent {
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
        let prev_header = self.observer_index.header(id).copied().unwrap_or_default();
        let prev_macro_epoch = self.observer_index.last_active_macro_epoch(id);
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

        let host_clock_drift = !is_unstepped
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
            } else if host_clock_drift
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
            contact_lens: ContactLens::open(ctx.query_sig, LENS_FLAG_EXTERIOR_AS_PREDICTED),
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
                || host_clock_drift);

        if problem_triggered {
            let links: Vec<_> = self.pager.atlas().cross_links(id).to_vec();
            if !links.is_empty() {
                let mut enriched_input = live_input;
                for link in links {
                    if !ctx.hop_budget.try_consume() {
                        break;
                    }
                    let Some(target_node) = self.pager.atlas().node(link.target).copied() else {
                        continue;
                    };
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

        // Drive TraceBank & PendingMap on concrete Temporal spaces.
        let mut pending_matches = 0usize;
        let mut trace_deposited = false;
        if node.temporal_kind == TemporalKind::Temporal {
            let state = self.pager.resident_state_mut(res_idx);
            let _ = state.trace_bank.decay_all(cold.residual.decay_shift);
            let _ = state.pending_map.tick_decay(cold.residual.decay_shift);

            // Probe retained Predicted hypotheses against observed concrete Interior ports via
            // canonical Lv.1 contact projection (zero hand-crafted channel masks).
            if !state.pending_map.is_empty() {
                let active_mask = live_input.scope.active_mask();
                let mut probe_budget = StepBudget::new(MAX_PORTS as u8);
                let mut scan = active_mask;
                while scan != 0 {
                    let p = scan.trailing_zeros() as usize;
                    scan &= scan - 1;
                    if p >= p_limit {
                        continue;
                    }
                    let pspec = topology.ports[p];
                    if pspec.is_timeless() || pspec.is_topology_view() {
                        continue;
                    }
                    let obs = live_input.observations[p];
                    if matches!(obs.lacuna(), Lacuna::Interior) {
                        let res = unclassified_input(p as u16, pspec, obs);
                        if let Some(ProjectedChannel::Actual(actual_face)) =
                            project_port_input(&policy.contact_lens, &res, &mut probe_budget)
                            && state
                                .pending_map
                                .probe_actual(&actual_face, &policy.junction_policy)
                                .is_some()
                        {
                            pending_matches += 1;
                        }
                    }
                }
            }

            if let Some(synth) = decision.junctions.top_synthesized {
                let _ = state
                    .pending_map
                    .retain_predicted(synth, state.kernel_state.epoch_id);
            }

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

        // Stamp host epoch metadata onto BoundaryPulse & sync ObserverIndex + HostMeta.
        let _ = self
            .observer_index
            .record_macro_activity(id, ctx.turn_macro_epoch);
        if node.temporal_kind == TemporalKind::Temporal {
            let parent_delta = self.observer_index.record_step(id, parent_epoch);
            decision.pulse.parent_delta_epochs = parent_delta;
            decision.pulse.domain_tag = node.domain_tag;
            if host_clock_drift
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

            let hdr = self.observer_index.header(id).copied().unwrap_or_default();
            let state = self.pager.resident_state_mut(res_idx);
            state.meta.logical_epoch_id = state.kernel_state.epoch_id;
            state.meta.last_active_unix_sec =
                state.meta.last_active_unix_sec.high_water(ctx.now_unix_sec);
            state.meta.last_seen_parent_epoch = hdr.last_seen_parent_epoch;
            state.meta.phase_window_bits = hdr.phase_window_bits;
            state.meta.last_pulse = decision.pulse;
        } else {
            decision.pulse.parent_delta_epochs = 0;
            decision.pulse.domain_tag = node.domain_tag;
            self.pager.resident_state_mut(res_idx).meta.last_pulse = decision.pulse;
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
            pending_matches,
            trace_deposited,
        })
    }
}

fn seed_all_timeless_anchors(pager: &mut PageManager) {
    let anchors: Vec<(SpaceId, BoundaryPulse)> = (0..pager.atlas().len())
        .filter_map(|idx| {
            let id = SpaceId(idx as u32);
            let node = pager.atlas().node(id)?;
            if node.temporal_kind != TemporalKind::Timeless {
                return None;
            }
            let mut pulse = BoundaryPulse::zeroed();
            pulse.epoch_id = LogicalEpoch::ZERO;
            pulse.locality_sig = node.locality_sig_hint;
            pulse.domain_tag = node.domain_tag;
            pulse.state_code = pack_pulse_state(LACUNA_CODE_INTERIOR, CLEARANCE_CODE_OBSERVED);
            pulse.confidence_q7 = Q7_UNIT;
            pulse.active_tag_mask = node.transitive_tags.raw();
            pulse.taint_restrict_mask = node.transitive_restrict & RESTRICT_UPWARD_TAINT_MASK;
            pulse.pulse_flags = PULSE_FLAG_TIMELESS_DOMAIN | PULSE_FLAG_OBSERVED;
            Some((id, pulse))
        })
        .collect();
    for (id, pulse) in anchors {
        pager.dynamic_mut().seed_dormant_pulse(id, pulse);
    }
}

fn collect_active_input_taint(input: &KernelInput, port_limit: usize) -> (PolicyTag, u8) {
    let mut tags = PolicyTag::NONE;
    let mut restrict = 0u8;
    let mut scan = input.scope.active_mask();
    while scan != 0 {
        let p = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        if p < port_limit {
            tags = tags.union(input.observations[p].tags());
            restrict = propagate_upward(restrict, input.observations[p].restrict_mask);
        }
    }
    (tags, restrict)
}

fn input_has_confidential_observation(input: &KernelInput) -> bool {
    let (tags, restrict) = collect_active_input_taint(input, MAX_PORTS);
    tags.has_any(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY) || restrict_blocks_egress(restrict)
}

struct PendingTelemetryUpdate {
    space_id: SpaceId,
    subtree_root: SpaceId,
    temporal_kind: TemporalKind,
    pulse: BoundaryPulse,
    macro_spread_q7: u8,
    visibility: PulseVisibility,
    policy_tag: PolicyTag,
    restrict_mask: u8,
}

struct SpaceRollbackSnapshot {
    space_id: SpaceId,
    prev_state: DormantSpaceState,
    prev_pulse: BoundaryPulse,
    prev_step_count: u32,
    prev_dirty: bool,
    prev_header: SpaceEpochHeader,
    prev_macro_epoch: LogicalEpoch,
    was_resident_before_turn: bool,
}

struct DomainStepCtx<'a, 'h> {
    base_input: &'a KernelInput,
    query_sig: u32,
    telemetry: &'a dyn HostTelemetrySource,
    hop_budget: &'a mut StepBudget,
    now_unix_sec: WallClockSec,
    turn_macro_epoch: LogicalEpoch,
    turn_input_confidential: bool,
    pending_parent_epochs: Vec<(SpaceId, LogicalEpoch)>,
    protected_spaces: Vec<SpaceId>,
    uncommitted_spaces: Vec<SpaceId>,
    newly_loaded_spaces: Vec<SpaceId>,
    unfolded: Vec<UnfoldedChildOutcome>,
    dormant_skipped: usize,
    trace: ResidencyTrace,
    pending_telemetry: Vec<PendingTelemetryUpdate>,
    rollback_log: Vec<SpaceRollbackSnapshot>,
    hydrated_headers: Vec<(SpaceId, SpaceEpochHeader, LogicalEpoch)>,
    hydrated_pulses: Vec<(SpaceId, BoundaryPulse, u32, bool)>,
    hook: Option<&'h mut dyn ExecutorSlotHook>,
}

struct SingleSpaceExec {
    decision: KernelDecision,
    macro_spread_q7: u8,
    absence_ticks: u32,
    timeless_links_consulted: usize,
    pending_matches: usize,
    trace_deposited: bool,
}
