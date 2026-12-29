// name: substrate/interpretation/runtime/src/telemetry_map.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Time-aware self-observation domain map SSOT ([`MapTelemetryIndex`], [`MapFilter`],
//! [`TelemetryScope`]) and two-mode escaped Mermaid view projection (Mode 1 static blueprint,
//! Mode 2 live runtime state).
//!
//! Strictly separates machine-readable typed binary SSOT from human-readable Mermaid views and
//! enforces visibility partitioning at the data-structure boundary:
//! - **Public partition (`public_plane` + `public_macro_epoch`)**: records strictly spaces and
//!   turns that satisfy both static and dynamic public eligibility (non-`local_only`, zero
//!   `POLICY_TAG_SECRET`, zero `POLICY_TAG_LOCAL_ONLY`, and zero egress-blocking restrictions).
//!   Portable spaces read **only** this partition through `PORT_ROLE_TOPOLOGY_VIEW`, guaranteeing
//!   bit-exact non-interference from confidential or local-only activity.
//! - **Local partition (`local_plane`)**: records all spaces for local-only observers and host
//!   diagnostics while propagating monotonic upward `PolicyTag` and `RESTRICT_*` taint onto every
//!   projected `PortObservation` (never stripping or zeroing propagated taint).
//! - Mermaid projection is strictly one-way (write-only view), honors [`TelemetryScope`], and
//!   escapes every label through `escape_mermaid_label`.

use std::collections::BTreeSet;

use liminika_liminal::{
    AgeEpochs, BoundaryPulse, LACUNA_CODE_EXTERIOR, Lacuna, LogicalEpoch, POLICY_TAG_DESTRUCTIVE,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN,
    PORT_OBS_FLAG_CROSS_KIND_TENSION, PORT_OBS_FLAG_CROSS_SPACE, PORT_OBS_FLAG_MACRO_SPLIT,
    PULSE_FLAG_BOUND_CEILING, PULSE_FLAG_CLOCK_DRIFT, PULSE_FLAG_CROSS_KIND_TENSION,
    PULSE_FLAG_EXTERIOR_ALERT, PULSE_FLAG_FAULT, PULSE_FLAG_POLICY_VETO, PolicyTag,
    PortObservation, Q7_UNIT, Q15_UNIT, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, TemporalKind,
    TensionKind, propagate_upward, restrict_blocks_egress,
};

use crate::clock::AbsenceClockMode;
use crate::observer_index::ObserverIndex;
use crate::topology_graph::{DynamicSpaceTable, SpaceId, TopologyGraph, escape_mermaid_label};

/// Fixed L1-friendly capacity for top active non-veto tension entries (`16`).
pub const TELEMETRY_TOP_TENSION_CAP: usize = 16;

/// Fixed L1-friendly capacity for depth-1 subtree telemetry summaries (`32`).
pub const TELEMETRY_SUBTREE_SUMMARY_CAP: usize = 32;

/// Saturated upper ceiling for cold-path [`BoundaryStrain::level`] (`1024`, pure integer).
pub const BOUNDARY_STRAIN_MAX: u16 = 1_024;

/// Default local-plane [`BoundaryStrain::level`] threshold gating ephemeral overlay spawn (`256`).
pub const BOUNDARY_STRAIN_OVERLAY_THRESHOLD: u16 = 256;

/// Base deterministic strain decay subtracted per consecutive nominal recovery turn (`16`).
pub const BOUNDARY_STRAIN_NOMINAL_DECAY: u16 = 16;

/// Pure-integer, visibility-partitioned cold-path boundary strain accumulator (`Copy`, `0 float`).
///
/// Maintained independently inside the `public_plane` (`public_strain`) and `local_plane`
/// (`local_strain`) of [`MapTelemetryIndex`]:
/// - **Zero-write nominal fast path**: when `level == 0` and `consecutive_deviation_turns == 0`,
///   pure nominal turns skip mutation immediately (`0` writes).
/// - **Bounded saturation**: repeated non-nominal deviations accumulate intensity plus a bounded
///   continuity term and saturate deterministically at [`BOUNDARY_STRAIN_MAX`].
/// - **Deterministic recovery**: consecutive nominal turns decay `level` smoothly back to `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BoundaryStrain {
    /// Saturated accumulated strain magnitude (`0..=BOUNDARY_STRAIN_MAX`).
    pub level: u16,
    /// Consecutive turns containing at least one deviation pulse in this partition.
    pub consecutive_deviation_turns: u16,
    /// Consecutive purely nominal recovery turns while `level > 0`.
    pub consecutive_nominal_turns: u16,
    /// Cumulative non-nominal deviation pulses observed in this partition.
    pub total_deviation_events: u32,
}

impl BoundaryStrain {
    /// Returns a clean zeroed baseline [`BoundaryStrain`].
    #[inline(always)]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            level: 0,
            consecutive_deviation_turns: 0,
            consecutive_nominal_turns: 0,
            total_deviation_events: 0,
        }
    }

    /// Returns `true` when strain is completely at nominal baseline (`level == 0`).
    #[inline(always)]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.level == 0
    }

    /// Returns `true` when accumulated strain has reached or exceeded `threshold`.
    #[inline(always)]
    #[must_use]
    pub const fn exceeds_threshold(self, threshold: u16) -> bool {
        self.level >= threshold
    }

    /// Advances cold-path strain for one committed turn (`0` writes on nominal baseline).
    #[inline(always)]
    pub fn observe_turn(&mut self, turn_deviation_energy: u16, turn_deviation_count: u32) {
        if turn_deviation_energy == 0 && turn_deviation_count == 0 {
            if self.level == 0 && self.consecutive_deviation_turns == 0 {
                return;
            }
            self.consecutive_deviation_turns = 0;
            self.consecutive_nominal_turns = self.consecutive_nominal_turns.saturating_add(1);
            let decay =
                BOUNDARY_STRAIN_NOMINAL_DECAY.saturating_mul(self.consecutive_nominal_turns.min(4));
            self.level = self.level.saturating_sub(decay);
            if self.level == 0 {
                self.consecutive_nominal_turns = 0;
            }
            return;
        }

        self.consecutive_nominal_turns = 0;
        self.consecutive_deviation_turns = self.consecutive_deviation_turns.saturating_add(1);
        self.total_deviation_events = self
            .total_deviation_events
            .saturating_add(turn_deviation_count);
        let continuity_bonus = self
            .consecutive_deviation_turns
            .saturating_sub(1)
            .min(8)
            .saturating_mul(8);
        let delta = turn_deviation_energy.saturating_add(continuity_bonus);
        self.level = self.level.saturating_add(delta).min(BOUNDARY_STRAIN_MAX);
    }
}

/// Computes pure-integer cold-path deviation energy for a single stamped [`BoundaryPulse`]
/// (`0` for a purely nominal pulse with zero tension, alert, veto, ceiling, drift, or fault).
#[inline(always)]
#[must_use]
pub const fn pulse_deviation_energy(pulse: &BoundaryPulse, macro_spread_q7: u8) -> u16 {
    let lacuna_dev = !matches!(pulse.lacuna(), Lacuna::Interior);
    let tension_mag = if pulse.tension_q7 >= macro_spread_q7 {
        pulse.tension_q7
    } else {
        macro_spread_q7
    };
    let alert_flags = pulse.pulse_flags
        & (PULSE_FLAG_EXTERIOR_ALERT
            | PULSE_FLAG_POLICY_VETO
            | PULSE_FLAG_BOUND_CEILING
            | PULSE_FLAG_FAULT
            | PULSE_FLAG_CROSS_KIND_TENSION
            | PULSE_FLAG_CLOCK_DRIFT);
    if !lacuna_dev && tension_mag == 0 && alert_flags == 0 {
        return 0;
    }
    let mut energy = (tension_mag as u16).saturating_add(pulse.conflict_q7 as u16);
    if (pulse.pulse_flags & PULSE_FLAG_FAULT) != 0 || matches!(pulse.lacuna(), Lacuna::Undefined) {
        energy = energy.saturating_add(128);
    }
    if (pulse.pulse_flags & PULSE_FLAG_POLICY_VETO) != 0 {
        energy = energy.saturating_add(96);
    }
    if (pulse.pulse_flags & PULSE_FLAG_BOUND_CEILING) != 0 {
        energy = energy.saturating_add(64);
    }
    if (pulse.pulse_flags & PULSE_FLAG_EXTERIOR_ALERT) != 0
        || matches!(pulse.lacuna(), Lacuna::Exterior)
    {
        energy = energy.saturating_add(48);
    }
    if (pulse.pulse_flags & (PULSE_FLAG_CROSS_KIND_TENSION | PULSE_FLAG_CLOCK_DRIFT)) != 0 {
        energy = energy.saturating_add(32);
    }
    if energy == 0 { 16 } else { energy }
}

/// Read-only hazard and confinement tag subset propagated through `PORT_ROLE_TOPOLOGY_VIEW`.
///
/// Excludes `POLICY_TAG_EGRESS_SINK` because `PORT_ROLE_TOPOLOGY_VIEW` is strictly a read-only
/// telemetry port rather than an outbound sink.
const TOPOLOGY_VIEW_PROPAGATED_TAG_MASK: u8 =
    POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_DESTRUCTIVE | POLICY_TAG_LOCAL_ONLY;

/// Visibility partition selecting which domain telemetry plane or Mermaid view is exposed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TelemetryScope {
    /// Strictly portable, non-secret, egress-safe spaces and turns (`public_macro_epoch`).
    PublicOnly,
    /// Complete local-host view including `local_only` and `SECRET` spaces and turns.
    LocalInclusive,
}

/// Visibility classification of a single space pulse entering [`MapTelemetryIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PulseVisibility {
    /// Eligible for both the public and local telemetry partitions (subject to tag/restriction
    /// verification inside [`MapTelemetryIndex::record_pulse`]).
    Public,
    /// Confined strictly to the local telemetry partition (never mutates the public plane or
    /// `public_macro_epoch`).
    LocalOnly,
}

pub use liminika_codec::is_space_public_eligible;

/// Returns `true` when a runtime [`BoundaryPulse`] carries zero secret, local-only, or
/// egress-blocking taint bits.
#[inline(always)]
#[must_use]
pub const fn is_pulse_public_eligible(pulse: &BoundaryPulse) -> bool {
    let pulse_tags = PolicyTag::new(pulse.active_tag_mask);
    !pulse_tags.has_any(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)
        && !restrict_blocks_egress(pulse.taint_restrict_mask)
}

/// `O(K)` spatial slice filter over an immutable [`TopologyGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapFilter {
    /// Include every space registered in the graph.
    All,
    /// Include `root` and all descendants in its precomputed CSR subtree (`O(K)`).
    Subtree(SpaceId),
    /// Include `root` and descendants up to `max_depth` hops below `root` (`O(K)`).
    BoundedSubtree {
        /// Root space of the bounded slice.
        root: SpaceId,
        /// Maximum descendant hop distance below `root` (`0` = `root` only).
        max_depth: u8,
    },
}

/// Borrowed descriptor passed to [`MapTelemetryIndex::record_pulse`] carrying both pulse metrics
/// and explicit visibility/taint metadata.
#[derive(Debug, Clone, Copy)]
pub struct TelemetryPulseUpdate<'a> {
    /// Emitting space identifier.
    pub space_id: SpaceId,
    /// Depth-1 subtree root ancestor of `space_id`.
    pub subtree_root: SpaceId,
    /// Temporal ontology of `space_id`.
    pub temporal_kind: TemporalKind,
    /// Stamped `64 B` [`BoundaryPulse`] emitted by `space_id`.
    pub pulse: &'a BoundaryPulse,
    /// Macro multi-space competition spread in Q0.7 folded across child subspaces (`0..=127`).
    pub macro_spread_q7: u8,
    /// Declared visibility partition for this pulse.
    pub visibility: PulseVisibility,
    /// Static or turn-input propagated [`PolicyTag`] union for `space_id`.
    pub policy_tag: PolicyTag,
    /// Static or turn-input upward-propagated `RESTRICT_*` mask for `space_id`.
    pub restrict_mask: u8,
}

/// Compact active tension summary entry retained in [`MapTelemetrySnapshot::top_tensions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensionEntry {
    /// Space exhibiting non-veto boundary tension.
    pub space_id: SpaceId,
    /// Depth-1 subtree root ancestor of `space_id`.
    pub subtree_root: SpaceId,
    /// Locality signature emitted on the tension pulse.
    pub locality_sig: u32,
    /// Tension magnitude in Q0.7 (`0..=127`).
    pub tension_q7: u8,
    /// Discriminated non-veto tension kind.
    pub tension_kind: TensionKind,
    /// Effective macro multi-space spread in Q0.7 (`0..=127`).
    pub macro_spread_q7: u8,
    /// Space-local epoch when this tension was recorded.
    pub epoch_id: LogicalEpoch,
    /// Propagated hazard/confinement [`PolicyTag`] carried by this entry.
    pub policy_tag: PolicyTag,
    /// Upward-propagated `RESTRICT_*` confinement mask carried by this entry.
    pub restrict_mask: u8,
}

impl TensionEntry {
    /// Returns an inert empty [`TensionEntry`].
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            space_id: SpaceId(u32::MAX),
            subtree_root: SpaceId(u32::MAX),
            locality_sig: 0,
            tension_q7: 0,
            tension_kind: TensionKind::None,
            macro_spread_q7: 0,
            epoch_id: LogicalEpoch::ZERO,
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
        }
    }

    /// Returns `true` when this entry carries active tension or macro spread.
    #[inline(always)]
    #[must_use]
    pub const fn is_active(self) -> bool {
        self.space_id.0 != u32::MAX && (self.tension_q7 > 0 || self.macro_spread_q7 > 0)
    }
}

/// Compact per-subtree activity and tension summary retained in [`MapTelemetrySnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubtreeSummary {
    /// Depth-1 subtree root space identifier.
    pub subtree_root: SpaceId,
    /// Count of distinct `Temporal` spaces stepped at least once in this subtree.
    pub active_count: u16,
    /// Count of spaces currently carrying active tension or spread in this subtree.
    pub tension_count: u16,
    /// Peak active tension magnitude in Q0.7 across this subtree (`0..=127`).
    pub max_tension_q7: u8,
    /// Peak active macro competition spread in Q0.7 across this subtree (`0..=127`).
    pub max_spread_q7: u8,
}

impl SubtreeSummary {
    /// Returns an empty [`SubtreeSummary`].
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            subtree_root: SpaceId(u32::MAX),
            active_count: 0,
            tension_count: 0,
            max_tension_q7: 0,
            max_spread_q7: 0,
        }
    }
}

/// Fixed-size L1-friendly typed binary domain telemetry snapshot (latched read-only view).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapTelemetrySnapshot {
    /// Last committed macro turn epoch (`t - 1` inside the prior-epoch latch).
    pub completed_epoch: LogicalEpoch,
    /// Total distinct `Temporal` spaces stepped at least once in this visibility partition.
    pub total_active_temporal: u32,
    /// Number of populated entries in [`Self::top_tensions`] (`0..=16`).
    pub active_tension_count: u8,
    /// Fixed-size bounded Top-K active tension ring (sorted descending by tension/spread).
    pub top_tensions: [TensionEntry; TELEMETRY_TOP_TENSION_CAP],
    /// Space with the largest observed parent-epoch silence gap (`parent_delta_epochs`).
    pub longest_frozen_space: Option<SpaceId>,
    /// Largest observed `parent_delta_epochs` recorded across stepped spaces.
    pub longest_frozen_delta: u32,
    /// Number of populated depth-1 subtree summaries (`0..=32`).
    pub subtree_count: u8,
    /// Per-subtree activity and tension counters.
    pub subtrees: [SubtreeSummary; TELEMETRY_SUBTREE_SUMMARY_CAP],
}

impl MapTelemetrySnapshot {
    /// Returns a clean zeroed [`MapTelemetrySnapshot`].
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            completed_epoch: LogicalEpoch::ZERO,
            total_active_temporal: 0,
            active_tension_count: 0,
            top_tensions: [TensionEntry::empty(); TELEMETRY_TOP_TENSION_CAP],
            longest_frozen_space: None,
            longest_frozen_delta: 0,
            subtree_count: 0,
            subtrees: [SubtreeSummary::empty(); TELEMETRY_SUBTREE_SUMMARY_CAP],
        }
    }

    /// Returns the active slice of [`Self::top_tensions`].
    #[inline(always)]
    #[must_use]
    pub fn active_tensions(&self) -> &[TensionEntry] {
        let len = (self.active_tension_count as usize).min(TELEMETRY_TOP_TENSION_CAP);
        &self.top_tensions[..len]
    }

    /// Returns the active slice of [`Self::subtrees`].
    #[inline(always)]
    #[must_use]
    pub fn active_subtrees(&self) -> &[SubtreeSummary] {
        let len = (self.subtree_count as usize).min(TELEMETRY_SUBTREE_SUMMARY_CAP);
        &self.subtrees[..len]
    }
}

#[derive(Debug, Clone, Copy)]
struct SpaceTelemetryRecord {
    subtree_root: SpaceId,
    locality_sig: u32,
    epoch_id: LogicalEpoch,
    frozen_delta: u32,
    tension_q7: u8,
    spread_q7: u8,
    tension_kind: TensionKind,
    policy_tag: PolicyTag,
    restrict_mask: u8,
    ever_active: bool,
    ever_recorded: bool,
}

impl SpaceTelemetryRecord {
    const fn empty() -> Self {
        Self {
            subtree_root: SpaceId(u32::MAX),
            locality_sig: 0,
            epoch_id: LogicalEpoch::ZERO,
            frozen_delta: 0,
            tension_q7: 0,
            spread_q7: 0,
            tension_kind: TensionKind::None,
            policy_tag: PolicyTag::NONE,
            restrict_mask: 0,
            ever_active: false,
            ever_recorded: false,
        }
    }

    #[inline(always)]
    const fn has_signal(self) -> bool {
        self.tension_q7 > 0 || self.spread_q7 > 0
    }

    #[inline(always)]
    const fn as_tension_entry(self, space_id: SpaceId) -> TensionEntry {
        TensionEntry {
            space_id,
            subtree_root: self.subtree_root,
            locality_sig: self.locality_sig,
            tension_q7: self.tension_q7,
            tension_kind: self.tension_kind,
            macro_spread_q7: self.spread_q7,
            epoch_id: self.epoch_id,
            policy_tag: self.policy_tag,
            restrict_mask: self.restrict_mask,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct FrozenPeakRecord {
    space_id: Option<SpaceId>,
    delta: u32,
    policy_tag: PolicyTag,
    restrict_mask: u8,
}

impl FrozenPeakRecord {
    const EMPTY: Self = Self {
        space_id: None,
        delta: 0,
        policy_tag: PolicyTag::NONE,
        restrict_mask: 0,
    };
}

/// One self-contained visibility partition of [`MapTelemetryIndex`].
#[derive(Debug, Clone)]
struct TelemetryPlane {
    live: MapTelemetrySnapshot,
    prior_epoch_latch: MapTelemetrySnapshot,
    live_strain: BoundaryStrain,
    prior_strain: BoundaryStrain,
    pending_turn_strain_energy: u16,
    pending_turn_deviation_count: u32,
    live_best_frozen: FrozenPeakRecord,
    prior_best_frozen: FrozenPeakRecord,
    live_second_frozen: FrozenPeakRecord,
    prior_second_frozen: FrozenPeakRecord,
    records: Box<[SpaceTelemetryRecord]>,
    recorded_ids: Vec<SpaceId>,
    total_active_tensions: usize,
    scan_iterations: u64,
}

impl TelemetryPlane {
    #[inline(never)]
    fn new_boxed(space_count: usize) -> Box<Self> {
        Box::new(Self {
            live: MapTelemetrySnapshot::empty(),
            prior_epoch_latch: MapTelemetrySnapshot::empty(),
            live_strain: BoundaryStrain::zeroed(),
            prior_strain: BoundaryStrain::zeroed(),
            pending_turn_strain_energy: 0,
            pending_turn_deviation_count: 0,
            live_best_frozen: FrozenPeakRecord::EMPTY,
            prior_best_frozen: FrozenPeakRecord::EMPTY,
            live_second_frozen: FrozenPeakRecord::EMPTY,
            prior_second_frozen: FrozenPeakRecord::EMPTY,
            records: vec![SpaceTelemetryRecord::empty(); space_count].into_boxed_slice(),
            recorded_ids: Vec::new(),
            total_active_tensions: 0,
            scan_iterations: 0,
        })
    }

    fn commit_epoch(&mut self, completed_epoch: LogicalEpoch) {
        self.live.completed_epoch = completed_epoch;
        self.prior_epoch_latch = self.live;
        self.prior_strain = self.live_strain;
        self.live_strain.observe_turn(
            self.pending_turn_strain_energy,
            self.pending_turn_deviation_count,
        );
        self.pending_turn_strain_energy = 0;
        self.pending_turn_deviation_count = 0;
        self.prior_best_frozen = self.live_best_frozen;
        self.prior_second_frozen = self.live_second_frozen;
    }

    fn record_pulse(
        &mut self,
        upd: &TelemetryPulseUpdate<'_>,
        policy_tag: PolicyTag,
        restrict_mask: u8,
    ) {
        let space_id = upd.space_id;
        let subtree_root = upd.subtree_root;
        let temporal_kind = upd.temporal_kind;
        let pulse = upd.pulse;
        let macro_spread_q7 = upd.macro_spread_q7;
        let idx = space_id.index();
        if idx >= self.records.len() {
            return;
        }
        let eff_spread = macro_spread_q7;
        let eff_tension = pulse.tension_q7;
        let has_signal = eff_tension > 0 || eff_spread > 0;
        let tension_kind = pulse.decoded_tension_kind().unwrap_or(TensionKind::None);
        let strain_energy = pulse_deviation_energy(pulse, eff_spread);
        if strain_energy > 0 {
            self.pending_turn_strain_energy = self
                .pending_turn_strain_energy
                .saturating_add(strain_energy);
            self.pending_turn_deviation_count = self.pending_turn_deviation_count.saturating_add(1);
        }

        let prev = self.records[idx];
        let newly_active = temporal_kind == TemporalKind::Temporal && !prev.ever_active;
        let prev_tension = prev.has_signal();
        let prev_frozen = prev.frozen_delta;

        let rec = &mut self.records[idx];
        rec.subtree_root = subtree_root;
        rec.locality_sig = pulse.locality_sig;
        rec.epoch_id = pulse.epoch_id;
        rec.frozen_delta = pulse.parent_delta_epochs;
        rec.tension_q7 = eff_tension;
        rec.spread_q7 = eff_spread;
        rec.tension_kind = tension_kind;
        rec.policy_tag = policy_tag;
        rec.restrict_mask = restrict_mask;
        if !rec.ever_recorded {
            rec.ever_recorded = true;
            self.recorded_ids.push(space_id);
        }
        if newly_active {
            rec.ever_active = true;
            self.live.total_active_temporal = self.live.total_active_temporal.saturating_add(1);
        }

        match (prev_tension, has_signal) {
            (false, true) => self.total_active_tensions += 1,
            (true, false) => {
                self.total_active_tensions = self.total_active_tensions.saturating_sub(1)
            }
            _ => {}
        }

        self.update_frozen_peaks(
            space_id,
            prev_frozen,
            pulse.parent_delta_epochs,
            policy_tag,
            restrict_mask,
        );

        self.update_top_tensions(TensionEntry {
            space_id,
            subtree_root,
            locality_sig: pulse.locality_sig,
            tension_q7: eff_tension,
            tension_kind,
            macro_spread_q7: eff_spread,
            epoch_id: pulse.epoch_id,
            policy_tag,
            restrict_mask,
        });

        self.update_subtree_summary(SubtreePulseUpdate {
            subtree_root,
            newly_active,
            prev_tension,
            has_signal,
            eff_tension,
            eff_spread,
            prev_tension_q7: prev.tension_q7,
            prev_spread_q7: prev.spread_q7,
        });
    }

    fn project_observation(&self, observer_id: SpaceId) -> PortObservation {
        let latch = &self.prior_epoch_latch;
        if latch.completed_epoch == LogicalEpoch::ZERO {
            return PortObservation::unobserved();
        }

        let mut peak_tension_q7 = 0u8;
        let mut peak_spread_q7 = 0u8;
        let mut peak_sig = 0u32;
        let mut peer_signal_found = false;
        let mut agg_tags = PolicyTag::NONE;
        let mut agg_restrict = 0u8;

        for entry in latch.active_tensions() {
            if entry.space_id == observer_id || !entry.is_active() {
                continue;
            }
            peer_signal_found = true;
            agg_tags = agg_tags.union(entry.policy_tag);
            agg_restrict = propagate_upward(agg_restrict, entry.restrict_mask);
            if entry.tension_q7 > peak_tension_q7
                || (entry.tension_q7 == peak_tension_q7 && entry.macro_spread_q7 > peak_spread_q7)
            {
                peak_sig = entry.locality_sig;
            }
            if entry.tension_q7 > peak_tension_q7 {
                peak_tension_q7 = entry.tension_q7;
            }
            if entry.macro_spread_q7 > peak_spread_q7 {
                peak_spread_q7 = entry.macro_spread_q7;
            }
        }

        if !peer_signal_found {
            return PortObservation::unobserved();
        }

        let frozen_peer = match self.prior_best_frozen.space_id {
            Some(id) if id != observer_id => self.prior_best_frozen,
            Some(_) => match self.prior_second_frozen.space_id {
                Some(sec_id) if sec_id != observer_id => self.prior_second_frozen,
                _ => FrozenPeakRecord::EMPTY,
            },
            None => FrozenPeakRecord::EMPTY,
        };
        if frozen_peer.delta > 0 {
            agg_tags = agg_tags.union(frozen_peer.policy_tag);
            agg_restrict = propagate_upward(agg_restrict, frozen_peer.restrict_mask);
        }

        let pressure_q15 = ((u32::from(peak_tension_q7) * 256)
            .max(frozen_peer.delta.saturating_mul(512)))
        .min(u32::from(Q15_UNIT)) as u16;

        let mut obs_flags = PORT_OBS_FLAG_CROSS_SPACE;
        if peak_tension_q7 > 0 {
            obs_flags |= PORT_OBS_FLAG_CROSS_KIND_TENSION;
        }
        if peak_spread_q7 > 0 {
            obs_flags |= PORT_OBS_FLAG_MACRO_SPLIT;
        }

        PortObservation {
            locality_sig: peak_sig,
            pressure_q15,
            reserved: 0,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            policy_tag: agg_tags.raw(),
            restrict_mask: agg_restrict,
            conflict_q7: peak_tension_q7,
            deficit_q7: peak_spread_q7,
            confidence_q7: Q7_UNIT,
            obs_flags,
            age_epochs: AgeEpochs::ZERO,
        }
    }

    fn update_top_tensions(&mut self, entry: TensionEntry) {
        let len = (self.live.active_tension_count as usize).min(TELEMETRY_TOP_TENSION_CAP);
        let existing_pos = self.live.top_tensions[..len]
            .iter()
            .position(|e| e.space_id == entry.space_id);

        if !entry.is_active() {
            if let Some(pos) = existing_pos {
                for i in pos..len.saturating_sub(1) {
                    self.live.top_tensions[i] = self.live.top_tensions[i + 1];
                }
                self.live.top_tensions[len - 1] = TensionEntry::empty();
                self.live.active_tension_count = (len - 1) as u8;
                if self.total_active_tensions >= TELEMETRY_TOP_TENSION_CAP {
                    self.rebuild_top_tensions();
                }
            }
            return;
        }

        let new_score = tension_sort_key(entry);
        if let Some(pos) = existing_pos {
            let old_score = tension_sort_key(self.live.top_tensions[pos]);
            self.live.top_tensions[pos] = entry;
            if new_score < old_score && self.total_active_tensions > TELEMETRY_TOP_TENSION_CAP {
                self.rebuild_top_tensions();
                return;
            }
        } else if len < TELEMETRY_TOP_TENSION_CAP {
            self.live.top_tensions[len] = entry;
            self.live.active_tension_count = (len + 1) as u8;
        } else {
            let mut worst_idx = 0usize;
            let mut worst = self.live.top_tensions[0];
            for (i, &cand) in self
                .live
                .top_tensions
                .iter()
                .enumerate()
                .take(TELEMETRY_TOP_TENSION_CAP)
                .skip(1)
            {
                let cur_key = tension_sort_key(cand);
                let worst_key = tension_sort_key(worst);
                if cur_key < worst_key || (cur_key == worst_key && cand.space_id > worst.space_id) {
                    worst = cand;
                    worst_idx = i;
                }
            }
            let worst_key = tension_sort_key(worst);
            if new_score < worst_key || (new_score == worst_key && entry.space_id >= worst.space_id)
            {
                return;
            }
            self.live.top_tensions[worst_idx] = entry;
        }

        let new_len = (self.live.active_tension_count as usize).min(TELEMETRY_TOP_TENSION_CAP);
        self.live.top_tensions[..new_len].sort_by(|a, b| {
            tension_sort_key(*b)
                .cmp(&tension_sort_key(*a))
                .then_with(|| a.space_id.cmp(&b.space_id))
        });
    }

    fn rebuild_top_tensions(&mut self) {
        self.live.top_tensions = [TensionEntry::empty(); TELEMETRY_TOP_TENSION_CAP];
        let mut count = 0usize;
        for &space_id in &self.recorded_ids {
            self.scan_iterations = self.scan_iterations.saturating_add(1);
            let rec = self.records[space_id.index()];
            if !rec.has_signal() {
                continue;
            }
            let cand = rec.as_tension_entry(space_id);
            let cand_key = tension_sort_key(cand);
            if count < TELEMETRY_TOP_TENSION_CAP {
                self.live.top_tensions[count] = cand;
                count += 1;
            } else {
                let mut worst_idx = 0usize;
                let mut worst = self.live.top_tensions[0];
                for (i, &cur) in self
                    .live
                    .top_tensions
                    .iter()
                    .enumerate()
                    .take(TELEMETRY_TOP_TENSION_CAP)
                    .skip(1)
                {
                    let cur_key = tension_sort_key(cur);
                    let worst_key = tension_sort_key(worst);
                    if cur_key < worst_key
                        || (cur_key == worst_key && cur.space_id > worst.space_id)
                    {
                        worst = cur;
                        worst_idx = i;
                    }
                }
                let worst_key = tension_sort_key(worst);
                if cand_key > worst_key || (cand_key == worst_key && cand.space_id < worst.space_id)
                {
                    self.live.top_tensions[worst_idx] = cand;
                }
            }
        }
        self.live.active_tension_count = count as u8;
        self.live.top_tensions[..count].sort_by(|a, b| {
            tension_sort_key(*b)
                .cmp(&tension_sort_key(*a))
                .then_with(|| a.space_id.cmp(&b.space_id))
        });
    }

    fn update_subtree_summary(&mut self, upd: SubtreePulseUpdate) {
        let len = (self.live.subtree_count as usize).min(TELEMETRY_SUBTREE_SUMMARY_CAP);
        let slot = if let Some(pos) = self.live.subtrees[..len]
            .iter()
            .position(|s| s.subtree_root == upd.subtree_root)
        {
            pos
        } else if len < TELEMETRY_SUBTREE_SUMMARY_CAP {
            self.live.subtrees[len] = SubtreeSummary {
                subtree_root: upd.subtree_root,
                active_count: 0,
                tension_count: 0,
                max_tension_q7: 0,
                max_spread_q7: 0,
            };
            self.live.subtree_count = (len + 1) as u8;
            len
        } else {
            return;
        };

        let st = &mut self.live.subtrees[slot];
        if upd.newly_active {
            st.active_count = st.active_count.saturating_add(1);
        }
        match (upd.prev_tension, upd.has_signal) {
            (false, true) => st.tension_count = st.tension_count.saturating_add(1),
            (true, false) => st.tension_count = st.tension_count.saturating_sub(1),
            _ => {}
        }
        if st.tension_count == 0 {
            st.max_tension_q7 = 0;
            st.max_spread_q7 = 0;
            return;
        }

        let need_recompute_t =
            upd.prev_tension_q7 >= st.max_tension_q7 && upd.eff_tension < st.max_tension_q7;
        let need_recompute_s =
            upd.prev_spread_q7 >= st.max_spread_q7 && upd.eff_spread < st.max_spread_q7;
        if need_recompute_t || need_recompute_s || (st.max_tension_q7 == 0 && st.max_spread_q7 == 0)
        {
            let mut max_t = 0u8;
            let mut max_s = 0u8;
            for &space_id in &self.recorded_ids {
                self.scan_iterations = self.scan_iterations.saturating_add(1);
                let rec = self.records[space_id.index()];
                if rec.subtree_root == upd.subtree_root && rec.has_signal() {
                    if rec.tension_q7 > max_t {
                        max_t = rec.tension_q7;
                    }
                    if rec.spread_q7 > max_s {
                        max_s = rec.spread_q7;
                    }
                }
            }
            st.max_tension_q7 = max_t;
            st.max_spread_q7 = max_s;
        } else {
            if upd.eff_tension > st.max_tension_q7 {
                st.max_tension_q7 = upd.eff_tension;
            }
            if upd.eff_spread > st.max_spread_q7 {
                st.max_spread_q7 = upd.eff_spread;
            }
        }
    }

    fn update_frozen_peaks(
        &mut self,
        space_id: SpaceId,
        prev_delta: u32,
        new_delta: u32,
        policy_tag: PolicyTag,
        restrict_mask: u8,
    ) {
        let cur_best = self.live_best_frozen;
        let cur_sec = self.live_second_frozen;

        let touched_top2 =
            cur_best.space_id == Some(space_id) || cur_sec.space_id == Some(space_id);
        let lowered_top2 = touched_top2 && new_delta < prev_delta;
        if lowered_top2 {
            self.rebuild_frozen_peaks();
            return;
        }

        if new_delta == 0 {
            return;
        }

        let incoming = FrozenPeakRecord {
            space_id: Some(space_id),
            delta: new_delta,
            policy_tag,
            restrict_mask,
        };

        if cur_best.space_id == Some(space_id) {
            self.live_best_frozen = incoming;
            self.live.longest_frozen_space = Some(space_id);
            self.live.longest_frozen_delta = new_delta;
        } else if new_delta > cur_best.delta
            || (new_delta == cur_best.delta && cur_best.space_id.is_none_or(|b| space_id < b))
        {
            if cur_best.delta > 0 {
                self.live_second_frozen = cur_best;
            }
            self.live_best_frozen = incoming;
            self.live.longest_frozen_space = Some(space_id);
            self.live.longest_frozen_delta = new_delta;
        } else if cur_sec.space_id == Some(space_id)
            || new_delta > cur_sec.delta
            || (new_delta == cur_sec.delta && cur_sec.space_id.is_none_or(|s| space_id < s))
        {
            self.live_second_frozen = incoming;
        }
    }

    fn rebuild_frozen_peaks(&mut self) {
        let mut best = FrozenPeakRecord::EMPTY;
        let mut second = FrozenPeakRecord::EMPTY;
        for &id in &self.recorded_ids {
            self.scan_iterations = self.scan_iterations.saturating_add(1);
            let rec = self.records[id.index()];
            let d = rec.frozen_delta;
            if d == 0 {
                continue;
            }
            let cand = FrozenPeakRecord {
                space_id: Some(id),
                delta: d,
                policy_tag: rec.policy_tag,
                restrict_mask: rec.restrict_mask,
            };
            if d > best.delta || (d == best.delta && best.space_id.is_none_or(|b| id < b)) {
                second = best;
                best = cand;
            } else if d > second.delta
                || (d == second.delta && second.space_id.is_none_or(|s| id < s))
            {
                second = cand;
            }
        }
        self.live_best_frozen = best;
        self.live.longest_frozen_space = best.space_id;
        self.live.longest_frozen_delta = best.delta;
        self.live_second_frozen = second;
    }

    fn purge_space_from_latch(
        latch: &mut MapTelemetrySnapshot,
        space_id: SpaceId,
        prev: SpaceTelemetryRecord,
        best_frozen: &mut FrozenPeakRecord,
        second_frozen: &mut FrozenPeakRecord,
    ) {
        let len = (latch.active_tension_count as usize).min(TELEMETRY_TOP_TENSION_CAP);
        let mut write = 0usize;
        for read in 0..len {
            let entry = latch.top_tensions[read];
            if entry.space_id != space_id {
                latch.top_tensions[write] = entry;
                write += 1;
            }
        }
        for slot in &mut latch.top_tensions[write..TELEMETRY_TOP_TENSION_CAP] {
            *slot = TensionEntry::empty();
        }
        latch.active_tension_count = write as u8;

        if best_frozen.space_id == Some(space_id) {
            *best_frozen = *second_frozen;
            *second_frozen = FrozenPeakRecord::EMPTY;
        } else if second_frozen.space_id == Some(space_id) {
            *second_frozen = FrozenPeakRecord::EMPTY;
        }
        if latch.longest_frozen_space == Some(space_id) {
            latch.longest_frozen_space = best_frozen.space_id;
            latch.longest_frozen_delta = best_frozen.delta;
        }
        if prev.ever_active {
            latch.total_active_temporal = latch.total_active_temporal.saturating_sub(1);
        }
    }

    fn clear_space(&mut self, space_id: SpaceId) {
        let idx = space_id.index();
        let Some(prev) = self.records.get(idx).copied() else {
            return;
        };
        if !prev.ever_recorded {
            return;
        }
        self.records[idx] = SpaceTelemetryRecord::empty();
        self.recorded_ids.retain(|&id| id != space_id);
        if prev.ever_active {
            self.live.total_active_temporal = self.live.total_active_temporal.saturating_sub(1);
        }
        if prev.has_signal() {
            self.total_active_tensions = self.total_active_tensions.saturating_sub(1);
        }
        self.rebuild_top_tensions();
        self.rebuild_frozen_peaks();

        // Update subtree summary for `prev.subtree_root` in `live`.
        let st_len = (self.live.subtree_count as usize).min(TELEMETRY_SUBTREE_SUMMARY_CAP);
        if let Some(pos) = self.live.subtrees[..st_len]
            .iter()
            .position(|s| s.subtree_root == prev.subtree_root)
        {
            let st = &mut self.live.subtrees[pos];
            if prev.ever_active {
                st.active_count = st.active_count.saturating_sub(1);
            }
            if prev.has_signal() {
                st.tension_count = st.tension_count.saturating_sub(1);
            }
            let mut max_t = 0u8;
            let mut max_s = 0u8;
            for &id in &self.recorded_ids {
                let rec = self.records[id.index()];
                if rec.subtree_root == prev.subtree_root && rec.has_signal() {
                    if rec.tension_q7 > max_t {
                        max_t = rec.tension_q7;
                    }
                    if rec.spread_q7 > max_s {
                        max_s = rec.spread_q7;
                    }
                }
            }
            st.max_tension_q7 = max_t;
            st.max_spread_q7 = max_s;
        }

        // Purge `space_id` from `prior_epoch_latch` as well so released spaces leave zero
        // residual signals in prior-epoch topology views.
        Self::purge_space_from_latch(
            &mut self.prior_epoch_latch,
            space_id,
            prev,
            &mut self.prior_best_frozen,
            &mut self.prior_second_frozen,
        );
    }
}

/// Visibility-partitioned, incrementally maintained domain telemetry SSOT with per-space exact
/// backing and prior-epoch (`t - 1`) latching.
///
/// Structurally isolates `public_plane` (indexed strictly by `public_macro_epoch`) from
/// `local_plane` so confidential or `local_only` activity never perturbs portable observers.
#[derive(Debug, Clone)]
pub struct MapTelemetryIndex {
    public_plane: Box<TelemetryPlane>,
    local_plane: Box<TelemetryPlane>,
    public_macro_epoch: LogicalEpoch,
    public_dirty_since_commit: bool,
}

impl MapTelemetryIndex {
    /// Allocates a clean visibility-partitioned [`MapTelemetryIndex`] sized for `space_count`
    /// spaces.
    #[must_use]
    pub fn new(space_count: usize) -> Self {
        Self {
            public_plane: TelemetryPlane::new_boxed(space_count),
            local_plane: TelemetryPlane::new_boxed(space_count),
            public_macro_epoch: LogicalEpoch::ZERO,
            public_dirty_since_commit: false,
        }
    }

    /// Returns the committed public-only macro epoch (advances strictly on turns containing
    /// public-eligible pulses; invariant under purely local or secret turns).
    #[inline(always)]
    #[must_use]
    pub const fn public_macro_epoch(&self) -> LogicalEpoch {
        self.public_macro_epoch
    }

    /// Borrows the live (in-progress turn `t`) telemetry snapshot for `scope`.
    #[inline(always)]
    #[must_use]
    pub fn live_snapshot(&self, scope: TelemetryScope) -> &MapTelemetrySnapshot {
        match scope {
            TelemetryScope::PublicOnly => &self.public_plane.live,
            TelemetryScope::LocalInclusive => &self.local_plane.live,
        }
    }

    /// Borrows the committed prior-epoch (`t - 1`) latched telemetry snapshot for `scope`.
    #[inline(always)]
    #[must_use]
    pub fn prior_epoch_snapshot(&self, scope: TelemetryScope) -> &MapTelemetrySnapshot {
        match scope {
            TelemetryScope::PublicOnly => &self.public_plane.prior_epoch_latch,
            TelemetryScope::LocalInclusive => &self.local_plane.prior_epoch_latch,
        }
    }

    /// Returns the committed cold-path [`BoundaryStrain`] accumulator for `scope`
    /// (`public_strain` under [`TelemetryScope::PublicOnly`]; `local_strain` under
    /// [`TelemetryScope::LocalInclusive`]).
    #[inline(always)]
    #[must_use]
    pub fn live_strain(&self, scope: TelemetryScope) -> BoundaryStrain {
        match scope {
            TelemetryScope::PublicOnly => self.public_plane.live_strain,
            TelemetryScope::LocalInclusive => self.local_plane.live_strain,
        }
    }

    /// Returns the prior-epoch (`t - 1`) latched [`BoundaryStrain`] for `scope`.
    #[inline(always)]
    #[must_use]
    pub fn prior_strain(&self, scope: TelemetryScope) -> BoundaryStrain {
        match scope {
            TelemetryScope::PublicOnly => self.public_plane.prior_strain,
            TelemetryScope::LocalInclusive => self.local_plane.prior_strain,
        }
    }

    /// Returns the cumulative deterministic internal scan iteration counter for `scope`'s
    /// isolated telemetry plane (`public_plane` never scans unrecorded `local_only` slots).
    #[inline(always)]
    #[must_use]
    pub fn plane_scan_iterations(&self, scope: TelemetryScope) -> u64 {
        match scope {
            TelemetryScope::PublicOnly => self.public_plane.scan_iterations,
            TelemetryScope::LocalInclusive => self.local_plane.scan_iterations,
        }
    }

    /// Latches the current live telemetry state for `completed_epoch`.
    ///
    /// - `local_plane` always latches at `completed_epoch`.
    /// - `public_plane` and `public_macro_epoch` advance **only** when at least one
    ///   public-eligible pulse was recorded since the previous commit, guaranteeing zero
    ///   epoch-clock side channels from confidential or local-only turns.
    pub fn commit_epoch(&mut self, completed_epoch: LogicalEpoch) {
        self.local_plane.commit_epoch(completed_epoch);
        if self.public_dirty_since_commit {
            self.public_macro_epoch = self.public_macro_epoch.next();
            self.public_plane.commit_epoch(self.public_macro_epoch);
            self.public_dirty_since_commit = false;
        }
    }

    /// Incrementally updates live telemetry after a space emits a stamped [`BoundaryPulse`],
    /// enforcing defense-in-depth visibility filtering and monotonic taint recording.
    pub fn record_pulse(&mut self, upd: TelemetryPulseUpdate<'_>) {
        let mut raw_tags =
            (upd.policy_tag.raw() | upd.pulse.active_tag_mask) & TOPOLOGY_VIEW_PROPAGATED_TAG_MASK;
        let mut eff_restrict = propagate_upward(upd.restrict_mask, upd.pulse.taint_restrict_mask);
        if upd.visibility == PulseVisibility::LocalOnly {
            raw_tags |= POLICY_TAG_LOCAL_ONLY;
            eff_restrict = propagate_upward(eff_restrict, RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS);
        }
        if (raw_tags & (POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)) != 0 {
            eff_restrict = propagate_upward(eff_restrict, RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS);
        }
        let eff_tags = PolicyTag::new(raw_tags);

        self.local_plane.record_pulse(&upd, eff_tags, eff_restrict);

        let public_eligible = upd.visibility == PulseVisibility::Public
            && is_pulse_public_eligible(upd.pulse)
            && !eff_tags.has_any(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY)
            && !restrict_blocks_egress(eff_restrict);

        if public_eligible {
            self.public_plane.record_pulse(&upd, eff_tags, eff_restrict);
            self.public_dirty_since_commit = true;
        }
    }

    /// Projects the prior-epoch (`t - 1`) latched telemetry state for `scope` into a read-only,
    /// self-excluded [`PortObservation`] for a `PORT_ROLE_TOPOLOGY_VIEW` port.
    ///
    /// Four-stage barrier:
    /// 1. Selects strictly the visibility partition authorized by `scope` (`PublicOnly` never
    ///    reads `local_plane` or the global macro clock).
    /// 2. Reads strictly from the prior-epoch (`t - 1`) latch, never live turn `t`.
    /// 3. Excludes every entry belonging to `observer_id` (zero self-amplification).
    /// 4. Aggregates `PolicyTag` and `RESTRICT_*` monotonically across all contributing peers
    ///    (never stripping or zeroing propagated taint).
    #[must_use]
    pub fn project_topology_view_observation(
        &self,
        observer_id: SpaceId,
        scope: TelemetryScope,
    ) -> PortObservation {
        match scope {
            TelemetryScope::PublicOnly => self.public_plane.project_observation(observer_id),
            TelemetryScope::LocalInclusive => self.local_plane.project_observation(observer_id),
        }
    }

    /// Removes all live and prior-epoch telemetry entries for `space_id` after persistent
    /// release. Touches `public_plane` strictly when `include_public_plane` is `true`, preserving
    /// 0-bit non-interference on `PublicOnly` observations when releasing confined spaces.
    pub(crate) fn clear_space(&mut self, space_id: SpaceId, include_public_plane: bool) {
        self.local_plane.clear_space(space_id);
        if include_public_plane {
            self.public_plane.clear_space(space_id);
        }
    }
}

#[derive(Clone, Copy)]
struct SubtreePulseUpdate {
    subtree_root: SpaceId,
    newly_active: bool,
    prev_tension: bool,
    has_signal: bool,
    eff_tension: u8,
    eff_spread: u8,
    prev_tension_q7: u8,
    prev_spread_q7: u8,
}

#[inline(always)]
const fn tension_sort_key(entry: TensionEntry) -> u16 {
    ((entry.tension_q7 as u16) << 8) | (entry.macro_spread_q7 as u16)
}

/// Renders Mode 1 (Static Blueprint) Mermaid `flowchart TD` over `filter` and `scope` in `O(K)`.
///
/// Under [`TelemetryScope::PublicOnly`], statically local-only or secret-tainted spaces and any
/// edges touching them are omitted when projecting from the structural [`TopologyGraph`].
#[must_use]
pub fn render_static_telemetry_map_mermaid_scoped(
    graph: &TopologyGraph,
    filter: MapFilter,
    scope: TelemetryScope,
) -> String {
    let selected = graph.filter_spaces_scoped(filter, scope);
    let selected_set: BTreeSet<SpaceId> = selected.iter().copied().collect();

    let mut temporal_ids = Vec::new();
    let mut timeless_ids = Vec::new();
    for id in &selected {
        if let Some(node) = graph.node(*id) {
            match node.temporal_kind {
                TemporalKind::Temporal => temporal_ids.push(*id),
                TemporalKind::Timeless => timeless_ids.push(*id),
            }
        }
    }

    let mut out = String::from("flowchart TD\n");
    if !temporal_ids.is_empty() {
        out.push_str("  subgraph Temporal[\"Temporal Domain Tree\"]\n");
        for id in &temporal_ids {
            append_static_node_line(&mut out, graph, *id);
        }
        out.push_str("  end\n");
    }
    if !timeless_ids.is_empty() {
        out.push_str("  subgraph Timeless[\"Timeless Abstract Spaces\"]\n");
        for id in &timeless_ids {
            append_static_node_line(&mut out, graph, *id);
        }
        out.push_str("  end\n");
    }

    append_domain_edges(&mut out, graph, &selected, &selected_set);
    out
}

/// Renders Mode 2 (Live Runtime Telemetry) Mermaid `flowchart TD` over `filter` and `scope` in
/// `O(K)`.
///
/// Overlays live `ACTIVE` / `FROZEN dt_p=...` / `COLD` / `TIMELESS` badges, lazy non-mutating
/// `effective_phase_window`, active `CrossKindTension`, and macro spread onto the visibility-
/// filtered domain topology. Under [`TelemetryScope::PublicOnly`], confidential/local spaces and
/// dynamically confidential pulse badges are omitted. Strictly write-only view.
#[must_use]
pub fn render_live_telemetry_map_mermaid_scoped(
    graph: &TopologyGraph,
    dynamic: &DynamicSpaceTable,
    observer_index: &ObserverIndex,
    filter: MapFilter,
    scope: TelemetryScope,
) -> String {
    let selected = graph.filter_spaces_scoped(filter, scope);
    let selected_set: BTreeSet<SpaceId> = selected.iter().copied().collect();

    let mut temporal_ids = Vec::new();
    let mut timeless_ids = Vec::new();
    for id in &selected {
        if let Some(node) = graph.node(*id) {
            match node.temporal_kind {
                TemporalKind::Temporal => temporal_ids.push(*id),
                TemporalKind::Timeless => timeless_ids.push(*id),
            }
        }
    }

    let mut out = String::from("flowchart TD\n");
    if !temporal_ids.is_empty() {
        out.push_str("  subgraph Temporal[\"Temporal Domain Tree (Live)\"]\n");
        for id in &temporal_ids {
            append_live_node_line(&mut out, graph, dynamic, observer_index, *id, scope);
        }
        out.push_str("  end\n");
    }
    if !timeless_ids.is_empty() {
        out.push_str("  subgraph Timeless[\"Timeless Abstract Spaces (Live)\"]\n");
        for id in &timeless_ids {
            append_live_node_line(&mut out, graph, dynamic, observer_index, *id, scope);
        }
        out.push_str("  end\n");
    }

    append_domain_edges(&mut out, graph, &selected, &selected_set);
    out
}

fn append_static_node_line(out: &mut String, graph: &TopologyGraph, id: SpaceId) {
    let Some(node) = graph.node(id) else {
        return;
    };
    let label = escape_mermaid_label(graph.name(id).unwrap_or("space"));
    let scope = if node.is_local_only {
        "LocalOnly"
    } else {
        "Portable"
    };
    let kind_str = match node.temporal_kind {
        TemporalKind::Temporal => "Temporal",
        TemporalKind::Timeless => "Timeless",
    };
    let clock_str = match (node.temporal_kind, node.absence_mode) {
        (TemporalKind::Timeless, _) => String::from("frozen"),
        (_, AbsenceClockMode::WallClockSec(u)) if !u.is_disabled() => {
            format!("sec={}", u.raw())
        }
        (_, AbsenceClockMode::ParentTurns(n)) if n > 0 => format!("turns={n}"),
        _ => String::from("no_decay"),
    };
    out.push_str(&format!(
        "    S{}[\"{} [{}, {}, d{}, {}]\"]\n",
        id.0, label, kind_str, scope, node.depth, clock_str
    ));
}

fn append_live_node_line(
    out: &mut String,
    graph: &TopologyGraph,
    dynamic: &DynamicSpaceTable,
    observer_index: &ObserverIndex,
    id: SpaceId,
    scope: TelemetryScope,
) {
    let Some(node) = graph.node(id) else {
        return;
    };
    let label = escape_mermaid_label(graph.name(id).unwrap_or("space"));
    let raw_pulse = dynamic.pulse(id);
    let dynamic_redacted = scope == TelemetryScope::PublicOnly
        && raw_pulse.is_some_and(|p| !is_pulse_public_eligible(p));
    let pulse = if dynamic_redacted { None } else { raw_pulse };

    let status = match node.temporal_kind {
        TemporalKind::Timeless => String::from("TIMELESS"),
        TemporalKind::Temporal if dynamic_redacted => String::from("COLD"),
        TemporalKind::Temporal => {
            let hdr = observer_index
                .header(id, scope)
                .copied()
                .unwrap_or_default();
            if hdr.is_unstepped() {
                String::from("COLD")
            } else if let Some(&parent_id) = graph.parents(id).first() {
                let pe = observer_index.local_epoch(parent_id, scope);
                let dt_p = pe.elapsed_since(hdr.last_seen_parent_epoch);
                let eff_w = observer_index.effective_phase_window(id, pe, scope);
                if dt_p == 0 {
                    format!("ACTIVE e={} w=0x{:08X}", hdr.local_epoch.raw(), eff_w)
                } else {
                    format!(
                        "FROZEN dt_p={} e={} w=0x{:08X}",
                        dt_p,
                        hdr.local_epoch.raw(),
                        eff_w
                    )
                }
            } else {
                format!(
                    "ACTIVE e={} w=0x{:08X}",
                    hdr.local_epoch.raw(),
                    hdr.phase_window_bits
                )
            }
        }
    };

    let mut extra = String::new();
    if let Some(p) = pulse
        && p.tension_q7 > 0
    {
        extra.push_str(&format!(
            " T:{:?}({})",
            p.decoded_tension_kind().unwrap_or(TensionKind::None),
            p.tension_q7
        ));
    }

    out.push_str(&format!(
        "    S{}[\"{} [{}{}]\"]\n",
        id.0, label, status, extra
    ));
}

fn append_domain_edges(
    out: &mut String,
    graph: &TopologyGraph,
    selected: &[SpaceId],
    selected_set: &BTreeSet<SpaceId>,
) {
    for &id in selected {
        let Some(node) = graph.node(id) else {
            continue;
        };
        for (&parent, &port) in graph.parents(id).iter().zip(graph.parent_ports(id)) {
            if selected_set.contains(&parent) {
                out.push_str(&format!(
                    "  S{} -->|\"p{} tags=0x{:02X}\"| S{}\n",
                    parent.0,
                    port,
                    node.transitive_tags.raw(),
                    id.0
                ));
            }
        }
    }
    for &id in selected {
        for link in graph.cross_links(id) {
            if selected_set.contains(&link.target) {
                out.push_str(&format!(
                    "  S{} -.->|\"obs p{}\"| S{}\n",
                    link.observer.0, link.local_port, link.target.0
                ));
            }
        }
    }
}
