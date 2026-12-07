// name: crates/host/src/domain_map.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Time-aware self-cognition domain map SSOT ([`MapTelemetryIndex`], [`DomainMapFilter`]) and
//! two-mode escaped Mermaid view projection (Mode 1 static blueprint, Mode 2 live runtime state).
//!
//! Strictly separates machine-readable typed binary SSOT from human-readable Mermaid views:
//! - Runtime self-cognition reads **only** the prior-epoch (`t - 1`) latched
//!   [`MapTelemetrySnapshot`], excludes the observing space's own pulse, and injects a read-only
//!   [`liminika_liminal::PortObservation`] through `PORT_ROLE_TOPOLOGY_VIEW` without ever parsing
//!   Mermaid text.
//! - Mermaid projection is strictly one-way (write-only view) and escapes every label through
//!   `escape_mermaid_label`.

use std::collections::BTreeSet;

use liminika_liminal::{
    AgeEpochs, BoundaryPulse, EpochLow16, LACUNA_CODE_EXTERIOR, LogicalEpoch,
    PORT_OBS_FLAG_CROSS_KIND_TENSION, PORT_OBS_FLAG_CROSS_SPACE, PORT_OBS_FLAG_ENSEMBLE_SPLIT,
    PortObservation, Q7_UNIT, Q15_UNIT, TemporalKind, TensionKind,
};

use crate::atlas::{DynamicSpaceTable, SpaceId, TopologyAtlas, escape_mermaid_label};
use crate::clock::AbsenceClockMode;
use crate::observer_index::ObserverIndex;

/// Fixed L1-friendly capacity for top active non-veto tension entries (`16`).
pub const TELEMETRY_TOP_TENSION_CAP: usize = 16;

/// Fixed L1-friendly capacity for depth-1 subtree telemetry summaries (`32`).
pub const TELEMETRY_SUBTREE_SUMMARY_CAP: usize = 32;

/// `O(K)` spatial slice filter over an immutable [`TopologyAtlas`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DomainMapFilter {
    /// Include every space registered in the atlas.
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
    /// Effective ensemble spread in Q0.7 (`0..=127`).
    pub ensemble_spread_q7: u8,
    /// Space-local epoch when this tension was recorded.
    pub epoch_id: LogicalEpoch,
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
            ensemble_spread_q7: 0,
            epoch_id: LogicalEpoch::ZERO,
        }
    }

    /// Returns `true` when this entry carries active tension or ensemble spread.
    #[inline(always)]
    #[must_use]
    pub const fn is_active(self) -> bool {
        self.space_id.0 != u32::MAX && (self.tension_q7 > 0 || self.ensemble_spread_q7 > 0)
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
    /// Peak active ensemble spread in Q0.7 across this subtree (`0..=127`).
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

/// Fixed-size L1-friendly typed binary domain telemetry snapshot (machine-readable SSOT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapTelemetrySnapshot {
    /// Last committed macro turn epoch (`t - 1` inside the prior-epoch latch).
    pub completed_epoch: LogicalEpoch,
    /// Total distinct `Temporal` spaces stepped at least once.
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
    ever_active: bool,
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
            ever_active: false,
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
            ensemble_spread_q7: self.spread_q7,
            epoch_id: self.epoch_id,
        }
    }
}

/// Incrementally maintained domain telemetry index with per-space exact backing and prior-epoch
/// (`t - 1`) latching.
#[derive(Debug, Clone)]
pub struct MapTelemetryIndex {
    live: MapTelemetrySnapshot,
    prior_epoch_latch: MapTelemetrySnapshot,
    live_second_frozen: (Option<SpaceId>, u32),
    prior_second_frozen: (Option<SpaceId>, u32),
    records: Box<[SpaceTelemetryRecord]>,
    total_active_tensions: usize,
}

impl MapTelemetryIndex {
    /// Allocates a clean [`MapTelemetryIndex`] sized for `space_count` spaces.
    #[must_use]
    pub fn new(space_count: usize) -> Self {
        Self {
            live: MapTelemetrySnapshot::empty(),
            prior_epoch_latch: MapTelemetrySnapshot::empty(),
            live_second_frozen: (None, 0),
            prior_second_frozen: (None, 0),
            records: vec![SpaceTelemetryRecord::empty(); space_count].into_boxed_slice(),
            total_active_tensions: 0,
        }
    }

    /// Borrows the live (in-progress turn `t`) telemetry snapshot.
    #[inline(always)]
    #[must_use]
    pub const fn live_snapshot(&self) -> &MapTelemetrySnapshot {
        &self.live
    }

    /// Borrows the committed prior-epoch (`t - 1`) latched telemetry snapshot.
    #[inline(always)]
    #[must_use]
    pub const fn prior_epoch_snapshot(&self) -> &MapTelemetrySnapshot {
        &self.prior_epoch_latch
    }

    /// Latches the current live telemetry state as the committed snapshot for `completed_epoch`
    /// so the subsequent turn (`t + 1`) reads strictly non-recursive prior-epoch (`t`) data.
    pub fn commit_epoch(&mut self, completed_epoch: LogicalEpoch) {
        self.live.completed_epoch = completed_epoch;
        self.prior_epoch_latch = self.live;
        self.prior_second_frozen = self.live_second_frozen;
    }

    /// Incrementally updates live telemetry after a space emits a stamped [`BoundaryPulse`],
    /// preserving exact peaks and backfilling bounded Top-K rings from per-space backing records
    /// whenever more than 16 spaces carry simultaneous tension or silence deltas.
    pub fn record_pulse(
        &mut self,
        space_id: SpaceId,
        subtree_root: SpaceId,
        temporal_kind: TemporalKind,
        pulse: &BoundaryPulse,
        macro_spread_q7: u8,
    ) {
        let idx = space_id.index();
        if idx >= self.records.len() {
            return;
        }
        let eff_spread = pulse.ensemble_spread_q7.max(macro_spread_q7);
        let eff_tension = pulse.tension_q7;
        let has_signal = eff_tension > 0 || eff_spread > 0;
        let tension_kind = pulse.decoded_tension_kind().unwrap_or(TensionKind::None);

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

        // Update longest & runner-up observed parent silence gaps without 16-slot overflow loss.
        self.update_frozen_peaks(space_id, prev_frozen, pulse.parent_delta_epochs);

        // Update bounded Top-K tension ring with exact backfill from per-space backing records.
        self.update_top_tensions(TensionEntry {
            space_id,
            subtree_root,
            locality_sig: pulse.locality_sig,
            tension_q7: eff_tension,
            tension_kind,
            ensemble_spread_q7: eff_spread,
            epoch_id: pulse.epoch_id,
        });

        // Update bounded per-subtree summary with exact peak preservation across overflows.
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

    /// Projects the prior-epoch (`t - 1`) latched SSOT into a read-only, self-excluded
    /// [`PortObservation`] for a `PORT_ROLE_TOPOLOGY_VIEW` port.
    ///
    /// Triple barrier:
    /// 1. Reads strictly from `self.prior_epoch_latch` (`t - 1`), never the live in-progress turn.
    /// 2. Excludes every entry belonging to `observer_id` (zero self-amplification).
    /// 3. Emits `PortObservation::unobserved()` when no peer tension/spread exists so calm fast
    ///    paths remain completely unblocked, and demotes active peer alerts strictly to
    ///    `Lacuna::Exterior` with zero privilege tags or restrictions.
    #[must_use]
    pub fn project_topology_view_observation(&self, observer_id: SpaceId) -> PortObservation {
        let latch = &self.prior_epoch_latch;
        if latch.completed_epoch == LogicalEpoch::ZERO {
            return PortObservation::unobserved();
        }

        let mut peak_tension_q7 = 0u8;
        let mut peak_spread_q7 = 0u8;
        let mut peak_sig = 0u32;
        let mut peer_signal_found = false;

        for entry in latch.active_tensions() {
            if entry.space_id == observer_id || !entry.is_active() {
                continue;
            }
            peer_signal_found = true;
            if entry.tension_q7 > peak_tension_q7
                || (entry.tension_q7 == peak_tension_q7
                    && entry.ensemble_spread_q7 > peak_spread_q7)
            {
                peak_sig = entry.locality_sig;
            }
            if entry.tension_q7 > peak_tension_q7 {
                peak_tension_q7 = entry.tension_q7;
            }
            if entry.ensemble_spread_q7 > peak_spread_q7 {
                peak_spread_q7 = entry.ensemble_spread_q7;
            }
        }

        if !peer_signal_found {
            return PortObservation::unobserved();
        }

        let peer_frozen_delta = match latch.longest_frozen_space {
            Some(id) if id != observer_id => latch.longest_frozen_delta,
            Some(_) => match self.prior_second_frozen.0 {
                Some(sec_id) if sec_id != observer_id => self.prior_second_frozen.1,
                _ => 0,
            },
            None => 0,
        };
        let pressure_q15 = ((u32::from(peak_tension_q7) * 256)
            .max(peer_frozen_delta.saturating_mul(512)))
        .min(u32::from(Q15_UNIT)) as u16;

        let mut obs_flags = PORT_OBS_FLAG_CROSS_SPACE;
        if peak_tension_q7 > 0 {
            obs_flags |= PORT_OBS_FLAG_CROSS_KIND_TENSION;
        }
        if peak_spread_q7 > 0 {
            obs_flags |= PORT_OBS_FLAG_ENSEMBLE_SPLIT;
        }

        PortObservation {
            locality_sig: peak_sig,
            pressure_q15,
            source_epoch_low16: EpochLow16::new(latch.completed_epoch.raw() as u16),
            lacuna_code: LACUNA_CODE_EXTERIOR,
            policy_tag: 0,
            restrict_mask: 0,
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
        for (raw_id, &rec) in self.records.iter().enumerate() {
            if !rec.has_signal() {
                continue;
            }
            let cand = rec.as_tension_entry(SpaceId(raw_id as u32));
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
            for rec in self.records.iter() {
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

    fn update_frozen_peaks(&mut self, space_id: SpaceId, prev_delta: u32, new_delta: u32) {
        let cur_best_id = self.live.longest_frozen_space;
        let cur_best_val = self.live.longest_frozen_delta;
        let cur_sec_id = self.live_second_frozen.0;
        let cur_sec_val = self.live_second_frozen.1;

        let touched_top2 = cur_best_id == Some(space_id) || cur_sec_id == Some(space_id);
        let lowered_top2 = touched_top2 && new_delta < prev_delta;
        if lowered_top2 {
            self.rebuild_frozen_peaks();
            return;
        }

        if new_delta == 0 {
            return;
        }

        if cur_best_id == Some(space_id) {
            self.live.longest_frozen_delta = new_delta;
        } else if new_delta > cur_best_val
            || (new_delta == cur_best_val && cur_best_id.is_none_or(|b| space_id < b))
        {
            if cur_best_val > 0 {
                self.live_second_frozen = (cur_best_id, cur_best_val);
            }
            self.live.longest_frozen_space = Some(space_id);
            self.live.longest_frozen_delta = new_delta;
        } else if cur_sec_id == Some(space_id)
            || new_delta > cur_sec_val
            || (new_delta == cur_sec_val && cur_sec_id.is_none_or(|s| space_id < s))
        {
            self.live_second_frozen = (Some(space_id), new_delta);
        }
    }

    fn rebuild_frozen_peaks(&mut self) {
        let mut best: (Option<SpaceId>, u32) = (None, 0);
        let mut second: (Option<SpaceId>, u32) = (None, 0);
        for (raw_id, rec) in self.records.iter().enumerate() {
            let d = rec.frozen_delta;
            if d == 0 {
                continue;
            }
            let id = SpaceId(raw_id as u32);
            if d > best.1 || (d == best.1 && best.0.is_none_or(|b| id < b)) {
                second = best;
                best = (Some(id), d);
            } else if d > second.1 || (d == second.1 && second.0.is_none_or(|s| id < s)) {
                second = (Some(id), d);
            }
        }
        self.live.longest_frozen_space = best.0;
        self.live.longest_frozen_delta = best.1;
        self.live_second_frozen = second;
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
    ((entry.tension_q7 as u16) << 8) | (entry.ensemble_spread_q7 as u16)
}

/// Renders Mode 1 (Static Blueprint) Mermaid `flowchart TD` over `filter` in `O(K)`.
///
/// Separates `Temporal` time-owning trees from `Timeless` passive abstract spaces, escapes every
/// label via `escape_mermaid_label`, draws parent-child ownership edges as solid arrows, and
/// draws non-unfolding [`crate::atlas::CrossBoundaryLink`] edges as dashed arrows.
#[must_use]
pub fn render_static_domain_map_mermaid(atlas: &TopologyAtlas, filter: DomainMapFilter) -> String {
    let selected = atlas.filter_spaces(filter);
    let selected_set: BTreeSet<SpaceId> = selected.iter().copied().collect();

    let mut temporal_ids = Vec::new();
    let mut timeless_ids = Vec::new();
    for id in &selected {
        if let Some(node) = atlas.node(*id) {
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
            append_static_node_line(&mut out, atlas, *id);
        }
        out.push_str("  end\n");
    }
    if !timeless_ids.is_empty() {
        out.push_str("  subgraph Timeless[\"Timeless Abstract Spaces\"]\n");
        for id in &timeless_ids {
            append_static_node_line(&mut out, atlas, *id);
        }
        out.push_str("  end\n");
    }

    append_domain_edges(&mut out, atlas, &selected, &selected_set);
    out
}

/// Renders Mode 2 (Live Runtime Telemetry) Mermaid `flowchart TD` over `filter` in `O(K)`.
///
/// Overlays live `ACTIVE` / `FROZEN dt_p=...` / `COLD` / `TIMELESS` badges, lazy non-mutating
/// `effective_phase_window`, active `CrossKindTension`, and ensemble spread onto the filtered
/// domain topology. Strictly write-only view (never parsed back by runtime logic).
#[must_use]
pub fn render_live_domain_map_mermaid(
    atlas: &TopologyAtlas,
    dynamic: &DynamicSpaceTable,
    observer_index: &ObserverIndex,
    filter: DomainMapFilter,
) -> String {
    let selected = atlas.filter_spaces(filter);
    let selected_set: BTreeSet<SpaceId> = selected.iter().copied().collect();

    let mut temporal_ids = Vec::new();
    let mut timeless_ids = Vec::new();
    for id in &selected {
        if let Some(node) = atlas.node(*id) {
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
            append_live_node_line(&mut out, atlas, dynamic, observer_index, *id);
        }
        out.push_str("  end\n");
    }
    if !timeless_ids.is_empty() {
        out.push_str("  subgraph Timeless[\"Timeless Abstract Spaces (Live)\"]\n");
        for id in &timeless_ids {
            append_live_node_line(&mut out, atlas, dynamic, observer_index, *id);
        }
        out.push_str("  end\n");
    }

    append_domain_edges(&mut out, atlas, &selected, &selected_set);
    out
}

fn append_static_node_line(out: &mut String, atlas: &TopologyAtlas, id: SpaceId) {
    let Some(node) = atlas.node(id) else {
        return;
    };
    let label = escape_mermaid_label(atlas.name(id).unwrap_or("space"));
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
        (_, AbsenceClockMode::HostPhysicalSec(u)) if !u.is_disabled() => {
            format!("sec={}", u.raw())
        }
        (_, AbsenceClockMode::ParentTurns(n)) if n > 0 => format!("turns={n}"),
        _ => String::from("no_evap"),
    };
    out.push_str(&format!(
        "    S{}[\"{} [{}, {}, d{}, {}]\"]\n",
        id.0, label, kind_str, scope, node.depth, clock_str
    ));
}

fn append_live_node_line(
    out: &mut String,
    atlas: &TopologyAtlas,
    dynamic: &DynamicSpaceTable,
    observer_index: &ObserverIndex,
    id: SpaceId,
) {
    let Some(node) = atlas.node(id) else {
        return;
    };
    let label = escape_mermaid_label(atlas.name(id).unwrap_or("space"));
    let pulse = dynamic.pulse(id);

    let status = match node.temporal_kind {
        TemporalKind::Timeless => String::from("TIMELESS"),
        TemporalKind::Temporal => {
            let hdr = observer_index.header(id).copied().unwrap_or_default();
            if hdr.is_cold_birth() {
                String::from("COLD")
            } else if let Some(parent_id) = node.parent {
                let pe = observer_index.local_epoch(parent_id);
                let dt_p = pe.elapsed_since(hdr.last_seen_parent_epoch);
                let eff_w = observer_index.effective_phase_window(id, pe);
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
    if let Some(p) = pulse {
        if p.tension_q7 > 0 {
            extra.push_str(&format!(
                " T:{:?}({})",
                p.decoded_tension_kind().unwrap_or(TensionKind::None),
                p.tension_q7
            ));
        }
        if p.ensemble_spread_q7 > 0 {
            extra.push_str(&format!(" spr={}", p.ensemble_spread_q7));
        }
    }

    out.push_str(&format!(
        "    S{}[\"{} [{}{}]\"]\n",
        id.0, label, status, extra
    ));
}

fn append_domain_edges(
    out: &mut String,
    atlas: &TopologyAtlas,
    selected: &[SpaceId],
    selected_set: &BTreeSet<SpaceId>,
) {
    for &id in selected {
        let Some(node) = atlas.node(id) else {
            continue;
        };
        if let Some(parent) = node.parent
            && selected_set.contains(&parent)
        {
            out.push_str(&format!(
                "  S{} -->|\"p{} tags=0x{:02X}\"| S{}\n",
                parent.0,
                node.parent_port,
                node.transitive_tags.raw(),
                id.0
            ));
        }
    }
    for &id in selected {
        for link in atlas.cross_links(id) {
            if selected_set.contains(&link.target) {
                out.push_str(&format!(
                    "  S{} -.->|\"obs p{}\"| S{}\n",
                    link.observer.0, link.local_port, link.target.0
                ));
            }
        }
    }
}
