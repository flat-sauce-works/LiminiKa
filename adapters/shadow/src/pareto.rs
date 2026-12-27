// name: adapters/shadow/src/pareto.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-allocation pure-integer Tukey box-plot statistics (zero rounding loss via doubled
//! quartiles in `i128`, `n < 4` warmup, `IQR == 0` guard) and 1-vs-Rest Box-Pareto ranking
//! (`0` scalar weight coefficients, `0` floats, `0` `Confined` mixing, deterministic total-order
//! tie-break, direct bridge to [`ExternalScoreSlot`]).

use liminika_liminal::{Lacuna, Q7_MAX, Q7_UNIT};

use crate::error::ShadowSearchError;
use crate::signal::{ExternalScoreSlot, ObservationSignal};

/// Fixed stack buffer capacity for zero-allocation Tukey sample sorting (`32`).
pub const TUKEY_MAX_SAMPLES: usize = 32;

/// Minimum sample count required before Tukey fences activate (`4`).
pub const TUKEY_WARMUP_MIN_SAMPLES: usize = 4;

/// Number of colorless integer minimization axes compared in Box-Pareto evaluation (`4`).
pub const PARETO_AXES: usize = 4;

/// Maximum candidates evaluated in one zero-allocation 1-vs-Rest Box-Pareto pass (`16`).
pub const PARETO_MAX_CANDIDATES: usize = 16;

/// Deterministic outlier classification against a [`TukeySummary`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TukeyClassification {
    /// Sample window has fewer than `4` samples; outlier detection is suppressed.
    Warmup = 0,
    /// Value lies within `[Q1 - 1.5 * IQR, Q3 + 1.5 * IQR]` (inclusive) or equals `Q2` when
    /// `IQR == 0`.
    InFence = 1,
    /// Degenerate `IQR == 0` distribution where `value != Q2`; guarded against spurious infinite
    /// dispersion flags.
    ZeroIqrGuarded = 2,
    /// Value falls strictly below the lower Tukey fence (`2 * (Q1 - x) > 3 * IQR`).
    LowOutlier = 3,
    /// Value falls strictly above the upper Tukey fence (`2 * (x - Q3) > 3 * IQR`).
    HighOutlier = 4,
}

impl TukeyClassification {
    /// Returns `true` strictly for [`Self::LowOutlier`] or [`Self::HighOutlier`].
    #[inline(always)]
    #[must_use]
    pub const fn is_outlier(self) -> bool {
        matches!(self, Self::LowOutlier | Self::HighOutlier)
    }
}

/// Exact widened-integer Tukey box-plot summary (`0` floats, `0` rounding loss).
///
/// Quartiles are stored doubled (`q1_x2 = 2 * Q1`, `q2_x2 = 2 * Q2`, `q3_x2 = 2 * Q3`,
/// `iqr_x2 = 2 * IQR`) in `i128` so half-integer medians and `1.5 * IQR` fences remain exact
/// across the full `i64::MIN..=i64::MAX` domain without overflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TukeySummary {
    /// Number of samples folded into this summary (`0..=32`).
    pub sample_count: u8,
    /// `true` iff `sample_count >= 4`.
    pub warmed_up: bool,
    /// Minimum sample (`0` when empty).
    pub min: i64,
    /// Maximum sample (`0` when empty).
    pub max: i64,
    /// Exact doubled lower quartile (`2 * Q1`).
    pub q1_x2: i128,
    /// Exact doubled median (`2 * Q2`).
    pub q2_x2: i128,
    /// Exact doubled upper quartile (`2 * Q3`).
    pub q3_x2: i128,
    /// Exact doubled interquartile range (`q3_x2 - q1_x2 = 2 * IQR >= 0`).
    pub iqr_x2: i128,
}

impl TukeySummary {
    /// Empty uninitialized summary (`sample_count == 0`, `warmed_up == false`).
    pub const EMPTY: Self = Self {
        sample_count: 0,
        warmed_up: false,
        min: 0,
        max: 0,
        q1_x2: 0,
        q2_x2: 0,
        q3_x2: 0,
        iqr_x2: 0,
    };

    /// Returns the floored integer lower quartile (`Q1 = q1_x2.div_euclid(2)`).
    #[inline(always)]
    #[must_use]
    pub const fn q1_floor(self) -> i64 {
        self.q1_x2.div_euclid(2) as i64
    }

    /// Returns the floored integer median (`Q2 = q2_x2.div_euclid(2)`).
    #[inline(always)]
    #[must_use]
    pub const fn q2_floor(self) -> i64 {
        self.q2_x2.div_euclid(2) as i64
    }

    /// Returns the floored integer upper quartile (`Q3 = q3_x2.div_euclid(2)`).
    #[inline(always)]
    #[must_use]
    pub const fn q3_floor(self) -> i64 {
        self.q3_x2.div_euclid(2) as i64
    }

    /// Returns `true` when warmed up and `IQR == 0`.
    #[inline(always)]
    #[must_use]
    pub const fn is_zero_iqr(self) -> bool {
        self.warmed_up && self.iqr_x2 == 0
    }

    /// Classifies `value` against exact Tukey `1.5 * IQR` fences using widened `i128` arithmetic
    /// (`0` floats, `0` division, `0` rounding loss):
    /// - `sample_count < 4` => [`TukeyClassification::Warmup`]
    /// - `iqr_x2 == 0`:
    ///   - `2 * value == q2_x2` => [`TukeyClassification::InFence`]
    ///   - `|2 * value - q2_x2| <= max(4, |q2_x2| / 4)` => [`TukeyClassification::ZeroIqrGuarded`]
    ///     (suppresses 1-LSB/small jitter on flat baselines)
    ///   - otherwise => [`TukeyClassification::HighOutlier`] / [`TukeyClassification::LowOutlier`]
    ///     (detects genuine spikes even on constant `IQR == 0` windows)
    /// - `2 * (2 * value - q3_x2) > 3 * iqr_x2` => [`TukeyClassification::HighOutlier`]
    /// - `2 * (q1_x2 - 2 * value) > 3 * iqr_x2` => [`TukeyClassification::LowOutlier`]
    /// - Otherwise => [`TukeyClassification::InFence`]
    #[inline]
    #[must_use]
    pub const fn classify(self, value: i64) -> TukeyClassification {
        if !self.warmed_up {
            return TukeyClassification::Warmup;
        }
        let x2 = (value as i128) * 2;
        if self.iqr_x2 == 0 {
            if x2 == self.q2_x2 {
                return TukeyClassification::InFence;
            }
            let diff_x2 = x2.abs_diff(self.q2_x2);
            let rel_guard = self.q2_x2.unsigned_abs() / 4;
            let guard_x2 = if rel_guard > 4 { rel_guard } else { 4 };
            if diff_x2 <= guard_x2 {
                return TukeyClassification::ZeroIqrGuarded;
            }
            return if x2 > self.q2_x2 {
                TukeyClassification::HighOutlier
            } else {
                TukeyClassification::LowOutlier
            };
        }
        let three_iqr_x2 = self.iqr_x2 * 3;
        if x2 > self.q3_x2 && (x2 - self.q3_x2) * 2 > three_iqr_x2 {
            return TukeyClassification::HighOutlier;
        }
        if x2 < self.q1_x2 && (self.q1_x2 - x2) * 2 > three_iqr_x2 {
            return TukeyClassification::LowOutlier;
        }
        TukeyClassification::InFence
    }
}

#[inline]
const fn median_x2_sorted(sorted: &[i64], start: usize, len: usize) -> i128 {
    let mid = start + (len / 2);
    if len % 2 == 1 {
        (sorted[mid] as i128) * 2
    } else {
        (sorted[mid - 1] as i128) + (sorted[mid] as i128)
    }
}

/// Computes an exact [`TukeySummary`] using a zero-allocation stack insertion sort over at most
/// the trailing [`TUKEY_MAX_SAMPLES`] (`32`) samples of `samples`.
///
/// Identical bit-for-bit on 32-bit WASM and 64-bit native targets.
#[must_use]
pub fn compute_tukey_summary(samples: &[i64]) -> TukeySummary {
    if samples.is_empty() {
        return TukeySummary::EMPTY;
    }
    let slice = if samples.len() > TUKEY_MAX_SAMPLES {
        &samples[samples.len() - TUKEY_MAX_SAMPLES..]
    } else {
        samples
    };
    let n = slice.len();
    let mut buf = [0i64; TUKEY_MAX_SAMPLES];
    buf[..n].copy_from_slice(slice);

    // Deterministic zero-alloc insertion sort.
    let mut i = 1usize;
    while i < n {
        let key = buf[i];
        let mut j = i;
        while j > 0 && buf[j - 1] > key {
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = key;
        i += 1;
    }

    let q2_x2 = median_x2_sorted(&buf, 0, n);
    let half = n / 2;
    let (q1_x2, q3_x2) = if n < TUKEY_WARMUP_MIN_SAMPLES {
        (q2_x2, q2_x2)
    } else {
        let lower = median_x2_sorted(&buf, 0, half);
        let upper_start = if n % 2 == 0 { half } else { half + 1 };
        let upper = median_x2_sorted(&buf, upper_start, half);
        (lower, upper)
    };
    TukeySummary {
        sample_count: n as u8,
        warmed_up: n >= TUKEY_WARMUP_MIN_SAMPLES,
        min: buf[0],
        max: buf[n - 1],
        q1_x2,
        q2_x2,
        q3_x2,
        iqr_x2: q3_x2 - q1_x2,
    }
}

/// Public-zone multi-axis candidate for 1-vs-Rest Box-Pareto evaluation (`0` `Confined` mixing).
///
/// All `PARETO_AXES` (`4`) values are lower-is-better fixed-width integers. Hard-constraint
/// rejections (`hard_excluded == true`: `Deny`, `Lacuna::Undefined`, or `VETOED`) are stripped
/// strictly before any Pareto or Tukey comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PublicParetoCandidate {
    /// Deterministic candidate identifier used as final total-order tie-breaker.
    pub candidate_id: u32,
    /// Source slot index (`0..=15`).
    pub slot_index: u8,
    /// Four lower-is-better colorless integer objective axes.
    pub axes: [i64; PARETO_AXES],
    /// `true` iff this candidate failed a hard constraint (`Deny` / `Undefined` / `VETOED`) and
    /// must be excluded before Pareto evaluation.
    pub hard_excluded: bool,
}

impl PublicParetoCandidate {
    /// Constructs a public multi-axis candidate directly from colorless integer axes.
    #[inline(always)]
    #[must_use]
    pub const fn new_public(
        candidate_id: u32,
        slot_index: u8,
        axes: [i64; PARETO_AXES],
        hard_excluded: bool,
    ) -> Self {
        Self {
            candidate_id,
            slot_index,
            axes,
            hard_excluded,
        }
    }

    /// Projects a public [`ObservationSignal`] and `effective_cost` into 4 colorless lower-is-better
    /// axes: `[effective_cost, max(conflict_q7, pressure_q15 >> 8), deficit_q7, 128 - confidence_q7]`.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::ZoneContamination`] if `signal.is_confidential()`, or
    /// [`ShadowSearchError::InvalidSignal`] if `signal` fails structural bounds.
    #[inline]
    pub fn try_from_signal(
        candidate_id: u32,
        slot_index: u8,
        effective_cost: u32,
        signal: &ObservationSignal,
        lacuna: Lacuna,
        is_vetoed_or_denied: bool,
    ) -> Result<Self, ShadowSearchError> {
        if signal.is_confidential() {
            return Err(ShadowSearchError::ZoneContamination);
        }
        if !signal.is_structurally_valid() {
            return Err(ShadowSearchError::InvalidSignal);
        }
        let hard_excluded =
            is_vetoed_or_denied || signal.external_fault || lacuna == Lacuna::Undefined;
        // Project Unobserved / !observed signals conservatively to worst-case friction,
        // deficit, and uncertainty so missing observations can never dominate observed Interior
        // peers in lower-is-better Box-Pareto ranking.
        let axes = if !signal.observed || lacuna == Lacuna::Unobserved {
            [
                i64::from(effective_cost),
                i64::from(Q7_MAX),
                i64::from(Q7_UNIT),
                i64::from(Q7_UNIT),
            ]
        } else {
            let pressure_q7 = (signal.pressure_q15 >> 8) as u8;
            let friction_q7 = if signal.conflict_q7 >= pressure_q7 {
                signal.conflict_q7
            } else {
                pressure_q7
            };
            let uncertainty_q7 = Q7_UNIT.saturating_sub(signal.confidence_q7);
            [
                i64::from(effective_cost),
                i64::from(friction_q7),
                i64::from(signal.deficit_q7),
                i64::from(uncertainty_q7),
            ]
        };
        Ok(Self {
            candidate_id,
            slot_index,
            axes,
            hard_excluded,
        })
    }
}

/// Ranked 1-vs-Rest Box-Pareto record for one admitted public candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PublicParetoEntry {
    /// Candidate identifier.
    pub candidate_id: u32,
    /// Source slot index.
    pub slot_index: u8,
    /// Deterministic rank (`0` = strongest).
    pub rank: u8,
    /// Number of admitted peers strictly dominating this candidate (`0` = Pareto frontier).
    pub dominated_by_count: u8,
    /// Number of admitted peers strictly dominated by this candidate.
    pub dominates_count: u8,
    /// Number of axes where this candidate is a `HighOutlier` (worse) relative to Rest.
    pub rest_high_outlier_axes: u8,
    /// Number of axes where this candidate is a `LowOutlier` (better) relative to Rest.
    pub rest_low_outlier_axes: u8,
    /// Number of axes where this candidate strictly beats the Rest median (`2 * x < q2_x2`).
    pub rest_below_median_axes: u8,
    /// Original lower-is-better integer axes.
    pub axes: [i64; PARETO_AXES],
}

impl PublicParetoEntry {
    /// Zeroed placeholder entry for fixed stack arrays.
    pub const ZEROED: Self = Self {
        candidate_id: 0,
        slot_index: 0,
        rank: 0,
        dominated_by_count: 0,
        dominates_count: 0,
        rest_high_outlier_axes: 0,
        rest_low_outlier_axes: 0,
        rest_below_median_axes: 0,
        axes: [0; PARETO_AXES],
    };

    /// Returns `true` iff zero admitted peers strictly dominate this candidate.
    #[inline(always)]
    #[must_use]
    pub const fn is_nondominated(self) -> bool {
        self.dominated_by_count == 0
    }

    /// Converts this 1-vs-Rest Box-Pareto standing into a colorless [`ExternalScoreSlot`] that
    /// feeds directly into [`ObservationSignal::external_score`] (`0` floats, monotonic in rank).
    #[inline]
    #[must_use]
    pub const fn to_external_score_slot(
        self,
        unit_step: u32,
        admitted_count: u8,
    ) -> ExternalScoreSlot {
        if admitted_count <= 1 {
            return ExternalScoreSlot::NEUTRAL;
        }
        let penalty_u64 = (self.rank as u64) * (unit_step as u64);
        let delta_cost = if penalty_u64 > (i32::MAX as u64) {
            i32::MAX
        } else {
            penalty_u64 as i32
        };
        let nondom_bit = if self.dominated_by_count == 0 {
            1u16 << 15
        } else {
            0
        };
        let signal_tag =
            nondom_bit | (((self.rest_high_outlier_axes & 0x07) as u16) << 8) | (self.rank as u16);
        ExternalScoreSlot {
            delta_cost,
            confidence_q7: Q7_UNIT,
            signal_tag,
        }
    }
}

/// Complete deterministic result of a zero-allocation public 1-vs-Rest Box-Pareto pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PublicParetoReport {
    /// Number of admitted candidates evaluated (`0..=16`).
    pub admitted_count: u8,
    /// Number of candidates stripped by hard constraints before Pareto evaluation.
    pub hard_excluded_count: u8,
    /// Number of non-dominated Pareto-frontier candidates (`<= admitted_count`).
    pub frontier_count: u8,
    /// Ranked admitted entries in exact total order (`entries[0..admitted_count]`).
    pub entries: [PublicParetoEntry; PARETO_MAX_CANDIDATES],
}

impl PublicParetoReport {
    /// Returns the ranked admitted slice (`0..=16`).
    #[inline(always)]
    #[must_use]
    pub fn ranked(&self) -> &[PublicParetoEntry] {
        &self.entries[..(self.admitted_count as usize)]
    }

    /// Returns the deterministic top-ranked candidate, if at least one candidate was admitted.
    #[inline(always)]
    #[must_use]
    pub fn best(&self) -> Option<PublicParetoEntry> {
        if self.admitted_count == 0 {
            None
        } else {
            Some(self.entries[0])
        }
    }
}

#[inline(always)]
const fn strictly_dominates(a: &[i64; PARETO_AXES], b: &[i64; PARETO_AXES]) -> bool {
    let mut strictly_better = false;
    let mut k = 0usize;
    while k < PARETO_AXES {
        if a[k] > b[k] {
            return false;
        }
        if a[k] < b[k] {
            strictly_better = true;
        }
        k += 1;
    }
    strictly_better
}

#[inline(always)]
const fn entry_outranks(a: &PublicParetoEntry, b: &PublicParetoEntry) -> bool {
    if a.dominated_by_count != b.dominated_by_count {
        return a.dominated_by_count < b.dominated_by_count;
    }
    if a.rest_high_outlier_axes != b.rest_high_outlier_axes {
        return a.rest_high_outlier_axes < b.rest_high_outlier_axes;
    }
    if a.dominates_count != b.dominates_count {
        return a.dominates_count > b.dominates_count;
    }
    if a.rest_low_outlier_axes != b.rest_low_outlier_axes {
        return a.rest_low_outlier_axes > b.rest_low_outlier_axes;
    }
    if a.rest_below_median_axes != b.rest_below_median_axes {
        return a.rest_below_median_axes > b.rest_below_median_axes;
    }
    let mut k = 0usize;
    while k < PARETO_AXES {
        if a.axes[k] != b.axes[k] {
            return a.axes[k] < b.axes[k];
        }
        k += 1;
    }
    a.candidate_id < b.candidate_id
}

/// Evaluates `candidates` via pure-integer 1-vs-Rest Box-Pareto (`0` scalar weight coefficients,
/// `0` floats, `0` heap allocations):
/// 1. Rejects `> 16` candidates fail-closed.
/// 2. Removes all `hard_excluded` (`Deny` / `Undefined` / `VETOED`) candidates before evaluation.
/// 3. Computes Pareto dominance and 1-vs-Rest Tukey box standings against `U_admitted \ {S}`
///    (Tukey outlier fences activate once `|Rest| >= 4`; for smaller peer sets, Pareto dominance
///    and `rest_below_median_axes` supply the full total order during Tukey warmup).
/// 4. Produces a 100% deterministic total-order ranking even when all candidates are non-dominated
///    or tied on every axis.
///
/// # Errors
/// Returns [`ShadowSearchError::CapacityExceeded`] if `candidates.len() > 16`.
pub fn evaluate_public_box_pareto(
    candidates: &[PublicParetoCandidate],
) -> Result<PublicParetoReport, ShadowSearchError> {
    evaluate_public_box_pareto_with_peers(candidates, &[])
}

/// Evaluates `candidates` via pure-integer 1-vs-Rest Box-Pareto while augmenting each candidate's
/// Tukey `Rest` reference distribution with admitted `reference_peers` (for example, non-frontier
/// active sibling leaves from a width-4 multi-depth search tree).
///
/// - Only admitted entries from `candidates` are Pareto-ranked and returned in
///   [`PublicParetoReport::entries`], preserving width-4 frontier slot indices (`0..4`).
/// - `hard_excluded` entries in both `candidates` and `reference_peers` are stripped before any
///   comparison.
/// - For each admitted candidate `S`, Tukey fences are computed over
///   `(U_admitted \ {S}) U P_admitted` (up to `31 <= TUKEY_MAX_SAMPLES` samples, zero allocation),
///   enabling exact `TUKEY_WARMUP_MIN_SAMPLES` (`4`) outlier detection on width-4 frontiers once
///   at least one non-frontier sibling peer is present.
///
/// # Errors
/// Returns [`ShadowSearchError::CapacityExceeded`] if `candidates.len() > 16` or
/// `reference_peers.len() > 16`.
pub fn evaluate_public_box_pareto_with_peers(
    candidates: &[PublicParetoCandidate],
    reference_peers: &[PublicParetoCandidate],
) -> Result<PublicParetoReport, ShadowSearchError> {
    if candidates.len() > PARETO_MAX_CANDIDATES || reference_peers.len() > PARETO_MAX_CANDIDATES {
        return Err(ShadowSearchError::CapacityExceeded);
    }
    let mut admitted =
        [PublicParetoCandidate::new_public(0, 0, [0; PARETO_AXES], false); PARETO_MAX_CANDIDATES];
    let mut admitted_count = 0usize;
    let mut hard_excluded_count = 0u8;

    for &cand in candidates {
        if cand.hard_excluded {
            hard_excluded_count += 1;
            continue;
        }
        admitted[admitted_count] = cand;
        admitted_count += 1;
    }

    let mut peers =
        [PublicParetoCandidate::new_public(0, 0, [0; PARETO_AXES], false); PARETO_MAX_CANDIDATES];
    let mut peer_count = 0usize;
    for &peer in reference_peers {
        if peer.hard_excluded {
            continue;
        }
        peers[peer_count] = peer;
        peer_count += 1;
    }

    let mut entries = [PublicParetoEntry::ZEROED; PARETO_MAX_CANDIDATES];
    let mut frontier_count = 0u8;

    for i in 0..admitted_count {
        let cur = admitted[i];
        let mut dominated_by = 0u8;
        let mut dominates = 0u8;
        for (j, peer) in admitted.iter().enumerate().take(admitted_count) {
            if i == j {
                continue;
            }
            if strictly_dominates(&peer.axes, &cur.axes) {
                dominated_by += 1;
            }
            if strictly_dominates(&cur.axes, &peer.axes) {
                dominates += 1;
            }
        }
        if dominated_by == 0 {
            frontier_count += 1;
        }

        let mut high_outliers = 0u8;
        let mut low_outliers = 0u8;
        let mut below_median = 0u8;
        let total_rest = admitted_count.saturating_sub(1) + peer_count;
        if total_rest >= 1 {
            let mut rest_buf = [0i64; TUKEY_MAX_SAMPLES];
            for k in 0..PARETO_AXES {
                let mut rlen = 0usize;
                for (j, peer) in admitted.iter().enumerate().take(admitted_count) {
                    if i != j && rlen < TUKEY_MAX_SAMPLES {
                        rest_buf[rlen] = peer.axes[k];
                        rlen += 1;
                    }
                }
                for peer in peers.iter().take(peer_count) {
                    if rlen < TUKEY_MAX_SAMPLES {
                        rest_buf[rlen] = peer.axes[k];
                        rlen += 1;
                    }
                }
                let summary = compute_tukey_summary(&rest_buf[..rlen]);
                match summary.classify(cur.axes[k]) {
                    TukeyClassification::HighOutlier => high_outliers += 1,
                    TukeyClassification::LowOutlier => low_outliers += 1,
                    TukeyClassification::Warmup
                    | TukeyClassification::InFence
                    | TukeyClassification::ZeroIqrGuarded => {}
                }
                if (cur.axes[k] as i128) * 2 < summary.q2_x2 {
                    below_median += 1;
                }
            }
        }

        entries[i] = PublicParetoEntry {
            candidate_id: cur.candidate_id,
            slot_index: cur.slot_index,
            rank: 0,
            dominated_by_count: dominated_by,
            dominates_count: dominates,
            rest_high_outlier_axes: high_outliers,
            rest_low_outlier_axes: low_outliers,
            rest_below_median_axes: below_median,
            axes: cur.axes,
        };
    }

    // Deterministic insertion sort by strict total order.
    let mut a = 1usize;
    while a < admitted_count {
        let key = entries[a];
        let mut b = a;
        while b > 0 && entry_outranks(&key, &entries[b - 1]) {
            entries[b] = entries[b - 1];
            b -= 1;
        }
        entries[b] = key;
        a += 1;
    }
    for (idx, item) in entries.iter_mut().enumerate().take(admitted_count) {
        item.rank = idx as u8;
    }

    Ok(PublicParetoReport {
        admitted_count: admitted_count as u8,
        hard_excluded_count,
        frontier_count,
        entries,
    })
}
