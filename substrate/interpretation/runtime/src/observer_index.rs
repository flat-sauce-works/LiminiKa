// name: substrate/interpretation/runtime/src/observer_index.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic two-tier hybrid multi-observer and space-epoch temporal index ([`ObserverIndex`]).
//!
//! Tracks per-space discrete turn epochs, 32-parent-turn phase windows, and observation
//! epochs across up to `16` independent observer channels without enlarging `Lv.0`–`Lv.2`
//! fixed-size wire units or introducing tuning parameters:
//! - **Tier 1 (L1-friendly dense epoch header, `16 B` / space)**: `local_epoch: LogicalEpoch`
//!   (`4 B`), `last_seen_parent_epoch: LogicalEpoch` (`4 B`), `phase_window_bits: u32` (`4 B`),
//!   `observer_mask: u16` (`2 B`), and `warm_slot: u16` (`2 B`). At `4,096` spaces this occupies
//!   exactly `64 KiB` (`0 B` device-memory delta).
//! - **Tier 2 (L2-friendly sparse warm pool, `256..=512` slots x `64 B` cache lines)**: holds
//!   per-channel `[LogicalEpoch; 16]` frozen epochs (`16–32 KiB`) paired with a reverse
//!   `owner_space_id: Box<[u32]>` table (`1–2 KiB`), partitioned into disjoint public
//!   (`[0..public_warm_cap]`) and confined (`[public_warm_cap..cap]`) ranges so local/secret
//!   activity can never evict public spaces' Tier 2 slots.
//! - **Flagless freeze**: unstepped spaces incur zero background mutation; `effective_phase_window`
//!   computes lazy non-mutating phase shifts in `O(1)`, and `local_epoch == LogicalEpoch::ZERO`
//!   distinguishes unstepped spaces from post-step silence.
//! - **Single-observer zero-overhead fast path**: spaces touched by at most one observer channel
//!   consume zero Tier 2 warm slots. When a second distinct channel arrives, the first channel's
//!   frozen `local_epoch` is promoted losslessly into the newly claimed Tier 2 slot.
//! - **Read-time ownership verification**: every Tier 2 lookup verifies
//!   `owner_space_id[slot] == space_id` as the sole source of truth and falls back fail-closed in
//!   one branch to Tier 1 `local_epoch` on reuse/eviction (zero aliasing, monotonic).
//! - **Zero privilege interference**: strictly read-only temporal metadata; never interacts with
//!   `Clearance<Commit>`, `PolicyTag`, or `RESTRICT_PINNED`.
//! - **Visibility contract**: static `local_only` / `SECRET` spaces are isolated into the confined
//!   Tier 2 partition via [`ObserverIndex::for_graph`]. A portable space executing a dynamic
//!   `POLICY_TAG_SECRET` turn still increments its own cumulative `local_epoch` (redacted by
//!   [`crate::WholeView`] while that pulse is latest); workloads requiring strict 0-bit
//!   non-interference must run in `local_only` spaces.

use std::mem::{align_of, size_of};

use liminika_liminal::{
    BoundaryPulse, Lacuna, LogicalEpoch, PULSE_FLAG_BOUND_CEILING, PULSE_FLAG_CLOCK_DRIFT,
    PULSE_FLAG_CROSS_KIND_TENSION, PULSE_FLAG_EXTERIOR_ALERT, PULSE_FLAG_FAULT,
    PULSE_FLAG_POLICY_VETO, TENSION_KIND_NONE,
};

use crate::telemetry_map::{TelemetryScope, is_space_public_eligible};
use crate::topology_graph::{SpaceId, TopologyGraph};
use crate::whole_view::WarmPoolViewStats;

/// Maximum number of independent observer channels tracked per space (`16`, bit width of `u16`).
pub const MAX_OBSERVER_CHANNELS: usize = 16;

/// Default Tier 2 warm pool slot count (`256` slots x `64 B` = `16 KiB` + `1 KiB` owner table).
pub const DEFAULT_WARM_POOL_CAPACITY: usize = 256;

/// Maximum Tier 2 warm pool slot count (`512` slots x `64 B` = `32 KiB` + `2 KiB` owner table).
pub const MAX_WARM_POOL_CAPACITY: usize = 512;

/// Sentinel `warm_slot` value indicating no Tier 2 warm slot is currently bound.
pub const WARM_SLOT_NONE: u16 = u16::MAX;

/// Sentinel `owner_space_id` value indicating an unoccupied Tier 2 warm slot.
pub const OWNER_SPACE_NONE: u32 = u32::MAX;

/// Validated observer channel index (`0..16`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObserverChannel(u8);

impl ObserverChannel {
    /// Constructs a validated [`ObserverChannel`] when `id < MAX_OBSERVER_CHANNELS` (`16`).
    #[inline(always)]
    #[must_use]
    pub const fn new(id: u8) -> Option<Self> {
        if (id as usize) < MAX_OBSERVER_CHANNELS {
            Some(Self(id))
        } else {
            None
        }
    }

    /// Returns the raw zero-based channel index (`0..16`).
    #[inline(always)]
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns the one-hot 16-bit mask bit for this channel.
    #[inline(always)]
    #[must_use]
    pub const fn bit(self) -> u16 {
        1u16 << self.0
    }
}

/// Width of the discrete parent-turn phase activity window (`32` parent cut turns).
pub const PHASE_WINDOW_BITS: u32 = 32;

/// Width of the heartbeat-resistant deviation co-activity window (`32` deviation turns).
pub const DEVIATION_WINDOW_BITS: u32 = 32;

/// Returns `true` when `pulse` carries a non-nominal boundary deviation
/// (`Lacuna != Interior`, active `TensionKind` / `tension_q7 > 0`, policy veto, bound ceiling,
/// cross-kind tension, clock drift, exterior alert, or fault).
///
/// Pure nominal heartbeats (`Lacuna::Interior`, `TensionKind::None`, zero alert/veto/ceiling
/// flags) return `false` so [`ObserverIndex::record_deviation_turn`] never shifts out prior
/// deviation history during routine idle heartbeats.
#[inline(always)]
#[must_use]
pub const fn is_deviation_pulse(pulse: &BoundaryPulse) -> bool {
    let lacuna_dev = !matches!(pulse.lacuna(), Lacuna::Interior);
    let tension_dev = pulse.tension_kind != TENSION_KIND_NONE || pulse.tension_q7 > 0;
    let flag_dev = (pulse.pulse_flags
        & (PULSE_FLAG_EXTERIOR_ALERT
            | PULSE_FLAG_POLICY_VETO
            | PULSE_FLAG_BOUND_CEILING
            | PULSE_FLAG_FAULT
            | PULSE_FLAG_CROSS_KIND_TENSION
            | PULSE_FLAG_CLOCK_DRIFT))
        != 0;
    lacuna_dev || tension_dev || flag_dev
}

/// Compact `8 B` per-space heartbeat-resistant deviation window entry (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct DeviationWindowEntry {
    window_bits: u32,
    last_seen_deviation_epoch: LogicalEpoch,
}

impl DeviationWindowEntry {
    #[inline(always)]
    const fn empty() -> Self {
        Self {
            window_bits: 0,
            last_seen_deviation_epoch: LogicalEpoch::ZERO,
        }
    }
}

/// Tier 1 L1-friendly dense per-space epoch header (`16 B`, `#[repr(C)]`, zero implicit
/// padding).
///
/// Unifies discrete space-local turn tracking (`local_epoch`, `last_seen_parent_epoch`,
/// `phase_window_bits`) with multi-observer Tier 2 warm-slot bookkeeping in `16 B` / space
/// (`64 KiB` at `4,096` spaces, `0 B` device-memory growth).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceEpochHeader {
    /// Space-local discrete turn epoch (or monotonic main observer epoch, `4 B`).
    pub local_epoch: LogicalEpoch,
    /// Parent space's `local_epoch` observed at this space's most recent active step (`4 B`).
    pub last_seen_parent_epoch: LogicalEpoch,
    /// Recent 32-parent-turn co-activity bitmask (bit 0 = latest active parent turn, `4 B`).
    pub phase_window_bits: u32,
    /// Bitmask of observer channels that have touched this space (`0..16`, `2 B`).
    pub observer_mask: u16,
    /// Bound Tier 2 warm pool slot index, or [`WARM_SLOT_NONE`] when unallocated (`2 B`).
    pub warm_slot: u16,
}

impl Default for SpaceEpochHeader {
    #[inline(always)]
    fn default() -> Self {
        Self::empty()
    }
}

impl SpaceEpochHeader {
    /// Returns an untouched dense epoch header with zero epochs, empty phase window, empty
    /// observer mask, and no warm slot.
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            local_epoch: LogicalEpoch::ZERO,
            last_seen_parent_epoch: LogicalEpoch::ZERO,
            phase_window_bits: 0,
            observer_mask: 0,
            warm_slot: WARM_SLOT_NONE,
        }
    }

    /// Returns `true` when this space has never executed a step (`local_epoch == ZERO`).
    #[inline(always)]
    #[must_use]
    pub const fn is_unstepped(self) -> bool {
        self.local_epoch.raw() == 0
    }

    /// Returns the number of distinct observer channels that have touched this space.
    #[inline(always)]
    #[must_use]
    pub const fn observer_count(self) -> u32 {
        self.observer_mask.count_ones()
    }
}

/// Tier 2 L2-friendly sparse warm pool slot (`64 B`, `#[repr(C, align(64))]`, one cache line).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmObserverSlot {
    /// Per-observer frozen logical epochs (`16 x 4 B = 64 B`).
    pub channel_epochs: [LogicalEpoch; MAX_OBSERVER_CHANNELS],
}

impl Default for WarmObserverSlot {
    #[inline(always)]
    fn default() -> Self {
        Self::zeroed()
    }
}

impl WarmObserverSlot {
    /// Returns a zeroed `64 B` warm pool slot.
    #[inline(always)]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            channel_epochs: [LogicalEpoch::ZERO; MAX_OBSERVER_CHANNELS],
        }
    }
}

/// Two-tier dense-header + sparse-warm-pool hybrid multi-observer temporal index
/// (`liminika-runtime` only).
///
/// When confined (`local_only` or `SECRET`) spaces are present, the fixed Tier 2 warm pool is
/// partitioned into disjoint `[0..public_warm_cap]` (public) and `[public_warm_cap..cap]`
/// (confined) slices with separate eviction counters so confined churn never evicts public slots.
#[derive(Debug, Clone)]
pub struct ObserverIndex {
    headers: Box<[SpaceEpochHeader]>,
    last_active_macro_epochs: Box<[LogicalEpoch]>,
    deviation_entries: Box<[DeviationWindowEntry]>,
    confined_bitmap: Box<[u64]>,
    warm_pool: Box<[WarmObserverSlot]>,
    owner_space_id: Box<[u32]>,
    public_warm_cap: usize,
    public_warm_evictions: u64,
    confined_warm_evictions: u64,
    public_deviation_epoch: LogicalEpoch,
    inclusive_deviation_epoch: LogicalEpoch,
}

impl ObserverIndex {
    /// Allocates a clean [`ObserverIndex`] for `space_count` public spaces with `warm_capacity`
    /// Tier 2 slots (clamped to `1..=MAX_WARM_POOL_CAPACITY`).
    #[must_use]
    pub fn new(space_count: usize, warm_capacity: usize) -> Self {
        Self::with_confined_spaces(space_count, warm_capacity, &[])
    }

    /// Allocates a visibility-partitioned [`ObserverIndex`] for `space_count` spaces, isolating
    /// `confined_spaces` (`local_only` / `SECRET`) into a disjoint Tier 2 warm-pool partition.
    ///
    /// Guarantees `public_warm_capacity() >= 1` even at the minimum `warm_capacity == 1` (in which
    /// case confined spaces remain on Tier 1 fail-closed fallback without touching public slots).
    #[must_use]
    pub fn with_confined_spaces(
        space_count: usize,
        warm_capacity: usize,
        confined_spaces: &[SpaceId],
    ) -> Self {
        let cap = warm_capacity.clamp(1, MAX_WARM_POOL_CAPACITY);
        let mut any_confined = false;
        for &sid in confined_spaces {
            if sid.index() < space_count {
                any_confined = true;
                break;
            }
        }
        let confined_bitmap = if any_confined {
            let words = space_count.div_ceil(64);
            let mut bits = vec![0u64; words];
            for &sid in confined_spaces {
                let idx = sid.index();
                if idx < space_count {
                    bits[idx / 64] |= 1u64 << (idx % 64);
                }
            }
            bits.into_boxed_slice()
        } else {
            Box::new([])
        };
        let public_warm_cap = compute_public_warm_cap(cap, any_confined);
        Self {
            headers: vec![SpaceEpochHeader::empty(); space_count].into_boxed_slice(),
            last_active_macro_epochs: vec![LogicalEpoch::ZERO; space_count].into_boxed_slice(),
            deviation_entries: vec![DeviationWindowEntry::empty(); space_count].into_boxed_slice(),
            confined_bitmap,
            warm_pool: vec![WarmObserverSlot::zeroed(); cap].into_boxed_slice(),
            owner_space_id: vec![OWNER_SPACE_NONE; cap].into_boxed_slice(),
            public_warm_cap,
            public_warm_evictions: 0,
            confined_warm_evictions: 0,
            public_deviation_epoch: LogicalEpoch::ZERO,
            inclusive_deviation_epoch: LogicalEpoch::ZERO,
        }
    }

    /// Allocates a visibility-partitioned [`ObserverIndex`] directly from an immutable
    /// [`TopologyGraph`], isolating every statically non-public space into the confined Tier 2
    /// partition.
    #[must_use]
    pub fn for_graph(graph: &TopologyGraph, warm_capacity: usize) -> Self {
        let space_count = graph.len();
        let confined: Vec<SpaceId> = (0..space_count)
            .filter_map(|i| {
                let id = SpaceId(i as u32);
                let node = graph.node(id)?;
                if is_space_public_eligible(
                    node.is_local_only,
                    node.transitive_tags,
                    node.transitive_restrict,
                ) {
                    None
                } else {
                    Some(id)
                }
            })
            .collect();
        Self::with_confined_spaces(space_count, warm_capacity, &confined)
    }

    /// Allocates an [`ObserverIndex`] using [`DEFAULT_WARM_POOL_CAPACITY`] (`256` slots).
    #[must_use]
    pub fn with_default_pool(space_count: usize) -> Self {
        Self::new(space_count, DEFAULT_WARM_POOL_CAPACITY)
    }

    /// Returns `true` when `space_id` is assigned to the confined (`local_only` / `SECRET`)
    /// Tier 2 warm-pool partition.
    #[inline(always)]
    #[must_use]
    pub fn is_confined_space(&self, space_id: SpaceId) -> bool {
        let idx = space_id.index();
        let word_idx = idx / 64;
        self.confined_bitmap
            .get(word_idx)
            .is_some_and(|&word| (word & (1u64 << (idx % 64))) != 0)
    }

    /// Returns total number of indexed spaces.
    #[inline(always)]
    #[must_use]
    pub fn space_count(&self) -> usize {
        self.headers.len()
    }

    /// Returns visibility-scoped Tier 2 warm pool occupancy and eviction statistics.
    ///
    /// Under [`TelemetryScope::PublicOnly`], every counter reflects strictly the isolated public
    /// warm-pool partition (`[0..public_warm_cap]`), invariant under confined churn.
    #[must_use]
    pub fn warm_pool_stats(&self, scope: TelemetryScope) -> WarmPoolViewStats {
        match scope {
            TelemetryScope::PublicOnly => WarmPoolViewStats {
                capacity: self.public_warm_cap,
                occupied: self.public_warm_occupied_count(),
                evictions: self.public_warm_evictions,
            },
            TelemetryScope::LocalInclusive => WarmPoolViewStats {
                capacity: self.warm_capacity(),
                occupied: self.warm_occupied_count(),
                evictions: self.warm_evictions(),
            },
        }
    }

    /// Returns total Tier 2 warm pool slot capacity (`1..=512`).
    #[inline(always)]
    #[must_use]
    fn warm_capacity(&self) -> usize {
        self.warm_pool.len()
    }

    /// Returns the number of currently occupied Tier 2 warm pool slots across both partitions.
    #[must_use]
    fn warm_occupied_count(&self) -> usize {
        self.owner_space_id
            .iter()
            .filter(|&&owner| owner != OWNER_SPACE_NONE)
            .count()
    }

    /// Returns the number of currently occupied Tier 2 warm pool slots in the public partition.
    #[must_use]
    fn public_warm_occupied_count(&self) -> usize {
        self.owner_space_id[..self.public_warm_cap]
            .iter()
            .filter(|&&owner| owner != OWNER_SPACE_NONE)
            .count()
    }

    /// Returns cumulative Tier 2 warm slot reuse evictions across both partitions.
    #[inline(always)]
    #[must_use]
    const fn warm_evictions(&self) -> u64 {
        self.public_warm_evictions
            .saturating_add(self.confined_warm_evictions)
    }

    /// Returns the exact resident byte footprint of Tier 1 epoch headers, parallel global
    /// macro-activity epochs, heartbeat-resistant deviation window entries (`8 B` / space),
    /// optional confined space bitmap, Tier 2 warm pool, and reverse ownership index
    /// (`119,552 B` partitioned at `4,096` spaces and `64` slots; `132,096 B` unpartitioned at
    /// `256` slots; `149,504 B` at `512` slots).
    #[must_use]
    pub fn estimated_ram_bytes(&self) -> usize {
        size_of_val(self.headers.as_ref())
            + size_of_val(self.last_active_macro_epochs.as_ref())
            + size_of_val(self.deviation_entries.as_ref())
            + size_of_val(self.confined_bitmap.as_ref())
            + size_of_val(self.warm_pool.as_ref())
            + size_of_val(self.owner_space_id.as_ref())
    }

    /// Returns the committed public-only deviation epoch (advances strictly on turns containing at
    /// least one public-eligible deviation pulse; invariant under nominal heartbeats and confined
    /// activity).
    #[inline(always)]
    #[must_use]
    pub const fn public_deviation_epoch(&self) -> LogicalEpoch {
        self.public_deviation_epoch
    }

    /// Returns the visibility-scoped committed deviation epoch (`public_deviation_epoch` under
    /// [`TelemetryScope::PublicOnly`]; inclusive deviation epoch under
    /// [`TelemetryScope::LocalInclusive`]).
    #[inline(always)]
    #[must_use]
    pub const fn deviation_epoch(&self, scope: TelemetryScope) -> LogicalEpoch {
        match scope {
            TelemetryScope::PublicOnly => self.public_deviation_epoch,
            TelemetryScope::LocalInclusive => self.inclusive_deviation_epoch,
        }
    }

    /// Records one committed turn's deviating spaces with strict visibility partitioning:
    /// - Pure nominal heartbeats (`public_deviating.is_empty() && confined_deviating.is_empty()`)
    ///   perform zero clock advances and zero bit shifts (`O(1)` no-op).
    /// - Public-eligible deviations advance `public_deviation_epoch` by `+1` and shift/set bit `0`
    ///   only on public spaces.
    /// - Confined deviations advance the inclusive deviation epoch by `+1` and shift/set bit `0`
    ///   only on statically confined spaces (`is_confined_space`), guaranteeing 0-bit
    ///   non-interference on every public space's deviation window and `public_deviation_epoch`.
    pub fn record_deviation_turn(
        &mut self,
        public_deviating: &[SpaceId],
        confined_deviating: &[SpaceId],
    ) {
        if public_deviating.is_empty() && confined_deviating.is_empty() {
            return;
        }
        if !public_deviating.is_empty() {
            self.public_deviation_epoch = self.public_deviation_epoch.next();
            let pub_ep = self.public_deviation_epoch;
            for &sid in public_deviating {
                if !self.is_confined_space(sid) {
                    record_deviation_entry(&mut self.deviation_entries, sid, pub_ep);
                }
            }
        }
        self.inclusive_deviation_epoch = self.inclusive_deviation_epoch.next();
        let loc_ep = self.inclusive_deviation_epoch;
        for &sid in confined_deviating {
            if self.is_confined_space(sid) {
                record_deviation_entry(&mut self.deviation_entries, sid, loc_ep);
            }
        }
    }

    /// Computes the live heartbeat-resistant 32-deviation-turn window of `space_id` under `scope`
    /// without mutating dormant entries (`O(1)` lazy shift).
    ///
    /// Under [`TelemetryScope::PublicOnly`], statically confined spaces always return `0` and
    /// public spaces shift strictly against [`Self::public_deviation_epoch`].
    #[inline(always)]
    #[must_use]
    pub fn effective_deviation_window(&self, space_id: SpaceId, scope: TelemetryScope) -> u32 {
        let confined = self.is_confined_space(space_id);
        if scope == TelemetryScope::PublicOnly && confined {
            return 0;
        }
        let Some(&entry) = self.deviation_entries.get(space_id.index()) else {
            return 0;
        };
        if entry.window_bits == 0 || entry.last_seen_deviation_epoch == LogicalEpoch::ZERO {
            return 0;
        }
        let ref_epoch = if confined {
            self.inclusive_deviation_epoch
        } else {
            self.public_deviation_epoch
        };
        let delta = ref_epoch.elapsed_since(entry.last_seen_deviation_epoch);
        if delta >= DEVIATION_WINDOW_BITS {
            0
        } else {
            entry.window_bits << delta
        }
    }

    /// Pure-integer two-axis deviation co-activity between `a` and `b` under `scope`, returning
    /// `(popcnt(A & B), popcnt(A | B))` without mutating any entries.
    #[inline(always)]
    #[must_use]
    pub fn deviation_coactivity(
        &self,
        a: SpaceId,
        b: SpaceId,
        scope: TelemetryScope,
    ) -> (u32, u32) {
        let wa = self.effective_deviation_window(a, scope);
        let wb = self.effective_deviation_window(b, scope);
        ((wa & wb).count_ones(), (wa | wb).count_ones())
    }

    /// Borrows the Tier 1 dense epoch header for `space_id` when authorized by `scope` (`None`
    /// for confined spaces under [`TelemetryScope::PublicOnly`]).
    #[inline(always)]
    #[must_use]
    pub fn header(&self, space_id: SpaceId, scope: TelemetryScope) -> Option<&SpaceEpochHeader> {
        if scope == TelemetryScope::PublicOnly && self.is_confined_space(space_id) {
            return None;
        }
        self.headers.get(space_id.index())
    }

    /// Returns the space-local discrete cut-turn epoch for `space_id` under `scope`
    /// (`LogicalEpoch::ZERO` if cold, hidden by `scope`, or out of range).
    #[inline(always)]
    #[must_use]
    pub fn local_epoch(&self, space_id: SpaceId, scope: TelemetryScope) -> LogicalEpoch {
        self.header(space_id, scope)
            .map_or(LogicalEpoch::ZERO, |h| h.local_epoch)
    }

    /// Returns the global macro-turn epoch at which `space_id` was last active under `scope`
    /// (`LogicalEpoch::ZERO` if never active, hidden by `scope`, or out of range).
    #[inline(always)]
    #[must_use]
    pub fn last_active_macro_epoch(
        &self,
        space_id: SpaceId,
        scope: TelemetryScope,
    ) -> LogicalEpoch {
        if scope == TelemetryScope::PublicOnly && self.is_confined_space(space_id) {
            return LogicalEpoch::ZERO;
        }
        self.last_active_macro_epochs
            .get(space_id.index())
            .copied()
            .unwrap_or(LogicalEpoch::ZERO)
    }

    /// Monotonically records global macro-turn activity on `space_id` (`O(1)`).
    ///
    /// Returns `false` if `space_id` is out of range.
    #[inline(always)]
    pub fn record_macro_activity(&mut self, space_id: SpaceId, macro_epoch: LogicalEpoch) -> bool {
        let Some(slot) = self.last_active_macro_epochs.get_mut(space_id.index()) else {
            return false;
        };
        *slot = max_epoch(*slot, macro_epoch);
        true
    }

    /// Previews the parent-epoch delta for `space_id` without mutating state.
    ///
    /// Returns `0` for depth-0 roots (`parent_epoch == None`), out-of-range spaces, or unstepped
    /// spaces (`local_epoch == LogicalEpoch::ZERO`) to suppress false `ClockDrift` on first step.
    #[inline(always)]
    #[must_use]
    pub fn parent_delta_preview(
        &self,
        space_id: SpaceId,
        parent_epoch: Option<LogicalEpoch>,
    ) -> u32 {
        let Some(pe) = parent_epoch else {
            return 0;
        };
        let Some(h) = self.headers.get(space_id.index()) else {
            return 0;
        };
        if h.is_unstepped() {
            0
        } else {
            pe.elapsed_since(h.last_seen_parent_epoch)
        }
    }

    /// Records one discrete step turn on `space_id` under flagless-freeze semantics, updating
    /// `local_epoch` (`+1`), `last_seen_parent_epoch`, and the 32-parent-turn `phase_window_bits`
    /// in `O(1)`, and returns the elapsed parent-epoch delta (`0` for roots and unstepped spaces).
    ///
    /// - Depth-0 root (`parent_epoch == None`): increments `local_epoch` by `1`, shifts
    ///   `phase_window_bits` left by `1` with bit `0` set, and returns `0`.
    /// - Child space (`Some(pe)`), unstepped (`local_epoch == LogicalEpoch::ZERO`): initializes
    ///   `last_seen_parent_epoch = pe`, `phase_window_bits = 1`, `local_epoch = 1`, and returns `0`.
    /// - Child space (`Some(pe)`), subsequent steps: computes `delta = pe.elapsed_since(last_seen)`,
    ///   updates `phase_window_bits = if delta >= 32 { 1 } else { (bits << delta) | 1 }`, advances
    ///   `last_seen_parent_epoch = max(last_seen, pe)` and `local_epoch += 1`, and returns `delta`.
    pub fn record_step(&mut self, space_id: SpaceId, parent_epoch: Option<LogicalEpoch>) -> u32 {
        let Some(h) = self.headers.get_mut(space_id.index()) else {
            return 0;
        };
        let Some(pe) = parent_epoch else {
            h.local_epoch = h.local_epoch.next();
            h.phase_window_bits = (h.phase_window_bits << 1) | 1;
            return 0;
        };
        if h.is_unstepped() {
            h.local_epoch = h.local_epoch.next();
            h.last_seen_parent_epoch = pe;
            h.phase_window_bits = 1;
            return 0;
        }
        let delta = pe.elapsed_since(h.last_seen_parent_epoch);
        h.phase_window_bits = if delta >= PHASE_WINDOW_BITS {
            1
        } else {
            (h.phase_window_bits << delta) | 1
        };
        h.last_seen_parent_epoch = max_epoch(h.last_seen_parent_epoch, pe);
        h.local_epoch = h.local_epoch.next();
        delta
    }

    /// Computes the live 32-parent-turn activity phase window of `space_id` at `parent_epoch`
    /// under `scope` without mutating dormant headers (`O(1)` lazy shift).
    ///
    /// Returns `0` for confined spaces under [`TelemetryScope::PublicOnly`], unstepped spaces,
    /// out-of-range spaces, or spaces silent for `>= 32` parent turns.
    #[inline(always)]
    #[must_use]
    pub fn effective_phase_window(
        &self,
        space_id: SpaceId,
        parent_epoch: LogicalEpoch,
        scope: TelemetryScope,
    ) -> u32 {
        let Some(h) = self.header(space_id, scope) else {
            return 0;
        };
        if h.is_unstepped() || h.phase_window_bits == 0 {
            return 0;
        }
        let delta = parent_epoch.elapsed_since(h.last_seen_parent_epoch);
        if delta >= PHASE_WINDOW_BITS {
            0
        } else {
            h.phase_window_bits << delta
        }
    }

    /// Pure-integer two-axis phase co-activity between sibling spaces `a` and `b` at
    /// `parent_epoch` under `scope`, returning `(popcnt(A & B), popcnt(A | B))` without mutating
    /// either header.
    #[inline(always)]
    #[must_use]
    pub fn phase_coactivity(
        &self,
        a: SpaceId,
        b: SpaceId,
        parent_epoch: LogicalEpoch,
        scope: TelemetryScope,
    ) -> (u32, u32) {
        let wa = self.effective_phase_window(a, parent_epoch, scope);
        let wb = self.effective_phase_window(b, parent_epoch, scope);
        ((wa & wb).count_ones(), (wa | wb).count_ones())
    }

    /// Restores persisted `.lmnkl` epoch header members into Tier 1 without clobbering
    /// observer-channel bookkeeping. Returns `false` if `space_id` is out of range.
    pub fn restore_epoch_header(
        &mut self,
        space_id: SpaceId,
        local_epoch: LogicalEpoch,
        last_seen_parent_epoch: LogicalEpoch,
        phase_window_bits: u32,
    ) -> bool {
        let Some(h) = self.headers.get_mut(space_id.index()) else {
            return false;
        };
        h.local_epoch = local_epoch;
        h.last_seen_parent_epoch = last_seen_parent_epoch;
        h.phase_window_bits = phase_window_bits;
        true
    }

    /// Restores both the Tier 1 epoch header and the parallel global macro-activity epoch of
    /// `space_id` verbatim when rolling back a partially executed domain turn.
    pub(crate) fn restore_exact(
        &mut self,
        space_id: SpaceId,
        header: SpaceEpochHeader,
        last_active_macro_epoch: LogicalEpoch,
    ) {
        let idx = space_id.index();
        if let Some(h) = self.headers.get_mut(idx) {
            *h = header;
        }
        if let Some(slot) = self.last_active_macro_epochs.get_mut(idx) {
            *slot = last_active_macro_epoch;
        }
    }

    /// Zero-scrubs Tier 1 header, macro-activity timestamp, and any Tier 2 warm observer slot
    /// owned by `space_id` without perturbing any other space or cross-zone warm partition.
    pub(crate) fn clear_space(&mut self, space_id: SpaceId) {
        let idx = space_id.index();
        let Some(prev) = self.headers.get(idx).copied() else {
            return;
        };
        if let Some(slot_idx) = self.verified_warm_slot_index(space_id, prev) {
            self.warm_pool[slot_idx] = WarmObserverSlot::zeroed();
            self.owner_space_id[slot_idx] = OWNER_SPACE_NONE;
        }
        self.headers[idx] = SpaceEpochHeader::empty();
        if let Some(m) = self.last_active_macro_epochs.get_mut(idx) {
            *m = LogicalEpoch::ZERO;
        }
    }

    /// Records an observation of `space_id` by `channel` at clockless logical `epoch`.
    ///
    /// - Single-observer spaces stay strictly in Tier 1 (`0` Tier 2 slots consumed).
    /// - When a second distinct observer channel first touches a single-observer space, the prior
    ///   observer's frozen `local_epoch` is transferred losslessly into Tier 2 before writing
    ///   the new channel's `epoch`.
    /// - Monotonicity is preserved: recording an older epoch never moves stored timestamps backward.
    ///
    /// Returns `false` if `space_id` is out of range.
    pub fn record_observation(
        &mut self,
        space_id: SpaceId,
        channel: ObserverChannel,
        epoch: LogicalEpoch,
    ) -> bool {
        let idx = space_id.index();
        if idx >= self.headers.len() {
            return false;
        }

        let prev_header = self.headers[idx];
        let bit = channel.bit();
        let next_mask = prev_header.observer_mask | bit;
        let next_main = max_epoch(prev_header.local_epoch, epoch);
        self.last_active_macro_epochs[idx] = max_epoch(self.last_active_macro_epochs[idx], epoch);

        // Fast path: single observer (<= 1 distinct channel) never consumes a Tier 2 warm slot.
        if next_mask.count_ones() <= 1 {
            self.headers[idx].local_epoch = next_main;
            self.headers[idx].observer_mask = next_mask;
            return true;
        }

        // Multi-observer path: reuse owned Tier 2 slot or promote into the space's authorized
        // visibility partition. When a confined space has zero Tier 2 partition capacity (e.g.,
        // `warm_capacity == 1`), stay fail-closed in Tier 1 without touching public slots.
        let slot_idx = if let Some(owned) = self.verified_warm_slot_index(space_id, prev_header) {
            owned
        } else if let Some(claimed) = self.claim_warm_slot(space_id) {
            let mut fresh_slot = WarmObserverSlot::zeroed();
            // Transfer frozen Tier 1 epoch(s) into Tier 2 for previously recorded channels.
            let mut prior_bits = prev_header.observer_mask;
            while prior_bits != 0 {
                let ch = prior_bits.trailing_zeros() as usize;
                prior_bits &= prior_bits - 1;
                fresh_slot.channel_epochs[ch] = prev_header.local_epoch;
            }
            self.warm_pool[claimed] = fresh_slot;
            self.owner_space_id[claimed] = space_id.0;
            claimed
        } else {
            self.headers[idx].local_epoch = next_main;
            self.headers[idx].observer_mask = next_mask;
            self.headers[idx].warm_slot = WARM_SLOT_NONE;
            return true;
        };

        let ch_idx = channel.index();
        self.warm_pool[slot_idx].channel_epochs[ch_idx] =
            max_epoch(self.warm_pool[slot_idx].channel_epochs[ch_idx], epoch);
        self.headers[idx].local_epoch = next_main;
        self.headers[idx].observer_mask = next_mask;
        self.headers[idx].warm_slot = slot_idx as u16;
        true
    }

    /// Queries the last logical epoch at which `channel` observed `space_id` under `scope`.
    ///
    /// Returns `None` if `space_id` is hidden by `scope`, out of range, or `channel` has never
    /// observed `space_id`. Whenever a Tier 2 slot is unbound or reassigned
    /// (`owner_space_id[slot] != space_id.0`), fails closed in one branch to Tier 1 `local_epoch`
    /// (monotonic, zero aliasing).
    #[inline]
    #[must_use]
    pub fn channel_epoch(
        &self,
        space_id: SpaceId,
        channel: ObserverChannel,
        scope: TelemetryScope,
    ) -> Option<LogicalEpoch> {
        let header = *self.header(space_id, scope)?;
        if (header.observer_mask & channel.bit()) == 0 {
            return None;
        }
        if let Some(slot_idx) = self.verified_warm_slot_index(space_id, header) {
            Some(self.warm_pool[slot_idx].channel_epochs[channel.index()])
        } else {
            // Single-observer fast path or evicted Tier 2 slot: fail-closed to Tier 1 header.
            Some(header.local_epoch)
        }
    }

    /// Vertical (intra-observer) elapsed logical epochs `Delta t_{i,o}` since `channel` last
    /// observed `space_id` under `scope` (`None` if hidden or never observed).
    #[inline]
    #[must_use]
    pub fn vertical_elapsed(
        &self,
        space_id: SpaceId,
        channel: ObserverChannel,
        now: LogicalEpoch,
        scope: TelemetryScope,
    ) -> Option<u32> {
        self.channel_epoch(space_id, channel, scope)
            .map(|last| now.elapsed_since(last))
    }

    /// Space-level global idle distance `Delta t_i = now - last_active_macro_epoch` (`O(1)`),
    /// directly reusable by single-broker eviction ordering without conflating per-space local
    /// step counters with global macro turn epochs.
    #[inline]
    #[must_use]
    pub fn main_elapsed(&self, space_id: SpaceId, now: LogicalEpoch) -> u32 {
        self.last_active_macro_epochs
            .get(space_id.index())
            .map_or(now.raw(), |&last| now.elapsed_since(last))
    }

    /// Cross-observer temporal gap `|t_{i,o1} - t_{i,o2}|` between two distinct observers on
    /// `space_id` under `scope` (`None` if hidden or either channel has not observed `space_id`).
    #[inline]
    #[must_use]
    pub fn cross_observer_epoch_gap(
        &self,
        space_id: SpaceId,
        ch_a: ObserverChannel,
        ch_b: ObserverChannel,
        scope: TelemetryScope,
    ) -> Option<u32> {
        let ta = self.channel_epoch(space_id, ch_a, scope)?;
        let tb = self.channel_epoch(space_id, ch_b, scope)?;
        Some(ta.abs_diff(tb))
    }

    /// Returns `true` when both `ch_a` and `ch_b` have observed `space_id` within
    /// `max_gap_epochs` logical turns of one another under `scope`.
    #[inline]
    #[must_use]
    pub fn has_cross_observer_overlap(
        &self,
        space_id: SpaceId,
        ch_a: ObserverChannel,
        ch_b: ObserverChannel,
        max_gap_epochs: u32,
        scope: TelemetryScope,
    ) -> bool {
        self.cross_observer_epoch_gap(space_id, ch_a, ch_b, scope)
            .is_some_and(|gap| gap <= max_gap_epochs)
    }

    #[inline(always)]
    fn partition_range(&self, space_id: SpaceId) -> (usize, usize, bool) {
        let confined = self.is_confined_space(space_id);
        if confined {
            (self.public_warm_cap, self.warm_pool.len(), true)
        } else {
            (0, self.public_warm_cap, false)
        }
    }

    #[inline(always)]
    fn verified_warm_slot_index(
        &self,
        space_id: SpaceId,
        header: SpaceEpochHeader,
    ) -> Option<usize> {
        if header.warm_slot == WARM_SLOT_NONE {
            return None;
        }
        let slot_idx = usize::from(header.warm_slot);
        let (start, end, _) = self.partition_range(space_id);
        if slot_idx >= start && slot_idx < end && self.owner_space_id[slot_idx] == space_id.0 {
            Some(slot_idx)
        } else {
            None
        }
    }

    /// Claims a free Tier 2 slot or deterministically evicts the stalest (lowest
    /// `last_active_macro_epoch`) warm slot strictly inside `incoming`'s visibility partition.
    /// Returns `None` when `incoming` is confined and `confined_warm_capacity() == 0`.
    fn claim_warm_slot(&mut self, incoming: SpaceId) -> Option<usize> {
        let (start, end, is_confined) = self.partition_range(incoming);
        if start >= end {
            return None;
        }
        if let Some(rel_free) = self.owner_space_id[start..end]
            .iter()
            .position(|&owner| owner == OWNER_SPACE_NONE)
        {
            return Some(start + rel_free);
        }

        let mut victim_slot = start;
        let mut oldest_epoch = LogicalEpoch::MAX;
        for (rel_idx, &owner_raw) in self.owner_space_id[start..end].iter().enumerate() {
            let slot_idx = start + rel_idx;
            if owner_raw == incoming.0 {
                return Some(slot_idx);
            }
            let owner_epoch = self
                .last_active_macro_epochs
                .get(owner_raw as usize)
                .copied()
                .unwrap_or(LogicalEpoch::ZERO);
            if owner_epoch < oldest_epoch {
                oldest_epoch = owner_epoch;
                victim_slot = slot_idx;
            }
        }
        if is_confined {
            self.confined_warm_evictions = self.confined_warm_evictions.saturating_add(1);
        } else {
            self.public_warm_evictions = self.public_warm_evictions.saturating_add(1);
        }
        Some(victim_slot)
    }
}

#[inline(always)]
const fn compute_public_warm_cap(total_cap: usize, has_confined: bool) -> usize {
    if !has_confined || total_cap <= 1 {
        return total_cap;
    }
    let quarter = total_cap / 4;
    let confined = if quarter == 0 { 1 } else { quarter };
    total_cap - confined
}

#[inline(always)]
fn record_deviation_entry(
    entries: &mut [DeviationWindowEntry],
    space_id: SpaceId,
    dev_epoch: LogicalEpoch,
) {
    let Some(entry) = entries.get_mut(space_id.index()) else {
        return;
    };
    if entry.last_seen_deviation_epoch == LogicalEpoch::ZERO {
        entry.window_bits = 1;
        entry.last_seen_deviation_epoch = dev_epoch;
        return;
    }
    let delta = dev_epoch.elapsed_since(entry.last_seen_deviation_epoch);
    entry.window_bits = if delta >= DEVIATION_WINDOW_BITS {
        1
    } else {
        (entry.window_bits << delta) | 1
    };
    entry.last_seen_deviation_epoch = max_epoch(entry.last_seen_deviation_epoch, dev_epoch);
}

#[inline(always)]
const fn max_epoch(a: LogicalEpoch, b: LogicalEpoch) -> LogicalEpoch {
    if a.raw() >= b.raw() { a } else { b }
}

const _: () = {
    assert!(size_of::<SpaceEpochHeader>() == 16);
    assert!(align_of::<SpaceEpochHeader>() == 4);
    assert!(size_of::<DeviationWindowEntry>() == 8);
    assert!(align_of::<DeviationWindowEntry>() == 4);
    assert!(size_of::<WarmObserverSlot>() == 64);
    assert!(align_of::<WarmObserverSlot>() == 64);
};

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_kernel::{
        ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
        LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec,
        ResidualPolicy, SpaceTopology, step_kernel,
    };
    use liminika_liminal::{
        LACUNA_CODE_EXTERIOR, POLICY_TAG_UNTRUSTED_IN, PolicyTag, PortObservation, Q7_MAX,
        RESTRICT_PINNED, ScopeFrame, ScopeMasks,
    };

    #[test]
    fn memory_footprint_matches_tier1_epoch_header_budget_at_4096_spaces() {
        let idx_256 = ObserverIndex::new(4_096, 256);
        assert_eq!(
            idx_256.estimated_ram_bytes(),
            4_096 * 16 + 4_096 * 4 + 4_096 * 8 + 256 * 64 + 256 * 4
        );
        assert_eq!(idx_256.estimated_ram_bytes(), 132_096);

        let idx_512 = ObserverIndex::new(4_096, 512);
        assert_eq!(
            idx_512.estimated_ram_bytes(),
            4_096 * 16 + 4_096 * 4 + 4_096 * 8 + 512 * 64 + 512 * 4
        );
        assert_eq!(idx_512.estimated_ram_bytes(), 149_504);
    }

    #[test]
    fn main_elapsed_uses_global_macro_activity_not_local_step_count() {
        let mut idx = ObserverIndex::new(4, 4);
        let old_busy = SpaceId(0);
        let fresh_new = SpaceId(1);
        for _ in 0..100 {
            let _ = idx.record_step(old_busy, None);
        }
        assert!(idx.record_macro_activity(old_busy, LogicalEpoch::new(100)));

        let _ = idx.record_step(fresh_new, None);
        assert!(idx.record_macro_activity(fresh_new, LogicalEpoch::new(200)));

        let now = LogicalEpoch::new(200);
        assert_eq!(
            idx.local_epoch(old_busy, TelemetryScope::LocalInclusive),
            LogicalEpoch::new(100)
        );
        assert_eq!(
            idx.local_epoch(fresh_new, TelemetryScope::LocalInclusive),
            LogicalEpoch::new(1)
        );
        assert_eq!(idx.main_elapsed(old_busy, now), 100);
        assert_eq!(idx.main_elapsed(fresh_new, now), 0);
    }

    #[test]
    fn single_observer_skips_tier2_and_second_observer_inherits_frozen_epoch() {
        let mut idx = ObserverIndex::new(64, 4);
        let ch0 = ObserverChannel::new(0).unwrap();
        let ch3 = ObserverChannel::new(3).unwrap();
        let ch7 = ObserverChannel::new(7).unwrap();
        assert!(ObserverChannel::new(16).is_none());

        let s = SpaceId(5);
        assert!(idx.record_observation(s, ch0, LogicalEpoch::new(10)));
        assert!(idx.record_observation(s, ch0, LogicalEpoch::new(25)));
        // Single observer must not consume any Tier 2 slot.
        assert_eq!(idx.warm_occupied_count(), 0);
        assert_eq!(
            idx.header(s, TelemetryScope::LocalInclusive)
                .unwrap()
                .warm_slot,
            WARM_SLOT_NONE
        );
        assert_eq!(
            idx.channel_epoch(s, ch0, TelemetryScope::LocalInclusive),
            Some(LogicalEpoch::new(25))
        );
        assert_eq!(
            idx.channel_epoch(s, ch3, TelemetryScope::LocalInclusive),
            None
        );

        // Second observer arrives at epoch 40 -> promotes to Tier 2 preserving ch0 = 25.
        assert!(idx.record_observation(s, ch3, LogicalEpoch::new(40)));
        assert_eq!(idx.warm_occupied_count(), 1);
        assert_eq!(
            idx.channel_epoch(s, ch0, TelemetryScope::LocalInclusive),
            Some(LogicalEpoch::new(25))
        );
        assert_eq!(
            idx.channel_epoch(s, ch3, TelemetryScope::LocalInclusive),
            Some(LogicalEpoch::new(40))
        );
        assert_eq!(
            idx.header(s, TelemetryScope::LocalInclusive)
                .unwrap()
                .local_epoch,
            LogicalEpoch::new(40)
        );

        // Vertical elapsed and cross-observer epoch gap queries are exact.
        assert_eq!(
            idx.vertical_elapsed(
                s,
                ch0,
                LogicalEpoch::new(50),
                TelemetryScope::LocalInclusive
            ),
            Some(25)
        );
        assert_eq!(
            idx.vertical_elapsed(
                s,
                ch3,
                LogicalEpoch::new(50),
                TelemetryScope::LocalInclusive
            ),
            Some(10)
        );
        assert_eq!(
            idx.cross_observer_epoch_gap(s, ch0, ch3, TelemetryScope::LocalInclusive),
            Some(15)
        );
        assert!(idx.has_cross_observer_overlap(s, ch0, ch3, 15, TelemetryScope::LocalInclusive));
        assert!(!idx.has_cross_observer_overlap(s, ch0, ch3, 14, TelemetryScope::LocalInclusive));
        assert_eq!(
            idx.cross_observer_epoch_gap(s, ch0, ch7, TelemetryScope::LocalInclusive),
            None
        );
    }

    #[test]
    fn warm_slot_eviction_fails_closed_via_owner_verification_without_aliasing() {
        // Pool capacity = 2; promote 3 spaces so space 0's warm slot is evicted and reused by space 2.
        let mut idx = ObserverIndex::new(8, 2);
        let ch0 = ObserverChannel::new(0).unwrap();
        let ch1 = ObserverChannel::new(1).unwrap();

        let s0 = SpaceId(0);
        let s1 = SpaceId(1);
        let s2 = SpaceId(2);

        idx.record_observation(s0, ch0, LogicalEpoch::new(10));
        idx.record_observation(s0, ch1, LogicalEpoch::new(20)); // s0 claims warm slot 0, main=20

        idx.record_observation(s1, ch0, LogicalEpoch::new(30));
        idx.record_observation(s1, ch1, LogicalEpoch::new(40)); // s1 claims warm slot 1, main=40

        // s2 evicts s0 (oldest main_epoch = 20) and overwrites warm slot 0 with epochs 900/950.
        idx.record_observation(s2, ch0, LogicalEpoch::new(900));
        idx.record_observation(s2, ch1, LogicalEpoch::new(950));
        assert_eq!(idx.warm_evictions(), 1);

        // s0 still holds stale warm_slot = 0 in Tier 1, yet read-time owner check catches reuse
        // and fails closed to s0's own Tier 1 local_epoch (20), never aliasing s2's 900/950.
        assert_eq!(
            idx.channel_epoch(s0, ch0, TelemetryScope::LocalInclusive),
            Some(LogicalEpoch::new(20))
        );
        assert_eq!(
            idx.channel_epoch(s0, ch1, TelemetryScope::LocalInclusive),
            Some(LogicalEpoch::new(20))
        );
        assert_eq!(
            idx.channel_epoch(s2, ch0, TelemetryScope::LocalInclusive),
            Some(LogicalEpoch::new(900))
        );
        assert_eq!(
            idx.channel_epoch(s2, ch1, TelemetryScope::LocalInclusive),
            Some(LogicalEpoch::new(950))
        );

        // Monotonic fallback invariant: vertical_elapsed stays finite and bounded by main_elapsed.
        let now = LogicalEpoch::new(1_000);
        assert_eq!(
            idx.vertical_elapsed(s0, ch0, now, TelemetryScope::LocalInclusive),
            Some(980)
        );
        assert_eq!(idx.main_elapsed(s0, now), 980);
    }

    #[test]
    fn observer_overlap_never_interferes_with_clearance_or_pinned_restrictions() {
        let mut idx = ObserverIndex::new(4, 2);
        let ch0 = ObserverChannel::new(0).unwrap();
        let ch1 = ObserverChannel::new(1).unwrap();
        let s = SpaceId(0);
        idx.record_observation(s, ch0, LogicalEpoch::new(100));
        idx.record_observation(s, ch1, LogicalEpoch::new(100));
        assert!(idx.has_cross_observer_overlap(s, ch0, ch1, 0, TelemetryScope::LocalInclusive));

        // Even with exact 0-epoch residual, an UNTRUSTED_IN junction still cannot mint Commit.
        let mut topo = SpaceTopology::empty();
        topo.port_count = 2;
        topo.lane_count = 1;
        topo.ports[0] = PortSpec::new(PolicyTag::NONE, RESTRICT_PINNED, PORT_ROLE_ANCHOR);
        topo.ports[1] = PortSpec::new(PolicyTag::new(POLICY_TAG_UNTRUSTED_IN), 0, 0);
        topo.lanes[0] = LaneSpec::new(0b11, 0b10, 64, LANE_FLAG_BYPASS_OK);
        topo.recompute_masks();
        let policy = KernelPolicy {
            bound_spec: PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
            residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
            contact_lens: ContactLens::open(0x1122_3344, 0),
            junction_policy: JunctionPolicy::with_egress_triad(),
            step_budget_limit: 8,
        };
        let mut state = KernelState::new(0, 0);
        let mut input = KernelInput::empty();
        input.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b11,
            read: 0b11,
            write: 0,
        });
        input.observations[0] = PortObservation {
            locality_sig: 0x1122_3344,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            conflict_q7: 64,
            confidence_q7: Q7_MAX,
            ..PortObservation::unobserved()
        };
        input.observations[1] = PortObservation {
            locality_sig: 0x1122_3344,
            lacuna_code: LACUNA_CODE_EXTERIOR,
            conflict_q7: 64,
            confidence_q7: Q7_MAX,
            ..PortObservation::unobserved()
        };
        let mut dec = step_kernel(&topo, &policy, &mut state, &input);
        assert!(dec.take_action_clearance().is_some());
        assert!(dec.take_commit_clearance().is_none());
    }
}
