// name: crates/host/src/observer_index.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic two-tier hybrid multi-observer and worldline temporal index ([`ObserverIndex`]).
//!
//! Tracks per-space discrete cut-turn worldlines, 32-parent-turn phase windows, and observation
//! epochs across up to `16` independent observer channels without enlarging `Lv.0`–`Lv.2`
//! fixed-size wire units or introducing tuning parameters:
//! - **Tier 1 (L1-friendly dense worldline header, `16 B` / space)**: `local_epoch: LogicalEpoch`
//!   (`4 B`), `last_seen_parent_epoch: LogicalEpoch` (`4 B`), `phase_window_bits: u32` (`4 B`),
//!   `observer_mask: u16` (`2 B`), and `warm_slot: u16` (`2 B`). At `4,096` spaces this occupies
//!   exactly `64 KiB` (`0 B` VRAM delta).
//! - **Tier 2 (L2-friendly sparse warm pool, `256..=512` slots x `64 B` cache lines)**: holds
//!   per-channel `[LogicalEpoch; 16]` frozen epochs (`16–32 KiB`) paired with a reverse
//!   `owner_space_id: Box<[u32]>` table (`1–2 KiB`).
//! - **Flagless freeze**: unstepped spaces incur zero background mutation; `effective_phase_window`
//!   computes lazy non-mutating phase shifts in `O(1)`, and `local_epoch == LogicalEpoch::ZERO`
//!   distinguishes cold birth from post-birth silence.
//! - **Single-observer zero-overhead fast path**: spaces touched by at most one observer channel
//!   consume zero Tier 2 warm slots. When a second distinct channel arrives, the first channel's
//!   frozen `local_epoch` is promoted losslessly into the newly claimed Tier 2 slot.
//! - **Read-time ownership verification**: every Tier 2 lookup verifies
//!   `owner_space_id[slot] == space_id` as the sole source of truth and falls back fail-closed in
//!   one branch to Tier 1 `local_epoch` on reuse/eviction (zero aliasing, monotonic).
//! - **Zero privilege interference**: strictly read-only temporal metadata; never interacts with
//!   `Clearance<Commit>`, `PolicyTag`, or `RESTRICT_PINNED`.

use std::mem::{align_of, size_of};

use liminika_liminal::LogicalEpoch;

use crate::atlas::SpaceId;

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

/// Tier 1 L1-friendly dense per-space worldline header (`16 B`, `#[repr(C)]`, zero implicit
/// padding).
///
/// Unifies discrete space-local cut-turn tracking (`local_epoch`, `last_seen_parent_epoch`,
/// `phase_window_bits`) with multi-observer Tier 2 warm-slot bookkeeping in `16 B` / space
/// (`64 KiB` at `4,096` spaces, `0 B` VRAM growth).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceWorldlineHeader {
    /// Space-local discrete cut-turn epoch (or monotonic main observer epoch, `4 B`).
    pub local_epoch: LogicalEpoch,
    /// Parent space's `local_epoch` observed at this space's most recent active cut (`4 B`).
    pub last_seen_parent_epoch: LogicalEpoch,
    /// Recent 32-parent-turn co-activity bitmask (bit 0 = latest active parent turn, `4 B`).
    pub phase_window_bits: u32,
    /// Bitmask of observer channels that have touched this space (`0..16`, `2 B`).
    pub observer_mask: u16,
    /// Bound Tier 2 warm pool slot index, or [`WARM_SLOT_NONE`] when unallocated (`2 B`).
    pub warm_slot: u16,
}

/// Compatibility alias for [`SpaceWorldlineHeader`].
pub type SpaceObserverHeader = SpaceWorldlineHeader;

impl Default for SpaceWorldlineHeader {
    #[inline(always)]
    fn default() -> Self {
        Self::empty()
    }
}

impl SpaceWorldlineHeader {
    /// Returns an untouched dense worldline header with zero epochs, empty phase window, empty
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

    /// Returns `true` when this space has never executed a cut turn (`local_epoch == ZERO`).
    #[inline(always)]
    #[must_use]
    pub const fn is_cold_birth(self) -> bool {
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

/// Two-tier B x C hybrid multi-observer temporal index (`liminika-host` only).
#[derive(Debug, Clone)]
pub struct ObserverIndex {
    headers: Box<[SpaceWorldlineHeader]>,
    last_active_macro_epochs: Box<[LogicalEpoch]>,
    warm_pool: Box<[WarmObserverSlot]>,
    owner_space_id: Box<[u32]>,
    warm_evictions: u64,
}

impl ObserverIndex {
    /// Allocates a clean [`ObserverIndex`] for `space_count` spaces with `warm_capacity` Tier 2
    /// slots (clamped to `1..=MAX_WARM_POOL_CAPACITY`).
    #[must_use]
    pub fn new(space_count: usize, warm_capacity: usize) -> Self {
        let cap = warm_capacity.clamp(1, MAX_WARM_POOL_CAPACITY);
        Self {
            headers: vec![SpaceWorldlineHeader::empty(); space_count].into_boxed_slice(),
            last_active_macro_epochs: vec![LogicalEpoch::ZERO; space_count].into_boxed_slice(),
            warm_pool: vec![WarmObserverSlot::zeroed(); cap].into_boxed_slice(),
            owner_space_id: vec![OWNER_SPACE_NONE; cap].into_boxed_slice(),
            warm_evictions: 0,
        }
    }

    /// Allocates an [`ObserverIndex`] using [`DEFAULT_WARM_POOL_CAPACITY`] (`256` slots).
    #[must_use]
    pub fn with_default_pool(space_count: usize) -> Self {
        Self::new(space_count, DEFAULT_WARM_POOL_CAPACITY)
    }

    /// Returns total number of indexed spaces.
    #[inline(always)]
    #[must_use]
    pub fn space_count(&self) -> usize {
        self.headers.len()
    }

    /// Returns total Tier 2 warm pool slot capacity (`1..=512`).
    #[inline(always)]
    #[must_use]
    pub fn warm_capacity(&self) -> usize {
        self.warm_pool.len()
    }

    /// Returns the number of currently occupied Tier 2 warm pool slots.
    #[must_use]
    pub fn warm_occupied_count(&self) -> usize {
        self.owner_space_id
            .iter()
            .filter(|&&owner| owner != OWNER_SPACE_NONE)
            .count()
    }

    /// Returns cumulative Tier 2 warm slot reuse evictions.
    #[inline(always)]
    #[must_use]
    pub const fn warm_evictions(&self) -> u64 {
        self.warm_evictions
    }

    /// Returns the exact resident byte footprint of Tier 1 worldline headers, parallel global
    /// macro-activity epochs, Tier 2 warm pool, and reverse ownership index (`99,328 B` at
    /// `4,096` spaces / `256` slots; `116,736 B` at `512` slots).
    #[must_use]
    pub fn estimated_ram_bytes(&self) -> usize {
        size_of_val(self.headers.as_ref())
            + size_of_val(self.last_active_macro_epochs.as_ref())
            + size_of_val(self.warm_pool.as_ref())
            + size_of_val(self.owner_space_id.as_ref())
    }

    /// Borrows the Tier 1 dense worldline header for `space_id`.
    #[inline(always)]
    #[must_use]
    pub fn header(&self, space_id: SpaceId) -> Option<&SpaceWorldlineHeader> {
        self.headers.get(space_id.index())
    }

    /// Returns the space-local discrete cut-turn epoch for `space_id` (`LogicalEpoch::ZERO` if
    /// cold or out of range).
    #[inline(always)]
    #[must_use]
    pub fn local_epoch(&self, space_id: SpaceId) -> LogicalEpoch {
        self.headers
            .get(space_id.index())
            .map_or(LogicalEpoch::ZERO, |h| h.local_epoch)
    }

    /// Returns the global macro-turn epoch at which `space_id` was last active (`LogicalEpoch::ZERO`
    /// if never active or out of range).
    #[inline(always)]
    #[must_use]
    pub fn last_active_macro_epoch(&self, space_id: SpaceId) -> LogicalEpoch {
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
    /// Returns `0` for depth-0 roots (`parent_epoch == None`), out-of-range spaces, or cold-birth
    /// spaces (`local_epoch == LogicalEpoch::ZERO`) to suppress false `ClockDrift` on first cut.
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
        if h.is_cold_birth() {
            0
        } else {
            pe.elapsed_since(h.last_seen_parent_epoch)
        }
    }

    /// Records one discrete cut turn on `space_id` under flagless-freeze semantics, updating
    /// `local_epoch` (`+1`), `last_seen_parent_epoch`, and the 32-parent-turn `phase_window_bits`
    /// in `O(1)`, and returns the elapsed parent-epoch delta (`0` for roots and cold birth).
    ///
    /// - Depth-0 root (`parent_epoch == None`): increments `local_epoch` by `1`, shifts
    ///   `phase_window_bits` left by `1` with bit `0` set, and returns `0`.
    /// - Child space (`Some(pe)`), cold birth (`local_epoch == LogicalEpoch::ZERO`): initializes
    ///   `last_seen_parent_epoch = pe`, `phase_window_bits = 1`, `local_epoch = 1`, and returns `0`.
    /// - Child space (`Some(pe)`), subsequent cuts: computes `delta = pe.elapsed_since(last_seen)`,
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
        if h.is_cold_birth() {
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
    /// without mutating dormant headers (`O(1)` lazy shift).
    ///
    /// Returns `0` for cold-birth spaces, out-of-range spaces, or spaces silent for `>= 32`
    /// parent cut turns.
    #[inline(always)]
    #[must_use]
    pub fn effective_phase_window(&self, space_id: SpaceId, parent_epoch: LogicalEpoch) -> u32 {
        let Some(h) = self.headers.get(space_id.index()) else {
            return 0;
        };
        if h.is_cold_birth() || h.phase_window_bits == 0 {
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
    /// `parent_epoch`, returning `(popcnt(A & B), popcnt(A | B))` without mutating either header.
    #[inline(always)]
    #[must_use]
    pub fn phase_coactivity(
        &self,
        a: SpaceId,
        b: SpaceId,
        parent_epoch: LogicalEpoch,
    ) -> (u32, u32) {
        let wa = self.effective_phase_window(a, parent_epoch);
        let wb = self.effective_phase_window(b, parent_epoch);
        ((wa & wb).count_ones(), (wa | wb).count_ones())
    }

    /// Restores persisted `.lmnkl` worldline header members into Tier 1 without clobbering
    /// observer-channel bookkeeping. Returns `false` if `space_id` is out of range.
    pub fn restore_worldline_header(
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

    /// Restores both the Tier 1 worldline header and the parallel global macro-activity epoch of
    /// `space_id` verbatim when rolling back a partially executed domain turn.
    pub(crate) fn restore_exact(
        &mut self,
        space_id: SpaceId,
        header: SpaceWorldlineHeader,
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

    /// Records an observation of `space_id` by `channel` at clockless logical `epoch`.
    ///
    /// - Single-observer spaces stay strictly in Tier 1 (`0` Tier 2 slots consumed).
    /// - When a second distinct observer channel first touches a single-observer space, the prior
    ///   observer's frozen `last_main_epoch` is transferred losslessly into Tier 2 before writing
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

        // Multi-observer path: reuse owned Tier 2 slot or promote into a newly claimed slot.
        let slot_idx = if let Some(owned) = self.verified_warm_slot_index(space_id, prev_header) {
            owned
        } else {
            let claimed = self.claim_warm_slot(space_id);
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
        };

        let ch_idx = channel.index();
        self.warm_pool[slot_idx].channel_epochs[ch_idx] =
            max_epoch(self.warm_pool[slot_idx].channel_epochs[ch_idx], epoch);
        self.headers[idx].local_epoch = next_main;
        self.headers[idx].observer_mask = next_mask;
        self.headers[idx].warm_slot = slot_idx as u16;
        true
    }

    /// Queries the last logical epoch at which `channel` observed `space_id`.
    ///
    /// Returns `None` if `space_id` is out of range or `channel` has never observed `space_id`.
    /// Whenever a Tier 2 slot is unbound or reassigned (`owner_space_id[slot] != space_id.0`),
    /// fails closed in one branch to Tier 1 `last_main_epoch` (monotonic, zero aliasing).
    #[inline]
    #[must_use]
    pub fn channel_epoch(
        &self,
        space_id: SpaceId,
        channel: ObserverChannel,
    ) -> Option<LogicalEpoch> {
        let header = *self.headers.get(space_id.index())?;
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
    /// observed `space_id` (`None` if `channel` has never observed `space_id`).
    #[inline]
    #[must_use]
    pub fn vertical_elapsed(
        &self,
        space_id: SpaceId,
        channel: ObserverChannel,
        now: LogicalEpoch,
    ) -> Option<u32> {
        self.channel_epoch(space_id, channel)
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

    /// Horizontal (cross-observer) temporal gap `|t_{i,o1} - t_{i,o2}|` between two distinct
    /// observers on `space_id` (`None` if either channel has not observed `space_id`).
    #[inline]
    #[must_use]
    pub fn horizontal_resonance_gap(
        &self,
        space_id: SpaceId,
        ch_a: ObserverChannel,
        ch_b: ObserverChannel,
    ) -> Option<u32> {
        let ta = self.channel_epoch(space_id, ch_a)?;
        let tb = self.channel_epoch(space_id, ch_b)?;
        Some(ta.abs_diff(tb))
    }

    /// Returns `true` when both `ch_a` and `ch_b` have observed `space_id` within
    /// `max_gap_epochs` logical turns of one another.
    #[inline]
    #[must_use]
    pub fn has_cross_observer_resonance(
        &self,
        space_id: SpaceId,
        ch_a: ObserverChannel,
        ch_b: ObserverChannel,
        max_gap_epochs: u32,
    ) -> bool {
        self.horizontal_resonance_gap(space_id, ch_a, ch_b)
            .is_some_and(|gap| gap <= max_gap_epochs)
    }

    #[inline(always)]
    fn verified_warm_slot_index(
        &self,
        space_id: SpaceId,
        header: SpaceWorldlineHeader,
    ) -> Option<usize> {
        if header.warm_slot == WARM_SLOT_NONE {
            return None;
        }
        let slot_idx = usize::from(header.warm_slot);
        if slot_idx < self.warm_pool.len() && self.owner_space_id[slot_idx] == space_id.0 {
            Some(slot_idx)
        } else {
            None
        }
    }

    /// Claims a free Tier 2 slot or deterministically evicts the stalest (lowest `last_main_epoch`)
    /// warm slot. Does NOT rely on clearing the evicted header for correctness: read-time
    /// `owner_space_id` verification remains the sole truth barrier.
    fn claim_warm_slot(&mut self, incoming: SpaceId) -> usize {
        if let Some(free) = self
            .owner_space_id
            .iter()
            .position(|&owner| owner == OWNER_SPACE_NONE)
        {
            return free;
        }

        let mut victim_slot = 0usize;
        let mut oldest_epoch = LogicalEpoch::MAX;
        for (slot_idx, &owner_raw) in self.owner_space_id.iter().enumerate() {
            if owner_raw == incoming.0 {
                return slot_idx;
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
        self.warm_evictions = self.warm_evictions.saturating_add(1);
        victim_slot
    }
}

#[inline(always)]
const fn max_epoch(a: LogicalEpoch, b: LogicalEpoch) -> LogicalEpoch {
    if a.raw() >= b.raw() { a } else { b }
}

const _: () = {
    assert!(size_of::<SpaceWorldlineHeader>() == 16);
    assert!(align_of::<SpaceWorldlineHeader>() == 4);
    assert!(size_of::<WarmObserverSlot>() == 64);
    assert!(align_of::<WarmObserverSlot>() == 64);
};

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_kernel::{CutFace, CutShape, MIN_OVERLAP_BITS, SeamPolicy, match_verified};
    use liminika_liminal::{POLICY_TAG_UNTRUSTED_IN, PolicyTag, RESTRICT_PINNED};

    #[test]
    fn memory_footprint_matches_tier1_worldline_budget_at_4096_spaces() {
        let idx_256 = ObserverIndex::new(4_096, 256);
        assert_eq!(
            idx_256.estimated_ram_bytes(),
            4_096 * 16 + 4_096 * 4 + 256 * 64 + 256 * 4
        );
        assert_eq!(idx_256.estimated_ram_bytes(), 99_328);

        let idx_512 = ObserverIndex::new(4_096, 512);
        assert_eq!(
            idx_512.estimated_ram_bytes(),
            4_096 * 16 + 4_096 * 4 + 512 * 64 + 512 * 4
        );
        assert_eq!(idx_512.estimated_ram_bytes(), 116_736);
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
        assert_eq!(idx.local_epoch(old_busy), LogicalEpoch::new(100));
        assert_eq!(idx.local_epoch(fresh_new), LogicalEpoch::new(1));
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
        assert_eq!(idx.header(s).unwrap().warm_slot, WARM_SLOT_NONE);
        assert_eq!(idx.channel_epoch(s, ch0), Some(LogicalEpoch::new(25)));
        assert_eq!(idx.channel_epoch(s, ch3), None);

        // Second observer arrives at epoch 40 -> promotes to Tier 2 preserving ch0 = 25.
        assert!(idx.record_observation(s, ch3, LogicalEpoch::new(40)));
        assert_eq!(idx.warm_occupied_count(), 1);
        assert_eq!(idx.channel_epoch(s, ch0), Some(LogicalEpoch::new(25)));
        assert_eq!(idx.channel_epoch(s, ch3), Some(LogicalEpoch::new(40)));
        assert_eq!(idx.header(s).unwrap().local_epoch, LogicalEpoch::new(40));

        // Vertical elapsed and horizontal resonance gap queries are exact.
        assert_eq!(
            idx.vertical_elapsed(s, ch0, LogicalEpoch::new(50)),
            Some(25)
        );
        assert_eq!(
            idx.vertical_elapsed(s, ch3, LogicalEpoch::new(50)),
            Some(10)
        );
        assert_eq!(idx.horizontal_resonance_gap(s, ch0, ch3), Some(15));
        assert!(idx.has_cross_observer_resonance(s, ch0, ch3, 15));
        assert!(!idx.has_cross_observer_resonance(s, ch0, ch3, 14));
        assert_eq!(idx.horizontal_resonance_gap(s, ch0, ch7), None);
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
        // and fails closed to s0's own Tier 1 last_main_epoch (20), never aliasing s2's 900/950.
        assert_eq!(idx.channel_epoch(s0, ch0), Some(LogicalEpoch::new(20)));
        assert_eq!(idx.channel_epoch(s0, ch1), Some(LogicalEpoch::new(20)));
        assert_eq!(idx.channel_epoch(s2, ch0), Some(LogicalEpoch::new(900)));
        assert_eq!(idx.channel_epoch(s2, ch1), Some(LogicalEpoch::new(950)));

        // Monotonic fallback invariant: vertical_elapsed stays finite and bounded by main_elapsed.
        let now = LogicalEpoch::new(1_000);
        assert_eq!(idx.vertical_elapsed(s0, ch0, now), Some(980));
        assert_eq!(idx.main_elapsed(s0, now), 980);
    }

    #[test]
    fn observer_resonance_never_interferes_with_clearance_or_pinned_restrictions() {
        let mut idx = ObserverIndex::new(4, 2);
        let ch0 = ObserverChannel::new(0).unwrap();
        let ch1 = ObserverChannel::new(1).unwrap();
        let s = SpaceId(0);
        idx.record_observation(s, ch0, LogicalEpoch::new(100));
        idx.record_observation(s, ch1, LogicalEpoch::new(100));
        assert!(idx.has_cross_observer_resonance(s, ch0, ch1, 0));

        // Even with exact 0-epoch resonance, an UNTRUSTED_IN seam still cannot mint Commit.
        let policy = SeamPolicy::with_egress_triad();
        let shape = CutShape::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
        let a = CutFace::actual(1, shape, PolicyTag::NONE, RESTRICT_PINNED, 100, 0).unwrap();
        let b =
            CutFace::actual(2, shape, PolicyTag::new(POLICY_TAG_UNTRUSTED_IN), 0, 100, 0).unwrap();
        let link = match_verified(&a, &b, &policy).unwrap();
        assert!(link.mint_commit_clearance(&policy).is_none());
    }
}
