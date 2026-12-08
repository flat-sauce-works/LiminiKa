// name: adapters/llm/src/runtime_bridge/broker_domain.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! [`BrokerDomain`] adapter binding [`LlmSlotCache`] to `liminika-host`'s single
//! [`liminika_host::ResourceBroker`].

use liminika_host::{
    AxisId, BrokerDomain, DomainId, ExecutorSlotId, ObserverIndex, OffloadTier, ReclaimResult,
    SpaceId,
};
use liminika_liminal::LogicalEpoch;

use super::slot_cache::LlmSlotCache;

/// Maximum consecutive `.lmnkc` restore failures before quarantining a broken slot out of the
/// automatic calm-time retry queue (`3`).
pub const MAX_RESTORE_RETRIES: u8 = 3;

/// Default bounded capacity of the quarantined restore-slot table (`64`).
pub const DEFAULT_MAX_QUARANTINED_RESTORE_SLOTS: usize = 64;

/// Hard upper bound for configurable quarantine table capacity (`256`).
pub const MAX_QUARANTINED_RESTORE_SLOTS: usize = 256;

/// [`BrokerDomain`] adapter binding an [`LlmSlotCache`] directly to `liminika-host`'s single
/// [`liminika_host::ResourceBroker`] while keeping `crates/` (`0` LLM deps) strictly orthogonal.
#[derive(Debug)]
pub struct LlmBrokerDomain<'a> {
    domain_id: DomainId,
    space_id: SpaceId,
    axis_mask: u8,
    tier: OffloadTier,
    focused: bool,
    sleeping: bool,
    cache: &'a mut LlmSlotCache,
    observer_index: Option<&'a ObserverIndex>,
    now_epoch: LogicalEpoch,
    dormant_restore_queue: Vec<(SpaceId, ExecutorSlotId)>,
    restore_failures: Vec<(ExecutorSlotId, u8)>,
    quarantined_restore_slots: Vec<(SpaceId, ExecutorSlotId)>,
    quarantine_capacity: usize,
    quarantine_overflow_evictions: u64,
}

impl<'a> LlmBrokerDomain<'a> {
    /// Creates a new [`LlmBrokerDomain`] exposing `cache` to [`liminika_host::ResourceBroker`].
    #[must_use]
    pub fn new(
        domain_id: DomainId,
        space_id: SpaceId,
        axis_mask: u8,
        focused: bool,
        cache: &'a mut LlmSlotCache,
    ) -> Self {
        Self {
            domain_id,
            space_id,
            axis_mask,
            tier: OffloadTier::Tier0,
            focused,
            sleeping: false,
            cache,
            observer_index: None,
            now_epoch: LogicalEpoch::ZERO,
            dormant_restore_queue: Vec::new(),
            restore_failures: Vec::new(),
            quarantined_restore_slots: Vec::new(),
            quarantine_capacity: DEFAULT_MAX_QUARANTINED_RESTORE_SLOTS,
            quarantine_overflow_evictions: 0,
        }
    }

    /// Configures the bounded quarantine table capacity (clamped to
    /// `1..=MAX_QUARANTINED_RESTORE_SLOTS`).
    ///
    /// When saturated, newly quarantined slots evict the oldest quarantined record in FIFO order
    /// without re-enqueueing either broken slot into automatic calm-time retries.
    #[must_use]
    pub fn with_quarantine_capacity(mut self, capacity: usize) -> Self {
        self.quarantine_capacity = capacity.clamp(1, MAX_QUARANTINED_RESTORE_SLOTS);
        if self.quarantined_restore_slots.len() > self.quarantine_capacity {
            let excess = self.quarantined_restore_slots.len() - self.quarantine_capacity;
            self.quarantined_restore_slots.drain(0..excess);
            self.quarantine_overflow_evictions = self
                .quarantine_overflow_evictions
                .saturating_add(excess as u64);
        }
        self
    }

    /// Attaches an [`ObserverIndex`] and current [`LogicalEpoch`] so single-slot evictions follow
    /// exact `max Delta t` ([`ObserverIndex::main_elapsed`]) ordering.
    #[must_use]
    pub const fn with_observer_index(
        mut self,
        observer_index: &'a ObserverIndex,
        now_epoch: LogicalEpoch,
    ) -> Self {
        self.observer_index = Some(observer_index);
        self.now_epoch = now_epoch;
        self
    }

    /// Updates the foreground focus flag (protecting the focus accuracy floor when `true`).
    pub const fn set_focused(&mut self, focused: bool) {
        self.focused = focused;
    }

    /// Advances the logical epoch used when querying `ObserverIndex::main_elapsed`.
    pub const fn set_now_epoch(&mut self, now_epoch: LogicalEpoch) {
        self.now_epoch = now_epoch;
    }

    /// Borrows the underlying [`LlmSlotCache`].
    #[inline]
    #[must_use]
    pub fn cache(&self) -> &LlmSlotCache {
        self.cache
    }

    /// Mutably borrows the underlying [`LlmSlotCache`].
    #[inline]
    #[must_use]
    pub fn cache_mut(&mut self) -> &mut LlmSlotCache {
        self.cache
    }

    /// Returns how many previously evicted slots are queued for gradual calm-time restoration.
    #[inline]
    #[must_use]
    pub fn queued_restore_count(&self) -> usize {
        self.dormant_restore_queue.len()
    }

    /// Returns how many failing slots are currently held in the bounded quarantine table.
    #[inline]
    #[must_use]
    pub fn quarantined_restore_count(&self) -> usize {
        self.quarantined_restore_slots.len()
    }

    /// Returns the configured maximum number of retained quarantine entries.
    #[inline]
    #[must_use]
    pub const fn quarantine_capacity(&self) -> usize {
        self.quarantine_capacity
    }

    /// Borrows the ordered slice of currently quarantined `(SpaceId, ExecutorSlotId)` pairs.
    #[inline]
    #[must_use]
    pub fn quarantined_slots(&self) -> &[(SpaceId, ExecutorSlotId)] {
        &self.quarantined_restore_slots
    }

    /// Returns how many oldest quarantined entries were dropped upon reaching
    /// [`Self::quarantine_capacity`] (without re-entering automatic calm-time retry spin).
    #[inline]
    #[must_use]
    pub const fn quarantine_overflow_evictions(&self) -> u64 {
        self.quarantine_overflow_evictions
    }

    /// Explicitly releases `slot_id` from quarantine, resets its restore retry counter to `0`, and
    /// re-enqueues it for calm-time restoration if it is not already resident.
    ///
    /// Returns `true` when `slot_id` was present in the quarantine table.
    pub fn clear_quarantine_slot(&mut self, slot_id: ExecutorSlotId) -> bool {
        let Some(pos) = self
            .quarantined_restore_slots
            .iter()
            .position(|&(_, existing_slot)| existing_slot == slot_id)
        else {
            return false;
        };
        let (space_id, released_slot) = self.quarantined_restore_slots.remove(pos);
        self.clear_restore_failure(released_slot);
        if !self.cache.is_resident(released_slot) {
            self.dormant_restore_queue
                .retain(|&(_, existing_slot)| existing_slot != released_slot);
            self.dormant_restore_queue.push((space_id, released_slot));
        }
        true
    }

    /// Explicitly releases all quarantined slots, resets their restore retry counters and overflow
    /// saturation counter, and re-enqueues every non-resident slot for calm-time restoration.
    ///
    /// Returns the number of slots released from quarantine.
    pub fn clear_all_quarantine(&mut self) -> usize {
        let released = std::mem::take(&mut self.quarantined_restore_slots);
        self.quarantine_overflow_evictions = 0;
        let count = released.len();
        for (space_id, slot_id) in released {
            self.clear_restore_failure(slot_id);
            if !self.cache.is_resident(slot_id) {
                self.dormant_restore_queue
                    .retain(|&(_, existing_slot)| existing_slot != slot_id);
                self.dormant_restore_queue.push((space_id, slot_id));
            }
        }
        count
    }

    #[inline(always)]
    fn has_quarantine_degradation(&self) -> bool {
        !self.quarantined_restore_slots.is_empty() || self.quarantine_overflow_evictions > 0
    }

    fn enqueue_dormant_restore(&mut self, space_id: SpaceId, slot_id: ExecutorSlotId) {
        self.quarantined_restore_slots
            .retain(|&(_, existing_slot)| existing_slot != slot_id);
        self.restore_failures
            .retain(|&(existing_slot, _)| existing_slot != slot_id);
        self.dormant_restore_queue
            .retain(|&(_, existing_slot)| existing_slot != slot_id);
        self.dormant_restore_queue.push((space_id, slot_id));
    }

    fn clear_restore_failure(&mut self, slot_id: ExecutorSlotId) {
        self.restore_failures
            .retain(|&(existing_slot, _)| existing_slot != slot_id);
    }

    fn record_restore_failure(&mut self, space_id: SpaceId, slot_id: ExecutorSlotId) {
        let count = if let Some((_, cur)) = self
            .restore_failures
            .iter_mut()
            .find(|(existing_slot, _)| *existing_slot == slot_id)
        {
            *cur = cur.saturating_add(1);
            *cur
        } else {
            self.restore_failures.push((slot_id, 1));
            1
        };
        if count >= MAX_RESTORE_RETRIES {
            self.restore_failures
                .retain(|&(existing_slot, _)| existing_slot != slot_id);
            self.dormant_restore_queue
                .retain(|&(_, existing_slot)| existing_slot != slot_id);
            if !self
                .quarantined_restore_slots
                .iter()
                .any(|&(_, existing_slot)| existing_slot == slot_id)
            {
                if self.quarantined_restore_slots.len() >= self.quarantine_capacity {
                    let _ = self.quarantined_restore_slots.remove(0);
                    self.quarantine_overflow_evictions =
                        self.quarantine_overflow_evictions.saturating_add(1);
                }
                self.quarantined_restore_slots.push((space_id, slot_id));
            }
        } else {
            self.dormant_restore_queue
                .retain(|&(_, existing_slot)| existing_slot != slot_id);
            self.dormant_restore_queue.insert(0, (space_id, slot_id));
        }
    }
}

impl BrokerDomain for LlmBrokerDomain<'_> {
    fn domain_id(&self) -> DomainId {
        self.domain_id
    }

    fn space_id(&self) -> SpaceId {
        self.space_id
    }

    fn axis_mask(&self) -> u8 {
        self.axis_mask
    }

    fn current_tier(&self) -> OffloadTier {
        self.tier
    }

    fn is_focused(&self) -> bool {
        self.focused
    }

    fn is_sleeping(&self) -> bool {
        self.sleeping
    }

    fn reclaim_one(&mut self, axis: AxisId) -> ReclaimResult {
        if (self.axis_mask & axis.bit()) == 0 || self.sleeping {
            return ReclaimResult::AlreadyAtFloor;
        }
        if let Some((sid, slot_id)) = self
            .cache
            .evict_oldest_unfocused(self.observer_index, self.now_epoch)
        {
            self.enqueue_dormant_restore(sid, slot_id);
            if self.tier == OffloadTier::Tier0 {
                self.tier = OffloadTier::Tier1;
            }
            ReclaimResult::Freed
        } else {
            ReclaimResult::AlreadyAtFloor
        }
    }

    fn sleep_domain(&mut self) -> bool {
        if self.focused || self.sleeping {
            return false;
        }
        let evicted = self.cache.evict_all_resident();
        for (sid, slot_id) in evicted {
            self.enqueue_dormant_restore(sid, slot_id);
        }
        self.tier = OffloadTier::Tier2;
        self.sleeping = true;
        true
    }

    fn restore_one(&mut self, axis: AxisId) -> bool {
        if (self.axis_mask & axis.bit()) == 0 {
            return false;
        }
        let mut saw_already_resident = false;
        if self.sleeping {
            while let Some((sid, slot_id)) = self.dormant_restore_queue.pop() {
                if self.cache.is_resident(slot_id) {
                    self.clear_restore_failure(slot_id);
                    saw_already_resident = true;
                    continue;
                }
                if self.cache.ensure_loaded(sid, slot_id).is_ok() {
                    self.clear_restore_failure(slot_id);
                    self.sleeping = false;
                    self.tier = if self.dormant_restore_queue.is_empty()
                        && !self.has_quarantine_degradation()
                    {
                        OffloadTier::Tier0
                    } else {
                        OffloadTier::Tier1
                    };
                    return true;
                }
                self.record_restore_failure(sid, slot_id);
                return false;
            }
            // Do not phantom-wake a sleeping domain whose queued slots all failed into quarantine
            // with zero resident capacity recovered.
            if self.has_quarantine_degradation()
                && !saw_already_resident
                && self.cache.resident_count() == 0
            {
                return false;
            }
            self.sleeping = false;
            self.tier = if self.has_quarantine_degradation() {
                OffloadTier::Tier1
            } else {
                OffloadTier::Tier0
            };
            return true;
        }
        while let Some((sid, slot_id)) = self.dormant_restore_queue.pop() {
            if self.cache.is_resident(slot_id) {
                self.clear_restore_failure(slot_id);
                saw_already_resident = true;
                continue;
            }
            if self.cache.ensure_loaded(sid, slot_id).is_ok() {
                self.clear_restore_failure(slot_id);
                if self.dormant_restore_queue.is_empty() && !self.has_quarantine_degradation() {
                    self.tier = OffloadTier::Tier0;
                }
                return true;
            }
            self.record_restore_failure(sid, slot_id);
            return false;
        }
        if saw_already_resident
            && !self.has_quarantine_degradation()
            && self.tier != OffloadTier::Tier0
        {
            self.tier = OffloadTier::Tier0;
        }
        false
    }
}
