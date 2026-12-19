// name: adapters/llm/src/runtime_adapter/broker_client.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! [`BrokerClient`] adapter binding [`LlmSlotCache`] to `liminika-runtime`'s single
//! [`liminika_runtime::ResourceBroker`].

use liminika_runtime::{
    AxisId, BrokerClient, BrokerRecencyView, ClientId, ExecutorSlotId, OffloadTier, ReclaimResult,
    SpaceId,
};

use super::slot_cache::LlmSlotCache;

/// Maximum consecutive `.lmnkc` restore failures before quarantining a broken slot out of the
/// automatic nominal-period retry queue (`3`).
pub const MAX_RESTORE_RETRIES: u8 = 3;

/// Default bounded capacity of the quarantined restore-slot table (`64`).
pub const DEFAULT_MAX_QUARANTINED_RESTORE_SLOTS: usize = 64;

/// Hard upper bound for configurable quarantine table capacity (`256`).
pub const MAX_QUARANTINED_RESTORE_SLOTS: usize = 256;

/// [`BrokerClient`] adapter binding an [`LlmSlotCache`] directly to `liminika-runtime`'s single
/// [`liminika_runtime::ResourceBroker`] while keeping `substrate/` (`0` LLM deps) strictly orthogonal.
#[derive(Debug)]
pub struct LlmBrokerClient<'a> {
    client_id: ClientId,
    space_id: SpaceId,
    axis_mask: u8,
    tier: OffloadTier,
    focused: bool,
    suspended: bool,
    cache: &'a mut LlmSlotCache,
    dormant_restore_queue: Vec<(SpaceId, ExecutorSlotId)>,
    restore_failures: Vec<(ExecutorSlotId, u8)>,
    quarantined_restore_slots: Vec<(SpaceId, ExecutorSlotId)>,
    quarantine_capacity: usize,
    quarantine_overflow_evictions: u64,
}

impl<'a> LlmBrokerClient<'a> {
    /// Creates a new [`LlmBrokerClient`] exposing `cache` to [`liminika_runtime::ResourceBroker`].
    #[must_use]
    pub fn new(
        client_id: ClientId,
        space_id: SpaceId,
        axis_mask: u8,
        focused: bool,
        cache: &'a mut LlmSlotCache,
    ) -> Self {
        Self {
            client_id,
            space_id,
            axis_mask,
            tier: OffloadTier::Tier0,
            focused,
            suspended: false,
            cache,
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
    /// without re-enqueueing either broken slot into automatic nominal-period retries.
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

    /// Updates the foreground focus flag (protecting the focus accuracy floor when `true`).
    pub const fn set_focused(&mut self, focused: bool) {
        self.focused = focused;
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

    /// Returns how many previously evicted slots are queued for gradual nominal-period restoration.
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
    /// [`Self::quarantine_capacity`] (without re-entering automatic nominal-period retry spin).
    #[inline]
    #[must_use]
    pub const fn quarantine_overflow_evictions(&self) -> u64 {
        self.quarantine_overflow_evictions
    }

    /// Explicitly releases `slot_id` from quarantine, resets its restore retry counter to `0`, and
    /// re-enqueues it for nominal-period restoration if it is not already resident.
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
    /// saturation counter, and re-enqueues every non-resident slot for nominal-period restoration.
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

impl BrokerClient for LlmBrokerClient<'_> {
    fn client_id(&self) -> ClientId {
        self.client_id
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

    fn is_suspended(&self) -> bool {
        self.suspended
    }

    fn reclaim_one(&mut self, axis: AxisId, recency: BrokerRecencyView<'_>) -> ReclaimResult {
        if (self.axis_mask & axis.bit()) == 0 || self.suspended {
            return ReclaimResult::AlreadyAtFloor;
        }
        if let Some((sid, slot_id)) = self.cache.evict_oldest_unfocused(Some(recency)) {
            self.enqueue_dormant_restore(sid, slot_id);
            if self.tier == OffloadTier::Tier0 {
                self.tier = OffloadTier::Tier1;
            }
            ReclaimResult::Freed
        } else {
            ReclaimResult::AlreadyAtFloor
        }
    }

    fn suspend_client(&mut self) -> bool {
        if self.focused || self.suspended {
            return false;
        }
        let evicted = self.cache.evict_all_resident();
        for (sid, slot_id) in evicted {
            self.enqueue_dormant_restore(sid, slot_id);
        }
        self.tier = OffloadTier::Tier2;
        self.suspended = true;
        true
    }

    fn restore_one(&mut self, axis: AxisId) -> bool {
        if (self.axis_mask & axis.bit()) == 0 {
            return false;
        }
        let mut saw_already_resident = false;
        if self.suspended {
            while let Some((sid, slot_id)) = self.dormant_restore_queue.pop() {
                if self.cache.is_resident(slot_id) {
                    self.clear_restore_failure(slot_id);
                    saw_already_resident = true;
                    continue;
                }
                if self.cache.ensure_loaded(sid, slot_id).is_ok() {
                    self.clear_restore_failure(slot_id);
                    self.suspended = false;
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
            // Do not spurious-wake a suspended domain whose queued slots all failed into quarantine
            // with zero resident capacity recovered.
            if self.has_quarantine_degradation()
                && !saw_already_resident
                && self.cache.resident_count() == 0
            {
                return false;
            }
            self.suspended = false;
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
