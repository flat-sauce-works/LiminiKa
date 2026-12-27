// name: adapters/shadow/src/partition.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fixed-width pure-integer `StablePrefix` / `DynamicTail` budget partitioner (`0 float`,
//! `0` raw text, `0` `usize` width dependence, `Send + Sync`, WASM-compatible).
//!
//! Enforces strict lane-reservation isolation across all four [`EffectiveLaneKind`] slots so
//! massive `Anchor` volume can never crowd out mandatory `Deny` constraints or guaranteed `Pull`
//! capacity, while emitting a deterministic 64-bit `StablePrefix` boundary digest aligned with
//! [`SlotStrategy::SharedSingleSlot`].

use crate::budget::SlotStrategy;
use crate::error::ShadowSearchError;
use crate::lanes_mount::EffectiveLaneKind;

/// Maximum candidate items accepted in a single zero-allocation partition pass (`32`).
pub const MAX_PARTITION_ITEMS: usize = 32;

const FNV_OFFSET_64: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME_64: u64 = 0x0000_0100_0000_01B3;

#[inline]
fn fnv1a_64_mix(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME_64);
    }
    h
}

/// Cache-locality placement region assigned to an admitted partition item.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PartitionRegion {
    /// Leading invariant region reused across turns when its 64-bit prefix digest matches.
    StablePrefix = 0,
    /// Trailing per-turn variable region placed strictly after [`Self::StablePrefix`].
    DynamicTail = 1,
}

/// Colorless abstract item submitted to [`plan_partition`] (`0` raw text, `0` `usize` members).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PartitionItem {
    /// Stable deterministic item identifier (final tie-breaker).
    pub item_id: u32,
    /// Governing lane (`Anchor`, `Pull`, `Deny`, or auto-derived `Mediate`).
    pub lane: EffectiveLaneKind,
    /// Abstract pure-integer capacity cost (`u32`).
    pub cost: u32,
    /// Fixed-width 64-bit content digest (e.g., from [`crate::UndirectedFragment`]).
    pub content_digest64: u64,
    /// `true` when this item is invariant across turns and eligible for [`PartitionRegion::StablePrefix`].
    pub cache_stable: bool,
    /// Within-lane priority rank (lower value admits earlier).
    pub priority_rank: u16,
}

impl PartitionItem {
    /// Zeroed placeholder item for fixed stack buffers.
    pub const ZEROED: Self = Self {
        item_id: 0,
        lane: EffectiveLaneKind::Anchor,
        cost: 0,
        content_digest64: 0,
        cache_stable: false,
        priority_rank: 0,
    };
}

/// Pure-integer capacity budget with lane-separated guaranteed reservations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PartitionBudget {
    /// Total abstract capacity budget (`> 0`).
    pub total_budget: u32,
    /// Guaranteed capacity floor reserved first for [`EffectiveLaneKind::Deny`].
    pub deny_reserved: u32,
    /// Guaranteed capacity floor reserved second for [`EffectiveLaneKind::Pull`].
    pub pull_reserved: u32,
    /// Guaranteed capacity floor reserved third for [`EffectiveLaneKind::Mediate`].
    pub mediate_reserved: u32,
    /// Active [`SlotStrategy`] from [`crate::ExpansionBudget`].
    pub slot_strategy: SlotStrategy,
}

impl PartitionBudget {
    /// Validates budget totals fail-closed.
    ///
    /// # Errors
    /// Returns [`ShadowSearchError::InsufficientPartitionBudget`] when `total_budget == 0` or the
    /// sum of lane reservations exceeds `total_budget`.
    #[inline]
    pub const fn validate(self) -> Result<(), ShadowSearchError> {
        if self.total_budget == 0 {
            return Err(ShadowSearchError::InsufficientPartitionBudget);
        }
        let sum = (self.deny_reserved as u64)
            + (self.pull_reserved as u64)
            + (self.mediate_reserved as u64);
        if sum > (self.total_budget as u64) {
            return Err(ShadowSearchError::InsufficientPartitionBudget);
        }
        Ok(())
    }
}

/// One admitted item placed into either [`PartitionRegion::StablePrefix`] or
/// [`PartitionRegion::DynamicTail`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlacedPartitionItem {
    /// Originating item identifier.
    pub item_id: u32,
    /// Governing lane.
    pub lane: EffectiveLaneKind,
    /// Assigned placement region.
    pub region: PartitionRegion,
    /// Consumed abstract integer cost.
    pub cost: u32,
    /// Fixed-width 64-bit content digest.
    pub content_digest64: u64,
    /// Within-lane priority rank.
    pub priority_rank: u16,
}

impl PlacedPartitionItem {
    /// Zeroed placeholder record for fixed stack buffers.
    pub const ZEROED: Self = Self {
        item_id: 0,
        lane: EffectiveLaneKind::Anchor,
        region: PartitionRegion::DynamicTail,
        cost: 0,
        content_digest64: 0,
        priority_rank: 0,
    };
}

/// Deterministic output of [`plan_partition`] containing ordered `StablePrefix` items followed
/// immediately by `DynamicTail` items, exact fixed-width cost accounting, and a 64-bit
/// `StablePrefix` cache-locality digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PartitionPlan {
    /// Number of items placed in `StablePrefix` (`items[0..prefix_len]`).
    pub prefix_len: u8,
    /// Number of items placed in `DynamicTail` (`items[prefix_len..prefix_len + tail_len]`).
    pub tail_len: u8,
    /// Number of submitted non-`Deny` items dropped due to budget limits.
    pub dropped_count: u8,
    /// Exact integer cost consumed by `StablePrefix`.
    pub stable_prefix_cost: u32,
    /// Exact integer cost consumed by `DynamicTail`.
    pub dynamic_tail_cost: u32,
    /// Exact integer cost consumed per lane `[Anchor, Pull, Deny, Mediate]`.
    pub lane_costs: [u32; 4],
    /// Deterministic 64-bit boundary digest computed strictly over `StablePrefix` items (`0`
    /// `usize` width dependence; invariant under any `DynamicTail` replacement).
    pub stable_prefix_digest: u64,
    /// Active [`SlotStrategy`] carried into this plan.
    pub slot_strategy: SlotStrategy,
    /// Ordered placed items (`[0..prefix_len]` = `StablePrefix`,
    /// `[prefix_len..prefix_len + tail_len]` = `DynamicTail`).
    pub items: [PlacedPartitionItem; MAX_PARTITION_ITEMS],
}

impl PartitionPlan {
    /// Borrows the admitted `StablePrefix` slice in canonical order.
    #[inline(always)]
    #[must_use]
    pub fn stable_prefix(&self) -> &[PlacedPartitionItem] {
        &self.items[..(self.prefix_len as usize)]
    }

    /// Borrows the admitted `DynamicTail` slice in canonical order.
    #[inline(always)]
    #[must_use]
    pub fn dynamic_tail(&self) -> &[PlacedPartitionItem] {
        let start = self.prefix_len as usize;
        let end = start + (self.tail_len as usize);
        &self.items[start..end]
    }

    /// Returns total consumed integer cost (`stable_prefix_cost + dynamic_tail_cost`).
    #[inline(always)]
    #[must_use]
    pub const fn total_cost(&self) -> u32 {
        self.stable_prefix_cost
            .saturating_add(self.dynamic_tail_cost)
    }

    /// Returns `true` iff `self` and `other` share an identical `StablePrefix` digest, cost, and
    /// item count.
    #[inline(always)]
    #[must_use]
    pub const fn prefix_matches(&self, other: &Self) -> bool {
        self.stable_prefix_digest == other.stable_prefix_digest
            && self.stable_prefix_cost == other.stable_prefix_cost
            && self.prefix_len == other.prefix_len
    }

    /// Returns `true` iff this plan carries a non-empty `StablePrefix` eligible for shared
    /// prefix caching under its active [`SlotStrategy`].
    #[inline(always)]
    #[must_use]
    pub const fn allows_shared_prefix_cache(&self) -> bool {
        self.prefix_len > 0
            && self.stable_prefix_digest != 0
            && self.slot_strategy.allows_shared_prefix()
    }

    /// Returns `true` iff both plans admit shared prefix caching under their active
    /// [`SlotStrategy`] and share a non-empty, identical `StablePrefix` boundary.
    #[inline(always)]
    #[must_use]
    pub const fn shared_slot_reusable(&self, other: &Self) -> bool {
        self.allows_shared_prefix_cache()
            && other.allows_shared_prefix_cache()
            && self.prefix_matches(other)
    }
}

#[inline(always)]
const fn lane_placement_order(lane: EffectiveLaneKind) -> u8 {
    match lane {
        EffectiveLaneKind::Deny => 0,
        EffectiveLaneKind::Anchor => 1,
        EffectiveLaneKind::Pull => 2,
        EffectiveLaneKind::Mediate => 3,
    }
}

#[inline(always)]
const fn item_sort_before(a: &PartitionItem, b: &PartitionItem) -> bool {
    if a.priority_rank != b.priority_rank {
        return a.priority_rank < b.priority_rank;
    }
    a.item_id < b.item_id
}

#[inline(always)]
const fn placed_sort_before(a: &PlacedPartitionItem, b: &PlacedPartitionItem) -> bool {
    let la = lane_placement_order(a.lane);
    let lb = lane_placement_order(b.lane);
    if la != lb {
        return la < lb;
    }
    if a.priority_rank != b.priority_rank {
        return a.priority_rank < b.priority_rank;
    }
    a.item_id < b.item_id
}

fn sort_items(buf: &mut [PartitionItem], len: usize) {
    let mut i = 1usize;
    while i < len {
        let key = buf[i];
        let mut j = i;
        while j > 0 && item_sort_before(&key, &buf[j - 1]) {
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = key;
        i += 1;
    }
}

fn sort_placed(buf: &mut [PlacedPartitionItem], len: usize) {
    let mut i = 1usize;
    while i < len {
        let key = buf[i];
        let mut j = i;
        while j > 0 && placed_sort_before(&key, &buf[j - 1]) {
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = key;
        i += 1;
    }
}

/// Allocates `items` under `budget` into deterministic `StablePrefix` and `DynamicTail` regions:
/// 1. Mandatory `Deny` admission first (fails closed with
///    [`ShadowSearchError::InsufficientPartitionBudget`] if total `Deny` cost exceeds
///    `budget.total_budget` — `Deny` is never silently dropped).
/// 2. Guaranteed `Pull` admission second (respecting `pull_reserved` + slack after any active
///    `mediate_reserved`).
/// 3. `Mediate` admission third.
/// 4. `Anchor` admission strictly last into remaining slack so massive `Anchor` volume can never
///    displace `Deny` or reserved `Pull` items.
///
/// # Errors
/// Returns [`ShadowSearchError::CapacityExceeded`] when `items.len() > 32`, or
/// [`ShadowSearchError::InsufficientPartitionBudget`] on invalid budget or overflowing mandatory
/// `Deny` cost.
pub fn plan_partition(
    items: &[PartitionItem],
    budget: PartitionBudget,
) -> Result<PartitionPlan, ShadowSearchError> {
    budget.validate()?;
    if items.len() > MAX_PARTITION_ITEMS {
        return Err(ShadowSearchError::CapacityExceeded);
    }

    let mut by_lane = [[PartitionItem::ZEROED; MAX_PARTITION_ITEMS]; 4];
    let mut lane_lens = [0usize; 4];
    for &item in items {
        let lidx = item.lane as usize;
        by_lane[lidx][lane_lens[lidx]] = item;
        lane_lens[lidx] += 1;
    }
    for lidx in 0..4 {
        sort_items(&mut by_lane[lidx], lane_lens[lidx]);
    }

    let mut admitted = [PartitionItem::ZEROED; MAX_PARTITION_ITEMS];
    let mut admitted_len = 0usize;
    let mut lane_costs = [0u32; 4];
    let mut remaining = budget.total_budget;
    let mut dropped_count = 0u8;

    // Phase A: Mandatory Deny admission (never silently truncated).
    // If Deny exceeds `budget.deny_reserved`, the overrun consumes general slack first,
    // preserving `Pull > Mediate` floor priority.
    let deny_idx = EffectiveLaneKind::Deny as usize;
    for &item in by_lane[deny_idx].iter().take(lane_lens[deny_idx]) {
        if item.cost > remaining {
            return Err(ShadowSearchError::InsufficientPartitionBudget);
        }
        remaining -= item.cost;
        lane_costs[deny_idx] = lane_costs[deny_idx].saturating_add(item.cost);
        admitted[admitted_len] = item;
        admitted_len += 1;
    }

    // Reserve floor for Pull first (`budget.pull_reserved`), then hold back strictly the
    // *placeable* Mediate cost within `min(budget.mediate_reserved, remaining - pull_floor)` so
    // neither a Deny overrun nor an unplaceable oversized Mediate item can starve Pull or leak
    // holdback to lowest-priority Anchor.
    let pull_idx = EffectiveLaneKind::Pull as usize;
    let pull_demand: u32 = by_lane[pull_idx][..lane_lens[pull_idx]]
        .iter()
        .fold(0u32, |acc, it| acc.saturating_add(it.cost));
    let pull_floor = budget.pull_reserved.min(pull_demand).min(remaining);

    let mediate_idx = EffectiveLaneKind::Mediate as usize;
    let mediate_floor_cap = budget
        .mediate_reserved
        .min(remaining.saturating_sub(pull_floor));
    let mut mediate_holdback = 0u32;
    let mut sim_rem = mediate_floor_cap;
    for &item in by_lane[mediate_idx].iter().take(lane_lens[mediate_idx]) {
        if item.cost <= sim_rem {
            sim_rem -= item.cost;
            mediate_holdback = mediate_holdback.saturating_add(item.cost);
        }
    }

    // Phase B: Guaranteed Pull admission (cannot be crowded out by Anchor or unplaceable Mediate).
    let mut pull_cap = remaining.saturating_sub(mediate_holdback);
    for &item in by_lane[pull_idx].iter().take(lane_lens[pull_idx]) {
        if item.cost <= pull_cap {
            pull_cap -= item.cost;
            remaining -= item.cost;
            lane_costs[pull_idx] = lane_costs[pull_idx].saturating_add(item.cost);
            admitted[admitted_len] = item;
            admitted_len += 1;
        } else {
            dropped_count += 1;
        }
    }

    // Phase C: Mediate admission using held-back + remaining slack.
    for &item in by_lane[mediate_idx].iter().take(lane_lens[mediate_idx]) {
        if item.cost <= remaining {
            remaining -= item.cost;
            lane_costs[mediate_idx] = lane_costs[mediate_idx].saturating_add(item.cost);
            admitted[admitted_len] = item;
            admitted_len += 1;
        } else {
            dropped_count += 1;
        }
    }

    // Phase D: Anchor admission strictly into remaining slack.
    let anchor_idx = EffectiveLaneKind::Anchor as usize;
    for &item in by_lane[anchor_idx].iter().take(lane_lens[anchor_idx]) {
        if item.cost <= remaining {
            remaining -= item.cost;
            lane_costs[anchor_idx] = lane_costs[anchor_idx].saturating_add(item.cost);
            admitted[admitted_len] = item;
            admitted_len += 1;
        } else {
            dropped_count += 1;
        }
    }

    // Split admitted items into StablePrefix vs DynamicTail with canonical ordering.
    let mut prefix_buf = [PlacedPartitionItem::ZEROED; MAX_PARTITION_ITEMS];
    let mut prefix_len = 0usize;
    let mut tail_buf = [PlacedPartitionItem::ZEROED; MAX_PARTITION_ITEMS];
    let mut tail_len = 0usize;
    let mut stable_prefix_cost = 0u32;
    let mut dynamic_tail_cost = 0u32;

    for &item in admitted.iter().take(admitted_len) {
        let is_prefix = item.cache_stable
            && matches!(
                item.lane,
                EffectiveLaneKind::Deny | EffectiveLaneKind::Anchor
            );
        let placed = PlacedPartitionItem {
            item_id: item.item_id,
            lane: item.lane,
            region: if is_prefix {
                PartitionRegion::StablePrefix
            } else {
                PartitionRegion::DynamicTail
            },
            cost: item.cost,
            content_digest64: item.content_digest64,
            priority_rank: item.priority_rank,
        };
        if is_prefix {
            prefix_buf[prefix_len] = placed;
            prefix_len += 1;
            stable_prefix_cost = stable_prefix_cost.saturating_add(item.cost);
        } else {
            tail_buf[tail_len] = placed;
            tail_len += 1;
            dynamic_tail_cost = dynamic_tail_cost.saturating_add(item.cost);
        }
    }

    sort_placed(&mut prefix_buf, prefix_len);
    sort_placed(&mut tail_buf, tail_len);

    // Compute fixed-width 64-bit StablePrefix digest (0 usize dependence).
    let mut h = FNV_OFFSET_64;
    h = fnv1a_64_mix(h, &(prefix_len as u32).to_le_bytes());
    h = fnv1a_64_mix(h, &stable_prefix_cost.to_le_bytes());
    for item in prefix_buf.iter().take(prefix_len) {
        h = fnv1a_64_mix(h, &item.item_id.to_le_bytes());
        h = fnv1a_64_mix(h, &[item.lane as u8]);
        h = fnv1a_64_mix(h, &item.cost.to_le_bytes());
        h = fnv1a_64_mix(h, &item.content_digest64.to_le_bytes());
    }

    let mut out_items = [PlacedPartitionItem::ZEROED; MAX_PARTITION_ITEMS];
    out_items[..prefix_len].copy_from_slice(&prefix_buf[..prefix_len]);
    out_items[prefix_len..(prefix_len + tail_len)].copy_from_slice(&tail_buf[..tail_len]);

    Ok(PartitionPlan {
        prefix_len: prefix_len as u8,
        tail_len: tail_len as u8,
        dropped_count,
        stable_prefix_cost,
        dynamic_tail_cost,
        lane_costs,
        stable_prefix_digest: h,
        slot_strategy: budget.slot_strategy,
        items: out_items,
    })
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PartitionItem>();
    assert_send_sync::<PartitionBudget>();
    assert_send_sync::<PartitionPlan>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_slot_reusable_rejects_empty_stable_prefix_plans() {
        let budget = PartitionBudget {
            total_budget: 256,
            deny_reserved: 32,
            pull_reserved: 64,
            mediate_reserved: 32,
            slot_strategy: SlotStrategy::SharedSingleSlot,
        };
        let tail_only = [PartitionItem {
            item_id: 1,
            lane: EffectiveLaneKind::Pull,
            cost: 16,
            priority_rank: 0,
            content_digest64: 0xABCD,
            cache_stable: false,
        }];
        let plan_a = plan_partition(&tail_only, budget).expect("tail-only plan A");
        let plan_b = plan_partition(&tail_only, budget).expect("tail-only plan B");
        assert_eq!(plan_a.prefix_len, 0);
        assert!(plan_a.prefix_matches(&plan_b));
        assert!(
            !plan_a.shared_slot_reusable(&plan_b),
            "empty StablePrefix must never report shared_slot_reusable"
        );

        let with_anchor = [
            PartitionItem {
                item_id: 2,
                lane: EffectiveLaneKind::Anchor,
                cost: 12,
                priority_rank: 0,
                content_digest64: 0x1234,
                cache_stable: true,
            },
            tail_only[0],
        ];
        let p1 = plan_partition(&with_anchor, budget).expect("anchored plan 1");
        let p2 = plan_partition(&with_anchor, budget).expect("anchored plan 2");
        assert_eq!(p1.prefix_len, 1);
        assert!(p1.allows_shared_prefix_cache());
        assert!(p1.shared_slot_reusable(&p2));

        // Transitioning from SharedSingleSlot to MultiSlotParallel on mild healthy latency
        // preserves shared prefix cache eligibility across turns.
        let multi_budget = PartitionBudget {
            slot_strategy: SlotStrategy::MultiSlotParallel { max_slots: 4 },
            ..budget
        };
        let p_multi = plan_partition(&with_anchor, multi_budget).expect("multi-slot plan");
        assert!(p_multi.allows_shared_prefix_cache());
        assert!(p1.shared_slot_reusable(&p_multi));
    }
}
