// name: crates/host/src/broker.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic telemetry-driven pressure gradient and single-broker contention arbiter
//! ([`ResourceBroker`], [`BrokerDomain`], [`BrokerPolicy`], [`OffloadTier`]).
//!
//! Strictly domain-agnostic and hardware-name-free (`liminika-host` only, no weight parameters):
//! - Observes anonymous `BoundBank`-compatible resource axes (`0..8`, `headroom_q7` in `0..=128`).
//! - Arbitrates multiple competing domains through a **single broker** to prevent synchronized
//!   oscillation or collateral eviction across disjoint resource axes (`axis_mask: u8`).
//! - Evicts elastic capacity **one slot at a time** strictly in `max Delta t` order (oldest
//!   [`crate::ObserverIndex::main_elapsed`], unfocused before focused), stopping immediately when
//!   headroom recovers.
//! - Enforces a unidirectional offload DAG (`Tier0 -> Tier1 -> Tier2`) gated by **two-axis
//!   hysteresis** (pressure width deadband x consecutive [`HoldTicks`] duration).
//! - Under sustained exogenous load exceeding combined accuracy floors, puts the stalest unfocused
//!   domain cleanly to sleep (`Tier2`) so the focused domain preserves its 100% accuracy floor.

use liminika_core::BoundBank;
use liminika_liminal::{LogicalEpoch, Q7_UNIT};

use crate::atlas::SpaceId;
use crate::clock::HoldTicks;
use crate::observer_index::ObserverIndex;

/// Maximum anonymous telemetry axes arbitrated by [`ResourceBroker`] (`8`, bit width of `u8`).
pub const MAX_BROKER_AXES: usize = 8;

/// Validated anonymous resource axis identifier (`0..8`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AxisId(u8);

impl AxisId {
    /// Constructs a validated [`AxisId`] when `id < MAX_BROKER_AXES` (`8`).
    #[inline(always)]
    #[must_use]
    pub const fn new(id: u8) -> Option<Self> {
        if (id as usize) < MAX_BROKER_AXES {
            Some(Self(id))
        } else {
            None
        }
    }

    /// Returns the raw zero-based axis index (`0..8`).
    #[inline(always)]
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns the one-hot 8-bit mask for this axis.
    #[inline(always)]
    #[must_use]
    pub const fn bit(self) -> u8 {
        1u8 << self.0
    }
}

/// Unique identifier for a domain registered with [`ResourceBroker`].
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DomainId(pub u32);

/// Unidirectional three-tier offload DAG (`Tier0` narrow upstream -> `Tier1` middle -> `Tier2`
/// wide downstream / dormant).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum OffloadTier {
    /// Narrow upstream tier (highest locality, tightest capacity).
    #[default]
    Tier0 = 0,
    /// Intermediate elastic backing tier.
    Tier1 = 1,
    /// Wide downstream dormant tier (full domain sleep).
    Tier2 = 2,
}

impl OffloadTier {
    /// Advances one step downstream along the unidirectional offload DAG (`Tier0 -> Tier1 -> Tier2`).
    #[inline(always)]
    #[must_use]
    pub const fn offload_next(self) -> Self {
        match self {
            Self::Tier0 => Self::Tier1,
            Self::Tier1 | Self::Tier2 => Self::Tier2,
        }
    }

    /// Returns `true` when `next` is a valid monotonic downstream offload transition (`next >= self`).
    #[inline(always)]
    #[must_use]
    pub const fn can_offload_to(self, next: Self) -> bool {
        (next as u8) >= (self as u8)
    }
}

/// Single-tick anonymous axis telemetry snapshot compatible with `Lv.2` [`BoundBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxisReading {
    /// Anonymous axis identifier (`0..8`).
    pub axis: AxisId,
    /// Remaining capacity headroom in Q0.7 (`0..=128`; `128` = full headroom, `0` = exhausted).
    pub headroom_q7: u8,
    /// `true` when the axis has breached its upper ceiling or latched a fault.
    pub wall_or_fault: bool,
}

impl AxisReading {
    /// Constructs a reading from raw Q0.7 headroom and ceiling-breach/fault state.
    #[inline(always)]
    #[must_use]
    pub const fn new(axis: AxisId, headroom_q7: u8, wall_or_fault: bool) -> Self {
        let clamped = if headroom_q7 > Q7_UNIT {
            Q7_UNIT
        } else {
            headroom_q7
        };
        Self {
            axis,
            headroom_q7: clamped,
            wall_or_fault,
        }
    }

    /// Extracts an [`AxisReading`] directly from axis `axis` of a `Lv.2` [`BoundBank`].
    #[inline]
    #[must_use]
    pub const fn from_bound_bank<const N: usize>(
        bank: &BoundBank<N>,
        axis: AxisId,
    ) -> Option<Self> {
        let Some(bound) = bank.axis(axis.index()) else {
            return None;
        };
        Some(Self::new(axis, bound.headroom_q7, bound.is_wall_or_fault()))
    }
}

/// Result returned by [`BrokerDomain::reclaim_one`] upon a single-slot elastic reclamation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReclaimResult {
    /// Reclaimed exactly one elastic slot on the requested axis without crossing accuracy floor.
    Freed,
    /// No elastic slots remain; domain is already at its 100% accuracy floor on this axis.
    AlreadyAtFloor,
    /// Domain is unable to sustain operation on this axis and must enter dormant sleep (`Tier2`).
    MustSleep,
}

/// Domain-agnostic participant arbitrated by [`ResourceBroker`].
pub trait BrokerDomain {
    /// Stable identifier for deterministic tie-breaking and reporting.
    fn domain_id(&self) -> DomainId;

    /// Bound [`SpaceId`] whose recency (`last_main_epoch`) is queried in [`ObserverIndex`].
    fn space_id(&self) -> SpaceId;

    /// Bitmask of anonymous axes (`0..8`) consumed by this domain (`AxisId::bit()`).
    fn axis_mask(&self) -> u8;

    /// Current tier along the unidirectional offload DAG (`Tier0..=Tier2`).
    fn current_tier(&self) -> OffloadTier;

    /// `true` when this domain holds active user/foreground focus (accuracy floor protected).
    fn is_focused(&self) -> bool;

    /// `true` when this domain is already dormant (`Tier2` asleep).
    fn is_sleeping(&self) -> bool;

    /// Attempts to free one elastic slot on `axis` without degrading below accuracy floor.
    fn reclaim_one(&mut self, axis: AxisId) -> ReclaimResult;

    /// Transitions an unfocused domain into dormant sleep (`Tier2`), releasing upstream floor
    /// capacity for the focused domain. Returns `true` if the domain entered sleep.
    fn sleep_domain(&mut self) -> bool;

    /// Restores at most one slot (or wakes from sleep) on `axis` during sustained calm.
    /// Returns `true` if a restoration step occurred.
    fn restore_one(&mut self, axis: AxisId) -> bool;
}

/// Externally injected two-axis hysteresis policy (pressure width deadband x [`HoldTicks`] hold).
///
/// Intentionally defines zero weight coefficients between domains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrokerPolicy {
    /// Axis enters pressure when `headroom_q7 <= pressure_enter_headroom_q7` or `wall_or_fault`.
    pub pressure_enter_headroom_q7: u8,
    /// Axis exits pressure only when `headroom_q7 >= pressure_exit_headroom_q7` and no breach/fault.
    pub pressure_exit_headroom_q7: u8,
    /// Consecutive pressure ticks required before fast elastic single-slot eviction fires.
    pub evict_hold: HoldTicks,
    /// Consecutive pressure ticks required before heavy unfocused-domain sleep fires.
    pub sleep_hold: HoldTicks,
    /// Consecutive calm ticks required before gradual single-slot restoration fires.
    pub restore_hold: HoldTicks,
}

impl BrokerPolicy {
    /// Validates hysteresis deadband (`enter <= exit <= Q7_UNIT`) and duration monotonicity
    /// (`1 <= evict_hold <= sleep_hold`, `restore_hold >= 1`) fail-closed.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.pressure_enter_headroom_q7 <= self.pressure_exit_headroom_q7
            && self.pressure_exit_headroom_q7 <= Q7_UNIT
            && self.evict_hold.raw() >= 1
            && self.sleep_hold.raw() >= self.evict_hold.raw()
            && self.restore_hold.raw() >= 1
    }
}

/// Concrete arbitration action emitted by [`ResourceBroker::arbitrate_tick`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrokerAction {
    /// Reclaimed one elastic slot from `domain_id` on `axis` (oldest `Delta t` first).
    EvictedElasticSlot {
        /// Contended anonymous axis.
        axis: AxisId,
        /// Target domain that freed one elastic slot.
        domain_id: DomainId,
    },
    /// Put an unfocused domain cleanly to sleep (`Tier2`) after sustained floor-overflow pressure.
    PutDomainToSleep {
        /// Contended anonymous axis.
        axis: AxisId,
        /// Unfocused domain transitioned to dormant sleep.
        domain_id: DomainId,
    },
    /// All unfocused domains on `axis` are already dormant while the focused domain sits at its
    /// accuracy floor; caller must relax external capacity rather than degrading accuracy.
    FocusedFloorProtected {
        /// Contended anonymous axis.
        axis: AxisId,
        /// Protected focused domain identifier.
        domain_id: DomainId,
    },
    /// Restored one slot (or woke) for `domain_id` on `axis` after sustained calm hold.
    RestoredOneSlot {
        /// Recovered anonymous axis.
        axis: AxisId,
        /// Most-recent / focused domain restored by one step.
        domain_id: DomainId,
    },
}

/// Per-axis two-axis hysteresis state maintained inside [`ResourceBroker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AxisHysteresisState {
    /// Whether this axis is currently latched inside the pressure band.
    pub under_pressure: bool,
    /// Consecutive ticks spent inside the pressure band.
    pub pressure_hold: HoldTicks,
    /// Consecutive ticks spent cleanly above the calm exit band.
    pub calm_hold: HoldTicks,
}

/// Summary returned by [`ResourceBroker::arbitrate_tick`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BrokerDecision {
    /// Ordered arbitration actions executed during this tick (at most one per axis).
    pub actions: Vec<BrokerAction>,
}

/// Single central contention arbiter coordinating arbitrary domain participants across up to `8`
/// anonymous resource axes with no numeric weight parameters.
#[derive(Debug, Clone)]
pub struct ResourceBroker {
    policy: BrokerPolicy,
    axis_states: [AxisHysteresisState; MAX_BROKER_AXES],
}

impl ResourceBroker {
    /// Constructs a validated [`ResourceBroker`], returning `None` fail-closed if `policy` fails
    /// hysteresis invariants.
    #[must_use]
    pub const fn new(policy: BrokerPolicy) -> Option<Self> {
        if !policy.is_valid() {
            return None;
        }
        Some(Self {
            policy,
            axis_states: [AxisHysteresisState {
                under_pressure: false,
                pressure_hold: HoldTicks::ZERO,
                calm_hold: HoldTicks::ZERO,
            }; MAX_BROKER_AXES],
        })
    }

    /// Returns the active immutable [`BrokerPolicy`].
    #[inline(always)]
    #[must_use]
    pub const fn policy(&self) -> BrokerPolicy {
        self.policy
    }

    /// Borrows the live two-axis hysteresis state for `axis`.
    #[inline(always)]
    #[must_use]
    pub const fn axis_state(&self, axis: AxisId) -> AxisHysteresisState {
        self.axis_states[axis.index()]
    }

    /// Executes one centralized arbitration tick over `readings`, consulting `observer_index` at
    /// `now` for deterministic `max Delta t` ordering across `domains`.
    ///
    /// Guarantees:
    /// - Duplicate readings for the same [`AxisId`] within one tick are conservatively folded
    ///   (`min(headroom_q7)` clamped to `Q7_UNIT`, logical OR of `wall_or_fault`) and processed in
    ///   canonical ascending axis order, keeping hysteresis counts and decisions invariant to
    ///   input ordering or repeated sensor reports.
    /// - Only domains whose `axis_mask` includes the contended axis are ever touched.
    /// - At most one elastic reclamation or sleep action executes per contended axis per tick.
    /// - Momentary spikes shorter than `evict_hold` produce zero evictions.
    /// - Focused domains never silently degrade below their accuracy floor.
    pub fn arbitrate_tick<D: BrokerDomain>(
        &mut self,
        readings: &[AxisReading],
        domains: &mut [D],
        observer_index: &ObserverIndex,
        now: LogicalEpoch,
    ) -> BrokerDecision {
        let mut decision = BrokerDecision::default();

        // Fold duplicate readings per axis conservatively into a fixed-size stack array so a
        // single tick can never advance hysteresis more than once per axis and output is
        // invariant to input ordering.
        let mut folded: [Option<AxisReading>; MAX_BROKER_AXES] = [None; MAX_BROKER_AXES];
        for &reading in readings {
            let idx = reading.axis.index();
            if idx >= MAX_BROKER_AXES {
                continue;
            }
            let clamped =
                AxisReading::new(reading.axis, reading.headroom_q7, reading.wall_or_fault);
            folded[idx] = Some(match folded[idx] {
                None => clamped,
                Some(existing) => AxisReading {
                    axis: existing.axis,
                    headroom_q7: existing.headroom_q7.min(clamped.headroom_q7),
                    wall_or_fault: existing.wall_or_fault || clamped.wall_or_fault,
                },
            });
        }

        for reading in folded.into_iter().flatten() {
            let axis = reading.axis;
            let st = &mut self.axis_states[axis.index()];

            // 1. Update two-axis hysteresis (width deadband x consecutive HoldTicks).
            let enters = reading.wall_or_fault
                || reading.headroom_q7 <= self.policy.pressure_enter_headroom_q7;
            let exits = !reading.wall_or_fault
                && reading.headroom_q7 >= self.policy.pressure_exit_headroom_q7;

            if enters {
                st.under_pressure = true;
                st.pressure_hold = st.pressure_hold.increment();
                st.calm_hold = HoldTicks::ZERO;
            } else if exits {
                st.under_pressure = false;
                st.pressure_hold = HoldTicks::ZERO;
                st.calm_hold = st.calm_hold.increment();
            } else if st.under_pressure {
                // Inside deadband while already under pressure -> remain latched, keep counting.
                st.pressure_hold = st.pressure_hold.increment();
                st.calm_hold = HoldTicks::ZERO;
            } else {
                // Inside deadband while calm -> remain calm, do not advance restoration hold.
                st.calm_hold = HoldTicks::ZERO;
            }

            let state_snap = *st;
            if state_snap.under_pressure {
                if state_snap.pressure_hold.reached(self.policy.evict_hold)
                    && let Some(action) = self.arbitrate_pressured_axis(
                        axis,
                        state_snap.pressure_hold,
                        domains,
                        observer_index,
                        now,
                    )
                {
                    decision.actions.push(action);
                }
            } else if state_snap.calm_hold.reached(self.policy.restore_hold) {
                // Always reset `calm_hold` when a restoration window fires (even if `restore_one`
                // fails or has nothing pending) so failed loads never spin into every-tick retries.
                self.axis_states[axis.index()].calm_hold = HoldTicks::ZERO;
                if let Some(action) = self.arbitrate_calm_axis(axis, domains, observer_index, now) {
                    decision.actions.push(action);
                }
            }
        }

        decision
    }

    fn arbitrate_pressured_axis<D: BrokerDomain>(
        &self,
        axis: AxisId,
        pressure_hold: HoldTicks,
        domains: &mut [D],
        observer_index: &ObserverIndex,
        now: LogicalEpoch,
    ) -> Option<BrokerAction> {
        let axis_bit = axis.bit();

        // Collect all awake domains consuming `axis` and order:
        // 1. Unfocused before focused (`is_focused == false` first)
        // 2. Largest `Delta t` (`ObserverIndex::main_elapsed`) first (farthest from focus)
        // 3. Lowest `DomainId` for determinism.
        let mut candidates: Vec<(usize, bool, u32, DomainId)> = domains
            .iter()
            .enumerate()
            .filter(|(_, d)| (d.axis_mask() & axis_bit) != 0 && !d.is_sleeping())
            .map(|(i, d)| {
                let dt = observer_index.main_elapsed(d.space_id(), now);
                (i, d.is_focused(), dt, d.domain_id())
            })
            .collect();

        if candidates.is_empty() {
            return None;
        }

        candidates.sort_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.3.cmp(&b.3))
        });

        // Step 1: Try sequential 1-slot elastic eviction along the ordered candidates.
        let mut any_must_sleep = false;
        let mut unfocused_must_sleep_indices: Vec<usize> = Vec::new();
        for &(idx, focused, _dt, domain_id) in &candidates {
            match domains[idx].reclaim_one(axis) {
                ReclaimResult::Freed => {
                    return Some(BrokerAction::EvictedElasticSlot { axis, domain_id });
                }
                ReclaimResult::AlreadyAtFloor => {}
                ReclaimResult::MustSleep => {
                    any_must_sleep = true;
                    if !focused {
                        unfocused_must_sleep_indices.push(idx);
                    }
                }
            }
        }

        // Step 2: All matching domains are at their accuracy floor -> put the stalest unfocused
        // domain cleanly to sleep (`Tier2`) once `sleep_hold` is reached, OR before `sleep_hold`
        // put strictly those unfocused domains that explicitly signaled `MustSleep` to sleep.
        let mut any_unfocused_pending_sleep = false;
        let sleep_hold_reached = pressure_hold.reached(self.policy.sleep_hold);
        if sleep_hold_reached {
            for &(idx, focused, _dt, domain_id) in &candidates {
                if !focused && domains[idx].sleep_domain() {
                    return Some(BrokerAction::PutDomainToSleep { axis, domain_id });
                }
            }
        } else if !unfocused_must_sleep_indices.is_empty() {
            for &(idx, focused, _dt, domain_id) in &candidates {
                if !focused
                    && unfocused_must_sleep_indices.contains(&idx)
                    && domains[idx].sleep_domain()
                {
                    return Some(BrokerAction::PutDomainToSleep { axis, domain_id });
                }
            }
            any_unfocused_pending_sleep = candidates.iter().any(|&(idx, focused, _, _)| {
                !focused && !unfocused_must_sleep_indices.contains(&idx)
            });
        } else {
            any_unfocused_pending_sleep = candidates.iter().any(|&(_, focused, _, _)| !focused);
        }
        // Protect the focused domain's 100% floor when no unfocused awake domain can be put to
        // sleep (either none exist or every unfocused candidate declined `sleep_domain()`).
        if !any_unfocused_pending_sleep
            && (pressure_hold.reached(self.policy.sleep_hold) || any_must_sleep)
            && let Some(&(_, _, _, focused_id)) = candidates.iter().find(|c| c.1)
        {
            return Some(BrokerAction::FocusedFloorProtected {
                axis,
                domain_id: focused_id,
            });
        }

        None
    }

    fn arbitrate_calm_axis<D: BrokerDomain>(
        &self,
        axis: AxisId,
        domains: &mut [D],
        observer_index: &ObserverIndex,
        now: LogicalEpoch,
    ) -> Option<BrokerAction> {
        let axis_bit = axis.bit();

        // Restore in reverse priority: focused first, then smallest `Delta t` (most recent), then
        // lowest `DomainId`.
        let mut candidates: Vec<(usize, bool, u32, DomainId)> = domains
            .iter()
            .enumerate()
            .filter(|(_, d)| (d.axis_mask() & axis_bit) != 0)
            .map(|(i, d)| {
                let dt = observer_index.main_elapsed(d.space_id(), now);
                (i, d.is_focused(), dt, d.domain_id())
            })
            .collect();

        candidates.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });

        for &(idx, _focused, _dt, domain_id) in &candidates {
            if domains[idx].restore_one(axis) {
                return Some(BrokerAction::RestoredOneSlot { axis, domain_id });
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observer_index::ObserverChannel;

    #[derive(Debug, Clone)]
    struct MockDomain {
        id: DomainId,
        space: SpaceId,
        mask: u8,
        focused: bool,
        tier: OffloadTier,
        elastic_slots: usize,
        max_elastic_slots: usize,
        floor_intact: bool,
    }

    impl MockDomain {
        fn new(id: u32, space: u32, mask: u8, focused: bool, elastic_slots: usize) -> Self {
            Self {
                id: DomainId(id),
                space: SpaceId(space),
                mask,
                focused,
                tier: OffloadTier::Tier0,
                elastic_slots,
                max_elastic_slots: elastic_slots,
                floor_intact: true,
            }
        }
    }

    impl BrokerDomain for MockDomain {
        fn domain_id(&self) -> DomainId {
            self.id
        }

        fn space_id(&self) -> SpaceId {
            self.space
        }

        fn axis_mask(&self) -> u8 {
            self.mask
        }

        fn current_tier(&self) -> OffloadTier {
            self.tier
        }

        fn is_focused(&self) -> bool {
            self.focused
        }

        fn is_sleeping(&self) -> bool {
            self.tier == OffloadTier::Tier2
        }

        fn reclaim_one(&mut self, axis: AxisId) -> ReclaimResult {
            if (self.mask & axis.bit()) == 0 || self.is_sleeping() {
                return ReclaimResult::AlreadyAtFloor;
            }
            if self.elastic_slots > 0 {
                self.elastic_slots -= 1;
                if self.tier == OffloadTier::Tier0 {
                    self.tier = self.tier.offload_next();
                }
                ReclaimResult::Freed
            } else {
                ReclaimResult::AlreadyAtFloor
            }
        }

        fn sleep_domain(&mut self) -> bool {
            if self.is_sleeping() {
                return false;
            }
            self.elastic_slots = 0;
            self.tier = OffloadTier::Tier2;
            true
        }

        fn restore_one(&mut self, axis: AxisId) -> bool {
            if (self.mask & axis.bit()) == 0 {
                return false;
            }
            if self.is_sleeping() {
                self.tier = OffloadTier::Tier1;
                return true;
            }
            if self.elastic_slots < self.max_elastic_slots {
                self.elastic_slots += 1;
                if self.elastic_slots == self.max_elastic_slots {
                    self.tier = OffloadTier::Tier0;
                }
                return true;
            }
            false
        }
    }

    #[test]
    fn three_domain_contention_respects_axis_mask_hysteresis_and_focused_floor() {
        let axis0 = AxisId::new(0).unwrap();
        let axis1 = AxisId::new(1).unwrap();
        let axis2 = AxisId::new(2).unwrap();
        assert!(AxisId::new(8).is_none());
        assert!(OffloadTier::Tier0.can_offload_to(OffloadTier::Tier1));
        assert!(OffloadTier::Tier1.can_offload_to(OffloadTier::Tier2));
        assert!(!OffloadTier::Tier2.can_offload_to(OffloadTier::Tier0));

        let policy = BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(2),
            sleep_hold: HoldTicks::new(4),
            restore_hold: HoldTicks::new(2),
        };
        let mut broker = ResourceBroker::new(policy).expect("valid policy");

        let mut obs = ObserverIndex::new(8, 8);
        let ch0 = ObserverChannel::new(0).unwrap();
        // DomainA (space 0, focused): newest (epoch 100), Axis0 only.
        // DomainB (space 1, unfocused): older (epoch 40), Axis0 only.
        // DomainC (space 2, unfocused): oldest (epoch 10), Axis1 | Axis2 only.
        obs.record_observation(SpaceId(0), ch0, LogicalEpoch::new(100));
        obs.record_observation(SpaceId(1), ch0, LogicalEpoch::new(40));
        obs.record_observation(SpaceId(2), ch0, LogicalEpoch::new(10));

        let mut domains = [
            MockDomain::new(1, 0, axis0.bit(), true, 1),
            MockDomain::new(2, 1, axis0.bit(), false, 1),
            MockDomain::new(3, 2, axis1.bit() | axis2.bit(), false, 2),
        ];
        let now = LogicalEpoch::new(120);

        // Scenario 1: Momentary 1-tick spike on Axis0 is ignored by `evict_hold = 2`.
        let d_spike = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 20, true)],
            &mut domains,
            &obs,
            now,
        );
        assert!(d_spike.actions.is_empty());
        assert_eq!(domains[1].elastic_slots, 1);

        // Immediate recovery clears pressure_hold without any eviction.
        let d_recover = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 100, false)],
            &mut domains,
            &obs,
            now,
        );
        assert!(d_recover.actions.is_empty());
        assert_eq!(broker.axis_state(axis0).pressure_hold, HoldTicks::ZERO);

        // Scenario 2: Sustained Axis0 pressure evicts DomainB's elastic slot first (oldest on
        // Axis0), leaves DomainC (Axis1 | Axis2) 100% untouched, and stops after 1 slot.
        let _ = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 30, false)],
            &mut domains,
            &obs,
            now,
        ); // hold = 1
        let d_evict = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 30, false)],
            &mut domains,
            &obs,
            now,
        ); // hold = 2 -> evict 1 elastic slot from DomainB
        assert_eq!(
            d_evict.actions,
            vec![BrokerAction::EvictedElasticSlot {
                axis: axis0,
                domain_id: DomainId(2),
            }]
        );
        assert_eq!(domains[0].elastic_slots, 1);
        assert_eq!(domains[1].elastic_slots, 0);
        assert_eq!(domains[2].elastic_slots, 2); // Disjoint axis_mask completely untouched!

        // Scenario 3: Axis1 pressure targets ONLY DomainC, never touching DomainA or DomainB.
        let _ = broker.arbitrate_tick(
            &[AxisReading::new(axis1, 16, true)],
            &mut domains,
            &obs,
            now,
        );
        let d_axis1 = broker.arbitrate_tick(
            &[AxisReading::new(axis1, 16, true)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            d_axis1.actions,
            vec![BrokerAction::EvictedElasticSlot {
                axis: axis1,
                domain_id: DomainId(3),
            }]
        );
        assert_eq!(domains[2].elastic_slots, 1);
        assert_eq!(domains[0].elastic_slots, 1);

        // Scenario 4: Exogenous load on Axis0 pushes through elastic slots to accuracy floor:
        // hold=3 frees DomainA's elastic slot; hold=4 puts unfocused DomainB to sleep (Tier2),
        // preserving focused DomainA's 100% accuracy floor.
        let d_h3 = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 10, true)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            d_h3.actions,
            vec![BrokerAction::EvictedElasticSlot {
                axis: axis0,
                domain_id: DomainId(1),
            }]
        );
        assert_eq!(domains[0].elastic_slots, 0);

        let d_h4 = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 10, true)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            d_h4.actions,
            vec![BrokerAction::PutDomainToSleep {
                axis: axis0,
                domain_id: DomainId(2),
            }]
        );
        assert!(domains[1].is_sleeping());
        assert_eq!(domains[1].current_tier(), OffloadTier::Tier2);
        assert!(!domains[0].is_sleeping());
        assert!(domains[0].floor_intact);

        // Continued extreme load with only focused DomainA awake reports FocusedFloorProtected
        // instead of degrading DomainA's accuracy floor.
        let d_h5 =
            broker.arbitrate_tick(&[AxisReading::new(axis0, 0, true)], &mut domains, &obs, now);
        assert_eq!(
            d_h5.actions,
            vec![BrokerAction::FocusedFloorProtected {
                axis: axis0,
                domain_id: DomainId(1),
            }]
        );

        // Sustained calm restores one slot at a time (focused DomainA first, then wakes DomainB).
        let _ = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 120, false)],
            &mut domains,
            &obs,
            now,
        );
        let d_rest1 = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 120, false)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            d_rest1.actions,
            vec![BrokerAction::RestoredOneSlot {
                axis: axis0,
                domain_id: DomainId(1),
            }]
        );
        assert_eq!(domains[0].elastic_slots, 1);
        assert_eq!(domains[0].current_tier(), OffloadTier::Tier0);

        // Next calm hold window wakes DomainB one step (Tier2 -> Tier1).
        let _ = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 120, false)],
            &mut domains,
            &obs,
            now,
        );
        let d_rest2 = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 120, false)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            d_rest2.actions,
            vec![BrokerAction::RestoredOneSlot {
                axis: axis0,
                domain_id: DomainId(2),
            }]
        );
        assert!(!domains[1].is_sleeping());
        assert_eq!(domains[1].current_tier(), OffloadTier::Tier1);
    }

    #[test]
    fn broker_policy_rejects_invalid_deadband_or_zero_holds() {
        let bad_deadband = BrokerPolicy {
            pressure_enter_headroom_q7: 90,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(1),
            sleep_hold: HoldTicks::new(2),
            restore_hold: HoldTicks::new(1),
        };
        assert!(ResourceBroker::new(bad_deadband).is_none());

        let bad_holds = BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(3),
            sleep_hold: HoldTicks::new(2),
            restore_hold: HoldTicks::new(1),
        };
        assert!(ResourceBroker::new(bad_holds).is_none());

        // Direct BoundBank -> AxisReading integration check.
        let specs = [
            liminika_kernel::PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
            liminika_kernel::PhysicalBoundSpec::new(20_000, 1_000, 2, 16, 40),
        ];
        let mut bank = BoundBank::new(specs, [8_000, 8_000]).unwrap();
        let _ = bank.observe_all(&[32_000, 8_000], &[false, false]);
        let r0 = AxisReading::from_bound_bank(&bank, AxisId::new(0).unwrap()).unwrap();
        let r1 = AxisReading::from_bound_bank(&bank, AxisId::new(1).unwrap()).unwrap();
        assert!(r0.wall_or_fault);
        assert!(r0.headroom_q7 < Q7_UNIT);
        assert!(!r1.wall_or_fault);
        assert_eq!(r1.headroom_q7, Q7_UNIT);
        assert!(AxisReading::from_bound_bank(&bank, AxisId::new(2).unwrap()).is_none());
    }

    #[test]
    fn broker_waits_for_sleep_hold_before_reporting_focused_floor_protected() {
        let policy = BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(1),
            sleep_hold: HoldTicks::new(3),
            restore_hold: HoldTicks::new(2),
        };
        let mut broker = ResourceBroker::new(policy).expect("valid policy");
        let axis0 = AxisId::new(0).unwrap();
        let mut obs = ObserverIndex::new(8, 8);
        let ch0 = ObserverChannel::new(0).unwrap();
        obs.record_observation(SpaceId(0), ch0, LogicalEpoch::new(10));
        obs.record_observation(SpaceId(1), ch0, LogicalEpoch::new(2));
        let now = LogicalEpoch::new(10);

        // Both focused and unfocused domains are already at their accuracy floor (0 elastic slots).
        let mut domains = vec![
            MockDomain::new(1, 0, axis0.bit(), true, 0),
            MockDomain::new(2, 1, axis0.bit(), false, 0),
        ];

        // Ticks 1 and 2 (< sleep_hold=3): unfocused domain is still awake awaiting sleep_hold,
        // so broker must NOT prematurely report FocusedFloorProtected.
        for _ in 0..2 {
            let dec = broker.arbitrate_tick(
                &[AxisReading::new(axis0, 20, false)],
                &mut domains,
                &obs,
                now,
            );
            assert!(
                dec.actions.is_empty(),
                "expected no premature action before sleep_hold, got {:?}",
                dec.actions
            );
        }

        // Tick 3 (== sleep_hold): puts unfocused domain to sleep cleanly.
        let dec3 = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 20, false)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            dec3.actions,
            vec![BrokerAction::PutDomainToSleep {
                axis: axis0,
                domain_id: DomainId(2),
            }]
        );
        assert!(domains[1].is_sleeping());

        // Tick 4: no unfocused awake domain remains -> now emits FocusedFloorProtected.
        let dec4 = broker.arbitrate_tick(
            &[AxisReading::new(axis0, 20, false)],
            &mut domains,
            &obs,
            now,
        );
        assert_eq!(
            dec4.actions,
            vec![BrokerAction::FocusedFloorProtected {
                axis: axis0,
                domain_id: DomainId(1),
            }]
        );
    }

    #[test]
    fn duplicate_axis_readings_in_single_tick_fold_conservatively_and_order_invariantly() {
        let policy = BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(2),
            sleep_hold: HoldTicks::new(3),
            restore_hold: HoldTicks::new(2),
        };
        let axis0 = AxisId::new(0).unwrap();
        let axis1 = AxisId::new(1).unwrap();
        let mut obs = ObserverIndex::new(8, 8);
        let ch0 = ObserverChannel::new(0).unwrap();
        obs.record_observation(SpaceId(0), ch0, LogicalEpoch::new(10));
        obs.record_observation(SpaceId(1), ch0, LogicalEpoch::new(2));
        let now = LogicalEpoch::new(10);

        // 5 duplicate spike readings on Axis0 within one tick must advance pressure_hold by
        // strictly 1 tick and must NOT bypass evict_hold = 2.
        let mut broker = ResourceBroker::new(policy).expect("valid policy");
        let mut domains = vec![
            MockDomain::new(1, 0, axis0.bit(), true, 1),
            MockDomain::new(2, 1, axis0.bit(), false, 1),
        ];
        let dup_spikes = [
            AxisReading::new(axis0, 120, false),
            AxisReading::new(axis0, 25, false),
            AxisReading::new(axis0, 10, true),
            AxisReading::new(axis0, 90, false),
            AxisReading::new(axis0, 5, false),
        ];
        let dec1 = broker.arbitrate_tick(&dup_spikes, &mut domains, &obs, now);
        assert!(dec1.actions.is_empty());
        assert_eq!(broker.axis_state(axis0).pressure_hold, HoldTicks::new(1));
        assert!(broker.axis_state(axis0).under_pressure);
        assert_eq!(domains[1].elastic_slots, 1);

        // Permuting reading order across axes and duplicate entries yields identical decisions.
        let mut b_fwd = ResourceBroker::new(policy).expect("valid policy");
        let mut b_rev = ResourceBroker::new(policy).expect("valid policy");
        let mut d_fwd = vec![
            MockDomain::new(1, 0, axis0.bit(), false, 1),
            MockDomain::new(2, 1, axis1.bit(), false, 1),
        ];
        let mut d_rev = d_fwd.clone();

        let fwd_readings = [
            AxisReading::new(axis0, 110, false),
            AxisReading::new(axis0, 20, false),
            AxisReading::new(axis1, 100, false),
            AxisReading::new(axis1, 10, true),
        ];
        let rev_readings = [
            AxisReading::new(axis1, 10, true),
            AxisReading::new(axis0, 20, false),
            AxisReading::new(axis1, 100, false),
            AxisReading::new(axis0, 110, false),
        ];

        for _ in 0..2 {
            let out_fwd = b_fwd.arbitrate_tick(&fwd_readings, &mut d_fwd, &obs, now);
            let out_rev = b_rev.arbitrate_tick(&rev_readings, &mut d_rev, &obs, now);
            assert_eq!(out_fwd, out_rev);
            assert_eq!(b_fwd.axis_state(axis0), b_rev.axis_state(axis0));
            assert_eq!(b_fwd.axis_state(axis1), b_rev.axis_state(axis1));
        }
        assert_eq!(d_fwd[0].elastic_slots, 0);
        assert_eq!(d_fwd[1].elastic_slots, 0);
    }

    #[test]
    fn broker_resets_calm_hold_on_restore_failure_and_handles_must_sleep_and_declined_sleep() {
        struct CustomDomain {
            id: DomainId,
            space: SpaceId,
            mask: u8,
            focused: bool,
            sleeping: bool,
            force_must_sleep: bool,
            allow_sleep: bool,
            restore_attempts: usize,
        }

        impl BrokerDomain for CustomDomain {
            fn domain_id(&self) -> DomainId {
                self.id
            }
            fn space_id(&self) -> SpaceId {
                self.space
            }
            fn axis_mask(&self) -> u8 {
                self.mask
            }
            fn current_tier(&self) -> OffloadTier {
                if self.sleeping {
                    OffloadTier::Tier2
                } else {
                    OffloadTier::Tier1
                }
            }
            fn is_focused(&self) -> bool {
                self.focused
            }
            fn is_sleeping(&self) -> bool {
                self.sleeping
            }
            fn reclaim_one(&mut self, _axis: AxisId) -> ReclaimResult {
                if self.force_must_sleep {
                    ReclaimResult::MustSleep
                } else {
                    ReclaimResult::AlreadyAtFloor
                }
            }
            fn sleep_domain(&mut self) -> bool {
                if self.allow_sleep && !self.focused && !self.sleeping {
                    self.sleeping = true;
                    true
                } else {
                    false
                }
            }
            fn restore_one(&mut self, _axis: AxisId) -> bool {
                self.restore_attempts += 1;
                false
            }
        }

        let policy = BrokerPolicy {
            pressure_enter_headroom_q7: 40,
            pressure_exit_headroom_q7: 80,
            evict_hold: HoldTicks::new(1),
            sleep_hold: HoldTicks::new(4),
            restore_hold: HoldTicks::new(3),
        };
        let axis0 = AxisId::new(0).unwrap();
        let mut obs = ObserverIndex::new(4, 4);
        obs.record_macro_activity(SpaceId(0), LogicalEpoch::new(10));
        obs.record_macro_activity(SpaceId(1), LogicalEpoch::new(2));
        let now = LogicalEpoch::new(10);

        // 1. Failing restore_one must reset calm_hold (pacing retries to once per restore_hold=3).
        let mut b_calm = ResourceBroker::new(policy).unwrap();
        let mut d_fail = [CustomDomain {
            id: DomainId(1),
            space: SpaceId(0),
            mask: axis0.bit(),
            focused: true,
            sleeping: false,
            force_must_sleep: false,
            allow_sleep: false,
            restore_attempts: 0,
        }];
        for _ in 0..6 {
            let _ = b_calm.arbitrate_tick(
                &[AxisReading::new(axis0, 120, false)],
                &mut d_fail,
                &obs,
                now,
            );
        }
        assert_eq!(d_fail[0].restore_attempts, 2);

        // 2. Unfocused MustSleep sleeps immediately before sleep_hold=4.
        let mut b_ms = ResourceBroker::new(policy).unwrap();
        let mut d_ms = [
            CustomDomain {
                id: DomainId(1),
                space: SpaceId(0),
                mask: axis0.bit(),
                focused: true,
                sleeping: false,
                force_must_sleep: false,
                allow_sleep: false,
                restore_attempts: 0,
            },
            CustomDomain {
                id: DomainId(2),
                space: SpaceId(1),
                mask: axis0.bit(),
                focused: false,
                sleeping: false,
                force_must_sleep: true,
                allow_sleep: true,
                restore_attempts: 0,
            },
        ];
        let dec_ms =
            b_ms.arbitrate_tick(&[AxisReading::new(axis0, 10, true)], &mut d_ms, &obs, now);
        assert_eq!(
            dec_ms.actions,
            vec![BrokerAction::PutDomainToSleep {
                axis: axis0,
                domain_id: DomainId(2),
            }]
        );

        // 3. When unfocused declines sleep_domain(), broker still protects focused floor.
        let mut b_decl = ResourceBroker::new(policy).unwrap();
        let mut d_decl = [
            CustomDomain {
                id: DomainId(1),
                space: SpaceId(0),
                mask: axis0.bit(),
                focused: true,
                sleeping: false,
                force_must_sleep: false,
                allow_sleep: false,
                restore_attempts: 0,
            },
            CustomDomain {
                id: DomainId(2),
                space: SpaceId(1),
                mask: axis0.bit(),
                focused: false,
                sleeping: false,
                force_must_sleep: false,
                allow_sleep: false,
                restore_attempts: 0,
            },
        ];
        let mut last = BrokerDecision::default();
        for _ in 0..4 {
            last =
                b_decl.arbitrate_tick(&[AxisReading::new(axis0, 10, true)], &mut d_decl, &obs, now);
        }
        assert_eq!(
            last.actions,
            vec![BrokerAction::FocusedFloorProtected {
                axis: axis0,
                domain_id: DomainId(1),
            }]
        );

        // 4. Before `sleep_hold`, only the specific unfocused domain that returned `MustSleep`
        //    may be put to sleep; a staler unfocused `AlreadyAtFloor` peer must remain awake.
        let mut obs_multi = ObserverIndex::new(3, 8);
        let _ = obs_multi.record_macro_activity(SpaceId(0), LogicalEpoch::new(100));
        let _ = obs_multi.record_macro_activity(SpaceId(1), LogicalEpoch::new(1)); // dt = 99
        let _ = obs_multi.record_macro_activity(SpaceId(2), LogicalEpoch::new(90)); // dt = 10
        let now_multi = LogicalEpoch::new(100);
        let mut b_target = ResourceBroker::new(policy).unwrap();
        let mut d_target = [
            CustomDomain {
                id: DomainId(1),
                space: SpaceId(0),
                mask: axis0.bit(),
                focused: true,
                sleeping: false,
                force_must_sleep: false,
                allow_sleep: false,
                restore_attempts: 0,
            },
            CustomDomain {
                id: DomainId(2),
                space: SpaceId(1),
                mask: axis0.bit(),
                focused: false,
                sleeping: false,
                force_must_sleep: false, // AlreadyAtFloor, staler (dt = 99)
                allow_sleep: true,
                restore_attempts: 0,
            },
            CustomDomain {
                id: DomainId(3),
                space: SpaceId(2),
                mask: axis0.bit(),
                focused: false,
                sleeping: false,
                force_must_sleep: true, // MustSleep, fresher (dt = 10)
                allow_sleep: true,
                restore_attempts: 0,
            },
        ];
        let dec_target = b_target.arbitrate_tick(
            &[AxisReading::new(axis0, 10, true)],
            &mut d_target,
            &obs_multi,
            now_multi,
        );
        assert_eq!(
            dec_target.actions,
            vec![BrokerAction::PutDomainToSleep {
                axis: axis0,
                domain_id: DomainId(3),
            }]
        );
        assert!(
            !d_target[1].sleeping,
            "staler AlreadyAtFloor peer must stay awake"
        );
        assert!(d_target[2].sleeping, "MustSleep domain must sleep");
    }
}
