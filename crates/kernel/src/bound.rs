// name: crates/kernel/src/bound.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Two-clock finiteness separation:
//! 1. **Turn-cadence continuous physical bound** ([`PhysicalBoundSpec`] + [`ResourceBound`]):
//!    tracks continuous load EMA (`Q0.15`), headroom contraction (`Q0.7`), scarcity deficit, and
//!    irreversible action gating. External hardware/domain specs must be injected explicitly (no
//!    hypothetical `STANDARD` preset exists).
//! 2. **Chain-cadence discrete exploration budget** ([`StepBudget`]):
//!    strictly distinct type governing per-chain discrete search/retreat steps so chain budgets
//!    cannot leak stale counts across turns or alias turn-cadence physical bounds.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::size_of;

use liminika_liminal::{Q7_SHIFT, Q7_UNIT, Q15_UNIT};

use crate::invariants::{
    BOUND_FLAG_FAULT, BOUND_FLAG_FLOOR, BOUND_FLAG_WALL, BOUND_KNOWN_FLAGS, BUDGET_FLAG_EXHAUSTED,
    EMA_SHIFT_MAX, MAX_ENSEMBLE_K, POD_SIZE_PHYSICAL_BOUND_SPEC, POD_SIZE_RESOURCE_BOUND,
    POD_SIZE_STEP_BUDGET, Q15_TO_Q7_SHIFT, RESOURCE_BOUND_RESERVED_LEN,
};

// ===================================================================
// 1. Turn-Cadence Continuous Physical Bound (`PhysicalBoundSpec` + `ResourceBound`)
// ===================================================================

/// Immutable 8-byte (`#[repr(C)]`, zero implicit padding) external physical bound specification.
///
/// Intentionally does not implement `Default` or expose any hardcoded `STANDARD` preset: callers
/// must inject real domain or hardware ceilings and floors explicitly.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysicalBoundSpec {
    /// Upper load ceiling in Q0.15 (`0..=32768`) above which headroom contracts.
    pub ceiling_q15: u16,
    /// Lower load floor in Q0.15 (`0..=ceiling_q15`) below which deficit rises.
    pub floor_q15: u16,
    /// Integer EMA shift (`1..=6`, guaranteed `±1 LSB` progress toward sample).
    pub ema_shift: u8,
    /// Calm headroom recovery step per turn in Q0.7 (`1..=128`).
    pub recovery_q7: u8,
    /// Minimum Q0.7 headroom required to authorize irreversible actions (`0..=128`).
    pub min_headroom_q7: u8,
    /// Explicit zero-initialized reserved byte.
    pub reserved: u8,
}

impl PhysicalBoundSpec {
    /// Constructs an externally injected [`PhysicalBoundSpec`].
    #[inline(always)]
    #[must_use]
    pub const fn new(
        ceiling_q15: u16,
        floor_q15: u16,
        ema_shift: u8,
        recovery_q7: u8,
        min_headroom_q7: u8,
    ) -> Self {
        Self {
            ceiling_q15,
            floor_q15,
            ema_shift,
            recovery_q7,
            min_headroom_q7,
            reserved: 0,
        }
    }

    /// Validates parameter ranges fail-closed.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        (self.ceiling_q15 <= Q15_UNIT)
            & (self.floor_q15 <= self.ceiling_q15)
            & (self.ema_shift >= 1)
            & (self.ema_shift <= EMA_SHIFT_MAX)
            & (self.recovery_q7 >= 1)
            & (self.recovery_q7 <= Q7_UNIT)
            & (self.min_headroom_q7 <= Q7_UNIT)
            & (self.reserved == 0)
    }
}

/// Compact 8-byte (`#[repr(C)]`, zero implicit padding) turn-cadence continuous physical bound.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResourceBound {
    /// Integer EMA baseline of observed load in Q0.15 (`0..=32768`).
    pub baseline_q15: u16,
    /// Current physical headroom in Q0.7 (`0..=128`; `128` = full capacity, `0` = exhausted).
    pub headroom_q7: u8,
    /// Current scarcity/deficit magnitude in Q0.7 (`0..=128`).
    pub deficit_q7: u8,
    /// Consecutive turns breaching the upper ceiling (`0..=255`).
    pub breach_streak: u8,
    /// Bitwise OR of `BOUND_FLAG_*` status bits.
    pub status_flags: u8,
    /// Explicit zero-initialized reserved bytes.
    pub reserved: [u8; RESOURCE_BOUND_RESERVED_LEN],
}

impl Default for ResourceBound {
    #[inline(always)]
    fn default() -> Self {
        Self::new(0)
    }
}

impl ResourceBound {
    /// Constructs a fresh full-headroom [`ResourceBound`] seeded at `initial_baseline_q15`.
    #[inline(always)]
    #[must_use]
    pub const fn new(initial_baseline_q15: u16) -> Self {
        let clamped = if initial_baseline_q15 > Q15_UNIT {
            Q15_UNIT
        } else {
            initial_baseline_q15
        };
        Self {
            baseline_q15: clamped,
            headroom_q7: Q7_UNIT,
            deficit_q7: 0,
            breach_streak: 0,
            status_flags: 0,
            reserved: [0; RESOURCE_BOUND_RESERVED_LEN],
        }
    }

    /// Returns `true` when every member obeys exact fixed-point, flag, fault-latch, and reserved
    /// invariants (`baseline <= Q15_UNIT`, `headroom/deficit <= Q7_UNIT`, zero unknown flags or
    /// reserved bytes, and `headroom_q7 == 0` whenever `BOUND_FLAG_FAULT` is latched).
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        let fault_ok = (self.status_flags & BOUND_FLAG_FAULT) == 0 || self.headroom_q7 == 0;
        (self.baseline_q15 <= Q15_UNIT)
            & (self.headroom_q7 <= Q7_UNIT)
            & (self.deficit_q7 <= Q7_UNIT)
            & ((self.status_flags & !BOUND_KNOWN_FLAGS) == 0)
            & (self.reserved[0] == 0)
            & (self.reserved[1] == 0)
            & fault_ok
    }

    /// Updates continuous EMA baseline, headroom contraction, and deficit from one turn sample.
    ///
    /// Invalid `spec` or `fault == true` latches fail-closed (`headroom_q7 = 0`, `BOUND_FLAG_FAULT`).
    #[inline]
    pub const fn observe_load(&mut self, spec: PhysicalBoundSpec, sample_q15: u16, fault: bool) {
        if fault || !spec.is_valid() {
            self.headroom_q7 = 0;
            self.status_flags |= BOUND_FLAG_FAULT;
            return;
        }
        self.status_flags &= !(BOUND_FLAG_WALL | BOUND_FLAG_FLOOR | BOUND_FLAG_FAULT);

        let sample = if sample_q15 > Q15_UNIT {
            Q15_UNIT
        } else {
            sample_q15
        };

        // Guaranteed `±1 LSB` integer EMA step toward `sample`.
        if sample > self.baseline_q15 {
            let diff = sample - self.baseline_q15;
            let shifted = diff >> spec.ema_shift;
            let step = if shifted == 0 { 1 } else { shifted };
            self.baseline_q15 = self.baseline_q15.saturating_add(step);
        } else if sample < self.baseline_q15 {
            let diff = self.baseline_q15 - sample;
            let shifted = diff >> spec.ema_shift;
            let step = if shifted == 0 { 1 } else { shifted };
            self.baseline_q15 = self.baseline_q15.saturating_sub(step);
        }

        if sample > spec.ceiling_q15 {
            let over = sample - spec.ceiling_q15;
            let raw_drop = (over >> Q15_TO_Q7_SHIFT) as u8;
            let drop = if raw_drop == 0 { 1 } else { raw_drop };
            self.headroom_q7 = self.headroom_q7.saturating_sub(drop);
            self.deficit_q7 = 0;
            self.breach_streak = self.breach_streak.saturating_add(1);
            self.status_flags |= BOUND_FLAG_WALL;
        } else if sample < spec.floor_q15 {
            let under = spec.floor_q15 - sample;
            let raw_def = (under >> Q15_TO_Q7_SHIFT) as u8;
            let def = if raw_def == 0 { 1 } else { raw_def };
            let next_def = self.deficit_q7.saturating_add(def);
            self.deficit_q7 = if next_def > Q7_UNIT {
                Q7_UNIT
            } else {
                next_def
            };
            self.breach_streak = 0;
            self.status_flags |= BOUND_FLAG_FLOOR;
        } else {
            let recovered = self.headroom_q7.saturating_add(spec.recovery_q7);
            self.headroom_q7 = if recovered > Q7_UNIT {
                Q7_UNIT
            } else {
                recovered
            };
            self.deficit_q7 = self.deficit_q7.saturating_sub(spec.recovery_q7);
            self.breach_streak = 0;
        }
    }

    /// Returns `true` iff this bound permits an irreversible action (no fault, no ceiling breach,
    /// and headroom at or above `spec.min_headroom_q7`).
    #[inline(always)]
    #[must_use]
    pub const fn permit_irreversible(self, spec: PhysicalBoundSpec) -> bool {
        spec.is_valid()
            && (self.status_flags & (BOUND_FLAG_WALL | BOUND_FLAG_FAULT)) == 0
            && self.headroom_q7 >= spec.min_headroom_q7
    }

    /// Returns `true` when an upper ceiling breach or fault is active.
    #[inline(always)]
    #[must_use]
    pub const fn is_wall_or_fault(self) -> bool {
        (self.status_flags & (BOUND_FLAG_WALL | BOUND_FLAG_FAULT)) != 0
    }

    /// Proportionally scales ensemble width `max_k` (`1..=MAX_ENSEMBLE_K`) strictly from linear
    /// Q0.7 headroom (`(headroom_q7 * cap) >> Q7_SHIFT`, clamped to `1..=cap`; zero empirical ladders).
    #[inline(always)]
    #[must_use]
    pub const fn scale_width(self, max_k: u8) -> u8 {
        let cap = if max_k == 0 {
            1
        } else if max_k > MAX_ENSEMBLE_K {
            MAX_ENSEMBLE_K
        } else {
            max_k
        };
        if (self.status_flags & BOUND_FLAG_FAULT) != 0 || self.headroom_q7 == 0 {
            return 1;
        }
        let scaled = (((self.headroom_q7 as u16) * (cap as u16)) >> Q7_SHIFT) as u8;
        if scaled == 0 {
            1
        } else if scaled > cap {
            cap
        } else {
            scaled
        }
    }

    /// Conservative fractal headroom composition across two bounds (`min`).
    #[inline(always)]
    #[must_use]
    pub const fn merge_headroom(a: Self, b: Self) -> u8 {
        if a.headroom_q7 < b.headroom_q7 {
            a.headroom_q7
        } else {
            b.headroom_q7
        }
    }

    /// Conservative fractal deficit composition across two bounds (`max`).
    #[inline(always)]
    #[must_use]
    pub const fn merge_deficit(a: Self, b: Self) -> u8 {
        if a.deficit_q7 > b.deficit_q7 {
            a.deficit_q7
        } else {
            b.deficit_q7
        }
    }

    /// Folds `(min_headroom_q7, max_deficit_q7, any_wall_or_fault)` across any slice of bounds.
    #[inline]
    #[must_use]
    pub const fn fold_bank(bounds: &[Self]) -> (u8, u8, bool) {
        let mut min_hr = Q7_UNIT;
        let mut max_def = 0u8;
        let mut breached = false;
        let mut i = 0usize;
        while i < bounds.len() {
            let b = bounds[i];
            if b.headroom_q7 < min_hr {
                min_hr = b.headroom_q7;
            }
            if b.deficit_q7 > max_def {
                max_def = b.deficit_q7;
            }
            if b.is_wall_or_fault() {
                breached = true;
            }
            i += 1;
        }
        (min_hr, max_def, breached)
    }
}

// ===================================================================
// 2. Chain-Cadence Discrete Exploration Budget (`StepBudget`, 4 B)
// ===================================================================

/// Compact 4-byte (`#[repr(C)]`, zero implicit padding) discrete budget governing one exploration
/// or upward-retreat chain.
///
/// Intentionally a distinct type from [`ResourceBound`] so chain-cadence step counters can never
/// be aliased with turn-cadence physical resource limits or forgotten across turns.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct StepBudget {
    /// Hard discrete limit for this chain (`0` = zero steps permitted).
    pub limit: u8,
    /// Discrete units consumed so far in this chain (`0..=limit`).
    pub used: u8,
    /// Bitwise OR of `BUDGET_FLAG_*` indicators.
    pub status_flags: u8,
    /// Explicit zero-initialized reserved byte.
    pub reserved: u8,
}

impl StepBudget {
    /// Creates a fresh chain-scoped [`StepBudget`] with `limit` discrete units.
    #[inline(always)]
    #[must_use]
    pub const fn new(limit: u8) -> Self {
        Self {
            limit,
            used: 0,
            status_flags: if limit == 0 { BUDGET_FLAG_EXHAUSTED } else { 0 },
            reserved: 0,
        }
    }

    /// Attempts to consume `1` discrete unit, returning `true` on success or `false` when exhausted.
    #[inline(always)]
    #[must_use]
    pub const fn try_consume(&mut self) -> bool {
        if self.used >= self.limit {
            self.status_flags |= BUDGET_FLAG_EXHAUSTED;
            return false;
        }
        self.used += 1;
        if self.used >= self.limit {
            self.status_flags |= BUDGET_FLAG_EXHAUSTED;
        }
        true
    }

    /// Returns remaining discrete units before hitting `limit`.
    #[inline(always)]
    #[must_use]
    pub const fn remaining(self) -> u8 {
        self.limit.saturating_sub(self.used)
    }

    /// Returns `true` when zero units remain.
    #[inline(always)]
    #[must_use]
    pub const fn is_exhausted(self) -> bool {
        self.used >= self.limit
    }

    /// Resets consumed units to `0` for a new chain with the same `limit`.
    #[inline(always)]
    pub const fn reset(&mut self) {
        self.used = 0;
        self.status_flags = if self.limit == 0 {
            BUDGET_FLAG_EXHAUSTED
        } else {
            0
        };
    }
}

const _: () = {
    assert!(size_of::<PhysicalBoundSpec>() == POD_SIZE_PHYSICAL_BOUND_SPEC);
    assert!(size_of::<ResourceBound>() == POD_SIZE_RESOURCE_BOUND);
    assert!(size_of::<StepBudget>() == POD_SIZE_STEP_BUDGET);
};

#[cfg(test)]
mod tests {
    use core::mem::offset_of;

    use super::*;

    #[test]
    fn two_clock_layouts_and_linear_width_scaling() {
        assert_eq!(offset_of!(PhysicalBoundSpec, ceiling_q15), 0);
        assert_eq!(offset_of!(PhysicalBoundSpec, min_headroom_q7), 6);
        assert_eq!(offset_of!(ResourceBound, baseline_q15), 0);
        assert_eq!(offset_of!(ResourceBound, headroom_q7), 2);
        assert_eq!(offset_of!(StepBudget, limit), 0);
        assert_eq!(offset_of!(StepBudget, used), 1);

        let spec = PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32);
        assert!(spec.is_valid());

        let mut bound = ResourceBound::new(8_192);
        assert_eq!(bound.scale_width(4), 4);
        assert!(bound.permit_irreversible(spec));

        // Spike above ceiling contracts headroom and blocks irreversible action.
        bound.observe_load(spec, 32_768, false);
        assert!(bound.is_wall_or_fault());
        assert!(!bound.permit_irreversible(spec));
        assert!(bound.headroom_q7 < Q7_UNIT);
        assert_eq!(bound.scale_width(4), 3);

        // Chain-scoped StepBudget is independently consumed and bounded.
        let mut budget = StepBudget::new(2);
        assert!(budget.try_consume());
        assert_eq!(budget.remaining(), 1);
        assert!(budget.try_consume());
        assert!(budget.is_exhausted());
        assert!(!budget.try_consume());
        budget.reset();
        assert_eq!(budget.remaining(), 2);
    }
}
