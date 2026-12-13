// name: crates/kernel/src/trace.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure integer consumptive energy trace ([`EnergyTrace`]) and half-life age attenuation
//! ([`attenuate_by_age`]).
//!
//! Guarantees two universal laws with `0 alloc` and `0 float`:
//! - **Non-stalling evaporation**: every call to [`EnergyTrace::evaporate`] reduces `level_q7`
//!   by at least `-1 LSB` when above `floor_q7` (no right-shift stalling).
//! - **Energy conservation**: every call to [`EnergyTrace::emit_and_consume`] deducts
//!   `max(emit_cost_q7, 1)` upon firing, preventing self-oscillation without external input.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::{align_of, size_of};

use liminika_liminal::{AgeEpochs, Q7_MAX, Q7_UNIT};

use crate::invariants::{
    DECAY_SHIFT_MAX, HALF_LIFE_SHIFT_MAX, HALVING_ZERO_CAP, POD_SIZE_ENERGY_TRACE,
};

/// Compact 4-byte (`#[repr(C)]`, zero implicit padding) pure-integer consumptive decay trace.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct EnergyTrace {
    /// Current trace level in Q0.7 (`0..=127`).
    pub level_q7: u8,
    /// Protected lower floor in Q0.7 (`0..=127`, never undercut by evaporation or consumption).
    pub floor_q7: u8,
    /// Saturating count of positive depositions.
    pub deposit_count: u8,
    /// Saturating count of consumptive emissions.
    pub emit_count: u8,
}

impl EnergyTrace {
    /// Returns an empty zero-level, zero-floor [`EnergyTrace`].
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            level_q7: 0,
            floor_q7: 0,
            deposit_count: 0,
            emit_count: 0,
        }
    }

    /// Constructs an [`EnergyTrace`] clamping `floor_q7` to `0..=127` and `level_q7` to
    /// `floor_q7..=127`.
    #[inline(always)]
    #[must_use]
    pub const fn new(level_q7: u8, floor_q7: u8) -> Self {
        let floor = clamp_q7(floor_q7);
        let raw_level = clamp_q7(level_q7);
        let level = if raw_level < floor { floor } else { raw_level };
        Self {
            level_q7: level,
            floor_q7: floor,
            deposit_count: 0,
            emit_count: 0,
        }
    }

    /// Accumulates `amount_q7` via saturating addition clamped to `Q7_MAX`.
    #[inline(always)]
    pub const fn deposit(&mut self, amount_q7: u8) {
        if amount_q7 == 0 {
            return;
        }
        let sum = self.level_q7.saturating_add(amount_q7);
        self.level_q7 = clamp_q7(sum);
        self.deposit_count = self.deposit_count.saturating_add(1);
    }

    /// Decays `level_q7` toward `max(self.floor_q7, floor_override_q7)` by `excess >> shift`
    /// with a guaranteed minimum `-1 LSB` step whenever `level_q7 > floor`.
    #[inline(always)]
    pub const fn evaporate(&mut self, decay_shift: u8, floor_override_q7: u8) {
        let ov = clamp_q7(floor_override_q7);
        let floor = if ov > self.floor_q7 {
            ov
        } else {
            self.floor_q7
        };
        self.level_q7 = decay_q7_step(self.level_q7, floor, decay_shift);
    }

    /// Emits current intensity when `level_q7 > 0 && level_q7 >= threshold_q7` and immediately
    /// deducts `max(emit_cost_q7, 1)` down to `self.floor_q7`, conserving trace energy.
    #[inline(always)]
    #[must_use]
    pub const fn emit_and_consume(&mut self, threshold_q7: u8, emit_cost_q7: u8) -> u8 {
        if self.level_q7 == 0 || self.level_q7 < threshold_q7 {
            return 0;
        }
        let emitted = self.level_q7;
        let cost = if emit_cost_q7 == 0 { 1 } else { emit_cost_q7 };
        let reduced = self.level_q7.saturating_sub(cost);
        self.level_q7 = if reduced < self.floor_q7 {
            self.floor_q7
        } else {
            reduced
        };
        self.emit_count = self.emit_count.saturating_add(1);
        emitted
    }

    /// Emits strictly the excess energy above `self.floor_q7` when `excess >= threshold_q7` and
    /// immediately deducts `max(emit_cost_q7, 1)` down to `self.floor_q7`.
    ///
    /// Prevents perpetual zero-consumption self-oscillation on floored kernel residual traces
    /// (`floor_q7 > 0`), guaranteeing finite convergence to `0` emission without external input.
    #[inline(always)]
    #[must_use]
    pub const fn emit_excess_and_consume(&mut self, threshold_q7: u8, emit_cost_q7: u8) -> u8 {
        let excess = self.level_q7.saturating_sub(self.floor_q7);
        if excess == 0 || excess < threshold_q7 {
            return 0;
        }
        let cost = if emit_cost_q7 == 0 { 1 } else { emit_cost_q7 };
        let reduced = self.level_q7.saturating_sub(cost);
        self.level_q7 = if reduced < self.floor_q7 {
            self.floor_q7
        } else {
            reduced
        };
        self.emit_count = self.emit_count.saturating_add(1);
        excess
    }

    /// Returns `true` when `level_q7` and `floor_q7` obey `floor_q7 <= level_q7 <= Q7_MAX`.
    #[inline(always)]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        (self.level_q7 <= Q7_MAX) & (self.floor_q7 <= Q7_MAX) & (self.level_q7 >= self.floor_q7)
    }

    /// Returns `true` when `level_q7` has settled at or below `floor_q7`.
    #[inline(always)]
    #[must_use]
    pub const fn is_settled(self) -> bool {
        self.level_q7 <= self.floor_q7
    }
}

/// Applies deterministic integer half-life attenuation to a Q0.7 signal (`0..=128`) according to
/// `age_epochs` and `half_life_shift` (`1..=6`, half-life = `1 << shift` epochs).
///
/// When `pinned == true`, attenuation is bypassed so host-pinned memories never decay.
#[inline(always)]
#[must_use]
pub const fn attenuate_by_age(
    value_q7: u8,
    age_epochs: AgeEpochs,
    half_life_shift: u8,
    pinned: bool,
) -> u8 {
    let clamped = if value_q7 > Q7_UNIT {
        Q7_UNIT
    } else {
        value_q7
    };
    let age_raw = age_epochs.raw();
    if pinned || age_raw == 0 || clamped == 0 {
        return clamped;
    }
    let shift = if half_life_shift == 0 {
        1u32
    } else if half_life_shift > HALF_LIFE_SHIFT_MAX {
        HALF_LIFE_SHIFT_MAX as u32
    } else {
        half_life_shift as u32
    };
    let halvings = (age_raw as u32) >> shift;
    if halvings >= HALVING_ZERO_CAP {
        return 0;
    }
    let rem = (age_raw as u32) & ((1u32 << shift) - 1);
    let base = (clamped as u32) >> halvings;
    let frac_drop = (base * rem) >> (shift + 1);
    (base - frac_drop) as u8
}

/// Shared non-stalling `-1 LSB` integer decay step for Q0.7 energies toward `floor_q7`.
///
/// Monotonically non-increasing: if `level_q7 <= floor_q7`, returns `level_q7` unchanged so
/// evaporation never creates energy out of zero.
#[inline(always)]
#[must_use]
pub const fn decay_q7_step(level_q7: u8, floor_q7: u8, decay_shift: u8) -> u8 {
    if level_q7 <= floor_q7 {
        return level_q7;
    }
    let shift = if decay_shift == 0 {
        1
    } else if decay_shift > DECAY_SHIFT_MAX {
        DECAY_SHIFT_MAX
    } else {
        decay_shift
    };
    let excess = level_q7 - floor_q7;
    let shifted = excess >> shift;
    let step = if shifted == 0 { 1 } else { shifted };
    level_q7 - step
}

#[inline(always)]
const fn clamp_q7(v: u8) -> u8 {
    if v > Q7_MAX { Q7_MAX } else { v }
}

const _: () = {
    assert!(size_of::<EnergyTrace>() == POD_SIZE_ENERGY_TRACE);
    assert!(align_of::<EnergyTrace>() == 1);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn energy_trace_never_stalls_and_conserves_energy() {
        let mut trace = EnergyTrace::empty();
        trace.deposit(5);
        // Even with large shift=7, evaporation strictly decreases by at least -1 LSB per step.
        for _ in 0..5 {
            let before = trace.level_q7;
            trace.evaporate(7, 0);
            assert_eq!(trace.level_q7, before - 1);
        }
        assert!(trace.is_settled());

        // Emission deducts cost >= 1 even when caller passes 0, preventing infinite self-oscillation.
        trace.deposit(10);
        let mut fires = 0usize;
        while trace.emit_and_consume(1, 0) > 0 {
            fires += 1;
            assert!(fires <= 10);
        }
        assert_eq!(fires, 10);
        assert!(trace.is_settled());

        assert_eq!(attenuate_by_age(128, AgeEpochs::new(8), 3, false), 64);
        assert_eq!(attenuate_by_age(128, AgeEpochs::MAX, 1, true), 128);

        // Evaporation must never create energy when `level_q7 < floor_override_q7`.
        let mut zero_trace = EnergyTrace::empty();
        zero_trace.evaporate(2, 16);
        assert_eq!(zero_trace.level_q7, 0);
        assert_eq!(decay_q7_step(4, 16, 2), 4);

        // Floored residual trace must emit strictly excess above floor and converge finitely to 0.
        let mut floored = EnergyTrace::new(25, 20);
        let mut excess_fires = 0usize;
        while floored.emit_excess_and_consume(1, 2) > 0 {
            excess_fires += 1;
            assert!(excess_fires <= 5);
        }
        assert_eq!(excess_fires, 3);
        assert_eq!(floored.level_q7, 20);
        assert_eq!(floored.emit_excess_and_consume(1, 1), 0);
    }
}
