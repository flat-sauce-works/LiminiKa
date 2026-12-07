// name: crates/host/src/clock.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-layer zero-overhead (`#[repr(transparent)]`) wall-clock and broker duration primitives.
//!
//! Wall-clock time ([`WallClockSec`], [`EvaporationUnitSec`]) and broker hysteresis duration
//! ([`HoldTicks`]) are strictly confined to `liminika-host` (`Lv.3`) and cannot be confused at
//! compile time with clockless `Lv.0` [`liminika_liminal::LogicalEpoch`] or
//! [`liminika_liminal::AgeEpochs`].
//!
//! # Compile-Time Cross-Layer Unit Isolation
//!
//! A host [`WallClockSec`] cannot be passed where a clockless [`liminika_liminal::LogicalEpoch`]
//! is required (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_host::WallClockSec;
//! use liminika_liminal::LogicalEpoch;
//!
//! fn require_logical(_: LogicalEpoch) {}
//!
//! fn deny_wall_clock_as_logical(now: WallClockSec) {
//!     require_logical(now);
//! }
//! ```

use std::fmt;
use std::mem::{align_of, size_of};

/// Host wall-clock timestamp in UNIX seconds (`#[repr(transparent)]`, `8` bytes).
///
/// Confined strictly to `Lv.3 liminika-host`. Never truncated silently to `u32`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct WallClockSec(u64);

impl WallClockSec {
    /// UNIX epoch origin (`0` seconds).
    pub const ZERO: Self = Self(0);

    /// Wraps a raw UNIX wall-clock timestamp in seconds.
    #[inline(always)]
    #[must_use]
    pub const fn new(unix_sec: u64) -> Self {
        Self(unix_sec)
    }

    /// Returns the raw 64-bit UNIX timestamp in seconds.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Returns saturating elapsed wall-clock seconds since `earlier` (`0` on NTP clock rollback).
    #[inline(always)]
    #[must_use]
    pub const fn elapsed_since(self, earlier: Self) -> u64 {
        self.0.saturating_sub(earlier.0)
    }

    /// Advances wall-clock timestamp by `delta_sec` seconds, saturating at `u64::MAX`.
    #[inline(always)]
    #[must_use]
    pub const fn saturating_add_sec(self, delta_sec: u64) -> Self {
        Self(self.0.saturating_add(delta_sec))
    }

    /// Retreats wall-clock timestamp by `delta_sec` seconds, saturating at `0`.
    #[inline(always)]
    #[must_use]
    pub const fn saturating_sub_sec(self, delta_sec: u64) -> Self {
        Self(self.0.saturating_sub(delta_sec))
    }

    /// Returns the monotonic high-water mark `max(self, other)` so NTP rollbacks never pull
    /// persisted `last_active_unix_sec` backward.
    #[inline(always)]
    #[must_use]
    pub const fn high_water(self, other: Self) -> Self {
        if self.0 >= other.0 { self } else { other }
    }

    /// Computes bounded absence evaporation ticks elapsed since `earlier` under `unit`, capped at
    /// `max_ticks`.
    ///
    /// - `unit.is_disabled()` (`0`) returns `0` (deterministic test mode).
    /// - Clock rollback (`self < earlier`) returns `0`.
    /// - Arbitrary multi-year sleep (`u64::MAX` elapsed) saturates cleanly at `max_ticks`.
    #[inline(always)]
    #[must_use]
    pub const fn evaporation_ticks_since(
        self,
        earlier: Self,
        unit: EvaporationUnitSec,
        max_ticks: u32,
    ) -> u32 {
        let u = unit.raw() as u64;
        if u == 0 {
            return 0;
        }
        let elapsed = self.elapsed_since(earlier);
        let raw_ticks = elapsed / u;
        let cap = max_ticks as u64;
        if raw_ticks > cap {
            max_ticks
        } else {
            raw_ticks as u32
        }
    }

    /// Serializes as canonical little-endian bytes.
    #[inline(always)]
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 8] {
        self.0.to_le_bytes()
    }

    /// Deserializes from canonical little-endian bytes.
    #[inline(always)]
    #[must_use]
    pub const fn from_le_bytes(bytes: [u8; 8]) -> Self {
        Self(u64::from_le_bytes(bytes))
    }
}

impl fmt::Display for WallClockSec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}s", self.0)
    }
}

/// Host wall-clock evaporation step unit in seconds (`#[repr(transparent)]`, `4` bytes).
///
/// `EvaporationUnitSec::DISABLED` (`0`) disables wall-clock absence evaporation for deterministic
/// execution.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct EvaporationUnitSec(u32);

impl EvaporationUnitSec {
    /// Disables wall-clock absence evaporation (`0` seconds).
    pub const DISABLED: Self = Self(0);

    /// Wraps a raw wall-clock evaporation unit in seconds (`0` disables evaporation).
    #[inline(always)]
    #[must_use]
    pub const fn new(sec: u32) -> Self {
        Self(sec)
    }

    /// Returns the raw 32-bit evaporation unit in seconds.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Returns `true` when wall-clock absence evaporation is disabled (`0`).
    #[inline(always)]
    #[must_use]
    pub const fn is_disabled(self) -> bool {
        self.0 == 0
    }

    /// Serializes as canonical little-endian bytes.
    #[inline(always)]
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 4] {
        self.0.to_le_bytes()
    }

    /// Deserializes from canonical little-endian bytes.
    #[inline(always)]
    #[must_use]
    pub const fn from_le_bytes(bytes: [u8; 4]) -> Self {
        Self(u32::from_le_bytes(bytes))
    }
}

impl fmt::Display for EvaporationUnitSec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}s", self.0)
    }
}

/// Discrete consecutive arbitration ticks used strictly for broker pressure/recovery duration
/// hysteresis (`#[repr(transparent)]`, `4` bytes).
///
/// Distinct from `LogicalEpoch`, `WallClockSec`, `ResourceBound`, and `StepBudget`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct HoldTicks(u32);

impl HoldTicks {
    /// Zero consecutive hold ticks.
    pub const ZERO: Self = Self(0);

    /// Wraps a raw consecutive hold tick count.
    #[inline(always)]
    #[must_use]
    pub const fn new(ticks: u32) -> Self {
        Self(ticks)
    }

    /// Returns the raw 32-bit tick count.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Advances consecutive hold duration by `1`, saturating at `u32::MAX`.
    #[inline(always)]
    #[must_use]
    pub const fn increment(self) -> Self {
        Self(self.0.saturating_add(1))
    }

    /// Returns `true` when `self` has reached or exceeded `threshold`.
    #[inline(always)]
    #[must_use]
    pub const fn reached(self, threshold: Self) -> bool {
        self.0 >= threshold.0
    }
}

impl fmt::Display for HoldTicks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}t", self.0)
    }
}

/// Absence evaporation clock axis governing dormant decay for one space.
///
/// - [`AbsenceClockMode::ParentTurns`]: discrete parent cut-turn interval (`0` disables
///   evaporation). Permitted at any `Temporal` depth and **mandatory** for `depth >= 2`.
/// - [`AbsenceClockMode::HostPhysicalSec`]: depth-0 host physical wall-clock interval
///   (`EvaporationUnitSec::DISABLED` disables evaporation). Strictly restricted to `depth <= 1`
///   so deeper subspaces never drift out of sync with their parent's discrete worldline clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AbsenceClockMode {
    /// Absence evaporation measured in discrete parent cut turns (`0` disables evaporation).
    ParentTurns(u32),
    /// Absence evaporation measured in depth-0 host physical seconds (strictly `depth <= 1`).
    HostPhysicalSec(EvaporationUnitSec),
}

impl Default for AbsenceClockMode {
    #[inline(always)]
    fn default() -> Self {
        Self::ParentTurns(0)
    }
}

impl AbsenceClockMode {
    /// Disabled absence evaporation (`ParentTurns(0)`).
    pub const DISABLED: Self = Self::ParentTurns(0);

    /// Returns `true` when this clock mode performs zero absence evaporation.
    #[inline(always)]
    #[must_use]
    pub const fn is_disabled(self) -> bool {
        match self {
            Self::ParentTurns(turns) => turns == 0,
            Self::HostPhysicalSec(unit) => unit.is_disabled(),
        }
    }

    /// Returns `true` when this clock mode uses host physical wall-clock seconds.
    #[inline(always)]
    #[must_use]
    pub const fn is_host_physical_sec(self) -> bool {
        matches!(self, Self::HostPhysicalSec(_))
    }

    /// Computes bounded absence ticks for [`AbsenceClockMode::ParentTurns`] from `delta_parent`
    /// (`0` for disabled or non-`ParentTurns` modes).
    #[inline(always)]
    #[must_use]
    pub const fn parent_turn_ticks(self, delta_parent: u32, max_ticks: u32) -> u32 {
        match self {
            Self::ParentTurns(unit) if unit > 0 => {
                let raw = delta_parent / unit;
                if raw > max_ticks { max_ticks } else { raw }
            }
            _ => 0,
        }
    }

    /// Computes bounded absence ticks for [`AbsenceClockMode::HostPhysicalSec`] from host wall
    /// clock timestamps (`0` for disabled or non-`HostPhysicalSec` modes).
    #[inline(always)]
    #[must_use]
    pub const fn physical_sec_ticks(
        self,
        now: WallClockSec,
        last_active: WallClockSec,
        max_ticks: u32,
    ) -> u32 {
        match self {
            Self::HostPhysicalSec(unit) => {
                now.evaporation_ticks_since(last_active, unit, max_ticks)
            }
            Self::ParentTurns(_) => 0,
        }
    }
}

/// Depth-0 host physical wall-clock anchor with monotonic NTP rollback protection (`high_water`)
/// projecting relative uptime seconds into a `u32` epoch (`~136` years without truncation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostPhysicalClock {
    origin_unix_sec: WallClockSec,
    high_water_unix_sec: WallClockSec,
}

impl HostPhysicalClock {
    /// Initializes a depth-0 [`HostPhysicalClock`] anchored at `origin_unix_sec`.
    #[inline(always)]
    #[must_use]
    pub const fn new(origin_unix_sec: WallClockSec) -> Self {
        Self {
            origin_unix_sec,
            high_water_unix_sec: origin_unix_sec,
        }
    }

    /// Returns the immutable anchor timestamp `origin_unix_sec`.
    #[inline(always)]
    #[must_use]
    pub const fn origin(self) -> WallClockSec {
        self.origin_unix_sec
    }

    /// Returns the monotonic high-water host timestamp observed so far.
    #[inline(always)]
    #[must_use]
    pub const fn high_water(self) -> WallClockSec {
        self.high_water_unix_sec
    }

    /// Returns the monotonic relative physical-second epoch since [`Self::origin`], saturating at
    /// `u32::MAX` (`~136` years).
    #[inline(always)]
    #[must_use]
    pub const fn physical_sec_epoch(self) -> u32 {
        let rel = self.high_water_unix_sec.elapsed_since(self.origin_unix_sec);
        if rel > u32::MAX as u64 {
            u32::MAX
        } else {
            rel as u32
        }
    }

    /// Returns saturating physical seconds elapsed from `earlier` to the current high-water mark.
    #[inline(always)]
    #[must_use]
    pub const fn delta_physical_sec(self, earlier: WallClockSec) -> u64 {
        self.high_water_unix_sec.elapsed_since(earlier)
    }

    /// Observes a host wall-clock reading `now_unix_sec`, updating the monotonic high-water mark
    /// safely against NTP rollbacks and returning `(physical_sec_epoch, delta_physical_sec)`.
    #[inline(always)]
    pub fn observe(&mut self, now_unix_sec: WallClockSec) -> (u32, u64) {
        let next = self.high_water_unix_sec.high_water(now_unix_sec);
        let delta = next.elapsed_since(self.high_water_unix_sec);
        self.high_water_unix_sec = next;
        (self.physical_sec_epoch(), delta)
    }
}

const _: () = {
    assert!(size_of::<WallClockSec>() == 8);
    assert!(align_of::<WallClockSec>() == 8);
    assert!(size_of::<EvaporationUnitSec>() == 4);
    assert!(align_of::<EvaporationUnitSec>() == 4);
    assert!(size_of::<HoldTicks>() == 4);
    assert!(align_of::<HoldTicks>() == 4);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wall_clock_rollback_huge_sleep_disabled_and_high_water_are_safe() {
        let t0 = WallClockSec::new(1_700_000_000);
        let rollback = WallClockSec::new(1_699_000_000);
        let unit60 = EvaporationUnitSec::new(60);

        // NTP rollback yields 0 ticks and high_water preserves t0.
        assert_eq!(rollback.elapsed_since(t0), 0);
        assert_eq!(rollback.evaporation_ticks_since(t0, unit60, 255), 0);
        assert_eq!(t0.high_water(rollback), t0);
        assert_eq!(rollback.high_water(t0), t0);

        // Disabled evaporation unit (0) yields 0 ticks even across huge intervals.
        assert!(EvaporationUnitSec::DISABLED.is_disabled());
        assert_eq!(
            WallClockSec::new(u64::MAX).evaporation_ticks_since(
                WallClockSec::ZERO,
                EvaporationUnitSec::DISABLED,
                255
            ),
            0
        );

        // Multi-decade sleep saturates cleanly at max_ticks without overflow.
        assert_eq!(
            WallClockSec::new(u64::MAX).evaporation_ticks_since(t0, unit60, 255),
            255
        );
        assert_eq!(
            t0.saturating_add_sec(300)
                .evaporation_ticks_since(t0, unit60, 255),
            5
        );
        assert_eq!(WallClockSec::from_le_bytes(t0.to_le_bytes()), t0);
        assert_eq!(
            EvaporationUnitSec::from_le_bytes(unit60.to_le_bytes()),
            unit60
        );

        let h = HoldTicks::ZERO.increment().increment();
        assert!(h.reached(HoldTicks::new(2)));
        assert!(!h.reached(HoldTicks::new(3)));
        assert_eq!(
            HoldTicks::new(u32::MAX).increment(),
            HoldTicks::new(u32::MAX)
        );
    }
}
