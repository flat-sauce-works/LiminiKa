// name: crates/liminal/src/epoch.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Clockless, zero-overhead (`#[repr(transparent)]`) logical time primitives shared by `Lv.0`–`Lv.2`.
//!
//! Lower layers never depend on wall-clock seconds, OS clocks, or timezone calendars. All temporal
//! progression inside `liminika-liminal`, `liminika-kernel`, and `liminika-core` is expressed
//! strictly through monotonic discrete epochs ([`LogicalEpoch`]), truncated 16-bit wire tags
//! ([`EpochLow16`]), and saturating 8-bit ages ([`AgeEpochs`]).
//!
//! # Compile-Time Unit Isolation
//!
//! [`LogicalEpoch`] and [`AgeEpochs`] cannot be substituted for one another (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_liminal::{AgeEpochs, LogicalEpoch};
//!
//! fn require_epoch(_: LogicalEpoch) {}
//!
//! fn deny_age_as_epoch(age: AgeEpochs) {
//!     require_epoch(age);
//! }
//! ```

use core::fmt;
use core::mem::{align_of, size_of};

use crate::invariants::{
    EPOCH_LOW16_HALF_SPAN, LOW16_MASK, POD_SIZE_AGE_EPOCHS, POD_SIZE_EPOCH_LOW16,
    POD_SIZE_LOGICAL_EPOCH,
};

/// Monotonic 32-bit clockless logical epoch counter (`#[repr(transparent)]`, `4` bytes).
///
/// Advances via [`LogicalEpoch::next`] with saturating arithmetic so ordering comparisons
/// (`a < b`) never invert on wraparound.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct LogicalEpoch(u32);

impl LogicalEpoch {
    /// Initial origin epoch (`0`).
    pub const ZERO: Self = Self(0);

    /// Saturating ceiling epoch (`u32::MAX`).
    pub const MAX: Self = Self(u32::MAX);

    /// Wraps a raw 32-bit logical epoch counter.
    #[inline(always)]
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw 32-bit epoch counter for wire serialization or diagnostics.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Advances by exactly one logical turn, saturating at [`Self::MAX`] to preserve strict
    /// monotonic ordering (`next >= self`) without wraparound inversion.
    #[inline(always)]
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }

    /// Advances by `delta` logical turns, saturating at [`Self::MAX`].
    #[inline(always)]
    #[must_use]
    pub const fn saturating_add(self, delta: u32) -> Self {
        Self(self.0.saturating_add(delta))
    }

    /// Returns saturating elapsed logical epochs since `earlier` (`0` if `self <= earlier`).
    #[inline(always)]
    #[must_use]
    pub const fn elapsed_since(self, earlier: Self) -> u32 {
        self.0.saturating_sub(earlier.0)
    }

    /// Returns the symmetric absolute epoch distance `|self - other|`.
    #[inline(always)]
    #[must_use]
    pub const fn abs_diff(self, other: Self) -> u32 {
        self.0.abs_diff(other.0)
    }

    /// Computes saturating 8-bit [`AgeEpochs`] elapsed since `earlier` (`0..=255`).
    #[inline(always)]
    #[must_use]
    pub const fn age_since(self, earlier: Self) -> AgeEpochs {
        AgeEpochs::from_u32_saturating(self.elapsed_since(earlier))
    }

    /// Extracts the canonical low 16-bit wire tag ([`EpochLow16`]) without ad-hoc integer casts.
    #[inline(always)]
    #[must_use]
    pub const fn low16(self) -> EpochLow16 {
        EpochLow16((self.0 & LOW16_MASK) as u16)
    }

    /// Serializes as canonical little-endian bytes.
    #[inline(always)]
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; POD_SIZE_LOGICAL_EPOCH] {
        self.0.to_le_bytes()
    }

    /// Deserializes from canonical little-endian bytes.
    #[inline(always)]
    #[must_use]
    pub const fn from_le_bytes(bytes: [u8; POD_SIZE_LOGICAL_EPOCH]) -> Self {
        Self(u32::from_le_bytes(bytes))
    }
}

impl fmt::Display for LogicalEpoch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Low 16-bit logical epoch wire tag carried inside the 16-byte [`crate::PortObservation`] wire
/// unit (`#[repr(transparent)]`, `2` bytes).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct EpochLow16(u16);

impl EpochLow16 {
    /// Zero wire tag (`0`).
    pub const ZERO: Self = Self(0);

    /// Wraps a raw 16-bit epoch wire tag.
    #[inline(always)]
    #[must_use]
    pub const fn new(raw: u16) -> Self {
        Self(raw)
    }

    /// Returns the raw 16-bit wire tag value.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u16 {
        self.0
    }

    /// Computes modular 16-bit elapsed distance `(self - earlier) mod 2^16`.
    #[inline(always)]
    #[must_use]
    pub const fn wrapping_elapsed_since(self, earlier: Self) -> u16 {
        self.0.wrapping_sub(earlier.0)
    }

    /// Returns `true` when `self` lies strictly ahead of `other` in modular 16-bit serial-number
    /// arithmetic (`1 <= (self - other) mod 2^16 < 2^15`).
    #[inline(always)]
    #[must_use]
    pub const fn is_ahead_of(self, other: Self) -> bool {
        let diff = self.0.wrapping_sub(other.0);
        diff != 0 && diff < EPOCH_LOW16_HALF_SPAN
    }

    /// Serializes as canonical little-endian bytes.
    #[inline(always)]
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; POD_SIZE_EPOCH_LOW16] {
        self.0.to_le_bytes()
    }

    /// Deserializes from canonical little-endian bytes.
    #[inline(always)]
    #[must_use]
    pub const fn from_le_bytes(bytes: [u8; POD_SIZE_EPOCH_LOW16]) -> Self {
        Self(u16::from_le_bytes(bytes))
    }
}

impl fmt::Display for EpochLow16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Saturating 8-bit logical age in turns (`0..=255`, `#[repr(transparent)]`, `1` byte).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct AgeEpochs(u8);

impl AgeEpochs {
    /// Fresh observation or newly deposited trace (`0` turns elapsed).
    pub const ZERO: Self = Self(0);

    /// Saturated maximum age (`255` turns elapsed).
    pub const MAX: Self = Self(u8::MAX);

    /// Wraps a raw 8-bit logical age.
    #[inline(always)]
    #[must_use]
    pub const fn new(raw: u8) -> Self {
        Self(raw)
    }

    /// Saturating narrowing conversion from a 32-bit epoch delta to `0..=255`.
    #[inline(always)]
    #[must_use]
    pub const fn from_u32_saturating(delta: u32) -> Self {
        if delta > (u8::MAX as u32) {
            Self::MAX
        } else {
            Self(delta as u8)
        }
    }

    /// Returns the raw 8-bit age value.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Returns `true` when zero turns have elapsed (`age == 0`).
    #[inline(always)]
    #[must_use]
    pub const fn is_fresh(self) -> bool {
        self.0 == 0
    }

    /// Advances logical age by one turn, saturating at [`Self::MAX`].
    #[inline(always)]
    #[must_use]
    pub const fn increment(self) -> Self {
        Self(self.0.saturating_add(1))
    }

    /// Advances logical age by `delta` turns, saturating at [`Self::MAX`].
    #[inline(always)]
    #[must_use]
    pub const fn saturating_add(self, delta: u8) -> Self {
        Self(self.0.saturating_add(delta))
    }

    /// Subtracts `delta` turns, saturating at [`Self::ZERO`].
    #[inline(always)]
    #[must_use]
    pub const fn saturating_sub(self, delta: u8) -> Self {
        Self(self.0.saturating_sub(delta))
    }
}

impl fmt::Display for AgeEpochs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

const _: () = {
    assert!(size_of::<LogicalEpoch>() == POD_SIZE_LOGICAL_EPOCH);
    assert!(align_of::<LogicalEpoch>() == POD_SIZE_LOGICAL_EPOCH);
    assert!(size_of::<EpochLow16>() == POD_SIZE_EPOCH_LOW16);
    assert!(align_of::<EpochLow16>() == POD_SIZE_EPOCH_LOW16);
    assert!(size_of::<AgeEpochs>() == POD_SIZE_AGE_EPOCHS);
    assert!(align_of::<AgeEpochs>() == POD_SIZE_AGE_EPOCHS);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logical_time_primitives_saturate_monotonically_without_wraparound() {
        let origin = LogicalEpoch::ZERO;
        let t1 = origin.next();
        assert_eq!(t1.raw(), 1);
        assert_eq!(t1.elapsed_since(origin), 1);
        assert_eq!(origin.elapsed_since(t1), 0);
        assert_eq!(LogicalEpoch::MAX.next(), LogicalEpoch::MAX);
        assert_eq!(LogicalEpoch::MAX.saturating_add(10), LogicalEpoch::MAX);

        let high = LogicalEpoch::new(0x0001_002A);
        assert_eq!(high.low16(), EpochLow16::new(0x002A));
        assert_eq!(high.abs_diff(LogicalEpoch::new(0x0001_0020)), 10);
        assert_eq!(
            LogicalEpoch::new(500).age_since(LogicalEpoch::new(10)),
            AgeEpochs::MAX
        );
        assert_eq!(
            LogicalEpoch::new(15).age_since(LogicalEpoch::new(10)),
            AgeEpochs::new(5)
        );
        assert_eq!(
            LogicalEpoch::new(10).age_since(LogicalEpoch::new(20)),
            AgeEpochs::ZERO
        );

        assert!(AgeEpochs::ZERO.is_fresh());
        assert!(!AgeEpochs::ZERO.increment().is_fresh());
        assert_eq!(AgeEpochs::MAX.increment(), AgeEpochs::MAX);
        assert_eq!(AgeEpochs::new(3).saturating_sub(9), AgeEpochs::ZERO);

        assert_eq!(LogicalEpoch::from_le_bytes(high.to_le_bytes()), high);
        assert_eq!(
            EpochLow16::from_le_bytes(high.low16().to_le_bytes()),
            high.low16()
        );

        // Modular 16-bit wraparound comparison across the 0xFFFF -> 0x0000 boundary.
        let near_wrap = EpochLow16::new(0xFFFE);
        let wrapped = EpochLow16::new(0x0003);
        assert_eq!(wrapped.wrapping_elapsed_since(near_wrap), 5);
        assert!(wrapped.is_ahead_of(near_wrap));
        assert!(!near_wrap.is_ahead_of(wrapped));
        assert!(!wrapped.is_ahead_of(wrapped));
        assert!(!EpochLow16::new(0x8000).is_ahead_of(EpochLow16::ZERO));
    }
}
