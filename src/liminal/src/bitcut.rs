// name: src/liminal/src/bitcut.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Branchless atomic bit-partition utilities ([`BitCut<T>`], [`BitCut8`], [`BitCut16`],
//! [`BitCut32`], [`BitCut64`]).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::size_of;

use crate::invariants::{
    POD_SIZE_BITCUT8, POD_SIZE_BITCUT16, POD_SIZE_BITCUT32, POD_SIZE_BITCUT64,
};

/// Branchless atomic partition separating a bit-universe into disjoint `inside` and `outside`
/// subsets (`0` allocations).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BitCut<T> {
    /// Subset retained inside the cut (`universe & mask`).
    pub inside: T,
    /// Complement excluded outside the cut (`universe & !mask`).
    pub outside: T,
}

macro_rules! impl_bitcut_uint {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl BitCut<$ty> {
                /// Splits `universe` branchlessly along `mask` into `(universe & mask, universe & !mask)`.
                #[inline(always)]
                #[must_use]
                pub const fn split(universe: $ty, mask: $ty) -> Self {
                    Self {
                        inside: universe & mask,
                        outside: universe & !mask,
                    }
                }

                /// Returns the raw subset bitmask retained inside this cut (`self.inside`).
                #[inline(always)]
                #[must_use]
                pub const fn raw(self) -> $ty {
                    self.inside
                }

                /// Recursively refines both `inside` and `outside` halves by `next_mask`, yielding
                /// four mutually disjoint quadrants.
                #[inline(always)]
                #[must_use]
                pub const fn refine(self, next_mask: $ty) -> (Self, Self) {
                    (
                        Self::split(self.inside, next_mask),
                        Self::split(self.outside, next_mask),
                    )
                }

                /// Returns the shared intersection of two cuts (`self.inside & other.inside`).
                #[inline(always)]
                #[must_use]
                pub const fn intersect(self, other: Self) -> $ty {
                    self.inside & other.inside
                }

                /// Returns the bits inside `self` that lie outside `other` (`self.inside & other.outside`).
                #[inline(always)]
                #[must_use]
                pub const fn excess_over(self, other: Self) -> $ty {
                    self.inside & other.outside
                }

                /// Returns the symmetric boundary difference (`self.inside ^ other.inside`).
                #[inline(always)]
                #[must_use]
                pub const fn symmetric_diff(self, other: Self) -> $ty {
                    self.inside ^ other.inside
                }

                /// Returns `true` when `self.inside` differs from `prev.inside` on at least one bit.
                #[inline(always)]
                #[must_use]
                pub const fn has_novel_boundary(self, prev: Self) -> bool {
                    (self.inside ^ prev.inside) != 0
                }

                /// Returns the joint blindspot excluded by both cuts (`self.outside & other.outside`).
                #[inline(always)]
                #[must_use]
                pub const fn blindspot_mask(self, other: Self) -> $ty {
                    self.outside & other.outside
                }

                /// Composes two same-origin prohibition cuts via De Morgan duality.
                #[inline(always)]
                #[must_use]
                pub const fn union_prohibited(self, other: Self) -> Self {
                    Self {
                        inside: self.inside | other.inside,
                        outside: self.outside & other.outside,
                    }
                }
            }
        )+
    };
}

impl_bitcut_uint!(u8, u16, u32, u64);

/// Branchless 8-bit atomic partition (`2` bytes).
pub type BitCut8 = BitCut<u8>;

/// Branchless 16-bit atomic partition (`4` bytes).
pub type BitCut16 = BitCut<u16>;

/// Branchless 32-bit atomic partition (`8` bytes).
pub type BitCut32 = BitCut<u32>;

/// Branchless 64-bit atomic partition (`16` bytes).
pub type BitCut64 = BitCut<u64>;

const _: () = {
    assert!(size_of::<BitCut8>() == POD_SIZE_BITCUT8);
    assert!(size_of::<BitCut16>() == POD_SIZE_BITCUT16);
    assert!(size_of::<BitCut32>() == POD_SIZE_BITCUT32);
    assert!(size_of::<BitCut64>() == POD_SIZE_BITCUT64);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_cut_quadrant_and_cross_ops() {
        let a = BitCut8::split(0xFF, 0b0011_0101);
        let b = BitCut8::split(0xFF, 0b0101_0011);
        assert_eq!(a.intersect(b), 0b0001_0001);
        assert_eq!(a.excess_over(b), 0b0010_0100);
        assert_eq!(b.excess_over(a), 0b0100_0010);
        assert_eq!(a.blindspot_mask(b), 0b1000_1000);
        let (in_s, out_s) = a.refine(0b0101_0011);
        assert_eq!(
            in_s.inside | in_s.outside | out_s.inside | out_s.outside,
            0xFF
        );
        assert_eq!(a.union_prohibited(b).inside, 0b0111_0111);

        let c16 = BitCut16::split(0xFFFF, 0x0F0F);
        assert_eq!(c16.raw(), 0x0F0F);
        assert!(c16.has_novel_boundary(BitCut16::split(0xFFFF, 0x00FF)));
    }
}
