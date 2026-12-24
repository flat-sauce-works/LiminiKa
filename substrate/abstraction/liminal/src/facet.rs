// name: substrate/abstraction/liminal/src/facet.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Forward-compatible 1-byte [`BoundaryFacet`] taxonomy (`Lv.0`, `#![no_std]`, `0 unsafe`,
//! `0 float`, `0 alloc`, `0` external deps).
//!
//! Bit layout (prefix-ordered, 1 byte `#[repr(transparent)]` over `u8`):
//! `[bits 6..8: L1 (0..=3) | bits 4..6: L2 (0..=3) | bits 2..4: L3 (0..=3) | bits 0..2: depth]`
//!
//! - `L1` base facets (`depth == 1`, `v1.0` known -> [`Lacuna::Interior`]):
//!   `0 = Confinement`, `1 = Integrity`, `2 = Temporal`, `3 = Resource`.
//! - `depth == 0`: strictly `0x00` ([`BoundaryFacet::NONE`] -> [`Lacuna::Unobserved`]); any
//!   non-zero upper bit is rejected fail-closed as malformed (`Undefined`).
//! - `depth == 2` (`L3 == 0`) and `depth == 3`: syntactically valid `v1.1+` forward-compatible
//!   sub-facets classified as [`Lacuna::Exterior`] and reversibly foldable to `L1` via
//!   [`BoundaryFacet::fold_to_root`].

use core::fmt;
use core::mem::{align_of, size_of};

use crate::axiom::Lacuna;
use crate::invariants::{
    BOUNDARY_FACET_BITS_MASK, BOUNDARY_FACET_DEPTH_L2, BOUNDARY_FACET_DEPTH_L3,
    BOUNDARY_FACET_DEPTH_NONE, BOUNDARY_FACET_DEPTH_ROOT, BOUNDARY_FACET_L1_CONFINEMENT,
    BOUNDARY_FACET_L1_INTEGRITY, BOUNDARY_FACET_L1_RESOURCE, BOUNDARY_FACET_L1_SHIFT,
    BOUNDARY_FACET_L1_TEMPORAL, BOUNDARY_FACET_L2_SHIFT, BOUNDARY_FACET_L3_SHIFT,
    BOUNDARY_FACET_MASK_KNOWN, BOUNDARY_FACET_ROOT_BITS_MASK, POD_SIZE_BOUNDARY_FACET,
};

/// Prefix-ordered 1-byte orthogonal boundary facet descriptor (`#[repr(transparent)]`, `Copy`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BoundaryFacet(u8);

impl BoundaryFacet {
    /// Unassigned / absent facet (`0x00`, `depth == 0`).
    pub const NONE: Self = Self(0);

    /// `v1.0` root facet `0`: two-zone confinement, egress, and non-interference boundaries.
    pub const CONFINEMENT: Self = Self(
        (BOUNDARY_FACET_L1_CONFINEMENT << BOUNDARY_FACET_L1_SHIFT) | BOUNDARY_FACET_DEPTH_ROOT,
    );

    /// `v1.0` root facet `1`: cryptographic, structural, provenance, and fault-isolation integrity.
    pub const INTEGRITY: Self =
        Self((BOUNDARY_FACET_L1_INTEGRITY << BOUNDARY_FACET_L1_SHIFT) | BOUNDARY_FACET_DEPTH_ROOT);

    /// `v1.0` root facet `2`: epoch, absence-clock, and temporal-order boundaries.
    pub const TEMPORAL: Self =
        Self((BOUNDARY_FACET_L1_TEMPORAL << BOUNDARY_FACET_L1_SHIFT) | BOUNDARY_FACET_DEPTH_ROOT);

    /// `v1.0` root facet `3`: hop-budget, residency, and physical bound-headroom limits.
    pub const RESOURCE: Self =
        Self((BOUNDARY_FACET_L1_RESOURCE << BOUNDARY_FACET_L1_SHIFT) | BOUNDARY_FACET_DEPTH_ROOT);

    /// Strictly validates a raw wire byte according to the depth-dependent unused-bit invariant:
    /// - `depth == 0`: accepts only `0x00` (`NONE`).
    /// - `depth == 1`: accepts only `L2 == 0 && L3 == 0` (`v1.0` root facet).
    /// - `depth == 2`: accepts only `L3 == 0` (`v1.1+` forward-compatible L2 sub-facet).
    /// - `depth == 3`: accepts all 8 bits (`v1.1+` forward-compatible L3 sub-facet).
    #[inline(always)]
    #[must_use]
    pub const fn try_from_raw(raw: u8) -> Option<Self> {
        let depth = raw & BOUNDARY_FACET_BITS_MASK;
        let l3 = (raw >> BOUNDARY_FACET_L3_SHIFT) & BOUNDARY_FACET_BITS_MASK;
        let l2 = (raw >> BOUNDARY_FACET_L2_SHIFT) & BOUNDARY_FACET_BITS_MASK;
        let valid = match depth {
            BOUNDARY_FACET_DEPTH_NONE => raw == 0,
            BOUNDARY_FACET_DEPTH_ROOT => l2 == 0 && l3 == 0,
            BOUNDARY_FACET_DEPTH_L2 => l3 == 0,
            BOUNDARY_FACET_DEPTH_L3 => true,
            _ => false,
        };
        if valid { Some(Self(raw)) } else { None }
    }

    /// Constructs a validated [`BoundaryFacet`] from explicit `(l1, l2, l3, depth)` coordinates
    /// (each `0..=3`), enforcing the exact same zero-unused-member invariant as [`Self::try_from_raw`].
    #[inline(always)]
    #[must_use]
    pub const fn from_parts(l1: u8, l2: u8, l3: u8, depth: u8) -> Option<Self> {
        if l1 > BOUNDARY_FACET_BITS_MASK
            || l2 > BOUNDARY_FACET_BITS_MASK
            || l3 > BOUNDARY_FACET_BITS_MASK
            || depth > BOUNDARY_FACET_BITS_MASK
        {
            return None;
        }
        let raw = (l1 << BOUNDARY_FACET_L1_SHIFT)
            | (l2 << BOUNDARY_FACET_L2_SHIFT)
            | (l3 << BOUNDARY_FACET_L3_SHIFT)
            | depth;
        Self::try_from_raw(raw)
    }

    /// Returns the raw 1-byte wire representation.
    #[inline(always)]
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// Returns the encoded hierarchy depth (`0..=3`).
    #[inline(always)]
    #[must_use]
    pub const fn depth(self) -> u8 {
        self.0 & BOUNDARY_FACET_BITS_MASK
    }

    /// Returns the `L1` base facet code (`0..=3`; meaningful when `!self.is_none()`).
    #[inline(always)]
    #[must_use]
    pub const fn root_l1(self) -> u8 {
        (self.0 >> BOUNDARY_FACET_L1_SHIFT) & BOUNDARY_FACET_BITS_MASK
    }

    /// Returns `true` iff this facet is [`Self::NONE`] (`0x00`).
    #[inline(always)]
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    /// Classifies this validated facet under `Lv.0` [`Lacuna`] forward-compatibility semantics:
    /// - `depth == 0` -> [`Lacuna::Unobserved`]
    /// - `depth == 1` (`v1.0` known root) -> [`Lacuna::Interior`]
    /// - `depth == 2..=3` (`v1.1+` forward-compatible sub-facet) -> [`Lacuna::Exterior`]
    #[inline(always)]
    #[must_use]
    pub const fn lacuna_class(self) -> Lacuna {
        match self.depth() {
            BOUNDARY_FACET_DEPTH_NONE => Lacuna::Unobserved,
            BOUNDARY_FACET_DEPTH_ROOT => Lacuna::Interior,
            _ => Lacuna::Exterior,
        }
    }

    /// Reversibly folds any `depth >= 1` facet down to its `L1` root facet (`depth == 1`),
    /// preserving [`Self::NONE`] unchanged.
    #[inline(always)]
    #[must_use]
    pub const fn fold_to_root(self) -> Self {
        if self.0 == 0 {
            Self::NONE
        } else {
            Self((self.0 & BOUNDARY_FACET_ROOT_BITS_MASK) | BOUNDARY_FACET_DEPTH_ROOT)
        }
    }

    /// Returns the 4-bit root presence bit (`1 << L1`) for non-empty facets, or `0` for `NONE`.
    #[inline(always)]
    #[must_use]
    pub const fn root_bit(self) -> u8 {
        if self.0 == 0 {
            0
        } else {
            1u8 << self.root_l1()
        }
    }

    /// Validates a 2-byte `(primary_facet, facet_mask)` wire pair fail-closed:
    /// - `(facet_mask & !0x0F) == 0`
    /// - `primary_facet` obeys [`Self::try_from_raw`]
    /// - `primary_facet == NONE` iff `facet_mask == 0`
    /// - `primary_facet != NONE` implies `(facet_mask & primary_facet.root_bit()) != 0`
    #[inline(always)]
    #[must_use]
    pub const fn validate_pair(primary_raw: u8, facet_mask: u8) -> Option<(Self, u8)> {
        if (facet_mask & !BOUNDARY_FACET_MASK_KNOWN) != 0 {
            return None;
        }
        let Some(facet) = Self::try_from_raw(primary_raw) else {
            return None;
        };
        if facet.is_none() {
            if facet_mask == 0 {
                Some((facet, 0))
            } else {
                None
            }
        } else if (facet_mask & facet.root_bit()) != 0 {
            Some((facet, facet_mask))
        } else {
            None
        }
    }

    /// Returns the canonical lowercase ASCII label for the folded `L1` root facet (`"none"`,
    /// `"confinement"`, `"integrity"`, `"temporal"`, or `"resource"`).
    #[inline(always)]
    #[must_use]
    pub const fn root_label(self) -> &'static str {
        if self.0 == 0 {
            return "none";
        }
        match self.root_l1() {
            BOUNDARY_FACET_L1_CONFINEMENT => "confinement",
            BOUNDARY_FACET_L1_INTEGRITY => "integrity",
            BOUNDARY_FACET_L1_TEMPORAL => "temporal",
            _ => "resource",
        }
    }
}

impl fmt::Display for BoundaryFacet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.root_label())
    }
}

const _: () = {
    assert!(size_of::<BoundaryFacet>() == POD_SIZE_BOUNDARY_FACET);
    assert!(align_of::<BoundaryFacet>() == POD_SIZE_BOUNDARY_FACET);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_facet_exhaustive_256_byte_validation_and_forward_compat() {
        let mut valid_d0 = 0usize;
        let mut valid_d1 = 0usize;
        let mut valid_d2 = 0usize;
        let mut valid_d3 = 0usize;
        let mut rejected = 0usize;

        for raw in 0..=255u8 {
            match BoundaryFacet::try_from_raw(raw) {
                Some(f) => {
                    assert_eq!(f.raw(), raw);
                    match f.depth() {
                        0 => {
                            assert_eq!(raw, 0);
                            assert_eq!(f.lacuna_class(), Lacuna::Unobserved);
                            assert_eq!(f.fold_to_root(), BoundaryFacet::NONE);
                            assert_eq!(f.root_bit(), 0);
                            valid_d0 += 1;
                        }
                        1 => {
                            assert_eq!(f.lacuna_class(), Lacuna::Interior);
                            assert_eq!(f.fold_to_root(), f);
                            valid_d1 += 1;
                        }
                        2 => {
                            assert_eq!(f.lacuna_class(), Lacuna::Exterior);
                            assert_eq!(f.fold_to_root().depth(), 1);
                            assert_eq!(f.fold_to_root().root_l1(), f.root_l1());
                            valid_d2 += 1;
                        }
                        3 => {
                            assert_eq!(f.lacuna_class(), Lacuna::Exterior);
                            assert_eq!(f.fold_to_root().depth(), 1);
                            assert_eq!(f.fold_to_root().root_l1(), f.root_l1());
                            valid_d3 += 1;
                        }
                        _ => unreachable!(),
                    }
                }
                None => rejected += 1,
            }
        }
        assert_eq!(valid_d0, 1);
        assert_eq!(valid_d1, 4);
        assert_eq!(valid_d2, 16);
        assert_eq!(valid_d3, 64);
        assert_eq!(rejected, 256 - (1 + 4 + 16 + 64));
    }

    #[test]
    fn boundary_facet_pair_invariants() {
        assert_eq!(
            BoundaryFacet::validate_pair(0, 0),
            Some((BoundaryFacet::NONE, 0))
        );
        assert!(BoundaryFacet::validate_pair(0, 0x01).is_none());
        assert!(BoundaryFacet::validate_pair(BoundaryFacet::CONFINEMENT.raw(), 0).is_none());
        assert!(BoundaryFacet::validate_pair(BoundaryFacet::INTEGRITY.raw(), 0x01).is_none());
        assert!(BoundaryFacet::validate_pair(BoundaryFacet::CONFINEMENT.raw(), 0x11).is_none());

        let (f, m) = BoundaryFacet::validate_pair(
            BoundaryFacet::INTEGRITY.raw(),
            BoundaryFacet::INTEGRITY.root_bit() | BoundaryFacet::CONFINEMENT.root_bit(),
        )
        .expect("valid pair");
        assert_eq!(f, BoundaryFacet::INTEGRITY);
        assert_eq!(m, 0b0011);

        // v1.1+ depth=2 forward-compat sub-facet under Temporal (L1=2, L2=3, L3=0, depth=2).
        let future = BoundaryFacet::from_parts(2, 3, 0, 2).expect("valid depth=2");
        assert_eq!(future.lacuna_class(), Lacuna::Exterior);
        assert_eq!(future.fold_to_root(), BoundaryFacet::TEMPORAL);
        assert_eq!(future.root_label(), "temporal");
        assert!(BoundaryFacet::validate_pair(future.raw(), future.root_bit()).is_some());
    }
}
