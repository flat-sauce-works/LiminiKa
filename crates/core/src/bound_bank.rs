// name: crates/core/src/bound_bank.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic multi-axis turn-cadence physical bound bank ([`BoundBank`], [`BoundSummary`])
//! composing `Lv.1` [`liminika_kernel::ResourceBound`] across arbitrary physical telemetry axes
//! (`#![no_std]`, `0 alloc`, `0 float`, `0 unsafe`).
//!
//! Strictly enforces the two-clock contract: `BoundBank<N>` tracks turn-cadence continuous
//! physical axes only and never aliases chain-cadence [`liminika_kernel::StepBudget`].

#![deny(missing_docs)]

use core::mem::size_of;

use liminika_kernel::{MAX_ENSEMBLE_K, PhysicalBoundSpec, ResourceBound};
use liminika_liminal::{Q7_SHIFT, Q7_UNIT};

use crate::invariants::{BOUND_SUMMARY_RESERVED_LEN, POD_SIZE_BOUND_SUMMARY};

/// Compact 8-byte (`#[repr(C)]`, zero implicit padding) folded telemetry summary across all `N`
/// axes of a [`BoundBank`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BoundSummary {
    /// Strictest (minimum) headroom across all axes in Q0.7 (`0..=128`).
    pub min_headroom_q7: u8,
    /// Highest (maximum) scarcity deficit across all axes in Q0.7 (`0..=128`).
    pub max_deficit_q7: u8,
    /// Index of the bottleneck axis exhibiting `min_headroom_q7` (`0..N`).
    pub bottleneck_axis: u8,
    /// `1` if any axis breached its upper ceiling or latched a fault, `0` otherwise.
    pub any_wall_or_fault: u8,
    /// `1` if every axis permits irreversible actions, `0` if any axis denies them.
    pub permit_irreversible: u8,
    /// Explicit zero-initialized reserved tail bytes.
    pub reserved: [u8; BOUND_SUMMARY_RESERVED_LEN],
}

impl BoundSummary {
    /// Returns `true` iff every axis in the bank permits irreversible actions.
    #[inline(always)]
    #[must_use]
    pub const fn allows_irreversible(self) -> bool {
        self.permit_irreversible != 0
    }

    /// Returns `true` iff at least one axis breached its upper ceiling or latched a fault.
    #[inline(always)]
    #[must_use]
    pub const fn has_wall_or_fault(self) -> bool {
        self.any_wall_or_fault != 0
    }

    /// Linearly scales ensemble width `max_k` (`1..=MAX_ENSEMBLE_K`) from `min_headroom_q7`
    /// without empirical threshold ladders.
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
        if self.min_headroom_q7 == 0 {
            return 1;
        }
        let scaled = (((self.min_headroom_q7 as u16) * (cap as u16)) >> Q7_SHIFT) as u8;
        if scaled == 0 {
            1
        } else if scaled > cap {
            cap
        } else {
            scaled
        }
    }
}

/// Fixed-capacity `#![no_std]` / `0 alloc` multi-axis physical resource bound bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundBank<const N: usize> {
    specs: [PhysicalBoundSpec; N],
    bounds: [ResourceBound; N],
}

impl<const N: usize> BoundBank<N> {
    /// Constructs a validated [`BoundBank`] from externally injected per-axis
    /// [`PhysicalBoundSpec`] values and initial Q0.15 baselines.
    ///
    /// Returns `None` fail-closed if `N == 0` or any axis `spec.is_valid()` is `false`.
    #[inline]
    #[must_use]
    pub const fn new(
        specs: [PhysicalBoundSpec; N],
        initial_baselines_q15: [u16; N],
    ) -> Option<Self> {
        if N == 0 {
            return None;
        }
        let mut bounds = [ResourceBound::new(0); N];
        let mut i = 0usize;
        while i < N {
            if !specs[i].is_valid() {
                return None;
            }
            bounds[i] = ResourceBound::new(initial_baselines_q15[i]);
            i += 1;
        }
        Some(Self { specs, bounds })
    }

    /// Reconstructs a persisted [`BoundBank`] fail-closed from explicit axis specs and live
    /// [`ResourceBound`] states, preserving contracted `headroom_q7`, `deficit_q7`,
    /// `breach_streak`, and `BOUND_FLAG_WALL`/`BOUND_FLAG_FAULT` latches.
    ///
    /// Returns `None` if `N == 0` or any `spec` or `bound` fails validation.
    #[inline]
    #[must_use]
    pub const fn from_parts(
        specs: [PhysicalBoundSpec; N],
        bounds: [ResourceBound; N],
    ) -> Option<Self> {
        if N == 0 {
            return None;
        }
        let mut i = 0usize;
        while i < N {
            if !specs[i].is_valid() || !bounds[i].is_valid() {
                return None;
            }
            i += 1;
        }
        Some(Self { specs, bounds })
    }

    /// Borrows all configured axis [`PhysicalBoundSpec`] values.
    #[inline(always)]
    #[must_use]
    pub const fn specs(&self) -> &[PhysicalBoundSpec; N] {
        &self.specs
    }

    /// Borrows axis `idx`'s live [`ResourceBound`] immutably.
    #[inline(always)]
    #[must_use]
    pub const fn axis(&self, idx: usize) -> Option<&ResourceBound> {
        if idx < N {
            Some(&self.bounds[idx])
        } else {
            None
        }
    }

    /// Borrows all live axis bounds as a contiguous slice.
    #[inline(always)]
    #[must_use]
    pub const fn as_slice(&self) -> &[ResourceBound; N] {
        &self.bounds
    }

    /// Updates all `N` axes for the current turn and folds them conservatively via
    /// [`ResourceBound::fold_bank`] into a [`BoundSummary`].
    #[inline]
    pub const fn observe_all(
        &mut self,
        samples_q15: &[u16; N],
        faults: &[bool; N],
    ) -> BoundSummary {
        let mut i = 0usize;
        while i < N {
            self.bounds[i].observe_load(self.specs[i], samples_q15[i], faults[i]);
            i += 1;
        }
        self.summary()
    }

    /// Computes the current folded [`BoundSummary`] across all `N` axes.
    #[inline]
    #[must_use]
    pub const fn summary(&self) -> BoundSummary {
        let (min_hr, max_def, breached) = ResourceBound::fold_bank(&self.bounds);
        let mut bottleneck = 0usize;
        let mut best_hr = Q7_UNIT;
        let mut all_permit = true;
        let mut i = 0usize;
        while i < N {
            if self.bounds[i].headroom_q7 < best_hr {
                best_hr = self.bounds[i].headroom_q7;
                bottleneck = i;
            }
            if !self.bounds[i].permit_irreversible(self.specs[i]) {
                all_permit = false;
            }
            i += 1;
        }
        BoundSummary {
            min_headroom_q7: min_hr,
            max_deficit_q7: max_def,
            bottleneck_axis: bottleneck as u8,
            any_wall_or_fault: breached as u8,
            permit_irreversible: all_permit as u8,
            reserved: [0; BOUND_SUMMARY_RESERVED_LEN],
        }
    }
}

const _: () = {
    assert!(size_of::<BoundSummary>() == POD_SIZE_BOUND_SUMMARY);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bound_bank_folds_strictest_axis_and_recovers() {
        let specs = [
            PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
            PhysicalBoundSpec::new(20_000, 1_000, 2, 16, 40),
            PhysicalBoundSpec::new(28_000, 2_000, 2, 16, 40),
        ];
        let mut bank = BoundBank::new(specs, [8_000, 8_000, 8_000]).unwrap();
        let s1 = bank.observe_all(&[10_000, 32_768, 10_000], &[false, false, false]);
        assert!(s1.has_wall_or_fault());
        assert!(!s1.allows_irreversible());
        assert_eq!(s1.bottleneck_axis, 1);
        assert!(s1.min_headroom_q7 < Q7_UNIT);

        let s2 = bank.observe_all(&[10_000, 10_000, 10_000], &[false, false, false]);
        assert!(!s2.has_wall_or_fault());
        assert!(s2.min_headroom_q7 > s1.min_headroom_q7);
    }

    #[test]
    fn bound_bank_from_parts_preserves_fault_and_headroom_and_rejects_invalid() {
        let specs = [
            PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
            PhysicalBoundSpec::new(20_000, 1_000, 2, 16, 40),
        ];
        let mut live = BoundBank::new(specs, [8_000, 8_000]).unwrap();
        let _ = live.observe_all(&[30_000, 10_000], &[false, true]);
        assert!(live.axis(0).unwrap().headroom_q7 < Q7_UNIT);
        assert_eq!(live.axis(1).unwrap().headroom_q7, 0);
        assert!(live.summary().has_wall_or_fault());

        let mut restored = BoundBank::from_parts(*live.specs(), *live.as_slice()).unwrap();
        assert_eq!(restored, live);
        assert_eq!(restored.summary(), live.summary());

        // Continued observation advances identically on live and restored banks.
        let n1 = live.observe_all(&[12_000, 12_000], &[false, false]);
        let n2 = restored.observe_all(&[12_000, 12_000], &[false, false]);
        assert_eq!(n1, n2);
        assert_eq!(live, restored);

        // Tampered fault-latched bound with non-zero headroom must fail closed.
        let mut bad_bounds = *live.as_slice();
        bad_bounds[1].status_flags |= liminika_kernel::BOUND_FLAG_FAULT;
        bad_bounds[1].headroom_q7 = 32;
        assert!(BoundBank::from_parts(specs, bad_bounds).is_none());
    }
}
