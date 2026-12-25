// name: substrate/abstraction/core/src/bound_bank.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic multi-axis turn-cadence physical bound bank ([`BoundBank`], [`BoundSummary`])
//! composing `Lv.1` [`liminika_kernel::ResourceBound`] across arbitrary physical telemetry axes
//! (`#![no_std]`, `0 alloc`, `0 float`, `0 unsafe`).
//!
//! Strictly enforces the two-clock contract: `BoundBank<N>` tracks turn-cadence continuous
//! physical axes only and never aliases chain-cadence [`liminika_kernel::StepBudget`].

#![deny(missing_docs)]

use core::mem::size_of;

use liminika_kernel::{PhysicalBoundSpec, ResourceBound};
use liminika_liminal::{BOUND_BANK_MAX_AXES, Q7_UNIT};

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
    pub any_ceiling_or_fault: u8,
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
    pub const fn has_ceiling_or_fault(self) -> bool {
        self.any_ceiling_or_fault != 0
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
    /// Returns `None` fail-closed if `N == 0`, `N > BOUND_BANK_MAX_AXES`, or any axis
    /// `spec.is_valid()` is `false`.
    #[inline]
    #[must_use]
    pub const fn new(
        specs: [PhysicalBoundSpec; N],
        initial_baselines_q15: [u16; N],
    ) -> Option<Self> {
        if N == 0 || N > BOUND_BANK_MAX_AXES {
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
    /// [`ResourceBound`] states, preserving contracted `headroom_q7`, `deficit_q7`, and
    /// `BOUND_FLAG_CEILING`/`BOUND_FLAG_FAULT` latches.
    ///
    /// Returns `None` if `N == 0`, `N > BOUND_BANK_MAX_AXES`, or any `spec` or `bound` fails
    /// validation.
    #[inline]
    #[must_use]
    pub const fn from_parts(
        specs: [PhysicalBoundSpec; N],
        bounds: [ResourceBound; N],
    ) -> Option<Self> {
        if N == 0 || N > BOUND_BANK_MAX_AXES {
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
    ///
    /// `bottleneck_axis` ranks urgency strictly as:
    /// `ceiling_or_fault` > `!permit_irreversible` > lower `headroom_q7` > lower axis index.
    #[inline]
    #[must_use]
    pub const fn summary(&self) -> BoundSummary {
        bound_slice_summary(&self.specs, &self.bounds)
    }
}

/// Computes the folded [`BoundSummary`] directly over parallel `specs` and `bounds` slices
/// (`0 alloc`, `0 copy`).
///
/// Fails closed (returns zero headroom, full deficit, faulted, irreversible actions denied) when
/// slices are empty, differ in length, or exceed [`BOUND_BANK_MAX_AXES`].
#[inline]
#[must_use]
pub const fn bound_slice_summary(
    specs: &[PhysicalBoundSpec],
    bounds: &[ResourceBound],
) -> BoundSummary {
    let n = specs.len();
    if n == 0 || n != bounds.len() || n > BOUND_BANK_MAX_AXES {
        return BoundSummary {
            min_headroom_q7: 0,
            max_deficit_q7: Q7_UNIT,
            bottleneck_axis: 0,
            any_ceiling_or_fault: 1,
            permit_irreversible: 0,
            reserved: [0; BOUND_SUMMARY_RESERVED_LEN],
        };
    }
    let mut min_hr = Q7_UNIT;
    let mut max_def = 0u8;
    let mut breached = false;
    let mut bottleneck = 0usize;
    let mut best_wall = false;
    let mut best_denies_irrev = false;
    let mut best_hr = Q7_UNIT;
    let mut all_permit = true;
    let mut i = 0usize;
    while i < n {
        let b = bounds[i];
        let wall = b.is_ceiling_or_fault();
        if b.headroom_q7 < min_hr {
            min_hr = b.headroom_q7;
        }
        if b.deficit_q7 > max_def {
            max_def = b.deficit_q7;
        }
        if wall {
            breached = true;
        }
        let permit = b.permit_irreversible(specs[i]);
        let denies = !permit;
        if !permit {
            all_permit = false;
        }
        let tighter = if i == 0 {
            true
        } else if wall != best_wall {
            wall
        } else if denies != best_denies_irrev {
            denies
        } else {
            b.headroom_q7 < best_hr
        };
        if tighter {
            bottleneck = i;
            best_wall = wall;
            best_denies_irrev = denies;
            best_hr = b.headroom_q7;
        }
        i += 1;
    }
    BoundSummary {
        min_headroom_q7: min_hr,
        max_deficit_q7: max_def,
        bottleneck_axis: bottleneck as u8,
        any_ceiling_or_fault: breached as u8,
        permit_irreversible: all_permit as u8,
        reserved: [0; BOUND_SUMMARY_RESERVED_LEN],
    }
}

/// Validates and updates parallel `specs`/`bounds` slices in-place (`0 alloc`, `0 copy`).
#[inline]
pub const fn bound_slice_observe_in_place(
    specs: &[PhysicalBoundSpec],
    bounds: &mut [ResourceBound],
    samples_q15: &[u16],
    fault_mask: u8,
) -> Option<BoundSummary> {
    let n = specs.len();
    if n == 0 || n > BOUND_BANK_MAX_AXES || bounds.len() != n || samples_q15.len() < n {
        return None;
    }
    let mut i = 0usize;
    while i < n {
        if !specs[i].is_valid() || !bounds[i].is_valid() {
            return None;
        }
        i += 1;
    }
    let mut j = 0usize;
    while j < n {
        let fault = ((fault_mask >> j) & 1) != 0;
        bounds[j].observe_load(specs[j], samples_q15[j], fault);
        j += 1;
    }
    Some(bound_slice_summary(specs, bounds))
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
        assert!(s1.has_ceiling_or_fault());
        assert!(!s1.allows_irreversible());
        assert_eq!(s1.bottleneck_axis, 1);
        assert!(s1.min_headroom_q7 < Q7_UNIT);

        let s2 = bank.observe_all(&[10_000, 10_000, 10_000], &[false, false, false]);
        assert!(!s2.has_ceiling_or_fault());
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
        assert!(live.summary().has_ceiling_or_fault());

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

        // `bound_slice_summary` fails closed on empty, length-mismatched, or oversized slices.
        for bad in [
            bound_slice_summary(&[], &[]),
            bound_slice_summary(&specs[..1], live.as_slice()),
            bound_slice_summary(
                &[specs[0]; BOUND_BANK_MAX_AXES + 1],
                &[live.as_slice()[0]; BOUND_BANK_MAX_AXES + 1],
            ),
        ] {
            assert_eq!(bad.min_headroom_q7, 0);
            assert_eq!(bad.max_deficit_q7, Q7_UNIT);
            assert!(bad.has_ceiling_or_fault());
            assert!(!bad.allows_irreversible());
        }
    }
}
