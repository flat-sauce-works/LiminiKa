// name: src/liminal/src/axiom/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Isolated Level 0 boundary axiom kernel uniting orthogonal [`cut`] (boundary algebra, polarity
//! markers, and `Observed` / `ActionPermit` / `GroundPermit` separation) and [`lacuna`] (finite
//! integer 4-state observation gap readings).
//!
//! # Compile-Time Authority Separation Proofs
//!
//! Verified boundary alignment mints both [`ActionPermit`] and [`GroundPermit`], while bridged
//! delta discoveries mint [`ActionPermit`] and require explicit clean confirmation for
//! [`GroundPermit`]:
//!
//! ```
//! use liminika_liminal::axiom::{
//!     ActionPermit, Actionable, GroundPermit, Groundable, Indivisible, Observed, Scoped,
//!     ScopedCut, SpeculativeDiscovery,
//! };
//!
//! fn take_action<O: Actionable, T>(v: Scoped<O, T>) -> Indivisible<ActionPermit, T> {
//!     v.into_action_permit()
//! }
//!
//! fn persist_fact<O: Groundable, T>(v: Scoped<O, T>) -> Indivisible<GroundPermit, T> {
//!     v.into_ground_permit()
//! }
//!
//! let aligned = match Scoped::from_boundary(7u32).cut_by_lacuna_q7(true, 0, 4) {
//!     ScopedCut::SelfRef(s) => persist_fact(s),
//!     _ => unreachable!(),
//! };
//! assert_eq!(*aligned.as_ref(), 7);
//!
//! let bridged_act = match aligned.rescope_from_delta().cut_by_lacuna_q7(true, 24, 4) {
//!     ScopedCut::Exterior(spec) => take_action(spec.bridge_to_shared(1).unwrap()),
//!     _ => unreachable!(),
//! };
//! assert_eq!(*bridged_act.as_ref(), 7);
//!
//! let unmarked = Indivisible::unmarked(11u32);
//! let obs: Indivisible<Observed, u32> = match unmarked
//!     .interpret_from_delta()
//!     .cut_by_lacuna_q7(true, 20, 4)
//! {
//!     ScopedCut::Exterior(spec) => spec.into_observed(),
//!     _ => unreachable!(),
//! };
//! assert_eq!(*obs.as_ref(), 11);
//! ```
//!
//! 1. [`Unmarked`] cannot inhabit [`Scoped`] (`Unmarked: !Cuttable`):
//!
//! ```compile_fail,E0277
//! use liminika_liminal::axiom::{Scoped, Unmarked};
//! fn deny(_: Scoped<Unmarked, u32>) {}
//! ```
//!
//! 2. [`Indivisible<Unmarked, T>`] cannot re-scope via `rescope_from_boundary`:
//!
//! ```compile_fail,E0599
//! use liminika_liminal::axiom::Indivisible;
//! let _ = Indivisible::unmarked(1u32).rescope_from_boundary();
//! ```
//!
//! 3. [`Observed`] cannot escalate to [`ActionPermit`] or re-scope via `rescope_from_boundary`:
//!
//! ```compile_fail,E0599
//! use liminika_liminal::axiom::{Indivisible, Observed};
//! fn deny_escalate(o: Indivisible<Observed, u32>) {
//!     let _ = o.rescope_from_boundary();
//! }
//! ```
//!
//! 4. [`BoundaryViolation`] (`FromBoundary -> Exterior`) is `Resonatable` only (`!Actionable`):
//!
//! ```compile_fail,E0277
//! use liminika_liminal::axiom::{Actionable, BoundaryViolation, Scoped};
//! fn require_action<O: Actionable, T>(_: Scoped<O, T>) {}
//! fn deny_violation(x: BoundaryViolation<u32>) {
//!     require_action(x);
//! }
//! ```
//!
//! 5. Unbridged [`SpeculativeDiscovery`] is `!Actionable`:
//!
//! ```compile_fail,E0277
//! use liminika_liminal::axiom::{Actionable, Scoped, SpeculativeDiscovery};
//! fn require_action<O: Actionable, T>(_: Scoped<O, T>) {}
//! fn deny_spec(x: SpeculativeDiscovery<u32>) {
//!     require_action(x);
//! }
//! ```
//!
//! 6. [`BridgedDiscovery`] (`FromDelta -> Shared`) is `Actionable` but NOT directly `Groundable`:
//!
//! ```compile_fail,E0277
//! use liminika_liminal::axiom::{BridgedDiscovery, Groundable, Scoped};
//! fn require_ground<O: Groundable, T>(_: Scoped<O, T>) {}
//! fn deny_direct_ground(x: BridgedDiscovery<u32>) {
//!     require_ground(x);
//! }
//! ```
//!
//! 7. [`Bottom`] inhabits neither [`Scoped`] nor [`Indivisible`]:
//!
//! ```compile_fail,E0277
//! use liminika_liminal::axiom::{Bottom, Indivisible};
//! fn deny_bottom(_: Indivisible<Bottom, u32>) {}
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Boundary typestate algebra, polarity markers, and authority closure phases.
pub mod cut;
/// Pure integer 4-state finite observation gap classification.
pub mod lacuna;

pub use self::cut::*;
pub use self::lacuna::*;

/// Fractal 4-way scope refinement produced by cutting a [`Cuttable`] [`Scoped<O, T>`] through a
/// finite integer [`Lacuna`] observation witness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScopedCut<O: Cuttable, T> {
    /// Undefined fault breakdown exiting scope as a bare non-[`Scoped`] payload.
    Bottom(T),
    /// Zero-aperture non-observation exiting cuttable scope into [`Indivisible<Unmarked, T>`].
    Unmarked(Indivisible<Unmarked, T>),
    /// Observed deadband-aligned difference on the shared gauge origin ([`Shared`]).
    SelfRef(Scoped<Refine<O, Shared>, T>),
    /// Observed exterior difference isolated from direct actuation and grounding ([`Exterior`]).
    Exterior(Scoped<Refine<O, Exterior>, T>),
}

impl<O: Cuttable, T> Scoped<O, T> {
    /// Cuts `self` along an integer Q0.7 `(observed, delta_q7, eps_self_q7)` [`Lacuna`] reading.
    #[inline(always)]
    #[must_use]
    pub fn cut_by_lacuna_q7(
        self,
        observed: bool,
        delta_q7: u8,
        eps_self_q7: u8,
    ) -> ScopedCut<O, T> {
        let value = self.into_inner();
        match Lacuna::from_q7(observed, delta_q7, eps_self_q7) {
            Lacuna::Undefined => ScopedCut::Bottom(value),
            Lacuna::Unobserved => ScopedCut::Unmarked(Indivisible::unmarked(value)),
            Lacuna::SelfRef => ScopedCut::SelfRef(Scoped::from_raw(value)),
            Lacuna::Exterior => ScopedCut::Exterior(Scoped::from_raw(value)),
        }
    }

    /// Cuts `self` along an externally tare-subtracted Q0.7 excess reading (`excess_q7 > 0` ->
    /// `Exterior`, `excess_q7 == 0` -> `SelfRef`).
    #[inline(always)]
    #[must_use]
    pub fn cut_by_excess_q7(self, observed: bool, excess_q7: u8) -> ScopedCut<O, T> {
        self.cut_by_lacuna_q7(observed, excess_q7, 0)
    }
}

impl<O: Cuttable, T> ScopedCut<O, T> {
    /// Returns `true` when this cut landed in [`ScopedCut::Bottom`].
    #[inline(always)]
    #[must_use]
    pub const fn is_bottom(&self) -> bool {
        matches!(self, Self::Bottom(_))
    }

    /// Returns `true` when this cut landed in [`ScopedCut::Unmarked`].
    #[inline(always)]
    #[must_use]
    pub const fn is_unmarked(&self) -> bool {
        matches!(self, Self::Unmarked(_))
    }

    /// Returns `true` when this cut landed in [`ScopedCut::SelfRef`].
    #[inline(always)]
    #[must_use]
    pub const fn is_self_ref(&self) -> bool {
        matches!(self, Self::SelfRef(_))
    }

    /// Returns `true` when this cut landed in [`ScopedCut::Exterior`].
    #[inline(always)]
    #[must_use]
    pub const fn is_exterior(&self) -> bool {
        matches!(self, Self::Exterior(_))
    }
}

impl<O: Cuttable + Definite, T> ScopedCut<O, T> {
    /// Converges any definite observed branch (`SelfRef` or `Exterior`) into an observation-only
    /// [`Indivisible<Observed, T>`].
    #[inline(always)]
    #[must_use]
    pub fn into_observed(self) -> Option<Indivisible<Observed, T>> {
        match self {
            Self::Bottom(_) | Self::Unmarked(_) => None,
            Self::SelfRef(s) => Some(s.into_observed()),
            Self::Exterior(e) => Some(e.into_observed()),
        }
    }
}

impl<O: Cuttable + ActionOrigin, T> ScopedCut<O, T> {
    /// Converges only the [`ScopedCut::SelfRef`] branch into an [`Indivisible<ActionPermit, T>`].
    #[inline(always)]
    #[must_use]
    pub fn into_action_permit(self) -> Option<Indivisible<ActionPermit, T>> {
        match self {
            Self::SelfRef(s) => Some(s.into_action_permit()),
            Self::Bottom(_) | Self::Unmarked(_) | Self::Exterior(_) => None,
        }
    }
}

impl<O: Cuttable + GroundedOrigin, T> ScopedCut<O, T> {
    /// Converges only a boundary-originated [`ScopedCut::SelfRef`] branch into an
    /// [`Indivisible<GroundPermit, T>`].
    #[inline(always)]
    #[must_use]
    pub fn into_ground_permit(self) -> Option<Indivisible<GroundPermit, T>> {
        match self {
            Self::SelfRef(s) => Some(s.into_ground_permit()),
            Self::Bottom(_) | Self::Unmarked(_) | Self::Exterior(_) => None,
        }
    }
}

impl<T> SpeculativeDiscovery<T> {
    /// Bridges a delta-originated exterior discovery into [`BridgedDiscovery`] (`Actionable`)
    /// when corroborated by at least one shared bridge granule (`bridge_count >= 1`).
    ///
    /// # Errors
    /// Returns `Err(self)` unchanged when `bridge_count == 0`.
    #[inline(always)]
    pub fn bridge_to_shared(self, bridge_count: u8) -> Result<BridgedDiscovery<T>, Self> {
        if bridge_count >= 1 {
            Ok(Scoped::from_raw(self.into_inner()))
        } else {
            Err(self)
        }
    }
}

impl<T> BridgedDiscovery<T> {
    /// Confirms persistent grounding for a bridged discovery ONLY when `is_clean_of_untrusted` is
    /// `true` (explicitly excluding `UNTRUSTED_IN` or `EPHEMERAL` taint).
    ///
    /// # Errors
    /// Returns `Err(self)` unchanged when `is_clean_of_untrusted` is `false`.
    #[inline(always)]
    pub fn confirm_ground_permit(
        self,
        is_clean_of_untrusted: bool,
    ) -> Result<Indivisible<GroundPermit, T>, Self> {
        if is_clean_of_untrusted {
            Ok(Indivisible::from_raw(self.into_inner()))
        } else {
            Err(self)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoped_cut_separates_observed_action_and_ground_permits() {
        let bottom = Scoped::from_boundary(10u32).cut_by_lacuna_q7(true, 0x80, 0);
        assert!(bottom.is_bottom());
        assert!(bottom.into_observed().is_none());

        let unmarked = Scoped::from_boundary(11u32).cut_by_lacuna_q7(false, 0, 4);
        assert!(unmarked.is_unmarked());

        let aligned = Scoped::from_boundary(22u32).cut_by_excess_q7(true, 0);
        assert!(aligned.is_self_ref());
        let gp = aligned.into_ground_permit().unwrap();
        assert_eq!(*gp.as_ref(), 22);

        let violation = Scoped::from_boundary(33u32).cut_by_excess_q7(true, 10);
        assert!(violation.is_exterior());
        assert!(violation.into_action_permit().is_none());
        let obs = Scoped::from_boundary(33u32)
            .cut_by_excess_q7(true, 10)
            .into_observed()
            .unwrap();
        assert_eq!(*obs.as_ref(), 33);

        let spec = match Scoped::from_delta(44u32).cut_by_excess_q7(true, 12) {
            ScopedCut::Exterior(s) => s,
            _ => panic!("expected speculative discovery"),
        };
        let spec = spec.bridge_to_shared(0).unwrap_err();
        let bridged = spec.bridge_to_shared(1).unwrap();
        let bridged = bridged.confirm_ground_permit(false).unwrap_err();
        let ap = bridged.into_action_permit();
        assert_eq!(*ap.as_ref(), 44);
    }
}
