// name: src/liminal/src/axiom/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Isolated Level 0 boundary axiom kernel uniting orthogonal [`cut`] (unbounded spatial boundary
//! algebra) and [`lacuna`] (finite 4-state observation gap readings).
//!
//! `cut.rs` and `lacuna.rs` have zero mutual dependency. This module is the sole bridge where
//! finite [`Lacuna`] readings drive [`ScopedCut`] transitions over [`Cuttable`] [`Scoped<O, T>`]
//! coordinates.
//!
//! # Compile-Time Soundness Guarantees
//!
//! Verified boundary alignment and bridged discoveries converge into [`Indivisible<Grounded, T>`]
//! cleanly, definite converged values can be re-gauged via [`Indivisible::rescope_from_delta`],
//! and non-cuttable [`Indivisible<Unmarked, T>`] enters cuttable scope strictly as a [`FromDelta`]
//! observational hypothesis via [`Indivisible::interpret_from_delta`]:
//!
//! ```
//! use liminika_liminal::axiom::{
//!     Groundable, Grounded, Indivisible, Scoped, ScopedCut, SpeculativeDiscovery,
//! };
//!
//! fn accept_grounded<O: Groundable, T>(v: Scoped<O, T>) -> Indivisible<Grounded, T> {
//!     v.into_grounded()
//! }
//!
//! let aligned = match Scoped::from_boundary(7u32).cut_by_lacuna_q7(true, 0, 4) {
//!     ScopedCut::SelfRef(s) => accept_grounded(s),
//!     _ => unreachable!(),
//! };
//! assert_eq!(*aligned.as_ref(), 7);
//!
//! let bridged = match aligned.rescope_from_delta().cut_by_lacuna_q7(true, 24, 4) {
//!     ScopedCut::Exterior(spec) => accept_grounded(spec.bridge_to_shared(1).unwrap()),
//!     _ => unreachable!(),
//! };
//! assert_eq!(*bridged.as_ref(), 7);
//!
//! // Interpreting an Unmarked value strictly enters FromDelta -> SpeculativeDiscovery.
//! let unmarked = Indivisible::unmarked(11u32);
//! let spec: SpeculativeDiscovery<u32> = match unmarked.interpret_from_delta().cut_by_lacuna_q7(true, 20, 4) {
//!     ScopedCut::Exterior(s) => s,
//!     _ => unreachable!(),
//! };
//! assert_eq!(*spec.as_ref(), 11);
//! ```
//!
//! 1. [`Unmarked`] cannot inhabit [`Scoped`] (`Unmarked: !Cuttable`):
//!
//! ```compile_fail,E0277
//! use liminika_liminal::axiom::{Scoped, Unmarked};
//!
//! fn deny_scoped_unmarked(_: Scoped<Unmarked, u32>) {}
//! ```
//!
//! 2. [`Indivisible<Unmarked, T>`] cannot be cut directly via `cut_by_lacuna_q7`:
//!
//! ```compile_fail,E0599
//! use liminika_liminal::axiom::Indivisible;
//!
//! let _ = Indivisible::unmarked(1u32).cut_by_lacuna_q7(true, 0, 4);
//! ```
//!
//! 3. [`Indivisible<Unmarked, T>`] cannot be re-scoped via `rescope_from_boundary`
//!    (`Unmarked: !Definite`):
//!
//! ```compile_fail,E0599
//! use liminika_liminal::axiom::Indivisible;
//!
//! let _ = Indivisible::unmarked(1u32).rescope_from_boundary();
//! ```
//!
//! 4. Interpreting [`Indivisible<Unmarked, T>`] via `interpret_from_delta` produces a
//!    [`SpeculativeDiscovery`] that cannot enter [`Groundable`] without explicit bridging:
//!
//! ```compile_fail,E0277
//! use liminika_liminal::axiom::{Groundable, Indivisible, Scoped, ScopedCut};
//!
//! fn require_grounded<O: Groundable, T>(_: Scoped<O, T>) {}
//!
//! if let ScopedCut::Exterior(spec) = Indivisible::unmarked(1u32)
//!     .interpret_from_delta()
//!     .cut_by_lacuna_q7(true, 20, 4)
//! {
//!     require_grounded(spec);
//! }
//! ```
//!
//! 5. [`Unmarked`] cannot be laundered through `Refine<Unmarked, Shared>` (`Unmarked: !Cuttable`):
//!
//! ```compile_fail,E0277
//! use liminika_liminal::axiom::{Refine, Scoped, Shared, Unmarked};
//!
//! fn deny_unmarked_refine(_: Scoped<Refine<Unmarked, Shared>, u32>) {}
//! ```
//!
//! 6. [`Bottom`] cannot inhabit [`Scoped`] (`Bottom: !Cuttable`):
//!
//! ```compile_fail,E0277
//! use liminika_liminal::axiom::{Bottom, Scoped};
//!
//! fn deny_scoped_bottom(_: Scoped<Bottom, u32>) {}
//! ```
//!
//! 7. [`Bottom`] cannot inhabit [`Indivisible`] (`Bottom: !IndivisiblePhase`):
//!
//! ```compile_fail,E0277
//! use liminika_liminal::axiom::{Bottom, Indivisible};
//!
//! fn deny_indivisible_bottom(_: Indivisible<Bottom, u32>) {}
//! ```
//!
//! 8. Cuttable origin markers such as [`FromBoundary`] cannot inhabit [`Indivisible`]
//!    (`FromBoundary: !IndivisiblePhase`):
//!
//! ```compile_fail,E0277
//! use liminika_liminal::axiom::{FromBoundary, Indivisible};
//!
//! fn deny_indivisible_origin(_: Indivisible<FromBoundary, u32>) {}
//! ```
//!
//! 9. Converged [`Indivisible<Active, T>`] cannot be re-cut directly:
//!
//! ```compile_fail,E0599
//! use liminika_liminal::axiom::Scoped;
//!
//! let _ = Scoped::interior(1u32).into_active().cut_by_lacuna_q7(true, 0, 4);
//! ```
//!
//! 10. Converged [`Indivisible<Grounded, T>`] cannot be re-cut directly:
//!
//! ```compile_fail,E0599
//! use liminika_liminal::axiom::Scoped;
//!
//! let _ = Scoped::interior(1u32).into_grounded().cut_by_lacuna_q7(true, 0, 4);
//! ```
//!
//! 11. Unclassified origins (`FromBoundary`) cannot bypass classification into [`Activatable`]:
//!
//! ```compile_fail,E0277
//! use liminika_liminal::axiom::{Activatable, Scoped};
//!
//! fn require_active<O: Activatable, T>(_: Scoped<O, T>) {}
//!
//! require_active(Scoped::from_boundary(1u32));
//! ```
//!
//! 12. [`BoundaryViolation`] cannot enter [`Groundable`] crystallization gates:
//!
//! ```compile_fail,E0277
//! use liminika_liminal::axiom::{BoundaryViolation, Groundable, Scoped};
//!
//! fn require_grounded<O: Groundable, T>(_: Scoped<O, T>) {}
//!
//! fn deny_violation(x: BoundaryViolation<u32>) {
//!     require_grounded(x);
//! }
//! ```
//!
//! 13. Unbridged [`SpeculativeDiscovery`] cannot enter [`Groundable`] without bridging:
//!
//! ```compile_fail,E0277
//! use liminika_liminal::axiom::{Groundable, Scoped, SpeculativeDiscovery};
//!
//! fn require_grounded<O: Groundable, T>(_: Scoped<O, T>) {}
//!
//! fn deny_unbridged(x: SpeculativeDiscovery<u32>) {
//!     require_grounded(x);
//! }
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod cut;
pub mod lacuna;

pub use self::cut::*;
pub use self::lacuna::*;

/// Fractal 4-way scope refinement produced by cutting a [`Cuttable`] [`Scoped<O, T>`] through a
/// finite [`Lacuna`] observation witness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScopedCut<O: Cuttable, T> {
    /// Non-finite or undefined breakdown exiting scope as a bare non-[`Scoped`] payload.
    Bottom(T),
    /// Zero-aperture non-observation exiting cuttable scope into non-cuttable
    /// [`Indivisible<Unmarked, T>`].
    Unmarked(Indivisible<Unmarked, T>),
    /// Observed zero/deadband difference aligned with the shared gauge origin ([`Shared`]).
    SelfRef(Scoped<Refine<O, Shared>, T>),
    /// Observed exterior difference isolated from direct grounding ([`Exterior`]).
    Exterior(Scoped<Refine<O, Exterior>, T>),
}

impl<O: Cuttable, T> Scoped<O, T> {
    /// Cuts `self` along a scalar `(observed, delta, eps_self)` [`Lacuna`] reading into a typed
    /// [`ScopedCut<O, T>`].
    #[inline(always)]
    #[must_use]
    pub fn cut_by_lacuna(self, observed: bool, delta: f32, eps_self: f32) -> ScopedCut<O, T> {
        let value = self.into_inner();
        match classify_lacuna(observed, delta, eps_self) {
            Lacuna::Undefined => ScopedCut::Bottom(value),
            Lacuna::Unobserved => ScopedCut::Unmarked(Indivisible::unmarked(value)),
            Lacuna::SelfRef => ScopedCut::SelfRef(Scoped::from_raw(value)),
            Lacuna::Exterior => ScopedCut::Exterior(Scoped::from_raw(value)),
        }
    }

    /// Cuts `self` along a Q0.7 `(observed, delta_q7, eps_self_q7)` [`Lacuna`] reading into a
    /// typed [`ScopedCut<O, T>`].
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
}

impl<O: Cuttable, T> ScopedCut<O, T> {
    /// Returns `true` when this cut landed in the terminal [`ScopedCut::Bottom`] branch.
    #[inline(always)]
    #[must_use]
    pub const fn is_bottom(&self) -> bool {
        matches!(self, Self::Bottom(_))
    }

    /// Returns `true` when this cut landed in the zero-aperture [`ScopedCut::Unmarked`] branch.
    #[inline(always)]
    #[must_use]
    pub const fn is_unmarked(&self) -> bool {
        matches!(self, Self::Unmarked(_))
    }

    /// Returns `true` when this cut landed in the shared [`ScopedCut::SelfRef`] branch.
    #[inline(always)]
    #[must_use]
    pub const fn is_self_ref(&self) -> bool {
        matches!(self, Self::SelfRef(_))
    }

    /// Returns `true` when this cut landed in the exterior [`ScopedCut::Exterior`] branch.
    #[inline(always)]
    #[must_use]
    pub const fn is_exterior(&self) -> bool {
        matches!(self, Self::Exterior(_))
    }
}

impl<O: Cuttable + Definite, T> ScopedCut<O, T> {
    /// Converges any definite observed branch (`SelfRef` or `Exterior`) into a flat, non-cuttable
    /// [`Indivisible<Active, T>`], returning `None` on [`ScopedCut::Bottom`] and
    /// [`ScopedCut::Unmarked`].
    #[inline(always)]
    #[must_use]
    pub fn into_active(self) -> Option<Indivisible<Active, T>> {
        match self {
            Self::Bottom(_) | Self::Unmarked(_) => None,
            Self::SelfRef(s) => Some(s.into_active()),
            Self::Exterior(e) => Some(e.into_active()),
        }
    }
}

impl<O: Cuttable + GroundedOrigin, T> ScopedCut<O, T> {
    /// Converges the [`ScopedCut::SelfRef`] branch into a flat, non-cuttable
    /// [`Indivisible<Grounded, T>`], returning `None` for [`ScopedCut::Bottom`],
    /// [`ScopedCut::Unmarked`], and [`ScopedCut::Exterior`].
    #[inline(always)]
    #[must_use]
    pub fn into_grounded(self) -> Option<Indivisible<Grounded, T>> {
        match self {
            Self::SelfRef(s) => Some(s.into_grounded()),
            Self::Bottom(_) | Self::Unmarked(_) | Self::Exterior(_) => None,
        }
    }
}

impl<T> SpeculativeDiscovery<T> {
    /// Attempts to bridge a delta-originated exterior discovery into a [`BridgedDiscovery`]
    /// settled phase when supported by at least one shared bridge granule (`bridge_count >= 1`).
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scoped_cut_closures_bottom_unmarked_and_bridging() {
        let cut_bottom = Scoped::from_boundary(10u32).cut_by_lacuna(false, f32::NAN, 0.05);
        assert!(cut_bottom.is_bottom());
        assert_eq!(cut_bottom, ScopedCut::Bottom(10u32));
        assert!(cut_bottom.into_active().is_none());

        let cut_unmarked = Scoped::from_boundary(11u32).cut_by_lacuna(false, 0.0, 0.05);
        assert!(cut_unmarked.is_unmarked());
        if let ScopedCut::Unmarked(unmarked) = cut_unmarked {
            let unmarked_typed: Indivisible<Unmarked, u32> = unmarked;
            assert_eq!(*unmarked_typed.as_ref(), 11);
            let interpreted = unmarked_typed
                .interpret_from_delta()
                .cut_by_lacuna_q7(true, 16, 4);
            assert!(interpreted.is_exterior());
        } else {
            panic!("expected unmarked branch");
        }
        assert!(
            Scoped::from_boundary(11u32)
                .cut_by_lacuna(false, 0.0, 0.05)
                .into_active()
                .is_none()
        );

        let cut_self = Scoped::from_boundary(22u32).cut_by_lacuna_q7(true, 2, 4);
        assert!(cut_self.is_self_ref());
        let grounded: Indivisible<Grounded, u32> = cut_self.into_grounded().unwrap();
        assert_eq!(*grounded.as_ref(), 22);

        let cut_violation = Scoped::from_boundary(33u32).cut_by_lacuna_q7(true, 16, 4);
        assert!(cut_violation.is_exterior());
        if let ScopedCut::Exterior(v) = cut_violation {
            let v_typed: BoundaryViolation<u32> = v;
            assert_eq!(*v_typed.into_active().as_ref(), 33);
        } else {
            panic!("expected exterior boundary violation");
        }

        let cut_spec = Scoped::from_delta(44u32).cut_by_lacuna_q7(true, 20, 4);
        if let ScopedCut::Exterior(spec) = cut_spec {
            let spec_typed: SpeculativeDiscovery<u32> = spec;
            let unbridged = spec_typed.bridge_to_shared(0).unwrap_err();
            let bridged: BridgedDiscovery<u32> = unbridged.bridge_to_shared(1).unwrap();
            let bridged_grounded = bridged.into_grounded();
            assert_eq!(*bridged_grounded.as_ref(), 44);
            let re_cut = bridged_grounded
                .rescope_from_delta()
                .cut_by_lacuna_q7(true, 20, 4);
            if let ScopedCut::Exterior(spec2) = re_cut {
                assert_eq!(
                    *spec2.bridge_to_shared(1).unwrap().into_grounded().as_ref(),
                    44
                );
            } else {
                panic!("expected speculative discovery after rescoping");
            }
        } else {
            panic!("expected speculative discovery");
        }

        let cut_aligned = Scoped::from_boundary(55u32).cut_by_lacuna(true, 0.01, 0.05);
        if let ScopedCut::SelfRef(aligned) = cut_aligned {
            let aligned_typed: VerifiedAligned<u32> = aligned;
            assert_eq!(*aligned_typed.into_grounded().as_ref(), 55);
        } else {
            panic!("expected verified aligned");
        }
    }
}
