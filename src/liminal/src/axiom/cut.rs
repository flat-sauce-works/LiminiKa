// name: src/liminal/src/axiom/cut.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure unbounded boundary composition axioms (`Refine<O, I>`), cut polarity markers (`Actual` /
//! `Predicted`), two-axis sealed scope trait algebra (`Cuttable` x `Definite`), and type-level
//! separation of observation ([`Observed`]), external actuation ([`ActionPermit`]), and persistent
//! grounding ([`GroundPermit`]).
//!
//! # Authority Separation
//!
//! Level 0 separates three capabilities that must never be conflated:
//! 1. **[`Observed`] (`Resonatable`)**: any definite observed boundary cut (including exterior
//!    excursions and speculative discoveries) may participate in internal resonance and observer
//!    re-gauging (`rescope_from_delta`), but holds **zero** external actuation or grounding power.
//! 2. **[`ActionPermit`] (`Actionable`)**: confirmed interior, boundary-aligned, or explicitly
//!    bridged cuts may mint an ephemeral external action witness (`Indivisible<ActionPermit, T>`).
//! 3. **[`GroundPermit`] (`Groundable`)**: only boundary-anchored non-exterior cuts (or explicitly
//!    clean-confirmed bridges) may mint a persistent memory witness (`Indivisible<GroundPermit, T>`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::marker::PhantomData;
use core::mem::size_of;

mod sealed {
    pub trait Sealed {}
}

// ===================================================================
// 1. Cut Polarity Markers (`Actual` / `Predicted`)
// ===================================================================

/// Polarity marker denoting a confirmed cut face derived from a live physical observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Actual;

/// Polarity marker denoting a virtual cut face projected from an unmarked hypothesis, residual
/// energy trace, or upward abstraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Predicted;

impl sealed::Sealed for Actual {}
impl sealed::Sealed for Predicted {}

/// Sealed marker trait unifying the two boundary cut polarities ([`Actual`] and [`Predicted`]).
pub trait Polarity: sealed::Sealed {
    /// Returns `true` iff this polarity is [`Actual`].
    const IS_ACTUAL: bool;
}

impl Polarity for Actual {
    const IS_ACTUAL: bool = true;
}

impl Polarity for Predicted {
    const IS_ACTUAL: bool = false;
}

// ===================================================================
// 2. Zero-Sized Origin, Region, Closure & Fractal Markers
// ===================================================================

/// Origin marker indicating evaluation started from an established boundary anchor (`anchor -> delta`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FromBoundary;

/// Origin marker indicating evaluation started from an observed difference (`delta -> boundary`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FromDelta;

/// Region marker for self-exclusive interior state ($S \setminus O$).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Interior;

/// Region marker for shared bridge state ($S \cap O$).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Shared;

/// Region marker for observed exterior state ($O \setminus S$, sandbox-isolated).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Exterior;

/// Non-cuttable phase marker for unmarked zero-aperture space outside active boundary scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Unmarked;

/// Terminal undefined boundary marker ($\bot$); inhabits neither [`Scoped`] nor [`Indivisible`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Bottom;

/// Closure phase sealing any [`Resonatable`] cut into an internal observation witness
/// (`Indivisible<Observed, T>`). Holds zero external actuation or grounding authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Observed;

/// Closure phase sealing an [`Actionable`] cut into an ephemeral external action witness
/// (`Indivisible<ActionPermit, T>`). Holds zero persistent grounding authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ActionPermit;

/// Closure phase sealing a [`Groundable`] cut into a persistent crystallization witness
/// (`Indivisible<GroundPermit, T>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct GroundPermit;

/// Zero-sized non-commutative fractal boundary refinement composing outer scope `O` with inner
/// cut `I`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Refine<O, I>(PhantomData<(O, I)>);

impl sealed::Sealed for FromBoundary {}
impl sealed::Sealed for FromDelta {}
impl sealed::Sealed for Interior {}
impl sealed::Sealed for Shared {}
impl sealed::Sealed for Exterior {}
impl sealed::Sealed for Unmarked {}
impl sealed::Sealed for Bottom {}
impl sealed::Sealed for Observed {}
impl sealed::Sealed for ActionPermit {}
impl sealed::Sealed for GroundPermit {}
impl<O, I> sealed::Sealed for Refine<O, I> {}

// ===================================================================
// 3. Sealed Trait Algebra (`Cuttable` x `Definite` x Authority)
// ===================================================================

/// Sealed marker trait for spaces that still admit further boundary cutting.
pub trait Cuttable: sealed::Sealed {}

impl Cuttable for FromBoundary {}
impl Cuttable for FromDelta {}
impl Cuttable for Interior {}
impl Cuttable for Shared {}
impl Cuttable for Exterior {}
impl<O: Cuttable, I: Cuttable> Cuttable for Refine<O, I> {}

/// Sealed marker trait for definite scopes free of [`Unmarked`] and [`Bottom`].
pub trait Definite: sealed::Sealed {}

impl Definite for FromBoundary {}
impl Definite for FromDelta {}
impl Definite for Interior {}
impl Definite for Shared {}
impl Definite for Exterior {}
impl Definite for Observed {}
impl Definite for ActionPermit {}
impl Definite for GroundPermit {}
impl<O: Definite, I: Definite> Definite for Refine<O, I> {}

/// Sealed marker trait for non-cuttable closure phases accepted by [`Indivisible<C, T>`].
pub trait IndivisiblePhase: sealed::Sealed {}

impl IndivisiblePhase for Unmarked {}
impl IndivisiblePhase for Observed {}
impl IndivisiblePhase for ActionPermit {}
impl IndivisiblePhase for GroundPermit {}

/// Sealed marker trait for cuttable scopes eligible to converge into [`Indivisible<Observed, T>`].
///
/// Permits internal observation and resonance for `Interior`, `Shared`, and `Exterior`, while
/// excluding unclassified origins (`FromBoundary`, `FromDelta`), `Unmarked`, and `Bottom`.
pub trait Resonatable: Cuttable + Definite {}

impl Resonatable for Interior {}
impl Resonatable for Shared {}
impl Resonatable for Exterior {}
impl<O: Cuttable + Definite, I: Resonatable> Resonatable for Refine<O, I> {}

/// Sealed marker trait for outer origins eligible to support external actuation.
///
/// Excludes `Exterior`, `Unmarked`, `Bottom`, and observation-only closures.
pub trait ActionOrigin: Definite {}

impl ActionOrigin for FromBoundary {}
impl ActionOrigin for FromDelta {}
impl ActionOrigin for Interior {}
impl ActionOrigin for Shared {}
impl ActionOrigin for ActionPermit {}
impl ActionOrigin for GroundPermit {}
impl<O: ActionOrigin, I: ActionOrigin> ActionOrigin for Refine<O, I> {}

/// Sealed marker trait for cuttable scopes authorized to mint [`Indivisible<ActionPermit, T>`].
///
/// Excludes [`Exterior`] (`BoundaryViolation` and unbridged `SpeculativeDiscovery`), while
/// permitting `Interior`, `VerifiedAligned`, and explicitly bridged `BridgedDiscovery`.
pub trait Actionable: Resonatable + ActionOrigin {}

impl Actionable for Interior {}
impl Actionable for Shared {}
impl<O: Cuttable + ActionOrigin, I: Actionable> Actionable for Refine<O, I> {}

/// Sealed marker trait for outer origins eligible to support persistent grounding.
///
/// Strictly narrower than [`ActionOrigin`]: excludes [`FromDelta`] so delta-originated hypotheses
/// cannot ground directly into persistent memory without explicit clean confirmation.
pub trait GroundedOrigin: ActionOrigin {}

impl GroundedOrigin for FromBoundary {}
impl GroundedOrigin for Interior {}
impl GroundedOrigin for Shared {}
impl GroundedOrigin for GroundPermit {}
impl<O: GroundedOrigin, I: GroundedOrigin> GroundedOrigin for Refine<O, I> {}

/// Sealed marker trait for cuttable scopes authorized to mint [`Indivisible<GroundPermit, T>`].
pub trait Groundable: Actionable + GroundedOrigin {}

impl Groundable for Interior {}
impl Groundable for Shared {}
impl<O: Cuttable + GroundedOrigin, I: Groundable> Groundable for Refine<O, I> {}

// ===================================================================
// 4. Canonical Two-Stage Aliases, Scoped & Indivisible Wrappers
// ===================================================================

/// Boundary-originated reading confirmed within the shared bridge ($S \cap O$).
/// Implements `Resonatable + Actionable + Groundable`.
pub type VerifiedAligned<T> = Scoped<Refine<FromBoundary, Shared>, T>;

/// Boundary-originated reading that diverged into the exterior ($O \setminus S$).
/// Implements `Resonatable` only (`!Actionable`, `!Groundable`).
pub type BoundaryViolation<T> = Scoped<Refine<FromBoundary, Exterior>, T>;

/// Delta-originated exterior reading ($O \setminus S$) pending shared-bridge verification.
/// Implements `Resonatable` only (`!Actionable`, `!Groundable`).
pub type SpeculativeDiscovery<T> = Scoped<Refine<FromDelta, Exterior>, T>;

/// Delta-originated discovery verified across a shared bridge ($S \cap O$).
/// Implements `Resonatable + Actionable`, and requires clean confirmation for [`GroundPermit`].
pub type BridgedDiscovery<T> = Scoped<Refine<FromDelta, Shared>, T>;

/// Zero-overhead `#[repr(transparent)]` coordinate binding payload `T` to a [`Cuttable`] scope `O`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Scoped<O: Cuttable, T> {
    value: T,
    _scope: PhantomData<O>,
}

impl<O: Cuttable, T> Scoped<O, T> {
    #[inline(always)]
    #[must_use]
    pub(super) const fn from_raw(value: T) -> Self {
        Self {
            value,
            _scope: PhantomData,
        }
    }

    /// Consumes the scope wrapper and returns the inner `T`.
    #[inline(always)]
    #[must_use]
    pub fn into_inner(self) -> T {
        self.value
    }

    /// Borrows the wrapped value immutably.
    #[inline(always)]
    #[must_use]
    pub const fn as_ref(&self) -> &T {
        &self.value
    }

    /// Discards any cuttable payload into non-cuttable [`Indivisible<Unmarked, T>`].
    #[inline(always)]
    #[must_use]
    pub fn discard_to_unmarked(self) -> Indivisible<Unmarked, T> {
        Indivisible::from_raw(self.value)
    }
}

impl<O: Cuttable, T> AsRef<T> for Scoped<O, T> {
    #[inline(always)]
    fn as_ref(&self) -> &T {
        &self.value
    }
}

impl<T> Scoped<Interior, T> {
    /// Constructs a payload scoped strictly to self-exclusive [`Interior`] ($S \setminus O$).
    #[inline(always)]
    #[must_use]
    pub const fn interior(value: T) -> Self {
        Self::from_raw(value)
    }
}

impl<T> Scoped<FromBoundary, T> {
    /// Tags a payload at the [`FromBoundary`] origin prior to boundary classification.
    #[inline(always)]
    #[must_use]
    pub const fn from_boundary(value: T) -> Self {
        Self::from_raw(value)
    }
}

impl<T> Scoped<FromDelta, T> {
    /// Tags a payload at the [`FromDelta`] origin prior to boundary classification.
    #[inline(always)]
    #[must_use]
    pub const fn from_delta(value: T) -> Self {
        Self::from_raw(value)
    }
}

impl<O: Resonatable, T> Scoped<O, T> {
    /// Converges any [`Resonatable`] cut into an observation-only [`Indivisible<Observed, T>`].
    #[inline(always)]
    #[must_use]
    pub fn into_observed(self) -> Indivisible<Observed, T> {
        Indivisible::from_raw(self.value)
    }
}

impl<O: Actionable, T> Scoped<O, T> {
    /// Borrows a payload statically guaranteed to satisfy [`Actionable`].
    #[inline(always)]
    #[must_use]
    pub const fn action_ref(&self) -> &T {
        &self.value
    }

    /// Converges an [`Actionable`] cut into an ephemeral [`Indivisible<ActionPermit, T>`].
    #[inline(always)]
    #[must_use]
    pub fn into_action_permit(self) -> Indivisible<ActionPermit, T> {
        Indivisible::from_raw(self.value)
    }
}

impl<O: Groundable, T> Scoped<O, T> {
    /// Borrows a payload statically guaranteed to satisfy [`Groundable`].
    #[inline(always)]
    #[must_use]
    pub const fn grounded_ref(&self) -> &T {
        &self.value
    }

    /// Converges a [`Groundable`] cut into a persistent [`Indivisible<GroundPermit, T>`].
    #[inline(always)]
    #[must_use]
    pub fn into_ground_permit(self) -> Indivisible<GroundPermit, T> {
        Indivisible::from_raw(self.value)
    }
}

/// Zero-overhead `#[repr(transparent)]` non-cuttable payload bound to an [`IndivisiblePhase`]
/// (`Unmarked`, `Observed`, `ActionPermit`, or `GroundPermit`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Indivisible<C: IndivisiblePhase, T> {
    value: T,
    _phase: PhantomData<C>,
}

impl<C: IndivisiblePhase, T> Indivisible<C, T> {
    #[inline(always)]
    #[must_use]
    pub(super) const fn from_raw(value: T) -> Self {
        Self {
            value,
            _phase: PhantomData,
        }
    }

    /// Borrows the non-cuttable payload immutably.
    #[inline(always)]
    #[must_use]
    pub const fn as_ref(&self) -> &T {
        &self.value
    }

    /// Consumes the non-cuttable wrapper and returns the inner `T`.
    #[inline(always)]
    #[must_use]
    pub fn into_inner(self) -> T {
        self.value
    }
}

impl<C: IndivisiblePhase + Definite, T> Indivisible<C, T> {
    /// Re-observes a definite closure under a new [`FromDelta`] observer gauge.
    #[inline(always)]
    #[must_use]
    pub fn rescope_from_delta(self) -> Scoped<FromDelta, T> {
        Scoped::from_raw(self.value)
    }
}

impl<C: IndivisiblePhase + GroundedOrigin, T> Indivisible<C, T> {
    /// Re-observes a grounded closure under a new [`FromBoundary`] anchor gauge.
    #[inline(always)]
    #[must_use]
    pub fn rescope_from_boundary(self) -> Scoped<FromBoundary, T> {
        Scoped::from_raw(self.value)
    }
}

impl<C: IndivisiblePhase, T> AsRef<T> for Indivisible<C, T> {
    #[inline(always)]
    fn as_ref(&self) -> &T {
        &self.value
    }
}

impl<T> Indivisible<Unmarked, T> {
    /// Constructs a payload in non-cuttable zero-aperture [`Unmarked`] space.
    #[inline(always)]
    #[must_use]
    pub const fn unmarked(value: T) -> Self {
        Self::from_raw(value)
    }

    /// Sole interpretation escape from [`Unmarked`] into cuttable [`FromDelta`] hypothesis scope.
    #[inline(always)]
    #[must_use]
    pub fn interpret_from_delta(self) -> Scoped<FromDelta, T> {
        Scoped::from_raw(self.value)
    }
}

impl<T> Indivisible<ActionPermit, T> {
    /// Relaxes an [`ActionPermit`] witness down to an observation-only [`Observed`] witness.
    #[inline(always)]
    #[must_use]
    pub fn into_observed(self) -> Indivisible<Observed, T> {
        Indivisible::from_raw(self.value)
    }
}

impl<T> Indivisible<GroundPermit, T> {
    /// Relaxes a [`GroundPermit`] witness down to an ephemeral [`ActionPermit`] witness.
    #[inline(always)]
    #[must_use]
    pub fn into_action_permit(self) -> Indivisible<ActionPermit, T> {
        Indivisible::from_raw(self.value)
    }

    /// Relaxes a [`GroundPermit`] witness down to an observation-only [`Observed`] witness.
    #[inline(always)]
    #[must_use]
    pub fn into_observed(self) -> Indivisible<Observed, T> {
        Indivisible::from_raw(self.value)
    }
}

/// Open compile-time zero-byte domain metadata for payloads carried inside [`Indivisible<C, T>`].
pub trait AbstractDomain {
    /// Concise, stable domain identifier (zero runtime storage overhead).
    const DOMAIN_ID: &'static str;
}

impl<C: IndivisiblePhase, T: AbstractDomain> Indivisible<C, T> {
    /// Returns the compile-time domain identifier for `T` with zero runtime overhead.
    #[inline(always)]
    #[must_use]
    pub const fn domain_id(&self) -> &'static str {
        T::DOMAIN_ID
    }
}

const _: () = {
    assert!(Actual::IS_ACTUAL);
    assert!(!Predicted::IS_ACTUAL);
    assert!(size_of::<Actual>() == 0);
    assert!(size_of::<Predicted>() == 0);
    assert!(size_of::<FromBoundary>() == 0);
    assert!(size_of::<FromDelta>() == 0);
    assert!(size_of::<Interior>() == 0);
    assert!(size_of::<Shared>() == 0);
    assert!(size_of::<Exterior>() == 0);
    assert!(size_of::<Unmarked>() == 0);
    assert!(size_of::<Bottom>() == 0);
    assert!(size_of::<Observed>() == 0);
    assert!(size_of::<ActionPermit>() == 0);
    assert!(size_of::<GroundPermit>() == 0);
    assert!(size_of::<Refine<FromBoundary, Shared>>() == 0);
    assert!(size_of::<Scoped<Interior, u64>>() == size_of::<u64>());
    assert!(size_of::<Indivisible<Unmarked, u64>>() == size_of::<u64>());
    assert!(size_of::<Indivisible<Observed, u64>>() == size_of::<u64>());
    assert!(size_of::<Indivisible<ActionPermit, u64>>() == size_of::<u64>());
    assert!(size_of::<Indivisible<GroundPermit, u64>>() == size_of::<u64>());
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authority_hierarchy_and_relaxation_work_zero_cost() {
        let interior = Scoped::interior(42u32);
        assert_eq!(*interior.action_ref(), 42);
        assert_eq!(*interior.grounded_ref(), 42);

        let gp: Indivisible<GroundPermit, u32> = interior.into_ground_permit();
        let ap: Indivisible<ActionPermit, u32> = gp.into_action_permit();
        let obs: Indivisible<Observed, u32> = ap.into_observed();
        assert_eq!(*obs.as_ref(), 42);

        let re_delta = obs.rescope_from_delta();
        let unmarked = re_delta.discard_to_unmarked();
        assert_eq!(unmarked.interpret_from_delta().into_inner(), 42);

        let re_bound = gp.rescope_from_boundary();
        assert_eq!(re_bound.into_inner(), 42);
    }

    #[test]
    fn open_abstract_domain_metadata_is_zero_cost() {
        #[repr(transparent)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        struct SensorReading(u64);

        impl AbstractDomain for SensorReading {
            const DOMAIN_ID: &'static str = "sensor.reading";
        }

        let permit = Scoped::interior(SensorReading(99)).into_action_permit();
        assert_eq!(permit.domain_id(), "sensor.reading");
        assert_eq!(
            size_of::<Indivisible<ActionPermit, SensorReading>>(),
            size_of::<u64>()
        );
    }
}
