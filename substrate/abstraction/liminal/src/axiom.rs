// name: substrate/abstraction/liminal/src/axiom.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Core type-level boundary primitives of `Lv.0`: four-state [`Lacuna`] classification, the
//! unvalidated [`Unclassified`] carrier, [`TemporalKind`], [`TensionKind`], and graded
//! [`Clearance`] witnesses.
//!
//! An incoming value starts wrapped in [`Unclassified`], which prevents direct borrowing or
//! unwrapping before classification. Classifying it with an observed [`Lacuna`] reading
//! ([`Lacuna::Interior`] or [`Lacuna::Exterior`]) yields a [`Clearance`] at level [`Observed`].
//! Higher authority levels ([`Action`], [`Commit`]) require both an unforgeable clear
//! [`crate::policy::PolicyEvalReport`] witness and an open gate verdict (confined to
//! `liminika-kernel` junction resolution by an `xtask` gate), and can only ever be relaxed downward
//! (`Commit -> Action -> Observed`); no method promotes a clearance upward.
//!
//! ```
//! use liminika_liminal::{
//!     Action, Clearance, Commit, Lacuna, MAX_TAG_CLAUSES, Observed, PolicyTag, TagClause,
//!     Unclassified, eval_tag_clauses,
//! };
//!
//! let lacuna = Lacuna::from_q7(true, 0, 4);
//! assert_eq!(lacuna, Lacuna::Interior);
//! let observed: Clearance<Observed, u32> = match Unclassified::new(7u32).classify(lacuna) {
//!     Ok(c) => c,
//!     Err(_) => unreachable!(),
//! };
//! assert_eq!(*observed.as_ref(), 7);
//!
//! assert!(Unclassified::new(7u32).classify_with(|_| Lacuna::Unobserved).is_err());
//! let classified: Clearance<Observed, u32> = Unclassified::new(7u32)
//!     .classify_with(|&v| Lacuna::from_q7(v > 0, 2, 4))
//!     .unwrap();
//! assert_eq!(*classified.as_ref(), 7);
//!
//! let mut clauses = [TagClause::disabled(); MAX_TAG_CLAUSES];
//! clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
//! let report = eval_tag_clauses(PolicyTag::NONE, &clauses);
//!
//! let commit = Clearance::<Commit, u32>::mint_verified(&report, true, 7).unwrap();
//! let action: Clearance<Action, u32> = commit.relax();
//! let seen: Clearance<Observed, u32> = action.relax();
//! assert_eq!(seen.into_inner(), 7);
//! assert!(Clearance::<Action, u32>::mint_verified(&report, false, 7).is_none());
//! ```
//!
//! 1. An [`Unclassified`] cannot stand in for a [`Clearance`] (`E0308`):
//!
//! ```compile_fail,E0308
//! use liminika_liminal::{Clearance, Observed, Unclassified};
//! fn needs_clearance(_: Clearance<Observed, u32>) {}
//! needs_clearance(Unclassified::new(1u32));
//! ```
//!
//! 2. [`Observed`] cannot be promoted to [`Action`] (`E0277`):
//!
//! ```compile_fail,E0277
//! use liminika_liminal::{Action, Clearance, Lacuna, Observed, Unclassified};
//! let observed: Clearance<Observed, u8> = match Unclassified::new(1u8).classify(Lacuna::Interior) {
//!     Ok(c) => c,
//!     Err(_) => return,
//! };
//! let _up: Clearance<Action, u8> = observed.relax();
//! ```
//!
//! 3. [`Action`] cannot be promoted to [`Commit`] (`E0277`):
//!
//! ```compile_fail,E0277
//! use liminika_liminal::{
//!     Action, Clearance, Commit, MAX_TAG_CLAUSES, PolicyTag, TagClause, eval_tag_clauses,
//! };
//! let clauses = [TagClause::disabled(); MAX_TAG_CLAUSES];
//! let report = eval_tag_clauses(PolicyTag::NONE, &clauses);
//! let action = Clearance::<Action, u8>::mint_verified(&report, true, 1).unwrap();
//! let _up: Clearance<Commit, u8> = action.relax();
//! ```
//!
//! 4. A downstream type cannot add a clearance [`Level`] (`E0277`):
//!
//! ```compile_fail,E0277
//! use liminika_liminal::Level;
//! struct Rogue;
//! impl Level for Rogue {
//!     fn code() -> u8 {
//!         9
//!     }
//! }
//! ```
//!
//! 5. Downstream code cannot forge [`crate::policy::PolicyEvalReport`] via struct literal (`E0451`):
//!
//! ```compile_fail,E0451
//! use liminika_liminal::PolicyEvalReport;
//! let _forged = PolicyEvalReport {
//!     clause_violation_mask: 0,
//!     violated_member_mask: 0,
//!     tag_violation_mask: 0,
//!     active_tag_mask: 0,
//!     violation_count: 0,
//!     status: 1,
//! };
//! ```
//!
//! 6. Downstream code cannot mutate a vetoed [`crate::policy::PolicyEvalReport`] (`E0616`):
//!
//! ```compile_fail,E0616
//! use liminika_liminal::{
//!     MAX_TAG_CLAUSES, POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK, PolicyTag, TagClause, eval_tag_clauses,
//! };
//! let mut clauses = [TagClause::disabled(); MAX_TAG_CLAUSES];
//! clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;
//! let mut report = eval_tag_clauses(PolicyTag::new(POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK), &clauses);
//! report.status = 1;
//! ```
//!
//! 7. An [`Unclassified`] value cannot be borrowed directly via `as_ref()` (`E0599`):
//!
//! ```compile_fail,E0599
//! use liminika_liminal::Unclassified;
//! let raw = Unclassified::new(42u32);
//! let _ = raw.as_ref();
//! ```
//!
//! 8. An [`Unclassified`] value cannot be unwrapped directly via `into_inner()` (`E0599`):
//!
//! ```compile_fail,E0599
//! use liminika_liminal::Unclassified;
//! let raw = Unclassified::new(42u32);
//! let _ = raw.into_inner();
//! ```

use core::marker::PhantomData;
use core::mem::{align_of, size_of};

use crate::epoch::LogicalEpoch;
use crate::invariants::{
    CLEARANCE_CODE_ACTION, CLEARANCE_CODE_COMMIT, CLEARANCE_CODE_OBSERVED, LACUNA_CODE_EXTERIOR,
    LACUNA_CODE_INTERIOR, LACUNA_CODE_UNDEFINED, LACUNA_CODE_UNOBSERVED, LACUNA_LANE_MASK,
    NESTING_FANOUT, POD_SIZE_LACUNA, POD_SIZE_TEMPORAL_KIND, POD_SIZE_TENSION_KIND, Q7_FAULT_BIT,
    TEMPORAL_KIND_TEMPORAL, TEMPORAL_KIND_TIMELESS, TENSION_KIND_BRANCH_DIVERGENCE,
    TENSION_KIND_CLOCK_DRIFT, TENSION_KIND_INTER_TIMELESS, TENSION_KIND_NONE,
    TENSION_KIND_TEMPORAL_TIMELESS, TENSION_KIND_UNOBSERVED_GAP,
};
use crate::policy::PolicyEvalReport;

mod sealed {
    pub trait Sealed {}
}

// ===================================================================
// 1. Temporal Kind & Tension Kind
// ===================================================================

/// Ontological temporal axis separating time-bearing concrete domains (`Temporal`) from passive
/// clockless abstractions (`Timeless`) without conflating them with epistemic safety.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TemporalKind {
    /// Time-bearing concrete domain advancing on logical cut-turn epochs.
    #[default]
    Temporal = TEMPORAL_KIND_TEMPORAL,
    /// Clockless abstract domain whose epoch and residual trace stay frozen.
    Timeless = TEMPORAL_KIND_TIMELESS,
}

impl TemporalKind {
    /// Decodes a wire discriminant (`0 = Temporal`, `1 = Timeless`), returning `None` fail-closed
    /// for any unknown value.
    #[inline(always)]
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            TEMPORAL_KIND_TEMPORAL => Some(Self::Temporal),
            TEMPORAL_KIND_TIMELESS => Some(Self::Timeless),
            _ => None,
        }
    }

    /// Returns the wire discriminant (`0` or `1`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Returns `true` iff this kind is [`Self::Timeless`].
    #[inline(always)]
    #[must_use]
    pub const fn is_timeless(self) -> bool {
        matches!(self, Self::Timeless)
    }
}

/// Non-veto boundary tension classification orthogonal to policy/egress vetoes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TensionKind {
    /// No active non-veto boundary tension.
    #[default]
    None = TENSION_KIND_NONE,
    /// Mismatch between a `Temporal` concrete projection and a `Timeless` abstract projection.
    TemporalTimeless = TENSION_KIND_TEMPORAL_TIMELESS,
    /// Indirect mismatch between two `Timeless` abstractions co-projected onto one concrete cut.
    InterTimeless = TENSION_KIND_INTER_TIMELESS,
    /// Non-veto macro branch divergence (`macro_spread_q7 > 0`).
    BranchDivergence = TENSION_KIND_BRANCH_DIVERGENCE,
    /// Observed temporal age gap or parent-clock drift.
    ClockDrift = TENSION_KIND_CLOCK_DRIFT,
    /// Required concrete port unobserved, triggering on-demand abstract projection.
    UnobservedGap = TENSION_KIND_UNOBSERVED_GAP,
}

impl TensionKind {
    /// Decodes a wire discriminant (`0..=5`), returning `None` fail-closed for any unknown value.
    #[inline(always)]
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            TENSION_KIND_NONE => Some(Self::None),
            TENSION_KIND_TEMPORAL_TIMELESS => Some(Self::TemporalTimeless),
            TENSION_KIND_INTER_TIMELESS => Some(Self::InterTimeless),
            TENSION_KIND_BRANCH_DIVERGENCE => Some(Self::BranchDivergence),
            TENSION_KIND_CLOCK_DRIFT => Some(Self::ClockDrift),
            TENSION_KIND_UNOBSERVED_GAP => Some(Self::UnobservedGap),
            _ => None,
        }
    }

    /// Returns the compact wire discriminant (`0..=5`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Returns `true` iff this tension kind is not [`Self::None`].
    #[inline(always)]
    #[must_use]
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::None)
    }
}

// ===================================================================
// 2. Four-State Lacuna Reading
// ===================================================================

/// Four-state observation reading that never mixes non-observation with fault.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Lacuna {
    /// Non-interfering absence of observation (no input signal present).
    #[default]
    Unobserved = LACUNA_CODE_UNOBSERVED,
    /// Observed difference inside the interior deadband (`delta <= eps_interior`).
    Interior = LACUNA_CODE_INTERIOR,
    /// Observed difference beyond the interior deadband (`delta > eps_interior`).
    Exterior = LACUNA_CODE_EXTERIOR,
    /// Fault or out-of-range reading requiring fail-closed isolation.
    Undefined = LACUNA_CODE_UNDEFINED,
}

impl Lacuna {
    /// Decodes a compact discriminant (`0..=3`) branchlessly; any other code is
    /// [`Self::Undefined`].
    #[inline(always)]
    #[must_use]
    pub const fn from_code(code: u8) -> Self {
        const TABLE: [Lacuna; NESTING_FANOUT] = [
            Lacuna::Unobserved,
            Lacuna::Interior,
            Lacuna::Exterior,
            Lacuna::Undefined,
        ];
        let clamped = if code < LACUNA_CODE_UNDEFINED {
            code
        } else {
            LACUNA_CODE_UNDEFINED
        };
        TABLE[clamped as usize]
    }

    /// Returns the compact discriminant (`0..=3`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Returns `true` for [`Self::Interior`] and [`Self::Exterior`].
    #[inline(always)]
    #[must_use]
    pub const fn observed(self) -> bool {
        matches!(self, Self::Interior | Self::Exterior)
    }

    /// Classifies a Q0.7 reading `(observed, delta_q7)` against `eps_interior_q7`.
    ///
    /// Any input with bit 7 set (`Q7_FAULT_BIT`) classifies fail-closed as [`Self::Undefined`].
    #[inline(always)]
    #[must_use]
    pub const fn from_q7(observed: bool, delta_q7: u8, eps_interior_q7: u8) -> Self {
        if ((delta_q7 | eps_interior_q7) & Q7_FAULT_BIT) != 0 {
            Self::Undefined
        } else if !observed {
            Self::Unobserved
        } else if delta_q7 <= eps_interior_q7 {
            Self::Interior
        } else {
            Self::Exterior
        }
    }

    /// Branchless lossless upward boundary join (bounded join-semilattice):
    /// `Unobserved < Interior < Exterior < Undefined`.
    ///
    /// Any observed [`Self::Exterior`] (or fail-closed [`Self::Undefined`]) reading lifts the
    /// folded outcome and is never diluted or averaged away by surrounding [`Self::Interior`]
    /// readings. No relaxation method from [`Self::Undefined`] downward exists in `Lv.0`.
    #[inline(always)]
    #[must_use]
    pub const fn fold_lossless(self, other: Self) -> Self {
        const TABLE: [Lacuna; NESTING_FANOUT] = [
            Lacuna::Unobserved,
            Lacuna::Interior,
            Lacuna::Exterior,
            Lacuna::Undefined,
        ];
        let a = self as u8;
        let b = other as u8;
        let max_code = if a >= b { a } else { b };
        TABLE[(max_code & LACUNA_LANE_MASK) as usize]
    }
}

// ===================================================================
// 3. Unvalidated Raw Carrier (`Unclassified`)
// ===================================================================

/// Zero-overhead carrier for an unvalidated value prior to [`Lacuna`] observation.
///
/// The wrapped value cannot be borrowed or unwrapped directly; it can only leave this carrier via
/// [`Unclassified::classify`] or [`Unclassified::classify_with`] with an observed [`Lacuna`] reading.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Unclassified<T> {
    value: T,
}

impl<T> Unclassified<T> {
    /// Wraps a value prior to [`Lacuna`] observation.
    #[inline(always)]
    #[must_use]
    pub const fn new(value: T) -> Self {
        Self { value }
    }

    /// Evaluates `classifier(&self.value)` and lifts the value into [`Observed`] clearance only
    /// when the returned [`Lacuna`] is observed; otherwise returns the carrier unchanged.
    ///
    /// # Errors
    /// Returns `Err(self)` when `classifier` yields [`Lacuna::Unobserved`] or [`Lacuna::Undefined`].
    #[inline(always)]
    pub fn classify_with(
        self,
        classifier: impl FnOnce(&T) -> Lacuna,
    ) -> Result<Clearance<Observed, T>, Self> {
        let lacuna = classifier(&self.value);
        self.classify(lacuna)
    }

    /// Consumes the carrier and yields [`Observed`] clearance when `lacuna` is observed; otherwise
    /// returns the carrier unchanged.
    ///
    /// # Errors
    /// Returns `Err(self)` when `lacuna` is [`Lacuna::Unobserved`] or [`Lacuna::Undefined`].
    #[inline(always)]
    pub fn classify(self, lacuna: Lacuna) -> Result<Clearance<Observed, T>, Self> {
        if lacuna.observed() {
            Ok(Clearance::raw(self.value))
        } else {
            Err(self)
        }
    }
}

// ===================================================================
// 4. Graded Clearance (`Observed` <= `Action` <= `Commit`)
// ===================================================================

/// Clearance level: observation only. Holds no external action or commit authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Observed;

/// Clearance level: ephemeral external action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Action;

/// Clearance level: persistent commit into reference state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Commit;

impl sealed::Sealed for Observed {}
impl sealed::Sealed for Action {}
impl sealed::Sealed for Commit {}

/// Sealed marker trait for the three clearance levels.
pub trait Level: sealed::Sealed {
    /// Returns the two-bit `CLEARANCE_CODE_*` carried by pulses for this level.
    fn code() -> u8;
}

impl Level for Observed {
    fn code() -> u8 {
        CLEARANCE_CODE_OBSERVED
    }
}

impl Level for Action {
    fn code() -> u8 {
        CLEARANCE_CODE_ACTION
    }
}

impl Level for Commit {
    fn code() -> u8 {
        CLEARANCE_CODE_COMMIT
    }
}

/// Sealed relation `Self` covers `W` (`Self` is at least as strong as `W`), enabling only
/// downward [`Clearance::relax`].
pub trait Covers<W: Level>: Level {}

impl Covers<Observed> for Observed {}
impl Covers<Observed> for Action {}
impl Covers<Observed> for Commit {}
impl Covers<Action> for Action {}
impl Covers<Action> for Commit {}
impl Covers<Commit> for Commit {}

/// Zero-overhead affine witness that `T` passed the gate of level `L`.
///
/// Intentionally neither `Copy` nor `Clone` so higher-authority witnesses (such as
/// `Clearance<Commit, _>`) can be consumed at most once via move semantics while still permitting
/// shared immutable inspection (`as_ref`) within a turn. Carries an optional logical epoch binding
/// (`bound_epoch`) so in-turn witnesses cannot be replayed across turns.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Clearance<L: Level, T> {
    value: T,
    minted_epoch: Option<LogicalEpoch>,
    _level: PhantomData<L>,
}

impl<L: Level, T> Clearance<L, T> {
    #[inline(always)]
    const fn raw(value: T) -> Self {
        Self {
            value,
            minted_epoch: None,
            _level: PhantomData,
        }
    }

    #[inline(always)]
    const fn raw_at(value: T, epoch: LogicalEpoch) -> Self {
        Self {
            value,
            minted_epoch: Some(epoch),
            _level: PhantomData,
        }
    }

    /// Borrows the cleared value.
    #[inline(always)]
    #[must_use]
    pub const fn as_ref(&self) -> &T {
        &self.value
    }

    /// Returns the logical epoch this clearance witness is bound to, if any.
    #[inline(always)]
    #[must_use]
    pub const fn bound_epoch(&self) -> Option<LogicalEpoch> {
        self.minted_epoch
    }

    /// Consumes the witness and returns the cleared value.
    #[inline(always)]
    #[must_use]
    pub fn into_inner(self) -> T {
        self.value
    }

    /// Relaxes the clearance to a weaker (or equal) level `W`. There is no upward counterpart.
    #[inline(always)]
    #[must_use]
    pub fn relax<W: Level>(self) -> Clearance<W, T>
    where
        L: Covers<W>,
    {
        Clearance {
            value: self.value,
            minted_epoch: self.minted_epoch,
            _level: PhantomData,
        }
    }
}

impl<T> Clearance<Observed, T> {
    /// Transforms an already-observed value into a derived value while remaining strictly at the
    /// [`Observed`] clearance level (never escalates to [`Action`] or [`Commit`]).
    #[inline(always)]
    #[must_use]
    pub fn map_observed<U>(self, f: impl FnOnce(T) -> U) -> Clearance<Observed, U> {
        Clearance {
            value: f(self.value),
            minted_epoch: self.minted_epoch,
            _level: PhantomData,
        }
    }
}

impl<T> Clearance<Action, T> {
    /// Grants [`Action`] clearance only when `report.is_clear()` and `gate_open` both hold.
    ///
    /// Within this workspace, call sites are additionally confined to `liminika-kernel` junction
    /// resolution by an `xtask` gate.
    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    pub fn mint_verified(report: &PolicyEvalReport, gate_open: bool, value: T) -> Option<Self> {
        if report.is_clear() && gate_open {
            Some(Self::raw(value))
        } else {
            None
        }
    }

    /// Grants epoch-bound [`Action`] clearance only when `report.is_clear()` and `gate_open` both
    /// hold. Confined to `liminika-kernel` junction resolution by an `xtask` gate.
    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    pub fn mint_verified_at(
        report: &PolicyEvalReport,
        gate_open: bool,
        epoch: LogicalEpoch,
        value: T,
    ) -> Option<Self> {
        if report.is_clear() && gate_open {
            Some(Self::raw_at(value, epoch))
        } else {
            None
        }
    }
}

impl<T> Clearance<Commit, T> {
    /// Grants [`Commit`] clearance only when `report.is_clear()` and `gate_open` both hold.
    ///
    /// Within this workspace, call sites are additionally confined to `liminika-kernel` junction
    /// resolution by an `xtask` gate.
    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    pub fn mint_verified(report: &PolicyEvalReport, gate_open: bool, value: T) -> Option<Self> {
        if report.is_clear() && gate_open {
            Some(Self::raw(value))
        } else {
            None
        }
    }

    /// Grants epoch-bound [`Commit`] clearance only when `report.is_clear()` and `gate_open` both
    /// hold. Confined to `liminika-kernel` junction resolution by an `xtask` gate.
    #[doc(hidden)]
    #[inline(always)]
    #[must_use]
    pub fn mint_verified_at(
        report: &PolicyEvalReport,
        gate_open: bool,
        epoch: LogicalEpoch,
        value: T,
    ) -> Option<Self> {
        if report.is_clear() && gate_open {
            Some(Self::raw_at(value, epoch))
        } else {
            None
        }
    }
}

/// Overwrites every byte of `buf` with zero in place (`#![no_std]`, `0 unsafe`, `0 alloc`).
///
/// Passes the zeroed slice through [`core::hint::black_box`] to discourage dead-store elimination
/// in pure safe Rust while remaining strictly sound under Miri Strict Provenance. Because this
/// primitive intentionally uses zero `unsafe`, inline assembly, or volatile pointers, it provides
/// best-effort compiler-barrier zeroization rather than a formal hardware/LLVM volatile-store
/// guarantee (cryptographic key material in `platform/crypto` additionally uses `zeroize`).
///
/// # Examples
///
/// ```
/// use liminika_liminal::scrub_bytes_in_place;
///
/// let mut buf = [0x5Au8; 8];
/// scrub_bytes_in_place(&mut buf);
/// assert_eq!(buf, [0u8; 8]);
/// ```
#[inline]
pub fn scrub_bytes_in_place(buf: &mut [u8]) {
    buf.fill(core::hint::black_box(0u8));
    let _ = core::hint::black_box(buf);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Overwrites a single `Copy` value in place with `zero_val` using a `black_box(&mut ...)`
/// barrier and trailing `SeqCst` compiler fence (`#![no_std]`, `0 unsafe`, `0 alloc`).
///
/// Safe Rust note: callers scrubbing security-sensitive `#[repr(C)]` structs rely on explicit
/// zero-initialized padding members (no implicit uninitialized struct padding bytes) so writing
/// `zero_val` covers the entire object representation deterministically.
#[inline]
pub fn scrub_slot_in_place<T: Copy>(slot: &mut T, zero_val: T) {
    *slot = core::hint::black_box(zero_val);
    let _ = core::hint::black_box(slot);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Overwrites every element of a mutable `Copy` slice in place with `zero_val` using
/// `black_box(&mut ...)` barriers and a trailing `SeqCst` compiler fence (`#![no_std]`,
/// `0 unsafe`, `0 alloc`).
#[inline]
pub fn scrub_slice_in_place<T: Copy>(buf: &mut [T], zero_val: T) {
    for slot in buf.iter_mut() {
        *slot = core::hint::black_box(zero_val);
        let _ = core::hint::black_box(slot);
    }
    let _ = core::hint::black_box(buf);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Overwrites the inner payload of `Option<T>` with `Some(zero_val)` before transitioning to
/// `None` so clearing an `Option` cannot leave residual payload bytes behind its discriminant
/// (`#![no_std]`, `0 unsafe`, `0 alloc`).
#[inline]
pub fn scrub_option_in_place<T: Copy>(slot: &mut Option<T>, zero_val: T) {
    *slot = Some(core::hint::black_box(zero_val));
    let _ = core::hint::black_box(&mut *slot);
    *slot = None;
    let _ = core::hint::black_box(slot);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Zero-`unsafe`, `#![no_std]` RAII guard wrapping a fixed-size `[u8; N]` stack buffer that
/// unconditionally zeroes every byte on drop via [`scrub_bytes_in_place`].
pub struct ScrubBytesGuard<const N: usize>([u8; N]);

impl<const N: usize> ScrubBytesGuard<N> {
    /// Constructs a zero-initialized drop-scrubbing byte array guard (avoids by-value stack
    /// copies of secret material; populate in place via [`Self::copy_from_slice`] or
    /// [`Self::as_mut_array`]).
    #[inline]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self([0u8; N])
    }

    /// Copies `src` by reference directly into the guarded buffer without passing a by-value
    /// `[u8; N]` stack temporary.
    #[inline]
    pub fn copy_from_slice(&mut self, src: &[u8; N]) {
        self.0.copy_from_slice(src);
    }

    /// Borrows the guarded byte array immutably.
    #[inline]
    #[must_use]
    pub const fn as_slice(&self) -> &[u8; N] {
        &self.0
    }

    /// Borrows the guarded byte array mutably.
    #[inline]
    #[must_use]
    pub const fn as_mut_array(&mut self) -> &mut [u8; N] {
        &mut self.0
    }
}

impl<const N: usize> Drop for ScrubBytesGuard<N> {
    fn drop(&mut self) {
        scrub_bytes_in_place(&mut self.0);
    }
}

const _: () = {
    assert!(size_of::<Lacuna>() == POD_SIZE_LACUNA);
    assert!(align_of::<Lacuna>() == POD_SIZE_LACUNA);
    assert!(size_of::<TemporalKind>() == POD_SIZE_TEMPORAL_KIND);
    assert!(align_of::<TemporalKind>() == POD_SIZE_TEMPORAL_KIND);
    assert!(size_of::<TensionKind>() == POD_SIZE_TENSION_KIND);
    assert!(align_of::<TensionKind>() == POD_SIZE_TENSION_KIND);
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::epoch::LogicalEpoch;
    use crate::invariants::{MAX_TAG_CLAUSES, POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK};
    use crate::policy::{PolicyTag, TagClause, eval_tag_clauses};

    #[test]
    fn scrub_bytes_in_place_zeroes_non_empty_and_empty_slices() {
        let mut buf = [0xA5u8; 32];
        scrub_bytes_in_place(&mut buf);
        assert_eq!(buf, [0u8; 32]);

        let mut empty: [u8; 0] = [];
        scrub_bytes_in_place(&mut empty);
        assert!(empty.is_empty());
    }

    #[test]
    fn lacuna_classification_fault_isolation_and_codes() {
        assert_eq!(Lacuna::from_q7(false, 0, 4), Lacuna::Unobserved);
        assert_eq!(Lacuna::from_q7(true, 4, 4), Lacuna::Interior);
        assert_eq!(Lacuna::from_q7(true, 5, 4), Lacuna::Exterior);
        assert_eq!(Lacuna::from_q7(false, 0x80, 0), Lacuna::Undefined);
        assert_eq!(Lacuna::from_q7(true, 0, 0x80), Lacuna::Undefined);
        assert!(!Lacuna::Unobserved.observed() && !Lacuna::Undefined.observed());
        assert!(Lacuna::Interior.observed() && Lacuna::Exterior.observed());
        assert_eq!(Lacuna::from_code(255), Lacuna::Undefined);
        assert_eq!(Lacuna::from_code(Lacuna::Exterior.code()), Lacuna::Exterior);
    }

    #[test]
    fn lacuna_fold_lossless_satisfies_bounded_join_semilattice_laws() {
        let all = [
            Lacuna::Unobserved,
            Lacuna::Interior,
            Lacuna::Exterior,
            Lacuna::Undefined,
        ];
        for &a in &all {
            // Idempotence, identity (`Unobserved`), and absorbing element (`Undefined`).
            assert_eq!(a.fold_lossless(a), a);
            assert_eq!(a.fold_lossless(Lacuna::Unobserved), a);
            assert_eq!(Lacuna::Unobserved.fold_lossless(a), a);
            assert_eq!(a.fold_lossless(Lacuna::Undefined), Lacuna::Undefined);
            assert_eq!(Lacuna::Undefined.fold_lossless(a), Lacuna::Undefined);
            for &b in &all {
                // Commutativity.
                assert_eq!(a.fold_lossless(b), b.fold_lossless(a));
                for &c in &all {
                    // Associativity.
                    assert_eq!(
                        a.fold_lossless(b).fold_lossless(c),
                        a.fold_lossless(b.fold_lossless(c))
                    );
                }
            }
        }
        // Exterior lifts Interior and never dilutes back down.
        assert_eq!(
            Lacuna::Interior.fold_lossless(Lacuna::Exterior),
            Lacuna::Exterior
        );
        assert_eq!(
            Lacuna::Exterior.fold_lossless(Lacuna::Interior),
            Lacuna::Exterior
        );
    }

    #[test]
    fn contact_proof_gating_and_downward_relaxation_preserve_invariants() {
        assert!(Unclassified::new(1u8).classify(Lacuna::Unobserved).is_err());
        assert!(Unclassified::new(1u8).classify(Lacuna::Undefined).is_err());
        let obs = Unclassified::new(9u8).classify(Lacuna::Exterior).unwrap();
        assert_eq!(*obs.as_ref(), 9);
        assert_eq!(obs.map_observed(|v| u16::from(v) + 1).into_inner(), 10);

        let rejected_unobs = Unclassified::new(11u8)
            .classify_with(|_| Lacuna::Unobserved)
            .unwrap_err();
        let rejected_undef = rejected_unobs
            .classify_with(|_| Lacuna::Undefined)
            .unwrap_err();
        let accepted = rejected_undef
            .classify_with(|&v| {
                if v > 10 {
                    Lacuna::Exterior
                } else {
                    Lacuna::Interior
                }
            })
            .unwrap();
        assert_eq!(accepted.into_inner(), 11);

        let mut clauses = [TagClause::disabled(); MAX_TAG_CLAUSES];
        clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

        // Unverified and vetoed reports must never mint Action or Commit clearances.
        let unverified = PolicyEvalReport::unverified();
        assert!(Clearance::<Action, u8>::mint_verified(&unverified, true, 5).is_none());
        assert!(Clearance::<Commit, u8>::mint_verified(&unverified, true, 5).is_none());

        let vetoed = eval_tag_clauses(
            PolicyTag::new(POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK),
            &clauses,
        );
        assert!(vetoed.is_vetoed() && !vetoed.is_clear());
        assert!(Clearance::<Action, u8>::mint_verified(&vetoed, true, 5).is_none());
        assert!(Clearance::<Commit, u8>::mint_verified(&vetoed, true, 5).is_none());

        // Clear report mints only when gate_open is true; relaxation is strictly downward.
        let clear = eval_tag_clauses(PolicyTag::NONE, &clauses);
        assert!(clear.is_clear());
        let commit =
            Clearance::<Commit, u8>::mint_verified_at(&clear, true, LogicalEpoch::new(7), 5)
                .unwrap();
        assert_eq!(commit.bound_epoch(), Some(LogicalEpoch::new(7)));
        let action: Clearance<Action, u8> = commit.relax();
        assert_eq!(action.bound_epoch(), Some(LogicalEpoch::new(7)));
        assert_eq!(*action.as_ref(), 5);
        let seen: Clearance<Observed, u8> = action.relax();
        assert_eq!(seen.bound_epoch(), Some(LogicalEpoch::new(7)));
        assert_eq!(seen.into_inner(), 5);
        assert!(Clearance::<Commit, u8>::mint_verified(&clear, false, 5).is_none());
        assert_eq!(Commit::code(), CLEARANCE_CODE_COMMIT);

        // TemporalKind and TensionKind fail-closed discriminant decoding.
        assert_eq!(
            TemporalKind::from_code(TEMPORAL_KIND_TEMPORAL),
            Some(TemporalKind::Temporal)
        );
        assert_eq!(
            TemporalKind::from_code(TEMPORAL_KIND_TIMELESS),
            Some(TemporalKind::Timeless)
        );
        assert_eq!(TemporalKind::from_code(2), None);
        assert!(TemporalKind::Timeless.is_timeless() && !TemporalKind::Temporal.is_timeless());
        assert_eq!(
            TensionKind::from_code(TENSION_KIND_INTER_TIMELESS),
            Some(TensionKind::InterTimeless)
        );
        assert_eq!(TensionKind::from_code(6), None);
        assert!(!TensionKind::None.is_active() && TensionKind::InterTimeless.is_active());
    }
}
