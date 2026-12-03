// name: src/liminal/src/axiom/lacuna.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure integer finite observation gap classification (`Unobserved`, `SelfRef`, `Exterior`,
//! `Undefined`).
//!
//! Strictly `#![no_std]`, zero floats, zero mutual dependency on [`super::cut`].

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use crate::invariants::{
    LACUNA_CODE_EXTERIOR, LACUNA_CODE_SELF_REF, LACUNA_CODE_UNDEFINED, LACUNA_CODE_UNOBSERVED,
    Q7_FAULT_BIT,
};
use crate::select::branchless_select_u8;

/// Structured 4-state finite observation reading distinguishing normal non-observation
/// (`Unobserved`) from fault breakdown (`Undefined`), alongside observed stationary self-reference
/// (`SelfRef`) and exterior difference (`Exterior`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Lacuna {
    /// Well-defined zero-aperture non-observation (`observed == false`).
    #[default]
    Unobserved = LACUNA_CODE_UNOBSERVED,
    /// Observed zero/deadband difference denoting stationary self-reference (`delta <= eps_self`).
    SelfRef = LACUNA_CODE_SELF_REF,
    /// Observed exterior difference beyond self deadband (`delta > eps_self`).
    Exterior = LACUNA_CODE_EXTERIOR,
    /// Fault or out-of-range undefined state requiring immediate fail-closed isolation.
    Undefined = LACUNA_CODE_UNDEFINED,
}

impl Lacuna {
    /// Decodes a compact `u8` discriminant (`0` = `Unobserved`, `1` = `SelfRef`, `2` = `Exterior`,
    /// `3` or any unrecognized code = `Undefined`).
    #[inline(always)]
    #[must_use]
    pub const fn from_code(code: u8) -> Self {
        match code {
            LACUNA_CODE_UNOBSERVED => Self::Unobserved,
            LACUNA_CODE_SELF_REF => Self::SelfRef,
            LACUNA_CODE_EXTERIOR => Self::Exterior,
            _ => Self::Undefined,
        }
    }

    /// Returns the compact `u8` discriminant (`0..=3`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Returns `true` when the reading was observed (either [`Self::SelfRef`] or
    /// [`Self::Exterior`]).
    #[inline(always)]
    #[must_use]
    pub const fn observed(self) -> bool {
        matches!(self, Self::SelfRef | Self::Exterior)
    }

    /// Returns `true` when the reading is well-defined (not [`Self::Undefined`]).
    #[inline(always)]
    #[must_use]
    pub const fn is_defined(self) -> bool {
        !matches!(self, Self::Undefined)
    }

    /// Classifies a Q0.7 reading `(observed, delta_q7)` against `eps_self_q7`.
    ///
    /// Any input with `bit 7 != 0` (`Q7_FAULT_BIT`) classifies fail-closed as [`Self::Undefined`].
    #[inline(always)]
    #[must_use]
    pub const fn from_q7(observed: bool, delta_q7: u8, eps_self_q7: u8) -> Self {
        Self::from_code(classify_lacuna_code_q7(observed, delta_q7, eps_self_q7))
    }

    /// Classifies an externally tare-subtracted Q0.7 excess reading (`excess_q7 == 0` ->
    /// `SelfRef`, `excess_q7 > 0` -> `Exterior`, `bit 7 != 0` -> `Undefined`).
    #[inline(always)]
    #[must_use]
    pub const fn from_excess_q7(observed: bool, excess_q7: u8) -> Self {
        Self::from_q7(observed, excess_q7, 0)
    }
}

/// Branchlessly encodes `(observed, delta_q7, eps_self_q7)` into a `Lacuna` discriminant byte
/// (`0` = `Unobserved`, `1` = `SelfRef`, `2` = `Exterior`, `3` = `Undefined` when `bit 7 != 0`).
#[inline(always)]
#[must_use]
pub const fn classify_lacuna_code_q7(observed: bool, delta_q7: u8, eps_self_q7: u8) -> u8 {
    let fault = ((delta_q7 | eps_self_q7) & Q7_FAULT_BIT) != 0;
    let active_code = branchless_select_u8(
        delta_q7 <= eps_self_q7,
        LACUNA_CODE_SELF_REF,
        LACUNA_CODE_EXTERIOR,
    );
    let defined_code = branchless_select_u8(observed, active_code, LACUNA_CODE_UNOBSERVED);
    branchless_select_u8(fault, LACUNA_CODE_UNDEFINED, defined_code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lacuna_integer_classification_and_fault_isolation() {
        assert_eq!(Lacuna::from_q7(false, 0, 4), Lacuna::Unobserved);
        assert_eq!(Lacuna::from_q7(true, 0, 4), Lacuna::SelfRef);
        assert_eq!(Lacuna::from_q7(true, 4, 4), Lacuna::SelfRef);
        assert_eq!(Lacuna::from_q7(true, 5, 4), Lacuna::Exterior);
        assert_eq!(Lacuna::from_q7(false, 0x80, 0), Lacuna::Undefined);
        assert_eq!(Lacuna::from_q7(true, 0, 0x80), Lacuna::Undefined);
        assert_eq!(Lacuna::from_excess_q7(true, 0), Lacuna::SelfRef);
        assert_eq!(Lacuna::from_excess_q7(true, 1), Lacuna::Exterior);
        assert_eq!(Lacuna::from_excess_q7(false, 10), Lacuna::Unobserved);

        assert!(!Lacuna::Unobserved.observed());
        assert!(Lacuna::Unobserved.is_defined());
        assert!(Lacuna::SelfRef.observed());
        assert!(Lacuna::Exterior.observed());
        assert!(!Lacuna::Undefined.observed());
        assert!(!Lacuna::Undefined.is_defined());
        assert_eq!(Lacuna::from_code(255), Lacuna::Undefined);
    }
}
