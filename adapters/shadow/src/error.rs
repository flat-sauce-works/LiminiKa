// name: adapters/shadow/src/error.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fail-closed `Copy` error taxonomy for pure `Lv.0..2` autonomous `Shadow` search
//! (`0` raw strings, `0 float`, `0 unsafe`, WASM-compatible).

use core::fmt;

use liminika_liminal::ShadowError;

/// Fail-closed boundary error returned by pure `liminika-shadow` classification, budget
/// derivation, zone-monotonic tree expansion, and continuation planning (`Copy`, `0` strings).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShadowSearchError {
    /// Expansion policy or derived budget violated width (`1..=4`), depth (`1..=4`), node cap
    /// (`1..=85`), chunk cap (`>= 1`), or headroom threshold ordering.
    InvalidBudget,
    /// Attempted to mint a [`crate::SealedConstraintHandle`] with zero identifier, unknown
    /// policy tag bits, or an `UNTRUSTED_IN` origin tag.
    UntrustedConstraintSource,
    /// Attempted to admit a confidential, local-only, or egress-blocking signal, context frame,
    /// or constraint handle into a [`crate::PublicShadowTree`].
    ZoneContamination,
    /// Referenced parent node does not exist, is already pruned, or has invalid/occupied slot
    /// index (`slot >= budget.width`).
    InvalidParentNode,
    /// Expansion exceeded the active budget's maximum tree depth (`<= 4`).
    DepthLimitReached,
    /// Tree reached its active bounded node capacity (`<= 85`).
    NodeBudgetExhausted,
    /// Supplied observation signal violated fixed-point wire bounds or reserved-bit invariants.
    InvalidSignal,
    /// Underlying `Lv.0` width-4 [`ShadowError`] rejected frame construction.
    ShadowFrame(ShadowError),
}

impl fmt::Display for ShadowSearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidBudget => f.write_str("invalid shadow expansion policy or budget"),
            Self::UntrustedConstraintSource => {
                f.write_str("constraint handle cannot be minted from untrusted or zero source")
            }
            Self::ZoneContamination => {
                f.write_str("confidential input or handle rejected by public shadow tree")
            }
            Self::InvalidParentNode => {
                f.write_str("invalid, pruned, or full parent slot in shadow search tree")
            }
            Self::DepthLimitReached => f.write_str("shadow search tree reached maximum depth"),
            Self::NodeBudgetExhausted => {
                f.write_str("shadow search tree exhausted bounded node capacity")
            }
            Self::InvalidSignal => {
                f.write_str("observation signal violated fixed-point or reserved-bit bounds")
            }
            Self::ShadowFrame(err) => write!(f, "lv0 shadow frame error: {err}"),
        }
    }
}

impl std::error::Error for ShadowSearchError {}

impl From<ShadowError> for ShadowSearchError {
    #[inline(always)]
    fn from(err: ShadowError) -> Self {
        Self::ShadowFrame(err)
    }
}
