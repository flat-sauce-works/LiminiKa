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
    /// Non-tree fixed-capacity container (lane mount slot, Pareto candidate batch, or partition
    /// item slice) exceeded its hard upper bound.
    CapacityExceeded,
    /// Supplied observation signal violated fixed-point wire bounds or reserved-bit invariants.
    InvalidSignal,
    /// Underlying `Lv.0` width-4 [`ShadowError`] rejected frame construction.
    ShadowFrame(ShadowError),
    /// Sector coordinate violated width (`0..=3`), depth (`0..=4`), or trailing-zero invariants.
    InvalidSectorCoord,
    /// Sector tree node pool (`341`) or leaf entry buffer reached capacity.
    SectorCapacityExceeded,
    /// Undirected byte fragment failed UTF-8, length, NUL, control-byte, or BiDi ingress checks.
    InvalidFragmentInput,
    /// Active `Deny` lane left zero admissible `Pull` or `Anchor` region (fail-closed breaker).
    MediationUnsatisfiable,
    /// Lane mediation recursion exceeded the hard bound (`<= 1`).
    MediationRecursionExceeded,
    /// Partition budget cannot satisfy mandatory `Deny` or reserved lane guarantees.
    InsufficientPartitionBudget,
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
            Self::CapacityExceeded => {
                f.write_str("bounded shadow container or batch capacity exceeded")
            }
            Self::InvalidSignal => {
                f.write_str("observation signal violated fixed-point or reserved-bit bounds")
            }
            Self::ShadowFrame(err) => write!(f, "lv0 shadow frame error: {err}"),
            Self::InvalidSectorCoord => {
                f.write_str("sector coordinate violated width, depth, or trailing-zero bounds")
            }
            Self::SectorCapacityExceeded => {
                f.write_str("sector tree exhausted bounded node or leaf entry capacity")
            }
            Self::InvalidFragmentInput => f.write_str(
                "undirected fragment failed fail-closed utf8 or control-byte validation",
            ),
            Self::MediationUnsatisfiable => {
                f.write_str("lane mediation is unsatisfiable under active deny constraints")
            }
            Self::MediationRecursionExceeded => {
                f.write_str("lane mediation exceeded bounded recursion ceiling")
            }
            Self::InsufficientPartitionBudget => {
                f.write_str("partition budget cannot cover mandatory deny or reserved allocations")
            }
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
