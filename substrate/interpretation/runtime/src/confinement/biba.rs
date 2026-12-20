// name: substrate/interpretation/runtime/src/confinement/biba.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Orthogonal Biba integrity pinning ([`BibaIntegrityPin`]) for confined ephemeral overlays.
//!
//! Confidentiality (Bell-LaPadula: `Confined -> Public` no-egress, `INV-09`) and integrity
//! (Biba: preventing unverified or stale public-plane drift from corrupting confined overlays)
//! operate in opposite directions and are modeled independently:
//! - Every [`crate::OverlayHandle`] is stamped at spawn time with the immutable
//!   `(public_base_crc32, base_macro_epoch)` of the owning [`crate::Runtime`].
//! - Passing a handle into a different [`crate::Runtime`] (`public_base_crc32` mismatch) or
//!   stepping/promoting an overlay after the base public plane advances (`base_macro_epoch` drift)
//!   fails closed with [`crate::OverlayError::IntegrityPinMismatch`].

/// Immutable Biba integrity pin binding a confined ephemeral overlay to its owning runtime's
/// public graph digest and public-plane macro epoch (`Copy`, zero raw strings).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BibaIntegrityPin {
    /// Immutable `public_base_crc32` of the owning [`crate::TopologyGraph`] at spawn time.
    pub public_base_crc32: u32,
    /// Completed `TelemetryScope::PublicOnly` macro epoch at spawn time.
    pub base_macro_epoch: u32,
}

impl BibaIntegrityPin {
    /// Captures a Biba integrity pin from `(public_base_crc32, base_macro_epoch)`.
    #[inline(always)]
    #[must_use]
    pub const fn capture(public_base_crc32: u32, base_macro_epoch: u32) -> Self {
        Self {
            public_base_crc32,
            base_macro_epoch,
        }
    }

    /// Returns `true` iff both `public_base_crc32` and `base_macro_epoch` match `current` exactly.
    #[inline(always)]
    #[must_use]
    pub const fn matches_runtime(self, current: Self) -> bool {
        self.public_base_crc32 == current.public_base_crc32
            && self.base_macro_epoch == current.base_macro_epoch
    }

    /// Returns `true` iff the owning graph's `public_base_crc32` matches `current` (used to reject
    /// foreign-runtime handles even during explicit cleanup after epoch drift).
    #[inline(always)]
    #[must_use]
    pub const fn matches_graph(self, current: Self) -> bool {
        self.public_base_crc32 == current.public_base_crc32
    }
}
