// name: substrate/interpretation/runtime/src/confinement/broadcast.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Irreversible broadcast-mode confinement ([`PublicOnlyLockWitness`], [`BroadcastProfile`],
//! [`PublicBroadcastView`], [`BroadcastFrame`]) enforcing monotonic `PublicOnly` lockout and
//! compile-time exclusion of confined types (`0 unsafe`, `0 float`, `0 std::fs`, WASM-compatible).

use std::fmt;

use liminika_liminal::LogicalEpoch;

use crate::runtime::Runtime;
use crate::telemetry_map::{BoundaryStrain, MapFilter, MapTelemetrySnapshot};
use crate::whole_view::WholeView;

/// Affine (non-`Copy`, non-`Clone`) monotonic lock witness proving irreversible
/// `TelemetryScope::PublicOnly` confinement on a [`Runtime`].
///
/// External crates cannot clone (`E0277`) or forge (`E0599`) a witness directly:
///
/// ```compile_fail,E0277
/// use liminika_runtime::PublicOnlyLockWitness;
///
/// fn require_clone<T: Clone>(_: T) {}
/// fn cannot_clone(w: PublicOnlyLockWitness) {
///     require_clone(w);
/// }
/// ```
///
/// ```compile_fail,E0599
/// use liminika_runtime::PublicOnlyLockWitness;
///
/// let _forged = PublicOnlyLockWitness::new(0, 0);
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct PublicOnlyLockWitness {
    base_macro_epoch: u32,
    public_base_crc32: u32,
}

impl PublicOnlyLockWitness {
    #[inline(always)]
    #[must_use]
    pub(crate) const fn new(base_macro_epoch: u32, public_base_crc32: u32) -> Self {
        Self {
            base_macro_epoch,
            public_base_crc32,
        }
    }

    /// Returns the macro epoch at which public-only lock was acquired.
    #[inline(always)]
    #[must_use]
    pub const fn base_macro_epoch(&self) -> u32 {
        self.base_macro_epoch
    }

    /// Returns the immutable `public_base_crc32` pinned when the lock was acquired.
    #[inline(always)]
    #[must_use]
    pub const fn public_base_crc32(&self) -> u32 {
        self.public_base_crc32
    }
}

/// Structured fail-closed error returned by [`BroadcastProfile`] (`Copy`, zero raw strings).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BroadcastError {
    /// Target [`Runtime`] has not irreversibly latched `PublicOnly` broadcast lockout.
    RuntimeNotLocked,
    /// Target [`Runtime`] or [`PublicBroadcastView`] carries a different `public_base_crc32`.
    GraphMismatch {
        /// `public_base_crc32` bound inside the [`BroadcastProfile`].
        expected_crc32: u32,
        /// `public_base_crc32` observed on the target runtime or view.
        observed_crc32: u32,
    },
}

impl fmt::Display for BroadcastError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::RuntimeNotLocked => {
                f.write_str("runtime has not latched irreversible public-only broadcast lockout")
            }
            Self::GraphMismatch {
                expected_crc32,
                observed_crc32,
            } => write!(
                f,
                "broadcast profile graph mismatch (expected 0x{expected_crc32:08X}, \
                 observed 0x{observed_crc32:08X})"
            ),
        }
    }
}

impl std::error::Error for BroadcastError {}

/// Zero-copy, type-level `PublicOnly` view guaranteed to originate strictly from a
/// broadcast-locked [`Runtime`] (`TelemetryScope::PublicOnly` only; cannot carry confined data).
#[derive(Debug, Clone, Copy)]
pub struct PublicBroadcastView<'a> {
    inner: WholeView<'a>,
    public_base_crc32: u32,
}

const _: () = assert!(core::mem::size_of::<PublicBroadcastView<'_>>() <= 32);

impl<'a> PublicBroadcastView<'a> {
    #[inline(always)]
    #[must_use]
    pub(crate) const fn new(inner: WholeView<'a>, public_base_crc32: u32) -> Self {
        Self {
            inner,
            public_base_crc32,
        }
    }

    /// Returns the immutable `public_base_crc32` of the projected public graph.
    #[inline(always)]
    #[must_use]
    pub const fn public_base_crc32(&self) -> u32 {
        self.public_base_crc32
    }

    /// Returns the completed `PublicOnly` macro epoch.
    #[inline(always)]
    #[must_use]
    pub const fn effective_macro_epoch(&self) -> LogicalEpoch {
        self.inner.effective_macro_epoch()
    }

    /// Returns the count of public-eligible spaces visible in this broadcast projection.
    #[inline]
    #[must_use]
    pub fn visible_space_count(&self) -> usize {
        self.inner.visible_space_count()
    }

    /// Borrows the live `PublicOnly` [`MapTelemetrySnapshot`].
    #[inline(always)]
    #[must_use]
    pub fn live_telemetry(&self) -> &'a MapTelemetrySnapshot {
        self.inner.live_telemetry()
    }

    /// Borrows the committed prior-epoch (`t - 1`) `PublicOnly` [`MapTelemetrySnapshot`].
    #[inline(always)]
    #[must_use]
    pub fn prior_telemetry(&self) -> &'a MapTelemetrySnapshot {
        self.inner.prior_telemetry()
    }

    /// Returns the live `PublicOnly` [`BoundaryStrain`].
    #[inline(always)]
    #[must_use]
    pub fn boundary_strain(&self) -> BoundaryStrain {
        self.inner.boundary_strain()
    }

    /// Returns the prior-epoch (`t - 1`) `PublicOnly` [`BoundaryStrain`].
    #[inline(always)]
    #[must_use]
    pub fn prior_boundary_strain(&self) -> BoundaryStrain {
        self.inner.prior_boundary_strain()
    }

    /// Renders the strictly `PublicOnly` escaped live Mermaid topology map.
    #[must_use]
    pub fn render_live_mermaid(&self, filter: MapFilter) -> String {
        self.inner.render_live_mermaid(filter)
    }
}

/// Deterministic public-only broadcast output snapshot emitted strictly from a
/// [`PublicBroadcastView`] under an active [`BroadcastProfile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BroadcastFrame {
    /// Immutable `public_base_crc32` of the broadcast graph.
    pub public_base_crc32: u32,
    /// Completed `PublicOnly` macro epoch.
    pub public_macro_epoch: LogicalEpoch,
    /// Public-eligible visible space count.
    pub visible_space_count: usize,
    /// Live `PublicOnly` telemetry snapshot.
    pub live_telemetry: MapTelemetrySnapshot,
    /// Prior-epoch (`t - 1`) `PublicOnly` telemetry snapshot.
    pub prior_telemetry: MapTelemetrySnapshot,
    /// Live `PublicOnly` boundary strain.
    pub boundary_strain: BoundaryStrain,
    /// Prior-epoch (`t - 1`) `PublicOnly` boundary strain.
    pub prior_boundary_strain: BoundaryStrain,
    /// Escaped `PublicOnly` live Mermaid topology map.
    pub mermaid_map: String,
}

/// Irreversible (non-`Copy`, non-`Clone`) public-only broadcast session profile.
///
/// Acquired exclusively via [`Runtime::lock_broadcast_profile`] (or
/// [`Self::from_locked_runtime`] for a runtime already locked by [`Runtime::new_public_in_memory`]).
/// Because the underlying [`PublicOnlyLockWitness`] is strictly monotonic, no unlock API exists on
/// either [`BroadcastProfile`] or [`Runtime`].
///
/// 1. Affine move-only ownership prevents copying (`E0382`):
///
/// ```compile_fail,E0382
/// use liminika_runtime::BroadcastProfile;
///
/// fn consume(_: BroadcastProfile) {}
/// fn cannot_reuse(p: BroadcastProfile) {
///     consume(p);
///     consume(p);
/// }
/// ```
///
/// 2. No unlock method exists during an active broadcast session (`E0599`):
///
/// ```compile_fail,E0599
/// use liminika_runtime::BroadcastProfile;
///
/// fn cannot_unlock(p: &mut BroadcastProfile) {
///     p.unlock();
/// }
/// ```
///
/// 3. Output emission rejects non-public types such as [`crate::OverlaySnapshot`] or
///    [`crate::TelemetryScope`] at compile time (`E0308`):
///
/// ```compile_fail,E0308
/// use liminika_runtime::{BroadcastProfile, MapFilter, TelemetryScope};
///
/// fn reject_local_scope(p: &BroadcastProfile) {
///     let _ = p.emit_frame(&TelemetryScope::LocalInclusive, MapFilter::All);
/// }
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct BroadcastProfile {
    public_base_crc32: u32,
    locked_at_public_epoch: u32,
    locked_at_macro_epoch: u32,
}

impl BroadcastProfile {
    #[inline(always)]
    #[must_use]
    pub(crate) const fn new(
        public_base_crc32: u32,
        locked_at_public_epoch: u32,
        locked_at_macro_epoch: u32,
    ) -> Self {
        Self {
            public_base_crc32,
            locked_at_public_epoch,
            locked_at_macro_epoch,
        }
    }

    /// Derives a [`BroadcastProfile`] from a [`Runtime`] that has already irreversibly latched its
    /// [`PublicOnlyLockWitness`] (e.g., constructed via [`Runtime::new_public_in_memory`]).
    ///
    /// # Errors
    /// Returns [`BroadcastError::RuntimeNotLocked`] when `rt` is not public-only locked.
    pub fn from_locked_runtime(rt: &Runtime) -> Result<Self, BroadcastError> {
        let Some(witness) = rt.public_only_lock_witness() else {
            return Err(BroadcastError::RuntimeNotLocked);
        };
        Ok(Self::new(
            witness.public_base_crc32(),
            rt.public_whole_view().effective_macro_epoch().raw(),
            witness.base_macro_epoch(),
        ))
    }

    /// Returns the immutable `public_base_crc32` bound to this broadcast session.
    #[inline(always)]
    #[must_use]
    pub const fn public_base_crc32(&self) -> u32 {
        self.public_base_crc32
    }

    /// Returns the `PublicOnly` macro epoch at which broadcast lockout was latched.
    #[inline(always)]
    #[must_use]
    pub const fn locked_at_public_epoch(&self) -> u32 {
        self.locked_at_public_epoch
    }

    /// Returns the global macro epoch at which the underlying [`PublicOnlyLockWitness`] was
    /// latched.
    #[inline(always)]
    #[must_use]
    pub const fn locked_at_macro_epoch(&self) -> u32 {
        self.locked_at_macro_epoch
    }

    /// Projects a zero-copy, type-level [`PublicBroadcastView`] over `rt` after verifying that
    /// `rt` is irreversibly broadcast-locked and matches [`Self::public_base_crc32`].
    ///
    /// # Errors
    /// Returns [`BroadcastError::RuntimeNotLocked`] or [`BroadcastError::GraphMismatch`].
    pub fn view<'a>(&self, rt: &'a Runtime) -> Result<PublicBroadcastView<'a>, BroadcastError> {
        if !rt.is_public_only_locked() {
            return Err(BroadcastError::RuntimeNotLocked);
        }
        let observed = rt.graph().public_base_crc32();
        if observed != self.public_base_crc32 {
            return Err(BroadcastError::GraphMismatch {
                expected_crc32: self.public_base_crc32,
                observed_crc32: observed,
            });
        }
        Ok(PublicBroadcastView::new(rt.public_whole_view(), observed))
    }

    /// Emits a deterministic public-only [`BroadcastFrame`] strictly from a type-checked
    /// [`PublicBroadcastView`] matching [`Self::public_base_crc32`].
    ///
    /// # Errors
    /// Returns [`BroadcastError::GraphMismatch`] if `view` belongs to a different graph.
    pub fn emit_frame(
        &self,
        view: &PublicBroadcastView<'_>,
        filter: MapFilter,
    ) -> Result<BroadcastFrame, BroadcastError> {
        let observed = view.public_base_crc32();
        if observed != self.public_base_crc32 {
            return Err(BroadcastError::GraphMismatch {
                expected_crc32: self.public_base_crc32,
                observed_crc32: observed,
            });
        }
        Ok(BroadcastFrame {
            public_base_crc32: observed,
            public_macro_epoch: view.effective_macro_epoch(),
            visible_space_count: view.visible_space_count(),
            live_telemetry: *view.live_telemetry(),
            prior_telemetry: *view.prior_telemetry(),
            boundary_strain: view.boundary_strain(),
            prior_boundary_strain: view.prior_boundary_strain(),
            mermaid_map: view.render_live_mermaid(filter),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_only_lock_witness_and_broadcast_errors_format_cleanly() {
        let lock = PublicOnlyLockWitness::new(9, 0x1234_5678);
        assert_eq!(lock.base_macro_epoch(), 9);
        assert_eq!(lock.public_base_crc32(), 0x1234_5678);
        assert!(!BroadcastError::RuntimeNotLocked.to_string().is_empty());
        assert!(
            !BroadcastError::GraphMismatch {
                expected_crc32: 1,
                observed_crc32: 2,
            }
            .to_string()
            .is_empty()
        );
    }
}
