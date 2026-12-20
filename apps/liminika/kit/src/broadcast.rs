// name: apps/liminika/kit/src/broadcast.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Facade 3: Irreversible `PublicOnly` broadcast lockout and type-checked public frame projection
//! (`0 std::fs`, `0 std::net`, `0 unsafe`).

use liminika_runtime::{BroadcastFrame, BroadcastProfile, MapFilter, Runtime};

use crate::error::KitError;

/// Irreversibly latches `PublicOnly` broadcast lockout on `runtime`, scrubbing all confined
/// transient arenas/recall/trace state and returning the affine [`BroadcastProfile`].
///
/// Once entered, no unlock API exists on either `runtime` or the returned [`BroadcastProfile`].
#[must_use]
pub fn enter_broadcast_mode(runtime: &mut Runtime) -> BroadcastProfile {
    runtime.lock_broadcast_profile()
}

/// Derives a [`BroadcastProfile`] from a `runtime` that is already irreversibly public-only
/// locked (e.g., created via [`Runtime::new_public_in_memory`]).
///
/// # Errors
/// Returns [`KitError::Broadcast`] (`RuntimeNotLocked`) if `runtime` is not locked.
pub fn attach_locked_broadcast_profile(runtime: &Runtime) -> Result<BroadcastProfile, KitError> {
    Ok(BroadcastProfile::from_locked_runtime(runtime)?)
}

/// Projects a deterministic strictly-public [`BroadcastFrame`] (including escaped `PublicOnly`
/// Mermaid topology map, `PublicOnly` telemetry, and `PublicOnly` boundary strain) from a
/// broadcast-locked `runtime`.
///
/// # Errors
/// Returns [`KitError::Broadcast`] if `runtime` is unlocked or has a different `public_base_crc32`.
pub fn emit_broadcast_frame(
    profile: &BroadcastProfile,
    runtime: &Runtime,
    filter: MapFilter,
) -> Result<BroadcastFrame, KitError> {
    let view = profile.view(runtime)?;
    Ok(profile.emit_frame(&view, filter)?)
}
