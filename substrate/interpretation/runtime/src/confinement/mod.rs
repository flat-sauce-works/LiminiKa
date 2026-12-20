// name: substrate/interpretation/runtime/src/confinement/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Unified two-zone confinement, orthogonal Biba integrity pinning, irreversible
//! [`BroadcastProfile`] lockout, and compile-time release-disabled [`debug_inspector`]
//! (`0 unsafe`, `0 float`, `0 std::fs`, `0 std::env`, WASM-compatible).
//!
//! Integrates directly with [`crate::overlay::OverlayPool`] and [`crate::runtime::Runtime`] as a
//! single source of truth without duplicating overlay handles or public-only lock latches:
//! - [`biba`]: Orthogonal Biba integrity pin (`(public_base_crc32, base_macro_epoch)`) stamped on
//!   every ephemeral overlay handle to prevent cross-runtime injection and post-drift stepping or
//!   promotion.
//! - [`broadcast`]: Irreversible [`BroadcastProfile`] session latch over [`PublicOnlyLockWitness`]
//!   and type-level [`PublicBroadcastView`] output enforcement (`0`-bit non-interference).
//! - [`debug_inspector`]: Opt-in debug-only structural inspector (`feature = "debug-inspector"`),
//!   hard-rejected at compile time in release builds (`not(debug_assertions)`).

/// Orthogonal Biba integrity pinning for confined overlays over immutable public graphs.
pub mod biba;
/// Irreversible public-only broadcast lockout and type-level public output projection.
pub mod broadcast;
/// Optional debug-only structural runtime inspector (strictly OFF by default and in release).
pub mod debug_inspector;

pub use self::biba::*;
pub use self::broadcast::*;
