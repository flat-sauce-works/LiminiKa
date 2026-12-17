// name: platform/process/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Frozen physical child-process capability bridge (`liminika-platform-process`, `Rank 2`).
//!
//! Confines verified child-process spawning and Windows System32 owner-only ACL enforcement
//! (`whoami.exe` + `icacls.exe`) into one zero-dependency crate strictly over `R1 liminika-runtime`:
//! - `0` external dependencies.
//! - `0` `std::net`.
//! - `0` `Rank 0` imports (`Law R2 = 0`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Windows System32 owner-only ACL realization of [`liminika_runtime::FileAclEnforcer`].
pub mod acl;
/// Verified non-shell child-process launcher consuming [`liminika_runtime::VerifiedLaunchPermit`].
pub mod launcher;

pub use self::acl::*;
pub use self::launcher::*;
