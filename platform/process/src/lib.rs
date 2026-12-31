// name: platform/process/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Physical child-process capability layer (`liminika-platform-process`, `Rank 2`).
//!
//! Confines verified child-process spawning, Windows System32 owner-only ACL enforcement
//! (`whoami.exe` + `icacls.exe`), and bounded zero-`unsafe` host physical resource probes
//! (`sysctl`, `nvidia-smi`) into one zero-dependency crate strictly over `R1 liminika-codec`:
//! - `0` external dependencies.
//! - `0` `std::net`.
//! - `0` `Rank 0` imports (`Law R2 = 0`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Windows System32 owner-only ACL realization of [`liminika_codec::FileAclEnforcer`].
pub mod acl;
/// Pure-ASCII, zero-`unsafe` host physical resource subprocess probes (`sysctl`, `nvidia-smi`).
pub mod host_probe;
/// Verified non-shell child-process launcher consuming [`liminika_codec::VerifiedLaunchPermit`].
pub mod launcher;

pub use self::acl::*;
pub use self::host_probe::*;
pub use self::launcher::*;
