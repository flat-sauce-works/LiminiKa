// name: platform/fs/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Frozen physical local filesystem capability layer (`liminika-platform-fs`, `Rank 2`).
//!
//! Confines local filesystem syscalls, symlink/NTFS reparse guards, `PathOpenGuard`, and atomic
//! temporary-file replacement into one zero-dependency crate strictly over `R1 liminika-codec`:
//! - `0` external dependencies (no `getrandom`, no `zeroize`).
//! - `0` `std::net`, `0` `std::process`, `0` `std::env`.
//! - `0` `Rank 0` imports (`Law R2 = 0`).
//! - Delegates Windows owner-only ACL enforcement to an injected [`liminika_codec::FileAclEnforcer`]
//!   (mandatory non-`Option` argument on `#[cfg(windows)]`) and delegates temp-file nonces to an
//!   injected [`liminika_codec::TempNonceSource`].

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Physical local filesystem I/O shell (`std::fs` confined here and in [`path_guard`]).
pub mod fs_io;
/// Local filesystem path sanitizer and confined-directory symlink/reparse guard (Track B).
pub mod path_guard;
/// Physical [`FsSlotStore`] realization of `RawSlotStore` and `LocalBlobStore`.
pub mod slot_store;

pub use self::fs_io::*;
pub use self::path_guard::*;
pub use self::slot_store::*;
