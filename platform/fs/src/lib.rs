// name: platform/fs/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Physical local filesystem capability layer (`liminika-platform-fs`, `Rank 2`).
//!
//! Confines local filesystem syscalls, symlink/NTFS reparse guards, `PathOpenGuard`, atomic
//! temporary-file replacement, and bounded Linux `/proc/meminfo` host memory probing into one
//! zero-dependency crate strictly over `R1 liminika-codec`:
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
#[cfg(test)]
mod fs_io_tests;
/// Pure-ASCII, zero-`unsafe` host system memory parser and Linux `/proc/meminfo` probe.
pub mod host_memory;
/// Local OS path guard and confined-directory symlink/reparse sanitizer.
pub mod path_guard;
#[cfg(test)]
mod path_guard_tests;
/// Physical [`FsSlotStore`] realization of `RawSlotStore` and `LocalBlobStore`.
pub mod slot_store;

pub use self::fs_io::*;
pub use self::host_memory::*;
pub use self::path_guard::*;
pub use self::slot_store::*;
