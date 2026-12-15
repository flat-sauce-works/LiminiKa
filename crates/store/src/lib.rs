// name: crates/store/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cold-path persistence, cryptographic integrity, and `.lmnkp` distribution packaging
//! (`liminika-store`, `#![forbid(unsafe_code)]`).
//!
//! Confines all filesystem I/O and the 5 audited Ed2024 cryptographic crates (`blake3`,
//! `ed25519-dalek`, `getrandom`, `sha2`, `zeroize`) strictly outside the pure in-memory
//! `liminika-host` crate:
//! - [`path_guard`]: Local filesystem Track B sanitizer, Windows device-path guard, and confined
//!   symlink-escape guard (re-exporting pure Track A rules from `liminika-host::path_policy`).
//! - [`integrity`]: `0xFF03` BLAKE3 (default) / `0xFF01` SHA-256 + `0xFF02` Ed25519
//!   `verify_strict` sealing.
//! - [`state_io`]: Universal `.lmnkl` dormant state codec + atomic [`LocalStateStore`]
//!   implementing [`liminika_host::SpaceStateStore`] with fail-closed `.corrupt` quarantine.
//! - [`spec_bridge`]: Zero-duplication `.lmnk` [`liminika_spec::SpecDocument`] ->
//!   [`liminika_host::TopologyAtlas`] compiler bridge.
//! - [`package`]: 64B-aligned Store-only `.lmnkp` packer/verifier with three-stage validation and
//!   content-addressed immutable resource containers (`CONTAINER_FLAG_IMMUTABLE`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod fs_io;
mod zip_codec;

/// Audited BLAKE3 (`0xFF03`) / SHA-256 (`0xFF01`) and strict Ed25519 (`0xFF02`) integrity layer.
pub mod integrity;
/// 64B-aligned Store-only `.lmnkp` packer/verifier with three-stage validation & immutable assets.
pub mod package;
/// Local filesystem path sanitizer and confined-directory symlink guard (Track B + Track A re-export).
pub mod path_guard;
/// Zero-duplication `.lmnk` spec -> `AtlasBlueprint` / `TopologyAtlas` compiler bridge.
pub mod spec_bridge;
/// Universal `.lmnkl` dormant state codec and atomic `LocalStateStore`.
pub mod state_io;

pub use self::fs_io::{
    LocalFileIoError, ensure_local_output_creatable, read_confined_regular_file,
    same_existing_file_identity, write_atomic_confined_file, write_atomic_local_file,
};
pub use self::integrity::*;
pub use self::package::*;
pub use self::path_guard::*;
pub use self::spec_bridge::*;
pub use self::state_io::*;
