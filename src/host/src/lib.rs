// name: src/host/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic host substrate (`liminika-host`, `Lv.3`, executor-agnostic,
//! `#![forbid(unsafe_code)]`).
//!
//! Built strictly over `Lv.0 liminika-liminal`, `Lv.1 liminika-kernel`, `Lv.2 liminika-core`, and
//! `Lv.3 liminika-dsl` plus audited cryptographic crates (`sha2`, `blake3`, `ed25519-dalek`,
//! `zeroize`, `getrandom`):
//! - [`path_guard`]: Two-track POSIX archive & local filesystem path sanitizer with symlink guard.
//! - [`integrity`]: `0xFF01` SHA-256 / `0xFF03` BLAKE3 + `0xFF02` Ed25519 `verify_strict` sealing.
//! - [`telemetry`]: Hardware/domain physical telemetry trait feeding `Lv.2 BoundBank`.
//! - [`atlas`]: Immutable `Arc<TopologyAtlas>` structural SSOT + separated mutable
//!   [`DynamicSpaceTable`] + `Clearance<Commit>` mutation gate + Mermaid projection.
//! - [`dsl_bridge`]: Zero-duplication `.lmnk` [`liminika_dsl::DslDocument`] -> [`TopologyAtlas`]
//!   compiler bridge.
//! - [`package`]: 64B-aligned Store-only `.lmnkp` packer/verifier with triple hard-reject and
//!   content-addressed immutable resource containers (`CONTAINER_FLAG_IMMUTABLE`).
//! - [`state_io`]: Universal `.lmnkl` dormant state codec + atomic [`EquilibriumStore`] with
//!   wall-clock absence evaporation and fail-closed `.corrupt` quarantine.
//! - [`pager`]: Virtual-memory on-demand [`PageManager`] scaling `16 -> 256 -> 4,096` spaces.
//! - [`time`]: Host wall-clock (`WallClockSec`, `EvaporationUnitSec`) and broker duration
//!   (`HoldTicks`) `#[repr(transparent)]` primitives.
//! - [`observer_index`]: Two-tier B x C hybrid multi-observer temporal index (`50–66 KiB`).
//! - [`broker`]: Domain-agnostic telemetry pressure gradient and single-broker contention arbiter.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Immutable structural `TopologyAtlas` SSOT, separated `DynamicSpaceTable`, and Mermaid export.
pub mod atlas;
/// Generic telemetry-driven pressure gradient and single-broker contention arbiter.
pub mod broker;
/// Zero-duplication `.lmnk` DSL -> `AtlasBlueprint` / `TopologyAtlas` compiler bridge.
pub mod dsl_bridge;
/// Audited SHA-256 (`0xFF01`) / BLAKE3 (`0xFF03`) and strict Ed25519 (`0xFF02`) integrity layer.
pub mod integrity;
/// Two-tier B x C hybrid multi-observer temporal index (`liminika-host` only).
pub mod observer_index;
/// 64B-aligned Store-only `.lmnkp` packer/verifier with triple hard-reject & immutable resources.
pub mod package;
/// Virtual-memory on-demand hierarchical space pager (`16 -> 256 -> 4,096`).
pub mod pager;
/// OS-independent two-track path sanitizer and confined-directory symlink guard.
pub mod path_guard;
/// Universal `.lmnkl` dormant state codec and atomic `EquilibriumStore`.
pub mod state_io;
/// Domain-agnostic host physical telemetry source trait.
pub mod telemetry;
/// Host wall-clock and broker duration transparent time primitives.
pub mod time;

/// Universal 4-extension model: portable UTF-8 boundary blueprint extension (`"lmnk"`).
pub const EXT_BLUEPRINT: &str = "lmnk";
/// Universal 4-extension model: local-only dormant state extension (`"lmnkl"`).
pub const EXT_LOCAL_STATE: &str = "lmnkl";
/// Universal 4-extension model: local disposable executor cache extension (`"lmnkc"`).
pub const EXT_CACHE: &str = "lmnkc";
/// Universal 4-extension model: portable border-checked package extension (`"lmnkp"`).
pub const EXT_PACKAGE: &str = "lmnkp";

pub use self::atlas::*;
pub use self::broker::*;
pub use self::dsl_bridge::*;
pub use self::integrity::*;
pub use self::observer_index::*;
pub use self::package::*;
pub use self::pager::*;
pub use self::path_guard::*;
pub use self::state_io::*;
pub use self::telemetry::*;
pub use self::time::*;
