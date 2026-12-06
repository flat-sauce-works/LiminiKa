// name: crates/host/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory, domain-agnostic host runtime substrate (`liminika-host`, `Lv.3`,
//! executor-agnostic, `#![forbid(unsafe_code)]`, `0` external deps, `0` `std::fs`,
//! WASM-compatible).
//!
//! Built strictly over `Lv.0 liminika-liminal`, `Lv.1 liminika-kernel`, and
//! `Lv.2 liminika-core`:
//! - [`path_policy`]: OS-independent pure-string POSIX archive/relative path sanitizer (Track A).
//! - [`state_store`]: Pure in-memory persistence boundary ([`DormantSpaceState`],
//!   [`SpaceStateStore`], [`NoopStateStore`]) isolating cold disk/crypto I/O in `liminika-store`.
//! - [`telemetry`]: Hardware/domain physical telemetry trait feeding `Lv.2 BoundBank`.
//! - [`atlas`]: Immutable `Arc<TopologyAtlas>` structural SSOT + separated mutable
//!   [`DynamicSpaceTable`] + `Clearance<Commit>` mutation gate + Mermaid projection.
//! - [`pager`]: Virtual-memory on-demand [`PageManager`] scaling `16 -> 256 -> 4,096` spaces
//!   over an injected `Box<dyn SpaceStateStore>`.
//! - [`clock`]: Host wall-clock (`WallClockSec`, `EvaporationUnitSec`) and broker duration
//!   (`HoldTicks`) `#[repr(transparent)]` primitives.
//! - [`observer_index`]: Two-tier B x C hybrid multi-observer temporal index (`50–66 KiB`).
//! - [`broker`]: Domain-agnostic telemetry pressure gradient and single-broker contention arbiter.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Immutable structural `TopologyAtlas` SSOT, separated `DynamicSpaceTable`, and Mermaid export.
pub mod atlas;
/// Generic telemetry-driven pressure gradient and single-broker contention arbiter.
pub mod broker;
/// Host wall-clock and broker duration transparent time primitives.
pub mod clock;
/// Two-tier B x C hybrid multi-observer temporal index (`liminika-host` only).
pub mod observer_index;
/// Virtual-memory on-demand hierarchical space pager (`16 -> 256 -> 4,096`).
pub mod pager;
/// OS-independent pure-string POSIX relative path sanitizer (Track A, zero `std::fs`).
pub mod path_policy;
/// Pure in-memory persistence boundary (`DormantSpaceState`, `SpaceStateStore`, `NoopStateStore`).
pub mod state_store;
/// Domain-agnostic host physical telemetry source trait.
pub mod telemetry;

/// Universal 4-extension model: portable UTF-8 boundary blueprint extension (`"lmnk"`).
pub const EXT_BLUEPRINT: &str = "lmnk";
/// Universal 4-extension model: local-only dormant state extension (`"lmnkl"`).
pub const EXT_LOCAL_STATE: &str = "lmnkl";
/// Universal 4-extension model: local disposable executor cache extension (`"lmnkc"`).
pub const EXT_CACHE: &str = "lmnkc";
/// Universal 4-extension model: portable boundary-validated package extension (`"lmnkp"`).
pub const EXT_PACKAGE: &str = "lmnkp";

pub use self::atlas::*;
pub use self::broker::*;
pub use self::clock::*;
pub use self::observer_index::*;
pub use self::pager::*;
pub use self::path_policy::*;
pub use self::state_store::*;
pub use self::telemetry::*;
