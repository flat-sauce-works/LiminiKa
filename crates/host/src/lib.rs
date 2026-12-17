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
//!   [`DynamicSpaceTable`] + `Clearance<Commit>` mutation gate + CSR subtrees & cross-links.
//! - [`pager`]: Virtual-memory on-demand [`PageManager`] scaling `16 -> 256 -> 4,096` spaces
//!   over an injected `Box<dyn SpaceStateStore>`.
//! - [`clock`]: Two-axis host clocks (`WallClockSec`, `DecayUnitSec`, `AbsenceClockMode`,
//!   `HostPhysicalClock`) and broker duration (`HoldTicks`) primitives.
//! - [`observer_index`]: Unified `16 B` epoch header + Tier 2 warm pool [`ObserverIndex`] +
//!   heartbeat-resistant deviation windows.
//! - [`domain_map`]: Typed prior-epoch (`t - 1`) [`MapTelemetryIndex`], two-plane
//!   [`BoundaryStrain`], `O(K)` [`DomainMapFilter`], and two-mode escaped Mermaid view projection.
//! - [`overlay`]: Bounded `local_only` [`OverlayPool`] (`OverlayHandle`, `EphemeralOverlay`,
//!   `Clearance<Commit>` promotion, zero-residue `delete_state`).
//! - [`runtime`]: Single authoritative [`DomainRuntime`] execution gateway.
//! - [`broker`]: Domain-agnostic telemetry pressure gradient and single-broker contention arbiter.
//! - [`whole_view`]: Visibility-scoped, zero-copy read-only whole-view projection
//!   ([`DomainWholeView`]).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Immutable structural `TopologyAtlas` SSOT, separated `DynamicSpaceTable`, and Mermaid export.
pub mod atlas;
/// Generic telemetry-driven pressure gradient and single-broker contention arbiter.
pub mod broker;
/// Host wall-clock, two-axis absence clock, and broker duration primitives.
pub mod clock;
/// Time-aware typed domain telemetry SSOT, `O(K)` spatial filters, and two-mode Mermaid views.
pub mod domain_map;
/// Two-tier B x C hybrid space-epoch and multi-observer temporal index (`liminika-host` only).
pub mod observer_index;
/// Bounded `local_only` ephemeral overlay pool over immutable `TopologyAtlas` (`INV-23`).
pub mod overlay;
/// Virtual-memory on-demand hierarchical space pager (`16 -> 256 -> 4,096`).
pub mod pager;
/// OS-independent pure-string POSIX relative path sanitizer (Track A, zero `std::fs`).
pub mod path_policy;
/// Single unified host execution gateway (`DomainRuntime`).
pub mod runtime;
/// Pure in-memory persistence boundary (`DormantSpaceState`, `SpaceStateStore`, `NoopStateStore`).
pub mod state_store;
/// Domain-agnostic host physical telemetry source trait.
pub mod telemetry;
mod turn_tx;
/// Visibility-scoped, zero-copy read-only whole-view projection (`DomainWholeView`).
pub mod whole_view;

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
pub use self::domain_map::*;
pub use self::observer_index::*;
pub use self::overlay::*;
pub use self::pager::*;
pub use self::path_policy::*;
pub use self::runtime::*;
pub use self::state_store::*;
pub use self::telemetry::*;
pub use self::whole_view::*;
