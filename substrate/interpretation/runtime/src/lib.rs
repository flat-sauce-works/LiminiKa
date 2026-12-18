// name: substrate/interpretation/runtime/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory, domain-agnostic runtime substrate (`liminika-runtime`, `Lv.3`,
//! executor-agnostic, `#![forbid(unsafe_code)]`, `0` external deps, `0` `std::fs`,
//! WASM-compatible).
//!
//! Built strictly over `Lv.0 liminika-liminal`, `Lv.1 liminika-kernel`, `Lv.2 liminika-core`,
//! and sibling `R1 liminika-spec`:
//! - [`path_policy`]: OS-independent pure-string POSIX archive/relative path sanitizer.
//! - [`ports`]: Pure `R1` abstract capability ports, affine enforcement permits, and `Copy`
//!   zero-`String` security errors under the Non-Definition of Realization principle.
//! - [`state_store`]: Pure in-memory persistence boundary ([`DormantSpaceState`],
//!   [`SpaceStateStore`], [`NoopStateStore`]).
//! - [`integrity_codec`]: Pure `R1` canonical cryptographic integrity transcript framing over
//!   [`StateSealCipher`], [`SignatureVerifier`], and [`KeyProvider`].
//! - [`state_io`]: Pure `R1` `.lmnkl` v3 codec and generic port-backed [`SealedStateStore`].
//! - [`spec_compiler`]: Pure `R1` `.lmnk` specification compiler to [`GraphBlueprint`] and
//!   [`TopologyGraph`].
//! - [`package`]: Pure `R1` PKZIP Store-only `.lmnkp` package builder and verifier.
//! - [`telemetry`]: Hardware/domain physical telemetry trait feeding `Lv.2 BoundBank`.
//! - [`topology_graph`]: Immutable `Arc<TopologyGraph>` structural SSOT + separated mutable
//!   [`DynamicSpaceTable`] + `Clearance<Commit>` mutation gate + CSR subtrees & cross-links.
//! - [`pager`]: Virtual-memory on-demand [`PageManager`] scaling `16 -> 256 -> 4,096` spaces
//!   over an injected `Box<dyn SpaceStateStore>`.
//! - [`clock`]: Two-axis runtime clocks (`WallClockSec`, `DecayUnitSec`, `AbsenceClockMode`,
//!   `MonotonicWallClock`) and broker duration (`HoldTicks`) primitives.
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

/// Generic telemetry-driven pressure gradient and single-broker contention arbiter.
pub mod broker;
/// Runtime wall-clock, two-axis absence clock, and broker duration primitives.
pub mod clock;
/// Time-aware typed domain telemetry SSOT, `O(K)` spatial filters, and two-mode Mermaid views.
pub mod domain_map;
/// `R1` release lifecycle, dynamic 4-lane overflow folding, and `FrameBoundary<Src, Dst>` gluing.
pub mod frame_boundary;
/// Pure `R1` canonical cryptographic integrity transcript framing and verification over ports.
pub mod integrity_codec;
/// Two-tier B x C hybrid space-epoch and multi-observer temporal index (`liminika-runtime` only).
pub mod observer_index;
/// Bounded `local_only` ephemeral overlay pool over immutable `TopologyGraph` (`INV-23`).
pub mod overlay;
/// Pure `R1` PKZIP Store-only `.lmnkp` package builder and three-stage verifier.
pub mod package;
/// Virtual-memory on-demand hierarchical space pager (`16 -> 256 -> 4,096`).
pub mod pager;
/// OS-independent pure-string POSIX relative path sanitizer (zero `std::fs`).
pub mod path_policy;
/// Pure `R1` abstract capability ports, affine permits, and `Copy` zero-`String` error types.
pub mod ports;
/// Single unified runtime execution gateway (`DomainRuntime`).
pub mod runtime;
/// Pure `R1` `.lmnk` specification compiler to `GraphBlueprint` and `TopologyGraph`.
pub mod spec_compiler;
/// Pure `R1` `.lmnkl` v3 codec and generic port-backed `SealedStateStore`.
pub mod state_io;
/// Pure in-memory persistence boundary (`DormantSpaceState`, `SpaceStateStore`, `NoopStateStore`).
pub mod state_store;
/// Domain-agnostic physical telemetry source trait.
pub mod telemetry;
/// Immutable structural `TopologyGraph` SSOT, separated `DynamicSpaceTable`, and Mermaid export.
pub mod topology_graph;
mod turn_tx;
/// Visibility-scoped, zero-copy read-only whole-view projection (`DomainWholeView`).
pub mod whole_view;
mod zip_codec;

/// Universal 4-extension model: portable UTF-8 boundary blueprint extension (`"lmnk"`).
pub const EXT_BLUEPRINT: &str = "lmnk";
/// Universal 4-extension model: local-only dormant state extension (`"lmnkl"`).
pub const EXT_LOCAL_STATE: &str = "lmnkl";
/// Universal 4-extension model: local disposable executor cache extension (`"lmnkc"`).
pub const EXT_CACHE: &str = "lmnkc";
/// Universal 4-extension model: portable boundary-validated package extension (`"lmnkp"`).
pub const EXT_PACKAGE: &str = "lmnkp";

pub use self::broker::*;
pub use self::clock::*;
pub use self::domain_map::*;
pub use self::frame_boundary::*;
pub use self::integrity_codec::*;
pub use self::observer_index::*;
pub use self::overlay::*;
pub use self::package::*;
pub use self::pager::*;
pub use self::path_policy::*;
pub use self::ports::*;
pub use self::runtime::*;
pub use self::spec_compiler::*;
pub use self::state_io::*;
pub use self::state_store::*;
pub use self::telemetry::*;
pub use self::topology_graph::*;
pub use self::whole_view::*;
