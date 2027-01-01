// name: substrate/interpretation/runtime/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory, domain-agnostic runtime substrate (`liminika-runtime`, `Lv.3`,
//! executor-agnostic, `#![forbid(unsafe_code)]`, `0` external deps, `0` `std::fs`,
//! WASM-compatible).
//!
//! Built strictly over `Lv.0 liminika-liminal`, `Lv.1 liminika-kernel`, `Lv.2 liminika-core`,
//! and sibling `R1 liminika-codec` (re-exporting codec ports, clocks, path policy, `.lmnkl`/`.lmnkp`
//! codecs, and blueprint auditing for callers):
//! - [`telemetry`]: Hardware/domain physical telemetry trait feeding `Lv.2 BoundBank`.
//! - [`topology_graph`]: Immutable `Arc<TopologyGraph>` structural SSOT + separated mutable
//!   [`DynamicSpaceTable`] + `Clearance<Commit>` mutation gate + CSR subtrees & cross-links.
//! - [`pager`]: Virtual-memory on-demand [`PageManager`] scaling `16 -> 256 -> 4,096` spaces
//!   over an injected `Box<dyn SpaceStateStore>`.
//! - [`observer_index`]: Unified `16 B` epoch header + Tier 2 warm pool [`ObserverIndex`] +
//!   heartbeat-resistant deviation windows.
//! - [`telemetry_map`]: Typed prior-epoch (`t - 1`) [`MapTelemetryIndex`], two-plane
//!   [`BoundaryStrain`], `O(K)` [`MapFilter`], and two-mode escaped Mermaid view projection.
//! - [`overlay`]: Bounded `local_only` [`OverlayPool`] (`OverlayHandle`, `EphemeralOverlay`,
//!   `Clearance<Commit>` promotion, zero-residue `delete_state`).
//! - [`runtime`]: Single authoritative [`Runtime`] execution gateway.
//! - [`broker`]: Domain-agnostic telemetry pressure gradient and single-broker contention arbiter.
//! - [`confinement`]: Biba provenance pinning, irreversible [`BroadcastProfile`], and debug
//!   inspector.
//! - [`frame_boundary`]: Release lifecycle, dynamic 4-lane overflow folding, and cross-frame
//!   `FrameBoundary` handoff.
//! - [`shadow_tx`]: Tree-Borrows `Reserved -> Active | Disabled` staging and zone-separated shadow
//!   arenas.
//! - [`window_frame`]: Active/Staging double-buffered `+-4` window frame.
//! - [`recall`]: Zone-separated disposable recall indices (`EA-04`).
//! - [`trace`]: Zone-separated `PublicTraceStore`/`ConfinedTraceStore` and two-zone ingress rings.
//! - [`verify`]: Offline Level-1/chained-segment/Level-2 replay, `FirstDivergenceCell`, bounded
//!   `ddmin`, and `.lmnkp` public-seal verification.
//! - [`whole_view`]: Visibility-scoped, zero-copy read-only whole-view projection
//!   ([`WholeView`]).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Generic telemetry-driven pressure gradient and single-broker contention arbiter.
pub mod broker;
/// Unified confinement, Biba integrity pinning, `BroadcastProfile`, and debug-only inspector.
pub mod confinement;
/// `R1` release lifecycle, dynamic 4-lane overflow folding, and `FrameBoundary<Src, Dst>` gluing.
pub mod frame_boundary;
/// Two-tier dense-header + sparse-warm-pool hybrid space-epoch and observer index.
pub mod observer_index;
/// Bounded `local_only` ephemeral overlay pool over immutable `TopologyGraph` (`INV-23`).
pub mod overlay;
/// Virtual-memory on-demand hierarchical space pager (`16 -> 256 -> 4,096`).
pub mod pager;
/// Zone-separated disposable dormant-space recall indices (`PublicRecallIndex`, `ConfinedRecallIndex`).
pub mod recall;
/// Fixed-capacity `0`-alloc public-zone `0x0405` retained-node reference ring.
pub mod retained_trace;
/// Single unified runtime execution gateway (`Runtime`).
pub mod runtime;
/// Monotonic Tree-Borrows CAS transaction engine, zero-alloc `InlineList`, and width-4 `Shadow`.
pub mod shadow_tx;
/// Domain-agnostic physical telemetry source trait.
pub mod telemetry;
/// Time-aware typed domain telemetry SSOT, `O(K)` spatial filters, and two-mode Mermaid views.
pub mod telemetry_map;
/// Immutable structural `TopologyGraph` SSOT, separated `DynamicSpaceTable`, and Mermaid export.
pub mod topology_graph;
/// Fixed-capacity `0`-alloc zone-separated `Trace` stores (`PublicTraceStore`, `ConfinedTraceStore`).
pub mod trace;
/// Pure `R1` `Verify` engine (two-level Replay, `FirstDivergenceCell`, bounded `ddmin --map`, simulation).
pub mod verify;
/// Visibility-scoped, zero-copy read-only whole-view projection (`WholeView`).
pub mod whole_view;
/// Active/Staging double-buffered `+-4` hop window over multi-parent DAG topologies.
pub mod window_frame;

pub use liminika_codec::{
    EXT_BASE, EXT_BLUEPRINT, EXT_CACHE, EXT_LOCAL_STATE, EXT_PACKAGE, RUNTIME_BOUND_AXES, SealDek,
    base_artifact, blueprint, clock, confined_retained_store, framing, integrity_codec, key_wrap,
    loopback, package, path_policy, ports, provenance, retained_checkpoint, retained_seal,
    retained_store, seal, spec_compiler, state_io, state_store, trace_codec,
};

pub use liminika_codec::LMNK_SPEC_MAX_IDENT_LEN;
pub use liminika_codec::base_artifact::*;
pub use liminika_codec::blueprint::*;
pub use liminika_codec::clock::*;
pub use liminika_codec::confined_retained_store::*;
pub use liminika_codec::framing::*;
pub use liminika_codec::integrity_codec::*;
pub use liminika_codec::key_wrap::*;
pub use liminika_codec::loopback::*;
pub use liminika_codec::package::*;
pub use liminika_codec::path_policy::*;
pub use liminika_codec::ports::*;
pub use liminika_codec::provenance::*;
pub use liminika_codec::retained_checkpoint::*;
pub use liminika_codec::retained_seal::*;
pub use liminika_codec::retained_store::*;
pub use liminika_codec::seal::*;
pub use liminika_codec::spec_compiler::*;
pub use liminika_codec::state_io::*;
pub use liminika_codec::state_store::*;
pub use liminika_codec::trace_codec::*;

pub use liminika_core::{
    CONTAINER_DOMAIN_TAG_CORE, CONTAINER_DOMAIN_TAG_FORK_MIN, CONTAINER_FLAG_LOCAL,
    CONTAINER_FLAG_PORTABLE_PACKAGE, CONTAINER_FLAG_SNAPSHOT, CONTAINER_PROFILE_BASE,
    CONTAINER_PROFILE_CACHE, CONTAINER_PROFILE_STATE, CONTAINER_PROFILE_TRACE, ContainerError,
    ContainerView, SECTION_KIND_BOUND_BANK, SECTION_KIND_CONTENT_HASH, SECTION_KIND_KERNEL_STATE,
    SECTION_KIND_PROVENANCE, SECTION_KIND_SIGNATURE, SectionInput, encode_container,
    required_container_len,
};
pub use liminika_kernel::{KernelInput, StepBudget};
pub use liminika_liminal::{
    AgeEpochs, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR, Lacuna, LogicalEpoch,
    POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PortObservation, Q7_MAX, RESTRICT_LOCAL_ONLY,
    RESTRICT_NO_EGRESS, ScopeFrame, ScopeMasks, Unclassified,
};

pub use self::broker::*;
pub use self::confinement::*;
pub use self::frame_boundary::*;
pub use self::observer_index::*;
pub use self::overlay::*;
pub use self::pager::*;
pub use self::recall::*;
pub use self::retained_trace::*;
pub use self::runtime::*;
pub use self::shadow_tx::*;
pub use self::telemetry::*;
pub use self::telemetry_map::*;
pub use self::topology_graph::*;
pub use self::trace::*;
pub use self::verify::*;
pub use self::whole_view::*;
pub use self::window_frame::*;
