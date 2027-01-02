// name: substrate/interpretation/codec/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` domain-agnostic codec, capability-port, and static blueprint auditing substrate
//! (`liminika-codec`, `Lv.3`, `#![forbid(unsafe_code)]`, `0` external deps, `0 float`, `0 std::fs`,
//! WASM-compatible).
//!
//! Built strictly over `Lv.0 liminika-liminal`, `Lv.1 liminika-kernel`, `Lv.2 liminika-core`, and
//! sibling `R1 liminika-spec`, providing the single unidirectional `spec -> codec -> runtime`
//! boundary and allowing all `platform/*` realization shells to stay strictly `0 runtime`:
//! - [`clock`]: Two-axis wall-clock (`WallClockSec`, `DecayUnitSec`, `AbsenceClockMode`,
//!   `MonotonicWallClock`) and broker hysteresis (`HoldTicks`) primitives.
//! - [`path_policy`]: OS-independent pure-string POSIX archive/relative path sanitizer.
//! - [`ports`]: Pure `R1` abstract capability ports, affine enforcement permits, and `Copy`
//!   zero-`String` security errors under the Non-Definition of Realization principle.
//! - [`state_store`]: Pure in-memory persistence boundary ([`DormantSpaceState`],
//!   [`SpaceStateStore`], [`NoopStateStore`]) and zero-`unsafe` capacity scrubbers.
//! - [`framing`]: Axiom-subordinate single cryptographic framing gate (`Unclassified x Lacuna`)
//!   unifying `integrity.lmnkhash`, `signature.lmnksig`, `LMNK 0xFF01`/`0xFF02`, `LMSL`, `LMSR`,
//!   and `LMSN`.
//! - [`integrity_codec`]: Pure `R1` canonical cryptographic integrity transcript framing over
//!   [`DigestPort`], [`SignatureVerifierPort`], and [`SigningKeyPort`].
//! - [`state_io`]: Pure `R1` inner `.lmnkl` container codec (`encode_lmnkl_with_port` /
//!   `decode_lmnkl_for_space_with_port`).
//! - [`seal`]: Pure `R1` Per-File Slot Seal (`224 B` `LMSL` frame, `KeyWrap[2]`, 4 KiB
//!   buckets, 64-state [`SealedSlotPipeline`], [`SealedExportLease`]).
//! - [`blueprint`]: Static graph blueprint types, deterministic CRC32 digests, public-eligibility
//!   predicate, and fail-closed [`audit_blueprint`] SSOT producing [`AuditedBlueprint`].
//! - [`spec_compiler`]: Pure `R1` `.lmnk` specification compiler to [`GraphBlueprint`] and
//!   [`AuditedBlueprint`].
//! - [`base_artifact`]: Domain-agnostic standalone `.lmnkb` (`CONTAINER_PROFILE_BASE = 4`)
//!   portable container codec and two-axis verification.
//! - [`provenance`]: Policy-neutral covered [`ArtifactProvenance`] (`SECTION_KIND_PROVENANCE = 4`)
//!   and caller admission policy traits.
//! - [`package`]: Pure `R1` PKZIP Store-only 4-element `.lmnkp` package builder and verifier.
//! - [`trace_codec`]: Pure `R1` deterministic Level-1 `LMNK` (`CONTAINER_PROFILE_TRACE`,
//!   `0x0400..=0x0405`) trace and chained-segment codec.
//! - [`trace_shadow_codec`]: Pure `R1` `0x0403` width-4 public shadow ingress skeleton codec.
//! - [`replay_codec`]: Pure `R1` independent-magic `LMSR` AEAD Level-2 replay snapshot codec.
//! - [`retained_seal`]: Pure `R1` orthogonal `LMSN` AEAD confined folded retained node codec.
//! - [`retained_store`]: Pure `R1` domain-agnostic `4^d` opaque folded retained store.
//! - [`confined_retained_store`]: Pure `R1` confined `4^d` folded retained store over `LMSN`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod aead_seal;
/// Domain-agnostic standalone `.lmnkb` (`CONTAINER_PROFILE_BASE = 4`) container codec.
pub mod base_artifact;
/// Static graph blueprint types, CRC32 digests, and fail-closed `audit_blueprint` SSOT.
pub mod blueprint;
/// Runtime wall-clock, two-axis absence clock, and broker duration primitives.
pub mod clock;
/// Pure `R1` confined `4^d` folded retained store over orthogonal `LMSN` AEAD frames.
pub mod confined_retained_store;
#[cfg(test)]
mod confined_retained_store_tests;
/// Axiom-subordinate single cryptographic framing gate (`Unclassified x Lacuna`).
pub mod framing;
/// Pure `R1` canonical cryptographic integrity transcript framing and verification over ports.
pub mod integrity_codec;
/// Pure `R1` non-exposed envelope key-wrapping port and boundary value types (`LMSL`/`LMSR`/`LMSN`).
pub mod key_wrap;
/// Pure `R1` strict numeric loopback host, endpoint, and bind-spec value types (`0 std::net`).
pub mod loopback;
/// Pure `R1` PKZIP Store-only `.lmnkp` package builder and three-stage verifier.
pub mod package;
#[cfg(test)]
mod package_tests;
/// OS-independent pure-string POSIX relative path sanitizer (zero `std::fs`).
pub mod path_policy;
/// Pure `R1` abstract capability ports, affine permits, and `Copy` zero-`String` error types.
pub mod ports;
/// Policy-neutral `SECTION_KIND_PROVENANCE = 4` descriptor and caller admission policy boundary.
pub mod provenance;
/// Pure `R1` independent-magic `LMSR` two-tier DEK-wrap AEAD Level-2 replay snapshot codec.
pub mod replay_codec;
/// Pure `R1` restart-safe `.lmnkb` (`0x0502`) / `LMSN` watermark checkpoint codec.
pub mod retained_checkpoint;
/// Pure `R1` orthogonal `LMSN` two-tier DEK-wrap AEAD confined retained node codec.
pub mod retained_seal;
/// Pure `R1` domain-agnostic `4^d` opaque folded retained store over `.lmnkb` / `LMSN`.
pub mod retained_store;
/// Pure `R1` Per-File Slot Seal (`LMSL` frame, 64-state `SealedSlotPipeline`).
pub mod seal;
/// Pure `R1` `.lmnk` specification compiler to `GraphBlueprint` and `AuditedBlueprint`.
pub mod spec_compiler;
/// Pure `R1` inner `.lmnkl` dormant state container codec.
pub mod state_io;
/// Pure in-memory persistence boundary (`DormantSpaceState`, `SpaceStateStore`, `NoopStateStore`).
pub mod state_store;
/// Pure `R1` deterministic Level-1 `LMNK` (`CONTAINER_PROFILE_TRACE`) trace codec (re-exports
/// [`replay_codec`] and [`trace_shadow_codec`]).
pub mod trace_codec;
/// Pure `R1` lossless width-4 public shadow ingress wire codec (`SECTION_TRACE_SHADOW_INGRESS`).
pub mod trace_shadow_codec;
mod zip_codec;

/// Number of default turn-cadence physical bound axes tracked by `liminika-runtime` (`2`, e.g.,
/// memory/capacity utilization and latency/compute utilization).
pub const RUNTIME_BOUND_AXES: usize = 2;

/// Universal storage matrix: portable UTF-8 boundary blueprint extension (`"lmnk"`).
pub const EXT_BLUEPRINT: &str = "lmnk";
/// Universal storage matrix: local-only dormant state extension (`"lmnkl"`).
pub const EXT_LOCAL_STATE: &str = "lmnkl";
/// Universal storage matrix: local disposable executor cache extension (`"lmnkc"`).
pub const EXT_CACHE: &str = "lmnkc";
/// Universal storage matrix: portable boundary-validated package extension (`"lmnkp"`).
pub const EXT_PACKAGE: &str = "lmnkp";
/// Universal storage matrix: portable domain-agnostic standalone base artifact extension (`"lmnkb"`).
pub const EXT_BASE: &str = "lmnkb";

pub use liminika_spec::{LMNK_SPEC_MAX_IDENT_LEN, SpecDocument};

pub use self::aead_seal::SealDek;
pub use self::base_artifact::*;
pub use self::blueprint::*;
pub use self::clock::*;
pub use self::confined_retained_store::*;
pub use self::framing::*;
pub use self::integrity_codec::*;
pub use self::key_wrap::*;
pub use self::loopback::*;
pub use self::package::*;
pub use self::path_policy::*;
pub use self::ports::*;
pub use self::provenance::*;
pub use self::retained_seal::*;
pub use self::retained_store::*;
pub use self::seal::*;
pub use self::spec_compiler::*;
pub use self::state_io::*;
pub use self::state_store::*;
pub use self::trace_codec::*;
