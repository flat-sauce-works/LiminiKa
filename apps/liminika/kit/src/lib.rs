// name: apps/liminika/kit/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Official `R2` workflow facade kit (`liminika-kit`, `#![forbid(unsafe_code)]`, `0` direct OS
//! I/O in `src/`, `0` direct `Rank 0` dependencies, `Law R2 = 0`).
//!
//! Wires `liminika-spec`, `liminika-runtime` (re-exporting `liminika-codec`), `liminika-llm`,
//! `liminika-platform-{fs,crypto,net,process}`, and `liminika-llama` into five minimal,
//! fail-closed facades suitable for CLI tools and out-of-tree application shells:
//! 1. [`session`]: Blueprint check/pack/verify/init, Ed25519 keygen, bounded BLAKE3 hashing, and
//!    persistent [`liminika_runtime::Runtime`] session bootstrap.
//! 2. [`slot_seal`]: Per-File Slot Seal (`<stem>.a.lmnkl` / `<stem>.b.lmnkl`) health inspection,
//!    explicit `N + 1` heal, quarantine, KEK rotation, Recovery-only export/import, and 4-file
//!    persistent release.
//! 3. [`broadcast`]: Irreversible `PublicOnly` broadcast lockout and type-checked `BroadcastFrame`
//!    projection.
//! 4. [`verify_replay`]: Bounded simulation, Level-1 `LMNK` (`profile = 3`) & Level-2 `LMR2` AEAD
//!    Replay, and single-run `ddmin --map` rendering.
//! 5. `local_llama` *(gated by default feature `llama`)*: Local loopback inference and verified
//!    non-shell process launch requiring authentic caller-supplied `Lv.1` affine
//!    [`liminika_runtime::Clearance`] witnesses (`0` synthetic clearance forging).
//!
//! Disable default features (`--no-default-features`) for pure domain-agnostic non-LLM workflows
//! (`session`, `slot_seal`, `broadcast`, `verify_replay`) with zero `liminika-llm`,
//! `liminika-llama`, or `liminika-platform-net` dependencies.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Facade 3: Irreversible `PublicOnly` broadcast lockout and frame projection.
pub mod broadcast;
/// Strictly `Copy`, zero-`String` security-boundary error enum (`EA-04`).
pub mod error;
/// Facade 5: Local loopback inference and verified non-shell process launching (`feature = "llama"`).
#[cfg(feature = "llama")]
pub mod local_llama;
/// Facade 1: Blueprint/package/keygen/hash workflows and persistent runtime bootstrap.
pub mod session;
/// Facade 2: Per-File Slot Seal (`LMSL`) physical pipeline operations.
pub mod slot_seal;
/// Facade 4: Bounded simulation, Level-1/Level-2 Replay, and `ddmin --map` diagnostics.
pub mod verify_replay;

pub use self::broadcast::*;
pub use self::error::KitError;
#[cfg(feature = "llama")]
pub use self::local_llama::*;
pub use self::session::*;
pub use self::slot_seal::*;
pub use self::verify_replay::*;
