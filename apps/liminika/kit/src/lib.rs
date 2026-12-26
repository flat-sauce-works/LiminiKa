// name: apps/liminika/kit/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Official `R2` workflow facade kit (`liminika-kit`, `#![forbid(unsafe_code)]`, `0` direct OS
//! I/O in `src/`, `0` direct `Rank 0` dependencies, `Law R2 = 0`).
//!
//! Organized into orthogonal feature profiles so WASM-compatible portable workflows stay cleanly
//! decoupled from OS platform layers and optional inference clients:
//! - `--no-default-features` (`wasm32-unknown-unknown` compatible, `0` external deps, `0`
//!   `platform/*`, `0` LLM): [`broadcast`], pure [`verify_replay`] map renderers, [`error`],
//!   [`gateway`] (colorless inbound port, independent security boundary, and pure `Read`/`Write`
//!   HTTP/1.1 Keep-Alive/SSE reference engine with [`gateway::MemoryGatewayPort`]), and
//!   [`shadow_board`] (6-stage colorless ablation composite board, pure NDJSON telemetry
//!   formatter/sink port, and non-LLM `PureShadow` gateway handler).
//! - `native`: adds `platform/{fs,crypto,process}` for `session`, `slot_seal`, and disk/AEAD
//!   [`verify_replay`] workflows (`0` LLM, `0` net).
//! - `serve`: adds `platform/net` for `gateway::LoopbackGatewayPort` physical loopback serving
//!   (`0` LLM, `0` fs/crypto/process).
//! - `llama` (included in `default = ["native", "serve", "llama"]`): adds `local_llama`
//!   loopback inference and verified non-shell process launching gated by authentic caller-supplied
//!   `Lv.1` affine [`liminika_runtime::Clearance`] witnesses (`0` synthetic clearance forging).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Facade 3: Irreversible `PublicOnly` broadcast lockout and frame projection (WASM-compatible).
pub mod broadcast;
/// Strictly `Copy`, zero-`String` security-boundary error enum (`EA-04`, WASM-compatible).
pub mod error;
/// Pluggable colorless inbound gateway port, independent security boundary, and pure HTTP/1.1
/// Keep-Alive/SSE reference engine (WASM-compatible; physical loopback adapter under `serve`).
pub mod gateway;
/// Facade 5: Local loopback inference and verified non-shell process launching (`feature = "llama"`).
#[cfg(feature = "llama")]
pub mod local_llama;
/// Three-OS Drop-safe `VerifiedChildGuard` lifecycle facade (`feature = "native"`).
#[cfg(feature = "native")]
pub mod process_guard;
/// Facade 1: Blueprint/package/keygen/hash workflows and persistent runtime bootstrap (`feature = "native"`).
#[cfg(feature = "native")]
pub mod session;
/// Colorless WASM-compatible `Shadow` composite board, 6-stage ablation profile, pure NDJSON
/// telemetry formatter/sink port, and non-LLM `PureShadow` gateway handler.
pub mod shadow_board;
/// Facade 2: Per-File Slot Seal (`LMSL`) physical pipeline operations (`feature = "native"`).
#[cfg(feature = "native")]
pub mod slot_seal;
/// WASM-compatible seeded adversarial `Verify --chaos` engine, pluggable [`VerifyTargetPort`],
/// automatic `ddmin` shrinking, and Schema v1 harmless failure dossier formatter.
pub mod verify_chaos;
/// Facade 4: Bounded simulation, Level-1/Level-2 Replay (`native`), and `ddmin --map` renderers.
pub mod verify_replay;

pub use self::broadcast::*;
pub use self::error::KitError;
pub use self::gateway::*;
#[cfg(feature = "llama")]
pub use self::local_llama::*;
#[cfg(feature = "native")]
pub use self::process_guard::*;
#[cfg(feature = "native")]
pub use self::session::*;
pub use self::shadow_board::*;
#[cfg(feature = "native")]
pub use self::slot_seal::*;
pub use self::verify_chaos::*;
pub use self::verify_replay::*;
