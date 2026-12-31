// name: apps/liminika/kit/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Official `R2` workflow facade kit (`liminika-kit`, `#![forbid(unsafe_code)]`, `0` direct OS
//! I/O in `src/`, `0` direct `Rank 0` dependencies, `Law R2 = 0`).
//!
//! Organized into orthogonal feature profiles so WASM-compatible portable workflows stay cleanly
//! decoupled from OS platform layers and optional inference clients:
//! - `--no-default-features` (`wasm32-unknown-unknown` compatible, `0` external deps, `0`
//!   `platform/*`, `0` LLM): [`broadcast`], [`environment`] (fail-closed `LMNK_*` / `lmnk.conf`
//!   resolver), pure [`verify_replay`] map renderers, [`error`],
//!   [`gateway`] (colorless inbound port, independent security boundary, and pure `Read`/`Write`
//!   HTTP/1.1 Keep-Alive/SSE reference engine with [`gateway::MemoryGatewayPort`]), and
//!   [`shadow`] (three-mode `control`, `telemetry`, and `verify` composition: 6-stage colorless
//!   ablation composite board, non-LLM `Shadow` gateway handler, pure NDJSON telemetry
//!   formatter/sink port, portable host resource telemetry port with external override
//!   composition, and seeded conformance verification engine).
//! - `native`: adds `platform/{fs,crypto,process}` for `session`, `slot_seal`, `process_guard`,
//!   owner-only NDJSON telemetry sink, zero-`unsafe` native host resource telemetry, separated
//!   Bearer token files, and disk/AEAD [`verify_replay`] workflows (`0` LLM, `0` net).
//! - `serve`: adds `platform/net` for `gateway::LoopbackGatewayPort` physical loopback serving
//!   (`0` LLM, `0` fs/crypto/process).
//! - `llama` (included in `default = ["native", "serve", "llama"]`): adds `local_llama`
//!   loopback inference, verified non-shell process launching, and thin `Shadow` x `Llama`
//!   composition gated by authentic caller-supplied `Lv.1` affine
//!   [`liminika_runtime::Clearance`] witnesses (`0` synthetic clearance forging).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Irreversible `PublicOnly` broadcast lockout and frame projection (WASM-compatible).
pub mod broadcast;
/// Portable, fail-closed `LMNK_*` and `lmnk.conf` environment resolver (WASM-compatible).
pub mod environment;
mod environment_parse;
/// Strictly `Copy`, zero-`String` security-boundary error enum (`EA-04`, WASM-compatible).
pub mod error;
/// Pluggable colorless inbound gateway port, independent security boundary, and pure HTTP/1.1
/// Keep-Alive/SSE reference engine (WASM-compatible; physical loopback adapter under `serve`).
pub mod gateway;
/// Local loopback inference and verified non-shell process launching (`feature = "llama"`).
#[cfg(feature = "llama")]
pub mod local_llama;
/// Three-OS Drop-safe `VerifiedChildGuard` lifecycle facade (`feature = "native"`).
#[cfg(feature = "native")]
pub mod process_guard;
/// Blueprint/package/keygen/hash workflows and persistent runtime bootstrap (`feature = "native"`).
#[cfg(feature = "native")]
pub mod session;
/// Three-mode colorless `Shadow` composition (`control`, `telemetry`, `verify`; WASM-compatible).
pub mod shadow;
/// Per-File Slot Seal (`LMSL`) physical pipeline operations (`feature = "native"`).
#[cfg(feature = "native")]
pub mod slot_seal;
/// Bounded simulation, Level-1/Level-2 Replay (`native`), and `ddmin --map` renderers.
pub mod verify_replay;

pub use self::broadcast::*;
pub use self::environment::*;
pub use self::error::KitError;
pub use self::gateway::*;
#[cfg(feature = "llama")]
pub use self::local_llama::*;
#[cfg(feature = "native")]
pub use self::process_guard::*;
#[cfg(feature = "native")]
pub use self::session::*;
pub use self::shadow::*;
#[cfg(feature = "native")]
pub use self::slot_seal::*;
pub use self::verify_replay::*;
