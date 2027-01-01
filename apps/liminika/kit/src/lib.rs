// name: apps/liminika/kit/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Official `R2` workflow facade kit (`liminika-kit`, `#![forbid(unsafe_code)]`, `0` direct OS
//! I/O in `src/`, `0` direct `Rank 0` dependencies, `Law R2 = 0`).
//!
//! Organized into strictly orthogonal feature profiles (`default = []`) so WASM-compatible
//! portable workflows stay decoupled from OS platform layers and optional inference clients:
//! - `default = []` (`--no-default-features`, `wasm32-unknown-unknown` compatible, `0` external
//!   deps, `0` `platform/*`, `0` LLM): [`broadcast`], [`environment`] (full Layer 1 + Layer 2
//!   in-memory `LMNK_*` / `lmnk.conf` resolver and sanitized basename/artifact helpers),
//!   [`session`] (port-generic persistent runtime bootstrap and verified permit minting),
//!   [`slot_seal`] (port-generic `LMSL` pipeline), pure [`verify_replay`] ports & `ddmin --map`
//!   renderers, [`error`], [`gateway`] (colorless inbound port, independent security boundary,
//!   and pure `Read`/`Write` HTTP/1.1 Keep-Alive/SSE reference engine with
//!   [`gateway::MemoryGatewayPort`]), and [`shadow`] (three-mode `control`, `telemetry`, and
//!   `verify` composition).
//! - `crypto`: adds `platform/crypto` (`AuditedCryptoProvider` / `OsNonceSource`) for native
//!   Level-1/Level-2 replay helpers and `shadow::verify::NativeAuditedCryptoBackend`.
//! - `fs`: adds `platform/fs` for read-only local filesystem probing in [`environment`].
//! - `process`: adds `platform/process` for `process_guard` (`VerifiedChildGuard`).
//! - `native`: bundles `crypto` + `fs` + `process` for physical `FsSlotStore` pipelines,
//!   blueprint/package/keygen/hash file workflows, owner-only NDJSON telemetry sinks, native
//!   host resource telemetry, and separated Bearer token files (`0` LLM, `0` net).
//! - `serve`: adds `platform/net` for `gateway::LoopbackGatewayPort`, loopback serve runners,
//!   and permit-gated loopback probing (`0` LLM, `0` fs/crypto/process).
//! - `llm` (`wasm32-unknown-unknown` compatible, `0` OS I/O, `0` `platform/*`, `0` external deps):
//!   adds pure WASM LLM mediation lowering (`shadow::control::llm_lowering`, including
//!   `shadow::control::llm_lowering::collect_public_deny_terms`), `StreamTransport`-generic
//!   `Shadow` x `Llama` bridge and NDJSON telemetry, deterministic LLM conformance target, and
//!   generic `local_llama` client helpers.
//! - `llama`: full native loopback inference bundle (`native` + `serve` + `llm` +
//!   `liminika-llama/native`), adding `open_loopback_llama_client` over `TcpLoopbackTransport`.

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
/// Pure WASM generic (`feature = "llm"`) and loopback (`feature = "llama"`) inference facades.
#[cfg(feature = "llm")]
pub mod local_llama;
/// Three-OS Drop-safe `VerifiedChildGuard` lifecycle facade (`feature = "process"`).
#[cfg(feature = "process")]
pub mod process_guard;
/// Blueprint/package/keygen/hash workflows (`native`), permit minting, and generic persistent
/// runtime bootstrap.
pub mod session;
/// Three-mode colorless `Shadow` composition (`control`, `telemetry`, `verify`; WASM-compatible).
pub mod shadow;
/// Per-File Slot Seal (`LMSL`) generic and physical (`native`) pipeline facades.
pub mod slot_seal;
/// Bounded simulation, generic and crypto/native Level-1/Level-2 Replay, and `ddmin --map`
/// renderers.
pub mod verify_replay;

pub use self::broadcast::*;
pub use self::environment::*;
pub use self::error::KitError;
pub use self::gateway::*;
#[cfg(feature = "llm")]
pub use self::local_llama::*;
#[cfg(feature = "process")]
pub use self::process_guard::*;
pub use self::session::*;
pub use self::shadow::*;
pub use self::slot_seal::*;
pub use self::verify_replay::*;
