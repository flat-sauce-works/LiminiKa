// name: apps/liminika/kit/src/shadow/control/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Control-mode colorless `Shadow` assembly (`0` external deps, `0 std::fs/net/time`, `0` direct
//! `Rank 0` deps, `0 unsafe`, WASM-compatible under `--no-default-features`):
//! - [`ablation`]: Six-stage colorless ablation selector, resolved capability profile, and
//!   request/outcome/snapshot value types.
//! - [`board`]: [`ShadowCompositeBoard`] assembling 3+1 lane mounting, `StablePrefix` /
//!   `DynamicTail` partitioning, zone-monotonic tree search, `Sector` 4-Tree folding, Box-Pareto,
//!   hot-path telemetry ring, and single-commit `Runtime` execution.
//! - [`handler`]: Non-LLM [`ShadowGatewayHandler`] (`HTTP/1.1` + finite safe SSE).
//! - [`mediation_ir`]: Modality-agnostic four-lane mediation IR (`0` LLM dependency).
//! - [`retained_session`]: Dual-zone `4^d` retained session with `0x0405` trace and lockout.
//! - `serve_runner`: Physical numeric-loopback serve runner (`feature = "serve"`).
//! - `llama_bridge` / `llm_lowering`: Thin `Shadow` x `Llama` bridge and lowering (`feature = "llm"`, WASM-compatible).

/// Six-stage colorless ablation selector, profile, and composite turn request/outcome types.
pub mod ablation;
/// Colorless WASM-compatible [`ShadowCompositeBoard`] execution engine.
pub mod board;
mod exclusion_profile;
/// Non-LLM `Shadow` HTTP/1.1 and finite safe SSE [`crate::GatewayHandler`] implementation.
pub mod handler;
/// Thin `Shadow` x `Llama` 6-stage composite bridge (`feature = "llm"`, WASM-compatible).
#[cfg(feature = "llm")]
pub mod llama_bridge;
#[cfg(feature = "llm")]
mod llama_projection;
/// Lightweight bracket-free LLM lowering for [`mediation_ir::PublicMediationIr`]
/// (`feature = "llm"`, WASM-compatible).
#[cfg(feature = "llm")]
pub mod llm_lowering;
/// Modality-agnostic WASM-compatible in-memory four-lane mediation IR (`0` LLM dependency).
pub mod mediation_ir;
/// WASM-compatible dual-zone `Shadow` folded retained session (`0` LLM dependency).
pub mod retained_session;
/// Pluggable and physical loopback `Shadow` serve runner facades (`0` LLM deps, `0 unsafe`).
pub mod serve_runner;

pub use self::ablation::*;
pub use self::board::*;
pub use self::handler::*;
#[cfg(feature = "llm")]
pub use self::llama_bridge::*;
#[cfg(feature = "llm")]
pub use self::llm_lowering::*;
pub use self::mediation_ir::*;
pub use self::retained_session::*;
pub use self::serve_runner::*;
