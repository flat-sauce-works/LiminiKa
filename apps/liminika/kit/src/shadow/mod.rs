// name: apps/liminika/kit/src/shadow/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Three-mode colorless `Shadow` composition layer (`liminika-kit`, WASM-compatible under
//! `--no-default-features`, `0` direct OS I/O in `src/`, `0` external deps, `0 unsafe`):
//! - [`control`]: Six-stage ablation profile, [`ShadowCompositeBoard`], non-LLM
//!   [`ShadowGatewayHandler`], physical loopback runner (`feature = "serve"`), and thin
//!   `Shadow` x `Llama` composition bridge (`feature = "llama"`).
//! - [`telemetry`]: Cold-path pure RFC 8259 NDJSON / summary formatters, pluggable
//!   [`ColdTelemetrySink`] port, [`MemoryNdjsonTelemetrySink`], and owner-only file-backed
//!   `FsNdjsonTelemetrySink` (`feature = "native"`).
//! - [`verify`]: Seeded deterministic conformance verification engine, pluggable
//!   [`VerifyTargetPort`], bounded `ddmin` shrinking, and Schema v1 harmless failure reports.

/// Control-mode composite board, 6-stage ablation, gateway handler, loopback runner, and LLM bridge.
pub mod control;
/// Telemetry-mode NDJSON/summary formatters and pluggable cold-path sinks.
pub mod telemetry;
/// Verify-mode seeded conformance engine, built-in targets, and Schema v1 report formatters.
pub mod verify;

#[cfg(feature = "llama")]
pub use self::control::llama_bridge::*;
#[cfg(feature = "llama")]
pub use self::control::llm_lowering::*;
#[cfg(feature = "serve")]
pub use self::control::serve_runner::*;
pub use self::control::{ablation::*, board::*, handler::*, mediation_ir::*, retained_session::*};
pub use self::telemetry::format::*;
pub use self::telemetry::host::*;
#[cfg(feature = "llama")]
pub use self::telemetry::llama_ndjson::*;
#[cfg(feature = "native")]
pub use self::telemetry::native::*;
pub use self::verify::app_sandbox::*;
pub use self::verify::format::*;
pub use self::verify::gateway_target::*;
pub use self::verify::integrity_target::*;
#[cfg(feature = "llama")]
pub use self::verify::llama_target::*;
pub use self::verify::runtime_target::*;
pub use self::verify::shadow_target::*;
pub use self::verify::{
    DEFAULT_CONFORMANCE_DDMIN_EVALS, DEFAULT_PROBE_SCHEDULE_STEPS, InvariantCheckKind,
    MAX_CONFORMANCE_SEEDS, MAX_PROBE_SCHEDULE_STEPS, ProbeOp, ProbeOpKind,
    VERIFY_REPORT_SCHEMA_VERSION, VerifyDdminSummary, VerifyDivergenceCell, VerifyFailureReport,
    VerifyHitCounts, VerifySuiteConfig, VerifySuiteReport, VerifyTargetKind, VerifyTargetPort,
    VerifyTargetSelector, VerifyViolation, run_builtin_conformance_suite,
    run_conformance_for_target, run_conformance_for_target_with_hits,
};
