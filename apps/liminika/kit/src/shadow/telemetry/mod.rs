// name: apps/liminika/kit/src/shadow/telemetry/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Telemetry-mode colorless `Shadow` cold-path formatting and pluggable sink layer (`0` direct OS
//! I/O in `kit/src/`, `0` external deps, `0 unsafe`, WASM-compatible under
//! `--no-default-features`).

/// Cold-path pure NDJSON/summary formatters and pluggable [`ColdTelemetrySink`] port.
pub mod format;
/// Portable host physical resource telemetry samples, [`HostTelemetryPort`], and override wrapper.
pub mod host;
/// Unified public `Shadow` x `Llama` RFC 8259 NDJSON telemetry formatter (`feature = "llama"`).
#[cfg(feature = "llama")]
pub mod llama_ndjson;
/// Physical bounded owner-only NDJSON [`ColdTelemetrySink`] and [`NativeHostTelemetry`]
/// (`feature = "native"`).
#[cfg(feature = "native")]
pub mod native;

pub use self::format::*;
pub use self::host::*;
#[cfg(feature = "llama")]
pub use self::llama_ndjson::*;
#[cfg(feature = "native")]
pub use self::native::*;
