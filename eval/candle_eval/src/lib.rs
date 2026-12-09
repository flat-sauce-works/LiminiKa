// name: eval/candle_eval/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared evaluation library for `liminika-candle-eval` harnesses (`#![forbid(unsafe_code)]`).
//!
//! Consolidates fixture parsers, quantitative metrics, exact numeric/formula slot matching,
//! hardware VRAM/RAM telemetry, structured JSON report helpers, 8K+ chunked `F16`/`F32` KV
//! model loaders (`Phi-4-mini Q4_K_M` and `Ministral-3-3B Q4_K`), and the Read-Only frozen
//! EN/JA `GCSO.md` long-context ruler.

#![forbid(unsafe_code)]

/// Shared Read-Only parsers for frozen `tests/fixtures/` suites.
pub mod fixtures;
/// Quantitative scoring, logit divergence, latency stats, and exact numeric/formula slot matcher.
pub mod metrics;
/// Concrete 8K+ chunked `F16`/`F32` KV local LLM backends (`Phi-4-mini` and `Ministral-3-3B`).
pub mod models;
/// Structured JSON report writer using `serde_json::Value`.
pub mod report;
/// Read-Only frozen EN/JA `GCSO.md` long-context slicer and 4-category ruler.
pub mod ruler;
/// Hardware VRAM, process RAM, disk footprint, and model fingerprint telemetry.
pub mod telemetry;
