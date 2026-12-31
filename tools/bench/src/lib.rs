// name: tools/bench/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-external-dependency `Envelope` benchmark crate (`liminika-bench`, `#![forbid(unsafe_code)]`).
//!
//! Combines offline verification primitives (pack loading and self-conflict validation, 3-axis
//! grading with white-bear separation and repetition collapse, statistical primitives, PII-zero
//! provenance, 3-tier `--output-dir` guards, and Track C-Base schedules) with direct in-process
//! `liminika-kit` live runners (`diag`, `a`/`b`/`ab`, `c1`, `c2`, `--resume`) and strict numeric
//! loopback sidecar management with zero IPC and zero external crates.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Off-path diagnostic mathematical primitives (nominal host axis, `/completion` probs, KL/JSD).
pub mod diag;
/// Zero-dependency RFC 8259 JSON parser/serializer and FIPS 180-4 SHA-256 helpers.
pub mod json;
/// Live warmup, Track A, and Track B runners driven directly via [`session::DirectBenchSession`].
pub mod live_ab;
/// Live `--mode diag` runner (`Lacuna::Unobserved` E2E and `INV-09` KL zero-divergence proof).
pub mod live_diag;
/// Live Track C-Base long-horizon runner (`c1`/`c2`) with atomic checkpoints and `--resume`.
pub mod live_track_c;
/// Three-tier benchmark output directory resolver and safety guards.
pub mod output_dir;
/// Directionless UTF-8 `.txt` pack loader, symmetry validator, and self-conflict gate.
pub mod packs;
/// Static provenance, PII-zero JSON auditing, pure-ASCII `powercfg`, and `/props` sanitization.
pub mod provenance;
/// Top-level unified live benchmark orchestrator and CLI argument parser (`liminika-bench run`).
pub mod runner;
mod runner_config;
/// Deterministic three-axis grader, white-bear negation separation, and repetition collapse.
pub mod scoring;
/// Direct in-process `liminika-kit` session driver (zero IPC, zero external deps).
pub mod session;
/// Strict numeric-loopback HTTP/1.1 helpers and non-panicking RAII sidecar lifecycle manager.
pub mod sidecar;
/// Statistical primitives, Track A/B aggregators, and turn-time equation verification.
pub mod stats;
/// Track C-Base offline schedules, `<= 4,096 B` sliding window, probe grading, and aggregation.
pub mod track_c;
