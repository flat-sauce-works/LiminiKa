// name: tools/bench/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-external-dependency `Envelope` benchmark core (`liminika-bench`, `#![forbid(unsafe_code)]`).
//!
//! Provides offline pack loading and self-conflict validation, deterministic 3-axis grading with
//! white-bear separation and repetition collapse detection, zero-dependency statistical primitives
//! (Wilson 95% CI, exact two-sided McNemar, quantiles, KL/JSD divergence), PII-zero provenance and
//! 3-tier `--output-dir` guards reusing `liminika-codec` and `liminika-kit` SSOTs, and Track C-Base
//! long-horizon schedules.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Off-path diagnostic mathematical primitives (nominal host axis, `/completion` probs, KL/JSD).
pub mod diag;
/// Zero-dependency RFC 8259 JSON parser/serializer and FIPS 180-4 SHA-256 helpers.
pub mod json;
/// Three-tier benchmark output directory resolver and safety guards.
pub mod output_dir;
/// Directionless UTF-8 `.txt` pack loader, symmetry validator, and self-conflict gate.
pub mod packs;
/// Static provenance, PII-zero JSON auditing, pure-ASCII `powercfg`, and `/props` sanitization.
pub mod provenance;
/// Deterministic three-axis grader, white-bear negation separation, and repetition collapse.
pub mod scoring;
/// Statistical primitives, Track A/B aggregators, and turn-time equation verification.
pub mod stats;
/// Track C-Base offline schedules, `<= 4,096 B` sliding window, probe grading, and aggregation.
pub mod track_c;
