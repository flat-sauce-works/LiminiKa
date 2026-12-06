// name: adapters/llm/src/pooling/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Neutral startup base-prior residualization and out-of-sample OOD null calibration
//! (`0` external deps, `0` `unsafe`).

/// Neutral startup prior probes and anisotropic subspace centering.
pub mod base_prior;
/// Non-leaking OOD null calibration envelope and parameter-free z-score baseline quantization.
pub mod null_calibration;

pub use self::base_prior::*;
pub use self::null_calibration::*;
