// name: adapters/projection/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic continuous vector projection, covariance PCA centering, stratified OOD null
//! calibration, deterministic Rademacher SimHash, closed-form 2D orthogonal Procrustes phase
//! estimation, and normalized Gram alignment (`0` internal deps, `0` external deps, `0 std::fs`,
//! `#![forbid(unsafe_code)]`, `wasm32-unknown-unknown` portable).
//!
//! Designed as a pure mathematical peer adapter under `adapters/` that maps dense domain vectors
//! into dimensionless geometric deviations from a calibrated nominal baseline and compact 32-bit
//! locality signatures without importing any core runtime crates or domain-specific vocabulary.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Normalized linear Gram/HSIC alignment and adaptive stage selection (`1..=64` stages).
pub mod alignment;
/// Deterministic anisotropic background centering ([`BasePriorProfile`]).
pub mod base_prior;
/// Pure `f32` vector norms, cosine similarity, Gram-Schmidt orthonormalization, and covariance PCA.
pub mod geometry;
/// Stratified robust OOD null calibration ([`NullCalibrationEnvelope`], [`GeometricDeviation`]).
pub mod null_calibration;
/// Closed-form 2D orthogonal Procrustes rotational phase estimation and Q0.7 quantization.
pub mod procrustes;
/// Deterministic 4x8-bit Rademacher and orthogonal SimHash locality signature encoders.
pub mod simhash;

pub use self::alignment::*;
pub use self::base_prior::*;
pub use self::geometry::*;
pub use self::null_calibration::*;
pub use self::procrustes::*;
pub use self::simhash::*;
