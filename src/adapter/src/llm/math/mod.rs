// name: src/adapter/src/llm/math/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-Rust floating-point geometry, Procrustes phase estimation, and RoPE steering kernels
//! isolated inside `Lv.3 adapter/llm` (`0` external deps, `0` `unsafe`).

/// Vector norms, cosine similarity, Gram-Schmidt orthonormalization, and linear CKA.
pub mod geometry;
/// Closed-form 2D orthogonal Procrustes phase estimation.
pub mod procrustes;
/// RoPE geometry descriptors and norm-preserving phase steering kernels.
pub mod rope;

pub use self::geometry::*;
pub use self::procrustes::*;
pub use self::rope::*;
