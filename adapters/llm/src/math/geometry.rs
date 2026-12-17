// name: adapters/llm/src/math/geometry.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Re-exports of pure `f32` vector geometry, Gram-Schmidt orthonormalization, orthogonal residual
//! projection, deflated covariance PCA, and linear CKA similarity from `liminika-projection`
//! (`0` external deps, `0` `unsafe`).

pub use liminika_projection::alignment::linear_gram_alignment as linear_cka;
pub use liminika_projection::geometry::{
    build_orthonormal_basis, cosine_similarity, dot_f32, extract_principal_components, l2_norm,
    normalize_in_place, project_orthogonal_residual,
};
