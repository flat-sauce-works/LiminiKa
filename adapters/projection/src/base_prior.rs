// name: adapters/projection/src/base_prior.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic anisotropic background centering ([`BasePriorProfile`]) for stripping shared
//! common-mode directions from continuous sample vectors (`0` internal deps, `0` external deps,
//! `0` `unsafe`).

use crate::geometry::{extract_principal_components, project_orthogonal_residual};

/// Fitted neutral sample mean and leading common-mode orthonormal subspace for stripping shared
/// background anisotropy before locality hashing and OOD deviation scoring.
#[derive(Debug, Clone, PartialEq)]
pub struct BasePriorProfile {
    /// Sample count used to fit this prior.
    pub sample_count: usize,
    /// Per-dimension empirical mean across neutral reference samples.
    pub mean: Vec<f32>,
    /// Orthonormal common-mode directions (up to `max_rank`) capturing shared background modes.
    pub common_basis: Vec<Vec<f32>>,
}

impl BasePriorProfile {
    /// Fits a [`BasePriorProfile`] from neutral reference vectors `samples` (`n x d`), retaining
    /// up to `max_rank` leading orthogonal background directions (pass `0` for mean-only
    /// centering).
    #[must_use]
    pub fn fit(samples: &[Vec<f32>], max_rank: usize) -> Self {
        let Some(first) = samples.first() else {
            return Self {
                sample_count: 0,
                mean: Vec::new(),
                common_basis: Vec::new(),
            };
        };
        let dim = first.len();
        if dim == 0 {
            return Self {
                sample_count: 0,
                mean: Vec::new(),
                common_basis: Vec::new(),
            };
        }

        let mut mean_f64 = vec![0.0_f64; dim];
        let mut valid_count = 0usize;
        for row in samples {
            if row.len() != dim {
                continue;
            }
            for (acc, &v) in mean_f64.iter_mut().zip(row.iter()) {
                if v.is_finite() {
                    *acc += f64::from(v);
                }
            }
            valid_count += 1;
        }
        if valid_count == 0 {
            return Self {
                sample_count: 0,
                mean: vec![0.0_f32; dim],
                common_basis: Vec::new(),
            };
        }
        let inv_n = 1.0 / (valid_count as f64);
        let mean: Vec<f32> = mean_f64.iter().map(|&s| (s * inv_n) as f32).collect();

        if max_rank == 0 {
            return Self {
                sample_count: valid_count,
                mean,
                common_basis: Vec::new(),
            };
        }

        // Center samples and extract top-`max_rank` principal eigenvectors of the shared
        // covariance matrix (`X^T X`) so only reference-wide background modes are stripped.
        let centered: Vec<Vec<f32>> = samples
            .iter()
            .filter(|r| r.len() == dim)
            .map(|r| {
                r.iter()
                    .zip(mean.iter())
                    .map(|(&v, &m)| if v.is_finite() { v - m } else { 0.0 })
                    .collect()
            })
            .collect();
        let common_basis = extract_principal_components(&centered, max_rank);

        Self {
            sample_count: valid_count,
            mean,
            common_basis,
        }
    }

    /// Removes the neutral mean and common-mode subspace from `vec`, returning `(residual, rho)`.
    #[must_use]
    pub fn residualize(&self, vec: &[f32]) -> (Vec<f32>, f32) {
        project_orthogonal_residual(vec, &self.mean, &self.common_basis)
    }
}
