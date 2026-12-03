// name: src/adapter/src/llm/pooling/base_prior.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Neutral startup base-prior probes and deterministic anisotropic subspace centering
//! ([`BasePriorProfile`]) for pre-RoPE LLM query activations (`0` external deps, `0` `unsafe`).

use crate::llm::math::{build_orthonormal_basis, l2_norm, project_orthogonal_residual};

/// Embedded 24-prompt multilingual neutral startup prior probe corpus.
pub const DEFAULT_STARTUP_PRIOR_PROBES_RAW: &str = include_str!("startup_prior_probes.txt");

/// Parses non-empty, non-comment neutral startup prior probes deterministically.
#[must_use]
pub fn default_startup_prior_probes() -> Vec<&'static str> {
    DEFAULT_STARTUP_PRIOR_PROBES_RAW
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect()
}

/// Fitted neutral activation mean and leading common-mode orthonormal subspace for stripping
/// shared LLM anisotropy before SimHash encoding and OOD scoring.
#[derive(Debug, Clone, PartialEq)]
pub struct BasePriorProfile {
    /// Sample count used to fit this prior.
    pub sample_count: usize,
    /// Per-dimension empirical mean across startup prior probes.
    pub mean: Vec<f32>,
    /// Orthonormal common-mode directions (up to `max_rank`) capturing generic prompt background.
    pub common_basis: Vec<Vec<f32>>,
}

impl BasePriorProfile {
    /// Fits a [`BasePriorProfile`] from neutral probe activation vectors `probes` (`n x d`),
    /// retaining up to `max_rank` leading orthogonal background directions (pass `0` for mean-only
    /// centering).
    #[must_use]
    pub fn fit(probes: &[Vec<f32>], max_rank: usize) -> Self {
        let Some(first) = probes.first() else {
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
        for row in probes {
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

        // Center each probe and sort by descending residual energy for deterministic basis order.
        let mut centered: Vec<(f32, Vec<f32>)> = probes
            .iter()
            .filter(|r| r.len() == dim)
            .map(|r| {
                let c: Vec<f32> = r
                    .iter()
                    .zip(mean.iter())
                    .map(|(&v, &m)| if v.is_finite() { v - m } else { 0.0 })
                    .collect();
                (l2_norm(&c), c)
            })
            .collect();
        centered.sort_by(|a, b| b.0.total_cmp(&a.0));
        let ordered: Vec<Vec<f32>> = centered.into_iter().map(|(_, c)| c).collect();
        let common_basis = build_orthonormal_basis(&ordered, max_rank);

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
