// name: adapters/projection/src/geometry.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `f32` vector geometry, modified Gram-Schmidt orthonormalization, orthogonal residual
//! projection, and deflated covariance PCA (`0` internal deps, `0` external deps, `0` `unsafe`).

/// Computes the Euclidean L2 norm of `v` in `f64` accumulation for numerical stability.
#[inline]
#[must_use]
pub fn l2_norm(v: &[f32]) -> f32 {
    let mut sum = 0.0_f64;
    for &x in v {
        if x.is_finite() {
            let xd = f64::from(x);
            sum += xd * xd;
        }
    }
    sum.sqrt() as f32
}

/// Computes the inner product `dot(a, b)` over the shared prefix in `f64` accumulation.
#[inline]
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut sum = 0.0_f64;
    for i in 0..n {
        let ai = a[i];
        let bi = b[i];
        if ai.is_finite() && bi.is_finite() {
            sum += f64::from(ai) * f64::from(bi);
        }
    }
    sum as f32
}

/// Computes the cosine similarity between `a` and `b`, returning `0.0` for degenerate inputs.
#[inline]
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let na = l2_norm(a);
    let nb = l2_norm(b);
    if na <= 1e-12 || nb <= 1e-12 {
        return 0.0;
    }
    (dot_f32(a, b) / (na * nb)).clamp(-1.0, 1.0)
}

/// Normalizes `v` in-place to unit L2 norm, returning the original norm (zero-safe).
#[inline]
pub fn normalize_in_place(v: &mut [f32]) -> f32 {
    let norm = l2_norm(v);
    if norm <= 1e-12 {
        v.fill(0.0);
        return 0.0;
    }
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x = if x.is_finite() { *x * inv } else { 0.0 };
    }
    norm
}

/// Builds a deterministic modified Gram-Schmidt orthonormal basis from `vectors` (up to `max_rank`).
#[must_use]
pub fn build_orthonormal_basis(vectors: &[Vec<f32>], max_rank: usize) -> Vec<Vec<f32>> {
    if vectors.is_empty() || max_rank == 0 {
        return Vec::new();
    }
    let dim = vectors[0].len();
    if dim == 0 {
        return Vec::new();
    }
    let mut basis: Vec<Vec<f32>> = Vec::with_capacity(max_rank.min(vectors.len()));
    for cand in vectors {
        if basis.len() >= max_rank {
            break;
        }
        if cand.len() != dim {
            continue;
        }
        let mut v = cand.clone();
        // Two passes of modified Gram-Schmidt preserve orthogonality on ill-conditioned samples.
        for _ in 0..2 {
            for b in &basis {
                let proj = dot_f32(&v, b);
                for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                    *vi -= proj * bi;
                }
            }
        }
        let norm = normalize_in_place(&mut v);
        if norm > 1e-5 {
            basis.push(v);
        }
    }
    basis
}

/// Subtracts `mean` (when length matches) and removes components along an orthonormal `basis`,
/// returning `(residual, orthogonal_ratio)`.
#[must_use]
pub fn project_orthogonal_residual(
    vec: &[f32],
    mean: &[f32],
    basis: &[Vec<f32>],
) -> (Vec<f32>, f32) {
    let mut centered: Vec<f32> = if mean.len() == vec.len() {
        vec.iter()
            .zip(mean.iter())
            .map(|(&v, &m)| {
                if v.is_finite() && m.is_finite() {
                    v - m
                } else {
                    0.0
                }
            })
            .collect()
    } else {
        vec.iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect()
    };
    let centered_norm = l2_norm(&centered);
    if centered_norm <= 1e-12 {
        return (centered, 0.0);
    }
    for b in basis {
        if b.len() != centered.len() {
            continue;
        }
        let proj = dot_f32(&centered, b);
        for (vi, &bi) in centered.iter_mut().zip(b.iter()) {
            *vi -= proj * bi;
        }
    }
    let res_norm = l2_norm(&centered);
    let ortho_ratio = (res_norm / centered_norm).clamp(0.0, 1.0);
    (centered, ortho_ratio)
}

/// Extracts up to `max_rank` deterministic top principal eigenvectors of the sample matrix
/// `rows` (`n x d`, already mean-centered) via deflated power iteration (`f64` accumulation,
/// zero RNG, zero external deps, zero `unsafe`).
///
/// Unlike taking individual high-norm outlier samples, each extracted basis vector maximizes
/// variance *shared across the entire reference set* (`argmax ||X v||^2`), stripping common-mode
/// background cones without erasing isolated local clusters.
#[must_use]
pub fn extract_principal_components(rows: &[Vec<f32>], max_rank: usize) -> Vec<Vec<f32>> {
    let Some(first) = rows.first() else {
        return Vec::new();
    };
    let dim = first.len();
    if dim == 0 || max_rank == 0 {
        return Vec::new();
    }
    let mut work: Vec<Vec<f32>> = rows
        .iter()
        .filter(|r| r.len() == dim)
        .map(|r| {
            r.iter()
                .map(|&v| if v.is_finite() { v } else { 0.0 })
                .collect()
        })
        .collect();
    let n = work.len();
    if n == 0 {
        return Vec::new();
    }

    let rank_cap = max_rank.min(n).min(dim);
    let mut basis: Vec<Vec<f32>> = Vec::with_capacity(rank_cap);
    const POWER_ITERS: usize = 20;

    for _ in 0..rank_cap {
        // Seed deterministically from the highest-energy remaining residual row.
        let best_row = work
            .iter()
            .enumerate()
            .map(|(idx, r)| (idx, l2_norm(r)))
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
        let Some((seed_idx, seed_norm)) = best_row else {
            break;
        };
        if seed_norm <= 1e-6 {
            break;
        }
        let mut v = work[seed_idx].clone();
        if normalize_in_place(&mut v) <= 1e-6 {
            break;
        }

        let mut next = vec![0.0_f64; dim];
        for _ in 0..POWER_ITERS {
            next.fill(0.0);
            for row in &work {
                let proj = f64::from(dot_f32(row, &v));
                for (acc, &x) in next.iter_mut().zip(row.iter()) {
                    *acc += proj * f64::from(x);
                }
            }
            for (dst, &src) in v.iter_mut().zip(next.iter()) {
                *dst = src as f32;
            }
            // Re-orthogonalize against all previously extracted eigenvectors (2-pass).
            for _ in 0..2 {
                for b in &basis {
                    let p = dot_f32(&v, b);
                    for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                        *vi -= p * bi;
                    }
                }
            }
            if normalize_in_place(&mut v) <= 1e-6 {
                break;
            }
        }
        if l2_norm(&v) <= 0.5 {
            break;
        }

        // Canonicalize sign deterministically (largest-magnitude entry positive).
        let pivot_neg = v
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()).then_with(|| b.0.cmp(&a.0)))
            .is_some_and(|(_, &val)| val < 0.0);
        if pivot_neg {
            for x in &mut v {
                *x = -*x;
            }
        }

        // Deflate `work` along `v`.
        for row in &mut work {
            let p = dot_f32(row, &v);
            for (ri, &vi) in row.iter_mut().zip(v.iter()) {
                *ri -= p * vi;
            }
        }
        basis.push(v);
    }
    basis
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn principal_components_recover_dominant_shared_axis_and_strip_orthogonal_residual() {
        let rows = vec![
            vec![10.0, 0.5, 0.0, 0.0],
            vec![-10.0, -0.5, 0.0, 0.0],
            vec![8.0, -0.5, 0.0, 0.0],
            vec![-8.0, 0.5, 0.0, 0.0],
        ];
        let pcs = extract_principal_components(&rows, 1);
        assert_eq!(pcs.len(), 1);
        assert!(pcs[0][0].abs() > 0.99);

        let (res, ratio) = project_orthogonal_residual(&[5.0, 0.0, 1.0, 0.0], &[0.0; 4], &pcs);
        assert!(dot_f32(&res, &pcs[0]).abs() < 1e-5);
        assert!(res[0].abs() < 1e-2);
        assert!((res[2] - 1.0).abs() < 1e-5);
        assert!(ratio > 0.1 && ratio < 0.3);
    }
}
