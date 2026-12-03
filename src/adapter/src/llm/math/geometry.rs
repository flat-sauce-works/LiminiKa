// name: src/adapter/src/llm/math/geometry.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `f32` vector geometry, Gram-Schmidt orthonormalization, residual projection, and linear
//! CKA similarity for `Lv.3 adapter/llm` (`0` external deps, `0` `unsafe`).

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
        // Two passes of modified Gram-Schmidt preserve orthogonality on ill-conditioned activations.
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

/// Computes linear Centered Kernel Alignment (CKA) between two sample matrices `x` and `y`
/// (`n` samples x `d` features) in `f64` for deterministic layer ranking.
#[must_use]
pub fn linear_cka(x: &[Vec<f32>], y: &[Vec<f32>]) -> f32 {
    let n = x.len().min(y.len());
    if n < 2 {
        return 0.0;
    }
    let gram = |rows: &[Vec<f32>]| -> Vec<f64> {
        let mut k = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in i..n {
                let d = f64::from(dot_f32(&rows[i], &rows[j]));
                k[i * n + j] = d;
                k[j * n + i] = d;
            }
        }
        // Double-center K -> H K H.
        let mut row_mean = vec![0.0_f64; n];
        let mut grand = 0.0_f64;
        for i in 0..n {
            let mut s = 0.0_f64;
            for j in 0..n {
                s += k[i * n + j];
            }
            row_mean[i] = s / (n as f64);
            grand += row_mean[i];
        }
        grand /= n as f64;
        for i in 0..n {
            for j in 0..n {
                k[i * n + j] = k[i * n + j] - row_mean[i] - row_mean[j] + grand;
            }
        }
        k
    };
    let kx = gram(x);
    let ky = gram(y);
    let mut num = 0.0_f64;
    let mut den_x = 0.0_f64;
    let mut den_y = 0.0_f64;
    for i in 0..(n * n) {
        num += kx[i] * ky[i];
        den_x += kx[i] * kx[i];
        den_y += ky[i] * ky[i];
    }
    let denom = (den_x * den_y).sqrt();
    if denom <= 1e-18 {
        0.0
    } else {
        (num / denom).clamp(0.0, 1.0) as f32
    }
}
