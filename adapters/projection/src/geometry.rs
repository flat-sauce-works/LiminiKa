// name: adapters/projection/src/geometry.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `f32` vector geometry, modified Gram-Schmidt orthonormalization, orthogonal residual
//! projection, and deflated covariance PCA (`0` internal deps, `0` external deps, `0` `unsafe`).

/// Computes the Euclidean L2 norm of `v` in `f64` accumulation (finite-guarded against `f32::MAX`
/// squaring overflow).
#[inline]
#[must_use]
pub fn l2_norm_f64(v: &[f32]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &x in v {
        if x.is_finite() {
            let a = f64::from(x).abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return 0.0;
    }
    let inv = 1.0 / max_abs;
    let mut sum = 0.0_f64;
    for &x in v {
        if x.is_finite() {
            let s = f64::from(x) * inv;
            sum += s * s;
        }
    }
    let norm = max_abs * sum.sqrt();
    if norm.is_finite() { norm } else { 0.0 }
}

/// Computes the inner product `dot(a, b)` over the shared prefix in `f64` accumulation, returning
/// `0.0` fail-closed if the result overflows to non-finite.
#[inline]
#[must_use]
pub fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut sum = 0.0_f64;
    for i in 0..n {
        let ai = a[i];
        let bi = b[i];
        if ai.is_finite() && bi.is_finite() {
            sum += f64::from(ai) * f64::from(bi);
        }
    }
    if sum.is_finite() { sum } else { 0.0 }
}

/// Computes the Euclidean L2 norm of `v` in `f64` accumulation for numerical stability, saturating
/// to `f32::MAX` if finite `f64` norm exceeds `f32` range.
#[inline]
#[must_use]
pub fn l2_norm(v: &[f32]) -> f32 {
    let n = l2_norm_f64(v);
    if !n.is_finite() || n <= 0.0 {
        0.0
    } else if n > f64::from(f32::MAX) {
        f32::MAX
    } else {
        n as f32
    }
}

/// Computes the inner product `dot(a, b)` over the shared prefix in `f64` accumulation, clamped to
/// finite `f32` bounds.
#[inline]
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let sum = dot_f64(a, b);
    if !sum.is_finite() {
        0.0
    } else {
        sum.clamp(f64::from(-f32::MAX), f64::from(f32::MAX)) as f32
    }
}

/// Computes the cosine similarity between `a` and `b` in `f64`, returning `0.0` for degenerate or
/// non-finite inputs.
#[inline]
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let na = l2_norm_f64(a);
    let nb = l2_norm_f64(b);
    if !na.is_finite() || !nb.is_finite() || na <= 1e-12 || nb <= 1e-12 {
        return 0.0;
    }
    let n = a.len().min(b.len());
    let inv_a = 1.0 / na;
    let inv_b = 1.0 / nb;
    let mut sum = 0.0_f64;
    for i in 0..n {
        let ai = a[i];
        let bi = b[i];
        if ai.is_finite() && bi.is_finite() {
            sum += (f64::from(ai) * inv_a) * (f64::from(bi) * inv_b);
        }
    }
    if !sum.is_finite() {
        0.0
    } else {
        sum.clamp(-1.0, 1.0) as f32
    }
}

/// Normalizes `v` in-place to unit L2 norm in `f64`, returning the original finite norm (zero-safe).
#[inline]
pub fn normalize_in_place(v: &mut [f32]) -> f32 {
    let norm = l2_norm_f64(v);
    if !norm.is_finite() || norm <= 1e-12 {
        v.fill(0.0);
        return 0.0;
    }
    for x in v.iter_mut() {
        *x = if x.is_finite() {
            let scaled = f64::from(*x) / norm;
            if scaled.is_finite() {
                scaled as f32
            } else {
                0.0
            }
        } else {
            0.0
        };
    }
    if norm > f64::from(f32::MAX) {
        f32::MAX
    } else {
        norm as f32
    }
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
        let mut v: Vec<f32> = cand
            .iter()
            .map(|&x| if x.is_finite() { x } else { 0.0 })
            .collect();
        if normalize_in_place(&mut v) <= 1e-12 {
            continue;
        }
        // Two passes of modified Gram-Schmidt preserve orthogonality on ill-conditioned samples.
        for _ in 0..2 {
            for b in &basis {
                let proj = dot_f64(&v, b);
                if proj.is_finite() {
                    for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                        let next = f64::from(*vi) - proj * f64::from(bi);
                        *vi = if next.is_finite() { next as f32 } else { 0.0 };
                    }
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
                    let d = f64::from(v) - f64::from(m);
                    if d.is_finite() {
                        d.clamp(f64::from(-f32::MAX), f64::from(f32::MAX)) as f32
                    } else {
                        0.0
                    }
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
    let centered_norm = l2_norm_f64(&centered);
    if !centered_norm.is_finite() || centered_norm <= 1e-12 {
        return (centered, 0.0);
    }
    for b in basis {
        if b.len() != centered.len() {
            continue;
        }
        let proj = dot_f64(&centered, b);
        if proj.is_finite() {
            for (vi, &bi) in centered.iter_mut().zip(b.iter()) {
                let next = f64::from(*vi) - proj * f64::from(bi);
                *vi = if next.is_finite() {
                    next.clamp(f64::from(-f32::MAX), f64::from(f32::MAX)) as f32
                } else {
                    0.0
                };
            }
        }
    }
    let res_norm = l2_norm_f64(&centered);
    let ortho_ratio = if res_norm.is_finite() && centered_norm > 1e-12 {
        (res_norm / centered_norm).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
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
                let proj = dot_f64(row, &v);
                if proj.is_finite() {
                    for (acc, &x) in next.iter_mut().zip(row.iter()) {
                        let term = proj * f64::from(x);
                        if term.is_finite() {
                            *acc += term;
                        }
                    }
                }
            }
            let max_abs = next
                .iter()
                .copied()
                .filter(|x| x.is_finite())
                .map(f64::abs)
                .fold(0.0_f64, f64::max);
            if max_abs <= 1e-12 || !max_abs.is_finite() {
                v.fill(0.0);
                break;
            }
            let inv_max = 1.0 / max_abs;
            for (dst, &src) in v.iter_mut().zip(next.iter()) {
                let scaled = if src.is_finite() { src * inv_max } else { 0.0 };
                *dst = scaled as f32;
            }
            // Re-orthogonalize against all previously extracted eigenvectors (2-pass).
            for _ in 0..2 {
                for b in &basis {
                    let p = dot_f64(&v, b);
                    if p.is_finite() {
                        for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                            let d = f64::from(*vi) - p * f64::from(bi);
                            *vi = if d.is_finite() { d as f32 } else { 0.0 };
                        }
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
            let p = dot_f64(row, &v);
            if p.is_finite() {
                for (ri, &vi) in row.iter_mut().zip(v.iter()) {
                    let d = f64::from(*ri) - p * f64::from(vi);
                    *ri = if d.is_finite() {
                        d.clamp(f64::from(-f32::MAX), f64::from(f32::MAX)) as f32
                    } else {
                        0.0
                    };
                }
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

    #[test]
    fn finite_float_bulwark_guards_nan_inf_and_f32_max_across_projection_math() {
        use crate::alignment::linear_gram_alignment;
        use crate::null_calibration::RobustScalarSummary;
        use crate::procrustes::{PairLayout, compute_2d_procrustes_phase_deltas_rad};
        use crate::simhash::{DEFAULT_SIMHASH_SEED, RademacherSimHash};

        let huge = vec![f32::MAX, f32::MAX, 1.0, 0.0];
        let sim = cosine_similarity(&huge, &huge);
        assert!(sim.is_finite() && (sim - 1.0).abs() < 1e-5);

        let mut dirty = vec![f32::NAN, f32::INFINITY, f32::MAX, -f32::MAX];
        let norm = normalize_in_place(&mut dirty);
        assert!(norm.is_finite());
        assert!(dirty.iter().all(|v| v.is_finite()));

        let basis = build_orthonormal_basis(&[vec![f32::NAN, 1e38, 0.0], vec![0.0, 0.0, 1e38]], 2);
        assert_eq!(basis.len(), 2);
        assert!(basis.iter().flatten().all(|v| v.is_finite()));

        let pcs = extract_principal_components(&[vec![1e30, 0.0, 0.0], vec![-1e30, 0.0, 0.0]], 1);
        assert_eq!(pcs.len(), 1);
        assert!(pcs[0].iter().all(|v| v.is_finite()));

        let align = linear_gram_alignment(
            &[vec![1e30, 0.0], vec![0.0, 1e30], vec![1e30, 1e30]],
            &[vec![1e30, 0.0], vec![0.0, 1e30], vec![1e30, 1e30]],
        );
        assert!(align.is_finite() && (align - 1.0).abs() < 1e-5);

        // Huge slice_count with empty inputs must return empty Vec without OOM.
        let oom_guard = compute_2d_procrustes_phase_deltas_rad(
            PairLayout::HalfSplit,
            usize::MAX / 4,
            2,
            &[],
            &[],
        );
        assert!(oom_guard.is_empty());

        let proc_nan = compute_2d_procrustes_phase_deltas_rad(
            PairLayout::Interleaved,
            1,
            4,
            &[f32::NAN, 1.0, 1.0, 0.0],
            &[f32::INFINITY, 0.0, 0.0, 1.0],
        );
        assert!(proc_nan.iter().all(|v| v.is_finite()));

        let summary = RobustScalarSummary::from_values(&[-f32::MAX, f32::MAX, f32::NAN]).unwrap();
        assert!(summary.mean.is_finite() && summary.std.is_finite() && summary.mad.is_finite());
        assert!(summary.high_bound().is_finite());

        let hasher = RademacherSimHash::new(8, DEFAULT_SIMHASH_SEED).unwrap();
        let sig_huge = hasher.encode(&[f32::MAX; 8]);
        assert_ne!(sig_huge, 0);
        assert!(RademacherSimHash::new(usize::MAX, DEFAULT_SIMHASH_SEED).is_none());
    }
}
