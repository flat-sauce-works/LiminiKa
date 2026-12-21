// name: adapters/llm/src/math.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-Rust RoPE geometry descriptors, norm-preserving phase steering kernels, and RoPE-layout
//! Procrustes bridge (`0` external deps, `0` `unsafe`, WASM-compatible).
//!
//! Domain-agnostic vector geometry, PCA, CKA alignment, and 2D Procrustes primitives live in
//! `liminika-projection` (re-exported as [`crate::projection`]).

use liminika_core::ScaledVector64;
use liminika_projection::procrustes::{PairLayout, compute_2d_procrustes_phase_deltas_rad};

/// Pairing convention for Rotary Position Embeddings (RoPE).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RopeLayout {
    /// Pair `(i, i + rotary_dim / 2)` (Llama / Phi-3 / Phi-4 / Mistral-HF style).
    HalfSplit,
    /// Pair `(2 * i, 2 * i + 1)` (GPT-NeoX / GGUF interleaved style).
    Interleaved,
}

/// Immutable per-model attention head geometry governing RoPE steering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RopeGeometry {
    /// RoPE complex-pair layout.
    pub layout: RopeLayout,
    /// Full attention head dimension (`head_dim`, positive even).
    pub head_dim: usize,
    /// Rotary-active dimension per head (`rotary_dim <= head_dim`, positive even).
    pub rotary_dim: usize,
    /// Number of query attention heads (`<= 64`).
    pub num_q_heads: usize,
    /// Number of key/value heads (GQA).
    pub num_kv_heads: usize,
    /// Total number of Transformer layers.
    pub num_layers: usize,
}

impl RopeGeometry {
    /// Validates structural divisibility invariants fail-closed.
    ///
    /// # Errors
    /// Returns a diagnostic message when any head or rotary dimension violates RoPE invariants.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err("head_dim must be a positive even integer");
        }
        if self.rotary_dim == 0
            || !self.rotary_dim.is_multiple_of(2)
            || self.rotary_dim > self.head_dim
        {
            return Err("rotary_dim must be positive, even, and <= head_dim");
        }
        if self.num_q_heads == 0 || self.num_q_heads > 64 {
            return Err("num_q_heads must lie in 1..=64");
        }
        if self.num_kv_heads == 0 || !self.num_q_heads.is_multiple_of(self.num_kv_heads) {
            return Err("num_q_heads must be divisible by num_kv_heads");
        }
        if self.num_layers == 0 || self.num_layers > 64 {
            return Err("num_layers must lie in 1..=64");
        }
        Ok(())
    }

    /// Returns the flattened rotary slice length `num_q_heads * rotary_dim` (saturating on
    /// overflow so malformed external geometries never panic).
    #[inline(always)]
    #[must_use]
    pub const fn q_rot_len(&self) -> usize {
        self.num_q_heads.saturating_mul(self.rotary_dim)
    }

    /// Returns the checked flattened rotary slice length `num_q_heads.checked_mul(rotary_dim)`.
    #[inline(always)]
    #[must_use]
    pub const fn checked_q_rot_len(&self) -> Option<usize> {
        self.num_q_heads.checked_mul(self.rotary_dim)
    }
}

/// Computes per-head optimal 2D rotational phase deltas in radians (`[-PI, PI]`) aligning
/// `source_q_rot` toward `target_q_rot` across `geom.num_q_heads`.
#[must_use]
pub fn compute_procrustes_phase_deltas_rad(
    geom: RopeGeometry,
    source_q_rot: &[f32],
    target_q_rot: &[f32],
) -> Vec<f32> {
    let layout = match geom.layout {
        RopeLayout::HalfSplit => PairLayout::HalfSplit,
        RopeLayout::Interleaved => PairLayout::Interleaved,
    };
    compute_2d_procrustes_phase_deltas_rad(
        layout,
        geom.num_q_heads,
        geom.rotary_dim,
        source_q_rot,
        target_q_rot,
    )
}

/// Applies per-head radian rotations `deltas_rad[0..num_q_heads]` in-place across a flattened
/// `[num_q_heads * rotary_dim]` pre-RoPE query slice (`0` alloc, `0` `unsafe`).
///
/// Exact norm-preserving 2D rotation per complex pair:
/// `(x', y') = (x cos(theta) - y sin(theta), x sin(theta) + y cos(theta))`.
pub fn apply_rope_phase_deltas_f32(
    geom: RopeGeometry,
    q_rot_inout: &mut [f32],
    deltas_rad: &[f32],
) {
    let heads = geom.num_q_heads.min(deltas_rad.len());
    let rdim = geom.rotary_dim;
    let half = rdim / 2;
    let Some(required_len) = heads.checked_mul(rdim) else {
        return;
    };
    if heads == 0 || half == 0 || q_rot_inout.len() < required_len {
        return;
    }

    for (h, &theta) in deltas_rad.iter().enumerate().take(heads) {
        if !theta.is_finite() || theta.abs() <= 1e-7 {
            continue;
        }
        let (sin_t, cos_t) = theta.sin_cos();
        let Some(base) = h.checked_mul(rdim) else {
            break;
        };
        match geom.layout {
            RopeLayout::HalfSplit => {
                for p in 0..half {
                    let x = q_rot_inout[base + p];
                    let y = q_rot_inout[base + half + p];
                    q_rot_inout[base + p] = x * cos_t - y * sin_t;
                    q_rot_inout[base + half + p] = x * sin_t + y * cos_t;
                }
            }
            RopeLayout::Interleaved => {
                for p in 0..half {
                    let idx = base + 2 * p;
                    let x = q_rot_inout[idx];
                    let y = q_rot_inout[idx + 1];
                    q_rot_inout[idx] = x * cos_t - y * sin_t;
                    q_rot_inout[idx + 1] = x * sin_t + y * cos_t;
                }
            }
        }
    }
}

/// Converts a `Lv.2 ScaledVector64` (sub-LSB Q0.15 `[-32512, 32512]`) into per-head radian
/// angles bounded by `max_rad`.
///
/// Returns an all-zero vector (length `num_q_heads`) when `scaled` is zero or `max_rad` is
/// degenerate. This is the single source of truth shared by the CPU reference kernel and any GPU
/// implementation (the GPU path uploads exactly these angles once per turn).
#[must_use]
pub fn scaled_vector_phase_deltas_rad(
    geom: RopeGeometry,
    scaled: &ScaledVector64,
    max_rad: f32,
) -> Vec<f32> {
    let heads = geom.num_q_heads.min(64);
    let mut deltas = vec![0.0_f32; heads];
    if !max_rad.is_finite() || max_rad <= 1e-7 || scaled.is_zero() {
        return deltas;
    }
    let scale = max_rad / 32_512.0_f32;
    for (dst, &q15) in deltas.iter_mut().zip(scaled.q15.iter()) {
        *dst = f32::from(q15) * scale;
    }
    deltas
}

/// Converts a `Lv.2 ScaledVector64` (sub-LSB Q0.15 `[-32512, 32512]`) into per-head radian
/// angles bounded by `max_rad` and applies them in-place onto `q_rot_inout`.
pub fn apply_scaled_vector_rope_steering(
    geom: RopeGeometry,
    q_rot_inout: &mut [f32],
    scaled: &ScaledVector64,
    max_rad: f32,
) {
    let deltas = scaled_vector_phase_deltas_rad(geom, scaled, max_rad);
    if deltas.iter().all(|&d| d == 0.0) {
        return;
    }
    apply_rope_phase_deltas_f32(geom, q_rot_inout, &deltas);
}

#[cfg(test)]
mod tests {
    use liminika_projection::geometry::l2_norm;

    use super::*;

    #[test]
    fn rope_steering_preserves_l2_norm_for_both_layouts() {
        for layout in [RopeLayout::HalfSplit, RopeLayout::Interleaved] {
            let geom = RopeGeometry {
                layout,
                head_dim: 8,
                rotary_dim: 8,
                num_q_heads: 2,
                num_kv_heads: 2,
                num_layers: 2,
            };
            assert!(geom.validate().is_ok());
            let mut q: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 1.5).collect();
            let before = l2_norm(&q);
            let mut scaled = ScaledVector64::zeroed();
            scaled.q15[0] = 16_256;
            scaled.q15[1] = -24_000;
            apply_scaled_vector_rope_steering(geom, &mut q, &scaled, 0.25);
            let after = l2_norm(&q);
            assert!(
                (before - after).abs() < 1e-5,
                "RoPE steering must preserve L2 norm (before={before}, after={after})"
            );
        }
    }

    #[test]
    fn rope_steering_handles_overflowing_geometry_without_panicking() {
        let bad_geom = RopeGeometry {
            layout: RopeLayout::HalfSplit,
            head_dim: usize::MAX - 1,
            rotary_dim: usize::MAX - 1,
            num_q_heads: 4,
            num_kv_heads: 4,
            num_layers: 1,
        };
        assert!(bad_geom.checked_q_rot_len().is_none());
        assert_eq!(bad_geom.q_rot_len(), usize::MAX);

        let mut q = [1.0_f32; 8];
        let deltas = [0.25_f32; 4];
        apply_rope_phase_deltas_f32(bad_geom, &mut q, &deltas);
        assert_eq!(q, [1.0_f32; 8]);
    }
}
