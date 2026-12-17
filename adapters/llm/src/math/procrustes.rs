// name: adapters/llm/src/math/procrustes.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Closed-form 2D orthogonal Procrustes phase estimation over pre-RoPE attention head slices,
//! delegating core math to `liminika-projection` (`0` external deps, `0` `unsafe`).

use liminika_projection::procrustes::{PairLayout, compute_2d_procrustes_phase_deltas_rad};

pub use liminika_projection::procrustes::quantize_phase_deltas_q7;

use super::rope::{RopeGeometry, RopeLayout};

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
