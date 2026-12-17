// name: adapters/llm/src/model_adapter/layer_selection.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Model-agnostic RoPE steering layer bitmask helpers and deterministic CKA-based adaptive layer
//! selection generalized across depths `L in 1..=64`, delegating core alignment math to
//! `liminika-projection` (`0` external deps, `0` `unsafe`).

pub use liminika_projection::alignment::{
    DEFAULT_CANDIDATE_BAND_START_RATIO, active_stages_mask as active_layers_mask,
    clip_stage_mask as clip_layer_mask, top_half_stage_mask as top_half_layer_mask,
};

use liminika_projection::alignment::select_stages_by_alignment;

/// Result of deterministic CKA-guided layer selection.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerSelectionResult {
    /// Selected 64-bit layer bitmask.
    pub layer_mask: u64,
    /// Best representative probe layer index (highest semantic differentiation score).
    pub primary_probe_layer: usize,
    /// Per-layer differentiation score (`1.0 - mean_adjacent_cka`) across candidate layers.
    pub layer_scores: Vec<(usize, f32)>,
}

/// Selects up to `target_count` layers inside `[floor(0.35 * L), L)` whose representations evolve
/// most strongly across consecutive layers (`1.0 - linear_cka(layer_l, layer_{l-1})`), returning
/// both the steering bitmask and the single best `primary_probe_layer` for SimHash extraction.
#[must_use]
pub fn select_layers_by_cka(
    per_layer_probes: &[Vec<Vec<f32>>],
    target_count: usize,
) -> LayerSelectionResult {
    let selected = select_stages_by_alignment(per_layer_probes, target_count);
    LayerSelectionResult {
        layer_mask: selected.stage_mask,
        primary_probe_layer: selected.primary_probe_stage,
        layer_scores: selected.stage_scores,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_layers_by_cka_handles_single_and_empty_layer_models_without_underflow() {
        let empty = select_layers_by_cka(&[], 2);
        assert_eq!(empty.layer_mask, 0);
        assert_eq!(empty.primary_probe_layer, 0);
        assert!(empty.layer_scores.is_empty());

        let single_probe = vec![vec![vec![1.0f32, 0.0], vec![0.0, 1.0]]];
        let zero_target = select_layers_by_cka(&single_probe, 0);
        assert_eq!(zero_target.layer_mask, 0);
        assert!(zero_target.layer_scores.is_empty());

        let single = select_layers_by_cka(&single_probe, 1);
        assert_eq!(single.layer_mask, 1u64);
        assert_eq!(single.primary_probe_layer, 0);
        assert_eq!(single.layer_scores, vec![(0, 1.0)]);
    }
}
