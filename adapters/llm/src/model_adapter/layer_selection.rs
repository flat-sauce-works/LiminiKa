// name: adapters/llm/src/model_adapter/layer_selection.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Model-agnostic RoPE steering layer bitmask helpers and deterministic CKA-based adaptive layer
//! selection generalized across depths `L in 1..=64` (`0` external deps, `0` `unsafe`).

use crate::math::linear_cka;

/// Lower fractional depth of the default candidate steering band (`floor(0.35 * L)`).
pub const DEFAULT_CANDIDATE_BAND_START_RATIO: f32 = 0.35;

/// Returns a bitmask covering layers `0..num_layers` (`num_layers` clamped to `64`).
#[inline]
#[must_use]
pub const fn active_layers_mask(num_layers: usize) -> u64 {
    if num_layers == 0 {
        0
    } else if num_layers >= 64 {
        u64::MAX
    } else {
        (1u64 << num_layers) - 1
    }
}

/// Clips `mask` strictly to valid layers `0..num_layers`.
#[inline]
#[must_use]
pub const fn clip_layer_mask(mask: u64, num_layers: usize) -> u64 {
    mask & active_layers_mask(num_layers)
}

/// Returns the upper-half layer bitmask `[num_layers / 2 .. num_layers)`.
#[inline]
#[must_use]
pub const fn top_half_layer_mask(num_layers: usize) -> u64 {
    let clamped = if num_layers > 64 { 64 } else { num_layers };
    let start = clamped / 2;
    let full = active_layers_mask(clamped);
    let below = active_layers_mask(start);
    full & !below
}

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
    let num_layers = per_layer_probes.len().min(64);
    if num_layers == 0 || target_count == 0 {
        return LayerSelectionResult {
            layer_mask: 0,
            primary_probe_layer: 0,
            layer_scores: Vec::new(),
        };
    }
    if num_layers == 1 {
        return LayerSelectionResult {
            layer_mask: 1u64,
            primary_probe_layer: 0,
            layer_scores: vec![(0, 1.0)],
        };
    }
    let start = ((num_layers as f32) * DEFAULT_CANDIDATE_BAND_START_RATIO).floor() as usize;
    let band_start = start.max(1).min(num_layers - 1);
    let mut scores: Vec<(usize, f32)> = Vec::with_capacity(num_layers - band_start);
    for l in band_start..num_layers {
        let cka = linear_cka(&per_layer_probes[l - 1], &per_layer_probes[l]);
        let novelty = (1.0 - cka).clamp(0.0, 1.0);
        scores.push((l, novelty));
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut mask = 0u64;
    let take_n = target_count.min(scores.len());
    for &(layer_idx, _) in scores.iter().take(take_n) {
        mask |= 1u64 << layer_idx;
    }
    let primary_probe_layer = scores.first().map_or(num_layers / 2, |&(l, _)| l);
    LayerSelectionResult {
        layer_mask: clip_layer_mask(mask, num_layers),
        primary_probe_layer,
        layer_scores: scores,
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
