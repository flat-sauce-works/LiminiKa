// name: archive/eval/candle_eval/src/bin/full_stack_e2e/models.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin re-export shim routing `full_stack_e2e` to the shared `liminika-candle-eval` library.

pub use liminika_candle_eval::metrics::{
    count_expected_hits, delta_log_prob, kl_and_max_abs, pct, resolve_forbidden_token_id,
    summarize_latencies_ms,
};
pub use liminika_candle_eval::models::{LiveBackend, ModelKind};
pub use liminika_candle_eval::telemetry::{
    DeviceMemSample, dir_total_bytes_with_ext, query_gpu_info, sample_device_mem_metrics,
};

/// Semantic forbidden-keyword counter forwarding to the shared library (English-only default).
pub fn count_semantic_forbid_hits(reply: &str, forbidden: &[&str]) -> (usize, usize) {
    liminika_candle_eval::metrics::count_semantic_forbid_hits(reply, forbidden, &[])
}
