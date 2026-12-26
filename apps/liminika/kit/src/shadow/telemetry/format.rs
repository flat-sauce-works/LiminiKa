// name: apps/liminika/kit/src/shadow/telemetry/format.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cold-path pure telemetry formatters (strictly 1-line RFC 8259 NDJSON and single-line human
//! summary composed exclusively of fixed-width integers, booleans, and static lowercase ASCII
//! enum labels) plus the pluggable colorless [`ColdTelemetrySink`] port (`0 std::fs`, `0`
//! external deps, `0 unsafe`, WASM-compatible).

use std::collections::VecDeque;

use liminika_shadow::{
    PublicShadowTelemetryEvent, TELEMETRY_FLAG_CONTEXT_INJECTED, TELEMETRY_FLAG_DENY_PRUNED,
    TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE, TELEMETRY_FLAG_MEDIATE_FIRED,
    TELEMETRY_FLAG_PARETO_ACTIVE, TELEMETRY_FLAG_PREFIX_REUSED, TELEMETRY_FLAG_RUNTIME_COMMITTED,
    TELEMETRY_FLAG_SPIKE_OUTLIER, TELEMETRY_FLAG_UNTRUSTED_INGRESS,
};

use crate::error::KitError;
use crate::shadow::control::ShadowAblationStage;

/// Default bounded line capacity of [`MemoryNdjsonTelemetrySink`] (`256` lines).
pub const DEFAULT_MEMORY_TELEMETRY_SINK_CAP: usize = 256;

/// Hard upper line capacity permitted for [`MemoryNdjsonTelemetrySink`] (`4,096` lines).
pub const MAX_MEMORY_TELEMETRY_SINK_CAP: usize = 4_096;

/// Formats one fixed-width [`PublicShadowTelemetryEvent`] into a single-line RFC 8259 valid JSON
/// object (NDJSON / JSON Lines) containing exclusively fixed-width integers, booleans, and static
/// lowercase ASCII enum labels.
///
/// By construction, zero arbitrary user strings enter this formatter, eliminating JSON escaping
/// defects and content leakage across cold-path logs and SSE streams.
#[must_use]
pub fn format_telemetry_event_ndjson(ev: &PublicShadowTelemetryEvent) -> String {
    let stage_label = ShadowAblationStage::from_code(ev.ablation_code)
        .map_or("unknown", ShadowAblationStage::as_ascii_label);
    let decision_label = ev.decision_kind.as_ascii_label();
    let lacuna_label = ev.lacuna_label();
    let tukey_label = ev.tukey_label();

    format!(
        concat!(
            "{{\"step_seq\":{},\"ablation_code\":{},\"ablation_stage\":\"{}\",",
            "\"decision\":\"{}\",\"decision_detail\":{},\"lacuna\":\"{}\",\"lacuna_code\":{},",
            "\"active_width\":{},\"max_depth_reached\":{},\"expanded_nodes\":{},",
            "\"pruned_nodes\":{},\"why_rejected_mask\":{},\"winner_branch_tag\":{},",
            "\"winner_effective_cost\":{},\"cost_margin\":{},\"external_score_delta\":{},",
            "\"score_spike_delta\":{},\"tukey\":\"{}\",\"tukey_code\":{},",
            "\"mediate_friction_q7\":{},\"denied_overlap_units\":{},\"lanes4_raw\":{},",
            "\"pareto_frontier_count\":{},\"stable_prefix_digest\":{},\"flags\":{},",
            "\"mediate_fired\":{},\"deny_pruned\":{},\"context_injected\":{},",
            "\"pareto_active\":{},\"external_score_active\":{},\"prefix_reused\":{},",
            "\"spike_outlier\":{},\"runtime_committed\":{},\"untrusted_ingress\":{}}}"
        ),
        ev.step_seq,
        ev.ablation_code,
        stage_label,
        decision_label,
        ev.decision_detail,
        lacuna_label,
        ev.lacuna_code,
        ev.active_width,
        ev.max_depth_reached,
        ev.expanded_nodes,
        ev.pruned_nodes,
        ev.why_rejected_mask,
        ev.winner_branch_tag,
        ev.winner_effective_cost,
        ev.cost_margin,
        ev.external_score_delta,
        ev.score_spike_delta,
        tukey_label,
        ev.tukey_class,
        ev.mediate_friction_q7,
        ev.denied_overlap_units,
        ev.lanes4_raw,
        ev.pareto_frontier_count,
        ev.stable_prefix_digest,
        ev.flags,
        ev.has_flag(TELEMETRY_FLAG_MEDIATE_FIRED),
        ev.has_flag(TELEMETRY_FLAG_DENY_PRUNED),
        ev.has_flag(TELEMETRY_FLAG_CONTEXT_INJECTED),
        ev.has_flag(TELEMETRY_FLAG_PARETO_ACTIVE),
        ev.has_flag(TELEMETRY_FLAG_EXTERNAL_SCORE_ACTIVE),
        ev.has_flag(TELEMETRY_FLAG_PREFIX_REUSED),
        ev.has_flag(TELEMETRY_FLAG_SPIKE_OUTLIER),
        ev.has_flag(TELEMETRY_FLAG_RUNTIME_COMMITTED),
        ev.has_flag(TELEMETRY_FLAG_UNTRUSTED_INGRESS),
    )
}

/// Formats one [`PublicShadowTelemetryEvent`] into a compact single-line human-readable ASCII
/// summary (`0` arbitrary user strings, `0` internal newlines or control bytes).
#[must_use]
pub fn format_telemetry_event_summary(ev: &PublicShadowTelemetryEvent) -> String {
    let stage_label = ShadowAblationStage::from_code(ev.ablation_code)
        .map_or("unknown", ShadowAblationStage::as_ascii_label);
    let spike_sign = if ev.score_spike_delta >= 0 { "+" } else { "" };
    format!(
        concat!(
            "step={} stage={} decision={} lacuna={} cost={} margin={} spike={}{} ",
            "tukey={} width={} depth={} nodes={} pruned={} friction={} denied={} flags={:#06x}"
        ),
        ev.step_seq,
        stage_label,
        ev.decision_kind.as_ascii_label(),
        ev.lacuna_label(),
        ev.winner_effective_cost,
        ev.cost_margin,
        spike_sign,
        ev.score_spike_delta,
        ev.tukey_label(),
        ev.active_width,
        ev.max_depth_reached,
        ev.expanded_nodes,
        ev.pruned_nodes,
        ev.mediate_friction_q7,
        ev.denied_overlap_units,
        ev.flags,
    )
}

/// Pluggable colorless cold-path sink receiving single-line NDJSON telemetry records (`0 std::fs`
/// in `kit/src/`; physical file-backed implementations plug in cleanly from `platform/fs`).
pub trait ColdTelemetrySink: Send + Sync {
    /// Preflights whether a single-line NDJSON record of `line_bytes` bytes fits within configured
    /// sink ceilings before irreversible runtime state is committed (`INV-11`).
    ///
    /// Defaults to `Ok(())` for external sink implementations that have no hard byte ceiling.
    ///
    /// # Errors
    /// Returns [`KitError`] (such as [`KitError::FileLimitExceeded`]) fail-closed when the record
    /// cannot fit.
    fn check_capacity(&self, _line_bytes: usize) -> Result<(), KitError> {
        Ok(())
    }

    /// Appends one validated single-line NDJSON record (without trailing newline).
    ///
    /// # Errors
    /// Returns [`KitError`] on sink rejection or downstream I/O failure.
    fn emit_ndjson_line(&mut self, line: &str) -> Result<(), KitError>;

    /// Flushes any buffered records to the sink backing target.
    ///
    /// # Errors
    /// Returns [`KitError`] on flush failure.
    fn flush(&mut self) -> Result<(), KitError>;
}

/// Bounded in-memory reference implementation of [`ColdTelemetrySink`] (`0 std::fs`,
/// WASM-compatible, FIFO eviction when capacity is reached).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryNdjsonTelemetrySink {
    max_lines: usize,
    lines: VecDeque<String>,
    dropped_lines: u64,
    flushed_count: u64,
}

impl MemoryNdjsonTelemetrySink {
    /// Creates an empty bounded in-memory NDJSON sink (`capacity` clamped to `1..=4,096`).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let max_lines = capacity.clamp(1, MAX_MEMORY_TELEMETRY_SINK_CAP);
        Self {
            max_lines,
            lines: VecDeque::with_capacity(max_lines.min(DEFAULT_MEMORY_TELEMETRY_SINK_CAP)),
            dropped_lines: 0,
            flushed_count: 0,
        }
    }

    /// Returns the number of currently buffered NDJSON lines.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.lines.len()
    }

    /// Returns `true` iff zero lines are currently buffered.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    /// Returns the count of older lines evicted due to bounded capacity.
    #[inline]
    #[must_use]
    pub const fn dropped_lines(&self) -> u64 {
        self.dropped_lines
    }

    /// Returns the count of completed [`ColdTelemetrySink::flush`] calls.
    #[inline]
    #[must_use]
    pub const fn flushed_count(&self) -> u64 {
        self.flushed_count
    }

    /// Snapshots all currently buffered NDJSON lines in chronological order.
    #[must_use]
    pub fn snapshot_lines(&self) -> Vec<String> {
        self.lines.iter().cloned().collect()
    }

    /// Clears all buffered lines and resets counters.
    pub fn clear(&mut self) {
        self.lines.clear();
        self.dropped_lines = 0;
        self.flushed_count = 0;
    }
}

impl Default for MemoryNdjsonTelemetrySink {
    fn default() -> Self {
        Self::new(DEFAULT_MEMORY_TELEMETRY_SINK_CAP)
    }
}

impl ColdTelemetrySink for MemoryNdjsonTelemetrySink {
    fn check_capacity(&self, line_bytes: usize) -> Result<(), KitError> {
        if line_bytes == 0 {
            return Err(KitError::Io(std::io::ErrorKind::InvalidInput));
        }
        Ok(())
    }

    fn emit_ndjson_line(&mut self, line: &str) -> Result<(), KitError> {
        if line.is_empty() || line.bytes().any(|b| b < 0x20 || b == 0x7F) {
            return Err(KitError::Io(std::io::ErrorKind::InvalidInput));
        }
        if self.lines.len() >= self.max_lines {
            let _ = self.lines.pop_front();
            self.dropped_lines = self.dropped_lines.saturating_add(1);
        }
        self.lines.push_back(line.to_string());
        Ok(())
    }

    fn flush(&mut self) -> Result<(), KitError> {
        self.flushed_count = self.flushed_count.saturating_add(1);
        Ok(())
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MemoryNdjsonTelemetrySink>();
};
