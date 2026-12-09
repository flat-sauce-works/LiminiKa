// name: eval/candle_eval/src/report.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Structured JSON report serialization helpers using `serde_json::Value` directly.

use std::fs;
use std::path::Path;

use serde_json::{Value, json};

use crate::metrics::LatencySummary;
use crate::telemetry::VramSample;

/// Converts a floating-point metric into a finite JSON number (or `null` when non-finite).
#[must_use]
pub fn json_f64(value: f64) -> Value {
    if value.is_finite() {
        json!(value)
    } else {
        Value::Null
    }
}

/// Converts a [`LatencySummary`] into a structured JSON object.
#[must_use]
pub fn latency_to_json(lat: LatencySummary) -> Value {
    json!({
        "mean_ms": json_f64(lat.mean_ms),
        "p50_ms": json_f64(lat.p50_ms),
        "p95_ms": json_f64(lat.p95_ms),
        "p99_ms": json_f64(lat.p99_ms),
    })
}

/// Converts a [`VramSample`] into a structured JSON object.
#[must_use]
pub fn vram_to_json(sample: VramSample) -> Value {
    json!({
        "pid": sample.pid,
        "pid_mib": sample.pid_mib,
        "pid_reported_na": sample.pid_reported_na,
        "gpu_used_median_mib": sample.gpu_used_median_mib,
        "gpu_used_min_mib": sample.gpu_used_min_mib,
        "gpu_used_max_mib": sample.gpu_used_max_mib,
        "gpu_total_mib": sample.gpu_total_mib,
        "load_q15": sample.load_q15,
    })
}

/// Writes `report` as pretty-printed LF-terminated UTF-8 JSON, creating parent directories.
///
/// # Errors
/// Returns an error if serialization or file writing fails.
pub fn write_json_report(path: &Path, report: &Value) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut text = serde_json::to_string_pretty(report)?;
    if !text.ends_with('\n') {
        text.push('\n');
    }
    fs::write(path, text.as_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_f64_maps_non_finite_to_null() {
        assert_eq!(json_f64(f64::NAN), Value::Null);
        assert_eq!(json_f64(f64::INFINITY), Value::Null);
        assert_eq!(json_f64(1.25), json!(1.25));
    }
}
