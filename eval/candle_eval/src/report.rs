// name: eval/candle_eval/src/report.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Structured JSON report serialization helpers using `serde_json::Value` directly.

use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};

use crate::metrics::LatencySummary;
use crate::telemetry::VramSample;

/// Best-effort Git provenance metadata stamped automatically into `--json-out` reports.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GitProvenance {
    /// Full 40-char HEAD commit SHA, or `None` when `.git` / `git` is unavailable.
    pub commit: Option<String>,
    /// `Some(true)` if working tree has tracked/untracked changes, `Some(false)` if clean, or
    /// `None` when `.git` / `git` is unavailable.
    pub dirty: Option<bool>,
}

/// Detects [`GitProvenance`] from `dir` using `git rev-parse HEAD` and `git status --porcelain`
/// with zero external dependencies. Returns `commit: None, dirty: None` cleanly when `dir` is not
/// inside a Git work tree or `git` is absent.
#[must_use]
pub fn detect_git_provenance(dir: &Path) -> GitProvenance {
    let Ok(rev) = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(dir)
        .output()
    else {
        return GitProvenance::default();
    };
    if !rev.status.success() {
        return GitProvenance::default();
    }
    let sha = String::from_utf8_lossy(&rev.stdout).trim().to_string();
    let valid_sha = sha.len() == 40
        && sha
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if !valid_sha {
        return GitProvenance::default();
    }

    let dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(dir)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| !String::from_utf8_lossy(&o.stdout).trim().is_empty());

    GitProvenance {
        commit: Some(sha),
        dirty,
    }
}

/// Returns a copy of `report` with `"git_commit"` and `"git_dirty"` stamped onto the top-level
/// JSON object (preserving any caller-supplied fields already present).
#[must_use]
pub fn with_git_provenance(report: &Value, prov: &GitProvenance) -> Value {
    let mut stamped = report.clone();
    if let Some(obj) = stamped.as_object_mut() {
        obj.entry("git_commit".to_string()).or_insert_with(|| {
            prov.commit
                .as_deref()
                .map_or(Value::Null, |s| Value::String(s.to_string()))
        });
        obj.entry("git_dirty".to_string())
            .or_insert_with(|| prov.dirty.map_or(Value::Null, Value::Bool));
    }
    stamped
}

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

/// Writes `report` as pretty-printed LF-terminated UTF-8 JSON, automatically stamping best-effort
/// `"git_commit"` and `"git_dirty"` provenance and creating parent directories.
///
/// # Errors
/// Returns an error if serialization or file writing fails.
pub fn write_json_report(path: &Path, report: &Value) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let prov = std::env::current_dir()
        .map(|cwd| detect_git_provenance(&cwd))
        .unwrap_or_default();
    let stamped = with_git_provenance(report, &prov);
    let mut text = serde_json::to_string_pretty(&stamped)?;
    if !text.ends_with('\n') {
        text.push('\n');
    }
    fs::write(path, text.as_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn json_f64_maps_non_finite_to_null() {
        assert_eq!(json_f64(f64::NAN), Value::Null);
        assert_eq!(json_f64(f64::INFINITY), Value::Null);
        assert_eq!(json_f64(1.25), json!(1.25));
    }

    #[test]
    fn git_provenance_handles_missing_git_and_stamps_json_cleanly() {
        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!("lmnk_report_no_git_{uniq}"));
        fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let missing = detect_git_provenance(&tmp_dir);
        assert_eq!(missing.commit, None);
        assert_eq!(missing.dirty, None);

        let base = json!({"model": "demo"});
        let stamped_null = with_git_provenance(&base, &missing);
        assert_eq!(stamped_null["git_commit"], Value::Null);
        assert_eq!(stamped_null["git_dirty"], Value::Null);

        let fake_sha = "0123456789abcdef0123456789abcdef01234567".to_string();
        let populated = GitProvenance {
            commit: Some(fake_sha.clone()),
            dirty: Some(false),
        };
        let stamped_ok = with_git_provenance(&base, &populated);
        assert_eq!(stamped_ok["git_commit"], json!(fake_sha));
        assert_eq!(stamped_ok["git_dirty"], json!(false));

        // Verify live repo detection when running inside a git checkout.
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        if manifest_dir
            .parent()
            .and_then(Path::parent)
            .is_some_and(|root| root.join(".git").exists())
        {
            let live = detect_git_provenance(manifest_dir);
            assert!(
                live.commit.as_ref().is_some_and(|s| s.len() == 40),
                "expected 40-char git SHA, got: {live:?}"
            );
            assert!(live.dirty.is_some());
        }

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
