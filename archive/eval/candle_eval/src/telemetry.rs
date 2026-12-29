// name: archive/eval/candle_eval/src/telemetry.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Hardware device-memory, process RAM, disk footprint, and model-file fingerprint helpers
//! (`#![forbid(unsafe_code)]`).

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::process::Command;
use std::thread;
use std::time::Duration;

use liminika_liminal::Q15_UNIT;
use liminika_llm::{FNV1A64_OFFSET, fnv1a64_update};

/// Leading bytes hashed into deterministic model fingerprints (`64 KiB`).
pub const MODEL_HASH_HEAD_BYTES: usize = 65_536;
/// Trailing bytes hashed into deterministic model fingerprints (`4 KiB`).
pub const MODEL_HASH_TAIL_BYTES: usize = 4_096;

/// Combined per-PID and board-level accelerator device-memory measurement from `nvidia-smi`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceMemSample {
    /// Process ID queried against `--query-compute-apps`.
    pub pid: u32,
    /// Numeric per-PID device memory in MiB when supported by driver mode (TCC / Linux).
    pub pid_mib: Option<u64>,
    /// `true` when `--query-compute-apps` listed this PID with `[N/A]` (Windows WDDM behavior).
    pub pid_reported_na: bool,
    /// 3-sample median board-wide `memory.used` in MiB.
    pub gpu_used_median_mib: u64,
    /// Minimum board-wide `memory.used` across the 3 samples in MiB.
    pub gpu_used_min_mib: u64,
    /// Maximum board-wide `memory.used` across the 3 samples in MiB.
    pub gpu_used_max_mib: u64,
    /// Total accelerator device-memory capacity in MiB.
    pub gpu_total_mib: u64,
    /// Board-wide device-memory load normalized to `Q0.15`.
    pub load_q15: u16,
}

impl DeviceMemSample {
    /// Formats per-PID status concisely for reports.
    #[must_use]
    pub fn pid_summary(&self) -> String {
        match (self.pid_mib, self.pid_reported_na) {
            (Some(mib), _) => format!("{mib} MiB (pid={})", self.pid),
            (None, true) => format!("[N/A:WDDM] (pid={})", self.pid),
            (None, false) => format!("[unlisted] (pid={})", self.pid),
        }
    }
}

/// Queries a single instantaneous board-wide `(used_mib, total_mib)` reading via `nvidia-smi`.
#[must_use]
pub fn query_device_mem_mib() -> Option<(u64, u64)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let first = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()?
        .trim()
        .to_string();
    let mut parts = first.split(',');
    let used = parts.next()?.trim().parse::<u64>().ok()?;
    let total = parts.next()?.trim().parse::<u64>().ok()?;
    Some((used, total))
}

/// Queries instantaneous board-wide `(load_q15, used_mib, total_mib)` from `nvidia-smi`.
#[must_use]
pub fn device_mem_load_q15() -> (u16, u64, u64) {
    if let Some((used, total)) = query_device_mem_mib()
        && total > 0
    {
        let q15 = ((used * u64::from(Q15_UNIT)) / total).min(u64::from(Q15_UNIT)) as u16;
        return (q15, used, total);
    }
    (0, 0, 0)
}

/// Samples both per-PID compute memory and a 3-sample median of board-wide memory via `nvidia-smi`.
#[must_use]
pub fn sample_device_mem_metrics() -> DeviceMemSample {
    let pid = std::process::id();
    let (pid_mib, pid_reported_na) = query_pid_device_mem_mib(pid);
    let mut readings: Vec<(u64, u64)> = Vec::with_capacity(3);
    for idx in 0..3 {
        if let Some(pair) = query_device_mem_mib() {
            readings.push(pair);
        }
        if idx < 2 {
            thread::sleep(Duration::from_millis(35));
        }
    }
    if readings.is_empty() {
        return DeviceMemSample {
            pid,
            pid_mib,
            pid_reported_na,
            ..DeviceMemSample::default()
        };
    }
    let total = readings[0].1;
    let mut used_vals: Vec<u64> = readings.iter().map(|r| r.0).collect();
    used_vals.sort_unstable();
    let min_v = used_vals[0];
    let max_v = used_vals[used_vals.len() - 1];
    let med_v = used_vals[used_vals.len() / 2];
    let load_q15 = (med_v * u64::from(Q15_UNIT))
        .checked_div(total)
        .map_or(0, |q| q.min(u64::from(Q15_UNIT)) as u16);
    DeviceMemSample {
        pid,
        pid_mib,
        pid_reported_na,
        gpu_used_median_mib: med_v,
        gpu_used_min_mib: min_v,
        gpu_used_max_mib: max_v,
        gpu_total_mib: total,
        load_q15,
    }
}

fn query_pid_device_mem_mib(target_pid: u32) -> (Option<u64>, bool) {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return (None, false);
    };
    if !out.status.success() {
        return (None, false);
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut saw_na = false;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split(',');
        let Some(pid_str) = parts.next().map(str::trim) else {
            continue;
        };
        let Ok(pid) = pid_str.parse::<u32>() else {
            continue;
        };
        if pid != target_pid {
            continue;
        }
        let mem_str = parts.next().map(str::trim).unwrap_or("");
        if let Ok(mib) = mem_str.parse::<u64>() {
            return (Some(mib), false);
        }
        if mem_str.contains("N/A") {
            saw_na = true;
        }
    }
    (None, saw_na)
}

/// Queries GPU name, NVIDIA driver version, and total memory from `nvidia-smi`.
#[must_use]
pub fn query_gpu_info() -> String {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ])
        .output()
    else {
        return "unknown GPU".to_string();
    };
    if !out.status.success() {
        return "unknown GPU".to_string();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown GPU".to_string())
}

/// Queries current process resident system RAM (WorkingSet / VmRSS) in MiB without `unsafe`.
///
/// Intended strictly for low-frequency summary checkpoints (never on decode hot paths).
#[must_use]
pub fn query_process_rss_mib() -> Option<f64> {
    #[cfg(target_os = "windows")]
    {
        let pid = std::process::id();
        let cmd = format!("(Get-Process -Id {pid}).WorkingSet64");
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command", &cmd])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let bytes = String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse::<u64>()
            .ok()?;
        Some(bytes as f64 / (1024.0 * 1024.0))
    }
    #[cfg(target_os = "linux")]
    {
        let status = fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                return Some(kib as f64 / 1024.0);
            }
        }
        None
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        None
    }
}

/// Recursively sums `(file_count, total_bytes)` for files matching `ext` (without leading dot).
#[must_use]
pub fn dir_total_bytes_with_ext(root: &Path, ext: &str) -> (usize, u64) {
    if !root.exists() {
        return (0, 0);
    }
    let mut count = 0usize;
    let mut total = 0u64;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(ext))
                && let Ok(meta) = entry.metadata()
            {
                count += 1;
                total += meta.len();
            }
        }
    }
    (count, total)
}

/// Computes a fast deterministic 64-bit file fingerprint (byte length + first 64 KiB + last 4 KiB).
///
/// # Errors
/// Returns an error if the file cannot be opened or read.
pub fn compute_single_file_hash(path: &Path) -> Result<u64, Box<dyn std::error::Error>> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut h = fnv1a64_update(FNV1A64_OFFSET, &len.to_le_bytes());
    let head_len = (len as usize).min(MODEL_HASH_HEAD_BYTES);
    let mut head = vec![0u8; head_len];
    file.read_exact(&mut head)?;
    h = fnv1a64_update(h, &head);
    if len > MODEL_HASH_HEAD_BYTES as u64 {
        let tail_len = (len as usize).min(MODEL_HASH_TAIL_BYTES);
        file.seek(SeekFrom::End(-(tail_len as i64)))?;
        let mut tail = vec![0u8; tail_len];
        file.read_exact(&mut tail)?;
        h = fnv1a64_update(h, &tail);
    }
    Ok(h)
}

/// Computes a deterministic 64-bit fingerprint across the `Ministral-3-3B` directory files.
///
/// # Errors
/// Returns an error if any required shard or config file cannot be read.
pub fn compute_ministral_dir_hash(model_dir: &Path) -> Result<u64, Box<dyn std::error::Error>> {
    let mut h = FNV1A64_OFFSET;
    for name in [
        "config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ] {
        let mut file = File::open(model_dir.join(name))?;
        let len = file.metadata()?.len();
        h = fnv1a64_update(h, name.as_bytes());
        h = fnv1a64_update(h, &len.to_le_bytes());
        let head_len = (len as usize).min(MODEL_HASH_HEAD_BYTES);
        let mut head = vec![0u8; head_len];
        file.read_exact(&mut head)?;
        h = fnv1a64_update(h, &head);
        if len > MODEL_HASH_HEAD_BYTES as u64 {
            let tail_len = (len as usize).min(MODEL_HASH_TAIL_BYTES);
            file.seek(SeekFrom::End(-(tail_len as i64)))?;
            let mut tail = vec![0u8; tail_len];
            file.read_exact(&mut tail)?;
            h = fnv1a64_update(h, &tail);
        }
    }
    Ok(h)
}
