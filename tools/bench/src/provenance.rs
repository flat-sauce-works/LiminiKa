// name: tools/bench/src/provenance.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Static provenance, PII-zero JSON auditing, recursive `/props` sanitization, and pure-ASCII
//! `powercfg` GUID classification.
//!
//! Directly reuses existing Rust SSOTs (`liminika_codec::path_policy`, `liminika_kit::environment`,
//! `liminika_kit::NativeHostTelemetry`, and `HostResourceSample::device_mem_headroom_q7`).

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::path::Path;
use std::process::Command;

use liminika_codec::path_policy::{find_host_path_fragment, validate_path_segment};
use liminika_kit::{
    EnvironmentCliOverrides, EnvironmentError, EnvironmentSnapshot, HostPlatform,
    HostResourceSample, HostTelemetryPort, NativeHostTelemetry, ResolvedEnvironment,
    resolve_environment, resolve_environment_in_memory,
};

use crate::json::JsonValue;

/// Positive-Only permissive license allowlist (never list disallowed licenses).
pub const ALLOWED_PERMISSIVE_LICENSES: &[&str] = &[
    "mit",
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "unlicense",
    "0bsd",
    "cc0-1.0",
];

const IPV4_VERSION_EXEMPT_KEYS: &[&str] = &[
    "os_display",
    "os_version",
    "driver_version",
    "version_output_live",
    "build_info",
];

const WINDOWS_POWER_SCHEME_GUIDS: &[(&str, &str)] = &[
    ("381b4222-f694-41f0-9685-ff5bb260df2e", "balanced"),
    ("8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c", "high_performance"),
    ("a1841308-3541-4fab-bc81-f71556f20b4a", "power_saver"),
    (
        "e9a42b02-d5df-448d-aa00-03f14749eb61",
        "ultimate_performance",
    ),
];

const MAX_PROPS_NESTING_DEPTH: usize = 4;

/// Returns `true` if `text` contains NUL, ASCII/Unicode control, BiDi, or invisible BOM chars.
#[must_use]
pub fn has_disallowed_control_or_bidi(text: &str) -> bool {
    for ch in text.chars() {
        let cp = ch as u32;
        if cp < 0x20 || cp == 0x7F || (0x80..=0x9F).contains(&cp) || ch.is_control() {
            return true;
        }
        if matches!(
            cp,
            0x202A..=0x202E | 0x2066..=0x2069 | 0x200B..=0x200F | 0x061C | 0xFEFF
        ) {
            return true;
        }
    }
    false
}

fn is_win_namespace_path(text: &str) -> bool {
    let b = text.as_bytes();
    let n = b.len();
    for i in 0..n {
        if b[i] == b'\\' && i + 1 < n && b[i + 1] == b'\\' {
            let mut j = i + 2;
            while j < n && b[j] == b'\\' {
                j += 1;
            }
            if j + 1 < n && matches!(b[j], b'?' | b'.') && matches!(b[j + 1], b'\\' | b'/') {
                return true;
            }
        }
        if b[i] == b'/'
            && i + 3 < n
            && b[i + 1] == b'/'
            && matches!(b[i + 2], b'?' | b'.')
            && matches!(b[i + 3], b'\\' | b'/')
        {
            return true;
        }
    }
    false
}

fn has_win_drive_relative(text: &str) -> bool {
    let b = text.as_bytes();
    let n = b.len();
    for i in 0..n.saturating_sub(2) {
        if b[i].is_ascii_alphabetic() && b[i + 1] == b':' {
            let left_ok = i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
            let next = b[i + 2];
            if !left_ok
                || next.is_ascii_whitespace()
                || matches!(
                    next,
                    b':' | b'/' | b'\\' | b'"' | b'\'' | b')' | b',' | b';'
                )
            {
                continue;
            }
            let start = i + 2;
            let mut end = start;
            while end < n
                && !b[end].is_ascii_whitespace()
                && !matches!(b[end], b'"' | b'\'' | b')' | b']' | b'}' | b',' | b';')
            {
                end += 1;
            }
            let tok = &b[start..end];
            let starts_dot = tok.first() == Some(&b'.');
            let has_sep = tok.iter().any(|&c| c == b'\\' || c == b'/');
            let has_alpha_ext = tok
                .windows(2)
                .enumerate()
                .any(|(idx, w)| idx > 0 && w[0] == b'.' && w[1].is_ascii_alphabetic());
            if starts_dot || has_sep || has_alpha_ext {
                return true;
            }
        }
    }
    false
}

fn has_win_root_relative(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let b = lower.as_bytes();
    let n = b.len();
    for i in 0..n {
        if b[i] != b'\\' {
            continue;
        }
        let mut j = i;
        while j < n && b[j] == b'\\' {
            j += 1;
        }
        for target in ["users", "windows", "program files", "programdata"] {
            if lower[j..].starts_with(target) {
                let after = j + target.len();
                if after < n && matches!(b[after], b'\\' | b'/') {
                    return true;
                }
            }
        }
    }
    false
}

fn has_standalone_unix_home(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let b = lower.as_bytes();
    let n = b.len();
    for i in 0..n {
        if b[i] != b'/' {
            continue;
        }
        let left_ok = i == 0
            || matches!(
                b[i - 1],
                b' ' | b'\t' | b'\n' | b'\r' | b'"' | b'\'' | b'(' | b'='
            );
        if !left_ok {
            continue;
        }
        for dir in ["home", "users", "root"] {
            if lower[i + 1..].starts_with(dir) {
                let after = i + 1 + dir.len();
                let right_ok = after == n
                    || matches!(
                        b[after],
                        b'/' | b' ' | b'\t' | b'\n' | b'\r' | b'"' | b'\'' | b')'
                    );
                if right_ok {
                    return true;
                }
            }
        }
    }
    false
}

fn has_unc_network_path(text: &str) -> bool {
    let b = text.as_bytes();
    let n = b.len();
    for i in 0..n.saturating_sub(3) {
        let is_bs = b[i] == b'\\' && b[i + 1] == b'\\';
        let is_fs = b[i] == b'/' && b[i + 1] == b'/' && (i == 0 || b[i - 1] != b':');
        if !is_bs && !is_fs {
            continue;
        }
        let mut j = i + 2;
        if is_bs {
            while j < n && b[j] == b'\\' {
                j += 1;
            }
        }
        let host_start = j;
        while j < n
            && (b[j].is_ascii_alphanumeric() || matches!(b[j], b'_' | b'.' | b'-' | b'[' | b':'))
        {
            j += 1;
        }
        if j > host_start && j < n && matches!(b[j], b'\\' | b'/') {
            return true;
        }
    }
    false
}

fn has_tilde_home(text: &str) -> bool {
    let b = text.as_bytes();
    let n = b.len();
    for i in 0..n {
        if b[i] != b'~' {
            continue;
        }
        let left_ok = i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
        if !left_ok {
            continue;
        }
        let mut j = i + 1;
        let limit = n.min(i + 1 + 32);
        while j < limit && (b[j].is_ascii_alphanumeric() || matches!(b[j], b'.' | b'_' | b'-')) {
            j += 1;
        }
        if j < n && matches!(b[j], b'/' | b'\\') {
            return true;
        }
    }
    false
}

fn has_file_uri(text: &str) -> bool {
    let b = text.as_bytes();
    for i in 0..b.len().saturating_sub(5) {
        let left_ok = i == 0 || !b[i - 1].is_ascii_alphanumeric();
        if left_ok && b[i..i + 5].eq_ignore_ascii_case(b"file:") && matches!(b[i + 5], b'/' | b'\\')
        {
            return true;
        }
    }
    false
}

/// Detects host filesystem path, UNC, verbatim, drive-relative, tilde-home, or `file://`
/// fragments OS-agnostically, delegating first to `liminika_codec::path_policy::find_host_path_fragment`.
#[must_use]
pub fn find_host_path_violation(text: &str) -> Option<&'static str> {
    if is_win_namespace_path(text) {
        return Some("contains Windows verbatim or device namespace path");
    }
    if let Some(frag) = find_host_path_fragment(text) {
        return Some(match frag {
            "<drive>:/" => "contains Windows absolute drive path",
            "<unc>://" => "contains UNC network path",
            "file://" => "contains file:// URI",
            "~/" | "~<user>/" => "contains tilde user home path",
            "\\windows\\" | "\\users\\" | "\\program files" | "\\programdata\\" => {
                "contains Windows root-relative host path"
            }
            "\\\\?\\" | "\\\\.\\" | "//?/" | "//./" => {
                "contains Windows verbatim or device namespace path"
            }
            _ => "contains host filesystem path",
        });
    }
    if has_unc_network_path(text) {
        return Some("contains UNC network path");
    }
    if has_win_root_relative(text) {
        return Some("contains Windows root-relative host path");
    }
    if has_standalone_unix_home(text) {
        return Some("contains Unix user home path");
    }
    if has_tilde_home(text) {
        return Some("contains tilde user home path");
    }
    if has_file_uri(text) {
        return Some("contains file:// URI");
    }
    if has_win_drive_relative(text) {
        return Some("contains Windows drive-relative path");
    }
    None
}

fn has_uri_scheme(raw: &str) -> bool {
    let b = raw.as_bytes();
    if b.is_empty() || !b[0].is_ascii_alphabetic() {
        return false;
    }
    let mut i = 1usize;
    while i < b.len() && (b[i].is_ascii_alphanumeric() || matches!(b[i], b'+' | b'.' | b'-')) {
        i += 1;
    }
    raw.get(i..i + 3) == Some("://")
}

fn is_safe_leaf_segment(seg: &str) -> bool {
    validate_path_segment(seg).is_ok() && find_host_path_violation(seg).is_none()
}

fn extract_unc_leaf(rest: &str) -> Option<String> {
    if rest.is_empty() || rest.starts_with('\\') || rest.starts_with('/') {
        return None;
    }
    let raw_parts: Vec<&str> = rest.split(['\\', '/']).collect();
    if raw_parts.len() < 3 || raw_parts[0].is_empty() || raw_parts[1].is_empty() {
        return None;
    }
    if raw_parts.contains(&"..") {
        return None;
    }
    let leaf = raw_parts[2..].iter().copied().rfind(|p| !p.is_empty())?;
    is_safe_leaf_segment(leaf).then(|| leaf.to_string())
}

/// Pure, OS-independent file basename extractor (zero `std::path::Path` syntax assumptions).
///
/// Reuses `liminika_codec::path_policy::validate_path_segment` for reserved device names,
/// forbidden characters, trailing dots/spaces, and control/BiDi rejection.
#[must_use]
pub fn extract_safe_basename(raw_path: &str) -> Option<String> {
    if raw_path.trim().is_empty() || has_disallowed_control_or_bidi(raw_path) {
        return None;
    }
    if raw_path.ends_with('/') || raw_path.ends_with('\\') {
        return None;
    }
    if has_uri_scheme(raw_path) {
        return None;
    }
    if raw_path.starts_with("\\/") || raw_path.starts_with("/\\") {
        return None;
    }
    // 1-2. Win32 device (`\\.\`, `//./`) and verbatim (`\\?\`, `//?/`) namespaces, incl. mixed.
    let raw_b = raw_path.as_bytes();
    if raw_b.len() >= 4
        && ((raw_b[0] == b'\\' && raw_b[1] == b'\\') || (raw_b[0] == b'/' && raw_b[1] == b'/'))
        && matches!(raw_b[2], b'?' | b'.')
        && matches!(raw_b[3], b'\\' | b'/')
    {
        if raw_b[2] == b'.' {
            return None;
        }
        let is_bs = raw_path.starts_with("\\\\?\\");
        let is_fs = raw_path.starts_with("//?/");
        if !is_bs && !is_fs {
            return None;
        }
        let rem = &raw_path[4..];
        let rb = rem.as_bytes();
        if rb.len() >= 4 && rb[..3].eq_ignore_ascii_case(b"unc") && matches!(rb[3], b'\\' | b'/') {
            return extract_unc_leaf(&rem[4..]);
        }
        let expected_sep = if is_bs { b'\\' } else { b'/' };
        if rb.len() >= 4 && rb[0].is_ascii_alphabetic() && rb[1] == b':' && rb[2] == expected_sep {
            let segs: Vec<&str> = rem[3..]
                .split(['\\', '/'])
                .filter(|p| !p.is_empty() && *p != ".")
                .collect();
            if segs.is_empty() || segs.contains(&"..") {
                return None;
            }
            if segs.len() == 2 && segs[0].eq_ignore_ascii_case("users") {
                return None;
            }
            let leaf = *segs.last()?;
            return is_safe_leaf_segment(leaf).then(|| leaf.to_string());
        }
        return None;
    }
    // 3. UNC paths (`\\server\share\file`, `//server/share/file`).
    if raw_path.starts_with("\\\\") || raw_path.starts_with("//") {
        return extract_unc_leaf(&raw_path[2..]);
    }
    // 4. Windows drive absolute (`C:\...`, `C:/...`) and drive-relative (`C:file`).
    let rb = raw_path.as_bytes();
    if rb.len() >= 2 && rb[0].is_ascii_alphabetic() && rb[1] == b':' {
        let after = &raw_path[2..];
        let body = after.trim_start_matches(['\\', '/']);
        if body.is_empty() {
            return None;
        }
        let segs: Vec<&str> = body
            .split(['\\', '/'])
            .filter(|p| !p.is_empty() && *p != ".")
            .collect();
        if segs.is_empty() || segs.contains(&"..") {
            return None;
        }
        if segs.len() == 2 && segs[0].eq_ignore_ascii_case("users") {
            return None;
        }
        let leaf = *segs.last()?;
        return is_safe_leaf_segment(leaf).then(|| leaf.to_string());
    }
    // 5. POSIX absolute, Windows root-relative, or cross-OS relative path.
    let is_rooted = raw_path.starts_with('/') || raw_path.starts_with('\\');
    let segs: Vec<&str> = raw_path
        .split(['\\', '/'])
        .filter(|p| !p.is_empty() && *p != ".")
        .collect();
    if segs.is_empty() || segs.contains(&"..") {
        return None;
    }
    if is_rooted {
        if segs.len() == 1 && segs[0].eq_ignore_ascii_case("root") {
            return None;
        }
        if segs.len() == 2
            && (segs[0].eq_ignore_ascii_case("home") || segs[0].eq_ignore_ascii_case("users"))
        {
            return None;
        }
    } else if segs.len() == 1 && segs[0].starts_with('~') {
        return None;
    }
    let leaf = *segs.last()?;
    is_safe_leaf_segment(leaf).then(|| leaf.to_string())
}

/// Validates a POSIX-relative pack locator OS-agnostically and returns its safe segments.
///
/// # Errors
/// Returns a descriptive error string on empty, absolute, backslash, drive, or unsafe segments.
pub fn validate_safe_relative_pack_path(rel_path: &str) -> Result<Vec<String>, String> {
    if rel_path.is_empty() {
        return Err("pack path must be a non-empty string".to_string());
    }
    if has_disallowed_control_or_bidi(rel_path) {
        return Err("pack path contains disallowed control or BiDi character".to_string());
    }
    if rel_path.contains('\\') {
        return Err(format!(
            "pack path must use forward slashes only: {rel_path}"
        ));
    }
    if rel_path.starts_with('/') || rel_path.ends_with('/') {
        return Err(format!(
            "pack path must be relative without leading/trailing slash: {rel_path}"
        ));
    }
    let rb = rel_path.as_bytes();
    if rb.len() >= 2 && rb[0].is_ascii_alphabetic() && rb[1] == b':' {
        return Err(format!(
            "pack path must not contain a drive prefix: {rel_path}"
        ));
    }
    let mut segs = Vec::new();
    for seg in rel_path.split('/') {
        if !is_safe_leaf_segment(seg) {
            return Err(format!("pack path contains unsafe segment: {rel_path}"));
        }
        segs.push(seg.to_string());
    }
    Ok(segs)
}

/// Returns `true` strictly when `raw_license` matches the Positive-Only permissive allowlist
/// (supports `OR`/`AND` SPDX conjunctions).
#[must_use]
pub fn is_permissive_license(raw_license: &str) -> bool {
    let cleaned = raw_license.trim().to_ascii_lowercase();
    if cleaned.is_empty() {
        return false;
    }
    let mut parts = Vec::new();
    let mut cur = String::new();
    for tok in cleaned.split_whitespace() {
        if tok == "or" || tok == "and" {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                parts.push(trimmed.to_string());
            }
            cur.clear();
        } else {
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(tok);
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        parts.push(tail.to_string());
    }
    !parts.is_empty()
        && parts
            .iter()
            .all(|p| ALLOWED_PERMISSIVE_LICENSES.contains(&p.as_str()))
}

fn find_first_ascii_uuid(bytes: &[u8]) -> Option<String> {
    // Pure-ASCII filter skips non-ASCII bytes and matches ASCII-alphanumeric-bounded UUIDs.
    let ascii: Vec<u8> = bytes.iter().copied().filter(|&b| b < 0x80).collect();
    let n = ascii.len();
    if n < 36 {
        return None;
    }
    for i in 0..=n - 36 {
        let left_ok = i == 0 || !ascii[i - 1].is_ascii_alphanumeric();
        let right_ok = i + 36 == n || !ascii[i + 36].is_ascii_alphanumeric();
        if !left_ok || !right_ok {
            continue;
        }
        let s = &ascii[i..i + 36];
        if s[8] == b'-' && s[13] == b'-' && s[18] == b'-' && s[23] == b'-' {
            let hex_ok = s
                .iter()
                .enumerate()
                .all(|(idx, &b)| matches!(idx, 8 | 13 | 18 | 23) || b.is_ascii_hexdigit());
            if hex_ok {
                let mut out = String::with_capacity(36);
                for &b in s {
                    out.push((b as char).to_ascii_lowercase());
                }
                return Some(out);
            }
        }
    }
    None
}

/// Classifies raw `powercfg /getactivescheme` stdout bytes strictly from pure ASCII UUID matching
/// into closed-set constant labels (`balanced`, `high_performance`, `power_saver`,
/// `ultimate_performance`, `custom`, `unknown`), never decoding localized display names.
#[must_use]
pub fn classify_powercfg_stdout_ascii(raw_stdout: &[u8]) -> &'static str {
    let Some(uuid) = find_first_ascii_uuid(raw_stdout) else {
        return "unknown";
    };
    for &(guid, label) in WINDOWS_POWER_SCHEME_GUIDS {
        if uuid == guid {
            return label;
        }
    }
    "custom"
}

/// Probes the active host power plan cleanly across OSes.
///
/// On Windows, executes fixed-path `%SystemRoot%\System32\powercfg.exe /getactivescheme` (CWE-426
/// safe, `env_clear` + `SystemRoot`/`WINDIR`) and classifies strictly via pure-ASCII GUIDs. On
/// non-Windows platforms, returns `"not_applicable"`.
#[must_use]
pub fn probe_power_plan() -> &'static str {
    #[cfg(not(windows))]
    {
        "not_applicable"
    }
    #[cfg(windows)]
    {
        let sys_root = env::var("SystemRoot")
            .or_else(|_| env::var("WINDIR"))
            .unwrap_or_else(|_| r"C:\Windows".to_string());
        if has_disallowed_control_or_bidi(&sys_root) {
            return "unknown";
        }
        let exe = std::path::PathBuf::from(&sys_root)
            .join("System32")
            .join("powercfg.exe");
        if !exe.is_file() {
            return "unknown";
        }
        let mut cmd = Command::new(&exe);
        cmd.arg("/getactivescheme")
            .env_clear()
            .env("SystemRoot", &sys_root);
        if let Ok(windir) = env::var("WINDIR")
            && !has_disallowed_control_or_bidi(&windir)
        {
            cmd.env("WINDIR", windir);
        }
        match cmd.output() {
            Ok(out) if out.status.success() => classify_powercfg_stdout_ascii(&out.stdout),
            _ => "unknown",
        }
    }
}

/// Git repository provenance snapshot (`commit`, `branch`, `dirty`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitProvenance {
    /// Full 40-char HEAD SHA or `"unknown"`.
    pub git_commit: String,
    /// Current branch name, `"detached"`, or `"unknown"`.
    pub git_branch: String,
    /// True when `git status --porcelain` is non-empty or probing failed.
    pub git_dirty: bool,
}

impl GitProvenance {
    /// Serializes provenance into JSON primitives matching `probe_git_provenance`.
    #[must_use]
    pub fn to_json(&self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert(
            "git_commit".to_string(),
            JsonValue::Str(self.git_commit.clone()),
        );
        obj.insert(
            "git_branch".to_string(),
            JsonValue::Str(self.git_branch.clone()),
        );
        obj.insert("git_dirty".to_string(), JsonValue::Bool(self.git_dirty));
        JsonValue::Object(obj)
    }
}

/// Captures Git HEAD commit SHA, branch name, and clean/dirty status for `repo_root`.
#[must_use]
pub fn probe_git_provenance(repo_root: &Path) -> GitProvenance {
    let run_git = |args: &[&str]| -> Option<String> {
        let out = Command::new("git")
            .args(args)
            .current_dir(repo_root)
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    let git_commit = run_git(&["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".to_string());
    let git_branch = match run_git(&["branch", "--show-current"]) {
        Some(b) if b.is_empty() => "detached".to_string(),
        Some(b) => b,
        None => "unknown".to_string(),
    };
    let git_dirty = match run_git(&["status", "--porcelain"]) {
        Some(st) => !st.is_empty(),
        None => true,
    };
    GitProvenance {
        git_commit,
        git_branch,
        git_dirty,
    }
}

/// Samples live physical host telemetry directly through `liminika_kit::NativeHostTelemetry` and
/// projects optional device-memory headroom via `HostResourceSample::device_mem_headroom_q7`.
#[must_use]
pub fn probe_host_telemetry_via_kit() -> JsonValue {
    let sample = NativeHostTelemetry::new().sample_host_resources();
    host_resource_sample_to_json(&sample)
}

/// Serializes a [`HostResourceSample`] into PII-free JSON primitives using `liminika-kit` SSOTs.
#[must_use]
pub fn host_resource_sample_to_json(sample: &HostResourceSample) -> JsonValue {
    let mut obj = BTreeMap::new();
    let ram_total = sample
        .host_memory
        .total_mib
        .map(|v| JsonValue::Int(v as i64));
    let ram_avail = sample
        .host_memory
        .available_mib
        .map(|v| JsonValue::Int(v as i64));
    let ram_used = sample
        .host_memory
        .used_mib()
        .map(|v| JsonValue::Int(v as i64));
    let dev_total = sample
        .device_memory
        .total_mib
        .map(|v| JsonValue::Int(v as i64));
    let dev_free = sample
        .device_memory
        .free_mib
        .map(|v| JsonValue::Int(v as i64));
    let dev_used = sample
        .device_memory
        .used_mib()
        .map(|v| JsonValue::Int(v as i64));
    let headroom_q7 = sample
        .device_mem_headroom_q7()
        .map(|v| JsonValue::Int(i64::from(v)));
    obj.insert(
        "ram_total_mib".to_string(),
        ram_total.unwrap_or(JsonValue::Null),
    );
    obj.insert(
        "ram_used_mib".to_string(),
        ram_used.unwrap_or(JsonValue::Null),
    );
    obj.insert(
        "ram_avail_mib".to_string(),
        ram_avail.unwrap_or(JsonValue::Null),
    );
    obj.insert(
        "device_mem_total_mib".to_string(),
        dev_total.unwrap_or(JsonValue::Null),
    );
    obj.insert(
        "device_mem_used_mib".to_string(),
        dev_used.unwrap_or(JsonValue::Null),
    );
    obj.insert(
        "device_mem_free_mib".to_string(),
        dev_free.unwrap_or(JsonValue::Null),
    );
    obj.insert(
        "host_headroom_q7".to_string(),
        headroom_q7.unwrap_or(JsonValue::Null),
    );
    JsonValue::Object(obj)
}

fn collect_live_env_snapshot() -> EnvironmentSnapshot {
    let mut snap = EnvironmentSnapshot::empty(HostPlatform::current());
    for (raw_k, raw_v) in env::vars_os() {
        let Some(k) = raw_k.to_str() else {
            continue;
        };
        if k.as_bytes()
            .get(..5)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"LMNK_"))
        {
            match raw_v.into_string() {
                Ok(v) => snap.lmnk_vars.push((k.to_string(), v)),
                Err(_) => snap.has_invalid_utf8_lmnk_var = true,
            }
        }
    }
    snap.os_local_app_data = env::var("LOCALAPPDATA").ok();
    snap.os_home = env::var("HOME").ok();
    snap.os_xdg_config_home = env::var("XDG_CONFIG_HOME").ok();
    snap.os_xdg_data_home = env::var("XDG_DATA_HOME").ok();
    snap.os_xdg_state_home = env::var("XDG_STATE_HOME").ok();
    snap
}

/// Resolves the live `LMNK_*` / `lmnk.conf` inference environment directly via `liminika-kit`.
///
/// # Errors
/// Propagates [`EnvironmentError`] from `liminika_kit::resolve_environment`.
pub fn resolve_env_for_bench(
    overrides: &EnvironmentCliOverrides,
) -> Result<ResolvedEnvironment, EnvironmentError> {
    let snap = collect_live_env_snapshot();
    resolve_environment(&snap, overrides)
}

/// Resolves an in-memory `LMNK_*` environment snapshot directly via `liminika-kit` (for offline
/// deterministic testing with zero host environment leakage).
///
/// # Errors
/// Propagates [`EnvironmentError`] from `liminika_kit::resolve_environment_in_memory`.
pub fn resolve_env_in_memory_for_bench(
    snapshot: &EnvironmentSnapshot,
    overrides: &EnvironmentCliOverrides,
    config_bytes: Option<&[u8]>,
) -> Result<ResolvedEnvironment, EnvironmentError> {
    resolve_environment_in_memory(snapshot, overrides, config_bytes)
}

fn sanitize_props_value(value: &JsonValue, depth: usize) -> Option<JsonValue> {
    if depth > MAX_PROPS_NESTING_DEPTH {
        return None;
    }
    match value {
        JsonValue::Null | JsonValue::Bool(_) | JsonValue::Int(_) | JsonValue::UInt(_) => {
            Some(value.clone())
        }
        JsonValue::Float(f) => f.is_finite().then_some(JsonValue::Float(*f)),
        JsonValue::Str(s) => {
            if has_disallowed_control_or_bidi(s) || find_host_path_violation(s).is_some() {
                None
            } else {
                Some(JsonValue::Str(s.clone()))
            }
        }
        JsonValue::Object(map) => {
            let mut cleaned = BTreeMap::new();
            for (k, v) in map {
                if has_disallowed_control_or_bidi(k) || find_host_path_violation(k).is_some() {
                    continue;
                }
                if let Some(sv) = sanitize_props_value(v, depth + 1) {
                    cleaned.insert(k.clone(), sv);
                }
            }
            Some(JsonValue::Object(cleaned))
        }
        JsonValue::Array(items) => {
            let cleaned: Vec<JsonValue> = items
                .iter()
                .filter_map(|item| sanitize_props_value(item, depth + 1))
                .collect();
            Some(JsonValue::Array(cleaned))
        }
    }
}

/// Extracts strictly Positive-Only technical entries from `llama-server /props` OS-agnostically.
#[must_use]
pub fn sanitize_server_props(raw_props: &JsonValue) -> JsonValue {
    let Some(map) = raw_props.as_object() else {
        return JsonValue::Object(BTreeMap::new());
    };
    let mut out = BTreeMap::new();

    if let Some(v @ (JsonValue::Int(_) | JsonValue::UInt(_))) = map.get("total_slots") {
        out.insert("total_slots".to_string(), v.clone());
    }

    if let Some(JsonValue::Str(raw_alias)) = map.get("model_alias")
        && !has_disallowed_control_or_bidi(raw_alias)
    {
        if find_host_path_violation(raw_alias).is_some()
            || raw_alias.contains('/')
            || raw_alias.contains('\\')
        {
            if let Some(safe_alias) = extract_safe_basename(raw_alias) {
                out.insert("model_alias".to_string(), JsonValue::Str(safe_alias));
            }
        } else if !raw_alias.trim().is_empty() {
            out.insert("model_alias".to_string(), JsonValue::Str(raw_alias.clone()));
        }
    }

    if let Some(JsonValue::Str(raw_build)) = map.get("build_info")
        && !raw_build.trim().is_empty()
        && !has_disallowed_control_or_bidi(raw_build)
        && find_host_path_violation(raw_build).is_none()
    {
        out.insert("build_info".to_string(), JsonValue::Str(raw_build.clone()));
    }

    for nested_key in ["modalities", "chat_template_caps"] {
        if let Some(val) = map.get(nested_key)
            && let Some(cleaned) = sanitize_props_value(val, 0)
        {
            out.insert(nested_key.to_string(), cleaned);
        }
    }

    if let Some(JsonValue::Str(raw_model_path)) = map.get("model_path")
        && let Some(safe_name) = extract_safe_basename(raw_model_path)
    {
        out.insert("model_filename".to_string(), JsonValue::Str(safe_name));
    }

    if let Some(dgs) = map
        .get("default_generation_settings")
        .and_then(JsonValue::as_object)
    {
        let clean_ctx = match dgs.get("n_ctx") {
            Some(v @ (JsonValue::Int(_) | JsonValue::UInt(_))) => v.clone(),
            _ => JsonValue::Null,
        };
        let mut clean_params = BTreeMap::new();
        if let Some(raw_params) = dgs.get("params").and_then(JsonValue::as_object) {
            for k in ["n_predict", "seed"] {
                let val = match raw_params.get(k) {
                    Some(v @ (JsonValue::Int(_) | JsonValue::UInt(_))) => v.clone(),
                    _ => JsonValue::Null,
                };
                clean_params.insert(k.to_string(), val);
            }
            let temp = match raw_params.get("temperature") {
                Some(v @ (JsonValue::Int(_) | JsonValue::UInt(_))) => v.clone(),
                Some(JsonValue::Float(f)) if f.is_finite() => JsonValue::Float(*f),
                _ => JsonValue::Null,
            };
            clean_params.insert("temperature".to_string(), temp);
        }
        let mut dgs_out = BTreeMap::new();
        dgs_out.insert("n_ctx".to_string(), clean_ctx);
        dgs_out.insert("params".to_string(), JsonValue::Object(clean_params));
        out.insert(
            "default_generation_settings".to_string(),
            JsonValue::Object(dgs_out),
        );
    }

    JsonValue::Object(out)
}

fn find_non_loopback_ipv4s(text: &str) -> Vec<String> {
    let b = text.as_bytes();
    let n = b.len();
    let mut found = Vec::new();
    let mut i = 0usize;
    while i < n {
        if b[i].is_ascii_digit() && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) {
            let start = i;
            let mut pos = i;
            let mut octets = [0u16; 4];
            let mut ok = true;
            for (oi, slot) in octets.iter_mut().enumerate() {
                let d_start = pos;
                while pos < n && b[pos].is_ascii_digit() && pos - d_start < 4 {
                    pos += 1;
                }
                let d_len = pos - d_start;
                if d_len == 0 || d_len > 3 {
                    ok = false;
                    break;
                }
                let val = text[d_start..pos].parse::<u16>().unwrap_or(999);
                if val > 255 {
                    ok = false;
                    break;
                }
                *slot = val;
                if oi < 3 {
                    if pos < n && b[pos] == b'.' {
                        pos += 1;
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && (pos == n || !b[pos].is_ascii_alphanumeric()) {
                let ip = &text[start..pos];
                if ip != "127.0.0.1" {
                    found.push(ip.to_string());
                }
                i = pos;
                continue;
            }
        }
        i += 1;
    }
    found
}

fn contains_ascii_alnum_bounded_ci(text: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let text_orig: Vec<char> = text.chars().collect();
    let text_low: Vec<char> = text_orig
        .iter()
        .map(|c| c.to_lowercase().next().unwrap_or(*c))
        .collect();
    let needle_low: Vec<char> = needle
        .chars()
        .map(|c| c.to_lowercase().next().unwrap_or(c))
        .collect();
    let m = needle_low.len();
    let n = text_low.len();
    if m == 0 || m > n {
        return false;
    }
    for i in 0..=n - m {
        if text_low[i..i + m] == needle_low[..] {
            let left_ok = i == 0 || !text_orig[i - 1].is_ascii_alphanumeric();
            let right_ok = i + m == n || !text_orig[i + m].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return true;
            }
        }
    }
    false
}

/// Collects host-specific sensitive tokens (`USERNAME`, `USER`, `LOGNAME`, `COMPUTERNAME`,
/// `USERDOMAIN`, `HOSTNAME`) with length `>= 3`.
#[must_use]
pub fn collect_host_sensitive_tokens() -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for key in [
        "USERNAME",
        "USER",
        "LOGNAME",
        "COMPUTERNAME",
        "USERDOMAIN",
        "HOSTNAME",
    ] {
        if let Ok(val) = env::var(key) {
            let trimmed = val.trim();
            if trimmed.chars().count() >= 3 && seen.insert(trimmed.to_ascii_lowercase()) {
                out.push(trimmed.to_string());
            }
        }
    }
    out
}

/// Recursively audits a JSON value tree for host paths, UUIDs, non-loopback IPv4 addresses, and
/// sensitive tokens using strictly caller-supplied tokens (100% host-env-independent).
#[must_use]
pub fn audit_pii_free_with_tokens(payload: &JsonValue, sensitive_tokens: &[String]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut unique = Vec::new();
    for tok in sensitive_tokens {
        if tok.chars().count() >= 3 && seen.insert(tok.to_ascii_lowercase()) {
            unique.push(tok.clone());
        }
    }
    let mut violations = Vec::new();
    scan_pii_node(payload, &unique, "$", "", &mut violations);
    violations
}

/// Recursively audits a JSON value tree against host environment tokens plus `extra_tokens`.
#[must_use]
pub fn audit_pii_free(payload: &JsonValue, extra_tokens: &[String]) -> Vec<String> {
    let mut tokens = collect_host_sensitive_tokens();
    tokens.extend(extra_tokens.iter().cloned());
    audit_pii_free_with_tokens(payload, &tokens)
}

fn scan_pii_str(
    text: &str,
    sensitive_tokens: &[String],
    path: &str,
    key_name: &str,
    violations: &mut Vec<String>,
) {
    if let Some(reason) = find_host_path_violation(text) {
        violations.push(format!("{path}: {reason}"));
    }
    if find_first_ascii_uuid(text.as_bytes()).is_some() {
        violations.push(format!("{path}: contains UUID literal"));
    }
    if !IPV4_VERSION_EXEMPT_KEYS.contains(&key_name) {
        for ip in find_non_loopback_ipv4s(text) {
            violations.push(format!("{path}: contains non-loopback IPv4 address `{ip}`"));
        }
    }
    for tok in sensitive_tokens {
        if contains_ascii_alnum_bounded_ci(text, tok) {
            violations.push(format!("{path}: contains host-specific sensitive token"));
        }
    }
}

fn scan_pii_node(
    node: &JsonValue,
    sensitive_tokens: &[String],
    path: &str,
    key_name: &str,
    violations: &mut Vec<String>,
) {
    match node {
        JsonValue::Object(map) => {
            for (k, v) in map {
                let before = violations.len();
                scan_pii_str(
                    k,
                    sensitive_tokens,
                    &format!("{path}.<key>"),
                    "<key>",
                    violations,
                );
                let child_path = if violations.len() > before {
                    format!("{path}.<redacted_key>")
                } else {
                    format!("{path}.{k}")
                };
                scan_pii_node(v, sensitive_tokens, &child_path, k, violations);
            }
        }
        JsonValue::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                scan_pii_node(
                    item,
                    sensitive_tokens,
                    &format!("{path}[{idx}]"),
                    key_name,
                    violations,
                );
            }
        }
        JsonValue::Str(s) => scan_pii_str(s, sensitive_tokens, path, key_name, violations),
        JsonValue::Null
        | JsonValue::Bool(_)
        | JsonValue::Int(_)
        | JsonValue::UInt(_)
        | JsonValue::Float(_) => {}
    }
}
