// name: apps/liminika/kit/src/environment_parse.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `HostPlatform`-driven host path validation, CLI path absolutization, secret-key pattern
//! rejection, `lmnk.conf` (`format_version = 1`) parsing, and 3-OS default path derivation
//! (`0 std::env`, `0 std::fs`, `0` float, WASM-compatible).

use std::collections::BTreeSet;

use liminika_runtime::{PathGuardError, PathSyntaxReason, validate_path_segment};

use crate::environment::{
    ENVIRONMENT_CONFIG_FILENAME, ENVIRONMENT_CONFIG_FORMAT_VERSION, EnvironmentError,
    EnvironmentSlot, EnvironmentSnapshot, HostPlatform, LMNK_ENV_PREFIX,
    MAX_ENVIRONMENT_CONFIG_BYTES, MAX_HOST_PATH_BYTES,
};

const SECRET_KEY_SUFFIXES: &[&str] = &[
    "_KEY",
    "_TOKEN",
    "_SECRET",
    "_PASSWORD",
    "_BEARER",
    "_CREDENTIAL",
    "_CREDENTIALS",
    "_KEK",
    "_DEK",
    "_PRIVKEY",
    "_PASSPHRASE",
];

const SECRET_KEY_EXACT: &[&str] = &[
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "BEARER",
    "CREDENTIAL",
    "CREDENTIALS",
    "KEK",
    "DEK",
    "PRIVKEY",
    "PASSPHRASE",
];

#[inline]
const fn invalid_path(slot: EnvironmentSlot, reason: PathGuardError) -> EnvironmentError {
    EnvironmentError::InvalidPath { slot, reason }
}

/// Returns `true` when `key` matches a prohibited secret-bearing key pattern (ASCII
/// case-insensitive; intentionally excludes `_SEED` so `LMNK_DIFF_SEED` does not collide).
#[must_use]
pub fn is_forbidden_secret_key(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    SECRET_KEY_EXACT.contains(&upper.as_str())
        || SECRET_KEY_SUFFIXES
            .iter()
            .any(|suffix| upper.ends_with(suffix))
}

pub(crate) fn is_disallowed_control_or_bidi(ch: char) -> bool {
    let cp = ch as u32;
    cp < 0x20
        || cp == 0x7F
        || ch.is_control()
        || matches!(
            ch,
            '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
                | '\u{200B}'..='\u{200F}'
                | '\u{061C}'
                | '\u{FEFF}'
        )
}

fn scan_control_chars(raw: &str) -> Result<(), PathGuardError> {
    for ch in raw.chars() {
        if is_disallowed_control_or_bidi(ch) {
            return Err(PathGuardError::DisallowedControlChar {
                segment_index: 0,
                codepoint: ch as u32,
            });
        }
    }
    Ok(())
}

/// Pure, `HostPlatform`-driven host path syntax validator (`0 std::env`, `0 std::fs`, WASM-safe).
///
/// Enforces non-empty `<= MAX_HOST_PATH_BYTES` (`4,096 B`), zero control/BiDi/NUL characters,
/// absolute root for `platform`, zero `..` or `.` segments, zero UNC/device/drive-relative syntax,
/// valid Windows `C:\...` and `\\?\C:\...` prefixes, spaces/Unicode/parentheses/`#`, directory
/// trailing separators, and cross-platform segment safety via [`validate_path_segment`].
///
/// # Errors
/// Returns [`EnvironmentError::EmptyValue`], [`EnvironmentError::RelativePathNotAllowed`], or
/// [`EnvironmentError::InvalidPath`].
pub fn validate_host_path(
    raw: &str,
    platform: HostPlatform,
    slot: EnvironmentSlot,
) -> Result<(), EnvironmentError> {
    validate_host_path_with_dir_policy(raw, platform, slot, slot.is_directory())
}

fn validate_host_path_with_dir_policy(
    raw: &str,
    platform: HostPlatform,
    slot: EnvironmentSlot,
    allow_trailing_sep: bool,
) -> Result<(), EnvironmentError> {
    if raw.trim().is_empty() {
        return Err(EnvironmentError::EmptyValue(slot));
    }
    if raw.len() > MAX_HOST_PATH_BYTES {
        return Err(invalid_path(
            slot,
            PathGuardError::LengthExceeded {
                len: raw.len(),
                max: MAX_HOST_PATH_BYTES,
            },
        ));
    }
    scan_control_chars(raw).map_err(|r| invalid_path(slot, r))?;
    if raw.starts_with(r"\/") || raw.starts_with(r"/\") {
        return Err(invalid_path(
            slot,
            PathGuardError::DisallowedPathSyntax(PathSyntaxReason::MixedLeadingSeparator),
        ));
    }
    let b = raw.as_bytes();
    let ns_err = || {
        invalid_path(
            slot,
            PathGuardError::DisallowedPathSyntax(PathSyntaxReason::DisallowedNamespacePrefix),
        )
    };
    let drv_err = || {
        invalid_path(
            slot,
            PathGuardError::DisallowedPathSyntax(PathSyntaxReason::DriveRelativePath),
        )
    };

    match platform {
        HostPlatform::Windows => {
            if raw.starts_with(r"\\.\") || raw.starts_with(r"//./") {
                return Err(ns_err());
            }
            let rem = if let Some(stripped) = raw.strip_prefix(r"\\?\") {
                if stripped.contains('/') {
                    return Err(ns_err());
                }
                let sb = stripped.as_bytes();
                if sb.len() >= 2 && sb[0].is_ascii_alphabetic() && sb[1] == b':' {
                    if sb.len() < 3 || sb[2] != b'\\' {
                        return Err(drv_err());
                    }
                    &stripped[3..]
                } else {
                    return Err(ns_err());
                }
            } else if b.len() >= 2 && matches!(b[0], b'\\' | b'/') && matches!(b[1], b'\\' | b'/') {
                return Err(ns_err());
            } else if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
                if b.len() < 3 || !matches!(b[2], b'\\' | b'/') {
                    return Err(drv_err());
                }
                &raw[3..]
            } else {
                if raw.split(['/', '\\']).any(|s| s == "..") {
                    return Err(invalid_path(
                        slot,
                        PathGuardError::DisallowedPathSyntax(
                            PathSyntaxReason::ParentTraversalInRoot,
                        ),
                    ));
                }
                return Err(EnvironmentError::RelativePathNotAllowed(slot));
            };
            validate_remainder_segments(rem, true, allow_trailing_sep, slot)
        }
        HostPlatform::Linux | HostPlatform::MacOs => {
            if raw.starts_with(r"\\") || raw.starts_with("//") {
                return Err(ns_err());
            }
            if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
                return Err(drv_err());
            }
            if !raw.starts_with('/') {
                if raw.split(['/', '\\']).any(|s| s == "..") {
                    return Err(invalid_path(
                        slot,
                        PathGuardError::DisallowedPathSyntax(
                            PathSyntaxReason::ParentTraversalInRoot,
                        ),
                    ));
                }
                return Err(EnvironmentError::RelativePathNotAllowed(slot));
            }
            if raw.contains('\\') {
                return Err(invalid_path(
                    slot,
                    PathGuardError::DisallowedCharacter {
                        segment_index: 0,
                        codepoint: '\\' as u32,
                    },
                ));
            }
            validate_remainder_segments(&raw[1..], false, allow_trailing_sep, slot)
        }
    }
}

fn validate_remainder_segments(
    rem: &str,
    win: bool,
    allow_trailing: bool,
    slot: EnvironmentSlot,
) -> Result<(), EnvironmentError> {
    if rem.starts_with('/') || (win && rem.starts_with('\\')) {
        return Err(invalid_path(
            slot,
            PathGuardError::DisallowedPathSyntax(PathSyntaxReason::EmptyOrTraversalSegment),
        ));
    }
    let ends_sep = rem.ends_with('/') || (win && rem.ends_with('\\'));
    if !allow_trailing && (rem.is_empty() || ends_sep) {
        return Err(invalid_path(slot, PathGuardError::MissingFileName));
    }
    let trimmed = if allow_trailing {
        if win {
            rem.strip_suffix('\\')
                .or_else(|| rem.strip_suffix('/'))
                .unwrap_or(rem)
        } else {
            rem.strip_suffix('/').unwrap_or(rem)
        }
    } else {
        rem
    };
    if trimmed.is_empty() {
        return Ok(());
    }
    let mut normal = 0usize;
    let check_seg = |seg: &str| -> Result<(), EnvironmentError> {
        if seg == ".." {
            return Err(invalid_path(
                slot,
                PathGuardError::DisallowedPathSyntax(PathSyntaxReason::ParentTraversalInRoot),
            ));
        }
        if seg.is_empty() || seg == "." {
            return Err(invalid_path(
                slot,
                PathGuardError::DisallowedPathSyntax(PathSyntaxReason::EmptyOrTraversalSegment),
            ));
        }
        validate_path_segment(seg).map_err(|r| invalid_path(slot, r))
    };
    if win {
        for seg in trimmed.split(['/', '\\']) {
            check_seg(seg)?;
            normal += 1;
        }
    } else {
        for seg in trimmed.split('/') {
            check_seg(seg)?;
            normal += 1;
        }
    }
    if !allow_trailing && normal == 0 {
        return Err(invalid_path(slot, PathGuardError::MissingFileName));
    }
    Ok(())
}

/// Joins a relative CLI path argument against `cwd` at a binary entrypoint while rejecting `..`
/// at every position and validating the resulting absolute host path for `platform`.
///
/// # Errors
/// Returns [`EnvironmentError`] if `raw` is empty, contains `..`, uses disallowed syntax, or
/// requires `cwd` when `cwd` is absent or invalid.
pub fn absolutize_cli_path(
    raw: &str,
    cwd: Option<&str>,
    platform: HostPlatform,
    slot: EnvironmentSlot,
) -> Result<String, EnvironmentError> {
    if raw.trim().is_empty() {
        return Err(EnvironmentError::EmptyValue(slot));
    }
    if raw.len() > MAX_HOST_PATH_BYTES {
        return Err(invalid_path(
            slot,
            PathGuardError::LengthExceeded {
                len: raw.len(),
                max: MAX_HOST_PATH_BYTES,
            },
        ));
    }
    scan_control_chars(raw).map_err(|r| invalid_path(slot, r))?;
    if raw.split(['/', '\\']).any(|s| s == "..") {
        return Err(invalid_path(
            slot,
            PathGuardError::DisallowedPathSyntax(PathSyntaxReason::ParentTraversalInRoot),
        ));
    }
    match validate_host_path(raw, platform, slot) {
        Ok(()) => return Ok(raw.to_string()),
        Err(EnvironmentError::RelativePathNotAllowed(_)) => {}
        Err(other) => return Err(other),
    }

    let base = cwd.ok_or(EnvironmentError::RelativePathNotAllowed(slot))?;
    validate_host_path_with_dir_policy(base, platform, slot, true)?;
    let win = platform == HostPlatform::Windows;
    if !slot.is_directory() && (raw.ends_with('/') || (win && raw.ends_with('\\'))) {
        return Err(invalid_path(slot, PathGuardError::MissingFileName));
    }
    if !win && raw.contains('\\') {
        return Err(invalid_path(
            slot,
            PathGuardError::DisallowedCharacter {
                segment_index: 0,
                codepoint: '\\' as u32,
            },
        ));
    }
    let sep = platform.sep();
    let mut joined = trim_trailing_seps_preserve_root(base, platform);
    let mut last_was_normal = false;
    let raw_trimmed = if win {
        raw.strip_suffix('\\')
            .or_else(|| raw.strip_suffix('/'))
            .unwrap_or(raw)
    } else {
        raw.strip_suffix('/').unwrap_or(raw)
    };
    let parts: Vec<&str> = if win {
        raw_trimmed.split(['/', '\\']).collect()
    } else {
        raw_trimmed.split('/').collect()
    };
    for seg in parts {
        if seg == "." {
            last_was_normal = false;
            continue;
        }
        if seg.is_empty() {
            return Err(invalid_path(
                slot,
                PathGuardError::DisallowedPathSyntax(PathSyntaxReason::EmptyOrTraversalSegment),
            ));
        }
        validate_path_segment(seg).map_err(|r| invalid_path(slot, r))?;
        if !joined.ends_with(sep) {
            joined.push(sep);
        }
        joined.push_str(seg);
        last_was_normal = true;
    }
    if !slot.is_directory() && !last_was_normal {
        return Err(invalid_path(slot, PathGuardError::MissingFileName));
    }
    validate_host_path(&joined, platform, slot)?;
    Ok(joined)
}

fn trim_trailing_seps_preserve_root(base: &str, platform: HostPlatform) -> String {
    match platform {
        HostPlatform::Windows => {
            let trimmed = base.trim_end_matches(['/', '\\']);
            let b = trimmed.as_bytes();
            let bare = (b.len() == 2 && b[0].is_ascii_alphabetic() && b[1] == b':')
                || (b.len() == 6
                    && trimmed.starts_with(r"\\?\")
                    && b[4].is_ascii_alphabetic()
                    && b[5] == b':');
            if bare {
                format!("{trimmed}\\")
            } else {
                trimmed.to_string()
            }
        }
        HostPlatform::Linux | HostPlatform::MacOs => {
            let trimmed = base.trim_end_matches('/');
            if trimmed.is_empty() {
                "/".to_string()
            } else {
                trimmed.to_string()
            }
        }
    }
}

pub(crate) fn join_platform_subpath(base: &str, segs: &[&str], platform: HostPlatform) -> String {
    let sep = platform.sep();
    let mut out = trim_trailing_seps_preserve_root(base, platform);
    for seg in segs {
        if !out.ends_with(sep) {
            out.push(sep);
        }
        out.push_str(seg);
    }
    out
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct ParsedConfigFile {
    pub(crate) home_dir: Option<String>,
    pub(crate) data_dir: Option<String>,
    pub(crate) state_dir: Option<String>,
    pub(crate) models_dir: Option<String>,
    pub(crate) model_path: Option<String>,
    pub(crate) inference_bin: Option<String>,
}

pub(crate) fn parse_config_bytes(bytes: &[u8]) -> Result<ParsedConfigFile, EnvironmentError> {
    if bytes.len() > MAX_ENVIRONMENT_CONFIG_BYTES {
        return Err(EnvironmentError::ConfigLimitExceeded);
    }
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return Err(EnvironmentError::MalformedConfig { line: 1 });
    }
    let text =
        core::str::from_utf8(bytes).map_err(|_| EnvironmentError::MalformedConfig { line: 1 })?;

    let mut parsed = ParsedConfigFile::default();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut saw_version = false;

    for (idx, raw_line) in text.split('\n').enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.contains('\r')
            || line
                .chars()
                .any(|ch| ch != '\t' && is_disallowed_control_or_bidi(ch))
        {
            return Err(EnvironmentError::MalformedConfig { line: line_no });
        }
        let trimmed = line.trim_matches(|c| c == ' ' || c == '\t');
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((lhs, rhs)) = trimmed.split_once('=') else {
            return Err(EnvironmentError::MalformedConfig { line: line_no });
        };
        let key = lhs.trim_matches(|c| c == ' ' || c == '\t');
        let val = rhs.trim_matches(|c| c == ' ' || c == '\t');
        if key.is_empty() {
            return Err(EnvironmentError::MalformedConfig { line: line_no });
        }
        if is_forbidden_secret_key(key) {
            return Err(EnvironmentError::ForbiddenSecretKey);
        }
        if !seen.insert(key.to_ascii_lowercase()) {
            return Err(EnvironmentError::DuplicateKey);
        }
        if key == "format_version" {
            const _: () = assert!(ENVIRONMENT_CONFIG_FORMAT_VERSION == 1);
            if val != "1" {
                return Err(EnvironmentError::UnsupportedFormatVersion);
            }
            saw_version = true;
            continue;
        }
        let (slot, target): (EnvironmentSlot, &mut Option<String>) = match key {
            "home_dir" => (EnvironmentSlot::HomeDir, &mut parsed.home_dir),
            "data_dir" => (EnvironmentSlot::DataDir, &mut parsed.data_dir),
            "state_dir" => (EnvironmentSlot::StateDir, &mut parsed.state_dir),
            "models_dir" => (EnvironmentSlot::ModelsDir, &mut parsed.models_dir),
            "model_path" => (EnvironmentSlot::ModelPath, &mut parsed.model_path),
            "inference_bin" => (EnvironmentSlot::InferenceBin, &mut parsed.inference_bin),
            _ => return Err(EnvironmentError::UnknownConfigKey { line: line_no }),
        };
        if val.is_empty() {
            return Err(EnvironmentError::EmptyValue(slot));
        }
        *target = Some(val.to_string());
    }
    if !saw_version {
        return Err(EnvironmentError::UnsupportedFormatVersion);
    }
    Ok(parsed)
}

#[derive(Default)]
pub(crate) struct ParsedEnvVars {
    pub(crate) config_path: Option<String>,
    pub(crate) home_dir: Option<String>,
    pub(crate) data_dir: Option<String>,
    pub(crate) state_dir: Option<String>,
    pub(crate) models_dir: Option<String>,
    pub(crate) model_path: Option<String>,
    pub(crate) inference_bin: Option<String>,
    pub(crate) unknown_env_keys: Vec<String>,
}

pub(crate) fn parse_lmnk_env_vars(
    snapshot: &EnvironmentSnapshot,
) -> Result<ParsedEnvVars, EnvironmentError> {
    if snapshot.has_invalid_utf8_lmnk_var {
        return Err(EnvironmentError::InvalidUtf8);
    }
    let mut parsed = ParsedEnvVars::default();
    let mut seen_upper: BTreeSet<String> = BTreeSet::new();
    let mut unknown_set: BTreeSet<String> = BTreeSet::new();

    for (raw_key, raw_val) in &snapshot.lmnk_vars {
        let upper = raw_key.to_ascii_uppercase();
        if !upper.starts_with(LMNK_ENV_PREFIX) {
            continue;
        }
        if !seen_upper.insert(upper.clone()) {
            return Err(EnvironmentError::DuplicateKey);
        }
        if is_forbidden_secret_key(&upper) {
            return Err(EnvironmentError::ForbiddenSecretKey);
        }
        let target: Option<(EnvironmentSlot, &mut Option<String>)> = match upper.as_str() {
            "LMNK_CONFIG" => Some((EnvironmentSlot::ConfigPath, &mut parsed.config_path)),
            "LMNK_HOME" => Some((EnvironmentSlot::HomeDir, &mut parsed.home_dir)),
            "LMNK_DATA_DIR" => Some((EnvironmentSlot::DataDir, &mut parsed.data_dir)),
            "LMNK_STATE_DIR" => Some((EnvironmentSlot::StateDir, &mut parsed.state_dir)),
            "LMNK_MODELS_DIR" => Some((EnvironmentSlot::ModelsDir, &mut parsed.models_dir)),
            "LMNK_MODEL_PATH" => Some((EnvironmentSlot::ModelPath, &mut parsed.model_path)),
            "LMNK_INFERENCE_BIN" => {
                Some((EnvironmentSlot::InferenceBin, &mut parsed.inference_bin))
            }
            _ => None,
        };
        if let Some((slot, dst)) = target {
            if raw_val.trim().is_empty() {
                return Err(EnvironmentError::EmptyValue(slot));
            }
            validate_host_path(raw_val, snapshot.platform, slot)?;
            *dst = Some(raw_val.clone());
        } else {
            unknown_set.insert(raw_key.clone());
        }
    }
    parsed.unknown_env_keys = unknown_set.into_iter().collect();
    Ok(parsed)
}

fn non_empty(opt: Option<&String>) -> Option<&str> {
    opt.map(String::as_str).filter(|s| !s.trim().is_empty())
}

pub(crate) fn os_default_path(
    snapshot: &EnvironmentSnapshot,
    slot: EnvironmentSlot,
) -> Result<String, EnvironmentError> {
    let platform = snapshot.platform;
    let raw = match platform {
        HostPlatform::Windows => {
            let base = non_empty(snapshot.os_local_app_data.as_ref())
                .ok_or(EnvironmentError::MissingOsBaseDir(slot))?;
            validate_host_path_with_dir_policy(base, platform, slot, true)?;
            let tail: &[&str] = match slot {
                EnvironmentSlot::ConfigPath => &["LiminiKa", ENVIRONMENT_CONFIG_FILENAME],
                EnvironmentSlot::DataDir => &["LiminiKa", "data"],
                EnvironmentSlot::StateDir => &["LiminiKa", "state"],
                EnvironmentSlot::ModelsDir => &["LiminiKa", "models"],
                _ => return Err(EnvironmentError::MissingOsBaseDir(slot)),
            };
            join_platform_subpath(base, tail, platform)
        }
        HostPlatform::Linux => {
            let (xdg, xdg_tail, home_tail): (Option<&str>, &[&str], &[&str]) = match slot {
                EnvironmentSlot::ConfigPath => (
                    non_empty(snapshot.os_xdg_config_home.as_ref()),
                    &["liminika", ENVIRONMENT_CONFIG_FILENAME],
                    &[".config", "liminika", ENVIRONMENT_CONFIG_FILENAME],
                ),
                EnvironmentSlot::DataDir => (
                    non_empty(snapshot.os_xdg_data_home.as_ref()),
                    &["liminika"],
                    &[".local", "share", "liminika"],
                ),
                EnvironmentSlot::StateDir => (
                    non_empty(snapshot.os_xdg_state_home.as_ref()),
                    &["liminika"],
                    &[".local", "state", "liminika"],
                ),
                EnvironmentSlot::ModelsDir => (
                    non_empty(snapshot.os_xdg_data_home.as_ref()),
                    &["liminika", "models"],
                    &[".local", "share", "liminika", "models"],
                ),
                _ => return Err(EnvironmentError::MissingOsBaseDir(slot)),
            };
            if let Some(base) = xdg {
                validate_host_path_with_dir_policy(base, platform, slot, true)?;
                join_platform_subpath(base, xdg_tail, platform)
            } else {
                let home = non_empty(snapshot.os_home.as_ref())
                    .ok_or(EnvironmentError::MissingOsBaseDir(slot))?;
                validate_host_path_with_dir_policy(home, platform, slot, true)?;
                join_platform_subpath(home, home_tail, platform)
            }
        }
        HostPlatform::MacOs => {
            let home = non_empty(snapshot.os_home.as_ref())
                .ok_or(EnvironmentError::MissingOsBaseDir(slot))?;
            validate_host_path_with_dir_policy(home, platform, slot, true)?;
            let leaf = match slot {
                EnvironmentSlot::ConfigPath => ENVIRONMENT_CONFIG_FILENAME,
                EnvironmentSlot::DataDir => "data",
                EnvironmentSlot::StateDir => "state",
                EnvironmentSlot::ModelsDir => "models",
                _ => return Err(EnvironmentError::MissingOsBaseDir(slot)),
            };
            join_platform_subpath(
                home,
                &["Library", "Application Support", "LiminiKa", leaf],
                platform,
            )
        }
    };
    validate_host_path(&raw, platform, slot)?;
    Ok(raw)
}

pub(crate) fn validate_config_paths(
    cfg: &ParsedConfigFile,
    platform: HostPlatform,
) -> Result<(), EnvironmentError> {
    for (slot, val) in [
        (EnvironmentSlot::HomeDir, &cfg.home_dir),
        (EnvironmentSlot::DataDir, &cfg.data_dir),
        (EnvironmentSlot::StateDir, &cfg.state_dir),
        (EnvironmentSlot::ModelsDir, &cfg.models_dir),
        (EnvironmentSlot::ModelPath, &cfg.model_path),
        (EnvironmentSlot::InferenceBin, &cfg.inference_bin),
    ] {
        if let Some(p) = val {
            validate_host_path(p, platform, slot)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absolutize_cli_path_handles_root_and_trailing_sep_cwd_without_relaxing_security() {
        // Root and trailing-separator cwds resolve relative file slots cleanly across all OSes.
        assert_eq!(
            absolutize_cli_path(
                "lmnk.conf",
                Some("/"),
                HostPlatform::Linux,
                EnvironmentSlot::ConfigPath
            ),
            Ok("/lmnk.conf".to_string())
        );
        assert_eq!(
            absolutize_cli_path(
                "sub/model.gguf",
                Some("/work/"),
                HostPlatform::MacOs,
                EnvironmentSlot::ModelPath
            ),
            Ok("/work/sub/model.gguf".to_string())
        );
        assert_eq!(
            absolutize_cli_path(
                r"models\weights.gguf",
                Some(r"C:\"),
                HostPlatform::Windows,
                EnvironmentSlot::ModelPath
            ),
            Ok(r"C:\models\weights.gguf".to_string())
        );
        assert_eq!(
            absolutize_cli_path(
                "server.exe",
                Some(r"\\?\C:\"),
                HostPlatform::Windows,
                EnvironmentSlot::InferenceBin
            ),
            Ok(r"\\?\C:\server.exe".to_string())
        );
        assert_eq!(
            absolutize_cli_path(
                "lmnk.conf",
                Some(r"C:\work\"),
                HostPlatform::Windows,
                EnvironmentSlot::ConfigPath
            ),
            Ok(r"C:\work\lmnk.conf".to_string())
        );

        // Security invariants remain strict on both `cwd` and the joined file path.
        for (bad_raw, bad_cwd, plat) in [
            (".", Some("/"), HostPlatform::Linux),
            ("./", Some("/"), HostPlatform::Linux),
            ("dir/.", Some("/work"), HostPlatform::Linux),
            ("a/b/./.", Some("/work"), HostPlatform::MacOs),
            (r"dir\.", Some(r"C:\work"), HostPlatform::Windows),
            (".", Some(r"C:\"), HostPlatform::Windows),
            ("..", Some("/"), HostPlatform::Linux),
            ("../escape.conf", Some("/work"), HostPlatform::Linux),
            ("lmnk.conf", Some("/work/\0evil"), HostPlatform::Linux),
            ("lmnk.conf", Some("/work/\u{202E}bidi"), HostPlatform::Linux),
            ("lmnk.conf", Some(r"C:\work:ads"), HostPlatform::Windows),
            ("lmnk.conf", Some(r"\\server\share"), HostPlatform::Windows),
            ("lmnk.conf", Some("relative/cwd"), HostPlatform::Linux),
            ("lmnk.conf", Some("/work//"), HostPlatform::Linux),
            ("lmnk.conf", Some(r"C:\\"), HostPlatform::Windows),
            ("lmnk.conf", Some(r"\\?\C:\\"), HostPlatform::Windows),
            ("lmnk.conf", Some(r"\\?\C:\work\\"), HostPlatform::Windows),
            ("dir/", Some("/"), HostPlatform::Linux),
        ] {
            assert!(
                absolutize_cli_path(bad_raw, bad_cwd, plat, EnvironmentSlot::ConfigPath).is_err(),
                "must fail closed for raw={bad_raw:?}, cwd={bad_cwd:?}, plat={plat:?}"
            );
        }

        // Duplicate trailing separators fail closed on directory slots and OS base dirs too.
        for (bad_dir, plat) in [
            ("/work//", HostPlatform::Linux),
            ("/work///", HostPlatform::MacOs),
            (r"C:\\", HostPlatform::Windows),
            (r"\\?\C:\\", HostPlatform::Windows),
            (r"\\?\C:\work\\", HostPlatform::Windows),
        ] {
            assert!(
                validate_host_path(bad_dir, plat, EnvironmentSlot::DataDir).is_err(),
                "duplicate trailing separator must fail closed: {bad_dir:?}"
            );
        }
        let mut bad_home_snap = EnvironmentSnapshot::empty(HostPlatform::Linux);
        bad_home_snap.os_home = Some("//".to_string());
        assert!(os_default_path(&bad_home_snap, EnvironmentSlot::ConfigPath).is_err());
    }
}
