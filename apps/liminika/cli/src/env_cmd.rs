// name: apps/liminika/cli/src/env_cmd.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic `liminika env` CLI argument parser and redacted diagnostics dispatcher
//! (`0 std::fs`, `0 std::env`, `0 unsafe`).
//!
//! Receives an already-collected [`EnvironmentSnapshot`] from `src/main.rs`, delegates path
//! validation and resolution strictly through [`liminika_kit`], and emits only the host-path-free
//! [`liminika_kit::RedactedEnvironmentView`].

use std::io::Write;

use liminika_kit::{
    EnvironmentCliOverrides, EnvironmentSlot, EnvironmentSnapshot, absolutize_cli_path,
    format_redacted_environment_json, format_redacted_environment_text, resolve_base_environment,
};

use crate::commands::{CliCommand, CliError};

/// Parsed options for `liminika env [--config <path>] [--home-dir <path>] [--json]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvCommandOptions {
    /// Optional explicit `--config <path>` override.
    pub config: Option<String>,
    /// Optional explicit `--home-dir <path>` override.
    pub home_dir: Option<String>,
    /// Emit canonical host-path-free JSON output.
    pub json: bool,
}

/// Parses `liminika env` arguments fail-closed (`0 std::fs`, `0 std::env`).
///
/// # Errors
/// Returns [`CliError::Usage`] on duplicate options, missing values, unknown flags, or
/// unexpected positional arguments.
pub fn parse_env_args(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut config: Option<String> = None;
    let mut home_dir: Option<String> = None;
    let mut json = false;

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--config" => {
                if config.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--config` flag on `env`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--config <path>`".to_string())
                })?;
                config = Some(val);
            }
            "--home-dir" => {
                if home_dir.is_some() {
                    return Err(CliError::Usage(
                        "duplicate `--home-dir` flag on `env`".to_string(),
                    ));
                }
                let val = it.next().ok_or_else(|| {
                    CliError::Usage("missing value for `--home-dir <path>`".to_string())
                })?;
                home_dir = Some(val);
            }
            "--json" => {
                if json {
                    return Err(CliError::Usage(
                        "duplicate `--json` flag on `env`".to_string(),
                    ));
                }
                json = true;
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            s if s.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{s}' for `env`")));
            }
            unexpected => {
                return Err(CliError::Usage(format!(
                    "unexpected positional argument '{unexpected}' for `env`"
                )));
            }
        }
    }

    Ok(CliCommand::Env(EnvCommandOptions {
        config,
        home_dir,
        json,
    }))
}

/// Executes `liminika env` using a caller-supplied [`EnvironmentSnapshot`] and optional working
/// directory string, writing strictly redacted host-path-free output to `out`.
///
/// # Errors
/// Returns [`CliError`] on path validation, configuration, or output write failure.
pub fn cmd_env<W: Write>(
    opts: &EnvCommandOptions,
    snapshot: &EnvironmentSnapshot,
    cwd: Option<&str>,
    out: &mut W,
) -> Result<(), CliError> {
    let config_path = match &opts.config {
        Some(raw) => Some(
            absolutize_cli_path(raw, cwd, snapshot.platform, EnvironmentSlot::ConfigPath)
                .map_err(liminika_kit::KitError::from)?,
        ),
        None => None,
    };
    let home_dir = match &opts.home_dir {
        Some(raw) => Some(
            absolutize_cli_path(raw, cwd, snapshot.platform, EnvironmentSlot::HomeDir)
                .map_err(liminika_kit::KitError::from)?,
        ),
        None => None,
    };
    let overrides = EnvironmentCliOverrides {
        config_path,
        home_dir,
        ..EnvironmentCliOverrides::default()
    };
    let resolved =
        resolve_base_environment(snapshot, &overrides).map_err(liminika_kit::KitError::from)?;
    let view = resolved.redacted_view();
    if opts.json {
        let env_json = format_redacted_environment_json(&view);
        writeln!(
            out,
            "{{\"ok\":true,\"command\":\"env\",\"environment\":{env_json}}}"
        )
        .map_err(|e| CliError::Io(e.to_string()))
    } else {
        let text = format_redacted_environment_text(&view);
        writeln!(out, "{text}").map_err(|e| CliError::Io(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::parse_cli_args;
    use liminika_kit::HostPlatform;

    #[test]
    fn parse_env_args_validates_flags_and_rejects_duplicates_and_positionals() {
        assert_eq!(
            parse_cli_args(["env"]).expect("bare env"),
            CliCommand::Env(EnvCommandOptions {
                config: None,
                home_dir: None,
                json: false,
            })
        );
        assert_eq!(
            parse_cli_args([
                "env",
                "--config",
                "custom.conf",
                "--home-dir",
                "box",
                "--json",
            ])
            .expect("full env args"),
            CliCommand::Env(EnvCommandOptions {
                config: Some("custom.conf".to_string()),
                home_dir: Some("box".to_string()),
                json: true,
            })
        );
        for bad in [
            &["env", "--config"][..],
            &["env", "--home-dir"][..],
            &["env", "--config", "a", "--config", "b"][..],
            &["env", "--home-dir", "a", "--home-dir", "b"][..],
            &["env", "--json", "--json"][..],
            &["env", "--unknown"][..],
            &["env", "positional"][..],
        ] {
            let err = parse_cli_args(bad.iter().copied()).expect_err("must reject invalid env");
            assert_eq!(err.exit_code(), 2, "expected exit 2 for {bad:?}");
        }
    }

    #[test]
    fn cmd_env_emits_host_path_free_json_and_text_with_self_contained_home() {
        let base = std::env::temp_dir().join(format!("liminika_env_cmd_ut_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).expect("create temp dir");

        let mut snap = EnvironmentSnapshot::empty(HostPlatform::current());
        snap.lmnk_vars.push((
            "LMNK_HOME".to_string(),
            base.to_str().expect("utf8 path").to_string(),
        ));
        let mut json_out = Vec::new();
        cmd_env(
            &EnvCommandOptions {
                config: None,
                home_dir: None,
                json: true,
            },
            &snap,
            None,
            &mut json_out,
        )
        .expect("env --json");
        let json_str = String::from_utf8(json_out).expect("utf8");
        assert!(json_str.contains("\"ok\":true"));
        assert!(json_str.contains("\"command\":\"env\""));
        assert!(!json_str.contains("liminika_env_cmd_ut_"));
        assert!(liminika_runtime::find_host_path_fragment(&json_str).is_none());

        let mut text_out = Vec::new();
        cmd_env(
            &EnvCommandOptions {
                config: None,
                home_dir: None,
                json: false,
            },
            &snap,
            None,
            &mut text_out,
        )
        .expect("env text");
        let text_str = String::from_utf8(text_out).expect("utf8");
        assert!(text_str.contains("ENVIRONMENT platform="));
        assert!(!text_str.contains("liminika_env_cmd_ut_"));

        let _ = std::fs::remove_dir_all(&base);
    }
}
