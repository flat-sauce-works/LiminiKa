// name: apps/liminika/cli/src/main.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin binary entry point for the `liminika` command-line interface.
//!
//! Exit code contract:
//! - `0`: command succeeded
//! - `1`: runtime, I/O, specification parse error, or `verify --conformance` invariant violation report
//! - `2`: CLI argument or flag misuse
//! - `3`: policy, path-confinement, integrity, package-verification, or simulation violation

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::ffi::OsStr;
use std::io::{self, Write as _};
use std::process::ExitCode;

use liminika_cli::{CliError, format_cli_error_json, run_cli_args_with_env};
use liminika_kit::{EnvironmentSnapshot, HostPlatform};

fn is_lmnk_prefix_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 5
        && bytes[0].eq_ignore_ascii_case(&b'L')
        && bytes[1].eq_ignore_ascii_case(&b'M')
        && bytes[2].eq_ignore_ascii_case(&b'N')
        && bytes[3].eq_ignore_ascii_case(&b'K')
        && bytes[4] == b'_'
}

fn os_var_utf8(name: &str) -> Option<String> {
    std::env::var_os(name).and_then(|v| v.to_str().map(str::to_string))
}

fn collect_host_environment_snapshot() -> EnvironmentSnapshot {
    let platform = HostPlatform::current();
    let mut snapshot = EnvironmentSnapshot::empty(platform);
    for (raw_k, raw_v) in std::env::vars_os() {
        let key_bytes = OsStr::as_encoded_bytes(&raw_k);
        if is_lmnk_prefix_bytes(key_bytes) {
            match (raw_k.to_str(), raw_v.to_str()) {
                (Some(k), Some(v)) => snapshot.lmnk_vars.push((k.to_string(), v.to_string())),
                _ => snapshot.has_invalid_utf8_lmnk_var = true,
            }
        }
    }
    snapshot.os_local_app_data = os_var_utf8("LOCALAPPDATA");
    snapshot.os_home = os_var_utf8("HOME");
    snapshot.os_xdg_config_home = os_var_utf8("XDG_CONFIG_HOME");
    snapshot.os_xdg_data_home = os_var_utf8("XDG_DATA_HOME");
    snapshot.os_xdg_state_home = os_var_utf8("XDG_STATE_HOME");
    snapshot
}

fn detect_json_flag(args: &[String]) -> bool {
    let mut skip_next = false;
    for arg in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if arg == "--" {
            break;
        }
        if arg == "--json" {
            return true;
        }
        if matches!(
            arg.as_str(),
            "--out"
                | "-o"
                | "--bind"
                | "--bearer-file"
                | "--generate-bearer-file"
                | "--ablation"
                | "--telemetry-log"
                | "--telemetry-max-bytes"
                | "--max-requests"
                | "--max-connections"
                | "--max-body-bytes"
                | "--hash"
                | "--sign-key"
                | "--asset-root"
                | "--pubkey"
                | "--secret"
                | "--public"
                | "--steps"
                | "--seed"
                | "--seeds"
                | "--target"
                | "--config"
                | "--home-dir"
        ) {
            skip_next = true;
        }
    }
    false
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let json_mode = detect_json_flag(&args);
    let snapshot = collect_host_environment_snapshot();
    let cwd = std::env::current_dir()
        .ok()
        .and_then(|p| p.to_str().map(str::to_string));
    let mut stdout = io::stdout().lock();
    match run_cli_args_with_env(&args, &snapshot, cwd.as_deref(), &mut stdout) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            let code = err.exit_code();
            if json_mode {
                if !matches!(
                    err,
                    CliError::SimulationFailed(_) | CliError::ConformanceViolationDetected
                ) {
                    let _ = writeln!(stdout, "{}", format_cli_error_json(&err));
                }
                eprintln!("error: {} (exit={code})", err.error_code());
            } else {
                eprintln!("error: {err}");
            }
            ExitCode::from(code)
        }
    }
}
