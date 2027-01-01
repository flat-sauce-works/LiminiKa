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
use std::io::{self, Write};
use std::process::ExitCode;

use liminika_cli::{
    CliError, format_cli_error_json, format_serve_error_ndjson, run_cli_args_with_env,
};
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

fn is_serve_subcommand(args: &[String]) -> bool {
    args.first().is_some_and(|a| a == "serve")
}

fn format_error_json_for_args(args: &[String], err: &CliError) -> String {
    if is_serve_subcommand(args) {
        format_serve_error_ndjson(err)
    } else {
        format_cli_error_json(err)
    }
}

fn run_main_with_io<W: Write, E: Write>(
    args: &[String],
    snapshot: &EnvironmentSnapshot,
    cwd: Option<&str>,
    stdout: &mut W,
    stderr: &mut E,
) -> ExitCode {
    let json_mode = detect_json_flag(args);
    match run_cli_args_with_env(args, snapshot, cwd, stdout) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            let code = err.exit_code();
            if json_mode {
                if !matches!(
                    err,
                    CliError::SimulationFailed(_) | CliError::ConformanceViolationDetected
                ) {
                    let _ = writeln!(stdout, "{}", format_error_json_for_args(args, &err));
                }
                let _ = writeln!(stderr, "error: {} (exit={code})", err.error_code());
            } else {
                let _ = writeln!(stderr, "error: {err}");
            }
            ExitCode::from(code)
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let snapshot = collect_host_environment_snapshot();
    let cwd = std::env::current_dir()
        .ok()
        .and_then(|p| p.to_str().map(str::to_string));
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    run_main_with_io(&args, &snapshot, cwd.as_deref(), &mut stdout, &mut stderr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serve_json_errors_emit_single_line_ndjson_compatible_with_post_ready_stream() {
        let serve_args: Vec<String> = vec![
            "serve".to_string(),
            "--bind".to_string(),
            "0.0.0.0:8080".to_string(),
            "--bearer-file".to_string(),
            "missing.bearer".to_string(),
            "--json".to_string(),
        ];
        let snapshot = EnvironmentSnapshot::empty(HostPlatform::current());
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let exit = run_main_with_io(&serve_args, &snapshot, None, &mut stdout, &mut stderr);
        assert_eq!(exit, ExitCode::from(3));

        let out_text = String::from_utf8(stdout).expect("utf8 stdout");
        let lines: Vec<&str> = out_text.lines().collect();
        assert_eq!(lines.len(), 1, "serve --json error must be 1 NDJSON line");
        assert!(lines[0].starts_with('{') && lines[0].ends_with('}'));
        assert!(lines[0].contains("\"event\":\"error\""));
        assert!(lines[0].contains("\"ok\":false"));
        assert!(lines[0].contains("\"command\":\"serve\""));
        assert!(lines[0].contains("\"error_code\":\"gateway_policy_rejected\""));
        assert!(lines[0].contains("\"exit_code\":3"));

        // Post-ready failure appended after a ready NDJSON line preserves strict 1-object-per-line
        // NDJSON framing with zero multi-line `{` breakage.
        let ready_line = concat!(
            "{\"event\":\"ready\",\"ok\":true,\"command\":\"serve\",\"mode\":\"shadow\",",
            "\"bind\":\"127.0.0.1:41234\",\"ablation_code\":0,\"ablation_stage\":\"autonomous\",",
            "\"bearer_source\":\"loaded\",\"telemetry_log_enabled\":false}"
        );
        let post_err = CliError::Gateway(liminika_kit::GatewayError::WorkerPanicked);
        assert_eq!(post_err.exit_code(), 1);
        assert_eq!(post_err.error_code(), "gateway_worker_panicked");
        let err_line = format_error_json_for_args(&serve_args, &post_err);
        assert!(!err_line.contains('\n'));
        let stream = format!("{ready_line}\n{err_line}\n");
        let stream_lines: Vec<&str> = stream.lines().collect();
        assert_eq!(stream_lines.len(), 2);
        assert!(stream_lines[0].starts_with('{') && stream_lines[0].ends_with('}'));
        assert!(stream_lines[1].starts_with('{') && stream_lines[1].ends_with('}'));
        assert!(stream_lines[1].contains("\"event\":\"error\""));
        assert!(stream_lines[1].contains("\"error_code\":\"gateway_worker_panicked\""));
        assert!(stream_lines[1].contains("\"exit_code\":1"));

        // Non-serve commands continue emitting canonical pretty CLI JSON error objects.
        let check_args = vec!["check".to_string(), "--json".to_string()];
        let usage_err = CliError::Usage("missing input".to_string());
        let non_serve = format_error_json_for_args(&check_args, &usage_err);
        assert!(non_serve.contains("\"ok\": false"));
        assert!(non_serve.contains("\"error_code\": \"usage_error\""));
    }
}
