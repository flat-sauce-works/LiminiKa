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

use std::io::{self, Write as _};
use std::process::ExitCode;

use liminika_cli::{CliError, format_cli_error_json, run_cli_args};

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
        ) {
            skip_next = true;
        }
    }
    false
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let json_mode = detect_json_flag(&args);
    let mut stdout = io::stdout().lock();
    match run_cli_args(&args, &mut stdout) {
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
