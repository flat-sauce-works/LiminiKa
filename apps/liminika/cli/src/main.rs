// name: apps/liminika/cli/src/main.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin binary entry point for the `liminika` command-line interface.
//!
//! Exit code contract:
//! - `0`: command succeeded
//! - `1`: runtime, I/O, or specification parse error
//! - `2`: CLI argument or flag misuse
//! - `3`: policy, path-confinement, integrity, package-verification, or simulation violation

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::io::{self, Write as _};
use std::process::ExitCode;

use liminika_cli::{CliError, format_cli_error_json, run_cli_args};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let json_mode = args.iter().any(|a| a == "--json");
    let mut stdout = io::stdout().lock();
    match run_cli_args(&args, &mut stdout) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            let code = err.exit_code();
            if json_mode {
                if !matches!(err, CliError::SimulationFailed(_)) {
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
