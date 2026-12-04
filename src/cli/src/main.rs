// name: src/cli/src/main.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Ultra-thin binary entry point for the `liminika` `v0.7.0` command-line interface.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::io;
use std::process::ExitCode;

use liminika_cli::{CliError, run_cli_args};

fn main() -> ExitCode {
    let mut stdout = io::stdout().lock();
    match run_cli_args(std::env::args().skip(1), &mut stdout) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            match err {
                CliError::Usage(_) => ExitCode::from(2),
                _ => ExitCode::FAILURE,
            }
        }
    }
}
