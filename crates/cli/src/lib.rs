// name: crates/cli/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin domain-agnostic CLI dispatcher (`liminika-cli`, `#![forbid(unsafe_code)]`,
//! `0` domain-adapter dependencies, `0` direct external dependencies).
//!
//! Dispatches strictly over the core runtime crates (`liminika-spec`, `liminika-host`,
//! `liminika-store`):
//! - [`commands`]: Zero-external-dependency argument parser and thin subcommand dispatcher
//!   (`check`, `pack`, `verify`, `inspect`, `keygen`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Command-line argument parser and thin subcommand dispatcher (`check`, `pack`, `verify`,
/// `inspect`, `keygen`).
pub mod commands;

pub use self::commands::{CliCommand, CliError, execute_command, parse_cli_args, run_cli_args};
