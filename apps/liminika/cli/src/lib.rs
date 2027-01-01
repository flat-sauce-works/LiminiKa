// name: apps/liminika/cli/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin domain-agnostic CLI dispatcher (`liminika-cli`, `#![forbid(unsafe_code)]`,
//! `0` direct external dependencies, `0 std::fs` / `0 std::env` in `commands.rs`, `parse.rs`,
//! `serve.rs`, and `verify_conformance.rs`).
//!
//! Dispatches `R2` workflows strictly through [`liminika_kit`] over [`liminika_runtime`]:
//! - [`blueprint`]: Pure in-memory starter `.lmnk` blueprint generator (`init`).
//! - [`commands`]: Zero-external-dependency argument parser and thin subcommand dispatcher
//!   (`check`, `pack`, `verify`, `inspect`, `keygen`, `init`, `hash`, `env`, `serve`).
//! - [`env_cmd`]: Domain-agnostic redacted environment diagnostics subcommand (`env`).
//! - [`serve`]: Domain-agnostic `Shadow` local loopback gateway subcommand (`serve`).
//! - [`verify_conformance`]: Seeded adversarial conformance verification subcommand
//!   (`verify --conformance`).
//!
//! Pure in-memory simulation, `.lmnkp` public-seal auditing, and bounded `ddmin --map` shrinking
//! live strictly in [`liminika_runtime::verify`] and are re-exported here.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Pure in-memory starter `.lmnk` blueprint generator (`init`).
pub mod blueprint;
/// Command-line argument parser and thin subcommand dispatcher (`check`, `pack`, `verify`,
/// `inspect`, `keygen`, `init`, `hash`, `env`, `serve`).
pub mod commands;
/// Domain-agnostic redacted environment diagnostics CLI subcommand (`env`).
pub mod env_cmd;
mod parse;
/// Domain-agnostic `Shadow` local loopback gateway CLI subcommand (`serve`).
pub mod serve;
/// Seeded adversarial conformance verification CLI subcommand (`verify --conformance`).
pub mod verify_conformance;

pub use self::blueprint::{DEFAULT_STARTER_ROOT_NAME, render_starter_blueprint};
pub use self::commands::{
    CliCommand, CliError, execute_command, execute_command_with_env, format_cli_error_json,
    parse_cli_args, run_cli_args, run_cli_args_with_env,
};
pub use self::env_cmd::EnvCommandOptions;
pub use self::serve::{ServeBearerSource, ServeOptions, format_serve_error_ndjson};
pub use self::verify_conformance::VerifyConformanceOptions;
pub use liminika_runtime::{
    DEFAULT_SIMULATION_STEPS, MAX_DDMIN_EVALUATIONS, MAX_DDMIN_STEPS, MAX_SIMULATION_SPACES,
    MAX_SIMULATION_STEPS, PublicSealReport, SimEvent, SimEventKind, SimulationReport,
    SimulationViolation, SimulationViolationKind, build_default_schedule, ddmin_minimize,
    ddmin_minimize_bounded, format_ddmin_map_json, format_ddmin_map_mermaid,
    format_simulation_report_json, format_simulation_report_text, simulate_blueprint_events,
    simulate_lmnk_source, simulate_lmnk_source_with_graph, simulate_verified_package,
    verify_lmnkp_public_seal,
};
