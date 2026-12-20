// name: apps/liminika/cli/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin domain-agnostic CLI dispatcher (`liminika-cli`, `#![forbid(unsafe_code)]`,
//! `0` domain-adapter dependencies, `0` direct external dependencies).
//!
//! Dispatches strictly over the core runtime and platform crates (`liminika-spec`,
//! `liminika-runtime`, `liminika-platform-{fs,crypto,process}`):
//! - [`blueprint`]: Pure in-memory starter `.lmnk` blueprint generator (`init`).
//! - [`commands`]: Zero-external-dependency argument parser and thin subcommand dispatcher
//!   (`check`, `pack`, `verify`, `inspect`, `keygen`, `init`, `hash`).
//!
//! Pure in-memory simulation, `.lmnkp` public-seal auditing, and bounded `ddmin --map` shrinking
//! live strictly in [`liminika_runtime::verify`] and are re-exported here alongside thin
//! `platform/crypto`-wired `.lmnkp` byte convenience wrappers.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Pure in-memory starter `.lmnk` blueprint generator (`init`).
pub mod blueprint;
/// Command-line argument parser and thin subcommand dispatcher (`check`, `pack`, `verify`,
/// `inspect`, `keygen`, `init`, `hash`).
pub mod commands;

pub use self::blueprint::{DEFAULT_STARTER_ROOT_NAME, render_starter_blueprint};
pub use self::commands::{
    CliCommand, CliError, execute_command, format_cli_error_json, parse_cli_args, run_cli_args,
    verify_lmnkp_public_seal_bytes,
};
pub use liminika_platform_process::WindowsSystem32AclEnforcer;
pub use liminika_runtime::{
    DEFAULT_SIMULATION_STEPS, MAX_DDMIN_EVALUATIONS, MAX_DDMIN_STEPS, MAX_SIMULATION_SPACES,
    MAX_SIMULATION_STEPS, PublicSealReport, SimEvent, SimEventKind, SimulationReport,
    SimulationViolation, SimulationViolationKind, build_default_schedule, ddmin_minimize,
    ddmin_minimize_bounded, format_ddmin_map_json, format_ddmin_map_mermaid,
    format_simulation_report_json, format_simulation_report_text, simulate_blueprint_events,
    simulate_lmnk_source, simulate_lmnk_source_with_graph, simulate_verified_package,
    verify_lmnkp_public_seal,
};
