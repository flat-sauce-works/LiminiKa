// name: xtask/src/render/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure write-only Markdown, Mermaid, and ABI contract IR rendering sinks
//! (`ARCHITECTURE_MAP.md`, `VERIFICATION_MAP.md`, `EXCISION_MAP.md`, `BOUNDARY_CELL_MAP.md`, and
//! `ffi/abi_manifest.json`).
//!
//! Depends strictly on `crate::envelope` and `crate::scanner` (never on `crate::gates`, enforcing
//! an acyclic unidirectional dataflow with zero backflow from rendered diagrams).

pub mod abi_manifest;
pub mod architecture_map;
pub mod benchmarks;
pub mod boundary_cell_map;
pub mod excision_map;
pub mod verification_map;

pub use self::abi_manifest::{check_abi_manifest_freshness, render_abi_manifest_json};
#[cfg(test)]
pub use self::architecture_map::check_architecture_map_freshness;
pub use self::architecture_map::{
    check_architecture_map_freshness_with_tree, format_hotspots, render_architecture_map_md,
    render_mermaid_workspace,
};
pub use self::benchmarks::{BenchmarkRenderStatus, check_benchmarks_file, render_benchmarks_file};
pub use self::boundary_cell_map::{check_boundary_cell_map_freshness, render_boundary_cell_map_md};
pub use self::excision_map::{check_excision_map_freshness, render_excision_map_md};
pub use self::verification_map::{check_verification_map_freshness, render_verification_map_md};
