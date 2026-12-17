// name: xtask/src/render/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure write-only Markdown and Mermaid rendering sinks (`ARCHITECTURE_MAP.md` and
//! `VERIFICATION_MAP.md`).
//!
//! Depends strictly on `crate::envelope` and `crate::scanner` (never on `crate::gates`, enforcing
//! an acyclic unidirectional dataflow with zero backflow from rendered diagrams).

pub mod architecture_map;
pub mod benchmarks;
pub mod excision_map;
pub mod verification_map;

pub use self::architecture_map::{
    check_architecture_map_freshness, format_hotspots, render_architecture_map_md,
    render_mermaid_workspace,
};
pub use self::benchmarks::{BenchmarkRenderStatus, check_benchmarks_file, render_benchmarks_file};
pub use self::excision_map::{check_excision_map_freshness, render_excision_map_md};
pub use self::verification_map::{check_verification_map_freshness, render_verification_map_md};
