// name: adapters/llm/src/pooling/base_prior.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Neutral startup base-prior probes (`startup_prior_probes.txt`) paired with domain-agnostic
//! [`BasePriorProfile`] from `liminika-projection` (`0` external deps, `0` `unsafe`).

pub use liminika_projection::base_prior::BasePriorProfile;

/// Embedded 24-prompt multilingual neutral startup prior probe corpus.
pub const DEFAULT_STARTUP_PRIOR_PROBES_RAW: &str = include_str!("startup_prior_probes.txt");

/// Parses non-empty, non-comment neutral startup prior probes deterministically.
#[must_use]
pub fn default_startup_prior_probes() -> Vec<&'static str> {
    DEFAULT_STARTUP_PRIOR_PROBES_RAW
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect()
}
