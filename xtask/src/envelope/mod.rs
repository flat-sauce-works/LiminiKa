// name: xtask/src/envelope/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Normative Static Verification Envelope (`Human > Envelope > System`).
//!
//! Pure declarative `const` definitions only (`0` filesystem I/O, `0` side effects, `0` internal
//! dependencies on `gates/`, `render/`, or `scanner`). Downstream gates and write-only renderers
//! read exclusively from this single boundary gateway.

pub mod invariants;
pub mod policy;
pub mod workspace;

pub use self::invariants::{
    CoverageState, INVARIANT_OBLIGATIONS, InvariantObligation, VerificationAnchor,
};
pub use self::policy::{
    ALLOWED_CLEARANCE_GRANT_FILES, ALLOWED_PURE_LUT_FILES, BINARY_OR_NON_LF_EXTS,
    CANONICAL_SPDX_TOKEN, CI_WORKFLOW_REL_PATH, COPYLEFT_FORBIDDEN_TOKENS,
    COPYLEFT_SCAN_EXCLUDED_PATHS, CORE_DOMAIN_CATEGORIES, CPP_FORMAT_EXTS, DOMAIN_BANNED_COMPOUNDS,
    EXCLUDED_DIR_PREFIXES, EXTERNAL_TOOL_CONTRACTS, ExternalToolContract, FIX_EXCLUDED_DIRS,
    FROZEN_ARCHIVE_PATHS, GLOBAL_BANNED_COMPOUNDS, GLOBAL_BANNED_WORDS, GLOBAL_IGNORE_ALLOWLIST,
    HASH_HEADER_EXTS, HASH_HEADER_NAMES, IGNORE_SCAN_ROOTS, IgnoredTestAllowEntry, MAX_LINE_COLS,
    MAX_PROD_LOC_PER_FILE, REGISTERED_XTASK_GATE_IDS, SLASH_HEADER_EXTS, UNIX_CHECK_TARGET,
};
#[cfg(test)]
pub use self::workspace::LLM_RUNTIME_ISOLATION;
pub use self::workspace::{
    ARCHITECTURE_MAP_REL_PATH, CrateSpec, RuntimeFeatureIsolation, UnsafePolicy,
    VERIFICATION_MAP_REL_PATH, VocabPolicy, WORKSPACE_CRATES, WorkspaceTier,
};
