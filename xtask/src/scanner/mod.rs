// name: xtask/src/scanner/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic, zero-dependency conformance inspection primitives.
//!
//! Strictly decoupled from [`crate::envelope`] LiminiKa-specific constitution tables so these
//! scanners (`.gitignore`-driven [`RepoTree`], Rust lexical/item extractors, strict TOML/YAML
//! parsers, two-stage normalized token matchers, pure-Rust SHA-256, and RFC 8259 JSON parsing)
//! remain reusable across downstream workspaces without modification.

pub mod crypto;
pub mod json;
pub mod manifest;
pub mod repo_tree;
pub mod rust_ir;
pub mod rust_lex;
pub mod text_match;

pub use self::crypto::sha256_hex;
pub use self::json::{JsonValue, parse_json};
#[cfg(test)]
pub use self::manifest::parse_workspace_version;
pub use self::manifest::{
    TomlValue, parse_ci_job_blocks, parse_deny_toml_policy, parse_manifest_bin_paths,
    parse_manifest_deps, parse_toml_section_value, parse_toml_string_array, parse_toml_table_kv,
    read_abi_version_hex, read_workspace_version, strip_hash_comments,
};
#[cfg(test)]
pub use self::repo_tree::RepoFile;
pub use self::repo_tree::{
    RepoTree, collect_all_files, is_excluded_dir_name, is_test_path, rel_posix, walk_rs_files,
};
pub use self::rust_ir::{RustIr, TokKind};
pub use self::rust_lex::{
    blank_cfg_test_modules, extract_extern_c_fns, extract_non_test_code, extract_test_only_code,
    is_ident_cont, is_ident_start, iter_all_attributes, iter_idents, line_number_at,
    parse_rust_enum_variants, read_ident, skip_ws, split_ident_tokens,
    strip_attributes_preserve_lines, strip_cfg_test_tail,
    strip_comments_and_literals_preserve_tests, strip_comments_preserve_lines,
    strip_literals_preserve_lines,
};
pub use self::text_match::{contains_ascii_word_or_token, scan_two_stage_forbidden_line};
