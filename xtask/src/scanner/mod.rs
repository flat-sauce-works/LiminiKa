// name: xtask/src/scanner/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Generic, zero-dependency conformance inspection primitives.
//!
//! Strictly decoupled from [`crate::envelope`] LiminiKa-specific constitution tables so these
//! scanners (`.gitignore`-driven [`RepoTree`], Rust lexical/item extractors, strict TOML/YAML
//! parsers, two-stage normalized token matchers, pure-Rust SHA-256, and RFC 8259 JSON parsing)
//! remain reusable across downstream workspaces without modification.

pub mod c_header;
pub mod const_extract;
pub mod crypto;
pub mod json;
pub mod manifest;
pub mod polyglot;
pub mod repo_tree;
pub mod rust_ir;
pub mod rust_lex;
pub mod text_match;
pub mod workflow_yaml;

pub use self::c_header::{
    ParsedCStruct, collapse_ws, eval_const_expr, extract_c_define_entries, normalize_c_type,
    parse_c_abi_version_string, parse_c_header_defines, parse_c_structs,
    split_c_decl_type_and_name,
};

pub use self::const_extract::{
    PrefixMinSizeExpr, extract_prefix_pod_min_sizes, extract_rust_const_u64_array,
    extract_rust_enum_variant_count, extract_rust_enum_variants,
};
pub use self::crypto::sha256_hex;
pub use self::json::{JsonValue, parse_json};
pub use self::manifest::{
    TomlValue, parse_ci_job_blocks, parse_deny_toml_policy, parse_manifest_bin_paths,
    parse_manifest_deps, parse_manifest_deps_classified, parse_toml_section_value,
    parse_toml_string_array, parse_toml_table_kv, read_abi_version_hex, read_workspace_msrv,
    read_workspace_version, strip_hash_comments,
};
#[cfg(test)]
pub use self::manifest::{parse_workspace_msrv, parse_workspace_version};
pub use self::polyglot::{scan_polyglot_terminals, scan_public_env_var_surface};
pub use self::repo_tree::{
    ParsedRustFile, RepoTree, collect_all_files, is_excluded_dir_name, rel_posix,
};
#[cfg(test)]
pub use self::repo_tree::{RepoFile, is_test_path};
pub use self::rust_ir::{RustIr, TokKind};
pub use self::rust_lex::{
    contains_exact_ident, is_ident_cont, is_ident_start, iter_idents, line_number_at, read_ident,
    skip_balanced_delim, skip_ws, split_ident_tokens, split_ident_tokens_ordered,
    strip_comments_preserve_lines, strip_literals_preserve_lines, strip_use_statements,
};
pub use self::text_match::{contains_ascii_word_or_token, scan_two_stage_forbidden_line};
pub use self::workflow_yaml::{
    gh_expr_guarantees, is_yaml_block_scalar_header, parse_workflow_yaml, split_yaml_mapping_entry,
    strip_yaml_inline_comment,
};
