// name: xtask/src/gates/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Read-only Static Verification Envelope gates driven exclusively by [`crate::envelope`].
//!
//! Enforces the unidirectional workspace DAG, lockfile policy, zero-`std::fs`, `#![no_std]`,
//! zero-float, single-ledger `invariants.rs`, pure LUT isolation, `#![forbid(unsafe_code)]`,
//! audited FFI boundary, clearance confinement, multi-domain vocabulary isolation, copyleft
//! prohibition, global `#[ignore]` allowlist, external-tool CI contracts, and invariant anchor
//! integrity. Strictly independent of [`crate::render`].

mod allowlist;
mod axioms;
mod axioms_ea04;
mod axioms_ea04_scrub;
mod boundary_coverage;
mod boundary_test_index;
mod c_header_parity;
mod constitution;
mod dag;
mod dead_audit;
mod excisions;
mod integrity_audit;
mod passport;
mod polyglot_terminal;
mod purity;
mod purity_metadata;
mod tree_audit;
mod verification;
mod wire_audit;
mod workflow_audit;
mod workflow_ci_parity;

use std::path::Path;

use self::allowlist::{
    check_allowlist_and_semantic_exceptions, check_design_rationale_fk_join,
    check_shadow_guide_and_conformance_fk_join,
};
use self::axioms::check_envelope_axioms;
use self::boundary_coverage::check_external_boundary_coverage;
pub use self::c_header_parity::check_c_header_constant_parity;
use self::constitution::{
    check_confinement_constitution, check_platform_and_app_axiom_guards,
    check_public_error_enums_default_enforcement, check_unsafe_constitution,
};
use self::dag::{
    check_capabilities_and_boundary_roles, check_dependency_dag,
    check_lockfile_per_crate_dep_policy, check_relative_topology_laws,
};
pub use self::dead_audit::run_dead_audit;
use self::excisions::check_excision_tombstones;
pub use self::excisions::query_why_locus;
use self::integrity_audit::{
    check_citation_cff_schema, check_code_integrity_hygiene, check_frozen_archive_integrity,
    check_gitattributes_required_binary_patterns, check_gitignore_required_patterns,
    check_isolated_crate_hygiene, check_public_docs_terminology_and_tone,
};
pub use self::passport::check_single_crate;
use self::passport::check_workspace_passports;
use self::polyglot_terminal::check_polyglot_terminal_boundary;
pub use self::purity::format_integration_test_line_advisory;
use self::purity::{check_active_sources, check_pure_crate_attributes_and_ledgers};
use self::tree_audit::{check_bidirectional_tree_envelope_parity, check_workspace_metadata_parity};
pub use self::verification::check_copyleft_keywords;
use self::verification::run_verification_envelope_checks;
use self::wire_audit::check_wire_and_c_abi_contracts;
use self::workflow_audit::check_workflow_and_ci_parity;
use crate::scanner::RepoTree;

/// Runs all read-only Static Verification Envelope gates across the workspace using a single
/// shared `.gitignore`-driven [`RepoTree`] snapshot and single-pass [`crate::scanner::ParsedRustFile`]
/// cache.
pub fn run_checks_with_tree(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    violations.extend(check_bidirectional_tree_envelope_parity(repo_root, tree));
    violations.extend(check_envelope_axioms(repo_root, tree));
    violations.extend(check_workspace_passports(repo_root));
    violations.extend(check_lockfile_per_crate_dep_policy(repo_root));
    violations.extend(check_dependency_dag(repo_root, tree));
    violations.extend(check_capabilities_and_boundary_roles(repo_root, tree));
    violations.extend(check_relative_topology_laws(repo_root, tree));
    violations.extend(check_pure_crate_attributes_and_ledgers(repo_root, tree));
    violations.extend(check_active_sources(repo_root, tree));
    violations.extend(run_verification_envelope_checks(repo_root, tree));
    violations.extend(check_frozen_archive_integrity(repo_root));
    violations.extend(check_citation_cff_schema(repo_root));
    violations.extend(check_gitignore_required_patterns(repo_root));
    violations.extend(check_gitattributes_required_binary_patterns(repo_root));
    violations.extend(check_unsafe_constitution(repo_root, tree));
    violations.extend(check_confinement_constitution(repo_root, tree));
    violations.extend(check_public_error_enums_default_enforcement(
        repo_root, tree,
    ));
    violations.extend(check_isolated_crate_hygiene(repo_root, tree));
    violations.extend(check_code_integrity_hygiene(repo_root, tree));
    violations.extend(check_public_docs_terminology_and_tone(repo_root, tree));
    violations.extend(check_workspace_metadata_parity(repo_root));
    violations.extend(check_workflow_and_ci_parity(repo_root, tree));
    violations.extend(check_c_header_constant_parity(repo_root));
    violations.extend(check_external_boundary_coverage(repo_root, tree));
    violations.extend(check_wire_and_c_abi_contracts(repo_root, tree));
    violations.extend(check_excision_tombstones(repo_root, tree));
    violations.extend(check_allowlist_and_semantic_exceptions(repo_root, tree));
    violations.extend(check_platform_and_app_axiom_guards(repo_root, tree));
    violations.extend(check_design_rationale_fk_join(repo_root));
    violations.extend(check_shadow_guide_and_conformance_fk_join(repo_root, tree));
    violations.extend(check_polyglot_terminal_boundary(repo_root, tree));
    violations
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::envelope::{
        AbstractionFamily, LLM_RUNTIME_ISOLATION, WORKSPACE_CRATES, WorkspaceTier,
    };
    use crate::render::{check_architecture_map_freshness, check_verification_map_freshness};
    use crate::scanner::{is_test_path, parse_workspace_version};

    use super::dag::{
        RelativeTopologyNode, scan_adapter_lib_feature_gates, scan_disallowed_std_clock_in_source,
        scan_disallowed_std_fs_in_source, scan_disallowed_std_module_in_source,
        scan_disallowed_std_net_in_source, scan_disallowed_std_process_in_source,
        scan_rank2_thin_shell_rank0_cut, validate_relative_topology_edges,
    };
    use super::purity::{
        has_non_test_code_compact, scan_adapter_vocabulary_in_source,
        scan_disallowed_clearance_grant_in_source, scan_disallowed_clippy_allow_in_source,
        scan_disallowed_unsafe_in_source, scan_ffi_boundary_source, scan_float_usage_in_source,
        scan_invariants_ledger_source, scan_llm_runtime_isolation_in_source,
        scan_magic_numbers_in_source, scan_pure_lut_source, scan_pure_vocabulary_in_source,
        scan_raw_cjk_in_source,
    };

    #[test]
    fn workspace_crate_specs_have_unique_ids_and_valid_dag_references() {
        let mut dirs = std::collections::BTreeSet::new();
        let mut pkgs = std::collections::BTreeSet::new();
        let mut nodes = std::collections::BTreeSet::new();
        for spec in WORKSPACE_CRATES {
            assert!(dirs.insert(spec.dir), "duplicate dir {}", spec.dir);
            assert!(
                pkgs.insert(spec.pkg_name),
                "duplicate pkg {}",
                spec.pkg_name
            );
            assert!(
                nodes.insert(spec.node_id),
                "duplicate node {}",
                spec.node_id
            );
            assert!(spec.has_lib || spec.has_bin, "{} needs target", spec.dir);
        }
        for spec in WORKSPACE_CRATES {
            for &dep in spec.allowed_internal_deps {
                let target = WORKSPACE_CRATES
                    .iter()
                    .find(|c| c.pkg_name == dep)
                    .unwrap_or_else(|| panic!("unknown internal dep `{dep}` in {}", spec.dir));
                if spec.tier == WorkspaceTier::CoreRuntime {
                    assert_eq!(
                        target.tier,
                        WorkspaceTier::CoreRuntime,
                        "core crate {} must never depend on non-core crate {}",
                        spec.dir,
                        target.dir
                    );
                }
            }
        }
    }

    #[test]
    fn magic_number_gate_rejects_raw_literals_numeric_consts_and_floats() {
        let bad_cases = [
            ("let x = 2u8;", "2u8"),
            ("let y = val >> 2;", "2"),
            ("struct S { buf: [u8; 16] }", "16"),
            ("let mask = 0xFFu8;", "0xFFu8"),
            ("let bits = 0b10;", "0b10"),
            ("const HIDDEN_KNOB: u8 = 1;", "HIDDEN_KNOB"),
            ("pub const FLOOR: usize = 0;", "FLOOR"),
            ("const LUT: [u16; 4] = [0, 1, 1, 1];", "LUT"),
            ("fn bad(x: f32) -> f64 { 0.5 }", "f32"),
            ("let ratio = 1.5;", "1.5"),
        ];
        for (src, needle) in bad_cases {
            let hits =
                scan_magic_numbers_in_source(src, "substrate/abstraction/kernel/src/demo.rs");
            assert!(
                !hits.is_empty() && hits.iter().any(|h| h.contains(needle)),
                "expected violation containing `{needle}` for `{src}`, got: {hits:?}"
            );
        }
    }

    #[test]
    fn magic_number_gate_allows_whitelisted_identities_const_generics_attrs_and_tests() {
        let clean = r#"
// Comment with numbers: 16 bytes, 128 Q0.7, 0xFF, 3.14159
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct Bank<const N: usize> {
    pub items: [u8; N],
}

impl<const N: usize> Bank<N> {
    pub const fn step(self, x: usize) -> usize {
        let _msg = "literal 42 and 0xFF inside string";
        (x >> 0) + 1usize + 0x1 + 0b1
    }
}

#[cfg(test)]
mod tests {
    const TEST_MAGIC: u8 = 42;
    #[test]
    fn ok() {
        assert_eq!(TEST_MAGIC, 42);
    }
}
"#;
        let hits = scan_magic_numbers_in_source(clean, "substrate/abstraction/core/src/clean.rs");
        assert!(hits.is_empty(), "unexpected false positives: {hits:?}");
    }

    #[test]
    fn pure_lut_gate_allows_documented_tables_and_rejects_fn_or_floats() {
        let valid_lut = concat!(
            "/// Pure CRC32 slice-16 lookup table.\n",
            "pub(crate) const TABLE: [u32; 4] = [0, 1, 2, 3];\n",
        );
        assert!(
            scan_pure_lut_source(valid_lut, "substrate/abstraction/core/src/crc32_lut.rs")
                .is_empty()
        );

        let bad_fn = concat!(
            "/// Table.\n",
            "pub const T: [u32; 2] = [0, 1];\n",
            "pub fn sneak_logic(x: u32) -> u32 { x + 42 }\n",
        );
        let hits = scan_pure_lut_source(bad_fn, "substrate/abstraction/core/src/crc32_lut.rs");
        assert!(hits.iter().any(|h| h.contains("Pure LUT gate")));

        let bad_float = "/// Bad.\npub const T: [f32; 2] = [0.0, 1.0];\n";
        let fhits = scan_pure_lut_source(bad_float, "substrate/abstraction/core/src/crc32_lut.rs");
        assert!(fhits.iter().any(|h| h.contains("Zero-float gate")));
    }

    #[test]
    fn forbid_unsafe_and_clearance_confinement_gates_work() {
        let bad_block = "pub fn f() { unsafe { core::hint::unreachable_unchecked(); } }\n";
        let hits = scan_disallowed_unsafe_in_source(
            bad_block,
            "substrate/abstraction/core/src/container.rs",
        );
        assert!(hits.iter().any(|h| h.contains("Unsafe prohibition gate")));

        for bad_attr in [
            "#![allow(unsafe_code)]\npub fn f() {}\n",
            "#[allow(dead_code, unsafe_code)]\npub fn f() {}\n",
            "#[expect(unsafe_code)]\npub fn f() {}\n",
            "#[expect(dead_code, rustc::unsafe_code)]\npub fn f() {}\n",
            "#[cfg_attr(all(), allow(dead_code, unsafe_code))]\npub fn f() {}\n",
        ] {
            let ahits = scan_disallowed_unsafe_in_source(
                bad_attr,
                "substrate/abstraction/core/src/container.rs",
            );
            assert!(
                ahits.iter().any(|h| h.contains("unsafe_code")),
                "expected unsafe_code override violation for `{bad_attr}`, got: {ahits:?}"
            );
        }

        let good_forbid = "#![forbid(unsafe_code)]\npub fn f() {}\n";
        assert!(
            scan_disallowed_unsafe_in_source(good_forbid, "substrate/abstraction/core/src/lib.rs")
                .is_empty()
        );

        let bad_grant = concat!(
            "pub fn forge(r: &PolicyEvalReport, v: u8) {\n",
            "    let _ = Clearance::<Action, _>::mint_verified(r, true, v);\n",
            "}\n",
        );
        let ghits = scan_disallowed_clearance_grant_in_source(
            bad_grant,
            "substrate/abstraction/core/src/trace_bank.rs",
        );
        assert!(
            ghits
                .iter()
                .any(|h| h.contains("Clearance confinement gate"))
        );

        let bad_match_verified = concat!(
            "pub fn forge_link(a: &ChannelFace, b: &ChannelFace, p: &JunctionPolicy) {\n",
            "    if let Some(link) = match_verified(a, b, p) {\n",
            "        let _ = link.mint_commit_clearance(p);\n",
            "    }\n",
            "}\n",
        );
        let mhits = scan_disallowed_clearance_grant_in_source(
            bad_match_verified,
            "substrate/interpretation/runtime/src/fake.rs",
        );
        assert!(mhits.iter().any(|h| h.contains("`match_verified`")));
        assert!(mhits.iter().any(|h| h.contains("`mint_commit_clearance`")));

        let bad_ret_clearance = concat!(
            "pub fn launder(c: Clearance<Commit, JunctionMatchInfo>) -> Clearance<Commit, JunctionMatchInfo> {\n",
            "    c\n",
            "}\n",
        );
        let rhits = scan_disallowed_clearance_grant_in_source(
            bad_ret_clearance,
            "substrate/interpretation/codec/src/fake.rs",
        );
        assert!(
            rhits
                .iter()
                .any(|h| h.contains("returning `Clearance<Action|Commit>`"))
        );

        let ok_observed_ret = concat!(
            "pub fn wrap(u: Unclassified<u8>) -> Result<Clearance<Observed, u8>, Unclassified<u8>> {\n",
            "    u.classify(Lacuna::Interior)\n",
            "}\n",
        );
        assert!(
            scan_disallowed_clearance_grant_in_source(
                ok_observed_ret,
                "substrate/interpretation/codec/src/ok.rs",
            )
            .is_empty()
        );

        let bad_host = "use crate::host::AnchorPager;\npub fn f() {}\n";
        let hhits =
            scan_llm_runtime_isolation_in_source(bad_host, "adapters/llm/src/kernel_adapter.rs");
        assert!(hhits.iter().any(|h| h.contains("Adapter isolation gate")));

        let adapter_ok = "// Apply RoPE token steering with head_dim.\npub fn rope_step() {}\n";
        assert!(
            scan_adapter_vocabulary_in_source(adapter_ok, "adapters/llm/src/kernel_adapter.rs")
                .is_empty()
        );
        let adapter_bad = "// Prevent hallucination in Meta-OS.\npub fn bad() {}\n";
        assert!(
            scan_adapter_vocabulary_in_source(adapter_bad, "adapters/llm/src/kernel_adapter.rs")
                .len()
                >= 2
        );
    }

    #[test]
    fn invariants_ledger_requires_doc_comments_and_forbids_floats() {
        let missing_doc = "pub const MAX_PORTS: usize = 16;\n";
        let hits = scan_invariants_ledger_source(
            missing_doc,
            "substrate/abstraction/core/src/invariants.rs",
        );
        assert_eq!(hits.len(), 1);
        assert!(hits[0].contains("MAX_PORTS"));

        let float_in_ledger = "/// Bad float.\npub const EPS: f32 = 0.05;\n";
        let fhits = scan_invariants_ledger_source(
            float_in_ledger,
            "substrate/abstraction/core/src/invariants.rs",
        );
        assert!(fhits.iter().any(|h| h.contains("f32")));
        assert!(fhits.iter().any(|h| h.contains("0.05")));
    }

    #[test]
    fn vocabulary_gate_blocks_multi_domain_terms_and_allows_os_core_terms() {
        let bad = concat!(
            "// Computes next token probability for persona prompt with head_dim.\n",
            "pub struct ActionToken;\n",
            "pub fn apply_rope(logits: &[u8]) {}\n",
            "// Avoid gold pheromone hallucination in Meta-OS kv_cache.\n",
            "// Reject cuda vram tensor onnx lora finetune perplexity chatml.\n",
            "// Reject websocket grpc graphql tcp udp tls dns oauth jwt socket rest_api.\n",
            "// Reject sqlite postgres mysql redis mongodb rocksdb lmdb duckdb parquet.\n",
            "// Reject tauri electron webview webgl wgpu vulkan opengl vrm gltf sprite shader mascot.\n",
            "// Reject docker kubernetes kafka rabbitmq tokio async_std reqwest.\n",
        );
        let hits = scan_pure_vocabulary_in_source(bad, "substrate/abstraction/core/src/bad.rs");
        for expected in [
            "token",
            "persona",
            "prompt",
            "head_dim",
            "rope",
            "logits",
            "gold",
            "pheromone",
            "hallucination",
            "meta-os",
            "kv_cache",
            "cuda",
            "vram",
            "tensor",
            "onnx",
            "lora",
            "finetune",
            "perplexity",
            "chatml",
            "websocket",
            "grpc",
            "graphql",
            "tcp",
            "udp",
            "tls",
            "dns",
            "oauth",
            "jwt",
            "socket",
            "rest_api",
            "sqlite",
            "postgres",
            "mysql",
            "redis",
            "mongodb",
            "rocksdb",
            "lmdb",
            "duckdb",
            "parquet",
            "tauri",
            "electron",
            "webview",
            "webgl",
            "wgpu",
            "vulkan",
            "opengl",
            "vrm",
            "gltf",
            "sprite",
            "shader",
            "mascot",
            "docker",
            "kubernetes",
            "kafka",
            "rabbitmq",
            "tokio",
            "async_std",
            "reqwest",
        ] {
            assert!(
                hits.iter().any(|h| h.contains(expected)),
                "expected `{expected}` violation, got: {hits:?}"
            );
        }

        // Legitimate OS/core/stdlib terms must never trigger false positives.
        let clean = concat!(
            "// Pure domain-agnostic host port channel table index store frame window.\n",
            "// Handles source.lmnk, Mermaid/HTML escaping, category, liminal, heartbeat, ",
            "synchronize, chr, and BTreeSet stream reaction with unity gain.\n",
            "pub fn compose_slots(sig: u32) -> u32 { sig }\n",
        );
        assert!(
            scan_pure_vocabulary_in_source(clean, "substrate/abstraction/core/src/ok.rs")
                .is_empty(),
            "unexpected false positive on clean OS core vocabulary"
        );

        // Two-stage normalized forbidden variants must be blocked in both core and adapter source.
        for bad_var in [
            concat!("// ", "ev", "er_gr", "een"),
            concat!("// ", "ev", "er-gr", "een"),
            concat!("// ", "EV", "ER GR", "EEN"),
            concat!("pub struct ", "Eg", "oNet;"),
            concat!("pub fn ", "eg", "o_state() {}"),
            concat!("// ", "E.G", ".O"),
            concat!("// ", "Presence_", "Anchor"),
            concat!("// load avatar", ".chr"),
        ] {
            assert!(
                !scan_pure_vocabulary_in_source(bad_var, "substrate/abstraction/core/src/v.rs")
                    .is_empty(),
                "expected core normalized vocab violation for `{bad_var}`"
            );
            assert!(
                !scan_adapter_vocabulary_in_source(bad_var, "adapters/llm/src/v.rs").is_empty(),
                "expected adapter normalized vocab violation for `{bad_var}`"
            );
        }
    }

    #[test]
    fn raw_cjk_gate_rejects_cjk_and_allows_ascii_and_math() {
        assert_eq!(scan_raw_cjk_in_source("// \u{3042}\n", "a.rs").len(), 1);
        assert_eq!(
            scan_raw_cjk_in_source("let s = \"\u{6771}\";\n", "b.rs").len(),
            1
        );
        assert!(
            scan_raw_cjk_in_source("// math: \u{2014} \u{00D7} \u{2264}\n", "ok.rs").is_empty()
        );
    }

    #[test]
    fn ffi_boundary_gate_enforces_safety_comments_and_bans_c_void_and_floats() {
        let good = concat!(
            "#[allow(unsafe_code)]\n",
            "pub unsafe fn ok(p: *const u32) -> u32 {\n",
            "    // SAFETY: Caller guarantees valid pointer.\n",
            "    unsafe { *p }\n",
            "}\n",
        );
        assert!(
            scan_ffi_boundary_source(good, "substrate/interpretation/ffi/src/lib.rs").is_empty()
        );

        let bad = concat!(
            "#![allow(unsafe_code)]\n",
            "use core::ffi::c_void;\n",
            "#[allow(clippy::all)]\n",
            "pub unsafe fn bad(p: *const c_void) -> f32 {\n",
            "    let _ = unsafe { p.cast::<u8>().read() };\n",
            "    1.0\n",
            "}\n",
        );
        let hits = scan_ffi_boundary_source(bad, "substrate/interpretation/ffi/src/bad.rs");
        assert!(hits.iter().any(|h| h.contains("c_void")));
        assert!(hits.iter().any(|h| h.contains("#![allow(unsafe_code)]")));
        assert!(hits.iter().any(|h| h.contains("SAFETY:")));
        assert!(hits.iter().any(|h| h.contains("Zero-float gate")));

        // Clippy allow/expect gate applies uniformly to substrate/interpretation/ffi as well.
        let clippy_hits =
            scan_disallowed_clippy_allow_in_source(bad, "substrate/interpretation/ffi/src/bad.rs");
        assert!(clippy_hits.iter().any(|h| h.contains("allow(clippy::")));
    }

    #[test]
    fn lexical_hardening_catches_trailing_dot_floats_and_allows_methods_ranges_tuples() {
        for bad in ["let a = 1.;", "let b = 0. + 1.;", "let c = (0.);"] {
            let fhits = scan_float_usage_in_source(bad, "substrate/abstraction/kernel/src/demo.rs");
            assert!(
                !fhits.is_empty(),
                "expected trailing-dot float violation for `{bad}`"
            );
            let mhits =
                scan_magic_numbers_in_source(bad, "substrate/abstraction/kernel/src/demo.rs");
            assert!(
                !mhits.is_empty(),
                "expected magic-number float violation for `{bad}`"
            );
        }
        let clean = concat!(
            "pub fn ok(t: ((u32, u32), u32)) -> u32 {\n",
            "    let _bytes = 0u32.to_le_bytes();\n",
            "    let _m = 0.to_le_bytes();\n",
            "    for _ in 0..1 {}\n",
            "    for _ in 0..=1 {}\n",
            "    t.0.1 + t.1\n",
            "}\n",
        );
        assert!(
            scan_float_usage_in_source(clean, "substrate/abstraction/kernel/src/ok.rs").is_empty(),
            "unexpected float false positive on method/range/tuple"
        );
        assert!(
            scan_magic_numbers_in_source(clean, "substrate/abstraction/kernel/src/ok.rs")
                .is_empty(),
            "unexpected magic-number false positive on method/range/tuple"
        );
    }

    #[test]
    fn lexical_hardening_catches_clippy_allow_comment_spoof_multiline_unsafe_and_block_comments() {
        for bad in [
            "#[allow(clippy::too_many_arguments)]\npub fn f() {}\n",
            "#![allow(clippy::all)]\npub fn f() {}\n",
            "#[allow(\n    dead_code,\n    clippy::needless_return\n)]\npub fn f() {}\n",
            "#[cfg_attr(not(test), allow(clippy::unwrap_used))]\npub fn f() {}\n",
        ] {
            let hits = scan_disallowed_clippy_allow_in_source(
                bad,
                "substrate/interpretation/runtime/src/demo.rs",
            );
            assert!(
                hits.iter().any(|h| h.contains("allow(clippy::")),
                "expected clippy allow violation for `{bad}`"
            );
        }
        let ok_clippy = concat!(
            "// #[allow(clippy::all)]\n",
            "#[deny(clippy::all)]\n",
            "pub fn f() -> &'static str { \"#[allow(clippy::all)]\" }\n",
            "#[cfg(test)]\nmod tests {\n    #[allow(clippy::all)]\n    fn t() {}\n}\n",
        );
        assert!(
            scan_disallowed_clippy_allow_in_source(
                ok_clippy,
                "substrate/interpretation/runtime/src/ok.rs"
            )
            .is_empty()
        );

        assert!(!has_non_test_code_compact(
            "// #![no_std]\npub fn f() {}\n",
            "#![no_std]"
        ));
        assert!(!has_non_test_code_compact(
            "/* #![no_std] */\npub fn f() {}\n",
            "#![no_std]"
        ));
        assert!(has_non_test_code_compact(
            "#![ no_std ]\npub fn f() {}\n",
            "#![no_std]"
        ));

        let multiline_unsafe = concat!(
            "#[allow(unsafe_code)]\n",
            "pub unsafe fn bad(p: *const u32) -> u32 {\n",
            "    unsafe\n",
            "    {\n",
            "        *p\n",
            "    }\n",
            "}\n",
        );
        let uhits =
            scan_ffi_boundary_source(multiline_unsafe, "substrate/interpretation/ffi/src/bad.rs");
        assert!(uhits.iter().any(|h| h.contains("SAFETY:")));

        let block_spoof = concat!(
            "/* sneaky */ pub const HIDDEN: u8 = 5;\n",
            "/* block doc */\n",
            "pub const ALSO_HIDDEN: u8 = 6;\n",
        );
        let lhits = scan_invariants_ledger_source(
            block_spoof,
            "substrate/abstraction/kernel/src/invariants.rs",
        );
        assert!(lhits.iter().any(|h| h.contains("HIDDEN")));
        assert!(lhits.iter().any(|h| h.contains("ALSO_HIDDEN")));
    }

    #[test]
    fn lexical_hardening_narrows_phase_field_catches_braced_fs_and_fails_closed_on_missing_map() {
        let ok_phase = "// Computes phase field delta cleanly.\npub fn f() {}\n";
        assert!(
            scan_pure_vocabulary_in_source(ok_phase, "substrate/abstraction/core/src/ok.rs")
                .is_empty()
        );
        assert!(scan_adapter_vocabulary_in_source(ok_phase, "adapters/llm/src/ok.rs").is_empty());

        let sneaky_phase =
            "// Computes phase field inside a second spatial field.\npub fn f() {}\n";
        assert_eq!(
            scan_pure_vocabulary_in_source(sneaky_phase, "substrate/abstraction/core/src/bad.rs")
                .len(),
            1
        );
        assert_eq!(
            scan_adapter_vocabulary_in_source(sneaky_phase, "adapters/llm/src/bad.rs").len(),
            1
        );

        for bad_fs in [
            "use std::{fs};\n",
            "use std::{io, fs::File};\n",
            "use std::{\n    io,\n    fs,\n};\n",
            "fn f() { let _ = std :: fs :: read(\"a\"); }\n",
        ] {
            let fshits = scan_disallowed_std_fs_in_source(
                bad_fs,
                "substrate/interpretation/runtime/src/bad.rs",
                "substrate/interpretation/runtime",
            );
            assert!(
                !fshits.is_empty(),
                "expected zero-fs violation for `{bad_fs}`"
            );
        }
        assert!(
            scan_disallowed_std_fs_in_source(
                "use std::{io, path::Path};\nlet fs = 1;\n",
                "substrate/interpretation/runtime/src/ok.rs",
                "substrate/interpretation/runtime"
            )
            .is_empty()
        );

        let fake_root = Path::new("/tmp/tests/LiminiKa");
        assert!(!is_test_path(
            fake_root,
            &fake_root.join("substrate/abstraction/kernel/src/tests.rs")
        ));
        assert!(!is_test_path(
            fake_root,
            &fake_root.join("substrate/abstraction/kernel/src/lib.rs")
        ));
        assert!(is_test_path(
            fake_root,
            &fake_root.join("substrate/abstraction/kernel/tests/unit.rs")
        ));

        let ok_lib = concat!(
            "#[cfg(feature=\"runtime\")]\n",
            "pub mod runtime_adapter;\n",
            "#[cfg(feature = \"runtime\")]\n",
            "pub use liminika_runtime as rt;\n",
        );
        assert!(
            scan_adapter_lib_feature_gates(
                ok_lib,
                "adapters/llm/src/lib.rs",
                &LLM_RUNTIME_ISOLATION
            )
            .is_empty()
        );
        let bad_lib = "pub mod runtime_adapter;\npub use liminika_runtime as rt;\n";
        assert_eq!(
            scan_adapter_lib_feature_gates(
                bad_lib,
                "adapters/llm/src/lib.rs",
                &LLM_RUNTIME_ISOLATION
            )
            .len(),
            2
        );
        let crossed_lib = concat!(
            "#[cfg(feature = \"runtime\")]\n",
            "pub mod runtime_adapter;\n",
            "pub use liminika_runtime as rt;\n",
        );
        assert_eq!(
            scan_adapter_lib_feature_gates(
                crossed_lib,
                "adapters/llm/src/lib.rs",
                &LLM_RUNTIME_ISOLATION
            )
            .len(),
            1
        );

        let missing_hits = check_architecture_map_freshness(Path::new(
            "nonexistent_dir_for_missing_arch_map_test",
        ));
        assert_eq!(missing_hits.len(), 1);
        assert!(missing_hits[0].contains("missing"));

        let missing_ver =
            check_verification_map_freshness(Path::new("nonexistent_dir_for_missing_ver_map_test"));
        assert_eq!(missing_ver.len(), 1);
        assert!(missing_ver[0].contains("missing"));

        let expect_clippy = "#[expect(clippy::too_many_arguments)]\npub fn f() {}\n";
        assert_eq!(
            scan_disallowed_clippy_allow_in_source(
                expect_clippy,
                "substrate/abstraction/core/src/bad.rs"
            )
            .len(),
            1
        );
        let multi_unsafe = "#![allow(dead_code, unsafe_code)]\npub fn f() {}\n";
        assert!(
            scan_ffi_boundary_source(multi_unsafe, "substrate/interpretation/ffi/src/lib.rs")
                .iter()
                .any(|v| v.contains("unsafe_code"))
        );
        let multiline_attr_const = concat!(
            "/// Well-documented invariant constant.\n",
            "/// .\n",
            "#[cfg(\n",
            "    all()\n",
            ")]\n",
            "pub const OK_CONST: u8 = 4;\n",
        );
        assert!(
            scan_invariants_ledger_source(
                multiline_attr_const,
                "substrate/abstraction/kernel/src/invariants.rs"
            )
            .is_empty()
        );

        // Workspace version extraction reads [workspace.package] without hardcoding releases.
        let sample_toml = "[workspace]\nmembers = []\n\n[workspace.package]\nversion = \"0.9.0\"\n";
        assert_eq!(
            parse_workspace_version(sample_toml).as_deref(),
            Some("0.9.0")
        );
    }

    #[test]
    fn positive_control_dag_manifest_parser_catches_disallowed_reverse_edge() {
        let bad_core_toml = r#"
[package]
name = "liminika-runtime"
version = "0.8.0"

[dependencies]
liminika-liminal = { path = "../liminal", version = "0.8.0" }
liminika-kernel = { path = "../kernel", version = "0.8.0" }
liminika-core = { path = "../core", version = "0.8.0" }
liminika-llm = { path = "../../adapters/llm", version = "0.8.0" }
"#;
        let host_spec = WORKSPACE_CRATES
            .iter()
            .find(|c| c.pkg_name == "liminika-runtime")
            .expect("host spec");
        let deps = crate::scanner::parse_manifest_deps(bad_core_toml);
        let disallowed: Vec<String> = deps
            .into_iter()
            .filter(|(_, name, _)| {
                !host_spec.allowed_internal_deps.contains(&name.as_str())
                    && !host_spec.allowed_external_deps.contains(&name.as_str())
            })
            .map(|(_, name, _)| name)
            .collect();
        assert_eq!(disallowed, vec!["liminika-llm".to_string()]);
    }

    #[test]
    fn positive_and_negative_controls_for_boundary_role_topology_and_std_net_air_gap() {
        // 1. substrate/interpretation/runtime (Interpretation) injecting `use std::net::TcpStream;` MUST FAIL.
        let host_net = "use std::net::TcpStream;\npub fn leak() {}\n";
        let host_hits = scan_disallowed_std_net_in_source(
            host_net,
            "substrate/interpretation/runtime/src/leak.rs",
            "substrate/interpretation/runtime",
        );
        assert!(
            host_hits.iter().any(|v| v.contains("std::net")),
            "expected std::net violation in substrate/interpretation/runtime, got: {host_hits:?}"
        );
        let host_braced = "use std::{io, net::SocketAddr};\npub fn leak() {}\n";
        assert!(
            !scan_disallowed_std_net_in_source(
                host_braced,
                "substrate/interpretation/runtime/src/leak.rs",
                "substrate/interpretation/runtime"
            )
            .is_empty()
        );

        // 2. Non-transport module inside platform/net/src/ injecting std::net MUST FAIL.
        let net_endpoint_leak = "use std::net::TcpStream;\npub fn parse() {}\n";
        let net_spec = WORKSPACE_CRATES
            .iter()
            .find(|c| c.dir == "platform/net")
            .expect("platform/net spec");
        assert!(
            !net_spec
                .allowed_std_net_src_files
                .contains(&"platform/net/src/endpoint.rs")
        );
        assert!(
            net_spec
                .allowed_std_net_src_files
                .contains(&"platform/net/src/transport.rs")
        );
        let endpoint_hits = scan_disallowed_std_net_in_source(
            net_endpoint_leak,
            "platform/net/src/endpoint.rs",
            "platform/net",
        );
        assert!(
            endpoint_hits.iter().any(|v| v.contains("std::net")),
            "expected std::net air-gap violation in non-transport net file, got: {endpoint_hits:?}"
        );

        // 3. Interpretation crate adapters/llm has 0 allowed std::fs files; injecting `use std::fs;` MUST FAIL.
        let llm_spec = WORKSPACE_CRATES
            .iter()
            .find(|c| c.dir == "adapters/llm")
            .expect("adapters/llm spec");
        assert!(llm_spec.allowed_std_fs_src_files.is_empty());
        assert!(
            !llm_spec
                .allowed_std_fs_src_files
                .contains(&"adapters/llm/src/packer.rs")
        );
        let packer_fs = "use std::fs;\npub fn sneak() { let _ = fs::read(\"x\"); }\n";
        let packer_hits = scan_disallowed_std_module_in_source(
            packer_fs,
            "adapters/llm/src/packer.rs",
            "adapters/llm",
            "fs",
            "Boundary-role Interpretation std::fs gate",
        );
        assert!(
            packer_hits.iter().any(|v| v.contains("std::fs")),
            "expected Interpretation std::fs violation in packer.rs, got: {packer_hits:?}"
        );

        // 4. Reverse dependency from crates/* (Abstraction/Interpretation) -> apps/liminika/llama MUST FAIL.
        let bad_core_to_bridge = r#"
[package]
name = "liminika-kernel"
version = "0.8.0"

[dependencies]
liminika-liminal = { path = "../liminal", version = "0.8.0" }
liminika-bridge-llama = { path = "../../apps/liminika/llama", version = "0.8.0" }
"#;
        let kernel_spec = WORKSPACE_CRATES
            .iter()
            .find(|c| c.pkg_name == "liminika-kernel")
            .expect("kernel spec");
        let deps = crate::scanner::parse_manifest_deps(bad_core_to_bridge);
        let disallowed: Vec<String> = deps
            .into_iter()
            .filter(|(_, name, _)| !kernel_spec.allowed_internal_deps.contains(&name.as_str()))
            .map(|(_, name, _)| name)
            .collect();
        assert_eq!(disallowed, vec!["liminika-bridge-llama".to_string()]);
    }

    #[test]
    fn positive_and_negative_controls_for_default_deny_capabilities_and_relative_topology() {
        // 1. Default-Deny std::time gate catches Instant/SystemTime/UNIX_EPOCH/wildcard/bare
        //    imports while allowing pure value-type std::time::Duration and #[cfg(test)] clocks.
        for bad_clock in [
            "use std::time::{Duration, Instant};\npub fn f() {}\n",
            "use std::{io, time::Instant};\npub fn f() {}\n",
            "use std::time::SystemTime;\npub fn f() {}\n",
            "use std::time::UNIX_EPOCH;\npub fn f() {}\n",
            "use std::time::*;\npub fn f() {}\n",
            "use std::time;\npub fn f() {}\n",
            "pub fn now() { let _ = std::time::Instant::now(); }\n",
        ] {
            let hits = scan_disallowed_std_clock_in_source(
                bad_clock,
                "apps/liminika/llama/src/client.rs",
                "apps/liminika/llama",
            );
            assert!(
                hits.iter()
                    .any(|v| v.contains("Default-Deny std::time gate")),
                "expected std::time clock violation for `{bad_clock}`, got: {hits:?}"
            );
        }

        let clean_clock = concat!(
            "use std::time::Duration;\n",
            "use std::{io, time::Duration as Dur};\n",
            "use std::time::{Duration as Timeout};\n",
            "pub fn wait() -> Duration { Duration::from_millis(1) }\n",
            "#[cfg(test)]\n",
            "mod tests {\n",
            "    use std::time::Instant;\n",
            "    fn t() { let _ = Instant::now(); }\n",
            "}\n",
        );
        let clean_clock_hits = scan_disallowed_std_clock_in_source(
            clean_clock,
            "apps/liminika/llama/src/client.rs",
            "apps/liminika/llama",
        );
        assert!(
            clean_clock_hits.is_empty(),
            "unexpected std::time false positive: {clean_clock_hits:?}"
        );

        // 2. Default-Deny std::process gate catches Command/exit/braced imports in prod code
        //    while ignoring #[cfg(test)] blocks.
        for bad_proc in [
            "use std::process::Command;\npub fn f() { let _ = Command::new(\"sh\"); }\n",
            "use std::{io, process::exit};\npub fn f() { exit(1); }\n",
            "pub fn pid() -> u32 { std::process::id() }\n",
        ] {
            let hits = scan_disallowed_std_process_in_source(
                bad_proc,
                "apps/liminika/llama/src/transport.rs",
                "apps/liminika/llama",
            );
            assert!(
                hits.iter()
                    .any(|v| v.contains("Default-Deny std::process gate")),
                "expected std::process violation for `{bad_proc}`, got: {hits:?}"
            );
        }
        let clean_proc = concat!(
            "pub fn pure() -> u32 { 0 }\n",
            "#[cfg(test)]\n",
            "mod tests {\n",
            "    use std::process::Command;\n",
            "    fn t() { let _ = Command::new(\"true\"); }\n",
            "}\n",
        );
        assert!(
            scan_disallowed_std_process_in_source(
                clean_proc,
                "apps/liminika/llama/src/transport.rs",
                "apps/liminika/llama",
            )
            .is_empty()
        );

        // 3. Relative Topology Law R1: orthogonal Rank 0 domains cannot depend directly on each
        //    other without a Rank 1 Interpretation gateway; same-domain Rank 0 edges PASS.
        let nodes = [
            RelativeTopologyNode {
                pkg_name: "liminika-liminal",
                rank: 0,
                abstraction_family: Some(AbstractionFamily::CoreBoundary),
            },
            RelativeTopologyNode {
                pkg_name: "liminika-kernel",
                rank: 0,
                abstraction_family: Some(AbstractionFamily::CoreBoundary),
            },
            RelativeTopologyNode {
                pkg_name: "liminika-projection",
                rank: 0,
                abstraction_family: Some(AbstractionFamily::ProjectionMath),
            },
            RelativeTopologyNode {
                pkg_name: "liminika-runtime",
                rank: 1,
                abstraction_family: None,
            },
            RelativeTopologyNode {
                pkg_name: "liminika-llm",
                rank: 1,
                abstraction_family: None,
            },
            RelativeTopologyNode {
                pkg_name: "liminika-platform-fs",
                rank: 2,
                abstraction_family: None,
            },
        ];
        assert!(
            validate_relative_topology_edges(
                &nodes,
                &[
                    ("liminika-kernel", "liminika-liminal"),
                    ("liminika-llm", "liminika-kernel"),
                    ("liminika-llm", "liminika-projection"),
                    ("liminika-platform-fs", "liminika-runtime"),
                ],
            )
            .is_empty()
        );

        let r3_hits =
            validate_relative_topology_edges(&nodes, &[("liminika-llm", "liminika-platform-fs")]);
        assert!(
            r3_hits.iter().any(|v| v.contains("Law R3")),
            "expected Law R3 rank-inversion violation with zero exceptions, got: {r3_hits:?}"
        );

        let r1_hits =
            validate_relative_topology_edges(&nodes, &[("liminika-projection", "liminika-kernel")]);
        assert!(
            r1_hits.iter().any(|v| v.contains("Law R1")),
            "expected Law R1 orthogonal Rank 0 violation, got: {r1_hits:?}"
        );

        // 4. Relative Topology Law R2: Rank 2 thin-shell cannot cut directly into Rank 0 crates.
        let rank0_idents = [
            "liminika_liminal",
            "liminika_kernel",
            "liminika_core",
            "liminika_projection",
        ];
        let bad_r2 = "use liminika_kernel::step_kernel;\npub fn send() {}\n";
        let r2_hits = scan_rank2_thin_shell_rank0_cut(
            bad_r2,
            "apps/liminika/llama/src/transport.rs",
            &rank0_idents,
        );
        assert!(
            r2_hits
                .iter()
                .any(|v| v.contains("Law R2") && v.contains("liminika_kernel")),
            "expected Law R2 thin-shell violation, got: {r2_hits:?}"
        );
        let clean_r2 = "use crate::client::LoopbackTransport;\npub fn send() {}\n";
        assert!(
            scan_rank2_thin_shell_rank0_cut(
                clean_r2,
                "apps/liminika/llama/src/transport.rs",
                &rank0_idents,
            )
            .is_empty()
        );

        // 5. Relative Topology Law R3: unauthorized Rank 1 -> Rank 2 upward inversion MUST FAIL.
        let r3_hits = validate_relative_topology_edges(
            &nodes,
            &[("liminika-runtime", "liminika-platform-fs")],
        );
        assert!(
            r3_hits
                .iter()
                .any(|v| v.contains("Law R3") && v.contains("liminika-runtime")),
            "expected Law R3 upward rank inversion violation, got: {r3_hits:?}"
        );

        // 6. Module-level fractal rank split inside Realization crates (thin-shell R2 vs logic R1).
        let net_spec = WORKSPACE_CRATES
            .iter()
            .find(|c| c.pkg_name == "liminika-platform-net")
            .expect("platform/net spec");
        assert_eq!(net_spec.crate_rank(), Some(2));
        assert_eq!(
            net_spec.module_rank("platform/net/src/transport.rs"),
            Some(2)
        );
        assert_eq!(
            net_spec.module_rank("platform/net/src/endpoint.rs"),
            Some(1)
        );
    }

    #[test]
    fn platform_crates_enforce_per_crate_external_dep_allowlists_and_zero_runtime_dev_deps() {
        let platform_specs: Vec<_> = WORKSPACE_CRATES
            .iter()
            .filter(|c| c.tier == WorkspaceTier::Platform)
            .collect();
        assert_eq!(platform_specs.len(), 4);

        for spec in &platform_specs {
            assert_eq!(
                spec.allowed_internal_deps,
                &["liminika-codec"],
                "platform crate {} must depend strictly on liminika-codec",
                spec.dir
            );
            if spec.pkg_name == "liminika-platform-crypto" {
                assert_eq!(spec.allowed_external_deps.len(), 6);
                assert!(!spec.zero_external_deps_transitive);
            } else {
                assert!(
                    spec.allowed_external_deps.is_empty(),
                    "non-crypto platform crate {} must have an empty external allowlist",
                    spec.dir
                );
                assert!(spec.zero_external_deps_transitive);
            }
        }

        // Negative control 1: injecting a crypto-only external crate (`blake3`) into
        // `platform/net/Cargo.toml` MUST be rejected fail-closed.
        let net_spec = platform_specs
            .iter()
            .copied()
            .find(|c| c.pkg_name == "liminika-platform-net")
            .expect("platform/net spec");
        let bad_net_toml = concat!(
            "[package]\n",
            "name = \"liminika-platform-net\"\n",
            "[dependencies]\n",
            "liminika-codec = { version = \"0.10.0\", path = \"../../substrate/interpretation/codec\" }\n",
            "blake3 = \"1\"\n",
        );
        let disallowed_net: Vec<String> = crate::scanner::parse_manifest_deps(bad_net_toml)
            .into_iter()
            .filter(|(_, name, _)| {
                !net_spec.allowed_internal_deps.contains(&name.as_str())
                    && !net_spec.allowed_external_deps.contains(&name.as_str())
            })
            .map(|(_, name, _)| name)
            .collect();
        assert_eq!(disallowed_net, vec!["blake3".to_string()]);

        // Negative control 2: injecting `liminika-kernel` or `liminika-runtime` into
        // `[dev-dependencies]` of `platform/process/Cargo.toml` MUST also be rejected fail-closed.
        let proc_spec = platform_specs
            .iter()
            .copied()
            .find(|c| c.pkg_name == "liminika-platform-process")
            .expect("platform/process spec");
        let bad_proc_toml = concat!(
            "[package]\n",
            "name = \"liminika-platform-process\"\n",
            "[dependencies]\n",
            "liminika-codec = { version = \"0.10.0\", path = \"../../substrate/interpretation/codec\" }\n",
            "[dev-dependencies]\n",
            "liminika-kernel = { version = \"0.10.0\", path = \"../../substrate/abstraction/kernel\" }\n",
            "liminika-runtime = { version = \"0.10.0\", path = \"../../substrate/interpretation/runtime\" }\n",
        );
        let disallowed_proc: Vec<String> = crate::scanner::parse_manifest_deps(bad_proc_toml)
            .into_iter()
            .filter(|(_, name, _)| {
                !proc_spec.allowed_internal_deps.contains(&name.as_str())
                    && !proc_spec.allowed_external_deps.contains(&name.as_str())
            })
            .map(|(_, name, _)| name)
            .collect();
        assert_eq!(
            disallowed_proc,
            vec![
                "liminika-kernel".to_string(),
                "liminika-runtime".to_string()
            ]
        );
    }
}
