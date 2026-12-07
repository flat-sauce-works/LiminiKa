// name: xtask/src/gates/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Workspace 3-tier architecture, unidirectional 10-crate DAG, zero-float,
//! zero-`std::fs` (`crates/spec`, `crates/host`), domain-agnostic vocabulary across all
//! `crates/*`, single-ledger `invariants.rs` magic-number prohibition, pure LUT isolation,
//! unconditional `#![forbid(unsafe_code)]` across all 9 non-FFI crates, audited FFI boundary gate
//! on `crates/ffi`, clearance grant confinement, and file-hygiene gates.

mod dag;
mod mermaid;
mod purity;

use std::path::Path;

use self::dag::{check_dependency_dag, check_lockfile_per_crate_dep_policy, check_zero_fs_crates};
use self::mermaid::check_architecture_map_freshness;
pub use self::mermaid::{format_hotspots, render_architecture_map_md, render_mermaid_workspace};
use self::purity::{check_active_sources, check_pure_crate_attributes_and_ledgers};

/// Active workspace crate directories subject to `xtask --check` (10 crates).
pub const ACTIVE_CRATES: &[&str] = &[
    "crates/liminal",
    "crates/kernel",
    "crates/core",
    "crates/spec",
    "crates/host",
    "crates/store",
    "crates/cli",
    "crates/ffi",
    "adapters/llm",
    "xtask",
];

/// Pure `#![no_std]` / zero-float / domain-agnostic / single-ledger crates (`Lv.0`..`Lv.2`).
pub const PURE_NO_STD_CRATES: &[&str] = &["crates/liminal", "crates/kernel", "crates/core"];

/// Structure-only declarative `.lmnk` specification parser crates (`std`, zero `unsafe`, zero float,
/// zero external deps, zero `std::fs`, WASM-compatible, domain-agnostic vocabulary).
pub const SPEC_CRATES: &[&str] = &["crates/spec"];

/// Pure in-memory domain-agnostic host runtime crates (`std`, zero `unsafe`, zero external deps,
/// zero `std::fs`, WASM-compatible, domain-agnostic vocabulary).
pub const HOST_CRATES: &[&str] = &["crates/host"];

/// Cold-path persistence & cryptography crates (`std`, zero `unsafe`, audited crypto allowlist
/// only, domain-agnostic vocabulary).
pub const STORE_CRATES: &[&str] = &["crates/store"];

/// Thin core-runtime CLI dispatcher crates (`std`, zero `unsafe`, zero direct ext deps, zero adapter
/// deps, domain-agnostic vocabulary).
pub const CLI_CRATES: &[&str] = &["crates/cli"];

/// Isolated pure-kernel C-ABI boundary crates (`std`, `#![deny(unsafe_code)]`,
/// `#![deny(unsafe_op_in_unsafe_fn)]`, mandatory `// SAFETY:` comments, `0 c_void`, `0 float`,
/// `0 ext deps`, domain-agnostic vocabulary).
pub const FFI_BOUNDARY_CRATES: &[&str] = &["crates/ffi"];

/// Official upper-tier domain adapter crates (`std`, zero `unsafe`, zero direct external deps).
pub const ADAPTER_CRATES: &[&str] = &["adapters/llm"];

/// `std` crates forbidden from importing or calling `std::fs` anywhere (including tests).
pub const ZERO_FS_CRATES: &[&str] = &["crates/spec", "crates/host"];

/// Crates requiring `#![forbid(unsafe_code)]` unconditionally.
pub const FORBID_UNSAFE_CRATES: &[&str] = &[
    "crates/liminal",
    "crates/kernel",
    "crates/core",
    "crates/spec",
    "crates/host",
    "crates/store",
    "crates/cli",
    "adapters/llm",
];

/// Workspace crates required to maintain strictly zero external dependencies in `Cargo.lock`.
pub const ZERO_EXTERNAL_DEP_PACKAGES: &[&str] = &[
    "liminika-liminal",
    "liminika-kernel",
    "liminika-core",
    "liminika-spec",
    "liminika-host",
    "liminika-ffi",
    "xtask",
];

/// Audited permissive external cryptographic crates permitted exclusively in `liminika-store`.
pub const ALLOWED_STORE_EXTERNAL_DEPS: &[&str] =
    &["blake3", "ed25519-dalek", "getrandom", "sha2", "zeroize"];

/// Canonical path of the auto-generated workspace architecture map checked for staleness.
pub const ARCHITECTURE_MAP_REL_PATH: &str = "docs/architecture/ARCHITECTURE_MAP.md";

/// Files permitted to define or call `Clearance::mint_verified` in production code (`Lv.0` axiom
/// definition and `Lv.1` seam resolution gate only).
pub const ALLOWED_CLEARANCE_GRANT_FILES: &[&str] =
    &["crates/liminal/src/axiom.rs", "crates/kernel/src/seam.rs"];

/// Pure mathematical lookup-table files allowed to construct numeric tables while strictly
/// forbidding any `fn` definitions, floats, or `unsafe` blocks.
pub const ALLOWED_PURE_LUT_FILES: &[&str] = &["crates/core/src/crc32_lut.rs"];

/// Runs the full verification suite across all 10 active workspace crates (`crates/{liminal,
/// kernel,core,spec,host,store,cli,ffi}`, `adapters/llm`, `xtask`) and checks
/// `docs/architecture/ARCHITECTURE_MAP.md` freshness.
pub fn run_checks(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    violations.extend(check_lockfile_per_crate_dep_policy(repo_root));
    violations.extend(check_dependency_dag(repo_root));
    violations.extend(check_zero_fs_crates(repo_root));
    violations.extend(check_pure_crate_attributes_and_ledgers(repo_root));
    violations.extend(check_active_sources(repo_root));
    violations.extend(check_architecture_map_freshness(repo_root));
    violations
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::scanner::is_test_path;

    use super::dag::{scan_adapter_lib_feature_gates, scan_disallowed_std_fs_in_source};
    use super::mermaid::check_architecture_map_freshness;
    use super::purity::{
        has_non_test_code_compact, scan_adapter_vocabulary_in_source,
        scan_disallowed_clearance_grant_in_source, scan_disallowed_clippy_allow_in_source,
        scan_disallowed_unsafe_in_source, scan_ffi_boundary_source, scan_float_usage_in_source,
        scan_invariants_ledger_source, scan_llm_host_isolation_in_source,
        scan_magic_numbers_in_source, scan_pure_lut_source, scan_pure_vocabulary_in_source,
        scan_raw_cjk_in_source,
    };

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
            let hits = scan_magic_numbers_in_source(src, "crates/kernel/src/demo.rs");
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
        let hits = scan_magic_numbers_in_source(clean, "crates/core/src/clean.rs");
        assert!(hits.is_empty(), "unexpected false positives: {hits:?}");
    }

    #[test]
    fn pure_lut_gate_allows_documented_tables_and_rejects_fn_or_floats() {
        let valid_lut = concat!(
            "/// Pure CRC32 slice-16 lookup table.\n",
            "pub(crate) const TABLE: [u32; 4] = [0, 1, 2, 3];\n",
        );
        assert!(scan_pure_lut_source(valid_lut, "crates/core/src/crc32_lut.rs").is_empty());

        let bad_fn = concat!(
            "/// Table.\n",
            "pub const T: [u32; 2] = [0, 1];\n",
            "pub fn sneak_logic(x: u32) -> u32 { x + 42 }\n",
        );
        let hits = scan_pure_lut_source(bad_fn, "crates/core/src/crc32_lut.rs");
        assert!(hits.iter().any(|h| h.contains("Pure LUT gate")));

        let bad_float = "/// Bad.\npub const T: [f32; 2] = [0.0, 1.0];\n";
        let fhits = scan_pure_lut_source(bad_float, "crates/core/src/crc32_lut.rs");
        assert!(fhits.iter().any(|h| h.contains("Zero-float gate")));
    }

    #[test]
    fn forbid_unsafe_and_clearance_confinement_gates_work() {
        let bad_block = "pub fn f() { unsafe { core::hint::unreachable_unchecked(); } }\n";
        let hits = scan_disallowed_unsafe_in_source(bad_block, "crates/core/src/container.rs");
        assert!(hits.iter().any(|h| h.contains("Unsafe prohibition gate")));

        let bad_allow = "#![allow(unsafe_code)]\npub fn f() {}\n";
        let ahits = scan_disallowed_unsafe_in_source(bad_allow, "crates/core/src/container.rs");
        assert!(ahits.iter().any(|h| h.contains("allow(unsafe_code)")));

        let good_forbid = "#![forbid(unsafe_code)]\npub fn f() {}\n";
        assert!(scan_disallowed_unsafe_in_source(good_forbid, "crates/core/src/lib.rs").is_empty());

        let bad_grant = concat!(
            "pub fn forge(r: &PolicyEvalReport, v: u8) {\n",
            "    let _ = Clearance::<Action, _>::mint_verified(r, true, v);\n",
            "}\n",
        );
        let ghits =
            scan_disallowed_clearance_grant_in_source(bad_grant, "crates/core/src/trace_bank.rs");
        assert!(
            ghits
                .iter()
                .any(|h| h.contains("Clearance confinement gate"))
        );

        let bad_host = "use crate::host::AnchorPager;\npub fn f() {}\n";
        let hhits = scan_llm_host_isolation_in_source(bad_host, "adapters/llm/src/bridge.rs");
        assert!(hhits.iter().any(|h| h.contains("Adapter isolation gate")));

        let adapter_ok = "// Apply RoPE token steering with head_dim.\npub fn rope_step() {}\n";
        assert!(
            scan_adapter_vocabulary_in_source(adapter_ok, "adapters/llm/src/bridge.rs").is_empty()
        );
        let adapter_bad = "// Prevent hallucination in Meta-OS.\npub fn bad() {}\n";
        assert!(
            scan_adapter_vocabulary_in_source(adapter_bad, "adapters/llm/src/bridge.rs").len() >= 2
        );
    }

    #[test]
    fn invariants_ledger_requires_doc_comments_and_forbids_floats() {
        let missing_doc = "pub const MAX_PORTS: usize = 16;\n";
        let hits = scan_invariants_ledger_source(missing_doc, "crates/core/src/invariants.rs");
        assert_eq!(hits.len(), 1);
        assert!(hits[0].contains("MAX_PORTS"));

        let float_in_ledger = "/// Bad float.\npub const EPS: f32 = 0.05;\n";
        let fhits = scan_invariants_ledger_source(float_in_ledger, "crates/core/src/invariants.rs");
        assert!(fhits.iter().any(|h| h.contains("f32")));
        assert!(fhits.iter().any(|h| h.contains("0.05")));
    }

    #[test]
    fn vocabulary_gate_blocks_llm_head_dim_and_forbidden_terms() {
        let bad = concat!(
            "// Computes next token probability for persona prompt with head_dim.\n",
            "pub struct ActionToken;\n",
            "pub fn apply_rope(logits: &[u8]) {}\n",
            "// Avoid gold pheromone hallucination in Meta-OS kv_cache.\n",
        );
        let hits = scan_pure_vocabulary_in_source(bad, "crates/core/src/bad.rs");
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
        ] {
            assert!(
                hits.iter().any(|h| h.contains(expected)),
                "expected `{expected}` violation, got: {hits:?}"
            );
        }

        let clean = "// Pure domain-agnostic boundary witness and vector composer.\n\
                     pub fn compose_slots(sig: u32) -> u32 { sig }\n";
        assert!(scan_pure_vocabulary_in_source(clean, "crates/core/src/ok.rs").is_empty());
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
        assert!(scan_ffi_boundary_source(good, "crates/ffi/src/lib.rs").is_empty());

        let bad = concat!(
            "#![allow(unsafe_code)]\n",
            "use core::ffi::c_void;\n",
            "#[allow(clippy::all)]\n",
            "pub unsafe fn bad(p: *const c_void) -> f32 {\n",
            "    let _ = unsafe { p.cast::<u8>().read() };\n",
            "    1.0\n",
            "}\n",
        );
        let hits = scan_ffi_boundary_source(bad, "crates/ffi/src/bad.rs");
        assert!(hits.iter().any(|h| h.contains("c_void")));
        assert!(hits.iter().any(|h| h.contains("#![allow(unsafe_code)]")));
        assert!(hits.iter().any(|h| h.contains("allow(clippy::")));
        assert!(hits.iter().any(|h| h.contains("SAFETY:")));
        assert!(hits.iter().any(|h| h.contains("Zero-float gate")));
    }

    #[test]
    fn lexical_hardening_catches_trailing_dot_floats_and_allows_methods_ranges_tuples() {
        for bad in ["let a = 1.;", "let b = 0. + 1.;", "let c = (0.);"] {
            let fhits = scan_float_usage_in_source(bad, "crates/kernel/src/demo.rs");
            assert!(
                !fhits.is_empty(),
                "expected trailing-dot float violation for `{bad}`"
            );
            let mhits = scan_magic_numbers_in_source(bad, "crates/kernel/src/demo.rs");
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
            scan_float_usage_in_source(clean, "crates/kernel/src/ok.rs").is_empty(),
            "unexpected float false positive on method/range/tuple"
        );
        assert!(
            scan_magic_numbers_in_source(clean, "crates/kernel/src/ok.rs").is_empty(),
            "unexpected magic-number false positive on method/range/tuple"
        );
    }

    #[test]
    fn lexical_hardening_catches_clippy_allow_comment_spoof_multiline_unsafe_and_block_comments() {
        // 1. Workspace-wide clippy allow prohibition (single-line, multiline, cfg_attr, inner).
        for bad in [
            "#[allow(clippy::too_many_arguments)]\npub fn f() {}\n",
            "#![allow(clippy::all)]\npub fn f() {}\n",
            "#[allow(\n    dead_code,\n    clippy::needless_return\n)]\npub fn f() {}\n",
            "#[cfg_attr(not(test), allow(clippy::unwrap_used))]\npub fn f() {}\n",
        ] {
            let hits = scan_disallowed_clippy_allow_in_source(bad, "crates/host/src/demo.rs");
            assert!(
                hits.iter().any(|h| h.contains("allow(clippy::")),
                "expected clippy allow violation for `{bad}`"
            );
        }
        // Comments, string literals, #[deny(clippy::...)], and #[cfg(test)] stay allowed.
        let ok_clippy = concat!(
            "// #[allow(clippy::all)]\n",
            "#[deny(clippy::all)]\n",
            "pub fn f() -> &'static str { \"#[allow(clippy::all)]\" }\n",
            "#[cfg(test)]\nmod tests {\n    #[allow(clippy::all)]\n    fn t() {}\n}\n",
        );
        assert!(
            scan_disallowed_clippy_allow_in_source(ok_clippy, "crates/host/src/ok.rs").is_empty()
        );

        // 2. Comment-spoofed `#![no_std]` must NOT pass.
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

        // 3. Multiline `unsafe\n{` without `// SAFETY:` must be caught in FFI boundary gate.
        let multiline_unsafe = concat!(
            "#[allow(unsafe_code)]\n",
            "pub unsafe fn bad(p: *const u32) -> u32 {\n",
            "    unsafe\n",
            "    {\n",
            "        *p\n",
            "    }\n",
            "}\n",
        );
        let uhits = scan_ffi_boundary_source(multiline_unsafe, "crates/ffi/src/bad.rs");
        assert!(uhits.iter().any(|h| h.contains("SAFETY:")));

        // 4. Block-comment `/* */ pub const` and `/* doc */` must NOT satisfy `///` ledger rule.
        let block_spoof = concat!(
            "/* sneaky */ pub const HIDDEN: u8 = 5;\n",
            "/* block doc */\n",
            "pub const ALSO_HIDDEN: u8 = 6;\n",
        );
        let lhits = scan_invariants_ledger_source(block_spoof, "crates/kernel/src/invariants.rs");
        assert!(lhits.iter().any(|h| h.contains("HIDDEN")));
        assert!(lhits.iter().any(|h| h.contains("ALSO_HIDDEN")));
    }

    #[test]
    fn lexical_hardening_narrows_phase_field_catches_braced_fs_and_fails_closed_on_missing_map() {
        // 1. `"phase field"` allows only that phrase, not a second spatial `field` on the same line.
        let ok_phase = "// Computes phase field delta cleanly.\npub fn f() {}\n";
        assert!(scan_pure_vocabulary_in_source(ok_phase, "crates/core/src/ok.rs").is_empty());
        assert!(scan_adapter_vocabulary_in_source(ok_phase, "adapters/llm/src/ok.rs").is_empty());

        let sneaky_phase =
            "// Computes phase field inside a second spatial field.\npub fn f() {}\n";
        assert_eq!(
            scan_pure_vocabulary_in_source(sneaky_phase, "crates/core/src/bad.rs").len(),
            1
        );
        assert_eq!(
            scan_adapter_vocabulary_in_source(sneaky_phase, "adapters/llm/src/bad.rs").len(),
            1
        );

        // 2. Braced `use std::{fs};` and multiline `std::{io, fs::File}` caught by zero-fs gate.
        for bad_fs in [
            "use std::{fs};\n",
            "use std::{io, fs::File};\n",
            "use std::{\n    io,\n    fs,\n};\n",
            "fn f() { let _ = std :: fs :: read(\"a\"); }\n",
        ] {
            let fshits =
                scan_disallowed_std_fs_in_source(bad_fs, "crates/host/src/bad.rs", "crates/host");
            assert!(
                !fshits.is_empty(),
                "expected zero-fs violation for `{bad_fs}`"
            );
        }
        assert!(
            scan_disallowed_std_fs_in_source(
                "use std::{io, path::Path};\nlet fs = 1;\n",
                "crates/host/src/ok.rs",
                "crates/host"
            )
            .is_empty()
        );

        // 3. `src/tests.rs` is not a test path, and external ancestor `.../tests/LiminiKa/` must
        //    never cause repo production files to be skipped as test paths.
        let fake_root = Path::new("/tmp/tests/LiminiKa");
        assert!(!is_test_path(
            fake_root,
            &fake_root.join("crates/kernel/src/tests.rs")
        ));
        assert!(!is_test_path(
            fake_root,
            &fake_root.join("crates/kernel/src/lib.rs")
        ));
        assert!(is_test_path(
            fake_root,
            &fake_root.join("crates/kernel/tests/unit.rs")
        ));

        // 4. `adapters/llm/src/lib.rs` runtime feature gate normalization (`feature="runtime"`)
        //    must not cross a completed prior statement (`;`).
        let ok_lib = concat!(
            "#[cfg(feature=\"runtime\")]\n",
            "pub mod runtime_bridge;\n",
            "#[cfg(feature = \"runtime\")]\n",
            "pub use liminika_host as host;\n",
        );
        assert!(scan_adapter_lib_feature_gates(ok_lib, "adapters/llm/src/lib.rs").is_empty());
        let bad_lib = "pub mod runtime_bridge;\npub use liminika_host as host;\n";
        assert_eq!(
            scan_adapter_lib_feature_gates(bad_lib, "adapters/llm/src/lib.rs").len(),
            2
        );
        let crossed_lib = concat!(
            "#[cfg(feature = \"runtime\")]\n",
            "pub mod runtime_bridge;\n",
            "pub use liminika_host as host;\n",
        );
        assert_eq!(
            scan_adapter_lib_feature_gates(crossed_lib, "adapters/llm/src/lib.rs").len(),
            1
        );

        // 5. Missing `docs/architecture/ARCHITECTURE_MAP.md` fails closed.
        let missing_hits = check_architecture_map_freshness(Path::new(
            "nonexistent_dir_for_missing_arch_map_test",
        ));
        assert_eq!(missing_hits.len(), 1);
        assert!(missing_hits[0].contains("missing"));

        // 6. `#[expect(clippy::...)]`, multi-item `#![allow(..., unsafe_code)]`, and multiline
        //    attributes in `invariants.rs` are properly handled.
        let expect_clippy = "#[expect(clippy::too_many_arguments)]\npub fn f() {}\n";
        assert_eq!(
            scan_disallowed_clippy_allow_in_source(expect_clippy, "crates/core/src/bad.rs").len(),
            1
        );
        let multi_unsafe = "#![allow(dead_code, unsafe_code)]\npub fn f() {}\n";
        assert!(
            scan_ffi_boundary_source(multi_unsafe, "crates/ffi/src/lib.rs")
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
            scan_invariants_ledger_source(multiline_attr_const, "crates/kernel/src/invariants.rs")
                .is_empty()
        );
    }
}
