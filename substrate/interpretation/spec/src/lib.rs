// name: substrate/interpretation/spec/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency, structure-only declarative `.lmnk` boundary specification parser and structural
//! validator (`liminika-spec`, `#![forbid(unsafe_code)]`, `0` external deps, `0` `std::fs`,
//! WASM-compatible).
//!
//! Parses `.lmnk` source text into [`SpecDocument`], enforces DoS bounds and tree-integrity
//! invariants (including hard rejection of portable spaces beneath `local_only` parents), and
//! supports deterministic local-space detachment ([`SpecDocument::detach_local`]) and canonical
//! formatting ([`SpecDocument::render_canonical`]).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Structure-only `.lmnk` declarative AST types and canonical renderer.
pub mod ast;
/// Deterministic DoS-bounded recursive-descent lexer and parser.
pub mod parser;
/// Fail-closed structural and `local_only` subtree validator.
pub mod validate;

pub use self::ast::*;
pub use self::parser::*;
pub use self::validate::*;

/// Parses and structurally validates `.lmnk` source text fail-closed.
///
/// # Errors
/// Returns [`SpecError`] on any lexical, syntax, limit, digest, or structural violation.
pub fn parse_and_validate_lmnk(src: &str) -> Result<SpecDocument, SpecError> {
    let doc = parse_lmnk_raw(src)?;
    validate_document(&doc)?;
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_BLAKE3_A: &str =
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const SAMPLE_BLAKE3_B: &str =
        "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

    #[test]
    fn parses_structure_only_hierarchy_resources_and_detaches_local_cleanly() {
        let src = format!(
            r#"
// Universal structure-only blueprint
resource ref_table {{
    path = "assets/ref_table.bin"
    blake3 = "{SAMPLE_BLAKE3_A}"
}}

resource fast_table {{
    path = "assets/fast_table.bin"
    blake3 = "{SAMPLE_BLAKE3_B}"
}}

space root {{
    role = anchor
    allow_bypass = true
    decay_unit_sec = 3600

    port p0 {{
        slot = 0
        role = anchor
        tags = pinned_guard
        restrict = pinned
    }}
    port p1 {{
        slot = 1
        role = subspace
    }}
    port p2 {{
        slot = 2
        role = subspace
    }}
    lane main {{
        ports = p0 | p1
        required = p0
        bypass_ok = true
    }}

    space public_sub {{
        parent_port = p1
        role = subspace
        uses = ref_table
        sig_hint = 0xAABBCCDD
    }}

    space local_confined {{
        parent_port = p2
        role = subspace
        local_only = true
        state = "local/confined.lmnkl"
        decay_unit_sec = 60
        restrict = local_only | no_egress
        uses = fast_table
    }}
}}
"#
        );

        let doc = parse_and_validate_lmnk(&src).expect("valid .lmnk");
        assert_eq!(doc.resources.len(), 2);
        assert_eq!(doc.spaces.len(), 3);
        assert!(doc.has_local_elements());

        let detached = doc.detach_local();
        assert!(!detached.has_local_elements());
        assert_eq!(detached.spaces.len(), 2);
        assert_eq!(detached.resources.len(), 1);
        assert_eq!(detached.resources[0].name, "ref_table");

        // Canonical render roundtrips idempotently.
        let rendered = detached.render_canonical();
        let reparsed = parse_and_validate_lmnk(&rendered).expect("reparse canonical");
        assert_eq!(reparsed.spaces.len(), detached.spaces.len());
        assert_eq!(reparsed.resources.len(), detached.resources.len());
        assert_eq!(reparsed.resources[0].name, detached.resources[0].name);
        assert_eq!(reparsed.resources[0].path, detached.resources[0].path);
        assert_eq!(reparsed.resources[0].digest, detached.resources[0].digest);
        assert_eq!(reparsed.render_canonical(), rendered);
    }

    #[test]
    fn rejects_portable_child_under_local_only_parent_and_float_literals() {
        let bad_tree = r#"
space root {
    local_only = true
    port p0 { slot = 0 role = anchor }
    port p1 { slot = 1 role = subspace }
    space leaked_portable {
        parent_port = p1
        role = subspace
    }
}
"#;
        let err = parse_and_validate_lmnk(bad_tree).unwrap_err();
        assert_eq!(err.kind, SpecErrorKind::PortableUnderLocalParent);

        let float_literal = r#"
space root {
    weight = 0.85
}
"#;
        let err2 = parse_and_validate_lmnk(float_literal).unwrap_err();
        assert_eq!(err2.kind, SpecErrorKind::LexError);

        let bad_digest = r#"
resource bad {
    path = "a.bin"
    blake3 = "not_a_64_char_hex"
}
space root {}
"#;
        let err3 = parse_and_validate_lmnk(bad_digest).unwrap_err();
        assert_eq!(err3.kind, SpecErrorKind::InvalidDigest);

        // Legacy `sha256` property is rejected fail-closed as an unknown property.
        let rejected_legacy = format!(
            "resource legacy {{\n    path = \"a.bin\"\n    sha256 = \"{SAMPLE_BLAKE3_A}\"\n}}\nspace root {{}}\n"
        );
        assert_eq!(
            parse_and_validate_lmnk(&rejected_legacy).unwrap_err().kind,
            SpecErrorKind::SyntaxError
        );

        for root_with_parent_port in [
            "space root {\n    parent_port = ghost\n}\n",
            "space root {\n    parent_port = 0\n}\n",
        ] {
            let err4 = parse_and_validate_lmnk(root_with_parent_port).unwrap_err();
            assert_eq!(err4.kind, SpecErrorKind::InvalidStructure);
        }
    }

    #[test]
    fn allows_mixed_explicit_and_implicit_port_slots_in_any_order() {
        let src = r#"
space root {
    port p_explicit_one {
        slot = 1
        role = subspace
    }
    port p_implicit_zero {
        role = anchor
    }
    port p_implicit_two {
        role = subspace
    }
    lane main {
        ports = p_implicit_zero | p_explicit_one | p_implicit_two
        required = p_implicit_zero
    }
}
"#;
        let doc =
            parse_and_validate_lmnk(src).expect("mixed explicit/implicit slots must validate");
        assert_eq!(doc.spaces[0].ports.len(), 3);
    }

    #[test]
    fn lane_required_bitmask_handles_16th_port_rejects_foreign_and_stays_linear() {
        // 1. All 16 ports (including bit 15) validate cleanly when `required` references port 15.
        let mut src = String::from("space s16 {\n");
        for i in 0..16 {
            src.push_str(&format!(
                "    port p{i} {{\n        role = anchor\n    }}\n"
            ));
        }
        src.push_str("    lane all {\n        ports = p0 | p15\n        required = p15\n    }\n");
        src.push_str("}\n");
        let doc = parse_and_validate_lmnk(&src).expect("16-port bit 15 required must validate");
        assert_eq!(doc.spaces[0].ports.len(), 16);

        // 2. Reject undeclared port and declared port belonging only to another lane.
        let bad_other_lane = r#"
space s {
    port p0 { role = anchor }
    port p1 { role = subspace }
    lane l0 {
        ports = p0
        required = p1
    }
}
"#;
        assert_eq!(
            parse_and_validate_lmnk(bad_other_lane).unwrap_err().kind,
            SpecErrorKind::InvalidStructure
        );

        let bad_undeclared = r#"
space s {
    port p0 { role = anchor }
    lane l0 {
        ports = p0
        required = ghost
    }
}
"#;
        assert_eq!(
            parse_and_validate_lmnk(bad_undeclared).unwrap_err().kind,
            SpecErrorKind::InvalidStructure
        );

        // 3. Large repeated `ports` and `required` lists (4,000 items each) must validate in
        //    linear O(L log 16) time rather than quadratic O(L^2).
        let mut big = String::from("space dense {\n    port p0 { role = anchor }\n    lane l {\n");
        big.push_str("        ports = p0");
        for _ in 0..3_999 {
            big.push_str(" | p0");
        }
        big.push_str("\n        required = p0");
        for _ in 0..3_999 {
            big.push_str(" | p0");
        }
        big.push_str("\n    }\n}\n");
        let t0 = std::time::Instant::now();
        parse_and_validate_lmnk(&big).expect("repeated lane refs must validate");
        assert!(
            t0.elapsed().as_secs() < 2,
            "lane bitmask validation should complete in milliseconds, took {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn validates_temporal_kind_depth_clock_rules_and_observes_links() {
        let valid = r#"
space root {
    decay_unit_sec = 86400
    port p_anchor { slot = 0 role = anchor }
    port p_branch { slot = 1 role = subspace }
    port p_rules { slot = 2 role = timeless observes = shared_rules }
    port p_view { slot = 3 role = topology_view }

    space branch {
        parent_port = p_branch
        decay_unit_sec = 3600

        space leaf {
            parent_decay_epochs = 8
            observes = shared_rules
        }
    }

    space shared_rules {
        kind = timeless
        role = timeless
    }
}
"#;
        let doc = parse_and_validate_lmnk(valid).expect("valid canonical .lmnk");
        assert_eq!(doc.spaces[3].kind, SpecTemporalKind::Timeless);
        assert_eq!(doc.spaces[2].parent_decay_epochs, Some(8));
        assert_eq!(doc.spaces[2].observes, vec!["shared_rules"]);
        assert_eq!(
            doc.spaces[0].ports[2].observes.as_deref(),
            Some("shared_rules")
        );
        // Canonical render roundtrips idempotently.
        let rendered = doc.render_canonical();
        let reparsed = parse_and_validate_lmnk(&rendered).expect("reparse canonical .lmnk");
        assert_eq!(reparsed.render_canonical(), rendered);

        // 1. Reject depth >= 2 with non-zero decay_unit_sec.
        let bad_depth2 = r#"
space r {
    space b {
        space leaf {
            decay_unit_sec = 60
        }
    }
}
"#;
        assert_eq!(
            parse_and_validate_lmnk(bad_depth2).unwrap_err().kind,
            SpecErrorKind::InvalidStructure
        );

        // 2. Reject timeless space with non-zero decay_unit_sec or parent_decay_epochs.
        for bad_tl in [
            "space t { kind = timeless decay_unit_sec = 60 }\n",
            "space t { kind = timeless parent_decay_epochs = 4 }\n",
        ] {
            assert_eq!(
                parse_and_validate_lmnk(bad_tl).unwrap_err().kind,
                SpecErrorKind::InvalidStructure
            );
        }

        // 3. Reject self-observation, unknown target, and portable observing local_only.
        assert_eq!(
            parse_and_validate_lmnk("space a { observes = a }\n")
                .unwrap_err()
                .kind,
            SpecErrorKind::InvalidStructure
        );
        assert_eq!(
            parse_and_validate_lmnk("space a { observes = ghost }\n")
                .unwrap_err()
                .kind,
            SpecErrorKind::UnknownReference
        );
        let portable_obs_local = r#"
space pub_root {
    observes = priv_confined
    space priv_confined {
        local_only = true
    }
}
"#;
        assert_eq!(
            parse_and_validate_lmnk(portable_obs_local)
                .unwrap_err()
                .kind,
            SpecErrorKind::InvalidStructure
        );
    }

    #[test]
    fn validates_egress_path_two_tier_rules_parent_cycles_and_uses_dedup() {
        // 1. Hard error: `egress_path = true` lane with zero `egress_sink` ports in `ports`.
        let no_sink = r#"
space s {
    port p_anchor { slot = 0 role = anchor }
    port p_data { slot = 1 role = subspace }
    lane bad_egress {
        ports = p_anchor | p_data
        required = p_anchor
        egress_path = true
    }
}
"#;
        assert_eq!(
            parse_and_validate_lmnk(no_sink).unwrap_err().kind,
            SpecErrorKind::InvalidStructure
        );

        // 2. Hard error: `egress_path = true` lane omits `egress_sink` from `required` when a
        //    `residual` or confined port exists in the same space.
        let missing_req_with_residual = r#"
space s {
    port p_anchor { slot = 0 role = anchor }
    port p_egress { slot = 1 role = subspace tags = egress_sink }
    port p_res { slot = 2 role = residual }
    lane leaky_egress {
        ports = p_anchor | p_egress
        required = p_anchor
        egress_path = true
    }
}
"#;
        assert_eq!(
            parse_and_validate_lmnk(missing_req_with_residual)
                .unwrap_err()
                .kind,
            SpecErrorKind::InvalidStructure
        );

        // 3. Valid when `p_egress` is in `required` (0 lint diagnostics).
        let safe_egress = r#"
space s {
    port p_anchor { slot = 0 role = anchor }
    port p_egress { slot = 1 role = subspace tags = egress_sink }
    port p_res { slot = 2 role = residual }
    lane safe_egress {
        ports = p_anchor | p_egress
        required = p_anchor | p_egress
        egress_path = true
    }
}
"#;
        let safe_doc = parse_and_validate_lmnk(safe_egress).expect("safe egress must pass");
        assert!(lint_document(&safe_doc).is_empty());

        // 4. Non-breaking advisory lint on space without residual/confined ports.
        let advisory_egress = r#"
space s {
    port p_anchor { slot = 0 role = anchor }
    port p_egress { slot = 1 role = subspace tags = egress_sink }
    lane loose_egress {
        ports = p_anchor | p_egress
        required = p_anchor
        egress_path = true
    }
}
"#;
        let adv_doc = parse_and_validate_lmnk(advisory_egress).expect("advisory spec still valid");
        let diags = lint_document(&adv_doc);
        assert_eq!(diags.len(), 1);
        assert_eq!(
            diags[0].kind,
            SpecDiagnosticKind::EgressLaneMissingRequiredSink
        );

        // 5. Direct AST self-parent and 2-node parent cycle rejection.
        let mut self_cycle = parse_and_validate_lmnk("space a {}\n").unwrap();
        self_cycle.spaces[0].parent = Some("a".to_string());
        assert_eq!(
            validate_document(&self_cycle).unwrap_err().kind,
            SpecErrorKind::InvalidStructure
        );
        let mut two_cycle = parse_and_validate_lmnk("space a {}\nspace b {}\n").unwrap();
        two_cycle.spaces[0].parent = Some("b".to_string());
        two_cycle.spaces[1].parent = Some("a".to_string());
        assert_eq!(
            validate_document(&two_cycle).unwrap_err().kind,
            SpecErrorKind::InvalidStructure
        );

        // 6. Repeated `uses` deduplicates onto a single canonical line and round-trips.
        let dup_uses = r#"
resource asset_a {
    path = "assets/a.bin"
    blake3 = "0000000000000000000000000000000000000000000000000000000000000000"
}
resource asset_b {
    path = "assets/b.bin"
    blake3 = "1111111111111111111111111111111111111111111111111111111111111111"
}
space root {
    uses = asset_a | asset_a | asset_b | asset_a
}
"#;
        let doc = parse_and_validate_lmnk(dup_uses).expect("dup uses valid");
        let rendered = doc.render_canonical();
        assert!(rendered.contains("uses = asset_a | asset_b"));
        assert_eq!(rendered.matches("uses =").count(), 1);
        let reparsed = parse_and_validate_lmnk(&rendered).expect("reparse canonical");
        assert_eq!(reparsed.render_canonical(), rendered);
    }

    #[test]
    fn rejects_bom_bidi_zero_width_duplicate_scalar_keys_nested_parent_and_roundtrips_escapes() {
        // 1. UTF-8 BOM, NUL, C1 control, BiDi overrides, and zero-width characters are rejected
        //    everywhere (including inside comments and string literals).
        for bad in [
            "\u{FEFF}space root { role = anchor }\n",
            "space root { // \u{202E}hidden\n role = anchor }\n",
            "space root { // \u{200B}zw\n role = anchor }\n",
            "space root { state = \"a\u{2066}b.lmnkl\" }\n",
            "space root { // \u{0085}c1\n role = anchor }\n",
            "space root { state = \"a\0b.lmnkl\" }\n",
        ] {
            assert_eq!(
                parse_and_validate_lmnk(bad).unwrap_err().kind,
                SpecErrorKind::LexError,
                "expected LexError for {bad:?}"
            );
        }

        // 2. Duplicate scalar keys inside space/port/lane and explicit parent inside nested space.
        for dup in [
            "space r { local_only = false\n local_only = true }\n",
            "space r { kind = temporal\n kind = timeless }\n",
            "space r { allow_bypass = true\n allow_bypass = false }\n",
            "space r { port p0 { slot = 0\n slot = 1 } }\n",
            "space r { port p0 { role = anchor }\n lane l { ports = p0\n bypass_ok = true\n bypass_ok = false } }\n",
            "space r {\n space c { parent = r }\n}\n",
        ] {
            assert_eq!(
                parse_and_validate_lmnk(dup).unwrap_err().kind,
                SpecErrorKind::SyntaxError,
                "expected SyntaxError for {dup:?}"
            );
        }

        // 3. String escapes in raw parsing + render_canonical round-trip equivalence.
        let escaped_raw = "space r { state = \"dir/\\\"quoted\\\"\\\\x\\t1.lmnkl\" }\n";
        let doc = parse_lmnk_raw(escaped_raw).expect("parse escaped string");
        assert_eq!(
            doc.spaces[0].state_path.as_deref(),
            Some("dir/\"quoted\"\\x\t1.lmnkl")
        );
        let rendered = doc.render_canonical();
        let reparsed = parse_lmnk_raw(&rendered).expect("reparse escaped canonical");
        assert_eq!(reparsed.spaces[0].state_path, doc.spaces[0].state_path);
    }

    #[test]
    fn four_root_domains_inherit_render_roundtrip_and_enforce_active_only_cites_active() {
        // Positive control: all 4 root domains, inheritance from parent, Passive observing Active,
        // and Active observing Active all validate and round-trip canonically.
        let valid = r#"
space state_root {
    port p_anchor { slot = 0 role = anchor }
    space inherited_state {
        observes = contact_root
    }
}

space contact_root {
    domain = contact
    space contact_child {}
}

space trace_root {
    domain = trace
    observes = state_root | contact_root
    space trace_child {
        observes = verify_root
    }
}

space verify_root {
    domain = verify
    port p_obs { slot = 0 role = timeless observes = trace_root }
}
"#;
        let doc = parse_and_validate_lmnk(valid).expect("valid 4-root-domain .lmnk");
        assert_eq!(doc.spaces[0].domain, None);
        assert_eq!(doc.spaces[2].domain, Some(SpecRootDomain::Contact));
        assert_eq!(doc.spaces[4].domain, Some(SpecRootDomain::Trace));
        assert_eq!(doc.spaces[6].domain, Some(SpecRootDomain::Verify));
        let rendered = doc.render_canonical();
        assert!(rendered.contains("domain = contact"));
        assert!(rendered.contains("domain = trace"));
        assert!(rendered.contains("domain = verify"));
        let reparsed = parse_and_validate_lmnk(&rendered).expect("canonical round-trip");
        assert_eq!(reparsed.render_canonical(), rendered);

        // Veto controls: Active under Passive parent, Active observing Passive (space & port),
        // unknown domain keyword, and duplicate domain property all fail closed.
        let active_under_passive = r#"
space t {
    domain = trace
    space bad_child {
        domain = state
    }
}
"#;
        assert_eq!(
            parse_and_validate_lmnk(active_under_passive)
                .unwrap_err()
                .kind,
            SpecErrorKind::InvalidStructure
        );

        let active_observes_passive = r#"
space s {
    domain = contact
    observes = v
}
space v {
    domain = verify
}
"#;
        assert_eq!(
            parse_and_validate_lmnk(active_observes_passive)
                .unwrap_err()
                .kind,
            SpecErrorKind::InvalidStructure
        );

        let inherited_active_port_observes_passive = r#"
space s {
    space child {
        port p_bad { slot = 0 role = timeless observes = t }
    }
}
space t {
    domain = trace
}
"#;
        assert_eq!(
            parse_and_validate_lmnk(inherited_active_port_observes_passive)
                .unwrap_err()
                .kind,
            SpecErrorKind::InvalidStructure
        );

        assert_eq!(
            parse_and_validate_lmnk("space s { domain = security }\n")
                .unwrap_err()
                .kind,
            SpecErrorKind::SyntaxError
        );
        assert_eq!(
            parse_and_validate_lmnk("space s { domain = state\n domain = contact }\n")
                .unwrap_err()
                .kind,
            SpecErrorKind::SyntaxError
        );
    }
}
