// name: substrate/interpretation/spec/src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency, structure-only declarative `.lmnk 1.0` boundary specification parser and
//! structural validator (`liminika-spec`, `#![forbid(unsafe_code)]`, `0` external deps,
//! `0 std::fs`, WASM-compatible).
//!
//! Parses `.lmnk 1.0` source text into [`SpecDocument`], enforces DoS bounds and tree-integrity
//! invariants (including hard rejection of portable spaces beneath confined parents), and
//! supports deterministic local-space detachment ([`SpecDocument::detach_local`]) and canonical
//! formatting ([`SpecDocument::render_canonical`]).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Structure-only `.lmnk 1.0` declarative AST types and canonical renderer.
pub mod ast;
/// Deterministic DoS-bounded recursive-descent lexer and parser.
pub mod parser;
/// Fail-closed structural and confined-zone subtree validator.
pub mod validate;

pub use self::ast::*;
pub use self::parser::*;
pub use self::validate::*;

/// Parses and structurally validates `.lmnk 1.0` source text fail-closed.
///
/// # Errors
/// Returns [`SpecError`] on any version header, lexical, syntax, limit, digest, or structural
/// violation.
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
    fn parses_six_orthogonal_axes_resources_and_detaches_confined_cleanly() {
        let src = format!(
            r#"
// Universal structure-only .lmnk 1.0 blueprint
lmnk 1.0

resource ref_table {{
    path = "assets/ref_table.bin"
    blake3 = "{SAMPLE_BLAKE3_A}"
}}

resource fast_table {{
    path = "assets/fast_table.bin"
    blake3 = "{SAMPLE_BLAKE3_B}"
}}

space root {{
    domain = state
    zone = public
    mode = strict
    bypass = true
    temporal = temporal
    cadence = 1h
    role = anchor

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
        mode = residual
        bypass = false
        cadence = 10m
        role = subspace
        uses = ref_table
        sig_hint = 0xAABBCCDD
    }}

    space confined_sub {{
        parent_port = p2
        zone = confined
        role = subspace
        state = "local/confined.lmnkl"
        cadence = 1d
        uses = fast_table
    }}
}}
"#
        );

        let doc = parse_and_validate_lmnk(&src).expect("valid .lmnk 1.0");
        assert_eq!(doc.resources.len(), 2);
        assert_eq!(doc.spaces.len(), 3);
        assert_eq!(doc.spaces[0].cadence_sec, Some(3_600));
        assert!(doc.spaces[0].bypass);
        assert_eq!(doc.spaces[0].mode, SpecKernelMode::Strict);
        assert_eq!(doc.spaces[1].mode, SpecKernelMode::Residual);
        assert!(!doc.spaces[1].bypass);
        assert_eq!(doc.spaces[1].cadence_sec, Some(600));
        assert_eq!(doc.spaces[2].zone, SpecZone::Confined);
        assert_eq!(doc.spaces[2].cadence_sec, Some(86_400));
        assert!(doc.has_local_elements());

        let detached = doc.detach_local();
        assert!(!detached.has_local_elements());
        assert_eq!(detached.spaces.len(), 2);
        assert_eq!(detached.resources.len(), 1);
        assert_eq!(detached.resources[0].name, "ref_table");

        // Canonical render normalizes cadence to `<u32>s` and roundtrips idempotently.
        let rendered = detached.render_canonical();
        assert!(rendered.starts_with("lmnk 1.0\n\n"));
        assert!(rendered.contains("cadence = 3600s"));
        assert!(rendered.contains("cadence = 600s"));
        assert!(rendered.contains("mode = residual"));
        assert!(rendered.contains("bypass = false"));
        assert!(!rendered.contains("bypass = true"));
        let reparsed = parse_and_validate_lmnk(&rendered).expect("reparse canonical");
        assert_eq!(reparsed.spaces.len(), detached.spaces.len());
        assert_eq!(reparsed.resources.len(), detached.resources.len());
        assert_eq!(reparsed.render_canonical(), rendered);
    }

    #[test]
    fn enforces_header_version_comments_cadence_and_legacy_keyword_rejection() {
        // 1. Missing or unsupported version headers fail closed with UnsupportedVersion.
        for bad_hdr in [
            "space root {}\n",
            "lmnk 0.9\nspace root {}\n",
            "lmnk 1.1\nspace root {}\n",
            "lmnk 2.0\nspace root {}\n",
            "lmnk 1.0.0\nspace root {}\n",
            "lmnk 1\nspace root {}\n",
            "lmnk\n",
            "// comment only\n",
        ] {
            assert_eq!(
                parse_and_validate_lmnk(bad_hdr).unwrap_err().kind,
                SpecErrorKind::UnsupportedVersion,
                "expected UnsupportedVersion for {bad_hdr:?}"
            );
        }

        // 2. `#` comments are removed; only `//` is allowed.
        assert_eq!(
            parse_and_validate_lmnk("# legacy comment\nlmnk 1.0\nspace root {}\n")
                .unwrap_err()
                .kind,
            SpecErrorKind::LexError
        );

        // 3. Legacy keywords fail closed as unknown properties/values.
        for legacy in [
            "lmnk 1.0\nspace r { local_only = true }\n",
            "lmnk 1.0\nspace r { allow_bypass = true }\n",
            "lmnk 1.0\nspace r { kind = timeless }\n",
            "lmnk 1.0\nspace r { decay_unit_sec = 60 }\n",
            "lmnk 1.0\nspace r { allow_unfold = true }\n",
            "lmnk 1.0\nspace r { tags = local_only }\n",
            "lmnk 1.0\nspace r { restrict = local_only }\n",
        ] {
            assert_eq!(
                parse_and_validate_lmnk(legacy).unwrap_err().kind,
                SpecErrorKind::SyntaxError,
                "expected SyntaxError for legacy syntax {legacy:?}"
            );
        }

        // 4. Cadence validation: bare numbers, unknown units, overflow, and timeless+0s rejected.
        for bad_cadence in [
            (
                "lmnk 1.0\nspace r { cadence = 600 }\n",
                SpecErrorKind::SyntaxError,
            ),
            (
                "lmnk 1.0\nspace r { cadence = 10ms }\n",
                SpecErrorKind::SyntaxError,
            ),
            (
                "lmnk 1.0\nspace r { cadence = 4w }\n",
                SpecErrorKind::SyntaxError,
            ),
            (
                "lmnk 1.0\nspace r { cadence = 1.5s }\n",
                SpecErrorKind::LexError,
            ),
            (
                "lmnk 1.0\nspace r { cadence = 100000d }\n",
                SpecErrorKind::InvalidStructure,
            ),
            (
                "lmnk 1.0\nspace r { temporal = timeless\n cadence = 0s }\n",
                SpecErrorKind::InvalidStructure,
            ),
            (
                "lmnk 1.0\nspace r { temporal = timeless\n cadence = 60s }\n",
                SpecErrorKind::InvalidStructure,
            ),
            (
                "lmnk 1.0\nspace r { temporal = timeless\n parent_decay_epochs = 0 }\n",
                SpecErrorKind::InvalidStructure,
            ),
        ] {
            assert_eq!(
                parse_and_validate_lmnk(bad_cadence.0).unwrap_err().kind,
                bad_cadence.1,
                "unexpected error kind for {:?}",
                bad_cadence.0
            );
        }

        // 5. Valid cadence = 0s on temporal space normalizes cleanly.
        let zero_cad = parse_and_validate_lmnk("lmnk 1.0\nspace r { cadence = 0s }\n")
            .expect("0s valid on temporal space");
        assert_eq!(zero_cad.spaces[0].cadence_sec, Some(0));
        assert!(zero_cad.render_canonical().contains("cadence = 0s"));
    }

    #[test]
    fn rejects_portable_child_under_confined_parent_and_float_literals() {
        let bad_tree = r#"
lmnk 1.0
space root {
    zone = confined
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
lmnk 1.0
space root {
    weight = 0.85
}
"#;
        let err2 = parse_and_validate_lmnk(float_literal).unwrap_err();
        assert_eq!(err2.kind, SpecErrorKind::LexError);

        let bad_digest = r#"
lmnk 1.0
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
            "lmnk 1.0\nresource legacy {{\n    path = \"a.bin\"\n    \
             sha256 = \"{SAMPLE_BLAKE3_A}\"\n}}\nspace root {{}}\n"
        );
        assert_eq!(
            parse_and_validate_lmnk(&rejected_legacy).unwrap_err().kind,
            SpecErrorKind::SyntaxError
        );

        for root_with_parent_port in [
            "lmnk 1.0\nspace root {\n    parent_port = ghost\n}\n",
            "lmnk 1.0\nspace root {\n    parent_port = 0\n}\n",
        ] {
            let err4 = parse_and_validate_lmnk(root_with_parent_port).unwrap_err();
            assert_eq!(err4.kind, SpecErrorKind::InvalidStructure);
        }
    }

    #[test]
    fn allows_mixed_explicit_and_implicit_port_slots_in_any_order() {
        let src = r#"
lmnk 1.0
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
        let mut src = String::from("lmnk 1.0\nspace s16 {\n");
        for i in 0..16 {
            src.push_str(&format!(
                "    port p{i} {{\n        role = anchor\n    }}\n"
            ));
        }
        src.push_str("    lane all {\n        ports = p0 | p15\n        required = p15\n    }\n");
        src.push_str("}\n");
        let doc = parse_and_validate_lmnk(&src).expect("16-port bit 15 required must validate");
        assert_eq!(doc.spaces[0].ports.len(), 16);

        let bad_other_lane = r#"
lmnk 1.0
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
lmnk 1.0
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

        let mut big =
            String::from("lmnk 1.0\nspace dense {\n    port p0 { role = anchor }\n    lane l {\n");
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
lmnk 1.0
space root {
    cadence = 1d
    port p_anchor { slot = 0 role = anchor }
    port p_branch { slot = 1 role = subspace }
    port p_rules { slot = 2 role = timeless observes = shared_rules }
    port p_view { slot = 3 role = topology_view }

    space branch {
        parent_port = p_branch
        cadence = 1h

        space leaf {
            parent_decay_epochs = 8
            observes = shared_rules
        }
    }

    space shared_rules {
        temporal = timeless
        role = timeless
    }
}
"#;
        let doc = parse_and_validate_lmnk(valid).expect("valid canonical .lmnk 1.0");
        assert_eq!(doc.spaces[3].temporal, SpecTemporalKind::Timeless);
        assert_eq!(doc.spaces[2].parent_decay_epochs, Some(8));
        assert_eq!(doc.spaces[2].observes, vec!["shared_rules"]);
        assert_eq!(
            doc.spaces[0].ports[2].observes.as_deref(),
            Some("shared_rules")
        );
        let rendered = doc.render_canonical();
        let reparsed = parse_and_validate_lmnk(&rendered).expect("reparse canonical .lmnk 1.0");
        assert_eq!(reparsed.render_canonical(), rendered);

        // Reject depth >= 2 with non-zero cadence.
        let bad_depth2 = r#"
lmnk 1.0
space r {
    space b {
        space leaf {
            cadence = 60s
        }
    }
}
"#;
        assert_eq!(
            parse_and_validate_lmnk(bad_depth2).unwrap_err().kind,
            SpecErrorKind::InvalidStructure
        );

        // Reject self-observation, unknown target, and portable observing confined.
        assert_eq!(
            parse_and_validate_lmnk("lmnk 1.0\nspace a { observes = a }\n")
                .unwrap_err()
                .kind,
            SpecErrorKind::InvalidStructure
        );
        assert_eq!(
            parse_and_validate_lmnk("lmnk 1.0\nspace a { observes = ghost }\n")
                .unwrap_err()
                .kind,
            SpecErrorKind::UnknownReference
        );
        let portable_obs_confined = r#"
lmnk 1.0
space pub_root {
    observes = priv_confined
    space priv_confined {
        zone = confined
    }
}
"#;
        assert_eq!(
            parse_and_validate_lmnk(portable_obs_confined)
                .unwrap_err()
                .kind,
            SpecErrorKind::InvalidStructure
        );
    }

    #[test]
    fn validates_egress_path_two_tier_rules_parent_cycles_and_uses_dedup() {
        let no_sink = r#"
lmnk 1.0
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

        let missing_req_with_residual = r#"
lmnk 1.0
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

        let safe_egress = r#"
lmnk 1.0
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

        let advisory_egress = r#"
lmnk 1.0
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

        let mut self_cycle = parse_and_validate_lmnk("lmnk 1.0\nspace a {}\n").unwrap();
        self_cycle.spaces[0].parent = Some("a".to_string());
        assert_eq!(
            validate_document(&self_cycle).unwrap_err().kind,
            SpecErrorKind::InvalidStructure
        );
        let mut two_cycle = parse_and_validate_lmnk("lmnk 1.0\nspace a {}\nspace b {}\n").unwrap();
        two_cycle.spaces[0].parent = Some("b".to_string());
        two_cycle.spaces[1].parent = Some("a".to_string());
        assert_eq!(
            validate_document(&two_cycle).unwrap_err().kind,
            SpecErrorKind::InvalidStructure
        );

        let dup_uses = r#"
lmnk 1.0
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
        for bad in [
            "\u{FEFF}lmnk 1.0\nspace root { role = anchor }\n",
            "lmnk 1.0\nspace root { // \u{202E}hidden\n role = anchor }\n",
            "lmnk 1.0\nspace root { // \u{200B}zw\n role = anchor }\n",
            "lmnk 1.0\nspace root { state = \"a\u{2066}b.lmnkl\" }\n",
            "lmnk 1.0\nspace root { // \u{0085}c1\n role = anchor }\n",
            "lmnk 1.0\nspace root { state = \"a\0b.lmnkl\" }\n",
        ] {
            assert_eq!(
                parse_and_validate_lmnk(bad).unwrap_err().kind,
                SpecErrorKind::LexError,
                "expected LexError for {bad:?}"
            );
        }

        for dup in [
            "lmnk 1.0\nspace r { zone = public\n zone = confined }\n",
            "lmnk 1.0\nspace r { mode = strict\n mode = residual }\n",
            "lmnk 1.0\nspace r { temporal = temporal\n temporal = timeless }\n",
            "lmnk 1.0\nspace r { bypass = true\n bypass = false }\n",
            "lmnk 1.0\nspace r { cadence = 10s\n cadence = 20s }\n",
            "lmnk 1.0\nspace r { port p0 { slot = 0\n slot = 1 } }\n",
            concat!(
                "lmnk 1.0\nspace r { port p0 { role = anchor }\n ",
                "lane l { ports = p0\n bypass_ok = true\n bypass_ok = false } }\n"
            ),
            "lmnk 1.0\nspace r {\n space c { parent = r }\n}\n",
        ] {
            assert_eq!(
                parse_and_validate_lmnk(dup).unwrap_err().kind,
                SpecErrorKind::SyntaxError,
                "expected SyntaxError for {dup:?}"
            );
        }

        let escaped_raw = "lmnk 1.0\nspace r { state = \"dir/\\\"quoted\\\"\\\\x\\t1.lmnkl\" }\n";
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
        let valid = r#"
lmnk 1.0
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
        let doc = parse_and_validate_lmnk(valid).expect("valid 4-root-domain .lmnk 1.0");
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

        let active_under_passive = r#"
lmnk 1.0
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
lmnk 1.0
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
lmnk 1.0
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
            parse_and_validate_lmnk("lmnk 1.0\nspace s { domain = security }\n")
                .unwrap_err()
                .kind,
            SpecErrorKind::SyntaxError
        );
        assert_eq!(
            parse_and_validate_lmnk("lmnk 1.0\nspace s { domain = state\n domain = contact }\n")
                .unwrap_err()
                .kind,
            SpecErrorKind::SyntaxError
        );
    }
}
