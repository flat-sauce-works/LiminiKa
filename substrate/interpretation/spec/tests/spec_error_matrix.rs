// name: substrate/interpretation/spec/tests/spec_error_matrix.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Deterministic boundary error matrix exercising every [`SpecErrorKind`] variant and
//! [`SpecDiagnosticKind`] lint in `liminika-spec` (`0 std::fs`, `0 unsafe`).

#![forbid(unsafe_code)]

use liminika_spec::{
    LMNK_SPEC_MAX_INPUT_BYTES, SpecDiagnosticKind, SpecErrorKind, lint_document,
    parse_and_validate_lmnk,
};

#[test]
fn spec_parser_and_validator_fire_every_spec_error_kind_variant() {
    // 1. LimitExceeded (> 1 MiB input cap).
    let oversized = " ".repeat(LMNK_SPEC_MAX_INPUT_BYTES + 1);
    let err = parse_and_validate_lmnk(&oversized).expect_err("oversized input must fail");
    assert_eq!(err.kind, SpecErrorKind::LimitExceeded);

    // 2. UnsupportedVersion (missing or mismatched `lmnk 1.0` header).
    for bad_ver in [
        "space root { role = anchor }\n",
        "lmnk 2.0\nspace root { role = anchor }\n",
        "lmnk 1.1\nspace root { role = anchor }\n",
    ] {
        let ver_err = parse_and_validate_lmnk(bad_ver).expect_err("bad version must fail");
        assert_eq!(ver_err.kind, SpecErrorKind::UnsupportedVersion);
    }

    // 3. LexError (floating-point literal and malformed underscore/hex literals forbidden in .lmnk).
    let float_src = r#"
lmnk 1.0
space root {
    role = anchor
    sig_hint = 1.5
}
"#;
    let err = parse_and_validate_lmnk(float_src).expect_err("float literal must fail");
    assert_eq!(err.kind, SpecErrorKind::LexError);

    for bad_int in ["0_x10", "0_XFF", "0x_10", "0x10_", "0x1__0", "10_", "1__0"] {
        let bad_int_src =
            format!("lmnk 1.0\nspace root {{\n    role = anchor\n    sig_hint = {bad_int}\n}}\n");
        let int_err =
            parse_and_validate_lmnk(&bad_int_src).expect_err("malformed integer literal must fail");
        assert_eq!(
            int_err.kind,
            SpecErrorKind::LexError,
            "expected LexError for malformed integer literal `{bad_int}`"
        );
    }
    let valid_underscore_src = r#"
lmnk 1.0
space root {
    role = anchor
    sig_hint = 0x10_20_30_40
}
"#;
    assert!(parse_and_validate_lmnk(valid_underscore_src).is_ok());

    // 4. SyntaxError (missing closing brace).
    let bad_syntax = "lmnk 1.0\nspace root {\n    role = anchor\n";
    let err = parse_and_validate_lmnk(bad_syntax).expect_err("unclosed brace must fail");
    assert_eq!(err.kind, SpecErrorKind::SyntaxError);

    // 5. DuplicateName (duplicate space identifier).
    let dup_src = r#"
lmnk 1.0
space root { role = anchor }
space root { role = anchor }
"#;
    let err = parse_and_validate_lmnk(dup_src).expect_err("duplicate space name must fail");
    assert_eq!(err.kind, SpecErrorKind::DuplicateName);

    // 6. UnknownReference (lane references undeclared port).
    let unk_src = r#"
lmnk 1.0
space root {
    role = anchor
    port a { slot = 0 role = anchor }
    lane l { ports = ghost required = a }
}
"#;
    let err = parse_and_validate_lmnk(unk_src).expect_err("unknown port ref must fail");
    assert_eq!(err.kind, SpecErrorKind::UnknownReference);

    // 7. InvalidDigest (malformed BLAKE3 hex digest).
    let digest_src = r#"
lmnk 1.0
resource cfg {
    path = "cfg.bin"
    blake3 = "not_a_valid_64_hex_digest"
}
space root { role = anchor }
"#;
    let err = parse_and_validate_lmnk(digest_src).expect_err("invalid digest must fail");
    assert_eq!(err.kind, SpecErrorKind::InvalidDigest);

    // 8. PortableUnderLocalParent.
    let hier_src = r#"
lmnk 1.0
space confined_space {
    zone = confined
    role = anchor
}
space child {
    parents = confined_space:1
    role = subspace
}
"#;
    let err = parse_and_validate_lmnk(hier_src).expect_err("portable under confined must fail");
    assert_eq!(err.kind, SpecErrorKind::PortableUnderLocalParent);

    // 9. AmbiguousInheritedDomain (multi-parent merging heterogeneous domains without explicit `domain`).
    let ambig_src = r#"
lmnk 1.0
space s_parent { domain = state }
space c_parent { domain = contact }
space merged { parents = s_parent | c_parent }
"#;
    let err = parse_and_validate_lmnk(ambig_src)
        .expect_err("heterogeneous multi-parent without explicit domain must fail");
    assert_eq!(err.kind, SpecErrorKind::AmbiguousInheritedDomain);

    // 10. InvalidStructure (document with valid header and zero spaces).
    let err = parse_and_validate_lmnk("lmnk 1.0\n// empty document\n")
        .expect_err("zero spaces must fail");
    assert_eq!(err.kind, SpecErrorKind::InvalidStructure);

    // 11. Advisory lint SpecDiagnosticKind::EgressLaneMissingRequiredSink.
    let warn_src = r#"
lmnk 1.0
space root {
    role = anchor
    port a { slot = 0 role = anchor tags = pinned_guard restrict = pinned }
    port out { slot = 1 role = temporal tags = egress_sink }
    lane l { ports = a | out required = a egress_path = true }
}
"#;
    let doc = parse_and_validate_lmnk(warn_src).expect("valid blueprint");
    let diags = lint_document(&doc);
    assert!(
        diags
            .iter()
            .any(|d| d.kind == SpecDiagnosticKind::EgressLaneMissingRequiredSink)
    );

    // 12. Structured `.lmnk 1.0` generator syntax reachability regression (guards against dead
    //     legacy syntax drift in fuzzers: `mode = strict|residual`, `bypass = true|false`).
    for (mode, bypass, port_spec, mid_zone) in [
        (
            "strict",
            "true",
            "parents = root_a:p0 | root_b:1",
            "    zone = public\n",
        ),
        (
            "residual",
            "false",
            "parents = root_a | root_b:p1",
            "    zone = confined\n    state = \"state/mid.lmnkl\"\n",
        ),
    ] {
        let synth = format!(
            "lmnk 1.0\n\
             space root_a {{\n\
             \x20   domain = state\n\
             \x20   cadence = 60s\n\
             \x20   port p0 {{ role = anchor }}\n\
             }}\n\
             space root_b {{\n\
             \x20   domain = contact\n\
             \x20   port p0 {{ role = anchor }}\n\
             \x20   port p1 {{ role = temporal }}\n\
             }}\n\
             space mid {{\n\
             \x20   domain = trace\n\
             \x20   {port_spec}\n\
             \x20   required_parents = root_a | root_b\n\
             \x20   observes = root_a\n\
             {mid_zone}\
             \x20   mode = {mode}\n\
             \x20   bypass = {bypass}\n\
             \x20   temporal = temporal\n\
             \x20   port p0 {{ role = subspace }}\n\
             }}\n\
             space leaf {{\n\
             \x20   domain = trace\n\
             \x20   parents = mid:p0 | root_a:p0\n\
             \x20   zone = confined\n\
             \x20   state = \"state/leaf.lmnkl\"\n\
             }}\n"
        );
        let parsed = parse_and_validate_lmnk(&synth)
            .expect("structured `.lmnk 1.0` generator template must parse and validate");
        let detached = parsed.detach_local();
        assert!(!detached.has_local_elements());
    }
}
