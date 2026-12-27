// name: apps/liminika/cli/src/blueprint.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory starter `.lmnk 1.0` blueprint generator for `liminika init` (`0 std::fs`,
//! `0 std::net`, `0 std::time`, `0 std::process`, `0` direct `Rank 0` imports).

/// Default root space identifier emitted when no custom identifier is supplied.
pub const DEFAULT_STARTER_ROOT_NAME: &str = "starter_hub";

/// Renders a self-contained `.lmnk 1.0` starter blueprint containing both portable public spaces
/// (`starter_hub`, `public_workspace`) and a statically confined isolation space
/// (`local_confined`).
///
/// The emitted specification passes `liminika check`, `liminika verify --simulate`, and
/// `liminika pack --detach-local` out of the box.
#[must_use]
pub fn render_starter_blueprint(file_label: &str, root_name: &str) -> String {
    let safe_root = sanitize_ident(root_name);
    let safe_label = sanitize_header_label(file_label);
    let local_ext = liminika_runtime::EXT_LOCAL_STATE;
    format!(
        "// name: {safe_label}\n\
// SPDX-License-Identifier: MIT OR Apache-2.0\n\
\n\
lmnk 1.0\n\
\n\
space {safe_root} {{\n\
    cadence = 1h\n\
\n\
    port core_anchor {{\n\
        slot = 0\n\
        role = anchor\n\
        tags = pinned_guard\n\
        restrict = pinned\n\
    }}\n\
\n\
    port workspace_port {{\n\
        slot = 1\n\
        role = subspace\n\
        restrict = pinned\n\
    }}\n\
\n\
    port egress_port {{\n\
        slot = 2\n\
        role = subspace\n\
        tags = egress_sink\n\
    }}\n\
\n\
    port confined_port {{\n\
        slot = 3\n\
        role = subspace\n\
    }}\n\
\n\
    lane portable_egress_lane {{\n\
        ports = core_anchor | workspace_port | egress_port\n\
        required = core_anchor | egress_port\n\
        bypass_ok = true\n\
        egress_path = true\n\
    }}\n\
\n\
    lane local_confined_lane {{\n\
        ports = core_anchor | workspace_port | confined_port\n\
        required = core_anchor\n\
        bypass_ok = true\n\
    }}\n\
}}\n\
\n\
space public_workspace {{\n\
    parents = {safe_root}:workspace_port\n\
    restrict = pinned\n\
    cadence = 1d\n\
}}\n\
\n\
space local_confined {{\n\
    parents = {safe_root}:confined_port\n\
    zone = confined\n\
    tags = secret\n\
    state = \"state/local_confined.{local_ext}\"\n\
    cadence = 10m\n\
}}\n"
    )
}

/// Maximum `.lmnk 1.0` identifier byte length (`LMNK_SPEC_MAX_IDENT_LEN` single SSOT).
const MAX_IDENT_BYTES: usize = liminika_runtime::LMNK_SPEC_MAX_IDENT_LEN;

/// Reserved keywords and sibling starter space names avoided by [`sanitize_ident`].
const RESERVED_STARTER_IDENTS: &[&str] = &[
    "public_workspace",
    "local_confined",
    "lmnk",
    "space",
    "resource",
    "port",
    "lane",
    "true",
    "false",
];

fn sanitize_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_IDENT_BYTES));
    for ch in raw.chars() {
        if out.len() >= MAX_IDENT_BYTES {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        } else if ch == '-' {
            out.push('_');
        }
    }
    if out.is_empty()
        || !out.as_bytes()[0].is_ascii_alphabetic()
        || RESERVED_STARTER_IDENTS.contains(&out.as_str())
    {
        DEFAULT_STARTER_ROOT_NAME.to_string()
    } else {
        out
    }
}

fn sanitize_header_label(raw: &str) -> String {
    let clean: String = raw
        .chars()
        .filter(|ch| ch.is_ascii_graphic() && *ch != '\\' && *ch != ':')
        .collect();
    if clean.is_empty() {
        format!("starter.{}", liminika_runtime::EXT_BLUEPRINT)
    } else {
        clean
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_ident_enforces_lmnk_length_cap_and_avoids_reserved_and_sibling_collisions() {
        let long_name = "a".repeat(90);
        let sanitized = sanitize_ident(&long_name);
        assert_eq!(sanitized.len(), MAX_IDENT_BYTES);
        assert!(sanitized.bytes().all(|b| b == b'a'));

        for reserved in [
            "public_workspace",
            "PUBLIC-WORKSPACE",
            "local_confined",
            "space",
            "resource",
            "lmnk",
            "123_digits",
            "_leading_underscore",
            "",
        ] {
            assert_eq!(
                sanitize_ident(reserved),
                DEFAULT_STARTER_ROOT_NAME,
                "expected fallback for {reserved:?}"
            );
            let rendered = render_starter_blueprint("test.lmnk", reserved);
            assert!(
                liminika_spec::parse_and_validate_lmnk(&rendered).is_ok(),
                "starter blueprint must validate for input {reserved:?}"
            );
        }

        let long_rendered = render_starter_blueprint("long.lmnk", &long_name);
        assert!(liminika_spec::parse_and_validate_lmnk(&long_rendered).is_ok());
    }
}
