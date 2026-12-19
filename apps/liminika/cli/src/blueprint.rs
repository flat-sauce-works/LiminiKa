// name: apps/liminika/cli/src/blueprint.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory starter `.lmnk` blueprint generator for `liminika init` (`0 std::fs`,
//! `0 std::net`, `0 std::time`, `0 std::process`, `0` direct `Rank 0` imports).

/// Default root space identifier emitted when no custom identifier is supplied.
pub const DEFAULT_STARTER_ROOT_NAME: &str = "starter_hub";

/// Renders a self-contained starter `.lmnk` blueprint containing both portable public spaces
/// (`starter_hub`, `public_workspace`) and a statically confined `local_only` isolation space
/// (`local_confined`).
///
/// The emitted specification passes `liminika check`, `liminika verify --simulate`, and
/// `liminika pack --detach-local` out of the box.
#[must_use]
pub fn render_starter_blueprint(file_label: &str, root_name: &str) -> String {
    let safe_root = sanitize_ident(root_name);
    let safe_label = sanitize_header_label(file_label);
    format!(
        "// name: {safe_label}\n\
// SPDX-License-Identifier: MIT OR Apache-2.0\n\
\n\
space {safe_root} {{\n\
    role = anchor\n\
    allow_bypass = true\n\
    allow_unfold = true\n\
    sig_hint = 0x10203040\n\
    decay_unit_sec = 3600\n\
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
        required = core_anchor\n\
        bypass_ok = true\n\
        egress_path = true\n\
    }}\n\
\n\
    lane local_confined_lane {{\n\
        ports = core_anchor | workspace_port | confined_port\n\
        required = core_anchor\n\
        bypass_ok = true\n\
    }}\n\
\n\
    space public_workspace {{\n\
        parent_port = workspace_port\n\
        role = subspace | temporal\n\
        restrict = pinned\n\
        allow_bypass = true\n\
        sig_hint = 0x20304050\n\
        decay_unit_sec = 86400\n\
    }}\n\
\n\
    space local_confined {{\n\
        parent_port = confined_port\n\
        role = subspace | temporal\n\
        local_only = true\n\
        tags = secret | local_only\n\
        restrict = local_only | no_egress\n\
        state = \"state/local_confined.lmnkl\"\n\
        allow_bypass = true\n\
        sig_hint = 0x40506070\n\
        decay_unit_sec = 600\n\
    }}\n\
}}\n"
    )
}

fn sanitize_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        } else if ch == '-' {
            out.push('_');
        }
    }
    if out.is_empty() || !out.as_bytes()[0].is_ascii_alphabetic() {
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
        "starter.lmnk".to_string()
    } else {
        clean
    }
}
