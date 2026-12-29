// name: fuzz/fuzz_targets/lmnk_spec.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! libFuzzer target exercising `.lmnk 1.0` parsing, detachment, and archive/OS path guards.

#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use liminika_platform_fs::validate_windows_style_output_path;
use liminika_runtime::{
    TopologyGraph, compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual,
    validate_archive_relative_path, validate_path_segment,
};
use liminika_spec::{LMNK_SPEC_MAX_INPUT_BYTES, parse_and_validate_lmnk};

fn exercise_lmnk_document(text: &str) {
    // Structure-only .lmnk lexer/parser/validator + canonical round-trip fuzzing.
    if let Ok(doc) = parse_and_validate_lmnk(text) {
        // Canonical rendering of any valid document must round-trip idempotently whenever the
        // expanded pretty-printed text stays within the 1 MiB lexer DoS cap.
        let canonical = doc.render_canonical();
        if canonical.len() <= LMNK_SPEC_MAX_INPUT_BYTES {
            let reparsed_doc = parse_and_validate_lmnk(&canonical)
                .expect("canonical render of a valid .lmnk document must re-parse and validate");
            assert_eq!(
                reparsed_doc.render_canonical(),
                canonical,
                "canonical rendering must be idempotent"
            );
        }

        // `detach_local()` must strip all confined elements and remain strictly idempotent.
        let detached = doc.detach_local();
        assert!(
            !detached.has_local_elements(),
            "detach_local() must strip all zone = confined spaces and state paths"
        );
        assert_eq!(
            detached.detach_local(),
            detached,
            "detach_local() must be idempotent"
        );

        let rendered = detached.render_canonical();
        if !detached.spaces.is_empty() && rendered.len() <= LMNK_SPEC_MAX_INPUT_BYTES {
            let reparsed = parse_and_validate_lmnk(&rendered).expect(
                "canonical render of a non-empty detached .lmnk document must re-parse and validate",
            );
            assert!(
                !reparsed.has_local_elements(),
                "re-parsed detached .lmnk document must remain strictly portable"
            );
            assert_eq!(
                reparsed.render_canonical(),
                rendered,
                "canonical rendering of detached .lmnk must be idempotent"
            );
        }

        let full_graph = compile_spec_to_blueprint(
            &doc,
            "fuzz.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .ok()
        .and_then(|bp| TopologyGraph::from_blueprint(&bp).ok());

        let detached_graph = compile_spec_to_blueprint(
            &detached,
            "fuzz.lmnk",
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .ok()
        .and_then(|bp| TopologyGraph::from_blueprint(&bp).ok());

        if let (Some(full), Some(det)) = (full_graph, detached_graph) {
            assert_eq!(
                full.public_base_crc32(),
                det.public_base_crc32(),
                "detach_local() must preserve public_base_crc32 bit-for-bit"
            );
            // Active-only-cites-Active and multi-parent DAG bounds must hold on every compiled graph.
            let all_local = full.filter_spaces_scoped(
                liminika_runtime::MapFilter::All,
                liminika_runtime::TelemetryScope::LocalInclusive,
            );
            assert_eq!(
                all_local.len(),
                full.len(),
                "diamond-safe DFS must visit every DAG space strictly once"
            );
            for idx in 0..full.len() {
                let id = liminika_runtime::SpaceId(idx as u32);
                let parents = full.parents(id);
                assert!(parents.len() <= liminika_runtime::MAX_LAYER_PARENTS);
                assert_eq!(parents.len(), full.parent_ports(id).len());
                let valid_mask = if parents.is_empty() {
                    0u8
                } else {
                    (1u8 << parents.len()) - 1
                };
                assert_eq!(full.required_parent_mask(id) & !valid_mask, 0);
                let dom = full.root_domain(id).expect("valid space id");
                if dom.is_active() {
                    for &parent_id in parents {
                        assert!(
                            full.root_domain(parent_id).is_some_and(|d| d.is_active()),
                            "active space must never have a passive parent"
                        );
                    }
                    for link in full.cross_links(id) {
                        assert!(
                            full.root_domain(link.target).is_some_and(|d| d.is_active()),
                            "active space must never observe a passive target"
                        );
                    }
                }
            }
        }
    }
}

/// Zero-dependency structure-aware `.lmnk 1.0` generator exercising multi-parent `parents = a:p0 | b:1`,
/// `required_parents`, `observes`, 6 orthogonal axes, and `zone = confined` detachment.
fn synthesize_structured_lmnk(data: &[u8]) -> String {
    let b = |idx: usize| data.get(idx).copied().unwrap_or(0);
    let domains = ["state", "contact", "trace", "verify"];
    let modes = ["strict", "residual"];
    let d0 = domains[usize::from(b(0)) & 0x01]; // active root
    let d1 = domains[usize::from(b(1)) & 0x03];
    let d2 = domains[usize::from(b(2)) & 0x03];
    let mode_mid = modes[usize::from(b(3)) & 0x01];
    let bypass_mid = if (b(4) & 1) == 0 { "true" } else { "false" };
    let temporal_mid = if (b(4) & 2) == 0 {
        "temporal"
    } else {
        "timeless"
    };
    let mid_confined = (b(4) & 4) != 0;
    let leaf_confined = (b(4) & 8) != 0;
    let req_parent = match b(5) & 0x03 {
        0 => "",
        1 => "    required_parents = root_a\n",
        2 => "    required_parents = root_a | root_b\n",
        _ => "    required_parents = root_b\n",
    };
    let port_spec = if (b(6) & 1) == 0 {
        "parents = root_a:p0 | root_b:1"
    } else {
        "parents = root_a | root_b:p1"
    };
    let obs_line = if (b(6) & 2) != 0 {
        "    observes = root_a\n"
    } else {
        ""
    };
    let cadence_root = if (b(6) & 4) != 0 {
        "    cadence = 60s\n"
    } else {
        "    cadence = 0s\n"
    };
    let mid_zone = if mid_confined {
        "    zone = confined\n    state = \"state/mid.lmnkl\"\n"
    } else {
        "    zone = public\n"
    };
    let leaf_zone = if leaf_confined {
        "    zone = confined\n    state = \"state/leaf.lmnkl\"\n"
    } else {
        "    zone = public\n"
    };

    format!(
        "lmnk 1.0\n\
         space root_a {{\n\
         \x20   domain = {d0}\n\
         {cadence_root}\
         \x20   port p0 {{ role = anchor }}\n\
         }}\n\
         space root_b {{\n\
         \x20   domain = {d1}\n\
         \x20   port p0 {{ role = anchor }}\n\
         \x20   port p1 {{ role = temporal }}\n\
         }}\n\
         space mid {{\n\
         \x20   domain = {d2}\n\
         \x20   {port_spec}\n\
         {req_parent}\
         {obs_line}\
         {mid_zone}\
         \x20   mode = {mode_mid}\n\
         \x20   bypass = {bypass_mid}\n\
         \x20   temporal = {temporal_mid}\n\
         \x20   port p0 {{ role = subspace }}\n\
         }}\n\
         space leaf {{\n\
         \x20   domain = {d2}\n\
         \x20   parents = mid:p0 | root_a:p0\n\
         {leaf_zone}\
         }}\n"
    )
}

fuzz_target!(|data: &[u8]| {
    if let Ok(text) = core::str::from_utf8(data) {
        // 1. OS-independent path_guard & Windows-style path policy fuzzing (0 std::fs).
        let _ = validate_archive_relative_path(text);
        let _ = validate_path_segment(text);
        let _ = validate_windows_style_output_path(text);

        // 2. Raw UTF-8 `.lmnk` parsing & round-trip.
        exercise_lmnk_document(text);
    }

    // 3. Structure-aware `.lmnk 1.0` multi-parent DAG + 6-axis + `detach_local` fuzzing.
    if !data.is_empty() {
        let structured = synthesize_structured_lmnk(data);
        exercise_lmnk_document(&structured);
    }
});
