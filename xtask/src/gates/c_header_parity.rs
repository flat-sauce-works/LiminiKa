// name: xtask/src/gates/c_header_parity.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Mechanical Rust (`substrate/{abstraction/*,interpretation/ffi}`) <-> C header
//! (`ffi/include/liminika/lmnk_types.h`) wire-constant parity verifier.
//!
//! Ensures every numeric `#define LMNK_*` macro and `LMNK_ABI_VERSION_STRING` in `lmnk_types.h`
//! matches its canonical Rust constant bit-for-bit without drifting across C-ABI `0x0000_0B00`,
//! while keeping the C-ABI version axis decoupled from the Container Format version axis.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::scanner::{
    eval_const_expr, parse_c_abi_version_string, parse_c_header_defines,
    strip_comments_preserve_lines, strip_literals_preserve_lines,
};

/// Rust constant source files forming the wire-constant SSOT chain.
const RUST_WIRE_CONST_FILES: &[&str] = &[
    "substrate/abstraction/liminal/src/invariants.rs",
    "substrate/abstraction/kernel/src/invariants.rs",
    "substrate/abstraction/core/src/invariants.rs",
    "substrate/interpretation/ffi/src/types.rs",
];

/// Relative path to the public C-ABI types header.
pub use crate::envelope::C_TYPES_HEADER_REL_PATH;

/// Explicit 1:1 mapping from C `#define` macro names in `lmnk_types.h` to Rust `pub const` names
/// strictly when the Rust name is neither identical to the C macro nor equal to stripping `LMNK_`.
const EXPLICIT_C_TO_RUST_MAP: &[(&str, &str)] = &[
    ("LMNK_REJECT_ALLOW", "REJECT_CODE_ALLOW"),
    ("LMNK_REJECT_MASK_UNOBSERVED", "REJECT_CODE_MASK_UNOBSERVED"),
    ("LMNK_REJECT_VETO_UNDEFINED", "REJECT_CODE_VETO_UNDEFINED"),
    ("LMNK_LACUNA_UNOBSERVED", "LACUNA_CODE_UNOBSERVED"),
    ("LMNK_LACUNA_INTERIOR", "LACUNA_CODE_INTERIOR"),
    ("LMNK_LACUNA_EXTERIOR", "LACUNA_CODE_EXTERIOR"),
    ("LMNK_LACUNA_UNDEFINED", "LACUNA_CODE_UNDEFINED"),
    ("LMNK_CLEARANCE_NONE", "CLEARANCE_CODE_NONE"),
    ("LMNK_CLEARANCE_OBSERVED", "CLEARANCE_CODE_OBSERVED"),
    ("LMNK_CLEARANCE_ACTION", "CLEARANCE_CODE_ACTION"),
    ("LMNK_CLEARANCE_COMMIT", "CLEARANCE_CODE_COMMIT"),
    (
        "LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD",
        "POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK",
    ),
    ("LMNK_SECTION_TRACE_BANK", "SECTION_KIND_TRACE_BANK"),
    ("LMNK_SECTION_BOUND_BANK", "SECTION_KIND_BOUND_BANK"),
    ("LMNK_SECTION_KERNEL_STATE", "SECTION_KIND_KERNEL_STATE"),
    ("LMNK_SECTION_PROVENANCE", "SECTION_KIND_PROVENANCE"),
    ("LMNK_SECTION_CONTENT_HASH", "SECTION_KIND_CONTENT_HASH"),
    ("LMNK_SECTION_SIGNATURE", "SECTION_KIND_SIGNATURE"),
];

/// Parses `pub const <NAME>: <TY> = <EXPR>;` items from Rust sources into a deterministic value map.
pub fn parse_rust_wire_consts(sources: &[&str]) -> BTreeMap<String, i128> {
    let mut raw_defs: Vec<(String, String)> = Vec::new();
    for &src in sources {
        let clean = strip_literals_preserve_lines(&strip_comments_preserve_lines(src));
        let mut rest = clean.as_str();
        while let Some(pos) = rest.find("pub const ") {
            let after = &rest[pos + "pub const ".len()..];
            if after.starts_with("fn ") {
                rest = after;
                continue;
            }
            let Some(semi) = after.find(';') else {
                break;
            };
            let stmt = &after[..semi];
            if let Some((lhs, rhs)) = stmt.split_once('=')
                && let Some((name, _ty)) = lhs.split_once(':')
            {
                let name = name.trim();
                if !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                {
                    raw_defs.push((name.to_string(), rhs.trim().to_string()));
                }
            }
            rest = &after[semi + 1..];
        }
    }

    let mut env = BTreeMap::new();
    for _pass in 0..8 {
        let mut progress = false;
        for (name, expr) in &raw_defs {
            if env.contains_key(name) {
                continue;
            }
            if let Ok(val) = eval_const_expr(expr, &env) {
                env.insert(name.clone(), val);
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    env
}

/// Compares all numeric `#define LMNK_*` macros and `LMNK_ABI_VERSION_STRING` parsed from
/// `header_text` against `rust_consts`.
pub fn audit_c_header_against_rust_consts(
    header_text: &str,
    rust_consts: &BTreeMap<String, i128>,
) -> Vec<String> {
    let c_consts = match parse_c_header_defines(header_text) {
        Ok(map) => map,
        Err(errs) => return errs,
    };
    if c_consts.is_empty() {
        return vec![format!(
            "C-header parity gate: zero numeric `#define LMNK_*` macros parsed from \
             {C_TYPES_HEADER_REL_PATH}"
        )];
    }

    let explicit_map: BTreeMap<&str, &str> = EXPLICIT_C_TO_RUST_MAP.iter().copied().collect();
    let mut violations = Vec::new();

    if let (Some(&maj), Some(&min), Some(&pat)) = (
        rust_consts.get("LMNK_ABI_VERSION_MAJOR"),
        rust_consts.get("LMNK_ABI_VERSION_MINOR"),
        rust_consts.get("LMNK_ABI_VERSION_PATCH"),
    ) {
        let expected_ver = format!("{maj}.{min}.{pat}");
        match parse_c_abi_version_string(header_text) {
            Some(c_ver) if c_ver == expected_ver => {}
            Some(c_ver) => violations.push(format!(
                "C-header parity gate: `LMNK_ABI_VERSION_STRING` (\"{c_ver}\") disagrees with \
                 Rust version \"{expected_ver}\""
            )),
            None => violations.push(format!(
                "C-header parity gate: missing `#define LMNK_ABI_VERSION_STRING \"{expected_ver}\"` \
                 in {C_TYPES_HEADER_REL_PATH}"
            )),
        }
    } else {
        violations.push(
            "C-header parity gate: missing Rust LMNK_ABI_VERSION_MAJOR/MINOR/PATCH constants"
                .to_string(),
        );
    }

    for (c_name, &c_val) in &c_consts {
        let rust_name = explicit_map
            .get(c_name.as_str())
            .copied()
            .unwrap_or_else(|| {
                if rust_consts.contains_key(c_name.as_str()) {
                    c_name.as_str()
                } else {
                    c_name.strip_prefix("LMNK_").unwrap_or(c_name.as_str())
                }
            });

        let Some(&rust_val) = rust_consts.get(rust_name) else {
            violations.push(format!(
                "C-header parity gate: `{c_name}` (={c_val}) has no matching Rust constant \
                 `{rust_name}`"
            ));
            continue;
        };
        if c_val != rust_val {
            violations.push(format!(
                "C-header parity gate: `{c_name}` ({c_val} / 0x{c_val:X}) disagrees with Rust \
                 `{rust_name}` ({rust_val} / 0x{rust_val:X})"
            ));
        }
    }

    for req_axis in [
        "LMNK_ABI_VERSION_MAJOR",
        "LMNK_ABI_VERSION_MINOR",
        "LMNK_ABI_VERSION_PATCH",
        "LMNK_ABI_VERSION_HEX",
        "LMNK_CONTAINER_FORMAT_VERSION_MAJOR",
        "LMNK_CONTAINER_FORMAT_VERSION_MINOR",
        "LMNK_CONTAINER_FORMAT_VERSION",
    ] {
        if !c_consts.contains_key(req_axis) {
            violations.push(format!(
                "C-header parity gate: independent version axis macro `{req_axis}` missing in \
                 {C_TYPES_HEADER_REL_PATH}"
            ));
        }
    }

    violations
}

/// Parses `project(LiminiKa VERSION <X.Y.Z> ...)` from `ffi/CMakeLists.txt`.
pub fn parse_cmake_project_version(cmake_text: &str) -> Option<String> {
    for raw_line in cmake_text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        let Some(rest) = line.strip_prefix("project(") else {
            continue;
        };
        let tokens: Vec<&str> = rest.trim_end_matches(')').split_whitespace().collect();
        for pair in tokens.windows(2) {
            if pair[0] == "VERSION" {
                return Some(pair[1].trim_end_matches(')').to_string());
            }
        }
    }
    None
}

/// Verifies `Rust ABI_VERSION_{MAJOR,MINOR,PATCH} == ffi/CMakeLists.txt == lmnk_types.h`
/// C-ABI version parity (decoupled from Cargo crate SemVer) and `lmnk_abi.h` include invariant.
pub fn audit_cmake_c_abi_version_parity(
    expected_abi_ver: &str,
    cmake_text: &str,
    header_text: &str,
    abi_header_text: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    match parse_cmake_project_version(cmake_text) {
        Some(cmake_ver) if cmake_ver == expected_abi_ver => {}
        Some(cmake_ver) => violations.push(format!(
            "Version parity gate: `ffi/CMakeLists.txt` project VERSION (\"{cmake_ver}\") \
             disagrees with canonical C-ABI version (\"{expected_abi_ver}\")"
        )),
        None => violations.push(
            "Version parity gate: missing `project(LiminiKa VERSION ...)` in `ffi/CMakeLists.txt`"
                .to_string(),
        ),
    }
    match parse_c_abi_version_string(header_text) {
        Some(c_ver) if c_ver == expected_abi_ver => {}
        Some(c_ver) => violations.push(format!(
            "Version parity gate: `{C_TYPES_HEADER_REL_PATH}` `LMNK_ABI_VERSION_STRING` \
             (\"{c_ver}\") disagrees with canonical C-ABI version (\"{expected_abi_ver}\")"
        )),
        None => violations.push(format!(
            "Version parity gate: missing `LMNK_ABI_VERSION_STRING` in `{C_TYPES_HEADER_REL_PATH}`"
        )),
    }
    if !abi_header_text.contains("#include \"lmnk_types.h\"") {
        violations.push(
            "Version parity gate: `ffi/include/liminika/lmnk_abi.h` must `#include \"lmnk_types.h\"`"
                .to_string(),
        );
    }
    violations
}

/// Runs the mechanical Rust <-> `ffi/include/liminika/lmnk_types.h` constant parity check and
/// Rust ABI <-> CMake <-> C-header version parity verification.
pub fn check_c_header_constant_parity(repo_root: &Path) -> Vec<String> {
    let mut owned_sources = Vec::with_capacity(RUST_WIRE_CONST_FILES.len());
    for &rel in RUST_WIRE_CONST_FILES {
        let full = repo_root.join(rel);
        match fs::read_to_string(&full) {
            Ok(s) => owned_sources.push(s),
            Err(e) => {
                return vec![format!("C-header parity gate: failed to read `{rel}`: {e}")];
            }
        }
    }
    let refs: Vec<&str> = owned_sources.iter().map(String::as_str).collect();
    let rust_consts = parse_rust_wire_consts(&refs);

    let header_path = repo_root.join(C_TYPES_HEADER_REL_PATH);
    let header_text = match fs::read_to_string(&header_path) {
        Ok(s) => s,
        Err(e) => {
            return vec![format!(
                "C-header parity gate: failed to read `{C_TYPES_HEADER_REL_PATH}`: {e}"
            )];
        }
    };
    let mut violations = audit_c_header_against_rust_consts(&header_text, &rust_consts);

    // Also verify `substrate/interpretation/ffi/src/lib.rs` `ABI_VERSION_CSTR` matches `MAJOR.MINOR.PATCH`.
    let expected_abi_ver = match (
        rust_consts.get("LMNK_ABI_VERSION_MAJOR"),
        rust_consts.get("LMNK_ABI_VERSION_MINOR"),
        rust_consts.get("LMNK_ABI_VERSION_PATCH"),
    ) {
        (Some(&maj), Some(&min), Some(&pat)) => {
            let ver = format!("{maj}.{min}.{pat}");
            let expected_cstr = format!("c\"{ver}\"");
            match fs::read_to_string(repo_root.join("substrate/interpretation/ffi/src/lib.rs")) {
                Ok(lib_src) => {
                    if !lib_src.contains(&expected_cstr) {
                        violations.push(format!(
                            "C-header parity gate: `substrate/interpretation/ffi/src/lib.rs` missing \
                             `{expected_cstr}` matching LMNK_ABI_VERSION_MAJOR/MINOR/PATCH"
                        ));
                    }
                }
                Err(e) => violations.push(format!(
                    "C-header parity gate: failed to read `substrate/interpretation/ffi/src/lib.rs`: {e}"
                )),
            }
            Some(ver)
        }
        _ => None,
    };

    // Verify canonical C-ABI version == ffi/CMakeLists.txt == lmnk_types.h and `lmnk_abi.h` include.
    let cmake_text = match fs::read_to_string(repo_root.join("ffi/CMakeLists.txt")) {
        Ok(s) => s,
        Err(e) => {
            violations.push(format!(
                "Version parity gate: failed to read `ffi/CMakeLists.txt`: {e}"
            ));
            return violations;
        }
    };
    let abi_header_text =
        match fs::read_to_string(repo_root.join("ffi/include/liminika/lmnk_abi.h")) {
            Ok(s) => s,
            Err(e) => {
                violations.push(format!(
                    "Version parity gate: failed to read `ffi/include/liminika/lmnk_abi.h`: {e}"
                ));
                return violations;
            }
        };
    if let Some(abi_ver) = expected_abi_ver.as_deref() {
        violations.extend(audit_cmake_c_abi_version_parity(
            abi_ver,
            &cmake_text,
            &header_text,
            &abi_header_text,
        ));
    }

    match fs::read_to_string(repo_root.join("ffi/include/liminika/liminika.h")) {
        Ok(umbrella) => {
            if !umbrella.contains("#include \"lmnk_abi.h\"") {
                violations.push(
                    "Version parity gate: `ffi/include/liminika/liminika.h` must `#include \"lmnk_abi.h\"`"
                        .to_string(),
                );
            }
        }
        Err(e) => violations.push(format!(
            "Version parity gate: failed to read umbrella header `ffi/include/liminika/liminika.h`: {e}"
        )),
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_c_header_matches_rust_wire_consts_1_to_1_and_catches_drift() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let hits = check_c_header_constant_parity(root);
        assert!(
            hits.is_empty(),
            "live C header vs Rust constant mismatch: {hits:?}"
        );

        let header = fs::read_to_string(root.join(C_TYPES_HEADER_REL_PATH)).expect("read header");
        let parsed_c = parse_c_header_defines(&header).expect("parse header defines");
        assert!(
            parsed_c.len() >= 100,
            "expected >= 100 audited C macros, got {}",
            parsed_c.len()
        );

        // Positive control: mutating a single constant in header text must fail immediately.
        let drifted = header.replace("#define LMNK_MAX_PORTS 16U", "#define LMNK_MAX_PORTS 32U");
        let rust_sources: Vec<String> = RUST_WIRE_CONST_FILES
            .iter()
            .map(|rel| fs::read_to_string(root.join(rel)).expect("read rust const file"))
            .collect();
        let refs: Vec<&str> = rust_sources.iter().map(String::as_str).collect();
        let rust_consts = parse_rust_wire_consts(&refs);
        let drift_hits = audit_c_header_against_rust_consts(&drifted, &rust_consts);
        assert!(
            drift_hits
                .iter()
                .any(|v| v.contains("LMNK_MAX_PORTS") && v.contains("32")),
            "expected drift violation on LMNK_MAX_PORTS, got: {drift_hits:?}"
        );
        // Positive control 2: mutating `LMNK_ABI_VERSION_STRING` must also fail closed.
        let drifted_ver = header.replace(
            "#define LMNK_ABI_VERSION_STRING \"0.11.0\"",
            "#define LMNK_ABI_VERSION_STRING \"0.8.0\"",
        );
        let ver_hits = audit_c_header_against_rust_consts(&drifted_ver, &rust_consts);
        assert!(
            ver_hits
                .iter()
                .any(|v| v.contains("LMNK_ABI_VERSION_STRING") && v.contains("0.8.0")),
            "expected drift violation on LMNK_ABI_VERSION_STRING, got: {ver_hits:?}"
        );

        // Positive control 3: C-ABI <-> CMake <-> C-header version parity mirror catches drift.
        let cmake = fs::read_to_string(root.join("ffi/CMakeLists.txt")).expect("read cmake");
        let abi_h =
            fs::read_to_string(root.join("ffi/include/liminika/lmnk_abi.h")).expect("read abi h");
        let abi_ver = "0.11.0";
        assert!(audit_cmake_c_abi_version_parity(abi_ver, &cmake, &header, &abi_h).is_empty());
        let drifted_cmake = cmake.replace("VERSION 0.11.0", "VERSION 0.8.0");
        let cmake_hits = audit_cmake_c_abi_version_parity(abi_ver, &drifted_cmake, &header, &abi_h);
        assert!(
            cmake_hits
                .iter()
                .any(|v| v.contains("ffi/CMakeLists.txt") && v.contains("0.8.0")),
            "expected CMake version drift catch, got: {cmake_hits:?}"
        );
        let drifted_abi = abi_h.replace("#include \"lmnk_types.h\"", "");
        let abi_hits = audit_cmake_c_abi_version_parity(abi_ver, &cmake, &header, &drifted_abi);
        assert!(
            abi_hits.iter().any(|v| v.contains("lmnk_abi.h")),
            "expected missing lmnk_types.h include catch, got: {abi_hits:?}"
        );
    }
}
