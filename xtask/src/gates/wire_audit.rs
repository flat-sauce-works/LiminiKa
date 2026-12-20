// name: xtask/src/gates/wire_audit.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Static Wire Contract 1 & Layout Contract 2 structural anti-rot gates driven by [`crate::envelope`]:
//! - **Wire Contract 1a**: Every wire bit-flag constant (`POLICY_TAG_*`, `RESTRICT_*`, `PORT_OBS_FLAG_*`,
//!   `PULSE_FLAG_*`, `TOPOLOGY_FLAG_*`, `PORT_ROLE_*`, `LANE_FLAG_*`, `BOUND_FLAG_*`, `LENS_FLAG_*`,
//!   `JUNCTION_MATCH_FLAG_*`, `TRACE_SLOT_FLAG_*`, `CONTAINER_FLAG_*`, `LMNK_DECISION_FLAG_*`) has
//!   at least one live non-definition, non-`use` production reference.
//! - **Wire Contract 1b**: Every C-ABI `LMNK_ERR_*` status code (excluding `MONITORED_C_ERR_EXCLUSIONS`)
//!   is actually emitted in `substrate/interpretation/ffi/src/` production code outside `lmnk_status_to_string`.
//! - **Wire Contract 1c**: Every non-reserved field of every [`MONITORED_WIRE_PODS`] `#[repr(C)]` struct
//!   obeys its [`PodDirection`] contract (non-write production reads for `Input`/`Bidirectional`;
//!   production writes plus consumer reads for `Output`).
//! - **Layout Contract 2a**: Every `typedef struct` in `lmnk_types.h` is transitively reachable from
//!   `lmnk_abi.h` function declarations (zero unused C structs).
//! - **Layout Contract 2b**: `ffi/tests/test_c_abi_smoke.cpp` carries 100% compile-time `sizeof`, `alignof`,
//!   and per-field `offsetof` assertions for every `typedef struct` in `lmnk_types.h`.
//! - **Layout Contract 2c**: Every monitored `Input`/`Bidirectional` POD carrying a `reserved` field has
//!   non-zero `reserved` rejection test coverage.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::Path;

use crate::envelope::{
    C_ABI_HEADER_REL_PATH, C_ABI_SMOKE_TEST_REL_PATH, CALLER_OR_SPEC_ONLY_FLAGS,
    MONITORED_C_ERR_EXCLUSIONS, MONITORED_FLAG_PREFIXES, MONITORED_WIRE_PODS,
    MonitoredCErrExclusion, MonitoredWirePod, PodDirection, WIRE_FLAG_LEDGER_FILES,
};
use crate::gates::c_header_parity::{C_TYPES_HEADER_REL_PATH, parse_c_header_defines};
#[cfg(test)]
use crate::scanner::ParsedRustFile;
use crate::scanner::{
    RepoTree, is_ident_cont, is_ident_start, iter_idents, read_ident, skip_ws,
    strip_comments_preserve_lines, strip_literals_preserve_lines,
};

/// Parsed C `typedef struct` descriptor extracted from `lmnk_types.h`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCStruct {
    /// Typedef alias name (e.g., `lmnk_boundary_pulse_t`).
    pub alias: String,
    /// Ordered field names declared inside the struct body.
    pub fields: Vec<String>,
    /// All type identifiers referenced inside the struct body (for reachability graph).
    pub referenced_types: BTreeSet<String>,
}

/// Removes `use ...;` statements (including `pub use ...;`) from stripped Rust code so re-exports
/// never masquerade as live production references.
fn strip_use_statements(code: &str) -> String {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if let Some((ident, next)) = read_ident(code, i) {
            if ident == "use" {
                let prev_ok = i == 0 || !is_ident_cont(bytes[i - 1]);
                let after_ws = skip_ws(bytes, next);
                if prev_ok && after_ws > next {
                    let mut j = after_ws;
                    let mut brace_depth = 0usize;
                    while j < n {
                        match bytes[j] {
                            b'{' => brace_depth += 1,
                            b'}' => brace_depth = brace_depth.saturating_sub(1),
                            b';' if brace_depth == 0 => {
                                j += 1;
                                break;
                            }
                            b'\n' => out.push('\n'),
                            _ => {}
                        }
                        j += 1;
                    }
                    i = j;
                    continue;
                }
            }
            out.push_str(ident);
            i = next;
        } else {
            let ch = code[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Strips `struct <Name> { ... }` definitions from Rust code so field declarations inside the
/// struct body do not count as reads or writes.
fn strip_struct_definitions(code: &str) -> String {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if let Some((ident, next)) = read_ident(code, i) {
            if ident == "struct" {
                let name_pos = skip_ws(bytes, next);
                if let Some((_, after_name)) = read_ident(code, name_pos) {
                    let mut j = after_name;
                    while j < n && !matches!(bytes[j], b'{' | b';' | b'(') {
                        j += 1;
                    }
                    if j < n && bytes[j] == b'{' {
                        let mut depth = 0usize;
                        while j < n {
                            if bytes[j] == b'{' {
                                depth += 1;
                            } else if bytes[j] == b'}' {
                                depth = depth.saturating_sub(1);
                                if depth == 0 {
                                    j += 1;
                                    break;
                                }
                            } else if bytes[j] == b'\n' {
                                out.push('\n');
                            }
                            j += 1;
                        }
                        i = j;
                        continue;
                    }
                }
            }
            out.push_str(ident);
            i = next;
        } else {
            let ch = code[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Strips the body of a named Rust function `fn <target>(...) { ... }` from stripped Rust code.
fn strip_named_fn_body(code: &str, target_fn: &str) -> String {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if let Some((ident, next)) = read_ident(code, i) {
            if ident == "fn" {
                let name_pos = skip_ws(bytes, next);
                if let Some((name, after_name)) = read_ident(code, name_pos)
                    && name == target_fn
                {
                    let mut j = after_name;
                    while j < n && bytes[j] != b'{' && bytes[j] != b';' {
                        j += 1;
                    }
                    if j < n && bytes[j] == b'{' {
                        let mut depth = 0usize;
                        while j < n {
                            if bytes[j] == b'{' {
                                depth += 1;
                            } else if bytes[j] == b'}' {
                                depth = depth.saturating_sub(1);
                                if depth == 0 {
                                    j += 1;
                                    break;
                                }
                            } else if bytes[j] == b'\n' {
                                out.push('\n');
                            }
                            j += 1;
                        }
                        i = j;
                        continue;
                    }
                }
            }
            out.push_str(ident);
            i = next;
        } else {
            let ch = code[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Extracts all monitored bit-flag `pub const <NAME>:` symbols from ledger sources (excluding
/// composite masks such as `*_KNOWN_*`, `*_MASK`, `*_RESERVED_*`, `*_TRIAD*`, `*_UPWARD_TAINT*`,
/// and `*_PROPAGATED_*`).
#[cfg(test)]
pub fn extract_monitored_flag_consts(sources: &[&str]) -> Vec<String> {
    let parsed_owned: Vec<ParsedRustFile> = sources
        .iter()
        .map(|&s| ParsedRustFile::from_source(s.to_string()))
        .collect();
    let code_refs: Vec<&str> = parsed_owned.iter().map(ParsedRustFile::prod_code).collect();
    extract_monitored_flag_consts_from_codes(&code_refs)
}

fn extract_monitored_flag_consts_from_codes(codes: &[&str]) -> Vec<String> {
    let mut out = BTreeSet::new();
    for &code in codes {
        let mut rest = code;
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
            if let Some((lhs, _)) = stmt.split_once('=')
                && let Some((name, _)) = lhs.split_once(':')
            {
                let name = name.trim();
                let matches_prefix = MONITORED_FLAG_PREFIXES.iter().any(|p| name.starts_with(p));
                let is_composite_mask = name.contains("KNOWN")
                    || name.ends_with("_MASK")
                    || name.contains("RESERVED")
                    || name.contains("TRIAD")
                    || name.contains("UPWARD_TAINT")
                    || name.contains("PROPAGATED");
                if matches_prefix && !is_composite_mask {
                    out.insert(name.to_string());
                }
            }
            rest = &after[semi + 1..];
        }
    }
    out.into_iter().collect()
}

/// Returns `true` when `code` (comments, literals, and `#[cfg(test)]` stripped) contains at least
/// one non-write read reference to `.field` (rejecting bare `.field = ...` and `.field[...] = ...`
/// while accepting `==`, `!=`, `|=`, `&=`, `+=`, method calls, arguments, and `let Struct { field }`
/// destructuring).
pub fn has_field_read(code: &str, field: &str) -> bool {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'.' {
            // Skip `..` range or struct-update operators.
            if (i > 0 && bytes[i - 1] == b'.') || (i + 1 < n && bytes[i + 1] == b'.') {
                i += 1;
                continue;
            }
            let name_pos = skip_ws(bytes, i + 1);
            if let Some((ident, after)) = read_ident(code, name_pos)
                && ident == field
            {
                let mut p = skip_ws(bytes, after);
                // Method call `.field(...)` is not a field read.
                if p < n && bytes[p] == b'(' {
                    i = after;
                    continue;
                }
                // Check for bare assignment `.field = expr` (NOT `==`).
                if p < n && bytes[p] == b'=' && bytes.get(p + 1) != Some(&b'=') {
                    i = after;
                    continue;
                }
                // Check for indexed element assignment `.field[...] = expr`.
                if p < n && bytes[p] == b'[' {
                    let mut depth = 0usize;
                    while p < n {
                        if bytes[p] == b'[' {
                            depth += 1;
                        } else if bytes[p] == b']' {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                p += 1;
                                break;
                            }
                        }
                        p += 1;
                    }
                    p = skip_ws(bytes, p);
                    if p < n && bytes[p] == b'=' && bytes.get(p + 1) != Some(&b'=') {
                        i = p + 1;
                        continue;
                    }
                }
                return true;
            }
        }
        i += 1;
    }

    // Also accept struct destructuring `let <Ident> { ... field ... } =` or `Self { ... } =`.
    let mut pos = 0usize;
    while pos < n {
        if let Some((ident, next)) = read_ident(code, pos) {
            if ident == "let" {
                let mut j = skip_ws(bytes, next);
                while j < n && !matches!(bytes[j], b'{' | b'=' | b';') {
                    j += 1;
                }
                if j < n && bytes[j] == b'{' {
                    let body_start = j + 1;
                    let mut depth = 1usize;
                    j += 1;
                    while j < n && depth > 0 {
                        if bytes[j] == b'{' {
                            depth += 1;
                        } else if bytes[j] == b'}' {
                            depth -= 1;
                        }
                        j += 1;
                    }
                    let body_end = j.saturating_sub(1);
                    let after_brace = skip_ws(bytes, j);
                    if after_brace < n
                        && bytes[after_brace] == b'='
                        && iter_idents(&code[body_start..body_end])
                            .iter()
                            .any(|&(_, id)| id == field)
                    {
                        return true;
                    }
                    pos = j;
                    continue;
                }
            }
            pos = next;
        } else {
            pos += 1;
        }
    }

    false
}

/// Returns `true` when `code` (struct definitions, comments, literals stripped) contains at least
/// one write or struct-literal initialization for `field`.
pub fn has_field_write(code_without_structs: &str, field: &str) -> bool {
    let bytes = code_without_structs.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'.' {
            let name_pos = skip_ws(bytes, i + 1);
            if let Some((ident, after)) = read_ident(code_without_structs, name_pos)
                && ident == field
            {
                let mut p = skip_ws(bytes, after);
                if p < n && bytes[p] == b'[' {
                    let mut depth = 0usize;
                    while p < n {
                        if bytes[p] == b'[' {
                            depth += 1;
                        } else if bytes[p] == b']' {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                p += 1;
                                break;
                            }
                        }
                        p += 1;
                    }
                    p = skip_ws(bytes, p);
                }
                if p < n && bytes[p] == b'=' && bytes.get(p + 1) != Some(&b'=') {
                    return true;
                }
                if p + 1 < n
                    && matches!(bytes[p], b'|' | b'&' | b'+' | b'-')
                    && bytes[p + 1] == b'='
                {
                    return true;
                }
            }
            i += 1;
            continue;
        }
        if let Some((ident, after)) = read_ident(code_without_structs, i) {
            if ident == field {
                let p = skip_ws(bytes, after);
                if p < n && bytes[p] == b':' && bytes.get(p + 1) != Some(&b':') {
                    return true;
                }
                // Rust struct-literal field-init shorthand: `Struct { ..., field, ... }`.
                if p < n && matches!(bytes[p], b',' | b'}') {
                    let mut prev = i;
                    while prev > 0 && bytes[prev - 1].is_ascii_whitespace() {
                        prev -= 1;
                    }
                    if prev > 0 && matches!(bytes[prev - 1], b',' | b'{') {
                        return true;
                    }
                }
            }
            i = after;
        } else {
            i += 1;
        }
    }
    false
}

/// Pure Wire Contract 1a checker: verifies every monitored bit-flag constant appears at least once in
/// `prod_code_without_ledgers_and_uses` (unless explicitly tracked in `allowlist`, verified
/// bidirectionally so stale entries fail closed).
pub fn audit_live_bit_flags(
    flag_consts: &[String],
    prod_code_without_ledgers_and_uses: &str,
    allowlist: &[(&str, &str)],
) -> Vec<String> {
    let live_idents: BTreeSet<&str> = iter_idents(prod_code_without_ledgers_and_uses)
        .into_iter()
        .map(|(_, id)| id)
        .collect();
    let flag_set: BTreeSet<&str> = flag_consts.iter().map(String::as_str).collect();
    let mut violations = Vec::new();
    for flag in flag_consts {
        let is_live = live_idents.contains(flag.as_str());
        let is_allowed = allowlist.iter().any(|&(name, _)| name == flag.as_str());
        if !is_live && !is_allowed {
            violations.push(format!(
                "Wire audit (Wire Contract 1a bit-flag): `{flag}` has zero live production references \
                 outside invariant ledgers and `use` imports"
            ));
        } else if is_live && is_allowed {
            violations.push(format!(
                "Wire audit (Wire Contract 1a stale allowlist): `{flag}` now has live production \
                 references; remove from CALLER_OR_SPEC_ONLY_FLAGS"
            ));
        }
    }
    for &(name, _) in allowlist {
        if !flag_set.contains(name) {
            violations.push(format!(
                "Wire audit (Wire Contract 1a ghost allowlist): `{name}` in CALLER_OR_SPEC_ONLY_FLAGS \
                 no longer exists in wire flag ledgers"
            ));
        }
    }
    violations
}

/// Pure Wire Contract 1b checker: verifies every `LMNK_ERR_*` macro in `c_header_text` (outside
/// `exclusions`) is actually emitted in `ffi_prod_without_types_or_to_string`.
pub fn audit_c_err_real_emission(
    c_header_text: &str,
    ffi_prod_without_types_or_to_string: &str,
    exclusions: &[MonitoredCErrExclusion],
) -> Vec<String> {
    let defines = match parse_c_header_defines(c_header_text) {
        Ok(d) => d,
        Err(errs) => return errs,
    };
    let live_idents: BTreeSet<&str> = iter_idents(ffi_prod_without_types_or_to_string)
        .into_iter()
        .map(|(_, id)| id)
        .collect();
    let mut violations = Vec::new();
    for name in defines.keys().filter(|k| k.starts_with("LMNK_ERR_")) {
        if exclusions.iter().any(|ex| ex.macro_name == name.as_str()) {
            continue;
        }
        if !live_idents.contains(name.as_str()) {
            violations.push(format!(
                "Wire audit (Wire Contract 1b C-ABI error): `{name}` is declared in \
                 {C_TYPES_HEADER_REL_PATH} but never emitted in `substrate/interpretation/ffi/src/` production logic"
            ));
        }
    }
    violations
}

/// Pure Wire Contract 1c checker: verifies every field of every [`MonitoredWirePod`] obeys its
/// [`PodDirection`] contract.
pub fn audit_wire_pod_fields(
    pods: &[MonitoredWirePod],
    prod_core_code: &str,
    consumer_code: &str,
) -> Vec<String> {
    let prod_no_structs = strip_struct_definitions(prod_core_code);
    let mut violations = Vec::new();
    for pod in pods {
        for &field in pod.fields {
            match pod.direction {
                PodDirection::Input | PodDirection::Bidirectional => {
                    if !has_field_read(&prod_no_structs, field) {
                        violations.push(format!(
                            "Wire audit (Wire Contract 1c unread {:?} field): `{}::{field}` (from `{}`) \
                             has zero non-write production reads",
                            pod.direction, pod.rust_name, pod.defining_file
                        ));
                    }
                }
                PodDirection::Output => {
                    if !has_field_write(&prod_no_structs, field) {
                        violations.push(format!(
                            "Wire audit (Wire Contract 1c unwritten Output field): `{}::{field}` \
                             (from `{}`) is never written in production code",
                            pod.rust_name, pod.defining_file
                        ));
                    }
                    if !has_field_read(consumer_code, field) {
                        violations.push(format!(
                            "Wire audit (Wire Contract 1c unread Output field): `{}::{field}` \
                             (from `{}`) has zero consumer reads across host/adapters/tests",
                            pod.rust_name, pod.defining_file
                        ));
                    }
                }
            }
        }
    }
    violations
}

/// Extracts all C `typedef struct` definitions (alias name, field names, referenced types) from
/// `lmnk_types.h`.
pub fn parse_c_structs(header_text: &str) -> Vec<ParsedCStruct> {
    let clean = strip_literals_preserve_lines(&strip_comments_preserve_lines(header_text));
    let bytes = clean.as_bytes();
    let n = bytes.len();

    let mut tag_bodies: BTreeMap<String, (Vec<String>, BTreeSet<String>)> = BTreeMap::new();
    let mut typedef_aliases: Vec<(String, String)> = Vec::new();
    let mut inline_structs: Vec<ParsedCStruct> = Vec::new();

    let mut i = 0usize;
    while i < n {
        let Some((ident, next)) = read_ident(&clean, i) else {
            i += 1;
            continue;
        };

        // Pattern A: `typedef struct <tag> { ... } <alias>;` OR `typedef struct <tag> <alias>;`
        if ident == "typedef" {
            let p1 = skip_ws(bytes, next);
            if let Some((kw, after_kw)) = read_ident(&clean, p1)
                && kw == "struct"
            {
                let mut p = skip_ws(bytes, after_kw);
                // Optional alignment macro prefix `LMNK_ALIGN_PREFIX(N)`
                if let Some((tok, after_tok)) = read_ident(&clean, p)
                    && tok.starts_with("LMNK_ALIGN_")
                {
                    p = skip_ws(bytes, after_tok);
                    if p < n && bytes[p] == b'(' {
                        while p < n && bytes[p] != b')' {
                            p += 1;
                        }
                        if p < n {
                            p += 1;
                        }
                    }
                    p = skip_ws(bytes, p);
                }
                let tag = if let Some((t, after_t)) = read_ident(&clean, p) {
                    p = skip_ws(bytes, after_t);
                    Some(t.to_string())
                } else {
                    None
                };

                if p < n && bytes[p] == b'{' {
                    let body_start = p + 1;
                    let mut depth = 1usize;
                    p += 1;
                    while p < n && depth > 0 {
                        if bytes[p] == b'{' {
                            depth += 1;
                        } else if bytes[p] == b'}' {
                            depth -= 1;
                        }
                        p += 1;
                    }
                    let body = &clean[body_start..p.saturating_sub(1)];
                    let after_brace = skip_ws(bytes, p);
                    if let Some((alias, after_alias)) = read_ident(&clean, after_brace) {
                        let (fields, refs) = parse_c_struct_body(body);
                        inline_structs.push(ParsedCStruct {
                            alias: alias.to_string(),
                            fields,
                            referenced_types: refs,
                        });
                        i = after_alias;
                        continue;
                    }
                } else if let Some(tag_name) = tag
                    && let Some((alias, after_alias)) = read_ident(&clean, p)
                {
                    let semi = skip_ws(bytes, after_alias);
                    if semi < n && bytes[semi] == b';' {
                        typedef_aliases.push((tag_name, alias.to_string()));
                        i = semi + 1;
                        continue;
                    }
                }
            }
            i = next;
            continue;
        }

        // Pattern B: `struct [LMNK_ALIGN_PREFIX(N)] <tag> { ... } [LMNK_ALIGN_SUFFIX(N)];`
        if ident == "struct" {
            let mut p = skip_ws(bytes, next);
            if let Some((tok, after_tok)) = read_ident(&clean, p)
                && tok.starts_with("LMNK_ALIGN_")
            {
                p = skip_ws(bytes, after_tok);
                if p < n && bytes[p] == b'(' {
                    while p < n && bytes[p] != b')' {
                        p += 1;
                    }
                    if p < n {
                        p += 1;
                    }
                }
                p = skip_ws(bytes, p);
            }
            if let Some((tag, after_tag)) = read_ident(&clean, p) {
                let bp = skip_ws(bytes, after_tag);
                if bp < n && bytes[bp] == b'{' {
                    let body_start = bp + 1;
                    let mut depth = 1usize;
                    let mut j = bp + 1;
                    while j < n && depth > 0 {
                        if bytes[j] == b'{' {
                            depth += 1;
                        } else if bytes[j] == b'}' {
                            depth -= 1;
                        }
                        j += 1;
                    }
                    let body = &clean[body_start..j.saturating_sub(1)];
                    tag_bodies.insert(tag.to_string(), parse_c_struct_body(body));
                    i = j;
                    continue;
                }
            }
        }

        i = next;
    }

    let mut out = inline_structs;
    for (tag, alias) in typedef_aliases {
        if let Some((fields, refs)) = tag_bodies.remove(&tag) {
            out.push(ParsedCStruct {
                alias,
                fields,
                referenced_types: refs,
            });
        }
    }
    out.sort_by(|a, b| a.alias.cmp(&b.alias));
    out
}

fn parse_c_struct_body(body: &str) -> (Vec<String>, BTreeSet<String>) {
    let mut fields = Vec::new();
    let mut refs = BTreeSet::new();
    for raw_decl in body.split(';') {
        let decl = raw_decl.trim();
        if decl.is_empty() {
            continue;
        }
        // Strip leading `LMNK_ALIGN_MEMBER(N)` macro if present.
        let mut s = decl;
        if let Some(after) = s.strip_prefix("LMNK_ALIGN_MEMBER")
            && let Some(close) = after.find(')')
        {
            s = after[close + 1..].trim_start();
        }
        // Strip array suffix `[...]` before taking the trailing identifier as field name.
        let before_bracket = s.split('[').next().unwrap_or(s).trim_end();
        let idents: Vec<&str> = iter_idents(before_bracket)
            .into_iter()
            .map(|(_, id)| id)
            .collect();
        if idents.len() >= 2 {
            if let Some(&field_name) = idents.last() {
                fields.push(field_name.to_string());
            }
            for &ty_tok in &idents[..idents.len() - 1] {
                if ty_tok.starts_with("lmnk_") && ty_tok.ends_with("_t") {
                    refs.insert(ty_tok.to_string());
                }
            }
        }
    }
    (fields, refs)
}

/// Pure Layout Contract 2a + 2b checker: verifies every `typedef struct` in `types_header` is reachable
/// from `abi_header` and has `sizeof`, `alignof`, and per-field `offsetof` assertions in
/// `smoke_cpp`.
pub fn audit_c_abi_structs_and_smoke_layout(
    types_header: &str,
    abi_header: &str,
    smoke_cpp: &str,
) -> Vec<String> {
    let structs = parse_c_structs(types_header);
    if structs.is_empty() {
        return vec![format!(
            "Wire audit (Layout Contract 2 C-ABI): parsed zero `typedef struct` definitions from \
             {C_TYPES_HEADER_REL_PATH}"
        )];
    }

    let struct_map: BTreeMap<&str, &ParsedCStruct> =
        structs.iter().map(|s| (s.alias.as_str(), s)).collect();

    // 2a. Reachability BFS from `lmnk_abi.h` function declarations.
    let abi_clean = strip_literals_preserve_lines(&strip_comments_preserve_lines(abi_header));
    let abi_idents: BTreeSet<&str> = iter_idents(&abi_clean)
        .into_iter()
        .map(|(_, id)| id)
        .collect();
    let mut visited: BTreeSet<&str> = BTreeSet::new();
    let mut queue: VecDeque<&str> = VecDeque::new();
    for &alias in struct_map.keys() {
        if abi_idents.contains(alias) && visited.insert(alias) {
            queue.push_back(alias);
        }
    }
    while let Some(cur) = queue.pop_front() {
        if let Some(info) = struct_map.get(cur) {
            for dep in &info.referenced_types {
                if struct_map.contains_key(dep.as_str()) && visited.insert(dep.as_str()) {
                    queue.push_back(dep.as_str());
                }
            }
        }
    }

    let mut violations = Vec::new();
    for s in &structs {
        if !visited.contains(s.alias.as_str()) {
            violations.push(format!(
                "Wire audit (Layout Contract 2a unused C struct): `{}` in {C_TYPES_HEADER_REL_PATH} is \
                 unreachable from {C_ABI_HEADER_REL_PATH}",
                s.alias
            ));
        }
    }

    // 2b. 100% `sizeof`, `alignof`, and per-field `offsetof` assertions in `test_c_abi_smoke.cpp`.
    let smoke_compact: String =
        strip_literals_preserve_lines(&strip_comments_preserve_lines(smoke_cpp))
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
    for s in &structs {
        let sizeof_needle = format!("sizeof({})", s.alias);
        let alignof_needle = format!("alignof({})", s.alias);
        if !smoke_compact.contains(&sizeof_needle) {
            violations.push(format!(
                "Wire audit (Layout Contract 2b C layout): {C_ABI_SMOKE_TEST_REL_PATH} missing \
                 `sizeof({})` assertion",
                s.alias
            ));
        }
        if !smoke_compact.contains(&alignof_needle) {
            violations.push(format!(
                "Wire audit (Layout Contract 2b C layout): {C_ABI_SMOKE_TEST_REL_PATH} missing \
                 `alignof({})` assertion",
                s.alias
            ));
        }
        for field in &s.fields {
            let off_needle = format!("offsetof({},{field})", s.alias);
            if !smoke_compact.contains(&off_needle) {
                violations.push(format!(
                    "Wire audit (Layout Contract 2b C layout): {C_ABI_SMOKE_TEST_REL_PATH} missing \
                     `offsetof({}, {field})` assertion",
                    s.alias
                ));
            }
        }
    }

    violations
}

/// Pure Layout Contract 2c checker: verifies every monitored POD with `reserved_fields` has at least one
/// non-zero reserved-field rejection test across the test corpus.
pub fn audit_reserved_rejection_test_coverage(
    pods: &[MonitoredWirePod],
    test_corpus: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    for pod in pods {
        if pod.reserved_fields.is_empty() {
            continue;
        }
        // Check that `test_corpus` references the struct (or C typedef) AND assigns a non-zero
        // reserved field in tests.
        let pod_mentioned = contains_exact_ident(test_corpus, pod.rust_name)
            || pod
                .c_typedef
                .is_some_and(|c| contains_exact_ident(test_corpus, c));
        if !pod_mentioned {
            violations.push(format!(
                "Wire audit (Layout Contract 2c reserved test): `{}` never appears in reserved-rejection \
                 test corpus",
                pod.rust_name
            ));
            continue;
        }
        for &rfield in pod.reserved_fields {
            if !has_field_write(test_corpus, rfield) {
                violations.push(format!(
                    "Wire audit (Layout Contract 2c reserved test): `{}::{rfield}` has no non-zero \
                     write/mutation in test corpus",
                    pod.rust_name
                ));
            }
        }
    }
    violations
}

fn contains_exact_ident(code: &str, needle: &str) -> bool {
    let bytes = code.as_bytes();
    let n = bytes.len();
    let m = needle.len();
    if m == 0 || m > n || !is_ident_start(needle.as_bytes()[0]) {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = code[start..].find(needle) {
        let idx = start + rel;
        let prev_ok = idx == 0 || !is_ident_cont(bytes[idx - 1]);
        let after = idx + m;
        let next_ok = after == n || !is_ident_cont(bytes[after]);
        if prev_ok && next_ok {
            return true;
        }
        start = after;
    }
    false
}

/// Runs Static Wire Contract 1 and Static Layout Contract 2 across the live repository using `tree`.
pub fn check_wire_and_c_abi_contracts(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();

    // 1a. Collect wire bit-flag definitions from ledger files (cached in RepoTree).
    let mut ledger_parsed = Vec::with_capacity(WIRE_FLAG_LEDGER_FILES.len());
    for &rel in WIRE_FLAG_LEDGER_FILES {
        match tree.parsed_rust(repo_root, rel) {
            Ok(p) => ledger_parsed.push(p),
            Err(e) => {
                violations.push(format!("Wire audit: failed to read `{rel}`: {e}"));
                return violations;
            }
        }
    }
    let ledger_codes: Vec<&str> = ledger_parsed.iter().map(|p| p.prod_code()).collect();
    let flag_consts = extract_monitored_flag_consts_from_codes(&ledger_codes);

    // Single pass over relevant Rust & C files in `tree`.
    let mut flag_consumer_prod = String::new();
    let mut ffi_prod_for_err = String::new();
    let mut core_prod_code = String::new();
    let mut output_consumer_code = String::new();
    let mut reserved_test_code = String::new();

    for file in &tree.files {
        let rel = file.rel.as_str();
        if rel.ends_with(".rs")
            && (rel.starts_with("substrate/")
                || rel.starts_with("adapters/")
                || rel.starts_with("platform/")
                || rel.starts_with("apps/"))
        {
            let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
                continue;
            };
            if rel.contains("/tests/") {
                let tc = parsed.full_code();
                output_consumer_code.push_str(tc);
                output_consumer_code.push('\n');
                if rel.starts_with("substrate/") || rel.starts_with("apps/") {
                    reserved_test_code.push_str(tc);
                    reserved_test_code.push('\n');
                }
            } else {
                let prod = parsed.prod_code();
                let prod_no_use = strip_use_statements(prod);
                if !WIRE_FLAG_LEDGER_FILES.contains(&rel) {
                    flag_consumer_prod.push_str(&prod_no_use);
                    flag_consumer_prod.push('\n');
                }
                if rel.starts_with("substrate/interpretation/ffi/src/")
                    && rel != "substrate/interpretation/ffi/src/types.rs"
                {
                    let body = if rel == "substrate/interpretation/ffi/src/lib.rs" {
                        strip_named_fn_body(&prod_no_use, "lmnk_status_to_string")
                    } else {
                        prod_no_use.clone()
                    };
                    ffi_prod_for_err.push_str(&body);
                    ffi_prod_for_err.push('\n');
                }
                if rel.starts_with("substrate/abstraction/liminal/src/")
                    || rel.starts_with("substrate/abstraction/kernel/src/")
                    || rel.starts_with("substrate/abstraction/core/src/")
                    || rel.starts_with("substrate/interpretation/codec/src/")
                    || rel.starts_with("substrate/interpretation/runtime/src/")
                    || rel.starts_with("substrate/interpretation/ffi/src/")
                {
                    core_prod_code.push_str(prod);
                    core_prod_code.push('\n');
                }
                if rel.starts_with("substrate/interpretation/codec/src/")
                    || rel.starts_with("substrate/interpretation/runtime/src/")
                    || rel.starts_with("substrate/interpretation/ffi/src/")
                    || rel.starts_with("platform/")
                    || rel.starts_with("apps/")
                    || rel.starts_with("adapters/")
                {
                    output_consumer_code.push_str(prod);
                    output_consumer_code.push('\n');
                }
                let unit_tests = parsed.ir.render_test_only_code(&parsed.source);
                if !unit_tests.is_empty() {
                    output_consumer_code.push_str(&unit_tests);
                    output_consumer_code.push('\n');
                    if rel.starts_with("substrate/") {
                        reserved_test_code.push_str(&unit_tests);
                        reserved_test_code.push('\n');
                    }
                }
            }
        } else if rel.starts_with("ffi/tests/")
            && (rel.ends_with(".c") || rel.ends_with(".cpp"))
            && let Ok(raw) = fs::read_to_string(repo_root.join(rel))
        {
            let clean = strip_literals_preserve_lines(&strip_comments_preserve_lines(&raw));
            output_consumer_code.push_str(&clean);
            output_consumer_code.push('\n');
            reserved_test_code.push_str(&clean);
            reserved_test_code.push('\n');
        }
    }

    violations.extend(audit_live_bit_flags(
        &flag_consts,
        &flag_consumer_prod,
        CALLER_OR_SPEC_ONLY_FLAGS,
    ));

    let types_header = match fs::read_to_string(repo_root.join(C_TYPES_HEADER_REL_PATH)) {
        Ok(s) => s,
        Err(e) => {
            violations.push(format!(
                "Wire audit: failed to read `{C_TYPES_HEADER_REL_PATH}`: {e}"
            ));
            return violations;
        }
    };
    let abi_header = match fs::read_to_string(repo_root.join(C_ABI_HEADER_REL_PATH)) {
        Ok(s) => s,
        Err(e) => {
            violations.push(format!(
                "Wire audit: failed to read `{C_ABI_HEADER_REL_PATH}`: {e}"
            ));
            return violations;
        }
    };
    let smoke_cpp = match fs::read_to_string(repo_root.join(C_ABI_SMOKE_TEST_REL_PATH)) {
        Ok(s) => s,
        Err(e) => {
            violations.push(format!(
                "Wire audit: failed to read `{C_ABI_SMOKE_TEST_REL_PATH}`: {e}"
            ));
            return violations;
        }
    };

    violations.extend(audit_c_err_real_emission(
        &types_header,
        &ffi_prod_for_err,
        MONITORED_C_ERR_EXCLUSIONS,
    ));
    violations.extend(audit_wire_pod_fields(
        MONITORED_WIRE_PODS,
        &core_prod_code,
        &output_consumer_code,
    ));
    violations.extend(audit_c_abi_structs_and_smoke_layout(
        &types_header,
        &abi_header,
        &smoke_cpp,
    ));
    violations.extend(audit_reserved_rejection_test_coverage(
        MONITORED_WIRE_PODS,
        &reserved_test_code,
    ));

    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_and_negative_controls_for_wire_contract1_flags_c_errs_and_pod_direction() {
        // Wire Contract 1a: bit-flag live usage (rejects unused or use-only flags).
        let ledger = r#"
pub const PULSE_FLAG_LIVE: u16 = 1 << 0;
pub const PULSE_FLAG_DEAD: u16 = 1 << 1;
pub const PULSE_KNOWN_FLAGS: u16 = PULSE_FLAG_LIVE | PULSE_FLAG_DEAD;
"#;
        let flags = extract_monitored_flag_consts(&[ledger]);
        assert_eq!(flags, vec!["PULSE_FLAG_DEAD", "PULSE_FLAG_LIVE"]);
        let prod_with_use_only = strip_use_statements(
            "use crate::invariants::{PULSE_FLAG_LIVE, PULSE_FLAG_DEAD};\n\
             pub fn f(x: u16) -> bool { (x & PULSE_FLAG_LIVE) != 0 }\n",
        );
        let fhits = audit_live_bit_flags(&flags, &prod_with_use_only, &[]);
        assert_eq!(fhits.len(), 1);
        assert!(fhits[0].contains("PULSE_FLAG_DEAD"));
        let stale_hits =
            audit_live_bit_flags(&flags, &prod_with_use_only, &[("PULSE_FLAG_LIVE", "stale")]);
        assert!(stale_hits.iter().any(|h| h.contains("stale allowlist")));

        // Wire Contract 1b: C-ABI error real emission (ignores lmnk_status_to_string).
        let hdr = concat!(
            "#define LMNK_OK ((lmnk_status_t)0)\n",
            "#define LMNK_ERR_USED ((lmnk_status_t)-1)\n",
            "#define LMNK_ERR_GHOST ((lmnk_status_t)-2)\n",
        );
        let ffi_src = strip_named_fn_body(
            r#"
pub extern "C" fn lmnk_status_to_string(s: i32) -> i32 {
    if s == LMNK_ERR_GHOST { 1 } else { 0 }
}
pub fn real_fn() -> i32 { LMNK_ERR_USED }
"#,
            "lmnk_status_to_string",
        );
        let ehits = audit_c_err_real_emission(hdr, &ffi_src, &[]);
        assert_eq!(ehits.len(), 1);
        assert!(ehits[0].contains("LMNK_ERR_GHOST"));

        // Wire Contract 1c: PodDirection distinguishes write-only assignments from true reads.
        let pods = [
            MonitoredWirePod {
                rust_name: "DemoInput",
                c_typedef: None,
                defining_file: "substrate/abstraction/demo/src/lib.rs",
                direction: PodDirection::Input,
                fields: &["used_field", "write_only_field"],
                reserved_fields: &["reserved"],
            },
            MonitoredWirePod {
                rust_name: "DemoOutput",
                c_typedef: None,
                defining_file: "substrate/abstraction/demo/src/lib.rs",
                direction: PodDirection::Output,
                fields: &["out_ok", "out_shorthand", "out_unread"],
                reserved_fields: &[],
            },
        ];
        let prod = r#"
pub struct DemoInput {
    pub used_field: u16,
    pub write_only_field: u16,
    pub reserved: u16,
}
pub struct DemoOutput {
    pub out_ok: u8,
    pub out_shorthand: u8,
    pub out_unread: u8,
}
pub fn step(mut inp: DemoInput) -> DemoOutput {
    inp.write_only_field = 9;
    let v = inp.used_field == 1;
    let out_shorthand = 3;
    DemoOutput {
        out_ok: if v { 1 } else { 0 },
        out_shorthand,
        out_unread: 2,
    }
}
"#;
        let consumers = "fn test_out(o: DemoOutput) { assert_eq!(o.out_ok, 1); assert_eq!(o.out_shorthand, 3); }";
        let phits = audit_wire_pod_fields(&pods, prod, consumers);
        assert!(
            phits
                .iter()
                .any(|h| h.contains("DemoInput::write_only_field")),
            "write-only Input field must fail, got: {phits:?}"
        );
        assert!(
            !phits.iter().any(|h| h.contains("DemoInput::used_field")),
            "read Input field must pass"
        );
        assert!(
            phits.iter().any(|h| h.contains("DemoOutput::out_unread")),
            "unread Output field must fail, got: {phits:?}"
        );
        assert!(
            !phits.iter().any(|h| h.contains("DemoOutput::out_ok")),
            "written & read Output field must pass"
        );
        assert!(
            !phits
                .iter()
                .any(|h| h.contains("DemoOutput::out_shorthand")),
            "shorthand-initialized Output field must pass"
        );
    }

    #[test]
    fn positive_and_negative_controls_for_layout_contract2_c_structs_layout_and_reserved() {
        let types_h = r#"
typedef struct lmnk_inner {
    uint16_t alpha;
    uint16_t reserved;
} lmnk_inner_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_outer {
    LMNK_ALIGN_MEMBER(4) lmnk_inner_t inner;
    uint32_t beta;
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_outer lmnk_outer_t;

typedef struct lmnk_orphan {
    uint32_t dead_val;
} lmnk_orphan_t;
"#;
        let abi_h = "lmnk_status_t lmnk_call(const lmnk_outer_t* p);";
        let smoke_incomplete = r#"
static_assert(sizeof(lmnk_inner_t) == 4U && alignof(lmnk_inner_t) == 2U);
static_assert(offsetof(lmnk_inner_t, alpha) == 0U);
static_assert(sizeof(lmnk_outer_t) == 8U && alignof(lmnk_outer_t) == 4U);
static_assert(offsetof(lmnk_outer_t, inner) == 0U);
static_assert(offsetof(lmnk_outer_t, beta) == 4U);
"#;
        let hits = audit_c_abi_structs_and_smoke_layout(types_h, abi_h, smoke_incomplete);
        assert!(hits.iter().any(|h| h.contains("lmnk_orphan_t")));
        assert!(
            hits.iter()
                .any(|h| h.contains("offsetof(lmnk_inner_t, reserved)"))
        );
        assert!(
            !hits.iter().any(|h| h.contains("lmnk_outer_t")),
            "complete reachable outer struct must pass, got: {hits:?}"
        );

        let clean_types = r#"
typedef struct lmnk_inner {
    uint16_t alpha;
    uint16_t reserved;
} lmnk_inner_t;
"#;
        let clean_abi = "lmnk_status_t lmnk_call(const lmnk_inner_t* p);";
        let clean_smoke = r#"
static_assert(sizeof(lmnk_inner_t) == 4U && alignof(lmnk_inner_t) == 2U);
static_assert(offsetof(lmnk_inner_t, alpha) == 0U);
static_assert(offsetof(lmnk_inner_t, reserved) == 2U);
"#;
        assert!(
            audit_c_abi_structs_and_smoke_layout(clean_types, clean_abi, clean_smoke).is_empty()
        );

        // Layout Contract 2c reserved rejection coverage positive & negative control.
        let pod = [MonitoredWirePod {
            rust_name: "DemoInput",
            c_typedef: Some("lmnk_inner_t"),
            defining_file: "substrate/abstraction/demo/src/lib.rs",
            direction: PodDirection::Input,
            fields: &["alpha"],
            reserved_fields: &["reserved"],
        }];
        assert!(
            !audit_reserved_rejection_test_coverage(&pod, "fn t() { let x: DemoInput; }")
                .is_empty()
        );
        assert!(
            audit_reserved_rejection_test_coverage(
                &pod,
                "fn t() { let mut x: DemoInput; x.reserved = 1; }"
            )
            .is_empty()
        );
    }
}
