// name: xtask/src/gates/allowlist.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Read-only gates for:
//! 1. **Static Zero-Use Ratchet** (`allowlist_ratchet`): fails closed if any allowlisted OS
//!    capability (`std::{fs,net,time,process,os,env}`), FFI `unsafe` file, declassification call
//!    file, or declared external dependency drops to zero actual uses.
//! 2. **Layer 2 Semantic Exception FK-JOIN** (`allowlist_ratchet`): verifies `<= 8` cap, unique
//!    IDs, live source file & symbol existence, distinct non-ignored positive + veto test anchors,
//!    and verified necessity proofs in [`SEMANTIC_EXCEPTIONS`].
//! 3. **`docs/guides/design_rationale.md` FK-JOIN Freshness** (`design_rationale_freshness`):
//!    verifies every relative Markdown link target exists, every referenced `CELL-NN` / `INV-NN`
//!    token exists in the live Envelope ledgers, and the auto-synced sentinel block is fresh.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::envelope::{
    ALLOWED_DECLASSIFY_CALL_FILES, ALLOWED_DECLASSIFY_DEFINITIONS, ALLOWED_FFI_UNSAFE_FILES,
    BOUNDARY_CELLS, DESIGN_RATIONALE_REL_PATH, EA01_ALLOWED_STD_ENV_SRC_FILES,
    EA01_ALLOWED_STD_OS_SRC_FILES, INVARIANT_OBLIGATIONS, MAX_DECLASSIFY_CALLS,
    MAX_FFI_UNSAFE_BLOCKS, MAX_SEMANTIC_EXCEPTIONS, NecessityProof, SEMANTIC_EXCEPTIONS,
    SemanticExceptionSpec, WORKSPACE_CRATES, WorkspaceTier,
};
use crate::gates::verification::verify_rust_test_anchor_in_code;
use crate::scanner::{
    RepoTree, RustIr, TokKind, contains_exact_ident, extract_rust_const_u64_array,
    extract_rust_enum_variant_count, iter_idents, parse_manifest_deps,
};

/// Returns `true` when production code in `source`/`ir` actually references `std::<cap>`
/// (matching `EA-01` semantics: `time` requires non-`Duration` clock usage such as `Instant`,
/// `SystemTime`, or `std::time::*`).
pub fn prod_source_uses_std_capability(source: &str, ir: &RustIr, cap: &str) -> bool {
    for entry in ir.extract_prod_use_paths(source) {
        if entry.segments.first().map(String::as_str) != Some("std") {
            continue;
        }
        let Some(sub) = entry.segments.get(1).map(String::as_str) else {
            continue;
        };
        if sub != cap {
            continue;
        }
        if cap == "time" {
            let leaf = entry.segments.get(2).map(String::as_str);
            if entry.is_wildcard || leaf != Some("Duration") {
                return true;
            }
        } else {
            return true;
        }
    }

    let n = ir.tokens.len();
    for i in 0..n.saturating_sub(2) {
        let tok = ir.tokens[i];
        if ir.is_in_cfg_test(tok.start) || tok.kind != TokKind::Ident {
            continue;
        }
        if ir.ident_text(tok, source) != "std" {
            continue;
        }
        if i > 0 && ir.tokens[i - 1].kind == TokKind::DoubleColon {
            let prev_is_leading = i == 1
                || !matches!(
                    ir.tokens[i - 2].kind,
                    TokKind::Ident | TokKind::CloseParen | TokKind::CloseBracket
                );
            if !prev_is_leading {
                continue;
            }
        }
        if ir.tokens[i + 1].kind != TokKind::DoubleColon || ir.tokens[i + 2].kind != TokKind::Ident
        {
            continue;
        }
        let sub = ir.ident_text(ir.tokens[i + 2], source);
        if sub != cap {
            continue;
        }
        if cap == "time" {
            let leaf = if i + 4 < n
                && ir.tokens[i + 3].kind == TokKind::DoubleColon
                && ir.tokens[i + 4].kind == TokKind::Ident
            {
                Some(ir.ident_text(ir.tokens[i + 4], source))
            } else {
                None
            };
            let is_wildcard = i + 4 < n
                && ir.tokens[i + 3].kind == TokKind::DoubleColon
                && ir.tokens[i + 4].kind == TokKind::Punct(b'*');
            if is_wildcard || leaf != Some("Duration") {
                return true;
            }
        } else {
            return true;
        }
    }
    false
}

/// Returns `true` when production code contains at least one declassification call matching
/// `ALLOWED_DECLASSIFY_DEFINITIONS` (excluding `fn` definitions and `use` lines).
fn prod_source_has_declassify_call(prod_code: &str, prod_text: &str) -> bool {
    let prod_lines: Vec<&str> = prod_text.lines().collect();
    let idents = iter_idents(prod_code);
    for (idx_i, &(offset, ident)) in idents.iter().enumerate() {
        let is_decl = ALLOWED_DECLASSIFY_DEFINITIONS
            .iter()
            .any(|&(_, name)| name == ident);
        if !is_decl {
            continue;
        }
        let prev = idx_i
            .checked_sub(1)
            .and_then(|p| idents.get(p).map(|t| t.1));
        if prev == Some("fn") {
            continue;
        }
        let lineno = crate::scanner::line_number_at(prod_code, offset);
        let line_trim = prod_lines
            .get(lineno.saturating_sub(1))
            .copied()
            .unwrap_or("")
            .trim();
        if line_trim.starts_with("use ") || line_trim.starts_with("pub use ") {
            continue;
        }
        return true;
    }
    false
}

/// Checks that every declared external dependency in `allowed_external_deps` actually appears in
/// `manifest_text` (Static Zero-Use Ratchet for crate external allowlists).
pub fn audit_external_dep_zero_use(
    crate_dir: &str,
    allowed_external_deps: &[&str],
    manifest_text: &str,
) -> Vec<String> {
    let declared: BTreeSet<String> = parse_manifest_deps(manifest_text)
        .into_iter()
        .map(|(_, dep, _)| dep)
        .collect();
    let mut violations = Vec::new();
    for &dep in allowed_external_deps {
        if !declared.contains(dep) {
            violations.push(format!(
                "Static zero-use ratchet ({crate_dir}/Cargo.toml): allowed external dependency \
                 `{dep}` has 0 uses in manifest; tighten WORKSPACE_CRATES"
            ));
        }
    }
    violations
}

/// Runs the Static Zero-Use Ratchet across all allowlisted OS capabilities, external crate
/// dependencies, FFI `unsafe` files, and declassification call files.
pub fn check_static_zero_use_ratchet(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();

    for spec in WORKSPACE_CRATES {
        if spec.tier == WorkspaceTier::Tooling {
            continue;
        }
        for (cap, files) in [
            ("fs", spec.allowed_std_fs_src_files),
            ("net", spec.allowed_std_net_src_files),
            ("time", spec.allowed_std_time_src_files),
            ("process", spec.allowed_std_process_src_files),
        ] {
            for &rel in files {
                let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
                    continue;
                };
                if !prod_source_uses_std_capability(&parsed.source, &parsed.ir, cap) {
                    violations.push(format!(
                        "Static zero-use ratchet ({}): `{rel}` is allowlisted for `std::{cap}` \
                         but has 0 production uses; remove stale allowlist entry",
                        spec.dir
                    ));
                }
            }
        }

        if !spec.allowed_external_deps.is_empty() {
            let manifest_path = repo_root.join(spec.dir).join("Cargo.toml");
            if let Ok(manifest_text) = fs::read_to_string(&manifest_path) {
                violations.extend(audit_external_dep_zero_use(
                    spec.dir,
                    spec.allowed_external_deps,
                    &manifest_text,
                ));
            }
        }
    }

    for (cap, list_name, files) in [
        (
            "os",
            "EA01_ALLOWED_STD_OS_SRC_FILES",
            EA01_ALLOWED_STD_OS_SRC_FILES,
        ),
        (
            "env",
            "EA01_ALLOWED_STD_ENV_SRC_FILES",
            EA01_ALLOWED_STD_ENV_SRC_FILES,
        ),
    ] {
        for &rel in files {
            let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
                continue;
            };
            if !prod_source_uses_std_capability(&parsed.source, &parsed.ir, cap) {
                violations.push(format!(
                    "Static zero-use ratchet ({list_name}): `{rel}` has 0 production `std::{cap}` \
                     uses; remove stale allowlist entry"
                ));
            }
        }
    }

    for &rel in ALLOWED_FFI_UNSAFE_FILES {
        let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
            continue;
        };
        if parsed.ir.iter_prod_unsafe_blocks(&parsed.source).is_empty() {
            violations.push(format!(
                "Static zero-use ratchet (ALLOWED_FFI_UNSAFE_FILES): `{rel}` has 0 production \
                 `unsafe` blocks; remove stale allowlist entry"
            ));
        }
    }

    for &rel in ALLOWED_DECLASSIFY_CALL_FILES {
        let Ok(parsed) = tree.parsed_rust(repo_root, rel) else {
            continue;
        };
        if !prod_source_has_declassify_call(parsed.prod_code(), parsed.prod_text()) {
            violations.push(format!(
                "Static zero-use ratchet (ALLOWED_DECLASSIFY_CALL_FILES): `{rel}` has 0 \
                 production declassification calls; remove stale allowlist entry"
            ));
        }
    }

    violations
}

/// Verifies all Layer 2 [`SemanticExceptionSpec`] records against live source files, symbols,
/// and non-ignored test witnesses (FK-JOIN + cap ratchet).
pub fn check_semantic_exceptions(
    repo_root: &Path,
    tree: &RepoTree,
    exceptions: &[SemanticExceptionSpec],
) -> Vec<String> {
    let mut violations = Vec::new();
    if exceptions.len() > MAX_SEMANTIC_EXCEPTIONS {
        violations.push(format!(
            "Semantic exception gate: {} entries exceed MAX_SEMANTIC_EXCEPTIONS \
             ({MAX_SEMANTIC_EXCEPTIONS})",
            exceptions.len()
        ));
    }
    let mut seen_ids = BTreeSet::new();
    for ex in exceptions {
        if !seen_ids.insert(ex.id) {
            violations.push(format!(
                "Semantic exception gate ({}): duplicate exception ID",
                ex.id
            ));
        }
        if ex.rationale.trim().is_empty() || ex.removal_trigger.trim().is_empty() {
            violations.push(format!(
                "Semantic exception gate ({}): rationale and removal_trigger must be non-empty",
                ex.id
            ));
        }
        match tree.parsed_rust(repo_root, ex.file) {
            Ok(parsed) => {
                if !contains_exact_ident(parsed.prod_code(), ex.symbol) {
                    violations.push(format!(
                        "Semantic exception gate ({}): symbol `{}` not found in production code \
                         of `{}`",
                        ex.id, ex.symbol, ex.file
                    ));
                }
            }
            Err(_) => {
                violations.push(format!(
                    "Semantic exception gate ({}): missing source file `{}`",
                    ex.id, ex.file
                ));
            }
        }
        if ex.positive_witness == ex.veto_witness {
            violations.push(format!(
                "Semantic exception gate ({}): positive_witness and veto_witness must be distinct",
                ex.id
            ));
        }
        for (role, (file, fn_name)) in
            [("positive", ex.positive_witness), ("veto", ex.veto_witness)]
        {
            let Ok(parsed) = tree.parsed_rust(repo_root, file) else {
                violations.push(format!(
                    "Semantic exception gate ({}): missing {role} witness file `{file}`",
                    ex.id
                ));
                continue;
            };
            let tag = format!("{} {role}", ex.id);
            violations.extend(verify_rust_test_anchor_in_code(
                parsed.full_code(),
                file,
                fn_name,
                false,
                &tag,
            ));
        }
        match ex.necessity_proof {
            NecessityProof::Verified { file, fn_name } => {
                let Ok(parsed) = tree.parsed_rust(repo_root, file) else {
                    violations.push(format!(
                        "Semantic exception gate ({}): missing Verified necessity file `{file}`",
                        ex.id
                    ));
                    continue;
                };
                let tag = format!("{} necessity", ex.id);
                violations.extend(verify_rust_test_anchor_in_code(
                    parsed.full_code(),
                    file,
                    fn_name,
                    false,
                    &tag,
                ));
            }
            NecessityProof::PendingR5Audit { ablation_plan } => {
                if ablation_plan.trim().is_empty() {
                    violations.push(format!(
                        "Semantic exception gate ({}): PendingR5Audit ablation_plan must be \
                         non-empty",
                        ex.id
                    ));
                }
            }
        }
    }
    violations
}

fn normalize_path_lexically(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn extract_markdown_links(line: &str) -> Vec<&str> {
    let bytes = line.as_bytes();
    let mut links = Vec::new();
    let mut i = 0usize;
    let mut in_tick = false;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            in_tick = !in_tick;
            i += 1;
            continue;
        }
        if !in_tick && bytes[i] == b']' && i + 1 < bytes.len() && bytes[i + 1] == b'(' {
            let start = i + 2;
            let mut j = start;
            let mut depth = 1usize;
            while j < bytes.len() && depth > 0 {
                match bytes[j] {
                    b'(' => depth += 1,
                    b')' => depth -= 1,
                    _ => {}
                }
                j += 1;
            }
            if depth == 0 {
                let target = line[start..j - 1].trim();
                let target = target
                    .strip_prefix('<')
                    .and_then(|s| s.strip_suffix('>'))
                    .unwrap_or(target);
                links.push(target);
                i = j;
                continue;
            }
        }
        i += 1;
    }
    links
}

fn extract_prefixed_id_tokens<'a>(line: &'a str, prefix: &str) -> Vec<&'a str> {
    let bytes = line.as_bytes();
    let mut found = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = line[pos..].find(prefix) {
        let start = pos + rel;
        let left_ok = start == 0
            || !(bytes[start - 1].is_ascii_alphanumeric()
                || bytes[start - 1] == b'_'
                || bytes[start - 1] == b'-');
        let digits_start = start + prefix.len();
        let mut end = digits_start;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        let right_ok = end >= digits_start + 2
            && (end == bytes.len() || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_'));
        if left_ok && right_ok {
            found.push(&line[start..end]);
            pos = end;
        } else {
            pos = start + prefix.len();
        }
    }
    found
}

/// Pure FK-JOIN verifier for `docs/guides/design_rationale.md` checking:
/// 1. Every relative Markdown link resolves to an existing file/directory under `repo_root`,
/// 2. Every `CELL-NN` token exists in `valid_cells`,
/// 3. Every `INV-NN` token exists in `valid_invs`.
pub fn audit_design_rationale_links_and_tokens(
    raw_md: &str,
    rel_path: &str,
    base_dir: &Path,
    valid_cells: &BTreeSet<&str>,
    valid_invs: &BTreeSet<&str>,
) -> Vec<String> {
    let mut violations = Vec::new();
    let mut in_fence = false;

    for (idx, raw_line) in raw_md.lines().enumerate() {
        let trimmed = raw_line.trim_start();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let lineno = idx + 1;
        for target in extract_markdown_links(raw_line) {
            if target.is_empty()
                || target.starts_with('#')
                || target.starts_with("http://")
                || target.starts_with("https://")
                || target.starts_with("mailto:")
            {
                continue;
            }
            let path_part = target.split('#').next().unwrap_or(target).trim();
            if path_part.is_empty() {
                continue;
            }
            let resolved = normalize_path_lexically(&base_dir.join(path_part));
            if !resolved.exists() {
                violations.push(format!(
                    "Design rationale FK-JOIN gate: {rel_path}:{lineno}: broken relative link \
                     `{target}`"
                ));
            }
        }
        for cell_id in extract_prefixed_id_tokens(raw_line, "CELL-") {
            if !valid_cells.contains(cell_id) {
                violations.push(format!(
                    "Design rationale FK-JOIN gate: {rel_path}:{lineno}: unknown boundary cell \
                     `{cell_id}` (not in BOUNDARY_CELLS)"
                ));
            }
        }
        for inv_id in extract_prefixed_id_tokens(raw_line, "INV-") {
            if !valid_invs.contains(inv_id) {
                violations.push(format!(
                    "Design rationale FK-JOIN gate: {rel_path}:{lineno}: unknown invariant \
                     `{inv_id}` (not in INVARIANT_OBLIGATIONS)"
                ));
            }
        }
    }
    violations
}

/// Pure Constant-Bound Prose auditor verifying that declarative ledger strings stay locked to
/// live `RustIr`-extracted source constants and SSOT envelope caps (`0` hardcoded prose drift).
pub fn audit_constant_bound_prose_values(
    slot_probe_variants: usize,
    backoff_ms: &[u64],
    cell04_mask: &str,
    cell17_mask: &str,
    cell35_mask: &str,
    ex04_rationale: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    let expected_declassify = format!("declassify == {MAX_DECLASSIFY_CALLS}");
    if !cell04_mask.contains(&expected_declassify) {
        violations.push(format!(
            "Constant-bound prose gate (CELL-04): rule_mask `{cell04_mask}` must contain \
             `{expected_declassify}`"
        ));
    }
    let expected_states = format!("{}-state", slot_probe_variants * slot_probe_variants);
    if !cell17_mask.contains(&expected_states) {
        violations.push(format!(
            "Constant-bound prose gate (CELL-17): rule_mask `{cell17_mask}` must match live \
             SlotProbe^2 (`{expected_states}`)"
        ));
    }
    let expected_unsafe = format!("{MAX_FFI_UNSAFE_BLOCKS} unsafe");
    if !cell35_mask.contains(&expected_unsafe) {
        violations.push(format!(
            "Constant-bound prose gate (CELL-35): rule_mask `{cell35_mask}` must contain \
             `{expected_unsafe}`"
        ));
    }
    let backoff_list = backoff_ms
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let expected_backoff = format!("{}-attempt backoff ([{backoff_list}] ms)", backoff_ms.len());
    if !ex04_rationale.contains(&expected_backoff) {
        violations.push(format!(
            "Constant-bound prose gate (EX-04): rationale `{ex04_rationale}` must contain live \
             BACKOFF_MS schedule `{expected_backoff}`"
        ));
    }
    violations
}

/// Verifies Constant-Bound Prose bindings across `BOUNDARY_CELLS` (`CELL-04`, `CELL-17`,
/// `CELL-35`) and `SEMANTIC_EXCEPTIONS` (`EX-04`) directly against live `RustIr` tokens.
pub fn check_constant_bound_prose(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    let slot_probe_variants = match tree.parsed_rust(
        repo_root,
        "substrate/interpretation/codec/src/seal/pipeline.rs",
    ) {
        Ok(parsed) => {
            match extract_rust_enum_variant_count(&parsed.source, &parsed.ir, "SlotProbe") {
                Ok(n) => n,
                Err(e) => {
                    violations.push(format!("Constant-bound prose gate (SlotProbe): {e}"));
                    return violations;
                }
            }
        }
        Err(e) => {
            violations.push(format!("Constant-bound prose gate (pipeline.rs): {e}"));
            return violations;
        }
    };
    let backoff_ms = match tree.parsed_rust(repo_root, "platform/fs/src/fs_io.rs") {
        Ok(parsed) => {
            match extract_rust_const_u64_array(&parsed.source, &parsed.ir, "BACKOFF_MS") {
                Ok(arr) => arr,
                Err(e) => {
                    violations.push(format!("Constant-bound prose gate (BACKOFF_MS): {e}"));
                    return violations;
                }
            }
        }
        Err(e) => {
            violations.push(format!("Constant-bound prose gate (fs_io.rs): {e}"));
            return violations;
        }
    };
    let find_cell = |id: &str| {
        BOUNDARY_CELLS
            .iter()
            .find(|c| c.id == id)
            .map(|c| c.rule_mask)
            .unwrap_or("")
    };
    let ex04 = SEMANTIC_EXCEPTIONS
        .iter()
        .find(|e| e.id == "EX-04")
        .map(|e| e.rationale)
        .unwrap_or("");
    violations.extend(audit_constant_bound_prose_values(
        slot_probe_variants,
        &backoff_ms,
        find_cell("CELL-04"),
        find_cell("CELL-17"),
        find_cell("CELL-35"),
        ex04,
    ));
    violations
}

/// Runs all read-only allowlist ratchet and semantic exception checks across the workspace.
pub fn check_allowlist_and_semantic_exceptions(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = check_static_zero_use_ratchet(repo_root, tree);
    violations.extend(check_semantic_exceptions(
        repo_root,
        tree,
        SEMANTIC_EXCEPTIONS,
    ));
    violations.extend(check_constant_bound_prose(repo_root, tree));
    violations
}

/// Runs read-only FK-JOIN anchor freshness checks on `docs/guides/design_rationale.md`
/// (relative links, `CELL-NN` tokens, `INV-NN` tokens, and LF check; sentinel freshness runs
/// alongside generated map freshness).
pub fn check_design_rationale_fk_join(repo_root: &Path) -> Vec<String> {
    let path = repo_root.join(DESIGN_RATIONALE_REL_PATH);
    let Ok(raw) = fs::read_to_string(&path) else {
        return vec![format!(
            "Design rationale FK-JOIN gate: missing `{DESIGN_RATIONALE_REL_PATH}`"
        )];
    };
    let mut violations = Vec::new();
    if raw.contains('\r') {
        violations.push(format!(
            "Design rationale FK-JOIN gate: `{DESIGN_RATIONALE_REL_PATH}` contains CR (`\\r`)"
        ));
    }
    let valid_cells: BTreeSet<&str> = BOUNDARY_CELLS.iter().map(|c| c.id).collect();
    let valid_invs: BTreeSet<&str> = INVARIANT_OBLIGATIONS.iter().map(|i| i.id).collect();
    let base_dir = path.parent().unwrap_or(repo_root);
    violations.extend(audit_design_rationale_links_and_tokens(
        &raw,
        DESIGN_RATIONALE_REL_PATH,
        base_dir,
        &valid_cells,
        &valid_invs,
    ));
    violations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scanner::ParsedRustFile;

    #[test]
    fn static_zero_use_ratchet_detects_unused_capabilities_and_deps_and_accepts_live_uses() {
        let unused_src = "pub fn pure_add(a: u32, b: u32) -> u32 { a + b }\n";
        let unused_parsed = ParsedRustFile::from_source(unused_src.to_string());
        assert!(!prod_source_uses_std_capability(
            &unused_parsed.source,
            &unused_parsed.ir,
            "fs"
        ));
        assert!(!prod_source_uses_std_capability(
            &unused_parsed.source,
            &unused_parsed.ir,
            "net"
        ));
        assert!(!prod_source_uses_std_capability(
            &unused_parsed.source,
            &unused_parsed.ir,
            "time"
        ));

        let duration_only = "use std::time::Duration;\npub fn d() -> Duration { Duration::ZERO }\n";
        let dur_parsed = ParsedRustFile::from_source(duration_only.to_string());
        assert!(
            !prod_source_uses_std_capability(&dur_parsed.source, &dur_parsed.ir, "time"),
            "std::time::Duration alone must not satisfy a clock allowlist"
        );

        let instant_src = "use std::time::Instant;\npub fn now() -> Instant { Instant::now() }\n";
        let inst_parsed = ParsedRustFile::from_source(instant_src.to_string());
        assert!(prod_source_uses_std_capability(
            &inst_parsed.source,
            &inst_parsed.ir,
            "time"
        ));

        let fs_src =
            "pub fn exists(p: &std::path::Path) -> bool { std::fs::metadata(p).is_ok() }\n";
        let fs_parsed = ParsedRustFile::from_source(fs_src.to_string());
        assert!(prod_source_uses_std_capability(
            &fs_parsed.source,
            &fs_parsed.ir,
            "fs"
        ));

        let dep_hits = audit_external_dep_zero_use(
            "platform/crypto",
            &["blake3", "unused-ghost-crate"],
            "[dependencies]\nblake3 = \"1\"\n",
        );
        assert_eq!(dep_hits.len(), 1);
        assert!(dep_hits[0].contains("unused-ghost-crate"));

        let ok_dep_hits = audit_external_dep_zero_use(
            "platform/crypto",
            &["blake3"],
            "[dependencies]\nblake3 = \"1\"\n",
        );
        assert!(ok_dep_hits.is_empty());
    }

    #[test]
    fn semantic_exception_fk_join_rejects_ghost_symbol_and_cap_overflow() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let tree = RepoTree::scan(root).expect("scan repo");

        let live_hits = check_semantic_exceptions(root, &tree, SEMANTIC_EXCEPTIONS);
        assert!(
            live_hits.is_empty(),
            "live SEMANTIC_EXCEPTIONS failed FK-JOIN: {live_hits:?}"
        );

        let ghost = SemanticExceptionSpec {
            id: "EX-99",
            owning_crate: "liminika-codec",
            file: "substrate/interpretation/codec/src/ports.rs",
            symbol: "nonexistent_ghost_exception_symbol",
            rationale: "ghost test",
            positive_witness: (
                "substrate/interpretation/codec/src/ports.rs",
                "port_error_enums_and_permits_fire_and_format_cleanly",
            ),
            veto_witness: (
                "substrate/interpretation/codec/src/ports.rs",
                "port_error_enums_and_permits_fire_and_format_cleanly",
            ),
            necessity_proof: NecessityProof::PendingR5Audit { ablation_plan: "" },
            removal_trigger: "never",
        };
        let ghost_hits = check_semantic_exceptions(root, &tree, &[ghost]);
        assert!(
            ghost_hits
                .iter()
                .any(|h| h.contains("symbol `nonexistent_ghost_exception_symbol`"))
        );
        assert!(ghost_hits.iter().any(|h| h.contains("must be distinct")));
        assert!(
            ghost_hits
                .iter()
                .any(|h| h.contains("ablation_plan must be non-empty"))
        );

        let overflow = vec![SEMANTIC_EXCEPTIONS[0]; MAX_SEMANTIC_EXCEPTIONS + 1];
        let ov_hits = check_semantic_exceptions(root, &tree, &overflow);
        assert!(
            ov_hits
                .iter()
                .any(|h| h.contains("exceed MAX_SEMANTIC_EXCEPTIONS"))
        );
    }

    #[test]
    fn design_rationale_fk_join_catches_broken_links_and_unknown_ids_with_zero_false_positives() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let base_dir = root.join("docs/guides");
        let valid_cells: BTreeSet<&str> = BOUNDARY_CELLS.iter().map(|c| c.id).collect();
        let valid_invs: BTreeSet<&str> = INVARIANT_OBLIGATIONS.iter().map(|i| i.id).collect();

        let good_md = concat!(
            "See [ARCHITECTURE_MAP.md](../maps/ARCHITECTURE_MAP.md) and `R0`/`R1` with `EA-01`, ",
            "`EX-01`, `LMNK-V1`, `CELL-01`, `INV-09`.\n",
            "```text\nCELL-99 INV-99 [broken](./does_not_exist.md)\n```\n",
        );
        let ok_hits = audit_design_rationale_links_and_tokens(
            good_md,
            DESIGN_RATIONALE_REL_PATH,
            &base_dir,
            &valid_cells,
            &valid_invs,
        );
        assert!(
            ok_hits.is_empty(),
            "unexpected false positives: {ok_hits:?}"
        );

        let bad_md =
            "Broken [missing](../maps/DOES_NOT_EXIST.md), ghost `CELL-99`, ghost `INV-99`.\n";
        let bad_hits = audit_design_rationale_links_and_tokens(
            bad_md,
            DESIGN_RATIONALE_REL_PATH,
            &base_dir,
            &valid_cells,
            &valid_invs,
        );
        assert!(bad_hits.iter().any(|h| h.contains("broken relative link")));
        assert!(bad_hits.iter().any(|h| h.contains("CELL-99")));
        assert!(bad_hits.iter().any(|h| h.contains("INV-99")));
    }

    #[test]
    fn constant_bound_prose_gate_catches_slot_probe_backoff_and_cap_drift() {
        let ok = audit_constant_bound_prose_values(
            6,
            &[10, 20, 40, 80, 150],
            "forbid(unsafe_code), declassify == 5, NoStringError",
            "36-state A/B LMSL Slot Seal",
            "18 exports, 36 PODs, 13 align(8), 18 unsafe",
            "Applies bounded 5-attempt backoff ([10, 20, 40, 80, 150] ms) strictly on Windows",
        );
        assert!(ok.is_empty(), "valid bindings failed: {ok:?}");

        // Drift 1: SlotProbe grows to 7 variants (49-state) while CELL-17 still says 36-state.
        let drift_slot = audit_constant_bound_prose_values(
            7,
            &[10, 20, 40, 80, 150],
            "forbid(unsafe_code), declassify == 5, NoStringError",
            "36-state A/B LMSL Slot Seal",
            "18 exports, 36 PODs, 13 align(8), 18 unsafe",
            "Applies bounded 5-attempt backoff ([10, 20, 40, 80, 150] ms)",
        );
        assert!(drift_slot.iter().any(|h| h.contains("49-state")));

        // Drift 2: BACKOFF_MS changes while EX-04 still mentions old schedule.
        let drift_backoff = audit_constant_bound_prose_values(
            6,
            &[5, 10, 20],
            "forbid(unsafe_code), declassify == 5, NoStringError",
            "36-state A/B LMSL Slot Seal",
            "18 exports, 36 PODs, 13 align(8), 18 unsafe",
            "Applies bounded 5-attempt backoff ([10, 20, 40, 80, 150] ms)",
        );
        assert!(
            drift_backoff
                .iter()
                .any(|h| h.contains("3-attempt backoff ([5, 10, 20] ms)"))
        );

        // Drift 3: Stale CELL-04 declassify cap or CELL-35 unsafe cap.
        let drift_caps = audit_constant_bound_prose_values(
            6,
            &[10, 20, 40, 80, 150],
            "forbid(unsafe_code), declassify <= 1, NoStringError",
            "36-state A/B LMSL Slot Seal",
            "18 exports, 36 PODs, 13 align(8), 19 unsafe",
            "Applies bounded 5-attempt backoff ([10, 20, 40, 80, 150] ms)",
        );
        assert!(drift_caps.iter().any(|h| h.contains("CELL-04")));
        assert!(drift_caps.iter().any(|h| h.contains("CELL-35")));
    }
}
