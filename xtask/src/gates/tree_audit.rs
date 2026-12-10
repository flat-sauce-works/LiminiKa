// name: xtask/src/gates/tree_audit.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Full `.gitignore`-driven repository tree safety valves, bidirectional exact-set checks
//! (`Cargo.toml`, `[[bin]]`, `#![no_std]`, `wasm32`, top-level entries, `Cargo.lock`, allowlist
//! ghost detection), and multi-workspace metadata + CI parity gates.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::envelope::{
    ALLOWED_FFI_UNSAFE_FILES, ALLOWED_FUZZ_UNSAFE_FILES, ALLOWED_REPO_EXACT_FILENAMES,
    ALLOWED_REPO_EXTENSIONS, ALLOWED_REPO_LOCKFILES, ALLOWED_REPO_ROOT_ENTRIES,
    ALLOWED_TEST_UNSAFE_FILES, CI_WORKFLOW_REL_PATH, COPYLEFT_SCAN_EXCLUDED_PATHS,
    FORBIDDEN_REPO_EXTENSIONS, HASH_HEADER_EXTRA_REL_PATHS, ISOLATED_FORBID_UNSAFE_ENTRIES,
    ISOLATED_MANIFEST_PATHS, MAX_REPO_SINGLE_FILE_BYTES, MAX_REPO_TREE_TOTAL_BYTES,
    PUBLIC_DOC_ROOT_FILES, REQUIRED_WORKSPACE_EDITION, REQUIRED_WORKSPACE_LICENSE,
    REQUIRED_WORKSPACE_MSRV, REQUIRED_WORKSPACE_RESOLVER, WORKSPACE_CRATES,
};
use crate::gates::purity::has_non_test_code_compact;
use crate::scanner::{
    RepoTree, parse_ci_job_blocks, parse_manifest_bin_paths, parse_toml_section_value,
    parse_toml_string_array, read_workspace_version, strip_hash_comments,
};

fn has_forbidden_extension(file_name: &str) -> Option<String> {
    let mut parts = file_name.split('.');
    let _stem = parts.next()?;
    for seg in parts {
        let lower = seg.to_ascii_lowercase();
        if FORBIDDEN_REPO_EXTENSIONS.contains(&lower.as_str()) {
            return Some(lower);
        }
    }
    None
}

fn is_allowed_repo_file_name(file_name: &str) -> bool {
    if ALLOWED_REPO_EXACT_FILENAMES.contains(&file_name) {
        return true;
    }
    if let Some((_, ext)) = file_name.rsplit_once('.') {
        let lower = ext.to_ascii_lowercase();
        return ALLOWED_REPO_EXTENSIONS.contains(&lower.as_str());
    }
    false
}

/// Checks non-ignored repository tree size safety valves (total & single-file ceilings),
/// forbidden extension blocklist, allowed filename/extension allowlist, and bidirectional exact
/// top-level root entries.
pub fn audit_repo_tree_safety_and_roots(tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();

    if tree.files.is_empty() {
        violations.push("Tree audit gate: scanned repository tree is empty".to_string());
        return violations;
    }

    if tree.total_bytes > MAX_REPO_TREE_TOTAL_BYTES {
        violations.push(format!(
            "Tree audit gate (total size): {} B exceeds MAX_REPO_TREE_TOTAL_BYTES ({} B); \
             check for .gitignore leaks (target/, models/, datasets/)",
            tree.total_bytes, MAX_REPO_TREE_TOTAL_BYTES
        ));
    }

    let mut actual_roots: BTreeSet<&str> = BTreeSet::new();
    for file in &tree.files {
        if file.rel == ".git" || file.rel.starts_with(".git/") {
            violations.push(format!(
                "Tree audit gate: `.git` path leaked into scanned tree: `{}`",
                file.rel
            ));
            continue;
        }
        if file.size_bytes > MAX_REPO_SINGLE_FILE_BYTES {
            violations.push(format!(
                "Tree audit gate (file size): `{}` is {} B, exceeding \
                 MAX_REPO_SINGLE_FILE_BYTES ({} B)",
                file.rel, file.size_bytes, MAX_REPO_SINGLE_FILE_BYTES
            ));
        }

        let root_entry = file.rel.split('/').next().unwrap_or(file.rel.as_str());
        actual_roots.insert(root_entry);

        let base = file.rel.rsplit('/').next().unwrap_or(file.rel.as_str());
        if !ALLOWED_REPO_EXACT_FILENAMES.contains(&base) {
            if let Some(bad_ext) = has_forbidden_extension(base) {
                violations.push(format!(
                    "Tree audit gate (forbidden ext): `{}` carries forbidden extension `.{bad_ext}`",
                    file.rel
                ));
            } else if !is_allowed_repo_file_name(base) {
                violations.push(format!(
                    "Tree audit gate (unknown ext/name): `{}` is not in \
                     ALLOWED_REPO_EXACT_FILENAMES or ALLOWED_REPO_EXTENSIONS",
                    file.rel
                ));
            }
        }
    }

    let expected_roots: BTreeSet<&str> = ALLOWED_REPO_ROOT_ENTRIES.iter().copied().collect();
    for &extra in actual_roots.difference(&expected_roots) {
        violations.push(format!(
            "Tree audit gate (unclassified root): top-level entry `{extra}` is not registered in \
             ALLOWED_REPO_ROOT_ENTRIES"
        ));
    }
    for &ghost in expected_roots.difference(&actual_roots) {
        violations.push(format!(
            "Tree audit gate (ghost root): ALLOWED_REPO_ROOT_ENTRIES contains non-existent \
             `{ghost}`"
        ));
    }

    violations
}

/// Enforces bidirectional exact-set parity between the live `.gitignore`-driven [`RepoTree`] and
/// the declarative [`crate::envelope`] tables:
/// - All `Cargo.toml` manifests (`root ∪ WORKSPACE_CRATES ∪ ISOLATED_MANIFEST_PATHS`)
/// - Root `Cargo.toml` `[workspace].members` & `[workspace].exclude`
/// - All `Cargo.lock` files (`ALLOWED_REPO_LOCKFILES`)
/// - All `WORKSPACE_CRATES` `has_lib` / `has_bin` / `no_std` flags
/// - All isolated `[[bin]]` targets (`eval/candle_eval` and `fuzz`)
/// - Zero ghost paths in policy allowlists
pub fn check_bidirectional_tree_envelope_parity(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = audit_repo_tree_safety_and_roots(tree);
    let rel_set = tree.rel_set();

    // 1. Exact set of Cargo.toml manifests.
    let actual_manifests: BTreeSet<&str> = tree
        .files
        .iter()
        .filter(|f| f.rel == "Cargo.toml" || f.rel.ends_with("/Cargo.toml"))
        .map(|f| f.rel.as_str())
        .collect();
    let mut expected_manifests_owned: Vec<String> = vec!["Cargo.toml".to_string()];
    for spec in WORKSPACE_CRATES {
        expected_manifests_owned.push(format!("{}/Cargo.toml", spec.dir));
    }
    for &iso in ISOLATED_MANIFEST_PATHS {
        expected_manifests_owned.push(iso.to_string());
    }
    let expected_manifests: BTreeSet<&str> = expected_manifests_owned
        .iter()
        .map(String::as_str)
        .collect();
    for &extra in actual_manifests.difference(&expected_manifests) {
        violations.push(format!(
            "Tree parity gate (unclassified manifest): `{extra}` is not declared in \
             WORKSPACE_CRATES or ISOLATED_MANIFEST_PATHS"
        ));
    }
    for &ghost in expected_manifests.difference(&actual_manifests) {
        violations.push(format!(
            "Tree parity gate (ghost manifest): declared `{ghost}` does not exist in RepoTree"
        ));
    }

    // 2. Exact set of Cargo.lock files (catches accidental fuzz/Cargo.lock).
    let actual_locks: BTreeSet<&str> = tree
        .files
        .iter()
        .filter(|f| f.rel == "Cargo.lock" || f.rel.ends_with("/Cargo.lock"))
        .map(|f| f.rel.as_str())
        .collect();
    let expected_locks: BTreeSet<&str> = ALLOWED_REPO_LOCKFILES.iter().copied().collect();
    for &extra in actual_locks.difference(&expected_locks) {
        violations.push(format!(
            "Tree parity gate (unexpected lockfile): `{extra}` is not in ALLOWED_REPO_LOCKFILES"
        ));
    }
    for &ghost in expected_locks.difference(&actual_locks) {
        violations.push(format!(
            "Tree parity gate (missing lockfile): `{ghost}` is absent from RepoTree"
        ));
    }

    // 3. Root Cargo.toml [workspace].members and [workspace].exclude bidirectional parity.
    if let Ok(root_toml) = fs::read_to_string(repo_root.join("Cargo.toml")) {
        let members_vec = parse_toml_string_array(&root_toml, "workspace", "members");
        let actual_members: BTreeSet<&str> = members_vec.iter().map(String::as_str).collect();
        let expected_members: BTreeSet<&str> = WORKSPACE_CRATES.iter().map(|s| s.dir).collect();
        for &extra in actual_members.difference(&expected_members) {
            violations.push(format!(
                "Tree parity gate (workspace member): `{extra}` in Cargo.toml is missing from \
                 WORKSPACE_CRATES"
            ));
        }
        for &ghost in expected_members.difference(&actual_members) {
            violations.push(format!(
                "Tree parity gate (workspace member): `{ghost}` in WORKSPACE_CRATES is missing \
                 from Cargo.toml [workspace].members"
            ));
        }

        let exclude_vec = parse_toml_string_array(&root_toml, "workspace", "exclude");
        let actual_excludes: BTreeSet<&str> = exclude_vec.iter().map(String::as_str).collect();
        let expected_excludes_owned: Vec<String> = ISOLATED_MANIFEST_PATHS
            .iter()
            .filter_map(|p| p.strip_suffix("/Cargo.toml").map(str::to_string))
            .collect();
        let expected_excludes: BTreeSet<&str> =
            expected_excludes_owned.iter().map(String::as_str).collect();
        for &extra in actual_excludes.difference(&expected_excludes) {
            violations.push(format!(
                "Tree parity gate (workspace exclude): `{extra}` in Cargo.toml is missing from \
                 ISOLATED_MANIFEST_PATHS"
            ));
        }
        for &ghost in expected_excludes.difference(&actual_excludes) {
            violations.push(format!(
                "Tree parity gate (workspace exclude): `{ghost}` from ISOLATED_MANIFEST_PATHS is \
                 missing from Cargo.toml [workspace].exclude"
            ));
        }
    }

    // 4. Bidirectional has_lib / has_bin / no_std verification on every WORKSPACE_CRATES entry.
    for spec in WORKSPACE_CRATES {
        let lib_rel = format!("{}/src/lib.rs", spec.dir);
        let main_rel = format!("{}/src/main.rs", spec.dir);
        let has_actual_lib = rel_set.contains(lib_rel.as_str());
        let has_actual_bin = rel_set.contains(main_rel.as_str());
        if has_actual_lib != spec.has_lib {
            violations.push(format!(
                "Tree parity gate (target): `{}` has_lib={} in WORKSPACE_CRATES but `{lib_rel}` \
                 exists={has_actual_lib}",
                spec.dir, spec.has_lib
            ));
        }
        if has_actual_bin != spec.has_bin {
            violations.push(format!(
                "Tree parity gate (target): `{}` has_bin={} in WORKSPACE_CRATES but `{main_rel}` \
                 exists={has_actual_bin}",
                spec.dir, spec.has_bin
            ));
        }
        if has_actual_lib && let Ok(raw) = fs::read_to_string(repo_root.join(&lib_rel)) {
            let declares_no_std = has_non_test_code_compact(&raw, "#![no_std]");
            if declares_no_std != spec.no_std {
                violations.push(format!(
                    "Tree parity gate (no_std): `{lib_rel}` declares #![no_std]={declares_no_std} \
                     but WORKSPACE_CRATES says no_std={}",
                    spec.no_std
                ));
            }
        }
    }

    // 5. Bidirectional [[bin]] target verification for isolated crates.
    if let Ok(eval_toml) = fs::read_to_string(repo_root.join("eval/candle_eval/Cargo.toml")) {
        let mut eval_entries: BTreeSet<String> =
            parse_manifest_bin_paths(&eval_toml, "eval/candle_eval")
                .into_iter()
                .collect();
        if rel_set.contains("eval/candle_eval/src/lib.rs") {
            eval_entries.insert("eval/candle_eval/src/lib.rs".to_string());
        }
        let actual_eval_bins: BTreeSet<String> = tree
            .files
            .iter()
            .filter(|f| {
                if f.rel == "eval/candle_eval/src/lib.rs" {
                    return true;
                }
                if let Some(after) = f.rel.strip_prefix("eval/candle_eval/src/bin/") {
                    return (after.ends_with(".rs") && !after.contains('/'))
                        || after.ends_with("/main.rs");
                }
                false
            })
            .map(|f| f.rel.clone())
            .collect();
        let expected_forbid: BTreeSet<String> = ISOLATED_FORBID_UNSAFE_ENTRIES
            .iter()
            .map(|s| (*s).to_string())
            .collect();

        for extra in actual_eval_bins.difference(&eval_entries) {
            violations.push(format!(
                "Tree parity gate (eval bin): `{extra}` exists on disk but is undeclared in \
                 eval/candle_eval/Cargo.toml [[bin]]"
            ));
        }
        for ghost in eval_entries.difference(&actual_eval_bins) {
            violations.push(format!(
                "Tree parity gate (eval bin): `{ghost}` declared in eval/candle_eval/Cargo.toml \
                 does not exist in RepoTree"
            ));
        }
        for extra in eval_entries.difference(&expected_forbid) {
            violations.push(format!(
                "Tree parity gate (eval unsafe): `{extra}` is missing from \
                 ISOLATED_FORBID_UNSAFE_ENTRIES"
            ));
        }
        for ghost in expected_forbid.difference(&eval_entries) {
            violations.push(format!(
                "Tree parity gate (eval unsafe): ghost entry `{ghost}` in \
                 ISOLATED_FORBID_UNSAFE_ENTRIES"
            ));
        }
    }

    if let Ok(fuzz_toml) = fs::read_to_string(repo_root.join("fuzz/Cargo.toml")) {
        let declared_fuzz: BTreeSet<String> = parse_manifest_bin_paths(&fuzz_toml, "fuzz")
            .into_iter()
            .collect();
        let actual_fuzz: BTreeSet<String> = tree
            .files
            .iter()
            .filter(|f| f.rel.starts_with("fuzz/fuzz_targets/") && f.rel.ends_with(".rs"))
            .map(|f| f.rel.clone())
            .collect();
        for extra in actual_fuzz.difference(&declared_fuzz) {
            violations.push(format!(
                "Tree parity gate (fuzz bin): `{extra}` exists on disk but is undeclared in \
                 fuzz/Cargo.toml [[bin]]"
            ));
        }
        for ghost in declared_fuzz.difference(&actual_fuzz) {
            violations.push(format!(
                "Tree parity gate (fuzz bin): `{ghost}` declared in fuzz/Cargo.toml does not \
                 exist in RepoTree"
            ));
        }
    }

    // 6. Zero ghost entries across static path allowlists.
    for (list_name, entries) in [
        ("ALLOWED_FFI_UNSAFE_FILES", ALLOWED_FFI_UNSAFE_FILES),
        ("ALLOWED_TEST_UNSAFE_FILES", ALLOWED_TEST_UNSAFE_FILES),
        ("ALLOWED_FUZZ_UNSAFE_FILES", ALLOWED_FUZZ_UNSAFE_FILES),
        ("COPYLEFT_SCAN_EXCLUDED_PATHS", COPYLEFT_SCAN_EXCLUDED_PATHS),
        ("HASH_HEADER_EXTRA_REL_PATHS", HASH_HEADER_EXTRA_REL_PATHS),
        ("PUBLIC_DOC_ROOT_FILES", PUBLIC_DOC_ROOT_FILES),
    ] {
        for &entry in entries {
            if !rel_set.contains(entry) {
                violations.push(format!(
                    "Tree parity gate (ghost allowlist): `{entry}` in {list_name} does not exist \
                     in RepoTree"
                ));
            }
        }
    }

    violations
}

fn extract_ci_flag_pkgs(active_block: &str, prefix: &str) -> BTreeSet<String> {
    let mut pkgs = BTreeSet::new();
    let mut rest = active_block;
    while let Some(pos) = rest.find(prefix) {
        let after = &rest[pos + prefix.len()..];
        let trimmed = after.trim_start();
        let pkg: String = trimmed
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        if !pkg.is_empty() {
            pkgs.insert(pkg);
        }
        rest = after;
    }
    pkgs
}

/// Audits CI YAML for 40-char lowercase hex SHA pinning on every `uses:`, `persist-credentials:
/// false` on every `actions/checkout`, and **bidirectional** `no_std` / `wasm32` crate list parity
/// with [`WORKSPACE_CRATES`].
pub fn audit_ci_yaml_pins_and_matrix(ci_yaml: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let lines: Vec<&str> = ci_yaml.lines().collect();

    for (idx, raw_line) in lines.iter().enumerate() {
        let stripped = strip_hash_comments(raw_line);
        let trimmed = stripped.trim();
        let Some(after_uses) = trimmed
            .strip_prefix("uses:")
            .or_else(|| trimmed.strip_prefix("- uses:"))
        else {
            continue;
        };
        let target = after_uses.trim();
        if target.starts_with("./") {
            continue;
        }
        let lineno = idx + 1;
        let Some((_, sha)) = target.split_once('@') else {
            violations.push(format!(
                "CI pinning gate: {CI_WORKFLOW_REL_PATH}:{lineno}: unpinned action `{target}`"
            ));
            continue;
        };
        let valid_sha = sha.len() == 40
            && sha
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        if !valid_sha {
            violations.push(format!(
                "CI pinning gate: {CI_WORKFLOW_REL_PATH}:{lineno}: action `{target}` is not pinned \
                 to a 40-char lowercase hex SHA"
            ));
        }

        if target.starts_with("actions/checkout@") {
            let mut has_persist_false = false;
            for next_line in lines.iter().skip(idx + 1).take(6) {
                let nt = strip_hash_comments(next_line);
                let ntrim = nt.trim();
                if ntrim.starts_with("- ") {
                    break;
                }
                if ntrim == "persist-credentials: false" {
                    has_persist_false = true;
                    break;
                }
            }
            if !has_persist_false {
                violations.push(format!(
                    "CI security gate: {CI_WORKFLOW_REL_PATH}:{lineno}: `actions/checkout` must \
                     set `persist-credentials: false`"
                ));
            }
        }
    }

    let expected_no_std: BTreeSet<String> = WORKSPACE_CRATES
        .iter()
        .filter(|c| c.no_std)
        .map(|c| c.pkg_name.to_string())
        .collect();
    let expected_wasm: BTreeSet<String> = WORKSPACE_CRATES
        .iter()
        .filter(|c| c.wasm_compatible)
        .map(|c| c.pkg_name.to_string())
        .collect();

    let jobs = parse_ci_job_blocks(ci_yaml);
    if let Some(rust_block) = jobs.get("rust-check-matrix") {
        let active = strip_hash_comments(rust_block);
        for pkg in &expected_no_std {
            let needle = format!("cargo rustc --locked -p {pkg} --no-default-features");
            if !active.contains(&needle) {
                violations.push(format!(
                    "CI parity gate: `rust-check-matrix` missing `#![no_std]` check `{needle}`"
                ));
            }
        }
        let actual_no_std = extract_ci_flag_pkgs(&active, "cargo rustc --locked -p ");
        for ghost in actual_no_std.difference(&expected_no_std) {
            violations.push(format!(
                "CI parity gate: `rust-check-matrix` has ghost `#![no_std]` crate `{ghost}` not \
                 marked `no_std` in WORKSPACE_CRATES"
            ));
        }

        let actual_wasm = extract_ci_flag_pkgs(&active, "--target wasm32-unknown-unknown -p ");
        for missing in expected_wasm.difference(&actual_wasm) {
            violations.push(format!(
                "CI parity gate: `rust-check-matrix` missing `wasm32` check for `{missing}`"
            ));
        }
        for ghost in actual_wasm.difference(&expected_wasm) {
            violations.push(format!(
                "CI parity gate: `rust-check-matrix` has ghost `wasm32` crate `{ghost}` not \
                 marked `wasm_compatible` in WORKSPACE_CRATES"
            ));
        }
    }

    if let Some(msrv_block) = jobs.get("msrv-check") {
        let active = strip_hash_comments(msrv_block);
        let actual_msrv_no_std = extract_ci_flag_pkgs(&active, "cargo rustc --locked -p ");
        for missing in expected_no_std.difference(&actual_msrv_no_std) {
            violations.push(format!(
                "CI parity gate: `msrv-check` missing `#![no_std]` check for `{missing}`"
            ));
        }
        for ghost in actual_msrv_no_std.difference(&expected_no_std) {
            violations.push(format!(
                "CI parity gate: `msrv-check` has ghost `#![no_std]` crate `{ghost}`"
            ));
        }
    }

    violations
}

/// Checks multi-workspace `Cargo.toml` metadata parity (version, edition, MSRV, license, resolver)
/// and `.github/workflows/ci.yml` SHA pinning + bidirectional `no_std`/`wasm32` crate list parity.
pub fn check_workspace_metadata_and_ci_parity(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    let root_ver = read_workspace_version(repo_root);
    let root_toml_path = repo_root.join("Cargo.toml");
    if let Ok(root_toml) = fs::read_to_string(&root_toml_path) {
        let checks = [
            ("workspace", "resolver", REQUIRED_WORKSPACE_RESOLVER),
            ("workspace.package", "edition", REQUIRED_WORKSPACE_EDITION),
            ("workspace.package", "rust-version", REQUIRED_WORKSPACE_MSRV),
            ("workspace.package", "license", REQUIRED_WORKSPACE_LICENSE),
        ];
        for (sec, key, want) in checks {
            let got = parse_toml_section_value(&root_toml, sec, key);
            if got.as_deref() != Some(want) {
                violations.push(format!(
                    "Metadata parity gate: Cargo.toml [{sec}].{key} expected `{want}`, got \
                     `{got:?}`"
                ));
            }
        }
    } else {
        violations.push("Metadata parity gate: missing root Cargo.toml".to_string());
    }

    for &manifest_rel in ISOLATED_MANIFEST_PATHS {
        let path = repo_root.join(manifest_rel);
        let Ok(text) = fs::read_to_string(&path) else {
            violations.push(format!("Metadata parity gate: missing `{manifest_rel}`"));
            continue;
        };
        let checks = [
            ("package", "version", root_ver.as_str()),
            ("package", "edition", REQUIRED_WORKSPACE_EDITION),
            ("package", "rust-version", REQUIRED_WORKSPACE_MSRV),
            ("package", "license", REQUIRED_WORKSPACE_LICENSE),
            ("workspace", "resolver", REQUIRED_WORKSPACE_RESOLVER),
        ];
        for (sec, key, want) in checks {
            let got = parse_toml_section_value(&text, sec, key);
            if got.as_deref() != Some(want) {
                violations.push(format!(
                    "Metadata parity gate: {manifest_rel} [{sec}].{key} expected `{want}`, got \
                     `{got:?}`"
                ));
            }
        }
    }

    let ci_path = repo_root.join(CI_WORKFLOW_REL_PATH);
    if let Ok(ci_yaml) = fs::read_to_string(&ci_path) {
        violations.extend(audit_ci_yaml_pins_and_matrix(&ci_yaml));
    } else {
        violations.push(format!("CI parity gate: missing `{CI_WORKFLOW_REL_PATH}`"));
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scanner::RepoFile;

    fn make_synthetic_clean_tree() -> RepoTree {
        let files: Vec<RepoFile> = ALLOWED_REPO_ROOT_ENTRIES
            .iter()
            .map(|&entry| {
                let is_dir = matches!(entry, ".cargo" | ".github")
                    || (!entry.contains('.') && !entry.starts_with("LICENSE"));
                let rel = if is_dir {
                    format!("{entry}/ok.rs")
                } else {
                    entry.to_string()
                };
                RepoFile {
                    rel,
                    size_bytes: 128,
                }
            })
            .collect();
        let total_bytes = files.iter().map(|f| f.size_bytes).sum();
        RepoTree {
            files,
            total_bytes,
            used_git: false,
        }
    }

    #[test]
    fn positive_and_negative_controls_for_tree_size_ext_git_and_root_audits() {
        let clean = make_synthetic_clean_tree();
        let clean_hits = audit_repo_tree_safety_and_roots(&clean);
        assert!(
            clean_hits.is_empty(),
            "unexpected clean tree hits: {clean_hits:?}"
        );

        // Positive controls: oversized file, total size overflow, forbidden ext, unknown ext,
        // leaked `.git/`, unclassified root, and ghost root.
        let mut bad = clean.clone();
        bad.files.retain(|f| !f.rel.starts_with("models/"));
        bad.files.push(RepoFile {
            rel: ".git/HEAD".to_string(),
            size_bytes: 23,
        });
        bad.files.push(RepoFile {
            rel: "crates/core/secret.key".to_string(),
            size_bytes: 64,
        });
        bad.files.push(RepoFile {
            rel: "crates/core/state.lmnkl.corrupt".to_string(),
            size_bytes: 64,
        });
        bad.files.push(RepoFile {
            rel: "crates/core/weird.xyz".to_string(),
            size_bytes: 64,
        });
        bad.files.push(RepoFile {
            rel: "crates/core/huge.rs".to_string(),
            size_bytes: MAX_REPO_SINGLE_FILE_BYTES + 1,
        });
        bad.files.push(RepoFile {
            rel: "stray_dir/foo.rs".to_string(),
            size_bytes: 32,
        });
        bad.total_bytes = MAX_REPO_TREE_TOTAL_BYTES + 1;

        let hits = audit_repo_tree_safety_and_roots(&bad);
        assert!(hits.iter().any(|v| v.contains("total size")));
        assert!(hits.iter().any(|v| v.contains("file size")));
        assert!(hits.iter().any(|v| v.contains("`.git` path leaked")));
        assert!(hits.iter().any(|v| v.contains("`.key`")));
        assert!(hits.iter().any(|v| v.contains("`.lmnkl`")));
        assert!(hits.iter().any(|v| v.contains("unknown ext/name")));
        assert!(hits.iter().any(|v| v.contains("unclassified root")));
        assert!(hits.iter().any(|v| v.contains("ghost root")));
    }

    #[test]
    fn offline_gitignore_fallback_matches_git_ls_files_exactly_and_excludes_dot_git() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let fallback = RepoTree::scan_fallback(root);
        assert!(
            !fallback
                .files
                .iter()
                .any(|f| f.rel == ".git" || f.rel.starts_with(".git/")),
            "fallback walker must never include .git/"
        );
        if root.join(".git").exists()
            && let Ok(git_tree) = RepoTree::scan_git(root)
        {
            let git_set = git_tree.rel_set();
            let fb_set = fallback.rel_set();
            let only_git: Vec<&&str> = git_set.difference(&fb_set).collect();
            let only_fb: Vec<&&str> = fb_set.difference(&git_set).collect();
            assert!(
                only_git.is_empty() && only_fb.is_empty(),
                "git vs fallback tree mismatch: only_git={only_git:?}, only_fb={only_fb:?}"
            );
        }
    }

    #[test]
    fn positive_and_negative_controls_for_bidirectional_ci_and_unclassified_manifest() {
        let bad_ci = concat!(
            "jobs:\n",
            "  rust-check-matrix:\n",
            "    steps:\n",
            "      - uses: actions/checkout@v4\n",
            "      - run: cargo rustc --locked -p ghost-crate --no-default-features --lib\n",
            "      - run: cargo rustc --locked --target wasm32-unknown-unknown -p ghost-wasm\n",
            "  msrv-check:\n",
            "    steps:\n",
            "      - run: cargo rustc --locked -p ghost-msrv --no-default-features --lib\n",
        );
        let ci_hits = audit_ci_yaml_pins_and_matrix(bad_ci);
        assert!(
            ci_hits
                .iter()
                .any(|v| v.contains("40-char lowercase hex SHA"))
        );
        assert!(
            ci_hits
                .iter()
                .any(|v| v.contains("persist-credentials: false"))
        );
        assert!(ci_hits.iter().any(|v| v.contains("missing `wasm32`")));
        assert!(ci_hits.iter().any(|v| v.contains("ghost `wasm32`")));
        assert!(ci_hits.iter().any(|v| v.contains("ghost `#![no_std]`")));

        // Positive control for unclassified manifest + stray fuzz/Cargo.lock.
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root");
        let mut tree = RepoTree::scan(root).expect("scan repo");
        tree.files.push(RepoFile {
            rel: "crates/rogue/Cargo.toml".to_string(),
            size_bytes: 64,
        });
        tree.files.push(RepoFile {
            rel: "fuzz/Cargo.lock".to_string(),
            size_bytes: 64,
        });
        let parity_hits = check_bidirectional_tree_envelope_parity(root, &tree);
        assert!(
            parity_hits
                .iter()
                .any(|v| v.contains("unclassified manifest") && v.contains("crates/rogue"))
        );
        assert!(
            parity_hits
                .iter()
                .any(|v| v.contains("unexpected lockfile") && v.contains("fuzz/Cargo.lock"))
        );
    }
}
