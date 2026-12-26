// name: xtask/src/gates/tree_audit.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Full `.gitignore`-driven repository tree safety valves, bidirectional exact-set checks
//! (`Cargo.toml`, `[[bin]]`, `#![no_std]`, `wasm32`, top-level entries, `Cargo.lock`, allowlist
//! ghost detection), and multi-workspace metadata + CI parity gates.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::envelope::{
    ALLOWED_DECLASSIFY_CALL_FILES, ALLOWED_FFI_UNSAFE_FILES, ALLOWED_FUZZ_UNSAFE_FILES,
    ALLOWED_REPO_EXACT_FILENAMES, ALLOWED_REPO_EXTENSIONS, ALLOWED_REPO_LOCKFILES,
    ALLOWED_REPO_ROOT_ENTRIES, ALLOWED_TEST_UNSAFE_FILES, BoundaryRole, CI_WORKFLOW_REL_PATH,
    COPYLEFT_FORBIDDEN_TOKENS, COPYLEFT_SCAN_EXCLUDED_PATHS, EA01_ALLOWED_STD_ENV_SRC_FILES,
    EA01_ALLOWED_STD_OS_SRC_FILES, FORBIDDEN_DEFAULT_FEATURES, FORBIDDEN_REPO_EXTENSIONS,
    HASH_HEADER_EXTRA_REL_PATHS, ISOLATED_FORBID_UNSAFE_ENTRIES, ISOLATED_MANIFEST_PATHS,
    MAX_AGENTS_MD_BYTES, MAX_IMMEDIATE_SUBDIRS, MAX_REPO_SINGLE_FILE_BYTES,
    MAX_REPO_TREE_TOTAL_BYTES, PUBLIC_DOC_ROOT_FILES, REQUIRED_WORKSPACE_EDITION,
    REQUIRED_WORKSPACE_LICENSE, REQUIRED_WORKSPACE_MSRV, REQUIRED_WORKSPACE_RESOLVER,
    SUB_MANIFESTS, SubManifestKind, SubManifestSpec, WORKSPACE_CRATES, classify_circular_path,
};
use crate::gates::purity::has_crate_top_inner_attr;
use crate::scanner::{
    RepoTree, gh_expr_guarantees, is_yaml_block_scalar_header, parse_ci_job_blocks,
    parse_deny_toml_policy, parse_manifest_bin_paths, parse_manifest_deps,
    parse_toml_section_value, parse_toml_string_array, parse_workflow_yaml, read_workspace_version,
    split_yaml_mapping_entry, strip_hash_comments, strip_yaml_inline_comment,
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

/// Returns a copy-pasteable Default-Deny `[package.metadata.liminika]` passport template inferred
/// from a crate directory path (`substrate/*`, `adapters/*`, `platform/*`, `apps/*`, or fallback).
pub fn passport_template_for_dir(crate_dir: &str) -> String {
    const REG_HINT: &str = "Register in `xtask/src/envelope/workspace.rs` (`WORKSPACE_CRATES`) \
        and root `Cargo.toml` `[workspace].members`.";
    let (role, profile, registration_hint) = if crate_dir.starts_with("substrate/") {
        ("core_runtime", "core_std_pure", REG_HINT)
    } else if crate_dir.starts_with("adapters/") {
        ("workload_adapter", "workload_adapter", REG_HINT)
    } else if crate_dir.starts_with("platform/") {
        ("platform_layer", "platform_layer", REG_HINT)
    } else if crate_dir.starts_with("apps/") {
        ("app_shell", "app_shell", REG_HINT)
    } else {
        (
            "workload_adapter",
            "workload_adapter",
            "Place under `substrate/`, `adapters/`, `platform/`, or `apps/` and register in \
             `xtask/src/envelope/workspace.rs`.",
        )
    };
    format!(
        "Add to `{crate_dir}/Cargo.toml`:\n\
         [package.metadata.liminika]\n\
         role = \"{role}\"\n\
         envelope_profile = \"{profile}\"\n\
         unsafe_policy = \"forbid\"\n\
         {registration_hint}"
    )
}

fn push_set_diff<T: Ord + std::fmt::Display>(
    actual: &BTreeSet<T>,
    expected: &BTreeSet<T>,
    violations: &mut Vec<String>,
    on_extra: impl Fn(&T) -> String,
    on_missing: impl Fn(&T) -> String,
) {
    for extra in actual.difference(expected) {
        violations.push(on_extra(extra));
    }
    for missing in expected.difference(actual) {
        violations.push(on_missing(missing));
    }
}

fn push_fmt_diff<T: Ord + std::fmt::Display>(
    actual: &BTreeSet<T>,
    expected: &BTreeSet<T>,
    violations: &mut Vec<String>,
    extra_prefix: &str,
    extra_suffix: &str,
    missing_prefix: &str,
    missing_suffix: &str,
) {
    push_set_diff(
        actual,
        expected,
        violations,
        |x| format!("{extra_prefix}`{x}`{extra_suffix}"),
        |x| format!("{missing_prefix}`{x}`{missing_suffix}"),
    );
}

fn check_toml_kv_checks(
    manifest_rel: &str,
    toml_text: &str,
    checks: &[(&str, &str, &str)],
    violations: &mut Vec<String>,
) {
    for &(sec, key, want) in checks {
        let got = parse_toml_section_value(toml_text, sec, key);
        if got.as_deref() != Some(want) {
            violations.push(format!(
                "Metadata parity gate: {manifest_rel} [{sec}].{key} expected `{want}`, got `{got:?}`"
            ));
        }
    }
}

fn is_subdir_ceiling_exempt(dir: &str) -> bool {
    if dir.is_empty() {
        return true;
    }
    let first = dir.split('/').next().unwrap_or(dir);
    if first.starts_with('.') || first == "target" {
        return true;
    }
    for spec in WORKSPACE_CRATES {
        let src_dir = format!("{}/src", spec.dir);
        if dir == src_dir || dir.starts_with(&format!("{src_dir}/")) {
            return true;
        }
    }
    for sub in SUB_MANIFESTS {
        let src_dir = format!("{}/src", sub.dir);
        if dir == src_dir || dir.starts_with(&format!("{src_dir}/")) {
            return true;
        }
    }
    false
}

/// Enforces the default `<= 4` immediate subdirectories rule across all non-exempt directories
/// discovered from [`RepoTree::files`].
///
/// Exempt directories are strictly: (1) repository root `""`, (2) `<crate_dir>/src` subtrees, and
/// (3) hidden/generated directories (`.`-prefixed or `target`).
pub fn audit_immediate_subdir_ceiling(tree: &RepoTree) -> Vec<String> {
    let mut children: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for file in &tree.files {
        let segs: Vec<&str> = file.rel.split('/').collect();
        if segs.len() < 2 {
            continue;
        }
        // Directory segments exclude the final filename segment.
        let dir_count = segs.len() - 1;
        for depth in 0..dir_count {
            let parent = if depth == 0 {
                String::new()
            } else {
                segs[..depth].join("/")
            };
            children
                .entry(parent)
                .or_default()
                .insert(segs[depth].to_string());
        }
    }

    let mut violations = Vec::new();
    for (parent, subdirs) in &children {
        if is_subdir_ceiling_exempt(parent) {
            continue;
        }
        if subdirs.len() > MAX_IMMEDIATE_SUBDIRS {
            let list: Vec<&str> = subdirs.iter().map(String::as_str).collect();
            violations.push(format!(
                "Tree audit gate (subdir ceiling): `{parent}/` has {} immediate subdirectories \
                 (ceiling is <= {MAX_IMMEDIATE_SUBDIRS}): [{}]",
                subdirs.len(),
                list.join(", ")
            ));
        }
    }
    violations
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
        if file.rel == "AGENTS.md" && file.size_bytes > MAX_AGENTS_MD_BYTES {
            violations.push(format!(
                "Tree audit gate (AGENTS.md ceiling): `AGENTS.md` is {} B, exceeding \
                 MAX_AGENTS_MD_BYTES ({} B)",
                file.size_bytes, MAX_AGENTS_MD_BYTES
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
    push_set_diff(
        &actual_roots,
        &expected_roots,
        &mut violations,
        |extra| {
            format!(
                "Tree audit gate (unclassified root): top-level entry `{extra}` is not registered \
                 in ALLOWED_REPO_ROOT_ENTRIES"
            )
        },
        |ghost| {
            format!(
                "Tree audit gate (ghost root): ALLOWED_REPO_ROOT_ENTRIES contains non-existent \
                 `{ghost}`"
            )
        },
    );

    violations
}

/// Structurally verifies that an isolated workspace `deny.toml` is at least as strict as root
/// `deny.toml` (comment- and whitespace-insensitive):
/// - `[licenses].allow` is non-empty, contains zero copyleft tokens, and is a strict subset of
///   root `[licenses].allow` (no license expansion).
/// - `[licenses].confidence-threshold` is >= root threshold.
/// - `[bans].wildcards == "deny"`, `[sources].unknown-registry == "deny"`,
///   `[sources].unknown-git == "deny"`, `[sources].allow-git` is empty, and
///   `[sources].allow-registry` is a subset of root.
/// - `[advisories].unmaintained == "all"` and `[advisories].yanked` is `"warn"` or `"deny"`.
pub fn audit_deny_toml_subset_strictness(
    root_deny_text: &str,
    sub_deny_text: &str,
    sub_rel: &str,
) -> Vec<String> {
    let root = parse_deny_toml_policy(root_deny_text);
    let sub = parse_deny_toml_policy(sub_deny_text);
    let mut violations = Vec::new();

    if sub.licenses_allow.is_empty() {
        violations.push(format!(
            "Sub-manifest deny.toml gate ({sub_rel}): `[licenses].allow` must not be empty"
        ));
    }
    let root_licenses: BTreeSet<&str> = root.licenses_allow.iter().map(String::as_str).collect();
    for lic in &sub.licenses_allow {
        if !root_licenses.contains(lic.as_str()) {
            violations.push(format!(
                "Sub-manifest deny.toml gate ({sub_rel}): license `{lic}` expands beyond root \
                 deny.toml `[licenses].allow`"
            ));
        }
        let lower = lic.to_ascii_lowercase();
        for &bad in COPYLEFT_FORBIDDEN_TOKENS {
            if lower.contains(&bad.to_ascii_lowercase()) {
                violations.push(format!(
                    "Sub-manifest deny.toml gate ({sub_rel}): copyleft license `{lic}` is \
                     forbidden"
                ));
            }
        }
    }

    match (root.confidence_threshold, sub.confidence_threshold) {
        (Some(root_thr), Some(sub_thr)) if sub_thr + f64::EPSILON >= root_thr => {}
        (Some(root_thr), got) => {
            violations.push(format!(
                "Sub-manifest deny.toml gate ({sub_rel}): `[licenses].confidence-threshold` \
                 expected >= {root_thr}, got {got:?}"
            ));
        }
        (None, _) => {
            violations.push(
                "Sub-manifest deny.toml gate (deny.toml): root `[licenses].confidence-threshold` \
                 is missing"
                    .to_string(),
            );
        }
    }

    for (field, got, want) in [
        ("[bans].wildcards", sub.bans_wildcards.as_deref(), "deny"),
        (
            "[advisories].unmaintained",
            sub.advisories_unmaintained.as_deref(),
            "all",
        ),
        (
            "[sources].unknown-registry",
            sub.sources_unknown_registry.as_deref(),
            "deny",
        ),
        (
            "[sources].unknown-git",
            sub.sources_unknown_git.as_deref(),
            "deny",
        ),
    ] {
        if got != Some(want) {
            violations.push(format!(
                "Sub-manifest deny.toml gate ({sub_rel}): `{field}` must be `\"{want}\"`, got \
                 {got:?}"
            ));
        }
    }
    let yanked_ok = match root.advisories_yanked.as_deref() {
        Some("deny") => sub.advisories_yanked.as_deref() == Some("deny"),
        _ => matches!(sub.advisories_yanked.as_deref(), Some("warn" | "deny")),
    };
    if !yanked_ok {
        violations.push(format!(
            "Sub-manifest deny.toml gate ({sub_rel}): `[advisories].yanked` must be at least as \
             strict as root ({:?}), got {:?}",
            root.advisories_yanked, sub.advisories_yanked
        ));
    }
    if !sub.sources_allow_git.is_empty() {
        violations.push(format!(
            "Sub-manifest deny.toml gate ({sub_rel}): `[sources].allow-git` must be empty, got \
             {:?}",
            sub.sources_allow_git
        ));
    }
    let root_regs: BTreeSet<&str> = root
        .sources_allow_registry
        .iter()
        .map(String::as_str)
        .collect();
    for reg in &sub.sources_allow_registry {
        if !root_regs.contains(reg.as_str()) {
            violations.push(format!(
                "Sub-manifest deny.toml gate ({sub_rel}): registry `{reg}` expands beyond root \
                 deny.toml `[sources].allow-registry`"
            ));
        }
    }

    violations
}

/// Verifies `.github/workflows/ci.yml` executes `cargo test`, `cargo clippy`, and `cargo deny`
/// for every registered `SubManifestKind::IsolatedWorkspace` (ignoring commented-out YAML lines).
pub fn audit_ci_yaml_isolated_workspaces(
    ci_yaml: &str,
    sub_manifests: &[SubManifestSpec],
) -> Vec<String> {
    let active = strip_hash_comments(ci_yaml);
    let mut violations = Vec::new();
    for spec in sub_manifests {
        if spec.kind != SubManifestKind::IsolatedWorkspace {
            continue;
        }
        for (label, token) in [
            ("cargo test", spec.ci_test_token),
            ("cargo clippy", spec.ci_clippy_token),
            ("cargo deny", spec.ci_deny_token),
        ] {
            let Some(tok) = token else {
                violations.push(format!(
                    "Sub-manifest CI gate ({}): missing required `{label}` contract token in \
                     SUB_MANIFESTS",
                    spec.dir
                ));
                continue;
            };
            if !active.contains(tok) {
                violations.push(format!(
                    "Sub-manifest CI gate ({}): {CI_WORKFLOW_REL_PATH} is missing `{label}` \
                     invocation `{tok}`",
                    spec.dir
                ));
            }
        }
    }
    violations
}

/// Fails closed if any tracked repository file does not map deterministically to a circular
/// 4-layer membership path (`envelope/...`, `r0/...`, `r1/...`, `r2/...`, `app/...`, `docs/...`,
/// `archive/...`, `ffi`, `examples`, `fuzz`).
pub fn audit_circular_path_membership(tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    for file in &tree.files {
        if classify_circular_path(&file.rel).is_none() {
            violations.push(format!(
                "Tree audit gate (circular membership): floating path `{}` has no deterministic \
                 circular 4-layer path assignment",
                file.rel
            ));
        }
    }
    violations
}

/// Enforces bidirectional exact-set parity between the live `.gitignore`-driven [`RepoTree`] and
/// the declarative [`crate::envelope`] tables:
/// - All `Cargo.toml` manifests (`root ∪ root WORKSPACE_CRATES ∪ SUB_MANIFESTS`)
/// - Four-way lockstep for all `SubManifestKind::{IsolatedWorkspace, FuzzHarness}` entries
/// - Root `Cargo.toml` `[workspace].members` & `[workspace].exclude` (0 reverse bridge edges)
/// - All `Cargo.lock` files (`ALLOWED_REPO_LOCKFILES`)
/// - All `WORKSPACE_CRATES` `has_lib` / `has_bin` / `no_std` flags
/// - All isolated `[[bin]]` targets (`eval/candle_eval` and `fuzz`)
/// - Zero ghost paths in policy allowlists
pub fn check_bidirectional_tree_envelope_parity(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = audit_repo_tree_safety_and_roots(tree);
    violations.extend(audit_immediate_subdir_ceiling(tree));
    violations.extend(audit_circular_path_membership(tree));
    let rel_set = tree.rel_set();

    // 1. Exact set of Cargo.toml manifests (root + root members + SUB_MANIFESTS).
    let actual_manifests: BTreeSet<&str> = tree
        .files
        .iter()
        .filter(|f| f.rel == "Cargo.toml" || f.rel.ends_with("/Cargo.toml"))
        .map(|f| f.rel.as_str())
        .collect();
    let mut expected_manifests_owned: Vec<String> = vec!["Cargo.toml".to_string()];
    for spec in WORKSPACE_CRATES.iter().filter(|s| s.is_root_member) {
        expected_manifests_owned.push(format!("{}/Cargo.toml", spec.dir));
    }
    for sub in SUB_MANIFESTS {
        expected_manifests_owned.push(sub.manifest_rel.to_string());
    }
    let expected_manifests: BTreeSet<&str> = expected_manifests_owned
        .iter()
        .map(String::as_str)
        .collect();
    push_set_diff(
        &actual_manifests,
        &expected_manifests,
        &mut violations,
        |extra| {
            let dir = extra.strip_suffix("/Cargo.toml").unwrap_or(extra);
            let tpl = passport_template_for_dir(dir);
            format!(
                "Tree parity gate (unclassified manifest): `{extra}` is not declared in \
                 WORKSPACE_CRATES or SUB_MANIFESTS. {tpl}"
            )
        },
        |ghost| {
            format!(
                "Tree parity gate (ghost manifest): declared `{ghost}` does not exist in RepoTree"
            )
        },
    );

    // 1b. Sub-manifest 4-way lockstep: IsolatedWorkspace (Cargo.lock + strict deny.toml) vs
    //     FuzzHarness (zero Cargo.lock).
    let root_deny_text = fs::read_to_string(repo_root.join("deny.toml")).unwrap_or_default();
    for sub in SUB_MANIFESTS {
        if sub.kind == SubManifestKind::FuzzHarness {
            let forbidden_lock = format!("{}/Cargo.lock", sub.dir);
            if rel_set.contains(forbidden_lock.as_str()) {
                violations.push(format!(
                    "Sub-manifest lockstep gate ({}): FuzzHarness must not track `{forbidden_lock}`",
                    sub.dir
                ));
            }
            continue;
        }
        for (field, opt_rel) in [
            ("lockfile_rel", sub.lockfile_rel),
            ("deny_toml_rel", sub.deny_toml_rel),
        ] {
            match opt_rel {
                Some(r) if !rel_set.contains(r) => violations.push(format!(
                    "Sub-manifest lockstep gate ({}): missing required `{r}`",
                    sub.dir
                )),
                Some(r) if field == "deny_toml_rel" => {
                    if let Ok(sub_deny_text) = fs::read_to_string(repo_root.join(r)) {
                        violations.extend(audit_deny_toml_subset_strictness(
                            &root_deny_text,
                            &sub_deny_text,
                            r,
                        ));
                    }
                }
                Some(_) => {}
                None => violations.push(format!(
                    "Sub-manifest lockstep gate ({}): IsolatedWorkspace must declare {field}",
                    sub.dir
                )),
            }
        }
    }

    // 2. Exact set of Cargo.lock files (catches accidental fuzz/Cargo.lock).
    let actual_locks: BTreeSet<&str> = tree
        .files
        .iter()
        .filter(|f| f.rel == "Cargo.lock" || f.rel.ends_with("/Cargo.lock"))
        .map(|f| f.rel.as_str())
        .collect();
    let expected_locks: BTreeSet<&str> = ALLOWED_REPO_LOCKFILES.iter().copied().collect();
    push_fmt_diff(
        &actual_locks,
        &expected_locks,
        &mut violations,
        "Tree parity gate (unexpected lockfile): ",
        " is not in ALLOWED_REPO_LOCKFILES",
        "Tree parity gate (missing lockfile): ",
        " is absent from RepoTree",
    );

    // 3. Root Cargo.toml [workspace].members and [workspace].exclude bidirectional parity.
    if let Ok(root_toml) = fs::read_to_string(repo_root.join("Cargo.toml")) {
        let members_vec = parse_toml_string_array(&root_toml, "workspace", "members");
        let actual_members: BTreeSet<&str> = members_vec.iter().map(String::as_str).collect();
        let expected_members: BTreeSet<&str> = WORKSPACE_CRATES
            .iter()
            .filter(|s| s.is_root_member)
            .map(|s| s.dir)
            .collect();
        push_fmt_diff(
            &actual_members,
            &expected_members,
            &mut violations,
            "Tree parity gate (workspace member): ",
            " in Cargo.toml is missing from root WORKSPACE_CRATES",
            "Tree parity gate (workspace member): ",
            " in WORKSPACE_CRATES is missing from Cargo.toml [workspace].members",
        );

        let exclude_vec = parse_toml_string_array(&root_toml, "workspace", "exclude");
        let actual_excludes: BTreeSet<&str> = exclude_vec.iter().map(String::as_str).collect();
        let expected_excludes: BTreeSet<&str> = SUB_MANIFESTS.iter().map(|s| s.dir).collect();
        push_fmt_diff(
            &actual_excludes,
            &expected_excludes,
            &mut violations,
            "Tree parity gate (workspace exclude): ",
            " in Cargo.toml is missing from SUB_MANIFESTS",
            "Tree parity gate (workspace exclude): ",
            " from SUB_MANIFESTS is missing from Cargo.toml [workspace].exclude",
        );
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
        if has_actual_lib && let Ok(parsed) = tree.parsed_rust(repo_root, &lib_rel) {
            let declares_no_std = has_crate_top_inner_attr(&parsed, "[no_std]");
            if declares_no_std != spec.no_std {
                violations.push(format!(
                    "Tree parity gate (no_std): `{lib_rel}` declares #![no_std]={declares_no_std} \
                     but WORKSPACE_CRATES says no_std={}",
                    spec.no_std
                ));
            }
        }
        // Default-Deny `build.rs` and custom `[package].build` scripts inside all System crates
        // (Axiom EA-01: prevents build-time arbitrary code execution / ambient I/O bypass).
        let crate_manifest_text =
            fs::read_to_string(repo_root.join(spec.dir).join("Cargo.toml")).unwrap_or_default();
        if spec.boundary_role != BoundaryRole::Envelope {
            let build_rs_rel = format!("{}/build.rs", spec.dir);
            if rel_set.contains(build_rs_rel.as_str()) {
                violations.push(format!(
                    "Envelope Axiom EA-01 (build script Default-Deny): `{build_rs_rel}` is \
                     forbidden in System crate `{}`",
                    spec.dir
                ));
            }
            if let Some(custom_build) =
                parse_toml_section_value(&crate_manifest_text, "package", "build")
            {
                violations.push(format!(
                    "Envelope Axiom EA-01 (build script Default-Deny): `{}/Cargo.toml` sets \
                     `[package].build = \"{custom_build}\"` (build scripts are forbidden in \
                     System crates)",
                    spec.dir
                ));
            }
        }
        // Cover `src/bin/*.rs` inside any workspace crate (Axiom EA-05): verify every extra bin
        // carries mandatory crate-top attributes and is declared in Cargo.toml.
        let bin_prefix = format!("{}/src/bin/", spec.dir);
        let crate_manifest_bins: BTreeSet<String> =
            parse_manifest_bin_paths(&crate_manifest_text, spec.dir)
                .into_iter()
                .collect();
        for file in &tree.files {
            let rel = file.rel.as_str();
            if !rel.starts_with(&bin_prefix) || !rel.ends_with(".rs") {
                continue;
            }
            if !crate_manifest_bins.contains(rel) {
                violations.push(format!(
                    "Tree parity gate (workspace src/bin): `{rel}` exists on disk but is \
                     undeclared in `{}/Cargo.toml` `[[bin]]`",
                    spec.dir
                ));
            }
            if let Ok(parsed) = tree.parsed_rust(repo_root, rel) {
                if spec.unsafe_policy == crate::envelope::UnsafePolicy::Forbid
                    && !has_crate_top_inner_attr(&parsed, "[forbid(unsafe_code)]")
                {
                    violations.push(format!(
                        "Tree parity gate (workspace src/bin): `{rel}` missing crate-top \
                         `#![forbid(unsafe_code)]`"
                    ));
                }
                if !has_crate_top_inner_attr(&parsed, "[deny(missing_docs)]") {
                    violations.push(format!(
                        "Tree parity gate (workspace src/bin): `{rel}` missing crate-top \
                         `#![deny(missing_docs)]`"
                    ));
                }
            }
        }
    }

    // 5. Bidirectional [[bin]] target verification for isolated crates.
    if let Ok(eval_toml) = fs::read_to_string(repo_root.join("archive/eval/candle_eval/Cargo.toml"))
    {
        let mut eval_entries: BTreeSet<String> =
            parse_manifest_bin_paths(&eval_toml, "archive/eval/candle_eval")
                .into_iter()
                .collect();
        if rel_set.contains("archive/eval/candle_eval/src/lib.rs") {
            eval_entries.insert("archive/eval/candle_eval/src/lib.rs".to_string());
        }
        let actual_eval_bins: BTreeSet<String> = tree
            .files
            .iter()
            .filter(|f| {
                if f.rel == "archive/eval/candle_eval/src/lib.rs" {
                    return true;
                }
                if let Some(after) = f.rel.strip_prefix("archive/eval/candle_eval/src/bin/") {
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

        push_fmt_diff(
            &actual_eval_bins,
            &eval_entries,
            &mut violations,
            "Tree parity gate (eval bin): ",
            " exists on disk but is undeclared in archive/eval/candle_eval/Cargo.toml [[bin]]",
            "Tree parity gate (eval bin): ",
            " declared in archive/eval/candle_eval/Cargo.toml does not exist in RepoTree",
        );
        push_fmt_diff(
            &eval_entries,
            &expected_forbid,
            &mut violations,
            "Tree parity gate (eval unsafe): ",
            " is missing from ISOLATED_FORBID_UNSAFE_ENTRIES",
            "Tree parity gate (eval unsafe): ghost entry ",
            " in ISOLATED_FORBID_UNSAFE_ENTRIES",
        );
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
        push_fmt_diff(
            &actual_fuzz,
            &declared_fuzz,
            &mut violations,
            "Tree parity gate (fuzz bin): ",
            " exists on disk but is undeclared in fuzz/Cargo.toml [[bin]]",
            "Tree parity gate (fuzz bin): ",
            " declared in fuzz/Cargo.toml does not exist in RepoTree",
        );
    }

    // 6. Zero ghost entries across static path allowlists and WORKSPACE_CRATES capability lists.
    let mut check_ghosts = |origin: &str, entries: &[&str]| {
        for &entry in entries {
            if !rel_set.contains(entry) {
                violations.push(format!(
                    "Tree parity gate (ghost allowlist): `{entry}` in {origin} does not exist in RepoTree"
                ));
            }
        }
    };
    for spec in WORKSPACE_CRATES {
        for (field, entries) in [
            ("thin_shell_src_files", spec.thin_shell_src_files),
            ("allowed_std_fs_src_files", spec.allowed_std_fs_src_files),
            ("allowed_std_net_src_files", spec.allowed_std_net_src_files),
            (
                "allowed_std_time_src_files",
                spec.allowed_std_time_src_files,
            ),
            (
                "allowed_std_process_src_files",
                spec.allowed_std_process_src_files,
            ),
        ] {
            check_ghosts(&format!("WORKSPACE_CRATES({}).{field}", spec.dir), entries);
        }
    }
    for (list_name, entries) in [
        (
            "ALLOWED_DECLASSIFY_CALL_FILES",
            ALLOWED_DECLASSIFY_CALL_FILES,
        ),
        ("ALLOWED_FFI_UNSAFE_FILES", ALLOWED_FFI_UNSAFE_FILES),
        ("ALLOWED_TEST_UNSAFE_FILES", ALLOWED_TEST_UNSAFE_FILES),
        ("ALLOWED_FUZZ_UNSAFE_FILES", ALLOWED_FUZZ_UNSAFE_FILES),
        (
            "EA01_ALLOWED_STD_OS_SRC_FILES",
            EA01_ALLOWED_STD_OS_SRC_FILES,
        ),
        (
            "EA01_ALLOWED_STD_ENV_SRC_FILES",
            EA01_ALLOWED_STD_ENV_SRC_FILES,
        ),
        ("COPYLEFT_SCAN_EXCLUDED_PATHS", COPYLEFT_SCAN_EXCLUDED_PATHS),
        ("HASH_HEADER_EXTRA_REL_PATHS", HASH_HEADER_EXTRA_REL_PATHS),
        ("PUBLIC_DOC_ROOT_FILES", PUBLIC_DOC_ROOT_FILES),
    ] {
        check_ghosts(list_name, entries);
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

fn check_quoted_yaml_scalar_closed(val_part: &str, quote: u8) -> bool {
    let bytes = val_part.as_bytes();
    let mut i = 1usize;
    let mut closed_at = None;
    while i < bytes.len() {
        let b = bytes[i];
        if quote == b'"' {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                closed_at = Some(i);
                break;
            }
        } else if b == b'\'' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                i += 2;
                continue;
            }
            closed_at = Some(i);
            break;
        }
        i += 1;
    }
    let Some(end_idx) = closed_at else {
        return false;
    };
    let tail = val_part[end_idx + 1..].trim_start();
    tail.is_empty() || tail.starts_with('#')
}

fn check_gh_expr_balance_on_line(
    rel_path: &str,
    lineno: usize,
    line: &str,
    violations: &mut Vec<String>,
) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i + 2 < bytes.len() {
        if &bytes[i..i + 3] == b"${{" {
            let mut j = i + 3;
            let (mut in_single, mut paren_depth, mut closed) = (false, 0i32, false);
            while j < bytes.len() {
                let b = bytes[j];
                if in_single {
                    if b == b'\'' {
                        if j + 1 < bytes.len() && bytes[j + 1] == b'\'' {
                            j += 2;
                            continue;
                        }
                        in_single = false;
                    }
                    j += 1;
                    continue;
                }
                if j + 2 < bytes.len() && &bytes[j..j + 3] == b"${{" {
                    violations.push(format!(
                        "YAML syntax gate: {rel_path}:{lineno}: nested or unclosed `${{{{` \
                         expression delimiter"
                    ));
                    break;
                }
                if j + 1 < bytes.len() && &bytes[j..j + 2] == b"}}" {
                    if paren_depth != 0 {
                        violations.push(format!(
                            "YAML syntax gate: {rel_path}:{lineno}: unbalanced parentheses inside \
                             `${{{{ ... }}}}` expression"
                        ));
                    }
                    closed = true;
                    i = j + 2;
                    break;
                }
                match b {
                    b'\'' => in_single = true,
                    b'(' => paren_depth += 1,
                    b')' => {
                        paren_depth -= 1;
                        if paren_depth < 0 {
                            violations.push(format!(
                                "YAML syntax gate: {rel_path}:{lineno}: unexpected `)` inside \
                                 `${{{{ ... }}}}` expression"
                            ));
                            paren_depth = 0;
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            if !closed {
                violations.push(format!(
                    "YAML syntax gate: {rel_path}:{lineno}: unclosed `${{{{` expression (missing \
                     `}}}}`)"
                ));
                break;
            }
            continue;
        }
        i += 1;
    }
}

/// Zero-dependency structural YAML syntax trap guard for `.github/workflows/*.{yml,yaml}` and
/// `.github/dependabot.yml`. Catches lethal YAML syntax errors before pushing to GitHub Actions:
/// - tab characters in indentation,
/// - unclosed single/double quotes on quoted scalars,
/// - unquoted leading `!` (parsed as a YAML tag, e.g., `if: !cancelled()`),
/// - unquoted `: ` or trailing `:` inside a plain scalar mapping value (`mapping values are not
///   allowed here`), and
/// - unclosed `${{` or unbalanced parentheses inside `${{ ... }}` expressions.
pub fn audit_yaml_syntax_traps(rel_path: &str, yaml: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let mut block_scalar_indent: Option<usize> = None;

    for (idx, raw_line) in yaml.lines().enumerate() {
        let lineno = idx + 1;
        if let Some(parent_indent) = block_scalar_indent {
            if raw_line.trim().is_empty() {
                continue;
            }
            let indent = raw_line.bytes().take_while(|&b| b == b' ').count();
            if indent > parent_indent {
                if raw_line.contains("${{") {
                    check_gh_expr_balance_on_line(rel_path, lineno, raw_line, &mut violations);
                }
                continue;
            }
            block_scalar_indent = None;
        }

        let leading_ws = raw_line
            .bytes()
            .take_while(|&b| b == b' ' || b == b'\t')
            .count();
        if raw_line.as_bytes()[..leading_ws].contains(&b'\t') {
            violations.push(format!(
                "YAML syntax gate: {rel_path}:{lineno}: tab character in indentation is invalid \
                 in YAML"
            ));
        }

        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let active_line = strip_yaml_inline_comment(trimmed);
        if active_line.contains("${{") {
            check_gh_expr_balance_on_line(rel_path, lineno, active_line, &mut violations);
        }

        let content = trimmed
            .strip_prefix("- ")
            .map(str::trim_start)
            .unwrap_or(trimmed);

        if let Some((_key, val_part)) = split_yaml_mapping_entry(content) {
            if val_part.is_empty() || val_part.starts_with('#') {
                continue;
            }
            if is_yaml_block_scalar_header(val_part) {
                block_scalar_indent = Some(leading_ws);
                continue;
            }
            let first = val_part.as_bytes()[0];
            if first == b'"' || first == b'\'' {
                if !check_quoted_yaml_scalar_closed(val_part, first) {
                    violations.push(format!(
                        "YAML syntax gate: {rel_path}:{lineno}: unclosed quoted scalar value"
                    ));
                }
                continue;
            }
            if first == b'[' || first == b'{' {
                continue;
            }
            let plain = strip_yaml_inline_comment(val_part);
            if plain.starts_with('!') {
                violations.push(format!(
                    "YAML syntax gate: {rel_path}:{lineno}: unquoted leading `!` is parsed as a \
                     YAML tag (wrap in `${{{{ ... }}}}` or quotes)"
                ));
            }
            if plain.contains(": ") || plain.contains(":\t") || plain.ends_with(':') {
                violations.push(format!(
                    "YAML syntax gate: {rel_path}:{lineno}: unquoted `: ` or trailing `:` inside \
                     plain scalar value is invalid YAML"
                ));
            }
        } else if let Some(&first) = content.as_bytes().first()
            && (first == b'"' || first == b'\'')
            && !check_quoted_yaml_scalar_closed(content, first)
        {
            violations.push(format!(
                "YAML syntax gate: {rel_path}:{lineno}: unclosed quoted sequence item"
            ));
        }
    }

    violations
}

fn expr_excludes_windows(if_expr: &str) -> bool {
    gh_expr_guarantees(if_expr, |norm| {
        matches!(
            norm,
            "runner.os=='linux'"
                | "runner.os=='macos'"
                | "runner.os!='windows'"
                | "matrix.os=='ubuntu-latest'"
                | "matrix.os=='macos-latest'"
                | "matrix.os!='windows-latest'"
        )
    })
}

fn expr_requires_schedule_only(if_expr: &str) -> bool {
    gh_expr_guarantees(if_expr, |norm| norm == "github.event_name=='schedule'")
}

/// Audits GitHub Actions workflow jobs and steps for structural misconfigurations:
/// - duplicate step `name:` values within the same job,
/// - Windows-reachable `run:` steps inheriting `defaults.run.shell: bash` without `shell: pwsh`
///   (or `cmd`) or a Windows-excluding `if:` guard (preventing Git Bash `/usr/bin/link.exe` from
///   shadowing MSVC `link.exe`), and
/// - schedule-only step labels (e.g., `(weekly stable)` / `(schedule)`) inside non-schedule jobs
///   lacking a `github.event_name == 'schedule'` guard.
pub fn audit_workflow_step_hygiene(workflow_rel: &str, yaml: &str) -> Vec<String> {
    let wf = parse_workflow_yaml(yaml);
    let mut violations = Vec::new();
    for job in &wf.jobs {
        let effective_shell = job
            .job_default_shell
            .as_deref()
            .or(wf.default_shell.as_deref());
        let windows_reachable =
            job.runs_on_has_windows || (job.runs_on_uses_matrix && job.matrix_has_windows);
        let job_is_schedule = job
            .if_expr
            .as_deref()
            .is_some_and(expr_requires_schedule_only);
        let mut seen_names: BTreeMap<&str, usize> = BTreeMap::new();

        for (idx, step) in job.steps.iter().enumerate() {
            let label = step
                .name
                .as_deref()
                .map(|n| format!("`{n}`"))
                .unwrap_or_else(|| format!("#{}", idx + 1));

            if let Some(name) = step.name.as_deref() {
                if let Some(&first_line) = seen_names.get(name) {
                    violations.push(format!(
                        "CI workflow gate ({workflow_rel}:{}): job `{}` has duplicate step name \
                         `{name}` (first defined at line {first_line})",
                        step.line, job.id
                    ));
                } else {
                    seen_names.insert(name, step.line);
                }
                let lower = name.to_ascii_lowercase();
                if (lower.contains("(weekly") || lower.contains("(schedule)"))
                    && !job_is_schedule
                    && !step
                        .if_expr
                        .as_deref()
                        .is_some_and(expr_requires_schedule_only)
                {
                    violations.push(format!(
                        "CI workflow gate ({workflow_rel}:{}): job `{}` step `{name}` carries a \
                         schedule-only label without a `github.event_name == 'schedule'` guard",
                        step.line, job.id
                    ));
                }
            }

            if windows_reachable && effective_shell == Some("bash") && step.has_run {
                let excludes_win = step.if_expr.as_deref().is_some_and(expr_excludes_windows);
                let safe_win_shell = step
                    .shell
                    .as_deref()
                    .is_some_and(|s| matches!(s, "pwsh" | "cmd"));
                if !excludes_win && !safe_win_shell {
                    violations.push(format!(
                        "CI workflow gate ({workflow_rel}:{}): job `{}` step {label} is \
                         Windows-reachable under `defaults.run.shell: bash` and must set \
                         `shell: pwsh` (or `cmd`) or exclude Windows in `if:`",
                        step.line, job.id
                    ));
                }
            }
        }
    }
    violations
}

/// Audits a single GitHub Actions workflow YAML file for:
/// - YAML syntax traps ([`audit_yaml_syntax_traps`]),
/// - job/step hygiene and Windows `shell: pwsh`/`cmd` safety ([`audit_workflow_step_hygiene`]),
/// - 40-char lowercase hex SHA pinning on every non-local `uses:`,
/// - `persist-credentials: false` on every `actions/checkout@` step (scanning until the next step
///   boundary rather than a fixed line window, with zero exceptions), and
/// - explicit `permissions:` declaration.
pub fn audit_workflow_security_yaml(workflow_rel: &str, yaml: &str) -> Vec<String> {
    let mut violations = audit_yaml_syntax_traps(workflow_rel, yaml);
    violations.extend(audit_workflow_step_hygiene(workflow_rel, yaml));
    let lines: Vec<&str> = yaml.lines().collect();
    let mut saw_permissions = false;

    for (idx, raw_line) in lines.iter().enumerate() {
        let stripped = strip_hash_comments(raw_line);
        let trimmed = stripped.trim();
        if trimmed.starts_with("permissions:") {
            saw_permissions = true;
        }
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
                "CI pinning gate: {workflow_rel}:{lineno}: unpinned action `{target}`"
            ));
            continue;
        };
        let valid_sha = sha.len() == 40
            && sha
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        if !valid_sha {
            violations.push(format!(
                "CI pinning gate: {workflow_rel}:{lineno}: action `{target}` is not pinned \
                 to a 40-char lowercase hex SHA"
            ));
        }

        if target.starts_with("actions/checkout@") {
            let uses_indent = raw_line.len() - raw_line.trim_start().len();
            let mut has_persist_false = false;
            for next_line in lines.iter().skip(idx + 1) {
                let nt = strip_hash_comments(next_line);
                let ntrim = nt.trim();
                if ntrim.is_empty() {
                    continue;
                }
                let next_indent = next_line.len() - next_line.trim_start().len();
                if ntrim.starts_with("- ") && next_indent <= uses_indent {
                    break;
                }
                if next_indent < uses_indent {
                    break;
                }
                if ntrim == "persist-credentials: false" {
                    has_persist_false = true;
                    break;
                }
            }
            if !has_persist_false {
                violations.push(format!(
                    "CI security gate: {workflow_rel}:{lineno}: `actions/checkout` must \
                     set `persist-credentials: false`"
                ));
            }
        }
    }

    if !saw_permissions {
        violations.push(format!(
            "CI security gate: {workflow_rel}: missing explicit `permissions:` block"
        ));
    }
    violations
}

/// Audits `.github/workflows/ci.yml` for SHA pinning, `persist-credentials: false`,
/// `permissions:`, step hygiene, and **bidirectional** `no_std` / `wasm32` crate list parity with
/// [`WORKSPACE_CRATES`].
pub fn audit_ci_yaml_pins_and_matrix(ci_yaml: &str) -> Vec<String> {
    let mut violations = audit_workflow_security_yaml(CI_WORKFLOW_REL_PATH, ci_yaml);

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
    for job_name in ["rust-check-matrix", "macos-unified-check"] {
        if let Some(rust_block) = jobs.get(job_name) {
            let active = strip_hash_comments(rust_block);
            for pkg in &expected_no_std {
                let needle = format!("cargo rustc --locked -p {pkg} --no-default-features");
                if !active.contains(&needle) {
                    violations.push(format!(
                        "CI parity gate: `{job_name}` missing `#![no_std]` check `{needle}`"
                    ));
                }
            }
            let actual_no_std = extract_ci_flag_pkgs(&active, "cargo rustc --locked -p ");
            for ghost in actual_no_std.difference(&expected_no_std) {
                violations.push(format!(
                    "CI parity gate: `{job_name}` has ghost `#![no_std]` crate `{ghost}` not \
                     marked `no_std` in WORKSPACE_CRATES"
                ));
            }
            let actual_wasm = extract_ci_flag_pkgs(&active, "--target wasm32-unknown-unknown -p ");
            push_fmt_diff(
                &actual_wasm,
                &expected_wasm,
                &mut violations,
                &format!("CI parity gate: `{job_name}` has ghost `wasm32` crate "),
                " not marked `wasm_compatible` in WORKSPACE_CRATES",
                &format!("CI parity gate: `{job_name}` missing `wasm32` check for "),
                "",
            );
            for spec in WORKSPACE_CRATES
                .iter()
                .filter(|c| c.wasm_compatible && c.wasm_no_default_features)
            {
                let needle = format!(
                    "--target wasm32-unknown-unknown -p {} --no-default-features",
                    spec.pkg_name
                );
                if !active.contains(&needle) {
                    violations.push(format!(
                        "CI parity gate: `{job_name}` missing minimal `wasm32` check `{needle}`"
                    ));
                }
            }
        }
    }

    if let Some(weekly_block) = jobs.get("weekly-stable-rust-check") {
        let active = strip_hash_comments(weekly_block);
        let actual_wasm = extract_ci_flag_pkgs(&active, "--target wasm32-unknown-unknown -p ");
        push_fmt_diff(
            &actual_wasm,
            &expected_wasm,
            &mut violations,
            "CI parity gate: `weekly-stable-rust-check` has ghost `wasm32` crate ",
            " not marked `wasm_compatible` in WORKSPACE_CRATES",
            "CI parity gate: `weekly-stable-rust-check` missing `wasm32` check for ",
            "",
        );
    }

    if let Some(msrv_block) = jobs.get("msrv-check") {
        let actual_msrv =
            extract_ci_flag_pkgs(&strip_hash_comments(msrv_block), "cargo rustc --locked -p ");
        push_fmt_diff(
            &actual_msrv,
            &expected_no_std,
            &mut violations,
            "CI parity gate: `msrv-check` has ghost `#![no_std]` crate ",
            "",
            "CI parity gate: `msrv-check` missing `#![no_std]` check for ",
            "",
        );
    }

    if let Some(lic_block) = jobs.get("license-ip-gate") {
        let active = strip_hash_comments(lic_block);
        if active.contains("github.event_name != 'schedule'") {
            violations.push(
                "CI parity gate: `license-ip-gate` must NOT skip `schedule` events (weekly \
                 cargo-deny advisory audit must run)"
                    .to_string(),
            );
        }
    }

    violations.extend(audit_ci_yaml_isolated_workspaces(ci_yaml, SUB_MANIFESTS));
    violations
}

/// Verifies every internal `liminika-*` path dependency version in a Cargo manifest matches the
/// canonical root `[workspace.package].version` (replaces inline CI Python version parity checks).
pub fn audit_internal_dep_versions(
    manifest_rel: &str,
    text: &str,
    expected_ver: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    for (lineno, dep_name, line_text) in parse_manifest_deps(text) {
        if !dep_name.starts_with("liminika-") {
            continue;
        }
        if !line_text.contains("path") {
            continue;
        }
        let Some(ver_idx) = line_text.find("version") else {
            violations.push(format!(
                "Metadata parity gate ({manifest_rel}:{lineno}): internal path dep `{dep_name}` \
                 is missing explicit `version = \"{expected_ver}\"`"
            ));
            continue;
        };
        let tail = &line_text[ver_idx..];
        let quoted = tail.split('"').nth(1).unwrap_or("");
        if quoted != expected_ver {
            violations.push(format!(
                "Metadata parity gate ({manifest_rel}:{lineno}): internal path dep `{dep_name}` \
                 has version `{quoted}`, expected `{expected_ver}`"
            ));
        }
    }
    violations
}

/// Verifies `[features].default` in `manifest_rel` never enables any feature listed in
/// [`FORBIDDEN_DEFAULT_FEATURES`] (either directly or via `crate/feature` forwarding).
pub fn audit_forbidden_default_features(manifest_rel: &str, text: &str) -> Vec<String> {
    let mut violations = Vec::new();
    let defaults = parse_toml_string_array(text, "features", "default");
    for entry in defaults {
        let leaf = entry.rsplit('/').next().unwrap_or(entry.as_str()).trim();
        if FORBIDDEN_DEFAULT_FEATURES.contains(&leaf) {
            violations.push(format!(
                "Default-feature gate ({manifest_rel}): forbidden feature `{entry}` must never \
                 appear in `[features].default`"
            ));
        }
    }
    violations
}

/// Checks multi-workspace `Cargo.toml` metadata parity (version, internal path-dep versions,
/// edition, MSRV, license, resolver) and audits ALL `.github/workflows/*.{yml,yaml}` files for
/// SHA pinning, `persist-credentials: false`, `permissions:`, and CI matrix parity.
pub fn check_workspace_metadata_and_ci_parity(repo_root: &Path, tree: &RepoTree) -> Vec<String> {
    let mut violations = Vec::new();
    let root_ver = read_workspace_version(repo_root);
    let root_toml_path = repo_root.join("Cargo.toml");
    if let Ok(root_toml) = fs::read_to_string(&root_toml_path) {
        check_toml_kv_checks(
            "Cargo.toml",
            &root_toml,
            &[
                ("workspace", "resolver", REQUIRED_WORKSPACE_RESOLVER),
                ("workspace.package", "edition", REQUIRED_WORKSPACE_EDITION),
                ("workspace.package", "rust-version", REQUIRED_WORKSPACE_MSRV),
                ("workspace.package", "license", REQUIRED_WORKSPACE_LICENSE),
            ],
            &mut violations,
        );
    } else {
        violations.push("Metadata parity gate: missing root Cargo.toml".to_string());
    }

    for spec in WORKSPACE_CRATES {
        let rel = format!("{}/Cargo.toml", spec.dir);
        if let Ok(text) = fs::read_to_string(repo_root.join(&rel)) {
            violations.extend(audit_internal_dep_versions(&rel, &text, &root_ver));
            violations.extend(audit_forbidden_default_features(&rel, &text));
        }
    }

    for &manifest_rel in ISOLATED_MANIFEST_PATHS {
        let Ok(text) = fs::read_to_string(repo_root.join(manifest_rel)) else {
            violations.push(format!("Metadata parity gate: missing `{manifest_rel}`"));
            continue;
        };
        check_toml_kv_checks(
            manifest_rel,
            &text,
            &[
                ("package", "version", root_ver.as_str()),
                ("package", "edition", REQUIRED_WORKSPACE_EDITION),
                ("package", "rust-version", REQUIRED_WORKSPACE_MSRV),
                ("package", "license", REQUIRED_WORKSPACE_LICENSE),
                ("workspace", "resolver", REQUIRED_WORKSPACE_RESOLVER),
            ],
            &mut violations,
        );
        violations.extend(audit_internal_dep_versions(manifest_rel, &text, &root_ver));
        violations.extend(audit_forbidden_default_features(manifest_rel, &text));
    }

    let mut saw_ci = false;
    let mut saw_dependabot = false;
    for file in &tree.files {
        let rel = file.rel.as_str();
        if rel == ".github/dependabot.yml" {
            saw_dependabot = true;
            match fs::read_to_string(repo_root.join(rel)) {
                Ok(yaml) => violations.extend(audit_yaml_syntax_traps(rel, &yaml)),
                Err(_) => violations.push(format!("CI parity gate: failed to read `{rel}`")),
            }
            continue;
        }
        if !rel.starts_with(".github/workflows/")
            || !(rel.ends_with(".yml") || rel.ends_with(".yaml"))
        {
            continue;
        }
        let Ok(yaml) = fs::read_to_string(repo_root.join(rel)) else {
            violations.push(format!("CI parity gate: failed to read `{rel}`"));
            continue;
        };
        if rel == CI_WORKFLOW_REL_PATH {
            saw_ci = true;
            violations.extend(audit_ci_yaml_pins_and_matrix(&yaml));
        } else {
            violations.extend(audit_workflow_security_yaml(rel, &yaml));
        }
    }
    if !saw_ci {
        violations.push(format!("CI parity gate: missing `{CI_WORKFLOW_REL_PATH}`"));
    }
    if !saw_dependabot {
        violations.push("CI parity gate: missing `.github/dependabot.yml`".to_string());
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scanner::RepoFile;

    fn rf(rel: impl Into<String>, size_bytes: u64) -> RepoFile {
        RepoFile {
            rel: rel.into(),
            size_bytes,
        }
    }

    fn assert_hits_contain(hits: &[String], needles: &[&str]) {
        for &needle in needles {
            assert!(
                hits.iter().any(|v| v.contains(needle)),
                "expected hit containing `{needle}`, got: {hits:?}"
            );
        }
    }

    fn test_root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root")
    }

    fn make_synthetic_clean_tree() -> RepoTree {
        let files: Vec<RepoFile> = ALLOWED_REPO_ROOT_ENTRIES
            .iter()
            .map(|&entry| {
                let is_dir = matches!(entry, ".cargo" | ".github")
                    || (!entry.contains('.') && !entry.starts_with("LICENSE"));
                rf(
                    if is_dir {
                        format!("{entry}/ok.rs")
                    } else {
                        entry.to_string()
                    },
                    128,
                )
            })
            .collect();
        let total_bytes = files.iter().map(|f| f.size_bytes).sum();
        RepoTree::from_parts(files, total_bytes, false)
    }

    #[test]
    fn positive_and_negative_controls_for_tree_size_ext_git_and_root_audits() {
        let clean = make_synthetic_clean_tree();
        let clean_hits = audit_repo_tree_safety_and_roots(&clean);
        assert!(
            clean_hits.is_empty(),
            "unexpected clean tree hits: {clean_hits:?}"
        );

        let mut bad = clean.clone();
        bad.files.retain(|f| !f.rel.starts_with("archive/"));
        bad.files.extend([
            rf(".git/HEAD", 23),
            rf("substrate/abstraction/core/secret.key", 64),
            rf("substrate/abstraction/core/state.lmnkl.corrupt", 64),
            rf("substrate/abstraction/core/weird.xyz", 64),
            rf(
                "substrate/abstraction/core/huge.rs",
                MAX_REPO_SINGLE_FILE_BYTES + 1,
            ),
            rf("stray_dir/foo.rs", 32),
        ]);
        if let Some(agents) = bad.files.iter_mut().find(|f| f.rel == "AGENTS.md") {
            agents.size_bytes = MAX_AGENTS_MD_BYTES + 1;
        }
        bad.total_bytes = MAX_REPO_TREE_TOTAL_BYTES + 1;

        assert_hits_contain(
            &audit_repo_tree_safety_and_roots(&bad),
            &[
                "total size",
                "file size",
                "AGENTS.md ceiling",
                "`.git` path leaked",
                "`.key`",
                "`.lmnkl`",
                "unknown ext/name",
                "unclassified root",
                "ghost root",
            ],
        );
    }

    #[test]
    fn offline_gitignore_fallback_matches_git_ls_files_exactly_and_excludes_dot_git() {
        let root = test_root();
        let fallback = RepoTree::scan_fallback(root);
        assert!(
            !fallback
                .files
                .iter()
                .any(|f| f.rel == ".git" || f.rel.starts_with(".git/"))
        );
        if root.join(".git").exists()
            && let Ok(git_tree) = RepoTree::scan_git(root)
        {
            let (git_set, fb_set) = (git_tree.rel_set(), fallback.rel_set());
            assert_eq!(git_set, fb_set, "git vs fallback tree mismatch");
        }
    }

    #[test]
    fn positive_and_negative_controls_for_bidirectional_ci_and_unclassified_manifest() {
        let bad_ci = concat!(
            "jobs:\n",
            "  license-ip-gate:\n",
            "    if: ${{ github.event_name != 'schedule' }}\n",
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
                .any(|v| v.contains("license-ip-gate") && v.contains("schedule"))
        );
        assert_hits_contain(
            &ci_hits,
            &[
                "40-char lowercase hex SHA",
                "persist-credentials: false",
                "missing `wasm32`",
                "ghost `wasm32`",
                "ghost `#![no_std]`",
            ],
        );

        let root = test_root();
        let live_ci =
            fs::read_to_string(root.join(CI_WORKFLOW_REL_PATH)).expect("read live ci.yml");
        assert!(
            audit_ci_yaml_pins_and_matrix(&live_ci).is_empty(),
            "live ci.yml must pass weekly-stable-rust-check wasm32 parity"
        );
        let llm_wasm_line = "          cargo rustc --locked --target wasm32-unknown-unknown \
            -p liminika-llm --lib --crate-type rlib -- -D warnings\n";
        let (ci_prefix, weekly_rest) = live_ci
            .split_once("  weekly-stable-rust-check:")
            .expect("weekly-stable-rust-check job must exist");
        let missing_weekly_rest = weekly_rest.replacen(llm_wasm_line, "", 1);
        assert_ne!(
            missing_weekly_rest, weekly_rest,
            "mutation must remove weekly-stable-rust-check liminika-llm wasm32 line"
        );
        let missing_weekly_wasm =
            format!("{ci_prefix}  weekly-stable-rust-check:{missing_weekly_rest}");
        let weekly_hits = audit_ci_yaml_pins_and_matrix(&missing_weekly_wasm);
        assert!(
            weekly_hits.iter().any(|v| {
                v.contains("weekly-stable-rust-check")
                    && v.contains("missing `wasm32`")
                    && v.contains("liminika-llm")
            }),
            "missing weekly-stable-rust-check wasm32 crate must fail closed: {weekly_hits:?}"
        );
        let ghost_line = "          cargo rustc --locked --target wasm32-unknown-unknown \
            -p ghost-weekly-wasm --lib --crate-type rlib -- -D warnings\n";
        let ghost_weekly_rest =
            weekly_rest.replacen(llm_wasm_line, &format!("{llm_wasm_line}{ghost_line}"), 1);
        let ghost_weekly_wasm =
            format!("{ci_prefix}  weekly-stable-rust-check:{ghost_weekly_rest}");
        let ghost_weekly_hits = audit_ci_yaml_pins_and_matrix(&ghost_weekly_wasm);
        assert!(
            ghost_weekly_hits.iter().any(|v| {
                v.contains("weekly-stable-rust-check")
                    && v.contains("ghost `wasm32`")
                    && v.contains("ghost-weekly-wasm")
            }),
            "ghost weekly-stable-rust-check wasm32 crate must fail closed: {ghost_weekly_hits:?}"
        );

        let mut tree = RepoTree::scan(root).expect("scan repo");
        tree.files.extend([
            rf("substrate/rogue/Cargo.toml", 64),
            rf("platform/rogue/Cargo.toml", 64),
            rf("fuzz/Cargo.lock", 64),
            rf("substrate/interpretation/runtime/build.rs", 64),
        ]);
        let parity_hits = check_bidirectional_tree_envelope_parity(root, &tree);
        for (dir, role) in [
            ("substrate/rogue", "core_runtime"),
            ("platform/rogue", "platform_layer"),
        ] {
            assert!(parity_hits.iter().any(|v| {
                v.contains("unclassified manifest")
                    && v.contains(dir)
                    && v.contains("[package.metadata.liminika]")
                    && v.contains(&format!("role = \"{role}\""))
                    && v.contains("unsafe_policy = \"forbid\"")
            }));
        }
        assert!(
            parity_hits
                .iter()
                .any(|v| v.contains("unexpected lockfile") && v.contains("fuzz/Cargo.lock"))
        );
        assert!(parity_hits.iter().any(|v| {
            v.contains("build script Default-Deny")
                && v.contains("substrate/interpretation/runtime/build.rs")
        }));
    }

    #[test]
    fn positive_and_negative_controls_for_subdir_ceiling_and_workflow_security() {
        let mut clean = make_synthetic_clean_tree();
        for sub in ["a", "b", "c", "d"] {
            clean.files.push(rf(format!("platform/{sub}/lib.rs"), 32));
        }
        for sub in ["m1", "m2", "m3", "m4", "m5"] {
            clean
                .files
                .push(rf(format!("adapters/llm/src/{sub}/mod.rs"), 32));
        }
        assert!(
            audit_immediate_subdir_ceiling(&clean).is_empty(),
            "4 subdirs + exempt crate src/ must pass"
        );

        let mut bad = clean;
        bad.files.push(rf("platform/e/lib.rs", 32));
        let hits = audit_immediate_subdir_ceiling(&bad);
        assert!(
            hits.iter()
                .any(|v| v.contains("platform/") && v.contains("subdir ceiling")),
            "expected subdir ceiling violation for 5th platform dir, got: {hits:?}"
        );

        let long_with_ok = concat!(
            "permissions:\n  contents: read\njobs:\n  j:\n    steps:\n",
            "      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683\n",
            "        with:\n",
            "          fetch-depth: 0\n          submodules: false\n          lfs: false\n",
            "          clean: true\n          sparse-checkout-cone-mode: true\n",
            "          set-safe-directory: true\n          persist-credentials: false\n",
        );
        assert!(
            audit_workflow_security_yaml(".github/workflows/demo.yml", long_with_ok).is_empty(),
            "long `with:` block ending in persist-credentials: false must pass"
        );
        let missing_creds = concat!(
            "jobs:\n  j:\n    steps:\n",
            "      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683\n",
            "      - run: echo hi\n",
        );
        assert_hits_contain(
            &audit_workflow_security_yaml(".github/workflows/autofix.yml", missing_creds),
            &["persist-credentials", "permissions:"],
        );
    }

    #[test]
    fn positive_and_negative_controls_for_isolated_workspace_four_way_lockstep() {
        let root = test_root();
        let root_deny = fs::read_to_string(root.join("deny.toml")).expect("read root deny.toml");
        let eval_rel = "archive/eval/candle_eval/deny.toml";
        let eval_deny = fs::read_to_string(root.join(eval_rel)).expect("read eval deny.toml");
        assert!(audit_deny_toml_subset_strictness(&root_deny, &eval_deny, eval_rel).is_empty());

        let relaxed_deny = concat!(
            "[licenses]\nallow = [\"MIT\", \"Apache-2.0\", \"Artistic-2.0\"]\n",
            "confidence-threshold = 0.5\n[bans]\nwildcards = \"warn\"\n",
            "[advisories]\nunmaintained = \"none\"\nyanked = \"allow\"\n",
            "[sources]\nunknown-registry = \"warn\"\nunknown-git = \"warn\"\n",
            "allow-registry = [\"https://evil.example/index\"]\n",
            "allow-git = [\"https://github.com/rogue/repo\"]\n",
        );
        assert_hits_contain(
            &audit_deny_toml_subset_strictness(&root_deny, relaxed_deny, eval_rel),
            &[
                "Artistic-2.0",
                "confidence-threshold",
                "wildcards",
                "unmaintained",
                "yanked",
                "unknown-registry",
                "unknown-git",
                "allow-git",
                "evil.example",
            ],
        );

        let live_ci =
            fs::read_to_string(root.join(CI_WORKFLOW_REL_PATH)).expect("read live ci.yml");
        assert!(audit_ci_yaml_isolated_workspaces(&live_ci, SUB_MANIFESTS).is_empty());
        let stripped_ci = live_ci.replace(
            "cargo test --locked --manifest-path archive/eval/candle_eval/Cargo.toml",
            "# stripped",
        );
        assert!(
            audit_ci_yaml_isolated_workspaces(&stripped_ci, SUB_MANIFESTS)
                .iter()
                .any(|v| v.contains("archive/eval/candle_eval") && v.contains("cargo test"))
        );
    }

    #[test]
    fn positive_and_negative_controls_for_circular_path_membership() {
        let valid_files = [
            "substrate/abstraction/liminal/src/lib.rs",
            "substrate/interpretation/runtime/src/lib.rs",
            "platform/fs/src/lib.rs",
            "apps/liminika/cli/src/main.rs",
            "docs/maps/ARCHITECTURE_MAP.md",
            "xtask/src/main.rs",
        ]
        .into_iter()
        .map(|p| rf(p, 100))
        .collect();
        assert!(
            audit_circular_path_membership(&RepoTree::from_parts(valid_files, 600, true))
                .is_empty()
        );

        let floating = RepoTree::from_parts(
            vec![rf("docs/floating.md", 50), rf("mystery/stray.rs", 50)],
            100,
            true,
        );
        let hits = audit_circular_path_membership(&floating);
        assert_eq!(hits.len(), 2, "expected 2 floating path hits: {hits:?}");
        assert_hits_contain(&hits, &["docs/floating.md", "mystery/stray.rs"]);
    }

    #[test]
    fn positive_and_negative_controls_for_yaml_syntax_traps() {
        let root = test_root();
        for rel in [
            ".github/workflows/ci.yml",
            ".github/workflows/autofix.yml",
            ".github/workflows/main-source-guard.yml",
            ".github/dependabot.yml",
        ] {
            let text = fs::read_to_string(root.join(rel)).expect("read live yaml");
            assert!(
                audit_yaml_syntax_traps(rel, &text).is_empty(),
                "live `{rel}` failed YAML syntax guard"
            );
        }

        let valid_yaml = concat!(
            "name: Don't break valid YAML\npermissions:\n  contents: read\njobs:\n  demo:\n",
            "    if: ${{ !cancelled() && (github.event_name == 'push' || github.event_name == 'schedule') }}\n",
            "    steps:\n      - name: \"Quoted: colon space is legal\"\n        run: |\n",
            "          if ! command -v foo >/dev/null; then\n",
            "            echo \"note: literal block allows colon-space\"\n          fi\n",
            "      - name: Folded scalar ok\n        if: >-\n",
            "          github.event_name == 'pull_request' &&\n",
            "          github.event.label.name == 'autofix'\n        run: echo ok\n",
        );
        assert!(audit_yaml_syntax_traps(".github/workflows/valid.yml", valid_yaml).is_empty());

        let broken_yaml = concat!(
            "jobs:\n\tbad_indent:\n    if: !cancelled()\n    steps:\n",
            "      - name: Run cargo-deny check (Root Workspace: Advisories)\n",
            "      - name: Trailing colon:\n      - name: \"Unclosed double quote\n",
            "      - name: 'Unclosed single quote\n",
            "      - if: ${{ github.ref == 'refs/heads/main'\n        run: echo hi\n",
            "      - if: ${{ (github.ref == 'refs/heads/main' }}\n        run: echo hi\n",
        );
        let bad_hits = audit_yaml_syntax_traps(".github/workflows/broken.yml", broken_yaml);
        assert_hits_contain(
            &bad_hits,
            &[
                "tab character",
                "unquoted leading `!`",
                "unclosed `${{`",
                "unbalanced parentheses",
            ],
        );
        for (needle, expected) in [
            ("unquoted `: ` or trailing `:`", 2),
            ("unclosed quoted scalar", 2),
        ] {
            assert_eq!(
                bad_hits.iter().filter(|v| v.contains(needle)).count(),
                expected
            );
        }
    }

    #[test]
    fn positive_and_negative_controls_for_workflow_step_hygiene_and_windows_shell() {
        let root = test_root();
        for rel in [
            ".github/workflows/ci.yml",
            ".github/workflows/autofix.yml",
            ".github/workflows/main-source-guard.yml",
        ] {
            let text = fs::read_to_string(root.join(rel)).expect("read live workflow");
            let hits = audit_workflow_step_hygiene(rel, &text);
            assert!(
                hits.is_empty(),
                "live `{rel}` failed step hygiene: {hits:?}"
            );
        }

        let valid_wf = concat!(
            "permissions:\n  contents: read\ndefaults:\n  run:\n    shell: bash\njobs:\n",
            "  matrix-ok:\n    strategy:\n      matrix:\n",
            "        os: [ubuntu-latest, windows-latest]\n",
            "    runs-on: ${{ matrix.os }}\n    steps:\n",
            "      - name: Build (Linux)\n        if: runner.os == 'Linux'\n        run: |\n",
            "          echo \"- name: Build (Linux)\"\n",
            "      - name: Build (Windows pwsh)\n        if: runner.os == 'Windows'\n",
            "        shell: pwsh\n        run: echo ok\n",
            "      - name: Build (Windows cmd)\n        if: runner.os == 'Windows'\n",
            "        shell: cmd\n        run: echo ok\n",
            "  win-pwsh-default:\n    runs-on: windows-latest\n",
            "    defaults:\n      run:\n        shell: pwsh\n    steps:\n",
            "      - name: Build (Linux)\n        run: echo ok\n",
            "  weekly-ok:\n    if: ${{ github.event_name == 'schedule' }}\n",
            "    runs-on: ubuntu-latest\n    steps:\n",
            "      - name: Run focused checks (weekly stable)\n        run: echo ok\n",
        );
        assert!(audit_workflow_step_hygiene(".github/workflows/ok.yml", valid_wf).is_empty());

        let broken_wf = concat!(
            "permissions:\n  contents: read\ndefaults:\n  run:\n    shell: bash\njobs:\n",
            "  rust-matrix:\n    strategy:\n      matrix:\n",
            "        os: [ubuntu-latest, windows-latest]\n",
            "    runs-on: ${{ matrix.os }}\n    steps:\n",
            "      - name: Unscoped leak (weekly stable)\n",
            "        run: cargo test --release\n",
            "      - name: OR reaches Windows\n",
            "        if: runner.os == 'Linux' || github.event_name == 'workflow_dispatch'\n",
            "        run: cargo test\n",
            "      - name: Duplicate step\n        if: runner.os == 'Linux'\n",
            "        run: echo 1\n",
            "      - name: Duplicate step\n        if: runner.os == 'Linux'\n",
            "        run: echo 2\n",
            "  win-direct:\n    runs-on: windows-latest\n    steps:\n",
            "      - name: Direct win bash\n        if: runner.os == 'Windows'\n",
            "        run: cargo test\n",
            "  macos-leak:\n    runs-on: macos-latest\n    steps:\n",
            "      - name: Run focused checks (weekly stable)\n",
            "        run: cargo test --release\n",
        );
        let hits = audit_workflow_step_hygiene(".github/workflows/bad.yml", broken_wf);
        assert_hits_contain(
            &hits,
            &[
                "Unscoped leak (weekly stable)",
                "OR reaches Windows",
                "Direct win bash",
                "duplicate step name `Duplicate step`",
                "job `macos-leak` step `Run focused checks (weekly stable)`",
            ],
        );
        assert_eq!(
            hits.iter()
                .filter(|v| v.contains("Windows-reachable"))
                .count(),
            3
        );
        assert_eq!(
            hits.iter()
                .filter(|v| v.contains("schedule-only label"))
                .count(),
            2
        );
    }

    #[test]
    fn positive_and_negative_controls_for_forbidden_default_features() {
        let clean = "[features]\ndefault = []\ndebug-inspector = []\n";
        assert!(
            audit_forbidden_default_features("substrate/interpretation/runtime/Cargo.toml", clean)
                .is_empty()
        );
        for (rel, body) in [
            (
                "substrate/interpretation/runtime/Cargo.toml",
                "[features]\ndefault = [\"debug-inspector\"]\ndebug-inspector = []\n",
            ),
            (
                "apps/liminika/cli/Cargo.toml",
                "[features]\ndefault = [\n    \"liminika-runtime/debug-inspector\",\n]\n",
            ),
        ] {
            let hits = audit_forbidden_default_features(rel, body);
            assert!(
                hits.iter()
                    .any(|v| v.contains("Default-feature gate") && v.contains("debug-inspector")),
                "expected default-feature violation for `{rel}`, got: {hits:?}"
            );
        }
    }
}
