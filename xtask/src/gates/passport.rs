// name: xtask/src/gates/passport.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Hybrid directory x `[package.metadata.liminika]` passport verification, three-layer
//! unidirectional liability separation (`substrate/ <- adapters/ <- platform/ <- apps/`), and single-crate
//! targeted verification (`--check-crate <crate_name>`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::envelope::{
    CrateRole, CrateSpec, EnvelopeProfile, UnsafePolicy, VocabPolicy, WORKSPACE_CRATES,
};
use crate::gates::axioms::check_single_crate_envelope_axioms;
use crate::gates::dag::{
    check_single_crate_capabilities_and_roles, check_single_crate_dag,
    check_single_crate_lockfile_policy, check_single_crate_relative_topology,
};
use crate::gates::integrity_audit::check_single_crate_integrity;
use crate::gates::purity::{
    check_single_crate_active_sources, check_single_crate_attributes_and_ledgers,
};
use crate::gates::tree_audit::passport_template_for_dir;
use crate::gates::unsafe_constitution::check_single_crate_unsafe_constitution;
use crate::scanner::{RepoTree, TomlValue, parse_manifest_deps, parse_toml_table_kv};

/// Canonical TOML table path read from every workspace crate `Cargo.toml`.
pub const PASSPORT_TABLE_SECTION: &str = "package.metadata.liminika";

/// Permitted keys inside `[package.metadata.liminika]` (unknown keys fail closed).
const ALLOWED_PASSPORT_KEYS: &[&str] = &["role", "envelope_profile", "unsafe_policy"];

/// Parsed, validated `[package.metadata.liminika]` passport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedPassport {
    /// Declared crate role (`core_runtime`, `portable_adapter`, `workload_adapter`,
    /// `platform_layer`, `app_shell`, or `tooling`).
    pub role: CrateRole,
    /// Declared conformance profile.
    pub envelope_profile: EnvelopeProfile,
    /// Declared `unsafe` code policy (`forbid` by default, `audited_ffi` opt-in only).
    pub unsafe_policy: UnsafePolicy,
}

/// Summary produced by [`check_single_crate`] for `cargo xtask --check-crate <crate>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SingleCrateReport {
    /// Cargo package name of the inspected crate.
    pub pkg_name: &'static str,
    /// Repository-relative directory of the inspected crate.
    pub dir: &'static str,
    /// Expected role from `WORKSPACE_CRATES`.
    pub role: CrateRole,
    /// Expected profile from `WORKSPACE_CRATES`.
    pub envelope_profile: EnvelopeProfile,
    /// Collected violations (empty means PASS).
    pub violations: Vec<String>,
}

fn dir_matches_role(crate_dir: &str, role: CrateRole) -> bool {
    match role {
        CrateRole::CoreRuntime => {
            crate_dir.starts_with("substrate/") && crate_dir.len() > "substrate/".len()
        }
        CrateRole::PortableAdapter | CrateRole::WorkloadAdapter => {
            crate_dir.starts_with("adapters/") && crate_dir.len() > "adapters/".len()
        }
        CrateRole::PlatformLayer => {
            crate_dir.starts_with("platform/") && crate_dir.len() > "platform/".len()
        }
        CrateRole::AppShell => crate_dir.starts_with("apps/") && crate_dir.len() > "apps/".len(),
        CrateRole::Tooling => crate_dir == "xtask",
    }
}

fn check_profile_contract_against_spec(
    rel_manifest: &str,
    passport: ParsedPassport,
    spec: &CrateSpec,
) -> Vec<String> {
    let mut violations = Vec::new();
    if passport.role != spec.role {
        violations.push(format!(
            "Passport gate ({rel_manifest}): role `{}` disagrees with WORKSPACE_CRATES `{}`",
            passport.role.as_str(),
            spec.role.as_str()
        ));
    }
    if passport.envelope_profile != spec.envelope_profile {
        violations.push(format!(
            "Passport gate ({rel_manifest}): envelope_profile `{}` disagrees with WORKSPACE_CRATES \
             `{}`",
            passport.envelope_profile.as_str(),
            spec.envelope_profile.as_str()
        ));
    }
    if passport.unsafe_policy != spec.unsafe_policy {
        violations.push(format!(
            "Passport gate ({rel_manifest}): unsafe_policy `{}` disagrees with WORKSPACE_CRATES \
             `{}`",
            passport.unsafe_policy.as_str(),
            spec.unsafe_policy.as_str()
        ));
    }
    if passport.role.tier() != spec.tier {
        violations.push(format!(
            "Passport gate ({rel_manifest}): role `{}` tier disagrees with WORKSPACE_CRATES tier",
            passport.role.as_str()
        ));
    }

    match passport.envelope_profile {
        EnvelopeProfile::CoreNoStd => {
            if !spec.no_std
                || !spec.zero_float
                || !spec.zero_external_deps_transitive
                || !spec.wasm_compatible
            {
                violations.push(format!(
                    "Passport gate ({rel_manifest}): `core_no_std` requires no_std, zero_float, \
                     zero_external_deps_transitive, and wasm_compatible"
                ));
            }
        }
        EnvelopeProfile::CoreStdPure => {
            if spec.no_std
                || !spec.zero_fs
                || !spec.zero_external_deps_transitive
                || !spec.wasm_compatible
            {
                violations.push(format!(
                    "Passport gate ({rel_manifest}): `core_std_pure` requires std, zero_fs, \
                     zero_external_deps_transitive, and wasm_compatible"
                ));
            }
        }
        EnvelopeProfile::CoreFfiAudited => {
            if !spec.zero_float
                || !spec.zero_external_deps_transitive
                || spec.unsafe_policy != UnsafePolicy::AuditedFfi
            {
                violations.push(format!(
                    "Passport gate ({rel_manifest}): `core_ffi_audited` requires zero_float, \
                     zero_external_deps_transitive, and audited_ffi"
                ));
            }
        }
        EnvelopeProfile::PortableAdapter => {
            if !spec.zero_fs
                || !spec.zero_external_deps_transitive
                || !spec.wasm_compatible
                || spec.vocab_policy != VocabPolicy::CoreDomainAgnostic
            {
                violations.push(format!(
                    "Passport gate ({rel_manifest}): `portable_adapter` requires zero_fs, \
                     zero_external_deps_transitive, wasm_compatible, and CoreDomainAgnostic vocab"
                ));
            }
        }
        EnvelopeProfile::WorkloadAdapter => {
            if !spec.allowed_external_deps.is_empty()
                || !spec.zero_fs
                || !spec.wasm_compatible
                || spec.unsafe_policy != UnsafePolicy::Forbid
            {
                violations.push(format!(
                    "Passport gate ({rel_manifest}): `workload_adapter` requires 0 external deps, \
                     zero_fs, wasm_compatible, and unsafe_policy = `forbid`"
                ));
            }
        }
        EnvelopeProfile::PlatformLayer => {
            if spec.unsafe_policy != UnsafePolicy::Forbid {
                violations.push(format!(
                    "Passport gate ({rel_manifest}): `platform_layer` requires unsafe_policy = \
                     `forbid`"
                ));
            }
        }
        EnvelopeProfile::AppCli => {
            if !spec.has_bin || spec.unsafe_policy != UnsafePolicy::Forbid {
                violations.push(format!(
                    "Passport gate ({rel_manifest}): `app_cli` requires a binary target and \
                     unsafe_policy = `forbid`"
                ));
            }
        }
        EnvelopeProfile::AppShell => {
            if spec.unsafe_policy != UnsafePolicy::Forbid {
                violations.push(format!(
                    "Passport gate ({rel_manifest}): `app_shell` requires unsafe_policy = \
                     `forbid`"
                ));
            }
        }
        EnvelopeProfile::VerificationEnvelope => {
            if !spec.allowed_internal_deps.is_empty() || !spec.zero_external_deps_transitive {
                violations.push(format!(
                    "Passport gate ({rel_manifest}): `verification_envelope` requires 0 internal \
                     and 0 external deps"
                ));
            }
        }
    }
    violations
}

/// Parses and validates `[package.metadata.liminika]` inside a single `Cargo.toml` text,
/// enforcing fail-closed key/value validation, bidirectional directory <-> role alignment, and
/// optional 1:1 parity against a [`CrateSpec`].
pub fn validate_crate_passport_manifest(
    manifest_text: &str,
    crate_dir: &str,
    spec: Option<&CrateSpec>,
) -> (Option<ParsedPassport>, Vec<String>) {
    let rel_manifest = format!("{crate_dir}/Cargo.toml");
    let table = match parse_toml_table_kv(manifest_text, PASSPORT_TABLE_SECTION) {
        Ok(Some(tbl)) => tbl,
        Ok(None) => {
            let tpl = passport_template_for_dir(crate_dir);
            return (
                None,
                vec![format!(
                    "Passport gate ({rel_manifest}): missing required `[{PASSPORT_TABLE_SECTION}]` \
                     section (unclassified crate fails closed). {tpl}"
                )],
            );
        }
        Err(err) => {
            return (
                None,
                vec![format!(
                    "Passport gate ({rel_manifest}): malformed `[{PASSPORT_TABLE_SECTION}]`: {err}"
                )],
            );
        }
    };

    let mut violations = Vec::new();
    for key in table.keys() {
        if !ALLOWED_PASSPORT_KEYS.contains(&key.as_str()) {
            violations.push(format!(
                "Passport gate ({rel_manifest}): unknown key `{key}` in `[{PASSPORT_TABLE_SECTION}]`"
            ));
        }
    }

    let role = match table.get("role").and_then(TomlValue::as_str) {
        Some(raw) => match CrateRole::parse(raw) {
            Some(parsed) => Some(parsed),
            None => {
                violations.push(format!(
                    "Passport gate ({rel_manifest}): unknown role `{raw}`"
                ));
                None
            }
        },
        None => {
            violations.push(format!(
                "Passport gate ({rel_manifest}): missing string key `role`"
            ));
            None
        }
    };

    let envelope_profile = match table.get("envelope_profile").and_then(TomlValue::as_str) {
        Some(raw) => match EnvelopeProfile::parse(raw) {
            Some(parsed) => Some(parsed),
            None => {
                violations.push(format!(
                    "Passport gate ({rel_manifest}): unknown envelope_profile `{raw}`"
                ));
                None
            }
        },
        None => {
            violations.push(format!(
                "Passport gate ({rel_manifest}): missing string key `envelope_profile`"
            ));
            None
        }
    };

    let unsafe_policy = match table.get("unsafe_policy").and_then(TomlValue::as_str) {
        Some(raw) => match UnsafePolicy::parse(raw) {
            Some(parsed) => Some(parsed),
            None => {
                violations.push(format!(
                    "Passport gate ({rel_manifest}): unknown unsafe_policy `{raw}` \
                     (expected `forbid` or `audited_ffi`)"
                ));
                None
            }
        },
        None => {
            violations.push(format!(
                "Passport gate ({rel_manifest}): missing string key `unsafe_policy`"
            ));
            None
        }
    };

    let (Some(role), Some(envelope_profile), Some(unsafe_policy)) =
        (role, envelope_profile, unsafe_policy)
    else {
        return (None, violations);
    };

    if !dir_matches_role(crate_dir, role) {
        violations.push(format!(
            "Passport gate ({rel_manifest}): directory `{crate_dir}` mismatches declared role \
             `{}` (substrate/* <-> core_runtime, adapters/* <-> portable_adapter|workload_adapter, \
             platform/* <-> platform_layer, apps/* <-> app_shell, xtask <-> tooling)",
            role.as_str()
        ));
    }

    if envelope_profile.expected_role() != role {
        violations.push(format!(
            "Passport gate ({rel_manifest}): envelope_profile `{}` requires role `{}`, got `{}`",
            envelope_profile.as_str(),
            envelope_profile.expected_role().as_str(),
            role.as_str()
        ));
    }

    if envelope_profile.expected_unsafe_policy() != unsafe_policy {
        violations.push(format!(
            "Passport gate ({rel_manifest}): envelope_profile `{}` requires unsafe_policy `{}`, \
             got `{}`",
            envelope_profile.as_str(),
            envelope_profile.expected_unsafe_policy().as_str(),
            unsafe_policy.as_str()
        ));
    }

    let passport = ParsedPassport {
        role,
        envelope_profile,
        unsafe_policy,
    };

    if let Some(crate_spec) = spec {
        violations.extend(check_profile_contract_against_spec(
            &rel_manifest,
            passport,
            crate_spec,
        ));
    }

    (Some(passport), violations)
}

/// Validates unidirectional three-layer dependency flow across any workspace table of
/// `(pkg_name, role, dep_pkg_names)`:
/// - `substrate/` (`CoreRuntime`) -> `CoreRuntime` only
/// - `adapters/` (`PortableAdapter` | `WorkloadAdapter`) -> `CoreRuntime` or `Adapter` only
/// - `apps/` (`AppShell`) -> `CoreRuntime`, `Adapter`, `PlatformLayer`, or `AppShell` (never `Tooling`)
/// - `xtask` (`Tooling`) -> zero internal workspace dependencies
pub fn validate_three_layer_dag_edges(crates: &[(&str, CrateRole, Vec<String>)]) -> Vec<String> {
    let roles_by_pkg: BTreeMap<&str, CrateRole> =
        crates.iter().map(|(pkg, role, _)| (*pkg, *role)).collect();
    let mut violations = Vec::new();

    for (pkg, role, deps) in crates {
        for dep in deps {
            let Some(&dep_role) = roles_by_pkg.get(dep.as_str()) else {
                continue;
            };
            let allowed = match role {
                CrateRole::CoreRuntime => matches!(dep_role, CrateRole::CoreRuntime),
                CrateRole::PortableAdapter | CrateRole::WorkloadAdapter => matches!(
                    dep_role,
                    CrateRole::CoreRuntime
                        | CrateRole::PortableAdapter
                        | CrateRole::WorkloadAdapter
                ),
                CrateRole::PlatformLayer => matches!(dep_role, CrateRole::CoreRuntime),
                CrateRole::AppShell => matches!(
                    dep_role,
                    CrateRole::CoreRuntime
                        | CrateRole::PortableAdapter
                        | CrateRole::WorkloadAdapter
                        | CrateRole::PlatformLayer
                        | CrateRole::AppShell
                ),
                CrateRole::Tooling => false,
            };
            if !allowed {
                violations.push(format!(
                    "Three-layer DAG gate: `{pkg}` ({}) must not depend on `{dep}` ({})",
                    role.as_str(),
                    dep_role.as_str()
                ));
            }
        }
    }
    violations
}

/// Verifies `[package.metadata.liminika]` passports and three-layer DAG edges across all active
/// crates in [`WORKSPACE_CRATES`].
pub fn check_workspace_passports(repo_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    let mut dag_rows: Vec<(&str, CrateRole, Vec<String>)> = Vec::new();

    for spec in WORKSPACE_CRATES {
        let rel_manifest = format!("{}/Cargo.toml", spec.dir);
        let full = repo_root.join(&rel_manifest);
        let Ok(manifest) = fs::read_to_string(&full) else {
            violations.push(format!("Passport gate: missing `{rel_manifest}`"));
            continue;
        };
        let (parsed, v) = validate_crate_passport_manifest(&manifest, spec.dir, Some(spec));
        violations.extend(v);
        if let Some(p) = parsed {
            let deps: Vec<String> = parse_manifest_deps(&manifest)
                .into_iter()
                .map(|(_, dep, _)| dep)
                .collect();
            dag_rows.push((spec.pkg_name, p.role, deps));
        }
    }
    violations.extend(validate_three_layer_dag_edges(&dag_rows));
    violations
}

/// Resolves a crate query (`pkg_name`, `ident_name`, or `dir`) and executes targeted passport,
/// DAG, lockfile, zero-`std::fs`, attribute/ledger, source hygiene/purity/vocabulary, `unsafe`
/// constitution, and code integrity hygiene checks on that single crate.
pub fn check_single_crate(repo_root: &Path, query: &str) -> Result<SingleCrateReport, String> {
    let norm = query.trim().trim_end_matches('/').replace('\\', "/");
    let Some(spec) = WORKSPACE_CRATES
        .iter()
        .find(|s| s.pkg_name == norm || s.ident_name == norm || s.dir == norm)
    else {
        let valid: Vec<&str> = WORKSPACE_CRATES.iter().map(|s| s.pkg_name).collect();
        return Err(format!(
            "unknown workspace crate `{query}` (known crates: {})",
            valid.join(", ")
        ));
    };

    let tree = RepoTree::scan(repo_root)?;
    let mut violations = Vec::new();
    let manifest_path = repo_root.join(spec.dir).join("Cargo.toml");
    match fs::read_to_string(&manifest_path) {
        Ok(manifest) => {
            let (_, pv) = validate_crate_passport_manifest(&manifest, spec.dir, Some(spec));
            violations.extend(pv);
        }
        Err(_) => {
            violations.push(format!("Passport gate: missing `{}/Cargo.toml`", spec.dir));
        }
    }
    violations.extend(check_single_crate_envelope_axioms(repo_root, &tree, spec));
    violations.extend(check_single_crate_lockfile_policy(repo_root, spec));
    violations.extend(check_single_crate_dag(repo_root, &tree, spec));
    violations.extend(check_single_crate_capabilities_and_roles(
        repo_root, &tree, spec,
    ));
    violations.extend(check_single_crate_relative_topology(repo_root, &tree, spec));
    violations.extend(check_single_crate_attributes_and_ledgers(
        repo_root, &tree, spec,
    ));
    violations.extend(check_single_crate_active_sources(repo_root, &tree, spec));
    violations.extend(check_single_crate_unsafe_constitution(
        repo_root, &tree, spec,
    ));
    violations.extend(check_single_crate_integrity(repo_root, &tree, spec));

    Ok(SingleCrateReport {
        pkg_name: spec.pkg_name,
        dir: spec.dir,
        role: spec.role,
        envelope_profile: spec.envelope_profile,
        violations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gates::unsafe_constitution::scan_ffi_unsafe_constitution;

    #[test]
    fn positive_and_negative_controls_for_passports_and_virtual_adapters() {
        let plat_net = r#"
[package]
name = "liminika-platform-net"
version = "0.9.0"

[package.metadata.liminika]
role = "platform_layer"
envelope_profile = "platform_layer"
unsafe_policy = "forbid"
"#;
        let (p_net, v_net) = validate_crate_passport_manifest(plat_net, "platform/net", None);
        assert!(v_net.is_empty(), "valid platform layer failed: {v_net:?}");
        assert_eq!(
            p_net,
            Some(ParsedPassport {
                role: CrateRole::PlatformLayer,
                envelope_profile: EnvelopeProfile::PlatformLayer,
                unsafe_policy: UnsafePolicy::Forbid,
            })
        );

        let bad_ffi_src = concat!(
            "#[allow(unsafe_code)]\n",
            "pub unsafe fn call_c(p: *const u8) -> u8 { unsafe { *p } }\n",
        );
        let (ffi_v, _) =
            scan_ffi_unsafe_constitution(bad_ffi_src, "substrate/interpretation/ffi/src/lib.rs");
        assert!(ffi_v.iter().any(|m| m.contains("SAFETY:")));

        let missing = "[package]\nname = \"rogue\"\n";
        let missing_hits = validate_crate_passport_manifest(missing, "substrate/rogue", None).1;
        assert!(missing_hits.iter().any(|m| {
            m.contains("missing required")
                && m.contains("[package.metadata.liminika]")
                && m.contains("role = \"core_runtime\"")
                && m.contains("unsafe_policy = \"forbid\"")
        }));

        let unknown_key = r#"
[package.metadata.liminika]
role = "platform_layer"
envelope_profile = "platform_layer"
unsafe_policy = "forbid"
rogue_flag = "yes"
"#;
        assert!(
            validate_crate_passport_manifest(unknown_key, "platform/net", None)
                .1
                .iter()
                .any(|m| m.contains("unknown key `rogue_flag`"))
        );

        let dir_mismatch = r#"
[package.metadata.liminika]
role = "workload_adapter"
envelope_profile = "workload_adapter"
unsafe_policy = "forbid"
"#;
        assert!(
            validate_crate_passport_manifest(
                dir_mismatch,
                "substrate/interpretation/runtime",
                None
            )
            .1
            .iter()
            .any(|m| m.contains("mismatches declared role"))
        );

        let unsafe_escalation = r#"
[package.metadata.liminika]
role = "platform_layer"
envelope_profile = "platform_layer"
unsafe_policy = "audited_ffi"
"#;
        assert!(
            validate_crate_passport_manifest(unsafe_escalation, "platform/net", None)
                .1
                .iter()
                .any(|m| m.contains("requires unsafe_policy `forbid`"))
        );

        let valid_edges = vec![
            ("liminika-runtime", CrateRole::CoreRuntime, vec![]),
            ("liminika-projection", CrateRole::PortableAdapter, vec![]),
            (
                "liminika-llm",
                CrateRole::WorkloadAdapter,
                vec![
                    "liminika-runtime".to_string(),
                    "liminika-projection".to_string(),
                ],
            ),
            (
                "liminika-platform-net",
                CrateRole::PlatformLayer,
                vec!["liminika-runtime".to_string()],
            ),
            (
                "liminika-kit",
                CrateRole::AppShell,
                vec![
                    "liminika-runtime".to_string(),
                    "liminika-platform-net".to_string(),
                ],
            ),
            (
                "liminika-llama",
                CrateRole::AppShell,
                vec![
                    "liminika-runtime".to_string(),
                    "liminika-llm".to_string(),
                    "liminika-platform-net".to_string(),
                    "liminika-kit".to_string(),
                ],
            ),
            ("xtask", CrateRole::Tooling, vec![]),
        ];
        assert!(validate_three_layer_dag_edges(&valid_edges).is_empty());

        let reverse_edges = vec![
            (
                "liminika-runtime",
                CrateRole::CoreRuntime,
                vec!["liminika-llama".to_string()],
            ),
            (
                "liminika-llm",
                CrateRole::WorkloadAdapter,
                vec!["liminika-platform-fs".to_string()],
            ),
            (
                "liminika-platform-fs",
                CrateRole::PlatformLayer,
                vec!["liminika-platform-process".to_string()],
            ),
            (
                "liminika-platform-process",
                CrateRole::PlatformLayer,
                vec!["liminika-llm".to_string()],
            ),
            (
                "liminika-platform-net",
                CrateRole::PlatformLayer,
                vec!["liminika-llama".to_string()],
            ),
            (
                "liminika-llama",
                CrateRole::AppShell,
                vec!["xtask".to_string()],
            ),
            (
                "xtask",
                CrateRole::Tooling,
                vec!["liminika-runtime".to_string()],
            ),
        ];
        let rev_hits = validate_three_layer_dag_edges(&reverse_edges);
        assert_eq!(
            rev_hits.len(),
            7,
            "expected 7 reverse/cross-platform violations: {rev_hits:?}"
        );
    }
}
