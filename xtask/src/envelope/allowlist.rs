// name: xtask/src/envelope/allowlist.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Declarative Layer 2 in-code semantic exception ledger (`SEMANTIC_EXCEPTIONS`) and canonical
//! paths for `docs/maps/ALLOWLIST_MAP.md` and `docs/guides/design_rationale.md`.
//!
//! Pure `const` data only (`0` filesystem I/O, `0` internal dependencies outside `envelope/`).
//! Layer 1 static allowlists are projected directly from `workspace.rs`, `policy.rs`, and
//! `axioms.rs` with zero duplicated tables.

/// Canonical path of the auto-generated 5th map (`docs/maps/ALLOWLIST_MAP.md`).
pub const ALLOWLIST_MAP_REL_PATH: &str = "docs/maps/ALLOWLIST_MAP.md";

/// Canonical path of the shared human + AI design rationale guide (`docs/guides/design_rationale.md`).
pub const DESIGN_RATIONALE_REL_PATH: &str = "docs/guides/design_rationale.md";

/// Sentinel markers bounding the write-only auto-synced allowlist summary inside
/// [`DESIGN_RATIONALE_REL_PATH`].
pub const DESIGN_RATIONALE_SENTINEL_BEGIN: &str = "<!-- BEGIN:AUTO_ALLOWLIST_SUMMARY -->";

/// Closing sentinel marker for the auto-synced allowlist summary inside
/// [`DESIGN_RATIONALE_REL_PATH`].
pub const DESIGN_RATIONALE_SENTINEL_END: &str = "<!-- END:AUTO_ALLOWLIST_SUMMARY -->";

/// Strict upper ceiling on Layer 2 in-code semantic exceptions (`<= 8`).
pub const MAX_SEMANTIC_EXCEPTIONS: usize = 8;

/// Verification status of a Layer 2 semantic exception's counterfactual necessity proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NecessityProof {
    /// Backed by a live, non-ignored `#[test]` proving both why the narrow exception is required
    /// and that strict enforcement rejects requests outside the narrow boundary.
    Verified {
        /// Repository-relative POSIX path to the `.rs` test file.
        file: &'static str,
        /// Exact `#[test]` function name.
        fn_name: &'static str,
    },
    /// Tracked explicitly for counterfactual ablation audit when System code is next open for
    /// empirical ablation (never forged with a synthetic anchor).
    PendingR5Audit {
        /// Concrete counterfactual ablation plan to verify necessity or eliminate the exception.
        ablation_plan: &'static str,
    },
}

/// Single declarative record for an in-code semantic exception that cannot be captured solely by
/// crate-level capability flags (Layer 2 of `docs/maps/ALLOWLIST_MAP.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SemanticExceptionSpec {
    /// Stable short identifier (`EX-01`..`EX-08`).
    pub id: &'static str,
    /// Owning workspace crate package name.
    pub owning_crate: &'static str,
    /// Repository-relative POSIX source file implementing the exception.
    pub file: &'static str,
    /// Exact Rust symbol (function, method, or type) implementing the exception.
    pub symbol: &'static str,
    /// Concise engineering rationale explaining why this exception is required.
    pub rationale: &'static str,
    /// Live non-ignored `#[test]` `(file, fn_name)` exercising the positive exception path.
    pub positive_witness: (&'static str, &'static str),
    /// Live non-ignored `#[test]` `(file, fn_name)` enforcing fail-closed rejection outside the
    /// narrow exception boundary.
    pub veto_witness: (&'static str, &'static str),
    /// Necessity / counterfactual ablation proof status.
    pub necessity_proof: NecessityProof,
    /// Concrete architectural condition under which this exception can be removed.
    pub removal_trigger: &'static str,
}

/// Curated Layer 2 ledger of in-code semantic exceptions (`6 / 8` cap).
pub const SEMANTIC_EXCEPTIONS: &[SemanticExceptionSpec] = &[
    SemanticExceptionSpec {
        id: "EX-01",
        owning_crate: "liminika-codec",
        file: "substrate/interpretation/codec/src/ports.rs",
        symbol: "LoopbackConfinedPermit",
        rationale: concat!(
            "Admits local confined Action clearances carrying RESTRICT_LOCAL_ONLY / ",
            "RESTRICT_NO_EGRESS or POLICY_TAG_SECRET / POLICY_TAG_LOCAL_ONLY strictly for ",
            "numeric-loopback (127.0.0.0/8, [::1]) sidecar inference and paired KV slot erase, ",
            "while keeping external EgressPermit type-disjoint (E0308) and zero-CRC fail-closed."
        ),
        positive_witness: (
            "apps/liminika/llama/tests/permit_egress_e2e.rs",
            "real_kernel_action_clearance_gates_loopback_connect_and_blocks_internal_forgery",
        ),
        veto_witness: (
            "substrate/interpretation/codec/src/ports.rs",
            "port_error_enums_and_permits_fire_and_format_cleanly",
        ),
        necessity_proof: NecessityProof::Verified {
            file: "apps/liminika/llama/tests/permit_egress_e2e.rs",
            fn_name: "real_kernel_action_clearance_gates_loopback_connect_and_blocks_internal_forgery",
        },
        removal_trigger: concat!(
            "Eliminate only if local confined inference moves completely in-process with zero ",
            "loopback sidecar transport."
        ),
    },
    SemanticExceptionSpec {
        id: "EX-02",
        owning_crate: "liminika-platform-fs",
        file: "platform/fs/src/path_guard.rs",
        symbol: "is_known_os_system_ancestor_symlink",
        rationale: concat!(
            "Permits immutable OS-managed root ancestor symlinks (/var, /tmp, /etc on macOS; ",
            "/bin, /sbin, /lib, /lib64, /var/run, /var/lock on Linux) above a confined storage ",
            "root while strictly rejecting leaf symlinks, user-controlled ancestor links, and ",
            "Windows NTFS reparse points."
        ),
        positive_witness: (
            "platform/fs/src/path_guard.rs",
            "local_and_confined_paths_accept_canonical_entries_and_reject_hazards",
        ),
        veto_witness: (
            "platform/fs/src/path_guard.rs",
            "confined_path_rejects_symlink_or_junction_root_itself",
        ),
        necessity_proof: NecessityProof::PendingR5Audit {
            ablation_plan: concat!(
                "Run cross-OS temp-root ablation on macOS (/var -> /private/var) and Linux ",
                "verifying confined root creation fails without OS-ancestor exemption while ",
                "user-dir symlinks remain rejected."
            ),
        },
        removal_trigger: concat!(
            "Eliminate if all callers pass pre-resolved physical root directories or OS temp ",
            "roots cease traversing system root symlinks."
        ),
    },
    SemanticExceptionSpec {
        id: "EX-03",
        owning_crate: "liminika-platform-process",
        file: "platform/process/src/acl.rs",
        symbol: "is_known_os_system_ancestor_symlink",
        rationale: concat!(
            "Permits OS-managed usr-merged / macOS system ancestor symlinks during ",
            "validate_executable_path while strictly rejecting leaf executable symlinks ",
            "(such as Ubuntu rust-coreutils leaf symlinks) and user-controlled ancestor links."
        ),
        positive_witness: (
            "apps/liminika/cli/tests/permit_enforcement_e2e.rs",
            "real_kernel_commit_clearance_enforces_taint_rejection_and_verified_spawn",
        ),
        veto_witness: (
            "platform/process/src/acl.rs",
            "validate_executable_path_rejects_relative_dir_traversal_and_unix_leaf_symlink",
        ),
        necessity_proof: NecessityProof::PendingR5Audit {
            ablation_plan: concat!(
                "Run Linux usr-merged (/bin -> /usr/bin) and macOS (/var -> /private/var) ",
                "ablation verifying non-leaf OS ancestors require the exemption while leaf ",
                "executable symlinks stay fail-closed."
            ),
        },
        removal_trigger: concat!(
            "Eliminate if supported Unix hosts pass canonical physical executable paths without ",
            "usr-merged or /var ancestor symlinks."
        ),
    },
    SemanticExceptionSpec {
        id: "EX-04",
        owning_crate: "liminika-platform-fs",
        file: "platform/fs/src/fs_io.rs",
        symbol: "retry_windows_sharing_io",
        rationale: concat!(
            "Applies bounded 5-attempt backoff ([10, 20, 40, 80, 150] ms) strictly on Windows ",
            "ERROR_SHARING_VIOLATION (32), ERROR_LOCK_VIOLATION (33), and transient post-icacls ",
            "PermissionDenied during atomic publish and share_mode(0) reads; non-retryable I/O ",
            "and ACL verification errors fail immediately."
        ),
        positive_witness: (
            "platform/fs/src/slot_store.rs",
            "memory_and_fs_slot_stores_satisfy_identical_raw_slot_store_contract",
        ),
        veto_witness: (
            "apps/liminika/cli/tests/state_persistence_e2e.rs",
            "local_state_store_cleans_stale_tmp_and_preserves_target_on_rename_error",
        ),
        necessity_proof: NecessityProof::PendingR5Audit {
            ablation_plan: concat!(
                "Run parallel Windows Server NTFS icacls + share_mode(0) stress ablation ",
                "comparing 0 retries vs. bounded 5-attempt backoff under real handle drain."
            ),
        },
        removal_trigger: concat!(
            "Eliminate if Windows atomic ACL creation moves to native Win32 SECURITY_ATTRIBUTES ",
            "without external icacls subprocess handle drain."
        ),
    },
    SemanticExceptionSpec {
        id: "EX-05",
        owning_crate: "liminika-platform-process",
        file: "platform/process/src/acl.rs",
        symbol: "windows_minimal_bootstrap_env",
        rationale: concat!(
            "After unconditional Command::env_clear() in VerifiedProcessLauncher::spawn_verified, ",
            "forwards strictly control-char-free SystemRoot and WINDIR on Windows so System32 DLL ",
            "loading succeeds without leaking parent user or secret environment variables."
        ),
        positive_witness: (
            "apps/liminika/cli/tests/permit_enforcement_e2e.rs",
            "real_kernel_commit_clearance_enforces_taint_rejection_and_verified_spawn",
        ),
        veto_witness: (
            "platform/process/src/acl.rs",
            "validate_executable_path_rejects_relative_dir_traversal_and_unix_leaf_symlink",
        ),
        necessity_proof: NecessityProof::Verified {
            file: "apps/liminika/cli/tests/permit_enforcement_e2e.rs",
            fn_name: "real_kernel_commit_clearance_enforces_taint_rejection_and_verified_spawn",
        },
        removal_trigger: concat!(
            "Eliminate only if Windows System32 process bootstrap ceases requiring SystemRoot / ",
            "WINDIR after env_clear()."
        ),
    },
    SemanticExceptionSpec {
        id: "EX-06",
        owning_crate: "liminika-platform-process",
        file: "platform/process/src/acl.rs",
        symbol: "verify_icacls_save_sddl",
        rationale: concat!(
            "Tolerates an optional trailing S: SACL section after the strict owner-only D: DACL ",
            "in icacls /save SDDL output because elevated Windows Server accounts with ",
            "SeSecurityPrivilege emit audit SACLs alongside D:P(A;;FA;;;owner); every non-owner ",
            "DACL ACE and missing P protection flag still fails closed."
        ),
        positive_witness: (
            "platform/process/src/acl.rs",
            "icacls_save_sddl_verifier_enforces_locale_independent_owner_only_dacl",
        ),
        veto_witness: (
            "platform/process/src/acl.rs",
            "windows_acl_enforcer_hardens_regular_file_and_resolves_system32",
        ),
        necessity_proof: NecessityProof::Verified {
            file: "platform/process/src/acl.rs",
            fn_name: "icacls_save_sddl_verifier_enforces_locale_independent_owner_only_dacl",
        },
        removal_trigger: concat!(
            "Eliminate if ACL verification migrates to direct Win32 GetNamedSecurityInfoW ",
            "querying DACL_SECURITY_INFORMATION exclusively."
        ),
    },
];
