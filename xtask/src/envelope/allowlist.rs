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

/// Canonical path of the three-mode Shadow guide (`docs/guides/shadow.md`).
pub const SHADOW_GUIDE_REL_PATH: &str = "docs/guides/shadow.md";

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
    /// empirical ablation (never forged with a synthetic anchor). Currently test-only because all
    /// live semantic exceptions hold [`NecessityProof::Verified`] proofs.
    #[cfg(test)]
    PendingAudit {
        /// Concrete counterfactual ablation plan to verify necessity or eliminate the exception.
        ablation_plan: &'static str,
    },
}

/// Required non-container `.gitignore` patterns enforced fail-closed alongside
/// `LIMINIKA_BINARY_CONTAINER_EXTS` (`*.<ext>`) to prevent leaking local agent workspaces,
/// local config overrides, unpinned fuzz lockfiles, secret keys, Python bytecode, or scratch logs.
pub const REQUIRED_GITIGNORE_PATTERNS: &[&str] = &[
    ".agent/",
    "fuzz/Cargo.lock",
    "lmnk.conf",
    "*.corrupt",
    "*.key",
    "*.pem",
    "*.token",
    "*.bearer",
    "*.ndjson",
    "*.jsonl",
    "*.dmp",
    "__pycache__/",
    "/.scratch/",
];

/// Explicit rationale-backed exemptions for `pub enum *{Error,Reject,Failure}` types intentionally
/// excluded from `MONITORED_ERROR_ENUMS` (empty by default; enforced by Static Zero-Use Enforcement).
pub const UNMONITORED_ERROR_ENUM_EXEMPTIONS: &[(&str, &str, &str)] = &[];

/// Explicit rationale-backed exemptions for `pub enum *{Error,Reject,Failure}` types intentionally
/// omitting `#[non_exhaustive]` (empty by default; enforced by Static Zero-Use Enforcement).
pub const NON_EXHAUSTIVE_ERROR_ENUM_EXEMPTIONS: &[(&str, &str, &str)] = &[];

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

macro_rules! sem_ex {
    {
        $id:literal, $krate:literal, $file:literal :: $sym:literal,
        rationale: $rat:expr,
        pos: ($pf:literal, $pfn:literal),
        veto: ($vf:literal, $vfn:literal),
        verified: ($nf:literal, $nfn:literal),
        remove: $rem:expr $(,)?
    } => {
        SemanticExceptionSpec {
            id: $id, owning_crate: $krate, file: $file, symbol: $sym, rationale: $rat,
            positive_witness: ($pf, $pfn), veto_witness: ($vf, $vfn),
            necessity_proof: NecessityProof::Verified { file: $nf, fn_name: $nfn },
            removal_trigger: $rem,
        }
    };
}

/// Curated Layer 2 ledger of in-code semantic exceptions (`6 / 8` cap).
pub const SEMANTIC_EXCEPTIONS: &[SemanticExceptionSpec] = &[
    sem_ex! {
        "EX-01", "liminika-codec", "substrate/interpretation/codec/src/ports.rs" :: "LoopbackConfinedPermit",
        rationale: concat!(
            "Admits local confined Action clearances carrying RESTRICT_LOCAL_ONLY / ",
            "RESTRICT_NO_EGRESS or POLICY_TAG_SECRET / POLICY_TAG_LOCAL_ONLY strictly for ",
            "numeric-loopback (127.0.0.0/8, [::1]) local sidecar primary and paired cleanup ",
            "exchanges, while keeping external EgressPermit type-disjoint (E0308) and zero-CRC fail-closed."
        ),
        pos: ("apps/liminika/llama/tests/permit_egress_e2e.rs",
              "real_kernel_action_clearance_gates_loopback_connect_and_blocks_internal_forgery"),
        veto: ("substrate/interpretation/codec/src/ports.rs",
               "port_error_enums_and_permits_fire_and_format_cleanly"),
        verified: ("apps/liminika/llama/tests/permit_egress_e2e.rs",
                   "real_kernel_action_clearance_gates_loopback_connect_and_blocks_internal_forgery"),
        remove: concat!(
            "Eliminate only if local confined processing moves completely in-process ",
            "with zero loopback sidecar transport."
        ),
    },
    sem_ex! {
        "EX-02", "liminika-platform-fs", "platform/fs/src/path_guard.rs" :: "is_known_os_system_ancestor_symlink",
        rationale: concat!(
            "Permits immutable OS-managed storage/runtime root ancestor symlinks (/var, /tmp, /etc ",
            "on macOS; /var/run, /var/lock on Linux) above a confined storage root while strictly ",
            "rejecting usr-merged binary dirs, leaf symlinks, user-controlled ancestor links, and ",
            "Windows NTFS reparse points."
        ),
        pos: ("platform/fs/src/path_guard.rs",
              "local_and_confined_paths_accept_canonical_entries_and_reject_hazards"),
        veto: ("platform/fs/src/path_guard.rs", "confined_path_rejects_symlink_or_junction_root_itself"),
        verified: ("platform/fs/src/path_guard.rs",
                   "ex02_os_system_ancestor_symlink_ablation_proves_narrow_exemption"),
        remove: concat!(
            "Eliminate if all callers pass pre-resolved physical root directories or OS ",
            "temp roots cease traversing system root symlinks."
        ),
    },
    sem_ex! {
        "EX-03", "liminika-platform-process", "platform/process/src/acl.rs" :: "is_known_os_system_ancestor_symlink",
        rationale: concat!(
            "Permits OS-managed executable ancestor symlinks (/bin, /sbin, /lib, /lib64 on Linux; ",
            "/var, /tmp on macOS) during validate_executable_path while strictly rejecting data/",
            "runtime dirs, leaf executable symlinks (such as Ubuntu rust-coreutils leaf symlinks), ",
            "and user-controlled ancestor links."
        ),
        pos: ("apps/liminika/kit/tests/kit_facades_e2e.rs",
              "real_kernel_commit_clearance_enforces_taint_rejection_and_verified_spawn"),
        veto: ("platform/process/src/acl.rs",
               "validate_executable_path_rejects_relative_dir_traversal_and_unix_leaf_symlink"),
        verified: ("platform/process/src/acl.rs",
                   "ex03_executable_os_ancestor_symlink_ablation_proves_narrow_exemption"),
        remove: concat!(
            "Eliminate if supported Unix hosts pass canonical physical executable paths ",
            "without usr-merged or /var ancestor symlinks."
        ),
    },
    sem_ex! {
        "EX-04", "liminika-platform-fs", "platform/fs/src/fs_io.rs" :: "retry_windows_sharing_io",
        rationale: concat!(
            "Applies bounded 8-attempt backoff ([10, 20, 40, 80, 150, 250, 400, 600] ms) strictly ",
            "on Windows ERROR_SHARING_VIOLATION (32), ERROR_LOCK_VIOLATION (33), ",
            "ERROR_USER_MAPPED_FILE (1224), and transient post-icacls PermissionDenied during ",
            "atomic publish, cleanup, temp/dir creation, and share_mode(0) reads; non-retryable ",
            "I/O and ACL verification errors fail immediately."
        ),
        pos: ("platform/fs/src/slot_store.rs",
              "memory_and_fs_slot_stores_satisfy_identical_raw_slot_store_contract"),
        veto: ("platform/fs/src/slot_store.rs",
               "local_state_store_cleans_stale_tmp_and_preserves_target_on_rename_error"),
        verified: ("platform/fs/src/fs_io.rs",
                   "ex04_windows_sharing_retry_ablation_proves_bounded_recovery_and_fail_closed"),
        remove: concat!(
            "Eliminate if Windows atomic ACL creation moves to native Win32 ",
            "SECURITY_ATTRIBUTES without external icacls subprocess handle drain."
        ),
    },
    sem_ex! {
        "EX-05", "liminika-platform-process", "platform/process/src/acl.rs" :: "windows_minimal_bootstrap_env",
        rationale: concat!(
            "After unconditional Command::env_clear() in VerifiedProcessLauncher::spawn_verified, ",
            "forwards strictly control-char-free SystemRoot and WINDIR on Windows so System32 DLL ",
            "loading succeeds without leaking parent user or secret environment variables."
        ),
        pos: ("apps/liminika/kit/tests/kit_facades_e2e.rs",
              "real_kernel_commit_clearance_enforces_taint_rejection_and_verified_spawn"),
        veto: ("platform/process/src/acl.rs",
               "validate_executable_path_rejects_relative_dir_traversal_and_unix_leaf_symlink"),
        verified: ("apps/liminika/kit/tests/kit_facades_e2e.rs",
                   "real_kernel_commit_clearance_enforces_taint_rejection_and_verified_spawn"),
        remove: concat!(
            "Eliminate only if Windows System32 process bootstrap ceases requiring ",
            "SystemRoot / WINDIR after env_clear()."
        ),
    },
    sem_ex! {
        "EX-06", "liminika-platform-process", "platform/process/src/acl.rs" :: "verify_icacls_save_sddl",
        rationale: concat!(
            "Tolerates an optional trailing S: SACL section after the strict owner-only D: DACL ",
            "in icacls /save SDDL output because elevated Windows Server accounts with ",
            "SeSecurityPrivilege emit audit SACLs alongside D:P(A;;FA;;;owner); every non-owner ",
            "DACL ACE and missing P protection flag still fails closed."
        ),
        pos: ("platform/process/src/acl.rs",
              "icacls_save_sddl_verifier_enforces_locale_independent_owner_only_dacl"),
        veto: ("platform/process/src/acl.rs",
               "windows_acl_enforcer_hardens_regular_file_and_resolves_system32"),
        verified: ("platform/process/src/acl.rs",
                   "icacls_save_sddl_verifier_enforces_locale_independent_owner_only_dacl"),
        remove: concat!(
            "Eliminate if ACL verification migrates to direct Win32 ",
            "GetNamedSecurityInfoW querying DACL_SECURITY_INFORMATION exclusively."
        ),
    },
];
