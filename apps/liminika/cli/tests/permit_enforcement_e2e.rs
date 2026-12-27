// name: apps/liminika/cli/tests/permit_enforcement_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end verification of `step_kernel_validated -> Clearance<Commit, JunctionMatchInfo> ->
//! VerifiedLaunchPermit::from_commit_clearance -> VerifiedProcessLauncher::spawn_verified`.
//!
//! Runs with zero test-only permit backdoors while keeping `liminika-platform-process` strictly
//! dependent on `liminika-codec` alone (`0 kernel`, `0 runtime`).

use std::path::{Path, PathBuf};

use liminika_kernel::{
    ContactLens, JunctionMatchInfo, JunctionPolicy, KernelInput, KernelMode, KernelPolicy,
    KernelState, LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec,
    ResidualPolicy, SpaceTopology, ValidatedTopology, step_kernel_validated,
};
use liminika_liminal::{
    Clearance, Commit, LACUNA_CODE_EXTERIOR, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, PolicyTag, PortObservation, Q7_MAX, RESTRICT_EPHEMERAL,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, ScopeFrame, ScopeMasks,
};
use liminika_platform_process::VerifiedProcessLauncher;
use liminika_runtime::{ProcessError, VerifiedLaunchPermit};

fn build_validated_launch_topology(
    port_tags: PolicyTag,
    port_restrict: u8,
) -> (ValidatedTopology, u32) {
    let mut topo = SpaceTopology::empty();
    topo.port_count = 2;
    topo.lane_count = 1;
    topo.ports[0] = PortSpec::new(port_tags, port_restrict, PORT_ROLE_ANCHOR);
    topo.ports[1] = PortSpec::new(PolicyTag::NONE, 0, 0);
    topo.lanes[0] = LaneSpec::new(0b11, 0b10, 64, LANE_FLAG_BYPASS_OK);
    topo.recompute_masks();
    let validated = ValidatedTopology::try_new(topo).expect("valid launch topology");
    let crc = 0xABCD_1234;
    (validated, crc)
}

fn step_for_commit_clearance(
    topo: &ValidatedTopology,
    obs_tags: u8,
    obs_restrict: u8,
) -> (Option<Clearance<Commit, JunctionMatchInfo>>, u32) {
    let policy = KernelPolicy {
        bound_spec: PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
        residual: ResidualPolicy::new(KernelMode::Strict, 2, 8, 0),
        contact_lens: ContactLens::open(0x1122_3344, 0),
        junction_policy: JunctionPolicy::with_egress_triad(),
        step_budget_limit: 8,
    };
    let mut state = KernelState::new(0, 0);
    let mut input = KernelInput::empty();
    input.scope = ScopeFrame::from_masks(ScopeMasks {
        focal: 0b11,
        read: 0b11,
        write: 0,
    });
    input.observations[0] = PortObservation {
        locality_sig: 0x1122_3344,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        policy_tag: obs_tags,
        restrict_mask: obs_restrict,
        conflict_q7: 64,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    input.observations[1] = PortObservation {
        locality_sig: 0x1122_3344,
        lacuna_code: LACUNA_CODE_EXTERIOR,
        conflict_q7: 64,
        confidence_q7: Q7_MAX,
        ..PortObservation::unobserved()
    };
    let mut decision = step_kernel_validated(topo.as_ref(), &policy, &mut state, &input);
    let epoch = decision.pulse.epoch_id.raw();
    (decision.take_commit_clearance(), epoch)
}

fn mint_real_launch_permit() -> VerifiedLaunchPermit {
    let (topo, crc) = build_validated_launch_topology(PolicyTag::NONE, 0);
    let (clearance, epoch) = step_for_commit_clearance(&topo, 0, 0);
    let commit = clearance.expect("clean public turn must mint Commit clearance");
    VerifiedLaunchPermit::from_commit_clearance(commit, crc, epoch)
        .expect("clean Commit clearance must mint VerifiedLaunchPermit")
}

#[cfg(windows)]
fn resolve_system32_binary(name: &str) -> PathBuf {
    let sysroot = std::env::var_os("SystemRoot").expect("SystemRoot must exist on Windows");
    let path = PathBuf::from(sysroot).join("System32").join(name);
    assert!(
        path.is_file(),
        "expected System32 binary {}",
        path.display()
    );
    path
}

#[cfg(not(windows))]
fn is_non_symlink_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    !meta.file_type().is_symlink() && meta.file_type().is_file()
}

#[cfg(not(windows))]
fn resolve_verified_unix_test_binary() -> (PathBuf, &'static [&'static str]) {
    // Select a non-symlink OS binary so Ubuntu 25.10+/26.04 rust-coreutils (where
    // `/usr/bin/true` is a leaf symlink) does not trip the production leaf-symlink guard.
    const CANDIDATES: &[(&str, &[&str])] = &[
        ("/usr/bin/true", &[]),
        ("/bin/true", &[]),
        ("/usr/bin/env", &[]),
        ("/usr/bin/bash", &["--version"]),
        ("/bin/bash", &["--version"]),
        ("/usr/bin/sed", &["--version"]),
        ("/usr/bin/grep", &["--version"]),
        ("/usr/bin/dash", &["-c", "exit 0"]),
    ];
    for &(raw_path, args) in CANDIDATES {
        let path = Path::new(raw_path);
        if is_non_symlink_executable_file(path) {
            return (path.to_path_buf(), args);
        }
    }
    if let Ok(canon) = std::fs::canonicalize("/bin/sh")
        && is_non_symlink_executable_file(&canon)
    {
        return (canon, &["-c", "exit 0"]);
    }
    panic!("no non-symlink OS test binary found for launcher verification");
}

#[test]
fn real_kernel_commit_clearance_enforces_taint_rejection_and_verified_spawn() {
    // 1. Untrusted / ephemeral turns receive zero Commit clearance from Lv.1.
    let (clean_topo, crc) = build_validated_launch_topology(PolicyTag::NONE, 0);
    let (untrusted_c, _) = step_for_commit_clearance(&clean_topo, POLICY_TAG_UNTRUSTED_IN, 0);
    assert!(
        untrusted_c.is_none(),
        "UNTRUSTED_IN turn must not mint Commit clearance"
    );
    let (ephemeral_c, _) = step_for_commit_clearance(&clean_topo, 0, RESTRICT_EPHEMERAL);
    assert!(
        ephemeral_c.is_none(),
        "RESTRICT_EPHEMERAL turn must not mint Commit clearance"
    );

    // 2. Internal-memory spaces carrying SECRET / LOCAL_ONLY / NO_EGRESS / LOCAL_ONLY restrict
    //    may mint internal Commit clearances, which VerifiedLaunchPermit MUST reject fail-closed.
    for (tag, restrict) in [
        (PolicyTag::new(POLICY_TAG_SECRET), 0),
        (PolicyTag::new(POLICY_TAG_LOCAL_ONLY), 0),
        (PolicyTag::NONE, RESTRICT_NO_EGRESS),
        (PolicyTag::NONE, RESTRICT_LOCAL_ONLY),
    ] {
        let (confined_topo, _) = build_validated_launch_topology(tag, restrict);
        let (commit_opt, ep) = step_for_commit_clearance(&confined_topo, 0, 0);
        if let Some(commit) = commit_opt {
            assert_eq!(
                VerifiedLaunchPermit::from_commit_clearance(commit, crc, ep).unwrap_err(),
                ProcessError::InvalidPermit
            );
        }
    }

    // 3. Invalid paths fail closed even with a real Commit-minted VerifiedLaunchPermit.
    let launcher = VerifiedProcessLauncher::new();
    assert_eq!(
        launcher
            .spawn_verified(mint_real_launch_permit(), Path::new("relative_bin"), &[])
            .unwrap_err(),
        ProcessError::InvalidPermit
    );

    let dir = std::env::temp_dir().join(format!("lmnk_cli_launch_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    assert_eq!(
        launcher
            .spawn_verified(mint_real_launch_permit(), &dir, &[])
            .unwrap_err(),
        ProcessError::InvalidPermit
    );
    let with_parent = dir.join("sub").join("..").join("bin");
    assert_eq!(
        launcher
            .spawn_verified(mint_real_launch_permit(), &with_parent, &[])
            .unwrap_err(),
        ProcessError::InvalidPermit
    );

    // 4. Real verified spawn through step_kernel_validated -> VerifiedLaunchPermit -> launcher.
    #[cfg(windows)]
    let (exe, args): (PathBuf, &[&str]) =
        (resolve_system32_binary("whoami.exe"), &["/user", "/nh"]);
    #[cfg(not(windows))]
    let (exe, args): (PathBuf, &[&str]) = resolve_verified_unix_test_binary();

    let mut child = launcher
        .spawn_verified(mint_real_launch_permit(), &exe, args)
        .expect("verified spawn with real Commit clearance must succeed");
    let status = child.wait().expect("wait child");
    assert!(status.success());

    #[cfg(unix)]
    {
        // Negative control: Unix leaf symlink targeting the verified OS binary MUST be rejected.
        let sym_exe = dir.join("alias_bin");
        std::os::unix::fs::symlink(&exe, &sym_exe).expect("create leaf symlink");
        assert_eq!(
            launcher
                .spawn_verified(mint_real_launch_permit(), &sym_exe, args)
                .unwrap_err(),
            ProcessError::InvalidPermit
        );
    }

    #[cfg(windows)]
    {
        // Verify env_clear strips inherited parent USERNAME across the child process boundary.
        let marker = dir.join("leaked_env.txt");
        let cmd_exe = resolve_system32_binary("cmd.exe");
        let probe = format!("if defined USERNAME echo LEAK>\"{}\"", marker.display());
        let mut probe_child = launcher
            .spawn_verified(mint_real_launch_permit(), &cmd_exe, &["/C", &probe])
            .expect("spawn cmd env probe");
        let _ = probe_child.wait();
        assert!(
            !marker.exists(),
            "parent USERNAME env var leaked across env_clear boundary"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
