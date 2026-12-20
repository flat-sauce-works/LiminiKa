// name: apps/liminika/cli/tests/cli_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end integration tests invoking the compiled `liminika` binary across all
//! example `.lmnk` blueprints (`check`, `pack`, `verify`, `inspect --mermaid`, `keygen`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use liminika_platform_crypto::compute_blake3_bytes;
use liminika_runtime::digest_to_hex;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_liminika")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .expect("apps/liminika/cli resides three levels below workspace root")
        .to_path_buf()
}

fn fresh_temp_dir(label: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("liminika_cli_e2e_{label}_{pid}_{seq}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn run_bin(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .output()
        .expect("spawn liminika binary")
}

fn assert_exit_code(label: &str, out: &Output, expected: i32) {
    assert_eq!(
        out.status.code(),
        Some(expected),
        "{label} expected exit code {expected}, got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn cli_check_inspect_pack_verify_across_all_example_blueprints() {
    let root = repo_root();
    let tmp = fresh_temp_dir("examples");

    let examples = [
        ("examples/spec/composite_demo.lmnk", true),
        ("examples/spec/dialogue_space.lmnk", true),
        ("examples/spec/hierarchy_timescale.lmnk", false),
        ("examples/spec/multi_parent_dag.lmnk", true),
    ];

    let secret_key = tmp.join("release.key");
    let public_key = tmp.join("release.pub");
    let wrong_secret = tmp.join("wrong.key");
    let wrong_public = tmp.join("wrong.pub");

    // 1. Keygen two distinct Ed25519 keypairs.
    let kg = run_bin(&[
        "keygen",
        "--secret",
        secret_key.to_str().unwrap(),
        "--public",
        public_key.to_str().unwrap(),
    ]);
    assert_exit_code("keygen", &kg, 0);
    assert_eq!(fs::metadata(&secret_key).unwrap().len(), 32);
    assert_eq!(fs::metadata(&public_key).unwrap().len(), 32);

    let kg2 = run_bin(&[
        "keygen",
        wrong_secret.to_str().unwrap(),
        wrong_public.to_str().unwrap(),
    ]);
    assert_exit_code("positional keygen", &kg2, 0);

    for (rel, has_local) in examples {
        let lmnk_path = root.join(rel);
        let lmnk_str = lmnk_path.to_str().unwrap();

        // 2. `check` passes and reports public_base_crc32 / map_crc32.
        let chk = run_bin(&["check", lmnk_str]);
        assert!(
            chk.status.success(),
            "check {rel} failed: {}",
            String::from_utf8_lossy(&chk.stderr)
        );
        let chk_out = String::from_utf8(chk.stdout).unwrap();
        assert!(chk_out.contains("public_base_crc32=0x"));
        assert!(chk_out.contains("map_crc32=0x"));

        // 3. `inspect --mermaid` emits valid write-only flowchart TD.
        let insp = run_bin(&["inspect", lmnk_str, "--mermaid"]);
        assert!(
            insp.status.success(),
            "inspect --mermaid {rel} failed: {}",
            String::from_utf8_lossy(&insp.stderr)
        );
        let mmd = String::from_utf8(insp.stdout).unwrap();
        assert!(
            mmd.starts_with("flowchart TD\n"),
            "expected flowchart TD header, got:\n{mmd}"
        );

        let stem = lmnk_path.file_stem().unwrap().to_str().unwrap();
        let pkg_unsigned = tmp.join(format!("{stem}_blake3.lmnkp"));
        let pkg_b3 = tmp.join(format!("{stem}_blake3_signed.lmnkp"));

        if has_local {
            // 4a. Triple hard-reject: pack without --detach-local MUST fail.
            let rejected = run_bin(&["pack", lmnk_str, "--out", pkg_unsigned.to_str().unwrap()]);
            assert!(
                !rejected.status.success(),
                "pack without --detach-local must fail for {rel}"
            );
            let err_text = String::from_utf8_lossy(&rejected.stderr);
            assert!(
                err_text.contains("local"),
                "expected local contamination reason, got: {err_text}"
            );

            // 4b. Pack with --detach-local (BLAKE3 unsigned) and verify.
            let packed_b3_unsigned = run_bin(&[
                "pack",
                lmnk_str,
                "--out",
                pkg_unsigned.to_str().unwrap(),
                "--detach-local",
                "--hash",
                "blake3",
            ]);
            assert!(
                packed_b3_unsigned.status.success(),
                "pack blake3 failed for {rel}: {}",
                String::from_utf8_lossy(&packed_b3_unsigned.stderr)
            );
        } else {
            // Pure portable blueprint packs cleanly without --detach-local.
            let packed_b3_unsigned = run_bin(&[
                "pack",
                lmnk_str,
                "--out",
                pkg_unsigned.to_str().unwrap(),
                "--hash",
                "blake3",
            ]);
            assert!(
                packed_b3_unsigned.status.success(),
                "portable pack blake3 failed for {rel}: {}",
                String::from_utf8_lossy(&packed_b3_unsigned.stderr)
            );
        }

        let ver_unsigned = run_bin(&["verify", pkg_unsigned.to_str().unwrap()]);
        assert!(
            ver_unsigned.status.success(),
            "verify blake3 failed for {rel}: {}",
            String::from_utf8_lossy(&ver_unsigned.stderr)
        );
        let ver_unsigned_out = String::from_utf8(ver_unsigned.stdout).unwrap();
        assert!(ver_unsigned_out.contains("trust=ContentHashVerified"));
        assert!(ver_unsigned_out.contains("hash=blake3"));

        // 5. Pack with default hash (BLAKE3) + Ed25519 signature and verify with matching & wrong keys.
        let mut pack_args = vec![
            "pack",
            lmnk_str,
            "--out",
            pkg_b3.to_str().unwrap(),
            "--sign-key",
            secret_key.to_str().unwrap(),
        ];
        if has_local {
            pack_args.push("--detach-local");
        }
        let packed_b3 = run_bin(&pack_args);
        assert!(
            packed_b3.status.success(),
            "pack blake3 signed failed for {rel}: {}",
            String::from_utf8_lossy(&packed_b3.stderr)
        );

        let ver_sig = run_bin(&[
            "verify",
            pkg_b3.to_str().unwrap(),
            "--pubkey",
            public_key.to_str().unwrap(),
        ]);
        assert!(
            ver_sig.status.success(),
            "verify signed failed for {rel}: {}",
            String::from_utf8_lossy(&ver_sig.stderr)
        );
        let ver_sig_out = String::from_utf8(ver_sig.stdout).unwrap();
        assert!(ver_sig_out.contains("trust=SignatureVerified"));
        assert!(ver_sig_out.contains("hash=blake3"));

        // Wrong verifying public key must fail closed.
        let ver_wrong = run_bin(&[
            "verify",
            pkg_b3.to_str().unwrap(),
            "--pubkey",
            wrong_public.to_str().unwrap(),
        ]);
        assert!(
            !ver_wrong.status.success(),
            "wrong public key unexpectedly passed for {rel}"
        );
    }

    // 6. Tampered `.lmnkp` must fail verification closed.
    let tampered = tmp.join("composite_demo_tampered.lmnkp");
    let mut raw = fs::read(tmp.join("composite_demo_blake3_signed.lmnkp")).unwrap();
    let mid = raw.len() / 2;
    raw[mid] ^= 0xFF;
    fs::write(&tampered, &raw).unwrap();
    let ver_tampered = run_bin(&[
        "verify",
        tampered.to_str().unwrap(),
        "--pubkey",
        public_key.to_str().unwrap(),
    ]);
    assert!(
        !ver_tampered.status.success(),
        "tampered .lmnkp unexpectedly passed verification"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_packs_and_verifies_immutable_blake3_resource_and_rejects_mismatch() {
    let tmp = fresh_temp_dir("immutable_res");
    let assets_dir = tmp.join("assets");
    fs::create_dir_all(&assets_dir).unwrap();
    let payload = b"immutable-reference-knowledge-blob-v0.7";
    fs::write(assets_dir.join("ref.bin"), payload).unwrap();
    let b3_hex = digest_to_hex(&compute_blake3_bytes(payload));

    let lmnk_path = tmp.join("with_resource.lmnk");
    let spec_src = format!(
        "// name: with_resource.lmnk\n\
         // SPDX-License-Identifier: MIT OR Apache-2.0\n\n\
         lmnk 1.0\n\n\
         resource ref_blob {{\n\
             path = \"assets/ref.bin\"\n\
             blake3 = \"{b3_hex}\"\n\
         }}\n\n\
         space root_hub {{\n\
             role = anchor\n\
             uses = ref_blob\n\
         }}\n"
    );
    fs::write(&lmnk_path, spec_src).unwrap();

    let out_pkg = tmp.join("with_resource.lmnkp");
    let sk = tmp.join("res.key");
    let pk = tmp.join("res.pub");
    let kg_res = run_bin(&[
        "keygen",
        "--secret",
        sk.to_str().unwrap(),
        "--public",
        pk.to_str().unwrap(),
    ]);
    assert_exit_code("immutable resource keygen", &kg_res, 0);

    let packed = run_bin(&[
        "pack",
        lmnk_path.to_str().unwrap(),
        "--out",
        out_pkg.to_str().unwrap(),
        "--hash",
        "blake3",
        "--sign-key",
        sk.to_str().unwrap(),
    ]);
    assert!(
        packed.status.success(),
        "pack with immutable resource failed: {}",
        String::from_utf8_lossy(&packed.stderr)
    );

    let verified = run_bin(&[
        "verify",
        out_pkg.to_str().unwrap(),
        "--pubkey",
        pk.to_str().unwrap(),
    ]);
    assert!(
        verified.status.success(),
        "verify with immutable resource failed: {}",
        String::from_utf8_lossy(&verified.stderr)
    );
    let ver_out = String::from_utf8(verified.stdout).unwrap();
    assert!(ver_out.contains("resources=1"));
    assert!(ver_out.contains("trust=SignatureVerified"));

    // Mutate resource on disk so digest no longer matches declaration -> pack must fail closed.
    fs::write(assets_dir.join("ref.bin"), b"corrupted-resource-bytes").unwrap();
    let bad_pack = run_bin(&[
        "pack",
        lmnk_path.to_str().unwrap(),
        "--out",
        tmp.join("should_fail.lmnkp").to_str().unwrap(),
        "--hash",
        "blake3",
    ]);
    assert!(
        !bad_pack.status.success(),
        "pack unexpectedly accepted mismatched resource digest"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[cfg(windows)]
fn os_specific_alias_pairs(abs_key: &Path) -> Vec<(String, String)> {
    let abs_str = abs_key.to_str().unwrap();
    let verbatim = format!(r"\\?\{}", abs_str.replace('/', "\\"));
    vec![
        ("Key.key".to_string(), "key.key".to_string()),
        ("nested/Key.key".to_string(), "nested/key.key".to_string()),
        (verbatim, abs_str.to_string()),
    ]
}

#[cfg(target_os = "macos")]
fn os_specific_alias_pairs(_abs_key: &Path) -> Vec<(String, String)> {
    vec![
        ("Key.key".to_string(), "key.key".to_string()),
        ("nested/Key.key".to_string(), "nested/key.key".to_string()),
    ]
}

#[cfg(not(any(windows, target_os = "macos")))]
fn os_specific_alias_pairs(_abs_key: &Path) -> Vec<(String, String)> {
    Vec::new()
}

#[test]
fn cli_keygen_rejects_aliased_secret_and_public_paths_without_creating_files() {
    let tmp = fresh_temp_dir("keygen_alias_guard");
    let run_in_tmp = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_liminika"))
            .current_dir(&tmp)
            .args(args)
            .output()
            .expect("spawn liminika binary")
    };

    let abs_key = tmp.join("k.key");

    // 1. Relative/dot/parent/absolute and non-existent nested parent aliases must all be rejected
    //    before generating keys or creating directories.
    let mut alias_pairs: Vec<(String, String)> = vec![
        ("./k.key".to_string(), "k.key".to_string()),
        ("sub/../k.key".to_string(), "k.key".to_string()),
        ("k.key".to_string(), abs_key.to_str().unwrap().to_string()),
        (
            "nested/dir/k.key".to_string(),
            "nested/other/../dir/k.key".to_string(),
        ),
    ];
    alias_pairs.extend(os_specific_alias_pairs(&abs_key));

    for (sec, pubp) in &alias_pairs {
        let out = run_in_tmp(&["keygen", "--secret", sec, "--public", pubp]);
        assert!(
            !out.status.success(),
            "expected keygen to reject aliased paths `{sec}` vs `{pubp}`"
        );
    }
    assert!(
        !abs_key.exists() && !tmp.join("nested").exists(),
        "rejected keygen calls must not create key files or parent directories"
    );

    // 2. Asymmetric existing vs non-existing case-folding alias on Windows/macOS.
    #[cfg(any(windows, target_os = "macos"))]
    {
        let existing = tmp.join("Existing.key");
        fs::write(&existing, b"keep-me").unwrap();
        let out = run_in_tmp(&[
            "keygen",
            "--secret",
            "existing.key",
            "--public",
            "sub/../Existing.key",
        ]);
        assert!(
            !out.status.success(),
            "expected keygen to reject asymmetric existing/non-existing case alias"
        );
        assert_eq!(fs::read(&existing).unwrap(), b"keep-me");
    }

    // 3. Unix symlink alias pointing to the same target must also be rejected.
    #[cfg(unix)]
    {
        let target = tmp.join("real.key");
        fs::write(&target, b"keep-unix").unwrap();
        let link = tmp.join("alias.key");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let out = run_in_tmp(&["keygen", "--secret", "real.key", "--public", "alias.key"]);
        assert!(
            !out.status.success(),
            "expected keygen to reject Unix symlink alias"
        );
        assert_eq!(fs::read(&target).unwrap(), b"keep-unix");
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_keygen_overwrite_guard_exit_codes_and_json_zero_host_path_leak() {
    let tmp = fresh_temp_dir("HOST_DIR_CANARY_C3");
    let dir_canary = "HOST_DIR_CANARY_C3";
    let tmp_str = tmp.to_string_lossy().to_string();

    let assert_no_host_path = |label: &str, out: &Output| {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        for (stream_name, text) in [("stdout", stdout.as_ref()), ("stderr", stderr.as_ref())] {
            assert!(
                !text.contains(dir_canary) && !text.contains(&tmp_str),
                "{label} ({stream_name}) leaked host path directory `{dir_canary}`:\n{text}"
            );
            assert!(
                !text.contains(":\\") && !text.contains(":/"),
                "{label} ({stream_name}) leaked drive/scheme prefix:\n{text}"
            );
        }
    };

    // 1. Keygen creates pair, never prints secret hex, refuses overwrite without --force,
    //    and overwrites regular files cleanly with --force.
    let sk = tmp.join("guarded.key");
    let pk = tmp.join("guarded.pub");
    let kg1 = run_bin(&[
        "keygen",
        "--secret",
        sk.to_str().unwrap(),
        "--public",
        pk.to_str().unwrap(),
        "--json",
    ]);
    assert_exit_code("keygen --json", &kg1, 0);
    assert_no_host_path("keygen --json", &kg1);
    let sk_bytes_1 = fs::read(&sk).unwrap();
    assert_eq!(sk_bytes_1.len(), 32);
    let sk_hex_1 = digest_to_hex(&sk_bytes_1.as_slice().try_into().unwrap());
    let kg1_stdout = String::from_utf8(kg1.stdout.clone()).unwrap();
    let kg1_stderr = String::from_utf8(kg1.stderr.clone()).unwrap();
    assert!(!kg1_stdout.contains(&sk_hex_1) && !kg1_stderr.contains(&sk_hex_1));
    assert!(kg1_stdout.contains("\"secret_name\": \"guarded.key\""));
    assert!(kg1_stdout.contains("\"public_name\": \"guarded.pub\""));

    let kg_refuse = run_bin(&[
        "keygen",
        "--secret",
        sk.to_str().unwrap(),
        "--public",
        pk.to_str().unwrap(),
        "--json",
    ]);
    assert_exit_code("keygen refuse --json", &kg_refuse, 1);
    assert_no_host_path("keygen refuse --json", &kg_refuse);
    assert_eq!(fs::read(&sk).unwrap(), sk_bytes_1);
    let refuse_stdout = String::from_utf8(kg_refuse.stdout).unwrap();
    assert!(refuse_stdout.contains("\"ok\": false"));
    assert!(refuse_stdout.contains("\"error_code\": \"io_error\""));

    let kg_force = run_bin(&[
        "keygen",
        "--secret",
        sk.to_str().unwrap(),
        "--public",
        pk.to_str().unwrap(),
        "--force",
        "--json",
    ]);
    assert_exit_code("keygen --force --json", &kg_force, 0);
    assert_no_host_path("keygen --force --json", &kg_force);
    assert_ne!(fs::read(&sk).unwrap(), sk_bytes_1);

    // 2. All 6 subcommands in --json success mode emit zero host paths.
    let starter = tmp.join("agent_c3.lmnk");
    let pkg = tmp.join("agent_c3.lmnkp");

    let init_res = run_bin(&["init", starter.to_str().unwrap(), "--json"]);
    assert_exit_code("init --json", &init_res, 0);
    assert_no_host_path("init --json", &init_res);
    assert!(String::from_utf8_lossy(&init_res.stdout).contains("\"target\": \"agent_c3.lmnk\""));

    let check_res = run_bin(&["check", starter.to_str().unwrap(), "--json"]);
    assert_exit_code("check --json", &check_res, 0);
    assert_no_host_path("check --json", &check_res);

    let inspect_res = run_bin(&["inspect", starter.to_str().unwrap(), "--mermaid", "--json"]);
    assert_exit_code("inspect --json", &inspect_res, 0);
    assert_no_host_path("inspect --json", &inspect_res);
    assert!(String::from_utf8_lossy(&inspect_res.stdout).contains("\"mermaid\":"));

    // Pack without --detach-local on starter (which has local_only) -> exit code 3 + zero host paths.
    let pack_policy_fail = run_bin(&[
        "pack",
        starter.to_str().unwrap(),
        "--out",
        pkg.to_str().unwrap(),
        "--json",
    ]);
    assert_exit_code("pack policy fail --json", &pack_policy_fail, 3);
    assert_no_host_path("pack policy fail --json", &pack_policy_fail);
    assert!(
        String::from_utf8_lossy(&pack_policy_fail.stdout)
            .contains("\"error_code\": \"package_local_contamination\"")
    );

    let pack_ok = run_bin(&[
        "pack",
        starter.to_str().unwrap(),
        "--out",
        pkg.to_str().unwrap(),
        "--detach-local",
        "--sign-key",
        sk.to_str().unwrap(),
        "--json",
    ]);
    assert_exit_code("pack --json", &pack_ok, 0);
    assert_no_host_path("pack --json", &pack_ok);

    let ver_ok = run_bin(&[
        "verify",
        pkg.to_str().unwrap(),
        "--pubkey",
        pk.to_str().unwrap(),
        "--json",
    ]);
    assert_exit_code("verify --json", &ver_ok, 0);
    assert_no_host_path("verify --json", &ver_ok);
    assert!(String::from_utf8_lossy(&ver_ok.stdout).contains("\"target\": \"agent_c3.lmnkp\""));

    let sim_ok = run_bin(&[
        "verify",
        starter.to_str().unwrap(),
        "--simulate",
        "--steps",
        "12",
        "--json",
    ]);
    assert_exit_code("verify --simulate --json", &sim_ok, 0);
    assert_no_host_path("verify --simulate --json", &sim_ok);
    assert!(String::from_utf8_lossy(&sim_ok.stdout).contains("\"target\": \"agent_c3.lmnk\""));

    // 3. Exit code contract: 1 (I/O / parse), 2 (usage), 3 (policy / integrity / path guard).
    let missing_io = run_bin(&["check", tmp.join("nope.lmnk").to_str().unwrap(), "--json"]);
    assert_exit_code("missing io --json", &missing_io, 1);
    assert_no_host_path("missing io --json", &missing_io);

    let bad_usage = run_bin(&["verify", pkg.to_str().unwrap(), "--steps", "8", "--json"]);
    assert_exit_code("usage error --json", &bad_usage, 2);
    assert_no_host_path("usage error --json", &bad_usage);

    let wrong_sk = tmp.join("wrong2.key");
    let wrong_pk = tmp.join("wrong2.pub");
    let wrong_kg = run_bin(&[
        "keygen",
        "--secret",
        wrong_sk.to_str().unwrap(),
        "--public",
        wrong_pk.to_str().unwrap(),
    ]);
    assert_exit_code("wrong keygen", &wrong_kg, 0);
    let sig_fail = run_bin(&[
        "verify",
        pkg.to_str().unwrap(),
        "--pubkey",
        wrong_pk.to_str().unwrap(),
        "--json",
    ]);
    assert_exit_code("verify bad sig --json", &sig_fail, 3);
    assert_no_host_path("verify bad sig --json", &sig_fail);

    let path_guard_fail = run_bin(&["check", "", "--json"]);
    assert_exit_code("path guard --json", &path_guard_fail, 3);
    assert_no_host_path("path guard --json", &path_guard_fail);

    // 4. Unix symlink target must be rejected by keygen even with --force.
    #[cfg(unix)]
    {
        let victim = tmp.join("victim.txt");
        fs::write(&victim, b"untouched").unwrap();
        let sym_sk = tmp.join("sym.key");
        let fresh_pk = tmp.join("fresh.pub");
        std::os::unix::fs::symlink(&victim, &sym_sk).unwrap();
        let sym_res = run_bin(&[
            "keygen",
            "--secret",
            sym_sk.to_str().unwrap(),
            "--public",
            fresh_pk.to_str().unwrap(),
            "--force",
            "--json",
        ]);
        assert_exit_code("keygen symlink --force --json", &sym_res, 3);
        assert_no_host_path("keygen symlink --force --json", &sym_res);
        assert_eq!(fs::read(&victim).unwrap(), b"untouched");
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_hash_computes_exact_blake3_and_rejects_missing_dir_and_symlink() {
    let tmp = fresh_temp_dir("hash_cmd");
    let asset = tmp.join("payload.bin");
    let bytes = b"liminika-blake3-hash-subcommand-payload";
    fs::write(&asset, bytes).expect("write payload");
    let expected = format!("{}\n", digest_to_hex(&compute_blake3_bytes(bytes)));

    // 1. Happy path: exact 64 lowercase hex chars + LF only.
    let ok = run_bin(&["hash", asset.to_str().unwrap()]);
    assert_exit_code("hash payload", &ok, 0);
    let stdout = String::from_utf8(ok.stdout).expect("utf8 stdout");
    assert_eq!(stdout, expected);
    assert_eq!(stdout.len(), 65);
    assert!(stdout.ends_with('\n'));
    assert!(!stdout.ends_with("\r\n"));

    // 2. Missing file -> non-zero exit code 1.
    let missing = run_bin(&["hash", tmp.join("does_not_exist.bin").to_str().unwrap()]);
    assert_exit_code("hash missing file", &missing, 1);

    // 3. Non-regular directory target -> rejected fail-closed.
    let dir_res = run_bin(&["hash", tmp.to_str().unwrap()]);
    assert!(
        !dir_res.status.success(),
        "hash directory unexpectedly succeeded: stdout={:?} stderr={:?}",
        String::from_utf8_lossy(&dir_res.stdout),
        String::from_utf8_lossy(&dir_res.stderr),
    );

    // 4. Empty path -> PathGuard exit code 3.
    let empty_res = run_bin(&["hash", ""]);
    assert_exit_code("hash empty path", &empty_res, 3);

    // 5. Unix symlink -> rejected fail-closed by read_bounded_file O_NOFOLLOW.
    #[cfg(unix)]
    {
        let sym = tmp.join("link.bin");
        std::os::unix::fs::symlink(&asset, &sym).expect("create symlink");
        let sym_res = run_bin(&["hash", sym.to_str().unwrap()]);
        assert!(!sym_res.status.success());
    }

    let _ = fs::remove_dir_all(&tmp);
}
