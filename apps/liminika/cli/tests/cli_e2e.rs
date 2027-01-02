// name: apps/liminika/cli/tests/cli_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end integration tests invoking the compiled `liminika` binary across all
//! example `.lmnk` blueprints (`check`, `pack`, `verify`, `inspect --mermaid`, `keygen`).

use std::collections::hash_map::RandomState;
use std::fs;
use std::hash::BuildHasher as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use liminika_cli::{
    SimEvent, SimEventKind, SimulationViolationKind, ddmin_minimize, format_simulation_report_json,
    format_simulation_report_text, simulate_blueprint_events, simulate_lmnk_source,
};
use liminika_kit::verify_package_public_seal_bytes;
use liminika_platform_crypto::{AuditedCryptoProvider, compute_blake3_bytes};
use liminika_runtime::{
    HashScheme, IntegrityPolicy, LMNKP_ENTRY_SOURCE, LmnkPackageBuilder, compile_spec_to_blueprint,
    default_runtime_bounds, default_runtime_residual, digest_to_hex,
    pack_lmnk_bytes_to_lmnkp_with_port,
};
use liminika_spec::parse_and_validate_lmnk;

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
    let salt = RandomState::new().hash_one((pid, seq, std::thread::current().id(), label));
    let dir =
        std::env::temp_dir().join(format!("liminika_cli_e2e_{label}_{pid}_{seq}_{salt:016x}"));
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
        let chk_crc = chk_out
            .split_whitespace()
            .find(|t| t.starts_with("public_base_crc32=0x"))
            .expect("check output public_base_crc32");
        assert!(
            ver_unsigned_out.contains(chk_crc),
            "verify public_base_crc32 must match check ({chk_crc}) for {rel}: {ver_unsigned_out}"
        );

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
    let payload = b"immutable-reference-knowledge-blob-v1";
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
    let sk_hex_1 = digest_to_hex(sk_bytes_1.as_slice());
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

    // 1. Happy path: exact 64 lowercase hex chars + LF only, plus `--json` structured mode.
    let ok = run_bin(&["hash", asset.to_str().unwrap()]);
    assert_exit_code("hash payload", &ok, 0);
    let stdout = String::from_utf8(ok.stdout).expect("utf8 stdout");
    assert_eq!(stdout, expected);
    assert_eq!(stdout.len(), 65);
    assert!(stdout.ends_with('\n'));
    assert!(!stdout.ends_with("\r\n"));

    let ok_json = run_bin(&["hash", asset.to_str().unwrap(), "--json"]);
    assert_exit_code("hash payload --json", &ok_json, 0);
    let json_stdout = String::from_utf8(ok_json.stdout).expect("utf8 json stdout");
    assert!(json_stdout.contains("\"ok\": true"));
    assert!(json_stdout.contains("\"hash\": \"blake3\""));
    assert!(json_stdout.contains(&format!("\"digest\": \"{}\"", expected.trim())));
    assert!(!json_stdout.contains(":\\") && !json_stdout.contains(":/"));

    // Duplicate --json flag and duplicate verify flags must fail closed with usage exit code 2.
    let dup_hash = run_bin(&["hash", asset.to_str().unwrap(), "--json", "--json"]);
    assert_exit_code("hash duplicate --json", &dup_hash, 2);
    let conf_pubkey = run_bin(&[
        "verify",
        "--pubkey",
        asset.to_str().unwrap(),
        "--conformance",
        "--json",
    ]);
    assert_exit_code("verify --pubkey --conformance", &conf_pubkey, 2);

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

#[test]
fn cli_init_pack_and_verify_simulate_e2e_text_and_json() {
    let tmp = fresh_temp_dir("init_sim");
    let starter = tmp.join("my_agent.lmnk");
    let pkg = tmp.join("my_agent.lmnkp");

    // 1. `liminika init` creates a valid starter .lmnk and refuses overwrite without --force.
    let init_ok = run_bin(&["init", starter.to_str().unwrap()]);
    assert_exit_code("init", &init_ok, 0);
    let init_out = String::from_utf8(init_ok.stdout).unwrap();
    assert!(init_out.contains("INITIALIZED ") && init_out.contains("spaces=3"));
    assert!(
        !run_bin(&["init", starter.to_str().unwrap()])
            .status
            .success()
    );
    assert_exit_code(
        "init --force",
        &run_bin(&["init", starter.to_str().unwrap(), "--force"]),
        0,
    );

    // 2. `liminika verify <starter.lmnk> --simulate` passes in text and JSON modes.
    let sim_txt = run_bin(&[
        "verify",
        starter.to_str().unwrap(),
        "--simulate",
        "--steps",
        "24",
    ]);
    assert_exit_code("verify --simulate", &sim_txt, 0);
    let txt_out = String::from_utf8(sim_txt.stdout).unwrap();
    assert!(
        txt_out.contains("SIM_PASS ")
            && txt_out.contains("spaces=3 (public=2 local=1)")
            && txt_out.contains("overlay_probes=")
    );

    let sim_json = run_bin(&[
        "verify",
        starter.to_str().unwrap(),
        "--simulate",
        "--steps",
        "20",
        "--json",
    ]);
    assert_exit_code("verify --simulate --json", &sim_json, 0);
    let json_out = String::from_utf8(sim_json.stdout).unwrap();
    assert!(
        json_out.contains("\"passed\": true")
            && json_out.contains("\"public_spaces\": 2")
            && json_out.contains("\"local_spaces\": 1")
            && json_out.contains("\"minimal_counterexample\": []")
    );

    // 3. Pack starter with --detach-local and verify .lmnkp with --simulate (public seal + sim).
    assert_exit_code(
        "pack --detach-local",
        &run_bin(&[
            "pack",
            starter.to_str().unwrap(),
            "--out",
            pkg.to_str().unwrap(),
            "--detach-local",
        ]),
        0,
    );
    let pkg_sim = run_bin(&["verify", pkg.to_str().unwrap(), "--simulate", "--json"]);
    assert_exit_code("verify .lmnkp --simulate --json", &pkg_sim, 0);
    let pkg_json = String::from_utf8(pkg_sim.stdout).unwrap();
    assert!(
        pkg_json.contains("\"passed\": true")
            && pkg_json.contains("\"local_spaces\": 0")
            && pkg_json.contains("\"public_seal\": {")
            && pkg_json.contains("\"violation\": null")
    );

    // 4. All repository example .lmnk blueprints pass bounded simulation cleanly.
    let root = repo_root();
    for rel in [
        "examples/spec/composite_demo.lmnk",
        "examples/spec/dialogue_space.lmnk",
        "examples/spec/hierarchy_timescale.lmnk",
    ] {
        let p = root.join(rel);
        let res = run_bin(&["verify", p.to_str().unwrap(), "--simulate", "--steps", "20"]);
        assert_exit_code(rel, &res, 0);
    }
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_verify_simulate_ddmin_shrinks_real_unfold_fault_to_minimal_counterexample() {
    let tmp = fresh_temp_dir("ddmin_fault");
    let fault_lmnk = tmp.join("unfold_fault.lmnk");
    let faulty_spec = "// name: unfold_fault.lmnk\n\
// SPDX-License-Identifier: MIT OR Apache-2.0\n\
\n\
lmnk 1.0\n\
\n\
space parent_hub {\n\
    role = anchor\n\
    sig_hint = 0x10203040\n\
\n\
    port p0 { slot = 0 role = anchor tags = pinned_guard restrict = pinned }\n\
    port p1 { slot = 1 role = subspace }\n\
    port p2 { slot = 2 role = subspace tags = egress_sink }\n\
    port p3 { slot = 3 role = subspace }\n\
\n\
    lane egress_lane {\n\
        ports = p0 | p1 | p2\n\
        required = p0 | p2\n\
        bypass_ok = true\n\
        egress_path = true\n\
    }\n\
}\n\
\n\
space narrow_child {\n\
    parents = parent_hub:p1\n\
    role = subspace | temporal\n\
    sig_hint = 0x10203040\n\
    port c0 { slot = 0 role = anchor tags = pinned_guard restrict = pinned }\n\
    port c1 { slot = 1 role = temporal }\n\
}\n";
    fs::write(&fault_lmnk, faulty_spec).expect("write faulty lmnk");

    let res = run_bin(&[
        "verify",
        fault_lmnk.to_str().unwrap(),
        "--simulate",
        "--steps",
        "16",
        "--json",
    ]);
    assert_exit_code("verify --simulate unfold fault", &res, 3);
    let stdout = String::from_utf8(res.stdout).unwrap();
    assert!(
        stdout.contains("\"passed\": false")
            && stdout.contains("\"kind\": \"kernel_fault\"")
            && stdout.contains("\"original_trace_len\": 16")
    );

    let report = simulate_lmnk_source(faulty_spec, "unfold_fault.lmnk", 16).expect("compile");
    assert!(!report.passed && report.original_trace_len == 16);
    assert_eq!(
        report.violation.as_ref().map(|v| v.kind),
        Some(SimulationViolationKind::KernelFault)
    );
    assert_eq!(report.minimal_counterexample.len(), 1);
    assert!(report.ddmin_evaluations > 0);

    let doc = parse_and_validate_lmnk(faulty_spec).unwrap();
    let bp = compile_spec_to_blueprint(
        &doc,
        "unfold_fault.lmnk",
        default_runtime_bounds(),
        default_runtime_residual(),
    )
    .unwrap();
    let repro = simulate_blueprint_events(&bp, &report.minimal_counterexample).unwrap();
    assert!(!repro.passed);
    assert_eq!(
        repro.violation.as_ref().map(|v| v.kind),
        Some(SimulationViolationKind::KernelFault)
    );

    let txt = format_simulation_report_text("unfold_fault.lmnk", &report);
    assert!(txt.contains("SIM_FAIL") && txt.contains("counterexample step="));
    let js = format_simulation_report_json("unfold_fault.lmnk", &report);
    assert!(js.contains("\"minimal_counterexample\": ["));

    let trace: Vec<SimEvent> = (0..24)
        .map(|i| SimEvent {
            step_index: i,
            space_index: i % 3,
            kind: SimEventKind::PublicNominal,
            conflict_q7: 0,
        })
        .collect();
    let (shrunk, evals) = ddmin_minimize(&trace, 256, |sub| {
        sub.iter().any(|e| e.step_index == 7) && sub.iter().any(|e| e.step_index == 19)
    });
    assert!(evals > 0 && shrunk.len() == 2);
    assert_eq!((shrunk[0].step_index, shrunk[1].step_index), (7, 19));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn lmnkp_public_seal_rejects_host_path_fragment_and_passes_clean_package() {
    let tmp = fresh_temp_dir("public_seal");
    let clean_spec = "// name: clean.lmnk\n// SPDX-License-Identifier: MIT OR Apache-2.0\n\
                      lmnk 1.0\nspace pub_root { role = anchor }\n";

    let clean_bytes = pack_lmnk_bytes_to_lmnkp_with_port(
        clean_spec,
        &[],
        false,
        HashScheme::Blake3,
        &AuditedCryptoProvider,
        None,
    )
    .expect("pack clean bytes");
    let clean_seal =
        verify_package_public_seal_bytes(&clean_bytes, &IntegrityPolicy::RequireContentHash)
            .expect("verify clean bytes");
    assert!(clean_seal.passed && clean_seal.violation.is_none() && clean_seal.checked_entries == 2);

    let tainted_spec = "// name: clean.lmnk\n\
                        // SPDX-License-Identifier: MIT OR Apache-2.0\n\
                        // leaked host hint: C:\\Users\\alice\\confined_private\n\
                        lmnk 1.0\n\
                        space pub_root { role = anchor }\n";
    let mut builder = LmnkPackageBuilder::new();
    builder
        .add_entry(LMNKP_ENTRY_SOURCE, tainted_spec.as_bytes().to_vec(), false)
        .expect("add source");
    let tainted_bytes = builder
        .build_sealed_with_port(HashScheme::Blake3, &AuditedCryptoProvider, None)
        .expect("build tainted package");

    let tainted_seal =
        verify_package_public_seal_bytes(&tainted_bytes, &IntegrityPolicy::RequireContentHash)
            .expect("package integrity ok before seal");
    assert!(!tainted_seal.passed);
    assert!(
        tainted_seal
            .violation
            .as_deref()
            .is_some_and(|v| v.contains("host path fragment"))
    );

    let tainted_path = tmp.join("tainted_seal.lmnkp");
    fs::write(&tainted_path, &tainted_bytes).expect("write tainted pkg");
    let cli_res = run_bin(&[
        "verify",
        tainted_path.to_str().unwrap(),
        "--simulate",
        "--json",
    ]);
    assert_exit_code("tainted public seal", &cli_res, 3);
    let cli_json = String::from_utf8(cli_res.stdout).unwrap();
    assert!(
        cli_json.contains("\"passed\": false")
            && cli_json.contains("\"kind\": \"public_seal_contamination\"")
    );

    let mut extra_builder = LmnkPackageBuilder::new();
    extra_builder
        .add_entry(LMNKP_ENTRY_SOURCE, clean_spec.as_bytes().to_vec(), false)
        .expect("source");
    extra_builder
        .add_entry("notes/extra_blob.txt", b"unexpected".to_vec(), false)
        .expect("extra entry");
    let extra_bytes = extra_builder
        .build_sealed_with_port(HashScheme::Blake3, &AuditedCryptoProvider, None)
        .expect("build extra pkg");
    let extra_res =
        verify_package_public_seal_bytes(&extra_bytes, &IntegrityPolicy::RequireContentHash);
    assert!(extra_res.is_err() || !extra_res.as_ref().unwrap().passed);

    for frag in [
        "c:\\users\\bob\\confined",
        "\\\\fileserver\\share\\secret",
        "/etc/passwd",
        "/var/private/state",
    ] {
        let spec = format!(
            "// name: clean.lmnk\n// SPDX-License-Identifier: MIT OR Apache-2.0\n\
             // hint: {frag}\nlmnk 1.0\nspace pub_root {{ role = anchor }}\n"
        );
        let mut b = LmnkPackageBuilder::new();
        b.add_entry(LMNKP_ENTRY_SOURCE, spec.into_bytes(), false)
            .expect("source");
        let pkg = b
            .build_sealed_with_port(HashScheme::Blake3, &AuditedCryptoProvider, None)
            .expect("build");
        let seal = verify_package_public_seal_bytes(&pkg, &IntegrityPolicy::RequireContentHash)
            .expect("seal check");
        assert!(!seal.passed, "host path fragment `{frag}` must fail seal");
    }

    let mut legacy_builder = LmnkPackageBuilder::new();
    legacy_builder
        .add_entry("metadata.json", b"{\"format\":\"legacy\"}".to_vec(), false)
        .expect("legacy json");
    legacy_builder
        .add_entry(LMNKP_ENTRY_SOURCE, clean_spec.as_bytes().to_vec(), false)
        .expect("source");
    let legacy_pkg = legacy_builder
        .build_sealed_with_port(HashScheme::Blake3, &AuditedCryptoProvider, None)
        .expect("build");
    assert!(
        verify_package_public_seal_bytes(&legacy_pkg, &IntegrityPolicy::RequireContentHash)
            .is_err()
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_verify_simulate_map_pass_fail_usage_and_multi_parent_e2e() {
    let tmp = fresh_temp_dir("HOST_MAP_CANARY");
    let mp_path = repo_root().join("examples/spec/multi_parent_dag.lmnk");

    let ok_json = run_bin(&[
        "verify",
        mp_path.to_str().unwrap(),
        "--simulate",
        "--map",
        "--steps",
        "12",
        "--json",
    ]);
    assert_exit_code("verify --simulate --map --json", &ok_json, 0);
    let ok_json_str = String::from_utf8(ok_json.stdout).unwrap();
    assert!(
        ok_json_str.contains("\"passed\": true")
            && ok_json_str.contains("\"first_divergence_cell\": null")
            && ok_json_str.contains("\"required_parent_mask\": \"0x01\"")
            && !ok_json_str.contains("HOST_MAP_CANARY")
            && !ok_json_str.contains(":\\")
    );

    let ok_text = run_bin(&[
        "verify",
        mp_path.to_str().unwrap(),
        "--simulate",
        "--map",
        "--steps",
        "12",
    ]);
    assert_exit_code("verify --simulate --map", &ok_text, 0);
    let ok_text_str = String::from_utf8(ok_text.stdout).unwrap();
    assert!(ok_text_str.contains("flowchart TD") && ok_text_str.contains("verify_map passed=true"));

    let faulty_spec = "// name: faulty_map.lmnk\n\
// SPDX-License-Identifier: MIT OR Apache-2.0\n\
\n\
lmnk 1.0\n\
\n\
space root_parent {\n\
    role = anchor\n\
    sig_hint = 0x10203040\n\
    port p0 { slot = 0 role = anchor tags = pinned_guard restrict = pinned }\n\
    port p1 { slot = 1 role = subspace }\n\
    port p2 { slot = 2 role = subspace tags = egress_sink }\n\
    port p3 { slot = 3 role = subspace }\n\
    lane egress_lane {\n\
        ports = p0 | p1 | p2\n\
        required = p0 | p2\n\
        bypass_ok = true\n\
        egress_path = true\n\
    }\n\
}\n\
\n\
space narrow_child {\n\
    parents = root_parent:p1\n\
    role = subspace | temporal\n\
    sig_hint = 0x10203040\n\
    port c0 { slot = 0 role = anchor tags = pinned_guard restrict = pinned }\n\
    port c1 { slot = 1 role = temporal }\n\
}\n";
    let faulty_path = tmp.join("faulty_map.lmnk");
    fs::write(&faulty_path, faulty_spec).expect("write faulty");

    let fail_json = run_bin(&[
        "verify",
        faulty_path.to_str().unwrap(),
        "--simulate",
        "--map",
        "--steps",
        "16",
        "--json",
    ]);
    assert_exit_code("fail map --json", &fail_json, 3);
    let fail_json_str = String::from_utf8(fail_json.stdout).unwrap();
    assert!(
        fail_json_str.contains("\"passed\": false")
            && !fail_json_str.contains("\"first_divergence_cell\": null")
            && fail_json_str.contains("\"probes_executed\":")
            && !fail_json_str.contains("HOST_MAP_CANARY")
    );

    let fail_text = run_bin(&[
        "verify",
        faulty_path.to_str().unwrap(),
        "--simulate",
        "--map",
        "--steps",
        "16",
    ]);
    assert_exit_code("fail map text", &fail_text, 3);
    let fail_text_str = String::from_utf8(fail_text.stdout).unwrap();
    assert!(fail_text_str.contains("flowchart TD") && fail_text_str.contains("[FIRST_DIVERGENCE]"));

    assert_exit_code(
        "map without simulate",
        &run_bin(&["verify", mp_path.to_str().unwrap(), "--map", "--json"]),
        2,
    );
    assert_exit_code(
        "duplicate --map",
        &run_bin(&[
            "verify",
            mp_path.to_str().unwrap(),
            "--simulate",
            "--map",
            "--map",
            "--json",
        ]),
        2,
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn all_example_lmnk_specs_execute_inside_runtime_and_verify_hierarchy_timescale() {
    use liminika_runtime::{
        AbsenceClockMode, DecayUnitSec, KernelInput, LACUNA_CODE_EXTERIOR, LACUNA_CODE_INTERIOR,
        LogicalEpoch, MapFilter, NoopStateStore, Runtime, ScopeFrame, ScopeMasks, SpaceId,
        StaticTelemetrySource, StepBudget, StepRequest, TelemetryScope, WallClockSec,
        compile_lmnk_source_to_graph, default_runtime_bounds, default_runtime_residual,
    };

    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .expect("workspace root");
    let origin = WallClockSec::new(1_700_000_000);
    let telemetry = StaticTelemetrySource::new([2_000, 2_000]);

    let mut saw_hierarchy_timescale = false;
    for rel in [
        "examples/spec/composite_demo.lmnk",
        "examples/spec/dialogue_space.lmnk",
        "examples/spec/hierarchy_timescale.lmnk",
    ] {
        let src = fs::read_to_string(root.join(rel)).expect("read example .lmnk");
        let (_doc, bp, _graph) = compile_lmnk_source_to_graph(
            &src,
            rel,
            default_runtime_bounds(),
            default_runtime_residual(),
        )
        .expect("compile example .lmnk");

        let mut rt = Runtime::new(
            &bp,
            Box::new(NoopStateStore::new()),
            8,
            DecayUnitSec::DISABLED,
            origin,
        )
        .expect("build Runtime from example .lmnk");

        let mut nominal_in = KernelInput::empty();
        nominal_in.scope = ScopeFrame::from_masks(ScopeMasks {
            focal: 0b01,
            read: 0b01,
            write: 0,
        });
        nominal_in.observations[0].locality_sig = 0x0A0B_0C0D;
        nominal_in.observations[0].lacuna_code = LACUNA_CODE_INTERIOR;
        nominal_in.observations[0].confidence_q7 = 100;
        let mut budget = StepBudget::new(4);
        let out = rt
            .step_space(
                StepRequest {
                    focus_id: SpaceId(0),
                    base_input: &nominal_in,
                    query_sig: 0x0A0B_0C0D,
                    telemetry: &telemetry,
                    hop_budget: &mut budget,
                    now_unix_sec: origin,
                },
                None,
            )
            .expect("step root in Runtime");
        assert_eq!(out.pulse.epoch_id, LogicalEpoch::new(1));

        if rel.ends_with("hierarchy_timescale.lmnk") {
            saw_hierarchy_timescale = true;
            let graph = rt.graph();
            assert_eq!(graph.len(), 4);
            assert_eq!(graph.node(SpaceId(0)).unwrap().depth, 0);
            assert_eq!(graph.node(SpaceId(1)).unwrap().depth, 1);
            assert_eq!(graph.node(SpaceId(2)).unwrap().depth, 2);
            assert_eq!(
                graph.node(SpaceId(2)).unwrap().absence_mode,
                AbsenceClockMode::ParentTurns(4)
            );
            assert_eq!(
                format!("{:?}", graph.node(SpaceId(3)).unwrap().temporal_kind),
                "Timeless"
            );
            assert_eq!(
                graph.node(SpaceId(3)).unwrap().absence_mode,
                AbsenceClockMode::DISABLED
            );
            assert_eq!(graph.cross_links(SpaceId(2)).len(), 1);
            assert_eq!(graph.cross_links(SpaceId(2))[0].target, SpaceId(3));

            let mut b_nominal = StepBudget::new(4);
            let fm_nominal = rt
                .step_space(
                    StepRequest {
                        focus_id: SpaceId(2),
                        base_input: &nominal_in,
                        query_sig: 0x2A2B_2C2D,
                        telemetry: &telemetry,
                        hop_budget: &mut b_nominal,
                        now_unix_sec: origin.saturating_add_sec(1),
                    },
                    None,
                )
                .expect("fast_monitor nominal");
            assert_eq!(fm_nominal.timeless_links_consulted, 0);
            assert_eq!(fm_nominal.pulse.epoch_id, LogicalEpoch::new(1));

            let mut prob_in = nominal_in;
            prob_in.scope = ScopeFrame::from_masks(ScopeMasks {
                focal: 0b11,
                read: 0b11,
                write: 0,
            });
            prob_in.observations[1].locality_sig = 0x3A3B_3C3D;
            prob_in.observations[1].lacuna_code = LACUNA_CODE_EXTERIOR;
            prob_in.observations[1].conflict_q7 = 48;
            prob_in.observations[1].confidence_q7 = 96;
            let mut b_prob = StepBudget::new(4);
            let fm_prob = rt
                .step_space(
                    StepRequest {
                        focus_id: SpaceId(2),
                        base_input: &prob_in,
                        query_sig: 0x3A3B_3C3D,
                        telemetry: &telemetry,
                        hop_budget: &mut b_prob,
                        now_unix_sec: origin.saturating_add_sec(2),
                    },
                    None,
                )
                .expect("fast_monitor problem");
            assert_eq!(fm_prob.timeless_links_consulted, 1);
            assert_eq!(fm_prob.pulse.epoch_id, LogicalEpoch::new(2));
            let local_view = rt.whole_view(TelemetryScope::LocalInclusive);
            assert_eq!(
                local_view
                    .space_epoch_header(SpaceId(3))
                    .unwrap()
                    .local_epoch,
                LogicalEpoch::ZERO
            );

            let live_mmd = local_view.render_live_mermaid(MapFilter::All);
            assert!(live_mmd.contains("-.->"));
            assert!(live_mmd.contains("TIMELESS"));
        }
    }
    assert!(
        saw_hierarchy_timescale,
        "expected examples/spec/hierarchy_timescale.lmnk to be exercised"
    );
}
