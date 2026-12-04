// name: src/cli/tests/cli_e2e.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end integration tests invoking the compiled `liminika` binary across all `v0.7.0`
//! example `.lmnk` blueprints (`check`, `pack`, `verify`, `inspect --mermaid`, `keygen`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use liminika_host::{compute_blake3_bytes, digest_to_hex};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_liminika")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("src/cli resides two levels below workspace root")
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

#[test]
fn cli_check_inspect_pack_verify_across_all_example_blueprints() {
    let root = repo_root();
    let tmp = fresh_temp_dir("examples");

    let examples = [
        ("examples/dsl/composite_demo.lmnk", true),
        ("examples/dsl/limina_poc.lmnk", true),
        ("examples/dsl/hierarchy_timescale.lmnk", false),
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
    assert!(kg.status.success(), "keygen failed: {:?}", kg);
    assert_eq!(fs::metadata(&secret_key).unwrap().len(), 32);
    assert_eq!(fs::metadata(&public_key).unwrap().len(), 32);

    let kg2 = run_bin(&[
        "keygen",
        wrong_secret.to_str().unwrap(),
        wrong_public.to_str().unwrap(),
    ]);
    assert!(kg2.status.success(), "positional keygen failed: {:?}", kg2);

    for (rel, has_local) in examples {
        let lmnk_path = root.join(rel);
        let lmnk_str = lmnk_path.to_str().unwrap();

        // 2. `check` passes and reports public_base_crc32 / active_map_crc32.
        let chk = run_bin(&["check", lmnk_str]);
        assert!(
            chk.status.success(),
            "check {rel} failed: {}",
            String::from_utf8_lossy(&chk.stderr)
        );
        let chk_out = String::from_utf8(chk.stdout).unwrap();
        assert!(chk_out.contains("public_base_crc32=0x"));
        assert!(chk_out.contains("active_map_crc32=0x"));

        // 3. `inspect --mermaid` emits valid SSOT flowchart TD.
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
        let pkg_sha = tmp.join(format!("{stem}_sha256.lmnkp"));
        let pkg_b3 = tmp.join(format!("{stem}_blake3_signed.lmnkp"));

        if has_local {
            // 4a. Triple hard-reject: pack without --detach-local MUST fail.
            let rejected = run_bin(&["pack", lmnk_str, "--out", pkg_sha.to_str().unwrap()]);
            assert!(
                !rejected.status.success(),
                "pack without --detach-local must fail for {rel}"
            );
            let err_text = String::from_utf8_lossy(&rejected.stderr);
            assert!(
                err_text.contains("local"),
                "expected local contamination reason, got: {err_text}"
            );

            // 4b. Pack with --detach-local (SHA-256) and verify.
            let packed_sha = run_bin(&[
                "pack",
                lmnk_str,
                "--out",
                pkg_sha.to_str().unwrap(),
                "--detach-local",
                "--hash",
                "sha256",
            ]);
            assert!(
                packed_sha.status.success(),
                "pack sha256 failed for {rel}: {}",
                String::from_utf8_lossy(&packed_sha.stderr)
            );
        } else {
            // Pure portable blueprint packs cleanly without --detach-local.
            let packed_sha = run_bin(&[
                "pack",
                lmnk_str,
                "--out",
                pkg_sha.to_str().unwrap(),
                "--hash",
                "sha256",
            ]);
            assert!(
                packed_sha.status.success(),
                "portable pack sha256 failed for {rel}: {}",
                String::from_utf8_lossy(&packed_sha.stderr)
            );
        }

        let ver_sha = run_bin(&["verify", pkg_sha.to_str().unwrap()]);
        assert!(
            ver_sha.status.success(),
            "verify sha256 failed for {rel}: {}",
            String::from_utf8_lossy(&ver_sha.stderr)
        );
        let ver_sha_out = String::from_utf8(ver_sha.stdout).unwrap();
        assert!(ver_sha_out.contains("trust=ContentHashVerified"));
        assert!(ver_sha_out.contains("hash=sha256"));

        // 5. Pack with BLAKE3 + Ed25519 signature and verify with matching & wrong pubkeys.
        let mut pack_args = vec![
            "pack",
            lmnk_str,
            "--out",
            pkg_b3.to_str().unwrap(),
            "--hash",
            "blake3",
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
    let dsl = format!(
        "// name: with_resource.lmnk\n\
         // SPDX-License-Identifier: MIT OR Apache-2.0\n\n\
         resource ref_blob {{\n\
             path = \"assets/ref.bin\"\n\
             blake3 = \"{b3_hex}\"\n\
         }}\n\n\
         space root_hub {{\n\
             role = anchor\n\
             allow_bypass = true\n\
             uses = ref_blob\n\
         }}\n"
    );
    fs::write(&lmnk_path, dsl).unwrap();

    let out_pkg = tmp.join("with_resource.lmnkp");
    let sk = tmp.join("res.key");
    let pk = tmp.join("res.pub");
    assert!(
        run_bin(&[
            "keygen",
            "--secret",
            sk.to_str().unwrap(),
            "--public",
            pk.to_str().unwrap(),
        ])
        .status
        .success()
    );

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
