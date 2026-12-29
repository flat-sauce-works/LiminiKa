// name: fuzz/fuzz_targets/lmnkp_package.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! libFuzzer target exercising `.lmnkp` 4-element Store-ZIP verification and key-first signing.

#![no_main]
#![forbid(unsafe_code)]

use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use liminika_platform_crypto::{AuditedCryptoProvider, SigningKeyPair, compute_blake3_bytes};
use liminika_runtime::{
    ARCHIVE_ENTRY_HASH, ARCHIVE_ENTRY_SIGNATURE, ArtifactOriginKind, ArtifactProvenance,
    HashScheme, IntegrityPolicy, LMNKP_ENTRY_SOURCE, LmnkPackageBuilder, SectionInput,
    VerifyingPublicKey, digest_to_hex, encode_lmnkb_with_port, pack_lmnk_bytes_to_lmnkp_with_port,
    pack_lmnk_bytes_with_base_to_lmnkp_with_port, validate_archive_relative_path,
    verify_archive_entries_integrity_with_port, verify_lmnkp_with_port,
};

static TEST_SIGNING_KEY: LazyLock<SigningKeyPair> = LazyLock::new(|| {
    let mut seed = [0x42u8; 32];
    SigningKeyPair::from_seed_zeroizing(&mut seed).expect("non-zero seed")
});
static TEST_VERIFYING_KEY: LazyLock<VerifyingPublicKey> =
    LazyLock::new(|| TEST_SIGNING_KEY.verifying_key());

const MINIMAL_PORTABLE_SPEC: &str =
    "lmnk 1.0\nspace root {\n    port p0 {\n        role = anchor\n    }\n}\n";

fuzz_target!(|data: &[u8]| {
    let crypto = AuditedCryptoProvider::new();
    // 1. Raw archive and path-sanitizer paths.
    let _ = verify_lmnkp_with_port(
        data.to_vec(),
        &IntegrityPolicy::AllowUnsigned,
        &crypto,
        &crypto,
    );
    let _ = verify_lmnkp_with_port(
        data.to_vec(),
        &IntegrityPolicy::RequireContentHash,
        &crypto,
        &crypto,
    );
    let _ = verify_lmnkp_with_port(
        data.to_vec(),
        &IntegrityPolicy::RequireSignature(TEST_VERIFYING_KEY.clone()),
        &crypto,
        &crypto,
    );
    if let Ok(path) = core::str::from_utf8(data) {
        let _ = validate_archive_relative_path(path);

        // 2. End-to-end .lmnk 1.0 -> .lmnkp canonical Store-only pack & verify round-trip.
        let detach_local = data.first().is_some_and(|b| (b & 0x02) != 0);
        if let Ok(pkg) = pack_lmnk_bytes_to_lmnkp_with_port(
            path,
            &[],
            detach_local,
            HashScheme::Blake3,
            &crypto,
            Some(&*TEST_SIGNING_KEY),
        ) {
            let _ = verify_lmnkp_with_port(
                pkg,
                &IntegrityPolicy::RequireSignature(TEST_VERIFYING_KEY.clone()),
                &crypto,
                &crypto,
            );
        }
    }

    // 3. Structure-aware Store-only PKZIP + BLAKE3 + Ed25519 re-sealing path.
    let Some((&mode, body)) = data.split_first() else {
        return;
    };
    if body.is_empty() {
        return;
    }

    let algo = HashScheme::Blake3;
    let signer: Option<&dyn liminika_runtime::SigningKeyPort> = if (mode & 0x02) != 0 {
        Some(&*TEST_SIGNING_KEY)
    } else {
        None
    };

    let mut builder = LmnkPackageBuilder::new();
    let source_spec = if (mode & 0x08) != 0 {
        let digest_hex = digest_to_hex(&compute_blake3_bytes(body));
        format!(
            "lmnk 1.0\nresource fuzz_res {{\n    path = \"assets/fuzz_res.bin\"\n    blake3 = \
             \"{digest_hex}\"\n}}\n\nspace root {{\n    uses = fuzz_res\n    port p0 {{\n        \
             role = anchor\n    }}\n}}\n"
        )
    } else {
        MINIMAL_PORTABLE_SPEC.to_string()
    };
    if builder.add_source_lmnk(source_spec.into_bytes()).is_err() {
        return;
    }
    if (mode & 0x08) != 0 {
        let _ = builder.add_resource_bytes("fuzz_res", body.to_vec());
    }
    if (mode & 0x04) != 0 {
        let _ = builder.add_entry("surplus/extra.bin", body.to_vec(), false);
    }

    if let Ok(sealed) = builder.build_sealed_with_port(algo, &crypto, signer) {
        let _ = verify_lmnkp_with_port(
            sealed.clone(),
            &IntegrityPolicy::AllowUnsigned,
            &crypto,
            &crypto,
        );
        let _ = verify_lmnkp_with_port(
            sealed.clone(),
            &IntegrityPolicy::RequireContentHash,
            &crypto,
            &crypto,
        );
        let _ = verify_lmnkp_with_port(
            sealed.clone(),
            &IntegrityPolicy::RequireSignature(TEST_VERIFYING_KEY.clone()),
            &crypto,
            &crypto,
        );

        // Single-byte deterministic mutation tests LFH/CD mismatch, CRC32, and digest fail-closed.
        if !sealed.is_empty() {
            let mut mutated = sealed;
            let idx = usize::from(body[0]) % mutated.len();
            mutated[idx] ^= 0x01;
            let _ =
                verify_lmnkp_with_port(mutated, &IntegrityPolicy::AllowUnsigned, &crypto, &crypto);
        }
    }

    // 4. Structure-aware `integrity.lmnkhash` / `signature.lmnksig` 8 B CryptoEnvelopeHeader v1
    //    framing-boundary & legacy-name rejection + multi-parent `parents = a:p0 | b:1` pack.
    let hash_slice = &body[..body.len().min(64)];
    let sig_slice = &body[body.len() / 2..body.len().min(body.len() / 2 + 96)];
    let framed_entries: [(&str, &[u8]); 3] = [
        (LMNKP_ENTRY_SOURCE, MINIMAL_PORTABLE_SPEC.as_bytes()),
        (ARCHIVE_ENTRY_HASH, hash_slice),
        (ARCHIVE_ENTRY_SIGNATURE, sig_slice),
    ];
    let _ = verify_archive_entries_integrity_with_port(
        &framed_entries,
        &IntegrityPolicy::RequireSignature(TEST_VERIFYING_KEY.clone()),
        &crypto,
        &crypto,
    );
    let legacy_entries: [(&str, &[u8]); 2] = [
        (LMNKP_ENTRY_SOURCE, MINIMAL_PORTABLE_SPEC.as_bytes()),
        (
            if (mode & 0x10) != 0 {
                "integrity.blake3"
            } else {
                "signature.ed25519"
            },
            hash_slice,
        ),
    ];
    assert!(
        verify_archive_entries_integrity_with_port(
            &legacy_entries,
            &IntegrityPolicy::RequireContentHash,
            &crypto,
            &crypto,
        )
        .is_err(),
        "legacy pre-v1 archive integrity names must fail closed"
    );
    if (mode & 0x20) != 0 {
        let dag_spec = concat!(
            "lmnk 1.0\n",
            "space a { port p0 { role = anchor } }\n",
            "space b { port p1 { role = temporal } }\n",
            "space c { parents = a:p0 | b:1\n required_parents = a\n zone = public }\n",
            "space secret_leaf { parents = c\n zone = confined\n state = \"s/leaf.lmnkl\" }\n",
        );
        let packed = pack_lmnk_bytes_to_lmnkp_with_port(
            dag_spec,
            &[],
            true,
            HashScheme::Blake3,
            &crypto,
            Some(&*TEST_SIGNING_KEY),
        )
        .expect("multi-parent detached .lmnk 1.0 must pack");
        let verified = verify_lmnkp_with_port(
            packed,
            &IntegrityPolicy::RequireSignature(TEST_VERIFYING_KEY.clone()),
            &crypto,
            &crypto,
        )
        .expect("packed multi-parent .lmnkp must verify");
        assert!(!verified.document.has_local_elements());
    }
    if (mode & 0x40) != 0 {
        // 4-element .lmnkp bundle with 64B-aligned base.lmnkb + Stage 1 .lmnkc rejection.
        let mut cache_probe = LmnkPackageBuilder::new();
        assert!(
            cache_probe
                .add_entry("cache/probe.lmnkc", body.to_vec(), false)
                .is_err()
        );
        if let Ok(prov) =
            ArtifactProvenance::new_root(ArtifactOriginKind::Authored, 0, "MIT", "fuzz-pkg")
        {
            let secs = [SectionInput {
                kind: 0x0500,
                flags: 0,
                payload: &body[..body.len().min(64)],
            }];
            if let Ok(base_bytes) =
                encode_lmnkb_with_port(0, 0, &prov, &secs, &crypto, Some(&*TEST_SIGNING_KEY))
                && let Ok(pkg4) = pack_lmnk_bytes_with_base_to_lmnkp_with_port(
                    MINIMAL_PORTABLE_SPEC,
                    Some(&base_bytes),
                    &[],
                    true,
                    HashScheme::Blake3,
                    &crypto,
                    Some(&*TEST_SIGNING_KEY),
                )
            {
                let v4 = verify_lmnkp_with_port(
                    pkg4,
                    &IntegrityPolicy::RequireSignature(TEST_VERIFYING_KEY.clone()),
                    &crypto,
                    &crypto,
                )
                .expect("4-element .lmnkp with base.lmnkb must verify");
                assert!(v4.base_artifact.is_some());
            }
        }
    }
});
