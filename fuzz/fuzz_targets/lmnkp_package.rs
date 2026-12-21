// name: fuzz/fuzz_targets/lmnkp_package.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use liminika_platform_crypto::{AuditedCryptoProvider, SigningKeyPair, compute_digest_bytes};
use liminika_runtime::{
    HashAlgorithm, IntegrityPolicy, LmnkPackageBuilder, VerifyingPublicKey, digest_to_hex,
    pack_lmnk_bytes_to_lmnkp_with_port, validate_archive_relative_path, verify_lmnkp_with_port,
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
        &IntegrityPolicy::RequireSignature(*TEST_VERIFYING_KEY),
        &crypto,
        &crypto,
    );
    if let Ok(path) = core::str::from_utf8(data) {
        let _ = validate_archive_relative_path(path);

        // 2. End-to-end .lmnk 1.0 -> .lmnkp Option A-1 pack & verify round-trip.
        let detach_local = data.first().is_some_and(|b| (b & 0x02) != 0);
        if let Ok(pkg) = pack_lmnk_bytes_to_lmnkp_with_port(
            path,
            &[],
            detach_local,
            HashAlgorithm::Blake3,
            &crypto,
            Some(&*TEST_SIGNING_KEY),
        ) {
            let _ = verify_lmnkp_with_port(
                pkg,
                &IntegrityPolicy::RequireSignature(*TEST_VERIFYING_KEY),
                &crypto,
                &crypto,
            );
        }
    }

    // 3. Structure-aware Store-only PKZIP Option A-1 + BLAKE3 + Ed25519 re-sealing path.
    let Some((&mode, body)) = data.split_first() else {
        return;
    };
    if body.is_empty() {
        return;
    }

    let algo = HashAlgorithm::Blake3;
    let signer: Option<&dyn liminika_runtime::SigningKeyPort> = if (mode & 0x02) != 0 {
        Some(&*TEST_SIGNING_KEY)
    } else {
        None
    };

    let mut builder = LmnkPackageBuilder::new();
    let source_spec = if (mode & 0x08) != 0 {
        let digest_hex = digest_to_hex(&compute_digest_bytes(algo, body));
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
            &IntegrityPolicy::RequireSignature(*TEST_VERIFYING_KEY),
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
});
