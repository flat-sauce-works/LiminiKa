// name: fuzz/fuzz_targets/lmnkp_package.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use liminika_core::{CONTAINER_FLAG_IMMUTABLE, CONTAINER_FLAG_PORTABLE_PACKAGE, SectionInput};
use liminika_platform_crypto::{AuditedCryptoProvider, SigningKeyPair, compute_digest_bytes};
use liminika_runtime::{
    HashAlgorithm, IntegrityPolicy, LmnkPackageBuilder, SECTION_KIND_IMMUTABLE_ASSET,
    VerifyingPublicKey, WallClockSec, digest_to_hex, pack_lmnk_bytes_to_lmnkp_with_port,
    seal_container_sections_with_port, validate_archive_relative_path, verify_lmnkp_with_port,
};

static TEST_SIGNING_KEY: LazyLock<SigningKeyPair> =
    LazyLock::new(|| SigningKeyPair::from_seed([0x42u8; 32]).expect("non-zero seed"));
static TEST_VERIFYING_KEY: LazyLock<VerifyingPublicKey> =
    LazyLock::new(|| TEST_SIGNING_KEY.verifying_key());

const MINIMAL_PORTABLE_SPEC: &str =
    "space root {\n    port p0 {\n        role = anchor\n    }\n}\n";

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

        // 2. End-to-end .lmnk -> .lmnkp pack & verify round-trip for valid UTF-8 inputs.
        let algo = if data.first().is_some_and(|b| (b & 0x01) != 0) {
            HashAlgorithm::Sha256
        } else {
            HashAlgorithm::Blake3
        };
        let detach_local = data.first().is_some_and(|b| (b & 0x02) != 0);
        if let Ok(pkg) = pack_lmnk_bytes_to_lmnkp_with_port(
            path,
            &[],
            detach_local,
            algo,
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

    // 3. Structure-aware Store-only PKZIP + BLAKE3/SHA-256 + Ed25519 re-sealing path (bypasses
    //    ZIP framing/CRC32 rejection to exercise manifest, resource alignment, and tamper paths).
    let Some((&mode, body)) = data.split_first() else {
        return;
    };
    if body.is_empty() {
        return;
    }

    let algo = if (mode & 0x01) != 0 {
        HashAlgorithm::Sha256
    } else {
        HashAlgorithm::Blake3
    };
    let signer: Option<&dyn liminika_runtime::KeyProvider> = if (mode & 0x02) != 0 {
        Some(&*TEST_SIGNING_KEY)
    } else {
        None
    };

    let mut builder = LmnkPackageBuilder::new();
    let manifest_bytes = if (mode & 0x04) != 0 {
        body.to_vec()
    } else {
        b"{\"format\":\"lmnkp\",\"version\":1}".to_vec()
    };
    if builder
        .add_entry("manifest.json", manifest_bytes, false)
        .is_err()
    {
        return;
    }
    let source_spec = if (mode & 0x08) != 0 {
        let digest_hex = digest_to_hex(&compute_digest_bytes(algo, body));
        let digest_kw = match algo {
            HashAlgorithm::Sha256 => "sha256",
            HashAlgorithm::Blake3 => "blake3",
        };
        format!(
            "resource fuzz_res {{\n    path = \"assets/fuzz_res.bin\"\n    {digest_kw} = \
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
        let sec = SectionInput {
            kind: SECTION_KIND_IMMUTABLE_ASSET,
            flags: 0,
            payload: body,
        };
        if let Ok(res_container) = seal_container_sections_with_port(
            algo,
            CONTAINER_FLAG_PORTABLE_PACKAGE | CONTAINER_FLAG_IMMUTABLE,
            0,
            WallClockSec::ZERO,
            &[sec],
            &crypto,
            signer,
        ) {
            let _ = builder.add_immutable_resource_container("fuzz_res", res_container);
        }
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
