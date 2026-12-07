// name: fuzz/fuzz_targets/lmnkp_package.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use liminika_host::validate_archive_relative_path;
use liminika_store::{IntegrityPolicy, SigningKeyPair, VerifyingPublicKey, verify_lmnkp};

static TEST_VERIFYING_KEY: LazyLock<VerifyingPublicKey> =
    LazyLock::new(|| SigningKeyPair::from_seed([0x42u8; 32]).verifying_key());

fuzz_target!(|data: &[u8]| {
    let _ = verify_lmnkp(data.to_vec(), &IntegrityPolicy::AllowUnsigned);
    let _ = verify_lmnkp(data.to_vec(), &IntegrityPolicy::RequireContentHash);
    let _ = verify_lmnkp(
        data.to_vec(),
        &IntegrityPolicy::RequireSignature(*TEST_VERIFYING_KEY),
    );
    if let Ok(path) = core::str::from_utf8(data) {
        let _ = validate_archive_relative_path(path);
    }
});
