// name: fuzz/fuzz_targets/lmnkl_state.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use liminika_store::{IntegrityPolicy, SigningKeyPair, VerifyingPublicKey, decode_lmnkl};

static TEST_VERIFYING_KEY: LazyLock<VerifyingPublicKey> =
    LazyLock::new(|| SigningKeyPair::from_seed([0x42u8; 32]).verifying_key());

fuzz_target!(|data: &[u8]| {
    let (expected_crc, payload) = if let Some((head, tail)) = data.split_at_checked(4) {
        (
            u32::from_le_bytes([head[0], head[1], head[2], head[3]]),
            tail,
        )
    } else {
        (0, data)
    };
    let _ = decode_lmnkl(payload, expected_crc, &IntegrityPolicy::AllowUnsigned);
    let _ = decode_lmnkl(payload, expected_crc, &IntegrityPolicy::RequireContentHash);
    let _ = decode_lmnkl(
        payload,
        expected_crc,
        &IntegrityPolicy::RequireSignature(*TEST_VERIFYING_KEY),
    );
});
