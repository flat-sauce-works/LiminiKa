// name: fuzz/fuzz_targets/lmnkl_state.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use liminika_core::{
    CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_SNAPSHOT, CONTAINER_PROFILE_STATE,
    SECTION_KIND_BOUND_BANK, SECTION_KIND_KERNEL_STATE, SECTION_KIND_TRACE_BANK, SectionInput,
};
use liminika_platform_crypto::{AuditedCryptoProvider, SigningKeyPair};
use liminika_runtime::{
    IntegrityPolicy, KeyProvider, LMNKL_SCHEMA_VERSION, SECTION_DORMANT_PULSE,
    SECTION_SPACE_STATE_META, StateLoadExpectation, VerifyingPublicKey, WallClockSec,
    decode_lmnkl_for_space_with_port, seal_container_sections_with_port,
};

static TEST_SIGNING_KEY: LazyLock<SigningKeyPair> =
    LazyLock::new(|| SigningKeyPair::from_seed([0x42u8; 32]).expect("non-zero seed"));
static TEST_VERIFYING_KEY: LazyLock<VerifyingPublicKey> =
    LazyLock::new(|| TEST_SIGNING_KEY.verifying_key());

const SPACE_META_BYTES: usize = 64;
const DORMANT_PULSE_BYTES: usize = 64;
const KERNEL_STATE_BYTES: usize = 20;
const TRACE_BANK_BYTES: usize = 256;
const BOUND_BANK_BYTES: usize = 32;

fn fill_fixed<const N: usize>(src: &[u8], cursor: &mut usize) -> [u8; N] {
    let mut out = [0u8; N];
    if *cursor < src.len() {
        let take = (src.len() - *cursor).min(N);
        out[..take].copy_from_slice(&src[*cursor..*cursor + take]);
        *cursor += take;
    }
    out
}

fuzz_target!(|data: &[u8]| {
    // 1. Raw byte path with decoupled 4-byte expected topology CRC32 and 4-byte space_binding_crc32.
    let (expected_crc, expected_binding_crc, payload) =
        if let Some((head, tail)) = data.split_at_checked(8) {
            (
                u32::from_le_bytes([head[0], head[1], head[2], head[3]]),
                u32::from_le_bytes([head[4], head[5], head[6], head[7]]),
                tail,
            )
        } else {
            (0, 0, data)
        };
    let expect_local = StateLoadExpectation {
        topology_crc32: expected_crc,
        space_binding_crc32: expected_binding_crc,
        is_local_only: true,
    };
    let expect_public = StateLoadExpectation {
        topology_crc32: expected_crc,
        space_binding_crc32: expected_binding_crc,
        is_local_only: false,
    };
    let crypto = AuditedCryptoProvider::new();
    let _ = decode_lmnkl_for_space_with_port(
        payload,
        expect_local,
        &IntegrityPolicy::AllowUnsigned,
        &crypto,
        &crypto,
    );
    let _ = decode_lmnkl_for_space_with_port(
        payload,
        expect_public,
        &IntegrityPolicy::RequireContentHash,
        &crypto,
        &crypto,
    );
    let _ = decode_lmnkl_for_space_with_port(
        payload,
        expect_local,
        &IntegrityPolicy::RequireSignature(*TEST_VERIFYING_KEY),
        &crypto,
        &crypto,
    );

    // 2. Structure-aware CRC32 + BLAKE3 + Ed25519 re-sealing path targeting all 5 inner `.lmnkl`
    //    SSOT decoders (SpaceStateMeta 64B, DormantPulse 64B, KernelState 20B, TraceBank 256B,
    //    BoundBank 32B).
    let Some((&mode, body)) = payload.split_first() else {
        return;
    };
    if body.len() < 5 {
        return;
    }

    let mut cursor = 0usize;
    let mut meta_buf = fill_fixed::<SPACE_META_BYTES>(body, &mut cursor);
    let mut pulse_buf = fill_fixed::<DORMANT_PULSE_BYTES>(body, &mut cursor);
    let mut kstate_buf = fill_fixed::<KERNEL_STATE_BYTES>(body, &mut cursor);
    let trace_buf = fill_fixed::<TRACE_BANK_BYTES>(body, &mut cursor);
    let bound_buf = fill_fixed::<BOUND_BANK_BYTES>(body, &mut cursor);

    if (mode & 0x01) != 0 {
        // Stamp valid schema version, topology_crc32, space_binding_crc32, and zero reserved.
        meta_buf[0..4].copy_from_slice(&LMNKL_SCHEMA_VERSION.to_le_bytes());
        meta_buf[20..24].copy_from_slice(&expected_crc.to_le_bytes());
        meta_buf[32..36].copy_from_slice(&((u32::from(mode >> 4)) & 0x03).to_le_bytes());
        meta_buf[36..40].copy_from_slice(&expected_binding_crc.to_le_bytes());
        meta_buf[40..64].fill(0);
        if (mode & 0x02) != 0 {
            // Zero the 64-byte DormantPulse section so fuzzing reaches the 3 state banks.
            pulse_buf.fill(0);
        }
        // Synchronize kernel_state.epoch_id with SpaceStateMeta.logical_epoch_id and zero reserved.
        kstate_buf[0..4].copy_from_slice(&meta_buf[4..8]);
        if (mode & 0x02) != 0 {
            kstate_buf[16..20].fill(0);
        }
    }

    let sections = [
        SectionInput {
            kind: SECTION_SPACE_STATE_META,
            flags: 0,
            payload: &meta_buf,
        },
        SectionInput {
            kind: SECTION_DORMANT_PULSE,
            flags: 0,
            payload: &pulse_buf,
        },
        SectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            payload: &kstate_buf,
        },
        SectionInput {
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: &trace_buf,
        },
        SectionInput {
            kind: SECTION_KIND_BOUND_BANK,
            flags: 0,
            payload: &bound_buf,
        },
    ];

    let signer: Option<&dyn KeyProvider> = if (mode & 0x04) != 0 {
        Some(&*TEST_SIGNING_KEY)
    } else {
        None
    };
    if let Ok(sealed) = seal_container_sections_with_port(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL,
        expected_crc,
        WallClockSec::ZERO,
        &sections,
        &crypto,
        signer,
    ) {
        let policy = if signer.is_some() {
            IntegrityPolicy::RequireSignature(*TEST_VERIFYING_KEY)
        } else {
            IntegrityPolicy::RequireContentHash
        };
        let expect = if (mode & 0x08) != 0 {
            expect_public
        } else {
            expect_local
        };
        let _ = decode_lmnkl_for_space_with_port(&sealed, expect, &policy, &crypto, &crypto);
    }
});
