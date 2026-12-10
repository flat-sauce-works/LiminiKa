// name: fuzz/fuzz_targets/lmnkl_state.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use liminika_core::{
    CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_SNAPSHOT, SECTION_KIND_BOUND_BANK,
    SECTION_KIND_HORIZON_MAP, SECTION_KIND_KERNEL_STATE, SECTION_KIND_TRACE_BANK, SectionInput,
};
use liminika_host::{LMNKL_SCHEMA_VERSION, SECTION_HOST_META, WallClockSec};
use liminika_store::{
    IntegrityPolicy, SigningKeyPair, VerifyingPublicKey, decode_lmnkl, seal_container_sections,
};

static TEST_SIGNING_KEY: LazyLock<SigningKeyPair> =
    LazyLock::new(|| SigningKeyPair::from_seed([0x42u8; 32]));
static TEST_VERIFYING_KEY: LazyLock<VerifyingPublicKey> =
    LazyLock::new(|| TEST_SIGNING_KEY.verifying_key());

const HOST_META_BYTES: usize = 96;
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
    // 1. Raw byte path with decoupled 4-byte expected topology CRC32.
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

    // 2. Structure-aware CRC32 + BLAKE3 + Ed25519 re-sealing path targeting all 5 inner `.lmnkl`
    //    SSOT decoders (HostMeta 96B, KernelState 20B, TraceBank 256B, BoundBank 32B, HorizonMap).
    let Some((&mode, body)) = payload.split_first() else {
        return;
    };
    if body.len() < 5 {
        return;
    }

    let mut cursor = 0usize;
    let mut meta_buf = fill_fixed::<HOST_META_BYTES>(body, &mut cursor);
    let mut kstate_buf = fill_fixed::<KERNEL_STATE_BYTES>(body, &mut cursor);
    let trace_buf = fill_fixed::<TRACE_BANK_BYTES>(body, &mut cursor);
    let bound_buf = fill_fixed::<BOUND_BANK_BYTES>(body, &mut cursor);
    let horizon_rem = if cursor < body.len() {
        &body[cursor..]
    } else {
        &[0u8, 0u8]
    };

    if (mode & 0x01) != 0 {
        // Stamp valid schema version and matching topology_crc32 to pass outer HostMeta guards.
        meta_buf[0..4].copy_from_slice(&LMNKL_SCHEMA_VERSION.to_le_bytes());
        meta_buf[20..24].copy_from_slice(&expected_crc.to_le_bytes());
        if (mode & 0x02) != 0 {
            // Zero the 64-byte embedded BoundaryPulse so fuzzing reaches the 4 state banks.
            meta_buf[32..96].fill(0);
        }
        // Synchronize kernel_state.epoch_id with HostMeta.logical_epoch_id and zero reserved.
        kstate_buf[0..4].copy_from_slice(&meta_buf[4..8]);
        if (mode & 0x02) != 0 {
            kstate_buf[18..20].fill(0);
        }
    }

    let sections = [
        SectionInput {
            kind: SECTION_HOST_META,
            flags: 0,
            payload: &meta_buf,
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
        SectionInput {
            kind: SECTION_KIND_HORIZON_MAP,
            flags: 0,
            payload: horizon_rem,
        },
    ];

    let signer = if (mode & 0x04) != 0 {
        Some(&*TEST_SIGNING_KEY)
    } else {
        None
    };
    if let Ok(sealed) = seal_container_sections(
        CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL,
        expected_crc,
        WallClockSec::ZERO,
        &sections,
        signer,
    ) {
        let policy = if signer.is_some() {
            IntegrityPolicy::RequireSignature(*TEST_VERIFYING_KEY)
        } else {
            IntegrityPolicy::RequireContentHash
        };
        let _ = decode_lmnkl(&sealed, expected_crc, &policy);
    }
});
