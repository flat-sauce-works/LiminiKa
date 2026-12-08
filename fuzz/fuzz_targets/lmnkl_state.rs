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
    //    SSOT decoders (HostMeta, KernelState, TraceBank, BoundBank, HorizonMap).
    let Some((&mode, body)) = payload.split_first() else {
        return;
    };
    if body.len() < 5 {
        return;
    }

    let chunk = (body.len() / 5).max(1);
    let mut parts: [&[u8]; 5] = [&body[..1]; 5];
    for (idx, slot) in parts.iter_mut().enumerate() {
        let start = (idx * chunk).min(body.len());
        let end = if idx == 4 {
            body.len()
        } else {
            ((idx + 1) * chunk).min(body.len())
        };
        if start < end {
            *slot = &body[start..end];
        } else {
            *slot = &body[..1];
        }
    }

    let mut meta_buf = [0u8; HOST_META_BYTES];
    let mut kstate_buf = [0u8; KERNEL_STATE_BYTES];

    let meta_slice: &[u8] = if (mode & 0x01) != 0 {
        let copy_len = parts[0].len().min(HOST_META_BYTES);
        meta_buf[..copy_len].copy_from_slice(&parts[0][..copy_len]);
        // Stamp valid schema version and matching topology_crc32 to pass outer HostMeta guards.
        meta_buf[0..4].copy_from_slice(&LMNKL_SCHEMA_VERSION.to_le_bytes());
        meta_buf[20..24].copy_from_slice(&expected_crc.to_le_bytes());
        if (mode & 0x02) != 0 {
            // Zero the 64-byte embedded BoundaryPulse so fuzzing reaches the 4 state banks.
            meta_buf[32..96].fill(0);
        }
        &meta_buf
    } else {
        parts[0]
    };

    let kstate_slice: &[u8] = if (mode & 0x01) != 0 {
        let copy_len = parts[1].len().min(KERNEL_STATE_BYTES);
        kstate_buf[..copy_len].copy_from_slice(&parts[1][..copy_len]);
        // Synchronize kernel_state.epoch_id with HostMeta.logical_epoch_id and zero reserved.
        kstate_buf[0..4].copy_from_slice(&meta_buf[4..8]);
        if (mode & 0x02) != 0 {
            kstate_buf[18..20].fill(0);
        }
        &kstate_buf
    } else {
        parts[1]
    };

    let sections = [
        SectionInput {
            kind: SECTION_HOST_META,
            flags: 0,
            payload: meta_slice,
        },
        SectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            payload: kstate_slice,
        },
        SectionInput {
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: parts[2],
        },
        SectionInput {
            kind: SECTION_KIND_BOUND_BANK,
            flags: 0,
            payload: parts[3],
        },
        SectionInput {
            kind: SECTION_KIND_HORIZON_MAP,
            flags: 0,
            payload: parts[4],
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
        let _ = decode_lmnkl(&sealed, expected_crc, &IntegrityPolicy::AllowUnsigned);
        let _ = decode_lmnkl(&sealed, expected_crc, &IntegrityPolicy::RequireContentHash);
        let _ = decode_lmnkl(
            &sealed,
            expected_crc,
            &IntegrityPolicy::RequireSignature(*TEST_VERIFYING_KEY),
        );
    }
});
