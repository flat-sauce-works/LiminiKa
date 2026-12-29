// name: fuzz/fuzz_targets/lmnkl_state.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! libFuzzer target exercising `.lmnkl` state decoding and `LMSL` Per-File Slot Seal framing.

#![no_main]
#![forbid(unsafe_code)]

use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use liminika_core::{
    CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_SNAPSHOT, CONTAINER_PROFILE_STATE,
    SECTION_KIND_BOUND_BANK, SECTION_KIND_KERNEL_STATE, SECTION_KIND_TRACE_BANK, SectionInput,
};
use liminika_platform_crypto::{AuditedCryptoProvider, SigningKeyPair};
use liminika_runtime::{
    CounterNonceSource, IntegrityPolicy, LMNKL_SCHEMA_VERSION, LmslHeader, SECTION_DORMANT_PULSE,
    SECTION_SPACE_STATE_META, SigningKeyPort, SlotId, SlotKek, SlotKeyRing, StateLoadExpectation,
    VerifyingPublicKey, decode_lmnkl_for_space_with_port, seal_container_sections_with_port,
    seal_slot_bytes, unseal_slot_bytes,
};

static TEST_SIGNING_KEY: LazyLock<SigningKeyPair> = LazyLock::new(|| {
    let mut seed = [0x42u8; 32];
    SigningKeyPair::from_seed_zeroizing(&mut seed).expect("non-zero seed")
});
static TEST_VERIFYING_KEY: LazyLock<VerifyingPublicKey> =
    LazyLock::new(|| TEST_SIGNING_KEY.verifying_key());
static TEST_KEY_RING: LazyLock<SlotKeyRing> = LazyLock::new(|| {
    let mut primary = [0xA1u8; 32];
    let mut recovery = [0xB2u8; 32];
    SlotKeyRing::new(
        SlotKek::from_bytes_zeroizing(&mut primary).expect("primary kek"),
        Some(SlotKek::from_bytes_zeroizing(&mut recovery).expect("recovery kek")),
    )
    .expect("keyring")
});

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
    let crypto = AuditedCryptoProvider::new();

    // 1. Raw outer LMSL Per-File Slot Seal envelope fuzzing (header + XChaCha20-Poly1305 unseal).
    let (expected_crc, expected_bind, payload) =
        if let Some((head, tail)) = data.split_at_checked(36) {
            let mut bind = [0u8; 32];
            bind.copy_from_slice(&head[4..36]);
            (
                u32::from_le_bytes([head[0], head[1], head[2], head[3]]),
                bind,
                tail,
            )
        } else {
            (0, [0x11u8; 32], data)
        };
    let _ = LmslHeader::decode(payload);
    let _ = unseal_slot_bytes(
        payload,
        SlotId::SlotA,
        expected_bind,
        1,
        &*TEST_KEY_RING,
        &crypto,
    );
    let _ = unseal_slot_bytes(
        payload,
        SlotId::Export,
        expected_bind,
        1,
        &*TEST_KEY_RING,
        &crypto,
    );

    let expect_local = StateLoadExpectation {
        topology_crc32: expected_crc,
        space_binding_blake3: expected_bind,
        is_local_only: true,
        parent_count: 0,
    };
    let expect_public = StateLoadExpectation {
        topology_crc32: expected_crc,
        space_binding_blake3: expected_bind,
        is_local_only: false,
        parent_count: 0,
    };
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
        &IntegrityPolicy::RequireSignature(TEST_VERIFYING_KEY.clone()),
        &crypto,
        &crypto,
    );

    // 2. Structure-aware CRC32 + BLAKE3 + Ed25519 + XChaCha20-Poly1305 LMSL roundtrip path
    //    targeting all 5 inner `.lmnkl` SSOT decoders (SpaceStateMeta 64B v1, DormantPulse 64B,
    //    KernelState 20B, TraceBank 256B, BoundBank 32B).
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
        // Stamp valid schema version v1, topology_crc32, parent epochs, bound_axis_count, and tail.
        meta_buf[0..4].copy_from_slice(&LMNKL_SCHEMA_VERSION.to_le_bytes());
        meta_buf[20..24].copy_from_slice(&expected_crc.to_le_bytes());
        let parent_cnt = usize::from((mode >> 4) & 0x03);
        if parent_cnt < 4 {
            meta_buf[32 + parent_cnt * 4..48].fill(0);
        }
        meta_buf[48] = 2;
        meta_buf[49..64].fill(0);
        if (mode & 0x02) != 0 {
            pulse_buf.fill(0);
            pulse_buf[33] = liminika_liminal::NO_LANE_SELECTED;
        }
        kstate_buf[0..4].copy_from_slice(&meta_buf[4..8]);
        if (mode & 0x02) != 0 {
            kstate_buf[16..20].fill(0);
        }
    }

    let sections = [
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
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            payload: &kstate_buf,
        },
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
    ];

    let signer: Option<&dyn SigningKeyPort> = if (mode & 0x04) != 0 {
        Some(&*TEST_SIGNING_KEY)
    } else {
        None
    };
    if let Ok(inner) = seal_container_sections_with_port(
        CONTAINER_PROFILE_STATE,
        CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL,
        expected_crc,
        0,
        &sections,
        &crypto,
        signer,
    ) {
        let policy = if signer.is_some() {
            IntegrityPolicy::RequireSignature(TEST_VERIFYING_KEY.clone())
        } else {
            IntegrityPolicy::RequireContentHash
        };
        let expect = if (mode & 0x08) != 0 {
            expect_public
        } else {
            expect_local
        };
        let _ = decode_lmnkl_for_space_with_port(&inner, expect, &policy, &crypto, &crypto);
        let nonce_src = CounterNonceSource::new(u64::from(mode) + 1);
        if let Ok(env) = seal_slot_bytes(
            &inner,
            SlotId::SlotA,
            1,
            expected_bind,
            &*TEST_KEY_RING,
            &crypto,
            &nonce_src,
        ) && let Ok(unsealed) = unseal_slot_bytes(
            &env,
            SlotId::SlotA,
            expected_bind,
            1,
            &*TEST_KEY_RING,
            &crypto,
        ) {
            let _ = decode_lmnkl_for_space_with_port(
                &unsealed.inner_lmnk,
                expect,
                &policy,
                &crypto,
                &crypto,
            );
            // Cross-slot transplant (SlotA -> SlotB / Export) and min_seal_scheme downgrade MUST fail.
            assert!(
                unseal_slot_bytes(
                    &env,
                    SlotId::SlotB,
                    expected_bind,
                    1,
                    &*TEST_KEY_RING,
                    &crypto
                )
                .is_err()
            );
            assert!(
                unseal_slot_bytes(
                    &env,
                    SlotId::Export,
                    expected_bind,
                    1,
                    &*TEST_KEY_RING,
                    &crypto
                )
                .is_err()
            );
            assert!(
                unseal_slot_bytes(
                    &env,
                    SlotId::SlotA,
                    expected_bind,
                    2,
                    &*TEST_KEY_RING,
                    &crypto
                )
                .is_err()
            );
            // PQ self-framing LMSL header_bytes@8..10 mutation must fail closed.
            let mut bad_hdr = env.clone();
            bad_hdr[8] ^= 0x08;
            let _ = LmslHeader::decode(&bad_hdr);
            assert!(
                unseal_slot_bytes(
                    &bad_hdr,
                    SlotId::SlotA,
                    expected_bind,
                    1,
                    &*TEST_KEY_RING,
                    &crypto
                )
                .is_err()
            );
        }
    }
});
