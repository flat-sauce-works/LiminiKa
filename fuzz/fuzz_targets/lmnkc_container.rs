// name: fuzz/fuzz_targets/lmnkc_container.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use liminika_core::{
    CONTAINER_FLAG_COMPILED_CACHE, CONTAINER_FLAG_LOCAL, CONTAINER_PROFILE_CACHE, ContainerView,
    SectionInput, encode_container, required_container_len,
};
use liminika_llm::{
    CalibrationFingerprint, CalibrationProfile, RopeGeometry, RopeLayout,
    SECTION_CALIBRATION_ENVELOPE, SECTION_CALIBRATION_META, SECTION_CALIBRATION_PRIOR,
    SECTION_CALIBRATION_REFS, SECTION_CALIBRATION_SIMHASH, SECTION_CALIBRATION_STEER,
};
use liminika_platform_crypto::{AuditedCryptoProvider, SigningKeyPair, verify_container_integrity};
use liminika_projection::{
    DEFAULT_SIMHASH_SEED, PairLayout, RademacherSimHash, RobustScalarSummary,
    build_orthonormal_basis, compute_2d_procrustes_phase_deltas_rad, cosine_similarity,
    extract_principal_components, linear_gram_alignment, normalize_in_place,
};
use liminika_runtime::{
    IntegrityPolicy, SigningKeyPort, SlotKek, VerifyingPublicKey, WallClockSec,
    decode_level1_trace_container, seal_container_sections_with_port,
    unseal_level2_replay_snapshot,
};

static TEST_SIGNING_KEY: LazyLock<SigningKeyPair> = LazyLock::new(|| {
    let mut seed = [0x42u8; 32];
    SigningKeyPair::from_seed_zeroizing(&mut seed).expect("non-zero seed")
});
static TEST_VERIFYING_KEY: LazyLock<VerifyingPublicKey> =
    LazyLock::new(|| TEST_SIGNING_KEY.verifying_key());

const CALIBRATION_SECTION_KINDS: [u16; 6] = [
    SECTION_CALIBRATION_META,
    SECTION_CALIBRATION_PRIOR,
    SECTION_CALIBRATION_ENVELOPE,
    SECTION_CALIBRATION_REFS,
    SECTION_CALIBRATION_STEER,
    SECTION_CALIBRATION_SIMHASH,
];

fn write_fingerprint_prefix(fp: &CalibrationFingerprint, out: &mut Vec<u8>) {
    out.extend_from_slice(&fp.model_hash.to_le_bytes());
    out.extend_from_slice(&fp.tokenizer_hash);
    out.extend_from_slice(&fp.probe_set_hash.to_le_bytes());
    out.extend_from_slice(&fp.activation_dim.to_le_bytes());
    out.extend_from_slice(&fp.num_layers.to_le_bytes());
    out.extend_from_slice(&fp.num_q_heads.to_le_bytes());
    out.extend_from_slice(&fp.rotary_dim.to_le_bytes());
    out.extend_from_slice(&[0u8; 2]);
    out.extend_from_slice(&fp.schema_version.to_le_bytes());
}

const CALIBRATION_META_TAIL_BYTES: usize = 28;
const CALIBRATION_ENVELOPE_BYTES: usize = 40;
const CALIBRATION_STEER_BYTES: usize = 512;

fn take_fixed<const N: usize>(src: &[u8], cursor: &mut usize) -> [u8; N] {
    let mut out = [0u8; N];
    if *cursor < src.len() {
        let take = (src.len() - *cursor).min(N);
        out[..take].copy_from_slice(&src[*cursor..*cursor + take]);
        *cursor += take;
    }
    out
}

fn take_slice<'a>(src: &'a [u8], cursor: &mut usize, max_len: usize) -> &'a [u8] {
    if *cursor >= src.len() {
        return &[0u8; 4];
    }
    let take = (src.len() - *cursor).min(max_len).max(1);
    let out = &src[*cursor..*cursor + take];
    *cursor += take;
    out
}

fuzz_target!(|data: &[u8]| {
    // 1. Raw byte path (tests signature, version, alignment, span, and CRC32 rejection).
    let _ = ContainerView::parse(data);
    let _ = verify_container_integrity(data, &IntegrityPolicy::AllowUnsigned);
    let _ = verify_container_integrity(data, &IntegrityPolicy::RequireContentHash);
    let _ = verify_container_integrity(
        data,
        &IntegrityPolicy::RequireSignature(*TEST_VERIFYING_KEY),
    );

    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 32,
        rotary_dim: 32,
        num_q_heads: 2,
        num_kv_heads: 2,
        num_layers: 4,
    };
    let fp = CalibrationFingerprint::new(0x4C4D_4E4B_4655_5A5A, [0x5Au8; 32], &["probe"], geom);
    let _ = CalibrationProfile::decode(data, &fp);
    let crypto = AuditedCryptoProvider::new();
    let _ = decode_level1_trace_container(data, &crypto);
    let mut fuzz_kek_raw = [0x3Cu8; 32];
    if let Ok(fuzz_kek) = SlotKek::from_bytes_zeroizing(&mut fuzz_kek_raw) {
        let _ = unseal_level2_replay_snapshot(data, 1, &fuzz_kek, &crypto);
    }

    // 2. Structure-aware CRC32 + BLAKE3 + Ed25519 re-sealing path carving exact-length
    //    section payloads (META 92B, ENVELOPE 40B, STEER 512B, plus variable PRIOR/REFS/SIMHASH).
    let Some((&mode, body)) = data.split_first() else {
        return;
    };
    if body.len() < 6 {
        return;
    }

    let mut cursor = 0usize;
    let meta_tail = take_fixed::<CALIBRATION_META_TAIL_BYTES>(body, &mut cursor);
    let envelope_buf = take_fixed::<CALIBRATION_ENVELOPE_BYTES>(body, &mut cursor);
    let steer_buf = take_fixed::<CALIBRATION_STEER_BYTES>(body, &mut cursor);
    let rem = body.len().saturating_sub(cursor);
    let prior_slice = take_slice(body, &mut cursor, (rem / 2).max(264));
    let refs_slice = take_slice(body, &mut cursor, (rem / 4).max(260));
    let simhash_slice = if cursor < body.len() {
        &body[cursor..]
    } else {
        &[0u8; 4]
    };

    let mut meta_buf = Vec::with_capacity(64 + CALIBRATION_META_TAIL_BYTES);
    let meta_payload: &[u8] = if (mode & 0x01) != 0 {
        write_fingerprint_prefix(&fp, &mut meta_buf);
        meta_buf.extend_from_slice(&meta_tail);
        &meta_buf
    } else {
        &meta_tail
    };

    let sections = [
        SectionInput {
            kind: CALIBRATION_SECTION_KINDS[0],
            flags: 0,
            payload: meta_payload,
        },
        SectionInput {
            kind: CALIBRATION_SECTION_KINDS[1],
            flags: 0,
            payload: prior_slice,
        },
        SectionInput {
            kind: CALIBRATION_SECTION_KINDS[2],
            flags: 0,
            payload: &envelope_buf,
        },
        SectionInput {
            kind: CALIBRATION_SECTION_KINDS[3],
            flags: 0,
            payload: refs_slice,
        },
        SectionInput {
            kind: CALIBRATION_SECTION_KINDS[4],
            flags: 0,
            payload: &steer_buf,
        },
        SectionInput {
            kind: CALIBRATION_SECTION_KINDS[5],
            flags: 0,
            payload: simhash_slice,
        },
    ];

    let cache_flags = CONTAINER_FLAG_COMPILED_CACHE | CONTAINER_FLAG_LOCAL;
    if let Ok(req_len) = required_container_len(&sections) {
        let mut raw_container = vec![0u8; req_len];
        if let Ok(written) = encode_container(
            CONTAINER_PROFILE_CACHE,
            cache_flags,
            fp.crc32(),
            0,
            &sections,
            &mut raw_container,
        ) {
            raw_container.truncate(written);
            let _ = ContainerView::parse(&raw_container);
            let _ = CalibrationProfile::decode(&raw_container, &fp);
        }
    }

    let signer: Option<&dyn SigningKeyPort> = if (mode & 0x04) != 0 {
        Some(&*TEST_SIGNING_KEY)
    } else {
        None
    };
    let crypto = AuditedCryptoProvider::new();
    if let Ok(sealed) = seal_container_sections_with_port(
        CONTAINER_PROFILE_CACHE,
        cache_flags,
        fp.crc32(),
        WallClockSec::ZERO,
        &sections,
        &crypto,
        signer,
    ) {
        let _ = ContainerView::parse(&sealed);
        let _ = verify_container_integrity(&sealed, &IntegrityPolicy::AllowUnsigned);
        let _ = verify_container_integrity(&sealed, &IntegrityPolicy::RequireContentHash);
        let _ = verify_container_integrity(
            &sealed,
            &IntegrityPolicy::RequireSignature(*TEST_VERIFYING_KEY),
        );
        let _ = CalibrationProfile::decode(&sealed, &fp);
    }

    // 3. Projection finite-float guard fuzzing over raw f32 bit patterns (NaN / Inf / f32::MAX).
    let floats: Vec<f32> = data
        .chunks_exact(4)
        .take(64)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if floats.len() >= 8 {
        let mid = floats.len() / 2;
        let sim = cosine_similarity(&floats[..mid], &floats[mid..]);
        assert!(sim.is_finite());

        let mut norm_vec = floats[..8].to_vec();
        assert!(normalize_in_place(&mut norm_vec).is_finite());
        assert!(norm_vec.iter().all(|v| v.is_finite()));

        let rows: Vec<Vec<f32>> = floats.chunks_exact(4).map(|c| c.to_vec()).collect();
        if rows.len() >= 2 {
            let basis = build_orthonormal_basis(&rows, 2);
            assert!(basis.iter().flatten().all(|v| v.is_finite()));
            let pcs = extract_principal_components(&rows, 2);
            assert!(pcs.iter().flatten().all(|v| v.is_finite()));
            assert!(linear_gram_alignment(&rows, &rows).is_finite());
        }
        let deltas = compute_2d_procrustes_phase_deltas_rad(
            PairLayout::HalfSplit,
            1,
            4,
            &floats[..4],
            &floats[4..8],
        );
        assert!(deltas.iter().all(|v| v.is_finite()));
        if let Some(summary) = RobustScalarSummary::from_values(&floats) {
            assert!(summary.mean.is_finite() && summary.std.is_finite() && summary.mad.is_finite());
            assert!(summary.high_bound().is_finite());
        }
        if let Some(hasher) = RademacherSimHash::new(8, DEFAULT_SIMHASH_SEED) {
            let _ = hasher.encode(&floats[..8]);
        }
    }
});
