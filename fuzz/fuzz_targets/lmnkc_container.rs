// name: fuzz/fuzz_targets/lmnkc_container.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! libFuzzer target exercising `LMNK` containers, `.lmnkb`, `LMSR`, `LMSN`, and trace codecs.

#![no_main]
#![forbid(unsafe_code)]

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
use liminika_platform_crypto::{AuditedCryptoProvider, SigningKeyPair};
use liminika_projection::{
    DEFAULT_SIMHASH_SEED, PairLayout, RademacherSimHash, RobustScalarSummary,
    build_orthonormal_basis, compute_2d_procrustes_phase_deltas_rad, cosine_similarity,
    extract_principal_components, linear_gram_alignment, normalize_in_place,
};
use liminika_runtime::{
    ArtifactOriginKind, ArtifactProvenance, BaseArtifactPolicy, CallerDecidedPolicy,
    ConfinedRetainedSealInput, CounterNonceSource, IngressEventKind, IngressSkeletonEntry,
    IntegrityPolicy, LMSN_SEAL_SCHEME_XCHACHA20_POLY1305, LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
    Level1ChainedSegmentBundle, Level1ShadowTraceBundle, Level1TraceBundle, Level2ReplayPayload,
    LocalBlobStore, OfficialPermissivePolicy, PublicRetainedNodeEncodeInput,
    RETAINED_NODE_SCHEMA_V1, RetainedNodeHeader, RetainedRecordKind, RetainedRecordMeta,
    ShadowTraceRecord, SigningKeyPort, SlotId, SlotKek, SlotKeyRing, TraceChannel,
    TraceRetainedRefEntry, TraceSegmentChainMeta, Unclassified, VerifyingPublicKey,
    compute_opaque_payload_digest, decode_level1_chained_segment_container,
    decode_level1_trace_container, decode_public_retained_node_lmnkb,
    encode_level1_chained_segment_container_signed_with_digest, encode_level1_trace_container,
    encode_lmnkb_with_port, encode_public_retained_node_lmnkb, seal_confined_retained_node,
    seal_container_sections_with_port, seal_level2_replay_snapshot, seal_slot_bytes,
    unseal_confined_retained_node, unseal_level2_replay_snapshot, unseal_slot_bytes,
    verify_container_integrity_with_port, verify_lmnkb_with_port,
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
    let crypto = AuditedCryptoProvider::new();
    let _ = ContainerView::parse(data);
    let _ = verify_container_integrity_with_port(
        Unclassified::new(data),
        &IntegrityPolicy::AllowUnsigned,
        &crypto,
        &crypto,
    );
    let _ = verify_container_integrity_with_port(
        Unclassified::new(data),
        &IntegrityPolicy::RequireContentHash,
        &crypto,
        &crypto,
    );
    let _ = verify_container_integrity_with_port(
        Unclassified::new(data),
        &IntegrityPolicy::RequireSignature(TEST_VERIFYING_KEY.clone()),
        &crypto,
        &crypto,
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
    let _ = decode_level1_trace_container(data, &crypto);
    let _ = decode_level1_chained_segment_container(data, &crypto);
    let _ = RetainedNodeHeader::from_le_bytes(data);
    let _ = decode_public_retained_node_lmnkb(
        data,
        0,
        None,
        &BaseArtifactPolicy::AllowUnsigned,
        &crypto,
        &crypto,
    );
    let _ = ArtifactProvenance::from_le_bytes(data, true);
    let _ = verify_lmnkb_with_port(
        Unclassified::new(data),
        &BaseArtifactPolicy::AllowUnsigned,
        None,
        &crypto,
        &crypto,
    );
    let _ = verify_lmnkb_with_port(
        Unclassified::new(data),
        &BaseArtifactPolicy::RequireTrustedSigner(TEST_VERIFYING_KEY.clone()),
        None,
        &crypto,
        &crypto,
    );
    let mut fuzz_kek_raw = [0x3Cu8; 32];
    if let Ok(fuzz_kek) = SlotKek::from_bytes_zeroizing(&mut fuzz_kek_raw) {
        let _ = unseal_level2_replay_snapshot(data, 1, &fuzz_kek, &crypto);
        let _ =
            unseal_confined_retained_node(data, 1, 0, &[0x11u8; 32], &fuzz_kek, &crypto, &crypto);
    }
    let wm_store = liminika_runtime::MemoryBlobStore::new();
    let _ = wm_store.put_blob(&liminika_runtime::public_retained_watermark_key(0), data);
    if let Ok(mut pub_ret) = liminika_runtime::PublicRetainedStore::new(
        0,
        0,
        "MIT",
        "fuzz",
        liminika_runtime::RetainedStoreConfig::default(),
    ) {
        let _ = pub_ret.load_watermarks_checkpoint(
            &wm_store,
            &BaseArtifactPolicy::AllowUnsigned,
            &crypto,
            &crypto,
        );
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
        0,
        &sections,
        &crypto,
        signer,
    ) {
        let _ = ContainerView::parse(&sealed);
        let _ = verify_container_integrity_with_port(
            Unclassified::new(sealed.as_slice()),
            &IntegrityPolicy::AllowUnsigned,
            &crypto,
            &crypto,
        );
        let _ = verify_container_integrity_with_port(
            Unclassified::new(sealed.as_slice()),
            &IntegrityPolicy::RequireContentHash,
            &crypto,
            &crypto,
        );
        let _ = verify_container_integrity_with_port(
            Unclassified::new(sealed.as_slice()),
            &IntegrityPolicy::RequireSignature(TEST_VERIFYING_KEY.clone()),
            &crypto,
            &crypto,
        );
        let _ = CalibrationProfile::decode(&sealed, &fp);
    }

    // 2a. Structure-aware standalone .lmnkb + ArtifactProvenance + policy separation fuzzing.
    if (mode & 0x10) != 0 {
        let domain_tag = u64::from_le_bytes(take_fixed::<8>(body, &mut 0usize));
        let origin = ArtifactOriginKind::from_code((mode & 0x03) + 1)
            .unwrap_or(ArtifactOriginKind::Authored);
        let spdx = if (mode & 0x20) != 0 {
            "MIT OR Apache-2.0"
        } else {
            "Proprietary-Internal-1.0"
        };
        if let Ok(prov) = ArtifactProvenance::new_root(origin, domain_tag, spdx, "fuzz-producer") {
            let base_secs = [SectionInput {
                kind: 0x0500,
                flags: 0,
                payload: &body[..body.len().min(128)],
            }];
            if let Ok(lmnkb) =
                encode_lmnkb_with_port(domain_tag, fp.crc32(), &prov, &base_secs, &crypto, signer)
            {
                let policy = if signer.is_some() {
                    BaseArtifactPolicy::RequireTrustedSigner(TEST_VERIFYING_KEY.clone())
                } else {
                    BaseArtifactPolicy::RequireContentHash
                };
                if let Ok(verified) = verify_lmnkb_with_port(
                    Unclassified::new(&lmnkb),
                    &policy,
                    None,
                    &crypto,
                    &crypto,
                ) {
                    let _ = verified.evaluate_admission(&OfficialPermissivePolicy::new());
                    let _ = verified.evaluate_admission(&CallerDecidedPolicy::allow_all());
                }
                let mut flipped = lmnkb;
                let idx = usize::from(body[0]) % flipped.len();
                flipped[idx] ^= 0x01;
                assert!(
                    verify_lmnkb_with_port(
                        Unclassified::new(&flipped),
                        &BaseArtifactPolicy::RequireContentHash,
                        None,
                        &crypto,
                        &crypto,
                    )
                    .is_err()
                );
            }
        }
    }

    // 2b. Structure-aware Level-1 LMNK (profile=3) & Level-2 LMSR self-framing / cross-format
    //     transplant fuzzing (`LMSL` <-> `LMSR` rejection under identical SlotKek).
    if (mode & 0x08) != 0 {
        let mut rec = ShadowTraceRecord::empty();
        rec.step_index = u64::from(mode);
        rec.space_id = u32::from(body[0] & 0x0F);
        rec.space_epoch = u32::from(body[1]);
        rec.selected_cost = u32::from(body[2]);
        rec.selected_branch_tag = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
        rec.channel = TraceChannel::Routine.code();
        rec.shadow_status = 2;
        rec.outcome_lacuna = 1;
        rec.selected_slot = 0;

        let mut ing = IngressSkeletonEntry::empty();
        ing.step_index = u64::from(mode);
        ing.now_unix_sec = u64::from(body[1]) * 60;
        ing.space_id = u32::from(body[0] & 0x0F);
        ing.query_sig = rec.selected_branch_tag;
        ing.event_kind = IngressEventKind::PublicNominal;
        ing.conflict_q7 = body[2] & 0x7F;
        ing.hop_budget = 4;

        let bundle = Level1TraceBundle {
            public_base_crc32: fp.crc32(),
            critical_overflow_count: 0,
            routine_coalesced_count: 0,
            records: vec![rec],
            ingress: vec![ing],
        };
        let mut l1_digest = [0xAAu8; 32];
        if let Ok(lvl1) = encode_level1_trace_container(&bundle, &crypto) {
            let (decoded, digest) = decode_level1_trace_container(&lvl1, &crypto)
                .expect("freshly encoded Level-1 trace container must decode");
            assert_eq!(decoded.records.len(), 1);
            assert_eq!(decoded.ingress.len(), 1);
            l1_digest = digest;
            let mut mutated_l1 = lvl1;
            let flip_at = usize::from(body[2]) % mutated_l1.len();
            mutated_l1[flip_at] ^= 0x01;
            let _ = decode_level1_trace_container(&mutated_l1, &crypto);
        }
        let mut lmsr_kek_raw = [0x5Du8; 32];
        if let Ok(lmsr_kek) = SlotKek::from_bytes_zeroizing(&mut lmsr_kek_raw) {
            let nonce_src = CounterNonceSource::new(u64::from(mode) + 7);
            let payload = Level2ReplayPayload {
                public_base_crc32: fp.crc32(),
                level1_blake3: l1_digest,
                confined_records: &[rec],
                opaque_payload: &body[..body.len().min(64)],
            };
            if let Ok(sealed_l2) =
                seal_level2_replay_snapshot(&payload, &lmsr_kek, &crypto, &nonce_src)
            {
                assert!(
                    unseal_level2_replay_snapshot(
                        &sealed_l2,
                        LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
                        &lmsr_kek,
                        &crypto,
                    )
                    .is_ok()
                );
                // PQ self-framing LMSR header_bytes@8..10 mutation & min_seal_scheme downgrade.
                let mut bad_l2 = sealed_l2.clone();
                bad_l2[8] ^= 0x08;
                assert!(
                    unseal_level2_replay_snapshot(
                        &bad_l2,
                        LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
                        &lmsr_kek,
                        &crypto,
                    )
                    .is_err()
                );
                assert!(
                    unseal_level2_replay_snapshot(
                        &sealed_l2,
                        LMSR_SEAL_SCHEME_XCHACHA20_POLY1305 + 1,
                        &lmsr_kek,
                        &crypto,
                    )
                    .is_err()
                );
                // Cross-format LMSR -> LMSL transplant under identical SlotKek MUST fail closed.
                let mut same_kek_raw = [0x5Du8; 32];
                if let Ok(same_kek) = SlotKek::from_bytes_zeroizing(&mut same_kek_raw)
                    && let Ok(ring) = SlotKeyRing::new(same_kek, None)
                {
                    assert!(
                        unseal_slot_bytes(&sealed_l2, SlotId::SlotA, [0x11; 32], 1, &ring, &crypto)
                            .is_err()
                    );
                    if let Ok(lmsl) = seal_slot_bytes(
                        b"LMNK",
                        SlotId::SlotA,
                        1,
                        [0x11; 32],
                        &ring,
                        &crypto,
                        &nonce_src,
                    ) {
                        assert!(
                            unseal_level2_replay_snapshot(
                                &lmsl,
                                LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
                                &lmsr_kek,
                                &crypto,
                            )
                            .is_err()
                        );
                        // 3-way LMSL <-> LMSR <-> LMSN cross-format transplant rejection under
                        // identical SlotKek + `.lmnkb 0x0500/0x0501` + `0x0405` chained trace.
                        let ret_payload = &body[..body.len().min(64)];
                        if let Ok(pdig) = compute_opaque_payload_digest(&crypto, ret_payload) {
                            let meta = RetainedRecordMeta {
                                span_id: 1,
                                epoch: 1,
                                scope_key: 1,
                                generation: 1,
                                kind: RetainedRecordKind::Fact,
                                payload_digest: pdig,
                            };
                            if let Ok(lmsn) = seal_confined_retained_node(
                                &ConfinedRetainedSealInput::new(
                                    0x0500,
                                    [0x11; 32],
                                    0,
                                    (1, 1),
                                    &[],
                                    &[(meta, ret_payload)],
                                ),
                                &lmsr_kek,
                                &crypto,
                                &nonce_src,
                            ) {
                                assert!(
                                    unseal_confined_retained_node(
                                        &lmsn,
                                        LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
                                        0x0500,
                                        &[0x11; 32],
                                        &lmsr_kek,
                                        &crypto,
                                        &crypto,
                                    )
                                    .is_ok()
                                );
                                assert!(
                                    unseal_confined_retained_node(
                                        &lmsl,
                                        LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
                                        0x0500,
                                        &[0x11; 32],
                                        &lmsr_kek,
                                        &crypto,
                                        &crypto,
                                    )
                                    .is_err()
                                );
                                assert!(
                                    unseal_confined_retained_node(
                                        &sealed_l2,
                                        LMSN_SEAL_SCHEME_XCHACHA20_POLY1305,
                                        0x0500,
                                        &[0x11; 32],
                                        &lmsr_kek,
                                        &crypto,
                                        &crypto,
                                    )
                                    .is_err()
                                );
                                assert!(
                                    unseal_slot_bytes(
                                        &lmsn,
                                        SlotId::SlotA,
                                        [0x11; 32],
                                        1,
                                        &ring,
                                        &crypto,
                                    )
                                    .is_err()
                                );
                                assert!(
                                    unseal_level2_replay_snapshot(
                                        &lmsn,
                                        LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
                                        &lmsr_kek,
                                        &crypto,
                                    )
                                    .is_err()
                                );
                            }
                            let hdr = RetainedNodeHeader {
                                schema_version: RETAINED_NODE_SCHEMA_V1,
                                depth: 0,
                                child_count: 0,
                                record_count: 1,
                                min_epoch: 1,
                                max_epoch: 1,
                                total_payload_bytes: ret_payload.len() as u64,
                                node_flags: 0,
                            };
                            if let Ok((pub_node, node_dig)) = encode_public_retained_node_lmnkb(
                                &PublicRetainedNodeEncodeInput {
                                    domain_tag: 0x0500,
                                    topology_crc32: fp.crc32(),
                                    header: hdr,
                                    child_digests: &[],
                                    records: &[(meta, ret_payload)],
                                    declared_license_spdx: "MIT",
                                    producer_tag: "fuzz-ret",
                                },
                                &crypto,
                                signer,
                            ) {
                                let _ = decode_public_retained_node_lmnkb(
                                    &pub_node,
                                    0x0500,
                                    Some(&node_dig),
                                    &BaseArtifactPolicy::RequireContentHash,
                                    &crypto,
                                    &crypto,
                                );
                                let chained = Level1ChainedSegmentBundle {
                                    shadow: Level1ShadowTraceBundle {
                                        base: bundle,
                                        decay_unit_sec: 0,
                                        header_flags: 0,
                                        shadow_ingress: Vec::new(),
                                    },
                                    chain: TraceSegmentChainMeta {
                                        segment_index: 0,
                                        start_step_index: 0,
                                        prev_segment_blake3: [0u8; 32],
                                    },
                                    retained_refs: vec![TraceRetainedRefEntry {
                                        step_index: u64::from(mode),
                                        domain_tag: 0x0500,
                                        node_blake3: node_dig,
                                    }],
                                };
                                if let Ok((c_bytes, _)) =
                                    encode_level1_chained_segment_container_signed_with_digest(
                                        &chained, &crypto, None,
                                    )
                                {
                                    let _ =
                                        decode_level1_chained_segment_container(&c_bytes, &crypto);
                                }
                            }
                        }
                    }
                }
            }
        }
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
