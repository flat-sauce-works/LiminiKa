// name: apps/liminika/kit/tests/integrity_verify_conformance.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Four-pillar Shadow Mode 3 conformance and multi-pattern adversarial tamper-evidence tests for
//! [`IntegrityVerifyTarget`]:
//! - Compiles and runs under `--no-default-features` (WASM-clean port-injected deterministic
//!   crypto backend) with zero OS I/O, zero float, and zero external crate deps.
//! - Under `feature = "native"`, additionally verifies the full adversarial tamper matrix over
//!   real `AuditedCryptoProvider` (`BLAKE3`, `Ed25519 verify_strict`, `XChaCha20-Poly1305`).
//! - Under `feature = "llama"`, verifies `.lmnkc` calibration container `0xFF01`/`0xFF02`
//!   tamper detection on both verified and CRC-only fail-closed paths.

use liminika_kit::{
    DEFAULT_CONFORMANCE_DDMIN_EVALS, IntegrityMockFault, IntegrityVerifyTarget, InvariantCheckKind,
    VerifyHitCounts, VerifySuiteConfig, VerifyTargetKind, VerifyTargetPort, VerifyTargetSelector,
    format_conformance_report_json, format_conformance_suite_text, run_builtin_conformance_suite,
    run_conformance_for_target, run_conformance_for_target_with_hits,
    run_integrity_conformance_suite,
};
use liminika_runtime::{
    FramingReject, LMSL_BUCKET_ALIGNMENT, LMSL_HEADER_BYTES, LMSL_MAGIC, LMSL_MAX_BUCKET_BYTES,
    LMSL_TAG_BYTES, Lacuna, SEAL_SCHEME_XCHACHA20_POLY1305, SealFramePolicy, Unclassified,
    classify_seal_frame, find_host_path_fragment,
};
use liminika_shadow::{ProbeOpKind, SYNTHETIC_CONFINED_CANARY_ASCII};

fn assert_1_minimal<T: VerifyTargetPort>(
    target: &T,
    seed: u64,
    report: &liminika_kit::VerifyFailureReport,
) {
    let repro = target
        .evaluate_schedule(seed, &report.minimal_ops)
        .expect_err("minimal_ops must reproduce exact violation");
    assert_eq!(repro.invariant, report.violated_invariant);
    assert_eq!(
        repro.divergence.failure_code,
        report.first_divergence_cell.failure_code
    );
    for drop_idx in 0..report.minimal_ops.len() {
        let mut sub = Vec::with_capacity(report.minimal_ops.len() - 1);
        for (i, op) in report.minimal_ops.iter().enumerate() {
            if i != drop_idx {
                sub.push(*op);
            }
        }
        let still_same = matches!(
            target.evaluate_schedule(seed, &sub),
            Err(v)
                if v.invariant == report.violated_invariant
                    && v.divergence.failure_code == report.first_divergence_cell.failure_code
        );
        assert!(
            !still_same,
            "ddmin output must be strictly 1-minimal (drop_idx={drop_idx})"
        );
    }
}

#[test]
fn wasm_integrity_target_four_pillars_and_custom_selector_fail_closed() {
    // VerifyTargetSelector::Custom passed into run_builtin_conformance_suite must fail closed
    // instead of vacuously passing with 0 targets evaluated.
    let cfg = VerifySuiteConfig {
        start_seed: 0,
        seed_count: 2,
        steps_per_seed: 16,
        ddmin_max_evals: DEFAULT_CONFORMANCE_DDMIN_EVALS,
    };
    let custom_builtin = run_builtin_conformance_suite(VerifyTargetSelector::Custom, cfg);
    assert!(!custom_builtin.passed);
    assert_eq!(custom_builtin.targets_evaluated, 0);
    assert_eq!(
        custom_builtin
            .failure_report
            .as_ref()
            .map(|r| r.first_divergence_cell.failure_code),
        Some(901)
    );

    // Pillar 2 & 3: WASM-clean IntegrityVerifyTarget passes deterministically with strictly
    // positive hit counts across all 5 categories.
    let mut hits = VerifyHitCounts::default();
    let target = IntegrityVerifyTarget::wasm_deterministic();
    assert_eq!(target.target_kind(), VerifyTargetKind::Integrity);
    assert!(
        run_conformance_for_target_with_hits(
            &target,
            7,
            24,
            DEFAULT_CONFORMANCE_DDMIN_EVALS,
            &mut hits,
        )
        .is_none()
    );
    assert!(hits.shared_confined_interventions > 0);
    assert!(hits.non_empty_level1_replays > 0);
    assert!(hits.pre_body_zero_byte_rejects > 0);
    assert!(hits.lv0_reference_checks > 0);
    assert!(hits.fail_closed_veto_checks > 0);

    let rep_a = run_integrity_conformance_suite(cfg);
    let rep_b = run_integrity_conformance_suite(cfg);
    assert!(rep_a.passed, "wasm integrity suite failed: {rep_a:?}");
    assert_eq!(rep_a, rep_b);
    assert_eq!(rep_a.selector, VerifyTargetSelector::Integrity);
    assert_eq!(rep_a.targets_evaluated, 1);
    let summary = format_conformance_suite_text(&rep_a);
    assert!(summary.starts_with("VERIFY_OK target=integrity targets=1 "));

    // Pillar 1 & 4: Broken-verifier positive controls catch all 3 fault classes with strict
    // 1-minimality and harmless Schema v1 reports (zero host paths, zero raw canaries).
    let broken_digest =
        IntegrityVerifyTarget::with_mock_fault(IntegrityMockFault::AcceptTamperedDigest);
    let r1 = run_conformance_for_target(&broken_digest, 11, 24, DEFAULT_CONFORMANCE_DDMIN_EVALS)
        .expect("broken digest must fail");
    assert_eq!(
        r1.violated_invariant,
        InvariantCheckKind::FailClosedConfinement
    );
    assert_eq!(r1.first_divergence_cell.failure_code, 410);
    assert_eq!(r1.ddmin.minimal_len, 1);
    assert_eq!(r1.minimal_ops[0].kind, ProbeOpKind::PublicShadowCommit);
    assert_1_minimal(&broken_digest, 11, &r1);
    let j1 = format_conformance_report_json(&r1);
    assert_eq!(find_host_path_fragment(&j1), None);
    assert!(!j1.contains(SYNTHETIC_CONFINED_CANARY_ASCII));

    let broken_pq =
        IntegrityVerifyTarget::with_mock_fault(IntegrityMockFault::ConflateExteriorAsUndefined);
    let r2 = run_conformance_for_target(&broken_pq, 11, 24, DEFAULT_CONFORMANCE_DDMIN_EVALS)
        .expect("broken PQ exterior classification must fail");
    assert_eq!(
        r2.violated_invariant,
        InvariantCheckKind::MirrorReplayDeterminism
    );
    assert_eq!(r2.first_divergence_cell.failure_code, 420);
    assert_eq!(r2.ddmin.minimal_len, 1);
    assert_1_minimal(&broken_pq, 11, &r2);

    let broken_ni =
        IntegrityVerifyTarget::with_mock_fault(IntegrityMockFault::LeakConfinedTamperBitToPublic);
    let r3 = run_conformance_for_target(&broken_ni, 11, 24, DEFAULT_CONFORMANCE_DDMIN_EVALS)
        .expect("confined-to-public tamper leak must fail");
    assert_eq!(
        r3.violated_invariant,
        InvariantCheckKind::ZeroBitNonInterference
    );
    assert_eq!(r3.first_divergence_cell.failure_code, 430);
    assert_eq!(r3.ddmin.minimal_len, 1);
    assert_eq!(
        r3.minimal_ops[0].kind,
        ProbeOpKind::SyntheticConfinedIntervention
    );
    assert_1_minimal(&broken_ni, 11, &r3);

    // Stage 2 positive controls: stripped provenance (code 460) and unaligned base.lmnkb in .lmnkp (code 470).
    let broken_strip =
        IntegrityVerifyTarget::with_mock_fault(IntegrityMockFault::AcceptStrippedProvenance);
    let r4 = run_conformance_for_target(&broken_strip, 11, 24, DEFAULT_CONFORMANCE_DDMIN_EVALS)
        .expect("stripped provenance control must fail");
    assert_eq!(
        r4.violated_invariant,
        InvariantCheckKind::FailClosedConfinement
    );
    assert_eq!(r4.first_divergence_cell.failure_code, 460);
    assert_eq!(r4.ddmin.minimal_len, 1);
    assert_eq!(r4.minimal_ops[0].kind, ProbeOpKind::PublicShadowCommit);
    assert_1_minimal(&broken_strip, 11, &r4);

    let broken_align =
        IntegrityVerifyTarget::with_mock_fault(IntegrityMockFault::AcceptUnalignedBaseInPackage);
    let r5 = run_conformance_for_target(&broken_align, 11, 24, DEFAULT_CONFORMANCE_DDMIN_EVALS)
        .expect("unaligned base.lmnkb control must fail");
    assert_eq!(
        r5.violated_invariant,
        InvariantCheckKind::FailClosedConfinement
    );
    assert_eq!(r5.first_divergence_cell.failure_code, 470);
    assert_eq!(r5.ddmin.minimal_len, 1);
    assert_1_minimal(&broken_align, 11, &r5);

    // Stage 3 positive controls: 3-way LMSN cross-transplant (code 480) and stripped 0x0405 (481).
    let broken_lmsn =
        IntegrityVerifyTarget::with_mock_fault(IntegrityMockFault::AcceptCrossTransplantedLmsn);
    let r6 = run_conformance_for_target(&broken_lmsn, 11, 24, DEFAULT_CONFORMANCE_DDMIN_EVALS)
        .expect("cross-transplanted LMSN control must fail");
    assert_eq!(
        r6.violated_invariant,
        InvariantCheckKind::FailClosedConfinement
    );
    assert_eq!(r6.first_divergence_cell.failure_code, 480);
    assert_eq!(r6.ddmin.minimal_len, 1);
    assert_eq!(r6.minimal_ops[0].kind, ProbeOpKind::RequiredGuardVeto);
    assert_1_minimal(&broken_lmsn, 11, &r6);

    let broken_0405 =
        IntegrityVerifyTarget::with_mock_fault(IntegrityMockFault::AcceptStrippedRetainedRefs);
    let r7 = run_conformance_for_target(&broken_0405, 11, 24, DEFAULT_CONFORMANCE_DDMIN_EVALS)
        .expect("stripped 0x0405 retained-refs control must fail");
    assert_eq!(
        r7.violated_invariant,
        InvariantCheckKind::FailClosedConfinement
    );
    assert_eq!(r7.first_divergence_cell.failure_code, 481);
    assert_eq!(r7.ddmin.minimal_len, 1);
    assert_eq!(
        r7.minimal_ops[0].kind,
        ProbeOpKind::SyntheticConfinedIntervention
    );
    assert_1_minimal(&broken_0405, 11, &r7);

    // PQ LMSL 64-byte tag future scheme classifies as Exterior (not Undefined).
    let mut pq_64_tag = vec![0u8; LMSL_HEADER_BYTES + 4_096 + 64];
    pq_64_tag[0..4].copy_from_slice(&LMSL_MAGIC);
    pq_64_tag[4..6].copy_from_slice(&1u16.to_le_bytes());
    pq_64_tag[6..8].copy_from_slice(&4u16.to_le_bytes());
    pq_64_tag[8..10].copy_from_slice(&(LMSL_HEADER_BYTES as u16).to_le_bytes());
    pq_64_tag[12..16].copy_from_slice(&4_096u32.to_le_bytes());
    let lmsl_policy = SealFramePolicy {
        magic: LMSL_MAGIC,
        expected_version: 1,
        active_scheme: SEAL_SCHEME_XCHACHA20_POLY1305,
        active_header_bytes: LMSL_HEADER_BYTES,
        require_zero_flags: false,
        min_seal_scheme: 1,
        bucket_alignment: LMSL_BUCKET_ALIGNMENT,
        max_bucket_bytes: LMSL_MAX_BUCKET_BYTES,
        tag_bytes: LMSL_TAG_BYTES,
    };
    assert_eq!(
        classify_seal_frame(Unclassified::new(pq_64_tag.as_slice()), lmsl_policy)
            .err()
            .map(FramingReject::lacuna),
        Some(Lacuna::Exterior)
    );
}

#[cfg(feature = "native")]
#[test]
fn native_audited_crypto_integrity_conformance_suite_and_controls() {
    use liminika_kit::run_native_integrity_conformance_suite;

    let cfg = VerifySuiteConfig {
        start_seed: 20,
        seed_count: 4,
        steps_per_seed: 20,
        ddmin_max_evals: DEFAULT_CONFORMANCE_DDMIN_EVALS,
    };
    let rep = run_native_integrity_conformance_suite(cfg);
    assert!(rep.passed, "native integrity suite failed: {rep:?}");
    assert!(rep.hit_counts.shared_confined_interventions >= 4);
    assert!(rep.hit_counts.non_empty_level1_replays >= 4);
    assert!(rep.hit_counts.pre_body_zero_byte_rejects >= 4);
    assert!(rep.hit_counts.lv0_reference_checks >= 4);
    assert!(rep.hit_counts.fail_closed_veto_checks >= 8);

    // Native broken-verifier positive control also shrinks to 1-minimal.
    let broken =
        IntegrityVerifyTarget::native_with_mock_fault(IntegrityMockFault::AcceptTamperedDigest);
    let r = run_conformance_for_target(&broken, 3, 20, DEFAULT_CONFORMANCE_DDMIN_EVALS)
        .expect("native broken digest control must fail");
    assert_eq!(r.first_divergence_cell.failure_code, 410);
    assert_eq!(r.ddmin.minimal_len, 1);
    assert_1_minimal(&broken, 3, &r);
}

#[cfg(feature = "llama")]
#[test]
fn lmnkc_calibration_tamper_evidence_closed_on_both_verified_and_crc_paths() {
    use liminika_llm::{
        CalibrationConfig, CalibrationError, CalibrationFingerprint, CalibrationIntegrityPolicy,
        CalibrationProfile, RopeGeometry, RopeLayout, calibrate_from_probes,
    };
    use liminika_platform_crypto::{AuditedCryptoProvider, SigningKeyPair};
    use liminika_runtime::{
        ContainerView, SECTION_KIND_CONTENT_HASH, SECTION_KIND_SIGNATURE, SigningKeyPort,
    };

    let geom = RopeGeometry {
        layout: RopeLayout::HalfSplit,
        head_dim: 16,
        rotary_dim: 16,
        num_q_heads: 4,
        num_kv_heads: 2,
        num_layers: 4,
    };
    let probe_texts: Vec<String> = (0..12).map(|i| format!("neutral probe {i}")).collect();
    let probe_refs: Vec<&str> = probe_texts.iter().map(String::as_str).collect();
    let dim = geom.q_rot_len();
    let synth = |seed: u64| -> Vec<f32> {
        let mut s = seed;
        (0..dim)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 33) as f32) / ((1u64 << 31) as f32)) * 2.0 - 1.0
            })
            .collect()
    };
    let per_layer: Vec<Vec<Vec<f32>>> = (0..4usize)
        .map(|l| {
            (0..12usize)
                .map(|i| synth(10 * l as u64 + i as u64 + 1))
                .collect()
        })
        .collect();
    let fp = CalibrationFingerprint::new(0x1122_3344_5566_7788, [0x7Au8; 32], &probe_refs, geom);
    let cfg = CalibrationConfig {
        cka_target_layers: 2,
        prior_rank: 2,
        ..CalibrationConfig::default()
    };
    let profile = calibrate_from_probes(&per_layer, &probe_refs, fp, geom, cfg).expect("calibrate");

    let mut seed = [0x91u8; 32];
    let kp = SigningKeyPair::from_seed_zeroizing(&mut seed).expect("signing key");
    let vk = kp.verifying_key();
    let crypto = AuditedCryptoProvider::new();

    let signed_bytes = profile
        .encode_sealed(
            &crypto,
            Some((liminika_runtime::SigScheme::Ed25519, |msg: &[u8]| {
                kp.sign_message(msg)
                    .map_err(|_| liminika_runtime::CoreCryptoError::InvalidLength)
            })),
        )
        .expect("encode signed .lmnkc");

    // CRC-only decode MUST fail closed with IntegrityVerificationRequired when 0xFF01/0xFF02 exist.
    assert_eq!(
        CalibrationProfile::decode(&signed_bytes, &fp).unwrap_err(),
        CalibrationError::IntegrityVerificationRequired
    );

    // Verified decode succeeds with matching Ed25519 public key.
    let policy = CalibrationIntegrityPolicy::RequireSignature {
        scheme: liminika_runtime::SigScheme::Ed25519,
        public_key: vk.as_slice(),
    };
    let decoded = CalibrationProfile::decode_verified(
        Unclassified::new(signed_bytes.as_slice()),
        &fp,
        policy,
        &crypto,
        Some(&crypto),
    )
    .expect("verified .lmnkc decode");
    assert_eq!(decoded.fingerprint, fp);

    // Re-encoding with a 1-bit flip inside 0xFF02 signature payload or 0xFF01 hash payload
    // proves cryptographic rejection on verified decode and fail-closed on CRC-only decode.
    let view = ContainerView::parse(&signed_bytes).expect("parse signed .lmnkc");
    let mut bad_sig = view
        .find_section(SECTION_KIND_SIGNATURE)
        .expect("0xFF02")
        .1
        .to_vec();
    let last = bad_sig.len() - 1;
    bad_sig[last] ^= 0x01;
    let mut bad_hash = view
        .find_section(SECTION_KIND_CONTENT_HASH)
        .expect("0xFF01")
        .1
        .to_vec();
    let hlast = bad_hash.len() - 1;
    bad_hash[hlast] ^= 0x01;

    let mut secs_sig: Vec<liminika_runtime::SectionInput<'_>> = Vec::new();
    for idx in 0..view.section_count() {
        if let Some((entry, data)) = view.section_at(idx)
            && entry.kind < SECTION_KIND_SIGNATURE
        {
            secs_sig.push(liminika_runtime::SectionInput {
                kind: entry.kind,
                flags: 0,
                payload: data,
            });
        }
    }
    secs_sig.push(liminika_runtime::SectionInput {
        kind: SECTION_KIND_SIGNATURE,
        flags: 0,
        payload: &bad_sig,
    });
    let req_s = liminika_runtime::required_container_len(&secs_sig).expect("req s");
    let mut re_sig = vec![0u8; req_s];
    let ws = liminika_runtime::encode_container(
        view.header().profile_kind,
        view.header().container_flags,
        view.header().topology_crc32,
        0,
        &secs_sig,
        &mut re_sig,
    )
    .expect("re-encode bad sig");
    re_sig.truncate(ws);
    assert_eq!(
        CalibrationProfile::decode_verified(
            Unclassified::new(re_sig.as_slice()),
            &fp,
            policy,
            &crypto,
            Some(&crypto),
        )
        .unwrap_err(),
        CalibrationError::SignatureVerificationFailed
    );
    assert_eq!(
        CalibrationProfile::decode(&re_sig, &fp).unwrap_err(),
        CalibrationError::IntegrityVerificationRequired
    );

    let mut secs_hash: Vec<liminika_runtime::SectionInput<'_>> = Vec::new();
    for idx in 0..view.section_count() {
        if let Some((entry, data)) = view.section_at(idx)
            && entry.kind < SECTION_KIND_CONTENT_HASH
        {
            secs_hash.push(liminika_runtime::SectionInput {
                kind: entry.kind,
                flags: 0,
                payload: data,
            });
        }
    }
    secs_hash.push(liminika_runtime::SectionInput {
        kind: SECTION_KIND_CONTENT_HASH,
        flags: 0,
        payload: &bad_hash,
    });
    let req_h = liminika_runtime::required_container_len(&secs_hash).expect("req h");
    let mut re_hash = vec![0u8; req_h];
    let wh = liminika_runtime::encode_container(
        view.header().profile_kind,
        view.header().container_flags,
        view.header().topology_crc32,
        0,
        &secs_hash,
        &mut re_hash,
    )
    .expect("re-encode bad hash");
    re_hash.truncate(wh);
    assert_eq!(
        CalibrationProfile::decode_verified(
            Unclassified::new(re_hash.as_slice()),
            &fp,
            CalibrationIntegrityPolicy::RequireContentHash,
            &crypto,
            Some(&crypto),
        )
        .unwrap_err(),
        CalibrationError::ContentHashMismatch
    );
    assert_eq!(
        CalibrationProfile::decode(&re_hash, &fp).unwrap_err(),
        CalibrationError::IntegrityVerificationRequired
    );
}

fn assert_crypto_backend_contract<B: liminika_kit::IntegrityTargetBackend>(backend: &B) {
    use liminika_runtime::{
        AeadScheme, BLAKE3_DIGEST_BYTES, CoreCryptoError, HashScheme, MAX_PUBLIC_KEY_BYTES,
        MAX_SIGNATURE_BYTES, SigScheme, XCHACHA20_KEY_BYTES, XCHACHA20_NONCE_BYTES,
        XCHACHA20_TAG_BYTES,
    };

    // 1. DigestPort: short buffer rejection + chunk-boundary invariance.
    let mut short_out = [0u8; BLAKE3_DIGEST_BYTES - 1];
    assert_eq!(
        backend.digest_chunks(HashScheme::Blake3, &[b"abc"], &mut short_out),
        Err(CoreCryptoError::BufferTooSmall)
    );
    let mut d_whole = [0u8; BLAKE3_DIGEST_BYTES];
    let mut d_split = [0u8; BLAKE3_DIGEST_BYTES];
    assert_eq!(
        backend.digest_chunks(HashScheme::Blake3, &[b"hello world"], &mut d_whole),
        Ok(BLAKE3_DIGEST_BYTES)
    );
    assert_eq!(
        backend.digest_chunks(
            HashScheme::Blake3,
            &[b"hello", b" ", b"world"],
            &mut d_split
        ),
        Ok(BLAKE3_DIGEST_BYTES)
    );
    assert_eq!(d_whole, d_split);

    // 2. SignatureVerifierPort: all 8 Ed25519 small-order torsion points, wrong lengths, error
    //    precedence, and valid sign/verify roundtrip.
    let weak_keys: [[u8; 32]; 8] = [
        [0u8; 32],
        [
            0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0,
        ],
        [
            0xc7, 0x17, 0x6a, 0x70, 0x3d, 0x4d, 0xd8, 0x4f, 0xba, 0x3c, 0x0b, 0x76, 0x0d, 0x10,
            0x67, 0x0f, 0x2a, 0x20, 0x53, 0xfa, 0x2c, 0x39, 0xcc, 0xc6, 0x4e, 0xc7, 0xfd, 0x77,
            0x92, 0xac, 0x03, 0x7a,
        ],
        [
            0x26, 0xe8, 0x95, 0x8f, 0xc2, 0xb2, 0x27, 0xb0, 0x45, 0xc3, 0xf4, 0x89, 0xf2, 0xef,
            0x98, 0xf0, 0xd5, 0xdf, 0xac, 0x05, 0xd3, 0xc6, 0x33, 0x39, 0xb1, 0x38, 0x02, 0x88,
            0x6d, 0x53, 0xfc, 0x05,
        ],
        [
            0xec, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff, 0xff, 0x7f,
        ],
        [
            0x26, 0xe8, 0x95, 0x8f, 0xc2, 0xb2, 0x27, 0xb0, 0x45, 0xc3, 0xf4, 0x89, 0xf2, 0xef,
            0x98, 0xf0, 0xd5, 0xdf, 0xac, 0x05, 0xd3, 0xc6, 0x33, 0x39, 0xb1, 0x38, 0x02, 0x88,
            0x6d, 0x53, 0xfc, 0x85,
        ],
        [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0x80,
        ],
        [
            0xc7, 0x17, 0x6a, 0x70, 0x3d, 0x4d, 0xd8, 0x4f, 0xba, 0x3c, 0x0b, 0x76, 0x0d, 0x10,
            0x67, 0x0f, 0x2a, 0x20, 0x53, 0xfa, 0x2c, 0x39, 0xcc, 0xc6, 0x4e, 0xc7, 0xfd, 0x77,
            0x92, 0xac, 0x03, 0xfa,
        ],
    ];
    let dummy_sig = [0x22u8; 64];
    for (idx, weak) in weak_keys.iter().enumerate() {
        assert_eq!(
            backend.validate_public_key(SigScheme::Ed25519, weak),
            Err(CoreCryptoError::InvalidKey),
            "weak key index {idx} must be rejected"
        );
        assert_eq!(
            backend.verify_strict(SigScheme::Ed25519, weak, b"msg", &dummy_sig),
            Err(CoreCryptoError::InvalidKey),
            "verify_strict must reject weak key index {idx}"
        );
    }
    let oversized_pk = vec![0x11u8; MAX_PUBLIC_KEY_BYTES + 1];
    let oversized_sig = vec![0x22u8; MAX_SIGNATURE_BYTES + 1];
    assert_eq!(
        backend.validate_public_key(SigScheme::Ed25519, &oversized_pk),
        Err(CoreCryptoError::InvalidKey)
    );
    assert_eq!(
        backend.verify_strict(SigScheme::Ed25519, &oversized_pk, b"msg", &oversized_sig),
        Err(CoreCryptoError::InvalidKey)
    );
    assert_eq!(
        backend.verify_strict(SigScheme::Ed25519, &[0u8; 32], b"msg", &oversized_sig),
        Err(CoreCryptoError::InvalidLength)
    );
    assert_eq!(
        backend.verify_strict(SigScheme::Ed25519, &[1u8; 16], b"msg", &[0u8; 32]),
        Err(CoreCryptoError::InvalidKey)
    );

    let signer = backend.signing_key_for_seed(0x51A7_1001).expect("signer");
    let vk = signer.verifying_key_bytes();
    assert_eq!(backend.validate_public_key(SigScheme::Ed25519, vk), Ok(()));
    let sig = signer.sign_message(b"parity-msg").expect("sign");
    assert_eq!(
        backend.verify_strict(SigScheme::Ed25519, vk, b"parity-msg", &sig),
        Ok(())
    );
    assert_eq!(
        backend.verify_strict(SigScheme::Ed25519, vk, b"parity-msg", &sig[..32]),
        Err(CoreCryptoError::InvalidLength)
    );
    let mut bad_sig = sig.clone();
    bad_sig[0] ^= 0x80;
    assert_eq!(
        backend.verify_strict(SigScheme::Ed25519, vk, b"parity-msg", &bad_sig),
        Err(CoreCryptoError::SignatureVerificationFailed)
    );

    // 3. AeadCipherPort: all-zero key, all-zero 24 B nonce, wrong lengths, short tag, tampered
    //    tag/AAD/ciphertext, full buffer zero-scrubbing on every error path, and valid roundtrip.
    let key = [0x42u8; XCHACHA20_KEY_BYTES];
    let nonce = [0x24u8; XCHACHA20_NONCE_BYTES];
    let zero_key = [0u8; XCHACHA20_KEY_BYTES];
    let zero_nonce = [0u8; XCHACHA20_NONCE_BYTES];
    let aad = b"LMNK-V1-PARITY-AAD";
    let mut tag = [0u8; XCHACHA20_TAG_BYTES];

    let seal_err_cases: [(&[u8], &[u8], usize, CoreCryptoError); 5] = [
        (
            &[0x11u8; 16],
            &nonce,
            XCHACHA20_TAG_BYTES,
            CoreCryptoError::InvalidKey,
        ),
        (
            &zero_key,
            &nonce,
            XCHACHA20_TAG_BYTES,
            CoreCryptoError::InvalidKey,
        ),
        (
            &key,
            &[0x22u8; 12],
            XCHACHA20_TAG_BYTES,
            CoreCryptoError::InvalidNonce,
        ),
        (
            &key,
            &zero_nonce,
            XCHACHA20_TAG_BYTES,
            CoreCryptoError::InvalidNonce,
        ),
        (
            &key,
            &nonce,
            XCHACHA20_TAG_BYTES - 1,
            CoreCryptoError::BufferTooSmall,
        ),
    ];
    for (k, n, tag_len, expected) in seal_err_cases {
        let mut buf = vec![0xAAu8; 32];
        let mut t = vec![0u8; tag_len];
        assert_eq!(
            backend.seal_in_place(AeadScheme::XChaCha20Poly1305, k, n, aad, &mut buf, &mut t),
            Err(expected)
        );
        assert!(
            buf.iter().all(|&b| b == 0),
            "seal_in_place must zero-scrub buffer on {expected:?}"
        );
    }

    for len in [0usize, 1, 15, 16, 64] {
        let plain: Vec<u8> = (0..len).map(|i| ((i * 29) ^ 0x5A) as u8).collect();
        let mut work = plain.clone();
        assert_eq!(
            backend.seal_in_place(
                AeadScheme::XChaCha20Poly1305,
                &key,
                &nonce,
                aad,
                &mut work,
                &mut tag,
            ),
            Ok(XCHACHA20_TAG_BYTES)
        );
        let ct = work.clone();

        // open_in_place rejects all-zero key/nonce, wrong lengths, and bad tags AND zero-scrubs.
        type OpenErrCase<'a> = (&'a [u8], &'a [u8], &'a [u8], &'a [u8], CoreCryptoError);
        let mut bad_tag = tag;
        bad_tag[0] ^= 0x01;
        let open_err_cases: [OpenErrCase<'_>; 7] = [
            (
                &[0x11u8; 16],
                &nonce,
                aad,
                &tag,
                CoreCryptoError::InvalidKey,
            ),
            (&zero_key, &nonce, aad, &tag, CoreCryptoError::InvalidKey),
            (
                &key,
                &[0x22u8; 12],
                aad,
                &tag,
                CoreCryptoError::InvalidNonce,
            ),
            (&key, &zero_nonce, aad, &tag, CoreCryptoError::InvalidNonce),
            (&key, &nonce, aad, &tag[..8], CoreCryptoError::InvalidLength),
            (
                &key,
                &nonce,
                aad,
                &bad_tag,
                CoreCryptoError::AuthenticationFailed,
            ),
            (
                &key,
                &nonce,
                b"WRONG-AAD",
                &tag,
                CoreCryptoError::AuthenticationFailed,
            ),
        ];
        for (k, n, a, t, expected) in open_err_cases {
            let mut attempt = if ct.is_empty() {
                vec![0xBBu8; 8]
            } else {
                ct.clone()
            };
            assert_eq!(
                backend.open_in_place(AeadScheme::XChaCha20Poly1305, k, n, a, &mut attempt, t),
                Err(expected)
            );
            assert!(
                attempt.iter().all(|&b| b == 0),
                "open_in_place must zero-scrub buffer on {expected:?}"
            );
        }

        // Valid open recovers exact plaintext.
        assert_eq!(
            backend.open_in_place(
                AeadScheme::XChaCha20Poly1305,
                &key,
                &nonce,
                aad,
                &mut work,
                &tag,
            ),
            Ok(())
        );
        assert_eq!(work, plain);
    }

    // AAD vs ciphertext boundary separation: ("ab", "cd") != ("abc", "d").
    let mut b1 = b"cd".to_vec();
    let mut t1 = [0u8; XCHACHA20_TAG_BYTES];
    assert_eq!(
        backend.seal_in_place(
            AeadScheme::XChaCha20Poly1305,
            &key,
            &nonce,
            b"ab",
            &mut b1,
            &mut t1,
        ),
        Ok(XCHACHA20_TAG_BYTES)
    );
    let mut b2 = b"d".to_vec();
    let mut t2 = [0u8; XCHACHA20_TAG_BYTES];
    assert_eq!(
        backend.seal_in_place(
            AeadScheme::XChaCha20Poly1305,
            &key,
            &nonce,
            b"abc",
            &mut b2,
            &mut t2,
        ),
        Ok(XCHACHA20_TAG_BYTES)
    );
    assert_ne!(t1, t2);
}

#[test]
fn wasm_and_native_crypto_backends_share_identical_error_and_scrub_contracts() {
    let wasm = liminika_kit::WasmDeterministicCryptoBackend::new();
    assert_crypto_backend_contract(&wasm);

    #[cfg(feature = "native")]
    {
        let native = liminika_kit::NativeAuditedCryptoBackend::new();
        assert_crypto_backend_contract(&native);
    }
}
