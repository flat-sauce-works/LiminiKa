// name: apps/liminika/kit/src/shadow/verify/integrity_target.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Port-injected WASM-compatible Shadow Mode 3 cryptographic tamper-evidence conformance target
//! ([`IntegrityVerifyTarget`], `0` unsafe, `0` float, `0` OS I/O, `0` external deps under
//! `--no-default-features`).
//!
//! Exercises multi-pattern tamper detection across unified `LMNK` containers (`0xFF01`/`0xFF02`),
//! Level-1 `Trace` signed containers, `.lmnkp` packages, `LMSL` slot seals, `LMSR` replay
//! snapshots, `LMSN` confined retained nodes, PQ framing (`Lacuna::Exterior` vs
//! `Lacuna::Undefined`), weak key rejection, and paired-world `Confined` tamper `Public` 0-bit
//! non-interference. Under `feature = "native"`, `IntegrityVerifyTarget::native` wires real
//! `AuditedCryptoProvider` primitives.

use liminika_runtime::{
    CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_SNAPSHOT, CONTAINER_PROFILE_STATE,
    CONTAINER_PROFILE_TRACE, ContainerError, ContainerView, CryptoFrameKind, CryptoFramePolicy,
    FramingReject, HashScheme, IngressEventKind, IngressSkeletonEntry, IntegrityError,
    IntegrityPolicy, IntegrityTrustLevel, LMNKP_ENTRY_SOURCE, LMSL_BUCKET_ALIGNMENT,
    LMSL_HEADER_BYTES, LMSL_MAGIC, LMSL_MAX_BUCKET_BYTES, LMSL_TAG_BYTES,
    LMSR_SEAL_SCHEME_XCHACHA20_POLY1305, Lacuna, Level1ShadowTraceBundle, Level1TraceBundle,
    Level2ReplayPayload, LmnkPackageBuilder, SEAL_SCHEME_XCHACHA20_POLY1305,
    SECTION_KIND_BOUND_BANK, SECTION_KIND_CONTENT_HASH, SECTION_KIND_KERNEL_STATE,
    SECTION_KIND_SIGNATURE, SealFramePolicy, SectionInput, ShadowTraceRecord, SigScheme,
    SignatureStatus, SigningKeyPort, SlotId, SlotKek, SlotKeyRing, SlotSealError, TraceChannel,
    Unclassified, VerifyingPublicKey, classify_crypto_frame, classify_seal_frame,
    decode_level1_shadow_trace_container_with_policy, encode_container,
    encode_level1_shadow_trace_container_signed, find_host_path_fragment, required_container_len,
    seal_container_sections_with_port, seal_level2_replay_snapshot, seal_slot_bytes,
    unseal_level2_replay_snapshot, unseal_slot_bytes, verify_archive_entries_integrity_with_port,
    verify_container_integrity_with_port, verify_lmnkp_with_port,
};
use liminika_shadow::{ProbeOp, ProbeOpKind, SYNTHETIC_CONFINED_CANARY_ASCII, SplitMix64};

#[cfg(feature = "native")]
pub use crate::shadow::verify::integrity_backends::NativeAuditedCryptoBackend;
pub use crate::shadow::verify::integrity_backends::{
    IntegrityTargetBackend, WasmDeterministicCryptoBackend,
};
use crate::shadow::verify::integrity_base_checks::{
    check_base_artifact_tamper_and_stripping, check_base_pq_exterior_and_smuggling,
    check_base_two_axis_and_policies, check_package_four_element_and_cache_reject,
};
use crate::shadow::verify::integrity_retained_checks::{
    check_lmsn_three_way_transplant_and_pq_exterior, check_public_retained_lmnkb_and_cycle_reject,
    check_trace_0x0405_and_confined_retained_ni,
};
use crate::shadow::verify::{
    InvariantCheckKind, MAX_CONFORMANCE_SEEDS, MAX_PROBE_SCHEDULE_STEPS, VerifyDivergenceCell,
    VerifyHitCounts, VerifySuiteConfig, VerifySuiteReport, VerifyTargetKind, VerifyTargetPort,
    VerifyTargetSelector, VerifyViolation, run_conformance_for_target_with_hits,
};

const LMSL_FRAME_POLICY_MIN1: SealFramePolicy = SealFramePolicy {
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

/// Verifier-side synthetic fault modes for positive-control self-tests (`0` production toggles).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IntegrityMockFault {
    /// Healthy port-injected verification with zero injected faults.
    #[default]
    None,
    /// Simulates a broken digest port that masks a 1-bit tamper on `PublicShadowCommit`.
    AcceptTamperedDigest,
    /// Simulates PQ framing misclassification (conflating `Lacuna::Exterior` with `Undefined`).
    ConflateExteriorAsUndefined,
    /// Simulates a 1-bit `Confined` tamper leak into `Public` World B bytes.
    LeakConfinedTamperBitToPublic,
    /// Simulates accepting a `.lmnkb` artifact whose `SECTION_KIND_PROVENANCE` was stripped.
    AcceptStrippedProvenance,
    /// Simulates accepting an unaligned embedded `base.lmnkb` inside `.lmnkp`.
    AcceptUnalignedBaseInPackage,
    /// Simulates accepting an `LMSL`/`LMSR` -> `LMSN` cross-format transplant.
    AcceptCrossTransplantedLmsn,
    /// Simulates accepting a Level-1 chained trace whose `0x0405` retained refs were stripped.
    AcceptStrippedRetainedRefs,
}

#[inline]
const fn fail(inv: InvariantCheckKind, step: u64, space: u32, code: u16) -> VerifyViolation {
    VerifyViolation {
        invariant: inv,
        divergence: VerifyDivergenceCell::synthetic(step, space, code),
    }
}

/// Port-injected cryptographic integrity and tamper-evidence conformance target implementing
/// [`VerifyTargetPort`] (`VerifyTargetKind::Integrity`).
pub struct IntegrityVerifyTarget<B: IntegrityTargetBackend = WasmDeterministicCryptoBackend> {
    backend: B,
    mock_fault: IntegrityMockFault,
}

impl Default for IntegrityVerifyTarget<WasmDeterministicCryptoBackend> {
    fn default() -> Self {
        Self::wasm_deterministic()
    }
}

impl IntegrityVerifyTarget<WasmDeterministicCryptoBackend> {
    /// Creates a WASM-compatible target backed by [`WasmDeterministicCryptoBackend`].
    #[must_use]
    pub const fn wasm_deterministic() -> Self {
        Self {
            backend: WasmDeterministicCryptoBackend,
            mock_fault: IntegrityMockFault::None,
        }
    }

    /// Creates a WASM-compatible target with a verifier-side positive-control fault mode.
    #[must_use]
    pub const fn with_mock_fault(mock_fault: IntegrityMockFault) -> Self {
        Self {
            backend: WasmDeterministicCryptoBackend,
            mock_fault,
        }
    }
}

#[cfg(feature = "native")]
impl IntegrityVerifyTarget<NativeAuditedCryptoBackend> {
    /// Creates a `native` target wired to real `AuditedCryptoProvider` cryptography.
    #[must_use]
    pub const fn native() -> Self {
        Self {
            backend: NativeAuditedCryptoBackend,
            mock_fault: IntegrityMockFault::None,
        }
    }

    /// Creates a `native` target with a verifier-side positive-control fault mode.
    #[must_use]
    pub const fn native_with_mock_fault(mock_fault: IntegrityMockFault) -> Self {
        Self {
            backend: NativeAuditedCryptoBackend,
            mock_fault,
        }
    }
}

impl<B: IntegrityTargetBackend> IntegrityVerifyTarget<B> {
    /// Creates a target backed by any caller-supplied [`IntegrityTargetBackend`].
    #[must_use]
    pub const fn with_backend(backend: B) -> Self {
        Self {
            backend,
            mock_fault: IntegrityMockFault::None,
        }
    }

    fn signer_and_vk(
        &self,
        seed: u64,
        step: u64,
        code: u16,
    ) -> Result<(Box<dyn SigningKeyPort>, VerifyingPublicKey), VerifyViolation> {
        let signer = self
            .backend
            .signing_key_for_seed(seed)
            .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, code))?;
        let vk = VerifyingPublicKey::from_scheme_slice_with_port(
            signer.scheme(),
            signer.verifying_key_bytes(),
            &self.backend,
        )
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, code))?;
        Ok((signer, vk))
    }

    fn make_kek(seed: u64, salt: u8, step: u64, code: u16) -> Result<SlotKek, VerifyViolation> {
        let mut rng = SplitMix64::new(seed ^ (u64::from(salt) << 56) ^ 0xA5A5_5A5A_1122_3344);
        let mut raw = [0u8; 32];
        for chunk in raw.as_chunks_mut::<8>().0 {
            *chunk = rng.next_u64().to_le_bytes();
        }
        raw[0] |= 0x01;
        SlotKek::from_bytes_zeroizing(&mut raw)
            .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, code))
    }

    fn check_container_and_trace_tamper(
        &self,
        seed: u64,
        op: ProbeOp,
        hits: &mut VerifyHitCounts,
    ) -> Result<(), VerifyViolation> {
        let step = u64::from(op.step_index);
        let (signer, vk) = self.signer_and_vk(seed ^ step, step, 400)?;
        let payload = [
            (seed as u8) ^ 0x5A,
            op.step_index as u8,
            (op.seed_mix & 0xFF) as u8,
            0xC3,
        ];
        let sections = [SectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            payload: &payload,
        }];
        let sealed = seal_container_sections_with_port(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL,
            0x1234_5678 ^ (op.seed_mix as u32),
            0,
            &sections,
            &self.backend,
            Some(signer.as_ref()),
        )
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 401))?;

        let report = verify_container_integrity_with_port(
            Unclassified::new(sealed.as_slice()),
            &IntegrityPolicy::RequireSignature(vk.clone()),
            &self.backend,
            &self.backend,
        )
        .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 402))?;
        let sig_ok = matches!(
            report.signature_status,
            SignatureStatus::Verified {
                scheme: SigScheme::Ed25519
            }
        );
        if report.trust_level != IntegrityTrustLevel::SignatureVerified || !sig_ok {
            return Err(fail(
                InvariantCheckKind::FailClosedConfinement,
                step,
                1,
                403,
            ));
        }

        let mut flipped = sealed.clone();
        flipped[(op.seed_mix as usize) % sealed.len()] ^= 0x01;
        let flip_rejected = self.mock_fault != IntegrityMockFault::AcceptTamperedDigest
            && verify_container_integrity_with_port(
                Unclassified::new(flipped.as_slice()),
                &IntegrityPolicy::RequireSignature(vk.clone()),
                &self.backend,
                &self.backend,
            )
            .is_err();
        if !flip_rejected {
            return Err(fail(
                InvariantCheckKind::FailClosedConfinement,
                step,
                1,
                410,
            ));
        }

        let cut = (sealed.len() / 2).max(1);
        if verify_container_integrity_with_port(
            Unclassified::new(&sealed[..cut]),
            &IntegrityPolicy::RequireContentHash,
            &self.backend,
            &self.backend,
        )
        .is_ok()
        {
            return Err(fail(
                InvariantCheckKind::FailClosedConfinement,
                step,
                1,
                411,
            ));
        }
        let mut pad_corrupt = sealed.clone();
        let pad_off = 64 + 16 * 3 + 64 - 1;
        if pad_off < pad_corrupt.len() {
            pad_corrupt[pad_off] ^= 0x80;
            if verify_container_integrity_with_port(
                Unclassified::new(pad_corrupt.as_slice()),
                &IntegrityPolicy::RequireContentHash,
                &self.backend,
                &self.backend,
            )
            .is_ok()
            {
                return Err(fail(
                    InvariantCheckKind::FailClosedConfinement,
                    step,
                    1,
                    412,
                ));
            }
        }

        let bad_order = [
            SectionInput {
                kind: SECTION_KIND_KERNEL_STATE,
                flags: 0,
                payload: &payload,
            },
            SectionInput {
                kind: SECTION_KIND_BOUND_BANK,
                flags: 0,
                payload: &payload,
            },
        ];
        let dup_order = [
            SectionInput {
                kind: SECTION_KIND_BOUND_BANK,
                flags: 0,
                payload: &payload,
            },
            SectionInput {
                kind: SECTION_KIND_BOUND_BANK,
                flags: 0,
                payload: &payload,
            },
        ];
        let mut scratch = [0u8; 256];
        if required_container_len(&bad_order) != Err(ContainerError::InvalidArgument)
            || encode_container(
                CONTAINER_PROFILE_STATE,
                CONTAINER_FLAG_SNAPSHOT,
                0,
                0,
                &dup_order,
                &mut scratch,
            ) != Err(ContainerError::InvalidArgument)
        {
            return Err(fail(
                InvariantCheckKind::FailClosedConfinement,
                step,
                1,
                413,
            ));
        }

        let mut rec = ShadowTraceRecord::empty();
        rec.step_index = step;
        rec.channel = TraceChannel::Routine.code();
        rec.shadow_status = 2;
        rec.outcome_lacuna = 1;
        let mut ing = IngressSkeletonEntry::empty();
        ing.step_index = step;
        ing.event_kind = IngressEventKind::PublicNominal;
        let bundle = Level1ShadowTraceBundle {
            base: Level1TraceBundle {
                public_base_crc32: 0x0011_2233 ^ (step as u32),
                critical_overflow_count: 0,
                routine_coalesced_count: 0,
                records: vec![rec],
                ingress: vec![ing],
            },
            decay_unit_sec: 0,
            header_flags: 0,
            shadow_ingress: Vec::new(),
        };
        let trace_bytes = encode_level1_shadow_trace_container_signed(
            &bundle,
            &self.backend,
            Some(signer.as_ref()),
        )
        .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 415))?;
        let (_, _) = decode_level1_shadow_trace_container_with_policy(
            &trace_bytes,
            &IntegrityPolicy::RequireSignature(vk.clone()),
            &self.backend,
            &self.backend,
        )
        .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 416))?;
        let mut bad_trace = trace_bytes;
        let t_idx = ((op.seed_mix >> 8) as usize) % bad_trace.len();
        bad_trace[t_idx] ^= 0x04;
        if decode_level1_shadow_trace_container_with_policy(
            &bad_trace,
            &IntegrityPolicy::RequireSignature(vk.clone()),
            &self.backend,
            &self.backend,
        )
        .is_ok()
        {
            return Err(fail(
                InvariantCheckKind::FailClosedConfinement,
                step,
                1,
                417,
            ));
        }

        hits.non_empty_level1_replays = hits.non_empty_level1_replays.saturating_add(1);
        hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
        Ok(())
    }

    fn check_cross_profile_swap_and_weak_keys(
        &self,
        seed: u64,
        op: ProbeOp,
        hits: &mut VerifyHitCounts,
    ) -> Result<(), VerifyViolation> {
        let step = u64::from(op.step_index);
        let (signer, vk) = self.signer_and_vk(seed ^ 0x55AA, step, 440)?;
        let payload = [0x22u8; 20];
        let secs = [SectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            payload: &payload,
        }];
        let state_bytes = seal_container_sections_with_port(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT,
            0x7788_99AA,
            0,
            &secs,
            &self.backend,
            Some(signer.as_ref()),
        )
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 441))?;
        let trace_bytes = seal_container_sections_with_port(
            CONTAINER_PROFILE_TRACE,
            CONTAINER_FLAG_SNAPSHOT,
            0x7788_99AA,
            0,
            &secs,
            &self.backend,
            Some(signer.as_ref()),
        )
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 442))?;

        let state_view = ContainerView::parse(&state_bytes)
            .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 443))?;
        let trace_view = ContainerView::parse(&trace_bytes)
            .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 443))?;
        let (_, state_sig_bytes) = state_view
            .find_section(SECTION_KIND_SIGNATURE)
            .ok_or_else(|| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 443))?;
        let (_, trace_hash_bytes) = trace_view
            .find_section(SECTION_KIND_CONTENT_HASH)
            .ok_or_else(|| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 443))?;
        let transplanted_secs = [
            SectionInput {
                kind: SECTION_KIND_KERNEL_STATE,
                flags: 0,
                payload: &payload,
            },
            SectionInput {
                kind: SECTION_KIND_CONTENT_HASH,
                flags: 0,
                payload: trace_hash_bytes,
            },
            SectionInput {
                kind: SECTION_KIND_SIGNATURE,
                flags: 0,
                payload: state_sig_bytes,
            },
        ];
        let req = required_container_len(&transplanted_secs)
            .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 444))?;
        let mut transplanted = vec![0u8; req];
        let written = encode_container(
            CONTAINER_PROFILE_TRACE,
            CONTAINER_FLAG_SNAPSHOT,
            0x7788_99AA,
            0,
            &transplanted_secs,
            &mut transplanted,
        )
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 444))?;
        transplanted.truncate(written);
        if verify_container_integrity_with_port(
            Unclassified::new(transplanted.as_slice()),
            &IntegrityPolicy::RequireSignature(vk.clone()),
            &self.backend,
            &self.backend,
        )
        .is_ok()
        {
            return Err(fail(
                InvariantCheckKind::FailClosedConfinement,
                step,
                1,
                444,
            ));
        }

        let kek_a = Self::make_kek(seed ^ step, 1, step, 445)?;
        let kek_b = Self::make_kek(seed ^ step, 1, step, 445)?;
        let ring = SlotKeyRing::new(kek_a, None)
            .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 445))?;
        let nonces = self.backend.nonce_source_for_seed(seed ^ step);
        let bind = [0x44u8; 32];
        let lmsl = seal_slot_bytes(
            &state_bytes,
            SlotId::SlotA,
            1,
            bind,
            &ring,
            &self.backend,
            nonces.as_ref(),
        )
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 445))?;
        let l2_payload = Level2ReplayPayload {
            public_base_crc32: 0x7788_99AA,
            level1_blake3: [0x99u8; 32],
            confined_records: &[],
            opaque_payload: b"replay-check",
        };
        let lmsr = seal_level2_replay_snapshot(&l2_payload, &kek_b, &self.backend, nonces.as_ref())
            .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 446))?;
        if unseal_level2_replay_snapshot(
            &lmsl,
            LMSR_SEAL_SCHEME_XCHACHA20_POLY1305,
            &kek_b,
            &self.backend,
        )
        .is_ok()
            || unseal_slot_bytes(
                &lmsr,
                SlotId::SlotA,
                bind,
                SEAL_SCHEME_XCHACHA20_POLY1305,
                &ring,
                &self.backend,
            )
            .is_ok()
        {
            return Err(fail(
                InvariantCheckKind::FailClosedConfinement,
                step,
                1,
                447,
            ));
        }
        let mut bad_lmsl = lmsl;
        bad_lmsl[LMSL_HEADER_BYTES + 16] ^= 0x01;
        if unseal_slot_bytes(
            &bad_lmsl,
            SlotId::SlotA,
            bind,
            SEAL_SCHEME_XCHACHA20_POLY1305,
            &ring,
            &self.backend,
        )
        .err()
            != Some(SlotSealError::AuthenticationFailed)
        {
            return Err(fail(
                InvariantCheckKind::FailClosedConfinement,
                step,
                1,
                448,
            ));
        }

        let mut identity_pt = [0u8; 32];
        identity_pt[0] = 1;
        if VerifyingPublicKey::from_slice_with_port(&[0u8; 32], &self.backend)
            != Err(IntegrityError::InvalidKey)
            || VerifyingPublicKey::from_slice_with_port(&identity_pt, &self.backend)
                != Err(IntegrityError::InvalidKey)
            || VerifyingPublicKey::from_slice_with_port(&[0x11u8; 16], &self.backend)
                != Err(IntegrityError::InvalidKey)
        {
            return Err(fail(
                InvariantCheckKind::FailClosedConfinement,
                step,
                1,
                449,
            ));
        }

        hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
        Ok(())
    }

    fn check_pq_exterior_and_lv0_separation(
        &self,
        op: ProbeOp,
        hits: &mut VerifyHitCounts,
    ) -> Result<(), VerifyViolation> {
        let step = u64::from(op.step_index);

        let mut pq_hash_env = Vec::with_capacity(8 + 64);
        pq_hash_env.extend_from_slice(&[1u8, 0x10, 0, 0]);
        pq_hash_env.extend_from_slice(&64u32.to_le_bytes());
        pq_hash_env.extend_from_slice(&[0xABu8; 64]);
        let hash_res = classify_crypto_frame(
            Some(Unclassified::new(pq_hash_env.as_slice())),
            CryptoFramePolicy {
                kind: CryptoFrameKind::Hash,
                min_scheme: 1,
                pinned_scheme: None,
                required: true,
            },
        );
        let hash_lacuna = if self.mock_fault == IntegrityMockFault::ConflateExteriorAsUndefined {
            Lacuna::Undefined
        } else {
            match hash_res {
                Err(reject) => reject.lacuna(),
                Ok(_) => Lacuna::Interior,
            }
        };
        if hash_lacuna != Lacuna::Exterior
            || !matches!(hash_res, Err(FramingReject::UnsupportedScheme(0x10)))
        {
            return Err(fail(
                InvariantCheckKind::MirrorReplayDeterminism,
                step,
                1,
                420,
            ));
        }

        let mut pq_lmsl = vec![0u8; LMSL_HEADER_BYTES + 4_096 + 32];
        pq_lmsl[0..4].copy_from_slice(&LMSL_MAGIC);
        pq_lmsl[4..6].copy_from_slice(&1u16.to_le_bytes());
        pq_lmsl[6..8].copy_from_slice(&2u16.to_le_bytes());
        pq_lmsl[8..10].copy_from_slice(&(LMSL_HEADER_BYTES as u16).to_le_bytes());
        pq_lmsl[12..16].copy_from_slice(&4_096u32.to_le_bytes());
        let lmsl_res = classify_seal_frame(
            Unclassified::new(pq_lmsl.as_slice()),
            LMSL_FRAME_POLICY_MIN1,
        );
        if !matches!(lmsl_res, Err(FramingReject::UnsupportedScheme(2)))
            || lmsl_res.err().map(FramingReject::lacuna) != Some(Lacuna::Exterior)
        {
            return Err(fail(
                InvariantCheckKind::MirrorReplayDeterminism,
                step,
                1,
                421,
            ));
        }

        let mut min3_policy = LMSL_FRAME_POLICY_MIN1;
        min3_policy.min_seal_scheme = 3;
        let dg_lac = classify_seal_frame(Unclassified::new(pq_lmsl.as_slice()), min3_policy)
            .err()
            .map(FramingReject::lacuna);
        let mut bad_zero = pq_lmsl;
        bad_zero[6..8].copy_from_slice(&0u16.to_le_bytes());
        let zs_lac = classify_seal_frame(
            Unclassified::new(bad_zero.as_slice()),
            LMSL_FRAME_POLICY_MIN1,
        )
        .err()
        .map(FramingReject::lacuna);
        if dg_lac != Some(Lacuna::Undefined) || zs_lac != Some(Lacuna::Undefined) {
            return Err(fail(
                InvariantCheckKind::FailClosedConfinement,
                step,
                1,
                422,
            ));
        }
        if Lacuna::fold_lossless(Lacuna::Interior, hash_lacuna) != Lacuna::Exterior
            || Lacuna::fold_lossless(hash_lacuna, Lacuna::Undefined) != Lacuna::Undefined
        {
            return Err(fail(
                InvariantCheckKind::MirrorReplayDeterminism,
                step,
                1,
                423,
            ));
        }

        hits.lv0_reference_checks = hits.lv0_reference_checks.saturating_add(1);
        Ok(())
    }

    fn check_confined_tamper_public_ni(
        &self,
        seed: u64,
        op: ProbeOp,
        hits: &mut VerifyHitCounts,
    ) -> Result<(), VerifyViolation> {
        let step = u64::from(op.step_index);
        let (signer, vk) = self.signer_and_vk(seed ^ 0xC0FF_EE00, step, 431)?;
        let pub_payload = [0x33u8, (seed & 0xFF) as u8, op.step_index as u8, 0x77];
        let pub_secs = [SectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            payload: &pub_payload,
        }];

        let world_a = seal_container_sections_with_port(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT,
            0x5544_3322,
            0,
            &pub_secs,
            &self.backend,
            Some(signer.as_ref()),
        )
        .map_err(|_| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 431))?;
        let rep_a = verify_container_integrity_with_port(
            Unclassified::new(world_a.as_slice()),
            &IntegrityPolicy::RequireSignature(vk.clone()),
            &self.backend,
            &self.backend,
        )
        .map_err(|_| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 432))?;

        let conf_kek = Self::make_kek(seed ^ 0x9999, 2, step, 433)?;
        let conf_ring = SlotKeyRing::new(conf_kek, None)
            .map_err(|_| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 433))?;
        let nonces = self.backend.nonce_source_for_seed(seed ^ 0x9999);
        let mut conf_lmsl = seal_slot_bytes(
            SYNTHETIC_CONFINED_CANARY_ASCII.as_bytes(),
            SlotId::SlotA,
            1,
            [0x66u8; 32],
            &conf_ring,
            &self.backend,
            nonces.as_ref(),
        )
        .map_err(|_| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 433))?;
        conf_lmsl[LMSL_HEADER_BYTES + 8] ^= 0xFF;
        if unseal_slot_bytes(
            &conf_lmsl,
            SlotId::SlotA,
            [0x66u8; 32],
            SEAL_SCHEME_XCHACHA20_POLY1305,
            &conf_ring,
            &self.backend,
        )
        .is_ok()
        {
            return Err(fail(
                InvariantCheckKind::FailClosedConfinement,
                step,
                2,
                434,
            ));
        }

        let mut world_b = seal_container_sections_with_port(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT,
            0x5544_3322,
            0,
            &pub_secs,
            &self.backend,
            Some(signer.as_ref()),
        )
        .map_err(|_| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 435))?;
        if self.mock_fault == IntegrityMockFault::LeakConfinedTamperBitToPublic
            && let Some(last) = world_b.last_mut()
        {
            *last ^= 0x01;
        }
        if world_a != world_b {
            return Err(fail(
                InvariantCheckKind::ZeroBitNonInterference,
                step,
                2,
                430,
            ));
        }
        let rep_b = verify_container_integrity_with_port(
            Unclassified::new(world_b.as_slice()),
            &IntegrityPolicy::RequireSignature(vk.clone()),
            &self.backend,
            &self.backend,
        )
        .map_err(|_| fail(InvariantCheckKind::ZeroBitNonInterference, step, 2, 436))?;
        if rep_a != rep_b
            || world_b
                .windows(SYNTHETIC_CONFINED_CANARY_ASCII.len())
                .any(|w| w == SYNTHETIC_CONFINED_CANARY_ASCII.as_bytes())
        {
            return Err(fail(
                InvariantCheckKind::ZeroBitNonInterference,
                step,
                2,
                430,
            ));
        }

        hits.shared_confined_interventions = hits.shared_confined_interventions.saturating_add(1);
        Ok(())
    }

    fn check_package_and_legacy_reject(
        &self,
        seed: u64,
        op: ProbeOp,
        hits: &mut VerifyHitCounts,
    ) -> Result<(), VerifyViolation> {
        let step = u64::from(op.step_index);
        let (signer, vk) = self.signer_and_vk(seed ^ 0x7070, step, 450)?;
        let spec = "lmnk 1.0\nspace root { port p0 { role = anchor } }\n";
        let mut builder = LmnkPackageBuilder::new();
        builder
            .add_source_lmnk(spec.as_bytes().to_vec())
            .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 450))?;
        let pkg = builder
            .build_sealed_with_port(HashScheme::Blake3, &self.backend, Some(signer.as_ref()))
            .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 451))?;
        let verified = verify_lmnkp_with_port(
            pkg.clone(),
            &IntegrityPolicy::RequireSignature(vk.clone()),
            &self.backend,
            &self.backend,
        )
        .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 452))?;
        if verified.integrity.trust_level != IntegrityTrustLevel::SignatureVerified
            || find_host_path_fragment(spec).is_some()
        {
            return Err(fail(
                InvariantCheckKind::FailClosedConfinement,
                step,
                1,
                453,
            ));
        }
        let mut bad_pkg = pkg;
        let p_idx = (op.seed_mix as usize) % bad_pkg.len();
        bad_pkg[p_idx] ^= 0x01;
        let legacy: [(&str, &[u8]); 2] = [
            (LMNKP_ENTRY_SOURCE, spec.as_bytes()),
            ("integrity.blake3", &[0xAAu8; 32]),
        ];
        if verify_lmnkp_with_port(
            bad_pkg,
            &IntegrityPolicy::RequireSignature(vk.clone()),
            &self.backend,
            &self.backend,
        )
        .is_ok()
            || verify_archive_entries_integrity_with_port(
                &legacy,
                &IntegrityPolicy::RequireContentHash,
                &self.backend,
                &self.backend,
            )
            .is_ok()
        {
            return Err(fail(
                InvariantCheckKind::FailClosedConfinement,
                step,
                1,
                454,
            ));
        }

        hits.pre_body_zero_byte_rejects = hits.pre_body_zero_byte_rejects.saturating_add(1);
        Ok(())
    }
}

impl<B: IntegrityTargetBackend> VerifyTargetPort for IntegrityVerifyTarget<B> {
    fn target_kind(&self) -> VerifyTargetKind {
        VerifyTargetKind::Integrity
    }

    fn evaluate_schedule(&self, seed: u64, ops: &[ProbeOp]) -> Result<(), VerifyViolation> {
        let mut unused_hits = VerifyHitCounts::default();
        self.evaluate_schedule_with_hits(seed, ops, &mut unused_hits)
    }

    fn evaluate_schedule_with_hits(
        &self,
        seed: u64,
        ops: &[ProbeOp],
        hits: &mut VerifyHitCounts,
    ) -> Result<(), VerifyViolation> {
        for &op in ops {
            match op.kind {
                ProbeOpKind::PublicShadowCommit => {
                    self.check_container_and_trace_tamper(seed, op, hits)?;
                    let step = u64::from(op.step_index);
                    let (signer, vk) = self.signer_and_vk(seed ^ step ^ 0xB45E, step, 461)?;
                    check_base_artifact_tamper_and_stripping(
                        &self.backend,
                        signer.as_ref(),
                        &vk,
                        self.mock_fault,
                        seed,
                        op,
                        hits,
                    )?;
                    check_public_retained_lmnkb_and_cycle_reject(
                        &self.backend,
                        signer.as_ref(),
                        &vk,
                        seed,
                        op,
                        hits,
                    )?;
                }
                ProbeOpKind::RequiredGuardVeto => {
                    self.check_cross_profile_swap_and_weak_keys(seed, op, hits)?;
                    let step = u64::from(op.step_index);
                    let (signer, vk) = self.signer_and_vk(seed ^ step ^ 0xA215, step, 467)?;
                    check_base_two_axis_and_policies(
                        &self.backend,
                        signer.as_ref(),
                        &vk,
                        seed,
                        op,
                        hits,
                    )?;
                    check_lmsn_three_way_transplant_and_pq_exterior(
                        &self.backend,
                        self.mock_fault,
                        seed,
                        op,
                        hits,
                    )?;
                }
                ProbeOpKind::DenseDenyOverflow | ProbeOpKind::MultilingualCrlfFragment => {
                    self.check_pq_exterior_and_lv0_separation(op, hits)?;
                    check_base_pq_exterior_and_smuggling(&self.backend, op, hits)?;
                }
                ProbeOpKind::SyntheticConfinedIntervention => {
                    self.check_confined_tamper_public_ni(seed, op, hits)?;
                    check_trace_0x0405_and_confined_retained_ni(
                        &self.backend,
                        self.mock_fault,
                        seed,
                        op,
                        hits,
                    )?;
                }
                _ => {
                    self.check_package_and_legacy_reject(seed, op, hits)?;
                    let step = u64::from(op.step_index);
                    let (signer, vk) = self.signer_and_vk(seed ^ step ^ 0x4E1E, step, 474)?;
                    check_package_four_element_and_cache_reject(
                        &self.backend,
                        signer.as_ref(),
                        &vk,
                        self.mock_fault,
                        op,
                        hits,
                    )?;
                }
            }
        }
        Ok(())
    }
}

fn run_integrity_suite_with_target<B: IntegrityTargetBackend>(
    target: &IntegrityVerifyTarget<B>,
    cfg: VerifySuiteConfig,
) -> VerifySuiteReport {
    let seed_count = cfg.seed_count.clamp(1, MAX_CONFORMANCE_SEEDS);
    let steps = cfg.steps_per_seed.clamp(1, MAX_PROBE_SCHEDULE_STEPS);
    let mut seeds_done = 0u64;
    let mut total_ops = 0u64;
    let mut hit_counts = VerifyHitCounts::default();

    for offset in 0..seed_count {
        let seed = cfg.start_seed.wrapping_add(offset);
        seeds_done += 1;
        total_ops = total_ops.saturating_add(steps as u64);
        if let Some(report) = run_conformance_for_target_with_hits(
            target,
            seed,
            steps,
            cfg.ddmin_max_evals,
            &mut hit_counts,
        ) {
            return VerifySuiteReport {
                passed: false,
                selector: VerifyTargetSelector::Integrity,
                targets_evaluated: 1,
                start_seed: cfg.start_seed,
                seeds_evaluated: seeds_done,
                steps_per_seed: steps,
                total_ops_executed: total_ops,
                hit_counts,
                failure_report: Some(report),
            };
        }
    }

    VerifySuiteReport {
        passed: true,
        selector: VerifyTargetSelector::Integrity,
        targets_evaluated: 1,
        start_seed: cfg.start_seed,
        seeds_evaluated: seeds_done,
        steps_per_seed: steps,
        total_ops_executed: total_ops,
        hit_counts,
        failure_report: None,
    }
}

/// Runs the WASM-compatible deterministic integrity tamper-evidence conformance suite.
#[must_use]
pub fn run_integrity_conformance_suite(cfg: VerifySuiteConfig) -> VerifySuiteReport {
    let target = IntegrityVerifyTarget::wasm_deterministic();
    run_integrity_suite_with_target(&target, cfg)
}

/// Runs the integrity tamper-evidence conformance suite over real `AuditedCryptoProvider`
/// cryptography (`BLAKE3`, `Ed25519 verify_strict`, `XChaCha20-Poly1305`).
#[cfg(feature = "native")]
#[must_use]
pub fn run_native_integrity_conformance_suite(cfg: VerifySuiteConfig) -> VerifySuiteReport {
    let target = IntegrityVerifyTarget::native();
    run_integrity_suite_with_target(&target, cfg)
}
