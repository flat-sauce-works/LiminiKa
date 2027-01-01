// name: apps/liminika/kit/src/shadow/verify/integrity_base_checks.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Flat sibling helper module for [`crate::shadow::verify::IntegrityVerifyTarget`] covering
//! `.lmnkb` base-artifact tamper-evidence, policy-neutral `ArtifactProvenance` (`SECTION_KIND_PROVENANCE = 4`),
//! orthogonal two-axis states x caller admission policies, PQ `parent_hash_scheme` `Lacuna::Exterior`
//! classification, and `.lmnkp` 4-element bundle verification (`0` unsafe, `0` float, `0` OS I/O,
//! WASM-compatible).

use liminika_runtime::{
    ARTIFACT_PROVENANCE_FIXED_HEADER_BYTES, AdmissionRejectReason, ArtifactAdmissionDecision,
    ArtifactOriginKind, ArtifactProvenance, BaseArtifactError, BaseArtifactPolicy,
    CONTAINER_DOMAIN_TAG_CORE, CONTAINER_DOMAIN_TAG_FORK_MIN, CONTAINER_FLAG_LOCAL,
    CONTAINER_FLAG_PORTABLE_PACKAGE, CONTAINER_PROFILE_BASE, CallerDecidedPolicy, ContainerView,
    HashScheme, IntegrityPolicy, IntegrityState, KeyTrust, LMNKP_ENTRY_BASE, Lacuna,
    LmnkPackageBuilder, LmnkPackageError, OfficialPermissivePolicy, ParentChainState,
    SECTION_KIND_CONTENT_HASH, SECTION_KIND_PROVENANCE, SECTION_KIND_SIGNATURE, SectionInput,
    SigScheme, SigningKeyPort, Unclassified, VerifyingPublicKey, encode_container,
    encode_lmnkb_unsigned, encode_lmnkb_with_port, pack_lmnk_bytes_with_base_to_lmnkp_with_port,
    required_container_len, seal_container_sections_with_port, verify_lmnkb_with_port,
    verify_lmnkp_with_port,
};
use liminika_shadow::ProbeOp;

use crate::shadow::verify::integrity_backends::IntegrityTargetBackend;
use crate::shadow::verify::integrity_target::IntegrityMockFault;
use crate::shadow::verify::{
    InvariantCheckKind, VerifyDivergenceCell, VerifyHitCounts, VerifyViolation,
};

#[inline]
const fn fail(inv: InvariantCheckKind, step: u64, space: u32, code: u16) -> VerifyViolation {
    VerifyViolation {
        invariant: inv,
        divergence: VerifyDivergenceCell::synthetic(step, space, code),
    }
}

pub(crate) fn check_base_artifact_tamper_and_stripping<B: IntegrityTargetBackend>(
    backend: &B,
    signer: &dyn SigningKeyPort,
    vk: &VerifyingPublicKey,
    mock_fault: IntegrityMockFault,
    seed: u64,
    op: ProbeOp,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
    let step = u64::from(op.step_index);
    let fork_tag = CONTAINER_DOMAIN_TAG_FORK_MIN | (seed & 0xFFFF);
    let p0 = [0x19u8 ^ (op.step_index as u8); 32];
    let prov = ArtifactProvenance::new_with_parents(
        ArtifactOriginKind::Derived,
        fork_tag,
        "MIT OR Apache-2.0",
        "liminika-verify-base",
        &[p0],
    )
    .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 461))?;
    let payload_a = [0x41u8, (seed & 0xFF) as u8, op.step_index as u8, 0x99];
    let payload_b = [0x42u8, (seed & 0xFF) as u8, op.step_index as u8, 0x77];
    let secs_a = [SectionInput {
        kind: 0x0500,
        flags: 0,
        payload: &payload_a,
    }];
    let sealed_a = encode_lmnkb_with_port(fork_tag, 0x1122, &prov, &secs_a, backend, Some(signer))
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 461))?;

    // 1. Payload substitution attack reusing genuine ArtifactProvenance + 0xFF01/0xFF02 from A.
    let view_a = ContainerView::parse(&sealed_a)
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 462))?;
    let (_, prov_a) = view_a
        .find_section(SECTION_KIND_PROVENANCE)
        .ok_or_else(|| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 462))?;
    let (_, hash_a) = view_a
        .find_section(SECTION_KIND_CONTENT_HASH)
        .ok_or_else(|| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 462))?;
    let (_, sig_a) = view_a
        .find_section(SECTION_KIND_SIGNATURE)
        .ok_or_else(|| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 462))?;
    let sub_secs = [
        SectionInput {
            kind: SECTION_KIND_PROVENANCE,
            flags: 0,
            payload: prov_a,
        },
        SectionInput {
            kind: 0x0500,
            flags: 0,
            payload: &payload_b,
        },
        SectionInput {
            kind: SECTION_KIND_CONTENT_HASH,
            flags: 0,
            payload: hash_a,
        },
        SectionInput {
            kind: SECTION_KIND_SIGNATURE,
            flags: 0,
            payload: sig_a,
        },
    ];
    let req = required_container_len(&sub_secs)
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 462))?;
    let mut substituted = vec![0u8; req];
    let written = encode_container(
        CONTAINER_PROFILE_BASE,
        CONTAINER_FLAG_PORTABLE_PACKAGE,
        0x1122,
        fork_tag,
        &sub_secs,
        &mut substituted,
    )
    .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 462))?;
    substituted.truncate(written);
    if verify_lmnkb_with_port(
        Unclassified::new(&substituted),
        &BaseArtifactPolicy::RequireTrustedSigner(vk.clone()),
        Some(&[p0]),
        backend,
        backend,
    )
    .is_ok()
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            462,
        ));
    }

    // 2. Provenance stripping attack (re-sealed without SECTION_KIND_PROVENANCE = 4).
    let stripped = seal_container_sections_with_port(
        CONTAINER_PROFILE_BASE,
        CONTAINER_FLAG_PORTABLE_PACKAGE,
        0x1122,
        fork_tag,
        &secs_a,
        backend,
        Some(signer),
    )
    .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 460))?;
    let strip_rejected = mock_fault != IntegrityMockFault::AcceptStrippedProvenance
        && verify_lmnkb_with_port(
            Unclassified::new(&stripped),
            &BaseArtifactPolicy::RequireTrustedSigner(vk.clone()),
            None,
            backend,
            backend,
        ) == Err(BaseArtifactError::MissingProvenance);
    if !strip_rejected {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            460,
        ));
    }

    // 3. Targeted 1-byte provenance mutations re-sealed validly to ensure provenance parser catches
    //    origin_kind, zero parent_hash_scheme, non-ASCII SPDX, non-zero unused parent slot, and
    //    header-vs-provenance domain_tag mismatch.
    let base_prov_bytes = prov
        .to_le_bytes(true)
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 463))?;
    let mutations: [(usize, u8); 4] = [
        (4, 0xFF),                                        // invalid origin_kind
        (2, 0x00),                                        // parent_hash_scheme == 0 (low byte)
        (ARTIFACT_PROVENANCE_FIXED_HEADER_BYTES + 32, 1), // non-zero unused parent slot #1
        (base_prov_bytes.len() - 8, 0x01),                // non-printable ASCII in string/pad
    ];
    for &(off, val) in &mutations {
        let mut mutated_prov = base_prov_bytes.clone();
        if off == 2 {
            mutated_prov[2] = 0;
            mutated_prov[3] = 0;
        } else if off < mutated_prov.len() {
            mutated_prov[off] = val;
        }
        let m_secs = [SectionInput {
            kind: SECTION_KIND_PROVENANCE,
            flags: 0,
            payload: &mutated_prov,
        }];
        let m_bytes = seal_container_sections_with_port(
            CONTAINER_PROFILE_BASE,
            CONTAINER_FLAG_PORTABLE_PACKAGE,
            0,
            fork_tag,
            &m_secs,
            backend,
            None,
        )
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 463))?;
        if verify_lmnkb_with_port(
            Unclassified::new(&m_bytes),
            &BaseArtifactPolicy::RequireContentHash,
            None,
            backend,
            backend,
        )
        .is_ok()
        {
            return Err(fail(
                InvariantCheckKind::FailClosedConfinement,
                step,
                1,
                463,
            ));
        }
    }

    // Header domain_tag mismatch against provenance domain_tag.
    let mismatched_tag = seal_container_sections_with_port(
        CONTAINER_PROFILE_BASE,
        CONTAINER_FLAG_PORTABLE_PACKAGE,
        0,
        fork_tag ^ 0x01,
        &[SectionInput {
            kind: SECTION_KIND_PROVENANCE,
            flags: 0,
            payload: &base_prov_bytes,
        }],
        backend,
        None,
    )
    .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 464))?;
    if verify_lmnkb_with_port(
        Unclassified::new(&mismatched_tag),
        &BaseArtifactPolicy::RequireContentHash,
        None,
        backend,
        backend,
    ) != Err(BaseArtifactError::MalformedProvenance)
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            464,
        ));
    }

    // Host-path PII leak and LOCAL-flagged spoofed .lmnkb rejection.
    if ArtifactProvenance::new_root(
        ArtifactOriginKind::Authored,
        CONTAINER_DOMAIN_TAG_CORE,
        "MIT",
        "C:\\Users\\alice\\project",
    ) != Err(BaseArtifactError::HostPathLeak)
        || ArtifactProvenance::new_root(
            ArtifactOriginKind::Authored,
            CONTAINER_DOMAIN_TAG_CORE,
            "/home/bob/license.txt",
            "producer-ok",
        ) != Err(BaseArtifactError::HostPathLeak)
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            465,
        ));
    }

    let local_spoof = seal_container_sections_with_port(
        CONTAINER_PROFILE_BASE,
        CONTAINER_FLAG_LOCAL,
        0,
        fork_tag,
        &[SectionInput {
            kind: SECTION_KIND_PROVENANCE,
            flags: 0,
            payload: &base_prov_bytes,
        }],
        backend,
        None,
    )
    .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 466))?;
    if verify_lmnkb_with_port(
        Unclassified::new(&local_spoof),
        &BaseArtifactPolicy::RequireContentHash,
        None,
        backend,
        backend,
    ) != Err(BaseArtifactError::LocalContamination)
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            466,
        ));
    }

    hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
    Ok(())
}

pub(crate) fn check_base_two_axis_and_policies<B: IntegrityTargetBackend>(
    backend: &B,
    signer: &dyn SigningKeyPort,
    vk: &VerifyingPublicKey,
    seed: u64,
    op: ProbeOp,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
    let step = u64::from(op.step_index);
    let parent_digest = [0x5Cu8 ^ (seed as u8); 32];
    let payload = [0x61u8, (op.seed_mix & 0xFF) as u8];
    let secs = [SectionInput {
        kind: 0x0501,
        flags: 0,
        payload: &payload,
    }];

    // 1. UnsignedSelfDeclared x NoParents.
    let root_prov =
        ArtifactProvenance::new_root(ArtifactOriginKind::Observed, 0, "MIT", "verify-root")
            .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 467))?;
    let unsigned = encode_lmnkb_unsigned(0, 0, &root_prov, &secs)
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 467))?;
    let v_unsigned = verify_lmnkb_with_port(
        Unclassified::new(&unsigned),
        &BaseArtifactPolicy::AllowUnsigned,
        None,
        backend,
        backend,
    )
    .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 467))?;
    if v_unsigned.integrity_state != IntegrityState::UnsignedSelfDeclared
        || v_unsigned.parent_chain_state != ParentChainState::NoParents
        || v_unsigned.evaluate_admission(&OfficialPermissivePolicy::new())
            != ArtifactAdmissionDecision::Reject(AdmissionRejectReason::InsufficientIntegrity)
        || v_unsigned.evaluate_admission(&CallerDecidedPolicy::allow_all())
            != ArtifactAdmissionDecision::Admit
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            467,
        ));
    }

    // 2. ContentHashMatched x DeclaredUnresolved with non-permissive synthetic license string.
    let prop_prov = ArtifactProvenance::new_with_parents(
        ArtifactOriginKind::Synthesized,
        0,
        "Proprietary-Internal-1.0",
        "verify-enterprise",
        &[parent_digest],
    )
    .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 468))?;
    let hashed = encode_lmnkb_with_port(0, 0, &prop_prov, &secs, backend, None)
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 468))?;
    let v_hashed = verify_lmnkb_with_port(
        Unclassified::new(&hashed),
        &BaseArtifactPolicy::RequireContentHash,
        None,
        backend,
        backend,
    )
    .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 468))?;
    if v_hashed.integrity_state != IntegrityState::ContentHashMatched
        || v_hashed.parent_chain_state != ParentChainState::DeclaredUnresolved
        || v_hashed.evaluate_admission(&OfficialPermissivePolicy::new())
            != ArtifactAdmissionDecision::Reject(AdmissionRejectReason::DisallowedLicense)
        || v_hashed.evaluate_admission(&CallerDecidedPolicy::allow_all())
            != ArtifactAdmissionDecision::Admit
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            468,
        ));
    }

    // 3. SignedByKey (UnverifiedSigner vs TrustedByCallerPolicy) x AllParentsDigestMatched.
    let perm_prov = ArtifactProvenance::new_with_parents(
        ArtifactOriginKind::Derived,
        0,
        "Apache-2.0",
        "verify-official",
        &[parent_digest],
    )
    .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 469))?;
    let signed = encode_lmnkb_with_port(0, 0, &perm_prov, &secs, backend, Some(signer))
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 469))?;
    let v_untrusted = verify_lmnkb_with_port(
        Unclassified::new(&signed),
        &BaseArtifactPolicy::VerifyWithUnverifiedSigner(vk.clone()),
        Some(&[parent_digest]),
        backend,
        backend,
    )
    .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 469))?;
    let v_trusted = verify_lmnkb_with_port(
        Unclassified::new(&signed),
        &BaseArtifactPolicy::RequireTrustedSigner(vk.clone()),
        Some(&[parent_digest]),
        backend,
        backend,
    )
    .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 469))?;
    let untrusted_ok = matches!(
        v_untrusted.integrity_state,
        IntegrityState::SignedByKey {
            scheme: SigScheme::Ed25519,
            key_trust: KeyTrust::UnverifiedSigner,
            ..
        }
    );
    let trusted_ok = matches!(
        v_trusted.integrity_state,
        IntegrityState::SignedByKey {
            scheme: SigScheme::Ed25519,
            key_trust: KeyTrust::TrustedByCallerPolicy,
            ..
        }
    );
    if !untrusted_ok
        || !trusted_ok
        || v_untrusted.parent_chain_state != ParentChainState::AllParentsDigestMatched
        || v_trusted.parent_chain_state != ParentChainState::AllParentsDigestMatched
        || v_untrusted.evaluate_admission(&OfficialPermissivePolicy::strict_trusted())
            != ArtifactAdmissionDecision::Reject(AdmissionRejectReason::UntrustedSigner)
        || v_trusted.evaluate_admission(&OfficialPermissivePolicy::strict_trusted())
            != ArtifactAdmissionDecision::Admit
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            469,
        ));
    }

    hits.fail_closed_veto_checks = hits.fail_closed_veto_checks.saturating_add(1);
    Ok(())
}

pub(crate) fn check_base_pq_exterior_and_smuggling<B: IntegrityTargetBackend>(
    backend: &B,
    op: ProbeOp,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
    let step = u64::from(op.step_index);

    // 1. Unknown future parent_hash_scheme (2 and 0x8001) classifies as Lacuna::Exterior.
    for ext_scheme in [2u16, 0x8001u16] {
        let mut pq_prov = vec![0u8; ARTIFACT_PROVENANCE_FIXED_HEADER_BYTES + 256];
        pq_prov[0..2].copy_from_slice(&1u16.to_le_bytes());
        pq_prov[2..4].copy_from_slice(&ext_scheme.to_le_bytes());
        pq_prov[4] = ArtifactOriginKind::Derived.code();
        pq_prov[5] = 1;
        pq_prov[16..18].copy_from_slice(&3u16.to_le_bytes());
        pq_prov[18..20].copy_from_slice(&4u16.to_le_bytes());
        let pq_secs = [SectionInput {
            kind: SECTION_KIND_PROVENANCE,
            flags: 0,
            payload: &pq_prov,
        }];
        let pq_lmnkb = seal_container_sections_with_port(
            CONTAINER_PROFILE_BASE,
            CONTAINER_FLAG_PORTABLE_PACKAGE,
            0,
            0,
            &pq_secs,
            backend,
            None,
        )
        .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 471))?;
        let err = verify_lmnkb_with_port(
            Unclassified::new(&pq_lmnkb),
            &BaseArtifactPolicy::RequireContentHash,
            None,
            backend,
            backend,
        )
        .err();
        if err != Some(BaseArtifactError::UnsupportedParentHashScheme(ext_scheme))
            || err.map(BaseArtifactError::lacuna) != Some(Lacuna::Exterior)
        {
            return Err(fail(
                InvariantCheckKind::MirrorReplayDeterminism,
                step,
                1,
                471,
            ));
        }
    }

    // 2. Provenance smuggling into >= 0xFF00 security band fails closed.
    let prov = ArtifactProvenance::new_root(ArtifactOriginKind::Authored, 0, "MIT", "smuggle-test")
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 472))?;
    let prov_bytes = prov
        .to_le_bytes(true)
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 472))?;
    let smuggle_sec = [SectionInput {
        kind: 0xFF04,
        flags: 0,
        payload: &prov_bytes,
    }];
    if encode_lmnkb_with_port(0, 0, &prov, &smuggle_sec, backend, None)
        != Err(BaseArtifactError::DisallowedSectionKind)
        || required_container_len(&smuggle_sec).is_ok()
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            472,
        ));
    }

    hits.lv0_reference_checks = hits.lv0_reference_checks.saturating_add(1);
    Ok(())
}

pub(crate) fn check_package_four_element_and_cache_reject<B: IntegrityTargetBackend>(
    backend: &B,
    signer: &dyn SigningKeyPort,
    vk: &VerifyingPublicKey,
    mock_fault: IntegrityMockFault,
    op: ProbeOp,
    hits: &mut VerifyHitCounts,
) -> Result<(), VerifyViolation> {
    let step = u64::from(op.step_index);
    let spec = "lmnk 1.0\nspace root { port p0 { role = anchor } }\n";

    // 1. Stage 1 .lmnkc rejection -> LocalContamination.
    let mut cache_builder = LmnkPackageBuilder::new();
    if cache_builder
        .add_entry("cache/probe.lmnkc", b"raw".to_vec(), false)
        .err()
        != Some(LmnkPackageError::LocalContamination)
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            473,
        ));
    }

    // 2. Valid 4-element .lmnkp with 64B-aligned base.lmnkb.
    let prov = ArtifactProvenance::new_root(
        ArtifactOriginKind::Authored,
        0,
        "MIT OR Apache-2.0",
        "pkg-verify",
    )
    .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 474))?;
    let base_secs = [SectionInput {
        kind: 0x0500,
        flags: 0,
        payload: b"base-in-pkg-payload",
    }];
    let base_bytes = encode_lmnkb_with_port(0, 0, &prov, &base_secs, backend, Some(signer))
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 474))?;
    let pkg4 = pack_lmnk_bytes_with_base_to_lmnkp_with_port(
        spec,
        Some(&base_bytes),
        &[],
        true,
        HashScheme::Blake3,
        backend,
        Some(signer),
    )
    .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 474))?;
    let verified = verify_lmnkp_with_port(
        pkg4.clone(),
        &IntegrityPolicy::RequireSignature(vk.clone()),
        backend,
        backend,
    )
    .map_err(|_| fail(InvariantCheckKind::MirrorReplayDeterminism, step, 1, 474))?;
    if verified.base_artifact.is_none()
        || verified
            .extract_base_lmnkb()
            .ok()
            .flatten()
            .map(<[u8]>::len)
            != Some(base_bytes.len())
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            474,
        ));
    }

    // 3. Unaligned base.lmnkb fails closed with AlignmentViolation.
    let mut unaligned_b = LmnkPackageBuilder::new();
    unaligned_b
        .add_source_lmnk(spec.as_bytes().to_vec())
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 470))?;
    unaligned_b
        .add_entry(LMNKP_ENTRY_BASE, base_bytes.clone(), false)
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 470))?;
    let unaligned_pkg = unaligned_b
        .build_sealed_with_port(HashScheme::Blake3, backend, Some(signer))
        .map_err(|_| fail(InvariantCheckKind::FailClosedConfinement, step, 1, 470))?;
    let unaligned_rejected = mock_fault != IntegrityMockFault::AcceptUnalignedBaseInPackage
        && verify_lmnkp_with_port(
            unaligned_pkg,
            &IntegrityPolicy::RequireSignature(vk.clone()),
            backend,
            backend,
        )
        .err()
            == Some(LmnkPackageError::AlignmentViolation);
    if !unaligned_rejected {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            470,
        ));
    }

    // 4. 1-bit tamper inside embedded base.lmnkb payload inside .lmnkp fails closed.
    let mut tampered_pkg = pkg4;
    let Some(base_entry) = verified
        .archive
        .entries()
        .iter()
        .find(|e| e.name == LMNKP_ENTRY_BASE)
    else {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            475,
        ));
    };
    let flip_at = base_entry.data_offset + base_entry.data_len.saturating_sub(1);
    if flip_at >= tampered_pkg.len() {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            475,
        ));
    }
    tampered_pkg[flip_at] ^= 0x01;
    if verify_lmnkp_with_port(
        tampered_pkg,
        &IntegrityPolicy::RequireSignature(vk.clone()),
        backend,
        backend,
    )
    .is_ok()
    {
        return Err(fail(
            InvariantCheckKind::FailClosedConfinement,
            step,
            1,
            475,
        ));
    }

    hits.pre_body_zero_byte_rejects = hits.pre_body_zero_byte_rejects.saturating_add(1);
    Ok(())
}
