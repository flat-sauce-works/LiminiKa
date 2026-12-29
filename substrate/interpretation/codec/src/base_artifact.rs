// name: substrate/interpretation/codec/src/base_artifact.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic standalone `.lmnkb` (`CONTAINER_PROFILE_BASE = 4`) container codec (`0` unsafe,
//! `0` float, `0 std::fs`, `0` external deps, WASM-compatible).
//!
//! Enforces strict portability (`CONTAINER_FLAG_LOCAL == 0`), arbitrary caller `domain_tag: u64`
//! (`0` core neutral or open fork/companion band), strictly ascending section ordering
//! (`prev_kind < cur_kind`), mandatory hash- and signature-covered `SECTION_KIND_PROVENANCE = 4`
//! (`< 0xFF00`), unified `Lv.2` `LMNK-V1-*` tamper-evidence over [`DigestPort`] /
//! [`SignatureVerifierPort`], and clean separation between cryptographic verification facts
//! ([`IntegrityState`] x [`ParentChainState`]) and caller admission policies
//! ([`ArtifactAdmissionPolicy`]).

use std::fmt;

use liminika_core::{
    BLAKE3_DIGEST_BYTES, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE,
    CONTAINER_PROFILE_BASE, ContainerError, ContainerHeader, DigestPort, HashScheme,
    MAX_HASH_BYTES, SECTION_KIND_PROVENANCE, SECTION_NS_SECURITY_MIN, SectionInput,
    SignatureVerifierPort, encode_container, required_container_len,
};
use liminika_liminal::{Lacuna, Unclassified};

use crate::integrity_codec::{
    IntegrityError, IntegrityPolicy, IntegrityReport, IntegrityTrustLevel, VerifyingPublicKey,
    parse_and_verify_container_with_port, seal_container_sections_with_port,
};
use crate::ports::{SigningKeyPort, ct_eq_32};
use crate::provenance::{
    ArtifactAdmissionDecision, ArtifactAdmissionPolicy, ArtifactProvenance,
    ArtifactVerificationFacts, IntegrityState, KeyTrust, ParentChainState,
};

const KEY_FINGERPRINT_DOMAIN: &[u8] = b"LMNK-V1-KEY-FP\0";

/// Structured fail-closed error returned by `.lmnkb` base artifact encoding and verification
/// (`Copy`, zero `String`; satisfies `EA-04` `NoRawStringInSecurityError`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaseArtifactError {
    /// Underlying `Lv.2` `LMNK` container framing, ordering, or CRC32 error.
    Container(ContainerError),
    /// Unified cryptographic integrity (`0xFF01`/`0xFF02`) verification or signing error.
    Integrity(IntegrityError),
    /// Container carried `CONTAINER_FLAG_LOCAL`, violating `.lmnkb` portability.
    LocalContamination,
    /// Container `profile_kind` was not `CONTAINER_PROFILE_BASE` (`4`).
    WrongProfile,
    /// Mandatory covered `SECTION_KIND_PROVENANCE` (`4`) section was absent.
    MissingProvenance,
    /// `ArtifactProvenance` header, ASCII bounds, zero padding, unused parent slots, or
    /// `domain_tag` binding was malformed or inconsistent.
    MalformedProvenance,
    /// `ArtifactProvenance` declared a structurally valid unknown future PQ or fork
    /// `parent_hash_scheme` (`Lacuna::Exterior`, distinct from corruption).
    UnsupportedParentHashScheme(u16),
    /// Portable `.lmnkb` provenance string contained a host filesystem path fragment.
    HostPathLeak,
    /// Caller or input attempted to supply a disallowed or security-band section kind.
    DisallowedSectionKind,
}

impl BaseArtifactError {
    /// Returns the four-state [`Lacuna`] classification of this rejection.
    ///
    /// Unknown future PQ or fork-band cryptographic / parent-hash schemes classify cleanly as
    /// [`Lacuna::Exterior`] rather than [`Lacuna::Undefined`].
    #[inline(always)]
    #[must_use]
    pub const fn lacuna(self) -> Lacuna {
        match self {
            Self::UnsupportedParentHashScheme(_)
            | Self::Integrity(
                IntegrityError::UnsupportedHashScheme(_)
                | IntegrityError::UnsupportedSignatureScheme(_),
            ) => Lacuna::Exterior,
            _ => Lacuna::Undefined,
        }
    }
}

impl fmt::Display for BaseArtifactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Container(e) => write!(f, "base artifact container error: {e}"),
            Self::Integrity(e) => write!(f, "base artifact integrity error: {e}"),
            Self::LocalContamination => {
                f.write_str("base artifact cannot carry CONTAINER_FLAG_LOCAL")
            }
            Self::WrongProfile => f.write_str("base artifact requires CONTAINER_PROFILE_BASE (4)"),
            Self::MissingProvenance => {
                f.write_str("base artifact is missing covered SECTION_KIND_PROVENANCE (4)")
            }
            Self::MalformedProvenance => {
                f.write_str("base artifact provenance section is malformed or domain_tag mismatch")
            }
            Self::UnsupportedParentHashScheme(s) => {
                write!(f, "unsupported future parent_hash_scheme {s}")
            }
            Self::HostPathLeak => {
                f.write_str("portable base artifact provenance contains a host path fragment")
            }
            Self::DisallowedSectionKind => {
                f.write_str("base artifact payload section uses a reserved or disallowed kind")
            }
        }
    }
}

impl std::error::Error for BaseArtifactError {}

impl From<ContainerError> for BaseArtifactError {
    fn from(e: ContainerError) -> Self {
        match e {
            ContainerError::LocalContamination => Self::LocalContamination,
            other => Self::Container(other),
        }
    }
}

impl From<IntegrityError> for BaseArtifactError {
    fn from(e: IntegrityError) -> Self {
        match e {
            IntegrityError::Container(ContainerError::LocalContamination) => {
                Self::LocalContamination
            }
            other => Self::Integrity(other),
        }
    }
}

/// Caller cryptographic verification mode for `.lmnkb` standalone base artifacts.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BaseArtifactPolicy {
    /// Permits unsigned `.lmnkb` containers (`IntegrityState::UnsignedSelfDeclared`) while failing
    /// closed on any tampered `0xFF01`/`0xFF02` sections.
    AllowUnsigned,
    /// Requires a verified `0xFF01` content hash (`IntegrityState::ContentHashMatched`).
    RequireContentHash,
    /// Requires both `0xFF01` and strict `0xFF02` verification against `key`, labeling the signer
    /// as [`KeyTrust::UnverifiedSigner`].
    VerifyWithUnverifiedSigner(VerifyingPublicKey),
    /// Requires both `0xFF01` and strict `0xFF02` verification against a policy-trusted `key`,
    /// labeling the signer as [`KeyTrust::TrustedByCallerPolicy`].
    RequireTrustedSigner(VerifyingPublicKey),
}

/// Verified standalone `.lmnkb` base artifact exposing two-axis orthogonal verification facts
/// ([`IntegrityState`] x [`ParentChainState`]) and authenticated non-security payload sections.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedBaseArtifact {
    /// Verified container header (`profile_kind == CONTAINER_PROFILE_BASE`, `LOCAL == 0`).
    pub header: ContainerHeader,
    /// Authenticated `SECTION_KIND_PROVENANCE = 4` descriptor.
    pub provenance: ArtifactProvenance,
    /// Axis 1 cryptographic tamper-evidence state (never implies legal truth).
    pub integrity_state: IntegrityState,
    /// Axis 2 parent content-digest chain linkage state.
    pub parent_chain_state: ParentChainState,
    /// Underlying canonical `LMNK-V1-*` integrity report.
    pub integrity_report: IntegrityReport,
    payload_sections: Vec<(u16, Vec<u8>)>,
}

impl VerifiedBaseArtifact {
    /// Returns a read-only [`ArtifactVerificationFacts`] view suitable for policy evaluation.
    #[must_use]
    pub fn facts(&self) -> ArtifactVerificationFacts<'_> {
        ArtifactVerificationFacts {
            domain_tag: self.header.domain_tag,
            provenance: &self.provenance,
            integrity_state: self.integrity_state,
            parent_chain_state: self.parent_chain_state,
            integrity_report: self.integrity_report,
        }
    }

    /// Evaluates this verified artifact against a caller-supplied [`ArtifactAdmissionPolicy`].
    #[must_use]
    pub fn evaluate_admission(
        &self,
        policy: &dyn ArtifactAdmissionPolicy,
    ) -> ArtifactAdmissionDecision {
        policy.evaluate(&self.facts())
    }

    /// Looks up an authenticated non-security payload section by `kind` (`< 0xFF00`).
    #[must_use]
    pub fn payload_section(&self, kind: u16) -> Option<&[u8]> {
        if kind >= SECTION_NS_SECURITY_MIN {
            return None;
        }
        self.payload_sections
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, data)| data.as_slice())
    }
}

fn validate_payload_sections_for_base(
    sections: &[SectionInput<'_>],
) -> Result<(), BaseArtifactError> {
    let mut prev_kind = 0u16;
    for (idx, sec) in sections.iter().enumerate() {
        if sec.kind == SECTION_KIND_PROVENANCE || sec.kind >= SECTION_NS_SECURITY_MIN {
            return Err(BaseArtifactError::DisallowedSectionKind);
        }
        if idx > 0 && prev_kind >= sec.kind {
            return Err(BaseArtifactError::Container(
                ContainerError::InvalidArgument,
            ));
        }
        prev_kind = sec.kind;
    }
    Ok(())
}

fn assemble_ordered_base_sections<'a>(
    prov_bytes: &'a [u8],
    payload_sections: &[SectionInput<'a>],
) -> Vec<SectionInput<'a>> {
    let mut out = Vec::with_capacity(payload_sections.len() + 1);
    let mut inserted_prov = false;
    for &sec in payload_sections {
        if !inserted_prov && sec.kind > SECTION_KIND_PROVENANCE {
            out.push(SectionInput {
                kind: SECTION_KIND_PROVENANCE,
                flags: 0,
                payload: prov_bytes,
            });
            inserted_prov = true;
        }
        out.push(sec);
    }
    if !inserted_prov {
        out.push(SectionInput {
            kind: SECTION_KIND_PROVENANCE,
            flags: 0,
            payload: prov_bytes,
        });
    }
    out
}

fn compute_key_fingerprint(
    vk: &VerifyingPublicKey,
    digest_port: &dyn DigestPort,
) -> Result<[u8; BLAKE3_DIGEST_BYTES], BaseArtifactError> {
    let scheme_le = vk.scheme().code_u16().to_le_bytes();
    let mut out = [0u8; MAX_HASH_BYTES];
    let written = digest_port
        .digest_chunks(
            HashScheme::Blake3,
            &[KEY_FINGERPRINT_DOMAIN, &scheme_le, vk.as_slice()],
            &mut out,
        )
        .map_err(IntegrityError::from)?;
    if written != BLAKE3_DIGEST_BYTES {
        return Err(BaseArtifactError::Integrity(
            IntegrityError::MalformedPayload,
        ));
    }
    let mut fp = [0u8; BLAKE3_DIGEST_BYTES];
    fp.copy_from_slice(&out[..BLAKE3_DIGEST_BYTES]);
    Ok(fp)
}

fn resolve_parent_chain_state(
    provenance: &ArtifactProvenance,
    known_parent_digests: Option<&[[u8; BLAKE3_DIGEST_BYTES]]>,
) -> ParentChainState {
    let active = provenance.active_parent_digests();
    if active.is_empty() {
        return ParentChainState::NoParents;
    }
    let Some(known) = known_parent_digests else {
        return ParentChainState::DeclaredUnresolved;
    };
    let all_matched = active
        .iter()
        .all(|declared| known.iter().any(|candidate| ct_eq_32(declared, candidate)));
    if all_matched {
        ParentChainState::AllParentsDigestMatched
    } else {
        ParentChainState::DeclaredUnresolved
    }
}

/// Encodes a portable standalone `.lmnkb` (`CONTAINER_PROFILE_BASE = 4`,
/// `CONTAINER_FLAG_PORTABLE_PACKAGE`, `CONTAINER_FLAG_LOCAL == 0`) container sealed via canonical
/// `LMNK-V1-*` BLAKE3 (`0xFF01`) and optional Ed25519 signature (`0xFF02`).
///
/// Automatically inserts `SECTION_KIND_PROVENANCE = 4` in strict ascending section order among
/// `payload_sections` and enforces `provenance.domain_tag == domain_tag`.
///
/// # Errors
/// Returns [`BaseArtifactError`] on `domain_tag` mismatch, disallowed/non-ascending section kinds,
/// host-path PII leak, malformed provenance, or container/signing failure.
pub fn encode_lmnkb_with_port(
    domain_tag: u64,
    topology_crc32: u32,
    provenance: &ArtifactProvenance,
    payload_sections: &[SectionInput<'_>],
    digest_port: &dyn DigestPort,
    signing_key: Option<&dyn SigningKeyPort>,
) -> Result<Vec<u8>, BaseArtifactError> {
    if provenance.domain_tag != domain_tag {
        return Err(BaseArtifactError::MalformedProvenance);
    }
    validate_payload_sections_for_base(payload_sections)?;
    let prov_bytes = provenance.to_le_bytes(true)?;
    let ordered = assemble_ordered_base_sections(&prov_bytes, payload_sections);
    let sealed = seal_container_sections_with_port(
        CONTAINER_PROFILE_BASE,
        CONTAINER_FLAG_PORTABLE_PACKAGE,
        topology_crc32,
        domain_tag,
        &ordered,
        digest_port,
        signing_key,
    )?;
    Ok(sealed)
}

/// Encodes an unsigned portable `.lmnkb` (`CONTAINER_PROFILE_BASE = 4`, zero `0xFF01`/`0xFF02`
/// sections) for workflows exercising [`IntegrityState::UnsignedSelfDeclared`].
///
/// # Errors
/// Returns [`BaseArtifactError`] on `domain_tag` mismatch, disallowed/non-ascending section kinds,
/// host-path PII leak, malformed provenance, or container encoding failure.
pub fn encode_lmnkb_unsigned(
    domain_tag: u64,
    topology_crc32: u32,
    provenance: &ArtifactProvenance,
    payload_sections: &[SectionInput<'_>],
) -> Result<Vec<u8>, BaseArtifactError> {
    if provenance.domain_tag != domain_tag {
        return Err(BaseArtifactError::MalformedProvenance);
    }
    validate_payload_sections_for_base(payload_sections)?;
    let prov_bytes = provenance.to_le_bytes(true)?;
    let ordered = assemble_ordered_base_sections(&prov_bytes, payload_sections);
    let req_len = required_container_len(&ordered)?;
    let mut out = vec![0u8; req_len];
    let written = encode_container(
        CONTAINER_PROFILE_BASE,
        CONTAINER_FLAG_PORTABLE_PACKAGE,
        topology_crc32,
        domain_tag,
        &ordered,
        &mut out,
    )?;
    out.truncate(written);
    Ok(out)
}

/// Verifies an untrusted `Unclassified<&[u8]>` standalone `.lmnkb` container fail-closed over
/// `Lv.2` [`DigestPort`] and [`SignatureVerifierPort`].
///
/// Enforces single-parse `Unclassified x Lacuna` container framing, `CONTAINER_PROFILE_BASE = 4`,
/// `CONTAINER_FLAG_LOCAL == 0`, mandatory covered `SECTION_KIND_PROVENANCE = 4` (`< 0xFF00`),
/// `provenance.domain_tag == header.domain_tag`, portable host-path blocking, and orthogonal
/// two-axis reporting ([`IntegrityState`] x [`ParentChainState`]).
///
/// # Errors
/// Returns [`BaseArtifactError`] on any container, integrity, profile, local-contamination,
/// provenance, PQ `Exterior` scheme, or host-path failure.
pub fn verify_lmnkb_with_port(
    raw: Unclassified<&[u8]>,
    policy: &BaseArtifactPolicy,
    known_parent_digests: Option<&[[u8; BLAKE3_DIGEST_BYTES]]>,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<VerifiedBaseArtifact, BaseArtifactError> {
    let (integrity_policy, signer_spec) = match policy {
        BaseArtifactPolicy::AllowUnsigned => (IntegrityPolicy::AllowUnsigned, None),
        BaseArtifactPolicy::RequireContentHash => (IntegrityPolicy::RequireContentHash, None),
        BaseArtifactPolicy::VerifyWithUnverifiedSigner(vk) => (
            IntegrityPolicy::RequireSignature(vk.clone()),
            Some((vk, KeyTrust::UnverifiedSigner)),
        ),
        BaseArtifactPolicy::RequireTrustedSigner(vk) => (
            IntegrityPolicy::RequireSignature(vk.clone()),
            Some((vk, KeyTrust::TrustedByCallerPolicy)),
        ),
    };

    let (obs_view, integrity_report) =
        parse_and_verify_container_with_port(raw, &integrity_policy, digest_port, sig_port)?;
    let view = obs_view.into_inner();
    let header = *view.header();

    if (header.container_flags & CONTAINER_FLAG_LOCAL) != 0 {
        return Err(BaseArtifactError::LocalContamination);
    }
    if header.profile_kind != CONTAINER_PROFILE_BASE {
        return Err(BaseArtifactError::WrongProfile);
    }

    let (_, prov_slice) = view
        .find_section(SECTION_KIND_PROVENANCE)
        .ok_or(BaseArtifactError::MissingProvenance)?;
    let provenance = ArtifactProvenance::from_le_bytes(prov_slice, true)?;
    if provenance.domain_tag != header.domain_tag {
        return Err(BaseArtifactError::MalformedProvenance);
    }

    let mut payload_sections = Vec::with_capacity(view.section_count());
    for i in 0..view.section_count() {
        if let Some((entry, slice)) = view.section_at(i)
            && entry.kind < SECTION_NS_SECURITY_MIN
        {
            payload_sections.push((entry.kind, slice.to_vec()));
        }
    }

    let integrity_state = match (integrity_report.trust_level, signer_spec) {
        (IntegrityTrustLevel::SignatureVerified, Some((vk, key_trust))) => {
            let key_fingerprint = compute_key_fingerprint(vk, digest_port)?;
            IntegrityState::SignedByKey {
                key_fingerprint,
                scheme: vk.scheme(),
                key_trust,
            }
        }
        (IntegrityTrustLevel::ContentHashVerified, _) => IntegrityState::ContentHashMatched,
        (IntegrityTrustLevel::Unsigned, _) => IntegrityState::UnsignedSelfDeclared,
        _ => {
            return Err(BaseArtifactError::Integrity(
                IntegrityError::PolicyRequirementUnmet,
            ));
        }
    };

    let parent_chain_state = resolve_parent_chain_state(&provenance, known_parent_digests);

    Ok(VerifiedBaseArtifact {
        header,
        provenance,
        integrity_state,
        parent_chain_state,
        integrity_report,
        payload_sections,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::{CoreCryptoError, SigScheme};
    use crate::ports::CryptoError;
    use crate::provenance::{
        ARTIFACT_PROVENANCE_FIXED_HEADER_BYTES, AdmissionRejectReason, ArtifactOriginKind,
        CallerDecidedPolicy, OfficialPermissivePolicy,
    };
    use liminika_core::{
        CONTAINER_DOMAIN_TAG_CORE, CONTAINER_DOMAIN_TAG_FORK_MIN, CONTAINER_PROFILE_STATE,
        SECTION_KIND_CONTENT_HASH, compute_crc32_ieee,
    };

    #[derive(Clone, Copy)]
    struct TestCrypto;

    struct TestSigner {
        pk: [u8; 32],
    }

    impl DigestPort for TestCrypto {
        fn digest_chunks(
            &self,
            scheme: HashScheme,
            chunks: &[&[u8]],
            out: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            let need = scheme.digest_len();
            if out.len() < need {
                return Err(CoreCryptoError::BufferTooSmall);
            }
            let mut acc = Vec::new();
            acc.extend_from_slice(&scheme.code_u16().to_le_bytes());
            for c in chunks {
                acc.extend_from_slice(&(c.len() as u64).to_le_bytes());
                acc.extend_from_slice(c);
            }
            for i in 0..8usize {
                acc.push(i as u8);
                let crc = compute_crc32_ieee(&acc);
                out[i * 4..(i + 1) * 4].copy_from_slice(&crc.to_le_bytes());
            }
            Ok(need)
        }
    }

    impl SignatureVerifierPort for TestCrypto {
        fn validate_public_key(
            &self,
            scheme: SigScheme,
            pubkey: &[u8],
        ) -> Result<(), CoreCryptoError> {
            if pubkey.len() != scheme.public_key_len() || pubkey.iter().all(|&b| b == 0) {
                return Err(CoreCryptoError::InvalidKey);
            }
            Ok(())
        }

        fn verify_strict(
            &self,
            scheme: SigScheme,
            pubkey: &[u8],
            message: &[u8],
            signature: &[u8],
        ) -> Result<(), CoreCryptoError> {
            self.validate_public_key(scheme, pubkey)?;
            if signature.len() != scheme.signature_len() {
                return Err(CoreCryptoError::InvalidLength);
            }
            let expected = sign_deterministic(pubkey, message);
            if expected.as_slice() == signature {
                Ok(())
            } else {
                Err(CoreCryptoError::SignatureVerificationFailed)
            }
        }
    }

    fn sign_deterministic(pk: &[u8], msg: &[u8]) -> [u8; 64] {
        let mut lo = [0u8; 32];
        let mut hi = [0u8; 32];
        let _ = TestCrypto.digest_chunks(HashScheme::Blake3, &[b"SIG-LO", pk, msg], &mut lo);
        let _ = TestCrypto.digest_chunks(HashScheme::Blake3, &[b"SIG-HI", pk, msg], &mut hi);
        let mut sig = [0u8; 64];
        sig[..32].copy_from_slice(&lo);
        sig[32..].copy_from_slice(&hi);
        sig
    }

    impl SigningKeyPort for TestSigner {
        fn scheme(&self) -> SigScheme {
            SigScheme::Ed25519
        }

        fn verifying_key_bytes(&self) -> &[u8] {
            &self.pk
        }

        fn sign_message(&self, message: &[u8]) -> Result<Vec<u8>, CryptoError> {
            Ok(sign_deterministic(&self.pk, message).to_vec())
        }
    }

    #[test]
    fn lmnkb_roundtrip_arbitrary_domain_tag_two_axis_states_and_policy_separation() {
        let crypto = TestCrypto;
        let signer = TestSigner { pk: [0x31u8; 32] };
        let vk = VerifyingPublicKey::from_bytes_with_port(signer.pk, &crypto).expect("vk");
        let parent_a = [0xAAu8; 32];
        let parent_b = [0xBBu8; 32];
        let fork_tag = CONTAINER_DOMAIN_TAG_FORK_MIN + 0x42;

        let prov = ArtifactProvenance::new_with_parents(
            ArtifactOriginKind::Derived,
            fork_tag,
            "MIT OR Apache-2.0",
            "liminika-test-suite",
            &[parent_a, parent_b],
        )
        .expect("prov");
        let payload = b"domain-neutral-base-artifact-payload";
        let secs = [SectionInput {
            kind: 0x0500,
            flags: 0,
            payload,
        }];
        let bytes =
            encode_lmnkb_with_port(fork_tag, 0x1234_5678, &prov, &secs, &crypto, Some(&signer))
                .expect("encode lmnkb");

        // 1. Trusted signer + AllParentsDigestMatched -> OfficialPermissivePolicy::strict_trusted admits.
        let v_trusted = verify_lmnkb_with_port(
            Unclassified::new(&bytes),
            &BaseArtifactPolicy::RequireTrustedSigner(vk.clone()),
            Some(&[parent_b, parent_a]),
            &crypto,
            &crypto,
        )
        .expect("verify trusted");
        assert_eq!(v_trusted.header.domain_tag, fork_tag);
        assert_eq!(v_trusted.payload_section(0x0500), Some(payload.as_slice()));
        assert_eq!(v_trusted.payload_section(SECTION_KIND_CONTENT_HASH), None);
        assert_eq!(
            v_trusted.parent_chain_state,
            ParentChainState::AllParentsDigestMatched
        );
        assert!(matches!(
            v_trusted.integrity_state,
            IntegrityState::SignedByKey {
                scheme: SigScheme::Ed25519,
                key_trust: KeyTrust::TrustedByCallerPolicy,
                ..
            }
        ));
        assert_eq!(
            v_trusted.evaluate_admission(&OfficialPermissivePolicy::strict_trusted()),
            ArtifactAdmissionDecision::Admit
        );

        // 2. Same signed artifact verified as UnverifiedSigner + unresolved parents.
        let v_unverified = verify_lmnkb_with_port(
            Unclassified::new(&bytes),
            &BaseArtifactPolicy::VerifyWithUnverifiedSigner(vk),
            None,
            &crypto,
            &crypto,
        )
        .expect("verify unverified signer");
        assert!(matches!(
            v_unverified.integrity_state,
            IntegrityState::SignedByKey {
                key_trust: KeyTrust::UnverifiedSigner,
                ..
            }
        ));
        assert_eq!(
            v_unverified.parent_chain_state,
            ParentChainState::DeclaredUnresolved
        );
        assert_eq!(
            v_unverified.evaluate_admission(&OfficialPermissivePolicy::strict_trusted()),
            ArtifactAdmissionDecision::Reject(AdmissionRejectReason::UntrustedSigner)
        );
        assert_eq!(
            v_unverified.evaluate_admission(&OfficialPermissivePolicy::new()),
            ArtifactAdmissionDecision::Admit
        );

        // 3. ContentHashMatched with non-permissive declared license -> Official rejects, Caller admits.
        let prop_prov = ArtifactProvenance::new_root(
            ArtifactOriginKind::Authored,
            CONTAINER_DOMAIN_TAG_CORE,
            "Proprietary-Internal-1.0",
            "enterprise-builder",
        )
        .expect("prop prov");
        let prop_bytes = encode_lmnkb_with_port(
            CONTAINER_DOMAIN_TAG_CORE,
            0,
            &prop_prov,
            &secs,
            &crypto,
            None,
        )
        .expect("encode prop");
        let v_prop = verify_lmnkb_with_port(
            Unclassified::new(&prop_bytes),
            &BaseArtifactPolicy::RequireContentHash,
            None,
            &crypto,
            &crypto,
        )
        .expect("verify prop");
        assert_eq!(v_prop.integrity_state, IntegrityState::ContentHashMatched);
        assert_eq!(v_prop.parent_chain_state, ParentChainState::NoParents);
        assert_eq!(
            v_prop.evaluate_admission(&OfficialPermissivePolicy::new()),
            ArtifactAdmissionDecision::Reject(AdmissionRejectReason::DisallowedLicense)
        );
        assert_eq!(
            v_prop.evaluate_admission(&CallerDecidedPolicy {
                require_content_hash: true,
                require_trusted_signer: false,
                require_resolved_parents: true,
            }),
            ArtifactAdmissionDecision::Admit
        );

        // 4. UnsignedSelfDeclared -> rejected by OfficialPermissivePolicy, admitted by CallerDecidedPolicy::allow_all.
        let unsigned = encode_lmnkb_unsigned(CONTAINER_DOMAIN_TAG_CORE, 0, &prop_prov, &secs)
            .expect("unsigned");
        let v_unsigned = verify_lmnkb_with_port(
            Unclassified::new(&unsigned),
            &BaseArtifactPolicy::AllowUnsigned,
            None,
            &crypto,
            &crypto,
        )
        .expect("verify unsigned");
        assert_eq!(
            v_unsigned.integrity_state,
            IntegrityState::UnsignedSelfDeclared
        );
        assert_eq!(
            v_unsigned.evaluate_admission(&CallerDecidedPolicy::allow_all()),
            ArtifactAdmissionDecision::Admit
        );
    }

    #[test]
    fn base_artifact_error_all_variants_and_pq_exterior_classification() {
        let crypto = TestCrypto;
        let payload = b"payload";
        let prov = ArtifactProvenance::new_root(
            ArtifactOriginKind::Observed,
            0,
            "Apache-2.0",
            "producer-a",
        )
        .expect("prov");

        // 1. DisallowedSectionKind (passing SECTION_KIND_PROVENANCE or >= 0xFF00).
        let bad_sec = [SectionInput {
            kind: SECTION_KIND_PROVENANCE,
            flags: 0,
            payload,
        }];
        assert_eq!(
            encode_lmnkb_with_port(0, 0, &prov, &bad_sec, &crypto, None),
            Err(BaseArtifactError::DisallowedSectionKind)
        );
        let bad_sec_hi = [SectionInput {
            kind: SECTION_KIND_CONTENT_HASH,
            flags: 0,
            payload,
        }];
        assert_eq!(
            encode_lmnkb_unsigned(0, 0, &prov, &bad_sec_hi),
            Err(BaseArtifactError::DisallowedSectionKind)
        );

        // 2. HostPathLeak on declared_license_spdx and producer_tag.
        assert_eq!(
            ArtifactProvenance::new_root(
                ArtifactOriginKind::Authored,
                0,
                "MIT",
                "C:\\Users\\alice\\repo",
            ),
            Err(BaseArtifactError::HostPathLeak)
        );
        assert_eq!(
            ArtifactProvenance::new_root(
                ArtifactOriginKind::Authored,
                0,
                "/home/bob/license.txt",
                "ok-prod",
            ),
            Err(BaseArtifactError::HostPathLeak)
        );

        // 3. Container(BufferTooSmall) on truncated input.
        let err_short = verify_lmnkb_with_port(
            Unclassified::new(&[0u8; 8]),
            &BaseArtifactPolicy::AllowUnsigned,
            None,
            &crypto,
            &crypto,
        )
        .unwrap_err();
        assert!(matches!(
            err_short,
            BaseArtifactError::Integrity(IntegrityError::Container(ContainerError::BufferTooSmall))
        ));
        assert_eq!(err_short.lacuna(), Lacuna::Undefined);

        // Also trigger direct BaseArtifactError::Container via non-ascending payload sections.
        let unsorted = [
            SectionInput {
                kind: 0x0502,
                flags: 0,
                payload,
            },
            SectionInput {
                kind: 0x0501,
                flags: 0,
                payload,
            },
        ];
        assert_eq!(
            encode_lmnkb_unsigned(0, 0, &prov, &unsorted),
            Err(BaseArtifactError::Container(
                ContainerError::InvalidArgument
            ))
        );

        // 4. LocalContamination when CONTAINER_FLAG_LOCAL is set.
        let prov_bytes = prov.to_le_bytes(true).expect("prov bytes");
        let raw_secs = [SectionInput {
            kind: SECTION_KIND_PROVENANCE,
            flags: 0,
            payload: &prov_bytes,
        }];
        let local_lmnkb = seal_container_sections_with_port(
            CONTAINER_PROFILE_BASE,
            CONTAINER_FLAG_LOCAL,
            0,
            0,
            &raw_secs,
            &crypto,
            None,
        )
        .expect("local raw");
        assert_eq!(
            verify_lmnkb_with_port(
                Unclassified::new(&local_lmnkb),
                &BaseArtifactPolicy::RequireContentHash,
                None,
                &crypto,
                &crypto,
            ),
            Err(BaseArtifactError::LocalContamination)
        );

        // 5. WrongProfile when profile_kind != CONTAINER_PROFILE_BASE.
        let wrong_prof = seal_container_sections_with_port(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_PORTABLE_PACKAGE,
            0,
            0,
            &raw_secs,
            &crypto,
            None,
        )
        .expect("wrong prof");
        assert_eq!(
            verify_lmnkb_with_port(
                Unclassified::new(&wrong_prof),
                &BaseArtifactPolicy::RequireContentHash,
                None,
                &crypto,
                &crypto,
            ),
            Err(BaseArtifactError::WrongProfile)
        );

        // 6. MissingProvenance when SECTION_KIND_PROVENANCE is stripped.
        let no_prov_secs = [SectionInput {
            kind: 0x0500,
            flags: 0,
            payload,
        }];
        let stripped = seal_container_sections_with_port(
            CONTAINER_PROFILE_BASE,
            CONTAINER_FLAG_PORTABLE_PACKAGE,
            0,
            0,
            &no_prov_secs,
            &crypto,
            None,
        )
        .expect("stripped");
        assert_eq!(
            verify_lmnkb_with_port(
                Unclassified::new(&stripped),
                &BaseArtifactPolicy::RequireContentHash,
                None,
                &crypto,
                &crypto,
            ),
            Err(BaseArtifactError::MissingProvenance)
        );

        // 7. MalformedProvenance: header domain_tag != provenance domain_tag.
        let tag_mismatch = seal_container_sections_with_port(
            CONTAINER_PROFILE_BASE,
            CONTAINER_FLAG_PORTABLE_PACKAGE,
            0,
            99,
            &raw_secs,
            &crypto,
            None,
        )
        .expect("tag mismatch");
        assert_eq!(
            verify_lmnkb_with_port(
                Unclassified::new(&tag_mismatch),
                &BaseArtifactPolicy::RequireContentHash,
                None,
                &crypto,
                &crypto,
            ),
            Err(BaseArtifactError::MalformedProvenance)
        );

        // 8. UnsupportedParentHashScheme(2) -> Lacuna::Exterior (PQ headroom).
        let mut pq_prov = vec![0u8; ARTIFACT_PROVENANCE_FIXED_HEADER_BYTES + 256];
        pq_prov[0..2].copy_from_slice(&1u16.to_le_bytes());
        pq_prov[2..4].copy_from_slice(&2u16.to_le_bytes()); // future scheme 2
        pq_prov[4] = ArtifactOriginKind::Synthesized.code();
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
            &crypto,
            None,
        )
        .expect("pq lmnkb");
        let pq_err = verify_lmnkb_with_port(
            Unclassified::new(&pq_lmnkb),
            &BaseArtifactPolicy::RequireContentHash,
            None,
            &crypto,
            &crypto,
        )
        .unwrap_err();
        assert_eq!(pq_err, BaseArtifactError::UnsupportedParentHashScheme(2));
        assert_eq!(pq_err.lacuna(), Lacuna::Exterior);

        // 9. Integrity(ContentHashMismatch) via 1-byte tamper of sealed payload.
        let mut tampered =
            encode_lmnkb_with_port(0, 0, &prov, &no_prov_secs, &crypto, None).expect("sealed");
        let last_payload_idx = tampered.len() - 64;
        tampered[last_payload_idx] ^= 0x01;
        let tam_err = verify_lmnkb_with_port(
            Unclassified::new(&tampered),
            &BaseArtifactPolicy::RequireContentHash,
            None,
            &crypto,
            &crypto,
        )
        .unwrap_err();
        assert!(matches!(tam_err, BaseArtifactError::Integrity(_)));
    }
}
