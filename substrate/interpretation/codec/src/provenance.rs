// name: substrate/interpretation/codec/src/provenance.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Policy-neutral, tamper-evident artifact provenance descriptor (`SECTION_KIND_PROVENANCE = 4`)
//! and two-axis verification vs. caller admission policy separation (`0` unsafe, `0` float,
//! `0 std::fs`, `0` external deps, WASM-compatible).
//!
//! # Mechanism vs. Policy Boundary
//!
//! Cryptographic verification over [`ArtifactProvenance`] establishes **Integrity** (zero
//! post-creation tampering, payload substitution, or provenance stripping) and parent digest
//! linkage. It **never** guarantees **Legal Truth** (the factual or legal accuracy of the
//! author's initial self-declared license or producer identity).
//!
//! Therefore, the core codec records and authenticates neutral facts ([`IntegrityState`] x
//! [`ParentChainState`]) without hardcoding license refusals, while callers supply an
//! [`ArtifactAdmissionPolicy`] (such as [`OfficialPermissivePolicy`] or [`CallerDecidedPolicy`])
//! to decide acceptance.

use std::fmt;

use liminika_core::{BLAKE3_DIGEST_BYTES, HashScheme, SigScheme};

use crate::base_artifact::BaseArtifactError;
use crate::integrity_codec::IntegrityReport;
use crate::path_policy::find_host_path_fragment;

/// Active binary schema version for [`ArtifactProvenance`] (`1`).
pub const ARTIFACT_PROVENANCE_SCHEMA_V1: u16 = 1;

/// Maximum number of parent content digests recorded in [`ArtifactProvenance`] (`4`).
pub const ARTIFACT_PROVENANCE_MAX_PARENTS: usize = 4;

/// Maximum UTF-8 printable-ASCII byte length for `declared_license_spdx` (`64`).
pub const ARTIFACT_PROVENANCE_MAX_SPDX_BYTES: usize = 64;

/// Maximum UTF-8 printable-ASCII byte length for `producer_tag` (`64`).
pub const ARTIFACT_PROVENANCE_MAX_PRODUCER_BYTES: usize = 64;

/// Fixed `align(8)` header byte width preceding the parent digest array (`24 B`).
pub const ARTIFACT_PROVENANCE_FIXED_HEADER_BYTES: usize = 24;

/// Fixed byte width of the `4 x 32 B` BLAKE3 parent digest table (`128 B`).
pub const ARTIFACT_PROVENANCE_BLAKE3_TABLE_BYTES: usize =
    ARTIFACT_PROVENANCE_MAX_PARENTS * BLAKE3_DIGEST_BYTES;

/// Hard upper bound on any encoded [`ArtifactProvenance`] section payload (`512 B`, PQ headroom).
pub const ARTIFACT_PROVENANCE_MAX_BYTES: usize = 512;

/// Positive-only permissive SPDX allowlist enforced by [`OfficialPermissivePolicy`].
pub const OFFICIAL_PERMISSIVE_SPDX_ALLOWLIST: &[&str] = &[
    "0BSD",
    "Apache-2.0",
    "Apache-2.0 OR MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC-BY-4.0",
    "CC0-1.0",
    "ISC",
    "MIT",
    "MIT OR Apache-2.0",
    "Unlicense",
    "Zlib",
];

/// Domain-agnostic self-declared creation category carried inside [`ArtifactProvenance`].
#[non_exhaustive]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArtifactOriginKind {
    /// Directly authored artifact with zero or optional upstream references.
    Authored = 1,
    /// Derived deterministically or mechanically from one or more parent artifacts.
    Derived = 2,
    /// Captured from an external measurement or observation source.
    Observed = 3,
    /// Synthesized by combining or transforming upstream inputs.
    Synthesized = 4,
}

impl ArtifactOriginKind {
    /// Returns the canonical wire byte code (`1..=4`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Decodes a canonical wire byte code (`1..=4`), returning `None` for `0` or unknown values.
    #[inline(always)]
    #[must_use]
    pub const fn from_code(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Authored),
            2 => Some(Self::Derived),
            3 => Some(Self::Observed),
            4 => Some(Self::Synthesized),
            _ => None,
        }
    }
}

/// Policy-neutral provenance descriptor stored strictly inside the hash- and signature-covered
/// core section `SECTION_KIND_PROVENANCE = 4` (`< 0xFF00`).
///
/// Completely wall-clock free and host-path free (`align(8)` canonical little-endian wire format)
/// so identical inputs produce bit-identical bytes across Windows, Linux, and macOS.
///
/// Cryptographic sealing of this section proves **Integrity** (no post-creation modification or
/// stripping) and **never** certifies the **Legal Truth** of the author's initial declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactProvenance {
    /// Schema revision (`ARTIFACT_PROVENANCE_SCHEMA_V1 = 1`).
    pub schema_version: u16,
    /// Wire hash scheme code covering `parent_digests` (`HashScheme::Blake3.code_u16() = 1`).
    pub parent_hash_scheme: u16,
    /// Self-declared domain-neutral origin classification.
    pub origin_kind: ArtifactOriginKind,
    /// Number of active parent digests (`0..=4`); slots `parent_count..4` must be all-zero.
    pub parent_count: u8,
    /// Caller domain discriminator (must equal the enclosing container header `domain_tag`).
    pub domain_tag: u64,
    /// Self-declared SPDX license expression (`1..=64 B` printable ASCII, arbitrary string
    /// permitted at the codec layer; portable containers reject host paths).
    pub declared_license_spdx: String,
    /// Self-declared producer label (`1..=64 B` printable ASCII; portable containers reject host
    /// paths).
    pub producer_tag: String,
    /// Up to 4 fixed-width parent content digests (unused slots `parent_count..4` strictly zero).
    pub parent_digests: [[u8; BLAKE3_DIGEST_BYTES]; ARTIFACT_PROVENANCE_MAX_PARENTS],
}

fn validate_ascii_member(
    value: &str,
    max_len: usize,
    enforce_portable_host_path: bool,
) -> Result<(), BaseArtifactError> {
    if value.is_empty() || value.len() > max_len {
        return Err(BaseArtifactError::MalformedProvenance);
    }
    if value.bytes().all(|b| b == b' ') {
        return Err(BaseArtifactError::MalformedProvenance);
    }
    if value.bytes().any(|b| !(0x20..=0x7E).contains(&b)) {
        return Err(BaseArtifactError::MalformedProvenance);
    }
    if enforce_portable_host_path && find_host_path_fragment(value).is_some() {
        return Err(BaseArtifactError::HostPathLeak);
    }
    Ok(())
}

#[inline(always)]
const fn align_up_8(len: usize) -> usize {
    (len + 7) & !7
}

impl ArtifactProvenance {
    /// Constructs a validated schema-v1 BLAKE3 [`ArtifactProvenance`] with zero parents.
    ///
    /// # Errors
    /// Returns [`BaseArtifactError::MalformedProvenance`] or [`BaseArtifactError::HostPathLeak`]
    /// if string bounds, printable ASCII, or portable host-path checks fail.
    pub fn new_root(
        origin_kind: ArtifactOriginKind,
        domain_tag: u64,
        declared_license_spdx: impl Into<String>,
        producer_tag: impl Into<String>,
    ) -> Result<Self, BaseArtifactError> {
        Self::new_with_parents(
            origin_kind,
            domain_tag,
            declared_license_spdx,
            producer_tag,
            &[],
        )
    }

    /// Constructs a validated schema-v1 BLAKE3 [`ArtifactProvenance`] with `0..=4` parent digests.
    ///
    /// # Errors
    /// Returns [`BaseArtifactError::MalformedProvenance`] if `parents.len() > 4` or string members
    /// fail ASCII bounds, or [`BaseArtifactError::HostPathLeak`] if any string carries a host path.
    pub fn new_with_parents(
        origin_kind: ArtifactOriginKind,
        domain_tag: u64,
        declared_license_spdx: impl Into<String>,
        producer_tag: impl Into<String>,
        parents: &[[u8; BLAKE3_DIGEST_BYTES]],
    ) -> Result<Self, BaseArtifactError> {
        if parents.len() > ARTIFACT_PROVENANCE_MAX_PARENTS {
            return Err(BaseArtifactError::MalformedProvenance);
        }
        let mut parent_digests = [[0u8; BLAKE3_DIGEST_BYTES]; ARTIFACT_PROVENANCE_MAX_PARENTS];
        for (idx, digest) in parents.iter().enumerate() {
            parent_digests[idx] = *digest;
        }
        let prov = Self {
            schema_version: ARTIFACT_PROVENANCE_SCHEMA_V1,
            parent_hash_scheme: HashScheme::Blake3.code_u16(),
            origin_kind,
            parent_count: parents.len() as u8,
            domain_tag,
            declared_license_spdx: declared_license_spdx.into(),
            producer_tag: producer_tag.into(),
            parent_digests,
        };
        prov.validate(true)?;
        Ok(prov)
    }

    /// Borrows the active `0..parent_count` parent content digests.
    #[inline(always)]
    #[must_use]
    pub fn active_parent_digests(&self) -> &[[u8; BLAKE3_DIGEST_BYTES]] {
        let count = usize::from(self.parent_count).min(ARTIFACT_PROVENANCE_MAX_PARENTS);
        &self.parent_digests[..count]
    }

    /// Validates all structural, zero-slot, scheme, ASCII, and optional portable host-path rules.
    ///
    /// # Errors
    /// Returns [`BaseArtifactError::UnsupportedParentHashScheme`] (`Lacuna::Exterior`) for unknown
    /// non-zero future hash schemes, [`BaseArtifactError::HostPathLeak`] on portable host paths,
    /// or [`BaseArtifactError::MalformedProvenance`] on any structural violation.
    pub fn validate(&self, enforce_portable_host_path: bool) -> Result<(), BaseArtifactError> {
        if self.schema_version != ARTIFACT_PROVENANCE_SCHEMA_V1 {
            return Err(BaseArtifactError::MalformedProvenance);
        }
        if self.parent_hash_scheme == 0 {
            return Err(BaseArtifactError::MalformedProvenance);
        }
        if self.parent_hash_scheme != HashScheme::Blake3.code_u16() {
            return Err(BaseArtifactError::UnsupportedParentHashScheme(
                self.parent_hash_scheme,
            ));
        }
        let count = usize::from(self.parent_count);
        if count > ARTIFACT_PROVENANCE_MAX_PARENTS {
            return Err(BaseArtifactError::MalformedProvenance);
        }
        for unused in &self.parent_digests[count..] {
            if unused.iter().any(|&b| b != 0) {
                return Err(BaseArtifactError::MalformedProvenance);
            }
        }
        validate_ascii_member(
            &self.declared_license_spdx,
            ARTIFACT_PROVENANCE_MAX_SPDX_BYTES,
            enforce_portable_host_path,
        )?;
        validate_ascii_member(
            &self.producer_tag,
            ARTIFACT_PROVENANCE_MAX_PRODUCER_BYTES,
            enforce_portable_host_path,
        )?;
        Ok(())
    }

    /// Encodes `self` into its canonical deterministic `align(8)` little-endian wire layout.
    ///
    /// # Errors
    /// Propagates validation errors from [`Self::validate`].
    pub fn to_le_bytes(
        &self,
        enforce_portable_host_path: bool,
    ) -> Result<Vec<u8>, BaseArtifactError> {
        self.validate(enforce_portable_host_path)?;
        let spdx = self.declared_license_spdx.as_bytes();
        let prod = self.producer_tag.as_bytes();
        let raw_len = ARTIFACT_PROVENANCE_FIXED_HEADER_BYTES
            + ARTIFACT_PROVENANCE_BLAKE3_TABLE_BYTES
            + spdx.len()
            + prod.len();
        let padded_len = align_up_8(raw_len);
        if padded_len > ARTIFACT_PROVENANCE_MAX_BYTES {
            return Err(BaseArtifactError::MalformedProvenance);
        }

        let mut out = Vec::with_capacity(padded_len);
        out.extend_from_slice(&self.schema_version.to_le_bytes());
        out.extend_from_slice(&self.parent_hash_scheme.to_le_bytes());
        out.push(self.origin_kind.code());
        out.push(self.parent_count);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.domain_tag.to_le_bytes());
        out.extend_from_slice(&(spdx.len() as u16).to_le_bytes());
        out.extend_from_slice(&(prod.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for slot in &self.parent_digests {
            out.extend_from_slice(slot);
        }
        out.extend_from_slice(spdx);
        out.extend_from_slice(prod);
        out.resize(padded_len, 0);
        Ok(out)
    }

    /// Decodes and validates a canonical `align(8)` [`ArtifactProvenance`] wire slice.
    ///
    /// Unknown non-zero `parent_hash_scheme` values with valid bounded `align(8)` headers classify
    /// as `Lacuna::Exterior` ([`BaseArtifactError::UnsupportedParentHashScheme`]) strictly before
    /// active BLAKE3 parent-table length validation so future post-quantum digest schemes remain
    /// cleanly distinguishable from corruption.
    ///
    /// # Errors
    /// Returns [`BaseArtifactError::UnsupportedParentHashScheme`] (`Lacuna::Exterior`),
    /// [`BaseArtifactError::HostPathLeak`], or [`BaseArtifactError::MalformedProvenance`].
    pub fn from_le_bytes(
        bytes: &[u8],
        enforce_portable_host_path: bool,
    ) -> Result<Self, BaseArtifactError> {
        if bytes.len() < ARTIFACT_PROVENANCE_FIXED_HEADER_BYTES
            || bytes.len() > ARTIFACT_PROVENANCE_MAX_BYTES
            || !bytes.len().is_multiple_of(8)
        {
            return Err(BaseArtifactError::MalformedProvenance);
        }
        let schema_version = u16::from_le_bytes([bytes[0], bytes[1]]);
        let parent_hash_scheme = u16::from_le_bytes([bytes[2], bytes[3]]);
        let origin_kind = ArtifactOriginKind::from_code(bytes[4])
            .ok_or(BaseArtifactError::MalformedProvenance)?;
        let parent_count = bytes[5];
        let reserved = u16::from_le_bytes([bytes[6], bytes[7]]);
        let domain_tag = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let spdx_len = usize::from(u16::from_le_bytes([bytes[16], bytes[17]]));
        let prod_len = usize::from(u16::from_le_bytes([bytes[18], bytes[19]]));
        let reserved_lengths = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);

        if schema_version != ARTIFACT_PROVENANCE_SCHEMA_V1
            || parent_hash_scheme == 0
            || usize::from(parent_count) > ARTIFACT_PROVENANCE_MAX_PARENTS
            || reserved != 0
            || reserved_lengths != 0
            || spdx_len == 0
            || spdx_len > ARTIFACT_PROVENANCE_MAX_SPDX_BYTES
            || prod_len == 0
            || prod_len > ARTIFACT_PROVENANCE_MAX_PRODUCER_BYTES
        {
            return Err(BaseArtifactError::MalformedProvenance);
        }

        let min_needed = align_up_8(ARTIFACT_PROVENANCE_FIXED_HEADER_BYTES + spdx_len + prod_len);
        if bytes.len() < min_needed {
            return Err(BaseArtifactError::MalformedProvenance);
        }

        // Classify unknown non-zero future PQ or fork parent hash schemes as `Lacuna::Exterior`
        // strictly prior to enforcing the active 4 x 32 B BLAKE3 table size.
        if parent_hash_scheme != HashScheme::Blake3.code_u16() {
            return Err(BaseArtifactError::UnsupportedParentHashScheme(
                parent_hash_scheme,
            ));
        }

        let table_start = ARTIFACT_PROVENANCE_FIXED_HEADER_BYTES;
        let table_end = table_start + ARTIFACT_PROVENANCE_BLAKE3_TABLE_BYTES;
        let spdx_end = table_end + spdx_len;
        let prod_end = spdx_end + prod_len;
        let padded_end = align_up_8(prod_end);
        if bytes.len() != padded_end {
            return Err(BaseArtifactError::MalformedProvenance);
        }
        if bytes[prod_end..padded_end].iter().any(|&b| b != 0) {
            return Err(BaseArtifactError::MalformedProvenance);
        }

        let mut parent_digests = [[0u8; BLAKE3_DIGEST_BYTES]; ARTIFACT_PROVENANCE_MAX_PARENTS];
        for (idx, dst) in parent_digests.iter_mut().enumerate() {
            let off = table_start + idx * BLAKE3_DIGEST_BYTES;
            dst.copy_from_slice(&bytes[off..off + BLAKE3_DIGEST_BYTES]);
        }

        let spdx_str = std::str::from_utf8(&bytes[table_end..spdx_end])
            .map_err(|_| BaseArtifactError::MalformedProvenance)?;
        let prod_str = std::str::from_utf8(&bytes[spdx_end..prod_end])
            .map_err(|_| BaseArtifactError::MalformedProvenance)?;

        let prov = Self {
            schema_version,
            parent_hash_scheme,
            origin_kind,
            parent_count,
            domain_tag,
            declared_license_spdx: spdx_str.to_string(),
            producer_tag: prod_str.to_string(),
            parent_digests,
        };
        prov.validate(enforce_portable_host_path)?;
        Ok(prov)
    }
}

/// Caller-side trust classification assigned to a cryptographically verified signer key.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeyTrust {
    /// Signature mathematically verified under the supplied key, which is not pinned as a trusted
    /// root by caller policy.
    UnverifiedSigner,
    /// Signature mathematically verified under a key explicitly trusted by caller policy.
    TrustedByCallerPolicy,
}

/// Axis 1 of orthogonal artifact verification: exact cryptographic tamper-evidence state.
///
/// Establishes solely post-creation **Integrity** and never certifies the **Legal Truth** of
/// self-declared provenance metadata.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntegrityState {
    /// Container carried no `0xFF01`/`0xFF02` security sections (CRC32-framed self-declaration).
    UnsignedSelfDeclared,
    /// Container passed canonical `LMNK-V1-HASH` (`0xFF01`) cryptographic content-hash checking.
    ContentHashMatched,
    /// Container passed canonical `LMNK-V1-HASH` (`0xFF01`) and strict asymmetric signature
    /// (`0xFF02`) verification under a key identified by its domain-separated `key_fingerprint`.
    SignedByKey {
        /// Domain-separated `LMNK-V1-KEY-FP` BLAKE3 fingerprint of the verifying public key.
        key_fingerprint: [u8; BLAKE3_DIGEST_BYTES],
        /// Verified asymmetric signature scheme.
        scheme: SigScheme,
        /// Caller-supplied trust status of the verifying key.
        key_trust: KeyTrust,
    },
}

/// Axis 2 of orthogonal artifact verification: parent content-digest chain linkage state.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParentChainState {
    /// Provenance declares zero parents (`parent_count == 0`).
    NoParents,
    /// Provenance declares `1..=4` parent digests, and either no parent digest lookup set was
    /// provided or at least one declared parent digest was not matched against caller-verified
    /// parent artifacts.
    DeclaredUnresolved,
    /// Every declared parent digest (`1..=4`) matched a caller-supplied verified parent digest.
    AllParentsDigestMatched,
}

/// Structured rejection reason returned by an [`ArtifactAdmissionPolicy`] (`Copy`, zero `String`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdmissionRejectReason {
    /// Declared SPDX expression did not match the policy's positive allowlist.
    DisallowedLicense,
    /// Artifact lacked the minimum cryptographic integrity level required by caller policy.
    InsufficientIntegrity,
    /// Signer key was not classified as [`KeyTrust::TrustedByCallerPolicy`].
    UntrustedSigner,
    /// Declared parent digests were not fully resolved against verified parent artifacts.
    UnresolvedParentChain,
}

impl fmt::Display for AdmissionRejectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match *self {
            Self::DisallowedLicense => {
                "declared license SPDX is outside admission policy allowlist"
            }
            Self::InsufficientIntegrity => "artifact cryptographic integrity state is insufficient",
            Self::UntrustedSigner => "artifact signer key is not trusted by caller policy",
            Self::UnresolvedParentChain => "declared parent digest chain is unresolved",
        };
        f.write_str(msg)
    }
}

/// Binary admission verdict returned by [`ArtifactAdmissionPolicy::evaluate`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArtifactAdmissionDecision {
    /// Caller policy admits the verified artifact.
    Admit,
    /// Caller policy rejects the artifact for the structured reason.
    Reject(AdmissionRejectReason),
}

/// Read-only neutral facts handed to an [`ArtifactAdmissionPolicy`] after cryptographic container
/// verification completes.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactVerificationFacts<'a> {
    /// Enclosing container header `domain_tag`.
    pub domain_tag: u64,
    /// Authenticated `SECTION_KIND_PROVENANCE` payload.
    pub provenance: &'a ArtifactProvenance,
    /// Axis 1 cryptographic tamper-evidence state.
    pub integrity_state: IntegrityState,
    /// Axis 2 parent digest chain linkage state.
    pub parent_chain_state: ParentChainState,
    /// Underlying canonical `IntegrityReport`.
    pub integrity_report: IntegrityReport,
}

/// Caller-supplied admission policy trait strictly decoupled from core container verification.
///
/// The codec layer extracts and cryptographically authenticates neutral facts; policy
/// implementations decide whether those facts meet organizational, licensing, or operational
/// requirements.
pub trait ArtifactAdmissionPolicy {
    /// Evaluates verified artifact facts and returns [`ArtifactAdmissionDecision::Admit`] or
    /// [`ArtifactAdmissionDecision::Reject`].
    fn evaluate(&self, facts: &ArtifactVerificationFacts<'_>) -> ArtifactAdmissionDecision;
}

/// Official LiminiKa positive-only permissive admission policy.
///
/// Enforces [`OFFICIAL_PERMISSIVE_SPDX_ALLOWLIST`] (strict positive allowlist without including
/// restrictive blocklists), requires at least [`IntegrityState::ContentHashMatched`], and
/// optionally requires [`KeyTrust::TrustedByCallerPolicy`] and resolved parent chains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OfficialPermissivePolicy {
    /// When `true`, requires `IntegrityState::SignedByKey` with `KeyTrust::TrustedByCallerPolicy`.
    pub require_trusted_signer: bool,
    /// When `true`, rejects `ParentChainState::DeclaredUnresolved`.
    pub require_resolved_parents: bool,
}

impl Default for OfficialPermissivePolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl OfficialPermissivePolicy {
    /// Creates the default official permissive policy (permissive SPDX allowlist + content hash or
    /// signature).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            require_trusted_signer: false,
            require_resolved_parents: false,
        }
    }

    /// Creates a strict official permissive policy requiring a policy-trusted signature and
    /// resolved parent chain.
    #[must_use]
    pub const fn strict_trusted() -> Self {
        Self {
            require_trusted_signer: true,
            require_resolved_parents: true,
        }
    }

    /// Returns `true` iff `spdx` matches [`OFFICIAL_PERMISSIVE_SPDX_ALLOWLIST`].
    #[must_use]
    pub fn is_permissive_spdx(spdx: &str) -> bool {
        OFFICIAL_PERMISSIVE_SPDX_ALLOWLIST.contains(&spdx)
    }
}

impl ArtifactAdmissionPolicy for OfficialPermissivePolicy {
    fn evaluate(&self, facts: &ArtifactVerificationFacts<'_>) -> ArtifactAdmissionDecision {
        if !Self::is_permissive_spdx(&facts.provenance.declared_license_spdx) {
            return ArtifactAdmissionDecision::Reject(AdmissionRejectReason::DisallowedLicense);
        }
        match facts.integrity_state {
            IntegrityState::UnsignedSelfDeclared => {
                return ArtifactAdmissionDecision::Reject(
                    AdmissionRejectReason::InsufficientIntegrity,
                );
            }
            IntegrityState::ContentHashMatched => {
                if self.require_trusted_signer {
                    return ArtifactAdmissionDecision::Reject(
                        AdmissionRejectReason::InsufficientIntegrity,
                    );
                }
            }
            IntegrityState::SignedByKey { key_trust, .. } => {
                if self.require_trusted_signer && key_trust != KeyTrust::TrustedByCallerPolicy {
                    return ArtifactAdmissionDecision::Reject(
                        AdmissionRejectReason::UntrustedSigner,
                    );
                }
            }
        }
        if self.require_resolved_parents
            && facts.parent_chain_state == ParentChainState::DeclaredUnresolved
        {
            return ArtifactAdmissionDecision::Reject(AdmissionRejectReason::UnresolvedParentChain);
        }
        ArtifactAdmissionDecision::Admit
    }
}

/// Caller-defined policy that delegates license semantics entirely to the application while
/// optionally enforcing cryptographic integrity or parent-chain thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CallerDecidedPolicy {
    /// When `true`, rejects [`IntegrityState::UnsignedSelfDeclared`].
    pub require_content_hash: bool,
    /// When `true`, requires `IntegrityState::SignedByKey` with `KeyTrust::TrustedByCallerPolicy`.
    pub require_trusted_signer: bool,
    /// When `true`, rejects [`ParentChainState::DeclaredUnresolved`].
    pub require_resolved_parents: bool,
}

impl CallerDecidedPolicy {
    /// Creates an open caller-decided policy admitting any structurally valid artifact regardless
    /// of declared license string.
    #[must_use]
    pub const fn allow_all() -> Self {
        Self {
            require_content_hash: false,
            require_trusted_signer: false,
            require_resolved_parents: false,
        }
    }
}

impl ArtifactAdmissionPolicy for CallerDecidedPolicy {
    fn evaluate(&self, facts: &ArtifactVerificationFacts<'_>) -> ArtifactAdmissionDecision {
        match facts.integrity_state {
            IntegrityState::UnsignedSelfDeclared => {
                if self.require_content_hash || self.require_trusted_signer {
                    return ArtifactAdmissionDecision::Reject(
                        AdmissionRejectReason::InsufficientIntegrity,
                    );
                }
            }
            IntegrityState::ContentHashMatched => {
                if self.require_trusted_signer {
                    return ArtifactAdmissionDecision::Reject(
                        AdmissionRejectReason::InsufficientIntegrity,
                    );
                }
            }
            IntegrityState::SignedByKey { key_trust, .. } => {
                if self.require_trusted_signer && key_trust != KeyTrust::TrustedByCallerPolicy {
                    return ArtifactAdmissionDecision::Reject(
                        AdmissionRejectReason::UntrustedSigner,
                    );
                }
            }
        }
        if self.require_resolved_parents
            && facts.parent_chain_state == ParentChainState::DeclaredUnresolved
        {
            return ArtifactAdmissionDecision::Reject(AdmissionRejectReason::UnresolvedParentChain);
        }
        ArtifactAdmissionDecision::Admit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_liminal::Lacuna;

    #[test]
    fn truncated_unknown_scheme_classifies_as_undefined_not_exterior() {
        // 24 B header claiming scheme=2 with spdx_len=64, prod_len=64 has zero payload bytes
        // and MUST fail closed as Undefined (`MalformedProvenance`), never `Exterior`.
        let mut truncated = [0u8; ARTIFACT_PROVENANCE_FIXED_HEADER_BYTES];
        truncated[0..2].copy_from_slice(&ARTIFACT_PROVENANCE_SCHEMA_V1.to_le_bytes());
        truncated[2..4].copy_from_slice(&2u16.to_le_bytes());
        truncated[4] = ArtifactOriginKind::Derived.code();
        truncated[5] = 1;
        truncated[16..18].copy_from_slice(&64u16.to_le_bytes());
        truncated[18..20].copy_from_slice(&64u16.to_le_bytes());
        let err = ArtifactProvenance::from_le_bytes(&truncated, true).unwrap_err();
        assert_eq!(err, BaseArtifactError::MalformedProvenance);
        assert_eq!(err.lacuna(), Lacuna::Undefined);

        // Adequately sized `align(8)` unknown-scheme payload still classifies as `Exterior`.
        let mut full = vec![0u8; 256];
        full[..ARTIFACT_PROVENANCE_FIXED_HEADER_BYTES].copy_from_slice(&truncated);
        let pq_err = ArtifactProvenance::from_le_bytes(&full, true).unwrap_err();
        assert_eq!(pq_err, BaseArtifactError::UnsupportedParentHashScheme(2));
        assert_eq!(pq_err.lacuna(), Lacuna::Exterior);
    }
}
