// name: substrate/interpretation/codec/src/trace_codec.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` deterministic Level-1 `Trace` binary codec (`0 unsafe`, `0 float`, `0 std::fs`,
//! `0` external deps, WASM-compatible):
//! - Naturally 8-byte-aligned `64 B` [`ShadowTraceRecord`] (zero implicit padding, strict
//!   `diverged_parent_slot` discriminator preventing `SpaceId(0)` ambiguity).
//! - Layer-local `LMNK` (`CONTAINER_PROFILE_TRACE = 3`, `domain_tag == 0`, BLAKE3
//!   `0xFF01`) Level-1 skeleton trace & ingress codec (`0x0400` / `0x0401` / `0x0402` / optional
//!   `0x0403`).
//!
//! Level-2 independent-magic `LMSR` AEAD replay snapshots live in [`crate::replay_codec`] and
//! width-4 public shadow ingress (`0x0403`) lives in [`crate::trace_shadow_codec`]; both are
//! re-exported here for backwards-compatible module paths.

use core::mem::{align_of, offset_of, size_of};
use std::fmt;

use liminika_core::{
    CONTAINER_DOMAIN_TAG_CORE, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_SNAPSHOT,
    CONTAINER_PROFILE_TRACE, SECTION_KIND_CONTENT_HASH, SECTION_KIND_SIGNATURE, SectionInput,
};
use liminika_liminal::{BoundaryFacet, LACUNA_CODE_UNDEFINED, ShadowStatus, Unclassified};

use crate::blueprint::RootDomain;
use crate::framing::{CoreCryptoError, DigestPort, SigScheme, SignatureVerifierPort};
use crate::integrity_codec::{
    IntegrityError, IntegrityPolicy, parse_and_verify_container_with_port,
    seal_container_sections_with_port,
};
use crate::ports::{CryptoError, SigningKeyPort, StorageError};

pub use crate::replay_codec::*;
pub use crate::trace_shadow_codec::*;

/// Layer-local `Trace` section ID `0x0400`: `64 B` canonical LE `TraceHeader`.
pub const SECTION_TRACE_HEADER: u16 = 0x0400;
/// Layer-local `Trace` section ID `0x0401`: packed `N * 64 B` [`ShadowTraceRecord`] array.
pub const SECTION_TRACE_RECORDS: u16 = 0x0401;
/// Layer-local `Trace` section ID `0x0402`: packed `M * 32 B` [`IngressSkeletonEntry`] array.
pub const SECTION_TRACE_INGRESS_SKELETON: u16 = 0x0402;
/// Layer-local `Trace` section ID `0x0404`: `48 B` `align(8)` [`TraceSegmentChainMeta`] hash-chain
/// descriptor (covered by `0xFF01`/`0xFF02`, strictly ascending after `0x0403`).
pub const SECTION_TRACE_SEGMENT_CHAIN: u16 = 0x0404;
/// Layer-local `Trace` section ID `0x0405`: optional `K * 48 B` `align(8)`
/// [`TraceRetainedRefEntry`] array recording public cold retained nodes traversed during this
/// segment (omitted when empty; strictly ascending after `0x0404`, covered by `0xFF01`/`0xFF02`).
pub const SECTION_TRACE_RETAINED_REFS: u16 = 0x0405;

/// Exact wire byte size of [`ShadowTraceRecord`] (`64 B`, naturally 8-byte aligned).
pub const SHADOW_TRACE_RECORD_BYTES: usize = 64;
/// Exact wire byte size of naturally 8-byte-aligned Level-1 `TraceHeader` (`64 B`).
pub const TRACE_HEADER_BYTES: usize = 64;
/// Exact wire byte size of [`IngressSkeletonEntry`] (`32 B`).
pub const INGRESS_SKELETON_ENTRY_BYTES: usize = 32;
/// Exact wire byte size of naturally 8-byte-aligned [`TraceSegmentChainMeta`] (`48 B`).
pub const TRACE_SEGMENT_CHAIN_BYTES: usize = 48;
/// Exact wire byte size of naturally 8-byte-aligned [`TraceRetainedRefEntry`] (`48 B`).
pub const TRACE_RETAINED_REF_ENTRY_BYTES: usize = 48;
/// Sentinel slot value indicating no branch or no diverged parent (`0xFF`).
pub const TRACE_NO_SLOT: u8 = 0xFF;

/// Current Level-1 `TraceHeader` schema version (`1`).
pub const TRACE_HEADER_SCHEMA_V1: u16 = 1;
/// `TraceHeader` header flag bit `0` (`@40`): public ingress ring wrapped around (`dropped_count > 0`),
/// indicating retained ingress entries no longer cover step `0` from genesis.
pub const TRACE_HEADER_FLAG_INGRESS_WRAPPED: u8 = 1 << 0;
/// `TraceHeader` header flag bit `1` (`@40`): public `0x0405` retained-reference ring saturated
/// (`> 1,024` refs in one segment), signaling fail-closed truncation during replay verification.
pub const TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED: u8 = 1 << 1;
/// Bitmask of all defined `TraceHeader` `@40` flags (`0x03`).
pub const TRACE_HEADER_KNOWN_FLAGS: u8 =
    TRACE_HEADER_FLAG_INGRESS_WRAPPED | TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED;
/// Hard ceiling on records carried in one Level-1 trace bundle (`4,096`).
pub const MAX_LEVEL1_TRACE_RECORDS: usize = 4_096;
/// Hard ceiling on ingress skeleton entries carried in one Level-1 trace bundle (`4,096`).
pub const MAX_LEVEL1_INGRESS_ENTRIES: usize = 4_096;
/// Hard ceiling on `0x0405` retained references carried in one Level-1 trace segment (`1,024`).
pub const MAX_LEVEL1_RETAINED_REFS: usize = 1_024;

/// `ShadowTraceRecord::trace_flags` bit `0`: egress request was blocked fail-closed.
pub const TRACE_FLAG_EGRESS_BLOCKED: u8 = 1 << 0;
/// `ShadowTraceRecord::trace_flags` bit `1`: space entered or hit `Suspended(FaultIsolated)`.
pub const TRACE_FLAG_FAULT_ISOLATED: u8 = 1 << 1;
/// `ShadowTraceRecord::trace_flags` bit `2`: required guard parent unavailable (`RequiredParentUnavailable`).
pub const TRACE_FLAG_REQUIRED_PARENT_UNAVAILABLE: u8 = 1 << 2;
/// `ShadowTraceRecord::trace_flags` bit `3`: residency release or persistent release event.
pub const TRACE_FLAG_RESIDENCY_RELEASE: u8 = 1 << 3;
/// `ShadowTraceRecord::trace_flags` bit `4`: hop-budget or search cutoff triggered.
pub const TRACE_FLAG_CUTOFF: u8 = 1 << 4;
/// Bitmask of all defined `TRACE_FLAG_*` bits (`0x1F`).
pub const TRACE_KNOWN_FLAGS: u8 = TRACE_FLAG_EGRESS_BLOCKED
    | TRACE_FLAG_FAULT_ISOLATED
    | TRACE_FLAG_REQUIRED_PARENT_UNAVAILABLE
    | TRACE_FLAG_RESIDENCY_RELEASE
    | TRACE_FLAG_CUTOFF;

/// Structured fail-closed error returned by `Trace` and Level-1/Level-2 replay codecs (`Copy`,
/// zero `String` payloads, audited under `EA-04-1`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceCodecError {
    /// A `ShadowTraceRecord` or `IngressSkeletonEntry` violated wire or discriminator invariants.
    MalformedRecord,
    /// Outer Level-1 `LMNK` container violated `CONTAINER_PROFILE_TRACE`, flag, timestamp, or
    /// section framing invariants.
    InvalidContainer,
    /// Level-1 cryptographic BLAKE3 integrity verification failed.
    Integrity(IntegrityError),
    /// Underlying AEAD or CSPRNG port error.
    Crypto(CryptoError),
    /// Backing [`crate::ports::LocalBlobStore`] path guard, limit, or I/O failure.
    Storage(StorageError),
    /// Level-2 `LMSR` outer seal failed magic, size, bucket alignment, or reserved-byte checks.
    MalformedFrame,
    /// Level-2 `LMSR` format version is unsupported.
    UnsupportedFormatVersion(u16),
    /// Level-2 `LMSR` seal scheme is unsupported (`Lacuna::Exterior` future PQ or fork band).
    UnsupportedSealScheme(u16),
    /// Level-2 `LMSR` seal scheme fell below the caller's `min_seal_scheme` floor.
    SealSchemeDowngrade {
        /// Minimum acceptable scheme identifier configured by caller policy.
        min_required: u16,
        /// Lower scheme identifier observed on the wire.
        found: u16,
    },
    /// External key-wrap provider was temporarily unavailable (`Lacuna::Unobserved`).
    KeyProviderUnavailable,
    /// Level-2 DEK unwrap failed under the supplied [`crate::key_wrap::DekWrapPort`].
    KeyUnwrapFailed,
    /// Level-2 payload AEAD authentication or zero-padding verification failed.
    AuthenticationFailed,
    /// Record, ingress, or Level-2 snapshot byte ceiling was exceeded.
    LimitExceeded,
    /// Requested Level-2 replay blob was not present in [`crate::ports::LocalBlobStore`].
    MissingBlob,
    /// Level-2 snapshot `public_base_crc32` or `level1_blake3` did not match caller expectations.
    BindingMismatch,
}

impl fmt::Display for TraceCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MalformedRecord => f.write_str("malformed shadow trace or ingress record"),
            Self::InvalidContainer => {
                f.write_str("invalid LMNK trace container framing or profile")
            }
            Self::Integrity(e) => write!(f, "trace container integrity error: {e}"),
            Self::Crypto(e) => write!(f, "trace codec crypto error: {e}"),
            Self::Storage(e) => write!(f, "trace blob storage error: {e}"),
            Self::MalformedFrame => f.write_str("malformed LMSR replay snapshot frame"),
            Self::UnsupportedFormatVersion(v) => {
                write!(f, "unsupported LMSR format version {v}")
            }
            Self::UnsupportedSealScheme(s) => write!(f, "unsupported LMSR seal scheme {s}"),
            Self::SealSchemeDowngrade {
                min_required,
                found,
            } => write!(
                f,
                "LMSR seal scheme downgrade rejected: found {found} < min {min_required}"
            ),
            Self::KeyProviderUnavailable => {
                f.write_str("LMSR key-wrap provider temporarily unavailable")
            }
            Self::KeyUnwrapFailed => f.write_str("LMSR DEK unwrap failed"),
            Self::AuthenticationFailed => f.write_str("LMSR payload authentication failed"),
            Self::LimitExceeded => f.write_str("trace or replay payload ceiling exceeded"),
            Self::MissingBlob => f.write_str("requested Level-2 replay blob does not exist"),
            Self::BindingMismatch => {
                f.write_str("Level-2 replay snapshot binding did not match Level-1 trace")
            }
        }
    }
}

impl std::error::Error for TraceCodecError {}

impl From<IntegrityError> for TraceCodecError {
    fn from(e: IntegrityError) -> Self {
        Self::Integrity(e)
    }
}

impl From<CryptoError> for TraceCodecError {
    fn from(e: CryptoError) -> Self {
        Self::Crypto(e)
    }
}

impl From<StorageError> for TraceCodecError {
    fn from(e: StorageError) -> Self {
        Self::Storage(e)
    }
}

/// Trace storage priority channel (`Routine` bounded ring vs `Critical` pinned non-dropping).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TraceChannel {
    /// Bounded coalescing ring for routine evaluated/disabled diagnostic events (`0`).
    Routine = 0,
    /// Pinned non-dropping channel for faults, vetoes, provenance violations, and cutoffs (`1`).
    Critical = 1,
}

impl TraceChannel {
    /// Wire byte code (`0` or `1`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parses a wire channel byte fail-closed (`0..=1`).
    #[inline(always)]
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Routine),
            1 => Some(Self::Critical),
            _ => None,
        }
    }
}

/// Wire discriminant mirroring `ProvenancePin4` verification outcomes inside `ShadowTraceRecord`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TraceProvenanceStatus {
    /// All pinned parent provenance checks passed (`0`).
    Valid = 0,
    /// A pinned parent epoch drifted (`Disabled`, `1`).
    Disabled = 1,
    /// A `Protected` parent was invalidated or faulted (`2`).
    ProtectedViolation = 2,
    /// Structural `public_base_crc32` drifted (`3`).
    BaseDrift = 3,
}

impl TraceProvenanceStatus {
    /// Wire byte code (`0..=3`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parses a wire provenance status byte fail-closed (`0..=3`).
    #[inline(always)]
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Valid),
            1 => Some(Self::Disabled),
            2 => Some(Self::ProtectedViolation),
            3 => Some(Self::BaseDrift),
            _ => None,
        }
    }
}

/// Naturally 8-byte-aligned `64 B` canonical shadow-trace record (`Copy`, zero implicit padding,
/// deterministic little-endian wire layout).
///
/// `diverged_parent_slot` (`0..=3` or `0xFF`) is the sole authoritative discriminator for whether
/// `diverged_parent_id` carries a parent space identifier, preventing any collision with
/// `SpaceId(0)`.
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShadowTraceRecord {
    /// Monotonic step sequence index (`@0..8`).
    pub step_index: u64,
    /// Target space identifier (`@8..12`).
    pub space_id: u32,
    /// Target space local epoch at emission (`@12..16`).
    pub space_epoch: u32,
    /// Elapsed parent/macro epoch delta (`@16..20`).
    pub epoch_delta: u32,
    /// Integer cost of the selected branch (`0` when unselected, `@20..24`).
    pub selected_cost: u32,
    /// Opaque Pathless branch tag (`0` when unselected, `@24..28`).
    pub selected_branch_tag: u32,
    /// Diverged parent `SpaceId::0` (`0` mandatory whenever `diverged_parent_slot == 0xFF`, `@28..32`).
    pub diverged_parent_id: u32,
    /// Root domain code (`0=State, 1=Contact, 2=Trace, 3=Verify`, `@32`).
    pub domain: u8,
    /// DAG topological layer depth (`@33`).
    pub layer_depth: u8,
    /// Channel discriminant (`0=Routine, 1=Critical`, `@34`).
    pub channel: u8,
    /// `Lv.0` `ShadowStatus` wire code (`0..=3`, `@35`).
    pub shadow_status: u8,
    /// `Lv.0` `Lacuna` outcome code (`0..=3`, `@36`).
    pub outcome_lacuna: u8,
    /// Winning branch slot (`0..=3` or `0xFF`, `@37`).
    pub selected_slot: u8,
    /// Lower 4-bit mask of rejected/vetoed/masked branch slots (`0..=0x0F`, `@38`).
    pub why_rejected_mask: u8,
    /// `TraceProvenanceStatus` code (`0..=3`, `@39`).
    pub provenance_status: u8,
    /// Diverged parent slot index (`0..=3` or `0xFF` for none; prevents `SpaceId(0)` collision, `@40`).
    pub diverged_parent_slot: u8,
    /// Bitwise OR of `TRACE_FLAG_*` bits (`0..=0x1F`, `@41`).
    pub trace_flags: u8,
    /// Prefix-ordered primary [`BoundaryFacet`] wire byte (`0x00` = unassigned, `@42`).
    pub primary_facet: u8,
    /// 4-bit root-facet presence bitmask (`0x00..=0x0F`, bits `4..8` zero, `@43`).
    pub facet_mask: u8,
    /// Explicit zero-filled forward-extension reserve (`[0; 20]`, `@44..64`).
    pub reserved: [u8; 20],
}

const _: () = {
    assert!(size_of::<ShadowTraceRecord>() == SHADOW_TRACE_RECORD_BYTES);
    assert!(align_of::<ShadowTraceRecord>() == 8);
    assert!(offset_of!(ShadowTraceRecord, step_index) == 0);
    assert!(offset_of!(ShadowTraceRecord, space_id) == 8);
    assert!(offset_of!(ShadowTraceRecord, space_epoch) == 12);
    assert!(offset_of!(ShadowTraceRecord, epoch_delta) == 16);
    assert!(offset_of!(ShadowTraceRecord, selected_cost) == 20);
    assert!(offset_of!(ShadowTraceRecord, selected_branch_tag) == 24);
    assert!(offset_of!(ShadowTraceRecord, diverged_parent_id) == 28);
    assert!(offset_of!(ShadowTraceRecord, domain) == 32);
    assert!(offset_of!(ShadowTraceRecord, layer_depth) == 33);
    assert!(offset_of!(ShadowTraceRecord, channel) == 34);
    assert!(offset_of!(ShadowTraceRecord, shadow_status) == 35);
    assert!(offset_of!(ShadowTraceRecord, outcome_lacuna) == 36);
    assert!(offset_of!(ShadowTraceRecord, selected_slot) == 37);
    assert!(offset_of!(ShadowTraceRecord, why_rejected_mask) == 38);
    assert!(offset_of!(ShadowTraceRecord, provenance_status) == 39);
    assert!(offset_of!(ShadowTraceRecord, diverged_parent_slot) == 40);
    assert!(offset_of!(ShadowTraceRecord, trace_flags) == 41);
    assert!(offset_of!(ShadowTraceRecord, primary_facet) == 42);
    assert!(offset_of!(ShadowTraceRecord, facet_mask) == 43);
    assert!(offset_of!(ShadowTraceRecord, reserved) == 44);
};

/// Converts a wire byte (`0..=3`) into `Lv.0` [`ShadowStatus`] fail-closed.
#[inline(always)]
#[must_use]
pub const fn shadow_status_from_code(code: u8) -> Option<ShadowStatus> {
    match code {
        0 => Some(ShadowStatus::Skip),
        1 => Some(ShadowStatus::Nominal),
        2 => Some(ShadowStatus::Evaluated),
        3 => Some(ShadowStatus::Undefined),
        _ => None,
    }
}

/// Converts a wire byte (`0..=3`) into [`RootDomain`] fail-closed.
#[inline(always)]
#[must_use]
pub const fn root_domain_from_code(code: u8) -> Option<RootDomain> {
    match code {
        0 => Some(RootDomain::State),
        1 => Some(RootDomain::Contact),
        2 => Some(RootDomain::Trace),
        3 => Some(RootDomain::Verify),
        _ => None,
    }
}

/// Fail-closed [`SignatureVerifierPort`] rejecting every key and signature (used by hash-only
/// Level-1 trace decode convenience helpers).
pub struct RejectAllSignatureVerifier;

impl SignatureVerifierPort for RejectAllSignatureVerifier {
    fn validate_public_key(
        &self,
        _scheme: SigScheme,
        _pubkey: &[u8],
    ) -> Result<(), CoreCryptoError> {
        Err(CoreCryptoError::InvalidKey)
    }

    fn verify_strict(
        &self,
        _scheme: SigScheme,
        _pubkey: &[u8],
        _message: &[u8],
        _signature: &[u8],
    ) -> Result<(), CoreCryptoError> {
        Err(CoreCryptoError::SignatureVerificationFailed)
    }
}

impl ShadowTraceRecord {
    /// Returns an all-zero empty placeholder record (valid after setting sentinel slots to `0xFF`).
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            step_index: 0,
            space_id: 0,
            space_epoch: 0,
            epoch_delta: 0,
            selected_cost: 0,
            selected_branch_tag: 0,
            diverged_parent_id: 0,
            domain: 0,
            layer_depth: 0,
            channel: 0,
            shadow_status: 0,
            outcome_lacuna: 0,
            selected_slot: TRACE_NO_SLOT,
            why_rejected_mask: 0,
            provenance_status: 0,
            diverged_parent_slot: TRACE_NO_SLOT,
            trace_flags: 0,
            primary_facet: BoundaryFacet::NONE.raw(),
            facet_mask: 0,
            reserved: [0u8; 20],
        }
    }

    /// Stamps `primary_facet` and `facet_mask` (guaranteeing `primary.root_bit()` is set in
    /// `facet_mask` whenever `!primary.is_none()`).
    #[inline(always)]
    pub const fn set_boundary_facet(&mut self, primary: BoundaryFacet, extra_mask: u8) {
        if primary.is_none() {
            self.primary_facet = 0;
            self.facet_mask = 0;
        } else {
            self.primary_facet = primary.raw();
            self.facet_mask = (extra_mask & 0x0F) | primary.root_bit();
        }
    }

    /// Validates all wire, enum, reserved, [`BoundaryFacet`] pair, and `diverged_parent_slot`
    /// discriminator invariants.
    ///
    /// # Errors
    /// Returns [`TraceCodecError::MalformedRecord`] if any invariant is violated.
    pub fn validate(&self) -> Result<(), TraceCodecError> {
        if root_domain_from_code(self.domain).is_none()
            || TraceChannel::from_code(self.channel).is_none()
            || shadow_status_from_code(self.shadow_status).is_none()
            || self.outcome_lacuna > LACUNA_CODE_UNDEFINED
            || (self.selected_slot > 3 && self.selected_slot != TRACE_NO_SLOT)
            || (self.why_rejected_mask & !0x0F) != 0
            || TraceProvenanceStatus::from_code(self.provenance_status).is_none()
            || (self.diverged_parent_slot > 3 && self.diverged_parent_slot != TRACE_NO_SLOT)
            || (self.trace_flags & !TRACE_KNOWN_FLAGS) != 0
            || BoundaryFacet::validate_pair(self.primary_facet, self.facet_mask).is_none()
            || self.reserved != [0u8; 20]
        {
            return Err(TraceCodecError::MalformedRecord);
        }
        // Strict `SpaceId(0)` collision prevention:
        // - `diverged_parent_slot == 0xFF` mandates `diverged_parent_id == 0`.
        // - `diverged_parent_slot <= 3` mandates `provenance_status != Valid`.
        if self.diverged_parent_slot == TRACE_NO_SLOT && self.diverged_parent_id != 0 {
            return Err(TraceCodecError::MalformedRecord);
        }
        if self.diverged_parent_slot <= 3
            && self.provenance_status == TraceProvenanceStatus::Valid.code()
        {
            return Err(TraceCodecError::MalformedRecord);
        }
        Ok(())
    }

    /// Serializes this validated record into its exact `64 B` canonical little-endian layout.
    ///
    /// # Errors
    /// Returns [`TraceCodecError::MalformedRecord`] when validation fails.
    pub fn to_le_bytes(&self) -> Result<[u8; SHADOW_TRACE_RECORD_BYTES], TraceCodecError> {
        self.validate()?;
        let mut out = [0u8; SHADOW_TRACE_RECORD_BYTES];
        out[0..8].copy_from_slice(&self.step_index.to_le_bytes());
        out[8..12].copy_from_slice(&self.space_id.to_le_bytes());
        out[12..16].copy_from_slice(&self.space_epoch.to_le_bytes());
        out[16..20].copy_from_slice(&self.epoch_delta.to_le_bytes());
        out[20..24].copy_from_slice(&self.selected_cost.to_le_bytes());
        out[24..28].copy_from_slice(&self.selected_branch_tag.to_le_bytes());
        out[28..32].copy_from_slice(&self.diverged_parent_id.to_le_bytes());
        out[32] = self.domain;
        out[33] = self.layer_depth;
        out[34] = self.channel;
        out[35] = self.shadow_status;
        out[36] = self.outcome_lacuna;
        out[37] = self.selected_slot;
        out[38] = self.why_rejected_mask;
        out[39] = self.provenance_status;
        out[40] = self.diverged_parent_slot;
        out[41] = self.trace_flags;
        out[42] = self.primary_facet;
        out[43] = self.facet_mask;
        out[44..64].copy_from_slice(&self.reserved);
        Ok(out)
    }

    /// Parses and fail-closed validates a `64 B` little-endian [`ShadowTraceRecord`].
    ///
    /// # Errors
    /// Returns [`TraceCodecError::MalformedRecord`] on short slice or invalid member combination.
    pub fn from_le_bytes(raw: &[u8]) -> Result<Self, TraceCodecError> {
        if raw.len() != SHADOW_TRACE_RECORD_BYTES {
            return Err(TraceCodecError::MalformedRecord);
        }
        let mut reserved = [0u8; 20];
        reserved.copy_from_slice(&raw[44..64]);
        let rec = Self {
            step_index: u64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]),
            space_id: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            space_epoch: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
            epoch_delta: u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
            selected_cost: u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]),
            selected_branch_tag: u32::from_le_bytes([raw[24], raw[25], raw[26], raw[27]]),
            diverged_parent_id: u32::from_le_bytes([raw[28], raw[29], raw[30], raw[31]]),
            domain: raw[32],
            layer_depth: raw[33],
            channel: raw[34],
            shadow_status: raw[35],
            outcome_lacuna: raw[36],
            selected_slot: raw[37],
            why_rejected_mask: raw[38],
            provenance_status: raw[39],
            diverged_parent_slot: raw[40],
            trace_flags: raw[41],
            primary_facet: raw[42],
            facet_mask: raw[43],
            reserved,
        };
        rec.validate()?;
        Ok(rec)
    }
}

/// Strongly typed wire discriminant for [`IngressSkeletonEntry::event_kind`] (`0..=6`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IngressEventKind {
    /// Nominal public step (`0`).
    PublicNominal = 0,
    /// Elevated-tension public step (`1`).
    PublicTension = 1,
    /// Public egress request (`2`).
    PublicEgress = 2,
    /// Confined local-only step (`3`).
    LocalConfined = 3,
    /// Adversarial secret-plus-egress probe (`4`).
    SecretEgressProbe = 4,
    /// Bounded local-only ephemeral overlay probe (`5`).
    LocalOverlayProbe = 5,
    /// Width-4 public `step_shadow_public` turn paired 1:1 with `0x0403` (`6`).
    PublicShadow = 6,
}

impl IngressEventKind {
    /// Returns the canonical wire byte code (`0..=6`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parses a wire byte code (`0..=6`) fail-closed.
    #[inline(always)]
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::PublicNominal),
            1 => Some(Self::PublicTension),
            2 => Some(Self::PublicEgress),
            3 => Some(Self::LocalConfined),
            4 => Some(Self::SecretEgressProbe),
            5 => Some(Self::LocalOverlayProbe),
            6 => Some(Self::PublicShadow),
            _ => None,
        }
    }
}

/// Deterministic `32 B` Level-1 ingress skeleton entry (contains zero secret payloads or host
/// paths; replays public control pulses offline).
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IngressSkeletonEntry {
    /// Zero-based step sequence index (`@0..8`).
    pub step_index: u64,
    /// Deterministic synthetic wall-clock seconds (`@8..16`).
    pub now_unix_sec: u64,
    /// Target space identifier (`@16..20`).
    pub space_id: u32,
    /// Query 4x8-bit locality signature (`@20..24`).
    pub query_sig: u32,
    /// Typed ingress event kind (`0..=6`, `@24`).
    pub event_kind: IngressEventKind,
    /// Conflict intensity in Q0.7 (`0..=127`, `@25`).
    pub conflict_q7: u8,
    /// Recursive hop budget (`0..=16`, `@26`).
    pub hop_budget: u8,
    /// Reserved flags byte (`0`, `@27`).
    pub flags: u8,
    /// Reserved alignment padding (`0`, `@28..32`).
    pub reserved_u32: u32,
}

const _: () = {
    assert!(size_of::<IngressSkeletonEntry>() == INGRESS_SKELETON_ENTRY_BYTES);
    assert!(align_of::<IngressSkeletonEntry>() == 8);
};

impl IngressSkeletonEntry {
    /// Returns a canonical zero-baseline [`IngressSkeletonEntry`] (`hop_budget = 1`, `validate()`
    /// valid) suitable for fixed-capacity ring pre-allocation and deterministic zero-scrubbing.
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            step_index: 0,
            now_unix_sec: 0,
            space_id: 0,
            query_sig: 0,
            event_kind: IngressEventKind::PublicNominal,
            conflict_q7: 0,
            hop_budget: 1,
            flags: 0,
            reserved_u32: 0,
        }
    }

    /// Validates all wire invariants fail-closed.
    ///
    /// # Errors
    /// Returns [`TraceCodecError::MalformedRecord`] on out-of-range members or non-zero reserve.
    pub const fn validate(&self) -> Result<(), TraceCodecError> {
        if self.conflict_q7 > 127
            || self.hop_budget > 16
            || self.flags != 0
            || self.reserved_u32 != 0
        {
            return Err(TraceCodecError::MalformedRecord);
        }
        Ok(())
    }

    /// Serializes into canonical `32 B` little-endian bytes.
    ///
    /// # Errors
    /// Returns [`TraceCodecError::MalformedRecord`] when validation fails.
    pub fn to_le_bytes(&self) -> Result<[u8; INGRESS_SKELETON_ENTRY_BYTES], TraceCodecError> {
        self.validate()?;
        let mut out = [0u8; INGRESS_SKELETON_ENTRY_BYTES];
        out[0..8].copy_from_slice(&self.step_index.to_le_bytes());
        out[8..16].copy_from_slice(&self.now_unix_sec.to_le_bytes());
        out[16..20].copy_from_slice(&self.space_id.to_le_bytes());
        out[20..24].copy_from_slice(&self.query_sig.to_le_bytes());
        out[24] = self.event_kind.code();
        out[25] = self.conflict_q7;
        out[26] = self.hop_budget;
        out[27] = self.flags;
        out[28..32].copy_from_slice(&self.reserved_u32.to_le_bytes());
        Ok(out)
    }

    /// Parses and validates `32 B` little-endian bytes.
    ///
    /// # Errors
    /// Returns [`TraceCodecError::MalformedRecord`] on short slice or invalid member values.
    pub fn from_le_bytes(raw: &[u8]) -> Result<Self, TraceCodecError> {
        if raw.len() != INGRESS_SKELETON_ENTRY_BYTES {
            return Err(TraceCodecError::MalformedRecord);
        }
        let event_kind =
            IngressEventKind::from_code(raw[24]).ok_or(TraceCodecError::MalformedRecord)?;
        let entry = Self {
            step_index: u64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]),
            now_unix_sec: u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
            space_id: u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
            query_sig: u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]),
            event_kind,
            conflict_q7: raw[25],
            hop_budget: raw[26],
            flags: raw[27],
            reserved_u32: u32::from_le_bytes([raw[28], raw[29], raw[30], raw[31]]),
        };
        entry.validate()?;
        Ok(entry)
    }
}

/// Public Level-1 deterministic trace and ingress skeleton bundle carried inside an `LMNK`
/// (`CONTAINER_PROFILE_TRACE = 3`) container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Level1TraceBundle {
    /// Structural `public_base_crc32` of the traced topology.
    pub public_base_crc32: u32,
    /// Cumulative `CriticalChannel` overflow counter (`0` when unsaturated).
    pub critical_overflow_count: u64,
    /// Cumulative `RoutineChannel` coalescing/overwrite counter.
    pub routine_coalesced_count: u64,
    /// Emitted public-zone `64 B` [`ShadowTraceRecord`] sequence.
    pub records: Vec<ShadowTraceRecord>,
    /// Deterministic Level-1 public ingress skeleton sequence.
    pub ingress: Vec<IngressSkeletonEntry>,
}

/// Naturally 8-byte-aligned `48 B` hash-chain metadata section (`SECTION_TRACE_SEGMENT_CHAIN =
/// 0x0404`, `< 0xFF00`) linking consecutive 256-slot Level-1 replay segments without altering the
/// canonical `64 B` `TraceHeader` (`0x0400`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceSegmentChainMeta {
    /// Zero-based sequential segment number (`0, 1, 2, ...`).
    pub segment_index: u32,
    /// Global public ingress `step_index` of the first entry in this segment.
    pub start_step_index: u64,
    /// Canonical `0xFF01` BLAKE3 digest of the immediately preceding segment (`[0; 32]` mandatory
    /// when `segment_index == 0`).
    pub prev_segment_blake3: [u8; 32],
}

impl TraceSegmentChainMeta {
    /// Encodes `self` into `48 B` canonical little-endian wire layout (`align(8)`).
    ///
    /// # Errors
    /// Returns [`TraceCodecError::InvalidContainer`] if `segment_index == 0` has a non-zero
    /// `prev_segment_blake3`.
    pub fn to_le_bytes(&self) -> Result<[u8; TRACE_SEGMENT_CHAIN_BYTES], TraceCodecError> {
        if self.segment_index == 0 && self.prev_segment_blake3 != [0u8; 32] {
            return Err(TraceCodecError::InvalidContainer);
        }
        let mut out = [0u8; TRACE_SEGMENT_CHAIN_BYTES];
        out[0..2].copy_from_slice(&TRACE_SEGMENT_CHAIN_SCHEMA_V1.to_le_bytes());
        out[2..4].copy_from_slice(&0u16.to_le_bytes());
        out[4..8].copy_from_slice(&self.segment_index.to_le_bytes());
        out[8..16].copy_from_slice(&self.start_step_index.to_le_bytes());
        out[16..48].copy_from_slice(&self.prev_segment_blake3);
        Ok(out)
    }

    /// Decodes and validates `48 B` canonical little-endian [`TraceSegmentChainMeta`] bytes.
    ///
    /// # Errors
    /// Returns [`TraceCodecError::InvalidContainer`] on bad length, schema mismatch, non-zero
    /// reserved bytes, or non-zero `prev_segment_blake3` at `segment_index == 0`.
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, TraceCodecError> {
        if bytes.len() != TRACE_SEGMENT_CHAIN_BYTES {
            return Err(TraceCodecError::InvalidContainer);
        }
        let schema = u16::from_le_bytes([bytes[0], bytes[1]]);
        let reserved = u16::from_le_bytes([bytes[2], bytes[3]]);
        if schema != TRACE_SEGMENT_CHAIN_SCHEMA_V1 || reserved != 0 {
            return Err(TraceCodecError::InvalidContainer);
        }
        let segment_index = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let start_step_index = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let mut prev_segment_blake3 = [0u8; 32];
        prev_segment_blake3.copy_from_slice(&bytes[16..48]);
        if segment_index == 0 && prev_segment_blake3 != [0u8; 32] {
            return Err(TraceCodecError::InvalidContainer);
        }
        Ok(Self {
            segment_index,
            start_step_index,
            prev_segment_blake3,
        })
    }
}

/// Current [`TraceSegmentChainMeta`] binary schema version (`1`).
pub const TRACE_SEGMENT_CHAIN_SCHEMA_V1: u16 = 1;

/// Naturally 8-byte-aligned `48 B` public retained-node reference entry
/// (`SECTION_TRACE_RETAINED_REFS = 0x0405`, zero raw bytes, zero confined entries) binding a
/// Level-1 trace step to an immutable cold `.lmnkb` retained node digest.
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TraceRetainedRefEntry {
    /// Global public step index at which this retained node was traversed (`@0..8`).
    pub step_index: u64,
    /// Caller domain discriminator of the referenced `.lmnkb` node (`@8..16`).
    pub domain_tag: u64,
    /// Non-zero canonical `32 B` BLAKE3 digest of the referenced `.lmnkb` node (`@16..48`).
    pub node_blake3: [u8; 32],
}

const _: () = {
    assert!(size_of::<TraceRetainedRefEntry>() == TRACE_RETAINED_REF_ENTRY_BYTES);
    assert!(align_of::<TraceRetainedRefEntry>() == 8);
    assert!(offset_of!(TraceRetainedRefEntry, step_index) == 0);
    assert!(offset_of!(TraceRetainedRefEntry, domain_tag) == 8);
    assert!(offset_of!(TraceRetainedRefEntry, node_blake3) == 16);
};

impl TraceRetainedRefEntry {
    /// Inert all-zero placeholder for fixed-capacity ring pre-allocation.
    #[inline(always)]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            step_index: 0,
            domain_tag: 0,
            node_blake3: [0u8; 32],
        }
    }

    /// Validates that `node_blake3` is non-zero fail-closed.
    ///
    /// # Errors
    /// Returns [`TraceCodecError::MalformedRecord`] when `node_blake3` is all-zero.
    #[inline]
    pub fn validate(&self) -> Result<(), TraceCodecError> {
        if self.node_blake3 == [0u8; 32] {
            return Err(TraceCodecError::MalformedRecord);
        }
        Ok(())
    }

    /// Serializes `self` into `48 B` canonical little-endian bytes.
    ///
    /// # Errors
    /// Returns [`TraceCodecError::MalformedRecord`] when validation fails.
    pub fn to_le_bytes(&self) -> Result<[u8; TRACE_RETAINED_REF_ENTRY_BYTES], TraceCodecError> {
        self.validate()?;
        let mut out = [0u8; TRACE_RETAINED_REF_ENTRY_BYTES];
        out[0..8].copy_from_slice(&self.step_index.to_le_bytes());
        out[8..16].copy_from_slice(&self.domain_tag.to_le_bytes());
        out[16..48].copy_from_slice(&self.node_blake3);
        Ok(out)
    }

    /// Parses and validates `48 B` canonical little-endian bytes.
    ///
    /// # Errors
    /// Returns [`TraceCodecError::MalformedRecord`] on short slice or all-zero digest.
    pub fn from_le_bytes(raw: &[u8]) -> Result<Self, TraceCodecError> {
        if raw.len() != TRACE_RETAINED_REF_ENTRY_BYTES {
            return Err(TraceCodecError::MalformedRecord);
        }
        let mut node_blake3 = [0u8; 32];
        node_blake3.copy_from_slice(&raw[16..48]);
        let entry = Self {
            step_index: u64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]),
            domain_tag: u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
            node_blake3,
        };
        entry.validate()?;
        Ok(entry)
    }
}

/// Complete hash-chained Level-1 trace segment bundling [`Level1ShadowTraceBundle`] (`0x0400..=0x0403`),
/// its covered [`TraceSegmentChainMeta`] (`0x0404`), and optional public [`TraceRetainedRefEntry`]
/// entries (`0x0405`, omitted on wire when empty).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Level1ChainedSegmentBundle {
    /// Core Level-1 trace + `0x0402`/`0x0403` shadow ingress payload for this segment.
    pub shadow: Level1ShadowTraceBundle,
    /// Hash-chain continuity descriptor (`0x0404`).
    pub chain: TraceSegmentChainMeta,
    /// Optional public cold retained-node references (`0x0405`; omitted on wire when empty).
    pub retained_refs: Vec<TraceRetainedRefEntry>,
}

struct Level1EncodeExtra<'a> {
    shadow_ingress: &'a [ShadowIngressSkeletonEntry],
    decay_unit_sec: u32,
    header_flags: u8,
    chain: Option<&'a TraceSegmentChainMeta>,
    retained_refs: &'a [TraceRetainedRefEntry],
}

/// Encodes a public [`Level1TraceBundle`] (`0x0400..=0x0402`, zero `PublicShadow` entries) into
/// a BLAKE3-sealed `LMNK` container (`CONTAINER_PROFILE_TRACE = 3`, `CONTAINER_FLAG_SNAPSHOT`,
/// `domain_tag == 0`).
///
/// # Errors
/// Returns [`TraceCodecError`] if ceilings, record validation, or `0x0402`<->`0x0403` bijection
/// fail, or if sealing errors.
pub fn encode_level1_trace_container(
    bundle: &Level1TraceBundle,
    digest_port: &dyn DigestPort,
) -> Result<Vec<u8>, TraceCodecError> {
    encode_level1_sections(
        bundle,
        &Level1EncodeExtra {
            shadow_ingress: &[],
            decay_unit_sec: 0,
            header_flags: 0,
            chain: None,
            retained_refs: &[],
        },
        digest_port,
        None,
    )
}

/// Encodes and optionally signs (`0xFF02`) a public [`Level1TraceBundle`] into a sealed `LMNK`
/// (`CONTAINER_PROFILE_TRACE = 3`) container.
///
/// # Errors
/// Returns [`TraceCodecError`] on ceiling, validation, or signing error.
pub fn encode_level1_trace_container_signed(
    bundle: &Level1TraceBundle,
    digest_port: &dyn DigestPort,
    signing_key: Option<&dyn SigningKeyPort>,
) -> Result<Vec<u8>, TraceCodecError> {
    encode_level1_sections(
        bundle,
        &Level1EncodeExtra {
            shadow_ingress: &[],
            decay_unit_sec: 0,
            header_flags: 0,
            chain: None,
            retained_refs: &[],
        },
        digest_port,
        signing_key,
    )
}

/// Encodes a complete [`Level1ShadowTraceBundle`] (`0x0400..=0x0402` plus optional `0x0403`
/// width-4 public shadow ingress) into a BLAKE3-sealed `LMNK` (`CONTAINER_PROFILE_TRACE = 3`)
/// container.
///
/// Omits `0x0403` when `bundle.shadow_ingress` is empty, producing byte-identical output to
/// [`encode_level1_trace_container`] when `decay_unit_sec == 0` and `header_flags == 0`.
///
/// # Errors
/// Returns [`TraceCodecError`] on ceiling overflow, invalid header flags, invalid records, broken
/// `0x0402`<->`0x0403` bijection, or sealing error.
pub fn encode_level1_shadow_trace_container(
    bundle: &Level1ShadowTraceBundle,
    digest_port: &dyn DigestPort,
) -> Result<Vec<u8>, TraceCodecError> {
    encode_level1_sections(
        &bundle.base,
        &Level1EncodeExtra {
            shadow_ingress: &bundle.shadow_ingress,
            decay_unit_sec: bundle.decay_unit_sec,
            header_flags: bundle.header_flags,
            chain: None,
            retained_refs: &[],
        },
        digest_port,
        None,
    )
}

/// Encodes and optionally signs (`0xFF02`) a complete [`Level1ShadowTraceBundle`] into a sealed
/// `LMNK` (`CONTAINER_PROFILE_TRACE = 3`) container.
///
/// # Errors
/// Returns [`TraceCodecError`] on ceiling overflow, invalid header flags, invalid records, broken
/// `0x0402`<->`0x0403` bijection, or signing/sealing error.
pub fn encode_level1_shadow_trace_container_signed(
    bundle: &Level1ShadowTraceBundle,
    digest_port: &dyn DigestPort,
    signing_key: Option<&dyn SigningKeyPort>,
) -> Result<Vec<u8>, TraceCodecError> {
    encode_level1_sections(
        &bundle.base,
        &Level1EncodeExtra {
            shadow_ingress: &bundle.shadow_ingress,
            decay_unit_sec: bundle.decay_unit_sec,
            header_flags: bundle.header_flags,
            chain: None,
            retained_refs: &[],
        },
        digest_port,
        signing_key,
    )
}

/// Encodes and optionally signs (`0xFF02`) a hash-chained [`Level1ChainedSegmentBundle`]
/// (`0x0400..=0x0403` + `0x0404` [`TraceSegmentChainMeta`] + optional `0x0405`
/// [`TraceRetainedRefEntry`] array), returning `(sealed_bytes, blake3)`.
///
/// # Errors
/// Returns [`TraceCodecError`] on ceiling overflow, invalid chain metadata, invalid records or
/// retained refs, broken `0x0402`<->`0x0403` bijection, or sealing/signing error.
pub fn encode_level1_chained_segment_container_signed_with_digest(
    bundle: &Level1ChainedSegmentBundle,
    digest_port: &dyn DigestPort,
    signing_key: Option<&dyn SigningKeyPort>,
) -> Result<(Vec<u8>, [u8; 32]), TraceCodecError> {
    let sealed = encode_level1_sections(
        &bundle.shadow.base,
        &Level1EncodeExtra {
            shadow_ingress: &bundle.shadow.shadow_ingress,
            decay_unit_sec: bundle.shadow.decay_unit_sec,
            header_flags: bundle.shadow.header_flags,
            chain: Some(&bundle.chain),
            retained_refs: &bundle.retained_refs,
        },
        digest_port,
        signing_key,
    )?;
    let (_, report) = parse_and_verify_container_with_port(
        Unclassified::new(sealed.as_slice()),
        &IntegrityPolicy::RequireContentHash,
        digest_port,
        &RejectAllSignatureVerifier,
    )?;
    let digest = report
        .computed_blake3()
        .ok_or(TraceCodecError::InvalidContainer)?;
    Ok((sealed, digest))
}

fn encode_level1_sections(
    bundle: &Level1TraceBundle,
    extra: &Level1EncodeExtra<'_>,
    digest_port: &dyn DigestPort,
    signing_key: Option<&dyn SigningKeyPort>,
) -> Result<Vec<u8>, TraceCodecError> {
    let shadow_ingress = extra.shadow_ingress;
    let decay_unit_sec = extra.decay_unit_sec;
    let header_flags = extra.header_flags;
    let chain = extra.chain;
    let retained_refs = extra.retained_refs;
    if (header_flags & !TRACE_HEADER_KNOWN_FLAGS) != 0 {
        return Err(TraceCodecError::InvalidContainer);
    }
    if chain.is_none() && (header_flags & TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED) != 0 {
        return Err(TraceCodecError::InvalidContainer);
    }
    if bundle.records.len() > MAX_LEVEL1_TRACE_RECORDS
        || bundle.ingress.len() > MAX_LEVEL1_INGRESS_ENTRIES
        || shadow_ingress.len() > MAX_LEVEL1_INGRESS_ENTRIES
        || retained_refs.len() > MAX_LEVEL1_RETAINED_REFS
    {
        return Err(TraceCodecError::LimitExceeded);
    }
    validate_shadow_ingress_bijection(&bundle.ingress, shadow_ingress)?;
    let chain_bytes_opt = match chain {
        Some(meta) => Some(meta.to_le_bytes()?),
        None => None,
    };

    let mut hdr = [0u8; TRACE_HEADER_BYTES];
    hdr[0..2].copy_from_slice(&TRACE_HEADER_SCHEMA_V1.to_le_bytes());
    hdr[2] = 0; // zone_kind = Public
    hdr[3] = 0; // reserved_u8
    hdr[4..8].copy_from_slice(&bundle.public_base_crc32.to_le_bytes());
    hdr[8..12].copy_from_slice(&(bundle.records.len() as u32).to_le_bytes());
    hdr[12..16].copy_from_slice(&(bundle.ingress.len() as u32).to_le_bytes());
    hdr[16..24].copy_from_slice(&bundle.critical_overflow_count.to_le_bytes());
    hdr[24..32].copy_from_slice(&bundle.routine_coalesced_count.to_le_bytes());
    hdr[32..36].copy_from_slice(&(shadow_ingress.len() as u32).to_le_bytes());
    hdr[36..40].copy_from_slice(&decay_unit_sec.to_le_bytes());
    hdr[40] = header_flags;

    let mut rec_bytes = Vec::with_capacity(bundle.records.len() * SHADOW_TRACE_RECORD_BYTES);
    for rec in &bundle.records {
        rec_bytes.extend_from_slice(&rec.to_le_bytes()?);
    }
    let mut ing_bytes = Vec::with_capacity(bundle.ingress.len() * INGRESS_SKELETON_ENTRY_BYTES);
    for ing in &bundle.ingress {
        ing_bytes.extend_from_slice(&ing.to_le_bytes()?);
    }
    let mut shadow_bytes =
        Vec::with_capacity(shadow_ingress.len() * SHADOW_INGRESS_SKELETON_ENTRY_BYTES);
    for sh in shadow_ingress {
        shadow_bytes.extend_from_slice(&sh.to_le_bytes()?);
    }
    let mut ret_ref_bytes =
        Vec::with_capacity(retained_refs.len() * TRACE_RETAINED_REF_ENTRY_BYTES);
    let mut prev_ref_step: Option<u64> = None;
    for rref in retained_refs {
        if let Some(prev) = prev_ref_step
            && rref.step_index < prev
        {
            return Err(TraceCodecError::MalformedRecord);
        }
        prev_ref_step = Some(rref.step_index);
        ret_ref_bytes.extend_from_slice(&rref.to_le_bytes()?);
    }

    let mut sections: Vec<SectionInput<'_>> = Vec::with_capacity(6);
    sections.push(SectionInput {
        kind: SECTION_TRACE_HEADER,
        flags: 0,
        payload: &hdr,
    });
    if !rec_bytes.is_empty() {
        sections.push(SectionInput {
            kind: SECTION_TRACE_RECORDS,
            flags: 0,
            payload: &rec_bytes,
        });
    }
    if !ing_bytes.is_empty() {
        sections.push(SectionInput {
            kind: SECTION_TRACE_INGRESS_SKELETON,
            flags: 0,
            payload: &ing_bytes,
        });
    }
    if !shadow_bytes.is_empty() {
        sections.push(SectionInput {
            kind: SECTION_TRACE_SHADOW_INGRESS,
            flags: 0,
            payload: &shadow_bytes,
        });
    }
    if let Some(ref chain_bytes) = chain_bytes_opt {
        sections.push(SectionInput {
            kind: SECTION_TRACE_SEGMENT_CHAIN,
            flags: 0,
            payload: chain_bytes,
        });
    }
    if !ret_ref_bytes.is_empty() {
        sections.push(SectionInput {
            kind: SECTION_TRACE_RETAINED_REFS,
            flags: 0,
            payload: &ret_ref_bytes,
        });
    }

    let sealed = seal_container_sections_with_port(
        CONTAINER_PROFILE_TRACE,
        CONTAINER_FLAG_SNAPSHOT,
        bundle.public_base_crc32,
        CONTAINER_DOMAIN_TAG_CORE,
        &sections,
        digest_port,
        signing_key,
    )?;
    Ok(sealed)
}

/// Verifies and decodes a BLAKE3-sealed Level-1 `LMNK` (`CONTAINER_PROFILE_TRACE = 3`) container
/// without `0x0403` shadow ingress (fails closed with [`TraceCodecError::InvalidContainer`] if
/// `0x0403` is present; use [`decode_level1_shadow_trace_container`] for shadow-bearing bundles).
///
/// # Errors
/// Returns [`TraceCodecError`] on integrity failure, profile/flag/domain_tag mismatch, unknown or
/// shadow section, or malformed record/header payload.
pub fn decode_level1_trace_container(
    bytes: &[u8],
    digest_port: &dyn DigestPort,
) -> Result<(Level1TraceBundle, [u8; 32]), TraceCodecError> {
    decode_level1_trace_container_with_policy(
        bytes,
        &IntegrityPolicy::RequireContentHash,
        digest_port,
        &RejectAllSignatureVerifier,
    )
}

/// Verifies under `policy` (including `0xFF02` signatures) and decodes a Level-1 `LMNK`
/// (`CONTAINER_PROFILE_TRACE = 3`) container without `0x0403` shadow ingress.
///
/// # Errors
/// Returns [`TraceCodecError`] on integrity/signature failure, policy violation, profile/flag
/// mismatch, unknown or shadow section, or malformed payload.
pub fn decode_level1_trace_container_with_policy(
    bytes: &[u8],
    policy: &IntegrityPolicy,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<(Level1TraceBundle, [u8; 32]), TraceCodecError> {
    let (decoded, digest) =
        decode_level1_shadow_trace_container_with_policy(bytes, policy, digest_port, sig_port)?;
    if !decoded.shadow_ingress.is_empty() {
        return Err(TraceCodecError::InvalidContainer);
    }
    Ok((decoded.base, digest))
}

/// Verifies and decodes a BLAKE3-sealed Level-1 `LMNK` (`CONTAINER_PROFILE_TRACE = 3`) container
/// supporting both `0x0400..=0x0402` containers and `0x0403` width-4 shadow bundles.
///
/// # Errors
/// Returns [`TraceCodecError`] on integrity failure, profile/flag/domain_tag mismatch, unknown
/// section, malformed record/header payload, or broken `0x0402`<->`0x0403` bijection.
pub fn decode_level1_shadow_trace_container(
    bytes: &[u8],
    digest_port: &dyn DigestPort,
) -> Result<(Level1ShadowTraceBundle, [u8; 32]), TraceCodecError> {
    decode_level1_shadow_trace_container_with_policy(
        bytes,
        &IntegrityPolicy::RequireContentHash,
        digest_port,
        &RejectAllSignatureVerifier,
    )
}

/// Verifies under `policy` (including `0xFF02` signatures) and decodes a single-segment Level-1
/// `LMNK` (`CONTAINER_PROFILE_TRACE = 3`, zero `0x0404` chain section) container in a single pass.
///
/// # Errors
/// Returns [`TraceCodecError`] on integrity/signature failure, policy violation, profile/flag
/// mismatch, unexpected `0x0404` or unknown section, malformed payload, or broken `0x0402`<->
/// `0x0403` bijection.
pub fn decode_level1_shadow_trace_container_with_policy(
    bytes: &[u8],
    policy: &IntegrityPolicy,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<(Level1ShadowTraceBundle, [u8; 32]), TraceCodecError> {
    let decoded = decode_level1_inner(bytes, policy, digest_port, sig_port)?;
    if decoded.chain.is_some()
        || !decoded.retained_refs.is_empty()
        || (decoded.shadow.header_flags & TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED) != 0
    {
        return Err(TraceCodecError::InvalidContainer);
    }
    Ok((decoded.shadow, decoded.digest))
}

/// Verifies and decodes a BLAKE3-sealed hash-chained Level-1 segment container (`0x0400..=0x0403`
/// + mandatory `0x0404` [`TraceSegmentChainMeta`] + optional `0x0405` retained refs).
///
/// # Errors
/// Returns [`TraceCodecError`] on integrity failure, missing/malformed `0x0404` chain metadata,
/// malformed `0x0405` retained references, profile/flag mismatch, or broken `0x0402`<->`0x0403`
/// bijection.
pub fn decode_level1_chained_segment_container(
    bytes: &[u8],
    digest_port: &dyn DigestPort,
) -> Result<(Level1ChainedSegmentBundle, [u8; 32]), TraceCodecError> {
    decode_level1_chained_segment_container_with_policy(
        bytes,
        &IntegrityPolicy::RequireContentHash,
        digest_port,
        &RejectAllSignatureVerifier,
    )
}

/// Verifies under `policy` (including `0xFF02` signatures) and decodes a hash-chained Level-1
/// segment container (`0x0400..=0x0403` + mandatory `0x0404` [`TraceSegmentChainMeta`] + optional
/// `0x0405` retained refs).
///
/// # Errors
/// Returns [`TraceCodecError`] on integrity/signature failure, missing/malformed `0x0404`,
/// malformed `0x0405`, profile/flag mismatch, or broken `0x0402`<->`0x0403` bijection.
pub fn decode_level1_chained_segment_container_with_policy(
    bytes: &[u8],
    policy: &IntegrityPolicy,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<(Level1ChainedSegmentBundle, [u8; 32]), TraceCodecError> {
    let decoded = decode_level1_inner(bytes, policy, digest_port, sig_port)?;
    let chain = decoded.chain.ok_or(TraceCodecError::InvalidContainer)?;
    Ok((
        Level1ChainedSegmentBundle {
            shadow: decoded.shadow,
            chain,
            retained_refs: decoded.retained_refs,
        },
        decoded.digest,
    ))
}

struct DecodedLevel1Inner {
    shadow: Level1ShadowTraceBundle,
    chain: Option<TraceSegmentChainMeta>,
    retained_refs: Vec<TraceRetainedRefEntry>,
    digest: [u8; 32],
}

fn decode_level1_inner(
    bytes: &[u8],
    policy: &IntegrityPolicy,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<DecodedLevel1Inner, TraceCodecError> {
    let (obs_view, report) = parse_and_verify_container_with_port(
        Unclassified::new(bytes),
        policy,
        digest_port,
        sig_port,
    )?;
    let view = obs_view.into_inner();
    let ch = view.header();
    if ch.profile_kind != CONTAINER_PROFILE_TRACE
        || ch.domain_tag != 0
        || (ch.container_flags & CONTAINER_FLAG_LOCAL) != 0
        || (ch.container_flags & CONTAINER_FLAG_SNAPSHOT) == 0
    {
        return Err(TraceCodecError::InvalidContainer);
    }

    let mut hdr_slice: Option<&[u8]> = None;
    let mut rec_slice: Option<&[u8]> = None;
    let mut ing_slice: Option<&[u8]> = None;
    let mut shadow_slice: Option<&[u8]> = None;
    let mut chain_slice: Option<&[u8]> = None;
    let mut ret_ref_slice: Option<&[u8]> = None;
    for i in 0..view.section_count() {
        let Some((entry, payload)) = view.section_at(i) else {
            return Err(TraceCodecError::InvalidContainer);
        };
        match entry.kind {
            SECTION_TRACE_HEADER => hdr_slice = Some(payload),
            SECTION_TRACE_RECORDS => rec_slice = Some(payload),
            SECTION_TRACE_INGRESS_SKELETON => ing_slice = Some(payload),
            SECTION_TRACE_SHADOW_INGRESS => shadow_slice = Some(payload),
            SECTION_TRACE_SEGMENT_CHAIN => chain_slice = Some(payload),
            SECTION_TRACE_RETAINED_REFS => ret_ref_slice = Some(payload),
            SECTION_KIND_CONTENT_HASH | SECTION_KIND_SIGNATURE => {}
            _ => return Err(TraceCodecError::InvalidContainer),
        }
    }

    let chain_meta = match chain_slice {
        Some(slice) => Some(TraceSegmentChainMeta::from_le_bytes(slice)?),
        None => None,
    };

    let retained_refs = match ret_ref_slice {
        None => Vec::new(),
        Some(slice) => {
            if slice.is_empty() || !slice.len().is_multiple_of(TRACE_RETAINED_REF_ENTRY_BYTES) {
                return Err(TraceCodecError::InvalidContainer);
            }
            let count = slice.len() / TRACE_RETAINED_REF_ENTRY_BYTES;
            if count > MAX_LEVEL1_RETAINED_REFS {
                return Err(TraceCodecError::LimitExceeded);
            }
            let mut out = Vec::with_capacity(count);
            let mut prev_step: Option<u64> = None;
            for chunk in slice.as_chunks::<TRACE_RETAINED_REF_ENTRY_BYTES>().0 {
                let entry = TraceRetainedRefEntry::from_le_bytes(chunk)?;
                if let Some(prev) = prev_step
                    && entry.step_index < prev
                {
                    return Err(TraceCodecError::MalformedRecord);
                }
                prev_step = Some(entry.step_index);
                out.push(entry);
            }
            out
        }
    };

    let hdr = hdr_slice.ok_or(TraceCodecError::InvalidContainer)?;
    if hdr.len() != TRACE_HEADER_BYTES {
        return Err(TraceCodecError::InvalidContainer);
    }
    let schema = u16::from_le_bytes([hdr[0], hdr[1]]);
    let zone_kind = hdr[2];
    let reserved_u8 = hdr[3];
    let decay_unit_sec = u32::from_le_bytes([hdr[36], hdr[37], hdr[38], hdr[39]]);
    let header_flags = hdr[40];
    if schema != TRACE_HEADER_SCHEMA_V1
        || zone_kind != 0
        || reserved_u8 != 0
        || (header_flags & !TRACE_HEADER_KNOWN_FLAGS) != 0
        || hdr[41..64] != [0u8; 23]
    {
        return Err(TraceCodecError::InvalidContainer);
    }
    let public_base_crc32 = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if public_base_crc32 != ch.topology_crc32 {
        return Err(TraceCodecError::InvalidContainer);
    }
    let rec_count = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let ing_count = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    let shadow_count = u32::from_le_bytes([hdr[32], hdr[33], hdr[34], hdr[35]]) as usize;
    if rec_count > MAX_LEVEL1_TRACE_RECORDS
        || ing_count > MAX_LEVEL1_INGRESS_ENTRIES
        || shadow_count > MAX_LEVEL1_INGRESS_ENTRIES
    {
        return Err(TraceCodecError::LimitExceeded);
    }
    let critical_overflow_count = u64::from_le_bytes([
        hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
    ]);
    let routine_coalesced_count = u64::from_le_bytes([
        hdr[24], hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31],
    ]);

    // Validate exact backing slice presence and byte length strictly BEFORE allocating
    // `Vec::with_capacity` (anti-OOM amplification guard).
    let records = match (rec_count, rec_slice) {
        (0, None) => Vec::new(),
        (n, Some(slice)) if n > 0 && slice.len() == n * SHADOW_TRACE_RECORD_BYTES => {
            let mut out = Vec::with_capacity(n);
            for chunk in slice.as_chunks::<SHADOW_TRACE_RECORD_BYTES>().0 {
                out.push(ShadowTraceRecord::from_le_bytes(chunk)?);
            }
            out
        }
        _ => return Err(TraceCodecError::InvalidContainer),
    };

    let ingress = match (ing_count, ing_slice) {
        (0, None) => Vec::new(),
        (n, Some(slice)) if n > 0 && slice.len() == n * INGRESS_SKELETON_ENTRY_BYTES => {
            let mut out = Vec::with_capacity(n);
            for chunk in slice.as_chunks::<INGRESS_SKELETON_ENTRY_BYTES>().0 {
                out.push(IngressSkeletonEntry::from_le_bytes(chunk)?);
            }
            out
        }
        _ => return Err(TraceCodecError::InvalidContainer),
    };

    let shadow_ingress = match (shadow_count, shadow_slice) {
        (0, None) => Vec::new(),
        (n, Some(slice)) if n > 0 && slice.len() == n * SHADOW_INGRESS_SKELETON_ENTRY_BYTES => {
            let mut out = Vec::with_capacity(n);
            for chunk in slice.as_chunks::<SHADOW_INGRESS_SKELETON_ENTRY_BYTES>().0 {
                out.push(ShadowIngressSkeletonEntry::from_le_bytes(chunk)?);
            }
            out
        }
        _ => return Err(TraceCodecError::InvalidContainer),
    };

    validate_shadow_ingress_bijection(&ingress, &shadow_ingress)?;

    Ok(DecodedLevel1Inner {
        shadow: Level1ShadowTraceBundle {
            base: Level1TraceBundle {
                public_base_crc32,
                critical_overflow_count,
                routine_coalesced_count,
                records,
                ingress,
            },
            shadow_ingress,
            decay_unit_sec,
            header_flags,
        },
        chain: chain_meta,
        retained_refs,
        digest: report
            .computed_blake3()
            .ok_or(TraceCodecError::InvalidContainer)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::HashScheme;

    /// Pure deterministic test-only digest provider for `R1` Level-1 trace codec unit tests
    /// (real XChaCha20-Poly1305 + BLAKE3 E2E lives in `apps/liminika/cli/tests/`).
    struct TestTraceCipher;

    fn fnv_mix(seed: u64, data: &[u8]) -> u64 {
        let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
        for &b in data {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    }

    impl DigestPort for TestTraceCipher {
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
            for (lane, dst) in out[..32].as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let mut h =
                    0x517c_c1b7_2722_0a95u64.wrapping_add((lane as u64).wrapping_mul(0x9e37));
                for c in chunks {
                    h = fnv_mix(h, c);
                    h = fnv_mix(h, &(c.len() as u64).to_le_bytes());
                }
                dst.copy_from_slice(&h.to_le_bytes());
            }
            Ok(need)
        }
    }

    #[test]
    fn shadow_trace_record_enforces_space_id_zero_discriminator_and_reserved_zeros() {
        let mut rec = ShadowTraceRecord::empty();
        rec.step_index = 7;
        rec.space_id = 3;
        rec.domain = RootDomain::Verify.code();
        rec.channel = TraceChannel::Critical.code();
        rec.shadow_status = ShadowStatus::Undefined.code();
        rec.outcome_lacuna = LACUNA_CODE_UNDEFINED;
        rec.selected_slot = TRACE_NO_SLOT;
        rec.why_rejected_mask = 0b0101;
        rec.provenance_status = TraceProvenanceStatus::ProtectedViolation.code();
        // Parent SpaceId(0) at slot 0 MUST be valid because diverged_parent_slot == 0 (not 0xFF).
        rec.diverged_parent_slot = 0;
        rec.diverged_parent_id = 0;
        rec.trace_flags = TRACE_FLAG_REQUIRED_PARENT_UNAVAILABLE;

        let raw = rec.to_le_bytes().expect("valid SpaceId(0) parent record");
        assert_eq!(ShadowTraceRecord::from_le_bytes(&raw).unwrap(), rec);

        // (slot == 0xFF && parent_id != 0) must fail closed.
        let mut bad_no_slot = rec;
        bad_no_slot.diverged_parent_slot = TRACE_NO_SLOT;
        bad_no_slot.diverged_parent_id = 1;
        assert_eq!(
            bad_no_slot.validate(),
            Err(TraceCodecError::MalformedRecord)
        );

        // (slot <= 3 && provenance_status == Valid) must fail closed.
        let mut bad_valid = rec;
        bad_valid.provenance_status = TraceProvenanceStatus::Valid.code();
        assert_eq!(bad_valid.validate(), Err(TraceCodecError::MalformedRecord));

        // slot in 4..=0xFE must fail closed.
        for bad_slot in [4u8, 5, 0x7F, 0xFE] {
            let mut m = rec;
            m.diverged_parent_slot = bad_slot;
            assert_eq!(m.validate(), Err(TraceCodecError::MalformedRecord));
        }

        // Unknown trace_flags bit, malformed BoundaryFacet pair, and reserved != 0 must fail closed.
        let mut bad_flags = rec;
        bad_flags.trace_flags = 0x20;
        assert_eq!(bad_flags.validate(), Err(TraceCodecError::MalformedRecord));
        let mut bad_facet_zero = rec;
        bad_facet_zero.primary_facet = 0x04; // depth == 0 with non-zero upper bits
        assert_eq!(
            bad_facet_zero.validate(),
            Err(TraceCodecError::MalformedRecord)
        );
        let mut bad_facet_mask = rec;
        bad_facet_mask.primary_facet = BoundaryFacet::INTEGRITY.raw();
        bad_facet_mask.facet_mask = BoundaryFacet::CONFINEMENT.root_bit(); // missing own root bit
        assert_eq!(
            bad_facet_mask.validate(),
            Err(TraceCodecError::MalformedRecord)
        );
        let mut bad_upper_mask = rec;
        bad_upper_mask.primary_facet = BoundaryFacet::INTEGRITY.raw();
        bad_upper_mask.facet_mask = BoundaryFacet::INTEGRITY.root_bit() | 0x10;
        assert_eq!(
            bad_upper_mask.validate(),
            Err(TraceCodecError::MalformedRecord)
        );
        // Forward-compatible v1.1+ depth=2 sub-facet under Integrity must roundtrip cleanly.
        let future_facet = BoundaryFacet::from_parts(1, 2, 0, 2).expect("valid depth=2");
        let mut fwd = rec;
        fwd.set_boundary_facet(future_facet, BoundaryFacet::CONFINEMENT.root_bit());
        let fwd_bytes = fwd.to_le_bytes().expect("encode forward-compat facet");
        let fwd_dec = ShadowTraceRecord::from_le_bytes(&fwd_bytes).expect("decode forward-compat");
        assert_eq!(fwd_dec, fwd);
        assert_eq!(
            BoundaryFacet::try_from_raw(fwd_dec.primary_facet)
                .unwrap()
                .fold_to_root(),
            BoundaryFacet::INTEGRITY
        );
        let mut bad_res20 = rec;
        bad_res20.reserved[19] = 1;
        assert_eq!(bad_res20.validate(), Err(TraceCodecError::MalformedRecord));
    }

    #[test]
    fn level1_trace_container_roundtrips_and_rejects_bitflip_and_truncation() {
        let cipher = TestTraceCipher;
        let mut rec = ShadowTraceRecord::empty();
        rec.step_index = 1;
        rec.space_id = 2;
        rec.channel = TraceChannel::Critical.code();
        rec.shadow_status = ShadowStatus::Evaluated.code();
        rec.outcome_lacuna = 2;
        rec.selected_slot = 1;
        rec.why_rejected_mask = 0b0010;
        rec.trace_flags = TRACE_FLAG_CUTOFF;

        let ing = IngressSkeletonEntry {
            step_index: 0,
            now_unix_sec: 1_770_000_005,
            space_id: 2,
            query_sig: 0x1122_3344,
            event_kind: IngressEventKind::PublicTension,
            conflict_q7: 40,
            hop_budget: 8,
            flags: 0,
            reserved_u32: 0,
        };
        let bundle = Level1TraceBundle {
            public_base_crc32: 0x946F_9200,
            critical_overflow_count: 0,
            routine_coalesced_count: 3,
            records: vec![rec],
            ingress: vec![ing],
        };
        let encoded = encode_level1_trace_container(&bundle, &cipher).expect("encode L1");
        let (decoded, digest) =
            decode_level1_trace_container(&encoded, &cipher).expect("decode L1");
        assert_eq!(decoded, bundle);
        assert_ne!(digest, [0u8; 32]);

        // 1-bit flip and truncation fail closed.
        let mut flipped = encoded.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x01;
        assert!(decode_level1_trace_container(&flipped, &cipher).is_err());
        assert!(decode_level1_trace_container(&encoded[..encoded.len() - 8], &cipher).is_err());

        // Anti-OOM amplification guard: forged TraceHeader claiming 4,096 records with absent
        // SECTION_TRACE_RECORDS section MUST fail closed before allocation.
        let mut forged_hdr = [0u8; TRACE_HEADER_BYTES];
        forged_hdr[0..2].copy_from_slice(&TRACE_HEADER_SCHEMA_V1.to_le_bytes());
        forged_hdr[4..8].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        forged_hdr[8..12].copy_from_slice(&(MAX_LEVEL1_TRACE_RECORDS as u32).to_le_bytes());
        let forged_l1 = seal_container_sections_with_port(
            CONTAINER_PROFILE_TRACE,
            CONTAINER_FLAG_SNAPSHOT,
            0x1234_5678,
            CONTAINER_DOMAIN_TAG_CORE,
            &[SectionInput {
                kind: SECTION_TRACE_HEADER,
                flags: 0,
                payload: &forged_hdr,
            }],
            &cipher,
            None,
        )
        .expect("seal forged L1");
        assert_eq!(
            decode_level1_trace_container(&forged_l1, &cipher).unwrap_err(),
            TraceCodecError::InvalidContainer
        );

        // Single-segment container with TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED must fail closed.
        let mut sat_hdr = [0u8; TRACE_HEADER_BYTES];
        sat_hdr[0..2].copy_from_slice(&TRACE_HEADER_SCHEMA_V1.to_le_bytes());
        sat_hdr[4..8].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        sat_hdr[40] = TRACE_HEADER_FLAG_RETAINED_REFS_SATURATED;
        let sat_l1 = seal_container_sections_with_port(
            CONTAINER_PROFILE_TRACE,
            CONTAINER_FLAG_SNAPSHOT,
            0x1234_5678,
            CONTAINER_DOMAIN_TAG_CORE,
            &[SectionInput {
                kind: SECTION_TRACE_HEADER,
                flags: 0,
                payload: &sat_hdr,
            }],
            &cipher,
            None,
        )
        .expect("seal sat_flag L1");
        assert_eq!(
            decode_level1_shadow_trace_container(&sat_l1, &cipher).unwrap_err(),
            TraceCodecError::InvalidContainer
        );

        // Non-zero reserved bytes in 64 B TraceHeader (@32..64) fail closed.
        let mut bad_res_hdr = [0u8; TRACE_HEADER_BYTES];
        bad_res_hdr[0..2].copy_from_slice(&TRACE_HEADER_SCHEMA_V1.to_le_bytes());
        bad_res_hdr[4..8].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        bad_res_hdr[63] = 1;
        let bad_res_l1 = seal_container_sections_with_port(
            CONTAINER_PROFILE_TRACE,
            CONTAINER_FLAG_SNAPSHOT,
            0x1234_5678,
            CONTAINER_DOMAIN_TAG_CORE,
            &[SectionInput {
                kind: SECTION_TRACE_HEADER,
                flags: 0,
                payload: &bad_res_hdr,
            }],
            &cipher,
            None,
        )
        .expect("seal bad_res L1");
        assert_eq!(
            decode_level1_trace_container(&bad_res_l1, &cipher).unwrap_err(),
            TraceCodecError::InvalidContainer
        );

        // Level-1 Trace 0xFF02 signed roundtrip + wrong-key rejection.
        struct TraceTestSigVerifier;
        impl SignatureVerifierPort for TraceTestSigVerifier {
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
                let expected = liminika_core::compute_crc32_ieee(message).to_le_bytes();
                if signature[..4] != expected || signature[4] != pubkey[0] {
                    return Err(CoreCryptoError::SignatureVerificationFailed);
                }
                Ok(())
            }
        }
        struct TraceTestSigner([u8; 32]);
        impl SigningKeyPort for TraceTestSigner {
            fn scheme(&self) -> SigScheme {
                SigScheme::Ed25519
            }
            fn verifying_key_bytes(&self) -> &[u8] {
                &self.0
            }
            fn sign_message(&self, message: &[u8]) -> Result<Vec<u8>, CryptoError> {
                let mut sig = vec![0u8; 64];
                sig[..4].copy_from_slice(&liminika_core::compute_crc32_ieee(message).to_le_bytes());
                sig[4] = self.0[0];
                Ok(sig)
            }
        }
        let signer = TraceTestSigner([0x55u8; 32]);
        let pk = crate::integrity_codec::VerifyingPublicKey::from_bytes_with_port(
            signer.0,
            &TraceTestSigVerifier,
        )
        .expect("pk");
        let wrong_pk = crate::integrity_codec::VerifyingPublicKey::from_bytes_with_port(
            [0x66u8; 32],
            &TraceTestSigVerifier,
        )
        .expect("wrong pk");
        let signed = encode_level1_trace_container_signed(&bundle, &cipher, Some(&signer))
            .expect("signed L1");
        let (dec_signed, _) = decode_level1_trace_container_with_policy(
            &signed,
            &IntegrityPolicy::RequireSignature(pk),
            &cipher,
            &TraceTestSigVerifier,
        )
        .expect("verify signed L1");
        assert_eq!(dec_signed, bundle);
        assert!(matches!(
            decode_level1_trace_container_with_policy(
                &signed,
                &IntegrityPolicy::RequireSignature(wrong_pk),
                &cipher,
                &TraceTestSigVerifier,
            ),
            Err(TraceCodecError::Integrity(
                IntegrityError::SignatureVerificationFailed
            ))
        ));
    }
}
