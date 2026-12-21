// name: substrate/interpretation/codec/src/trace_codec.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` deterministic `Trace` & `Verify` binary codec (`0 unsafe`, `0 float`, `0 std::fs`,
//! `0` external deps, WASM-compatible):
//! - Naturally 8-byte-aligned `64 B` [`ShadowTraceRecord`] (zero implicit padding, strict
//!   `diverged_parent_slot` discriminator preventing `SpaceId(0)` ambiguity).
//! - Layer-local `LMNK` (`CONTAINER_PROFILE_TRACE = 3`, `timestamp_epoch_sec == 0`, BLAKE3
//!   `0xFF01`) Level-1 skeleton trace & ingress codec (`0x0400` / `0x0401` / `0x0402`).
//! - Independent-magic `LMR2` two-tier DEK-wrap AEAD Level-2 replay snapshot codec over existing
//!   [`StateSealCipher`], [`TempNonceSource`], [`SlotKek`], and [`LocalBlobStore`], strictly
//!   isolated from Per-File Slot Seal (`LMSL`) even under an identical [`SlotKek`].

use core::mem::{align_of, offset_of, size_of};
use std::fmt;

use liminika_core::{
    CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_SNAPSHOT, CONTAINER_PROFILE_TRACE, ContainerView,
    SECTION_KIND_CONTENT_HASH, SectionInput,
};
use liminika_liminal::{LACUNA_CODE_UNDEFINED, ShadowStatus, Unclassified};

use crate::blueprint::RootDomain;
use crate::clock::WallClockSec;
use crate::framing::{
    FramingReject, MAX_SEAL_HEADER_BYTES, SealFramePolicy, SigScheme, classify_seal_frame,
};
use crate::integrity_codec::{
    IntegrityError, IntegrityPolicy, seal_container_sections_with_port,
    verify_container_integrity_with_port,
};
use crate::ports::{
    CryptoError, HashAlgorithm, LocalBlobStore, SignatureVerifier, SlotKek, StateSealCipher,
    StorageError, TempNonceSource, ct_eq_32, ct_is_zero_32,
};
use crate::state_store::{ScrubBytesGuard, ScrubVecGuard, scrub_bytes, scrub_vec_capacity};

/// Layer-local `Trace` section ID `0x0400`: `64 B` canonical LE `TraceHeader`.
pub const SECTION_TRACE_HEADER: u16 = 0x0400;
/// Layer-local `Trace` section ID `0x0401`: packed `N * 64 B` [`ShadowTraceRecord`] array.
pub const SECTION_TRACE_RECORDS: u16 = 0x0401;
/// Layer-local `Trace` section ID `0x0402`: packed `M * 32 B` [`IngressSkeletonEntry`] array.
pub const SECTION_TRACE_INGRESS_SKELETON: u16 = 0x0402;

/// Exact wire byte size of [`ShadowTraceRecord`] (`64 B`, naturally 8-byte aligned).
pub const SHADOW_TRACE_RECORD_BYTES: usize = 64;
/// Exact wire byte size of naturally 8-byte-aligned Level-1 `TraceHeader` (`64 B`).
pub const TRACE_HEADER_BYTES: usize = 64;
/// Exact wire byte size of [`IngressSkeletonEntry`] (`32 B`).
pub const INGRESS_SKELETON_ENTRY_BYTES: usize = 32;
/// Sentinel slot value indicating no branch or no diverged parent (`0xFF`).
pub const TRACE_NO_SLOT: u8 = 0xFF;

/// Current Level-1 `TraceHeader` schema version (`1`).
pub const TRACE_HEADER_SCHEMA_V1: u16 = 1;
/// Hard ceiling on records carried in one Level-1 trace bundle (`4,096`).
pub const MAX_LEVEL1_TRACE_RECORDS: usize = 4_096;
/// Hard ceiling on ingress skeleton entries carried in one Level-1 trace bundle (`4,096`).
pub const MAX_LEVEL1_INGRESS_ENTRIES: usize = 4_096;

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

/// Independent 4-byte magic for Level-2 AEAD sealed replay snapshots (`b"LMR2"`), strictly
/// disjoint from Per-File Slot Seal (`b"LMSL"`).
pub const LMR2_MAGIC: [u8; 4] = *b"LMR2";
/// Active Level-2 `LMR2` outer envelope format version (`1`).
pub const LMR2_FORMAT_VERSION_V1: u16 = 1;
/// Active Level-2 `LMR2` AEAD seal scheme (`1 = XChaCha20-Poly1305`).
pub const LMR2_SEAL_SCHEME_XCHACHA20_POLY1305: u16 = 1;
/// Exact wire byte size of the naturally 8-byte-aligned `LMR2` plaintext header (`160 B`).
pub const LMR2_HEADER_BYTES: usize = 160;
/// Detached Poly1305 authentication tag byte length (`16 B`).
pub const LMR2_TAG_BYTES: usize = 16;
/// Fixed 4 KiB payload bucket alignment granularity for Level-2 replay snapshots (`4,096 B`).
pub const LMR2_BUCKET_ALIGNMENT: usize = 4_096;
/// Hard ceiling on Level-2 ciphertext bucket bytes (`4 MiB`).
pub const LMR2_MAX_BUCKET_BYTES: usize = 4 * 1024 * 1024;
/// Hard ceiling on total Level-2 `LMR2` envelope bytes.
pub const LMR2_MAX_ENVELOPE_BYTES: u64 =
    (LMR2_HEADER_BYTES + LMR2_MAX_BUCKET_BYTES + LMR2_TAG_BYTES) as u64;
/// Current Level-2 inner plaintext payload schema version (`1`).
pub const LMR2_INNER_SCHEMA_V1: u16 = 1;
/// Fixed header bytes inside Level-2 inner plaintext (`12 B`).
const LMR2_INNER_HEADER_BYTES: usize = 12;

/// Domain separator for Level-2 `LMR2` DEK-wrap AEAD associated data (`21 B`).
pub const DOMAIN_REPLAY_L2_KW_AAD: &[u8] = b"LMNK-V1-REPLAY-L2-KW\0";
/// Domain separator for Level-2 `LMR2` payload AEAD associated data (`18 B`).
pub const DOMAIN_REPLAY_L2_PAYLOAD_AAD: &[u8] = b"LMNK-V1-REPLAY-L2\0";

const LMR2_KW_AAD_BYTES: usize = 21 + 2 + 2 + 4 + 32;
const LMR2_PAYLOAD_AAD_BYTES: usize = 18 + LMR2_HEADER_BYTES;

/// Structured fail-closed error returned by `Trace` and Level-1/Level-2 replay codecs (`Copy`,
/// zero `String` payloads, audited under `EA-04-1`).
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
    /// Backing [`LocalBlobStore`] path guard, limit, or I/O failure.
    Storage(StorageError),
    /// Level-2 `LMR2` outer envelope failed magic, size, bucket alignment, or reserved-byte checks.
    MalformedEnvelope,
    /// Level-2 `LMR2` format version is unsupported.
    UnsupportedFormatVersion(u16),
    /// Level-2 `LMR2` seal scheme is unsupported (`Lacuna::Exterior` future PQ or fork band).
    UnsupportedSealScheme(u16),
    /// Level-2 `LMR2` seal scheme fell below the caller's `min_seal_scheme` floor.
    SealSchemeDowngrade {
        /// Minimum acceptable scheme identifier configured by caller policy.
        min_required: u16,
        /// Lower scheme identifier observed on the wire.
        found: u16,
    },
    /// Level-2 DEK unwrap failed under the supplied [`SlotKek`].
    KeyUnwrapFailed,
    /// Level-2 payload AEAD authentication or zero-padding verification failed.
    AuthenticationFailed,
    /// Record, ingress, or Level-2 snapshot byte ceiling was exceeded.
    LimitExceeded,
    /// Requested Level-2 replay blob was not present in [`LocalBlobStore`].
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
            Self::MalformedEnvelope => f.write_str("malformed LMR2 replay snapshot envelope"),
            Self::UnsupportedFormatVersion(v) => {
                write!(f, "unsupported LMR2 format version {v}")
            }
            Self::UnsupportedSealScheme(s) => write!(f, "unsupported LMR2 seal scheme {s}"),
            Self::SealSchemeDowngrade {
                min_required,
                found,
            } => write!(
                f,
                "LMR2 seal scheme downgrade rejected: found {found} < min {min_required}"
            ),
            Self::KeyUnwrapFailed => f.write_str("LMR2 DEK unwrap failed"),
            Self::AuthenticationFailed => f.write_str("LMR2 payload authentication failed"),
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
    /// Explicit zero-filled reserved member (`0`, `@42..44`).
    pub reserved_u16: u16,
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
    assert!(offset_of!(ShadowTraceRecord, reserved_u16) == 42);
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

struct HashOnlySigVerifier;

impl SignatureVerifier for HashOnlySigVerifier {
    fn validate_public_key(&self, _scheme: SigScheme, _pubkey: &[u8]) -> Result<(), CryptoError> {
        Err(CryptoError::InvalidKey)
    }

    fn verify_strict(
        &self,
        _scheme: SigScheme,
        _pubkey: &[u8],
        _message: &[u8],
        _signature: &[u8],
    ) -> Result<(), CryptoError> {
        Err(CryptoError::SignatureVerificationFailed)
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
            reserved_u16: 0,
            reserved: [0u8; 20],
        }
    }

    /// Validates all wire, enum, reserved, and `diverged_parent_slot` discriminator invariants.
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
            || self.reserved_u16 != 0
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
        out[42..44].copy_from_slice(&self.reserved_u16.to_le_bytes());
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
            reserved_u16: u16::from_le_bytes([raw[42], raw[43]]),
            reserved,
        };
        rec.validate()?;
        Ok(rec)
    }
}

/// Strongly typed wire discriminant for [`IngressSkeletonEntry::event_kind`] (`0..=5`).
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
}

impl IngressEventKind {
    /// Returns the canonical wire byte code (`0..=5`).
    #[inline(always)]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Parses a wire byte code (`0..=5`) fail-closed.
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
    /// Typed ingress event kind (`0..=5`, `@24`).
    pub event_kind: IngressEventKind,
    /// Conflict intensity in Q0.7 (`0..=127`, `@25`).
    pub conflict_q7: u8,
    /// Recursive hop budget (`1..=16`, `@26`).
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
    /// Validates all wire invariants fail-closed.
    ///
    /// # Errors
    /// Returns [`TraceCodecError::MalformedRecord`] on out-of-range members or non-zero reserve.
    pub const fn validate(&self) -> Result<(), TraceCodecError> {
        if self.conflict_q7 > 127
            || self.hop_budget == 0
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

/// Encodes a public [`Level1TraceBundle`] into a BLAKE3-sealed `LMNK` container
/// (`CONTAINER_PROFILE_TRACE = 3`, `CONTAINER_FLAG_SNAPSHOT`, `timestamp_epoch_sec == 0`).
///
/// # Errors
/// Returns [`TraceCodecError`] if ceilings or record validation fail or sealing errors.
pub fn encode_level1_trace_container(
    bundle: &Level1TraceBundle,
    cipher: &dyn StateSealCipher,
) -> Result<Vec<u8>, TraceCodecError> {
    if bundle.records.len() > MAX_LEVEL1_TRACE_RECORDS
        || bundle.ingress.len() > MAX_LEVEL1_INGRESS_ENTRIES
    {
        return Err(TraceCodecError::LimitExceeded);
    }

    let mut hdr = [0u8; TRACE_HEADER_BYTES];
    hdr[0..2].copy_from_slice(&TRACE_HEADER_SCHEMA_V1.to_le_bytes());
    hdr[2] = 0; // zone_kind = Public
    hdr[3] = 0; // reserved_u8
    hdr[4..8].copy_from_slice(&bundle.public_base_crc32.to_le_bytes());
    hdr[8..12].copy_from_slice(&(bundle.records.len() as u32).to_le_bytes());
    hdr[12..16].copy_from_slice(&(bundle.ingress.len() as u32).to_le_bytes());
    hdr[16..24].copy_from_slice(&bundle.critical_overflow_count.to_le_bytes());
    hdr[24..32].copy_from_slice(&bundle.routine_coalesced_count.to_le_bytes());

    let mut rec_bytes = Vec::with_capacity(bundle.records.len() * SHADOW_TRACE_RECORD_BYTES);
    for rec in &bundle.records {
        rec_bytes.extend_from_slice(&rec.to_le_bytes()?);
    }
    let mut ing_bytes = Vec::with_capacity(bundle.ingress.len() * INGRESS_SKELETON_ENTRY_BYTES);
    for ing in &bundle.ingress {
        ing_bytes.extend_from_slice(&ing.to_le_bytes()?);
    }

    let mut sections: Vec<SectionInput<'_>> = Vec::with_capacity(3);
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

    let sealed = seal_container_sections_with_port(
        CONTAINER_PROFILE_TRACE,
        CONTAINER_FLAG_SNAPSHOT,
        bundle.public_base_crc32,
        WallClockSec::new(0),
        &sections,
        cipher,
        None,
    )?;
    Ok(sealed)
}

/// Verifies and decodes a BLAKE3-sealed Level-1 `LMNK` (`CONTAINER_PROFILE_TRACE = 3`) container.
///
/// # Errors
/// Returns [`TraceCodecError`] on integrity failure, profile/flag/timestamp mismatch, unknown
/// section, or malformed record/header payload.
pub fn decode_level1_trace_container(
    bytes: &[u8],
    cipher: &dyn StateSealCipher,
) -> Result<(Level1TraceBundle, [u8; 32]), TraceCodecError> {
    let report = verify_container_integrity_with_port(
        bytes,
        &IntegrityPolicy::RequireContentHash,
        cipher,
        &HashOnlySigVerifier,
    )?;
    let view = ContainerView::parse(bytes).map_err(|_| TraceCodecError::InvalidContainer)?;
    let ch = view.header();
    if ch.profile_kind != CONTAINER_PROFILE_TRACE
        || ch.timestamp_epoch_sec != 0
        || (ch.container_flags & CONTAINER_FLAG_LOCAL) != 0
        || (ch.container_flags & CONTAINER_FLAG_SNAPSHOT) == 0
    {
        return Err(TraceCodecError::InvalidContainer);
    }

    let mut hdr_slice: Option<&[u8]> = None;
    let mut rec_slice: Option<&[u8]> = None;
    let mut ing_slice: Option<&[u8]> = None;
    for i in 0..view.section_count() {
        let Some((entry, payload)) = view.section_at(i) else {
            return Err(TraceCodecError::InvalidContainer);
        };
        match entry.kind {
            SECTION_TRACE_HEADER => hdr_slice = Some(payload),
            SECTION_TRACE_RECORDS => rec_slice = Some(payload),
            SECTION_TRACE_INGRESS_SKELETON => ing_slice = Some(payload),
            SECTION_KIND_CONTENT_HASH => {}
            _ => return Err(TraceCodecError::InvalidContainer),
        }
    }

    let hdr = hdr_slice.ok_or(TraceCodecError::InvalidContainer)?;
    if hdr.len() != TRACE_HEADER_BYTES {
        return Err(TraceCodecError::InvalidContainer);
    }
    let schema = u16::from_le_bytes([hdr[0], hdr[1]]);
    let zone_kind = hdr[2];
    let reserved_u8 = hdr[3];
    if schema != TRACE_HEADER_SCHEMA_V1
        || zone_kind != 0
        || reserved_u8 != 0
        || hdr[32..64] != [0u8; 32]
    {
        return Err(TraceCodecError::InvalidContainer);
    }
    let public_base_crc32 = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if public_base_crc32 != ch.topology_crc32 {
        return Err(TraceCodecError::InvalidContainer);
    }
    let rec_count = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let ing_count = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    if rec_count > MAX_LEVEL1_TRACE_RECORDS || ing_count > MAX_LEVEL1_INGRESS_ENTRIES {
        return Err(TraceCodecError::LimitExceeded);
    }
    let critical_overflow_count = u64::from_le_bytes([
        hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
    ]);
    let routine_coalesced_count = u64::from_le_bytes([
        hdr[24], hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31],
    ]);

    // Validate exact backing slice presence and byte length strictly BEFORE allocating
    // `Vec::with_capacity` (R0-D8(3) anti-OOM amplification guard).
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

    Ok((
        Level1TraceBundle {
            public_base_crc32,
            critical_overflow_count,
            routine_coalesced_count,
            records,
            ingress,
        },
        report.computed_hash,
    ))
}

// ============================================================================
// Level-2 Independent `LMR2` Two-Tier DEK-Wrap AEAD Sealed Replay Snapshot
// ============================================================================

struct Lmr2Dek {
    bytes: [u8; 32],
}

impl Lmr2Dek {
    fn generate(nonce_source: &dyn TempNonceSource) -> Result<Self, TraceCodecError> {
        let mut raw = nonce_source.next_random_32()?;
        if ct_is_zero_32(&raw) {
            scrub_bytes(&mut raw);
            return Err(TraceCodecError::Crypto(CryptoError::RngFailed));
        }
        let dek = Self { bytes: raw };
        scrub_bytes(&mut raw);
        Ok(dek)
    }

    fn from_unwrapped_zeroizing(raw: &mut [u8; 32]) -> Result<Self, TraceCodecError> {
        if ct_is_zero_32(raw) {
            scrub_bytes(raw);
            return Err(TraceCodecError::KeyUnwrapFailed);
        }
        let dek = Self { bytes: *raw };
        scrub_bytes(raw);
        Ok(dek)
    }

    #[inline(always)]
    const fn as_bytes(&self) -> &[u8; 32] {
        &self.bytes
    }
}

impl Drop for Lmr2Dek {
    fn drop(&mut self) {
        scrub_bytes(&mut self.bytes);
    }
}

/// Parsed `160 B` naturally 8-byte-aligned `LMR2` plaintext outer header (zero host paths, zero
/// wall-clock timestamps, strictly disjoint from `LMSL`).
///
/// Wire layout (`160 B`, self-framed for PQ expansion):
/// - `@0..4`: `b"LMR2"`
/// - `@4..6`: `format_version: u16` (`1`)
/// - `@6..8`: `seal_scheme_id: u16` (`1 = XChaCha20-Poly1305`)
/// - `@8..10`: `header_bytes: u16` (`160`, `% 8 == 0`, `<= 8,192`)
/// - `@10..12`: `flags: u16` (`0`)
/// - `@12..16`: `bucket_len: u32`
/// - `@16..20`: `public_base_crc32: u32`
/// - `@20..24`: `reserved_u32: u32` (`0`)
/// - `@24..56`: `level1_blake3: [u8; 32]`
/// - `@56..80`: `kw_nonce: [u8; 24]`
/// - `@80..128`: `kw_ct_and_tag: [u8; 48]`
/// - `@128..152`: `payload_nonce: [u8; 24]`
/// - `@152..160`: `reserved: [u8; 8]` (`[0; 8]`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lmr2Header {
    /// Outer envelope format version (`1`).
    pub format_version: u16,
    /// AEAD seal scheme identifier (`1 = XChaCha20-Poly1305`).
    pub seal_scheme_id: u16,
    /// Self-framed outer plaintext header byte length (`160` for `seal_scheme_id == 1`).
    pub header_bytes: u16,
    /// Reserved outer header flags (`0`).
    pub flags: u16,
    /// Ciphertext bucket length (positive multiple of `4,096 B`).
    pub bucket_len: u32,
    /// Bound topology `public_base_crc32`.
    pub public_base_crc32: u32,
    /// Bound Level-1 `LMNK` trace container BLAKE3 digest.
    pub level1_blake3: [u8; 32],
    /// 192-bit nonce for DEK wrap under `SlotKek`.
    pub kw_nonce: [u8; 24],
    /// `32 B` wrapped DEK + `16 B` Poly1305 authentication tag.
    pub kw_ct_and_tag: [u8; 48],
    /// 192-bit nonce for 4 KiB payload bucket AEAD under DEK.
    pub payload_nonce: [u8; 24],
}

impl Lmr2Header {
    /// Serializes this header into its exact `160 B` canonical little-endian wire layout.
    #[must_use]
    pub fn encode(&self) -> [u8; LMR2_HEADER_BYTES] {
        let mut out = [0u8; LMR2_HEADER_BYTES];
        out[0..4].copy_from_slice(&LMR2_MAGIC);
        out[4..6].copy_from_slice(&self.format_version.to_le_bytes());
        out[6..8].copy_from_slice(&self.seal_scheme_id.to_le_bytes());
        out[8..10].copy_from_slice(&self.header_bytes.to_le_bytes());
        out[10..12].copy_from_slice(&self.flags.to_le_bytes());
        out[12..16].copy_from_slice(&self.bucket_len.to_le_bytes());
        out[16..20].copy_from_slice(&self.public_base_crc32.to_le_bytes());
        // @20..24 reserved_u32 == 0
        out[24..56].copy_from_slice(&self.level1_blake3);
        out[56..80].copy_from_slice(&self.kw_nonce);
        out[80..128].copy_from_slice(&self.kw_ct_and_tag);
        out[128..152].copy_from_slice(&self.payload_nonce);
        // @152..160 reserved == [0; 8]
        out
    }

    /// Parses and structurally validates a self-framed `160 B` `LMR2` header fail-closed.
    ///
    /// # Errors
    /// Returns [`TraceCodecError`] on magic mismatch, unsupported version/scheme, invalid
    /// `header_bytes`/`flags`, misaligned bucket length, zero nonce, or non-zero reserved tail.
    pub fn decode(raw: &[u8]) -> Result<Self, TraceCodecError> {
        if raw.len() < 16 || raw[0..4] != LMR2_MAGIC {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        let format_version = u16::from_le_bytes([raw[4], raw[5]]);
        if format_version != LMR2_FORMAT_VERSION_V1 {
            return Err(TraceCodecError::UnsupportedFormatVersion(format_version));
        }
        let seal_scheme_id = u16::from_le_bytes([raw[6], raw[7]]);
        if seal_scheme_id == 0 {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        let header_bytes = u16::from_le_bytes([raw[8], raw[9]]);
        let header_usize = usize::from(header_bytes);
        if !(16..=MAX_SEAL_HEADER_BYTES).contains(&header_usize)
            || !header_usize.is_multiple_of(8)
            || raw.len() < header_usize
        {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        let flags = u16::from_le_bytes([raw[10], raw[11]]);
        if flags != 0 {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        if seal_scheme_id != LMR2_SEAL_SCHEME_XCHACHA20_POLY1305 {
            return Err(TraceCodecError::UnsupportedSealScheme(seal_scheme_id));
        }
        if header_usize != LMR2_HEADER_BYTES {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        let bucket_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let bucket_usize = bucket_len as usize;
        if bucket_usize < LMR2_BUCKET_ALIGNMENT
            || !bucket_usize.is_multiple_of(LMR2_BUCKET_ALIGNMENT)
            || bucket_usize > LMR2_MAX_BUCKET_BYTES
        {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        let public_base_crc32 = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        if raw[20..24] != [0u8; 4] || raw[152..160] != [0u8; 8] {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        let mut level1_blake3 = [0u8; 32];
        level1_blake3.copy_from_slice(&raw[24..56]);
        let mut kw_nonce = [0u8; 24];
        kw_nonce.copy_from_slice(&raw[56..80]);
        let mut kw_ct_and_tag = [0u8; 48];
        kw_ct_and_tag.copy_from_slice(&raw[80..128]);
        let mut payload_nonce = [0u8; 24];
        payload_nonce.copy_from_slice(&raw[128..152]);
        if kw_nonce == [0u8; 24] || payload_nonce == [0u8; 24] {
            return Err(TraceCodecError::MalformedEnvelope);
        }
        Ok(Self {
            format_version,
            seal_scheme_id,
            header_bytes,
            flags,
            bucket_len,
            public_base_crc32,
            level1_blake3,
            kw_nonce,
            kw_ct_and_tag,
            payload_nonce,
        })
    }
}

/// Move-only, redacted, zero-scrubbing Level-2 decrypted replay snapshot (`EA-04`).
///
/// ```compile_fail,E0599
/// use liminika_codec::ConfinedReplaySnapshot;
///
/// fn cannot_clone(snap: ConfinedReplaySnapshot) {
///     let _ = snap.clone();
/// }
/// ```
pub struct ConfinedReplaySnapshot {
    public_base_crc32: u32,
    level1_blake3: [u8; 32],
    confined_records: Vec<ShadowTraceRecord>,
    opaque_payload: Vec<u8>,
}

impl ConfinedReplaySnapshot {
    /// Returns the authenticated topology `public_base_crc32`.
    #[inline(always)]
    #[must_use]
    pub const fn public_base_crc32(&self) -> u32 {
        self.public_base_crc32
    }

    /// Returns the authenticated Level-1 trace container BLAKE3 digest.
    #[inline(always)]
    #[must_use]
    pub const fn level1_blake3(&self) -> [u8; 32] {
        self.level1_blake3
    }

    /// Returns the number of decrypted confined [`ShadowTraceRecord`] entries.
    #[inline(always)]
    #[must_use]
    pub fn confined_record_count(&self) -> usize {
        self.confined_records.len()
    }

    /// Returns the decrypted confined [`ShadowTraceRecord`] at `index` (copying fixed `64 B` POD).
    #[inline(always)]
    #[must_use]
    pub fn confined_record_at(&self, index: usize) -> Option<ShadowTraceRecord> {
        self.confined_records.get(index).copied()
    }

    /// Returns the byte length of the decrypted confined opaque replay payload.
    #[inline(always)]
    #[must_use]
    pub fn opaque_payload_len(&self) -> usize {
        self.opaque_payload.len()
    }

    /// Verifies in constant time that the decrypted opaque payload's BLAKE3 digest equals
    /// `expected_blake3` without returning raw secret bytes across the API boundary.
    #[must_use]
    pub fn verify_opaque_payload_digest(
        &self,
        cipher: &dyn StateSealCipher,
        expected_blake3: &[u8; 32],
    ) -> bool {
        let actual = cipher.digest_chunks(HashAlgorithm::Blake3, &[&self.opaque_payload]);
        ct_eq_32(&actual, expected_blake3)
    }

    /// Deterministically zeroes all sensitive payload and record memory across full capacity.
    pub fn zero_scrub(&mut self) {
        for rec in &mut self.confined_records {
            *rec = ShadowTraceRecord::empty();
        }
        self.confined_records.clear();
        scrub_vec_capacity(&mut self.opaque_payload);
        scrub_bytes(&mut self.level1_blake3);
        self.public_base_crc32 = 0;
    }
}

impl fmt::Debug for ConfinedReplaySnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConfinedReplaySnapshot([REDACTED])")
    }
}

impl Drop for ConfinedReplaySnapshot {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

fn build_lmr2_kw_aad(
    format_version: u16,
    seal_scheme_id: u16,
    public_base_crc32: u32,
    level1_blake3: &[u8; 32],
) -> [u8; LMR2_KW_AAD_BYTES] {
    let mut aad = [0u8; LMR2_KW_AAD_BYTES];
    aad[0..21].copy_from_slice(DOMAIN_REPLAY_L2_KW_AAD);
    aad[21..23].copy_from_slice(&format_version.to_le_bytes());
    aad[23..25].copy_from_slice(&seal_scheme_id.to_le_bytes());
    aad[25..29].copy_from_slice(&public_base_crc32.to_le_bytes());
    aad[29..61].copy_from_slice(level1_blake3);
    aad
}

fn build_lmr2_payload_aad(header_raw: &[u8; LMR2_HEADER_BYTES]) -> [u8; LMR2_PAYLOAD_AAD_BYTES] {
    let mut aad = [0u8; LMR2_PAYLOAD_AAD_BYTES];
    aad[0..18].copy_from_slice(DOMAIN_REPLAY_L2_PAYLOAD_AAD);
    aad[18..LMR2_PAYLOAD_AAD_BYTES].copy_from_slice(header_raw);
    aad
}

/// Borrowed Level-2 replay snapshot payload and binding inputs passed to
/// [`seal_level2_replay_snapshot`] and [`store_level2_replay_blob`].
#[derive(Debug, Clone, Copy)]
pub struct Level2ReplayPayload<'a> {
    /// Bound topology `public_base_crc32`.
    pub public_base_crc32: u32,
    /// Bound Level-1 `LMNK` trace container BLAKE3 digest.
    pub level1_blake3: [u8; 32],
    /// Confined [`ShadowTraceRecord`] slice to seal inside the encrypted bucket.
    pub confined_records: &'a [ShadowTraceRecord],
    /// Optional confined opaque snapshot bytes (e.g., encrypted ingress state).
    pub opaque_payload: &'a [u8],
}

/// Seals a Level-2 confined replay snapshot into an independent-magic `LMR2` two-tier DEK-wrap
/// 4 KiB padded AEAD envelope.
///
/// # Errors
/// Returns [`TraceCodecError`] on record/ceiling validation failure, RNG error, or AEAD failure.
pub fn seal_level2_replay_snapshot(
    payload: &Level2ReplayPayload<'_>,
    kek: &SlotKek,
    cipher: &dyn StateSealCipher,
    nonce_source: &dyn TempNonceSource,
) -> Result<Vec<u8>, TraceCodecError> {
    let public_base_crc32 = payload.public_base_crc32;
    let level1_blake3 = payload.level1_blake3;
    let confined_records = payload.confined_records;
    let opaque_payload = payload.opaque_payload;
    if confined_records.len() > MAX_LEVEL1_TRACE_RECORDS {
        return Err(TraceCodecError::LimitExceeded);
    }
    let rec_bytes_len = confined_records
        .len()
        .checked_mul(SHADOW_TRACE_RECORD_BYTES)
        .ok_or(TraceCodecError::LimitExceeded)?;
    let inner_len = LMR2_INNER_HEADER_BYTES
        .checked_add(rec_bytes_len)
        .and_then(|v| v.checked_add(opaque_payload.len()))
        .ok_or(TraceCodecError::LimitExceeded)?;
    let raw_framed = inner_len
        .checked_add(4)
        .ok_or(TraceCodecError::LimitExceeded)?;
    let bucket_len = raw_framed
        .div_ceil(LMR2_BUCKET_ALIGNMENT)
        .checked_mul(LMR2_BUCKET_ALIGNMENT)
        .ok_or(TraceCodecError::LimitExceeded)?;
    if bucket_len > LMR2_MAX_BUCKET_BYTES {
        return Err(TraceCodecError::LimitExceeded);
    }

    let dek = Lmr2Dek::generate(nonce_source)?;
    let kw_nonce = nonce_source.next_nonce_24()?;
    let payload_nonce = nonce_source.next_nonce_24()?;
    if kw_nonce == [0u8; 24] || payload_nonce == [0u8; 24] {
        return Err(TraceCodecError::Crypto(CryptoError::RngFailed));
    }

    let kw_aad = build_lmr2_kw_aad(
        LMR2_FORMAT_VERSION_V1,
        LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
        public_base_crc32,
        &level1_blake3,
    );
    let mut kw_ct = ScrubBytesGuard::new(*dek.as_bytes());
    let kw_tag = cipher
        .seal_aead_in_place(kek.as_bytes(), &kw_nonce, &kw_aad, kw_ct.as_mut_array())
        .map_err(TraceCodecError::Crypto)?;
    let mut kw_ct_and_tag = [0u8; 48];
    kw_ct_and_tag[0..32].copy_from_slice(kw_ct.as_slice());
    kw_ct_and_tag[32..48].copy_from_slice(&kw_tag);

    let header = Lmr2Header {
        format_version: LMR2_FORMAT_VERSION_V1,
        seal_scheme_id: LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
        header_bytes: LMR2_HEADER_BYTES as u16,
        flags: 0,
        bucket_len: bucket_len as u32,
        public_base_crc32,
        level1_blake3,
        kw_nonce,
        kw_ct_and_tag,
        payload_nonce,
    };
    let header_raw = header.encode();
    let payload_aad = build_lmr2_payload_aad(&header_raw);

    let mut bucket = ScrubVecGuard::zeroed(bucket_len);
    bucket[0..4].copy_from_slice(&(inner_len as u32).to_le_bytes());
    let mut cursor = 4usize;
    bucket[cursor..cursor + 2].copy_from_slice(&LMR2_INNER_SCHEMA_V1.to_le_bytes());
    bucket[cursor + 2..cursor + 4].copy_from_slice(&0u16.to_le_bytes());
    bucket[cursor + 4..cursor + 8].copy_from_slice(&(confined_records.len() as u32).to_le_bytes());
    bucket[cursor + 8..cursor + 12].copy_from_slice(&(opaque_payload.len() as u32).to_le_bytes());
    cursor += LMR2_INNER_HEADER_BYTES;
    for rec in confined_records {
        let encoded = ScrubBytesGuard::new(rec.to_le_bytes()?);
        bucket[cursor..cursor + SHADOW_TRACE_RECORD_BYTES].copy_from_slice(encoded.as_slice());
        cursor += SHADOW_TRACE_RECORD_BYTES;
    }
    bucket[cursor..cursor + opaque_payload.len()].copy_from_slice(opaque_payload);

    let tag = cipher
        .seal_aead_in_place(dek.as_bytes(), &payload_nonce, &payload_aad, &mut bucket)
        .map_err(TraceCodecError::Crypto)?;

    let mut out = Vec::with_capacity(LMR2_HEADER_BYTES + bucket_len + LMR2_TAG_BYTES);
    out.extend_from_slice(&header_raw);
    out.extend_from_slice(&bucket);
    out.extend_from_slice(&tag);
    Ok(out)
}

/// Verifies and decrypts a Level-2 `LMR2` replay snapshot under `kek` and `min_seal_scheme`
/// through the single `framing::classify_seal_frame` gate, scrubbing all temporary plaintext
/// buffers on any failure.
///
/// # Errors
/// Returns [`TraceCodecError`] on framing mismatch, scheme downgrade, unsupported future PQ or
/// fork scheme, cross-format `LMSL` rejection, DEK unwrap failure, AEAD authentication failure,
/// non-zero bucket padding, or malformed inner payload.
pub fn unseal_level2_replay_snapshot(
    envelope_bytes: &[u8],
    min_seal_scheme: u16,
    kek: &SlotKek,
    cipher: &dyn StateSealCipher,
) -> Result<ConfinedReplaySnapshot, TraceCodecError> {
    if (envelope_bytes.len() as u64) > LMR2_MAX_ENVELOPE_BYTES {
        return Err(TraceCodecError::LimitExceeded);
    }
    let frame = classify_seal_frame(
        Unclassified::new(envelope_bytes),
        SealFramePolicy {
            magic: LMR2_MAGIC,
            expected_version: LMR2_FORMAT_VERSION_V1,
            active_scheme: LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
            active_header_bytes: LMR2_HEADER_BYTES,
            header_bytes_offset: 8,
            flags_offset: Some(10),
            min_seal_scheme,
            bucket_alignment: LMR2_BUCKET_ALIGNMENT,
            max_bucket_bytes: LMR2_MAX_BUCKET_BYTES,
            tag_bytes: LMR2_TAG_BYTES,
        },
    )
    .map_err(|rej| match rej {
        FramingReject::UnsupportedVersion(v) => TraceCodecError::UnsupportedFormatVersion(v),
        FramingReject::SchemeDowngrade {
            min_required,
            found,
        } => TraceCodecError::SealSchemeDowngrade {
            min_required,
            found,
        },
        FramingReject::UnsupportedScheme(s) => TraceCodecError::UnsupportedSealScheme(s),
        FramingReject::Malformed
        | FramingReject::MissingRequired
        | FramingReject::KeySchemeMismatch { .. } => TraceCodecError::MalformedEnvelope,
    })?
    .into_inner();
    let header = Lmr2Header::decode(frame.header)?;

    let kw_aad = build_lmr2_kw_aad(
        header.format_version,
        header.seal_scheme_id,
        header.public_base_crc32,
        &header.level1_blake3,
    );
    let mut kw_buf = ScrubBytesGuard::zeroed();
    kw_buf
        .as_mut_array()
        .copy_from_slice(&header.kw_ct_and_tag[0..32]);
    let mut kw_tag = [0u8; 16];
    kw_tag.copy_from_slice(&header.kw_ct_and_tag[32..48]);
    if cipher
        .open_aead_in_place(
            kek.as_bytes(),
            &header.kw_nonce,
            &kw_aad,
            kw_buf.as_mut_array(),
            &kw_tag,
        )
        .is_err()
    {
        return Err(TraceCodecError::KeyUnwrapFailed);
    }
    let dek = Lmr2Dek::from_unwrapped_zeroizing(kw_buf.as_mut_array())?;

    let mut header_raw = [0u8; LMR2_HEADER_BYTES];
    header_raw.copy_from_slice(frame.header);
    let payload_aad = build_lmr2_payload_aad(&header_raw);

    let mut bucket = ScrubVecGuard::from_slice(frame.bucket);
    let mut payload_tag = [0u8; 16];
    payload_tag.copy_from_slice(frame.tag);

    if cipher
        .open_aead_in_place(
            dek.as_bytes(),
            &header.payload_nonce,
            &payload_aad,
            &mut bucket,
            &payload_tag,
        )
        .is_err()
    {
        return Err(TraceCodecError::AuthenticationFailed);
    }

    let inner_len = u32::from_le_bytes([bucket[0], bucket[1], bucket[2], bucket[3]]) as usize;
    let payload_end = match 4usize.checked_add(inner_len) {
        Some(end) if inner_len >= LMR2_INNER_HEADER_BYTES && end <= bucket.len() => end,
        _ => return Err(TraceCodecError::AuthenticationFailed),
    };
    if bucket[payload_end..].iter().any(|&b| b != 0) {
        return Err(TraceCodecError::AuthenticationFailed);
    }

    let (rec_count, opaque_len) = {
        let inner = &bucket[4..payload_end];
        let schema = u16::from_le_bytes([inner[0], inner[1]]);
        let res = u16::from_le_bytes([inner[2], inner[3]]);
        let rec_count = u32::from_le_bytes([inner[4], inner[5], inner[6], inner[7]]) as usize;
        let opaque_len = u32::from_le_bytes([inner[8], inner[9], inner[10], inner[11]]) as usize;
        let expected_inner = rec_count
            .checked_mul(SHADOW_TRACE_RECORD_BYTES)
            .and_then(|v| v.checked_add(LMR2_INNER_HEADER_BYTES))
            .and_then(|v| v.checked_add(opaque_len));
        if schema != LMR2_INNER_SCHEMA_V1
            || res != 0
            || rec_count > MAX_LEVEL1_TRACE_RECORDS
            || expected_inner != Some(inner.len())
        {
            return Err(TraceCodecError::MalformedRecord);
        }
        (rec_count, opaque_len)
    };

    struct ScrubRecordsGuard(Vec<ShadowTraceRecord>);
    impl Drop for ScrubRecordsGuard {
        fn drop(&mut self) {
            for rec in &mut self.0 {
                *rec = ShadowTraceRecord::empty();
            }
            self.0.clear();
        }
    }

    let mut confined_records = ScrubRecordsGuard(Vec::with_capacity(rec_count));
    let mut cursor = 4 + LMR2_INNER_HEADER_BYTES;
    for _ in 0..rec_count {
        let rec =
            ShadowTraceRecord::from_le_bytes(&bucket[cursor..cursor + SHADOW_TRACE_RECORD_BYTES])?;
        confined_records.0.push(rec);
        cursor += SHADOW_TRACE_RECORD_BYTES;
    }

    // In-place shift avoids a second multi-MiB copy while scrubbing trailing bytes immediately.
    bucket.copy_within(cursor..cursor + opaque_len, 0);
    scrub_bytes(&mut bucket[opaque_len..]);
    bucket.truncate(opaque_len);
    let opaque_payload = bucket.into_inner();
    let records = core::mem::take(&mut confined_records.0);

    Ok(ConfinedReplaySnapshot {
        public_base_crc32: header.public_base_crc32,
        level1_blake3: header.level1_blake3,
        confined_records: records,
        opaque_payload,
    })
}

/// Seals and persists a Level-2 `LMR2` replay snapshot via [`LocalBlobStore`] (owner-only ACL +
/// `PathGuard` enforced by the physical realization).
///
/// # Errors
/// Returns [`TraceCodecError`] on sealing or backing-store failure.
pub fn store_level2_replay_blob(
    store: &dyn LocalBlobStore,
    key: &str,
    payload: &Level2ReplayPayload<'_>,
    kek: &SlotKek,
    cipher: &dyn StateSealCipher,
    nonce_source: &dyn TempNonceSource,
) -> Result<usize, TraceCodecError> {
    let sealed = seal_level2_replay_snapshot(payload, kek, cipher, nonce_source)?;
    let len = sealed.len();
    store.put_blob(key, &sealed)?;
    Ok(len)
}

/// Loads, verifies binding against `(expected_public_base_crc32, expected_level1_blake3)`, and
/// decrypts a Level-2 `LMR2` replay snapshot from [`LocalBlobStore`].
///
/// # Errors
/// Returns [`TraceCodecError`] if the blob is missing, fails AEAD/framing verification, or does
/// not match the expected Level-1 binding.
pub fn load_level2_replay_blob(
    store: &dyn LocalBlobStore,
    key: &str,
    expected_public_base_crc32: u32,
    expected_level1_blake3: [u8; 32],
    kek: &SlotKek,
    cipher: &dyn StateSealCipher,
) -> Result<ConfinedReplaySnapshot, TraceCodecError> {
    let Some(raw_bytes) = store.get_blob(key, LMR2_MAX_ENVELOPE_BYTES)? else {
        return Err(TraceCodecError::MissingBlob);
    };
    let raw = ScrubVecGuard::new(raw_bytes);
    let snap =
        unseal_level2_replay_snapshot(&raw, LMR2_SEAL_SCHEME_XCHACHA20_POLY1305, kek, cipher)?;
    drop(raw);
    if snap.public_base_crc32 != expected_public_base_crc32
        || !ct_eq_32(&snap.level1_blake3, &expected_level1_blake3)
    {
        return Err(TraceCodecError::BindingMismatch);
    }
    Ok(snap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ports::{CounterNonceSource, MemoryBlobStore, SlotKeyRing};
    use crate::seal::{SlotId, seal_slot_bytes, unseal_slot_bytes};

    /// Pure deterministic test-only cipher implementing `StateSealCipher` for `R1` codec unit tests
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

    impl StateSealCipher for TestTraceCipher {
        fn digest(&self, algo: HashAlgorithm, data: &[u8]) -> [u8; 32] {
            self.digest_chunks(algo, &[data])
        }

        fn digest_chunks(&self, _alg: HashAlgorithm, chunks: &[&[u8]]) -> [u8; 32] {
            let mut out = [0u8; 32];
            for (lane, dst) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let mut h =
                    0x517c_c1b7_2722_0a95u64.wrapping_add((lane as u64).wrapping_mul(0x9e37));
                for c in chunks {
                    h = fnv_mix(h, c);
                    h = fnv_mix(h, &(c.len() as u64).to_le_bytes());
                }
                dst.copy_from_slice(&h.to_le_bytes());
            }
            out
        }

        fn seal_aead_in_place(
            &self,
            key: &[u8; 32],
            nonce: &[u8; 24],
            aad: &[u8],
            buffer: &mut [u8],
        ) -> Result<[u8; 16], CryptoError> {
            let ks_seed = self.digest_chunks(HashAlgorithm::Blake3, &[b"KS", key, nonce]);
            for (i, b) in buffer.iter_mut().enumerate() {
                let mask = ks_seed[i % 32] ^ ((i.wrapping_mul(31)) as u8);
                *b ^= mask;
            }
            let mac = self.digest_chunks(HashAlgorithm::Blake3, &[b"MAC", key, nonce, aad, buffer]);
            let mut tag = [0u8; 16];
            tag.copy_from_slice(&mac[..16]);
            Ok(tag)
        }

        fn open_aead_in_place(
            &self,
            key: &[u8; 32],
            nonce: &[u8; 24],
            aad: &[u8],
            buffer: &mut [u8],
            tag: &[u8; 16],
        ) -> Result<(), CryptoError> {
            let mac = self.digest_chunks(HashAlgorithm::Blake3, &[b"MAC", key, nonce, aad, buffer]);
            if mac[..16] != *tag {
                scrub_bytes(buffer);
                return Err(CryptoError::AeadAuthFailed);
            }
            let ks_seed = self.digest_chunks(HashAlgorithm::Blake3, &[b"KS", key, nonce]);
            for (i, b) in buffer.iter_mut().enumerate() {
                let mask = ks_seed[i % 32] ^ ((i.wrapping_mul(31)) as u8);
                *b ^= mask;
            }
            Ok(())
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

        // Unknown trace_flags bit, reserved_u16 != 0, reserved != 0 must fail closed.
        let mut bad_flags = rec;
        bad_flags.trace_flags = 0x20;
        assert_eq!(bad_flags.validate(), Err(TraceCodecError::MalformedRecord));
        let mut bad_res16 = rec;
        bad_res16.reserved_u16 = 1;
        assert_eq!(bad_res16.validate(), Err(TraceCodecError::MalformedRecord));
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

        // R0-D8(3) OOM amplification guard: forged TraceHeader claiming 4,096 records with absent
        // SECTION_TRACE_RECORDS section MUST fail closed before allocation.
        let mut forged_hdr = [0u8; TRACE_HEADER_BYTES];
        forged_hdr[0..2].copy_from_slice(&TRACE_HEADER_SCHEMA_V1.to_le_bytes());
        forged_hdr[4..8].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        forged_hdr[8..12].copy_from_slice(&(MAX_LEVEL1_TRACE_RECORDS as u32).to_le_bytes());
        let forged_l1 = seal_container_sections_with_port(
            CONTAINER_PROFILE_TRACE,
            CONTAINER_FLAG_SNAPSHOT,
            0x1234_5678,
            WallClockSec::new(0),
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

        // Non-zero reserved bytes in 64 B TraceHeader (@32..64) fail closed.
        let mut bad_res_hdr = [0u8; TRACE_HEADER_BYTES];
        bad_res_hdr[0..2].copy_from_slice(&TRACE_HEADER_SCHEMA_V1.to_le_bytes());
        bad_res_hdr[4..8].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        bad_res_hdr[63] = 1;
        let bad_res_l1 = seal_container_sections_with_port(
            CONTAINER_PROFILE_TRACE,
            CONTAINER_FLAG_SNAPSHOT,
            0x1234_5678,
            WallClockSec::new(0),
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
    }

    #[test]
    fn level2_lmr2_isolates_from_lmsl_under_same_kek_and_fires_all_error_variants() {
        let cipher = TestTraceCipher;
        let nonces = CounterNonceSource::new(100);
        let mut kek_raw_1 = [0xA5u8; 32];
        let mut wrong_raw = [0x5Au8; 32];
        let mut kek_raw_2 = [0xA5u8; 32];
        let kek = SlotKek::from_bytes_zeroizing(&mut kek_raw_1).expect("kek");
        let wrong_kek = SlotKek::from_bytes_zeroizing(&mut wrong_raw).expect("wrong kek");
        let ring = SlotKeyRing::new(
            SlotKek::from_bytes_zeroizing(&mut kek_raw_2).expect("ring kek"),
            None,
        )
        .expect("ring");

        let mut rec = ShadowTraceRecord::empty();
        rec.step_index = 4;
        rec.space_id = 9;
        rec.channel = TraceChannel::Critical.code();
        rec.shadow_status = ShadowStatus::Evaluated.code();
        rec.outcome_lacuna = 1;
        rec.selected_slot = 0;
        let l1_digest = [0x33u8; 32];
        let secret_payload = b"confined-level2-replay-witness";

        let l2_payload = Level2ReplayPayload {
            public_base_crc32: 0xCAFE_BABE,
            level1_blake3: l1_digest,
            confined_records: &[rec],
            opaque_payload: secret_payload,
        };
        let lmr2 =
            seal_level2_replay_snapshot(&l2_payload, &kek, &cipher, &nonces).expect("seal LMR2");

        // Same-KEK cross-format transplant: LMR2 fed to LMSL Slot Seal MUST fail closed.
        assert!(
            unseal_slot_bytes(
                &lmr2,
                SlotId::SlotA,
                [0x77u8; 32],
                crate::seal::SEAL_SCHEME_XCHACHA20_POLY1305,
                &ring,
                &cipher
            )
            .is_err()
        );

        // Same-KEK cross-format transplant: LMSL Slot Seal fed to LMR2 MUST fail closed.
        let lmsl = seal_slot_bytes(
            b"inner-lmnk-placeholder",
            SlotId::SlotA,
            1,
            [0x77u8; 32],
            &ring,
            &cipher,
            &nonces,
        )
        .expect("seal LMSL");
        assert_eq!(
            unseal_level2_replay_snapshot(
                &lmsl,
                LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::MalformedEnvelope
        );

        // Round-trip + redacted Debug + constant-time opaque payload digest verification.
        let snap = unseal_level2_replay_snapshot(
            &lmr2,
            LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
            &kek,
            &cipher,
        )
        .expect("unseal LMR2");
        assert_eq!(format!("{snap:?}"), "ConfinedReplaySnapshot([REDACTED])");
        assert_eq!(snap.public_base_crc32(), 0xCAFE_BABE);
        assert_eq!(snap.level1_blake3(), l1_digest);
        assert_eq!(snap.confined_record_count(), 1);
        assert_eq!(snap.confined_record_at(0), Some(rec));
        assert_eq!(snap.opaque_payload_len(), secret_payload.len());
        let expected_opaque_hash = cipher.digest_chunks(HashAlgorithm::Blake3, &[secret_payload]);
        assert!(snap.verify_opaque_payload_digest(&cipher, &expected_opaque_hash));

        // Scheme downgrade (min_seal_scheme = 2 vs active 1) -> SealSchemeDowngrade.
        assert_eq!(
            unseal_level2_replay_snapshot(&lmr2, 2, &kek, &cipher).unwrap_err(),
            TraceCodecError::SealSchemeDowngrade {
                min_required: 2,
                found: 1,
            }
        );

        // Future PQ expanded header (scheme=2, header_bytes=2048) & fork band (0x8001) -> Exterior
        // UnsupportedSealScheme.
        for ext_scheme in [2u16, 0x8001u16] {
            let mut future = vec![0u8; 2048 + LMR2_BUCKET_ALIGNMENT + LMR2_TAG_BYTES];
            future[0..4].copy_from_slice(&LMR2_MAGIC);
            future[4..6].copy_from_slice(&LMR2_FORMAT_VERSION_V1.to_le_bytes());
            future[6..8].copy_from_slice(&ext_scheme.to_le_bytes());
            future[8..10].copy_from_slice(&2048u16.to_le_bytes());
            future[12..16].copy_from_slice(&(LMR2_BUCKET_ALIGNMENT as u32).to_le_bytes());
            assert_eq!(
                unseal_level2_replay_snapshot(
                    &future,
                    LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                    &kek,
                    &cipher
                )
                .unwrap_err(),
                TraceCodecError::UnsupportedSealScheme(ext_scheme)
            );
        }

        // Wrong KEK -> KeyUnwrapFailed.
        assert_eq!(
            unseal_level2_replay_snapshot(
                &lmr2,
                LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                &wrong_kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::KeyUnwrapFailed
        );

        // 1-bit flip in ciphertext -> AuthenticationFailed.
        let mut tamper_ct = lmr2.clone();
        tamper_ct[LMR2_HEADER_BYTES + 12] ^= 0x01;
        assert_eq!(
            unseal_level2_replay_snapshot(
                &tamper_ct,
                LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::AuthenticationFailed
        );

        // Unsupported version / scheme / non-zero flags / non-zero reserved tail.
        let mut bad_ver = lmr2.clone();
        bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
        assert_eq!(
            unseal_level2_replay_snapshot(
                &bad_ver,
                LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::UnsupportedFormatVersion(99)
        );
        let mut bad_scheme = lmr2.clone();
        bad_scheme[6..8].copy_from_slice(&7u16.to_le_bytes());
        assert_eq!(
            unseal_level2_replay_snapshot(
                &bad_scheme,
                LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::UnsupportedSealScheme(7)
        );
        let mut bad_flags = lmr2.clone();
        bad_flags[10..12].copy_from_slice(&1u16.to_le_bytes());
        assert_eq!(
            unseal_level2_replay_snapshot(
                &bad_flags,
                LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::MalformedEnvelope
        );
        let mut bad_res = lmr2.clone();
        bad_res[159] = 1;
        assert_eq!(
            unseal_level2_replay_snapshot(
                &bad_res,
                LMR2_SEAL_SCHEME_XCHACHA20_POLY1305,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::MalformedEnvelope
        );

        // LocalBlobStore store + missing + binding mismatch + valid load.
        let blobs = MemoryBlobStore::new();
        assert_eq!(
            load_level2_replay_blob(
                &blobs,
                "replay/missing.lmr2",
                0xCAFE_BABE,
                l1_digest,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::MissingBlob
        );
        let stored_len = store_level2_replay_blob(
            &blobs,
            "replay/r0.lmr2",
            &l2_payload,
            &kek,
            &cipher,
            &nonces,
        )
        .expect("store blob");
        assert_eq!(stored_len, lmr2.len());
        assert_eq!(
            load_level2_replay_blob(
                &blobs,
                "replay/r0.lmr2",
                0xDEAD_BEEF,
                l1_digest,
                &kek,
                &cipher
            )
            .unwrap_err(),
            TraceCodecError::BindingMismatch
        );
        let loaded = load_level2_replay_blob(
            &blobs,
            "replay/r0.lmr2",
            0xCAFE_BABE,
            l1_digest,
            &kek,
            &cipher,
        )
        .expect("load blob");
        assert_eq!(loaded.confined_record_at(0), Some(rec));

        // Fire Display across remaining error variants for 100% coverage.
        for err in [
            TraceCodecError::MalformedRecord,
            TraceCodecError::InvalidContainer,
            TraceCodecError::Integrity(IntegrityError::ContentHashMismatch),
            TraceCodecError::Crypto(CryptoError::RngFailed),
            TraceCodecError::Storage(StorageError::LimitExceeded),
            TraceCodecError::MalformedEnvelope,
            TraceCodecError::UnsupportedFormatVersion(2),
            TraceCodecError::UnsupportedSealScheme(2),
            TraceCodecError::SealSchemeDowngrade {
                min_required: 2,
                found: 1,
            },
            TraceCodecError::KeyUnwrapFailed,
            TraceCodecError::AuthenticationFailed,
            TraceCodecError::LimitExceeded,
            TraceCodecError::MissingBlob,
            TraceCodecError::BindingMismatch,
        ] {
            assert!(!err.to_string().is_empty());
        }
    }
}
