// name: substrate/interpretation/codec/src/retained_checkpoint.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Symmetric restart-safe `ScopeWatermark` checkpoint codec over existing `.lmnkb` (`0x0502`) and
//! `LMSN` (`inner_kind = 1`) formats (`0 unsafe`, `0 float`, `0 std::fs`, `0` external deps,
//! WASM-compatible, zero new outer magic tags).

use std::collections::BTreeMap;

use liminika_core::{BLAKE3_DIGEST_BYTES, HashScheme, SectionInput};
use liminika_liminal::Unclassified;

use crate::aead_seal::{
    active_port_seal_scheme, build_variable_payload_aad, compute_padded_bucket_len,
    encode_single_wrap_header, generate_nonzero_nonce_24, open_padded_bucket_xchacha20,
    parse_single_wrap_envelope, seal_prepared_bucket_xchacha20, unwrap_single_dek_from_envelope,
};
use crate::base_artifact::{
    BaseArtifactError, BaseArtifactPolicy, encode_lmnkb_with_port, verify_lmnkb_with_port,
};
use crate::framing::{
    AeadCipherPort, DigestPort, SealFramePolicy, SignatureVerifierPort, classify_seal_frame,
};
use crate::integrity_codec::{IntegrityError, SignatureStatus, VerifyingPublicKey};
use crate::key_wrap::{DekWrapContext, DekWrapPort};
use crate::ports::{CryptoError, LocalBlobStore, SigningKeyPort, TempNonceSource, ct_eq_32};
use crate::provenance::{ArtifactOriginKind, ArtifactProvenance};
use crate::retained_seal::{
    DOMAIN_RETAINED_LMSN_PAYLOAD_AAD, LMSN_BUCKET_ALIGNMENT, LMSN_FORMAT_VERSION_V1,
    LMSN_INNER_HEADER_BYTES, LMSN_INNER_SCHEMA_V1, LMSN_MAGIC, LMSN_MAX_BUCKET_BYTES,
    LMSN_MAX_SEAL_BYTES, LMSN_TAG_BYTES, LmsnHeader, MAX_RECORDS_PER_RETAINED_NODE,
    MAX_RETAINED_STORE_DEPTH, OpaqueRetainedRecord, RetainedRecordMeta, RetainedStoreError,
    decode_opaque_records_stream, encode_opaque_records_stream, map_lmsn_framing_reject,
    validate_distinct_nonzero_digests,
};
use crate::retained_store::{
    PUBLIC_RETAINED_LEAF_MAX_BYTES, PublicRetainedSigner, RETAINED_NODE_HEADER_BYTES,
    RETAINED_NODE_SCHEMA_V1, RETAINED_STORE_WIDTH, RetainedNodeRef, SECTION_RETAINED_NODE_HEADER,
    SECTION_RETAINED_RECORDS, ScopeWatermark,
};
use crate::state_store::{ScrubVecGuard, scrub_slot_in_place};
use crate::trace_codec::RejectAllSignatureVerifier;

/// Open extension section ID `0x0502`: authenticated `align(8)` public `ScopeWatermark`
/// checkpoint payload inside `.lmnkb` (strictly disjoint from `0x0500`/`0x0501` node sections).
pub const SECTION_RETAINED_WATERMARKS: u16 = 0x0502;
/// Active schema version for serialized `ScopeWatermark` checkpoints (`1`).
pub const RETAINED_WATERMARK_CHECKPOINT_SCHEMA_V1: u16 = 1;
/// Hard ceiling on distinct scoped watermarks persisted in one checkpoint (`16,384`).
pub const MAX_CHECKPOINT_WATERMARKS: usize = 16_384;
/// Fixed header byte size of a serialized `ScopeWatermark` checkpoint (`16 B`, `align(8)`).
pub const WATERMARK_CHECKPOINT_HEADER_BYTES: usize = 16;
/// Fixed per-entry byte size of a serialized `ScopeWatermark` entry (`24 B`, `align(8)`).
pub const WATERMARK_CHECKPOINT_ENTRY_BYTES: usize = 24;

/// Encrypted `LMSN` inner kind discriminator for regular `4^d` folded nodes (`0`).
pub(crate) const LMSN_INNER_KIND_NODE: u16 = 0;
/// Encrypted `LMSN` inner kind discriminator for confined `ScopeWatermark` checkpoints (`1`).
pub(crate) const LMSN_INNER_KIND_WATERMARK_CHECKPOINT: u16 = 1;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

fn encode_hex_32(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX_LOWER[usize::from(b >> 4)] as char);
        out.push(HEX_LOWER[usize::from(b & 0x0F)] as char);
    }
    out
}

/// Fixed `40 B` `align(8)` metadata header carried in `.lmnkb` section `0x0500`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetainedNodeHeader {
    /// Schema revision (`RETAINED_NODE_SCHEMA_V1 = 1`).
    pub schema_version: u16,
    /// Node depth (`0 = leaf`, `1..=8 = 4-way rollup`).
    pub depth: u8,
    /// Number of child digests recorded in `SECTION_KIND_PROVENANCE` (`0` on leaf, `1..=4` on
    /// rollup).
    pub child_count: u8,
    /// Number of opaque records stored in section `0x0501` (strictly `0` on internal rollups).
    pub record_count: u32,
    /// Minimum logical epoch covered by this node or subtree (`min_epoch <= max_epoch`).
    pub min_epoch: u64,
    /// Maximum logical epoch covered by this node or subtree.
    pub max_epoch: u64,
    /// Cumulative payload byte count across records in this node (`0` on internal rollups).
    pub total_payload_bytes: u64,
    /// Reserved node flags (`0`).
    pub node_flags: u32,
}

impl RetainedNodeHeader {
    /// Encodes `self` into its exact `40 B` little-endian wire layout.
    ///
    /// # Errors
    /// Returns [`RetainedStoreError::CycleOrDepthViolation`] or
    /// [`RetainedStoreError::MalformedPayload`] on invariant violation.
    pub fn to_le_bytes(&self) -> Result<[u8; RETAINED_NODE_HEADER_BYTES], RetainedStoreError> {
        self.validate()?;
        let mut out = [0u8; RETAINED_NODE_HEADER_BYTES];
        out[0..2].copy_from_slice(&self.schema_version.to_le_bytes());
        out[2] = self.depth;
        out[3] = self.child_count;
        out[4..8].copy_from_slice(&self.record_count.to_le_bytes());
        out[8..16].copy_from_slice(&self.min_epoch.to_le_bytes());
        out[16..24].copy_from_slice(&self.max_epoch.to_le_bytes());
        out[24..32].copy_from_slice(&self.total_payload_bytes.to_le_bytes());
        out[32..36].copy_from_slice(&self.node_flags.to_le_bytes());
        Ok(out)
    }

    /// Parses and validates a `40 B` little-endian [`RetainedNodeHeader`].
    ///
    /// # Errors
    /// Returns [`RetainedStoreError`] on bad length, schema mismatch, non-zero reserved tail,
    /// depth overflow, inline records on internal rollups, or inverted epoch range.
    pub fn from_le_bytes(raw: &[u8]) -> Result<Self, RetainedStoreError> {
        if raw.len() != RETAINED_NODE_HEADER_BYTES {
            return Err(RetainedStoreError::MalformedPayload);
        }
        let reserved = u32::from_le_bytes([raw[36], raw[37], raw[38], raw[39]]);
        if reserved != 0 {
            return Err(RetainedStoreError::MalformedPayload);
        }
        let hdr = Self {
            schema_version: u16::from_le_bytes([raw[0], raw[1]]),
            depth: raw[2],
            child_count: raw[3],
            record_count: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            min_epoch: u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
            max_epoch: u64::from_le_bytes([
                raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
            ]),
            total_payload_bytes: u64::from_le_bytes([
                raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
            ]),
            node_flags: u32::from_le_bytes([raw[32], raw[33], raw[34], raw[35]]),
        };
        hdr.validate()?;
        Ok(hdr)
    }

    fn validate(&self) -> Result<(), RetainedStoreError> {
        if self.schema_version != RETAINED_NODE_SCHEMA_V1 || self.node_flags != 0 {
            return Err(RetainedStoreError::MalformedPayload);
        }
        if self.depth > MAX_RETAINED_STORE_DEPTH
            || self.min_epoch > self.max_epoch
            || usize::from(self.child_count) > RETAINED_STORE_WIDTH
        {
            return Err(RetainedStoreError::CycleOrDepthViolation);
        }
        if (self.depth == 0 && self.child_count != 0)
            || (self.depth > 0 && self.child_count == 0)
            || (self.depth > 0 && (self.record_count != 0 || self.total_payload_bytes != 0))
            || (self.record_count as usize) > MAX_RECORDS_PER_RETAINED_NODE
        {
            return Err(RetainedStoreError::MalformedPayload);
        }
        Ok(())
    }
}

/// Verified decoded public `.lmnkb` folded retained node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedPublicRetainedNode {
    /// Verified `0x0500` node header.
    pub header: RetainedNodeHeader,
    /// Authenticated caller `domain_tag`.
    pub domain_tag: u64,
    /// Canonical `0xFF01` BLAKE3 digest of the `.lmnkb` container.
    pub node_blake3: [u8; 32],
    /// Authenticated distinct child BLAKE3 digests carried in `SECTION_KIND_PROVENANCE`.
    pub child_digests: Vec<[u8; 32]>,
    /// Verified opaque retained records from section `0x0501`.
    pub records: Vec<OpaqueRetainedRecord>,
}

/// One-hop verified inspection of an internal public rollup node (`depth >= 1`) enabling bounded
/// `O(d)` drill-down through arbitrary `depth >= 2` hierarchies without unbounded leaf fan-out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicRollupInspection {
    /// Verified rollup node coordinate.
    pub node_ref: RetainedNodeRef,
    /// Verified `1..=4` distinct child BLAKE3 digests in chronological order.
    pub child_digests: Vec<[u8; 32]>,
}

/// Borrowed input bundle passed to [`encode_public_retained_node_lmnkb`].
#[derive(Debug, Clone, Copy)]
pub struct PublicRetainedNodeEncodeInput<'a> {
    /// Caller domain discriminator (`0` core neutral or open fork band).
    pub domain_tag: u64,
    /// Bound topology `public_base_crc32`.
    pub topology_crc32: u32,
    /// Validated `0x0500` node header.
    pub header: RetainedNodeHeader,
    /// Distinct child node BLAKE3 digests recorded in `SECTION_KIND_PROVENANCE`.
    pub child_digests: &'a [[u8; 32]],
    /// Opaque records recorded in section `0x0501` (strictly empty on internal rollup nodes).
    pub records: &'a [(RetainedRecordMeta, &'a [u8])],
    /// Self-declared printable-ASCII SPDX license expression.
    pub declared_license_spdx: &'a str,
    /// Self-declared printable-ASCII producer tag.
    pub producer_tag: &'a str,
}

/// Encodes one public folded retained node as a portable `.lmnkb` (`CONTAINER_PROFILE_BASE = 4`,
/// `CONTAINER_FLAG_LOCAL == 0`, `SECTION_KIND_PROVENANCE = 4` carrying `parent_digests`, plus
/// `0x0500` and optional `0x0501`) and returns `(lmnkb_bytes, node_blake3)`.
///
/// # Errors
/// Returns [`RetainedStoreError`] on invalid header/records, duplicate child digests, host-path
/// leak in provenance ASCII tags, or sealing/signing failure.
pub fn encode_public_retained_node_lmnkb(
    input: &PublicRetainedNodeEncodeInput<'_>,
    digest_port: &dyn DigestPort,
    signing_key: Option<&dyn SigningKeyPort>,
) -> Result<(Vec<u8>, [u8; 32]), RetainedStoreError> {
    if input.child_digests.len() != usize::from(input.header.child_count)
        || input.records.len() != (input.header.record_count as usize)
    {
        return Err(RetainedStoreError::MalformedPayload);
    }
    validate_distinct_nonzero_digests(input.child_digests)?;
    let hdr_bytes = input.header.to_le_bytes()?;
    let max_rec_bytes = PUBLIC_RETAINED_LEAF_MAX_BYTES.saturating_sub(4_096);
    let rec_bytes = if input.records.is_empty() {
        Vec::new()
    } else {
        encode_opaque_records_stream(input.records, max_rec_bytes)?.into_inner()
    };
    let origin = if input.header.depth == 0 {
        ArtifactOriginKind::Observed
    } else {
        ArtifactOriginKind::Derived
    };
    let prov = ArtifactProvenance::new_with_parents(
        origin,
        input.domain_tag,
        input.declared_license_spdx,
        input.producer_tag,
        input.child_digests,
    )?;

    let mut sections = Vec::with_capacity(2);
    sections.push(SectionInput {
        kind: SECTION_RETAINED_NODE_HEADER,
        flags: 0,
        payload: &hdr_bytes,
    });
    if !rec_bytes.is_empty() {
        sections.push(SectionInput {
            kind: SECTION_RETAINED_RECORDS,
            flags: 0,
            payload: &rec_bytes,
        });
    }
    let bytes = encode_lmnkb_with_port(
        input.domain_tag,
        input.topology_crc32,
        &prov,
        &sections,
        digest_port,
        signing_key,
    )?;
    if bytes.len() > PUBLIC_RETAINED_LEAF_MAX_BYTES {
        return Err(RetainedStoreError::LimitExceeded);
    }
    let digest = compute_lmnkb_content_digest(&bytes, digest_port)?;
    Ok((bytes, digest))
}

fn compute_lmnkb_content_digest(
    lmnkb_bytes: &[u8],
    digest_port: &dyn DigestPort,
) -> Result<[u8; 32], RetainedStoreError> {
    let view = liminika_core::ContainerView::parse(lmnkb_bytes)
        .map_err(|e| RetainedStoreError::BaseArtifact(e.into()))?;
    let mut out = [0u8; BLAKE3_DIGEST_BYTES];
    liminika_core::digest_canonical_container(&view, HashScheme::Blake3, digest_port, &mut out)
        .map_err(|e| RetainedStoreError::Crypto(CryptoError::from(e)))?;
    Ok(out)
}

/// Verifies and decodes a public `.lmnkb` retained node fail-closed, enforcing `LOCAL == 0`,
/// `domain_tag` match, `expected_node_blake3` match, `0x0500` header validation, distinct
/// `parent_digests` bijection, and per-record `BLAKE3` payload digest parity.
///
/// # Errors
/// Returns [`RetainedStoreError`] on integrity/signature failure, `LOCAL` contamination,
/// `domain_tag` mismatch, digest mismatch, cycle/depth violation, or malformed payload.
pub fn decode_public_retained_node_lmnkb(
    raw: &[u8],
    expected_domain_tag: u64,
    expected_node_blake3: Option<&[u8; 32]>,
    policy: &BaseArtifactPolicy,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<DecodedPublicRetainedNode, RetainedStoreError> {
    if raw.len() > PUBLIC_RETAINED_LEAF_MAX_BYTES {
        return Err(RetainedStoreError::LimitExceeded);
    }
    let verified =
        verify_lmnkb_with_port(Unclassified::new(raw), policy, None, digest_port, sig_port)?;
    if verified.header.domain_tag != expected_domain_tag {
        return Err(RetainedStoreError::DomainTagMismatch);
    }
    let computed = verified
        .integrity_report
        .computed_blake3()
        .ok_or(RetainedStoreError::DigestMismatch)?;
    if let Some(expected) = expected_node_blake3
        && !ct_eq_32(&computed, expected)
    {
        return Err(RetainedStoreError::DigestMismatch);
    }

    if verified
        .payload_section(SECTION_RETAINED_WATERMARKS)
        .is_some()
    {
        return Err(RetainedStoreError::MalformedPayload);
    }
    let hdr_slice = verified
        .payload_section(SECTION_RETAINED_NODE_HEADER)
        .ok_or(RetainedStoreError::MalformedPayload)?;
    let header = RetainedNodeHeader::from_le_bytes(hdr_slice)?;
    let parents = verified.provenance.active_parent_digests();
    if parents.len() != usize::from(header.child_count) {
        return Err(RetainedStoreError::MalformedPayload);
    }
    validate_distinct_nonzero_digests(parents)?;

    let records = match (
        header.record_count as usize,
        verified.payload_section(SECTION_RETAINED_RECORDS),
    ) {
        (0, None) => Vec::new(),
        (n, Some(rec_slice)) if n > 0 => {
            decode_opaque_records_stream(rec_slice, n, PUBLIC_RETAINED_LEAF_MAX_BYTES, digest_port)?
        }
        _ => return Err(RetainedStoreError::MalformedPayload),
    };
    let payload_bytes_sum: u64 = records.iter().map(|r| r.payload.len() as u64).sum();
    if header.depth == 0 && payload_bytes_sum != header.total_payload_bytes {
        return Err(RetainedStoreError::MalformedPayload);
    }

    Ok(DecodedPublicRetainedNode {
        header,
        domain_tag: verified.header.domain_tag,
        node_blake3: computed,
        child_digests: parents.to_vec(),
        records,
    })
}

/// Derives the deterministic POSIX [`LocalBlobStore`] key for a public `.lmnkb` watermark
/// checkpoint bound to `domain_tag`.
#[must_use]
pub fn public_retained_watermark_key(domain_tag: u64) -> crate::ValidatedRelKey {
    crate::ValidatedRelKey::from_known_valid(format!("ret/pub/wm_{domain_tag:016x}.lmnkb"))
}

/// Derives the deterministic POSIX [`LocalBlobStore`] key for a confined `LMSN` watermark
/// checkpoint bound to `(domain_tag, space_binding_blake3)`.
#[must_use]
pub fn confined_retained_watermark_key(
    domain_tag: u64,
    space_binding_blake3: &[u8; 32],
) -> crate::ValidatedRelKey {
    crate::ValidatedRelKey::from_known_valid(format!(
        "ret/conf/wm_{domain_tag:016x}_{}.lmsn",
        encode_hex_32(space_binding_blake3)
    ))
}

/// Returns `true` strictly when `key` is confirmed absent in `store` (`Ok(None)`), ensuring
/// `INV-11` flush rollbacks never delete a pre-existing committed content-addressed blob.
pub(crate) fn is_blob_absent(store: &dyn LocalBlobStore, key: &crate::ValidatedRelKey) -> bool {
    matches!(store.get_blob(key, 0), Ok(None))
}

/// Monotonically merges `src` into `dst` so neither `latest_generation` nor `revoked` can ever
/// regress (`revoked = true` dominates at equal generation).
pub(crate) fn merge_watermarks_monotonic(
    dst: &mut BTreeMap<u64, ScopeWatermark>,
    src: &BTreeMap<u64, ScopeWatermark>,
) {
    for (&scope_key, &incoming) in src {
        if scope_key == 0 {
            continue;
        }
        dst.entry(scope_key)
            .and_modify(|cur| {
                if incoming.latest_generation > cur.latest_generation {
                    *cur = incoming;
                } else if incoming.latest_generation == cur.latest_generation && incoming.revoked {
                    cur.revoked = true;
                }
            })
            .or_insert(incoming);
    }
}

/// Scrubs every [`ScopeWatermark`] value in `map` in place before clearing (`EA-04`).
pub(crate) fn scrub_watermark_map(map: &mut BTreeMap<u64, ScopeWatermark>) {
    for wm in map.values_mut() {
        scrub_slot_in_place(
            wm,
            ScopeWatermark {
                latest_generation: 0,
                revoked: false,
            },
        );
    }
    map.clear();
}

/// Encodes `watermarks` into canonical `align(8)` strictly-ascending `scope_key` bytes.
pub(crate) fn encode_watermark_checkpoint(
    watermarks: &BTreeMap<u64, ScopeWatermark>,
) -> Result<Vec<u8>, RetainedStoreError> {
    if watermarks.len() > MAX_CHECKPOINT_WATERMARKS {
        return Err(RetainedStoreError::LimitExceeded);
    }
    let total_len = WATERMARK_CHECKPOINT_HEADER_BYTES
        .checked_add(
            watermarks
                .len()
                .checked_mul(WATERMARK_CHECKPOINT_ENTRY_BYTES)
                .ok_or(RetainedStoreError::LimitExceeded)?,
        )
        .ok_or(RetainedStoreError::LimitExceeded)?;
    let mut out = ScrubVecGuard::new(Vec::with_capacity(total_len));
    out.extend_from_slice(&RETAINED_WATERMARK_CHECKPOINT_SCHEMA_V1.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(watermarks.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    for (&scope_key, &wm) in watermarks {
        if scope_key == 0 {
            return Err(RetainedStoreError::MalformedPayload);
        }
        out.extend_from_slice(&scope_key.to_le_bytes());
        out.extend_from_slice(&wm.latest_generation.to_le_bytes());
        out.push(u8::from(wm.revoked));
        out.extend_from_slice(&[0u8; 7]);
    }
    Ok(out.into_inner())
}

/// Parses and validates a canonical `align(8)` `ScopeWatermark` checkpoint fail-closed.
pub(crate) fn decode_watermark_checkpoint(
    bytes: &[u8],
) -> Result<BTreeMap<u64, ScopeWatermark>, RetainedStoreError> {
    if bytes.len() < WATERMARK_CHECKPOINT_HEADER_BYTES {
        return Err(RetainedStoreError::MalformedPayload);
    }
    let schema = u16::from_le_bytes([bytes[0], bytes[1]]);
    let flags = u16::from_le_bytes([bytes[2], bytes[3]]);
    let count = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let reserved = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    if schema != RETAINED_WATERMARK_CHECKPOINT_SCHEMA_V1 || flags != 0 || reserved != 0 {
        return Err(RetainedStoreError::MalformedPayload);
    }
    if count > MAX_CHECKPOINT_WATERMARKS {
        return Err(RetainedStoreError::LimitExceeded);
    }
    let expected_len = WATERMARK_CHECKPOINT_HEADER_BYTES
        .checked_add(
            count
                .checked_mul(WATERMARK_CHECKPOINT_ENTRY_BYTES)
                .ok_or(RetainedStoreError::LimitExceeded)?,
        )
        .ok_or(RetainedStoreError::LimitExceeded)?;
    if bytes.len() != expected_len {
        return Err(RetainedStoreError::MalformedPayload);
    }
    struct ScrubDecodedMapGuard(BTreeMap<u64, ScopeWatermark>);
    impl Drop for ScrubDecodedMapGuard {
        fn drop(&mut self) {
            scrub_watermark_map(&mut self.0);
        }
    }

    let mut out = ScrubDecodedMapGuard(BTreeMap::new());
    let mut prev_scope = 0u64;
    let mut cursor = WATERMARK_CHECKPOINT_HEADER_BYTES;
    for _ in 0..count {
        let e = &bytes[cursor..cursor + WATERMARK_CHECKPOINT_ENTRY_BYTES];
        let scope_key = u64::from_le_bytes([e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7]]);
        let latest_generation =
            u64::from_le_bytes([e[8], e[9], e[10], e[11], e[12], e[13], e[14], e[15]]);
        let revoked_raw = e[16];
        if scope_key == 0 || scope_key <= prev_scope || revoked_raw > 1 || e[17..24] != [0u8; 7] {
            return Err(RetainedStoreError::MalformedPayload);
        }
        prev_scope = scope_key;
        out.0.insert(
            scope_key,
            ScopeWatermark {
                latest_generation,
                revoked: revoked_raw == 1,
            },
        );
        cursor += WATERMARK_CHECKPOINT_ENTRY_BYTES;
    }
    Ok(core::mem::take(&mut out.0))
}

/// Encodes a public `.lmnkb` (`CONTAINER_PROFILE_BASE = 4`, `0x0502`) watermark checkpoint
/// authenticated with `0xFF01` BLAKE3 and optional `0xFF02` Ed25519 signature.
pub(crate) fn encode_public_watermark_checkpoint_lmnkb(
    domain_tag: u64,
    topology_crc32: u32,
    declared_license_spdx: &str,
    producer_tag: &str,
    watermarks: &BTreeMap<u64, ScopeWatermark>,
    digest_port: &dyn DigestPort,
    signing_key: Option<&dyn SigningKeyPort>,
) -> Result<Vec<u8>, RetainedStoreError> {
    let payload = encode_watermark_checkpoint(watermarks)?;
    let prov = ArtifactProvenance::new_root(
        ArtifactOriginKind::Derived,
        domain_tag,
        declared_license_spdx,
        producer_tag,
    )?;
    let sections = [SectionInput {
        kind: SECTION_RETAINED_WATERMARKS,
        flags: 0,
        payload: &payload,
    }];
    let bytes = encode_lmnkb_with_port(
        domain_tag,
        topology_crc32,
        &prov,
        &sections,
        digest_port,
        signing_key,
    )?;
    if bytes.len() > PUBLIC_RETAINED_LEAF_MAX_BYTES {
        return Err(RetainedStoreError::LimitExceeded);
    }
    Ok(bytes)
}

/// Verifies and decodes a public `.lmnkb` (`0x0502`) watermark checkpoint fail-closed, rejecting
/// node-section substitution (`0x0500`/`0x0501`) and `domain_tag` mismatch.
pub(crate) fn decode_public_watermark_checkpoint_lmnkb(
    raw: &[u8],
    expected_domain_tag: u64,
    policy: &BaseArtifactPolicy,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<BTreeMap<u64, ScopeWatermark>, RetainedStoreError> {
    if raw.len() > PUBLIC_RETAINED_LEAF_MAX_BYTES {
        return Err(RetainedStoreError::LimitExceeded);
    }
    let verified =
        verify_lmnkb_with_port(Unclassified::new(raw), policy, None, digest_port, sig_port)?;
    if verified.header.domain_tag != expected_domain_tag {
        return Err(RetainedStoreError::DomainTagMismatch);
    }
    if verified
        .payload_section(SECTION_RETAINED_NODE_HEADER)
        .is_some()
        || verified.payload_section(SECTION_RETAINED_RECORDS).is_some()
    {
        return Err(RetainedStoreError::MalformedPayload);
    }
    let wm_slice = verified
        .payload_section(SECTION_RETAINED_WATERMARKS)
        .ok_or(RetainedStoreError::MalformedPayload)?;
    decode_watermark_checkpoint(wm_slice)
}

/// Strictly verifies an existing persisted public `.lmnkb` (`0x0502`) watermark checkpoint prior
/// to monotonic merge and re-emission.
///
/// - When `signer` is `Some(ctx)`: validates the signer's verifying key via `ctx.sig_verifier` and
///   requires `BaseArtifactPolicy::RequireTrustedSigner`, failing closed on forged unsigned
///   checkpoints or foreign-key signatures (prevents signature laundering).
/// - When `signer` is `None`: verifies `BaseArtifactPolicy::RequireContentHash` and rejects any
///   already-signed checkpoint (`SignatureStatus != Absent`) fail-closed to prevent unsigned
///   downgrade of an authenticated checkpoint.
pub(crate) fn decode_public_watermark_checkpoint_for_merge(
    raw: &[u8],
    expected_domain_tag: u64,
    digest_port: &dyn DigestPort,
    signer: Option<PublicRetainedSigner<'_>>,
) -> Result<BTreeMap<u64, ScopeWatermark>, RetainedStoreError> {
    if raw.len() > PUBLIC_RETAINED_LEAF_MAX_BYTES {
        return Err(RetainedStoreError::LimitExceeded);
    }
    let verified = match signer {
        Some(ctx) => {
            let vk = VerifyingPublicKey::from_scheme_slice_with_port(
                ctx.signing_key.scheme(),
                ctx.signing_key.verifying_key_bytes(),
                ctx.sig_verifier,
            )
            .map_err(BaseArtifactError::from)?;
            verify_lmnkb_with_port(
                Unclassified::new(raw),
                &BaseArtifactPolicy::RequireTrustedSigner(vk),
                None,
                digest_port,
                ctx.sig_verifier,
            )?
        }
        None => {
            let v = verify_lmnkb_with_port(
                Unclassified::new(raw),
                &BaseArtifactPolicy::RequireContentHash,
                None,
                digest_port,
                &RejectAllSignatureVerifier,
            )?;
            if v.integrity_report.signature_status != SignatureStatus::Absent {
                return Err(RetainedStoreError::BaseArtifact(
                    BaseArtifactError::Integrity(IntegrityError::PolicyRequirementUnmet),
                ));
            }
            v
        }
    };
    if verified.header.domain_tag != expected_domain_tag {
        return Err(RetainedStoreError::DomainTagMismatch);
    }
    if verified
        .payload_section(SECTION_RETAINED_NODE_HEADER)
        .is_some()
        || verified.payload_section(SECTION_RETAINED_RECORDS).is_some()
    {
        return Err(RetainedStoreError::MalformedPayload);
    }
    let wm_slice = verified
        .payload_section(SECTION_RETAINED_WATERMARKS)
        .ok_or(RetainedStoreError::MalformedPayload)?;
    decode_watermark_checkpoint(wm_slice)
}

/// Seals a confined `ScopeWatermark` checkpoint inside the existing orthogonal `LMSN` AEAD format
/// (`inner_kind = 1` inside the encrypted 40 B inner header; zero outer-header metadata leak),
/// supporting both fixed scheme `1` and variable-length opaque-wrap scheme `2` via `keys`.
pub(crate) fn seal_confined_watermark_checkpoint(
    domain_tag: u64,
    space_binding_blake3: &[u8; 32],
    watermarks: &BTreeMap<u64, ScopeWatermark>,
    keys: &dyn DekWrapPort,
    aead: &dyn AeadCipherPort,
    nonce_source: &dyn TempNonceSource,
) -> Result<Vec<u8>, RetainedStoreError> {
    if *space_binding_blake3 == [0u8; 32] {
        return Err(RetainedStoreError::SpaceBindingMismatch);
    }
    let payload = ScrubVecGuard::new(encode_watermark_checkpoint(watermarks)?);
    let inner_len = LMSN_INNER_HEADER_BYTES
        .checked_add(payload.len())
        .ok_or(RetainedStoreError::LimitExceeded)?;
    let bucket_len =
        compute_padded_bucket_len(inner_len, LMSN_BUCKET_ALIGNMENT, LMSN_MAX_BUCKET_BYTES)?;

    let seal_scheme_id = active_port_seal_scheme(keys)?;
    let dek = crate::aead_seal::SealDek::generate(nonce_source)?;
    let kw_ctx = DekWrapContext::for_confined_retained(
        LMSN_FORMAT_VERSION_V1,
        seal_scheme_id,
        domain_tag,
        *space_binding_blake3,
    )?;
    let wrapped_dek = keys.wrap_dek(&dek, &kw_ctx, aead, nonce_source)?;
    let payload_nonce = generate_nonzero_nonce_24(nonce_source)?;

    let mut prefix56 = [0u8; 56];
    prefix56[0..4].copy_from_slice(&LMSN_MAGIC);
    prefix56[4..6].copy_from_slice(&LMSN_FORMAT_VERSION_V1.to_le_bytes());
    prefix56[6..8].copy_from_slice(&seal_scheme_id.to_le_bytes());
    prefix56[12..16].copy_from_slice(&(bucket_len as u32).to_le_bytes());
    prefix56[16..24].copy_from_slice(&domain_tag.to_le_bytes());
    prefix56[24..56].copy_from_slice(space_binding_blake3);

    let header_raw =
        encode_single_wrap_header(&prefix56, seal_scheme_id, &payload_nonce, &wrapped_dek)?;
    let payload_aad = build_variable_payload_aad(DOMAIN_RETAINED_LMSN_PAYLOAD_AAD, &header_raw);

    let mut bucket = ScrubVecGuard::zeroed(bucket_len);
    bucket[0..4].copy_from_slice(&(inner_len as u32).to_le_bytes());
    let c = 4usize;
    bucket[c..c + 2].copy_from_slice(&LMSN_INNER_SCHEMA_V1.to_le_bytes());
    // depth=0, child_count=0, record_count=0, min_epoch=0, max_epoch=0
    bucket[c + 24..c + 28].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    bucket[c + 28..c + 30].copy_from_slice(&LMSN_INNER_KIND_WATERMARK_CHECKPOINT.to_le_bytes());
    // @30..40 reserved zeros
    bucket[c + LMSN_INNER_HEADER_BYTES..c + LMSN_INNER_HEADER_BYTES + payload.len()]
        .copy_from_slice(&payload);
    drop(payload);

    let tag =
        seal_prepared_bucket_xchacha20(&dek, aead, &payload_nonce, &payload_aad, &mut bucket)?;

    let mut out = Vec::with_capacity(header_raw.len() + bucket_len + LMSN_TAG_BYTES);
    out.extend_from_slice(&header_raw);
    out.extend_from_slice(&bucket);
    out.extend_from_slice(&tag);
    Ok(out)
}

/// Verifies and decrypts a confined `LMSN` watermark checkpoint (`inner_kind == 1`), rejecting
/// folded node substitution (`inner_kind == 0`), downgrade, tamper, and domain/space mismatch.
pub(crate) fn unseal_confined_watermark_checkpoint(
    seal_bytes: &[u8],
    min_seal_scheme: u16,
    expected_domain_tag: u64,
    expected_space_binding: &[u8; 32],
    keys: &dyn DekWrapPort,
    aead: &dyn AeadCipherPort,
) -> Result<BTreeMap<u64, ScopeWatermark>, RetainedStoreError> {
    if (seal_bytes.len() as u64) > LMSN_MAX_SEAL_BYTES {
        return Err(RetainedStoreError::LimitExceeded);
    }
    let frame = classify_seal_frame(
        Unclassified::new(seal_bytes),
        SealFramePolicy::for_lmsn(min_seal_scheme),
    )
    .map_err(map_lmsn_framing_reject)?
    .into_inner();
    let header = LmsnHeader::decode(frame.header)?;
    let env = parse_single_wrap_envelope(frame)?;
    if header.domain_tag != expected_domain_tag {
        return Err(RetainedStoreError::DomainTagMismatch);
    }
    if !ct_eq_32(&header.space_binding_blake3, expected_space_binding) {
        return Err(RetainedStoreError::SpaceBindingMismatch);
    }

    let kw_ctx = DekWrapContext::for_confined_retained(
        header.format_version,
        header.seal_scheme_id,
        expected_domain_tag,
        *expected_space_binding,
    )?;
    let dek = unwrap_single_dek_from_envelope(&env, &kw_ctx, keys, aead)?;
    let payload_aad = env.build_payload_aad(DOMAIN_RETAINED_LMSN_PAYLOAD_AAD);

    let (bucket, payload_end) = open_padded_bucket_xchacha20(
        &dek,
        aead,
        env.payload_nonce(),
        &payload_aad,
        env.bucket,
        env.tag,
        LMSN_INNER_HEADER_BYTES,
    )?;

    let inner = &bucket[4..payload_end];
    let schema = u16::from_le_bytes([inner[0], inner[1]]);
    let depth = inner[2];
    let child_count = inner[3];
    let rec_count = u32::from_le_bytes([inner[4], inner[5], inner[6], inner[7]]);
    let min_epoch = u64::from_le_bytes([
        inner[8], inner[9], inner[10], inner[11], inner[12], inner[13], inner[14], inner[15],
    ]);
    let max_epoch = u64::from_le_bytes([
        inner[16], inner[17], inner[18], inner[19], inner[20], inner[21], inner[22], inner[23],
    ]);
    let payload_len = u32::from_le_bytes([inner[24], inner[25], inner[26], inner[27]]) as usize;
    let inner_kind = u16::from_le_bytes([inner[28], inner[29]]);
    if schema != LMSN_INNER_SCHEMA_V1
        || inner_kind != LMSN_INNER_KIND_WATERMARK_CHECKPOINT
        || inner[30..40] != [0u8; 10]
        || depth != 0
        || child_count != 0
        || rec_count != 0
        || min_epoch != 0
        || max_epoch != 0
    {
        return Err(RetainedStoreError::MalformedPayload);
    }
    let expected_inner = LMSN_INNER_HEADER_BYTES.checked_add(payload_len);
    if expected_inner != Some(inner.len()) {
        return Err(RetainedStoreError::MalformedPayload);
    }
    decode_watermark_checkpoint(&inner[LMSN_INNER_HEADER_BYTES..])
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::framing::{CoreCryptoError, HashScheme};
    use crate::ports::{MemoryBlobStore, StorageError};
    use crate::retained_seal::RetainedRecordKind;
    use crate::retained_store::{
        PublicRetainedStore, RetainedRecordInput, RetainedStoreConfig, public_retained_blob_key,
    };
    use crate::trace_codec::RejectAllSignatureVerifier;

    struct TestCheckpointCrypto;

    fn fnv_mix(seed: u64, data: &[u8]) -> u64 {
        let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
        for &b in data {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    }

    impl DigestPort for TestCheckpointCrypto {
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

    struct FailOnNthPutStore {
        inner: MemoryBlobStore,
        fail_on: usize,
        puts: AtomicUsize,
    }

    impl LocalBlobStore for FailOnNthPutStore {
        fn put_blob(&self, key: &crate::ValidatedRelKey, bytes: &[u8]) -> Result<(), StorageError> {
            let n = self.puts.fetch_add(1, Ordering::SeqCst) + 1;
            if n == self.fail_on {
                return Err(StorageError::TransientIo(std::io::ErrorKind::WriteZero));
            }
            self.inner.put_blob(key, bytes)
        }
        fn get_blob(
            &self,
            key: &crate::ValidatedRelKey,
            max: u64,
        ) -> Result<Option<Vec<u8>>, StorageError> {
            self.inner.get_blob(key, max)
        }
        fn delete_blob(&self, key: &crate::ValidatedRelKey) -> Result<(), StorageError> {
            self.inner.delete_blob(key)
        }
    }

    #[test]
    fn public_diamond_dedup_restart_watermark_persistence_range_guard_rollback_and_budget() {
        let crypto = TestCheckpointCrypto;
        let store = MemoryBlobStore::new();
        let domain = 0x8000_0099u64;
        let cfg = RetainedStoreConfig {
            leaf_record_capacity: 4,
            max_expand_nodes_per_turn: 4,
            max_expand_bytes_per_turn: 128,
            max_stored_nodes: 256,
        };
        let mut pub_store =
            PublicRetainedStore::new(domain, 0xABCD_EF01, "MIT", "restart-test", cfg)
                .expect("store");

        for turn in 1u64..=64 {
            let (scope_key, generation, kind, payload): (u64, u64, RetainedRecordKind, &[u8]) =
                match turn {
                    5 => (77, 1, RetainedRecordKind::Constraint, b"turn5_rule"),
                    60 => (77, 2, RetainedRecordKind::RevocationTombstone, b""),
                    _ => (0, 1, RetainedRecordKind::Fact, b"ok"),
                };
            let _ = pub_store
                .append_record(
                    RetainedRecordInput {
                        span_id: turn,
                        epoch: turn,
                        scope_key,
                        generation,
                        kind,
                        payload,
                    },
                    &store,
                    &crypto,
                    None,
                )
                .expect("append");
        }
        assert!(
            pub_store
                .select_leaf_digests_in_epoch_range(50, 10, 4)
                .is_empty()
        );

        let leaf0 = pub_store.leaf_refs()[0].node_blake3;
        let leaf1 = pub_store.leaf_refs()[1].node_blake3;
        let depth1_first = pub_store
            .inspect_node_children(
                &pub_store.frontier_at_depth(2)[0].node_blake3,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &RejectAllSignatureVerifier,
            )
            .expect("depth2 inspect")
            .child_digests[0];

        // 1. Diamond / overlapping [rollup_d1, leaf0] must expand leaf0 strictly ONCE.
        let diamond = pub_store
            .expand_nodes(
                &[depth1_first, leaf0],
                false,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &RejectAllSignatureVerifier,
            )
            .expect("diamond expand");
        let leaf0_refs = diamond
            .expanded_node_refs
            .iter()
            .filter(|r| r.node_blake3 == leaf0)
            .count();
        assert_eq!(leaf0_refs, 1);

        // 2. Restart with fresh PublicRetainedStore over same LocalBlobStore: expanding ONLY
        //    leaf1 (turn 5) MUST NOT resurrect the revoked turn-5 constraint.
        let mut restarted =
            PublicRetainedStore::new(domain, 0xABCD_EF01, "MIT", "restart-test", cfg)
                .expect("restarted");
        let exp_restarted = restarted
            .expand_nodes(
                &[leaf1],
                false,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &RejectAllSignatureVerifier,
            )
            .expect("restart expand leaf1");
        assert!(
            exp_restarted
                .records
                .iter()
                .all(|r| r.payload != b"turn5_rule"),
            "revoked turn-5 constraint resurrected after restart"
        );
        assert_eq!(exp_restarted.filtered_out_count, 1);
        assert_eq!(
            restarted
                .load_watermarks_checkpoint(
                    &store,
                    &BaseArtifactPolicy::RequireContentHash,
                    &crypto,
                    &RejectAllSignatureVerifier,
                )
                .expect("load wm"),
            1
        );

        // 3. Tampered public watermark checkpoint must fail closed.
        let wm_key = public_retained_watermark_key(domain);
        let mut bad_wm = store
            .get_blob(&wm_key, PUBLIC_RETAINED_LEAF_MAX_BYTES as u64)
            .expect("read wm")
            .expect("wm present");
        let last = bad_wm.len() - 1;
        bad_wm[last] ^= 0x55;
        store.put_blob(&wm_key, &bad_wm).expect("put tampered wm");
        assert!(
            restarted
                .expand_nodes(
                    &[leaf1],
                    false,
                    &store,
                    &BaseArtifactPolicy::RequireContentHash,
                    &crypto,
                    &RejectAllSignatureVerifier,
                )
                .is_err()
        );

        // 4. Cumulative leaf payload cap auto-flushes before exceeding max_expand_bytes_per_turn.
        let budget_store = MemoryBlobStore::new();
        let mut b_ret = PublicRetainedStore::new(domain + 1, 1, "MIT", "budget", cfg).expect("b");
        for i in 0..4u64 {
            let _ = b_ret
                .append_record(
                    RetainedRecordInput {
                        span_id: i + 1,
                        epoch: i + 1,
                        scope_key: 0,
                        generation: 1,
                        kind: RetainedRecordKind::Fact,
                        payload: &[0x41u8; 50],
                    },
                    &budget_store,
                    &crypto,
                    None,
                )
                .expect("auto-flush under budget");
        }
        let _ = b_ret
            .flush_active_leaf(&budget_store, &crypto, None)
            .expect("final flush");
        for leaf in b_ret.leaf_refs() {
            let exp = b_ret
                .expand_nodes(
                    &[leaf.node_blake3],
                    false,
                    &budget_store,
                    &BaseArtifactPolicy::RequireContentHash,
                    &crypto,
                    &RejectAllSignatureVerifier,
                )
                .expect("every flushed leaf must remain expandable");
            assert!(exp.total_payload_bytes <= 128);
        }

        // 5. Rollback existing-blob protection: pre-existing content-addressed leaf D1 must NOT
        //    be deleted when a later rollup write fails.
        let rb_inner = MemoryBlobStore::new();
        let rb_cfg = RetainedStoreConfig {
            leaf_record_capacity: 1,
            max_expand_nodes_per_turn: 4,
            max_expand_bytes_per_turn: 128,
            max_stored_nodes: 256,
        };
        let mut pre = PublicRetainedStore::new(domain + 2, 1, "MIT", "rb", rb_cfg).expect("pre");
        let existing_leaf = pre
            .append_record(
                RetainedRecordInput {
                    span_id: 4,
                    epoch: 4,
                    scope_key: 0,
                    generation: 1,
                    kind: RetainedRecordKind::Fact,
                    payload: b"identical_leaf",
                },
                &rb_inner,
                &crypto,
                None,
            )
            .expect("pre-seed leaf")[0]
            .node_blake3;
        let fail_rb = FailOnNthPutStore {
            inner: rb_inner,
            fail_on: 5,
            puts: AtomicUsize::new(0),
        };
        let mut rb_store =
            PublicRetainedStore::new(domain + 2, 1, "MIT", "rb", rb_cfg).expect("rb");
        for i in 1u64..=3 {
            let _ = rb_store
                .append_record(
                    RetainedRecordInput {
                        span_id: i,
                        epoch: i,
                        scope_key: 0,
                        generation: 1,
                        kind: RetainedRecordKind::Fact,
                        payload: b"leaf",
                    },
                    &fail_rb,
                    &crypto,
                    None,
                )
                .expect("seed 1..3");
        }
        assert!(
            rb_store
                .append_record(
                    RetainedRecordInput {
                        span_id: 4,
                        epoch: 4,
                        scope_key: 0,
                        generation: 1,
                        kind: RetainedRecordKind::Fact,
                        payload: b"identical_leaf",
                    },
                    &fail_rb,
                    &crypto,
                    None,
                )
                .is_err()
        );
        assert!(
            fail_rb
                .inner
                .get_blob(
                    &public_retained_blob_key(&existing_leaf),
                    PUBLIC_RETAINED_LEAF_MAX_BYTES as u64
                )
                .expect("probe existing D1")
                .is_some(),
            "rollback must NEVER delete pre-existing content-addressed blob D1"
        );
    }

    #[test]
    fn encode_watermark_checkpoint_rejects_zero_scope_key_and_roundtrips_valid_entries() {
        let mut bad = BTreeMap::new();
        bad.insert(
            0u64,
            ScopeWatermark {
                latest_generation: 3,
                revoked: true,
            },
        );
        bad.insert(
            9u64,
            ScopeWatermark {
                latest_generation: 4,
                revoked: false,
            },
        );
        assert_eq!(
            encode_watermark_checkpoint(&bad),
            Err(RetainedStoreError::MalformedPayload)
        );

        let mut good = BTreeMap::new();
        good.insert(
            7u64,
            ScopeWatermark {
                latest_generation: 2,
                revoked: false,
            },
        );
        good.insert(
            42u64,
            ScopeWatermark {
                latest_generation: 9,
                revoked: true,
            },
        );
        let raw = encode_watermark_checkpoint(&good).expect("encode valid watermarks");
        let decoded = decode_watermark_checkpoint(&raw).expect("decode valid watermarks");
        assert_eq!(decoded, good);

        // Malformed second entry after a valid first entry must fail closed (and scrub map).
        let mut bad_second_reserved = raw.clone();
        bad_second_reserved
            [WATERMARK_CHECKPOINT_HEADER_BYTES + WATERMARK_CHECKPOINT_ENTRY_BYTES + 23] = 0x01;
        assert_eq!(
            decode_watermark_checkpoint(&bad_second_reserved),
            Err(RetainedStoreError::MalformedPayload)
        );
        let mut bad_second_unsorted = raw;
        let second_off = WATERMARK_CHECKPOINT_HEADER_BYTES + WATERMARK_CHECKPOINT_ENTRY_BYTES;
        bad_second_unsorted[second_off..second_off + 8].copy_from_slice(&7u64.to_le_bytes());
        assert_eq!(
            decode_watermark_checkpoint(&bad_second_unsorted),
            Err(RetainedStoreError::MalformedPayload)
        );
    }
}
