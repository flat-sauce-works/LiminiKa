// name: substrate/interpretation/codec/src/retained_store.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic `4^d` opaque folded retained store (`0 unsafe`, `0 float`, `0 std::fs`,
//! `0` external deps, WASM-compatible).
//!
//! Built strictly over existing `R1` primitives without reusing RAM-only `OverlayPool` (`INV-23`):
//! - **Public nodes**: portable `.lmnkb` (`CONTAINER_PROFILE_BASE = 4`, `CONTAINER_FLAG_LOCAL == 0`,
//!   covered `SECTION_KIND_PROVENANCE = 4` carrying up to `4` distinct child BLAKE3 digests in
//!   `parent_digests`, plus open extension sections `0x0500` node header and `0x0501` opaque record
//!   stream), persisted via [`LocalBlobStore`].
//! - **Confined nodes**: orthogonal `LMSN` two-tier DEK-wrap 4 KiB padded AEAD frames bound to
//!   `(domain_tag, space_binding_blake3)` via [`crate::retained_seal`], persisted via
//!   [`LocalBlobStore`], with `EA-04` move-only full-capacity `Drop` scrubbing, 3-depth `Release`,
//!   and irreversible `BroadcastProfile` lockout.
//! - **Structural revocation**: domain-agnostic `(scope_key, generation, RetainedRecordKind)`
//!   filtering deterministically drops superseded or revoked constraints on expansion.

use std::collections::BTreeMap;

use liminika_core::{BLAKE3_DIGEST_BYTES, HashScheme, SectionInput};
use liminika_liminal::Unclassified;

use crate::base_artifact::{BaseArtifactPolicy, encode_lmnkb_with_port, verify_lmnkb_with_port};
use crate::framing::{DigestPort, SignatureVerifierPort};
use crate::ports::{CryptoError, LocalBlobStore, SigningKeyPort, ct_eq_32};
use crate::provenance::{ArtifactOriginKind, ArtifactProvenance};
use crate::retained_seal::{
    MAX_RECORDS_PER_RETAINED_NODE, MAX_RETAINED_STORE_DEPTH, OpaqueRetainedRecord,
    RetainedRecordKind, RetainedRecordMeta, RetainedStoreError, compute_opaque_payload_digest,
    decode_opaque_records_stream, encode_opaque_records_stream, validate_distinct_nonzero_digests,
};

/// Open extension section ID `0x0500`: `40 B` `align(8)` folded retained node header in `.lmnkb`.
pub const SECTION_RETAINED_NODE_HEADER: u16 = 0x0500;
/// Open extension section ID `0x0501`: `align(8)` opaque retained record stream in `.lmnkb`.
pub const SECTION_RETAINED_RECORDS: u16 = 0x0501;
/// Exact wire byte length of [`RetainedNodeHeader`] (`40 B`, naturally 8-byte aligned).
pub const RETAINED_NODE_HEADER_BYTES: usize = 40;
/// Active wire schema version for [`RetainedNodeHeader`] (`1`).
pub const RETAINED_NODE_SCHEMA_V1: u16 = 1;
/// Branching width of the 4-way folded retained store (`4`).
pub const RETAINED_STORE_WIDTH: usize = 4;
/// Maximum permitted `.lmnkb` byte size for a single public retained leaf (`4 MiB`).
pub const PUBLIC_RETAINED_LEAF_MAX_BYTES: usize = 4 * 1024 * 1024;
/// Default maximum cold retained leaf nodes expanded in a single turn (`4`).
pub const DEFAULT_MAX_EXPAND_NODES_PER_TURN: usize = 4;
/// Maximum internal rollup nodes visited during one bounded range expansion (`32`, DoS guard).
pub const MAX_EXPAND_INTERNAL_NODES_PER_TURN: usize = 32;
/// Default maximum cumulative opaque payload bytes expanded in a single turn (`256 KiB`).
pub const DEFAULT_MAX_EXPAND_BYTES_PER_TURN: usize = 256 * 1024;
/// Default hard ceiling on total stored nodes per retained store instance (`4,096`).
pub const DEFAULT_MAX_STORED_NODES: usize = 4_096;
/// Default number of records buffered in a leaf before automatic 4-way rollup (`16`).
pub const DEFAULT_LEAF_RECORD_CAPACITY: usize = 16;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

fn encode_hex_32(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX_LOWER[usize::from(b >> 4)] as char);
        out.push(HEX_LOWER[usize::from(b & 0x0F)] as char);
    }
    out
}

/// Derives the deterministic POSIX [`LocalBlobStore`] key for a public `.lmnkb` retained node.
#[must_use]
pub fn public_retained_blob_key(node_blake3: &[u8; 32]) -> String {
    format!("ret/pub/{}.lmnkb", encode_hex_32(node_blake3))
}

/// Derives the deterministic POSIX [`LocalBlobStore`] key for a confined `LMSN` retained node.
#[must_use]
pub fn confined_retained_blob_key(node_blake3: &[u8; 32]) -> String {
    format!("ret/conf/{}.lmsn", encode_hex_32(node_blake3))
}

/// Bounded operational limits governing a [`PublicRetainedStore`] or
/// [`crate::confined_retained_store::ConfinedRetainedStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetainedStoreConfig {
    /// Number of records buffered per leaf before folding to cold storage (`1..=256`).
    pub leaf_record_capacity: usize,
    /// Maximum cold leaf nodes expanded per turn (`1..=4`).
    pub max_expand_nodes_per_turn: usize,
    /// Maximum cumulative opaque payload bytes expanded per turn (WASM32 OOM guard).
    pub max_expand_bytes_per_turn: usize,
    /// Maximum total persisted cold nodes retained by this store instance.
    pub max_stored_nodes: usize,
}

impl Default for RetainedStoreConfig {
    fn default() -> Self {
        Self {
            leaf_record_capacity: DEFAULT_LEAF_RECORD_CAPACITY,
            max_expand_nodes_per_turn: DEFAULT_MAX_EXPAND_NODES_PER_TURN,
            max_expand_bytes_per_turn: DEFAULT_MAX_EXPAND_BYTES_PER_TURN,
            max_stored_nodes: DEFAULT_MAX_STORED_NODES,
        }
    }
}

impl RetainedStoreConfig {
    /// Validates all store ceilings fail-closed.
    ///
    /// # Errors
    /// Returns [`RetainedStoreError::LimitExceeded`] when any configured bound is zero or exceeds
    /// hard architectural ceilings.
    pub const fn validate(&self) -> Result<(), RetainedStoreError> {
        if self.leaf_record_capacity == 0
            || self.leaf_record_capacity > MAX_RECORDS_PER_RETAINED_NODE
            || self.max_expand_nodes_per_turn == 0
            || self.max_expand_nodes_per_turn > RETAINED_STORE_WIDTH
            || self.max_expand_bytes_per_turn == 0
            || self.max_expand_bytes_per_turn > PUBLIC_RETAINED_LEAF_MAX_BYTES
            || self.max_stored_nodes == 0
        {
            return Err(RetainedStoreError::LimitExceeded);
        }
        Ok(())
    }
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

/// Compact frontier coordinate referencing one persisted cold node in [`LocalBlobStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RetainedNodeRef {
    /// Hierarchy depth (`0 = leaf`, `1..=8 = 4-way rollup`).
    pub depth: u8,
    /// Minimum logical epoch covered by this node.
    pub min_epoch: u64,
    /// Maximum logical epoch covered by this node.
    pub max_epoch: u64,
    /// Caller domain discriminator bound to this node.
    pub domain_tag: u64,
    /// Canonical `32 B` BLAKE3 digest authenticating this node.
    pub node_blake3: [u8; 32],
    /// Total records covered by this node (direct leaf count or folded subtree count).
    pub record_count: u32,
}

impl RetainedNodeRef {
    /// All-zero sentinel reference used for deterministic `EA-04` scrubbing.
    pub const ZEROED: Self = Self {
        depth: 0,
        min_epoch: 0,
        max_epoch: 0,
        domain_tag: 0,
        node_blake3: [0u8; 32],
        record_count: 0,
    };
}

/// Borrowed input describing one opaque record appended to a retained store.
#[derive(Debug, Clone, Copy)]
pub struct RetainedRecordInput<'a> {
    /// Monotonic caller-assigned span identifier.
    pub span_id: u64,
    /// Monotonic logical epoch at creation.
    pub epoch: u64,
    /// Optional non-zero structural scope identifier (`0` = unscoped).
    pub scope_key: u64,
    /// Monotonic generation within `scope_key`.
    pub generation: u64,
    /// Structural record kind (`Fact`, `Constraint`, or `RevocationTombstone`).
    pub kind: RetainedRecordKind,
    /// Arbitrary caller-owned opaque bytes.
    pub payload: &'a [u8],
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

/// Result of an atomic on-demand public retained expansion (`INV-11`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicRetainedExpansion {
    /// Active non-revoked, non-superseded opaque records in chronological `(epoch, span_id)` order.
    pub records: Vec<OpaqueRetainedRecord>,
    /// Verified cold node BLAKE3 references traversed during this expansion (ready for `0x0405`).
    pub expanded_node_refs: Vec<RetainedNodeRef>,
    /// Number of records excluded structurally by newer `generation` or `RevocationTombstone`.
    pub filtered_out_count: usize,
    /// Cumulative payload bytes across surviving `records`.
    pub total_payload_bytes: usize,
}

/// Summary produced by an atomic confined `LMSN` expansion (`0` raw bytes leaked outside
/// [`crate::retained_seal::ConfinedRetainedNode`]; non-`Copy`, zero-scrubbed on `Drop`).
pub struct ConfinedExpansionSummary {
    /// Number of decrypted `LMSN` leaf nodes opened.
    pub leaf_nodes_opened: usize,
    /// Number of active non-revoked confined records across opened leaves.
    pub active_records: usize,
    /// Number of confined records structurally filtered out by revocation or superseding.
    pub filtered_out_count: usize,
    /// Cumulative decrypted payload bytes across opened leaves.
    pub total_payload_bytes: usize,
}

impl ConfinedExpansionSummary {
    /// Zero-scrubs all expansion summary counts in place (`black_box(&mut ...)` + `SeqCst`).
    pub fn zero_scrub(&mut self) {
        crate::state_store::scrub_slot_in_place(&mut self.leaf_nodes_opened, 0);
        crate::state_store::scrub_slot_in_place(&mut self.active_records, 0);
        crate::state_store::scrub_slot_in_place(&mut self.filtered_out_count, 0);
        crate::state_store::scrub_slot_in_place(&mut self.total_payload_bytes, 0);
    }
}

impl std::fmt::Debug for ConfinedExpansionSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ConfinedExpansionSummary([REDACTED])")
    }
}

impl Drop for ConfinedExpansionSummary {
    fn drop(&mut self) {
        self.zero_scrub();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScopeWatermark {
    pub(crate) latest_generation: u64,
    pub(crate) revoked: bool,
}

impl ScopeWatermark {
    pub(crate) fn observe(&mut self, generation: u64, kind: RetainedRecordKind) {
        match kind {
            RetainedRecordKind::Fact => {}
            RetainedRecordKind::Constraint => {
                if generation > self.latest_generation {
                    self.latest_generation = generation;
                    self.revoked = false;
                }
            }
            RetainedRecordKind::RevocationTombstone => {
                if generation >= self.latest_generation {
                    self.latest_generation = generation;
                    self.revoked = true;
                }
            }
        }
    }

    #[inline]
    pub(crate) const fn allows_constraint(&self, generation: u64) -> bool {
        if self.revoked {
            generation > self.latest_generation
        } else {
            generation >= self.latest_generation
        }
    }
}

pub(crate) fn update_watermarks_from_meta(
    watermarks: &mut BTreeMap<u64, ScopeWatermark>,
    meta: &RetainedRecordMeta,
) {
    if meta.scope_key == 0 || meta.kind == RetainedRecordKind::Fact {
        return;
    }
    watermarks
        .entry(meta.scope_key)
        .and_modify(|wm| wm.observe(meta.generation, meta.kind))
        .or_insert_with(|| {
            let mut wm = ScopeWatermark {
                latest_generation: 0,
                revoked: false,
            };
            wm.observe(meta.generation, meta.kind);
            wm
        });
}

fn filter_active_public_records(
    records: Vec<OpaqueRetainedRecord>,
    base_watermarks: &BTreeMap<u64, ScopeWatermark>,
) -> (Vec<OpaqueRetainedRecord>, usize) {
    let mut merged = base_watermarks.clone();
    for rec in &records {
        update_watermarks_from_meta(&mut merged, &rec.meta);
    }
    let mut out = Vec::with_capacity(records.len());
    let mut filtered_out = 0usize;
    for rec in records {
        match rec.meta.kind {
            RetainedRecordKind::RevocationTombstone => {
                filtered_out = filtered_out.saturating_add(1);
            }
            RetainedRecordKind::Constraint if rec.meta.scope_key != 0 => {
                let keep = merged
                    .get(&rec.meta.scope_key)
                    .is_none_or(|wm| wm.allows_constraint(rec.meta.generation));
                if keep {
                    out.push(rec);
                } else {
                    filtered_out = filtered_out.saturating_add(1);
                }
            }
            RetainedRecordKind::Fact | RetainedRecordKind::Constraint => out.push(rec),
        }
    }
    out.sort_by_key(|r| (r.meta.epoch, r.meta.span_id));
    (out, filtered_out)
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
        encode_opaque_records_stream(input.records, max_rec_bytes)?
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

/// Borrowed range-expansion query passed to
/// [`PublicRetainedStore::expand_subtree_in_epoch_range`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PublicRetainedRangeQuery<'a> {
    /// Distinct non-zero root node BLAKE3 digests (`1..=max_expand_nodes_per_turn`).
    pub root_digests: &'a [[u8; 32]],
    /// Inclusive `(min_epoch, max_epoch)` window (`min_epoch <= max_epoch`).
    pub epoch_range: (u64, u64),
    /// Whether to include matching records currently buffered in the active leaf.
    pub include_active_leaf: bool,
}

/// Public-zone `4^d` deterministic opaque folded retained store backed by `.lmnkb`
/// (`0x0500`/`0x0501`) nodes persisted in [`LocalBlobStore`].
#[derive(Debug, Clone)]
pub struct PublicRetainedStore {
    domain_tag: u64,
    topology_crc32: u32,
    declared_license_spdx: String,
    producer_tag: String,
    config: RetainedStoreConfig,
    active_leaf: Vec<OpaqueRetainedRecord>,
    frontier: Vec<Vec<RetainedNodeRef>>,
    leaf_index: Vec<RetainedNodeRef>,
    scope_watermarks: BTreeMap<u64, ScopeWatermark>,
    total_nodes_stored: usize,
    total_records_appended: u64,
}

impl PublicRetainedStore {
    /// Creates an empty [`PublicRetainedStore`] configured with validated ceilings and provenance
    /// declaration tags.
    ///
    /// # Errors
    /// Returns [`RetainedStoreError`] if `config` or provenance metadata fails validation.
    pub fn new(
        domain_tag: u64,
        topology_crc32: u32,
        declared_license_spdx: impl Into<String>,
        producer_tag: impl Into<String>,
        config: RetainedStoreConfig,
    ) -> Result<Self, RetainedStoreError> {
        config.validate()?;
        let spdx = declared_license_spdx.into();
        let prod = producer_tag.into();
        let _ = ArtifactProvenance::new_root(
            ArtifactOriginKind::Observed,
            domain_tag,
            spdx.clone(),
            prod.clone(),
        )?;
        Ok(Self {
            domain_tag,
            topology_crc32,
            declared_license_spdx: spdx,
            producer_tag: prod,
            config,
            active_leaf: Vec::with_capacity(config.leaf_record_capacity),
            frontier: vec![Vec::new(); usize::from(MAX_RETAINED_STORE_DEPTH) + 1],
            leaf_index: Vec::new(),
            scope_watermarks: BTreeMap::new(),
            total_nodes_stored: 0,
            total_records_appended: 0,
        })
    }

    /// Returns the caller `domain_tag` bound to every `.lmnkb` node produced by this store.
    #[inline(always)]
    #[must_use]
    pub const fn domain_tag(&self) -> u64 {
        self.domain_tag
    }

    /// Returns the count of persisted cold nodes across all depths.
    #[inline(always)]
    #[must_use]
    pub const fn total_nodes_stored(&self) -> usize {
        self.total_nodes_stored
    }

    /// Returns total opaque records appended across this store's lifetime.
    #[inline(always)]
    #[must_use]
    pub const fn total_records_appended(&self) -> u64 {
        self.total_records_appended
    }

    /// Returns the current number of active frontier node references across all depths
    /// (bounded by `O(log_4 T)`).
    #[must_use]
    pub fn frontier_ref_count(&self) -> usize {
        self.frontier.iter().map(Vec::len).sum()
    }

    /// Returns the highest active hierarchy depth containing at least one frontier node.
    #[must_use]
    pub fn max_active_depth(&self) -> u8 {
        for d in (0..self.frontier.len()).rev() {
            if !self.frontier[d].is_empty() {
                return d as u8;
            }
        }
        0
    }

    /// Returns the currently buffered active-leaf record count (`0..leaf_record_capacity`).
    #[inline(always)]
    #[must_use]
    pub fn active_leaf_len(&self) -> usize {
        self.active_leaf.len()
    }

    /// Borrows all active frontier node references at `depth` (`0..=8`).
    #[must_use]
    pub fn frontier_at_depth(&self, depth: u8) -> &[RetainedNodeRef] {
        self.frontier
            .get(usize::from(depth))
            .map_or(&[], Vec::as_slice)
    }

    /// Borrows all persisted cold leaf references (`depth == 0`) in chronological order.
    #[must_use]
    pub fn leaf_refs(&self) -> &[RetainedNodeRef] {
        &self.leaf_index
    }

    /// Atomically appends one public opaque record, flushing the active leaf into `.lmnkb`
    /// storage and performing deterministic `4^d` rollups whenever `leaf_record_capacity` is
    /// reached (`INV-11`: zero in-memory state mutation on any encoding, cap, or storage failure).
    ///
    /// # Errors
    /// Returns [`RetainedStoreError`] on digest, encoding, node-cap, or storage failure.
    pub fn append_record(
        &mut self,
        input: RetainedRecordInput<'_>,
        store: &dyn LocalBlobStore,
        digest_port: &dyn DigestPort,
        signing_key: Option<&dyn SigningKeyPort>,
    ) -> Result<Vec<RetainedNodeRef>, RetainedStoreError> {
        if input.payload.len() > self.config.max_expand_bytes_per_turn {
            return Err(RetainedStoreError::LimitExceeded);
        }
        let payload_digest = compute_opaque_payload_digest(digest_port, input.payload)?;
        let meta = RetainedRecordMeta {
            span_id: input.span_id,
            epoch: input.epoch,
            scope_key: input.scope_key,
            generation: input.generation,
            kind: input.kind,
            payload_digest,
        };
        let next_record = OpaqueRetainedRecord {
            meta,
            payload: input.payload.to_vec(),
        };

        if self.active_leaf.len() + 1 < self.config.leaf_record_capacity {
            update_watermarks_from_meta(&mut self.scope_watermarks, &next_record.meta);
            self.active_leaf.push(next_record);
            self.total_records_appended = self.total_records_appended.saturating_add(1);
            return Ok(Vec::new());
        }

        let persisted =
            self.stage_and_commit_flush(Some(&next_record), store, digest_port, signing_key)?;
        update_watermarks_from_meta(&mut self.scope_watermarks, &next_record.meta);
        self.total_records_appended = self.total_records_appended.saturating_add(1);
        Ok(persisted)
    }

    /// Atomically flushes any buffered active-leaf records into a persisted `.lmnkb` leaf node
    /// and executes deterministic `4^d` rollups across saturated levels (`INV-11`).
    ///
    /// # Errors
    /// Returns [`RetainedStoreError`] on ceiling, encoding, or [`LocalBlobStore`] error.
    pub fn flush_active_leaf(
        &mut self,
        store: &dyn LocalBlobStore,
        digest_port: &dyn DigestPort,
        signing_key: Option<&dyn SigningKeyPort>,
    ) -> Result<Vec<RetainedNodeRef>, RetainedStoreError> {
        if self.active_leaf.is_empty() {
            return Ok(Vec::new());
        }
        self.stage_and_commit_flush(None, store, digest_port, signing_key)
    }

    fn stage_and_commit_flush(
        &mut self,
        extra_record: Option<&OpaqueRetainedRecord>,
        store: &dyn LocalBlobStore,
        digest_port: &dyn DigestPort,
        signing_key: Option<&dyn SigningKeyPort>,
    ) -> Result<Vec<RetainedNodeRef>, RetainedStoreError> {
        let mut borrowed: Vec<(RetainedRecordMeta, &[u8])> =
            Vec::with_capacity(self.active_leaf.len() + usize::from(extra_record.is_some()));
        let mut min_epoch = u64::MAX;
        let mut max_epoch = 0u64;
        let mut total_payload_bytes = 0u64;
        for rec in self.active_leaf.iter().chain(extra_record) {
            min_epoch = min_epoch.min(rec.meta.epoch);
            max_epoch = max_epoch.max(rec.meta.epoch);
            total_payload_bytes = total_payload_bytes.saturating_add(rec.payload.len() as u64);
            borrowed.push((rec.meta, rec.payload.as_slice()));
        }
        if borrowed.is_empty() {
            return Ok(Vec::new());
        }

        let mut next_frontier = self.frontier.clone();
        let mut staged_blobs: Vec<(String, Vec<u8>, RetainedNodeRef)> = Vec::new();
        let mut next_total_nodes = self.total_nodes_stored;

        if next_total_nodes >= self.config.max_stored_nodes {
            return Err(RetainedStoreError::LimitExceeded);
        }
        let leaf_hdr = RetainedNodeHeader {
            schema_version: RETAINED_NODE_SCHEMA_V1,
            depth: 0,
            child_count: 0,
            record_count: borrowed.len() as u32,
            min_epoch,
            max_epoch,
            total_payload_bytes,
            node_flags: 0,
        };
        let leaf_in = PublicRetainedNodeEncodeInput {
            domain_tag: self.domain_tag,
            topology_crc32: self.topology_crc32,
            header: leaf_hdr,
            child_digests: &[],
            records: &borrowed,
            declared_license_spdx: &self.declared_license_spdx,
            producer_tag: &self.producer_tag,
        };
        let (leaf_bytes, leaf_digest) =
            encode_public_retained_node_lmnkb(&leaf_in, digest_port, signing_key)?;
        let leaf_ref = RetainedNodeRef {
            depth: 0,
            min_epoch,
            max_epoch,
            domain_tag: self.domain_tag,
            node_blake3: leaf_digest,
            record_count: borrowed.len() as u32,
        };
        staged_blobs.push((public_retained_blob_key(&leaf_digest), leaf_bytes, leaf_ref));
        next_frontier[0].push(leaf_ref);
        next_total_nodes = next_total_nodes.saturating_add(1);

        let mut depth = 0usize;
        while depth < usize::from(MAX_RETAINED_STORE_DEPTH)
            && next_frontier[depth].len() >= RETAINED_STORE_WIDTH
        {
            if next_total_nodes >= self.config.max_stored_nodes {
                return Err(RetainedStoreError::LimitExceeded);
            }
            let children: [RetainedNodeRef; RETAINED_STORE_WIDTH] = [
                next_frontier[depth][0],
                next_frontier[depth][1],
                next_frontier[depth][2],
                next_frontier[depth][3],
            ];
            let child_digests: [[u8; 32]; RETAINED_STORE_WIDTH] = [
                children[0].node_blake3,
                children[1].node_blake3,
                children[2].node_blake3,
                children[3].node_blake3,
            ];
            let p_min_epoch = children.iter().map(|c| c.min_epoch).min().unwrap_or(0);
            let p_max_epoch = children.iter().map(|c| c.max_epoch).max().unwrap_or(0);
            let total_records: u32 = children
                .iter()
                .fold(0u32, |acc, c| acc.saturating_add(c.record_count));
            let next_depth = (depth + 1) as u8;
            let hdr = RetainedNodeHeader {
                schema_version: RETAINED_NODE_SCHEMA_V1,
                depth: next_depth,
                child_count: RETAINED_STORE_WIDTH as u8,
                record_count: 0,
                min_epoch: p_min_epoch,
                max_epoch: p_max_epoch,
                total_payload_bytes: 0,
                node_flags: 0,
            };
            let enc_in = PublicRetainedNodeEncodeInput {
                domain_tag: self.domain_tag,
                topology_crc32: self.topology_crc32,
                header: hdr,
                child_digests: &child_digests,
                records: &[],
                declared_license_spdx: &self.declared_license_spdx,
                producer_tag: &self.producer_tag,
            };
            let (bytes, digest) =
                encode_public_retained_node_lmnkb(&enc_in, digest_port, signing_key)?;
            let parent_ref = RetainedNodeRef {
                depth: next_depth,
                min_epoch: p_min_epoch,
                max_epoch: p_max_epoch,
                domain_tag: self.domain_tag,
                node_blake3: digest,
                record_count: total_records,
            };
            staged_blobs.push((public_retained_blob_key(&digest), bytes, parent_ref));
            next_frontier[depth].drain(0..RETAINED_STORE_WIDTH);
            next_frontier[depth + 1].push(parent_ref);
            next_total_nodes = next_total_nodes.saturating_add(1);
            depth += 1;
        }

        let mut written_keys: Vec<&str> = Vec::with_capacity(staged_blobs.len());
        for (key, bytes, _) in &staged_blobs {
            if let Err(err) = store.put_blob(key, bytes) {
                for written in written_keys.iter().rev() {
                    let _ = store.delete_blob(written);
                }
                return Err(RetainedStoreError::from(err));
            }
            written_keys.push(key.as_str());
        }

        let persisted: Vec<RetainedNodeRef> = staged_blobs.iter().map(|(_, _, r)| *r).collect();
        self.active_leaf.clear();
        self.frontier = next_frontier;
        self.leaf_index.push(leaf_ref);
        self.total_nodes_stored = next_total_nodes;
        Ok(persisted)
    }

    /// Structurally revokes `scope_key` up to `generation` at Depth 1 (Scope Mask; leaves cold
    /// `.lmnkb` nodes intact while hiding matching old constraints on every future expansion).
    pub fn mask_scope_depth1(&mut self, scope_key: u64, generation: u64) {
        if scope_key == 0 {
            return;
        }
        self.scope_watermarks
            .entry(scope_key)
            .and_modify(|wm| wm.observe(generation, RetainedRecordKind::RevocationTombstone))
            .or_insert(ScopeWatermark {
                latest_generation: generation,
                revoked: true,
            });
    }

    /// Verifies one internal public rollup node (`depth >= 1`) and returns its `1..=4` child
    /// digests for bounded `O(d)` drill-down across arbitrary `depth >= 2` hierarchies.
    ///
    /// # Errors
    /// Returns [`RetainedStoreError`] on missing blob, tamper, domain/digest mismatch, or leaf
    /// node input (`depth == 0`).
    pub fn inspect_node_children(
        &self,
        node_digest: &[u8; 32],
        store: &dyn LocalBlobStore,
        policy: &BaseArtifactPolicy,
        digest_port: &dyn DigestPort,
        sig_port: &dyn SignatureVerifierPort,
    ) -> Result<PublicRollupInspection, RetainedStoreError> {
        let key = public_retained_blob_key(node_digest);
        let Some(raw) = store.get_blob(&key, PUBLIC_RETAINED_LEAF_MAX_BYTES as u64)? else {
            return Err(RetainedStoreError::MissingNode);
        };
        let decoded = decode_public_retained_node_lmnkb(
            &raw,
            self.domain_tag,
            Some(node_digest),
            policy,
            digest_port,
            sig_port,
        )?;
        if decoded.header.depth == 0 {
            return Err(RetainedStoreError::MalformedPayload);
        }
        Ok(PublicRollupInspection {
            node_ref: RetainedNodeRef {
                depth: decoded.header.depth,
                min_epoch: decoded.header.min_epoch,
                max_epoch: decoded.header.max_epoch,
                domain_tag: decoded.domain_tag,
                node_blake3: decoded.node_blake3,
                record_count: decoded.header.record_count,
            },
            child_digests: decoded.child_digests,
        })
    }

    /// Atomically verifies and expands `1..=max_expand_nodes_per_turn` distinct cold `.lmnkb`
    /// node digests from `store`, enforcing strict descending depth (`child.depth < parent.depth`),
    /// parent-child epoch containment, cumulative byte caps, `domain_tag` match, and structural
    /// old-constraint revocation (`INV-11`).
    ///
    /// For `depth >= 2` rollups covering more than `max_expand_nodes_per_turn` leaves, use
    /// [`Self::inspect_node_children`] or [`Self::expand_subtree_in_epoch_range`] to drill down
    /// within bounded per-turn cost.
    ///
    /// # Errors
    /// Returns [`RetainedStoreError`] (`Lacuna::Exterior` for missing/I/O/PQ scheme,
    /// `Lacuna::Undefined` for tamper, digest/domain mismatch, duplicate target, cycle, or cap
    /// violation).
    pub fn expand_nodes(
        &self,
        target_digests: &[[u8; 32]],
        include_active_leaf: bool,
        store: &dyn LocalBlobStore,
        policy: &BaseArtifactPolicy,
        digest_port: &dyn DigestPort,
        sig_port: &dyn SignatureVerifierPort,
    ) -> Result<PublicRetainedExpansion, RetainedStoreError> {
        let mut state = PublicExpandState {
            store,
            policy,
            digest_port,
            sig_port,
            epoch_filter: None,
            internal_nodes_visited: 0,
            leaf_nodes_expanded: 0,
            cumulative_bytes: 0,
            expanded_refs: Vec::new(),
            staged_records: Vec::new(),
        };
        self.expand_with_state(target_digests, include_active_leaf, &mut state)
    }

    /// Atomically drills through arbitrary `depth >= 2` public rollup roots, pruning subtrees
    /// disjoint from `query.epoch_range` while enforcing strict descending depth, epoch
    /// containment, internal-node visit ceilings (`<= 32`), and leaf/byte caps (`INV-11`).
    ///
    /// # Errors
    /// Returns [`RetainedStoreError`] on inverted range, duplicate target, missing blob, tamper,
    /// cycle/epoch containment violation, or leaf/internal-node/byte cap overflow.
    pub fn expand_subtree_in_epoch_range(
        &self,
        query: PublicRetainedRangeQuery<'_>,
        store: &dyn LocalBlobStore,
        policy: &BaseArtifactPolicy,
        digest_port: &dyn DigestPort,
        sig_port: &dyn SignatureVerifierPort,
    ) -> Result<PublicRetainedExpansion, RetainedStoreError> {
        if query.epoch_range.0 > query.epoch_range.1 {
            return Err(RetainedStoreError::CycleOrDepthViolation);
        }
        let mut state = PublicExpandState {
            store,
            policy,
            digest_port,
            sig_port,
            epoch_filter: Some(query.epoch_range),
            internal_nodes_visited: 0,
            leaf_nodes_expanded: 0,
            cumulative_bytes: 0,
            expanded_refs: Vec::new(),
            staged_records: Vec::new(),
        };
        self.expand_with_state(query.root_digests, query.include_active_leaf, &mut state)
    }

    fn expand_with_state(
        &self,
        target_digests: &[[u8; 32]],
        include_active_leaf: bool,
        state: &mut PublicExpandState<'_>,
    ) -> Result<PublicRetainedExpansion, RetainedStoreError> {
        if target_digests.len() > self.config.max_expand_nodes_per_turn {
            return Err(RetainedStoreError::LimitExceeded);
        }
        validate_distinct_nonzero_digests(target_digests)?;
        if target_digests.is_empty() && !include_active_leaf {
            return Ok(PublicRetainedExpansion {
                records: Vec::new(),
                expanded_node_refs: Vec::new(),
                filtered_out_count: 0,
                total_payload_bytes: 0,
            });
        }

        for &digest in target_digests {
            self.expand_single_node_recursive(digest, None, state)?;
        }

        if include_active_leaf {
            for rec in &self.active_leaf {
                if let Some((min_e, max_e)) = state.epoch_filter
                    && (rec.meta.epoch < min_e || rec.meta.epoch > max_e)
                {
                    continue;
                }
                state.cumulative_bytes = state
                    .cumulative_bytes
                    .checked_add(rec.payload.len())
                    .ok_or(RetainedStoreError::LimitExceeded)?;
                if state.cumulative_bytes > self.config.max_expand_bytes_per_turn {
                    return Err(RetainedStoreError::LimitExceeded);
                }
                state.staged_records.push(rec.clone());
            }
        }

        let (records, filtered_out_count) = filter_active_public_records(
            core::mem::take(&mut state.staged_records),
            &self.scope_watermarks,
        );
        let total_payload_bytes = records.iter().map(|r| r.payload.len()).sum();

        Ok(PublicRetainedExpansion {
            records,
            expanded_node_refs: core::mem::take(&mut state.expanded_refs),
            filtered_out_count,
            total_payload_bytes,
        })
    }

    fn expand_single_node_recursive(
        &self,
        expected_digest: [u8; 32],
        parent_bounds: Option<(u8, u64, u64)>,
        state: &mut PublicExpandState<'_>,
    ) -> Result<(), RetainedStoreError> {
        let key = public_retained_blob_key(&expected_digest);
        let Some(raw) = state
            .store
            .get_blob(&key, PUBLIC_RETAINED_LEAF_MAX_BYTES as u64)?
        else {
            return Err(RetainedStoreError::MissingNode);
        };
        let decoded = decode_public_retained_node_lmnkb(
            &raw,
            self.domain_tag,
            Some(&expected_digest),
            state.policy,
            state.digest_port,
            state.sig_port,
        )?;
        if let Some((p_depth, p_min, p_max)) = parent_bounds
            && (decoded.header.depth >= p_depth
                || decoded.header.min_epoch < p_min
                || decoded.header.max_epoch > p_max)
        {
            return Err(RetainedStoreError::CycleOrDepthViolation);
        }

        if let Some((req_min, req_max)) = state.epoch_filter
            && (decoded.header.max_epoch < req_min || decoded.header.min_epoch > req_max)
        {
            return Ok(());
        }

        state.expanded_refs.push(RetainedNodeRef {
            depth: decoded.header.depth,
            min_epoch: decoded.header.min_epoch,
            max_epoch: decoded.header.max_epoch,
            domain_tag: decoded.domain_tag,
            node_blake3: decoded.node_blake3,
            record_count: decoded.header.record_count,
        });

        if decoded.header.depth == 0 {
            state.leaf_nodes_expanded = state.leaf_nodes_expanded.saturating_add(1);
            if state.leaf_nodes_expanded > self.config.max_expand_nodes_per_turn {
                return Err(RetainedStoreError::LimitExceeded);
            }
            for rec in decoded.records {
                if let Some((req_min, req_max)) = state.epoch_filter
                    && (rec.meta.epoch < req_min || rec.meta.epoch > req_max)
                {
                    continue;
                }
                state.cumulative_bytes = state
                    .cumulative_bytes
                    .checked_add(rec.payload.len())
                    .ok_or(RetainedStoreError::LimitExceeded)?;
                if state.cumulative_bytes > self.config.max_expand_bytes_per_turn {
                    return Err(RetainedStoreError::LimitExceeded);
                }
                state.staged_records.push(rec);
            }
            return Ok(());
        }

        state.internal_nodes_visited = state.internal_nodes_visited.saturating_add(1);
        if state.internal_nodes_visited > MAX_EXPAND_INTERNAL_NODES_PER_TURN {
            return Err(RetainedStoreError::LimitExceeded);
        }
        let bounds = (
            decoded.header.depth,
            decoded.header.min_epoch,
            decoded.header.max_epoch,
        );
        for child_digest in decoded.child_digests {
            if state.epoch_filter.is_none()
                && state.leaf_nodes_expanded >= self.config.max_expand_nodes_per_turn
            {
                return Err(RetainedStoreError::LimitExceeded);
            }
            self.expand_single_node_recursive(child_digest, Some(bounds), state)?;
        }
        Ok(())
    }

    /// Selects up to `max_leaves` (`<= max_expand_nodes_per_turn`) persisted cold leaf digests
    /// overlapping `[min_epoch, max_epoch]` (most recent first) for bounded on-demand expansion.
    #[must_use]
    pub fn select_leaf_digests_in_epoch_range(
        &self,
        min_epoch: u64,
        max_epoch: u64,
        max_leaves: usize,
    ) -> Vec<[u8; 32]> {
        let cap = max_leaves.min(self.config.max_expand_nodes_per_turn);
        let mut out = Vec::with_capacity(cap);
        for leaf in self.leaf_index.iter().rev() {
            if out.len() >= cap {
                break;
            }
            if leaf.max_epoch >= min_epoch && leaf.min_epoch <= max_epoch {
                out.push(leaf.node_blake3);
            }
        }
        out.reverse();
        out
    }
}

struct PublicExpandState<'a> {
    store: &'a dyn LocalBlobStore,
    policy: &'a BaseArtifactPolicy,
    digest_port: &'a dyn DigestPort,
    sig_port: &'a dyn SignatureVerifierPort,
    epoch_filter: Option<(u64, u64)>,
    internal_nodes_visited: usize,
    leaf_nodes_expanded: usize,
    cumulative_bytes: usize,
    expanded_refs: Vec<RetainedNodeRef>,
    staged_records: Vec<OpaqueRetainedRecord>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PublicRetainedStore>();
};

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::framing::CoreCryptoError;
    use crate::ports::{MemoryBlobStore, StorageError};
    use crate::trace_codec::RejectAllSignatureVerifier;
    use liminika_liminal::Lacuna;

    struct TestRetainedCrypto;

    fn fnv_mix(seed: u64, data: &[u8]) -> u64 {
        let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
        for &b in data {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    }

    impl DigestPort for TestRetainedCrypto {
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

    struct FailingIoBlobStore;
    impl LocalBlobStore for FailingIoBlobStore {
        fn put_blob(&self, _: &str, _: &[u8]) -> Result<(), StorageError> {
            Err(StorageError::TransientIo(std::io::ErrorKind::Interrupted))
        }
        fn get_blob(&self, _: &str, _: u64) -> Result<Option<Vec<u8>>, StorageError> {
            Err(StorageError::TransientIo(std::io::ErrorKind::NotFound))
        }
        fn delete_blob(&self, _: &str) -> Result<(), StorageError> {
            Err(StorageError::PathGuard(
                crate::path_policy::PathGuardError::EmptyPath,
            ))
        }
    }

    struct FailOnNthPutStore {
        inner: MemoryBlobStore,
        fail_on: usize,
        puts: AtomicUsize,
    }

    impl LocalBlobStore for FailOnNthPutStore {
        fn put_blob(&self, key: &str, bytes: &[u8]) -> Result<(), StorageError> {
            let n = self.puts.fetch_add(1, Ordering::SeqCst) + 1;
            if n == self.fail_on {
                return Err(StorageError::TransientIo(std::io::ErrorKind::WriteZero));
            }
            self.inner.put_blob(key, bytes)
        }
        fn get_blob(&self, key: &str, max: u64) -> Result<Option<Vec<u8>>, StorageError> {
            self.inner.get_blob(key, max)
        }
        fn delete_blob(&self, key: &str) -> Result<(), StorageError> {
            self.inner.delete_blob(key)
        }
    }

    #[test]
    fn public_4way_rollup_depth2_atomicity_epoch_containment_and_revocation() {
        let crypto = TestRetainedCrypto;
        let store = MemoryBlobStore::new();
        let domain = 0x8000_0042u64;
        let cfg = RetainedStoreConfig {
            leaf_record_capacity: 2,
            max_expand_nodes_per_turn: 4,
            max_expand_bytes_per_turn: 8_192,
            max_stored_nodes: 256,
        };
        let mut retained = PublicRetainedStore::new(
            domain,
            0x1234_5678,
            "MIT OR Apache-2.0",
            "retained-test",
            cfg,
        )
        .expect("public retained store");

        // 32 records -> 16 leaves -> 4 depth-1 rollups -> 1 depth-2 rollup.
        for i in 0u64..32 {
            let (scope_key, generation, kind, payload): (u64, u64, RetainedRecordKind, &[u8]) =
                match i {
                    0 => (10, 1, RetainedRecordKind::Constraint, b"old-constraint-s10"),
                    2 => (20, 1, RetainedRecordKind::Constraint, b"old-constraint-s20"),
                    5 => (
                        0,
                        0,
                        RetainedRecordKind::Fact,
                        b"C:\\Users\\opaque\\binary\x00\xFF",
                    ),
                    9 => (10, 2, RetainedRecordKind::RevocationTombstone, b""),
                    11 => (20, 2, RetainedRecordKind::Constraint, b"new-constraint-s20"),
                    _ => (0, 0, RetainedRecordKind::Fact, b"fact-payload"),
                };
            let _ = retained
                .append_record(
                    RetainedRecordInput {
                        span_id: i + 1,
                        epoch: i + 1,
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
        assert_eq!(retained.leaf_refs().len(), 16);
        assert_eq!(retained.frontier_at_depth(2).len(), 1);
        assert_eq!(retained.max_active_depth(), 2);

        // Depth-2 one-hop drill-down via inspect_node_children + bounded range expansion.
        let depth2_root = retained.frontier_at_depth(2)[0].node_blake3;
        let insp = retained
            .inspect_node_children(
                &depth2_root,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &RejectAllSignatureVerifier,
            )
            .expect("inspect depth-2 root");
        assert_eq!(insp.node_ref.depth, 2);
        assert_eq!(insp.child_digests.len(), 4);

        let range_exp = retained
            .expand_subtree_in_epoch_range(
                PublicRetainedRangeQuery {
                    root_digests: &[depth2_root],
                    epoch_range: (1, 8),
                    include_active_leaf: false,
                },
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &RejectAllSignatureVerifier,
            )
            .expect("expand depth-2 range 1..=8");
        assert!(
            range_exp
                .records
                .iter()
                .all(|r| r.payload != b"old-constraint-s10" && r.payload != b"old-constraint-s20")
        );
        assert!(
            range_exp
                .records
                .iter()
                .any(|r| r.payload == b"C:\\Users\\opaque\\binary\x00\xFF")
        );

        // Unfiltered expand of depth-2 root still enforces max_expand_nodes_per_turn <= 4.
        assert_eq!(
            retained
                .expand_nodes(
                    &[depth2_root],
                    false,
                    &store,
                    &BaseArtifactPolicy::RequireContentHash,
                    &crypto,
                    &RejectAllSignatureVerifier,
                )
                .unwrap_err(),
            RetainedStoreError::LimitExceeded
        );

        // Reject duplicate target digests and parent-child epoch containment violation.
        let leaf0_digest = retained.leaf_refs()[0].node_blake3;
        assert_eq!(
            retained
                .expand_nodes(
                    &[leaf0_digest, leaf0_digest],
                    false,
                    &store,
                    &BaseArtifactPolicy::RequireContentHash,
                    &crypto,
                    &RejectAllSignatureVerifier,
                )
                .unwrap_err(),
            RetainedStoreError::MalformedPayload
        );
        let bad_epoch_hdr = RetainedNodeHeader {
            schema_version: RETAINED_NODE_SCHEMA_V1,
            depth: 1,
            child_count: 1,
            record_count: 0,
            min_epoch: 10,
            max_epoch: 20,
            total_payload_bytes: 0,
            node_flags: 0,
        };
        let (be_bytes, be_digest) = encode_public_retained_node_lmnkb(
            &PublicRetainedNodeEncodeInput {
                domain_tag: domain,
                topology_crc32: 0x1234_5678,
                header: bad_epoch_hdr,
                child_digests: &[leaf0_digest],
                records: &[],
                declared_license_spdx: "MIT",
                producer_tag: "epoch-violation",
            },
            &crypto,
            None,
        )
        .expect("encode bad epoch parent");
        store
            .put_blob(&public_retained_blob_key(&be_digest), &be_bytes)
            .expect("put bad epoch parent");
        assert_eq!(
            retained
                .expand_nodes(
                    &[be_digest],
                    false,
                    &store,
                    &BaseArtifactPolicy::RequireContentHash,
                    &crypto,
                    &RejectAllSignatureVerifier,
                )
                .unwrap_err(),
            RetainedStoreError::CycleOrDepthViolation
        );

        // Reject depth > 0 && record_count > 0.
        assert_eq!(
            RetainedNodeHeader {
                schema_version: RETAINED_NODE_SCHEMA_V1,
                depth: 1,
                child_count: 1,
                record_count: 1,
                min_epoch: 1,
                max_epoch: 2,
                total_payload_bytes: 4,
                node_flags: 0,
            }
            .to_le_bytes()
            .unwrap_err(),
            RetainedStoreError::MalformedPayload
        );

        // Missing & I/O errors classify as Lacuna::Exterior.
        let miss = retained
            .expand_nodes(
                &[[0xEEu8; 32]],
                false,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &RejectAllSignatureVerifier,
            )
            .unwrap_err();
        assert_eq!(miss, RetainedStoreError::MissingNode);
        assert_eq!(miss.lacuna(), Lacuna::Exterior);

        let io_err = retained
            .expand_nodes(
                &[leaf0_digest],
                false,
                &FailingIoBlobStore,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &RejectAllSignatureVerifier,
            )
            .unwrap_err();
        assert!(matches!(io_err, RetainedStoreError::StorageIo(_)));
        assert_eq!(io_err.lacuna(), Lacuna::Exterior);

        // INV-11 atomicity: storage failure during flush/rollup leaves store state unchanged.
        let fail_store = FailOnNthPutStore {
            inner: MemoryBlobStore::new(),
            fail_on: 5, // fails on the depth-1 rollup write after 4th leaf write
            puts: AtomicUsize::new(0),
        };
        let mut atomic_store =
            PublicRetainedStore::new(domain, 0x1234_5678, "MIT OR Apache-2.0", "atomic-test", cfg)
                .expect("atomic");
        for i in 0u64..7 {
            let _ = atomic_store
                .append_record(
                    RetainedRecordInput {
                        span_id: i + 1,
                        epoch: i + 1,
                        scope_key: 0,
                        generation: 1,
                        kind: RetainedRecordKind::Fact,
                        payload: b"ok",
                    },
                    &fail_store,
                    &crypto,
                    None,
                )
                .expect("pre-fail append");
        }
        let pre_nodes = atomic_store.total_nodes_stored();
        let pre_records = atomic_store.total_records_appended();
        let pre_active = atomic_store.active_leaf_len();
        let err = atomic_store
            .append_record(
                RetainedRecordInput {
                    span_id: 8,
                    epoch: 8,
                    scope_key: 99,
                    generation: 5,
                    kind: RetainedRecordKind::RevocationTombstone,
                    payload: b"",
                },
                &fail_store,
                &crypto,
                None,
            )
            .unwrap_err();
        assert!(matches!(err, RetainedStoreError::StorageIo(_)));
        assert_eq!(atomic_store.total_nodes_stored(), pre_nodes);
        assert_eq!(atomic_store.total_records_appended(), pre_records);
        assert_eq!(atomic_store.active_leaf_len(), pre_active);
    }
}
