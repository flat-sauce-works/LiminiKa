// name: substrate/interpretation/codec/src/memory_pyramid.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Domain-agnostic `4^d` opaque folded long-term memory pyramid (`0 unsafe`, `0 float`,
//! `0 std::fs`, `0` external deps, WASM-compatible).
//!
//! Built strictly over existing `R1` primitives without reusing RAM-only `OverlayPool` (`INV-23`):
//! - **Public nodes**: portable `.lmnkb` (`CONTAINER_PROFILE_BASE = 4`, `CONTAINER_FLAG_LOCAL == 0`,
//!   covered `SECTION_KIND_PROVENANCE = 4` carrying up to `4` child BLAKE3 digests in
//!   `parent_digests`, plus open extension sections `0x0500` node header and `0x0501` opaque record
//!   stream), persisted via [`LocalBlobStore`].
//! - **Confined nodes**: orthogonal `LMM2` two-tier DEK-wrap 4 KiB padded AEAD envelopes bound to
//!   `(domain_tag, space_binding_blake3)` via [`crate::memory_seal`], persisted via
//!   [`LocalBlobStore`], with `EA-04` move-only full-capacity `Drop` scrubbing, 3-depth `Release`,
//!   and irreversible `BroadcastProfile` lockout.
//! - **Structural revocation**: domain-agnostic `(scope_key, generation, MemoryRecordKind)`
//!   filtering deterministically drops superseded or revoked constraints on expansion.

use std::collections::BTreeMap;

use liminika_core::{BLAKE3_DIGEST_BYTES, HashScheme, SectionInput};
use liminika_liminal::Unclassified;

use crate::base_artifact::{BaseArtifactPolicy, encode_lmnkb_with_port, verify_lmnkb_with_port};
use crate::framing::{DigestPort, SignatureVerifierPort};
use crate::memory_seal::{
    MAX_MEMORY_PYRAMID_DEPTH, MAX_RECORDS_PER_MEMORY_NODE, MemoryPyramidError, MemoryRecordKind,
    MemoryRecordMeta, OpaqueMemoryRecord, compute_opaque_payload_digest,
    decode_opaque_records_stream, encode_opaque_records_stream,
};
use crate::ports::{CryptoError, LocalBlobStore, SigningKeyPort, ct_eq_32};
use crate::provenance::{ArtifactOriginKind, ArtifactProvenance};

/// Open extension section ID `0x0500`: `40 B` `align(8)` folded memory node header inside `.lmnkb`.
pub const SECTION_MEMORY_NODE_HEADER: u16 = 0x0500;
/// Open extension section ID `0x0501`: `align(8)` opaque memory record stream inside `.lmnkb`.
pub const SECTION_MEMORY_RECORDS: u16 = 0x0501;
/// Exact wire byte length of [`MemoryNodeHeader`] (`40 B`, naturally 8-byte aligned).
pub const MEMORY_NODE_HEADER_BYTES: usize = 40;
/// Active wire schema version for [`MemoryNodeHeader`] (`1`).
pub const MEMORY_NODE_SCHEMA_V1: u16 = 1;
/// Branching width of the 4-way folded memory pyramid (`4`).
pub const MEMORY_PYRAMID_WIDTH: usize = 4;
/// Maximum permitted `.lmnkb` byte size for a single public memory leaf (`4 MiB`).
pub const PUBLIC_MEMORY_LEAF_MAX_BYTES: usize = 4 * 1024 * 1024;
/// Default maximum cold memory nodes expanded in a single turn (`4`).
pub const DEFAULT_MAX_EXPAND_NODES_PER_TURN: usize = 4;
/// Default maximum cumulative opaque payload bytes expanded in a single turn (`256 KiB`).
pub const DEFAULT_MAX_EXPAND_BYTES_PER_TURN: usize = 256 * 1024;
/// Default hard ceiling on total stored nodes per pyramid instance (`4,096`).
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

/// Derives the deterministic POSIX [`LocalBlobStore`] key for a public `.lmnkb` memory node.
#[must_use]
pub fn public_memory_blob_key(node_blake3: &[u8; 32]) -> String {
    format!("mem/pub/{}.lmnkb", encode_hex_32(node_blake3))
}

/// Derives the deterministic POSIX [`LocalBlobStore`] key for a confined `LMM2` memory node.
#[must_use]
pub fn confined_memory_blob_key(node_blake3: &[u8; 32]) -> String {
    format!("mem/conf/{}.lmm2", encode_hex_32(node_blake3))
}

/// Bounded operational limits governing a [`PublicMemoryPyramid`] or
/// [`crate::confined_memory_pyramid::ConfinedMemoryPyramid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPyramidConfig {
    /// Number of records buffered per leaf before folding to cold storage (`1..=256`).
    pub leaf_record_capacity: usize,
    /// Maximum cold leaf nodes expanded per turn (`1..=4`).
    pub max_expand_nodes_per_turn: usize,
    /// Maximum cumulative opaque payload bytes expanded per turn (WASM32 OOM guard).
    pub max_expand_bytes_per_turn: usize,
    /// Maximum total persisted cold nodes retained by this pyramid instance.
    pub max_stored_nodes: usize,
}

impl Default for MemoryPyramidConfig {
    fn default() -> Self {
        Self {
            leaf_record_capacity: DEFAULT_LEAF_RECORD_CAPACITY,
            max_expand_nodes_per_turn: DEFAULT_MAX_EXPAND_NODES_PER_TURN,
            max_expand_bytes_per_turn: DEFAULT_MAX_EXPAND_BYTES_PER_TURN,
            max_stored_nodes: DEFAULT_MAX_STORED_NODES,
        }
    }
}

impl MemoryPyramidConfig {
    /// Validates all pyramid ceilings fail-closed.
    ///
    /// # Errors
    /// Returns [`MemoryPyramidError::LimitExceeded`] when any configured bound is zero or exceeds
    /// hard architectural ceilings.
    pub const fn validate(&self) -> Result<(), MemoryPyramidError> {
        if self.leaf_record_capacity == 0
            || self.leaf_record_capacity > MAX_RECORDS_PER_MEMORY_NODE
            || self.max_expand_nodes_per_turn == 0
            || self.max_expand_nodes_per_turn > MEMORY_PYRAMID_WIDTH
            || self.max_expand_bytes_per_turn == 0
            || self.max_expand_bytes_per_turn > PUBLIC_MEMORY_LEAF_MAX_BYTES
            || self.max_stored_nodes == 0
        {
            return Err(MemoryPyramidError::LimitExceeded);
        }
        Ok(())
    }
}

/// Fixed `40 B` `align(8)` metadata header carried in `.lmnkb` section `0x0500`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryNodeHeader {
    /// Schema revision (`MEMORY_NODE_SCHEMA_V1 = 1`).
    pub schema_version: u16,
    /// Node depth (`0 = leaf`, `1..=8 = 4-way rollup`).
    pub depth: u8,
    /// Number of child digests recorded in `SECTION_KIND_PROVENANCE` (`0` on leaf, `1..=4` on
    /// rollup).
    pub child_count: u8,
    /// Number of opaque records stored in section `0x0501`.
    pub record_count: u32,
    /// Minimum logical epoch covered by this node or subtree (`min_epoch <= max_epoch`).
    pub min_epoch: u64,
    /// Maximum logical epoch covered by this node or subtree.
    pub max_epoch: u64,
    /// Cumulative payload byte count across records in this node.
    pub total_payload_bytes: u64,
    /// Reserved node flags (`0`).
    pub node_flags: u32,
}

impl MemoryNodeHeader {
    /// Encodes `self` into its exact `40 B` little-endian wire layout.
    ///
    /// # Errors
    /// Returns [`MemoryPyramidError::CycleOrDepthViolation`] or
    /// [`MemoryPyramidError::MalformedPayload`] on invariant violation.
    pub fn to_le_bytes(&self) -> Result<[u8; MEMORY_NODE_HEADER_BYTES], MemoryPyramidError> {
        self.validate()?;
        let mut out = [0u8; MEMORY_NODE_HEADER_BYTES];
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

    /// Parses and validates a `40 B` little-endian [`MemoryNodeHeader`].
    ///
    /// # Errors
    /// Returns [`MemoryPyramidError`] on bad length, schema mismatch, non-zero reserved tail,
    /// depth overflow, or inverted epoch range.
    pub fn from_le_bytes(raw: &[u8]) -> Result<Self, MemoryPyramidError> {
        if raw.len() != MEMORY_NODE_HEADER_BYTES {
            return Err(MemoryPyramidError::MalformedPayload);
        }
        let reserved = u32::from_le_bytes([raw[36], raw[37], raw[38], raw[39]]);
        if reserved != 0 {
            return Err(MemoryPyramidError::MalformedPayload);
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

    fn validate(&self) -> Result<(), MemoryPyramidError> {
        if self.schema_version != MEMORY_NODE_SCHEMA_V1 || self.node_flags != 0 {
            return Err(MemoryPyramidError::MalformedPayload);
        }
        if self.depth > MAX_MEMORY_PYRAMID_DEPTH
            || self.min_epoch > self.max_epoch
            || usize::from(self.child_count) > MEMORY_PYRAMID_WIDTH
        {
            return Err(MemoryPyramidError::CycleOrDepthViolation);
        }
        if (self.depth == 0 && self.child_count != 0)
            || (self.depth > 0 && self.child_count == 0)
            || (self.record_count as usize) > MAX_RECORDS_PER_MEMORY_NODE
        {
            return Err(MemoryPyramidError::MalformedPayload);
        }
        Ok(())
    }
}

/// Compact frontier coordinate referencing one persisted cold node in [`LocalBlobStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryNodeRef {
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

/// Borrowed input describing one opaque record appended to a memory pyramid.
#[derive(Debug, Clone, Copy)]
pub struct MemoryRecordInput<'a> {
    /// Monotonic caller-assigned span identifier.
    pub span_id: u64,
    /// Monotonic logical epoch at creation.
    pub epoch: u64,
    /// Optional non-zero structural scope identifier (`0` = unscoped).
    pub scope_key: u64,
    /// Monotonic generation within `scope_key`.
    pub generation: u64,
    /// Structural record kind (`Fact`, `Constraint`, or `RevocationTombstone`).
    pub kind: MemoryRecordKind,
    /// Arbitrary caller-owned opaque bytes.
    pub payload: &'a [u8],
}

/// Verified decoded public `.lmnkb` folded memory node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedPublicMemoryNode {
    /// Verified `0x0500` node header.
    pub header: MemoryNodeHeader,
    /// Authenticated caller `domain_tag`.
    pub domain_tag: u64,
    /// Canonical `0xFF01` BLAKE3 digest of the `.lmnkb` container.
    pub node_blake3: [u8; 32],
    /// Authenticated child BLAKE3 digests carried in `SECTION_KIND_PROVENANCE`.
    pub child_digests: Vec<[u8; 32]>,
    /// Verified opaque memory records from section `0x0501`.
    pub records: Vec<OpaqueMemoryRecord>,
}

/// Result of an atomic on-demand public memory expansion (`INV-11`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicMemoryExpansion {
    /// Active non-revoked, non-superseded opaque records in chronological `(epoch, span_id)` order.
    pub records: Vec<OpaqueMemoryRecord>,
    /// Verified cold node BLAKE3 references traversed during this expansion (ready for `0x0405`).
    pub expanded_node_refs: Vec<MemoryNodeRef>,
    /// Number of records excluded structurally by newer `generation` or `RevocationTombstone`.
    pub filtered_out_count: usize,
    /// Cumulative payload bytes across surviving `records`.
    pub total_payload_bytes: usize,
}

/// Summary produced by an atomic confined `LMM2` expansion (`0` raw bytes leaked outside
/// [`crate::memory_seal::ConfinedMemoryNode`]).
#[derive(Clone, Copy)]
pub struct ConfinedExpansionSummary {
    /// Number of decrypted `LMM2` leaf nodes opened.
    pub leaf_nodes_opened: usize,
    /// Number of active non-revoked confined records across opened leaves.
    pub active_records: usize,
    /// Number of confined records structurally filtered out by revocation or superseding.
    pub filtered_out_count: usize,
    /// Cumulative decrypted payload bytes across opened leaves.
    pub total_payload_bytes: usize,
}

impl std::fmt::Debug for ConfinedExpansionSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ConfinedExpansionSummary([REDACTED])")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScopeWatermark {
    pub(crate) latest_generation: u64,
    pub(crate) revoked: bool,
}

impl ScopeWatermark {
    pub(crate) fn observe(&mut self, generation: u64, kind: MemoryRecordKind) {
        match kind {
            MemoryRecordKind::Fact => {}
            MemoryRecordKind::Constraint => {
                if generation > self.latest_generation {
                    self.latest_generation = generation;
                    self.revoked = false;
                }
            }
            MemoryRecordKind::RevocationTombstone => {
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
    meta: &MemoryRecordMeta,
) {
    if meta.scope_key == 0 || meta.kind == MemoryRecordKind::Fact {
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
    records: Vec<OpaqueMemoryRecord>,
    base_watermarks: &BTreeMap<u64, ScopeWatermark>,
) -> (Vec<OpaqueMemoryRecord>, usize) {
    let mut merged = base_watermarks.clone();
    for rec in &records {
        update_watermarks_from_meta(&mut merged, &rec.meta);
    }
    let mut out = Vec::with_capacity(records.len());
    let mut filtered_out = 0usize;
    for rec in records {
        match rec.meta.kind {
            MemoryRecordKind::RevocationTombstone => {
                filtered_out = filtered_out.saturating_add(1);
            }
            MemoryRecordKind::Constraint if rec.meta.scope_key != 0 => {
                let keep = merged
                    .get(&rec.meta.scope_key)
                    .is_none_or(|wm| wm.allows_constraint(rec.meta.generation));
                if keep {
                    out.push(rec);
                } else {
                    filtered_out = filtered_out.saturating_add(1);
                }
            }
            MemoryRecordKind::Fact | MemoryRecordKind::Constraint => out.push(rec),
        }
    }
    out.sort_by_key(|r| (r.meta.epoch, r.meta.span_id));
    (out, filtered_out)
}

/// Borrowed input bundle passed to [`encode_public_memory_node_lmnkb`].
#[derive(Debug, Clone, Copy)]
pub struct PublicMemoryNodeEncodeInput<'a> {
    /// Caller domain discriminator (`0` core neutral or open fork band).
    pub domain_tag: u64,
    /// Bound topology `public_base_crc32`.
    pub topology_crc32: u32,
    /// Validated `0x0500` node header.
    pub header: MemoryNodeHeader,
    /// Child node BLAKE3 digests recorded in `SECTION_KIND_PROVENANCE`.
    pub child_digests: &'a [[u8; 32]],
    /// Opaque records recorded in section `0x0501` (empty on internal rollup nodes).
    pub records: &'a [(MemoryRecordMeta, &'a [u8])],
    /// Self-declared printable-ASCII SPDX license expression.
    pub declared_license_spdx: &'a str,
    /// Self-declared printable-ASCII producer tag.
    pub producer_tag: &'a str,
}

/// Encodes one public folded memory node as a portable `.lmnkb` (`CONTAINER_PROFILE_BASE = 4`,
/// `CONTAINER_FLAG_LOCAL == 0`, `SECTION_KIND_PROVENANCE = 4` carrying `parent_digests`, plus
/// `0x0500` and optional `0x0501`) and returns `(lmnkb_bytes, node_blake3)`.
///
/// # Errors
/// Returns [`MemoryPyramidError`] on invalid header/records, host-path leak in provenance ASCII
/// tags, or sealing/signing failure.
pub fn encode_public_memory_node_lmnkb(
    input: &PublicMemoryNodeEncodeInput<'_>,
    digest_port: &dyn DigestPort,
    signing_key: Option<&dyn SigningKeyPort>,
) -> Result<(Vec<u8>, [u8; 32]), MemoryPyramidError> {
    if input.child_digests.len() != usize::from(input.header.child_count)
        || input.records.len() != (input.header.record_count as usize)
    {
        return Err(MemoryPyramidError::MalformedPayload);
    }
    let hdr_bytes = input.header.to_le_bytes()?;
    let max_rec_bytes = PUBLIC_MEMORY_LEAF_MAX_BYTES.saturating_sub(4_096);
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
        kind: SECTION_MEMORY_NODE_HEADER,
        flags: 0,
        payload: &hdr_bytes,
    });
    if !rec_bytes.is_empty() {
        sections.push(SectionInput {
            kind: SECTION_MEMORY_RECORDS,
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
    if bytes.len() > PUBLIC_MEMORY_LEAF_MAX_BYTES {
        return Err(MemoryPyramidError::LimitExceeded);
    }
    let digest = compute_lmnkb_content_digest(&bytes, digest_port)?;
    Ok((bytes, digest))
}

fn compute_lmnkb_content_digest(
    lmnkb_bytes: &[u8],
    digest_port: &dyn DigestPort,
) -> Result<[u8; 32], MemoryPyramidError> {
    let view = liminika_core::ContainerView::parse(lmnkb_bytes)
        .map_err(|e| MemoryPyramidError::BaseArtifact(e.into()))?;
    let mut out = [0u8; BLAKE3_DIGEST_BYTES];
    liminika_core::digest_canonical_container(&view, HashScheme::Blake3, digest_port, &mut out)
        .map_err(|e| MemoryPyramidError::Crypto(CryptoError::from(e)))?;
    Ok(out)
}

/// Verifies and decodes a public `.lmnkb` memory node fail-closed, enforcing `LOCAL == 0`,
/// `domain_tag` match, `expected_node_blake3` match, `0x0500` header validation, `parent_digests`
/// bijection, and per-record `BLAKE3` payload digest parity.
///
/// # Errors
/// Returns [`MemoryPyramidError`] on integrity/signature failure, `LOCAL` contamination,
/// `domain_tag` mismatch, digest mismatch, cycle/depth violation, or malformed payload.
pub fn decode_public_memory_node_lmnkb(
    raw: &[u8],
    expected_domain_tag: u64,
    expected_node_blake3: Option<&[u8; 32]>,
    policy: &BaseArtifactPolicy,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<DecodedPublicMemoryNode, MemoryPyramidError> {
    if raw.len() > PUBLIC_MEMORY_LEAF_MAX_BYTES {
        return Err(MemoryPyramidError::LimitExceeded);
    }
    let verified =
        verify_lmnkb_with_port(Unclassified::new(raw), policy, None, digest_port, sig_port)?;
    if verified.header.domain_tag != expected_domain_tag {
        return Err(MemoryPyramidError::DomainTagMismatch);
    }
    let computed = verified
        .integrity_report
        .computed_blake3()
        .ok_or(MemoryPyramidError::DigestMismatch)?;
    if let Some(expected) = expected_node_blake3
        && !ct_eq_32(&computed, expected)
    {
        return Err(MemoryPyramidError::DigestMismatch);
    }

    let hdr_slice = verified
        .payload_section(SECTION_MEMORY_NODE_HEADER)
        .ok_or(MemoryPyramidError::MalformedPayload)?;
    let header = MemoryNodeHeader::from_le_bytes(hdr_slice)?;
    let parents = verified.provenance.active_parent_digests();
    if parents.len() != usize::from(header.child_count) {
        return Err(MemoryPyramidError::MalformedPayload);
    }

    let records = match (
        header.record_count as usize,
        verified.payload_section(SECTION_MEMORY_RECORDS),
    ) {
        (0, None) => Vec::new(),
        (n, Some(rec_slice)) if n > 0 => {
            decode_opaque_records_stream(rec_slice, n, PUBLIC_MEMORY_LEAF_MAX_BYTES, digest_port)?
        }
        _ => return Err(MemoryPyramidError::MalformedPayload),
    };
    let payload_bytes_sum: u64 = records.iter().map(|r| r.payload.len() as u64).sum();
    if header.depth == 0 && payload_bytes_sum != header.total_payload_bytes {
        return Err(MemoryPyramidError::MalformedPayload);
    }

    Ok(DecodedPublicMemoryNode {
        header,
        domain_tag: verified.header.domain_tag,
        node_blake3: computed,
        child_digests: parents.to_vec(),
        records,
    })
}

/// Public-zone `4^d` deterministic opaque folded long-term memory pyramid backed by `.lmnkb`
/// (`0x0500`/`0x0501`) nodes stored in [`LocalBlobStore`].
#[derive(Debug, Clone)]
pub struct PublicMemoryPyramid {
    domain_tag: u64,
    topology_crc32: u32,
    declared_license_spdx: String,
    producer_tag: String,
    config: MemoryPyramidConfig,
    active_leaf: Vec<OpaqueMemoryRecord>,
    frontier: Vec<Vec<MemoryNodeRef>>,
    leaf_index: Vec<MemoryNodeRef>,
    scope_watermarks: BTreeMap<u64, ScopeWatermark>,
    total_nodes_stored: usize,
    total_records_appended: u64,
}

impl PublicMemoryPyramid {
    /// Creates an empty [`PublicMemoryPyramid`] configured with validated ceilings and provenance
    /// declaration tags.
    ///
    /// # Errors
    /// Returns [`MemoryPyramidError`] if `config` or provenance metadata fails validation.
    pub fn new(
        domain_tag: u64,
        topology_crc32: u32,
        declared_license_spdx: impl Into<String>,
        producer_tag: impl Into<String>,
        config: MemoryPyramidConfig,
    ) -> Result<Self, MemoryPyramidError> {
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
            frontier: vec![Vec::new(); usize::from(MAX_MEMORY_PYRAMID_DEPTH) + 1],
            leaf_index: Vec::new(),
            scope_watermarks: BTreeMap::new(),
            total_nodes_stored: 0,
            total_records_appended: 0,
        })
    }

    /// Returns the caller `domain_tag` bound to every `.lmnkb` node produced by this pyramid.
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

    /// Returns total opaque records appended across this pyramid's lifetime.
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
    pub fn frontier_at_depth(&self, depth: u8) -> &[MemoryNodeRef] {
        self.frontier
            .get(usize::from(depth))
            .map_or(&[], Vec::as_slice)
    }

    /// Borrows all persisted cold leaf references (`depth == 0`) in chronological order.
    #[must_use]
    pub fn leaf_refs(&self) -> &[MemoryNodeRef] {
        &self.leaf_index
    }

    /// Appends one public opaque record, automatically flushing the active leaf into `.lmnkb`
    /// storage and performing deterministic `4^d` rollups whenever `leaf_record_capacity` is
    /// reached. Returns all newly persisted [`MemoryNodeRef`] handles (empty if still buffered).
    ///
    /// # Errors
    /// Returns [`MemoryPyramidError`] on digest, encoding, node-cap, or storage failure.
    pub fn append_record(
        &mut self,
        input: MemoryRecordInput<'_>,
        store: &dyn LocalBlobStore,
        digest_port: &dyn DigestPort,
        signing_key: Option<&dyn SigningKeyPort>,
    ) -> Result<Vec<MemoryNodeRef>, MemoryPyramidError> {
        if input.payload.len() > self.config.max_expand_bytes_per_turn {
            return Err(MemoryPyramidError::LimitExceeded);
        }
        let payload_digest = compute_opaque_payload_digest(digest_port, input.payload)?;
        let meta = MemoryRecordMeta {
            span_id: input.span_id,
            epoch: input.epoch,
            scope_key: input.scope_key,
            generation: input.generation,
            kind: input.kind,
            payload_digest,
        };
        update_watermarks_from_meta(&mut self.scope_watermarks, &meta);
        self.active_leaf.push(OpaqueMemoryRecord {
            meta,
            payload: input.payload.to_vec(),
        });
        self.total_records_appended = self.total_records_appended.saturating_add(1);

        if self.active_leaf.len() >= self.config.leaf_record_capacity {
            self.flush_active_leaf(store, digest_port, signing_key)
        } else {
            Ok(Vec::new())
        }
    }

    /// Explicitly flushes any buffered active-leaf records into a persisted `.lmnkb` leaf node
    /// and executes deterministic `4^d` rollups across saturated levels.
    ///
    /// # Errors
    /// Returns [`MemoryPyramidError`] on ceiling, encoding, or [`LocalBlobStore`] error.
    pub fn flush_active_leaf(
        &mut self,
        store: &dyn LocalBlobStore,
        digest_port: &dyn DigestPort,
        signing_key: Option<&dyn SigningKeyPort>,
    ) -> Result<Vec<MemoryNodeRef>, MemoryPyramidError> {
        if self.active_leaf.is_empty() {
            return Ok(Vec::new());
        }
        if self.total_nodes_stored >= self.config.max_stored_nodes {
            return Err(MemoryPyramidError::LimitExceeded);
        }
        let min_epoch = self
            .active_leaf
            .iter()
            .map(|r| r.meta.epoch)
            .min()
            .unwrap_or(0);
        let max_epoch = self
            .active_leaf
            .iter()
            .map(|r| r.meta.epoch)
            .max()
            .unwrap_or(0);
        let total_payload_bytes: u64 = self
            .active_leaf
            .iter()
            .map(|r| r.payload.len() as u64)
            .sum();
        let hdr = MemoryNodeHeader {
            schema_version: MEMORY_NODE_SCHEMA_V1,
            depth: 0,
            child_count: 0,
            record_count: self.active_leaf.len() as u32,
            min_epoch,
            max_epoch,
            total_payload_bytes,
            node_flags: 0,
        };
        let borrowed: Vec<(MemoryRecordMeta, &[u8])> = self
            .active_leaf
            .iter()
            .map(|r| (r.meta, r.payload.as_slice()))
            .collect();
        let enc_in = PublicMemoryNodeEncodeInput {
            domain_tag: self.domain_tag,
            topology_crc32: self.topology_crc32,
            header: hdr,
            child_digests: &[],
            records: &borrowed,
            declared_license_spdx: &self.declared_license_spdx,
            producer_tag: &self.producer_tag,
        };
        let (bytes, digest) = encode_public_memory_node_lmnkb(&enc_in, digest_port, signing_key)?;
        let key = public_memory_blob_key(&digest);
        store.put_blob(&key, &bytes)?;

        let leaf_ref = MemoryNodeRef {
            depth: 0,
            min_epoch,
            max_epoch,
            domain_tag: self.domain_tag,
            node_blake3: digest,
            record_count: self.active_leaf.len() as u32,
        };
        self.active_leaf.clear();
        self.total_nodes_stored = self.total_nodes_stored.saturating_add(1);
        self.leaf_index.push(leaf_ref);
        self.frontier[0].push(leaf_ref);

        let mut persisted = vec![leaf_ref];
        self.fold_saturated_levels(store, digest_port, signing_key, &mut persisted)?;
        Ok(persisted)
    }

    fn fold_saturated_levels(
        &mut self,
        store: &dyn LocalBlobStore,
        digest_port: &dyn DigestPort,
        signing_key: Option<&dyn SigningKeyPort>,
        persisted: &mut Vec<MemoryNodeRef>,
    ) -> Result<(), MemoryPyramidError> {
        let mut depth = 0usize;
        while depth < usize::from(MAX_MEMORY_PYRAMID_DEPTH)
            && self.frontier[depth].len() >= MEMORY_PYRAMID_WIDTH
        {
            if self.total_nodes_stored >= self.config.max_stored_nodes {
                return Err(MemoryPyramidError::LimitExceeded);
            }
            let children: [MemoryNodeRef; MEMORY_PYRAMID_WIDTH] = [
                self.frontier[depth][0],
                self.frontier[depth][1],
                self.frontier[depth][2],
                self.frontier[depth][3],
            ];
            let child_digests: [[u8; 32]; MEMORY_PYRAMID_WIDTH] = [
                children[0].node_blake3,
                children[1].node_blake3,
                children[2].node_blake3,
                children[3].node_blake3,
            ];
            let min_epoch = children.iter().map(|c| c.min_epoch).min().unwrap_or(0);
            let max_epoch = children.iter().map(|c| c.max_epoch).max().unwrap_or(0);
            let total_records: u32 = children
                .iter()
                .fold(0u32, |acc, c| acc.saturating_add(c.record_count));
            let next_depth = (depth + 1) as u8;
            let hdr = MemoryNodeHeader {
                schema_version: MEMORY_NODE_SCHEMA_V1,
                depth: next_depth,
                child_count: MEMORY_PYRAMID_WIDTH as u8,
                record_count: 0,
                min_epoch,
                max_epoch,
                total_payload_bytes: 0,
                node_flags: 0,
            };
            let enc_in = PublicMemoryNodeEncodeInput {
                domain_tag: self.domain_tag,
                topology_crc32: self.topology_crc32,
                header: hdr,
                child_digests: &child_digests,
                records: &[],
                declared_license_spdx: &self.declared_license_spdx,
                producer_tag: &self.producer_tag,
            };
            let (bytes, digest) =
                encode_public_memory_node_lmnkb(&enc_in, digest_port, signing_key)?;
            let key = public_memory_blob_key(&digest);
            store.put_blob(&key, &bytes)?;

            let parent_ref = MemoryNodeRef {
                depth: next_depth,
                min_epoch,
                max_epoch,
                domain_tag: self.domain_tag,
                node_blake3: digest,
                record_count: total_records,
            };
            self.frontier[depth].drain(0..MEMORY_PYRAMID_WIDTH);
            self.frontier[depth + 1].push(parent_ref);
            self.total_nodes_stored = self.total_nodes_stored.saturating_add(1);
            persisted.push(parent_ref);
            depth += 1;
        }
        Ok(())
    }

    /// Structurally revokes `scope_key` up to `generation` at Depth 1 (cognitive mask; leaves
    /// cold `.lmnkb` nodes intact while hiding matching old constraints on every future expansion).
    pub fn mask_scope_depth1(&mut self, scope_key: u64, generation: u64) {
        if scope_key == 0 {
            return;
        }
        self.scope_watermarks
            .entry(scope_key)
            .and_modify(|wm| wm.observe(generation, MemoryRecordKind::RevocationTombstone))
            .or_insert(ScopeWatermark {
                latest_generation: generation,
                revoked: true,
            });
    }

    /// Atomically verifies and expands `1..=max_expand_nodes_per_turn` cold `.lmnkb` node digests
    /// from `store`, enforcing strict descending depth (`child.depth < parent.depth`), cumulative
    /// byte caps, `domain_tag` match, and structural old-constraint revocation (`INV-11`).
    ///
    /// # Errors
    /// Returns [`MemoryPyramidError`] (`Lacuna::Exterior` for missing/I/O/PQ scheme,
    /// `Lacuna::Undefined` for tamper, digest/domain mismatch, cycle, or cap violation).
    pub fn expand_nodes(
        &self,
        target_digests: &[[u8; 32]],
        include_active_leaf: bool,
        store: &dyn LocalBlobStore,
        policy: &BaseArtifactPolicy,
        digest_port: &dyn DigestPort,
        sig_port: &dyn SignatureVerifierPort,
    ) -> Result<PublicMemoryExpansion, MemoryPyramidError> {
        if target_digests.len() > self.config.max_expand_nodes_per_turn {
            return Err(MemoryPyramidError::LimitExceeded);
        }
        if target_digests.is_empty() && !include_active_leaf {
            return Ok(PublicMemoryExpansion {
                records: Vec::new(),
                expanded_node_refs: Vec::new(),
                filtered_out_count: 0,
                total_payload_bytes: 0,
            });
        }

        let mut state = PublicExpandState {
            store,
            policy,
            digest_port,
            sig_port,
            leaf_nodes_expanded: 0,
            cumulative_bytes: 0,
            expanded_refs: Vec::new(),
            staged_records: Vec::new(),
        };

        for &digest in target_digests {
            self.expand_single_node_recursive(digest, None, &mut state)?;
        }

        if include_active_leaf {
            for rec in &self.active_leaf {
                state.cumulative_bytes = state
                    .cumulative_bytes
                    .checked_add(rec.payload.len())
                    .ok_or(MemoryPyramidError::LimitExceeded)?;
                if state.cumulative_bytes > self.config.max_expand_bytes_per_turn {
                    return Err(MemoryPyramidError::LimitExceeded);
                }
                state.staged_records.push(rec.clone());
            }
        }

        let (records, filtered_out_count) =
            filter_active_public_records(state.staged_records, &self.scope_watermarks);
        let total_payload_bytes = records.iter().map(|r| r.payload.len()).sum();

        Ok(PublicMemoryExpansion {
            records,
            expanded_node_refs: state.expanded_refs,
            filtered_out_count,
            total_payload_bytes,
        })
    }

    fn expand_single_node_recursive(
        &self,
        expected_digest: [u8; 32],
        parent_depth: Option<u8>,
        state: &mut PublicExpandState<'_>,
    ) -> Result<(), MemoryPyramidError> {
        let key = public_memory_blob_key(&expected_digest);
        let Some(raw) = state
            .store
            .get_blob(&key, PUBLIC_MEMORY_LEAF_MAX_BYTES as u64)?
        else {
            return Err(MemoryPyramidError::MissingNode);
        };
        let decoded = decode_public_memory_node_lmnkb(
            &raw,
            self.domain_tag,
            Some(&expected_digest),
            state.policy,
            state.digest_port,
            state.sig_port,
        )?;
        if let Some(p_depth) = parent_depth
            && decoded.header.depth >= p_depth
        {
            return Err(MemoryPyramidError::CycleOrDepthViolation);
        }

        state.expanded_refs.push(MemoryNodeRef {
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
                return Err(MemoryPyramidError::LimitExceeded);
            }
            for rec in decoded.records {
                state.cumulative_bytes = state
                    .cumulative_bytes
                    .checked_add(rec.payload.len())
                    .ok_or(MemoryPyramidError::LimitExceeded)?;
                if state.cumulative_bytes > self.config.max_expand_bytes_per_turn {
                    return Err(MemoryPyramidError::LimitExceeded);
                }
                state.staged_records.push(rec);
            }
            return Ok(());
        }

        for child_digest in decoded.child_digests {
            if state.leaf_nodes_expanded >= self.config.max_expand_nodes_per_turn {
                return Err(MemoryPyramidError::LimitExceeded);
            }
            self.expand_single_node_recursive(child_digest, Some(decoded.header.depth), state)?;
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
    leaf_nodes_expanded: usize,
    cumulative_bytes: usize,
    expanded_refs: Vec<MemoryNodeRef>,
    staged_records: Vec<OpaqueMemoryRecord>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PublicMemoryPyramid>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::CoreCryptoError;
    use crate::ports::{MemoryBlobStore, StorageError};
    use crate::trace_codec::RejectAllSignatureVerifier;
    use liminika_liminal::Lacuna;

    struct TestPyramidCrypto;

    fn fnv_mix(seed: u64, data: &[u8]) -> u64 {
        let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
        for &b in data {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    }

    impl DigestPort for TestPyramidCrypto {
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

    #[test]
    fn public_4way_rollup_structural_revocation_cycle_dos_and_lacuna_classification() {
        let crypto = TestPyramidCrypto;
        let store = MemoryBlobStore::new();
        let domain = 0x8000_0042u64;
        let cfg = MemoryPyramidConfig {
            leaf_record_capacity: 4,
            max_expand_nodes_per_turn: 4,
            max_expand_bytes_per_turn: 4_096,
            max_stored_nodes: 256,
        };
        let mut pyr = PublicMemoryPyramid::new(
            domain,
            0x1234_5678,
            "MIT OR Apache-2.0",
            "pyramid-test",
            cfg,
        )
        .expect("public pyramid");

        for i in 0u64..16 {
            let (scope_key, generation, kind, payload): (u64, u64, MemoryRecordKind, &[u8]) =
                match i {
                    0 => (10, 1, MemoryRecordKind::Constraint, b"old-constraint-s10"),
                    2 => (20, 1, MemoryRecordKind::Constraint, b"old-constraint-s20"),
                    5 => (
                        0,
                        0,
                        MemoryRecordKind::Fact,
                        b"C:\\Users\\opaque\\binary\x00\xFF",
                    ),
                    9 => (10, 2, MemoryRecordKind::RevocationTombstone, b""),
                    11 => (20, 2, MemoryRecordKind::Constraint, b"new-constraint-s20"),
                    _ => (0, 0, MemoryRecordKind::Fact, b"fact-payload"),
                };
            let _ = pyr
                .append_record(
                    MemoryRecordInput {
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
        assert_eq!(pyr.leaf_refs().len(), 4);
        assert_eq!(pyr.frontier_at_depth(0).len(), 0);
        assert_eq!(pyr.frontier_at_depth(1).len(), 1);
        assert_eq!(pyr.max_active_depth(), 1);
        assert_eq!(pyr.frontier_ref_count(), 1);

        let root_digest = pyr.frontier_at_depth(1)[0].node_blake3;
        let exp = pyr
            .expand_nodes(
                &[root_digest],
                false,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &RejectAllSignatureVerifier,
            )
            .expect("expand depth-1 rollup");
        assert_eq!(exp.expanded_node_refs.len(), 5);
        assert_eq!(exp.filtered_out_count, 3);
        assert!(
            exp.records
                .iter()
                .all(|r| r.payload != b"old-constraint-s10")
        );
        assert!(
            exp.records
                .iter()
                .all(|r| r.payload != b"old-constraint-s20")
        );
        assert!(
            exp.records
                .iter()
                .any(|r| r.payload == b"new-constraint-s20")
        );
        assert!(
            exp.records
                .iter()
                .any(|r| r.payload == b"C:\\Users\\opaque\\binary\x00\xFF")
        );

        let miss = pyr
            .expand_nodes(
                &[[0xEEu8; 32]],
                false,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &RejectAllSignatureVerifier,
            )
            .unwrap_err();
        assert_eq!(miss, MemoryPyramidError::MissingNode);
        assert_eq!(miss.lacuna(), Lacuna::Exterior);

        let io_err = pyr
            .expand_nodes(
                &[root_digest],
                false,
                &FailingIoBlobStore,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &RejectAllSignatureVerifier,
            )
            .unwrap_err();
        assert!(matches!(io_err, MemoryPyramidError::StorageIo(_)));
        assert_eq!(io_err.lacuna(), Lacuna::Exterior);

        let leaf0_digest = pyr.leaf_refs()[0].node_blake3;
        let cycle_hdr = MemoryNodeHeader {
            schema_version: MEMORY_NODE_SCHEMA_V1,
            depth: 1,
            child_count: 1,
            record_count: 0,
            min_epoch: 1,
            max_epoch: 4,
            total_payload_bytes: 0,
            node_flags: 0,
        };
        let (bad_parent_bytes, bad_parent_digest) = encode_public_memory_node_lmnkb(
            &PublicMemoryNodeEncodeInput {
                domain_tag: domain,
                topology_crc32: 0x1234_5678,
                header: cycle_hdr,
                child_digests: &[root_digest],
                records: &[],
                declared_license_spdx: "MIT OR Apache-2.0",
                producer_tag: "cycle-attacker",
            },
            &crypto,
            None,
        )
        .expect("encode cycle");
        store
            .put_blob(
                &public_memory_blob_key(&bad_parent_digest),
                &bad_parent_bytes,
            )
            .expect("put cycle");
        let cyc_err = pyr
            .expand_nodes(
                &[bad_parent_digest],
                false,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &RejectAllSignatureVerifier,
            )
            .unwrap_err();
        assert_eq!(cyc_err, MemoryPyramidError::CycleOrDepthViolation);
        assert_eq!(cyc_err.lacuna(), Lacuna::Undefined);

        let other_pyr = PublicMemoryPyramid::new(
            domain + 1,
            0x1234_5678,
            "MIT OR Apache-2.0",
            "other-domain",
            cfg,
        )
        .expect("other pyr");
        let dom_err = other_pyr
            .expand_nodes(
                &[leaf0_digest],
                false,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &RejectAllSignatureVerifier,
            )
            .unwrap_err();
        assert_eq!(dom_err, MemoryPyramidError::DomainTagMismatch);
        assert_eq!(dom_err.lacuna(), Lacuna::Undefined);

        assert_eq!(
            pyr.expand_nodes(
                &[leaf0_digest; 5],
                false,
                &store,
                &BaseArtifactPolicy::RequireContentHash,
                &crypto,
                &RejectAllSignatureVerifier,
            )
            .unwrap_err(),
            MemoryPyramidError::LimitExceeded
        );
    }
}
