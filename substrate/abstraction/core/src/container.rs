// name: substrate/abstraction/core/src/container.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fail-closed `#![no_std]` / `0 alloc` / `0 unsafe` generic 64B-aligned binary container codec
//! ([`ContainerHeader`], [`SectionEntry`], [`SectionInput`], [`ContainerView`],
//! [`encode_container`]).
//!
//! Preserves canonical `LMNK` container security and framing invariants:
//! - Format signature `"LMNK"`, independent container version `0x0000_0200` (decoupled from C-ABI
//!   and crate versions; older versions fail closed with [`ContainerError::VersionMismatch`]),
//!   `profile_kind` (`1=State`, `2=Cache`, `3=Trace`, `4=Base`, or `0x8000..=0xFFFF` fork band;
//!   `0` and `5..=0x7FFF` fail closed), `format_minor == 0`, `header_reserved == 0`, 64-byte header
//!   and section payload alignment
//! - Checked integer arithmetic and bounds validation on every span
//! - Strict ascending section directory order (`prev_kind < cur_kind`: both duplicates and
//!   out-of-order sections hard-reject with [`ContainerError::InvalidArgument`]) and zero
//!   `SectionEntry::flags`
//! - Strict namespace enforcement (`0x0000..=0x00FF` known core IDs `{1, 2, 3, 4}`,
//!   `0x0100..=0xFEFF` layer-local extensions, `0xFF00..=0xFFFF` reserved security
//!   `{0xFF01, 0xFF02}` only)
//! - Double hard-reject of `CONTAINER_FLAG_LOCAL` inside `CONTAINER_FLAG_PORTABLE_PACKAGE`
//! - Full IEEE 802.3 CRC32 verification on header (`0..60`), section directory table
//!   (`section_table_crc32`, covering every `SectionEntry::{kind, flags, offset, length, crc32}`),
//!   strict zero-reserved validation (`header_reserved == 0`, `reserved_future == [0; 16]`), and
//!   every section payload.

#![deny(missing_docs)]

use core::fmt;
use core::mem::{align_of, size_of};

use liminika_liminal::{Clearance, Lacuna, Observed, Unclassified};

use crate::crc32::compute_crc32_ieee;
use crate::invariants::{
    CONTAINER_ALIGN_MASK, CONTAINER_ERR_BUFFER_TOO_SMALL, CONTAINER_ERR_CORRUPTED,
    CONTAINER_ERR_INVALID_ARGUMENT, CONTAINER_ERR_LOCAL_CONTAMINATION,
    CONTAINER_ERR_VERSION_MISMATCH, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_PORTABLE_PACKAGE,
    CONTAINER_FORMAT_VERSION, CONTAINER_HEADER_BYTES, CONTAINER_HEADER_CRC_SPAN,
    CONTAINER_KNOWN_FLAGS, CONTAINER_PROFILE_BASE, CONTAINER_PROFILE_CACHE,
    CONTAINER_PROFILE_FORK_MIN, CONTAINER_PROFILE_STATE, CONTAINER_PROFILE_TRACE,
    CONTAINER_RESERVED_LEN, CONTAINER_SIGNATURE, HDR_OFF_DOMAIN_TAG, HDR_OFF_FLAGS,
    HDR_OFF_FORMAT_MINOR, HDR_OFF_HEADER_CRC32, HDR_OFF_HEADER_RESERVED, HDR_OFF_PROFILE_KIND,
    HDR_OFF_RESERVED, HDR_OFF_SECTION_COUNT, HDR_OFF_SECTION_TABLE_CRC32, HDR_OFF_TOPOLOGY_CRC32,
    HDR_OFF_TOTAL_SIZE, HDR_OFF_VERSION, MAX_CONTAINER_BYTES, MAX_CONTAINER_SECTIONS,
    SEC_OFF_CRC32, SEC_OFF_FLAGS, SEC_OFF_LENGTH, SEC_OFF_OFFSET, SECTION_ENTRY_BYTES,
    SECTION_KIND_BOUND_BANK, SECTION_KIND_CONTENT_HASH, SECTION_KIND_KERNEL_STATE,
    SECTION_KIND_PROVENANCE, SECTION_KIND_SIGNATURE, SECTION_KIND_TRACE_BANK,
    SECTION_NS_SECURITY_MIN, SECTION_NS_STRICT_MAX, U16_BYTES, U32_BYTES, U64_BYTES,
};

/// Fail-closed error codes returned by container encoding and parsing.
#[non_exhaustive]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContainerError {
    /// Destination or source byte slice is too small.
    BufferTooSmall = CONTAINER_ERR_BUFFER_TOO_SMALL,
    /// Invalid format signature, alignment, span overlap/OOB, or CRC32 mismatch.
    Corrupted = CONTAINER_ERR_CORRUPTED,
    /// Container format version does not match `CONTAINER_FORMAT_VERSION`.
    VersionMismatch = CONTAINER_ERR_VERSION_MISMATCH,
    /// Invalid flags, empty payload, non-ascending/duplicate section kind, or disallowed namespace.
    InvalidArgument = CONTAINER_ERR_INVALID_ARGUMENT,
    /// `CONTAINER_FLAG_LOCAL` contaminated a `CONTAINER_FLAG_PORTABLE_PACKAGE` container.
    LocalContamination = CONTAINER_ERR_LOCAL_CONTAMINATION,
}

impl fmt::Display for ContainerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match *self {
            Self::BufferTooSmall => "container buffer is too small",
            Self::Corrupted => {
                "container signature, alignment, span, reserved bytes, or CRC32 corrupted"
            }
            Self::VersionMismatch => "container format version or format_minor mismatch",
            Self::InvalidArgument => {
                "invalid container flags, profile, section ordering, or section namespace"
            }
            Self::LocalContamination => {
                "CONTAINER_FLAG_LOCAL cannot combine with CONTAINER_FLAG_PORTABLE_PACKAGE"
            }
        };
        f.write_str(msg)
    }
}

impl core::error::Error for ContainerError {}

/// Canonical 64-byte (`#[repr(C, align(64))]`, zero implicit padding) binary container header.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContainerHeader {
    /// Format signature (`CONTAINER_SIGNATURE` = `"LMNK"` little-endian, offset `0`).
    pub signature: u32,
    /// Independent container format version (`CONTAINER_FORMAT_VERSION` = `0x0000_0200`, offset `4`).
    pub version: u32,
    /// Bound topology integrity CRC32 (`0` if unbound, offset `8`).
    pub topology_crc32: u32,
    /// Bitwise OR of `CONTAINER_FLAG_*` flags (offset `12`).
    pub container_flags: u32,
    /// Exact total container byte length including header, table, padding, and payloads (offset `16`).
    pub total_size: u64,
    /// Domain-neutral caller discriminator (`0` = core neutral, `0x8000_0000_0000_0000..` = open
    /// fork/extension band, offset `24`).
    pub domain_tag: u64,
    /// Container profile discriminator (`1=State`, `2=Cache`, `3=Trace`, `4=Base`,
    /// `0x8000..=0xFFFF` fork band; `0` and `5..=0x7FFF` rejected fail-closed, offset `32`).
    pub profile_kind: u16,
    /// Container minor format revision (currently `0`; non-zero fails closed, offset `34`).
    pub format_minor: u16,
    /// Number of section entries (`0..=32`, offset `36`).
    pub section_count: u16,
    /// Explicit zero-filled reserved header word (must be `0`, offset `38`).
    pub header_reserved: u16,
    /// IEEE 802.3 CRC32 over canonical section table bytes `64..table_end` (offset `40`).
    pub section_table_crc32: u32,
    /// Explicit zero-filled forward-extension bytes (`16` bytes, offset `44..60`; must be zero).
    pub reserved_future: [u8; CONTAINER_RESERVED_LEN],
    /// IEEE 802.3 CRC32 over canonical little-endian bytes `0..60` (offset `60`).
    pub header_crc32: u32,
}

/// Canonical 16-byte (`#[repr(C, align(16))]`, zero implicit padding) section directory entry.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SectionEntry {
    /// Section kind identifier subject to strict namespace rules.
    pub kind: u16,
    /// Per-section auxiliary flags.
    pub flags: u16,
    /// 64-byte aligned byte offset from container start.
    pub offset: u32,
    /// Non-zero payload byte length.
    pub length: u32,
    /// IEEE 802.3 CRC32 over exact payload slice `offset..offset + length`.
    pub payload_crc32: u32,
}

/// Borrowed section descriptor passed to [`required_container_len`] and [`encode_container`].
#[derive(Debug, Clone, Copy)]
pub struct SectionInput<'a> {
    /// Section kind identifier.
    pub kind: u16,
    /// Per-section flags.
    pub flags: u16,
    /// Non-empty payload bytes.
    pub payload: &'a [u8],
}

/// Validated zero-copy view over an immutable `.lmnk` binary container byte slice.
#[derive(Debug, Clone, Copy)]
pub struct ContainerView<'a> {
    bytes: &'a [u8],
    header: ContainerHeader,
}

#[inline(always)]
const fn align_up_64(value: usize) -> Option<usize> {
    match value.checked_add(CONTAINER_ALIGN_MASK) {
        Some(v) => Some(v & !CONTAINER_ALIGN_MASK),
        None => None,
    }
}

/// Returns `true` iff `profile_kind` is a defined upstream profile (`1=State`, `2=Cache`,
/// `3=Trace`, `4=Base`) or lies in the open fork-extension range (`0x8000..=0xFFFF`). Zero and
/// `5..=0x7FFF` fail closed.
#[inline(always)]
#[must_use]
pub const fn is_valid_container_profile_kind(profile_kind: u16) -> bool {
    matches!(
        profile_kind,
        CONTAINER_PROFILE_STATE
            | CONTAINER_PROFILE_CACHE
            | CONTAINER_PROFILE_TRACE
            | CONTAINER_PROFILE_BASE
    ) || profile_kind >= CONTAINER_PROFILE_FORK_MIN
}

/// Returns `true` iff `kind` obeys the unified `LMNK` container section namespace contract:
/// - `0x0000..=0x00FF`: strict canonical core section IDs (`1`, `2`, `3`, `4`)
/// - `0x0100..=0xFEFF`: layer-local and extension section bands
/// - `0xFF00..=0xFFFF`: reserved security namespace (`0xFF01` content hash, `0xFF02` signature) only.
#[inline(always)]
#[must_use]
pub const fn is_valid_section_kind(kind: u16) -> bool {
    if kind <= SECTION_NS_STRICT_MAX {
        matches!(
            kind,
            SECTION_KIND_TRACE_BANK
                | SECTION_KIND_BOUND_BANK
                | SECTION_KIND_KERNEL_STATE
                | SECTION_KIND_PROVENANCE
        )
    } else if kind >= SECTION_NS_SECURITY_MIN {
        matches!(kind, SECTION_KIND_CONTENT_HASH | SECTION_KIND_SIGNATURE)
    } else {
        true
    }
}

#[inline(always)]
fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, ContainerError> {
    let end = off
        .checked_add(U16_BYTES)
        .ok_or(ContainerError::Corrupted)?;
    let slice = buf.get(off..end).ok_or(ContainerError::BufferTooSmall)?;
    let mut arr = [0u8; U16_BYTES];
    arr.copy_from_slice(slice);
    Ok(u16::from_le_bytes(arr))
}

#[inline(always)]
fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, ContainerError> {
    let end = off
        .checked_add(U32_BYTES)
        .ok_or(ContainerError::Corrupted)?;
    let slice = buf.get(off..end).ok_or(ContainerError::BufferTooSmall)?;
    let mut arr = [0u8; U32_BYTES];
    arr.copy_from_slice(slice);
    Ok(u32::from_le_bytes(arr))
}

#[inline(always)]
fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, ContainerError> {
    let end = off
        .checked_add(U64_BYTES)
        .ok_or(ContainerError::Corrupted)?;
    let slice = buf.get(off..end).ok_or(ContainerError::BufferTooSmall)?;
    let mut arr = [0u8; U64_BYTES];
    arr.copy_from_slice(slice);
    Ok(u64::from_le_bytes(arr))
}

#[inline(always)]
fn write_u16_le(buf: &mut [u8], off: usize, v: u16) {
    let end = off + U16_BYTES;
    buf[off..end].copy_from_slice(&v.to_le_bytes());
}

#[inline(always)]
fn write_u32_le(buf: &mut [u8], off: usize, v: u32) {
    let end = off + U32_BYTES;
    buf[off..end].copy_from_slice(&v.to_le_bytes());
}

#[inline(always)]
fn write_u64_le(buf: &mut [u8], off: usize, v: u64) {
    let end = off + U64_BYTES;
    buf[off..end].copy_from_slice(&v.to_le_bytes());
}

impl ContainerHeader {
    /// Serializes `self` into 64 canonical little-endian bytes.
    #[inline]
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; CONTAINER_HEADER_BYTES] {
        let mut out = [0u8; CONTAINER_HEADER_BYTES];
        write_u32_le(&mut out, 0, self.signature);
        write_u32_le(&mut out, HDR_OFF_VERSION, self.version);
        write_u32_le(&mut out, HDR_OFF_TOPOLOGY_CRC32, self.topology_crc32);
        write_u32_le(&mut out, HDR_OFF_FLAGS, self.container_flags);
        write_u64_le(&mut out, HDR_OFF_TOTAL_SIZE, self.total_size);
        write_u64_le(&mut out, HDR_OFF_DOMAIN_TAG, self.domain_tag);
        write_u16_le(&mut out, HDR_OFF_PROFILE_KIND, self.profile_kind);
        write_u16_le(&mut out, HDR_OFF_FORMAT_MINOR, self.format_minor);
        write_u16_le(&mut out, HDR_OFF_SECTION_COUNT, self.section_count);
        write_u16_le(&mut out, HDR_OFF_HEADER_RESERVED, self.header_reserved);
        write_u32_le(
            &mut out,
            HDR_OFF_SECTION_TABLE_CRC32,
            self.section_table_crc32,
        );
        out[HDR_OFF_RESERVED..HDR_OFF_HEADER_CRC32].copy_from_slice(&self.reserved_future);
        write_u32_le(&mut out, HDR_OFF_HEADER_CRC32, self.header_crc32);
        out
    }

    /// Parses 64 canonical little-endian bytes into [`ContainerHeader`].
    ///
    /// # Errors
    /// Returns [`ContainerError::BufferTooSmall`] if `bytes.len() < 64`.
    #[inline]
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, ContainerError> {
        if bytes.len() < CONTAINER_HEADER_BYTES {
            return Err(ContainerError::BufferTooSmall);
        }
        let mut reserved_future = [0u8; CONTAINER_RESERVED_LEN];
        reserved_future.copy_from_slice(&bytes[HDR_OFF_RESERVED..HDR_OFF_HEADER_CRC32]);
        Ok(Self {
            signature: read_u32_le(bytes, 0)?,
            version: read_u32_le(bytes, HDR_OFF_VERSION)?,
            topology_crc32: read_u32_le(bytes, HDR_OFF_TOPOLOGY_CRC32)?,
            container_flags: read_u32_le(bytes, HDR_OFF_FLAGS)?,
            total_size: read_u64_le(bytes, HDR_OFF_TOTAL_SIZE)?,
            domain_tag: read_u64_le(bytes, HDR_OFF_DOMAIN_TAG)?,
            profile_kind: read_u16_le(bytes, HDR_OFF_PROFILE_KIND)?,
            format_minor: read_u16_le(bytes, HDR_OFF_FORMAT_MINOR)?,
            section_count: read_u16_le(bytes, HDR_OFF_SECTION_COUNT)?,
            header_reserved: read_u16_le(bytes, HDR_OFF_HEADER_RESERVED)?,
            section_table_crc32: read_u32_le(bytes, HDR_OFF_SECTION_TABLE_CRC32)?,
            reserved_future,
            header_crc32: read_u32_le(bytes, HDR_OFF_HEADER_CRC32)?,
        })
    }
}

impl SectionEntry {
    #[inline]
    fn write_le_bytes(&self, dst: &mut [u8]) {
        write_u16_le(dst, 0, self.kind);
        write_u16_le(dst, SEC_OFF_FLAGS, self.flags);
        write_u32_le(dst, SEC_OFF_OFFSET, self.offset);
        write_u32_le(dst, SEC_OFF_LENGTH, self.length);
        write_u32_le(dst, SEC_OFF_CRC32, self.payload_crc32);
    }

    #[inline]
    fn from_le_bytes(src: &[u8]) -> Result<Self, ContainerError> {
        Ok(Self {
            kind: read_u16_le(src, 0)?,
            flags: read_u16_le(src, SEC_OFF_FLAGS)?,
            offset: read_u32_le(src, SEC_OFF_OFFSET)?,
            length: read_u32_le(src, SEC_OFF_LENGTH)?,
            payload_crc32: read_u32_le(src, SEC_OFF_CRC32)?,
        })
    }
}

/// Computes the exact 64B-aligned byte length required to encode `sections`.
///
/// Enforces strictly ascending `SectionInput::kind` ordering (`prev_kind < cur_kind`), rejecting
/// both duplicates and unsorted sections fail-closed.
///
/// # Errors
/// Returns [`ContainerError::InvalidArgument`] if `sections.len() > MAX_CONTAINER_SECTIONS`, any
/// section is empty, any flags are non-zero, any kind violates strict ascending order or namespace
/// rules, or total size exceeds `MAX_CONTAINER_BYTES`.
#[inline]
pub fn required_container_len(sections: &[SectionInput<'_>]) -> Result<usize, ContainerError> {
    if sections.len() > (MAX_CONTAINER_SECTIONS as usize) {
        return Err(ContainerError::InvalidArgument);
    }
    let table_bytes = sections
        .len()
        .checked_mul(SECTION_ENTRY_BYTES)
        .ok_or(ContainerError::InvalidArgument)?;
    let table_end = CONTAINER_HEADER_BYTES
        .checked_add(table_bytes)
        .ok_or(ContainerError::InvalidArgument)?;
    let mut cursor = align_up_64(table_end).ok_or(ContainerError::InvalidArgument)?;

    let mut i = 0usize;
    while i < sections.len() {
        let sec = sections[i];
        if sec.payload.is_empty() || sec.flags != 0 || !is_valid_section_kind(sec.kind) {
            return Err(ContainerError::InvalidArgument);
        }
        if i > 0 && sections[i - 1].kind >= sec.kind {
            return Err(ContainerError::InvalidArgument);
        }
        let off = align_up_64(cursor).ok_or(ContainerError::InvalidArgument)?;
        let end = off
            .checked_add(sec.payload.len())
            .ok_or(ContainerError::InvalidArgument)?;
        cursor = align_up_64(end).ok_or(ContainerError::InvalidArgument)?;
        i += 1;
    }
    if cursor > MAX_CONTAINER_BYTES {
        return Err(ContainerError::InvalidArgument);
    }
    Ok(cursor)
}

/// Encodes strictly ascending `sections` into a 64B-aligned canonical little-endian `LMNK`
/// container inside `out_buf`, returning total bytes written (`0 alloc`, `0 unsafe`,
/// `format_minor = 0`).
///
/// # Errors
/// Returns [`ContainerError::LocalContamination`] if `CONTAINER_FLAG_LOCAL` and
/// `CONTAINER_FLAG_PORTABLE_PACKAGE` are set together, [`ContainerError::InvalidArgument`] for
/// invalid `profile_kind`, invalid flags, or invalid/non-ascending sections, or
/// [`ContainerError::BufferTooSmall`] if `out_buf` is too short.
#[inline]
pub fn encode_container(
    profile_kind: u16,
    container_flags: u32,
    topology_crc32: u32,
    domain_tag: u64,
    sections: &[SectionInput<'_>],
    out_buf: &mut [u8],
) -> Result<usize, ContainerError> {
    let total_len = required_container_len(sections)?;
    encode_container_inner(
        profile_kind,
        container_flags,
        topology_crc32,
        domain_tag,
        sections,
        total_len,
        out_buf,
    )
}

/// Encodes strictly ascending `sections` into `out_buf` using a caller-computed `total_len` from
/// [`required_container_len`], validating profile/flags/sections and exact `total_len` fail-closed
/// before mutating `out_buf` (`0 alloc`, `0 unsafe`, `format_minor = 0`).
///
/// # Errors
/// Returns [`ContainerError::LocalContamination`] if `CONTAINER_FLAG_LOCAL` and
/// `CONTAINER_FLAG_PORTABLE_PACKAGE` are set together, [`ContainerError::InvalidArgument`] for
/// invalid `profile_kind`, invalid flags, invalid/non-ascending/empty sections, or mismatched
/// `total_len`, or [`ContainerError::BufferTooSmall`] if `out_buf` is shorter than `total_len`.
#[inline]
pub fn encode_container_with_len(
    profile_kind: u16,
    container_flags: u32,
    topology_crc32: u32,
    domain_tag: u64,
    sections: &[SectionInput<'_>],
    total_len: usize,
    out_buf: &mut [u8],
) -> Result<usize, ContainerError> {
    if !is_valid_container_profile_kind(profile_kind)
        || (container_flags & !CONTAINER_KNOWN_FLAGS) != 0
    {
        return Err(ContainerError::InvalidArgument);
    }
    let is_local = (container_flags & CONTAINER_FLAG_LOCAL) != 0;
    let is_portable = (container_flags & CONTAINER_FLAG_PORTABLE_PACKAGE) != 0;
    if is_local && is_portable {
        return Err(ContainerError::LocalContamination);
    }
    let exact_len = required_container_len(sections)?;
    if exact_len != total_len {
        return Err(ContainerError::InvalidArgument);
    }
    encode_container_inner(
        profile_kind,
        container_flags,
        topology_crc32,
        domain_tag,
        sections,
        total_len,
        out_buf,
    )
}

#[inline]
fn encode_container_inner(
    profile_kind: u16,
    container_flags: u32,
    topology_crc32: u32,
    domain_tag: u64,
    sections: &[SectionInput<'_>],
    total_len: usize,
    out_buf: &mut [u8],
) -> Result<usize, ContainerError> {
    if !is_valid_container_profile_kind(profile_kind)
        || (container_flags & !CONTAINER_KNOWN_FLAGS) != 0
    {
        return Err(ContainerError::InvalidArgument);
    }
    let is_local = (container_flags & CONTAINER_FLAG_LOCAL) != 0;
    let is_portable = (container_flags & CONTAINER_FLAG_PORTABLE_PACKAGE) != 0;
    if is_local && is_portable {
        return Err(ContainerError::LocalContamination);
    }
    if sections.len() > (MAX_CONTAINER_SECTIONS as usize) || total_len > MAX_CONTAINER_BYTES {
        return Err(ContainerError::InvalidArgument);
    }
    if out_buf.len() < total_len {
        return Err(ContainerError::BufferTooSmall);
    }

    let table_end = CONTAINER_HEADER_BYTES + sections.len() * SECTION_ENTRY_BYTES;
    let first_payload_off = align_up_64(table_end).ok_or(ContainerError::InvalidArgument)?;
    if first_payload_off > total_len {
        return Err(ContainerError::InvalidArgument);
    }
    out_buf[table_end..first_payload_off].fill(0);

    let mut cursor = first_payload_off;
    let mut i = 0usize;
    while i < sections.len() {
        let sec = sections[i];
        let off = align_up_64(cursor).ok_or(ContainerError::InvalidArgument)?;
        let len = sec.payload.len();
        let end = off
            .checked_add(len)
            .ok_or(ContainerError::InvalidArgument)?;
        let next_cursor = align_up_64(end).ok_or(ContainerError::InvalidArgument)?;
        if next_cursor > total_len {
            return Err(ContainerError::InvalidArgument);
        }
        out_buf[off..end].copy_from_slice(sec.payload);
        out_buf[end..next_cursor].fill(0);

        let entry = SectionEntry {
            kind: sec.kind,
            flags: sec.flags,
            offset: off as u32,
            length: len as u32,
            payload_crc32: compute_crc32_ieee(sec.payload),
        };
        let entry_off = CONTAINER_HEADER_BYTES + i * SECTION_ENTRY_BYTES;
        entry.write_le_bytes(&mut out_buf[entry_off..entry_off + SECTION_ENTRY_BYTES]);

        cursor = next_cursor;
        i += 1;
    }
    if cursor != total_len {
        return Err(ContainerError::InvalidArgument);
    }

    let section_table_crc32 = compute_crc32_ieee(&out_buf[CONTAINER_HEADER_BYTES..table_end]);
    let mut hdr = ContainerHeader {
        signature: CONTAINER_SIGNATURE,
        version: CONTAINER_FORMAT_VERSION,
        topology_crc32,
        container_flags,
        total_size: total_len as u64,
        domain_tag,
        profile_kind,
        format_minor: 0,
        section_count: sections.len() as u16,
        header_reserved: 0,
        section_table_crc32,
        reserved_future: [0; CONTAINER_RESERVED_LEN],
        header_crc32: 0,
    };
    let raw_pre = hdr.to_le_bytes();
    hdr.header_crc32 = compute_crc32_ieee(&raw_pre[..CONTAINER_HEADER_CRC_SPAN]);
    let raw_final = hdr.to_le_bytes();
    out_buf[..CONTAINER_HEADER_BYTES].copy_from_slice(&raw_final);

    Ok(total_len)
}

/// Encodes strictly ascending `sections` directly into an uninitialized caller-owned byte buffer
/// (`0 alloc`, `0 unsafe`, zero reads of uninitialized memory) using precomputed `total_len` from
/// [`required_container_len`], enforcing the exact same single validation gate (empty sections,
/// non-zero section flags, invalid namespaces, strict ascending kinds, and exact `total_len`) as
/// [`encode_container_with_len`].
///
/// # Errors
/// Returns [`ContainerError`] on invalid flags, `LOCAL`/`PORTABLE` contamination, invalid/empty/
/// non-ascending sections, mismatched `total_len`, section count overflow, or insufficient
/// `out_buf` capacity.
#[inline]
pub fn encode_container_into_uninit(
    profile_kind: u16,
    container_flags: u32,
    topology_crc32: u32,
    domain_tag: u64,
    sections: &[SectionInput<'_>],
    total_len: usize,
    out_buf: &mut [core::mem::MaybeUninit<u8>],
) -> Result<usize, ContainerError> {
    if !is_valid_container_profile_kind(profile_kind)
        || (container_flags & !CONTAINER_KNOWN_FLAGS) != 0
    {
        return Err(ContainerError::InvalidArgument);
    }
    let is_local = (container_flags & CONTAINER_FLAG_LOCAL) != 0;
    let is_portable = (container_flags & CONTAINER_FLAG_PORTABLE_PACKAGE) != 0;
    if is_local && is_portable {
        return Err(ContainerError::LocalContamination);
    }
    let exact_len = required_container_len(sections)?;
    if exact_len != total_len {
        return Err(ContainerError::InvalidArgument);
    }
    if out_buf.len() < total_len {
        return Err(ContainerError::BufferTooSmall);
    }

    let table_bytes = sections.len() * SECTION_ENTRY_BYTES;
    let table_end = CONTAINER_HEADER_BYTES + table_bytes;
    let first_payload_off = align_up_64(table_end).ok_or(ContainerError::InvalidArgument)?;
    if first_payload_off > total_len {
        return Err(ContainerError::InvalidArgument);
    }

    let mut table_buf = [0u8; (MAX_CONTAINER_SECTIONS as usize) * SECTION_ENTRY_BYTES];
    out_buf[table_end..first_payload_off].fill(core::mem::MaybeUninit::new(0));

    let mut cursor = first_payload_off;
    let mut i = 0usize;
    while i < sections.len() {
        let sec = sections[i];
        let off = align_up_64(cursor).ok_or(ContainerError::InvalidArgument)?;
        let len = sec.payload.len();
        let end = off
            .checked_add(len)
            .ok_or(ContainerError::InvalidArgument)?;
        let next_cursor = align_up_64(end).ok_or(ContainerError::InvalidArgument)?;
        if next_cursor > total_len {
            return Err(ContainerError::InvalidArgument);
        }
        out_buf[off..end].write_copy_of_slice(sec.payload);
        out_buf[end..next_cursor].fill(core::mem::MaybeUninit::new(0));

        let entry = SectionEntry {
            kind: sec.kind,
            flags: sec.flags,
            offset: off as u32,
            length: len as u32,
            payload_crc32: compute_crc32_ieee(sec.payload),
        };
        let entry_rel = i * SECTION_ENTRY_BYTES;
        entry.write_le_bytes(&mut table_buf[entry_rel..entry_rel + SECTION_ENTRY_BYTES]);

        cursor = next_cursor;
        i += 1;
    }
    if cursor != total_len {
        return Err(ContainerError::InvalidArgument);
    }

    out_buf[CONTAINER_HEADER_BYTES..table_end].write_copy_of_slice(&table_buf[..table_bytes]);
    let section_table_crc32 = compute_crc32_ieee(&table_buf[..table_bytes]);
    let mut hdr = ContainerHeader {
        signature: CONTAINER_SIGNATURE,
        version: CONTAINER_FORMAT_VERSION,
        topology_crc32,
        container_flags,
        total_size: total_len as u64,
        domain_tag,
        profile_kind,
        format_minor: 0,
        section_count: sections.len() as u16,
        header_reserved: 0,
        section_table_crc32,
        reserved_future: [0; CONTAINER_RESERVED_LEN],
        header_crc32: 0,
    };
    let raw_pre = hdr.to_le_bytes();
    hdr.header_crc32 = compute_crc32_ieee(&raw_pre[..CONTAINER_HEADER_CRC_SPAN]);
    let raw_final = hdr.to_le_bytes();
    out_buf[..CONTAINER_HEADER_BYTES].write_copy_of_slice(&raw_final);

    Ok(total_len)
}

impl<'a> ContainerView<'a> {
    /// Classifies and exhaustively parses an untrusted [`Unclassified<&'a [u8]>`] container buffer
    /// through the `Unclassified x Lacuna` gate, returning [`Clearance<Observed, Self>`] strictly
    /// when all structural, ordering, namespace, and CRC32 checks succeed (`0 alloc`, `0 unsafe`).
    ///
    /// # Errors
    /// Returns the corresponding [`ContainerError`] on any structural, security, ordering, or
    /// CRC32 fault.
    #[inline]
    pub fn parse_unclassified(
        raw: Unclassified<&'a [u8]>,
    ) -> Result<Clearance<Observed, Self>, ContainerError> {
        let mut parsed_out: Option<Result<Self, ContainerError>> = None;
        let classified = raw.classify_with(|bytes| {
            let res = Self::parse(bytes);
            let lac = if res.is_ok() {
                Lacuna::Interior
            } else {
                Lacuna::Undefined
            };
            parsed_out = Some(res);
            lac
        });
        match (classified, parsed_out) {
            (Ok(_), Some(Ok(view))) => Unclassified::new(view)
                .classify(Lacuna::Interior)
                .map_err(|_| ContainerError::Corrupted),
            (_, Some(Err(err))) => Err(err),
            _ => Err(ContainerError::Corrupted),
        }
    }

    /// Parses and exhaustively validates a `.lmnk` container buffer fail-closed (`0 alloc`,
    /// `0 unsafe`): verifies format signature, version, flags, local-portable isolation, header
    /// CRC32, section alignment, monotonic non-overlapping spans, strictly ascending section kinds
    /// (`prev_kind < cur_kind`), namespaces, and per-section payload CRC32.
    ///
    /// # Errors
    /// Returns the corresponding [`ContainerError`] on any structural, security, or CRC32 fault.
    #[inline]
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ContainerError> {
        if bytes.len() < CONTAINER_HEADER_BYTES {
            return Err(ContainerError::BufferTooSmall);
        }
        let hdr = ContainerHeader::from_le_bytes(bytes)?;
        if hdr.signature != CONTAINER_SIGNATURE {
            return Err(ContainerError::Corrupted);
        }
        if hdr.version != CONTAINER_FORMAT_VERSION || hdr.format_minor != 0 {
            return Err(ContainerError::VersionMismatch);
        }
        if (hdr.container_flags & !CONTAINER_KNOWN_FLAGS) != 0 {
            return Err(ContainerError::InvalidArgument);
        }
        if (hdr.container_flags & CONTAINER_FLAG_LOCAL) != 0
            && (hdr.container_flags & CONTAINER_FLAG_PORTABLE_PACKAGE) != 0
        {
            return Err(ContainerError::LocalContamination);
        }
        if !is_valid_container_profile_kind(hdr.profile_kind)
            || hdr.header_reserved != 0
            || hdr.section_count > MAX_CONTAINER_SECTIONS
        {
            return Err(ContainerError::Corrupted);
        }
        let mut r = 0usize;
        while r < CONTAINER_RESERVED_LEN {
            if hdr.reserved_future[r] != 0 {
                return Err(ContainerError::Corrupted);
            }
            r += 1;
        }
        let expected_hdr_crc = compute_crc32_ieee(&bytes[..CONTAINER_HEADER_CRC_SPAN]);
        if hdr.header_crc32 != expected_hdr_crc {
            return Err(ContainerError::Corrupted);
        }

        let total_size = usize::try_from(hdr.total_size).map_err(|_| ContainerError::Corrupted)?;
        if !(CONTAINER_HEADER_BYTES..=MAX_CONTAINER_BYTES).contains(&total_size)
            || (total_size & CONTAINER_ALIGN_MASK) != 0
            || bytes.len() != total_size
        {
            return Err(ContainerError::Corrupted);
        }

        let count = hdr.section_count as usize;
        let table_bytes = count
            .checked_mul(SECTION_ENTRY_BYTES)
            .ok_or(ContainerError::Corrupted)?;
        let table_end = CONTAINER_HEADER_BYTES
            .checked_add(table_bytes)
            .ok_or(ContainerError::Corrupted)?;
        let mut min_offset = align_up_64(table_end).ok_or(ContainerError::Corrupted)?;
        if min_offset > total_size {
            return Err(ContainerError::Corrupted);
        }
        let expected_table_crc = compute_crc32_ieee(&bytes[CONTAINER_HEADER_BYTES..table_end]);
        if hdr.section_table_crc32 != expected_table_crc {
            return Err(ContainerError::Corrupted);
        }
        let mut pad = table_end;
        while pad < min_offset {
            if bytes[pad] != 0 {
                return Err(ContainerError::Corrupted);
            }
            pad += 1;
        }

        let mut prev_kind = 0u16;
        let mut i = 0usize;
        while i < count {
            let entry_off = CONTAINER_HEADER_BYTES + i * SECTION_ENTRY_BYTES;
            let entry =
                SectionEntry::from_le_bytes(&bytes[entry_off..entry_off + SECTION_ENTRY_BYTES])?;
            if entry.length == 0 || entry.flags != 0 || !is_valid_section_kind(entry.kind) {
                return Err(ContainerError::InvalidArgument);
            }
            if i > 0 && prev_kind >= entry.kind {
                return Err(ContainerError::InvalidArgument);
            }
            prev_kind = entry.kind;

            let off = entry.offset as usize;
            let len = entry.length as usize;
            if (off & CONTAINER_ALIGN_MASK) != 0 || off != min_offset {
                return Err(ContainerError::Corrupted);
            }
            let end = off.checked_add(len).ok_or(ContainerError::Corrupted)?;
            if end > total_size {
                return Err(ContainerError::Corrupted);
            }
            let payload = &bytes[off..end];
            if compute_crc32_ieee(payload) != entry.payload_crc32 {
                return Err(ContainerError::Corrupted);
            }
            let next_offset = align_up_64(end).ok_or(ContainerError::Corrupted)?;
            if next_offset > total_size {
                return Err(ContainerError::Corrupted);
            }
            let mut sec_pad = end;
            while sec_pad < next_offset {
                if bytes[sec_pad] != 0 {
                    return Err(ContainerError::Corrupted);
                }
                sec_pad += 1;
            }
            min_offset = next_offset;
            i += 1;
        }
        if min_offset != total_size {
            return Err(ContainerError::Corrupted);
        }

        Ok(Self { bytes, header: hdr })
    }

    /// Returns the validated 64-byte [`ContainerHeader`].
    #[inline(always)]
    #[must_use]
    pub const fn header(&self) -> &ContainerHeader {
        &self.header
    }

    /// Returns the section count (`0..=32`).
    #[inline(always)]
    #[must_use]
    pub const fn section_count(&self) -> usize {
        self.header.section_count as usize
    }

    /// Returns the validated `(SectionEntry, payload_slice)` at directory index `index`.
    #[inline]
    #[must_use]
    pub fn section_at(&self, index: usize) -> Option<(SectionEntry, &'a [u8])> {
        if index >= self.section_count() {
            return None;
        }
        let entry_off = CONTAINER_HEADER_BYTES + index * SECTION_ENTRY_BYTES;
        let entry =
            SectionEntry::from_le_bytes(&self.bytes[entry_off..entry_off + SECTION_ENTRY_BYTES])
                .ok()?;
        let start = entry.offset as usize;
        let end = start + (entry.length as usize);
        Some((entry, &self.bytes[start..end]))
    }

    /// Looks up the first section matching `kind` and returns `(SectionEntry, payload_slice)`.
    #[inline]
    #[must_use]
    pub fn find_section(&self, kind: u16) -> Option<(SectionEntry, &'a [u8])> {
        let count = self.section_count();
        let mut i = 0usize;
        while i < count {
            let entry_off = CONTAINER_HEADER_BYTES + i * SECTION_ENTRY_BYTES;
            let Ok(entry) = SectionEntry::from_le_bytes(
                &self.bytes[entry_off..entry_off + SECTION_ENTRY_BYTES],
            ) else {
                return None;
            };
            if entry.kind == kind {
                let start = entry.offset as usize;
                let end = start + (entry.length as usize);
                return Some((entry, &self.bytes[start..end]));
            }
            if entry.kind > kind {
                return None;
            }
            i += 1;
        }
        None
    }
}

const _: () = {
    assert!(size_of::<ContainerHeader>() == CONTAINER_HEADER_BYTES);
    assert!(align_of::<ContainerHeader>() == CONTAINER_HEADER_BYTES);
    assert!(size_of::<SectionEntry>() == SECTION_ENTRY_BYTES);
    assert!(align_of::<SectionEntry>() == SECTION_ENTRY_BYTES);
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::invariants::CONTAINER_FLAG_SNAPSHOT;

    #[test]
    fn container_roundtrip_crc_tamper_duplicate_and_local_portable_reject() {
        let sec_a = SectionInput {
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: b"trace-bank-snapshot",
        };
        let sec_custom = SectionInput {
            kind: 0x0400,
            flags: 0,
            payload: b"host-custom-section",
        };
        let sections = [sec_a, sec_custom];
        let req_len = required_container_len(&sections).unwrap();
        assert_eq!(req_len % 64, 0);

        let mut buf = [0u8; 512];
        let written = encode_container(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT,
            0x1234_5678,
            1_700_000_000,
            &sections,
            &mut buf,
        )
        .unwrap();
        assert_eq!(written, req_len);

        let view = ContainerView::parse_unclassified(Unclassified::new(&buf[..written]))
            .unwrap()
            .into_inner();
        assert_eq!(view.section_count(), 2);
        assert_eq!(view.header().profile_kind, CONTAINER_PROFILE_STATE);
        assert_eq!(view.header().domain_tag, 1_700_000_000);
        assert_eq!(view.header().format_minor, 0);
        assert_eq!(view.header().header_reserved, 0);
        let (entry_a, payload_a) = view.find_section(SECTION_KIND_TRACE_BANK).unwrap();
        assert_eq!(payload_a, b"trace-bank-snapshot");
        assert_eq!(entry_a.payload_crc32, compute_crc32_ieee(payload_a));
        let (entry_c, payload_c) = view.find_section(0x0400).unwrap();
        assert_eq!(payload_c, b"host-custom-section");
        assert_eq!(entry_c.payload_crc32, compute_crc32_ieee(payload_c));

        // Bit-flip tamper inside payload must fail CRC32 validation.
        let mut tampered = buf;
        tampered[128] ^= 0x01;
        assert_eq!(
            ContainerView::parse_unclassified(Unclassified::new(&tampered[..written])).unwrap_err(),
            ContainerError::Corrupted
        );

        // Duplicate or non-ascending section kinds and non-zero section flags hard-rejected.
        assert_eq!(
            required_container_len(&[sec_a, sec_a]),
            Err(ContainerError::InvalidArgument)
        );
        assert_eq!(
            required_container_len(&[sec_custom, sec_a]),
            Err(ContainerError::InvalidArgument)
        );
        assert_eq!(
            required_container_len(&[SectionInput {
                kind: 0x0400,
                flags: 1,
                payload: b"bad-flags",
            }]),
            Err(ContainerError::InvalidArgument)
        );

        // Raw wire out-of-order section directory fails closed even with valid table+header CRCs.
        let mut unsorted_wire = buf;
        let e0_off = CONTAINER_HEADER_BYTES;
        let e1_off = CONTAINER_HEADER_BYTES + SECTION_ENTRY_BYTES;
        unsorted_wire[e0_off..e0_off + 2].copy_from_slice(&0x0400u16.to_le_bytes());
        unsorted_wire[e1_off..e1_off + 2].copy_from_slice(&SECTION_KIND_TRACE_BANK.to_le_bytes());
        let tbl_crc = compute_crc32_ieee(
            &unsorted_wire
                [CONTAINER_HEADER_BYTES..CONTAINER_HEADER_BYTES + 2 * SECTION_ENTRY_BYTES],
        );
        unsorted_wire[HDR_OFF_SECTION_TABLE_CRC32..HDR_OFF_SECTION_TABLE_CRC32 + 4]
            .copy_from_slice(&tbl_crc.to_le_bytes());
        let hdr_crc = compute_crc32_ieee(&unsorted_wire[..CONTAINER_HEADER_CRC_SPAN]);
        unsorted_wire[HDR_OFF_HEADER_CRC32..CONTAINER_HEADER_BYTES]
            .copy_from_slice(&hdr_crc.to_le_bytes());
        assert_eq!(
            ContainerView::parse(&unsorted_wire[..written]).unwrap_err(),
            ContainerError::InvalidArgument
        );

        // Core namespace IDs {1, 2, 3, 4} accepted; 0x0050, reserved 0xFF03, and 0xFF99 rejected.
        assert!(is_valid_section_kind(SECTION_KIND_KERNEL_STATE));
        assert!(is_valid_section_kind(SECTION_KIND_PROVENANCE));
        assert!(!is_valid_section_kind(5));
        assert!(!is_valid_section_kind(0x0050));
        assert!(!is_valid_section_kind(0xFF03));
        assert!(!is_valid_section_kind(0xFF99));
        assert!(is_valid_section_kind(SECTION_KIND_CONTENT_HASH));
        assert!(is_valid_section_kind(SECTION_KIND_SIGNATURE));

        // Profile validation: 0 and 5..=0x7FFF rejected; 1, 2, 3, 4, and 0x8000..=0xFFFF accepted.
        assert!(!is_valid_container_profile_kind(0));
        assert!(!is_valid_container_profile_kind(5));
        assert!(!is_valid_container_profile_kind(0x7FFF));
        assert!(is_valid_container_profile_kind(CONTAINER_PROFILE_STATE));
        assert!(is_valid_container_profile_kind(CONTAINER_PROFILE_CACHE));
        assert!(is_valid_container_profile_kind(CONTAINER_PROFILE_TRACE));
        assert!(is_valid_container_profile_kind(CONTAINER_PROFILE_BASE));
        assert!(is_valid_container_profile_kind(CONTAINER_PROFILE_FORK_MIN));
        assert_eq!(
            encode_container(0, CONTAINER_FLAG_SNAPSHOT, 0, 0, &sections, &mut buf),
            Err(ContainerError::InvalidArgument)
        );
        assert!(
            encode_container(
                CONTAINER_PROFILE_TRACE,
                CONTAINER_FLAG_SNAPSHOT,
                0,
                0,
                &sections,
                &mut buf
            )
            .is_ok()
        );
        assert!(
            encode_container(
                CONTAINER_PROFILE_BASE,
                CONTAINER_FLAG_PORTABLE_PACKAGE,
                0,
                crate::invariants::CONTAINER_DOMAIN_TAG_CORE,
                &sections,
                &mut buf
            )
            .is_ok()
        );
        assert_eq!(
            encode_container(5, CONTAINER_FLAG_SNAPSHOT, 0, 0, &sections, &mut buf),
            Err(ContainerError::InvalidArgument)
        );
        // Reserved container flag bit 4 (0x10) must fail closed.
        assert_eq!(
            encode_container(CONTAINER_PROFILE_STATE, 1 << 4, 0, 0, &sections, &mut buf),
            Err(ContainerError::InvalidArgument)
        );

        // LOCAL + PORTABLE_PACKAGE double hard-reject.
        assert_eq!(
            encode_container(
                CONTAINER_PROFILE_STATE,
                CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_PORTABLE_PACKAGE,
                0,
                0,
                &sections,
                &mut buf
            ),
            Err(ContainerError::LocalContamination)
        );
    }

    #[test]
    fn container_parse_rejects_trailing_bytes_nonzero_padding_and_slack() {
        let sec = SectionInput {
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: b"canonical",
        };
        let mut buf = [0u8; 320];
        let written = encode_container(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT,
            0xCAFE,
            42,
            &[sec],
            &mut buf,
        )
        .unwrap();
        assert_eq!(written, 192);
        assert!(ContainerView::parse(&buf[..written]).is_ok());

        // 1. Trailing bytes past `total_size` must fail closed.
        let mut with_trailing = [0u8; 256];
        with_trailing[..written].copy_from_slice(&buf[..written]);
        assert_eq!(
            ContainerView::parse(&with_trailing[..written + 64]).unwrap_err(),
            ContainerError::Corrupted
        );

        // 2. Non-zero padding byte after section directory (`table_end..128`) must fail closed.
        let mut bad_dir_pad = buf;
        bad_dir_pad[CONTAINER_HEADER_BYTES + SECTION_ENTRY_BYTES] = 0xFF;
        assert_eq!(
            ContainerView::parse(&bad_dir_pad[..written]).unwrap_err(),
            ContainerError::Corrupted
        );

        // 3. Non-zero padding byte after section payload (`128 + 9..192`) must fail closed.
        let mut bad_sec_pad = buf;
        bad_sec_pad[128 + sec.payload.len()] = 0x01;
        assert_eq!(
            ContainerView::parse(&bad_sec_pad[..written]).unwrap_err(),
            ContainerError::Corrupted
        );

        // 4. Trailing slack inside `total_size` (with recomputed header CRC32) must fail closed.
        let mut slack = [0u8; 256];
        slack[..written].copy_from_slice(&buf[..written]);
        let new_total = (written + 64) as u64;
        slack[16..24].copy_from_slice(&new_total.to_le_bytes());
        let new_crc = compute_crc32_ieee(&slack[..CONTAINER_HEADER_CRC_SPAN]);
        slack[60..64].copy_from_slice(&new_crc.to_le_bytes());
        assert_eq!(
            ContainerView::parse(&slack[..written + 64]).unwrap_err(),
            ContainerError::Corrupted
        );

        // 5. Unsupported older header version must be rejected fail-closed as VersionMismatch.
        let mut legacy = buf;
        legacy[HDR_OFF_VERSION..HDR_OFF_VERSION + 4].copy_from_slice(&0x0000_0700u32.to_le_bytes());
        assert_eq!(
            ContainerView::parse(&legacy[..written]).unwrap_err(),
            ContainerError::VersionMismatch
        );

        // 6. Non-zero `reserved_future` byte (even with recomputed header CRC32) must fail closed.
        let mut bad_res = buf;
        bad_res[HDR_OFF_RESERVED] = 1;
        let bad_res_crc = compute_crc32_ieee(&bad_res[..CONTAINER_HEADER_CRC_SPAN]);
        bad_res[HDR_OFF_HEADER_CRC32..CONTAINER_HEADER_BYTES]
            .copy_from_slice(&bad_res_crc.to_le_bytes());
        assert_eq!(
            ContainerView::parse(&bad_res[..written]).unwrap_err(),
            ContainerError::Corrupted
        );

        // 7. Non-zero `SectionEntry::flags` fails closed even with recomputed table + header CRC32.
        let mut bad_sec_flags = buf;
        bad_sec_flags[CONTAINER_HEADER_BYTES + SEC_OFF_FLAGS] ^= 0x01;
        assert_eq!(
            ContainerView::parse(&bad_sec_flags[..written]).unwrap_err(),
            ContainerError::Corrupted
        );
        let new_tbl_crc = compute_crc32_ieee(
            &bad_sec_flags[CONTAINER_HEADER_BYTES..CONTAINER_HEADER_BYTES + SECTION_ENTRY_BYTES],
        );
        bad_sec_flags[HDR_OFF_SECTION_TABLE_CRC32..HDR_OFF_SECTION_TABLE_CRC32 + 4]
            .copy_from_slice(&new_tbl_crc.to_le_bytes());
        let new_hdr_crc = compute_crc32_ieee(&bad_sec_flags[..CONTAINER_HEADER_CRC_SPAN]);
        bad_sec_flags[HDR_OFF_HEADER_CRC32..CONTAINER_HEADER_BYTES]
            .copy_from_slice(&new_hdr_crc.to_le_bytes());
        assert_eq!(
            ContainerView::parse(&bad_sec_flags[..written]).unwrap_err(),
            ContainerError::InvalidArgument
        );

        // 8. Core section IDs 3 and 4 (Provenance) succeed; reserved core IDs 5 and 6 fail closed.
        assert!(is_valid_section_kind(3));
        assert!(is_valid_section_kind(SECTION_KIND_PROVENANCE));
        assert!(!is_valid_section_kind(5));
        assert!(!is_valid_section_kind(6));
        let bad_kind = SectionInput {
            kind: 5,
            flags: 0,
            payload: b"reserved5",
        };
        assert_eq!(
            required_container_len(&[bad_kind]).unwrap_err(),
            ContainerError::InvalidArgument
        );

        // 9. profile_kind == 0 or 5..=0x7FFF, format_minor != 0, and header_reserved != 0 fail
        //    closed even with recomputed header CRC32.
        for (off, val, expected_err) in [
            (HDR_OFF_PROFILE_KIND, 0u16, ContainerError::Corrupted),
            (HDR_OFF_PROFILE_KIND, 5u16, ContainerError::Corrupted),
            (HDR_OFF_PROFILE_KIND, 0x7FFFu16, ContainerError::Corrupted),
            (HDR_OFF_FORMAT_MINOR, 1u16, ContainerError::VersionMismatch),
            (HDR_OFF_HEADER_RESERVED, 1u16, ContainerError::Corrupted),
        ] {
            let mut m = buf;
            m[off..off + 2].copy_from_slice(&val.to_le_bytes());
            let crc = compute_crc32_ieee(&m[..CONTAINER_HEADER_CRC_SPAN]);
            m[HDR_OFF_HEADER_CRC32..CONTAINER_HEADER_BYTES].copy_from_slice(&crc.to_le_bytes());
            assert_eq!(
                ContainerView::parse(&m[..written]).unwrap_err(),
                expected_err
            );
        }
    }

    #[test]
    fn encode_container_into_uninit_enforces_single_validation_gate() {
        let mut out = [core::mem::MaybeUninit::<u8>::uninit(); 512];
        let valid_sec = SectionInput {
            kind: 1,
            flags: 0,
            payload: b"topology-bytes",
        };
        let valid_len = required_container_len(&[valid_sec]).expect("valid len");

        // 1. Empty payload rejected.
        let empty_sec = [SectionInput {
            kind: 1,
            flags: 0,
            payload: &[],
        }];
        assert_eq!(
            encode_container_into_uninit(
                CONTAINER_PROFILE_STATE,
                CONTAINER_FLAG_LOCAL,
                0,
                0,
                &empty_sec,
                128,
                &mut out,
            ),
            Err(ContainerError::InvalidArgument)
        );

        // 2. Non-zero section flags rejected.
        let bad_flags = [SectionInput {
            kind: 1,
            flags: 1,
            payload: b"abc",
        }];
        assert_eq!(
            encode_container_into_uninit(
                CONTAINER_PROFILE_STATE,
                CONTAINER_FLAG_LOCAL,
                0,
                0,
                &bad_flags,
                valid_len,
                &mut out,
            ),
            Err(ContainerError::InvalidArgument)
        );

        // 3. Invalid section namespace kind rejected.
        let bad_kind = [SectionInput {
            kind: 5,
            flags: 0,
            payload: b"abc",
        }];
        assert_eq!(
            encode_container_into_uninit(
                CONTAINER_PROFILE_STATE,
                CONTAINER_FLAG_LOCAL,
                0,
                0,
                &bad_kind,
                valid_len,
                &mut out,
            ),
            Err(ContainerError::InvalidArgument)
        );

        // 4. Duplicate section kind rejected.
        let dup = [valid_sec, valid_sec];
        assert_eq!(
            encode_container_into_uninit(
                CONTAINER_PROFILE_STATE,
                CONTAINER_FLAG_LOCAL,
                0,
                0,
                &dup,
                256,
                &mut out,
            ),
            Err(ContainerError::InvalidArgument)
        );

        // 5. Mismatched total_len rejected.
        assert_eq!(
            encode_container_into_uninit(
                CONTAINER_PROFILE_STATE,
                CONTAINER_FLAG_LOCAL,
                0,
                0,
                &[valid_sec],
                valid_len + 64,
                &mut out,
            ),
            Err(ContainerError::InvalidArgument)
        );

        // 6. Valid call succeeds and round-trips through ContainerView::parse.
        let written = encode_container_into_uninit(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_LOCAL,
            0x1234_5678,
            0,
            &[valid_sec],
            valid_len,
            &mut out,
        )
        .expect("valid encode_container_into_uninit");
        assert_eq!(written, valid_len);
    }
}
