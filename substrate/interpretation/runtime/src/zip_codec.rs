// name: substrate/interpretation/runtime/src/zip_codec.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure in-memory PKZIP 2.0 Store-only (Method 0) codec with exact 64-byte payload alignment
//! (`0 std::fs`, `0 std::time`, `0 std::process`, `0` external deps).
//!
//! Enforces strict zero-comment EOCD pinning, canonical header cross-checks between Local File
//! Headers (LFH) and Central Directory (CD) records, contiguous non-overlapping span proofs over
//! `[0..cd_start)`, single zero-padded `0x4C4D` alignment extra records, and IEEE 802.3 CRC32.

use liminika_core::compute_crc32_ieee;

use crate::package::{
    LMNKP_ALIGN_EXTRA_HEADER_ID, LMNKP_MAX_ENTRIES, LMNKP_MAX_PACKAGE_BYTES, LmnkPackageEntry,
    LmnkPackageError, validate_package_entry_name, validate_portable_package_entry,
};
use crate::path_policy::check_relative_path_pair_collision;

pub(crate) const PKZIP_LFH_FIXED_BYTES: usize = 30;
pub(crate) const PKZIP_CD_FIXED_BYTES: usize = 46;
pub(crate) const PKZIP_EOCD_FIXED_BYTES: usize = 22;

const PKZIP_LOCAL_HEADER_SIG: u32 = 0x0403_4B50;
const PKZIP_CENTRAL_HEADER_SIG: u32 = 0x0201_4B50;
const PKZIP_EOCD_SIG: u32 = 0x0605_4B50;
const PKZIP_VERSION_NEEDED: u16 = 20;
/// OS-independent `version_made_by`: upper byte `0x00` (MS-DOS/FAT neutral), lower byte `20`
/// (PKZIP 2.0 specification), preventing host OS fingerprinting across Windows/Linux/macOS.
const PKZIP_VERSION_MADE_BY: u16 = 20;
const PKZIP_METHOD_STORE: u16 = 0;
const PKZIP_FLAG_UTF8: u16 = 0x0800;
/// Canonical minimum valid MS-DOS modification time: `00:00:00` (`0x0000`).
pub(crate) const PKZIP_CANONICAL_DOS_TIME: u16 = 0x0000;
/// Canonical minimum valid MS-DOS modification date: `1980-01-01` (`(0 << 9) | (1 << 5) | 1`).
pub(crate) const PKZIP_CANONICAL_DOS_DATE: u16 = 0x0021;
const PKZIP_ZIP64_EXTRA_ID: u16 = 0x0001;

#[derive(Debug, Clone)]
pub(crate) struct StagedZipEntry {
    pub(crate) name: String,
    pub(crate) payload: Vec<u8>,
    pub(crate) align_64: bool,
}

/// Serializes `primary` and `extra` in canonical UTF-8 byte lexicographic entry order into a
/// deterministic, OS-independent PKZIP 2.0 Store-only byte buffer with fixed `1980-01-01 00:00:00`
/// DOS timestamps and zero host attributes/comments.
pub(crate) fn build_zip_from_slices(
    primary: &[StagedZipEntry],
    extra: &[StagedZipEntry],
) -> Result<Vec<u8>, LmnkPackageError> {
    struct BuiltRecord<'a> {
        name: &'a str,
        flags: u16,
        crc32: u32,
        size_u32: u32,
        lfh_offset: u32,
    }

    let mut ordered: Vec<&StagedZipEntry> = Vec::with_capacity(primary.len() + extra.len());
    ordered.extend(primary.iter());
    ordered.extend(extra.iter());
    ordered.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));

    // Fail-closed uniqueness, case-folding, and file/dir prefix collision proof across all entries.
    for (idx, entry) in ordered.iter().enumerate() {
        for prev in &ordered[..idx] {
            if prev.name == entry.name {
                return Err(LmnkPackageError::InvalidEntryName(format!(
                    "duplicate entry '{}' in archive",
                    entry.name
                )));
            }
            check_relative_path_pair_collision(&prev.name, &entry.name)?;
        }
    }

    let mut out = Vec::new();
    let mut records = Vec::with_capacity(ordered.len());

    for entry in ordered {
        let lfh_offset = out.len();
        let lfh_offset_u32 = u32::try_from(lfh_offset)
            .map_err(|_| LmnkPackageError::LimitExceeded("LFH offset exceeds u32".to_string()))?;
        let name_bytes = entry.name.as_bytes();
        let name_len_u16 = u16::try_from(name_bytes.len())
            .map_err(|_| LmnkPackageError::LimitExceeded("entry name exceeds u16".to_string()))?;
        let size_u32 = u32::try_from(entry.payload.len()).map_err(|_| {
            LmnkPackageError::LimitExceeded("entry payload exceeds u32".to_string())
        })?;
        let crc32 = compute_crc32_ieee(&entry.payload);
        let flags = PKZIP_FLAG_UTF8;

        let lfh_base_end = lfh_offset
            .checked_add(PKZIP_LFH_FIXED_BYTES)
            .and_then(|v| v.checked_add(name_bytes.len()))
            .ok_or_else(|| LmnkPackageError::LimitExceeded("LFH size overflow".to_string()))?;

        let extra_total = if entry.align_64 {
            let rem = lfh_base_end & 63;
            if rem == 0 {
                0usize
            } else {
                let needed = 64 - rem;
                if needed < 4 { needed + 64 } else { needed }
            }
        } else {
            0usize
        };

        let extra_len_u16 = u16::try_from(extra_total).map_err(|_| {
            LmnkPackageError::AlignmentViolation("extra header length exceeds u16".to_string())
        })?;

        let projected_end = lfh_base_end
            .checked_add(extra_total)
            .and_then(|v| v.checked_add(entry.payload.len()))
            .ok_or_else(|| LmnkPackageError::LimitExceeded("archive size overflow".to_string()))?;
        if projected_end > LMNKP_MAX_PACKAGE_BYTES {
            return Err(LmnkPackageError::LimitExceeded(format!(
                "package payload length {projected_end} exceeds {LMNKP_MAX_PACKAGE_BYTES}"
            )));
        }

        // Local File Header (30 bytes)
        out.extend_from_slice(&PKZIP_LOCAL_HEADER_SIG.to_le_bytes());
        out.extend_from_slice(&PKZIP_VERSION_NEEDED.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&PKZIP_METHOD_STORE.to_le_bytes());
        out.extend_from_slice(&PKZIP_CANONICAL_DOS_TIME.to_le_bytes());
        out.extend_from_slice(&PKZIP_CANONICAL_DOS_DATE.to_le_bytes());
        out.extend_from_slice(&crc32.to_le_bytes());
        out.extend_from_slice(&size_u32.to_le_bytes());
        out.extend_from_slice(&size_u32.to_le_bytes());
        out.extend_from_slice(&name_len_u16.to_le_bytes());
        out.extend_from_slice(&extra_len_u16.to_le_bytes());
        out.extend_from_slice(name_bytes);

        if extra_total > 0 {
            let data_size = extra_total.checked_sub(4).ok_or_else(|| {
                LmnkPackageError::AlignmentViolation(
                    "extra_total unexpectedly < 4 for 64B alignment".to_string(),
                )
            })?;
            let data_size_u16 = u16::try_from(data_size).map_err(|_| {
                LmnkPackageError::AlignmentViolation("extra data_size exceeds u16".to_string())
            })?;
            out.extend_from_slice(&LMNKP_ALIGN_EXTRA_HEADER_ID.to_le_bytes());
            out.extend_from_slice(&data_size_u16.to_le_bytes());
            out.resize(out.len() + data_size, 0);
        }

        let data_offset = out.len();
        if entry.align_64 && (data_offset & 63) != 0 {
            return Err(LmnkPackageError::AlignmentViolation(format!(
                "internal 64B alignment error for '{}' at offset {data_offset}",
                entry.name
            )));
        }
        out.extend_from_slice(&entry.payload);

        records.push(BuiltRecord {
            name: entry.name.as_str(),
            flags,
            crc32,
            size_u32,
            lfh_offset: lfh_offset_u32,
        });
    }

    let cd_offset = out.len();
    let cd_offset_u32 = u32::try_from(cd_offset)
        .map_err(|_| LmnkPackageError::LimitExceeded("CD offset exceeds u32".to_string()))?;

    for rec in &records {
        let name_bytes = rec.name.as_bytes();
        let name_len_u16 = u16::try_from(name_bytes.len()).map_err(|_| {
            LmnkPackageError::LimitExceeded("CD entry name exceeds u16".to_string())
        })?;
        out.extend_from_slice(&PKZIP_CENTRAL_HEADER_SIG.to_le_bytes());
        out.extend_from_slice(&PKZIP_VERSION_MADE_BY.to_le_bytes());
        out.extend_from_slice(&PKZIP_VERSION_NEEDED.to_le_bytes());
        out.extend_from_slice(&rec.flags.to_le_bytes());
        out.extend_from_slice(&PKZIP_METHOD_STORE.to_le_bytes());
        out.extend_from_slice(&PKZIP_CANONICAL_DOS_TIME.to_le_bytes());
        out.extend_from_slice(&PKZIP_CANONICAL_DOS_DATE.to_le_bytes());
        out.extend_from_slice(&rec.crc32.to_le_bytes());
        out.extend_from_slice(&rec.size_u32.to_le_bytes());
        out.extend_from_slice(&rec.size_u32.to_le_bytes());
        out.extend_from_slice(&name_len_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&rec.lfh_offset.to_le_bytes());
        out.extend_from_slice(name_bytes);
    }

    let cd_size = out.len() - cd_offset;
    let cd_size_u32 = u32::try_from(cd_size)
        .map_err(|_| LmnkPackageError::LimitExceeded("CD size exceeds u32".to_string()))?;
    let count_u16 = u16::try_from(records.len())
        .map_err(|_| LmnkPackageError::LimitExceeded("entry count exceeds u16".to_string()))?;

    // End of Central Directory (22 bytes, comment length = 0)
    out.extend_from_slice(&PKZIP_EOCD_SIG.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&count_u16.to_le_bytes());
    out.extend_from_slice(&count_u16.to_le_bytes());
    out.extend_from_slice(&cd_size_u32.to_le_bytes());
    out.extend_from_slice(&cd_offset_u32.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());

    if out.len() > LMNKP_MAX_PACKAGE_BYTES {
        return Err(LmnkPackageError::LimitExceeded(format!(
            "built package length {} exceeds {LMNKP_MAX_PACKAGE_BYTES}",
            out.len()
        )));
    }

    Ok(out)
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, LmnkPackageError> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| LmnkPackageError::MalformedArchive("u16 offset overflow".into()))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| LmnkPackageError::MalformedArchive("unexpected EOF reading u16".into()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, LmnkPackageError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| LmnkPackageError::MalformedArchive("u32 offset overflow".into()))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| LmnkPackageError::MalformedArchive("unexpected EOF reading u32".into()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

const NON_ALIGNED_METADATA_ENTRIES: &[&str] = &[
    "manifest.json",
    "source.lmnk",
    "integrity.sha256",
    "integrity.blake3",
    "signature.ed25519",
];

fn expected_minimal_64b_extra_len(lfh_name_end: usize) -> usize {
    let rem = lfh_name_end & 63;
    if rem == 0 {
        0
    } else {
        let needed = 64 - rem;
        if needed < 4 { needed + 64 } else { needed }
    }
}

/// Validates a Local File Header extra buffer strictly against the LiminiKa canonical alignment
/// format:
/// - Empty (`0 B`) is always allowed.
/// - Non-empty extra data is forbidden on metadata entries (`manifest.json`, `source.lmnk`,
///   `integrity.*`, `signature.ed25519`), and on alignable entries must be a single zero-padded
///   `LMNKP_ALIGN_EXTRA_HEADER_ID` (`0x4C4D`) record of the exact minimal length required to place
///   the payload at a 64-byte offset (eliminating all unauthenticated framing covert channels).
fn validate_lfh_extra_tlv(
    entry_name: &str,
    lfh_name_end: usize,
    extra: &[u8],
) -> Result<(), LmnkPackageError> {
    if extra.is_empty() {
        return Ok(());
    }
    if NON_ALIGNED_METADATA_ENTRIES
        .iter()
        .any(|m| entry_name.eq_ignore_ascii_case(m))
    {
        return Err(LmnkPackageError::MalformedArchive(format!(
            "alignment extra header is forbidden on metadata entry '{entry_name}'"
        )));
    }
    let header_id = read_u16_le(extra, 0)?;
    let data_size = usize::from(read_u16_le(extra, 2)?);
    if header_id == PKZIP_ZIP64_EXTRA_ID {
        return Err(LmnkPackageError::UnsupportedFeature(
            "ZIP64 extra header is not supported".to_string(),
        ));
    }
    if header_id != LMNKP_ALIGN_EXTRA_HEADER_ID {
        return Err(LmnkPackageError::UnsupportedFeature(format!(
            "unsupported LFH extra header ID 0x{header_id:04X} \
             (only 0x{LMNKP_ALIGN_EXTRA_HEADER_ID:04X} allowed)"
        )));
    }
    if data_size > 63 {
        return Err(LmnkPackageError::MalformedArchive(format!(
            "alignment extra record length {data_size} exceeds 63-byte 64B-pad ceiling"
        )));
    }
    let expected_len = 4 + data_size;
    if extra.len() != expected_len {
        return Err(LmnkPackageError::MalformedArchive(
            "unexpected trailing or multiple extra TLV records in LFH".to_string(),
        ));
    }
    let minimal_len = expected_minimal_64b_extra_len(lfh_name_end);
    if extra.len() != minimal_len {
        return Err(LmnkPackageError::MalformedArchive(format!(
            "non-canonical alignment extra length {} for '{entry_name}' (expected {minimal_len})",
            extra.len()
        )));
    }
    if extra[4..expected_len].iter().any(|&b| b != 0) {
        return Err(LmnkPackageError::MalformedArchive(
            "non-zero padding byte inside LFH alignment extra record".to_string(),
        ));
    }
    Ok(())
}

/// Parses and fail-closed validates an owned PKZIP Store-only `.lmnkp` byte buffer.
pub(crate) fn parse_and_validate_zip_bytes(
    bytes: &[u8],
) -> Result<Vec<LmnkPackageEntry>, LmnkPackageError> {
    if bytes.len() > LMNKP_MAX_PACKAGE_BYTES {
        return Err(LmnkPackageError::LimitExceeded(format!(
            "package length {} exceeds {LMNKP_MAX_PACKAGE_BYTES}",
            bytes.len()
        )));
    }
    if bytes.len() < PKZIP_EOCD_FIXED_BYTES {
        return Err(LmnkPackageError::MalformedArchive(
            "archive shorter than 22-byte EOCD".to_string(),
        ));
    }

    // Strict zero-comment EOCD pinned at exact end of archive (blocks trailing polyglot bytes).
    let eocd_off = bytes.len() - PKZIP_EOCD_FIXED_BYTES;
    if read_u32_le(bytes, eocd_off)? != PKZIP_EOCD_SIG {
        return Err(LmnkPackageError::MalformedArchive(
            "missing EOCD signature at archive end (trailing polyglot bytes or ZIP comment denied)"
                .to_string(),
        ));
    }
    let disk_num = read_u16_le(bytes, eocd_off + 4)?;
    let cd_disk = read_u16_le(bytes, eocd_off + 6)?;
    let disk_entries = read_u16_le(bytes, eocd_off + 8)?;
    let total_entries = read_u16_le(bytes, eocd_off + 10)?;
    let cd_size = read_u32_le(bytes, eocd_off + 12)?;
    let cd_offset = read_u32_le(bytes, eocd_off + 16)?;
    let comment_len = read_u16_le(bytes, eocd_off + 20)?;

    if disk_num != 0 || cd_disk != 0 || disk_entries != total_entries {
        return Err(LmnkPackageError::UnsupportedFeature(
            "multi-disk ZIP archives are not supported".to_string(),
        ));
    }
    if comment_len != 0 {
        return Err(LmnkPackageError::UnsupportedFeature(
            "non-zero EOCD comment is rejected".to_string(),
        ));
    }
    if total_entries == u16::MAX || cd_size == u32::MAX || cd_offset == u32::MAX {
        return Err(LmnkPackageError::UnsupportedFeature(
            "ZIP64 sentinel values are not supported".to_string(),
        ));
    }
    let entry_count = usize::from(total_entries);
    if entry_count > LMNKP_MAX_ENTRIES {
        return Err(LmnkPackageError::LimitExceeded(format!(
            "archive entry count {entry_count} exceeds {LMNKP_MAX_ENTRIES}"
        )));
    }

    let cd_start = cd_offset as usize;
    let cd_len = cd_size as usize;
    let cd_end = cd_start
        .checked_add(cd_len)
        .ok_or_else(|| LmnkPackageError::SpanViolation("CD span overflow".into()))?;
    if cd_end != eocd_off {
        return Err(LmnkPackageError::SpanViolation(format!(
            "CD end ({cd_end}) does not meet EOCD start ({eocd_off})"
        )));
    }

    let mut pos = cd_start;
    let mut seen_names: Vec<String> = Vec::with_capacity(entry_count);
    let mut expected_lfh_cursor = 0usize;
    let mut entries = Vec::with_capacity(entry_count);

    for _ in 0..entry_count {
        if pos + PKZIP_CD_FIXED_BYTES > cd_end {
            return Err(LmnkPackageError::MalformedArchive(
                "truncated Central Directory Header".to_string(),
            ));
        }
        if read_u32_le(bytes, pos)? != PKZIP_CENTRAL_HEADER_SIG {
            return Err(LmnkPackageError::MalformedArchive(
                "invalid Central Directory Header signature".to_string(),
            ));
        }
        let cd_version_made_by = read_u16_le(bytes, pos + 4)?;
        let cd_version_needed = read_u16_le(bytes, pos + 6)?;
        let cd_flags = read_u16_le(bytes, pos + 8)?;
        let cd_method = read_u16_le(bytes, pos + 10)?;
        let cd_mod_time = read_u16_le(bytes, pos + 12)?;
        let cd_mod_date = read_u16_le(bytes, pos + 14)?;
        let cd_crc32 = read_u32_le(bytes, pos + 16)?;
        let cd_comp_size = read_u32_le(bytes, pos + 20)?;
        let cd_uncomp_size = read_u32_le(bytes, pos + 24)?;
        let cd_name_len = usize::from(read_u16_le(bytes, pos + 28)?);
        let cd_extra_len = usize::from(read_u16_le(bytes, pos + 30)?);
        let cd_comment_len = usize::from(read_u16_le(bytes, pos + 32)?);
        let cd_disk_start = read_u16_le(bytes, pos + 34)?;
        let cd_internal_attr = read_u16_le(bytes, pos + 36)?;
        let cd_external_attr = read_u32_le(bytes, pos + 38)?;
        let lfh_offset = read_u32_le(bytes, pos + 42)? as usize;

        if cd_disk_start != 0 || cd_comment_len != 0 || cd_extra_len != 0 {
            return Err(LmnkPackageError::UnsupportedFeature(
                "multi-disk, per-entry comments, or Central Directory extra records are rejected"
                    .to_string(),
            ));
        }
        if cd_version_made_by != PKZIP_VERSION_MADE_BY
            || cd_version_needed != PKZIP_VERSION_NEEDED
            || cd_internal_attr != 0
            || cd_external_attr != 0
        {
            return Err(LmnkPackageError::UnsupportedFeature(
                "non-canonical PKZIP version_made_by, version_needed, or file attributes are \
                 rejected"
                    .to_string(),
            ));
        }
        if cd_mod_time != PKZIP_CANONICAL_DOS_TIME || cd_mod_date != PKZIP_CANONICAL_DOS_DATE {
            return Err(LmnkPackageError::UnsupportedFeature(
                "non-canonical PKZIP modification timestamp is rejected \
                 (fixed 1980-01-01 00:00:00 required)"
                    .to_string(),
            ));
        }
        if cd_method != PKZIP_METHOD_STORE {
            return Err(LmnkPackageError::UnsupportedFeature(format!(
                "compression method {cd_method} rejected (Store-only 0 required)"
            )));
        }
        if cd_flags != PKZIP_FLAG_UTF8 {
            return Err(LmnkPackageError::UnsupportedFeature(format!(
                "non-canonical ZIP flags 0x{cd_flags:04x} \
                 (exact UTF-8 flag 0x{PKZIP_FLAG_UTF8:04x} required)"
            )));
        }
        if cd_comp_size != cd_uncomp_size {
            return Err(LmnkPackageError::HeaderMismatch(
                "Store entry compressed size != uncompressed size".to_string(),
            ));
        }
        if cd_comp_size == u32::MAX || lfh_offset == (u32::MAX as usize) {
            return Err(LmnkPackageError::UnsupportedFeature(
                "ZIP64 size/offset sentinel rejected".to_string(),
            ));
        }

        let name_start = pos + PKZIP_CD_FIXED_BYTES;
        let name_end = name_start + cd_name_len;
        let extra_end = name_end + cd_extra_len;
        let rec_end = extra_end + cd_comment_len;
        if rec_end > cd_end {
            return Err(LmnkPackageError::MalformedArchive(
                "CD variable section overruns Central Directory".to_string(),
            ));
        }
        let cd_name_bytes = bytes
            .get(name_start..name_end)
            .ok_or_else(|| LmnkPackageError::MalformedArchive("CD name out of bounds".into()))?;
        let name = std::str::from_utf8(cd_name_bytes)
            .map_err(|_| LmnkPackageError::InvalidEntryName("non-UTF-8 entry name".to_string()))?
            .to_string();
        validate_package_entry_name(&name)?;
        if let Some(prev) = seen_names.last()
            && prev.as_bytes() >= name.as_bytes()
        {
            return Err(LmnkPackageError::MalformedArchive(format!(
                "non-canonical ZIP entry ordering: '{prev}' precedes '{name}'"
            )));
        }
        for prev in &seen_names {
            check_relative_path_pair_collision(prev, &name)?;
        }
        seen_names.push(name.clone());

        if lfh_offset != expected_lfh_cursor {
            return Err(LmnkPackageError::SpanViolation(format!(
                "non-canonical entry order or gap for '{name}': expected LFH offset \
                 {expected_lfh_cursor}, found {lfh_offset}"
            )));
        }
        // Cross-check Local File Header against Central Directory Header.
        let lfh_hdr_end = lfh_offset
            .checked_add(PKZIP_LFH_FIXED_BYTES)
            .ok_or_else(|| LmnkPackageError::SpanViolation("LFH offset overflow".into()))?;
        if lfh_hdr_end > cd_start {
            return Err(LmnkPackageError::SpanViolation(format!(
                "LFH for '{name}' extends into Central Directory"
            )));
        }
        if read_u32_le(bytes, lfh_offset)? != PKZIP_LOCAL_HEADER_SIG {
            return Err(LmnkPackageError::MalformedArchive(format!(
                "invalid Local File Header signature for '{name}'"
            )));
        }
        let lfh_version_needed = read_u16_le(bytes, lfh_offset + 4)?;
        let lfh_flags = read_u16_le(bytes, lfh_offset + 6)?;
        let lfh_method = read_u16_le(bytes, lfh_offset + 8)?;
        let lfh_mod_time = read_u16_le(bytes, lfh_offset + 10)?;
        let lfh_mod_date = read_u16_le(bytes, lfh_offset + 12)?;
        let lfh_crc32 = read_u32_le(bytes, lfh_offset + 14)?;
        let lfh_comp_size = read_u32_le(bytes, lfh_offset + 18)?;
        let lfh_uncomp_size = read_u32_le(bytes, lfh_offset + 22)?;
        let lfh_name_len = usize::from(read_u16_le(bytes, lfh_offset + 26)?);
        let lfh_extra_len = usize::from(read_u16_le(bytes, lfh_offset + 28)?);

        if (lfh_flags & !PKZIP_FLAG_UTF8) != 0 {
            return Err(LmnkPackageError::UnsupportedFeature(format!(
                "unsupported LFH general purpose flags 0x{lfh_flags:04x} for '{name}'"
            )));
        }
        if lfh_version_needed != cd_version_needed
            || lfh_flags != cd_flags
            || lfh_method != cd_method
            || lfh_mod_time != cd_mod_time
            || lfh_mod_date != cd_mod_date
            || lfh_crc32 != cd_crc32
            || lfh_comp_size != cd_comp_size
            || lfh_uncomp_size != cd_uncomp_size
            || lfh_name_len != cd_name_len
        {
            return Err(LmnkPackageError::HeaderMismatch(format!(
                "LFH and CD headers disagree for '{name}'"
            )));
        }

        let lfh_name_end = lfh_hdr_end + lfh_name_len;
        let data_offset = lfh_name_end + lfh_extra_len;
        let data_len = cd_uncomp_size as usize;
        let data_end = data_offset
            .checked_add(data_len)
            .ok_or_else(|| LmnkPackageError::SpanViolation("payload span overflow".into()))?;
        if data_end > cd_start {
            return Err(LmnkPackageError::SpanViolation(format!(
                "payload for '{name}' extends past Central Directory start"
            )));
        }
        let lfh_name_bytes = bytes
            .get(lfh_hdr_end..lfh_name_end)
            .ok_or_else(|| LmnkPackageError::MalformedArchive("LFH name out of bounds".into()))?;
        if lfh_name_bytes != cd_name_bytes {
            return Err(LmnkPackageError::HeaderMismatch(format!(
                "LFH and CD entry names disagree for '{name}'"
            )));
        }
        let lfh_extra = bytes
            .get(lfh_name_end..data_offset)
            .ok_or_else(|| LmnkPackageError::MalformedArchive("LFH extra out of bounds".into()))?;
        validate_lfh_extra_tlv(&name, lfh_name_end, lfh_extra)?;

        let payload = bytes
            .get(data_offset..data_end)
            .ok_or_else(|| LmnkPackageError::SpanViolation(format!("'{name}' payload OOB")))?;
        let actual_crc = compute_crc32_ieee(payload);
        if actual_crc != cd_crc32 {
            return Err(LmnkPackageError::ChecksumMismatch {
                name,
                expected: cd_crc32,
                actual: actual_crc,
            });
        }

        // Three-stage validation check on every entry during load.
        validate_portable_package_entry(&name, payload)?;

        expected_lfh_cursor = data_end;
        entries.push(LmnkPackageEntry {
            name,
            data_offset,
            data_len,
            crc32: cd_crc32,
        });
        pos = rec_end;
    }

    if pos != cd_end {
        return Err(LmnkPackageError::SpanViolation(
            "Central Directory contained unparsed trailing bytes".to_string(),
        ));
    }

    // Prove exact contiguous non-overlapping coverage of `[0..cd_start)`.
    if expected_lfh_cursor != cd_start {
        return Err(LmnkPackageError::SpanViolation(format!(
            "interstitial gap before Central Directory: data ended at {expected_lfh_cursor}, CD \
             starts at {cd_start}"
        )));
    }

    Ok(entries)
}
