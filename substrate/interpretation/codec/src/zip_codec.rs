// name: substrate/interpretation/codec/src/zip_codec.rs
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
use crate::path_policy::{PathGuardError, PathSyntaxReason, check_relative_path_pair_collision};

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
                return Err(LmnkPackageError::InvalidEntryName(
                    PathGuardError::DisallowedPathSyntax(PathSyntaxReason::CaseFoldingCollision),
                ));
            }
            check_relative_path_pair_collision(&prev.name, &entry.name)?;
        }
    }

    let mut out = Vec::new();
    let mut records = Vec::with_capacity(ordered.len());

    for entry in ordered {
        let lfh_offset = out.len();
        let lfh_offset_u32 =
            u32::try_from(lfh_offset).map_err(|_| LmnkPackageError::LimitExceeded)?;
        let name_bytes = entry.name.as_bytes();
        let name_len_u16 =
            u16::try_from(name_bytes.len()).map_err(|_| LmnkPackageError::LimitExceeded)?;
        let size_u32 =
            u32::try_from(entry.payload.len()).map_err(|_| LmnkPackageError::LimitExceeded)?;
        let crc32 = compute_crc32_ieee(&entry.payload);
        let flags = PKZIP_FLAG_UTF8;

        let lfh_base_end = lfh_offset
            .checked_add(PKZIP_LFH_FIXED_BYTES)
            .and_then(|v| v.checked_add(name_bytes.len()))
            .ok_or(LmnkPackageError::LimitExceeded)?;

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

        let extra_len_u16 =
            u16::try_from(extra_total).map_err(|_| LmnkPackageError::AlignmentViolation)?;

        let projected_end = lfh_base_end
            .checked_add(extra_total)
            .and_then(|v| v.checked_add(entry.payload.len()))
            .ok_or(LmnkPackageError::LimitExceeded)?;
        if projected_end > LMNKP_MAX_PACKAGE_BYTES {
            return Err(LmnkPackageError::LimitExceeded);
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
            let data_size = extra_total
                .checked_sub(4)
                .ok_or(LmnkPackageError::AlignmentViolation)?;
            let data_size_u16 =
                u16::try_from(data_size).map_err(|_| LmnkPackageError::AlignmentViolation)?;
            out.extend_from_slice(&LMNKP_ALIGN_EXTRA_HEADER_ID.to_le_bytes());
            out.extend_from_slice(&data_size_u16.to_le_bytes());
            out.resize(out.len() + data_size, 0);
        }

        let data_offset = out.len();
        if entry.align_64 && (data_offset & 63) != 0 {
            return Err(LmnkPackageError::AlignmentViolation);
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
    let cd_offset_u32 = u32::try_from(cd_offset).map_err(|_| LmnkPackageError::LimitExceeded)?;

    for rec in &records {
        let name_bytes = rec.name.as_bytes();
        let name_len_u16 =
            u16::try_from(name_bytes.len()).map_err(|_| LmnkPackageError::LimitExceeded)?;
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
    let cd_size_u32 = u32::try_from(cd_size).map_err(|_| LmnkPackageError::LimitExceeded)?;
    let count_u16 = u16::try_from(records.len()).map_err(|_| LmnkPackageError::LimitExceeded)?;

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
        return Err(LmnkPackageError::LimitExceeded);
    }

    Ok(out)
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, LmnkPackageError> {
    let end = offset
        .checked_add(2)
        .ok_or(LmnkPackageError::MalformedArchive)?;
    let slice = bytes
        .get(offset..end)
        .ok_or(LmnkPackageError::MalformedArchive)?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, LmnkPackageError> {
    let end = offset
        .checked_add(4)
        .ok_or(LmnkPackageError::MalformedArchive)?;
    let slice = bytes
        .get(offset..end)
        .ok_or(LmnkPackageError::MalformedArchive)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

const NON_ALIGNED_METADATA_ENTRIES: &[&str] =
    &["source.lmnk", "integrity.lmnkhash", "signature.lmnksig"];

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
/// - Non-empty extra data is forbidden on metadata entries (`source.lmnk`, `integrity.lmnkhash`,
///   `signature.lmnksig`), and on alignable entries must be a single zero-padded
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
        return Err(LmnkPackageError::MalformedArchive);
    }
    let header_id = read_u16_le(extra, 0)?;
    let data_size = usize::from(read_u16_le(extra, 2)?);
    if header_id == PKZIP_ZIP64_EXTRA_ID || header_id != LMNKP_ALIGN_EXTRA_HEADER_ID {
        return Err(LmnkPackageError::UnsupportedFeature);
    }
    if data_size > 63 {
        return Err(LmnkPackageError::MalformedArchive);
    }
    let expected_len = 4 + data_size;
    if extra.len() != expected_len {
        return Err(LmnkPackageError::MalformedArchive);
    }
    let minimal_len = expected_minimal_64b_extra_len(lfh_name_end);
    if extra.len() != minimal_len {
        return Err(LmnkPackageError::MalformedArchive);
    }
    if extra[4..expected_len].iter().any(|&b| b != 0) {
        return Err(LmnkPackageError::MalformedArchive);
    }
    Ok(())
}

/// Parses and fail-closed validates an owned PKZIP Store-only `.lmnkp` byte buffer.
pub(crate) fn parse_and_validate_zip_bytes(
    bytes: &[u8],
) -> Result<Vec<LmnkPackageEntry>, LmnkPackageError> {
    if bytes.len() > LMNKP_MAX_PACKAGE_BYTES {
        return Err(LmnkPackageError::LimitExceeded);
    }
    if bytes.len() < PKZIP_EOCD_FIXED_BYTES {
        return Err(LmnkPackageError::MalformedArchive);
    }

    // Strict zero-comment EOCD pinned at exact end of archive (blocks trailing polyglot bytes).
    let eocd_off = bytes.len() - PKZIP_EOCD_FIXED_BYTES;
    if read_u32_le(bytes, eocd_off)? != PKZIP_EOCD_SIG {
        return Err(LmnkPackageError::MalformedArchive);
    }
    let disk_num = read_u16_le(bytes, eocd_off + 4)?;
    let cd_disk = read_u16_le(bytes, eocd_off + 6)?;
    let disk_entries = read_u16_le(bytes, eocd_off + 8)?;
    let total_entries = read_u16_le(bytes, eocd_off + 10)?;
    let cd_size = read_u32_le(bytes, eocd_off + 12)?;
    let cd_offset = read_u32_le(bytes, eocd_off + 16)?;
    let comment_len = read_u16_le(bytes, eocd_off + 20)?;

    if disk_num != 0 || cd_disk != 0 || disk_entries != total_entries {
        return Err(LmnkPackageError::UnsupportedFeature);
    }
    if comment_len != 0 {
        return Err(LmnkPackageError::UnsupportedFeature);
    }
    if total_entries == u16::MAX || cd_size == u32::MAX || cd_offset == u32::MAX {
        return Err(LmnkPackageError::UnsupportedFeature);
    }
    let entry_count = usize::from(total_entries);
    if entry_count > LMNKP_MAX_ENTRIES {
        return Err(LmnkPackageError::LimitExceeded);
    }

    let cd_start = cd_offset as usize;
    let cd_len = cd_size as usize;
    let cd_end = cd_start
        .checked_add(cd_len)
        .ok_or(LmnkPackageError::SpanViolation)?;
    if cd_end != eocd_off {
        return Err(LmnkPackageError::SpanViolation);
    }

    let mut pos = cd_start;
    let mut seen_names: Vec<String> = Vec::with_capacity(entry_count);
    let mut expected_lfh_cursor = 0usize;
    let mut entries = Vec::with_capacity(entry_count);

    for _ in 0..entry_count {
        if pos + PKZIP_CD_FIXED_BYTES > cd_end {
            return Err(LmnkPackageError::MalformedArchive);
        }
        if read_u32_le(bytes, pos)? != PKZIP_CENTRAL_HEADER_SIG {
            return Err(LmnkPackageError::MalformedArchive);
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
            return Err(LmnkPackageError::UnsupportedFeature);
        }
        if cd_version_made_by != PKZIP_VERSION_MADE_BY
            || cd_version_needed != PKZIP_VERSION_NEEDED
            || cd_internal_attr != 0
            || cd_external_attr != 0
        {
            return Err(LmnkPackageError::UnsupportedFeature);
        }
        if cd_mod_time != PKZIP_CANONICAL_DOS_TIME || cd_mod_date != PKZIP_CANONICAL_DOS_DATE {
            return Err(LmnkPackageError::UnsupportedFeature);
        }
        if cd_method != PKZIP_METHOD_STORE {
            return Err(LmnkPackageError::UnsupportedFeature);
        }
        if cd_flags != PKZIP_FLAG_UTF8 {
            return Err(LmnkPackageError::UnsupportedFeature);
        }
        if cd_comp_size != cd_uncomp_size {
            return Err(LmnkPackageError::HeaderMismatch);
        }
        if cd_comp_size == u32::MAX || lfh_offset == (u32::MAX as usize) {
            return Err(LmnkPackageError::UnsupportedFeature);
        }

        let name_start = pos + PKZIP_CD_FIXED_BYTES;
        let name_end = name_start + cd_name_len;
        let extra_end = name_end + cd_extra_len;
        let rec_end = extra_end + cd_comment_len;
        if rec_end > cd_end {
            return Err(LmnkPackageError::MalformedArchive);
        }
        let cd_name_bytes = bytes
            .get(name_start..name_end)
            .ok_or(LmnkPackageError::MalformedArchive)?;
        let name = std::str::from_utf8(cd_name_bytes)
            .map_err(|_| LmnkPackageError::InvalidEntryName(PathGuardError::InvalidUtf8))?
            .to_string();
        validate_package_entry_name(&name)?;
        if let Some(prev) = seen_names.last()
            && prev.as_bytes() >= name.as_bytes()
        {
            return Err(LmnkPackageError::MalformedArchive);
        }
        for prev in &seen_names {
            check_relative_path_pair_collision(prev, &name)?;
        }
        seen_names.push(name.clone());

        if lfh_offset != expected_lfh_cursor {
            return Err(LmnkPackageError::SpanViolation);
        }
        let lfh_hdr_end = lfh_offset
            .checked_add(PKZIP_LFH_FIXED_BYTES)
            .ok_or(LmnkPackageError::SpanViolation)?;
        if lfh_hdr_end > cd_start {
            return Err(LmnkPackageError::SpanViolation);
        }
        if read_u32_le(bytes, lfh_offset)? != PKZIP_LOCAL_HEADER_SIG {
            return Err(LmnkPackageError::MalformedArchive);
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
            return Err(LmnkPackageError::UnsupportedFeature);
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
            return Err(LmnkPackageError::HeaderMismatch);
        }

        let lfh_name_end = lfh_hdr_end + lfh_name_len;
        let data_offset = lfh_name_end + lfh_extra_len;
        let data_len = cd_uncomp_size as usize;
        let data_end = data_offset
            .checked_add(data_len)
            .ok_or(LmnkPackageError::SpanViolation)?;
        if data_end > cd_start {
            return Err(LmnkPackageError::SpanViolation);
        }
        let lfh_name_bytes = bytes
            .get(lfh_hdr_end..lfh_name_end)
            .ok_or(LmnkPackageError::MalformedArchive)?;
        if lfh_name_bytes != cd_name_bytes {
            return Err(LmnkPackageError::HeaderMismatch);
        }
        let lfh_extra = bytes
            .get(lfh_name_end..data_offset)
            .ok_or(LmnkPackageError::MalformedArchive)?;
        validate_lfh_extra_tlv(&name, lfh_name_end, lfh_extra)?;

        let payload = bytes
            .get(data_offset..data_end)
            .ok_or(LmnkPackageError::SpanViolation)?;
        let actual_crc = compute_crc32_ieee(payload);
        if actual_crc != cd_crc32 {
            return Err(LmnkPackageError::ChecksumMismatch {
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
        return Err(LmnkPackageError::SpanViolation);
    }

    // Prove exact contiguous non-overlapping coverage of `[0..cd_start)`.
    if expected_lfh_cursor != cd_start {
        return Err(LmnkPackageError::SpanViolation);
    }

    Ok(entries)
}
