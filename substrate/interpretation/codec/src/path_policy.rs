// name: substrate/interpretation/codec/src/path_policy.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! OS-independent pure-string path policy for untrusted archive entry names and relative storage
//! locators (Archive-Relative Path Policy, `0` external deps, `0` `std::fs`, WASM-compatible).
//!
//! Rejects drive letters, backslashes, leading or trailing separators, `.`/`..`, empty segments,
//! control characters, Windows forbidden characters (`< > : " | ? *`), trailing dots/spaces, and
//! Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM0..=9`, `LPT0..=9`, plus
//! superscript digit variants).
//!
//! Local filesystem OS path guard and symlink confinement live in `liminika-platform-fs::path_guard`.

use std::collections::BTreeMap;
use std::fmt;

/// Hard maximum UTF-8 byte length for archive and confined relative paths (`256`).
pub const MAX_ARCHIVE_PATH_BYTES: usize = 256;

/// Structured syntax failure reason reported inside [`PathGuardError::DisallowedPathSyntax`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PathSyntaxReason {
    /// Segment is empty, `.`, or `..`.
    EmptyOrTraversalSegment,
    /// Relative path starts or ends with `/` or `\`.
    LeadingOrTrailingSeparator,
    /// Archive or relative path contains a Windows backslash `\`.
    BackslashInArchivePath,
    /// Two spaces in one graph declared duplicate or ASCII case-colliding `state_rel` paths.
    DuplicateStateLocator,
    /// Two relative paths collide under ASCII case-folding on an entry or intermediate directory.
    CaseFoldingCollision,
    /// Relative path collides with an existing file or parent directory prefix.
    FileDirectoryCollision,
    /// Local path starts with a mixed separator prefix (`\/` or `/\`).
    MixedLeadingSeparator,
    /// Local path uses a Win32 device (`\\.\`), UNC, or non-disk verbatim (`\\?\`) prefix.
    DisallowedNamespacePrefix,
    /// Local path uses a drive-relative form without a root separator (e.g., `C:rel`).
    DriveRelativePath,
    /// Confined root directory contains a parent traversal (`..`) component.
    ParentTraversalInRoot,
    /// Filesystem metadata inspection failed while checking symlink/reparse status.
    MetadataInspectionFailed,
    /// Logical `.lmnkl` locator used a reserved physical slot suffix (`.a.lmnkl` / `.b.lmnkl`)
    /// or lacked a valid `.lmnkl` state extension and non-empty stem.
    ReservedSlotSuffix,
}

impl fmt::Display for PathSyntaxReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::EmptyOrTraversalSegment => "empty or traversal path segment",
            Self::LeadingOrTrailingSeparator => "leading or trailing path separator",
            Self::BackslashInArchivePath => "backslash in archive relative path",
            Self::DuplicateStateLocator => "duplicate or case-colliding state_rel locator",
            Self::CaseFoldingCollision => {
                "ASCII case-folding collision on entry or intermediate directory"
            }
            Self::FileDirectoryCollision => {
                "path collides with an existing file or parent directory prefix"
            }
            Self::MixedLeadingSeparator => "mixed leading separator prefix",
            Self::DisallowedNamespacePrefix => {
                "Win32 device, UNC, or non-disk verbatim namespace prefix"
            }
            Self::DriveRelativePath => "drive-relative path without root separator",
            Self::ParentTraversalInRoot => "parent traversal in confined root path",
            Self::MetadataInspectionFailed => "failed to inspect path component metadata",
            Self::ReservedSlotSuffix => {
                "logical state locator uses a reserved .a/.b slot suffix or invalid .lmnkl stem"
            }
        };
        f.write_str(msg)
    }
}

/// Structured rejection reasons emitted by path policy and filesystem path guard validators.
///
/// Strictly `Copy` and free of raw path/segment strings to prevent accidental host-path or secret
/// disclosure across security boundaries (`NoRawStringInSecurityError` / `Envelope Axiom EA-04`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PathGuardError {
    /// Path string or OS path is empty.
    EmptyPath,
    /// Relative path exceeds [`MAX_ARCHIVE_PATH_BYTES`].
    LengthExceeded {
        /// Observed byte length.
        len: usize,
        /// Configured byte ceiling.
        max: usize,
    },
    /// Local path contains non-UTF-8 OS segments.
    InvalidUtf8,
    /// Segment contains NUL, ASCII control (`0x00..=0x1F`, `0x7F`), or Unicode control/BiDi chars.
    DisallowedControlChar {
        /// Zero-based offending segment index (`0` for whole-path scan).
        segment_index: usize,
        /// Unicode scalar value of the rejected character.
        codepoint: u32,
    },
    /// Path violates structural syntax (leading/trailing separator, traversal, device prefix, etc.).
    DisallowedPathSyntax(PathSyntaxReason),
    /// Segment contains a cross-platform forbidden character (`:`, `<`, `>`, `"`, `|`, `?`, `*`, `\`).
    DisallowedCharacter {
        /// Zero-based offending segment index.
        segment_index: usize,
        /// Unicode scalar value of the rejected character.
        codepoint: u32,
    },
    /// Segment ends with a trailing dot `.` or ASCII space `' '` (Windows canonicalization hazard).
    TrailingDotOrSpace {
        /// Zero-based offending segment index.
        segment_index: usize,
    },
    /// Segment matches a Windows reserved device name (case-insensitive, stem before first `.`).
    ReservedDeviceName {
        /// Zero-based offending segment index.
        segment_index: usize,
    },
    /// Local output path does not terminate in a normal file name component.
    MissingFileName,
    /// An existing directory or file prefix along a confined path is a symbolic link or reparse point.
    SymlinkComponent {
        /// Zero-based component depth (`0` = root or target).
        depth: usize,
    },
}

impl fmt::Display for PathGuardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPath => f.write_str("path must not be empty"),
            Self::LengthExceeded { len, max } => {
                write!(f, "path length {len} exceeds maximum {max} bytes")
            }
            Self::InvalidUtf8 => f.write_str("path contains invalid UTF-8 segment"),
            Self::DisallowedControlChar {
                segment_index,
                codepoint,
            } => write!(
                f,
                "path segment #{segment_index} contains disallowed control character U+{codepoint:04X}"
            ),
            Self::DisallowedPathSyntax(reason) => write!(f, "disallowed path syntax: {reason}"),
            Self::DisallowedCharacter {
                segment_index,
                codepoint,
            } => write!(
                f,
                "path segment #{segment_index} contains disallowed character U+{codepoint:04X}"
            ),
            Self::TrailingDotOrSpace { segment_index } => write!(
                f,
                "path segment #{segment_index} ends with a disallowed trailing dot or space"
            ),
            Self::ReservedDeviceName { segment_index } => write!(
                f,
                "path segment #{segment_index} uses a Windows reserved device name"
            ),
            Self::MissingFileName => {
                f.write_str("output path must terminate in a valid file name component")
            }
            Self::SymlinkComponent { depth } => {
                write!(
                    f,
                    "confined path traverses a symbolic link or reparse point at depth {depth}"
                )
            }
        }
    }
}

impl std::error::Error for PathGuardError {}

/// Returns `true` when `segment` collides with a Windows reserved DOS/Win32 device name.
///
/// Evaluated case-insensitively on the stem preceding the first `.` (after trimming trailing
/// ASCII spaces), covering `CON`, `PRN`, `AUX`, `NUL`, `CLOCK$`, `CONIN$`, `CONOUT$`,
/// `COM0..=COM9`, `LPT0..=LPT9`, and superscript digit variants (`¹`, `²`, `³`).
#[must_use]
pub fn is_windows_reserved_device_name(segment: &str) -> bool {
    let raw_stem = segment.split('.').next().unwrap_or("");
    let stem = raw_stem.trim_end_matches(' ');
    if stem.is_empty() {
        return false;
    }
    if stem.eq_ignore_ascii_case("CON")
        || stem.eq_ignore_ascii_case("PRN")
        || stem.eq_ignore_ascii_case("AUX")
        || stem.eq_ignore_ascii_case("NUL")
        || stem.eq_ignore_ascii_case("CLOCK$")
        || stem.eq_ignore_ascii_case("CONIN$")
        || stem.eq_ignore_ascii_case("CONOUT$")
    {
        return true;
    }
    if let Some(prefix) = stem.get(..3)
        && (prefix.eq_ignore_ascii_case("COM") || prefix.eq_ignore_ascii_case("LPT"))
        && let Some(rest) = stem.get(3..)
        && matches!(
            rest,
            "0" | "1"
                | "2"
                | "3"
                | "4"
                | "5"
                | "6"
                | "7"
                | "8"
                | "9"
                | "\u{00B9}"
                | "\u{00B2}"
                | "\u{00B3}"
        )
    {
        return true;
    }
    false
}

fn is_disallowed_control_or_invisible(ch: char) -> bool {
    let cp = ch as u32;
    cp < 0x20
        || cp == 0x7F
        || ch.is_control()
        || matches!(
            ch,
            '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
                | '\u{200B}'..='\u{200F}'
                | '\u{061C}'
                | '\u{FEFF}'
        )
}

/// Validates a single OS-independent path segment (rejects empty, `.`, `..`, control/BiDi/zero-width
/// chars, cross-platform forbidden characters, trailing dots/spaces, and Windows reserved device
/// names).
///
/// # Errors
/// Returns [`PathGuardError`] when `segment` violates cross-platform safety rules.
pub fn validate_path_segment(segment: &str) -> Result<(), PathGuardError> {
    validate_path_segment_at(segment, 0)
}

/// Validates a single OS-independent path segment at `segment_index`.
fn validate_path_segment_at(segment: &str, segment_index: usize) -> Result<(), PathGuardError> {
    if segment.is_empty() || segment == "." || segment == ".." {
        return Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::EmptyOrTraversalSegment,
        ));
    }
    for ch in segment.chars() {
        let cp = ch as u32;
        if is_disallowed_control_or_invisible(ch) {
            return Err(PathGuardError::DisallowedControlChar {
                segment_index,
                codepoint: cp,
            });
        }
        if matches!(ch, ':' | '<' | '>' | '"' | '|' | '?' | '*' | '\\' | '/') {
            return Err(PathGuardError::DisallowedCharacter {
                segment_index,
                codepoint: cp,
            });
        }
    }
    if segment.ends_with('.') || segment.ends_with(' ') {
        return Err(PathGuardError::TrailingDotOrSpace { segment_index });
    }
    if is_windows_reserved_device_name(segment) {
        return Err(PathGuardError::ReservedDeviceName { segment_index });
    }
    Ok(())
}

/// Validates a single Archive-Relative Path Policy segment at `segment_index`.
///
/// In addition to [`validate_path_segment_at`], enforces strict printable ASCII (`0x20..=0x7E`)
/// on relative archive and confined storage segments to eliminate cross-OS Unicode NFD/NFC
/// normalization collisions (e.g., macOS APFS vs Linux/Windows) without restricting non-ASCII
/// host OS root directories.
fn validate_archive_segment_at(segment: &str, segment_index: usize) -> Result<(), PathGuardError> {
    validate_path_segment_at(segment, segment_index)?;
    for ch in segment.chars() {
        let cp = ch as u32;
        if !ch.is_ascii() || !(0x20..=0x7E).contains(&cp) {
            return Err(PathGuardError::DisallowedCharacter {
                segment_index,
                codepoint: cp,
            });
        }
    }
    Ok(())
}

/// Deterministic `O(D log N)` cross-OS relative-path collision index (`0 unsafe`, `0 std::fs`,
/// `0` external deps, WASM-compatible).
///
/// Tracks exact original paths by ASCII-lowercased key (`files`) alongside reference-counted
/// intermediate directory prefixes with their canonical exact casing (`dirs`), rejecting exact
/// duplicates (in [`Self::insert_unique`]), ASCII case-folding collisions on leaf or intermediate
/// directory segments, and bidirectional file-vs-directory prefix collisions independent of
/// insertion order.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PathCollisionIndex {
    /// Maps ASCII-lowercased full relative path -> exact original relative path.
    files: BTreeMap<String, String>,
    /// Maps ASCII-lowercased ancestor directory prefix -> `(exact_dir_prefix, ref_count)`.
    dirs: BTreeMap<String, (String, usize)>,
}

impl PathCollisionIndex {
    /// Creates an empty [`PathCollisionIndex`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            files: BTreeMap::new(),
            dirs: BTreeMap::new(),
        }
    }

    fn check_with_folded(
        &self,
        path: &str,
        folded: &str,
        allow_exact_duplicate: bool,
    ) -> Result<bool, PathGuardError> {
        for (slash_idx, _) in path.match_indices('/') {
            let anc_exact = &path[..slash_idx];
            let anc_folded = &folded[..slash_idx];
            if let Some(existing_file) = self.files.get(anc_folded) {
                if existing_file.as_str() != anc_exact {
                    return Err(PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::CaseFoldingCollision,
                    ));
                }
                return Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::FileDirectoryCollision,
                ));
            }
            if let Some((existing_dir, _)) = self.dirs.get(anc_folded)
                && existing_dir.as_str() != anc_exact
            {
                return Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::CaseFoldingCollision,
                ));
            }
        }

        if let Some((existing_dir, _)) = self.dirs.get(folded) {
            if existing_dir.as_str() != path {
                return Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::CaseFoldingCollision,
                ));
            }
            return Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::FileDirectoryCollision,
            ));
        }

        if let Some(existing_file) = self.files.get(folded) {
            if existing_file.as_str() != path {
                return Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::CaseFoldingCollision,
                ));
            }
            if !allow_exact_duplicate {
                return Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::CaseFoldingCollision,
                ));
            }
            return Ok(true);
        }

        Ok(false)
    }

    fn record_new_entry(&mut self, path: &str, folded: String) {
        for (slash_idx, _) in path.match_indices('/') {
            let anc_exact = &path[..slash_idx];
            let anc_folded = &folded[..slash_idx];
            if let Some((_, count)) = self.dirs.get_mut(anc_folded) {
                *count = count.saturating_add(1);
            } else {
                self.dirs
                    .insert(anc_folded.to_string(), (anc_exact.to_string(), 1));
            }
        }
        self.files.insert(folded, path.to_string());
    }

    /// Returns `true` if any live entry in this index matches `path` under ASCII case-folding.
    #[must_use]
    pub fn contains_folded(&self, path: &str) -> bool {
        self.files.contains_key(&path.to_ascii_lowercase())
    }

    /// Checks whether `path` can be read, overwritten, or deleted without colliding against any
    /// live entry in this index (exact-case match is allowed; different-case or file/dir prefix
    /// overlap fails closed).
    ///
    /// # Errors
    /// Returns [`PathGuardError::DisallowedPathSyntax`] with
    /// [`PathSyntaxReason::CaseFoldingCollision`] or [`PathSyntaxReason::FileDirectoryCollision`].
    pub fn check_allows_upsert(&self, path: &str) -> Result<(), PathGuardError> {
        let folded = path.to_ascii_lowercase();
        let _ = self.check_with_folded(path, &folded, true)?;
        Ok(())
    }

    /// Inserts `path` into a static unique path set (such as `.lmnkp` archives or blueprint
    /// `state_rel` maps), failing closed on exact duplicates, ASCII case-folding collisions, or
    /// file-vs-directory prefix overlaps.
    ///
    /// # Errors
    /// Returns [`PathGuardError::DisallowedPathSyntax`] with
    /// [`PathSyntaxReason::CaseFoldingCollision`] or [`PathSyntaxReason::FileDirectoryCollision`].
    pub fn insert_unique(&mut self, path: &str) -> Result<(), PathGuardError> {
        let folded = path.to_ascii_lowercase();
        let _ = self.check_with_folded(path, &folded, false)?;
        self.record_new_entry(path, folded);
        Ok(())
    }

    /// Inserts or idempotently refreshes an exact-case `path` in a dynamic store (such as
    /// [`crate::ports::MemorySlotStore`]) without double-counting intermediate directory
    /// references, failing closed on any case-folding or file-vs-directory collision.
    ///
    /// # Errors
    /// Returns [`PathGuardError::DisallowedPathSyntax`] with
    /// [`PathSyntaxReason::CaseFoldingCollision`] or [`PathSyntaxReason::FileDirectoryCollision`].
    pub fn upsert(&mut self, path: &str) -> Result<(), PathGuardError> {
        let folded = path.to_ascii_lowercase();
        let already_exact = self.check_with_folded(path, &folded, true)?;
        if !already_exact {
            self.record_new_entry(path, folded);
        }
        Ok(())
    }

    /// Removes an exact-case `path` from the index and decrements its ancestor directory reference
    /// counts, freeing ancestor prefixes whose reference count reaches zero.
    ///
    /// Returns `true` if the exact path was present and removed.
    pub fn remove(&mut self, path: &str) -> bool {
        let folded = path.to_ascii_lowercase();
        let Some(existing) = self.files.get(&folded) else {
            return false;
        };
        if existing.as_str() != path {
            return false;
        }
        self.files.remove(&folded);
        for (slash_idx, _) in path.match_indices('/') {
            let anc_folded = &folded[..slash_idx];
            let should_remove = if let Some((_, count)) = self.dirs.get_mut(anc_folded) {
                *count = count.saturating_sub(1);
                *count == 0
            } else {
                false
            };
            if should_remove {
                self.dirs.remove(anc_folded);
            }
        }
        true
    }
}

/// Pairwise cross-OS path collision reference used to verify [`PathCollisionIndex`] parity.
#[cfg(test)]
fn check_relative_path_pair_collision(
    existing: &str,
    candidate: &str,
) -> Result<(), PathGuardError> {
    let mut e_iter = existing.split('/');
    let mut c_iter = candidate.split('/');
    loop {
        match (e_iter.next(), c_iter.next()) {
            (Some(e_seg), Some(c_seg)) => {
                if !e_seg.eq_ignore_ascii_case(c_seg) {
                    return Ok(());
                }
                if e_seg != c_seg {
                    return Err(PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::CaseFoldingCollision,
                    ));
                }
            }
            (None, None) => return Ok(()),
            (Some(_), None) | (None, Some(_)) => {
                return Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::FileDirectoryCollision,
                ));
            }
        }
    }
}

/// **Archive-Relative Path Policy**: Validates a strict printable-ASCII POSIX relative path used inside `.lmnkp`
/// archives and `.lmnk` resource or confined state locator declarations.
///
/// # Errors
/// Returns [`PathGuardError`] on any rejected path or segment (including non-ASCII Unicode
/// sequences that can collide under macOS APFS NFD/NFC normalization).
pub fn validate_archive_relative_path(path: &str) -> Result<(), PathGuardError> {
    if path.is_empty() {
        return Err(PathGuardError::EmptyPath);
    }
    if path.len() > MAX_ARCHIVE_PATH_BYTES {
        return Err(PathGuardError::LengthExceeded {
            len: path.len(),
            max: MAX_ARCHIVE_PATH_BYTES,
        });
    }
    for ch in path.chars() {
        let cp = ch as u32;
        if is_disallowed_control_or_invisible(ch) {
            return Err(PathGuardError::DisallowedControlChar {
                segment_index: 0,
                codepoint: cp,
            });
        }
    }
    if path.starts_with('/')
        || path.starts_with('\\')
        || path.ends_with('/')
        || path.ends_with('\\')
    {
        return Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::LeadingOrTrailingSeparator,
        ));
    }
    if path.contains('\\') {
        return Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::BackslashInArchivePath,
        ));
    }
    for (segment_index, segment) in path.split('/').enumerate() {
        validate_archive_segment_at(segment, segment_index)?;
    }
    Ok(())
}

/// Validated archive/confined relative storage key (`0 std::fs`, WASM-compatible).
///
/// Guarantees at construction time that the underlying key satisfies
/// [`validate_archive_relative_path`]: non-empty, `<= MAX_ARCHIVE_PATH_BYTES` (`256`), strict
/// printable ASCII (`0x20..=0x7E`), zero backslashes, no leading or trailing separators, no
/// empty/`.`/`..` segments, no control/BiDi/forbidden characters, no trailing dot/space, and no
/// Windows reserved device names.
///
/// Direct struct construction is rejected fail-closed (`E0451`):
///
/// ```compile_fail,E0451
/// use liminika_codec::ValidatedRelKey;
///
/// let _ = ValidatedRelKey { raw: "../escape".to_string() };
/// ```
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValidatedRelKey {
    raw: String,
}

impl ValidatedRelKey {
    /// Parses and validates a relative storage key against [`validate_archive_relative_path`].
    ///
    /// # Errors
    /// Returns [`PathGuardError`] on any syntax, traversal, separator, control, or length hazard.
    pub fn parse(raw: &str) -> Result<Self, PathGuardError> {
        validate_archive_relative_path(raw)?;
        Ok(Self {
            raw: raw.to_string(),
        })
    }

    /// Constructs a [`ValidatedRelKey`] from a crate-internal canonical key (e.g., hex-formatted
    /// content-addressed retained keys) guaranteed by construction to satisfy
    /// [`validate_archive_relative_path`].
    #[inline]
    pub(crate) fn from_known_valid(raw: String) -> Self {
        debug_assert!(validate_archive_relative_path(&raw).is_ok());
        Self { raw }
    }

    /// Materializes a component-normalized relative [`std::path::PathBuf`] using host OS path
    /// separators so platform storage adapters never pass raw `/` strings directly to OS tools.
    #[must_use]
    pub fn to_os_rel_path(&self) -> std::path::PathBuf {
        let mut out = std::path::PathBuf::with_capacity(self.raw.len());
        for seg in self.segments() {
            out.push(seg);
        }
        out
    }

    /// Scrubs the underlying key buffer in place across full capacity (`EA-04` helper).
    pub(crate) fn zero_scrub(&mut self) {
        crate::state_store::scrub_string_capacity(&mut self.raw);
    }

    /// Returns the canonical normalized `/`-separated ASCII relative key slice.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.raw
    }

    /// Consumes the validated key and returns its underlying canonical `String`.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> String {
        self.raw
    }

    /// Iterates over the validated path segments (each guaranteed non-empty and OS-safe so OS
    /// storage adapters can push segments onto `PathBuf` with native separators).
    #[inline]
    pub fn segments(&self) -> core::str::Split<'_, char> {
        self.raw.split('/')
    }

    /// Splits the key into `(parent_dir, file_name)`, where `parent_dir` is `""` for root-level
    /// keys and `file_name` is the final validated segment.
    #[inline]
    #[must_use]
    pub fn parent_and_file_name(&self) -> (&str, &str) {
        match self.raw.rsplit_once('/') {
            Some((dir, name)) => (dir, name),
            None => ("", &self.raw),
        }
    }
}

impl AsRef<str> for ValidatedRelKey {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Debug for ValidatedRelKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ValidatedRelKey({:?})", self.raw)
    }
}

impl fmt::Display for ValidatedRelKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.raw)
    }
}

impl core::str::FromStr for ValidatedRelKey {
    type Err = PathGuardError;

    #[inline]
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::parse(value)
    }
}

impl TryFrom<String> for ValidatedRelKey {
    type Error = PathGuardError;

    #[inline]
    fn try_from(value: String) -> Result<Self, Self::Error> {
        validate_archive_relative_path(&value)?;
        Ok(Self { raw: value })
    }
}

/// Validates a logical `.lmnkl` state locator before deriving physical `<stem>.a.lmnkl` and
/// `<stem>.b.lmnkl` slot paths.
///
/// Rejects any path failing [`validate_archive_relative_path`], any path not ending with
/// `.lmnkl` (ASCII case-insensitive), empty stems, stems ending with `.` or `' '`, reserved
/// physical slot suffixes (`.a.lmnkl` / `.b.lmnkl`, ASCII case-insensitive), and paths whose
/// derived physical slot length (`path.len() + 2`) exceeds [`MAX_ARCHIVE_PATH_BYTES`] (`256`).
///
/// # Errors
/// Returns [`PathGuardError`] when the logical state locator violates any slot derivation rule.
pub fn validate_logical_state_locator(path: &str) -> Result<(), PathGuardError> {
    validate_archive_relative_path(path)?;
    if path.len() + 2 > MAX_ARCHIVE_PATH_BYTES {
        return Err(PathGuardError::LengthExceeded {
            len: path.len() + 2,
            max: MAX_ARCHIVE_PATH_BYTES,
        });
    }
    let dot_ext_len = 1 + crate::EXT_LOCAL_STATE.len();
    let Some(ext_start) = path.len().checked_sub(dot_ext_len) else {
        return Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::ReservedSlotSuffix,
        ));
    };
    let (stem, ext) = path.split_at(ext_start);
    let matches_local_ext = ext
        .strip_prefix('.')
        .is_some_and(|suffix| suffix.eq_ignore_ascii_case(crate::EXT_LOCAL_STATE));
    if !matches_local_ext || stem.is_empty() || stem.ends_with('/') {
        return Err(PathGuardError::DisallowedPathSyntax(
            PathSyntaxReason::ReservedSlotSuffix,
        ));
    }
    if stem.ends_with('.') || stem.ends_with(' ') {
        return Err(PathGuardError::TrailingDotOrSpace {
            segment_index: path.bytes().filter(|&b| b == b'/').count(),
        });
    }
    if stem.len() >= 2 {
        let tail = &stem[stem.len() - 2..];
        if tail.eq_ignore_ascii_case(".a") || tail.eq_ignore_ascii_case(".b") {
            return Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::ReservedSlotSuffix,
            ));
        }
    }
    Ok(())
}

/// Derives the canonical physical A/B slot relative paths (`<stem>.a.lmnkl`, `<stem>.b.lmnkl`)
/// from a validated logical `.lmnkl` state locator.
///
/// # Errors
/// Returns [`PathGuardError`] if `logical_rel` fails [`validate_logical_state_locator`] or either
/// derived physical path fails [`validate_archive_relative_path`].
pub fn derive_physical_slot_paths(logical_rel: &str) -> Result<(String, String), PathGuardError> {
    validate_logical_state_locator(logical_rel)?;
    let dot_ext_len = 1 + crate::EXT_LOCAL_STATE.len();
    let stem = &logical_rel[..logical_rel.len() - dot_ext_len];
    let ext = crate::EXT_LOCAL_STATE;
    let slot_a = format!("{stem}.a.{ext}");
    let slot_b = format!("{stem}.b.{ext}");
    validate_archive_relative_path(&slot_a)?;
    validate_archive_relative_path(&slot_b)?;
    Ok((slot_a, slot_b))
}

/// Returns the canonical hidden sibling temp-file prefix (`".<target_file_name>.tmp."`) shared
/// across `platform/fs` atomic writes and `RawSlotStore::sweep_orphan_temps`.
#[must_use]
pub fn slot_temp_file_prefix(target_file_name: &str) -> String {
    format!(".{target_file_name}.tmp.")
}

/// Returns `true` strictly when `candidate_name` is an orphan sibling temporary file belonging to
/// `target_file_name` (either `".<target_file_name>.tmp.<non-empty>"` or exact legacy
/// `"<target_file_name>.tmp"`).
///
/// The mandatory `.tmp.` / `.tmp` delimiter after the exact target name prevents collateral
/// deletion of sibling spaces sharing a common prefix (e.g., `alpha` vs `alpha_2` or
/// `alpha_backup`).
#[must_use]
pub fn is_orphan_temp_for_target(candidate_name: &str, target_file_name: &str) -> bool {
    if target_file_name.is_empty() {
        return false;
    }
    if candidate_name.strip_prefix(target_file_name) == Some(".tmp") {
        return true;
    }
    let prefix = slot_temp_file_prefix(target_file_name);
    candidate_name
        .strip_prefix(&prefix)
        .is_some_and(|rest| !rest.is_empty())
}

/// Scans `text` for host absolute path or UNC fragments (`0 std::fs`, WASM-compatible).
#[must_use]
pub fn find_host_path_fragment(text: &str) -> Option<&'static str> {
    const LITERAL_LOWER_FRAGMENTS: &[&str] = &[
        "/users/",
        "/home/",
        "/etc/",
        "/var/",
        "/tmp/",
        "/root/",
        "/opt/",
        "/usr/",
        "/bin/",
        "/sbin/",
        "/proc/",
        "/mnt/",
        "/dev/",
        "/sys/",
        "/applications/",
        "/volumes/",
        "/library/",
        "/private/",
        "/workspace/",
        "~/",
        "\\\\?\\",
        "\\\\.\\",
        "//?/",
        "//./",
        "file://",
        "\\windows\\",
        "\\users\\",
        "\\program files",
        "\\programdata\\",
        "c:\\users\\",
        "c:/users/",
    ];
    let lower = text.to_ascii_lowercase();
    for &frag in LITERAL_LOWER_FRAGMENTS {
        if lower.contains(frag) {
            return Some(frag);
        }
    }
    let bytes = lower.as_bytes();
    for idx in 0..bytes.len().saturating_sub(2) {
        let drive = bytes[idx];
        let colon = bytes[idx + 1];
        let sep = bytes[idx + 2];
        if drive.is_ascii_alphabetic() && colon == b':' && (sep == b'\\' || sep == b'/') {
            let preceded_by_ident =
                idx > 0 && (bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_');
            // Backslash drive specs (`C:\`, `build_D:\`) never appear in URLs or `.lmnk` syntax.
            if sep == b'\\' || !preceded_by_ident {
                return Some("<drive>:/");
            }
        }
        if (bytes[idx] == b'\\'
            && bytes[idx + 1] == b'\\'
            && (bytes[idx + 2].is_ascii_alphanumeric()
                || matches!(bytes[idx + 2], b'_' | b'-' | b'[')))
            || (bytes[idx] == b'/'
                && bytes[idx + 1] == b'/'
                && (bytes[idx + 2].is_ascii_alphanumeric() || bytes[idx + 2] == b'[')
                && (idx == 0 || bytes[idx - 1] != b':'))
        {
            return Some("<unc>://");
        }
        if bytes[idx] == b'~'
            && (idx == 0 || !(bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_'))
        {
            let mut end = idx + 1;
            let limit = bytes.len().min(idx + 1 + 32);
            while end < limit
                && (bytes[end].is_ascii_alphanumeric() || matches!(bytes[end], b'.' | b'_' | b'-'))
            {
                end += 1;
            }
            if end > idx + 1 && end < bytes.len() && bytes[end] == b'/' {
                return Some("~<user>/");
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archive_path_rejects_all_windows_reserved_device_names_and_variants() {
        let mut cases: Vec<String> = vec![
            "CON".to_string(),
            "con".to_string(),
            "CoN.lmnkc".to_string(),
            "PRN".to_string(),
            "prn.json".to_string(),
            "AUX".to_string(),
            "AUX.tar.gz".to_string(),
            "NUL".to_string(),
            "dir/nul.json".to_string(),
            "nested/sub/aux.lmnk".to_string(),
            "CONIN$".to_string(),
            "conout$.txt".to_string(),
            "CLOCK$".to_string(),
            "clock$.lmnkl".to_string(),
        ];
        for digit in 0..=9 {
            cases.push(format!("COM{digit}"));
            cases.push(format!("com{digit}.lmnkc"));
            cases.push(format!("dir/CoM{digit}.a.b"));
            cases.push(format!("LPT{digit}"));
            cases.push(format!("lpt{digit}.bin"));
            cases.push(format!("dir/LpT{digit}.json"));
        }
        for sup in ["\u{00B9}", "\u{00B2}", "\u{00B3}"] {
            cases.push(format!("COM{sup}"));
            cases.push(format!("com{sup}.lmnkc"));
            cases.push(format!("dir/LPT{sup}.json"));
            cases.push(format!("lpt{sup}"));
        }

        for bad in &cases {
            assert!(
                matches!(
                    validate_archive_relative_path(bad),
                    Err(PathGuardError::ReservedDeviceName { .. })
                ),
                "expected ReservedDeviceName rejection for '{bad}'"
            );
        }
    }

    #[test]
    fn archive_path_rejects_traversal_ads_trailing_dots_spaces_and_control_chars() {
        for bad in [
            "",
            "../evil.lmnkl",
            "dir/../evil.lmnkl",
            "./rel.lmnkl",
            "/abs.lmnkl",
            "\\winabs.lmnkl",
            "dir\\file.lmnkl",
            "trailing/",
            "a//b.lmnkl",
            "file.lmnkl:ads",
            "C:drive.lmnkl",
            "file.lmnkl.",
            "dir./file.lmnkl",
            "file.lmnkl ",
            "dir /file.lmnkl",
            "a\0b.lmnkl",
            "a\x07b.lmnkl",
            "a\x1Fb.lmnkl",
            "a\x7Fb.lmnkl",
            "bad<name>.lmnkl",
            "bad\"quote\".lmnkl",
            "bad|pipe.lmnkl",
            "bad?query.lmnkl",
            "bad*star.lmnkl",
            "bidi\u{202E}file.lmnkl",
            "bidi\u{2066}file.lmnkl",
            "zw\u{200B}file.lmnkl",
            "\u{FEFF}source.lmnk",
        ] {
            assert!(
                validate_archive_relative_path(bad).is_err(),
                "expected rejection for archive path '{bad:?}'"
            );
        }

        let too_long = "a".repeat(MAX_ARCHIVE_PATH_BYTES + 1);
        assert!(matches!(
            validate_archive_relative_path(&too_long),
            Err(PathGuardError::LengthExceeded { .. })
        ));
    }

    #[test]
    fn archive_paths_accept_canonical_entries() {
        for good in [
            "source.lmnk",
            "source.lmnk",
            "compiled.lmnkc",
            "state/space_0001.lmnkl",
            "integrity.lmnkhash",
            "signature.lmnksig",
            "assets/space_v1/profile.lmnk",
            "console.lmnkc",
            "nullify.json",
            "com10.lmnkc",
            "lpt10.json",
            "auxiliary/conduit.lmnkc",
        ] {
            assert_eq!(validate_archive_relative_path(good), Ok(()));
        }
    }

    #[test]
    fn archive_path_rejects_unicode_nfd_nfc_collisions_while_host_segment_allows_unicode() {
        // NFD (`e` + combining acute) and NFC (`é`) both fail closed in relative archive paths.
        for non_ascii in [
            "cafe\u{0301}.lmnkl",
            "caf\u{00E9}.lmnkl",
            "dir/caf\u{00E9}/slot.lmnkl",
            "spaces/\u{592A}\u{90CE}.lmnkl",
            "fullwidth/\u{FF21}.lmnkl",
        ] {
            let err = validate_archive_relative_path(non_ascii)
                .expect_err("non-ASCII relative path must be rejected fail-closed");
            assert!(
                matches!(err, PathGuardError::DisallowedCharacter { .. }),
                "expected DisallowedCharacter for {non_ascii:?}, got {err:?}"
            );
            // Privacy contract: error Display/Debug never leaks raw path or space names.
            let disp = err.to_string();
            let dbg = format!("{err:?}");
            assert!(!disp.contains("cafe") && !dbg.contains("cafe"));
            assert!(!disp.contains("spaces") && !dbg.contains("spaces"));
        }

        // Host OS directory segments (e.g., Windows non-ASCII user profile dirs) remain allowed.
        assert_eq!(validate_path_segment("Users"), Ok(()));
        assert_eq!(validate_path_segment("\u{592A}\u{90CE}_home"), Ok(()));
        assert_eq!(validate_path_segment("caf\u{00E9}_root"), Ok(()));
    }

    #[test]
    fn relative_path_pair_collision_catches_case_folding_and_file_dir_conflicts() {
        // Exact equal and disjoint paths succeed.
        assert_eq!(
            check_relative_path_pair_collision("spaces/Alpha.lmnkl", "spaces/Alpha.lmnkl"),
            Ok(())
        );
        assert_eq!(
            check_relative_path_pair_collision("spaces/Alpha.lmnkl", "spaces/Beta.lmnkl"),
            Ok(())
        );
        assert_eq!(
            check_relative_path_pair_collision("spaces/a.lmnkl", "other/a.lmnkl"),
            Ok(())
        );

        // Leaf case-folding collision fails closed.
        assert_eq!(
            check_relative_path_pair_collision("spaces/Alpha.lmnkl", "spaces/alpha.lmnkl"),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::CaseFoldingCollision
            ))
        );
        // Intermediate directory case-folding collision fails closed.
        assert_eq!(
            check_relative_path_pair_collision("Spaces/a.lmnkl", "spaces/b.lmnkl"),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::CaseFoldingCollision
            ))
        );
        // File-vs-directory prefix collision fails closed in both directions.
        assert_eq!(
            check_relative_path_pair_collision("spaces", "spaces/a.lmnkl"),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::FileDirectoryCollision
            ))
        );
        assert_eq!(
            check_relative_path_pair_collision("spaces/a.lmnkl", "spaces"),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::FileDirectoryCollision
            ))
        );
        // Mixed case file-vs-directory prefix also fails closed (CaseFoldingCollision).
        assert_eq!(
            check_relative_path_pair_collision("Spaces", "spaces/a.lmnkl"),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::CaseFoldingCollision
            ))
        );
    }

    #[test]
    fn logical_state_locator_rejects_reserved_ab_suffixes_and_length_overflow() {
        assert_eq!(
            derive_physical_slot_paths("local/root.lmnkl").unwrap(),
            (
                "local/root.a.lmnkl".to_string(),
                "local/root.b.lmnkl".to_string()
            )
        );
        assert_eq!(
            derive_physical_slot_paths("space.v1.lmnkl").unwrap(),
            (
                "space.v1.a.lmnkl".to_string(),
                "space.v1.b.lmnkl".to_string()
            )
        );

        for bad in [
            "local/root.a.lmnkl",
            "local/root.A.lmnkl",
            "local/root.b.lmnkl",
            "local/root.B.LMNKL",
            "local/root.a.LMNKL",
            ".lmnkl",
            "dir/.lmnkl",
            "local/root.bin",
            "local/root",
        ] {
            assert_eq!(
                validate_logical_state_locator(bad),
                Err(PathGuardError::DisallowedPathSyntax(
                    PathSyntaxReason::ReservedSlotSuffix
                )),
                "expected ReservedSlotSuffix for {bad}"
            );
        }
        assert!(matches!(
            validate_logical_state_locator("local/root..lmnkl"),
            Err(PathGuardError::TrailingDotOrSpace { .. })
        ));
        assert!(matches!(
            validate_logical_state_locator("local/root .lmnkl"),
            Err(PathGuardError::TrailingDotOrSpace { .. })
        ));

        // Exact boundary: 254-byte logical path -> 256-byte physical slot OK; 255 -> rejected.
        let max_stem = "s".repeat(MAX_ARCHIVE_PATH_BYTES - 8);
        let ok_logical = format!("{max_stem}.lmnkl");
        assert_eq!(ok_logical.len(), 254);
        assert!(derive_physical_slot_paths(&ok_logical).is_ok());
        let too_long_logical = format!("{max_stem}x.lmnkl");
        assert_eq!(too_long_logical.len(), 255);
        assert_eq!(
            validate_logical_state_locator(&too_long_logical),
            Err(PathGuardError::LengthExceeded {
                len: 257,
                max: MAX_ARCHIVE_PATH_BYTES,
            })
        );
    }

    #[test]
    fn path_collision_index_matches_pairwise_reference_in_all_orders_and_dynamic_mutations() {
        let corpus = [
            "a/b",
            "a/b/c",
            "a/B",
            "A/b",
            "a/B/c",
            "A/b/c",
            "Spaces/Alpha.lmnkl",
            "spaces/Alpha.lmnkl",
            "spaces/alpha.lmnkl",
            "Spaces/Beta.lmnkl",
            "spaces/Beta.lmnkl",
            "Spaces",
            "spaces",
            "deep/Mid/Leaf.bin",
            "deep/mid/Other.bin",
            "deep/Mid",
            "deep/Mid/Leaf.bin/extra",
            "disjoint/ok_1.lmnkl",
            "disjoint/ok_2.lmnkl",
        ];

        // 1. Exhaustive pairwise parity across every ordered (existing, candidate) pair for both
        //    static `insert_unique` and dynamic `check_allows_upsert` / `upsert`.
        for &existing in &corpus {
            for &candidate in &corpus {
                let ref_upsert = check_relative_path_pair_collision(existing, candidate);
                let ref_unique = if existing == candidate {
                    Err(PathGuardError::DisallowedPathSyntax(
                        PathSyntaxReason::CaseFoldingCollision,
                    ))
                } else {
                    ref_upsert
                };

                let mut static_idx = PathCollisionIndex::new();
                static_idx.insert_unique(existing).unwrap();
                assert_eq!(
                    static_idx.insert_unique(candidate),
                    ref_unique,
                    "insert_unique mismatch for existing={existing:?}, candidate={candidate:?}"
                );

                let mut dyn_idx = PathCollisionIndex::new();
                dyn_idx.upsert(existing).unwrap();
                assert_eq!(
                    dyn_idx.check_allows_upsert(candidate),
                    ref_upsert,
                    "check_allows_upsert mismatch for existing={existing:?}, candidate={candidate:?}"
                );
                assert_eq!(
                    dyn_idx.upsert(candidate),
                    ref_upsert,
                    "upsert mismatch for existing={existing:?}, candidate={candidate:?}"
                );
            }
        }

        // 2. Dynamic exact overwrite must not double-count `dirs`, and `remove` must release
        //    ancestor prefixes strictly when their reference count reaches zero.
        let mut idx = PathCollisionIndex::new();
        idx.upsert("Zones/Sub/Alpha.lmnkl").unwrap();
        idx.upsert("Zones/Sub/Alpha.lmnkl").unwrap(); // exact overwrite
        idx.upsert("Zones/Sub/Beta.lmnkl").unwrap();
        assert_eq!(
            idx.upsert("zones/Sub/Gamma.lmnkl"),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::CaseFoldingCollision
            ))
        );
        // Removing a non-exact-case path is a no-op.
        assert!(!idx.remove("zones/Sub/Alpha.lmnkl"));
        assert!(idx.remove("Zones/Sub/Alpha.lmnkl"));
        // `Beta` still holds `Zones/Sub`, so `zones/...` must still collide.
        assert_eq!(
            idx.upsert("zones/Sub/Gamma.lmnkl"),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::CaseFoldingCollision
            ))
        );
        // Removing `Beta` releases `Zones/Sub` and `Zones`, allowing re-insertion with new casing
        // or as a file.
        assert!(idx.remove("Zones/Sub/Beta.lmnkl"));
        assert!(!idx.remove("Zones/Sub/Beta.lmnkl"));
        idx.upsert("zones/sub/gamma.lmnkl").unwrap();
        assert!(idx.remove("zones/sub/gamma.lmnkl"));
        idx.upsert("zones").unwrap();
    }

    #[test]
    fn path_collision_index_scales_cleanly_to_4096_nested_paths() {
        let mut idx = PathCollisionIndex::new();
        for i in 0..4_096usize {
            let group = i / 64;
            let p = format!("spaces/g{group:02}/slot_{i:04}.a.lmnkl");
            idx.insert_unique(&p).expect("unique path must succeed");
        }
        // Collisions against the 4,096-entry index still fail closed in O(D log N).
        assert_eq!(
            idx.insert_unique("spaces/g00/SLOT_0000.a.lmnkl"),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::CaseFoldingCollision
            ))
        );
        assert_eq!(
            idx.insert_unique("spaces/G63/new_slot.a.lmnkl"),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::CaseFoldingCollision
            ))
        );
        assert_eq!(
            idx.insert_unique("spaces/g32"),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::FileDirectoryCollision
            ))
        );
        assert_eq!(
            idx.insert_unique("spaces/g63/slot_4095.a.lmnkl/child"),
            Err(PathGuardError::DisallowedPathSyntax(
                PathSyntaxReason::FileDirectoryCollision
            ))
        );
    }

    #[test]
    fn validated_rel_key_enforces_single_point_syntax_and_segments() {
        let key = ValidatedRelKey::parse("spaces/sub/slot.a.lmnkl").expect("valid rel key");
        assert_eq!(key.as_str(), "spaces/sub/slot.a.lmnkl");
        assert_eq!(key.as_ref(), "spaces/sub/slot.a.lmnkl");
        assert_eq!(format!("{key}"), "spaces/sub/slot.a.lmnkl");
        assert_eq!(
            format!("{key:?}"),
            "ValidatedRelKey(\"spaces/sub/slot.a.lmnkl\")"
        );
        let segs: Vec<&str> = key.segments().collect();
        assert_eq!(segs, vec!["spaces", "sub", "slot.a.lmnkl"]);
        assert_eq!(
            key.to_os_rel_path(),
            std::path::PathBuf::from("spaces")
                .join("sub")
                .join("slot.a.lmnkl")
        );
        assert_eq!(key.parent_and_file_name(), ("spaces/sub", "slot.a.lmnkl"));

        let root_key = ValidatedRelKey::try_from("root.lmnkb".to_string()).expect("root key");
        assert_eq!(root_key.parent_and_file_name(), ("", "root.lmnkb"));
        assert_eq!(root_key.clone().into_inner(), "root.lmnkb");
        assert_eq!("root.lmnkb".parse::<ValidatedRelKey>(), Ok(root_key));

        for bad in [
            "",
            "../escape.lmnkl",
            "/leading/slash",
            "trailing/slash/",
            r"win\backslash",
            "zones/CON.lmnkl",
            "zones/caf\u{00E9}.lmnkl",
            "zones/bad\0null",
        ] {
            assert!(
                ValidatedRelKey::parse(bad).is_err(),
                "expected ValidatedRelKey rejection for `{bad:?}`"
            );
        }
    }

    #[test]
    fn host_path_fragment_blocks_unix_unc_file_uri_tilde_and_preserves_portable_syntax() {
        for leak in [
            "/usr/local/bin/tool",
            "/bin/sh",
            "/sbin/init",
            "/proc/self/environ",
            "/mnt/c/secret",
            "/dev/null",
            "/sys/class/net",
            "/Applications/Tool.app",
            "/Volumes/Data/blob",
            "/Library/Caches/x",
            "/private/tmp/x",
            "/workspace/secret",
            "file://host/share/key",
            "file:///tmp/x",
            "//?/C:foo",
            "//./pipe/secret",
            "\\\\_server\\share",
            "\\\\-host\\share",
            "\\\\[fe80::1]\\share",
            "//[fe80::1]/share",
            "build_D:\\secret\\key",
            "\\Windows\\System32\\cmd.exe",
            "\\Users\\alice\\key",
            "~alice/repo",
            "~/secrets",
        ] {
            assert!(
                find_host_path_fragment(leak).is_some(),
                "expected host path detection for '{leak}'"
            );
        }

        for clean in [
            "MIT OR Apache-2.0",
            "liminika/producer-v1",
            "resources/weights_0.bin",
            "https://example.com/path/to/spec",
            "parents = a:p0 | b:2",
            "//--- section divider",
            "application/json",
            "/v1/health",
            "/v1/shadow/step",
            "foo~bar/baz",
        ] {
            assert_eq!(
                find_host_path_fragment(clean),
                None,
                "unexpected false positive for portable string '{clean}'"
            );
        }
    }
}
