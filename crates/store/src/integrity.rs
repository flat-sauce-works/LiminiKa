// name: crates/store/src/integrity.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Cryptographic integrity (`0xFF03` BLAKE3 default, `0xFF01` SHA-256 explicit compatibility) and
//! detached Ed25519 signature (`0xFF02`, `verify_strict`) built directly over `Lv.2` `liminika-core`
//! containers and `.lmnkp` archives using audited crates (`sha2`, `blake3`, `ed25519-dalek`,
//! `zeroize`, `getrandom`).
//!
//! Weak hash algorithms (MD5, SHA-1) are absent at the type level, and every Ed25519 signature
//! binds the [`HashAlgorithm`] discriminator to prevent cross-algorithm downgrade or swapping.

use std::fmt;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use liminika_core::{
    CONTAINER_HEADER_BYTES, ContainerError, ContainerHeader, ContainerView, SEC_OFF_FLAGS,
    SEC_OFF_LENGTH, SEC_OFF_OFFSET, SECTION_ENTRY_BYTES, SECTION_KIND_BLAKE3_DIGEST,
    SECTION_KIND_CONTENT_HASH, SECTION_KIND_SIGNATURE, SectionInput, encode_container,
    required_container_len,
};
use liminika_host::WallClockSec;
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, Zeroizing};

use crate::path_guard::{PathGuardError, reject_symlink_or_reparse_at, validate_local_output_path};

/// Exact byte length of a SHA-256 (`0xFF01`) or BLAKE3 (`0xFF03`) content digest (`32`).
pub const CONTENT_HASH_BYTES: usize = 32;

/// Exact byte length of an Ed25519 `Signature` (`0xFF02`) payload (`64`).
pub const SIGNATURE_BYTES: usize = 64;

/// Exact byte length of an Ed25519 verifying public key (`32`).
pub const PUBLIC_KEY_BYTES: usize = 32;

/// Exact byte length of an Ed25519 secret signing seed (`32`).
pub const SECRET_KEY_SEED_BYTES: usize = 32;

/// Canonical `.lmnkp` archive entry name for SHA-256 content hash (`32` raw bytes).
pub const ARCHIVE_ENTRY_SHA256: &str = "integrity.sha256";

/// Canonical `.lmnkp` archive entry name for BLAKE3 content hash (`32` raw bytes).
pub const ARCHIVE_ENTRY_BLAKE3: &str = "integrity.blake3";

/// Canonical `.lmnkp` archive entry name for detached Ed25519 signature (`64` raw bytes).
pub const ARCHIVE_ENTRY_SIGNATURE: &str = "signature.ed25519";

const CONTAINER_HASH_DOMAIN: &[u8] = b"LMNK-V07-CONTENT-HASH-V1\0";
const CONTAINER_SIG_DOMAIN: &[u8] = b"LMNK-V07-SIGNATURE-V2\0";
const ARCHIVE_HASH_DOMAIN: &[u8] = b"LMNKP-V07-CONTENT-HASH-V1\0";
const ARCHIVE_SIG_DOMAIN: &[u8] = b"LMNKP-V07-SIGNATURE-V2\0";
const MAX_KEY_FILE_BYTES: u64 = 1024;
const MAX_BOUND_SIG_MESSAGE_BYTES: usize = 64;

const _: () = {
    assert!(CONTAINER_SIG_DOMAIN.len() + 2 + CONTENT_HASH_BYTES <= MAX_BOUND_SIG_MESSAGE_BYTES);
    assert!(ARCHIVE_SIG_DOMAIN.len() + 2 + CONTENT_HASH_BYTES <= MAX_BOUND_SIG_MESSAGE_BYTES);
};

/// Audited two-choice cryptographic hash algorithm (zero weak legacy hashes at type level).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HashAlgorithm {
    /// Modern high-throughput default: BLAKE3 (`0xFF03` / `integrity.blake3`).
    #[default]
    Blake3,
    /// Explicit compatibility option: SHA-256 (`0xFF01` / `integrity.sha256`).
    Sha256,
}

impl HashAlgorithm {
    /// Returns the canonical `Lv.2` security section ID (`0xFF01` or `0xFF03`).
    #[inline(always)]
    #[must_use]
    pub const fn section_kind(self) -> u16 {
        match self {
            Self::Sha256 => SECTION_KIND_CONTENT_HASH,
            Self::Blake3 => SECTION_KIND_BLAKE3_DIGEST,
        }
    }

    /// Returns the canonical `.lmnkp` archive integrity entry name.
    #[inline(always)]
    #[must_use]
    pub const fn archive_entry_name(self) -> &'static str {
        match self {
            Self::Sha256 => ARCHIVE_ENTRY_SHA256,
            Self::Blake3 => ARCHIVE_ENTRY_BLAKE3,
        }
    }
}

impl fmt::Display for HashAlgorithm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sha256 => f.write_str("sha256"),
            Self::Blake3 => f.write_str("blake3"),
        }
    }
}

/// Cryptographic trust level established after verifying an artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityTrustLevel {
    /// Artifact carries neither a content hash nor a signature (permitted only by `AllowUnsigned`).
    Unsigned,
    /// Artifact carries a verified SHA-256 (`0xFF01`) or BLAKE3 (`0xFF03`) content hash.
    ContentHashVerified,
    /// Artifact carries both a verified content hash and a strictly verified Ed25519 signature
    /// bound to the exact [`HashAlgorithm`] and trusted [`VerifyingPublicKey`].
    SignatureVerified,
}

impl fmt::Display for IntegrityTrustLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsigned => f.write_str("Unsigned"),
            Self::ContentHashVerified => f.write_str("ContentHashVerified"),
            Self::SignatureVerified => f.write_str("SignatureVerified"),
        }
    }
}

/// Caller-enforced verification policy for Container v3 (`0x0000_0900`) `LMNK` binary containers
/// and `.lmnkp` packages.
///
/// Regardless of policy, any present but corrupted, mismatched, malformed, conflicting, or
/// standalone integrity payload fails closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityPolicy {
    /// Allows unsigned local artifacts while still failing closed on tampered integrity payloads.
    AllowUnsigned,
    /// Requires a valid SHA-256 or BLAKE3 content hash; rejects unsigned artifacts.
    RequireContentHash,
    /// Requires both a valid content hash and strict Ed25519 signature by the given key.
    RequireSignature(VerifyingPublicKey),
}

/// Verification summary emitted by [`verify_container_integrity`] and
/// [`verify_archive_entries_integrity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegrityReport {
    /// Established trust level.
    pub trust_level: IntegrityTrustLevel,
    /// Hash algorithm verified (defaults to [`HashAlgorithm::Blake3`] when unsigned).
    pub algorithm: HashAlgorithm,
    /// Recomputed canonical 32-byte content hash.
    pub computed_hash: [u8; CONTENT_HASH_BYTES],
    /// Embedded content hash if present.
    pub embedded_hash: Option<[u8; CONTENT_HASH_BYTES]>,
    /// Embedded `0xFF02` / `signature.ed25519` signature if present.
    pub embedded_signature: Option<[u8; SIGNATURE_BYTES]>,
}

/// Structured fail-closed error returned by cryptographic integrity operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntegrityError {
    /// Underlying `Lv.2` container framing or CRC32 error.
    Container(ContainerError),
    /// Path guard rejection during key file I/O.
    PathGuard(PathGuardError),
    /// I/O error reading key material.
    Io(String),
    /// OS entropy source error during key generation.
    Rng(String),
    /// Key bytes had an invalid length or failed Ed25519 curve validation.
    InvalidKey(String),
    /// Integrity payload had an unexpected byte length or conflicting dual hash sections.
    MalformedPayload(String),
    /// Signature appeared without a paired SHA-256 (`0xFF01`) or BLAKE3 (`0xFF03`) digest.
    SignatureWithoutContentHash,
    /// Embedded content hash disagreed with the recomputed canonical transcript hash.
    ContentHashMismatch,
    /// Strict Ed25519 signature verification failed (including cross-algorithm swap).
    SignatureVerificationFailed,
    /// Artifact did not meet the caller's minimum [`IntegrityPolicy`].
    PolicyRequirementUnmet(String),
}

impl fmt::Display for IntegrityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Container(e) => write!(f, "container error: {e:?}"),
            Self::PathGuard(e) => write!(f, "path guard error: {e}"),
            Self::Io(msg) => write!(f, "integrity I/O error: {msg}"),
            Self::Rng(msg) => write!(f, "CSPRNG error: {msg}"),
            Self::InvalidKey(msg) => write!(f, "invalid Ed25519 key: {msg}"),
            Self::MalformedPayload(msg) => write!(f, "malformed integrity payload: {msg}"),
            Self::SignatureWithoutContentHash => {
                f.write_str("signature 0xFF02 present without content hash (0xFF01 or 0xFF03)")
            }
            Self::ContentHashMismatch => f.write_str("cryptographic content hash mismatch"),
            Self::SignatureVerificationFailed => {
                f.write_str("Ed25519 verify_strict signature verification failed")
            }
            Self::PolicyRequirementUnmet(msg) => {
                write!(f, "integrity policy requirement unmet: {msg}")
            }
        }
    }
}

impl std::error::Error for IntegrityError {}

impl From<ContainerError> for IntegrityError {
    fn from(e: ContainerError) -> Self {
        Self::Container(e)
    }
}

impl From<PathGuardError> for IntegrityError {
    fn from(e: PathGuardError) -> Self {
        Self::PathGuard(e)
    }
}

/// Validated 32-byte Ed25519 verifying public key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VerifyingPublicKey([u8; PUBLIC_KEY_BYTES]);

impl VerifyingPublicKey {
    /// Validates and wraps a 32-byte Ed25519 verifying public key.
    ///
    /// # Errors
    /// Returns [`IntegrityError::InvalidKey`] if `bytes` is not a valid compressed Edwards point.
    pub fn from_bytes(bytes: [u8; PUBLIC_KEY_BYTES]) -> Result<Self, IntegrityError> {
        let _ = VerifyingKey::from_bytes(&bytes)
            .map_err(|e| IntegrityError::InvalidKey(format!("invalid public key: {e}")))?;
        Ok(Self(bytes))
    }

    /// Parses a public key from a raw 32-byte slice.
    ///
    /// # Errors
    /// Returns [`IntegrityError::InvalidKey`] if the slice length is not `32` or invalid.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, IntegrityError> {
        let arr: [u8; PUBLIC_KEY_BYTES] = bytes.try_into().map_err(|_| {
            IntegrityError::InvalidKey(format!(
                "expected {PUBLIC_KEY_BYTES} public key bytes, got {}",
                bytes.len()
            ))
        })?;
        Self::from_bytes(arr)
    }

    /// Loads a raw 32-byte verifying key from `path` with bounded reads (`MAX_KEY_FILE_BYTES`).
    ///
    /// # Errors
    /// Returns [`IntegrityError`] on path guard rejection, I/O error, or invalid key bytes.
    pub fn load_raw_file(path: &Path) -> Result<Self, IntegrityError> {
        validate_local_output_path(path)?;
        let file = File::open(path).map_err(|e| IntegrityError::Io(e.to_string()))?;
        let mut buf = Vec::new();
        file.take(MAX_KEY_FILE_BYTES + 1)
            .read_to_end(&mut buf)
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        if (buf.len() as u64) > MAX_KEY_FILE_BYTES {
            return Err(IntegrityError::InvalidKey(
                "public key file exceeds size ceiling".to_string(),
            ));
        }
        Self::from_slice(&buf)
    }

    /// Atomically writes this 32-byte verifying public key to `path` after validating `path`
    /// through `path_guard` and rejecting any existing symbolic link or Windows NTFS reparse point
    /// at `path`.
    ///
    /// # Errors
    /// Returns [`IntegrityError`] on path guard or symlink/reparse rejection, entropy error, or
    /// filesystem I/O failure.
    pub fn save_raw_file(&self, path: &Path) -> Result<(), IntegrityError> {
        validate_local_output_path(path)?;
        let label = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("verifying_key");
        reject_symlink_or_reparse_at(path, label)?;
        let parent_dir = parent_dir_for_save(path);
        if parent_dir != Path::new(".") {
            std::fs::create_dir_all(parent_dir).map_err(|e| IntegrityError::Io(e.to_string()))?;
            reject_symlink_or_reparse_at(parent_dir, "<parent>")?;
        }
        write_public_key_atomic(parent_dir, path, label, &self.0)
    }

    /// Returns the raw 32-byte public key.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; PUBLIC_KEY_BYTES] {
        &self.0
    }

    fn to_dalek(self) -> Result<VerifyingKey, IntegrityError> {
        VerifyingKey::from_bytes(&self.0)
            .map_err(|e| IntegrityError::InvalidKey(format!("invalid public key: {e}")))
    }
}

/// Zeroizing Ed25519 signing keypair backed by OS CSPRNG (`getrandom`).
pub struct SigningKeyPair {
    seed: Zeroizing<[u8; SECRET_KEY_SEED_BYTES]>,
    public: VerifyingPublicKey,
}

impl fmt::Debug for SigningKeyPair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SigningKeyPair {{ public: {:?}, seed: [REDACTED] }}",
            self.public
        )
    }
}

impl SigningKeyPair {
    /// Generates a fresh Ed25519 signing keypair from OS cryptographic randomness (`getrandom`).
    ///
    /// # Errors
    /// Returns [`IntegrityError::Rng`] if OS entropy fails.
    pub fn generate() -> Result<Self, IntegrityError> {
        let mut raw = [0u8; SECRET_KEY_SEED_BYTES];
        getrandom::fill(&mut raw).map_err(|e| IntegrityError::Rng(e.to_string()))?;
        let kp = Self::from_seed(raw);
        raw.zeroize();
        Ok(kp)
    }

    /// Constructs a [`SigningKeyPair`] deterministically from a 32-byte seed, scrubbing the local
    /// copy on drop via [`Zeroizing`].
    #[must_use]
    pub fn from_seed(seed: [u8; SECRET_KEY_SEED_BYTES]) -> Self {
        let signing = SigningKey::from_bytes(&seed);
        let pub_bytes = signing.verifying_key().to_bytes();
        Self {
            seed: Zeroizing::new(seed),
            public: VerifyingPublicKey(pub_bytes),
        }
    }

    /// Loads a raw 32-byte Ed25519 signing seed from `path` with bounded reads
    /// (`MAX_KEY_FILE_BYTES`), scrubbing the temporary read buffer via [`Zeroizing`].
    ///
    /// # Errors
    /// Returns [`IntegrityError`] on path guard rejection, I/O error, or invalid seed length.
    pub fn load_raw_file(path: &Path) -> Result<Self, IntegrityError> {
        validate_local_output_path(path)?;
        let file = File::open(path).map_err(|e| IntegrityError::Io(e.to_string()))?;
        let mut buf = Zeroizing::new(Vec::new());
        file.take(MAX_KEY_FILE_BYTES + 1)
            .read_to_end(&mut buf)
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        if (buf.len() as u64) > MAX_KEY_FILE_BYTES || buf.len() != SECRET_KEY_SEED_BYTES {
            return Err(IntegrityError::InvalidKey(format!(
                "expected {SECRET_KEY_SEED_BYTES} signing seed bytes, got {}",
                buf.len()
            )));
        }
        let mut arr = [0u8; SECRET_KEY_SEED_BYTES];
        arr.copy_from_slice(&buf);
        let kp = Self::from_seed(arr);
        arr.zeroize();
        Ok(kp)
    }

    /// Atomically writes the 32-byte raw signing seed to `path` after validating `path` through
    /// `path_guard` and rejecting any existing symbolic link or Windows NTFS reparse point at
    /// `path`.
    ///
    /// To prevent plaintext exposure before permission hardening, the seed is written into a
    /// newly created sibling temporary file in the same directory, hardened before rename,
    /// flushed via `sync_all()`, and atomically renamed onto `path`:
    /// - On Unix platforms, the temporary file is created with mode `0o600` and verified via
    ///   `set_permissions(0o600)`.
    /// - On Windows platforms, the temporary file is created empty, restricted via
    ///   `%SystemRoot%\System32\icacls.exe` to owner-only full control (`*<SID>:(F)` with
    ///   inheritance disabled using the SID from `%SystemRoot%\System32\whoami.exe`), opened with
    ///   exclusive `share_mode(0)` for writing, synced, and renamed onto `path`.
    ///
    /// # Errors
    /// Returns [`IntegrityError`] on path guard or symlink/reparse rejection, entropy error,
    /// platform ACL hardening failure, or filesystem I/O failure.
    pub fn save_raw_file(&self, path: &Path) -> Result<(), IntegrityError> {
        validate_local_output_path(path)?;
        let label = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("signing_key");
        reject_symlink_or_reparse_at(path, label)?;
        let parent_dir = parent_dir_for_save(path);
        if parent_dir != Path::new(".") {
            std::fs::create_dir_all(parent_dir).map_err(|e| IntegrityError::Io(e.to_string()))?;
            reject_symlink_or_reparse_at(parent_dir, "<parent>")?;
        }
        write_secret_seed_atomic(parent_dir, path, label, self.seed.as_slice())
    }

    /// Returns the paired [`VerifyingPublicKey`].
    #[must_use]
    pub const fn verifying_key(&self) -> VerifyingPublicKey {
        self.public
    }

    /// Signs a 32-byte container digest bound to `algo.section_kind()` (`0xFF01` or `0xFF03`).
    #[must_use]
    pub fn sign_container_digest(
        &self,
        algo: HashAlgorithm,
        content_hash: &[u8; CONTENT_HASH_BYTES],
    ) -> [u8; SIGNATURE_BYTES] {
        let signing = SigningKey::from_bytes(&self.seed);
        let msg = build_bound_sig_message(CONTAINER_SIG_DOMAIN, algo, content_hash);
        let sig: Signature = signing.sign(msg.as_bytes());
        sig.to_bytes()
    }

    /// Signs a 32-byte `.lmnkp` archive digest bound to `algo.section_kind()`.
    #[must_use]
    pub fn sign_archive_digest(
        &self,
        algo: HashAlgorithm,
        content_hash: &[u8; CONTENT_HASH_BYTES],
    ) -> [u8; SIGNATURE_BYTES] {
        let signing = SigningKey::from_bytes(&self.seed);
        let msg = build_bound_sig_message(ARCHIVE_SIG_DOMAIN, algo, content_hash);
        let sig: Signature = signing.sign(msg.as_bytes());
        sig.to_bytes()
    }
}

struct BoundSigMessage {
    buf: [u8; MAX_BOUND_SIG_MESSAGE_BYTES],
    len: usize,
}

impl BoundSigMessage {
    #[inline(always)]
    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

fn build_bound_sig_message(
    domain: &[u8],
    algo: HashAlgorithm,
    digest: &[u8; CONTENT_HASH_BYTES],
) -> BoundSigMessage {
    let total = domain.len() + 2 + CONTENT_HASH_BYTES;
    debug_assert!(total <= MAX_BOUND_SIG_MESSAGE_BYTES);
    let mut buf = [0u8; MAX_BOUND_SIG_MESSAGE_BYTES];
    buf[..domain.len()].copy_from_slice(domain);
    let algo_start = domain.len();
    buf[algo_start..algo_start + 2].copy_from_slice(&algo.section_kind().to_le_bytes());
    let digest_start = algo_start + 2;
    buf[digest_start..total].copy_from_slice(digest);
    BoundSigMessage { buf, len: total }
}

struct TempFileGuard {
    path: PathBuf,
    active: bool,
}

impl TempFileGuard {
    fn disarmed(path: PathBuf) -> Self {
        Self {
            path,
            active: false,
        }
    }

    fn arm(&mut self) {
        self.active = true;
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn parent_dir_for_save(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

fn next_temp_key_path(parent_dir: &Path, target: &Path) -> Result<PathBuf, IntegrityError> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut nonce = [0u8; 8];
    getrandom::fill(&mut nonce)
        .map_err(|e| IntegrityError::Rng(format!("getrandom failed: {e}")))?;
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let stem = target.file_name().and_then(|n| n.to_str()).unwrap_or("key");
    let file_name = format!(
        ".{stem}.tmp.{}.{}.{:016x}",
        std::process::id(),
        seq,
        u64::from_le_bytes(nonce),
    );
    Ok(parent_dir.join(file_name))
}

fn write_public_key_atomic(
    parent_dir: &Path,
    path: &Path,
    label: &str,
    public_bytes: &[u8],
) -> Result<(), IntegrityError> {
    let tmp_path = next_temp_key_path(parent_dir, path)?;
    let mut guard = TempFileGuard::disarmed(tmp_path.clone());
    {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        guard.arm();
        file.write_all(public_bytes)
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        file.sync_all()
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
    }
    reject_symlink_or_reparse_at(path, label)?;
    crate::state_io::rename_with_retry(&tmp_path, path)
        .map_err(|e| IntegrityError::Io(e.to_string()))?;
    guard.disarm();
    Ok(())
}

#[cfg(unix)]
fn write_secret_seed_atomic(
    parent_dir: &Path,
    path: &Path,
    label: &str,
    seed: &[u8],
) -> Result<(), IntegrityError> {
    use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};

    let tmp_path = next_temp_key_path(parent_dir, path)?;
    let mut guard = TempFileGuard::disarmed(tmp_path.clone());
    {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true).mode(0o600);
        let mut file = opts
            .open(&tmp_path)
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        guard.arm();
        file.set_permissions(std::fs::Permissions::from_mode(0o600))
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        file.write_all(seed)
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        file.sync_all()
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
    }
    reject_symlink_or_reparse_at(path, label)?;
    std::fs::rename(&tmp_path, path).map_err(|e| IntegrityError::Io(e.to_string()))?;
    guard.disarm();
    Ok(())
}

#[cfg(windows)]
fn resolve_system32_tool(tool_name: &str) -> Result<PathBuf, IntegrityError> {
    let sys_root = std::env::var_os("SystemRoot").ok_or_else(|| {
        IntegrityError::Io(
            "SystemRoot environment variable is unset; cannot apply owner-only ACL".to_string(),
        )
    })?;
    if sys_root.is_empty() {
        return Err(IntegrityError::Io(
            "SystemRoot environment variable is empty; cannot apply owner-only ACL".to_string(),
        ));
    }
    let exe = PathBuf::from(sys_root).join("System32").join(tool_name);
    if !exe.is_file() {
        return Err(IntegrityError::Io(format!(
            "required system utility '{}' not found",
            exe.display()
        )));
    }
    Ok(exe)
}

#[cfg(any(windows, test))]
fn parse_whoami_csv_sid(raw: &[u8]) -> Result<String, IntegrityError> {
    const MAX_SID_BYTES: usize = 184;

    let mut end = raw.len();
    while end > 0 && matches!(raw[end - 1], b' ' | b'\t' | b'\r' | b'\n') {
        end -= 1;
    }
    let trimmed = &raw[..end];
    if trimmed.is_empty() || trimmed[trimmed.len() - 1] != b'"' {
        return Err(IntegrityError::Io(
            "unexpected whoami CSV output format".to_string(),
        ));
    }
    if trimmed.contains(&b'\n') {
        return Err(IntegrityError::Io(
            "expected single-line whoami CSV output".to_string(),
        ));
    }
    let without_trailing_quote = &trimmed[..trimmed.len() - 1];
    let Some(open_quote) = without_trailing_quote.iter().rposition(|&b| b == b'"') else {
        return Err(IntegrityError::Io(
            "missing opening quote around SID in whoami CSV output".to_string(),
        ));
    };
    if open_quote < 3
        || without_trailing_quote[open_quote - 1] != b','
        || without_trailing_quote[open_quote - 2] != b'"'
        || without_trailing_quote[0] != b'"'
    {
        return Err(IntegrityError::Io(
            "malformed account/SID delimiter in whoami CSV output".to_string(),
        ));
    }

    let sid_bytes = &without_trailing_quote[open_quote + 1..];
    if sid_bytes.len() > MAX_SID_BYTES || !sid_bytes.starts_with(b"S-1-") {
        return Err(IntegrityError::Io(
            "invalid Windows owner SID prefix from whoami".to_string(),
        ));
    }
    let mut sub_count = 0usize;
    for part in sid_bytes[4..].split(|&b| b == b'-') {
        if part.is_empty() || !part.iter().all(u8::is_ascii_digit) {
            return Err(IntegrityError::Io(
                "invalid Windows owner SID sub-authority from whoami".to_string(),
            ));
        }
        sub_count += 1;
    }
    if sub_count < 2 {
        return Err(IntegrityError::Io(
            "truncated Windows owner SID from whoami".to_string(),
        ));
    }

    let sid = std::str::from_utf8(sid_bytes)
        .map_err(|_| IntegrityError::Io("non-ASCII Windows owner SID".to_string()))?;
    Ok(sid.to_string())
}

#[cfg(windows)]
fn current_windows_owner_sid(whoami_exe: &Path) -> Result<String, IntegrityError> {
    let output = std::process::Command::new(whoami_exe)
        .args(["/user", "/fo", "csv", "/nh"])
        .output()
        .map_err(|e| IntegrityError::Io(format!("failed to execute whoami.exe: {e}")))?;
    if !output.status.success() {
        return Err(IntegrityError::Io(format!(
            "whoami.exe exited with status {}",
            output.status
        )));
    }
    parse_whoami_csv_sid(&output.stdout)
}

#[cfg(windows)]
fn write_secret_seed_atomic(
    parent_dir: &Path,
    path: &Path,
    label: &str,
    seed: &[u8],
) -> Result<(), IntegrityError> {
    use std::os::windows::fs::{MetadataExt as _, OpenOptionsExt as _};

    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

    let whoami_exe = resolve_system32_tool("whoami.exe")?;
    let icacls_exe = resolve_system32_tool("icacls.exe")?;
    let owner_sid = current_windows_owner_sid(&whoami_exe)?;

    let tmp_path = next_temp_key_path(parent_dir, path)?;
    let mut guard = TempFileGuard::disarmed(tmp_path.clone());
    {
        let mut create_opts = std::fs::OpenOptions::new();
        create_opts.write(true).create_new(true);
        let _empty = create_opts
            .open(&tmp_path)
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        guard.arm();
    }

    reject_symlink_or_reparse_at(&tmp_path, label)?;
    let abs_tmp = if tmp_path.is_absolute() {
        tmp_path.clone()
    } else {
        std::env::current_dir()
            .map_err(|e| IntegrityError::Io(e.to_string()))?
            .join(&tmp_path)
    };
    let grant_arg = format!("*{owner_sid}:(F)");
    let acl_status = std::process::Command::new(&icacls_exe)
        .arg(&abs_tmp)
        .args(["/inheritance:r", "/grant:r", &grant_arg, "/L", "/Q"])
        .output()
        .map_err(|e| IntegrityError::Io(format!("failed to execute icacls.exe: {e}")))?
        .status;
    if !acl_status.success() {
        return Err(IntegrityError::Io(format!(
            "icacls.exe failed to apply owner-only ACL (status {acl_status})"
        )));
    }

    {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .share_mode(0)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(&tmp_path)
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        let meta = file
            .metadata()
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        if meta.file_type().is_symlink()
            || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
        {
            return Err(IntegrityError::PathGuard(PathGuardError::SymlinkComponent(
                label.to_string(),
            )));
        }
        file.set_len(0)
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        file.write_all(seed)
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        file.sync_all()
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
    }

    reject_symlink_or_reparse_at(path, label)?;
    crate::state_io::rename_with_retry(&tmp_path, path)
        .map_err(|e| IntegrityError::Io(e.to_string()))?;
    guard.disarm();
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn write_secret_seed_atomic(
    parent_dir: &Path,
    path: &Path,
    label: &str,
    seed: &[u8],
) -> Result<(), IntegrityError> {
    let tmp_path = next_temp_key_path(parent_dir, path)?;
    let mut guard = TempFileGuard::disarmed(tmp_path.clone());
    {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        guard.arm();
        file.write_all(seed)
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
        file.sync_all()
            .map_err(|e| IntegrityError::Io(e.to_string()))?;
    }
    reject_symlink_or_reparse_at(path, label)?;
    std::fs::rename(&tmp_path, path).map_err(|e| IntegrityError::Io(e.to_string()))?;
    guard.disarm();
    Ok(())
}

enum StreamHasher {
    Blake3(Box<blake3::Hasher>),
    Sha256(Sha256),
}

impl StreamHasher {
    fn new(algo: HashAlgorithm) -> Self {
        match algo {
            HashAlgorithm::Blake3 => Self::Blake3(Box::new(blake3::Hasher::new())),
            HashAlgorithm::Sha256 => Self::Sha256(Sha256::new()),
        }
    }

    fn update(&mut self, data: &[u8]) {
        match self {
            Self::Blake3(hasher) => {
                hasher.update(data);
            }
            Self::Sha256(hasher) => {
                hasher.update(data);
            }
        }
    }

    fn finalize(self) -> [u8; CONTENT_HASH_BYTES] {
        match self {
            Self::Blake3(hasher) => *hasher.finalize().as_bytes(),
            Self::Sha256(hasher) => hasher.finalize().into(),
        }
    }
}

/// Computes a raw 32-byte digest over `data` using the selected audited [`HashAlgorithm`].
#[must_use]
pub fn compute_digest_bytes(algo: HashAlgorithm, data: &[u8]) -> [u8; CONTENT_HASH_BYTES] {
    match algo {
        HashAlgorithm::Sha256 => {
            let mut hasher = Sha256::new();
            hasher.update(data);
            hasher.finalize().into()
        }
        HashAlgorithm::Blake3 => *blake3::hash(data).as_bytes(),
    }
}

/// Computes a raw SHA-256 digest over `data` (convenience wrapper over [`compute_digest_bytes`]).
#[must_use]
pub fn compute_sha256_bytes(data: &[u8]) -> [u8; CONTENT_HASH_BYTES] {
    compute_digest_bytes(HashAlgorithm::Sha256, data)
}

/// Computes a raw BLAKE3 digest over `data` (convenience wrapper over [`compute_digest_bytes`]).
#[must_use]
pub fn compute_blake3_bytes(data: &[u8]) -> [u8; CONTENT_HASH_BYTES] {
    compute_digest_bytes(HashAlgorithm::Blake3, data)
}

/// Encodes a 32-byte digest as lowercase hexadecimal (64 ASCII characters).
#[must_use]
pub fn digest_to_hex(digest: &[u8; CONTENT_HASH_BYTES]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(CONTENT_HASH_BYTES * 2);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Parses a 64-character ASCII hexadecimal digest into 32 raw bytes.
///
/// # Errors
/// Returns [`IntegrityError::MalformedPayload`] if length is not `64` or any nibble is non-hex.
pub fn parse_hex_digest(hex: &str) -> Result<[u8; CONTENT_HASH_BYTES], IntegrityError> {
    if hex.len() != CONTENT_HASH_BYTES * 2 {
        return Err(IntegrityError::MalformedPayload(format!(
            "expected {} hex chars for 32-byte digest, got {}",
            CONTENT_HASH_BYTES * 2,
            hex.len()
        )));
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; CONTENT_HASH_BYTES];
    for i in 0..CONTENT_HASH_BYTES {
        let hi = decode_hex_nibble(bytes[i * 2])?;
        let lo = decode_hex_nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn decode_hex_nibble(b: u8) -> Result<u8, IntegrityError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(IntegrityError::MalformedPayload(format!(
            "invalid hex byte 0x{b:02X} in digest"
        ))),
    }
}

fn is_security_section_kind(kind: u16) -> bool {
    matches!(
        kind,
        SECTION_KIND_CONTENT_HASH | SECTION_KIND_SIGNATURE | SECTION_KIND_BLAKE3_DIGEST
    )
}

/// Computes the canonical domain-separated digest over container header invariants and
/// non-security sections in exact container order using `algo`.
#[must_use]
pub fn compute_container_digest(
    algo: HashAlgorithm,
    header: &ContainerHeader,
    sections: &[SectionInput<'_>],
) -> [u8; CONTENT_HASH_BYTES] {
    let mut hasher = StreamHasher::new(algo);
    hasher.update(CONTAINER_HASH_DOMAIN);
    hasher.update(&algo.section_kind().to_le_bytes());
    hasher.update(&header.signature.to_le_bytes());
    hasher.update(&header.version.to_le_bytes());
    hasher.update(&header.topology_crc32.to_le_bytes());
    hasher.update(&header.container_flags.to_le_bytes());
    hasher.update(&header.timestamp_epoch_sec.to_le_bytes());

    for sec in sections {
        if is_security_section_kind(sec.kind) {
            continue;
        }
        hasher.update(&sec.kind.to_le_bytes());
        hasher.update(&sec.flags.to_le_bytes());
        hasher.update(&(sec.payload.len() as u64).to_le_bytes());
        hasher.update(sec.payload);
    }
    hasher.finalize()
}

/// Computes the canonical domain-separated digest over `.lmnkp` archive entries sorted by UTF-8
/// entry name (excluding integrity/signature entries).
#[must_use]
pub fn compute_archive_entries_digest(
    algo: HashAlgorithm,
    entries: &[(&str, &[u8])],
) -> [u8; CONTENT_HASH_BYTES] {
    let mut filtered: Vec<(&str, &[u8])> = entries
        .iter()
        .copied()
        .filter(|&(name, _)| {
            name != ARCHIVE_ENTRY_SHA256
                && name != ARCHIVE_ENTRY_BLAKE3
                && name != ARCHIVE_ENTRY_SIGNATURE
        })
        .collect();
    filtered.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

    let mut hasher = StreamHasher::new(algo);
    hasher.update(ARCHIVE_HASH_DOMAIN);
    hasher.update(&algo.section_kind().to_le_bytes());
    for (name, payload) in filtered {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(&(payload.len() as u64).to_le_bytes());
        hasher.update(payload);
    }
    hasher.finalize()
}

/// Encodes `sections` into a 64-byte-aligned `Lv.2` `LMNK` container sealed with the default
/// BLAKE3 (`0xFF03`) digest and optional Ed25519 signature (`0xFF02`).
///
/// # Errors
/// Returns [`IntegrityError`] if `sections` violate container limits or flags.
pub fn seal_container_sections(
    container_flags: u32,
    topology_crc32: u32,
    timestamp: WallClockSec,
    sections: &[SectionInput<'_>],
    signing_key: Option<&SigningKeyPair>,
) -> Result<Vec<u8>, IntegrityError> {
    seal_container_sections_with_hash(
        HashAlgorithm::default(),
        container_flags,
        topology_crc32,
        timestamp,
        sections,
        signing_key,
    )
}

/// Encodes `sections` into a 64-byte-aligned `Lv.2` `LMNK` container sealed with `algo`
/// (`0xFF01` SHA-256 or `0xFF03` BLAKE3) and optional algorithm-bound Ed25519 signature (`0xFF02`).
///
/// # Errors
/// Returns [`IntegrityError`] if `sections` pre-populate security kinds or violate container limits.
pub fn seal_container_sections_with_hash(
    algo: HashAlgorithm,
    container_flags: u32,
    topology_crc32: u32,
    timestamp: WallClockSec,
    sections: &[SectionInput<'_>],
    signing_key: Option<&SigningKeyPair>,
) -> Result<Vec<u8>, IntegrityError> {
    for sec in sections {
        if is_security_section_kind(sec.kind) {
            return Err(IntegrityError::MalformedPayload(
                "caller must not pre-populate security sections before sealing".to_string(),
            ));
        }
    }
    let timestamp_epoch_sec = timestamp.raw();
    let pseudo_header = ContainerHeader {
        signature: liminika_core::CONTAINER_SIGNATURE,
        version: liminika_core::CONTAINER_VERSION_V09,
        topology_crc32,
        container_flags,
        total_size: 0,
        timestamp_epoch_sec,
        section_table_offset: liminika_core::CONTAINER_HEADER_BYTES as u32,
        section_count: 0,
        header_size: liminika_core::CONTAINER_HEADER_BYTES as u16,
        section_table_crc32: 0,
        reserved_future: [0; liminika_core::CONTAINER_RESERVED_LEN],
        header_crc32: 0,
    };
    let hash = compute_container_digest(algo, &pseudo_header, sections);
    let sig_opt = signing_key.map(|kp| kp.sign_container_digest(algo, &hash));

    let mut all_sections: Vec<SectionInput<'_>> = Vec::with_capacity(sections.len() + 2);
    all_sections.extend_from_slice(sections);
    all_sections.push(SectionInput {
        kind: algo.section_kind(),
        flags: 0,
        payload: &hash,
    });
    if let Some(ref sig) = sig_opt {
        all_sections.push(SectionInput {
            kind: SECTION_KIND_SIGNATURE,
            flags: 0,
            payload: sig,
        });
    }

    let req_len = required_container_len(&all_sections)?;
    let mut out = vec![0u8; req_len];
    let written = encode_container(
        container_flags,
        topology_crc32,
        timestamp_epoch_sec,
        &all_sections,
        &mut out,
    )?;
    out.truncate(written);
    Ok(out)
}

/// Parses a Container v3 (`0x0000_0900`) `LMNK` binary container and verifies its SHA-256
/// (`0xFF01`) or BLAKE3 (`0xFF03`) digest and algorithm-bound Ed25519 (`0xFF02`, `verify_strict`)
/// signature fail-closed.
///
/// # Errors
/// Returns [`IntegrityError`] on container corruption, tampering, conflicting dual hash sections,
/// standalone signatures, algorithm downgrade/swap, or unmet [`IntegrityPolicy`].
pub fn verify_container_integrity(
    bytes: &[u8],
    policy: &IntegrityPolicy,
) -> Result<IntegrityReport, IntegrityError> {
    let view = ContainerView::parse(bytes)?;
    let header = view.header();

    let mut non_security: Vec<SectionInput<'_>> = Vec::with_capacity(view.section_count());
    let mut embedded_sha256: Option<[u8; CONTENT_HASH_BYTES]> = None;
    let mut embedded_blake3: Option<[u8; CONTENT_HASH_BYTES]> = None;
    let mut embedded_signature: Option<[u8; SIGNATURE_BYTES]> = None;

    let mut seen_security_section = false;
    for idx in 0..view.section_count() {
        let entry_off = CONTAINER_HEADER_BYTES + idx * SECTION_ENTRY_BYTES;
        let rec = bytes
            .get(entry_off..entry_off + SECTION_ENTRY_BYTES)
            .ok_or(ContainerError::Corrupted)?;
        let kind = u16::from_le_bytes([rec[0], rec[1]]);
        let flags = u16::from_le_bytes([rec[SEC_OFF_FLAGS], rec[SEC_OFF_FLAGS + 1]]);
        let start = u32::from_le_bytes([
            rec[SEC_OFF_OFFSET],
            rec[SEC_OFF_OFFSET + 1],
            rec[SEC_OFF_OFFSET + 2],
            rec[SEC_OFF_OFFSET + 3],
        ]) as usize;
        let len = u32::from_le_bytes([
            rec[SEC_OFF_LENGTH],
            rec[SEC_OFF_LENGTH + 1],
            rec[SEC_OFF_LENGTH + 2],
            rec[SEC_OFF_LENGTH + 3],
        ]) as usize;
        let end = start.checked_add(len).ok_or(ContainerError::Corrupted)?;
        let payload = bytes.get(start..end).ok_or(ContainerError::Corrupted)?;
        if kind == SECTION_KIND_CONTENT_HASH {
            if flags != 0 {
                return Err(IntegrityError::MalformedPayload(format!(
                    "non-zero flags 0x{flags:04X} on security section 0xFF01"
                )));
            }
            seen_security_section = true;
            let arr: [u8; CONTENT_HASH_BYTES] = payload.try_into().map_err(|_| {
                IntegrityError::MalformedPayload(format!(
                    "expected {CONTENT_HASH_BYTES} bytes for 0xFF01, got {}",
                    payload.len()
                ))
            })?;
            embedded_sha256 = Some(arr);
        } else if kind == SECTION_KIND_BLAKE3_DIGEST {
            if flags != 0 {
                return Err(IntegrityError::MalformedPayload(format!(
                    "non-zero flags 0x{flags:04X} on security section 0xFF03"
                )));
            }
            seen_security_section = true;
            let arr: [u8; CONTENT_HASH_BYTES] = payload.try_into().map_err(|_| {
                IntegrityError::MalformedPayload(format!(
                    "expected {CONTENT_HASH_BYTES} bytes for 0xFF03, got {}",
                    payload.len()
                ))
            })?;
            embedded_blake3 = Some(arr);
        } else if kind == SECTION_KIND_SIGNATURE {
            if flags != 0 {
                return Err(IntegrityError::MalformedPayload(format!(
                    "non-zero flags 0x{flags:04X} on security section 0xFF02"
                )));
            }
            seen_security_section = true;
            let arr: [u8; SIGNATURE_BYTES] = payload.try_into().map_err(|_| {
                IntegrityError::MalformedPayload(format!(
                    "expected {SIGNATURE_BYTES} bytes for 0xFF02, got {}",
                    payload.len()
                ))
            })?;
            embedded_signature = Some(arr);
        } else {
            if seen_security_section {
                return Err(IntegrityError::MalformedPayload(format!(
                    "non-security section 0x{kind:04X} placed after security section"
                )));
            }
            non_security.push(SectionInput {
                kind,
                flags,
                payload,
            });
        }
    }

    let (algo, embedded_hash) = match (embedded_sha256, embedded_blake3) {
        (Some(_), Some(_)) => {
            return Err(IntegrityError::MalformedPayload(
                "conflicting dual hash sections (both 0xFF01 and 0xFF03 present)".to_string(),
            ));
        }
        (Some(h), None) => (HashAlgorithm::Sha256, Some(h)),
        (None, Some(h)) => (HashAlgorithm::Blake3, Some(h)),
        (None, None) => (HashAlgorithm::default(), None),
    };

    let computed_hash = compute_container_digest(algo, header, &non_security);
    finalize_integrity_verification(
        CONTAINER_SIG_DOMAIN,
        algo,
        computed_hash,
        embedded_hash,
        embedded_signature,
        policy,
    )
}

/// Verifies `.lmnkp` archive entries (`integrity.sha256` or `integrity.blake3`, plus optional
/// `signature.ed25519`) against `policy` fail-closed.
///
/// # Errors
/// Returns [`IntegrityError`] on conflicting hashes, tampered payloads, standalone signatures,
/// cross-algorithm swap, or unmet [`IntegrityPolicy`].
pub fn verify_archive_entries_integrity(
    entries: &[(&str, &[u8])],
    policy: &IntegrityPolicy,
) -> Result<IntegrityReport, IntegrityError> {
    let mut embedded_sha256: Option<[u8; CONTENT_HASH_BYTES]> = None;
    let mut embedded_blake3: Option<[u8; CONTENT_HASH_BYTES]> = None;
    let mut embedded_signature: Option<[u8; SIGNATURE_BYTES]> = None;

    for &(name, payload) in entries {
        if name == ARCHIVE_ENTRY_SHA256 {
            if embedded_sha256.is_some() {
                return Err(IntegrityError::MalformedPayload(format!(
                    "duplicate archive integrity entry {name}"
                )));
            }
            let arr: [u8; CONTENT_HASH_BYTES] = payload.try_into().map_err(|_| {
                IntegrityError::MalformedPayload(format!(
                    "expected {CONTENT_HASH_BYTES} bytes for {name}, got {}",
                    payload.len()
                ))
            })?;
            embedded_sha256 = Some(arr);
        } else if name == ARCHIVE_ENTRY_BLAKE3 {
            if embedded_blake3.is_some() {
                return Err(IntegrityError::MalformedPayload(format!(
                    "duplicate archive integrity entry {name}"
                )));
            }
            let arr: [u8; CONTENT_HASH_BYTES] = payload.try_into().map_err(|_| {
                IntegrityError::MalformedPayload(format!(
                    "expected {CONTENT_HASH_BYTES} bytes for {name}, got {}",
                    payload.len()
                ))
            })?;
            embedded_blake3 = Some(arr);
        } else if name == ARCHIVE_ENTRY_SIGNATURE {
            if embedded_signature.is_some() {
                return Err(IntegrityError::MalformedPayload(format!(
                    "duplicate archive integrity entry {name}"
                )));
            }
            let arr: [u8; SIGNATURE_BYTES] = payload.try_into().map_err(|_| {
                IntegrityError::MalformedPayload(format!(
                    "expected {SIGNATURE_BYTES} bytes for {name}, got {}",
                    payload.len()
                ))
            })?;
            embedded_signature = Some(arr);
        } else if name.eq_ignore_ascii_case(ARCHIVE_ENTRY_SHA256)
            || name.eq_ignore_ascii_case(ARCHIVE_ENTRY_BLAKE3)
            || name.eq_ignore_ascii_case(ARCHIVE_ENTRY_SIGNATURE)
        {
            return Err(IntegrityError::MalformedPayload(format!(
                "non-canonical casing for reserved integrity entry '{name}'"
            )));
        }
    }

    let (algo, embedded_hash) = match (embedded_sha256, embedded_blake3) {
        (Some(_), Some(_)) => {
            return Err(IntegrityError::MalformedPayload(
                "conflicting dual archive hash entries (integrity.sha256 and integrity.blake3)"
                    .to_string(),
            ));
        }
        (Some(h), None) => (HashAlgorithm::Sha256, Some(h)),
        (None, Some(h)) => (HashAlgorithm::Blake3, Some(h)),
        (None, None) => (HashAlgorithm::default(), None),
    };

    let computed_hash = compute_archive_entries_digest(algo, entries);
    finalize_integrity_verification(
        ARCHIVE_SIG_DOMAIN,
        algo,
        computed_hash,
        embedded_hash,
        embedded_signature,
        policy,
    )
}

fn finalize_integrity_verification(
    sig_domain: &[u8],
    algo: HashAlgorithm,
    computed_hash: [u8; CONTENT_HASH_BYTES],
    embedded_hash: Option<[u8; CONTENT_HASH_BYTES]>,
    embedded_signature: Option<[u8; SIGNATURE_BYTES]>,
    policy: &IntegrityPolicy,
) -> Result<IntegrityReport, IntegrityError> {
    if embedded_signature.is_some() && embedded_hash.is_none() {
        return Err(IntegrityError::SignatureWithoutContentHash);
    }
    if let Some(emb) = embedded_hash
        && emb != computed_hash
    {
        return Err(IntegrityError::ContentHashMismatch);
    }

    let trust_level = match (policy, embedded_hash, embedded_signature) {
        (IntegrityPolicy::RequireSignature(trusted_pk), Some(_), Some(sig_bytes)) => {
            verify_sig_strict(sig_domain, *trusted_pk, algo, &computed_hash, &sig_bytes)?;
            IntegrityTrustLevel::SignatureVerified
        }
        (IntegrityPolicy::RequireSignature(_), _, None) => {
            return Err(IntegrityError::PolicyRequirementUnmet(
                "Ed25519 signature required by policy".to_string(),
            ));
        }
        (IntegrityPolicy::RequireContentHash, Some(_), _) => {
            IntegrityTrustLevel::ContentHashVerified
        }
        (IntegrityPolicy::RequireContentHash, None, _) => {
            return Err(IntegrityError::PolicyRequirementUnmet(
                "content hash (0xFF01 or 0xFF03) required by policy".to_string(),
            ));
        }
        (IntegrityPolicy::AllowUnsigned, Some(_), _) => IntegrityTrustLevel::ContentHashVerified,
        (IntegrityPolicy::AllowUnsigned, None, None) => IntegrityTrustLevel::Unsigned,
        (_, None, Some(_)) => {
            return Err(IntegrityError::SignatureWithoutContentHash);
        }
    };

    Ok(IntegrityReport {
        trust_level,
        algorithm: algo,
        computed_hash,
        embedded_hash,
        embedded_signature,
    })
}

fn verify_sig_strict(
    domain: &[u8],
    trusted_pk: VerifyingPublicKey,
    algo: HashAlgorithm,
    content_hash: &[u8; CONTENT_HASH_BYTES],
    sig_bytes: &[u8; SIGNATURE_BYTES],
) -> Result<(), IntegrityError> {
    let vk = trusted_pk.to_dalek()?;
    let sig = Signature::from_bytes(sig_bytes);
    let msg = build_bound_sig_message(domain, algo, content_hash);
    vk.verify_strict(msg.as_bytes(), &sig)
        .map_err(|_| IntegrityError::SignatureVerificationFailed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_core::{
        CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_SNAPSHOT, SECTION_KIND_BOUND_BANK,
        SECTION_KIND_TRACE_BANK,
    };

    #[test]
    fn seal_verify_strict_sha256_and_blake3_reject_tamper_reorder_and_algo_swap() {
        let kp = SigningKeyPair::generate().expect("CSPRNG keygen");
        let wrong_kp = SigningKeyPair::from_seed([0x5Au8; SECRET_KEY_SEED_BYTES]);

        let sec_a = SectionInput {
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: b"trace-bank-bytes-v07",
        };
        let sec_b = SectionInput {
            kind: SECTION_KIND_BOUND_BANK,
            flags: 0,
            payload: b"bound-bank-bytes-v07",
        };
        let flags = CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL;

        for algo in [HashAlgorithm::Sha256, HashAlgorithm::Blake3] {
            let signed = seal_container_sections_with_hash(
                algo,
                flags,
                0x1234_5678,
                WallClockSec::new(1_700_000_000),
                &[sec_a, sec_b],
                Some(&kp),
            )
            .expect("seal signed");

            let rep = verify_container_integrity(
                &signed,
                &IntegrityPolicy::RequireSignature(kp.verifying_key()),
            )
            .expect("verified");
            assert_eq!(rep.trust_level, IntegrityTrustLevel::SignatureVerified);
            assert_eq!(rep.algorithm, algo);
            assert!(matches!(
                verify_container_integrity(
                    &signed,
                    &IntegrityPolicy::RequireSignature(wrong_kp.verifying_key())
                ),
                Err(IntegrityError::SignatureVerificationFailed)
            ));
        }

        // Cross-algorithm swap attack: take valid SHA-256 signature and pair with BLAKE3 digest.
        let sha_signed = seal_container_sections_with_hash(
            HashAlgorithm::Sha256,
            flags,
            0x1234_5678,
            WallClockSec::new(1_700_000_000),
            &[sec_a, sec_b],
            Some(&kp),
        )
        .unwrap();
        let blake_signed = seal_container_sections_with_hash(
            HashAlgorithm::Blake3,
            flags,
            0x1234_5678,
            WallClockSec::new(1_700_000_000),
            &[sec_a, sec_b],
            Some(&kp),
        )
        .unwrap();
        let sha_view = ContainerView::parse(&sha_signed).unwrap();
        let blake_view = ContainerView::parse(&blake_signed).unwrap();
        let (_, sha_sig) = sha_view.find_section(SECTION_KIND_SIGNATURE).unwrap();
        let (_, blake_hash) = blake_view.find_section(SECTION_KIND_BLAKE3_DIGEST).unwrap();
        let swapped_secs = [
            sec_a,
            sec_b,
            SectionInput {
                kind: SECTION_KIND_BLAKE3_DIGEST,
                flags: 0,
                payload: blake_hash,
            },
            SectionInput {
                kind: SECTION_KIND_SIGNATURE,
                flags: 0,
                payload: sha_sig,
            },
        ];
        let mut swapped_buf = vec![0u8; required_container_len(&swapped_secs).unwrap()];
        encode_container(
            flags,
            0x1234_5678,
            1_700_000_000,
            &swapped_secs,
            &mut swapped_buf,
        )
        .unwrap();
        assert_eq!(
            verify_container_integrity(
                &swapped_buf,
                &IntegrityPolicy::RequireSignature(kp.verifying_key())
            )
            .unwrap_err(),
            IntegrityError::SignatureVerificationFailed
        );

        // Standalone 0xFF02 without digest fails closed.
        let solo_sig_secs = [
            sec_a,
            SectionInput {
                kind: SECTION_KIND_SIGNATURE,
                flags: 0,
                payload: sha_sig,
            },
        ];
        let mut solo_buf = vec![0u8; required_container_len(&solo_sig_secs).unwrap()];
        encode_container(
            flags,
            0x1234_5678,
            1_700_000_000,
            &solo_sig_secs,
            &mut solo_buf,
        )
        .unwrap();
        assert_eq!(
            verify_container_integrity(&solo_buf, &IntegrityPolicy::AllowUnsigned).unwrap_err(),
            IntegrityError::SignatureWithoutContentHash
        );

        // Default sealing uses BLAKE3 (0xFF03), explicit SHA-256 (0xFF01) stays compatible, and
        // silent cross-algorithm downgrade/fallback is strictly forbidden.
        assert_eq!(HashAlgorithm::default(), HashAlgorithm::Blake3);
        let default_sealed = seal_container_sections(
            flags,
            0x1234_5678,
            WallClockSec::new(1_700_000_000),
            &[sec_a, sec_b],
            None,
        )
        .expect("default seal");
        let default_rep =
            verify_container_integrity(&default_sealed, &IntegrityPolicy::RequireContentHash)
                .expect("verify default blake3");
        assert_eq!(default_rep.algorithm, HashAlgorithm::Blake3);

        // Putting a valid SHA-256 digest into a 0xFF03 BLAKE3 section must not silently fall back.
        let (_, sha_hash) = sha_view.find_section(SECTION_KIND_CONTENT_HASH).unwrap();
        let downgrade_secs = [
            sec_a,
            sec_b,
            SectionInput {
                kind: SECTION_KIND_BLAKE3_DIGEST,
                flags: 0,
                payload: sha_hash,
            },
        ];
        let mut downgrade_buf = vec![0u8; required_container_len(&downgrade_secs).unwrap()];
        encode_container(
            flags,
            0x1234_5678,
            1_700_000_000,
            &downgrade_secs,
            &mut downgrade_buf,
        )
        .unwrap();
        assert_eq!(
            verify_container_integrity(&downgrade_buf, &IntegrityPolicy::RequireContentHash)
                .unwrap_err(),
            IntegrityError::ContentHashMismatch
        );

        // Hex roundtrip and invalid key length check.
        let d = compute_blake3_bytes(b"liminika-v07");
        assert_eq!(parse_hex_digest(&digest_to_hex(&d)).unwrap(), d);
        assert!(matches!(
            VerifyingPublicKey::from_slice(&[0u8; 16]),
            Err(IntegrityError::InvalidKey(_))
        ));

        // Duplicate archive integrity entries fail closed instead of silently overwriting.
        let fake_hash = [0xAAu8; CONTENT_HASH_BYTES];
        let fake_sig = [0xBBu8; SIGNATURE_BYTES];
        for dup_entries in [
            vec![
                ("manifest.json", b"{}" as &[u8]),
                (ARCHIVE_ENTRY_BLAKE3, &fake_hash[..]),
                (ARCHIVE_ENTRY_BLAKE3, &fake_hash[..]),
            ],
            vec![
                ("manifest.json", b"{}" as &[u8]),
                (ARCHIVE_ENTRY_SHA256, &fake_hash[..]),
                (ARCHIVE_ENTRY_SHA256, &fake_hash[..]),
            ],
            vec![
                ("manifest.json", b"{}" as &[u8]),
                (ARCHIVE_ENTRY_BLAKE3, &fake_hash[..]),
                (ARCHIVE_ENTRY_SIGNATURE, &fake_sig[..]),
                (ARCHIVE_ENTRY_SIGNATURE, &fake_sig[..]),
            ],
        ] {
            let err = verify_archive_entries_integrity(
                &dup_entries,
                &IntegrityPolicy::RequireContentHash,
            )
            .unwrap_err();
            assert!(
                matches!(
                    err,
                    IntegrityError::MalformedPayload(ref m)
                        if m.contains("duplicate archive integrity entry")
                ),
                "expected duplicate entry error, got {err:?}"
            );
        }
    }

    #[test]
    fn signed_container_rejects_trailing_bytes_and_nonzero_padding() {
        let kp = SigningKeyPair::generate().expect("keygen");
        let policy = IntegrityPolicy::RequireSignature(kp.verifying_key());
        let sec = SectionInput {
            kind: 0x0001,
            flags: 0,
            payload: b"odd-len-payload-17",
        };
        let sealed = seal_container_sections(
            CONTAINER_FLAG_SNAPSHOT,
            0xABCD_1234,
            WallClockSec::new(1_700_000_000),
            &[sec],
            Some(&kp),
        )
        .expect("seal");
        assert!(verify_container_integrity(&sealed, &policy).is_ok());

        // Appending trailing injected bytes must fail closed.
        let mut trailing = sealed.clone();
        trailing.extend_from_slice(b"smuggled-tail");
        assert!(matches!(
            verify_container_integrity(&trailing, &policy),
            Err(IntegrityError::Container(ContainerError::Corrupted))
        ));

        // Corrupting a zero-fill alignment pad byte must also fail closed.
        let mut dirty_pad = sealed;
        let pad_idx = 64 + 3 * SECTION_ENTRY_BYTES;
        assert_eq!(dirty_pad[pad_idx], 0);
        dirty_pad[pad_idx] = 0x55;
        assert!(matches!(
            verify_container_integrity(&dirty_pad, &policy),
            Err(IntegrityError::Container(ContainerError::Corrupted))
        ));
    }

    #[test]
    fn signing_key_save_raw_file_roundtrips_cleanly() {
        let kp1 = SigningKeyPair::generate().expect("keygen 1");
        let kp2 = SigningKeyPair::generate().expect("keygen 2");
        let dir =
            std::env::temp_dir().join(format!("liminika_key_save_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let secret_path = dir.join("test.key");

        // Initial atomic save + load.
        kp1.save_raw_file(&secret_path).expect("save_raw_file 1");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&secret_path)
                .expect("metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
        #[cfg(windows)]
        {
            let icacls_exe = resolve_system32_tool("icacls.exe").expect("icacls.exe");
            let out = std::process::Command::new(&icacls_exe)
                .arg(&secret_path)
                .output()
                .expect("query icacls");
            assert!(out.status.success(), "icacls query failed");
            let acl_text = String::from_utf8_lossy(&out.stdout);
            assert!(
                acl_text.contains("(F)"),
                "expected owner full-control ACE in DACL"
            );
        }
        let reloaded1 = SigningKeyPair::load_raw_file(&secret_path).expect("load_raw_file 1");
        assert_eq!(reloaded1.verifying_key(), kp1.verifying_key());

        // Overwrite existing protected key file (verifies no self-lockout under Windows ACL or
        // Unix 0o600) and verify zero orphan temporary files remain.
        kp2.save_raw_file(&secret_path)
            .expect("overwrite save_raw_file 2");
        let reloaded2 = SigningKeyPair::load_raw_file(&secret_path).expect("load_raw_file 2");
        assert_eq!(reloaded2.verifying_key(), kp2.verifying_key());
        let remaining_entries: Vec<_> = std::fs::read_dir(&dir)
            .expect("read_dir")
            .filter_map(Result::ok)
            .collect();
        assert_eq!(
            remaining_entries.len(),
            1,
            "expected zero orphan temp files"
        );

        // Deleting the hardened key file must also succeed cleanly.
        std::fs::remove_file(&secret_path).expect("remove hardened key file");

        // Bare filename normalizes parent directory to `.` without empty-path failure.
        assert_eq!(parent_dir_for_save(Path::new("bare.key")), Path::new("."));
        assert_eq!(
            parent_dir_for_save(Path::new("sub/nested.key")),
            Path::new("sub")
        );

        // Unix symlink target must be rejected fail-closed without overwriting the link target.
        #[cfg(unix)]
        {
            let victim = dir.join("victim.txt");
            std::fs::write(&victim, b"untouched").expect("write victim");
            let link_path = dir.join("symlink.key");
            std::os::unix::fs::symlink(&victim, &link_path).expect("symlink");
            let err = kp1
                .save_raw_file(&link_path)
                .expect_err("symlink target must be rejected");
            assert!(matches!(
                err,
                IntegrityError::PathGuard(PathGuardError::SymlinkComponent(_))
            ));
            assert_eq!(std::fs::read(&victim).expect("read victim"), b"untouched");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_digests_match_single_buffer_reference_over_large_payloads() {
        let big_a: Vec<u8> = (0..(160 * 1024usize))
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 5)) & 0xFF) as u8)
            .collect();
        let big_b: Vec<u8> = (0..(96 * 1024usize))
            .map(|i| ((i.wrapping_mul(17).wrapping_add(7)) & 0xFF) as u8)
            .collect();

        let hdr = ContainerHeader {
            signature: liminika_core::CONTAINER_SIGNATURE,
            version: liminika_core::CONTAINER_VERSION_V09,
            topology_crc32: 0x1234_ABCD,
            container_flags: CONTAINER_FLAG_SNAPSHOT,
            total_size: 0,
            timestamp_epoch_sec: 1_700_000_123,
            section_table_offset: liminika_core::CONTAINER_HEADER_BYTES as u32,
            section_count: 2,
            header_size: liminika_core::CONTAINER_HEADER_BYTES as u16,
            section_table_crc32: 0,
            reserved_future: [0; liminika_core::CONTAINER_RESERVED_LEN],
            header_crc32: 0,
        };
        let sections = [
            SectionInput {
                kind: 0x0001,
                flags: 1,
                payload: &big_a,
            },
            SectionInput {
                kind: SECTION_KIND_BLAKE3_DIGEST,
                flags: 0,
                payload: &[0xAAu8; 32],
            },
            SectionInput {
                kind: 0x0002,
                flags: 3,
                payload: &big_b,
            },
        ];

        for algo in [HashAlgorithm::Blake3, HashAlgorithm::Sha256] {
            let mut ref_buf = Vec::new();
            ref_buf.extend_from_slice(CONTAINER_HASH_DOMAIN);
            ref_buf.extend_from_slice(&algo.section_kind().to_le_bytes());
            ref_buf.extend_from_slice(&hdr.signature.to_le_bytes());
            ref_buf.extend_from_slice(&hdr.version.to_le_bytes());
            ref_buf.extend_from_slice(&hdr.topology_crc32.to_le_bytes());
            ref_buf.extend_from_slice(&hdr.container_flags.to_le_bytes());
            ref_buf.extend_from_slice(&hdr.timestamp_epoch_sec.to_le_bytes());
            for sec in [&sections[0], &sections[2]] {
                ref_buf.extend_from_slice(&sec.kind.to_le_bytes());
                ref_buf.extend_from_slice(&sec.flags.to_le_bytes());
                ref_buf.extend_from_slice(&(sec.payload.len() as u64).to_le_bytes());
                ref_buf.extend_from_slice(sec.payload);
            }
            assert_eq!(
                compute_container_digest(algo, &hdr, &sections),
                compute_digest_bytes(algo, &ref_buf)
            );

            let archive_entries = [
                ("z.bin", big_b.as_slice()),
                (ARCHIVE_ENTRY_BLAKE3, &[0xBBu8; 32][..]),
                ("a.bin", big_a.as_slice()),
            ];
            let mut arch_ref = Vec::new();
            arch_ref.extend_from_slice(ARCHIVE_HASH_DOMAIN);
            arch_ref.extend_from_slice(&algo.section_kind().to_le_bytes());
            for (name, payload) in [("a.bin", big_a.as_slice()), ("z.bin", big_b.as_slice())] {
                arch_ref.extend_from_slice(&(name.len() as u64).to_le_bytes());
                arch_ref.extend_from_slice(name.as_bytes());
                arch_ref.extend_from_slice(&(payload.len() as u64).to_le_bytes());
                arch_ref.extend_from_slice(payload);
            }
            assert_eq!(
                compute_archive_entries_digest(algo, &archive_entries),
                compute_digest_bytes(algo, &arch_ref)
            );
        }
    }

    #[test]
    fn whoami_csv_sid_parser_handles_cp932_commas_and_rejects_malformed_sids() {
        assert_eq!(
            parse_whoami_csv_sid(b"\"HOST\\alice\",\"S-1-5-21-100-200-300-1001\"\r\n").unwrap(),
            "S-1-5-21-100-200-300-1001"
        );
        // Non-UTF-8 CP932 bytes in username column must still yield valid ASCII SID.
        assert_eq!(
            parse_whoami_csv_sid(b"\"HOST\\\x8e\x52\x93\x63\",\"S-1-5-21-1-2-3-500\"\r\n").unwrap(),
            "S-1-5-21-1-2-3-500"
        );
        // Comma and spaces inside quoted account name column.
        assert_eq!(
            parse_whoami_csv_sid(b"\"CORP\\Doe, Jane\",\"S-1-5-18\"\n").unwrap(),
            "S-1-5-18"
        );

        for malformed in [
            b"" as &[u8],
            b"\"HOST\\alice\",\"S-1-5\"\r\n",
            b"\"HOST\\alice\",\"S-1-5-abc\"\r\n",
            b"\"HOST\\alice\",\"S-2-5-18\"\r\n",
            b"\"HOST\\alice\",\"S-1-5-18\"extra\r\n",
            b"\"HOST\\alice\",\"S-1-5-18\"\n\"HOST\\bob\",\"S-1-5-19\"\n",
            b"HOST\\alice,S-1-5-18\r\n",
            b"\"HOST\\alice\",\"S-1-5--18\"\r\n",
        ] {
            assert!(
                parse_whoami_csv_sid(malformed).is_err(),
                "expected malformed whoami output to be rejected: {malformed:?}"
            );
        }
    }

    #[test]
    fn bound_sig_message_stack_buffer_matches_wire_format_and_public_key_save_rejects_symlinks() {
        let digest = [0x42u8; CONTENT_HASH_BYTES];
        let c_msg = build_bound_sig_message(CONTAINER_SIG_DOMAIN, HashAlgorithm::Blake3, &digest);
        assert_eq!(c_msg.as_bytes().len(), CONTAINER_SIG_DOMAIN.len() + 2 + 32);
        assert!(c_msg.as_bytes().starts_with(CONTAINER_SIG_DOMAIN));
        assert_eq!(
            &c_msg.as_bytes()[CONTAINER_SIG_DOMAIN.len()..CONTAINER_SIG_DOMAIN.len() + 2],
            &SECTION_KIND_BLAKE3_DIGEST.to_le_bytes()
        );
        assert_eq!(
            &c_msg.as_bytes()[CONTAINER_SIG_DOMAIN.len() + 2..],
            &digest[..]
        );

        let a_msg = build_bound_sig_message(ARCHIVE_SIG_DOMAIN, HashAlgorithm::Sha256, &digest);
        assert_eq!(a_msg.as_bytes().len(), ARCHIVE_SIG_DOMAIN.len() + 2 + 32);
        assert!(a_msg.as_bytes().starts_with(ARCHIVE_SIG_DOMAIN));

        let dir = std::env::temp_dir().join(format!("liminika_pub_atomic_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let kp1 = SigningKeyPair::from_seed([0x33u8; SECRET_KEY_SEED_BYTES]);
        let kp2 = SigningKeyPair::from_seed([0x44u8; SECRET_KEY_SEED_BYTES]);
        let pub_path = dir.join("verify.pub");
        kp1.verifying_key()
            .save_raw_file(&pub_path)
            .expect("save public key");
        assert_eq!(
            VerifyingPublicKey::load_raw_file(&pub_path).expect("load public key"),
            kp1.verifying_key()
        );
        kp2.verifying_key()
            .save_raw_file(&pub_path)
            .expect("atomic overwrite public key");
        assert_eq!(
            VerifyingPublicKey::load_raw_file(&pub_path).expect("reload public key"),
            kp2.verifying_key()
        );

        let leftover_tmp = std::fs::read_dir(&dir)
            .expect("read dir")
            .filter_map(Result::ok)
            .any(|e| e.file_name().to_string_lossy().contains(".tmp."));
        assert!(!leftover_tmp, "no temp key files should remain");

        #[cfg(unix)]
        {
            let victim = dir.join("pub_victim.txt");
            std::fs::write(&victim, b"untouched").expect("write victim");
            let link_path = dir.join("symlink.pub");
            std::os::unix::fs::symlink(&victim, &link_path).expect("symlink");
            let err = kp1
                .verifying_key()
                .save_raw_file(&link_path)
                .expect_err("symlink target must be rejected");
            assert!(matches!(
                err,
                IntegrityError::PathGuard(PathGuardError::SymlinkComponent(_))
            ));
            assert_eq!(std::fs::read(&victim).expect("read victim"), b"untouched");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
