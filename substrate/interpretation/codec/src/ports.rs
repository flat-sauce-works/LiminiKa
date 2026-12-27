// name: substrate/interpretation/codec/src/ports.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` abstract capability ports, affine enforcement permits, and `Copy` zero-`String`
//! security boundary error types (`0 unsafe`, `0 std::fs/net/process`, `0` external deps, WASM).
//!
//! Under the Non-Definition of Realization principle, `platform/{fs,crypto,net,process}` crates
//! only project these contracts onto OS and cryptographic primitives without introducing custom
//! formats, domain semantics, or raw string errors.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub use liminika_kernel::JunctionMatchInfo;
pub use liminika_liminal::{Action, Clearance, Commit};
use liminika_liminal::{
    MIN_OVERLAP_BITS, POLICY_TAG_KNOWN_MASK, POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET,
    POLICY_TAG_UNTRUSTED_IN, RESTRICT_EPHEMERAL, RESTRICT_KNOWN_MASK, RESTRICT_LOCAL_ONLY,
    RESTRICT_NO_EGRESS, restrict_blocks_egress,
};

use crate::framing::{ARCHIVE_ENTRY_HASH, HashScheme, SigScheme};
use crate::path_policy::{
    PathCollisionIndex, PathGuardError, is_orphan_temp_for_target, validate_archive_relative_path,
};
use crate::state_store::{scrub_bytes, scrub_vec_capacity};

/// Audited canonical cryptographic hash algorithm (BLAKE3 only; zero legacy hash algorithms).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HashAlgorithm {
    /// Canonical high-throughput hash: BLAKE3 (`0xFF01` / `integrity.lmnkhash`).
    #[default]
    Blake3,
}

impl HashAlgorithm {
    /// Returns the paired wire [`HashScheme`] discriminant (`HashScheme::Blake3 = 1`).
    #[inline(always)]
    #[must_use]
    pub const fn scheme(self) -> HashScheme {
        match self {
            Self::Blake3 => HashScheme::Blake3,
        }
    }

    /// Returns the canonical `Lv.2` security section ID (`0xFF01`).
    #[inline(always)]
    #[must_use]
    pub const fn section_kind(self) -> u16 {
        self.scheme().section_kind()
    }

    /// Returns the canonical `.lmnkp` archive integrity entry name (`"integrity.lmnkhash"`).
    #[inline(always)]
    #[must_use]
    pub const fn archive_entry_name(self) -> &'static str {
        match self {
            Self::Blake3 => ARCHIVE_ENTRY_HASH,
        }
    }
}

impl fmt::Display for HashAlgorithm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Blake3 => f.write_str("blake3"),
        }
    }
}

/// Structured fail-closed integrity failure taxonomy (`Copy`, zero raw strings).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntegrityFailureKind {
    /// Underlying `Lv.2` container framing or CRC32 check failed.
    ContainerCorrupted,
    /// Key bytes had invalid length, weak/small-order curve point, or all-zero seed.
    InvalidKey,
    /// Integrity payload had invalid byte length, ordering, flags, or conflicting dual digests.
    MalformedPayload,
    /// Detached signature appeared without a paired BLAKE3 content hash (`0xFF01`).
    SignatureWithoutContentHash,
    /// Embedded content hash disagreed with recomputed canonical transcript digest.
    ContentHashMismatch,
    /// Strict Ed25519 signature verification failed (including cross-algorithm swap).
    SignatureVerificationFailed,
    /// Artifact trust level did not satisfy the caller's policy requirement.
    PolicyRequirementUnmet,
    /// OS cryptographic randomness source failed or returned degenerate all-zero entropy.
    RngFailed,
    /// Unsupported `.lmnkl` space state metadata schema version.
    UnsupportedSchema,
    /// Persisted `topology_crc32` disagreed with expected graph topology.
    TopologyCrcMismatch,
    /// Persisted `space_binding_blake3` disagreed with expected space identity.
    SpaceBindingMismatch,
    /// `SpaceStateMeta` carried unknown `origin_flags` bits or non-zero reserved bytes.
    ReservedBitsNonZero,
    /// Required `.lmnkl` section was missing, truncated, or failed SSOT restore checks.
    InvalidSectionPayload,
    /// Confidential/local-only `.lmnkl` state cannot downgrade-load into a public space.
    ConfidentialDowngradeDenied,
    /// `.lmnkl` container lacked mandatory `CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT`.
    MissingLocalSnapshotFlags,
}

impl fmt::Display for IntegrityFailureKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::ContainerCorrupted => "container framing or CRC32 corruption",
            Self::InvalidKey => "invalid or weak cryptographic key material",
            Self::MalformedPayload => "malformed integrity or security section payload",
            Self::SignatureWithoutContentHash => "signature present without paired content hash",
            Self::ContentHashMismatch => "cryptographic content hash mismatch",
            Self::SignatureVerificationFailed => "strict signature verification failed",
            Self::PolicyRequirementUnmet => "integrity policy requirement unmet",
            Self::RngFailed => "cryptographic randomness source failure",
            Self::UnsupportedSchema => "unsupported .lmnkl schema version",
            Self::TopologyCrcMismatch => "topology_crc32 mismatch",
            Self::SpaceBindingMismatch => "space_binding_blake3 mismatch",
            Self::ReservedBitsNonZero => "reserved bits or unknown origin_flags non-zero",
            Self::InvalidSectionPayload => "invalid or missing .lmnkl section payload",
            Self::ConfidentialDowngradeDenied => "confidential downgrade-load denied",
            Self::MissingLocalSnapshotFlags => "missing local snapshot container flags",
        };
        f.write_str(msg)
    }
}

/// Structured fail-closed error returned by `RawSlotStore` and `LocalBlobStore` ports (`Copy`,
/// zero raw strings, separating `TransientIo` from `IntegrityUndefined`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorageError {
    /// Transient OS or backing-store I/O failure exposing only coarse [`std::io::ErrorKind`].
    TransientIo(std::io::ErrorKind),
    /// Fail-closed integrity, framing, or cryptographic failure.
    IntegrityUndefined(IntegrityFailureKind),
    /// Path guard rejection (traversal, symlink/reparse, or reserved device name).
    PathGuard(PathGuardError),
    /// Target file already exists when `overwrite == false`.
    AlreadyExists,
    /// Payload exceeded configured byte ceiling.
    LimitExceeded,
    /// Disk persistence denied in `PersistenceMode::Ephemeral`.
    EphemeralPersistDenied,
    /// Platform owner-ACL enforcement failed.
    Acl(AclEnforceError),
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TransientIo(kind) => write!(f, "transient storage I/O error: {kind:?}"),
            Self::IntegrityUndefined(kind) => write!(f, "storage integrity undefined: {kind}"),
            Self::PathGuard(e) => write!(f, "storage path guard error: {e}"),
            Self::AlreadyExists => f.write_str("target file already exists"),
            Self::LimitExceeded => f.write_str("storage payload exceeds configured byte ceiling"),
            Self::EphemeralPersistDenied => f.write_str("persistence denied in ephemeral mode"),
            Self::Acl(e) => write!(f, "storage ACL enforcement error: {e}"),
        }
    }
}

impl std::error::Error for StorageError {}

impl From<PathGuardError> for StorageError {
    fn from(e: PathGuardError) -> Self {
        Self::PathGuard(e)
    }
}

impl From<AclEnforceError> for StorageError {
    fn from(e: AclEnforceError) -> Self {
        Self::Acl(e)
    }
}

/// Structured fail-closed error returned by cryptographic realization ports (`Copy`, zero strings).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CryptoError {
    /// OS entropy generation failed or produced an all-zero seed.
    RngFailed,
    /// Key bytes had an invalid length, non-canonical encoding, or weak curve point.
    InvalidKey,
    /// Nonce bytes were degenerate (e.g., all-zero).
    InvalidNonce,
    /// AEAD authentication tag verification failed (plaintext scrubbed).
    AeadAuthFailed,
    /// Strict signature verification failed.
    SignatureVerificationFailed,
    /// Malformed digest or signature payload.
    MalformedPayload,
}

impl fmt::Display for CryptoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::RngFailed => "CSPRNG failure",
            Self::InvalidKey => "invalid cryptographic key",
            Self::InvalidNonce => "invalid cryptographic nonce",
            Self::AeadAuthFailed => "AEAD authentication failed",
            Self::SignatureVerificationFailed => "signature verification failed",
            Self::MalformedPayload => "malformed cryptographic payload",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for CryptoError {}

/// Structured fail-closed error returned by [`FileAclEnforcer`] (`Copy`, zero raw strings).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AclEnforceError {
    /// `SystemRoot` environment variable was missing, relative, UNC, or contained control chars.
    InvalidSystemRoot,
    /// Required OS ACL utility (`whoami.exe` / `icacls.exe`) was absent or a reparse point.
    ToolMissing,
    /// OS ACL utility returned a non-zero exit code or malformed output.
    CommandFailed,
    /// Post-ACL verification failed to confirm owner-only full control without broad ACEs.
    VerificationFailed,
    /// Path guard rejected the target or utility ancestor path.
    PathGuard(PathGuardError),
    /// Coarse OS I/O error kind encountered while enforcing ACLs.
    Io(std::io::ErrorKind),
}

impl fmt::Display for AclEnforceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSystemRoot => f.write_str("invalid SystemRoot path for ACL enforcement"),
            Self::ToolMissing => f.write_str("required OS ACL tool missing or invalid"),
            Self::CommandFailed => f.write_str("OS ACL command execution failed"),
            Self::VerificationFailed => f.write_str("owner-only ACL post-verification failed"),
            Self::PathGuard(e) => write!(f, "ACL path guard error: {e}"),
            Self::Io(kind) => write!(f, "ACL I/O error: {kind:?}"),
        }
    }
}

impl std::error::Error for AclEnforceError {}

impl From<PathGuardError> for AclEnforceError {
    fn from(e: PathGuardError) -> Self {
        Self::PathGuard(e)
    }
}

/// Structured fail-closed error returned by process realization ports (`Copy`, zero raw strings).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProcessError {
    /// Launch permit was missing required invariants.
    InvalidPermit,
    /// Child process failed to spawn (`ErrorKind` only).
    SpawnFailed(std::io::ErrorKind),
    /// Child process exited unsuccessfully.
    ExitFailed,
    /// Owner-ACL enforcement failure.
    Acl(AclEnforceError),
}

impl fmt::Display for ProcessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPermit => f.write_str("invalid verified launch permit"),
            Self::SpawnFailed(kind) => write!(f, "process spawn failed: {kind:?}"),
            Self::ExitFailed => f.write_str("process exited with non-zero status"),
            Self::Acl(e) => write!(f, "process ACL error: {e}"),
        }
    }
}

impl std::error::Error for ProcessError {}

impl From<AclEnforceError> for ProcessError {
    fn from(e: AclEnforceError) -> Self {
        Self::Acl(e)
    }
}

/// Structured fail-closed error returned by loopback transport ports (`Copy`, zero raw strings).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NetError {
    /// Endpoint failed numeric loopback validation (`127.x.y.z` / `[::1]`, non-zero port).
    InvalidEndpoint,
    /// Loopback connection failed (`ErrorKind` only).
    ConnectFailed(std::io::ErrorKind),
    /// Loopback stream read/write failed (`ErrorKind` only).
    Io(std::io::ErrorKind),
    /// Cumulative turn wall-clock deadline expired.
    DeadlineExceeded,
    /// Caller lacked a valid egress permit.
    EgressDenied,
}

impl fmt::Display for NetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEndpoint => f.write_str("invalid loopback endpoint"),
            Self::ConnectFailed(kind) => write!(f, "loopback connect failed: {kind:?}"),
            Self::Io(kind) => write!(f, "loopback stream I/O error: {kind:?}"),
            Self::DeadlineExceeded => f.write_str("loopback turn deadline exceeded"),
            Self::EgressDenied => f.write_str("egress permit denied"),
        }
    }
}

impl std::error::Error for NetError {}

// ===================================================================
// Affine Enforcement Permits (`!Copy`, `!Clone`)
// ===================================================================

#[inline]
const fn junction_match_shape_valid(info: &JunctionMatchInfo) -> bool {
    info.reserved == 0
        && info.overlap_mask != 0
        && info.overlap_bits >= MIN_OVERLAP_BITS
        && info.link_energy_q7 > 0
        && (info.combined_tags.raw() & !POLICY_TAG_KNOWN_MASK) == 0
        && (info.combined_restrict & !RESTRICT_KNOWN_MASK) == 0
}

/// Affine (non-`Copy`, non-`Clone`) witness authorizing one verified local process launch.
///
/// Can only be minted by consuming an `Lv.1` [`Clearance<Commit, JunctionMatchInfo>`] free of
/// untrusted, ephemeral, secret, local-only, and egress-blocking markers via
/// [`Self::from_commit_clearance`].
///
/// 1. Affine move-only reuse is rejected (`E0382`):
///
/// ```compile_fail,E0382
/// use liminika_codec::VerifiedLaunchPermit;
///
/// fn consume(_: VerifiedLaunchPermit) {}
/// fn cannot_reuse(permit: VerifiedLaunchPermit) {
///     consume(permit);
///     consume(permit);
/// }
/// ```
///
/// 2. No raw constructor exists (`E0599`):
///
/// ```compile_fail,E0599
/// use liminika_codec::VerifiedLaunchPermit;
///
/// let _forged = VerifiedLaunchPermit::new(0x1234, 1);
/// ```
///
/// 3. Ephemeral `Action` clearance cannot mint a launch permit (`E0308`):
///
/// ```compile_fail,E0308
/// use liminika_codec::VerifiedLaunchPermit;
/// use liminika_kernel::JunctionMatchInfo;
/// use liminika_liminal::{Action, Clearance};
///
/// fn reject_action(c: Clearance<Action, JunctionMatchInfo>) {
///     let _ = VerifiedLaunchPermit::from_commit_clearance(c, 0x1234, 1);
/// }
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct VerifiedLaunchPermit {
    topology_crc32: u32,
    epoch: u32,
}

impl VerifiedLaunchPermit {
    /// Mints an affine launch permit by consuming an `Lv.1` [`Clearance<Commit, JunctionMatchInfo>`]
    /// and fail-closed validating `(topology_crc32, epoch)` plus every confinement/taint marker on
    /// [`JunctionMatchInfo`].
    ///
    /// Rejects zero `topology_crc32`, zero `epoch`, epoch-bound mismatch, malformed junction
    /// geometry, and any `UNTRUSTED_IN | SECRET | LOCAL_ONLY` tag or
    /// `EPHEMERAL | NO_EGRESS | LOCAL_ONLY` restriction bit.
    ///
    /// # Errors
    /// Returns [`ProcessError::InvalidPermit`] whenever any invariant fails.
    pub fn from_commit_clearance(
        clearance: Clearance<Commit, JunctionMatchInfo>,
        topology_crc32: u32,
        epoch: u32,
    ) -> Result<Self, ProcessError> {
        if topology_crc32 == 0 || epoch == 0 {
            return Err(ProcessError::InvalidPermit);
        }
        if let Some(bound) = clearance.bound_epoch()
            && bound.raw() != epoch
        {
            return Err(ProcessError::InvalidPermit);
        }
        let info = clearance.into_inner();
        let forbidden_tags = POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY;
        let forbidden_restrict = RESTRICT_EPHEMERAL | RESTRICT_NO_EGRESS | RESTRICT_LOCAL_ONLY;
        if !junction_match_shape_valid(&info)
            || info.combined_tags.has_any(forbidden_tags)
            || (info.combined_restrict & forbidden_restrict) != 0
        {
            return Err(ProcessError::InvalidPermit);
        }
        Ok(Self {
            topology_crc32,
            epoch,
        })
    }

    /// Returns the bound `topology_crc32`.
    #[inline(always)]
    #[must_use]
    pub const fn topology_crc32(&self) -> u32 {
        self.topology_crc32
    }

    /// Returns the bound logical epoch.
    #[inline(always)]
    #[must_use]
    pub const fn epoch(&self) -> u32 {
        self.epoch
    }
}

/// Maximum bounded extra connection attempts conserved inside a single turn-level [`EgressPermit`]
/// (1 primary + up to 8 bounded retries/rewinds = 9 max connections per `Clearance<Action>`).
const MAX_EGRESS_EXTRA_ATTEMPTS: u8 = 8;

/// Maximum bounded extra inference attempts conserved inside a [`LoopbackInferencePermit`]
/// (1 primary + up to 2 transient `429`/`503` retries = 3 max connections).
const MAX_CONFINED_INFERENCE_EXTRA_ATTEMPTS: u8 = 2;

/// Maximum bounded extra erase attempts conserved inside a [`LoopbackErasePermit`]
/// (1 primary dedicated-slot erase + at most 1 secondary mismatched-slot erase = 2 max calls).
const MAX_CONFINED_ERASE_EXTRA_ATTEMPTS: u8 = 1;

/// Affine (non-`Copy`, non-`Clone`) witness authorizing one loopback network egress operation.
///
/// Can only be minted by consuming an `Lv.1` [`Clearance<Action, JunctionMatchInfo>`] whose
/// [`JunctionMatchInfo`] carries zero secret, local-only, or egress-blocking markers via
/// [`Self::from_action_clearance`].
///
/// 1. Affine move-only reuse is rejected (`E0382`):
///
/// ```compile_fail,E0382
/// use liminika_codec::EgressPermit;
///
/// fn consume(_: EgressPermit) {}
/// fn cannot_reuse(p: EgressPermit) {
///     consume(p);
///     consume(p);
/// }
/// ```
///
/// 2. No raw constructor exists (`E0599`):
///
/// ```compile_fail,E0599
/// use liminika_codec::EgressPermit;
///
/// let _forged = EgressPermit::new(0x5678, true);
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct EgressPermit {
    topology_crc32: u32,
    public_only: bool,
    remaining_extra_attempts: u8,
}

impl EgressPermit {
    /// Mints an affine egress permit by consuming an `Lv.1` [`Clearance<Action, JunctionMatchInfo>`]
    /// and fail-closed verifying that `topology_crc32 != 0` and that [`JunctionMatchInfo`] carries
    /// zero `RESTRICT_NO_EGRESS`, `RESTRICT_LOCAL_ONLY`, `POLICY_TAG_LOCAL_ONLY`, or
    /// `POLICY_TAG_SECRET` bits.
    ///
    /// Prevents forging an external egress permit out of an internal-memory `Action` clearance.
    ///
    /// # Errors
    /// Returns [`NetError::EgressDenied`] whenever any invariant fails.
    pub fn from_action_clearance(
        clearance: Clearance<Action, JunctionMatchInfo>,
        topology_crc32: u32,
        public_only: bool,
    ) -> Result<Self, NetError> {
        if topology_crc32 == 0 {
            return Err(NetError::EgressDenied);
        }
        let info = clearance.into_inner();
        let forbidden_tags = POLICY_TAG_LOCAL_ONLY | POLICY_TAG_SECRET;
        if !junction_match_shape_valid(&info)
            || restrict_blocks_egress(info.combined_restrict)
            || info.combined_tags.has_any(forbidden_tags)
        {
            return Err(NetError::EgressDenied);
        }
        Ok(Self {
            topology_crc32,
            public_only,
            remaining_extra_attempts: MAX_EGRESS_EXTRA_ATTEMPTS,
        })
    }

    /// Returns the bound `topology_crc32`.
    #[inline(always)]
    #[must_use]
    pub const fn topology_crc32(&self) -> u32 {
        self.topology_crc32
    }

    /// Returns `true` when this permit authorizes strictly public-zone traffic.
    #[inline(always)]
    #[must_use]
    pub const fn is_public_only(&self) -> bool {
        self.public_only
    }

    /// Splits off one strictly single-use (`0`-retry leaf) [`EgressPermit`] from this turn's
    /// finite conserved attempt budget for a bounded retry or rewind attempt.
    ///
    /// Leaf permits return `None`, guaranteeing strict linear conservation (`<= 9` total
    /// connections per `Clearance<Action>`) with zero amplification.
    #[inline]
    #[must_use]
    pub fn take_retry_permit(&mut self) -> Option<Self> {
        if self.remaining_extra_attempts == 0 {
            return None;
        }
        self.remaining_extra_attempts -= 1;
        Some(Self {
            topology_crc32: self.topology_crc32,
            public_only: self.public_only,
            remaining_extra_attempts: 0,
        })
    }
}

/// Affine (non-`Copy`, non-`Clone`) witness authorizing strictly numeric-loopback confined
/// inference and its paired post-turn KV slot erase (`POST /slots/{id}?action=erase`).
///
/// Unlike [`EgressPermit`], this permit may be minted from a local confined `Action` clearance
/// carrying `POLICY_TAG_SECRET`, `POLICY_TAG_LOCAL_ONLY`, `RESTRICT_LOCAL_ONLY`, or
/// `RESTRICT_NO_EGRESS` (which block external egress while permitting local numeric-loopback
/// sidecar execution), while failing closed on zero `topology_crc32` or malformed
/// [`JunctionMatchInfo`]. It is a distinct Rust type and can never be substituted for
/// [`EgressPermit`].
///
/// 1. Affine move-only reuse is rejected (`E0382`):
///
/// ```compile_fail,E0382
/// use liminika_codec::LoopbackConfinedPermit;
///
/// fn consume(_: LoopbackConfinedPermit) {}
/// fn cannot_reuse(p: LoopbackConfinedPermit) {
///     consume(p);
///     consume(p);
/// }
/// ```
///
/// 2. No raw constructor exists (`E0599`):
///
/// ```compile_fail,E0599
/// use liminika_codec::LoopbackConfinedPermit;
///
/// let _forged = LoopbackConfinedPermit::new(0x5678);
/// ```
///
/// 3. Cannot be coerced or passed where a public [`EgressPermit`] is required (`E0308`):
///
/// ```compile_fail,E0308
/// use liminika_codec::{EgressPermit, LoopbackConfinedPermit};
///
/// fn require_public(_: EgressPermit) {}
/// fn reject_confined_as_public(p: LoopbackConfinedPermit) {
///     require_public(p);
/// }
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct LoopbackConfinedPermit {
    topology_crc32: u32,
}

impl LoopbackConfinedPermit {
    /// Mints an affine loopback-confined permit by consuming an `Lv.1`
    /// [`Clearance<Action, JunctionMatchInfo>`] and fail-closed verifying `topology_crc32 != 0`
    /// and valid, known-mask junction geometry.
    ///
    /// # Errors
    /// Returns [`NetError::EgressDenied`] whenever any invariant fails.
    pub fn from_action_clearance(
        clearance: Clearance<Action, JunctionMatchInfo>,
        topology_crc32: u32,
    ) -> Result<Self, NetError> {
        if topology_crc32 == 0 {
            return Err(NetError::EgressDenied);
        }
        let info = clearance.into_inner();
        if !junction_match_shape_valid(&info) {
            return Err(NetError::EgressDenied);
        }
        Ok(Self { topology_crc32 })
    }

    /// Returns the bound `topology_crc32`.
    #[inline(always)]
    #[must_use]
    pub const fn topology_crc32(&self) -> u32 {
        self.topology_crc32
    }

    /// Consumes this turn-level [`LoopbackConfinedPermit`] by value and splits it into two
    /// disjoint affine phase permits: one [`LoopbackInferencePermit`] for numeric-loopback
    /// inference and one [`LoopbackErasePermit`] for post-turn `/slots/{id}?action=erase` cleanup.
    ///
    /// Even if inference fails or disconnects mid-stream, the caller retains ownership of
    /// [`LoopbackErasePermit`] to run slot cleanup without ever re-borrowing or reusing a spent
    /// permit.
    #[inline]
    #[must_use]
    pub const fn split_for_turn(self) -> (LoopbackInferencePermit, LoopbackErasePermit) {
        let crc = self.topology_crc32;
        (
            LoopbackInferencePermit {
                topology_crc32: crc,
                remaining_extra_attempts: MAX_CONFINED_INFERENCE_EXTRA_ATTEMPTS,
            },
            LoopbackErasePermit {
                topology_crc32: crc,
                remaining_extra_attempts: MAX_CONFINED_ERASE_EXTRA_ATTEMPTS,
            },
        )
    }
}

/// Affine (non-`Copy`, non-`Clone`) phase permit authorizing confined numeric-loopback inference.
///
/// Can only be obtained by consuming a [`LoopbackConfinedPermit`] via
/// [`LoopbackConfinedPermit::split_for_turn`].
///
/// 1. Affine move-only reuse is rejected (`E0382`):
///
/// ```compile_fail,E0382
/// use liminika_codec::LoopbackInferencePermit;
///
/// fn consume(_: LoopbackInferencePermit) {}
/// fn cannot_reuse(p: LoopbackInferencePermit) {
///     consume(p);
///     consume(p);
/// }
/// ```
///
/// 2. Cannot be substituted for [`LoopbackErasePermit`] or [`EgressPermit`] (`E0308`):
///
/// ```compile_fail,E0308
/// use liminika_codec::{LoopbackErasePermit, LoopbackInferencePermit};
///
/// fn require_erase(_: LoopbackErasePermit) {}
/// fn reject_phase_swap(p: LoopbackInferencePermit) {
///     require_erase(p);
/// }
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct LoopbackInferencePermit {
    topology_crc32: u32,
    remaining_extra_attempts: u8,
}

impl LoopbackInferencePermit {
    /// Returns the bound `topology_crc32`.
    #[inline(always)]
    #[must_use]
    pub const fn topology_crc32(&self) -> u32 {
        self.topology_crc32
    }

    /// Splits off one strictly single-use (`0`-retry leaf) [`LoopbackInferencePermit`] for a
    /// bounded transient `429`/`503` retry attempt (`<= 3` total attempts per turn).
    #[inline]
    #[must_use]
    pub fn take_retry_permit(&mut self) -> Option<Self> {
        if self.remaining_extra_attempts == 0 {
            return None;
        }
        self.remaining_extra_attempts -= 1;
        Some(Self {
            topology_crc32: self.topology_crc32,
            remaining_extra_attempts: 0,
        })
    }
}

/// Affine (non-`Copy`, non-`Clone`) phase permit authorizing confined post-turn KV slot erase
/// (`POST /slots/{id}?action=erase`) strictly over numeric loopback.
///
/// Can only be obtained by consuming a [`LoopbackConfinedPermit`] via
/// [`LoopbackConfinedPermit::split_for_turn`].
///
/// 1. Affine move-only reuse is rejected (`E0382`):
///
/// ```compile_fail,E0382
/// use liminika_codec::LoopbackErasePermit;
///
/// fn consume(_: LoopbackErasePermit) {}
/// fn cannot_reuse(p: LoopbackErasePermit) {
///     consume(p);
///     consume(p);
/// }
/// ```
///
/// 2. Cannot be substituted for [`LoopbackInferencePermit`] or [`EgressPermit`] (`E0308`):
///
/// ```compile_fail,E0308
/// use liminika_codec::{LoopbackErasePermit, LoopbackInferencePermit};
///
/// fn require_infer(_: LoopbackInferencePermit) {}
/// fn reject_phase_swap(p: LoopbackErasePermit) {
///     require_infer(p);
/// }
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct LoopbackErasePermit {
    topology_crc32: u32,
    remaining_extra_attempts: u8,
}

impl LoopbackErasePermit {
    /// Returns the bound `topology_crc32`.
    #[inline(always)]
    #[must_use]
    pub const fn topology_crc32(&self) -> u32 {
        self.topology_crc32
    }

    /// Splits off one strictly single-use (`0`-retry leaf) [`LoopbackErasePermit`] when a
    /// server-assigned `observed_slot` differs from `dedicated_slot_id` and both slots require
    /// best-effort cleanup (`<= 2` total erase calls per turn).
    #[inline]
    #[must_use]
    pub fn take_secondary_erase_permit(&mut self) -> Option<Self> {
        if self.remaining_extra_attempts == 0 {
            return None;
        }
        self.remaining_extra_attempts -= 1;
        Some(Self {
            topology_crc32: self.topology_crc32,
            remaining_extra_attempts: 0,
        })
    }
}

// ===================================================================
// R1 Abstract Capability Ports
// ===================================================================

/// Entropy port supplying 128-bit temp-file nonces, 192-bit XChaCha20-Poly1305 AEAD nonces, and
/// 256-bit ephemeral DEK material (`platform/crypto` supplies OS CSPRNG; in-memory/WASM tests
/// supply [`CounterNonceSource`]).
pub trait TempNonceSource: Send + Sync {
    /// Produces a fresh 16-byte nonce.
    ///
    /// # Errors
    /// Returns [`CryptoError::RngFailed`] if entropy generation fails.
    fn next_nonce_16(&self) -> Result<[u8; 16], CryptoError>;

    /// Produces a fresh non-zero 24-byte nonce for XChaCha20-Poly1305 sealing.
    ///
    /// # Errors
    /// Returns [`CryptoError::RngFailed`] if entropy generation fails or yields all zeroes.
    fn next_nonce_24(&self) -> Result<[u8; 24], CryptoError>;

    /// Produces a fresh non-zero 32-byte random key (e.g., per-save DEK).
    ///
    /// # Errors
    /// Returns [`CryptoError::RngFailed`] if entropy generation fails or yields all zeroes.
    fn next_random_32(&self) -> Result<[u8; 32], CryptoError>;
}

/// Deterministic counter-based [`TempNonceSource`] for pure in-memory and WASM tests.
#[derive(Debug, Default)]
pub struct CounterNonceSource {
    counter: AtomicU64,
}

impl CounterNonceSource {
    /// Creates a deterministic counter nonce source starting at `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            counter: AtomicU64::new(seed),
        }
    }
}

impl TempNonceSource for CounterNonceSource {
    fn next_nonce_16(&self) -> Result<[u8; 16], CryptoError> {
        let seq = self.counter.fetch_add(1, Ordering::Relaxed);
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&seq.to_le_bytes());
        out[8..16].copy_from_slice(&(seq ^ 0xA5A5_5A5A_1357_2468).to_le_bytes());
        Ok(out)
    }

    fn next_nonce_24(&self) -> Result<[u8; 24], CryptoError> {
        let seq = self.counter.fetch_add(1, Ordering::Relaxed);
        let mut out = [0u8; 24];
        out[0..8].copy_from_slice(&seq.to_le_bytes());
        out[8..16].copy_from_slice(&(seq ^ 0xA5A5_5A5A_1357_2468).to_le_bytes());
        out[16..24].copy_from_slice(&(seq.wrapping_add(1) ^ 0x5A5A_A5A5_9BDF_ECA8).to_le_bytes());
        Ok(out)
    }

    fn next_random_32(&self) -> Result<[u8; 32], CryptoError> {
        let seq = self.counter.fetch_add(1, Ordering::Relaxed);
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&(seq.wrapping_add(0x1111_2222_3333_4444)).to_le_bytes());
        out[8..16].copy_from_slice(&(seq ^ 0xC3C3_3C3C_7654_3210).to_le_bytes());
        out[16..24].copy_from_slice(&(seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)).to_le_bytes());
        out[24..32].copy_from_slice(&(seq ^ 0xF0F0_0F0F_89AB_CDEF).to_le_bytes());
        Ok(out)
    }
}

/// Abstract OS owner-only ACL enforcement port (`platform/process` implements this on Windows via
/// System32 `whoami.exe` + `icacls.exe`, keeping `platform/fs` at `0 std::process` and `0 std::env`).
pub trait FileAclEnforcer: Send + Sync {
    /// Restricts `path` to owner-only full control and verifies no broad ACEs remain.
    ///
    /// # Errors
    /// Returns [`AclEnforceError`] if ACL enforcement or post-verification fails.
    fn enforce_owner_only(&self, path: &Path) -> Result<(), AclEnforceError>;

    /// Verifies fail-closed that `path` already has a protected, owner-only ACL with no inherited
    /// or non-owner ACEs.
    ///
    /// # Errors
    /// Returns [`AclEnforceError`] if `path` is a symlink/reparse point, has permissive or
    /// inherited ACEs, or verification fails.
    fn verify_owner_only(&self, path: &Path) -> Result<(), AclEnforceError>;
}

/// Abstract confined byte-slot storage port (`MemorySlotStore` for pure/WASM; `FsSlotStore` in
/// `platform/fs` for physical disk realization).
pub trait RawSlotStore: Send + Sync {
    /// Reads bounded bytes from confined relative path `rel_path`, returning `Ok(None)` when absent.
    ///
    /// # Errors
    /// Returns [`StorageError`] on path guard violation, byte-ceiling overflow, or I/O error.
    fn read_confined_slot(
        &self,
        rel_path: &str,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, StorageError>;

    /// Atomically writes `bytes` to confined relative path `rel_path`.
    ///
    /// When `owner_only` is `true`, implementations must apply owner-only permissions/ACLs before
    /// exposing the file.
    ///
    /// # Errors
    /// Returns [`StorageError`] on path guard violation, ACL failure, or I/O error.
    fn write_confined_slot_atomic(
        &self,
        rel_path: &str,
        bytes: &[u8],
        owner_only: bool,
    ) -> Result<(), StorageError>;

    /// Atomically creates a brand-new confined slot at `rel_path`, failing closed with
    /// [`StorageError::AlreadyExists`] if the target already exists (never overwriting).
    ///
    /// When `owner_only` is `true`, implementations must apply owner-only permissions/ACLs before
    /// publishing the file via atomic link/create-new.
    ///
    /// # Errors
    /// Returns [`StorageError`] on path guard violation, existing target (`AlreadyExists`), ACL
    /// failure, or I/O error.
    fn write_confined_slot_create_new(
        &self,
        rel_path: &str,
        bytes: &[u8],
        owner_only: bool,
    ) -> Result<(), StorageError>;

    /// Quarantines a corrupted slot at `rel_path` fail-closed (best-effort on missing slots).
    fn quarantine_corrupt(&self, rel_path: &str);

    /// Permanently deletes and scrubs a confined slot at `rel_path` (idempotent when absent).
    ///
    /// # Errors
    /// Returns [`StorageError`] on path guard violation, symlink/reparse point, or OS I/O error.
    fn delete_slot(&self, rel_path: &str) -> Result<(), StorageError>;

    /// Sweeps strictly matching orphan sibling temporary files (`.<target>.tmp.*` and
    /// `<target>.tmp`) belonging to confined relative path `rel_path`, returning the count removed.
    ///
    /// Must never follow symlinks or reparse points and must never touch sibling spaces sharing a
    /// bare name prefix (e.g., `alpha` vs `alpha_2` or `alpha_backup`).
    ///
    /// # Errors
    /// Returns [`StorageError`] on path guard violation, symlink/reparse point, or OS I/O error.
    fn sweep_orphan_temps(&self, rel_path: &str) -> Result<usize, StorageError>;
}

impl<T: RawSlotStore + ?Sized> RawSlotStore for std::sync::Arc<T> {
    fn read_confined_slot(
        &self,
        rel_path: &str,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, StorageError> {
        (**self).read_confined_slot(rel_path, max_bytes)
    }

    fn write_confined_slot_atomic(
        &self,
        rel_path: &str,
        bytes: &[u8],
        owner_only: bool,
    ) -> Result<(), StorageError> {
        (**self).write_confined_slot_atomic(rel_path, bytes, owner_only)
    }

    fn write_confined_slot_create_new(
        &self,
        rel_path: &str,
        bytes: &[u8],
        owner_only: bool,
    ) -> Result<(), StorageError> {
        (**self).write_confined_slot_create_new(rel_path, bytes, owner_only)
    }

    fn quarantine_corrupt(&self, rel_path: &str) {
        (**self).quarantine_corrupt(rel_path);
    }

    fn delete_slot(&self, rel_path: &str) -> Result<(), StorageError> {
        (**self).delete_slot(rel_path)
    }

    fn sweep_orphan_temps(&self, rel_path: &str) -> Result<usize, StorageError> {
        (**self).sweep_orphan_temps(rel_path)
    }
}

#[derive(Debug, Default)]
struct MemorySlotState {
    slots: BTreeMap<String, Vec<u8>>,
    slot_index: PathCollisionIndex,
    quarantined: BTreeMap<String, Vec<u8>>,
    quarantined_index: PathCollisionIndex,
}

/// Pure in-memory [`RawSlotStore`] (`0 std::fs`, WASM-compatible, zero-scrubs dropped slots).
#[derive(Debug, Default)]
pub struct MemorySlotStore {
    state: Mutex<MemorySlotState>,
}

impl MemorySlotStore {
    /// Creates an empty in-memory [`RawSlotStore`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of live stored slots.
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.state.lock().map_or(0, |s| s.slots.len())
    }

    /// Returns the number of quarantined corrupt slots.
    #[must_use]
    pub fn quarantined_count(&self) -> usize {
        self.state.lock().map_or(0, |s| s.quarantined.len())
    }
}

impl RawSlotStore for MemorySlotStore {
    fn read_confined_slot(
        &self,
        rel_path: &str,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, StorageError> {
        validate_archive_relative_path(rel_path)?;
        let guard = self
            .state
            .lock()
            .map_err(|_| StorageError::TransientIo(std::io::ErrorKind::Other))?;
        guard.slot_index.check_allows_upsert(rel_path)?;
        let Some(buf) = guard.slots.get(rel_path) else {
            return Ok(None);
        };
        if (buf.len() as u64) > max_bytes {
            return Err(StorageError::LimitExceeded);
        }
        Ok(Some(buf.clone()))
    }

    fn write_confined_slot_atomic(
        &self,
        rel_path: &str,
        bytes: &[u8],
        _owner_only: bool,
    ) -> Result<(), StorageError> {
        validate_archive_relative_path(rel_path)?;
        let mut guard = self
            .state
            .lock()
            .map_err(|_| StorageError::TransientIo(std::io::ErrorKind::Other))?;
        guard.slot_index.upsert(rel_path)?;
        if let Some(mut prev) = guard.slots.insert(rel_path.to_string(), bytes.to_vec()) {
            scrub_vec_capacity(&mut prev);
        }
        Ok(())
    }

    fn write_confined_slot_create_new(
        &self,
        rel_path: &str,
        bytes: &[u8],
        _owner_only: bool,
    ) -> Result<(), StorageError> {
        validate_archive_relative_path(rel_path)?;
        let mut guard = self
            .state
            .lock()
            .map_err(|_| StorageError::TransientIo(std::io::ErrorKind::Other))?;
        guard.slot_index.check_allows_upsert(rel_path)?;
        if guard.slots.contains_key(rel_path) {
            return Err(StorageError::AlreadyExists);
        }
        guard.slot_index.upsert(rel_path)?;
        guard.slots.insert(rel_path.to_string(), bytes.to_vec());
        Ok(())
    }

    fn quarantine_corrupt(&self, rel_path: &str) {
        if validate_archive_relative_path(rel_path).is_err() {
            return;
        }
        if let Ok(mut guard) = self.state.lock() {
            if guard.slot_index.check_allows_upsert(rel_path).is_err()
                || guard
                    .quarantined_index
                    .check_allows_upsert(rel_path)
                    .is_err()
            {
                return;
            }
            if let Some(raw) = guard.slots.remove(rel_path) {
                let _ = guard.slot_index.remove(rel_path);
                let _ = guard.quarantined_index.upsert(rel_path);
                if let Some(mut prev_q) = guard.quarantined.insert(rel_path.to_string(), raw) {
                    scrub_vec_capacity(&mut prev_q);
                }
            }
        }
    }

    fn delete_slot(&self, rel_path: &str) -> Result<(), StorageError> {
        validate_archive_relative_path(rel_path)?;
        let mut guard = self
            .state
            .lock()
            .map_err(|_| StorageError::TransientIo(std::io::ErrorKind::Other))?;
        guard.slot_index.check_allows_upsert(rel_path)?;
        guard.quarantined_index.check_allows_upsert(rel_path)?;
        if let Some(mut old) = guard.slots.remove(rel_path) {
            scrub_vec_capacity(&mut old);
            let _ = guard.slot_index.remove(rel_path);
        }
        if let Some(mut old_q) = guard.quarantined.remove(rel_path) {
            scrub_vec_capacity(&mut old_q);
            let _ = guard.quarantined_index.remove(rel_path);
        }
        Ok(())
    }

    fn sweep_orphan_temps(&self, rel_path: &str) -> Result<usize, StorageError> {
        validate_archive_relative_path(rel_path)?;
        let (target_dir, target_name) = match rel_path.rsplit_once('/') {
            Some((dir, name)) => (dir, name),
            None => ("", rel_path),
        };
        let mut guard = self
            .state
            .lock()
            .map_err(|_| StorageError::TransientIo(std::io::ErrorKind::Other))?;
        let matching: Vec<String> = guard
            .slots
            .keys()
            .filter(|key| {
                let (key_dir, key_name) = match key.rsplit_once('/') {
                    Some((dir, name)) => (dir, name),
                    None => ("", key.as_str()),
                };
                key_dir == target_dir && is_orphan_temp_for_target(key_name, target_name)
            })
            .cloned()
            .collect();
        let removed = matching.len();
        for key in matching {
            if let Some(mut old) = guard.slots.remove(&key) {
                scrub_vec_capacity(&mut old);
            }
            let _ = guard.slot_index.remove(&key);
        }
        Ok(removed)
    }
}

impl Drop for MemorySlotStore {
    fn drop(&mut self) {
        if let Ok(state) = self.state.get_mut() {
            for buf in state.slots.values_mut() {
                scrub_vec_capacity(buf);
            }
            state.slots.clear();
            for buf in state.quarantined.values_mut() {
                scrub_vec_capacity(buf);
            }
            state.quarantined.clear();
        }
    }
}

/// Cryptographic digest and XChaCha20-Poly1305 AEAD seal port (`platform/crypto` provides audited
/// BLAKE3 and XChaCha20-Poly1305).
pub trait StateSealCipher: Send + Sync {
    /// Computes a 32-byte digest over contiguous `data`.
    fn digest(&self, algo: HashAlgorithm, data: &[u8]) -> [u8; 32];

    /// Computes a 32-byte digest over an ordered sequence of byte slices.
    fn digest_chunks(&self, algo: HashAlgorithm, chunks: &[&[u8]]) -> [u8; 32];

    /// Encrypts `buffer` in place under XChaCha20-Poly1305 using 256-bit `key`, 192-bit `nonce`,
    /// and associated data `aad`, returning the 16-byte detached authentication tag.
    ///
    /// Implementations must reject all-zero keys (`InvalidKey`) and all-zero nonces
    /// (`InvalidNonce`), and scrub `buffer` on error.
    ///
    /// # Errors
    /// Returns [`CryptoError`] on invalid key/nonce or AEAD failure.
    fn seal_aead_in_place(
        &self,
        key: &[u8; 32],
        nonce: &[u8; 24],
        aad: &[u8],
        buffer: &mut [u8],
    ) -> Result<[u8; 16], CryptoError>;

    /// Authenticates and decrypts `buffer` in place under XChaCha20-Poly1305 using 256-bit `key`,
    /// 192-bit `nonce`, associated data `aad`, and 16-byte detached `tag`.
    ///
    /// Implementations MUST zero-scrub `buffer` whenever authentication fails.
    ///
    /// # Errors
    /// Returns [`CryptoError`] on invalid key/nonce or tag authentication failure.
    fn open_aead_in_place(
        &self,
        key: &[u8; 32],
        nonce: &[u8; 24],
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8; 16],
    ) -> Result<(), CryptoError>;
}

/// Cryptographic signature verification port (`platform/crypto` provides Ed25519 `verify_strict`)
/// using scheme-tagged bounded byte slices (`MAX_PUBLIC_KEY_BYTES`, `MAX_SIGNATURE_BYTES`).
pub trait SignatureVerifier: Send + Sync {
    /// Validates a raw verifying public key slice under `scheme` (rejecting wrong lengths,
    /// invalid points, and weak keys).
    ///
    /// # Errors
    /// Returns [`CryptoError::InvalidKey`] if the key is malformed, wrong length, or weak.
    fn validate_public_key(&self, scheme: SigScheme, pubkey: &[u8]) -> Result<(), CryptoError>;

    /// Strictly verifies a detached signature slice over `message` against `pubkey` under
    /// `scheme`.
    ///
    /// # Errors
    /// Returns [`CryptoError::InvalidKey`], [`CryptoError::MalformedPayload`], or
    /// [`CryptoError::SignatureVerificationFailed`].
    fn verify_strict(
        &self,
        scheme: SigScheme,
        pubkey: &[u8],
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), CryptoError>;
}

/// Scheme-tagged signing key port producing detached signature bytes without exposing raw secret
/// seed material (`len <= MAX_SIGNATURE_BYTES`).
pub trait SigningKeyPort: Send + Sync {
    /// Returns the signature scheme pinned to this signing key.
    fn scheme(&self) -> SigScheme;

    /// Returns the paired verifying public key slice (`len <= MAX_PUBLIC_KEY_BYTES`).
    fn verifying_key_bytes(&self) -> &[u8];

    /// Signs `message`, returning the detached signature bytes (`len == self.scheme().signature_len()`).
    ///
    /// # Errors
    /// Returns [`CryptoError`] if signing fails.
    fn sign_message(&self, message: &[u8]) -> Result<Vec<u8>, CryptoError>;
}

/// Constant-time 32-byte equality helper (`0` external deps, branchless with `black_box` barrier).
#[inline]
#[must_use]
pub(crate) fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    let mut i = 0usize;
    while i < 32 {
        diff |= core::hint::black_box(a[i] ^ b[i]);
        i += 1;
    }
    core::hint::black_box(diff) == 0
}

/// Constant-time all-zero check for 32-byte cryptographic keys (`0` external deps).
#[inline]
#[must_use]
pub(crate) fn ct_is_zero_32(a: &[u8; 32]) -> bool {
    ct_eq_32(a, &[0u8; 32])
}

/// Move-only, zero-scrubbing 256-bit Key Encryption Key (KEK) for Per-File Slot Seal (`EA-04`).
///
/// Rejects degenerate all-zero keys fail-closed and never exposes raw key getters outside
/// `liminika-codec`.
///
/// ```compile_fail,E0382
/// use liminika_codec::SlotKek;
///
/// fn consume(_: SlotKek) {}
/// fn cannot_reuse(k: SlotKek) {
///     consume(k);
///     consume(k);
/// }
/// ```
pub struct SlotKek {
    bytes: [u8; 32],
}

impl SlotKek {
    /// Constructs a [`SlotKek`] from raw 32-byte key material and unconditionally zeroes the
    /// caller-owned `raw` buffer in place on both `Ok` and `Err` paths (preventing stack residue).
    ///
    /// # Errors
    /// Returns [`CryptoError::InvalidKey`] when all 32 bytes are zero.
    pub fn from_bytes_zeroizing(raw: &mut [u8; 32]) -> Result<Self, CryptoError> {
        if ct_is_zero_32(raw) {
            scrub_bytes(raw);
            return Err(CryptoError::InvalidKey);
        }
        let kek = Self { bytes: *raw };
        scrub_bytes(raw);
        Ok(kek)
    }

    #[inline(always)]
    pub(crate) const fn as_bytes(&self) -> &[u8; 32] {
        &self.bytes
    }

    #[inline]
    pub(crate) fn ct_eq(&self, other: &Self) -> bool {
        ct_eq_32(&self.bytes, &other.bytes)
    }
}

impl Drop for SlotKek {
    fn drop(&mut self) {
        scrub_bytes(&mut self.bytes);
    }
}

/// Abstract Key Encryption Key (KEK) provider port for Per-File Slot Seal (`KeyWrap[0]` Primary
/// Device KEK and optional `KeyWrap[1]` Recovery Portable KEK).
pub trait KeyProvider: Send + Sync {
    /// Returns the Primary Device KEK (`KeyWrap[0]`), or `None` during Recovery-only boot.
    fn primary_kek(&self) -> Option<&SlotKek>;

    /// Returns the optional Recovery Portable KEK (`KeyWrap[1]`).
    fn recovery_kek(&self) -> Option<&SlotKek>;
}

/// Move-only in-memory [`KeyProvider`] holding a Primary Device KEK and/or Recovery Portable KEK
/// (`EA-04` verified wrapper).
pub struct SlotKeyRing {
    primary: Option<SlotKek>,
    recovery: Option<SlotKek>,
}

impl SlotKeyRing {
    /// Constructs a normal-mode [`SlotKeyRing`] with a mandatory Primary Device KEK and an optional
    /// distinct Recovery Portable KEK.
    ///
    /// # Errors
    /// Returns [`CryptoError::InvalidKey`] if `recovery` equals `primary` (enforcing key
    /// separation).
    pub fn new(primary: SlotKek, recovery: Option<SlotKek>) -> Result<Self, CryptoError> {
        if let Some(ref rec) = recovery
            && primary.ct_eq(rec)
        {
            return Err(CryptoError::InvalidKey);
        }
        Ok(Self {
            primary: Some(primary),
            recovery,
        })
    }

    /// Constructs a Recovery-only [`SlotKeyRing`] (`primary_kek() == None`) for read-only recovery
    /// boots and human-witnessed key rotation.
    #[must_use]
    pub const fn recovery_only(recovery: SlotKek) -> Self {
        Self {
            primary: None,
            recovery: Some(recovery),
        }
    }
}

impl KeyProvider for SlotKeyRing {
    #[inline(always)]
    fn primary_kek(&self) -> Option<&SlotKek> {
        self.primary.as_ref()
    }

    #[inline(always)]
    fn recovery_kek(&self) -> Option<&SlotKek> {
        self.recovery.as_ref()
    }
}

/// Optional Level-2 deterministic replay blob storage port (active `R1` contract).
pub trait LocalBlobStore: Send + Sync {
    /// Stores an opaque sealed replay blob under `key`.
    ///
    /// # Errors
    /// Returns [`StorageError`] on path guard violation or backing-store failure.
    fn put_blob(&self, key: &str, bytes: &[u8]) -> Result<(), StorageError>;

    /// Loads a bounded replay blob for `key`, returning `Ok(None)` when absent.
    ///
    /// # Errors
    /// Returns [`StorageError`] on path guard violation, ceiling overflow, or I/O failure.
    fn get_blob(&self, key: &str, max_bytes: u64) -> Result<Option<Vec<u8>>, StorageError>;

    /// Deletes and scrubs a replay blob for `key`.
    ///
    /// # Errors
    /// Returns [`StorageError`] on path guard violation or I/O failure.
    fn delete_blob(&self, key: &str) -> Result<(), StorageError>;
}

/// Pure in-memory [`LocalBlobStore`] implementation for offline tests and WASM runtimes.
#[derive(Debug, Default)]
pub struct MemoryBlobStore {
    inner: MemorySlotStore,
}

impl MemoryBlobStore {
    /// Creates an empty in-memory [`LocalBlobStore`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl LocalBlobStore for MemoryBlobStore {
    fn put_blob(&self, key: &str, bytes: &[u8]) -> Result<(), StorageError> {
        self.inner.write_confined_slot_atomic(key, bytes, true)
    }

    fn get_blob(&self, key: &str, max_bytes: u64) -> Result<Option<Vec<u8>>, StorageError> {
        self.inner.read_confined_slot(key, max_bytes)
    }

    fn delete_blob(&self, key: &str) -> Result<(), StorageError> {
        self.inner.delete_slot(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_slot_and_blob_stores_enforce_path_guard_limits_and_quarantine() {
        let store = MemorySlotStore::new();
        assert!(matches!(
            store.write_confined_slot_atomic("../escape.bin", b"x", true),
            Err(StorageError::PathGuard(_))
        ));
        store
            .write_confined_slot_atomic("slots/a.lmnkl", b"0123456789", true)
            .expect("write slot");
        assert_eq!(store.slot_count(), 1);
        assert_eq!(
            store.read_confined_slot("slots/a.lmnkl", 16).unwrap(),
            Some(b"0123456789".to_vec())
        );
        assert!(matches!(
            store.read_confined_slot("slots/a.lmnkl", 4),
            Err(StorageError::LimitExceeded)
        ));
        store.quarantine_corrupt("slots/a.lmnkl");
        assert_eq!(store.slot_count(), 0);
        assert_eq!(store.quarantined_count(), 1);
        // Case-folding collision against quarantined entry fails closed on delete_slot.
        assert!(matches!(
            store.delete_slot("slots/A.lmnkl"),
            Err(StorageError::PathGuard(_))
        ));
        assert_eq!(store.quarantined_count(), 1);
        // Exact-case delete_slot removes and scrubs quarantined residue as well.
        store
            .delete_slot("slots/a.lmnkl")
            .expect("delete scrubs quarantined slot");
        assert_eq!(store.quarantined_count(), 0);

        // Overwriting an existing quarantined slot scrubs the older quarantined payload cleanly.
        store
            .write_confined_slot_atomic("slots/b.lmnkl", b"first-corrupt", true)
            .expect("write b1");
        store.quarantine_corrupt("slots/b.lmnkl");
        store
            .write_confined_slot_atomic("slots/b.lmnkl", b"second-corrupt", true)
            .expect("write b2");
        store.quarantine_corrupt("slots/b.lmnkl");
        assert_eq!(store.quarantined_count(), 1);
        store.delete_slot("slots/b.lmnkl").expect("delete b");
        assert_eq!(store.quarantined_count(), 0);

        let blobs = MemoryBlobStore::new();
        blobs.put_blob("replay/b0.bin", b"sealed").expect("put");
        assert_eq!(
            blobs.get_blob("replay/b0.bin", 32).unwrap(),
            Some(b"sealed".to_vec())
        );
        blobs.delete_blob("replay/b0.bin").expect("delete");
        assert_eq!(blobs.get_blob("replay/b0.bin", 32).unwrap(), None);
    }

    #[test]
    fn port_error_enums_and_permits_fire_and_format_cleanly() {
        let nonce_src = CounterNonceSource::new(1);
        let n1 = nonce_src.next_nonce_16().expect("n1");
        let n2 = nonce_src.next_nonce_16().expect("n2");
        assert_ne!(n1, n2);
        let n24_a = nonce_src.next_nonce_24().expect("n24_a");
        let n24_b = nonce_src.next_nonce_24().expect("n24_b");
        assert_ne!(n24_a, [0u8; 24]);
        assert_ne!(n24_a, n24_b);
        let k32_a = nonce_src.next_random_32().expect("k32_a");
        let k32_b = nonce_src.next_random_32().expect("k32_b");
        assert_ne!(k32_a, [0u8; 32]);
        assert_ne!(k32_a, k32_b);

        // SlotKek and SlotKeyRing reject zero keys, zeroize caller buffers, and reject aliasing.
        let mut zero_raw = [0u8; 32];
        assert!(matches!(
            SlotKek::from_bytes_zeroizing(&mut zero_raw),
            Err(CryptoError::InvalidKey)
        ));
        assert_eq!(zero_raw, [0u8; 32]);
        let mut pk1_raw = [0x11u8; 32];
        let pk1 = SlotKek::from_bytes_zeroizing(&mut pk1_raw).expect("pk1");
        assert_eq!(pk1_raw, [0u8; 32]);
        let mut pk1_dup_raw = [0x11u8; 32];
        let pk1_dup = SlotKek::from_bytes_zeroizing(&mut pk1_dup_raw).expect("pk1_dup");
        assert_eq!(pk1_dup_raw, [0u8; 32]);
        assert!(matches!(
            SlotKeyRing::new(pk1, Some(pk1_dup)),
            Err(CryptoError::InvalidKey)
        ));
        let mut pk2_raw = [0x22u8; 32];
        let mut rk2_raw = [0x33u8; 32];
        let pk2 = SlotKek::from_bytes_zeroizing(&mut pk2_raw).expect("pk2");
        let rk2 = SlotKek::from_bytes_zeroizing(&mut rk2_raw).expect("rk2");
        let ring = SlotKeyRing::new(pk2, Some(rk2)).expect("distinct ring");
        assert!(ring.primary_kek().is_some());
        assert!(ring.recovery_kek().is_some());
        let mut rec_raw = [0x44u8; 32];
        let rec_only =
            SlotKeyRing::recovery_only(SlotKek::from_bytes_zeroizing(&mut rec_raw).expect("rec"));
        assert_eq!(rec_raw, [0u8; 32]);
        assert!(rec_only.primary_kek().is_none());
        assert!(rec_only.recovery_kek().is_some());

        // MemorySlotStore::write_confined_slot_create_new fails closed on duplicate.
        let mem = MemorySlotStore::new();
        mem.write_confined_slot_create_new("slots/new.a.lmnkl", b"first", true)
            .expect("create_new first");
        assert_eq!(
            mem.write_confined_slot_create_new("slots/new.a.lmnkl", b"second", true),
            Err(StorageError::AlreadyExists)
        );
        assert_eq!(
            mem.read_confined_slot("slots/new.a.lmnkl", 32).unwrap(),
            Some(b"first".to_vec())
        );

        let step_clearances = |tags: liminika_liminal::PolicyTag, restrict: u8, epoch: u32| {
            let mut topo = liminika_kernel::SpaceTopology::empty();
            topo.port_count = 2;
            topo.lane_count = 1;
            topo.ports[0] =
                liminika_kernel::PortSpec::new(tags, restrict, liminika_kernel::PORT_ROLE_ANCHOR);
            topo.ports[1] = liminika_kernel::PortSpec::new(liminika_liminal::PolicyTag::NONE, 0, 0);
            topo.lanes[0] = liminika_kernel::LaneSpec::new(
                0b11,
                0b10,
                64,
                liminika_kernel::LANE_FLAG_BYPASS_OK,
            );
            topo.recompute_masks();
            let policy = liminika_kernel::KernelPolicy {
                bound_spec: liminika_kernel::PhysicalBoundSpec::new(26_000, 1_000, 2, 16, 40),
                residual: liminika_kernel::ResidualPolicy::new(
                    liminika_kernel::KernelMode::Strict,
                    2,
                    8,
                    0,
                ),
                contact_lens: liminika_kernel::ContactLens::open(0x1122_3344, 0),
                junction_policy: liminika_kernel::JunctionPolicy::with_egress_triad(),
                step_budget_limit: 8,
            };
            let mut state = liminika_kernel::KernelState::new(0, 0);
            state.epoch_id = liminika_liminal::LogicalEpoch::new(epoch.wrapping_sub(1));
            let mut input = liminika_kernel::KernelInput::empty();
            input.scope = liminika_liminal::ScopeFrame::from_masks(liminika_liminal::ScopeMasks {
                focal: 0b11,
                read: 0b11,
                write: 0,
            });
            input.observations[0] = liminika_liminal::PortObservation {
                locality_sig: 0x1122_3344,
                lacuna_code: liminika_liminal::LACUNA_CODE_EXTERIOR,
                conflict_q7: 64,
                confidence_q7: liminika_liminal::Q7_MAX,
                ..liminika_liminal::PortObservation::unobserved()
            };
            input.observations[1] = liminika_liminal::PortObservation {
                locality_sig: 0x1122_3344,
                lacuna_code: liminika_liminal::LACUNA_CODE_EXTERIOR,
                conflict_q7: 64,
                confidence_q7: liminika_liminal::Q7_MAX,
                ..liminika_liminal::PortObservation::unobserved()
            };
            let mut dec = liminika_kernel::step_kernel(&topo, &policy, &mut state, &input);
            (dec.take_action_clearance(), dec.take_commit_clearance())
        };

        // Positive control: clean Commit clearance mints VerifiedLaunchPermit; clean Action
        // clearance mints EgressPermit.
        let (action_opt, commit_opt) = step_clearances(liminika_liminal::PolicyTag::NONE, 0, 7);
        let commit_c = commit_opt.expect("clean commit clearance");
        let launch = VerifiedLaunchPermit::from_commit_clearance(commit_c, 0x1234, 7)
            .expect("valid launch permit");
        assert_eq!(launch.topology_crc32(), 0x1234);
        assert_eq!(launch.epoch(), 7);

        let action_c = action_opt.expect("clean action clearance");
        let mut permit = EgressPermit::from_action_clearance(action_c, 0x5678, true)
            .expect("valid egress permit");
        assert_eq!(permit.topology_crc32(), 0x5678);
        assert!(permit.is_public_only());
        // Linear retry budget conservation: exactly MAX_EGRESS_EXTRA_ATTEMPTS leaves, each 0-retry.
        for _ in 0..MAX_EGRESS_EXTRA_ATTEMPTS {
            let mut leaf = permit.take_retry_permit().expect("egress retry leaf");
            assert_eq!(leaf.topology_crc32(), 0x5678);
            assert!(leaf.is_public_only());
            assert!(leaf.take_retry_permit().is_none());
        }
        assert!(permit.take_retry_permit().is_none());

        // Negative controls: zero CRC32, zero epoch, mismatched bound_epoch, and tainted internal
        // clearances (SECRET / LOCAL_ONLY / RESTRICT_NO_EGRESS / RESTRICT_LOCAL_ONLY) MUST fail
        // closed so internal clearances can never forge egress or launch permits.
        let (act_zero_crc, com_zero_crc) = step_clearances(liminika_liminal::PolicyTag::NONE, 0, 7);
        assert_eq!(
            EgressPermit::from_action_clearance(act_zero_crc.unwrap(), 0, true).unwrap_err(),
            NetError::EgressDenied
        );
        assert_eq!(
            VerifiedLaunchPermit::from_commit_clearance(com_zero_crc.unwrap(), 0, 7).unwrap_err(),
            ProcessError::InvalidPermit
        );
        let (_, com_zero_epoch) = step_clearances(liminika_liminal::PolicyTag::NONE, 0, 7);
        assert_eq!(
            VerifiedLaunchPermit::from_commit_clearance(com_zero_epoch.unwrap(), 0x1234, 0)
                .unwrap_err(),
            ProcessError::InvalidPermit
        );
        let (_, com_mismatch_epoch) = step_clearances(liminika_liminal::PolicyTag::NONE, 0, 7);
        assert_eq!(
            VerifiedLaunchPermit::from_commit_clearance(com_mismatch_epoch.unwrap(), 0x1234, 8)
                .unwrap_err(),
            ProcessError::InvalidPermit
        );

        for (bad_tag, bad_restrict) in [
            (liminika_liminal::PolicyTag::NONE, RESTRICT_NO_EGRESS),
            (liminika_liminal::PolicyTag::NONE, RESTRICT_LOCAL_ONLY),
            (liminika_liminal::PolicyTag::new(POLICY_TAG_LOCAL_ONLY), 0),
            (liminika_liminal::PolicyTag::new(POLICY_TAG_SECRET), 0),
        ] {
            let (forged_action, forged_commit) = step_clearances(bad_tag, bad_restrict, 7);
            assert_eq!(
                EgressPermit::from_action_clearance(
                    forged_action
                        .expect("internal memory action clearance exists without egress sink"),
                    0x5678,
                    true,
                )
                .unwrap_err(),
                NetError::EgressDenied
            );
            assert_eq!(
                VerifiedLaunchPermit::from_commit_clearance(
                    forged_commit
                        .expect("internal memory commit clearance exists without egress sink"),
                    0x1234,
                    7,
                )
                .unwrap_err(),
                ProcessError::InvalidPermit
            );
        }

        // LoopbackConfinedPermit admits real confined-zone clearances (`LOCAL_ONLY | NO_EGRESS |
        // SECRET`) while still rejecting `topology_crc32 == 0` fail-closed.
        let (confined_act, _) = step_clearances(
            liminika_liminal::PolicyTag::new(POLICY_TAG_SECRET | POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            7,
        );
        let confined_permit =
            LoopbackConfinedPermit::from_action_clearance(confined_act.unwrap(), 0x5678)
                .expect("confined action clearance mints LoopbackConfinedPermit");
        assert_eq!(confined_permit.topology_crc32(), 0x5678);
        // split_for_turn() yields disjoint inference (2 extra retries) and erase (1 secondary)
        // permits whose leaves cannot amplify further.
        let (mut inf_permit, mut erase_permit) = confined_permit.split_for_turn();
        assert_eq!(inf_permit.topology_crc32(), 0x5678);
        assert_eq!(erase_permit.topology_crc32(), 0x5678);
        for _ in 0..MAX_CONFINED_INFERENCE_EXTRA_ATTEMPTS {
            let mut leaf = inf_permit
                .take_retry_permit()
                .expect("confined inference retry leaf");
            assert_eq!(leaf.topology_crc32(), 0x5678);
            assert!(leaf.take_retry_permit().is_none());
        }
        assert!(inf_permit.take_retry_permit().is_none());
        for _ in 0..MAX_CONFINED_ERASE_EXTRA_ATTEMPTS {
            let mut leaf = erase_permit
                .take_secondary_erase_permit()
                .expect("secondary erase leaf");
            assert_eq!(leaf.topology_crc32(), 0x5678);
            assert!(leaf.take_secondary_erase_permit().is_none());
        }
        assert!(erase_permit.take_secondary_erase_permit().is_none());
        let (confined_zero_crc, _) = step_clearances(
            liminika_liminal::PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
            RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS,
            7,
        );
        assert_eq!(
            LoopbackConfinedPermit::from_action_clearance(confined_zero_crc.unwrap(), 0)
                .unwrap_err(),
            NetError::EgressDenied
        );

        let storage_errs = [
            StorageError::TransientIo(std::io::ErrorKind::NotFound),
            StorageError::IntegrityUndefined(IntegrityFailureKind::ContentHashMismatch),
            StorageError::PathGuard(PathGuardError::EmptyPath),
            StorageError::AlreadyExists,
            StorageError::LimitExceeded,
            StorageError::EphemeralPersistDenied,
            StorageError::Acl(AclEnforceError::VerificationFailed),
        ];
        for err in storage_errs {
            assert!(!err.to_string().is_empty());
        }
        let crypto_errs = [
            CryptoError::RngFailed,
            CryptoError::InvalidKey,
            CryptoError::InvalidNonce,
            CryptoError::AeadAuthFailed,
            CryptoError::SignatureVerificationFailed,
            CryptoError::MalformedPayload,
        ];
        for err in crypto_errs {
            assert!(!err.to_string().is_empty());
        }
        let proc_errs = [
            ProcessError::InvalidPermit,
            ProcessError::SpawnFailed(std::io::ErrorKind::NotFound),
            ProcessError::ExitFailed,
            ProcessError::Acl(AclEnforceError::ToolMissing),
        ];
        for err in proc_errs {
            assert!(!err.to_string().is_empty());
        }
        let acl_errs = [
            AclEnforceError::InvalidSystemRoot,
            AclEnforceError::ToolMissing,
            AclEnforceError::CommandFailed,
            AclEnforceError::VerificationFailed,
            AclEnforceError::PathGuard(PathGuardError::EmptyPath),
            AclEnforceError::Io(std::io::ErrorKind::PermissionDenied),
        ];
        for err in acl_errs {
            assert!(!err.to_string().is_empty());
        }
        let net_errs = [
            NetError::InvalidEndpoint,
            NetError::ConnectFailed(std::io::ErrorKind::ConnectionRefused),
            NetError::Io(std::io::ErrorKind::TimedOut),
            NetError::DeadlineExceeded,
            NetError::EgressDenied,
        ];
        for err in net_errs {
            assert!(!err.to_string().is_empty());
        }
    }
}
