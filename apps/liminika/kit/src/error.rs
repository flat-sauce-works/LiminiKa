// name: apps/liminika/kit/src/error.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Strict `Copy`, zero-`String` security-boundary error type for `liminika-kit` (governed by
//! Axiom `EA-04-1`).

use std::fmt;

#[cfg(feature = "llama")]
use liminika_llama::LlamaClientError;
use liminika_runtime::{
    BroadcastError, IntegrityError, IntegrityFailureKind, LmnkPackageError, NetError,
    PathGuardError, ProcessError, RetainedStoreError, RuntimeError, SlotRecoveryAction,
    SlotSealError, SpecCompileError, SpecCompileFailure, StorageError, TraceCodecError,
    VerifyError,
};
use liminika_shadow::{ShadowBridgeError, ShadowSearchError};

use crate::environment::EnvironmentError;
use crate::gateway::GatewayError;

/// Sanitized, strictly `Copy`, zero-`String` error returned across all `liminika-kit`
/// workflow facades (`EA-04` monitored; zero host paths, secrets, or raw text payloads).
///
/// Marked `#[non_exhaustive]` so optional feature-gated variants such as `#[cfg(feature = "llama")]`
/// `KitError::Llama` remain strictly SemVer-additive for external callers.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KitError {
    /// Filesystem path guard rejected an input, output, or confined relative path.
    PathGuard(PathGuardError),
    /// Sanitized OS I/O error kind.
    Io(std::io::ErrorKind),
    /// Input file exceeded the hard byte ceiling for its artifact class.
    FileLimitExceeded,
    /// Blueprint source file was not valid UTF-8.
    InvalidUtf8,
    /// Refused to overwrite an existing target file without explicit overwrite permission.
    AlreadyExists,
    /// Two output paths (e.g., signing seed and public key) resolved to the same identity.
    DistinctPathsRequired,
    /// Target path did not carry the required `.lmnk` blueprint extension.
    InvalidBlueprintExtension,
    /// `.lmnk 1.0` specification parsing, compilation, or static graph audit failed.
    Compile(SpecCompileFailure),
    /// `.lmnkp` package packing, framing, or verification failed.
    Package(LmnkPackageError),
    /// Cryptographic key, digest, or signature verification failed.
    Integrity(IntegrityError),
    /// Confined physical slot store operation failed.
    Storage(StorageError),
    /// Per-File Slot Seal (`LMSL`) read, write, heal, rotation, export, or import failed.
    SlotSeal(SlotSealError),
    /// Runtime session execution or residency control failed.
    Runtime(RuntimeError),
    /// Irreversible `PublicOnly` broadcast lockout or graph-binding check failed.
    Broadcast(BroadcastError),
    /// Level-1 `LMNK` or Level-2 `LMSR` trace/replay codec operation failed.
    TraceCodec(TraceCodecError),
    /// Domain-agnostic `4^d` folded retained store (`.lmnkb` / `LMSN`) operation failed.
    Retained(RetainedStoreError),
    /// Offline deterministic Replay or `Verify` engine operation failed.
    Verify(VerifyError),
    /// Loopback egress permit validation or socket transport failed.
    Net(NetError),
    /// Verified child-process launch permit validation or spawn failed.
    Process(ProcessError),
    /// Pluggable inbound gateway security policy, protocol framing, or port error.
    Gateway(GatewayError),
    /// Autonomous `Shadow` search, lane mediation, partition, or budget error.
    Shadow(ShadowSearchError),
    /// Autonomous `Shadow` single-commit runtime bridge error.
    ShadowBridge(ShadowBridgeError),
    /// Portable environment or `lmnk.conf` resolution error.
    Environment(EnvironmentError),
    /// Local loopback inference client operation failed (`feature = "llama"`).
    #[cfg(feature = "llama")]
    Llama(LlamaClientError),
}

impl KitError {
    /// Returns the coarse caller-actionable [`SlotRecoveryAction`] when this error originated from
    /// Per-File Slot Seal (`Some(...)` for [`KitError::SlotSeal`], `None` otherwise).
    #[inline]
    #[must_use]
    pub const fn slot_recovery_action(&self) -> Option<SlotRecoveryAction> {
        match self {
            Self::SlotSeal(err) => Some(err.recovery_action()),
            _ => None,
        }
    }

    /// Maps a [`StorageError`] from `platform/fs` into a sanitized [`KitError`].
    #[must_use]
    pub const fn from_local_storage(err: StorageError) -> Self {
        match err {
            StorageError::PathGuard(pg) => Self::PathGuard(pg),
            StorageError::LimitExceeded => Self::FileLimitExceeded,
            StorageError::AlreadyExists => Self::AlreadyExists,
            StorageError::IntegrityUndefined(IntegrityFailureKind::RngFailed) => {
                Self::Integrity(IntegrityError::RngFailed)
            }
            StorageError::Acl(e) => Self::Storage(StorageError::Acl(e)),
            StorageError::TransientIo(kind) => Self::Io(kind),
            other => Self::Storage(other),
        }
    }

    /// Maps a [`StorageError`] during key-file I/O into [`IntegrityError`].
    #[must_use]
    pub const fn map_storage_for_key(err: StorageError) -> IntegrityError {
        match err {
            StorageError::PathGuard(pg) => IntegrityError::PathGuard(pg),
            StorageError::LimitExceeded => IntegrityError::InvalidKey,
            StorageError::IntegrityUndefined(IntegrityFailureKind::RngFailed) => {
                IntegrityError::RngFailed
            }
            StorageError::IntegrityUndefined(_) | StorageError::EphemeralPersistDenied => {
                IntegrityError::MalformedPayload
            }
            StorageError::AlreadyExists => IntegrityError::Io(std::io::ErrorKind::AlreadyExists),
            StorageError::Acl(e) => IntegrityError::Acl(e),
            StorageError::TransientIo(kind) => IntegrityError::Io(kind),
            _ => IntegrityError::MalformedPayload,
        }
    }
}

impl fmt::Display for KitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PathGuard(e) => write!(f, "path guard rejected path: {e}"),
            Self::Io(kind) => write!(f, "I/O error ({kind:?})"),
            Self::FileLimitExceeded => f.write_str("input file exceeded maximum byte ceiling"),
            Self::InvalidUtf8 => f.write_str("blueprint source file is not valid UTF-8"),
            Self::AlreadyExists => {
                f.write_str("refusing to overwrite existing target file without overwrite flag")
            }
            Self::DistinctPathsRequired => {
                f.write_str("secret and public output paths must refer to distinct files")
            }
            Self::InvalidBlueprintExtension => {
                write!(
                    f,
                    "blueprint output path must use `.{}` extension",
                    liminika_runtime::EXT_BLUEPRINT
                )
            }
            Self::Compile(e) => write!(f, "{e}"),
            Self::Package(e) => write!(f, "{e}"),
            Self::Integrity(e) => write!(f, "{e}"),
            Self::Storage(e) => write!(f, "{e}"),
            Self::SlotSeal(e) => write!(f, "{e}"),
            Self::Runtime(e) => write!(f, "{e}"),
            Self::Broadcast(e) => write!(f, "{e}"),
            Self::TraceCodec(e) => write!(f, "{e}"),
            Self::Retained(e) => write!(f, "{e}"),
            Self::Verify(e) => write!(f, "{e}"),
            Self::Net(e) => write!(f, "{e}"),
            Self::Process(e) => write!(f, "{e}"),
            Self::Gateway(e) => write!(f, "{e}"),
            Self::Shadow(e) => write!(f, "{e}"),
            Self::ShadowBridge(e) => write!(f, "{e}"),
            Self::Environment(e) => write!(f, "{e}"),
            #[cfg(feature = "llama")]
            Self::Llama(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for KitError {}

impl From<PathGuardError> for KitError {
    fn from(e: PathGuardError) -> Self {
        Self::PathGuard(e)
    }
}

impl From<SpecCompileFailure> for KitError {
    fn from(e: SpecCompileFailure) -> Self {
        Self::Compile(e)
    }
}

impl From<SpecCompileError> for KitError {
    fn from(e: SpecCompileError) -> Self {
        Self::Compile(SpecCompileFailure::from(e))
    }
}

impl From<LmnkPackageError> for KitError {
    fn from(e: LmnkPackageError) -> Self {
        Self::Package(e)
    }
}

impl From<IntegrityError> for KitError {
    fn from(e: IntegrityError) -> Self {
        Self::Integrity(e)
    }
}

impl From<StorageError> for KitError {
    fn from(e: StorageError) -> Self {
        Self::from_local_storage(e)
    }
}

impl From<SlotSealError> for KitError {
    fn from(e: SlotSealError) -> Self {
        Self::SlotSeal(e)
    }
}

impl From<RuntimeError> for KitError {
    fn from(e: RuntimeError) -> Self {
        Self::Runtime(e)
    }
}

impl From<BroadcastError> for KitError {
    fn from(e: BroadcastError) -> Self {
        Self::Broadcast(e)
    }
}

impl From<TraceCodecError> for KitError {
    fn from(e: TraceCodecError) -> Self {
        Self::TraceCodec(e)
    }
}

impl From<RetainedStoreError> for KitError {
    fn from(e: RetainedStoreError) -> Self {
        Self::Retained(e)
    }
}

impl From<VerifyError> for KitError {
    fn from(e: VerifyError) -> Self {
        Self::Verify(e)
    }
}

impl From<NetError> for KitError {
    fn from(e: NetError) -> Self {
        Self::Net(e)
    }
}

impl From<ProcessError> for KitError {
    fn from(e: ProcessError) -> Self {
        Self::Process(e)
    }
}

impl From<GatewayError> for KitError {
    fn from(e: GatewayError) -> Self {
        Self::Gateway(e)
    }
}

impl From<ShadowSearchError> for KitError {
    fn from(e: ShadowSearchError) -> Self {
        Self::Shadow(e)
    }
}

impl From<ShadowBridgeError> for KitError {
    fn from(e: ShadowBridgeError) -> Self {
        Self::ShadowBridge(e)
    }
}

impl From<EnvironmentError> for KitError {
    fn from(e: EnvironmentError) -> Self {
        Self::Environment(e)
    }
}

#[cfg(feature = "llama")]
impl From<LlamaClientError> for KitError {
    fn from(e: LlamaClientError) -> Self {
        Self::Llama(e)
    }
}
