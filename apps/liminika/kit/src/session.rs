// name: apps/liminika/kit/src/session.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Blueprint compilation, `.lmnkp` package workflows, Ed25519 keygen, bounded BLAKE3
//! hashing, and persistent [`liminika_runtime::Runtime`] session bootstrap (`0 std::fs`,
//! `0 std::env`, `0 unsafe`).

#[cfg(feature = "native")]
use std::path::Path;
use std::sync::Arc;

#[cfg(feature = "native")]
use liminika_platform_crypto::{
    AuditedCryptoProvider, OsNonceSource, SigningKeyPair, validate_verifying_key_slice,
};
#[cfg(feature = "native")]
use liminika_platform_fs::{
    are_distinct_output_paths, ensure_local_output_creatable, read_bounded_file,
    read_confined_bounded_file, read_secret_seed_into, validate_local_output_path,
    write_atomic_local_file, write_atomic_secret_seed_checked,
};
#[cfg(all(feature = "native", windows))]
use liminika_platform_process::WindowsSystem32AclEnforcer;
use liminika_runtime::{
    Action, AeadCipherPort, Clearance, DecayUnitSec, DigestPort, EgressPermit, GraphBlueprint,
    IntegrityError, IntegrityPolicy, JunctionMatchInfo, LoopbackConfinedPermit, PersistenceMode,
    PublicSealReport, RawSlotStore, Runtime, SEAL_SCHEME_XCHACHA20_POLY1305, SealedSlotPipeline,
    SignatureVerifierPort, SigningKeyPort, SlotSealError, TempNonceSource, WallClockSec,
    verify_lmnkp_bytes_with_port, verify_lmnkp_public_seal,
};
#[cfg(feature = "native")]
use liminika_runtime::{
    EXT_BLUEPRINT, HashScheme, LMNKP_MAX_PACKAGE_BYTES, LmnkPackageError, MAX_PUBLIC_KEY_BYTES,
    SpaceId, SpecCompileError, StorageError, TopologyGraph, VerifiedPackage, VerifyingPublicKey,
    compile_spec_to_blueprint, default_runtime_bounds, default_runtime_residual, digest_to_hex,
    find_host_path_fragment, pack_lmnk_with_loader_and_port, scrub_vec_capacity,
    verify_lmnkp_with_port,
};
#[cfg(feature = "native")]
use liminika_spec::{LMNK_SPEC_MAX_INPUT_BYTES, parse_and_validate_lmnk};

use crate::error::KitError;
#[cfg(feature = "native")]
use crate::slot_seal::open_fs_slot_store;
use crate::slot_seal::open_sealed_pipeline_with_ports;

/// Upper byte bound enforced when reading a `.lmnk` source file (`1 MiB`).
#[cfg(feature = "native")]
const MAX_LMNK_READ_BYTES: u64 = LMNK_SPEC_MAX_INPUT_BYTES as u64;

/// Upper byte bound enforced when reading key files (`4 KiB`, PQ-ready `>= MAX_PUBLIC_KEY_BYTES`).
#[cfg(feature = "native")]
const MAX_KEY_FILE_BYTES: u64 = 4_096;

#[cfg(feature = "native")]
const _: () = {
    assert!(MAX_KEY_FILE_BYTES >= MAX_PUBLIC_KEY_BYTES as u64);
};

/// Result of checking and auditing a `.lmnk 1.0` blueprint file.
#[cfg(feature = "native")]
#[derive(Debug)]
pub struct CheckedBlueprint {
    /// Sanitized host-path-free logical file label.
    pub rel_label: String,
    /// Number of declared immutable resources in the blueprint.
    pub resource_count: usize,
    /// Compiled [`GraphBlueprint`] SSOT.
    pub blueprint: GraphBlueprint,
    /// Audited CSR [`TopologyGraph`].
    pub graph: Arc<TopologyGraph>,
    /// Number of portable spaces (`!is_local_only`).
    pub portable_count: usize,
    /// Number of local/confined spaces (`is_local_only`).
    pub local_count: usize,
}

/// Parameters for packing a `.lmnk 1.0` blueprint into a 64B-aligned Store-ZIP `.lmnkp` package.
#[cfg(feature = "native")]
pub struct PackBlueprintOptions<'a> {
    /// Input `.lmnk` blueprint path.
    pub input: &'a Path,
    /// Output `.lmnkp` package path.
    pub output: &'a Path,
    /// Strip `local_only` subtrees and `.lmnkl` bindings before packing.
    pub detach_local: bool,
    /// Cryptographic digest scheme (`HashScheme::Blake3`).
    pub hash: HashScheme,
    /// Optional raw 32-byte Ed25519 signing seed path.
    pub sign_key_path: Option<&'a Path>,
    /// Optional resource resolution root directory (defaults to input parent directory).
    pub asset_root_override: Option<&'a Path>,
}

/// Sanitized summary emitted after packing a `.lmnkp` package.
#[cfg(feature = "native")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackSummary {
    /// Sanitized host-path-free input blueprint label.
    pub input_label: String,
    /// Sanitized host-path-free output package label.
    pub output_label: String,
    /// Number of bytes written to the output `.lmnkp` file.
    pub bytes_written: usize,
    /// Digest scheme recorded in `integrity.lmnkhash`.
    pub hash: HashScheme,
    /// Whether an Ed25519 signature was attached.
    pub signed: bool,
    /// Whether local/confined subtrees were detached.
    pub detach_local: bool,
}

/// Sanitized summary emitted after verifying a `.lmnkp` package on disk.
#[cfg(feature = "native")]
#[derive(Debug)]
pub struct VerifiedPackageSummary {
    /// Sanitized host-path-free package label.
    pub target_label: String,
    /// Authenticated [`VerifiedPackage`].
    pub verified: VerifiedPackage,
    /// Number of audited spaces in the package blueprint.
    pub spaces_count: usize,
    /// Structural `public_base_crc32` of the audited blueprint.
    pub public_base_crc32: u32,
    /// Lowercase 64-character hex BLAKE3 digest.
    pub digest_hex: String,
}

/// Sanitized summary emitted after generating an Ed25519 keypair on disk.
#[cfg(feature = "native")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeygenSummary {
    /// Sanitized host-path-free secret key filename label.
    pub secret_label: String,
    /// Sanitized host-path-free public key filename label.
    pub public_label: String,
    /// Lowercase 64-character hex verifying public key.
    pub pubkey_hex: String,
    /// Whether overwrite mode was enabled.
    pub overwritten: bool,
}

/// Sanitized summary emitted after writing a starter `.lmnk 1.0` blueprint on disk.
#[cfg(feature = "native")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InitBlueprintSummary {
    /// Sanitized host-path-free target blueprint label.
    pub target_label: String,
    /// Number of UTF-8 bytes written.
    pub bytes_written: usize,
    /// Number of declared spaces in the validated starter blueprint.
    pub spaces_count: usize,
    /// Whether overwrite mode was enabled.
    pub overwritten: bool,
}

/// Extracts a host-path-free basename label from `path`, falling back to `fallback`.
#[cfg(feature = "native")]
#[must_use]
pub fn sanitized_logical_name(path: &Path, fallback: &str) -> String {
    let candidate = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| {
            !s.is_empty()
                && *s != "."
                && *s != ".."
                && !s.contains('/')
                && !s.contains('\\')
                && !s.contains(':')
                && !s.chars().any(char::is_control)
                && find_host_path_fragment(s).is_none()
        })
        .unwrap_or(fallback);
    candidate.to_string()
}

/// Extracts a sanitized `.lmnk` logical file label for `path`.
#[cfg(feature = "native")]
#[must_use]
pub fn blueprint_rel_label(path: &Path) -> String {
    sanitized_logical_name(path, "source.lmnk")
}

/// Reads a bounded `.lmnk` source file from disk via `platform/fs` (rejecting symlinks and
/// files exceeding `1 MiB`).
///
/// # Errors
/// Returns [`KitError::PathGuard`], [`KitError::FileLimitExceeded`], [`KitError::InvalidUtf8`],
/// or [`KitError::Io`].
#[cfg(feature = "native")]
pub fn read_lmnk_file(path: &Path) -> Result<String, KitError> {
    let buf = read_bounded_file(path, MAX_LMNK_READ_BYTES)?;
    String::from_utf8(buf).map_err(|_| KitError::InvalidUtf8)
}

/// Reads a bounded `.lmnkp` package file from disk via `platform/fs`.
///
/// # Errors
/// Returns [`KitError::PathGuard`], [`KitError::Package`], or [`KitError::Io`].
#[cfg(feature = "native")]
pub fn read_lmnkp_file(path: &Path) -> Result<Vec<u8>, KitError> {
    read_bounded_file(path, LMNKP_MAX_PACKAGE_BYTES as u64).map_err(|err| match err {
        StorageError::PathGuard(pg) => KitError::PathGuard(pg),
        StorageError::LimitExceeded => KitError::Package(LmnkPackageError::LimitExceeded),
        other => KitError::from_local_storage(other),
    })
}

/// Loads an Ed25519 [`SigningKeyPair`] from disk with owner-only ACL verification on Windows
/// and deterministic temporary-buffer zeroization.
///
/// # Errors
/// Returns [`KitError::Integrity`] on path guard, ACL, key-length, or weak-seed failure.
#[cfg(feature = "native")]
pub fn load_signing_key_file(path: &Path) -> Result<SigningKeyPair, KitError> {
    let mut raw = Vec::new();
    #[cfg(windows)]
    let res = {
        let acl_enforcer = WindowsSystem32AclEnforcer::new();
        read_secret_seed_into(path, MAX_KEY_FILE_BYTES, &mut raw, &acl_enforcer)
    };
    #[cfg(not(windows))]
    let res = read_secret_seed_into(path, MAX_KEY_FILE_BYTES, &mut raw);
    let key = match res {
        Ok(()) => SigningKeyPair::from_seed_slice(&raw),
        Err(err) => Err(KitError::map_storage_for_key(err)),
    };
    scrub_vec_capacity(&mut raw);
    key.map_err(KitError::Integrity)
}

/// Loads and validates a 32-byte Ed25519 [`VerifyingPublicKey`] from disk.
///
/// # Errors
/// Returns [`KitError::Integrity`] on path guard, limit, or invalid public-key bytes.
#[cfg(feature = "native")]
pub fn load_verifying_key_file(path: &Path) -> Result<VerifyingPublicKey, KitError> {
    let buf = read_bounded_file(path, MAX_KEY_FILE_BYTES).map_err(KitError::map_storage_for_key)?;
    validate_verifying_key_slice(&buf).map_err(KitError::Integrity)
}

/// Reads, parses, compiles, and statically audits a `.lmnk 1.0` blueprint file.
///
/// # Errors
/// Returns [`KitError`] on file I/O, UTF-8, `.lmnk` parsing, or `TopologyGraph` audit failure.
#[cfg(feature = "native")]
pub fn check_blueprint_file(
    input: &Path,
    detach_local: bool,
) -> Result<CheckedBlueprint, KitError> {
    let raw = read_lmnk_file(input)?;
    let parsed = parse_and_validate_lmnk(&raw).map_err(SpecCompileError::from)?;
    let doc = if detach_local {
        parsed.detach_local()
    } else {
        parsed
    };
    let rel_label = blueprint_rel_label(input);
    let blueprint = compile_spec_to_blueprint(
        &doc,
        &rel_label,
        default_runtime_bounds(),
        default_runtime_residual(),
    )?;
    let graph = TopologyGraph::from_blueprint(&blueprint).map_err(SpecCompileError::from)?;

    let local_count = (0..graph.len())
        .filter(|&i| {
            graph
                .node(SpaceId(i as u32))
                .is_some_and(|n| n.is_local_only)
        })
        .count();
    let portable_count = graph.len().saturating_sub(local_count);

    Ok(CheckedBlueprint {
        rel_label,
        resource_count: doc.resources.len(),
        blueprint,
        graph,
        portable_count,
        local_count,
    })
}

/// Packs a `.lmnk 1.0` blueprint file and optional confined resources into an atomic 64B-aligned
/// Store-ZIP `.lmnkp` package on disk.
///
/// # Errors
/// Returns [`KitError`] on path guard, blueprint compilation, resource confinement, signing key,
/// or atomic write failure.
#[cfg(feature = "native")]
pub fn pack_blueprint_file(opts: &PackBlueprintOptions<'_>) -> Result<PackSummary, KitError> {
    let raw = read_lmnk_file(opts.input)?;
    validate_local_output_path(opts.output)?;

    let signing_key = match opts.sign_key_path {
        Some(kp_path) => Some(load_signing_key_file(kp_path)?),
        None => None,
    };

    let inferred_root: Option<&Path> = match opts.asset_root_override {
        Some(dir) => Some(dir),
        None => opts
            .input
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .or(Some(Path::new("."))),
    };

    let key_ref: Option<&dyn SigningKeyPort> =
        signing_key.as_ref().map(|k| k as &dyn SigningKeyPort);
    let pkg_bytes = pack_lmnk_with_loader_and_port(
        &raw,
        opts.detach_local,
        opts.hash,
        &AuditedCryptoProvider,
        key_ref,
        |_res_name, res_path, remaining_budget| {
            let root = inferred_root.ok_or(LmnkPackageError::Io)?;
            match read_confined_bounded_file(root, res_path, remaining_budget as u64) {
                Ok(Some((_, raw_bytes))) => Ok(raw_bytes),
                Ok(None) => Err(LmnkPackageError::Io),
                Err(StorageError::PathGuard(pg)) => Err(LmnkPackageError::from(pg)),
                Err(StorageError::LimitExceeded) => Err(LmnkPackageError::LimitExceeded),
                Err(_) => Err(LmnkPackageError::Io),
            }
        },
    )?;

    write_atomic_local_file(opts.output, &pkg_bytes, true, &OsNonceSource)?;

    Ok(PackSummary {
        input_label: blueprint_rel_label(opts.input),
        output_label: sanitized_logical_name(opts.output, "package.lmnkp"),
        bytes_written: pkg_bytes.len(),
        hash: opts.hash,
        signed: signing_key.is_some(),
        detach_local: opts.detach_local,
    })
}

/// Verifies a `.lmnkp` package file fail-closed (64B Store-ZIP framing, BLAKE3 digest, optional
/// Ed25519 signature, resources, and `AuditedBlueprint`).
///
/// # Errors
/// Returns [`KitError`] on path guard, key loading, cryptographic integrity, or blueprint audit
/// failure.
#[cfg(feature = "native")]
pub fn verify_package_file(
    input: &Path,
    pubkey_path: Option<&Path>,
) -> Result<VerifiedPackageSummary, KitError> {
    let bytes = read_lmnkp_file(input)?;
    let policy = match pubkey_path {
        Some(pk_path) => IntegrityPolicy::RequireSignature(load_verifying_key_file(pk_path)?),
        None => IntegrityPolicy::RequireContentHash,
    };
    let verified = verify_lmnkp_with_port(
        bytes,
        &policy,
        &AuditedCryptoProvider,
        &AuditedCryptoProvider,
    )?;
    let (_bp, audited) =
        verified.rebuild_audited_blueprint(default_runtime_bounds(), default_runtime_residual())?;
    let digest_hex = digest_to_hex(verified.integrity.computed_hash.as_slice());

    Ok(VerifiedPackageSummary {
        target_label: sanitized_logical_name(input, "package.lmnkp"),
        verified,
        spaces_count: audited.len(),
        public_base_crc32: audited.public_base_crc32(),
        digest_hex,
    })
}

/// Verifies raw `.lmnkp` package bytes via caller-supplied cryptographic ports and audits the
/// public distribution seal strictly through [`liminika_runtime::verify_lmnkp_public_seal`]
/// (WASM-compatible).
///
/// # Errors
/// Returns [`KitError::Package`] on framing, digest/signature, or spec validation failure.
pub fn verify_package_public_seal_bytes_with_ports(
    bytes: &[u8],
    policy: &IntegrityPolicy,
    digest: &dyn DigestPort,
    verifier: &dyn SignatureVerifierPort,
) -> Result<PublicSealReport, KitError> {
    let verified = verify_lmnkp_bytes_with_port(bytes, policy, digest, verifier)?;
    Ok(verify_lmnkp_public_seal(&verified))
}

/// Verifies raw `.lmnkp` package bytes via `platform/crypto` and audits the public distribution
/// seal strictly through [`liminika_runtime::verify_lmnkp_public_seal`] (`feature = "native"`).
///
/// # Errors
/// Returns [`KitError::Package`] on framing, digest/signature, or spec validation failure.
#[cfg(feature = "native")]
pub fn verify_package_public_seal_bytes(
    bytes: &[u8],
    policy: &IntegrityPolicy,
) -> Result<PublicSealReport, KitError> {
    verify_package_public_seal_bytes_with_ports(
        bytes,
        policy,
        &AuditedCryptoProvider,
        &AuditedCryptoProvider,
    )
}

/// Generates a CSPRNG Ed25519 signing seed and verifying public key pair atomically on disk,
/// enforcing distinct output identities and owner-only permissions on the secret seed.
///
/// # Errors
/// Returns [`KitError`] on aliased paths, path guard violations, existing files without `force`,
/// RNG failure, ACL enforcement failure, or atomic write error.
#[cfg(feature = "native")]
pub fn generate_signing_keypair_files(
    secret_out: &Path,
    public_out: &Path,
    force: bool,
) -> Result<KeygenSummary, KitError> {
    validate_local_output_path(secret_out)?;
    validate_local_output_path(public_out)?;
    if !are_distinct_output_paths(secret_out, public_out)? {
        return Err(KitError::DistinctPathsRequired);
    }
    ensure_local_output_creatable(secret_out, force)?;
    ensure_local_output_creatable(public_out, force)?;

    let kp = SigningKeyPair::generate()?;
    let nonce_src = OsNonceSource::new();
    #[cfg(windows)]
    let acl_enforcer = WindowsSystem32AclEnforcer::new();
    kp.save_via(|seed| {
        #[cfg(windows)]
        {
            write_atomic_secret_seed_checked(secret_out, seed, force, &nonce_src, &acl_enforcer)
                .map_err(KitError::map_storage_for_key)
        }
        #[cfg(not(windows))]
        {
            write_atomic_secret_seed_checked(secret_out, seed, force, &nonce_src)
                .map_err(KitError::map_storage_for_key)
        }
    })?;

    let pk = kp.verifying_key();
    write_atomic_local_file(public_out, pk.as_slice(), force, &nonce_src)
        .map_err(KitError::map_storage_for_key)?;

    Ok(KeygenSummary {
        secret_label: sanitized_logical_name(secret_out, "secret.key"),
        public_label: sanitized_logical_name(public_out, "public.pub"),
        pubkey_hex: digest_to_hex(pk.as_slice()),
        overwritten: force,
    })
}

/// Validates and atomically writes a starter `.lmnk 1.0` blueprint file to `output`.
///
/// # Errors
/// Returns [`KitError`] on invalid extension, path guard rejection, spec validation error,
/// existing file without `force`, or atomic write failure.
#[cfg(feature = "native")]
pub fn write_starter_blueprint_file(
    output: &Path,
    content: &str,
    force: bool,
) -> Result<InitBlueprintSummary, KitError> {
    validate_local_output_path(output)?;
    let has_lmnk_ext = output
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(EXT_BLUEPRINT));
    if !has_lmnk_ext {
        return Err(KitError::InvalidBlueprintExtension);
    }
    let parsed = parse_and_validate_lmnk(content).map_err(SpecCompileError::from)?;
    write_atomic_local_file(output, content.as_bytes(), force, &OsNonceSource)?;

    Ok(InitBlueprintSummary {
        target_label: blueprint_rel_label(output),
        bytes_written: content.len(),
        spaces_count: parsed.spaces.len(),
        overwritten: force,
    })
}

/// Computes the canonical 32-byte BLAKE3 digest of a bounded regular file (`<= LMNKP_MAX_PACKAGE_BYTES`),
/// rejecting symlinks, reparse points, and directories fail-closed.
///
/// # Errors
/// Returns [`KitError::PathGuard`], [`KitError::FileLimitExceeded`], or [`KitError::Io`].
#[cfg(feature = "native")]
pub fn hash_bounded_file_blake3(input: &Path) -> Result<[u8; 32], KitError> {
    let bytes = read_bounded_file(input, LMNKP_MAX_PACKAGE_BYTES as u64)?;
    let mut out = [0u8; 32];
    AuditedCryptoProvider
        .digest_chunks(HashScheme::Blake3, &[&bytes], &mut out)
        .map_err(|_| KitError::Io(std::io::ErrorKind::InvalidData))?;
    Ok(out)
}

/// Mints a single-use [`EgressPermit`] strictly by consuming an authentic caller-provided `Lv.1`
/// [`Clearance<Action, JunctionMatchInfo>`] (rejecting `SECRET` / `LOCAL_ONLY` / `NO_EGRESS` /
/// zero `topology_crc32` fail-closed; `0` OS I/O, `0` LLM deps, WASM-compatible).
///
/// # Errors
/// Returns [`KitError::Net`] (`EgressDenied`) when clearance validation fails.
pub fn mint_verified_egress_permit(
    clearance: Clearance<Action, JunctionMatchInfo>,
    topology_crc32: u32,
    public_only: bool,
) -> Result<EgressPermit, KitError> {
    Ok(EgressPermit::from_action_clearance(
        clearance,
        topology_crc32,
        public_only,
    )?)
}

/// Mints a single-use [`LoopbackConfinedPermit`] strictly by consuming an authentic caller-provided
/// `Lv.1` [`Clearance<Action, JunctionMatchInfo>`] (admitting local confined clearances carrying
/// `SECRET`, `LOCAL_ONLY`, `RESTRICT_LOCAL_ONLY`, or `RESTRICT_NO_EGRESS` while rejecting
/// malformed junction info or zero `topology_crc32` fail-closed; `0` OS I/O, `0` LLM deps,
/// WASM-compatible).
///
/// # Errors
/// Returns [`KitError::Net`] (`EgressDenied`) when clearance validation fails.
pub fn mint_verified_confined_loopback_permit(
    clearance: Clearance<Action, JunctionMatchInfo>,
    topology_crc32: u32,
) -> Result<LoopbackConfinedPermit, KitError> {
    Ok(LoopbackConfinedPermit::from_action_clearance(
        clearance,
        topology_crc32,
    )?)
}

/// Runtime paging, wall-clock, and slot-seal integrity parameters for
/// [`open_persistent_runtime_session_with_ports`] (`0` OS I/O, WASM-compatible).
///
/// Integrity policy, signing key, and minimum seal scheme members are sealed private so callers
/// cannot bypass non-downgrade validation (rejecting [`IntegrityPolicy::AllowUnsigned`] and
/// `min_seal_scheme == 0` fail-closed):
///
/// ```compile_fail,E0451
/// use liminika_kit::PersistentRuntimeOptions;
/// use liminika_runtime::{DecayUnitSec, IntegrityPolicy, WallClockSec};
///
/// let _ = PersistentRuntimeOptions {
///     lru_capacity: 8,
///     default_decay_unit: DecayUnitSec::new(60),
///     start_unix_sec: WallClockSec::new(1_700_000_000),
///     integrity_policy: IntegrityPolicy::AllowUnsigned,
///     signing_key: None,
///     min_seal_scheme: 0,
/// };
/// ```
pub struct PersistentRuntimeOptions {
    /// Maximum resident space count in the runtime LRU pager.
    pub lru_capacity: usize,
    /// Default decay interval unit in seconds.
    pub default_decay_unit: DecayUnitSec,
    /// Initial wall-clock timestamp in Unix seconds.
    pub start_unix_sec: WallClockSec,
    integrity_policy: IntegrityPolicy,
    signing_key: Option<Box<dyn SigningKeyPort>>,
    min_seal_scheme: u16,
}

impl PersistentRuntimeOptions {
    /// Constructs default fail-closed persistent runtime options
    /// (`IntegrityPolicy::RequireContentHash`, `min_seal_scheme = 1`, unsigned writes).
    #[must_use]
    pub fn new(
        lru_capacity: usize,
        default_decay_unit: DecayUnitSec,
        start_unix_sec: WallClockSec,
    ) -> Self {
        Self {
            lru_capacity,
            default_decay_unit,
            start_unix_sec,
            integrity_policy: IntegrityPolicy::RequireContentHash,
            signing_key: None,
            min_seal_scheme: SEAL_SCHEME_XCHACHA20_POLY1305,
        }
    }

    /// Configures the [`IntegrityPolicy`] enforced on persisted slot loads, rejecting any
    /// downgrade to [`IntegrityPolicy::AllowUnsigned`] fail-closed.
    ///
    /// # Errors
    /// Returns [`KitError::Integrity`] (`PolicyRequirementUnmet`) when `policy` is
    /// [`IntegrityPolicy::AllowUnsigned`].
    pub fn with_integrity_policy(mut self, policy: IntegrityPolicy) -> Result<Self, KitError> {
        if matches!(policy, IntegrityPolicy::AllowUnsigned) {
            return Err(KitError::Integrity(IntegrityError::PolicyRequirementUnmet));
        }
        self.integrity_policy = policy;
        Ok(self)
    }

    /// Attaches a [`SigningKeyPort`] used to sign newly persisted `LMSL` slot frames.
    #[must_use]
    pub fn with_signing_key(mut self, signing_key: Box<dyn SigningKeyPort>) -> Self {
        self.signing_key = Some(signing_key);
        self
    }

    /// Sets the minimum accepted `LMSL` seal scheme (`>= 1`, e.g., `2` to require opaque-wrap
    /// scheme 2 and reject scheme 1 fail-closed).
    ///
    /// # Errors
    /// Returns [`KitError::SlotSeal`] (`UnsupportedSealScheme(0)`) when `min_seal_scheme == 0`.
    pub fn with_min_seal_scheme(mut self, min_seal_scheme: u16) -> Result<Self, KitError> {
        if min_seal_scheme == 0 {
            return Err(KitError::SlotSeal(SlotSealError::UnsupportedSealScheme(0)));
        }
        self.min_seal_scheme = min_seal_scheme;
        Ok(self)
    }

    /// Borrows the configured non-downgraded [`IntegrityPolicy`].
    #[inline]
    #[must_use]
    pub const fn integrity_policy(&self) -> &IntegrityPolicy {
        &self.integrity_policy
    }

    /// Returns the configured minimum accepted `LMSL` seal scheme (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn min_seal_scheme(&self) -> u16 {
        self.min_seal_scheme
    }

    /// Returns `true` when an outbound signing key is configured.
    #[inline]
    #[must_use]
    pub fn has_signing_key(&self) -> bool {
        self.signing_key.is_some()
    }
}

/// Paired persistent [`Runtime`] and shared `Arc<SealedSlotPipeline<S, C, N>>` handle returned
/// by [`open_persistent_runtime_session_with_ports`].
pub type PersistentRuntimeSession<S, C, N> = (Runtime, Arc<SealedSlotPipeline<S, C, N>>);

/// Opens a persistent Per-File Slot Seal [`Runtime`] session over any [`RawSlotStore`],
/// cryptographic port bundle, [`TempNonceSource`], and [`liminika_runtime::DekWrapPort`],
/// sharing a single `Arc<SealedSlotPipeline<S, C, N>>` between the runtime and host
/// key-lifecycle operations (`0` OS I/O, WASM-compatible).
///
/// # Errors
/// Returns [`KitError`] on policy downgrade, invalid seal scheme, or runtime construction failure.
pub fn open_persistent_runtime_session_with_ports<S, C, N, K>(
    blueprint: &GraphBlueprint,
    store: S,
    crypto: C,
    nonce_source: N,
    key_wrap: K,
    options: PersistentRuntimeOptions,
) -> Result<PersistentRuntimeSession<S, C, N>, KitError>
where
    S: RawSlotStore + 'static,
    C: DigestPort + AeadCipherPort + SignatureVerifierPort + 'static,
    N: TempNonceSource + 'static,
    K: liminika_runtime::DekWrapPort + 'static,
{
    if matches!(options.integrity_policy, IntegrityPolicy::AllowUnsigned) {
        return Err(KitError::Integrity(IntegrityError::PolicyRequirementUnmet));
    }
    if options.min_seal_scheme == 0 {
        return Err(KitError::SlotSeal(SlotSealError::UnsupportedSealScheme(0)));
    }
    let mut pipeline = open_sealed_pipeline_with_ports(
        store,
        crypto,
        nonce_source,
        key_wrap,
        PersistenceMode::Persistent,
        options.integrity_policy,
    )
    .with_min_seal_scheme(options.min_seal_scheme);
    if let Some(sk) = options.signing_key {
        pipeline = pipeline.with_signing_key(sk);
    }
    let pipeline = Arc::new(pipeline);
    let runtime = Runtime::new(
        blueprint,
        Box::new(Arc::clone(&pipeline)),
        options.lru_capacity,
        options.default_decay_unit,
        options.start_unix_sec,
    )?;
    Ok((runtime, pipeline))
}

/// Compiles a `.lmnk 1.0` blueprint file and opens a persistent Per-File Slot Seal [`Runtime`]
/// session configured via [`PersistentRuntimeOptions`] (allowing `IntegrityPolicy::RequireSignature`,
/// signing keys, and `min_seal_scheme` injection; `feature = "native"`).
///
/// # Errors
/// Returns [`KitError`] on blueprint compilation, path guard, policy validation, or runtime
/// construction failure.
#[cfg(feature = "native")]
pub fn open_persistent_runtime_session_with_options<K: liminika_runtime::DekWrapPort + 'static>(
    blueprint_path: &Path,
    state_root: &Path,
    key_wrap: K,
    options: PersistentRuntimeOptions,
) -> Result<
    (
        CheckedBlueprint,
        Runtime,
        Arc<crate::slot_seal::PhysicalSlotSealPipeline>,
    ),
    KitError,
> {
    let checked = check_blueprint_file(blueprint_path, false)?;
    let store = open_fs_slot_store(state_root)?;
    let (runtime, pipeline) = open_persistent_runtime_session_with_ports(
        &checked.blueprint,
        store,
        AuditedCryptoProvider,
        OsNonceSource::new(),
        key_wrap,
        options,
    )?;
    Ok((checked, runtime, pipeline))
}

/// Compiles a `.lmnk 1.0` blueprint file and opens a persistent Per-File Slot Seal [`Runtime`]
/// session sharing a single `Arc<PhysicalSlotSealPipeline>` between the runtime's backing
/// [`liminika_runtime::SpaceStateStore`] and host key-lifecycle methods (`rotate_kek`,
/// `replace_keys`, `load_with_health`, `heal_degraded_slot`, `export_sealed_capsule`),
/// preventing split-brain KEK or stale-slot cache drift (`feature = "native"`).
///
/// # Errors
/// Returns [`KitError`] on blueprint compilation, path guard, or runtime construction failure.
#[cfg(feature = "native")]
pub fn open_persistent_runtime_session<K: liminika_runtime::DekWrapPort + 'static>(
    blueprint_path: &Path,
    state_root: &Path,
    key_wrap: K,
    lru_capacity: usize,
    default_decay_unit: DecayUnitSec,
    start_unix_sec: WallClockSec,
) -> Result<
    (
        CheckedBlueprint,
        Runtime,
        Arc<crate::slot_seal::PhysicalSlotSealPipeline>,
    ),
    KitError,
> {
    open_persistent_runtime_session_with_options(
        blueprint_path,
        state_root,
        key_wrap,
        PersistentRuntimeOptions::new(lru_capacity, default_decay_unit, start_unix_sec),
    )
}
