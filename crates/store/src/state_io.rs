// name: crates/store/src/state_io.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Universal `.lmnkl` dormant state codec (`CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL`) and
//! fail-closed persistent local state store ([`LocalStateStore`]).
//!
//! - Uses **strictly** `Lv.1`/`Lv.2` SSOT verified restore APIs (`KernelState::from_verified_parts`,
//!   `TraceBank::restore_slot`, `BoundBank::from_parts`, `CutFace::<Predicted>::from_raw_verified`,
//!   `HorizonEntry::from_verified_parts`, `HorizonMap::restore_entry`).
//! - Implements [`liminika_host::SpaceStateStore`] so `liminika-host::PageManager` remains
//!   pure in-memory, `0`-dependency, and WASM-compatible.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use liminika_core::{
    BoundBank, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_SNAPSHOT, ContainerError, ContainerView,
    HorizonEntry, HorizonMap, MAX_CONTAINER_BYTES, POD_SIZE_TRACE_SLOT, SECTION_KIND_BOUND_BANK,
    SECTION_KIND_HORIZON_MAP, SECTION_KIND_KERNEL_STATE, SECTION_KIND_TRACE_BANK, SectionInput,
    TraceBank, TraceSlot,
};
use liminika_host::{
    DormantSpaceState, EvaporationUnitSec, HOST_BOUND_AXES, HOST_HORIZON_CAP, HOST_TRACE_CAP,
    HostMeta, LMNKL_SCHEMA_VERSION, PersistenceMode, SECTION_HOST_META, SpaceStateStore,
    StateStoreError, WallClockSec,
};
use liminika_kernel::{
    CutFace, CutFaceRaw, CutShape, EnergyTrace, KernelState, POD_SIZE_KERNEL_STATE,
    PhysicalBoundSpec, ResourceBound,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPulse, LogicalEpoch, PULSE_RESERVED_LEN, PolicyTag, Predicted,
};

use crate::integrity::{
    IntegrityError, IntegrityPolicy, SigningKeyPair, seal_container_sections,
    verify_container_integrity,
};
use crate::path_guard::{
    PathGuardError, reject_symlink_or_reparse_at, validate_confined_relative_path,
};

const HOST_META_BYTES: usize = 96;
const KERNEL_STATE_BYTES: usize = POD_SIZE_KERNEL_STATE;
const TRACE_SLOT_BYTES: usize = POD_SIZE_TRACE_SLOT;
const BOUND_AXIS_BYTES: usize = 16;
const HORIZON_RECORD_BYTES: usize = 30;

/// Structured fail-closed error returned by `.lmnkl` codec and [`LocalStateStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateIoError {
    /// Underlying `Lv.2` container error.
    Container(ContainerError),
    /// Cryptographic integrity verification or sealing error.
    Integrity(IntegrityError),
    /// Path guard validation error.
    PathGuard(PathGuardError),
    /// Filesystem I/O failure.
    Io(String),
    /// Container lacked mandatory `CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT` flags.
    MissingLocalSnapshotFlags,
    /// Host metadata schema version disagreed with [`LMNKL_SCHEMA_VERSION`].
    UnsupportedSchema(u32),
    /// Persisted `topology_crc32` disagreed with the expected blueprint topology.
    TopologyCrcMismatch {
        /// Expected CRC32 from the active blueprint/atlas.
        expected: u32,
        /// Observed CRC32 inside the `.lmnkl` container.
        found: u32,
    },
    /// Required section was absent, truncated, or failed `Lv.1`/`Lv.2` SSOT restore validation.
    InvalidSectionPayload(String),
    /// Attempted to persist state while store is configured in [`PersistenceMode::Ephemeral`].
    EphemeralPersistDenied,
}

impl fmt::Display for StateIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Container(e) => write!(f, "container error: {e:?}"),
            Self::Integrity(e) => write!(f, "integrity error: {e}"),
            Self::PathGuard(e) => write!(f, "path guard error: {e}"),
            Self::Io(msg) => write!(f, "state I/O error: {msg}"),
            Self::MissingLocalSnapshotFlags => f.write_str(
                ".lmnkl container missing CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT",
            ),
            Self::UnsupportedSchema(v) => write!(f, "unsupported .lmnkl schema version {v}"),
            Self::TopologyCrcMismatch { expected, found } => write!(
                f,
                ".lmnkl topology_crc32 mismatch: expected 0x{expected:08X}, found 0x{found:08X}"
            ),
            Self::InvalidSectionPayload(msg) => write!(f, "invalid .lmnkl section payload: {msg}"),
            Self::EphemeralPersistDenied => {
                f.write_str("disk persistence denied in ephemeral mode")
            }
        }
    }
}

impl std::error::Error for StateIoError {}

impl From<ContainerError> for StateIoError {
    fn from(e: ContainerError) -> Self {
        Self::Container(e)
    }
}

impl From<IntegrityError> for StateIoError {
    fn from(e: IntegrityError) -> Self {
        Self::Integrity(e)
    }
}

impl From<PathGuardError> for StateIoError {
    fn from(e: PathGuardError) -> Self {
        Self::PathGuard(e)
    }
}

impl From<StateIoError> for StateStoreError {
    fn from(err: StateIoError) -> Self {
        match err {
            StateIoError::EphemeralPersistDenied => Self::EphemeralPersistDenied,
            StateIoError::PathGuard(e) => Self::PathGuard(e),
            StateIoError::Io(msg) => Self::Io(msg),
            other => Self::VerificationFailed(other.to_string()),
        }
    }
}

/// Encodes [`DormantSpaceState`] into canonical Little-Endian `.lmnkl` bytes sealed with
/// `CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL`, BLAKE3 (`0xFF03`), and optional Ed25519
/// signature (`0xFF02`).
///
/// # Errors
/// Returns [`StateIoError`] if sealing or container framing fails.
pub fn encode_lmnkl(
    state: &DormantSpaceState,
    signing_key: Option<&SigningKeyPair>,
) -> Result<Vec<u8>, StateIoError> {
    let meta_bytes = encode_host_meta(&state.meta);
    let kstate_bytes = encode_kernel_state(&state.kernel_state);
    let trace_bytes = encode_trace_bank(&state.trace_bank);
    let bound_bytes = encode_bound_bank(&state.bound_bank);
    let horizon_bytes = encode_horizon_map(&state.horizon_map);

    let sections = [
        SectionInput {
            kind: SECTION_HOST_META,
            flags: 0,
            payload: &meta_bytes,
        },
        SectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            payload: &kstate_bytes,
        },
        SectionInput {
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: &trace_bytes,
        },
        SectionInput {
            kind: SECTION_KIND_BOUND_BANK,
            flags: 0,
            payload: &bound_bytes,
        },
        SectionInput {
            kind: SECTION_KIND_HORIZON_MAP,
            flags: 0,
            payload: &horizon_bytes,
        },
    ];
    let flags = CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL;
    let sealed = seal_container_sections(
        flags,
        state.meta.topology_crc32,
        state.meta.last_active_unix_sec,
        &sections,
        signing_key,
    )?;
    Ok(sealed)
}

/// Parses and fail-closed verifies a `.lmnkl` byte buffer, reconstructing all four state sections
/// via `Lv.1`/`Lv.2` SSOT verified restore APIs.
///
/// # Errors
/// Returns [`StateIoError`] on CRC32/integrity failure, missing `LOCAL | SNAPSHOT` flags,
/// `topology_crc32` mismatch, or invalid state-bank invariants.
pub fn decode_lmnkl(
    bytes: &[u8],
    expected_topology_crc32: u32,
    policy: &IntegrityPolicy,
) -> Result<DormantSpaceState, StateIoError> {
    let _report = verify_container_integrity(bytes, policy)?;
    let view = ContainerView::parse(bytes)?;
    let hdr = view.header();
    let req_flags = CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL;
    if (hdr.container_flags & req_flags) != req_flags {
        return Err(StateIoError::MissingLocalSnapshotFlags);
    }
    if hdr.topology_crc32 != expected_topology_crc32 {
        return Err(StateIoError::TopologyCrcMismatch {
            expected: expected_topology_crc32,
            found: hdr.topology_crc32,
        });
    }

    let (_, meta_raw) = view.find_section(SECTION_HOST_META).ok_or_else(|| {
        StateIoError::InvalidSectionPayload("missing 0x0100 host meta".to_string())
    })?;
    let meta = decode_host_meta(meta_raw)?;
    if meta.schema_version != LMNKL_SCHEMA_VERSION {
        return Err(StateIoError::UnsupportedSchema(meta.schema_version));
    }
    if meta.topology_crc32 != expected_topology_crc32 {
        return Err(StateIoError::TopologyCrcMismatch {
            expected: expected_topology_crc32,
            found: meta.topology_crc32,
        });
    }

    let (_, kstate_raw) = view
        .find_section(SECTION_KIND_KERNEL_STATE)
        .ok_or_else(|| StateIoError::InvalidSectionPayload("missing kernel state".to_string()))?;
    let kernel_state = decode_kernel_state(kstate_raw)?;
    if meta.logical_epoch_id != kernel_state.epoch_id {
        return Err(StateIoError::InvalidSectionPayload(format!(
            "host meta logical_epoch_id ({}) disagreed with kernel_state.epoch_id ({})",
            meta.logical_epoch_id, kernel_state.epoch_id
        )));
    }

    let (_, trace_raw) = view
        .find_section(SECTION_KIND_TRACE_BANK)
        .ok_or_else(|| StateIoError::InvalidSectionPayload("missing trace bank".to_string()))?;
    let trace_bank = decode_trace_bank(trace_raw)?;

    let (_, bound_raw) = view
        .find_section(SECTION_KIND_BOUND_BANK)
        .ok_or_else(|| StateIoError::InvalidSectionPayload("missing bound bank".to_string()))?;
    let bound_bank = decode_bound_bank(bound_raw)?;

    let (_, horizon_raw) = view
        .find_section(SECTION_KIND_HORIZON_MAP)
        .ok_or_else(|| StateIoError::InvalidSectionPayload("missing horizon map".to_string()))?;
    let horizon_map = decode_horizon_map(horizon_raw)?;

    Ok(DormantSpaceState {
        meta,
        kernel_state,
        trace_bank,
        bound_bank,
        horizon_map,
    })
}

/// Disk-backed `.lmnkl` state store enforcing `path_guard`, atomic writes, `.corrupt`
/// quarantine on tampered/mismatched loads, optional Ed25519 signing, and hard refusal in
/// [`PersistenceMode::Ephemeral`].
#[derive(Debug)]
pub struct LocalStateStore {
    root_dir: PathBuf,
    mode: PersistenceMode,
    integrity_policy: IntegrityPolicy,
    signing_key: Option<SigningKeyPair>,
}

impl LocalStateStore {
    /// Creates a [`LocalStateStore`] rooted at `root_dir` without an attached signing key.
    #[must_use]
    pub fn new(
        root_dir: PathBuf,
        mode: PersistenceMode,
        integrity_policy: IntegrityPolicy,
    ) -> Self {
        Self {
            root_dir,
            mode,
            integrity_policy,
            signing_key: None,
        }
    }

    /// Attaches an Ed25519 [`SigningKeyPair`] used to sign persisted `.lmnkl` containers.
    #[must_use]
    pub fn with_signing_key(mut self, signing_key: SigningKeyPair) -> Self {
        self.signing_key = Some(signing_key);
        self
    }

    /// Attaches an optional Ed25519 [`SigningKeyPair`] used to sign persisted `.lmnkl` files.
    #[must_use]
    pub fn with_optional_signing_key(mut self, signing_key: Option<SigningKeyPair>) -> Self {
        self.signing_key = signing_key;
        self
    }

    /// Returns the configured [`PersistenceMode`].
    #[inline(always)]
    #[must_use]
    pub const fn mode(&self) -> PersistenceMode {
        self.mode
    }

    /// Atomically saves `state` to `rel_path` beneath `root_dir` (`.tmp` -> `sync_all` -> rename).
    ///
    /// # Errors
    /// Returns [`StateIoError::EphemeralPersistDenied`] in ephemeral mode, or path/encoding/I/O
    /// errors on failure.
    pub fn save_state_file(
        &self,
        rel_path: &str,
        state: &DormantSpaceState,
    ) -> Result<PathBuf, StateIoError> {
        if self.mode == PersistenceMode::Ephemeral {
            return Err(StateIoError::EphemeralPersistDenied);
        }
        let target = validate_confined_relative_path(&self.root_dir, rel_path)?;
        let encoded = encode_lmnkl(state, self.signing_key.as_ref())?;
        const MAX_CREATE_ATTEMPTS: usize = 16;

        let label = target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("state.lmnkl");
        reject_symlink_or_reparse_at(&target, label)?;

        let legacy_tmp = append_suffix(&target, ".tmp");
        reject_symlink_or_reparse_at(&legacy_tmp, ".tmp")?;
        if let Ok(meta) = fs::symlink_metadata(&legacy_tmp) {
            if meta.is_dir() {
                return Err(StateIoError::Io(format!(
                    "legacy temp path '{}' is a directory",
                    legacy_tmp.display()
                )));
            }
            fs::remove_file(&legacy_tmp).map_err(|e| StateIoError::Io(e.to_string()))?;
        }

        let parent_dir = match target.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        };
        if parent_dir != Path::new(".") {
            fs::create_dir_all(parent_dir).map_err(|e| StateIoError::Io(e.to_string()))?;
        }

        let mut created: Option<(PathBuf, File)> = None;
        for _ in 0..MAX_CREATE_ATTEMPTS {
            let candidate = next_temp_state_path(parent_dir);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => {
                    created = Some((candidate, file));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(StateIoError::Io(e.to_string())),
            }
        }
        let (tmp_path, file) = created.ok_or_else(|| {
            StateIoError::Io(format!(
                "failed to allocate unique temp state file next to '{}'",
                target.display()
            ))
        })?;
        // Declare guard BEFORE binding `file` inside the inner scope so `file` is always closed
        // before `TempStateFileGuard::drop` removes `tmp_path` on error (required on Windows).
        let mut guard = TempStateFileGuard::new(tmp_path.clone());
        {
            let mut file = file;
            file.write_all(&encoded)
                .map_err(|e| StateIoError::Io(e.to_string()))?;
            file.sync_all()
                .map_err(|e| StateIoError::Io(e.to_string()))?;
        }

        reject_symlink_or_reparse_at(&target, label)?;
        rename_with_retry(&tmp_path, &target).map_err(|e| StateIoError::Io(e.to_string()))?;
        guard.disarm();
        Ok(target)
    }

    /// Loads and verifies `.lmnkl` state from `rel_path`.
    ///
    /// Returns `Ok(None)` when the file does not yet exist (blank dormant space). On CRC32,
    /// integrity, flag, or `topology_crc32` failure, quarantines the offending file to
    /// `<file>.corrupt` (in persistent mode) and returns `Err(...)` fail-closed.
    ///
    /// # Errors
    /// Returns [`StateIoError`] on path guard rejection, I/O error, or verification failure.
    pub fn load_state_file(
        &self,
        rel_path: &str,
        expected_topology_crc32: u32,
    ) -> Result<Option<DormantSpaceState>, StateIoError> {
        let target = validate_confined_relative_path(&self.root_dir, rel_path)?;
        let file = match File::open(&target) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(StateIoError::Io(e.to_string())),
        };
        let mut bytes = Vec::new();
        file.take((MAX_CONTAINER_BYTES as u64) + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| StateIoError::Io(e.to_string()))?;
        if bytes.len() > MAX_CONTAINER_BYTES {
            if self.mode == PersistenceMode::Persistent {
                quarantine_corrupt_state(&target);
            }
            return Err(StateIoError::Container(ContainerError::Corrupted));
        }
        match decode_lmnkl(&bytes, expected_topology_crc32, &self.integrity_policy) {
            Ok(state) => Ok(Some(state)),
            Err(err) => {
                if self.mode == PersistenceMode::Persistent {
                    quarantine_corrupt_state(&target);
                }
                Err(err)
            }
        }
    }
}

impl SpaceStateStore for LocalStateStore {
    #[inline(always)]
    fn mode(&self) -> PersistenceMode {
        self.mode
    }

    fn load_state(
        &self,
        rel_path: &str,
        expected_topology_crc32: u32,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        self.load_state_file(rel_path, expected_topology_crc32)
            .map_err(StateStoreError::from)
    }

    fn save_state(&self, rel_path: &str, state: &DormantSpaceState) -> Result<(), StateStoreError> {
        let _ = self.save_state_file(rel_path, state)?;
        Ok(())
    }
}

struct TempStateFileGuard {
    path: PathBuf,
    active: bool,
}

impl TempStateFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempStateFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn next_temp_state_path(parent_dir: &Path) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos()) as u64;
    let file_name = format!(".lmnkl.{}.{nanos:016x}.{seq}.tmp", std::process::id());
    parent_dir.join(file_name)
}

pub(crate) fn rename_with_retry(from: &Path, to: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        const MAX_ATTEMPTS: usize = 5;
        const ERROR_SHARING_VIOLATION: i32 = 32;
        const ERROR_LOCK_VIOLATION: i32 = 33;
        let mut last_err = None;
        for attempt in 0..MAX_ATTEMPTS {
            match fs::rename(from, to) {
                Ok(()) => return Ok(()),
                Err(e)
                    if (e.kind() == std::io::ErrorKind::PermissionDenied
                        || matches!(
                            e.raw_os_error(),
                            Some(ERROR_SHARING_VIOLATION | ERROR_LOCK_VIOLATION)
                        ))
                        && attempt + 1 < MAX_ATTEMPTS =>
                {
                    last_err = Some(e);
                    std::thread::sleep(std::time::Duration::from_millis((attempt as u64 + 1) * 5));
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "rename retry exhausted",
            )
        }))
    }
    #[cfg(not(windows))]
    {
        fs::rename(from, to)
    }
}

fn quarantine_corrupt_state(target: &Path) {
    let corrupt_path = append_suffix(target, ".corrupt");
    if reject_symlink_or_reparse_at(&corrupt_path, ".corrupt").is_err() {
        return;
    }
    if let Ok(meta) = fs::symlink_metadata(&corrupt_path) {
        if meta.is_dir() {
            return;
        }
        let _ = fs::remove_file(&corrupt_path);
    }
    let _ = rename_with_retry(target, &corrupt_path);
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn encode_pulse_le(p: &BoundaryPulse) -> [u8; 64] {
    let mut out = [0u8; 64];
    out[0..4].copy_from_slice(&p.epoch_id.to_le_bytes());
    out[4..8].copy_from_slice(&p.locality_sig.to_le_bytes());
    out[8..12].copy_from_slice(&p.parent_delta_epochs.to_le_bytes());
    out[12..14].copy_from_slice(&p.source_port_mask.to_le_bytes());
    out[14..16].copy_from_slice(&p.selected_port_mask.to_le_bytes());
    out[16..18].copy_from_slice(&p.dropped_port_mask.to_le_bytes());
    out[18..20].copy_from_slice(&p.vetoed_clause_mask.to_le_bytes());
    out[20..22].copy_from_slice(&p.egress_blocked_mask.to_le_bytes());
    out[22..24].copy_from_slice(&p.pressure_q15.to_le_bytes());
    out[24..26].copy_from_slice(&p.pressure_delta_q15.to_le_bytes());
    out[26..28].copy_from_slice(&p.pulse_flags.to_le_bytes());
    out[28..30].copy_from_slice(&p.tension_port_mask.to_le_bytes());
    out[30..32].copy_from_slice(&p.domain_tag.to_le_bytes());
    out[32] = p.active_lane_mask;
    out[33] = p.primary_lane;
    out[34] = p.ensemble_k;
    out[35] = p.tag_violation_mask;
    out[36] = p.active_tag_mask;
    out[37] = p.taint_restrict_mask;
    out[38] = p.state_code;
    out[39] = p.trigger_code;
    out[40] = p.headroom_q7;
    out[41] = p.deficit_q7;
    out[42] = p.conflict_q7;
    out[43] = p.residual_q7;
    out[44] = p.verified_link_count;
    out[45] = p.bridged_link_count;
    out[46] = p.latent_echo_count;
    out[47] = p.budget_remaining;
    out[48] = p.confidence_q7;
    out[49] = p.tension_q7;
    out[50] = p.tension_kind;
    out[51] = p.ensemble_spread_q7;
    out[52..64].copy_from_slice(&p.reserved);
    out
}

fn decode_pulse_le(b: &[u8]) -> Result<BoundaryPulse, StateIoError> {
    if b.len() != 64 {
        return Err(StateIoError::InvalidSectionPayload(
            "dormant BoundaryPulse must be 64 bytes".to_string(),
        ));
    }
    let mut reserved = [0u8; PULSE_RESERVED_LEN];
    reserved.copy_from_slice(&b[52..64]);
    let pulse = BoundaryPulse {
        epoch_id: LogicalEpoch::from_le_bytes([b[0], b[1], b[2], b[3]]),
        locality_sig: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        parent_delta_epochs: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
        source_port_mask: u16::from_le_bytes([b[12], b[13]]),
        selected_port_mask: u16::from_le_bytes([b[14], b[15]]),
        dropped_port_mask: u16::from_le_bytes([b[16], b[17]]),
        vetoed_clause_mask: u16::from_le_bytes([b[18], b[19]]),
        egress_blocked_mask: u16::from_le_bytes([b[20], b[21]]),
        pressure_q15: u16::from_le_bytes([b[22], b[23]]),
        pressure_delta_q15: i16::from_le_bytes([b[24], b[25]]),
        pulse_flags: u16::from_le_bytes([b[26], b[27]]),
        tension_port_mask: u16::from_le_bytes([b[28], b[29]]),
        domain_tag: u16::from_le_bytes([b[30], b[31]]),
        active_lane_mask: b[32],
        primary_lane: b[33],
        ensemble_k: b[34],
        tag_violation_mask: b[35],
        active_tag_mask: b[36],
        taint_restrict_mask: b[37],
        state_code: b[38],
        trigger_code: b[39],
        headroom_q7: b[40],
        deficit_q7: b[41],
        conflict_q7: b[42],
        residual_q7: b[43],
        verified_link_count: b[44],
        bridged_link_count: b[45],
        latent_echo_count: b[46],
        budget_remaining: b[47],
        confidence_q7: b[48],
        tension_q7: b[49],
        tension_kind: b[50],
        ensemble_spread_q7: b[51],
        reserved,
    };
    if !pulse.validate_invariants() {
        return Err(StateIoError::InvalidSectionPayload(
            "dormant BoundaryPulse failed invariant check".to_string(),
        ));
    }
    Ok(pulse)
}

fn encode_host_meta(m: &HostMeta) -> [u8; HOST_META_BYTES] {
    let mut out = [0u8; HOST_META_BYTES];
    out[0..4].copy_from_slice(&m.schema_version.to_le_bytes());
    out[4..8].copy_from_slice(&m.logical_epoch_id.to_le_bytes());
    out[8..16].copy_from_slice(&m.last_active_unix_sec.to_le_bytes());
    out[16..20].copy_from_slice(&m.evaporation_unit_sec.to_le_bytes());
    out[20..24].copy_from_slice(&m.topology_crc32.to_le_bytes());
    out[24..28].copy_from_slice(&m.last_seen_parent_epoch.to_le_bytes());
    out[28..32].copy_from_slice(&m.phase_window_bits.to_le_bytes());
    out[32..96].copy_from_slice(&encode_pulse_le(&m.last_pulse));
    out
}

fn decode_host_meta(b: &[u8]) -> Result<HostMeta, StateIoError> {
    if b.len() != HOST_META_BYTES {
        return Err(StateIoError::InvalidSectionPayload(format!(
            "host meta expected {HOST_META_BYTES} bytes, got {}",
            b.len()
        )));
    }
    Ok(HostMeta {
        schema_version: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        logical_epoch_id: LogicalEpoch::from_le_bytes([b[4], b[5], b[6], b[7]]),
        last_active_unix_sec: WallClockSec::from_le_bytes([
            b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15],
        ]),
        evaporation_unit_sec: EvaporationUnitSec::from_le_bytes([b[16], b[17], b[18], b[19]]),
        topology_crc32: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
        last_seen_parent_epoch: LogicalEpoch::from_le_bytes([b[24], b[25], b[26], b[27]]),
        phase_window_bits: u32::from_le_bytes([b[28], b[29], b[30], b[31]]),
        last_pulse: decode_pulse_le(&b[32..96])?,
    })
}

fn encode_resource_bound(rb: &ResourceBound) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&rb.baseline_q15.to_le_bytes());
    out[2] = rb.headroom_q7;
    out[3] = rb.deficit_q7;
    out[4] = rb.breach_streak;
    out[5] = rb.status_flags;
    out[6..8].copy_from_slice(&rb.reserved);
    out
}

fn decode_resource_bound(b: &[u8]) -> ResourceBound {
    ResourceBound {
        baseline_q15: u16::from_le_bytes([b[0], b[1]]),
        headroom_q7: b[2],
        deficit_q7: b[3],
        breach_streak: b[4],
        status_flags: b[5],
        reserved: [b[6], b[7]],
    }
}

fn encode_energy_trace(tr: &EnergyTrace) -> [u8; 4] {
    [tr.level_q7, tr.floor_q7, tr.deposit_count, tr.emit_count]
}

fn decode_energy_trace(b: &[u8]) -> EnergyTrace {
    EnergyTrace {
        level_q7: b[0],
        floor_q7: b[1],
        deposit_count: b[2],
        emit_count: b[3],
    }
}

fn encode_kernel_state(ks: &KernelState) -> [u8; KERNEL_STATE_BYTES] {
    let mut out = [0u8; KERNEL_STATE_BYTES];
    out[0..4].copy_from_slice(&ks.epoch_id.to_le_bytes());
    out[4..12].copy_from_slice(&encode_resource_bound(&ks.resource_bound));
    out[12..16].copy_from_slice(&encode_energy_trace(&ks.residual_trace));
    out[16..18].copy_from_slice(&ks.prev_active_mask.to_le_bytes());
    out[18..20].copy_from_slice(&ks.reserved.to_le_bytes());
    out
}

fn decode_kernel_state(b: &[u8]) -> Result<KernelState, StateIoError> {
    if b.len() != KERNEL_STATE_BYTES {
        return Err(StateIoError::InvalidSectionPayload(
            "kernel state must be 20 bytes".to_string(),
        ));
    }
    let reserved = u16::from_le_bytes([b[18], b[19]]);
    if reserved != 0 {
        return Err(StateIoError::InvalidSectionPayload(
            "kernel state reserved bytes non-zero".to_string(),
        ));
    }
    let epoch_id = LogicalEpoch::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let resource_bound = decode_resource_bound(&b[4..12]);
    let residual_trace = decode_energy_trace(&b[12..16]);
    let prev_active_mask = u16::from_le_bytes([b[16], b[17]]);
    KernelState::from_verified_parts(epoch_id, resource_bound, residual_trace, prev_active_mask)
        .ok_or_else(|| {
            StateIoError::InvalidSectionPayload(
                "KernelState::from_verified_parts rejected persisted state".to_string(),
            )
        })
}

fn encode_trace_bank(bank: &TraceBank<HOST_TRACE_CAP>) -> Vec<u8> {
    let mut out = Vec::with_capacity(HOST_TRACE_CAP * TRACE_SLOT_BYTES);
    for idx in 0..HOST_TRACE_CAP {
        let s = bank.get(idx).copied().unwrap_or_else(TraceSlot::empty);
        out.extend_from_slice(&s.id.to_le_bytes());
        out.extend_from_slice(&s.locality_sig.to_le_bytes());
        out.extend_from_slice(&encode_energy_trace(&s.trace));
        out.push(s.policy_tag.raw());
        out.push(s.restrict_mask);
        out.push(s.age_epochs.raw());
        out.push(s.flags);
    }
    out
}

fn decode_trace_bank(b: &[u8]) -> Result<TraceBank<HOST_TRACE_CAP>, StateIoError> {
    if b.len() != HOST_TRACE_CAP * TRACE_SLOT_BYTES {
        return Err(StateIoError::InvalidSectionPayload(
            "trace bank byte length mismatch".to_string(),
        ));
    }
    let mut bank = TraceBank::empty();
    for idx in 0..HOST_TRACE_CAP {
        let off = idx * TRACE_SLOT_BYTES;
        let sl = &b[off..off + TRACE_SLOT_BYTES];
        let slot = TraceSlot {
            id: u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]),
            locality_sig: u32::from_le_bytes([sl[4], sl[5], sl[6], sl[7]]),
            trace: decode_energy_trace(&sl[8..12]),
            policy_tag: PolicyTag::new(sl[12]),
            restrict_mask: sl[13],
            age_epochs: AgeEpochs::new(sl[14]),
            flags: sl[15],
        };
        if !bank.restore_slot(idx, slot) {
            return Err(StateIoError::InvalidSectionPayload(format!(
                "TraceBank::restore_slot rejected slot {idx}"
            )));
        }
    }
    Ok(bank)
}

fn encode_bound_bank(bank: &BoundBank<HOST_BOUND_AXES>) -> Vec<u8> {
    let mut out = Vec::with_capacity(HOST_BOUND_AXES * BOUND_AXIS_BYTES);
    let specs = bank.specs();
    let bounds = bank.as_slice();
    for i in 0..HOST_BOUND_AXES {
        let sp = specs[i];
        out.extend_from_slice(&sp.ceiling_q15.to_le_bytes());
        out.extend_from_slice(&sp.floor_q15.to_le_bytes());
        out.push(sp.ema_shift);
        out.push(sp.recovery_q7);
        out.push(sp.min_headroom_q7);
        out.push(sp.reserved);
        out.extend_from_slice(&encode_resource_bound(&bounds[i]));
    }
    out
}

fn decode_bound_bank(b: &[u8]) -> Result<BoundBank<HOST_BOUND_AXES>, StateIoError> {
    if b.len() != HOST_BOUND_AXES * BOUND_AXIS_BYTES {
        return Err(StateIoError::InvalidSectionPayload(
            "bound bank byte length mismatch".to_string(),
        ));
    }
    let mut specs = [PhysicalBoundSpec::new(1, 0, 1, 1, 0); HOST_BOUND_AXES];
    let mut bounds = [ResourceBound::new(0); HOST_BOUND_AXES];
    for i in 0..HOST_BOUND_AXES {
        let off = i * BOUND_AXIS_BYTES;
        let sl = &b[off..off + BOUND_AXIS_BYTES];
        specs[i] = PhysicalBoundSpec {
            ceiling_q15: u16::from_le_bytes([sl[0], sl[1]]),
            floor_q15: u16::from_le_bytes([sl[2], sl[3]]),
            ema_shift: sl[4],
            recovery_q7: sl[5],
            min_headroom_q7: sl[6],
            reserved: sl[7],
        };
        bounds[i] = decode_resource_bound(&sl[8..16]);
    }
    BoundBank::from_parts(specs, bounds).ok_or_else(|| {
        StateIoError::InvalidSectionPayload(
            "BoundBank::from_parts rejected persisted bounds".to_string(),
        )
    })
}

fn encode_horizon_map(map: &HorizonMap<HOST_HORIZON_CAP>) -> Vec<u8> {
    let mut count = 0u16;
    for idx in 0..HOST_HORIZON_CAP {
        if map.get(idx).is_some() {
            count += 1;
        }
    }
    let mut out = Vec::with_capacity(2 + (count as usize) * HORIZON_RECORD_BYTES);
    out.extend_from_slice(&count.to_le_bytes());
    for idx in 0..HOST_HORIZON_CAP {
        if let Some(entry) = map.get(idx) {
            let r = entry.face.raw();
            out.extend_from_slice(&(idx as u16).to_le_bytes());
            out.extend_from_slice(&r.channel_id.to_le_bytes());
            out.push(r.polarity);
            out.push(r.depth);
            out.extend_from_slice(&r.shape.channel_mask.to_le_bytes());
            out.extend_from_slice(&r.shape.required_mask.to_le_bytes());
            out.push(r.shape.min_overlap_bits);
            out.extend_from_slice(&r.shape.reserved);
            out.push(r.policy_tag.raw());
            out.push(r.restrict_mask);
            out.push(r.energy_q7);
            out.push(r.temporal_kind);
            out.extend_from_slice(&r.source_sig.to_le_bytes());
            out.extend_from_slice(&encode_energy_trace(&entry.vessel.trace));
            out.extend_from_slice(&entry.vessel.born_epoch.to_le_bytes());
        }
    }
    out
}

fn decode_horizon_map(b: &[u8]) -> Result<HorizonMap<HOST_HORIZON_CAP>, StateIoError> {
    if b.len() < 2 {
        return Err(StateIoError::InvalidSectionPayload(
            "horizon map header truncated".to_string(),
        ));
    }
    let count = u16::from_le_bytes([b[0], b[1]]) as usize;
    if count > HOST_HORIZON_CAP || b.len() != 2 + count * HORIZON_RECORD_BYTES {
        return Err(StateIoError::InvalidSectionPayload(
            "horizon map record length mismatch".to_string(),
        ));
    }
    let mut map = HorizonMap::empty();
    for rec_i in 0..count {
        let off = 2 + rec_i * HORIZON_RECORD_BYTES;
        let sl = &b[off..off + HORIZON_RECORD_BYTES];
        let slot_idx = u16::from_le_bytes([sl[0], sl[1]]) as usize;
        let raw = CutFaceRaw {
            channel_id: u16::from_le_bytes([sl[2], sl[3]]),
            polarity: sl[4],
            depth: sl[5],
            shape: CutShape {
                channel_mask: u16::from_le_bytes([sl[6], sl[7]]),
                required_mask: u16::from_le_bytes([sl[8], sl[9]]),
                min_overlap_bits: sl[10],
                reserved: [sl[11], sl[12], sl[13]],
            },
            policy_tag: PolicyTag::new(sl[14]),
            restrict_mask: sl[15],
            energy_q7: sl[16],
            temporal_kind: sl[17],
            source_sig: u32::from_le_bytes([sl[18], sl[19], sl[20], sl[21]]),
        };
        let trace = decode_energy_trace(&sl[22..26]);
        let born_epoch = LogicalEpoch::from_le_bytes([sl[26], sl[27], sl[28], sl[29]]);

        let face = CutFace::<Predicted>::from_raw_verified(raw).ok_or_else(|| {
            StateIoError::InvalidSectionPayload(format!(
                "CutFace::<Predicted>::from_raw_verified rejected record {rec_i}"
            ))
        })?;
        let entry =
            HorizonEntry::from_verified_parts(face, trace, born_epoch).ok_or_else(|| {
                StateIoError::InvalidSectionPayload(format!(
                    "HorizonEntry::from_verified_parts rejected record {rec_i}"
                ))
            })?;
        if map.get(slot_idx).is_some() {
            return Err(StateIoError::InvalidSectionPayload(format!(
                "duplicate horizon slot index {slot_idx}"
            )));
        }
        if !map.restore_entry(slot_idx, entry) {
            return Err(StateIoError::InvalidSectionPayload(format!(
                "HorizonMap::restore_entry rejected slot {slot_idx}"
            )));
        }
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_kernel::{CutShape, MIN_OVERLAP_BITS, SEAM_POLARITY_PREDICTED};
    use liminika_liminal::{POLICY_TAG_UNTRUSTED_IN, RESTRICT_EPHEMERAL};

    #[test]
    fn decode_horizon_map_rejects_duplicate_slot_index() {
        let shape = CutShape::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
        let face = CutFace::<Predicted>::from_raw_verified(CutFaceRaw {
            channel_id: 1,
            polarity: SEAM_POLARITY_PREDICTED,
            depth: 1,
            shape,
            policy_tag: PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
            restrict_mask: RESTRICT_EPHEMERAL,
            energy_q7: 40,
            temporal_kind: 0,
            source_sig: 0x1122_3344,
        })
        .unwrap();
        let mut map = HorizonMap::<HOST_HORIZON_CAP>::empty();
        assert!(map.retain_predicted(face, LogicalEpoch::new(3)));

        // Encode a valid 1-entry payload, then duplicate its 30-byte record with count = 2.
        let one = encode_horizon_map(&map);
        let mut dup = Vec::with_capacity(2 + 2 * HORIZON_RECORD_BYTES);
        dup.extend_from_slice(&2u16.to_le_bytes());
        dup.extend_from_slice(&one[2..]);
        dup.extend_from_slice(&one[2..]);

        let err = decode_horizon_map(&dup).unwrap_err();
        assert!(
            matches!(err, StateIoError::InvalidSectionPayload(ref msg) if msg.contains("duplicate horizon slot index")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn lmnkl_v2_roundtrips_new_pulse_and_temporal_kind_and_rejects_v1() {
        use liminika_core::BoundBank;
        use liminika_kernel::PhysicalBoundSpec;
        use liminika_liminal::{
            PULSE_FLAG_CROSS_KIND_TENSION, PULSE_FLAG_ENSEMBLE_SPLIT, PULSE_FLAG_TIMELESS_DOMAIN,
            TEMPORAL_KIND_TIMELESS, TENSION_KIND_INTER_TIMELESS,
        };

        let mut pulse = BoundaryPulse::zeroed();
        pulse.epoch_id = LogicalEpoch::new(7);
        pulse.locality_sig = 0x1234_5678;
        pulse.parent_delta_epochs = 13;
        pulse.tension_port_mask = 0b0110;
        pulse.domain_tag = 0x0042;
        pulse.pulse_flags =
            PULSE_FLAG_TIMELESS_DOMAIN | PULSE_FLAG_CROSS_KIND_TENSION | PULSE_FLAG_ENSEMBLE_SPLIT;
        pulse.tension_q7 = 88;
        pulse.tension_kind = TENSION_KIND_INTER_TIMELESS;
        pulse.ensemble_spread_q7 = 48;
        assert!(pulse.validate_invariants());

        let shape = CutShape::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
        let tl_face = CutFace::<Predicted>::from_raw_verified(CutFaceRaw {
            channel_id: 2,
            polarity: SEAM_POLARITY_PREDICTED,
            depth: 1,
            shape,
            policy_tag: PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
            restrict_mask: RESTRICT_EPHEMERAL,
            energy_q7: 50,
            temporal_kind: TEMPORAL_KIND_TIMELESS,
            source_sig: 0xAA_BB_CC_DD,
        })
        .unwrap();
        let mut hmap = HorizonMap::<HOST_HORIZON_CAP>::empty();
        assert!(hmap.retain_predicted(tl_face, LogicalEpoch::new(7)));

        let mut kstate = KernelState::new(4_000, 0);
        kstate.epoch_id = LogicalEpoch::new(7);
        let bounds = [
            PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
            PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
        ];
        let state = DormantSpaceState {
            meta: HostMeta {
                schema_version: LMNKL_SCHEMA_VERSION,
                logical_epoch_id: LogicalEpoch::new(7),
                last_active_unix_sec: WallClockSec::new(1_700_000_000),
                evaporation_unit_sec: EvaporationUnitSec::DISABLED,
                topology_crc32: 0xDEAD_BEEF,
                last_seen_parent_epoch: LogicalEpoch::new(42),
                phase_window_bits: 0b1010_0101,
                last_pulse: pulse,
            },
            kernel_state: kstate,
            trace_bank: TraceBank::empty(),
            bound_bank: BoundBank::new(bounds, [4_000, 4_000]).unwrap(),
            horizon_map: hmap,
        };

        let bytes = encode_lmnkl(&state, None).expect("encode v2 .lmnkl");
        let decoded =
            decode_lmnkl(&bytes, 0xDEAD_BEEF, &IntegrityPolicy::RequireContentHash).unwrap();
        assert_eq!(decoded, state);
        assert_eq!(
            decoded.horizon_map.get(0).unwrap().face.raw().temporal_kind,
            TEMPORAL_KIND_TIMELESS
        );

        // Legacy schema v1 container must fail closed with `UnsupportedSchema(1)`.
        let mut legacy = state.clone();
        legacy.meta.schema_version = 1;
        let v1_bytes = encode_lmnkl(&legacy, None).expect("encode v1 fixture");
        let err =
            decode_lmnkl(&v1_bytes, 0xDEAD_BEEF, &IntegrityPolicy::RequireContentHash).unwrap_err();
        assert_eq!(err, StateIoError::UnsupportedSchema(1));

        // Repeated atomic saves overwrite cleanly and leave zero temporary files behind.
        let tmp_dir =
            std::env::temp_dir().join(format!("liminika_state_io_atomic_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        let store = LocalStateStore::new(
            tmp_dir.clone(),
            PersistenceMode::Persistent,
            IntegrityPolicy::RequireContentHash,
        );
        let p1 = store
            .save_state_file("spaces/root.lmnkl", &state)
            .expect("initial atomic save");
        let mut updated = state;
        updated.meta.last_seen_parent_epoch = LogicalEpoch::new(99);
        let p2 = store
            .save_state_file("spaces/root.lmnkl", &updated)
            .expect("overwrite atomic save");
        assert_eq!(p1, p2);
        let reloaded = store
            .load_state_file("spaces/root.lmnkl", 0xDEAD_BEEF)
            .expect("reload")
            .expect("present");
        assert_eq!(reloaded.meta.last_seen_parent_epoch, LogicalEpoch::new(99));
        let entries: Vec<_> = fs::read_dir(tmp_dir.join("spaces"))
            .expect("read spaces dir")
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["root.lmnkl".to_string()]);
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
