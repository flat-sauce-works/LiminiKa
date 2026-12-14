// name: crates/store/src/state_io.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Universal `.lmnkl` dormant state codec (`CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL`) and
//! fail-closed persistent local state store ([`LocalStateStore`]).
//!
//! - Uses **strictly** `Lv.1`/`Lv.2` SSOT verified restore APIs (`KernelState::from_verified_parts`,
//!   `TraceBank::restore_slot`, `BoundBank::from_parts`, `ChannelFace::<Predicted>::from_raw_verified`,
//!   `PendingEntry::from_verified_parts`, `PendingMap::restore_entry`).
//! - Implements [`liminika_host::SpaceStateStore`] so `liminika-host::PageManager` remains
//!   pure in-memory, `0`-dependency, and WASM-compatible.

use std::fmt;
use std::path::PathBuf;

use liminika_core::{
    BoundBank, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_SNAPSHOT, ContainerError, ContainerView,
    MAX_CONTAINER_BYTES, POD_SIZE_TRACE_SLOT, PendingEntry, PendingMap, SECTION_KIND_BOUND_BANK,
    SECTION_KIND_KERNEL_STATE, SECTION_KIND_PENDING_MAP, SECTION_KIND_TRACE_BANK, SectionInput,
    TraceBank, TraceSlot,
};
use liminika_host::{
    DecayUnitSec, DormantSpaceState, EXT_LOCAL_STATE, HOST_BOUND_AXES,
    HOST_META_FLAG_EVER_CONFIDENTIAL, HOST_META_KNOWN_FLAGS, HOST_PENDING_CAP, HOST_TRACE_CAP,
    HostMeta, LMNKL_SCHEMA_VERSION, PersistenceMode, SECTION_HOST_META, SpaceStateStore,
    StateLoadExpectation, StateStoreError, StateVerificationFailure, WallClockSec,
    scrub_vec_capacity,
};
use liminika_kernel::{
    ChannelFace, ChannelFaceRaw, ChannelMaskSpec, EnergyTrace, KernelState, POD_SIZE_KERNEL_STATE,
    PhysicalBoundSpec, ResourceBound,
};
use liminika_liminal::{
    AgeEpochs, BoundaryPulse, LogicalEpoch, PULSE_RESERVED_LEN, PolicyTag, Predicted,
};

use crate::fs_io::{
    FsIoError, quarantine_corrupt_confined, quarantine_corrupt_file, read_confined_bounded_file,
    write_atomic_confined_state,
};
use crate::integrity::{
    IntegrityError, IntegrityPolicy, SigningKeyPair, seal_container_sections,
    verify_container_integrity,
};
use crate::path_guard::PathGuardError;

const HOST_META_BYTES: usize = 112;
const KERNEL_STATE_BYTES: usize = POD_SIZE_KERNEL_STATE;
const TRACE_SLOT_BYTES: usize = POD_SIZE_TRACE_SLOT;
const BOUND_AXIS_BYTES: usize = 16;
const PENDING_RECORD_BYTES: usize = 30;

/// Structured fail-closed error returned by `.lmnkl` v3 codec and [`LocalStateStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateIoError {
    /// Underlying `Lv.2` container error.
    Container(ContainerError),
    /// Cryptographic integrity verification or sealing error.
    Integrity(IntegrityError),
    /// Path guard validation error.
    PathGuard(PathGuardError),
    /// Filesystem I/O failure exposing strictly its coarse [`std::io::ErrorKind`].
    Io(std::io::ErrorKind),
    /// Container lacked mandatory `CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT` flags.
    MissingLocalSnapshotFlags,
    /// Host metadata schema version disagreed with [`LMNKL_SCHEMA_VERSION`] (`3`).
    UnsupportedSchema(u32),
    /// Persisted `topology_crc32` disagreed with the expected blueprint topology.
    TopologyCrcMismatch {
        /// Expected CRC32 from the active blueprint/atlas.
        expected: u32,
        /// Observed CRC32 inside the `.lmnkl` container.
        found: u32,
    },
    /// Persisted `space_binding_crc32` disagreed with the expected target space identity.
    SpaceBindingCrcMismatch {
        /// Expected space binding CRC32 from the active atlas node.
        expected: u32,
        /// Observed space binding CRC32 inside the `.lmnkl` v3 `HostMeta`.
        found: u32,
    },
    /// `HostMeta` carried unknown `origin_flags` bits or non-zero `reserved` bytes.
    ReservedBitsNonZero,
    /// Required section was absent, truncated, or failed `Lv.1`/`Lv.2` SSOT restore validation.
    InvalidSectionPayload(String),
    /// Attempted to persist state while store is configured in [`PersistenceMode::Ephemeral`].
    EphemeralPersistDenied,
    /// Attempted to downgrade-load a `.lmnkl` snapshot carrying persisted confidential or
    /// `local_only` markers (`origin_flags`, `last_pulse`, `trace_bank`, or `pending_map`) into a
    /// strictly non-`local_only` public target space.
    ConfidentialDowngradeDenied,
}

impl fmt::Display for StateIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Container(e) => write!(f, "container error: {e:?}"),
            Self::Integrity(e) => write!(f, "integrity error: {e}"),
            Self::PathGuard(e) => write!(f, "path guard error: {e}"),
            Self::Io(kind) => write!(f, "state I/O error: {kind:?}"),
            Self::MissingLocalSnapshotFlags => f.write_str(
                ".lmnkl container missing CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT",
            ),
            Self::UnsupportedSchema(v) => write!(f, "unsupported .lmnkl schema version {v}"),
            Self::TopologyCrcMismatch { expected, found } => write!(
                f,
                ".lmnkl topology_crc32 mismatch: expected 0x{expected:08X}, found 0x{found:08X}"
            ),
            Self::SpaceBindingCrcMismatch { expected, found } => write!(
                f,
                ".lmnkl space_binding_crc32 mismatch: expected 0x{expected:08X}, found 0x{found:08X}"
            ),
            Self::ReservedBitsNonZero => {
                f.write_str(".lmnkl HostMeta reserved bits or unknown origin_flags non-zero")
            }
            Self::InvalidSectionPayload(msg) => write!(f, "invalid .lmnkl section payload: {msg}"),
            Self::EphemeralPersistDenied => {
                f.write_str("disk persistence denied in ephemeral mode")
            }
            Self::ConfidentialDowngradeDenied => f.write_str(
                "persisted .lmnkl carries confidential/local_only markers and cannot downgrade-load \
                 into a public space",
            ),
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

impl From<FsIoError> for StateIoError {
    fn from(e: FsIoError) -> Self {
        match e {
            FsIoError::PathGuard(pg) => Self::PathGuard(pg),
            FsIoError::LimitExceeded => Self::Container(ContainerError::Corrupted),
            FsIoError::NotFound(_) => Self::Io(std::io::ErrorKind::NotFound),
            FsIoError::Rng(_) | FsIoError::Io(_) => Self::Io(std::io::ErrorKind::Other),
            FsIoError::IoKind(kind, _) => Self::Io(kind),
        }
    }
}

impl From<StateIoError> for StateStoreError {
    fn from(err: StateIoError) -> Self {
        match err {
            StateIoError::EphemeralPersistDenied => Self::EphemeralPersistDenied,
            StateIoError::PathGuard(e) => Self::PathGuard(e),
            StateIoError::Io(kind) => Self::Io(kind),
            StateIoError::Container(_) => {
                Self::VerificationFailed(StateVerificationFailure::ContainerCorrupted)
            }
            StateIoError::Integrity(_) => {
                Self::VerificationFailed(StateVerificationFailure::IntegrityFailed)
            }
            StateIoError::MissingLocalSnapshotFlags => {
                Self::VerificationFailed(StateVerificationFailure::MissingLocalSnapshotFlags)
            }
            StateIoError::UnsupportedSchema(_) => {
                Self::VerificationFailed(StateVerificationFailure::UnsupportedSchema)
            }
            StateIoError::TopologyCrcMismatch { .. } => {
                Self::VerificationFailed(StateVerificationFailure::TopologyCrcMismatch)
            }
            StateIoError::SpaceBindingCrcMismatch { .. } => {
                Self::VerificationFailed(StateVerificationFailure::SpaceBindingCrcMismatch)
            }
            StateIoError::ReservedBitsNonZero => {
                Self::VerificationFailed(StateVerificationFailure::ReservedBitsNonZero)
            }
            StateIoError::InvalidSectionPayload(_) => {
                Self::VerificationFailed(StateVerificationFailure::InvalidSectionPayload)
            }
            StateIoError::ConfidentialDowngradeDenied => {
                Self::VerificationFailed(StateVerificationFailure::ConfidentialDowngradeDenied)
            }
        }
    }
}

/// Encodes [`DormantSpaceState`] into canonical Little-Endian `.lmnkl` v3 bytes sealed with
/// `CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL`, BLAKE3 (`0xFF03`), and optional Ed25519
/// signature (`0xFF02`).
///
/// Monotonically latches `HOST_META_FLAG_EVER_CONFIDENTIAL` whenever `state` carries any
/// confidential marker, and rejects unknown `origin_flags` bits fail-closed.
///
/// # Errors
/// Returns [`StateIoError`] if `origin_flags` carries reserved bits or sealing/framing fails.
pub fn encode_lmnkl(
    state: &DormantSpaceState,
    signing_key: Option<&SigningKeyPair>,
) -> Result<Vec<u8>, StateIoError> {
    if (state.meta.origin_flags & !HOST_META_KNOWN_FLAGS) != 0 {
        return Err(StateIoError::ReservedBitsNonZero);
    }
    let mut meta_to_encode = state.meta;
    if state.has_confidential_markers() {
        meta_to_encode.origin_flags |= HOST_META_FLAG_EVER_CONFIDENTIAL;
    }
    let meta_bytes = encode_host_meta(&meta_to_encode);
    let kstate_bytes = encode_kernel_state(&state.kernel_state);
    let trace_bytes = encode_trace_bank(&state.trace_bank);
    let bound_bytes = encode_bound_bank(&state.bound_bank);
    let pending_bytes = encode_pending_map(&state.pending_map);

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
            kind: SECTION_KIND_PENDING_MAP,
            flags: 0,
            payload: &pending_bytes,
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

/// Parses and fail-closed verifies a `.lmnkl` v3 byte buffer against [`StateLoadExpectation`],
/// enforcing schema v3 (`112 B` `HostMeta`), `topology_crc32`, irreversible confidential-to-public
/// downgrade denial, and per-space `space_binding_crc32`.
///
/// Verification order:
/// 1. Cryptographic container integrity, `CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT`, and
///    `topology_crc32` + v3 schema (`UnsupportedSchema` on v1/v2).
/// 2. State-bank SSOT verified restoration (`KernelState`, `TraceBank`, `BoundBank`, `PendingMap`).
/// 3. Irreversible confidential downgrade barrier (`ConfidentialDowngradeDenied` when
///    `!expect.is_local_only && state.has_confidential_markers()`).
/// 4. Per-space identity binding (`SpaceBindingCrcMismatch` when `meta.space_binding_crc32 !=
///    expect.space_binding_crc32`).
///
/// # Errors
/// Returns [`StateIoError`] on integrity, framing, schema, `topology_crc32`, reserved bits,
/// state-bank, confidential downgrade-load, or space-binding mismatch violations.
pub fn decode_lmnkl_for_space(
    bytes: &[u8],
    expect: StateLoadExpectation,
    policy: &IntegrityPolicy,
) -> Result<DormantSpaceState, StateIoError> {
    let _report = verify_container_integrity(bytes, policy)?;
    let view = ContainerView::parse(bytes)?;
    let hdr = view.header();
    let req_flags = CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL;
    if (hdr.container_flags & req_flags) != req_flags {
        return Err(StateIoError::MissingLocalSnapshotFlags);
    }
    if hdr.topology_crc32 != expect.topology_crc32 {
        return Err(StateIoError::TopologyCrcMismatch {
            expected: expect.topology_crc32,
            found: hdr.topology_crc32,
        });
    }

    let (_, meta_raw) = view.find_section(SECTION_HOST_META).ok_or_else(|| {
        StateIoError::InvalidSectionPayload("missing 0x0100 host meta".to_string())
    })?;
    let meta = decode_host_meta(meta_raw)?;
    if meta.topology_crc32 != expect.topology_crc32 {
        return Err(StateIoError::TopologyCrcMismatch {
            expected: expect.topology_crc32,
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

    let (_, pending_raw) = view
        .find_section(SECTION_KIND_PENDING_MAP)
        .ok_or_else(|| StateIoError::InvalidSectionPayload("missing pending map".to_string()))?;
    let pending_map = decode_pending_map(pending_raw)?;

    let state = DormantSpaceState {
        meta,
        kernel_state,
        trace_bank,
        bound_bank,
        pending_map,
    };
    if !expect.is_local_only && state.has_confidential_markers() {
        return Err(StateIoError::ConfidentialDowngradeDenied);
    }
    if state.meta.space_binding_crc32 != expect.space_binding_crc32 {
        return Err(StateIoError::SpaceBindingCrcMismatch {
            expected: expect.space_binding_crc32,
            found: state.meta.space_binding_crc32,
        });
    }
    Ok(state)
}

/// Disk-backed `.lmnkl` v3 state store enforcing `path_guard`, atomic writes, `.corrupt`
/// quarantine on tampered/corrupted loads, optional Ed25519 signing, and hard refusal in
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

    /// Atomically saves `state` to `rel_path` beneath `root_dir` (`.tmp` -> `sync_all` -> rename),
    /// scrubbing the encoded buffer across full capacity before return.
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
        let mut encoded = encode_lmnkl(state, self.signing_key.as_ref())?;
        let res = write_atomic_confined_state(&self.root_dir, rel_path, EXT_LOCAL_STATE, &encoded);
        scrub_vec_capacity(&mut encoded);
        let target = res?;
        Ok(target)
    }

    /// Loads and verifies `.lmnkl` v3 state from `rel_path` against `expect`, enforcing the
    /// irreversible confidential downgrade barrier and per-space identity binding.
    ///
    /// Returns `Ok(None)` when the file does not yet exist (blank dormant space).
    /// Returns `Err(StateIoError::ConfidentialDowngradeDenied)` or
    /// `Err(StateIoError::SpaceBindingCrcMismatch { .. })` **without** quarantining the valid
    /// on-disk `.lmnkl` file so another space cannot destroy its rightful owner's persisted state.
    /// Other integrity/framing/schema/topology errors quarantine `<file>.corrupt` in persistent
    /// mode.
    ///
    /// # Errors
    /// Returns [`StateIoError`] on path guard rejection, I/O error, verification failure,
    /// confidential downgrade attempt, or space-binding mismatch.
    pub fn load_state_file_for_space(
        &self,
        rel_path: &str,
        expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateIoError> {
        let Some((target, mut bytes)) =
            (match read_confined_bounded_file(&self.root_dir, rel_path, MAX_CONTAINER_BYTES as u64)
            {
                Ok(opt) => opt,
                Err(FsIoError::LimitExceeded) => {
                    if self.mode == PersistenceMode::Persistent {
                        quarantine_corrupt_confined(&self.root_dir, rel_path);
                    }
                    return Err(StateIoError::Container(ContainerError::Corrupted));
                }
                Err(err) => return Err(StateIoError::from(err)),
            })
        else {
            return Ok(None);
        };
        let decoded = decode_lmnkl_for_space(&bytes, expect, &self.integrity_policy);
        scrub_vec_capacity(&mut bytes);
        match decoded {
            Ok(state) => Ok(Some(state)),
            Err(
                err @ (StateIoError::ConfidentialDowngradeDenied
                | StateIoError::SpaceBindingCrcMismatch { .. }),
            ) => Err(err),
            Err(err) => {
                if self.mode == PersistenceMode::Persistent {
                    quarantine_corrupt_file(&target);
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
        expect: StateLoadExpectation,
    ) -> Result<Option<DormantSpaceState>, StateStoreError> {
        self.load_state_file_for_space(rel_path, expect)
            .map_err(StateStoreError::from)
    }

    fn save_state(&self, rel_path: &str, state: &DormantSpaceState) -> Result<(), StateStoreError> {
        let _ = self.save_state_file(rel_path, state)?;
        Ok(())
    }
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
    out[34] = p.tag_violation_mask;
    out[35] = p.active_tag_mask;
    out[36] = p.taint_restrict_mask;
    out[37] = p.state_code;
    out[38] = p.trigger_code;
    out[39] = p.headroom_q7;
    out[40] = p.deficit_q7;
    out[41] = p.conflict_q7;
    out[42] = p.residual_q7;
    out[43] = p.verified_link_count;
    out[44] = p.provisional_link_count;
    out[45] = p.synthetic_pair_count;
    out[46] = p.budget_remaining;
    out[47] = p.confidence_q7;
    out[48] = p.tension_q7;
    out[49] = p.tension_kind;
    out[50..64].copy_from_slice(&p.reserved);
    out
}

fn decode_pulse_le(b: &[u8]) -> Result<BoundaryPulse, StateIoError> {
    if b.len() != 64 {
        return Err(StateIoError::InvalidSectionPayload(
            "dormant BoundaryPulse must be 64 bytes".to_string(),
        ));
    }
    let mut reserved = [0u8; PULSE_RESERVED_LEN];
    reserved.copy_from_slice(&b[50..64]);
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
        tag_violation_mask: b[34],
        active_tag_mask: b[35],
        taint_restrict_mask: b[36],
        state_code: b[37],
        trigger_code: b[38],
        headroom_q7: b[39],
        deficit_q7: b[40],
        conflict_q7: b[41],
        residual_q7: b[42],
        verified_link_count: b[43],
        provisional_link_count: b[44],
        synthetic_pair_count: b[45],
        budget_remaining: b[46],
        confidence_q7: b[47],
        tension_q7: b[48],
        tension_kind: b[49],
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
    out[16..20].copy_from_slice(&m.decay_unit_sec.to_le_bytes());
    out[20..24].copy_from_slice(&m.topology_crc32.to_le_bytes());
    out[24..28].copy_from_slice(&m.last_seen_parent_epoch.to_le_bytes());
    out[28..32].copy_from_slice(&m.phase_window_bits.to_le_bytes());
    out[32..36].copy_from_slice(&m.origin_flags.to_le_bytes());
    out[36..40].copy_from_slice(&m.space_binding_crc32.to_le_bytes());
    // Bytes 40..48 are strictly zero-initialized reserved bytes.
    out[48..112].copy_from_slice(&encode_pulse_le(&m.last_pulse));
    out
}

fn decode_host_meta(b: &[u8]) -> Result<HostMeta, StateIoError> {
    if b.len() < 4 {
        return Err(StateIoError::InvalidSectionPayload(format!(
            "host meta truncated: expected {HOST_META_BYTES} bytes, got {}",
            b.len()
        )));
    }
    let schema_version = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    if schema_version != LMNKL_SCHEMA_VERSION {
        return Err(StateIoError::UnsupportedSchema(schema_version));
    }
    if b.len() != HOST_META_BYTES {
        return Err(StateIoError::InvalidSectionPayload(format!(
            "host meta expected {HOST_META_BYTES} bytes, got {}",
            b.len()
        )));
    }
    let origin_flags = u32::from_le_bytes([b[32], b[33], b[34], b[35]]);
    if (origin_flags & !HOST_META_KNOWN_FLAGS) != 0 {
        return Err(StateIoError::ReservedBitsNonZero);
    }
    if b[40..48] != [0u8; 8] {
        return Err(StateIoError::ReservedBitsNonZero);
    }
    Ok(HostMeta {
        schema_version,
        logical_epoch_id: LogicalEpoch::from_le_bytes([b[4], b[5], b[6], b[7]]),
        last_active_unix_sec: WallClockSec::from_le_bytes([
            b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15],
        ]),
        decay_unit_sec: DecayUnitSec::from_le_bytes([b[16], b[17], b[18], b[19]]),
        topology_crc32: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
        last_seen_parent_epoch: LogicalEpoch::from_le_bytes([b[24], b[25], b[26], b[27]]),
        phase_window_bits: u32::from_le_bytes([b[28], b[29], b[30], b[31]]),
        origin_flags,
        space_binding_crc32: u32::from_le_bytes([b[36], b[37], b[38], b[39]]),
        last_pulse: decode_pulse_le(&b[48..112])?,
    })
}

fn encode_resource_bound(rb: &ResourceBound) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&rb.baseline_q15.to_le_bytes());
    out[2] = rb.headroom_q7;
    out[3] = rb.deficit_q7;
    out[4] = rb.status_flags;
    out[5..8].copy_from_slice(&rb.reserved);
    out
}

fn decode_resource_bound(b: &[u8]) -> ResourceBound {
    ResourceBound {
        baseline_q15: u16::from_le_bytes([b[0], b[1]]),
        headroom_q7: b[2],
        deficit_q7: b[3],
        status_flags: b[4],
        reserved: [b[5], b[6], b[7]],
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
    out[16..20].copy_from_slice(&ks.reserved);
    out
}

fn decode_kernel_state(b: &[u8]) -> Result<KernelState, StateIoError> {
    if b.len() != KERNEL_STATE_BYTES {
        return Err(StateIoError::InvalidSectionPayload(
            "kernel state must be 20 bytes".to_string(),
        ));
    }
    if b[16..20] != [0u8; 4] {
        return Err(StateIoError::InvalidSectionPayload(
            "kernel state reserved bytes non-zero".to_string(),
        ));
    }
    let epoch_id = LogicalEpoch::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let resource_bound = decode_resource_bound(&b[4..12]);
    let residual_trace = decode_energy_trace(&b[12..16]);
    KernelState::from_verified_parts(epoch_id, resource_bound, residual_trace).ok_or_else(|| {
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

fn encode_pending_map(map: &PendingMap<HOST_PENDING_CAP>) -> Vec<u8> {
    let mut count = 0u16;
    for idx in 0..HOST_PENDING_CAP {
        if map.get(idx).is_some() {
            count += 1;
        }
    }
    let mut out = Vec::with_capacity(2 + (count as usize) * PENDING_RECORD_BYTES);
    out.extend_from_slice(&count.to_le_bytes());
    for idx in 0..HOST_PENDING_CAP {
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
            out.extend_from_slice(&encode_energy_trace(&entry.retention.trace));
            out.extend_from_slice(&entry.retention.created_epoch.to_le_bytes());
        }
    }
    out
}

fn decode_pending_map(b: &[u8]) -> Result<PendingMap<HOST_PENDING_CAP>, StateIoError> {
    if b.len() < 2 {
        return Err(StateIoError::InvalidSectionPayload(
            "pending map header truncated".to_string(),
        ));
    }
    let count = u16::from_le_bytes([b[0], b[1]]) as usize;
    if count > HOST_PENDING_CAP || b.len() != 2 + count * PENDING_RECORD_BYTES {
        return Err(StateIoError::InvalidSectionPayload(
            "pending map record length mismatch".to_string(),
        ));
    }
    let mut map = PendingMap::empty();
    for rec_i in 0..count {
        let off = 2 + rec_i * PENDING_RECORD_BYTES;
        let sl = &b[off..off + PENDING_RECORD_BYTES];
        let slot_idx = u16::from_le_bytes([sl[0], sl[1]]) as usize;
        let raw = ChannelFaceRaw {
            channel_id: u16::from_le_bytes([sl[2], sl[3]]),
            polarity: sl[4],
            depth: sl[5],
            shape: ChannelMaskSpec {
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
        let created_epoch = LogicalEpoch::from_le_bytes([sl[26], sl[27], sl[28], sl[29]]);

        let face = ChannelFace::<Predicted>::from_raw_verified(raw).ok_or_else(|| {
            StateIoError::InvalidSectionPayload(format!(
                "ChannelFace::<Predicted>::from_raw_verified rejected record {rec_i}"
            ))
        })?;
        let entry =
            PendingEntry::from_verified_parts(face, trace, created_epoch).ok_or_else(|| {
                StateIoError::InvalidSectionPayload(format!(
                    "PendingEntry::from_verified_parts rejected record {rec_i}"
                ))
            })?;
        if map.get(slot_idx).is_some() {
            return Err(StateIoError::InvalidSectionPayload(format!(
                "duplicate pending slot index {slot_idx}"
            )));
        }
        if !map.restore_entry(slot_idx, entry) {
            return Err(StateIoError::InvalidSectionPayload(format!(
                "PendingMap::restore_entry rejected slot {slot_idx}"
            )));
        }
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use liminika_kernel::{ChannelMaskSpec, JUNCTION_POLARITY_PREDICTED, MIN_OVERLAP_BITS};
    use liminika_liminal::{
        POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, POLICY_TAG_UNTRUSTED_IN, RESTRICT_EPHEMERAL,
        RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS,
    };
    use std::fs;

    #[test]
    fn decode_pending_map_rejects_duplicate_slot_index() {
        let shape = ChannelMaskSpec::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
        let face = ChannelFace::<Predicted>::from_raw_verified(ChannelFaceRaw {
            channel_id: 1,
            polarity: JUNCTION_POLARITY_PREDICTED,
            depth: 1,
            shape,
            policy_tag: PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
            restrict_mask: RESTRICT_EPHEMERAL,
            energy_q7: 40,
            temporal_kind: 0,
            source_sig: 0x1122_3344,
        })
        .unwrap();
        let mut map = PendingMap::<HOST_PENDING_CAP>::empty();
        assert!(map.retain_predicted(face, LogicalEpoch::new(3)));

        // Encode a valid 1-entry payload, then duplicate its 30-byte record with count = 2.
        let one = encode_pending_map(&map);
        let mut dup = Vec::with_capacity(2 + 2 * PENDING_RECORD_BYTES);
        dup.extend_from_slice(&2u16.to_le_bytes());
        dup.extend_from_slice(&one[2..]);
        dup.extend_from_slice(&one[2..]);

        let err = decode_pending_map(&dup).unwrap_err();
        assert!(
            matches!(err, StateIoError::InvalidSectionPayload(ref msg) if msg.contains("duplicate pending slot index")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn lmnkl_v3_roundtrips_and_rejects_v2_and_binding_mismatch_and_reserved_bits() {
        use liminika_core::BoundBank;
        use liminika_host::{HOST_META_FLAG_LOCAL_ONLY, compute_space_binding_crc32};
        use liminika_kernel::PhysicalBoundSpec;
        use liminika_liminal::{
            PULSE_FLAG_CROSS_KIND_TENSION, PULSE_FLAG_TIMELESS_DOMAIN, TEMPORAL_KIND_TIMELESS,
            TENSION_KIND_INTER_TIMELESS,
        };

        let mut pulse = BoundaryPulse::zeroed();
        pulse.epoch_id = LogicalEpoch::new(7);
        pulse.locality_sig = 0x1234_5678;
        pulse.parent_delta_epochs = 13;
        pulse.tension_port_mask = 0b0110;
        pulse.domain_tag = 0x0042;
        pulse.pulse_flags = PULSE_FLAG_TIMELESS_DOMAIN | PULSE_FLAG_CROSS_KIND_TENSION;
        pulse.tension_q7 = 88;
        pulse.tension_kind = TENSION_KIND_INTER_TIMELESS;
        assert!(pulse.validate_invariants());

        let shape = ChannelMaskSpec::new(0b0011_1100, 0, MIN_OVERLAP_BITS).unwrap();
        let tl_face = ChannelFace::<Predicted>::from_raw_verified(ChannelFaceRaw {
            channel_id: 2,
            polarity: JUNCTION_POLARITY_PREDICTED,
            depth: 1,
            shape,
            policy_tag: PolicyTag::new(POLICY_TAG_UNTRUSTED_IN),
            restrict_mask: RESTRICT_EPHEMERAL,
            energy_q7: 50,
            temporal_kind: TEMPORAL_KIND_TIMELESS,
            source_sig: 0xAA_BB_CC_DD,
        })
        .unwrap();
        let mut hmap = PendingMap::<HOST_PENDING_CAP>::empty();
        assert!(hmap.retain_predicted(tl_face, LogicalEpoch::new(7)));

        let mut kstate = KernelState::new(4_000, 0);
        kstate.epoch_id = LogicalEpoch::new(7);
        let bounds = [
            PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
            PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
        ];
        let bind_crc = compute_space_binding_crc32("root", None, false, Some("spaces/root.lmnkl"));
        let expect = StateLoadExpectation {
            topology_crc32: 0xDEAD_BEEF,
            space_binding_crc32: bind_crc,
            is_local_only: false,
        };
        let state = DormantSpaceState {
            meta: HostMeta {
                schema_version: LMNKL_SCHEMA_VERSION,
                logical_epoch_id: LogicalEpoch::new(7),
                last_active_unix_sec: WallClockSec::new(1_700_000_000),
                decay_unit_sec: DecayUnitSec::DISABLED,
                topology_crc32: 0xDEAD_BEEF,
                last_seen_parent_epoch: LogicalEpoch::new(42),
                phase_window_bits: 0b1010_0101,
                origin_flags: 0,
                space_binding_crc32: bind_crc,
                last_pulse: pulse,
            },
            kernel_state: kstate,
            trace_bank: TraceBank::empty(),
            bound_bank: BoundBank::new(bounds, [4_000, 4_000]).unwrap(),
            pending_map: hmap,
        };

        let bytes = encode_lmnkl(&state, None).expect("encode v3 .lmnkl");
        let decoded =
            decode_lmnkl_for_space(&bytes, expect, &IntegrityPolicy::RequireContentHash).unwrap();
        assert_eq!(decoded, state);
        assert_eq!(
            decoded.pending_map.get(0).unwrap().face.raw().temporal_kind,
            TEMPORAL_KIND_TIMELESS
        );

        // Wrong space_binding_crc32 must fail closed with `SpaceBindingCrcMismatch`.
        let wrong_expect = StateLoadExpectation {
            space_binding_crc32: bind_crc ^ 1,
            ..expect
        };
        assert_eq!(
            decode_lmnkl_for_space(&bytes, wrong_expect, &IntegrityPolicy::RequireContentHash)
                .unwrap_err(),
            StateIoError::SpaceBindingCrcMismatch {
                expected: bind_crc ^ 1,
                found: bind_crc,
            }
        );

        // Legacy schema v2 container must fail closed with `UnsupportedSchema(2)`.
        let mut legacy = state.clone();
        legacy.meta.schema_version = 2;
        let v2_bytes = encode_lmnkl(&legacy, None).expect("encode v2 fixture");
        let err = decode_lmnkl_for_space(&v2_bytes, expect, &IntegrityPolicy::RequireContentHash)
            .unwrap_err();
        assert_eq!(err, StateIoError::UnsupportedSchema(2));

        // Reserved origin_flags bit must fail closed on encode AND decode.
        let mut bad_flags = state.clone();
        bad_flags.meta.origin_flags = 1u32 << 5;
        assert_eq!(
            encode_lmnkl(&bad_flags, None).unwrap_err(),
            StateIoError::ReservedBitsNonZero
        );
        let mut raw_meta = encode_host_meta(&state.meta);
        raw_meta[40] = 0x01;
        assert_eq!(
            decode_host_meta(&raw_meta).unwrap_err(),
            StateIoError::ReservedBitsNonZero
        );
        let mut local_origin = state.clone();
        local_origin.meta.origin_flags = HOST_META_FLAG_LOCAL_ONLY;
        let local_origin_bytes = encode_lmnkl(&local_origin, None).expect("encode local origin");
        assert_eq!(
            decode_lmnkl_for_space(
                &local_origin_bytes,
                expect,
                &IntegrityPolicy::RequireContentHash
            )
            .unwrap_err(),
            StateIoError::ConfidentialDowngradeDenied
        );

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
            .load_state_file_for_space("spaces/root.lmnkl", expect)
            .expect("reload")
            .expect("present");
        assert_eq!(reloaded.meta.last_seen_parent_epoch, LogicalEpoch::new(99));
        // SpaceBindingCrcMismatch must NOT quarantine the rightful owner's valid file.
        assert_eq!(
            store
                .load_state_file_for_space("spaces/root.lmnkl", wrong_expect)
                .unwrap_err(),
            StateIoError::SpaceBindingCrcMismatch {
                expected: bind_crc ^ 1,
                found: bind_crc,
            }
        );
        assert!(p2.is_file());
        let entries: Vec<_> = fs::read_dir(tmp_dir.join("spaces"))
            .expect("read spaces dir")
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["root.lmnkl".to_string()]);
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn confidential_lmnkl_downgrade_load_fails_closed_for_public_space_and_passes_local_only() {
        use liminika_host::compute_space_binding_crc32;

        let crc = 0xCAFE_1234;
        let bind_crc =
            compute_space_binding_crc32("secret", None, true, Some("spaces/secret.lmnkl"));
        let expect_pub = StateLoadExpectation {
            topology_crc32: crc,
            space_binding_crc32: bind_crc,
            is_local_only: false,
        };
        let expect_local = StateLoadExpectation {
            topology_crc32: crc,
            space_binding_crc32: bind_crc,
            is_local_only: true,
        };
        let policy = IntegrityPolicy::RequireContentHash;
        let bound_bank = BoundBank::new(
            [PhysicalBoundSpec::new(16_384, 4_096, 2, 4, 8); HOST_BOUND_AXES],
            [0; HOST_BOUND_AXES],
        )
        .expect("bound bank");
        let mut ks = KernelState::new(4_096, 0);
        ks.epoch_id = LogicalEpoch::new(3);
        let base_state = DormantSpaceState {
            meta: HostMeta {
                schema_version: LMNKL_SCHEMA_VERSION,
                logical_epoch_id: LogicalEpoch::new(3),
                last_active_unix_sec: WallClockSec::new(1_700_000_000),
                decay_unit_sec: DecayUnitSec::new(60),
                topology_crc32: crc,
                last_seen_parent_epoch: LogicalEpoch::new(2),
                phase_window_bits: 0b101,
                origin_flags: 0,
                space_binding_crc32: bind_crc,
                last_pulse: BoundaryPulse::zeroed(),
            },
            kernel_state: ks,
            trace_bank: TraceBank::empty(),
            bound_bank,
            pending_map: PendingMap::empty(),
        };

        // Positive control: clean public state loads cleanly for both public and local_only targets.
        let clean_bytes = encode_lmnkl(&base_state, None).expect("encode clean");
        assert!(!base_state.has_confidential_markers());
        assert!(decode_lmnkl_for_space(&clean_bytes, expect_pub, &policy).is_ok());
        assert!(decode_lmnkl_for_space(&clean_bytes, expect_local, &policy).is_ok());

        // Case 1: secret/no-egress marker in `last_pulse`.
        let mut pulse_secret = base_state.clone();
        pulse_secret.meta.last_pulse.active_tag_mask = POLICY_TAG_SECRET;
        pulse_secret.meta.last_pulse.taint_restrict_mask = RESTRICT_NO_EGRESS;
        assert!(pulse_secret.has_confidential_markers());
        let pulse_bytes = encode_lmnkl(&pulse_secret, None).expect("encode pulse secret");
        assert_eq!(
            decode_lmnkl_for_space(&pulse_bytes, expect_pub, &policy).unwrap_err(),
            StateIoError::ConfidentialDowngradeDenied
        );
        let reloaded_local = decode_lmnkl_for_space(&pulse_bytes, expect_local, &policy).unwrap();
        assert_ne!(
            reloaded_local.meta.origin_flags & HOST_META_FLAG_EVER_CONFIDENTIAL,
            0
        );

        // Case 2: secret/local_only marker persisted in `trace_bank`.
        let mut trace_secret = base_state.clone();
        assert!(trace_secret.trace_bank.restore_slot(
            0,
            TraceSlot {
                id: 7,
                locality_sig: 0x1122_3344,
                trace: EnergyTrace {
                    level_q7: 64,
                    floor_q7: 0,
                    deposit_count: 1,
                    emit_count: 0,
                },
                policy_tag: PolicyTag::new(POLICY_TAG_LOCAL_ONLY),
                restrict_mask: RESTRICT_LOCAL_ONLY,
                age_epochs: AgeEpochs::ZERO,
                flags: liminika_core::TRACE_SLOT_FLAG_OCCUPIED,
            },
        ));
        assert!(trace_secret.has_confidential_markers());
        let trace_bytes = encode_lmnkl(&trace_secret, None).expect("encode trace secret");
        assert_eq!(
            decode_lmnkl_for_space(&trace_bytes, expect_pub, &policy).unwrap_err(),
            StateIoError::ConfidentialDowngradeDenied
        );
        assert!(decode_lmnkl_for_space(&trace_bytes, expect_local, &policy).is_ok());

        // Case 3: secret marker persisted in `pending_map` + disk LocalStateStore leaves file intact.
        let mut pend_secret = base_state;
        let shape = ChannelMaskSpec::new(0x000F, 0x0003, MIN_OVERLAP_BITS).expect("shape");
        let face = ChannelFace::<Predicted>::from_raw_verified(ChannelFaceRaw {
            channel_id: 9,
            polarity: JUNCTION_POLARITY_PREDICTED,
            depth: 1,
            shape,
            policy_tag: PolicyTag::new(POLICY_TAG_SECRET),
            restrict_mask: RESTRICT_NO_EGRESS,
            energy_q7: 48,
            temporal_kind: liminika_liminal::TEMPORAL_KIND_TEMPORAL,
            source_sig: 0x5566_7788,
        })
        .expect("verified face");
        let entry = PendingEntry::from_verified_parts(
            face,
            EnergyTrace {
                level_q7: 48,
                floor_q7: 0,
                deposit_count: 1,
                emit_count: 0,
            },
            LogicalEpoch::new(3),
        )
        .expect("entry");
        assert!(pend_secret.pending_map.restore_entry(0, entry));
        assert!(pend_secret.has_confidential_markers());

        let tmp_dir =
            std::env::temp_dir().join(format!("liminika_downgrade_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        let store = LocalStateStore::new(tmp_dir.clone(), PersistenceMode::Persistent, policy);
        let saved = store
            .save_state_file("spaces/secret.lmnkl", &pend_secret)
            .expect("save secret lmnkl");
        assert_eq!(
            store
                .load_state_file_for_space("spaces/secret.lmnkl", expect_pub)
                .unwrap_err(),
            StateIoError::ConfidentialDowngradeDenied
        );
        // Valid on-disk secret file must NOT be destroyed/quarantined on downgrade denial, so its
        // rightful `local_only` owner can still load it cleanly.
        assert!(saved.is_file());
        assert!(
            store
                .load_state_file_for_space("spaces/secret.lmnkl", expect_local)
                .expect("local_only reload")
                .is_some()
        );
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
