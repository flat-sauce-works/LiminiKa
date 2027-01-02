// name: substrate/interpretation/codec/src/state_io.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure `R1` inner `.lmnkl` dormant state container codec (`CONTAINER_FLAG_SNAPSHOT |
//! CONTAINER_FLAG_LOCAL`, `0` external deps, `0 std::fs`, `0 unsafe`, WASM).
//!
//! - Uses strictly `Lv.1`/`Lv.2` SSOT verified restore APIs (`KernelState::from_verified_parts`,
//!   `TraceBank::restore_slot`, `BoundBank::from_parts`) across the 3-section parity layout
//!   (`KernelState`, `TraceBank`, `BoundBank`) paired with `64 B` `0x0100` `SpaceStateMeta`
//!   (schema v1) and `64 B` `0x0101` dormant `BoundaryPulse`.
//! - All physical `.lmnkl` persistence runs exclusively through [`crate::seal::SealedSlotPipeline`]
//!   (Per-File Slot Seal `<stem>.a.lmnkl` / `<stem>.b.lmnkl`); there is zero unencrypted
//!   single-file `.lmnkl` persistence path.

use std::fmt;

use liminika_core::{
    BoundBank, CONTAINER_DOMAIN_TAG_CORE, CONTAINER_FLAG_LOCAL, CONTAINER_FLAG_SNAPSHOT,
    CONTAINER_PROFILE_STATE, ContainerError, POD_SIZE_TRACE_SLOT, SECTION_KIND_BOUND_BANK,
    SECTION_KIND_CONTENT_HASH, SECTION_KIND_KERNEL_STATE, SECTION_KIND_SIGNATURE,
    SECTION_KIND_TRACE_BANK, SectionInput, TraceBank, TraceSlot,
};
use liminika_kernel::{
    EnergyTrace, KernelState, POD_SIZE_KERNEL_STATE, PhysicalBoundSpec, ResourceBound,
};
use liminika_liminal::{
    AgeEpochs, BOUND_BANK_MAX_AXES, BoundaryPulse, LogicalEpoch, PULSE_RESERVED_LEN, PolicyTag,
    Unclassified,
};

use crate::RUNTIME_BOUND_AXES;
use crate::blueprint::MAX_LAYER_PARENTS;
use crate::clock::{DecayUnitSec, WallClockSec};
use crate::framing::{DigestPort, SignatureVerifierPort};
use crate::integrity_codec::{
    IntegrityError, IntegrityPolicy, parse_and_verify_container_with_port,
    seal_container_sections_with_port,
};
use crate::ports::SigningKeyPort;
use crate::state_store::{
    DormantSpaceState, LMNKL_SCHEMA_VERSION, RUNTIME_TRACE_CAP, SECTION_DORMANT_PULSE,
    SECTION_SPACE_STATE_META, STATE_META_FLAG_EVER_CONFIDENTIAL, STATE_META_KNOWN_FLAGS,
    ScrubBytesGuard, ScrubVecGuard, SpaceStateMeta, StateLoadExpectation, StateStoreError,
    StateVerificationFailure,
};

const SPACE_STATE_META_BYTES: usize = 64;
const KERNEL_STATE_BYTES: usize = POD_SIZE_KERNEL_STATE;
const TRACE_SLOT_BYTES: usize = POD_SIZE_TRACE_SLOT;
const BOUND_AXIS_BYTES: usize = 16;

/// Structured fail-closed taxonomy for inner `.lmnkl` section payload validation failures (`Copy`,
/// zero raw strings).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateSectionFailure {
    /// Required `0x0100` `SpaceStateMeta` section was absent.
    MissingSpaceStateMeta,
    /// `SpaceStateMeta` payload was shorter or longer than `64` bytes.
    SpaceStateMetaLengthMismatch,
    /// Embedded `0x0101` dormant `BoundaryPulse` was absent, not `64` bytes, or failed invariants.
    InvalidBoundaryPulse,
    /// Required `KernelState` section was absent, wrong length, or failed verified restore.
    InvalidKernelState,
    /// `SpaceStateMeta.logical_epoch_id` disagreed with `KernelState.epoch_id`.
    EpochMismatch,
    /// Required `TraceBank` section was absent, wrong length, or rejected by `restore_slot`.
    InvalidTraceBank,
    /// Required `BoundBank` section was absent, wrong length, or rejected by `from_parts`.
    InvalidBoundBank,
}

impl fmt::Display for StateSectionFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::MissingSpaceStateMeta => "missing 0x0100 space state meta section",
            Self::SpaceStateMetaLengthMismatch => "space state meta payload length mismatch",
            Self::InvalidBoundaryPulse => "dormant BoundaryPulse invariant failure",
            Self::InvalidKernelState => "invalid or missing kernel state section",
            Self::EpochMismatch => {
                "space state meta logical_epoch_id disagreed with kernel_state.epoch_id"
            }
            Self::InvalidTraceBank => "invalid or missing trace bank section",
            Self::InvalidBoundBank => "invalid or missing bound bank section",
        };
        f.write_str(msg)
    }
}

/// Structured fail-closed error returned by the inner `.lmnkl` container codec (`Copy`, zero raw
/// strings; satisfies `EA-04` `NoRawStringInSecurityError`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateIoError {
    /// Underlying `Lv.2` container error.
    Container(ContainerError),
    /// Cryptographic integrity verification or sealing error.
    Integrity(IntegrityError),
    /// Container lacked mandatory `CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT` flags.
    MissingLocalSnapshotFlags,
    /// Space state metadata schema version disagreed with [`LMNKL_SCHEMA_VERSION`] (`1`).
    UnsupportedSchema(u32),
    /// Persisted `topology_crc32` disagreed with the expected blueprint topology.
    TopologyCrcMismatch {
        /// Expected CRC32 from the active blueprint/graph.
        expected: u32,
        /// Observed CRC32 inside the `.lmnkl` container.
        found: u32,
    },
    /// `SpaceStateMeta` carried unknown `origin_flags` bits or non-zero `reserved` bytes.
    ReservedBitsNonZero,
    /// Required section was absent, truncated, or failed `Lv.1`/`Lv.2` SSOT restore validation.
    InvalidSectionPayload(StateSectionFailure),
    /// Attempted to downgrade-load a `.lmnkl` snapshot carrying persisted confidential or
    /// `local_only` markers (`origin_flags`, `last_pulse`, or `trace_bank`) into a strictly
    /// non-`local_only` public target space.
    ConfidentialDowngradeDenied,
}

impl fmt::Display for StateIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Container(e) => write!(f, "container error: {e:?}"),
            Self::Integrity(e) => write!(f, "integrity error: {e}"),
            Self::MissingLocalSnapshotFlags => f.write_str(
                ".lmnkl container missing CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT",
            ),
            Self::UnsupportedSchema(v) => write!(f, "unsupported .lmnkl schema version {v}"),
            Self::TopologyCrcMismatch { expected, found } => write!(
                f,
                ".lmnkl topology_crc32 mismatch: expected 0x{expected:08X}, found 0x{found:08X}"
            ),
            Self::ReservedBitsNonZero => {
                f.write_str(".lmnkl SpaceStateMeta reserved bits or unknown origin_flags non-zero")
            }
            Self::InvalidSectionPayload(kind) => write!(f, "invalid .lmnkl section payload: {kind}"),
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

impl From<StateIoError> for StateStoreError {
    fn from(err: StateIoError) -> Self {
        match err {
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

/// Encodes [`DormantSpaceState`] into canonical Little-Endian inner `.lmnkl` container bytes sealed
/// with `CONTAINER_PROFILE_STATE`, `CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL`, zero outer
/// `domain_tag == 0` (`last_active_unix_sec` lives solely inside `0x0100 SpaceStateMeta`),
/// BLAKE3 (`0xFF01`), and optional Ed25519 signature (`0xFF02`) via `cipher` and `signing_key`.
///
/// Monotonically latches `STATE_META_FLAG_EVER_CONFIDENTIAL` whenever `state` carries any
/// confidential marker, and rejects unknown `origin_flags` bits fail-closed.
///
/// # Errors
/// Returns [`StateIoError`] if `origin_flags` carries reserved bits or sealing/framing fails.
pub fn encode_lmnkl_with_port(
    state: &DormantSpaceState,
    digest_port: &dyn DigestPort,
    signing_key: Option<&dyn SigningKeyPort>,
) -> Result<Vec<u8>, StateIoError> {
    if (state.meta.origin_flags & !STATE_META_KNOWN_FLAGS) != 0 {
        return Err(StateIoError::ReservedBitsNonZero);
    }
    if usize::from(state.meta.bound_axis_count) != RUNTIME_BOUND_AXES {
        return Err(StateIoError::InvalidSectionPayload(
            StateSectionFailure::InvalidBoundBank,
        ));
    }
    let mut meta_to_encode = state.meta;
    if state.has_confidential_markers() {
        meta_to_encode.origin_flags |= STATE_META_FLAG_EVER_CONFIDENTIAL;
    }
    let mut raw_meta = encode_space_state_meta(&meta_to_encode);
    let mut meta_bytes = ScrubBytesGuard::zeroed();
    meta_bytes.copy_from_slice(&raw_meta);
    crate::state_store::scrub_bytes(&mut raw_meta);

    let mut raw_pulse = encode_pulse_le(&meta_to_encode.last_pulse);
    let mut pulse_bytes = ScrubBytesGuard::zeroed();
    pulse_bytes.copy_from_slice(&raw_pulse);
    crate::state_store::scrub_bytes(&mut raw_pulse);

    let mut raw_kstate = encode_kernel_state(&state.kernel_state);
    let mut kstate_bytes = ScrubBytesGuard::zeroed();
    kstate_bytes.copy_from_slice(&raw_kstate);
    crate::state_store::scrub_bytes(&mut raw_kstate);

    let trace_bytes = ScrubVecGuard::new(encode_trace_bank(&state.trace_bank));
    let bound_bytes = ScrubVecGuard::new(encode_bound_bank(&state.bound_bank));

    let sections = [
        SectionInput {
            kind: SECTION_KIND_TRACE_BANK,
            flags: 0,
            payload: trace_bytes.as_slice(),
        },
        SectionInput {
            kind: SECTION_KIND_BOUND_BANK,
            flags: 0,
            payload: bound_bytes.as_slice(),
        },
        SectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            payload: kstate_bytes.as_slice(),
        },
        SectionInput {
            kind: SECTION_SPACE_STATE_META,
            flags: 0,
            payload: meta_bytes.as_slice(),
        },
        SectionInput {
            kind: SECTION_DORMANT_PULSE,
            flags: 0,
            payload: pulse_bytes.as_slice(),
        },
    ];
    let flags = CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL;
    let sealed = seal_container_sections_with_port(
        CONTAINER_PROFILE_STATE,
        flags,
        state.meta.topology_crc32,
        CONTAINER_DOMAIN_TAG_CORE,
        &sections,
        digest_port,
        signing_key,
    )?;
    Ok(sealed)
}

/// Structurally decodes and verifies an inner `.lmnkl` container (integrity policy, profile, flags,
/// header/meta `topology_crc32` self-consistency, schema v1, all 5 sections, and epoch parity)
/// prior to caller-level semantic checks (`expect.topology_crc32`, `expect.parent_count`, and
/// `expect.is_local_only`).
pub(crate) fn decode_lmnkl_structural_with_port(
    bytes: &[u8],
    policy: &IntegrityPolicy,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<DormantSpaceState, StateIoError> {
    let (obs_view, _report) = parse_and_verify_container_with_port(
        Unclassified::new(bytes),
        policy,
        digest_port,
        sig_port,
    )?;
    let view = obs_view.into_inner();
    let hdr = view.header();
    if hdr.profile_kind != CONTAINER_PROFILE_STATE || hdr.domain_tag != 0 {
        return Err(StateIoError::Container(ContainerError::Corrupted));
    }
    let req_flags = CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL;
    if (hdr.container_flags & req_flags) != req_flags {
        return Err(StateIoError::MissingLocalSnapshotFlags);
    }

    // Positive-Only Cut: reject any unknown or smuggled section kind outside the canonical
    // `.lmnkl` v1 state sections and optional `0xFF01`/`0xFF02` security sections.
    for idx in 0..view.section_count() {
        let Some((entry, _)) = view.section_at(idx) else {
            return Err(StateIoError::Container(ContainerError::Corrupted));
        };
        if !matches!(
            entry.kind,
            SECTION_SPACE_STATE_META
                | SECTION_DORMANT_PULSE
                | SECTION_KIND_KERNEL_STATE
                | SECTION_KIND_TRACE_BANK
                | SECTION_KIND_BOUND_BANK
                | SECTION_KIND_CONTENT_HASH
                | SECTION_KIND_SIGNATURE
        ) {
            return Err(StateIoError::Container(ContainerError::InvalidArgument));
        }
    }

    let (_, meta_raw) =
        view.find_section(SECTION_SPACE_STATE_META)
            .ok_or(StateIoError::InvalidSectionPayload(
                StateSectionFailure::MissingSpaceStateMeta,
            ))?;
    let (_, pulse_raw) =
        view.find_section(SECTION_DORMANT_PULSE)
            .ok_or(StateIoError::InvalidSectionPayload(
                StateSectionFailure::InvalidBoundaryPulse,
            ))?;
    let last_pulse = decode_pulse_le(pulse_raw)?;
    let meta = decode_space_state_meta(meta_raw, last_pulse)?;
    if hdr.topology_crc32 != meta.topology_crc32 {
        return Err(StateIoError::TopologyCrcMismatch {
            expected: hdr.topology_crc32,
            found: meta.topology_crc32,
        });
    }

    let (_, kstate_raw) =
        view.find_section(SECTION_KIND_KERNEL_STATE)
            .ok_or(StateIoError::InvalidSectionPayload(
                StateSectionFailure::InvalidKernelState,
            ))?;
    let kernel_state = decode_kernel_state(kstate_raw)?;
    if meta.logical_epoch_id != kernel_state.epoch_id {
        return Err(StateIoError::InvalidSectionPayload(
            StateSectionFailure::EpochMismatch,
        ));
    }

    let (_, trace_raw) =
        view.find_section(SECTION_KIND_TRACE_BANK)
            .ok_or(StateIoError::InvalidSectionPayload(
                StateSectionFailure::InvalidTraceBank,
            ))?;
    let trace_bank = decode_trace_bank(trace_raw)?;

    let (_, bound_raw) =
        view.find_section(SECTION_KIND_BOUND_BANK)
            .ok_or(StateIoError::InvalidSectionPayload(
                StateSectionFailure::InvalidBoundBank,
            ))?;
    let bound_bank = decode_bound_bank(bound_raw, meta.bound_axis_count)?;

    Ok(DormantSpaceState {
        meta,
        kernel_state,
        trace_bank,
        bound_bank,
    })
}

/// Validates caller-level semantic expectations (`topology_crc32`, unused multi-parent epoch
/// slots `parent_count..4 == 0`, and irreversible confidential-to-public downgrade barrier) on an
/// already structurally verified [`DormantSpaceState`].
pub(crate) fn validate_state_load_expectation(
    state: &DormantSpaceState,
    expect: StateLoadExpectation,
) -> Result<(), StateIoError> {
    if state.meta.topology_crc32 != expect.topology_crc32 {
        return Err(StateIoError::TopologyCrcMismatch {
            expected: expect.topology_crc32,
            found: state.meta.topology_crc32,
        });
    }
    let p_count = usize::from(expect.parent_count);
    if p_count > MAX_LAYER_PARENTS {
        return Err(StateIoError::ReservedBitsNonZero);
    }
    for &unused in &state.meta.last_seen_parent_epochs[p_count..] {
        if unused != LogicalEpoch::ZERO {
            return Err(StateIoError::ReservedBitsNonZero);
        }
    }
    if !expect.is_local_only && state.has_confidential_markers() {
        return Err(StateIoError::ConfidentialDowngradeDenied);
    }
    Ok(())
}

/// Parses and fail-closed verifies an inner `.lmnkl` byte buffer against [`StateLoadExpectation`],
/// enforcing `CONTAINER_PROFILE_STATE`, zero outer `domain_tag`, schema v1 (`64 B`
/// `0x0100 SpaceStateMeta` with `[u32; 4]` parent epochs + `bound_axis_count` + `15 B` zero
/// reserved + `64 B` `0x0101 DormantPulse`), 3-section state parity (`KernelState`, `TraceBank`,
/// `BoundBank`), `topology_crc32`, unused parent-slot zeroes, and irreversible confidential-to-public
/// downgrade denial.
///
/// Note: Space identity binding (`space_binding_blake3`) is enforced cryptographically by the
/// outer `LMSL` Per-File Slot Seal frame ([`crate::seal::unseal_slot_bytes`]).
///
/// # Errors
/// Returns [`StateIoError`] on integrity, framing, schema, `topology_crc32`, reserved bits,
/// state-bank, or confidential downgrade-load violations.
pub fn decode_lmnkl_for_space_with_port(
    bytes: &[u8],
    expect: StateLoadExpectation,
    policy: &IntegrityPolicy,
    digest_port: &dyn DigestPort,
    sig_port: &dyn SignatureVerifierPort,
) -> Result<DormantSpaceState, StateIoError> {
    let state = decode_lmnkl_structural_with_port(bytes, policy, digest_port, sig_port)?;
    validate_state_load_expectation(&state, expect)?;
    Ok(state)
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
    out[30..32].copy_from_slice(&p.space_tag.to_le_bytes());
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
    out[44] = p.budget_remaining;
    out[45] = p.confidence_q7;
    out[46] = p.tension_q7;
    out[47] = p.tension_kind;
    out[48..64].copy_from_slice(&p.reserved);
    out
}

fn decode_pulse_le(b: &[u8]) -> Result<BoundaryPulse, StateIoError> {
    if b.len() != 64 {
        return Err(StateIoError::InvalidSectionPayload(
            StateSectionFailure::InvalidBoundaryPulse,
        ));
    }
    let mut reserved = [0u8; PULSE_RESERVED_LEN];
    reserved.copy_from_slice(&b[48..64]);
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
        space_tag: u16::from_le_bytes([b[30], b[31]]),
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
        budget_remaining: b[44],
        confidence_q7: b[45],
        tension_q7: b[46],
        tension_kind: b[47],
        reserved,
    };
    if !pulse.validate_invariants() {
        return Err(StateIoError::InvalidSectionPayload(
            StateSectionFailure::InvalidBoundaryPulse,
        ));
    }
    Ok(pulse)
}

fn encode_space_state_meta(m: &SpaceStateMeta) -> [u8; SPACE_STATE_META_BYTES] {
    let mut out = [0u8; SPACE_STATE_META_BYTES];
    out[0..4].copy_from_slice(&m.schema_version.to_le_bytes());
    out[4..8].copy_from_slice(&m.logical_epoch_id.to_le_bytes());
    out[8..16].copy_from_slice(&m.last_active_unix_sec.to_le_bytes());
    out[16..20].copy_from_slice(&m.decay_unit_sec.to_le_bytes());
    out[20..24].copy_from_slice(&m.topology_crc32.to_le_bytes());
    out[24..28].copy_from_slice(&m.phase_window_bits.to_le_bytes());
    out[28..32].copy_from_slice(&m.origin_flags.to_le_bytes());
    for (slot, epoch) in m.last_seen_parent_epochs.iter().enumerate() {
        let off = 32 + slot * 4;
        out[off..off + 4].copy_from_slice(&epoch.to_le_bytes());
    }
    out[48] = m.bound_axis_count;
    // Bytes 49..64 (15 B) remain zero-filled reserved room verified fail-closed on decode.
    out
}

fn decode_space_state_meta(
    b: &[u8],
    last_pulse: BoundaryPulse,
) -> Result<SpaceStateMeta, StateIoError> {
    if b.len() < 4 {
        return Err(StateIoError::InvalidSectionPayload(
            StateSectionFailure::SpaceStateMetaLengthMismatch,
        ));
    }
    let schema_version = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    if schema_version != LMNKL_SCHEMA_VERSION {
        return Err(StateIoError::UnsupportedSchema(schema_version));
    }
    if b.len() != SPACE_STATE_META_BYTES {
        return Err(StateIoError::InvalidSectionPayload(
            StateSectionFailure::SpaceStateMetaLengthMismatch,
        ));
    }
    let origin_flags = u32::from_le_bytes([b[28], b[29], b[30], b[31]]);
    if (origin_flags & !STATE_META_KNOWN_FLAGS) != 0 {
        return Err(StateIoError::ReservedBitsNonZero);
    }
    let bound_axis_count = b[48];
    if bound_axis_count == 0 || usize::from(bound_axis_count) > BOUND_BANK_MAX_AXES {
        return Err(StateIoError::InvalidSectionPayload(
            StateSectionFailure::InvalidBoundBank,
        ));
    }
    if b[49..64] != [0u8; 15] {
        return Err(StateIoError::ReservedBitsNonZero);
    }
    let mut last_seen_parent_epochs = [LogicalEpoch::ZERO; MAX_LAYER_PARENTS];
    for (slot, dst) in last_seen_parent_epochs.iter_mut().enumerate() {
        let off = 32 + slot * 4;
        *dst = LogicalEpoch::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]);
    }
    Ok(SpaceStateMeta {
        schema_version,
        logical_epoch_id: LogicalEpoch::from_le_bytes([b[4], b[5], b[6], b[7]]),
        last_active_unix_sec: WallClockSec::from_le_bytes([
            b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15],
        ]),
        decay_unit_sec: DecayUnitSec::from_le_bytes([b[16], b[17], b[18], b[19]]),
        topology_crc32: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
        phase_window_bits: u32::from_le_bytes([b[24], b[25], b[26], b[27]]),
        origin_flags,
        last_seen_parent_epochs,
        bound_axis_count,
        last_pulse,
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
    if b.len() != KERNEL_STATE_BYTES || b[16..20] != [0u8; 4] {
        return Err(StateIoError::InvalidSectionPayload(
            StateSectionFailure::InvalidKernelState,
        ));
    }
    let epoch_id = LogicalEpoch::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let resource_bound = decode_resource_bound(&b[4..12]);
    let residual_trace = decode_energy_trace(&b[12..16]);
    KernelState::from_verified_parts(epoch_id, resource_bound, residual_trace).ok_or(
        StateIoError::InvalidSectionPayload(StateSectionFailure::InvalidKernelState),
    )
}

fn encode_trace_bank(bank: &TraceBank<RUNTIME_TRACE_CAP>) -> Vec<u8> {
    let mut out = Vec::with_capacity(RUNTIME_TRACE_CAP * TRACE_SLOT_BYTES);
    for idx in 0..RUNTIME_TRACE_CAP {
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

fn decode_trace_bank(b: &[u8]) -> Result<TraceBank<RUNTIME_TRACE_CAP>, StateIoError> {
    if b.len() != RUNTIME_TRACE_CAP * TRACE_SLOT_BYTES {
        return Err(StateIoError::InvalidSectionPayload(
            StateSectionFailure::InvalidTraceBank,
        ));
    }
    let mut bank = TraceBank::empty();
    for idx in 0..RUNTIME_TRACE_CAP {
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
            return Err(StateIoError::InvalidSectionPayload(
                StateSectionFailure::InvalidTraceBank,
            ));
        }
    }
    Ok(bank)
}

fn encode_bound_bank(bank: &BoundBank<RUNTIME_BOUND_AXES>) -> Vec<u8> {
    let mut out = Vec::with_capacity(RUNTIME_BOUND_AXES * BOUND_AXIS_BYTES);
    let specs = bank.specs();
    let bounds = bank.as_slice();
    for i in 0..RUNTIME_BOUND_AXES {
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

fn decode_bound_bank(
    b: &[u8],
    bound_axis_count: u8,
) -> Result<BoundBank<RUNTIME_BOUND_AXES>, StateIoError> {
    let axes = usize::from(bound_axis_count);
    if axes == 0
        || axes > BOUND_BANK_MAX_AXES
        || axes != RUNTIME_BOUND_AXES
        || b.len() != axes * BOUND_AXIS_BYTES
    {
        return Err(StateIoError::InvalidSectionPayload(
            StateSectionFailure::InvalidBoundBank,
        ));
    }
    let mut specs = [PhysicalBoundSpec::new(1, 0, 1, 1, 0); RUNTIME_BOUND_AXES];
    let mut bounds = [ResourceBound::new(0); RUNTIME_BOUND_AXES];
    for i in 0..axes {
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
    BoundBank::from_parts(specs, bounds).ok_or(StateIoError::InvalidSectionPayload(
        StateSectionFailure::InvalidBoundBank,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::{CoreCryptoError, HashScheme, SigScheme};
    use crate::state_store::STATE_META_FLAG_LOCAL_ONLY;
    use liminika_core::compute_crc32_ieee;
    use liminika_liminal::{
        POLICY_TAG_LOCAL_ONLY, POLICY_TAG_SECRET, PULSE_FLAG_CROSS_KIND_TENSION,
        PULSE_FLAG_TIMELESS, RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, TENSION_KIND_INTER_TIMELESS,
    };

    #[derive(Clone, Copy)]
    struct StubCrypto;

    impl DigestPort for StubCrypto {
        fn digest_chunks(
            &self,
            scheme: HashScheme,
            chunks: &[&[u8]],
            out: &mut [u8],
        ) -> Result<usize, CoreCryptoError> {
            let need = scheme.digest_len();
            if out.len() < need {
                return Err(CoreCryptoError::BufferTooSmall);
            }
            let mut acc = Vec::new();
            acc.extend_from_slice(&scheme.code_u16().to_le_bytes());
            for c in chunks {
                acc.extend_from_slice(&(c.len() as u64).to_le_bytes());
                acc.extend_from_slice(c);
            }
            for i in 0..8usize {
                acc.push(i as u8);
                let crc = compute_crc32_ieee(&acc);
                out[i * 4..(i + 1) * 4].copy_from_slice(&crc.to_le_bytes());
            }
            Ok(need)
        }
    }

    impl SignatureVerifierPort for StubCrypto {
        fn validate_public_key(
            &self,
            scheme: SigScheme,
            pubkey: &[u8],
        ) -> Result<(), CoreCryptoError> {
            if pubkey.len() != scheme.public_key_len() || pubkey.iter().all(|&b| b == 0) {
                return Err(CoreCryptoError::InvalidKey);
            }
            Ok(())
        }

        fn verify_strict(
            &self,
            _scheme: SigScheme,
            _pubkey: &[u8],
            _message: &[u8],
            _signature: &[u8],
        ) -> Result<(), CoreCryptoError> {
            Err(CoreCryptoError::SignatureVerificationFailed)
        }
    }

    #[test]
    fn inner_lmnkl_v1_roundtrips_and_enforces_schema_downgrade_axes_and_reserved_bytes() {
        let crypto = StubCrypto;
        let mut pulse = BoundaryPulse::zeroed();
        pulse.epoch_id = LogicalEpoch::new(7);
        pulse.locality_sig = 0x1234_5678;
        pulse.parent_delta_epochs = 13;
        pulse.tension_port_mask = 0b0110;
        pulse.space_tag = 0x0042;
        pulse.pulse_flags = PULSE_FLAG_TIMELESS | PULSE_FLAG_CROSS_KIND_TENSION;
        pulse.tension_q7 = 88;
        pulse.tension_kind = TENSION_KIND_INTER_TIMELESS;
        assert!(pulse.validate_invariants());

        let mut kstate = KernelState::new(4_000, 0);
        kstate.epoch_id = LogicalEpoch::new(7);
        let bounds = [
            PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
            PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
        ];
        let expect = StateLoadExpectation {
            topology_crc32: 0xDEAD_BEEF,
            space_binding_blake3: [0x11u8; 32],
            is_local_only: false,
            parent_count: 2,
        };
        let state = DormantSpaceState {
            meta: SpaceStateMeta {
                schema_version: LMNKL_SCHEMA_VERSION,
                logical_epoch_id: LogicalEpoch::new(7),
                last_active_unix_sec: WallClockSec::new(1_700_000_000),
                decay_unit_sec: DecayUnitSec::DISABLED,
                topology_crc32: 0xDEAD_BEEF,
                phase_window_bits: 0b1010_0101,
                origin_flags: 0,
                last_seen_parent_epochs: [
                    LogicalEpoch::new(42),
                    LogicalEpoch::new(19),
                    LogicalEpoch::ZERO,
                    LogicalEpoch::ZERO,
                ],
                bound_axis_count: RUNTIME_BOUND_AXES as u8,
                last_pulse: pulse,
            },
            kernel_state: kstate,
            trace_bank: TraceBank::empty(),
            bound_bank: BoundBank::new(bounds, [4_000, 4_000]).unwrap(),
        };

        let encoded = encode_lmnkl_with_port(&state, &crypto, None).expect("encode inner");
        let reloaded = decode_lmnkl_for_space_with_port(
            &encoded,
            expect,
            &IntegrityPolicy::RequireContentHash,
            &crypto,
            &crypto,
        )
        .expect("decode inner");
        assert_eq!(reloaded, state);

        // Non-zero unused parent slot (parent_count = 1 while slot 1 == 19) fails closed.
        let bad_parent_count = StateLoadExpectation {
            parent_count: 1,
            ..expect
        };
        assert_eq!(
            decode_lmnkl_for_space_with_port(
                &encoded,
                bad_parent_count,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto,
            )
            .unwrap_err(),
            StateIoError::ReservedBitsNonZero
        );

        // Wrong topology_crc32 fails closed.
        let bad_topo = StateLoadExpectation {
            topology_crc32: 0xBEEF_DEAD,
            ..expect
        };
        assert_eq!(
            decode_lmnkl_for_space_with_port(
                &encoded,
                bad_topo,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto
            )
            .unwrap_err(),
            StateIoError::TopologyCrcMismatch {
                expected: 0xBEEF_DEAD,
                found: 0xDEAD_BEEF,
            }
        );

        // Unsupported legacy schema v5 fails closed.
        let mut legacy = state.clone();
        legacy.meta.schema_version = 5;
        let v5_bytes = encode_lmnkl_with_port(&legacy, &crypto, None).expect("v5");
        assert_eq!(
            decode_lmnkl_for_space_with_port(
                &v5_bytes,
                expect,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto
            )
            .unwrap_err(),
            StateIoError::UnsupportedSchema(5)
        );

        // Confidential markers fail closed on public target.
        let mut secret_state = state.clone();
        secret_state.meta.origin_flags = STATE_META_FLAG_LOCAL_ONLY;
        secret_state.meta.last_pulse.active_tag_mask = POLICY_TAG_SECRET;
        secret_state.meta.last_pulse.taint_restrict_mask = RESTRICT_NO_EGRESS;
        assert!(secret_state.trace_bank.restore_slot(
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
        let secret_bytes = encode_lmnkl_with_port(&secret_state, &crypto, None).expect("secret");
        assert_eq!(
            decode_lmnkl_for_space_with_port(
                &secret_bytes,
                expect,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto
            )
            .unwrap_err(),
            StateIoError::ConfidentialDowngradeDenied
        );
        let expect_local = StateLoadExpectation {
            is_local_only: true,
            ..expect
        };
        assert!(
            decode_lmnkl_for_space_with_port(
                &secret_bytes,
                expect_local,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto
            )
            .is_ok()
        );

        // Reserved origin_flags, invalid bound_axis_count (0 / 9), and reserved 15-byte tail
        // (@49..64) fail closed.
        let mut bad_flags = state.clone();
        bad_flags.meta.origin_flags = 1u32 << 5;
        assert_eq!(
            encode_lmnkl_with_port(&bad_flags, &crypto, None).unwrap_err(),
            StateIoError::ReservedBitsNonZero
        );
        let mut raw_meta = encode_space_state_meta(&bad_flags.meta);
        assert_eq!(raw_meta.len(), 64);
        raw_meta[28..32].copy_from_slice(&0u32.to_le_bytes());
        raw_meta[48] = 0;
        assert_eq!(
            decode_space_state_meta(&raw_meta, pulse).unwrap_err(),
            StateIoError::InvalidSectionPayload(StateSectionFailure::InvalidBoundBank)
        );
        raw_meta[48] = 9;
        assert_eq!(
            decode_space_state_meta(&raw_meta, pulse).unwrap_err(),
            StateIoError::InvalidSectionPayload(StateSectionFailure::InvalidBoundBank)
        );
        raw_meta[48] = RUNTIME_BOUND_AXES as u8;
        raw_meta[49] = 1;
        assert_eq!(
            decode_space_state_meta(&raw_meta, pulse).unwrap_err(),
            StateIoError::ReservedBitsNonZero
        );
        raw_meta[49] = 0;
        raw_meta[63] = 1;
        assert_eq!(
            decode_space_state_meta(&raw_meta, pulse).unwrap_err(),
            StateIoError::ReservedBitsNonZero
        );

        // Unknown / smuggled extension section (0x0102) inside a validly sealed `.lmnkl`
        // container must fail closed under Positive-Only section validation.
        let valid_meta = encode_space_state_meta(&state.meta);
        let valid_pulse = encode_pulse_le(&state.meta.last_pulse);
        let valid_kstate = encode_kernel_state(&state.kernel_state);
        let valid_trace = encode_trace_bank(&state.trace_bank);
        let valid_bound = encode_bound_bank(&state.bound_bank);
        let smuggled_sections = [
            SectionInput {
                kind: SECTION_KIND_TRACE_BANK,
                flags: 0,
                payload: &valid_trace,
            },
            SectionInput {
                kind: SECTION_KIND_BOUND_BANK,
                flags: 0,
                payload: &valid_bound,
            },
            SectionInput {
                kind: SECTION_KIND_KERNEL_STATE,
                flags: 0,
                payload: &valid_kstate,
            },
            SectionInput {
                kind: SECTION_SPACE_STATE_META,
                flags: 0,
                payload: &valid_meta,
            },
            SectionInput {
                kind: SECTION_DORMANT_PULSE,
                flags: 0,
                payload: &valid_pulse,
            },
            SectionInput {
                kind: 0x0102,
                flags: 0,
                payload: b"smuggled",
            },
        ];
        let smuggled_bytes = seal_container_sections_with_port(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL,
            state.meta.topology_crc32,
            CONTAINER_DOMAIN_TAG_CORE,
            &smuggled_sections,
            &crypto,
            None,
        )
        .expect("seal smuggled container");
        assert_eq!(
            decode_lmnkl_structural_with_port(
                &smuggled_bytes,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto
            )
            .unwrap_err(),
            StateIoError::Container(ContainerError::InvalidArgument)
        );

        // Missing SpaceStateMeta, meta length mismatch, invalid pulse, invalid kernel state,
        // epoch mismatch, and invalid trace bank each report their exact StateSectionFailure.
        let missing_meta_bytes = seal_container_sections_with_port(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL,
            state.meta.topology_crc32,
            CONTAINER_DOMAIN_TAG_CORE,
            &[SectionInput {
                kind: SECTION_DORMANT_PULSE,
                flags: 0,
                payload: &valid_pulse,
            }],
            &crypto,
            None,
        )
        .expect("seal missing meta");
        assert_eq!(
            decode_lmnkl_structural_with_port(
                &missing_meta_bytes,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto
            )
            .unwrap_err(),
            StateIoError::InvalidSectionPayload(StateSectionFailure::MissingSpaceStateMeta)
        );
        assert_eq!(
            decode_space_state_meta(&[1u8, 0, 0, 0, 0, 0, 0, 0], pulse).unwrap_err(),
            StateIoError::InvalidSectionPayload(StateSectionFailure::SpaceStateMetaLengthMismatch)
        );
        assert_eq!(
            decode_pulse_le(&[0u8; 8]).unwrap_err(),
            StateIoError::InvalidSectionPayload(StateSectionFailure::InvalidBoundaryPulse)
        );
        assert_eq!(
            decode_kernel_state(&[0u8; 4]).unwrap_err(),
            StateIoError::InvalidSectionPayload(StateSectionFailure::InvalidKernelState)
        );
        assert_eq!(
            decode_trace_bank(&[0u8; 4]).unwrap_err(),
            StateIoError::InvalidSectionPayload(StateSectionFailure::InvalidTraceBank)
        );
        let mut mismatch_kstate = state.kernel_state;
        mismatch_kstate.epoch_id = LogicalEpoch::new(999);
        let mismatch_kstate_bytes = encode_kernel_state(&mismatch_kstate);
        let mismatch_bytes = seal_container_sections_with_port(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT | CONTAINER_FLAG_LOCAL,
            state.meta.topology_crc32,
            CONTAINER_DOMAIN_TAG_CORE,
            &[
                SectionInput {
                    kind: SECTION_KIND_TRACE_BANK,
                    flags: 0,
                    payload: &valid_trace,
                },
                SectionInput {
                    kind: SECTION_KIND_BOUND_BANK,
                    flags: 0,
                    payload: &valid_bound,
                },
                SectionInput {
                    kind: SECTION_KIND_KERNEL_STATE,
                    flags: 0,
                    payload: &mismatch_kstate_bytes,
                },
                SectionInput {
                    kind: SECTION_SPACE_STATE_META,
                    flags: 0,
                    payload: &valid_meta,
                },
                SectionInput {
                    kind: SECTION_DORMANT_PULSE,
                    flags: 0,
                    payload: &valid_pulse,
                },
            ],
            &crypto,
            None,
        )
        .expect("seal epoch mismatch");
        assert_eq!(
            decode_lmnkl_structural_with_port(
                &mismatch_bytes,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto
            )
            .unwrap_err(),
            StateIoError::InvalidSectionPayload(StateSectionFailure::EpochMismatch)
        );
    }

    #[test]
    fn lmnkl_rejects_missing_local_flags_unsigned_policy_bad_domain_tag_and_wrong_profile() {
        use crate::integrity_codec::VerifyingPublicKey;
        use liminika_core::{CONTAINER_PROFILE_CACHE, encode_container, required_container_len};

        let crypto = StubCrypto;
        let unsigned_sec = [SectionInput {
            kind: SECTION_KIND_KERNEL_STATE,
            flags: 0,
            payload: &[1u8; 20],
        }];
        let missing_flags_len = required_container_len(&unsigned_sec).expect("len");
        let mut missing_flags_buf = vec![0u8; missing_flags_len];
        let n = encode_container(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_SNAPSHOT, // missing CONTAINER_FLAG_LOCAL
            0,
            0,
            &unsigned_sec,
            &mut missing_flags_buf,
        )
        .expect("encode");
        missing_flags_buf.truncate(n);
        assert_eq!(
            decode_lmnkl_for_space_with_port(
                &missing_flags_buf,
                StateLoadExpectation {
                    topology_crc32: 0,
                    space_binding_blake3: [0u8; 32],
                    is_local_only: true,
                    parent_count: 0,
                },
                &IntegrityPolicy::AllowUnsigned,
                &crypto,
                &crypto,
            ),
            Err(StateIoError::MissingLocalSnapshotFlags)
        );

        let mut pulse = BoundaryPulse::zeroed();
        pulse.epoch_id = LogicalEpoch::new(7);
        let mut kstate = KernelState::new(4_000, 0);
        kstate.epoch_id = LogicalEpoch::new(7);
        let bounds = [
            PhysicalBoundSpec::new(24_000, 2_000, 2, 16, 40),
            PhysicalBoundSpec::new(22_000, 2_000, 2, 16, 40),
        ];
        let state = DormantSpaceState {
            meta: SpaceStateMeta {
                schema_version: LMNKL_SCHEMA_VERSION,
                logical_epoch_id: LogicalEpoch::new(7),
                last_active_unix_sec: WallClockSec::new(1_700_000_000),
                decay_unit_sec: DecayUnitSec::DISABLED,
                topology_crc32: 0xDEAD_BEEF,
                phase_window_bits: 0,
                origin_flags: STATE_META_FLAG_LOCAL_ONLY,
                last_seen_parent_epochs: [LogicalEpoch::ZERO; 4],
                bound_axis_count: RUNTIME_BOUND_AXES as u8,
                last_pulse: pulse,
            },
            kernel_state: kstate,
            trace_bank: TraceBank::empty(),
            bound_bank: BoundBank::new(bounds, [4_000, 4_000]).expect("bounds"),
        };
        let expect_local = StateLoadExpectation {
            topology_crc32: 0xDEAD_BEEF,
            space_binding_blake3: [0x11u8; 32],
            is_local_only: true,
            parent_count: 0,
        };
        let unsigned_lmnkl = encode_lmnkl_with_port(&state, &crypto, None).expect("encode");
        let vk = VerifyingPublicKey::from_bytes_with_port([0x77u8; 32], &crypto).expect("vk");
        assert!(matches!(
            decode_lmnkl_for_space_with_port(
                &unsigned_lmnkl,
                expect_local,
                &IntegrityPolicy::RequireSignature(vk),
                &crypto,
                &crypto,
            ),
            Err(StateIoError::Integrity(
                IntegrityError::PolicyRequirementUnmet
            ))
        ));

        let bad_ts_lmnkl = seal_container_sections_with_port(
            CONTAINER_PROFILE_STATE,
            CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT,
            0xDEAD_BEEF,
            1_760_000_000,
            &[],
            &crypto,
            None,
        )
        .expect("seal non-zero domain_tag");
        assert_eq!(
            decode_lmnkl_for_space_with_port(
                &bad_ts_lmnkl,
                expect_local,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto,
            ),
            Err(StateIoError::Container(ContainerError::Corrupted))
        );

        let bad_prof_lmnkl = seal_container_sections_with_port(
            CONTAINER_PROFILE_CACHE,
            CONTAINER_FLAG_LOCAL | CONTAINER_FLAG_SNAPSHOT,
            0xDEAD_BEEF,
            0,
            &[],
            &crypto,
            None,
        )
        .expect("seal wrong-profile");
        assert_eq!(
            decode_lmnkl_for_space_with_port(
                &bad_prof_lmnkl,
                expect_local,
                &IntegrityPolicy::RequireContentHash,
                &crypto,
                &crypto,
            ),
            Err(StateIoError::Container(ContainerError::Corrupted))
        );
    }
}
