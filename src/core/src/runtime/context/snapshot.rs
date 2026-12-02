// name: src/core/src/runtime/context/snapshot.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single-source-of-truth `.lmnk` binary runtime snapshot codec ([`RuntimeSnapshotRecord`]) and
//! [`RuntimeContext`] serialization/deserialization (`#![no_std]`, zero heap allocation).

use super::{
    LMNK_RUNTIME_SNAPSHOT_PAYLOAD_BYTES, LMNK_RUNTIME_SNAPSHOT_TOTAL_BYTES, Result, RuntimeContext,
};
use crate::drivers::{
    DistortionTension, EGO_SYMMETRY_KNOWN_FLAGS, EgoSymmetryConfig, EntropyController,
    EntropyState, EnvelopeBounds, EnvelopeState, HOST_IMMUTABLE_PINNED_COMPUTE_MASK,
    SPINE_BYPASS_VETO_KNOWN_MASK, SPINE_CONTROL_KNOWN_FLAGS, SPINE_ENTROPY_Q15_ONE,
    SystemSpineState,
};
use crate::foundation::{Pod, RopePairLayout, branchless_is_finite_f32};
use crate::liminal::{
    BoundaryPulse, LMNK_ERR_BUFFER_TOO_SMALL, LMNK_ERR_CONTAINER_CORRUPTED,
    LMNK_ERR_EPHEMERAL_PERSIST_DENIED, RESTRICT_EPHEMERAL,
};
use crate::runtime::storage::{
    LMNK_CONTAINER_FLAG_RUNTIME_SNAPSHOT, LMNK_SECTION_RUNTIME_SNAPSHOT, LmnkContainerView,
    LmnkSectionInput, write_container_sections_to_bytes,
};
use crate::stigmergy::{
    CorePrimitiveState, DEFAULT_SUBSTRATE_CAPACITY, LedgerSlot, PhaseSteeringEngine,
};

/// Canonical deterministic Unix epoch timestamp stamped into standalone runtime snapshots (`0` wall-clock I/O).
pub const LMNK_DETERMINISTIC_SNAPSHOT_EPOCH_SEC: u64 = 1_774_900_000;

/// Canonical byte offsets inside a `LMNK_SECTION_RUNTIME_SNAPSHOT` payload (`512 B`).
const OFF_STEP_COUNTER: usize = 0;
const OFF_ACTIVE_COUNT: usize = 8;
const OFF_REPULSION_THRESHOLD: usize = 12;
const OFF_LAST_ENTROPY: usize = 16;
const OFF_SLOT_ENABLED_MASK: usize = 20;
const OFF_SLOT_PINNED_MASK: usize = 21;
const OFF_SLOT_REPULSION_MASK: usize = 22;
const OFF_SLOT_SANDBOX_MASK: usize = 23;
const OFF_COUPLING_MATRIX: usize = 24;
const OFF_SLOT_WEIGHTS: usize = 32;
const OFF_ENTROPY_STATE: usize = 64;
const OFF_LAST_TRAIL_ID: usize = 96;
const OFF_HEAD_DIM: usize = 100;
const OFF_NUM_HEADS: usize = 104;
const OFF_ROTARY_DIM: usize = 108;
const OFF_ROPE_LAYOUT: usize = 112;
const OFF_RESERVED_GEOM: usize = 113;
const RESERVED_GEOM_LEN: usize = 15;
const OFF_LEDGER_SLOT: usize = 128;
const OFF_CORE_PRIMITIVES: usize = 192;
const OFF_EGO_SYMMETRY: usize = 256;
const OFF_DISTORTION_TENSION: usize = 272;
const OFF_RESERVED_EGO_TAIL: usize = 304;
const RESERVED_EGO_TAIL_LEN: usize = 16;
const OFF_SYSTEM_SPINE: usize = 320;
const OFF_ENVELOPE_STATE: usize = 352;
const OFF_ENVELOPE_BOUNDS: usize = 416;
const OFF_LAST_BOUNDARY_PULSE: usize = 448;

#[inline(always)]
const fn validate_ego_symmetry_invariants(cfg: &EgoSymmetryConfig) -> bool {
    (cfg.config_flags & !EGO_SYMMETRY_KNOWN_FLAGS) == 0
        && cfg.requested_scale_q7 <= 127
        && cfg.repulse_center_q7 <= 127
        && cfg.min_conflict_delta_q7 <= 127
        && cfg.reserved[0] == 0
        && cfg.reserved[1] == 0
        && cfg.reserved[2] == 0
        && cfg.reserved[3] == 0
        && cfg.reserved[4] == 0
        && cfg.reserved[5] == 0
}

#[inline(always)]
const fn validate_distortion_tension_invariants(t: &DistortionTension) -> bool {
    t.tension_q7 <= 127
        && t.deadband_low_q7 <= 127
        && t.deadband_high_q7 <= 127
        && t.effective_ego_scale_q7 <= 127
        && t.boundary_sensitivity_q7 <= 127
        && t.state_code <= 2
        && t.last_ego_delta_norm_q7 <= 127
        && t.attribution_tag <= 7
        && t.guard_proximity_q7 <= 127
        && t.exit_entropy_q7 <= 127
        && t.reserved_align[0] == 0
        && t.reserved_align[1] == 0
        && t.reserved_align[2] == 0
        && t.reserved_align[3] == 0
}

/// Validated, alignment-independent single-source-of-truth representation of a
/// `LMNK_SECTION_RUNTIME_SNAPSHOT` payload (`512 B`).
///
/// Both [`RuntimeContext`] and downstream host state managers decode, validate, enforce pin
/// floors, and reconcile runtime snapshots exclusively through this record so no caller duplicates
/// raw payload offsets or skips validation of bytes `0..320`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuntimeSnapshotRecord {
    /// Monotonic substrate step counter (`offset 0..8`).
    pub step_counter: u64,
    /// Number of active anchors in the substrate (`offset 8..12`).
    pub active_count: u32,
    /// Bloom repulsion threshold (`0..=255`, stored as `u32` at `offset 12..16`).
    pub repulsion_threshold: u8,
    /// Last observed normalized entropy $\tilde{H}$ (`offset 16..20`).
    pub last_entropy_h_tilde: f32,
    /// Active domain slot enable mask (`offset 20`).
    pub slot_enabled_mask: u8,
    /// Pinned domain slot mask (`offset 21`).
    pub slot_pinned_mask: u8,
    /// Repulsion domain slot mask (`offset 22`).
    pub slot_repulsion_mask: u8,
    /// Sandbox domain slot mask (`offset 23`).
    pub slot_sandbox_mask: u8,
    /// 8x8 inter-domain coupling matrix (`offset 24..32`).
    pub coupling_matrix_8x8: u64,
    /// Per-slot coupling weights (`offset 32..64`).
    pub slot_weights: [f32; 8],
    /// Adaptive entropy controller state (`offset 64..96`).
    pub entropy_state: EntropyState,
    /// Last selected pointer trail identifier (`offset 96..100`).
    pub last_selected_trail_id: u32,
    /// Persisted attention head dimension (`0` for non-RoPE generic mode, `offset 100..104`).
    pub head_dim: u32,
    /// Persisted attention head count (`0` for non-RoPE generic mode, `offset 104..108`).
    pub num_heads: u32,
    /// Persisted rotary dimension (`0` for non-RoPE generic mode, `offset 108..112`).
    pub rotary_dim: u32,
    /// Persisted RoPE pair layout (`0` = Interleaved, `1` = HalfSplit, `offset 112`).
    pub rope_layout: u8,
    /// Fast-path ledger slot (`offset 128..192`).
    pub ledger_slot: LedgerSlot,
    /// 64-byte foundational core primitive state (`Liminal` + `Stigmergic`, `offset 192..256`).
    pub core_primitives: CorePrimitiveState,
    /// 16-byte permanent Ego symmetry-breaking configuration (`offset 256..272`).
    pub ego_symmetry: EgoSymmetryConfig,
    /// 32-byte asymmetric homeostatic restoring tension (`offset 272..304`).
    pub distortion_tension: DistortionTension,
    /// System spine control state (`offset 320..352`).
    pub system_spine: SystemSpineState,
    /// Adaptive safety envelope state (`offset 352..416`).
    pub envelope: EnvelopeState,
    /// Immutable and adaptive safety envelope bounds (`offset 416..448`).
    pub envelope_bounds: EnvelopeBounds,
    /// Last recorded unified 64-byte boundary pulse (`offset 448..512`).
    pub last_boundary_pulse: BoundaryPulse,
}

impl RuntimeSnapshotRecord {
    /// Captures a [`RuntimeSnapshotRecord`] directly from a live [`RuntimeContext`].
    #[inline]
    #[must_use]
    pub const fn from_context(ctx: &RuntimeContext) -> Self {
        Self {
            step_counter: ctx.substrate.step_counter,
            active_count: ctx.substrate.active_count,
            repulsion_threshold: ctx.substrate.repulsion_threshold,
            last_entropy_h_tilde: ctx.substrate.last_entropy_h_tilde,
            slot_enabled_mask: ctx.substrate.slot_enabled_mask,
            slot_pinned_mask: ctx.substrate.slot_pinned_mask,
            slot_repulsion_mask: ctx.substrate.slot_repulsion_mask,
            slot_sandbox_mask: ctx.substrate.slot_sandbox_mask,
            coupling_matrix_8x8: ctx.substrate.coupling_matrix_8x8,
            slot_weights: ctx.substrate.slot_weights,
            entropy_state: ctx.entropy_controller.state(),
            last_selected_trail_id: ctx.substrate.last_selected_trail_id,
            head_dim: ctx.raw_config.head_dim,
            num_heads: ctx.raw_config.num_heads,
            rotary_dim: ctx.raw_config.rotary_dim,
            rope_layout: ctx.raw_config.rope_layout,
            ledger_slot: ctx.substrate.ledger_slot,
            core_primitives: ctx.core_primitives,
            ego_symmetry: ctx.ego_symmetry,
            distortion_tension: ctx.distortion_tension,
            system_spine: ctx.system_spine,
            envelope: ctx.envelope,
            envelope_bounds: ctx.envelope_bounds,
            last_boundary_pulse: ctx.last_boundary_pulse,
        }
    }

    /// Decodes and validates all `512` bytes of a raw `LMNK_SECTION_RUNTIME_SNAPSHOT` payload
    /// fail-closed (checking finite scalars, runtime geometry, zero-initialized reserved bytes,
    /// `EntropyState`, `SystemSpineState`, `EnvelopeState`, `EnvelopeBounds`, and `BoundaryPulse`).
    ///
    /// # Errors
    /// Returns [`LMNK_ERR_EPHEMERAL_PERSIST_DENIED`] if the persisted `BoundaryPulse` carries
    /// `RESTRICT_EPHEMERAL`, or [`LMNK_ERR_CONTAINER_CORRUPTED`] if the payload length mismatches
    /// or any invariant across bytes `0..512` fails.
    #[inline]
    pub fn decode_validated(raw: &[u8], max_active_count: u32) -> Result<Self> {
        if raw.len() != LMNK_RUNTIME_SNAPSHOT_PAYLOAD_BYTES {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }

        let read_u32 = |off: usize| -> Result<u32> {
            let s = raw.get(off..off + 4).ok_or(LMNK_ERR_CONTAINER_CORRUPTED)?;
            let arr = <[u8; 4]>::try_from(s).map_err(|_| LMNK_ERR_CONTAINER_CORRUPTED)?;
            Ok(u32::from_le_bytes(arr))
        };
        let read_u64 = |off: usize| -> Result<u64> {
            let s = raw.get(off..off + 8).ok_or(LMNK_ERR_CONTAINER_CORRUPTED)?;
            let arr = <[u8; 8]>::try_from(s).map_err(|_| LMNK_ERR_CONTAINER_CORRUPTED)?;
            Ok(u64::from_le_bytes(arr))
        };
        let read_u8 = |off: usize| -> Result<u8> {
            raw.get(off).copied().ok_or(LMNK_ERR_CONTAINER_CORRUPTED)
        };

        let step_counter = read_u64(OFF_STEP_COUNTER)?;
        let active_count = read_u32(OFF_ACTIVE_COUNT)?;
        let repulsion_threshold_u32 = read_u32(OFF_REPULSION_THRESHOLD)?;
        let last_entropy_h_tilde = f32::from_bits(read_u32(OFF_LAST_ENTROPY)?);
        let slot_enabled_mask = read_u8(OFF_SLOT_ENABLED_MASK)?;
        let slot_pinned_mask = read_u8(OFF_SLOT_PINNED_MASK)?;
        let slot_repulsion_mask = read_u8(OFF_SLOT_REPULSION_MASK)?;
        let slot_sandbox_mask = read_u8(OFF_SLOT_SANDBOX_MASK)?;
        let coupling_matrix_8x8 = read_u64(OFF_COUPLING_MATRIX)?;

        let mut slot_weights = [0.0f32; 8];
        for (idx, dst) in slot_weights.iter_mut().enumerate() {
            let w = f32::from_bits(read_u32(OFF_SLOT_WEIGHTS + idx * 4)?);
            if !branchless_is_finite_f32(w) {
                return Err(LMNK_ERR_CONTAINER_CORRUPTED);
            }
            *dst = w;
        }

        if !branchless_is_finite_f32(last_entropy_h_tilde) {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }
        let cap_limit = max_active_count.max(DEFAULT_SUBSTRATE_CAPACITY);
        if active_count > cap_limit || repulsion_threshold_u32 > u32::from(u8::MAX) {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }

        let entropy_state = EntropyState::read_unaligned_from(raw, OFF_ENTROPY_STATE)
            .map_err(|_| LMNK_ERR_CONTAINER_CORRUPTED)?;
        if !branchless_is_finite_f32(entropy_state.moving_z_entropy)
            || !branchless_is_finite_f32(entropy_state.bifurcation_threshold)
            || !branchless_is_finite_f32(entropy_state.singularity_eps)
            || !branchless_is_finite_f32(entropy_state.sliding_entropy_rate)
            || !branchless_is_finite_f32(entropy_state.repulsion_gain)
            || !branchless_is_finite_f32(entropy_state.sample_temperature)
            || entropy_state.active_branch_mode > 2
        {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }

        let last_selected_trail_id = read_u32(OFF_LAST_TRAIL_ID)?;
        let head_dim = read_u32(OFF_HEAD_DIM)?;
        let num_heads = read_u32(OFF_NUM_HEADS)?;
        let rotary_dim = read_u32(OFF_ROTARY_DIM)?;
        let rope_layout = read_u8(OFF_ROPE_LAYOUT)?;

        let reserved_geom = raw
            .get(OFF_RESERVED_GEOM..OFF_RESERVED_GEOM + RESERVED_GEOM_LEN)
            .ok_or(LMNK_ERR_CONTAINER_CORRUPTED)?;
        if reserved_geom.iter().any(|&b| b != 0) {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }

        if !super::is_valid_runtime_geometry(head_dim, num_heads, rotary_dim, rope_layout, 32)
            || head_dim > u32::from(u16::MAX)
            || num_heads > u32::from(u16::MAX)
            || RopePairLayout::from_u8(rope_layout).is_err()
        {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }
        let _ = PhaseSteeringEngine::new_or_disabled(head_dim, num_heads)
            .map_err(|_| LMNK_ERR_CONTAINER_CORRUPTED)?;

        let ledger_slot = LedgerSlot::read_unaligned_from(raw, OFF_LEDGER_SLOT)
            .map_err(|_| LMNK_ERR_CONTAINER_CORRUPTED)?;
        let core_primitives = CorePrimitiveState::read_unaligned_from(raw, OFF_CORE_PRIMITIVES)
            .map_err(|_| LMNK_ERR_CONTAINER_CORRUPTED)?;
        let ego_symmetry = EgoSymmetryConfig::read_unaligned_from(raw, OFF_EGO_SYMMETRY)
            .map_err(|_| LMNK_ERR_CONTAINER_CORRUPTED)?;
        if !validate_ego_symmetry_invariants(&ego_symmetry) {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }
        let distortion_tension =
            DistortionTension::read_unaligned_from(raw, OFF_DISTORTION_TENSION)
                .map_err(|_| LMNK_ERR_CONTAINER_CORRUPTED)?;
        if !validate_distortion_tension_invariants(&distortion_tension) {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }
        let reserved_ego_tail = raw
            .get(OFF_RESERVED_EGO_TAIL..OFF_RESERVED_EGO_TAIL + RESERVED_EGO_TAIL_LEN)
            .ok_or(LMNK_ERR_CONTAINER_CORRUPTED)?;
        if reserved_ego_tail.iter().any(|&b| b != 0) {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }
        let mut system_spine = SystemSpineState::read_unaligned_from(raw, OFF_SYSTEM_SPINE)
            .map_err(|_| LMNK_ERR_CONTAINER_CORRUPTED)?;

        if (system_spine.control_flags & !SPINE_CONTROL_KNOWN_FLAGS) != 0
            || system_spine.last_observed_entropy_q15 > SPINE_ENTROPY_Q15_ONE
            || (system_spine.last_veto_mask & !SPINE_BYPASS_VETO_KNOWN_MASK) != 0
        {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }
        if system_spine.max_observe_stride == 0 {
            system_spine.max_observe_stride = 1;
        }

        let envelope = EnvelopeState::read_unaligned_from(raw, OFF_ENVELOPE_STATE)
            .map_err(|_| LMNK_ERR_CONTAINER_CORRUPTED)?;
        if !envelope.validate_invariants() {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }

        let envelope_bounds = EnvelopeBounds::read_unaligned_from(raw, OFF_ENVELOPE_BOUNDS)
            .map_err(|_| LMNK_ERR_CONTAINER_CORRUPTED)?;
        if !envelope_bounds.validate_invariants() {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }

        let last_boundary_pulse = BoundaryPulse::read_unaligned_from(raw, OFF_LAST_BOUNDARY_PULSE)
            .map_err(|_| LMNK_ERR_CONTAINER_CORRUPTED)?;
        if !last_boundary_pulse.validate_invariants() {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }
        if (last_boundary_pulse.taint_restrict_mask & RESTRICT_EPHEMERAL) != 0 {
            return Err(LMNK_ERR_EPHEMERAL_PERSIST_DENIED);
        }

        Ok(Self {
            step_counter,
            active_count,
            repulsion_threshold: repulsion_threshold_u32 as u8,
            last_entropy_h_tilde,
            slot_enabled_mask,
            slot_pinned_mask,
            slot_repulsion_mask,
            slot_sandbox_mask,
            coupling_matrix_8x8,
            slot_weights,
            entropy_state,
            last_selected_trail_id,
            head_dim,
            num_heads,
            rotary_dim,
            rope_layout,
            ledger_slot,
            core_primitives,
            ego_symmetry,
            distortion_tension,
            system_spine,
            envelope,
            envelope_bounds,
            last_boundary_pulse,
        })
    }

    /// Decodes and validates a `512`-byte snapshot payload using [`DEFAULT_SUBSTRATE_CAPACITY`].
    ///
    /// # Errors
    /// Returns [`LMNK_ERR_EPHEMERAL_PERSIST_DENIED`] if `RESTRICT_EPHEMERAL` taint is set, or
    /// [`LMNK_ERR_CONTAINER_CORRUPTED`] on any structural or invariant violation.
    #[inline]
    pub fn decode_validated_default(raw: &[u8]) -> Result<Self> {
        Self::decode_validated(raw, DEFAULT_SUBSTRATE_CAPACITY)
    }

    /// Encodes this record into a canonical `512`-byte Little-Endian snapshot payload with
    /// zero-initialized reserved bytes.
    ///
    /// # Errors
    /// Returns [`LMNK_ERR_EPHEMERAL_PERSIST_DENIED`] if `last_boundary_pulse` carries
    /// `RESTRICT_EPHEMERAL`, or [`LMNK_ERR_CONTAINER_CORRUPTED`] if `ego_symmetry`,
    /// `distortion_tension`, or `last_boundary_pulse` violates structural invariants.
    #[inline]
    pub fn encode_to_bytes(
        &self,
        dst: &mut [u8; LMNK_RUNTIME_SNAPSHOT_PAYLOAD_BYTES],
    ) -> Result<()> {
        if !validate_ego_symmetry_invariants(&self.ego_symmetry)
            || !validate_distortion_tension_invariants(&self.distortion_tension)
            || !self.last_boundary_pulse.validate_invariants()
        {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }
        if (self.last_boundary_pulse.taint_restrict_mask & RESTRICT_EPHEMERAL) != 0 {
            return Err(LMNK_ERR_EPHEMERAL_PERSIST_DENIED);
        }
        dst.fill(0);
        dst[OFF_STEP_COUNTER..OFF_STEP_COUNTER + 8]
            .copy_from_slice(&self.step_counter.to_le_bytes());
        dst[OFF_ACTIVE_COUNT..OFF_ACTIVE_COUNT + 4]
            .copy_from_slice(&self.active_count.to_le_bytes());
        dst[OFF_REPULSION_THRESHOLD..OFF_REPULSION_THRESHOLD + 4]
            .copy_from_slice(&u32::from(self.repulsion_threshold).to_le_bytes());
        dst[OFF_LAST_ENTROPY..OFF_LAST_ENTROPY + 4]
            .copy_from_slice(&self.last_entropy_h_tilde.to_le_bytes());
        dst[OFF_SLOT_ENABLED_MASK] = self.slot_enabled_mask;
        dst[OFF_SLOT_PINNED_MASK] = self.slot_pinned_mask;
        dst[OFF_SLOT_REPULSION_MASK] = self.slot_repulsion_mask;
        dst[OFF_SLOT_SANDBOX_MASK] = self.slot_sandbox_mask;
        dst[OFF_COUPLING_MATRIX..OFF_COUPLING_MATRIX + 8]
            .copy_from_slice(&self.coupling_matrix_8x8.to_le_bytes());
        for (idx, &w) in self.slot_weights.iter().enumerate() {
            let off = OFF_SLOT_WEIGHTS + idx * 4;
            dst[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }

        self.entropy_state
            .write_unaligned_to(dst, OFF_ENTROPY_STATE)?;

        dst[OFF_LAST_TRAIL_ID..OFF_LAST_TRAIL_ID + 4]
            .copy_from_slice(&self.last_selected_trail_id.to_le_bytes());
        dst[OFF_HEAD_DIM..OFF_HEAD_DIM + 4].copy_from_slice(&self.head_dim.to_le_bytes());
        dst[OFF_NUM_HEADS..OFF_NUM_HEADS + 4].copy_from_slice(&self.num_heads.to_le_bytes());
        dst[OFF_ROTARY_DIM..OFF_ROTARY_DIM + 4].copy_from_slice(&self.rotary_dim.to_le_bytes());
        dst[OFF_ROPE_LAYOUT] = self.rope_layout;

        self.ledger_slot.write_unaligned_to(dst, OFF_LEDGER_SLOT)?;
        self.core_primitives
            .write_unaligned_to(dst, OFF_CORE_PRIMITIVES)?;
        self.ego_symmetry
            .write_unaligned_to(dst, OFF_EGO_SYMMETRY)?;
        self.distortion_tension
            .write_unaligned_to(dst, OFF_DISTORTION_TENSION)?;
        self.system_spine
            .write_unaligned_to(dst, OFF_SYSTEM_SPINE)?;
        self.envelope.write_unaligned_to(dst, OFF_ENVELOPE_STATE)?;
        self.envelope_bounds
            .write_unaligned_to(dst, OFF_ENVELOPE_BOUNDS)?;
        self.last_boundary_pulse
            .write_unaligned_to(dst, OFF_LAST_BOUNDARY_PULSE)?;
        Ok(())
    }

    /// Encodes this record into a newly materialized `512`-byte payload array.
    ///
    /// # Errors
    /// Propagates any encoding failure from [`Self::encode_to_bytes`].
    #[inline]
    pub fn to_payload_bytes(&self) -> Result<[u8; LMNK_RUNTIME_SNAPSHOT_PAYLOAD_BYTES]> {
        let mut payload = [0u8; LMNK_RUNTIME_SNAPSHOT_PAYLOAD_BYTES];
        self.encode_to_bytes(&mut payload)?;
        Ok(payload)
    }

    /// Monotonically enforces host-immutable `EnvelopeState` pin floors and normalizes
    /// `max_observe_stride >= 1`.
    #[inline]
    pub fn enforce_host_pin_floor(&mut self, required_compute_mask: u64) {
        if self.system_spine.max_observe_stride == 0 {
            self.system_spine.max_observe_stride = 1;
        }
        let default_envelope = EnvelopeState::new();
        self.envelope
            .apply_host_pin_floor(required_compute_mask | HOST_IMMUTABLE_PINNED_COMPUTE_MASK);
        self.envelope.pinned_aperture_mask |= default_envelope.pinned_aperture_mask;
        self.envelope.pinned_slot_mask |= default_envelope.pinned_slot_mask;
        self.envelope.pinned_action_mode_mask |= default_envelope.pinned_action_mode_mask;
    }

    /// Reconciles two validated [`RuntimeSnapshotRecord`] instances, inheriting transient locks
    /// and bounds from the winner while monotonically OR-merging all five persistent pin-floor
    /// masks (`baseline_pinned_compute_mask`, `pinned_aperture_mask`, `pinned_slot_mask`,
    /// `pinned_action_mode_mask`, and substrate `slot_pinned_mask`).
    #[inline]
    #[must_use]
    pub fn reconcile(cur: &Self, inc: &Self, prefer_incoming: bool) -> Self {
        let take_incoming = prefer_incoming || (inc.step_counter > cur.step_counter);
        let mut out = if take_incoming { *inc } else { *cur };
        if out.system_spine.max_observe_stride == 0 {
            out.system_spine.max_observe_stride = 1;
        }

        let default_env = EnvelopeState::new();
        out.envelope.baseline_pinned_compute_mask |= cur.envelope.baseline_pinned_compute_mask
            | inc.envelope.baseline_pinned_compute_mask
            | HOST_IMMUTABLE_PINNED_COMPUTE_MASK;
        out.envelope.pinned_compute_mask |= out.envelope.baseline_pinned_compute_mask;
        out.envelope.pinned_aperture_mask |= cur.envelope.pinned_aperture_mask
            | inc.envelope.pinned_aperture_mask
            | default_env.pinned_aperture_mask;
        out.envelope.pinned_slot_mask |= cur.envelope.pinned_slot_mask
            | inc.envelope.pinned_slot_mask
            | default_env.pinned_slot_mask;
        out.envelope.pinned_action_mode_mask |= cur.envelope.pinned_action_mode_mask
            | inc.envelope.pinned_action_mode_mask
            | default_env.pinned_action_mode_mask;
        out.slot_pinned_mask |= cur.slot_pinned_mask | inc.slot_pinned_mask;
        out
    }

    /// Wraps this snapshot record into a standalone `640`-byte unified `.lmnk` snapshot container.
    ///
    /// # Errors
    /// Propagates any serialization failure.
    #[inline]
    pub fn to_container_bytes(&self) -> Result<[u8; LMNK_RUNTIME_SNAPSHOT_TOTAL_BYTES]> {
        let payload = self.to_payload_bytes()?;
        let sections = [LmnkSectionInput {
            kind: LMNK_SECTION_RUNTIME_SNAPSHOT,
            flags: 0,
            payload: &payload,
        }];
        let mut buf = [0u8; LMNK_RUNTIME_SNAPSHOT_TOTAL_BYTES];
        let written = write_container_sections_to_bytes(
            LMNK_CONTAINER_FLAG_RUNTIME_SNAPSHOT,
            LMNK_DETERMINISTIC_SNAPSHOT_EPOCH_SEC,
            &sections,
            &mut buf,
        )?;
        if written != LMNK_RUNTIME_SNAPSHOT_TOTAL_BYTES {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }
        Ok(buf)
    }
}

impl RuntimeContext {
    /// Serializes active runtime context state into a unified `.lmnk` binary snapshot container
    /// conforming to [`crate::liminal::LMNK_ABI_VERSION_HEX`] (`640` bytes total).
    ///
    /// Supports two-pass sizing: passing an empty `buffer` writes the required byte size
    /// ([`LMNK_RUNTIME_SNAPSHOT_TOTAL_BYTES`] = `640` bytes) into `*required_size` and returns `Ok(())`.
    ///
    /// # Errors
    /// Returns [`LMNK_ERR_EPHEMERAL_PERSIST_DENIED`] if the active context carries
    /// `RESTRICT_EPHEMERAL` taint, or [`LMNK_ERR_BUFFER_TOO_SMALL`] if `buffer` is non-empty and
    /// smaller than `640` bytes.
    #[inline]
    pub fn serialize_to_bytes(&self, buffer: &mut [u8], required_size: &mut usize) -> Result<()> {
        if (self.last_boundary_pulse.taint_restrict_mask & RESTRICT_EPHEMERAL) != 0 {
            return Err(LMNK_ERR_EPHEMERAL_PERSIST_DENIED);
        }
        let total_required = LMNK_RUNTIME_SNAPSHOT_TOTAL_BYTES;
        *required_size = total_required;
        if buffer.is_empty() {
            return Ok(());
        }
        if buffer.len() < total_required {
            return Err(LMNK_ERR_BUFFER_TOO_SMALL);
        }

        let record = RuntimeSnapshotRecord::from_context(self);
        let payload = record.to_payload_bytes()?;
        let sections = [LmnkSectionInput {
            kind: LMNK_SECTION_RUNTIME_SNAPSHOT,
            flags: 0,
            payload: &payload,
        }];
        let written = write_container_sections_to_bytes(
            LMNK_CONTAINER_FLAG_RUNTIME_SNAPSHOT,
            LMNK_DETERMINISTIC_SNAPSHOT_EPOCH_SEC,
            &sections,
            buffer,
        )?;
        *required_size = written;
        Ok(())
    }

    /// Enforces a minimum host-pinned compute mask floor that external containers cannot clear.
    #[inline(always)]
    pub const fn apply_host_pin_floor(&mut self, required_pinned_mask: u64) {
        self.envelope.apply_host_pin_floor(required_pinned_mask);
    }

    /// Deserializes a unified `.lmnk` binary snapshot container to restore context state in-place
    /// with full header, topology, and IEEE 802.3 CRC32 verification while preserving host-locked
    /// [`EnvelopeState`] privilege floors.
    ///
    /// # Errors
    /// Returns [`LMNK_ERR_BUFFER_TOO_SMALL`] if `buffer` is shorter than `64` bytes,
    /// [`LMNK_ERR_CONTAINER_CORRUPTED`] if container structure or CRC32 checks fail,
    /// [`crate::liminal::LMNK_ERR_VERSION_MISMATCH`] if the ABI version mismatches, or
    /// [`crate::liminal::LMNK_ERR_TOPOLOGY_MISMATCH`] if the topology CRC32 mismatches.
    #[inline]
    pub fn deserialize_from_bytes(&mut self, buffer: &[u8]) -> Result<()> {
        let view = LmnkContainerView::parse(buffer)?;
        if (view.header().container_flags & LMNK_CONTAINER_FLAG_RUNTIME_SNAPSHOT) == 0 {
            return Err(LMNK_ERR_CONTAINER_CORRUPTED);
        }
        let payload = view
            .section_bytes(LMNK_SECTION_RUNTIME_SNAPSHOT)
            .ok_or(LMNK_ERR_CONTAINER_CORRUPTED)?;

        let host_baseline_compute_pin_floor = self.envelope.baseline_pinned_compute_mask;
        let host_aperture_pin_floor = self.envelope.pinned_aperture_mask;
        let host_slot_pin_floor = self.envelope.pinned_slot_mask;
        let host_mode_pin_floor = self.envelope.pinned_action_mode_mask;
        let host_substrate_slot_pin_floor = self.substrate.slot_pinned_mask;

        // Step 1: Transactional parsing and full-range validation via the single SSOT reader.
        let mut record = RuntimeSnapshotRecord::decode_validated(payload, self.substrate.capacity)?;
        let new_phase_steering =
            PhaseSteeringEngine::new_or_disabled(record.head_dim, record.num_heads)
                .map_err(|_| LMNK_ERR_CONTAINER_CORRUPTED)?;

        // Host-locked Envelope & slot privilege invariants cannot be stripped by untrusted snapshot data,
        // and transient turn-guard compute pins never bleed into permanent baseline pin floors.
        record.enforce_host_pin_floor(host_baseline_compute_pin_floor);
        record.envelope.pinned_aperture_mask |= host_aperture_pin_floor;
        record.envelope.pinned_slot_mask |= host_slot_pin_floor;
        record.envelope.pinned_action_mode_mask |= host_mode_pin_floor;

        // Step 2: Atomic commit after all validation succeeded.
        self.raw_config.head_dim = record.head_dim;
        self.raw_config.num_heads = record.num_heads;
        self.raw_config.rotary_dim = record.rotary_dim;
        self.raw_config.rope_layout = record.rope_layout;
        self.raw_config.guard_hold_tokens = record.system_spine.guard_hold_tokens;
        self.raw_config.max_observe_stride = record.system_spine.max_observe_stride;
        self.phase_steering = new_phase_steering;
        self.substrate.head_dim = record.head_dim as u16;
        self.substrate.num_heads = record.num_heads as u16;

        self.substrate.step_counter = record.step_counter;
        self.substrate.active_count = record.active_count;
        self.substrate.repulsion_threshold = record.repulsion_threshold;
        self.substrate.last_entropy_h_tilde = record.last_entropy_h_tilde;
        self.substrate.slot_enabled_mask = record.slot_enabled_mask;
        self.substrate.slot_pinned_mask = record.slot_pinned_mask | host_substrate_slot_pin_floor;
        self.substrate.slot_repulsion_mask = record.slot_repulsion_mask;
        self.substrate.slot_sandbox_mask = record.slot_sandbox_mask;
        if record.coupling_matrix_8x8 != 0 {
            self.substrate.coupling_matrix_8x8 = record.coupling_matrix_8x8;
            self.derived_config.slot_coupling_matrix = record.coupling_matrix_8x8;
        }
        self.substrate.slot_weights = record.slot_weights;

        self.entropy_controller = EntropyController::new(record.entropy_state);
        self.entropy_controller
            .set_hysteresis_band(self.derived_config.hysteresis_band);
        self.entropy_controller
            .set_tau_flux(self.derived_config.tau_flux);

        self.substrate.last_selected_trail_id = record.last_selected_trail_id;
        self.substrate.ledger_slot = record.ledger_slot;
        self.core_primitives = record.core_primitives;
        self.ego_symmetry = record.ego_symmetry;
        self.distortion_tension = record.distortion_tension;
        self.system_spine = record.system_spine;
        self.envelope = record.envelope;
        self.envelope_bounds = record.envelope_bounds;
        self.last_boundary_pulse = record.last_boundary_pulse;

        Ok(())
    }
}
