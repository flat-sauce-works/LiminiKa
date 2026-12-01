// name: src/core/src/liminal.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Core Level 0 data-plane facade over [`liminika_liminal`] plus `liminika-core`-local
//! model-geometry constants and [`RuntimeConfig`].
//!
//! Public re-exports are restricted strictly to data-plane PODs, constants, `BitCut<T>`,
//! 4-state [`Lacuna`] / [`LacunaPartition8`], [`LiminalThresholdState`],
//! [`liminika_liminal::composite::LiminalSpaceMap`], and [`BoundaryPulse`]. Boundary typestate
//! wrappers ([`liminika_liminal::axiom::Scoped`], [`liminika_liminal::axiom::Indivisible`])
//! remain strictly `pub(crate)` inside `liminika-core`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use core::mem::{align_of, offset_of, size_of};

pub use liminika_liminal::axiom::AbstractDomain;
pub use liminika_liminal::axiom::lacuna::{Lacuna, classify_lacuna, classify_lacuna_code_q7};
pub use liminika_liminal::bitcut::{self, BitCut, BitCut8, BitCut32, BitCut64};
pub use liminika_liminal::composite::{
    self, ActiveMapDigestDomain, CoreTopologyDigestDomain, DeclaredRestrict, DeltaDigestDomain,
    DomainDigest, EffectiveRestrict, LMNK_SPACE_MAP_MAGIC, LiminalSpaceMap, MAX_COMPOSITE_SPACES,
    PublicBaseDigestDomain, RESTRICT_EPHEMERAL, RESTRICT_IMMUTABLE, RESTRICT_KNOWN_MASK,
    RESTRICT_LOCAL_ONLY, RESTRICT_NO_EGRESS, RESTRICT_PINNED, RESTRICT_PRIVATE_DEFAULT,
    RESTRICT_UPWARD_TAINT_MASK, SPACE_KIND_COMPOSITE, SPACE_KIND_EXTERNAL_IO,
    SPACE_KIND_KNOWN_MASK, SPACE_KIND_MUTABLE, SPACE_KIND_NEURAL, SPACE_KIND_SINK,
    SPACE_KIND_SOURCE, SPACE_MAP_ACTIVE_PAYLOAD_MAX_BYTES, SPACE_MAP_FLAG_EPHEMERAL_LAUNCH,
    SPACE_MAP_FLAG_HAS_LOCAL_OVERLAY, SPACE_MAP_KNOWN_FLAGS, SPACE_MAP_PUBLIC_PREFIX_MAX_BYTES,
    SpaceMapError, SpaceNodeDesc, SpineStateDigestDomain, TaintRestrict,
};
pub use liminika_liminal::constants::{
    AttributionTag, DEFAULT_ENTROPY_EPS, DriverKind, HOST_IMMUTABLE_PINNED_COMPUTE_MASK,
    LMNK_ABI_COMPAT_MASK, LMNK_ABI_COMPAT_VERSION_HEX, LMNK_ABI_VERSION_CSTR, LMNK_ABI_VERSION_HEX,
    LMNK_ABI_VERSION_MAJOR, LMNK_ABI_VERSION_MINOR, LMNK_ABI_VERSION_PATCH,
    LMNK_ABI_VERSION_STRING, LMNK_CAP_INPLACE_CONTEXT_INIT, LMNK_CAP_SIMD_AVX2, LMNK_CAP_SIMD_NEON,
    LMNK_CAP_SIMD_WASM128, LMNK_CAP_SWAR_BASELINE, LMNK_CAP_ZERO_ALLOC_CORE, LMNK_ERR_ALIGNMENT,
    LMNK_ERR_ANCHOR_NOT_FOUND, LMNK_ERR_BUFFER_TOO_SMALL, LMNK_ERR_CONTAINER_CORRUPTED,
    LMNK_ERR_EGRESS_BLOCKED, LMNK_ERR_ENTROPY_SINGULARITY, LMNK_ERR_EPHEMERAL_PERSIST_DENIED,
    LMNK_ERR_EXTENSION_NOT_LOADED, LMNK_ERR_INVALID_ARGUMENT, LMNK_ERR_INVALID_STATE,
    LMNK_ERR_IO_FAILURE, LMNK_ERR_KV_KEYFRAME_SEEK_FAILED, LMNK_ERR_LEDGER_FULL,
    LMNK_ERR_LOCAL_CONTAMINATION, LMNK_ERR_NOT_IMPLEMENTED, LMNK_ERR_NULL_POINTER,
    LMNK_ERR_OBSTRUCTION_UNRESOLVED, LMNK_ERR_OUT_OF_MEMORY, LMNK_ERR_PANIC_CAUGHT,
    LMNK_ERR_PHASE_OVERFLOW, LMNK_ERR_PHASE_STEP_UNDERFLOW, LMNK_ERR_SPACE_MAP_INVALID,
    LMNK_ERR_STORAGE_MAP_FAILED, LMNK_ERR_SUBHEAD_ROUTING_FAILED, LMNK_ERR_SUBSTRATE_FULL,
    LMNK_ERR_TOPOLOGY_MISMATCH, LMNK_ERR_UNKNOWN, LMNK_ERR_VERSION_MISMATCH, LMNK_OK, LmnkResult,
    LmnkStatus, MAX_ATTRACTOR_DOMAINS, MAX_SURROGATE_ENTROPY_LN2, NUM_LIMINAL_THRESHOLD_CHANNELS,
    NUM_STIGMERGIC_GRANULES, PhaseQ7, PrimitiveKind, Q7_MAX, Q7_MIN, Q7_PHASE_INV_SCALE_RAD,
    Q7_PHASE_SCALE_RAD, Q7_UNIT_SCALE, Q7_ZERO, THRESHOLD_CAUSAL_PROVENANCE,
    THRESHOLD_COGNITIVE_CIRCUIT, THRESHOLD_COHOMOLOGY_ENTROPY, THRESHOLD_CONTRADICTION_GUARD,
    THRESHOLD_DISSIPATIVE_ANCHOR, THRESHOLD_FAST_PATH_LEDGER, THRESHOLD_MANIFOLD_GATEWAY,
    THRESHOLD_MAPPED_STORAGE, THRESHOLD_OBJECTIVE_FACT, THRESHOLD_PHASE_STEERING,
    THRESHOLD_POINTER_TRAIL, THRESHOLD_RELATIVE_COUPLING, THRESHOLD_STIGMERGIC_CONSENSUS,
    THRESHOLD_STIGMERGY_WIDE, THRESHOLD_SUBJECTIVE_PERSONA, THRESHOLD_SYSTEM_CONSTRAINT,
    is_compatible_abi_version, pack_attribution_tag, validate_abi_version,
};
pub use liminika_liminal::partition::{
    self, EpistemicRegime, LACUNA_PARTITION_FLAG_HAS_UNDEFINED_BOTTOM,
    LACUNA_PARTITION_FLAG_SANDBOX_ELIGIBLE, LACUNA_PARTITION_FLAG_SELF_ALIGNED,
    LACUNA_PARTITION_FLAG_UNOBSERVED_APERTURE_ZERO, LacunaPartition8, SCOPE_REGION_EXTERIOR,
    SCOPE_REGION_INTERIOR, SCOPE_REGION_SELF_REF, evaluate_lacuna_partition_branchless,
    evaluate_lacuna_partition_with_faults_branchless,
};
pub use liminika_liminal::pulse::{
    BoundaryPulse, CUT_ORIGIN_FROM_BOUNDARY, CUT_ORIGIN_FROM_DELTA, CUT_ORIGIN_NONE,
    CUT_PHASE_ACTIVE, CUT_PHASE_BOTTOM, CUT_PHASE_CUTTABLE, CUT_PHASE_GROUNDED,
    CUT_REGION_EXTERIOR, CUT_REGION_INTERIOR, CUT_REGION_SHARED, CUT_REGION_UNMARKED,
    EgoRescopeRequest, PULSE_FLAG_CONFLICT_UNRESOLVED, PULSE_FLAG_ENVELOPE_CLIPPED,
    PULSE_FLAG_EXCESS_VETO, PULSE_FLAG_EXTERIOR_ALERT, PULSE_FLAG_FAULT, PULSE_FLAG_INTERVENED,
    PULSE_FLAG_OBSERVED, PULSE_FLAG_STATIONARY_READY, PULSE_KNOWN_FLAGS, PULSE_TRIGGER_ANTI_WINDUP,
    PULSE_TRIGGER_COUNTER_BASIN, PULSE_TRIGGER_DEFICIT_BRIDGE, PULSE_TRIGGER_NONE,
    PULSE_TRIGGER_STAGNATION, PULSE_TRIGGER_SYMMETRY_BREAK, pack_cut_state_code,
    project_pulse_for_external_io, unpack_cut_origin, unpack_cut_phase, unpack_cut_region,
};
pub use liminika_liminal::select::{
    self, branchless_select_f32, branchless_select_i8, branchless_select_i32,
    branchless_select_i64, branchless_select_q7, branchless_select_u8, branchless_select_u16,
    branchless_select_u32, branchless_select_u64, branchless_select_usize,
};
pub use liminika_liminal::threshold::{
    self, BASELINE_LIMINAL_APERTURE_GAIN_Q7, DEFAULT_LIMINAL_APERTURE_MASK, LiminalThresholdState,
    MIN_LIMINAL_APERTURE_GAIN_Q7, sensitivity_4p1mp_f32, sensitivity_4p1mp_q7,
};

// Boundary axiom typestate markers and axiom-returning pulse helpers stay strictly crate-private.
pub(crate) use liminika_liminal::axiom::{Active, Grounded, Indivisible, Scoped, ScopedCut};
#[cfg(test)]
pub(crate) use liminika_liminal::axiom::{BridgedDiscovery, SpeculativeDiscovery, VerifiedAligned};
pub(crate) use liminika_liminal::pulse::{
    apply_envelope_clip, evaluate_spine_boundary, propose_ego_rescope,
};

/// Re-exported Level 0 constants plus `liminika-core` model-geometry constants and [`RuntimeConfig`].
pub mod constants {
    pub use liminika_liminal::constants::*;

    pub use super::{
        HEADS_PER_STIGMERGIC_GRANULE, MAX_ATTENTION_HEADS, RuntimeConfig, THRESHOLD_KV_PHASE_CACHE,
        THRESHOLD_RANK1_RESIDUAL, THRESHOLD_SUBHEAD_ROUTING,
    };
}

// ===================================================================
// Core-Local Model Geometry Constants & RuntimeConfig (64 B)
// ===================================================================

/// Maximum number of attention heads supported in fixed-capacity trail and phase arrays (`64`).
pub const MAX_ATTENTION_HEADS: usize = 64;

/// Number of attention heads per SWAR Stigmergic Granule (`8` heads = 1 `u64` SWAR register).
pub const HEADS_PER_STIGMERGIC_GRANULE: usize = MAX_ATTENTION_HEADS / NUM_STIGMERGIC_GRANULES;

/// Cognitive threshold bit for phase KV context memory (`RamPhaseKvCacheOps`).
pub const THRESHOLD_KV_PHASE_CACHE: u32 = 1 << 5;

/// Cognitive threshold bit for Fact/Logic/Explore sub-head routing (`SubheadRouter`).
pub const THRESHOLD_SUBHEAD_ROUTING: u32 = 1 << 9;

/// Cognitive threshold bit for Rank-1 hidden residual injection (`ResidualAdapterEngine`).
pub const THRESHOLD_RANK1_RESIDUAL: u32 = 1 << 10;

/// Portable environment-agnostic runtime configuration descriptor (64 bytes, `#[repr(C, align(64))]`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuntimeConfig {
    /// Envelope byte size (`sizeof(lmnk_config_t)` == `64`, `offset 0..4`).
    pub struct_size: u32,
    /// Dimension per attention head ($d_{\mathrm{head}}$: positive even integer, or `0` in non-RoPE
    /// generic mode when `num_heads == 0 && rotary_dim == 0 && rope_layout == 0`, `offset 4..8`).
    pub head_dim: u32,
    /// Total number of attention heads ($1 \le H \le 64$, or `0` in non-RoPE generic mode, `offset 8..12`).
    pub num_heads: u32,
    /// Tokens per paged KV cache block (`16` or `32`; `0` also permitted in non-RoPE mode, `offset 12..16`).
    pub paged_block_size: u32,
    /// Floating-point scale factor for Q7 phase values ($\beta_{\mathrm{Q7}} = \pi / 128$, `offset 16..20`).
    pub q7_phase_scale: f32,
    /// Maximum allowed rotation angle for soft phase clamping in radians ($\theta_{\max}$, `offset 20..24`).
    pub phase_clamp_max_rad: f32,
    /// Minimum rotation angle threshold for phase step filtering in radians
    /// ($\Delta\theta_{\mathrm{min\_step}}$, `offset 24..28`).
    pub phase_step_min_rad: f32,
    /// Epsilon clamp to prevent logarithmic singularity in entropy calculation ($\epsilon_{\mathrm{log}}$,
    /// `offset 28..32`).
    pub entropy_singularity_eps: f32,
    /// Maximum supported prompt anchor points (`offset 32..36`).
    pub max_prompt_anchors: u32,
    /// Maximum logical trail capacity of the stigmergic substrate (`offset 36..40`).
    pub substrate_capacity: u32,
    /// Active rotated dimensions per head (`0` defaults to full `head_dim`; smaller for partial RoPE, `offset 40..44`).
    pub rotary_dim: u32,
    /// Vendor-neutral execution policy bitflags (`offset 44`).
    pub execution_flags: u8,
    /// Strict enforcement of zero dynamic allocations on Hot Path (`1` = strict, `offset 45`).
    pub enable_zero_alloc_strict: u8,
    /// Initial operational mode for `FastPathLedger` (`0`, `1`, or `2`, `offset 46`).
    pub ledger_mode: u8,
    /// RoPE channel pairing layout (`0` = Interleaved, `1` = HalfSplit, `offset 47`).
    pub rope_layout: u8,
    /// Opening decode token hold window for transient contradiction-guard pins (`0` = full turn, `offset 48`).
    pub guard_hold_tokens: u8,
    /// Maximum dynamic logits D2H observation stride (`0` or `1` = observe every token, `offset 49`).
    pub max_observe_stride: u8,
    /// Explicit zero-padded space for future ABI extensions (`offset 50..64`).
    pub reserved: [u8; 14],
}

impl Default for RuntimeConfig {
    #[inline(always)]
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            head_dim: 0,
            num_heads: 0,
            paged_block_size: 0,
            q7_phase_scale: 0.0,
            phase_clamp_max_rad: 0.0,
            phase_step_min_rad: 0.0,
            entropy_singularity_eps: 0.0,
            max_prompt_anchors: 0,
            substrate_capacity: 0,
            rotary_dim: 0,
            execution_flags: 0,
            enable_zero_alloc_strict: 0,
            ledger_mode: 0,
            rope_layout: 0,
            guard_hold_tokens: 0,
            max_observe_stride: 0,
            reserved: [0; 14],
        }
    }
}

const _: () = {
    assert!(MAX_ATTENTION_HEADS == 64);
    assert!(NUM_STIGMERGIC_GRANULES * HEADS_PER_STIGMERGIC_GRANULE == MAX_ATTENTION_HEADS);
    assert!(size_of::<RuntimeConfig>() == 64);
    assert!(align_of::<RuntimeConfig>() == 64);
    assert!(offset_of!(RuntimeConfig, struct_size) == 0);
    assert!(offset_of!(RuntimeConfig, head_dim) == 4);
    assert!(offset_of!(RuntimeConfig, num_heads) == 8);
    assert!(offset_of!(RuntimeConfig, paged_block_size) == 12);
    assert!(offset_of!(RuntimeConfig, q7_phase_scale) == 16);
    assert!(offset_of!(RuntimeConfig, phase_clamp_max_rad) == 20);
    assert!(offset_of!(RuntimeConfig, phase_step_min_rad) == 24);
    assert!(offset_of!(RuntimeConfig, entropy_singularity_eps) == 28);
    assert!(offset_of!(RuntimeConfig, max_prompt_anchors) == 32);
    assert!(offset_of!(RuntimeConfig, substrate_capacity) == 36);
    assert!(offset_of!(RuntimeConfig, rotary_dim) == 40);
    assert!(offset_of!(RuntimeConfig, execution_flags) == 44);
    assert!(offset_of!(RuntimeConfig, enable_zero_alloc_strict) == 45);
    assert!(offset_of!(RuntimeConfig, ledger_mode) == 46);
    assert!(offset_of!(RuntimeConfig, rope_layout) == 47);
    assert!(offset_of!(RuntimeConfig, guard_hold_tokens) == 48);
    assert!(offset_of!(RuntimeConfig, max_observe_stride) == 49);
    assert!(offset_of!(RuntimeConfig, reserved) == 50);
};
