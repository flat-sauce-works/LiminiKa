// name: substrate/interpretation/ffi/src/types.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Canonical `0x0000_0B00` C-ABI constants, 4-band status codes, and natural-alignment (`<= 8 B`)
//! zero-padding `#[repr(C)]` POD structures shared 1:1 with `ffi/include/liminika/lmnk_types.h`.
//!
//! Every C-facing struct in this module uses fixed-width integer primitives only (zero Rust enums,
//! zero `bool`, zero `NonZero`, zero `void*`/`c_void`, zero implicit compiler padding, and natural
//! alignment `<= 8 B`). All 13 `struct_size`-versioned PODs satisfy `size % 8 == 0`, natural
//! `align_of::<u64>()`, `0 B` implicit padding, and an 8-byte-aligned zero-enforced
//! `reserved_tail: u64` forward-extension reserve.

use core::mem::{MaybeUninit, align_of, offset_of, size_of};

use liminika_core::{BoundSummary, TraceSlot};
use liminika_kernel::{
    ContactLens, EnergyTrace, JunctionPolicy, KernelState, LaneSpec, MAX_LANES, PhysicalBoundSpec,
    PortSpec, ResourceBound, SpaceTopology,
};
use liminika_liminal::{
    ABI_COMPAT_MASK, ABI_VERSION_HEX, ABI_VERSION_MAJOR, ABI_VERSION_MINOR, ABI_VERSION_PATCH,
    ATOMIC_FRAME_BYTES, ATOMIC_OBSERVATION_BYTES, AgeEpochs, BOUND_BANK_MAX_AXES, BoundaryPulse,
    LogicalEpoch, MAX_POLICY_CLAUSES, MAX_PORTS, MAX_TAG_CLAUSES, PULSE_RESERVED_LEN, PolicyClause,
    PortObservation, SHADOW_MAX_BRANCHES, ScopeFrame, TRACE_BANK_CAPACITY, TagClause,
};

// ===================================================================
// 1. ABI Version & Capability Constants
// ===================================================================

/// Major version of the LiminiKa `0x0000_0B00` C-ABI.
pub const LMNK_ABI_VERSION_MAJOR: u32 = ABI_VERSION_MAJOR;

/// Minor version of the LiminiKa `0x0000_0B00` C-ABI.
pub const LMNK_ABI_VERSION_MINOR: u32 = ABI_VERSION_MINOR;

/// Patch version of the LiminiKa `0x0000_0B00` C-ABI.
pub const LMNK_ABI_VERSION_PATCH: u32 = ABI_VERSION_PATCH;

/// Packed hexadecimal ABI version (`0x0000_0B00`).
pub const LMNK_ABI_VERSION_HEX: u32 = ABI_VERSION_HEX;

/// Compatibility mask selecting the major ABI version bytes (`0xFFFF_0000`).
pub const LMNK_ABI_COMPAT_MASK: u32 = ABI_COMPAT_MASK;

/// Capability bit `0`: portable scalar / SWAR baseline is always available.
pub const LMNK_CAP_SWAR_BASELINE: u64 = 1 << 0;

/// Capability bit `1`: compiled with x86-64 AVX2 target feature enabled.
pub const LMNK_CAP_SIMD_AVX2: u64 = 1 << 1;

/// Capability bit `2`: compiled with ARM NEON / AArch64 SIMD target feature enabled.
pub const LMNK_CAP_SIMD_NEON: u64 = 1 << 2;

/// Capability bit `3`: compiled with WebAssembly 128-bit SIMD target feature enabled.
pub const LMNK_CAP_SIMD_WASM128: u64 = 1 << 3;

/// Capability bit `4`: strictly zero heap allocations across all C-ABI entry points.
pub const LMNK_CAP_ZERO_ALLOC_CORE: u64 = 1 << 4;

/// Capability bit `5`: strictly zero floating-point arithmetic across all kernel & bank paths.
pub const LMNK_CAP_ZERO_FLOAT_KERNEL: u64 = 1 << 5;

/// Capability bit `6`: container codec supports `LMNK` container framing with full header,
/// section-table, and payload CRC32 verification.
pub const LMNK_CAP_CONTAINER_CRC32: u64 = 1 << 6;

/// Capability bit `7`: 64-byte flat 256-state `LacunaRuleTable` & `RejectFilter` exports available.
pub const LMNK_CAP_LACUNA_TABLE_64B: u64 = 1 << 7;

/// Capability bit `8`: strict width-4 zone-typed `Shadow` selector (`lmnk_shadow_select_best`)
/// available.
pub const LMNK_CAP_SHADOW_SELECT: u64 = 1 << 8;

// ===================================================================
// 2. Status Codes (`lmnk_status_t = i32`, 4 Semantic Bands)
// ===================================================================

/// Signed 32-bit C-ABI status code (`0` indicates success, negative values indicate errors).
pub type LmnkStatus = i32;

/// Operation succeeded.
pub const LMNK_OK: LmnkStatus = 0;

// Band 1: Call / Boundary Errors (-1 ..= -9)
/// Caller supplied an out-of-range value, unknown op tag, unknown flag, or invalid argument.
pub const LMNK_ERR_INVALID_ARGUMENT: LmnkStatus = -1;

/// Required pointer argument was `NULL`.
pub const LMNK_ERR_NULL_POINTER: LmnkStatus = -2;

/// Pointer argument did not satisfy the target type's required byte alignment.
pub const LMNK_ERR_ALIGNMENT: LmnkStatus = -3;

/// Leading `struct_size` member did not satisfy Prefix-Compat bounds for this ABI version.
pub const LMNK_ERR_STRUCT_SIZE: LmnkStatus = -4;

/// Caller-supplied output or input buffer is smaller than required.
pub const LMNK_ERR_BUFFER_TOO_SMALL: LmnkStatus = -5;

/// Internal panic was caught at the `extern "C"` boundary without unwinding into C.
pub const LMNK_ERR_PANIC_CAUGHT: LmnkStatus = -6;

/// Two caller-supplied pointer ranges overlapped where strict disjointness is required.
pub const LMNK_ERR_POINTER_OVERLAP: LmnkStatus = -7;

// Band 2: Domain / State Errors (-10 ..= -19)
/// Caller-supplied state POD violated structural or invariant constraints.
pub const LMNK_ERR_INVALID_STATE: LmnkStatus = -10;

/// `SpaceTopology` failed fail-closed structural, mask, flag, or TCAM clause validation.
pub const LMNK_ERR_TOPOLOGY_INVALID: LmnkStatus = -11;

/// Fixed-capacity state bank could not accept a new entry (for example, all slots are pinned).
pub const LMNK_ERR_CAPACITY_EXHAUSTED: LmnkStatus = -12;

/// Requested section or entry was not present.
pub const LMNK_ERR_NOT_FOUND: LmnkStatus = -13;

/// Caller-supplied policy parameters (`KernelPolicy`, `PhysicalBoundSpec`, `ResidualPolicy`, or
/// `Shadow` required/flag combination) violated domain policy constraints.
pub const LMNK_ERR_POLICY_INVALID: LmnkStatus = -14;

// Band 3: Wire / Container Errors (-20 ..= -29)
/// Container format version or minor revision (`format_minor != 0`) did not match this ABI.
pub const LMNK_ERR_VERSION_MISMATCH: LmnkStatus = -20;

/// Binary container failed format signature, alignment, span, reserved-byte, or CRC32 check.
pub const LMNK_ERR_CONTAINER_CORRUPTED: LmnkStatus = -21;

// Band 4: Confinement / Security Errors (-30 ..= -39)
/// Confidential/local material violated a public-only or portable boundary (`LOCAL`+`PORTABLE`,
/// secret/local-only tags on `lmnk_eval_public_default`, or `CONFINED` branch in `PublicOnly`).
pub const LMNK_ERR_LOCAL_CONTAMINATION: LmnkStatus = -30;

// ===================================================================
// 3. State-Bank Capacities & Operation Discriminants
// ===================================================================

/// Fixed slot capacity of [`LmnkTraceBank`] (`16` slots = `256` bytes).
pub const LMNK_TRACE_BANK_CAPACITY: usize = TRACE_BANK_CAPACITY;

/// Fixed maximum axis capacity of [`LmnkBoundBank`] (`8` physical axes).
pub const LMNK_BOUND_BANK_MAX_AXES: usize = BOUND_BANK_MAX_AXES;

/// `lmnk_trace_bank_step` operation `0`: zero-initialize all 16 trace slots.
pub const LMNK_TRACE_OP_INIT: u32 = 0;

/// `lmnk_trace_bank_step` operation `1`: deposit energy into a matching or available slot.
pub const LMNK_TRACE_OP_DEPOSIT: u32 = 1;

/// `lmnk_trace_bank_step` operation `2`: recall and consume the best matching trace slot.
pub const LMNK_TRACE_OP_RECALL: u32 = 2;

/// `lmnk_trace_bank_step` operation `3`: decay all occupied slots and reclaim settled ones.
pub const LMNK_TRACE_OP_DECAY: u32 = 3;

/// `lmnk_bound_bank_observe` operation `0`: initialize `axis_count` specs and initial baselines.
pub const LMNK_BOUND_OP_INIT: u32 = 0;

/// `lmnk_bound_bank_observe` operation `1`: observe one turn of live samples and fault bits.
pub const LMNK_BOUND_OP_OBSERVE: u32 = 1;

/// Decision flag bit `0`: single pipeline exited via nominal stationary early return (`0x01`).
pub const LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN: u8 = 1 << 0;

/// Decision flag bit `1`: 3-Way Turn-Taint TCAM vetoed the turn's observed tag union (`0x02`).
pub const LMNK_DECISION_FLAG_TURN_TAINT_VETOED: u8 = 1 << 1;

/// Decision flag bit `2`: winning single lane carried `LANE_FLAG_BYPASS_OK` (`0x04`).
pub const LMNK_DECISION_FLAG_BYPASS_OK: u8 = 1 << 2;

// ===================================================================
// 4. Natural-Alignment C-ABI Boundary PODs (`align <= 8 B`)
// ===================================================================

/// Natural-alignment (`#[repr(C)]`, `64 B`, `align(4)`, zero implicit padding) C-ABI boundary
/// mirror of `liminika_liminal::BoundaryPulse` (`align(64)` internally).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkBoundaryPulse {
    /// Monotonic logical step or epoch counter (offset `0`).
    pub epoch_id: LogicalEpoch,
    /// 4x8-bit locality signature emitted across the outer boundary (offset `4`).
    pub locality_sig: u32,
    /// Saturating parent-epoch delta since this space's prior active step (offset `8`).
    pub parent_delta_epochs: u32,
    /// Active observed source ports in this step (offset `12`).
    pub source_port_mask: u16,
    /// Final resolved safe port wiring mask (offset `14`).
    pub selected_port_mask: u16,
    /// Ports dropped or vetoed by policy or confinement rules (offset `16`).
    pub dropped_port_mask: u16,
    /// Bitmask of fired `PolicyClause` entries (offset `18`).
    pub vetoed_clause_mask: u16,
    /// Ports blocked specifically by egress confinement (offset `20`).
    pub egress_blocked_mask: u16,
    /// Instantaneous normalized pressure in Q0.15 (`0..=32768`, offset `22`).
    pub pressure_q15: u16,
    /// Signed pressure delta relative to the EMA baseline in Q0.15 (offset `24`).
    pub pressure_delta_q15: i16,
    /// Bitwise OR of `PULSE_FLAG_*` summary indicators (offset `26`).
    pub pulse_flags: u16,
    /// Bitmask of ports participating in active non-veto boundary tension (offset `28`).
    pub tension_port_mask: u16,
    /// Optional domain classification tag attached by higher layers (`0` = unset, offset `30`).
    pub space_tag: u16,
    /// One-hot bitmask of the single adopted routing lane (`0` or `1 << primary_lane`, offset `32`).
    pub active_lane_mask: u8,
    /// Winning lane index (`0..8`, or sentinel `0xFF` when none, offset `33`).
    pub primary_lane: u8,
    /// Bitmask of fired `TagClause` entries (offset `34`).
    pub tag_violation_mask: u8,
    /// Collapsed active `PolicyTag` union across the step (offset `35`).
    pub active_tag_mask: u8,
    /// Propagated upward-restriction bits (`LOCAL_ONLY | NO_EGRESS | EPHEMERAL`, offset `36`).
    pub taint_restrict_mask: u8,
    /// Packed 4-bit state: dominant `Lacuna` code plus highest granted clearance code (offset `37`).
    pub state_code: u8,
    /// Active `PULSE_TRIGGER_*` reaction code (offset `38`).
    pub trigger_code: u8,
    /// Effective physical headroom in Q0.7 (`0..=128`, offset `39`).
    pub headroom_q7: u8,
    /// Effective scarcity in Q0.7 (`0..=128`, offset `40`).
    pub deficit_q7: u8,
    /// Peak observed conflict excess in Q0.7 (`0..=127`, offset `41`).
    pub conflict_q7: u8,
    /// Emitted consumptive residual energy in Q0.7 (`0..=127`, offset `42`).
    pub residual_q7: u8,
    /// Count of verified junction links (offset `43`).
    pub verified_link_count: u8,
    /// Remaining discrete exploration budget units at step end (offset `44`).
    pub budget_remaining: u8,
    /// Effective output confidence in Q0.7 (`0..=128`, offset `45`).
    pub confidence_q7: u8,
    /// Non-veto boundary tension magnitude in Q0.7 (`0..=127`, offset `46`).
    pub tension_q7: u8,
    /// Active `TENSION_KIND_*` discriminant (`0..=5`, offset `47`).
    pub tension_kind: u8,
    /// Zero-initialized reserved tail bytes (offset `48..64`).
    pub reserved: [u8; PULSE_RESERVED_LEN],
}

impl Default for LmnkBoundaryPulse {
    #[inline(always)]
    fn default() -> Self {
        Self::zeroed()
    }
}

impl LmnkBoundaryPulse {
    /// Returns an inert, unobserved [`LmnkBoundaryPulse`] (`active_lane_mask == 0`,
    /// `primary_lane == NO_LANE_SELECTED`).
    #[inline(always)]
    #[must_use]
    pub const fn zeroed() -> Self {
        Self::from_liminal(BoundaryPulse::zeroed())
    }

    /// Copies a 64B-aligned `Lv.0` [`BoundaryPulse`] into its natural-aligned C-ABI mirror.
    #[inline(always)]
    #[must_use]
    pub const fn from_liminal(p: BoundaryPulse) -> Self {
        Self {
            epoch_id: p.epoch_id,
            locality_sig: p.locality_sig,
            parent_delta_epochs: p.parent_delta_epochs,
            source_port_mask: p.source_port_mask,
            selected_port_mask: p.selected_port_mask,
            dropped_port_mask: p.dropped_port_mask,
            vetoed_clause_mask: p.vetoed_clause_mask,
            egress_blocked_mask: p.egress_blocked_mask,
            pressure_q15: p.pressure_q15,
            pressure_delta_q15: p.pressure_delta_q15,
            pulse_flags: p.pulse_flags,
            tension_port_mask: p.tension_port_mask,
            space_tag: p.space_tag,
            active_lane_mask: p.active_lane_mask,
            primary_lane: p.primary_lane,
            tag_violation_mask: p.tag_violation_mask,
            active_tag_mask: p.active_tag_mask,
            taint_restrict_mask: p.taint_restrict_mask,
            state_code: p.state_code,
            trigger_code: p.trigger_code,
            headroom_q7: p.headroom_q7,
            deficit_q7: p.deficit_q7,
            conflict_q7: p.conflict_q7,
            residual_q7: p.residual_q7,
            verified_link_count: p.verified_link_count,
            budget_remaining: p.budget_remaining,
            confidence_q7: p.confidence_q7,
            tension_q7: p.tension_q7,
            tension_kind: p.tension_kind,
            reserved: p.reserved,
        }
    }

    /// Converts this C-ABI mirror back into an aligned `Lv.0` [`BoundaryPulse`].
    #[inline(always)]
    #[must_use]
    pub const fn into_liminal(self) -> BoundaryPulse {
        BoundaryPulse {
            epoch_id: self.epoch_id,
            locality_sig: self.locality_sig,
            parent_delta_epochs: self.parent_delta_epochs,
            source_port_mask: self.source_port_mask,
            selected_port_mask: self.selected_port_mask,
            dropped_port_mask: self.dropped_port_mask,
            vetoed_clause_mask: self.vetoed_clause_mask,
            egress_blocked_mask: self.egress_blocked_mask,
            pressure_q15: self.pressure_q15,
            pressure_delta_q15: self.pressure_delta_q15,
            pulse_flags: self.pulse_flags,
            tension_port_mask: self.tension_port_mask,
            space_tag: self.space_tag,
            active_lane_mask: self.active_lane_mask,
            primary_lane: self.primary_lane,
            tag_violation_mask: self.tag_violation_mask,
            active_tag_mask: self.active_tag_mask,
            taint_restrict_mask: self.taint_restrict_mask,
            state_code: self.state_code,
            trigger_code: self.trigger_code,
            headroom_q7: self.headroom_q7,
            deficit_q7: self.deficit_q7,
            conflict_q7: self.conflict_q7,
            residual_q7: self.residual_q7,
            verified_link_count: self.verified_link_count,
            budget_remaining: self.budget_remaining,
            confidence_q7: self.confidence_q7,
            tension_q7: self.tension_q7,
            tension_kind: self.tension_kind,
            reserved: self.reserved,
        }
    }
}

impl From<BoundaryPulse> for LmnkBoundaryPulse {
    #[inline(always)]
    fn from(p: BoundaryPulse) -> Self {
        Self::from_liminal(p)
    }
}

impl From<LmnkBoundaryPulse> for BoundaryPulse {
    #[inline(always)]
    fn from(p: LmnkBoundaryPulse) -> Self {
        p.into_liminal()
    }
}

/// Natural-alignment (`#[repr(C)]`, `64 B`, `align(1)`, endian-independent) 256-state x 2-bit
/// flat `LacunaRuleTable` wire POD.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkLacunaRuleTable {
    /// 64-byte packed table storing 4 two-bit `Lacuna` verdicts per byte (little-endian bit order).
    pub packed: [u8; ATOMIC_FRAME_BYTES],
}

impl Default for LmnkLacunaRuleTable {
    #[inline(always)]
    fn default() -> Self {
        Self {
            packed: [0u8; ATOMIC_FRAME_BYTES],
        }
    }
}

/// Natural-alignment (`#[repr(C)]`, `64 B`, `align(1)`, endian-independent) 256-state x 2-bit
/// monotone `RejectFilter` wire POD (`0 = Allow`, `1 = MaskToUnobserved`, `2 = VetoToUndefined`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkRejectFilter {
    /// 64-byte packed filter storing 4 two-bit rejection codes per byte (`3` rejected fail-closed).
    pub packed: [u8; ATOMIC_FRAME_BYTES],
}

impl Default for LmnkRejectFilter {
    #[inline(always)]
    fn default() -> Self {
        Self {
            packed: [0u8; ATOMIC_FRAME_BYTES],
        }
    }
}

/// Versioned 32-byte (`#[repr(C)]`, natural `alignof(u64)`) minimal public-default evaluation
/// packet accepted by `lmnk_eval_public_default`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkPublicEvalParams {
    /// Caller must initialize to `sizeof(lmnk_public_eval_params_t)` (`32`, offset `0`).
    pub struct_size: u32,
    /// 4x8-bit locality signature applied to active public ports (offset `4`).
    pub locality_sig: u32,
    /// Instantaneous normalized pressure in Q0.15 (`0..=32768`, offset `8`).
    pub pressure_q15: u16,
    /// Live load sample in Q0.15 (`0..=32768`, offset `10`).
    pub load_sample_q15: u16,
    /// Position-preserving 4-lane `Lacuna` reading mapped 1:1 onto default public ports `0..=3`
    /// (offset `12`).
    pub raw_lanes4: u8,
    /// Public `PolicyTag` bits (secret/local-only fail closed with `LOCAL_CONTAMINATION`, offset `13`).
    pub policy_tag: u8,
    /// Public `RESTRICT_*` bits (local-only/no-egress fail closed with `LOCAL_CONTAMINATION`, offset `14`).
    pub restrict_mask: u8,
    /// Conflict excess in Q0.7 (`0..=127`, offset `15`).
    pub conflict_q7: u8,
    /// Scarcity excess in Q0.7 (`0..=128`, offset `16`).
    pub deficit_q7: u8,
    /// Signal confidence in Q0.7 (`0..=128`, offset `17`).
    pub confidence_q7: u8,
    /// External fault sentinel (`0` = normal, `1` = fault; `>= 2` rejected fail-closed, offset `18`).
    pub external_fault: u8,
    /// Four-bit active lane mask (`0x00..=0x0F`; upper bits or inactive non-zero lanes fail closed,
    /// offset `19`).
    pub active_mask: u8,
    /// Explicit zero-initialized reserved bytes (must be zero, offset `20..24`).
    pub reserved: [u8; 4],
    /// Explicit zero-initialized `v1.x` forward-extension reserve (must be zero, offset `24..32`).
    pub reserved_tail: u64,
}

/// Versioned 64-byte (`#[repr(C)]`, natural `alignof(u64)`) ABI handshake and layout summary
/// populated by `lmnk_abi_info`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkAbiInfo {
    /// Caller must initialize to `sizeof(lmnk_abi_info_t)` (`64`, offset `0`).
    pub struct_size: u32,
    /// Packed hexadecimal ABI version (`0x0000_0B00`, offset `4`).
    pub abi_version_hex: u32,
    /// Bitwise OR of `LMNK_CAP_*` compile-time and architectural capability flags (offset `8`).
    pub capability_flags: u64,
    /// Binary container format signature (`0x4B4E_4D4C`, ASCII `"LMNK"` little-endian, offset `16`).
    pub container_signature: u32,
    /// Independent binary container format version (`0x0000_0200`, offset `20`).
    pub container_version_hex: u32,
    /// Exact byte size of `PortObservation` (`16`, offset `24`).
    pub size_port_observation: u32,
    /// Exact byte size of `LmnkBoundaryPulse` (`64`, offset `28`).
    pub size_boundary_pulse: u32,
    /// Exact byte size of `SpaceTopology` (`216`, offset `32`).
    pub size_space_topology: u32,
    /// Exact byte size of `KernelState` (`20`, offset `36`).
    pub size_kernel_state: u32,
    /// Exact byte size of `LmnkTraceBank` (`256`, offset `40`).
    pub size_trace_bank: u32,
    /// Exact byte size of `LmnkBoundBank` (`132`, offset `44`).
    pub size_bound_bank: u32,
    /// Exact byte size of `LmnkLacunaRuleTable` (`64`, offset `48`).
    pub size_rule_table: u32,
    /// Exact byte size of `BoundSummary` (`8`, offset `52`).
    pub size_bound_summary: u32,
    /// Zero-initialized `v1.x` forward-extension reserve (`8` bytes, 8-byte aligned, offset `56..64`).
    pub reserved_tail: u64,
}

/// Raw integer-only 4-byte (`#[repr(C)]`) C-ABI mirror of `ResidualPolicy`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkResidualPolicy {
    /// Operating mode code (`0 = Strict`, `1 = Residual`).
    pub mode: u8,
    /// Integer decay shift (`1..=7`).
    pub decay_shift: u8,
    /// Minimum Q0.7 energy consumed on each residual emission (`1..=127`).
    pub emit_cost_q7: u8,
    /// Protected lower energy floor in Q0.7 (`0..=127`).
    pub floor_q7: u8,
}

/// Versioned 64-byte (`#[repr(C)]`, natural `alignof(u64)`) externally injected policy for
/// `lmnk_kernel_step`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkKernelPolicy {
    /// Caller must initialize to `sizeof(lmnk_kernel_policy_t)` (`64`, offset `0`).
    pub struct_size: u32,
    /// Turn-cadence continuous physical bound specification (`8` bytes, offset `4`).
    pub bound_spec: PhysicalBoundSpec,
    /// Residual energy trace mode and decay parameters (`4` bytes, offset `12`).
    pub residual: LmnkResidualPolicy,
    /// Parameter-free channel contact lens (`16` bytes, offset `16`).
    pub contact_lens: ContactLens,
    /// Pairwise junction TCAM policy (`16` bytes, offset `32`).
    pub junction_policy: JunctionPolicy,
    /// Chain-cadence discrete step budget minted fresh per turn (offset `48`).
    pub step_budget_limit: u8,
    /// Explicit zero-initialized reserved bytes (must be zero, offset `49..56`).
    pub reserved: [u8; 7],
    /// Explicit zero-initialized `v1.x` forward-extension reserve (must be zero, offset `56..64`).
    pub reserved_tail: u64,
}

/// Versioned 288-byte (`#[repr(C)]`, natural `alignof(u64)`) per-turn input packet for
/// `lmnk_kernel_step`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkKernelStepParams {
    /// Caller must initialize to `sizeof(lmnk_kernel_step_params_t)` (`288`, offset `0`).
    pub struct_size: u32,
    /// Directed focal / read / write port scope (`8` bytes, offset `4`).
    pub scope: ScopeFrame,
    /// Per-port 16-byte observations (`16 x 16 = 256` bytes, offset `12`).
    pub observations: [PortObservation; MAX_PORTS],
    /// Live hardware or domain load sample in Q0.15 (`0..=32768`, offset `268`).
    pub load_sample_q15: u16,
    /// External fault sentinel (`0` = normal, `1` = fault; values `> 1` rejected fail-closed, offset `270`).
    pub external_fault: u8,
    /// Explicit zero-initialized alignment byte (must be zero, offset `271`).
    pub reserved: u8,
    /// Optional dynamic per-lane scores in Q0.7 (`0..=127`, offset `272`).
    pub lane_scores_q7: [u8; MAX_LANES],
    /// Explicit zero-initialized `v1.x` forward-extension reserve (must be zero, offset `280..288`).
    pub reserved_tail: u64,
}

/// Optional versioned 32-byte (`#[repr(C)]`, natural `alignof(u64)`) detailed decision report
/// emitted alongside the 64-byte `LmnkBoundaryPulse` by `lmnk_kernel_step`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkKernelStepDecision {
    /// Caller must initialize to `sizeof(lmnk_kernel_step_decision_t)` (`32`, offset `0`).
    pub struct_size: u32,
    /// Final legal port wiring mask (offset `4`).
    pub resolved_port_mask: u16,
    /// Ports dropped by policy or egress vetoes (offset `6`).
    pub dropped_port_mask: u16,
    /// Ports blocked specifically by egress confinement (offset `8`).
    pub egress_blocked_mask: u16,
    /// Candidate port mask before veto drops (offset `10`).
    pub candidate_mask: u16,
    /// Primary winning lane (`0..8`, or `0xFF` when none, offset `12`).
    pub primary_lane: u8,
    /// 8-bit bitmask of adopted lane (at most one bit set, offset `13`).
    pub active_lane_mask: u8,
    /// Bitwise OR of `LMNK_DECISION_FLAG_*` booleans (bits `0..=2`; bits `3..=7` reserved, offset `14`).
    pub decision_flags: u8,
    /// Consumptive residual energy emitted this turn (`0` in `Strict` mode, offset `15`).
    pub emitted_residual_q7: u8,
    /// Remaining chain step budget units at turn end (offset `16`).
    pub budget_remaining: u8,
    /// Total junction links resolved during this turn (offset `17`).
    pub junction_link_count: u8,
    /// Count of candidate junction pairs vetoed by `JunctionPolicy` (offset `18`).
    pub junction_vetoed_pairs: u8,
    /// Count of verified junction links that granted `Action` clearance (offset `19`).
    pub action_clearance_count: u8,
    /// Count of verified junction links that granted `Commit` clearance (offset `20`).
    pub commit_clearance_count: u8,
    /// Explicit zero-initialized reserved bytes (offset `21..24`).
    pub reserved: [u8; 3],
    /// Zero-initialized `v1.x` forward-extension reserve (offset `24..32`).
    pub reserved_tail: u64,
}

/// Fixed-capacity 256-byte (`#[repr(C)]`, natural `align(4)`) in-place `TraceBank<16>` state POD.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkTraceBank {
    /// Contiguous array of 16 `TraceSlot` entries (`16 x 16 = 256` bytes).
    pub slots: [TraceSlot; LMNK_TRACE_BANK_CAPACITY],
}

impl Default for LmnkTraceBank {
    fn default() -> Self {
        Self {
            slots: [TraceSlot::empty(); LMNK_TRACE_BANK_CAPACITY],
        }
    }
}

/// Versioned 40-byte (`#[repr(C)]`, natural `alignof(u64)`) operation descriptor for
/// `lmnk_trace_bank_step`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkTraceBankStepParams {
    /// Caller must initialize to `sizeof(lmnk_trace_bank_step_params_t)` (`40`, offset `0`).
    pub struct_size: u32,
    /// Operation tag (`LMNK_TRACE_OP_*`: `0=INIT`, `1=DEPOSIT`, `2=RECALL`, `3=DECAY`, offset `4`).
    pub op: u32,
    /// Record identifier for `DEPOSIT` (offset `8`).
    pub id: u32,
    /// 4x8-bit locality signature for `DEPOSIT` or query signature for `RECALL` (offset `12`).
    pub locality_sig: u32,
    /// Band mask for `RECALL` (`0` matches all occupied slots, offset `16`).
    pub sig_band_mask: u32,
    /// Effective 8-bit `PolicyTag` for `DEPOSIT` (offset `20`).
    pub policy_tag: u8,
    /// 4-bit `RESTRICT_*` mask for `DEPOSIT` (offset `21`).
    pub restrict_mask: u8,
    /// Energy increment in Q0.7 (`0..=127`) for `DEPOSIT` (offset `22`).
    pub amount_q7: u8,
    /// Protected lower floor in Q0.7 (`0..=127`) for `DEPOSIT` (offset `23`).
    pub floor_q7: u8,
    /// Minimum Q0.7 recall threshold for `RECALL` (offset `24`).
    pub threshold_q7: u8,
    /// Q0.7 consumption cost for `RECALL` (offset `25`).
    pub emit_cost_q7: u8,
    /// Integer decay right-shift (`1..=7`) for `DECAY` (offset `26`).
    pub decay_shift: u8,
    /// Forbidden `PolicyTag` bits rejected during `RECALL` (offset `27`).
    pub forbid_tags: u8,
    /// Forbidden `RESTRICT_*` bits rejected during `RECALL` (offset `28`).
    pub forbid_restrict: u8,
    /// Explicit zero-initialized reserved bytes (must be zero, offset `29..32`).
    pub reserved: [u8; 3],
    /// Explicit zero-initialized `v1.x` forward-extension reserve (must be zero, offset `32..40`).
    pub reserved_tail: u64,
}

/// Versioned 32-byte (`#[repr(C)]`, natural `alignof(u64)`) result emitted by
/// `lmnk_trace_bank_step`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkTraceBankStepResult {
    /// Caller must initialize to `sizeof(lmnk_trace_bank_step_result_t)` (`32`, offset `0`).
    pub struct_size: u32,
    /// Matched or deposited record identifier (`0` if none, offset `4`).
    pub id: u32,
    /// Slot index touched (`0..16`, or `0xFFFF` if none, offset `8`).
    pub slot_index: u16,
    /// Total occupied slots after this operation (offset `10`).
    pub active_count: u16,
    /// Total occupied pinned slots after this operation (offset `12`).
    pub pinned_count: u16,
    /// Number of settled unpinned slots reclaimed during `DECAY` (offset `14`).
    pub reclaimed_count: u16,
    /// `1` if `RECALL` found a matching slot or `DEPOSIT` succeeded, else `0` (offset `16`).
    pub found: u8,
    /// Emitted Q0.7 energy prior to consumption during `RECALL` (offset `17`).
    pub emitted_q7: u8,
    /// Number of matching 8-bit locality bands during `RECALL` (`0..=4`, offset `18`).
    pub matched_bands: u8,
    /// `PolicyTag` carried by a recalled slot (offset `19`).
    pub policy_tag: u8,
    /// Restriction mask carried by a recalled slot (offset `20`).
    pub restrict_mask: u8,
    /// Explicit zero-initialized reserved bytes (offset `21..24`).
    pub reserved: [u8; 3],
    /// Zero-initialized `v1.x` forward-extension reserve (offset `24..32`).
    pub reserved_tail: u64,
}

/// Fixed-capacity 132-byte (`#[repr(C)]`, natural `align(2)`) in-place multi-axis `BoundBank`
/// state POD.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkBoundBank {
    /// Number of active physical axes (`1..=8`).
    pub axis_count: u8,
    /// Explicit zero-initialized reserved bytes (must be zero).
    pub reserved: [u8; 3],
    /// Per-axis immutable physical bound specifications (`8 x 8 = 64` bytes).
    pub specs: [PhysicalBoundSpec; LMNK_BOUND_BANK_MAX_AXES],
    /// Per-axis live turn-cadence resource bounds (`8 x 8 = 64` bytes).
    pub bounds: [ResourceBound; LMNK_BOUND_BANK_MAX_AXES],
}

/// Versioned 104-byte (`#[repr(C)]`, natural `alignof(u64)`) operation descriptor for
/// `lmnk_bound_bank_observe`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkBoundBankObserveParams {
    /// Caller must initialize to `sizeof(lmnk_bound_bank_observe_params_t)` (`104`, offset `0`).
    pub struct_size: u32,
    /// Operation tag (`LMNK_BOUND_OP_INIT = 0`, `LMNK_BOUND_OP_OBSERVE = 1`, offset `4`).
    pub op: u32,
    /// Active axis count (`1..=8`, used during `INIT` and checked during `OBSERVE`, offset `8`).
    pub axis_count: u8,
    /// Explicit zero-initialized reserved bytes (must be zero, offset `9..12`).
    pub reserved: [u8; 3],
    /// Per-axis physical bound specs (consumed on `INIT`; ignored on `OBSERVE`, offset `12`).
    pub specs: [PhysicalBoundSpec; LMNK_BOUND_BANK_MAX_AXES],
    /// Per-axis Q0.15 samples (initial baselines on `INIT`, live loads on `OBSERVE`, offset `76`).
    pub samples_q15: [u16; LMNK_BOUND_BANK_MAX_AXES],
    /// Per-axis fault bitmask (bit `i` = fault on axis `i`, consumed on `OBSERVE`, offset `92`).
    pub fault_mask: u8,
    /// Explicit zero-initialized alignment bytes (must be zero, offset `93..96`).
    pub reserved_pad: [u8; 3],
    /// Explicit zero-initialized `v1.x` forward-extension reserve (must be zero, offset `96..104`).
    pub reserved_tail: u64,
}

/// Transient typed section descriptor passed to `lmnk_container_write` (`0 void*`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LmnkSectionInput {
    /// Non-NULL pointer to `payload_len` payload bytes.
    pub payload: *const u8,
    /// Non-zero payload byte length.
    pub payload_len: usize,
    /// Section kind identifier obeying `LMNK` (`0x0000_0200`) namespace and ascending rules.
    pub kind: u16,
    /// Per-section auxiliary flags.
    pub flags: u16,
    /// Explicit zero-initialized reserved word (must be zero).
    pub reserved: u32,
}

/// Versioned 32-byte (`#[repr(C)]`, natural `alignof(u64)`) header parameters for
/// `lmnk_container_write`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkContainerWriteParams {
    /// Caller must initialize to `sizeof(lmnk_container_write_params_t)` (`32`, offset `0`).
    pub struct_size: u32,
    /// Bitwise OR of `CONTAINER_FLAG_*` flags (offset `4`).
    pub container_flags: u32,
    /// Bound topology integrity CRC32 (`0` if unbound, offset `8`).
    pub topology_crc32: u32,
    /// Container profile discriminator (`1=State`, `2=Cache`, `3=Trace`, `4=Base`, or
    /// `0x8000..=0xFFFF`, offset `12`).
    pub profile_kind: u16,
    /// Container minor format revision (currently `0`; non-zero fails with `VERSION_MISMATCH`, offset `14`).
    pub format_minor: u16,
    /// Domain-neutral caller discriminator (`0` = core, `0x8000_0000_0000_0000..` = fork band, offset `16`).
    pub domain_tag: u64,
    /// Explicit zero-initialized `v1.x` forward-extension reserve (must be zero, offset `24..32`).
    pub reserved_tail: u64,
}

/// Versioned 64-byte (`#[repr(C)]`, natural `alignof(u64)`) verification summary emitted by
/// `lmnk_container_verify`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkContainerVerifyReport {
    /// Caller must initialize to `sizeof(lmnk_container_verify_report_t)` (`64`, offset `0`).
    pub struct_size: u32,
    /// Validated container format signature (`0x4B4E_4D4C`, offset `4`).
    pub signature: u32,
    /// Validated independent container format version (`0x0000_0200`, offset `8`).
    pub version: u32,
    /// Bound topology integrity CRC32 (`0` if unbound, offset `12`).
    pub topology_crc32: u32,
    /// Validated `CONTAINER_FLAG_*` bitmask (offset `16`).
    pub container_flags: u32,
    /// Validated container profile discriminator (offset `20`).
    pub profile_kind: u16,
    /// Validated container minor format revision (`0`, offset `22`).
    pub format_minor: u16,
    /// Exact validated container byte length (offset `24`).
    pub total_size: u64,
    /// Validated header domain discriminator (`0` = core, offset `32`).
    pub domain_tag: u64,
    /// Validated header IEEE 802.3 CRC32 (offset `40`).
    pub header_crc32: u32,
    /// Validated section-table IEEE 802.3 CRC32 (`0` when `section_count == 0`, offset `44`).
    pub section_table_crc32: u32,
    /// Number of validated sections (`0..=32`, offset `48`).
    pub section_count: u16,
    /// `1` if `CONTAINER_FLAG_LOCAL` is set, else `0` (offset `50`).
    pub is_local: u8,
    /// `1` if `CONTAINER_FLAG_PORTABLE_PACKAGE` is set, else `0` (offset `51`).
    pub is_portable: u8,
    /// Explicit zero-initialized reserved bytes (offset `52..56`).
    pub reserved: [u8; 4],
    /// Zero-initialized `v1.x` forward-extension reserve (offset `56..64`).
    pub reserved_tail: u64,
}

/// Versioned 24-byte pointer-free (`#[repr(C)]`, natural `alignof(u64)`) section slice descriptor
/// emitted by `lmnk_container_find_section`.
///
/// Carries zero pointers (`offset` + `payload_len` only) so every language (`C`, `C++`, `Python`,
/// `C#`, `Go`) slices the caller's verified container byte buffer with identical 24-byte layout
/// across 32-bit and 64-bit targets (`offset % 64 == 0`, `payload_len > 0`,
/// `offset + payload_len <= byte_len`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkContainerSectionView {
    /// Caller must initialize to `sizeof(lmnk_container_section_view_t)` (`24`, offset `0`).
    pub struct_size: u32,
    /// Matched section kind identifier (offset `4`).
    pub kind: u16,
    /// Matched section flags (offset `6`).
    pub flags: u16,
    /// 64-byte aligned byte offset from container start (offset `8`).
    pub offset: u32,
    /// Exact validated payload byte length (`> 0`, `offset + payload_len <= byte_len`, offset `12`).
    pub payload_len: u32,
    /// Zero-initialized `v1.x` forward-extension reserve (offset `16..24`).
    pub reserved_tail: u64,
}

/// Natural-alignment 16-byte (`#[repr(C)]`, `align(4)`) wire candidate branch for
/// `lmnk_shadow_select_best` (`0` implicit padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkShadowBranch {
    /// Four-state `Lacuna` code (`0=Unobserved`, `1=Interior`, `2=Exterior`, `3=Undefined`, offset `0`).
    pub lacuna: u8,
    /// Bitwise OR of `SHADOW_BRANCH_FLAG_*` (`0x00..=0x0F`, offset `1`).
    pub flags: u8,
    /// Explicit zero-initialized reserved word (must be zero on all 4 slots, offset `2..4`).
    pub reserved: u16,
    /// Pure integer branch evaluation cost (smaller wins, offset `4..8`).
    pub cost: u32,
    /// `Pathless` opaque branch identifier (offset `8..12`).
    pub branch_tag: u32,
    /// Explicit zero-initialized reserved tail word (must be zero on all 4 slots, offset `12..16`).
    pub reserved_tail: u32,
}

/// Versioned 80-byte (`#[repr(C)]`, natural `alignof(u64)`, `MIN_PREFIX_SIZE = 80`) strict width-4
/// zone-typed `Shadow` selection input packet accepted by `lmnk_shadow_select_best`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkShadowSelectParams {
    /// Caller must initialize to `sizeof(lmnk_shadow_select_params_t)` (`80`, offset `0`).
    pub struct_size: u32,
    /// Evaluation zone (`0 = PublicOnly`, `1 = Confined`; other values fail closed, offset `4`).
    pub zone_mode: u8,
    /// Four-bit active candidate mask (`0x00..=0x0F`; inactive slots must be all-zero, offset `5`).
    pub active_mask: u8,
    /// Four-bit required guard mask (must be subset of `active_mask`, offset `6`).
    pub required_mask: u8,
    /// Reserved parameter flags (must be zero, offset `7`).
    pub flags: u8,
    /// Fixed width-4 candidate branch array (`4 x 16 = 64 B`, offset `8..72`).
    pub branches: [LmnkShadowBranch; SHADOW_MAX_BRANCHES],
    /// Explicit zero-initialized `v1.x` forward-extension reserve (must be zero, offset `72..80`).
    pub reserved_tail: u64,
}

/// Versioned 24-byte (`#[repr(C)]`, natural `alignof(u64)`, `MIN_PREFIX_SIZE = 24`) convergence
/// verdict emitted by `lmnk_shadow_select_best`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkShadowVerdict {
    /// Caller must initialize to `sizeof(lmnk_shadow_verdict_t)` (`24`, offset `0`).
    pub struct_size: u32,
    /// Convergence status (`0=Skip`, `1=Nominal`, `2=Evaluated`, `3=Undefined`, offset `4`).
    pub status: u8,
    /// Resulting 4-state `Lacuna` code (`0..=3`, offset `5`).
    pub outcome_lacuna: u8,
    /// Winning slot index (`0..=3`, or `0xFF` = `LMNK_SHADOW_NO_SELECTION` when none, offset `6`).
    pub selected_slot: u8,
    /// Four-bit mask of active slots disqualified by `Undefined`, `VETOED`, or `MASKED` (offset `7`).
    pub why_rejected_mask: u8,
    /// Winning branch integer cost (`0` when `selected_slot == 0xFF`, offset `8..12`).
    pub selected_cost: u32,
    /// Winning branch `Pathless` identifier (`0` when `selected_slot == 0xFF`, offset `12..16`).
    pub selected_branch_tag: u32,
    /// Zero-initialized `v1.x` forward-extension reserve (offset `16..24`).
    pub reserved_tail: u64,
}

// ===================================================================
// 5. Pure-Safe Little-Endian Prefix-Compat & Output-Slot Codecs
// ===================================================================

/// Maximum byte width of any versioned Prefix-Compat POD (`LmnkKernelStepParams = 288 B`).
pub(crate) const MAX_VERSIONED_POD_BYTES: usize = size_of::<LmnkKernelStepParams>();

/// Internal contract for `struct_size`-prefixed PODs supporting bidirectional Prefix-Compat using
/// strictly safe little-endian byte decoding (`0 unsafe`, zero `transmute`, zero `copy_nonoverlapping`).
pub(crate) trait PrefixPod: Copy {
    /// Minimum accepted `caller_size` (for `0x0000_0B00` production types, `size_of::<Self>()`).
    const MIN_PREFIX_SIZE: usize = size_of::<Self>();

    /// Decodes `Self` from a zero-extended little-endian buffer of exact length `size_of::<Self>()`.
    fn decode_le_bytes(src: &[u8]) -> Self;
}

/// Internal contract allowing [`crate::ffi_ptr::OutPrefixSlot`] to write both unversioned and
/// `struct_size`-prefixed output PODs into `&mut [MaybeUninit<u8>]` with `0 unsafe`.
pub(crate) trait OutSlotWrite: Sized {
    /// Stamps `struct_size` when writing a versioned Prefix-Compat POD (no-op for unversioned).
    #[inline(always)]
    fn stamp_prefix_size(&mut self, _size: u32) {}

    /// Encodes `self` into `dst` (`dst.len() <= size_of::<Self>()`) without reading `dst`.
    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]);
}

#[inline(always)]
fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline(always)]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline(always)]
fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[inline(always)]
fn wr_u16(dst: &mut [u8], off: usize, v: u16) {
    dst[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline(always)]
fn wr_i16(dst: &mut [u8], off: usize, v: i16) {
    dst[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline(always)]
fn wr_u32(dst: &mut [u8], off: usize, v: u32) {
    dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline(always)]
fn wr_u64(dst: &mut [u8], off: usize, v: u64) {
    dst[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline(always)]
fn rd_bound_spec(b: &[u8], off: usize) -> PhysicalBoundSpec {
    PhysicalBoundSpec {
        ceiling_q15: rd_u16(b, off),
        floor_q15: rd_u16(b, off + 2),
        ema_shift: b[off + 4],
        recovery_q7: b[off + 5],
        min_headroom_q7: b[off + 6],
        reserved: b[off + 7],
    }
}

#[inline(always)]
fn wr_bound_spec(dst: &mut [u8], off: usize, s: PhysicalBoundSpec) {
    wr_u16(dst, off, s.ceiling_q15);
    wr_u16(dst, off + 2, s.floor_q15);
    dst[off + 4] = s.ema_shift;
    dst[off + 5] = s.recovery_q7;
    dst[off + 6] = s.min_headroom_q7;
    dst[off + 7] = s.reserved;
}

#[inline(always)]
fn wr_resource_bound(dst: &mut [u8], off: usize, r: ResourceBound) {
    wr_u16(dst, off, r.baseline_q15);
    dst[off + 2] = r.headroom_q7;
    dst[off + 3] = r.deficit_q7;
    dst[off + 4] = r.status_flags;
    dst[off + 5..off + 8].copy_from_slice(&r.reserved);
}

#[inline(always)]
fn wr_energy_trace(dst: &mut [u8], off: usize, e: EnergyTrace) {
    dst[off] = e.level_q7;
    dst[off + 1] = e.floor_q7;
    dst[off + 2] = e.deposit_count;
    dst[off + 3] = e.emit_count;
}

impl PrefixPod for LmnkAbiInfo {
    fn decode_le_bytes(b: &[u8]) -> Self {
        Self {
            struct_size: rd_u32(b, 0),
            abi_version_hex: rd_u32(b, 4),
            capability_flags: rd_u64(b, 8),
            container_signature: rd_u32(b, 16),
            container_version_hex: rd_u32(b, 20),
            size_port_observation: rd_u32(b, 24),
            size_boundary_pulse: rd_u32(b, 28),
            size_space_topology: rd_u32(b, 32),
            size_kernel_state: rd_u32(b, 36),
            size_trace_bank: rd_u32(b, 40),
            size_bound_bank: rd_u32(b, 44),
            size_rule_table: rd_u32(b, 48),
            size_bound_summary: rd_u32(b, 52),
            reserved_tail: rd_u64(b, 56),
        }
    }
}

impl OutSlotWrite for LmnkAbiInfo {
    fn stamp_prefix_size(&mut self, size: u32) {
        self.struct_size = size;
    }

    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        let mut buf = [0u8; size_of::<Self>()];
        wr_u32(&mut buf, 0, self.struct_size);
        wr_u32(&mut buf, 4, self.abi_version_hex);
        wr_u64(&mut buf, 8, self.capability_flags);
        wr_u32(&mut buf, 16, self.container_signature);
        wr_u32(&mut buf, 20, self.container_version_hex);
        wr_u32(&mut buf, 24, self.size_port_observation);
        wr_u32(&mut buf, 28, self.size_boundary_pulse);
        wr_u32(&mut buf, 32, self.size_space_topology);
        wr_u32(&mut buf, 36, self.size_kernel_state);
        wr_u32(&mut buf, 40, self.size_trace_bank);
        wr_u32(&mut buf, 44, self.size_bound_bank);
        wr_u32(&mut buf, 48, self.size_rule_table);
        wr_u32(&mut buf, 52, self.size_bound_summary);
        wr_u64(&mut buf, 56, self.reserved_tail);
        dst.write_copy_of_slice(&buf[..dst.len()]);
    }
}

impl PrefixPod for LmnkKernelPolicy {
    fn decode_le_bytes(b: &[u8]) -> Self {
        let mut clauses = [TagClause::disabled(); MAX_TAG_CLAUSES];
        let mut i = 0usize;
        while i < MAX_TAG_CLAUSES {
            let off = 32 + i * 2;
            clauses[i] = TagClause {
                watch_mask: b[off],
                bad_pattern: b[off + 1],
            };
            i += 1;
        }
        let mut reserved = [0u8; 7];
        reserved.copy_from_slice(&b[49..56]);
        Self {
            struct_size: rd_u32(b, 0),
            bound_spec: rd_bound_spec(b, 4),
            residual: LmnkResidualPolicy {
                mode: b[12],
                decay_shift: b[13],
                emit_cost_q7: b[14],
                floor_q7: b[15],
            },
            contact_lens: ContactLens {
                reference_sig: rd_u32(b, 16),
                sig_band_mask: rd_u32(b, 20),
                channel_mask: rd_u16(b, 24),
                accept_roles: b[26],
                forbid_roles: b[27],
                accept_tags: b[28],
                forbid_tags: b[29],
                lens_flags: b[30],
                reserved: b[31],
            },
            junction_policy: JunctionPolicy {
                tag_clauses: clauses,
            },
            step_budget_limit: b[48],
            reserved,
            reserved_tail: rd_u64(b, 56),
        }
    }
}

impl PrefixPod for LmnkKernelStepParams {
    fn decode_le_bytes(b: &[u8]) -> Self {
        let mut observations = [PortObservation::unobserved(); MAX_PORTS];
        let mut p = 0usize;
        while p < MAX_PORTS {
            let off = 12 + p * ATOMIC_OBSERVATION_BYTES;
            observations[p] = PortObservation {
                locality_sig: rd_u32(b, off),
                pressure_q15: rd_u16(b, off + 4),
                reserved: rd_u16(b, off + 6),
                lacuna_code: b[off + 8],
                policy_tag: b[off + 9],
                restrict_mask: b[off + 10],
                conflict_q7: b[off + 11],
                deficit_q7: b[off + 12],
                confidence_q7: b[off + 13],
                obs_flags: b[off + 14],
                age_epochs: AgeEpochs::new(b[off + 15]),
            };
            p += 1;
        }
        let mut lane_scores_q7 = [0u8; MAX_LANES];
        lane_scores_q7.copy_from_slice(&b[272..280]);
        Self {
            struct_size: rd_u32(b, 0),
            scope: ScopeFrame {
                focal_mask: rd_u16(b, 4),
                read_mask: rd_u16(b, 6),
                write_mask: rd_u16(b, 8),
                reserved: rd_u16(b, 10),
            },
            observations,
            load_sample_q15: rd_u16(b, 268),
            external_fault: b[270],
            reserved: b[271],
            lane_scores_q7,
            reserved_tail: rd_u64(b, 280),
        }
    }
}

impl PrefixPod for LmnkKernelStepDecision {
    fn decode_le_bytes(b: &[u8]) -> Self {
        Self {
            struct_size: rd_u32(b, 0),
            resolved_port_mask: rd_u16(b, 4),
            dropped_port_mask: rd_u16(b, 6),
            egress_blocked_mask: rd_u16(b, 8),
            candidate_mask: rd_u16(b, 10),
            primary_lane: b[12],
            active_lane_mask: b[13],
            decision_flags: b[14],
            emitted_residual_q7: b[15],
            budget_remaining: b[16],
            junction_link_count: b[17],
            junction_vetoed_pairs: b[18],
            action_clearance_count: b[19],
            commit_clearance_count: b[20],
            reserved: [b[21], b[22], b[23]],
            reserved_tail: rd_u64(b, 24),
        }
    }
}

impl OutSlotWrite for LmnkKernelStepDecision {
    fn stamp_prefix_size(&mut self, size: u32) {
        self.struct_size = size;
    }

    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        let mut buf = [0u8; size_of::<Self>()];
        wr_u32(&mut buf, 0, self.struct_size);
        wr_u16(&mut buf, 4, self.resolved_port_mask);
        wr_u16(&mut buf, 6, self.dropped_port_mask);
        wr_u16(&mut buf, 8, self.egress_blocked_mask);
        wr_u16(&mut buf, 10, self.candidate_mask);
        buf[12] = self.primary_lane;
        buf[13] = self.active_lane_mask;
        buf[14] = self.decision_flags;
        buf[15] = self.emitted_residual_q7;
        buf[16] = self.budget_remaining;
        buf[17] = self.junction_link_count;
        buf[18] = self.junction_vetoed_pairs;
        buf[19] = self.action_clearance_count;
        buf[20] = self.commit_clearance_count;
        buf[21..24].copy_from_slice(&self.reserved);
        wr_u64(&mut buf, 24, self.reserved_tail);
        dst.write_copy_of_slice(&buf[..dst.len()]);
    }
}

impl PrefixPod for LmnkPublicEvalParams {
    fn decode_le_bytes(b: &[u8]) -> Self {
        Self {
            struct_size: rd_u32(b, 0),
            locality_sig: rd_u32(b, 4),
            pressure_q15: rd_u16(b, 8),
            load_sample_q15: rd_u16(b, 10),
            raw_lanes4: b[12],
            policy_tag: b[13],
            restrict_mask: b[14],
            conflict_q7: b[15],
            deficit_q7: b[16],
            confidence_q7: b[17],
            external_fault: b[18],
            active_mask: b[19],
            reserved: [b[20], b[21], b[22], b[23]],
            reserved_tail: rd_u64(b, 24),
        }
    }
}

impl PrefixPod for LmnkTraceBankStepParams {
    fn decode_le_bytes(b: &[u8]) -> Self {
        Self {
            struct_size: rd_u32(b, 0),
            op: rd_u32(b, 4),
            id: rd_u32(b, 8),
            locality_sig: rd_u32(b, 12),
            sig_band_mask: rd_u32(b, 16),
            policy_tag: b[20],
            restrict_mask: b[21],
            amount_q7: b[22],
            floor_q7: b[23],
            threshold_q7: b[24],
            emit_cost_q7: b[25],
            decay_shift: b[26],
            forbid_tags: b[27],
            forbid_restrict: b[28],
            reserved: [b[29], b[30], b[31]],
            reserved_tail: rd_u64(b, 32),
        }
    }
}

impl PrefixPod for LmnkTraceBankStepResult {
    fn decode_le_bytes(b: &[u8]) -> Self {
        Self {
            struct_size: rd_u32(b, 0),
            id: rd_u32(b, 4),
            slot_index: rd_u16(b, 8),
            active_count: rd_u16(b, 10),
            pinned_count: rd_u16(b, 12),
            reclaimed_count: rd_u16(b, 14),
            found: b[16],
            emitted_q7: b[17],
            matched_bands: b[18],
            policy_tag: b[19],
            restrict_mask: b[20],
            reserved: [b[21], b[22], b[23]],
            reserved_tail: rd_u64(b, 24),
        }
    }
}

impl OutSlotWrite for LmnkTraceBankStepResult {
    fn stamp_prefix_size(&mut self, size: u32) {
        self.struct_size = size;
    }

    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        let mut buf = [0u8; size_of::<Self>()];
        wr_u32(&mut buf, 0, self.struct_size);
        wr_u32(&mut buf, 4, self.id);
        wr_u16(&mut buf, 8, self.slot_index);
        wr_u16(&mut buf, 10, self.active_count);
        wr_u16(&mut buf, 12, self.pinned_count);
        wr_u16(&mut buf, 14, self.reclaimed_count);
        buf[16] = self.found;
        buf[17] = self.emitted_q7;
        buf[18] = self.matched_bands;
        buf[19] = self.policy_tag;
        buf[20] = self.restrict_mask;
        buf[21..24].copy_from_slice(&self.reserved);
        wr_u64(&mut buf, 24, self.reserved_tail);
        dst.write_copy_of_slice(&buf[..dst.len()]);
    }
}

const ZERO_BOUND_SPEC_POD: PhysicalBoundSpec = PhysicalBoundSpec {
    ceiling_q15: 0,
    floor_q15: 0,
    ema_shift: 0,
    recovery_q7: 0,
    min_headroom_q7: 0,
    reserved: 0,
};

impl PrefixPod for LmnkBoundBankObserveParams {
    fn decode_le_bytes(b: &[u8]) -> Self {
        let mut specs = [ZERO_BOUND_SPEC_POD; LMNK_BOUND_BANK_MAX_AXES];
        let mut samples_q15 = [0u16; LMNK_BOUND_BANK_MAX_AXES];
        let mut i = 0usize;
        while i < LMNK_BOUND_BANK_MAX_AXES {
            specs[i] = rd_bound_spec(b, 12 + i * 8);
            samples_q15[i] = rd_u16(b, 76 + i * 2);
            i += 1;
        }
        Self {
            struct_size: rd_u32(b, 0),
            op: rd_u32(b, 4),
            axis_count: b[8],
            reserved: [b[9], b[10], b[11]],
            specs,
            samples_q15,
            fault_mask: b[92],
            reserved_pad: [b[93], b[94], b[95]],
            reserved_tail: rd_u64(b, 96),
        }
    }
}

impl PrefixPod for LmnkContainerWriteParams {
    fn decode_le_bytes(b: &[u8]) -> Self {
        Self {
            struct_size: rd_u32(b, 0),
            container_flags: rd_u32(b, 4),
            topology_crc32: rd_u32(b, 8),
            profile_kind: rd_u16(b, 12),
            format_minor: rd_u16(b, 14),
            domain_tag: rd_u64(b, 16),
            reserved_tail: rd_u64(b, 24),
        }
    }
}

impl PrefixPod for LmnkContainerVerifyReport {
    fn decode_le_bytes(b: &[u8]) -> Self {
        Self {
            struct_size: rd_u32(b, 0),
            signature: rd_u32(b, 4),
            version: rd_u32(b, 8),
            topology_crc32: rd_u32(b, 12),
            container_flags: rd_u32(b, 16),
            profile_kind: rd_u16(b, 20),
            format_minor: rd_u16(b, 22),
            total_size: rd_u64(b, 24),
            domain_tag: rd_u64(b, 32),
            header_crc32: rd_u32(b, 40),
            section_table_crc32: rd_u32(b, 44),
            section_count: rd_u16(b, 48),
            is_local: b[50],
            is_portable: b[51],
            reserved: [b[52], b[53], b[54], b[55]],
            reserved_tail: rd_u64(b, 56),
        }
    }
}

impl OutSlotWrite for LmnkContainerVerifyReport {
    fn stamp_prefix_size(&mut self, size: u32) {
        self.struct_size = size;
    }

    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        let mut buf = [0u8; size_of::<Self>()];
        wr_u32(&mut buf, 0, self.struct_size);
        wr_u32(&mut buf, 4, self.signature);
        wr_u32(&mut buf, 8, self.version);
        wr_u32(&mut buf, 12, self.topology_crc32);
        wr_u32(&mut buf, 16, self.container_flags);
        wr_u16(&mut buf, 20, self.profile_kind);
        wr_u16(&mut buf, 22, self.format_minor);
        wr_u64(&mut buf, 24, self.total_size);
        wr_u64(&mut buf, 32, self.domain_tag);
        wr_u32(&mut buf, 40, self.header_crc32);
        wr_u32(&mut buf, 44, self.section_table_crc32);
        wr_u16(&mut buf, 48, self.section_count);
        buf[50] = self.is_local;
        buf[51] = self.is_portable;
        buf[52..56].copy_from_slice(&self.reserved);
        wr_u64(&mut buf, 56, self.reserved_tail);
        dst.write_copy_of_slice(&buf[..dst.len()]);
    }
}

impl PrefixPod for LmnkContainerSectionView {
    fn decode_le_bytes(b: &[u8]) -> Self {
        Self {
            struct_size: rd_u32(b, 0),
            kind: rd_u16(b, 4),
            flags: rd_u16(b, 6),
            offset: rd_u32(b, 8),
            payload_len: rd_u32(b, 12),
            reserved_tail: rd_u64(b, 16),
        }
    }
}

impl OutSlotWrite for LmnkContainerSectionView {
    fn stamp_prefix_size(&mut self, size: u32) {
        self.struct_size = size;
    }

    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        let mut buf = [0u8; size_of::<Self>()];
        wr_u32(&mut buf, 0, self.struct_size);
        wr_u16(&mut buf, 4, self.kind);
        wr_u16(&mut buf, 6, self.flags);
        wr_u32(&mut buf, 8, self.offset);
        wr_u32(&mut buf, 12, self.payload_len);
        wr_u64(&mut buf, 16, self.reserved_tail);
        dst.write_copy_of_slice(&buf[..dst.len()]);
    }
}

impl PrefixPod for LmnkShadowSelectParams {
    fn decode_le_bytes(b: &[u8]) -> Self {
        let mut branches = [LmnkShadowBranch::default(); SHADOW_MAX_BRANCHES];
        let mut i = 0usize;
        while i < SHADOW_MAX_BRANCHES {
            let off = 8 + i * 16;
            branches[i] = LmnkShadowBranch {
                lacuna: b[off],
                flags: b[off + 1],
                reserved: rd_u16(b, off + 2),
                cost: rd_u32(b, off + 4),
                branch_tag: rd_u32(b, off + 8),
                reserved_tail: rd_u32(b, off + 12),
            };
            i += 1;
        }
        Self {
            struct_size: rd_u32(b, 0),
            zone_mode: b[4],
            active_mask: b[5],
            required_mask: b[6],
            flags: b[7],
            branches,
            reserved_tail: rd_u64(b, 72),
        }
    }
}

impl PrefixPod for LmnkShadowVerdict {
    fn decode_le_bytes(b: &[u8]) -> Self {
        Self {
            struct_size: rd_u32(b, 0),
            status: b[4],
            outcome_lacuna: b[5],
            selected_slot: b[6],
            why_rejected_mask: b[7],
            selected_cost: rd_u32(b, 8),
            selected_branch_tag: rd_u32(b, 12),
            reserved_tail: rd_u64(b, 16),
        }
    }
}

impl OutSlotWrite for LmnkShadowVerdict {
    fn stamp_prefix_size(&mut self, size: u32) {
        self.struct_size = size;
    }

    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        let mut buf = [0u8; size_of::<Self>()];
        wr_u32(&mut buf, 0, self.struct_size);
        buf[4] = self.status;
        buf[5] = self.outcome_lacuna;
        buf[6] = self.selected_slot;
        buf[7] = self.why_rejected_mask;
        wr_u32(&mut buf, 8, self.selected_cost);
        wr_u32(&mut buf, 12, self.selected_branch_tag);
        wr_u64(&mut buf, 16, self.reserved_tail);
        dst.write_copy_of_slice(&buf[..dst.len()]);
    }
}

impl OutSlotWrite for KernelState {
    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        let mut buf = [0u8; size_of::<Self>()];
        wr_u32(&mut buf, 0, self.epoch_id.raw());
        wr_resource_bound(&mut buf, 4, self.resource_bound);
        wr_energy_trace(&mut buf, 12, self.residual_trace);
        buf[16..20].copy_from_slice(&self.reserved);
        dst.write_copy_of_slice(&buf[..dst.len()]);
    }
}

impl OutSlotWrite for SpaceTopology {
    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        let mut buf = [0u8; size_of::<Self>()];
        wr_u16(&mut buf, 0, self.valid_port_mask);
        wr_u16(&mut buf, 2, self.pinned_port_mask);
        buf[4] = self.port_count;
        buf[5] = self.lane_count;
        buf[6] = self.flags;
        buf[7] = self.reserved;
        let mut i = 0usize;
        while i < MAX_PORTS {
            let off = 8 + i * 4;
            buf[off] = self.ports[i].policy_tag.raw();
            buf[off + 1] = self.ports[i].restrict_mask;
            buf[off + 2] = self.ports[i].role_flags;
            buf[off + 3] = self.ports[i].reserved;
            i += 1;
        }
        let mut l = 0usize;
        while l < MAX_LANES {
            let off = 72 + l * 8;
            wr_u16(&mut buf, off, self.lanes[l].port_mask);
            wr_u16(&mut buf, off + 2, self.lanes[l].required_mask);
            buf[off + 4] = self.lanes[l].base_priority_q7;
            buf[off + 5] = self.lanes[l].lane_flags;
            buf[off + 6..off + 8].copy_from_slice(&self.lanes[l].reserved);
            l += 1;
        }
        let mut c = 0usize;
        while c < MAX_POLICY_CLAUSES {
            let off = 136 + c * 4;
            wr_u16(&mut buf, off, self.policy_clauses[c].watch_mask);
            wr_u16(&mut buf, off + 2, self.policy_clauses[c].bad_pattern);
            c += 1;
        }
        let mut t = 0usize;
        while t < MAX_TAG_CLAUSES {
            let off = 200 + t * 2;
            buf[off] = self.tag_clauses[t].watch_mask;
            buf[off + 1] = self.tag_clauses[t].bad_pattern;
            t += 1;
        }
        dst.write_copy_of_slice(&buf[..dst.len()]);
    }
}

impl OutSlotWrite for LmnkBoundaryPulse {
    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        let mut buf = [0u8; size_of::<Self>()];
        wr_u32(&mut buf, 0, self.epoch_id.raw());
        wr_u32(&mut buf, 4, self.locality_sig);
        wr_u32(&mut buf, 8, self.parent_delta_epochs);
        wr_u16(&mut buf, 12, self.source_port_mask);
        wr_u16(&mut buf, 14, self.selected_port_mask);
        wr_u16(&mut buf, 16, self.dropped_port_mask);
        wr_u16(&mut buf, 18, self.vetoed_clause_mask);
        wr_u16(&mut buf, 20, self.egress_blocked_mask);
        wr_u16(&mut buf, 22, self.pressure_q15);
        wr_i16(&mut buf, 24, self.pressure_delta_q15);
        wr_u16(&mut buf, 26, self.pulse_flags);
        wr_u16(&mut buf, 28, self.tension_port_mask);
        wr_u16(&mut buf, 30, self.space_tag);
        buf[32] = self.active_lane_mask;
        buf[33] = self.primary_lane;
        buf[34] = self.tag_violation_mask;
        buf[35] = self.active_tag_mask;
        buf[36] = self.taint_restrict_mask;
        buf[37] = self.state_code;
        buf[38] = self.trigger_code;
        buf[39] = self.headroom_q7;
        buf[40] = self.deficit_q7;
        buf[41] = self.conflict_q7;
        buf[42] = self.residual_q7;
        buf[43] = self.verified_link_count;
        buf[44] = self.budget_remaining;
        buf[45] = self.confidence_q7;
        buf[46] = self.tension_q7;
        buf[47] = self.tension_kind;
        buf[48..64].copy_from_slice(&self.reserved);
        dst.write_copy_of_slice(&buf[..dst.len()]);
    }
}

impl OutSlotWrite for LmnkTraceBank {
    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        let mut buf = [0u8; size_of::<Self>()];
        let mut i = 0usize;
        while i < LMNK_TRACE_BANK_CAPACITY {
            let off = i * 16;
            let s = self.slots[i];
            wr_u32(&mut buf, off, s.id);
            wr_u32(&mut buf, off + 4, s.locality_sig);
            wr_energy_trace(&mut buf, off + 8, s.trace);
            buf[off + 12] = s.policy_tag.raw();
            buf[off + 13] = s.restrict_mask;
            buf[off + 14] = s.age_epochs.raw();
            buf[off + 15] = s.flags;
            i += 1;
        }
        dst.write_copy_of_slice(&buf[..dst.len()]);
    }
}

impl OutSlotWrite for LmnkBoundBank {
    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        let mut buf = [0u8; size_of::<Self>()];
        buf[0] = self.axis_count;
        buf[1..4].copy_from_slice(&self.reserved);
        let mut i = 0usize;
        while i < LMNK_BOUND_BANK_MAX_AXES {
            wr_bound_spec(&mut buf, 4 + i * 8, self.specs[i]);
            wr_resource_bound(&mut buf, 68 + i * 8, self.bounds[i]);
            i += 1;
        }
        dst.write_copy_of_slice(&buf[..dst.len()]);
    }
}

impl OutSlotWrite for BoundSummary {
    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        let buf = [
            self.min_headroom_q7,
            self.max_deficit_q7,
            self.bottleneck_axis,
            self.any_ceiling_or_fault,
            self.permit_irreversible,
            self.reserved[0],
            self.reserved[1],
            self.reserved[2],
        ];
        dst.write_copy_of_slice(&buf[..dst.len()]);
    }
}

impl OutSlotWrite for LmnkLacunaRuleTable {
    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        dst.write_copy_of_slice(&self.packed[..dst.len()]);
    }
}

impl OutSlotWrite for u8 {
    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        let buf = [*self];
        dst.write_copy_of_slice(&buf[..dst.len()]);
    }
}

impl OutSlotWrite for usize {
    fn encode_le_prefix(&self, dst: &mut [MaybeUninit<u8>]) {
        let buf = self.to_le_bytes();
        dst.write_copy_of_slice(&buf[..dst.len()]);
    }
}

// ===================================================================
// 6. Compile-Time Layout, Natural Alignment & 1:1 Offset Proofs
// ===================================================================

const _: () = {
    // Re-exported Lv.0..Lv.2 wire structs (all 15 natural-aligned size + align assertions).
    assert!(size_of::<PolicyClause>() == 4);
    assert!(align_of::<PolicyClause>() == 2);
    assert!(size_of::<TagClause>() == 2);
    assert!(align_of::<TagClause>() == 1);
    assert!(size_of::<ScopeFrame>() == 8);
    assert!(align_of::<ScopeFrame>() == 2);
    assert!(size_of::<PortObservation>() == ATOMIC_OBSERVATION_BYTES);
    assert!(align_of::<PortObservation>() == 4);
    assert!(size_of::<PortSpec>() == 4);
    assert!(align_of::<PortSpec>() == 1);
    assert!(size_of::<LaneSpec>() == 8);
    assert!(align_of::<LaneSpec>() == 2);
    assert!(size_of::<SpaceTopology>() == 216);
    assert!(align_of::<SpaceTopology>() == 2);
    assert!(size_of::<PhysicalBoundSpec>() == 8);
    assert!(align_of::<PhysicalBoundSpec>() == 2);
    assert!(size_of::<ResourceBound>() == 8);
    assert!(align_of::<ResourceBound>() == 2);
    assert!(size_of::<EnergyTrace>() == 4);
    assert!(align_of::<EnergyTrace>() == 1);
    assert!(size_of::<KernelState>() == 20);
    assert!(align_of::<KernelState>() == 4);
    assert!(size_of::<ContactLens>() == 16);
    assert!(align_of::<ContactLens>() == 4);
    assert!(size_of::<JunctionPolicy>() == 16);
    assert!(align_of::<JunctionPolicy>() == 1);
    assert!(size_of::<TraceSlot>() == 16);
    assert!(align_of::<TraceSlot>() == 4);
    assert!(size_of::<BoundSummary>() == 8);
    assert!(align_of::<BoundSummary>() == 1);

    // LmnkBoundaryPulse: natural align(4) <= 8 B, 64 B, 1:1 member-offset lock with BoundaryPulse.
    assert!(size_of::<LmnkBoundaryPulse>() == ATOMIC_FRAME_BYTES);
    assert!(align_of::<LmnkBoundaryPulse>() == 4);
    assert!(size_of::<BoundaryPulse>() == ATOMIC_FRAME_BYTES);
    assert!(align_of::<BoundaryPulse>() == ATOMIC_FRAME_BYTES);
    assert!(offset_of!(LmnkBoundaryPulse, epoch_id) == offset_of!(BoundaryPulse, epoch_id));
    assert!(offset_of!(LmnkBoundaryPulse, locality_sig) == offset_of!(BoundaryPulse, locality_sig));
    assert!(
        offset_of!(LmnkBoundaryPulse, parent_delta_epochs)
            == offset_of!(BoundaryPulse, parent_delta_epochs)
    );
    assert!(
        offset_of!(LmnkBoundaryPulse, source_port_mask)
            == offset_of!(BoundaryPulse, source_port_mask)
    );
    assert!(
        offset_of!(LmnkBoundaryPulse, selected_port_mask)
            == offset_of!(BoundaryPulse, selected_port_mask)
    );
    assert!(
        offset_of!(LmnkBoundaryPulse, dropped_port_mask)
            == offset_of!(BoundaryPulse, dropped_port_mask)
    );
    assert!(
        offset_of!(LmnkBoundaryPulse, vetoed_clause_mask)
            == offset_of!(BoundaryPulse, vetoed_clause_mask)
    );
    assert!(
        offset_of!(LmnkBoundaryPulse, egress_blocked_mask)
            == offset_of!(BoundaryPulse, egress_blocked_mask)
    );
    assert!(offset_of!(LmnkBoundaryPulse, pressure_q15) == offset_of!(BoundaryPulse, pressure_q15));
    assert!(
        offset_of!(LmnkBoundaryPulse, pressure_delta_q15)
            == offset_of!(BoundaryPulse, pressure_delta_q15)
    );
    assert!(offset_of!(LmnkBoundaryPulse, pulse_flags) == offset_of!(BoundaryPulse, pulse_flags));
    assert!(
        offset_of!(LmnkBoundaryPulse, tension_port_mask)
            == offset_of!(BoundaryPulse, tension_port_mask)
    );
    assert!(offset_of!(LmnkBoundaryPulse, space_tag) == offset_of!(BoundaryPulse, space_tag));
    assert!(
        offset_of!(LmnkBoundaryPulse, active_lane_mask)
            == offset_of!(BoundaryPulse, active_lane_mask)
    );
    assert!(offset_of!(LmnkBoundaryPulse, primary_lane) == offset_of!(BoundaryPulse, primary_lane));
    assert!(
        offset_of!(LmnkBoundaryPulse, tag_violation_mask)
            == offset_of!(BoundaryPulse, tag_violation_mask)
    );
    assert!(
        offset_of!(LmnkBoundaryPulse, active_tag_mask)
            == offset_of!(BoundaryPulse, active_tag_mask)
    );
    assert!(
        offset_of!(LmnkBoundaryPulse, taint_restrict_mask)
            == offset_of!(BoundaryPulse, taint_restrict_mask)
    );
    assert!(offset_of!(LmnkBoundaryPulse, state_code) == offset_of!(BoundaryPulse, state_code));
    assert!(offset_of!(LmnkBoundaryPulse, trigger_code) == offset_of!(BoundaryPulse, trigger_code));
    assert!(offset_of!(LmnkBoundaryPulse, headroom_q7) == offset_of!(BoundaryPulse, headroom_q7));
    assert!(offset_of!(LmnkBoundaryPulse, deficit_q7) == offset_of!(BoundaryPulse, deficit_q7));
    assert!(offset_of!(LmnkBoundaryPulse, conflict_q7) == offset_of!(BoundaryPulse, conflict_q7));
    assert!(offset_of!(LmnkBoundaryPulse, residual_q7) == offset_of!(BoundaryPulse, residual_q7));
    assert!(
        offset_of!(LmnkBoundaryPulse, verified_link_count)
            == offset_of!(BoundaryPulse, verified_link_count)
    );
    assert!(
        offset_of!(LmnkBoundaryPulse, budget_remaining)
            == offset_of!(BoundaryPulse, budget_remaining)
    );
    assert!(
        offset_of!(LmnkBoundaryPulse, confidence_q7) == offset_of!(BoundaryPulse, confidence_q7)
    );
    assert!(offset_of!(LmnkBoundaryPulse, tension_q7) == offset_of!(BoundaryPulse, tension_q7));
    assert!(offset_of!(LmnkBoundaryPulse, tension_kind) == offset_of!(BoundaryPulse, tension_kind));
    assert!(offset_of!(LmnkBoundaryPulse, reserved) == offset_of!(BoundaryPulse, reserved));

    // Universal frame 64B table & filter PODs (natural align(1), 64 B).
    assert!(size_of::<LmnkLacunaRuleTable>() == ATOMIC_FRAME_BYTES);
    assert!(align_of::<LmnkLacunaRuleTable>() == 1);
    assert!(size_of::<LmnkRejectFilter>() == ATOMIC_FRAME_BYTES);
    assert!(align_of::<LmnkRejectFilter>() == 1);

    // Non-versioned helper PODs.
    assert!(size_of::<LmnkResidualPolicy>() == 4);
    assert!(align_of::<LmnkResidualPolicy>() == 1);
    assert!(size_of::<LmnkTraceBank>() == 256);
    assert!(align_of::<LmnkTraceBank>() == 4);
    assert!(size_of::<LmnkBoundBank>() == 132);
    assert!(align_of::<LmnkBoundBank>() == 2);
    assert!(offset_of!(LmnkBoundBank, specs) == 4);
    assert!(offset_of!(LmnkBoundBank, bounds) == 68);
    assert!(size_of::<LmnkShadowBranch>() == 16);
    assert!(align_of::<LmnkShadowBranch>() == 4);
    assert!(offset_of!(LmnkShadowBranch, lacuna) == 0);
    assert!(offset_of!(LmnkShadowBranch, flags) == 1);
    assert!(offset_of!(LmnkShadowBranch, reserved) == 2);
    assert!(offset_of!(LmnkShadowBranch, cost) == 4);
    assert!(offset_of!(LmnkShadowBranch, branch_tag) == 8);
    assert!(offset_of!(LmnkShadowBranch, reserved_tail) == 12);
    assert!(size_of::<LmnkSectionInput>() == size_of::<*const u8>() + size_of::<usize>() + 8);
    assert!(align_of::<LmnkSectionInput>() == align_of::<*const u8>());
    assert!(offset_of!(LmnkSectionInput, payload_len) == size_of::<*const u8>());
    assert!(offset_of!(LmnkSectionInput, kind) == size_of::<*const u8>() + size_of::<usize>());

    // All 13 struct_size-versioned PODs: size % 8 == 0, align == align_of::<u64>(), >= 8 B u64 tail.
    assert!(size_of::<LmnkAbiInfo>() == 64);
    assert!(align_of::<LmnkAbiInfo>() == align_of::<u64>());
    assert!(offset_of!(LmnkAbiInfo, capability_flags) == 8);
    assert!(offset_of!(LmnkAbiInfo, container_signature) == 16);
    assert!(offset_of!(LmnkAbiInfo, size_port_observation) == 24);
    assert!(offset_of!(LmnkAbiInfo, size_trace_bank) == 40);
    assert!(offset_of!(LmnkAbiInfo, size_bound_bank) == 44);
    assert!(offset_of!(LmnkAbiInfo, size_rule_table) == 48);
    assert!(offset_of!(LmnkAbiInfo, size_bound_summary) == 52);
    assert!(offset_of!(LmnkAbiInfo, reserved_tail) == 56);

    assert!(size_of::<LmnkKernelPolicy>() == 64);
    assert!(align_of::<LmnkKernelPolicy>() == align_of::<u64>());
    assert!(offset_of!(LmnkKernelPolicy, bound_spec) == 4);
    assert!(offset_of!(LmnkKernelPolicy, residual) == 12);
    assert!(offset_of!(LmnkKernelPolicy, contact_lens) == 16);
    assert!(offset_of!(LmnkKernelPolicy, junction_policy) == 32);
    assert!(offset_of!(LmnkKernelPolicy, step_budget_limit) == 48);
    assert!(offset_of!(LmnkKernelPolicy, reserved) == 49);
    assert!(offset_of!(LmnkKernelPolicy, reserved_tail) == 56);

    assert!(size_of::<LmnkKernelStepParams>() == 288);
    assert!(align_of::<LmnkKernelStepParams>() == align_of::<u64>());
    assert!(offset_of!(LmnkKernelStepParams, scope) == 4);
    assert!(offset_of!(LmnkKernelStepParams, observations) == 12);
    assert!(offset_of!(LmnkKernelStepParams, load_sample_q15) == 268);
    assert!(offset_of!(LmnkKernelStepParams, lane_scores_q7) == 272);
    assert!(offset_of!(LmnkKernelStepParams, reserved_tail) == 280);

    assert!(size_of::<LmnkKernelStepDecision>() == 32);
    assert!(align_of::<LmnkKernelStepDecision>() == align_of::<u64>());
    assert!(offset_of!(LmnkKernelStepDecision, resolved_port_mask) == 4);
    assert!(offset_of!(LmnkKernelStepDecision, candidate_mask) == 10);
    assert!(offset_of!(LmnkKernelStepDecision, primary_lane) == 12);
    assert!(offset_of!(LmnkKernelStepDecision, active_lane_mask) == 13);
    assert!(offset_of!(LmnkKernelStepDecision, decision_flags) == 14);
    assert!(offset_of!(LmnkKernelStepDecision, action_clearance_count) == 19);
    assert!(offset_of!(LmnkKernelStepDecision, commit_clearance_count) == 20);
    assert!(offset_of!(LmnkKernelStepDecision, reserved) == 21);
    assert!(offset_of!(LmnkKernelStepDecision, reserved_tail) == 24);

    assert!(size_of::<LmnkPublicEvalParams>() == 32);
    assert!(align_of::<LmnkPublicEvalParams>() == align_of::<u64>());
    assert!(offset_of!(LmnkPublicEvalParams, locality_sig) == 4);
    assert!(offset_of!(LmnkPublicEvalParams, pressure_q15) == 8);
    assert!(offset_of!(LmnkPublicEvalParams, load_sample_q15) == 10);
    assert!(offset_of!(LmnkPublicEvalParams, raw_lanes4) == 12);
    assert!(offset_of!(LmnkPublicEvalParams, policy_tag) == 13);
    assert!(offset_of!(LmnkPublicEvalParams, restrict_mask) == 14);
    assert!(offset_of!(LmnkPublicEvalParams, conflict_q7) == 15);
    assert!(offset_of!(LmnkPublicEvalParams, deficit_q7) == 16);
    assert!(offset_of!(LmnkPublicEvalParams, confidence_q7) == 17);
    assert!(offset_of!(LmnkPublicEvalParams, external_fault) == 18);
    assert!(offset_of!(LmnkPublicEvalParams, active_mask) == 19);
    assert!(offset_of!(LmnkPublicEvalParams, reserved) == 20);
    assert!(offset_of!(LmnkPublicEvalParams, reserved_tail) == 24);

    assert!(size_of::<LmnkTraceBankStepParams>() == 40);
    assert!(align_of::<LmnkTraceBankStepParams>() == align_of::<u64>());
    assert!(offset_of!(LmnkTraceBankStepParams, policy_tag) == 20);
    assert!(offset_of!(LmnkTraceBankStepParams, forbid_tags) == 27);
    assert!(offset_of!(LmnkTraceBankStepParams, forbid_restrict) == 28);
    assert!(offset_of!(LmnkTraceBankStepParams, reserved) == 29);
    assert!(offset_of!(LmnkTraceBankStepParams, reserved_tail) == 32);

    assert!(size_of::<LmnkTraceBankStepResult>() == 32);
    assert!(align_of::<LmnkTraceBankStepResult>() == align_of::<u64>());
    assert!(offset_of!(LmnkTraceBankStepResult, slot_index) == 8);
    assert!(offset_of!(LmnkTraceBankStepResult, found) == 16);
    assert!(offset_of!(LmnkTraceBankStepResult, reserved) == 21);
    assert!(offset_of!(LmnkTraceBankStepResult, reserved_tail) == 24);

    assert!(size_of::<LmnkBoundBankObserveParams>() == 104);
    assert!(align_of::<LmnkBoundBankObserveParams>() == align_of::<u64>());
    assert!(offset_of!(LmnkBoundBankObserveParams, specs) == 12);
    assert!(offset_of!(LmnkBoundBankObserveParams, samples_q15) == 76);
    assert!(offset_of!(LmnkBoundBankObserveParams, fault_mask) == 92);
    assert!(offset_of!(LmnkBoundBankObserveParams, reserved_pad) == 93);
    assert!(offset_of!(LmnkBoundBankObserveParams, reserved_tail) == 96);

    assert!(size_of::<LmnkContainerWriteParams>() == 32);
    assert!(align_of::<LmnkContainerWriteParams>() == align_of::<u64>());
    assert!(offset_of!(LmnkContainerWriteParams, profile_kind) == 12);
    assert!(offset_of!(LmnkContainerWriteParams, format_minor) == 14);
    assert!(offset_of!(LmnkContainerWriteParams, domain_tag) == 16);
    assert!(offset_of!(LmnkContainerWriteParams, reserved_tail) == 24);

    assert!(size_of::<LmnkContainerVerifyReport>() == 64);
    assert!(align_of::<LmnkContainerVerifyReport>() == align_of::<u64>());
    assert!(offset_of!(LmnkContainerVerifyReport, signature) == 4);
    assert!(offset_of!(LmnkContainerVerifyReport, profile_kind) == 20);
    assert!(offset_of!(LmnkContainerVerifyReport, format_minor) == 22);
    assert!(offset_of!(LmnkContainerVerifyReport, total_size) == 24);
    assert!(offset_of!(LmnkContainerVerifyReport, domain_tag) == 32);
    assert!(offset_of!(LmnkContainerVerifyReport, header_crc32) == 40);
    assert!(offset_of!(LmnkContainerVerifyReport, section_table_crc32) == 44);
    assert!(offset_of!(LmnkContainerVerifyReport, section_count) == 48);
    assert!(offset_of!(LmnkContainerVerifyReport, is_local) == 50);
    assert!(offset_of!(LmnkContainerVerifyReport, is_portable) == 51);
    assert!(offset_of!(LmnkContainerVerifyReport, reserved) == 52);
    assert!(offset_of!(LmnkContainerVerifyReport, reserved_tail) == 56);

    assert!(size_of::<LmnkContainerSectionView>() == 24);
    assert!(align_of::<LmnkContainerSectionView>() == align_of::<u64>());
    assert!(offset_of!(LmnkContainerSectionView, struct_size) == 0);
    assert!(offset_of!(LmnkContainerSectionView, kind) == 4);
    assert!(offset_of!(LmnkContainerSectionView, flags) == 6);
    assert!(offset_of!(LmnkContainerSectionView, offset) == 8);
    assert!(offset_of!(LmnkContainerSectionView, payload_len) == 12);
    assert!(offset_of!(LmnkContainerSectionView, reserved_tail) == 16);

    assert!(size_of::<LmnkShadowSelectParams>() == 80);
    assert!(align_of::<LmnkShadowSelectParams>() == align_of::<u64>());
    assert!(offset_of!(LmnkShadowSelectParams, struct_size) == 0);
    assert!(offset_of!(LmnkShadowSelectParams, zone_mode) == 4);
    assert!(offset_of!(LmnkShadowSelectParams, active_mask) == 5);
    assert!(offset_of!(LmnkShadowSelectParams, required_mask) == 6);
    assert!(offset_of!(LmnkShadowSelectParams, flags) == 7);
    assert!(offset_of!(LmnkShadowSelectParams, branches) == 8);
    assert!(offset_of!(LmnkShadowSelectParams, reserved_tail) == 72);
    // Compile-time witness anchoring wire-readability of `zone_mode` when
    // `shadow.rs` decodes the scrubbed stack byte buffer directly at offset 4.
    let zero_branch = LmnkShadowBranch {
        lacuna: 0,
        flags: 0,
        reserved: 0,
        cost: 0,
        branch_tag: 0,
        reserved_tail: 0,
    };
    let sample_shadow = LmnkShadowSelectParams {
        struct_size: 80,
        zone_mode: 0,
        active_mask: 0,
        required_mask: 0,
        flags: 0,
        branches: [zero_branch; 4],
        reserved_tail: 0,
    };
    assert!(sample_shadow.zone_mode == 0);

    assert!(size_of::<LmnkShadowVerdict>() == 24);
    assert!(align_of::<LmnkShadowVerdict>() == align_of::<u64>());
    assert!(offset_of!(LmnkShadowVerdict, struct_size) == 0);
    assert!(offset_of!(LmnkShadowVerdict, status) == 4);
    assert!(offset_of!(LmnkShadowVerdict, outcome_lacuna) == 5);
    assert!(offset_of!(LmnkShadowVerdict, selected_slot) == 6);
    assert!(offset_of!(LmnkShadowVerdict, why_rejected_mask) == 7);
    assert!(offset_of!(LmnkShadowVerdict, selected_cost) == 8);
    assert!(offset_of!(LmnkShadowVerdict, selected_branch_tag) == 12);
    assert!(offset_of!(LmnkShadowVerdict, reserved_tail) == 16);
};
