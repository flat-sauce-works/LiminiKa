// name: substrate/interpretation/ffi/src/types.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Canonical `0x0000_0A00` C-ABI constants, status codes, and natural-alignment (`<= 8 B`)
//! zero-padding `#[repr(C)]` POD structures shared 1:1 with `ffi/include/liminika/lmnk_types.h`.
//!
//! Every C-facing struct in this module uses fixed-width integer primitives only (zero Rust enums,
//! zero `bool`, zero `NonZero`, zero `void*`/`c_void`, zero implicit compiler padding, and natural
//! alignment `<= 8 B`), allowing polyglot wrappers (`C11`, `C++20`, `ctypes`, `P/Invoke`, `cgo`)
//! to allocate structures natively while arbitrary caller byte patterns are validated fail-closed.

use core::mem::{align_of, offset_of, size_of};

use liminika_core::{BoundSummary, TraceSlot};
use liminika_kernel::{
    ContactLens, EnergyTrace, JunctionPolicy, KernelState, LaneSpec, MAX_LANES, PhysicalBoundSpec,
    PortSpec, ResourceBound, SpaceTopology,
};
use liminika_liminal::{
    ABI_COMPAT_MASK, ABI_VERSION_HEX, ABI_VERSION_MAJOR, ABI_VERSION_MINOR, ABI_VERSION_PATCH,
    ATOMIC_FRAME_BYTES, ATOMIC_OBSERVATION_BYTES, BOUND_BANK_MAX_AXES, BoundaryPulse, LogicalEpoch,
    MAX_PORTS, PULSE_RESERVED_LEN, PolicyClause, PortObservation, SHADOW_MAX_BRANCHES, ScopeFrame,
    TRACE_BANK_CAPACITY, TagClause,
};

// ===================================================================
// 1. ABI Version & Capability Constants
// ===================================================================

/// Major version of the LiminiKa `0x0000_0A00` C-ABI.
pub const LMNK_ABI_VERSION_MAJOR: u32 = ABI_VERSION_MAJOR;

/// Minor version of the LiminiKa `0x0000_0A00` C-ABI.
pub const LMNK_ABI_VERSION_MINOR: u32 = ABI_VERSION_MINOR;

/// Patch version of the LiminiKa `0x0000_0A00` C-ABI.
pub const LMNK_ABI_VERSION_PATCH: u32 = ABI_VERSION_PATCH;

/// Packed hexadecimal ABI version (`0x0000_0A00`).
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
// 2. Status Codes (`lmnk_status_t = i32`)
// ===================================================================

/// Signed 32-bit C-ABI status code (`0` indicates success, negative values indicate errors).
pub type LmnkStatus = i32;

/// Operation succeeded.
pub const LMNK_OK: LmnkStatus = 0;

/// Caller supplied an out-of-range value, unknown op tag, unknown flag, or invalid argument.
pub const LMNK_ERR_INVALID_ARGUMENT: LmnkStatus = -1;

/// Caller-supplied output or input buffer is smaller than required.
pub const LMNK_ERR_BUFFER_TOO_SMALL: LmnkStatus = -3;

/// Internal panic was caught at the `extern "C"` boundary without unwinding into C.
pub const LMNK_ERR_PANIC_CAUGHT: LmnkStatus = -4;

/// Required pointer argument was `NULL`.
pub const LMNK_ERR_NULL_POINTER: LmnkStatus = -5;

/// Caller-supplied state POD violated structural or invariant constraints.
pub const LMNK_ERR_INVALID_STATE: LmnkStatus = -6;

/// Container or payload format version did not match `0x0000_0A00`.
pub const LMNK_ERR_VERSION_MISMATCH: LmnkStatus = -7;

/// Pointer argument did not satisfy the target type's required byte alignment.
pub const LMNK_ERR_ALIGNMENT: LmnkStatus = -8;

/// Fixed-capacity state bank could not accept a new entry (for example, all slots are pinned).
pub const LMNK_ERR_CAPACITY_EXHAUSTED: LmnkStatus = -10;

/// Requested section or entry was not present.
pub const LMNK_ERR_NOT_FOUND: LmnkStatus = -20;

/// Binary container failed format signature, alignment, span, reserved-byte, or CRC32 check.
pub const LMNK_ERR_CONTAINER_CORRUPTED: LmnkStatus = -50;

/// `SpaceTopology` failed fail-closed structural, mask, flag, or TCAM clause validation.
pub const LMNK_ERR_TOPOLOGY_INVALID: LmnkStatus = -52;

/// `CONTAINER_FLAG_LOCAL` contaminated a `CONTAINER_FLAG_PORTABLE_PACKAGE` container.
pub const LMNK_ERR_LOCAL_CONTAMINATION: LmnkStatus = -102;

/// Leading `struct_size` member did not satisfy Prefix-Compat bounds for this ABI version.
pub const LMNK_ERR_STRUCT_SIZE: LmnkStatus = -110;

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
///
/// Compile-time `offset_of!` assertions below lock every member byte-for-byte to `BoundaryPulse`
/// while permitting standard 4/8-byte aligned buffers across C11, C++20, Python `ctypes`, and C#
/// `P/Invoke`.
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
    /// Returns an all-zero inert [`LmnkBoundaryPulse`].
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

/// Natural-alignment (`#[repr(C)]`, `64 B`, `align(1)`, endian-independent) 256-state × 2-bit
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

/// Natural-alignment (`#[repr(C)]`, `64 B`, `align(1)`, endian-independent) 256-state × 2-bit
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

/// Versioned 24-byte (`#[repr(C)]`, natural `align(4)`) minimal public-default evaluation packet
/// accepted by `lmnk_eval_public_default`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkPublicEvalParams {
    /// Caller must initialize to `sizeof(lmnk_public_eval_params_t)` (`24`, offset `0`).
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
    /// Public `PolicyTag` bits (secret, local-only, and reserved bits fail closed, offset `13`).
    pub policy_tag: u8,
    /// Public `RESTRICT_*` bits (local-only, no-egress, and reserved bits fail closed, offset `14`).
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
    /// Explicit zero-initialized reserved tail bytes (must be zero, offset `20..24`).
    pub reserved: [u8; 4],
}

/// Versioned 64-byte (`#[repr(C)]`, natural `align(8)`) ABI handshake and layout summary populated
/// by `lmnk_abi_info`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkAbiInfo {
    /// Caller must initialize to `sizeof(lmnk_abi_info_t)` (`64`).
    pub struct_size: u32,
    /// Packed hexadecimal ABI version (`0x0000_0A00`).
    pub abi_version_hex: u32,
    /// Bitwise OR of `LMNK_CAP_*` compile-time and architectural capability flags.
    pub capability_flags: u64,
    /// Binary container format signature (`0x4B4E_4D4C`, ASCII `"LMNK"` little-endian).
    pub container_signature: u32,
    /// Binary container format version (`0x0000_0A00`).
    pub container_version_hex: u32,
    /// Exact byte size of `PortObservation` (`16`).
    pub size_port_observation: u32,
    /// Exact byte size of `LmnkBoundaryPulse` (`64`).
    pub size_boundary_pulse: u32,
    /// Exact byte size of `SpaceTopology` (`216`).
    pub size_space_topology: u32,
    /// Exact byte size of `KernelState` (`20`).
    pub size_kernel_state: u32,
    /// Exact byte size of `LmnkTraceBank` (`256`).
    pub size_trace_bank: u32,
    /// Exact byte size of `LmnkBoundBank` (`132`).
    pub size_bound_bank: u32,
    /// Exact byte size of `LmnkLacunaRuleTable` (`64`, offset `48`).
    pub size_rule_table: u32,
    /// Exact byte size of `BoundSummary` (`8`, offset `52`).
    pub size_bound_summary: u32,
    /// Zero-initialized forward-extension words (`8` bytes, 8-byte aligned).
    pub reserved: [u32; 2],
}

/// Raw integer-only 4-byte (`#[repr(C)]`) C-ABI mirror of `ResidualPolicy` (avoids invalid Rust
/// enum discriminants when reading untrusted C memory).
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

/// Versioned 52-byte (`#[repr(C)]`, natural `align(4)`) externally injected policy for
/// `lmnk_kernel_step`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkKernelPolicy {
    /// Caller must initialize to `sizeof(lmnk_kernel_policy_t)` (`52`).
    pub struct_size: u32,
    /// Turn-cadence continuous physical bound specification (`8` bytes).
    pub bound_spec: PhysicalBoundSpec,
    /// Residual energy trace mode and decay parameters (`4` bytes).
    pub residual: LmnkResidualPolicy,
    /// Parameter-free channel contact lens (`16` bytes).
    pub contact_lens: ContactLens,
    /// Pairwise junction TCAM policy (`16` bytes).
    pub junction_policy: JunctionPolicy,
    /// Chain-cadence discrete step budget minted fresh per turn.
    pub step_budget_limit: u8,
    /// Explicit zero-initialized reserved bytes (must be zero).
    pub reserved: [u8; 3],
}

/// Versioned 288-byte (`#[repr(C)]`, natural `align(4)`) per-turn input packet for
/// `lmnk_kernel_step`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkKernelStepParams {
    /// Caller must initialize to `sizeof(lmnk_kernel_step_params_t)` (`288`).
    pub struct_size: u32,
    /// Directed focal / read / write port scope (`8` bytes).
    pub scope: ScopeFrame,
    /// Per-port 16-byte observations (`16 x 16 = 256` bytes).
    pub observations: [PortObservation; MAX_PORTS],
    /// Live hardware or domain load sample in Q0.15 (`0..=32768`).
    pub load_sample_q15: u16,
    /// External fault sentinel (`0` = normal, `1` = fault; values `> 1` rejected fail-closed).
    pub external_fault: u8,
    /// Explicit zero-initialized alignment byte (must be zero).
    pub reserved: u8,
    /// Optional dynamic per-lane scores in Q0.7 (`0..=127`).
    pub lane_scores_q7: [u8; MAX_LANES],
    /// Explicit zero-initialized forward-extension tail (`8` bytes at 8-byte-aligned offset `280`;
    /// must be zero).
    pub reserved_tail: [u8; 8],
}

/// Optional versioned 24-byte (`#[repr(C)]`, natural `align(4)`) detailed decision report emitted
/// alongside the 64-byte `LmnkBoundaryPulse` by `lmnk_kernel_step`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkKernelStepDecision {
    /// Caller must initialize to `sizeof(lmnk_kernel_step_decision_t)` (`24`, offset `0`).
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

/// Versioned 32-byte (`#[repr(C)]`, natural `align(4)`) operation descriptor for
/// `lmnk_trace_bank_step`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkTraceBankStepParams {
    /// Caller must initialize to `sizeof(lmnk_trace_bank_step_params_t)` (`32`).
    pub struct_size: u32,
    /// Operation tag (`LMNK_TRACE_OP_*`: `0=INIT`, `1=DEPOSIT`, `2=RECALL`, `3=DECAY`).
    pub op: u32,
    /// Record identifier for `DEPOSIT`.
    pub id: u32,
    /// 4x8-bit locality signature for `DEPOSIT` or query signature for `RECALL`.
    pub locality_sig: u32,
    /// Band mask for `RECALL` (`0` matches all occupied slots).
    pub sig_band_mask: u32,
    /// Effective 8-bit `PolicyTag` for `DEPOSIT`.
    pub policy_tag: u8,
    /// 5-bit `RESTRICT_*` mask for `DEPOSIT`.
    pub restrict_mask: u8,
    /// Energy increment in Q0.7 (`0..=127`) for `DEPOSIT`.
    pub amount_q7: u8,
    /// Protected lower floor in Q0.7 (`0..=127`) for `DEPOSIT`.
    pub floor_q7: u8,
    /// Minimum Q0.7 recall threshold for `RECALL`.
    pub threshold_q7: u8,
    /// Q0.7 consumption cost for `RECALL`.
    pub emit_cost_q7: u8,
    /// Integer decay right-shift (`1..=7`) for `DECAY`.
    pub decay_shift: u8,
    /// Forbidden `PolicyTag` bits rejected during `RECALL` (e.g. `POLICY_TAG_SECRET`).
    pub forbid_tags: u8,
    /// Forbidden `RESTRICT_*` bits rejected during `RECALL` (e.g. `RESTRICT_LOCAL_ONLY`).
    pub forbid_restrict: u8,
    /// Explicit zero-initialized reserved bytes (must be zero).
    pub reserved: [u8; 3],
}

/// Versioned 24-byte (`#[repr(C)]`, natural `align(4)`) result emitted by `lmnk_trace_bank_step`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkTraceBankStepResult {
    /// Caller must initialize to `sizeof(lmnk_trace_bank_step_result_t)` (`24`).
    pub struct_size: u32,
    /// Matched or deposited record identifier (`0` if none).
    pub id: u32,
    /// Slot index touched (`0..16`, or `0xFFFF` if none).
    pub slot_index: u16,
    /// Total occupied slots after this operation.
    pub active_count: u16,
    /// Total occupied pinned slots after this operation.
    pub pinned_count: u16,
    /// Number of settled unpinned slots reclaimed during `DECAY`.
    pub reclaimed_count: u16,
    /// `1` if `RECALL` found a matching slot or `DEPOSIT` succeeded, else `0`.
    pub found: u8,
    /// Emitted Q0.7 energy prior to consumption during `RECALL`.
    pub emitted_q7: u8,
    /// Number of matching 8-bit locality bands during `RECALL` (`0..=4`).
    pub matched_bands: u8,
    /// `PolicyTag` carried by a recalled slot.
    pub policy_tag: u8,
    /// Restriction mask carried by a recalled slot.
    pub restrict_mask: u8,
    /// Explicit zero-initialized reserved bytes.
    pub reserved: [u8; 3],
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

/// Versioned 96-byte (`#[repr(C)]`, natural `align(4)`) operation descriptor for
/// `lmnk_bound_bank_observe`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkBoundBankObserveParams {
    /// Caller must initialize to `sizeof(lmnk_bound_bank_observe_params_t)` (`96`).
    pub struct_size: u32,
    /// Operation tag (`LMNK_BOUND_OP_INIT = 0`, `LMNK_BOUND_OP_OBSERVE = 1`).
    pub op: u32,
    /// Active axis count (`1..=8`, used during `INIT` and checked during `OBSERVE`).
    pub axis_count: u8,
    /// Explicit zero-initialized reserved bytes (must be zero).
    pub reserved: [u8; 3],
    /// Per-axis physical bound specs (consumed on `INIT`; ignored on `OBSERVE`).
    pub specs: [PhysicalBoundSpec; LMNK_BOUND_BANK_MAX_AXES],
    /// Per-axis Q0.15 samples (initial baselines on `INIT`, live loads on `OBSERVE`).
    pub samples_q15: [u16; LMNK_BOUND_BANK_MAX_AXES],
    /// Per-axis fault bitmask (bit `i` = fault on axis `i`, consumed on `OBSERVE`).
    pub fault_mask: u8,
    /// Explicit zero-initialized reserved tail bytes (must be zero).
    pub reserved_tail: [u8; 3],
}

/// Transient typed section descriptor passed to `lmnk_container_write` (`0 void*`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LmnkSectionInput {
    /// Non-NULL pointer to `payload_len` payload bytes.
    pub payload: *const u8,
    /// Non-zero payload byte length.
    pub payload_len: usize,
    /// Section kind identifier obeying `0x0000_0A00` namespace rules.
    pub kind: u16,
    /// Per-section auxiliary flags.
    pub flags: u16,
    /// Explicit zero-initialized reserved word (must be zero).
    pub reserved: u32,
}

/// Versioned 24-byte (`#[repr(C)]`, natural `align(8)`) header parameters for
/// `lmnk_container_write`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkContainerWriteParams {
    /// Caller must initialize to `sizeof(lmnk_container_write_params_t)` (`24`).
    pub struct_size: u32,
    /// Bitwise OR of `CONTAINER_FLAG_*` flags.
    pub container_flags: u32,
    /// Bound topology integrity CRC32 (`0` if unbound).
    pub topology_crc32: u32,
    /// Container profile discriminator (`1=State`, `2=Cache`, or `0x8000..=0xFFFF`; `0` and
    /// `3..=0x7FFF` rejected fail-closed, offset `12`).
    pub profile_kind: u16,
    /// Container minor format revision (currently `0`; non-zero rejected fail-closed, offset `14`).
    pub format_minor: u16,
    /// Logical or wall-clock epoch timestamp in seconds (offset `16`).
    pub timestamp_epoch_sec: u64,
}

/// Versioned 64-byte (`#[repr(C)]`, natural `align(8)`) verification summary emitted by
/// `lmnk_container_verify`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkContainerVerifyReport {
    /// Caller must initialize to `sizeof(lmnk_container_verify_report_t)` (`64`).
    pub struct_size: u32,
    /// Validated container format signature (`0x4B4E_4D4C`).
    pub signature: u32,
    /// Validated container format version (`0x0000_0A00`).
    pub version: u32,
    /// Bound topology integrity CRC32 (`0` if unbound).
    pub topology_crc32: u32,
    /// Validated `CONTAINER_FLAG_*` bitmask.
    pub container_flags: u32,
    /// Validated container profile discriminator (`1=State`, `2=Cache`, or `0x8000..=0xFFFF`,
    /// offset `20`).
    pub profile_kind: u16,
    /// Validated container minor format revision (`0`, offset `22`).
    pub format_minor: u16,
    /// Exact validated container byte length (offset `24`).
    pub total_size: u64,
    /// Header timestamp in epoch seconds (offset `32`).
    pub timestamp_epoch_sec: u64,
    /// Validated header IEEE 802.3 CRC32 (offset `40`).
    pub header_crc32: u32,
    /// Validated section-table IEEE 802.3 CRC32 (`0` when `section_count == 0`, offset `44`).
    pub section_table_crc32: u32,
    /// Number of validated sections (`0..=32`, offset `48`).
    pub section_count: u16,
    /// Validated header reserved word (`0`, offset `50`).
    pub header_reserved: u16,
    /// `1` if `CONTAINER_FLAG_LOCAL` is set, else `0` (offset `52`).
    pub is_local: u8,
    /// `1` if `CONTAINER_FLAG_PORTABLE_PACKAGE` is set, else `0` (offset `53`).
    pub is_portable: u8,
    /// Explicit zero-initialized reserved tail bytes (offset `54..64`).
    pub reserved: [u8; 10],
}

/// Versioned zero-copy section view emitted by `lmnk_container_find_section` (`0 void*`).
///
/// GC-managed language wrappers (`Python`, `C#`, `Go`) may index directly into the caller's input
/// container buffer via `(offset, payload_len)` without pinning `payload_ptr`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LmnkContainerSectionView {
    /// Caller must initialize to `sizeof(lmnk_container_section_view_t)`.
    pub struct_size: u32,
    /// Matched section kind identifier.
    pub kind: u16,
    /// Matched section flags.
    pub flags: u16,
    /// 64-byte aligned byte offset from container start.
    pub offset: u32,
    /// Validated IEEE 802.3 CRC32 of the section payload.
    pub payload_crc32: u32,
    /// Zero-copy pointer into the caller's input container buffer.
    pub payload_ptr: *const u8,
    /// Exact payload byte length.
    pub payload_len: usize,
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

/// Versioned 80-byte (`#[repr(C)]`, natural `align(4)`, `MIN_PREFIX_SIZE = 80`) strict width-4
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
    pub reserved: [u8; 8],
}

/// Versioned 24-byte (`#[repr(C)]`, natural `align(4)`, `MIN_PREFIX_SIZE = 24`) convergence verdict
/// emitted by `lmnk_shadow_select_best`.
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
    pub reserved: [u8; 8],
}

// ===================================================================
// 5. Bidirectional Prefix-Compat & Output-Slot Traits (Internal)
// ===================================================================

/// Internal contract for `struct_size`-prefixed PODs supporting bidirectional Prefix-Compat across
/// `ffi_ptr::InPrefixCopy` and `ffi_ptr::OutPrefixSlot`.
pub(crate) trait PrefixPod: Copy {
    /// Minimum accepted `caller_size` (for `0x0000_0A00` production types, `size_of::<Self>()`).
    const MIN_PREFIX_SIZE: usize = size_of::<Self>();

    /// Returns a zero-initialized instance (Zero-Is-Safest fallback for Case A missing tail).
    fn zeroed_pod() -> Self;
}

/// Internal contract allowing [`crate::ffi_ptr::OutPrefixSlot`] to write both unversioned and
/// `struct_size`-prefixed output PODs through a single audited `unsafe` write block.
pub(crate) trait OutSlotWrite: Sized {
    /// Stamps `struct_size` when writing a versioned Prefix-Compat POD (no-op for unversioned).
    #[inline(always)]
    fn stamp_prefix_size(&mut self, _size: u32) {}
}

const ZERO_BOUND_SPEC_POD: PhysicalBoundSpec = PhysicalBoundSpec {
    ceiling_q15: 0,
    floor_q15: 0,
    ema_shift: 0,
    recovery_q7: 0,
    min_headroom_q7: 0,
    reserved: 0,
};

impl PrefixPod for LmnkAbiInfo {
    fn zeroed_pod() -> Self {
        Self::default()
    }
}

impl OutSlotWrite for LmnkAbiInfo {
    fn stamp_prefix_size(&mut self, size: u32) {
        self.struct_size = size;
    }
}

impl PrefixPod for LmnkKernelPolicy {
    fn zeroed_pod() -> Self {
        Self {
            struct_size: 0,
            bound_spec: ZERO_BOUND_SPEC_POD,
            residual: LmnkResidualPolicy::default(),
            contact_lens: ContactLens::open(0, 0),
            junction_policy: JunctionPolicy::default(),
            step_budget_limit: 0,
            reserved: [0; 3],
        }
    }
}

impl PrefixPod for LmnkKernelStepParams {
    fn zeroed_pod() -> Self {
        Self {
            struct_size: 0,
            scope: ScopeFrame::empty(),
            observations: [PortObservation::unobserved(); MAX_PORTS],
            load_sample_q15: 0,
            external_fault: 0,
            reserved: 0,
            lane_scores_q7: [0; MAX_LANES],
            reserved_tail: [0; 8],
        }
    }
}

impl PrefixPod for LmnkKernelStepDecision {
    fn zeroed_pod() -> Self {
        Self::default()
    }
}

impl OutSlotWrite for LmnkKernelStepDecision {
    fn stamp_prefix_size(&mut self, size: u32) {
        self.struct_size = size;
    }
}

impl PrefixPod for LmnkPublicEvalParams {
    fn zeroed_pod() -> Self {
        Self::default()
    }
}

impl PrefixPod for LmnkTraceBankStepParams {
    fn zeroed_pod() -> Self {
        Self::default()
    }
}

impl PrefixPod for LmnkTraceBankStepResult {
    fn zeroed_pod() -> Self {
        Self::default()
    }
}

impl OutSlotWrite for LmnkTraceBankStepResult {
    fn stamp_prefix_size(&mut self, size: u32) {
        self.struct_size = size;
    }
}

impl PrefixPod for LmnkBoundBankObserveParams {
    fn zeroed_pod() -> Self {
        Self {
            struct_size: 0,
            op: 0,
            axis_count: 0,
            reserved: [0; 3],
            specs: [ZERO_BOUND_SPEC_POD; LMNK_BOUND_BANK_MAX_AXES],
            samples_q15: [0; LMNK_BOUND_BANK_MAX_AXES],
            fault_mask: 0,
            reserved_tail: [0; 3],
        }
    }
}

impl PrefixPod for LmnkContainerWriteParams {
    fn zeroed_pod() -> Self {
        Self::default()
    }
}

impl PrefixPod for LmnkContainerVerifyReport {
    fn zeroed_pod() -> Self {
        Self::default()
    }
}

impl OutSlotWrite for LmnkContainerVerifyReport {
    fn stamp_prefix_size(&mut self, size: u32) {
        self.struct_size = size;
    }
}

impl PrefixPod for LmnkContainerSectionView {
    fn zeroed_pod() -> Self {
        Self {
            struct_size: 0,
            kind: 0,
            flags: 0,
            offset: 0,
            payload_crc32: 0,
            payload_ptr: core::ptr::null(),
            payload_len: 0,
        }
    }
}

impl OutSlotWrite for LmnkContainerSectionView {
    fn stamp_prefix_size(&mut self, size: u32) {
        self.struct_size = size;
    }
}

impl PrefixPod for LmnkShadowSelectParams {
    fn zeroed_pod() -> Self {
        Self::default()
    }
}

impl PrefixPod for LmnkShadowVerdict {
    fn zeroed_pod() -> Self {
        Self::default()
    }
}

impl OutSlotWrite for LmnkShadowVerdict {
    fn stamp_prefix_size(&mut self, size: u32) {
        self.struct_size = size;
    }
}

impl OutSlotWrite for KernelState {}
impl OutSlotWrite for LmnkBoundaryPulse {}
impl OutSlotWrite for LmnkTraceBank {}
impl OutSlotWrite for LmnkBoundBank {}
impl OutSlotWrite for BoundSummary {}
impl OutSlotWrite for LmnkLacunaRuleTable {}
impl OutSlotWrite for u8 {}
impl OutSlotWrite for usize {}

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

    // Universal frame 64B table & filter PODs (natural align(1), 64 B) + 24 B public eval params.
    assert!(size_of::<LmnkLacunaRuleTable>() == ATOMIC_FRAME_BYTES);
    assert!(align_of::<LmnkLacunaRuleTable>() == 1);
    assert!(size_of::<LmnkRejectFilter>() == ATOMIC_FRAME_BYTES);
    assert!(align_of::<LmnkRejectFilter>() == 1);

    assert!(size_of::<LmnkPublicEvalParams>() == 24);
    assert!(align_of::<LmnkPublicEvalParams>() == 4);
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

    // FFI versioned parameter, state, and report structs (all natural align <= 8 B).
    assert!(size_of::<LmnkAbiInfo>() == 64);
    assert!(align_of::<LmnkAbiInfo>() == 8);
    assert!(offset_of!(LmnkAbiInfo, capability_flags) == 8);
    assert!(offset_of!(LmnkAbiInfo, container_signature) == 16);
    assert!(offset_of!(LmnkAbiInfo, size_port_observation) == 24);
    assert!(offset_of!(LmnkAbiInfo, size_trace_bank) == 40);
    assert!(offset_of!(LmnkAbiInfo, size_bound_bank) == 44);
    assert!(offset_of!(LmnkAbiInfo, size_rule_table) == 48);
    assert!(offset_of!(LmnkAbiInfo, size_bound_summary) == 52);
    assert!(offset_of!(LmnkAbiInfo, reserved) == 56);

    assert!(size_of::<LmnkResidualPolicy>() == 4);
    assert!(align_of::<LmnkResidualPolicy>() == 1);

    assert!(size_of::<LmnkKernelPolicy>() == 52);
    assert!(align_of::<LmnkKernelPolicy>() == 4);
    assert!(offset_of!(LmnkKernelPolicy, bound_spec) == 4);
    assert!(offset_of!(LmnkKernelPolicy, residual) == 12);
    assert!(offset_of!(LmnkKernelPolicy, contact_lens) == 16);
    assert!(offset_of!(LmnkKernelPolicy, junction_policy) == 32);
    assert!(offset_of!(LmnkKernelPolicy, step_budget_limit) == 48);
    assert!(offset_of!(LmnkKernelPolicy, reserved) == 49);

    assert!(size_of::<LmnkKernelStepParams>() == 288);
    assert!(align_of::<LmnkKernelStepParams>() == 4);
    assert!(offset_of!(LmnkKernelStepParams, scope) == 4);
    assert!(offset_of!(LmnkKernelStepParams, observations) == 12);
    assert!(offset_of!(LmnkKernelStepParams, load_sample_q15) == 268);
    assert!(offset_of!(LmnkKernelStepParams, lane_scores_q7) == 272);
    assert!(offset_of!(LmnkKernelStepParams, reserved_tail) == 280);

    assert!(size_of::<LmnkKernelStepDecision>() == 24);
    assert!(align_of::<LmnkKernelStepDecision>() == 4);
    assert!(offset_of!(LmnkKernelStepDecision, resolved_port_mask) == 4);
    assert!(offset_of!(LmnkKernelStepDecision, candidate_mask) == 10);
    assert!(offset_of!(LmnkKernelStepDecision, primary_lane) == 12);
    assert!(offset_of!(LmnkKernelStepDecision, active_lane_mask) == 13);
    assert!(offset_of!(LmnkKernelStepDecision, decision_flags) == 14);
    assert!(offset_of!(LmnkKernelStepDecision, action_clearance_count) == 19);
    assert!(offset_of!(LmnkKernelStepDecision, commit_clearance_count) == 20);
    assert!(offset_of!(LmnkKernelStepDecision, reserved) == 21);

    assert!(size_of::<LmnkTraceBank>() == 256);
    assert!(align_of::<LmnkTraceBank>() == 4);

    assert!(size_of::<LmnkTraceBankStepParams>() == 32);
    assert!(align_of::<LmnkTraceBankStepParams>() == 4);
    assert!(offset_of!(LmnkTraceBankStepParams, policy_tag) == 20);
    assert!(offset_of!(LmnkTraceBankStepParams, forbid_tags) == 27);
    assert!(offset_of!(LmnkTraceBankStepParams, forbid_restrict) == 28);
    assert!(offset_of!(LmnkTraceBankStepParams, reserved) == 29);

    assert!(size_of::<LmnkTraceBankStepResult>() == 24);
    assert!(align_of::<LmnkTraceBankStepResult>() == 4);
    assert!(offset_of!(LmnkTraceBankStepResult, slot_index) == 8);
    assert!(offset_of!(LmnkTraceBankStepResult, found) == 16);
    assert!(offset_of!(LmnkTraceBankStepResult, reserved) == 21);

    assert!(size_of::<LmnkBoundBank>() == 132);
    assert!(align_of::<LmnkBoundBank>() == 2);
    assert!(offset_of!(LmnkBoundBank, specs) == 4);
    assert!(offset_of!(LmnkBoundBank, bounds) == 68);

    assert!(size_of::<LmnkBoundBankObserveParams>() == 96);
    assert!(align_of::<LmnkBoundBankObserveParams>() == 4);
    assert!(offset_of!(LmnkBoundBankObserveParams, specs) == 12);
    assert!(offset_of!(LmnkBoundBankObserveParams, samples_q15) == 76);
    assert!(offset_of!(LmnkBoundBankObserveParams, fault_mask) == 92);

    assert!(size_of::<LmnkContainerWriteParams>() == 24);
    assert!(align_of::<LmnkContainerWriteParams>() == 8);
    assert!(offset_of!(LmnkContainerWriteParams, profile_kind) == 12);
    assert!(offset_of!(LmnkContainerWriteParams, format_minor) == 14);
    assert!(offset_of!(LmnkContainerWriteParams, timestamp_epoch_sec) == 16);

    assert!(size_of::<LmnkContainerVerifyReport>() == 64);
    assert!(align_of::<LmnkContainerVerifyReport>() == 8);
    assert!(offset_of!(LmnkContainerVerifyReport, signature) == 4);
    assert!(offset_of!(LmnkContainerVerifyReport, profile_kind) == 20);
    assert!(offset_of!(LmnkContainerVerifyReport, format_minor) == 22);
    assert!(offset_of!(LmnkContainerVerifyReport, total_size) == 24);
    assert!(offset_of!(LmnkContainerVerifyReport, header_crc32) == 40);
    assert!(offset_of!(LmnkContainerVerifyReport, section_table_crc32) == 44);
    assert!(offset_of!(LmnkContainerVerifyReport, section_count) == 48);
    assert!(offset_of!(LmnkContainerVerifyReport, header_reserved) == 50);
    assert!(offset_of!(LmnkContainerVerifyReport, is_local) == 52);
    assert!(offset_of!(LmnkContainerVerifyReport, reserved) == 54);

    // Pointer-carrying transient descriptors: exact zero-padding and alignment across pointer widths.
    assert!(size_of::<LmnkSectionInput>() == size_of::<*const u8>() + size_of::<usize>() + 8);
    assert!(align_of::<LmnkSectionInput>() == align_of::<*const u8>());
    assert!(offset_of!(LmnkSectionInput, payload_len) == size_of::<*const u8>());
    assert!(offset_of!(LmnkSectionInput, kind) == size_of::<*const u8>() + size_of::<usize>());

    assert!(
        size_of::<LmnkContainerSectionView>() == 16 + size_of::<*const u8>() + size_of::<usize>()
    );
    assert!(align_of::<LmnkContainerSectionView>() == align_of::<*const u8>());
    assert!(offset_of!(LmnkContainerSectionView, payload_crc32) == 12);
    assert!(offset_of!(LmnkContainerSectionView, payload_ptr) == 16);
    assert!(offset_of!(LmnkContainerSectionView, payload_len) == 16 + size_of::<*const u8>());

    // Strict width-4 Shadow selector PODs (natural align(4), zero implicit padding).
    assert!(size_of::<LmnkShadowBranch>() == 16);
    assert!(align_of::<LmnkShadowBranch>() == 4);
    assert!(offset_of!(LmnkShadowBranch, lacuna) == 0);
    assert!(offset_of!(LmnkShadowBranch, flags) == 1);
    assert!(offset_of!(LmnkShadowBranch, reserved) == 2);
    assert!(offset_of!(LmnkShadowBranch, cost) == 4);
    assert!(offset_of!(LmnkShadowBranch, branch_tag) == 8);
    assert!(offset_of!(LmnkShadowBranch, reserved_tail) == 12);

    assert!(size_of::<LmnkShadowSelectParams>() == 80);
    assert!(align_of::<LmnkShadowSelectParams>() == 4);
    assert!(offset_of!(LmnkShadowSelectParams, struct_size) == 0);
    assert!(offset_of!(LmnkShadowSelectParams, zone_mode) == 4);
    assert!(offset_of!(LmnkShadowSelectParams, active_mask) == 5);
    assert!(offset_of!(LmnkShadowSelectParams, required_mask) == 6);
    assert!(offset_of!(LmnkShadowSelectParams, flags) == 7);
    assert!(offset_of!(LmnkShadowSelectParams, branches) == 8);
    assert!(offset_of!(LmnkShadowSelectParams, reserved) == 72);

    assert!(size_of::<LmnkShadowVerdict>() == 24);
    assert!(align_of::<LmnkShadowVerdict>() == 4);
    assert!(offset_of!(LmnkShadowVerdict, struct_size) == 0);
    assert!(offset_of!(LmnkShadowVerdict, status) == 4);
    assert!(offset_of!(LmnkShadowVerdict, outcome_lacuna) == 5);
    assert!(offset_of!(LmnkShadowVerdict, selected_slot) == 6);
    assert!(offset_of!(LmnkShadowVerdict, why_rejected_mask) == 7);
    assert!(offset_of!(LmnkShadowVerdict, selected_cost) == 8);
    assert!(offset_of!(LmnkShadowVerdict, selected_branch_tag) == 12);
    assert!(offset_of!(LmnkShadowVerdict, reserved) == 16);
};
