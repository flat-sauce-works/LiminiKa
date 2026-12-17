// name: substrate/interpretation/ffi/src/types.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Canonical `0x0000_0900` C-ABI constants, status codes, and zero-padding `#[repr(C)]` POD
//! structures shared 1:1 with `ffi/include/liminika/lmnk_types.h`.
//!
//! Every C-facing struct in this module uses fixed-width integer primitives only (zero Rust enums,
//! zero `bool`, zero `NonZero`, zero `void*`/`c_void`, zero implicit compiler padding), allowing
//! arbitrary caller byte patterns to be inspected safely and validated fail-closed.

use core::mem::{align_of, offset_of, size_of};

use liminika_core::{BoundSummary, PendingSlot, TraceSlot};
use liminika_kernel::{
    ChannelFaceRaw, ChannelMaskSpec, ContactLens, EnergyTrace, JunctionMatchInfo, JunctionPolicy,
    KernelState, LaneSpec, MAX_LANES, PhysicalBoundSpec, PortSpec, ResourceBound, SpaceTopology,
};
use liminika_liminal::{
    ABI_COMPAT_MASK, ABI_VERSION_HEX, ABI_VERSION_MAJOR, ABI_VERSION_MINOR, ABI_VERSION_PATCH,
    ATOMIC_FRAME_BYTES, ATOMIC_OBSERVATION_BYTES, BOUND_BANK_MAX_AXES, BoundaryPulse, MAX_PORTS,
    PENDING_MAP_CAPACITY, PolicyClause, PortObservation, ScopeFrame, TRACE_BANK_CAPACITY,
    TagClause,
};

// ===================================================================
// 1. ABI Version & Capability Constants
// ===================================================================

/// Major version of the LiminiKa `0x0000_0900` C-ABI.
pub const LMNK_ABI_VERSION_MAJOR: u32 = ABI_VERSION_MAJOR;

/// Minor version of the LiminiKa `0x0000_0900` C-ABI.
pub const LMNK_ABI_VERSION_MINOR: u32 = ABI_VERSION_MINOR;

/// Patch version of the LiminiKa `0x0000_0900` C-ABI.
pub const LMNK_ABI_VERSION_PATCH: u32 = ABI_VERSION_PATCH;

/// Packed hexadecimal ABI version (`0x0000_0900`).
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

/// Capability bit `6`: container codec supports `LMNK` Container v3 (`0x0000_0900`) with full
/// header, section-table, and payload CRC32 verification.
pub const LMNK_CAP_CONTAINER_V3_CRC32: u64 = 1 << 6;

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

/// Container or payload format version did not match `0x0000_0900`.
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

/// Leading `struct_size` member did not match the expected byte size for this ABI version.
pub const LMNK_ERR_STRUCT_SIZE: LmnkStatus = -110;

// ===================================================================
// 3. State-Bank Capacities & Operation Discriminants
// ===================================================================

/// Fixed slot capacity of [`LmnkTraceBank`] (`16` slots = `256` bytes).
pub const LMNK_TRACE_BANK_CAPACITY: usize = TRACE_BANK_CAPACITY;

/// Fixed maximum axis capacity of [`LmnkBoundBank`] (`8` physical axes).
pub const LMNK_BOUND_BANK_MAX_AXES: usize = BOUND_BANK_MAX_AXES;

/// Fixed slot capacity of [`LmnkPendingMap`] (`16` entries = `512` bytes).
pub const LMNK_PENDING_MAP_CAPACITY: usize = PENDING_MAP_CAPACITY;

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

/// `lmnk_pending_map_step` operation `0`: zero-initialize all 16 pending slots.
pub const LMNK_PENDING_OP_INIT: u32 = 0;

/// `lmnk_pending_map_step` operation `1`: retain a validated `Predicted` descriptor.
pub const LMNK_PENDING_OP_RETAIN: u32 = 1;

/// `lmnk_pending_map_step` operation `2`: probe retained hypotheses with an `Actual` descriptor.
pub const LMNK_PENDING_OP_PROBE: u32 = 2;

/// `lmnk_pending_map_step` operation `3`: decay all retained hypotheses and reclaim zero-energy ones.
pub const LMNK_PENDING_OP_DECAY: u32 = 3;

/// Decision flag bit `0`: single pipeline exited via nominal stationary early return (`0x01`).
pub const LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN: u8 = 1 << 0;

/// Decision flag bit `1`: 3-Way Turn-Taint TCAM vetoed the turn's observed tag union (`0x02`).
pub const LMNK_DECISION_FLAG_TURN_TAINT_VETOED: u8 = 1 << 1;

/// Decision flag bit `2`: winning single lane carried `LANE_FLAG_BYPASS_OK` (`0x04`).
pub const LMNK_DECISION_FLAG_BYPASS_OK: u8 = 1 << 2;

// ===================================================================
// 4. Versioned Handshake, Kernel, State-Bank & Container PODs
// ===================================================================

/// Versioned 64-byte (`align(8)`) ABI handshake and layout summary populated by `lmnk_abi_info`.
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkAbiInfo {
    /// Caller must initialize to `sizeof(lmnk_abi_info_t)` (`64`).
    pub struct_size: u32,
    /// Packed hexadecimal ABI version (`0x0000_0900`).
    pub abi_version_hex: u32,
    /// Bitwise OR of `LMNK_CAP_*` compile-time and architectural capability flags.
    pub capability_flags: u64,
    /// Binary container format signature (`0x4B4E_4D4C`, ASCII `"LMNK"` little-endian).
    pub container_signature: u32,
    /// Binary container format version (`0x0000_0900`).
    pub container_version_hex: u32,
    /// Exact byte size of `PortObservation` (`16`).
    pub size_port_observation: u32,
    /// Exact byte size of `BoundaryPulse` (`64`).
    pub size_boundary_pulse: u32,
    /// Exact byte size of `SpaceTopology` (`216`).
    pub size_space_topology: u32,
    /// Exact byte size of `KernelState` (`20`).
    pub size_kernel_state: u32,
    /// Exact byte size of `LmnkTraceBank` (`256`).
    pub size_trace_bank: u32,
    /// Exact byte size of `LmnkBoundBank` (`132`).
    pub size_bound_bank: u32,
    /// Exact byte size of `LmnkPendingMap` (`512`).
    pub size_pending_map: u32,
    /// Exact byte size of `BoundSummary` (`8`).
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

/// Versioned 52-byte (`#[repr(C, align(4))]`) externally injected policy for `lmnk_kernel_step`.
#[repr(C, align(4))]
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

/// Versioned 288-byte (`#[repr(C, align(4))]`) per-turn input packet for `lmnk_kernel_step`.
#[repr(C, align(4))]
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

/// Optional versioned 24-byte (`#[repr(C, align(4))]`) detailed decision report emitted alongside
/// the 64-byte `BoundaryPulse` by `lmnk_kernel_step`.
#[repr(C, align(4))]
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

/// Fixed-capacity 256-byte (`#[repr(C, align(4))]`) in-place `TraceBank<16>` state POD.
#[repr(C, align(4))]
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

/// Versioned 32-byte (`#[repr(C, align(4))]`) operation descriptor for `lmnk_trace_bank_step`.
#[repr(C, align(4))]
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

/// Versioned 24-byte (`#[repr(C, align(4))]`) result emitted by `lmnk_trace_bank_step`.
#[repr(C, align(4))]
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

/// Fixed-capacity 132-byte (`#[repr(C, align(4))]`) in-place multi-axis `BoundBank` state POD.
#[repr(C, align(4))]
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

/// Versioned 96-byte (`#[repr(C, align(4))]`) operation descriptor for `lmnk_bound_bank_observe`.
#[repr(C, align(4))]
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

/// Fixed-capacity 32-byte (`#[repr(C, align(4))]`) C-safe slot inside [`LmnkPendingMap`],
/// sharing the exact `Lv.2` [`PendingSlot`] wire layout for zero-copy in-place execution.
pub type LmnkPendingSlot = PendingSlot;

/// Fixed-capacity 512-byte (`#[repr(C, align(4))]`) in-place `PendingMap<16>` state POD.
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkPendingMap {
    /// Contiguous array of 16 pending hypothesis slots (`16 x 32 = 512` bytes).
    pub slots: [LmnkPendingSlot; LMNK_PENDING_MAP_CAPACITY],
}

impl Default for LmnkPendingMap {
    fn default() -> Self {
        Self {
            slots: [LmnkPendingSlot::default(); LMNK_PENDING_MAP_CAPACITY],
        }
    }
}

/// Versioned 52-byte (`#[repr(C, align(4))]`) operation descriptor for `lmnk_pending_map_step`.
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkPendingMapStepParams {
    /// Caller must initialize to `sizeof(lmnk_pending_map_step_params_t)` (`52`).
    pub struct_size: u32,
    /// Operation tag (`LMNK_PENDING_OP_*`: `0=INIT`, `1=RETAIN`, `2=PROBE`, `3=DECAY`).
    pub op: u32,
    /// Logical epoch identifier (consumed on `RETAIN`).
    pub epoch_id: u32,
    /// Input [`ChannelFaceRaw`] descriptor (`Predicted` on `RETAIN`, `Actual` on `PROBE`).
    pub face: ChannelFaceRaw,
    /// Pairwise junction TCAM policy (consumed on `PROBE`).
    pub junction_policy: JunctionPolicy,
    /// Integer decay shift (`1..=7`, consumed on `DECAY`).
    pub decay_shift: u8,
    /// Explicit zero-initialized reserved bytes (must be zero).
    pub reserved: [u8; 3],
}

/// Versioned 40-byte (`#[repr(C, align(4))]`) result emitted by `lmnk_pending_map_step`.
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkPendingMapStepResult {
    /// Caller must initialize to `sizeof(lmnk_pending_map_step_result_t)` (`40`).
    pub struct_size: u32,
    /// Provisional match metadata populated when `PROBE` matches (`zeroed` otherwise).
    pub match_info: JunctionMatchInfo,
    /// Logical epoch when the matched hypothesis was originally retained.
    pub created_epoch: u32,
    /// Number of currently occupied pending slots after this operation.
    pub active_count: u16,
    /// Number of decayed hypotheses reclaimed during `DECAY`.
    pub reclaimed_count: u16,
    /// `1` if `PROBE` produced a provisional match, else `0`.
    pub found: u8,
    /// `1` if `RETAIN` stored the hypothesis, else `0`.
    pub retained: u8,
    /// Remaining hypothesis energy in Q0.7 at the moment of match (`0` if no match).
    pub remaining_energy_q7: u8,
    /// Explicit zero-initialized alignment byte.
    pub reserved: u8,
    /// Explicit zero-initialized forward-extension words (`8` bytes at 8-byte-aligned offset `32`).
    pub reserved_tail: [u32; 2],
}

/// Transient typed section descriptor passed to `lmnk_container_write` (`0 void*`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LmnkSectionInput {
    /// Non-NULL pointer to `payload_len` payload bytes.
    pub payload: *const u8,
    /// Non-zero payload byte length.
    pub payload_len: usize,
    /// Section kind identifier obeying `0x0000_0900` namespace rules.
    pub kind: u16,
    /// Per-section auxiliary flags.
    pub flags: u16,
    /// Explicit zero-initialized reserved word (must be zero).
    pub reserved: u32,
}

/// Versioned 24-byte (`#[repr(C, align(8))]`) header parameters for `lmnk_container_write`.
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkContainerWriteParams {
    /// Caller must initialize to `sizeof(lmnk_container_write_params_t)` (`24`).
    pub struct_size: u32,
    /// Bitwise OR of `CONTAINER_FLAG_*` flags.
    pub container_flags: u32,
    /// Bound topology integrity CRC32 (`0` if unbound).
    pub topology_crc32: u32,
    /// Explicit zero-initialized reserved word (must be zero).
    pub reserved: u32,
    /// Logical or wall-clock epoch timestamp in seconds.
    pub timestamp_epoch_sec: u64,
}

/// Versioned 64-byte (`#[repr(C, align(8))]`) verification summary emitted by
/// `lmnk_container_verify`.
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkContainerVerifyReport {
    /// Caller must initialize to `sizeof(lmnk_container_verify_report_t)` (`64`).
    pub struct_size: u32,
    /// Validated container format signature (`0x4B4E_4D4C`).
    pub signature: u32,
    /// Validated container format version (`0x0000_0900`).
    pub version: u32,
    /// Bound topology integrity CRC32 (`0` if unbound).
    pub topology_crc32: u32,
    /// Validated `CONTAINER_FLAG_*` bitmask.
    pub container_flags: u32,
    /// Byte offset of section directory (`64`).
    pub section_table_offset: u32,
    /// Exact validated container byte length.
    pub total_size: u64,
    /// Header timestamp in epoch seconds.
    pub timestamp_epoch_sec: u64,
    /// Validated header IEEE 802.3 CRC32.
    pub header_crc32: u32,
    /// Validated section-table IEEE 802.3 CRC32 (`0` when `section_count == 0`).
    pub section_table_crc32: u32,
    /// Number of validated sections (`0..=32`).
    pub section_count: u16,
    /// Fixed header byte size (`64`).
    pub header_size: u16,
    /// `1` if `CONTAINER_FLAG_LOCAL` is set, else `0`.
    pub is_local: u8,
    /// `1` if `CONTAINER_FLAG_PORTABLE_PACKAGE` is set, else `0`.
    pub is_portable: u8,
    /// Explicit zero-initialized reserved tail bytes.
    pub reserved: [u8; 10],
}

/// Versioned zero-copy section view emitted by `lmnk_container_find_section` (`0 void*`).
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

// ===================================================================
// 5. Compile-Time Layout, Alignment & Zero-Padding Proofs (`const _`)
// ===================================================================

const _: () = {
    // Re-exported Lv.0..Lv.2 wire structs (all 19 size + align assertions).
    assert!(size_of::<PolicyClause>() == 4);
    assert!(align_of::<PolicyClause>() == 2);
    assert!(size_of::<TagClause>() == 2);
    assert!(align_of::<TagClause>() == 1);
    assert!(size_of::<ScopeFrame>() == 8);
    assert!(align_of::<ScopeFrame>() == 2);
    assert!(size_of::<PortObservation>() == ATOMIC_OBSERVATION_BYTES);
    assert!(align_of::<PortObservation>() == 4);
    assert!(size_of::<BoundaryPulse>() == ATOMIC_FRAME_BYTES);
    assert!(align_of::<BoundaryPulse>() == ATOMIC_FRAME_BYTES);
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
    assert!(size_of::<ChannelMaskSpec>() == 8);
    assert!(align_of::<ChannelMaskSpec>() == 2);
    assert!(size_of::<ChannelFaceRaw>() == 20);
    assert!(align_of::<ChannelFaceRaw>() == 4);
    assert!(size_of::<JunctionMatchInfo>() == 16);
    assert!(align_of::<JunctionMatchInfo>() == 4);
    assert!(size_of::<TraceSlot>() == 16);
    assert!(align_of::<TraceSlot>() == 4);
    assert!(size_of::<BoundSummary>() == 8);
    assert!(align_of::<BoundSummary>() == 1);

    // FFI versioned parameter, state, and report structs.
    assert!(size_of::<LmnkAbiInfo>() == 64);
    assert!(align_of::<LmnkAbiInfo>() == 8);
    assert!(offset_of!(LmnkAbiInfo, capability_flags) == 8);
    assert!(offset_of!(LmnkAbiInfo, container_signature) == 16);
    assert!(offset_of!(LmnkAbiInfo, size_port_observation) == 24);
    assert!(offset_of!(LmnkAbiInfo, size_trace_bank) == 40);
    assert!(offset_of!(LmnkAbiInfo, size_bound_bank) == 44);
    assert!(offset_of!(LmnkAbiInfo, size_pending_map) == 48);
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
    assert!(align_of::<LmnkBoundBank>() == 4);
    assert!(offset_of!(LmnkBoundBank, specs) == 4);
    assert!(offset_of!(LmnkBoundBank, bounds) == 68);

    assert!(size_of::<LmnkBoundBankObserveParams>() == 96);
    assert!(align_of::<LmnkBoundBankObserveParams>() == 4);
    assert!(offset_of!(LmnkBoundBankObserveParams, specs) == 12);
    assert!(offset_of!(LmnkBoundBankObserveParams, samples_q15) == 76);
    assert!(offset_of!(LmnkBoundBankObserveParams, fault_mask) == 92);

    assert!(size_of::<LmnkPendingSlot>() == 32);
    assert!(align_of::<LmnkPendingSlot>() == 4);
    assert!(offset_of!(LmnkPendingSlot, trace) == 20);
    assert!(offset_of!(LmnkPendingSlot, created_epoch) == 24);
    assert!(offset_of!(LmnkPendingSlot, occupied) == 28);

    assert!(size_of::<LmnkPendingMap>() == 512);
    assert!(align_of::<LmnkPendingMap>() == 4);

    assert!(size_of::<LmnkPendingMapStepParams>() == 52);
    assert!(align_of::<LmnkPendingMapStepParams>() == 4);
    assert!(offset_of!(LmnkPendingMapStepParams, face) == 12);
    assert!(offset_of!(LmnkPendingMapStepParams, junction_policy) == 32);
    assert!(offset_of!(LmnkPendingMapStepParams, decay_shift) == 48);

    assert!(size_of::<LmnkPendingMapStepResult>() == 40);
    assert!(align_of::<LmnkPendingMapStepResult>() == 4);
    assert!(offset_of!(LmnkPendingMapStepResult, match_info) == 4);
    assert!(offset_of!(LmnkPendingMapStepResult, created_epoch) == 20);
    assert!(offset_of!(LmnkPendingMapStepResult, found) == 28);
    assert!(offset_of!(LmnkPendingMapStepResult, reserved) == 31);
    assert!(offset_of!(LmnkPendingMapStepResult, reserved_tail) == 32);

    assert!(size_of::<LmnkContainerWriteParams>() == 24);
    assert!(align_of::<LmnkContainerWriteParams>() == 8);
    assert!(offset_of!(LmnkContainerWriteParams, timestamp_epoch_sec) == 16);

    assert!(size_of::<LmnkContainerVerifyReport>() == 64);
    assert!(align_of::<LmnkContainerVerifyReport>() == 8);
    assert!(offset_of!(LmnkContainerVerifyReport, signature) == 4);
    assert!(offset_of!(LmnkContainerVerifyReport, total_size) == 24);
    assert!(offset_of!(LmnkContainerVerifyReport, header_crc32) == 40);
    assert!(offset_of!(LmnkContainerVerifyReport, section_table_crc32) == 44);
    assert!(offset_of!(LmnkContainerVerifyReport, section_count) == 48);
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
};
