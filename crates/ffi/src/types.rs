// name: crates/ffi/src/types.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Canonical `0x0000_0800` C-ABI constants, status codes, and zero-padding `#[repr(C)]` POD
//! structures shared 1:1 with `ffi/include/liminika/lmnk_types.h`.
//!
//! Every C-facing struct in this module uses fixed-width integer primitives only (zero Rust enums,
//! zero `bool`, zero `NonZero`, zero `void*`/`c_void`, zero implicit compiler padding), allowing
//! arbitrary caller byte patterns to be inspected safely and validated fail-closed.

use core::mem::{align_of, offset_of, size_of};

use liminika_core::{BoundSummary, ComposedVector64, ContainerHeader, SectionEntry, TraceSlot};
use liminika_kernel::{
    ContactLens, CutFaceRaw, CutShape, EnergyTrace, KernelState, LaneSpec, MAX_LANES,
    PhysicalBoundSpec, PortSpec, ResourceBound, SeamMatchInfo, SeamPolicy, SpaceTopology,
};
use liminika_liminal::{
    ABI_COMPAT_MASK, ABI_VERSION_HEX, ABI_VERSION_MAJOR, ABI_VERSION_MINOR, ABI_VERSION_PATCH,
    ATOMIC_FRAME_BYTES, ATOMIC_OBSERVATION_BYTES, BOUND_BANK_MAX_AXES, BoundaryPulse,
    HORIZON_MAP_CAPACITY, MAX_PORTS, PolicyClause, PortObservation, ScopeFrame,
    TRACE_BANK_CAPACITY, TagClause,
};

// ===================================================================
// 1. ABI Version & Capability Constants
// ===================================================================

/// Major version of the LiminiKa `0x0000_0800` C-ABI.
pub const LMNK_ABI_VERSION_MAJOR: u32 = ABI_VERSION_MAJOR;

/// Minor version of the LiminiKa `0x0000_0800` C-ABI.
pub const LMNK_ABI_VERSION_MINOR: u32 = ABI_VERSION_MINOR;

/// Patch version of the LiminiKa `0x0000_0800` C-ABI.
pub const LMNK_ABI_VERSION_PATCH: u32 = ABI_VERSION_PATCH;

/// Packed hexadecimal ABI version (`0x0000_0800`).
pub const LMNK_ABI_VERSION_HEX: u32 = ABI_VERSION_HEX;

/// Compatibility mask matching major and minor ABI version bytes (`0xFFFF_FF00`).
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

/// Capability bit `6`: container codec supports `LMNK` `0x0000_0700` including BLAKE3 `0xFF03`.
pub const LMNK_CAP_CONTAINER_V07_BLAKE3: u64 = 1 << 6;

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

/// Container or payload format version did not match `0x0000_0700`.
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

/// Operation was blocked by egress confinement rules.
pub const LMNK_ERR_EGRESS_BLOCKED: LmnkStatus = -101;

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

/// Fixed slot capacity of [`LmnkHorizonMap`] (`16` entries = `512` bytes).
pub const LMNK_HORIZON_MAP_CAPACITY: usize = HORIZON_MAP_CAPACITY;

/// `lmnk_trace_bank_step` operation `0`: zero-initialize all 16 trace slots.
pub const LMNK_TRACE_OP_INIT: u32 = 0;

/// `lmnk_trace_bank_step` operation `1`: deposit energy into a matching or available slot.
pub const LMNK_TRACE_OP_DEPOSIT: u32 = 1;

/// `lmnk_trace_bank_step` operation `2`: recall and consume the best matching trace slot.
pub const LMNK_TRACE_OP_RECALL: u32 = 2;

/// `lmnk_trace_bank_step` operation `3`: evaporate all occupied slots and reclaim settled ones.
pub const LMNK_TRACE_OP_EVAPORATE: u32 = 3;

/// `lmnk_bound_bank_observe` operation `0`: initialize `axis_count` specs and initial baselines.
pub const LMNK_BOUND_OP_INIT: u32 = 0;

/// `lmnk_bound_bank_observe` operation `1`: observe one turn of live samples and fault bits.
pub const LMNK_BOUND_OP_OBSERVE: u32 = 1;

/// `lmnk_horizon_map_step` operation `0`: zero-initialize all 16 horizon slots.
pub const LMNK_HORIZON_OP_INIT: u32 = 0;

/// `lmnk_horizon_map_step` operation `1`: retain a validated `Predicted` descriptor.
pub const LMNK_HORIZON_OP_RETAIN: u32 = 1;

/// `lmnk_horizon_map_step` operation `2`: probe retained hypotheses with an `Actual` descriptor.
pub const LMNK_HORIZON_OP_PROBE: u32 = 2;

/// `lmnk_horizon_map_step` operation `3`: decay all retained hypotheses and reap zero-energy ones.
pub const LMNK_HORIZON_OP_DECAY: u32 = 3;

/// Decision flag bit `0`: single pipeline exited via calm stationary early return (`0x01`).
pub const LMNK_DECISION_FLAG_EARLY_CALM_RETURN: u8 = 1 << 0;

/// Decision flag bit `1`: 3-Way Turn-Taint TCAM vetoed the turn's observed tag union (`0x02`).
pub const LMNK_DECISION_FLAG_TURN_TAINT_VETOED: u8 = 1 << 1;

/// Decision flag bit `2`: individually legal lane was rejected by union safety checks (`0x04`).
pub const LMNK_DECISION_FLAG_UNION_VETOED: u8 = 1 << 2;

/// Decision flag bit `3`: winning single lane carried `LANE_FLAG_BYPASS_OK` (`0x08`).
pub const LMNK_DECISION_FLAG_BYPASS_OK: u8 = 1 << 3;

// ===================================================================
// 4. Versioned Handshake, Kernel, Composer, State-Bank & Container PODs
// ===================================================================

/// Versioned 64-byte (`align(8)`) ABI handshake and layout summary populated by `lmnk_abi_info`.
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkAbiInfo {
    /// Caller must initialize to `sizeof(lmnk_abi_info_t)` (`64`).
    pub struct_size: u32,
    /// Packed hexadecimal ABI version (`0x0000_0800`).
    pub abi_version_hex: u32,
    /// Bitwise OR of `LMNK_CAP_*` compile-time and architectural capability flags.
    pub capability_flags: u64,
    /// Binary container format signature (`0x4B4E_4D4C`, ASCII `"LMNK"` little-endian).
    pub container_magic: u32,
    /// Binary container format version (`0x0000_0700`).
    pub container_version_hex: u32,
    /// Exact byte size of `PortObservation` (`16`).
    pub size_port_observation: u32,
    /// Exact byte size of `BoundaryPulse` (`64`).
    pub size_boundary_pulse: u32,
    /// Exact byte size of `SpaceTopology` (`216`).
    pub size_space_topology: u32,
    /// Exact byte size of `KernelState` (`20`).
    pub size_kernel_state: u32,
    /// Exact byte size of `ComposedVector64` (`192`).
    pub size_composed_vector64: u32,
    /// Exact byte size of `LmnkTraceBank` (`256`).
    pub size_trace_bank: u32,
    /// Exact byte size of `LmnkBoundBank` (`132`).
    pub size_bound_bank: u32,
    /// Exact byte size of `LmnkHorizonMap` (`512`).
    pub size_horizon_map: u32,
    /// Zero-initialized forward-extension words (`8` bytes).
    pub reserved: [u32; 2],
}

/// Raw integer-only 4-byte (`#[repr(C)]`) C-ABI mirror of `ResonancePolicy` (avoids invalid Rust
/// enum discriminants when reading untrusted C memory).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkResonancePolicy {
    /// Operating mode code (`0 = Strict`, `1 = Echo`).
    pub mode: u8,
    /// Integer evaporation shift (`1..=7`).
    pub decay_shift: u8,
    /// Minimum Q0.7 energy consumed on each echo emission (`1..=127`).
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
    pub resonance: LmnkResonancePolicy,
    /// Parameter-free channel contact lens (`16` bytes).
    pub contact_lens: ContactLens,
    /// Pairwise seam TCAM policy (`16` bytes).
    pub seam_policy: SeamPolicy,
    /// Chain-cadence discrete step budget minted fresh per turn.
    pub step_budget_limit: u8,
    /// Upper cap on simultaneous ensemble width (`1..=4`).
    pub max_k: u8,
    /// Explicit zero-initialized reserved bytes (must be zero).
    pub reserved: [u8; 2],
}

/// Versioned 280-byte (`#[repr(C, align(4))]`) per-turn input packet for `lmnk_kernel_step`.
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkKernelStepParams {
    /// Caller must initialize to `sizeof(lmnk_kernel_step_params_t)` (`280`).
    pub struct_size: u32,
    /// Directed focal / read / write port scope (`8` bytes).
    pub scope: ScopeFrame,
    /// Per-port 16-byte observations (`16 x 16 = 256` bytes).
    pub observations: [PortObservation; MAX_PORTS],
    /// Live hardware or domain load sample in Q0.15 (`0..=32768`).
    pub load_sample_q15: u16,
    /// External fault sentinel (`0` = normal, `1` = fault; values `> 1` rejected fail-closed).
    pub external_fault: u8,
    /// Explicit zero-initialized reserved byte (must be zero).
    pub reserved: u8,
    /// Optional dynamic per-lane scores in Q0.7 (`0..=127`).
    pub lane_scores_q7: [u8; MAX_LANES],
}

/// Optional versioned 32-byte (`#[repr(C, align(4))]`) detailed decision report emitted alongside
/// the 64-byte `BoundaryPulse` by `lmnk_kernel_step`.
#[repr(C, align(4))]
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
    /// Candidate union wiring mask before veto drops (offset `10`).
    pub candidate_mask: u16,
    /// Exact integer Q0.7 lane weights (sum == `128` whenever `ensemble_k >= 1`, offset `12`).
    pub lane_weights_q7: [u8; MAX_LANES],
    /// Primary winning lane (`0..8`, or `0xFF` when none, offset `20`).
    pub primary_lane: u8,
    /// 8-bit bitmask of adopted lanes (offset `21`).
    pub active_lane_mask: u8,
    /// Number of adopted lanes (`0..=4`, offset `22`).
    pub ensemble_k: u8,
    /// Requested target `K` prior to union safety packing (`1..=4`, offset `23`).
    pub target_k: u8,
    /// Bitwise OR of `LMNK_DECISION_FLAG_*` booleans (bits `0..=3`; bits `4..=7` reserved, offset `24`).
    pub decision_flags: u8,
    /// Consumptive residual energy emitted this turn (`0` in `Strict` mode, offset `25`).
    pub emitted_residual_q7: u8,
    /// Remaining chain step budget units at turn end (offset `26`).
    pub budget_remaining: u8,
    /// Total seam links resolved during this turn (offset `27`).
    pub seam_link_count: u8,
    /// Count of candidate seam pairs vetoed by `SeamPolicy` (offset `28`).
    pub seam_vetoed_pairs: u8,
    /// Count of verified seam links that granted `Action` clearance (offset `29`).
    pub action_clearance_count: u8,
    /// Count of verified seam links that granted `Commit` clearance (offset `30`).
    pub commit_clearance_count: u8,
    /// Explicit zero-initialized reserved byte (offset `31`).
    pub reserved: u8,
}

/// Versioned 32-byte (`#[repr(C, align(4))]`) descriptor for `lmnk_compose_signed_slots_16x64`.
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkComposeSlotsParams {
    /// Caller must initialize to `sizeof(lmnk_compose_slots_params_t)` (`32`).
    pub struct_size: u32,
    /// Per-slot unsigned weight magnitudes (`0..=255`).
    pub weights_q7: [u8; MAX_PORTS],
    /// Bitmask of source slots contributing to the baseline denominator `W_source`.
    pub source_mask: u16,
    /// Bitmask of positively weighted slots (`+w`).
    pub pull_mask: u16,
    /// Bitmask of negatively weighted slots (`-w`; overlaps with `pull_mask` cancel to `0`).
    pub reject_mask: u16,
    /// Number of valid populated slots (`0..=16`).
    pub slot_count: u8,
    /// Global Q0.7 contraction scale (`0..=128`; values `> 128` rejected fail-closed).
    pub global_scale_q7: u8,
    /// Explicit zero-initialized reserved bytes (must be zero).
    pub reserved: [u8; 4],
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
    /// Operation tag (`LMNK_TRACE_OP_*`: `0=INIT`, `1=DEPOSIT`, `2=RECALL`, `3=EVAPORATE`).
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
    /// Integer decay right-shift (`1..=7`) for `EVAPORATE`.
    pub decay_shift: u8,
    /// Explicit zero-initialized reserved bytes (must be zero).
    pub reserved: [u8; 5],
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
    /// Number of settled unpinned slots reclaimed during `EVAPORATE`.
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

/// Fixed-capacity 32-byte (`#[repr(C, align(4))]`) C-safe slot inside [`LmnkHorizonMap`].
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkHorizonSlot {
    /// Retained `Predicted` [`CutFaceRaw`] descriptor (`20` bytes, `align(4)`).
    pub face: CutFaceRaw,
    /// Turn-cadence consumptive energy decay tracker (`4` bytes).
    pub trace: EnergyTrace,
    /// Logical epoch when this hypothesis entered the horizon (`4` bytes).
    pub born_epoch: u32,
    /// Occupancy indicator (`0` = empty, `1` = occupied; values `> 1` rejected fail-closed).
    pub occupied: u8,
    /// Explicit zero-initialized reserved bytes (must be zero).
    pub reserved: [u8; 3],
}

/// Fixed-capacity 512-byte (`#[repr(C, align(4))]`) in-place `HorizonMap<16>` state POD.
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkHorizonMap {
    /// Contiguous array of 16 horizon hypothesis slots (`16 x 32 = 512` bytes).
    pub slots: [LmnkHorizonSlot; LMNK_HORIZON_MAP_CAPACITY],
}

impl Default for LmnkHorizonMap {
    fn default() -> Self {
        Self {
            slots: [LmnkHorizonSlot::default(); LMNK_HORIZON_MAP_CAPACITY],
        }
    }
}

/// Versioned 52-byte (`#[repr(C, align(4))]`) operation descriptor for `lmnk_horizon_map_step`.
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmnkHorizonMapStepParams {
    /// Caller must initialize to `sizeof(lmnk_horizon_map_step_params_t)` (`52`).
    pub struct_size: u32,
    /// Operation tag (`LMNK_HORIZON_OP_*`: `0=INIT`, `1=RETAIN`, `2=PROBE`, `3=DECAY`).
    pub op: u32,
    /// Logical epoch identifier (consumed on `RETAIN`).
    pub epoch_id: u32,
    /// Input [`CutFaceRaw`] descriptor (`Predicted` on `RETAIN`, `Actual` on `PROBE`).
    pub face: CutFaceRaw,
    /// Pairwise seam TCAM policy (consumed on `PROBE`).
    pub seam_policy: SeamPolicy,
    /// Integer decay shift (`1..=7`, consumed on `DECAY`).
    pub decay_shift: u8,
    /// Explicit zero-initialized reserved bytes (must be zero).
    pub reserved: [u8; 3],
}

/// Versioned 32-byte (`#[repr(C, align(4))]`) result emitted by `lmnk_horizon_map_step`.
#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LmnkHorizonMapStepResult {
    /// Caller must initialize to `sizeof(lmnk_horizon_map_step_result_t)` (`32`).
    pub struct_size: u32,
    /// Bridged match metadata populated when `PROBE` matches (`zeroed` otherwise).
    pub match_info: SeamMatchInfo,
    /// Logical epoch when the matched hypothesis was originally retained.
    pub born_epoch: u32,
    /// Number of currently occupied horizon slots after this operation.
    pub active_count: u16,
    /// Number of decayed hypotheses reaped during `DECAY`.
    pub reaped_count: u16,
    /// `1` if `PROBE` produced a bridged match, else `0`.
    pub found: u8,
    /// `1` if `RETAIN` stored the hypothesis, else `0`.
    pub retained: u8,
    /// Remaining hypothesis energy in Q0.7 at the moment of match (`0` if no match).
    pub remaining_energy_q7: u8,
    /// Explicit zero-initialized reserved byte.
    pub reserved: u8,
}

/// Transient typed section descriptor passed to `lmnk_container_write` (`0 void*`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LmnkSectionInput {
    /// Non-NULL pointer to `payload_len` payload bytes.
    pub payload: *const u8,
    /// Non-zero payload byte length.
    pub payload_len: usize,
    /// Section kind identifier obeying `0x0000_0700` namespace rules.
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
    pub magic: u32,
    /// Validated container format version (`0x0000_0700`).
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
    /// Number of validated sections (`0..=32`).
    pub section_count: u16,
    /// Fixed header byte size (`64`).
    pub header_size: u16,
    /// `1` if `CONTAINER_FLAG_LOCAL` is set, else `0`.
    pub is_local: u8,
    /// `1` if `CONTAINER_FLAG_PORTABLE_PACKAGE` is set, else `0`.
    pub is_portable: u8,
    /// Explicit zero-initialized reserved tail bytes.
    pub reserved: [u8; 14],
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
    /// Payload byte length.
    pub length: u32,
    /// Validated IEEE 802.3 CRC32 of the section payload.
    pub payload_crc32: u32,
    /// Explicit zero-initialized alignment word.
    pub reserved: u32,
    /// Zero-copy pointer into the caller's input container buffer (`NULL` if not found).
    pub payload_ptr: *const u8,
    /// Exact payload byte length matching `length`.
    pub payload_len: usize,
}

// ===================================================================
// 5. Compile-Time Layout, Alignment & Zero-Padding Proofs (`const _`)
// ===================================================================

const _: () = {
    // Re-exported Lv.0..Lv.2 wire structs (all 23 size + align assertions).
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
    assert!(size_of::<SeamPolicy>() == 16);
    assert!(align_of::<SeamPolicy>() == 1);
    assert!(size_of::<CutShape>() == 8);
    assert!(align_of::<CutShape>() == 2);
    assert!(size_of::<CutFaceRaw>() == 20);
    assert!(align_of::<CutFaceRaw>() == 4);
    assert!(size_of::<SeamMatchInfo>() == 16);
    assert!(align_of::<SeamMatchInfo>() == 4);
    assert!(size_of::<ComposedVector64>() == 192);
    assert!(align_of::<ComposedVector64>() == 64);
    assert!(size_of::<TraceSlot>() == 16);
    assert!(align_of::<TraceSlot>() == 4);
    assert!(size_of::<BoundSummary>() == 8);
    assert!(align_of::<BoundSummary>() == 1);
    assert!(size_of::<ContainerHeader>() == 64);
    assert!(align_of::<ContainerHeader>() == 64);
    assert!(size_of::<SectionEntry>() == 16);
    assert!(align_of::<SectionEntry>() == 16);

    // FFI versioned parameter, state, and report structs.
    assert!(size_of::<LmnkAbiInfo>() == 64);
    assert!(align_of::<LmnkAbiInfo>() == 8);
    assert!(offset_of!(LmnkAbiInfo, capability_flags) == 8);
    assert!(offset_of!(LmnkAbiInfo, size_port_observation) == 24);
    assert!(offset_of!(LmnkAbiInfo, size_horizon_map) == 52);
    assert!(offset_of!(LmnkAbiInfo, reserved) == 56);

    assert!(size_of::<LmnkResonancePolicy>() == 4);
    assert!(align_of::<LmnkResonancePolicy>() == 1);

    assert!(size_of::<LmnkKernelPolicy>() == 52);
    assert!(align_of::<LmnkKernelPolicy>() == 4);
    assert!(offset_of!(LmnkKernelPolicy, bound_spec) == 4);
    assert!(offset_of!(LmnkKernelPolicy, resonance) == 12);
    assert!(offset_of!(LmnkKernelPolicy, contact_lens) == 16);
    assert!(offset_of!(LmnkKernelPolicy, seam_policy) == 32);
    assert!(offset_of!(LmnkKernelPolicy, step_budget_limit) == 48);
    assert!(offset_of!(LmnkKernelPolicy, reserved) == 50);

    assert!(size_of::<LmnkKernelStepParams>() == 280);
    assert!(align_of::<LmnkKernelStepParams>() == 4);
    assert!(offset_of!(LmnkKernelStepParams, scope) == 4);
    assert!(offset_of!(LmnkKernelStepParams, observations) == 12);
    assert!(offset_of!(LmnkKernelStepParams, load_sample_q15) == 268);
    assert!(offset_of!(LmnkKernelStepParams, lane_scores_q7) == 272);

    assert!(size_of::<LmnkKernelStepDecision>() == 32);
    assert!(align_of::<LmnkKernelStepDecision>() == 4);
    assert!(offset_of!(LmnkKernelStepDecision, resolved_port_mask) == 4);
    assert!(offset_of!(LmnkKernelStepDecision, candidate_mask) == 10);
    assert!(offset_of!(LmnkKernelStepDecision, lane_weights_q7) == 12);
    assert!(offset_of!(LmnkKernelStepDecision, primary_lane) == 20);
    assert!(offset_of!(LmnkKernelStepDecision, decision_flags) == 24);
    assert!(offset_of!(LmnkKernelStepDecision, action_clearance_count) == 29);
    assert!(offset_of!(LmnkKernelStepDecision, commit_clearance_count) == 30);
    assert!(offset_of!(LmnkKernelStepDecision, reserved) == 31);

    assert!(size_of::<LmnkComposeSlotsParams>() == 32);
    assert!(align_of::<LmnkComposeSlotsParams>() == 4);
    assert!(offset_of!(LmnkComposeSlotsParams, weights_q7) == 4);
    assert!(offset_of!(LmnkComposeSlotsParams, source_mask) == 20);
    assert!(offset_of!(LmnkComposeSlotsParams, slot_count) == 26);
    assert!(offset_of!(LmnkComposeSlotsParams, reserved) == 28);

    assert!(size_of::<LmnkTraceBank>() == 256);
    assert!(align_of::<LmnkTraceBank>() == 4);

    assert!(size_of::<LmnkTraceBankStepParams>() == 32);
    assert!(align_of::<LmnkTraceBankStepParams>() == 4);
    assert!(offset_of!(LmnkTraceBankStepParams, policy_tag) == 20);
    assert!(offset_of!(LmnkTraceBankStepParams, reserved) == 27);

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

    assert!(size_of::<LmnkHorizonSlot>() == 32);
    assert!(align_of::<LmnkHorizonSlot>() == 4);
    assert!(offset_of!(LmnkHorizonSlot, trace) == 20);
    assert!(offset_of!(LmnkHorizonSlot, born_epoch) == 24);
    assert!(offset_of!(LmnkHorizonSlot, occupied) == 28);

    assert!(size_of::<LmnkHorizonMap>() == 512);
    assert!(align_of::<LmnkHorizonMap>() == 4);

    assert!(size_of::<LmnkHorizonMapStepParams>() == 52);
    assert!(align_of::<LmnkHorizonMapStepParams>() == 4);
    assert!(offset_of!(LmnkHorizonMapStepParams, face) == 12);
    assert!(offset_of!(LmnkHorizonMapStepParams, seam_policy) == 32);
    assert!(offset_of!(LmnkHorizonMapStepParams, decay_shift) == 48);

    assert!(size_of::<LmnkHorizonMapStepResult>() == 32);
    assert!(align_of::<LmnkHorizonMapStepResult>() == 4);
    assert!(offset_of!(LmnkHorizonMapStepResult, match_info) == 4);
    assert!(offset_of!(LmnkHorizonMapStepResult, born_epoch) == 20);
    assert!(offset_of!(LmnkHorizonMapStepResult, found) == 28);

    assert!(size_of::<LmnkContainerWriteParams>() == 24);
    assert!(align_of::<LmnkContainerWriteParams>() == 8);
    assert!(offset_of!(LmnkContainerWriteParams, timestamp_epoch_sec) == 16);

    assert!(size_of::<LmnkContainerVerifyReport>() == 64);
    assert!(align_of::<LmnkContainerVerifyReport>() == 8);
    assert!(offset_of!(LmnkContainerVerifyReport, total_size) == 24);
    assert!(offset_of!(LmnkContainerVerifyReport, header_crc32) == 40);
    assert!(offset_of!(LmnkContainerVerifyReport, is_local) == 48);
    assert!(offset_of!(LmnkContainerVerifyReport, reserved) == 50);

    // Pointer-carrying transient descriptors: exact zero-padding and alignment across pointer widths.
    assert!(size_of::<LmnkSectionInput>() == size_of::<*const u8>() + size_of::<usize>() + 8);
    assert!(align_of::<LmnkSectionInput>() == align_of::<*const u8>());
    assert!(offset_of!(LmnkSectionInput, payload_len) == size_of::<*const u8>());
    assert!(offset_of!(LmnkSectionInput, kind) == size_of::<*const u8>() + size_of::<usize>());

    assert!(
        size_of::<LmnkContainerSectionView>() == 24 + size_of::<*const u8>() + size_of::<usize>()
    );
    assert!(align_of::<LmnkContainerSectionView>() == align_of::<*const u8>());
    assert!(offset_of!(LmnkContainerSectionView, payload_ptr) == 24);
    assert!(offset_of!(LmnkContainerSectionView, payload_len) == 24 + size_of::<*const u8>());
};
