// name: src/liminal/src/invariants.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single ledger of irreducible mathematical, bit-width, fixed-point, and safety invariants for
//! `liminika-liminal` (`Lv.0`).
//!
//! Every constant in this file represents a structural bit width, fixed-point full scale, or
//! discrete safety invariant rather than an empirical tuning parameter.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

// ===================================================================
// 1. Structural Capacities & Fixed-Point Scales
// ===================================================================

/// Maximum number of ports in one flat composite space (exact bit width of `u16`).
pub const MAX_PORTS: usize = 16;

/// Number of observation granules in [`crate::partition::LacunaPartition8`] (exact bit width of `u8`).
pub const GRANULE_COUNT: usize = 8;

/// Number of independent pressure axes in [`crate::scope::WorkloadMatrix`] (4 nibbles in `u16`).
pub const ENVELOPE_AXIS_COUNT: usize = 4;

/// Maximum number of 16-bit member-mask TCAM clauses evaluated in one batch (matches `u16` result).
pub const MAX_POLICY_CLAUSES: usize = 16;

/// Maximum number of 8-bit tag-level TCAM clauses evaluated in one batch (matches `u8` result).
pub const MAX_TAG_CLAUSES: usize = 8;

/// Unit scale (`1.0`) in unsigned Q0.7 fixed-point arithmetic (`2^7 = 128`).
pub const Q7_UNIT: u8 = 128;

/// Maximum non-fault magnitude in Q0.7 when bit 7 is reserved as fault sentinel (`2^7 - 1 = 127`).
pub const Q7_MAX: u8 = 127;

/// Bit shift corresponding to Q0.7 unit division (`>> 7` divides by `128`).
pub const Q7_SHIFT: u32 = 7;

/// Bit 7 fault sentinel in Q0.7 granule encodings (`0x80` marks an undefined reading).
pub const Q7_FAULT_BIT: u8 = 0x80;

/// Unit scale (`1.0`) in unsigned Q0.15 fixed-point pressure arithmetic (`2^15 = 32768`).
pub const Q15_UNIT: u16 = 32_768;

/// Minimum active exterior granule count required to distinguish unbridged exterior signal from
/// isolated single-granule noise (`2` disjoint granules).
pub const MIN_UNBRIDGED_EXTERIOR_GRANULES: u8 = 2;

// ===================================================================
// 2. Bit-Packing Shifts, Masks & Exact Reciprocals
// ===================================================================

/// Two-bit mask extracting a single 4-state `Lacuna` or cut-coordinate component (`0b11`).
pub const TWO_BIT_MASK: u8 = 0x03;

/// Bit mask clamping a granule index into `0..8` (`GRANULE_COUNT - 1 = 7`).
pub const GRANULE_INDEX_MASK: usize = 7;

/// Bit width of one 4-bit nibble inside `WorkloadMatrix` (`4` bits).
pub const NIBBLE_BITS: usize = 4;

/// Bitmask extracting a single 4-bit nibble (`0x0F`).
pub const NIBBLE_MASK: u16 = 0x0F;

/// Bit shift for nibble 1 inside a packed 16-bit `WorkloadMatrix` (`4`).
pub const NIBBLE_SHIFT_1: u32 = 4;

/// Bit shift for nibble 2 inside a packed 16-bit `WorkloadMatrix` (`8`).
pub const NIBBLE_SHIFT_2: u32 = 8;

/// Bit shift for nibble 3 inside a packed 16-bit `WorkloadMatrix` (`12`).
pub const NIBBLE_SHIFT_3: u32 = 12;

/// Low 16-bit extraction mask for epoch truncation (`0xFFFF`).
pub const LOW16_MASK: u32 = 0xFFFF;

/// Bit-interleaving mask for step 1 (`<< 4`) of 8-bit to 16-bit Morton spreading (`0x0F0F`).
pub const SPREAD_MASK_4: u16 = 0x0F0F;

/// Bit-interleaving shift for step 1 of 8-bit to 16-bit Morton spreading (`4`).
pub const SPREAD_SHIFT_4: u32 = 4;

/// Bit-interleaving mask for step 2 (`<< 2`) of 8-bit to 16-bit Morton spreading (`0x3333`).
pub const SPREAD_MASK_2: u16 = 0x3333;

/// Bit-interleaving shift for step 2 of 8-bit to 16-bit Morton spreading (`2`).
pub const SPREAD_SHIFT_2: u32 = 2;

/// Bit-interleaving mask for step 3 (`<< 1`) of 8-bit to 16-bit Morton spreading (`0x5555`).
pub const SPREAD_MASK_1: u16 = 0x5555;

/// Shift converting granule count `0..=8` into Q0.7 occupancy `p = count * 16` (`128 / 8 = 2^4`).
pub const GRANULE_P_SHIFT: u32 = 4;

/// Shift scaling `p_q7 * (128 - p_q7)` into `4p(1-p)` in Q0.7 (`128^2 / 4 / 128 = 32 = 2^5`).
pub const SENSITIVITY_SHIFT: u32 = 5;

/// Exact integer Q0.7 reciprocals `round(128 / k)` for `k in 0..=8` (eliminates hardware division).
pub const INV_GRANULE_COUNT_Q7: [u16; GRANULE_COUNT + 1] = [0, 128, 64, 43, 32, 26, 21, 18, 16];

// ===================================================================
// 3. Four-State Lacuna & Epistemic Regime Discriminants
// ===================================================================

/// Two-bit `Lacuna` code `0`: zero-aperture non-observation (`Unobserved`).
pub const LACUNA_CODE_UNOBSERVED: u8 = 0;

/// Two-bit `Lacuna` code `1`: observed stationary self-reference (`SelfRef`).
pub const LACUNA_CODE_SELF_REF: u8 = 1;

/// Two-bit `Lacuna` code `2`: observed exterior difference (`Exterior`).
pub const LACUNA_CODE_EXTERIOR: u8 = 2;

/// Two-bit `Lacuna` code `3`: terminal undefined fault (`Undefined`).
pub const LACUNA_CODE_UNDEFINED: u8 = 3;

/// `EpistemicRegime` code `0`: coherent dominant alignment (`KnownCoherent`).
pub const REGIME_CODE_KNOWN_COHERENT: u8 = 0;

/// `EpistemicRegime` code `1`: competing opposing internal modes (`InternalConflict`).
pub const REGIME_CODE_INTERNAL_CONFLICT: u8 = 1;

/// `EpistemicRegime` code `2`: exterior boundary between settled state and unobserved (`Liminal`).
pub const REGIME_CODE_LIMINAL: u8 = 2;

/// Partition summary flag bit `0`: validated exterior granules require sandbox staging (`0x01`).
pub const LACUNA_PARTITION_FLAG_SANDBOX_ELIGIBLE: u8 = 1 << 0;

/// Partition summary flag bit `1`: zero-aperture non-observation (`0x02`).
pub const LACUNA_PARTITION_FLAG_UNOBSERVED_APERTURE_ZERO: u8 = 1 << 1;

/// Partition summary flag bit `2`: at least one granule is `Undefined` (`0x04`).
pub const LACUNA_PARTITION_FLAG_HAS_UNDEFINED_BOTTOM: u8 = 1 << 2;

/// Partition summary flag bit `3`: self-aligned with zero exterior gap and zero faults (`0x08`).
pub const LACUNA_PARTITION_FLAG_SELF_ALIGNED: u8 = 1 << 3;

// ===================================================================
// 4. PolicyTag (8-Bit) & TaintRestrict (5-Bit) Masks
// ===================================================================

/// Hazard policy tag bit `0`: member accesses private or secret data (`0x01`).
pub const POLICY_TAG_SECRET: u8 = 1 << 0;

/// Hazard policy tag bit `1`: member ingests untrusted external input (`0x02`).
pub const POLICY_TAG_UNTRUSTED_IN: u8 = 1 << 1;

/// Hazard policy tag bit `2`: member can transmit data to an external egress sink (`0x04`).
pub const POLICY_TAG_EGRESS_SINK: u8 = 1 << 2;

/// Hazard policy tag bit `3`: member performs irreversible or destructive mutation (`0x08`).
pub const POLICY_TAG_DESTRUCTIVE: u8 = 1 << 3;

/// Lower 4-bit mask covering hazard/dataflow policy tags (`0x0F`).
pub const POLICY_TAG_HAZARD_MASK: u8 =
    POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_EGRESS_SINK | POLICY_TAG_DESTRUCTIVE;

/// Guard policy tag bit `4`: member supplies an explicit authorization or approval gate (`0x10`).
pub const POLICY_TAG_APPROVAL_GATE: u8 = 1 << 4;

/// Guard policy tag bit `5`: member executes inside an isolated sandbox (`0x20`).
pub const POLICY_TAG_SANDBOX_ISOLATED: u8 = 1 << 5;

/// Guard policy tag bit `6`: member enforces a host-pinned safety guard (`0x40`).
pub const POLICY_TAG_PINNED_GUARD: u8 = 1 << 6;

/// Guard policy tag bit `7`: member is confined to local-only execution (`0x80`).
pub const POLICY_TAG_LOCAL_ONLY: u8 = 1 << 7;

/// Upper 4-bit mask covering guard/confinement policy tags (`0xF0`).
pub const POLICY_TAG_GUARD_MASK: u8 = POLICY_TAG_APPROVAL_GATE
    | POLICY_TAG_SANDBOX_ISOLATED
    | POLICY_TAG_PINNED_GUARD
    | POLICY_TAG_LOCAL_ONLY;

/// Canonical 3-way lethal trifecta mask (`SECRET | UNTRUSTED_IN | EGRESS_SINK = 0x07`).
pub const POLICY_TAG_LETHAL_TRIFECTA_MASK: u8 =
    POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_EGRESS_SINK;

/// Tag subset propagated monotonically across space boundaries (`HAZARD_MASK | LOCAL_ONLY`).
pub const CROSS_SPACE_PROPAGATED_TAG_MASK: u8 = POLICY_TAG_HAZARD_MASK | POLICY_TAG_LOCAL_ONLY;

/// Restriction bit `0`: member must stay confined to the local machine (`0x01`).
pub const RESTRICT_LOCAL_ONLY: u8 = 1 << 0;

/// Restriction bit `1`: member must never emit data to an external egress sink (`0x02`).
pub const RESTRICT_NO_EGRESS: u8 = 1 << 1;

/// Restriction bit `2`: member state is ephemeral and must not ground persistently (`0x04`).
pub const RESTRICT_EPHEMERAL: u8 = 1 << 2;

/// Restriction bit `3`: member payload is read-only immutable (`0x08`).
pub const RESTRICT_IMMUTABLE: u8 = 1 << 3;

/// Restriction bit `4`: member is host-pinned and immune to age attenuation or rejection (`0x10`).
pub const RESTRICT_PINNED: u8 = 1 << 4;

/// Upward-taintable subset of restriction bits (`LOCAL_ONLY | NO_EGRESS | EPHEMERAL = 0x07`).
pub const RESTRICT_UPWARD_TAINT_MASK: u8 =
    RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS | RESTRICT_EPHEMERAL;

/// Complete bitmask of all defined 5-bit restriction flags (`0x1F`).
pub const RESTRICT_KNOWN_MASK: u8 =
    RESTRICT_UPWARD_TAINT_MASK | RESTRICT_IMMUTABLE | RESTRICT_PINNED;

// ===================================================================
// 5. ScopeFrame, PortObservation, WorkloadMatrix & BoundaryPulse Flags
// ===================================================================

/// Scope flag bit `0`: permits runtime focal shift hints on the subsequent step (`0x0001`).
pub const SCOPE_FLAG_AUTOFOCUS_ALLOWED: u16 = 1 << 0;

/// Scope flag bit `1`: permits receiver-verified deterministic sub-space corroboration (`0x0002`).
pub const SCOPE_FLAG_TRUSTED_SUBSPACE_OK: u16 = 1 << 1;

/// Scope flag bit `2`: enforces non-empty `read_mask` and `write_mask` validation (`0x0004`).
pub const SCOPE_FLAG_STRICT_READ_WRITE: u16 = 1 << 2;

/// Bitmask of all defined `SCOPE_FLAG_*` bits (`0x0007`).
pub const SCOPE_KNOWN_FLAGS: u16 =
    SCOPE_FLAG_AUTOFOCUS_ALLOWED | SCOPE_FLAG_TRUSTED_SUBSPACE_OK | SCOPE_FLAG_STRICT_READ_WRITE;

/// Observation flag bit `0`: signal originated from another space boundary (`0x01`).
pub const PORT_OBS_FLAG_CROSS_SPACE: u8 = 1 << 0;

/// Observation flag bit `1`: terminal fault or `Lacuna::Undefined` observed (`0x02`).
pub const PORT_OBS_FLAG_FAULT: u8 = 1 << 1;

/// Observation flag bit `2`: emitting boundary pulse carried a policy or bound veto (`0x04`).
pub const PORT_OBS_FLAG_VETOED: u8 = 1 << 2;

/// Observation flag bit `3`: emitting boundary pulse carried active seam resolution (`0x08`).
pub const PORT_OBS_FLAG_RESOLVED: u8 = 1 << 3;

/// Observation flag bit `4`: observation exceeded caller freshness horizon (`0x10`).
pub const PORT_OBS_FLAG_STALE: u8 = 1 << 4;

/// Bitmask of all defined `PORT_OBS_FLAG_*` bits (`0x1F`).
pub const PORT_OBS_KNOWN_FLAGS: u8 = PORT_OBS_FLAG_CROSS_SPACE
    | PORT_OBS_FLAG_FAULT
    | PORT_OBS_FLAG_VETOED
    | PORT_OBS_FLAG_RESOLVED
    | PORT_OBS_FLAG_STALE;

/// Workload class bit `0`: compute- or memory-bandwidth-heavy port (`0x01`).
pub const WORKLOAD_COMPUTE_HEAVY: u8 = 1 << 0;

/// Workload class bit `1`: latency-sensitive interactive port (`0x02`).
pub const WORKLOAD_LATENCY_SENSITIVE: u8 = 1 << 1;

/// Workload class bit `2`: exploratory or speculative branch port (`0x04`).
pub const WORKLOAD_EXPLORATORY: u8 = 1 << 2;

/// Workload class bit `3`: external I/O or network-bound port (`0x08`).
pub const WORKLOAD_EXTERNAL_IO: u8 = 1 << 3;

/// Bitmask of all defined `WORKLOAD_*` classes (`0x0F`).
pub const WORKLOAD_KNOWN_MASK: u8 = WORKLOAD_COMPUTE_HEAVY
    | WORKLOAD_LATENCY_SENSITIVE
    | WORKLOAD_EXPLORATORY
    | WORKLOAD_EXTERNAL_IO;

/// Canonical 1-to-1 diagonal packing of `WorkloadMatrix::IDENTITY` (`0x8421`).
pub const WORKLOAD_IDENTITY_RAW: u16 = 0x8421;

/// Bit shift of the 2-bit cut region inside `BoundaryPulse::cut_state_code` (`2`).
pub const CUT_REGION_SHIFT: u8 = 2;

/// Bit shift of the 2-bit cut phase inside `BoundaryPulse::cut_state_code` (`4`).
pub const CUT_PHASE_SHIFT: u8 = 4;

/// Six-bit mask of all defined `cut_state_code` bits (`0x3F`).
pub const CUT_STATE_MASK: u8 = 0x3F;

/// Packed cut origin code `0`: unset / inert.
pub const CUT_ORIGIN_NONE: u8 = 0;

/// Packed cut origin code `1`: boundary-anchor origin (`FromBoundary`).
pub const CUT_ORIGIN_FROM_BOUNDARY: u8 = 1;

/// Packed cut origin code `2`: delta-observation origin (`FromDelta`).
pub const CUT_ORIGIN_FROM_DELTA: u8 = 2;

/// Packed cut region code `0`: zero-aperture unmarked space (`Unmarked`).
pub const CUT_REGION_UNMARKED: u8 = 0;

/// Packed cut region code `1`: self-exclusive interior (`Interior`).
pub const CUT_REGION_INTERIOR: u8 = 1;

/// Packed cut region code `2`: shared bridge (`Shared`).
pub const CUT_REGION_SHARED: u8 = 2;

/// Packed cut region code `3`: observed exterior (`Exterior`).
pub const CUT_REGION_EXTERIOR: u8 = 3;

/// Packed cut phase code `0`: still cuttable or observed-only (`Observed`).
pub const CUT_PHASE_OBSERVED: u8 = 0;

/// Packed cut phase code `1`: action-authorized closure (`ActionPermit`).
pub const CUT_PHASE_ACTION_PERMIT: u8 = 1;

/// Packed cut phase code `2`: grounding-authorized closure (`GroundPermit`).
pub const CUT_PHASE_GROUND_PERMIT: u8 = 2;

/// Packed cut phase code `3`: terminal breakdown (`Bottom`).
pub const CUT_PHASE_BOTTOM: u8 = 3;

/// Trigger code `0`: calm step with no special boundary reaction.
pub const PULSE_TRIGGER_NONE: u8 = 0;

/// Trigger code `1`: dynamic contact imprinting and seam resolution executed.
pub const PULSE_TRIGGER_SEAM_RESOLVED: u8 = 1;

/// Trigger code `2`: residual consumptive energy emitted into contact lens.
pub const PULSE_TRIGGER_RESIDUAL_ECHO: u8 = 2;

/// Trigger code `3`: resource bound contracted ensemble width or blocked irreversible action.
pub const PULSE_TRIGGER_BOUND_CONTRACTED: u8 = 3;

/// Trigger code `4`: policy TCAM or egress confinement vetoed one or more candidates.
pub const PULSE_TRIGGER_POLICY_VETO: u8 = 4;

/// Trigger code `5`: terminal fault latched fail-closed.
pub const PULSE_TRIGGER_FAULT: u8 = 5;

/// Pulse flag bit `0`: at least one active port produced an observation (`0x0001`).
pub const PULSE_FLAG_OBSERVED: u16 = 1 << 0;

/// Pulse flag bit `1`: terminal fault or `Lacuna::Undefined` latched fail-closed (`0x0002`).
pub const PULSE_FLAG_FAULT: u16 = 1 << 1;

/// Pulse flag bit `2`: observed exterior excursion or active conflict present (`0x0004`).
pub const PULSE_FLAG_EXTERIOR_ALERT: u16 = 1 << 2;

/// Pulse flag bit `3`: calm stationary early-return path completed (`0x0008`).
pub const PULSE_FLAG_CALM_RETURN: u16 = 1 << 3;

/// Pulse flag bit `4`: TCAM policy or egress rail vetoed candidate wiring (`0x0010`).
pub const PULSE_FLAG_POLICY_VETO: u16 = 1 << 4;

/// Pulse flag bit `5`: physical resource bound wall breached or contracted (`0x0020`).
pub const PULSE_FLAG_BOUND_WALL: u16 = 1 << 5;

/// Pulse flag bit `6`: dynamic seam resolution produced at least one coupling (`0x0040`).
pub const PULSE_FLAG_SEAM_ACTIVE: u16 = 1 << 6;

/// Pulse flag bit `7`: residual energy trace emitted in echo mode (`0x0080`).
pub const PULSE_FLAG_RESIDUAL_EMITTED: u16 = 1 << 7;

/// Bitmask of all defined `PULSE_FLAG_*` bits (`0x00FF`).
pub const PULSE_KNOWN_FLAGS: u16 = PULSE_FLAG_OBSERVED
    | PULSE_FLAG_FAULT
    | PULSE_FLAG_EXTERIOR_ALERT
    | PULSE_FLAG_CALM_RETURN
    | PULSE_FLAG_POLICY_VETO
    | PULSE_FLAG_BOUND_WALL
    | PULSE_FLAG_SEAM_ACTIVE
    | PULSE_FLAG_RESIDUAL_EMITTED;

/// Explicit zeroed tail byte count inside 64-byte [`crate::pulse::BoundaryPulse`] (`5` bytes).
pub const PULSE_RESERVED_LEN: usize = 5;

// ===================================================================
// 6. Compile-Time POD Byte Sizes
// ===================================================================

/// Exact byte size of `BitCut8` (`2` bytes).
pub const POD_SIZE_BITCUT8: usize = 2;

/// Exact byte size of `BitCut16` (`4` bytes).
pub const POD_SIZE_BITCUT16: usize = 4;

/// Exact byte size of `BitCut32` (`8` bytes).
pub const POD_SIZE_BITCUT32: usize = 8;

/// Exact byte size of `BitCut64` (`16` bytes).
pub const POD_SIZE_BITCUT64: usize = 16;

/// Exact byte size of `PolicyClause` (`4` bytes).
pub const POD_SIZE_POLICY_CLAUSE: usize = 4;

/// Exact byte size of `TagClause` (`2` bytes).
pub const POD_SIZE_TAG_CLAUSE: usize = 2;

/// Exact byte size of `PolicyEvalReport` (`8` bytes).
pub const POD_SIZE_POLICY_EVAL_REPORT: usize = 8;

/// Exact byte size of `LacunaPartition8` (`16` bytes, 16-byte aligned).
pub const POD_SIZE_LACUNA_PARTITION8: usize = 16;

/// Exact byte size of `ScopeFrame` (`8` bytes).
pub const POD_SIZE_SCOPE_FRAME: usize = 8;

/// Exact byte size of `PortObservation` (`16` bytes, 4-byte aligned).
pub const POD_SIZE_PORT_OBSERVATION: usize = 16;

/// Exact byte size of `WorkloadMatrix` (`2` bytes).
pub const POD_SIZE_WORKLOAD_MATRIX: usize = 2;

/// Exact byte size of `BoundaryPulse` (`64` bytes, 1 cache line).
pub const POD_SIZE_BOUNDARY_PULSE: usize = 64;
