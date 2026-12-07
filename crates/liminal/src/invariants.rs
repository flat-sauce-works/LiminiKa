// name: crates/liminal/src/invariants.rs
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Single ledger of irreducible mathematical, bit-width, fixed-point, and safety invariants for
//! `liminika-liminal` (`Lv.0`).
//!
//! Every constant in this file is a structural bit width, a fixed-point full scale, a wire-layout
//! size, or a discrete safety invariant. None of them is an empirical tuning parameter.

// ===================================================================
// 1. Capacities & Fixed-Point Scales
// ===================================================================

/// Maximum number of ports in one flat space (exact bit width of a `u16` port mask).
pub const MAX_PORTS: usize = 16;

/// Maximum number of 16-bit member-mask clauses evaluated in one batch (matches `u16` result).
pub const MAX_POLICY_CLAUSES: usize = 16;

/// Maximum number of 8-bit tag-union clauses evaluated in one batch (matches `u8` result).
pub const MAX_TAG_CLAUSES: usize = 8;

/// Unit scale (`1.0`) in unsigned Q0.7 fixed-point arithmetic (`2^7 = 128`).
pub const Q7_UNIT: u8 = 128;

/// Maximum non-fault magnitude in Q0.7 when bit 7 is reserved as fault sentinel (`127`).
pub const Q7_MAX: u8 = 127;

/// Bit shift corresponding to Q0.7 unit division (`>> 7` divides by `128`).
pub const Q7_SHIFT: u32 = 7;

/// Bit 7 fault sentinel in Q0.7 readings (`0x80` marks an undefined reading).
pub const Q7_FAULT_BIT: u8 = 0x80;

/// Unit scale (`1.0`) in unsigned Q0.15 fixed-point pressure arithmetic (`2^15 = 32768`).
pub const Q15_UNIT: u16 = 32_768;

/// Low 16-bit extraction mask for epoch truncation (`0xFFFF`).
pub const LOW16_MASK: u32 = 0xFFFF;

// ===================================================================
// 2. Power-of-Four Wire-Layout Hierarchy (`16 B -> 64 B -> 256 B -> 1 KiB -> 4 KiB`)
// ===================================================================

/// Fan-out between adjacent nesting levels (every level is exactly `4x` the previous one).
pub const NESTING_FANOUT: usize = 4;

/// Smallest fixed-size observation wire unit (`PortObservation`, `16` bytes).
pub const ATOMIC_OBSERVATION_BYTES: usize = 16;

/// Fixed-size control summary frame (`BoundaryPulse`, `64` bytes: one x86-64 cache line, half an
/// ARM64 128 B line).
pub const ATOMIC_FRAME_BYTES: usize = 64;

/// One space input window (`16` port observations = `256` bytes).
pub const SPACE_WINDOW_BYTES: usize = 256;

/// One cluster of child-space pulses (`16` pulses = `1024` bytes).
pub const SPACE_CLUSTER_BYTES: usize = 1024;

/// Minimum common virtual-memory page granule (`4096` bytes); larger OS pages are multiples.
pub const PAGE_GRANULE_BYTES: usize = 4096;

const _: () = {
    assert!(ATOMIC_FRAME_BYTES == ATOMIC_OBSERVATION_BYTES * NESTING_FANOUT);
    assert!(SPACE_WINDOW_BYTES == ATOMIC_FRAME_BYTES * NESTING_FANOUT);
    assert!(SPACE_CLUSTER_BYTES == SPACE_WINDOW_BYTES * NESTING_FANOUT);
    assert!(PAGE_GRANULE_BYTES == SPACE_CLUSTER_BYTES * NESTING_FANOUT);
    assert!(SPACE_WINDOW_BYTES == MAX_PORTS * ATOMIC_OBSERVATION_BYTES);
    assert!(SPACE_CLUSTER_BYTES == MAX_PORTS * ATOMIC_FRAME_BYTES);
    assert!(MAX_PORTS == u16::BITS as usize);
    assert!(MAX_POLICY_CLAUSES == u16::BITS as usize);
    assert!(MAX_TAG_CLAUSES == u8::BITS as usize);
    assert!(ATOMIC_OBSERVATION_BYTES.is_power_of_two());
    assert!(ATOMIC_FRAME_BYTES.is_power_of_two());
    assert!(SPACE_WINDOW_BYTES.is_power_of_two());
    assert!(SPACE_CLUSTER_BYTES.is_power_of_two());
    assert!(PAGE_GRANULE_BYTES.is_power_of_two());
    assert!(PAGE_GRANULE_BYTES.is_multiple_of(ATOMIC_FRAME_BYTES));
    assert!(NESTING_FANOUT.is_power_of_two());
};

// ===================================================================
// 3. Four-State Lacuna Codes & Graded Clearance Codes
// ===================================================================

/// Two-bit `Lacuna` code `0`: non-interfering absence of observation (`Unobserved`).
pub const LACUNA_CODE_UNOBSERVED: u8 = 0;

/// Two-bit `Lacuna` code `1`: observed inside the interior deadband (`Interior`).
pub const LACUNA_CODE_INTERIOR: u8 = 1;

/// Two-bit `Lacuna` code `2`: observed beyond the interior deadband (`Exterior`).
pub const LACUNA_CODE_EXTERIOR: u8 = 2;

/// Two-bit `Lacuna` code `3`: terminal undefined fault (`Undefined`).
pub const LACUNA_CODE_UNDEFINED: u8 = 3;

/// `TemporalKind` discriminant `0`: time-bearing concrete domain (`Temporal`).
pub const TEMPORAL_KIND_TEMPORAL: u8 = 0;

/// `TemporalKind` discriminant `1`: clockless abstract domain (`Timeless`).
pub const TEMPORAL_KIND_TIMELESS: u8 = 1;

/// `TensionKind` discriminant `0`: no active non-veto boundary tension (`None`).
pub const TENSION_KIND_NONE: u8 = 0;

/// `TensionKind` discriminant `1`: mismatch between `Temporal` and `Timeless` projections.
pub const TENSION_KIND_TEMPORAL_TIMELESS: u8 = 1;

/// `TensionKind` discriminant `2`: mismatch between two `Timeless` projections on one concrete cut.
pub const TENSION_KIND_INTER_TIMELESS: u8 = 2;

/// `TensionKind` discriminant `3`: non-veto multi-lane ensemble divergence.
pub const TENSION_KIND_BRANCH_DIVERGENCE: u8 = 3;

/// `TensionKind` discriminant `4`: observed parent-clock or temporal-age gap.
pub const TENSION_KIND_CLOCK_DRIFT: u8 = 4;

/// `TensionKind` discriminant `5`: required concrete port unobserved, triggering on-demand projection.
pub const TENSION_KIND_UNOBSERVED_GAP: u8 = 5;

/// Upper bound of valid `TENSION_KIND_*` discriminants (`5`).
pub const TENSION_KIND_MAX: u8 = TENSION_KIND_UNOBSERVED_GAP;

/// Two-bit clearance code `0`: nothing was observed, no clearance exists.
pub const CLEARANCE_CODE_NONE: u8 = 0;

/// Two-bit clearance code `1`: observation-only clearance (`Observed`).
pub const CLEARANCE_CODE_OBSERVED: u8 = 1;

/// Two-bit clearance code `2`: ephemeral external action clearance (`Action`).
pub const CLEARANCE_CODE_ACTION: u8 = 2;

/// Two-bit clearance code `3`: persistent commit clearance (`Commit`).
pub const CLEARANCE_CODE_COMMIT: u8 = 3;

/// `PolicyEvalReport` status `0`: unverified placeholder (`is_vetoed() == false`, `is_clear() == false`).
pub const POLICY_STATUS_UNVERIFIED: u8 = 0;

/// `PolicyEvalReport` status `1`: evaluated with zero clause violations (`is_clear() == true`).
pub const POLICY_STATUS_CLEAR: u8 = 1;

/// `PolicyEvalReport` status `2`: evaluated with one or more clause violations (`is_vetoed() == true`).
pub const POLICY_STATUS_VETOED: u8 = 2;

// ===================================================================
// 4. PolicyTag (8-Bit) & Restriction (5-Bit) Masks
// ===================================================================

/// Hazard policy tag bit `0`: member holds confidential data (`0x01`).
pub const POLICY_TAG_SECRET: u8 = 1 << 0;

/// Hazard policy tag bit `1`: member ingests unverified external input (`0x02`).
pub const POLICY_TAG_UNTRUSTED_IN: u8 = 1 << 1;

/// Hazard policy tag bit `2`: member can transmit data outside the space (`0x04`).
pub const POLICY_TAG_EGRESS_SINK: u8 = 1 << 2;

/// Hazard policy tag bit `3`: member performs irreversible mutation (`0x08`).
pub const POLICY_TAG_DESTRUCTIVE: u8 = 1 << 3;

/// Guard policy tag bit `4`: member supplies an explicit approval gate (`0x10`).
pub const POLICY_TAG_APPROVAL_GATE: u8 = 1 << 4;

/// Guard policy tag bit `5`: member executes inside an isolated sandbox (`0x20`).
pub const POLICY_TAG_SANDBOX_ISOLATED: u8 = 1 << 5;

/// Guard policy tag bit `6`: member enforces a host-pinned guard (`0x40`).
pub const POLICY_TAG_PINNED_GUARD: u8 = 1 << 6;

/// Guard policy tag bit `7`: member is confined to local-only execution (`0x80`).
pub const POLICY_TAG_LOCAL_ONLY: u8 = 1 << 7;

/// Tainted egress triad mask (`SECRET | UNTRUSTED_IN | EGRESS_SINK = 0x07`).
pub const POLICY_TAG_TAINTED_EGRESS_TRIAD_MASK: u8 =
    POLICY_TAG_SECRET | POLICY_TAG_UNTRUSTED_IN | POLICY_TAG_EGRESS_SINK;

/// Tag subset propagated monotonically across space boundaries (hazard bits plus `LOCAL_ONLY`).
pub const CROSS_SPACE_PROPAGATED_TAG_MASK: u8 = POLICY_TAG_SECRET
    | POLICY_TAG_UNTRUSTED_IN
    | POLICY_TAG_EGRESS_SINK
    | POLICY_TAG_DESTRUCTIVE
    | POLICY_TAG_LOCAL_ONLY;

/// Restriction bit `0`: member must stay confined to the local machine (`0x01`).
pub const RESTRICT_LOCAL_ONLY: u8 = 1 << 0;

/// Restriction bit `1`: member must never emit data to an egress sink (`0x02`).
pub const RESTRICT_NO_EGRESS: u8 = 1 << 1;

/// Restriction bit `2`: member state is ephemeral and must not be committed (`0x04`).
pub const RESTRICT_EPHEMERAL: u8 = 1 << 2;

/// Restriction bit `3`: member payload is read-only immutable (`0x08`).
pub const RESTRICT_IMMUTABLE: u8 = 1 << 3;

/// Restriction bit `4`: member is host-pinned and immune to attenuation or rejection (`0x10`).
pub const RESTRICT_PINNED: u8 = 1 << 4;

/// Upward-taintable subset of restriction bits (`LOCAL_ONLY | NO_EGRESS | EPHEMERAL = 0x07`).
pub const RESTRICT_UPWARD_TAINT_MASK: u8 =
    RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS | RESTRICT_EPHEMERAL;

/// Complete bitmask of all defined restriction flags (`0x1F`).
pub const RESTRICT_KNOWN_MASK: u8 =
    RESTRICT_UPWARD_TAINT_MASK | RESTRICT_IMMUTABLE | RESTRICT_PINNED;

// ===================================================================
// 5. ScopeFrame & PortObservation Flags
// ===================================================================

/// Scope flag bit `0`: enforces non-empty `read_mask` and `write_mask` validation (`0x0001`).
pub const SCOPE_FLAG_STRICT_READ_WRITE: u16 = 1 << 0;

/// Bitmask of all defined `SCOPE_FLAG_*` bits (`0x0001`).
pub const SCOPE_KNOWN_FLAGS: u16 = SCOPE_FLAG_STRICT_READ_WRITE;

/// Observation flag bit `0`: signal originated from another space boundary (`0x01`).
pub const PORT_OBS_FLAG_CROSS_SPACE: u8 = 1 << 0;

/// Observation flag bit `1`: terminal fault or `Lacuna::Undefined` observed (`0x02`).
pub const PORT_OBS_FLAG_FAULT: u8 = 1 << 1;

/// Observation flag bit `2`: emitting pulse carried a policy or bound veto (`0x04`).
pub const PORT_OBS_FLAG_VETOED: u8 = 1 << 2;

/// Observation flag bit `3`: emitting pulse carried active seam resolution (`0x08`).
pub const PORT_OBS_FLAG_RESOLVED: u8 = 1 << 3;

/// Observation flag bit `4`: emitting pulse carried non-veto boundary tension (`0x10`).
pub const PORT_OBS_FLAG_CROSS_KIND_TENSION: u8 = 1 << 4;

/// Observation flag bit `5`: signal originated from a `Timeless` domain (`0x20`).
pub const PORT_OBS_FLAG_TIMELESS_SOURCE: u8 = 1 << 5;

/// Observation flag bit `6`: emitting pulse carried multi-lane ensemble split (`0x40`).
pub const PORT_OBS_FLAG_ENSEMBLE_SPLIT: u8 = 1 << 6;

/// Bitmask of all defined `PORT_OBS_FLAG_*` bits (`0x7F`; bit `7` reserved).
pub const PORT_OBS_KNOWN_FLAGS: u8 = PORT_OBS_FLAG_CROSS_SPACE
    | PORT_OBS_FLAG_FAULT
    | PORT_OBS_FLAG_VETOED
    | PORT_OBS_FLAG_RESOLVED
    | PORT_OBS_FLAG_CROSS_KIND_TENSION
    | PORT_OBS_FLAG_TIMELESS_SOURCE
    | PORT_OBS_FLAG_ENSEMBLE_SPLIT;

// ===================================================================
// 6. BoundaryPulse Codes & Flags
// ===================================================================

/// Bit shift of the 2-bit clearance code inside `BoundaryPulse::state_code` (`2`).
pub const PULSE_STATE_CLEARANCE_SHIFT: u8 = 2;

/// Two-bit mask of the `Lacuna` code inside `BoundaryPulse::state_code` (`0x03`).
pub const PULSE_STATE_LACUNA_MASK: u8 = 0x03;

/// Four-bit mask of all defined `state_code` bits (`0x0F`).
pub const PULSE_STATE_MASK: u8 = 0x0F;

/// Trigger code `0`: calm step with no special boundary reaction.
pub const PULSE_TRIGGER_NONE: u8 = 0;

/// Trigger code `1`: contact imprinting and seam resolution executed.
pub const PULSE_TRIGGER_SEAM_RESOLVED: u8 = 1;

/// Trigger code `2`: residual consumptive energy emitted into the contact lens.
pub const PULSE_TRIGGER_RESIDUAL_ECHO: u8 = 2;

/// Trigger code `3`: resource bound contracted ensemble width or blocked irreversible action.
pub const PULSE_TRIGGER_BOUND_CONTRACTED: u8 = 3;

/// Trigger code `4`: policy clauses or egress confinement vetoed one or more candidates.
pub const PULSE_TRIGGER_POLICY_VETO: u8 = 4;

/// Trigger code `5`: terminal fault latched fail-closed.
pub const PULSE_TRIGGER_FAULT: u8 = 5;

/// Pulse flag bit `0`: at least one active port produced an observation (`0x0001`).
pub const PULSE_FLAG_OBSERVED: u16 = 1 << 0;

/// Pulse flag bit `1`: terminal fault latched fail-closed (`0x0002`).
pub const PULSE_FLAG_FAULT: u16 = 1 << 1;

/// Pulse flag bit `2`: observed exterior excursion or active conflict present (`0x0004`).
pub const PULSE_FLAG_EXTERIOR_ALERT: u16 = 1 << 2;

/// Pulse flag bit `3`: calm stationary early-return path completed (`0x0008`).
pub const PULSE_FLAG_CALM_RETURN: u16 = 1 << 3;

/// Pulse flag bit `4`: policy clauses or egress enforcement vetoed candidate wiring (`0x0010`).
pub const PULSE_FLAG_POLICY_VETO: u16 = 1 << 4;

/// Pulse flag bit `5`: physical resource ceiling breached or headroom contracted (`0x0020`).
pub const PULSE_FLAG_BOUND_WALL: u16 = 1 << 5;

/// Pulse flag bit `6`: seam resolution produced at least one coupling (`0x0040`).
pub const PULSE_FLAG_SEAM_ACTIVE: u16 = 1 << 6;

/// Pulse flag bit `7`: residual energy trace emitted in echo mode (`0x0080`).
pub const PULSE_FLAG_RESIDUAL_EMITTED: u16 = 1 << 7;

/// Pulse flag bit `8`: emitting space is configured as a clockless `Timeless` domain (`0x0100`).
pub const PULSE_FLAG_TIMELESS_DOMAIN: u16 = 1 << 8;

/// Pulse flag bit `9`: non-veto boundary tension detected during arbitration (`0x0200`).
pub const PULSE_FLAG_CROSS_KIND_TENSION: u16 = 1 << 9;

/// Pulse flag bit `10`: multi-lane ensemble split (`ensemble_spread_q7 > 0`, `0x0400`).
pub const PULSE_FLAG_ENSEMBLE_SPLIT: u16 = 1 << 10;

/// Pulse flag bit `11`: temporal clock drift or age gap observed (`0x0800`).
pub const PULSE_FLAG_CLOCK_DRIFT: u16 = 1 << 11;

/// Pulse flag bit `12`: topology-view telemetry port participated in this step (`0x1000`).
pub const PULSE_FLAG_TOPOLOGY_VIEW: u16 = 1 << 12;

/// Bitmask of all defined `PULSE_FLAG_*` bits (`0x1FFF`; bits `13..=15` reserved).
pub const PULSE_KNOWN_FLAGS: u16 = PULSE_FLAG_OBSERVED
    | PULSE_FLAG_FAULT
    | PULSE_FLAG_EXTERIOR_ALERT
    | PULSE_FLAG_CALM_RETURN
    | PULSE_FLAG_POLICY_VETO
    | PULSE_FLAG_BOUND_WALL
    | PULSE_FLAG_SEAM_ACTIVE
    | PULSE_FLAG_RESIDUAL_EMITTED
    | PULSE_FLAG_TIMELESS_DOMAIN
    | PULSE_FLAG_CROSS_KIND_TENSION
    | PULSE_FLAG_ENSEMBLE_SPLIT
    | PULSE_FLAG_CLOCK_DRIFT
    | PULSE_FLAG_TOPOLOGY_VIEW;

/// Bitmask of reserved upper `pulse_flags` bits that must remain zero (`0xE000`).
pub const PULSE_FLAGS_RESERVED_MASK: u16 = !PULSE_KNOWN_FLAGS;

/// Zeroed reserved tail bytes inside the 64-byte `BoundaryPulse` (`12` bytes, offset `52`).
pub const PULSE_RESERVED_LEN: usize = 12;

// ===================================================================
// 7. Compile-Time POD Byte Sizes
// ===================================================================

/// Exact byte size of `Lacuna` (`1` byte, `#[repr(u8)]`).
pub const POD_SIZE_LACUNA: usize = 1;

/// Exact byte size of `TemporalKind` (`1` byte, `#[repr(u8)]`).
pub const POD_SIZE_TEMPORAL_KIND: usize = 1;

/// Exact byte size of `TensionKind` (`1` byte, `#[repr(u8)]`).
pub const POD_SIZE_TENSION_KIND: usize = 1;

/// Exact byte size of `PolicyClause` (`4` bytes).
pub const POD_SIZE_POLICY_CLAUSE: usize = 4;

/// Exact byte size of `TagClause` (`2` bytes).
pub const POD_SIZE_TAG_CLAUSE: usize = 2;

/// Exact byte size of `PolicyEvalReport` (`8` bytes).
pub const POD_SIZE_POLICY_EVAL_REPORT: usize = 8;

/// Exact byte size of `ScopeFrame` (`8` bytes).
pub const POD_SIZE_SCOPE_FRAME: usize = 8;

/// Exact byte size of `LogicalEpoch` (`4` bytes, `#[repr(transparent)]` over `u32`).
pub const POD_SIZE_LOGICAL_EPOCH: usize = 4;

/// Exact byte size of `EpochLow16` (`2` bytes, `#[repr(transparent)]` over `u16`).
pub const POD_SIZE_EPOCH_LOW16: usize = 2;

/// Exact byte size of `AgeEpochs` (`1` byte, `#[repr(transparent)]` over `u8`).
pub const POD_SIZE_AGE_EPOCHS: usize = 1;
