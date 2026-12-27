// name: substrate/abstraction/liminal/src/invariants.rs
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

/// Maximum number of candidate routing lanes in one topology (exact bit width of `u8`).
pub const MAX_LANES: usize = 8;

/// Maximum number of 16-bit member-mask clauses evaluated in one batch (matches `u16` result).
pub const MAX_POLICY_CLAUSES: usize = 16;

/// Maximum number of 8-bit tag-union clauses evaluated in one batch (matches `u8` result).
pub const MAX_TAG_CLAUSES: usize = 8;

/// Sentinel lane index indicating no legal routing lane was selected (`u8::MAX = 0xFF`).
pub const NO_LANE_SELECTED: u8 = 0xFF;

/// Discrete safety invariant: minimum overlapping channel bits required for a junction coupling
/// (`2`, preventing accidental 1-bit single-channel collisions).
pub const MIN_OVERLAP_BITS: u8 = 2;

/// All-bits-set 16-bit channel exposure mask (`0xFFFF`).
pub const FULL_CHANNEL_MASK: u16 = 0xFFFF;

/// All-bits-set 32-bit signature band participation mask (`0xFFFF_FFFF`).
pub const FULL_SIG_MASK: u32 = 0xFFFF_FFFF;

/// Fixed slot capacity of the standard `TraceBank` (`MAX_PORTS = 16` slots = `256` bytes).
pub const TRACE_BANK_CAPACITY: usize = MAX_PORTS;

/// Maximum number of anonymous physical telemetry axes (`8`, exact bit width of `u8` axis masks).
pub const BOUND_BANK_MAX_AXES: usize = 8;

/// Byte width of a little-endian `u16` (`2`).
pub const U16_BYTES: usize = 2;

/// Byte width of a little-endian `u32` (`4`).
pub const U32_BYTES: usize = 4;

/// Byte width of a little-endian `u64` (`8`).
pub const U64_BYTES: usize = 8;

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

// ===================================================================
// 2. Power-of-Four Wire-Layout Hierarchy (`16 B -> 64 B -> 256 B -> 1 KiB -> 4 KiB`)
// ===================================================================

/// Fan-out between adjacent nesting levels (every level is exactly `4x` the previous one).
pub const NESTING_FANOUT: usize = 4;

/// Five `<= 4` structural constants governing universal width-4 frames and window-relative paths.
/// Maximum composition rules evaluated per boundary cell (`4`).
pub const MAX_RULES_PER_CELL: usize = NESTING_FANOUT;

/// Maximum incoming parents in a multi-parent layer DAG cell (`4`).
pub const MAX_LAYER_PARENTS: usize = NESTING_FANOUT;

/// Sliding observation window radius around a focal frame (`+/- 4`).
pub const SLIDING_WINDOW_RADIUS: usize = NESTING_FANOUT;

/// Maximum window-relative path segments carried by `BoundaryPath` (`4`).
pub const MAX_PATH_DEPTH: usize = NESTING_FANOUT;

/// Maximum speculative delta composition depth (`4`).
pub const MAX_DELTA_DEPTH: usize = NESTING_FANOUT;

/// Two-bit `RejectFilter` code `0`: allow base table verdict unchanged.
pub const REJECT_CODE_ALLOW: u8 = 0;

/// Two-bit `RejectFilter` code `1`: mask non-fault verdict down to `Unobserved`.
pub const REJECT_CODE_MASK_UNOBSERVED: u8 = 1;

/// Two-bit `RejectFilter` code `2`: veto verdict upward to terminal `Undefined`.
pub const REJECT_CODE_VETO_UNDEFINED: u8 = 2;

/// Bitmask isolating all four active lane bits in a 4-lane `active_mask` (`0x0F`).
pub const LANES4_ACTIVE_MASK_ALL: u8 = 0x0F;

/// Fixed candidate branch width of a strict width-4 `Shadow` frame (`4`).
pub const SHADOW_MAX_BRANCHES: usize = NESTING_FANOUT;

/// `Shadow` zone mode `0`: public-only evaluation (`SHADOW_BRANCH_FLAG_CONFINED` forbidden).
pub const SHADOW_ZONE_PUBLIC_ONLY: u8 = 0;

/// `Shadow` zone mode `1`: confined-capable evaluation.
pub const SHADOW_ZONE_CONFINED: u8 = 1;

/// `ShadowStatus` code `0`: no active branches (`active_mask == 0`).
pub const SHADOW_STATUS_SKIP: u8 = 0;

/// `ShadowStatus` code `1`: single active branch (`active_mask.count_ones() == 1`) succeeded.
pub const SHADOW_STATUS_NOMINAL: u8 = 1;

/// `ShadowStatus` code `2`: multiple active branches converged, or all active branches were masked.
pub const SHADOW_STATUS_EVALUATED: u8 = 2;

/// `ShadowStatus` code `3`: fail-closed fault (`Undefined` or `VETOED` required guard or no legal
/// non-masked winner).
pub const SHADOW_STATUS_UNDEFINED: u8 = 3;

/// `ShadowBranch` flag bit `0`: branch permits bypass (loses tie-break to non-bypass branches).
pub const SHADOW_BRANCH_FLAG_BYPASS_OK: u8 = 1 << 0;

/// `ShadowBranch` flag bit `1`: branch carries confined-plane semantics (rejected in public zone).
pub const SHADOW_BRANCH_FLAG_CONFINED: u8 = 1 << 1;

/// `ShadowBranch` flag bit `2`: branch was vetoed (disqualified; forces `Undefined` if required).
pub const SHADOW_BRANCH_FLAG_VETOED: u8 = 1 << 2;

/// `ShadowBranch` flag bit `3`: branch was masked to `Unobserved` (excluded; cannot combine with
/// `SHADOW_BRANCH_FLAG_VETOED`).
pub const SHADOW_BRANCH_FLAG_MASKED: u8 = 1 << 3;

/// Bitmask of all defined `SHADOW_BRANCH_FLAG_*` bits (`0x0F`; bits `4..=7` reserved).
pub const SHADOW_BRANCH_KNOWN_FLAGS: u8 = SHADOW_BRANCH_FLAG_BYPASS_OK
    | SHADOW_BRANCH_FLAG_CONFINED
    | SHADOW_BRANCH_FLAG_VETOED
    | SHADOW_BRANCH_FLAG_MASKED;

/// Sentinel slot index indicating no shadow branch was selected (`u8::MAX = 0xFF`).
pub const SHADOW_NO_SELECTION: u8 = 0xFF;

/// Number of 64-bit words backing a 256-state `StateMask256` bitset (`4`).
pub const STATE_MASK256_WORDS: usize = NESTING_FANOUT;

/// Right-shift selecting the 64-bit word index inside `StateMask256` (`6`, since `2^6 = 64`).
pub const STATE_MASK256_WORD_SHIFT: usize = 6;

/// Bitmask selecting the intra-word bit position inside `StateMask256` (`63 = 64 - 1`).
pub const STATE_MASK256_BIT_MASK: usize = (u64::BITS as usize) - 1;

/// Exact byte size of `StateMask256` (`4 x 8 = 32` bytes).
pub const STATE_MASK256_BYTES: usize = STATE_MASK256_WORDS * U64_BYTES;

/// Natural byte alignment of `StateMask256` (`8` bytes).
pub const STATE_MASK256_ALIGN: usize = U64_BYTES;

/// Strict preference rank for `Lacuna::Interior` in width-4 `Shadow` tie-breaking (`2`).
pub const SHADOW_PREF_RANK_INTERIOR: u8 = 2;

/// Bit width of one 4-state `Lacuna` or `RejectFilter` lane code (`2`).
pub const LACUNA_LANE_BITS: u8 = 2;

/// Two-bit bitmask isolating one packed `Lacuna` or `RejectFilter` lane (`0x03`).
pub const LACUNA_LANE_MASK: u8 = 0x03;

/// Bit shift of lane `1` inside a packed 8-bit 4-lane byte (`2`).
pub const LACUNA_LANE1_SHIFT: u8 = 2;

/// Bit shift of lane `2` inside a packed 8-bit 4-lane byte (`4`).
pub const LACUNA_LANE2_SHIFT: u8 = 4;

/// Bit shift of lane `3` inside a packed 8-bit 4-lane byte (`6`).
pub const LACUNA_LANE3_SHIFT: u8 = 6;

/// Exhaustive state count of a 4-lane × 2-bit `LacunaRuleTable` or `RejectFilter` (`256`).
pub const LACUNA_TABLE_STATES: usize = 256;

/// Even-bit mask isolating one bit per 2-bit lane pair during popcount structural diff (`0x55`).
pub const LACUNA_PAIR_DIFF_MASK: u8 = 0x55;

/// O(1) bitmask table of constitutionally permitted output `Lacuna` codes indexed by `max_in`:
/// - `0` (Arity-0, 1 state): `{Unobserved}` (`0b0001`)
/// - `1` (pure `Interior`, 15 states): `{Unobserved, Interior, Undefined}` (`0b1011`)
/// - `2` (`Exterior` contact, 65 states): `{Unobserved, Exterior, Undefined}` (`0b1101`)
/// - `3` (any `Undefined`, 175 states): `{Undefined}` (`0b1000`)
pub const LACUNA_CONSTITUTION_ALLOWED_MASKS: [u8; NESTING_FANOUT] =
    [0b0001, 0b1011, 0b1101, 0b1000];

/// Exact byte size of a window-relative `BoundaryPath` POD (`12` bytes).
pub const BOUNDARY_PATH_BYTES: usize = 12;

/// Natural byte alignment of `BoundaryPath` (`2` bytes).
pub const BOUNDARY_PATH_ALIGN: usize = U16_BYTES;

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

/// Fixed element count per scaled signed vector (`ATOMIC_FRAME_BYTES = 64` bytes of `i8`).
pub const VECTOR_LEN: usize = ATOMIC_FRAME_BYTES;

// ===================================================================
// 2B. Generic 64B-Aligned Binary Container & C-ABI Wire Protocol SSOT
// ===================================================================

/// Four-byte ASCII binary container format signature (`b"LMNK"`).
pub const CONTAINER_SIGNATURE_BYTES: [u8; 4] = *b"LMNK";

/// Binary container format signature constant (`0x4B4E_4D4C` = ASCII `"LMNK"` in little-endian).
pub const CONTAINER_SIGNATURE: u32 = u32::from_le_bytes(CONTAINER_SIGNATURE_BYTES);

/// Independent major version of the `LMNK` binary container format (`0`; pre-1.0 draft axis
/// converging monotonically toward `0x0001_0000` at `v1.0.0`).
pub const CONTAINER_FORMAT_VERSION_MAJOR: u32 = 0;

/// Independent minor version of the `LMNK` binary container format (`2`).
pub const CONTAINER_FORMAT_VERSION_MINOR: u32 = 2;

/// Packed `LMNK` binary container format version (`0x0000_0200`, decoupled from C-ABI and crate
/// versions so wire storage formats evolve on their own compatibility axis toward `0x0001_0000`).
pub const CONTAINER_FORMAT_VERSION: u32 =
    (CONTAINER_FORMAT_VERSION_MAJOR << 16) | (CONTAINER_FORMAT_VERSION_MINOR << 8);

/// Domain-neutral core `domain_tag` value (`0`) for `LMNK` container headers.
pub const CONTAINER_DOMAIN_TAG_CORE: u64 = 0;

/// Lower bound of the open fork and companion-application `domain_tag` band
/// (`0x8000_0000_0000_0000..=0xFFFF_FFFF_FFFF_FFFF`).
pub const CONTAINER_DOMAIN_TAG_FORK_MIN: u64 = 0x8000_0000_0000_0000;

/// Fixed byte size of `ContainerHeader` (`ATOMIC_FRAME_BYTES = 64` bytes = 1 cache line).
pub const CONTAINER_HEADER_BYTES: usize = ATOMIC_FRAME_BYTES;

/// Byte span covered by `header_crc32` (`bytes 0..60` before trailing 4-byte CRC32).
pub const CONTAINER_HEADER_CRC_SPAN: usize = CONTAINER_HEADER_BYTES - U32_BYTES;

/// Fixed byte size of each `SectionEntry` (`ATOMIC_OBSERVATION_BYTES = 16` bytes, 4 per 64 B).
pub const SECTION_ENTRY_BYTES: usize = ATOMIC_OBSERVATION_BYTES;

/// Hard alignment boundary for container headers, section tables, and payloads (`64` bytes).
pub const CONTAINER_ALIGN: usize = ATOMIC_FRAME_BYTES;

/// Bitmask for 64-byte alignment rounding (`CONTAINER_ALIGN - 1 = 63`).
pub const CONTAINER_ALIGN_MASK: usize = CONTAINER_ALIGN - 1;

/// Maximum number of sections permitted in one container (`32`).
pub const MAX_CONTAINER_SECTIONS: u16 = 32;

/// Hard upper byte ceiling enforced fail-closed by container parsing (`64 MiB`).
pub const MAX_CONTAINER_BYTES: usize = 64 * 1024 * 1024;

/// Reserved tail bytes inside `ContainerHeader` (`16` bytes, offsets `44..60`).
pub const CONTAINER_RESERVED_LEN: usize = 16;

/// Container flag bit `0`: generic runtime state snapshot (`0x01`).
pub const CONTAINER_FLAG_SNAPSHOT: u32 = 1 << 0;

/// Container flag bit `1`: compiled cache container (`0x02`).
pub const CONTAINER_FLAG_COMPILED_CACHE: u32 = 1 << 1;

/// Container flag bit `2`: portable package container (`0x04`).
pub const CONTAINER_FLAG_PORTABLE_PACKAGE: u32 = 1 << 2;

/// Container flag bit `3`: strictly local/private differential container (`0x08`).
pub const CONTAINER_FLAG_LOCAL: u32 = 1 << 3;

/// Bitmask of all defined `CONTAINER_FLAG_*` bits (`0x0F`; bits `4..=31` reserved).
pub const CONTAINER_KNOWN_FLAGS: u32 = CONTAINER_FLAG_SNAPSHOT
    | CONTAINER_FLAG_COMPILED_CACHE
    | CONTAINER_FLAG_PORTABLE_PACKAGE
    | CONTAINER_FLAG_LOCAL;

/// Container profile ID `1`: local space state capsule (`.lmnkl`).
pub const CONTAINER_PROFILE_STATE: u16 = 1;

/// Container profile ID `2`: disposable compiled calibration cache (`.lmnkc`).
pub const CONTAINER_PROFILE_CACHE: u16 = 2;

/// Container profile ID `3`: deterministic shadow-trace and skeleton replay container.
pub const CONTAINER_PROFILE_TRACE: u16 = 3;

/// Container profile ID `4`: domain-agnostic portable base artifact container (`.lmnkb`).
pub const CONTAINER_PROFILE_BASE: u16 = 4;

/// Lower bound of the open fork-extension container profile range (`0x8000..=0xFFFF`).
pub const CONTAINER_PROFILE_FORK_MIN: u16 = 0x8000;

/// Strict core section namespace upper bound (`0x0000..=0x00FF`).
pub const SECTION_NS_STRICT_MAX: u16 = 0x00FF;

/// Security section namespace lower bound (`0xFF00..=0xFFFF`).
pub const SECTION_NS_SECURITY_MIN: u16 = 0xFF00;

/// Canonical `LMNK` core section ID `1`: serialized `TraceBank` state.
pub const SECTION_KIND_TRACE_BANK: u16 = 1;

/// Canonical `LMNK` core section ID `2`: serialized `BoundBank` state.
pub const SECTION_KIND_BOUND_BANK: u16 = 2;

/// Canonical `LMNK` core section ID `3`: serialized `Lv.1` `KernelState` (`20` bytes LE).
pub const SECTION_KIND_KERNEL_STATE: u16 = 3;

/// Canonical `LMNK` core section ID `4`: policy-neutral artifact provenance record (inside the
/// hash-covered core namespace `0x0000..=0x00FF`).
pub const SECTION_KIND_PROVENANCE: u16 = 4;

/// Reserved security section ID `0xFF01`: cryptographic content hash envelope (`8 B` header +
/// variable-length digest up to `128 B`; `40 B` for BLAKE3).
pub const SECTION_KIND_CONTENT_HASH: u16 = 0xFF01;

/// Reserved security section ID `0xFF02`: cryptographic signature envelope (`8 B` header +
/// variable-length signature up to `4,691 B`; `72 B` for Ed25519).
pub const SECTION_KIND_SIGNATURE: u16 = 0xFF02;

/// Major version of the LiminiKa `0x0000_0B00` C-ABI (`0`).
pub const ABI_VERSION_MAJOR: u32 = 0;

/// Minor version of the LiminiKa `0x0000_0B00` C-ABI (`11`).
pub const ABI_VERSION_MINOR: u32 = 11;

/// Patch version of the LiminiKa `0x0000_0B00` C-ABI (`0`).
pub const ABI_VERSION_PATCH: u32 = 0;

/// Packed hexadecimal C-ABI version (`0x0000_0B00`).
pub const ABI_VERSION_HEX: u32 =
    (ABI_VERSION_MAJOR << 16) | (ABI_VERSION_MINOR << 8) | ABI_VERSION_PATCH;

/// Compatibility mask selecting the major C-ABI version bytes (`0xFFFF_0000`).
pub const ABI_COMPAT_MASK: u32 = 0xFFFF_0000;

const _: () = {
    assert!(ATOMIC_FRAME_BYTES == ATOMIC_OBSERVATION_BYTES * NESTING_FANOUT);
    assert!(SPACE_WINDOW_BYTES == ATOMIC_FRAME_BYTES * NESTING_FANOUT);
    assert!(SPACE_CLUSTER_BYTES == SPACE_WINDOW_BYTES * NESTING_FANOUT);
    assert!(PAGE_GRANULE_BYTES == SPACE_CLUSTER_BYTES * NESTING_FANOUT);
    assert!(SPACE_WINDOW_BYTES == MAX_PORTS * ATOMIC_OBSERVATION_BYTES);
    assert!(SPACE_CLUSTER_BYTES == MAX_PORTS * ATOMIC_FRAME_BYTES);
    assert!(MAX_PORTS == u16::BITS as usize);
    assert!(MAX_LANES == u8::BITS as usize);
    assert!(BOUND_BANK_MAX_AXES == u8::BITS as usize);
    assert!(TRACE_BANK_CAPACITY == MAX_PORTS);
    assert!(MAX_POLICY_CLAUSES == u16::BITS as usize);
    assert!(MAX_TAG_CLAUSES == u8::BITS as usize);
    assert!(CONTAINER_SIGNATURE == 0x4B4E_4D4C);
    assert!(CONTAINER_FORMAT_VERSION == 0x0000_0200);
    assert!(ABI_VERSION_HEX == 0x0000_0B00);
    assert!(CONTAINER_FORMAT_VERSION < 0x0001_0000);
    assert!(ABI_VERSION_HEX < 0x0001_0000);
    assert!(CONTAINER_KNOWN_FLAGS == 0x0F);
    assert!(POLICY_TAG_KNOWN_MASK == 0x3F);
    assert!(RESTRICT_KNOWN_MASK == 0x0F);
    assert!(SECTION_KIND_PROVENANCE <= SECTION_NS_STRICT_MAX);
    assert!(SECTION_KIND_PROVENANCE < SECTION_NS_SECURITY_MIN);
    assert!(MAX_RULES_PER_CELL <= 4);
    assert!(MAX_LAYER_PARENTS <= 4);
    assert!(SLIDING_WINDOW_RADIUS <= 4);
    assert!(MAX_PATH_DEPTH <= 4);
    assert!(MAX_DELTA_DEPTH <= 4);
    assert!(CONTAINER_HEADER_BYTES == ATOMIC_FRAME_BYTES);
    assert!(SECTION_ENTRY_BYTES == ATOMIC_OBSERVATION_BYTES);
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

/// `TensionKind` discriminant `3`: non-veto branch divergence tension (macro multi-space spread).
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
// 4. PolicyTag (8-Bit) & Restriction (4-Bit Active) Masks
// ===================================================================

/// Hazard policy tag bit `0`: member holds confidential data (`0x01`).
pub const POLICY_TAG_SECRET: u8 = 1 << 0;

/// Hazard policy tag bit `1`: member ingests unverified external input (`0x02`).
pub const POLICY_TAG_UNTRUSTED_IN: u8 = 1 << 1;

/// Hazard policy tag bit `2`: member can transmit data outside the space (`0x04`).
pub const POLICY_TAG_EGRESS_SINK: u8 = 1 << 2;

/// Hazard policy tag bit `3`: member performs irreversible mutation (`0x08`).
pub const POLICY_TAG_DESTRUCTIVE: u8 = 1 << 3;

/// Guard policy tag bit `4`: member enforces a host-pinned guard (`0x10`).
pub const POLICY_TAG_PINNED_GUARD: u8 = 1 << 4;

/// Guard policy tag bit `5`: member is confined to local-only execution (`0x20`).
pub const POLICY_TAG_LOCAL_ONLY: u8 = 1 << 5;

/// Complete bitmask of all defined `POLICY_TAG_*` bits (`0x3F`; bits `6..=7` reserved).
pub const POLICY_TAG_KNOWN_MASK: u8 = POLICY_TAG_SECRET
    | POLICY_TAG_UNTRUSTED_IN
    | POLICY_TAG_EGRESS_SINK
    | POLICY_TAG_DESTRUCTIVE
    | POLICY_TAG_PINNED_GUARD
    | POLICY_TAG_LOCAL_ONLY;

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

/// Restriction bit `3`: member is host-pinned and immune to attenuation or rejection (`0x08`).
pub const RESTRICT_PINNED: u8 = 1 << 3;

/// Upward-taintable subset of restriction bits (`LOCAL_ONLY | NO_EGRESS | EPHEMERAL = 0x07`).
pub const RESTRICT_UPWARD_TAINT_MASK: u8 =
    RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS | RESTRICT_EPHEMERAL;

/// Complete bitmask of all defined restriction flags (`0x0F`; bits `4..=7` reserved).
pub const RESTRICT_KNOWN_MASK: u8 = RESTRICT_UPWARD_TAINT_MASK | RESTRICT_PINNED;

// ===================================================================
// 5. PortObservation Flags
// ===================================================================

/// Observation flag bit `0`: signal originated from another space boundary (`0x01`).
pub const PORT_OBS_FLAG_CROSS_SPACE: u8 = 1 << 0;

/// Observation flag bit `1`: terminal fault or `Lacuna::Undefined` observed (`0x02`).
pub const PORT_OBS_FLAG_FAULT: u8 = 1 << 1;

/// Observation flag bit `2`: emitting pulse carried a policy or bound veto (`0x04`).
pub const PORT_OBS_FLAG_VETOED: u8 = 1 << 2;

/// Observation flag bit `3`: emitting pulse carried active junction resolution (`0x08`).
pub const PORT_OBS_FLAG_RESOLVED: u8 = 1 << 3;

/// Observation flag bit `4`: emitting pulse carried non-veto boundary tension (`0x10`).
pub const PORT_OBS_FLAG_CROSS_KIND_TENSION: u8 = 1 << 4;

/// Observation flag bit `5`: signal originated from a `Timeless` domain (`0x20`).
pub const PORT_OBS_FLAG_TIMELESS_SOURCE: u8 = 1 << 5;

/// Observation flag bit `6`: topology view observed macro multi-space competition spread (`0x40`).
pub const PORT_OBS_FLAG_MACRO_SPLIT: u8 = 1 << 6;

/// Bitmask of all defined `PORT_OBS_FLAG_*` bits (`0x7F`; bit `7` reserved).
pub const PORT_OBS_KNOWN_FLAGS: u8 = PORT_OBS_FLAG_CROSS_SPACE
    | PORT_OBS_FLAG_FAULT
    | PORT_OBS_FLAG_VETOED
    | PORT_OBS_FLAG_RESOLVED
    | PORT_OBS_FLAG_CROSS_KIND_TENSION
    | PORT_OBS_FLAG_TIMELESS_SOURCE
    | PORT_OBS_FLAG_MACRO_SPLIT;

// ===================================================================
// 6. BoundaryPulse Codes & Flags
// ===================================================================

/// Bit shift of the 2-bit clearance code inside `BoundaryPulse::state_code` (`2`).
pub const PULSE_STATE_CLEARANCE_SHIFT: u8 = 2;

/// Two-bit mask of the `Lacuna` code inside `BoundaryPulse::state_code` (`0x03`).
pub const PULSE_STATE_LACUNA_MASK: u8 = 0x03;

/// Four-bit mask of all defined `state_code` bits (`0x0F`).
pub const PULSE_STATE_MASK: u8 = 0x0F;

/// Trigger code `0`: nominal step with no special boundary reaction.
pub const PULSE_TRIGGER_NONE: u8 = 0;

/// Trigger code `1`: contact channel projection and junction resolution executed.
pub const PULSE_TRIGGER_JUNCTION_RESOLVED: u8 = 1;

/// Trigger code `2`: residual consumptive energy emitted into the contact lens.
pub const PULSE_TRIGGER_RESIDUAL_EMITTED: u8 = 2;

/// Trigger code `3`: resource bound contracted headroom or blocked irreversible action.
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

/// Pulse flag bit `3`: nominal stationary early-return path completed (`0x0008`).
pub const PULSE_FLAG_NOMINAL_RETURN: u16 = 1 << 3;

/// Pulse flag bit `4`: policy clauses or egress enforcement vetoed candidate wiring (`0x0010`).
pub const PULSE_FLAG_POLICY_VETO: u16 = 1 << 4;

/// Pulse flag bit `5`: physical resource ceiling breached or headroom contracted (`0x0020`).
pub const PULSE_FLAG_BOUND_CEILING: u16 = 1 << 5;

/// Pulse flag bit `6`: junction resolution produced at least one coupling (`0x0040`).
pub const PULSE_FLAG_JUNCTION_ACTIVE: u16 = 1 << 6;

/// Pulse flag bit `7`: residual energy trace emitted in residual mode (`0x0080`).
pub const PULSE_FLAG_RESIDUAL_EMITTED: u16 = 1 << 7;

/// Pulse flag bit `8`: emitting space is configured as a clockless `Timeless` domain (`0x0100`).
pub const PULSE_FLAG_TIMELESS: u16 = 1 << 8;

/// Pulse flag bit `9`: non-veto boundary tension detected during arbitration (`0x0200`).
pub const PULSE_FLAG_CROSS_KIND_TENSION: u16 = 1 << 9;

/// Pulse flag bit `10`: temporal clock drift or age gap observed (`0x0400`).
pub const PULSE_FLAG_CLOCK_DRIFT: u16 = 1 << 10;

/// Pulse flag bit `11`: topology-view telemetry port participated in this step (`0x0800`).
pub const PULSE_FLAG_TOPOLOGY_VIEW: u16 = 1 << 11;

/// Bitmask of all defined `PULSE_FLAG_*` bits (`0x0FFF`; bits `12..=15` reserved).
pub const PULSE_KNOWN_FLAGS: u16 = PULSE_FLAG_OBSERVED
    | PULSE_FLAG_FAULT
    | PULSE_FLAG_EXTERIOR_ALERT
    | PULSE_FLAG_NOMINAL_RETURN
    | PULSE_FLAG_POLICY_VETO
    | PULSE_FLAG_BOUND_CEILING
    | PULSE_FLAG_JUNCTION_ACTIVE
    | PULSE_FLAG_RESIDUAL_EMITTED
    | PULSE_FLAG_TIMELESS
    | PULSE_FLAG_CROSS_KIND_TENSION
    | PULSE_FLAG_CLOCK_DRIFT
    | PULSE_FLAG_TOPOLOGY_VIEW;

/// Bitmask of reserved upper `pulse_flags` bits that must remain zero (`0xF000`).
pub const PULSE_FLAGS_RESERVED_MASK: u16 = !PULSE_KNOWN_FLAGS;

/// Zeroed reserved tail bytes inside the 64-byte `BoundaryPulse` (`16` bytes, offset `48..64`).
pub const PULSE_RESERVED_LEN: usize = 16;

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

/// Exact byte size of `AgeEpochs` (`1` byte, `#[repr(transparent)]` over `u8`).
pub const POD_SIZE_AGE_EPOCHS: usize = 1;

/// Exact byte size of `BoundaryFacet` (`1` byte, `#[repr(transparent)]` over `u8`).
pub(crate) const POD_SIZE_BOUNDARY_FACET: usize = 1;

/// Bitmask isolating a 2-bit `BoundaryFacet` member (`L1`, `L2`, `L3`, or `depth`: `0x03`).
pub(crate) const BOUNDARY_FACET_BITS_MASK: u8 = 0x03;

/// Bit shift of the `L3` sub-facet member inside a packed `BoundaryFacet` byte (`2`).
pub(crate) const BOUNDARY_FACET_L3_SHIFT: u8 = 2;

/// Bit shift of the `L2` sub-facet member inside a packed `BoundaryFacet` byte (`4`).
pub(crate) const BOUNDARY_FACET_L2_SHIFT: u8 = 4;

/// Bit shift of the `L1` root-facet member inside a packed `BoundaryFacet` byte (`6`).
pub(crate) const BOUNDARY_FACET_L1_SHIFT: u8 = 6;

/// Bitmask isolating the `L1` root-facet bits (`bits 6..8`: `0xC0`) for reversible folding.
pub(crate) const BOUNDARY_FACET_ROOT_BITS_MASK: u8 = 0xC0;

/// `BoundaryFacet` root-facet code `0`: Confinement (`L1`).
pub(crate) const BOUNDARY_FACET_L1_CONFINEMENT: u8 = 0;

/// `BoundaryFacet` root-facet code `1`: Integrity (`L1`).
pub(crate) const BOUNDARY_FACET_L1_INTEGRITY: u8 = 1;

/// `BoundaryFacet` root-facet code `2`: Temporal (`L1`).
pub(crate) const BOUNDARY_FACET_L1_TEMPORAL: u8 = 2;

/// `BoundaryFacet` root-facet code `3`: Resource (`L1`).
pub(crate) const BOUNDARY_FACET_L1_RESOURCE: u8 = 3;

/// `BoundaryFacet` depth code `0`: unassigned / none (`0x00` only).
pub(crate) const BOUNDARY_FACET_DEPTH_NONE: u8 = 0;

/// `BoundaryFacet` depth code `1`: `v1.0` known root facet (`L2 == 0 && L3 == 0`).
pub(crate) const BOUNDARY_FACET_DEPTH_ROOT: u8 = 1;

/// `BoundaryFacet` depth code `2`: `v1.1+` forward-compatible L2 sub-facet (`L3 == 0`).
pub(crate) const BOUNDARY_FACET_DEPTH_L2: u8 = 2;

/// `BoundaryFacet` depth code `3`: `v1.1+` forward-compatible L3 sub-facet (all 8 bits active).
pub(crate) const BOUNDARY_FACET_DEPTH_L3: u8 = 3;

/// Bitmask isolating the 4 defined root-facet presence bits in `facet_mask` (`0x0F`).
pub(crate) const BOUNDARY_FACET_MASK_KNOWN: u8 = 0x0F;
