// name: ffi/include/liminika/lmnk_types.h
// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file lmnk_types.h
 * @brief LiminiKa v0.11.0 (`0x00000B00`) minimal zero-alloc C-ABI types, constants, 4-band status
 *        codes, naturally aligned (`<= 8 B`) zero-padding POD layouts, and `lmnk_*_init()` helpers
 *        matching `liminika-ffi` (`substrate/interpretation/ffi/src/types.rs`) 1:1.
 *
 * Portable Wire & Caller-Owned Storage Contract:
 * - Canonical byte order across the C-ABI and `LMNK` container surface is Little-Endian.
 * - All 36 state, observation, pulse, table, filter, shadow, topology, and bank structures are
 *   caller-owned, fixed-capacity PODs with zero implicit padding, zero floating-point members,
 *   zero `void*`, and natural alignment (`<= 8 B`) compatible with standard `malloc`, Python
 *   `ctypes`, C# `P/Invoke`, and Go `cgo` without over-aligned allocator requirements.
 * - All 13 `struct_size`-versioned PODs satisfy `sizeof(T) % 8 == 0`,
 *   `LMNK_ALIGNOF(T) == LMNK_ALIGNOF(uint64_t)`, `0 B` implicit padding, and an 8-byte-aligned
 *   `uint64_t reserved_tail` zero-enforced forward-extension reserve.
 * - Every `reserved` / `reserved_pad` / `reserved_tail` field on every input POD MUST be
 *   zero-initialized (`== 0` enforced fail-closed across the C-ABI boundary); every output POD
 *   zero-fills its reserved bytes.
 * - Versioned parameter and report structs carry a leading `uint32_t struct_size` member
 *   supporting bidirectional Prefix-Compat (`MIN_PREFIX_SIZE..=sizeof(T) + 256` bytes):
 *   - Larger `caller_size > sizeof(T)` inputs must zero-fill trailing bytes beyond `sizeof(T)`;
 *     non-zero tail bytes fail closed with `LMNK_ERR_INVALID_ARGUMENT`.
 *   - Larger `caller_size > sizeof(T)` outputs receive `sizeof(T)` stamped into `struct_size`
 *     with trailing bytes `sizeof(T)..caller_size` zero-filled.
 * - `lmnk_container_section_view_t` is a fixed 24-byte pointer-free descriptor across 32-bit and
 *   64-bit targets; every language slices container payloads via `(offset, payload_len)` on the
 *   caller's verified byte buffer.
 * - Every export is 100% reentrant and thread-safe (zero global mutable state).
 *
 * Canonical 4-State Lacuna Classification:
 * - `0` (`Unobserved`): non-interfering absence of observation
 * - `1` (`Interior`): observed inside the interior deadband
 * - `2` (`Exterior`): observed beyond the interior deadband
 * - `3` (`Undefined`): terminal fault state requiring immediate fail-closed isolation
 */

#ifndef LIMINIKA_LMNK_TYPES_H
#define LIMINIKA_LMNK_TYPES_H

#include "lmnk_config.h"

LMNK_EXTERN_C_BEGIN

/* -------------------------------------------------------------------------- */
/* Version & capability constants                                             */
/* -------------------------------------------------------------------------- */
#define LMNK_ABI_VERSION_MAJOR 0U
#define LMNK_ABI_VERSION_MINOR 11U
#define LMNK_ABI_VERSION_PATCH 0U
#define LMNK_ABI_VERSION_HEX 0x00000B00U
#define LMNK_ABI_COMPAT_MASK 0xFFFF0000U
#define LMNK_ABI_VERSION_STRING "0.11.0"

LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR int
lmnk_abi_is_compatible(uint32_t runtime_hex, uint32_t caller_hex) LMNK_NOEXCEPT {
    return ((runtime_hex & LMNK_ABI_COMPAT_MASK) == (caller_hex & LMNK_ABI_COMPAT_MASK)) &&
           (((runtime_hex & LMNK_ABI_COMPAT_MASK) == 0U)
                ? (((caller_hex >> 8) & 0xFFU) == ((runtime_hex >> 8) & 0xFFU))
                : (((caller_hex >> 8) & 0xFFU) <= ((runtime_hex >> 8) & 0xFFU)));
}

#define LMNK_ABI_IS_COMPATIBLE(runtime_hex, caller_hex) \
    lmnk_abi_is_compatible((runtime_hex), (caller_hex))

#define LMNK_CAP_SWAR_BASELINE (1ULL << 0)
#define LMNK_CAP_SIMD_AVX2 (1ULL << 1)
#define LMNK_CAP_SIMD_NEON (1ULL << 2)
#define LMNK_CAP_SIMD_WASM128 (1ULL << 3)
#define LMNK_CAP_ZERO_ALLOC_CORE (1ULL << 4)
#define LMNK_CAP_ZERO_FLOAT_KERNEL (1ULL << 5)
#define LMNK_CAP_CONTAINER_CRC32 (1ULL << 6)
#define LMNK_CAP_LACUNA_TABLE_64B (1ULL << 7)
#define LMNK_CAP_SHADOW_SELECT (1ULL << 8)

/* -------------------------------------------------------------------------- */
/* Primitive scalar aliases & 4-band status codes                             */
/* -------------------------------------------------------------------------- */
typedef uint64_t lmnk_capability_flags_t;
typedef int32_t lmnk_status_t;

#define LMNK_OK ((lmnk_status_t)0)

/* Band 1: Call / Boundary Errors (-1..-9) */
#define LMNK_ERR_INVALID_ARGUMENT ((lmnk_status_t) - 1)
#define LMNK_ERR_NULL_POINTER ((lmnk_status_t) - 2)
#define LMNK_ERR_ALIGNMENT ((lmnk_status_t) - 3)
#define LMNK_ERR_STRUCT_SIZE ((lmnk_status_t) - 4)
#define LMNK_ERR_BUFFER_TOO_SMALL ((lmnk_status_t) - 5)
#define LMNK_ERR_PANIC_CAUGHT ((lmnk_status_t) - 6)
#define LMNK_ERR_POINTER_OVERLAP ((lmnk_status_t) - 7)

/* Band 2: Domain / State Errors (-10..-19) */
#define LMNK_ERR_INVALID_STATE ((lmnk_status_t) - 10)
#define LMNK_ERR_TOPOLOGY_INVALID ((lmnk_status_t) - 11)
#define LMNK_ERR_CAPACITY_EXHAUSTED ((lmnk_status_t) - 12)
#define LMNK_ERR_NOT_FOUND ((lmnk_status_t) - 13)
#define LMNK_ERR_POLICY_INVALID ((lmnk_status_t) - 14)

/* Band 3: Wire / Container Errors (-20..-29) */
#define LMNK_ERR_VERSION_MISMATCH ((lmnk_status_t) - 20)
#define LMNK_ERR_CONTAINER_CORRUPTED ((lmnk_status_t) - 21)

/* Band 4: Confinement / Security Errors (-30..-39) */
#define LMNK_ERR_LOCAL_CONTAMINATION ((lmnk_status_t) - 30)

#define LMNK_SUCCEEDED(status) ((status) == LMNK_OK)
#define LMNK_FAILED(status) ((status) != LMNK_OK)

/* -------------------------------------------------------------------------- */
/* Structural capacities, fixed-point scales & wire-layout constants          */
/* -------------------------------------------------------------------------- */
#define LMNK_MAX_PORTS 16U
#define LMNK_MAX_LANES 8U
#define LMNK_MAX_POLICY_CLAUSES 16U
#define LMNK_MAX_TAG_CLAUSES 8U
#define LMNK_TRACE_BANK_CAPACITY 16U
#define LMNK_BOUND_BANK_MAX_AXES 8U
#define LMNK_NO_LANE_SELECTED 0xFFU
#define LMNK_NO_SLOT_INDEX 0xFFFFU

#define LMNK_Q7_UNIT 128U
#define LMNK_Q7_MAX 127U
#define LMNK_Q15_UNIT 32768U
#define LMNK_EMA_SHIFT_MAX 6U
#define LMNK_DECAY_SHIFT_MAX 7U
#define LMNK_MIN_OVERLAP_BITS 2U
#define LMNK_FULL_CHANNEL_MASK 0xFFFFU
#define LMNK_FULL_SIG_MASK 0xFFFFFFFFU

/* Four-state Lacuna, RejectFilter, & graded Clearance codes */
#define LMNK_LACUNA_UNOBSERVED 0U
#define LMNK_LACUNA_INTERIOR 1U
#define LMNK_LACUNA_EXTERIOR 2U
#define LMNK_LACUNA_UNDEFINED 3U

#define LMNK_LANES4_ACTIVE_MASK_ALL 0x0FU

#define LMNK_PACK_LANES4(l0, l1, l2, l3)                                        \
    ((uint8_t)((((uint32_t)(l0)) & 0x03U) | ((((uint32_t)(l1)) & 0x03U) << 2) | \
               ((((uint32_t)(l2)) & 0x03U) << 4) | ((((uint32_t)(l3)) & 0x03U) << 6)))

#define LMNK_REJECT_ALLOW 0U
#define LMNK_REJECT_MASK_UNOBSERVED 1U
#define LMNK_REJECT_VETO_UNDEFINED 2U

/* Strict width-4 zone-typed Shadow selector constants */
#define LMNK_SHADOW_MAX_BRANCHES 4U
#define LMNK_SHADOW_ZONE_PUBLIC_ONLY 0U
#define LMNK_SHADOW_ZONE_CONFINED 1U
#define LMNK_SHADOW_STATUS_SKIP 0U
#define LMNK_SHADOW_STATUS_NOMINAL 1U
#define LMNK_SHADOW_STATUS_EVALUATED 2U
#define LMNK_SHADOW_STATUS_UNDEFINED 3U
#define LMNK_SHADOW_BRANCH_FLAG_BYPASS_OK (1U << 0)
#define LMNK_SHADOW_BRANCH_FLAG_CONFINED (1U << 1)
#define LMNK_SHADOW_BRANCH_FLAG_VETOED (1U << 2)
#define LMNK_SHADOW_BRANCH_FLAG_MASKED (1U << 3)
#define LMNK_SHADOW_BRANCH_KNOWN_FLAGS 0x0FU
#define LMNK_SHADOW_NO_SELECTION 0xFFU

#define LMNK_CLEARANCE_NONE 0U
#define LMNK_CLEARANCE_OBSERVED 1U
#define LMNK_CLEARANCE_ACTION 2U
#define LMNK_CLEARANCE_COMMIT 3U

/* BoundaryPulse packed state_code bitfields & unpack helpers */
#define LMNK_PULSE_STATE_LACUNA_MASK 0x03U
#define LMNK_PULSE_STATE_CLEARANCE_SHIFT 2U
#define LMNK_PULSE_STATE_MASK 0x0FU
#define LMNK_PULSE_STATE_LACUNA(code) ((uint8_t)((code) & LMNK_PULSE_STATE_LACUNA_MASK))
#define LMNK_PULSE_STATE_CLEARANCE(code) \
    ((uint8_t)(((code) >> LMNK_PULSE_STATE_CLEARANCE_SHIFT) & LMNK_PULSE_STATE_LACUNA_MASK))

/* Orthogonal TemporalKind & non-veto TensionKind codes */
#define LMNK_TEMPORAL_KIND_TEMPORAL 0U
#define LMNK_TEMPORAL_KIND_TIMELESS 1U

#define LMNK_TENSION_KIND_NONE 0U
#define LMNK_TENSION_KIND_TEMPORAL_TIMELESS 1U
#define LMNK_TENSION_KIND_INTER_TIMELESS 2U
#define LMNK_TENSION_KIND_BRANCH_DIVERGENCE 3U
#define LMNK_TENSION_KIND_CLOCK_DRIFT 4U
#define LMNK_TENSION_KIND_UNOBSERVED_GAP 5U

/* PolicyTag (bits 0..=5 active, 6..=7 reserved) & Restriction (bits 0..=3 active, 4..=7 rsv) */
#define LMNK_POLICY_TAG_SECRET (1U << 0)
#define LMNK_POLICY_TAG_UNTRUSTED_IN (1U << 1)
#define LMNK_POLICY_TAG_EGRESS_SINK (1U << 2)
#define LMNK_POLICY_TAG_DESTRUCTIVE (1U << 3)
#define LMNK_POLICY_TAG_PINNED_GUARD (1U << 4)
#define LMNK_POLICY_TAG_LOCAL_ONLY (1U << 5)
#define LMNK_POLICY_TAG_KNOWN_MASK 0x3FU
#define LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD \
    (LMNK_POLICY_TAG_SECRET | LMNK_POLICY_TAG_UNTRUSTED_IN | LMNK_POLICY_TAG_EGRESS_SINK)

#define LMNK_RESTRICT_LOCAL_ONLY (1U << 0)
#define LMNK_RESTRICT_NO_EGRESS (1U << 1)
#define LMNK_RESTRICT_EPHEMERAL (1U << 2)
#define LMNK_RESTRICT_PINNED (1U << 3)
#define LMNK_RESTRICT_UPWARD_TAINT_MASK \
    (LMNK_RESTRICT_LOCAL_ONLY | LMNK_RESTRICT_NO_EGRESS | LMNK_RESTRICT_EPHEMERAL)
#define LMNK_RESTRICT_KNOWN_MASK 0x0FU

/* PortObservation & BoundaryPulse flags/codes */
#define LMNK_PORT_OBS_FLAG_CROSS_SPACE (1U << 0)
#define LMNK_PORT_OBS_FLAG_FAULT (1U << 1)
#define LMNK_PORT_OBS_FLAG_VETOED (1U << 2)
#define LMNK_PORT_OBS_FLAG_RESOLVED (1U << 3)
#define LMNK_PORT_OBS_FLAG_CROSS_KIND_TENSION (1U << 4)
#define LMNK_PORT_OBS_FLAG_TIMELESS_SOURCE (1U << 5)
#define LMNK_PORT_OBS_FLAG_MACRO_SPLIT (1U << 6)
#define LMNK_PORT_OBS_KNOWN_FLAGS 0x7FU

#define LMNK_PULSE_TRIGGER_NONE 0U
#define LMNK_PULSE_TRIGGER_JUNCTION_RESOLVED 1U
#define LMNK_PULSE_TRIGGER_RESIDUAL_EMITTED 2U
#define LMNK_PULSE_TRIGGER_BOUND_CONTRACTED 3U
#define LMNK_PULSE_TRIGGER_POLICY_VETO 4U
#define LMNK_PULSE_TRIGGER_FAULT 5U

#define LMNK_PULSE_FLAG_OBSERVED (1U << 0)
#define LMNK_PULSE_FLAG_FAULT (1U << 1)
#define LMNK_PULSE_FLAG_EXTERIOR_ALERT (1U << 2)
#define LMNK_PULSE_FLAG_NOMINAL_RETURN (1U << 3)
#define LMNK_PULSE_FLAG_POLICY_VETO (1U << 4)
#define LMNK_PULSE_FLAG_BOUND_CEILING (1U << 5)
#define LMNK_PULSE_FLAG_JUNCTION_ACTIVE (1U << 6)
#define LMNK_PULSE_FLAG_RESIDUAL_EMITTED (1U << 7)
#define LMNK_PULSE_FLAG_TIMELESS (1U << 8)
#define LMNK_PULSE_FLAG_CROSS_KIND_TENSION (1U << 9)
#define LMNK_PULSE_FLAG_CLOCK_DRIFT (1U << 10)
#define LMNK_PULSE_FLAG_TOPOLOGY_VIEW (1U << 11)
#define LMNK_PULSE_KNOWN_FLAGS 0x0FFFU

/* Topology, port role, lane, kernel mode & decision flags */
#define LMNK_TOPOLOGY_FLAG_ALLOW_BYPASS (1U << 0)
#define LMNK_TOPOLOGY_FLAG_TIMELESS (1U << 1)

#define LMNK_PORT_ROLE_ANCHOR (1U << 0)
#define LMNK_PORT_ROLE_SUBSPACE (1U << 1)
#define LMNK_PORT_ROLE_RESIDUAL (1U << 2)
#define LMNK_PORT_ROLE_TEMPORAL (1U << 3)
#define LMNK_PORT_ROLE_TIMELESS (1U << 4)
#define LMNK_PORT_ROLE_TOPOLOGY_VIEW (1U << 5)

#define LMNK_LANE_FLAG_BYPASS_OK (1U << 0)
#define LMNK_LANE_FLAG_EGRESS_PATH (1U << 1)

#define LMNK_DECISION_FLAG_EARLY_NOMINAL_RETURN (1U << 0)
#define LMNK_DECISION_FLAG_TURN_TAINT_VETOED (1U << 1)
#define LMNK_DECISION_FLAG_BYPASS_OK (1U << 2)

#define LMNK_KERNEL_MODE_STRICT 0U
#define LMNK_KERNEL_MODE_RESIDUAL 1U

#define LMNK_BOUND_FLAG_CEILING (1U << 0)
#define LMNK_BOUND_FLAG_FLOOR (1U << 1)
#define LMNK_BOUND_FLAG_FAULT (1U << 2)

#define LMNK_TRACE_SLOT_FLAG_OCCUPIED (1U << 0)

/* State-bank operation tags */
#define LMNK_TRACE_OP_INIT 0U
#define LMNK_TRACE_OP_DEPOSIT 1U
#define LMNK_TRACE_OP_RECALL 2U
#define LMNK_TRACE_OP_DECAY 3U

#define LMNK_BOUND_OP_INIT 0U
#define LMNK_BOUND_OP_OBSERVE 1U

/* LMNK (0x0000_0200) binary container constants (independent of C-ABI version) */
#define LMNK_CONTAINER_SIGNATURE 0x4B4E4D4CU /* "LMNK" in Little-Endian ASCII */
#define LMNK_CONTAINER_FORMAT_VERSION_MAJOR 0U
#define LMNK_CONTAINER_FORMAT_VERSION_MINOR 2U
#define LMNK_CONTAINER_FORMAT_VERSION 0x00000200U
#define LMNK_CONTAINER_HEADER_BYTES 64U
#define LMNK_SECTION_ENTRY_BYTES 16U
#define LMNK_MAX_CONTAINER_SECTIONS 32U
#define LMNK_MAX_CONTAINER_BYTES (64U * 1024U * 1024U)

#define LMNK_CONTAINER_PROFILE_STATE 1U
#define LMNK_CONTAINER_PROFILE_CACHE 2U
#define LMNK_CONTAINER_PROFILE_TRACE 3U
#define LMNK_CONTAINER_PROFILE_BASE 4U
#define LMNK_CONTAINER_PROFILE_FORK_MIN 0x8000U

#define LMNK_CONTAINER_FLAG_SNAPSHOT (1U << 0)
#define LMNK_CONTAINER_FLAG_COMPILED_CACHE (1U << 1)
#define LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE (1U << 2)
#define LMNK_CONTAINER_FLAG_LOCAL (1U << 3)
#define LMNK_CONTAINER_KNOWN_FLAGS 0x0FU

#define LMNK_SECTION_TRACE_BANK 1U
#define LMNK_SECTION_BOUND_BANK 2U
#define LMNK_SECTION_KERNEL_STATE 3U
#define LMNK_SECTION_PROVENANCE 4U
#define LMNK_SECTION_CONTENT_HASH 0xFF01U
#define LMNK_SECTION_SIGNATURE 0xFF02U

/* -------------------------------------------------------------------------- */
/* Lv.0 / Lv.1 / Lv.2 Wire POD Structures (natural align <= 8 B, 1:1 parity)  */
/* -------------------------------------------------------------------------- */

typedef struct lmnk_policy_clause {
    uint16_t watch_mask;
    uint16_t bad_pattern;
} lmnk_policy_clause_t;

typedef struct lmnk_tag_clause {
    uint8_t watch_mask;
    uint8_t bad_pattern;
} lmnk_tag_clause_t;

typedef struct lmnk_scope_frame {
    uint16_t focal_mask;
    uint16_t read_mask;
    uint16_t write_mask;
    uint16_t reserved;
} lmnk_scope_frame_t;

typedef struct lmnk_port_observation {
    uint32_t locality_sig;
    uint16_t pressure_q15;
    uint16_t reserved;
    uint8_t lacuna_code;
    uint8_t policy_tag;
    uint8_t restrict_mask;
    uint8_t conflict_q7;
    uint8_t deficit_q7;
    uint8_t confidence_q7;
    uint8_t obs_flags;
    uint8_t age_epochs;
} lmnk_port_observation_t;

typedef struct lmnk_boundary_pulse {
    uint32_t epoch_id;
    uint32_t locality_sig;
    uint32_t parent_delta_epochs;
    uint16_t source_port_mask;
    uint16_t selected_port_mask;
    uint16_t dropped_port_mask;
    uint16_t vetoed_clause_mask;
    uint16_t egress_blocked_mask;
    uint16_t pressure_q15;
    int16_t pressure_delta_q15;
    uint16_t pulse_flags;
    uint16_t tension_port_mask;
    uint16_t space_tag;
    uint8_t active_lane_mask;
    uint8_t primary_lane;
    uint8_t tag_violation_mask;
    uint8_t active_tag_mask;
    uint8_t taint_restrict_mask;
    uint8_t state_code;
    uint8_t trigger_code;
    uint8_t headroom_q7;
    uint8_t deficit_q7;
    uint8_t conflict_q7;
    uint8_t residual_q7;
    uint8_t verified_link_count;
    uint8_t budget_remaining;
    uint8_t confidence_q7;
    uint8_t tension_q7;
    uint8_t tension_kind;
    uint8_t reserved[16];
} lmnk_boundary_pulse_t;

typedef struct lmnk_lacuna_rule_table {
    uint8_t packed[64];
} lmnk_lacuna_rule_table_t;

typedef struct lmnk_reject_filter {
    uint8_t packed[64];
} lmnk_reject_filter_t;

typedef struct lmnk_port_spec {
    uint8_t policy_tag;
    uint8_t restrict_mask;
    uint8_t role_flags;
    uint8_t reserved;
} lmnk_port_spec_t;

typedef struct lmnk_lane_spec {
    uint16_t port_mask;
    uint16_t required_mask;
    uint8_t base_priority_q7;
    uint8_t lane_flags;
    uint8_t reserved[2];
} lmnk_lane_spec_t;

typedef struct lmnk_space_topology {
    uint16_t valid_port_mask;
    uint16_t pinned_port_mask;
    uint8_t port_count;
    uint8_t lane_count;
    uint8_t flags;
    uint8_t reserved;
    lmnk_port_spec_t ports[LMNK_MAX_PORTS];
    lmnk_lane_spec_t lanes[LMNK_MAX_LANES];
    lmnk_policy_clause_t policy_clauses[LMNK_MAX_POLICY_CLAUSES];
    lmnk_tag_clause_t tag_clauses[LMNK_MAX_TAG_CLAUSES];
} lmnk_space_topology_t;

typedef struct lmnk_physical_bound_spec {
    uint16_t ceiling_q15;
    uint16_t floor_q15;
    uint8_t ema_shift;
    uint8_t recovery_q7;
    uint8_t min_headroom_q7;
    uint8_t reserved;
} lmnk_physical_bound_spec_t;

typedef struct lmnk_resource_bound {
    uint16_t baseline_q15;
    uint8_t headroom_q7;
    uint8_t deficit_q7;
    uint8_t status_flags;
    uint8_t reserved[3];
} lmnk_resource_bound_t;

typedef struct lmnk_energy_trace {
    uint8_t level_q7;
    uint8_t floor_q7;
    uint8_t deposit_count;
    uint8_t emit_count;
} lmnk_energy_trace_t;

typedef struct lmnk_kernel_state {
    uint32_t epoch_id;
    lmnk_resource_bound_t resource_bound;
    lmnk_energy_trace_t residual_trace;
    uint8_t reserved[4];
} lmnk_kernel_state_t;

typedef struct lmnk_residual_policy {
    uint8_t mode;
    uint8_t decay_shift;
    uint8_t emit_cost_q7;
    uint8_t floor_q7;
} lmnk_residual_policy_t;

typedef struct lmnk_contact_lens {
    uint32_t reference_sig;
    uint32_t sig_band_mask;
    uint16_t channel_mask;
    uint8_t accept_roles;
    uint8_t forbid_roles;
    uint8_t accept_tags;
    uint8_t forbid_tags;
    uint8_t lens_flags;
    uint8_t reserved;
} lmnk_contact_lens_t;

typedef struct lmnk_junction_policy {
    lmnk_tag_clause_t tag_clauses[LMNK_MAX_TAG_CLAUSES];
} lmnk_junction_policy_t;

typedef struct lmnk_trace_slot {
    uint32_t id;
    uint32_t locality_sig;
    lmnk_energy_trace_t trace;
    uint8_t policy_tag;
    uint8_t restrict_mask;
    uint8_t age_epochs;
    uint8_t flags;
} lmnk_trace_slot_t;

typedef struct lmnk_bound_summary {
    uint8_t min_headroom_q7;
    uint8_t max_deficit_q7;
    uint8_t bottleneck_axis;
    uint8_t any_ceiling_or_fault;
    uint8_t permit_irreversible;
    uint8_t reserved[3];
} lmnk_bound_summary_t;

/* -------------------------------------------------------------------------- */
/* Versioned FFI Parameter, State-Bank & Report Structures (natural align)    */
/* -------------------------------------------------------------------------- */

typedef struct lmnk_abi_info {
    uint32_t struct_size;
    uint32_t abi_version_hex;
    lmnk_capability_flags_t capability_flags;
    uint32_t container_signature;
    uint32_t container_version_hex;
    uint32_t size_port_observation;
    uint32_t size_boundary_pulse;
    uint32_t size_space_topology;
    uint32_t size_kernel_state;
    uint32_t size_trace_bank;
    uint32_t size_bound_bank;
    uint32_t size_rule_table;
    uint32_t size_bound_summary;
    uint64_t reserved_tail;
} lmnk_abi_info_t;

typedef struct lmnk_kernel_policy {
    uint32_t struct_size;
    lmnk_physical_bound_spec_t bound_spec;
    lmnk_residual_policy_t residual;
    lmnk_contact_lens_t contact_lens;
    lmnk_junction_policy_t junction_policy;
    uint8_t step_budget_limit;
    uint8_t reserved[7];
    uint64_t reserved_tail;
} lmnk_kernel_policy_t;

typedef struct lmnk_kernel_step_params {
    uint32_t struct_size;
    lmnk_scope_frame_t scope;
    lmnk_port_observation_t observations[LMNK_MAX_PORTS];
    uint16_t load_sample_q15;
    uint8_t external_fault;
    uint8_t reserved;
    uint8_t lane_scores_q7[LMNK_MAX_LANES];
    uint64_t reserved_tail;
} lmnk_kernel_step_params_t;

typedef struct lmnk_kernel_step_decision {
    uint32_t struct_size;
    uint16_t resolved_port_mask;
    uint16_t dropped_port_mask;
    uint16_t egress_blocked_mask;
    uint16_t candidate_mask;
    uint8_t primary_lane;
    uint8_t active_lane_mask;
    uint8_t decision_flags;
    uint8_t emitted_residual_q7;
    uint8_t budget_remaining;
    uint8_t junction_link_count;
    uint8_t junction_vetoed_pairs;
    uint8_t action_clearance_count;
    uint8_t commit_clearance_count;
    uint8_t reserved[3];
    uint64_t reserved_tail;
} lmnk_kernel_step_decision_t;

typedef struct lmnk_public_eval_params {
    uint32_t struct_size;
    uint32_t locality_sig;
    uint16_t pressure_q15;
    uint16_t load_sample_q15;
    uint8_t raw_lanes4;
    uint8_t policy_tag;
    uint8_t restrict_mask;
    uint8_t conflict_q7;
    uint8_t deficit_q7;
    uint8_t confidence_q7;
    uint8_t external_fault;
    uint8_t active_mask;
    uint8_t reserved[4];
    uint64_t reserved_tail;
} lmnk_public_eval_params_t;

typedef struct lmnk_trace_bank {
    lmnk_trace_slot_t slots[LMNK_TRACE_BANK_CAPACITY];
} lmnk_trace_bank_t;

typedef struct lmnk_trace_bank_step_params {
    uint32_t struct_size;
    uint32_t op;
    uint32_t id;
    uint32_t locality_sig;
    uint32_t sig_band_mask;
    uint8_t policy_tag;
    uint8_t restrict_mask;
    uint8_t amount_q7;
    uint8_t floor_q7;
    uint8_t threshold_q7;
    uint8_t emit_cost_q7;
    uint8_t decay_shift;
    uint8_t forbid_tags;
    uint8_t forbid_restrict;
    uint8_t reserved[3];
    uint64_t reserved_tail;
} lmnk_trace_bank_step_params_t;

typedef struct lmnk_trace_bank_step_result {
    uint32_t struct_size;
    uint32_t id;
    uint16_t slot_index;
    uint16_t active_count;
    uint16_t pinned_count;
    uint16_t reclaimed_count;
    uint8_t found;
    uint8_t emitted_q7;
    uint8_t matched_bands;
    uint8_t policy_tag;
    uint8_t restrict_mask;
    uint8_t reserved[3];
    uint64_t reserved_tail;
} lmnk_trace_bank_step_result_t;

typedef struct lmnk_bound_bank {
    uint8_t axis_count;
    uint8_t reserved[3];
    lmnk_physical_bound_spec_t specs[LMNK_BOUND_BANK_MAX_AXES];
    lmnk_resource_bound_t bounds[LMNK_BOUND_BANK_MAX_AXES];
} lmnk_bound_bank_t;

typedef struct lmnk_bound_bank_observe_params {
    uint32_t struct_size;
    uint32_t op;
    uint8_t axis_count;
    uint8_t reserved[3];
    lmnk_physical_bound_spec_t specs[LMNK_BOUND_BANK_MAX_AXES];
    uint16_t samples_q15[LMNK_BOUND_BANK_MAX_AXES];
    uint8_t fault_mask;
    uint8_t reserved_pad[3];
    uint64_t reserved_tail;
} lmnk_bound_bank_observe_params_t;

typedef struct lmnk_section_input {
    const uint8_t* payload;
    size_t payload_len;
    uint16_t kind;
    uint16_t flags;
    uint32_t reserved;
} lmnk_section_input_t;

typedef struct lmnk_container_write_params {
    uint32_t struct_size;
    uint32_t container_flags;
    uint32_t topology_crc32;
    uint16_t profile_kind;
    uint16_t format_minor;
    uint64_t domain_tag;
    uint64_t reserved_tail;
} lmnk_container_write_params_t;

typedef struct lmnk_container_verify_report {
    uint32_t struct_size;
    uint32_t signature;
    uint32_t version;
    uint32_t topology_crc32;
    uint32_t container_flags;
    uint16_t profile_kind;
    uint16_t format_minor;
    uint64_t total_size;
    uint64_t domain_tag;
    uint32_t header_crc32;
    uint32_t section_table_crc32;
    uint16_t section_count;
    uint8_t is_local;
    uint8_t is_portable;
    uint8_t reserved[4];
    uint64_t reserved_tail;
} lmnk_container_verify_report_t;

typedef struct lmnk_container_section_view {
    uint32_t struct_size;
    uint16_t kind;
    uint16_t flags;
    uint32_t offset;
    uint32_t payload_len;
    uint64_t reserved_tail;
} lmnk_container_section_view_t;

typedef struct lmnk_shadow_branch {
    uint8_t lacuna;
    uint8_t flags;
    uint16_t reserved;
    uint32_t cost;
    uint32_t branch_tag;
    uint32_t reserved_tail;
} lmnk_shadow_branch_t;

typedef struct lmnk_shadow_select_params {
    uint32_t struct_size;
    uint8_t zone_mode;
    uint8_t active_mask;
    uint8_t required_mask;
    uint8_t flags;
    lmnk_shadow_branch_t branches[LMNK_SHADOW_MAX_BRANCHES];
    uint64_t reserved_tail;
} lmnk_shadow_select_params_t;

typedef struct lmnk_shadow_verdict {
    uint32_t struct_size;
    uint8_t status;
    uint8_t outcome_lacuna;
    uint8_t selected_slot;
    uint8_t why_rejected_mask;
    uint32_t selected_cost;
    uint32_t selected_branch_tag;
    uint64_t reserved_tail;
} lmnk_shadow_verdict_t;

/* -------------------------------------------------------------------------- */
/* Zero-initialized `struct_size` constructor helpers (all 13 versioned PODs) */
/* -------------------------------------------------------------------------- */

LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR lmnk_abi_info_t lmnk_abi_info_init(void)
    LMNK_NOEXCEPT {
#if defined(__cplusplus)
    lmnk_abi_info_t out{};
#else
    lmnk_abi_info_t out = {0};
#endif
    out.struct_size = (uint32_t)sizeof(out);
    return out;
}

LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR lmnk_kernel_policy_t lmnk_kernel_policy_init(void)
    LMNK_NOEXCEPT {
#if defined(__cplusplus)
    lmnk_kernel_policy_t out{};
#else
    lmnk_kernel_policy_t out = {0};
#endif
    out.struct_size = (uint32_t)sizeof(out);
    return out;
}

LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR lmnk_kernel_step_params_t
lmnk_kernel_step_params_init(void) LMNK_NOEXCEPT {
#if defined(__cplusplus)
    lmnk_kernel_step_params_t out{};
#else
    lmnk_kernel_step_params_t out = {0};
#endif
    out.struct_size = (uint32_t)sizeof(out);
    return out;
}

LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR lmnk_kernel_step_decision_t
lmnk_kernel_step_decision_init(void) LMNK_NOEXCEPT {
#if defined(__cplusplus)
    lmnk_kernel_step_decision_t out{};
#else
    lmnk_kernel_step_decision_t out = {0};
#endif
    out.struct_size = (uint32_t)sizeof(out);
    return out;
}

LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR lmnk_public_eval_params_t
lmnk_public_eval_params_init(void) LMNK_NOEXCEPT {
#if defined(__cplusplus)
    lmnk_public_eval_params_t out{};
#else
    lmnk_public_eval_params_t out = {0};
#endif
    out.struct_size = (uint32_t)sizeof(out);
    return out;
}

LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR lmnk_trace_bank_step_params_t
lmnk_trace_bank_step_params_init(void) LMNK_NOEXCEPT {
#if defined(__cplusplus)
    lmnk_trace_bank_step_params_t out{};
#else
    lmnk_trace_bank_step_params_t out = {0};
#endif
    out.struct_size = (uint32_t)sizeof(out);
    return out;
}

LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR lmnk_trace_bank_step_result_t
lmnk_trace_bank_step_result_init(void) LMNK_NOEXCEPT {
#if defined(__cplusplus)
    lmnk_trace_bank_step_result_t out{};
#else
    lmnk_trace_bank_step_result_t out = {0};
#endif
    out.struct_size = (uint32_t)sizeof(out);
    return out;
}

LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR lmnk_bound_bank_observe_params_t
lmnk_bound_bank_observe_params_init(void) LMNK_NOEXCEPT {
#if defined(__cplusplus)
    lmnk_bound_bank_observe_params_t out{};
#else
    lmnk_bound_bank_observe_params_t out = {0};
#endif
    out.struct_size = (uint32_t)sizeof(out);
    return out;
}

LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR lmnk_container_write_params_t
lmnk_container_write_params_init(void) LMNK_NOEXCEPT {
#if defined(__cplusplus)
    lmnk_container_write_params_t out{};
#else
    lmnk_container_write_params_t out = {0};
#endif
    out.struct_size = (uint32_t)sizeof(out);
    return out;
}

LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR lmnk_container_verify_report_t
lmnk_container_verify_report_init(void) LMNK_NOEXCEPT {
#if defined(__cplusplus)
    lmnk_container_verify_report_t out{};
#else
    lmnk_container_verify_report_t out = {0};
#endif
    out.struct_size = (uint32_t)sizeof(out);
    return out;
}

LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR lmnk_container_section_view_t
lmnk_container_section_view_init(void) LMNK_NOEXCEPT {
#if defined(__cplusplus)
    lmnk_container_section_view_t out{};
#else
    lmnk_container_section_view_t out = {0};
#endif
    out.struct_size = (uint32_t)sizeof(out);
    return out;
}

LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR lmnk_shadow_select_params_t
lmnk_shadow_select_params_init(void) LMNK_NOEXCEPT {
#if defined(__cplusplus)
    lmnk_shadow_select_params_t out{};
#else
    lmnk_shadow_select_params_t out = {0};
#endif
    out.struct_size = (uint32_t)sizeof(out);
    return out;
}

LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR lmnk_shadow_verdict_t lmnk_shadow_verdict_init(void)
    LMNK_NOEXCEPT {
#if defined(__cplusplus)
    lmnk_shadow_verdict_t out{};
#else
    lmnk_shadow_verdict_t out = {0};
#endif
    out.struct_size = (uint32_t)sizeof(out);
    return out;
}

/* -------------------------------------------------------------------------- */
/* Compile-time size & natural alignment assertions (1:1 Rust, all 36 PODs)   */
/* -------------------------------------------------------------------------- */
LMNK_STATIC_ASSERT(sizeof(lmnk_policy_clause_t) == 4U, "lmnk_policy_clause_t must be 4 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_policy_clause_t) == 2U,
                   "lmnk_policy_clause_t must be 2-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_tag_clause_t) == 2U, "lmnk_tag_clause_t must be 2 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_tag_clause_t) == 1U,
                   "lmnk_tag_clause_t must be 1-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_scope_frame_t) == 8U, "lmnk_scope_frame_t must be 8 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_scope_frame_t) == 2U,
                   "lmnk_scope_frame_t must be 2-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_port_observation_t) == 16U,
                   "lmnk_port_observation_t must be 16 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_port_observation_t) == 4U,
                   "lmnk_port_observation_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_boundary_pulse_t) == 64U, "lmnk_boundary_pulse_t must be 64 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_boundary_pulse_t) == 4U,
                   "lmnk_boundary_pulse_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_lacuna_rule_table_t) == 64U,
                   "lmnk_lacuna_rule_table_t must be 64 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_lacuna_rule_table_t) == 1U,
                   "lmnk_lacuna_rule_table_t must be 1-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_reject_filter_t) == 64U, "lmnk_reject_filter_t must be 64 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_reject_filter_t) == 1U,
                   "lmnk_reject_filter_t must be 1-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_port_spec_t) == 4U, "lmnk_port_spec_t must be 4 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_port_spec_t) == 1U, "lmnk_port_spec_t must be 1-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_lane_spec_t) == 8U, "lmnk_lane_spec_t must be 8 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_lane_spec_t) == 2U, "lmnk_lane_spec_t must be 2-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_space_topology_t) == 216U,
                   "lmnk_space_topology_t must be 216 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_space_topology_t) == 2U,
                   "lmnk_space_topology_t must be 2-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_physical_bound_spec_t) == 8U,
                   "lmnk_physical_bound_spec_t must be 8 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_physical_bound_spec_t) == 2U,
                   "lmnk_physical_bound_spec_t must be 2-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_resource_bound_t) == 8U, "lmnk_resource_bound_t must be 8 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_resource_bound_t) == 2U,
                   "lmnk_resource_bound_t must be 2-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_energy_trace_t) == 4U, "lmnk_energy_trace_t must be 4 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_energy_trace_t) == 1U,
                   "lmnk_energy_trace_t must be 1-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_kernel_state_t) == 20U, "lmnk_kernel_state_t must be 20 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_kernel_state_t) == 4U,
                   "lmnk_kernel_state_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_residual_policy_t) == 4U, "lmnk_residual_policy_t must be 4 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_residual_policy_t) == 1U,
                   "lmnk_residual_policy_t must be 1-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_contact_lens_t) == 16U, "lmnk_contact_lens_t must be 16 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_contact_lens_t) == 4U,
                   "lmnk_contact_lens_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_junction_policy_t) == 16U,
                   "lmnk_junction_policy_t must be 16 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_junction_policy_t) == 1U,
                   "lmnk_junction_policy_t must be 1-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_trace_slot_t) == 16U, "lmnk_trace_slot_t must be 16 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_trace_slot_t) == 4U,
                   "lmnk_trace_slot_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_bound_summary_t) == 8U, "lmnk_bound_summary_t must be 8 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_bound_summary_t) == 1U,
                   "lmnk_bound_summary_t must be 1-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_trace_bank_t) == 256U, "lmnk_trace_bank_t must be 256 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_trace_bank_t) == 4U,
                   "lmnk_trace_bank_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_bound_bank_t) == 132U, "lmnk_bound_bank_t must be 132 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_bound_bank_t) == 2U,
                   "lmnk_bound_bank_t must be 2-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_section_input_t) == sizeof(const uint8_t*) + sizeof(size_t) + 8U,
                   "lmnk_section_input_t must have zero implicit padding");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_section_input_t) == LMNK_ALIGNOF(const uint8_t*),
                   "lmnk_section_input_t must be pointer-aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_shadow_branch_t) == 16U, "lmnk_shadow_branch_t must be 16 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_shadow_branch_t) == 4U,
                   "lmnk_shadow_branch_t must be 4-byte aligned");

/* All 13 versioned PODs: size % 8 == 0 and natural alignof(uint64_t). */
LMNK_STATIC_ASSERT(sizeof(lmnk_abi_info_t) == 64U, "lmnk_abi_info_t must be 64 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_abi_info_t) == LMNK_ALIGNOF(uint64_t),
                   "lmnk_abi_info_t must match alignof(uint64_t)");
LMNK_STATIC_ASSERT(sizeof(lmnk_kernel_policy_t) == 64U, "lmnk_kernel_policy_t must be 64 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_kernel_policy_t) == LMNK_ALIGNOF(uint64_t),
                   "lmnk_kernel_policy_t must match alignof(uint64_t)");
LMNK_STATIC_ASSERT(sizeof(lmnk_kernel_step_params_t) == 288U,
                   "lmnk_kernel_step_params_t must be 288 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_kernel_step_params_t) == LMNK_ALIGNOF(uint64_t),
                   "lmnk_kernel_step_params_t must match alignof(uint64_t)");
LMNK_STATIC_ASSERT(sizeof(lmnk_kernel_step_decision_t) == 32U,
                   "lmnk_kernel_step_decision_t must be 32 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_kernel_step_decision_t) == LMNK_ALIGNOF(uint64_t),
                   "lmnk_kernel_step_decision_t must match alignof(uint64_t)");
LMNK_STATIC_ASSERT(sizeof(lmnk_public_eval_params_t) == 32U,
                   "lmnk_public_eval_params_t must be 32 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_public_eval_params_t) == LMNK_ALIGNOF(uint64_t),
                   "lmnk_public_eval_params_t must match alignof(uint64_t)");
LMNK_STATIC_ASSERT(sizeof(lmnk_trace_bank_step_params_t) == 40U,
                   "lmnk_trace_bank_step_params_t must be 40 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_trace_bank_step_params_t) == LMNK_ALIGNOF(uint64_t),
                   "lmnk_trace_bank_step_params_t must match alignof(uint64_t)");
LMNK_STATIC_ASSERT(sizeof(lmnk_trace_bank_step_result_t) == 32U,
                   "lmnk_trace_bank_step_result_t must be 32 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_trace_bank_step_result_t) == LMNK_ALIGNOF(uint64_t),
                   "lmnk_trace_bank_step_result_t must match alignof(uint64_t)");
LMNK_STATIC_ASSERT(sizeof(lmnk_bound_bank_observe_params_t) == 104U,
                   "lmnk_bound_bank_observe_params_t must be 104 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_bound_bank_observe_params_t) == LMNK_ALIGNOF(uint64_t),
                   "lmnk_bound_bank_observe_params_t must match alignof(uint64_t)");
LMNK_STATIC_ASSERT(sizeof(lmnk_container_write_params_t) == 32U,
                   "lmnk_container_write_params_t must be 32 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_container_write_params_t) == LMNK_ALIGNOF(uint64_t),
                   "lmnk_container_write_params_t must match alignof(uint64_t)");
LMNK_STATIC_ASSERT(sizeof(lmnk_container_verify_report_t) == 64U,
                   "lmnk_container_verify_report_t must be 64 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_container_verify_report_t) == LMNK_ALIGNOF(uint64_t),
                   "lmnk_container_verify_report_t must match alignof(uint64_t)");
LMNK_STATIC_ASSERT(sizeof(lmnk_container_section_view_t) == 24U,
                   "lmnk_container_section_view_t must be 24 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_container_section_view_t) == LMNK_ALIGNOF(uint64_t),
                   "lmnk_container_section_view_t must match alignof(uint64_t)");
LMNK_STATIC_ASSERT(sizeof(lmnk_shadow_select_params_t) == 80U,
                   "lmnk_shadow_select_params_t must be 80 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_shadow_select_params_t) == LMNK_ALIGNOF(uint64_t),
                   "lmnk_shadow_select_params_t must match alignof(uint64_t)");
LMNK_STATIC_ASSERT(sizeof(lmnk_shadow_verdict_t) == 24U, "lmnk_shadow_verdict_t must be 24 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_shadow_verdict_t) == LMNK_ALIGNOF(uint64_t),
                   "lmnk_shadow_verdict_t must match alignof(uint64_t)");

LMNK_EXTERN_C_END

#endif /* LIMINIKA_LMNK_TYPES_H */
