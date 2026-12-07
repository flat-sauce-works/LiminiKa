// name: ffi/include/liminika/lmnk_types.h
// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file lmnk_types.h
 * @brief LiminiKa v0.8.0 (`0x00000800`) minimal zero-alloc C-ABI types, constants, status codes,
 *        and zero-padding POD layouts matching `liminika-ffi` (`crates/ffi/src/types.rs`) 1:1.
 *
 * Portable Wire & Caller-Owned Storage Contract:
 * - Canonical byte order across the C-ABI and `LMNK` container surface is Little-Endian.
 * - All state, observation, pulse, topology, bank, and composer structures are caller-owned,
 *   fixed-capacity PODs with zero implicit padding, zero floating-point members, and zero `void*`.
 * - Versioned parameter and report structs carry a leading `uint32_t struct_size` member validated
 *   fail-closed across the C-ABI boundary.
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

#include <stddef.h>
#include <stdint.h>

LMNK_EXTERN_C_BEGIN

/* -------------------------------------------------------------------------- */
/* Version & capability constants                                             */
/* -------------------------------------------------------------------------- */
#define LMNK_ABI_VERSION_MAJOR 0U
#define LMNK_ABI_VERSION_MINOR 8U
#define LMNK_ABI_VERSION_PATCH 0U
#define LMNK_ABI_VERSION_HEX 0x00000800U
#define LMNK_ABI_COMPAT_MASK 0xFFFFFF00U
#define LMNK_ABI_COMPAT_VERSION_HEX (LMNK_ABI_VERSION_HEX & LMNK_ABI_COMPAT_MASK)
#define LMNK_ABI_VERSION_STRING "0.8.0"

#define LMNK_CAP_SWAR_BASELINE (1ULL << 0)
#define LMNK_CAP_SIMD_AVX2 (1ULL << 1)
#define LMNK_CAP_SIMD_NEON (1ULL << 2)
#define LMNK_CAP_SIMD_WASM128 (1ULL << 3)
#define LMNK_CAP_ZERO_ALLOC_CORE (1ULL << 4)
#define LMNK_CAP_ZERO_FLOAT_KERNEL (1ULL << 5)
#define LMNK_CAP_CONTAINER_V07_BLAKE3 (1ULL << 6)

/* -------------------------------------------------------------------------- */
/* Primitive scalar aliases & status codes                                    */
/* -------------------------------------------------------------------------- */
typedef int8_t lmnk_q7_t;
typedef uint64_t lmnk_capability_flags_t;
typedef int32_t lmnk_status_t;

#define LMNK_OK ((lmnk_status_t)0)
#define LMNK_ERR_INVALID_ARGUMENT ((lmnk_status_t) - 1)
#define LMNK_ERR_BUFFER_TOO_SMALL ((lmnk_status_t) - 3)
#define LMNK_ERR_PANIC_CAUGHT ((lmnk_status_t) - 4)
#define LMNK_ERR_NULL_POINTER ((lmnk_status_t) - 5)
#define LMNK_ERR_INVALID_STATE ((lmnk_status_t) - 6)
#define LMNK_ERR_VERSION_MISMATCH ((lmnk_status_t) - 7)
#define LMNK_ERR_ALIGNMENT ((lmnk_status_t) - 8)
#define LMNK_ERR_CAPACITY_EXHAUSTED ((lmnk_status_t) - 10)
#define LMNK_ERR_NOT_FOUND ((lmnk_status_t) - 20)
#define LMNK_ERR_CONTAINER_CORRUPTED ((lmnk_status_t) - 50)
#define LMNK_ERR_TOPOLOGY_INVALID ((lmnk_status_t) - 52)
#define LMNK_ERR_EGRESS_BLOCKED ((lmnk_status_t) - 101)
#define LMNK_ERR_LOCAL_CONTAMINATION ((lmnk_status_t) - 102)
#define LMNK_ERR_STRUCT_SIZE ((lmnk_status_t) - 110)

#define LMNK_SUCCEEDED(status) ((status) == LMNK_OK)
#define LMNK_FAILED(status) ((status) != LMNK_OK)

/* -------------------------------------------------------------------------- */
/* Structural capacities, fixed-point scales & wire-layout constants          */
/* -------------------------------------------------------------------------- */
#define LMNK_MAX_PORTS 16U
#define LMNK_MAX_LANES 8U
#define LMNK_MAX_ENSEMBLE_K 4U
#define LMNK_MAX_POLICY_CLAUSES 16U
#define LMNK_MAX_TAG_CLAUSES 8U
#define LMNK_VECTOR_LEN 64U
#define LMNK_TRACE_BANK_CAPACITY 16U
#define LMNK_BOUND_BANK_MAX_AXES 8U
#define LMNK_HORIZON_MAP_CAPACITY 16U
#define LMNK_NO_LANE_SELECTED 0xFFU

#define LMNK_Q7_UNIT 128U
#define LMNK_Q7_MAX 127U
#define LMNK_Q15_UNIT 32768U
#define LMNK_MIN_OVERLAP_BITS 2U
#define LMNK_FULL_CHANNEL_MASK 0xFFFFU
#define LMNK_FULL_SIG_MASK 0xFFFFFFFFU

/* Four-state Lacuna & graded Clearance codes */
#define LMNK_LACUNA_UNOBSERVED 0U
#define LMNK_LACUNA_INTERIOR 1U
#define LMNK_LACUNA_EXTERIOR 2U
#define LMNK_LACUNA_UNDEFINED 3U

#define LMNK_CLEARANCE_NONE 0U
#define LMNK_CLEARANCE_OBSERVED 1U
#define LMNK_CLEARANCE_ACTION 2U
#define LMNK_CLEARANCE_COMMIT 3U

/* Orthogonal TemporalKind & non-veto TensionKind codes */
#define LMNK_TEMPORAL_KIND_TEMPORAL 0U
#define LMNK_TEMPORAL_KIND_TIMELESS 1U

#define LMNK_TENSION_KIND_NONE 0U
#define LMNK_TENSION_KIND_TEMPORAL_TIMELESS 1U
#define LMNK_TENSION_KIND_INTER_TIMELESS 2U
#define LMNK_TENSION_KIND_BRANCH_DIVERGENCE 3U
#define LMNK_TENSION_KIND_CLOCK_DRIFT 4U
#define LMNK_TENSION_KIND_UNOBSERVED_GAP 5U

/* PolicyTag (8-bit) & Restriction (5-bit) bitmasks */
#define LMNK_POLICY_TAG_SECRET (1U << 0)
#define LMNK_POLICY_TAG_UNTRUSTED_IN (1U << 1)
#define LMNK_POLICY_TAG_EGRESS_SINK (1U << 2)
#define LMNK_POLICY_TAG_DESTRUCTIVE (1U << 3)
#define LMNK_POLICY_TAG_APPROVAL_GATE (1U << 4)
#define LMNK_POLICY_TAG_SANDBOX_ISOLATED (1U << 5)
#define LMNK_POLICY_TAG_PINNED_GUARD (1U << 6)
#define LMNK_POLICY_TAG_LOCAL_ONLY (1U << 7)
#define LMNK_POLICY_TAG_TAINTED_EGRESS_TRIAD \
    (LMNK_POLICY_TAG_SECRET | LMNK_POLICY_TAG_UNTRUSTED_IN | LMNK_POLICY_TAG_EGRESS_SINK)

#define LMNK_RESTRICT_LOCAL_ONLY (1U << 0)
#define LMNK_RESTRICT_NO_EGRESS (1U << 1)
#define LMNK_RESTRICT_EPHEMERAL (1U << 2)
#define LMNK_RESTRICT_IMMUTABLE (1U << 3)
#define LMNK_RESTRICT_PINNED (1U << 4)
#define LMNK_RESTRICT_UPWARD_TAINT_MASK \
    (LMNK_RESTRICT_LOCAL_ONLY | LMNK_RESTRICT_NO_EGRESS | LMNK_RESTRICT_EPHEMERAL)
#define LMNK_RESTRICT_KNOWN_MASK 0x1FU

/* ScopeFrame, PortObservation & BoundaryPulse flags/codes */
#define LMNK_SCOPE_FLAG_STRICT_READ_WRITE (1U << 0)

#define LMNK_PORT_OBS_FLAG_CROSS_SPACE (1U << 0)
#define LMNK_PORT_OBS_FLAG_FAULT (1U << 1)
#define LMNK_PORT_OBS_FLAG_VETOED (1U << 2)
#define LMNK_PORT_OBS_FLAG_RESOLVED (1U << 3)
#define LMNK_PORT_OBS_FLAG_CROSS_KIND_TENSION (1U << 4)
#define LMNK_PORT_OBS_FLAG_TIMELESS_SOURCE (1U << 5)
#define LMNK_PORT_OBS_FLAG_ENSEMBLE_SPLIT (1U << 6)
#define LMNK_PORT_OBS_KNOWN_FLAGS 0x7FU

#define LMNK_PULSE_TRIGGER_NONE 0U
#define LMNK_PULSE_TRIGGER_SEAM_RESOLVED 1U
#define LMNK_PULSE_TRIGGER_RESIDUAL_ECHO 2U
#define LMNK_PULSE_TRIGGER_BOUND_CONTRACTED 3U
#define LMNK_PULSE_TRIGGER_POLICY_VETO 4U
#define LMNK_PULSE_TRIGGER_FAULT 5U

#define LMNK_PULSE_FLAG_OBSERVED (1U << 0)
#define LMNK_PULSE_FLAG_FAULT (1U << 1)
#define LMNK_PULSE_FLAG_EXTERIOR_ALERT (1U << 2)
#define LMNK_PULSE_FLAG_CALM_RETURN (1U << 3)
#define LMNK_PULSE_FLAG_POLICY_VETO (1U << 4)
#define LMNK_PULSE_FLAG_BOUND_WALL (1U << 5)
#define LMNK_PULSE_FLAG_SEAM_ACTIVE (1U << 6)
#define LMNK_PULSE_FLAG_RESIDUAL_EMITTED (1U << 7)
#define LMNK_PULSE_FLAG_TIMELESS_DOMAIN (1U << 8)
#define LMNK_PULSE_FLAG_CROSS_KIND_TENSION (1U << 9)
#define LMNK_PULSE_FLAG_ENSEMBLE_SPLIT (1U << 10)
#define LMNK_PULSE_FLAG_CLOCK_DRIFT (1U << 11)
#define LMNK_PULSE_FLAG_TOPOLOGY_VIEW (1U << 12)
#define LMNK_PULSE_KNOWN_FLAGS 0x1FFFU

/* Topology, port role, lane, kernel mode, lens, decision & seam polarity flags */
#define LMNK_TOPOLOGY_FLAG_ALLOW_ZOOM (1U << 0)
#define LMNK_TOPOLOGY_FLAG_ALLOW_BYPASS (1U << 1)
#define LMNK_TOPOLOGY_FLAG_TIMELESS (1U << 2)

#define LMNK_PORT_ROLE_ANCHOR (1U << 0)
#define LMNK_PORT_ROLE_HYPOTHESIS (1U << 1)
#define LMNK_PORT_ROLE_SUBSPACE (1U << 2)
#define LMNK_PORT_ROLE_READ_ONLY (1U << 3)
#define LMNK_PORT_ROLE_RESIDUAL (1U << 4)
#define LMNK_PORT_ROLE_TEMPORAL (1U << 5)
#define LMNK_PORT_ROLE_TIMELESS (1U << 6)
#define LMNK_PORT_ROLE_TOPOLOGY_VIEW (1U << 7)

#define LMNK_LANE_FLAG_SPECULATIVE (1U << 0)
#define LMNK_LANE_FLAG_BYPASS_OK (1U << 1)
#define LMNK_LANE_FLAG_EGRESS_PATH (1U << 2)

#define LMNK_DECISION_FLAG_EARLY_CALM_RETURN (1U << 0)
#define LMNK_DECISION_FLAG_TURN_TAINT_VETOED (1U << 1)
#define LMNK_DECISION_FLAG_UNION_VETOED (1U << 2)
#define LMNK_DECISION_FLAG_BYPASS_OK (1U << 3)

#define LMNK_KERNEL_MODE_STRICT 0U
#define LMNK_KERNEL_MODE_ECHO 1U

#define LMNK_BOUND_FLAG_WALL (1U << 0)
#define LMNK_BOUND_FLAG_FLOOR (1U << 1)
#define LMNK_BOUND_FLAG_FAULT (1U << 2)

#define LMNK_LENS_FLAG_STAMP_RESIDUAL (1U << 0)
#define LMNK_LENS_FLAG_EXTERIOR_AS_PREDICTED (1U << 1)

#define LMNK_SEAM_POLARITY_EMPTY 0U
#define LMNK_SEAM_POLARITY_ACTUAL 1U
#define LMNK_SEAM_POLARITY_PREDICTED 2U

#define LMNK_SEAM_MATCH_FLAG_CROSS_KIND (1U << 0)
#define LMNK_SEAM_MATCH_FLAG_TIMELESS_LEFT (1U << 1)
#define LMNK_SEAM_MATCH_FLAG_TIMELESS_RIGHT (1U << 2)

#define LMNK_TRACE_SLOT_FLAG_OCCUPIED (1U << 0)

/* State-bank operation tags */
#define LMNK_TRACE_OP_INIT 0U
#define LMNK_TRACE_OP_DEPOSIT 1U
#define LMNK_TRACE_OP_RECALL 2U
#define LMNK_TRACE_OP_EVAPORATE 3U

#define LMNK_BOUND_OP_INIT 0U
#define LMNK_BOUND_OP_OBSERVE 1U

#define LMNK_HORIZON_OP_INIT 0U
#define LMNK_HORIZON_OP_RETAIN 1U
#define LMNK_HORIZON_OP_PROBE 2U
#define LMNK_HORIZON_OP_DECAY 3U

/* LMNK 0x0000_0700 generic binary container constants */
#define LMNK_CONTAINER_MAGIC 0x4B4E4D4CU /* "LMNK" in Little-Endian ASCII */
#define LMNK_CONTAINER_VERSION_V07 0x00000700U
#define LMNK_CONTAINER_HEADER_BYTES 64U
#define LMNK_SECTION_ENTRY_BYTES 16U
#define LMNK_MAX_CONTAINER_SECTIONS 32U
#define LMNK_MAX_CONTAINER_BYTES (64U * 1024U * 1024U)

#define LMNK_CONTAINER_FLAG_SNAPSHOT (1U << 0)
#define LMNK_CONTAINER_FLAG_COMPILED_CACHE (1U << 1)
#define LMNK_CONTAINER_FLAG_PORTABLE_PACKAGE (1U << 2)
#define LMNK_CONTAINER_FLAG_IMMUTABLE (1U << 3)
#define LMNK_CONTAINER_FLAG_LOCAL (1U << 4)
#define LMNK_CONTAINER_KNOWN_FLAGS 0x1FU

#define LMNK_SECTION_TRACE_BANK 1U
#define LMNK_SECTION_BOUND_BANK 2U
#define LMNK_SECTION_HORIZON_MAP 3U
#define LMNK_SECTION_TOPOLOGY 4U
#define LMNK_SECTION_VECTOR_BANK 5U
#define LMNK_SECTION_KERNEL_STATE 6U
#define LMNK_SECTION_CONTENT_HASH 0xFF01U
#define LMNK_SECTION_SIGNATURE 0xFF02U
#define LMNK_SECTION_BLAKE3_DIGEST 0xFF03U

/* -------------------------------------------------------------------------- */
/* Lv.0 / Lv.1 / Lv.2 Wire POD Structures (1:1 Rust repr(C) parity)           */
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
    uint16_t flags;
} lmnk_scope_frame_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_port_observation {
    LMNK_ALIGN_MEMBER(4) uint32_t locality_sig;
    uint16_t pressure_q15;
    uint16_t source_epoch_low16;
    uint8_t lacuna_code;
    uint8_t policy_tag;
    uint8_t restrict_mask;
    uint8_t conflict_q7;
    uint8_t deficit_q7;
    uint8_t confidence_q7;
    uint8_t obs_flags;
    uint8_t age_epochs;
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_port_observation lmnk_port_observation_t;

struct LMNK_ALIGN_PREFIX(64) lmnk_boundary_pulse {
    LMNK_ALIGN_MEMBER(64) uint32_t epoch_id;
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
    uint16_t domain_tag;
    uint8_t active_lane_mask;
    uint8_t primary_lane;
    uint8_t ensemble_k;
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
    uint8_t bridged_link_count;
    uint8_t latent_echo_count;
    uint8_t budget_remaining;
    uint8_t confidence_q7;
    uint8_t tension_q7;
    uint8_t tension_kind;
    uint8_t ensemble_spread_q7;
    uint8_t reserved[12];
} LMNK_ALIGN_SUFFIX(64);
typedef struct lmnk_boundary_pulse lmnk_boundary_pulse_t;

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
    uint8_t breach_streak;
    uint8_t status_flags;
    uint8_t reserved[2];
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
    uint16_t prev_active_mask;
    uint16_t reserved;
} lmnk_kernel_state_t;

typedef struct lmnk_resonance_policy {
    uint8_t mode;
    uint8_t decay_shift;
    uint8_t emit_cost_q7;
    uint8_t floor_q7;
} lmnk_resonance_policy_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_contact_lens {
    LMNK_ALIGN_MEMBER(4) uint32_t reference_sig;
    uint32_t sig_band_mask;
    uint16_t channel_mask;
    uint8_t accept_roles;
    uint8_t forbid_roles;
    uint8_t accept_tags;
    uint8_t forbid_tags;
    uint8_t lens_flags;
    uint8_t reserved;
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_contact_lens lmnk_contact_lens_t;

typedef struct lmnk_seam_policy {
    lmnk_tag_clause_t tag_clauses[LMNK_MAX_TAG_CLAUSES];
} lmnk_seam_policy_t;

typedef struct lmnk_cut_shape {
    uint16_t channel_mask;
    uint16_t required_mask;
    uint8_t min_overlap_bits;
    uint8_t reserved[3];
} lmnk_cut_shape_t;

typedef struct lmnk_cut_face_raw {
    uint16_t channel_id;
    uint8_t polarity;
    uint8_t depth;
    lmnk_cut_shape_t shape;
    uint8_t policy_tag;
    uint8_t restrict_mask;
    uint8_t energy_q7;
    uint8_t temporal_kind;
    uint32_t source_sig;
} lmnk_cut_face_raw_t;

typedef struct lmnk_seam_match_info {
    uint16_t left_channel;
    uint16_t right_channel;
    uint16_t overlap_mask;
    uint8_t combined_tags;
    uint8_t combined_restrict;
    uint8_t overlap_bits;
    uint8_t link_energy_q7;
    uint8_t max_depth;
    uint8_t match_flags;
    uint32_t shared_sig;
} lmnk_seam_match_info_t;

struct LMNK_ALIGN_PREFIX(64) lmnk_composed_vector64 {
    LMNK_ALIGN_MEMBER(64) lmnk_q7_t q7[LMNK_VECTOR_LEN];
    int16_t q15[LMNK_VECTOR_LEN];
} LMNK_ALIGN_SUFFIX(64);
typedef struct lmnk_composed_vector64 lmnk_composed_vector64_t;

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
    uint8_t any_wall_or_fault;
    uint8_t permit_irreversible;
    uint8_t reserved[3];
} lmnk_bound_summary_t;

struct LMNK_ALIGN_PREFIX(64) lmnk_container_header {
    LMNK_ALIGN_MEMBER(64) uint32_t magic;
    uint32_t version;
    uint32_t topology_crc32;
    uint32_t container_flags;
    uint64_t total_size;
    uint64_t timestamp_epoch_sec;
    uint32_t section_table_offset;
    uint16_t section_count;
    uint16_t header_size;
    uint8_t reserved_future[20];
    uint32_t header_crc32;
} LMNK_ALIGN_SUFFIX(64);
typedef struct lmnk_container_header lmnk_container_header_t;

struct LMNK_ALIGN_PREFIX(16) lmnk_section_entry {
    LMNK_ALIGN_MEMBER(16) uint16_t kind;
    uint16_t flags;
    uint32_t offset;
    uint32_t length;
    uint32_t payload_crc32;
} LMNK_ALIGN_SUFFIX(16);
typedef struct lmnk_section_entry lmnk_section_entry_t;

/* -------------------------------------------------------------------------- */
/* Versioned FFI Parameter, State-Bank & Report Structures                    */
/* -------------------------------------------------------------------------- */

struct LMNK_ALIGN_PREFIX(8) lmnk_abi_info {
    LMNK_ALIGN_MEMBER(8) uint32_t struct_size;
    uint32_t abi_version_hex;
    lmnk_capability_flags_t capability_flags;
    uint32_t container_magic;
    uint32_t container_version_hex;
    uint32_t size_port_observation;
    uint32_t size_boundary_pulse;
    uint32_t size_space_topology;
    uint32_t size_kernel_state;
    uint32_t size_composed_vector64;
    uint32_t size_trace_bank;
    uint32_t size_bound_bank;
    uint32_t size_horizon_map;
    uint32_t reserved[2];
} LMNK_ALIGN_SUFFIX(8);
typedef struct lmnk_abi_info lmnk_abi_info_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_kernel_policy {
    LMNK_ALIGN_MEMBER(4) uint32_t struct_size;
    lmnk_physical_bound_spec_t bound_spec;
    lmnk_resonance_policy_t resonance;
    lmnk_contact_lens_t contact_lens;
    lmnk_seam_policy_t seam_policy;
    uint8_t step_budget_limit;
    uint8_t max_k;
    uint8_t reserved[2];
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_kernel_policy lmnk_kernel_policy_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_kernel_step_params {
    LMNK_ALIGN_MEMBER(4) uint32_t struct_size;
    lmnk_scope_frame_t scope;
    lmnk_port_observation_t observations[LMNK_MAX_PORTS];
    uint16_t load_sample_q15;
    uint8_t external_fault;
    uint8_t reserved;
    uint8_t lane_scores_q7[LMNK_MAX_LANES];
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_kernel_step_params lmnk_kernel_step_params_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_kernel_step_decision {
    LMNK_ALIGN_MEMBER(4) uint32_t struct_size;
    uint16_t resolved_port_mask;
    uint16_t dropped_port_mask;
    uint16_t egress_blocked_mask;
    uint16_t candidate_mask;
    uint8_t lane_weights_q7[LMNK_MAX_LANES];
    uint8_t primary_lane;
    uint8_t active_lane_mask;
    uint8_t ensemble_k;
    uint8_t target_k;
    uint8_t decision_flags;
    uint8_t emitted_residual_q7;
    uint8_t budget_remaining;
    uint8_t seam_link_count;
    uint8_t seam_vetoed_pairs;
    uint8_t action_clearance_count;
    uint8_t commit_clearance_count;
    uint8_t reserved;
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_kernel_step_decision lmnk_kernel_step_decision_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_compose_slots_params {
    LMNK_ALIGN_MEMBER(4) uint32_t struct_size;
    uint8_t weights_q7[LMNK_MAX_PORTS];
    uint16_t source_mask;
    uint16_t pull_mask;
    uint16_t reject_mask;
    uint8_t slot_count;
    uint8_t global_scale_q7;
    uint8_t reserved[4];
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_compose_slots_params lmnk_compose_slots_params_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_trace_bank {
    LMNK_ALIGN_MEMBER(4) lmnk_trace_slot_t slots[LMNK_TRACE_BANK_CAPACITY];
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_trace_bank lmnk_trace_bank_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_trace_bank_step_params {
    LMNK_ALIGN_MEMBER(4) uint32_t struct_size;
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
    uint8_t reserved[5];
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_trace_bank_step_params lmnk_trace_bank_step_params_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_trace_bank_step_result {
    LMNK_ALIGN_MEMBER(4) uint32_t struct_size;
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
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_trace_bank_step_result lmnk_trace_bank_step_result_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_bound_bank {
    LMNK_ALIGN_MEMBER(4) uint8_t axis_count;
    uint8_t reserved[3];
    lmnk_physical_bound_spec_t specs[LMNK_BOUND_BANK_MAX_AXES];
    lmnk_resource_bound_t bounds[LMNK_BOUND_BANK_MAX_AXES];
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_bound_bank lmnk_bound_bank_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_bound_bank_observe_params {
    LMNK_ALIGN_MEMBER(4) uint32_t struct_size;
    uint32_t op;
    uint8_t axis_count;
    uint8_t reserved[3];
    lmnk_physical_bound_spec_t specs[LMNK_BOUND_BANK_MAX_AXES];
    uint16_t samples_q15[LMNK_BOUND_BANK_MAX_AXES];
    uint8_t fault_mask;
    uint8_t reserved_tail[3];
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_bound_bank_observe_params lmnk_bound_bank_observe_params_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_horizon_slot {
    LMNK_ALIGN_MEMBER(4) lmnk_cut_face_raw_t face;
    lmnk_energy_trace_t trace;
    uint32_t born_epoch;
    uint8_t occupied;
    uint8_t reserved[3];
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_horizon_slot lmnk_horizon_slot_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_horizon_map {
    LMNK_ALIGN_MEMBER(4) lmnk_horizon_slot_t slots[LMNK_HORIZON_MAP_CAPACITY];
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_horizon_map lmnk_horizon_map_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_horizon_map_step_params {
    LMNK_ALIGN_MEMBER(4) uint32_t struct_size;
    uint32_t op;
    uint32_t epoch_id;
    lmnk_cut_face_raw_t face;
    lmnk_seam_policy_t seam_policy;
    uint8_t decay_shift;
    uint8_t reserved[3];
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_horizon_map_step_params lmnk_horizon_map_step_params_t;

struct LMNK_ALIGN_PREFIX(4) lmnk_horizon_map_step_result {
    LMNK_ALIGN_MEMBER(4) uint32_t struct_size;
    lmnk_seam_match_info_t match_info;
    uint32_t born_epoch;
    uint16_t active_count;
    uint16_t reaped_count;
    uint8_t found;
    uint8_t retained;
    uint8_t remaining_energy_q7;
    uint8_t reserved;
} LMNK_ALIGN_SUFFIX(4);
typedef struct lmnk_horizon_map_step_result lmnk_horizon_map_step_result_t;

typedef struct lmnk_section_input {
    const uint8_t* payload;
    size_t payload_len;
    uint16_t kind;
    uint16_t flags;
    uint32_t reserved;
} lmnk_section_input_t;

struct LMNK_ALIGN_PREFIX(8) lmnk_container_write_params {
    LMNK_ALIGN_MEMBER(8) uint32_t struct_size;
    uint32_t container_flags;
    uint32_t topology_crc32;
    uint32_t reserved;
    uint64_t timestamp_epoch_sec;
} LMNK_ALIGN_SUFFIX(8);
typedef struct lmnk_container_write_params lmnk_container_write_params_t;

struct LMNK_ALIGN_PREFIX(8) lmnk_container_verify_report {
    LMNK_ALIGN_MEMBER(8) uint32_t struct_size;
    uint32_t magic;
    uint32_t version;
    uint32_t topology_crc32;
    uint32_t container_flags;
    uint32_t section_table_offset;
    uint64_t total_size;
    uint64_t timestamp_epoch_sec;
    uint32_t header_crc32;
    uint16_t section_count;
    uint16_t header_size;
    uint8_t is_local;
    uint8_t is_portable;
    uint8_t reserved[14];
} LMNK_ALIGN_SUFFIX(8);
typedef struct lmnk_container_verify_report lmnk_container_verify_report_t;

typedef struct lmnk_container_section_view {
    uint32_t struct_size;
    uint16_t kind;
    uint16_t flags;
    uint32_t offset;
    uint32_t length;
    uint32_t payload_crc32;
    uint32_t reserved;
    const uint8_t* payload_ptr;
    size_t payload_len;
} lmnk_container_section_view_t;

/* -------------------------------------------------------------------------- */
/* Compile-time size & alignment assertions (1:1 Rust parity, all 41 PODs)    */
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
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_boundary_pulse_t) == 64U,
                   "lmnk_boundary_pulse_t must be 64-byte aligned");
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
LMNK_STATIC_ASSERT(sizeof(lmnk_resonance_policy_t) == 4U,
                   "lmnk_resonance_policy_t must be 4 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_resonance_policy_t) == 1U,
                   "lmnk_resonance_policy_t must be 1-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_contact_lens_t) == 16U, "lmnk_contact_lens_t must be 16 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_contact_lens_t) == 4U,
                   "lmnk_contact_lens_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_seam_policy_t) == 16U, "lmnk_seam_policy_t must be 16 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_seam_policy_t) == 1U,
                   "lmnk_seam_policy_t must be 1-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_cut_shape_t) == 8U, "lmnk_cut_shape_t must be 8 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_cut_shape_t) == 2U, "lmnk_cut_shape_t must be 2-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_cut_face_raw_t) == 20U, "lmnk_cut_face_raw_t must be 20 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_cut_face_raw_t) == 4U,
                   "lmnk_cut_face_raw_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_seam_match_info_t) == 16U,
                   "lmnk_seam_match_info_t must be 16 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_seam_match_info_t) == 4U,
                   "lmnk_seam_match_info_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_composed_vector64_t) == 192U,
                   "lmnk_composed_vector64_t must be 192 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_composed_vector64_t) == 64U,
                   "lmnk_composed_vector64_t must be 64-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_trace_slot_t) == 16U, "lmnk_trace_slot_t must be 16 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_trace_slot_t) == 4U,
                   "lmnk_trace_slot_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_bound_summary_t) == 8U, "lmnk_bound_summary_t must be 8 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_bound_summary_t) == 1U,
                   "lmnk_bound_summary_t must be 1-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_container_header_t) == 64U,
                   "lmnk_container_header_t must be 64 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_container_header_t) == 64U,
                   "lmnk_container_header_t must be 64-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_section_entry_t) == 16U, "lmnk_section_entry_t must be 16 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_section_entry_t) == 16U,
                   "lmnk_section_entry_t must be 16-byte aligned");

LMNK_STATIC_ASSERT(sizeof(lmnk_abi_info_t) == 64U, "lmnk_abi_info_t must be 64 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_abi_info_t) == 8U, "lmnk_abi_info_t must be 8-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_kernel_policy_t) == 52U, "lmnk_kernel_policy_t must be 52 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_kernel_policy_t) == 4U,
                   "lmnk_kernel_policy_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_kernel_step_params_t) == 280U,
                   "lmnk_kernel_step_params_t must be 280 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_kernel_step_params_t) == 4U,
                   "lmnk_kernel_step_params_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_kernel_step_decision_t) == 32U,
                   "lmnk_kernel_step_decision_t must be 32 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_kernel_step_decision_t) == 4U,
                   "lmnk_kernel_step_decision_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_compose_slots_params_t) == 32U,
                   "lmnk_compose_slots_params_t must be 32 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_compose_slots_params_t) == 4U,
                   "lmnk_compose_slots_params_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_trace_bank_t) == 256U, "lmnk_trace_bank_t must be 256 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_trace_bank_t) == 4U,
                   "lmnk_trace_bank_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_trace_bank_step_params_t) == 32U,
                   "lmnk_trace_bank_step_params_t must be 32 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_trace_bank_step_params_t) == 4U,
                   "lmnk_trace_bank_step_params_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_trace_bank_step_result_t) == 24U,
                   "lmnk_trace_bank_step_result_t must be 24 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_trace_bank_step_result_t) == 4U,
                   "lmnk_trace_bank_step_result_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_bound_bank_t) == 132U, "lmnk_bound_bank_t must be 132 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_bound_bank_t) == 4U,
                   "lmnk_bound_bank_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_bound_bank_observe_params_t) == 96U,
                   "lmnk_bound_bank_observe_params_t must be 96 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_bound_bank_observe_params_t) == 4U,
                   "lmnk_bound_bank_observe_params_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_horizon_slot_t) == 32U, "lmnk_horizon_slot_t must be 32 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_horizon_slot_t) == 4U,
                   "lmnk_horizon_slot_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_horizon_map_t) == 512U, "lmnk_horizon_map_t must be 512 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_horizon_map_t) == 4U,
                   "lmnk_horizon_map_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_horizon_map_step_params_t) == 52U,
                   "lmnk_horizon_map_step_params_t must be 52 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_horizon_map_step_params_t) == 4U,
                   "lmnk_horizon_map_step_params_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_horizon_map_step_result_t) == 32U,
                   "lmnk_horizon_map_step_result_t must be 32 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_horizon_map_step_result_t) == 4U,
                   "lmnk_horizon_map_step_result_t must be 4-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_container_write_params_t) == 24U,
                   "lmnk_container_write_params_t must be 24 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_container_write_params_t) == 8U,
                   "lmnk_container_write_params_t must be 8-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_container_verify_report_t) == 64U,
                   "lmnk_container_verify_report_t must be 64 bytes");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_container_verify_report_t) == 8U,
                   "lmnk_container_verify_report_t must be 8-byte aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_section_input_t) == sizeof(const uint8_t*) + sizeof(size_t) + 8U,
                   "lmnk_section_input_t must have zero implicit padding");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_section_input_t) == LMNK_ALIGNOF(const uint8_t*),
                   "lmnk_section_input_t must be pointer-aligned");
LMNK_STATIC_ASSERT(sizeof(lmnk_container_section_view_t) ==
                       24U + sizeof(const uint8_t*) + sizeof(size_t),
                   "lmnk_container_section_view_t must have zero implicit padding");
LMNK_STATIC_ASSERT(LMNK_ALIGNOF(lmnk_container_section_view_t) == LMNK_ALIGNOF(const uint8_t*),
                   "lmnk_container_section_view_t must be pointer-aligned");

LMNK_EXTERN_C_END

#endif /* LIMINIKA_LMNK_TYPES_H */
