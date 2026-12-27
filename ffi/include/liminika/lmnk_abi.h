// name: ffi/include/liminika/lmnk_abi.h
// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file lmnk_abi.h
 * @brief LiminiKa Minimal Pure-Kernel C-ABI v0.11.0 (`0x00000B00`) Public Interface (18 exports).
 *
 * Exposes a zero-allocation, zero-external-dependency, zero-`void*`, 100% reentrant and
 * thread-safe C11/C++20 surface over `liminika-ffi` (`substrate/interpretation/ffi`, depending
 * strictly on `liminika-liminal`, `liminika-kernel`, and `liminika-core`):
 * 1. Version handshake & diagnostics (4 functions)
 * 2. Single-path spatial kernel arbitration, topology finalization & public default (5 functions)
 * 3. Universal 64-byte `LacunaRuleTable`, `RejectFilter` & width-4 `Shadow` (4 functions)
 * 4. In-place fixed-capacity state banks: `TraceBank`, `BoundBank` (2 functions)
 * 5. Generic 64B-aligned `LMNK` (`0x00020000`) binary container I/O & verification (3 functions)
 *
 * Uniform Error-Atomicity, Alignment & Reentrancy Contract:
 * - Every function is 100% reentrant and thread-safe (zero global mutable state).
 * - All 36 POD structures use natural alignment (`<= 8 B`), and all 13 `struct_size`-versioned
 *   PODs satisfy `sizeof(T) % 8 == 0`, `LMNK_ALIGNOF(T) == LMNK_ALIGNOF(uint64_t)`, and an 8-byte
 *   `reserved_tail` forward-extension reserve.
 * - Every function validates all pointers, alignments, `caller_size`-width overlaps,
 *   Prefix-Compat `struct_size`, and arguments before mutating any output or in-out storage. On
 *   ANY non-`LMNK_OK` return (with ZERO exceptions across all 18 exports), every caller `*out` and
 *   `*inout` argument remains byte-for-byte unchanged. Size-query mode on `lmnk_container_write`
 *   (`buf_out == NULL && out_capacity == 0`) writes `*written_out = required` and returns
 *   `LMNK_OK`. Because overlapping pointers have defined fail-closed behavior
 *   (`LMNK_ERR_POINTER_OVERLAP`) rather than caller-side undefined behavior, parameter
 *   declarations omit `restrict` qualifiers (analogous to ISO C11 `memmove` vs. `memcpy`).
 * - `lmnk_container_section_view_t` is pointer-free (`24 B` fixed across 32-bit and 64-bit);
 *   callers slice container payloads directly via `(offset, payload_len)` on their input buffer.
 */

#ifndef LIMINIKA_LMNK_ABI_H
#define LIMINIKA_LMNK_ABI_H

#include "lmnk_types.h"

LMNK_EXTERN_C_BEGIN

/* -------------------------------------------------------------------------- */
/* 1. Version Handshake & Diagnostics (4 functions)                           */
/* -------------------------------------------------------------------------- */

/** Returns the packed hexadecimal ABI version (`0x00000B00`). */
LMNK_NODISCARD LMNK_API uint32_t LMNK_CALL lmnk_abi_version_hex(void) LMNK_NOEXCEPT;

/** Returns a static NUL-terminated UTF-8 ABI version string (`"0.11.0"`). */
LMNK_NODISCARD LMNK_API const char* LMNK_CALL lmnk_abi_version_string(void) LMNK_NOEXCEPT;

/** Returns a static NUL-terminated symbolic name for `status`. */
LMNK_NODISCARD LMNK_API const char* LMNK_CALL lmnk_status_to_string(lmnk_status_t status)
    LMNK_NOEXCEPT;

/**
 * Populates a versioned handshake struct with ABI version, capability flags, container constants,
 * and key POD byte sizes (`0 alloc`, bidirectional Prefix-Compat).
 * Caller must initialize via `lmnk_abi_info_init()` (`struct_size = 64`) before calling.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL lmnk_abi_info(lmnk_abi_info_t* info_out)
    LMNK_NOEXCEPT;

/* -------------------------------------------------------------------------- */
/* 2. Spatial Kernel, Topology Finalization & Public Default (5 functions)    */
/* -------------------------------------------------------------------------- */

/** Validates a 216-byte `lmnk_space_topology_t` fail-closed (`0 alloc`). */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_topology_validate(const lmnk_space_topology_t* topology) LMNK_NOEXCEPT;

/**
 * Deterministically derives `valid_port_mask` and `pinned_port_mask` from `ports[0..port_count]`
 * and validates all counts, unused tail slots, reserved bytes, flags, lanes, and TCAM clauses
 * fail-closed (`0 alloc`, idempotent). On any error, `*topology_inout` is left byte-for-byte
 * unchanged.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_topology_finalize(lmnk_space_topology_t* topology_inout) LMNK_NOEXCEPT;

/**
 * Initializes a clean 20-byte `lmnk_kernel_state_t` with `initial_load_q15` (`0..=32768`) and
 * `residual_floor_q7` (`0..=127`).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_kernel_state_init(uint16_t initial_load_q15, uint8_t residual_floor_q7,
                       lmnk_kernel_state_t* state_out) LMNK_NOEXCEPT;

/**
 * Executes one single-path `Lv.1` arbitration step, updating `state_inout` in place and writing a
 * naturally aligned 64-byte (`align(4)`) `lmnk_boundary_pulse_t` to `pulse_out` (`0 alloc`,
 * `0 float`). `decision_out` is optional (`NULL` permitted); `policy`, `params`, and
 * `decision_out` support bidirectional Prefix-Compat.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL lmnk_kernel_step(
    const lmnk_space_topology_t* topology, const lmnk_kernel_policy_t* policy,
    lmnk_kernel_state_t* state_inout, const lmnk_kernel_step_params_t* params,
    lmnk_boundary_pulse_t* pulse_out, lmnk_kernel_step_decision_t* decision_out) LMNK_NOEXCEPT;

/**
 * Evaluates a minimal 32-byte Prefix-Compat `lmnk_public_eval_params_t` packet against the
 * built-in 4-port public default topology (mapping position-preserving `raw_lanes4` lanes `0..=3`
 * validated by `active_mask` 1:1 to public ports `0..=3`) and emits a naturally aligned 64-byte
 * `lmnk_boundary_pulse_t` (`0 alloc`, `0 float`). Confidential/local/egress-blocking tags or
 * restrictions fail closed with `LMNK_ERR_LOCAL_CONTAMINATION`; invalid masks, unknown bits,
 * non-zero reserved fields, or out-of-range fields fail closed with `LMNK_ERR_INVALID_ARGUMENT`.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL lmnk_eval_public_default(
    const lmnk_public_eval_params_t* params, lmnk_boundary_pulse_t* pulse_out) LMNK_NOEXCEPT;

/* -------------------------------------------------------------------------- */
/* 3. Universal 64B LacunaRuleTable, RejectFilter & Width-4 Shadow (4 fns)    */
/* -------------------------------------------------------------------------- */

/**
 * Exhaustively validates all 256 states of a 64-byte (`align(1)`) `lmnk_lacuna_rule_table_t`
 * against the 4-partition constitution (`0 alloc`, `0 float`).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_lacuna_table_validate(const lmnk_lacuna_rule_table_t* table) LMNK_NOEXCEPT;

/**
 * Evaluates position-preserving `raw_lanes4` validated against `active_mask` (`0x00..=0x0F`) in
 * O(1) time against a 64-byte (`align(1)`) `lmnk_lacuna_rule_table_t`, enforcing both active-mask
 * hygiene and O(1) point-wise `ALLOWED[max_in]` constitutional safety even on unvalidated tables
 * (`0 alloc`, `0 float`).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_lacuna_table_eval(const lmnk_lacuna_rule_table_t* table, uint8_t raw_lanes4,
                       uint8_t active_mask, uint8_t* lacuna_out) LMNK_NOEXCEPT;

/**
 * Exhaustively validates `base` (all 256 states) and `filter` (2-bit codes in `{0, 1, 2}`), checks
 * strict non-overlap with `table_out`, and writes the monotone composition `base o filter` into
 * `table_out` (`0 alloc`, `0 float`).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL lmnk_lacuna_table_apply_reject(
    const lmnk_lacuna_rule_table_t* base, const lmnk_reject_filter_t* filter,
    lmnk_lacuna_rule_table_t* table_out) LMNK_NOEXCEPT;

/**
 * Executes one strict width-4 zone-typed `Shadow` branch convergence step (`0 alloc`, `0 float`,
 * `0 liminika-runtime` dependency). Enforces `min_size = 80 B` on `params` and `min_size = 24 B`
 * on `verdict_out` with `v1.x` forward-extension support, `required_mask` non-fallback guards,
 * `zone_mode` confinement (`0 = PublicOnly`, `1 = Confined`; `CONFINED` branch in `PublicOnly`
 * fails closed with `LMNK_ERR_LOCAL_CONTAMINATION`), and 4-tier total-order selection. On any
 * error, `*verdict_out` is left completely unchanged.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL lmnk_shadow_select_best(
    const lmnk_shadow_select_params_t* params, lmnk_shadow_verdict_t* verdict_out) LMNK_NOEXCEPT;

/* -------------------------------------------------------------------------- */
/* 4. In-Place Fixed-Capacity State Banks (2 functions)                       */
/* -------------------------------------------------------------------------- */

/**
 * Runs one `INIT`, `DEPOSIT`, `RECALL`, or `DECAY` step directly in place on a caller-owned
 * 256-byte `lmnk_trace_bank_t` (`0 alloc`, `0 float`). `params` and `result_out` support
 * bidirectional Prefix-Compat.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_trace_bank_step(lmnk_trace_bank_t* bank_inout, const lmnk_trace_bank_step_params_t* params,
                     lmnk_trace_bank_step_result_t* result_out) LMNK_NOEXCEPT;

/**
 * Runs `INIT` or `OBSERVE` directly in place on a caller-owned 132-byte (`align(2)`) multi-axis
 * `lmnk_bound_bank_t` (`1..=8` axes) and emits a folded 8-byte `lmnk_bound_summary_t` (`0 alloc`,
 * `0 float`). `params` supports bidirectional Prefix-Compat.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL lmnk_bound_bank_observe(
    lmnk_bound_bank_t* bank_inout, const lmnk_bound_bank_observe_params_t* params,
    lmnk_bound_summary_t* summary_out) LMNK_NOEXCEPT;

/* -------------------------------------------------------------------------- */
/* 5. Generic `LMNK` (`0x00020000`) Binary Container I/O (3 functions)        */
/* -------------------------------------------------------------------------- */

/**
 * Encodes `section_count` strictly ascending typed payload slices into a 64B-aligned `LMNK`
 * (`0x00020000`) binary container inside `buf_out` (`0 alloc`, `0 void*`). `params` supports
 * bidirectional Prefix-Compat. Passing `buf_out == NULL` with `out_capacity == 0` validates all
 * inputs, writes the exact required byte count into `*written_out`, and returns `LMNK_OK`. On
 * `LMNK_ERR_BUFFER_TOO_SMALL` (`buf_out != NULL && out_capacity < required`) or any other error,
 * BOTH `buf_out` AND `*written_out` remain completely unchanged.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL lmnk_container_write(
    const lmnk_container_write_params_t* params, const lmnk_section_input_t* sections,
    size_t section_count, uint8_t* buf_out, size_t out_capacity, size_t* written_out) LMNK_NOEXCEPT;

/**
 * Exhaustively verifies a `LMNK` (`0x00020000`) binary container buffer (signature, version,
 * profile_kind, format_minor == 0, flags, local vs. portable isolation, 64B alignment, strict
 * ascending section kinds, namespaces, and all header, section-table, and payload CRC32s)
 * (`0 alloc`). `report_out` supports bidirectional Prefix-Compat. Passing
 * `byte_len > LMNK_MAX_CONTAINER_BYTES` returns `LMNK_ERR_INVALID_ARGUMENT`.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_container_verify(const uint8_t* bytes, size_t byte_len,
                      lmnk_container_verify_report_t* report_out) LMNK_NOEXCEPT;

/**
 * Verifies a `LMNK` (`0x00020000`) binary container buffer and writes a pointer-free 24-byte
 * `lmnk_container_section_view_t` (`offset`, `payload_len`) for section `kind` (`0 alloc`,
 * `0 void*`). `view_out` supports bidirectional Prefix-Compat; callers slice `bytes` via
 * `(offset, payload_len)` with guaranteed postconditions `offset % 64 == 0`, `payload_len > 0`,
 * and `offset + payload_len <= byte_len`. Returns `LMNK_ERR_NOT_FOUND` when the container is valid
 * but `kind` is absent (leaving `*view_out` unchanged).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_container_find_section(const uint8_t* bytes, size_t byte_len, uint16_t kind,
                            lmnk_container_section_view_t* view_out) LMNK_NOEXCEPT;

LMNK_EXTERN_C_END

#endif /* LIMINIKA_LMNK_ABI_H */
