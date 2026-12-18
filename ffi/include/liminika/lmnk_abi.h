// name: ffi/include/liminika/lmnk_abi.h
// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file lmnk_abi.h
 * @brief LiminiKa Minimal Pure-Kernel C-ABI v0.10.0 (`0x00000A00`) Public Interface (16 exports).
 *
 * Exposes a zero-allocation, zero-external-dependency, zero-`void*`, 100% reentrant and
 * thread-safe C11/C++20 surface over `liminika-ffi` (`substrate/interpretation/ffi`, depending
 * strictly on `liminika-liminal`, `liminika-kernel`, and `liminika-core`):
 * 1. Version handshake & diagnostics (4 functions)
 * 2. Single-path spatial kernel arbitration & minimal public evaluation (4 functions)
 * 3. Universal 64-byte `LacunaRuleTable` & `RejectFilter` frame algebra (3 functions)
 * 4. In-place fixed-capacity state banks: `TraceBank`, `BoundBank` (2 functions)
 * 5. Generic 64B-aligned `LMNK` Container v3 (`0x00000A00`) I/O & verification (3 functions)
 *
 * Uniform Error-Atomicity, Alignment & Reentrancy Contract:
 * - Every function is 100% reentrant and thread-safe (zero global mutable state).
 * - All 33 POD structures use natural alignment (`<= 8 B`); standard `malloc`, Python `ctypes`,
 *   C# `P/Invoke`, and Go `cgo` allocations require zero over-alignment.
 * - Every function validates all pointers, alignments, `caller_size`-width overlaps,
 *   Prefix-Compat `struct_size`, and arguments before mutating any output or in-out storage. On
 *   any non-`LMNK_OK` return (including `LMNK_ERR_NOT_FOUND`), caller `*out` and `*inout` structs
 *   remain completely unchanged (the sole exception is `lmnk_container_write` writing the required
 *   byte count into `*out_written` on `LMNK_ERR_BUFFER_TOO_SMALL`, while leaving `out_buf`
 *   untouched).
 * - GC-managed wrappers may slice container payloads via `lmnk_container_section_view_t::offset`
 *   and `payload_len` against the caller's byte buffer without pinning `payload_ptr`.
 */

#ifndef LIMINIKA_LMNK_ABI_H
#define LIMINIKA_LMNK_ABI_H

#include "lmnk_types.h"

LMNK_EXTERN_C_BEGIN

/* -------------------------------------------------------------------------- */
/* 1. Version Handshake & Diagnostics (4 functions)                           */
/* -------------------------------------------------------------------------- */

/** Returns the packed hexadecimal ABI version (`0x00000A00`). */
LMNK_NODISCARD LMNK_API uint32_t LMNK_CALL lmnk_abi_version_hex(void) LMNK_NOEXCEPT;

/** Returns a static NUL-terminated UTF-8 ABI version string (`"0.10.0"`). */
LMNK_NODISCARD LMNK_API const char* LMNK_CALL lmnk_abi_version_string(void) LMNK_NOEXCEPT;

/** Returns a static NUL-terminated symbolic name for `status`. */
LMNK_NODISCARD LMNK_API const char* LMNK_CALL lmnk_status_to_string(lmnk_status_t status)
    LMNK_NOEXCEPT;

/**
 * Populates a versioned handshake struct with ABI version, capability flags, container constants,
 * and key POD byte sizes (`0 alloc`, bidirectional Prefix-Compat).
 * Caller must set `info_out->struct_size = sizeof(lmnk_abi_info_t)` (`64`) before calling.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_abi_info(lmnk_abi_info_t* LMNK_RESTRICT info_out) LMNK_NOEXCEPT;

/* -------------------------------------------------------------------------- */
/* 2. Spatial Kernel Single-Path Arbitration & Public Default (4 functions)   */
/* -------------------------------------------------------------------------- */

/** Validates a 216-byte `lmnk_space_topology_t` fail-closed (`0 alloc`). */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_topology_validate(const lmnk_space_topology_t* LMNK_RESTRICT topology) LMNK_NOEXCEPT;

/**
 * Initializes a clean 20-byte `lmnk_kernel_state_t` with `initial_load_q15` (`0..=32768`) and
 * `residual_floor_q7` (`0..=127`).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_kernel_state_init(uint16_t initial_load_q15, uint8_t residual_floor_q7,
                       lmnk_kernel_state_t* LMNK_RESTRICT state_out) LMNK_NOEXCEPT;

/**
 * Executes one single-path `Lv.1` arbitration step, updating `state_inout` in place and writing a
 * naturally aligned 64-byte (`align(4)`) `lmnk_boundary_pulse_t` to `pulse_out` (`0 alloc`,
 * `0 float`). `decision_out` is optional (`NULL` permitted); `policy`, `params`, and
 * `decision_out` support bidirectional Prefix-Compat.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_kernel_step(const lmnk_space_topology_t* LMNK_RESTRICT topology,
                 const lmnk_kernel_policy_t* LMNK_RESTRICT policy,
                 lmnk_kernel_state_t* LMNK_RESTRICT state_inout,
                 const lmnk_kernel_step_params_t* LMNK_RESTRICT params,
                 lmnk_boundary_pulse_t* LMNK_RESTRICT pulse_out,
                 lmnk_kernel_step_decision_t* LMNK_RESTRICT decision_out) LMNK_NOEXCEPT;

/**
 * Evaluates a minimal 24-byte Prefix-Compat `lmnk_public_eval_params_t` packet against the
 * built-in 4-port public default topology (mapping `raw_lanes4` lanes `0..3` 1:1 to public ports
 * `0..3`) and emits a naturally aligned 64-byte `lmnk_boundary_pulse_t` (`0 alloc`, `0 float`).
 * Secret/local-only tags, egress-blocking restrictions, gapped `raw_lanes4`, and out-of-range
 * fields are rejected fail-closed with `LMNK_ERR_INVALID_ARGUMENT`.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_eval_public_default(const lmnk_public_eval_params_t* LMNK_RESTRICT params,
                         lmnk_boundary_pulse_t* LMNK_RESTRICT pulse_out) LMNK_NOEXCEPT;

/* -------------------------------------------------------------------------- */
/* 3. Universal 64B LacunaRuleTable & RejectFilter Algebra (3 functions)      */
/* -------------------------------------------------------------------------- */

/**
 * Exhaustively validates all 256 states of a 64-byte (`align(1)`) `lmnk_lacuna_rule_table_t`
 * against the 4-partition constitution (`0 alloc`, `0 float`).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_lacuna_table_validate(const lmnk_lacuna_rule_table_t* LMNK_RESTRICT table) LMNK_NOEXCEPT;

/**
 * Evaluates left-packed canonical `raw_lanes4` in O(1) time against a 64-byte (`align(1)`)
 * `lmnk_lacuna_rule_table_t`, enforcing both left-packed canonicality and O(1) point-wise
 * `ALLOWED[max_in]` constitutional safety even on unvalidated tables (`0 alloc`, `0 float`).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_lacuna_table_eval(const lmnk_lacuna_rule_table_t* LMNK_RESTRICT table, uint8_t raw_lanes4,
                       uint8_t* LMNK_RESTRICT out_lacuna) LMNK_NOEXCEPT;

/**
 * Exhaustively validates `base` (all 256 states) and `filter` (2-bit codes in `{0, 1, 2}`), checks
 * strict non-overlap with `out_table`, and writes the monotone composition `base o filter` into
 * `out_table` (`0 alloc`, `0 float`).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_lacuna_table_apply_reject(const lmnk_lacuna_rule_table_t* LMNK_RESTRICT base,
                               const lmnk_reject_filter_t* LMNK_RESTRICT filter,
                               lmnk_lacuna_rule_table_t* LMNK_RESTRICT out_table) LMNK_NOEXCEPT;

/* -------------------------------------------------------------------------- */
/* 4. In-Place Fixed-Capacity State Banks (2 functions)                       */
/* -------------------------------------------------------------------------- */

/**
 * Runs one `INIT`, `DEPOSIT`, `RECALL`, or `DECAY` step directly in place on a caller-owned
 * 256-byte `lmnk_trace_bank_t` (`0 alloc`, `0 float`). `params` and `result_out` support
 * bidirectional Prefix-Compat.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_trace_bank_step(lmnk_trace_bank_t* LMNK_RESTRICT bank_inout,
                     const lmnk_trace_bank_step_params_t* LMNK_RESTRICT params,
                     lmnk_trace_bank_step_result_t* LMNK_RESTRICT result_out) LMNK_NOEXCEPT;

/**
 * Runs `INIT` or `OBSERVE` directly in place on a caller-owned 132-byte (`align(2)`) multi-axis
 * `lmnk_bound_bank_t` (`1..=8` axes) and emits a folded 8-byte `lmnk_bound_summary_t` (`0 alloc`,
 * `0 float`). `params` supports bidirectional Prefix-Compat.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_bound_bank_observe(lmnk_bound_bank_t* LMNK_RESTRICT bank_inout,
                        const lmnk_bound_bank_observe_params_t* LMNK_RESTRICT params,
                        lmnk_bound_summary_t* LMNK_RESTRICT summary_out) LMNK_NOEXCEPT;

/* -------------------------------------------------------------------------- */
/* 5. Generic `LMNK` Container v3 (`0x00000A00`) I/O (3 functions)            */
/* -------------------------------------------------------------------------- */

/**
 * Encodes `section_count` typed payload slices into a 64B-aligned `LMNK` Container v3
 * (`0x00000A00`) inside `out_buf` (`0 alloc`, `0 void*`). `params` supports bidirectional
 * Prefix-Compat. Passing `out_buf == NULL` with `out_capacity == 0` queries the exact required
 * byte count into `*out_written` and returns `LMNK_ERR_BUFFER_TOO_SMALL`.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_container_write(const lmnk_container_write_params_t* LMNK_RESTRICT params,
                     const lmnk_section_input_t* LMNK_RESTRICT sections, size_t section_count,
                     uint8_t* LMNK_RESTRICT out_buf, size_t out_capacity,
                     size_t* LMNK_RESTRICT out_written) LMNK_NOEXCEPT;

/**
 * Exhaustively verifies a `LMNK` Container v3 (`0x00000A00`) buffer (signature, version, flags,
 * local vs. portable isolation, 64B alignment, namespaces, and all header, section-table, and
 * payload CRC32s) (`0 alloc`). `report_out` supports bidirectional Prefix-Compat.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_container_verify(const uint8_t* LMNK_RESTRICT bytes, size_t byte_len,
                      lmnk_container_verify_report_t* LMNK_RESTRICT report_out) LMNK_NOEXCEPT;

/**
 * Verifies a `LMNK` Container v3 (`0x00000A00`) buffer and emits a zero-copy typed view of
 * section `kind` pointing directly inside `bytes` (`0 alloc`, `0 void*`). `view_out` supports
 * bidirectional Prefix-Compat; GC languages may slice `bytes` via `(offset, payload_len)`.
 * Returns `LMNK_ERR_NOT_FOUND` when the container is valid but `kind` is absent (leaving
 * `*view_out` unchanged).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_container_find_section(const uint8_t* LMNK_RESTRICT bytes, size_t byte_len, uint16_t kind,
                            lmnk_container_section_view_t* LMNK_RESTRICT view_out) LMNK_NOEXCEPT;

LMNK_EXTERN_C_END

#endif /* LIMINIKA_LMNK_ABI_H */
