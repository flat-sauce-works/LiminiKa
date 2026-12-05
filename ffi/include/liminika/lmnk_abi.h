// name: ffi/include/liminika/lmnk_abi.h
// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file lmnk_abi.h
 * @brief LiminiKa Minimal Pure-Kernel C-ABI v0.7.0 (`0x00000700`) Public Interface (14 exports).
 *
 * Exposes a zero-allocation, zero-external-dependency, zero-`void*` C11/C++20 surface over
 * `liminika-ffi` (`crates/ffi`, depending strictly on `liminika-liminal`, `liminika-kernel`, and
 * `liminika-core`):
 * 1. Version handshake & diagnostics (4 functions)
 * 2. Single-path spatial kernel arbitration (3 functions)
 * 3. Non-saturating 16x64 signed Q0.7/Q0.15 vector composition (1 function)
 * 4. In-place fixed-capacity macro organs: `TraceBank`, `BoundBank`, `HorizonMap` (3 functions)
 * 5. Generic 64B-aligned `LMNK` `0x00000700` binary container I/O & verification (3 functions)
 */

#ifndef LIMINIKA_LMNK_ABI_H
#define LIMINIKA_LMNK_ABI_H

#include "lmnk_types.h"

LMNK_EXTERN_C_BEGIN

/* -------------------------------------------------------------------------- */
/* 1. Version Handshake & Diagnostics (4 functions)                           */
/* -------------------------------------------------------------------------- */

/** Returns the packed hexadecimal ABI version (`0x00000700`). */
LMNK_NODISCARD LMNK_API uint32_t LMNK_CALL lmnk_abi_version_hex(void) LMNK_NOEXCEPT;

/** Returns a static NUL-terminated UTF-8 ABI version string (`"0.7.0"`). */
LMNK_NODISCARD LMNK_API const char* LMNK_CALL lmnk_abi_version_string(void) LMNK_NOEXCEPT;

/** Returns a static NUL-terminated symbolic name for `status`. */
LMNK_NODISCARD LMNK_API const char* LMNK_CALL lmnk_status_to_string(lmnk_status_t status)
    LMNK_NOEXCEPT;

/**
 * Populates a versioned handshake struct with ABI version, capability flags, container constants,
 * and key POD byte sizes (`0 alloc`).
 * Caller must set `info_out->struct_size = sizeof(lmnk_abi_info_t)` (`64`) before calling.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_abi_info(lmnk_abi_info_t* LMNK_RESTRICT info_out) LMNK_NOEXCEPT;

/* -------------------------------------------------------------------------- */
/* 2. Spatial Kernel Single-Path Arbitration (3 functions)                    */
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
 * 64-byte (`align(64)`) `lmnk_boundary_pulse_t` to `pulse_out` (`0 alloc`, `0 float`).
 * `decision_out` is optional (`NULL` permitted); when non-`NULL`, caller must set
 * `decision_out->struct_size = sizeof(lmnk_kernel_step_decision_t)` (`32`).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_kernel_step(const lmnk_space_topology_t* LMNK_RESTRICT topology,
                 const lmnk_kernel_policy_t* LMNK_RESTRICT policy,
                 lmnk_kernel_state_t* LMNK_RESTRICT state_inout,
                 const lmnk_kernel_step_params_t* LMNK_RESTRICT params,
                 lmnk_boundary_pulse_t* LMNK_RESTRICT pulse_out,
                 lmnk_kernel_step_decision_t* LMNK_RESTRICT decision_out) LMNK_NOEXCEPT;

/* -------------------------------------------------------------------------- */
/* 3. Non-Saturating 16x64 Signed Vector Composer (1 function)                */
/* -------------------------------------------------------------------------- */

/**
 * Composes up to 16 signed Q0.7 vectors (`64` elements per slot, row-major) into a 192-byte
 * (`align(64)`) dual-precision `lmnk_composed_vector64_t` (`0 alloc`, `0 float`).
 * `slots_len` must be at least `params->slot_count * 64`.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_compose_signed_slots_16x64(const int8_t* LMNK_RESTRICT slots_16x64, size_t slots_len,
                                const lmnk_compose_slots_params_t* LMNK_RESTRICT params,
                                lmnk_composed_vector64_t* LMNK_RESTRICT out) LMNK_NOEXCEPT;

/* -------------------------------------------------------------------------- */
/* 4. In-Place Fixed-Capacity Macro Organs (3 functions)                      */
/* -------------------------------------------------------------------------- */

/**
 * Runs one `INIT`, `DEPOSIT`, `RECALL`, or `EVAPORATE` step on a caller-owned 256-byte
 * `lmnk_trace_bank_t` (`0 alloc`, `0 float`).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_trace_bank_step(lmnk_trace_bank_t* LMNK_RESTRICT bank_inout,
                     const lmnk_trace_bank_step_params_t* LMNK_RESTRICT params,
                     lmnk_trace_bank_step_result_t* LMNK_RESTRICT result_out) LMNK_NOEXCEPT;

/**
 * Runs `INIT` or `OBSERVE` on a caller-owned 132-byte multi-axis `lmnk_bound_bank_t` (`1..=8`
 * axes) and emits a folded 8-byte `lmnk_bound_summary_t` (`0 alloc`, `0 float`).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_bound_bank_observe(lmnk_bound_bank_t* LMNK_RESTRICT bank_inout,
                        const lmnk_bound_bank_observe_params_t* LMNK_RESTRICT params,
                        lmnk_bound_summary_t* LMNK_RESTRICT summary_out) LMNK_NOEXCEPT;

/**
 * Runs one `INIT`, `RETAIN`, `PROBE`, or `DECAY` step on a caller-owned 512-byte
 * `lmnk_horizon_map_t` (`0 alloc`, `0 float`).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_horizon_map_step(lmnk_horizon_map_t* LMNK_RESTRICT map_inout,
                      const lmnk_horizon_map_step_params_t* LMNK_RESTRICT params,
                      lmnk_horizon_map_step_result_t* LMNK_RESTRICT result_out) LMNK_NOEXCEPT;

/* -------------------------------------------------------------------------- */
/* 5. Generic `LMNK` `0x00000700` Binary Container I/O (3 functions)          */
/* -------------------------------------------------------------------------- */

/**
 * Encodes `section_count` typed payload slices into a 64B-aligned `LMNK` `0x00000700` container
 * inside `out_buf` (`0 alloc`, `0 void*`).
 * When `out_capacity` is too small, writes the required byte length into `*out_written` and
 * returns `LMNK_ERR_BUFFER_TOO_SMALL`.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_container_write(const lmnk_container_write_params_t* LMNK_RESTRICT params,
                     const lmnk_section_input_t* LMNK_RESTRICT sections, size_t section_count,
                     uint8_t* LMNK_RESTRICT out_buf, size_t out_capacity,
                     size_t* LMNK_RESTRICT out_written) LMNK_NOEXCEPT;

/**
 * Exhaustively verifies a `LMNK` `0x00000700` container buffer (magic, version, flags, local vs.
 * portable isolation, 64B alignment, namespaces, and all header/section CRC32s) (`0 alloc`).
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_container_verify(const uint8_t* LMNK_RESTRICT bytes, size_t byte_len,
                      lmnk_container_verify_report_t* LMNK_RESTRICT report_out) LMNK_NOEXCEPT;

/**
 * Verifies a `LMNK` `0x00000700` container buffer and emits a zero-copy typed view of section
 * `kind` pointing directly inside `bytes` (`0 alloc`, `0 void*`).
 * Returns `LMNK_ERR_NOT_FOUND` when the container is valid but `kind` is absent.
 */
LMNK_NODISCARD LMNK_API lmnk_status_t LMNK_CALL
lmnk_container_find_section(const uint8_t* LMNK_RESTRICT bytes, size_t byte_len, uint16_t kind,
                            lmnk_container_section_view_t* LMNK_RESTRICT view_out) LMNK_NOEXCEPT;

LMNK_EXTERN_C_END

#endif /* LIMINIKA_LMNK_ABI_H */
