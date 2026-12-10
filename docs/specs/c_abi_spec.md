# LiminiKa C-ABI Specification (`0x0000_0800`)

## 1. Overview & Binary Contract

`liminika-ffi` (`crates/ffi`, built as `cdylib` + `staticlib` + `rlib`) exposes a minimal, zero-allocation, zero-external-dependency C11/C++20 ABI strictly over the pure LiminiKa kernel stack (`liminika-liminal` -> `liminika-kernel` -> `liminika-core`).

Three self-contained headers live under [`ffi/include/liminika/`](../../ffi/include/liminika/):

- [`lmnk_config.h`](../../ffi/include/liminika/lmnk_config.h): Portability, alignment (`LMNK_ALIGN_PREFIX` / `LMNK_ALIGN_SUFFIX` / `LMNK_ALIGN_MEMBER` / `LMNK_ALIGNAS` / `LMNK_ALIGNOF`), visibility (`LMNK_API` / `LMNK_CALL`), `LMNK_NODISCARD`, `LMNK_RESTRICT`, `LMNK_NOEXCEPT`, and `LMNK_STATIC_ASSERT`.
- [`lmnk_types.h`](../../ffi/include/liminika/lmnk_types.h): Version and capability constants, 15 status codes, structural capacities, flags, zero-padding `#[repr(C)]` POD layouts, and compile-time `sizeof`/`alignof` assertions matching `crates/ffi/src/types.rs` 1:1.
- [`lmnk_abi.h`](../../ffi/include/liminika/lmnk_abi.h): Exactly **14** exported `lmnk_*` C-ABI functions.

### 1.1 ABI Invariants

- **Version Policy**:
  - `LMNK_ABI_VERSION_MAJOR = 0`, `LMNK_ABI_VERSION_MINOR = 8`, `LMNK_ABI_VERSION_PATCH = 0`.
  - `LMNK_ABI_VERSION_HEX = 0x0000_0800`, `LMNK_ABI_COMPAT_MASK = 0xFFFF_FF00`, `LMNK_ABI_VERSION_STRING = "0.8.0"`.
- **Zero Heap Allocation & Zero Opaque Handles**: All kernel state, state banks, observations, pulses, and buffers are caller-owned fixed-capacity PODs. There are no `create`/`destroy` handle functions, eliminating cross-boundary ownership leaks and double-frees by construction. Verified at `0 calls / 0 B` by `crates/ffi/tests/zero_alloc.rs`.
- **Zero `void*` & Zero Floating-Point**: Every pointer parameter is strongly typed (`const int8_t*`, `const uint8_t*`, `uint8_t*`, or concrete POD struct pointers), and zero `f32`/`f64` values cross the ABI.
- **Zero-UB POD Validation & Strict Provenance**: Every C-readable struct uses fixed-width integer primitives only (no Rust enums, `bool`, or `Option<T>` directly in wire structs) with zero implicit padding. All pointer inputs check `is_null()` and Strict Provenance `ptr.is_aligned()`, validate leading `uint32_t struct_size` fail-closed, and execute inside `std::panic::catch_unwind` (converting any panic into `LMNK_ERR_PANIC_CAUGHT`). All 4 low-level crates (`liminal`, `kernel`, `core`, `ffi`) pass Strict Provenance Miri with `UB = 0`.
- **Mandatory Result Checking**: Every export carries `LMNK_NODISCARD`. Canonical byte order is Little-Endian.

### 1.2 Capability Flags (`lmnk_abi_info_t.capability_flags`)

| Constant | Bit | Meaning |
| :--- | :---: | :--- |
| `LMNK_CAP_SWAR_BASELINE` | `1 << 0` | Portable scalar / Little-Endian SWAR baseline support |
| `LMNK_CAP_SIMD_AVX2` | `1 << 1` | Compiled with x86-64 AVX2 target feature enabled |
| `LMNK_CAP_SIMD_NEON` | `1 << 2` | Compiled with AArch64 / ARM NEON SIMD enabled |
| `LMNK_CAP_SIMD_WASM128` | `1 << 3` | Compiled with WebAssembly 128-bit SIMD enabled |
| `LMNK_CAP_ZERO_ALLOC_CORE` | `1 << 4` | Zero heap allocations across all C-ABI entry points |
| `LMNK_CAP_ZERO_FLOAT_KERNEL` | `1 << 5` | Zero floating-point arithmetic across kernel and state-bank paths |
| `LMNK_CAP_CONTAINER_V07_BLAKE3` | `1 << 6` | Container codec supports `LMNK` `0x0000_0700` including BLAKE3 `0xFF03` |

---

## 2. Exported Function Surface (14 Functions)

Rust exports (`crates/ffi/src/{lib,kernel,compose,state_banks,container}.rs`) and C declarations (`ffi/include/liminika/lmnk_abi.h`) are verified together alongside C11/C++20 tests.

### 2.1 Version Handshake & Diagnostics (4 Functions)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_abi_version_hex` | `(void) -> uint32_t` | Returns `0x00000800U`. |
| `lmnk_abi_version_string` | `(void) -> const char*` | Returns static NUL-terminated `"0.8.0"`. |
| `lmnk_status_to_string` | `(lmnk_status_t) -> const char*` | Maps status code to a static ASCII symbolic name. |
| `lmnk_abi_info` | `(lmnk_abi_info_t* info_out) -> lmnk_status_t` | Validates `info_out->struct_size == 64` and populates ABI version, capabilities, container constants, and key POD sizes (`0 alloc`). |

### 2.2 Spatial Kernel Single-Path Arbitration (3 Functions)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_topology_validate` | `(const lmnk_space_topology_t* topology) -> lmnk_status_t` | Validates a 216-byte `lmnk_space_topology_t` fail-closed (`0 alloc`). |
| `lmnk_kernel_state_init` | `(uint16_t initial_load_q15, uint8_t residual_floor_q7, lmnk_kernel_state_t* state_out) -> lmnk_status_t` | Initializes a 20-byte `lmnk_kernel_state_t` (`initial_load_q15 <= 32768`, `residual_floor_q7 <= 127`). |
| `lmnk_kernel_step` | `(const lmnk_space_topology_t*, const lmnk_kernel_policy_t*, lmnk_kernel_state_t*, const lmnk_kernel_step_params_t*, lmnk_boundary_pulse_t*, lmnk_kernel_step_decision_t*) -> lmnk_status_t` | Executes one single-path `Lv.1` arbitration step, updating `state_inout`, emitting a 64-byte (`align(64)`) `lmnk_boundary_pulse_t`, and optionally filling a 32-byte `lmnk_kernel_step_decision_t` (`NULL` permitted). |

### 2.3 Non-Saturating 16x64 Signed Vector Composer (1 Function)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_compose_signed_slots_16x64` | `(const int8_t* slots_16x64, size_t slots_len, const lmnk_compose_slots_params_t*, lmnk_composed_vector64_t* out) -> lmnk_status_t` | Composes up to `16` signed Q0.7 vectors (`64` elements per slot, row-major; `slots_len >= params->slot_count * 64`) into a 192-byte (`align(64)`) dual-precision Q0.7 + Q0.15 `lmnk_composed_vector64_t` (`0 alloc`, `0 float`). |

### 2.4 In-Place Fixed-Capacity State Banks (3 Functions)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_trace_bank_step` | `(lmnk_trace_bank_t*, const lmnk_trace_bank_step_params_t*, lmnk_trace_bank_step_result_t*) -> lmnk_status_t` | Runs `INIT`, `DEPOSIT`, `RECALL`, or `EVAPORATE` on a caller-owned 256-byte `TraceBank<16>`. |
| `lmnk_bound_bank_observe` | `(lmnk_bound_bank_t*, const lmnk_bound_bank_observe_params_t*, lmnk_bound_summary_t*) -> lmnk_status_t` | Runs `INIT` or `OBSERVE` on a caller-owned 132-byte multi-axis `BoundBank<1..=8>` and emits an 8-byte folded `lmnk_bound_summary_t`. |
| `lmnk_horizon_map_step` | `(lmnk_horizon_map_t*, const lmnk_horizon_map_step_params_t*, lmnk_horizon_map_step_result_t*) -> lmnk_status_t` | Runs `INIT`, `RETAIN`, `PROBE`, or `DECAY` on a caller-owned 512-byte `HorizonMap<16>`. |

### 2.5 Generic `LMNK` `0x0000_0700` Binary Container I/O (3 Functions)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_container_write` | `(const lmnk_container_write_params_t*, const lmnk_section_input_t*, size_t section_count, uint8_t* out_buf, size_t out_capacity, size_t* out_written) -> lmnk_status_t` | Encodes typed sections into a 64 B-aligned `LMNK` `0x0000_0700` container. On `LMNK_ERR_BUFFER_TOO_SMALL`, writes exact required byte length to `*out_written`. |
| `lmnk_container_verify` | `(const uint8_t* bytes, size_t byte_len, lmnk_container_verify_report_t* report_out) -> lmnk_status_t` | Exhaustively verifies format signature, version, flags, local-vs-portable isolation, 64 B alignment, namespaces, and all header/section CRC32s. |
| `lmnk_container_find_section` | `(const uint8_t* bytes, size_t byte_len, uint16_t kind, lmnk_container_section_view_t* view_out) -> lmnk_status_t` | Verifies container and returns a zero-copy typed view (`payload_ptr` / `payload_len`) of section `kind`, or `LMNK_ERR_NOT_FOUND` if absent. |

---

## 3. Verified Zero-Padding POD Layouts

All sizes and alignments below are enforced at compile time on both sides (`LMNK_STATIC_ASSERT` in `lmnk_types.h` and `const _` assertions in `crates/ffi/src/types.rs`):

| C Type (`lmnk_types.h`) | Rust Counterpart | Size (B) | Align (B) | Leading `struct_size` |
| :--- | :--- | ---: | ---: | :---: |
| `lmnk_policy_clause_t` | `liminika_liminal::PolicyClause` | `4` | `2` | No |
| `lmnk_tag_clause_t` | `liminika_liminal::TagClause` | `2` | `1` | No |
| `lmnk_scope_frame_t` | `liminika_liminal::ScopeFrame` | `8` | `2` | No |
| `lmnk_port_observation_t` | `liminika_liminal::PortObservation` | `16` | `4` | No |
| `lmnk_boundary_pulse_t` | `liminika_liminal::BoundaryPulse` | `64` | `64` | No |
| `lmnk_port_spec_t` | `liminika_kernel::PortSpec` | `4` | `1` | No |
| `lmnk_lane_spec_t` | `liminika_kernel::LaneSpec` | `8` | `2` | No |
| `lmnk_space_topology_t` | `liminika_kernel::SpaceTopology` | `216` | `2` | No |
| `lmnk_physical_bound_spec_t` | `liminika_kernel::PhysicalBoundSpec` | `8` | `2` | No |
| `lmnk_resource_bound_t` | `liminika_kernel::ResourceBound` | `8` | `2` | No |
| `lmnk_energy_trace_t` | `liminika_kernel::EnergyTrace` | `4` | `1` | No |
| `lmnk_kernel_state_t` | `liminika_kernel::KernelState` | `20` | `4` | No |
| `lmnk_resonance_policy_t` | `liminika_ffi::LmnkResonancePolicy` | `4` | `1` | No |
| `lmnk_contact_lens_t` | `liminika_kernel::ContactLens` | `16` | `4` | No |
| `lmnk_seam_policy_t` | `liminika_kernel::SeamPolicy` | `16` | `1` | No |
| `lmnk_cut_shape_t` | `liminika_kernel::CutShape` | `8` | `2` | No |
| `lmnk_cut_face_raw_t` | `liminika_kernel::CutFaceRaw` (`channel_id: u16`) | `20` | `4` | No |
| `lmnk_seam_match_info_t` | `liminika_kernel::SeamMatchInfo` (`left_channel`, `right_channel`) | `16` | `4` | No |
| `lmnk_composed_vector64_t` | `liminika_core::ComposedVector64` | `192` | `64` | No |
| `lmnk_trace_slot_t` | `liminika_core::TraceSlot` | `16` | `4` | No |
| `lmnk_bound_summary_t` | `liminika_core::BoundSummary` | `8` | `1` | No |
| `lmnk_container_header_t` | `liminika_core::ContainerHeader` | `64` | `64` | No |
| `lmnk_section_entry_t` | `liminika_core::SectionEntry` | `16` | `16` | No |
| `lmnk_trace_bank_t` | `liminika_ffi::LmnkTraceBank` | `256` | `4` | No |
| `lmnk_bound_bank_t` | `liminika_ffi::LmnkBoundBank` | `132` | `4` | No |
| `lmnk_horizon_slot_t` | `liminika_ffi::LmnkHorizonSlot` | `32` | `4` | No |
| `lmnk_horizon_map_t` | `liminika_ffi::LmnkHorizonMap` | `512` | `4` | No |
| `lmnk_abi_info_t` | `liminika_ffi::LmnkAbiInfo` | `64` | `8` | Yes (`64`) |
| `lmnk_kernel_policy_t` | `liminika_ffi::LmnkKernelPolicy` | `52` | `4` | Yes (`52`) |
| `lmnk_kernel_step_params_t` | `liminika_ffi::LmnkKernelStepParams` | `280` | `4` | Yes (`280`) |
| `lmnk_kernel_step_decision_t` | `liminika_ffi::LmnkKernelStepDecision` | `32` | `4` | Yes (`32`) |
| `lmnk_compose_slots_params_t` | `liminika_ffi::LmnkComposeSlotsParams` | `32` | `4` | Yes (`32`) |
| `lmnk_trace_bank_step_params_t` | `liminika_ffi::LmnkTraceBankStepParams` | `32` | `4` | Yes (`32`) |
| `lmnk_trace_bank_step_result_t` | `liminika_ffi::LmnkTraceBankStepResult` | `24` | `4` | Yes (`24`) |
| `lmnk_bound_bank_observe_params_t` | `liminika_ffi::LmnkBoundBankObserveParams` | `96` | `4` | Yes (`96`) |
| `lmnk_horizon_map_step_params_t` | `liminika_ffi::LmnkHorizonMapStepParams` | `52` | `4` | Yes (`52`) |
| `lmnk_horizon_map_step_result_t` | `liminika_ffi::LmnkHorizonMapStepResult` | `32` | `4` | Yes (`32`) |
| `lmnk_container_write_params_t` | `liminika_ffi::LmnkContainerWriteParams` | `24` | `8` | Yes (`24`) |
| `lmnk_container_verify_report_t` | `liminika_ffi::LmnkContainerVerifyReport` | `64` | `8` | Yes (`64`) |
| `lmnk_section_input_t` | `liminika_ffi::LmnkSectionInput` | `24` (64b) / `16` (32b) | `ptr` | No |
| `lmnk_container_section_view_t` | `liminika_ffi::LmnkContainerSectionView` | `40` (64b) / `32` (32b) | `ptr` | Yes (`sizeof`) |

---

## 4. Four-State `Lacuna` & Status Codes

### 4.1 Four-State `Lacuna` (`LMNK_LACUNA_*`)

| Constant | Value | Meaning |
| :--- | :---: | :--- |
| `LMNK_LACUNA_UNOBSERVED` | `0` | Non-interfering absence of observation (no input signal) |
| `LMNK_LACUNA_INTERIOR` | `1` | Observed inside the interior deadband (calm shortcut eligible) |
| `LMNK_LACUNA_EXTERIOR` | `2` | Observed beyond the interior deadband (isolated processing) |
| `LMNK_LACUNA_UNDEFINED` | `3` | Fault or invariant violation (immediate fail-closed isolation) |

### 4.2 Status Codes (`lmnk_status_t`, 15 Codes)

| Code | Constant | Meaning |
| ---: | :--- | :--- |
| `0` | `LMNK_OK` | Success |
| `-1` | `LMNK_ERR_INVALID_ARGUMENT` | Out-of-range value, unknown op tag, or unknown flag |
| `-3` | `LMNK_ERR_BUFFER_TOO_SMALL` | Caller buffer smaller than required bytes |
| `-4` | `LMNK_ERR_PANIC_CAUGHT` | Internal panic trapped at FFI boundary |
| `-5` | `LMNK_ERR_NULL_POINTER` | Unexpected `NULL` pointer |
| `-6` | `LMNK_ERR_INVALID_STATE` | Caller-supplied state POD violated structural invariants |
| `-7` | `LMNK_ERR_VERSION_MISMATCH` | Container or payload version did not match `0x0000_0700` |
| `-8` | `LMNK_ERR_ALIGNMENT` | Pointer did not satisfy required alignment |
| `-10` | `LMNK_ERR_CAPACITY_EXHAUSTED` | Fixed-capacity state bank saturated (e.g., all slots pinned) |
| `-20` | `LMNK_ERR_NOT_FOUND` | Requested container section or entry absent |
| `-50` | `LMNK_ERR_CONTAINER_CORRUPTED` | Container format signature, alignment, span, reserved bytes, or CRC32 failed |
| `-52` | `LMNK_ERR_TOPOLOGY_INVALID` | `SpaceTopology` failed structural, mask, or TCAM validation |
| `-101` | `LMNK_ERR_EGRESS_BLOCKED` | Blocked by egress confinement rules |
| `-102` | `LMNK_ERR_LOCAL_CONTAMINATION` | `CONTAINER_FLAG_LOCAL` contaminated a portable container |
| `-110` | `LMNK_ERR_STRUCT_SIZE` | Leading `struct_size` did not match expected ABI struct size |

---

## 5. Build, Link & Test (`ffi/`)

The standalone C11 example lives in [`ffi/examples/minimal_kernel_example.c`](../../ffi/examples/minimal_kernel_example.c), and the C++20 smoke and adversarial parity suite lives in [`ffi/tests/test_c_abi_smoke.cpp`](../../ffi/tests/test_c_abi_smoke.cpp).

```bash
# 1. Build liminika-ffi static/shared library
cargo build --locked --release -p liminika-ffi

# 2. Configure and build C11/C++20 targets via ffi/CMakeLists.txt
cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release

# 3. Execute CTest (minimal_kernel_example + test_c_abi_smoke)
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

On Windows, run from a Visual Studio x64 Developer Command Prompt (`vcvars64.bat`). Header self-containment and `clang-format` compliance can also be checked with `cargo xtask --check-cpp`.
