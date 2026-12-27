# LiminiKa C-ABI Specification (`0x0000_0B00`)

## 1. Overview & Binary Contract

`liminika-ffi` (`substrate/interpretation/ffi`, built as `cdylib` + `staticlib` + `rlib`) exposes a minimal, zero-allocation, zero-external-dependency C11/C++20 boundary gate strictly over the pure LiminiKa kernel stack (`liminika-liminal` -> `liminika-kernel` -> `liminika-core`).

Four self-contained headers live under [`ffi/include/liminika/`](../../ffi/include/liminika/), paired with a single-SSOT derived static contract IR at [`ffi/abi_manifest.json`](../../ffi/abi_manifest.json):

- [`liminika.h`](../../ffi/include/liminika/liminika.h): Canonical umbrella header (includes `lmnk_config.h`, `lmnk_types.h`, and `lmnk_abi.h`).
- [`lmnk_config.h`](../../ffi/include/liminika/lmnk_config.h): Portability, natural alignment (`LMNK_ALIGNOF`), visibility (`LMNK_API` / `LMNK_CALL`), `LMNK_NODISCARD`, `LMNK_MAYBE_UNUSED`, `LMNK_NOEXCEPT`, `LMNK_CONSTEXPR`, and `LMNK_STATIC_ASSERT`.
- [`lmnk_types.h`](../../ffi/include/liminika/lmnk_types.h): Version and capability constants, 16 status codes organized into 4 semantic bands, structural capacities, flags, `LMNK_PACK_LANES4(l0, l1, l2, l3)`, **36** zero-padding natural-aligned (`align <= 8 B`) `#[repr(C)]` POD layouts, **13** `LMNK_CONSTEXPR` `lmnk_*_init(void)` constructors for every versioned POD, and compile-time `sizeof`/`alignof` assertions matching `substrate/interpretation/ffi/src/types.rs` 1:1.
- [`lmnk_abi.h`](../../ffi/include/liminika/lmnk_abi.h): Exactly **18** exported `lmnk_*` C-ABI functions (100% reentrant and thread-safe with zero global mutable state).
- [`abi_manifest.json`](../../ffi/abi_manifest.json): Auto-generated RFC 8259 static contract IR derived strictly from `lmnk_types.h`, `lmnk_abi.h`, and `ffi/tests/test_c_abi_smoke.cpp` via `cargo xtask --abi-manifest` / `cargo xtask --sync-maps` for downstream thin language bindings (C++20, Python, C#, Go).

### 1.1 ABI Invariants

- **Version Policy (4-Axis Decoupled)**:
  - `LMNK_ABI_VERSION_MAJOR = 0`, `LMNK_ABI_VERSION_MINOR = 11`, `LMNK_ABI_VERSION_PATCH = 0`.
  - `LMNK_ABI_VERSION_HEX = 0x0000_0B00`, `LMNK_ABI_COMPAT_MASK = 0xFFFF_0000` (major-level bitmask), `LMNK_ABI_VERSION_STRING = "0.11.0"`.
  - `LMNK_CONTAINER_FORMAT_VERSION = 0x0000_0200` (decoupled from C-ABI and crate SemVer; converges monotonically to `0x0001_0000` at `v1.0.0`).
  - SemVer handshake helper `LMNK_ABI_IS_COMPATIBLE(runtime_ver, compiled_ver)` enforces exact minor equality while `major == 0`, and same-major with `runtime_minor >= compiled_minor` for `major >= 1`.
- **Natural Alignment (`<= 8 B`) & Long-Horizon Versioned POD Freeze**:
  - Over-aligned (`align(64)`) C-ABI POD requirements are completely eliminated so standard heap allocators, Python `ctypes`, C# `P/Invoke`, and Go `cgo` interoperate without custom aligned buffers or compiler padding warnings.
  - All **13** `struct_size`-versioned PODs satisfy `sizeof(T) % 8 == 0`, `LMNK_ALIGNOF(T) == LMNK_ALIGNOF(uint64_t)` (`8 B`), `0 B` implicit padding, an 8-byte-aligned trailing `uint64_t reserved_tail` zero-enforced forward-extension reserve, and a matching `LMNK_MAYBE_UNUSED static inline LMNK_CONSTEXPR <type> <prefix>_init(void) LMNK_NOEXCEPT` constructor.
  - `lmnk_container_section_view_t` is a fixed **24-byte** pointer-free descriptor across 32-bit and 64-bit targets (`offset`, `payload_len`, with guaranteed postconditions `offset % 64 == 0`, `payload_len > 0`, and `offset + payload_len <= byte_len`); callers in every language slice container payloads directly from their verified input byte buffer.
  - `lmnk_boundary_pulse_t` is `64 B` (`align(4)`), `lmnk_lacuna_rule_table_t` and `lmnk_reject_filter_t` are `64 B` (`align(1)`, endian-independent), `lmnk_shadow_branch_t` is `16 B` (`align(4)`), and `lmnk_bound_bank_t` is `132 B` (`align(2)`).
- **Bidirectional Prefix-Compat (`struct_size`)**: All **13** versioned `struct_size`-prefixed PODs route through safe byte-level prefix decoding (`decode_prefix_input`) and `MaybeUninit<u8>` output writers (`OutPrefixSlot<'a, T>`) in `ffi_ptr.rs` without forming `&T`/`&mut T` over caller storage:
  - Case A (older caller `caller_size < dll_size`, `>= MIN_PREFIX_SIZE`): reads/writes strictly `caller_size` bytes with Zero-Is-Safest tail fill on input.
  - Case B (newer caller `size_of::<T>() < caller_size <= size_of::<T>() + 256`): enforces zero tail on input (`LMNK_ERR_INVALID_ARGUMENT` on non-zero unknown tail) and zero-fills `dll_size..caller_size` on output while stamping `struct_size = dll_size`.
- **Zero Heap Allocation, Zero Opaque Handles, & Reentrancy**: All kernel state, state banks, rule tables, shadow descriptors, observations, pulses, and buffers are caller-owned fixed-capacity PODs operated directly in place (`0 calls / 0 B` verified across all 18 exports by `substrate/interpretation/ffi/tests/zero_alloc.rs`, zero global mutable state).
- **Zero `void*` & Zero Floating-Point**: Every pointer parameter is strongly typed (`const uint8_t*`, `uint8_t*`, or concrete POD struct pointers), and zero `f32`/`f64` values cross the ABI.
- **Zero-Exception Error Atomicity, Strict `reserved == 0`, & Audited `unsafe` Cap (`<= 18`)**:
  - All pointer inputs route through `substrate/interpretation/ffi/src/ffi_ptr.rs` (3 audited `unsafe` blocks in `ffi_ptr.rs` + 15 pointer-taking exports = **18** total audited `unsafe` blocks under `EA-03`, with zero `assume_init`, zero `transmute`, zero `c_void`, zero `cast_mut`) and check `is_null()`, Strict Provenance `ptr.is_aligned()`, `caller_size`-width byte-range disjointness, leading `uint32_t struct_size`, strict `reserved == 0` across all input PODs, Q15/Q7 numeric ranges, and execute inside root `ffi_guard`/`std::panic::catch_unwind` (converting any panic into `LMNK_ERR_PANIC_CAUGHT`).
  - **Zero exceptions to Error Atomicity**: On ANY non-`LMNK_OK` return across all 18 exports — including `LMNK_ERR_BUFFER_TOO_SMALL` and `LMNK_ERR_NOT_FOUND` — every caller `*out` and `*inout` buffer remains byte-for-byte unchanged. Size-query mode on `lmnk_container_write` (`buf_out == NULL && out_capacity == 0`) validates inputs, writes `*written_out = required`, and returns `LMNK_OK`.
  - `lmnk_shadow_select_best` unconditionally scrubs its pure-byte evaluation scratch buffer before returning across all zone modes.
  - All 4 low-level crates (`liminal`, `kernel`, `core`, `ffi`) pass Strict Provenance Miri with `UB = 0`.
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
| `LMNK_CAP_CONTAINER_CRC32` | `1 << 6` | Container codec supports unified `LMNK` Container (`0x0000_0200`) with strict ascending sections and full header, section-table, and payload CRC32 verification |
| `LMNK_CAP_LACUNA_TABLE_64B` | `1 << 7` | Supports 64-byte flat 256-state `LacunaRuleTable` and monotone `RejectFilter` exports |
| `LMNK_CAP_SHADOW_SELECT` | `1 << 8` | Supports strict width-4 zone-typed `Shadow` selector (`lmnk_shadow_select_best`) |

---

## 2. Exported Function Surface (18 Functions)

Rust exports (`substrate/interpretation/ffi/src/{lib,kernel,lacuna_table,shadow,state_banks,container}.rs`) and C declarations (`ffi/include/liminika/lmnk_abi.h`) are verified together alongside C11/C++20 tests and `ffi/abi_manifest.json`.

### 2.1 Version Handshake & Diagnostics (4 Functions)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_abi_version_hex` | `(void) -> uint32_t` | Returns `0x00000B00U`. |
| `lmnk_abi_version_string` | `(void) -> const char*` | Returns static NUL-terminated `"0.11.0"`. |
| `lmnk_status_to_string` | `(lmnk_status_t) -> const char*` | Maps status code to a static ASCII symbolic name. |
| `lmnk_abi_info` | `(lmnk_abi_info_t* info_out) -> lmnk_status_t` | Validates `info_out->struct_size` (Prefix-Compat, `64 B`) and populates ABI version, capabilities, container constants (`container_signature`, `container_version_hex = 0x0000_0200`), and key POD sizes (`0 alloc`). |

### 2.2 Spatial Kernel Single-Path Arbitration, Topology Finalization & Public Default (5 Functions)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_topology_validate` | `(const lmnk_space_topology_t* topology) -> lmnk_status_t` | Validates a 216-byte `lmnk_space_topology_t` fail-closed (`0 alloc`). |
| `lmnk_topology_finalize` | `(lmnk_space_topology_t* topology_inout) -> lmnk_status_t` | Copies onto stack, checks `port_count <= 16`, derives `valid_port_mask` and `pinned_port_mask` via `recompute_masks()`, validates fail-closed, and writes back strictly on `LMNK_OK` (`0 alloc`, idempotent, unchanged on error). |
| `lmnk_kernel_state_init` | `(uint16_t initial_load_q15, uint8_t residual_floor_q7, lmnk_kernel_state_t* state_out) -> lmnk_status_t` | Initializes a 20-byte `lmnk_kernel_state_t` (`initial_load_q15 <= 32768`, `residual_floor_q7 <= 127`). |
| `lmnk_kernel_step` | `(const lmnk_space_topology_t*, const lmnk_kernel_policy_t*, lmnk_kernel_state_t*, const lmnk_kernel_step_params_t*, lmnk_boundary_pulse_t*, lmnk_kernel_step_decision_t*) -> lmnk_status_t` | Validates topology once via `ValidatedTopologyRef`, executes one single-path `Lv.1` arbitration step (`k <= 1` single best lane), updates `state_inout`, emits a 64-byte (`align(4)`) `lmnk_boundary_pulse_t`, and optionally fills a 32-byte `lmnk_kernel_step_decision_t` (`NULL` permitted). |
| `lmnk_eval_public_default` | `(const lmnk_public_eval_params_t*, lmnk_boundary_pulse_t*) -> lmnk_status_t` | Evaluates a 32-byte Prefix-Compat public packet over the built-in 4-port public default topology (mapping position-preserving `raw_lanes4` under `active_mask` (`@19`, `0..=0x0F`) onto public ports `0..4`, rejecting secret/local/egress-blocking tags or restrictions with `LMNK_ERR_LOCAL_CONTAMINATION`) and emits a 64-byte `lmnk_boundary_pulse_t` (`0 alloc`, `0` runtime dep). |

### 2.3 Universal 64-Byte `LacunaRuleTable`, `RejectFilter` & Width-4 `Shadow` (4 Functions)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_lacuna_table_validate` | `(const lmnk_lacuna_rule_table_t* table) -> lmnk_status_t` | Exhaustively validates all 256 states of a 64-byte (`align(1)`) `LacunaRuleTable` against the 4-partition constitution (`LMNK_ERR_INVALID_STATE` on violation). |
| `lmnk_lacuna_table_eval` | `(const lmnk_lacuna_rule_table_t* table, uint8_t raw_lanes4, uint8_t active_mask, uint8_t* lacuna_out) -> lmnk_status_t` | Evaluates one position-preserving 4-lane byte in `O(1)` time while enforcing `active_mask <= 0x0F` and zero inactive-lane bits (`LMNK_ERR_INVALID_ARGUMENT`) plus the point-wise `ALLOWED[max_in]` constitutional check (`LMNK_ERR_INVALID_STATE`) even if `validate` was skipped. |
| `lmnk_lacuna_table_apply_reject` | `(const lmnk_lacuna_rule_table_t* base, const lmnk_reject_filter_t* filter, lmnk_lacuna_rule_table_t* table_out) -> lmnk_status_t` | Validates all 256 states of `base`, all 256 2-bit codes of `filter` (rejecting code `3` and Arity-0 state-0 veto), enforces strict pointer non-overlap (`LMNK_ERR_POINTER_OVERLAP`), and writes `base o filter` into `table_out`. |
| `lmnk_shadow_select_best` | `(const lmnk_shadow_select_params_t* params, lmnk_shadow_verdict_t* verdict_out) -> lmnk_status_t` | Runs strict width-4 zone-typed `Shadow` convergence (`0 = PublicOnly` via `PublicShadowFrame`, `1 = Confined` via `ConfinedShadowFrame` with unconditional pure-byte stack scrubbing) enforcing `min_size = 80/24 B` with `v1.x` forward-extension tails, `required_mask` non-fallback guards, `VETOED | MASKED` and invalid `required_mask` policy rejection (`LMNK_ERR_POLICY_INVALID`), `CONFINED`-in-`PublicOnly` rejection with `LMNK_ERR_LOCAL_CONTAMINATION`, `why_rejected_mask` accounting, and 4-tier integer total-order tie-breaking. |

### 2.4 In-Place Fixed-Capacity State Banks (2 Functions)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_trace_bank_step` | `(lmnk_trace_bank_t*, const lmnk_trace_bank_step_params_t*, lmnk_trace_bank_step_result_t*) -> lmnk_status_t` | Runs `INIT`, `DEPOSIT`, `RECALL` (with `forbid_tags` / `forbid_restrict` filtering), or `DECAY` directly in place on a caller-owned 256-byte `TraceBank<16>`. |
| `lmnk_bound_bank_observe` | `(lmnk_bound_bank_t*, const lmnk_bound_bank_observe_params_t*, lmnk_bound_summary_t*) -> lmnk_status_t` | Runs `INIT` or `OBSERVE` directly in place on a caller-owned 132-byte (`align(2)`) multi-axis `BoundBank<1..=8>` (enforcing exact `axis_count` and zero unused tails) and emits an 8-byte folded `lmnk_bound_summary_t`. |

### 2.5 Generic `LMNK` Container (`0x0000_0200`) Binary I/O (3 Functions)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_container_write` | `(const lmnk_container_write_params_t*, const lmnk_section_input_t*, size_t section_count, uint8_t* buf_out, size_t out_capacity, size_t* written_out) -> lmnk_status_t` | Encodes typed sections in strict ascending `kind` order (`prev_kind < cur_kind`) into a 64 B-aligned unified `LMNK` Container (`0x0000_0200`, `format_minor == 0` enforced with `LMNK_ERR_VERSION_MISMATCH`). Passing `buf_out == NULL && out_capacity == 0` validates all inputs, writes the exact required byte count into `*written_out`, and returns `LMNK_OK`. Passing `buf_out == NULL && out_capacity > 0` returns `LMNK_ERR_NULL_POINTER`, and `buf_out != NULL && out_capacity < required` returns `LMNK_ERR_BUFFER_TOO_SMALL` leaving both `buf_out` and `*written_out` unchanged. |
| `lmnk_container_verify` | `(const uint8_t* bytes, size_t byte_len, lmnk_container_verify_report_t* report_out) -> lmnk_status_t` | Exhaustively verifies format signature, version (`0x0000_0200`), `profile_kind` (`1..=4` or `>= 0x8000`), `format_minor == 0` (`LMNK_ERR_VERSION_MISMATCH`), flags (`0x0F`), strict ascending section `kind` order, `SectionEntry::flags == 0`, local-vs-portable isolation (`LMNK_ERR_LOCAL_CONTAMINATION`), 64 B alignment, namespaces, and header / section-table / payload CRC32s. `byte_len > LMNK_MAX_CONTAINER_BYTES` returns `LMNK_ERR_INVALID_ARGUMENT`. |
| `lmnk_container_find_section` | `(const uint8_t* bytes, size_t byte_len, uint16_t kind, lmnk_container_section_view_t* view_out) -> lmnk_status_t` | Verifies container and writes a pointer-free 24-byte `lmnk_container_section_view_t` (`offset`, `payload_len`) for section `kind`, or `LMNK_ERR_NOT_FOUND` if absent (leaving `*view_out` unchanged). |

---

## 3. Verified Zero-Padding Natural-Aligned POD Layouts (36 Structs, `align <= 8 B`)

All sizes, alignments, and member offsets below are enforced at compile time on both sides (`LMNK_STATIC_ASSERT` in `lmnk_types.h`, 100% `offsetof` checks in `ffi/tests/test_c_abi_smoke.cpp`, `const _` `offset_of!` assertions in `substrate/interpretation/ffi/src/types.rs`) and exported into [`ffi/abi_manifest.json`](../../ffi/abi_manifest.json):

| C Type (`lmnk_types.h`) | Rust Counterpart | Size (B) | Align (B) | Versioned (`struct_size` + `init()`) |
| :--- | :--- | ---: | ---: | :---: |
| `lmnk_policy_clause_t` | `liminika_liminal::PolicyClause` | `4` | `2` | No |
| `lmnk_tag_clause_t` | `liminika_liminal::TagClause` | `2` | `1` | No |
| `lmnk_scope_frame_t` | `liminika_liminal::ScopeFrame` | `8` | `2` | No |
| `lmnk_port_observation_t` | `liminika_liminal::PortObservation` | `16` | `4` | No |
| `lmnk_boundary_pulse_t` | `liminika_ffi::LmnkBoundaryPulse` | `64` | `4` | No |
| `lmnk_lacuna_rule_table_t` | `liminika_ffi::LmnkLacunaRuleTable` | `64` | `1` | No |
| `lmnk_reject_filter_t` | `liminika_ffi::LmnkRejectFilter` | `64` | `1` | No |
| `lmnk_port_spec_t` | `liminika_kernel::PortSpec` | `4` | `1` | No |
| `lmnk_lane_spec_t` | `liminika_kernel::LaneSpec` | `8` | `2` | No |
| `lmnk_space_topology_t` | `liminika_kernel::SpaceTopology` | `216` | `2` | No |
| `lmnk_physical_bound_spec_t` | `liminika_kernel::PhysicalBoundSpec` | `8` | `2` | No |
| `lmnk_resource_bound_t` | `liminika_kernel::ResourceBound` | `8` | `2` | No |
| `lmnk_energy_trace_t` | `liminika_kernel::EnergyTrace` | `4` | `1` | No |
| `lmnk_kernel_state_t` | `liminika_kernel::KernelState` | `20` | `4` | No |
| `lmnk_residual_policy_t` | `liminika_ffi::LmnkResidualPolicy` | `4` | `1` | No |
| `lmnk_contact_lens_t` | `liminika_kernel::ContactLens` | `16` | `4` | No |
| `lmnk_junction_policy_t` | `liminika_kernel::JunctionPolicy` | `16` | `1` | No |
| `lmnk_trace_slot_t` | `liminika_core::TraceSlot` | `16` | `4` | No |
| `lmnk_bound_summary_t` | `liminika_core::BoundSummary` | `8` | `1` | No |
| `lmnk_trace_bank_t` | `liminika_ffi::LmnkTraceBank` | `256` | `4` | No |
| `lmnk_bound_bank_t` | `liminika_ffi::LmnkBoundBank` | `132` | `2` | No |
| `lmnk_section_input_t` | `liminika_ffi::LmnkSectionInput` | `24` (64b) / `16` (32b) | `ptr` | No |
| `lmnk_shadow_branch_t` | `liminika_ffi::LmnkShadowBranch` | `16` | `4` | No |
| `lmnk_abi_info_t` | `liminika_ffi::LmnkAbiInfo` | `64` | `8` | Yes (`64`, `lmnk_abi_info_init`) |
| `lmnk_kernel_policy_t` | `liminika_ffi::LmnkKernelPolicy` | `64` | `8` | Yes (`64`, `lmnk_kernel_policy_init`) |
| `lmnk_kernel_step_params_t` | `liminika_ffi::LmnkKernelStepParams` | `288` | `8` | Yes (`288`, `lmnk_kernel_step_params_init`) |
| `lmnk_kernel_step_decision_t` | `liminika_ffi::LmnkKernelStepDecision` | `32` | `8` | Yes (`32`, `lmnk_kernel_step_decision_init`) |
| `lmnk_public_eval_params_t` | `liminika_ffi::LmnkPublicEvalParams` | `32` | `8` | Yes (`32`, `lmnk_public_eval_params_init`) |
| `lmnk_trace_bank_step_params_t` | `liminika_ffi::LmnkTraceBankStepParams` | `40` | `8` | Yes (`40`, `lmnk_trace_bank_step_params_init`) |
| `lmnk_trace_bank_step_result_t` | `liminika_ffi::LmnkTraceBankStepResult` | `32` | `8` | Yes (`32`, `lmnk_trace_bank_step_result_init`) |
| `lmnk_bound_bank_observe_params_t` | `liminika_ffi::LmnkBoundBankObserveParams` | `104` | `8` | Yes (`104`, `lmnk_bound_bank_observe_params_init`) |
| `lmnk_container_write_params_t` | `liminika_ffi::LmnkContainerWriteParams` | `32` | `8` | Yes (`32`, `lmnk_container_write_params_init`) |
| `lmnk_container_verify_report_t` | `liminika_ffi::LmnkContainerVerifyReport` | `64` | `8` | Yes (`64`, `lmnk_container_verify_report_init`) |
| `lmnk_container_section_view_t` | `liminika_ffi::LmnkContainerSectionView` | `24` | `8` | Yes (`24`, `lmnk_container_section_view_init`) |
| `lmnk_shadow_select_params_t` | `liminika_ffi::LmnkShadowSelectParams` | `80` | `8` | Yes (`80`, `lmnk_shadow_select_params_init`) |
| `lmnk_shadow_verdict_t` | `liminika_ffi::LmnkShadowVerdict` | `24` | `8` | Yes (`24`, `lmnk_shadow_verdict_init`) |

---

## 4. Four-State `Lacuna` & Four-Band Status Codes

### 4.1 Four-State `Lacuna` (`LMNK_LACUNA_*`)

| Constant | Value | Meaning |
| :--- | :---: | :--- |
| `LMNK_LACUNA_UNOBSERVED` | `0` | Non-interfering absence of observation (no input signal) |
| `LMNK_LACUNA_INTERIOR` | `1` | Observed inside the interior deadband (nominal shortcut eligible) |
| `LMNK_LACUNA_EXTERIOR` | `2` | Observed beyond the interior deadband (isolated processing) |
| `LMNK_LACUNA_UNDEFINED` | `3` | Fault or invariant violation (immediate fail-closed isolation) |

### 4.2 Status Codes (`lmnk_status_t`, 16 Codes in 4 Semantic Bands)

Validation priority across all 18 exports follows one canonical 7-stage order (with every mutable `&mut` borrow deferred strictly until after all overlap checks pass):
1. All required top-level pointers non-`NULL` (`-2`) (including `sections` when `section_count > 0` and `buf_out` when `out_capacity > 0` in `lmnk_container_write`).
2. All non-`NULL` top-level pointers satisfy natural alignment (`-3`) (including optional `decision_out` and `sections` even when `section_count == 0`).
3. Hard span caps (`-1`: `byte_len > LMNK_MAX_CONTAINER_BYTES`, `out_capacity > isize::MAX`, `section_count > LMNK_MAX_CONTAINER_SECTIONS`) and immutable leading `struct_size` Prefix-Compat bounds (`-4`) for every versioned POD.
4. Full `caller_size`-width pairwise `mut x mut` and `mut x in` pointer overlap checks (`-7`), followed on `lmnk_container_write` (`section_count > 0`) by the nested section-payload sub-stage: `payload == NULL` (`-2`) -> per-section reserved / `1..=64 MiB` / cumulative `64 MiB` bounds (`-1`) -> `payload[i]` disjointness against `buf_out`/`written_out` (`-7`; read-only `payload[i] == payload[j]` sharing permitted).
5. Prefix-Compat Case B unknown tail bytes zero, `reserved`/`reserved_tail == 0`, scalar bounds, unknown ops/flags/profiles, `Lanes4` / `RejectFilter` / `PortObservation` wire validity (`-1`).
6. Domain policy (`-14`) -> format version (`-20`) -> topology (`-11`, plus topology-dependent `scope` `-1`) -> live state / rule-table invariants (`-10`).
7. Zone/confinement checks (`-30`), container structural parsing (`-21`), absent section (`-13`), bank capacity exhaustion (`-12`), and insufficient output buffer (`-5`).

| Band | Code | Constant | Meaning |
| :--- | ---: | :--- | :--- |
| Success (`0`) | `0` | `LMNK_OK` | Success (including `lmnk_container_write(NULL, 0)` size query) |
| Band 1: Call / Boundary (`-1..-9`) | `-1` | `LMNK_ERR_INVALID_ARGUMENT` | Out-of-range scalar/observation value, non-zero reserved byte, unknown op/flag, or `byte_len > LMNK_MAX_CONTAINER_BYTES` |
| Band 1: Call / Boundary (`-1..-9`) | `-2` | `LMNK_ERR_NULL_POINTER` | Unexpected `NULL` pointer (including `lmnk_container_write(NULL, >0)`) |
| Band 1: Call / Boundary (`-1..-9`) | `-3` | `LMNK_ERR_ALIGNMENT` | Pointer did not satisfy required natural alignment |
| Band 1: Call / Boundary (`-1..-9`) | `-4` | `LMNK_ERR_STRUCT_SIZE` | Leading `struct_size` did not satisfy Prefix-Compat bounds for this ABI version |
| Band 1: Call / Boundary (`-1..-9`) | `-5` | `LMNK_ERR_BUFFER_TOO_SMALL` | Caller buffer smaller than required bytes (outputs left untouched) |
| Band 1: Call / Boundary (`-1..-9`) | `-6` | `LMNK_ERR_PANIC_CAUGHT` | Internal panic trapped at FFI boundary |
| Band 1: Call / Boundary (`-1..-9`) | `-7` | `LMNK_ERR_POINTER_OVERLAP` | Caller-supplied input/output pointer ranges overlapped where strict disjointness is required |
| Band 2: Domain / State (`-10..-19`) | `-10` | `LMNK_ERR_INVALID_STATE` | Caller-supplied state POD or rule table violated structural invariants |
| Band 2: Domain / State (`-10..-19`) | `-11` | `LMNK_ERR_TOPOLOGY_INVALID` | `SpaceTopology` failed structural, mask, or TCAM validation |
| Band 2: Domain / State (`-10..-19`) | `-12` | `LMNK_ERR_CAPACITY_EXHAUSTED` | Fixed-capacity state bank saturated (e.g., all slots pinned) |
| Band 2: Domain / State (`-10..-19`) | `-13` | `LMNK_ERR_NOT_FOUND` | Requested container section or entry absent |
| Band 2: Domain / State (`-10..-19`) | `-14` | `LMNK_ERR_POLICY_INVALID` | Policy parameters (`KernelPolicy`, `PhysicalBoundSpec`, `ResidualPolicy`, or `Shadow` mask/flag policy combination) violated domain constraints |
| Band 3: Wire / Container (`-20..-29`) | `-20` | `LMNK_ERR_VERSION_MISMATCH` | Container `version` did not match `0x0000_0200` or `format_minor != 0` |
| Band 3: Wire / Container (`-20..-29`) | `-21` | `LMNK_ERR_CONTAINER_CORRUPTED` | Container format signature, alignment, span, reserved bytes, or CRC32 failed |
| Band 4: Confinement / Security (`-30..-39`) | `-30` | `LMNK_ERR_LOCAL_CONTAMINATION` | Confidential/local/egress-blocked data crossed a public-only or portable boundary |

---

## 5. Build, Link & Test (`ffi/`)

The standalone C11 example lives in [`ffi/examples/minimal_kernel_example.c`](../../ffi/examples/minimal_kernel_example.c), the C++20 smoke and 6-pillar adversarial suites live in [`ffi/tests/test_c_abi_smoke.cpp`](../../ffi/tests/test_c_abi_smoke.cpp) and [`ffi/tests/test_c_abi_adversarial.cpp`](../../ffi/tests/test_c_abi_adversarial.cpp), and the zero-`pip` Python `>= 3.10` `ctypes` bindings and mirrored 6-pillar adversarial suite live under [`ffi/bindings/python/`](../../ffi/bindings/python/README.md).

```bash
# 1. Build liminika-ffi static/shared library
cargo build --locked --release -p liminika-ffi

# 2. Configure and build C11/C++20 targets via ffi/CMakeLists.txt (add -DLMNK_TEST_SHARED=ON for cdylib + Python tests)
cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release -DLMNK_TEST_SHARED=ON
cmake --build build --config Release

# 3. Execute CTest (3 static tests with -DLMNK_TEST_SHARED=OFF; 6 tests incl. shared C++20 + Python with -DLMNK_TEST_SHARED=ON)
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

On Windows, run from a Visual Studio x64 Developer Command Prompt (`vcvars64.bat`). Header self-containment and `clang-format` compliance can also be checked with `cargo xtask --check-cpp`, and `ffi/abi_manifest.json` freshness is enforced by `cargo xtask --check`.
