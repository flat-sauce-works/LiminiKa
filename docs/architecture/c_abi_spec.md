# LiminiKa C-ABI Specification (`v0.6.0` / `0x0000_0600`)

## 1. Overview & Binary Compatibility Contract

`liminika-core` exposes a compact, `#![no_std]`, zero-allocation-on-hot-path C11/C++20 ABI defined across three self-contained headers under [`include/liminika/`](../../include/liminika/):

- [`lmnk_config.h`](../../include/liminika/lmnk_config.h): Portability, alignment (`LMNK_ALIGN_PREFIX`/`LMNK_ALIGN_SUFFIX`/`LMNK_ALIGNAS`/`LMNK_ALIGNOF`), visibility (`LMNK_API`/`LMNK_CALL`), `LMNK_NODISCARD`, `LMNK_RESTRICT`, `LMNK_NOEXCEPT`, and `LMNK_STATIC_ASSERT` macros.
- [`lmnk_types.h`](../../include/liminika/lmnk_types.h): Canonical version/capability constants, status codes, flags (`161` compile-time verified constants across `24` covered macro prefixes), `7` `static inline` tagged-pointer helpers, device-ready POD structures, versioned parameter/report/view structs, and compile-time `sizeof`/`alignof`/`offsetof` assertions.
- [`lmnk_abi.h`](../../include/liminika/lmnk_abi.h): Exactly **33** exported `lmnk_*` C-ABI functions.

### 1.1 ABI Invariants

- **Version & Pre-1.0 Compatibility Policy**:
  - `LMNK_ABI_VERSION_MAJOR = 0`, `LMNK_ABI_VERSION_MINOR = 6`, `LMNK_ABI_VERSION_PATCH = 0`.
  - `LMNK_ABI_VERSION_HEX = 0x0000_0600`, `LMNK_ABI_COMPAT_MASK = 0xFFFF_FF00`, `LMNK_ABI_COMPAT_VERSION_HEX = 0x0000_0600`, `LMNK_ABI_VERSION_STRING = "0.6.0"`.
  - Active topology digest: `CORE_TOPOLOGY.topology_crc32 = 0xB8B667A4` (`LMNK_DAG_FLAG_UNIDIRECTIONAL_LIMINAL_ROOT | SPINE_EGO_ISOLATED | AXIOM_CUT_LACUNA_ORTHOGONAL | NO_STD_CORE | THREE_DRIVERS_ISOLATED`).
  - Writers stamp exact `LMNK_ABI_VERSION_HEX`. Readers enforce `is_compatible_abi_version`: `file_version != 0`, identical `MAJOR.MINOR` prefix (`& 0xFFFF_FF00`), and `file_patch <= runtime_patch`.
- **Zero `void*` Surface**: All tensor buffers use strongly typed `float*` / `const float*`, byte buffers use `uint8_t*` / `const uint8_t*`, and opaque contexts use `lmnk_context_handle_t` (`struct LmnkContextOpaque*`).
- **Mandatory Result Checking**: Every exported function carries `LMNK_NODISCARD`.
- **Bidirectional `struct_size` Fail-Closed Envelopes**: All versioned parameter, report, and view structs carry a leading `uint32_t struct_size` initialized by the caller to `sizeof(T)` and validated fail-closed on both input and output paths.
- **Strict Provenance**: `lmnk_rank1_descriptor_t` (`32 B`, `align(32)`) stores index-based `lmnk_arena_span_t { uint32_t offset; uint32_t len; }` (`8 B`) pairs resolved against a caller-provided `const float* arena` pointer with zero integer-to-pointer casts.
- **Endianness & Zero Implicit Padding**: Canonical wire byte order is Little-Endian. Portable POD types use fixed-width primitives only with explicit zero-validated reserved bytes.
- **Retired Legacy Symbols (`0x0000_0600`)**: `lmnk_boundary_signal_t`, `lmnk_core_state_stack_t`, `lmnk_distortion_delta_t`, `LMNK_SECTION_LOGICAL_PFRAMES` (`7U`), `LMNK_BOUNDARY_EMIT_FLAG_IRREVERSIBLE_INTENT` (`LMNK_BOUNDARY_EMIT_KNOWN_FLAGS = 0`), and the duplicate `LMNK_SPINE_DECODE_FLAG_REWARD_OVERRIDE` alias have been removed.

### 1.2 Capability Flags (`lmnk_abi_info_t.capability_flags`)

| Constant | Bit | Meaning |
| :--- | :---: | :--- |
| `LMNK_CAP_SWAR_BASELINE` | `1 << 0` | Portable Little-Endian SWAR baseline support |
| `LMNK_CAP_SIMD_AVX2` | `1 << 1` | x86_64 AVX2 vector acceleration active |
| `LMNK_CAP_SIMD_NEON` | `1 << 2` | AArch64 NEON vector acceleration active |
| `LMNK_CAP_SIMD_WASM128` | `1 << 3` | WebAssembly 128-bit SIMD active |
| `LMNK_CAP_ZERO_ALLOC_CORE` | `1 << 4` | Strict `#![no_std]` zero-allocation hot path |
| `LMNK_CAP_INPLACE_CONTEXT_INIT` | `1 << 5` | Caller-buffered zero-heap `in_place` context lifecycle |

---

## 2. Exported Function Surface (33 Functions)

Rust exports (`src/core/src/runtime/abi/{runtime,kernels,space}.rs`) and C declarations (`include/liminika/lmnk_abi.h`) are verified 1:1 by `cargo xtask --check`, alongside all `161` public C-ABI constants across `24` macro prefixes.

### 2.1 Handshake & Configuration (6 Functions)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_abi_version_hex` | `(void) -> uint32_t` | Returns `0x00000600U`. |
| `lmnk_abi_version_string` | `(void) -> const char*` | Returns static NUL-terminated `"0.6.0"`. |
| `lmnk_status_to_string` | `(lmnk_status_t) -> const char*` | Maps status code to static ASCII symbol string. |
| `lmnk_abi_info` | `(lmnk_abi_info_t* info_out) -> lmnk_status_t` | Populates ABI version, `RuntimeContext` size (`4,224 B`) / align (`64`), snapshot budget (`640 B`), `space_board_size` (`1,152 B`), `space_map_size` (`128 B`), `topology_crc32` (`0xB8B667A4`), and capabilities. |
| `lmnk_config_init_default` | `(lmnk_config_t* config) -> lmnk_status_t` | Initializes canonical default `lmnk_config_t` (`64 B`). |
| `lmnk_config_validate` | `(const lmnk_config_t* config) -> lmnk_status_t` | Branchlessly validates `struct_size`, dimensions (`head_dim == 0` permitted for non-LLM contexts), scales, and capacities. |

### 2.2 `RuntimeContext` Lifecycle, Policy, Decode, State & Snapshot (12 Functions)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_context_init_in_place` | `(const lmnk_config_t*, uint8_t* mem_out, size_t mem_bytes)` | Initializes a `RuntimeContext` (`4,224 B`, 64 B aligned) in caller-owned memory (`0 alloc`). |
| `lmnk_context_deinit_in_place` | `(lmnk_context_handle_t context)` | Volatile-zeroizes all `4,224 B` and tears down an `in_place` context. |
| `lmnk_context_create` | `(const lmnk_config_t*, lmnk_context_handle_t* context_out)` | Heap-allocates and initializes a boxed `RuntimeContext` (`alloc` feature). |
| `lmnk_context_destroy` | `(lmnk_context_handle_t context)` | Volatile-zeroizes and frees a boxed `RuntimeContext`. |
| `lmnk_context_reset` | `(lmnk_context_handle_t context)` | Resets dynamic turn/substrate state while preserving immutable host pin floors. |
| `lmnk_context_configure_policy` | `(lmnk_context_handle_t, const lmnk_runtime_policy_t*)` | Atomically updates spine, compute pool, envelope, and/or Ego symmetry policy (`LMNK_POLICY_FLAG_{SPINE,COMPUTE_POOL,ENVELOPE,EGO}`). |
| `lmnk_context_begin_turn` | `(lmnk_context_handle_t, const lmnk_turn_begin_params_t*)` | Initializes per-turn guard / unobserved lock flags (`LMNK_TURN_FLAG_*`). |
| `lmnk_context_step_decode` | `(lmnk_context_handle_t, const lmnk_decode_step_params_t*, lmnk_decode_step_report_t*)` | Executes one decode control step (`Spine` + `Envelope` + `DistortionTension`), stamping pulse tension transitions and returning dispatch mask, veto mask, and logits observe directive. |
| `lmnk_context_get_state` | `(lmnk_context_handle_t, lmnk_runtime_state_view_t*)` | Copies an abstracted read-only `64 B` runtime state snapshot (spine pins, bypass status, envelope contraction/breach/baseline, and Ego tension/scale/last-pulse status). |
| `lmnk_context_emit_boundary_pulse` | `(lmnk_context_handle_t, const lmnk_boundary_emit_params_t*, lmnk_boundary_pulse_t*)` | Emits a unified `64 B` POD `lmnk_boundary_pulse_t` (`0 alloc`, `0 fdiv`, `flags == 0`). |
| `lmnk_context_serialize` | `(lmnk_context_handle_t, uint8_t* buffer, size_t* buffer_size)` | Two-pass sizing or serialization into a `640 B` unified `.lmnkc` (`"LMNK"`) snapshot container (`512 B` payload). |
| `lmnk_context_deserialize` | `(const uint8_t* buffer, size_t buffer_size, lmnk_context_handle_t* context_out)` | Verifies header, ABI version, `topology_crc32`, and CRC32, restoring context (`core_primitives`, `ego_symmetry`, `distortion_tension`, `system_spine`, `envelope`, `last_boundary_pulse`) while enforcing host pin floors. |

### 2.3 Hot-Path Kernels, Lacuna & Standalone Envelope (6 Functions)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_rope_steer_q` | `(const lmnk_rope_steer_params_t*)` | In-place query-only ($Q$) $SO(2)$ RoPE phase rotation (`float*`, Q0.7 deltas, clamped or unclamped). |
| `lmnk_rope_procrustes_q7` | `(const lmnk_rope_procrustes_params_t*)` | Recovers per-head Q0.7 phase deltas between `q_before` and `q_after` (`float*`). |
| `lmnk_rank1_eval` | `(const lmnk_rank1_eval_params_t*)` | Evaluates arena-indexed Rank-1 residual injection (`lmnk_rank1_descriptor_t` + `const float* arena`). |
| `lmnk_gateway_steer` | `(const lmnk_gateway_steer_params_t*)` | Synthesizes 2-origin (Fact/Persona) gateway steering, updates `lmnk_pointer_trail_t`, and applies query rotation. |
| `lmnk_lacuna_partition_eval` | `(const lmnk_lacuna_eval_params_t*, lmnk_lacuna_partition_t*)` | Branchlessly evaluates 8-granule 4-state `Lacuna` partition masks. |
| `lmnk_envelope_step` | `(lmnk_envelope_state_t*, const lmnk_envelope_step_params_t*, lmnk_envelope_feedback_t*)` | Evaluates one Tier-1 standalone safety-envelope step (`0 alloc`, `0 fdiv`) directly on `lmnk_envelope_state_t` using a `128 B` `lmnk_envelope_step_params_t` carrying `lmnk_boundary_pulse_t`. |

### 2.4 Generic Unified `.lmnkc` (`"LMNK"`) Container I/O (3 Functions)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_container_write` | `(const lmnk_container_write_params_t*)` | Writes a 64 B-aligned `.lmnkc` (`"LMNK"`) container stamped with active ABI version, `CORE_TOPOLOGY.topology_crc32`, and IEEE 802.3 CRC32s. |
| `lmnk_container_verify` | `(const uint8_t* bytes, size_t byte_len, lmnk_container_verify_report_t*)` | Validates container bounds, magic, ABI version, `topology_crc32`, section-kind namespaces, monotonic aligned spans, duplicate kinds, and CRC32s. |
| `lmnk_container_find_section` | `(const uint8_t* bytes, size_t byte_len, uint16_t kind, lmnk_container_section_view_t*)` | Verifies container and returns a zero-copy pointer/length view of section `kind` (or `LMNK_ERR_ANCHOR_NOT_FOUND`). |

### 2.5 Composite Space Map, Shared Board & 16-Slot Composition (6 Functions)

| Function | Signature Summary | Purpose |
| :--- | :--- | :--- |
| `lmnk_space_map_verify` | `(const lmnk_space_map_t* map)` | Verifies structural invariants, monotonic restrictions, topology binding, `public_base_crc32`, and `active_map_crc32` on a `128 B` `lmnk_space_map_t` (`0 alloc`). |
| `lmnk_space_board_init` | `(const lmnk_space_map_t* map, lmnk_composite_space_board_t* board_out)` | Validates `map` and initializes a `1,152 B` `lmnk_composite_space_board_t` bound to `map->active_map_crc32` (`0 alloc`). |
| `lmnk_space_board_record_observation` | `(lmnk_composite_space_board_t*, const lmnk_space_observation_params_t*)` | Records one slot observation on `board_inout` and executes two-pass upward restriction taint propagation. |
| `lmnk_space_board_step` | `(lmnk_composite_space_board_t*, lmnk_envelope_state_t*, const lmnk_space_board_step_params_t*, lmnk_boundary_pulse_t*)` | Evaluates one composite-space arbitration step (`Spine` -> optional `Ego` -> `Envelope` -> upward taint propagation) and outputs the resolved `64 B` `lmnk_boundary_pulse_t`. |
| `lmnk_space_board_project_external_io` | `(const lmnk_composite_space_board_t*, uint16_t slot_idx, lmnk_boundary_pulse_t*)` | Projects `slot_idx`'s pulse through an external I/O aperture; zero-clears `*pulse_out` and returns `LMNK_ERR_EGRESS_BLOCKED` whenever local suffix or `NO_EGRESS` taint blocks egress. |
| `lmnk_compose_signed_slots_16x64` | `(const lmnk_compose_slots_params_t*, lmnk_composed_phase_deltas_t*)` | Non-saturating signed $\mathfrak{so}(2)$ composition over up to 16 Q0.7 slot profiles (`16 × 64` heads) normalized by $\max(W_{\mathrm{source}}, W_{\mathrm{active}})$ into dual-precision Q0.7 + sub-LSB Q0.15 deltas (`192 B`, `align(64)`, `0 alloc`, `0 fdiv`). |

### 2.6 Header-Only Tagged Pointer Helpers (7 `static inline` Functions)

Defined in `lmnk_types.h` (`0` FFI call overhead): `lmnk_tagged_ptr_pack`, `lmnk_tagged_ptr_unpack_addr`, `lmnk_tagged_ptr_unpack_tag`, `lmnk_tagged_ptr_unpack_phase`, `lmnk_tagged_ptr_pack_action`, `lmnk_tagged_ptr_unpack_action_mode`, `lmnk_tagged_ptr_unpack_attractor_slot`.

---

## 3. Verified Memory Layouts (`v0.6.0`)

### 3.1 `RuntimeContext` Layout (`4,224 B` / `66 CL`)

`RuntimeContext` is `#[repr(C, align(64))]`, `!needs_drop`, sized at **`4,224 B`** (`66` cache lines, ordered Hot → Warm → Cold):

- `raw_config` (`RuntimeConfig`, `64 B`) @ offset `0`
- `core_primitives` (`CorePrimitiveState`, `64 B`) @ offset `64`
- `envelope` (`EnvelopeState`, `64 B`) @ offset `256`
- `system_spine` (`SystemSpineState`, `32 B`) @ offset `320`
- `envelope_bounds` (`EnvelopeBounds`, `32 B`) @ offset `352`
- `last_boundary_pulse` (`BoundaryPulse`, `64 B`) @ offset `384`
- `distortion_tension` (`DistortionTension`, `32 B`) @ offset `512`
- `ego_symmetry` (`EgoSymmetryConfig`, `16 B`) @ offset `544`
- `derived_config` (`24 B`) @ offset `608`
- `allocation_mode` (`u8`) @ offset `670`
- `telemetry` (`CoreTelemetryBank`, `512 B` / `8 CL`, `0` implicit padding) @ offset `3712`

### 3.2 `lmnk_runtime_policy_t` & `lmnk_runtime_state_view_t` Ego Extensions (`64 B` each)

- **`lmnk_runtime_policy_t` (`64 B`, `align(8)`)**: Enables atomic Ego updates via `LMNK_POLICY_FLAG_EGO = 1 << 3` (`ego_config_flags @ 55`, `ego_seed_hash @ 56..60`, `ego_requested_scale_q7 @ 60`, `ego_repulse_center_q7 @ 61`, `ego_min_conflict_delta_q7 @ 62`, `reserved[1] @ 63`).
- **`lmnk_runtime_state_view_t` (`64 B`, `align(8)`)**: Exposes live Ego & pulse telemetry (`ego_tension_q7 @ 56`, `effective_ego_scale_q7 @ 57`, `ego_tension_state_code @ 58`, `last_pulse_trigger_code @ 59`, `last_pulse_flags @ 60..62`, `reserved[2] @ 62..64`).

### 3.3 Canonical Struct Sizes & Alignments

| C Type (`lmnk_types.h`) | Rust Type (`liminika-core`) | Size (B) | Align (B) | Leading `struct_size` |
| :--- | :--- | ---: | ---: | :---: |
| `lmnk_arena_span_t` | `ArenaSpan` | `8` | `4` | No (POD) |
| `lmnk_space_node_desc_t` | `SpaceNodeDesc` | `6` | `1` | No (POD) |
| `lmnk_rank1_descriptor_t` | `Rank1Descriptor` | `32` | `32` | No (POD) |
| `lmnk_lacuna_partition_t` | `LacunaPartition8` | `16` | `16` | No (POD) |
| `lmnk_boundary_pulse_t` | `BoundaryPulse` | `64` | `64` | No (POD) |
| `lmnk_ego_symmetry_config_t` | `EgoSymmetryConfig` | `16` | `16` | No (POD) |
| `lmnk_space_map_t` | `LiminalSpaceMap` | `128` | `64` | No (POD) |
| `lmnk_composite_space_board_t` | `CompositeSpaceBoard` | `1,152` | `64` | No (POD) |
| `lmnk_composed_phase_deltas_t` | `ComposedPhaseDeltas64` | `192` | `64` | No (POD) |
| `lmnk_envelope_bounds_t` | `EnvelopeBounds` | `32` | `32` | No (POD) |
| `lmnk_envelope_feedback_t` | `EnvelopeFeedback` | `16` | `16` | No (POD) |
| `lmnk_envelope_state_t` | `EnvelopeState` | `64` | `64` | No (POD) |
| `lmnk_system_pressure_reading_t` | `SystemPressureReading` | `8` | `2` | No (POD) |
| `lmnk_compute_dispatch_mask_t` | `ComputeDispatchMask` | `40` | `8` | No (POD) |
| `lmnk_spine_decode_input_t` | `SpineDecodeInput` | `32` | `16` | No (POD) |
| `lmnk_distortion_tension_t` | `DistortionTension` | `32` | `16` | No (POD) |
| `lmnk_pointer_trail_t` | `PointerTrail` | `128` | `64` | No (POD) |
| `lmnk_gateway_frame_t` | `GatewayFrame` | `128` | `64` | No (POD) |
| `lmnk_phase_anchor_record_t` | `PhaseAnchorRecord` | `128` | `64` | No (POD) |
| `lmnk_container_header_t` | `LmnkContainerHeader` | `64` | `64` | No (POD) |
| `lmnk_section_entry_t` | `LmnkSectionEntry` | `16` | `16` | No (POD) |
| `lmnk_topology_matrix_t` | `LiminalTopologyMatrix` | `64` | `64` | No (POD) |
| `lmnk_config_t` | `RuntimeConfig` | `64` | `64` | Yes (`64`) |
| `lmnk_abi_info_t` | `lmnk_abi_info_t` | `64` | `8` | Yes (`64`) |
| `lmnk_runtime_policy_t` | `lmnk_runtime_policy_t` | `64` | `8` | Yes (`64`) |
| `lmnk_turn_begin_params_t` | `lmnk_turn_begin_params_t` | `16` | `4` | Yes (`16`) |
| `lmnk_decode_step_params_t` | `lmnk_decode_step_params_t` | `48` | `16` | Yes (`48`) |
| `lmnk_decode_step_report_t` | `lmnk_decode_step_report_t` | `64` | `8` | Yes (`64`) |
| `lmnk_runtime_state_view_t` | `lmnk_runtime_state_view_t` | `64` | `8` | Yes (`64`) |
| `lmnk_envelope_step_params_t` | `lmnk_envelope_step_params_t` | `128` | `64` | Yes (`128`) |
| `lmnk_boundary_emit_params_t` | `lmnk_boundary_emit_params_t` | `16` | `4` | Yes (`16`) |
| `lmnk_lacuna_eval_params_t` | `lmnk_lacuna_eval_params_t` | `24` | `4` | Yes (`24`) |
| `lmnk_container_verify_report_t` | `lmnk_container_verify_report_t` | `40` | `8` | Yes (`40`) |
| `lmnk_space_observation_params_t` | `lmnk_space_observation_params_t` | `32` | `16` | Yes (`32`) |
| `lmnk_space_board_step_params_t` | `lmnk_space_board_step_params_t` | `96` | `32` | Yes (`96`) |
| `lmnk_compose_slots_params_t` | `lmnk_compose_slots_params_t` | `40` (64b) / `36` (32b) | `ptr` | Yes (`sizeof`) |

---

## 4. 4-State `Lacuna`, Attribution Tags & Status Codes

### 4.1 Canonical 4-State `Lacuna` (`LMNK_LACUNA_*`)

| Constant | Value | Epistemic Meaning |
| :--- | :---: | :--- |
| `LMNK_LACUNA_UNOBSERVED` | `0` | Zero-aperture non-observation (`APERTURE_ZERO`, no OOD bleed) |
| `LMNK_LACUNA_SELF_REF` | `1` | Stationary self-reference inside deadband (shortcut eligible) |
| `LMNK_LACUNA_EXTERIOR` | `2` | Observed exterior delta staged in isolated sandbox lanes |
| `LMNK_LACUNA_UNDEFINED` | `3` | Non-finite or out-of-range fault (`fail-closed` isolation) |

### 4.2 3-Bit Attribution Tag (`LMNK_ATTRIBUTION_TAG(primitive, driver)`)

- Bit `0`: `LMNK_PRIMITIVE_LIMINAL = 0`, `LMNK_PRIMITIVE_STIGMERGY = 1`.
- Bits `1..=2`: `LMNK_DRIVER_SYSTEM = 0`, `LMNK_DRIVER_EGO = 1`, `LMNK_DRIVER_ENVELOPE = 2`.

### 4.3 Status Codes (`lmnk_status_t`, 29 Codes)

| Code | Name | Meaning |
| ---: | :--- | :--- |
| `0` | `LMNK_OK` | Success |
| `-1` | `LMNK_ERR_INVALID_ARGUMENT` | Invalid argument, unknown flag, or `struct_size` mismatch |
| `-2` | `LMNK_ERR_OUT_OF_MEMORY` | Cold-path allocation failure |
| `-3` | `LMNK_ERR_BUFFER_TOO_SMALL` | Output buffer smaller than required bytes |
| `-4` | `LMNK_ERR_PANIC_CAUGHT` | Internal panic trapped at FFI boundary |
| `-5` | `LMNK_ERR_NULL_POINTER` | Unexpected `NULL` pointer |
| `-6` | `LMNK_ERR_INVALID_STATE` | Invalid lifecycle state (e.g., `deinit` on boxed handle) |
| `-7` | `LMNK_ERR_VERSION_MISMATCH` | Incompatible ABI or container version |
| `-8` | `LMNK_ERR_ALIGNMENT` | Required alignment violated |
| `-9` | `LMNK_ERR_IO_FAILURE` | Storage or I/O error |
| `-10` | `LMNK_ERR_SUBSTRATE_FULL` | Substrate lane capacity saturated |
| `-11` | `LMNK_ERR_NOT_IMPLEMENTED` | Feature unavailable in current build |
| `-20` | `LMNK_ERR_ANCHOR_NOT_FOUND` | Anchor ID or container section kind absent |
| `-30` | `LMNK_ERR_PHASE_OVERFLOW` | Phase accumulation exceeded bound |
| `-31` | `LMNK_ERR_PHASE_STEP_UNDERFLOW` | Phase step below minimum filter threshold |
| `-40` | `LMNK_ERR_ENTROPY_SINGULARITY` | Numerical singularity in entropy evaluation |
| `-50` | `LMNK_ERR_CONTAINER_CORRUPTED` | Container magic, section kind, span, or CRC32 check failed |
| `-51` | `LMNK_ERR_STORAGE_MAP_FAILED` | Storage buffer mapping failed |
| `-52` | `LMNK_ERR_TOPOLOGY_MISMATCH` | Container `topology_crc32` mismatches active `CORE_TOPOLOGY` |
| `-60` | `LMNK_ERR_SUBHEAD_ROUTING_FAILED` | Sub-head group routing failed |
| `-70` | `LMNK_ERR_KV_KEYFRAME_SEEK_FAILED` | Keyframe index lookup or seek failed |
| `-80` | `LMNK_ERR_OBSTRUCTION_UNRESOLVED` | Unresolved cohomological obstruction |
| `-90` | `LMNK_ERR_EXTENSION_NOT_LOADED` | Extension slot inactive |
| `-91` | `LMNK_ERR_LEDGER_FULL` | Fast-path ledger ring saturated |
| `-100` | `LMNK_ERR_SPACE_MAP_INVALID` | `LiminalSpaceMap` structural, restriction, or CRC32 check failed |
| `-101` | `LMNK_ERR_EGRESS_BLOCKED` | External I/O projection blocked by local suffix or `NO_EGRESS` taint |
| `-102` | `LMNK_ERR_LOCAL_CONTAMINATION` | Local-only space or artifact rejected from portable package |
| `-103` | `LMNK_ERR_EPHEMERAL_PERSIST_DENIED` | Ephemeral-tainted state rejected from persistent serialization |
| `-0x7FFFFFFF` | `LMNK_ERR_UNKNOWN` | Unknown internal error |

---

## 5. Minimal C11 Zero-Heap Usage Pattern

```c
#include "liminika/lmnk_abi.h"
#include <stdalign.h>
#include <string.h>

int main(void) {
    lmnk_abi_info_t info;
    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    if (LMNK_FAILED(lmnk_abi_info(&info))) {
        return 1;
    }

    lmnk_config_t cfg;
    if (LMNK_FAILED(lmnk_config_init_default(&cfg))) {
        return 2;
    }

    alignas(64) uint8_t ctx_buf[4224];
    if (info.context_size > sizeof(ctx_buf)) {
        return 3;
    }
    if (LMNK_FAILED(lmnk_context_init_in_place(&cfg, ctx_buf, sizeof(ctx_buf)))) {
        return 4;
    }

    lmnk_context_handle_t ctx = (lmnk_context_handle_t)ctx_buf;
    lmnk_runtime_state_view_t view;
    memset(&view, 0, sizeof(view));
    view.struct_size = sizeof(view);
    if (LMNK_FAILED(lmnk_context_get_state(ctx, &view))) {
        (void)lmnk_context_deinit_in_place(ctx);
        return 5;
    }

    return LMNK_SUCCEEDED(lmnk_context_deinit_in_place(ctx)) ? 0 : 6;
}
```
