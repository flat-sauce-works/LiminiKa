# Adapters & External Applications

LiminiKa separates its domain-agnostic pure substrate (`substrate/`), pure official domain adapters (`adapters/`), four capability layers confining environment-dependent OS and crypto logic (`platform/{fs,crypto,net,process}`), and official application shells (`apps/liminika/`). External applications—such as desktop companions, game AI controllers, robotics supervisors, or embedded runtimes—live in their own repositories and depend on an official app shell, a pure adapter, a platform layer, or the core substrate directly.

```text
[Your External App Repo]
        |
        +--> apps/liminika/kit (`liminika-kit`)            # WASM-ready composite board, pluggable gateway & orthogonal R2 facades (default=[]; orthogonal crypto/fs/process/native/serve/llm[WASM]/llama; 0 direct OS I/O, Law R2 = 0)
        +--> apps/liminika/llama (`liminika-llama`)        # 0-ext permit-gated loopback HTTP/SSE client wired over adapters/llm + platform/net (`default=["native"]`; WASM under `--no-default-features`; `0 platform/{fs,crypto,process}`)
        +--> adapters/shadow (`liminika-shadow`)           # Pure 0-ext, 0-float, 0-OS-I/O, WASM autonomous Shadow search core (width-4x4 tree, Sector 4-Tree, Box-Pareto, 3+1 lanes, 56 B telemetry)
        +--> adapters/llm (`liminika-llm`)                 # Pure 0-ext, 0-OS-I/O, WASM LLM adapter (ConfinedText, StreamSketcher, BoundaryBudgetPacker, EventSink, pure wire + Public/Confined stream arbiters)
        +--> adapters/projection (`liminika-projection`)   # 0-dep WASM continuous geometry, PCA, null calibration, SimHash, Procrustes, Gram alignment
        +--> substrate/{abstraction,interpretation}/*      # Domain-agnostic pure substrate (0 LLM, 0 ext deps, 0 OS I/O, WASM-ready)
        +--> platform/{fs,crypto,net,process}              # 4 environment-isolation capability layers over `codec` only (FsSlotStore, 6 audited crypto crates, loopback net, verified process)
        +--> substrate/interpretation/ffi (`liminika-ffi`) # Native C11 / C++20 18-fn / 36-POD 0x0000_0B00 C-ABI + ffi/abi_manifest.json
```

---

## 1. External LLM Applications (`liminika-llm`)

### 1.1 Default `runtime` Feature & `prelude`

With default features enabled (`default = ["runtime"]`), `liminika-llm` exposes `liminika_llm::prelude::*` along with re-exported `runtime` and `spec` modules so an application can run single-space or multi-space paged steering without manually stitching crate versions:

```toml
[dependencies]
liminika-llm = { path = "../LiminiKa/adapters/llm" }
```

**Two-layer hybrid inference boundary & two-zone confinement**:
- **Surface contour & pure sidecar micro-components (`--no-default-features` compatible, `0 std::fs`)**: `LlmContourProjector` (`contour.rs`, `.lmnkc`-free), type-level `ConfinedText` (`confinement.rs`), calibrated `StreamSketcher` / `CalibratedSketchIndex::query_stream` (`sketcher.rs`), deterministic 0-bit non-interfering `BoundaryBudgetPacker` (`packer.rs`, integer milli-unit scores), string-free `EventSink` (`diagnostics.rs`), zero-per-token-alloc pure `R1` wire framing (`wire_error::LoopbackTarget`, `WireDialect::OpenAiChatCompletionsStandard` with `INV-09` pre-I/O fail-closed capability guards, `ConfinedOutboundBearerToken`, `json_stream`, `wire`, `http`), and the type-separated 3-stage stream arbiters (`PublicStreamArbiter` vs Move-only closure-free `ConfinedStreamArbiter` with `TokenCountMode`, zero-alloc `64`-slot repetition ring, and UTF-8-safe `TrailingDenyWindow`) project `BoundaryPulse`, `CrossKindTension`, `KernelDecision`, or `StepOutcome` without requiring `.lmnkc` calibration caches or OS network sockets. Thin `apps/liminika/llama` (`default = ["native"]`; `--no-default-features` builds as the 11th `wasm32` crate) pairs these primitives with `platform/net` permit-gated loopback TCP (`EgressPermit` / `LoopbackConfinedPermit` splitting into `LoopbackPrimaryPermit` + `LoopbackCleanupPermit`), `DynamicTail`-only rewind orchestration (`arbitration.rs`) with single shared logical-turn deadlines, and a fail-closed KV taint latch (`0 platform/{fs,crypto,process}`), while `apps/liminika/kit` (`default = []`, WASM-compatible out of the box with pluggable `InboundGatewayPort`, `InboundSecurityPolicy` + `ConfinedInboundBearerToken`, `ShadowCompositeBoard`, modality-agnostic `PublicMediationIr`, `ShadowRetainedSession` over `4^d` `.lmnkb`/`LMSN` stores and `0x0405` trace refs, `ShadowGatewayHandler`, full in-memory `environment`, and the `shadow::verify` conformance engine including `IntegrityVerifyTarget` and `AppSandboxTarget`) bundles strictly orthogonal features (`crypto` for `AuditedCryptoProvider` replay & `NativeAuditedCryptoBackend`; `fs` for local environment probing; `process` for 3-OS `VerifiedChildGuard`; `native` = `crypto`+`fs`+`process` for Session/Blueprint, orthogonal `LMSL`/`LMSR`/`LMSN` AEAD seals with `SlotRecoveryAction` & `replace_keys`, `FsNdjsonTelemetrySink`, and separated Bearer token files; `serve` for physical `LoopbackGatewayPort` and permit-gated loopback probing; `llm` [WASM-compatible, `0` OS I/O] for `llm_lowering` incl. `collect_public_deny_terms`, `StreamTransport`-generic `Shadow` x `Llama` bridge, NDJSON formatter, and `ShadowLlamaBridgeTarget`; `llama` = `native`+`serve`+`llm`+`liminika-llama/native` for loopback TCP inference) for out-of-tree apps.
- **Deep RoPE steering layer (`steerer.rs`, `Clearance<Action>`-gated)**: `DeepRopeSteerer` strictly requires a borrowed `Lv.1`-minted `&Clearance<Action, JunctionMatchInfo>` witness into `liminika_core::scale_authorized(...)` before computing norm-preserving per-head RoPE phase deltas over a verified `.lmnkc` `CalibrationProfile`.

**Single-space adapter flow (`--no-default-features` compatible)**:
1. Collect neutral probe activations once per base model (for example using `default_startup_prior_probes()`), then call `calibrate_from_probes(...)` to build a model-level `CalibrationProfile` (or load a cached `.lmnkc` via `CalibrationProfile::decode_verified` with `Lv.2` `DigestPort` / `SignatureVerifierPort`; CRC-only `CalibrationProfile::decode` rejects any container carrying `0xFF01`/`0xFF02` security sections fail-closed).
2. Construct an isolated `LlmKernelAdapter::from_calibration(&artifact, LlmAdapterConfig::default())` for the active space.
3. On each turn, pass the pooled query activation (`pooled_q`), runtime load samples, and taint flags (`reads_secret`, `requests_egress`, `external_fault`) into `adapter.process_turn(&LlmTurnInput { .. })`.
4. Consume `outcome.contour` (`LlmContourDirective`) for structured sidecar control, and when `outcome.steering_vector` is `Some(vec)` (strictly authorized via `DeepRopeSteerer` / `scale_authorized`), convert it to phase deltas via `scaled_vector_phase_deltas_rad(...)` and apply norm-preserving RoPE steering with `apply_rope_phase_deltas_f32(...)` strictly on the CKA-selected layers (`artifact.layer_mask`).

**Multi-space two-zone single-SSOT runtime flow (`0 B` device memory delta)**:
1. Parse and compile a `.lmnk` topology into a `GraphBlueprint` with `compile_spec_to_blueprint(...)` (or use `build_public_llm_topology` / `build_confined_llm_topology` to preserve two-zone confinement).
2. Mount a single-SSOT `Runtime` (with 2-partition `PageManager` separating `public_resident` and `confined_resident` LRU pools) over `SealedSlotPipeline` (wiring `FsSlotStore` + `AuditedCryptoProvider` + `OsNonceSource` + `SlotKeyRing` for Per-File Slot Seal `.a`/`.b.lmnkl` on disk) or `NoopStateStore` (in-memory) and bind it to a partitioned `LlmSlotCache` (configured with explicit `SlotMatchConfig` over `Box<dyn RawSlotStore>`) inside `PagedLlmRuntime`.
3. `Runtime` remains the sole authoritative owner of `KernelState`, `BoundBank`, `TraceBank`, space-epoch clocks, and `MapTelemetryIndex`, while `LlmSlotCache` shares one immutable `Arc<CalibrationProfile>` + `Arc<SimHashEncoder>` per `CalibrationFingerprint` (`< 1 MiB` constant calibration RAM) and preserves a 2-slot focus floor.
4. Drive turns through `PagedLlmRuntime::step_space`, `process_sidecar_turn` (returning `PagedLlmSidecarOutcome`; disjoint `PublicTurnResult` / `ConfinedTurnResult` are emitted by `LlamaSidecarClient`), or `process_llm_turn`, inspect visibility-scoped live telemetry and write-only Mermaid diagrams strictly through `PagedLlmRuntime::whole_view(scope)` / `public_whole_view()` (`WholeView::render_live_mermaid`, `render_live_mermaid_with_axes`, `live_telemetry()`, `axis_telemetry()`), and optionally couple `ResourceBroker` + `LlmBrokerClient` via `PagedLlmRuntime::parts_mut()` and `Runtime::arbitrate_resources` for borrow-free elastic contention arbitration.

### 1.2 Minimal Core Mode (`--no-default-features`)

If your application manages its own persistence, topology, or runtime and needs only the LLM geometry, CKA layer selection, null calibration, SimHash, `.lmnkc` codec, and `LlmKernelAdapter`, disable the default `runtime` feature:

```toml
[dependencies]
liminika-llm = { path = "../LiminiKa/adapters/llm", default-features = false }
```

This builds `liminika-llm` strictly over `Lv.0..=Lv.2` (`liminika-liminal`, `liminika-kernel`, `liminika-core`) plus `liminika-projection`, with zero dependency on `liminika-codec`, `liminika-runtime`, `platform/*`, or `liminika-spec`.

---

## 2. Custom Non-LLM Domain Adapters (`substrate/` Pure Substrate)

Non-LLM applications—such as game AI agents, real-time control loops, browser/WASM simulations, or local automation controllers—can depend directly on the pure substrate crates without pulling in any floating-point LLM math or external crypto libraries:

| Target Need | Crates to Depend On | Guarantees |
| :--- | :--- | :--- |
| Minimal `#![no_std]` kernel arbitration | `liminika-liminal`, `liminika-kernel`, `liminika-core` | `#![no_std]`, `0 unsafe`, `0 float`, `0 ext`, `0 alloc`, WASM |
| Declarative `.lmnk` parsing & detachment | `+ liminika-spec` | `std`, `0 unsafe`, `0 float`, `0 std::fs`, `0 ext`, WASM |
| Multi-space paging, observers, broker, `.lmnkb`/`.lmnkp`, `LMSL`/`LMSR`/`LMSN` & `0x0405` replay codecs | `+ liminika-codec`, `+ liminika-runtime` | `std`, `0 unsafe`, `0 std::fs`, `0 ext`, WASM |
| Domain-agnostic autonomous `Shadow` search, `PublicMediationIr`, `ShadowRetainedSession` & composite board | `+ liminika-shadow`, `+ liminika-kit` (`--no-default-features`) | `std`, `0 unsafe`, `0 float`, `0 std::fs`, `0 ext`, WASM |
| Atomic `.lmnkl` persistence, owner-only logs, `.lmnkb`/`.lmnkp` signing, loopback TCP/listener & verified launch | `+ liminika-platform-{fs,crypto,net,process}` | `std`, `0 unsafe`, `FsSlotStore`/`OwnerOnlyAppendFile`, 6 audited Ed2024 crypto crates confined to `platform/crypto`, loopback `TcpLoopbackListener`, `VerifiedProcessLauncher` |

### Extension Traits in `substrate/interpretation/runtime`

Custom adapters integrate cleanly by implementing four domain-agnostic traits in `liminika-runtime`:

- **`SpaceStateStore`**: Persists and restores serialized `.lmnkl` dormant state bytes (use `NoopStateStore` for pure in-memory/WASM hosts or `SealedSlotPipeline<FsSlotStore, AuditedCryptoProvider, OsNonceSource>` for Per-File Slot Seal filesystem persistence).
- **`ExecutorSlotHook`**: Receives `on_slot_activated(&mut self, space_id, slot) -> Result<(), SlotHookError>` (aborting activation without inserting cold entries or dropping existing dirty residents on `Err`) and infallible `on_slot_evicted` (for RAM/handle reclamation only) from `PageManager` to manage domain-specific executor payloads (e.g., physics snapshots, audio graphs, or model caches).
- **`AxisTelemetrySource`**: Supplies normalized Q0.15 (`0..=32768`) runtime load samples (`sample_q15`) and per-axis external fault latches (`faults`) across `RUNTIME_BOUND_AXES` (`2`) axes feeding `Lv.2` `BoundBank` and `PageManager` loops (distinct from `ResourceBroker`, which consumes `AxisReading` headroom snapshots across `AxisId(0..8)`, optionally derived from `BoundBank` via `AxisReading::from_bound_bank`).
- **`BrokerClient`**: Receives `reclaim_one(&mut self, axis, recency: BrokerRecencyView<'_>)`, `suspend_client`, and `restore_one` commands from `ResourceBroker` so each adapter domain participates in single-broker contention arbitration with live `max Delta t` ordering and zero `&ObserverIndex` borrow conflicts.

### Heavy Third-Party Dependencies

If a future app or adapter requires heavy third-party runtimes (e.g., ML inference engines, database drivers, or network stacks), keep it either in an external application repository or in an isolated workspace (following `archive/eval/candle_eval/`), never inside the root `Cargo.lock`.

---

## 3. Portable Environment & `lmnk.conf` Resolution (`liminika-kit::environment` / `liminika env`)

Application shells and benchmark tools share one fail-closed, single-pass environment resolver in `apps/liminika/kit/src/environment.rs` (`0 std::env`, `0 std::fs`, WASM-compatible under `--no-default-features`; read-only filesystem probing delegates to `platform/fs` under `feature = "native"`). Environment variable collection stays strictly at thin binary entrypoints (`liminika env` in `apps/liminika/cli/src/main.rs` and `liminika-bench` in `tools/bench/src/provenance.rs`).

| Layer | `LMNK_*` Env Var | `lmnk.conf` Key | CLI Flag (`liminika-bench run` / `liminika env`) | Struct Field | Symlink Policy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Layer 1 (Domain-Neutral) | `LMNK_CONFIG` | *(forbidden)* | `--config` (both) | `config_path` | Strict no-symlink |
| Layer 1 (Domain-Neutral) | `LMNK_HOME` | `home_dir` | `--home-dir` (both) | `home_dir` (`Option`) | Strict no-symlink |
| Layer 1 (Domain-Neutral) | `LMNK_DATA_DIR` | `data_dir` | `--data-dir` (`liminika-bench run`) | `data_dir` | Syntax-strict, valid symlink ok |
| Layer 1 (Domain-Neutral) | `LMNK_STATE_DIR` | `state_dir` | `--state-dir` (`liminika-bench run`) | `state_dir` | Strict no-symlink |
| Layer 2 (`feature = "llama"`) | `LMNK_MODELS_DIR` | `models_dir` | `--models-dir` (`liminika-bench run`) | `models_dir` | Syntax-strict, valid symlink ok |
| Layer 2 (`feature = "llama"`) | `LMNK_MODEL_PATH` | `model_path` | `--model-path` (`liminika-bench run`) | `model_path` (`Option`) | Syntax-strict, valid symlink ok |
| Layer 2 (`feature = "llama"`) | `LMNK_INFERENCE_BIN` | `inference_bin` | `--inference-bin` (`liminika-bench run`) | `inference_bin` (`Option`) | Strict no-symlink |

**Core contract**:
- **Single-pass precedence & `LMNK_HOME` isolation**: `config_path` resolves first (`Cli > Env > DerivedFromHome(Cli|Env home_dir)/lmnk.conf > OsDefault`), preventing `LMNK_HOME` workspaces from reading ambient OS-default configs. `lmnk.conf` (`<= 64 KiB`, UTF-8 no BOM, LF/CRLF, line-start `#` comments, raw literal `key = value`, mandatory `format_version = 1`) is parsed once across all feature profiles so one config file works identically for `liminika env` and inference-enabled tools while rejecting typos, duplicates, `config_path`, and empty or relative values fail-closed.
- **Read-only probing & two-tier symlink policy**: Resolution never creates directories. Explicitly specified paths (`Cli`/`Env`/`Config`) must exist and match their expected file/directory kind; derived or OS-default paths report `exists: false` when absent. `model_path` and `models_dir` stay strictly independent with zero silent fallback.
- **Secret-key rejection & PII-zero diagnostics**: Any `LMNK_*` variable or `lmnk.conf` key matching secret-bearing suffixes (`_KEY`, `_TOKEN`, `_SECRET`, `_PASSWORD`, `_BEARER`, `_CREDENTIAL(S)`, `_KEK`, `_DEK`, `_PRIVKEY`, `_PASSPHRASE`) fails closed (without colliding with `LMNK_DIFF_SEED`), while non-secret unknown `LMNK_*` variables are surfaced by name only in `unknown_env_keys`. `liminika env [--config <path>] [--home-dir <path>] [--json]` emits strictly `RedactedEnvironmentView` (zero host path strings and zero unkeyed path hashes). C-ABI loader/manifest variables (`LMNK_FFI_LIB`, `LMNK_ABI_MANIFEST`) live strictly outside `lmnk.conf` on the `ffi/` polyglot boundary (see [`ARCHITECTURE_MAP.md`](../maps/ARCHITECTURE_MAP.md)).

---

## 4. Native C11 / C++20 Integrations (`substrate/interpretation/ffi` + `ffi/`)

For C, C++, Python `ctypes`, C# `P/Invoke`, or embedded hosts that cannot call Rust directly, link against `liminika-ffi` (`cdylib` or `staticlib`) and include the umbrella header [`ffi/include/liminika/liminika.h`](../../ffi/include/liminika/liminika.h):

- **18 caller-owned POD functions** covering `Lv.0..=Lv.2` (handshake/capabilities, `lmnk_topology_finalize`, `step_kernel`, `lmnk_eval_public_default`, `64 B` `LacunaRuleTable` validate/eval/apply-reject, width-4 `lmnk_shadow_select_best`, in-place fixed-capacity state banks `TraceBank` / `BoundBank`, and unified `LMNK` Container `0x0000_0200` write/verify/find).
- **36 natural-aligned (`align <= 8 B`) POD structs** with bidirectional Miri-verified Prefix-Compat, zero opaque handles, zero `void*`, zero heap allocations, zero floats, strict `reserved == 0` enforcement, byte-exact error atomicity, and explicit ABI versioning (`LMNK_ABI_VERSION_HEX = 0x0000_0B00`).
- All memory ownership remains with the caller; see [`docs/specs/c_abi_spec.md`](../specs/c_abi_spec.md), [`ffi/examples/minimal_kernel_example.c`](../../ffi/examples/minimal_kernel_example.c), and the zero-`pip` Python `>= 3.10` `ctypes` bindings in [`ffi/bindings/python/`](../../ffi/bindings/python/README.md).

---

## 5. Related Documents

- [Architecture Overview](./architecture.md) | [Design Rationale](./design_rationale.md) | [Shadow Guide](./shadow.md) | [Live Workspace Map](../maps/ARCHITECTURE_MAP.md) | [Verification Envelope Map](../maps/VERIFICATION_MAP.md) | [Topological Excision Map](../maps/EXCISION_MAP.md) | [Boundary Cell Map](../maps/BOUNDARY_CELL_MAP.md) | [Allowlist & Exception Map](../maps/ALLOWLIST_MAP.md)
- [Declarative `.lmnk` Specification](../specs/lmnk_spec.md)
- [Container & Package Specification](../specs/container_spec.md)
- [Getting Started](./getting_started.md) & [Testing & Verification](./testing.md)
