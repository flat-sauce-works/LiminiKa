# LiminiKa Shadow Guide

`Shadow` is LiminiKa's domain-agnostic, pure-integer autonomous search, cold-path telemetry, and dynamic conformance subsystem. It separates discrete boundary exploration, observation, and offline verification into three explicit modes without introducing floating-point arithmetic, external crate dependencies, or LLM coupling into the pure core.

---

## 1. Purpose & Architectural Position

`Shadow` spans three cooperating layers under Non-Definition of Realization:

| Layer & Crate | Path | Dependencies & Portability | Responsibility |
| :--- | :--- | :--- | :--- |
| **Pure Autonomous Core (`R1`)** | `adapters/shadow` (`liminika-shadow`) | `0` external deps, `0` float, `0` OS I/O, `0 unsafe`, WASM (`default = ["runtime"]`; `--no-default-features` standalone) | Width-4 x depth-4 zone-monotonic search trees, `Sector` 4-Tree folding, pure-integer Tukey & Box-Pareto ranking, 3+1 lane mediation (`LaneMountTable`), `StablePrefix`/`DynamicTail` partitioning, `56 B` zero-alloc hot-path telemetry, deterministic `SplitMix64` `ProbeOp` generator, and single-commit `runtime_bridge`. |
| **Three-Mode Composition (`R2` Shell)** | `apps/liminika/kit/src/shadow/` (`liminika-kit`) | `--no-default-features` is the 10th `wasm32` crate (`0` LLM, `0` direct OS I/O, `Law R2 = 0`); orthogonal `native`, `serve`, and `llama` features | Composes `control` (`ShadowCompositeBoard`, 6-stage ablation, `ShadowGatewayHandler`, physical `serve` runner, optional `llama` bridge), `telemetry` (NDJSON formatters, `MemoryNdjsonTelemetrySink`, owner-only `FsNdjsonTelemetrySink`), and `verify` (`VerifyTargetPort`, 3+1 targets, `ddmin`, Schema v1 reports). |
| **Non-LLM CLI Front Door** | `apps/liminika/cli` (`liminika-cli`) | `liminika-kit` with `default-features = false, features = ["native", "serve"]` (`0` LLM, `0 std::fs`/`env` in `serve.rs` and `verify_conformance.rs`) | Exposes `liminika serve --shadow` (loopback HTTP/1.1 + finite SSE) and `liminika verify --conformance` (seeded dynamic conformance checks with JSON/text reports). |

**Honest Boundary with Neural Forward Passes**: Deterministic integer `Shadow` control (`O(1)` width-4 evaluation, lane mediation, branch pruning, and single-slot prefix hints) governs discrete routing, safety vetoes, and context assembly strictly inside `R0`/`R1`. It does not replace continuous neural forward passes when an external model evaluates distinct prompts; when `feature = "llama"` is enabled in `liminika-kit`, `adapters/shadow` and `adapters/llm` remain mutually independent and meet only at the thin `kit` bridge.

---

## 2. Three-Mode Model (`Control` / `Telemetry` / `Verify`)

`Shadow` mirrors the four colorless root domains (`State`, `Contact`, `Trace`, `Verify`) and enforces two-zone confinement (`Public` vs. `Confined`) across all three operational modes:

| Shadow Mode | Root Domain Polarity | Execution Phase | Primary Module (`kit/src/shadow/` & `adapters/shadow`) | Confinement & Invariant Rule |
| :--- | :--- | :--- | :--- | :--- |
| **Mode 1: `Control`** | Active (`State` / `Contact`) | `InExecution` | `control/` (`ablation`, `board`, `handler`, `serve_runner`, `llama_bridge`) | Zone-monotonic trees (`PublicShadowTree` disjoint from `ConfinedShadowTree`); `EA-04` full-capacity `Drop` scrub on confined state; single CAS commit into `Runtime`. |
| **Mode 2: `Telemetry`** | Passive (`Trace`) | `Trace` (Read-Only Observation) | `telemetry/` (`format`, `native`, `llama_ndjson`) | Strictly `Public`-only `56 B` POD ring, cold NDJSON sinks, and `feature = "llama"` unified turn NDJSON (`INV-09` 0-bit non-interference; confined types rejected at compile time). |
| **Mode 3: `Verify`** | Passive (`Verify`) | `OutOfExecution` | `verify/` (`mod`, `format`, `app_sandbox`, `targets`, `shadow_target`, `gateway_target`, `llama_target`) | Deterministic paired-world NI, `0x0403` Level-1 mirror replay, reusable `AppSandboxTarget` lifecycle contract, bounded `ddmin` shrinking, and Schema v1 reports with zero host paths or secrets. |

Across all three modes, confined types obey `EA-04` (redacted `Debug`, no `Clone`/`PartialEq`/`Serialize`, full-capacity scrubbing on `Drop`) and `INV-09` (paired-world `Public` outputs, epochs, telemetry rings, cold NDJSON lines, and `0x0403` trace containers remain bit-for-bit identical regardless of interleaved `Confined` turns).

---

## 3. Mode 1 — `Control` (`InExecution`)

`Control` mode performs bounded, deterministic multi-branch selection and frame assembly:

- **Width-4 x Depth-4 Search, `ExpansionBudget`, & `EffectiveTurnPlan`**: `PublicShadowTree` and `ConfinedShadowTree` enforce a width-4 branching cap and depth-4 ceiling derived from `ExpansionPolicy`, optional `TelemetryHeadroomInput` (`Option<u8>` preserves `Unobserved` without fabricating synthetic pressure), and optional anonymous `PublicHostAxisSnapshot` readings (`0` device names, `0` PII). `ShadowCompositeBoard` resolves ideal profile ceilings against runtime budgets once per turn into `EffectiveTurnPlan` (recording zero-false-positive `budget_contracted` and `pressure_contracted` flags so overload never triggers `DepthLimitReached` or `NodeBudgetExhausted`). `SealedConstraintHandle` restricts initial constraints to trusted origins, and `Pathless` stripping removes internal path provenance before physical handoff.
- **Directionless 3+1 Lane Mediation (`LaneMountTable`)**: Raw UTF-8 public fragments enter through `UndirectedFragment::parse_bytes` (rejecting empty/whitespace, `> 4,096 B`, NUL, disallowed control bytes, BiDi overrides, and BOM; CRLF == LF normalized) with zero inherent bias until mounted onto `Anchor`, `Pull`, or `Deny`. The 4th lane (`Mediate`) is derived deterministically from overlap and friction; unsatisfiable `Deny` conflicts fail closed with `ShadowSearchError::MediationUnsatisfiable`.
- **`StablePrefix` / `DynamicTail` Partitioning**: `plan_partition` places immutable `Deny` + `Anchor` units into `StablePrefix` (admitting shared prefix reuse through the single SSOT `SlotStrategy::allows_shared_prefix` / `PartitionPlan::allows_shared_prefix_cache` across both `SharedSingleSlot` and `MultiSlotParallel`) and variable `Pull` + `Mediate` units into `DynamicTail`, tracking dropped units under finite capacity budgets.
- **`Sector` 4-Tree & Pure-Integer Tukey / Box-Pareto**: `PublicSectorTree` and `ConfinedSectorTree` maintain heap-allocated 341-node width-4 x depth-4 spatial pools with `InExecution` read-only views and `OutOfExecution`-only rebalancing (`> 4` split, `<= 2` merge, depth-4 cap) backed by 32-slot `FoldRecord` rings. Pure-integer Tukey summaries (`compute_tukey_summary`, including a `ZeroIqrGuarded` fence when `IQR == 0`) and 1-vs-Rest Box-Pareto dominance rank surviving frontier branches without floating-point arithmetic.
- **Six-Stage Colorless Ablation (`ShadowAblationStage`)**:
  - `0` (`Autonomous`): Standalone non-LLM default enabling full 3+1 mediation, partitioning, depth-4 search, `Sector` folding, Box-Pareto ranking, and external integer score slots.
  - `1` (`Passthrough`): Minimal root-only baseline (`cache_prompt: false`, no `n_keep`, no Shadow text injection).
  - `2` (`FramePartition`): Enables 3+1 lane mediation and `StablePrefix`/`DynamicTail` partitioning (`0` child expansion).
  - `3` (`SingleStepExpand`): Adds depth-1 width-4 expansion and `Lv.0` convergence.
  - `4` (`FullTreeSearch`): Adds depth-2..4 expansion, `Sector` 4-Tree folding, and Box-Pareto ranking while neutralizing external score deltas.
  - `5` (`ExternalScoreFusion`): Full tree search plus active caller-supplied `ExternalScoreSlot` integer deltas.
- **Single-Commit `0x0403` Mirroring, `liminika serve --shadow`, & `feature = "llama"`**: `commit_public_frontier` and `commit_confined_frontier` execute one atomic `Runtime` turn per decision (`0x0403` lossless Level-1 shadow ingress recording for public turns; `INV-08` vetoed required guards halt fail-closed with zero active commits; off-timer `verify_board_level1_replay` / `verify_runtime_level1_replay` check `0x0403` determinism without adding timed-path overhead). `liminika serve --shadow` exposes `ShadowGatewayHandler` strictly on numeric loopback (`127.0.0.1` / `[::1]`) behind `InboundSecurityPolicy` (`Host`, `Origin`, `Sec-Fetch-Site`, constant-time `ConfinedBearerToken`, pre-body `0 B` rejection). Under `feature = "llama"`, `execute_shadow_llama_public_turn` rejects Stage `0` (`Autonomous`) with zero network I/O, supports both model-agnostic `WireDialect::OpenAiChatCompletions` (single `role: "system"` for `StablePrefix`, `DynamicTail` prepended to `role: "user"`, optional `cache_prompt`/`id_slot`/`grammar`, integer `with_temperature_milli`) and `WireDialect::NativeCompletion`, differentiates wire JSON across Stages `1..=5`, excises delimiter-bounded ASCII and Japanese `Deny` phrases from `DynamicTail` without shredding natural-language particles, exposes symmetric atomic public session reset (`ShadowCompositeBoard::reset_session` / `reset_shadow_llama_public_session`) and `EgressPermit`-gated public slot erasure (`erase_shadow_llama_public_kv_slot`, never clearing confined taint), and pairs with `execute_shadow_llama_confined_turn` (`cache_prompt: false`, `/slots/{id}?action=erase`, immediate public prefix invalidation).

---

## 4. Mode 2 — `Telemetry` (`Trace`)

`Telemetry` mode separates zero-allocation hot-path recording from cold-path formatting and I/O:

- **`56 B` Fixed-Width Zero-Alloc POD & Ring**: `PublicShadowTelemetryEvent` (`56 B`, naturally aligned, `0` heap allocations) records turn sequence, `ablation_code`, `decision_kind`, `why_rejected_mask`, bitflags (`TELEMETRY_FLAG_*`), effective cost/margin/spike deltas, expanded/pruned counts, and prefix digest into a bounded fixed-capacity ring inside `ShadowCompositeBoard`. Confined turns never write to the ring (`INV-09`).
- **Pure RFC 8259 NDJSON Formatting**: `format_telemetry_event_ndjson` and `format_telemetry_event_summary` (alongside inline `BoardStateSnapshot` JSON serialization on `GET /v1/state`) emit strictly pure integers, booleans, and static lowercase ASCII labels—zero arbitrary user strings, zero host paths, and zero secret payloads. Under `feature = "llama"`, `UnifiedLlamaTurnTelemetry` / `format_unified_llama_turn_ndjson` / `emit_unified_llama_turn_ndjson` leave the `56 B` core POD untouched while joining public turn outcomes, `EffectiveTurnPlan` contraction flags, `TransportObservation` timings (`ttft_ms`, `mean_itl_ms`, `elapsed_ms`, `observed_id_slot`, `finish_reason`), quantized integer server timings, optional off-timer `Level1ReplayReport`, and optional anonymous `PublicHostAxisSnapshot` readings on `step_seq` (rejecting confined types at compile time via `E0308`).
- **Pluggable `ColdTelemetrySink` Port**:
  - `MemoryNdjsonTelemetrySink` (WASM-compatible, `--no-default-features`): bounded in-memory ring sink used in WASM hosts, unit tests, and passive benchmark runs.
  - `FsNdjsonTelemetrySink` (`feature = "native"`): bounded owner-only append file backed by `liminika_platform_fs::OwnerOnlyAppendFile` (symlink rejection, owner-only ACLs, `0` direct `std::fs` in `liminika-kit`).
- **Pre-Flight Capacity & Loopback Endpoints**: `ColdTelemetrySink::check_capacity` runs before mutating board state so full sinks fail closed atomically (`INV-11`). `ShadowGatewayHandler` serves five strictly authenticated loopback routes: `GET /v1/health`, `GET /v1/state`, `POST /v1/shadow/step`, `GET /v1/telemetry/ndjson` (finite bounded NDJSON snapshot supporting Keep-Alive or close), and `GET /v1/telemetry/sse` (finite bounded SSE snapshot always closed via `Connection: close` after `event: snapshot_end` so concurrency slots are never pinned)—all with mandatory `X-Content-Type-Options: nosniff` and `Cache-Control: no-store` headers and zero `Access-Control-*` headers.

---

## 5. Mode 3 — `Verify` (`OutOfExecution`) & Static Envelope Synergy

`Verify` mode couples dynamic seeded conformance testing with LiminiKa's static `xtask` Envelope (`Human > Envelope > System`, `0` runtime coupling to `xtask`):

- **Deterministic `SplitMix64` `ProbeOp` Schedule**: `liminika_shadow::verify::generate_probe_schedule(seed, steps)` produces deterministic operation schedules covering public commits, required-guard vetoes, empty-scope rejections, dense `Deny` overflows, multilingual CRLF/LF fragments, `IQR == 0` Tukey spikes, `Sector` rebalance cycles, pre-body security rejections, and synthetic confined canary interventions (`SYNTHETIC_CONFINED_CANARY_ASCII` / `SYNTHETIC_CONFINED_CANARY_TAG`).
- **Pluggable `VerifyTargetPort` in Three Directions**:
  1. **Downward Built-In Targets (WASM `--no-default-features` & CLI `--target runtime|shadow|gateway|all`)**:
     - `RuntimeMirrorTarget` (`runtime`): paired-world dual-zone `Runtime` 0-bit NI, `0x0403` `replay_level1_skeleton`, independent `Lv.0` evaluation cross-check, and veto/empty-scope fail-closed boundaries.
     - `ShadowBoardTarget` (`shadow`): `ShadowCompositeBoard` 6-stage ablation, lane mediation, `PublicSectorTree`/`PublicFoldLog`, `MemoryNdjsonTelemetrySink` 0-bit comparison, `0x0403` mirror replay, and shared-board `step_confined_isolated` NI.
     - `GatewayMemoryTarget` (`gateway`): `MemoryGatewayPort` + `InboundSecurityPolicy` + `ShadowGatewayHandler` verifying 6 pre-body `0 B` reject probes, mandatory security headers, zero CORS headers, live-handler confined interleaving, and `0x0403` replay.
  2. **Upward Target (`feature = "llama"`, `0` float, `0` TCP sockets)**:
     - `ShadowLlamaBridgeTarget` (`VerifyTargetKind::Custom`, `run_llama_bridge_conformance_suite`): verifies Stage `0` zero-I/O rejection, Stage `1..=5` real wire JSON differentiation, `partition == None` branch projection, ASCII + Japanese `Deny` excision, paired-world `Confined` 0-bit NI (`cache_prompt: false`, `/slots/{id}?action=erase`, immediate public prefix invalidation, `TokenEvent::scrub` full-capacity clearing, zero canary leakage), `id_slot: -1` settling vs unresolved fail-closed tainting, and JSON `null` `timings`/`logprob` resilience over a deterministic in-memory `StreamTransport`.
  3. **External User-Defined Targets (`VerifyTargetKind::Custom`) & Reusable `AppSandboxTarget` Contract**: Any downstream adapter can implement `VerifyTargetPort` and run `run_conformance_for_target` to inherit automatic bounded `ddmin` shrinking and Schema v1 reporting. Complementing `VerifyTargetPort`, the WASM-clean (`0` LLM) `AppSandboxTarget` contract (`run_app_sandbox_contract`, `format_sandbox_contract_report_json`, built-in `ShadowBoardSandboxTarget`) verifies 4-phase pressure lifecycle transitions (`Nominal -> Moderate -> Severe -> Recovered`), public session reset isolation, paired-world `INV-09` NI, `INV-11` sink capacity atomicity, and `0x0403` Level-1 replay while allowing apps to compose domain checks on top (`apps/liminika/kit/tests/app_sandbox_runtime_e2e.rs` applies it over live loopback TCP and `FsNdjsonTelemetrySink`, and `apps/liminika/kit/examples/shadow_llama_bench.rs` provides a thin stdin/stdout JSON-Lines driver over official `liminika-kit` APIs).
- **Four-Pillar Self-Verification (`apps/liminika/kit/tests/verify_conformance_controls.rs`)**:
  1. *Sensitivity (Positive Controls)*: Broken targets across all three `InvariantCheckKind` classes (`ZeroBitNonInterference` -> `INV-09`, `MirrorReplayDeterminism` -> `INV-10`, `FailClosedConfinement` -> `INV-08`) must fail closed, shrink under `ddmin`, and redact/escape dirty `repro_command` strings even under `--release`.
  2. *Non-Vacuous Hit-Count Guard*: Asserts strictly positive `VerifyHitCounts` (`shared_confined_interventions`, `non_empty_level1_replays`, `pre_body_zero_byte_rejects`, `lv0_reference_checks`, `fail_closed_veto_checks`) so vacuous passes are rejected.
  3. *Metamorphic & Determinism*: Proves `SplitMix64` determinism, CRLF == LF fragment parity, `> 64`-unit lane mount-order commutativity, and bit-identical same-seed suite reports.
  4. *Independent `Lv.0` Reference & `ddmin` 1-Minimality*: Proves `RuntimeMirrorTarget` matches `Lv.0` `evaluate_lv0()` and that every `ddmin`-shrunk `minimal_ops` sequence reproduces the exact `(invariant, failure_code)` while ceasing reproduction if any single operation is removed.
- **Schema v1 Harmless Failure Reports & CLI vs. Rust/WASM Usage**:
  - `format_conformance_report_json` emits Schema v1 (`VERIFY_REPORT_SCHEMA_VERSION == 1`) containing only fixed-width integers, booleans, static ASCII labels, `first_divergence_cell`, `ddmin` stats, `minimal_ops`, and a host-path-free `repro_command`.
  - Use `cargo xtask --verify-shadow` (also run unconditionally inside default `cargo xtask --ci-local`) to run the standing 6-step `--release` real-machine Shadow + 32-seed `liminika verify --conformance --target all --seeds 32 --steps 16 --json` suite; 3-OS CI (`rust-check-matrix`, `macos-unified-check`, `weekly-stable-rust-check`) mirrors the exact same `--release` command set. Use `run_conformance_for_target` / `run_llama_bridge_conformance_suite` / `verify_llama_bridge_static_matrix` directly in Rust or WASM (`--no-default-features`) when verifying custom or `feature = "llama"` targets.
- **Static Envelope Synergy (`xtask`)**: Static `xtask` verifies `INV-NN` FK-JOIN alignment between `INVARIANT_OBLIGATIONS`, `InvariantCheckKind`, CLI target labels, live `handler.rs` `/v1/*` routes, and this guide; enforces `EXTERNAL_TOOL_CONTRACTS` and per-OS 4-way `--release` parity so standing Shadow checks cannot silently drop from CI; and runs the full `--verify-shadow` suite (including strict RFC 8259 JSON & non-zero `hit_counts` validation) unconditionally inside default `cargo xtask --ci-local` without linking any workspace runtime crate into `xtask`.
- **Two-Stage Benchmark Measurement Pipeline**: When measuring live LLM or runtime latency benchmarks, keep `Verify` mode (`OutOfExecution`) off the timed path: (1) during timed execution, attach a passive bounded `MemoryNdjsonTelemetrySink` (zero disk I/O jitter) to capture `56 B` telemetry events; (2) after timed runs finish, run offline `0x0403` replay and `verify --conformance` verification over the recorded traces and seeds.

---

## 6. Related Documents

- **Boundary Cells & Invariants**: [`CELL-31`](../maps/BOUNDARY_CELL_MAP.md), [`CELL-38`](../maps/BOUNDARY_CELL_MAP.md), [`CELL-39`](../maps/BOUNDARY_CELL_MAP.md) in [`BOUNDARY_CELL_MAP.md`](../maps/BOUNDARY_CELL_MAP.md); [`INV-08`](../maps/VERIFICATION_MAP.md), [`INV-09`](../maps/VERIFICATION_MAP.md), [`INV-10`](../maps/VERIFICATION_MAP.md), [`INV-20`](../maps/VERIFICATION_MAP.md) in [`VERIFICATION_MAP.md`](../maps/VERIFICATION_MAP.md).
- **Architecture & Rationale**: [Architecture Overview](./architecture.md) | [Design Rationale](./design_rationale.md) | [Live Workspace Map](../maps/ARCHITECTURE_MAP.md) | [Allowlist & Exception Map](../maps/ALLOWLIST_MAP.md) | [Topological Excision Map](../maps/EXCISION_MAP.md).
- **Guides & Specs**: [Getting Started](./getting_started.md) | [Adapters & External Apps](./adapters_and_apps.md) | [Testing & Verification](./testing.md) | [`.lmnk` Specification](../specs/lmnk_spec.md) | [Container & Package Spec](../specs/container_spec.md).
