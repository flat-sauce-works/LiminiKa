# LiminiKa Architecture Overview

For the live auto-generated Mermaid dependency graph and per-crate line counts, see [`ARCHITECTURE_MAP.md`](./ARCHITECTURE_MAP.md) (`cargo xtask --mermaid-workspace --output docs/architecture/ARCHITECTURE_MAP.md`). For the Static & Dynamic Verification Envelope invariant coverage matrix, see [`VERIFICATION_MAP.md`](./VERIFICATION_MAP.md) (`cargo xtask --verification-map --output docs/architecture/VERIFICATION_MAP.md`). Both maps are checked for staleness by `cargo xtask --check`.

---

## 1. Three-Tier Ecosystem & Accuracy-First Philosophy

LiminiKa is a domain-agnostic control runtime with OS-inspired primitives (paging, resource brokerage, and capability gates), organized into three tiers:

```text
[External App Repos]     Companion apps, game AI, embedded controllers
          |
[LiminiKa / adapters/]   Official adapters (`adapters/projection` -> `liminika-projection`, `adapters/llm` -> `liminika-llm`)
          |
[LiminiKa / crates/]     100% domain-agnostic core runtime (`0` lines of LLM/DB/network code)
```

- **Accuracy-First Hardware Trade-Off Hierarchy**:
  > **1. Accuracy & Fidelity (Non-Negotiable) > 2. GPU VRAM Conservation > 3. CPU L1/L2 Cache Locality > 4. System RAM, NVMe SSD & Spare CPU**
  Keeping GPU VRAM overhead minimal is a practical guideline to leave mainstream and mid-range local GPUs comfortable headroom—never a rule that sacrifices accuracy. Multi-space indices, dormant states, and calibration caches live in system RAM and NVMe SSD (`0 B` GPU VRAM delta across space scaling).
- **Core Runtime Boundary**: `crates/*` is statically forbidden from depending on `adapters/*` or importing LLM-domain vocabulary. **10 of 11** workspace crates enforce `#![forbid(unsafe_code)]`, **8 of 11** carry zero external dependencies, and **6 of 11** compile cleanly to `wasm32-unknown-unknown`.

---

## 2. Eleven-Crate Unidirectional Architecture

| Tier | Layer | Crate | Path | Purity & Key Responsibilities |
| :--- | :--- | :--- | :--- | :--- |
| Core Runtime | Lv.0 | `liminika-liminal` | `crates/liminal` | `#![no_std]`, `0 unsafe`, `0 float`, `0 fs/WASM`, `0 ext`. Boundary axioms (`Lacuna`, `Polarity`, `TemporalKind`, `TensionKind`, `Unclassified<T>`, affine `Clearance<Observed\|Action\|Commit, T>`), clockless `LogicalEpoch` time types, fixed-size wire units (`PortObservation` 16 B, `BoundaryPulse` 64 B), `PolicyTag`, `ScopeFrame`. |
| Core Runtime | Lv.1 | `liminika-kernel` | `crates/kernel` | `#![no_std]`, `0 unsafe`, `0 float`, `0 fs/WASM`, `0 ext`. Single-path `step_kernel()` + `ValidatedTopology` / `step_kernel_validated()`, `SpaceTopology` (216 B), `KernelState` (20 B), two-clock `ResourceBound` + `StepBudget`, consumptive `EnergyTrace`, `ContactLens`, 3-mode junction resolution, `CrossKindTension`, 3-Way Turn-Taint TCAM, single best-lane selection (`lane_select.rs`, `k <= 1`). |
| Core Runtime | Lv.2 | `liminika-core` | `crates/core` | `#![no_std]`, `0 unsafe`, `0 float`, `0 fs/WASM`, `0 ext`. `Aligned64<T>`, Slice-by-16 IEEE CRC32, `vector_scale.rs` (`scale_vector_64_q7` & clearance-gated `scale_authorized`), 64 B-aligned `LMNK` Container v3 (`0x0000_0900`) binary container codec, and fixed-capacity state banks (`TraceBank`, `BoundBank`, `PendingMap` with `RetentionState` and in-place slice ops). |
| Core Runtime | Lv.3 Spec | `liminika-spec` | `crates/spec` | `std`, `0 unsafe`, `0 float`, `0 fs/WASM`, `0 internal/external deps`. Structure-only `.lmnk` AST (`SpecDocument`, `TemporalKind`, `observes` links), DoS-bounded recursive-descent parser, structural validator, `detach_local()`, and canonical renderer. |
| Core Runtime | Lv.3 Host | `liminika-host` | `crates/host` | `std`, `0 unsafe`, `0 fs/WASM`, `0 ext`. Pure in-memory host runtime substrate: `DomainRuntime` + `DomainWholeView` gateway, `TopologyAtlas` (CSR `CrossBoundaryLink`, Euler-tour `DomainMapFilter`), `DynamicSpaceTable`, `PageManager`, `SpaceStateStore` trait, visibility-partitioned `ObserverIndex`, `MapTelemetryIndex`, `ResourceBroker` (`BrokerRecencyView`, `AxisTelemetrySnapshot`), `WallClockSec`/`HostPhysicalClock`, and Track A path sanitizer. |
| Core Runtime | Lv.3 Store | `liminika-store` | `crates/store` | `std`, `0 unsafe`, sole crate with 5 audited Ed2024 crypto crates (`blake3`, `ed25519-dalek`, `getrandom`, `sha2`, `zeroize`). Track B path & symlink confinement guard, BLAKE3/SHA-256/Ed25519 sealing, bounded `.lmnkl` v2 (`96 B` `HostMeta`) codec + `LocalStateStore`, `.lmnk -> TopologyAtlas` bridge, and `.lmnkp` Store-ZIP packaging. |
| Core Runtime | Lv.3 CLI | `liminika-cli` | `crates/cli` | `std`, `0 unsafe`, `0 direct ext`, `0 LLM`. Thin `liminika` binary (`check`, `pack`, `verify`, `inspect`, `keygen`). |
| Core Runtime | Lv.3 FFI | `liminika-ffi` | `crates/ffi` | `std`, audited FFI `unsafe`, `0 float`, `0 alloc`, `0 ext`, `cdylib`+`staticlib`+`rlib`. Minimal 13-function `0x0000_0900` C-ABI strictly over `Lv.0..=Lv.2` with zero `void*`, zero opaque handles, strict `reserved == 0`, and byte-exact error atomicity. |
| Official Adapter | Adapter Projection | `liminika-projection` | `adapters/projection` | `std`, `0 unsafe`, `0 fs/WASM`, `0 internal/external deps`, domain-agnostic vocabulary. Pure continuous geometry, covariance PCA (`BasePriorProfile`), stratified OOD null calibration (`NullCalibrationEnvelope`, `GeometricDeviation`), 4x8-bit Rademacher/orthogonal SimHash, 2D Procrustes phase estimation, and normalized Gram alignment. |
| Official Adapter | Adapter LLM | `liminika-llm` | `adapters/llm` | `std`, `0 unsafe`, `0 direct ext`, `default = ["runtime"]` + `prelude`. Two-layer hybrid boundary: `.lmnkc`-free `LlmContourProjector` & `PagedLlmRuntime::process_sidecar_turn`, clearance-gated `DeepRopeSteerer`, RoPE steering, script-stratified probes, `.lmnkc` prebake v2, and single-SSOT `runtime_bridge/`. `--no-default-features` builds zero-host/store/spec core. |
| Tooling | Tooling | `xtask` | `xtask` | `std`, `0 unsafe`, `0 ext`, `0` workspace deps. Static Verification Envelope (`envelope/`, `scanner/`, `gates/`, `render/`): DAG, passports, purity, wire/C-ABI anti-rot bulwarks, 3-layer tombstone gate, copyleft scan, global `#[ignore]` allowlist, CI contracts, `--audit-dead`, `--why-locus`, `--fix`, `--check-cpp`, and `ARCHITECTURE_MAP.md` / `VERIFICATION_MAP.md` / `EXCISION_MAP.md` renderers. |

---

## 3. Core Subsystems & Design Invariants

### 3.1 Boundary Axioms & Wire-Layout Hierarchy (`Lv.0 liminika-liminal`)

- **Four-State `Lacuna` Join-Semilattice**: `Unobserved (0) < Interior (1) < Exterior (2) < Undefined (3)` (1 B, `const fn fold_lossless`). Unobserved regions stay non-interfering; `Undefined` forces immediate fail-closed isolation.
- **Affine Graded `Clearance<Observed | Action | Commit, T>`**: Non-`Copy` / non-`Clone` capability witness supporting downward-only `.relax()`. Minting verified clearance (`mint_verified`) requires an unforgeable `PolicyEvalReport::is_clear()`, statically confined to `crates/liminal/src/axiom.rs` and `crates/kernel/src/junction.rs` by `xtask`.
- **Orthogonal `Polarity` x `TemporalKind` & `TensionKind`**: Epistemic provenance (`Actual` / `Predicted`) is orthogonal to temporal ontology (`Temporal` / `Timeless`). Non-veto boundary tension (`InterTimeless > TemporalTimeless > ClockDrift > UnobservedGap > BranchDivergence > None`) stays orthogonal to hard policy vetoes.
- **Power-of-Four Wire-Layout Hierarchy (`0 B` growth)**: `PortObservation` (`16 B`, `align(4)`) -> `BoundaryPulse` (`64 B`, `align(64)`, descending alignment, `14 B` zeroed tail) -> `256 B` (`TraceBank<16>`) -> `512 B` (`PendingMap<16>`). `PortObservation::from_cross_space_pulse` demotes cross-space inputs to `Exterior` and strips privileges.
- **Monotonic Policy & Taint**: 8-bit `PolicyTag` (`0xCF` known mask; bits `4..=5` reserved) including `TAINTED_EGRESS_TRIAD = SECRET | UNTRUSTED_IN | EGRESS_SINK`, paired with 4-bit active `RESTRICT_*` (`0x17` known mask: `LOCAL_ONLY`, `NO_EGRESS`, `EPHEMERAL`, `PINNED`; bit `3` reserved) propagated monotonically upward.

### 3.2 Two-Layer `#[repr(transparent)]` Time Separation

Time is split cleanly into two zero-overhead `#[repr(transparent)]` layers so `Lv.0..=Lv.2` remain clockless and deterministic:

- **Layer 1 (`crates/liminal/src/epoch.rs`, clockless)**:
  - `LogicalEpoch(u32)` (`4 B`, saturating `.next()`): monotonic turn counter.
  - `AgeEpochs(u8)` (`1 B`): saturating logical age.
- **Layer 2 (`crates/host/src/clock.rs`, host wall-clock & broker duration)**:
  - `WallClockSec(u64)` (`8 B`): UNIX wall-clock seconds with `.high_water()` protection against NTP backward jumps and `.decay_ticks_since()` for absence decay.
  - `DecayUnitSec(u32)` (`4 B`, `DISABLED = 0`): per-space discrete decay granularity.
  - `HoldTicks(u32)` (`4 B`): contention broker hysteresis window.

### 3.3 Single-Path Kernel & Fixed-Capacity State Banks (`Lv.1` & `Lv.2`)

- **One Execution Path (`step_kernel` / `step_kernel_validated`)**: Unifies fail-closed prechecks (`ValidatedTopology` skips redundant per-turn topology re-validation in `TopologyAtlas` and `DomainRuntime`), sparse port scanning, 3-Way Turn-Taint TCAM, two-clock finiteness (`ResourceBound` turn-cadence EMA + per-turn `StepBudget` chain cap), consumptive `EnergyTrace`, O(1) nominal stationary early return, `ContactLens` ephemeral channel projection, 3-mode junction resolution (`VerifiedLink` / `ProvisionalLink` / `SyntheticPair`), and single best-lane selection (`lane_select.rs`, `k <= 1`) in one `#![no_std]` zero-alloc function.
- **Safe Auto-Vectorized Vector Scaler (`vector_scale.rs`: `scale_vector_64_q7` / `scale_authorized`)**: Scales the winning single 64-element signed Q0.7 lane vector by physical headroom into dual-precision `ScaledVector64` (`192 B`, `align(64)`, Q0.7 + sub-LSB Q0.15) with `0 unsafe` and `0 float`. Rust `KernelDecision` scaling is strictly gated behind a borrowed `&Clearance<Action, JunctionMatchInfo>` via `scale_authorized`.
- **Three Fixed-Capacity State Banks**: `TraceBank<N>` (locality-addressed consumptive traces), `BoundBank<K>` (multi-axis physical viability bounds), and `PendingMap<N>` (cross-turn unresolved predicted junctions backed by `8 B` `RetentionState` decay state).

### 3.4 Hot/Cold Host Separation (`crates/host` vs. `crates/store`)

To keep `crates/host` at `0` external dependencies, `0 std::fs`, and `wasm32-unknown-unknown` portable:

- **`crates/host` (Hot In-Memory Substrate)**:
  - **`DomainRuntime` & `DomainWholeView<'a>` (Single Host Execution & Observation Gateway)**: Integrates `PageManager`, visibility-partitioned `ObserverIndex`, `ResourceBroker`, depth-0 `HostPhysicalClock`, and visibility-partitioned `MapTelemetryIndex` (`public_plane` + `public_macro_epoch` vs `local_plane`). All external observation of pulses, worldlines, telemetry snapshots, pager residency, clocks, physical axis headroom, and write-only Mermaid diagrams routes strictly through `whole_view(scope)` / `public_whole_view()` (`DomainWholeView<'a>`, zero raw bypass accessors). Drives `TraceBank`/`PendingMap` in-step, enforces flagless freeze with unified RAM-hit / `.lmnkl`-reload absence catch-up (`HostPhysicalSec` for depth `<= 1`, `ParentTurns` mandatory at depth `>= 2`, zero-decay for `Timeless`), consults passive `CrossBoundaryLink` targets fail-closed on demand with `20 B` `KernelState` rollback (`local_epoch += 1` strictly once), injects prior-epoch (`t - 1`) self-excluded, visibility-scoped telemetry into `PORT_ROLE_TOPOLOGY_VIEW`, and requires moving `Clearance<Commit>` for topology mutations.
  - **`Arc<TopologyAtlas>` & `DynamicSpaceTable`**: Structural topology is immutable and read-mostly, compiled via Kahn DAG ordering with CSR `CrossBoundaryLink` edges, fixed-point indirect egress taint audit, Euler-tour `O(K)` `DomainMapFilter`, and sibling-order-invariant `public_base_crc32`. **`SpaceTopology` template interning** deduplicates identical `216 B` topologies across `4,096` spaces (`884,736 B -> 8,624 B`, `102.6x`). Mutable runtime state lives separately in `DynamicSpaceTable`, gated by `Clearance<Commit>`.
  - **`PageManager`**: Virtual-memory on-demand space paging (`16 -> 256 -> 4,096` spaces) operated exclusively behind `DomainRuntime`, delegating persistence solely through `Box<dyn SpaceStateStore>` (with `NoopStateStore` for pure in-memory/WASM hosts), preserving dirty residents on eviction write, load, or activation hook failure, and coordinating executors via fallible `ExecutorSlotHook::on_slot_activated -> Result<(), SlotHookError>` (with infallible `on_slot_evicted` for RAM/handle reclamation).
  - **B x C Hybrid `ObserverIndex`**: Combines Tier 1 dense per-space `SpaceWorldlineHeader` records (`16 B/space` = `64 KiB` at `4,096` spaces), a parallel `4 B/space` global macro-activity table (`16 KiB` at `4,096` spaces), and a bounded Tier 2 warm pool (`256..=512` slots x `64 B` + reverse owner table) partitioned via `ObserverIndex::for_atlas` into disjoint public (`[0..public_warm_cap]`, `>= 1`) and confined slices (`+512 B` bitmap at `4,096` spaces -> `99,840–117,248 B`), failing closed to Tier 1 on eviction with zero aliasing or cross-partition interference.
  - **Generic `ResourceBroker`**: Single-broker contention arbiter over anonymous `AxisId(0..8)` telemetry gradients (`AxisTelemetrySnapshot <= 104 B` `Copy` POD), 4-phase priority ordering (unfocused elastic -> unfocused `MustSleep`/sleep -> focused elastic -> focused accuracy floor protected), 2-pass cross-axis `pressured_mask` thrashing guard, `BrokerRecencyView<'a>` (`Copy`, scope-safe `Debug`) for `max Delta t` single-slot eviction without `&ObserverIndex` borrow conflicts, width x `HoldTicks` hysteresis, and `DomainRuntime::arbitrate_resources`.
- **`crates/store` (Cold Disk & Audited Crypto Substrate)**:
  - Implements `LocalStateStore: SpaceStateStore` for atomic unique-temp direct-rename `.lmnkl` v2 (`96 B` `HostMeta`) persistence, `MAX_CONTAINER_BYTES`-bounded loads, 4-section epoch parity verification, `.corrupt` quarantine, and Track B symlink/device-prefix confinement guards.
  - Owns all 5 audited Ed2024 crypto crates (`blake3`, `ed25519-dalek`, `getrandom`, `sha2`, `zeroize`) with BLAKE3 `0xFF03` default, SHA-256 `0xFF01` explicit compatibility, and algorithm-bound Ed25519 `0xFF02` `verify_strict`.

### 3.5 Official LLM Adapter (`adapters/llm` — `liminika-llm`)

- **Two-Layer Hybrid Boundary**: Separates a `.lmnkc`-free `LlmContourProjector` (`contour.rs`, `0` host/store/prebake deps, zero hardcoded thresholds/prompt templates, usable by sidecar runtimes such as `llama.cpp`) from clearance-gated `DeepRopeSteerer` (`steerer.rs`, strictly requiring `&Clearance<Action, JunctionMatchInfo>` for `scale_authorized`).
- **Single-SSOT Paging & Model-Level `Arc<PrebakeArtifact>` Sharing**: `PagedLlmRuntime` (`runtime_bridge/`) pairs `DomainRuntime` (sole owner of kernel state banks) with `LlmSlotCache` (configured via explicit `SlotMatchConfig`; `LlmSlot` retains strictly shared `Arc<PrebakeArtifact>` / `Arc<SimHashEncoder>` + `ShortTextMemory` with redacted `Debug` formatting and monotonic secret-recall taint propagation). All runtime observation routes strictly via `whole_view`/`public_whole_view`, while `parts_mut()` enables zero-conflict `LlmBrokerDomain` + `DomainRuntime::arbitrate_resources` wiring with bounded restore quarantine (`64`/`256`, zero phantom wake), `< 1 MiB` constant calibration RAM, a 2-slot focus floor, and `GPU_VRAM_DELTA_BYTES = 0`.
- **Feature Isolation**: Default `runtime` feature exposes `runtime_bridge`, `prelude`, and re-exports `host`, `store`, `spec`. Building with `--no-default-features` compiles the pure LLM contour/steerer/math/calibration/prebake/bridge core with zero `host`/`store`/`spec` dependencies.

---

## 4. Three-Granularity Model & Terminology Glossary

### 4.1 Three-Granularity Access & Round-Trip Matrix

LiminiKa organizes boundary control across three explicit structural granularities without collapsing them behind a single generic trait. Each granularity maintains clean separation between dynamic `Temporal` state, the interpretation/routing boundary, and zero-decay `Timeless` invariants:

| Granularity & Owner | `Temporal` (Dynamic / Decaying) | Interpretation / Routing Boundary | `Timeless` (Invariant Reference) | Round-Trip / Cross-Boundary Contract |
| :--- | :--- | :--- | :--- | :--- |
| **Macro (`Domain`)**<br>`crates/host::DomainRuntime`, `DomainWholeView`, `BrokerRecencyView`, `TopologyAtlas`, `MapTelemetryIndex`, `ResourceBroker` | Depth-0 `HostPhysicalClock` (`WallClockSec`), `MapTelemetryIndex` visibility-partitioned rolling tension/freeze telemetry, `ResourceBroker` hysteresis & tier demotion | `DomainRuntime::step_domain` + `whole_view`/`public_whole_view` single gateway, `DomainMapFilter` subtree views, prior-epoch (`t - 1`) self-excluded `PORT_ROLE_TOPOLOGY_VIEW` injection | Immutable `Arc<TopologyAtlas>` (Kahn DAG, indirect egress audit, `public_base_crc32`), initial `Timeless` anchor pulses | `DomainStepOutcome` + optional `LlmContourDirective` / `commit_topology_mutation(&mut self, Clearance<Commit, ...>)`; outbound telemetry and Mermaid views stay strictly read-only/write-only |
| **Meso (`Space`)**<br>`crates/host::PageManager`, `ObserverIndex`, `SpaceStateStore`, `crates/store::LocalStateStore` | Per-space `SpaceWorldlineHeader` (`16 B`), flagless freeze (`ParentTurns` at depth `>= 2` or `HostPhysicalSec` at depth `<= 1`), unified RAM-hit / reload absence evaporation | `PageManager` resident eviction/activation behind `DomainRuntime`, `ExecutorSlotHook`, CSR `CrossBoundaryLink` (`observes`) on-demand consultation | `TemporalKind::Timeless` spaces (`TOPOLOGY_FLAG_TIMELESS`, zero decay, frozen epoch/residual) consulted on demand with `20 B` `KernelState` rollback | `.lmnkl` v2 (`96 B` `HostMeta` + 4-section epoch parity) round-trip via `SpaceStateStore`; `CrossBoundaryLink` demotes cross-space pulses to `Exterior` with stripped privileges |
| **Micro (`Junction`)**<br>`crates/{liminal,kernel,core}` (`step_kernel` / `step_kernel_validated`, `ContactLens`, `ChannelFace`, `JunctionMatchInfo`, `TraceBank`/`BoundBank`/`PendingMap`, `scale_authorized`) | `LogicalEpoch`, `KernelState` (`20 B`), consumptive `EnergyTrace`, decaying `TraceBank<16>` & `PendingMap<16>` (`RetentionState`) | Single-path `step_kernel()`, `ContactLens` projection into `ChannelFaceRaw::channel_id`, 3-mode junction resolution (`left_channel`/`right_channel`), strict `required_mask` single-lane selection (`k <= 1`) | `TOPOLOGY_FLAG_TIMELESS` / `PORT_ROLE_TIMELESS` invariant anchors, `SpaceTopology` (`216 B`) / `ValidatedTopology`, `PolicyTag` / `RESTRICT_*` monotonic rules | `BoundaryPulse` (`64 B`) + non-`Copy` `KernelDecision` owning affine `Clearance<Action\|Commit>`; `scale_authorized` strictly requires `&Clearance<Action, JunctionMatchInfo>` |

> [!NOTE]
> **`crates/ffi` (`liminika-ffi`) is an independent C11/C++20 language window strictly over Micro granularity (`Lv.0..=Lv.2`)**, not a domain adapter (`adapters/`). It carries zero `host`/`store`/`spec` dependencies, zero opaque handles, zero `void*`, zero floats, and zero heap allocations, exposing 13 caller-owned POD functions (`0x0000_0900`) directly to C, C++, or embedded hosts.

### 4.2 Terminology & Mental Model Glossary

Public Rust types, C-ABI symbols, and `.lmnk` keywords use compact domain-agnostic names. The table below maps each core identifier to its plain engineering meaning:

| Identifier | Layer | Plain Engineering Definition |
| :--- | :--- | :--- |
| **`Lacuna`** | `Lv.0 liminal` | 4-state observation classification (`Unobserved < Interior < Exterior < Undefined`) separating no-input, in-band agreement, out-of-band divergence, and fault. |
| **`Unclassified<T>`** | `Lv.0 liminal` | Unvalidated raw input carrier that forbids direct borrowing or unwrapping; values can only exit via `Lacuna` classification (`classify` / `classify_with`). |
| **`Polarity` (`Actual` / `Predicted`)** | `Lv.0 liminal` | Epistemic provenance tag distinguishing live physical observations (`Actual`) from derived hypotheses or residual projections (`Predicted`). |
| **`TemporalKind` (`Temporal` / `Timeless`)** | `Lv.0 liminal` | Orthogonal time-ontology tag distinguishing clock-advancing decaying spaces (`Temporal`) from zero-decay invariant reference spaces (`Timeless`). |
| **`Clearance<Observed\|Action\|Commit, T>`** | `Lv.0 liminal` | Affine (non-`Copy`, non-`Clone`) zero-overhead type-level capability witness that can only be relaxed downward (`Commit -> Action -> Observed`); higher levels require a verified clear `PolicyEvalReport`. |
| **`LogicalEpoch` vs. `WallClockSec`** | `epoch.rs` / `clock.rs` | Two-layer time split: clockless monotonic step counter in `Lv.0` (`crates/liminal/src/epoch.rs`) vs. host UNIX seconds with rollback protection in `Lv.3` (`crates/host/src/clock.rs`). |
| **`BoundaryPulse`** | `Lv.0 liminal` | Fixed 64-byte (`align(64)`) summary frame emitted at the end of every `step_kernel()` call for parent folding or telemetry. |
| **`ContactLens`** | `Lv.1 kernel` | Parameter-free 16-byte bitmask selector projecting observed port signals and `locality_sig` bands into ephemeral 16-bit channel descriptors. |
| **`ChannelFace` / `junction`** | `Lv.1 kernel` | Polarity-typed channel descriptor (`ChannelFace<Actual\|Predicted>`) and pairwise overlap-resolution contract (`VerifiedLink`, `ProvisionalLink`, `SyntheticPair`) governing clearance minting. |
| **`TraceBank` / `BoundBank` / `PendingMap`** | `Lv.2 core` | Three fixed-capacity, `#![no_std]`, zero-alloc state banks for decaying memory traces, multi-axis physical load bounds, and unresolved cross-turn `Predicted` hypotheses. |
| **`Prebake` (`.lmnkc`)** | `adapters/llm` | Disposable compiled model calibration cache storing base-prior PCA, OOD null envelopes, neutral references, and SimHash hyperplanes keyed by model fingerprint. |
| **`decay_unit_sec`** | `.lmnk` / `host` | Per-space discrete wall-clock interval (in seconds; `0` disables) converting dormant absence time into integer decay ticks for `TraceBank` and `PendingMap`. |

---

## 5. Related Specifications & Guides

- **Architecture**: [Live Workspace Map (`ARCHITECTURE_MAP.md`)](./ARCHITECTURE_MAP.md) | [Verification Envelope Map (`VERIFICATION_MAP.md`)](./VERIFICATION_MAP.md) | [Benchmarks & Evaluation Results](./benchmarks.md)
- **Specifications**: [Declarative `.lmnk` Specification](../specs/lmnk_spec.md) | [Container & Package Specification](../specs/container_spec.md) | [Minimal C-ABI Specification (`0x0000_0900`)](../specs/c_abi_spec.md)
- **Guides**: [Getting Started](../guides/getting_started.md) | [Adapters & External Apps](../guides/adapters_and_apps.md) | [Testing & Verification](../guides/testing.md)
