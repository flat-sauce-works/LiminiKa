# LiminiKa Architecture Overview

For the live auto-generated Mermaid dependency graph, circular 4-layer membership, crate inventory, and per-crate line counts, see [`ARCHITECTURE_MAP.md`](../maps/ARCHITECTURE_MAP.md) (`cargo xtask --sync-maps`). For the Static & Dynamic Verification Envelope, 5-segment circular test map, 4-branch Envelope, and axiom coverage matrix, see [`VERIFICATION_MAP.md`](../maps/VERIFICATION_MAP.md). For curated boundary cells and paired positive/veto witnesses, see [`BOUNDARY_CELL_MAP.md`](../maps/BOUNDARY_CELL_MAP.md). For the topological excision ledger, see [`EXCISION_MAP.md`](../maps/EXCISION_MAP.md). For static capability allowlists and Layer 2 semantic exceptions, see [`ALLOWLIST_MAP.md`](../maps/ALLOWLIST_MAP.md). All five maps are checked for staleness by `cargo xtask --check`. For enduring design principles and rejected designs, see [`design_rationale.md`](./design_rationale.md).

---

## 1. Axiomatic Foundation, Three-Role Topology & Non-Definition of Realization

LiminiKa is a deterministic **Interpretation Architecture** organized under **Non-Definition of Realization** and governed externally by `xtask/` (`Envelope`):

- **Defined Abstraction vs. Undefined Realization**: Inside a formal system, only **Abstraction (`R0`)** is completely definable; **Realization (`Physical` OS, hardware, I/O, and the `Human` author)** lies outside formal definition. **Interpretation (`R1`)** is the action of drawing a boundary line inside an undefined region to split it into defined and undefined halves, while **`Release`** is its inverse action returning held residency or persisted slots back to the unobserved margin.
- **Circular 4-Layer Epistemology vs. Acyclic Code `Lacuna`**: `Human` and `Physical` meet as undefined outer realities on a circular ring (`Human <-> Envelope <-> System(R0/R1/R2) <-> Physical`), and every tracked path in the repository belongs deterministically to one circular layer (`xtask` `tree_audit.rs`). Inside the formal code boundary, however, `Lacuna` (`Unobserved < Interior < Exterior < Undefined`) is strictly **acyclic** within any single frame (fail-closed). Cross-frame fault handoff (`A::Undefined == B::Unobserved`) is permitted strictly across distinct frames via `R1` `FrameBoundary<Src, Dst>` (`Src != Dst`) with immediate `Residency Release` and an anti-DoS `Suspended(FaultIsolated)` latch; `Confined` spaces execute on an orthogonal opaque overlay track (`0-bit` visibility from `Public`).
- **`liminal` x `Lacuna` & Dual Action of Interpretation (`PathBound -> Pathless`)**: Intentional pathless margins (`Lacuna`) allow controlled interpretation (pass-through, contact, release, or fault isolation). Every interpretation simultaneously adds provenance path depth in macro `R1` (`PathBound<T>`) and cuts off the exterior as `Unobserved`; before crossing into physical `R2` or C-ABI boundaries, `strip_path() -> Pathless<T>` removes internal path provenance so execution stays `O(1)` and leaks zero internal hierarchy.
- **Universal Width-4 Frame x 4 Closed Superpositions**: `Lanes4` (`active_mask`-guarded 256-state width-4 frame), the `64 B` `LacunaRuleTable` (with `StateMask256` preimage/diff masks), monotone `RejectFilter`, and strict width-4 zone-typed `Shadow` (`PublicShadowFrame` / `ConfinedShadowFrame`, exposed via `lmnk_shadow_select_best`) form a single invariant width-4 frame closed under four operations: (1) in-scope monotone narrowing (`Base o RejectFilter`), (2) 4-to-1 hierarchical fold, (3) cross-frame boundary handoff (`FrameBoundary<Src, Dst>`), and (4) orthogonal 2-layer `Public` + `Confined` composition.
- **Four Colorless Root Domains & 4-Branch `Envelope`**: `liminika-spec` and `TopologyGraph` classify spaces into four empirically frozen root domains—`State` (Active·Internal, root default), `Contact` (Active·External), `Trace` (Passive·Observation), and `Verify` (Passive·Introspection)—enforcing **Active-only-cites-Active** fail-closed so passive observation never perturbs active execution. Security is never a sibling domain; all four root domains are wrapped externally by the 4-branch `Envelope` (`StaticEnvelope`, `LawEnvelope`, `PhysicalEnvelope`, `GateEnvelope`).

### 1.1 Four-Root-Domain Empirical Review & Upward `LOCAL_ONLY` Propagation

After full implementation across `.lmnk 1.0`, multi-parent DAGs, `Shadow`, `WindowFrame`, `Recall`, `Trace`, `Verify`, and `liminika-kit`'s orthogonal `R2` facades and three-mode `Shadow` composition, the **4-root-domain partition is empirically frozen** (zero 5th root domain required):

| Root Domain | Polarity | Practical Selection Rule | Representative Runtime / Kit Responsibility |
| :--- | :--- | :--- | :--- |
| **`State`** (`state`, default) | Active · Internal | Owns internal working state, decaying traces (`Temporal`), or invariant reference anchors (`Timeless`) with no direct external I/O boundary. | `PageManager`, `TraceBank`, `OverlayPool`, Per-File Slot Seal (`.lmnkl`), `Recall` |
| **`Contact`** (`contact`) | Active · External | Owns an active boundary crossing into an external process, loopback sidecar, or egress-capable surface requiring `Clearance<Action\|Commit>`. | `LlmKernelAdapter`, `StreamArbiter`, `EgressPermit`, `VerifiedLaunchPermit`, `liminika-kit` loopback facade |
| **`Trace`** (`trace`) | Passive · Observation | Observes active execution read-only without mutating active state or injecting decisions back into `State`/`Contact`. | `PublicTraceStore`, `ConfinedTraceStore`, `64 B ShadowTraceRecord`, Level-1 `LMNK` (`profile = 3`) |
| **`Verify`** (`verify`) | Passive · Introspection | Replays, audits, shrinks, or proves structural/integrity invariants offline over recorded skeletons or packages without perturbing live execution. | `replay_level1_skeleton`, `replay_level1_segments`, `LMR2` Level-2 replay, `FirstDivergenceCell`, bounded `ddmin --map` & `ddmin_minimize_level1_segments`, `.lmnkb` (`ArtifactProvenance`) & `.lmnkp` verification, `IntegrityVerifyTarget` |

In a multi-parent DAG (`parents = a | b`, `MAX_LAYER_PARENTS = 4`), confinement markers propagate strictly **upward** to every ancestor while sibling portable branches stay isolated and `detach_local()` preserves `public_base_crc32`:

```text
                [root_hub (public)]  <--- inherits upward LOCAL_ONLY taint via confined_space
                   /            \          (excluded from PublicBroadcastView; public_base_crc32
                  /              \          stays bit-identical after `detach_local()`)
                 v                v
  [public_branch (public)]   [shared_parent (public)]  <--- inherits upward LOCAL_ONLY taint
     (PublicOnly-eligible;         /            \
      0-bit NI preserved)         v              v
                  [public_leaf (public)]   [confined_space (zone = confined)]
                   (PublicOnly-eligible)    (LOCAL_ONLY | NO_EGRESS; stripped by
                                             `detach_local()`; never enters `.lmnkp`)
```

```text
[External App Repos]          Desktop tools, game AI, embedded controllers
          |
[LiminiKa / apps/liminika/]   Official app shells (`cli` [incl. `serve`], `kit` [WASM-ready composite board & orthogonal R2 facades, default=["native","serve","llama"]], `llama` [loopback client])
          |
[LiminiKa / platform/]        Four environment-isolation capability layers (`fs`, `crypto`, `net`, `process`)
          |
[LiminiKa / adapters/]        Pure adapters (`projection`, `shadow` [zero-float autonomous search, WASM], `llm` [wire + arbiter + packer; 0 ext, 0 OS I/O, WASM])
          |
[LiminiKa / substrate/]       Pure domain-agnostic substrate (`abstraction/*`, `interpretation/*`; 0 ext deps, 0 OS I/O)
```

- **Accuracy-First Philosophy & Dynamic Telemetry Priority**:
  > **Sole Hardcoded Invariant (`#1`): Accuracy & Fidelity (bit-exact parity, two-zone secret confinement, fail-closed integrity).**
  Physical headroom ordering (GPU VRAM, CPU cache, system RAM, NVMe, I/O) is never hardcoded inside `substrate/`; it is derived dynamically from observed physical telemetry (`BoundBank`, anonymous `AxisId(0..8)`, `ResourceBroker`, `AxisTelemetrySnapshot`). Multi-space indices, dormant states, and calibration caches live in system RAM and NVMe SSD (`0 B` GPU VRAM delta across space scaling).
- **Non-Definition of Realization**: Only `R0` Abstraction laws and `R1` Interpretation contracts/codecs live in `substrate/` and `adapters/`. The four environment-isolation capability layers (`platform/{fs,crypto,net,process}`) project `R1` ports onto OS and cryptographic primitives without custom binary formats, domain semantics, raw string errors, cross-platform dependencies, or `adapters/` dependencies (`Law R2 = 0`, `Law R3 = 0`).
- **Live Crate Inventory & Purity Matrix**: Do not duplicate per-crate tables here; consult the auto-generated SSOT in [`docs/maps/ARCHITECTURE_MAP.md`](../maps/ARCHITECTURE_MAP.md).

---

## 2. Core Subsystems & Design Invariants

### 2.1 Boundary Axioms & Wire-Layout Hierarchy (`Lv.0 liminika-liminal`)

- **Four-State `Lacuna` Join-Semilattice**: `Unobserved (0) < Interior (1) < Exterior (2) < Undefined (3)` (1 B, `const fn fold_lossless`). Unobserved regions stay non-interfering; `Undefined` forces immediate fail-closed isolation.
- **Affine Graded `Clearance<Observed | Action | Commit, T>`**: Non-`Copy` / non-`Clone` capability witness supporting downward-only `.relax()`. Minting verified clearance (`mint_verified`) requires an unforgeable `PolicyEvalReport::is_clear()`, statically confined to `substrate/abstraction/liminal/src/axiom.rs` and `substrate/abstraction/kernel/src/junction.rs` by `xtask`.
- **Orthogonal `TemporalKind` & `TensionKind`**: Temporal ontology (`Temporal` / `Timeless`) governs zero-decay vs clock-advancing spaces. Non-veto boundary tension (`InterTimeless > TemporalTimeless > ClockDrift > UnobservedGap > BranchDivergence > None`) stays orthogonal to hard policy vetoes.
- **Power-of-Four Wire-Layout Hierarchy (`0 B` growth)**: `PortObservation` (`16 B`, `align(4)`) -> `BoundaryPulse` (`64 B`, `align(64)`, descending alignment, `16 B` zeroed tail) -> `256 B` (`TraceBank<16>`). `PortObservation::from_cross_space_pulse` demotes cross-space inputs to `Exterior` and strips privileges.
- **Monotonic Policy & Taint**: 8-bit `PolicyTag` (`0x3F` known mask; bits `6..=7` reserved) including `TAINTED_EGRESS_TRIAD = SECRET | UNTRUSTED_IN | EGRESS_SINK`, paired with 4-bit active `RESTRICT_*` (`0x0F` known mask: `LOCAL_ONLY`, `NO_EGRESS`, `EPHEMERAL`, `PINNED`; bits `4..=7` reserved) propagated monotonically upward.

### 2.2 Two-Layer `#[repr(transparent)]` Time Separation

Time is split cleanly into two zero-overhead `#[repr(transparent)]` layers so `Lv.0..=Lv.2` remain clockless and deterministic:

- **Layer 1 (`substrate/abstraction/liminal/src/epoch.rs`, clockless)**:
  - `LogicalEpoch(u32)` (`4 B`, saturating `.next()`): monotonic turn counter.
  - `AgeEpochs(u8)` (`1 B`): saturating logical age.
- **Layer 2 (`substrate/interpretation/codec/src/clock.rs`, runtime wall-clock & broker duration)**:
  - `WallClockSec(u64)` (`8 B`): UNIX wall-clock seconds with `.high_water()` protection against NTP backward jumps and `.decay_ticks_since()` for absence decay.
  - `DecayUnitSec(u32)` (`4 B`, `DISABLED = 0`): per-space discrete decay granularity.
  - `HoldTicks(u32)` (`4 B`): contention broker hysteresis window.

### 2.3 Single-Path Kernel & Fixed-Capacity State Banks (`Lv.1` & `Lv.2`)

- **One Execution Path (`step_kernel` / `step_kernel_validated`)**: Unifies fail-closed prechecks (`ValidatedTopology` skips redundant per-turn topology re-validation in `TopologyGraph` and `Runtime`), sparse port scanning, 3-Way Turn-Taint TCAM, two-clock finiteness (`ResourceBound` turn-cadence EMA + per-turn `StepBudget` chain cap), consumptive `EnergyTrace`, O(1) nominal stationary early return, `ContactLens` ephemeral channel projection, verified junction resolution (`VerifiedLink` / `match_verified`), and single best-lane selection (`lane_select.rs`, `k <= 1`) in one `#![no_std]` zero-alloc function.
- **Safe Auto-Vectorized Vector Scaler (`vector_scale.rs`: `scale_vector_64_q7` / `scale_authorized`)**: Scales the winning single 64-element signed Q0.7 lane vector by physical headroom into dual-precision `ScaledVector64` (`192 B`, `align(64)`, Q0.7 + sub-LSB Q0.15) with `0 unsafe` and `0 float`. Rust `KernelDecision` scaling is strictly gated behind a borrowed `&Clearance<Action, JunctionMatchInfo>` via `scale_authorized`.
- **Two Fixed-Capacity State Banks**: `TraceBank<N>` (locality-addressed consumptive traces) and `BoundBank<K>` (multi-axis physical viability bounds).

### 2.4 Pure `R1` Runtime vs. `R2` Environment-Isolation Capability Layers

To keep `substrate/interpretation/{codec,runtime}` and `adapters/llm` at `0` external dependencies, `0 std::fs`, and `wasm32-unknown-unknown` portable:

- **`substrate/interpretation/codec` (Pure `R1` Codecs, Capability Ports & Blueprint Audit SSOT)**:
  - **Pure `R1` Codecs, Framing Gate, `.lmnkb` Provenance, Per-File Slot Seal, `Trace`/`LMR2` Replay, `Clearance`-Gated Permits & `Copy` 0-`String` Ports (`framing.rs`, `base_artifact.rs`, `provenance.rs`, `blueprint.rs`, `clock.rs`, `path_policy.rs`, `ports.rs`, `seal/`, `trace_codec.rs`, `trace_shadow_codec.rs`, `replay_codec.rs`, `zip_codec.rs`, `integrity_codec.rs`, `state_store.rs`, `state_io.rs`, `package.rs`, `spec_compiler.rs`)**: Axiom-subordinate cryptographic framing gate (`framing.rs`, `Unclassified x Lacuna`, `8 B CryptoEnvelopeHeader`), standalone portable `.lmnkb` (`CONTAINER_PROFILE_BASE = 4`, covered `ArtifactProvenance` in `SECTION_KIND_PROVENANCE = 4`, two-axis `IntegrityState` x `ParentChainState` decoupled from `ArtifactAdmissionPolicy`), PQ-self-framed Per-File Slot Seal (`header_bytes: u16` at `@8..10`, `224 B` `LMSL`, `KeyWrap[2]`, 4 KiB buckets, 36-state `SealedSlotPipeline`, `SlotRecoveryAction`, `replace_keys`, `SealedExportLease`), Level-1 `LMNK` (`CONTAINER_PROFILE_TRACE = 3`, `64 B TraceHeader`, `64 B ShadowTraceRecord`, `0x0403` shadow ingress, `0x0404` `48 B` `TraceSegmentChainMeta`, optional `0xFF02` signature) & independent-signature self-framed `160 B LMR2` 2-tier DEK-wrap AEAD Level-2 replay snapshots (`ConfinedReplaySnapshot`, `min_seal_scheme`), inner `.lmnkl` (`SpaceStateMeta` v1), 4-element `.lmnkp` Store-ZIP (`source.lmnk`, optional 64 B-aligned `base.lmnkb`, `resources/*.bin`, `integrity.lmnkhash` / `signature.lmnksig`, Stage 1 `.lmnkl`/`.lmnkc` rejection), key-first BLAKE3 + Ed25519 integrity transcript framing (`LMNK-V2-*`), `audit_blueprint` static DAG/taint verification, `.lmnk -> AuditedBlueprint` compilation, and `Clearance`-gated `EgressPermit::from_action_clearance` / `LoopbackConfinedPermit::from_action_clearance` / `VerifiedLaunchPermit::from_commit_clearance` (validating `JunctionMatchInfo` fail-closed with zero raw constructors) live in pure `R1` (`0 float`, `0 ext`, WASM) over `Send + Sync` `RawSlotStore`, `Lv.2` `DigestPort`/`AeadCipherPort`/`SignatureVerifierPort`, `SigningKeyPort`, `KeyProvider`, `TempNonceSource`, `FileAclEnforcer`, and `LocalBlobStore`.
- **`substrate/interpretation/runtime` (Pure `R1` Interpretation Substrate, `spec -> codec -> runtime`)**:
  - **`Runtime`, `WholeView<'a>`, `confinement/`, `WindowFrame`, `Recall`, `Trace`, 2-Zone `IngressRing` & `Verify`**: Single `Send + Sync` execution and observation gateway (with private `RuntimeId` isolation) integrating `PageManager`, visibility-partitioned `ObserverIndex`, `ResourceBroker`, depth-0 `MonotonicWallClock`, visibility-partitioned `MapTelemetryIndex` (`public_plane` + `public_macro_epoch` vs `local_plane`), Active/Staging double-buffered `+-4` `WindowFrame` (`Undefined`/`FaultIsolated` short-circuit strictly before `Residency Release`), zone-separated disposable `PublicRecallIndex` / `EA-04` `ConfinedRecallIndex`, fixed-capacity `0`-alloc zone-separated `PublicTraceStore` / `EA-04` `ConfinedTraceStore` (`Skip`/`Nominal` `0`-emit, `CriticalChannel` 32-slot pinning + `RoutineChannel` 256-slot ring aligned with `INGRESS_RING_DEFAULT_CAPACITY = 256`) and automatic 2-zone `PublicIngressRing` / `ConfinedIngressRing` with atomic `INV-09`/`INV-11` `drain_public_trace_segment`, `verify/` (`DerivationStep`, 2-level `Ingress-Snapshot` Replay, continuous `replay_level1_segments` with explicit `lru_capacity` and `CriticalChannel` overflow fail-closed enforcement, `FirstDivergenceCell`, bounded single-run and two-level `ddmin_minimize_level1_segments`, paired-run simulation & `.lmnkp` public-seal auditing), and unified `confinement/` (Tree-Borrows width-4 `ProvenancePin4`/`BibaIntegrityPin` on `OverlayHandle`, irreversible `BroadcastProfile` / `PublicBroadcastView` over monotonic `PublicOnlyLockWitness`, and opt-in `debug-inspector` hard-blocked in release builds). All external observation routes strictly through `whole_view(scope)` / `public_whole_view()`.
  - **`Arc<TopologyGraph>` & `DynamicSpaceTable`**: Immutable diamond-safe multi-parent CSR topology (`MAX_LAYER_PARENTS = 4`, `parents()`, `parent_ports()`, `required_parent_mask()`, `layer_depth()`) built from `AuditedBlueprint` with CSR `CrossBoundaryLink` edges, visited-guarded single-visit DAG traversal/unfold, `O(K)` `MapFilter`, and sibling-order-invariant `public_base_crc32`. Template interning deduplicates identical `216 B` topologies across `4,096` spaces (`884,736 B -> 8,624 B`, `102.6x`). Mutable runtime state lives separately in `DynamicSpaceTable`, gated by `Clearance<Commit>`.
  - **`PageManager`, `ObserverIndex`, `OverlayPool` & `ResourceBroker`**: Disjoint `public_resident` and `confined_resident` LRU pools (`lru_capacity.max(1)` each), `DormantSpaceState` with deterministic `Drop` memory scrubbing, `ObserverIndex` warm partitioning (`<= 128 KiB` at `4,096` spaces), `OverlayPool` bounded `local_only` scratchpads, and anonymous `AxisId(0..8)` `ResourceBroker`.
- **`platform/{fs,crypto,net,process}` (Four Environment-Isolation Capability Layers, `0 runtime` — strictly over `liminika-codec`, per-crate external allowlists)**:
  - `platform/fs` (`liminika-platform-fs`): `FsSlotStore`, `OwnerOnlyAppendFile`, atomic direct-rename I/O, owner-only ACL reads, and symlink/reparse `path_guard` (`0` ext deps, `0 std::net/process/env`, mandatory Windows `FileAclEnforcer`).
  - `platform/crypto` (`liminika-platform-crypto`): sole host of the 6 audited Ed2024 crypto crates (`blake3`, `chacha20poly1305`, `ed25519-dalek`, `getrandom`, `subtle`, `zeroize`) implementing `Lv.2` `DigestPort` (BLAKE3), `AeadCipherPort` (XChaCha20-Poly1305), `SignatureVerifierPort` (Ed25519 `verify_strict`), `SigningKeyPort`, and `TempNonceSource` (`0 std::fs/net/process`).
  - `platform/net` (`liminika-platform-net`): permit-gated numeric loopback `127.x.y.z` / `[::1]` TCP connector (`connect_with_permit`, plus `connect_confined_inference` / `connect_confined_erase` consuming move-only halves from `LoopbackConfinedPermit::split_for_turn`), zero-dep `TcpLoopbackListener` with graceful write-close drain, and monotonic stopwatch (`0` ext deps, `0 std::fs/process`).
  - `platform/process` (`liminika-platform-process`): `WindowsSystem32AclEnforcer` (`0 std::time`) and non-shell `VerifiedProcessLauncher` consuming affine `VerifiedLaunchPermit` (`0` ext deps, `0 std::net`).

### 2.5 Pure Adapters (`adapters/{shadow,llm}`) & Official Apps (`apps/liminika/{cli,kit,llama}`)

- **`adapters/shadow` (`0` ext deps, `0` float, `0 std::fs/net/time/process`, WASM)**: Domain-agnostic autonomous `Shadow` search core (`default = ["runtime"]`; `--no-default-features` pure core) providing width-4 x depth-4 zone-monotonic search trees, `Sector` 4-Tree folding, pure-integer Tukey & 1-vs-Rest Box-Pareto ranking, 3+1 lane mediation, `StablePrefix`/`DynamicTail` budget partitioning, `56 B` zero-alloc `PublicShadowTelemetryEvent` + ring, and single-commit `runtime_bridge`, composed by `liminika-kit` into the three symmetric modes (`control` / `telemetry` / `verify`).
- **`adapters/llm` (`0` ext deps, `0 std::fs/net/time/process`, WASM)**: Separates `.lmnkc`-free `LlmContourProjector`, `ConfinedText`, calibrated `StreamSketcher`, `BoundaryBudgetPacker`, `EventSink`, zero-per-token-alloc pure `R1` external wire framing (`wire_error::LoopbackTarget`, `json_stream`, `wire`, `http`), and the 3-stage `StreamArbiter` from clearance-gated `DeepRopeSteerer` and two-zone `PagedLlmRuntime` (`LlmSlotCache` backed by `Box<dyn RawSlotStore>`). Building with `--no-default-features` compiles the pure core and pure wire/arbiter modules with zero `codec`/`runtime`/`spec` dependencies.
- **`apps/liminika/llama` (`liminika-llama`)**: Thin permit-gated loopback HTTP/1.1 + SSE transport and client shell wired over `adapters/llm` + `platform/net` (`0 platform/{fs,crypto,process}`, `0` external deps) with fail-closed KV taint latching and exact `LoopbackTarget == LoopbackEndpoint` parity.
- **`apps/liminika/kit` (`liminika-kit`)**: Official `R2` workflow facade & WASM-ready composite board crate (`default = ["native", "serve", "llama"]`; `--no-default-features` is the 10th `wasm32` crate with pluggable `InboundGatewayPort`, reusable `InboundSecurityPolicy`, `ShadowCompositeBoard`, pure NDJSON formatters, `ShadowGatewayHandler`, and the `shadow::verify` conformance engine; `native` adds Session/Blueprint, Per-File Slot Seal with `replace_keys`, Replay, `FsNdjsonTelemetrySink`, separated Bearer token load/generate, and 3-OS `VerifiedChildGuard`; `serve` adds physical `LoopbackGatewayPort` and `serve_shadow_loopback`; `llama` adds authentic-`Clearance`-gated Local Loopback Inference and upward `ShadowLlamaBridgeTarget`; `0` direct OS I/O in `src/`, `Law R2 = 0`, strictly `#[non_exhaustive]` `Copy` 0-`String` `KitError`).
- **`apps/liminika/cli` (`liminika-cli`)**: Thin `liminika` CLI dispatcher (`check`, `pack`, `verify [--simulate] [--map] [--conformance]`, `inspect`, `hash`, `keygen [--force]`, `init`, `serve [--shadow]`) delegating `R2` workflows through `liminika-kit` (`default-features = false, features = ["native", "serve"]`, `0` LLM, `0 std::fs` / `0 std::env` in `commands.rs`, `serve.rs`, and `verify_conformance.rs`).

---

## 3. Three-Granularity Model & Terminology Glossary

### 3.1 Three-Granularity Access & Round-Trip Matrix

LiminiKa organizes boundary control across three explicit structural granularities without collapsing them behind a single generic trait:

| Granularity & Owner | `Temporal` (Dynamic / Decaying) | Interpretation / Routing Boundary | `Timeless` (Invariant Reference) | Round-Trip / Cross-Boundary Contract |
| :--- | :--- | :--- | :--- | :--- |
| **Macro (`Domain`)**<br>`substrate/interpretation/runtime`: `Runtime`, `WholeView`, `shadow_tx/`, `BrokerRecencyView`, `TopologyGraph`, `MapTelemetryIndex`, `ResourceBroker` | Depth-0 `MonotonicWallClock` (`WallClockSec`), `MapTelemetryIndex` visibility-partitioned rolling tension/freeze telemetry, `ResourceBroker` hysteresis & tier demotion | `Runtime::step_space` / `step_shadow_{public,confined}` (`Reserved -> Active \| Disabled` 4-tuple CAS, `0 B` nominal `InlineList`, zone-separated `PublicShadowArena`/`ConfinedShadowArena`) + `whole_view`/`public_whole_view` single gateway, `MapFilter` subtree views, prior-epoch (`t - 1`) self-excluded `PORT_ROLE_TOPOLOGY_VIEW` injection | Immutable `Arc<TopologyGraph>` (Kahn DAG, indirect egress audit, `public_base_crc32`), initial `Timeless` anchor pulses | `StepOutcome` / `{Public,Confined}ShadowTurnOutcome` + optional `LlmContourDirective` / `commit_topology_mutation(&mut self, Clearance<Commit, ...>)`; outbound telemetry and Mermaid views stay strictly read-only/write-only |
| **Meso (`Space`)**<br>`substrate/interpretation/runtime`: `PageManager`, `ObserverIndex`, `SpaceStateStore`, `SealedSlotPipeline` over `platform/{fs,crypto}` | Per-space `SpaceEpochHeader` (`16 B`), flagless freeze (`ParentTurns` at depth `>= 2` or `WallClockSec` at depth `<= 1`), unified RAM-hit / reload absence decay | 2-partition `PageManager` deferred atomic eviction/activation behind `Runtime` (`on_slot_evicted` deferred strictly to `Active` commit), `ExecutorSlotHook`, CSR `CrossBoundaryLink` (`observes`) on-demand consultation | `TemporalKind::Timeless` spaces (`TOPOLOGY_FLAG_TIMELESS`, zero decay, frozen epoch/residual) consulted on demand with `20 B` `KernelState` rollback | Per-File Slot Seal (`<stem>.a.lmnkl`/`.b.lmnkl`, PQ-self-framed `224 B` `LMSL` + Pathless `space_binding_blake3` + 4 KiB XChaCha20-Poly1305 bucket + inner `64 B` `SpaceStateMeta` v1 + `64 B` `DormantPulse` + 3-section epoch parity) round-trip via `SpaceStateStore`; `CrossBoundaryLink` demotes cross-space pulses to `Exterior` with stripped privileges |
| **Micro (`Junction`)**<br>`substrate/abstraction/{liminal,kernel,core}` (`step_kernel` / `step_kernel_validated`, `ContactLens`, `ChannelFace`, `JunctionMatchInfo`, `TraceBank`/`BoundBank`, `scale_authorized`) | `LogicalEpoch`, `KernelState` (`20 B`), consumptive `EnergyTrace`, decaying `TraceBank<16>` | Single-path `step_kernel()`, `ContactLens` projection into `ChannelFaceRaw::channel_id`, verified junction resolution (`left_channel`/`right_channel`), strict `required_mask` single-lane selection (`k <= 1`) | `TOPOLOGY_FLAG_TIMELESS` / `PORT_ROLE_TIMELESS` invariant anchors, `SpaceTopology` (`216 B`) / `ValidatedTopology`, `PolicyTag` / `RESTRICT_*` monotonic rules | `BoundaryPulse` (`64 B`) + non-`Copy` `KernelDecision` owning affine `Clearance<Action\|Commit>`; `scale_authorized` strictly requires `&Clearance<Action, JunctionMatchInfo>` |

> [!NOTE]
> **`substrate/interpretation/ffi` (`liminika-ffi`) is an independent C11/C++20 language window strictly over Micro granularity (`Lv.0..=Lv.2`)**, statically prevented from depending on `liminika-codec` or `liminika-runtime`. It carries zero opaque handles, zero `void*`, zero floats, and zero heap allocations, exposing 18 caller-owned natural-aligned (`align <= 8 B`) POD functions (`0x0000_0B00`, umbrella `liminika.h`, bidirectional Prefix-Compat, single-SSOT `ffi/abi_manifest.json`) directly to C, C++, zero-`pip` Python `>= 3.10` `ctypes` ([`ffi/bindings/python/`](../../ffi/bindings/python/README.md)), C# `P/Invoke`, or embedded hosts.

### 3.2 Terminology & Mental Model Glossary

| Identifier | Layer | Plain Engineering Definition |
| :--- | :--- | :--- |
| **`Lacuna`** | `Lv.0 liminal` | 4-state observation classification (`Unobserved < Interior < Exterior < Undefined`) separating no-input, in-band agreement, out-of-band divergence, and fault. |
| **`Unclassified<T>`** | `Lv.0 liminal` | Unvalidated raw input carrier that forbids direct borrowing or unwrapping; values can only exit via `Lacuna` classification (`classify` / `classify_with`). |
| **`TemporalKind` (`Temporal` / `Timeless`)** | `Lv.0 liminal` | Time-ontology tag distinguishing clock-advancing decaying spaces (`Temporal`) from zero-decay invariant reference spaces (`Timeless`). |
| **`Clearance<Observed\|Action\|Commit, T>`** | `Lv.0 liminal` | Affine (non-`Copy`, non-`Clone`) zero-overhead type-level capability witness that can only be relaxed downward (`Commit -> Action -> Observed`); higher levels require a verified clear `PolicyEvalReport`. |
| **`LogicalEpoch` vs. `WallClockSec`** | `epoch.rs` / `clock.rs` | Two-layer time split: clockless monotonic step counter in `Lv.0` vs. runtime UNIX seconds with rollback protection in `Lv.3`. |
| **`BoundaryPulse`** | `Lv.0 liminal` | Fixed 64-byte (`align(64)`) summary frame emitted at the end of every `step_kernel()` call for parent folding or telemetry. |
| **`ContactLens`** | `Lv.1 kernel` | Parameter-free 16-byte bitmask selector projecting observed port signals and `locality_sig` bands into ephemeral 16-bit channel descriptors. |
| **`ChannelFace` / `junction`** | `Lv.1 kernel` | Validated channel descriptor (`ChannelFace`) and pairwise overlap-resolution contract (`VerifiedLink`, `match_verified`) governing clearance minting. |
| **`TraceBank` / `BoundBank`** | `Lv.2 core` | Two fixed-capacity, `#![no_std]`, zero-alloc state banks for decaying memory traces and multi-axis physical load bounds. |
| **`Calibration` (`.lmnkc`)** | `adapters/llm` | Disposable compiled model calibration cache storing base-prior PCA, OOD null envelopes, neutral references, and SimHash hyperplanes keyed by model fingerprint. |
| **`ArtifactProvenance` (`.lmnkb`)** | `Lv.3 codec` | Covered policy-neutral provenance metadata (`SECTION_KIND_PROVENANCE = 4`, `< 0xFF00`) authenticated inside standalone portable `.lmnkb` (`CONTAINER_PROFILE_BASE = 4`) containers, reporting two-axis `IntegrityState` x `ParentChainState` separately from caller `ArtifactAdmissionPolicy`. |
| **`replay_level1_segments` / `ddmin_minimize_level1_segments`** | `Lv.3 runtime` | Continuous multi-segment Level-1 offline replay (`0x0404` `TraceSegmentChainMeta`) with explicit `lru_capacity`, `CriticalChannel` overflow fail-closed enforcement, and two-level segment-then-step `ddmin` minimization. |
| **`cadence` / `DecayUnitSec`** | `.lmnk 1.0` / `codec` | Per-space discrete wall-clock interval (`<u32><s\|m\|h\|d>`, normalized to `<u32>s`; `0s` disables) converting dormant absence time into integer decay ticks for `TraceBank`. |

---

## 4. Related Specifications & Guides

- **Maps & Archives**: [Live Workspace Map (`ARCHITECTURE_MAP.md`)](../maps/ARCHITECTURE_MAP.md) | [Verification Envelope Map (`VERIFICATION_MAP.md`)](../maps/VERIFICATION_MAP.md) | [Boundary Cell Map (`BOUNDARY_CELL_MAP.md`)](../maps/BOUNDARY_CELL_MAP.md) | [Topological Excision Map (`EXCISION_MAP.md`)](../maps/EXCISION_MAP.md) | [Allowlist & Exception Map (`ALLOWLIST_MAP.md`)](../maps/ALLOWLIST_MAP.md) | [Archived Benchmarks (`benchmarks.md`)](../../archive/eval/benchmarks.md)
- **Specifications**: [Declarative `.lmnk` Specification](../specs/lmnk_spec.md) | [Container & Package Specification](../specs/container_spec.md) | [Minimal C-ABI Specification (`0x0000_0B00`)](../specs/c_abi_spec.md)
- **Guides**: [Design Rationale](./design_rationale.md) | [Shadow Guide](./shadow.md) | [Getting Started](./getting_started.md) | [Adapters & External Apps](./adapters_and_apps.md) | [Testing & Verification](./testing.md)
