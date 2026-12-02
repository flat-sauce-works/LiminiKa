# LiminiKa Architecture Overview (`v0.6.0`)

## 1. Core Architectural Model

LiminiKa separates universal boundary axioms (`liminika-liminal`), semantic-free control and steering primitives (`liminika-core`), and host/model/composite integration (`liminika-adapter`, `liminika-dsl`, `liminika-cli`) across a strict unidirectional dependency chain:

```text
liminika-liminal -> liminika-core -> liminika-adapter (host -> llm -> composite) -> liminika-cli / apps
```

Splitting `liminika-liminal` out as a zero-dependency `#![no_std]` `#![forbid(unsafe_code)]` root keeps boundary typestate proofs and universal descriptors independent of compute kernels, while isolating three execution drivers (`Spine`, `Ego`, and `Envelope`) at Layer 3 of `liminika-core` ensures that fast mechanical reflexes, symmetry-breaking exploration, and hard viability bounds cannot cross-contaminate or silently override one another.

### 1.1 Five-Layer Unidirectional DAG

`liminika-liminal` and `liminika-core` are strictly `#![no_std]` with zero hot-path dynamic allocation ($C_{\mathrm{alloc}} = 0$) and enforce a five-layer unidirectional dependency graph rooted at `liminal`:

```text
liminal (Lv.0) -> foundation (Lv.1) -> stigmergy (Lv.2) -> drivers (Lv.3) -> runtime (Lv.4)
```

- **Lv.0 `liminika-liminal` (`src/liminal/`, zero-dep `#![no_std]` `#![forbid(unsafe_code)]`)**: Defines the boundary axiom (`Indivisible<Unmarked, T>`, `Scoped<O: Cuttable, T>`, `Indivisible<C: IndivisiblePhase, T>`, open `AbstractDomain`), orthogonal cut and 4-state `Lacuna` (`Unobserved`, `SelfRef`, `Exterior`, `Undefined`) definitions, `BitCut{8,16,32,64}`, `LacunaPartition8`, branchless TCAM policy clauses (`PolicyClause`, `TagClause`, `DriverCaps`, `PolicyTag`), dynamic scope and port observation primitives (`ScopeFrame`, `PortObservation`, `WorkloadMatrix`), unified 64-byte `BoundaryPulse`, 128-byte `LiminalSpaceMap`, `LiminalThresholdState`, and `AttributionTag`. Re-exported to `liminika-core` data-plane users via `src/core/src/liminal.rs`, while boundary typestate wrappers stay `pub(crate)` inside `liminika-core`.
- **Lv.1 `foundation/` (`core` + non-axiom `liminal` data plane only)**: Pure compute root containing portable SWAR/SIMD kernels, non-saturating 16-slot Q7/Q15 phase composition (`branchless_q7_compose_signed_slots_16x64`), RoPE phase operators, Rank-1 outer-product kernels, sheaf cohomology utilities, CRC32 tables, and centralized `Pod` implementations. Contains zero `Scoped`, `Indivisible`, or `liminal::axiom` imports.
- **Lv.2 `stigmergy/`**: Implements the 8-lane `StigmergicSubstrate` (`2,816 B`), `CorePrimitiveState` (`64 B`), Q0.7 pheromone calculus, `PhaseAnchorRecord` (`"LNKR"`), `PointerTrail`, `PhaseSteeringEngine`, and `ResidualAdapterEngine`.
- **Lv.3 `drivers/`**: Houses three mutually isolated execution drivers (`spine`, `ego`, `envelope`) with strict 6-pair sibling isolation, mediated through `DistortionTension` (`32 B`), `BoundaryPulse` (`64 B`), and Lv.4 orchestration.
- **Lv.4 `runtime/`**: Hosts `RuntimeContext` (`4,224 B`, `66 CL`, `align(64)`, `!needs_drop`), `CoreTelemetryBank` (`512 B`, `8 CL`), `CompositeSpaceBoard` (`1,152 B`), `&mut GatewayFrame`, `StandardPhaseKvGopCache`, `LmnkContainerView`, static `CORE_TOPOLOGY` (`64 B`, `topology_crc32 = 0xB8B667A4`), and the 33-function C-ABI firewall (`0x0000_0600`).

### 1.2 Two Primitives × Three Isolated Drivers

Every runtime action carries a compact 3-bit `AttributionTag` (`[Driver(2b) | Primitive(1b)]`) partitioning provenance across two geometric primitives and three mutually isolated drivers:

| Axis | Component | Role |
| :--- | :--- | :--- |
| **Primitive 0** | `Liminal` | Boundary thresholds (`LiminalThresholdState`), 4-state `Lacuna` epistemic partitioning, unified 64 B `BoundaryPulse`, 128 B `LiminalSpaceMap`, zero-aperture non-observation, and `Exterior` sandbox staging. |
| **Primitive 1** | `Stigmergy` | 8-lane anonymous working substrate (`StigmergicSubstrate`), 8-granule quorum, volatile Q0.7 traces, and crystallized `PhaseAnchorRecord` centroids. |
| **Driver 0** | `Spine` (`drivers/spine`) | Deterministic mechanical reflexes (`SystemSpineState`), I/P-Frame transition control, whole-token bypass (`AnonymousComputePool`), and dynamic logits observation stride. |
| **Driver 1** | `Ego` (`drivers/ego`) | Always-present symmetry breaking (`EgoSymmetryConfig` `16 B`, `propose_symmetry_break`) gated by observed conflict and `DistortionTension` (`32 B`), emitting `SpeculativeDiscovery` (`Activatable + !Groundable`) rescopes without mutating grounded truth. |
| **Driver 2** | `Envelope` (`drivers/envelope`) | Immutable viability bounds (`EnvelopeBounds`, `EnvelopeState`), host pin floors, `RESTRICT_PINNED` reject-side clipping, bounded pressure/chatter/exterior contraction, calm recovery, and online baseline EMA. |

### 1.3 Layered Adapter Separation & Autonomous Calibration

`liminika-liminal` is completely domain-agnostic (`0` dependencies, `#![no_std]`, `#![forbid(unsafe_code)]`), while `liminika-core` contains zero application-specific logic and isolates low-level neural steering/decode kernels from universal `liminal`, `Envelope`, and `Ego` primitives; both compile to native static/shared libraries as well as `wasm32-unknown-unknown`. Host applications integrate through a three-tier adapter hierarchy in `src/adapter/src/` with zero `liminal::axiom` or `Scoped<` imports:

1. **`liminika-adapter::host` (app-agnostic substrate)**: Anchor pager, cross-restart equilibrium persistence, composite `HostSpaceRuntime`, pure-`std` `.lmnkp` Store ZIP packaging (`host/package`), two-track path sanitizer (`host/path_guard`), and SHA-256/Ed25519 container integrity (`host/integrity`), strictly isolated from LLM vocabulary.
2. **`liminika-adapter::llm` (model integration)**: Abstract-receiver traits (`RopeSteeringTarget`, `TokenSequenceEncoder`, `PrefixAliasProbe`, `TurnKvCacheStepping`), `RecallEnvelopeBounds` viability envelope, automatic layer selection (`--layer-mask=auto`), two-fold cross-fitted null calibration, two-tier Guard suppression, and `[IMG]` patch token masking.
3. **`liminika-adapter::composite` (turn & timeline orchestration)**: `TurnOrchestrator` (`#[must_use] prepare_turn` → sealed `TurnSteeringPlan`) and dual-track `.lmnkc` GOP timeline codec (`composite/timeline`).
4. **`liminika-cli` / `examples/candle_eval`**: Thin command-line and local evaluation frontends delegating all mutable core orchestration through `liminika-adapter`.

---

## 2. Live Architecture Diagrams (`cargo xtask`)

All diagrams and tables below are generated directly from the live source tree and `CORE_TOPOLOGY`. To regenerate them after structural changes:

```bash
cargo xtask --mermaid --mermaid-workspace --liminal-map
```

### 2.1 Core Five-Layer Unidirectional DAG (`cargo xtask --mermaid`)

```mermaid
flowchart TD
    L0_liminal["Lv.0 liminal<br/>Boundary Axioms & AbstractDomain<br/>14 files / 6,360 LOC"]
    L1_foundation["Lv.1 foundation<br/>Pure SWAR, RoPE & Cohomology<br/>26 files / 16,989 LOC"]
    L2_stigmergy["Lv.2 stigmergy<br/>Substrate & PhaseAnchors<br/>21 files / 14,054 LOC"]
    subgraph L3_drivers["Lv.3 drivers (Orthogonal Axes & Tension)"]
        L3_spine["drivers/spine<br/>Reflex & EntropyController<br/>7 files / 3,884 LOC"]
        L3_ego["drivers/ego<br/>EgoSymmetryConfig & Symmetry<br/>2 files / 353 LOC"]
        L3_envelope["drivers/envelope<br/>Bounds & EnvelopeState<br/>1 file / 938 LOC"]
        L3_drivers_hub["drivers/mod<br/>DistortionTension<br/>1 file / 366 LOC"]
    end
    L4_runtime["Lv.4 runtime<br/>Context, Gateway, Horizon, ABI<br/>45 files / 30,404 LOC"]

    L0_liminal -->|21 refs| L1_foundation
    L0_liminal -->|26 refs| L2_stigmergy
    L1_foundation -->|63 refs| L2_stigmergy
    L0_liminal -->|8 refs| L3_spine
    L1_foundation -->|5 refs| L3_spine
    L0_liminal -->|1 ref| L3_ego
    L1_foundation -->|1 ref| L3_ego
    L0_liminal -->|1 ref| L3_envelope
    L1_foundation -->|1 ref| L3_envelope
    L2_stigmergy -->|1 ref| L3_envelope
    L0_liminal -->|42 refs| L4_runtime
    L1_foundation -->|49 refs| L4_runtime
    L2_stigmergy -->|55 refs| L4_runtime
    L3_spine -->|1 ref| L4_runtime
    L3_drivers_hub -->|18 refs| L4_runtime
```

### 2.2 Workspace Crate & Gate Graph (`cargo xtask --mermaid-workspace`)

```mermaid
flowchart TD
    %% Legend: solid arrow (-->) = Mutable State Gate; dashed arrow (-.->) = Value/Pod Ref
    subgraph WS_HOSTS["Workspace Host Crates & Evaluation Harness"]
        W_dsl["liminika-dsl<br/>Parser & AST<br/>5 files / 1,422 prod LOC"]
        W_cli["liminika-cli<br/>CLI & C-ABI Smoke<br/>1 file / 1,473 prod LOC"]
        W_eval["candle_eval<br/>Thin Eval Harness<br/>21 files / 14,634 prod LOC"]
    end
    subgraph WS_ADAPTER["Canonical Adapter Gate (liminika-adapter)"]
        W_adapter["liminika-adapter (llm & composite)<br/>ModelSteeringAdapter, TurnOrchestrator, Corpus<br/>27 files / 15,584 prod LOC"]
        W_host["liminika-adapter (host/)<br/>App-Agnostic Host (LLM-isolated)<br/>7 files / 5,628 prod LOC"]
    end
    subgraph WS_CORE["liminika-core (#![no_std] 5-Layer Unidirectional DAG)"]
        L0_liminal["Lv.0 liminal<br/>Axioms & Lacuna<br/>14 files / 6,360 LOC"]
        L1_foundation["Lv.1 foundation<br/>SWAR, RoPE, Pod<br/>26 files / 16,989 LOC"]
        L2_stigmergy["Lv.2 stigmergy<br/>Substrate & Anchors<br/>21 files / 14,054 LOC"]
        subgraph WS_L3["Lv.3 drivers (Orthogonal Axes & Tension)"]
            L3_spine["Lv.3 drivers/spine<br/>Spine SSOT<br/>7 files / 3,884 LOC"]
            L3_ego["Lv.3 drivers/ego<br/>Ego Symmetry<br/>2 files / 353 LOC"]
            L3_envelope["Lv.3 drivers/envelope<br/>Safety Envelope<br/>1 file / 938 LOC"]
            L3_drivers_hub["Lv.3 drivers/mod<br/>DistortionTension<br/>1 file / 366 LOC"]
        end
        L4_runtime["Lv.4 runtime<br/>Context, Gateway, ABI<br/>45 files / 30,404 LOC"]
    end

    W_cli -.->|"Value/AST (1 ref)"| W_dsl
    W_cli -->|"Mutable Gate (6 calls)"| W_adapter
    W_cli -.->|"Value/Pod & Inspect (19 refs)"| L4_runtime
    W_cli -.->|"C-ABI Smoke Allowlist (4 calls)"| L4_runtime
    W_eval -->|"Mutable Gate (88 calls)"| W_adapter
    W_eval -.->|"Value/Pod & Anchors (41 refs)"| L4_runtime
    W_adapter -->|"Mutable RuntimeContext Gate (33 refs)"| L4_runtime
    W_adapter -.->|"Host Pager & Equilibrium Bridge"| W_host
    W_host -.->|"Core Pod & Container View"| L4_runtime
    W_adapter -.->|"Value/Pod (27 refs)"| L0_liminal
    W_adapter -.->|"Value/Trait (9 refs)"| L1_foundation
    W_adapter -.->|"Value/Trait (26 refs)"| L2_stigmergy
    W_adapter -.->|"Value/Pod (12 refs)"| L3_spine
    L0_liminal -->|21 refs| L1_foundation
    L0_liminal -->|26 refs| L2_stigmergy
    L1_foundation -->|63 refs| L2_stigmergy
    L0_liminal -->|8 refs| L3_spine
    L1_foundation -->|5 refs| L3_spine
    L0_liminal -->|1 ref| L3_ego
    L1_foundation -->|1 ref| L3_ego
    L0_liminal -->|1 ref| L3_envelope
    L1_foundation -->|1 ref| L3_envelope
    L2_stigmergy -->|1 ref| L3_envelope
    L0_liminal -->|42 refs| L4_runtime
    L1_foundation -->|49 refs| L4_runtime
    L2_stigmergy -->|55 refs| L4_runtime
    L3_spine -->|1 ref| L4_runtime
    L3_drivers_hub -->|18 refs| L4_runtime
    L2_stigmergy ~~~ L3_drivers_hub
    L3_spine ~~~ L4_runtime
    L3_ego ~~~ L4_runtime
    L3_envelope ~~~ L4_runtime
```

### 2.3 Abstraction ↔ Concretion Map (`cargo xtask --liminal-map`)

```mermaid
flowchart LR
    subgraph ABS["Abstract Realm (Low-Cost Ground State)"]
        ABS_FND["Lv.1 foundation/ Pure Compute<br/>23 files / 16,059 prod LOC"]
        ABS_IFR["Indivisible(Grounded) I-Frame<br/>PhaseAnchorRecord (113 refs)"]
        ABS_BYP["Lacuna::Unobserved & SelfRef Bypass<br/>40 refs"]
    end
    subgraph LIM["liminal Boundary Gates (Lv.0 Axiom + Lv.4 Runtime)"]
        LIM_AX["Lv.0 liminal/axiom<br/>seal / rescope / BitCut<br/>3 files / 201 refs"]
        LIM_RT["Lv.4 Runtime Gates<br/>LmnkContainerView + SystemSpineState<br/>111 refs"]
    end
    subgraph CON["Concrete Realm (High-Cost Excited State)"]
        CON_ACT["Scoped + Indivisible(Active)<br/>RoPE / Rank-1 (84 refs)"]
        CON_EGO["EgoSymmetryConfig<br/>+ DistortionTension (67 refs)"]
        CON_EXT["Lacuna::Exterior<br/>Isolated Sandbox Lanes (65 refs)"]
    end
    ABS_FND -.->|"Pure Kernel Supply (Zero-Scoped)"| CON_ACT
    ABS_IFR <-->|"seal / ground I-Frame"| LIM_AX
    ABS_BYP <-->|"4p(1-p) Aperture & Spine Bypass"| LIM_RT
    LIM_AX -->|"rescope_from_delta / Activate"| CON_ACT
    LIM_RT <-->|"Host Pin Floor & Tension Damping"| CON_EGO
    LIM_AX <-->|"cut_by_lacuna / settle_sandbox_lane"| CON_EXT
```

#### Static `liminal` Abstraction ↔ Concretion Correspondence Table

| Abstract Realm (Ground State) | `liminal` Boundary Gate / Op | Concrete Realm (Excited State) | Live `src/core/src` Counts | `CoreTelemetryBank` Counter |
| :--- | :--- | :--- | ---: | :--- |
| Lv.1 `foundation/` non-`Scoped` pure compute | Direct pure kernel call (no `liminal/axiom` import) | Lv.2+ `Indivisible(Active)` RoPE / Rank-1 engines | 23 files / 16,059 LOC -> 84 active refs | `stigmergy.decision_counts[0..7]` |
| `Indivisible(Grounded)` I-Frame `PhaseAnchorRecord` | `seal` / `rescope_from_boundary` / `CORE_TOPOLOGY` | `EgoSymmetryConfig` + `DistortionTension` | 113 grounded refs <-> 67 ego/tension refs | `ego.intervention_count`, `immediate_tension_damps`, `slow_tension_excites` |
| `Lacuna::SelfRef` stationary bypass | `SystemSpineState` + `pinned_compute_mask` | `DistortionTension` damped/excited steering | 40 bypass refs <-> 111 spine/container refs | `whole_token_bypass_events`, `liminal.stationary_shortcut_hits`, `immediate_tension_damps`, `slow_tension_excites` |
| `Lacuna::Unobserved` zero-aperture | `cut_by_lacuna` / `LacunaPartition8` | `Lacuna::Exterior` sandbox (`slot_sandbox_mask`) | 201 axiom gate refs <-> 65 sandbox refs | `unobserved_aperture_zeros`, `exterior_sandbox_stages`, `liminal.slide_in_count`, `liminal.slide_out_count` |

---

## 3. Related Specifications

- [C-ABI Specification (`0x0000_0600`)](./c_abi_spec.md)
- [Container & Package Specification (`.lmnkc` / `.lmnkp`)](./container_spec.md)
- [Declarative DSL Specification (`.lmnk`)](./dsl_spec.md)
- [Benchmarks & Evaluation Results](../benchmark/benchmarks.md)
- [Getting Started](../dev/getting_started.md) & [Testing & Verification](../dev/testing.md)
