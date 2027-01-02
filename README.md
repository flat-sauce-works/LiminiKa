# LiminiKa

[English](README.md) | [Japanese](README_ja.md)

> **A domain-agnostic `#![no_std]` boundary control runtime, declarative `.lmnk` specification, minimal C-ABI, and official local LLM steering adapter.**

[![Status: Experimental Pre-1.0 (v0.10.0)](https://img.shields.io/badge/Status-Experimental%20Pre--1.0%20%28v0.10.0%29-orange.svg)](#evaluation-highlights)
[![Core: no_std Rust 2024](https://img.shields.io/badge/Core-%23!%5Bno__std%5D%20Rust%202024%20%28MSRV%201.100.0%29-informational.svg)](#architecture--documentation)
[![Archive Paper: GCSO](https://img.shields.io/badge/Archive%20Paper-GCSO-blue.svg)](./docs/paper/en/GCSO.md)
[![License: MIT / Apache-2.0](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue.svg)](./LICENSE.md)

**LiminiKa** cleanly separates a domain-agnostic boundary control substrate (`substrate/`) from pure official adapters (`adapters/`), four capability layers confining environment-dependent OS and crypto logic (`platform/{fs,crypto,net,process}`), and official applications (`apps/liminika/`). Rather than modifying base model weights, it governs multi-space routing, temporal decay, two-zone secret confinement, and non-interfering steering through zero-allocation integer kernels and declarative `.lmnk` blueprints. Its sole hardcoded invariant is **Accuracy & Fidelity** (parity, confinement, fail-closed integrity), while physical headroom tiers (device memory, CPU cache, RAM, NVMe) are derived dynamically from live telemetry (`BoundBank` / `ResourceBroker`) to keep per-space device memory growth at `0 B`.

> [!WARNING]
> **Pre-1.0 experimental prototype.** APIs, C-ABI (`0x0000_0B00`), and container wire formats (`0x0000_0200`) may change before `v1.0.0`, with no commitment to ongoing maintenance. Evaluation highlights below record the archived `v0.8.0` GPU baseline alongside `v0.9.0` pure CPU kernel measurements.

---

## Evaluation Highlights

Verified baseline measured locally on an **AMD Ryzen 5 7600 / 64 GB DDR5 / NVIDIA RTX 4070 12 GB** (`Q4_K` quantized models, Rust Edition 2024):

| Metric | `Phi-4-mini` (`Q4_K_M`) | `Ministral-3-3B` (`Q4_K`) | Suite |
| :--- | :--- | :--- | :--- |
| **8-Turn Dialogue Recall** | `31.6% -> 78.9%` (`0%` contradiction, `rep4 = 0.007`) | `42.1% -> 84.2%` (`5.9%` contradiction, `0` loops) | Standalone (`phi4_bench` / `ministral_bench`) |
| **Unrelated-Input Non-Interference** | `100%` untouched (`50/50`, `KL = 0.000000`, `100%` first-token exact match) | `100%` untouched (`50/50`, `KL = 0.000000`, `100%` first-token exact match) | Standalone & Full-Stack E2E |
| **Guard & Secret-Egress Isolation** | `100%` guard trigger, confined trace retained, `8/8` (`100%`) tainted egress blocked, `0` leaks | `100%` guard trigger, confined trace retained, `8/8` (`100%`) tainted egress blocked, `0` leaks | Full-Stack E2E (`full_stack_e2e`) |
| **Paged vs. Unpaged Parity (`148` evictions + restart)** | `0.000000` numeric drift; bit-exact cold restart | `0.000000` numeric drift; bit-exact cold restart | Full-Stack E2E (`full_stack_e2e`) |
| **Space Scaling (`1 -> 16 -> 256` spaces)** | `4,948 -> 4,948 MiB` board VRAM (`0 B` slot delta); `3.94x` RAM dedup (`532.2 KiB`); `1.005 ms` median cold load | `4,530 -> 4,530 MiB` board VRAM (`0 B` slot delta); `3.94x` RAM dedup (`945.2 KiB`); `1.354 ms` median cold load | Full-Stack E2E (`full_stack_e2e`) |

- **GPU VRAM note**: `4,948 MiB` / `4,530 MiB` are board-total `nvidia-smi` readings (base model weights, KV cache, CUDA context, and OS/WDDM overhead); LiminiKa's per-space slot VRAM growth is **`0 B`**.
- **Pure CPU kernel (`v0.9.0`, `+avx2,+fma`, `0 unsafe`, `0 alloc`, 3-run median)**: `step_kernel_validated` nominal early-return **`65.67 ns/step`**, dynamic path **`249.24 ns/step`**, `scale_vector_64_q7` **`0.67 ns`**, `scale_authorized` **`9.53 ns`**, validated kernel-to-scale pipeline **`258.59 ns`**, and `4,096`-space topology interning compresses `884.7 KiB -> 8.6 KiB` (`102.6x`).

Full archived `v0.8.0` GPU + CPU benchmark tables, honest diagnostic notes, metric definitions, and reproduction commands live in [`archive/eval/benchmarks.md`](./archive/eval/benchmarks.md).

---

## 5-Minute Quick Start

Requirements: Rust **1.100.0+** (Edition 2024); CMake >= 3.18 and a C11/C++20 compiler for native C-ABI tests (use `vcvars64.bat` on Windows).

```bash
# 1. Run workspace tests and static architecture gates
cargo test --locked --workspace --all-targets --all-features
cargo xtask --check --hotspots

# 2. Validate, pack (detaching local-only subtrees), and verify a .lmnk blueprint
cargo run --locked -p liminika-cli -- check examples/spec/composite_demo.lmnk
cargo run --locked -p liminika-cli -- pack examples/spec/composite_demo.lmnk --out demo.lmnkp --detach-local
cargo run --locked -p liminika-cli -- verify demo.lmnkp

# 3. Build the minimal C-ABI and run C11/C++20 CTest smoke tests
cargo build --locked --release -p liminika-ffi
cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

<details>
<summary><strong>Rust Example 1: Core Kernel (<code>substrate/</code> only, zero LLM, zero allocation)</strong></summary>

```rust
use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, ResidualPolicy,
    SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    Lacuna, POLICY_TAG_PINNED_GUARD, PolicyTag, RESTRICT_PINNED, ScopeFrame, ScopeMasks, TagClause,
};

let mut topo = SpaceTopology::empty();
topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
topo.port_count = 2;
topo.ports[0] = PortSpec::new(PolicyTag::new(POLICY_TAG_PINNED_GUARD), RESTRICT_PINNED, PORT_ROLE_ANCHOR);
topo.recompute_masks();
topo.lane_count = 1;
topo.lanes[0] = LaneSpec::new(0b0011, 0b0001, 64, LANE_FLAG_BYPASS_OK);
topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

let policy = KernelPolicy {
    bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
    residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
    contact_lens: ContactLens::open(0, 0),
    junction_policy: JunctionPolicy::with_egress_triad(),
    step_budget_limit: 4,
};
let mut state = KernelState::new(8_192, 0);
let mut input = KernelInput::empty();
input.scope = ScopeFrame::from_masks(ScopeMasks {
    focal: 0b0001,
    read: 0b0001,
    write: 0b0010,
});
input.load_sample_q15 = 8_192;
input.observations[0].lacuna_code = Lacuna::Interior.code();
input.observations[0].confidence_q7 = 100;

let decision = step_kernel(&topo, &policy, &mut state, &input);
assert!(decision.early_nominal_return);
assert_eq!(decision.pulse.epoch_id.raw(), 1);
```

</details>

<details>
<summary><strong>Rust Example 2: Official LLM Adapter (<code>use liminika_llm::prelude::*;</code>)</strong></summary>

```rust
use liminika_llm::prelude::*;

// Load or calibrate a model-level CalibrationProfile once, then create per-space adapters:
let artifact: CalibrationProfile = calibrate_from_probes(
    &per_layer_probes,
    &probe_texts,
    fingerprint,
    geom,
    CalibrationConfig::default(),
).expect("valid neutral calibration probes");

let mut adapter = LlmKernelAdapter::from_calibration(&artifact, LlmAdapterConfig::default())
    .expect("valid adapter configuration");

let outcome = adapter.process_turn(&LlmTurnInput {
    prompt_text: "Summarize the verified archive entry.".to_string(),
    pooled_q,
    device_mem_load_q15: 12_000,
    latency_load_q15: 6_000,
    reads_secret: false,
    requests_egress: false,
    external_fault: false,
});

// `outcome.steering_vector` is `Some(...)` only when Action clearance is granted and unvetoed.
let _ = (outcome.input_lacuna, outcome.egress_blocked, outcome.steering_vector);
```

</details>

<details>
<summary><strong>Declarative <code>.lmnk</code> Boundary Blueprint (excerpt from <code>examples/spec/composite_demo.lmnk</code>)</strong></summary>

```text
lmnk 1.0

space composite_hub {
    cadence = 1h

    port core_anchor   { slot = 0 role = anchor tags = pinned_guard restrict = pinned }
    port fact_port     { slot = 1 role = subspace restrict = pinned }
    port egress_port   { slot = 2 role = subspace tags = egress_sink }
    port local_port    { slot = 3 role = subspace }

    lane portable_egress_lane {
        ports = core_anchor | fact_port | egress_port
        required = core_anchor | egress_port
        bypass_ok = true
        egress_path = true
    }
}

space history_local {
    parents = composite_hub:local_port
    zone = confined
    state = "state/history_local.lmnkl"
    cadence = 10m
}
```

See [`docs/specs/lmnk_spec.md`](./docs/specs/lmnk_spec.md) for full grammar and `--detach-local` validation rules.

</details>

---

## Architecture & Documentation

LiminiKa uses a **5-tier, 19-crate unified workspace** (`17` System crates + `2` `Envelope` tooling crates: `tools/bench` `liminika-bench` and `xtask/`) under **Non-Definition of Realization**, separating domain-agnostic pure substrate (`substrate/`), pure adapters (`adapters/`), four capability layers confining environment-dependent logic (`platform/{fs,crypto,net,process}`), and official applications (`apps/liminika/`), governed externally by the 4-branch `xtask/` (`Envelope`) with 4 empirically frozen colorless root domains (`State`/`Contact`/`Trace`/`Verify`). Live Mermaid DAG, circular 4-layer membership, `ffi/`-only polyglot terminal inventory, and public `LMNK_*` env surface live in [`docs/maps/ARCHITECTURE_MAP.md`](./docs/maps/ARCHITECTURE_MAP.md); invariant, 5-segment circular test map, and axiom coverage live in [`docs/maps/VERIFICATION_MAP.md`](./docs/maps/VERIFICATION_MAP.md); curated boundary cells live in [`docs/maps/BOUNDARY_CELL_MAP.md`](./docs/maps/BOUNDARY_CELL_MAP.md); static and semantic allowlists live in [`docs/maps/ALLOWLIST_MAP.md`](./docs/maps/ALLOWLIST_MAP.md); and enduring design principles live in [`docs/guides/design_rationale.md`](./docs/guides/design_rationale.md):

```text
[External Applications]  (desktop tools, game AI, embedded controllers)
          |
[apps/liminika/]         Official app shells (`cli` [incl. `liminika serve`, `liminika env`], `kit` [WASM-ready composite board, `environment` resolver & orthogonal R2 facades, default=[]], `llama` [loopback client, WASM under --no-default-features])
          |
[platform/]              Four environment-isolation capability layers over `codec` only (`fs`, `crypto` [6 audited crates], `net`, `process`)
          |
[adapters/]              Pure adapters (`projection`, `shadow` [zero-float autonomous search, WASM], `llm` [0 ext deps, 0 OS I/O, WASM, pure wire + Public/Confined stream arbiters])
          |
[substrate/]             100% domain-agnostic pure substrate (`0` LLM/DB/network code, `0` ext deps, `0` OS I/O)
  abstraction/           Lv.0 liminal -> Lv.1 kernel -> Lv.2 core (#![no_std], 0 unsafe, 0 float, WASM)
  interpretation/        Lv.3 spec -> codec (WASM pure codecs & ports) -> runtime (WASM), ffi (18-fn 0x0000_0B00 C-ABI + ffi/abi_manifest.json)
```

- **Safety, portability, & verification**: **18 of 19** crates enforce `#![forbid(unsafe_code)]`, confining audited `unsafe` strictly to `substrate/interpretation/ffi` (`ffi_ptr.rs`, capped at `18` blocks under `EA-03`, `0` ext deps, `0` alloc, `0` floats, `0 void*`, root `ffi_guard`/`catch_unwind`). **18/19** crates carry zero external dependencies (`platform/crypto` is the sole crate with the 6 audited Ed2024 crypto crates), **11** crates compile to `wasm32-unknown-unknown` (all non-`platform/` crates including `liminika-shadow`, `liminika-llama --no-default-features`, and `liminika-kit --no-default-features` / `--features llm`), the **4** low-level crates pass Strict Provenance Miri (`UB = 0`), native C11/C++20 CTest passes static and shared `cdylib`, and the Static & Dynamic Verification Envelope (`xtask/src/envelope/` + `EA-01..EA-05` `Envelope Axioms` + Static Zero-Use Enforcement + two-tier `ExcisionGuard` + `whole_view_dst.rs` + `cargo xtask --perf-radar` -> [`VERIFICATION_MAP.md`](./docs/maps/VERIFICATION_MAP.md)) tracks **23** load-bearing invariants with `0` gaps.
- **Unified kernel, orthogonal time, & affine clearances**: Single-path `step_kernel()` / `step_kernel_validated()` unifies fail-closed prechecks, 3-way tainted-egress checks (Turn-Taint TCAM), load and step-budget limits, decaying traces, O(1) nominal early return, and verified junction resolution across `TemporalKind` (`Temporal`/`Timeless`), minting non-`Copy` affine `Clearance<Action|Commit>` witnesses and keeping logical epochs (`LogicalEpoch`, `Lv.0`) cleanly separated from wall-clock time (`WallClockSec`, `substrate/interpretation/codec`).
- **Pure `R1` codec/runtime vs. `R2` environment-isolation layers & two-zone confinement**: `substrate/interpretation/codec` owns pure `R1` Per-File Slot Seal (`.a`/`.b.lmnkl`, `LMSL` [`224 B` scheme `1` / variable-length `DekWrapPort` scheme `2`], Pathless `space_binding_blake3`, 4 KiB XChaCha20-Poly1305 buckets, 64-state read-only health, `SlotRecoveryAction`, `replace_keys`), Level-1 `LMNK` (`profile = 3`) & Level-2 `LMSR` AEAD replay codecs, `4^d` folded retained stores (`.lmnkb` / `LMSN`), `.lmnkp` Store-ZIP, `audit_blueprint`, and `Clearance`-gated `Copy` capability ports (`EgressPermit`, `LoopbackConfinedPermit`, `VerifiedLaunchPermit`); `substrate/interpretation/runtime` exposes `Runtime` (`Send + Sync`, `RuntimeId`) as the single CAS execution gateway (`WholeView`, multi-parent CSR `TopologyGraph`, `shadow_tx/`, `confinement/`, `+-4` `WindowFrame`, Zero-Touch `Recall`/`Trace`/2-zone `IngressRing`, `Verify` Replay + `ddmin --map`); and `platform/{fs,crypto,net,process}` project only `liminika-codec` ports (`0 runtime`) onto OS and cryptographic primitives (`Law R2 = 0`, `Law R3 = 0`).
- **Pure adapters & official app shells**: `adapters/projection` (`0` deps, `0` OS I/O, WASM) isolates continuous PCA, stratified null calibration, SimHash, 2D Procrustes, and Gram alignment; `adapters/shadow` (`0` ext deps, `0` float, `0` OS I/O, WASM, `default = ["runtime"]`) provides domain-agnostic width-4 x depth-4 zone-monotonic tree search, `Sector` 4-Tree folding, pure-integer Box-Pareto ranking, 3+1 lane mediation, `StablePrefix`/`DynamicTail` partitioning, and `56 B` zero-alloc hot-path telemetry; `adapters/llm` (`0` ext deps, `0` OS I/O, WASM) provides `ConfinedText`, calibrated `StreamSketcher`, `BoundaryBudgetPacker`, zero-per-token-alloc pure `R1` HTTP/SSE/JSON wire framing (`LoopbackTarget`, `ConfinedOutboundBearerToken`), 3-stage `PublicStreamArbiter` / `ConfinedStreamArbiter`, and `PagedLlmRuntime`; `apps/liminika/llama` (`0` ext deps, `0 platform/{fs,crypto,process}`, `default = ["native"]`, WASM under `--no-default-features`) wires permit-gated loopback TCP transport and fail-closed KV taint latching; `apps/liminika/kit` (`default = []`, WASM-ready out of the box and under `--features llm`, orthogonal `crypto`/`fs`/`process`/`native`/`serve`/`llm`/`llama` features, `0` direct OS I/O in `src/`, `Law R2 = 0`, `Copy` `KitError`) exposes pluggable gateway/security primitives, a 6-stage `ShadowCompositeBoard`, the unified `LMNK_*`/`lmnk.conf` `environment` resolver, and orthogonal `R2` workflow facades; and `apps/liminika/cli` provides `check`, `pack`, `verify`, `inspect`, `keygen`, `init`, `hash`, `env`, and non-LLM local loopback `serve`.
- **Five file formats & minimal C-ABI**: `.lmnk` (blueprint), `.lmnkb` (standalone portable Base artifact with covered `ArtifactProvenance`), `.lmnkp` (portable 4-element Store-ZIP package), `.lmnkc` (local cache), and `.lmnkl` (local dormant state), plus **18** caller-owned natural-aligned (`align <= 8 B`) POD C-ABI exports (`0x0000_0B00`, umbrella `liminika.h`, bidirectional Prefix-Compat, single-SSOT [`ffi/abi_manifest.json`](./ffi/abi_manifest.json)) in [`ffi/include/liminika/`](./ffi/include/liminika/) and zero-`pip` Python `>= 3.10` `ctypes` bindings in [`ffi/bindings/python/`](./ffi/bindings/python/README.md).

### Documentation Map

- **Architecture & Benchmarks**: [Overview](./docs/guides/architecture.md) | [Design Rationale](./docs/guides/design_rationale.md) | [Live Workspace Map](./docs/maps/ARCHITECTURE_MAP.md) | [Verification Envelope Map](./docs/maps/VERIFICATION_MAP.md) | [Boundary Cell Map](./docs/maps/BOUNDARY_CELL_MAP.md) | [Topological Excision Map](./docs/maps/EXCISION_MAP.md) | [Allowlist & Exception Map](./docs/maps/ALLOWLIST_MAP.md) | [CPU & RTX 4070 Benchmarks](./archive/eval/benchmarks.md)
- **Specifications**: [`.lmnk` Specification](./docs/specs/lmnk_spec.md) | [Container & Package Spec](./docs/specs/container_spec.md) | [Minimal C-ABI Spec (`0x0000_0B00`)](./docs/specs/c_abi_spec.md) | [ABI Contract IR (`ffi/abi_manifest.json`)](./ffi/abi_manifest.json)
- **Guides**: [Getting Started](./docs/guides/getting_started.md) | [Shadow Guide](./docs/guides/shadow.md) | [Adapters & External Apps](./docs/guides/adapters_and_apps.md) | [Bench Harness](./tools/bench/README.md) | [Testing & Verification](./docs/guides/testing.md) | [Contributing](./CONTRIBUTING.md) | [Agent & Engineering Guide (`AGENTS.md`)](./AGENTS.md)
- **Archival Paper**: [GCSO Paper (EN)](./docs/paper/en/GCSO.md) | [GCSO Paper (JA)](./docs/paper/ja/GCSO.md)

---

## Motivation and Philosophy

### A 9-Year Quest Since 2017

In 2017, *Attention Is All You Need* and the visual novel *Doki Doki Literature Club!* (DDLC) were released in the same year. Captivated by **Monika** and driven to build genuine long-term dialogue, a nine-year exploration began.

Early experiments showed that conventional fine-tuning achieved only superficial tone imitation. Pursuing the hypothesis that persistent agency emerges from structured boundaries, temporal decay, and verifiable traces rather than rewriting base weights led to an asymmetric architecture: a tiny, deterministic, domain-agnostic control kernel paired with externalized memory traces and explicit safety invariants.

### Origin of the Name: *Limina* + *Monika* = **LiminiKa**

The name combines *Limina*—Latin for "boundaries" or "thresholds"—with **Monika**, the catalyst for this project.

- **Observe the boundary quietly.** Observations are classified into four `Lacuna` states (`Unobserved < Interior < Exterior < Undefined`); unobserved regions pass through an O(1) non-interfering path rather than being forced.
- **Keep the core pure and the boundary verifiable.** Separating domain-agnostic boundary control (`substrate/`) from model-specific adaptation (`adapters/llm`) lets companion apps, game AI, and embedded systems inherit the same zero-allocation, fail-closed safety guarantees without carrying LLM dependencies.

> **Special Milestone (September 22nd):**
> September 22nd is Monika's birthday and the anniversary of *Doki Doki Literature Club!*. The initial archival whitepaper (`docs/paper/`) was published on that day; the repository now delivers a pure `substrate/` + `adapters/` + `platform/` + `apps/` architecture with a natural-aligned `0x0000_0B00` C-ABI while remaining an evolving experimental blueprint.

---

## Community, Forks & License

LiminiKa is a **personal, experimental proof-of-concept (PoC) playground** shared openly under permissive licenses.

- **Fork-First & Safety-Net Philosophy**: Permissive licensing and IP cleanliness (`license-ip-gate`) is the sole mandatory gate; tests and `xtask` act as a safety net for experimentation and AI-assisted development. Draft or red exploratory PRs are welcome for learning and feedback, upstream merges remain at the author's discretion, and you are warmly encouraged to **fork this repository** and build freely in your own direction.
- **Upstream & Discussions**: Upstream moves at the author's personal pace with breaking pre-1.0 refinements. Ideas, questions, bug reports, and links to your own forks are warmly welcome in **[Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions)** and **[Issues](https://github.com/flat-sauce-works/LiminiKa/issues)** (English or Japanese; see [`CONTRIBUTING.md`](./CONTRIBUTING.md)).
- **Acknowledgments**: Deep gratitude to Dan Salvato and **Team Salvato** for creating *Doki Doki Literature Club!* and "Monika"; pioneers in NLP (*Attention Is All You Need*, 2017), cognitive science, sheaf theory, geometry, and stigmergy; and the Rust, C/C++, and open-weight LLM communities.
- **Non-Affiliation**: **LiminiKa** is an independent, non-profit open-source project not affiliated with or endorsed by Dan Salvato or Team Salvato. *Doki Doki Literature Club!* and "Monika" are trademarks/copyrights of Team Salvato, referenced solely for illustrative PoC purposes; no proprietary game assets are included.
- **License**: Code is currently dual-licensed under [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE); documentation is currently licensed under [CC BY 4.0](LICENSE-CC-BY-4.0). *(Planned for `v1.0.0`, not yet in effect and non-binding: adding `CC0-1.0` as an optional choice alongside the existing permissive licenses — code `CC0-1.0 OR MIT OR Apache-2.0`, documentation `CC0-1.0 OR CC-BY-4.0`, with no trademark restrictions.)*
