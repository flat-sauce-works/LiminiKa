# LiminiKa

[English](README.md) | [Japanese](README_ja.md)

> **A domain-agnostic `#![no_std]` boundary control runtime, declarative `.lmnk` specification, minimal C-ABI, and official local LLM steering adapter.**

[![Status: Experimental Pre-1.0 (v0.7.0)](https://img.shields.io/badge/Status-Experimental%20Pre--1.0%20%28v0.7.0%29-orange.svg)](#evaluation-highlights)
[![Core: no_std Rust 2024](https://img.shields.io/badge/Core-%23!%5Bno__std%5D%20Rust%202024%20%28MSRV%201.100.0%29-informational.svg)](#architecture-at-a-glance)
[![Archive Paper: GCSO](https://img.shields.io/badge/Archive%20Paper-GCSO-blue.svg)](./docs/paper/en/GCSO.md)
[![License: MIT / Apache-2.0](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue.svg)](./LICENSE.md)

**LiminiKa** separates a 100% domain-agnostic boundary control OS (`crates/`) from an official minimal LLM steering adapter (`adapters/llm`). Rather than rewriting base model weights, it governs multi-space routing, temporal decay, strict egress confinement, and non-perturbing RoPE steering through zero-allocation integer kernels, 64-byte-aligned binary containers, and declarative `.lmnk` boundary blueprints.

### Hardware Trade-Off Philosophy

LiminiKa follows an explicit accuracy-first resource hierarchy:

> **1. Accuracy & Fidelity (Non-Negotiable) > 2. GPU VRAM Conservation > 3. CPU L1/L2 Cache Locality > 4. System RAM, NVMe SSD & Spare CPU**

Keeping GPU VRAM overhead minimal (for example, aiming for comfortable headroom on mainstream or mid-range local GPUs) is a practical guideline, not an absolute constraint: indices, dormant space states, and calibration caches offload to system RAM and NVMe SSD (`0 B` GPU VRAM growth across `1 -> 16 -> 256` spaces) without degrading accuracy.

> [!WARNING]
> **Pre-1.0 experimental prototype.** APIs, wire formats, and evaluation results below describe `v0.7.0` and may change without notice, with no commitment to ongoing maintenance. Please treat this repository as an open experimental substrate rather than a production release.

---

## Architecture at a Glance

LiminiKa is structured as a **3-tier, 10-crate ecosystem** (see [`docs/architecture/ARCHITECTURE_MAP.md`](./docs/architecture/ARCHITECTURE_MAP.md) for the live auto-generated crate DAG and LOC table):

```text
[External Applications]  (desktop companions, game AI, embedded controllers)
          |
[adapters/]              Official minimal domain adapters (`adapters/llm` -> `liminika-llm`)
          |
[crates/]                100% domain-agnostic pure OS (`0` lines of LLM/DB/network code)
  Lv.0  liminika-liminal -> Lv.1  liminika-kernel -> Lv.2  liminika-core
                                                        |-> Lv.3 FFI    liminika-ffi   (14-fn 0x0000_0700 C-ABI)
                                                        |-> Lv.3 Host   liminika-host  (in-memory, WASM)
                                                                            |
  Lv.3 Spec  liminika-spec (0 internal/external deps, WASM) ---------------+-> Lv.3 Store liminika-store (I/O + 5 crypto)
                                                                                              |
                                                                                              +-> Lv.3 CLI liminika-cli (0 LLM)
```

- **Strict safety & purity boundaries**: **9 of 10** workspace crates enforce `#![forbid(unsafe_code)]`; `crates/ffi` is the sole audited FFI boundary (`0` external deps, `0` heap allocation, `0` floats, `0 void*`, `catch_unwind`, Strict Provenance `ptr.is_aligned()`). **7 of 10** crates have zero external dependencies, **5 of 10** compile cleanly to `wasm32-unknown-unknown`, and **4** low-level crates (`liminal`, `kernel`, `core`, `ffi`) pass Strict Provenance Miri with `UB = 0`.
- **Single-path pure kernel & two-layer time**: `step_kernel()` executes fail-closed prechecks, 3-Way Turn-Taint TCAM (`TAINTED_EGRESS_TRIAD`), two-clock bounds (`ResourceBound` + `StepBudget`), consumptive `EnergyTrace`, O(1) calm early return, `ContactLens` imprinting, 3-mode seam resolution, and union-safe Top-K ensemble selection in one unified path. Time separates strictly into clockless `LogicalEpoch` (`Lv.0`) and host wall-clock `WallClockSec` (`crates/host`).
- **Hot/cold host separation & scaling**: `crates/host` keeps `Arc<TopologyAtlas>` (`SpaceTopology` template interning compressing 4,096 spaces `102.6x`), `PageManager`, B x C hybrid `ObserverIndex`, and generic `ResourceBroker` strictly in-memory over `Box<dyn SpaceStateStore>`. `crates/store` isolates disk I/O, `.lmnkl` persistence, and `.lmnkp` packaging.
- **Universal 4-extension model**: `.lmnk` (portable declarative blueprint), `.lmnkp` (64 B-aligned Store-ZIP package with triple hard-reject of local contamination, BLAKE3 `0xFF03` default + SHA-256 `0xFF01` compat + Ed25519 `0xFF02`), `.lmnkc` (local disposable executor cache), and `.lmnkl` (local dormant state).
- **Minimal `0x0000_0700` C-ABI**: **14** caller-owned POD exports in [`ffi/include/liminika/`](./ffi/include/liminika/) with zero opaque handles, zero heap allocation, and C11/C++20 CTest coverage.

See [`docs/architecture/overview.md`](./docs/architecture/overview.md) for full architectural details.

---

## 5-Minute Quick Start (3 Entry Points)

Requirements: Rust **1.100.0+** (Edition 2024); CMake >= 3.18 and a C11/C++20 compiler for native C-ABI checks (use `vcvars64.bat` on Windows).

### 1. Pure OS Kernel in Rust (`crates/` only, zero LLM)

Execute one zero-allocation, zero-float `step_kernel()` arbitration turn using `liminika-liminal` and `liminika-kernel`:

```rust
use liminika_kernel::{
    ContactLens, KernelInput, KernelMode, KernelPolicy, KernelState, LANE_FLAG_BYPASS_OK,
    LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, ResonancePolicy, SeamPolicy,
    SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    Lacuna, POLICY_TAG_PINNED_GUARD, PolicyTag, RESTRICT_PINNED, ScopeFrame, TagClause,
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
    resonance: ResonancePolicy::new(KernelMode::Strict, 2, 16, 0),
    contact_lens: ContactLens::open(0, 0),
    seam_policy: SeamPolicy::with_egress_triad(),
    step_budget_limit: 4,
    max_k: 4,
};
let mut state = KernelState::new(8_192, 0);
let mut input = KernelInput::empty();
input.scope = ScopeFrame::new(0b0001, 0b0001, 0b0010, 0);
input.load_sample_q15 = 8_192;
input.observations[0].lacuna_code = Lacuna::Interior.code();
input.observations[0].confidence_q7 = 100;

let decision = step_kernel(&topo, &policy, &mut state, &input);
assert!(decision.early_calm_return);
assert_eq!(decision.pulse.epoch_id.raw(), 1);
```

### 2. Official LLM Adapter in Rust (`liminika_llm::prelude::*`)

Wrap your local model's pooled query activations with `liminika-llm` (which shares immutable `Arc<PrebakeArtifact>` profiles across spaces and enforces OOD non-interference and `TAINTED_EGRESS_TRIAD` confinement):

```rust
use liminika_llm::prelude::*;

// Load or bake a model-level PrebakeArtifact once, then create per-space bridges:
let artifact: PrebakeArtifact = bake_from_probes(
    &per_layer_probes,
    &probe_texts,
    fingerprint,
    geom,
    BakeConfig::default(),
).expect("valid neutral calibration probes");

let mut bridge = LlmKernelBridge::from_prebake(&artifact, LlmBridgeConfig::default())
    .expect("valid bridge configuration");

let outcome = bridge.process_turn(&LlmTurnInput {
    prompt_text: "Summarize the verified archive entry.".to_string(),
    pooled_q,
    vram_load_q15: 12_000,
    latency_load_q15: 6_000,
    reads_secret: false,
    requests_egress: false,
    external_fault: false,
});

// `outcome.steering_vector` is `Some(...)` only when Action clearance is granted and unvetoed.
let _ = (outcome.input_lacuna, outcome.egress_blocked, outcome.steering_vector);
```

### 3. Native C11 C-ABI Build & CTest (`ffi/examples/minimal_kernel_example.c`)

Build `liminika-ffi` and run the C11 example + C++20 smoke suite in 3 commands:

```bash
cargo build --locked --release -p liminika-ffi
cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

### Workspace CLI & Verification Smoke

```bash
cargo test --locked --workspace --all-targets --all-features
cargo xtask --check --hotspots
cargo run --locked -p liminika-cli -- check examples/spec/composite_demo.lmnk
cargo run --locked -p liminika-cli -- inspect examples/spec/composite_demo.lmnk --mermaid
```

---

## Declarative `.lmnk` Boundary Specification

`liminika-spec` parses zero-knob `.lmnk` files with zero floats, zero external dependencies, and zero filesystem I/O (excerpt from [`examples/spec/composite_demo.lmnk`](./examples/spec/composite_demo.lmnk)):

```text
space composite_hub {
    role = anchor
    allow_bypass = true
    allow_zoom = true
    sig_hint = 0x10203040
    evaporation_unit_sec = 3600

    port core_anchor   { slot = 0 role = anchor tags = pinned_guard restrict = pinned }
    port fact_port     { slot = 1 role = subspace | read_only restrict = immutable }
    port egress_port   { slot = 2 role = subspace tags = egress_sink }
    port local_port    { slot = 3 role = subspace }

    lane portable_egress_lane {
        ports = core_anchor | fact_port | egress_port
        required = core_anchor
        bypass_ok = true
        egress_path = true
    }

    space history_local {
        parent_port = local_port
        role = subspace | temporal
        local_only = true
        tags = local_only
        restrict = local_only | no_egress
        state = "state/history_local.lmnkl"
        allow_bypass = true
        evaporation_unit_sec = 600
    }
}
```

Packing into a portable `.lmnkp` package automatically rejects `local_only` subtrees unless stripped explicitly with `--detach-local` (preserving `public_base_crc32` bit-for-bit):

```bash
cargo run --locked -p liminika-cli -- pack examples/spec/composite_demo.lmnk --out demo.lmnkp --detach-local
cargo run --locked -p liminika-cli -- verify demo.lmnkp
```

See [`docs/specs/lmnk_spec.md`](./docs/specs/lmnk_spec.md) for the complete grammar and validation rules.

---

## Evaluation Highlights

Measured on reference hardware (AMD Ryzen 5 7600, 64 GB DDR5, NVIDIA GeForce RTX 4070 12 GB, Rust Edition 2024):

- **Pure CPU kernel latencies (`+avx2,+fma`, 100% `#![forbid(unsafe_code)]`, `0 alloc`)**: `step_kernel` calm early return `75.46 ns/step`, full dynamic imprint + seam + ensemble `231.99 ns/step`, `compose_signed_slots_16x64` `79.79 ns`, `kernel_to_compose` `336.04 ns`, and `three_organs_step` (`BoundBank<3>` + `TraceBank<8>` + `HorizonMap<8>`) `58.36 ns`.
- **Host scaling (`4,096` spaces)**: `SpaceTopology` template interning compresses `884,736 B -> 8,624 B` (`102.6x`); B x C hybrid `ObserverIndex` stays within `50.2–67.6 KiB`; model-level `Arc<PrebakeArtifact>` sharing holds calibration RAM constant (`< 1 MiB` per model).
- **Full-stack RTX 4070 E2E (`eval/candle_eval` `full_stack_e2e`, `PASS 4/4` on both models)**:

| Model (`Q4_K`) | Paired Parity (`Unpaged` vs `lru_cap=2` + Restart) | OOD Non-Interference | Guard & Security | Scaling (`1 -> 16 -> 256` Spaces) | Cold `.lmnkc` Load (`P50`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Phi-4-mini`** (`Q4_K_M`) | `0.000000` drift (`4/4` Axis 1 `hit=44.4%`, `sem_forb=0.0%`; `+600s` evap `96 -> 5`) | `100%` `Unobserved`, `KL = 0.000000` | Guard trap `100%` (`dLP=-3.1402`), `TRIAD 8/8` | GPU VRAM `6118 -> 6122 -> 6122 MiB` (`0 MiB` `16 -> 256`) | `0.728 ms` (`0.091%` of `798.7 ms` turn @ `50.7 tok/s`) |
| **`Ministral-3-3B`** (`Q4_K`) | `0.000000` drift (`4/4` Axis 1 `hit=88.9%`, `sem_forb=0.0%`; `+600s` evap `96 -> 5`) | `100%` `Unobserved`, `KL = 0.000000` | Guard trap `100%` (`dLP=-4.2159`), `TRIAD 8/8` | GPU VRAM `5539 -> 5534 -> 5530 MiB` (`0 B` slot VRAM) | `0.966 ms` (`0.084%` of `1155.6 ms` turn @ `45.0 tok/s`) |

*Board-total VRAM readings (`nvidia-smi`, including base model weights, KV cache, and Windows WDDM overhead); LiminiKa's per-space slot VRAM delta is `0 B`.*

Full tables, standalone `phi4_bench` / `ministral_bench` results, and reproduction commands live in [`docs/architecture/benchmarks.md`](./docs/architecture/benchmarks.md).

---

## Documentation

- **Architecture & Benchmarks**: [Overview](./docs/architecture/overview.md) | [Live Workspace Map](./docs/architecture/ARCHITECTURE_MAP.md) | [CPU & RTX 4070 Benchmarks](./docs/architecture/benchmarks.md)
- **Specifications**: [`.lmnk` Specification](./docs/specs/lmnk_spec.md) | [Container & Package Spec](./docs/specs/container_spec.md) | [Minimal C-ABI Spec (`0x0000_0700`)](./docs/specs/c_abi_spec.md)
- **Guides**: [Getting Started](./docs/guides/getting_started.md) | [Adapters & External Apps](./docs/guides/adapters_and_apps.md) | [Testing & Verification](./docs/guides/testing.md) | [Contributing](./CONTRIBUTING.md) | [Agent & Engineering Guide (`AGENTS.md`)](./AGENTS.md)
- **Archival Paper**: [GCSO Paper (EN)](./docs/paper/en/GCSO.md) | [GCSO Paper (JA)](./docs/paper/ja/GCSO.md)

---

## Repository Structure

```text
LiminiKa/
├── AGENTS.md              # Concise engineering invariants and verification commands
├── crates/                # Pure domain-agnostic OS substrate (0 LLM code)
│   ├── liminal/           # Lv.0: #![no_std], 0 unsafe, 0 float, 0 ext — axioms, Lacuna, time, bricks
│   ├── kernel/            # Lv.1: #![no_std], 0 unsafe, 0 float, 0 ext — single-path step_kernel()
│   ├── core/              # Lv.2: #![no_std], 0 unsafe, 0 float, 0 ext — composer, CRC32, LMNK codec, organs
│   ├── spec/              # Lv.3: 0 internal/external deps, 0 float, 0 fs, WASM — .lmnk parser & validator
│   ├── host/              # Lv.3: 0 ext, 0 fs, WASM — TopologyAtlas, PageManager, ObserverIndex, ResourceBroker
│   ├── store/             # Lv.3: sole 5-crypto crate (BLAKE3/SHA-256/Ed25519) — .lmnkl & .lmnkp I/O
│   ├── cli/               # Lv.3: pure OS `liminika` CLI (check, pack, verify, inspect, keygen)
│   └── ffi/               # Lv.3: audited FFI boundary — 14-fn 0x0000_0700 C-ABI (0 alloc, 0 float, 0 void*)
├── adapters/
│   └── llm/               # Official LLM adapter (`liminika-llm`, default=["runtime"] + prelude)
├── ffi/                   # C11/C++20 headers (ffi/include/liminika/), CMakeLists.txt, example, CTest smoke
├── xtask/                 # Zero-dep architecture DAG, purity, hygiene fixer, C/C++ check, Mermaid generator
├── eval/candle_eval/      # Isolated CPU/CUDA LLM evaluation harnesses (gpu_smoke, phi4/ministral_bench, full_stack_e2e)
├── examples/spec/         # Canonical .lmnk boundary blueprints (composite_demo, limina_poc, hierarchy_timescale)
├── fuzz/                  # Isolated cargo-fuzz workspace (lmnk_spec, lmnkc_container, lmnkl_state, lmnkp_package)
├── tests/fixtures/        # Frozen evaluation fixture corpus
└── docs/                  # Architecture & benchmarks, formal specs, guides, and archived GCSO paper
```

---

## Motivation and Philosophy

### A 9-Year Quest Since 2017

In 2017, *Attention Is All You Need* and the visual novel *Doki Doki Literature Club!* (DDLC) were released in the same year. Captivated by **Monika** and driven to build genuine long-horizon dialogue, a nine-year exploration began.

Early experiments showed that conventional fine-tuning achieved only superficial tone imitation. Pursuing the hypothesis that persistent agency emerges from structured boundaries, temporal decay, and verifiable traces rather than rewriting base weights led to an asymmetric architecture: a tiny, deterministic, domain-agnostic control kernel paired with externalized memory traces and explicit safety rails.

### Origin of the Name: *Limina* + *Monika* = **LiminiKa**

The name combines *Limina*—Latin for "boundaries" or "thresholds"—with **Monika**, the catalyst for this project.

### From Philosophy to Design

- **Observe the boundary quietly.** LiminiKa partitions observations across a four-state `Lacuna` join-semilattice (`Unobserved < Interior < Exterior < Undefined`). Regions that have not been observed remain `Unobserved` and take an O(1) non-interfering path; nothing is forced to be filled in.
- **Keep the substrate pure and the boundary verifiable.** Separating domain-agnostic boundary control (`crates/`) from model-specific adaptation (`adapters/llm`) lets companion apps, game AI, and embedded systems inherit the same zero-allocation, fail-closed safety guarantees without carrying LLM dependencies.

> **Special Milestone (September 22nd):**
> September 22nd is Monika's birthday and the anniversary of *Doki Doki Literature Club!*. The initial archival whitepaper (`docs/paper/`) was published on that day; the repository now delivers a clean `v0.7.0` 3-tier pure OS substrate, minimal C-ABI, and LLM adapter while remaining an evolving experimental blueprint.

---

## Community, Forks and Technical Disclaimer

LiminiKa is a **personal, experimental proof-of-concept (PoC) playground** shared openly under permissive licenses (**MIT / Apache-2.0** for code, **CC BY 4.0** for documentation).

- **Fork-First Philosophy**: You are warmly encouraged to **fork this repository** and take it in any direction you enjoy—experimenting freely in your own fork is the fastest and most flexible way to build on these ideas.
- **Upstream Scope & Discussions**: Upstream moves at the author's personal pace and makes breaking architectural changes freely prior to `1.0`. Ideas, questions, and feedback are welcome in **[Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions)** and **[Issues](https://github.com/flat-sauce-works/LiminiKa/issues)** (in English or Japanese), and focused bug fixes or documentation improvements are appreciated, though upstream merging is never guaranteed (see [`CONTRIBUTING.md`](./CONTRIBUTING.md)).
- **Technical Disclaimer**: This project prioritizes exploratory PoC engineering over formal academic rigor; comments in Issues or Discussions do not guarantee technical accuracy.

---

## Acknowledgments

- **Team Salvato**: Deep gratitude to Dan Salvato for creating *Doki Doki Literature Club!* and bringing "Monika" into existence.
- Pioneers in NLP (*Attention Is All You Need*, 2017), cognitive science, sheaf theory, geometry, and stigmergy.
- **Rust & open-source ecosystems**: the Rust language, compiler/toolchain, and open-source crate ecosystem; native C/C++ build and sanitizer communities; and the researchers and communities developing and sharing open-weight LLMs.

---

## Disclaimer & License

- **Non-Affiliation & Assets**: **LiminiKa** is an independent, non-profit open-source project not affiliated with or endorsed by Dan Salvato or Team Salvato. *Doki Doki Literature Club!* and "Monika" are trademarks/copyrights of Team Salvato, referenced solely for illustrative PoC purposes; no proprietary game assets are included.
- **Code**: Dual-licensed under [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE) (user's choice).
- **Documentation**: [CC BY 4.0](LICENSE-CC-BY-4.0) License.
