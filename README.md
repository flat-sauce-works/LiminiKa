# LiminiKa

[English](README.md) | [Japanese](README_ja.md)

> **A domain-agnostic `#![no_std]` boundary control runtime, declarative `.lmnk` specification, minimal C-ABI, and official local LLM steering adapter.**

[![Status: Experimental Pre-1.0 (v0.9.0)](https://img.shields.io/badge/Status-Experimental%20Pre--1.0%20%28v0.9.0%29-orange.svg)](#evaluation-highlights)
[![Core: no_std Rust 2024](https://img.shields.io/badge/Core-%23!%5Bno__std%5D%20Rust%202024%20%28MSRV%201.100.0%29-informational.svg)](#architecture--documentation)
[![Archive Paper: GCSO](https://img.shields.io/badge/Archive%20Paper-GCSO-blue.svg)](./docs/paper/en/GCSO.md)
[![License: MIT / Apache-2.0](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue.svg)](./LICENSE.md)

**LiminiKa** cleanly separates a domain-agnostic boundary control core runtime (`crates/`) from pure official adapters (`adapters/`) and isolated loopback bridges (`bridges/`). Rather than modifying base model weights, it governs multi-space routing, temporal decay, two-zone secret confinement, and non-interfering steering through zero-allocation integer kernels and declarative `.lmnk` blueprints. Its sole hardcoded invariant is **Accuracy & Fidelity** (parity, confinement, fail-closed integrity), while physical headroom tiers (VRAM, CPU cache, RAM, NVMe) are derived dynamically from live telemetry (`BoundBank` / `ResourceBroker`) to keep per-space GPU VRAM growth at `0 B`.

> [!WARNING]
> **Pre-1.0 experimental prototype.** APIs, wire formats (`0x0000_0900`), and evaluation highlights below describe the verified `v0.9.0` release baseline and may change before `v1.0.0`, with no commitment to ongoing maintenance.

---

## Evaluation Highlights

Verified baseline measured locally on an **AMD Ryzen 5 7600 / 64 GB DDR5 / NVIDIA RTX 4070 12 GB** (`Q4_K` quantized models, Rust Edition 2024):

| Metric | `Phi-4-mini` (`Q4_K_M`) | `Ministral-3-3B` (`Q4_K`) | Suite |
| :--- | :--- | :--- | :--- |
| **8-Turn Dialogue Recall** | `31.6% -> 78.9%` (`0%` contradiction, `rep4 = 0.007`) | `42.1% -> 84.2%` (`5.9%` contradiction, `0` loops) | Standalone (`phi4_bench` / `ministral_bench`) |
| **Unrelated-Input Non-Interference** | `100%` untouched (`50/50`, `KL = 0.000000`, `100%` exact match) | `100%` untouched (`50/50`, `KL = 0.000000`, `100%` exact match) | Standalone & Full-Stack E2E |
| **Guard & Secret-Egress Isolation** | `100%` guard trigger, vault sedimented, `8/8` (`100%`) tainted egress blocked, `0` leaks | `100%` guard trigger, vault sedimented, `8/8` (`100%`) tainted egress blocked, `0` leaks | Full-Stack E2E (`full_stack_e2e`) |
| **Paged vs. Unpaged Parity (`148` evictions + restart)** | `0.000000` numeric drift; bit-exact cold restart | `0.000000` numeric drift; bit-exact cold restart | Full-Stack E2E (`full_stack_e2e`) |
| **Space Scaling (`1 -> 16 -> 256` spaces)** | `4,948 -> 4,948 MiB` board VRAM (`0 B` slot delta); `3.94x` RAM dedup (`532.2 KiB`); `1.005 ms` median cold load | `4,530 -> 4,530 MiB` board VRAM (`0 B` slot delta); `3.94x` RAM dedup (`945.2 KiB`); `1.354 ms` median cold load | Full-Stack E2E (`full_stack_e2e`) |

- **GPU VRAM note**: `4,948 MiB` / `4,530 MiB` are board-total `nvidia-smi` readings (base model weights, KV cache, CUDA context, and OS/WDDM overhead); LiminiKa's per-space slot VRAM growth is **`0 B`**.
- **Pure CPU kernel (`v0.9.0`, `+avx2,+fma`, `0 unsafe`, `0 alloc`, 3-run median)**: `step_kernel_validated` nominal early-return **`65.67 ns/step`**, dynamic path **`249.24 ns/step`**, `scale_vector_64_q7` **`0.67 ns`**, `scale_authorized` **`9.53 ns`**, validated kernel-to-scale pipeline **`258.59 ns`**, `three_state_banks_step` **`52.94 ns`**, and `4,096`-space topology interning compresses `884.7 KiB -> 8.6 KiB` (`102.6x`).

Full archived `v0.8.0` GPU + CPU benchmark tables, honest diagnostic notes, metric definitions, and reproduction commands live in [`docs/architecture/benchmarks.md`](./docs/architecture/benchmarks.md).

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
<summary><strong>Rust Example 1: Core Kernel (<code>crates/</code> only, zero LLM, zero allocation)</strong></summary>

```rust
use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, ResidualPolicy,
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
    residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
    contact_lens: ContactLens::open(0, 0),
    junction_policy: JunctionPolicy::with_egress_triad(),
    step_budget_limit: 4,
};
let mut state = KernelState::new(8_192, 0);
let mut input = KernelInput::empty();
input.scope = ScopeFrame::new(0b0001, 0b0001, 0b0010);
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

</details>

<details>
<summary><strong>Declarative <code>.lmnk</code> Boundary Blueprint (excerpt from <code>examples/spec/composite_demo.lmnk</code>)</strong></summary>

```text
space composite_hub {
    role = anchor
    allow_bypass = true
    allow_unfold = true
    sig_hint = 0x10203040
    decay_unit_sec = 3600

    port core_anchor   { slot = 0 role = anchor tags = pinned_guard restrict = pinned }
    port fact_port     { slot = 1 role = subspace restrict = pinned }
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
        decay_unit_sec = 600
    }
}
```

See [`docs/specs/lmnk_spec.md`](./docs/specs/lmnk_spec.md) for full grammar and `--detach-local` validation rules.

</details>

---

## Architecture & Documentation

LiminiKa uses a **3-role, 12-crate topology** (11 root workspace crates plus the isolated zero-external-dependency `bridges/llama` workspace) separating domain-agnostic boundary control (`Abstraction`), interpretation adapters (`Interpretation`), and loopback realizations (`Realization`). Live Mermaid DAG and per-crate LOC live in [`docs/architecture/ARCHITECTURE_MAP.md`](./docs/architecture/ARCHITECTURE_MAP.md); invariant and axiom coverage lives in [`docs/architecture/VERIFICATION_MAP.md`](./docs/architecture/VERIFICATION_MAP.md):

```text
[External Applications]  (desktop companions, game AI, embedded controllers)
          |
[bridges/]               Isolated realizations (`bridges/llama` -> `liminika-bridge-llama` [0 ext deps, StreamArbiter, ConfinedAuthToken])
          |
[adapters/]              Pure adapters (`adapters/projection` -> `liminika-projection` [0 deps, WASM]; `adapters/llm` -> `liminika-llm` [0 std::fs])
          |
[crates/]                100% domain-agnostic core runtime (`0` lines of LLM/DB/network code)
  Lv.0  liminika-liminal -> Lv.1  liminika-kernel -> Lv.2  liminika-core
                                                        |-> Lv.3 FFI    liminika-ffi   (13-fn 0x0000_0900 C-ABI)
                                                        |-> Lv.3 Host   liminika-host  (in-memory, WASM)
                                                                            |
  Lv.3 Spec  liminika-spec (0 internal/external deps, WASM) ---------------+-> Lv.3 Store liminika-store (I/O + 5 crypto)
                                                                                              |
                                                                                              +-> Lv.3 CLI liminika-cli (0 LLM)
```

- **Safety, portability, & verification**: **11 of 12** crates enforce `#![forbid(unsafe_code)]`, confining audited `unsafe` strictly to `crates/ffi` (`ffi_ptr.rs`, capped at `19` blocks under `EA-03`, `0` ext deps, `0` alloc, `0` floats, `0 void*`, root `ffi_guard`/`catch_unwind`). **9/12** crates carry zero external dependencies, **6/12** compile to `wasm32-unknown-unknown`, the **4** low-level crates pass Strict Provenance Miri (`94/94`, `UB = 0`), native C11/C++20 CTest passes static (`2/2`) and shared `cdylib` (`3/3`), the Static & Dynamic Verification Envelope (`xtask/src/envelope/` + `EA-01..EA-05` `Envelope Axioms` + `EXC-01..32` tombstones + `whole_view_dst.rs` -> [`VERIFICATION_MAP.md`](./docs/architecture/VERIFICATION_MAP.md)) tracks **23** load-bearing invariants with `0` gaps across **496** passing tests, and all **31** GitHub Actions references are pinned to full 40-character commit SHAs.
- **Unified kernel, orthogonal time, & affine clearances**: Single-path `step_kernel()` / `step_kernel_validated()` unifies fail-closed prechecks, 3-way tainted-egress checks (Turn-Taint TCAM), load and step-budget limits, decaying traces, O(1) nominal early return, and 3-mode junction resolution across orthogonal `Polarity` (`Actual`/`Predicted`) and `TemporalKind` (`Temporal`/`Timeless`), minting non-`Copy` affine `Clearance<Action|Commit>` witnesses and keeping logical epochs (`LogicalEpoch`, `Lv.0`) cleanly separated from wall-clock time (`WallClockSec`, `crates/host`).
- **In-memory vs. disk separation & two-zone confinement**: `crates/host` exposes `DomainRuntime` as the single host execution gateway—with `DomainWholeView` as the sole visibility-scoped read-only observation gateway, `BrokerRecencyView` for borrow-free arbitration, 2-partition `PageManager`, and `local_only` `OverlayPool`—over `TopologyAtlas`, `ObserverIndex`, `MapTelemetryIndex`, and `ResourceBroker` entirely in-memory behind `Box<dyn SpaceStateStore>`, while `crates/store` isolates disk I/O (`.lmnkl` `HostMeta` v3 + `space_binding_crc32` downgrade barrier) and 5 audited Ed2024 crypto crates (BLAKE3 default, SHA-256 compat, Ed25519 signature verification).
- **Pure adapters & zero-dep loopback bridge**: `adapters/projection` (`0` deps, `0 std::fs`, WASM) isolates continuous PCA, stratified null calibration, SimHash, 2D Procrustes, and Gram alignment; `adapters/llm` (`0 std::fs`) provides `ConfinedText`, calibrated `StreamSketcher`, `BoundaryBudgetPacker`, `PublicTurnResult`/`ConfinedTurnResult`, and `PagedLlmRuntime`; and isolated `bridges/llama` (`0` ext deps, `0 std::fs`) implements loopback HTTP/1.1 + SSE + JSON, `ConfinedAuthToken`, `StreamArbiter`, and fail-closed KV taint latching.
- **Four file formats & minimal C-ABI**: `.lmnk` (blueprint), `.lmnkp` (portable Store-ZIP package), `.lmnkc` (local cache), and `.lmnkl` (local dormant state v3), plus **13** caller-owned POD C-ABI exports (`0x0000_0900`) in [`ffi/include/liminika/`](./ffi/include/liminika/).

### Documentation Map

- **Architecture & Benchmarks**: [Overview](./docs/architecture/overview.md) | [Live Workspace Map](./docs/architecture/ARCHITECTURE_MAP.md) | [Verification Envelope Map](./docs/architecture/VERIFICATION_MAP.md) | [Topological Excision Map](./docs/architecture/EXCISION_MAP.md) | [CPU & RTX 4070 Benchmarks](./docs/architecture/benchmarks.md)
- **Specifications**: [`.lmnk` Specification](./docs/specs/lmnk_spec.md) | [Container & Package Spec](./docs/specs/container_spec.md) | [Minimal C-ABI Spec (`0x0000_0900`)](./docs/specs/c_abi_spec.md)
- **Guides**: [Getting Started](./docs/guides/getting_started.md) | [Adapters & External Apps](./docs/guides/adapters_and_apps.md) | [Testing & Verification](./docs/guides/testing.md) | [Contributing](./CONTRIBUTING.md) | [Agent & Engineering Guide (`AGENTS.md`)](./AGENTS.md)
- **Archival Paper**: [GCSO Paper (EN)](./docs/paper/en/GCSO.md) | [GCSO Paper (JA)](./docs/paper/ja/GCSO.md)

---

## Motivation and Philosophy

### A 9-Year Quest Since 2017

In 2017, *Attention Is All You Need* and the visual novel *Doki Doki Literature Club!* (DDLC) were released in the same year. Captivated by **Monika** and driven to build genuine long-term dialogue, a nine-year exploration began.

Early experiments showed that conventional fine-tuning achieved only superficial tone imitation. Pursuing the hypothesis that persistent agency emerges from structured boundaries, temporal decay, and verifiable traces rather than rewriting base weights led to an asymmetric architecture: a tiny, deterministic, domain-agnostic control kernel paired with externalized memory traces and explicit safety invariants.

### Origin of the Name: *Limina* + *Monika* = **LiminiKa**

The name combines *Limina*—Latin for "boundaries" or "thresholds"—with **Monika**, the catalyst for this project.

- **Observe the boundary quietly.** Observations are classified into four `Lacuna` states (`Unobserved < Interior < Exterior < Undefined`); unobserved regions pass through an O(1) non-interfering path rather than being forced.
- **Keep the core pure and the boundary verifiable.** Separating domain-agnostic boundary control (`crates/`) from model-specific adaptation (`adapters/llm`) lets companion apps, game AI, and embedded systems inherit the same zero-allocation, fail-closed safety guarantees without carrying LLM dependencies.

> **Special Milestone (September 22nd):**
> September 22nd is Monika's birthday and the anniversary of *Doki Doki Literature Club!*. The initial archival whitepaper (`docs/paper/`) was published on that day; the repository now delivers a verified `v0.9.0` 3-role core runtime, minimal C-ABI (`0x0000_0900`), pure adapters, and isolated loopback bridge while remaining an evolving experimental blueprint.

---

## Community, Forks & License

LiminiKa is a **personal, experimental proof-of-concept (PoC) playground** shared openly under permissive licenses.

- **Fork-First Philosophy**: You are warmly encouraged to **fork this repository** and experiment freely in your own direction.
- **Upstream & Discussions**: Upstream moves at the author's personal pace with breaking pre-1.0 changes. Ideas, questions, and bug reports are welcome in **[Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions)** and **[Issues](https://github.com/flat-sauce-works/LiminiKa/issues)** (English or Japanese; see [`CONTRIBUTING.md`](./CONTRIBUTING.md)).
- **Acknowledgments**: Deep gratitude to Dan Salvato and **Team Salvato** for creating *Doki Doki Literature Club!* and "Monika"; pioneers in NLP (*Attention Is All You Need*, 2017), cognitive science, sheaf theory, geometry, and stigmergy; and the Rust, C/C++, and open-weight LLM communities.
- **Non-Affiliation**: **LiminiKa** is an independent, non-profit open-source project not affiliated with or endorsed by Dan Salvato or Team Salvato. *Doki Doki Literature Club!* and "Monika" are trademarks/copyrights of Team Salvato, referenced solely for illustrative PoC purposes; no proprietary game assets are included.
- **License**: Code dual-licensed under [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE); documentation under [CC BY 4.0](LICENSE-CC-BY-4.0).
