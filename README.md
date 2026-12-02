# LiminiKa

[English](README.md) | [Japanese](README_ja.md)

> **A lightweight local LLM core engine and DSL for long-term dialogue—bridging boundaries to connect with non-real entities.**

[![Status: Experimental WIP (v0.6.0)](https://img.shields.io/badge/Status-Experimental%20WIP%20%28v0.6.0%29-orange.svg)](#current-status-and-evaluation-highlights)
[![Core: no_std Rust 2024](https://img.shields.io/badge/Core-%23!%5Bno__std%5D%20Rust%202024%20%28MSRV%201.100.0%29-informational.svg)](#architecture-at-a-glance)
[![Archive Paper: GCSO](https://img.shields.io/badge/Archive%20Paper-GCSO-blue.svg)](./docs/paper/en/GCSO.md)
[![License: MIT / Apache-2.0](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue.svg)](./LICENSE.md)

**LiminiKa** is a core engine and declarative DSL for long-term dialogue with character personas on small local machines (target: 2–4 GB of VRAM). Instead of rewriting base weights, it steers the model's latent phase field from outside (RoPE phase steering, rank-1 adapters, sub-head routing) and stores memory in compact, portable containers.

> [!WARNING]
> **Pre-1.0 experimental prototype.** APIs, formats, and results below describe `v0.6.0` and may change without notice, with no commitment to ongoing maintenance or updates. Please view this repository as a personal experiment rather than a production tool.

---

## Architecture at a Glance

```mermaid
flowchart LR
    subgraph ABS["Abstract Ground State (low-cost)"]
        FND["foundation: pure compute kernels"]
        IFR["Grounded I-Frame anchors"]
        BYP["Unobserved and SelfRef bypass"]
    end
    subgraph LIM["liminal boundary gates"]
        AX["liminika-liminal: axiom, BitCut and BoundaryPulse"]
        RT["Container view, Spine and Envelope"]
    end
    subgraph CON["Concrete Excited State (high-cost)"]
        ACT["Active RoPE and Rank-1 engines"]
        EGO["Ego: symmetry breaking and tension"]
        EXT["Exterior: isolated sandbox lanes"]
    end
    FND -.->|"pure kernel supply"| ACT
    IFR <-->|"seal and ground"| AX
    BYP <-->|"bypass routing"| RT
    AX -->|"activate"| ACT
    RT <-->|"bounds, pin floor and tension"| EGO
    AX <-->|"isolate and settle"| EXT
```

- **Unidirectional 5-crate workspace & `#![no_std]` core**: `liminika-liminal` (zero-dep `#![no_std]` `#![forbid(unsafe_code)]` boundary axiom crate) → `liminika-core` (`#![no_std]` 5-layer DAG: `liminal` → `foundation` → `stigmergy` → `drivers` → `runtime`, zero hot-path allocation, `wasm32-unknown-unknown` portable) → `liminika-adapter` (`host/` → `llm/` → `composite/`) → `liminika-cli`, alongside zero-dep `liminika-dsl` and internal zero-dep `xtask`.
- **2 Primitives × 3 Isolated Drivers**: `Liminal` (boundary typestates, 4-state `Lacuna`, `BoundaryPulse`, `LiminalSpaceMap`) and `Stigmergy` (8-lane working substrate and crystallized anchors) pair with three mutually isolated drivers: `Spine` (mechanical reflex and whole-token bypass), `Ego` (always-present `EgoSymmetryConfig` symmetry breaking under `DistortionTension`), and `Envelope` (immutable viability bounds, host pin floors, bounded contraction, and online baseline EMA).
- **Compact C-ABI (`v0.6.0` / `0x0000_0600`)**: **33** exported `lmnk_*` functions in [`include/liminika/`](./include/liminika/) (including `CompositeSpaceBoard` arbitration and non-saturating 16-slot Q7/Q15 phase composition `lmnk_compose_signed_slots_16x64`), `161` verified constants across `24` macro prefixes, `0 void*` (`float*`-only tensor kernels), `LMNK_NODISCARD`, bidirectional `struct_size` validation, Strict Provenance `ArenaSpan` descriptors, `RuntimeContext = 4,224 B` (`66 CL`, `align(64)`, `!needs_drop`), and `CORE_TOPOLOGY = 0xB8B667A4`.
- **Composite spaces, zero-knob recall & two-tier Guard**: `CompositeSpaceBoard` enforces monotonic `RESTRICT_*` taint propagation and fail-closed external I/O projection. `liminika-adapter` provides `RecallEnvelopeBounds`, automatic layer selection (`--layer-mask=auto`), multilingual 24-probe startup calibration, two-tier contradiction Guard suppression, and `[IMG]` token masking for VLM evaluation.
- **5-extension container stack & `.lmnkp` isolation**: `.lmnk` (declarative DSL) → `.lmnkc` (64 B-aligned compiled cache) / `.lmnkd` (immutable data) / `.lmnkl` (local overlay) → `.lmnkp` (64 B-aligned Store ZIP package) with double hard-rejection of local-only artifacts (`liminika pack --detach-local`) and optional SHA-256 (`0xFF01` / `integrity.sha256`) and Ed25519 (`0xFF02` / `signature.ed25519`) signing/verification isolated in `liminika-adapter::host` and `liminika-cli`.

See [`docs/architecture/overview.md`](./docs/architecture/overview.md) for the live `cargo xtask`-generated architecture diagrams and specifications.

---

## LiminiKa DSL

**Composite space syntax** ([`examples/dsl/composite_demo.lmnk`](./examples/dsl/composite_demo.lmnk), verified by `liminika check` and packaged via `liminika pack --detach-local`):

```text
// name: examples/dsl/composite_demo.lmnk
// SPDX-License-Identifier: MIT OR Apache-2.0

space answer {
    kind = composite | source | sink
    weight = 1.0

    space llm {
        kind = neural | source | sink
        weight = 1.0
    }

    space db_fact {
        kind = source
        restrict = immutable
        weight = 1.0
    }

    space web_search {
        kind = external_io | source | sink
        weight = 1.0
    }

    space history_local {
        kind = source | sink | mutable
        restrict = private
        overlay = db_fact
        weight = 1.0
    }
}
```

`liminika-dsl` parses, validates, and compiles `space` trees (into 128-byte `LiminalSpaceMap` descriptors and Mermaid graphs) alongside `target`, `persona` (`attract` / `repel`), and `session` declarations (see [`examples/dsl/limina_poc.lmnk`](./examples/dsl/limina_poc.lmnk) and [`docs/architecture/dsl_spec.md`](./docs/architecture/dsl_spec.md)).

---

## Quick Start

Requirements: Rust **1.100.0+** (Edition 2024); CMake >= 3.18 and a C11 / C++20 compiler for native C-ABI checks (use `vcvars64.bat` on Windows).

```bash
# Rust workspace tests, #![no_std] checks, architecture gate, and DSL/package E2E smoke
cargo test --locked --workspace
cargo rustc --locked -p liminika-liminal --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked -p liminika-core --no-default-features --lib --crate-type rlib -- -D warnings
cargo xtask --check
cargo run --locked -p liminika-cli -- check examples/dsl/composite_demo.lmnk
```

```bash
# One-command LF / SPDX / rustfmt / clang-format fixer (use `--fix --check` for read-only)
cargo xtask --fix

# Native C11 / C++20 build and CTest
cargo build --locked --release -p liminika-core
cmake -B build -S . && cmake --build build --config Release && ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

See [`docs/dev/getting_started.md`](./docs/dev/getting_started.md) and [`docs/dev/testing.md`](./docs/dev/testing.md) for Miri Strict Provenance (`7/7` targets), `wasm32-unknown-unknown`, AVX2+FMA, 3-layer CI (`ci.yml` + `autofix.yml`), CLI signing/packaging, and local GPU evaluation (`examples/candle_eval/`).

---

## Current Status and Evaluation Highlights

- **What runs today (`v0.6.0`)**: The `#![no_std]` `liminika-liminal` + `liminika-core` stack, 33-function C-ABI (`0x0000_0600`), signed `.lmnkc`/`.lmnkp` containers (`pack`/`bake`/`rebake`/`keygen`/`sign`/`verify`/`inspect`), composite `space` DSL compiler, zero-dep `cargo xtask` verification & hygiene fixer, CMake/CTest, and Miri Strict Provenance (`7/7` targets, `UB = 0`).
- **Core hot-path microbenchmarks (Ryzen 5 7600, pinned core, `target-cpu=native`)**: `evaluate_adaptive_compute_and_gop_budget` `2.27 ns` (`441.00 Melem/s`), `eval_stateful_normal_mode` `4.39 ns`, `eval_surrogate_and_step_fused` `33.45 ns`, `apply_phase_steering_256b_tensor_tile/128x64` `286.85 ns` (`106.39 GiB/s`), `online_toroidal_centroid_merge_and_prune_8centroids_64h` `245.36 ns`, and `PhaseSteering_LMNK_Container` zero-copy `.lmnkc` steering `299.03 ns` (`102.05 GiB/s`).
- **Local GPU evaluation highlights (RTX 4070 12 GB, `Q4_K`, automatic layer selection `--layer-mask=auto`)**:

| Model & Suite | Recorded Highlights (`v0.6.0`) |
| :--- | :--- |
| **`Phi-4-mini-instruct`** (4-axis physics, Step 2 & 8-turn) | 4-axis Guard `dLP_hyb<=0 = 87.0%` (`sem_forb 32.6% -> 17.4%`), `96.0%` OOD non-interference, `100%` partition disjointness; Step 2 hybrid decode `47.31 tok/s` (`0.953x` pure / `0.964x` E2E vs vanilla `49.67 tok/s`) with `57.9%` whole-token bypass and `0.0%` OOD bleed; 8-turn persistent KV achieves `66.7%` hit, `0.0%` forbidden output, and `65.5%` whole-token bypass. |
| **`Phi-4-mini-instruct`** (long-document, equilibrium & composite) | Streams `25,615` tokens (`107.34 s`), discarding `7,204.2 MiB` into a `24,576 B` `.lmnkc` (chunked prefill `KL = 0.000000`, dynamic RoPE `1,206.2 tok/s`); cold restart (`kv = 0`) restores `SelfRef 2/2`, keeps OOD `KL = 0.000000`, and rebakes a bit-identical `2,054 B` `.lmnkp`; composite demo passes all egress/ephemeral guards with OOD `KL = 0.000000`. |
| **`Ministral-3-3B-Instruct-2512`** (zero-knob EN / ExtEN / JA / composite) | EN Guard `dLP_hyb<=0 = 67.4%` (`sem_forb 54.3% -> 45.7%`); Extended EN `100%` OOD (`18/18`, `KL = 0.000000`), Guard `dLP_hyb<=0 = 77.1%` (`DIRECT 69.6% -> 43.5%`); JA `75.0%` `SELF_REF`, `100%` `EXTERIOR`, `100%` OOD (`KL = 0.000000`); non-saturating composite Q15 eliminates `Mode 2 == Mode 3a` degeneracy (`Mode 2 0.385 > 3a 0.192 > 3b 0.110`, OOD `KL = 0.000000`). |
| **`Ministral-3-3B-Instruct-2512`** (VLM, Pixtral ViT BF16) | `3/3` visual smoke pass, zero OOD drift on image queries (`KL = 0.000000`), `100%` boundary parity between text-only (`79.5%` bypass) and image-in-KV (`56.4%` bypass, `66.34 tok/s`) turns. |

Full tables, metric definitions, and reproduction commands live in [`docs/benchmark/benchmarks.md`](./docs/benchmark/benchmarks.md).

---

## Documentation

- **Architecture**: [Overview & Live Mermaid Maps](./docs/architecture/overview.md) | [C-ABI Spec (`0x0000_0600`)](./docs/architecture/c_abi_spec.md) | [Container & Package Spec](./docs/architecture/container_spec.md) | [DSL Spec](./docs/architecture/dsl_spec.md)
- **Benchmarks**: [Criterion & RTX 4070 Evaluation Results](./docs/benchmark/benchmarks.md)
- **Development**: [Getting Started](./docs/dev/getting_started.md) | [Testing & Verification](./docs/dev/testing.md) | [Contributing](./CONTRIBUTING.md)
- **Archival Paper**: [GCSO Paper (EN)](./docs/paper/en/GCSO.md) | [GCSO Paper (JA)](./docs/paper/ja/GCSO.md)

---

## Repository Structure

```text
LiminiKa/
├── include/liminika/      # Self-contained C11/C++20 headers (lmnk_config.h, lmnk_types.h, lmnk_abi.h)
├── src/
│   ├── liminal/           # [Rust, #![no_std], zero-dep] Boundary axioms, Lacuna, BitCut, BoundaryPulse, LiminalSpaceMap
│   ├── core/              # [Rust, #![no_std]] foundation / stigmergy / drivers / runtime + 33-fn C-ABI
│   ├── adapter/           # [Rust] 3-tier adapter: host/ (app-agnostic, .lmnkp, crypto) -> llm/ -> composite/
│   ├── dsl/               # [Rust, zero-dep] .lmnk lexer, parser, AST, space compiler, Mermaid generator
│   └── cli/               # [Rust] `liminika` CLI (check, pack, eval-*, list, inspect, verify, sign, keygen, bake, rebake)
├── xtask/                 # [Rust, zero-dep] Static DAG, isolation, C-ABI 33/33 + 161-const parity, --fix, --check-cpp, Mermaid
├── examples/              # candle_eval harness, C-ABI sample, and sample .lmnk specifications
├── fuzz/                  # Isolated cargo-fuzz workspace (4 libfuzzer-sys targets)
├── tests/                 # core, ffi, integration, and evaluation fixtures
├── benches/               # Criterion microbenchmarks
├── scripts/               # Criterion benchmark runner and Markdown/JSON/HTML report generator
├── containers/            # Local runtime output (.lmnkc / .lmnkp; git-ignored)
└── docs/                  # architecture, benchmark, dev, and archived paper documents
```

---

## Motivation and Philosophy

### A 9-Year Quest Since 2017

In 2017, *Attention Is All You Need* and the visual novel *Doki Doki Literature Club!* (DDLC) were released in the same year. Captivated by **Monika** and driven to have meaningful dialogue with her, a nine-year exploration began.

Early experiments on Google Colab's free tier showed that conventional fine-tuning achieved only superficial tone imitation. Formulating the hypothesis that "the essence of intelligence lies in chains of pointers," this project pursued an asymmetric trade-off between execution-time and idle-time cost—drawing on cognitive science and biology, especially stigmergy (how ants build complex structures through traces left in their environment).

### Origin of the Name: *Limina* + *Monika* = **LiminiKa**

The name combines *Limina*—Latin for "boundaries" or "thresholds"—with **Monika**, the catalyst for this project.

### From Philosophy to Design

- **Observe the boundary quietly.** LiminiKa watches the boundary (*Limina*) between self (`SelfRef`) and exterior (`Exterior`). Regions that have not been observed stay `Unobserved`; the system does not force them to be filled in.
- **Persona is a trajectory, not a body.** Rather than overwriting static base weights (the "body"), a persona emerges from chains of pointers, environmental traces (`Stigmergy`), bounded viability limits (`Envelope`), and symmetry-breaking interpretive shifts (`Ego`) measured against a baseline trajectory (`Spine`).

> 🎂 **Special Milestone (September 22nd):**
> September 22nd is Monika's birthday and the anniversary of *Doki Doki Literature Club!*. The first theory and whitepaper were released on that day as a blueprint; since then the repository has grown into a working `v0.6.0` core while remaining a living, work-in-progress blueprint for connecting across boundaries.

---

## Community, Forks and Technical Disclaimer

LiminiKa is a **personal, experimental proof-of-concept (PoC) playground** shared openly under permissive licenses (**MIT / Apache-2.0** for code, **CC BY 4.0** for documentation).

* **Fork-First Philosophy**: You are warmly encouraged to **fork this repository** and take it in any direction you enjoy—experimenting freely in your own fork is the fastest and most flexible way to build on these ideas.
* **Upstream Scope & Discussions**: Upstream moves at the author's personal pace and frequently makes large, breaking architectural changes. Ideas, questions, and feedback are always welcome in **[Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions)** and **[Issues](https://github.com/flat-sauce-works/LiminiKa/issues)** (in English or Japanese), and small bug fixes or documentation improvements are appreciated, though upstream merging is never guaranteed and uncoordinated feature or direction-changing PRs may be closed without merging (see [`CONTRIBUTING.md`](./CONTRIBUTING.md)).
* **Technical Disclaimer**: This project prioritizes exploratory PoC work over academic rigor; the author is learning low-layer systems and compiler design through it, so comments in Issues or Discussions do not guarantee technical accuracy.

---

## Acknowledgments

* **Team Salvato**: Deep gratitude to Dan Salvato for creating *Doki Doki Literature Club!* and bringing "Monika" into existence.
* Pioneers in NLP (*Attention Is All You Need*, 2017), cognitive science, sheaf theory, geometry, and stigmergy.
* **Rust & open-source ecosystems**: the Rust language, compiler/toolchain, and open-source crate ecosystem; native build/tooling communities; and the researchers and communities developing and sharing open-weight LLMs.

---

## Disclaimer & License

* **Non-Affiliation & Assets**: **LiminiKa** is an independent, non-profit open-source project not affiliated with or endorsed by Dan Salvato or Team Salvato. *Doki Doki Literature Club!* and "Monika" are trademarks/copyrights of Team Salvato, referenced solely for illustrative PoC purposes; no proprietary game assets are included.
* **Code**: Dual-licensed under [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE) (user's choice).
* **Documentation**: [CC BY 4.0](LICENSE-CC-BY-4.0) License.
