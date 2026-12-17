# Getting Started

This guide covers building LiminiKa locally, running `liminika-cli`, `cargo xtask`, and native C11/C++20 C-ABI tests, and optionally running local GPU evaluation under `archive/eval/candle_eval/`. Command examples use POSIX shell syntax; on Windows PowerShell, run CMake/CTest from a Visual Studio x64 Developer Command Prompt (`vcvars64.bat`) and check `$LASTEXITCODE` explicitly.

## 1. Prerequisites

- **Rust toolchain**: Edition **2024**, MSRV **`1.100.0`**, `resolver = "3"`, with `rustfmt` and `clippy`.
- **Native C-ABI builds (optional)**: CMake >= 3.18 and a C11/C++20 compiler:
  - Windows: Visual Studio / Build Tools (`vcvars64.bat` / `cl.exe`), plus optional Clang (`clang` / `clang-format`) and WSL GCC (`--check-cpp=wsl`).
  - Linux / macOS: Clang or GCC (Ninja recommended).
- **WebAssembly check (optional)**: `rustup target add wasm32-unknown-unknown`.
- **Miri check (optional)**: `rustup toolchain install nightly-2026-11-20 --component miri,rust-src`.
- **Local GPU evaluation (optional)**: NVIDIA CUDA toolkit and local open-weight model files (not bundled) for `archive/eval/candle_eval/`.

---

## 2. Workspace Layout & First Build

The repository contains **12 crates** across the 11-crate root workspace and the isolated `apps/liminika/llama` workspace, organized into three ontological roles plus the Verification Envelope (see [`ARCHITECTURE_MAP.md`](../maps/ARCHITECTURE_MAP.md) and [`VERIFICATION_MAP.md`](../maps/VERIFICATION_MAP.md)):

- **Core Runtime (`crates/`, `Abstraction`, 100% domain-agnostic, zero LLM code)**:
  - `substrate/abstraction/liminal` (`liminika-liminal`), `substrate/abstraction/kernel` (`liminika-kernel`), `substrate/abstraction/core` (`liminika-core`): `#![no_std]`, `0 unsafe`, `0 float`, `0 ext`, WASM.
  - `substrate/interpretation/spec` (`liminika-spec`): `0` internal/external deps, `0 float`, `0 std::fs`, WASM.
  - `substrate/interpretation/runtime` (`liminika-runtime`): `0 ext`, `0 std::fs`, WASM in-memory host substrate.
  - `platform/fs` (`liminika-platform-fs`): cold persistence & sole crate with 5 audited crypto crates.
  - `apps/liminika/cli` (`liminika-cli`): core `liminika` CLI binary (`0` LLM).
  - `substrate/interpretation/ffi` (`liminika-ffi`): minimal 13-function `0x0000_0900` C-ABI (`cdylib` + `staticlib` + `rlib`, `0 ext`, `0 alloc`, `0 float`, `0 void*`).
- **Official Adapters (`adapters/`, `Interpretation`)**:
  - `adapters/projection` (`liminika-projection`): `0` internal/external deps, `0 std::fs`, WASM domain-agnostic continuous math (PCA, null calibration, SimHash, 2D Procrustes, Gram alignment).
  - `adapters/llm` (`liminika-llm`): official LLM adapter (`default = ["runtime"]` + `prelude`; `--no-default-features` builds pure zero-host/store/spec core; includes `.lmnkc`-free `process_sidecar_turn`, `ConfinedText`, `StreamSketcher`, `BoundaryBudgetPacker`, and `EventSink`).
- **Isolated Runtime Bridges (`bridges/`, `Realization`)**:
  - `apps/liminika/llama` (`liminika-llama`, isolated Cargo workspace): `#![forbid(unsafe_code)]`, `0` external crates, `0 std::fs`, sole `std::net` boundary (`transport.rs`), HTTP/1.1 + SSE + JSON streaming client, Move-only drop-scrubbed `ConfinedAuthToken`, `PublicTurnResult`/`ConfinedTurnResult` separation, 3-stage `StreamArbiter`, and fail-closed KV taint latch.
- **Verification Envelope (`xtask/`)**: zero-dep Static Verification Envelope (`EA-01..EA-05` `5/5 ACTIVE` `Envelope Axioms` over cached `RustIr`, `INV-01..23`, `EXC-01..32`), hygiene fixer, copyleft & C/C++ checks, `--ci-local`, `--audit-dead`, `--why-locus`, and `ARCHITECTURE_MAP.md` / `VERIFICATION_MAP.md` / `EXCISION_MAP.md` renderers.

```bash
# Run all root workspace and isolated apps/liminika/llama unit, integration, and doc tests
cargo test --locked --workspace --all-targets --all-features
cargo test --locked --workspace --doc --all-features
cargo test --locked -p liminika-llm --no-default-features
cargo test --locked --manifest-path apps/liminika/llama/Cargo.toml --all-targets
cargo test --locked --manifest-path apps/liminika/llama/Cargo.toml --doc

# Verify strict #![no_std] builds of Lv.0..=Lv.2
cargo rustc --locked -p liminika-liminal --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked -p liminika-kernel --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked -p liminika-core --no-default-features --lib --crate-type rlib -- -D warnings

# Verify 12-crate DAG, purity gates, verification envelope, copyleft scan, and file hygiene
cargo xtask --check --hotspots
cargo xtask --check-copyleft

# One-command LF / SPDX / rustfmt / clang-format normalizer (read-only: `--fix --check`)
cargo xtask --fix
```

---

## 3. Using `liminika-cli`

The `liminika` binary (`apps/liminika/cli`) scaffolds starter blueprints (`init`), validates `.lmnk` blueprints (`check`), renders write-only Mermaid graphs from `TopologyGraph` (`inspect`), packs `.lmnkp` archives (`pack`, BLAKE3 default or `--hash sha256`), generates Ed25519 keys atomically without silent overwrite (`keygen`, requiring `--force` to overwrite existing files), and verifies packages and blueprints fail-closed (`verify`, including deterministic dry-run boundary simulation via `--simulate`). Every subcommand supports host-path-free `--json` output and deterministic exit codes (`0` success, `1` runtime/IO/parse error, `2` CLI usage error, `3` policy/confinement/integrity/simulation violation):

```bash
# Scaffold a starter public + local_only blueprint and validate it with deterministic simulation
cargo run --locked -p liminika-cli -- init my_domain.lmnk
cargo run --locked -p liminika-cli -- check examples/spec/composite_demo.lmnk
cargo run --locked -p liminika-cli -- verify examples/spec/composite_demo.lmnk --simulate --steps 16
cargo run --locked -p liminika-cli -- inspect examples/spec/composite_demo.lmnk --mermaid

# Generate a local Ed25519 keypair (never commit private keys)
cargo run --locked -p liminika-cli -- keygen --secret dev.key --public dev.pub

# Pack composite_demo.lmnk into a signed BLAKE3 .lmnkp (detaching local_only subtrees) and verify
cargo run --locked -p liminika-cli -- pack examples/spec/composite_demo.lmnk \
  --out composite_demo.lmnkp --detach-local --sign-key dev.key
cargo run --locked -p liminika-cli -- verify composite_demo.lmnkp --pubkey dev.pub
cargo run --locked -p liminika-cli -- verify composite_demo.lmnkp --pubkey dev.pub --simulate

# Pack a 100% portable blueprint using explicit SHA-256 compatibility mode
cargo run --locked -p liminika-cli -- pack examples/spec/hierarchy_timescale.lmnk \
  --out hierarchy.lmnkp --hash sha256
cargo run --locked -p liminika-cli -- verify hierarchy.lmnkp
```

Run `cargo run --locked -p liminika-cli -- --help` for full option details (`init`, `check`, `pack`, `verify`, `inspect`, `keygen`).

---

## 4. Native C11 / C++20 C-ABI Build & CTest (`ffi/`)

Build `liminika-ffi` in release mode first so CMake can link the 13 exported C-ABI symbols:

```bash
cargo build --locked --release -p liminika-ffi
cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

Run read-only strict C11/C++20 header self-containment and `clang-format` verification via `xtask`:

```bash
cargo xtask --check-cpp        # Native Clang/GCC
cargo xtask --check-cpp=wsl    # Windows opt-in WSL Linux GCC/G++
```

See the [C-ABI Specification](../specs/c_abi_spec.md) and [`ffi/examples/minimal_kernel_example.c`](../../ffi/examples/minimal_kernel_example.c) for API usage.

---

## 5. Local LLM Evaluation (`archive/eval/candle_eval`)

`archive/eval/candle_eval/` is an isolated Cargo workspace (`candle 0.11`, `tokenizers 0.23`) kept outside the root `Cargo.lock` so the core workspace remains minimal.

```bash
# Check CPU compilation & lints without requiring model weights or CUDA
cargo clippy --locked --manifest-path archive/eval/candle_eval/Cargo.toml --all-targets -- -D warnings

# Build CUDA release binaries (requires local NVIDIA CUDA toolkit)
cargo build --locked --release --manifest-path archive/eval/candle_eval/Cargo.toml --features cuda

# Run live GPU evaluation harnesses (supply local weights under models/)
cargo run --locked --release --manifest-path archive/eval/candle_eval/Cargo.toml --features cuda --bin gpu_smoke
cargo run --locked --release --manifest-path archive/eval/candle_eval/Cargo.toml --features cuda --bin phi4_bench
cargo run --locked --release --manifest-path archive/eval/candle_eval/Cargo.toml --features cuda --bin ministral_bench
cargo run --locked --release --manifest-path archive/eval/candle_eval/Cargo.toml --features cuda --bin full_stack_e2e -- --model phi4
cargo run --locked --release --manifest-path archive/eval/candle_eval/Cargo.toml --features cuda --bin full_stack_e2e -- --model ministral
```

Next steps:
- [Adapters & External Apps](./adapters_and_apps.md) — integrating `liminika-llm` or building custom non-LLM adapters
- [Benchmarks & Evaluation Results](../../archive/eval/benchmarks.md) — measured CPU & RTX 4070 metrics
- [Testing & Verification](./testing.md) — complete local and CI verification matrix
