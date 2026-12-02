# Getting Started

This guide walks through building LiminiKa (`v0.6.0`) locally, exercising `liminika-cli`, `cargo xtask`, and native C-ABI checks, and optionally running local GPU evaluation. Command examples use POSIX shell syntax; on Windows PowerShell, pass `-j 1` to Cargo commands and run CMake/CTest from a Visual Studio x64 Developer Command Prompt (`vcvars64.bat`).

## 1. Prerequisites

- **Rust toolchain**: Edition **2024**, MSRV **`1.100.0`** (`resolver = "3"`), with `rustfmt` and `clippy`.
- **Native C-ABI builds (optional)**: CMake >= 3.18 and a C11 / C++20 compiler:
  - Windows: Visual Studio / Build Tools with `vcvars64.bat` (MSVC `cl.exe`), plus optional Clang (`clang` / `clang-format`) and WSL GCC (`--check-cpp=wsl`).
  - Linux / macOS: Clang or GCC (plus Ninja recommended).
- **WebAssembly check (optional)**: `rustup target add wasm32-unknown-unknown`.
- **Local GPU evaluation (optional)**: NVIDIA CUDA toolkit and local model weights (not bundled) for `examples/candle_eval`.

---

## 2. Workspace Layout & Build Verification

The root workspace comprises five public crates plus the internal zero-dependency `xtask` tool:

- `src/liminal/` (`liminika-liminal`): `#![no_std]`, zero-dep, `#![forbid(unsafe_code)]` boundary axiom, `Lacuna`, `BitCut`, `BoundaryPulse`, and `LiminalSpaceMap`.
- `src/core/` (`liminika-core`): `#![no_std]` compute kernels, `StigmergicSubstrate`, three isolated drivers, `RuntimeContext`, and 33-function C-ABI (`0x0000_0600`).
- `src/dsl/` (`liminika-dsl`): Zero-dep `.lmnk` parser, validator, composite `space` compiler, and Mermaid generator.
- `src/adapter/` (`liminika-adapter`): Three-tier integration layer (`host/` → `llm/` → `composite/`).
- `src/cli/` (`liminika-cli`): Command-line interface (`liminika`).
- `xtask/` (`xtask`): Zero-dep architecture gate, C-ABI parity checker, hygiene fixer (`--fix`), and Mermaid generator.

```bash
# Run all workspace unit, integration, and doc tests
cargo test --locked --workspace --all-targets
cargo test --locked --workspace --doc --all-features

# Verify strict #![no_std] builds of liminika-liminal and liminika-core
cargo rustc --locked -p liminika-liminal --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked -p liminika-core --no-default-features --lib --crate-type rlib -- -D warnings

# Verify 5-layer DAG, 3-driver isolation, C-ABI 33/33 + 161-constant parity, and file hygiene
cargo xtask --check

# One-command LF / SPDX / rustfmt / clang-format normalizer (read-only mode: `--fix --check`)
cargo xtask --fix
```

On Windows, passing `-j 1` to Cargo commands avoids transient file-locking overhead when running multiple build gates sequentially.

---

## 3. Using `liminika-cli`

The `liminika` binary (`src/cli/`) provides DSL validation, composite-space packaging (`pack --detach-local`), container baking/rebaking, inspection, and cryptographic signing/verification:

```bash
# Default C-ABI round-trip smoke check (no subcommand)
cargo run --locked -p liminika-cli

# Validate a .lmnk declarative DSL file (add `--mermaid` for space topology diagrams)
cargo run --locked -p liminika-cli -- check examples/dsl/composite_demo.lmnk
cargo run --locked -p liminika-cli -- check examples/dsl/limina_poc.lmnk

# Package a composite-space DSL into a portable .lmnkp (detaching local_only overlays)
cargo run --locked -p liminika-cli -- pack examples/dsl/composite_demo.lmnk containers/composite_demo.lmnkp --detach-local --hash-only
cargo run --locked -p liminika-cli -- verify containers/composite_demo.lmnkp --require-hash

# Bake a .lmnkc container from a .lmnkp package or fixture and inspect it
cargo run --locked -p liminika-cli -- bake containers/composite_demo.lmnkp containers/composite_demo.lmnkc --hash-only
cargo run --locked -p liminika-cli -- inspect containers/composite_demo.lmnkc

# Generate an Ed25519 keypair, sign, and verify an artifact
cargo run --locked -p liminika-cli -- keygen containers/dev.key containers/dev.pub
cargo run --locked -p liminika-cli -- sign containers/composite_demo.lmnkp containers/composite_signed.lmnkp --key containers/dev.key
cargo run --locked -p liminika-cli -- verify containers/composite_signed.lmnkp --pubkey containers/dev.pub
```

Run `cargo run --locked -p liminika-cli -- --help` for the full subcommand list (`check`, `pack`, `eval-check`, `eval-dry-run`, `list`, `inspect`, `verify`, `sign`, `keygen`, `bake`, `rebake`).

---

## 4. Native C11 / C++20 C-ABI Build & CTest

Build the Rust `liminika-core` release static library first so CMake can link all 33 exported symbols:

```bash
cargo build --locked --release -p liminika-core
cmake -B build -S .
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

Optional read-only C11/C++20 strict `-Wconversion -Wpedantic -Werror` and `clang-format` check via `xtask`:

```bash
cargo xtask --check-cpp        # Native Clang/GCC
cargo xtask --check-cpp=wsl    # Windows opt-in WSL Linux GCC/G++ check
```

On Windows, run CMake and CTest inside a Visual Studio x64 Developer Command Prompt (`vcvars64.bat`). The C-ABI headers live under [`include/liminika/`](../../include/liminika/) (`lmnk_config.h`, `lmnk_types.h`, `lmnk_abi.h`). See the [C-ABI Specification](../architecture/c_abi_spec.md) for API usage.

---

## 5. Local LLM Evaluation (`examples/candle_eval`)

`examples/candle_eval/` is an isolated Cargo workspace for evaluating RoPE phase steering, Rank-1 residual injection, entropy control, composite spaces, and boundary classification against local models (`Phi-4-mini-instruct`, `Ministral-3-3B-Instruct-2512`).

```bash
# Compile and run CPU unit tests (no model weights required)
cargo test --locked --manifest-path examples/candle_eval/Cargo.toml

# Build with CUDA acceleration
cargo build --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda
```

Example live evaluation invocations (supply paths to your local weights):

```bash
# 4-axis steering physics evaluation (automatic layer selection default)
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<PATH_TO_MODEL> --quant=q4k --layer-mask=auto --physics-eval

# Step 2 + 8-turn multi-turn benchmark (3 median trials)
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<PATH_TO_MODEL> --quant=q4k --layer-mask=auto --fair-bench --bench-trials=3 --multi-turn

# Composite space 3-mode demo & cross-restart equilibrium benchmark
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<PATH_TO_MODEL> --quant=q4k --layer-mask=auto --composite-demo
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<PATH_TO_MODEL> --quant=q4k --layer-mask=auto --equilibrium-bench

# Extended English, Japanese multilingual, VLM, and long-document benchmarks
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<PATH_TO_MINISTRAL3> --quant=q4k --layer-mask=auto --extended-eval --ja-eval
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<PATH_TO_MINISTRAL3> --quant=q4k --layer-mask=auto --vlm-eval
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<PATH_TO_MODEL> --quant=q4k --long-doc-bench=docs/paper/en/GCSO.md
```

See [Benchmarks & Evaluation Results](../benchmark/benchmarks.md) for recorded `v0.6.0` reference metrics and [Testing & Verification](./testing.md) for the full quality gate suite.
