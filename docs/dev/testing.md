# Testing & Verification

This document describes the complete local and CI verification matrix for LiminiKa `v0.6.0`. Command examples below use POSIX shell syntax; on Windows PowerShell, substitute `> $null` for `> /dev/null`, check `$LASTEXITCODE` after each native command, set/clear environment variables with `$env:VAR = "..."` and `Remove-Item Env:VAR`, and pass `-j 1` to Cargo commands to keep build parallelism deterministic.

---

## 1. Formatting, Hygiene, Dependency & License Checks

```bash
# Single-source LF & two-line SPDX header verification (omit `--check` to auto-fix + run formatters)
cargo xtask --fix --check

# Rust Edition 2024 formatting across root workspace, candle_eval, and fuzz targets
cargo fmt --all -- --check
cargo fmt --manifest-path examples/candle_eval/Cargo.toml -- --check
rustfmt --edition 2024 --check fuzz/fuzz_targets/*.rs

# Python benchmark scripts syntax & CLI smoke verification
python -m py_compile scripts/run_benchmarks.py scripts/generate_bench_report.py
python scripts/run_benchmarks.py --dry-run > /dev/null

# Lockfile integrity and strict permissive license audit
cargo metadata --format-version 1 --locked > /dev/null
cargo metadata --manifest-path examples/candle_eval/Cargo.toml --format-version 1 --locked > /dev/null
cargo deny --offline check licenses bans sources
```

---

## 2. Static Architecture Gate (`cargo xtask`)

Zero-dependency Rust `xtask` (`xtask/src/`) verifies structural invariants directly against `liminika_core::CORE_TOPOLOGY` (`0xB8B667A4`):

```bash
cargo xtask --check --audit --hotspots
cargo xtask --mermaid --mermaid-workspace --liminal-map
```

`--check` enforces hard errors for:

- Unidirectional crate and 5-layer DAG edges (`liminika-liminal` → `liminika-core` [`foundation` → `stigmergy` → `drivers` → `runtime`] → `liminika-adapter` [`host` → `llm` → `composite`] → `liminika-cli`).
- 3-driver 6-pair mutual isolation (`drivers/{spine,ego,envelope}`).
- `liminal/src/axiom/cut.rs` vs `liminal/src/axiom/lacuna.rs` orthogonality, open `AbstractDomain`, `foundation/` zero-`Scoped` rule, and zero `liminal::axiom` / `Scoped<` leaks into `liminika-adapter`.
- App-agnostic `src/adapter/src/host/` LLM-vocabulary and reverse-import isolation.
- Rust-to-C-header **33/33** 1:1 C-ABI export parity (`include/liminika/lmnk_abi.h`), **161** C-ABI constants across **24** covered macro prefixes, `LMNK_NODISCARD`, and `0 void*`.
- File hygiene: `<= 2,000` prod LOC/file, `<= 120` columns, pure LF, and zero raw CJK characters in source files.

`--audit` and `--hotspots` emit non-blocking diagnostics (exit `0`), tracking unintegrated float hotspots (`0`), `discarded-return` (`0`), and uncalled public core control surfaces (`0`).

---

## 3. Core Targets (`#![no_std]` & `wasm32`), Lints & Documentation

```bash
# Strict #![no_std] host builds (liminika-liminal and liminika-core)
cargo rustc --locked -p liminika-liminal --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked -p liminika-core --no-default-features --lib --crate-type rlib -- -D warnings

# WebAssembly portability builds (0 warnings, RUSTFLAGS unset)
cargo rustc --locked -p liminika-liminal --no-default-features --target wasm32-unknown-unknown --lib --crate-type rlib -- -D warnings
cargo rustc --locked -p liminika-core --no-default-features --target wasm32-unknown-unknown --lib --crate-type rlib -- -D warnings

# Clippy across all four configurations (-D warnings)
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo clippy --locked --manifest-path examples/candle_eval/Cargo.toml --all-targets -- -D warnings
cargo clippy --locked --manifest-path examples/candle_eval/Cargo.toml --all-targets --features cuda -- -D warnings

# Clean rustdoc across all 6 workspace crates with warnings denied
rm -rf target/doc
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --workspace --all-features
```

---

## 4. Unit, Integration & SIMD Test Suites

```bash
# Workspace unit, integration, and doc tests + candle_eval tests
cargo test --locked --workspace --all-targets
cargo test --locked --workspace --doc --all-features
cargo test --locked --manifest-path examples/candle_eval/Cargo.toml --all-targets
cargo test --locked -p liminika-cli --test fuzz_regression
```

Key integration suites under `tests/`:

- `tests/core/test_zero_alloc.rs`: Verifies $C_{\mathrm{alloc}} = 0$ on hot-path `liminika-core` routines.
- `tests/core/test_topology_parity.rs`: Verifies compile-time `CORE_TOPOLOGY` (`64 B`, CRC32 `0xB8B667A4`) against filesystem layers.
- `tests/core/test_security_adversarial.rs`: Container tampering, retired section-kind rejection, ABI version/size/alignment rejections, pin-floor preservation, and volatile teardown scrubbing (`4,224 B`).
- `tests/ffi/test_abi_layout.rs`: 1:1 layout, alignment, and field offset invariants for all C-ABI types.
- `tests/integration/host_envelope_coordination.rs`: Non-LLM host integration testing `EnvelopeState` + `BoundaryPulse`.
- `tests/integration/fuzz_regression.rs`: Deterministic regression corpus covering `.lmnkc`, `.lmnkp`, `.lmnk` DSL, timeline `v2`, and composite space guards (`liminika-cli` test target).

### AVX2 + FMA Verification (x86_64)

```bash
RUSTFLAGS="-C target-feature=+avx2,+fma" cargo clippy --locked -p liminika-core --all-targets --all-features -- -D warnings
RUSTFLAGS="-C target-feature=+avx2,+fma" cargo test --locked -p liminika-core --lib --all-features
```

Unset `RUSTFLAGS` immediately afterward so subsequent builds (`wasm32-unknown-unknown`, Miri) do not inherit x86_64 target features.

---

## 5. Miri Strict Provenance (`7/7` Targets, UB = 0)

Pinned nightly Miri validates strict pointer provenance and symbolic alignment across all 7 CI targets:

```bash
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-liminal --lib
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-core --lib
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-core --test test_abi_layout
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-core --test test_zero_alloc
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-core --test test_security_adversarial
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-dsl --lib
MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-adapter --lib -- host::path_guard
```

On Windows, if the global Miri sysroot cache is locked or read-only, set `MIRI_SYSROOT` to a workspace-local `target/miri-sysroot` and run `cargo +nightly-2026-11-20 miri setup` first.

---

## 6. Native C11 / C++20 CTest & Header Self-Containment

### CMake / CTest (`examples/c_api/` & `tests/ffi/test_c_abi_smoke.cpp`)

Build the release static library explicitly before CMake (`cargo bench --no-run` builds `rlib` only):

```bash
cargo build --locked --release -p liminika-core
cmake -B build-check -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build-check --config Release
ctest --test-dir build-check -C Release --output-on-failure --no-tests=error
```

On Linux, CI additionally runs CTest with `-fsanitize=address,undefined -fno-omit-frame-pointer`.

### Standalone Header Self-Containment (3 Headers × C11 & C++20)

Each header under `include/liminika/` (`lmnk_config.h`, `lmnk_types.h`, `lmnk_abi.h`) must compile cleanly on its own in both C11 and C++20 with zero warnings:

- **`cargo xtask` Automated Cross-Compiler Check** (`-Wconversion -Wpedantic -Werror` + `clang-format`):
  ```bash
  cargo xtask --check-cpp        # Native Clang / GCC
  cargo xtask --check-cpp=wsl    # Windows opt-in WSL Linux GCC/G++
  ```
- **MSVC (`vcvars64.bat`)**:
  ```cmd
  for %H in (lmnk_config.h lmnk_types.h lmnk_abi.h) do (
    cl.exe /nologo /Zs /std:c11 /TC /W4 /WX /wd4324 /utf-8 /Zc:preprocessor /Iinclude include\liminika\%H
    cl.exe /nologo /Zs /std:c++20 /TP /W4 /WX /wd4324 /permissive- /utf-8 /Zc:preprocessor /Iinclude include\liminika\%H
  )
  ```

---

## 7. Benchmarks, Fuzz Targets & 3-Layer CI

### Criterion Microbenchmarks

```bash
# Compile all benchmark harnesses without executing
cargo bench --locked --workspace --no-run

# Run via the unified runner (core affinity pinning, EcoQoS suppression, Markdown/JSON/HTML report)
python scripts/run_benchmarks.py --profile quick
python scripts/run_benchmarks.py --profile standard
```

### Continuous Fuzzing (`fuzz/`)

`fuzz/` is an isolated Cargo workspace defining four `libfuzzer-sys` targets under `fuzz/fuzz_targets/`:

- `lmnkc_container`: Untrusted `.lmnkc` binary container parsing (`LmnkContainerView::parse`).
- `lmnkp_package`: Untrusted `.lmnkp` Store ZIP archive parsing (`LmnkPackageView::parse`).
- `lmnk_dsl`: `.lmnk` declarative DSL lexer, parser, and semantic validator.
- `lmnk_timeline`: Dual-track `.lmnkc` timeline decoding and GOP seeking.

Run on Linux/macOS with nightly `cargo-fuzz`:

```bash
cd fuzz && cargo +nightly fuzz run lmnkc_container
```

### Three-Layer GitHub Actions CI (`.github/workflows/`)

- **Layer 1 (`ci.yml` — `license-ip-gate`)**: Mandatory on every PR (`cargo deny` + copyleft keyword scan).
- **Layer 2 (`ci.yml` — 10 path-filtered read-only jobs, `contents: read`)**: `hygiene-and-arch-check` (`xtask --fix --check`, version parity across all manifests/CMake/headers, `xtask --check`), `cpp-build-matrix` (Linux/macOS/Windows + ASan/UBSan), `rust-check-matrix` (3 OS + `wasm32` + AVX2/FMA + rustdoc + `candle_eval`), `miri` (7 targets), `msrv-check` (`1.100.0`), `dsl-validation` (including `pack --detach-local` E2E), `python-check`, `meta-citation-check`, and `docs-check` (`lychee --offline`).
- **Layer 3 (`autofix.yml` — standalone workflow)**: On-demand `cargo xtask --fix` runner committing to same-repo PR branches or uploading an `autofix.patch` artifact for external forks.
