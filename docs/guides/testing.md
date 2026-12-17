# Testing & Verification

This document defines the complete local and CI verification matrix for LiminiKa. Examples use POSIX shell syntax; on Windows PowerShell 5.1, check `$LASTEXITCODE` explicitly, run MSVC/CMake commands inside `vcvars64.bat`, and remove `target\doc` before clean rustdoc runs.

---

## 1. Hygiene, Formatting, Dependency & License Audit

```bash
# Single-source LF & two-line SPDX header check (omit `--check` to auto-fix + format)
cargo xtask --fix --check

# Rust Edition 2024 formatting across root workspace, apps/liminika/llama, archive/eval/candle_eval, and fuzz
cargo fmt --all -- --check
cargo fmt --manifest-path apps/liminika/llama/Cargo.toml -- --check
cargo fmt --manifest-path archive/eval/candle_eval/Cargo.toml -- --check
rustfmt --edition 2024 --check fuzz/fuzz_targets/*.rs

# Lockfile integrity and permissive license / advisory / copyleft audit (all 3 lockfiles)
cargo metadata --format-version 1 --locked > /dev/null
cargo metadata --manifest-path apps/liminika/llama/Cargo.toml --format-version 1 --locked > /dev/null
cargo metadata --manifest-path archive/eval/candle_eval/Cargo.toml --format-version 1 --locked > /dev/null
cargo tree -d --locked
cargo deny --locked check advisories bans licenses sources
cargo deny --locked --manifest-path apps/liminika/llama/Cargo.toml --config apps/liminika/llama/deny.toml check advisories bans licenses sources
cargo deny --locked --manifest-path archive/eval/candle_eval/Cargo.toml --config archive/eval/candle_eval/deny.toml check advisories bans licenses sources
cargo xtask --check-copyleft
```

---

## 2. Static Verification Envelope (`cargo xtask`)

Zero-dependency `xtask` (`xtask/src/{envelope,gates,render,scanner}`) enforces structural, purity, and verification-envelope invariants across all 12 repository crates (11 root workspace + isolated `apps/liminika/llama`):

```bash
cargo xtask --ci-local --skip-deny
cargo xtask --check --hotspots
cargo xtask --check-copyleft
cargo xtask --audit-dead --with-rustc
cargo xtask --check-crate liminika-llama
cargo test --locked -p xtask
cargo xtask --mermaid-workspace --output docs/maps/ARCHITECTURE_MAP.md
cargo xtask --verification-map --output docs/maps/VERIFICATION_MAP.md
cargo xtask --excision-map --output docs/maps/EXCISION_MAP.md
```

`--check` enforces hard errors for:

- **12-crate unidirectional 3-role DAG (`Abstraction` / `Interpretation` / `Realization`)**: `crates/*` forbidden from depending on `adapters/*`, `bridges/*`, or `xtask`; `substrate/interpretation/ffi` restricted strictly to `crates/{liminal,kernel,core}` with zero reverse deps; `platform/fs` sole crate with external crypto crates; `adapters/projection` keeps `0` internal/external deps and domain-agnostic vocabulary; `adapters/llm` core (`--no-default-features`) isolated from `host`/`store`/`spec`; isolated `apps/liminika/llama` keeps `0` external crates.
- **Default-Deny capability & air-gap purity**: `std::net` confined to `apps/liminika/llama/src/transport.rs`; `std::fs` confined to `platform/fs` (`fs_io.rs`/`path_guard.rs`) and `apps/liminika/cli` (`substrate/interpretation/spec`, `substrate/interpretation/runtime`, `adapters/projection`, `adapters/llm`, and `apps/liminika/llama` contain zero `std::fs`); `declassify_constitution` and `NoRawStringInSecurityError` static confinement gates enforced across all crates.
- **Unsafe & FFI boundary**: All 11 non-FFI crates enforce `#![forbid(unsafe_code)]`; `substrate/interpretation/ffi` consolidates audited `unsafe` inside `ffi_ptr.rs` (capped at `19` blocks under `EA-03`) and enforces `#![deny(unsafe_code)]`, `#![deny(unsafe_op_in_unsafe_fn)]`, mandatory `// SAFETY:` comments, root `ffi_guard`/`catch_unwind`, `0 c_void`, and `0 float`.
- **Single-ledger constants & multi-domain purity**: `invariants.rs` raw numeric literal bans, zero floats in `Lv.0..=Lv.2` / `spec` / `ffi`, pure LUT `fn`-ban in `crc32_lut.rs`, `Clearance::mint_verified` confinement, and 5-category external-domain vocabulary purity across `crates/*`.
- **Verification Envelope integrity**: All **5/5 `ACTIVE` `Envelope Axioms`** (`EA-01..EA-05`) over cached `RustIr` in `RepoTree`, all 23 top-level `INVARIANT_OBLIGATIONS` (`INV-01..23 [slug]`) anchors verified (symbol existence, preceding `#[test]`, non-ignored status, fuzz targets, CTests, CI jobs), 3-layer Tombstone Gate (`EXC-01..32`), workspace-wide unauthorized `#[ignore]` / `#[cfg_attr(..., ignore)]` prohibition against `GLOBAL_IGNORE_ALLOWLIST`, complementary CI external-tool contracts (`EXTERNAL_TOOL_CONTRACTS`), case-insensitive copyleft prohibition, and positive-control mutation self-tests in `cargo test --locked -p xtask`.
- **File hygiene & live map parity**: `< 2,000` prod LOC/file, `<= 120` columns, pure LF, two-line file+SPDX headers, zero raw CJK in source files, and up-to-date [`docs/maps/ARCHITECTURE_MAP.md`](../maps/ARCHITECTURE_MAP.md), [`docs/maps/VERIFICATION_MAP.md`](../maps/VERIFICATION_MAP.md), and [`docs/maps/EXCISION_MAP.md`](../maps/EXCISION_MAP.md).

---

## 3. Core Targets (`#![no_std]` & 6-Crate `wasm32`), Clippy & Rustdoc

Unset `RUSTFLAGS` before `wasm32-unknown-unknown` builds so x86-64 target features do not leak:

```bash
# Strict #![no_std] host builds (Lv.0..=Lv.2)
cargo rustc --locked -p liminika-liminal --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked -p liminika-kernel --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked -p liminika-core --no-default-features --lib --crate-type rlib -- -D warnings

# 6-crate WebAssembly portability (liminal, kernel, core, spec, host, projection)
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-liminal --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-kernel --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-core --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-spec --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-runtime --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-projection --lib --crate-type rlib -- -D warnings

# Clippy (-D warnings) across default, all-features, minimal adapter, apps/liminika/llama, and eval
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo clippy --locked -p liminika-llm --no-default-features --all-targets -- -D warnings
cargo clippy --locked --manifest-path apps/liminika/llama/Cargo.toml --all-targets -- -D warnings
cargo clippy --locked --manifest-path archive/eval/candle_eval/Cargo.toml --all-targets -- -D warnings
cargo clippy --locked --manifest-path archive/eval/candle_eval/Cargo.toml --all-targets --features cuda -- -D warnings
cargo xtask --check-unix  # Linux x86_64-unknown-linux-gnu cross-target Clippy

# Clean rustdoc with warnings denied
rm -rf target/doc
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --workspace --all-features -j 1
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p liminika-llm --no-default-features -j 1
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --manifest-path apps/liminika/llama/Cargo.toml -j 1
```

---

## 4. Unit, Integration, Doc, Zero-Alloc & AVX2+FMA Suites

```bash
# Full workspace, minimal adapter, and apps/liminika/llama unit, integration, and doc tests
cargo test --locked --workspace --all-targets --all-features
cargo test --locked --workspace --doc --all-features
cargo test --locked -p liminika-llm --no-default-features
cargo test --locked --manifest-path apps/liminika/llama/Cargo.toml --all-targets
cargo test --locked --manifest-path apps/liminika/llama/Cargo.toml --doc

# Zero-heap-allocation proofs (0 calls / 0 B on kernel, core, and ffi)
cargo test --locked -p liminika-kernel --test zero_alloc
cargo test --locked -p liminika-core --test zero_alloc_and_bench
cargo test --locked -p liminika-ffi --test zero_alloc

# Dynamic Verification Envelope: whole-view deterministic simulation + 18-category Hit-Count Guard + ddmin shrinker
# (override seed/count with LMNK_DST_SEED / LMNK_DST_SEEDS; runs < 1 s in CI)
cargo test --locked -p liminika-runtime --test whole_view_dst

# AVX2 + FMA SIMD auto-vectorization check (x86_64; unset RUSTFLAGS immediately after)
RUSTFLAGS="-C target-feature=+avx2,+fma" \
  cargo clippy --locked -p liminika-kernel -p liminika-core --all-targets --all-features -- -D warnings
RUSTFLAGS="-C target-feature=+avx2,+fma" \
  cargo test --locked -p liminika-kernel -p liminika-core --lib --tests --all-features
```

---

## 5. Strict Provenance Miri (4 Crates, UB = 0)

Pinned nightly Miri validates strict pointer provenance and symbolic alignment strictly across the 4 low-level crates (`liminal`, `kernel`, `core`, `ffi`; `substrate/interpretation/runtime` DST runs under native `cargo test`, not Miri):

```bash
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-liminal --lib --tests
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-kernel --lib --tests
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-core --lib --tests
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-ffi --lib --tests
```

On Windows, if the global Miri sysroot cache is read-only or locked, set `MIRI_SYSROOT` to a workspace-local `target/miri-sysroot` and run `cargo +nightly-2026-11-20 miri setup` first. When invoking from `cmd.exe`, always quote the assignment (`set "MIRI_SYSROOT=<path>"`) so a trailing space before `&&` does not cause `os error 3`.

---

## 6. Native C11 / C++20 CTest & Header Self-Containment (`ffi/`)

```bash
# 1. Build liminika-ffi static/shared libraries
cargo build --locked --release -p liminika-ffi

# 2. Configure, build, and test C11 minimal_kernel_example + C++20 test_c_abi_smoke
cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error

# 3. Strict C11/C++20 header self-containment & clang-format check
cargo xtask --check-cpp        # Native Clang/GCC
cargo xtask --check-cpp=wsl    # Windows opt-in WSL Linux GCC/G++
```

On Linux, CI additionally builds and runs CTest with `-fsanitize=address,undefined -fno-omit-frame-pointer`. On Windows MSVC (`vcvars64.bat`), each header under `ffi/include/liminika/` (`lmnk_config.h`, `lmnk_types.h`, `lmnk_abi.h`) is verified cleanly with `/std:c11 /TC /W4 /WX` and `/std:c++20 /TP /W4 /WX /permissive-`. See [`docs/specs/c_abi_spec.md`](../specs/c_abi_spec.md) for the full C-ABI contract.

---

## 7. Spec Validation E2E, Fuzz Targets & 3-Layer CI

### Spec & Package CLI E2E (`examples/spec/`)

Mirrors the `spec-validation` CI job across all tracked `.lmnk` files:

```bash
for f in examples/spec/*.lmnk; do
  cargo run --locked -p liminika-cli -- check "$f"
  cargo run --locked -p liminika-cli -- inspect "$f" --mermaid | grep -q '^flowchart TD$'
done
```

### Continuous Fuzzing (`fuzz/`)

`fuzz/` is an isolated Cargo workspace defining seven `libfuzzer-sys` targets under `fuzz/fuzz_targets/`:

- `lmnk_spec`: `.lmnk` lexer, parser, validator, `detach_local()`, canonical renderer, `compile_spec_to_blueprint()`, and `TopologyGraph::from_blueprint()`.
- `lmnkc_container`: Untrusted `LMNK` Container v3 (`0x0000_0900`) binary container parsing (`ContainerView::parse`).
- `lmnkl_state`: Untrusted `.lmnkl` dormant state decoding and 4-section epoch parity checks.
- `lmnkp_package`: Untrusted `.lmnkp` Store-ZIP parsing and three-stage validation check.
- `kernel_taint_diff`: Differential `Lv.1` kernel taint & confinement verification against an independent naive set model (`INV-08`).
- `ffi_abi_diff`: Differential `0x0000_0900` 13-export C-ABI parity verification against safe Rust (`INV-17`).
- `bridge_llama_parser`: Untrusted HTTP/1.1 + SSE + JSON stream parsing for `apps/liminika/llama`.

Run on Linux/macOS with nightly `cargo-fuzz`:

```bash
cd fuzz && cargo +nightly fuzz run lmnkc_container
```

### Three-Layer GitHub Actions CI (`.github/workflows/`)

- **Layer 1 (`ci.yml` — `license-ip-gate`)**: Mandatory on every PR (frozen archive path diff gate for `CITATION.cff` / `docs/paper/` / `archive/fixtures/`, fail-closed `cargo deny --locked` across root `deny.toml`, isolated `apps/liminika/llama/deny.toml`, and isolated `archive/eval/candle_eval/deny.toml`, and `cargo run --locked -p xtask -- --check-copyleft`).
- **Layer 2 (`ci.yml` — path-filtered read-only jobs, `contents: read`)**: `hygiene-and-arch-check` (git index LF check, `xtask --fix --check`, dynamic workspace + `apps/liminika/llama` + `archive/eval/candle_eval` + `fuzz` + `ffi/` version parity, `xtask --check`, and `cargo test --locked -p xtask`), `cpp-build-matrix` (Linux/macOS/Windows on `liminika-ffi` + `ffi/` + Linux ASan/UBSan), `rust-check-matrix` (3 OS + 6-crate `wasm32` + `liminika-llm --no-default-features` + `apps/liminika/llama` fmt/clippy/test/doc + AVX2/FMA + rustdoc + `archive/eval/candle_eval` clippy & offline tests + Linux `fuzz/` compile check), `miri` (4 crates), `msrv-check` (`1.100.0` incl. `liminika-llm --no-default-features` and `apps/liminika/llama`), `spec-validation` (`examples/spec/`, BLAKE3 default + SHA-256 compat + Ed25519), `python-check`, `meta-citation-check`, and `docs-check` (`lychee --offline` across `**/*.md` and `.github/SECURITY.md`).
- **Layer 3 (`autofix.yml` — standalone workflow)**: On-demand `cargo xtask --fix` + `ARCHITECTURE_MAP.md` refresh committing directly for same-repo branches or uploading an `autofix.patch` artifact for external forks.
- **Supply-Chain Pinning**: Every third-party GitHub Action across `.github/workflows/` is pinned to an immutable 40-character commit SHA (with version tag comments); when upgrading an action, update it to a verified full commit SHA rather than a mutable tag.
