# LiminiKa Agent & Contributor Guide

Repository map, hard invariants, and verification commands for LiminiKa.

## 1. Repository Map (3-Tier, 10-Crate Workspace)

External apps build on official adapters (`adapters/`), which ride on the domain-agnostic core runtime (`crates/`).
Live DAG & inventory: [`docs/architecture/ARCHITECTURE_MAP.md`](./docs/architecture/ARCHITECTURE_MAP.md).

### Core Runtime (`crates/` — 0 LLM/DB/network code)

- `crates/liminal` (`liminika-liminal`, Lv.0): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `Lacuna`, `Polarity`, `TemporalKind`, `TensionKind`, `Indivisible`, `Clearance`, `LogicalEpoch`, `PortObservation`, `BoundaryPulse`.
- `crates/kernel` (`liminika-kernel`, Lv.1): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `step_kernel()`, `SpaceTopology`, `ResourceBound`, `StepBudget`, `EnergyTrace`, `ContactLens`.
- `crates/core` (`liminika-core`, Lv.2): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `Aligned64`, CRC32, `compose_signed_slots_16x64`/`compose_authorized`, `LMNK` `0x0000_0700`, `TraceBank`/`BoundBank`/`HorizonMap`.
- `crates/spec` (`liminika-spec`, Lv.3): `std`, `0 unsafe`/`float`/`fs`/deps, WASM — `.lmnk` parser, validator, `detach_local()`, canonical renderer.
- `crates/host` (`liminika-host`, Lv.3): `std`, `0 unsafe`/`fs`/`ext`, WASM — single-gateway `DomainRuntime`, `TopologyAtlas`, `DynamicSpaceTable`, `PageManager`, `ObserverIndex`, `MapTelemetryIndex`, `ResourceBroker`.
- `crates/store` (`liminika-store`, Lv.3): `std`, `0 unsafe`, sole crate w/ 5 audited crypto crates (`blake3`/`ed25519-dalek`/`getrandom`/`sha2`/`zeroize`), path guard, `.lmnkl` v2 `LocalStateStore`, `.lmnkp`.
- `crates/cli` (`liminika-cli`, Lv.3): `std`, `0 unsafe`/direct ext/`0 LLM` (`check`/`pack`/`verify`/`inspect`/`keygen`).
- `crates/ffi` (`liminika-ffi`, Lv.3): `std`, `cdylib`+`staticlib`+`rlib`, `0 ext`/`alloc`/`float`/`void*` — independent 14-fn `0x0000_0800` C-ABI over `Lv.0..=Lv.2` (`state_banks.rs`, `kernel.rs`, `compose.rs`, `container.rs`).

### Official Adapters, Tooling & Isolated Workspaces

- `adapters/llm` (`liminika-llm`): `std`, `0 unsafe`/direct ext, `default = ["runtime"]` + `prelude` (`LlmContourProjector`/`DeepRopeSteerer`/`PagedLlmRuntime`/`SlotMatchConfig`).
- `xtask/`: `std`, `0 unsafe`/`ext` — `gates/{mod,dag,purity,mermaid}.rs`, `--fix`, `--check-cpp`, `ARCHITECTURE_MAP.md`.
- `ffi/`: C11/C++20 headers (`ffi/include/liminika/`), `CMakeLists.txt`, CTest smoke.
- `eval/candle_eval/`: Isolated Cargo workspace for local CPU/CUDA eval harnesses.
- `examples/spec/`: Canonical `.lmnk` blueprints.
- `fuzz/`: Isolated `cargo-fuzz` workspace (`lmnk_spec`, `lmnkc_container`, `lmnkl_state`, `lmnkp_package`).

## 2. Hard Invariants (Enforced by `xtask` & CI)

- **Unsafe**: 9 non-FFI crates forbid `unsafe`. Audited `unsafe` stays in `crates/ffi` (`#![deny(unsafe_code)]`, `#![deny(unsafe_op_in_unsafe_fn)]`, `// SAFETY:`, `catch_unwind`, `ptr.is_aligned()`, `0 void*`/`float`/`alloc`).
- **DAG & Purity**:
  - `crates/*` never depend on `adapters/*` or contain LLM vocabulary.
  - `crates/ffi` depends only on `crates/{liminal,kernel,core}` (0 reverse deps).
  - `crates/spec` and `crates/host` remain `0 ext` and `0 std::fs` (including tests).
  - Audited crypto/RNG/zeroize stays strictly in `crates/store`.
- **Constants & Floats**: Put structural/framing constants in `invariants.rs`; keep `Lv.0..=Lv.2`, `spec`, and `ffi` zero-float.
- **Frozen Archives (0 B Untouched)**: Never modify `CITATION.cff`, `docs/paper/`, or `tests/fixtures/`.
- **Licensing & Style**: Code `MIT OR Apache-2.0`; docs `CC BY 4.0`; 0 Copyleft (`deny.toml`). Edition 2024, MSRV `1.100.0`, `resolver = "3"`, pure LF, `< 2,000` prod LOC/file, `<= 120` cols (`.rs`/`.lmnk`), `<= 100` cols (C/C++), 0 `#[allow(clippy::...)]`, 0 raw CJK in source, 2-line path+SPDX headers on source/config only (never Markdown), calm technical English (`README_ja.md`, `docs/paper/ja/` excepted).

## 3. Standard Verification Commands (`--locked`)

```bash
# 1. Hygiene, fmt, architecture DAG, C/C++ headers, supply chain
cargo fmt --all -- --check
cargo xtask --fix --check
cargo xtask --check --hotspots
cargo xtask --check-cpp
cargo deny check advisories bans licenses sources

# 2. 5-crate WASM build (unset RUSTFLAGS first)
for pkg in liminika-liminal liminika-kernel liminika-core; do
  cargo rustc --locked --target wasm32-unknown-unknown -p "$pkg" --no-default-features --lib --crate-type rlib -- -D warnings
done
for pkg in liminika-spec liminika-host; do
  cargo rustc --locked --target wasm32-unknown-unknown -p "$pkg" --lib --crate-type rlib -- -D warnings
done

# 3. Clippy, clean rustdoc, and test suites
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo clippy --locked -p liminika-llm --no-default-features --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --workspace --all-features
cargo test --locked --workspace --all-targets --all-features
cargo test --locked --workspace --doc --all-features
cargo test --locked -p liminika-llm --no-default-features

# 4. Strict Provenance Miri (4 crates) and native C11/C++20 CTest
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-liminal -p liminika-kernel -p liminika-core -p liminika-ffi --lib --tests
cargo build --locked --release -p liminika-ffi
cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

Regenerate map: `cargo xtask --mermaid-workspace --output docs/architecture/ARCHITECTURE_MAP.md`.
Windows MSVC/PowerShell notes & `eval/candle_eval`: [`docs/guides/testing.md`](./docs/guides/testing.md).
