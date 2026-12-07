# LiminiKa Agent & Contributor Guide

Repository map, hard invariants, and verification commands for LiminiKa (`v0.8.0`).

## 1. Repository Map (3-Tier, 10-Crate Workspace)

External applications build on official minimal adapters (`adapters/`), which build on a domain-agnostic core runtime (`crates/`).
Live DAG and crate inventory: [`docs/architecture/ARCHITECTURE_MAP.md`](./docs/architecture/ARCHITECTURE_MAP.md).

### Core Runtime (`crates/` — 0 LLM/DB/network code)

- `crates/liminal` (`liminika-liminal`, Lv.0): `#![no_std]`, `0 unsafe`, `0 float`, WASM, `0 ext`.
  `Lacuna`, `Polarity`, `TemporalKind`, `TensionKind`, `Indivisible`, `Clearance`, `LogicalEpoch`, `PortObservation`, `BoundaryPulse`.
- `crates/kernel` (`liminika-kernel`, Lv.1): `#![no_std]`, `0 unsafe`, `0 float`, WASM, `0 ext`.
  Single-path `step_kernel()`, `SpaceTopology`, `ResourceBound`, `StepBudget`, `EnergyTrace`, `ContactLens`.
- `crates/core` (`liminika-core`, Lv.2): `#![no_std]`, `0 unsafe`, `0 float`, WASM, `0 ext`.
  `Aligned64`, CRC32, `compose_signed_slots_16x64`/`compose_authorized`, `LMNK` `0x0000_0700` codec, `TraceBank`, `BoundBank`, `HorizonMap`.
- `crates/spec` (`liminika-spec`, Lv.3): `std`, `0 unsafe`, `0 float`, `0 fs`, WASM, `0` internal/ext deps.
  Structure-only `.lmnk` parser, validator, `detach_local()`, canonical renderer.
- `crates/host` (`liminika-host`, Lv.3): `std`, `0 unsafe`, `0 fs`, WASM, `0 ext`.
  `DomainRuntime`, `TopologyAtlas`, `DynamicSpaceTable`, `PageManager`, `ObserverIndex`, `MapTelemetryIndex`, `ResourceBroker`.
- `crates/store` (`liminika-store`, Lv.3): `std`, `0 unsafe`, sole crate with 5 audited crypto crates.
  `blake3`/`ed25519-dalek`/`getrandom`/`sha2`/`zeroize`, path guard, `.lmnkl` v2 `LocalStateStore`, `.lmnkp`.
- `crates/cli` (`liminika-cli`, Lv.3): `std`, `0 unsafe`, `0` direct ext, `0 LLM` (`check`/`pack`/`verify`/`inspect`/`keygen`).
- `crates/ffi` (`liminika-ffi`, Lv.3): `std`, `cdylib`+`staticlib`+`rlib`, `0 ext`, `0 alloc`, `0 float`, `0 void*`.
  Minimal 14-fn `0x0000_0800` C-ABI strictly over `Lv.0..=Lv.2`.

### Official Adapters, Tooling & Isolated Workspaces

- `adapters/llm` (`liminika-llm`): `std`, `0 unsafe`, `0` direct ext, `default = ["runtime"]` + `prelude` (`LlmContourProjector`/`DeepRopeSteerer`/`PagedLlmRuntime`).
- `xtask/`: `std`, `0 unsafe`, `0 ext` — DAG/purity gates, `--fix`, `--check-cpp`, `ARCHITECTURE_MAP.md`.
- `ffi/`: C11/C++20 headers (`ffi/include/liminika/`), `CMakeLists.txt`, CTest smoke.
- `eval/candle_eval/`: Isolated Cargo workspace for local CPU/CUDA eval harnesses.
- `examples/spec/`: Canonical `.lmnk` blueprints.
- `fuzz/`: Isolated `cargo-fuzz` workspace (`lmnk_spec`, `lmnkc_container`, `lmnkl_state`, `lmnkp_package`).

## 2. Hard Invariants (Enforced by `xtask` & CI)

- **Unsafe Boundary**: 9 non-FFI crates forbid `unsafe`. Audited `unsafe` stays in `crates/ffi` (`#![deny(unsafe_code)]`, `#![deny(unsafe_op_in_unsafe_fn)]`, `// SAFETY:`, `catch_unwind`, `ptr.is_aligned()`, `0 void*`/`float`/`alloc`).
- **Unidirectional DAG & Purity**:
  - `crates/*` must never depend on `adapters/*` or contain LLM vocabulary.
  - `crates/ffi` depends only on `crates/{liminal,kernel,core}` with zero reverse deps.
  - `crates/spec` and `crates/host` remain `0 ext` and `0 std::fs` (including tests).
  - Never add custom crypto, RNG, or zeroization; audited crypto stays in `crates/store`.
- **Single-Ledger Constants**: Put structural and framing constants in `invariants.rs`; keep `Lv.0..=Lv.2`, `spec`, and `ffi` zero-float.
- **Frozen Archives (0-Byte Untouched)**: Never modify `CITATION.cff`, `docs/paper/`, or `tests/fixtures/`.
- **Licensing & Style**:
  - Code: `MIT OR Apache-2.0`; docs: `CC BY 4.0`; zero Copyleft (`deny.toml`).
  - Edition 2024, MSRV `1.100.0`, `resolver = "3"`, pure LF, `< 2,000` prod LOC/file, `<= 120` cols (`.rs`/`.lmnk`), `<= 100` cols (C/C++), zero `#[allow(clippy::...)]`, zero raw CJK in source files.
  - Two-line file-path + SPDX headers on source/config files only (never on Markdown).
  - Calm technical English in code, comments, commits, and docs (`README_ja.md`, `docs/paper/ja/` excepted).

## 3. Standard Verification Commands (`--locked`)

```bash
# 1. Hygiene, formatting, architecture DAG, and C/C++ headers
cargo fmt --all -- --check
cargo xtask --fix --check
cargo xtask --check --hotspots
cargo xtask --check-cpp

# 2. Dependency & license audit
cargo deny check advisories bans licenses sources

# 3. 5-crate WebAssembly build (unset RUSTFLAGS first)
for pkg in liminika-liminal liminika-kernel liminika-core; do
  cargo rustc --locked --target wasm32-unknown-unknown -p "$pkg" --no-default-features --lib --crate-type rlib -- -D warnings
done
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-spec --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-host --lib --crate-type rlib -- -D warnings

# 4. Clippy, clean rustdoc, and test suites
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo clippy --locked -p liminika-llm --no-default-features --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --workspace --all-features
cargo test --locked --workspace --all-targets --all-features
cargo test --locked --workspace --doc --all-features
cargo test --locked -p liminika-llm --no-default-features

# 5. Strict Provenance Miri (4 crates) and native C11/C++20 CTest
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-liminal -p liminika-kernel -p liminika-core -p liminika-ffi --lib --tests
cargo build --locked --release -p liminika-ffi
cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

Regenerate the workspace map after structural changes:
`cargo xtask --mermaid-workspace --output docs/architecture/ARCHITECTURE_MAP.md`.
See [`docs/guides/testing.md`](./docs/guides/testing.md) for Windows MSVC/PowerShell notes and `eval/candle_eval` checks.
