# LiminiKa Agent & Contributor Guide

Repository map, hard invariants, and verification commands for LiminiKa.

## 1. Repository Map (3-Tier, 11-Crate Workspace)

External apps build on official adapters (`adapters/`), which ride on the domain-agnostic core runtime (`crates/`).
Live maps: [`ARCHITECTURE_MAP.md`](./docs/architecture/ARCHITECTURE_MAP.md) | [`VERIFICATION_MAP.md`](./docs/architecture/VERIFICATION_MAP.md).

### Core Runtime (`crates/` — 0 LLM/DB/network code)

- `crates/liminal` (`liminika-liminal`, Lv.0): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `Lacuna`, `Polarity`, `TemporalKind`, `TensionKind`, `Indivisible`, `Clearance`, `LogicalEpoch`, `PortObservation`, `BoundaryPulse`.
- `crates/kernel` (`liminika-kernel`, Lv.1): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `step_kernel()`, `ValidatedTopology`, `SpaceTopology`, `ResourceBound`, `StepBudget`, `EnergyTrace`, `ContactLens`, `lane_select`.
- `crates/core` (`liminika-core`, Lv.2): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `Aligned64`, CRC32, `vector_scale` (`compose_authorized`), `LMNK` v3 (`0x0000_0900`), `TraceBank`/`BoundBank`/`HorizonMap`.
- `crates/spec` (`liminika-spec`, Lv.3): `std`, `0 unsafe`/`float`/`fs`/deps, WASM — `.lmnk` parser, validator, `detach_local()`, canonical renderer.
- `crates/host` (`liminika-host`, Lv.3): `std`, `0 unsafe`/`fs`/`ext`, WASM — `DomainRuntime` + `DomainWholeView`, `TopologyAtlas`, `PageManager`, `ObserverIndex`, `MapTelemetryIndex`, `ResourceBroker` (`BrokerRecencyView`), `whole_view_dst`.
- `crates/store` (`liminika-store`, Lv.3): `std`, `0 unsafe`, sole 5 crypto crates (`blake3`/`ed25519-dalek`/`getrandom`/`sha2`/`zeroize`), path guard, `.lmnkl` v2 `LocalStateStore`, `.lmnkp`.
- `crates/cli` (`liminika-cli`, Lv.3): `std`, `0 unsafe`/direct ext/`0 LLM` (`check`/`pack`/`verify`/`inspect`/`keygen`).
- `crates/ffi` (`liminika-ffi`, Lv.3): `std`, `cdylib`+`staticlib`+`rlib`, `0 ext`/`alloc`/`float`/`void*` — 13-fn `0x0000_0900` C-ABI over `Lv.0..=Lv.2`.

### Official Adapters, Tooling & Isolated Workspaces

- `adapters/projection` (`liminika-projection`): `std`, `0 unsafe`/deps/`fs`, WASM, domain-agnostic — PCA, `NullCalibrationEnvelope`, SimHash, 2D Procrustes, Gram alignment.
- `adapters/llm` (`liminika-llm`): `std`, `0 unsafe`/direct ext, `default = ["runtime"]` + `prelude` (`LlmContourProjector`, `DeepRopeSteerer`, `PagedLlmRuntime` + `process_sidecar_turn`).
- `xtask/`: `std`, `0 unsafe`/`ext`/`0` ws deps — `envelope/`, `gates/`, `render/`, `scanner/`, `--fix`, `--audit-dead`, `--why-locus`, `ARCHITECTURE_MAP.md`, `VERIFICATION_MAP.md`, `EXCISION_MAP.md`.
- `ffi/`: C11/C++20 headers (`ffi/include/liminika/`), `CMakeLists.txt`, CTest smoke.
- `eval/candle_eval/`: Isolated local CPU/CUDA eval harnesses. `examples/spec/`: `.lmnk` blueprints. `fuzz/`: Isolated `cargo-fuzz` targets.

## 2. Hard Invariants (Enforced by `xtask` & CI)

- **Unsafe**: 10/11 crates forbid `unsafe`. Audited `unsafe` stays in `crates/ffi` (`#![deny(unsafe_code)]`, `#![deny(unsafe_op_in_unsafe_fn)]`, `// SAFETY:`, `catch_unwind`, `ptr.is_aligned()`, `0 void*`/`float`/`alloc`).
- **DAG & Purity**: `crates/*` never depend on `adapters/*`/`xtask` or use external-domain vocab; `crates/ffi` depends only on `crates/{liminal,kernel,core}` (0 reverse deps); `crates/{spec,host}` and `adapters/projection` keep `0 ext`/`0 std::fs` (incl. tests); 5 crypto crates stay in `crates/store`.
- **Constants, Floats & Frozen Archives**: Put structural constants in `invariants.rs`; keep `Lv.0..=Lv.2`/`spec`/`ffi` zero-float. Never touch `CITATION.cff`, `docs/paper/`, or `tests/fixtures/` (`0 B`).
- **Style**: Code `MIT OR Apache-2.0`, docs `CC BY 4.0`, `0` Copyleft (`deny.toml`). Ed2024, MSRV `1.100.0`, `resolver = "3"`, LF, `< 2,000` prod LOC/file, `<= 120` cols (`.rs`/`.lmnk`), `<= 100` (C/C++), `0 #[allow(clippy::...)]`, `0` raw CJK in source, 2-line path+SPDX headers (never Markdown), calm English (`README_ja.md`/`docs/paper/ja/` excepted).

## 3. Standard Verification Commands (`--locked`)

```bash
# 1. Hygiene, fmt, static envelope, C/C++ headers, supply chain
cargo fmt --all -- --check
cargo xtask --fix --check
cargo xtask --check --hotspots
cargo xtask --check-copyleft
cargo xtask --check-cpp
cargo test --locked -p xtask
cargo deny --locked check advisories bans licenses sources
cargo deny --locked --manifest-path eval/candle_eval/Cargo.toml --config eval/candle_eval/deny.toml check advisories bans licenses sources

# 2. 6-crate WASM build (unset RUSTFLAGS first)
for pkg in liminika-liminal liminika-kernel liminika-core; do
  cargo rustc --locked --target wasm32-unknown-unknown -p "$pkg" --no-default-features --lib --crate-type rlib -- -D warnings
done
for pkg in liminika-spec liminika-host liminika-projection; do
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

Maps: `cargo xtask --mermaid-workspace --output docs/architecture/ARCHITECTURE_MAP.md` & `--verification-map --output docs/architecture/VERIFICATION_MAP.md`.
Windows MSVC/PowerShell notes & `eval/candle_eval`: [`docs/guides/testing.md`](./docs/guides/testing.md).
