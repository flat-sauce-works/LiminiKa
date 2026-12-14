# LiminiKa Agent & Contributor Guide

Repository map, hard invariants, and verification commands for LiminiKa.

## 1. Repository Map (3-Role, 12-Crate Topology: 11 Root + `bridges/llama`)

Apps build on `bridges/` (`Realization`) & `adapters/` (`Interpretation`) over `crates/` (`Abstraction`).
Maps: [`ARCHITECTURE_MAP.md`](./docs/architecture/ARCHITECTURE_MAP.md) | [`VERIFICATION_MAP.md`](./docs/architecture/VERIFICATION_MAP.md) | [`EXCISION_MAP.md`](./docs/architecture/EXCISION_MAP.md).

### Core (`crates/`, `0` LLM/DB/net)

- `liminal` (`Lv.0`): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `Lacuna`, `Polarity`, `TemporalKind`, `TensionKind`, `Unclassified`, `Clearance`, `LogicalEpoch`, `PortObservation`, `BoundaryPulse`, `scrub_bytes_in_place`.
- `kernel` (`Lv.1`): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `step_kernel`, `ValidatedTopology`, `SpaceTopology`, `ResourceBound`, `StepBudget`, `EnergyTrace`, `ContactLens`, `lane_select`.
- `core` (`Lv.2`): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `Aligned64`, CRC32, `vector_scale`, `LMNK` v3 (`0x0000_0900`), `TraceBank`/`BoundBank`/`PendingMap`.
- `spec` (`Lv.3`): `std`, `0 unsafe`/`float`/`fs`/`net`/deps, WASM — `.lmnk` parser, validator, `detach_local`, renderer.
- `host` (`Lv.3`): `std`, `0 unsafe`/`fs`/`net`/`ext`, WASM — `DomainRuntime`, `DomainWholeView`, `TopologyAtlas`, `PageManager`, `ObserverIndex` (`deviation_window_bits`), `MapTelemetryIndex` (`BoundaryStrain`), `OverlayPool` (`EphemeralOverlay`), `ResourceBroker`, `whole_view_dst`.
- `store` (`Lv.3`): `std`, `0 unsafe`/`net`, sole 5 crypto crates (`blake3`/`ed25519-dalek`/`getrandom`/`sha2`/`zeroize`), path guard, `.lmnkl` v2, `.lmnkp`.
- `cli` (`Lv.3`): `std`, `0 unsafe`/direct ext/`0 LLM` (`check`/`pack`/`verify [--simulate]`/`inspect`/`keygen`/`init`).
- `ffi` (`Lv.3`): `std`, `cdylib`+`staticlib`+`rlib`, `0 ext`/`alloc`/`float`/`void*` — 13-fn `0x0000_0900` C-ABI (`ffi_ptr.rs`, `19` `unsafe` blocks).

### Adapters, Bridges, Tooling & Isolated Workspaces

- `adapters/projection`: `std`, `0 unsafe`/deps/`fs`/`net`, WASM — PCA, `NullCalibrationEnvelope`, SimHash, Procrustes, Gram alignment.
- `adapters/llm`: `std`, `0 unsafe`/`net`/direct ext (`slot_cache.rs` sole `std::fs`), `default = ["runtime"]` — `LlmContourProjector`, `DeepRopeSteerer`, `PagedLlmRuntime`, `EventSink`, `ConfinedText`, `StreamSketcher`, `BoundaryBudgetPacker`.
- `bridges/llama` (isolated): `std`, `0 unsafe`/`0` ext deps (`transport.rs` sole `std::net`) — HTTP/1.1+SSE+JSON, 3-stage `StreamArbiter`, KV taint latch.
- `xtask/` (`Envelope`): `std`, `0 unsafe`/`ext`/`0` ws deps — `envelope/` (`Envelope Axioms` `M1`/`M3a`/`M4`, `INV-01..23`, `EXC-01..31`), `gates/`, `render/`, `scanner/` (`rust_ir.rs`), `--ci-local`, `--fix`, `--audit-dead`, `--why-locus`.
- `ffi/`: C11/C++20 + CTest. `eval/candle_eval/`: Isolated CPU/CUDA lab. `examples/spec/`: `.lmnk`. `fuzz/`: 7 targets.

## 2. Hard Invariants (Enforced by `xtask` & CI)

- **Unsafe**: 11/12 crates forbid `unsafe`; audited `unsafe` stays in `crates/ffi` (`ffi_ptr.rs`, `<= 19` blocks, `deny(unsafe_code)`, `deny(unsafe_op_in_unsafe_fn)`, `// SAFETY:`, `catch_unwind`, `ptr.is_aligned()`, `0 void*`/`float`/`alloc`).
- **DAG, Roles & Air-Gap**: `crates/` has 0 deps on `adapters/`/`bridges/`/`xtask` and 0 domain vocab; `crates/ffi` has 0 reverse deps; `std::net` stays in `bridges/llama/src/transport.rs`; `std::fs` stays in `store`/`cli`/`slot_cache.rs`; 5 crypto crates stay in `crates/store`.
- **Host Cold-Path Adaptation**: `deviation_window_bits`, two-plane `BoundaryStrain`, and `local_only` `EphemeralOverlay` (`INV-23`) stay in `crates/host` (`0 B` diff on `Lv.0..=Lv.2`/C-ABI `0x0000_0900`).
- **Constants, Floats & Frozen Paths**: Constants in `invariants.rs`; `Lv.0..=Lv.2`/`spec`/`ffi` zero-float. Frozen (`0 B`): `CITATION.cff`, `docs/paper/`, `tests/fixtures/`.
- **Style**: Code `MIT OR Apache-2.0`, docs `CC BY 4.0`, `0` Copyleft. Ed2024, MSRV `1.100.0`, `resolver = "3"`, LF, `< 2,000` LOC/file, `<= 120` cols (`.rs`/`.lmnk`), `<= 100` (C/C++), `0 #[allow(clippy::...)]`, `0` raw CJK in source, 2-line path+SPDX headers (never `.md`), neutral English (`README_ja.md`/`docs/paper/ja/` excepted).

## 3. Standard Verification Commands (`--locked`)

```bash
# 1. Local CI (WASM/Clippy/doc/maps/tests), C/C++ check, dead audit, supply chain (3 lockfiles)
cargo xtask --ci-local --skip-deny && cargo xtask --check-cpp && cargo xtask --audit-dead --with-rustc
cargo deny --locked check advisories bans licenses sources
cargo deny --locked --manifest-path bridges/llama/Cargo.toml --config bridges/llama/deny.toml check advisories bans licenses sources
cargo deny --locked --manifest-path eval/candle_eval/Cargo.toml --config eval/candle_eval/deny.toml check advisories bans licenses sources

# 2. Clippy, rustdoc & tests (root + bridges/llama)
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo clippy --locked --manifest-path bridges/llama/Cargo.toml --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --workspace --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --manifest-path bridges/llama/Cargo.toml
cargo test --locked --workspace --all-targets --all-features && cargo test --locked --workspace --doc --all-features
cargo test --locked --manifest-path bridges/llama/Cargo.toml --all-targets && cargo test --locked --manifest-path bridges/llama/Cargo.toml --doc

# 3. Strict Provenance Miri (4 crates) & C11/C++20 CTest
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" cargo +nightly-2026-11-20 miri test --locked -p liminika-liminal -p liminika-kernel -p liminika-core -p liminika-ffi --lib --tests
cargo build --locked --release -p liminika-ffi && cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release && ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

Maps: `--mermaid-workspace`, `--verification-map`, `--excision-map`. Windows/WASM/eval: [`docs/guides/testing.md`](./docs/guides/testing.md).
