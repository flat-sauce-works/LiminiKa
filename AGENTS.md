# LiminiKa Agent & Contributor Guide

Pointer-driven repository map, permanent principles, hard invariants, and verification entrypoints.
Consult generated SSOT maps instead of hardcoding counts:
[`ARCHITECTURE_MAP.md`](./docs/architecture/ARCHITECTURE_MAP.md) |
[`VERIFICATION_MAP.md`](./docs/architecture/VERIFICATION_MAP.md) |
[`EXCISION_MAP.md`](./docs/architecture/EXCISION_MAP.md) |
[`c_abi_spec.md`](./docs/specs/c_abi_spec.md) |
[`container_spec.md`](./docs/specs/container_spec.md) |
[`lmnk_spec.md`](./docs/specs/lmnk_spec.md) |
[`docs/guides/testing.md`](./docs/guides/testing.md).

## 1. Repository Map (Three-Role Topology Governed by `Envelope`)

Applications build on `bridges/` (`Realization`) and `adapters/` (`Interpretation`) over `crates/` (`Abstraction`).
Crate specs, allowlists, and `Envelope Axioms` live in [`xtask/src/envelope/`](./xtask/src/envelope/mod.rs).

### Core Runtime (`crates/`, Domain-Agnostic Abstraction, `0` LLM/DB/Net)

- `crates/liminal` (`Lv.0`): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `Lacuna`, `Clearance`, `BoundaryPulse`, `scrub_bytes_in_place`, wire SSOT [`invariants.rs`](./crates/liminal/src/invariants.rs).
- `crates/kernel` (`Lv.1`): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `step_kernel`, `ValidatedTopology`, `ContactLens`, `lane_select`.
- `crates/core` (`Lv.2`): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `Aligned64`, CRC32, `vector_scale`, `LMNK` v3 (`0x0000_0900`), `TraceBank`/`BoundBank`/`PendingMap`.
- `crates/spec` (`Lv.3`): `std`, `0 unsafe`/`float`/`fs`/`net`/deps, WASM — `.lmnk` parser, validator, `detach_local`, renderer.
- `crates/host` (`Lv.3`): `std`, `0 unsafe`/`fs`/`net`/`ext`, WASM — `DomainRuntime`, `DomainWholeView`, `TopologyAtlas`, `PageManager`, `ObserverIndex`, `MapTelemetryIndex`, `OverlayPool`, `ResourceBroker`, `whole_view_dst`.
- `crates/store` (`Lv.3`): `std`, `0 unsafe`/`net`, sole 5 crypto crates (`blake3`/`ed25519-dalek`/`getrandom`/`sha2`/`zeroize`), `Rank 2` thin shells `fs_io.rs`/`path_guard.rs`, `.lmnkl`/`.lmnkp`.
- `crates/cli` (`Lv.3`): `std`, `0 unsafe`/direct ext/`0 LLM` — `check`/`pack`/`verify [--simulate]`/`inspect`/`keygen`/`init`.
- `crates/ffi` (`Lv.3`): `std`, `cdylib`+`staticlib`+`rlib`, `0 ext`/`alloc`/`float`/`void*` — C-ABI `0x0000_0900` over `Lv.0..=Lv.2` ([`ffi_ptr.rs`](./crates/ffi/src/ffi_ptr.rs)).

### Adapters, Bridges, Envelope & Support Surfaces

- `adapters/projection`: `std`, `0 unsafe`/deps/`fs`/`net`, WASM — PCA, `NullCalibrationEnvelope`, SimHash, Procrustes, Gram alignment.
- `adapters/llm`: `std`, `0 unsafe`/`net`/`fs`/direct ext, `default = ["runtime"]` — `PagedLlmRuntime`, `EventSink`, `ConfinedText`, `StreamSketcher`, `BoundaryBudgetPacker`.
- `bridges/llama` (isolated): `std`, `0 unsafe`, `0` ext deps (`transport.rs` sole `std::net`, `0 std::fs`) — HTTP/1.1+SSE+JSON, `ConfinedAuthToken`, `StreamArbiter`, KV taint latch.
- `xtask/` (`Envelope`): `std`, `0 unsafe`/`ext`/`0` ws deps — [`envelope/`](./xtask/src/envelope/mod.rs) (`EA-01..EA-05` in [`axioms.rs`](./xtask/src/envelope/axioms.rs)), cached [`RustIr`](./xtask/src/scanner/rust_ir.rs) in `RepoTree`, `gates/`, `render/`.
- `ffi/`: C11/C++20 + CTest. `eval/candle_eval/`: isolated GPU lab. `examples/spec/`: `.lmnk`. `fuzz/`: libFuzzer targets (never track `fuzz/Cargo.lock`).

## 2. Permanent Principles & Hard Invariants (Enforced by `xtask` & CI)

- **Accuracy-First & Telemetry Priority**: Only accuracy/fidelity (parity, confinement, fail-closed integrity) is hardcoded; physical ranks derive dynamically from `BoundBank`, anonymous `AxisId`, and `ResourceBroker`.
- **Security-Hole-First Root-Cause Probe Law**: Treat every security defect (parsers, ZIP/HTTP/JSON, OS paths/symlinks/ACLs/process, crypto, non-finite math/OOM/rollback, supply chain, `Envelope` bypasses) as a Root-Cause Probe exposing missing type boundaries and domino general bugs; close the class via type boundaries and `Envelope Axioms`.
- **OS-Independent Core vs. Rank 2 Thin Shells**: Pure validation (`crates/spec`, `crates/host/src/path_policy.rs`, `crates/store` codecs) uses `0 #[cfg]` OS branches across Linux/macOS/Windows/WASM; OS syscalls, reparse checks, and ACLs stay in `crates/store/src/{fs_io,path_guard}.rs` and `bridges/llama/src/transport.rs`.
- **Unsafe, Capabilities & Air-Gap**: Non-FFI crates forbid `unsafe`; audited `unsafe` stays in `crates/ffi` under `Envelope Axioms` (`ffi_ptr.rs`, root `ffi_guard`/`catch_unwind`, `deny(unsafe_code)`, `deny(unsafe_op_in_unsafe_fn)`, `// SAFETY:`, `0 void*`/`float`/`alloc`). `crates/` has `0` deps on `adapters/`/`bridges/`/`xtask` and `0` domain vocab; `crates/ffi` has `0` reverse deps; `build.rs` and `[package].build` are forbidden in System crates; `std::{net,fs,os,env,process}` and clocks follow Default-Deny allowlists in `xtask/src/envelope/`.
- **Confinement, Cold-Path & Frozen**: Keep `ConfinedText`, `declassify_constitution`, `NoRawStringInSecurityError`, and host cold-path (`effective_deviation_window`, `BoundaryStrain`, `EphemeralOverlay`) off `Lv.0..=Lv.2` and C-ABI `0x0000_0900`. Frozen (`0 B`): `CITATION.cff`, `docs/paper/`, `tests/fixtures/`, `docs/architecture/benchmarks.md`, `startup_prior_probes.txt`. Run `--why-locus` before restoring excised symbols.
- **Style & Licensing**: Code `MIT OR Apache-2.0`, docs `CC BY 4.0`, `0` Copyleft. Ed2024, MSRV `1.100.0`, `resolver = "3"`, LF, `< 2,000` LOC/file, `<= 120` cols (`.rs`/`.lmnk`), `<= 100` (C/C++), `0 #[allow(clippy::...)]`, `0` raw CJK in source, 2-line path+SPDX headers (never `.md`), neutral English, `AGENTS.md <= 8,192 B`.

## 3. Standard Verification Commands (`--locked`)

```bash
# 1. Local CI, C/C++, Unix, dead audit, targeted check, excision lookup, supply chain (3 lockfiles)
cargo xtask --ci-local --skip-deny && cargo xtask --check-cpp && cargo xtask --check-unix && cargo xtask --audit-dead --with-rustc
cargo xtask --check-crate <crate_name> && cargo xtask --why-locus <query>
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

# 3. Strict Provenance Miri (toolchain pinned in .github/workflows/ci.yml) & C11/C++20 CTest
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" cargo +nightly miri test --locked -p liminika-liminal -p liminika-kernel -p liminika-core -p liminika-ffi --lib --tests
cargo build --locked --release -p liminika-ffi && cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release && ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

Maps: `--mermaid-workspace`, `--verification-map`, `--excision-map`. Windows/WASM/eval: [`docs/guides/testing.md`](./docs/guides/testing.md).
