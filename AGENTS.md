# LiminiKa Agent & Contributor Guide

Pointer-driven map, invariants, and verification entrypoints (consult SSOT maps rather than hardcoding counts):
[`ARCHITECTURE_MAP.md`](./docs/maps/ARCHITECTURE_MAP.md) |
[`VERIFICATION_MAP.md`](./docs/maps/VERIFICATION_MAP.md) |
[`BOUNDARY_CELL_MAP.md`](./docs/maps/BOUNDARY_CELL_MAP.md) |
[`EXCISION_MAP.md`](./docs/maps/EXCISION_MAP.md) |
[`c_abi_spec.md`](./docs/specs/c_abi_spec.md) |
[`container_spec.md`](./docs/specs/container_spec.md) |
[`lmnk_spec.md`](./docs/specs/lmnk_spec.md) |
[`testing.md`](./docs/guides/testing.md).

## 1. Repository Map (Non-Definition of Realization Governed by `Envelope`)

`apps/` wire `platform/` (`Realization`) and `adapters/` (`Interpretation`) over `substrate/` (`Abstraction` + `Interpretation`).
Crate contracts, allowlists, and `Envelope Axioms` live in [`xtask/src/envelope/`](./xtask/src/envelope/mod.rs); non-exempt dirs enforce `<= 4` subdirs.

### Pure Substrate (`substrate/`, Domain-Agnostic, `0` Ext Deps, `0` OS I/O, WASM)

- `substrate/abstraction/liminal` (`Lv.0`, `#![no_std]`, `0 unsafe/float/ext`, WASM): `Lacuna`, `Lanes4`, `64 B` `LacunaRuleTable`, `StateMask256`, `RejectFilter`, width-4 `Shadow`, `BoundaryPath`/`PathBound`/`Pathless`, `Clearance`, `BoundaryPulse`, wire SSOT [`invariants.rs`](./substrate/abstraction/liminal/src/invariants.rs).
- `substrate/abstraction/kernel` (`Lv.1`, `#![no_std]`, `0 unsafe/float/ext`, WASM): `step_kernel`, `ValidatedTopology`, `ContactLens`, `lane_select`.
- `substrate/abstraction/core` (`Lv.2`, `#![no_std]`, `0 unsafe/float/ext`, WASM): `Aligned64`, CRC32, `vector_scale`, `LMNK` container, `TraceBank`/`BoundBank`.
- `substrate/interpretation/spec` (`Lv.3`, `0 unsafe/float/fs/net/ext`, WASM): `.lmnk 1.0` (`parents = a:p0 | b:2`, `required_parents`, `MAX_LAYER_PARENTS = 4`), 4 root domains (Active-only-cites-Active), `detach_local`, renderer.
- `substrate/interpretation/codec` (`Lv.3`, `0 unsafe/float/fs/net/ext`, WASM): single framing gate (`framing.rs`, `Unclassified x Lacuna`, `8 B CryptoEnvelopeHeader`), `audit_blueprint` SSOT, `clock`, `path_policy`, PQ-self-framed Slot Seal (`seal/`, `LMSL` A/B `.lmnkl` v1, `SealedExportLease`), `trace_codec` (`LMNK` `profile=3` & `LMR2` AEAD), `.lmnkp` (`integrity.lmnkhash`/`signature.lmnksig`), `Clearance`-gated permits, `Copy` 0-`String` ports (`RawSlotStore`, `StateSealCipher`, `KeyProvider`, `SigningKeyPort`, `FileAclEnforcer`, `LocalBlobStore`).
- `substrate/interpretation/runtime` (`Lv.3`, `0 unsafe/fs/net/ext`, WASM): `Runtime`, `WholeView`, multi-parent CSR `TopologyGraph`, `shadow_tx/` (`Reserved -> Active | Disabled` CAS, `0 B` `InlineList`, `ShadowArena`, width-4 `Shadow`), `confinement/` (`ProvenancePin4`, `BroadcastProfile`, `debug-inspector`), `+-4` `WindowFrame`, `Recall`, fixed-cap `0`-alloc `Trace`, `verify/` (2-level Replay, `FirstDivergenceCell`, `ddmin --map`), `FrameBoundary`, `Release`, `PageManager`, `ObserverIndex`, `OverlayPool`, `ResourceBroker` (`spec -> codec -> runtime`).
- `substrate/interpretation/ffi` (`Lv.3`, `cdylib`+`staticlib`+`rlib`, `0 ext/alloc/float/void*`): C-ABI (natural `<= 8 B` PODs, Prefix-Compat, `liminika.h`) over `Lv.0..=Lv.2` only (`0` codec/runtime dep, [`ffi_ptr.rs`](./substrate/interpretation/ffi/src/ffi_ptr.rs)).

### Adapters, Platform Layers, Apps, Archive & Envelope

- `adapters/{projection,llm}` (`0 unsafe/ext/fs/net`, WASM): `projection` (PCA, `NullCalibrationEnvelope`, SimHash, Procrustes); `llm` (`default = ["runtime"]`, `PagedLlmRuntime`, `EventSink`, `ConfinedText`, `StreamSketcher`, `BoundaryBudgetPacker`, `LlmSlotCache`, pure `R1` wire `LoopbackTarget`/`ConfinedAuthToken`/`json_stream`/`http`, 3-stage `StreamArbiter`).
- `platform/{fs,crypto,net,process}` (4 frozen `R2` layers over `liminika-codec` only, per-crate ext allowlists, `0 runtime`/cross-layer deps, `Law R2 = 0`): `fs` (`FsSlotStore`, `path_guard`, atomic I/O, Win ACL), `crypto` (sole audited crypto deps), `net` (loopback `127.0.0.1`/`[::1]`, sole `std::net`/`Instant`), `process` (System32 ACL, `VerifiedProcessLauncher`, `VerifiedChild`).
- `apps/liminika/{cli,kit,llama}`: `cli` (`check`/`pack`/`verify [--simulate] [--map]`/`inspect`/`hash`/`keygen`/`init`, `0 std::fs/env` in `commands.rs`), `kit` (5 minimal `R2` facades, `0` direct OS I/O, `Law R2 = 0`, `Copy` `KitError`, `0` synthetic `Clearance`), `llama` (thin loopback HTTP/SSE client, `0 platform/{fs,crypto}`). Models stay gitignored in `apps/liminika/models/`.
- `xtask/` (`Envelope`, `0 unsafe/ext/ws deps`): [`envelope/`](./xtask/src/envelope/mod.rs) (`EA-01..EA-05`), 1-pass [`RustIr`](./xtask/src/scanner/rust_ir.rs), `gates/`, `render/`, `perf_radar.rs`.
- `archive/`: frozen fixtures/benchmarks & GPU lab (`archive/eval/candle_eval/`). `ffi/`: C11/C++20 + CTest. `examples/spec/`: `.lmnk`. `fuzz/`: libFuzzer (never track `fuzz/Cargo.lock`).

## 2. Permanent Principles & Hard Invariants (`xtask` & CI)

- **Non-Definition of Realization**: `R0`/`R1` laws and ports live in `substrate/` and `adapters/`; `R2` `platform/` maps ports onto OS/crypto primitives with zero custom formats, domain semantics, or raw string errors.
- **Accuracy-First & Security-Hole-First**: Hardcode only fidelity (parity, confinement, fail-closed integrity); derive physical ranks from `BoundBank`, `AxisId`, and `ResourceBroker`. Close defect classes via types and `Envelope Axioms`.
- **Unsafe & Air-Gap**: Non-FFI crates forbid `unsafe`; audited `unsafe` stays in `ffi` under `EA-03` (`ffi_ptr.rs`, `ffi_guard`, `deny(unsafe_code)`, `deny(unsafe_op_in_unsafe_fn)`, `// SAFETY:`, `0 void*/float/alloc`). `Law R2/R3 = 0`. No `build.rs` in System crates; OS/clock APIs follow Default-Deny allowlists in `xtask/src/envelope/`.
- **Confinement & Frozen**: Keep `ConfinedText`, `declassify_constitution`, `NoRawStringInSecurityError`, `Drop` scrubbing, and cold-path telemetry off `Lv.0..=Lv.2` and C-ABI. Frozen (`0 B`): `CITATION.cff`, `docs/paper/`, `archive/fixtures/`, `archive/eval/benchmarks.md`, `startup_prior_probes.txt`. Run `--why-locus` before restoring excised symbols.
- **Style & Licensing**: Code `MIT OR Apache-2.0`, docs `CC BY 4.0`, `0` Copyleft. Ed2024, MSRV `1.100.0`, `resolver = "3"`, LF, `< 2,000` LOC/file, `<= 120` cols (`.rs`/`.lmnk`), `<= 100` (C/C++), `0 #[allow(clippy::...)]`, `0` CJK in src, 2-line path+SPDX headers (never `.md`), neutral EN, `AGENTS.md <= 8,192 B`.

## 3. Standard Verification Commands (`--locked`)

```bash
cargo xtask --fast && cargo xtask --ci-local --skip-deny && cargo xtask --check-cpp && cargo xtask --check-unix && cargo xtask --audit-dead --with-rustc
cargo deny --locked check advisories bans licenses sources
cargo deny --locked --manifest-path archive/eval/candle_eval/Cargo.toml --config archive/eval/candle_eval/deny.toml check advisories bans licenses sources
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings && RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --workspace --all-features
cargo test --locked --workspace --all-targets --all-features && cargo test --locked --workspace --doc --all-features
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" cargo +nightly miri test --locked -p liminika-liminal -p liminika-kernel -p liminika-core -p liminika-ffi --lib --tests
cargo build --locked --release -p liminika-ffi && cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release -DLMNK_TEST_SHARED=ON && cmake --build build --config Release && ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

Maps & radar: `--sync-maps`, `--perf-radar`, `--mermaid-workspace`, `--verification-map`, `--boundary-cell-map`, `--excision-map`, `--check-crate`, `--why-locus`. Guide: [`testing.md`](./docs/guides/testing.md).
