# LiminiKa Agent & Contributor Guide

## 0. Task-Based Reading Order Map

| Task | Read First (Minimal Set) |
| :--- | :--- |
| First orientation / why X exists | [`design_rationale.md`](./docs/guides/design_rationale.md) -> [`ARCHITECTURE_MAP.md`](./docs/maps/ARCHITECTURE_MAP.md) |
| `R0`/`R1` (`substrate/`, `adapters/`) | [`design_rationale.md`](./docs/guides/design_rationale.md) -> [`lmnk_spec.md`](./docs/specs/lmnk_spec.md) / [`container_spec.md`](./docs/specs/container_spec.md) -> [`BOUNDARY_CELL_MAP.md`](./docs/maps/BOUNDARY_CELL_MAP.md) |
| `R2` OS/crypto (`platform/`, `apps/`) | [`ALLOWLIST_MAP.md`](./docs/maps/ALLOWLIST_MAP.md) -> [`shadow.md`](./docs/guides/shadow.md) -> [`ARCHITECTURE_MAP.md`](./docs/maps/ARCHITECTURE_MAP.md) |
| C-ABI (`substrate/interpretation/ffi/`, `ffi/`) | [`c_abi_spec.md`](./docs/specs/c_abi_spec.md) -> [`ffi/abi_manifest.json`](./ffi/abi_manifest.json) |
| Tests, CI, `xtask/`, excisions | [`testing.md`](./docs/guides/testing.md) -> [`VERIFICATION_MAP.md`](./docs/maps/VERIFICATION_MAP.md) -> [`EXCISION_MAP.md`](./docs/maps/EXCISION_MAP.md) |
| Public documentation | [`design_rationale.md`](./docs/guides/design_rationale.md) -> `xtask/src/gates/integrity_audit.rs` -> `cargo xtask --sync-maps` |

Consult generated SSOT maps rather than hardcoding counts.

## 1. Repository Map (Non-Definition of Realization Governed by `Envelope`)

`apps/` wire `platform/` (`Realization`) and `adapters/` (`Interpretation`) over `substrate/` (`Abstraction` + `Interpretation`). Crate contracts, allowlists, and `Envelope Axioms` live in [`xtask/src/envelope/`](./xtask/src/envelope/mod.rs); non-exempt dirs enforce `<= 4` subdirs.

### Pure Substrate (`substrate/`, Domain-Agnostic, `0` Ext Deps, `0` OS I/O, WASM)

- `substrate/abstraction/liminal` (`Lv.0`, `#![no_std]`, `0 unsafe/float/ext`, WASM): `Lacuna`, `Lanes4`, `64 B` `LacunaRuleTable`, `StateMask256`, width-4 `Shadow`, `PathBound`/`Pathless`, sealed `Clearance`, wire SSOT [`invariants.rs`](./substrate/abstraction/liminal/src/invariants.rs).
- `substrate/abstraction/kernel` (`Lv.1`, `#![no_std]`, `0 unsafe/float/ext`, WASM): `step_kernel`, `ValidatedTopology`, `ContactLens`, `lane_select`.
- `substrate/abstraction/core` (`Lv.2`, `#![no_std]`, `0 unsafe/float/ext`, WASM): `Aligned64`, CRC32, `vector_scale`, unified `LMNK` container, `TraceBank`/`BoundBank`.
- `substrate/interpretation/spec` (`Lv.3`, `0 unsafe/fs/net/ext`, WASM): `.lmnk 1.0` (`parents = a:p0 | b:2`, `MAX_LAYER_PARENTS = 4`), 4 root domains, `detach_local`.
- `substrate/interpretation/codec` (`Lv.3`, `0 unsafe/float/fs/net/ext`, WASM): framing gate (`Unclassified x Lacuna`), `audit_blueprint`, `path_policy`, PQ-self-framed Slot Seal (`seal/`, `LMSL`, `SlotRecoveryAction`, `SealedExportLease`), `trace_codec`/`replay_codec` (`LMNK` `profile=3`, `LMSR`), `.lmnkp`, `Clearance`-gated `EgressPermit`/`LoopbackConfinedPermit`/`VerifiedLaunchPermit`, `Copy` 0-`String` `Send + Sync` ports.
- `substrate/interpretation/runtime` (`Lv.3`, `0 unsafe/fs/net/ext`, WASM): `Runtime` (`Send + Sync`), `WholeView`, CSR `TopologyGraph`, `shadow_tx/` (`Reserved -> Active | Disabled` CAS, `0 B` `InlineList`), `confinement/` (`ProvenancePin4`, `BroadcastProfile`, `debug-inspector`), `+-4` `WindowFrame`, Zero-Touch `Recall`/`Trace`/`IngressRing`, `verify/` (`ddmin --map`), `PageManager`, `ResourceBroker` (`spec -> codec -> runtime`).
- `substrate/interpretation/ffi` (`Lv.3`, `0 ext/alloc/float/void*`): 18-export C-ABI (`align <= 8 B` PODs, Prefix-Compat, `liminika.h`) over `Lv.0..=Lv.2` only (`0` codec/runtime dep, [`ffi_ptr.rs`](./substrate/interpretation/ffi/src/ffi_ptr.rs)).

### Adapters, Platform Layers, Apps, Archive & Envelope

- `adapters/{projection,shadow,llm}` (`0 unsafe/ext/fs/net`, WASM): `projection` (PCA, SimHash, Procrustes); `shadow` (`zero_float`, width-4x4 tree, `Sector`, Box-Pareto, 3+1 lanes, `56 B` telemetry); `llm` (`default = ["runtime"]`, `PagedLlmRuntime`, `ConfinedText`, `StreamSketcher`, `LlmSlotCache`, `R1` wire, `StreamArbiter`).
- `platform/{fs,crypto,net,process}` (4 `R2` capability layers over `liminika-codec` only, `0 runtime`/cross-layer deps, `Law R2 = 0`): `fs` (`FsSlotStore`, `OwnerOnlyAppendFile`, `path_guard`, ACL), `crypto` (6 audited crypto crates), `net` (loopback client & `TcpLoopbackListener`, sole `std::net`/`Instant`), `process` (`VerifiedProcessLauncher`).
- `apps/liminika/{cli,kit,llama}`: `cli` (`0 std::fs/env` in `commands.rs`/`serve.rs`, incl. `liminika serve`), `kit` (`default = ["native","serve","llama"]`, 10th WASM `--no-default-features`, `InboundGatewayPort`, `ShadowCompositeBoard`, `R2` facades, `0` direct OS I/O, `Copy` `KitError`), `llama` (`0 platform/{fs,crypto,process}`). Models stay gitignored in `apps/liminika/models/`.
- `xtask/` (`Envelope`, `0 unsafe/ext/ws deps`): [`envelope/`](./xtask/src/envelope/mod.rs) (`EA-01..EA-05`), 1-pass [`RustIr`](./xtask/src/scanner/rust_ir.rs), `gates/`, `render/`, `perf_radar.rs`.
- `archive/`: frozen fixtures/benchmarks & GPU lab. `ffi/`: C11/C++20 + zero-`pip` Python `>= 3.10` `ctypes` (`ffi/bindings/python/`) + `6/6` CTest. `examples/spec/`: `.lmnk`. `fuzz/`: libFuzzer (never track `fuzz/Cargo.lock`).

## 2. Permanent Principles & Hard Invariants (`xtask` & CI)

- **Non-Definition of Realization**: `R0`/`R1` laws/ports stay environment-independent in `substrate/` and `adapters/`; `R2` `platform/` maps ports onto OS/crypto primitives with zero custom formats, domain semantics, or raw string errors.
- **Accuracy-First & Security-Hole-First**: Hardcode only fidelity (parity, confinement, fail-closed integrity); derive physical ranks from `BoundBank` and `ResourceBroker`. Close defect classes via types and `Envelope Axioms`.
- **Unsafe & Air-Gap**: Non-FFI crates forbid `unsafe`; audited `unsafe` stays in `ffi` under `EA-03` (`<= 18` blocks, `ffi_ptr.rs`, `ffi_guard`, `// SAFETY:`, `0 void*/float/alloc`). `Law R2/R3 = 0`. No `build.rs` in System crates; OS APIs follow Default-Deny allowlists + Static Zero-Use Ratchet ([`ALLOWLIST_MAP.md`](./docs/maps/ALLOWLIST_MAP.md)).
- **Confinement & Frozen**: Keep `ConfinedText`, `declassify_constitution`, `Drop` scrubbing, and cold telemetry off `Lv.0..=Lv.2` and C-ABI. Frozen (`0 B`): `CITATION.cff`, `docs/paper/`, `archive/fixtures/`, `archive/eval/benchmarks.md`, `startup_prior_probes.txt`. Run `--why-locus` before restoring excised symbols.
- **Style & Licensing**: Code `MIT OR Apache-2.0`, docs `CC BY 4.0`, `0` Copyleft. Ed2024, MSRV `1.100.0`, `resolver = "3"`, LF, `<= 2,000` lines/file, `<= 120` cols (`.rs`/`.lmnk`), `<= 100` (C/C++), `0 #[allow(clippy::...)]`, `0` CJK in src, 2-line path+SPDX headers (never `.md`), neutral EN, `AGENTS.md <= 8,192 B`.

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

Maps & radar: `--sync-maps`, `--check-toolchains`, `--perf-radar`, `--mermaid-workspace`, `--verification-map`, `--boundary-cell-map`, `--excision-map`, `--allowlist-map`, `--check-crate`, `--why-locus`. Guide: [`testing.md`](./docs/guides/testing.md).
