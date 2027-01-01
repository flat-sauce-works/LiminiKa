# LiminiKa Agent & Contributor Guide

## 0. Reading Order

| Task | Read First (Minimal Set) |
| :--- | :--- |
| Rationale / layout / inventories | [`design_rationale.md`](./docs/guides/design_rationale.md) -> [`ARCHITECTURE_MAP.md`](./docs/maps/ARCHITECTURE_MAP.md) |
| `R0`/`R1` (`substrate/`, `adapters/`) | [`design_rationale.md`](./docs/guides/design_rationale.md) -> [`lmnk_spec.md`](./docs/specs/lmnk_spec.md) / [`container_spec.md`](./docs/specs/container_spec.md) -> [`BOUNDARY_CELL_MAP.md`](./docs/maps/BOUNDARY_CELL_MAP.md) |
| `R2` (`platform/`, `apps/`) | [`ALLOWLIST_MAP.md`](./docs/maps/ALLOWLIST_MAP.md) -> [`shadow.md`](./docs/guides/shadow.md) -> [`ARCHITECTURE_MAP.md`](./docs/maps/ARCHITECTURE_MAP.md) |
| C-ABI & polyglot (`ffi/`) | [`c_abi_spec.md`](./docs/specs/c_abi_spec.md) -> [`ffi/abi_manifest.json`](./ffi/abi_manifest.json) -> [`ARCHITECTURE_MAP.md`](./docs/maps/ARCHITECTURE_MAP.md) |
| Tests, CI, `xtask/`, `tools/bench/` | [`testing.md`](./docs/guides/testing.md) -> [`VERIFICATION_MAP.md`](./docs/maps/VERIFICATION_MAP.md) -> [`EXCISION_MAP.md`](./docs/maps/EXCISION_MAP.md) |
| Public docs | [`design_rationale.md`](./docs/guides/design_rationale.md) -> `xtask/src/gates/integrity_audit.rs` -> `cargo xtask --sync-maps` |

Use generated SSOT maps (`docs/maps/`); never hardcode counts, file inventories, or env-var tables here.

## 1. Repository Map (`Envelope`-Governed, Rust-First)

`apps/` wire `platform/` (`R2`) + `adapters/` (`R1`) over `substrate/` (`R0`/`R1`). Contracts/axioms live in [`xtask/src/envelope/`](./xtask/src/envelope/mod.rs); non-exempt dirs enforce `<= 4` subdirs.

### Pure Substrate (`substrate/`, Domain-Agnostic, `0` Ext/OS-I/O, WASM)

- `abstraction/{liminal,kernel,core}` (`Lv.0..=Lv.2`, `#![no_std]`, `0 unsafe/float/ext`): `Lacuna`, `Lanes4`, `64 B` `LacunaRuleTable`, `StateMask256`, width-4 `Shadow`, `Clearance`, scrub/wire SSOT ([`invariants.rs`](./substrate/abstraction/liminal/src/invariants.rs)), `step_kernel`, `ValidatedTopology`, `Aligned64`, CRC32, `LMNK`, `TraceBank`/`BoundBank`.
- `interpretation/{spec,codec,runtime}` (`Lv.3`, `0 unsafe/fs/net/ext`): `.lmnk 1.0` (`MAX_LAYER_PARENTS = 4`, `detach_local`); `framing`, `audit_blueprint`, `path_policy`, `LMSL`/`LMSR`/`LMSN`, `.lmnkb`+`ArtifactProvenance`, `4^d` retained, `.lmnkp`, `Copy` 0-`String` ports; `Runtime` (`Send+Sync`), `WholeView`, `TopologyGraph`, `shadow_tx/`, `confinement/` (`BroadcastProfile`, `debug-inspector`), `+-4` `WindowFrame`, Zero-Touch `Recall`/`Trace`/`0x0405`, `verify/` (`ddmin`), `PageManager`, `ResourceBroker`.
- `interpretation/ffi` (`Lv.3`, `0 ext/alloc/float/void*`): 18-export C-ABI (`align <= 8 B` PODs, Prefix-Compat, `liminika.h`) over `Lv.0..=Lv.2` only ([`ffi_ptr.rs`](./substrate/interpretation/ffi/src/ffi_ptr.rs)).

### Adapters, Platform, Apps, Tooling & Polyglot Terminal

- `adapters/{projection,shadow,llm}` (`0 unsafe/ext/fs/net`, WASM): `projection` (PCA/SimHash/Procrustes); `shadow` (`zero_float`, 4x4 tree, `Sector`, Box-Pareto, 3+1 lanes, `56 B` telemetry); `llm` (`default = ["runtime"]`, `PagedLlmRuntime`, `ConfinedText`, `StreamSketcher`, `R1` wire, `PublicStreamArbiter`/`ConfinedStreamArbiter`).
- `platform/{fs,crypto,net,process}` (`R2` over `codec` only, `0 runtime`/cross-layer, `Law R2 = 0`): `fs` (`FsSlotStore`, `path_guard`, ACL, Linux `host_memory`), `crypto` (6 audited crates), `net` (loopback client/`TcpLoopbackListener`, sole `std::net`/`Instant`), `process` (`VerifiedProcessLauncher`, `host_probe`).
- `apps/liminika/{cli,kit,llama}`: `cli` (`0 std::fs/env` in commands/parse, `liminika env`/`serve`/`verify`); `kit` (`default=[]` WASM + orthogonal `crypto`/`fs`/`process`/`native`/`serve`/`llm`[WASM]/`llama`, `InboundGatewayPort`, `ShadowCompositeBoard`, `ShadowRetainedSession`, `environment` [`LMNK_*`/`lmnk.conf`], `HostTelemetryPort`, `R2` facades, `0` OS I/O, `Copy` `KitError`); `llama` (`default=["native"]`, WASM `--no-default-features`, `0 platform/{fs,crypto,process}`, `arbitration.rs`). Models gitignored in `apps/liminika/models/`.
- `tools/bench/` (`liminika-bench`, `Envelope` Tool, `0 unsafe/ext`): standalone in-process Rust benchmark CLI (`run`, `validate-packs`, offline + mock-HTTP E2E, wired into 3-OS CI and `--ci-local --bench`) + `packs/`.
- `xtask/` (`Envelope`, `0 unsafe/ext/ws deps`): [`envelope/`](./xtask/src/envelope/mod.rs) (`EA-01..EA-05`), [`RustIr`](./xtask/src/scanner/rust_ir.rs), `gates/` (incl. `polyglot_terminal`), `render/`, `perf_radar.rs`.
- `ffi/` (sole polyglot terminal): C11/C++20 headers/examples/tests (`CTest`) + thin `ffi/bindings/` leaf units (`0` non-Rust executable code outside `ffi/`; live inventory & `LMNK_*` env surface in [`ARCHITECTURE_MAP.md`](./docs/maps/ARCHITECTURE_MAP.md)). `archive/`: frozen fixtures/eval + isolated `archive/eval/candle_eval/`. `examples/spec/`: `.lmnk`. `fuzz/`: libFuzzer (`0` `fuzz/Cargo.lock`).

## 2. Principles & Hard Invariants

- **Non-Definition of Realization & Rust-First**: `R0`/`R1` stay env-independent (`substrate/`, `adapters/`); `R2` `platform/` maps ports onto OS/crypto (`0` custom formats/domain semantics/raw string errors). Non-Rust executable code lives exclusively as thin terminals under `ffi/`.
- **Accuracy & Security-Hole-First**: Hardcode only fidelity (parity, confinement, fail-closed integrity); derive ranks from `BoundBank`/`ResourceBroker`. Close defect classes via types + `Envelope Axioms`.
- **Unsafe & Air-Gap**: Non-FFI crates forbid `unsafe`; audited `unsafe` stays in `ffi` (`EA-03`, `<= 18`, `ffi_ptr.rs`, `ffi_guard`, `// SAFETY:`, `0 void*/float/alloc`). `Law R2/R3 = 0`. No `build.rs` in System crates; Default-Deny OS allowlists + Static Zero-Use Enforcement ([`ALLOWLIST_MAP.md`](./docs/maps/ALLOWLIST_MAP.md)).
- **Confinement & Frozen**: Keep `ConfinedText`, `declassify_constitution`, `EA-04` `Drop` scrubbing, and cold telemetry off `Lv.0..=Lv.2`/C-ABI. Frozen (`0 B`): `CITATION.cff`, `docs/paper/`, `archive/fixtures/`, `archive/eval/benchmarks.md`, `startup_prior_probes.txt`. Run `--why-locus` before restoring excised symbols.
- **Style & Licensing**: Code `MIT OR Apache-2.0`, docs `CC BY 4.0`, `0` Copyleft. Ed2024, MSRV `1.100.0`, `resolver = "3"`, LF, `<= 2,000` L/file, `<= 120` cols (`.rs`/`.lmnk`), `<= 100` (C/C++), `0 #[allow(clippy::...)]`, `0` CJK in src, 2-line path+SPDX headers (never `.md`), neutral EN, `AGENTS.md <= 8,192 B`.

## 3. Verification (`--locked`)

```bash
cargo xtask --fast && cargo xtask --ci-local --bench --skip-deny && cargo xtask --check-cpp && cargo xtask --check-unix && cargo xtask --audit-dead --with-rustc
cargo deny --locked check advisories bans licenses sources
cargo deny --locked --manifest-path archive/eval/candle_eval/Cargo.toml --config archive/eval/candle_eval/deny.toml check advisories bans licenses sources
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings && RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --workspace --all-features
cargo test --locked --workspace --all-targets --all-features && cargo test --locked --workspace --doc --all-features
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" cargo +nightly-2026-11-20 miri test --locked -p liminika-liminal -p liminika-kernel -p liminika-core -p liminika-ffi --lib --tests
cargo build --locked --release -p liminika-ffi && cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release -DLMNK_TEST_SHARED=ON && cmake --build build --config Release && ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

Maps: `--sync-maps`, `--check-toolchains`, `--perf-radar`, `--mermaid-workspace`, `--verification-map`, `--boundary-cell-map`, `--excision-map`, `--allowlist-map`, `--check-crate`, `--why-locus`. Guide: [`testing.md`](./docs/guides/testing.md).
