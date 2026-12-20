# LiminiKa Agent & Contributor Guide

Pointer-driven repository map, permanent principles, invariants, and verification entrypoints.
Consult generated SSOT maps instead of hardcoding counts:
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
Crate contracts, allowlists, and `Envelope Axioms` live in [`xtask/src/envelope/`](./xtask/src/envelope/mod.rs).
Non-exempt directories enforce `<= 4` immediate subdirectories.

### Pure Substrate (`substrate/`, Domain-Agnostic, `0` Ext Deps, `0` OS I/O, WASM)

- `substrate/abstraction/liminal` (`Lv.0`): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `Lacuna`, `Lanes4`, `64 B` `LacunaRuleTable`, `StateMask256`, `RejectFilter`, width-4 zone-typed `Shadow`, `BoundaryPath`/`PathBound`/`Pathless`, `Clearance`, `BoundaryPulse`, wire SSOT [`invariants.rs`](./substrate/abstraction/liminal/src/invariants.rs).
- `substrate/abstraction/kernel` (`Lv.1`): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `step_kernel`, `ValidatedTopology`, `ContactLens`, `lane_select`.
- `substrate/abstraction/core` (`Lv.2`): `#![no_std]`, `0 unsafe`/`float`/`ext`, WASM — `Aligned64`, CRC32, `vector_scale`, `LMNK` container, `TraceBank`/`BoundBank`.
- `substrate/interpretation/spec` (`Lv.3`): `std`, `0 unsafe`/`float`/`fs`/`net`/`ext`, WASM — `.lmnk` parser, 4 root domains (`State`/`Contact`/`Trace`/`Verify`, Active-only-cites-Active), `detach_local`, renderer.
- `substrate/interpretation/codec` (`Lv.3`): `std`, `0 unsafe`/`float`/`fs`/`net`/`ext`, WASM — `audit_blueprint` SSOT, `clock`, `path_policy`, Per-File Slot Seal (`seal/`, `LMSL` A/B `.lmnkl`, `SealedExportLease`), `.lmnkp` codec, `Clearance`-gated `EgressPermit`/`VerifiedLaunchPermit`, `Copy` 0-`String` ports (`RawSlotStore`, `StateSealCipher`, `KeyProvider`, `SigningKeyPort`, `FileAclEnforcer`, `LocalBlobStore`).
- `substrate/interpretation/runtime` (`Lv.3`): `std`, `0 unsafe`/`fs`/`net`/`ext`, WASM — `Runtime`, `WholeView`, `shadow_tx/` (Tree-Borrows `Reserved -> Active | Disabled` 4-tuple CAS, `0 B` nominal `InlineList`, zone-separated `PublicShadowArena`/`ConfinedShadowArena`, width-4 `Shadow`), `confinement/` (`BibaIntegrityPin`, `BroadcastProfile`, release-disabled `debug-inspector`), `FrameBoundary`, `Release`, `TopologyGraph`, `PageManager`, `ObserverIndex`, `OverlayPool`, `ResourceBroker` (`spec -> codec -> runtime`).
- `substrate/interpretation/ffi` (`Lv.3`): `std`, `cdylib`+`staticlib`+`rlib`, `0 ext`/`alloc`/`float`/`void*` — C-ABI (natural `<= 8 B` PODs, Prefix-Compat, `liminika.h`) over `Lv.0..=Lv.2` only (`0` codec/runtime dep, [`ffi_ptr.rs`](./substrate/interpretation/ffi/src/ffi_ptr.rs)).

### Adapters, Platform Layers, Apps, Archive & Envelope

- `adapters/{projection,llm}` (`0 unsafe`/`ext`/`fs`/`net`, WASM): `projection` (PCA, `NullCalibrationEnvelope`, SimHash, Procrustes); `llm` (`default = ["runtime"]`, `PagedLlmRuntime`, `EventSink`, `ConfinedText`, `StreamSketcher`, `BoundaryBudgetPacker`, `LlmSlotCache`).
- `platform/{fs,crypto,net,process}` (4 frozen single-capability layers over `liminika-codec` only with per-crate external dep allowlists, `0 runtime`/cross-platform/adapter deps, `Law R2 = 0`): `fs` (`FsSlotStore`, `path_guard`, atomic I/O, Win `FileAclEnforcer`), `crypto` (sole audited crypto deps), `net` (loopback `127.0.0.1`/`[::1]`, sole `std::net`/`Instant`), `process` (`WindowsSystem32AclEnforcer`, `VerifiedProcessLauncher`).
- `apps/liminika/{cli,llama}`: `cli` (`check`/`pack`/`verify [--simulate]`/`inspect`/`hash`/`keygen`/`init`), `llama` (HTTP/1.1+SSE+JSON, `ConfinedAuthToken`, `StreamArbiter`, `0 platform/{fs,crypto}`). Models stay gitignored in `apps/liminika/models/`.
- `xtask/` (`Envelope`): `0 unsafe`/`ext`/`0` ws deps — 4-branch [`envelope/`](./xtask/src/envelope/mod.rs) (`EA-01..EA-05`), 1-pass [`RustIr`](./xtask/src/scanner/rust_ir.rs), `gates/`, `render/`.
- `archive/`: frozen fixtures/benchmarks & decoupled GPU lab (`archive/eval/candle_eval/`). `ffi/`: C11/C++20 + CTest. `examples/spec/`: `.lmnk`. `fuzz/`: libFuzzer (never track `fuzz/Cargo.lock`).

## 2. Permanent Principles & Hard Invariants (`xtask` & CI)

- **Non-Definition of Realization**: `R0` laws and `R1` codecs/ports live in `substrate/` and `adapters/`; `R2` `platform/` projects ports onto OS/crypto primitives with zero custom formats, domain semantics, or raw string errors.
- **Accuracy-First & Security-Hole-First**: Only accuracy/fidelity (parity, confinement, fail-closed integrity) is hardcoded; physical ranks derive dynamically from `BoundBank`, `AxisId`, and `ResourceBroker`. Close defect classes via type boundaries and `Envelope Axioms`.
- **Unsafe, Capabilities & Air-Gap**: Non-FFI crates forbid `unsafe`; audited `unsafe` stays in `ffi` under `EA-03` (`ffi_ptr.rs`, `ffi_guard`/`catch_unwind`, `deny(unsafe_code)`, `deny(unsafe_op_in_unsafe_fn)`, `// SAFETY:`, `0 void*`/`float`/`alloc`). `Law R2 = 0`, `Law R3 = 0`. `build.rs` / `[package].build` are forbidden in System crates; OS/clock APIs follow Default-Deny allowlists in `xtask/src/envelope/`.
- **Confinement, Cold-Path & Frozen**: Keep `ConfinedText`, `declassify_constitution`, `NoRawStringInSecurityError`, `DormantSpaceState` `Drop` scrubbing, and cold-path telemetry off `Lv.0..=Lv.2` and C-ABI. Frozen (`0 B`): `CITATION.cff`, `docs/paper/`, `archive/fixtures/`, `archive/eval/benchmarks.md`, `startup_prior_probes.txt`. Run `--why-locus` before restoring excised symbols.
- **Style & Licensing**: Code `MIT OR Apache-2.0`, docs `CC BY 4.0`, `0` Copyleft. Ed2024, MSRV `1.100.0`, `resolver = "3"`, LF, `< 2,000` LOC/file, `<= 120` cols (`.rs`/`.lmnk`), `<= 100` (C/C++), `0 #[allow(clippy::...)]`, `0` CJK in src, 2-line path+SPDX headers (never `.md`), neutral EN, `AGENTS.md <= 8,192 B`.

## 3. Standard Verification Commands (`--locked`)

```bash
# 1. Fast loop, Local CI, C/C++, Unix, dead audit, targeted check, supply chain (2 lockfiles)
cargo xtask --fast && cargo xtask --ci-local --skip-deny && cargo xtask --check-cpp && cargo xtask --check-unix && cargo xtask --audit-dead --with-rustc
cargo xtask --check-crate <crate_name> && cargo xtask --why-locus <query>
cargo deny --locked check advisories bans licenses sources
cargo deny --locked --manifest-path archive/eval/candle_eval/Cargo.toml --config archive/eval/candle_eval/deny.toml check advisories bans licenses sources

# 2. Clippy, rustdoc & tests
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --workspace --all-features
cargo test --locked --workspace --all-targets --all-features && cargo test --locked --workspace --doc --all-features

# 3. Miri (nightly pinned in ci.yml) & C11/C++20 CTest (static + shared)
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" cargo +nightly miri test --locked -p liminika-liminal -p liminika-kernel -p liminika-core -p liminika-ffi --lib --tests
cargo build --locked --release -p liminika-ffi && cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release -DLMNK_TEST_SHARED=ON && cmake --build build --config Release && ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

Maps: `--sync-maps`, `--mermaid-workspace`, `--verification-map`, `--boundary-cell-map`, `--excision-map`. Guide: [`testing.md`](./docs/guides/testing.md).
