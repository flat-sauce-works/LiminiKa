# Getting Started

This guide covers building LiminiKa locally, running `liminika-cli`, `cargo xtask`, and native C11/C++20 C-ABI tests, and optionally running local GPU evaluation under `archive/eval/candle_eval/`. Command examples use POSIX shell syntax; on Windows PowerShell, run CMake/CTest from a Visual Studio x64 Developer Command Prompt (`vcvars64.bat`) and check `$LASTEXITCODE` explicitly.

## 1. Prerequisites

- **Rust toolchain**: Edition **2024**, MSRV **`1.100.0`**, `resolver = "3"`, with `rustfmt` and `clippy`.
- **Native C-ABI builds (optional)**: CMake >= 3.18 and a C11/C++20 compiler:
  - Windows: Visual Studio / Build Tools (`vcvars64.bat` / `cl.exe`), plus optional Clang (`clang` / `clang-format`) and WSL GCC (`--check-cpp=wsl`).
  - Linux / macOS: Clang or GCC (Ninja recommended).
- **WebAssembly check (optional)**: `rustup target add wasm32-unknown-unknown`.
- **Miri check (optional)**: `rustup toolchain install nightly-2026-11-20 --component miri,rust-src`.
- **Local GPU evaluation (optional)**: NVIDIA CUDA toolkit and local open-weight model files (not bundled) for `archive/eval/candle_eval/`.

---

## 2. Workspace Layout & First Build

The repository contains **19 unified root workspace crates** (`17` System crates organized under **Non-Definition of Realization** plus `2` `Envelope` tooling crates: `tools/bench/` and `xtask/`, see [`ARCHITECTURE_MAP.md`](../maps/ARCHITECTURE_MAP.md) and [`VERIFICATION_MAP.md`](../maps/VERIFICATION_MAP.md)):

- **Pure Substrate (`substrate/`, 100% domain-agnostic, `0` external deps, `0` OS I/O, zero LLM code)**:
  - `substrate/abstraction/{liminal,kernel,core}` (`Lv.0..=Lv.2`): `#![no_std]`, `0 unsafe`, `0 float`, `0 ext`, WASM.
  - `substrate/interpretation/{spec,codec,runtime}` (`Lv.3`): `0 ext`, `0 std::fs`, WASM (`spec -> codec -> runtime`: `.lmnk 1.0` parser, pure `.lmnkb` [`ArtifactProvenance`]/`.lmnkl`/4-element `.lmnkp`/`0x0404` chained trace/`LMSR`/`LMSN` codecs, `audit_blueprint` SSOT, `Copy` capability ports, `Runtime`, and `TopologyGraph`).
  - `substrate/interpretation/ffi` (`liminika-ffi`): minimal 18-function `0x0000_0B00` C-ABI (`cdylib` + `staticlib` + `rlib`, `36` natural-aligned `<= 8 B` PODs, umbrella `liminika.h`, single-SSOT `ffi/abi_manifest.json`, `0 ext`, `0` codec/runtime dep, `0 alloc`, `0 float`, `0 void*`).
- **Official Pure Adapters (`adapters/`, `0` ext deps, `0` OS I/O, WASM)**:
  - `adapters/projection` (`liminika-projection`): `0` internal/external deps, `0 std::fs`, WASM continuous math (PCA, null calibration, SimHash, 2D Procrustes, Gram alignment).
  - `adapters/shadow` (`liminika-shadow`): `0` ext deps, `0` float, `0` OS I/O, WASM (`default = ["runtime"]`, pure standalone core under `--no-default-features`), domain-agnostic width-4 x depth-4 zone-monotonic tree search, `Sector` 4-Tree folding, pure-integer Tukey & 1-vs-Rest Box-Pareto ranking, 3+1 lane mediation, `StablePrefix`/`DynamicTail` partitioning, and `56 B` zero-alloc hot-path telemetry.
  - `adapters/llm` (`liminika-llm`): official LLM adapter (`default = ["runtime"]` + `prelude`; `--no-default-features` builds pure `Lv.0..=Lv.2` core plus pure `R1` wire framing and 3-stage `PublicStreamArbiter` / `ConfinedStreamArbiter`; includes `.lmnkc`-free `process_sidecar_turn`, `ConfinedText`, `StreamSketcher`, `BoundaryBudgetPacker`, and `EventSink`).
- **Environment-Isolation Capability Layers (`platform/{fs,crypto,net,process}`, `0 runtime`, `0` cross-platform or adapter deps, `Law R2 = 0`)**:
  - `platform/fs`: `FsSlotStore`, `OwnerOnlyAppendFile`, atomic I/O, owner-only ACL reads, symlink/reparse `path_guard`, and bounded Linux `/proc/meminfo` `host_memory` probe (`0` ext deps, mandatory Windows `FileAclEnforcer`).
  - `platform/crypto`: sole crate permitted the 6 audited Ed2024 crypto crates (`blake3`, `chacha20poly1305`, `ed25519-dalek`, `getrandom`, `subtle`, `zeroize`).
  - `platform/net`: permit-gated strict loopback (`127.x.y.z` / `[::1]`) TCP connector and zero-dep `TcpLoopbackListener` (`0` ext deps).
  - `platform/process`: `WindowsSystem32AclEnforcer`, non-shell `VerifiedProcessLauncher`, and bounded zero-`unsafe` `host_probe` (`sysctl` / `nvidia-smi`, `0` ext deps).
- **Official Applications (`apps/liminika/{cli,kit,llama}`)**:
  - `apps/liminika/cli` (`liminika-cli`): thin `liminika` CLI binary (`kit` `default-features = false, features = ["native", "serve"]`, `0` LLM, `0 std::fs`/`env` in `commands.rs`, `env_cmd.rs`, `serve.rs`, and `verify_conformance.rs`).
  - `apps/liminika/kit` (`liminika-kit`): orthogonal `R2` workflow facades, unified `LMNK_*`/`lmnk.conf` `environment` resolver, & WASM-ready composite board (`default = []`, WASM-compatible out of the box and under `--features llm`, with pluggable `InboundGatewayPort`, `InboundSecurityPolicy`, `ShadowCompositeBoard`, `ShadowGatewayHandler`, portable `HostTelemetryPort` / `OverrideHostTelemetry`, and `shadow::verify` adversarial conformance engine; orthogonal `crypto`, `fs`, `process`, `native` [`FsNdjsonTelemetrySink`, `NativeHostTelemetry`, separated Bearer token file load/generate, `VerifiedChildGuard`, Slot Seal, and Replay], `serve` [physical `LoopbackGatewayPort`], `llm`, and `llama` features; `0` direct OS I/O, `Law R2 = 0`, `Copy` `KitError`, zero synthetic `Clearance` forging).
  - `apps/liminika/llama` (`liminika-llama`): `#![forbid(unsafe_code)]`, `0` external crates, `0 platform/{fs,crypto,process}`, thin permit-gated loopback HTTP/1.1 + SSE client wired over `adapters/llm` + `platform/net` (`default = ["native"]`; `--no-default-features` builds as a pure `wasm32` crate) with fail-closed KV taint latch.
- **Benchmark Harness (`tools/bench/`, `liminika-bench`, `Envelope` Tool)**: `#![forbid(unsafe_code)]`, `0` external deps, standalone in-process Rust benchmark CLI (`run`, `validate-packs`, offline core + deterministic mock-HTTP E2E, driving `liminika-kit` directly with zero IPC; see [`tools/bench/README.md`](../../tools/bench/README.md)).
- **Verification Envelope (`xtask/`)**: zero-dep Static Verification Envelope (`EA-01..EA-05` `5/5 ACTIVE` `Envelope Axioms` over cached `RustIr`, `INV-01..23`, Static Zero-Use Enforcement, two-tier `ExcisionGuard`), hygiene fixer, copyleft & C/C++ checks, `--fast`, standalone `--verify-shadow` (6-step `--release` Shadow verification), strict default `--ci-local` (running static, debug, WASM, and standing `--release` `--verify-shadow` checks), `--check-toolchains`, `--perf-radar`, `--audit-dead`, `--why-locus`, `--allowlist-map`, and `--sync-maps`.

```bash
# Run all unified workspace and minimal non-LLM / adapter unit, integration, and doc tests
cargo test --locked --workspace --all-targets --all-features
cargo test --locked --workspace --doc --all-features
cargo test --locked -p liminika-shadow --no-default-features
cargo test --locked -p liminika-llm --no-default-features
cargo test --locked -p liminika-kit --no-default-features
cargo test --locked -p liminika-kit --no-default-features --features serve
cargo test --locked -p liminika-kit --no-default-features --features native

# Verify strict #![no_std] builds of Lv.0..=Lv.2
cargo rustc --locked -p liminika-liminal --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked -p liminika-kernel --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked -p liminika-core --no-default-features --lib --crate-type rlib -- -D warnings

# Verify 19-crate DAG, purity gates, verification envelope, copyleft scan, standing Shadow suite, and file hygiene
cargo xtask --fast
cargo xtask --check --hotspots
cargo xtask --check-copyleft
cargo xtask --verify-shadow
cargo xtask --ci-local --skip-deny
cargo xtask --perf-radar

# One-command LF / SPDX / rustfmt / clang-format normalizer (read-only: `--fix --check`)
cargo xtask --fix
```

---

## 3. Using `liminika-cli`

The `liminika` binary (`apps/liminika/cli`) scaffolds starter `.lmnk 1.0` blueprints (`init`), validates `.lmnk` blueprints (`check`), renders write-only Mermaid graphs from `TopologyGraph` (`inspect`), computes bounded BLAKE3 digests (`hash`), packs `.lmnkp` archives (`pack`, BLAKE3), generates Ed25519 keys atomically without silent overwrite (`keygen`, requiring `--force` to overwrite existing files), verifies packages and blueprints fail-closed (`verify`, including deterministic dry-run boundary simulation via `--simulate`, single-run `ddmin` causal map output via `--simulate --map`, and seeded dynamic Shadow conformance verification via `--conformance`), and serves the non-LLM `Shadow` HTTP/1.1 + finite SSE gateway strictly on numeric loopback (`serve`, with separated `--bearer-file` load vs. `--generate-bearer-file` OS-CSPRNG creation and optional bounded owner-only `--telemetry-log`), and prints PII-free redacted `LMNK_*` / `lmnk.conf` resolution diagnostics (`env`). Every subcommand supports deterministic exit codes (`0` success, `1` runtime/IO/parse/conformance error, `2` CLI usage error, `3` policy/confinement/integrity/simulation violation), and all subcommands (including `hash --json` and `env --json`) support host-path-free `--json` output:

```bash
# Scaffold a starter public + confined blueprint and validate it with deterministic simulation
cargo run --locked -p liminika-cli -- init my_domain.lmnk
cargo run --locked -p liminika-cli -- check examples/spec/composite_demo.lmnk
cargo run --locked -p liminika-cli -- verify examples/spec/composite_demo.lmnk --simulate --steps 16
cargo run --locked -p liminika-cli -- verify examples/spec/multi_parent_dag.lmnk --simulate --map --json
cargo run --locked -p liminika-cli -- verify --conformance --target all --seeds 16 --steps 16 --json
cargo run --locked -p liminika-cli -- inspect examples/spec/composite_demo.lmnk --mermaid
cargo run --locked -p liminika-cli -- hash examples/spec/composite_demo.lmnk

# Generate a local Ed25519 keypair (never commit private keys)
cargo run --locked -p liminika-cli -- keygen --secret dev.key --public dev.pub

# Pack composite_demo.lmnk into a signed BLAKE3 .lmnkp (detaching confined subtrees) and verify
cargo run --locked -p liminika-cli -- pack examples/spec/composite_demo.lmnk \
  --out composite_demo.lmnkp --detach-local --sign-key dev.key
cargo run --locked -p liminika-cli -- verify composite_demo.lmnkp --pubkey dev.pub
cargo run --locked -p liminika-cli -- verify composite_demo.lmnkp --pubkey dev.pub --simulate

# Pack a 100% portable blueprint with BLAKE3 integrity
cargo run --locked -p liminika-cli -- pack examples/spec/hierarchy_timescale.lmnk \
  --out hierarchy.lmnkp
cargo run --locked -p liminika-cli -- verify hierarchy.lmnkp

# Inspect redacted LMNK_* / lmnk.conf environment resolution (zero host paths)
cargo run --locked -p liminika-cli -- env --json

# Serve the non-LLM Shadow gateway strictly on numeric loopback with an owner-only CSPRNG bearer file
cargo run --locked -p liminika-cli -- serve --shadow --bind 127.0.0.1:0 \
  --generate-bearer-file dev.token --telemetry-log shadow.ndjson --max-requests 4 --json
```

Run `cargo run --locked -p liminika-cli -- --help` for full option details (`init`, `check`, `pack`, `verify`, `inspect`, `hash`, `keygen`, `serve`, `env`).

---

## 4. Native C11 / C++20 C-ABI Build & CTest (`ffi/`)

Build `liminika-ffi` in release mode first so CMake can link the 18 exported C-ABI symbols:

```bash
cargo build --locked --release -p liminika-ffi
cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

Run read-only strict C11/C++20 header self-containment and `clang-format` verification via `xtask`:

```bash
cargo xtask --check-cpp        # Native Clang/GCC
cargo xtask --check-cpp=wsl    # Windows opt-in WSL Linux GCC/G++
```

See the [C-ABI Specification](../specs/c_abi_spec.md), [`ffi/examples/minimal_kernel_example.c`](../../ffi/examples/minimal_kernel_example.c), and [`ffi/bindings/python/README.md`](../../ffi/bindings/python/README.md) for C/C++ and zero-`pip` Python `ctypes` usage.

---

## 5. Local Evaluation & Active Bench Harness (`tools/bench/` & `archive/eval/candle_eval/`)

Active sidecar benchmark runs and offline/mock-HTTP regression tests live in the standalone zero-external-dependency Rust `Envelope` crate [`tools/bench/`](../../tools/bench/README.md) (`cargo test --locked -p liminika-bench --all-targets`; live runs via `cargo run --locked --release -p liminika-bench -- run --mode diag`).

`archive/eval/candle_eval/` is an isolated historical Cargo workspace (`candle 0.11`, `tokenizers 0.23`) kept outside the root `Cargo.lock` so the core workspace remains minimal.

```bash
# Check CPU compilation & lints without requiring model weights or CUDA
cargo clippy --locked --manifest-path archive/eval/candle_eval/Cargo.toml --all-targets -- -D warnings

# Build CUDA release binaries (requires local NVIDIA CUDA toolkit)
cargo build --locked --release --manifest-path archive/eval/candle_eval/Cargo.toml --features cuda

# Run live GPU evaluation harnesses (supply local weights under apps/liminika/models/)
cargo run --locked --release --manifest-path archive/eval/candle_eval/Cargo.toml --features cuda --bin gpu_smoke
cargo run --locked --release --manifest-path archive/eval/candle_eval/Cargo.toml --features cuda --bin phi4_bench
cargo run --locked --release --manifest-path archive/eval/candle_eval/Cargo.toml --features cuda --bin ministral_bench
cargo run --locked --release --manifest-path archive/eval/candle_eval/Cargo.toml --features cuda --bin full_stack_e2e -- --model phi4
cargo run --locked --release --manifest-path archive/eval/candle_eval/Cargo.toml --features cuda --bin full_stack_e2e -- --model ministral
```

Next steps:
- [Shadow Guide](./shadow.md) — three-mode `Control`/`Telemetry`/`Verify` architecture, 6-stage ablation, and dynamic conformance
- [Design Rationale](./design_rationale.md) — durable architectural principles, allowlist discipline, and cross-OS traps
- [Adapters & External Apps](./adapters_and_apps.md) — integrating `liminika-llm` or building custom non-LLM adapters
- [Maps](../maps/ARCHITECTURE_MAP.md) — [Verification](../maps/VERIFICATION_MAP.md), [Boundary Cells](../maps/BOUNDARY_CELL_MAP.md), [Excisions](../maps/EXCISION_MAP.md), and [Allowlists](../maps/ALLOWLIST_MAP.md)
- [Benchmarks & Evaluation Results](../../archive/eval/benchmarks.md) — measured CPU & RTX 4070 metrics
- [Testing & Verification](./testing.md) — complete local and CI verification matrix
