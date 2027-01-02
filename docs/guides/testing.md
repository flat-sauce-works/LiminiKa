# Testing & Verification

This document defines the complete local and CI verification matrix for LiminiKa. Examples use POSIX shell syntax; on Windows PowerShell 5.1, check `$LASTEXITCODE` explicitly, run MSVC/CMake commands inside `vcvars64.bat`, and remove `target\doc` before clean rustdoc runs.

---

## 1. Hygiene, Formatting, Dependency & License Audit

```bash
# Single-source LF & two-line SPDX header check (omit `--check` to auto-fix + format)
cargo xtask --fix --check

# Rust Edition 2024 formatting across unified root workspace, archive/eval/candle_eval, and fuzz
cargo fmt --all -- --check
cargo fmt --manifest-path archive/eval/candle_eval/Cargo.toml -- --check
rustfmt --edition 2024 --check fuzz/fuzz_targets/*.rs

# Lockfile integrity and permissive license / advisory / copyleft audit (both lockfiles) + standalone Rust bench harness tests
cargo metadata --format-version 1 --locked > /dev/null
cargo metadata --manifest-path archive/eval/candle_eval/Cargo.toml --format-version 1 --locked > /dev/null
cargo tree -d --locked
cargo deny --locked check advisories bans licenses sources
cargo deny --locked --manifest-path archive/eval/candle_eval/Cargo.toml --config archive/eval/candle_eval/deny.toml check advisories bans licenses sources
cargo xtask --check-copyleft
cargo test --locked -p liminika-bench --all-targets
```

---

## 2. Static Verification Envelope (`cargo xtask`)

Zero-dependency `xtask` (`xtask/src/{envelope,gates,render,scanner}`) enforces structural, purity, and verification-envelope invariants across all 19 unified root workspace crates (`17` System + `2` `Envelope` tooling crates):

```bash
cargo xtask --fast
cargo xtask --verify-shadow
cargo xtask --ci-local --skip-deny   # runs full static + debug + standing --release --verify-shadow by default (add `--bench` for Release liminika-bench or `--eval` for candle_eval + liminika-bench)
cargo xtask --perf-radar [--avx2] [--allow-approved-delta]
cargo xtask --check --hotspots
cargo xtask --check-copyleft
cargo xtask --check-toolchains
cargo xtask --audit-dead --with-rustc
cargo xtask --check-crate liminika-kit
cargo test --locked -p xtask
cargo xtask --sync-maps
```

`--check` enforces hard errors for:

- **19-crate unidirectional 5-tier DAG (`substrate/` -> `adapters/` -> `platform/` -> `apps/liminika/`, plus `Envelope` tooling `tools/bench` & `xtask/`)**: `substrate/*` and `adapters/*` keep `0` external deps and `0` OS I/O (`Law R2 = 0`, `Law R3 = 0`); `substrate/interpretation/ffi` is restricted strictly to `substrate/abstraction/{liminal,kernel,core}` (`0` codec/runtime dep); all four environment-isolation capability layers (`platform/{fs,crypto,net,process}`) enforce explicit per-crate external dependency allowlists (`fs`, `net`, `process` = `0` external deps; `platform/crypto` is the sole crate permitted the 6 audited crypto crates: `blake3`, `chacha20poly1305`, `ed25519-dalek`, `getrandom`, `subtle`, `zeroize`) and depend strictly on `liminika-codec` (`0 runtime`, `0` cross-platform, `0` adapter deps); `adapters/shadow --no-default-features` and `adapters/llm --no-default-features` stay isolated from `codec`/`runtime`/`spec`; `apps/liminika/llama` keeps `0` external crates, `0 platform/{fs,crypto,process}`, and builds for `wasm32` under `--no-default-features`; `apps/liminika/kit` keeps strictly orthogonal feature profiles (`default = []`, WASM-compatible out of the box and under `--features llm`, plus `crypto`, `fs`, `process`, `native`, `serve`, and `llama`), `0` direct OS I/O in `src/`, `0` direct `R0` deps (`Law R2 = 0`), and `Copy` `KitError`; `tools/bench` (`liminika-bench`) stays a zero-external-dep `Envelope` tool; no manifest `[features].default` may enable `debug-inspector`.
- **Default-Deny capability, `ffi/`-only polyglot terminal & air-gap purity**: `std::net` confined to `platform/net`; `std::fs` confined to `platform/fs` (`fs_io.rs`/`path_guard.rs`) and `platform/process/src/acl.rs` (`substrate/*`, `adapters/*`, `platform/{crypto,net}`, `apps/liminika/kit`, `apps/liminika/llama`, and `apps/liminika/cli/src/{commands,parse,env_cmd,serve,verify_conformance}.rs` contain zero `std::fs`); Static Zero-Use Enforcement fails closed whenever any allowlisted OS capability, external dependency, FFI `unsafe` file, declassification file, or `GLOBAL_IGNORE_ALLOWLIST` entry drops to zero actual uses; `polyglot_terminal` confines all non-Rust executable code strictly to `ffi/` (`0` outside `ffi/`, 3-bucket leaf-unit enforcement under `ffi/bindings/` supporting flat `<lang>/` and `4^d` folded `{native,vm,script,wasm}/<lang>/`); `declassify_constitution`, `NoRawStringInSecurityError` (including `Copy` `LmnkPackageError`, `WireProtocolError`, `GatewayError`, and `KitError`), and `<= 4` immediate subdirectories per non-exempt directory are enforced across the repository.
- **Unsafe & FFI boundary**: All 18 non-FFI crates enforce `#![forbid(unsafe_code)]`; `substrate/interpretation/ffi` consolidates audited `unsafe` inside `ffi_ptr.rs` (capped at `18` blocks under `EA-03`) and enforces `#![deny(unsafe_code)]`, `#![deny(unsafe_op_in_unsafe_fn)]`, mandatory `// SAFETY:` comments, root `ffi_guard`/`catch_unwind`, `0 c_void`, `0 assume_init`, and `0 float`.
- **Single-ledger constants & multi-domain purity**: `invariants.rs` raw numeric literal bans, zero floats across all 15 zero-float System crates (`Lv.0..=Lv.2`, `spec`, `codec`, `runtime`, `ffi`, `shadow`, `platform/*`, `apps/*`), pure LUT `fn`-ban in `crc32_lut.rs`, `Clearance::mint_verified` confinement, and external-domain vocabulary purity across `substrate/*` and `adapters/shadow`.
- **Verification Envelope integrity**: All **5/5 `ACTIVE` `Envelope Axioms`** (`EA-01..EA-05`) over cached `RustIr` in `RepoTree`, circular 4-layer path membership audit, all 23 top-level `INVARIANT_OBLIGATIONS` (`INV-01..23 [slug]`) mapped across 4 deterministic Envelope branches and 5 circular ring segments, offline `CITATION.cff` v1.2.0 schema check (`citation_cff_schema`), curated `BoundaryCell` ledger (Prefix-Free width-4 x depth-4 `MacroCell` 4-Tree, `15..=256` leaves with paired positive+veto test JOIN), Layer 2 semantic exception FK-JOIN (`SEMANTIC_EXCEPTIONS`), `design_rationale.md` link/token/sentinel freshness, `shadow.md` HTTP `/v1/*` route FK-JOIN against `handler.rs`, two-tier Tombstone Gate (`Permanent <= 8` + SemVer-expiring `Migration` with No-Ghost-Path Guard and positive-control canaries), transient audit-label prohibition (`scan_transient_audit_labels`) across production sources and public docs, `.gitignore` negation-unignore prohibition, `workflow_audit` (CI step uniqueness, Windows `shell: pwsh`/`cmd` guard under `defaults.run.shell: bash`, schedule-scope guards, `permissions:` checks, single serialized macOS job consolidation with 2-way Rust/C++ step isolation and zero redundant wasm32, and 4-way `--release` Shadow parity), workspace-wide unauthorized `#[ignore]` prohibition against `GLOBAL_IGNORE_ALLOWLIST`, complementary CI external-tool contracts (`EXTERNAL_TOOL_CONTRACTS`), case-insensitive copyleft prohibition, and self-tests in `cargo test --locked -p xtask`.
- **File hygiene & live map parity**: `<= 2,000` total lines/file (`MAX_FILE_TOTAL_LINES`), floored pure-integer relative-ratio hard ceiling on `xtask/src/` (`<= max(25,500, 36%)` against root System 17-crate prod LOC), advisory-only workspace `*/tests/*.rs` ratio metric (`max(35,500, 50%)` reference, never fails `--check`) and `--hotspots` soft pure-code folding advisory (`> 1,024` executable lines, never fails `--check`), `<= 120` columns, pure LF, two-line file+SPDX headers, zero raw CJK in source files, and up-to-date [`docs/maps/ARCHITECTURE_MAP.md`](../maps/ARCHITECTURE_MAP.md), [`docs/maps/VERIFICATION_MAP.md`](../maps/VERIFICATION_MAP.md), [`docs/maps/EXCISION_MAP.md`](../maps/EXCISION_MAP.md), [`docs/maps/BOUNDARY_CELL_MAP.md`](../maps/BOUNDARY_CELL_MAP.md), [`docs/maps/ALLOWLIST_MAP.md`](../maps/ALLOWLIST_MAP.md), [`docs/guides/design_rationale.md`](./design_rationale.md) sentinel summary, and [`ffi/abi_manifest.json`](../../ffi/abi_manifest.json).

---

## 3. Core Targets (`#![no_std]` & 11-Crate `wasm32`), Clippy & Rustdoc

Unset `RUSTFLAGS` before `wasm32-unknown-unknown` builds so x86-64 target features do not leak:

```bash
# Strict #![no_std] host builds (Lv.0..=Lv.2)
cargo rustc --locked -p liminika-liminal --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked -p liminika-kernel --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked -p liminika-core --no-default-features --lib --crate-type rlib -- -D warnings

# 11-crate WebAssembly portability (liminal, kernel, core, spec, codec, runtime, projection, shadow, llm, llama minimal, kit minimal & llm)
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-liminal --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-kernel --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-core --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-spec --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-codec --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-runtime --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-projection --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-shadow --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-shadow --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-llm --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-llama --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-kit --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked --target wasm32-unknown-unknown -p liminika-kit --no-default-features --features llm --lib --crate-type rlib -- -D warnings
# Optional debug-profile check (non-CI; verifies `debug-inspector` also builds on wasm32)
cargo check --locked --target wasm32-unknown-unknown -p liminika-runtime --all-features

# Clippy (-D warnings) across default, all-features, minimal adapter/llama/kit profiles, and decoupled eval
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo clippy --locked -p liminika-shadow --no-default-features --all-targets -- -D warnings
cargo clippy --locked -p liminika-llm --no-default-features --all-targets -- -D warnings
cargo clippy --locked -p liminika-llama --no-default-features --all-targets -- -D warnings
cargo clippy --locked -p liminika-kit --no-default-features --all-targets -- -D warnings
cargo clippy --locked -p liminika-kit --no-default-features --features crypto --all-targets -- -D warnings
cargo clippy --locked -p liminika-kit --no-default-features --features fs --all-targets -- -D warnings
cargo clippy --locked -p liminika-kit --no-default-features --features process --all-targets -- -D warnings
cargo clippy --locked -p liminika-kit --no-default-features --features serve --all-targets -- -D warnings
cargo clippy --locked -p liminika-kit --no-default-features --features native --all-targets -- -D warnings
cargo clippy --locked -p liminika-kit --no-default-features --features llm --all-targets -- -D warnings
cargo clippy --locked --manifest-path archive/eval/candle_eval/Cargo.toml --all-targets -- -D warnings
cargo clippy --locked --manifest-path archive/eval/candle_eval/Cargo.toml --all-targets --features cuda -- -D warnings
cargo xtask --check-unix  # Linux x86_64-unknown-linux-gnu cross-target Clippy + rustdoc -D warnings

# Clean rustdoc with warnings denied
rm -rf target/doc
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --workspace --all-features -j 1
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p liminika-shadow --no-default-features -j 1
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p liminika-llm --no-default-features -j 1
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p liminika-kit --no-default-features -j 1
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p liminika-kit --no-default-features --features serve -j 1
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p liminika-kit --no-default-features --features native -j 1
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p liminika-kit --no-default-features --features llm -j 1
```

---

## 4. Unit, Integration, Doc, Zero-Alloc & AVX2+FMA Suites

```bash
# Full unified workspace and minimal non-LLM / adapter unit, integration, and doc tests
cargo test --locked --workspace --all-targets --all-features
cargo test --locked --workspace --doc --all-features
cargo test --locked -p liminika-shadow --no-default-features
cargo test --locked -p liminika-llm --no-default-features
cargo test --locked -p liminika-kit --no-default-features
cargo test --locked -p liminika-kit --no-default-features --features serve
cargo test --locked -p liminika-kit --no-default-features --features native

# Zero-heap-allocation proofs (0 calls / 0 B on kernel, core, ffi, and runtime nominal turns)
cargo test --locked -p liminika-kernel --test zero_alloc
cargo test --locked -p liminika-core --test zero_alloc_and_bench
cargo test --locked -p liminika-ffi --test zero_alloc
cargo test --locked -p liminika-runtime --test zero_alloc
cargo test --locked -p liminika-runtime --test shadow_cas_properties
cargo test --locked -p liminika-runtime --test multi_parent_window_recall
cargo test --locked -p liminika-runtime --test trace_verify_replay
cargo test --locked -p liminika-runtime --test shadow_replay_and_mirror
cargo test --locked -p liminika-runtime --test chained_segment_replay

# Dynamic Verification Envelope: whole-view deterministic simulation + 22-category Hit-Count Guard + ddmin shrinker
# (override seed/count with LMNK_DST_SEED / LMNK_DST_SEEDS; runs < 1 s in CI)
cargo test --locked -p liminika-runtime --test whole_view_dst

# Local / Release Performance Anomaly Radar (decoupled from --ci-local; 1 discarded warmup + 5-run
# Release median / best / Tukey IQR; --avx2 uses `-C target-feature=+avx2,+fma`;
# OR rule: median >= 100.0 ns || > +15.0% || > +15.0 ns vs 65.23 ns default / 64.68 ns --avx2)
cargo xtask --perf-radar
cargo xtask --perf-radar --avx2

# Standing --release Shadow real-machine & seeded dynamic conformance suite (also run via `cargo xtask --verify-shadow` and default `--ci-local`; 3-OS CI also runs `cargo test --locked --release -p liminika-bench`, invoked locally via `--ci-local --bench`; see `docs/guides/shadow.md`)
cargo test --locked --release -p liminika-shadow --tests
cargo test --locked --release -p liminika-platform-fs --lib
cargo test --locked --release -p liminika-platform-net --lib
cargo test --locked --release -p liminika-llm --lib json_event
cargo test --locked --release -p liminika-llama --test fault_injection_and_confinement --test loopback_socket --test wire_replay --test stream_arbiter_stress
cargo test --locked --release -p liminika-kit --all-features --test verify_conformance_controls --test gateway_contract_and_tcp_e2e --test shadow_composite_gateway_e2e --test shadow_llama_composite_e2e --test shadow_llama_retained_e2e --test app_sandbox_runtime_e2e --test retained_long_horizon_stress --test integrity_verify_conformance --test environment_e2e
cargo test --locked --release -p liminika-cli --test serve_e2e --test env_resilience_e2e --test env_cmd_e2e
cargo run --locked --release -p liminika-cli -- verify --conformance --target all --seeds 32 --steps 16 --json

# AVX2 + FMA SIMD auto-vectorization check (x86_64; unset RUSTFLAGS immediately after)
RUSTFLAGS="-C target-feature=+avx2,+fma" \
  cargo clippy --locked -p liminika-kernel -p liminika-core --all-targets --all-features -- -D warnings
RUSTFLAGS="-C target-feature=+avx2,+fma" \
  cargo test --locked -p liminika-kernel -p liminika-core --lib --tests --all-features
```

---

## 5. Strict Provenance Miri (4 Crates, UB = 0)

Pinned nightly Miri validates strict pointer provenance and symbolic alignment strictly across the 4 low-level crates (`liminal`, `kernel`, `core`, `ffi`; `substrate/interpretation/runtime` DST runs under native `cargo test`, not Miri):

```bash
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-liminal --lib --tests
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-kernel --lib --tests
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-core --lib --tests
MIRIFLAGS="-Zmiri-symbolic-alignment-check -Zmiri-strict-provenance" \
  cargo +nightly-2026-11-20 miri test --locked -p liminika-ffi --lib --tests
```

On Windows, if the global Miri sysroot cache is read-only or locked, set `MIRI_SYSROOT` to a workspace-local `target/miri-sysroot` and run `cargo +nightly-2026-11-20 miri setup` first. When invoking from `cmd.exe`, always quote the assignment (`set "MIRI_SYSROOT=<path>"`) so a trailing space before `&&` does not cause `os error 3`.

---

## 6. Native C11 / C++20 CTest & Header Self-Containment (`ffi/`)

```bash
# 1. Build liminika-ffi static/shared libraries
cargo build --locked --release -p liminika-ffi

# 2. Configure, build, and test C11 example + C++20 smoke/adversarial + Python ctypes adversarial suites (6/6 with -DLMNK_TEST_SHARED=ON; 3/3 static with OFF)
cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release -DLMNK_TEST_SHARED=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error

# 3. Strict C11/C++20 header self-containment & clang-format check
cargo xtask --check-cpp        # Native Clang/GCC
cargo xtask --check-cpp=wsl    # Windows opt-in WSL Linux GCC/G++
```

On Linux, CI additionally builds and runs CTest with `-fsanitize=address,undefined -fno-omit-frame-pointer`. On Windows MSVC (`vcvars64.bat`, `-G "NMake Makefiles"`), each header under `ffi/include/liminika/` (`liminika.h`, `lmnk_config.h`, `lmnk_types.h`, `lmnk_abi.h`) is verified cleanly with `/std:c11 /TC /W4 /WX` and `/std:c++20 /TP /W4 /WX /permissive-` (zero `/wd4324`). See [`docs/specs/c_abi_spec.md`](../specs/c_abi_spec.md) for the full C-ABI contract.

---

## 7. Spec Validation E2E, Fuzz Targets & 3-Layer CI

### Spec & Package CLI E2E (`examples/spec/`)

Mirrors the `spec-validation` CI job across all tracked `.lmnk` files:

```bash
for f in examples/spec/*.lmnk; do
  cargo run --locked -p liminika-cli -- check "$f"
  cargo run --locked -p liminika-cli -- inspect "$f" --mermaid | grep -q '^flowchart TD$'
  cargo run --locked -p liminika-cli -- hash "$f"
done
```

### Continuous Fuzzing (`fuzz/`)

`fuzz/` is an isolated Cargo workspace defining seven `libfuzzer-sys` targets under `fuzz/fuzz_targets/`:

- `lmnk_spec`: Structure-aware `.lmnk 1.0` multi-parent DAG lexer, parser, validator, `detach_local()`, canonical renderer, `compile_spec_to_blueprint()`, and `TopologyGraph::from_blueprint()`.
- `lmnkc_container`: Structure-aware untrusted unified `LMNK` Container (`0x0000_0200`) binary container parsing (`ContainerView::parse`), standalone `.lmnkb` + `ArtifactProvenance` + `0x0500`/`0x0501` folded retained node decoding and admission policy evaluation, `.lmnkc` v1 calibration decoding, Level-1 `LMNK` (`profile = 3`, incl. `0x0404`/`0x0405`) traces, Level-2 `LMSR` AEAD replay snapshots, and `LMSN` confined retained node seals (including 3-way `LMSL <-> LMSR <-> LMSN` cross-format transplant rejection).
- `lmnkl_state`: Structure-aware untrusted `LMSL` Per-File Slot Seal and inner `.lmnkl` dormant state decoding, self-framing, downgrade, and 3-section epoch parity checks.
- `lmnkp_package`: Structure-aware untrusted 4-element `.lmnkp` Store-ZIP parsing (`source.lmnk`, optional 64 B-aligned `base.lmnkb`, `resources/*.bin`, `integrity.lmnkhash` / `signature.lmnksig` framing and legacy rejection) and three-stage validation check (including Stage 1 `.lmnkl`/`.lmnkc` rejection).
- `kernel_taint_diff`: Differential `Lv.1` kernel taint & confinement verification against an independent naive set model (`INV-08`).
- `ffi_abi_diff`: Differential `0x0000_0B00` 18-export C-ABI parity verification against safe Rust (`INV-17`).
- `llama_wire_parser`: Untrusted HTTP/1.1 + SSE + JSON stream parsing for `adapters/llm` / `apps/liminika/llama`.

Run on Linux/macOS with nightly `cargo-fuzz`:

```bash
cd fuzz && cargo +nightly fuzz run lmnkc_container
```

### Three-Layer GitHub Actions CI (`.github/workflows/`)

- **Layer 1 (`ci.yml` — `license-ip-gate` + decoupled `eval-supply-chain-gate`)**: `license-ip-gate` is mandatory on every PR, push, and weekly `schedule:` run (frozen archive path diff gate for `CITATION.cff` / `docs/paper/` / `archive/fixtures/` / `archive/eval/benchmarks.md` / `adapters/llm/src/pooling/startup_prior_probes.txt`, offline `xtask --check` frozen SHA-256 + envelope audit on scheduled runs, fail-closed `cargo deny --locked` across root `deny.toml`, and `cargo run --locked -p xtask -- --check-copyleft`). `eval-supply-chain-gate` audits `archive/eval/candle_eval/deny.toml` on `ubuntu-latest` strictly on `eval`-path changes and scheduled runs without blocking unrelated core PRs.
- **Layer 2 (`ci.yml` — path-filtered read-only jobs, `contents: read`, `persist-credentials: false`)**: `hygiene-and-arch-check` (`xtask --fix --check`, dynamic workspace + `archive/eval/candle_eval` + `fuzz` + `ffi/` version parity, `xtask --check` including offline `CITATION.cff` v1.2.0 schema validation, `polyglot_terminal`, `workflow_audit`, and Static Zero-Use Enforcement, and `cargo test --locked -p xtask`, triggered by `tools/**` as well as core paths), `cpp-build-matrix` (Linux/Windows with `-DLMNK_TEST_SHARED=ON` running C11/C++20/Python CTest, Windows `-G "NMake Makefiles"`, and Linux ASan/UBSan), `rust-check-matrix` (Linux/Windows including `tools/bench/**` via `rust:` filter + 11-crate `wasm32` + `liminika-shadow`/`liminika-llm`/`liminika-llama`/`liminika-kit` minimal & orthogonal profiles + AVX2/FMA + rustdoc + Linux `fuzz/` compile check + symmetric `--release` Shadow/platform/llama/kit/cli/`liminika-bench` soak, env-resilience & `verify --conformance --target all` checks), `macos-unified-check` (single serialized macOS job with 2-way step isolation: native macOS Clippy/doc/nextest + identical symmetric `--release` Shadow/env-resilience/`liminika-bench`/`verify --conformance` checks on `rust` [incl. `tools/bench/**`] changes while delegating OS-independent `wasm32`/`no_std`/minimal-profile builds to Linux/Windows, and Apple Clang C11/C++20 + CMake Static/Shared FFI CTest on `cpp` changes), `miri` (4 low-level crates gated on `miri`-scope paths), `msrv-check` (`1.100.0` incl. `liminika-bench` and `liminika-shadow`/`liminika-llm`/`liminika-llama`/`liminika-kit` minimal & orthogonal profiles), `weekly-stable-rust-check` (`schedule:`-only latest-`stable` fmt/11-crate wasm32/clippy/rustdoc/nextest + identical 4-way symmetric `--release` Shadow/env-resilience/`liminika-bench`/`verify --conformance` regression watch), `spec-validation` (CLI build + `examples/spec/` `.lmnk` & `.lmnkp` BLAKE3/Ed25519 E2E gated on `spec`-scope paths), and `docs-check` (`lychee --offline` across `**/*.md` and `.github/SECURITY.md`). `cargo xtask --ci-local --bench` runs Release `liminika-bench` tests and `validate-packs` locally, and `--eval` mirrors both `candle_eval` and Release `liminika-bench`. See also the [Shadow Guide](./shadow.md).
- **Layer 3 (`autofix.yml` — standalone workflow)**: On-demand `cargo xtask --fix` + `--sync-maps` refresh committing directly for same-repo branches (with `persist-credentials: false` across all workflows and scoped push header) or uploading an `autofix.patch` artifact for external forks.
- **Supply-Chain Pinning**: Every third-party GitHub Action across `.github/workflows/` is pinned to an immutable 40-character commit SHA (with version tag comments); when upgrading an action, update it to a verified full commit SHA rather than a mutable tag.
