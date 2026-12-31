# Contributing to LiminiKa

LiminiKa is a personal, experimental playground exploring domain-agnostic boundary control runtimes and local LLM steering. Code is dual-licensed under **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** and documentation under **[CC BY 4.0](LICENSE-CC-BY-4.0)** so that anyone can freely explore, reuse, or take the ideas in their own direction.

For a concise summary of crate boundaries, hard invariants, design rationale, and verification commands, see [`AGENTS.md`](./AGENTS.md), [`docs/guides/design_rationale.md`](./docs/guides/design_rationale.md), [`docs/maps/ARCHITECTURE_MAP.md`](./docs/maps/ARCHITECTURE_MAP.md), [`docs/maps/VERIFICATION_MAP.md`](./docs/maps/VERIFICATION_MAP.md), and [`docs/maps/ALLOWLIST_MAP.md`](./docs/maps/ALLOWLIST_MAP.md).

## Fork-First Approach

LiminiKa is built openly under permissive licenses so you can explore, remix, or take its boundary control ideas in whatever direction sparks your curiosity. Because upstream moves at the author's personal pace—including breaking pre-1.0 refinements and occasional ground-up redesigns—**forking is the warmest and fastest path** for independent experiments, custom adapters, or new features, giving you full creative freedom without waiting on upstream alignment.

Upstream contributions are kept intentionally light, welcoming, and low-pressure:

- **What fits upstream well**: Bug reports, focused bug fixes, typos, documentation improvements, and ideas, questions, or links to your fork shared in **[Issues](https://github.com/flat-sauce-works/LiminiKa/issues)** or **[GitHub Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions)** (English or Japanese are both welcome).
- **Fortress Core, Open Ecosystem**: Keeping licensing and intellectual property clean (`license-ip-gate`) is the sole mandatory gate. Tests, static `xtask` gates, and auto-generated maps exist as a **safety net** so humans and AI-assisted contributors can experiment boldly without silently breaking confinement or portability. Draft or red experimental PRs are welcome for discussion and learning; upstream merges remain at the maintainer's discretion, and forking is always encouraged.
- **No merge guarantee**: To keep upstream focused and nimble during ongoing experiments, uncoordinated feature PRs or PRs that pull the design in a different direction may be left unmerged or closed—even when the implementation is solid. You are always warmly encouraged to keep growing the idea in your own fork and share it in Discussions.
- **No obligation**: Aside from keeping licensing and intellectual property clean, there are no deadlines, review SLAs, or maintenance obligations for either contributors or the author.

---

## Intellectual Property & License Boundaries (Mandatory)

Keeping the repository permanently open and legally clear is the one non-negotiable requirement, enforced on every Pull Request by the **`License & IP Gate (Mandatory)`** (`license-ip-gate`) CI check.

- **Submission agreement (active Inbound = Outbound)**: By opening a Pull Request, you agree that code contributions are licensed under the currently active **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** terms, and documentation contributions under **[CC BY 4.0](LICENSE-CC-BY-4.0)**.
- **Planned `v1.0.0` optional `CC0-1.0` addition (not yet in effect; non-binding)**: At the `v1.0.0` release, LiminiKa plans to add `CC0-1.0` as an optional choice alongside the existing permissive licenses (code: `CC0-1.0 OR MIT OR Apache-2.0`; documentation: `CC0-1.0 OR CC-BY-4.0`; no trademark restrictions). This future plan does **not** alter the current submission agreement above and does not imply retroactive relicensing of existing contributions without contributor consent.
- **Prohibited sources**: Do not submit, adapt, or derive code from:
  - **Copyleft licenses** (GPL, LGPL, AGPL, SSPL, or similar reciprocal licenses)
  - **Non-commercial or restrictive terms** (e.g., CC-BY-NC, proprietary code, reverse-engineered binaries)
  - **Ambiguous origins** (code with unclear or missing license terms)
- **Original or permissive only**: All submitted code must be original or sourced strictly from permissively licensed projects (MIT, Apache-2.0, BSD, ISC, Zlib).
- **Dependencies**: Any new dependencies in `Cargo.toml` or `ffi/CMakeLists.txt` must use permissive licenses. Rust dependencies and source files are checked automatically in CI by `license-ip-gate` (`cargo-deny` across root `deny.toml` plus `cargo xtask --check-copyleft`) and decoupled `eval-supply-chain-gate` (`archive/eval/candle_eval/deny.toml`).

---

## Architectural Invariants & Code Hygiene

- **Target branch**: Open Pull Requests against the **`develop`** branch (`main` holds release snapshots).
- **Toolchain baseline**: Rust **Edition 2024**, MSRV **`1.100.0`**, **`resolver = "3"`**.
- **5-tier, 19-crate unified workspace** (`17` System crates + `2` `Envelope` tooling crates: `liminika-bench` and `xtask`, with `<= 4` immediate subdirectories per non-exempt directory and zero non-Rust executable code outside `ffi/`):
  - `substrate/` (`abstraction/{liminal,kernel,core}` + `interpretation/{spec,codec,runtime,ffi}`) stays 100% domain-agnostic with zero LLM code and zero external dependencies (`Law R2 = 0`, `Law R3 = 0`).
  - `substrate/abstraction/*`, `substrate/interpretation/{spec,codec,runtime}`, `adapters/{projection,shadow,llm}`, and `liminika-kit --no-default-features` remain zero external dependencies and zero OS I/O (`10` WASM-compatible crates).
  - `platform/crypto` is the sole crate permitted external cryptographic dependencies (`blake3`, `chacha20poly1305`, `ed25519-dalek`, `getrandom`, `subtle`, `zeroize`); never add custom crypto. `platform/{fs,crypto,net,process}` confine environment-dependent OS and cryptographic logic into four single-capability layers strictly over `liminika-codec` (`0 runtime`, `0` cross-platform or adapter dependencies).
  - `substrate/interpretation/ffi` depends strictly on `substrate/abstraction/{liminal,kernel,core}` (`0` external deps, `0` codec/runtime dep, `0` alloc, `0` float, `0 void*`).
  - `apps/liminika/{cli,kit,llama}` wire official `R2` workflows over `substrate/` + `adapters/` + `platform/` (`liminika-kit` defaults to `default = ["native", "serve", "llama"]` with `--no-default-features` as the 10th `wasm32` non-LLM crate, `0` direct OS I/O in `src/`, `Law R2 = 0`, `Copy` `KitError`, and zero synthetic `Clearance` forging; `liminika-llama` keeps `0 platform/{fs,crypto,process}`).
- **Unsafe code policy**: All 18 non-FFI crates enforce `#![forbid(unsafe_code)]`. Minimal audited `unsafe` is confined strictly to `substrate/interpretation/ffi` (`ffi_ptr.rs`, capped at `18` blocks under `EA-03`) with `#![deny(unsafe_code)]`, `#![deny(unsafe_op_in_unsafe_fn)]`, `// SAFETY:` comments, and root `ffi_guard`/`catch_unwind`.
- **Single-ledger constants**: Structural, fixed-point, and container framing constants belong in `substrate/abstraction/liminal/src/invariants.rs` and each crate's `invariants.rs`.
- **Frozen archives**: Do not modify `CITATION.cff`, `docs/paper/`, `archive/fixtures/`, `archive/eval/benchmarks.md`, or `adapters/llm/src/pooling/startup_prior_probes.txt`.
- **Formatting & language**: Pure LF (`\n`), `<= 120` columns (`.rs`/`.lmnk`), `<= 100` columns (C/C++), `<= 2,000` total lines/file, two-line file + SPDX headers on source/config files (not on Markdown), and English comments/identifiers in source files (Issues, PRs, and Discussions are welcome in **English or Japanese**).
- **Low-pressure & automated hygiene**: Outside `license-ip-gate`, failing formatting or build checks are never treated as rejections. Routine formatting and header normalization can be applied locally via `cargo xtask --fix` or on demand via the standalone `autofix` workflow.

---

## Optional Local Checks

Running checks locally is optional—CI validates PRs automatically. See [`docs/guides/testing.md`](./docs/guides/testing.md) for the complete matrix.

### One-Command Hygiene & Formatting Fixer

```bash
cargo xtask --fix
```

Normalizes text files to LF, repairs two-line file + SPDX headers on non-frozen files, and runs `cargo fmt`, `rustfmt`, and `clang-format` (if installed). Pass `cargo xtask --fix --check` for read-only verification.

### Rust Workspace, Static Architecture, WASM & Optional Miri Checks

```bash
cargo fmt --all -- --check
cargo deny --locked check advisories bans licenses sources
cargo deny --locked --manifest-path archive/eval/candle_eval/Cargo.toml --config archive/eval/candle_eval/deny.toml check advisories bans licenses sources
cargo xtask --ci-local --skip-deny
cargo xtask --perf-radar
cargo xtask --check --hotspots
cargo xtask --check-copyleft
cargo xtask --check-cpp
cargo test --locked -p liminika-bench --all-targets
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo clippy --locked -p liminika-shadow --no-default-features --all-targets -- -D warnings
cargo clippy --locked -p liminika-llm --no-default-features --all-targets -- -D warnings
cargo clippy --locked -p liminika-kit --no-default-features --all-targets -- -D warnings
cargo test --locked --workspace --all-targets --all-features
cargo test --locked --workspace --doc --all-features
```

### Native C11 / C++20 C-ABI Checks (`ffi/`)

Build `liminika-ffi` in release mode first so CMake can link all 18 exported symbols (on Windows, run inside a Visual Studio x64 Developer Command Prompt / `vcvars64.bat`):

```bash
cargo build --locked --release -p liminika-ffi
cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

---

## Larger Proposals

For major architectural changes, new subsystems, or alternative directions, please start a thread in [GitHub Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions) or an [Issue](https://github.com/flat-sauce-works/LiminiKa/issues) before investing time in an upstream PR—or build freely in your own fork and share a link in Discussions. Uncoordinated PRs that alter the project's scope or direction may be closed without merging.
