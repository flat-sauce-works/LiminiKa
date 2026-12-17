# Contributing to LiminiKa

LiminiKa is a personal, experimental playground exploring domain-agnostic boundary control runtimes and local LLM steering. Code is dual-licensed under **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** and documentation under **[CC BY 4.0](LICENSE-CC-BY-4.0)** so that anyone can freely explore, reuse, or take the ideas in their own direction.

For a concise summary of crate boundaries, hard invariants, and verification commands, see [`AGENTS.md`](./AGENTS.md), [`docs/maps/ARCHITECTURE_MAP.md`](./docs/maps/ARCHITECTURE_MAP.md), and [`docs/maps/VERIFICATION_MAP.md`](./docs/maps/VERIFICATION_MAP.md).

## Fork-First Approach

Because this repository evolves at the author's personal pace—including frequent, large breaking changes and occasional ground-up redesigns—**forking is the recommended path** for independent experiments, new features, or alternative directions. Working in your own fork gives you complete freedom without waiting on upstream alignment.

Upstream contributions are kept intentionally light and low-pressure:

- **What fits upstream well**: Bug reports, focused bug fixes, typos, documentation improvements, and ideas or questions shared in **[Issues](https://github.com/flat-sauce-works/LiminiKa/issues)** or **[GitHub Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions)** (English or Japanese are both welcome).
- **No merge guarantee**: To keep upstream nimble and faithful to ongoing personal experiments, uncoordinated feature PRs or PRs that pull the design in a different direction may be left unmerged or closed—even when the code is solid. You are always welcome to keep and grow the change in your own fork.
- **No obligation**: Aside from keeping licensing and intellectual property clean, there are no deadlines, review SLAs, or maintenance obligations for either contributors or the author.

---

## Intellectual Property & License Boundaries (Mandatory)

Keeping the repository permanently open and legally clear is the one non-negotiable requirement, enforced on every Pull Request by the **`License & IP Gate (Mandatory)`** (`license-ip-gate`) CI check.

- **Submission agreement**: By opening a Pull Request, you agree that code contributions are dual-licensed under **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)**, and documentation contributions under **[CC BY 4.0](LICENSE-CC-BY-4.0)**.
- **Prohibited sources**: Do not submit, adapt, or derive code from:
  - **Copyleft licenses** (GPL, LGPL, AGPL, SSPL, or similar reciprocal licenses)
  - **Non-commercial or restrictive terms** (e.g., CC-BY-NC, proprietary code, reverse-engineered binaries)
  - **Ambiguous origins** (code with unclear or missing license terms)
- **Original or permissive only**: All submitted code must be original or sourced strictly from permissively licensed projects (MIT, Apache-2.0, BSD, ISC, Zlib).
- **Dependencies**: Any new dependencies in `Cargo.toml` or `ffi/CMakeLists.txt` must use permissive licenses. Rust dependencies and source files are checked automatically by `license-ip-gate` (`cargo-deny` across root `deny.toml`, `apps/liminika/llama/deny.toml`, and `archive/eval/candle_eval/deny.toml`, plus `cargo xtask --check-copyleft`) in CI.

---

## Architectural Invariants & Code Hygiene

- **Target branch**: Open Pull Requests against the **`develop`** branch (`main` holds release snapshots).
- **Toolchain baseline**: Rust **Edition 2024**, MSRV **`1.100.0`**, **`resolver = "3"`**.
- **3-role, 12-crate boundary** (11 root workspace crates + isolated `apps/liminika/llama`, governed by `xtask/` `Envelope`):
  - `crates/` (`Abstraction`: `liminal`, `kernel`, `core`, `spec`, `host`, `store`, `cli`, `ffi`) stays 100% domain-agnostic with zero LLM code and must never depend on `adapters/`, `bridges/`, or `xtask`.
  - `substrate/interpretation/spec`, `substrate/interpretation/runtime`, and `adapters/projection` remain zero external dependencies and zero `std::fs` (WASM-compatible); `adapters/llm` also keeps zero `std::fs`; isolated `apps/liminika/llama` (`Realization`) keeps zero external crates, zero `std::fs`, and isolates `std::net` strictly to `transport.rs`.
  - `platform/fs` is the sole crate permitted external cryptographic dependencies (`blake3`, `ed25519-dalek`, `getrandom`, `sha2`, `zeroize`); never add custom crypto.
  - `substrate/interpretation/ffi` depends strictly on `crates/{liminal,kernel,core}` (`0` external deps, `0` alloc, `0` float, `0 void*`).
- **Unsafe code policy**: All 11 non-FFI crates (10 root crates + isolated `apps/liminika/llama`) enforce `#![forbid(unsafe_code)]`. Minimal audited `unsafe` is confined strictly to `substrate/interpretation/ffi` (`ffi_ptr.rs`, capped at `19` blocks under `EA-03`) with `#![deny(unsafe_code)]`, `#![deny(unsafe_op_in_unsafe_fn)]`, `// SAFETY:` comments, and root `ffi_guard`/`catch_unwind`.
- **Single-ledger constants**: Structural, fixed-point, and container framing constants belong in `substrate/abstraction/liminal/src/invariants.rs` and each crate's `invariants.rs`.
- **Frozen archives**: Do not modify `CITATION.cff`, `docs/paper/`, `archive/fixtures/`, `archive/eval/benchmarks.md`, or `adapters/llm/src/pooling/startup_prior_probes.txt`.
- **Formatting & language**: Pure LF (`\n`), `<= 120` columns (`.rs`/`.lmnk`), `<= 100` columns (C/C++), `< 2,000` prod LOC/file, two-line file + SPDX headers on source/config files (not on Markdown), and English comments/identifiers in source files (Issues, PRs, and Discussions are welcome in **English or Japanese**).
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
cargo fmt --manifest-path apps/liminika/llama/Cargo.toml -- --check
cargo deny --locked check advisories bans licenses sources
cargo deny --locked --manifest-path apps/liminika/llama/Cargo.toml --config apps/liminika/llama/deny.toml check advisories bans licenses sources
cargo deny --locked --manifest-path archive/eval/candle_eval/Cargo.toml --config archive/eval/candle_eval/deny.toml check advisories bans licenses sources
cargo xtask --ci-local --skip-deny
cargo xtask --check --hotspots
cargo xtask --check-copyleft
cargo xtask --check-cpp
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo clippy --locked -p liminika-llm --no-default-features --all-targets -- -D warnings
cargo clippy --locked --manifest-path apps/liminika/llama/Cargo.toml --all-targets -- -D warnings
cargo test --locked --workspace --all-targets --all-features
cargo test --locked --workspace --doc --all-features
cargo test --locked --manifest-path apps/liminika/llama/Cargo.toml --all-targets
cargo test --locked --manifest-path apps/liminika/llama/Cargo.toml --doc
```

### Native C11 / C++20 C-ABI Checks (`ffi/`)

Build `liminika-ffi` in release mode first so CMake can link all 13 exported symbols (on Windows, run inside a Visual Studio x64 Developer Command Prompt / `vcvars64.bat`):

```bash
cargo build --locked --release -p liminika-ffi
cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

---

## Larger Proposals

For major architectural changes, new subsystems, or alternative directions, please start a thread in [GitHub Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions) or an [Issue](https://github.com/flat-sauce-works/LiminiKa/issues) before investing time in an upstream PR—or build freely in your own fork and share a link in Discussions. Uncoordinated PRs that alter the project's scope or direction may be closed without merging.
