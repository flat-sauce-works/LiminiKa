# Contributing to LiminiKa

LiminiKa is a personal, experimental playground exploring boundary-centric runtime architectures and local LLM steering. Code is dual-licensed under **[MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE)** and documentation under **[CC BY 4.0](LICENSE-CC-BY-4.0)** so that anyone can freely explore, reuse, or take the ideas in their own direction.

## Fork-First Approach

Because this repository evolves at the author's personal pace—including frequent, large breaking changes and occasional ground-up redesigns—**forking is the recommended path** for independent experiments, new features, or alternative directions. Working in your own fork gives you complete freedom without waiting on upstream alignment.

Upstream contributions are kept intentionally light and low-pressure:

- **What fits upstream well**: Bug reports, focused bug fixes, typos, documentation improvements, and ideas or questions shared in **[Issues](https://github.com/flat-sauce-works/LiminiKa/issues)** or **[GitHub Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions)** (English or Japanese are both welcome).
- **No merge guarantee**: To keep upstream nimble and faithful to ongoing personal experiments, uncoordinated feature PRs or PRs that pull the design in a different direction may be left unmerged or closed—even when the code is solid. Nothing personal; you are always welcome to keep and grow the change in your own fork.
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
- **Dependencies**: Any new dependencies in `Cargo.toml` or `CMakeLists.txt` must use permissive licenses. Rust dependencies and source files are checked automatically by `license-ip-gate` (`cargo-deny` and a copyleft keyword scan) in CI.

---

## Asynchronous Workflow & Code Hygiene

- **Target branch**: Open Pull Requests against the **`develop`** branch (`main` holds release-ready snapshots).
- **Minimal PR descriptions**: A single sentence explaining what you fixed or improved is plenty.
- **Small, scoped PRs**: Focused bug fixes and documentation updates are easiest to review and merge. For broader experiments or alternate designs, a fork or a thread in [GitHub Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions) is usually a better home than an upstream PR.
- **Low-pressure & red CI is fine**: If you do open an upstream PR, there is zero obligation to polish or maintain it long-term. Outside `license-ip-gate`, failing hygiene, formatting, or build checks are not treated as rejections—leave them as-is if you do not want to chase them.
- **Toolchain baseline**: Rust **Edition 2024**, MSRV **`1.100.0`** (`resolver = "3"`).
- **Formatting & hygiene**: Pure LF (`\n`) line endings, `<= 120` characters per line, two-line file + SPDX headers on source/config files, and zero raw CJK characters in source files (keep source comments and identifiers in English; Issues, PRs, and [Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions) are welcome in **English or Japanese**).
- **Zero manual formatting pressure**: You do not need to align LF line endings, two-line SPDX headers, `cargo fmt`, or `clang-format` by hand before opening a PR. Regular CI stays fast and read-only (`contents: read`), while routine formatting and header fixes can be applied on demand via `cargo xtask --fix` or the standalone `autofix` workflow (which commits directly for same-repo branches or attaches an `autofix.patch` artifact for fork PRs).

---

## Optional Local Checks

Running checks locally is completely optional—CI handles validation automatically on PRs. If you prefer to test locally in your fork or before opening a PR (see [Testing & Verification](./docs/dev/testing.md) for the full verification matrix):

### One-Command Hygiene & Formatting Fixer

```bash
cargo xtask --fix
```

Normalizes text files to LF, inserts or repairs two-line file + SPDX headers (never overwriting non-standard SPDX headers), and runs `cargo fmt`, `rustfmt`, and `clang-format` (if installed). Pass `cargo xtask --fix --check` for a read-only verification pass.

### Rust Workspace, Static Architecture & Optional C/C++ Checks

```bash
cargo fmt --all -- --check
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo deny check licenses bans sources
cargo xtask --check --audit
cargo xtask --check-cpp
```

### Native C11 / C++20 C-ABI Checks

Build `liminika-core` in release mode first so CMake can link the static library (on Windows, run from a Developer Command Prompt / `vcvars64.bat`):

```bash
cargo build --locked --release -p liminika-core
cmake -B build -S .
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

---

## Larger Proposals

For major architectural changes, new subsystems, or alternative directions, please start a thread in [GitHub Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions) or an [Issue](https://github.com/flat-sauce-works/LiminiKa/issues) before investing time in an upstream PR—or, even better, build it freely in your own fork and share a link in Discussions if you would like to show it off. Uncoordinated PRs that change the project's scope or direction may be closed without merging.
