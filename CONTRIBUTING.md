# Contributing to LiminiKa

LiminiKa is an experimental, asynchronous research project exploring local LLM steering and runtime architectures. Contributions are structured around a low-pressure, no-obligation workflow: you can share work in any state, leave it unfinished, or pick up someone else's partial idea at any time.

Aside from keeping licensing and intellectual property clean, there are no rigid rules, deadlines, or maintenance obligations.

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
- **Minimal PR descriptions**: A single sentence explaining what you changed or tried is plenty.
- **Drafts & partial work**: Draft PRs and unfinished experiments are welcome anytime, with zero obligation to polish or maintain them.
- **Red CI is fine**: Outside `license-ip-gate`, failing hygiene, formatting, or build checks are not treated as rejections—leave them as-is if you do not want to chase them; someone else can pick them up later.
- **Toolchain baseline**: Rust **Edition 2024**, MSRV **`1.100.0`** (`resolver = "3"`).
- **Formatting & hygiene**: Pure LF (`\n`) line endings, `<= 120` characters per line, two-line file + SPDX headers on source/config files, and zero raw CJK characters in source files (keep source comments and identifiers in English; Issues, PRs, and [Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions) are welcome in **English or Japanese**).
- **Zero manual formatting pressure**: You do not need to align LF line endings, two-line SPDX headers, `cargo fmt`, or `clang-format` by hand before opening a PR. Regular CI stays fast and read-only (`contents: read`), while maintainers can apply all routine formatting and header fixes on demand via `cargo xtask --fix` or the standalone `autofix` workflow (which commits directly for same-repo branches or attaches an `autofix.patch` artifact for fork PRs).

---

## Optional Local Checks

Running checks locally before opening a PR is completely optional—CI handles validation automatically. If you prefer to polish or test locally (see [Testing & Verification](./docs/dev/testing.md) for the full verification matrix):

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

For major architectural changes or redesigns, opening an [Issue](https://github.com/flat-sauce-works/LiminiKa/issues) or a thread in [GitHub Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions) first is helpful to avoid duplicated effort, though exploratory PRs are always welcome.
