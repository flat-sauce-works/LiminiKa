# Security Policy

## Supported Versions

LiminiKa is a pre-1.0 experimental prototype. Security fixes are provided on a best-effort basis for the active release line only:

| Version | Supported |
| :--- | :--- |
| `0.8.x` | Best-effort |
| `< 0.8.0` | Unsupported |

## Reporting a Vulnerability

Please **do not** report suspected security vulnerabilities in public Issues or Discussions.

Instead, use GitHub's **Private Vulnerability Reporting** workflow:

1. Open the repository's **Security** tab on GitHub.
2. Select **Advisories** -> **Report a vulnerability**.
3. Describe the affected component, reproduction steps or minimal proof of concept, and impact.

Reports are welcome in either **English** or **Japanese (日本語)**.

## Security Scope

LiminiKa's security-critical boundaries include:

- **C-ABI FFI boundary (`crates/ffi`, `ffi/include/liminika/`)**: raw pointer validation, alignment, overlap rejection, zero-allocation guarantees, and `catch_unwind` isolation.
- **Persistence & cryptography (`crates/store`)**: `.lmnkl` / `.lmnkp` / `LMNK` container verification, BLAKE3/SHA-256/Ed25519 integrity checks, key-file permissions, and atomic write safety.
- **Path confinement (`crates/host/src/path_policy.rs`, `crates/store/src/path_guard.rs`)**: archive traversal, symlink/NTFS reparse-point rejection, and Windows reserved device name guards.
- **Policy & taint confinement (`crates/liminal`, `crates/kernel`, `crates/host`, `adapters/llm`)**: `TAINTED_EGRESS_TRIAD`, `RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS`, affine `Clearance` enforcement, `DomainWholeView` `PublicOnly` side-channel non-interference (visibility-partitioned `MapTelemetryIndex` and `ObserverIndex` warm pool), redacted secret `Debug` formatting, and `--detach-local` package boundary validation.

## Response Expectations

This repository is maintained by an individual author as an experimental research codebase. Maintainers will acknowledge private reports on a best-effort basis, evaluate the impact, and coordinate disclosure once a fix or mitigation is ready.
