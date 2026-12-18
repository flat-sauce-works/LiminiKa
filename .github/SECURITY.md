# Security Policy

## Supported Versions

LiminiKa is a pre-1.0 experimental prototype. Security fixes are provided on a best-effort basis for the active release line only:

| Version | Supported |
| :--- | :--- |
| `0.10.x` | Best-effort |
| `< 0.10.0` | Unsupported |

## Reporting a Vulnerability

Please **do not** report suspected security vulnerabilities in public Issues or Discussions.

Instead, use GitHub's **Private Vulnerability Reporting** workflow:

1. Open the repository's **Security** tab on GitHub.
2. Select **Advisories** -> **Report a vulnerability**.
3. Describe the affected component, reproduction steps or minimal proof of concept, and impact.

Reports are welcome in either **English** or **Japanese (日本語)**.

## Security Scope

LiminiKa's security-critical boundaries include:

- **C-ABI FFI boundary (`substrate/interpretation/ffi`, `ffi/include/liminika/`)**: consolidated raw-pointer validation (`ffi_ptr.rs`, `EA-03`), alignment, overlap rejection, strict `reserved == 0`, zero-allocation guarantees, and root `ffi_guard`/`catch_unwind` isolation.
- **Persistence & cryptography (`platform/fs`, `platform/crypto`, `substrate/interpretation/runtime`)**: `.lmnkl` v3 (`112 B` `SpaceStateMeta` + `origin_flags` + `space_binding_crc32` confidential downgrade barrier + 3-section epoch parity), `.lmnkp` Store-ZIP, and `LMNK` Container v3 (`0x0000_0A00`) verification, BLAKE3/SHA-256/Ed25519 integrity checks, atomic no-overwrite key creation (`--force`), key-file permissions, and atomic write safety.
- **Path confinement (`substrate/interpretation/runtime/src/path_policy.rs`, `platform/fs/src/path_guard.rs`, `platform/fs/src/fs_io.rs`)**: archive traversal, BiDi/control-char filtering, symlink/NTFS reparse-point rejection, and Windows reserved device name guards.
- **Two-zone policy & secret confinement (`substrate/abstraction/liminal`, `substrate/abstraction/kernel`, `substrate/interpretation/runtime`, `adapters/llm`, `apps/liminika/llama`)**: `TAINTED_EGRESS_TRIAD`, `RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS`, affine `Clearance` enforcement, two-zone confinement (`PublicTurnResult`/`ConfinedTurnResult`, 2-partition `PageManager`, `ConfinedText`, `ConfinedAuthToken`, `local_only` `OverlayPool`), `DomainWholeView` `PublicOnly` 0-bit non-interference (visibility-partitioned `MapTelemetryIndex`, `ObserverIndex`, and `BoundaryStrain`), unified `0-unsafe` `Drop` scrubbing (`scrub_bytes_in_place`), `apps/liminika/llama` loopback-only HTTP/SSE/JSON transport and fail-closed KV taint latch, and `--detach-local` package boundary validation.

## Response Expectations

This repository is maintained by an individual author as an experimental research codebase. Maintainers will acknowledge private reports on a best-effort basis, evaluate the impact, and coordinate disclosure once a fix or mitigation is ready.
