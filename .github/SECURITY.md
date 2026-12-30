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

- **C-ABI FFI boundary (`substrate/interpretation/ffi`, `ffi/include/liminika/`, `ffi/bindings/python/`)**: consolidated raw-pointer validation (`ffi_ptr.rs`, `EA-03`), alignment, overlap rejection, strict `reserved == 0`, zero-allocation guarantees, and root `ffi_guard`/`catch_unwind` isolation ([C-ABI Specification](../docs/specs/c_abi_spec.md)). Zero-`pip` Python `>= 3.10` `ctypes` bindings bind strictly the stateless `Lv.0..=Lv.2` kernel surface while keeping secrets and deterministic zero-scrubbing inside the Rust `Runtime` / `platform/` boundary (CPython GC heap objects cannot be deterministically zero-scrubbed).
- **Persistence, containers & cryptography (`substrate/interpretation/codec`, `platform/fs`, `platform/crypto`)**: single axiom-subordinate framing gate (`codec/src/framing.rs`), 6 audited crypto crates confined strictly to `platform/crypto`, Per-File Slot Seal (`LMSL` `<stem>.{a,b}.lmnkl`), Level-2 replay (`LMSR`) and confined `4^d` retained-node (`LMSN`) AEAD seals with 3-way cross-format transplant rejection and 3-depth `Release`, standalone `.lmnkb` + covered `ArtifactProvenance` verification, 4-element `.lmnkp` Store-ZIP with Stage 1 local-contamination rejection, `0x0404`/`0x0405` hash-chained Level-1 trace verification, key-first BLAKE3 + Ed25519 `verify_strict` checks, and owner-only atomic key and append-log file permissions ([Container & Package Specification](../docs/specs/container_spec.md)).
- **Path confinement, environment resolution & OS capability isolation (`codec/src/path_policy.rs`, `platform/{fs,net,process}`, `apps/liminika/kit/src/environment*.rs`, `apps/liminika/cli/src/env_cmd.rs`)**: archive traversal, BiDi/control-char filtering, symlink/NTFS reparse-point and Windows reserved device-name guards, fail-closed `LMNK_*`/`lmnk.conf` resolution with secret-key suffix rejection and PII-zero `RedactedEnvironmentView` ([Adapters & Apps Guide](../docs/guides/adapters_and_apps.md)), strict numeric loopback sockets (`platform/net`), and System32 ACL enforcement plus `Clearance<Commit>`-gated verified process launch (`platform/process`).
- **Three-mode `Shadow` & loopback gateway (`adapters/shadow`, `apps/liminika/kit`, `apps/liminika/cli`)**: zone-monotonic `Public*`/`Confined*` shadow and sector trees (`EA-04` full-capacity `Drop` scrubbing), `InboundSecurityPolicy` 6-stage pre-body `0 B` enforcement (`Host`, `Origin`, `Sec-Fetch-Site`, constant-time `ConfinedInboundBearerToken`, body cap, connection saturation), Positive-Only JSON whitelisting with zero-CORS snapshots, owner-only Bearer credential ACLs (`liminika serve --shadow`), and seeded paired-world NI + `ddmin` conformance checks (`liminika verify --conformance`; [Shadow Guide](../docs/guides/shadow.md)).
- **Two-zone policy & secret confinement (`substrate/`, `adapters/llm`, `apps/liminika/llama`)**: `TAINTED_EGRESS_TRIAD`, affine `Clearance` / permit enforcement (`EgressPermit`, `LoopbackConfinedPermit`, `VerifiedLaunchPermit`), zone-separated runtime `shadow_tx/` and `confinement/` (`ProvenancePin4`, irreversible `BroadcastProfile` lockout, release-disabled `debug-inspector`), 0-bit `WholeView` non-interference (`INV-09`), split `PublicStreamArbiter`/`ConfinedStreamArbiter`, `ConfinedText` and `declassify` constitution (`EA-04` full-capacity `Drop`/stack scrubbing), loopback-only HTTP/SSE/JSON transport with `DynamicTail`-only rewind orchestration and fail-closed KV taint latch, and `--detach-local` package boundary validation ([Architecture Overview](../docs/guides/architecture.md)).

## Response Expectations

This repository is maintained by an individual author as an experimental research codebase. Maintainers will acknowledge private reports on a best-effort basis, evaluate the impact, and coordinate disclosure once a fix or mitigation is ready.
