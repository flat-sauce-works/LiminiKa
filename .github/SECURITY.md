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

- **C-ABI FFI boundary (`substrate/interpretation/ffi`, `ffi/include/liminika/`, `ffi/bindings/python/`)**: consolidated raw-pointer validation (`ffi_ptr.rs`, `EA-03`), alignment, overlap rejection, strict `reserved == 0`, zero-allocation guarantees, and root `ffi_guard`/`catch_unwind` isolation; zero-`pip` Python `>= 3.10` `ctypes` bindings (`ffi/bindings/python/`) bind strictly the stateless `Lv.0..=Lv.2` kernel surface while keeping secrets and deterministic zero-scrubbing inside the Rust `Runtime` / `platform/` boundary (CPython GC heap objects cannot be deterministically zero-scrubbed).
- **Persistence & cryptography (`platform/fs`, `platform/crypto`, `substrate/interpretation/codec`)**: Single axiom-subordinate cryptographic framing gate (`codec/src/framing.rs`, `Unclassified x Lacuna`, `8 B CryptoEnvelopeHeader`), Per-File Slot Seal (`<stem>.a.lmnkl`/`<stem>.b.lmnkl`, PQ-self-framed `header_bytes: u16` `224 B` `LMSL` XChaCha20-Poly1305 with `KeyWrap[2]`, double AAD, 4 KiB zero-padded buckets, Pathless `space_binding_blake3`, 36-state (`6 x 6` `SlotProbe`, `Acl` highest priority) read-only `load()`, `N+1` heal, `SealedExportLease`, 4-file `Persistent Release`, inner `64 B` `SpaceStateMeta` v1 + confidential downgrade barrier + 3-section epoch parity), Level-2 `LMSR` AEAD replay snapshots and orthogonal `LMSN` confined `4^d` folded retained node seals (dual `domain_tag` + `space_binding_blake3` AAD, all-zero nonce rejection, `min_seal_scheme` downgrade rejection, PQ `Exterior` framing, 3-way `LMSL <-> LMSR <-> LMSN` cross-format transplant rejection, 3-depth `Release` deleting cold blobs before RAM scrub, irreversible `BroadcastProfile` lockout, and `EA-04` full-capacity `Drop` scrubbing on `ConfinedRetainedNode`/`ConfinedRetainedStore`/`ConfinedRetainedZone`), bounded owner-only `OwnerOnlyAppendFile` telemetry persistence (`platform/fs`), `.lmnkb` standalone Base artifact and `0x0500`/`0x0501` public `4^d` retained node verification (covered `ArtifactProvenance` in `SECTION_KIND_PROVENANCE = 4`, two-axis `IntegrityState` x `ParentChainState` decoupled from `ArtifactAdmissionPolicy`, cycle/depth guards), 4-element `.lmnkp` Store-ZIP (`source.lmnk`, optional 64 B-aligned `base.lmnkb`, `resources/*.bin`, `integrity.lmnkhash` / `signature.lmnksig`, Stage 1 `.lmnkl`/`.lmnkc` rejection), `0x0404`/`0x0405` hash-chained Level-1 trace segment and retained-node reference verification, and `LMNK` Container (`0x0000_0200`) verification, key-first BLAKE3 + Ed25519 `verify_strict` integrity checks, atomic no-overwrite key creation (`--force`), key-file permissions, and atomic write safety.
- **Path confinement & OS capability isolation (`substrate/interpretation/codec/src/path_policy.rs`, `platform/fs/src/{path_guard,fs_io}.rs`, `platform/net`, `platform/process`)**: archive traversal, BiDi/control-char filtering, symlink/NTFS reparse-point rejection, Windows reserved device name guards, strict numeric loopback binding and permit-gated sockets (`platform/net`), and System32 ACL enforcement plus `Clearance<Commit>`-gated verified process launch (`platform/process`).
- **Three-mode `Shadow` & loopback gateway (`adapters/shadow`, `apps/liminika/kit`, `apps/liminika/cli`)**: zone-monotonic `PublicShadowTree`/`ConfinedShadowTree` and `PublicSectorTree`/`ConfinedSectorTree` (`EA-04` full-capacity `Drop` scrubbing), `InboundSecurityPolicy` 6-stage pre-body `0 B` enforcement (`Host`, `Origin`, `Sec-Fetch-Site`, constant-time `ConfinedInboundBearerToken`, body-size cap, and connection saturation), `ShadowGatewayHandler` Positive-Only JSON whitelisting and zero-CORS finite NDJSON/SSE snapshots, `FsNdjsonTelemetrySink` owner-only append logging, `liminika serve --shadow` owner-only Bearer credential ACLs, and `liminika verify --conformance` seeded paired-world NI and `ddmin` failure reporting.
- **Two-zone policy & secret confinement (`substrate/abstraction/liminal`, `substrate/abstraction/kernel`, `substrate/interpretation/codec`, `substrate/interpretation/runtime`, `adapters/llm`, `apps/liminika/llama`)**: `TAINTED_EGRESS_TRIAD`, `RESTRICT_LOCAL_ONLY | RESTRICT_NO_EGRESS`, affine `Clearance` enforcement (`EgressPermit::from_action_clearance`, `LoopbackConfinedPermit::from_action_clearance` with move-only `split_for_turn()` primary/cleanup consumption, and `VerifiedLaunchPermit::from_commit_clearance` with fail-closed `JunctionMatchInfo` validation and zero raw constructors), runtime `shadow_tx/` (Tree-Borrows `Reserved -> Active | Disabled` 4-tuple CAS, deferred `on_slot_evicted` atomicity, zone-separated `PublicShadowArena`/`ConfinedShadowArena` with `EA-04` full-capacity `Drop` scrubbing and broadcast-lockout release, independent-speculation width-4 `Shadow` with `required_mask` non-fallback guards and redacted `ConfinedShadowTurnOutcome`), runtime `confinement/` (Tree-Borrows width-4 `ProvenancePin4`/`BibaIntegrityPin` on `OverlayHandle`, irreversible `BroadcastProfile` / `PublicOnlyLockWitness` lockout, compile-time release-disabled `debug-inspector`), Active/Staging `+-4` `WindowFrame` (`Undefined` short-circuit before release) and zone-separated `PublicRecallIndex`/`ConfinedRecallIndex` (`EA-04` full-capacity `Drop` and broadcast-lockout scrubbing), two-zone confinement (`PublicTurnResult`/`ConfinedTurnResult`, `PublicStreamArbiter`/`ConfinedStreamArbiter` with closure-free `TokenCountMode` and `EA-04` full-capacity `Drop` scrubbing, 2-partition `PageManager`, `ConfinedText`, `ConfinedOutboundBearerToken`, `local_only` `OverlayPool`), `WholeView` `PublicOnly` 0-bit non-interference (visibility-partitioned `MapTelemetryIndex`, `ObserverIndex`, and `BoundaryStrain`), unified `0-unsafe` `Drop` scrubbing (`scrub_bytes_in_place` / `scrub_slot_in_place` / `scrub_slice_in_place` / `scrub_option_in_place`), `apps/liminika/llama` loopback-only HTTP/SSE/JSON transport, `DynamicTail`-only rewind orchestration with shared logical-turn deadlines, and fail-closed KV taint latch, and `--detach-local` package boundary validation.

## Response Expectations

This repository is maintained by an individual author as an experimental research codebase. Maintainers will acknowledge private reports on a best-effort basis, evaluate the impact, and coordinate disclosure once a fix or mitigation is ready.
