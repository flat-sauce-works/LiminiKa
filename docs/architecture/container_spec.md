# LiminiKa Container & Package Specification (`.lmnkc` / `.lmnkp`, `v0.6.0`)

## 1. Five-Extension Container Family

LiminiKa organizes declarative definitions, topology-bound binary containers, immutable datasets, private local overlays, and portable distribution archives across a unified five-extension family:

| Format | Extension | Flag / Layer | Purpose |
| :--- | :--- | :--- | :--- |
| Declarative DSL | `.lmnk` | `liminika-dsl` | Human-readable `space` / `target` / `persona` / `session` definitions ([DSL Spec](./dsl_spec.md)). |
| Compiled Binary Cache | `.lmnkc` | `COMPILED_CACHE` (`1<<1`) / `core` + `adapter` | 64 B-aligned Little-Endian `"LMNK"` container storing runtime snapshots, phase anchors, pointer trails, `LiminalSpaceMap`, and dual-track GOP timelines (format `v2`). |
| Immutable Base Data | `.lmnkd` | `IMMUTABLE` (`1<<3`) / `core` + `adapter` | Model-agnostic immutable data container built on the same `"LMNK"` wire framing. |
| Local Private Overlay | `.lmnkl` | `LOCAL` (`1<<4`) / `core` + `adapter` | Strictly local/private differential container; hard-rejected from portable `.lmnkp` distribution packages. |
| Portable Package | `.lmnkp` | `PORTABLE_PACKAGE` (`1<<2`) / `adapter::host::package` | Pure-`std` Store-only (Method 0) PKZIP archive bundling `manifest.json`, optional `source.lmnk`, 64 B-aligned `compiled.lmnkc`, and optional SHA-256 / Ed25519 integrity entries. |

---

## 2. Unified `.lmnkc` (`"LMNK"`) Binary Container Format

Implemented in `liminika-core` (`src/core/src/runtime/storage/`) with `#![no_std]` alignment-safe decoding (`LmnkContainerView::parse`). This `"LMNK"` wire format backs standalone runtime snapshots, compiled `.lmnkc` caches, `.lmnkd` immutable data, and `.lmnkl` local overlays.

### 2.1 Header (`LmnkContainerHeader`, 64 B, `align(64)`)

| Offset | Type | Field | Invariant |
| ---: | :--- | :--- | :--- |
| `0..4` | `u32` | `magic` | `0x4B4E_4D4C` (`"LMNK"` Little-Endian) |
| `4..8` | `u32` | `version` | `LMNK_ABI_VERSION_HEX` (`0x0000_0600`); validated via `is_compatible_abi_version` |
| `8..12` | `u32` | `topology_crc32` | Must match active `CORE_TOPOLOGY.topology_crc32` (`0xB8B667A4`), else `LMNK_ERR_TOPOLOGY_MISMATCH` (`-52`) |
| `12..16` | `u32` | `container_flags` | Bitmask of `RUNTIME_SNAPSHOT (1<<0)`, `COMPILED_CACHE (1<<1)`, `PORTABLE_PACKAGE (1<<2)`, `IMMUTABLE (1<<3)`, `LOCAL (1<<4)` (`known = 0x1F`) |
| `16..24` | `u64` | `total_size` | Total container byte length (`<= 64 MiB`, `LMNK_MAX_CONTAINER_BYTES`) |
| `24..32` | `u64` | `timestamp_epoch_sec` | Creation UNIX timestamp in seconds (deterministic tests use `LMNK_DETERMINISTIC_SNAPSHOT_EPOCH_SEC`) |
| `32..36` | `u32` | `section_table_offset` | Fixed at `64` (`LMNK_CONTAINER_HEADER_BYTES`) |
| `36..38` | `u16` | `section_count` | `0..=32` (`LMNK_MAX_CONTAINER_SECTIONS`) |
| `38..40` | `u16` | `header_size` | Fixed at `64` |
| `40..60` | `[u8; 20]` | `reserved_future` | Zero-initialized |
| `60..64` | `u32` | `header_crc32` | IEEE 802.3 CRC32 over header bytes `0..60` |

### 2.2 Section Directory (`LmnkSectionEntry`, 16 B each) & Namespace Rules

Each entry at `64 + 16 * i` contains `(kind: u16, flags: u16, offset: u32, length: u32, payload_crc32: u32)`. `LmnkContainerView::parse` enforces fail-closed invariants:

- Checked arithmetic across all offset/length sums; `flags == 0` and `length > 0`.
- Every section `offset` is 64-byte aligned (`offset % 64 == 0`), monotonic, contiguous (64 B padded), and within `total_size`.
- Duplicate `kind` identifiers within a single container are unconditionally rejected.
- Every payload matches its IEEE 802.3 `payload_crc32`.
- **Section `kind` Namespace Policy**:
  - `0x0000..=0x00FF` (Standard registry): Validated strictly against `LmnkSectionKind::from_u16`. Kind `0`, retired kind `7` (formerly `LOGICAL_PFRAMES`), and all unassigned standard IDs are fail-closed rejected with `LMNK_ERR_CONTAINER_CORRUPTED`.
  - `0x0100..=0xFEFF` (Custom host extensions): Permitted as opaque host-defined sections (e.g., `0x0101` for host equilibrium metadata).
  - `0xFF00..=0xFFFF` (Reserved security namespace): Only `0xFF01` (`CONTENT_HASH`) and `0xFF02` (`SIGNATURE`) are accepted; unknown `0xFFxx` IDs are fail-closed rejected.

### 2.3 Canonical Section Kind Registry

| Kind ID | Constant | Payload Contents |
| ---: | :--- | :--- |
| `1` | `LMNK_SECTION_RUNTIME_SNAPSHOT` | `512 B` `RuntimeSnapshotRecord` (`640 B` single-section container; see Section 2.4). |
| `2` | `LMNK_SECTION_PHASE_ANCHORS` | Array of `128 B` `PhaseAnchorRecord` (`"LNKR"`) entries. |
| `3` | `LMNK_SECTION_POINTER_TRAILS` | Array of `128 B` `PointerTrail` entries. |
| `4` | `LMNK_SECTION_BLOOM_FILTER` | `64 B` `ContrastivePhaseBloomFilter`. |
| `5` | `LMNK_SECTION_LEDGER_SLOT` | `64 B` `LedgerSlot`. |
| `6` | `LMNK_SECTION_CAUSAL_PROVENANCE` | Array of `16 B` `CausalProvenanceReport` entries. |
| `8` | `LMNK_SECTION_RECALL_METADATA` | `LmnkTimeline` dual-track metadata & subtitle source track (`v2`). |
| `9` | `LMNK_SECTION_SPACE_MAP` | `128 B` flattened `LiminalSpaceMap` (`"LSMP"`): `public_base_crc32`, `active_map_crc32`, `16 × 6 B` `SpaceNodeDesc`, and monotonic `RESTRICT_*` masks. |
| `0xFF01` | `LMNK_SECTION_CONTENT_HASH` | `32 B` SHA-256 canonical transcript digest (verified outside `liminika-core`). |
| `0xFF02` | `LMNK_SECTION_SIGNATURE` | `64 B` Ed25519 signature over `LMNKC-SIGNATURE-V1\0 \|\| content_hash`. |

### 2.4 `RuntimeSnapshotRecord` Single Source of Truth (`512 B` payload / `640 B` container)

Implemented in `src/core/src/runtime/context/snapshot.rs` and shared by `liminika-core` and `liminika-adapter::host::equilibrium`:

| Byte Range | Size (B) | Field / Contents | Validation |
| :--- | ---: | :--- | :--- |
| `0..192` | `192` | `RuntimeConfig` (`64 B`), `EntropyState`, `Substrate` summary & runtime scalars | Config & finite-value checks |
| `192..256` | `64` | `core_primitives` (`CorePrimitiveState`: `LiminalThresholdState` + `StigmergicGranuleState`) | Range & mask checks |
| `256..272` | `16` | `ego_symmetry` (`EgoSymmetryConfig`) | Known flags & Q0.7 bounds |
| `272..304` | `32` | `distortion_tension` (`DistortionTension`) | State & tension bounds |
| `304..320` | `16` | `reserved` | Fail-closed all-zero check |
| `320..352` | `32` | `system_spine` (`SystemSpineState`) | Monotonic host pin floor enforced on restore |
| `352..416` | `64` | `envelope` (`EnvelopeState`) | Bounds & host pin floor enforced on restore |
| `416..448` | `32` | `envelope_bounds` (`EnvelopeBounds`) | Ceiling/floor monotonicity checks |
| `448..512` | `64` | `last_boundary_pulse` (`BoundaryPulse`) | Structural invariants & ephemeral rejection (`LMNK_ERR_EPHEMERAL_PERSIST_DENIED`) |

---

## 3. Dual-Track GOP Timeline (`LmnkTimeline`, Format `v2`)

Implemented in `src/adapter/src/composite/timeline/`:

- **Track 1 (Model-Agnostic Subtitle / Source Track)**: Stores lightweight UTF-8 source entries, roles (`Fact`, `Persona`, `Guard`), and energies inside `LMNK_SECTION_RECALL_METADATA` (`LMNK_TIMELINE_FORMAT_VERSION = 2`), enabling cross-model rebaking whenever model geometry or `CORE_TOPOLOGY.topology_crc32` changes (`LmnkTimelineError::TopologyMismatch`).
- **Track 2 (Compiled GOP Track)**: Stores periodic I-Frame keyframes and incremental P-Frame Q0.7 deltas inside the timeline payload (`v2`), allowing zero-forward historical state reconstruction by seeking to the nearest preceding I-Frame.
- **Adaptive Scene-Cut Detection (`AdaptiveGopCutDetector`)**: Delegates transition decisions to the core `Spine` transition controller, inserting a new I-Frame on `max_gop_len` (default `16`), new cluster spawns, `LacunaBoundaryState::LiminalExterior`, or phase L1 delta cut thresholds (default `0.35`).

---

## 4. Portable `.lmnkp` Store ZIP Package & Double Hard-Reject

Implemented in `src/adapter/src/host/package/` using pure Rust `std` (zero third-party archive dependencies):

- **Archive Constraints**:
  - Method 0 (**Store-only**, uncompressed); rejects compression, encryption, data descriptors, multi-disk archives, ZIP64 sentinels, trailing polyglot bytes, duplicate or case-colliding entry names, overlapping/gapped spans, LFH-vs-Central-Directory metadata mismatches, and CRC32 mismatches.
  - Hard limits: `LMNKP_MAX_PACKAGE_BYTES = 64 MiB`, `LMNKP_MAX_ENTRIES = 64`, `LMNKP_MAX_NAME_BYTES = 256`.
- **64-Byte Payload Alignment**: Uses PKZIP extra-field ID `0x4C4D` (`"LM"`) to pad the `compiled.lmnkc` payload offset to a 64-byte boundary inside the archive.
- **Canonical Entries**: `manifest.json`, `source.lmnk` (optional), `compiled.lmnkc` (64 B aligned), `integrity.sha256` (`32 B`, optional), `signature.ed25519` (`64 B`, optional).
- **Double Hard-Reject of Local Contamination**: Both builder and parser fail closed (`LMNK_ERR_LOCAL_CONTAMINATION`) on:
  1. Any `.lmnkl` entry path or filename.
  2. Any embedded `"LMNK"` payload carrying `LMNK_CONTAINER_FLAG_LOCAL`, a local-suffix `LiminalSpaceMap` (`local_space_mask != 0`), or an ephemeral-tainted snapshot.
  3. Any embedded `source.lmnk` declaring `local_only` / `private` spaces unless stripped beforehand (`liminika pack --detach-local`).
- **TOCTOU / `SIGBUS` Isolation**: External `.lmnkp` files are read via a single file descriptor with `Read::take(cap + 1)` into an owned `Vec<u8>` buffer (`LmnkPackageOwned::load_from_path`). External `.lmnkp` archives are never OS-`mmap`ed.
- **Two-Track Path Sanitizer (`src/adapter/src/host/path_guard.rs`)**:
  - **Track A (`validate_archive_relative_path`)**: Enforces POSIX relative archive paths; rejects traversal (`..`), `\`, `:`, control characters, Windows forbidden chars (`< > : " | ? *`), trailing `.`/space, and Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM0..9`, `LPT0..9`, superscript `¹²³` variants, `CONIN$`, `CONOUT$`).
  - **Track B (`validate_local_output_path`)**: Permits OS drive prefixes while rejecting Win32 device namespaces (`\\.\`), trailing separators, and per-segment reserved/forbidden characters.

---

## 5. Cryptographic Integrity & Signature Boundary

All cryptographic verification lives in `src/adapter/src/host/integrity.rs` (`sha2`, `ed25519-dalek`, `zeroize`, `getrandom`); `#![no_std]` `liminika-liminal` and `liminika-core` hold zero cryptographic dependencies.

- **`.lmnkc` Transcript (`0xFF01` / `0xFF02`)**:
  - `0xFF01` stores `SHA-256("LMNKC-CONTENT-HASH-V1\0" || header_invariants || ordered_non_security_sections)`.
  - `0xFF02` stores the Ed25519 signature over `"LMNKC-SIGNATURE-V1\0" || content_hash`, verified via non-malleable `VerifyingKey::verify_strict`.
  - A standalone `0xFF02` without a valid matching `0xFF01` is always rejected.
- **`.lmnkp` Transcript (`integrity.sha256` / `signature.ed25519`)**:
  - Computes domain-separated `"LMNKP-CONTENT-HASH-V1\0"` SHA-256 over all non-integrity entries sorted canonically by UTF-8 name bytes, and signs `"LMNKP-SIGNATURE-V1\0" || content_hash` with Ed25519 `verify_strict`.
- **Fail-Closed Verification Policies (`IntegrityPolicy`)**:
  - `AllowUnsigned`: Accepts unsigned artifacts (`IntegrityTrustLevel::Unsigned`), but fails closed if any present hash or signature is tampered or malformed.
  - `RequireContentHash`: Requires a verified SHA-256 digest (`ContentHashVerified`).
  - `RequireSignature(VerifyingPublicKey)`: Requires both a verified SHA-256 digest and a strict Ed25519 signature (`SignatureVerified`).
- **Host Pin Floor Preservation**: Restoring `LMNK_SECTION_RUNTIME_SNAPSHOT` unconditionally preserves `HOST_IMMUTABLE_PINNED_COMPUTE_MASK` and host-locked `EnvelopeState` privilege floors even under untrusted snapshots.
- **CLI Commands**: `liminika pack`, `liminika bake`, `liminika rebake`, `liminika keygen`, `liminika sign`, `liminika verify`, and `liminika inspect --pubkey <file|hex> [--require-hash]`.
