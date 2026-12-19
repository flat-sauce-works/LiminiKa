# LiminiKa Container & Package Specification

## 1. Universal 4-Extension Storage Matrix

LiminiKa organizes blueprints, portable packages, disposable executor caches, and local dormant states along two orthogonal axes (**Portability** x **Source of Truth**):

| | **Truth (Durable / Authoritative)** | **Transport / Disposable (Derived)** |
| :--- | :--- | :--- |
| **Portable (Shareable)** | **`.lmnk`** — UTF-8 declarative structure-only boundary blueprint ([`.lmnk` Spec](./lmnk_spec.md)) | **`.lmnkp`** — 64 B-aligned Store-ZIP package (`PORTABLE_PACKAGE`, three-stage validation, BLAKE3/SHA-256 + Ed25519) |
| **Local-Only (Never Exported)** | **`.lmnkl`** — Local dormant space state (`SNAPSHOT \| LOCAL`, 3-section epoch parity, `.corrupt` quarantine) | **`.lmnkc`** — Local disposable executor/calibration cache (`COMPILED_CACHE \| LOCAL`, fingerprint-guarded) |

Strict confinement checks inspect binary `LMNK` headers (`CONTAINER_FLAG_LOCAL`) and custom section IDs (`0x0100..=0xFEFF`) regardless of filename, allowing upper-layer applications to inherit the format with custom extensions while retaining identical confinement guarantees.

---

## 2. `LMNK` Container v3 (`0x0000_0A00`) Binary Format

Implemented in `substrate/abstraction/core/src/container.rs` (`#![no_std]`, `0 alloc`, `0 unsafe`, `0 float`). The `LMNK` binary framing version is `0x0000_0A00` (`CONTAINER_FORMAT_VERSION`, unified with C-ABI `0x0000_0A00`; older container versions are rejected unconditionally with `ContainerError::VersionMismatch`).

### 2.1 Header (`ContainerHeader`, 64 B, `align(64)`)

| Offset | Type | Member | Invariant |
| ---: | :--- | :--- | :--- |
| `0..4` | `u32` | `signature` | `0x4B4E_4D4C` (`"LMNK"` Little-Endian, `CONTAINER_SIGNATURE`) |
| `4..8` | `u32` | `version` | `0x0000_0A00` (`CONTAINER_FORMAT_VERSION`) |
| `8..12` | `u32` | `topology_crc32` | Bound topology CRC32 (`0` when unbound) |
| `12..16` | `u32` | `container_flags` | Known mask `0x1F`: `SNAPSHOT (1<<0)`, `COMPILED_CACHE (1<<1)`, `PORTABLE_PACKAGE (1<<2)`, `IMMUTABLE (1<<3)`, `LOCAL (1<<4)` |
| `16..24` | `u64` | `total_size` | Exact container byte length (`<= 64 MiB`, `MAX_CONTAINER_BYTES`) |
| `24..32` | `u64` | `timestamp_epoch_sec` | Logical or `WallClockSec` timestamp |
| `32..36` | `u32` | `section_table_offset` | Fixed at `64` (`CONTAINER_HEADER_BYTES`) |
| `36..38` | `u16` | `section_count` | `0..=32` (`MAX_CONTAINER_SECTIONS`) |
| `38..40` | `u16` | `header_size` | Fixed at `64` |
| `40..44` | `u32` | `section_table_crc32` | IEEE 802.3 CRC32 over the raw section directory bytes (`16 * section_count` bytes at offset `64`; `0` when `section_count == 0`) |
| `44..60` | `[u8; 16]` | `reserved_future` | Must be all-zero (`CONTAINER_RESERVED_LEN = 16`) |
| `60..64` | `u32` | `header_crc32` | IEEE 802.3 CRC32 over canonical bytes `0..60` |

**Fail-closed header checks**: Any unknown flag bit (`container_flags & !0x1F != 0`), non-zero reserved bytes, header or section-table CRC32 mismatch (100% 1-bit flip coverage across header, section directory `kind`/`flags`/`offset`/`length`/`payload_crc32`, alignment padding, and payloads), or simultaneous `PORTABLE_PACKAGE | LOCAL` (`ContainerError::LocalContamination`) is rejected immediately.

### 2.2 Section Directory (`SectionEntry`, 16 B) & Namespace Policy

Each entry at `64 + 16 * i` holds `(kind: u16, flags: u16, offset: u32, length: u32, payload_crc32: u32)`:

- Every `offset` is 64-byte aligned (`offset % 64 == 0`), monotonic, contiguous (with 64 B zero padding), and bounded within `total_size` using checked arithmetic.
- Every payload has `length > 0` and matches its IEEE 802.3 `payload_crc32`. Duplicate `kind` IDs are unconditionally rejected.
- **Namespace Policy (`is_valid_section_kind`)**:
  - `0x0000..=0x00FF` (Core registry): IDs `1`, `2`, and `6` only (`0`, `3`, `4`, `5`, and unassigned IDs fail closed).
  - `0x0100..=0xFEFF` (Custom extensions): Open namespace for runtime/adapter payloads (e.g., `0x0100..=0x0105` for LLM Calibration v2, `0x0110` for immutable `.lmnkp` resource assets).
  - `0xFF00..=0xFFFF` (Reserved security): `0xFF01`, `0xFF02`, and `0xFF03` only.

### 2.3 Canonical Section Kind Registry

| Kind ID | Constant | Layer | Contents |
| ---: | :--- | :--- | :--- |
| `1` | `SECTION_KIND_TRACE_BANK` | `Lv.2 core` | Serialized `TraceBank` slots |
| `2` | `SECTION_KIND_BOUND_BANK` | `Lv.2 core` | Serialized `BoundBank` axes & specs |
| `3` | _(reserved)_ | `Lv.2 core` | Reserved core section ID (rejected fail-closed) |
| `4` | _(reserved)_ | `Lv.2 core` | Reserved core section ID (rejected fail-closed) |
| `5` | _(reserved)_ | `Lv.2 core` | Reserved core section ID (rejected fail-closed) |
| `6` | `SECTION_KIND_KERNEL_STATE` | `Lv.2 core` | Serialized `KernelState` (`20 B`) |
| `0x0100..=0x0105` | `SECTION_CALIBRATION_*` | `adapters/llm` | Calibration v2 metadata, `BasePriorProfile`, `NullCalibrationEnvelope`, neutral refs, steering vectors, and `0x0105` SimHash hyperplanes |
| `0x0110` | `SECTION_KIND_IMMUTABLE_ASSET` | `Lv.3 runtime` | Sealed immutable resource payload (`PORTABLE_PACKAGE \| IMMUTABLE`) |
| `0xFF01` | `SECTION_KIND_CONTENT_HASH` | `Lv.3 runtime` | `32 B` SHA-256 content digest (explicit compatibility option) |
| `0xFF02` | `SECTION_KIND_SIGNATURE` | `Lv.3 runtime` | `64 B` Ed25519 signature (`verify_strict`), bound to `algo.section_kind()` |
| `0xFF03` | `SECTION_KIND_BLAKE3_DIGEST` | `Lv.3 runtime` | `32 B` BLAKE3 content digest (**default**) |

---

## 3. Cryptographic Integrity (`substrate/interpretation/runtime/src/integrity_codec.rs` + `platform/crypto`)

Pure `R1` integrity transcripts and verification logic live in `substrate/interpretation/runtime/src/integrity_codec.rs`, while all physical cryptographic operations are isolated inside `platform/crypto` (`liminika-platform-crypto`) using 5 audited Ed2024 crates (`blake3`, `ed25519-dalek`, `getrandom`, `sha2`, `zeroize`). Weak algorithms (MD5, SHA-1) do not exist at the type level.

- **Algorithm Selection (`HashAlgorithm`)**:
  - **Default**: `HashAlgorithm::Blake3` (`0xFF03` / `integrity.blake3`).
  - **Explicit Compatibility**: `HashAlgorithm::Sha256` (`0xFF01` / `integrity.sha256`, CLI `--hash sha256`).
  - **Zero Silent Downgrade**: Placing a SHA-256 digest in `0xFF03` or vice versa is rejected fail-closed.
- **Domain-Separated Transcripts**:
  - Containers: `"LMNK-V07-CONTENT-HASH-V1\0"` for digest; `"LMNK-V07-SIGNATURE-V2\0" || algo.section_kind().to_le_bytes() || digest` for Ed25519 (`verify_strict`).
  - Packages (`.lmnkp`): `"LMNKP-V07-CONTENT-HASH-V1\0"` over non-integrity entries sorted by UTF-8 name bytes; `"LMNKP-V07-SIGNATURE-V2\0" || algo.section_kind().to_le_bytes() || digest` for Ed25519.
- **Verification Policies (`IntegrityPolicy`)**:
  - `AllowUnsigned`: Accepts unsigned artifacts, but fails closed if any present digest or signature is malformed or tampered.
  - `RequireContentHash`: Requires a verified BLAKE3 or SHA-256 digest (`IntegrityTrustLevel::ContentHashVerified`).
  - `RequireSignature(VerifyingPublicKey)`: Requires both a verified content digest and a strict Ed25519 signature bound to the exact hash algorithm (`IntegrityTrustLevel::SignatureVerified`).
- **Key Hygiene**: Secret 32-byte Ed25519 signing seeds are wrapped in `Zeroizing` buffers inside `platform/crypto`, never leave `platform/crypto` unzeroized, and are written via scoped `SigningKeyPair::save_via` into `platform/fs` atomic same-directory rename from a pre-restricted temporary file (Unix `0o600`; Windows owner-only `*<SID>:(F)` ACL via `platform/process` `WindowsSystem32AclEnforcer` and exclusive `share_mode(0)`).

---

## 4. Portable `.lmnkp` Store-ZIP Package & Three-Stage Validation

Implemented in pure `R1` (`substrate/interpretation/runtime/src/{zip_codec,package}.rs`) using pure Rust `std` (zero third-party archive dependencies) with physical disk I/O delegated to `platform/fs`:

- **Archive Rules**: Method 0 (**Store-only**, uncompressed), `LMNKP_MAX_PACKAGE_BYTES = 64 MiB`, `LMNKP_MAX_ENTRIES = 64`, `LMNKP_MAX_NAME_BYTES = 256`. Rejects compression, encryption, data descriptors, multi-disk archives, ZIP64 sentinels, trailing bytes, duplicate or case-colliding names, span overlaps/gaps, LFH-vs-CD mismatches, and CRC32 mismatches.
- **64-Byte Payload Alignment**: PKZIP extra-header ID `0x4C4D` (`"LM"`) aligns every `LMNK` resource container inside `resources/` to a 64-byte archive offset.
- **Canonical Entries**: `manifest.json`, `source.lmnk`, `resources/<name>.bin` (64 B-aligned `PORTABLE_PACKAGE | IMMUTABLE` containers), `integrity.blake3` (default) or `integrity.sha256`, and optional `signature.ed25519`.
- **Three-Stage Validation Check** (enforced on both packing and loading):
  1. **Extension check**: Rejects any `.lmnkl` entry name (case-insensitive).
  2. **Binary flag check**: Inspects every entry beginning with the `"LMNK"` format signature regardless of filename, rejecting `CONTAINER_FLAG_LOCAL` and malformed containers fail-closed.
  3. **Source-spec check**: Parses every `.lmnk` entry fail-closed via `liminika-spec`, rejecting `local_only` spaces, `.lmnkl` state bindings, and `ephemeral` restrictions.
- **`--detach-local` & `public_base_crc32` Parity**: Passing `--detach-local` strips `local_only` subtrees and `.lmnkl` paths via `SpecDocument::detach_local()` before packing, preserving `TopologyGraph::public_base_crc32()` bit-for-bit between the full local graph and the portable package.

---

## 5. Local `.lmnkl` Dormant State & Two-Track Path Guard

Implemented in pure `R1` (`substrate/interpretation/runtime/src/{state_io,state_store,path_policy}.rs`) over `platform/fs` (`FsSlotStore`, `path_guard`, `fs_io`) and `platform/crypto`:

- **`.lmnkl` v3 Codec & `SealedStateStore`**:
  - Stores a space's dormant state (`SpaceStateMeta`, `KernelState`, `TraceBank`, `BoundBank`) in a `SNAPSHOT | LOCAL` container (`LMNKL_SCHEMA_VERSION = 3`) with bounded reads (`<= 64 MiB`), atomic unique-temp `create_new -> sync_all -> rename` writes with symlink/reparse checks, and optional Ed25519 signing.
  - Section `0x0100` (`SECTION_SPACE_STATE_META`, `112 B`) persists `schema_version` (`3`, `@0..4`), `logical_epoch_id` (`@4..8`), `last_active_unix_sec` (`@8..16`), `decay_unit_sec` (`@16..20`), `topology_crc32` (`@20..24`), two-axis space-epoch clock fields (`last_seen_parent_epoch` `@24..28`, `phase_window_bits` `@28..32`), `origin_flags` (`@32..36`, monotonically latching `STATE_META_FLAG_EVER_CONFIDENTIAL` / `STATE_META_FLAG_LOCAL_ONLY`), `space_binding_crc32` (`@36..40`), `8 B` zero-enforced `reserved` (`@40..48`), and the `64 B` `last_pulse` snapshot (`@48..112`).
  - Entry points `decode_lmnkl_for_space_with_port` and `SealedStateStore::load_state_slot_for_space` verify against `StateLoadExpectation`, rejecting legacy schema v1/v2 containers (`UnsupportedSchema(1|2)`), unknown `origin_flags` or non-zero `reserved` bytes (`ReservedBitsNonZero`), cross-space swaps (`SpaceBindingCrcMismatch`), and confidential-to-public downgrades (`ConfidentialDowngradeDenied`, without quarantining valid confined files).
  - Enforces **3-section epoch parity** (`SpaceStateMeta` against `KernelState`, `TraceBank`, `BoundBank`) on load and applies unified RAM-hit / reload **absence decay** according to each space's clock mode (`WallClockSec` at depth `<= 1` via `WallClockSec::decay_ticks_since()` with `.high_water()` NTP rollback protection; `ParentTurns` at depth `>= 2`; zero decay for `Timeless`).
  - **Fail-closed `.corrupt` quarantine**: Corrupted, oversized, or tampered `.lmnkl` files are quarantined to `*.lmnkl.corrupt` (with symlink/reparse rejection on the target path) rather than crashing or loading partial state.
- **Two-Track Path Sanitizer**:
  - **Track A (`liminika-runtime::path_policy`, pure string, `0 std::fs`, WASM)**: Validates POSIX relative archive paths; rejects `..`, `\`, `:`, control bytes, Windows forbidden chars, trailing `.`/space, and reserved Win32 device names (`CON`, `PRN`, `AUX`, `NUL`, `COM0..9`, `LPT0..9`, superscript variants, `CONIN$`, `CONOUT$`).
  - **Track B (`liminika-platform-fs::path_guard`, filesystem)**: Confines local I/O under a designated root directory (`validate_confined_relative_path`, verifying that `root` itself and every walked path segment are free of symlinks/reparse points) and rejects symlink escapes, Win32 device namespaces (`\\.\`), and non-disk verbatim namespaces (`\\?\GLOBALROOT\...`).
