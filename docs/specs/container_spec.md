# LiminiKa Container & Package Specification

## 1. Universal 4-Extension Storage Matrix

LiminiKa organizes blueprints, portable packages, disposable executor caches, and local dormant states along two orthogonal axes (**Portability** x **Source of Truth**):

| | **Truth (Durable / Authoritative)** | **Transport / Disposable (Derived)** |
| :--- | :--- | :--- |
| **Portable (Shareable)** | **`.lmnk`** — UTF-8 declarative structure-only boundary blueprint ([`.lmnk 1.0` Spec](./lmnk_spec.md)) | **`.lmnkp`** — 64 B-aligned Store-ZIP package (`source.lmnk` SSOT, raw `resources/*.bin`, three-stage validation, BLAKE3 + Ed25519) |
| **Local-Only (Never Exported)** | **`.lmnkl`** — Local dormant space state (`State` profile, `SNAPSHOT \| LOCAL`, 3-section epoch parity, `.corrupt` quarantine) | **`.lmnkc`** — Local disposable executor/calibration cache (`Cache` profile, `COMPILED_CACHE \| LOCAL`, fingerprint-guarded) |

Strict confinement checks inspect binary `LMNK` headers (`CONTAINER_FLAG_LOCAL`) and custom section IDs (`0x0100..=0xFEFF`) regardless of filename, allowing upper-layer applications to inherit the format with custom extensions while retaining identical confinement guarantees.

---

## 2. Unified `LMNK` Container (`0x0000_0A00`) Binary Format

Implemented in `substrate/abstraction/core/src/container.rs` (`#![no_std]`, `0 alloc`, `0 unsafe`, `0 float`). The `LMNK` binary framing version is `0x0000_0A00` (`CONTAINER_FORMAT_VERSION`, unified with C-ABI `0x0000_0A00`; older container versions are rejected unconditionally with `ContainerError::VersionMismatch`).

### 2.1 Header (`ContainerHeader`, 64 B, `align(64)`)

| Offset | Type | Member | Invariant |
| ---: | :--- | :--- | :--- |
| `0..4` | `u32` | `signature` | `0x4B4E_4D4C` (`"LMNK"` Little-Endian, `CONTAINER_SIGNATURE`) |
| `4..8` | `u32` | `version` | `0x0000_0A00` (`CONTAINER_FORMAT_VERSION`) |
| `8..12` | `u32` | `topology_crc32` | Bound topology or fingerprint CRC32 (`0` when unbound) |
| `12..16` | `u32` | `container_flags` | Known mask `0x17` (bit `3` reserved): `SNAPSHOT (1<<0)`, `COMPILED_CACHE (1<<1)`, `PORTABLE_PACKAGE (1<<2)`, `LOCAL (1<<4)` |
| `16..24` | `u64` | `total_size` | Exact container byte length (`<= 64 MiB`, `MAX_CONTAINER_BYTES`) |
| `24..32` | `u64` | `timestamp_epoch_sec` | Logical timestamp (`0` strictly enforced on `State` and `Cache` profiles) |
| `32..34` | `u16` | `profile_kind` | Active upstream profiles: `1=State`, `2=Cache`; open fork band `0x8000..=0xFFFF` (`0` and `3..=0x7FFF` fail closed) |
| `34..36` | `u16` | `format_minor` | Minor profile version (must be `0`; non-zero fails closed with `VersionMismatch`) |
| `36..38` | `u16` | `section_count` | `0..=32` (`MAX_CONTAINER_SECTIONS`) |
| `38..40` | `u16` | `header_reserved` | Must be `0` (`ReservedBitsNonZero` otherwise) |
| `40..44` | `u32` | `section_table_crc32` | IEEE 802.3 CRC32 over the raw section directory bytes (`16 * section_count` bytes at fixed offset `64`; `0` when `section_count == 0`) |
| `44..60` | `[u8; 16]` | `reserved_future` | Must be all-zero (`CONTAINER_RESERVED_LEN = 16`) |
| `60..64` | `u32` | `header_crc32` | IEEE 802.3 CRC32 over canonical bytes `0..60` |

**Fail-closed header checks**: Any invalid `profile_kind`, non-zero `format_minor`, unknown flag bit (`container_flags & !0x17 != 0`), non-zero `header_reserved` or `reserved_future` bytes, header or section-table CRC32 mismatch (100% 1-bit flip coverage across header, section directory `kind`/`flags`/`offset`/`length`/`payload_crc32`, alignment padding, and payloads), or simultaneous `PORTABLE_PACKAGE | LOCAL` (`ContainerError::LocalContamination`) is rejected immediately.

### 2.2 Section Directory (`SectionEntry`, 16 B) & Namespace Policy

Each entry at fixed offset `64 + 16 * i` holds `(kind: u16, flags: u16, offset: u32, length: u32, payload_crc32: u32)`:

- `flags` MUST be `0` (enforced fail-closed on both encode and parse).
- Every `offset` is 64-byte aligned (`offset % 64 == 0`), monotonic, contiguous (with 64 B zero padding), and bounded within `total_size` using checked arithmetic.
- Every payload has `length > 0` and matches its IEEE 802.3 `payload_crc32`. Duplicate `kind` IDs are unconditionally rejected.
- **Namespace Policy (`is_valid_section_kind`)**:
  - `0x0000..=0x00FF` (Core registry): zero-gap IDs `1`, `2`, and `3` only (`0` and `4..=0x00FF` fail closed).
  - `0x0100..=0xFEFF` (Layer-local extension bands): `0x0100..` (`.lmnkl` state) and `0x0300..` (`.lmnkc` calibration cache).
  - `0xFF00..=0xFFFF` (Reserved security): `0xFF01` (BLAKE3) and `0xFF02` (Ed25519) only (`0xFF03` reserved for future AEAD; all unknown `>= 0xFF00` IDs fail closed).

### 2.3 Canonical Section Kind Registry

| Kind ID | Constant | Layer | Contents |
| ---: | :--- | :--- | :--- |
| `1` | `SECTION_KIND_TRACE_BANK` | `Lv.2 core` | Serialized `TraceBank` slots |
| `2` | `SECTION_KIND_BOUND_BANK` | `Lv.2 core` | Serialized `BoundBank` axes & specs |
| `3` | `SECTION_KIND_KERNEL_STATE` | `Lv.2 core` | Serialized `KernelState` (`20 B`) |
| `0x0100` | `SECTION_SPACE_STATE_META` | `Lv.3 codec` | `.lmnkl` `SpaceStateMeta` (`64 B`, schema v4, sole `last_active_unix_sec` SSOT + `24 B` zero-enforced reserved) |
| `0x0101` | `SECTION_DORMANT_PULSE` | `Lv.3 codec` | `.lmnkl` dormant `BoundaryPulse` snapshot (`64 B`) |
| `0x0300..=0x0305` | `SECTION_CALIBRATION_*` | `adapters/llm` | `.lmnkc` Calibration v3 (`CONTAINER_PROFILE_CACHE`, `COMPILED_CACHE \| LOCAL`, `timestamp_epoch_sec == 0`): metadata + `tokenizer_hash`, `BasePriorProfile`, `NullCalibrationEnvelope`, neutral refs, steering vectors, and `0x0305` SimHash hyperplanes |
| `0xFF01` | `SECTION_KIND_BLAKE3_DIGEST` | `Lv.0 / Lv.3 codec` | `32 B` BLAKE3 content digest |
| `0xFF02` | `SECTION_KIND_SIGNATURE` | `Lv.0 / Lv.3 codec` | `64 B` Ed25519 signature (`verify_strict`), bound to `SECTION_KIND_BLAKE3_DIGEST` |

---

## 3. Cryptographic Integrity (`substrate/interpretation/codec/src/integrity_codec.rs` + `platform/crypto`)

Pure `R1` integrity transcripts and verification logic live in `substrate/interpretation/codec/src/integrity_codec.rs`, while all physical cryptographic operations are isolated inside `platform/crypto` (`liminika-platform-crypto`) using 4 audited Ed2024 crates (`blake3`, `ed25519-dalek`, `getrandom`, `zeroize`). Weak algorithms (MD5, SHA-1) and internal SHA-256 fallback paths do not exist at the type level.

- **Single Canonical Algorithm (`HashAlgorithm::Blake3`)**:
  - All internal formats (`.lmnk` resources, `.lmnkp` packages, `.lmnkl` state, `.lmnkc` calibration containers) standardize on BLAKE3 (`0xFF01` / `integrity.blake3`) with zero hash-downgrade surface. `liminika hash <file>` provides a bounded built-in BLAKE3 CLI utility.
- **Canonical 60-Byte Header & Domain-Separated Transcripts (`LMNK-V1-*`)**:
  - Containers hash the full 60-byte canonical header (`0..60` with self-referential `total_size = 0`, `section_count = non_security_count`, `section_table_crc32 = 0`, covering `profile_kind`, `format_minor`, `header_reserved`, and `reserved_future`) concatenated with all non-security section headers and payloads under `"LMNK-V1-HASH\0"`. Ed25519 signs `"LMNK-V1-SIG\0" || algo.section_kind().to_le_bytes() || digest` (`verify_strict`).
  - Packages (`.lmnkp`) hash non-integrity entries sorted by UTF-8 name bytes under `"LMNK-V1-PKG-HASH\0"`, and sign `"LMNK-V1-PKG-SIG\0" || algo.section_kind().to_le_bytes() || digest`.
- **Verification Policies (`IntegrityPolicy`)**:
  - `AllowUnsigned`: Accepts unsigned artifacts, but fails closed if any present digest, signature, or unknown `>= 0xFF00` security section is malformed or tampered.
  - `RequireContentHash`: Requires a verified BLAKE3 digest (`IntegrityTrustLevel::ContentHashVerified`).
  - `RequireSignature(VerifyingPublicKey)`: Requires both a verified BLAKE3 digest and a strict Ed25519 signature (`IntegrityTrustLevel::SignatureVerified`).
- **Key Hygiene**: Secret 32-byte Ed25519 signing seeds are wrapped in `Zeroizing` buffers inside `platform/crypto` (rejecting all-zero seeds), never leave `platform/crypto` unzeroized, and are written via scoped `SigningKeyPair::save_via` into `platform/fs` atomic same-directory create/rename from a pre-restricted temporary file (Unix `0o600` + parent-dir `fsync`; Windows owner-only `*<SID>:(F)` ACL via `platform/process` `WindowsSystem32AclEnforcer`, locale-independent SDDL verification, and exclusive `share_mode(0)`).

---

## 4. Portable `.lmnkp` Store-ZIP Package & Three-Stage Validation

Implemented in pure `R1` (`substrate/interpretation/codec/src/{zip_codec,package}.rs`) using pure Rust `std` (zero third-party archive dependencies, strictly `Copy` 0-`String` `LmnkPackageError` sealed under `EA-04`) with physical disk I/O delegated to `platform/fs`:

- **Archive Rules**: Method 0 (**Store-only**, uncompressed), `LMNKP_MAX_PACKAGE_BYTES = 64 MiB`, `LMNKP_MAX_ENTRIES = 64`, `LMNKP_MAX_NAME_BYTES = 256`, 3-OS deterministic fixed DOS epoch `1980-01-01 00:00:00`, OS-independent `version_made_by = 20`, zero attributes/comments. Rejects compression, encryption, data descriptors, multi-disk archives, ZIP64 sentinels, trailing bytes, duplicate or case-colliding names, span overlaps/gaps, LFH-vs-CD mismatches, and CRC32 mismatches.
- **64-Byte Payload Alignment**: PKZIP extra-header ID `0x4C4D` (`"LM"`) aligns every `resources/<name>.bin` entry payload directly to a 64-byte archive offset without nested container wrapping.
- **Canonical Entry Set (Single-SSOT, Zero JSON)**:
  1. `source.lmnk`: Canonical `detach_local()` + `render_canonical()` `.lmnk 1.0` blueprint (single SSOT; zero comments, zero local paths, zero `zone = confined` subtrees).
  2. `resources/<name>.bin`: Raw 64 B-aligned resource bytes in exact 1:1 correspondence with `source.lmnk` `resource` declarations; every payload's BLAKE3 must match its `source.lmnk` digest.
  3. `integrity.blake3`: 32-byte binary BLAKE3 transcript (`LMNK-V1-PKG-HASH\0`) authenticating `source.lmnk` and every `resources/*.bin`.
  4. `signature.ed25519` (optional): 64-byte strict Ed25519 signature (`LMNK-V1-PKG-SIG\0`) over `integrity.blake3`.
  Any missing, duplicate, or undeclared surplus entry fails closed immediately.
- **Three-Stage Validation Check** (enforced on both packing and loading):
  1. **Extension check**: Rejects any `.lmnkl` entry name (case-insensitive).
  2. **Binary flag check**: Inspects every entry beginning with the `"LMNK"` format signature regardless of filename, rejecting `CONTAINER_FLAG_LOCAL` and malformed containers fail-closed.
  3. **Source-spec check**: Parses every `.lmnk` entry fail-closed via `liminika-spec`, rejecting `zone = confined` spaces, `.lmnkl` state bindings, and `ephemeral` restrictions.
- **`--detach-local` & `public_base_crc32` Parity**: Passing `--detach-local` strips `zone = confined` subtrees and `.lmnkl` paths via `SpecDocument::detach_local()` before packing, preserving `TopologyGraph::public_base_crc32()` and every public child's `parent_port` bit-for-bit between the full local graph and the portable package.

---

## 5. Local `.lmnkl` Dormant State & Two-Track Path Guard

Implemented in pure `R1` (`substrate/interpretation/codec/src/{state_io,state_store,path_policy}.rs`) over `platform/fs` (`FsSlotStore`, `path_guard`, `fs_io`) and `platform/crypto`:

- **`.lmnkl` Codec (Schema v4) & `SealedStateStore`**:
  - Stores a space's dormant state (`SpaceStateMeta`, `BoundaryPulse`, `KernelState`, `TraceBank`, `BoundBank`) in a `CONTAINER_PROFILE_STATE`, `SNAPSHOT | LOCAL` container (`LMNKL_SCHEMA_VERSION = 4`, outer header `timestamp_epoch_sec == 0`) with bounded reads (`<= 64 MiB`), atomic unique-temp `create_new -> sync_all -> rename` writes with symlink/reparse checks, and optional Ed25519 signing.
  - Section `0x0100` (`SECTION_SPACE_STATE_META`, `64 B`) persists `schema_version` (`4`, `@0..4`), `logical_epoch_id` (`@4..8`), `last_active_unix_sec` (`@8..16`, sole SSOT timestamp), `decay_unit_sec` (`@16..20`), `topology_crc32` (`@20..24`), two-axis space-epoch clock fields (`last_seen_parent_epoch` `@24..28`, `phase_window_bits` `@28..32`), `origin_flags` (`@32..36`, monotonically latching `STATE_META_FLAG_EVER_CONFIDENTIAL` / `STATE_META_FLAG_LOCAL_ONLY`), `space_binding_crc32` (`@36..40`), and `24 B` zero-enforced `reserved` (`@40..64`).
  - Section `0x0101` (`SECTION_DORMANT_PULSE`, `64 B`) stores the decoupled dormant `BoundaryPulse` snapshot.
  - Entry points `decode_lmnkl_for_space_with_port` and `SealedStateStore::load_state_slot_for_space` verify against `StateLoadExpectation`, rejecting legacy schema v1..v3 containers (`UnsupportedSchema`), non-zero outer `timestamp_epoch_sec` or wrong `profile_kind`, unknown `origin_flags` or non-zero `reserved` bytes (`ReservedBitsNonZero`), cross-space swaps (`SpaceBindingCrcMismatch`), and confidential-to-public downgrades (`ConfidentialDowngradeDenied`, without quarantining valid confined files).
  - Enforces **3-section epoch parity** (`SpaceStateMeta` against `KernelState`, `TraceBank`, `BoundBank`) on load and applies unified RAM-hit / reload **absence decay** according to each space's clock mode (`WallClockSec` at depth `<= 1` via `WallClockSec::decay_ticks_since()` with `.high_water()` NTP rollback protection; `ParentTurns` at depth `>= 2`; zero decay for `Timeless`).
  - **Fail-closed `.corrupt` quarantine**: Corrupted, oversized, or tampered `.lmnkl` files are quarantined to `*.lmnkl.corrupt` (with symlink/reparse rejection on the target path) rather than crashing or loading partial state.
- **Two-Track Path Sanitizer**:
  - **Track A (`liminika-codec::path_policy`, pure string, `0 std::fs`, WASM)**: Validates POSIX relative archive paths; rejects `..`, `\`, `:`, control bytes, Windows forbidden chars, trailing `.`/space, and reserved Win32 device names (`CON`, `PRN`, `AUX`, `NUL`, `COM0..9`, `LPT0..9`, superscript variants, `CONIN$`, `CONOUT$`).
  - **Track B (`liminika-platform-fs::path_guard`, filesystem)**: Confines local I/O under a designated root directory (`validate_confined_relative_path`, walking every ancestor top-down to reject symlinks/reparse points, case-folding collisions, file/dir collisions, and Unicode NFD/NFC spoofing) and rejects Win32 device namespaces (`\\.\`) and non-disk verbatim namespaces (`\\?\GLOBALROOT\...`).
