# LiminiKa Container & Package Specification

## 1. Universal Storage Matrix

LiminiKa organizes blueprints, portable standalone base artifacts, portable distribution packages, disposable executor caches, and local dormant states along two orthogonal axes (**Portability** x **Source of Truth**):

| | **Truth (Durable / Authoritative)** | **Transport / Disposable (Derived)** |
| :--- | :--- | :--- |
| **Portable (Shareable)** | **`.lmnk`** — UTF-8 declarative structure-only boundary blueprint ([`.lmnk 1.0` Spec](./lmnk_spec.md))<br>**`.lmnkb`** — Domain-agnostic standalone `Base` (`profile_kind = 4`, `CONTAINER_FLAG_LOCAL == 0`) binary container carrying covered `ArtifactProvenance` (`SECTION_KIND_PROVENANCE = 4`) | **`.lmnkp`** — 64 B-aligned Store-ZIP 4-element package (`source.lmnk` SSOT, optional 64 B-aligned `base.lmnkb`, raw `resources/*.bin`, three-stage validation rejecting `.lmnkl`/`.lmnkc`, BLAKE3 + Ed25519) |
| **Local-Only (Never Exported)** | **`.lmnkl`** — Per-File Slot Seal (`<stem>.a.lmnkl` / `<stem>.b.lmnkl`, `224 B` `LMSL` XChaCha20-Poly1305 + 4 KiB bucket + inner `State` `LMNK`, 3-section epoch parity) | **`.lmnkc`** — Local disposable executor/calibration cache (`Cache` profile, `COMPILED_CACHE \| LOCAL`, fingerprint-guarded) |

Strict confinement checks inspect binary `LMNK` headers (`CONTAINER_FLAG_LOCAL`) and custom section IDs (`0x0100..=0xFEFF`) regardless of filename, allowing upper-layer applications to inherit the format with custom extensions while retaining identical confinement guarantees.

---

## 2. Unified `LMNK` Container (`0x0000_0200`) Binary Format

Implemented in `substrate/abstraction/core/src/container.rs` (`#![no_std]`, `0 alloc`, `0 unsafe`, `0 float`). The `LMNK` binary framing version is `0x0000_0200` (`CONTAINER_FORMAT_VERSION`, pre-1.0 major `0`, minor `2` converging monotonically to `0x0001_0000` at `v1.0.0`, strictly decoupled from C-ABI `0x0000_0B00` and crate SemVer; older container versions are rejected unconditionally with `ContainerError::VersionMismatch`).

### 2.1 Header (`ContainerHeader`, 64 B, `align(64)`)

| Offset | Type | Member | Invariant |
| ---: | :--- | :--- | :--- |
| `0..4` | `u32` | `signature` | `0x4B4E_4D4C` (`"LMNK"` Little-Endian, `CONTAINER_SIGNATURE`) |
| `4..8` | `u32` | `version` | `0x0000_0200` (`CONTAINER_FORMAT_VERSION`, major `0`, minor `2`) |
| `8..12` | `u32` | `topology_crc32` | Bound topology or fingerprint CRC32 (`0` when unbound) |
| `12..16` | `u32` | `container_flags` | Known mask `0x0F` (compacted, zero holes): `SNAPSHOT (1<<0)`, `COMPILED_CACHE (1<<1)`, `PORTABLE_PACKAGE (1<<2)`, `LOCAL (1<<3)` |
| `16..24` | `u64` | `total_size` | Exact container byte length (`<= 64 MiB`, `MAX_CONTAINER_BYTES`) |
| `24..32` | `u64` | `domain_tag` | Optional caller/application domain tag (`CONTAINER_DOMAIN_TAG_CORE = 0` for official profiles; open fork band `>= 0x8000_0000_0000_0000`; `0` strictly enforced by `R1`/adapter codecs on `State`, `Cache`, and `Trace` profiles) |
| `32..34` | `u16` | `profile_kind` | Active upstream profiles: `1=State`, `2=Cache`, `3=Trace`, `4=Base` (`.lmnkb`); open fork band `0x8000..=0xFFFF` (`0` and `5..=0x7FFF` fail closed) |
| `34..36` | `u16` | `format_minor` | Minor profile version (must be `0`; non-zero fails closed with `VersionMismatch`) |
| `36..38` | `u16` | `section_count` | `0..=32` (`MAX_CONTAINER_SECTIONS`) |
| `38..40` | `u16` | `header_reserved` | Must be `0` (`ContainerError::Corrupted` otherwise) |
| `40..44` | `u32` | `section_table_crc32` | IEEE 802.3 CRC32 over the raw section directory bytes (`16 * section_count` bytes at fixed offset `64`; `0` when `section_count == 0`) |
| `44..60` | `[u8; 16]` | `reserved_future` | Must be all-zero (`CONTAINER_RESERVED_LEN = 16`) |
| `60..64` | `u32` | `header_crc32` | IEEE 802.3 CRC32 over canonical bytes `0..60` |

**Fail-closed header checks**: Any invalid `profile_kind`, non-zero `format_minor`, unknown flag bit (`container_flags & !0x0F != 0`), non-zero `header_reserved` or `reserved_future` bytes, header or section-table CRC32 mismatch (100% 1-bit flip coverage across header, section directory `kind`/`flags`/`offset`/`length`/`payload_crc32`, alignment padding, and payloads), or simultaneous `PORTABLE_PACKAGE | LOCAL` (`ContainerError::LocalContamination`) is rejected immediately.

### 2.2 Section Directory (`SectionEntry`, 16 B) & Namespace Policy

Each entry at fixed offset `64 + 16 * i` holds `(kind: u16, flags: u16, offset: u32, length: u32, payload_crc32: u32)`:

- `flags` MUST be `0` (enforced fail-closed on both encode and parse).
- **Strict ascending canonical `kind` order (`prev_kind < cur_kind`)**: Both `required_container_len`/`encode_container*` and `ContainerView::parse` reject duplicate or non-ascending section kinds unconditionally with `ContainerError::InvalidArgument`, guaranteeing deterministic serialization and unique canonical hash transcripts.
- Every `offset` is 64-byte aligned (`offset % 64 == 0`), monotonic, contiguous (with 64 B zero padding), and bounded within `total_size` using checked arithmetic.
- Every payload has `length > 0` and matches its IEEE 802.3 `payload_crc32`.
- **Namespace Policy (`is_valid_section_kind`)**:
  - `0x0000..=0x00FF` (Core registry): zero-gap IDs `1`, `2`, `3`, and `4` only (`0` and `5..=0x00FF` fail closed).
  - `0x0100..=0xFEFF` (Layer-local extension bands): `0x0100..` (`.lmnkl` state), `0x0300..` (`.lmnkc` calibration cache), `0x0400..=0x0405` (`Trace` Level-1 skeleton, records, optional width-4 public shadow ingress, optional `0x0404` hash-chained segment metadata, and optional `0x0405` public retained-node reference entries), and `0x0500..=0x0502` (domain-agnostic `4^d` folded retained node header, opaque record stream, and restart-safe scope-watermark checkpoint inside `.lmnkb`).
  - `0xFF00..=0xFFFF` (Reserved security): `0xFF01` (content hash) and `0xFF02` (signature) only (`0xFF03` reserved for future AEAD; all unknown `>= 0xFF00` IDs fail closed).

### 2.3 Canonical Section Kind Registry

| Kind ID | Constant | Layer | Contents |
| ---: | :--- | :--- | :--- |
| `1` | `SECTION_KIND_TRACE_BANK` | `Lv.2 core` | Serialized `TraceBank` slots |
| `2` | `SECTION_KIND_BOUND_BANK` | `Lv.2 core` | Serialized `BoundBank` axes & specs |
| `3` | `SECTION_KIND_KERNEL_STATE` | `Lv.2 core` | Serialized `KernelState` (`20 B`) |
| `4` | `SECTION_KIND_PROVENANCE` | `Lv.2 core` / `Lv.3 codec` | Covered `align(8)` policy-neutral `ArtifactProvenance` (`< 0xFF00`, authenticated by `0xFF01`/`0xFF02`: `schema_version = 1`, `parent_hash_scheme: u16` [unknown non-zero -> `Lacuna::Exterior`], `origin_kind: u8`, `parent_count: u8 (0..=4)`, `domain_tag: u64`, printable ASCII `declared_license_spdx` & `producer_tag` `<= 64 B` with portable host-path rejection, and `parent_digests: [[u8; 32]; 4]` with zero-enforced unused slots) |
| `0x0100` | `SECTION_SPACE_STATE_META` | `Lv.3 codec` | Inner `.lmnkl` `SpaceStateMeta` (`64 B`, schema v1, naturally 8 B aligned: `last_seen_parent_epochs: [u32; 4]` `@32..48`, `bound_axis_count: u8` `@48`, `15 B` zero-enforced reserved `@49..64`) |
| `0x0101` | `SECTION_DORMANT_PULSE` | `Lv.3 codec` | `.lmnkl` dormant `BoundaryPulse` snapshot (`64 B`) |
| `0x0300..=0x0305` | `SECTION_CALIBRATION_*` | `adapters/llm` | `.lmnkc` Calibration v1 (`CONTAINER_PROFILE_CACHE`, `COMPILED_CACHE \| LOCAL`, `domain_tag == 0`): metadata + `tokenizer_hash`, `BasePriorProfile`, `NullCalibrationEnvelope`, neutral refs, steering vectors, and `0x0305` SimHash hyperplanes |
| `0x0400..=0x0405` | `SECTION_TRACE_*` | `Lv.3 codec` | Level-1 `Trace` (`CONTAINER_PROFILE_TRACE = 3`, `SNAPSHOT`, `domain_tag == 0`): `64 B` `TraceHeader` (`shadow_ing_count: u32` `@32..36`, `decay_unit_sec: u32` `@36..40` [`0` = `DISABLED`], `header_flags: u8` `@40` [bit `0` = `INGRESS_WRAPPED`, bit `1` = `RETAINED_REFS_SATURATED`], `23 B` zero reserve `@41..64`), `64 B` `ShadowTraceRecord`s (`0x0401`), `32 B` `IngressSkeletonEntry` array (`0x0402`), optional `1,216 B` `ShadowIngressSkeletonEntry` array (`0x0403`, omitted when `shadow_ing_count == 0`, strict 1:1 `step_index` bijection with `IngressEventKind::PublicShadow`), optional `48 B` `align(8)` `TraceSegmentChainMeta` (`0x0404`: `schema_version = 1`, `segment_index: u32`, `start_step_index: u64`, `prev_segment_blake3: [u8; 32]`), and optional `48 B` `align(8)` `TraceRetainedRefEntry` array (`0x0405`: `step_index: u64`, `domain_tag: u64`, `node_blake3: [u8; 32]`; omitted when empty for byte-identical compatibility) for hash-chained 256-slot continuous replay (opt-in Level-2 snapshots use independent PQ-self-framed `160 B` `LMSR` 2-tier DEK-wrap AEAD with `@4..6 format_version = 1` and `min_seal_scheme` over `LocalBlobStore`) |
| `0x0500..=0x0502` | `SECTION_RETAINED_*` | `Lv.3 codec` | Domain-agnostic `4^d` folded public retained nodes inside `.lmnkb` (`CONTAINER_PROFILE_BASE = 4`, `CONTAINER_FLAG_LOCAL == 0`, `<= 4 MiB`/leaf): `40 B` `align(8)` `RetainedNodeHeader` (`0x0500`: `schema_version = 1` `@0..2`, `depth: u8` `@2`, `child_count: u8` `@3`, `record_count: u32` `@4..8`, `min_epoch: u64` `@8..16`, `max_epoch: u64` `@16..24`, `total_payload_bytes: u64` `@24..32`, `node_flags: u32 = 0` `@32..36`, `reserved: u32 = 0` `@36..40`) paired with `SECTION_KIND_PROVENANCE = 4` (`parent_digests[0..child_count]`, distinct non-zero child digests) and `align(8)` opaque record stream (`0x0501`, structural `(scope_key, generation, RetainedRecordKind)` filtering; rollup nodes `depth > 0` enforce `record_count == 0`), plus mutually exclusive `0x0502` (`SECTION_RETAINED_WATERMARKS`, `16 B` header + `24 B` strictly ascending entries) for restart-safe scope-watermark persistence. Confined `4^d` retained nodes and restart-safe confined watermark checkpoints (`inner_kind = 1` inside the encrypted `40 B` inner header, strictly disjoint from `inner_kind = 0` nodes) use orthogonal PQ-self-framed `160 B` `LMSN` 2-tier DEK-wrap 4 KiB padded AEAD seals (`4-byte format tag "LMSN"`, `@4..6 format_version = 1`, dual `domain_tag` + `space_binding_blake3` AAD, `min_seal_scheme`, all-zero nonce rejection, PQ `Lacuna::Exterior`, 3-way `LMSL <-> LMSR <-> LMSN` cross-format transplant rejection) over `LocalBlobStore` |
| `0xFF01` | `SECTION_KIND_CONTENT_HASH` | `Lv.0 / Lv.3 codec` | `40 B` `CryptoFrameHeader` (`8 B`, `HashScheme::Blake3 = 1`) + `32 B` BLAKE3 content digest |
| `0xFF02` | `SECTION_KIND_SIGNATURE` | `Lv.0 / Lv.3 codec` | `72 B` `CryptoFrameHeader` (`8 B`, `SigScheme::Ed25519 = 1`) + `64 B` Ed25519 signature (`verify_strict`), bound to `0xFF01` and `sig_scheme_id` |

### 2.4 Zero-Dependency `Lv.2` Verification Ports (`core/src/crypto_port.rs`)

`substrate/abstraction/core/src/crypto_port.rs` (`#![no_std]`, `0 alloc`, `0 unsafe`, `0 float`, `0` external deps) defines the PQ-bounded, slice-based cryptographic verification ports (`DigestPort`, `SignatureVerifierPort`, `AeadCipherPort`), `#[non_exhaustive]` scheme identifiers (`HashScheme`, `SigScheme`, `AeadScheme`), `CoreCryptoError`, and zero-allocation `LMNK-V1-*` canonical transcript helpers (`digest_canonical_container`, `digest_canonical_container_parts`, `encode_canonical_sig_transcript`) directly over `ContainerView::parse_unclassified`. Concrete implementations remain isolated in `platform/crypto`.

---

## 3. Cryptographic Integrity & Axiom Framing Gate (`codec/src/{framing,integrity_codec}.rs` + `platform/crypto`)

All cryptographic frames and self-framed seals (`integrity.lmnkhash`, `signature.lmnksig`, `LMNK` `0xFF01`/`0xFF02`, `LMSL`, `LMSR`, `LMSN`) pass through a single axiom-subordinate framing gate (`substrate/interpretation/codec/src/framing.rs`: `Unclassified x Lacuna` classifying `Unobserved`, `Interior`, `Exterior` [valid future-PQ schemes], and `Undefined` [malformed/reserved/fork/downgrade] before issuing `Clearance<Observed, _>`). All physical cryptographic operations are isolated inside `platform/crypto` (`liminika-platform-crypto`) using 6 audited Ed2024 crates (`blake3`, `chacha20poly1305`, `ed25519-dalek`, `getrandom`, `subtle`, `zeroize`). Weak algorithms (MD5, SHA-1) and internal SHA-256 fallback paths do not exist at the type level.

- **Common `8 B` `CryptoFrameHeader` (`v1`) & Single Hash Scheme (`HashScheme::Blake3`)**:
  - Header layout: `[frame_version: u8 = 1 (@0), scheme_id: u8 (@1), reserved: u16 = 0 (@2..4), payload_len: u32 (@4..8)]` (`payload_len` must equal the remaining slice length; `0x80..=0xFF` is the fork band).
  - All internal formats (`.lmnk` resources, `.lmnkb` standalone base artifacts, `.lmnkp` packages, `.lmnkl` state, `.lmnkc` calibration containers, Level-1 `Trace`) standardize on BLAKE3 (`HashScheme::Blake3 = 1`, `0xFF01` / `integrity.lmnkhash`, `40 B` total) and Ed25519 (`SigScheme::Ed25519 = 1`, `0xFF02` / `signature.lmnksig`, `72 B` total). Key-first `VerifyingPublicKey::scheme()` matching runs before signature verification, and bounded slice ports (`MAX_HASH_BYTES = 128`, `MAX_SIGNATURE_BYTES = 4,691`, `MAX_PUBLIC_KEY_BYTES = 2,592`) leave headroom for future ML-DSA-65/87 schemes. `inspect_seal_bytes` accepts active fixed scheme `1` (`SEAL_SCHEME_XCHACHA20_POLY1305`) and active variable-length opaque-wrap scheme `2` (`SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305`, `header_bytes` in `96..=8,192 B`, `% 8 == 0`, `16 B` tag), while classifying structurally valid unknown future official PQ (`3..=0x7FFF`) and fork-band (`0x8000..=0xFFFF`) schemes as `Lacuna::Exterior` prior to active 16-byte tag enforcement (accepting `16..=64 B` tags on PQ `Exterior` frames; truncated, misaligned, zero-scheme, or downgraded frames classify as `Lacuna::Undefined`). `liminika hash <file> [--json]` provides a bounded built-in BLAKE3 CLI utility.
- **Canonical 60-Byte Header & Domain-Separated Transcripts (`LMNK-V1-*`)**:
  - Containers hash the full 60-byte canonical header (`0..60` with `total_size = 0`, `section_count = non_security_count`, `header_reserved = 0`, `section_table_crc32 = 0`, covering `profile_kind`, `format_minor`, and `reserved_future`) concatenated with each non-security section's canonical 12-byte header `(kind: u16, flags: u16, payload.len() as u64)` and raw payload under `"LMNK-V1-HASH\0" || hash_scheme.code_u16().to_le_bytes()`. Signatures sign `"LMNK-V1-SIG\0" || version.to_le_bytes() || domain_tag.to_le_bytes() || profile_kind.to_le_bytes() || container_flags.to_le_bytes() || hash_scheme.code_u16().to_le_bytes() || sig_scheme.code_u16().to_le_bytes() || (digest.len() as u32).to_le_bytes() || digest` (`verify_strict`, stack buffer sized to `CANONICAL_SIG_TRANSCRIPT_MAX_BYTES = 192 B` for up to `128 B` future digests).
  - Packages (`.lmnkp`) hash non-integrity entries sorted by UTF-8 name bytes—each framed as `(name.len() as u64).to_le_bytes() || name.as_bytes() || (payload.len() as u64).to_le_bytes() || payload`—under `"LMNK-V1-PKG-HASH\0" || hash_scheme.code_u16().to_le_bytes()`, and sign `"LMNK-V1-PKG-SIG\0" || hash_scheme.code_u16().to_le_bytes() || sig_scheme.code_u16().to_le_bytes() || (digest.len() as u32).to_le_bytes() || digest`.
  - `.lmnkc` calibration containers route `0xFF01`/`0xFF02` verification through `Lv.2` `DigestPort` / `SignatureVerifierPort` (`CalibrationProfile::encode_sealed` / `decode_verified`); CRC-only `CalibrationProfile::decode` fails closed with `CalibrationError::IntegrityVerificationRequired` whenever any `>= 0xFF00` security section is present.
- **Verification Policies (`IntegrityPolicy`)**:
  - `AllowUnsigned`: Accepts unsigned artifacts, but fails closed if any present digest, signature, or unknown `>= 0xFF00` security section is malformed or tampered.
  - `RequireContentHash`: Requires a verified BLAKE3 digest (`IntegrityTrustLevel::ContentHashVerified`).
  - `RequireSignature(VerifyingPublicKey)`: Requires both a verified BLAKE3 digest and a strict Ed25519 signature (`IntegrityTrustLevel::SignatureVerified`).
- **Key Hygiene**: Secret 32-byte Ed25519 signing seeds are wrapped in `Zeroizing` buffers inside `platform/crypto` (rejecting all-zero seeds), never leave `platform/crypto` unzeroized, and are written via scoped `SigningKeyPair::save_via` into `platform/fs` atomic same-directory create/rename from a pre-restricted temporary file (Unix `0o600` + parent-dir `fsync`; Windows owner-only `*<SID>:(F)` ACL via `platform/process` `WindowsSystem32AclEnforcer`, locale-independent SDDL verification, and exclusive `share_mode(0)`).

- **Standalone `.lmnkb` Base Artifacts & Mechanism vs. Policy Separation (`codec/src/{base_artifact,provenance}.rs`)**:
  - `.lmnkb` containers (`CONTAINER_PROFILE_BASE = 4`, `CONTAINER_FLAG_PORTABLE_PACKAGE`, `CONTAINER_FLAG_LOCAL == 0`) accept any caller `domain_tag: u64` (`0` core neutral or `>= 0x8000_0000_0000_0000` fork/extension band) and require a covered `SECTION_KIND_PROVENANCE = 4` (`< 0xFF00`) whose `domain_tag` matches the container header and whose strings contain zero host path fragments.
  - Verification reports two orthogonal factual axes—**Axis 1 (`IntegrityState`)**: `UnsignedSelfDeclared`, `ContentHashMatched`, or `SignedByKey { key_fingerprint, scheme, key_trust: UnverifiedSigner | TrustedByCallerPolicy }`; **Axis 2 (`ParentChainState`)**: `NoParents`, `DeclaredUnresolved`, or `AllParentsDigestMatched`. Cryptographic verification establishes solely post-creation **Integrity** (zero tampering, substitution, or stripping) and never certifies the **Legal Truth** of initial self-declarations.
  - Acceptance decisions stay cleanly decoupled inside caller-supplied `ArtifactAdmissionPolicy` implementations (`OfficialPermissivePolicy` positive-only SPDX allowlist vs. `CallerDecidedPolicy`).

---

## 4. Portable `.lmnkp` 4-Element Store-ZIP Package & Three-Stage Validation

Implemented in pure `R1` (`substrate/interpretation/codec/src/{zip_codec,package}.rs`) using pure Rust `std` (zero third-party archive dependencies, strictly `Copy` 0-`String` `LmnkPackageError` sealed under `EA-04`) with physical disk I/O delegated to `platform/fs`:

- **Archive Rules**: Method 0 (**Store-only**, uncompressed), `LMNKP_MAX_PACKAGE_BYTES = 64 MiB`, `LMNKP_MAX_ENTRIES = 64`, `LMNKP_MAX_NAME_BYTES = 256`, 3-OS deterministic fixed DOS epoch `1980-01-01 00:00:00`, OS-independent `version_made_by = 20`, zero attributes/comments. Rejects compression, encryption, data descriptors, multi-disk archives, ZIP64 sentinels, trailing bytes, duplicate or case-colliding names, span overlaps/gaps, LFH-vs-CD mismatches, and CRC32 mismatches.
- **64-Byte Payload Alignment**: PKZIP extra-header ID `0x4C4D` (`"LM"`) aligns every `resources/<name>.bin` entry and optional `base.lmnkb` entry directly to a 64-byte archive offset without nested container wrapping.
- **Canonical 4-Element Entry Set (Single-SSOT, Zero JSON)**:
  1. `source.lmnk`: Canonical `detach_local()` + `render_canonical()` `.lmnk 1.0` blueprint (single SSOT; zero comments, zero local paths, zero `zone = confined` subtrees).
  2. `base.lmnkb` (optional): 64 B-aligned portable `CONTAINER_PROFILE_BASE = 4` container (`CONTAINER_FLAG_LOCAL == 0`) verified on load through the unified `Lv.2` `.lmnkb` tamper-evidence and `ArtifactProvenance` validator (`VerifiedPackage::base_artifact`).
  3. `resources/<name>.bin`: Raw 64 B-aligned resource bytes in exact 1:1 correspondence with `source.lmnk` `resource` declarations; every payload's BLAKE3 must match its `source.lmnk` digest.
  4. `integrity.lmnkhash` + optional `signature.lmnksig`: `40 B` `CryptoFrameHeader` (`8 B`) + `32 B` BLAKE3 transcript (`LMNK-V1-PKG-HASH\0`) authenticating `source.lmnk`, optional `base.lmnkb`, and every `resources/*.bin`, optionally signed by a `72 B` strict Ed25519 signature (`LMNK-V1-PKG-SIG\0`).
  Any missing, duplicate, legacy (`integrity.blake3` / `signature.ed25519`), or undeclared surplus entry fails closed immediately.
- **Three-Stage Validation Check** (enforced on both packing and loading):
  1. **Extension check**: Rejects any `.lmnkl` or `.lmnkc` entry name (case-insensitive) as `LocalContamination`, and rejects nested `.lmnkp` archives fail-closed.
  2. **Binary flag check**: Inspects every entry beginning with the `"LMNK"` format signature regardless of filename, rejecting `CONTAINER_FLAG_LOCAL` and malformed containers fail-closed (and enforcing `CONTAINER_PROFILE_BASE` on `.lmnkb`).
  3. **Source-spec check**: Parses every `.lmnk` entry fail-closed via `liminika-spec`, rejecting `zone = confined` spaces, `.lmnkl` state bindings, and `ephemeral` restrictions.
- **`--detach-local` & `public_base_crc32` Parity**: Passing `--detach-local` strips `zone = confined` subtrees and `.lmnkl` paths via `SpecDocument::detach_local()` before packing, preserving `TopologyGraph::public_base_crc32()` and every public child's parent port bindings bit-for-bit between the full local graph and the portable package.

---

## 5. Per-File Slot Seal (`.lmnkl`) & Two-Layer Path Confinement

Implemented in pure `R1` (`substrate/interpretation/codec/src/{seal/,state_io.rs,state_store.rs,path_policy.rs}`) over `platform/fs` (`FsSlotStore`, `path_guard`, `fs_io`) and `platform/crypto` (XChaCha20-Poly1305 + `subtle`):

- **Outer `LMSL` Per-File Slot Seal (`<stem>.a.lmnkl` / `<stem>.b.lmnkl`), `LMSR`, and `LMSN` Variable-Length Envelope Key-Wrap Framing (`codec/src/{key_wrap,aead_seal}.rs`)**:
  - Every persisted `.lmnkl` space writes strictly across two physical alternating slots (`<stem>.a.lmnkl` and `<stem>.b.lmnkl`; logical locators ending in `.a.lmnkl` / `.b.lmnkl` or exceeding `254` bytes fail closed). There is zero unencrypted single-file `.lmnkl` persistence path.
  - **Single Non-Exposed Key-Wrap Abstraction (`DekWrapPort`)**: All three orthogonal sealed formats (`LMSL`, `LMSR`, and `LMSN`) wrap and unwrap ephemeral `EA-04` `SealDek` keys through `DekWrapPort` without assuming raw Key Encryption Key bytes exist in local memory. Standard in-memory `SlotKeyRing` and `SlotKek` realize `DekWrapPort` under scheme `1` (`SEAL_SCHEME_XCHACHA20_POLY1305`), while external non-exposed providers realize `DekWrapPort` under variable-length opaque-wrap scheme `2` (`SEAL_SCHEME_OPAQUE_WRAP_XCHACHA20_POLY1305`). Validated `WrappedDek` enforces `1 <= len <= MAX_WRAPPED_DEK_BYTES (4,048 B)` so even dual-wrapped `LMSL` headers fit within `MAX_SEAL_HEADER_BYTES = 8,192 B` (`88 + 2 * 4,048 = 8,184 <= 8,192`, `% 8 == 0`). Transient external provider unavailability (`DekWrapError::ProviderUnavailable` / `SlotSealError::KeyProviderUnavailable`) classifies as `Lacuna::Unobserved` (`SlotQuarantineEligibility::DoNotQuarantine`) and fails closed without downgrading or quarantining healthy slots.
  - **Shared 56-Byte Prefix Across `LMSL`, `LMSR`, and `LMSN` (Both Scheme `1` and Scheme `2`)**:
    - `@0..4`: 4-byte format tag (`"LMSL"`, `"LMSR"`, or `"LMSN"`)
    - `@4..6`: `format_version: u16 = 1`
    - `@6..8`: `seal_scheme_id: u16` (`1` local fixed-size XChaCha20-Poly1305 DEK wrap; `2` variable-length opaque `WrappedDek` + XChaCha20-Poly1305 payload; `3..=0x7FFF` future official PQ band [`Lacuna::Exterior`]; `0x8000..=0xFFFF` open fork band [`Lacuna::Exterior`]; `0` fails closed as `Lacuna::Undefined`)
    - `@8..10`: `header_bytes: u16` (`% 8 == 0`, `<= 8,192 B`; fixed `224` for `LMSL` scheme `1` and `160` for `LMSR`/`LMSN` scheme `1`; exact minimal `align8(88 + total_wrapped_len)` in `96..=8,192 B` for scheme `2`)
    - `@10..12`: `LMSL` stores `slot_id` (`@10`: `0=SlotA`, `1=SlotB`, `2=Export`) and `keywrap_flags` (`@11`: `0b01` Primary, `0b10` Recovery, `0b10` strictly on `Export`); `LMSR` and `LMSN` enforce `flags: u16 = 0`
    - `@12..16`: `bucket_len: u32` (positive multiple of `4,096 B`; `<= 64 MiB` for `LMSL`, `<= 4 MiB` for `LMSR`/`LMSN`)
    - `@16..56`: `LMSL` binds `save_seq: u64 >= 1` (`@16..24`) and Pathless `space_binding_blake3` (`@24..56`, `BLAKE3("LMNK-V1-SPACE-BIND\0" || blueprint_scope || space_name || domain || zone)`); `LMSR` binds `public_base_crc32: u32` (`@16..20`), zero `reserved_u32` (`@20..24`), and `level1_blake3` (`@24..56`); `LMSN` binds `domain_tag: u64` (`@16..24`) and `space_binding_blake3` (`@24..56`).
  - **Scheme `1` Header Tail (`@56..header_bytes`, Fixed Length, Unchanged)**:
    - `LMSL` (`224 B` total): `KeyWrap[2]` (`@56..200`, two `72 B` entries `[nonce: 24 B, wrapped_dek_and_tag: 48 B]`, all-zero when absent) + non-zero `payload_nonce` (`@200..224`).
    - `LMSR` & `LMSN` (`160 B` total): non-zero `kw_nonce` (`@56..80`) + `kw_ct_and_tag` (`@80..128`) + non-zero `payload_nonce` (`@128..152`) + zero `reserved` (`@152..160`).
  - **Scheme `2` Variable-Length Header Tail (`@56..header_bytes`, Natural `align(8)`)**:
    - `@56..80`: non-zero `payload_nonce: [u8; 24]` (shared fixed offset across `LMSL`, `LMSR`, and `LMSN`).
    - `@80..88` (`LMSL` dual-wrap descriptor): `primary_wrapped_len: u16` (`@80..82`, `0` iff `Primary` flag clear, `1..=4,048` iff set), `recovery_wrapped_len: u16` (`@82..84`, `0` iff `Recovery` flag clear, `1..=4,048` iff set), zero `reserved: [u8; 4]` (`@84..88`), followed by `primary_wrapped_dek[primary_wrapped_len]`, `recovery_wrapped_dek[recovery_wrapped_len]`, and `0..7 B` **strict all-zero tail padding** to exact `header_bytes = align8(88 + primary_wrapped_len + recovery_wrapped_len)`.
    - `@80..88` (`LMSR` & `LMSN` single-wrap descriptor): `wrapped_dek_len: u16` (`@80..82`, `1..=4,048`), zero `reserved: [u8; 6]` (`@82..88`), followed by `wrapped_dek[wrapped_dek_len]` and `0..7 B` **strict all-zero tail padding** to exact `header_bytes = align8(88 + wrapped_dek_len)`.
    - Any non-zero reserved byte, non-zero tail padding byte (including 1-bit flips), `wrapped_dek_len == 0`, length exceeding `4,048`, flag/length disagreement, or non-minimal `header_bytes` fails closed as `Lacuna::Undefined` (`MalformedFrame`).
  - **Canonical `LMNK-V1-*` Wrap Context & Full-Header Double-AAD Coverage**:
    - `DekWrapContext` constructs injective little-endian wrap AADs shared identically by scheme `1` and scheme `2`:
      - `LMSL` (`62 B`): `"LMNK-V1-KEYWRAP\0" || format_version:u16 || seal_scheme_id:u16 || wrap_role:u8 || slot_id:u8 || save_seq:u64 || space_binding_blake3:[u8;32]`
      - `LMSR` (`61 B`): `"LMNK-V1-REPLAY-L2-KW\0" || format_version:u16 || seal_scheme_id:u16 || public_base_crc32:u32 || level1_blake3:[u8;32]`
      - `LMSN` (`64 B`): `"LMNK-V1-RETAINED-KW\0" || format_version:u16 || seal_scheme_id:u16 || domain_tag:u64 || space_binding_blake3:[u8;32]`
    - Payload AEAD AADs bind the entire verified `header[0..header_bytes]` slice (covering `header_bytes`, wrap lengths, opaque wrapped DEKs, and tail zero padding): `"LMNK-V1-SEAL-AAD\0" || header[0..header_bytes]` (`LMSL`), `"LMNK-V1-REPLAY-L2\0" || header[0..header_bytes]` (`LMSR`), and `"LMNK-V1-RETAINED-PAYLOAD\0" || header[0..header_bytes]` (`LMSN`). All three formats are followed by `ciphertext[bucket_len]` (`[u32_le inner_len][inner_payload][0x00...]`, strict zero tail validation) and `poly1305_tag[16]`. 3-way `LMSL <-> LMSR <-> LMSN` and cross-scheme `1 <-> 2` transplants fail closed unconditionally.
  - **Inner `LMNK` Container (Schema v1)**: Section `0x0100` (`SECTION_SPACE_STATE_META`, `64 B`) persists `schema_version` (`1`, `@0..4`), `logical_epoch_id` (`@4..8`), `last_active_unix_sec` (`@8..16`), `decay_unit_sec` (`@16..20`), `topology_crc32` (`@20..24`), `phase_window_bits` (`@24..28`), `origin_flags` (`@28..32`, monotonically latching `STATE_META_FLAG_EVER_CONFIDENTIAL` / `STATE_META_FLAG_LOCAL_ONLY`), `last_seen_parent_epochs: [u32; 4]` (`@32..48`, unused slots `parent_count..4` strictly zero), `bound_axis_count: u8` (`@48`, `1..=8`), and `15 B` zero-enforced `reserved` (`@49..64`), paired with `0x0101` (`64 B` dormant `BoundaryPulse`) and 3-section epoch parity (`KernelState`, `TraceBank`, `BoundBank`).
  - **64-State Read-Only `load()`, `N+1` Heal, Key Rotation, Export Lease & Crash-Safe Release**: `SealedSlotPipeline::load_with_health` is 100% read-only (`0` disk writes/quarantines), resolves all `8 x 8 = 64` A/B `SlotProbe` states deterministically (failing closed unconditionally with `Acl` highest priority, followed by `TransientIo`, `KeyProviderUnavailable` [`Lacuna::Unobserved`, zero quarantine], `KeyUnwrapFailed` to defeat unauthenticated `save_seq` rollback, non-corrupt future format/scheme versions [`Lacuna::Exterior`, zero silent rollback], and `Valid(N) == Valid(N)` clones), enforces `min_seal_scheme` and process-local `high_water_save_seq`, and reports `SlotHealth::DegradedCorruptPeer` strictly for `SlotQuarantineEligibility::ConfirmedCorrupt` peers eligible for explicit `N+1` `heal_degraded_slot` (forbidden on Recovery-only boot). `FsSlotStore::read_confined_slot` enforces owner-only ACLs (`0o600` on Unix / `verify_owner_only` on Windows) fail-closed before reading any slot. `rotate_kek` authenticates both slots under `(old_kek, new_kek)` and converges both slots sequentially (`N+1`, `N+2`) for crash-resumable rotation. `export_sealed_capsule` consumes affine `HumanExportWitness` to emit a Recovery-only `SealedExportLease` (`KeyWrap[0]` stripped, `slot_id = Export`); `import_sealed_export` rejects any existing `.a` or `.b` slot (`AlreadyExists`) and publishes via atomic `write_confined_slot_create_new`. `persistent_release_space` sweeps strictly matching orphan `.tmp.*`/`.tmp` siblings, removes `.corrupt` files, and deletes corrupt/older (`lower save_seq`) slots strictly before the newest (`higher save_seq`) slot to prevent mid-release rollback resurrection.
- **Two-Layer Path Confinement**:
  - **Archive-Relative Path Policy (`liminika-codec::path_policy`, pure string, `0 std::fs`, WASM)**: Validates POSIX relative archive paths and logical `.lmnkl` state locators (rejecting `.a.lmnkl`/`.b.lmnkl` suffixes, `len + 2 > 256`, `..`, `\`, `:`, control bytes, Windows forbidden chars, trailing `.`/space, and reserved Win32 device names).
  - **Local OS Path Guard (`liminika-platform-fs::path_guard`, filesystem)**: Confines local I/O under a designated root directory (`validate_confined_relative_path`, walking every ancestor top-down to reject symlinks/reparse points, case-folding collisions, file/dir collisions, and Unicode NFD/NFC spoofing) and rejects Win32 device namespaces (`\\.\`) and non-disk verbatim namespaces (`\\?\GLOBALROOT\...`).
