# LiminiKa Design Rationale & Engineering Principles

This document records the durable architectural axioms, rejected design paths, cross-OS traps, and community review principles behind LiminiKa. It is written for both human contributors and automated engineering tools so design intent stays legible without duplicating live tables from the five auto-generated maps:
[`ARCHITECTURE_MAP.md`](../maps/ARCHITECTURE_MAP.md) |
[`VERIFICATION_MAP.md`](../maps/VERIFICATION_MAP.md) |
[`BOUNDARY_CELL_MAP.md`](../maps/BOUNDARY_CELL_MAP.md) |
[`EXCISION_MAP.md`](../maps/EXCISION_MAP.md) |
[`ALLOWLIST_MAP.md`](../maps/ALLOWLIST_MAP.md).

---

## 1. Epistemological Scope & Unified Monotonic Boundary Cut Axis

### 1.1 Formal Interior (`R0`/`R1`) vs. Undefinable Reality Outside `liminal`

Every formal axiom in LiminiKa holds strictly inside **Abstraction (`R0`)** and **Interpretation (`R1`)**. Concrete neural forward passes, operating systems, physical hardware, and human intent remain **undefinable realities outside `liminal`** (`False` / `Unclassified<T>`):

- **External input quarantine (`Unclassified<T>`)**: Raw inputs from outside the formal boundary enter wrapped in `Unclassified<T>` and can be promoted to at most `Lacuna::Exterior` (epistemological exteriority) by an interpretation boundary. They drop to `Lacuna::Undefined` strictly when an invariant, framing rule, or safety contract is violated. Epistemological exteriority (`Exterior`) and runtime failure (`Undefined`) are never conflated.
- **Honest scope of `O(1)` control**: Deterministic `liminal` classification, `Shadow` pruning, and 3-stage `PublicStreamArbiter` / `ConfinedStreamArbiter` control eliminate redundant routing, invalid side effects, and tainted egress in `O(1)` integer time. They do **not** bypass or replace continuous neural forward passes when an external LLM must process distinct prompts. Keeping this line between discrete control and continuous inference explicit prevents overstated claims and overfitting.

### 1.2 Primitive Binary Cut `liminal` -> Minimal 4-Valued `Lacuna` & Plane Separation

The primitive operation of the substrate is a **binary cut (`liminal`)** separating an admitted side (`True`) from its complement (`False`). Four-valued `Lacuna` (`Unobserved < Interior < Exterior < Undefined`) is a minimal fold of binary cuts, governed by two distinct composition laws that must never be mixed:

1. **Orthogonal parallel product (`2 x 2`)**: Independent binary axes compose cleanly into four quadrants, generating the four colorless root domains (`Active | Passive x Internal | External` -> `State`, `Contact`, `Trace`, `Verify`) and the 2 x 2 universal storage matrix (`Portable | Local x Truth | Transport/Disposable` -> `.lmnk` and `.lmnkb` in `Portable x Truth`, `.lmnkp` 4-element package, `.lmnkl`, and `.lmnkc`).
2. **Priority-ordered nested guard (`max`)**: Sequential cuts (`Undefined > Unobserved > Exterior > Interior`) form an acyclic bounded join-semilattice (`fold_lossless = max`, [`INV-07`](../maps/VERIFICATION_MAP.md)). Parallel bitwise OR (`|`) is strictly forbidden for folding `Lacuna` codes because `Interior (0b01) | Exterior (0b10) = Undefined (0b11)` would turn normal external contact into a fatal fault.

Binary and 4-valued folds govern strictly the **Control Plane** (admission, confinement, state transitions, and isolation). The **Data and Diagnostic Plane** preserves full resolution inside typed `Err(Reason)` payloads (`#[non_exhaustive]` boundary error enums, `SlotRecoveryAction`, 4-band C-ABI status codes, `FirstDivergenceCell`, and 64 B trace/pulse records) so operators can still diagnose and recover encrypted local state years later.

**Flat Concrete-Type Aperture for Dynamic Depth**: Instead of nested generic wrappers (`Liminal<Liminal<T>>`) or blanket framework traits that bake depth into compile-time types and bloat `Lv.0`, LiminiKa fixes a flat single-step aperture (`Clearance`, `Lanes4`, `64 B LacunaRuleTable`, `StateMask256`, width-4 `Shadow`, and `const fn` closure checks) analogous to fixed-width CPU registers, and scales dynamically by iterating that aperture over flat CSR graphs (`TopologyGraph`) and paged slots (`PageManager`) at `0 B` per-space device memory growth ([`INV-19`](../maps/VERIFICATION_MAP.md)).

### 1.3 Four Stages of Monotonic Boundary Cut

1. **Stage 1 -- Cognitive Cut, 3-Depth `Release`, and `InExecution <-> OutOfExecution`**:
   - Visibility narrows monotonically along `Envelope (100%) -> Runtime (graph) -> WindowFrame (+-4) -> Zone (PublicOnly) -> Shadow (active_mask)`.
   - Closing an observed locus (`1 -> 0`) separates into three irreversible depths: (a) *Static cognitive cut* (`MaskToUnobserved` / `active_mask = 0`, zero side effects), (b) *RAM Residency Release* (scrubs resident memory, leaves disk intact, runtime-autonomous), and (c) *Disk Persistent Release* (crash-safe removal of all 4 local slot artifacts, gated strictly on a `Human` witness).
   - Zero-cognitive scope enforces physical **Zero-Touch** (`0 B` and zero iteration over confined state under `PublicOnly`, [`INV-09`](../maps/VERIFICATION_MAP.md)) without suppressing `required_mask` or `Undefined` (`FrameBoundary<Src, Dst>` + `Suspended(FaultIsolated)` latch).
   - Live mutable state transitions belong strictly to **`InExecution`** (single CAS path in `shadow_tx/`); initialization, read-only observation, codecs, offline `Verify`, benchmarks, and disk release belong to **`OutOfExecution`**.
2. **Stage 2 -- Open-World `Lacuna` vs. Closed-World Exclusive Domains (Two-Stage Lock)**:
   - Observation boundaries where `Unobserved` (OOD `KL = 0`) and `Exterior` (forward-compatible framing) carry meaning retain 4-valued `Lacuna`.
   - Statically binary execution/isolation domains (safe vs. `unsafe`, pure vs. OS I/O, `Public` vs. `Confined`, integer vs. float) use a **Positive-Only Cut** with a two-stage lock: (1) Rust type-level sealing (opaque newtypes, sealed constructors, `compile_fail` witnesses) plus (2) static `xtask` `RustIr` enforcement blocking local escapes inside function bodies (`EA-01..EA-05`).
3. **Stage 3 -- `Shadow` Convergence & Monotonic State Transition (`Reserved -> Active | Disabled`)**:
   - Admitted candidates evaluate inside strict width-4 zone-typed `Shadow` frames separating `Evaluated(None)` from `Undefined`.
   - The 4-tuple CAS commits strictly on the positive precondition (`Reserved -> Active`) and drops the entire complement to `Disabled` (zero state mutation + `EA-04` full-capacity scrub, [`INV-11`](../maps/VERIFICATION_MAP.md)).
4. **Stage 4 -- Path Stripping, Relative Complement, and Counterfactual Mirroring (`OutOfExecution`)**:
   - Macro `R1` paths (`PathBound<T>`) are stripped via `strip_path() -> Pathless<T>` before entering micro `R0` tables, `R2` platform layers, or C-ABI outputs so internal hierarchy never leaks.
   - Complement operations over `StateMask256` (`M_U + M_I + M_E + M_Undef = 1_256`, pairwise disjoint) are always taken as a **relative complement** (`!M_s & U_admitted`) restricted to the admitted cognitive/zone universe, preventing inactive-lane or confined-state inference.
   - Offline `Verify` and test suites apply **counterfactual mirror checks** along two laws: symmetry/antisymmetry between valid alternatives (asymmetry exposes a bug or missing `liminal` cut) and absorption for `Undefined`/security vetoes (any veto must remain rejected in the mirrored run, catching fail-open defects).

---

## 2. Core Structural Decisions & Why

- **Four-axis version separation**: Crate SemVer (`Cargo.toml`), C-ABI framing (`0x0000_0B00`), unified `LMNK` container framing (`0x0000_0200`, monotonic pre-1.0 convergence toward `0x0001_0000` at `v1.0.0`), and internal self-contained payload/cryptographic schemas (`v1` for `SpaceStateMeta` / `.lmnkc` / `ddmin --map` JSON, `header_bytes: u16` PQ self-framing, slice signing ports) evolve independently so a post-quantum signature swap, container format upgrade, or internal schema refinement never forces an unrelated ABI or SemVer break.
- **Four environment-isolation capability layers (`platform/{fs,crypto,net,process}`)**: `R0`/`R1` code, artifacts, and tests stay 100% environment-independent; OS- and crypto-dependent mechanics are confined strictly inside four single-capability parent layers over `liminika-codec` only (`0 runtime`, `0` cross-platform or adapter deps, `Law R2 = 0`, [`INV-21`](../maps/VERIFICATION_MAP.md)). Internal subdivision inside a parent layer is permitted without adding new top-level platform crates.
- **Two-zone confinement (`Public` vs. `Confined`)**: Separate resident LRU pools, separate telemetry/recall/trace/ingress rings, move-only redacted types with `EA-04` `Drop` scrubbing, and irreversible `BroadcastProfile` locking guarantee 0-bit paired-world non-interference ([`INV-09`](../maps/VERIFICATION_MAP.md), [`CELL-20`](../maps/BOUNDARY_CELL_MAP.md)).
- **Width-4 invariant frame**: A universal width-4 frame (`Lanes4`, `64 B LacunaRuleTable`, width-4 `Shadow`, `ProvenancePin4`, `MAX_LAYER_PARENTS = 4`, `<= 4` immediate subdirectories) fits one cache line, keeps worst-case branch/DAG bounds constant, and stays closed under narrowing, 4-to-1 fold, cross-frame handoff, and two-zone composition.
- **Non-LLM generality**: `substrate/` (`abstraction/*` + `interpretation/*`) contains zero LLM, database, GUI, or network terms, allowing embedded, robotics, or game-control hosts to consume the same zero-alloc kernel, `liminika-kit --no-default-features`, or 18-function C-ABI (`ffi/abi_manifest.json`) without LLM coupling.
- **Immutable `CELL-01..CELL-40` leaf IDs & 4-layer `CircularLayer` 4-Tree**: Existing [`BOUNDARY_CELL_MAP.md`](../maps/BOUNDARY_CELL_MAP.md) leaf IDs are permanent audit coordinates orthogonal to their Prefix-Free width-4 x depth-4 `CircularLayer` `MacroCell -> <= 4 SubCell/Leaf` 4-Tree coordinates (up to `256` leaves) so new boundaries fold cleanly into any branch without renumbering historical cells.
- **Dual write-only projection (anti-rot design)**: Single SSOT ledgers (`xtask/src/envelope/`, `.lmnk`, `invariants.rs`, C headers) project write-only into generated maps, `ffi/abi_manifest.json`, and this document's sentinel block. Runtime code never reads generated Markdown maps (`Human > Envelope > System`), and `xtask` never links workspace runtime crates.

---

## 3. Allowlist Discipline

Every exception to a Default-Deny rule is treated first as a **missing `liminal` cut signal**: before adding an allowlist entry, ask whether introducing one clean type boundary eliminates the exception entirely (for example, separating `LoopbackConfinedPermit` from `EgressPermit` rather than weakening `EgressPermit`). At the same time, OS-specific implementation quirks (such as macOS `/var` root symlinks or Windows Defender sharing-violation retries) are intentionally isolated in [`ALLOWLIST_MAP.md`](../maps/ALLOWLIST_MAP.md) instead of causing artificial type explosion.

To prevent allowlists from decaying into stale exemptions:

- **Static Zero-Use Enforcement (`cargo xtask --check`)**: Any allowlisted OS capability (`std::{fs,net,time,process,os,env}`), FFI `unsafe` file, declassification call file, declared external dependency, or `GLOBAL_IGNORE_ALLOWLIST` entry that drops to zero actual uses fails closed immediately ([`INV-20`](../maps/VERIFICATION_MAP.md)).
- **Counterfactual ablation in tests (`LawEnvelope`), zero production toggles**: Necessity proofs for Layer 2 semantic exceptions live strictly in `cargo test` against strict baselines. Production code must never add bypass flags or test-only allowlist disable toggles.

<!-- BEGIN:AUTO_ALLOWLIST_SUMMARY -->
> Auto-synced by `cargo xtask --sync-maps` from `xtask/src/envelope/` (verified read-only by `cargo xtask --check`). Full ledger: [ALLOWLIST_MAP.md](../maps/ALLOWLIST_MAP.md).

| Allowlist Axis | Current Allocation | Enforcement |
| :--- | :--- | :--- |
| Audited FFI `unsafe` | `7` files / exact cap `18` blocks | `EA-03` + Exact-Cap & Zero-Use Enforcement |
| External dependencies (`platform/crypto` only) | `6` audited crates (`18/19` crates at `0`) | `dag` + `cargo deny` + Zero-Use Enforcement |
| Zero-float policy | `15` strict zero-float / `2` float-permitted System crates | `purity` (`zero_float`) |
| Default-Deny OS files (`fs`/`net`/`time`/`process`) | `3` / `1` / `1` / `3` src files | `EA-01` + Static Zero-Use Enforcement |
| Declassification call cap | `4` files / exact cap `5` calls | `declassify_constitution` + Exact-Cap & Zero-Use Enforcement |
| Audited non-`Confined*` EA-04 accessors | `8` methods | `EA-04-2` + Ghost-Entry Enforcement |
| Authorized manual `#[ignore]` probes | `2` entries | `GLOBAL_IGNORE_ALLOWLIST` bidirectional |
| Layer 2 semantic exceptions | `6 / 8` (`6` Verified, `0` PendingAudit) | `allowlist_audit` FK-JOIN |
<!-- END:AUTO_ALLOWLIST_SUMMARY -->

---

## 4. Negative Knowledge (Rejected Designs & Why)

The patterns below were evaluated and intentionally rejected (specific excised identifiers and reconstruction triggers live in [`EXCISION_MAP.md`](../maps/EXCISION_MAP.md)):

### 4.1 Axioms, Framing & Type Cuts

- **Unauthenticated section-table framing**: Leaving section kind or flags outside header digest coverage allows structural tampering without breaking payload checksums. Unified `LMNK` covers the canonical 60 B header and `section_table_crc32` fail-closed.
- **Positional identical-type mask constructors (`ScopeFrame::new(focal, read, write)`)**: Three adjacent `u16` parameters invited silent cyclic argument transposition and zeroed `write_mask` in replay codecs and probes. Excised workspace-wide and replaced with named `ScopeMasks { focal, read, write }` + `ScopeFrame::from_masks`, enforced statically by `xtask`.
- **Bitwise OR (`|`) folding of `Lacuna` codes**: Because `Interior (0b01) | Exterior (0b10) == Undefined (0b11)`, bitwise OR turns normal external contact into a fatal fault. Replaced strictly by the priority join-semilattice `fold_lossless = max`.
- **Conflating `Unobserved` telemetry (`observed_mask == 0`) with zero headroom**: Treating an empty `AxisTelemetrySnapshot` as `headroom_q7 = 0` crushed budgets into minimal context on startup. Replaced by `Option<u8>` (`observed_tightest_headroom_q7`), where `None` preserves existing budgets.
- **Reusing a shared KV slot on an empty `StablePrefix`**: Marking `PartitionPlan::shared_slot_reusable` true when `prefix_len == 0` risks pinning user-prompt tokens into a shared KV slot. Reuse now requires a non-empty stable prefix (`prefix_len > 0`) and an assembled non-empty `system_prompt`.
- **Swallowing score spikes when `IQR == 0`**: Returning `Normal` unconditionally whenever `Q1 == Q3` masked large positive or negative score outliers in flat distributions. Replaced by an explicit `ZeroIqrGuarded` fence comparing deviations against the median so genuine spikes remain flagged.
- **Speculative rollback / undo mutation logs**: Mutating live runtime state mid-turn and attempting to undo on error caused subtle eviction-callback ordering and resident-leak bugs. Replaced by Tree-Borrows-style monotonic `Reserved -> Active | Disabled` staging with deferred `on_slot_evicted`.
- **Raw constructors on capability permits or synthetic test backdoors**: Any public or `cfg(test)` constructor bypassing `step_kernel_validated` turns affine `Clearance` enforcement into advisory convention. All permits consume real `Lv.1` clearances and validate `JunctionMatchInfo` fail-closed.
- **Hardcoded license refusals inside codecs or conflating cryptographic Integrity with Legal Truth**: Embedding license blocklists inside core container codecs couples the substrate to one repository's policy, while overstating signatures as proof of legal truth misleads downstream consumers. Standalone `.lmnkb` artifacts authenticate `ArtifactProvenance` inside covered `SECTION_KIND_PROVENANCE = 4` (`< 0xFF00`) and return strictly factual two-axis states (`IntegrityState` x `ParentChainState`), delegating acceptance to caller-supplied `ArtifactAdmissionPolicy` (`OfficialPermissivePolicy` positive-only allowlist vs. `CallerDecidedPolicy`).
- **Silent `CriticalChannel` saturation or mismatched `lru_capacity` during offline replay**: Comparing only pinned `CriticalChannel` slices when both baseline and replay dropped critical records past slot 32 produced false `deterministic_match = true` reports, and hardcoding `REPLAY_LRU_CAPACITY = 32` drifted from live `DEFAULT_LRU_CAPACITY = 8` on `> 8`-space graphs. Offline replay now fails closed on `CriticalChannel` overflow, aligns `RoutineChannel` (`256`) with `INGRESS_RING_DEFAULT_CAPACITY` (`256`), accepts explicit `lru_capacity` across hash-chained `0x0404` segments (`replay_level1_segments`), and supports two-level `ddmin` shrinking beyond `MAX_DDMIN_STEPS = 256`.
- **Hardcoded physical hardware tiers or model-specific probes in `substrate/`**: Coupling control logic to one device memory tier or model name destroys portability. Physical headroom derives dynamically via `BoundBank` and `ResourceBroker` (`AxisId(0..8)`).

### 4.2 Two-Zone Confinement, Persistence, Telemetry & Conformance

- **Single global epoch counter, ring, or warm pool across zones**: Sharing counters or buffers between `Public` and `Confined` spaces leaks confined activity into `PublicOnly` observations (`1`-bit side channel). Public and confined planes maintain physically disjoint epochs, pools, arenas, recall/trace/ingress rings, and compile-time `PublicTelemetryTurnInput`.
- **Dropping `PORT_OBS_FLAG_VETOED` across `Shadow -> Lv.1`**: Leaving required-guard vetoes unread inside `step_kernel` allowed vetoed turns to commit `Active`. `step_kernel` now propagates `PORT_OBS_FLAG_VETOED` into `PULSE_FLAG_POLICY_VETO`, clearing tension and revoking `Action`/`Commit` while keeping legal multi-lane fallback distinct.
- **Returning minted `Clearance` witnesses from helper functions**: Exposing helpers that return `Clearance<Action|Commit>` weakens lexical confinement and enlarges forgery surfaces. Drivers consume minted clearances internally (scoped driver pattern) instead of returning them.
- **Unscrubbed `Option<T>` payloads, by-value confined returns, unscrubbed stack temporaries, double-scrubbing, or manual drop-only cleanup**: Moving or dropping confined buffers, returning `Option<SectorEntry>` by value from confined eviction, leaving unzeroed stack temporaries during confined rebalance, or dropping `TokenEvent` values without unconditional RAII scrubbing leaves secrets in spare heap or stack memory. Direct `impl Drop` full-capacity scrubbing, by-reference confined APIs with `black_box` + `SeqCst` compiler fences (`ConfinedSectorTree`, `ConfinedFoldLog`, `ConfinedRetainedNode`, `ConfinedRetainedStore`, `ConfinedRetainedZone`), and `EA-04` wrappers eliminate manual cleanup paths.
- **Reusing RAM-only `OverlayPool` (`INV-23`) for cold retained archives or coupling `PublicMediationIr` to `feature = "llama"`**: Repurposing bounded `local_only` `OverlayPool` for multi-thousand-turn persistent archives would collapse transient RAM isolation, while gating `PublicMediationIr` behind `feature = "llama"` or appending fragments by lane kind alone caused `k + 1` duplication when persistent and turn fragments coexisted. Persistent archives now live in domain-agnostic `4^d` folded retained stores (`PublicRetainedStore` over `.lmnkb` `0x0500`/`0x0501` + `0x0405` replay refs; `ConfinedRetainedStore` over orthogonal `LMSN` AEAD with 3-way `LMSL <-> LMSR <-> LMSN` transplant rejection and 3-depth `Release`), and WASM-clean `PublicMediationIr` resolves admitted fragments 1:1 by `content_digest64` while keeping bounded retained context slots strictly in `DynamicTail`.
- **Raw `[u8; N]` stack copies or callback byte-slice escapes**: Copying confined payloads into fixed stack arrays or passing `&[u8]` out of closures bypasses zeroizing wrapper invariants. `EA-04` forbids raw byte-array escapes and confines secret slices inside zeroizing types.
- **Failing `ColdTelemetrySink` after board state commit**: Writing NDJSON telemetry after mutating `ShadowCompositeBoard` breaks `INV-11` atomicity when bounded sinks hit capacity. Sinks pre-check capacity (`check_capacity`) before committing board state so overflow fails closed with zero mutation.
- **Vacuous dynamic conformance targets**: Running confined probes on disconnected runtimes, passing `None` confined ops, or omitting `commit_runtime: true` produced green passes without exercising non-interference or `0x0403` replay. Every dynamic conformance suite now enforces strictly positive `VerifyHitCounts`, broken-target positive controls, `Lv.0` reference checks, and `ddmin` 1-minimality.
- **Binding topology CRC32 or host paths into Slot Seal AAD, JSON `.lmnkp` manifests, or cached OS metadata**: Coupling outer AEAD AAD to mutable paths or topology CRCs breaks cross-machine moves (`LMSL` binds Pathless `space_binding_blake3` in AAD and verifies `topology_crc32` inside encrypted `SpaceStateMeta` v1); `.lmnkp` uses a direct 64 B-aligned Store-ZIP with binary `integrity.lmnkhash` / `signature.lmnksig` frames and a `Copy` error enum; `path_guard` walks uncached top-down and `SddlTempDirGuard` uses 128-bit unpredictable names with zero `std::time` references.

### 4.3 LLM Wire, Gateway & Input Hygiene

- **Rigid `llama-server` wire assumptions**: Live servers emit `null` `timings`/`logprob`/`prob` fields, `post_sampling_probs` (`top_probs`), mid-stream `id_slot: -1`, and multi-byte UTF-8 split across 64 B chunks. Wire parsers handle `null` fields, normalize `-0.0`, resolve or fail-closed taint unresolved `id_slot: -1`, and splice UTF-8 chunks across boundaries cleanly.
- **Naive `GuidedPrefill` concatenation**: Concatenating untrusted user text directly with a prefill allows decoy control-token boundary spoofing. `GuidedPrefill` stays sealed to internal origins (`compile_fail` witnesses) and rejects control-token stitches across the prompt/prefill boundary.
- **Single-pass `Deny` excision & CRLF/LF normalization asymmetry**: A single substring pass misses nested or overlapping ASCII and CJK `Deny` reconstructions, and retaining raw `\r\n` in `PublicText` diverges from LF-normalized fragment digests. Projection runs bounded fixed-point excision over ASCII and Japanese script boundaries, and `ShadowLaneFragment::parse_public` normalizes CRLF/CR to LF upfront.
- **Pre-decode `\uXXXX` validation & quadratic `O(N * M)` JSON rescanning**: Checking raw escape bytes before decoding misses decoded control or BiDi characters, while repeated UTF-8 scans degrade latency quadratically. The stream parser decodes `\uXXXX` and surrogate pairs in single-pass `O(N)` and enforces NUL/control/BiDi checks strictly after decoding.
- **Unbounded SSE streams holding gateway worker slots**: A single slow client on an unbounded stream exhausts finite loopback worker slots. `LoopbackGatewayPort` acquires a pre-spawn RAII concurrency permit (returning `503` without spawning a thread when saturated) and serves finite snapshot SSE streams ending with `event: snapshot_end`.

---

## 5. Reproducible Cross-OS & Toolchain Traps

- **Ubuntu `rust-coreutils` leaf symlinks**: On newer Ubuntu images, `/usr/bin/true` can be a leaf symlink. Production `validate_executable_path` keeps leaf-symlink rejection strict; Unix launcher tests resolve a verified non-symlink OS binary and run a dedicated leaf-symlink negative control.
- **Unix `umask 0000` owner-only ACL verification**: Default test processes rarely expose permissive-umask regressions. `env_resilience_e2e` executes an isolated Unix child under `sh -c 'umask 0000 && exec "$@"'` to prove secret and telemetry files still enforce `0o600` owner-only permissions.
- **Elevated Windows Server (`runneradmin`) ACL & NTFS quirks**: Elevated accounts retain inherited/explicit `BA`/`SY`/`CO`/`CG` ACEs and emit trailing `S:` SACLs in `icacls /save` (UTF-16LE without BOM). `platform/process/src/acl.rs` strips non-owner SIDs in two passes, parses SDDL locale-independently, tolerates trailing `S:` after strict `D:P(A;;FA;;;<owner>)`, and `platform/fs/src/fs_io.rs` retries bounded `ERROR_SHARING_VIOLATION`/`ERROR_LOCK_VIOLATION` on post-`icacls` `share_mode(0)` opens.
- **Windows `MetadataExt` hardlink aliasing & `FILE_APPEND_DATA` `set_len` no-op**: Zero-`unsafe` hardlink detection (`same_existing_file_identity`) pairs `MetadataExt` identity fields with a symmetric fail-closed `share_mode(0)` exclusivity probe on contended matches. `OwnerOnlyAppendFile` opens with `write(true) + share_mode(1) + SeekFrom::End(0)` instead of bare `FILE_APPEND_DATA`, avoiding silent `set_len` no-ops while excluding concurrent writers and deletes.
- **Windows Winsock unread-body `TCP RST`**: Closing a Windows TCP socket while unread request-body bytes remain in the receive buffer emits `TCP RST`, truncating pre-body rejection responses (`401`/`403`/`413`/`503`) for small-buffer clients. `platform/net` enforces `flush -> Shutdown::Write -> bounded receive drain` before close and uses `request_drain_shutdown` on finite server lifecycles.
- **Cross-OS case folding & Unicode normalization**: macOS APFS and Windows NTFS fold ASCII case (and macOS NFD/NFC) while Linux ext4 is byte-exact. `PathCollisionIndex` and `path_guard` enforce uniform cross-OS collision rejection while preserving valid non-ASCII host root paths.
- **GitHub Actions `defaults.run.shell: bash` Windows `link.exe` shadowing**: When a workflow sets `defaults.run.shell: bash`, any `cargo` step reachable on `windows-latest` invokes Git Bash `/usr/bin/link.exe` instead of MSVC `link.exe` unless the step declares `shell: pwsh` (or `cmd`) or excludes Windows across every `||` disjunct. `xtask` `workflow_audit` enforces this statically along with duplicate-step, schedule-scope, and `permissions:` hygiene.
- **Rust `1.100.0` `MaybeUninit` & `EA-03` constraints**: `MaybeUninit::write_filled` is unstable on MSRV `1.100.0` and `assume_init` is banned in `liminika-ffi`. Initialize caller-owned buffers via `write_copy_of_slice`, `.fill(MaybeUninit::new(0))`, and safe `encode_container_into_uninit`.
- **Windows MSVC CMake PDB locking (`C1902`)**: Run native C11/C++20 CTest inside `vcvars64.bat` with `-G "NMake Makefiles"`, `-DCMAKE_POLICY_DEFAULT_CMP0141=NEW`, and `-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded`.
- **Isolated `fuzz/` lockfile hygiene**: Never commit or leave `fuzz/Cargo.lock` in the tree (`ALLOWED_REPO_LOCKFILES` enforces strictly root `Cargo.lock` and `archive/eval/candle_eval/Cargo.lock`).

---

## 6. 13-Perspective Self-Review Rubric & "Fortress Core, Open Ecosystem" Ethos

### 6.1 13-Perspective Review Rubric & 3-Tier Arbitration

Significant design and code changes are evaluated across 13 perspectives under a strict 3-tier arbitration hierarchy:

1. **Tier 1 -- Non-Negotiable (zero compromise for convenience or speed)**:
   - **(1) Security**: non-forgeable clearances/permits/`RuntimeId`, ACL/symlink/TOCTOU safety, constant-time checks, `INV-11` error atomicity, `EA-01..EA-05` closure.
   - **(2) Privacy**: two-zone `Public`/`Confined` separation, `INV-09` Zero-Touch 0-bit NI, `EA-04` full-capacity `Drop`/stack scrubbing, zero host-path or metadata leaks.
   - **(9) Environment-Independence & Portability**: 4 axes -- target/arch (`#![no_std]`, `wasm32`, 32/64-bit `alignof(u64)`), host context (zero locale/TZ/umask/privilege/non-ASCII-root assumptions), concurrency/load determinism, and hardware-profile independence; all environment-dependent logic confined strictly to `platform/{fs,crypto,net,process}`.
   - **(12) License & IP Cleanliness (one-way lock)**: code `MIT OR Apache-2.0`, docs `CC BY 4.0`, zero copyleft, zero vendored proprietary data, `cargo deny`, `--check-copyleft`, 2-line path + SPDX headers.
2. **Tier 2 -- Long-Term Freeze Priority**:
   - **(4) Future-Proofing**: 4-axis version separation, `align(8)`/`reserved_tail` Prefix-Compat, PQ self-framing, `#[non_exhaustive]` errors.
   - **(10) Generality**: 100% domain-neutral `substrate/`, concrete Micro/Meso/Macro separation.
   - **(11) Axiom Alignment**: derive behavior naturally from `Unclassified x Lacuna`, `PathBound -> Pathless`, Width-4, and Tree-Borrows monotonicity -- adopted only when it subtracts complexity (never gratuitous abstraction).
3. **Tier 3 -- Reconciliation via Subtraction**:
   - **(3) Long-Term Ops** (long-horizon full key-recovery lifecycle, crash consistency, weekly CI `cargo deny`), **(5) Maintainability** (kill/collapse before split, single SSOT, `<= 2,000` total lines/file), **(6) Usability / DX** (fail-closed defaults, `Send + Sync`, actionable error enums), **(7) Extensibility** (`liminika-kit --no-default-features`, `liminika-llm --no-default-features`, open fork bands), **(8) Optimization** (`0 alloc` hot paths, lean stack, `0 B` per-space device memory growth), and **(13) Spec & Toolchain Currency** (3-tier toolchain hygiene across latest `stable`, pinned MSRV `1.100.0`, and pinned Miri via `cargo xtask --check-toolchains` plus weekly `schedule:` CI, keeping specifications synchronized with verified code).

### 6.2 "Fortress Core, Open Ecosystem" Community Ethos

LiminiKa pairs a tightly verified core with a low-pressure, fork-first community model (see [`CONTRIBUTING.md`](../../CONTRIBUTING.md)):

- **License & IP cleanliness is the sole mandatory gate**: Keeping the repository permanently open under the currently active `MIT OR Apache-2.0` (code) and `CC BY 4.0` (docs) licenses via `license-ip-gate` is the only non-negotiable requirement on contributions. *(Planned for `v1.0.0`, not yet in effect and non-binding: adding `CC0-1.0` as an optional choice alongside the existing permissive licenses — code `CC0-1.0 OR MIT OR Apache-2.0`, docs `CC0-1.0 OR CC-BY-4.0`, with no trademark restrictions.)*
- **Tests and `xtask` are a safety net, not a gatekeeping wall**: Static envelopes, DST harnesses, and auto-generated maps exist so humans and AI-assisted contributors can experiment boldly and catch subtle confinement or portability regressions early.
- **Draft and experimental PRs are welcome; upstream merges stay maintainer discretion**: Red or work-in-progress exploratory PRs and Discussions threads are always welcome for learning and feedback. Because upstream keeps a narrow personal scope, forking remains the fastest path for independent extensions.
