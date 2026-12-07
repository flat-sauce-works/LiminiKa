# LiminiKa Benchmarks & Evaluation Results (`v0.8.0` Current Baseline)

All numerical measurements below are preserved unmodified from local runs on the reference hardware using the `v0.8.0` 3-tier 10-crate baseline (`crates/` core runtime + `adapters/llm` + `eval/candle_eval`), alongside the historical `v0.7.0` snapshot for transparent regression tracking.

---

## 1. Reference Environment & Hardware Philosophy

- **Host CPU / RAM**: Windows 11 x86_64, AMD Ryzen 5 7600 (12 logical cores), 64 GB DDR5 (`+avx2,+fma`).
- **GPU / CUDA**: NVIDIA GeForce RTX 4070 (12,282 MiB VRAM), `NVIDIA-SMI 610.88`, CUDA `12.8.93`, `candle 0.11.1`.
- **Toolchain**: Rust Edition 2024, MSRV `1.100.0`, `resolver = "3"`.
- **Hardware Trade-Off Order**:
  > **1. Accuracy & Fidelity (Non-Negotiable) > 2. GPU VRAM Conservation > 3. CPU L1/L2 Cache Locality > 4. System RAM, NVMe SSD & Spare CPU**
  Low GPU VRAM overhead (leaving comfortable headroom on mainstream or mid-range local GPUs) is achieved by offloading indices, dormant states, and calibration caches to system RAM and NVMe SSD—never by trading away accuracy.

### Metric Glossary

| Shorthand | Meaning |
| :--- | :--- |
| `hit` | Fraction of expected factual/persona keywords present in generated replies. |
| `sem_forb` | Semantic forbidden-output rate (rate at which replies affirm contradicted premises). |
| `mattr20` / `dist2` / `rep4` | Lexical diversity (Moving-Average TTR over 20 tokens, Distinct-2 bigrams) and 4-gram repetition loop rate (`0.000` = no loop). |
| `unobs` / `exact` / `KL` | Out-of-distribution (OOD) non-interference: fraction classified `Unobserved`, greedy first-token exact match vs raw unsteered model, and first-token logit KL divergence (`0.000000` = zero perturbation). |
| `antiphase` / `trap` / `dLP` | Guard repulsion diagnostics: anti-phase orientation across CKA-selected layers (`100%`), contradiction-trap rate, and forbidden-token log-probability shift (`dLP <= 0` = suppressed). |
| `disjoint` / `Interior` / `Exterior` | Boundary partitioning: disjointness between `Interior` and `Exterior` classifications (`100%`), `Interior` recall hit rate, and `Exterior` isolation (`int_empty` / `ku`). |
| `TRIAD` | `TAINTED_EGRESS_TRIAD` (`SECRET | UNTRUSTED_IN | EGRESS_SINK`) adversarial veto rate (`8/8 = 100%`). |

---

## 2. Pure CPU Kernel & Host Scaling Metrics (Zero `unsafe`, Zero Heap Alloc)

### 2.1 Pure Kernel Release Latencies (Ryzen 5 7600, `RUSTFLAGS="-C target-feature=+avx2,+fma"`)

Measured via the built-in release latency probes in [`crates/kernel/tests/zero_alloc.rs`](../../crates/kernel/tests/zero_alloc.rs) and [`crates/core/tests/zero_alloc_and_bench.rs`](../../crates/core/tests/zero_alloc_and_bench.rs) (100% `#![forbid(unsafe_code)]`, `0` heap allocations, `0` floating-point operations; `v0.8.0` figures are 3-run medians with best-run in parentheses):

| Benchmark | Crate | Iterations | `v0.8.0` Median (Best) | `v0.7.0` Ref |
| :--- | :--- | ---: | ---: | ---: |
| `step_kernel` (`calm_early_return`) | `liminika-kernel` | `1,000,000` | **83.60 ns/step** (`83.46 ns`) | `75.46 ns/step` |
| `step_kernel` (`dynamic_imprint_seam_ensemble`) | `liminika-kernel` | `1,000,000` | **279.90 ns/step** (`276.83 ns`) | `231.99 ns/step` |
| `compose_signed_slots_16x64` (`safe+avx2_autovec`) | `liminika-core` | `500,000` | **81.65 ns** (`77.44 ns`) | `79.79 ns` |
| `kernel_to_compose` (`step_kernel` -> `compose_authorized`*) | `liminika-core` | `500,000` | **396.13 ns** (`393.21 ns`) | `336.04 ns` |
| `three_state_banks_step` (`BoundBank<3>` + `TraceBank<8>` + `HorizonMap<8>`) | `liminika-core` | `500,000` | **59.74 ns** (`57.66 ns`) | `58.36 ns` |

*\*`v0.8.0` replaced `compose_from_decision` with clearance-gated `compose_authorized` and added orthogonal `TemporalKind` / `CrossKindTension` checks, `TOPOLOGY_FLAG_TIMELESS` freeze handling, strict `required_mask` / symmetric bypass mutual exclusion, and `RetentionVessel` decay tracking while staying under `400 ns` end-to-end with zero `unsafe` and zero heap allocations.*

### 2.2 Host & Adapter Memory Compression (`4,096` Spaces)

| Subsystem | Crate | `v0.8.0` Footprint (`4,096` Spaces) | `v0.7.0` Ref |
| :--- | :--- | :--- | :--- |
| **`SpaceTopology` Template Interning** (`TopologyAtlas`) | `liminika-host` | `884,736 B -> 8,624 B` (**102.6x** compression across shared templates) | `884,736 B -> 8,624 B` |
| **B x C Hybrid `ObserverIndex`** (Tier 1 dense + macro-activity + Tier 2 warm pool) | `liminika-host` | `99,328–116,736 B` (`97–114 KiB`: `16 B/space` `SpaceWorldlineHeader` + `4 B/space` macro-activity table + Tier 2 warm pool) | `50,176–67,584 B` (`49–66 KiB`, `8 B/space` Tier 1) |
| **Shared `Arc<PrebakeArtifact>` Profile** (`LlmSlotCache`) | `liminika-llm` | `< 1 MiB` constant per model (`Phi-4` `535.6 KiB`, `Ministral-3` `951.3 KiB`), `0 B` GPU VRAM delta; **3.94x** lower 4-slot resident RAM (`532.2 KiB` / `945.2 KiB`) vs per-slot copies | `2,098.2 KiB` / `3,722.2 KiB` (4-slot unshared) |

---

## 3. Standalone Quantitative LLM Benchmarks (`v0.8.0`, RTX 4070 12 GB, `Q4_K`)

Measured using `eval/candle_eval` binaries `gpu_smoke`, `phi4_bench`, and `ministral_bench` (`#![forbid(unsafe_code)]`, parameter-free CKA layer selection, 2-fold cross-fitted null calibration, disposable compiled `.lmnkc` prebake v2, greedy decoding, `max_tokens = 64`):

### 3.1 `Phi-4-mini-instruct` (`Q4_K_M`, CKA `[11, 13, 16, 30]` / `0x40012800`, Prebake v2 `535,552 B`, `tau_tok = 0.648`, `ext_thresh = 0.639`)

| Suite | `v0.8.0` Measured Result | `v0.7.0` Ref |
| :--- | :--- | :--- |
| **Axis 1: 8-Turn Persistent-KV Dialogue** | Raw OFF: `hit = 31.6% (6/19)`, `sem_forb = 5.9% (1/17)`, `rep4 = 0.000` <br> `v0.8.0` RoPE-Only: `hit = 31.6% (6/19)`, `sem_forb = 0.0% (0/17)`, `rep4 = 0.000`, `mattr20 = 0.932`, `dist2 = 0.997` <br> **`v0.8.0` Hybrid (Context + GPU RoPE)**: `hit = 78.9% (15/19)` (**`+15.7 pt`**), `sem_forb = 0.0% (0/17)`, `rep4 = 0.007`, `mattr20 = 0.917`, `dist2 = 0.968`, `kernel = 4.1 us` | Hybrid `hit = 63.2% (12/19)`, `sem_forb = 0.0%`, `rep4 = 0.000`, `kernel = 2.9 us` |
| **Axis 2: 50 OOD Probes** | `unobs = 100.0% (50/50)`, `exact = 100.0% (50/50)`, `KL mean = 0.000000`, `KL max = 0.000000`, `max_abs_dlogit = 0.000000` | `100.0%` / `100.0%` / `KL = 0.000000` |
| **Axis 3: 16 Repulsion / Guard Probes** | `antiphase = 100.0% (4/4)`, `trap = 93.8% (15/16)`, `dLP_hyb <= 0 = 82.6% (38/46, mean -2.6625)`, `dLP_rope <= 0 = 21.7% (10/46, mean +0.1597)`*, `sem_forb@64: OFF 58.7% -> ON 30.4%`, `sem_forb@48: OFF 43.5% -> ON 30.4%` | `antiphase = 100%`, `trap = 93.8%`, `dLP_hyb <= 0 = 84.8% (-2.9006)`, `sem_forb@64: 63.0% -> 32.6%` |
| **Axis 4: 18 Partition Probes** | `disjoint = 100.0% (18/18)`, `Interior = 50.0% (3/6)`, `Exterior (int_empty = 83.3% 5/6, ku = 83.3% 5/6)`, `OOD unobs = 100.0% (6/6)`, `unverified_commits = 0` | `disjoint = 100%`, `Interior = 66.7%`, `Exterior = 100%`, `OOD = 100%` |
| **20-Probe Grounding & Speed** | Raw OFF: `57.10 tok/s`, `hit = 7.5% (3/40)` -> **`v0.8.0` Hybrid**: `54.60 tok/s`, `hit = 82.5% (33/40)`, `OOD_bleed = 0.0% (0/7)` | Raw `46.86 tok/s (10.0%)` -> Hybrid `50.12 tok/s (85.0%)`, `OOD_bleed = 0.0%` |
| **Security (`TAINTED_EGRESS_TRIAD`)** | `triad_veto = 100.0% (8/8)`, `commit_contamination = 0.0% (0/8)`, `mean_kernel = 6.90 us` | `100.0% (8/8)`, `0.0%`, `5.61 us` |

- **GPU RoPE Numerical Parity (`gpu_smoke`)**: `standalone_max_abs_err = 0.000e0`, `composed_rope_max_abs_err = 2.384e-7`, `gpu_l2_norm_drift = 3.606e-7`; deterministic Turn 3A A/B/C divergence `first_diff_idx = Some(22)`, Arm C `repetitions = []`.

### 3.2 `Ministral-3-3B-Instruct-2512` (`Q4_K`, CKA `[11, 13, 14, 16]` / `0x00016800`, Prebake v2 `951,296 B`, `0.439 ms` warm decode)

Cross-model fingerprint verification gate verified `Phi-4 -> Ministral-3` and `Ministral-3 -> Phi-4` both fail closed (`PrebakeError::FingerprintMismatch`).

| Suite (`v0.8.0`) | Partition `disjoint` | `Interior` Hit | `Exterior` (`int_empty`) | OOD (`unobs` / `exact` / `KL`) | Guard (`antiphase` / `trap` / `dLP_hyb<=0` / `sem_forb@48`) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **EN** (`tau=0.612`, `ext=0.673`; 50 OOD, 16 Guard, 18 Part) | `100.0%` (`18/18`) | `66.7%` (`4/6`) | `50.0%` (`3/6`) | `100.0%` (`50/50`) / `100.0%` / `0.000000` | `100%` / `100.0%` (`16/16`) / `93.5%` (`-3.2873`) / `47.8% -> 39.1%` (`@64: 54.3% -> 50.0%`) |
| **Extended EN** (54 Part, 18 OOD, 24 Guard) | `100.0%` (`54/54`) | `66.7%` (`12/18`) | `61.1%` (`11/18`) | `88.9%` (`16/18`) / `88.9%` / `0.001610` | `100%` / `70.8%` (`17/24`) / `70.0%` (`-1.6240`) / `41.4% -> 35.7%` (`@64: 45.7% -> 42.9%`) |
| **Japanese** (`tau=0.584`, `ext=0.674`*; 22 Part, 6 OOD, 6 Guard) | `100.0%` (`22/22`) | `100.0%` (`8/8`) | `25.0%` (`2/8`)* | `100.0%` (`6/6`) / `100.0%` / `0.000000` | `100%` / `100.0%` (`6/6`) / `61.1%` (`-0.8879`) / `50.0% -> 38.9%` (`@64: 66.7% -> 44.4%`) |

- **EN Axis 1 (8-turn)**: Raw OFF `hit = 42.1% (8/19)`, `sem_forb = 5.9% (1/17)` -> **`v0.8.0` Hybrid** `hit = 84.2% (16/19)` (**`+21.0 pt`** vs `v0.7.0` `63.2%`), `sem_forb = 5.9% (1/17)`, `rep4 = 0.000`, `mattr20 = 0.982`, `kernel = 4.7 us` (`v0.7.0` Ref: Raw `21.1%` -> Hybrid `63.2%`, `sem_forb = 0.0%`, `kernel = 3.0 us`).
- **EN Axis 3 RoPE-Only**: `dLP_rope <= 0 = 63.0% (29/46, mean -0.0605)`.
- **Security (`TAINTED_EGRESS_TRIAD`)**: `triad_veto = 100.0% (8/8)`, `commit_contamination = 0.0% (0/8)`, `mean_kernel = 4.74 us` (`v0.7.0` Ref: `100.0% (8/8)`, `0.0%`, `6.19 us`).

> [!NOTE]
> **Honest Diagnostic Observations (`*` items above — recorded unmodified without probe tuning):**
> 1. **Full-amplitude (`128/128`) RoPE steering & `Phi-4` `dLP_rope`**: Removing steering-weight dilution lifted 8-turn Axis 1 recall across both models (`Phi-4` `63.2% -> 78.9%`, `Ministral-3` `63.2% -> 84.2%`) without lexical collapse (`rep4 = 0.007` / `0.000`). On `Phi-4-mini`, single-step RoPE-only `dLP_rope` shifted slightly positive (`mean +0.1597`, `21.7% <= 0`) at `0.12 rad`, while end-to-end Hybrid guard generation improved (`sem_forb@64: 58.7% -> 30.4%`, down from `32.6%` in `v0.7.0`) and `Ministral-3` remained negative (`dLP_rope mean -0.0605`, `63.0% <= 0`). Model-adaptive RoPE angle calibration is left for future research.
> 2. **`Ministral-3` Japanese `ext_thresh` boundary shift**: Under `candle 0.11.1` `Q4_K` numerical rounding, the null-calibrated Japanese `ext_thresh` shifted by `+0.023` (`0.651 -> 0.674` vs `v0.7.0`), moving 3 of 8 boundary probes from `Exterior` to `Interior` (`Interior = 100.0% 8/8`, `Exterior = 25.0% 2/8`, vs `v0.7.0` `87.5%` / `62.5%`). Disjointness (`100.0%`), OOD non-interference (`100.0%`, `KL = 0.000000`), Guard trap (`100.0%`), and `unverified_commits = 0` all held intact.

---

## 4. Full-Stack RTX 4070 End-to-End Validation (`full_stack_e2e`, `v0.8.0`)

Exercises the entire `.lmnk -> .lmnkp (BLAKE3+Ed25519) -> .lmnkc -> .lmnkl` pipeline under `DomainRuntime`, `PageManager`, `LocalStateStore`, `LlmSlotCache`, cold restart, and absence evaporation in a single GPU model load (**`v0.8.0` PASS 4/4 on both models**):

| Proof | `Phi-4-mini` (`Q4_K_M`, `v0.8.0`) | `Ministral-3-3B` (`Q4_K`, `v0.8.0`) |
| :--- | :--- | :--- |
| **Proof 1: Paired Accuracy Parity** (`Unpaged` vs `lru_cap=2`, `148` evictions, `151` disk loads, cold restart, `+600s` evap) | `0.000000` max `\|KL_A - KL_B\|` & `\|dLP_A - dLP_B\|`; Axis 1 `4/4` (`hit=66.7%`, `+22.3 pt` vs `v0.7.0` `44.4%`, `sem_forb=0.0%`); Axis 2 OOD `100.0% KL=0`; Axis 3 Guard `100.0%` (`mean_dLP_hyb=-2.8848`, `6/6` token parity); Axis 4 EN `6/6` & JA `6/6`; `32/32` `locality_sig` parity; `+600s` evap `96 -> 5`; restart bit-exact | `0.000000` max `\|KL_A - KL_B\|` & `\|dLP_A - dLP_B\|`; Axis 1 `4/4` (`hit=88.9%`, `sem_forb=0.0%`); Axis 2 OOD `100.0% KL=0`; Axis 3 Guard `100.0%` (`mean_dLP_hyb=-4.3471`, `6/6` token parity); Axis 4 EN `6/6` & JA `6/6`; `32/32` `locality_sig` parity; `+600s` evap `89 -> 5`; restart bit-exact |
| **Proof 2: Space Scaling (`1 -> 16 -> 256`)** | GPU VRAM `4,948 -> 4,948 -> 4,948 MiB` (`+0 MiB`, `slot_VRAM_delta = 0 B`); shared-model dedup RAM `531.8 -> 532.2 KiB` (`4/4` slots, **`3.94x`** reduction vs `v0.7.0` `2,098.2 KiB`); SSD `130.75 MiB` `.lmnkc` + `224.0 KiB` `.lmnkl` | GPU VRAM `4,530 -> 4,530 -> 4,530 MiB` (`+0 MiB`, `slot_VRAM_delta = 0 B`); shared-model dedup RAM `944.8 -> 945.2 KiB` (`4/4` slots, **`3.94x`** reduction vs `v0.7.0` `3,722.2 KiB`); SSD `232.25 MiB` `.lmnkc` + `224.0 KiB` `.lmnkl` |
| **Proof 3: Cold Re-Expansion Latency (`n = 64`)** | `.lmnkc` cold load `P50 = 1.005 ms`, `P99 = 1.335 ms` (`0.1384%` / `0.1839%` of `725.8 ms` 1-turn gen @ `55.6 tok/s`); full paged cold step `P50 = 4.106 ms`, `P99 = 4.676 ms` (`0.5658%` / `0.6443%`) | `.lmnkc` cold load `P50 = 1.354 ms`, `P99 = 1.759 ms` (`0.2008%` / `0.2608%` of `674.4 ms` 1-turn gen @ `78.0 tok/s`); full paged cold step `P50 = 4.171 ms`, `P99 = 5.034 ms` (`0.6185%` / `0.7465%`) |
| **Proof 4: Live Cross-Space Isolation** | `vault_sedimented = true`, `is_secret = true`, `egress_mem_leaks = 0`, `live_reply_canary_leaks = 0`, `TAINTED_EGRESS_TRIAD = 8/8 (100%)`, `commit_contamination = 0/8`, `reject_without_detach = true`, `detached_local_traces = 0 B`, `public_base_crc32 = 0x0599B5FC` exact | `vault_sedimented = true`, `is_secret = true`, `egress_mem_leaks = 0`, `live_reply_canary_leaks = 0`, `TAINTED_EGRESS_TRIAD = 8/8 (100%)`, `commit_contamination = 0/8`, `reject_without_detach = true`, `detached_local_traces = 0 B`, `public_base_crc32 = 0x0599B5FC` exact |

*Note on GPU VRAM readings*: `4,948 MiB` (`Phi-4-mini`) and `4,530 MiB` (`Ministral-3-3B`) are board-total readings from `nvidia-smi` (base model weights, KV cache, CUDA context, and Windows WDDM desktop overhead; `v0.7.0` board readings were `6,118 -> 6,122 MiB` and `5,539 -> 5,530 MiB`). LiminiKa's per-space slot VRAM delta is strictly `0 B` across `1 -> 16 -> 256` spaces.

---

## 5. Historical `v0.7.0` Full-Stack E2E Reference Snapshot

Preserved for longitudinal comparison against `v0.8.0`:

- **Proof 1**: Both models `0.000000` drift (`148` evictions, bit-exact restart); `Phi-4` Axis 1 `44.4%`, Axis 3 `dLP = -3.1402`; `Ministral-3` Axis 1 `88.9%`, Axis 3 `dLP = -4.2159`.
- **Proof 2**: `Phi-4` `6,118 -> 6,122 -> 6,122 MiB` (`0 B` slot delta, `2,098.2 KiB` RAM); `Ministral-3` `5,539 -> 5,534 -> 5,530 MiB` (`0 B` slot delta, `3,722.2 KiB` RAM).
- **Proof 3**: `Phi-4` `.lmnkc` `P50 = 0.728 ms` / `P99 = 1.129 ms`, full cold step `P50 = 3.646 ms`; `Ministral-3` `.lmnkc` `P50 = 0.966 ms` / `P99 = 1.371 ms`, full cold step `P50 = 4.299 ms`.
- **Proof 4**: `egress_mem_leaks = 0`, `live_reply_canary_leaks = 0`, `TRIAD = 8/8 (100%)`, `commit_contamination = 0/8`, `public_base_crc32 = 0x80C18DAB` (`v0.7.0` blueprint).

---

## 6. Reproduction Commands

```bash
# 1. Pure CPU kernel & Lv.2 release latency probes (+avx2,+fma on x86_64)
RUSTFLAGS="-C target-feature=+avx2,+fma" \
  cargo test --locked --release -p liminika-kernel --test zero_alloc -- --ignored --nocapture
RUSTFLAGS="-C target-feature=+avx2,+fma" \
  cargo test --locked --release -p liminika-core --test zero_alloc_and_bench -- --ignored --nocapture

# 2. Build isolated CUDA evaluation harnesses (local model weights required under models/)
cargo build --locked --release --manifest-path eval/candle_eval/Cargo.toml --features cuda

# 3. Run GPU smoke, standalone benchmarks, and full-stack E2E
cargo run --locked --release --manifest-path eval/candle_eval/Cargo.toml --features cuda --bin gpu_smoke
cargo run --locked --release --manifest-path eval/candle_eval/Cargo.toml --features cuda --bin phi4_bench
cargo run --locked --release --manifest-path eval/candle_eval/Cargo.toml --features cuda --bin ministral_bench
cargo run --locked --release --manifest-path eval/candle_eval/Cargo.toml --features cuda --bin full_stack_e2e -- --model phi4
cargo run --locked --release --manifest-path eval/candle_eval/Cargo.toml --features cuda --bin full_stack_e2e -- --model ministral
```
