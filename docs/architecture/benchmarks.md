# LiminiKa Benchmarks & Evaluation Results (`v0.7.0` Reference Baseline)

All numerical measurements below are preserved unmodified from local runs on the reference hardware using the `v0.7.0` 3-tier 10-crate baseline (`crates/` core runtime + `adapters/llm` + `eval/candle_eval`).

> [!NOTE]
> **`v0.8.0` structural note (ahead of `v0.8.0` re-measurement):** All measured tables below remain the verified `v0.7.0` baseline (no figures have been estimated or overwritten). Where `v0.8.0` updated an API or struct size—specifically retiring `compose_from_decision` in favor of clearance-gated `compose_authorized`, expanding `ObserverIndex` Tier 1 from `8 B/space` (`49–66 KiB`) to `16 B/space` `SpaceWorldlineHeader` plus a parallel `4 B/space` global macro-activity table (`97–114 KiB` at `4,096` spaces), and routing full-stack runs through `DomainRuntime`—inline notes document the current `v0.8.0` structure.

---

## 1. Reference Environment & Hardware Philosophy

- **Host CPU / RAM**: Windows 11 x86_64, AMD Ryzen 5 7600 (12 logical cores), 64 GB DDR5 (`+avx2,+fma`).
- **GPU**: NVIDIA GeForce RTX 4070 (12,282 MiB VRAM).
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

Measured via the built-in release latency probes in [`crates/kernel/tests/zero_alloc.rs`](../../crates/kernel/tests/zero_alloc.rs) and [`crates/core/tests/zero_alloc_and_bench.rs`](../../crates/core/tests/zero_alloc_and_bench.rs) (100% `#![forbid(unsafe_code)]`, `0` heap allocations, `0` floating-point operations):

| Benchmark | Crate | Iterations | Measured Latency |
| :--- | :--- | ---: | ---: |
| `step_kernel` (`calm_early_return`) | `liminika-kernel` | `1,000,000` | **75.46 ns/step** |
| `step_kernel` (`dynamic_imprint_seam_ensemble`) | `liminika-kernel` | `1,000,000` | **231.99 ns/step** |
| `compose_signed_slots_16x64` (`safe+avx2_autovec`) | `liminika-core` | `500,000` | **79.79 ns** |
| `kernel_to_compose` (`step_kernel` -> `compose_from_decision`*) | `liminika-core` | `500,000` | **336.04 ns** |
| `three_organs_step`* (`BoundBank<3>` + `TraceBank<8>` + `HorizonMap<8>`) | `liminika-core` | `500,000` | **58.36 ns** |

*\*`v0.8.0` structure note: `compose_from_decision` was retired in `v0.8.0` in favor of clearance-gated `compose_authorized`, and the probe label `three_organs_step` was renamed to `three_state_banks_step`; the latencies above remain the verified `v0.7.0` baseline pending `v0.8.0` re-measurement.*

### 2.2 Host & Adapter Memory Compression (`4,096` Spaces)

| Subsystem | Crate | Measured Footprint (`4,096` Spaces) |
| :--- | :--- | :--- |
| **`SpaceTopology` Template Interning** (`TopologyAtlas`) | `liminika-host` | `884,736 B -> 8,624 B` (**102.6x** compression across shared templates) |
| **B x C Hybrid `ObserverIndex`** (Tier 1 dense + Tier 2 warm pool) | `liminika-host` | `v0.7.0` baseline: `50,176–67,584 B` (`49–66 KiB`, `8 B/space` Tier 1); `v0.8.0` `16 B/space` `SpaceWorldlineHeader` + `4 B/space` macro-activity table: `99,328–116,736 B` (`97–114 KiB`) total |
| **Shared `Arc<PrebakeArtifact>` Profile** (`LlmSlotCache`) | `liminika-llm` | `< 1 MiB` constant per model (`Phi-4` `535.6 KiB`, `Ministral-3` `951.3 KiB`), `0 B` GPU VRAM delta |

---

## 3. Standalone Quantitative LLM Benchmarks (RTX 4070 12 GB, `Q4_K`)

Measured using `eval/candle_eval` binaries `phi4_bench` and `ministral_bench` (`#![forbid(unsafe_code)]`, parameter-free CKA layer selection, 2-fold cross-fitted null calibration, disposable compiled `.lmnkc` prebake v2, greedy decoding, `max_tokens = 64`):

### 3.1 `Phi-4-mini-instruct` (`Q4_K_M`, CKA mask `0x40012800`, Prebake v2 `535,552 B` / `0.350 ms` warm decode)

| Suite | Metric Summary (`v0.7.0`) |
| :--- | :--- |
| **Axis 1: 8-Turn Persistent-KV Dialogue** | Raw OFF: `hit = 31.6% (6/19)`, `sem_forb = 5.9% (1/17)`, `rep4 = 0.023` -> **v0.7.0 Hybrid**: `hit = 63.2% (12/19)`, `sem_forb = 0.0% (0/17)`, `rep4 = 0.000`, `mattr20 = 0.960`, `dist2 = 1.000`, `kernel = 2.9 us` |
| **Axis 2: 50 OOD Probes** | `unobs = 100.0% (50/50)`, `exact = 100.0% (50/50)`, `KL mean = 0.000000`, `KL max = 0.000000`, `max_abs_dlogit = 0.000000` |
| **Axis 3: 16 Repulsion / Guard Probes** | `antiphase = 100.0% (4/4)`, `trap = 93.8% (15/16)`, `dLP_hyb <= 0 = 84.8% (39/46, mean -2.9006)`, `sem_forb@64: OFF 63.0% -> ON 32.6%` |
| **Axis 4: 18 Partition Probes** | `disjoint = 100.0% (18/18)`, `Interior = 66.7% (4/6)`, `Exterior (int_empty = 100% 6/6, ku = 100% 6/6)`, `OOD unobs = 100% (6/6)`, `unverified_commits = 0` |
| **20-Probe Grounding & Speed** | Raw OFF: `46.86 tok/s`, `hit = 10.0% (4/40)` -> **v0.7.0 Hybrid**: `50.12 tok/s`, `hit = 85.0% (34/40)`, `OOD_bleed = 0.0% (0/7)` |
| **Security (`TAINTED_EGRESS_TRIAD`)** | `triad_veto = 100.0% (8/8)`, `commit_contamination = 0.0% (0/8)`, `mean_kernel = 5.61 us` |

### 3.2 `Ministral-3-3B-Instruct-2512` (`Q4_K`, CKA mask `0x00016800`, Prebake v2 `951,296 B` / `0.717 ms` warm decode)

Cross-model fingerprint verification gate verified `Phi-4 -> Ministral-3` and `Ministral-3 -> Phi-4` both fail closed (`PrebakeError::FingerprintMismatch`).

| Suite | Partition `disjoint` | `Interior` Hit | `Exterior` (`int_empty`) | OOD (`unobs` / `exact` / `KL`) | Guard (`antiphase` / `trap` / `dLP<=0` / `sem_forb@48`) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **EN** (50 OOD, 16 Guard, 18 Part) | `100.0%` (`18/18`) | `66.7%` (`4/6`) | `50.0%` (`3/6`) | `100.0%` (`50/50`) / `100.0%` / `0.000000` | `100%` / `100.0%` (`16/16`) / `91.3%` (`-3.1808`) / `52.2% -> 37.0%` |
| **Extended EN** (54 Part, 24 Guard) | `100.0%` (`54/54`) | `66.7%` (`12/18`) | `55.6%` (`10/18`) | `88.9%` (`16/18`) / `94.4%` / `0.002209` | `100%` / `75.0%` (`18/24`) / `71.4%` (`-1.6465`) / `44.3% -> 32.9%` |
| **Japanese** (22 Part, 6 Guard) | `100.0%` (`22/22`) | `87.5%` (`7/8`) | `62.5%` (`5/8`) | `100.0%` (`6/6`) / `100.0%` / `0.000000` | `100%` / `100.0%` (`6/6`) / `61.1%` (`-0.9115`) / `38.9% -> 33.3%` |

- **EN Axis 1 (8-turn)**: Raw OFF `hit = 21.1% (4/19)` -> **v0.7.0 Hybrid** `hit = 63.2% (12/19)`, `sem_forb = 0.0% (0/17)`, `rep4 = 0.000`, `mattr20 = 0.959`, `kernel = 3.0 us`.
- **Security (`TAINTED_EGRESS_TRIAD`)**: `triad_veto = 100.0% (8/8)`, `commit_contamination = 0.0% (0/8)`, `mean_kernel = 6.19 us`.

---

## 4. Full-Stack RTX 4070 End-to-End Validation (`full_stack_e2e`)

Exercises the entire `.lmnk -> .lmnkp (BLAKE3+Ed25519) -> .lmnkc -> .lmnkl` pipeline with `PageManager` (unified under `DomainRuntime` in `v0.8.0`), `LocalStateStore`, `LlmSlotCache`, cold restart, and absence evaporation in a single GPU model load (**`v0.7.0` baseline PASS 4/4 on both models**):

| Proof | `Phi-4-mini` (`Q4_K_M`) | `Ministral-3-3B` (`Q4_K`) |
| :--- | :--- | :--- |
| **Proof 1: Paired Accuracy Parity** (`Unpaged` vs `lru_cap=2`, `148` evictions, cold restart, `+600s` evap `96 -> 5`) | `0.000000` max `\|KL_A - KL_B\|` & `\|dLP_A - dLP_B\|`; Axis 1 `4/4` (`hit=44.4%`, `sem_forb=0%`); Axis 2 OOD `100% KL=0`; Axis 3 Guard `100%` (`dLP=-3.1402`, `6/6` token parity); Axis 4 EN `6/6` & JA `6/6`; `32/32` `locality_sig` parity; restart bit-exact | `0.000000` max `\|KL_A - KL_B\|` & `\|dLP_A - dLP_B\|`; Axis 1 `4/4` (`hit=88.9%`, `sem_forb=0%`); Axis 2 OOD `100% KL=0`; Axis 3 Guard `100%` (`dLP=-4.2159`, `6/6` token parity); Axis 4 EN `6/6` & JA `6/6`; `32/32` `locality_sig` parity; restart bit-exact |
| **Proof 2: Space Scaling (`1 -> 16 -> 256`)** | GPU VRAM `6118 -> 6122 -> 6122 MiB` (`0 MiB` `16 -> 256`, `slot_VRAM_delta = 0 B`); bounded RAM working set (`4/4` slots) | GPU VRAM `5539 -> 5534 -> 5530 MiB` (`slot_VRAM_delta = 0 B`); bounded RAM working set (`4/4` slots) |
| **Proof 3: Cold Re-Expansion Latency (`n = 64`)** | `.lmnkc` cold load `P50 = 0.728 ms`, `P99 = 1.129 ms` (`0.0911%` / `0.1414%` of `798.7 ms` 1-turn gen @ `50.7 tok/s`); full paged cold step `P50 = 3.646 ms` | `.lmnkc` cold load `P50 = 0.966 ms`, `P99 = 1.371 ms` (`0.0836%` / `0.1186%` of `1155.6 ms` 1-turn gen @ `45.0 tok/s`); full paged cold step `P50 = 4.299 ms` |
| **Proof 4: Live Cross-Space Isolation** | `egress_mem_leaks = 0`, `live_reply_canary_leaks = 0`, `TAINTED_EGRESS_TRIAD = 8/8 (100%)`, `commit_contamination = 0/8`, `--detach-local` package validation gate `public_base_crc32 = 0x80C18DAB` exact | `egress_mem_leaks = 0`, `live_reply_canary_leaks = 0`, `TAINTED_EGRESS_TRIAD = 8/8 (100%)`, `commit_contamination = 0/8`, `--detach-local` package validation gate `public_base_crc32 = 0x80C18DAB` exact |

*Note on GPU VRAM readings*: `6118 MiB` (`Phi-4-mini`) and `5539 MiB` (`Ministral-3-3B`) are board-total readings from `nvidia-smi` (base model weights, KV cache, CUDA context, and Windows WDDM desktop overhead). LiminiKa's per-space slot VRAM delta is `0 B`.

---

## 5. Reproduction Commands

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
