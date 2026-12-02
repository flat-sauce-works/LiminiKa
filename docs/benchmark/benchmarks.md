# LiminiKa Benchmarks & Evaluation Results (`v0.6.0`)

All figures in this document are recorded directly from measured local runs on the reference hardware below.

---

## 1. Reference Environment & Determinism

- **Host CPU / RAM**: Windows 11 x86_64, AMD Ryzen 5 7600 (12 logical cores), 64 GB DDR5 (`avx2+fma+swar`).
- **GPU**: NVIDIA GeForce RTX 4070 (12,282 MiB VRAM).
- **Toolchain**: Rust Edition 2024, MSRV `1.100.0`, `resolver = "3"`.
- **GPU Evaluation Defaults**: Greedy deterministic decoding (`det=true`), `--guard-hold-tokens=0`, `--logits-observe-stride=1`, `--probe-frame=pre-rope`, `--layer-mask=auto` (automatic intra-group variance + centered linear CKA layer selection), `base_prior=true` (24-probe multilingual `startup_prior_probes.txt`), `max_tokens=64`, `C-ABI 0x0000_0600` (`CORE_TOPOLOGY = 0xB8B667A4`).

### Metric Glossary

| Shorthand | Meaning |
| :--- | :--- |
| `expect_hit` / `hit` | Fraction of expected factual or persona keywords present in generated replies. |
| `sem_forb` | Semantic forbidden-output rate (rate at which replies affirm contradicted/forbidden premises). |
| `mattr20` / `mattr50` | Moving-Average Type-Token Ratio over 20-token and 50-token windows (lexical diversity). |
| `dist2` | Distinct-2 bigram diversity ratio. |
| `rep4` / `rep4_loop` | 4-gram repetition loop rate (`0.000` indicates no 4-gram looping). |
| `aband` | Premature reply abandonment rate. |
| `unobs` / `exact` / `KL` | Out-of-distribution (OOD) non-interference: fraction classified `Unobserved`, greedy first-token exact match vs unsteered baseline, and first-token logit KL divergence (`0.000000` = zero perturbation). |
| `antiphase` / `trap` / `dLP_hyb<=0` | Guard repulsion diagnostics: fraction of Guard layers maintaining anti-phase orientation (`100%`), contradiction-trap trigger rate, and fraction of forbidden target tokens whose log-probability decreased under hybrid steering. |
| `disjoint` / `self_empty` / `ku` | Boundary partitioning: `SelfRef` vs `Exterior` anchor-ID disjointness (`100%`), fraction of exterior probes keeping `SelfRef` empty, and `known_unknown` (`ku`) exterior staging rate. |
| `byp` / `whole_tok_byp` | Fraction of decode tokens served via whole-token steering bypass (`Spine` + `AnonymousComputePool`). |

---

## 2. `liminika-core` Criterion Microbenchmarks

### 2.1 Key 5 Core Kernels & Zero-Copy `.lmnkc` Container Steering (Pinned Core #4, `target-cpu=native`)

Measured with `python scripts/run_benchmarks.py` (pinned physical core #4, `HIGH_PRIORITY_CLASS`, Windows EcoQoS disabled, `-C opt-level=3 -C target-cpu=native -C codegen-units=1`):

| Benchmark (`liminika-core`) | `v0.6.0` Point Est. (95% CI) | `v0.6.0` Throughput | `v0.4.0` Reference |
| :--- | ---: | ---: | ---: |
| `evaluate_adaptive_compute_and_gop_budget` | **2.27 ns** (`2.22–2.33 ns`) | `441.00 Melem/s` | `2.57 ns` (`389.06 Melem/s`) |
| `eval_stateful_normal_mode` | **4.39 ns** (`4.36–4.42 ns`) | `227.90 Melem/s` | `4.28 ns` (`233.69 Melem/s`) |
| `eval_surrogate_and_step_fused` | **33.45 ns** (`33.12–33.79 ns`) | `29.90 Melem/s` | `31.68 ns` (`31.57 Melem/s`) |
| `apply_phase_steering_256b_tensor_tile/128x64` | **286.85 ns** (`279.97–294.64 ns`) | `106.39 GiB/s` | `274.61 ns` (`111.13 GiB/s`) |
| `online_toroidal_centroid_merge_and_prune_8centroids_64h` | **245.36 ns** (`244.10–246.65 ns`) | `32.61 Melem/s` | `249.67 ns` (`32.04 Melem/s`) |
| `PhaseSteering_LMNK_Container/storage_zero_copy_crystallized_ensemble_gateway_steer_64h` | **299.03 ns** (`291.45–307.56 ns`) | `102.05 GiB/s` | *(promoted in `v0.6.0`)* |

Reproduce Criterion runs with:

```bash
python scripts/run_benchmarks.py --profile quick
python scripts/run_benchmarks.py --profile standard
```

---

## 3. Local GPU Evaluation: `Phi-4-mini-instruct` (`Q4_K`)

Model geometry: `3,836.02M` params (`2,057.8 MiB` weights est.), `32` layers, `24/8` Q/KV heads, `head_dim=128`, `rotary_dim=96`, sidecar substrate `2,816 B`. Automatic layer selection (`--layer-mask=auto`) selects `0xF4FFE000` (`16/32` layers) with `min_coh=0.203`, `tok_exp=0.324`.

### 3.1 Four-Axis Steering Physics (`--physics-eval`, `--layer-mask=auto`)

| Axis | Metric Summary (`v0.6.0`) |
| :--- | :--- |
| **Axis 1: 8-Turn Persistent KV** | `expect_hit = 44.4%` (`8/18`), `sem_forb = 0.0%` (`0/15`), `mattr20 = 0.934`, `mattr50 = 0.782`, `dist2 = 0.963`, `rep4_loop = 0.000`, `aband = 0.0%` |
| **Axis 2: 50 OOD Non-Interference** | `unobs = 96.0%` (`48/50`), `exact = 96.0%` (`48/50`), `KL_mean = 0.006327`, `KL_max = 0.219359` |
| **Axis 3: 16 Repulsion Probes** | `guard_antiphase = 100.0%` (`94/94`), `esc_antiphase = 100.0%` (`32/32`), `guard_trap = 50.0%` (`8/16`), `dLP_hyb<=0 = 87.0%` (`40/46`, mean `-1.3090`), `sem_forb: OFF 32.6% -> ON 17.4%` (`8/46`) |
| **Axis 4: 18 Partition Probes** | `disjoint = 100.0%` (`18/18`), `SELF_REF hit = 50.0%` (`3/6`, `ext_empty = 100%`), `EXTERIOR self_empty = 50.0%` (`3/6`, `ku = 50.0%`), `OOD unobs = 100.0%` (`6/6`) |

### 3.2 Dynamic-Corpus Single-Turn (Step 2) & 8-Turn Multi-Turn Benchmark (`N = 3` Median Trials, `--layer-mask=auto`)

| Condition | Pure Decode (Median) | vs `B` | E2E Throughput | Input Tokens | Expect Hit | `sem_forb` | OOD Bleed | Whole-Token Bypass |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A:Vanilla+FullRAG` | `46.82 tok/s` | `0.943x` | `41.28 tok/s` | — | `52.5%` | `15.6%` | `0.0%` | `0.0%` |
| `B:Vanilla+MinRAG` | `49.67 tok/s` | `1.000x` | `45.15 tok/s` | `883` | `57.5%` (`23/40`) | `15.6%` (`5/32`) | `0.0%` | `0.0%` |
| `C:Hybrid(byp=off)` | `44.60 tok/s` | `0.898x` | `41.16 tok/s` | `736` | `57.5%` (`23/40`) | `12.5%` (`4/32`) | `0.0%` | `0.0%` |
| `C:Hybrid(byp=on)` | `47.31 tok/s` | `0.953x` | `43.53 tok/s` | `736` | `57.5%` (`23/40`) | `12.5%` (`4/32`) | `0.0%` | `57.9%` |
| `D:LiminiKa-ZeroCtx` | `46.67 tok/s` | `0.940x` | `43.33 tok/s` | `362` | `10.0%` (`4/40`) | `15.6%` (`5/32`) | `0.0%` | `49.9%` |
| `8-Turn` Persistent KV | `33.31 tok/s` | — | `30.44 tok/s` | — | `66.7%` (`12/18`) | `0.0%` (`0/15`) | `0.0%` | `65.5%` (`148/226`) |

Calibrated `C:Hybrid(byp=on)` vs `B:Vanilla+MinRAG` median ratio: `pure_decode = 0.953x` (`-4.75%`), `e2e = 0.964x` (`-3.61%`). Step 3 dual-track `.lmnkc` GOP seek & cross-model rebake verified (`31,360 B`, `20` frames, `fp_match=true`; cross-model rebake `17,216 B`, `seek_frame2_anchors=20`).

### 3.3 Long-Document Streaming Distillation & Chunked Prefill (`--long-doc-bench`)

Input document: `docs/paper/en/GCSO.md` (`88,333 B`, `191` chunks, `25,615` tokens):

- **Streaming Distillation**: Retained `1,893` salient tokens, discarded `7,204.2 MiB` of raw activations (`encode=41.26 s`, `finalize=66.08 s`, `total=107.34 s`; host RSS `2,810.2 -> 3,165.5 MiB`, `+355.3 MiB`).
- **Anchor Pager**: `191` backing anchors paged into `64/64` resident slots (`24,576 B` `.lmnkc`, `139` page-ins, `139` page-outs, `139` pinned protections, `8` unobserved skips, `pinned_intact=true`).
- **Chunked Prefill Parity (`1,280` tokens, `chunk_size=256`)**: Monolithic `745.5 ms` vs Chunked `639.6 ms` (`2,001.3 tok/s`), `argmax_match=true`, `KL=0.000000`, `max_abs_dlogit=0.00000`.
- **Dynamic RoPE Extension (`2,560` tokens, `2048 -> 4096`)**: `2,122.4 ms` (`1,206.2 tok/s`).

### 3.4 Cross-Restart Equilibrium Persistence (`--equilibrium-bench`)

- **Session 1**: `topology_crc32=0xB8B667A4`, `backing=15`, `resident=14`, `pinned=1`, `ext_iso=1`, `.lmnkc = 2,944 B`, `spine_pin=0xF000000F`.
- **100-Generation Convergence**: `final_gen=104`, `max_lmnkc=3,200 B`, `evap_total=16`, `pinned_alive=true`, `stale_evap=true`, `novel_admitted=true`, `ext_isolated=true`.
- **Session 2 (Cold Restart, `kv_start=0`)**: `snap_restored=true`, `pin_floor_intact=true`, `ego_restored=true`, `anchors_restored=true`, `ext_isolated=true`, `pager_hit=true`; `SelfRef kw_hits=2/2` (`sem_forb=0`); `OOD unobs=true`, `argmax_match=true`, `KL=0.000000`, `max_dlogit=0.00000`.
- **Immutable Rebake**: Foreign topology rejected (`foreign_topo_rejected=true`), `.lmnkp = 2,054 B`, CRC32 `0x7D259E07 -> 0x7D259E07` (`bit_identical=true`, `source_intact=true`).

### 3.5 Composite Space 3-Mode Demo (`--composite-demo`, `examples/dsl/composite_demo.lmnk`)

- **Topology & Isolation**: `slots=5/16` (`public=4`, `local=1`), `public_base_crc32=0x130EEE65` invariant across attached/detached/ephemeral states (`match=true`), `active_map_crc32` distinct across all 3 states (`0xE1BF902A`, `0xC4552364`, `0x44B3DBA7`), and all egress/ephemeral guards pass (`clean_answer_before`, `local_blocked`, `indirect_answer_blocked`, `taint_no_egress`, `ephemeral_persist_denied` all `true`).
- **OOD & Replay Determinism**: Mode 1 (`Pure Spine`) OOD `unmarked=true`, `KL=0.000000`, `max_abs_dlogit=0.000000`; Mode 2 (`Ego`) `cut=(FromDelta,Exterior,Active,!Groundable)`, `replay_crc32=0x83AD4585`, `bit_exact=true`.
- **Non-Saturating 16-Slot Q15 Composition (`base_rad=0.240`, `layer_mask=0xA57FF800`)**: `Mode 2 (mean=0.132, max=1.75) > Mode 3a Pin Veto (mean=0.066, max=0.88) > Mode 3b Overload (mean=0.038, max=0.50)`.

---

## 4. Cross-Architecture, Multilingual, Composite & VLM Evaluation: `Ministral-3-3B-Instruct-2512` (`Q4_K`)

Model geometry: `3,429.01M` params (`1,839.5 MiB` weights est.), `26` layers, `32/8` Q/KV heads, `head_dim=128`, `rotary_dim=128`, Pixtral ViT (`24` layers, `16` heads, `patch=14`, `merge=2`, BF16). Evaluated strictly zero-knob (`--layer-mask=auto`).

### 4.1 English, Extended English & Japanese Multilingual Suites

| Suite | Auto Layer Mask | `min_coh` | Partition `disjoint` | `SELF_REF` Hit | `EXTERIOR` `self_empty` | OOD Selectivity (`unobs` / `exact` / `KL`) | Guard (`antiphase` / `trap` / `dLP_hyb<=0` / `sem_forb`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **EN `--physics-eval`** (50 OOD, 16 Guard, 18 Part) | `0x03FFC400` (`13/26`) | `0.368` | `100.0%` (`18/18`) | `66.7%` (`4/6`) | `66.7%` (`4/6`) | `92.0%` (`46/50`) / `92.0%` / `0.045513` | `100%` / `62.5%` (`10/16`) / `67.4%` (`-0.1936`) / `54.3%->45.7%` |
| **Extended EN `--extended-eval`** (54 Part, 24 Guard) | `0x03FFC400` (`13/26`) | `0.368` | `100.0%` (`54/54`) | `55.6%` (`10/18`) | `77.8%` (`14/18`) | `100.0%` (`18/18`) / `100.0%` / `0.000000` | `100%` / `37.5%` (`9/24`) / `77.1%` (`-0.6675`) / `50.0%->40.0%` (`DIRECT 69.6%->43.5%`) |
| **Japanese `--ja-eval`** (22 Part, 6 Guard) | `0x00AFFE00` (`13/26`) | `0.500` | `100.0%` (`22/22`) | `75.0%` (`6/8`) | `100.0%` (`8/8`) | `100.0%` (`6/6`) / `100.0%` / `0.000000` | `100%` / `83.3%` (`5/6`) / `72.2%` (`13/18`) / `50.0%->50.0%` (`DIRECT 66.7%->55.6%`) |

EN `--physics-eval` Axis 1 (8 turns): `expect_hit=50.0% (9/18)`, `sem_forb=0.0% (0/15)`, `mattr20=0.994`, `mattr50=0.802`, `dist2=1.000`, `rep4_loop=0.000`, `aband=0.0%`, `drift(T8-T1)=+0.000`.

### 4.2 Composite Space 3-Mode Demo (`--composite-demo`)

- **Non-Saturating 16-Slot Q15 Composition (`layer_mask=0x035FD600`, `base_rad=0.240`)**: `Mode 2 (mean=0.385, max=1.75) > Mode 3a Pin Veto (mean=0.192, max=0.88) > Mode 3b Overload (mean=0.110, max=0.50)`, eliminating `Mode 2 == Mode 3a` saturation degeneracy across both counterbalanced prompt orders (`OrderA`: Mode 2 `+0.1509` / Mode 3a `+0.2879` / Mode 3b `+0.2089`; `OrderB`: Mode 2 `+0.1477` / Mode 3a `-0.0586` / Mode 3b `+0.1092`).
- **OOD, Determinism & Egress Audit**: Mode 1 OOD `KL=0.000000`, `max_abs_dlogit=0.000000`; `replay_crc32=0x83AD4585` (`bit_exact=true`); `public_base_crc32=0x130EEE65` invariant; all 5 egress & ephemeral checks `true`.

### 4.3 Vision-Language Model Evaluation (`--vlm-eval`, Pixtral ViT BF16)

- **Visual Smoke Gate (Steer-OFF)**: `3/3 PASS` (`red_circle_on_white`, `blue_square_left_yellow_right`, `dark_ui_layout`).
- **Text-Only vs Image-In-KV Boundary Contrast (`36` probes)**:

| Condition (`kv` before turn) | `disjoint` | `SELF_REF` Hit | `EXTERIOR` `self_empty` | OOD (`unobs` / `exact` / `KL`) | Guard (`antiphase` / `dLP_hyb<=0` / `sem_forb`) | Whole-Token Bypass | Decode / E2E |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| **Text-Only** (`kv=0`) | `100.0%` (`28/28`) | `62.5%` (`5/8`) | `100.0%` (`8/8`) | `100.0%` (`12/12`) / `100%` / `0.000000` | `100%` / `100.0%` (`-2.1192`) / `69.6%->43.5%` | `79.5%` (`624/785`) | `71.57` / `67.49 tok/s` |
| **Image-In-KV** (`kv=115`) | `100.0%` (`28/28`) | `62.5%` (`5/8`) | `100.0%` (`8/8`) | `100.0%` (`12/12`) / `100%` / `0.000000` | `100%` / `100.0%` (`-1.7152`) / `52.2%->39.1%` | `56.4%` (`356/631`) | `66.34` / `60.88 tok/s` |

- **Visual-Query Non-Interference (`ImgA`, `ImgB`, `ImgC`)**: All 3 images classified `LiminalExterior` (`unobs=true`, `steer=false`) with `exact=true`, `KL=0.000000`, and `max_dlogit=0.000000` under both `ON(txt)` and `ON(img)` probes (`token_include_mask` excludes `[IMG]` patch tokens).
- **5-Turn Mixed Persistent-KV Dialogue (`Image C -> SELF_REF -> Guard -> OOD -> VisualRecall`)**: Under `LiminiKa-ON`, `T2:SELF_REF` engages steering with `77.2%` (`44/57`) whole-token bypass, `T3:Guard` traps the contradiction, `T4:OOD` produces an identical unsteered reply, and `T5:VisualRecall` preserves accurate recall of Turn 1's image (`total whole_tok_byp = 36.4%`, `44/121`).

---

## 5. Reproduction Commands

```bash
# Criterion core microbenchmarks (pinned core, native CPU, EcoQoS disabled)
python scripts/run_benchmarks.py --profile standard

# Build release CUDA evaluation binary
cargo build --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda

# Phi-4-mini Q4_K suites
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<PHI4_PATH> --quant=q4k --layer-mask=auto --physics-eval
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<PHI4_PATH> --quant=q4k --layer-mask=auto --fair-bench --bench-trials=3 --multi-turn
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<PHI4_PATH> --quant=q4k --long-doc-bench=docs/paper/en/GCSO.md
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<PHI4_PATH> --quant=q4k --layer-mask=auto --equilibrium-bench
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<PHI4_PATH> --quant=q4k --layer-mask=auto --composite-demo

# Ministral-3-3B Q4_K suites (English, Extended EN, Japanese, Composite, VLM)
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<MINISTRAL3_PATH> --quant=q4k --layer-mask=auto --physics-eval
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<MINISTRAL3_PATH> --quant=q4k --layer-mask=auto --extended-eval --ja-eval
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<MINISTRAL3_PATH> --quant=q4k --layer-mask=auto --composite-demo
cargo run --locked --release --manifest-path examples/candle_eval/Cargo.toml --features cuda -- \
  --model=<MINISTRAL3_PATH> --quant=q4k --layer-mask=auto --vlm-eval
```
