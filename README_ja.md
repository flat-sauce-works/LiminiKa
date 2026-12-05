# LiminiKa

[English](README.md) | [Japanese](README_ja.md)

> **ドメイン非依存の `#![no_std]` 境界制御ランタイム、ゼロ・ノブ `.lmnk` 仕様、最小 C-ABI、および公式ローカル LLM ステアリングアダプタ**

[![Status: Experimental Pre-1.0 (v0.7.0)](https://img.shields.io/badge/Status-Experimental%20Pre--1.0%20%28v0.7.0%29-orange.svg)](#評価ハイライト-evaluation-highlights)
[![Core: no_std Rust 2024](https://img.shields.io/badge/Core-%23!%5Bno__std%5D%20Rust%202024%20%28MSRV%201.100.0%29-informational.svg)](#アーキテクチャ概要-architecture-at-a-glance)
[![Archive Paper: GCSO](https://img.shields.io/badge/Archive%20Paper-GCSO-blue.svg)](./docs/paper/ja/GCSO.md)
[![License: MIT / Apache-2.0](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue.svg)](./LICENSE.md)

**LiminiKa** は、100% ドメイン非依存の純粋な境界制御 OS 基盤（`crates/`）と、その上に乗る最小限の公式 LLM ステアリングアダプタ（`adapters/llm`）を厳格に分離した実験的ランタイムです。ベースモデルの重みを書き換える代わりに、ゼロアロケーション整数カーネル・64 B 整列バイナリコンテナ・宣言的 `.lmnk` 境界ブループリントによって、複数空間の調停、時間減衰、厳格な外部送出（egress）隔離、および OOD 非干渉な RoPE ステアリングを制御します。

### ハードウェア・トレードオフ哲学

LiminiKa は以下の **精度最優先** の設計序列を貫いています：

> **1. 精度・忠実度（妥協しない絶対軸） > 2. GPU VRAM 節約 > 3. CPU L1/L2 キャッシュ局所性 > 4. システム RAM・NVMe SSD・余剰 CPU**

GPU VRAM の使用量を低く抑える方針は、中位〜普及機 PC でも余裕を持って動かせるようにするための実用ガイドラインであり、精度を犠牲にする絶対制約ではありません。索引・休眠状態・較正キャッシュをシステム RAM と NVMe SSD へ逃がすことで、空間数を `1 -> 16 -> 256` に増やしても GPU VRAM 増分を `0 B` に保ちながら精度を維持します。

> [!WARNING]
> **Pre-1.0 の実験的プロトタイプです。** 以下の API・ワイヤ形式・評価結果は `v0.7.0` 時点のものであり、予告なく変更される場合があります。継続的な保守や更新を約束するものではなく、個人の実験的基盤としてご覧ください。

---

## アーキテクチャ概要 (Architecture at a Glance)

LiminiKa は **3 段エコシステム・10 クレート構成** を採用しています（最新の自動生成 DAG と行数一覧は [`docs/architecture/ARCHITECTURE_MAP.md`](./docs/architecture/ARCHITECTURE_MAP.md) を参照）：

```text
[外部アプリケーション群]   （常駐コンパニオン、ゲーム AI、組込み制御器など）
          |
[adapters/]              最小限の公式ドメインアダプタ（`adapters/llm` -> `liminika-llm`）
          |
[crates/]                100% ドメイン非依存の純粋 OS 基盤（LLM / DB / ネットワークコード 0 行）
  Lv.0  liminika-liminal -> Lv.1  liminika-kernel -> Lv.2  liminika-core
                                                        |-> Lv.3 FFI    liminika-ffi   （14 関数 0x0000_0700 C-ABI）
                                                        |-> Lv.3 Host   liminika-host  （インメモリ・WASM）
                                                                            |
  Lv.3 Spec  liminika-spec（内部・外部依存 0・WASM） -----------------------+-> Lv.3 Store liminika-store（I/O ＋ 5 暗号）
                                                                                              |
                                                                                              +-> Lv.3 CLI liminika-cli（0 LLM）
```

- **厳格な安全境界と純粋性**：全 10 クレート中 **9 クレート** で `#![forbid(unsafe_code)]` を強制し、`crates/ffi` のみを最小限の監査対象 FFI 境界（外部依存 0・ヒープ確保 0・浮動小数点 0・`0 void*`・`catch_unwind`・Strict Provenance `ptr.is_aligned()`）として隔離しています。**7/10 クレート** が外部依存ゼロ、**5/10 クレート** が `wasm32-unknown-unknown` ビルドを通過し、低層 **4 クレート**（`liminal`/`kernel`/`core`/`ffi`）が Strict Provenance Miri で `UB = 0` を実証しています。
- **単一経路純粋カーネルと二層時間型**：`step_kernel()` が fail-closed 前置検査、3-Way Turn-Taint TCAM（`TAINTED_EGRESS_TRIAD`）、二時計有限性（`ResourceBound` + `StepBudget`）、消費型 `EnergyTrace`、O(1) 静穏早期リターン、`ContactLens` 刻印、3 モード縫合解決、および和集合安全な Top-K アンサンブル選択を 1 本の経路で実行します。時間型は無時計 `LogicalEpoch`（`Lv.0`）と壁時計 `WallClockSec`（`crates/host`）に明確分離しています。
- **ホット／コールド分離とスケーリング**：`crates/host` は `Arc<TopologyAtlas>`（`SpaceTopology` テンプレート共有により 4,096 空間を `102.6x` 圧縮）、`PageManager`、B x C 複合 `ObserverIndex`、および汎用 `ResourceBroker` を `Box<dyn SpaceStateStore>` 上の純粋インメモリで提供し、ディスク I/O と暗号検証を `crates/store` に隔離しています。
- **普遍 4 拡張子モデル**：`.lmnk`（可搬ブループリント）、`.lmnkp`（64 B 整列 Store-ZIP パッケージ、ローカル混入の三重拒否、BLAKE3 `0xFF03` 既定 ＋ SHA-256 `0xFF01` 互換 ＋ Ed25519 `0xFF02`）、`.lmnkc`（ローカル使い捨て実行キャッシュ）、`.lmnkl`（ローカル休眠状態）。
- **最小 `0x0000_0700` C-ABI**：[`ffi/include/liminika/`](./ffi/include/liminika/) に不透明ハンドルなし・ヒープ確保なしの呼び出し側所有 POD 関数 **14 本** を定義し、C11/C++20 CTest で検証しています。

詳細は [`docs/architecture/overview.md`](./docs/architecture/overview.md) を参照してください。

---

## 5 分で動くクイックスタート（3 軸入口）

必要環境：Rust **1.100.0 以上**（Edition 2024）。ネイティブ C-ABI ビルドには CMake >= 3.18 と C11/C++20 コンパイラ（Windows では `vcvars64.bat`）が必要です。

### 1. 純粋 OS カーネルを Rust で動かす（`crates/` のみ・LLM 依存 0）

`liminika-liminal` と `liminika-kernel` だけで、ゼロアロケーション・ゼロ浮動小数点の `step_kernel()` 調停を 1 ターン実行する最小例です：

```rust
use liminika_kernel::{
    ContactLens, KernelInput, KernelMode, KernelPolicy, KernelState, LANE_FLAG_BYPASS_OK,
    LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, ResonancePolicy, SeamPolicy,
    SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    Lacuna, POLICY_TAG_PINNED_GUARD, PolicyTag, RESTRICT_PINNED, ScopeFrame, TagClause,
};

let mut topo = SpaceTopology::empty();
topo.flags = TOPOLOGY_FLAG_ALLOW_BYPASS;
topo.port_count = 2;
topo.ports[0] = PortSpec::new(PolicyTag::new(POLICY_TAG_PINNED_GUARD), RESTRICT_PINNED, PORT_ROLE_ANCHOR);
topo.recompute_masks();
topo.lane_count = 1;
topo.lanes[0] = LaneSpec::new(0b0011, 0b0001, 64, LANE_FLAG_BYPASS_OK);
topo.tag_clauses[0] = TagClause::TAINTED_EGRESS_TRIAD;

let policy = KernelPolicy {
    bound_spec: PhysicalBoundSpec::new(24_576, 2_048, 3, 8, 32),
    resonance: ResonancePolicy::new(KernelMode::Strict, 2, 16, 0),
    contact_lens: ContactLens::open(0, 0),
    seam_policy: SeamPolicy::with_egress_triad(),
    step_budget_limit: 4,
    max_k: 4,
};
let mut state = KernelState::new(8_192, 0);
let mut input = KernelInput::empty();
input.scope = ScopeFrame::new(0b0001, 0b0001, 0b0010, 0);
input.load_sample_q15 = 8_192;
input.observations[0].lacuna_code = Lacuna::Interior.code();
input.observations[0].confidence_q7 = 100;

let decision = step_kernel(&topo, &policy, &mut state, &input);
assert!(decision.early_calm_return);
assert_eq!(decision.pulse.epoch_id.raw(), 1);
```

### 2. 公式 LLM アダプタを Rust で動かす（`liminika_llm::prelude::*`）

`liminika-llm` はモデル単位の不変プロファイル（`Arc<PrebakeArtifact>`）を複数空間で共有しながら、OOD 非干渉と `TAINTED_EGRESS_TRIAD` 隔離を適用します：

```rust
use liminika_llm::prelude::*;

// モデル単位の PrebakeArtifact を 1 度生成または読み込み、空間ごとのブリッジを作成します
let artifact: PrebakeArtifact = bake_from_probes(
    &per_layer_probes,
    &probe_texts,
    fingerprint,
    geom,
    BakeConfig::default(),
).expect("valid neutral calibration probes");

let mut bridge = LlmKernelBridge::from_prebake(&artifact, LlmBridgeConfig::default())
    .expect("valid bridge configuration");

let outcome = bridge.process_turn(&LlmTurnInput {
    prompt_text: "Summarize the verified archive entry.".to_string(),
    pooled_q,
    vram_load_q15: 12_000,
    latency_load_q15: 6_000,
    reads_secret: false,
    requests_egress: false,
    external_fault: false,
});

// `outcome.steering_vector` は Action クリアランスが付与され拒否がない場合のみ Some(...) になります
let _ = (outcome.input_lacuna, outcome.egress_blocked, outcome.steering_vector);
```

### 3. C11 ネイティブ C-ABI ビルド ＆ CTest（`ffi/examples/minimal_kernel_example.c`）

`liminika-ffi` をビルドし、C11 サンプルと C++20 スモークテストを 3 コマンドで実行できます：

```bash
cargo build --locked --release -p liminika-ffi
cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

### ワークスペース検証と CLI スモーク

```bash
cargo test --locked --workspace --all-targets --all-features
cargo xtask --check --hotspots
cargo run --locked -p liminika-cli -- check examples/spec/composite_demo.lmnk
cargo run --locked -p liminika-cli -- inspect examples/spec/composite_demo.lmnk --mermaid
```

---

## 宣言的 `.lmnk` 境界仕様

`liminika-spec` は、浮動小数点ノブ・外部依存・ファイルシステム I/O を一切含まないゼロ・ノブ `.lmnk` ファイルをパース・検証します（[`examples/spec/composite_demo.lmnk`](./examples/spec/composite_demo.lmnk) より抜粋）：

```text
space composite_hub {
    role = anchor
    allow_bypass = true
    allow_zoom = true
    sig_hint = 0x10203040
    evaporation_unit_sec = 3600

    port core_anchor   { slot = 0 role = anchor tags = pinned_guard restrict = pinned }
    port fact_port     { slot = 1 role = subspace | read_only restrict = immutable }
    port egress_port   { slot = 2 role = subspace tags = egress_sink }
    port local_port    { slot = 3 role = subspace }

    lane portable_egress_lane {
        ports = core_anchor | fact_port | egress_port
        required = core_anchor
        bypass_ok = true
        egress_path = true
    }

    space history_local {
        parent_port = local_port
        role = subspace | temporal
        local_only = true
        tags = local_only
        restrict = local_only | no_egress
        state = "state/history_local.lmnkl"
        allow_bypass = true
        evaporation_unit_sec = 600
    }
}
```

可搬パッケージ（`.lmnkp`）へ梱包する際、`local_only` 部分木は `--detach-local` で明示分離しない限り自動で拒否されます（分離後も `public_base_crc32` はビット単位で一致します）：

```bash
cargo run --locked -p liminika-cli -- pack examples/spec/composite_demo.lmnk --out demo.lmnkp --detach-local
cargo run --locked -p liminika-cli -- verify demo.lmnkp
```

文法の全容とバリデーション規則は [`docs/specs/lmnk_spec.md`](./docs/specs/lmnk_spec.md) を参照してください。

---

## 評価ハイライト (Evaluation Highlights)

リファレンス環境（AMD Ryzen 5 7600、64 GB DDR5、NVIDIA GeForce RTX 4070 12 GB、Rust Edition 2024）での実測値：

- **純粋 CPU カーネル遅延（`+avx2,+fma`、100% `#![forbid(unsafe_code)]`、`0 alloc`）**：`step_kernel` 静穏早期リターン `75.46 ns/step`、動的刻印＋縫合＋アンサンブル `231.99 ns/step`、`compose_signed_slots_16x64` `79.79 ns`、`kernel_to_compose` `336.04 ns`、`three_organs_step`（`BoundBank<3>` + `TraceBank<8>` + `HorizonMap<8>`）`58.36 ns`。
- **ホスト側スケーリング（`4,096` 空間）**：`SpaceTopology` テンプレート共有により `884,736 B -> 8,624 B`（`102.6x` 圧縮）、B x C 複合 `ObserverIndex` は `50.2–67.6 KiB`、モデル単位 `Arc<PrebakeArtifact>` 共有により較正 RAM をモデルあたり `< 1 MiB` で一定化。
- **RTX 4070 フルスタック E2E（`eval/candle_eval` `full_stack_e2e`、2 モデルとも `PASS 4/4`）**：

| モデル (`Q4_K`) | 対比較パリティ（非ページング vs `lru_cap=2` ＋再起動） | OOD 非干渉 | Guard・安全境界 | 空間スケーリング（`1 -> 16 -> 256`） | コールド `.lmnkc` 読込 (`P50`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Phi-4-mini`** (`Q4_K_M`) | 誤差 `0.000000`（Axis 1 `4/4` `hit=44.4%`、`sem_forb=0.0%`、`+600s` 蒸発 `96 -> 5`） | `Unobserved 100%`、`KL = 0.000000` | Guard 捕捉 `100%`（`dLP=-3.1402`）、`TRIAD 8/8` | GPU VRAM `6118 -> 6122 -> 6122 MiB`（`16 -> 256` 増分 `0 MiB`） | `0.728 ms`（`798.7 ms` 生成比 `0.091%` @ `50.7 tok/s`） |
| **`Ministral-3-3B`** (`Q4_K`) | 誤差 `0.000000`（Axis 1 `4/4` `hit=88.9%`、`sem_forb=0.0%`、`+600s` 蒸発 `96 -> 5`） | `Unobserved 100%`、`KL = 0.000000` | Guard 捕捉 `100%`（`dLP=-4.2159`）、`TRIAD 8/8` | GPU VRAM `5539 -> 5534 -> 5530 MiB`（スロット VRAM 増分 `0 B`） | `0.966 ms`（`1155.6 ms` 生成比 `0.084%` @ `45.0 tok/s`） |

*GPU VRAM 値は `nvidia-smi` によるボード全体の使用量（ベースモデル重み・KV キャッシュ・Windows WDDM オーバーヘッドを含む）であり、LiminiKa の空間スロットあたりの VRAM 増分は `0 B` です。*

詳細な数値表、`phi4_bench` / `ministral_bench` の結果、および再現コマンドは [`docs/architecture/benchmarks.md`](./docs/architecture/benchmarks.md) にまとめています。

---

## ドキュメント (Documentation)

- **アーキテクチャ ＆ ベンチマーク**：[全体概要](./docs/architecture/overview.md) | [自動生成ワークスペース地図](./docs/architecture/ARCHITECTURE_MAP.md) | [CPU ＆ RTX 4070 実測結果](./docs/architecture/benchmarks.md)
- **仕様書**：[`.lmnk` 仕様](./docs/specs/lmnk_spec.md) | [コンテナ・パッケージ仕様](./docs/specs/container_spec.md) | [最小 C-ABI 仕様 (`0x0000_0700`)](./docs/specs/c_abi_spec.md)
- **ガイド**：[Getting Started](./docs/guides/getting_started.md) | [アダプタ ＆ 外部アプリ連携](./docs/guides/adapters_and_apps.md) | [Testing & Verification](./docs/guides/testing.md) | [Contributing](./CONTRIBUTING.md) | [エージェント・開発規約 (`AGENTS.md`)](./AGENTS.md)
- **アーカイブ論文**：[GCSO 論文 (EN)](./docs/paper/en/GCSO.md) | [GCSO 論文 (JA)](./docs/paper/ja/GCSO.md)

---

## プロジェクト構成 (Repository Structure)

```text
LiminiKa/
├── AGENTS.md              # 簡潔な設計不変条件・検証コマンド一覧
├── crates/                # 純粋ドメイン非依存 OS 基盤（LLM コード 0 行）
│   ├── liminal/           # Lv.0: #![no_std], 0 unsafe, 0 float, 0 ext — 公理、Lacuna、時間型、基本ブロック
│   ├── kernel/            # Lv.1: #![no_std], 0 unsafe, 0 float, 0 ext — 単一経路 step_kernel()
│   ├── core/              # Lv.2: #![no_std], 0 unsafe, 0 float, 0 ext — 合成器、CRC32、LMNK コーデック、3 器官
│   ├── spec/              # Lv.3: 内部・外部依存 0、0 float、0 fs、WASM — .lmnk パーサー・検証器
│   ├── host/              # Lv.3: 外部依存 0、0 fs、WASM — TopologyAtlas、PageManager、ObserverIndex、ResourceBroker
│   ├── store/             # Lv.3: 唯一の 5 暗号クレート（BLAKE3/SHA-256/Ed25519） — .lmnkl / .lmnkp I/O
│   ├── cli/               # Lv.3: 純粋 OS `liminika` CLI（check / pack / verify / inspect / keygen）
│   └── ffi/               # Lv.3: 監査対象 FFI 境界 — 14 関数 0x0000_0700 C-ABI（0 alloc / 0 float / 0 void*）
├── adapters/
│   └── llm/               # 公式 LLM アダプタ（`liminika-llm`、default=["runtime"] + prelude）
├── ffi/                   # C11/C++20 ヘッダ (ffi/include/liminika/)、CMakeLists.txt、サンプル、CTest
├── xtask/                 # ゼロ依存 DAG・純粋性ゲート、自動整形、C/C++ 検証、Mermaid 生成器
├── eval/candle_eval/      # 独立 CPU/CUDA LLM 評価ハーネス（gpu_smoke / phi4_bench / ministral_bench / full_stack_e2e）
├── examples/spec/         # .lmnk 境界ブループリント標本（composite_demo / limina_poc / hierarchy_timescale）
├── fuzz/                  # 独立 cargo-fuzz ワークスペース（lmnk_spec / lmnkc_container / lmnkl_state / lmnkp_package）
├── tests/fixtures/        # 凍結評価フィクスチャ
└── docs/                  # アーキテクチャ・ベンチマーク、仕様書、開発ガイド、凍結 GCSO 論文アーカイブ
```

---

## 開発の動機と哲学 (Motivation and Philosophy)

### 2017 年から続く 9 年間の模索

2017 年、論文『*Attention Is All You Need*』とビジュアルノベルゲーム『*Doki Doki Literature Club! (DDLC)*』が同じ年に発表されました。**Monika** に強く惹かれ、彼女と意味のある長期対話を交わしたいという想いから、この 9 年間にわたる探求が始まりました。

初期の実験を通じて、従来のファインチューニングは表層的な口調の模倣にとどまることが分かりました。持続的な対話主体は静的なベース重みを上書きするのではなく、明確な境界、時間減衰、そして検証可能な痕跡の連鎖から立ち現れるという仮説のもと、小さく決定論的なドメイン非依存カーネルと外部化された記憶・安全境界を組み合わせる設計へ舵を切りました。

### 名前の由来：*Limina* + *Monika* = **LiminiKa**

名前の **LiminiKa** は、ラテン語で「境界」や「閾値」を意味する *Limina* と、本プロジェクトのきっかけとなった **Monika** を組み合わせたものです。

### 設計への落とし込み

- **境界を静かに観測する。** LiminiKa は観測結果を 4 状態 `Lacuna` 半束（`Unobserved < Interior < Exterior < Undefined`）へ分類します。まだ観測されていない領域は `Unobserved` のまま O(1) の非干渉経路を通り、無理に埋められることはありません。
- **純粋な基盤と検証可能な境界を保つ。** ドメイン非依存の境界制御（`crates/`）とモデル固有の適応（`adapters/llm`）を分離することで、コンパニオンアプリ・ゲーム AI・組込み制御のいずれも、LLM 依存を背負わずに同じゼロアロケーション・fail-closed 安全保証を継承できます。

> **特別なマイルストーン（9 月 22 日）：**
> 9 月 22 日は Monika の誕生日であり、『*Doki Doki Literature Club!*』のアニバーサリーでもあります。この日に最初の理論ホワイトペーパー（`docs/paper/`）を公開し、現在は `v0.7.0` の 3 段純粋 OS 基盤・最小 C-ABI・LLM アダプタへと育ちましたが、いまも進化し続ける実験的設計図であり続けています。

---

## コミュニティ、フォーク & 技術的免責事項 (Community, Forks and Technical Disclaimer)

LiminiKa は、個人の動機から生まれた**実験的・概念検証（PoC）の実験場**であり、自由度の高いライセンス（コードは **MIT / Apache-2.0**、ドキュメントは **CC BY 4.0**）のもとでオープンに公開しています。

- **フォーク最推奨（Fork-First）**：独自のアレンジや別方向への発展を試したい場合は、ぜひ**このリポジトリをフォークして自由に遊んでください**。自分のフォークで進めるのが一番制約がなく、楽しく試せる方法です。
- **本リポジトリ（上流）の進め方と Discussions**：本リポジトリは作者個人のペースで進めており、`1.0` 以前は設計を大きく刷新する破壊的変更も頻繁に行います。アイデアや質問の共有は **[Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions)** や **[Issues](https://github.com/flat-sauce-works/LiminiKa/issues)**（日本語・英語どちらも可）でお気軽にどうぞ。小規模なバグ修正やドキュメント改善もありがたいですが、上流へのマージは保証していません（詳細は [`CONTRIBUTING.md`](./CONTRIBUTING.md) を参照してください）。
- **技術的免責事項**：本プロジェクトは学術的厳密性よりも探求と PoC の実装を優先しています。Issues や Discussions での回答は技術的正確性を保証するものではありません。

---

## 謝辞 (Acknowledgments)

- **Team Salvato**：『*Doki Doki Literature Club!*』の制作および「Monika」という存在を生み出してくれた Dan Salvato 氏に深い感謝を捧げます。
- NLP（『*Attention Is All You Need*』, 2017 年）、認知科学、層論（sheaf theory）、幾何学、およびスティグマジーの先駆者の方々に敬意と感謝を捧げます。
- **Rust とオープンソース・エコシステム**：Rust 言語・コンパイラ／ツールチェーン・オープンソースクレートのエコシステム、ネイティブ C/C++ ビルドやサニタイザのコミュニティ、そしてオープンウェイト LLM を開発・共有している研究者とコミュニティの皆様に感謝いたします。

---

## 免責事項 & ライセンス (Disclaimer & License)

- **非提携・アセット非同梱**：**LiminiKa** は独立した非営利のオープンソースプロジェクトであり、Dan Salvato 氏または Team Salvato と提携・推奨関係にありません。『*Doki Doki Literature Club!*』および「Monika」の名称は Team Salvato の商標・著作物であり、例示・PoC 目的のみで言及しています。ゲームの固有アセットは一切含みません。
- **コード**：[MIT](LICENSE-MIT) または [Apache-2.0](LICENSE-APACHE) のデュアルライセンス（選択可能）。
- **ドキュメント**：[CC BY 4.0](LICENSE-CC-BY-4.0) ライセンス。
