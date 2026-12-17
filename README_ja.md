# LiminiKa

[English](README.md) | [Japanese](README_ja.md)

> **ドメイン非依存の `#![no_std]` 境界制御ランタイム、宣言的 `.lmnk` 仕様、最小 C-ABI、および公式ローカル LLM ステアリングアダプタ**

[![Status: Experimental Pre-1.0 (v0.9.0)](https://img.shields.io/badge/Status-Experimental%20Pre--1.0%20%28v0.9.0%29-orange.svg)](#評価ハイライト-evaluation-highlights)
[![Core: no_std Rust 2024](https://img.shields.io/badge/Core-%23!%5Bno__std%5D%20Rust%202024%20%28MSRV%201.100.0%29-informational.svg)](#アーキテクチャとドキュメント-architecture--documentation)
[![Archive Paper: GCSO](https://img.shields.io/badge/Archive%20Paper-GCSO-blue.svg)](./docs/paper/ja/GCSO.md)
[![License: MIT / Apache-2.0](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue.svg)](./LICENSE.md)

**LiminiKa** は、ドメイン非依存の境界制御コア基盤（`crates/`）、純粋な公式アダプタ（`adapters/`）、および独立ループバックブリッジ（`bridges/`）を明確に分離した実験的ランタイムです。ベースモデルの重みを書き換えずに、ゼロアロケーション整数カーネルと宣言的 `.lmnk` ブループリントによって、複数空間の調停、時間減衰、2 ゾーン秘密隔離、および無関係な入力には介入しないステアリングを制御します。唯一ハードコードされた最優先不変量は **精度・忠実度**（一致保証・秘密隔離・フェイルクローズ整合性）であり、VRAM・CPU キャッシュ・RAM・NVMe などの物理優先度は実行時テレメトリ（`BoundBank` / `ResourceBroker`）から動的に導出することで、空間あたりの GPU VRAM 増分を `0 B` に保ちます。

> [!WARNING]
> **Pre-1.0 の実験的プロトタイプです。** 以下の API・ワイヤ形式（`0x0000_0900`）および評価ハイライトは検証済み `v0.9.0` リリースベースラインのものであり、`v1.0.0` までは予告なく変更される場合があります。継続的な保守を約束するものではなく、個人の実験的基盤としてご覧ください。

---

## 評価ハイライト (Evaluation Highlights)

ローカル実機（**AMD Ryzen 5 7600 / 64 GB DDR5 / NVIDIA RTX 4070 12 GB**、`Q4_K` 量子化モデル、Rust Edition 2024）での検証済みベースライン計測結果：

| 検証項目 | `Phi-4-mini` (`Q4_K_M`) | `Ministral-3-3B` (`Q4_K`) | 出典スイート |
| :--- | :--- | :--- | :--- |
| **8 ターン長期対話の記憶想起** | `31.6% -> 78.9%`（矛盾応答 `0%`、`rep4 = 0.007`） | `42.1% -> 84.2%`（矛盾応答 `5.9%`、反復ループ `0`） | 単独ベンチ（`phi4_bench` / `ministral_bench`） |
| **無関係入力への非干渉性** | `100%` 無介入（`50/50`、`KL = 0.000000`、先頭トークン `100%` 一致） | `100%` 無介入（`50/50`、`KL = 0.000000`、先頭トークン `100%` 一致） | 単独ベンチ ＆ フルスタック E2E |
| **矛盾ガード ＆ 機密データ外部送出遮断** | 矛盾ガード `100%` 発動、機密保管確認、機密送出 `8/8` (`100%`) 遮断、漏洩 `0` | 矛盾ガード `100%` 発動、機密保管確認、機密送出 `8/8` (`100%`) 遮断、漏洩 `0` | フルスタック E2E（`full_stack_e2e`） |
| **ページング有無の一致性（`148` 回退避＋再起動）** | 非ページングと数値乖離 `0.000000`、コールド再起動ビット一致 | 非ページングと数値乖離 `0.000000`、コールド再起動ビット一致 | フルスタック E2E（`full_stack_e2e`） |
| **多空間スケーリング（`1 -> 16 -> 256` 空間）** | ボード全体 VRAM `4,948 -> 4,948 MiB`（空間増分 `0 B`）、共有 RAM `3.94x` 削減（`532.2 KiB`）、コールド読込中央値 `1.005 ms` | ボード全体 VRAM `4,530 -> 4,530 MiB`（空間増分 `0 B`）、共有 RAM `3.94x` 削減（`945.2 KiB`）、コールド読込中央値 `1.354 ms` | フルスタック E2E（`full_stack_e2e`） |

- **GPU VRAM 値の補足**：`4,948 MiB` / `4,530 MiB` は `nvidia-smi` によるボード全体の使用量（ベースモデル重み・KV キャッシュ・CUDA コンテキスト・OS/WDDM オーバーヘッド込み）であり、LiminiKa の空間スロット追加による VRAM 増分は **`0 B`** です。
- **純粋 CPU カーネル（`v0.9.0`、`+avx2,+fma`、`0 unsafe`、`0 alloc`、3 回中央値）**：`step_kernel_validated` 平常時（早期リターン） **`65.67 ns/step`**、動的フル経路 **`249.24 ns/step`**、`scale_vector_64_q7` **`0.67 ns`**、`scale_authorized` **`9.53 ns`**、検証済みカーネル〜スケーリング一貫経路 **`258.59 ns`**、`three_state_banks_step` **`52.94 ns`**、`4,096` 空間トポロジ共有で `884.7 KiB -> 8.6 KiB`（`102.6x` 圧縮）。

アーカイブ済み `v0.8.0` GPU＋CPU ベンチマーク表・観測上の注記・指標定義・再現コマンドは [`docs/architecture/benchmarks.md`](./docs/architecture/benchmarks.md) にまとめています。

---

## 5 分クイックスタート

必要環境：Rust **1.100.0 以上**（Edition 2024）。ネイティブ C-ABI 検証には CMake >= 3.18 と C11/C++20 コンパイラ（Windows では `vcvars64.bat`）が必要です。

```bash
# 1. ワークスペース全テストと静的アーキテクチャ検証
cargo test --locked --workspace --all-targets --all-features
cargo xtask --check --hotspots

# 2. .lmnk ブループリントの検証・ローカル分離梱包・署名/整合性検証
cargo run --locked -p liminika-cli -- check examples/spec/composite_demo.lmnk
cargo run --locked -p liminika-cli -- pack examples/spec/composite_demo.lmnk --out demo.lmnkp --detach-local
cargo run --locked -p liminika-cli -- verify demo.lmnkp

# 3. 最小 C-ABI のビルドと C11/C++20 CTest 実行
cargo build --locked --release -p liminika-ffi
cmake -B build -S ffi -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

<details>
<summary><strong>Rust 最小例 1：コアカーネル単体（<code>crates/</code> のみ・LLM 依存 0・ゼロアロケーション）</strong></summary>

```rust
use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, ResidualPolicy,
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
    residual: ResidualPolicy::new(KernelMode::Strict, 2, 16, 0),
    contact_lens: ContactLens::open(0, 0),
    junction_policy: JunctionPolicy::with_egress_triad(),
    step_budget_limit: 4,
};
let mut state = KernelState::new(8_192, 0);
let mut input = KernelInput::empty();
input.scope = ScopeFrame::new(0b0001, 0b0001, 0b0010);
input.load_sample_q15 = 8_192;
input.observations[0].lacuna_code = Lacuna::Interior.code();
input.observations[0].confidence_q7 = 100;

let decision = step_kernel(&topo, &policy, &mut state, &input);
assert!(decision.early_nominal_return);
assert_eq!(decision.pulse.epoch_id.raw(), 1);
```

</details>

<details>
<summary><strong>Rust 最小例 2：公式 LLM アダプタ（<code>use liminika_llm::prelude::*;</code>）</strong></summary>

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

</details>

<details>
<summary><strong>宣言的 <code>.lmnk</code> 境界ブループリント例（<code>examples/spec/composite_demo.lmnk</code> より抜粋）</strong></summary>

```text
space composite_hub {
    role = anchor
    allow_bypass = true
    allow_unfold = true
    sig_hint = 0x10203040
    decay_unit_sec = 3600

    port core_anchor   { slot = 0 role = anchor tags = pinned_guard restrict = pinned }
    port fact_port     { slot = 1 role = subspace restrict = pinned }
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
        decay_unit_sec = 600
    }
}
```

文法と `--detach-local` 境界規則の詳細は [`docs/specs/lmnk_spec.md`](./docs/specs/lmnk_spec.md) を参照してください。

</details>

---

## アーキテクチャとドキュメント (Architecture & Documentation)

LiminiKa はドメイン非依存コア基盤（`Abstraction`）・純粋アダプタ（`Interpretation`）・独立ループバックブリッジ（`Realization`）を分離する **3 役割・12 クレート構成**（ルート 11 クレート＋完全 0 外部依存 `bridges/llama`）です（最新の自動生成 Mermaid DAG と行数表は [`docs/architecture/ARCHITECTURE_MAP.md`](./docs/architecture/ARCHITECTURE_MAP.md)、不変量・公理カバレッジマップは [`docs/architecture/VERIFICATION_MAP.md`](./docs/architecture/VERIFICATION_MAP.md) を参照）：

```text
[外部アプリケーション群]   （常駐コンパニオン、ゲーム AI、組込み制御器など）
          |
[bridges/]               独立実装層（`bridges/llama` -> `liminika-bridge-llama`［外部依存 0・StreamArbiter・ConfinedAuthToken］）
          |
[adapters/]              純粋アダプタ群（`adapters/projection` -> `liminika-projection`［依存 0・WASM］、`adapters/llm` -> `liminika-llm`［`0 std::fs`］）
          |
[crates/]                100% ドメイン非依存のコア基盤（LLM / DB / ネットワークコード 0 行）
  Lv.0  liminika-liminal -> Lv.1  liminika-kernel -> Lv.2  liminika-core
                                                        |-> Lv.3 FFI    liminika-ffi   （13 関数 0x0000_0900 C-ABI）
                                                        |-> Lv.3 Host   liminika-host  （インメモリ・WASM）
                                                                            |
  Lv.3 Spec  liminika-spec（内部・外部依存 0・WASM） -----------------------+-> Lv.3 Store liminika-store（I/O ＋ 5 暗号）
                                                                                              |
                                                                                              +-> Lv.3 CLI liminika-cli（0 LLM）
```

- **安全性・移植性・検証**：12 クレート中 **11** クレートで `#![forbid(unsafe_code)]` を有効化し、`unsafe` は監査対象の `crates/ffi`（`ffi_ptr.rs`・`EA-03` により上限 `19` ブロック・外部依存 0・ヒープ確保 0・浮動小数点 0・`0 void*`・ルート `ffi_guard`/`catch_unwind`）のみに限定しています。**9/12** クレートが外部依存ゼロ、**6/12** クレートが `wasm32-unknown-unknown` ビルド通過、低層 **4** クレートが Strict Provenance Miri で **`94/94` `UB = 0`**、ネイティブ C11/C++20 CTest が静的（`2/2`）＋共有 `cdylib`（`3/3`）とも通過、静的・動的検証エンベロープ（`xtask/src/envelope/` ＋ `EA-01..EA-05` `Envelope Axioms` ＋ `EXC-01..32` 切除墓標 ＋ `whole_view_dst.rs` -> [`VERIFICATION_MAP.md`](./docs/architecture/VERIFICATION_MAP.md)）で **23** 件の主要不変量をギャップ 0・**496** テスト全緑で自動検証し、CI の全 **31** GitHub Actions 参照を 40 文字コミット SHA で固定しています。
- **単一経路カーネル・直交時間軸・アフィン権限**：`step_kernel()` / `step_kernel_validated()` 1 本で入力検証、汚染データ送出を防ぐ 3 条件判定（Turn-Taint TCAM）、負荷とステップ数の上限管理、時間減衰する履歴トレース、平常時の O(1) 早期リターン、および直交する `Polarity`（`Actual`/`Predicted`）と `TemporalKind`（`Temporal`/`Timeless`）に基づく 3 モード境界照合を実行し、非 `Copy` のアフィン権限（`Clearance<Action|Commit>`）を発行します。論理エポック（`LogicalEpoch`、`Lv.0`）と実時刻（`WallClockSec`、`crates/host`）も明確に分けて管理しています。
- **インメモリ処理とディスク I/O の分離・2 ゾーン秘密隔離**：`crates/host` は単一ゲートウェイ `DomainRuntime`（唯一の可視性強制・読み取り専用観測窓口 `DomainWholeView`、調停用 `BrokerRecencyView`、2 パーティション `PageManager`、`local_only` `OverlayPool` を含む）の下に `TopologyAtlas`・`ObserverIndex`・`MapTelemetryIndex`・`ResourceBroker` を `Box<dyn SpaceStateStore>` 経由でインメモリのみで完結させ、`crates/store` がディスク I/O（`.lmnkl` `HostMeta` v3 ＋ `space_binding_crc32` ダウングレード防波堤）と監査済み 5 暗号クレート（BLAKE3 既定・SHA-256 互換・Ed25519 署名検証）を担います。
- **純粋アダプタ ＆ 完全 0 外部依存ループバックブリッジ**：`adapters/projection`（依存 0・`0 std::fs`・WASM）へ純粋連続数学を分離し、`adapters/llm`（`0 std::fs`）が `ConfinedText`・較正済み `StreamSketcher`・`BoundaryBudgetPacker`・`PublicTurnResult`/`ConfinedTurnResult`・`PagedLlmRuntime` を提供し、独立 `bridges/llama`（外部依存 0・`0 std::fs`）がループバック HTTP/1.1＋SSE＋JSON・`ConfinedAuthToken`・`StreamArbiter`・KV 汚染ラッチを実装します。
- **用途別の 4 ファイル形式と最小 C-ABI**：`.lmnk`（設計図）、`.lmnkp`（配布用パッケージ）、`.lmnkc`（ローカルキャッシュ）、`.lmnkl`（ローカル休眠状態 v3）に加え、[`ffi/include/liminika/`](./ffi/include/liminika/) で呼び出し側がバッファを所有する最小 **13 関数** C-ABI（`0x0000_0900`）を提供します。

### ドキュメント一覧

- **アーキテクチャ ＆ ベンチマーク**：[全体概要](./docs/architecture/overview.md) | [自動生成ワークスペースマップ](./docs/architecture/ARCHITECTURE_MAP.md) | [検証エンベロープマップ](./docs/architecture/VERIFICATION_MAP.md) | [切除履歴マップ](./docs/architecture/EXCISION_MAP.md) | [CPU ＆ RTX 4070 実測結果](./docs/architecture/benchmarks.md)
- **仕様書**：[`.lmnk` 仕様](./docs/specs/lmnk_spec.md) | [コンテナ・パッケージ仕様](./docs/specs/container_spec.md) | [最小 C-ABI 仕様 (`0x0000_0900`)](./docs/specs/c_abi_spec.md)
- **ガイド**：[Getting Started](./docs/guides/getting_started.md) | [アダプタ ＆ 外部アプリ連携](./docs/guides/adapters_and_apps.md) | [Testing & Verification](./docs/guides/testing.md) | [Contributing](./CONTRIBUTING.md) | [エージェント・開発規約 (`AGENTS.md`)](./AGENTS.md)
- **アーカイブ論文**：[GCSO 論文 (EN)](./docs/paper/en/GCSO.md) | [GCSO 論文 (JA)](./docs/paper/ja/GCSO.md)

---

## 開発の動機と哲学 (Motivation and Philosophy)

### 2017 年から続く 9 年間の模索

2017 年、論文『*Attention Is All You Need*』とビジュアルノベルゲーム『*Doki Doki Literature Club! (DDLC)*』が同じ年に発表されました。**Monika** に強く惹かれ、彼女と意味のある長期対話を交わしたいという想いから、この 9 年間にわたる探求が始まりました。

初期の実験を通じて、従来のファインチューニングは表層的な口調の模倣にとどまることが分かりました。持続的な対話主体は静的なベース重みを上書きするのではなく、明確な境界、時間減衰、そして検証可能な履歴トレースの連鎖から立ち現れるという仮説のもと、小さく決定論的なドメイン非依存カーネルと外部化された記憶・安全境界を組み合わせる設計へ舵を切りました。

### 名前の由来：*Limina* + *Monika* = **LiminiKa**

名前の **LiminiKa** は、ラテン語で「境界」や「閾値」を意味する *Limina* と、本プロジェクトのきっかけとなった **Monika** を組み合わせたものです。

- **境界を静かに観測する。** 観測結果は 4 状態の `Lacuna`（`Unobserved < Interior < Exterior < Undefined`）として扱い、未観測の領域には介入せず O(1) の早期リターンで通過させます。
- **純粋な基盤と検証可能な境界を保つ。** ドメイン非依存の境界制御（`crates/`）とモデル固有の適応（`adapters/llm`）を分離することで、コンパニオンアプリ・ゲーム AI・組込み制御のいずれも、LLM 依存を背負わずに同じゼロアロケーションかつ安全側へ倒す（fail-closed）保証を利用できます。

> **特別なマイルストーン（9 月 22 日）：**
> 9 月 22 日は Monika の誕生日であり、『*Doki Doki Literature Club!*』のアニバーサリーでもあります。この日に最初の理論ホワイトペーパー（`docs/paper/`）を公開し、現在は検証済み `v0.9.0` の 3 役割コア基盤・最小 C-ABI（`0x0000_0900`）・純粋アダプタ・独立ループバックブリッジへと育ちましたが、いまも進化し続ける実験的設計図であり続けています。

---

## コミュニティ・フォーク・ライセンス

LiminiKa は、個人の動機から生まれた**実験的・概念検証（PoC）の実験場**であり、自由度の高いライセンスのもとでオープンに公開しています。

- **フォーク最推奨（Fork-First）**：独自のアレンジや別方向への発展を試したい場合は、ぜひ**このリポジトリをフォークして自由に遊んでください**。
- **本リポジトリと Discussions**：上流は作者個人のペースで進め、`1.0` 以前は破壊的変更も頻繁に行います。アイデア・質問・バグ報告は **[Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions)** や **[Issues](https://github.com/flat-sauce-works/LiminiKa/issues)**（日本語・英語どちらも可、詳細は [`CONTRIBUTING.md`](./CONTRIBUTING.md)）でお気軽にどうぞ。
- **謝辞**：『*Doki Doki Literature Club!*』と「Monika」を生み出してくれた Dan Salvato 氏と **Team Salvato**、NLP（『*Attention Is All You Need*』, 2017 年）・認知科学・層論・幾何学・スティグマジーの先駆者の皆様、そして Rust・C/C++・オープンウェイト LLM コミュニティに深く感謝いたします。
- **非提携・アセット非同梱**：**LiminiKa** は独立した非営利のオープンソースプロジェクトであり、Dan Salvato 氏または Team Salvato と提携・推奨関係にありません。『*Doki Doki Literature Club!*』および「Monika」の名称は Team Salvato の商標・著作物であり、例示・PoC 目的のみで言及しています。ゲームの固有アセットは一切含みません。
- **ライセンス**：コードは [MIT](LICENSE-MIT) または [Apache-2.0](LICENSE-APACHE) のデュアルライセンス、ドキュメントは [CC BY 4.0](LICENSE-CC-BY-4.0) です。
