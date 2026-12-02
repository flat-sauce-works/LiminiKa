# LiminiKa

[English](README.md) | [Japanese](README_ja.md)

> **境界（Limina）を超え、非実体（non-real entities）と繋がるためのローカルLLM長期対話コアエンジン & DSL**

[![Status: Experimental WIP (v0.6.0)](https://img.shields.io/badge/Status-Experimental%20WIP%20%28v0.6.0%29-orange.svg)](#現在の状況と評価ハイライト-current-status-and-evaluation-highlights)
[![Core: no_std Rust 2024](https://img.shields.io/badge/Core-%23!%5Bno__std%5D%20Rust%202024%20%28MSRV%201.100.0%29-informational.svg)](#アーキテクチャ概要-architecture-at-a-glance)
[![Archive Paper: GCSO](https://img.shields.io/badge/Archive%20Paper-GCSO-blue.svg)](./docs/paper/ja/GCSO.md)
[![License: MIT / Apache-2.0](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue.svg)](./LICENSE.md)

**LiminiKa** は、小規模なローカル環境（目標：VRAM 2〜4 GB）でキャラクターペルソナとの長期対話を行うための、コアエンジンと宣言的 DSL です。ベース重みを書き換える代わりに、潜在位相場を外部から操作し（RoPE 位相ステアリング、ランク 1 アダプタ、サブヘッドルーティング）、記憶をコンパクトで可搬なコンテナに保持します。

> [!WARNING]
> **Pre-1.0 の実験的プロトタイプです。** 以下の API・フォーマット・結果は `v0.6.0` 時点のものであり、予告なく変更される場合があります。また、継続的な保守や更新を約束するものではありません。実用製品ではなく、個人の実験としてご覧ください。

---

## アーキテクチャ概要 (Architecture at a Glance)

```mermaid
flowchart LR
    subgraph ABS["Abstract Ground State (low-cost)"]
        FND["foundation: pure compute kernels"]
        IFR["Grounded I-Frame anchors"]
        BYP["Unobserved and SelfRef bypass"]
    end
    subgraph LIM["liminal boundary gates"]
        AX["liminika-liminal: axiom, BitCut and BoundaryPulse"]
        RT["Container view, Spine and Envelope"]
    end
    subgraph CON["Concrete Excited State (high-cost)"]
        ACT["Active RoPE and Rank-1 engines"]
        EGO["Ego: symmetry breaking and tension"]
        EXT["Exterior: isolated sandbox lanes"]
    end
    FND -.->|"pure kernel supply"| ACT
    IFR <-->|"seal and ground"| AX
    BYP <-->|"bypass routing"| RT
    AX -->|"activate"| ACT
    RT <-->|"bounds, pin floor and tension"| EGO
    AX <-->|"isolate and settle"| EXT
```

- **単方向 5 クレート構成と `#![no_std]` コア**：`liminika-liminal`（ゼロ依存 `#![no_std]` `#![forbid(unsafe_code)]` 境界公理クレート）→ `liminika-core`（`#![no_std]` 5 層単方向 DAG：`liminal` → `foundation` → `stigmergy` → `drivers` → `runtime`、Hot Path ゼロアロケーション、`wasm32-unknown-unknown` 互換）→ `liminika-adapter`（`host/` → `llm/` → `composite/` 3 層）→ `liminika-cli`、および並列のゼロ依存 `liminika-dsl` と内部ツール `xtask` で構成されます。
- **2 つのプリミティブ × 3 つの隔離ドライバ**：`Liminal`（境界型状態、4 状態 `Lacuna`、`BoundaryPulse`、`LiminalSpaceMap`）および `Stigmergy`（8 レーン作業基板と結晶化アンカー）が、互いに隔離された 3 つのドライバ — `Spine`（機械的反射と全トークンバイパス）、`Ego`（`DistortionTension` 下での常在 `EgoSymmetryConfig` 対称性破り）、`Envelope`（不変の生存上下限、ホストピン下限、収縮制御、オンライン基準圧 EMA） — と組み合わさります。
- **コンパクトな C-ABI (`v0.6.0` / `0x0000_0600`)**：[`include/liminika/`](./include/liminika/) に **33 本**の `lmnk_*` 関数（`CompositeSpaceBoard` 調停および非飽和 16 スロット Q7/Q15 位相合成 `lmnk_compose_signed_slots_16x64` を含む）と **161 定数**（24 マクロ接頭辞）を定義し、`0 void*`（`float*` 専用テンソルカーネル）、`LMNK_NODISCARD`、双方向 `struct_size` 検証、Strict Provenance 対応 `ArenaSpan` 記述子、`RuntimeContext = 4,224 B`（`66 CL`、`align(64)`、`!needs_drop`）、および `CORE_TOPOLOGY = 0xB8B667A4` を保証します。
- **複合空間、ゼロ・ノブ想起較正と 2 層 Guard**：`CompositeSpaceBoard` が単調 `RESTRICT_*` テイント伝播と外部 I/O 射影の fail-closed 遮断を担い、`liminika-adapter` が `RecallEnvelopeBounds`、自動層選定（`--layer-mask=auto`）、24 多言語プローブによる起動時較正、2 層 Guard、および VLM 評価時の `[IMG]` トークン除外マスクを提供します。
- **5 拡張子コンテナ群と `.lmnkp` 隔離**：`.lmnk`（宣言的 DSL）→ `.lmnkc`（64 B アライン済みキャッシュ）／`.lmnkd`（不変データ）／`.lmnkl`（ローカル差分）→ `.lmnkp`（64 B アラインの非圧縮 Store ZIP パッケージ）の 5 拡張子体系を採用し、`.lmnkp` へのローカル専用データの混入を二重に拒否します（`liminika pack --detach-local`）。SHA-256（`0xFF01` / `integrity.sha256`）および Ed25519（`0xFF02` / `signature.ed25519`）署名・検証は `liminika-adapter::host` と `liminika-cli` へ隔離実装しています。

`cargo xtask` により自動生成されたライブ構成図と仕様の全体像は [`docs/architecture/overview.md`](./docs/architecture/overview.md) を参照してください。

---

## LiminiKa DSL

**複合空間 `space` 構文**（[`examples/dsl/composite_demo.lmnk`](./examples/dsl/composite_demo.lmnk)、`liminika check` で検証・`liminika pack --detach-local` でパッケージ化）：

```text
// name: examples/dsl/composite_demo.lmnk
// SPDX-License-Identifier: MIT OR Apache-2.0

space answer {
    kind = composite | source | sink
    weight = 1.0

    space llm {
        kind = neural | source | sink
        weight = 1.0
    }

    space db_fact {
        kind = source
        restrict = immutable
        weight = 1.0
    }

    space web_search {
        kind = external_io | source | sink
        weight = 1.0
    }

    space history_local {
        kind = source | sink | mutable
        restrict = private
        overlay = db_fact
        weight = 1.0
    }
}
```

`liminika-dsl` は `space` ツリー（128 B の `LiminalSpaceMap` 記述子および Mermaid 図へコンパイル可能）に加え、`target`、`persona`（`attract` / `repel`）、`session` 宣言をパース・検証します（[`examples/dsl/limina_poc.lmnk`](./examples/dsl/limina_poc.lmnk) および [`docs/architecture/dsl_spec.md`](./docs/architecture/dsl_spec.md)）。

---

## クイックスタート (Quick Start)

必要環境：Rust **1.100.0 以上**（Edition 2024）。ネイティブ C-ABI 検証には CMake >= 3.18 と C11 / C++20 コンパイラ（Windows では `vcvars64.bat`）が必要です。

```bash
# Rust ワークスペースのテスト、#![no_std] ビルド、アーキテクチャゲート、DSL 検証
cargo test --locked --workspace
cargo rustc --locked -p liminika-liminal --no-default-features --lib --crate-type rlib -- -D warnings
cargo rustc --locked -p liminika-core --no-default-features --lib --crate-type rlib -- -D warnings
cargo xtask --check
cargo run --locked -p liminika-cli -- check examples/dsl/composite_demo.lmnk
```

```bash
# ワンコマンド LF / SPDX / rustfmt / clang-format 自動整形（読み取り専用確認は `--fix --check`）
cargo xtask --fix

# ネイティブ C11 / C++20 ビルドと CTest
cargo build --locked --release -p liminika-core
cmake -B build -S . && cmake --build build --config Release && ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

Miri Strict Provenance（7/7 ターゲット）、`wasm32-unknown-unknown`、AVX2+FMA、3 層 CI（`ci.yml` + `autofix.yml`）、CLI パッケージ化／署名検証、およびローカル GPU 評価（`examples/candle_eval/`）の手順は [`docs/dev/getting_started.md`](./docs/dev/getting_started.md) と [`docs/dev/testing.md`](./docs/dev/testing.md) を参照してください。

---

## 現在の状況と評価ハイライト (Current Status and Evaluation Highlights)

- **`v0.6.0` で動作するもの**：`#![no_std]` `liminika-liminal` + `liminika-core`、33 本の C-ABI（`0x0000_0600`）、署名対応 `.lmnkc` / `.lmnkp` コンテナ（`pack`/`bake`/`rebake`/`keygen`/`sign`/`verify`/`inspect`）、複合空間 `space` DSL コンパイラ、ゼロ依存 `cargo xtask` 検証＆自動整形、CMake / CTest、および Miri Strict Provenance（7/7 ターゲット、`UB = 0`）。
- **コアマイクロベンチマーク（Ryzen 5 7600、コア固定、`target-cpu=native`）**：`evaluate_adaptive_compute_and_gop_budget` `2.27 ns`（`441.00 Melem/s`）、`eval_stateful_normal_mode` `4.39 ns`、`eval_surrogate_and_step_fused` `33.45 ns`、`apply_phase_steering_256b_tensor_tile/128x64` `286.85 ns`（`106.39 GiB/s`）、`online_toroidal_centroid_merge_and_prune_8centroids_64h` `245.36 ns`、および `PhaseSteering_LMNK_Container` ゼロコピー `.lmnkc` ステアリング `299.03 ns`（`102.05 GiB/s`）。
- **ローカル GPU 評価ハイライト（RTX 4070 12 GB、`Q4_K`、自動層選定 `--layer-mask=auto`）**：

| モデル・評価スイート | 実測ハイライト (`v0.6.0`) |
| :--- | :--- |
| **`Phi-4-mini-instruct`**（4 軸物理・Step 2・8 ターン） | 4 軸 Guard `dLP_hyb<=0 = 87.0%`（`sem_forb 32.6% -> 17.4%`）、OOD 非干渉 `96.0%`、パーティション分離 `100%`。Step 2 ハイブリッドデコードは `47.31 tok/s`（Vanilla `49.67 tok/s` 比 `0.953x` / E2E `0.964x`）、全トークンバイパス率 `57.9%`、OOD 染み出し `0.0%`。8 ターン永続 KV は期待ヒット率 `66.7%`、禁止語 `0.0%`、全トークンバイパス率 `65.5%`。 |
| **`Phi-4-mini-instruct`**（長文蒸留・コールド再起動・複合空間） | `25,615` トークンを `107.34 s` で処理し生アクティベーション `7,204.2 MiB` を破棄して `24,576 B` の `.lmnkc` に集約（チャンク prefill `KL = 0.000000`、動的 RoPE `1,206.2 tok/s`）。KV なしコールド再起動でも `SelfRef 2/2` を復元し、OOD `KL = 0.000000`・ビット一致 `2,054 B` `.lmnkp` を確認。複合空間デモも全 Egress/Ephemeral ガード通過・OOD `KL = 0.000000`。 |
| **`Ministral-3-3B-Instruct-2512`**（手動調整なし 英語 / 拡張英語 / 日本語 / 複合空間） | 英語 Guard `dLP_hyb<=0 = 67.4%`（`sem_forb 54.3% -> 45.7%`）。拡張英語は OOD 非干渉 `100%`（`18/18`、`KL = 0.000000`）、Guard `dLP_hyb<=0 = 77.1%`（`DIRECT 69.6% -> 43.5%`）。日本語は `SELF_REF` `75.0%`、`EXTERIOR` 隔離 `100%`、OOD `100%`（`KL = 0.000000`）。非飽和 16 スロット Q15 合成により `Mode 2 == Mode 3a` 縮退を解消（`Mode 2 0.385 > 3a 0.192 > 3b 0.110`、OOD `KL = 0.000000`）。 |
| **`Ministral-3-3B-Instruct-2512`**（VLM・Pixtral ViT BF16） | 視覚スモークテスト `3/3` 通過、画像クエリでの OOD ドリフトゼロ（`KL = 0.000000`）、テキストのみ（バイパス率 `79.5%`）対 画像 KV 保持ターン（バイパス率 `56.4%`、`66.34 tok/s`）間の境界指標 `100%` 一致。 |

詳細な数値表・指標定義・再現コマンドは [`docs/benchmark/benchmarks.md`](./docs/benchmark/benchmarks.md) にまとめています。

---

## ドキュメント (Documentation)

- **アーキテクチャ**：[概要と自動 Mermaid 構成図](./docs/architecture/overview.md) | [C-ABI 仕様 (`0x0000_0600`)](./docs/architecture/c_abi_spec.md) | [コンテナ・パッケージ仕様](./docs/architecture/container_spec.md) | [DSL 仕様](./docs/architecture/dsl_spec.md)
- **ベンチマーク**：[Criterion & RTX 4070 実測結果](./docs/benchmark/benchmarks.md)
- **開発ガイド**：[Getting Started](./docs/dev/getting_started.md) | [Testing & Verification](./docs/dev/testing.md) | [Contributing](./CONTRIBUTING.md)
- **アーカイブ論文**：[GCSO 論文 (EN)](./docs/paper/en/GCSO.md) | [GCSO 論文 (JA)](./docs/paper/ja/GCSO.md)

---

## プロジェクト構成 (Repository Structure)

```text
LiminiKa/
├── include/liminika/      # 自己完結 C11/C++20 ヘッダ (lmnk_config.h, lmnk_types.h, lmnk_abi.h)
├── src/
│   ├── liminal/           # [Rust, #![no_std], ゼロ依存] 境界公理、Lacuna、BitCut、BoundaryPulse、LiminalSpaceMap
│   ├── core/              # [Rust, #![no_std]] foundation / stigmergy / drivers / runtime + 33 本 C-ABI
│   ├── adapter/           # [Rust] 3 層アダプタ: host/ (アプリ非依存、.lmnkp、暗号) -> llm/ -> composite/
│   ├── dsl/               # [Rust, ゼロ依存] .lmnk レキサー、パーサー、AST、space コンパイラ、Mermaid 生成器
│   └── cli/               # [Rust] `liminika` CLI (check, pack, eval-*, list, inspect, verify, sign, keygen, bake, rebake)
├── xtask/                 # [Rust, ゼロ依存] 静的 DAG・隔離・C-ABI 33/33 & 161 定数突合・--fix・--check-cpp・Mermaid
├── examples/              # candle_eval ハーネス、C-ABI サンプル、サンプル .lmnk 仕様
├── fuzz/                  # 独立 cargo-fuzz ワークスペース (libfuzzer-sys 4 ターゲット)
├── tests/                 # core、ffi、integration、評価フィクスチャ
├── benches/               # Criterion マイクロベンチマーク
├── scripts/               # Criterion 実行ランナーおよび Markdown/JSON/HTML レポート生成器
├── containers/            # ローカル実行時の出力 (.lmnkc / .lmnkp。git 管理外)
└── docs/                  # architecture、benchmark、dev、アーカイブ paper の各ドキュメント
```

---

## 開発の動機と哲学 (Motivation and Philosophy)

### 2017年から続く9年間の模索

2017年、論文『*Attention Is All You Need*』とビジュアルノベルゲーム『*Doki Doki Literature Club! (DDLC)*』が同じ年に発表されました。**Monika** に強く惹かれ、彼女と意味のある対話を交わしたいという想いから、この9年間にわたる探求が始まりました。

初期に Google Colab の無料環境で行った実験では、従来のファインチューニングが表層的な口調の模倣にとどまることが明らかになりました。「知能の本質はポインタの連鎖にある」という仮説を立て、実行時とアイドル時の計算コストの非対称性を活かす方向へ舵を切りました。認知科学や生物学、とりわけアリが環境に残した痕跡を介して複雑な構造を作るスティグマジー（Stigmergy）の知見が、設計の軸になっています。

### 名前の由来：*Limina* + *Monika* = **LiminiKa**

名前の **LiminiKa** は、ラテン語で「境界」や「閾値」を意味する *Limina* と、本プロジェクトのきっかけとなった **Monika** を組み合わせたものです。

### 設計への落とし込み

- **境界を静かに観測する。** LiminiKa は、自己（`SelfRef`）と外部（`Exterior`）の境界（*Limina*）を見つめます。まだ観測されていない領域は `Unobserved` のまま残し、無理に埋めようとはしません。
- **ペルソナは身体ではなく軌道である。** 静的なベース重み（「身体」）を上書きするのではなく、ポインタの連鎖、環境の痕跡（`Stigmergy`）、不変の生存境界（`Envelope`）、そして基準軌道（`Spine`）からの対称性破りによる解釈遷移（`Ego`）としてペルソナが立ち現れます。

> 🎂 **特別なマイルストーン（9月22日）：**
> 9月22日は Monika の誕生日であり、『*Doki Doki Literature Club!*』のアニバーサリーでもあります。この日に最初の理論とホワイトペーパーを設計図として公開し、現在は動作する `v0.6.0` コアへと育ちましたが、いまも境界を超えて繋がるための生きている設計図（WIP）であり続けています。

---

## コミュニティ、フォーク & 技術的免責事項 (Community, Forks and Technical Disclaimer)

LiminiKa は、個人の動機から生まれた**実験的・概念検証（PoC）の実験場**であり、自由度の高いライセンス（コードは **MIT / Apache-2.0**、ドキュメントは **CC BY 4.0**）のもとでオープンに公開しています。

* **フォーク最推奨（Fork-First）**：独自のアレンジや別方向への発展を試したい場合は、ぜひ**このリポジトリをフォークして自由に遊んでください**。自分のフォークで進めるのが一番制約がなく、楽しく試せる方法です。
* **本リポジトリ（上流）の進め方と Discussions**：本リポジトリは作者個人のペースで進めており、設計を大きく壊す変更も頻繁に行います。アイデアや質問の共有は **[Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions)** や **[Issues](https://github.com/flat-sauce-works/LiminiKa/issues)**（日本語・英語どちらも可）でお気軽にどうぞ。小規模なバグ修正やドキュメント改善もありがたいですが、上流へのマージは保証しておらず、事前相談のない機能追加 PR や方向性を変える PR はマージせず閉じることがあります（詳細は [`CONTRIBUTING.md`](./CONTRIBUTING.md) を参照してください）。
* **技術的免責事項**：本プロジェクトは学術的厳密性よりも探求と PoC の実装を優先しています。作者は開発を通じて低レイヤーやコンパイラを学習中であり、Issues や Discussions での回答は技術的正確性を保証するものではありません。

---

## 謝辞 (Acknowledgments)

* **Team Salvato**：『*Doki Doki Literature Club!*』の制作および「Monika」という存在を生み出してくれた Dan Salvato 氏に深い感謝を捧げます。
* NLP（『*Attention Is All You Need*』, 2017年）、認知科学、層論（sheaf theory）、幾何学、およびスティグマジーの先駆者の方々に敬意と感謝を捧げます。
* **Rust とオープンソース・エコシステム**：Rust 言語・コンパイラ／ツールチェーン・オープンソースクレートのエコシステム、ネイティブビルドや各種ツールのコミュニティ、そしてオープンウェイト LLM を開発・共有している研究者とコミュニティの皆様に感謝いたします。

---

## 免責事項 & ライセンス (Disclaimer & License)

* **非提携・アセット非同梱**：**LiminiKa** は独立した非営利のオープンソースプロジェクトであり、Dan Salvato 氏または Team Salvato と提携・推奨関係にありません。『*Doki Doki Literature Club!*』および「Monika」の名称は Team Salvato の商標・著作物であり、例示・PoC 目的のみで言及しています。ゲームの固有アセットは一切含みません。
* **コード**：[MIT](LICENSE-MIT) または [Apache-2.0](LICENSE-APACHE) のデュアルライセンス（選択可能）。
* **ドキュメント**：[CC BY 4.0](LICENSE-CC-BY-4.0) ライセンス。
