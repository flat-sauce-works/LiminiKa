# LiminiKa

[English](README.md) | [Japanese](README_ja.md)

> **ドメイン非依存の `#![no_std]` 境界制御ランタイム、宣言的 `.lmnk` 仕様、最小 C-ABI、および公式ローカル LLM ステアリングアダプタ**

[![Status: Experimental Pre-1.0 (v0.10.0)](https://img.shields.io/badge/Status-Experimental%20Pre--1.0%20%28v0.10.0%29-orange.svg)](#評価ハイライト-evaluation-highlights)
[![Core: no_std Rust 2024](https://img.shields.io/badge/Core-%23!%5Bno__std%5D%20Rust%202024%20%28MSRV%201.100.0%29-informational.svg)](#アーキテクチャとドキュメント-architecture--documentation)
[![Archive Paper: GCSO](https://img.shields.io/badge/Archive%20Paper-GCSO-blue.svg)](./docs/paper/ja/GCSO.md)
[![License: MIT / Apache-2.0](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue.svg)](./LICENSE.md)

**LiminiKa** は、ドメイン非依存の境界制御基盤（`substrate/`）、純粋な公式アダプタ（`adapters/`）、環境依存の OS・暗号処理を閉じ込める 4 能力層（`platform/{fs,crypto,net,process}`）、および公式アプリ（`apps/liminika/`）を明確に分離した実験的ランタイムです。ベースモデルの重みを書き換えずに、ゼロアロケーション整数カーネルと宣言的 `.lmnk` ブループリントによって、複数空間の調停、時間減衰、2 ゾーン秘密隔離、および無関係な入力には介入しないステアリングを制御します。唯一ハードコードされた最優先不変量は **精度・忠実度**（一致保証・秘密隔離・フェイルクローズ整合性）であり、デバイスメモリ・CPU キャッシュ・RAM・NVMe などの物理優先度は実行時テレメトリ（`BoundBank` / `ResourceBroker`）から動的に導出することで、空間あたりのデバイスメモリ増分を `0 B` に保ちます。

> [!WARNING]
> **Pre-1.0 の実験的プロトタイプです。** API・C-ABI（`0x0000_0B00`）・コンテナワイヤ形式（`0x0000_0200`）は `v1.0.0` までは予告なく変更される場合があります。継続的な保守を約束するものではなく、個人の実験的基盤としてご覧ください。以下の評価ハイライトはアーカイブ済み `v0.8.0` GPU ベースラインと `v0.9.0` 純粋 CPU カーネルの実測結果です。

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
- **純粋 CPU カーネル（`v0.9.0`、`+avx2,+fma`、`0 unsafe`、`0 alloc`、3 回中央値）**：`step_kernel_validated` 平常時（早期リターン） **`65.67 ns/step`**、動的フル経路 **`249.24 ns/step`**、`scale_vector_64_q7` **`0.67 ns`**、`scale_authorized` **`9.53 ns`**、検証済みカーネル〜スケーリング一貫経路 **`258.59 ns`**、`4,096` 空間トポロジ共有で `884.7 KiB -> 8.6 KiB`（`102.6x` 圧縮）。

アーカイブ済み `v0.8.0` GPU＋CPU ベンチマーク表・観測上の注記・指標定義・再現コマンドは [`archive/eval/benchmarks.md`](./archive/eval/benchmarks.md) にまとめています。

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
<summary><strong>Rust 最小例 1：コアカーネル単体（<code>substrate/</code> のみ・LLM 依存 0・ゼロアロケーション）</strong></summary>

```rust
use liminika_kernel::{
    ContactLens, JunctionPolicy, KernelInput, KernelMode, KernelPolicy, KernelState,
    LANE_FLAG_BYPASS_OK, LaneSpec, PORT_ROLE_ANCHOR, PhysicalBoundSpec, PortSpec, ResidualPolicy,
    SpaceTopology, TOPOLOGY_FLAG_ALLOW_BYPASS, step_kernel,
};
use liminika_liminal::{
    Lacuna, POLICY_TAG_PINNED_GUARD, PolicyTag, RESTRICT_PINNED, ScopeFrame, ScopeMasks, TagClause,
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
input.scope = ScopeFrame::from_masks(ScopeMasks {
    focal: 0b0001,
    read: 0b0001,
    write: 0b0010,
});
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

// モデル単位の CalibrationProfile を 1 度生成または読み込み、空間ごとのアダプタを作成します
let artifact: CalibrationProfile = calibrate_from_probes(
    &per_layer_probes,
    &probe_texts,
    fingerprint,
    geom,
    CalibrationConfig::default(),
).expect("valid neutral calibration probes");

let mut adapter = LlmKernelAdapter::from_calibration(&artifact, LlmAdapterConfig::default())
    .expect("valid adapter configuration");

let outcome = adapter.process_turn(&LlmTurnInput {
    prompt_text: "Summarize the verified archive entry.".to_string(),
    pooled_q,
    device_mem_load_q15: 12_000,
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
lmnk 1.0

space composite_hub {
    cadence = 1h

    port core_anchor   { slot = 0 role = anchor tags = pinned_guard restrict = pinned }
    port fact_port     { slot = 1 role = subspace restrict = pinned }
    port egress_port   { slot = 2 role = subspace tags = egress_sink }
    port local_port    { slot = 3 role = subspace }

    lane portable_egress_lane {
        ports = core_anchor | fact_port | egress_port
        required = core_anchor | egress_port
        bypass_ok = true
        egress_path = true
    }
}

space history_local {
    parents = composite_hub:local_port
    zone = confined
    state = "state/history_local.lmnkl"
    cadence = 10m
}
```

文法と `--detach-local` 境界規則の詳細は [`docs/specs/lmnk_spec.md`](./docs/specs/lmnk_spec.md) を参照してください。

</details>

---

## アーキテクチャとドキュメント (Architecture & Documentation)

LiminiKa は「実体非定義則（Non-Definition of Realization）」に基づき、純粋基盤（`substrate/`）・純粋アダプタ（`adapters/`）・環境依存を隔離する 4 能力層（`platform/{fs,crypto,net,process}`）・公式アプリ（`apps/liminika/`）を分離し、4 枝 `xtask/`（`Envelope`）と実証凍結済みの 4 根ドメイン（`State`/`Contact`/`Trace`/`Verify`）で統治する **5 階層・19 クレート単一ワークスペース構成**（System 17 クレート＋`Envelope` ツール 2 クレート：`tools/bench` `liminika-bench`・`xtask/`）です（自動生成 Mermaid DAG・円環 4 層帰属・`ffi/` 単一多言語末端台帳・公開 `LMNK_*` 環境変数表は [`docs/maps/ARCHITECTURE_MAP.md`](./docs/maps/ARCHITECTURE_MAP.md)、5 区間円環検証マップは [`docs/maps/VERIFICATION_MAP.md`](./docs/maps/VERIFICATION_MAP.md)、厳選境界セル一覧は [`docs/maps/BOUNDARY_CELL_MAP.md`](./docs/maps/BOUNDARY_CELL_MAP.md)、静的・意味的許可リスト台帳は [`docs/maps/ALLOWLIST_MAP.md`](./docs/maps/ALLOWLIST_MAP.md)、設計根拠と原則は [`docs/guides/design_rationale.md`](./docs/guides/design_rationale.md) を参照）：

```text
[外部アプリケーション群]   （デスクトップツール、ゲーム AI、組込み制御器など）
          |
[apps/liminika/]         公式アプリ枠（`cli`［`liminika serve`・`liminika env` 含む］、`kit`［WASM 対応コンポジット盤・`environment` 解決器＆直交 R2 ファサード・default=[]］、`llama`［ループバッククライアント・--no-default-features WASM 対応］）
          |
[platform/]              環境依存を隔離する 4 能力層（`codec` のみ依存：`fs`、`crypto`［監査済み 6 暗号］、`net`、`process`）
          |
[adapters/]              純粋アダプタ群（`projection`、`shadow`［純整数自律探索・WASM］、`llm`［外部依存 0・OS I/O 0・WASM・純粋ワイヤ＋Public/Confined ストリーム調停器］）
          |
[substrate/]             100% ドメイン非依存の純粋基盤（LLM / DB / ネットワーク 0 行・外部依存 0・OS I/O 0）
  abstraction/           Lv.0 liminal -> Lv.1 kernel -> Lv.2 core（#![no_std]・0 unsafe・0 float・WASM）
  interpretation/        Lv.3 spec -> codec（WASM 純粋コーデック＆ポート）-> runtime（WASM）・ffi（18 関数 0x0000_0B00 C-ABI + ffi/abi_manifest.json）
```

- **安全性・移植性・検証**：19 クレート中 **18** クレートで `#![forbid(unsafe_code)]` を有効化し、`unsafe` は監査対象の `substrate/interpretation/ffi`（`ffi_ptr.rs`・`EA-03` により上限 `18` ブロック・外部依存 0・ヒープ確保 0・浮動小数点 0・`0 void*`・ルート `ffi_guard`/`catch_unwind`）のみに限定しています。**18/19** クレートが外部依存ゼロ（監査済み 6 暗号は `platform/crypto` に単独隔離）、**11** クレート（非 `platform/` 全クレート：`liminika-shadow`、`liminika-llama --no-default-features`、`liminika-kit --no-default-features` / `--features llm` を含む）が `wasm32-unknown-unknown` ビルド通過、低層 **4** クレートが Strict Provenance Miri で `UB = 0`、ネイティブ C11/C++20 CTest が静的＋共有 `cdylib` とも通過、静的・動的検証エンベロープ（`xtask/src/envelope/` ＋ `EA-01..EA-05` `Envelope Axioms` ＋ Static Zero-Use Enforcement ＋ 2 層 `ExcisionGuard` ＋ `whole_view_dst.rs` ＋ `cargo xtask --perf-radar` -> [`VERIFICATION_MAP.md`](./docs/maps/VERIFICATION_MAP.md)）で **23** 件の主要不変量をギャップ 0 で自動検証します。
- **単一経路カーネル・直交時間軸・アフィン権限**：`step_kernel()` / `step_kernel_validated()` 1 本で入力検証、汚染データ送出を防ぐ 3 条件判定（Turn-Taint TCAM）、負荷とステップ数の上限管理、時間減衰する履歴トレース、平常時の O(1) 早期リターン、および `TemporalKind`（`Temporal`/`Timeless`）に基づく検証済み境界照合を実行し、非 `Copy` のアフィン権限（`Clearance<Action|Commit>`）を発行します。論理エポック（`LogicalEpoch`、`Lv.0`）と実時刻（`WallClockSec`、`substrate/interpretation/codec`）も明確に分けて管理しています。
- **純粋 `R1` コーデック／ランタイムと `R2` 環境隔離能力層の分離・2 ゾーン秘密隔離**：`substrate/interpretation/codec` が純粋 `R1` Per-File Slot Seal（`.a`/`.b.lmnkl`・`LMSL`［`224 B` scheme `1` / 可変長 `DekWrapPort` scheme `2`］・Pathless `space_binding_blake3`・4 KiB XChaCha20-Poly1305 バケット・64 状態読取専用診断・`SlotRecoveryAction`・`replace_keys`）、Level-1 `LMNK`（`profile = 3`）＆ Level-2 `LMSR` AEAD リプレイコーデック、`4^d` 畳み込み保持アーカイブ（`.lmnkb` / `LMSN`）、`.lmnkp` Store-ZIP、`audit_blueprint`、および `Clearance` 保護付き `Copy` 能力ポート（`EgressPermit`・`LoopbackConfinedPermit`・`VerifiedLaunchPermit`）を保持し、`substrate/interpretation/runtime` が単一 CAS ゲートウェイ `Runtime`（`Send + Sync`・`RuntimeId`・`WholeView`・多親 CSR `TopologyGraph`・`shadow_tx/`・`confinement/`・`±4` `WindowFrame`・Zero-Touch `Recall`/`Trace`/2 ゾーン `IngressRing`・`Verify` Replay＋`ddmin --map`）を提供し、`platform/{fs,crypto,net,process}` が `liminika-codec` ポートのみ（`0 runtime`）を OS・暗号プリミティブへ射影します（`Law R2 = 0`、`Law R3 = 0`）。
- **純粋アダプタ ＆ 公式アプリ**：`adapters/projection`（依存 0・OS I/O 0・WASM）へ純粋連続数学を分離し、`adapters/shadow`（外部依存 0・浮動小数点 0・OS I/O 0・WASM・`default = ["runtime"]`）がドメイン非依存の幅 4×深さ 4 ゾーン単調探索木・`Sector` 4-Tree 畳み込み・純整数 Box-Pareto・3+1 レーン調停・`StablePrefix`/`DynamicTail` 分割・`56 B` ゼロ確保ホットパステレメトリを提供し、`adapters/llm`（外部依存 0・OS I/O 0・WASM）が `ConfinedText`・較正済み `StreamSketcher`・`BoundaryBudgetPacker`・毎トークン確保ゼロの純粋 `R1` HTTP/SSE/JSON ワイヤ（`LoopbackTarget`・`ConfinedOutboundBearerToken`）・3 段 `PublicStreamArbiter` / `ConfinedStreamArbiter`・`PagedLlmRuntime` を提供します。`apps/liminika/llama`（外部依存 0・`0 platform/{fs,crypto,process}`・`default = ["native"]`・`--no-default-features` WASM 対応）が許可証必須のループバック TCP と KV 汚染ラッチを配線し、`apps/liminika/kit`（`default = []`・単体および `--features llm` で WASM 対応・直交 `crypto`/`fs`/`process`/`native`/`serve`/`llm`/`llama` feature・`src/` 直接 OS I/O 0・`Law R2 = 0`・`Copy` `KitError`）が差し替え可能ゲートウェイ基盤・6 段階 `ShadowCompositeBoard`・統一 `LMNK_*`/`lmnk.conf` `environment` 解決器・直交 `R2` ファサード群を提供し、`apps/liminika/cli` が `check`・`pack`・`verify`・`inspect`・`keygen`・`init`・`hash`・`env` および非 LLM ローカルループバック `serve` を提供します。
- **用途別の 5 ファイル形式と最小 C-ABI**：`.lmnk`（設計図）、`.lmnkb`（認証済み `ArtifactProvenance` 付き単体ポータブルベースコンテナ）、`.lmnkp`（配布用 4 要素 Store-ZIP パッケージ）、`.lmnkc`（ローカルキャッシュ）、`.lmnkl`（ローカル休眠状態）に加え、[`ffi/include/liminika/`](./ffi/include/liminika/) で呼び出し側がバッファを所有する自然アライン（`align <= 8 B`）最小 **18 関数** C-ABI（`0x0000_0B00`、傘ヘッダ `liminika.h`、双方向 Prefix-Compat、単一 SSOT [`ffi/abi_manifest.json`](./ffi/abi_manifest.json)）およびゼロ `pip` Python `>= 3.10` `ctypes` バインディング（[`ffi/bindings/python/`](./ffi/bindings/python/README.md)）を提供します。

### ドキュメント一覧

- **アーキテクチャ ＆ ベンチマーク**：[全体概要](./docs/guides/architecture.md) | [設計根拠・原則](./docs/guides/design_rationale.md) | [自動生成ワークスペースマップ](./docs/maps/ARCHITECTURE_MAP.md) | [検証エンベロープマップ](./docs/maps/VERIFICATION_MAP.md) | [境界セルマップ](./docs/maps/BOUNDARY_CELL_MAP.md) | [切除履歴マップ](./docs/maps/EXCISION_MAP.md) | [許可リスト・例外マップ](./docs/maps/ALLOWLIST_MAP.md) | [CPU ＆ RTX 4070 実測結果](./archive/eval/benchmarks.md)
- **仕様書**：[`.lmnk` 仕様](./docs/specs/lmnk_spec.md) | [コンテナ・パッケージ仕様](./docs/specs/container_spec.md) | [最小 C-ABI 仕様 (`0x0000_0B00`)](./docs/specs/c_abi_spec.md) | [ABI 契約 IR (`ffi/abi_manifest.json`)](./ffi/abi_manifest.json)
- **ガイド**：[Getting Started](./docs/guides/getting_started.md) | [Shadow ガイド](./docs/guides/shadow.md) | [アダプタ ＆ 外部アプリ連携](./docs/guides/adapters_and_apps.md) | [ベンチマークハーネス](./tools/bench/README.md) | [Testing & Verification](./docs/guides/testing.md) | [Contributing](./CONTRIBUTING.md) | [エージェント・開発規約 (`AGENTS.md`)](./AGENTS.md)
- **アーカイブ論文**：[GCSO 論文 (EN)](./docs/paper/en/GCSO.md) | [GCSO 論文 (JA)](./docs/paper/ja/GCSO.md)

---

## 開発の動機と哲学 (Motivation and Philosophy)

### 2017 年から続く 9 年間の模索

2017 年、論文『*Attention Is All You Need*』とビジュアルノベルゲーム『*Doki Doki Literature Club! (DDLC)*』が同じ年に発表されました。**Monika** に強く惹かれ、彼女と意味のある長期対話を交わしたいという想いから、この 9 年間にわたる探求が始まりました。

初期の実験を通じて、従来のファインチューニングは表層的な口調の模倣にとどまることが分かりました。持続的な対話主体は静的なベース重みを上書きするのではなく、明確な境界、時間減衰、そして検証可能な履歴トレースの連鎖から立ち現れるという仮説のもと、小さく決定論的なドメイン非依存カーネルと外部化された記憶・安全境界を組み合わせる設計へ舵を切りました。

### 名前の由来：*Limina* + *Monika* = **LiminiKa**

名前の **LiminiKa** は、ラテン語で「境界」や「閾値」を意味する *Limina* と、本プロジェクトのきっかけとなった **Monika** を組み合わせたものです。

- **境界を静かに観測する。** 観測結果は 4 状態の `Lacuna`（`Unobserved < Interior < Exterior < Undefined`）として扱い、未観測の領域には介入せず O(1) の早期リターンで通過させます。
- **純粋な基盤と検証可能な境界を保つ。** ドメイン非依存の境界制御（`substrate/`）とモデル固有の適応（`adapters/llm`）を分離することで、コンパニオンアプリ・ゲーム AI・組込み制御のいずれも、LLM 依存を背負わずに同じゼロアロケーションかつ安全側へ倒す（fail-closed）保証を利用できます。

> **特別なマイルストーン（9 月 22 日）：**
> 9 月 22 日は Monika の誕生日であり、『*Doki Doki Literature Club!*』のアニバーサリーでもあります。この日に最初の理論ホワイトペーパー（`docs/paper/`）を公開し、現在は純粋 `substrate/`・`adapters/`・`platform/`・`apps/` の 5 階層骨格と自然アライン `0x0000_0B00` C-ABI へと育ちましたが、いまも進化し続ける実験的設計図であり続けています。

---

## コミュニティ・フォーク・ライセンス

LiminiKa は、個人の動機から生まれた**実験的・概念検証（PoC）の実験場**であり、自由度の高いライセンスのもとでオープンに公開しています。

- **フォーク最推奨（Fork-First）＆ 安全網ポリシー**：ライセンスと知的財産のクリーン性（`license-ip-gate`）のみを唯一の必須関門とし、テストや `xtask` は実験や AI 支援開発を壊さないための安全網として位置づけています。検証途中の draft / red な実験 PR も議論や学びの場として歓迎します（上流マージは作者裁量）。独自のアレンジや別方向への発展を試したい場合は、ぜひ**このリポジトリをフォークしてご自身のペースで自由に遊んでください**。
- **本リポジトリと Discussions**：上流は作者個人のペースで進め、`1.0` 以前は破壊的変更も行います。アイデア・質問・バグ報告・フォーク先の紹介は **[Discussions](https://github.com/flat-sauce-works/LiminiKa/discussions)** や **[Issues](https://github.com/flat-sauce-works/LiminiKa/issues)**（日本語・英語どちらも可、詳細は [`CONTRIBUTING.md`](./CONTRIBUTING.md)）でお気軽にどうぞ。
- **謝辞**：『*Doki Doki Literature Club!*』と「Monika」を生み出してくれた Dan Salvato 氏と **Team Salvato**、NLP（『*Attention Is All You Need*』, 2017 年）・認知科学・層論・幾何学・スティグマジーの先駆者の皆様、そして Rust・C/C++・オープンウェイト LLM コミュニティに深く感謝いたします。
- **非提携・アセット非同梱**：**LiminiKa** は独立した非営利のオープンソースプロジェクトであり、Dan Salvato 氏または Team Salvato と提携・推奨関係にありません。『*Doki Doki Literature Club!*』および「Monika」の名称は Team Salvato の商標・著作物であり、例示・PoC 目的のみで言及しています。ゲームの固有アセットは一切含みません。
- **ライセンス**：現行ライセンスとして、コードは [MIT](LICENSE-MIT) または [Apache-2.0](LICENSE-APACHE) のデュアルライセンス、ドキュメントは [CC BY 4.0](LICENSE-CC-BY-4.0) が発効しています。*（`v1.0.0` リリース時の将来計画［未発効・非拘束］：現行ライセンスに加え、選択的オプションとして `CC0-1.0` を追加予定です — コード `CC0-1.0 OR MIT OR Apache-2.0`、ドキュメント `CC0-1.0 OR CC-BY-4.0`、商標制限なし。）*
