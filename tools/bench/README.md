# Shadow Evaluation & Benchmark Harness (`tools/bench/`)

Standalone zero-external-dependency Rust `Envelope` benchmark crate (`liminika-bench`, `#![forbid(unsafe_code)]`), off-path diagnostic runner, and original directionless `.txt` / JSON scenario suites driving `liminika-kit` directly in-process (zero IPC, zero Python) across Windows, Linux, and macOS.

## Repository Lifecycle (`tools/` vs. `archive/`)

- **`tools/bench/` (`Envelope` layer)**: Active, continuously maintained Rust benchmark CLI (`liminika-bench`), scenario packs (`packs/`), and offline + deterministic mock-HTTP integration tests (`tests/`).
- **`archive/`**: Frozen historical records and isolated baseline reproduction artifacts (`archive/fixtures/`, [`archive/eval/benchmarks.md`](../../archive/eval/benchmarks.md), and the isolated `archive/eval/candle_eval/` workspace). Retired suites move into `archive/` only after freezing.

## Design Principles

- **Direct In-Process Execution (Zero IPC)**: Never duplicates `Shadow` mediation, partitioning, tree search, stream arbitration, retained archive indexing, or KV tracking; `liminika-bench` invokes official `liminika-kit` and `liminika-llama` APIs directly in-process (see the [Shadow Guide](../../docs/guides/shadow.md)).
- **Single Rust Environment SSOT**: Resolves `LMNK_*` environment variables and `lmnk.conf` directly via `liminika-kit::environment` (`--config`, `--home-dir`, `--data-dir`, `--state-dir`, `--models-dir`, `--model-path`, `--inference-bin`), using `resolved_paths` solely for local process/file opens and recording only `redacted_view` in `summary.json`. Repository-default fallbacks apply strictly when `origin == "os_default"` and `exists == false` (never escaping an explicit `LMNK_HOME`).
- **Zero External Dependencies**: Uses strictly Rust `std` plus internal workspace crates (`0` external crates in `Cargo.lock`).
- **Mechanical Tier & Diagnostic Separation**: Enforces `EvaluationTier` (`base_vanilla` vs. `full_stack`) with fail-closed cross-tier merge rejection, keeps Stage 4 `Lacuna::Unobserved` (with positive pressure-contraction control) and `INV-09` KL divergence probes (bounded GPU noise floor `<= 1e-4` nats, non-vacuous `scored_steps == steps_compared`, and prefix-interference sensitivity control) off timed paths under `--mode diag`, always launches managed sidecars with `--no-context-shift` and `--slots`, separates per-track `n_ctx` (`8192` for `ab`/`diag`, `4096` from `track_c_base.json` for `c1`/`c2`, restarting managed server phases cleanly on `--track all`; under external `--endpoint`, merges into one phase, reflects observed `/props` `n_ctx` or `null` when unobserved, and rejects explicit `--ctx-size` mismatches fail-closed), runs symmetric 3-stage probe schedules in Track C Tier 1 with `--resume --run-id` and atomic NDJSON checkpoints headed by fail-closed `checkpoint_meta` verification (`seed`, `temperature_milli`, `max_tokens`, `ctx_size`, `flush_every_turns`, `model_alias`, `schedule_len`, `system_prompt_sha256`), records `PublicRetainedStatsSnapshot`, and normalizes `error_breakdown` into PII-free static codes while scanning both object keys and values in `audit_pii_free`.
- **Four-Tier Storage Separation & Output Precedence**:
  - Local inference binaries and weights stay untracked in `.scratch/tools/` and `apps/liminika/models/` (or an isolated `LMNK_HOME` / `lmnk.conf` path).
  - Run artifacts (raw turns, NDJSON telemetry, server logs, and `summary.json`) resolve across a strict 3-tier output root precedence without mutating `lmnk.conf` schemas: (1) explicit `--output-dir <path>` -> `<output_dir>/{mode}/{run_id}/` (`output_root_origin = "cli"`), (2) explicit Layer 1 `data_dir` from `liminika-kit::environment` (`LMNK_DATA_DIR`, `lmnk.conf`, or `LMNK_HOME` where `origin != "os_default"`) -> `<data_dir>/bench/{mode}/{run_id}/` (`output_root_origin = "env_data_dir"`), (3) development default -> `.scratch/bench/{mode}/{run_id}/` (`output_root_origin = "repo_scratch_default"`).
  - Output targets inside the repository are restricted strictly to `.scratch/<subdir>` (failing closed on tracked directories, repository root, frozen paths, and control/BiDi characters), existing non-empty `<run_dir>` paths fail closed without `--resume`, and `summary.json` records `output_root_origin` and `git_commit`/`git_dirty` with zero host absolute paths (`audit_pii_free == 0`).
  - Tracked files under `tools/bench/` hold strictly reusable Rust harness sources, original scenario packs, and offline/mock-HTTP tests.
- **Strict Clean-Tree Eval Mode**: `--mode eval` fails closed when `git status --porcelain` is non-empty.

## Usage

Run offline + mock-HTTP unit/integration tests (no GPU or external binary required; mirrored in 3-OS CI and `cargo xtask --ci-local --bench`, see [Testing & Verification](../../docs/guides/testing.md)):

```bash
cargo test --locked -p liminika-bench --all-targets
cargo test --locked --release -p liminika-bench --all-targets
cargo run --locked -p liminika-bench -- validate-packs
```

Inspect live runner flags:

```bash
cargo run --locked -p liminika-bench -- run --help
```

Run off-path diagnostics (`Lacuna::Unobserved` + `INV-09` `KL = 0.000000` proof):

```bash
cargo run --locked --release -p liminika-bench -- run --mode diag
```

Run Track A/B exploratory Dev benchmark (or `--track c1` / `--track c2` / `--track all` for Track C-Base; use `--resume --run-id <id>` to resume an interrupted Track C run):

```bash
cargo run --locked --release -p liminika-bench -- run --mode dev --track ab
```
