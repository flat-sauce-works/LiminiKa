# Shadow Evaluation & Benchmark Harness (`tools/bench/`)

Zero-dependency CPython (`>= 3.10`) benchmark harness, off-path diagnostic runner, and original directionless `.txt` / JSON scenario suites driving the production Rust binary `target/release/examples/shadow_llama_bench` across Windows, Linux, and macOS.

## Repository Lifecycle (`tools/` vs. `archive/`)

- **`tools/bench/` (`Envelope` layer)**: Active, continuously maintained evaluation harness, scenario packs, and offline unit tests.
- **`archive/`**: Frozen historical records and isolated baseline reproduction artifacts (`archive/fixtures/`, [`archive/eval/benchmarks.md`](../../archive/eval/benchmarks.md), and the isolated `archive/eval/candle_eval/` workspace). Retired suites move into `archive/` only after freezing.

## Design Principles

- **Production Execution Only**: Never re-implements `Shadow` mediation, partitioning, tree search, stream arbitration, retained archive indexing, or KV tracking in Python; every turn invokes `shadow_llama_bench` over BOM-free UTF-8 JSON-Lines (see the [Shadow Guide](../../docs/guides/shadow.md)).
- **Single Rust Environment SSOT**: Resolves `LMNK_*` environment variables and `lmnk.conf` strictly by invoking `shadow_llama_bench --resolve-env` (`--config`, `--home-dir`, `--models-dir`, `--model-path`, `--inference-bin`), using `resolved_paths` solely for local process/file opens and recording only `redacted_view` in `summary.json`. Repository-default fallbacks apply strictly when `origin == "os_default"` and `exists == false` (never escaping an explicit `LMNK_HOME`).
- **Zero External Dependencies**: Uses strictly the Python standard library (`http.client`, `math`, `subprocess`, `json`, `unittest`) with `python -B` (`PYTHONDONTWRITEBYTECODE=1`).
- **Mechanical Tier & Diagnostic Separation**: Enforces `EvaluationTier` (`base_vanilla` vs. `full_stack`) with fail-closed cross-tier merge rejection, keeps Stage 4 `Lacuna::Unobserved` (with positive pressure-contraction control) and `INV-09` KL divergence probes (bounded GPU noise floor `<= 1e-4` nats, non-vacuous `scored_steps == steps_compared`, and prefix-interference sensitivity control) off timed paths under `--mode diag`, always launches `llama-server` with `--no-context-shift` and `--slots`, separates per-track `n_ctx` (`8192` for `ab`/`diag`, `4096` from `track_c_base.json` for `c1`/`c2`, restarting server phases cleanly on `--track all`), runs symmetric 3-stage probe schedules in Track C Tier 1 with `--resume --run-id` and unified driver recovery, and normalizes `error_breakdown` into PII-free static codes while scanning both dictionary keys and values in `audit_pii_free`.
- **Four-Tier Storage Separation & Output Precedence**:
  - Local inference binaries and weights stay untracked in `.scratch/tools/` and `apps/liminika/models/` (or an isolated `LMNK_HOME` / `lmnk.conf` path).
  - Run artifacts (raw logs, NDJSON telemetry, server logs, and `summary.json`) resolve across a strict 3-tier output root precedence without mutating `lmnk.conf` schemas: (1) explicit `--output-dir <path>` -> `<output_dir>/{mode}/{run_id}/` (`output_root_origin = "cli"`), (2) explicit Layer 1 `data_dir` from `shadow_llama_bench --resolve-env` (`LMNK_DATA_DIR`, `lmnk.conf`, or `LMNK_HOME` where `origin != "os_default"`) -> `<data_dir>/bench/{mode}/{run_id}/` (`output_root_origin = "env_data_dir"`), (3) development default -> `.scratch/bench/{mode}/{run_id}/` (`output_root_origin = "repo_scratch_default"`).
  - Output targets inside the repository are restricted strictly to `.scratch/<subdir>` (failing closed on tracked directories, repository root, frozen paths, and control/BiDi characters), existing non-empty `<run_dir>` paths fail closed without `--resume`, and `summary.json` records `driver_sha256` and `output_root_origin` with zero host absolute paths (`audit_pii_free == 0`).
  - Tracked files under `tools/bench/` hold strictly reusable harness modules, original packs, and offline unit tests.
- **Strict Clean-Tree Eval Mode**: `--mode eval` fails closed when `git status --porcelain` is non-empty.

## Usage

Run offline unit tests (no GPU or external binary required; mirrored in CI and `cargo xtask --ci-local --bench`, see [Testing & Verification](../../docs/guides/testing.md)):

```bash
python -B -m unittest discover -s tools/bench -p "test_*.py" -v
```

Run off-path diagnostics (`Lacuna::Unobserved` + `INV-09` `KL = 0.000000` proof):

```bash
python -B tools/bench/run_bench.py --mode diag
```

Run Track A/B exploratory Dev benchmark (or `--track c1` / `--track c2` / `--track all` for Track C-Base; use `--resume --run-id <id>` to resume an interrupted Track C run):

```bash
python -B tools/bench/run_bench.py --mode dev --track ab
```
