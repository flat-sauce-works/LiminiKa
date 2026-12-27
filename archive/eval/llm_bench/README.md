# Real-LLM Shadow Evaluation Harness

Zero-dependency CPython (`>= 3.10`) benchmark harness and original directionless `.txt` polysemy lane-inversion packs driving the production Rust binary `target/release/examples/shadow_llama_bench.exe`.

## Design Principles

- **Production Execution Only**: Never re-implements `Shadow` mediation, partitioning, tree search, or KV tracking in Python; every turn invokes `shadow_llama_bench.exe` over BOM-free UTF-8 JSON-Lines.
- **Zero External Dependencies**: Uses strictly the Python standard library (`http.client`, `math`, `subprocess`, `json`, `unittest`) with `python -B` (`PYTHONDONTWRITEBYTECODE=1`).
- **Four-Tier Storage Separation**:
  - Local inference binaries and weights stay untracked in `.scratch/tools/` and `apps/liminika/models/`.
  - Raw run logs, NDJSON telemetry, server logs, and diagnostic summaries stay untracked in `.scratch/llm_bench/dev/<run_id>/` or `.scratch/llm_bench/eval/<run_id>/`.
  - Tracked files under `archive/eval/llm_bench/` hold strictly reusable harness modules, original directionless `.txt` packs, and offline unit tests.
- **Strict Clean-Tree Eval Mode**: `--mode eval` fails closed when `git status --porcelain` is non-empty.

## Usage

Run offline unit tests (no GPU or external binary required):

```bash
python -B -m unittest discover -s archive/eval/llm_bench -p "test_*.py" -v
```

Run an exploratory Dev benchmark against locally staged models listed in `.scratch/tools/acquisition_manifest.json`:

```bash
python -B archive/eval/llm_bench/run_bench.py --mode dev
```
