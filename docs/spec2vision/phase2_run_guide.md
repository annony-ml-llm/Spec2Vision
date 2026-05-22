# Phase 2 Run Guide

## 1) Configure LLM

Phase 2 routes all role/baseline LLM calls through a single `LLMClient`.

### Optional: one-command local Qwen bootstrap

Use the setup helper to install local HF runtime dependencies and optionally write local `.env` values:

```bash
uv run python tooling/scripts/spec2vision/setup_qwen_local.py --device auto --download-model --write-env .env
```

Common variants:

```bash
# CPU-only install, do not pre-download model
uv run python tooling/scripts/spec2vision/setup_qwen_local.py --device cpu --write-env .env

# Reuse existing torch install and only install transformers stack
uv run python tooling/scripts/spec2vision/setup_qwen_local.py --skip-torch --write-env .env

# Preview commands without executing
uv run python tooling/scripts/spec2vision/setup_qwen_local.py --dry-run --device auto
```

### Option A: Qwen via vLLM OpenAI-compatible endpoint (preferred)

```bash
LLM_PROVIDER=qwen
LLM_MODEL=Qwen/Qwen2.5-Coder-7B-Instruct
LLM_BASE_URL=http://127.0.0.1:8000/v1
LLM_API_KEY=optional-if-endpoint-requires
TEMPERATURE=0.2
TOP_P=0.95
MAX_TOKENS=1024
SEED=42
```

### Option B: Remote OpenAI-compatible endpoint (Qwen)

```bash
LLM_PROVIDER=qwen
LLM_MODEL=your-qwen-model
LLM_BASE_URL=https://your-endpoint.example/v1
LLM_API_KEY=your_endpoint_key_here
TEMPERATURE=0.2
TOP_P=0.95
MAX_TOKENS=1024
SEED=42
```

### Option C: Remote OpenAI-compatible endpoint (GLM)

```bash
LLM_PROVIDER=glm
LLM_MODEL=your-glm-model
LLM_BASE_URL=https://your-endpoint.example/v1
LLM_API_KEY=your_endpoint_key_here
TEMPERATURE=0.2
TOP_P=0.95
MAX_TOKENS=1024
SEED=42
```

### Option D: Qwen local transformers

```bash
LLM_PROVIDER=qwen
LLM_MODEL=Qwen/Qwen2.5-Coder-7B-Instruct
# leave LLM_BASE_URL / LLM_ENDPOINT unset for local HF mode
TEMPERATURE=0.2
TOP_P=0.95
MAX_TOKENS=1024
SEED=42
```

Notes:
- Local mode requires installed `transformers` + `torch`.
- Phase 2 endpoint providers: `qwen`, `glm`.
- `hf_local` transport is currently supported for `qwen` only.
- Keep `LLM_API_KEY` in local `.env` only; do not commit secrets.

## 2) Run One Paper Task (Spec2Vision Pipeline)

```bash
uv run python tooling/scripts/spec2vision/run_phase2_smoke.py --task-limit 1 --task-filter paper-001
```

This executes the full multi-role runtime, persists run artifacts, role transcripts, findings, and failure summaries.

## 3) Run Baselines

Lightweight single-agent baseline:

```bash
uv run python research/runners/coding_agent_runner.py --task-id paper-001 --max-steps 3
```

Contract-spec single-agent baseline:

```bash
uv run python research/runners/coding_agent_spec_aware_runner.py --task-id paper-001 --max-steps 3
```

Source-spec single-agent baseline:

```bash
uv run python research/runners/single_agent_source_spec_runner.py --task-id paper-001 --max-steps 3
```

Full-context internal single-agent control:

```bash
uv run python research/runners/fullspec_single_agent_runner.py --task-id paper-001 --max-steps 3
```

These comparators use the same `LLMClient`, persist canonical findings, and emit `failure_summary.json/.md` plus `run_outcome.json`.

## 4) Run Paper Tables Extraction

```bash
uv run python research/analysis/extract_metrics.py --artifact-root artifacts/spec2vision --output research/analysis/summary_tables.csv
```

Outputs include condition-level and task-level delivery summaries, failure frequencies, time/token tables, and normalized outcomes derived from persisted run bundles.

## 5) Run Full Phase 2 Paper Package (Repeats + Baselines + Report)

```bash
uv run python tooling/scripts/spec2vision/run_paper_experiment.py \
  --config research/cv-bench/experiments/paper_experiment.yaml \
  --artifact-root artifacts/spec2vision \
  --summary-output research/cv-bench/experiments/paper_experiment_run_summary.json
```

Notes:
- Repeat behavior is controlled by `execution.repeats` in `paper_experiment.yaml`.
- Baseline and primary runs share the same run store and artifact root.
- Report generation is integrated unless `--skip-report` is passed.
- If one command executes multiple task IDs, resulting run bundles are grouped
  under `artifacts/spec2vision/runs/command-*/`.

## 6) Regenerate Report From Current Artifact Snapshot Only

```bash
uv run python tooling/scripts/spec2vision/generate_phase2_paper_report.py \
  --config research/cv-bench/experiments/paper_experiment.yaml \
  --artifact-root artifacts/spec2vision \
  --run-summary research/cv-bench/experiments/paper_experiment_run_summary.json \
  --stale-summary research/cv-bench/experiments/paper_experiment_run_summary.json \
  --refresh-run-summary \
  --output-markdown docs/spec2vision/phase2_paper_experiment_report.md \
  --output-json research/cv-bench/experiments/phase2_paper_experiment_report.json
```

The anonymous repository intentionally keeps the rerun code and canonical manifests but does not check in bulky derived experiment outputs or private environment snapshots.
