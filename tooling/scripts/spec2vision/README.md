# Spec2Vision Tooling Scripts

Automation scripts for the current paper benchmark, reruns, and failure summaries.

## Commands

- `bootstrap_task.ps1`: scaffold a task folder under `specs/tasks/`.
- `summarize_failures.ps1`: aggregate failure annotations into markdown.
- `run_phase2_smoke.py`: end-to-end Phase 2 smoke validator over 1-2 paper tasks, verifying replay + artifacts + manifest checksums.
- `run_paper_experiment.py`: canonical 17-task paper runner; reads `research/cv-bench/experiments/paper_experiment.yaml`, prepares pinned datasets, executes the staged primary system plus the paper's single-agent comparators, and writes grouped run bundles plus report inputs.
  - Multi-task commands group resulting run bundles under `artifacts/spec2vision/runs/command-*/`.
- `capture_failure_annotation.py`: append run-level failure annotations into `research/annotations/run_failures.jsonl` using taxonomy categories and artifact evidence refs.
- `summarize_failures.py`: failure taxonomy summarizer.
- `generate_phase2_paper_report.py`: generate markdown/json paper reports from current run bundles with per-condition/per-task/repeat summaries and manifest-delta checks.
- `fetch_pinned_datasets.py`: deterministic idempotent dataset layout materializer for paper-task pinned dataset manifest.
- `setup_qwen_local.py`: local Qwen bootstrap helper for Phase 2 (installs torch/transformers stack, optional model pre-download, optional `.env` upsert).

## LLM Setup

Phase 2 uses centralized LLM execution through `LLMClient` (`qwen`/`glm` via endpoint, `qwen` via local HF).
See `docs/spec2vision/phase2_run_guide.md` for required env vars and end-to-end commands.

The anonymous repository intentionally omits bulky derived result snapshots and side-study exports. Recreate current-paper outputs by rerunning `paper_experiment.yaml` and then regenerating the report from the resulting bundles.

Quick local bootstrap example:

```bash
uv run python tooling/scripts/spec2vision/setup_qwen_local.py --device auto --download-model --write-env .env
```
