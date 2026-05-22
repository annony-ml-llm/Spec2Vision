# Spec2Vision

Spec2Vision is a specification-first framework for generating and evaluating computer vision solution bundles with a deterministic multi-agent runtime.

This anonymous repository keeps the runnable code, frozen benchmark manifests, and task specifications. Bulky derived run bundles, tables, and report snapshots are intentionally omitted and should be regenerated locally.

## What This Repository Reproduces

This repository is the code artifact for the current Spec2Vision paper benchmark.

- The canonical experiment is defined in `research/cv-bench/experiments/paper_experiment.yaml`.
- The benchmark uses 17 frozen CV task specifications from `specs/tasks/paper/`.
- The current experiment grid contains 10 conditions:
  - 6 Spec2Vision conditions (the main system plus mechanism ablations)
  - 4 single-agent comparator conditions
- The canonical manifest configures 5 repeats per task-condition cell.
- Derived summaries are regenerated from local run bundles rather than stored in version control.

## Current Scope

- Frozen CV-Spec schema and validators at `cv-spec/v0.1`.
- FastAPI service for spec validation, run creation, run inspection, and evaluation retrieval.
- Deterministic runtime with explicit roles: `architect`, `generator`, `data_validator`, `tester`, `critic`, `verification_meta`.
- Paper benchmark manifest at `research/cv-bench/experiments/paper_experiment.yaml`.
- Seventeen paper tasks in `specs/tasks/paper/`.
- Ten benchmark conditions defined by the current paper manifest:
  - six Spec2Vision conditions (main system plus mechanism ablations)
  - four single-agent comparator runners
- Failure taxonomy, annotation capture, metrics extraction, and report/table regeneration code.

## Repository Layout

- `apps/`: deployable services for the API and multi-agent runtime.
- `packages/python/`: shared contracts, schema, context assembly, verifier, and benchmark libraries.
- `platform/`: pinned dataset manifests and evaluation scaffolding.
- `research/cv-bench/`: experiment manifests, failure taxonomy, and benchmark-facing research assets.
- `research/runners/`: comparator runners used by the paper bundle.
- `research/analysis/`: rerunnable analysis code and tests.
- `specs/`: frozen schema, reusable templates, and task definitions.
- `tooling/scripts/spec2vision/`: task bootstrap, dataset materialization, experiment orchestration, report regeneration, and failure tooling.
- `docs/spec2vision/`: architecture notes, spec-language contract, and the Phase 2 run guide.

## Environment

- Python 3.13
- `uv`
- An LLM backend configured through the environment variables documented in `docs/spec2vision/phase2_run_guide.md`

## Setup

1. Create a Python 3.13 environment and install the workspace from the repository root with your normal `uv` workflow.
2. Run the standard quality gate:

```bash
uv run poe check
```

3. Optional targeted tests:

```bash
uv run pytest tooling/scripts/spec2vision/tests/test_run_phase2_smoke.py
uv run pytest research/runners/tests/test_baseline_runners_smoke.py
uv run pytest research/analysis/tests
```

## Run The API

Start the API locally:

```bash
uv run uvicorn spec2vision_api.main:app --reload
```

Health check:

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{"status":"ok","service":"spec2vision-api"}
```

## Run One Spec2Vision Task

Execute one paper task through the staged multi-role runtime and verify replay plus artifact manifests:

```bash
uv run python tooling/scripts/spec2vision/run_phase2_smoke.py --task-limit 1 --task-filter paper-001
```

This persists the run bundle under `artifacts/spec2vision/`, including role traces, findings, manifests, and failure summaries.

## Run Comparator Baselines

The current paper manifest uses these four comparator runners:

```bash
uv run python research/runners/coding_agent_runner.py --task-id paper-001 --max-steps 3
uv run python research/runners/coding_agent_spec_aware_runner.py --task-id paper-001 --max-steps 3
uv run python research/runners/single_agent_source_spec_runner.py --task-id paper-001 --max-steps 3
uv run python research/runners/fullspec_single_agent_runner.py --task-id paper-001 --max-steps 3
```

`research/runners/naive_prompt_runner.py` is still available as an auxiliary one-shot floor, but it is not part of the canonical paper manifest unless you add it explicitly.

## Run The Full Paper Benchmark

Launch the canonical 17-task paper bundle defined by `paper_experiment.yaml`:

```bash
uv run python tooling/scripts/spec2vision/run_paper_experiment.py \
  --config research/cv-bench/experiments/paper_experiment.yaml \
  --artifact-root artifacts/spec2vision \
  --summary-output research/cv-bench/experiments/paper_experiment_run_summary.json
```

This command materializes the pinned datasets when needed, executes the Spec2Vision conditions plus comparator runners, and stages grouped run bundles under `artifacts/spec2vision/runs/command-*/`.

## Regenerate Tables And Reports

Extract summary tables from local run bundles:

```bash
uv run python research/analysis/extract_metrics.py \
  --artifact-root artifacts/spec2vision \
  --output research/analysis/summary_tables.csv
```

Regenerate the paper-facing report from the current artifact snapshot:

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

Generated analysis tables and report snapshots are intentionally omitted from the anonymous repository. Recreate them from fresh local run bundles.

## Materialize The Pinned Datasets

```bash
uv run python tooling/scripts/spec2vision/fetch_pinned_datasets.py
```

Reference manifest:
- `platform/cv-data/manifests/paper_datasets.yaml`

## Key References

- `project_description.md`
- `docs/spec2vision/architecture.md`
- `docs/spec2vision/spec-language.md`
- `docs/spec2vision/phase2_run_guide.md`
- `research/cv-bench/experiments/paper_experiment.yaml`
