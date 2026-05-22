# Project Description - Spec2Vision

This document is the current architecture and scope contract for the repository. It is intentionally descriptive rather than aspirational.

## Mission

Spec2Vision studies whether formal CV specifications and structured multi-agent workflows improve the reliability of AI-generated computer vision systems.

## Research Claim

The repository is organized around one core claim:

- a frozen CV-Spec contract can make task intent explicit,
- staged role separation can make generation and verification easier to audit,
- and reproducible run bundles can support benchmark-level comparison against simpler single-agent baselines.

## Canonical System Contract

The live system has six cooperating runtime roles:

- `architect`
- `generator`
- `data_validator`
- `tester`
- `critic`
- `verification_meta`

The runtime is exposed through:

- `apps/spec2vision-api/` for spec validation and run lifecycle endpoints
- `apps/spec2vision-agent-runtime/` for deterministic orchestration, role execution, and artifact persistence

Shared contracts and validators live under `packages/python/spec2vision-*`.

## Repository Contract

The maintained repository surfaces are:

- `README.md`: top-level orientation and rerun entry points.
- `project_description.md`: architecture and scope contract.
- `pyproject.toml`: workspace, dependency, and quality-task metadata.
- `spec2vision.toml`: runtime defaults and artifact paths.
- `apps/`: API and runtime services.
- `packages/python/spec2vision-*/`: schema, contracts, context assembly, verifier, and benchmark libraries.
- `platform/cv-data/`: pinned dataset manifests and deterministic dataset layout inputs.
- `platform/evaluation/`: evaluation scaffolding and shared report/metric assets.
- `research/cv-bench/`: experiment manifests, failure taxonomy, and failure-dataset support files.
- `research/runners/`: comparator runners used by the paper benchmark.
- `research/analysis/`: rerunnable analysis code and tests.
- `specs/schema/`: machine-readable frozen schema artifacts.
- `specs/templates/`: reusable task and evaluation templates.
- `specs/tasks/paper/`: the current paper task bundle.
- `tooling/scripts/spec2vision/`: benchmark orchestration, dataset materialization, failure capture, and report regeneration.
- `docs/spec2vision/`: architecture notes, spec-language contract, and rerun guidance.

## Benchmark Contract

The source of truth for the current benchmark is `research/cv-bench/experiments/paper_experiment.yaml`.

That manifest defines:

- the 17 paper tasks from `specs/tasks/paper/catalog.yaml`
- the primary Spec2Vision runtime entrypoint
- the repeat policy and seed policy
- the pinned dataset manifest
- the analysis and report regeneration entrypoints
- the comparator runner set used by the current paper bundle

The current condition grid is:

- 6 Spec2Vision conditions: the main system plus mechanism ablations
- 4 single-agent comparators:
  - `coding_agent_runner.py`
  - `coding_agent_spec_aware_runner.py`
  - `single_agent_source_spec_runner.py`
  - `fullspec_single_agent_runner.py`

`naive_prompt_runner.py` is kept as an auxiliary baseline implementation, but it is not part of the canonical paper manifest unless explicitly added.

## Reproducibility Contract

The anonymous repository keeps the rerunnable code and canonical manifests, not bulky derived outputs. Reviewers or maintainers are expected to regenerate:

- grouped run bundles under `artifacts/spec2vision/runs/`
- summary tables under `research/analysis/`
- markdown/json report snapshots referenced by the paper tooling

The main rerun entrypoints are:

- `tooling/scripts/spec2vision/run_phase2_smoke.py`
- `tooling/scripts/spec2vision/run_paper_experiment.py`
- `research/analysis/extract_metrics.py`
- `tooling/scripts/spec2vision/generate_phase2_paper_report.py`
- `tooling/scripts/spec2vision/fetch_pinned_datasets.py`

## Non-Goals For This Repository Snapshot

This repository snapshot is not trying to preserve:

- older pilot experiments and reports
- side-study result dumps
- checked-in local artifact bundles
- private infrastructure details
- unused UI or evaluation shells that are not part of the current paper benchmark

## Success Criteria

The repository is in a good state when:

- CV-Spec tasks validate deterministically against the frozen schema
- the staged runtime produces replayable run bundles with stable manifests
- comparator runners remain runnable against the same task bundle
- failure analysis and paper tables can be regenerated from local artifacts
- documentation stays aligned with the current benchmark manifest instead of older pilot workflows
