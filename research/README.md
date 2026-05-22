# Research

Research assets for the current Spec2Vision benchmark and analysis pipeline.

## Current Layout

- `research/cv-bench/`: canonical experiment manifest, failure taxonomy, and benchmark-facing support files.
- `research/runners/`: comparator runners and their tests.
- `research/analysis/`: rerunnable metrics extraction code and tests.
- `research/annotations/`: optional manual failure annotations created on demand.

## Canonical Benchmark Manifest

`research/cv-bench/experiments/paper_experiment.yaml` is the source of truth for the current paper bundle. It defines:

- the 17 task IDs in the paper catalog
- the primary Spec2Vision runtime entrypoint
- the four current comparator runners
- repeat and seed controls
- the pinned dataset manifest
- the analysis and report regeneration entrypoints

## Comparator Runners

- `research/runners/coding_agent_runner.py`: lightweight single-agent baseline without CV-Spec-aware context.
- `research/runners/coding_agent_spec_aware_runner.py`: single-agent baseline with normalized-spec guidance.
- `research/runners/single_agent_source_spec_runner.py`: single-agent baseline grounded in the raw source spec only.
- `research/runners/fullspec_single_agent_runner.py`: full-context internal control with the richest task context.
- `research/runners/naive_prompt_runner.py`: auxiliary one-shot floor kept for additional comparisons, but not included in the canonical paper manifest unless explicitly added.

## Notes

- Generated tables and report snapshots are intentionally omitted from the anonymous repository and should be regenerated from local run bundles.
- `research/annotations/run_failures.jsonl` may be absent until `capture_failure_annotation.py` is used; the tooling recreates it automatically when needed.
