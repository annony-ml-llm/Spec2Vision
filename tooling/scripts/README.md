# Scripts

Current maintained automation lives under `tooling/scripts/spec2vision/`.

- `bootstrap_task.ps1`: scaffold a new task folder from the Spec2Vision templates.
- `fetch_pinned_datasets.py`: materialize the pinned dataset layout used by the paper benchmark.
- `run_phase2_smoke.py`: execute one or a few paper tasks through the staged Spec2Vision runtime and verify replay plus manifest integrity.
- `run_paper_experiment.py`: execute the canonical 17-task paper benchmark manifest.
- `capture_failure_annotation.py`, `summarize_failures.py`, and `summarize_failures.ps1`: capture and summarize failure labels.
- `generate_phase2_paper_report.py` and `generate_phase2_paper_tables.py`: regenerate paper-facing tables and reports from local run bundles.

See `tooling/scripts/spec2vision/README.md` for the full command-level guide.
