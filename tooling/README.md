# Tooling

Repository automation and helper scripts live under `tooling/`.

## Current Focus

- `tooling/scripts/spec2vision/`: task bootstrap, pinned-dataset preparation, smoke runs, full paper experiment orchestration, report regeneration, and failure-annotation helpers
- `tooling/scripts/README.md`: short index of maintained script entrypoints
- `tooling/scripts/spec2vision/README.md`: detailed command-level guide for the active tooling surface

The current submission-oriented workflow relies on these scripts to rerun the benchmark and regenerate derived summaries from local artifacts rather than storing bulky generated outputs in version control.
