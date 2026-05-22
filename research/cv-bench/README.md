# CV-Bench

`research/cv-bench/` contains the benchmark-facing research assets used by the current Spec2Vision experiment package.

## Current Areas

- `experiments/`: canonical experiment manifests, including `paper_experiment.yaml`
- `failure-dataset/`: failure taxonomy and supporting benchmark-facing failure-analysis files

The current paper benchmark is driven by `research/cv-bench/experiments/paper_experiment.yaml`, which points to the paper task bundle, pinned dataset manifest, comparator runners, and analysis/report regeneration entrypoints.
