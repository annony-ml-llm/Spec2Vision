# Dataset Manifests

Machine-readable dataset manifests used by Spec2Vision tooling and benchmark configuration live here.

## Current Manifest

- `paper_datasets.yaml`: pinned dataset reference manifest for the 17-task paper bundle

This manifest is consumed by `tooling/scripts/spec2vision/fetch_pinned_datasets.py` and referenced by `research/cv-bench/experiments/paper_experiment.yaml`. It records public dataset references, expected layouts, and deterministic local materialization targets rather than shipping dataset contents.
