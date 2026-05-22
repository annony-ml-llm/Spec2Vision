# Paper Tasks

`specs/tasks/` currently contains the frozen paper task bundle used by the Spec2Vision benchmark.

## Source Of Truth

- catalog: `specs/tasks/paper/catalog.yaml`
- task bundle: `specs/tasks/paper/`

## What Is Here

- The catalog defines the 17 paper tasks, their slugs, task families, domains, dataset references, and canonical `spec.yaml` paths.
- Each task folder contains a frozen CV-Spec contract for one benchmark task.
- The task specs use public dataset references and expected layouts, but the datasets themselves are not stored here.

## How To Use It

- Use `specs/tasks/paper/catalog.yaml` when selecting tasks for runs, baselines, or analysis.
- Use each task folder's `spec.yaml` as the canonical task contract consumed by validation, runtime orchestration, and benchmark tooling.
- Tests and smoke runs treat these tasks as reference specifications; they do not require full dataset downloads by default.
