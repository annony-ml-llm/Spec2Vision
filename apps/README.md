# Apps

Deployable Spec2Vision services live here.

## Current Services

- `spec2vision-api`: FastAPI entry service for CV-Spec validation, run creation, run inspection, and evaluation retrieval.
- `spec2vision-agent-runtime`: deterministic multi-role execution engine used by the API and benchmark tooling.

## Notes

- The current anonymous repository does not ship a separate evaluation service or UI service.
- Paper-facing evaluation, analysis, and report regeneration are handled through persisted run bundles plus the code under `research/analysis/` and `tooling/scripts/spec2vision/`.
