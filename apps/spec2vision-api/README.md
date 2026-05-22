# Spec2Vision API

FastAPI service for validating CV-Spec payloads and creating, persisting, and retrieving orchestrated runs.

## Current Routes

- `GET /health`: liveness check.
- `POST /v1/specs/validate`: validate and optionally normalize a CV-Spec payload.
- `POST /v1/runs`: create and execute a run through the staged runtime.
- `GET /v1/runs`: list recent runs from the run store.
- `GET /v1/runs/{run_id}`: retrieve a persisted run contract with artifacts, findings, and reports.
- `GET /v1/runs/{run_id}/evaluation`: retrieve the evaluation report associated with a run.

## Responsibilities

- Parse and validate incoming CV-Spec payloads.
- Freeze runtime and experiment configuration into the run bundle.
- Dispatch execution to `spec2vision-agent-runtime`.
- Persist artifacts, role traces, findings, verification results, and evaluation reports.
- Emit deterministic `run_outcome.json` and `failure_summary.json/.md` artifacts consumed by the paper analysis pipeline.

## Notes

- The current Phase 2 evaluation flow is implemented through the orchestration service and persisted run bundles rather than a separate standalone evaluation app.
