# Packages

`packages/python/` contains the reusable Python libraries shared by the Spec2Vision services, benchmark runners, and analysis tooling.

## Current Libraries

- `spec2vision-core`: shared domain models, enums, run contracts, and failure-summary helpers.
- `spec2vision-cv-spec`: frozen CV-Spec schema bindings, parsing, normalization, validation, and task taxonomy helpers.
- `spec2vision-agent-kit`: stable role labels, prompt metadata, and handoff contracts used by the staged runtime.
- `spec2vision-ctx`: layered context assembly and context-budget utilities.
- `spec2vision-verifier`: logic and rule-based checks over normalized CV-Spec contracts.
- `spec2vision-bench`: benchmark-facing score objects, task metadata helpers, and scoring utilities.

These packages are library surfaces rather than standalone apps. They are consumed by `apps/`, `research/runners/`, and `tooling/scripts/spec2vision/`.
