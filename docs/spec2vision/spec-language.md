# Spec2Vision Spec Language

This document freezes the Phase 2 semantics of the CV-Spec language and points to the machine-checkable JSON Schema at `specs/schema/cv-spec.schema.json`.
The frozen schema is aligned with `CVSpecContract` in `packages/python/spec2vision-cv-spec/src/spec2vision_cv_spec/schema.py` and the structural checks in `packages/python/spec2vision-cv-spec/src/spec2vision_cv_spec/validator.py`.

## Format

CV-Spec is authored as YAML or JSON.

- YAML is recommended for human editing.
- JSON is recommended for programmatic generation.
- Both are parsed into the same normalized object shape by `parse_cv_spec(...)` / `normalize_cv_spec(...)` in `packages/python/spec2vision-cv-spec/`.

## Required Top-Level Blocks

The normalized Phase 2 object requires:

- `version`
- `task`
- `domain`
- `data`
- `pipeline`
- `quality`
- `deliverables`

The `version` value is frozen to `cv-spec/v0.1` for this phase.

## Field Semantics

### `task`

- `id`: stable task identifier.
- `title`: short human-readable name.
- `objective`: business/technical objective statement.
- `type`: one of:
  - `classification`
  - `detection`
  - `segmentation`
  - `tracking`
  - `pose-estimation`
  - `scene-text-spotting`
  - `anomaly-segmentation`
  - `instance-segmentation`
  - `lane-detection`
  - `depth-estimation`
  - `stereo-disparity-estimation`
  - `optical-flow`
  - `temporal-action-recognition`
  - `video-object-segmentation`
  - `3d-detection`

### `domain`

- `vertical`: operating environment/domain label.
- `constraints`: operational constraints (latency, camera setup, environment limits).
- `assumptions`: assumptions required for expected behavior.

### `data`

- `modalities`: non-empty set of allowed modalities:
  - `image`
  - `video`
  - `point-cloud`
- `datasets`: non-empty list of dataset descriptors.
  - Required dataset fields: `name`, `split`
  - Optional fields: `dataset_id`, `path`, `annotation_type`, `expected_layout`, `expected_size`, `known_issues`, `quality_risks`
  - `expected_layout` may declare `required_dirs` and `required_files` for pinned benchmark datasets.

### `pipeline`

- `stages`: non-empty ordered list of stage names.
- Must include an evaluation stage (`evaluate` or `evaluation`).
- Optional: `model_family`, `output_contract`, `structured_outputs`.
- Native structured task families should declare typed `structured_outputs` rather than only free-form output strings.

### `quality`

- `metrics`: non-empty list of quality metrics.
- Optional: `business_metrics`, `metric_contracts`.
- Native structured task families should declare typed `metric_contracts` for evaluator-facing semantics.

### `deliverables`

- `required_artifacts`: non-empty list of required output artifact identifiers.

## Invariants

Phase 2 enforces these structural invariants through schema + validator:

- required block presence
- exact `version` pin (`cv-spec/v0.1`)
- valid `task.type` enum
- valid `data.modalities` enum values
- non-empty `data.datasets`, `quality.metrics`, `deliverables.required_artifacts`
- pipeline includes evaluation stage

Cross-field quality-fit logic is intentionally split:

- JSON Schema enforces structural invariants that must always hold.
- Verifier/meta-agent checks enforce deeper task-fit rules.

Task-fit examples used by verifier/meta checks:

- `classification`: metrics usually include f1/accuracy/precision-recall style signals.
- `detection`: metrics usually include mAP/precision-recall style signals.
- `segmentation`: metrics usually include mIoU/dice style signals.
- `tracking`: metrics usually include IDF1/MOTA/HOTA style signals.
- `pose-estimation`: metrics usually include OKS/PCK style signals.
- `scene-text-spotting`: metrics usually include detection-quality and transcription-quality signals.
- `anomaly-segmentation`: metrics usually include pixel-AUROC and dense-localization overlap signals.
- `instance-segmentation`: metrics usually include mask AP and small-instance recall signals.
- `lane-detection`: metrics usually include lane-level F1/precision/recall signals.
- `depth-estimation`: metrics usually include AbsRel/RMSE/threshold accuracy signals.
- `stereo-disparity-estimation`: metrics usually include D1-all/EPE-disparity style signals.
- `optical-flow`: metrics usually include EPE/Fl-all style signals.
- `temporal-action-recognition`: metrics usually include clip-level accuracy/F1 over temporal video labels.
- `video-object-segmentation`: metrics usually include region and boundary sequence-mask signals.
- `3d-detection`: metrics usually include 3D AP and BEV AP style signals.

## Extension Fields

To keep evolution controlled while preserving compatibility, extension fields are allowed via `x-` prefixes.

Examples:

- `x-owner`
- `x-notes`
- `x-org-priority`

Non-prefixed unknown fields are rejected by the frozen JSON Schema.

## Versioning and Safe Evolution

Use these rules:

1. Do not change semantics for `cv-spec/v0.1`.
2. Backward-compatible additive changes should use `x-` extension fields first.
3. When core semantics must change, introduce a new version string (for example `cv-spec/v0.2`) and a new schema artifact.
4. Keep parser/validator behavior and JSON Schema aligned for each versioned contract.

## Agent-Optimized Normalized View

Runtime and orchestration components consume a normalized dictionary view:

- keys are deterministically ordered
- nested objects are recursively normalized
- YAML and JSON source forms collapse to the same in-memory structure

This normalized view is what agents, validators, and context assembly use. It reduces nondeterminism and keeps role behavior stable across equivalent authoring styles.
