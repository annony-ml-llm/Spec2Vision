from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel
from spec2vision_cv_spec.task_taxonomy import (
    CANONICAL_TASK_TYPES,
    normalize_task_type,
    structured_output_families_for_task_type,
    task_type_requires_structured_semantics,
)

Severity = Literal["error", "warning", "info"]
SUPPORTED_MODALITIES = {"image", "video", "point-cloud"}
REQUIRED_TOP_LEVEL_BLOCKS = (
    "version",
    "task",
    "domain",
    "data",
    "pipeline",
    "quality",
    "deliverables",
)
_OUTPUT_FAMILIES = {
    "class-scores",
    "detections",
    "detections-3d",
    "semantic-mask",
    "instance-masks",
    "anomaly-mask",
    "track-trajectories",
    "keypoints",
    "lane-polylines",
    "text-regions",
    "text-transcripts",
    "depth-map",
    "disparity-map",
    "flow-field",
    "video-object-masks",
}
_OUTPUT_STRUCTURES = {
    "class-score-vector",
    "bbox-set",
    "box3d-set",
    "dense-raster",
    "instance-mask-set",
    "trajectory-set",
    "keypoint-set",
    "polyline-set",
    "text-region-set",
    "text-transcript-set",
    "dense-vector-field",
    "sequence-mask-set",
}
_OUTPUT_TEMPORAL_SCOPES = {"image", "frame", "clip", "sequence", "scan"}
_OUTPUT_GRANULARITIES = {
    "per-label",
    "per-box",
    "per-3d-box",
    "per-lane",
    "per-mask",
    "per-instance",
    "per-keypoint-set",
    "per-text-region",
    "per-pixel",
    "per-flow-vector",
    "per-sequence-object",
}
_METRIC_ROLES = {"primary", "secondary"}
_METRIC_DIRECTIONS = {"maximize", "minimize"}
_METRIC_SUMMARY_SCOPES = {"dataset", "frame", "clip", "sequence"}


class ValidationFinding(BaseModel):
    severity: Severity
    code: str
    path: str
    message: str
    hint: str | None = None
    source: str = "cv-spec-validator"


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return []


def _append(
    findings: list[ValidationFinding],
    *,
    severity: Severity,
    code: str,
    path: str,
    message: str,
    hint: str | None = None,
) -> None:
    findings.append(
        ValidationFinding(
            severity=severity,
            code=code,
            path=path,
            message=message,
            hint=hint,
        )
    )


def _normalized_metric_names(metrics: list[Any]) -> set[str]:
    names: set[str] = set()
    for item in metrics:
        text = str(item).strip()
        if text:
            names.add(text)
    return names


# AI-ANCHOR: cv-spec: deterministic contract validator
def validate_contract(spec: Mapping[str, Any]) -> list[ValidationFinding]:
    findings: list[ValidationFinding] = []

    for block in REQUIRED_TOP_LEVEL_BLOCKS:
        if block not in spec:
            _append(
                findings,
                severity="error",
                code="CVSPEC_MISSING_BLOCK",
                path=block,
                message=f"missing required top-level block: {block}",
                hint="Use the v0.1 template to restore required sections.",
            )

    version = spec.get("version")
    if version != "cv-spec/v0.1":
        _append(
            findings,
            severity="error",
            code="CVSPEC_UNSUPPORTED_VERSION",
            path="version",
            message="version must be exactly 'cv-spec/v0.1'",
            hint="Freeze Phase 1 assets to cv-spec/v0.1 before experimentation.",
        )

    task = _as_mapping(spec.get("task"))
    if not task.get("id"):
        _append(
            findings,
            severity="error",
            code="CVSPEC_TASK_ID_MISSING",
            path="task.id",
            message="task.id is required",
        )
    if not task.get("title"):
        _append(
            findings,
            severity="error",
            code="CVSPEC_TASK_TITLE_MISSING",
            path="task.title",
            message="task.title is required",
        )
    if not task.get("objective"):
        _append(
            findings,
            severity="error",
            code="CVSPEC_TASK_OBJECTIVE_MISSING",
            path="task.objective",
            message="task.objective is required",
        )
    task_type = str(task.get("type", "")).strip().lower()
    if task_type and task_type not in CANONICAL_TASK_TYPES:
        _append(
            findings,
            severity="error",
            code="CVSPEC_TASK_TYPE_UNSUPPORTED",
            path="task.type",
            message=(
                f"task.type '{task_type}' is unsupported; expected one of "
                f"{', '.join(CANONICAL_TASK_TYPES)}"
            ),
        )

    constraints = _as_list(_as_mapping(spec.get("domain")).get("constraints"))
    if not constraints:
        _append(
            findings,
            severity="warning",
            code="CVSPEC_DOMAIN_CONSTRAINTS_EMPTY",
            path="domain.constraints",
            message="domain.constraints is empty",
            hint="Add environment and operational constraints for deterministic behavior.",
        )

    data = _as_mapping(spec.get("data"))
    modalities = _as_list(data.get("modalities"))
    if not modalities:
        _append(
            findings,
            severity="error",
            code="CVSPEC_MODALITIES_MISSING",
            path="data.modalities",
            message="at least one data modality is required",
        )
    for idx, modality in enumerate(modalities):
        if modality not in SUPPORTED_MODALITIES:
            _append(
                findings,
                severity="warning",
                code="CVSPEC_MODALITY_UNKNOWN",
                path=f"data.modalities[{idx}]",
                message=f"unknown modality '{modality}'",
                hint=f"Use one of: {', '.join(sorted(SUPPORTED_MODALITIES))}",
            )

    datasets = _as_list(data.get("datasets"))
    if not datasets:
        _append(
            findings,
            severity="error",
            code="CVSPEC_DATASETS_MISSING",
            path="data.datasets",
            message="at least one dataset entry is required",
        )
    for idx, dataset in enumerate(datasets):
        dataset_map = _as_mapping(dataset)
        if not dataset_map.get("name"):
            _append(
                findings,
                severity="error",
                code="CVSPEC_DATASET_NAME_MISSING",
                path=f"data.datasets[{idx}].name",
                message="dataset name is required",
            )
        if not dataset_map.get("split"):
            _append(
                findings,
                severity="warning",
                code="CVSPEC_DATASET_SPLIT_MISSING",
                path=f"data.datasets[{idx}].split",
                message="dataset split should be provided",
                hint="Use train/val/test splits to support reproducible benchmarks.",
            )

    stages = _as_list(_as_mapping(spec.get("pipeline")).get("stages"))
    if not stages:
        _append(
            findings,
            severity="error",
            code="CVSPEC_PIPELINE_STAGES_MISSING",
            path="pipeline.stages",
            message="pipeline.stages is required",
        )
    else:
        stage_names = [str(stage).strip().lower() for stage in stages]
        if "evaluate" not in stage_names and "evaluation" not in stage_names:
            _append(
                findings,
                severity="error",
                code="CVSPEC_PIPELINE_EVALUATE_MISSING",
                path="pipeline.stages",
                message="pipeline must include an evaluation stage",
            )

    metrics = _as_list(_as_mapping(spec.get("quality")).get("metrics"))
    if not metrics:
        _append(
            findings,
            severity="error",
            code="CVSPEC_QUALITY_METRICS_MISSING",
            path="quality.metrics",
            message="quality.metrics must contain at least one metric",
        )
    elif "latency_p95_ms" not in metrics:
        _append(
            findings,
            severity="info",
            code="CVSPEC_LATENCY_METRIC_RECOMMENDED",
            path="quality.metrics",
            message="latency_p95_ms is recommended for production readiness",
        )

    pipeline = _as_mapping(spec.get("pipeline"))
    output_contract = _as_list(pipeline.get("output_contract"))
    structured_outputs = _as_list(pipeline.get("structured_outputs"))
    quality = _as_mapping(spec.get("quality"))
    metric_contracts = _as_list(quality.get("metric_contracts"))
    normalized_task_type = normalize_task_type(task_type)
    allowed_output_families = structured_output_families_for_task_type(task_type)

    # AI-ANCHOR: cv-spec-structured-semantics: native dense/structured task
    # families must provide typed output and metric semantics so benchmark
    # coverage cannot degrade into free-form string-only declarations.
    if task_type_requires_structured_semantics(task_type):
        if not output_contract:
            _append(
                findings,
                severity="error",
                code="CVSPEC_OUTPUT_CONTRACT_MISSING",
                path="pipeline.output_contract",
                message="native structured task families require pipeline.output_contract entries",
            )
        if not structured_outputs:
            _append(
                findings,
                severity="error",
                code="CVSPEC_STRUCTURED_OUTPUTS_MISSING",
                path="pipeline.structured_outputs",
                message="native structured task families require typed pipeline.structured_outputs entries",
            )
        if not metric_contracts:
            _append(
                findings,
                severity="error",
                code="CVSPEC_METRIC_CONTRACTS_MISSING",
                path="quality.metric_contracts",
                message="native structured task families require typed quality.metric_contracts entries",
            )

    output_contract_names = {
        str(item).strip() for item in output_contract if str(item).strip()
    }
    seen_output_names: set[str] = set()
    for idx, output in enumerate(structured_outputs):
        output_map = _as_mapping(output)
        name = str(output_map.get("name", "")).strip()
        family = str(output_map.get("family", "")).strip()
        structure = str(output_map.get("structure", "")).strip()
        temporal_scope = str(output_map.get("temporal_scope", "")).strip()
        granularity = str(output_map.get("granularity", "")).strip()
        if not name:
            _append(
                findings,
                severity="error",
                code="CVSPEC_STRUCTURED_OUTPUT_NAME_MISSING",
                path=f"pipeline.structured_outputs[{idx}].name",
                message="structured output name is required",
            )
        elif name in seen_output_names:
            _append(
                findings,
                severity="error",
                code="CVSPEC_STRUCTURED_OUTPUT_DUPLICATE",
                path=f"pipeline.structured_outputs[{idx}].name",
                message=f"duplicate structured output name '{name}'",
            )
        else:
            seen_output_names.add(name)
        if family not in _OUTPUT_FAMILIES:
            _append(
                findings,
                severity="error",
                code="CVSPEC_STRUCTURED_OUTPUT_FAMILY_INVALID",
                path=f"pipeline.structured_outputs[{idx}].family",
                message=f"unsupported structured output family '{family}'",
            )
        elif allowed_output_families and family not in allowed_output_families:
            _append(
                findings,
                severity="error",
                code="CVSPEC_STRUCTURED_OUTPUT_FAMILY_MISMATCH",
                path=f"pipeline.structured_outputs[{idx}].family",
                message=(
                    f"structured output family '{family}' is inconsistent with task.type '{normalized_task_type}'"
                ),
            )
        if structure not in _OUTPUT_STRUCTURES:
            _append(
                findings,
                severity="error",
                code="CVSPEC_STRUCTURED_OUTPUT_STRUCTURE_INVALID",
                path=f"pipeline.structured_outputs[{idx}].structure",
                message=f"unsupported structured output structure '{structure}'",
            )
        if temporal_scope not in _OUTPUT_TEMPORAL_SCOPES:
            _append(
                findings,
                severity="error",
                code="CVSPEC_STRUCTURED_OUTPUT_SCOPE_INVALID",
                path=f"pipeline.structured_outputs[{idx}].temporal_scope",
                message=f"unsupported structured output temporal_scope '{temporal_scope}'",
            )
        if granularity and granularity not in _OUTPUT_GRANULARITIES:
            _append(
                findings,
                severity="error",
                code="CVSPEC_STRUCTURED_OUTPUT_GRANULARITY_INVALID",
                path=f"pipeline.structured_outputs[{idx}].granularity",
                message=f"unsupported structured output granularity '{granularity}'",
            )
        if name and output_contract_names and name not in output_contract_names:
            _append(
                findings,
                severity="warning",
                code="CVSPEC_STRUCTURED_OUTPUT_NOT_IN_OUTPUT_CONTRACT",
                path=f"pipeline.structured_outputs[{idx}].name",
                message=(
                    f"structured output '{name}' does not appear in pipeline.output_contract"
                ),
            )

    metric_names = _normalized_metric_names(metrics)
    seen_metric_contracts: set[str] = set()
    primary_metric_contract_count = 0
    for idx, contract in enumerate(metric_contracts):
        contract_map = _as_mapping(contract)
        name = str(contract_map.get("name", "")).strip()
        family = str(contract_map.get("family", "")).strip()
        role = str(contract_map.get("role", "")).strip()
        direction = str(contract_map.get("direction", "")).strip()
        summary_scope = str(contract_map.get("summary_scope", "")).strip()
        if not name:
            _append(
                findings,
                severity="error",
                code="CVSPEC_METRIC_CONTRACT_NAME_MISSING",
                path=f"quality.metric_contracts[{idx}].name",
                message="metric contract name is required",
            )
        elif name in seen_metric_contracts:
            _append(
                findings,
                severity="error",
                code="CVSPEC_METRIC_CONTRACT_DUPLICATE",
                path=f"quality.metric_contracts[{idx}].name",
                message=f"duplicate metric contract name '{name}'",
            )
        else:
            seen_metric_contracts.add(name)
        if family not in CANONICAL_TASK_TYPES:
            _append(
                findings,
                severity="error",
                code="CVSPEC_METRIC_CONTRACT_FAMILY_INVALID",
                path=f"quality.metric_contracts[{idx}].family",
                message=f"unsupported metric-contract family '{family}'",
            )
        elif normalized_task_type and family != normalized_task_type:
            _append(
                findings,
                severity="error",
                code="CVSPEC_METRIC_CONTRACT_FAMILY_MISMATCH",
                path=f"quality.metric_contracts[{idx}].family",
                message=(
                    f"metric-contract family '{family}' is inconsistent with task.type '{normalized_task_type}'"
                ),
            )
        if role not in _METRIC_ROLES:
            _append(
                findings,
                severity="error",
                code="CVSPEC_METRIC_CONTRACT_ROLE_INVALID",
                path=f"quality.metric_contracts[{idx}].role",
                message=f"unsupported metric-contract role '{role}'",
            )
        elif role == "primary":
            primary_metric_contract_count += 1
        if direction not in _METRIC_DIRECTIONS:
            _append(
                findings,
                severity="error",
                code="CVSPEC_METRIC_CONTRACT_DIRECTION_INVALID",
                path=f"quality.metric_contracts[{idx}].direction",
                message=f"unsupported metric-contract direction '{direction}'",
            )
        if summary_scope and summary_scope not in _METRIC_SUMMARY_SCOPES:
            _append(
                findings,
                severity="error",
                code="CVSPEC_METRIC_CONTRACT_SCOPE_INVALID",
                path=f"quality.metric_contracts[{idx}].summary_scope",
                message=f"unsupported metric-contract summary_scope '{summary_scope}'",
            )
        if name and metric_names and name not in metric_names:
            _append(
                findings,
                severity="warning",
                code="CVSPEC_METRIC_CONTRACT_NOT_IN_METRICS",
                path=f"quality.metric_contracts[{idx}].name",
                message=f"metric contract '{name}' does not appear in quality.metrics",
            )

    if metric_contracts and primary_metric_contract_count <= 0:
        _append(
            findings,
            severity="error",
            code="CVSPEC_PRIMARY_METRIC_CONTRACT_MISSING",
            path="quality.metric_contracts",
            message="at least one metric contract must be marked as role=primary",
        )

    artifacts = _as_list(
        _as_mapping(spec.get("deliverables")).get("required_artifacts")
    )
    required_artifacts = {
        "model_training_script",
        "inference_service",
        "test_suite",
        "evaluation_report",
    }
    missing_artifacts = sorted(required_artifacts - set(artifacts))
    for artifact in missing_artifacts:
        _append(
            findings,
            severity="warning",
            code="CVSPEC_DELIVERABLE_MISSING",
            path="deliverables.required_artifacts",
            message=f"missing recommended artifact: {artifact}",
        )

    return findings


def has_errors(findings: list[ValidationFinding]) -> bool:
    return any(finding.severity == "error" for finding in findings)
