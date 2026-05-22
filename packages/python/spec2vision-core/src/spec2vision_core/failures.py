from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from spec2vision_core.contracts import Finding
from spec2vision_core.enums import FindingSeverity

FAILURE_CATEGORIES: tuple[str, ...] = (
    "ignored_constraints",
    "execution_failure",
    "spec_violation",
    "domain_mismatch",
    "evaluation_misalignment",
    "integration_failure",
)

CANONICAL_FINDING_CODES: tuple[str, ...] = (
    "CONTRACT_OUTPUT_MISSING",
    "DATASET_LAYOUT_INVALID",
    "DATASET_MISSING",
    "EVAL_CONFIG_MISSING",
    "EVAL_REQUIRED_METRIC_MISSING",
    "INTEGRATION_FAILURE",
    "LLM_CALL_FAILED",
    "LLM_HALLUCINATED_PATHS",
    "LLM_MISSING_REQUIRED_ARTIFACTS",
    "LLM_OUTPUT_SCHEMA_INVALID",
    "MODEL_TASK_INCOMPATIBLE",
    "PIPELINE_TASK_INCOMPATIBLE",
    "PYTEST_FAILED",
    "ROLE_EXECUTION_FAILED",
    "RUNTIME_DEPENDENCY_MISSING",
    "RUNTIME_ENTRYPOINT_MISSING",
    "RUNTIME_IMPORT_ERROR",
    "SPEC_REQUIRED_ARTIFACT_MISSING",
    "SPEC_REQUIRED_FIELD_MISSING",
    "SPEC_VALIDATION_ERROR",
    "SUBPROCESS_FAILED",
    "TOOL_EXECUTION_FAILED",
)

_CODE_ALIASES: dict[str, str] = {
    "CONTRACT_VIOLATION": "CONTRACT_OUTPUT_MISSING",
    "CVSPEC_DATASETS_MISSING": "SPEC_REQUIRED_FIELD_MISSING",
    "CVSPEC_DELIVERABLE_MISSING": "SPEC_REQUIRED_ARTIFACT_MISSING",
    "CVSPEC_MISSING_BLOCK": "SPEC_REQUIRED_FIELD_MISSING",
    "CVSPEC_MODALITIES_MISSING": "SPEC_REQUIRED_FIELD_MISSING",
    "CVSPEC_PIPELINE_EVALUATE_MISSING": "EVAL_CONFIG_MISSING",
    "CVSPEC_PIPELINE_STAGES_MISSING": "EVAL_CONFIG_MISSING",
    "CVSPEC_QUALITY_METRICS_MISSING": "EVAL_REQUIRED_METRIC_MISSING",
    "CVSPEC_TASK_ID_MISSING": "SPEC_REQUIRED_FIELD_MISSING",
    "CVSPEC_TASK_OBJECTIVE_MISSING": "SPEC_REQUIRED_FIELD_MISSING",
    "CVSPEC_TASK_TITLE_MISSING": "SPEC_REQUIRED_FIELD_MISSING",
    "DATASET_EMPTY": "DATASET_LAYOUT_INVALID",
    "DATASET_PATH_UNREACHABLE": "DATASET_MISSING",
    "GENERATION_FAILURE": "ROLE_EXECUTION_FAILED",
    "INTEGRATION_FAILURE": "INTEGRATION_FAILURE",
    "LLM_OUTPUT_INVALID": "LLM_OUTPUT_SCHEMA_INVALID",
    "LLM_PATH_HALLUCINATION": "LLM_HALLUCINATED_PATHS",
    "LLM_REQUEST_FAILED": "LLM_CALL_FAILED",
    "LLM_REQUIRED_ARTIFACT_MISSING": "LLM_MISSING_REQUIRED_ARTIFACTS",
    "LLM_SCHEMA_INVALID": "LLM_OUTPUT_SCHEMA_INVALID",
    "LLM_TRANSIENT_FAILURE": "LLM_CALL_FAILED",
    "META_CLASSIFICATION_TRACKING_MISMATCH": "MODEL_TASK_INCOMPATIBLE",
    "META_POINTCLOUD_2D_MODEL_MISMATCH": "MODEL_TASK_INCOMPATIBLE",
    "META_REALTIME_LATENCY_MISSING": "EVAL_REQUIRED_METRIC_MISSING",
    "META_SEGMENTATION_YOLO_MISMATCH": "MODEL_TASK_INCOMPATIBLE",
    "RUNTIME_ERROR": "ROLE_EXECUTION_FAILED",
    "SCHEMA_FIELD_MISSING": "SPEC_REQUIRED_FIELD_MISSING",
    "SCHEMA_MISMATCH": "DATASET_LAYOUT_INVALID",
    "SCHEMA_SPLIT_MISSING": "DATASET_LAYOUT_INVALID",
    "TOOL_FAILURE": "TOOL_EXECUTION_FAILED",
    "VRF_DELIVERABLE_EVAL_REPORT_MISSING": "SPEC_REQUIRED_ARTIFACT_MISSING",
    "VRF_DELIVERABLE_TEST_SUITE_MISSING": "SPEC_REQUIRED_ARTIFACT_MISSING",
    "VRF_DETECTION_METRIC_MISSING": "EVAL_REQUIRED_METRIC_MISSING",
    "VRF_LATENCY_METRIC_MISSING": "EVAL_REQUIRED_METRIC_MISSING",
    "VRF_PIPELINE_EMPTY": "EVAL_CONFIG_MISSING",
    "VRF_SEGMENTATION_METRIC_MISSING": "EVAL_REQUIRED_METRIC_MISSING",
    "VRF_STAGE_ORDER_INVALID": "PIPELINE_TASK_INCOMPATIBLE",
    "VRF_STAGE_REQUIRED_MISSING": "EVAL_CONFIG_MISSING",
    "VRF_TASK_STAGE_ABSENT": "PIPELINE_TASK_INCOMPATIBLE",
    "VRF_TRACKING_METRIC_MISSING": "EVAL_REQUIRED_METRIC_MISSING",
}

_SEVERITY_WEIGHT: dict[FindingSeverity, int] = {
    FindingSeverity.CRITICAL: 4,
    FindingSeverity.ERROR: 3,
    FindingSeverity.WARNING: 2,
    FindingSeverity.INFO: 1,
}

_RULES: tuple[dict[str, Any], ...] = (
    {
        "rule_id": "R001_SPEC",
        "priority": 100,
        # AI-ANCHOR: failure-taxonomy-phase2: map hard constraint/spec violations to
        # ignored_constraints for current benchmark summaries while retaining
        # spec_violation in FAILURE_CATEGORIES for backward compatibility with
        # legacy labels.
        "category": "ignored_constraints",
        "codes": {
            "SPEC_REQUIRED_FIELD_MISSING",
            "SPEC_REQUIRED_ARTIFACT_MISSING",
            "SPEC_VALIDATION_ERROR",
            "CONTRACT_OUTPUT_MISSING",
        },
    },
    {
        "rule_id": "R002_DOMAIN",
        "priority": 95,
        "category": "domain_mismatch",
        "codes": {"MODEL_TASK_INCOMPATIBLE", "PIPELINE_TASK_INCOMPATIBLE"},
    },
    {
        "rule_id": "R003_EVAL",
        "priority": 90,
        "category": "evaluation_misalignment",
        "codes": {"EVAL_CONFIG_MISSING", "EVAL_REQUIRED_METRIC_MISSING"},
    },
    {
        "rule_id": "R004_INTEGRATION",
        "priority": 85,
        "category": "integration_failure",
        "codes": {
            "INTEGRATION_FAILURE",
            "RUNTIME_IMPORT_ERROR",
            "RUNTIME_ENTRYPOINT_MISSING",
            "RUNTIME_DEPENDENCY_MISSING",
            "DATASET_MISSING",
            "DATASET_LAYOUT_INVALID",
            "LLM_HALLUCINATED_PATHS",
            "LLM_MISSING_REQUIRED_ARTIFACTS",
        },
    },
    {
        "rule_id": "R005_EXEC",
        "priority": 80,
        "category": "execution_failure",
        "codes": {
            "PYTEST_FAILED",
            "SUBPROCESS_FAILED",
            "TOOL_EXECUTION_FAILED",
            "ROLE_EXECUTION_FAILED",
            "LLM_CALL_FAILED",
            "LLM_OUTPUT_SCHEMA_INVALID",
        },
    },
)


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return []


def _as_str(value: Any) -> str:
    return str(value).strip()


def _as_severity(value: Any) -> FindingSeverity:
    if isinstance(value, FindingSeverity):
        return value
    normalized = _as_str(value).lower()
    try:
        return FindingSeverity(normalized)
    except ValueError:
        return FindingSeverity.ERROR


def _to_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    return None


def normalize_finding_code(
    code: str,
    *,
    message: str = "",
    evidence_refs: Sequence[str] = (),
    source: str = "",
) -> str:
    normalized = _as_str(code).upper().replace("-", "_")
    if not normalized:
        normalized = "ROLE_EXECUTION_FAILED"
    if normalized in _CODE_ALIASES:
        normalized = _CODE_ALIASES[normalized]

    text = " ".join(
        [
            normalized,
            _as_str(message).lower(),
            " ".join(str(item).lower() for item in evidence_refs),
            _as_str(source).lower(),
        ]
    )
    # AI-ANCHOR: failure-codes: deterministic heuristic mapping translates
    # legacy/runtime message patterns into a stable canonical code surface.
    if "pytest" in text and any(token in text for token in ("fail", "error", "exit")):
        return "PYTEST_FAILED"
    if "no module named" in text or "module not found" in text:
        if "pytest" in text:
            return "RUNTIME_DEPENDENCY_MISSING"
        return "RUNTIME_IMPORT_ERROR"
    if any(token in text for token in ("dependency", "not installed", "pip install")):
        return "RUNTIME_DEPENDENCY_MISSING"
    if "entrypoint" in text and "missing" in text:
        return "RUNTIME_ENTRYPOINT_MISSING"
    if "import" in text and any(token in text for token in ("error", "fail")):
        return "RUNTIME_IMPORT_ERROR"
    if "subprocess" in text and any(token in text for token in ("fail", "timeout")):
        return "SUBPROCESS_FAILED"
    if "llm" in text and any(
        token in text
        for token in (
            "rate limit",
            "timeout",
            "unavailable",
            "endpoint error",
            "call failed",
        )
    ):
        return "LLM_CALL_FAILED"
    if (
        "llm" in text
        and "schema" in text
        and any(token in text for token in ("invalid", "parse", "json", "yaml"))
    ):
        return "LLM_OUTPUT_SCHEMA_INVALID"
    if "llm" in text and "required artifact" in text:
        return "LLM_MISSING_REQUIRED_ARTIFACTS"
    if "hallucinated" in text and "path" in text:
        return "LLM_HALLUCINATED_PATHS"
    if "required spec field" in text or "missing required spec field" in text:
        return "SPEC_REQUIRED_FIELD_MISSING"
    if "required artifact" in text:
        return "SPEC_REQUIRED_ARTIFACT_MISSING"
    if "metric" in text and "missing" in text:
        return "EVAL_REQUIRED_METRIC_MISSING"
    if "evaluation" in text and any(token in text for token in ("missing", "invalid")):
        return "EVAL_CONFIG_MISSING"
    if (
        "dataset" in text
        and "path" in text
        and any(token in text for token in ("missing", "unreachable", "does not exist"))
    ):
        return "DATASET_MISSING"
    if "dataset" in text and any(
        token in text
        for token in ("layout", "schema mismatch", "empty", "split", "annotation")
    ):
        return "DATASET_LAYOUT_INVALID"

    if normalized in CANONICAL_FINDING_CODES:
        return normalized
    return normalized


def normalize_finding(
    finding: Finding | Mapping[str, Any],
    *,
    run_id: str,
    default_stage: str | None = None,
    default_role: str | None = None,
    default_attempt_index: int | None = None,
    default_timestamp: datetime | None = None,
    default_source: str | None = None,
) -> Finding:
    if isinstance(finding, Finding):
        payload = finding.model_dump(
            mode="json",
            by_alias=True,
            round_trip=True,
            exclude_computed_fields=True,
        )
    else:
        payload = dict(finding)
    evidence_value = payload.get("evidence_refs", payload.get("path", []))
    evidence_refs: list[str]
    if isinstance(evidence_value, str):
        evidence_refs = [evidence_value]
    elif isinstance(evidence_value, list):
        evidence_refs = [str(item) for item in evidence_value]
    else:
        evidence_refs = []
    message = _as_str(payload.get("message", "unspecified finding"))
    source_value = (
        _as_str(payload.get("source", default_source or "runtime")) or "runtime"
    )
    code = normalize_finding_code(
        _as_str(payload.get("category", payload.get("code", ""))),
        message=message,
        evidence_refs=evidence_refs,
        source=source_value,
    )
    stage_raw = payload.get("stage")
    if stage_raw is None:
        stage_raw = default_stage or default_role or ""
    role_raw = payload.get("role")
    if role_raw is None:
        role_raw = default_role or ""
    stage = _as_str(stage_raw).lower()
    role = _as_str(role_raw).lower()
    stage_value = stage or (role or None)
    role_value = role or None
    attempt_raw = payload.get("attempt_index")
    if attempt_raw is None:
        attempt_raw = default_attempt_index
    attempt_value = int(attempt_raw) if isinstance(attempt_raw, int) else None
    timestamp_value = (
        _to_datetime(payload.get("timestamp"))
        or _to_datetime(payload.get("occurred_at"))
        or default_timestamp
    )
    remediation_hint_raw = payload.get("remediation_hint", payload.get("hint"))
    remediation_hint = (
        None if remediation_hint_raw is None else _as_str(remediation_hint_raw) or None
    )
    return Finding(
        run_id=run_id,
        severity=_as_severity(payload.get("severity", FindingSeverity.ERROR)),
        category=code,
        message=message,
        evidence_refs=evidence_refs,
        remediation_hint=remediation_hint,
        source=source_value,
        stage=stage_value,
        role=role_value,
        attempt_index=attempt_value,
        timestamp=timestamp_value,
    )


def normalize_findings(
    findings: Sequence[Finding | Mapping[str, Any]],
    *,
    run_id: str,
    default_stage: str | None = None,
    default_role: str | None = None,
    default_attempt_index: int | None = None,
    default_timestamp: datetime | None = None,
    default_source: str | None = None,
) -> list[Finding]:
    return [
        normalize_finding(
            item,
            run_id=run_id,
            default_stage=default_stage,
            default_role=default_role,
            default_attempt_index=default_attempt_index,
            default_timestamp=default_timestamp,
            default_source=default_source,
        )
        for item in findings
    ]


def sorted_findings_for_classification(findings: Sequence[Finding]) -> list[Finding]:
    # AI-ANCHOR: failure-classifier: stable sort key enforces deterministic
    # taxonomy outputs across replay/restart runs.
    return sorted(
        findings,
        key=lambda item: (
            "" if item.timestamp is None else item.timestamp.isoformat(),
            -1 if item.attempt_index is None else int(item.attempt_index),
            "" if item.stage is None else str(item.stage),
            str(item.code),
            str(item.source),
            str(item.message),
        ),
    )


def _matches(rule: Mapping[str, Any], finding: Finding) -> bool:
    codes = rule.get("codes")
    if isinstance(codes, set):
        return finding.code in codes
    return False


def classify_failure(
    *,
    run_status: str,
    findings: Sequence[Finding],
) -> dict[str, Any]:
    ordered_findings = sorted_findings_for_classification(findings)
    score_by_category: dict[str, int] = defaultdict(int)
    stage_score: dict[str, int] = defaultdict(int)
    matched_code_counter: Counter[str] = Counter()
    triggered_rules: list[dict[str, Any]] = []

    for rule in _RULES:
        matched = [item for item in ordered_findings if _matches(rule, item)]
        if not matched:
            continue
        weighted = sum(
            _SEVERITY_WEIGHT.get(item.severity, 1) * int(rule["priority"])
            for item in matched
        )
        category = str(rule["category"])
        score_by_category[category] += weighted
        triggered_rules.append(
            {
                "rule_id": str(rule["rule_id"]),
                "category": category,
                "priority": int(rule["priority"]),
                "matched_codes": sorted({item.code for item in matched}),
                "matched_count": len(matched),
            }
        )
        for item in matched:
            matched_code_counter[item.code] += 1
            stage_key = item.stage or item.role or "unknown"
            stage_score[stage_key] += _SEVERITY_WEIGHT.get(item.severity, 1)

    normalized_status = _as_str(run_status).lower()
    if normalized_status == "failed" and not score_by_category:
        score_by_category["execution_failure"] = 1
        triggered_rules.append(
            {
                "rule_id": "R900_FAILED_STATUS",
                "category": "execution_failure",
                "priority": 1,
                "matched_codes": [],
                "matched_count": 0,
            }
        )

    ordered_categories = sorted(
        score_by_category.items(),
        key=lambda item: (
            -int(item[1]),
            FAILURE_CATEGORIES.index(item[0])
            if item[0] in FAILURE_CATEGORIES
            else len(FAILURE_CATEGORIES),
            item[0],
        ),
    )
    primary = ordered_categories[0][0] if ordered_categories else None
    secondary = [category for category, _ in ordered_categories[1:]]
    top_score = ordered_categories[0][1] if ordered_categories else 0
    second_score = ordered_categories[1][1] if len(ordered_categories) > 1 else 0
    confidence = 0.0
    if primary is not None:
        if top_score <= 0:
            confidence = 0.2
        else:
            margin = float(top_score - second_score) / float(top_score)
            confidence = round(min(0.99, max(0.3, 0.55 + (0.4 * margin))), 3)

    dominant_stage = None
    if stage_score:
        dominant_stage = sorted(
            stage_score.items(), key=lambda item: (-item[1], item[0])
        )[0][0]
    dominant_codes = [
        code
        for code, _ in sorted(
            matched_code_counter.items(),
            key=lambda item: (-item[1], item[0]),
        )[:5]
    ]
    if not dominant_codes and ordered_findings:
        dominant_codes = [
            code
            for code, _ in sorted(
                Counter(item.code for item in ordered_findings).items(),
                key=lambda item: (-item[1], item[0]),
            )[:5]
        ]

    triggered_rules_sorted = sorted(
        triggered_rules,
        key=lambda item: (-int(item["priority"]), str(item["rule_id"])),
    )
    rationale = (
        "no failure signals detected"
        if primary is None
        else (
            f"{primary} selected from {len(triggered_rules_sorted)} rule(s) "
            f"over {len(ordered_findings)} finding(s)"
        )
    )
    return {
        "auto_primary_category": primary,
        "auto_secondary_categories": secondary,
        "confidence": confidence,
        "dominant_stage": dominant_stage,
        "dominant_finding_codes": dominant_codes,
        "triggered_rules": triggered_rules_sorted,
        "rationale": rationale,
    }


def build_failure_summary(
    *,
    run_id: str,
    task_id: str,
    mode: str,
    run_status: str,
    findings: Sequence[Finding],
    model_identifiers: Mapping[str, str] | None = None,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    classification = classify_failure(
        run_status=run_status,
        findings=sorted_findings_for_classification(findings),
    )
    payload: dict[str, Any] = {
        "run_id": run_id,
        "task_id": task_id,
        "mode": mode,
        "run_status": run_status,
        "label_source": "auto",
        "generated_at": (
            _utc_now() if generated_at is None else generated_at.astimezone(UTC)
        ).isoformat(),
        **classification,
    }
    if model_identifiers:
        payload["model_identifiers"] = {
            str(key): str(model_identifiers[key]) for key in sorted(model_identifiers)
        }
    return payload


def render_failure_summary_markdown(summary: Mapping[str, Any]) -> str:
    primary = summary.get("auto_primary_category")
    secondary = summary.get("auto_secondary_categories", [])
    dominant_stage = summary.get("dominant_stage")
    dominant_codes = summary.get("dominant_finding_codes", [])
    if not isinstance(secondary, list):
        secondary = []
    if not isinstance(dominant_codes, list):
        dominant_codes = []
    lines = [
        "# Failure Summary",
        "",
        f"- run_id: {summary.get('run_id', 'unknown')}",
        f"- task_id: {summary.get('task_id', 'unknown')}",
        f"- mode: {summary.get('mode', 'unknown')}",
        f"- run_status: {summary.get('run_status', 'unknown')}",
        f"- label_source: {summary.get('label_source', 'auto')}",
        f"- auto_primary_category: {primary if primary is not None else 'none'}",
        f"- confidence: {summary.get('confidence', 0.0)}",
        f"- dominant_stage: {dominant_stage if dominant_stage is not None else 'none'}",
        f"- dominant_finding_codes: {', '.join(str(item) for item in dominant_codes) if dominant_codes else 'none'}",
        f"- auto_secondary_categories: {', '.join(str(item) for item in secondary) if secondary else 'none'}",
        "",
        "## Rationale",
        str(summary.get("rationale", "")),
        "",
    ]
    return "\n".join(lines)
