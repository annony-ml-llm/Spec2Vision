from __future__ import annotations

from datetime import UTC, datetime

from spec2vision_core.contracts import Finding
from spec2vision_core.enums import FindingSeverity
from spec2vision_core.failures import (
    build_failure_summary,
    classify_failure,
    normalize_finding,
    normalize_finding_code,
    sorted_findings_for_classification,
)


def test_normalize_finding_code_maps_legacy_codes() -> None:
    assert (
        normalize_finding_code("CVSPEC_MISSING_BLOCK") == "SPEC_REQUIRED_FIELD_MISSING"
    )
    assert (
        normalize_finding_code("VRF_TRACKING_METRIC_MISSING")
        == "EVAL_REQUIRED_METRIC_MISSING"
    )
    assert (
        normalize_finding_code(
            "RUNTIME_ERROR",
            message="No module named torch",
            source="tester",
        )
        == "RUNTIME_IMPORT_ERROR"
    )
    assert (
        normalize_finding_code(
            "LLM_REQUEST_FAILED",
            message="llm endpoint error 429",
            source="architect",
        )
        == "LLM_CALL_FAILED"
    )


def test_normalize_finding_applies_stage_attempt_and_timestamp_defaults() -> None:
    timestamp = datetime(2026, 2, 20, 12, 30, tzinfo=UTC)
    finding = normalize_finding(
        {
            "severity": "error",
            "code": "DATASET_PATH_UNREACHABLE",
            "message": "dataset path does not exist",
            "path": "/tmp/missing",
        },
        run_id="run-failure-001",
        default_stage="data_validator",
        default_role="data_validator",
        default_attempt_index=1,
        default_timestamp=timestamp,
        default_source="data_validator",
    )
    assert finding.code == "DATASET_MISSING"
    assert finding.stage == "data_validator"
    assert finding.role == "data_validator"
    assert finding.attempt_index == 1
    assert finding.timestamp == timestamp


def test_classification_is_deterministic_after_sorting() -> None:
    findings = [
        Finding(
            run_id="run-classify-001",
            severity=FindingSeverity.ERROR,
            category="EVAL_REQUIRED_METRIC_MISSING",
            message="metric is missing",
            stage="verification",
            attempt_index=0,
            timestamp=datetime(2026, 2, 20, 12, 1, tzinfo=UTC),
        ),
        Finding(
            run_id="run-classify-001",
            severity=FindingSeverity.ERROR,
            category="PYTEST_FAILED",
            message="pytest failed",
            stage="tester",
            attempt_index=0,
            timestamp=datetime(2026, 2, 20, 12, 0, tzinfo=UTC),
        ),
    ]
    reversed_findings = list(reversed(findings))
    sorted_one = sorted_findings_for_classification(findings)
    sorted_two = sorted_findings_for_classification(reversed_findings)
    assert [item.code for item in sorted_one] == [item.code for item in sorted_two]

    first = classify_failure(run_status="failed", findings=findings)
    second = classify_failure(run_status="failed", findings=reversed_findings)
    assert first == second
    assert first["auto_primary_category"] == "evaluation_misalignment"
    assert "execution_failure" in first["auto_secondary_categories"]


def test_build_failure_summary_sets_auto_label_source() -> None:
    payload = build_failure_summary(
        run_id="run-summary-001",
        task_id="paper-001",
        mode="spec2vision",
        run_status="failed",
        findings=[],
        generated_at=datetime(2026, 2, 21, 8, 0, tzinfo=UTC),
    )
    assert payload["label_source"] == "auto"
    assert payload["run_id"] == "run-summary-001"
    assert payload["generated_at"] == "2026-02-21T08:00:00+00:00"
