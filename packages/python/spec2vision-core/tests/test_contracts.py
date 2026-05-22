from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from spec2vision_core.contracts import Artifact, Finding, Report, RoleStep, RunContract
from spec2vision_core.enums import RoleStepStatus, RunStatus


EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize(
    ("example_name", "model_type"),
    [
        ("run_contract_example.json", RunContract),
        ("role_step_example.json", RoleStep),
        ("artifact_example.json", Artifact),
        ("finding_example.json", Finding),
        ("report_example.json", Report),
    ],
)
def test_contract_examples_round_trip(
    example_name: str,
    model_type: type[RunContract | RoleStep | Artifact | Finding | Report],
) -> None:
    payload = (EXAMPLES_DIR / example_name).read_text(encoding="utf-8").strip()
    parsed = model_type.from_canonical_json(payload)
    canonical_json = parsed.to_canonical_json()
    reparsed = model_type.from_canonical_json(canonical_json)
    assert reparsed == parsed


@pytest.mark.parametrize(
    ("example_name", "model_type"),
    [
        ("run_contract_example.json", RunContract),
        ("role_step_example.json", RoleStep),
        ("artifact_example.json", Artifact),
        ("finding_example.json", Finding),
        ("report_example.json", Report),
    ],
)
def test_contract_examples_are_canonical_sources_of_truth(
    example_name: str,
    model_type: type[RunContract | RoleStep | Artifact | Finding | Report],
) -> None:
    payload = (EXAMPLES_DIR / example_name).read_text(encoding="utf-8").strip()
    parsed = model_type.from_canonical_json(payload)
    dump_one = parsed.to_canonical_json()
    dump_two = parsed.to_canonical_json()
    assert dump_one == dump_two
    assert dump_one == payload


def test_invalid_run_status_fails_validation() -> None:
    with pytest.raises(ValidationError):
        RunContract.model_validate(
            {
                "run_id": "run-bad-001",
                "created_at": "2026-02-15T12:00:00Z",
                "updated_at": "2026-02-15T12:00:00Z",
                "status": "bad-status",
                "cv_spec_version": "cv-spec/v0.1",
                "contract_version": "run_contract@0.2.0",
                "config_snapshot": {},
                "steps": [],
                "artifacts": [],
                "reports": [],
                "halt_reason": None,
            }
        )


def test_invalid_role_step_status_fails_validation() -> None:
    with pytest.raises(ValidationError):
        RoleStep.model_validate(
            {
                "step_id": "step-bad-001",
                "run_id": "run-bad-001",
                "role": "architect",
                "attempt_index": 0,
                "status": "unknown-step-status",
                "started_at": "2026-02-15T12:00:00Z",
                "ended_at": "2026-02-15T12:00:01Z",
                "input_summary": {"task_id": "task-001"},
                "output_ref": {"artifact_ids": []},
                "error": None,
                "contract_version": "role_step@0.2.0",
            }
        )


def test_invalid_artifact_kind_fails_validation() -> None:
    with pytest.raises(ValidationError):
        Artifact.model_validate(
            {
                "artifact_id": "artifact-bad-001",
                "run_id": "run-bad-001",
                "producer_role": "architect",
                "kind": "binary_blob",
                "relative_path": "roles/architect/output.bin",
                "checksum": None,
                "size_bytes": 0,
                "mime_type": "application/octet-stream",
                "created_at": "2026-02-15T12:00:00Z",
                "metadata": {},
                "contract_version": "artifact@0.2.0",
            }
        )


def test_invalid_finding_severity_fails_validation() -> None:
    with pytest.raises(ValidationError):
        Finding.model_validate(
            {
                "finding_id": "finding-bad-001",
                "run_id": "run-bad-001",
                "severity": "urgent",
                "category": "BAD_SEVERITY",
                "message": "invalid severity",
                "evidence_refs": [],
                "remediation_hint": None,
                "contract_version": "finding@0.2.0",
            }
        )


def test_existing_run_status_enum_is_preserved() -> None:
    assert RunStatus.COMPLETED.value == "completed"
    assert RunStatus.CANCELLED.value == "cancelled"


def test_role_step_status_supports_skipped() -> None:
    parsed = RoleStep.model_validate(
        {
            "step_id": "step-skip-001",
            "run_id": "run-skip-001",
            "role": "tester",
            "attempt_index": 0,
            "status": "skipped",
            "started_at": "2026-02-15T12:00:00Z",
            "ended_at": "2026-02-15T12:00:00Z",
            "input_summary": {"reason": "upstream failure"},
            "output_ref": None,
            "error": None,
            "contract_version": "role_step@0.2.0",
        }
    )
    assert parsed.status is RoleStepStatus.SKIPPED


def test_run_contract_accepts_unknown_fields_for_forward_compatibility() -> None:
    payload = RunContract.model_validate(
        {
            "run_id": "run-extra-001",
            "created_at": "2026-02-15T12:00:00Z",
            "updated_at": "2026-02-15T12:01:00Z",
            "status": "running",
            "cv_spec_version": "cv-spec/v0.1",
            "contract_version": "run_contract@0.2.0",
            "config_snapshot": {},
            "steps": [],
            "artifacts": [],
            "reports": [],
            "halt_reason": None,
            "future_field": {"schema": "run_contract@0.3.0"},
        }
    )
    assert payload.model_extra is not None
    assert "future_field" in payload.model_extra


def test_run_contract_loads_legacy_payload_shape() -> None:
    parsed = RunContract.model_validate(
        {
            "run_id": "run-legacy-001",
            "task_id": "task-legacy",
            "status": "running",
            "spec_version": "cv-spec/v0.1",
            "created_at": "2026-02-15T12:00:00Z",
            "updated_at": "2026-02-15T12:01:00Z",
            "role_progression": [
                {
                    "role": "architect",
                    "summary": "legacy summary",
                    "status": "completed",
                    "attempt_count": 1,
                    "duration_ms": 100.0,
                }
            ],
            "artifacts": [
                {
                    "kind": "generated",
                    "path": "roles/architect/pipeline_plan.json",
                    "source_role": "architect",
                    "version": "phase2-v1",
                    "checksum_sha256": None,
                    "bytes_size": 512,
                }
            ],
            "validation_findings": [
                {
                    "severity": "warning",
                    "code": "LEGACY_WARNING",
                    "path": "spec.task",
                    "message": "legacy finding",
                    "hint": "legacy remediation",
                    "source": "contract",
                }
            ],
            "verification_report": {
                "findings": [],
                "error_count": 0,
                "warning_count": 0,
                "info_count": 0,
                "passed": True,
            },
            "evaluation_report": {
                "scorecard": {"task_success": 1.0},
                "passed": True,
                "gate_results": {"functional_success": True},
                "notes": ["legacy payload"],
            },
            "logs": [],
            "error_message": None,
        }
    )
    assert parsed.cv_spec_version == "cv-spec/v0.1"
    assert parsed.steps
    assert parsed.role_progression
