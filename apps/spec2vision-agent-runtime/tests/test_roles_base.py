from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import yaml

from spec2vision_agent_runtime.roles.base import (
    ContractViolation,
    GenerationFailure,
    IntegrationFailure,
    LLMCallFailure,
    LLMHallucinatedPaths,
    LLMMissingRequiredArtifacts,
    LLMOutputSchemaInvalid,
    RoleExecutionResult,
    ToolFailure,
    bounded_log,
    exception_to_finding,
    write_json_artifact,
    write_text_artifact,
    write_yaml_artifact,
)
from spec2vision_core.enums import FindingSeverity


def test_role_execution_result_matches_step_schema_fields() -> None:
    now = datetime(2026, 2, 16, 12, 0, tzinfo=UTC)
    result = RoleExecutionResult(
        role="architect",
        status="completed",
        attempt_index=0,
        attempt_count=1,
        started_at=now,
        ended_at=now,
        duration_ms=12.5,
        summary="done",
        log="ok",
        handoff_to="generator",
        artifacts=("architect/architecture_plan.md",),
    )

    assert result.role == "architect"
    assert result.status == "completed"
    assert result.attempt_index == 0
    assert result.attempt_count == 1
    assert result.summary == "done"
    assert result.handoff_to == "generator"


def test_bounded_log_truncates_deterministically() -> None:
    text = "A" * 40
    rendered = bounded_log(text, max_chars=20)

    assert len(rendered) <= 20
    assert rendered.endswith("...[truncated 20 chars]") or len(rendered) == 20
    assert bounded_log(text, max_chars=20) == rendered


def test_artifact_writers_write_text_json_and_yaml(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"

    text_rel = write_text_artifact(root, "generator/README.md", "hello\n")
    json_rel = write_json_artifact(root, "generator/config.json", {"b": 2, "a": 1})
    yaml_rel = write_yaml_artifact(root, "generator/spec.yaml", {"z": 3, "a": 1})

    assert text_rel == "generator/README.md"
    assert json_rel == "generator/config.json"
    assert yaml_rel == "generator/spec.yaml"

    assert (root / text_rel).read_text(encoding="utf-8") == "hello\n"
    assert json.loads((root / json_rel).read_text(encoding="utf-8")) == {"a": 1, "b": 2}
    assert yaml.safe_load((root / yaml_rel).read_text(encoding="utf-8")) == {
        "a": 1,
        "z": 3,
    }


def test_artifact_writer_blocks_parent_path_traversal(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"

    try:
        write_text_artifact(root, "../outside.txt", "x")
    except ValueError as exc:
        assert "must not traverse upward" in str(exc)
    else:
        raise AssertionError("expected ValueError for upward traversal")


def test_exception_to_finding_maps_category_and_hint() -> None:
    finding = exception_to_finding(
        ContractViolation("missing output"),
        run_id="run-123",
        evidence_refs=["roles/architect"],
    )

    assert finding.run_id == "run-123"
    assert finding.severity == FindingSeverity.ERROR
    assert finding.category == "CONTRACT_OUTPUT_MISSING"
    assert finding.evidence_refs == ["roles/architect"]
    assert finding.remediation_hint is not None


def test_exception_to_finding_default_runtime_error_mapping() -> None:
    finding = exception_to_finding(RuntimeError("boom"))

    assert finding.category == "ROLE_EXECUTION_FAILED"
    assert finding.severity == FindingSeverity.ERROR


def test_exception_to_finding_specific_mappings() -> None:
    assert exception_to_finding(ToolFailure("tool")).category == "TOOL_EXECUTION_FAILED"
    assert (
        exception_to_finding(GenerationFailure("gen")).category
        == "ROLE_EXECUTION_FAILED"
    )
    assert (
        exception_to_finding(IntegrationFailure("integration")).category
        == "INTEGRATION_FAILURE"
    )
    assert exception_to_finding(LLMCallFailure("llm")).category == "LLM_CALL_FAILED"
    assert (
        exception_to_finding(LLMOutputSchemaInvalid("bad schema")).category
        == "LLM_OUTPUT_SCHEMA_INVALID"
    )
    assert (
        exception_to_finding(LLMMissingRequiredArtifacts("missing")).category
        == "LLM_MISSING_REQUIRED_ARTIFACTS"
    )
    assert (
        exception_to_finding(LLMHallucinatedPaths("bad path")).category
        == "LLM_HALLUCINATED_PATHS"
    )
