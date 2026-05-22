from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from spec2vision_agent_runtime import DeterministicMockLLMClient
from spec2vision_agent_runtime.roles.verification_meta import VerificationMetaRole


def _synthetic_payload() -> dict[str, Any]:
    return {
        "verifier_findings": [
            {
                "severity": "error",
                "category": "RULE_DATA_SPLIT",
                "message": "missing validation split",
                "evidence_refs": ["spec.data.datasets"],
                "source": "verifier",
            }
        ],
        "contract_findings": [
            {
                "severity": "warning",
                "code": "CONTRACT_OPTIONAL_FIELD",
                "message": "recommended field omitted",
                "path": "spec.pipeline.output_contract",
                "source": "contract",
            }
        ],
    }


def _execute(role: VerificationMetaRole, artifact_root: Path, payload: dict[str, Any]):
    return role.execute(
        run_id="run-vmeta-001",
        task_id="task-vmeta-001",
        normalized_spec=payload,
        artifact_root=artifact_root,
        context="verification context",
        attempt_index=0,
        max_retries=2,
        spec_version="cv-spec/v0.1",
        prompt="verification meta prompt",
        context_keys=tuple(sorted(payload.keys())),
        round_index=1,
        incoming_handoff=None,
    )


def test_verification_meta_writes_rule_trace_and_explanations(tmp_path: Path) -> None:
    role = VerificationMetaRole(llm_client=DeterministicMockLLMClient())
    artifact_root = tmp_path / "runs" / "run-vmeta-001" / "roles"

    result = _execute(role, artifact_root, _synthetic_payload())

    assert result.status == "success"
    assert set(result.artifacts) == {
        "verification_meta/llm_calls/attempt-00-call-01.json",
        "verification_meta/rule_trace.json",
        "verification_meta/explanations.md",
    }
    for relative_path in result.artifacts:
        assert (artifact_root / relative_path).exists()

    trace = json.loads(
        (artifact_root / "verification_meta/rule_trace.json").read_text(
            encoding="utf-8"
        )
    )
    assert "rules_fired" in trace
    assert isinstance(trace["rules_fired"], list)
    assert trace["rules_fired"]


def test_verification_meta_handles_empty_findings_non_blocking(tmp_path: Path) -> None:
    role = VerificationMetaRole(llm_client=DeterministicMockLLMClient())
    artifact_root = tmp_path / "runs" / "run-vmeta-empty" / "roles"

    result = _execute(
        role, artifact_root, {"verifier_findings": [], "contract_findings": []}
    )

    assert result.status == "success"
    trace = json.loads(
        (artifact_root / "verification_meta/rule_trace.json").read_text(
            encoding="utf-8"
        )
    )
    assert isinstance(trace["rules_fired"], list)
