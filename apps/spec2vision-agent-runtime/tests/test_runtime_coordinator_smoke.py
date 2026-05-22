from __future__ import annotations

import hashlib
import json
from pathlib import Path

from spec2vision_agent_kit.roles import AgentRole
from spec2vision_agent_runtime import DeterministicMockLLMClient
from spec2vision_agent_runtime.coordinator import RuntimeCoordinator
from spec2vision_agent_runtime.roles.base import ContractViolation


def _minimal_spec() -> dict[str, object]:
    return {
        "version": "cv-spec/v0.1",
        "task": {
            "id": "task-smoke-001",
            "title": "Runtime Smoke",
            "type": "detection",
        },
        "data": {
            "datasets": [
                {"name": "demo", "split": "train", "annotation_type": "bbox"},
                {"name": "demo", "split": "val", "annotation_type": "bbox"},
            ],
            "modalities": ["image"],
        },
        "pipeline": {
            "stages": ["ingest", "preprocess", "train", "evaluate"],
        },
    }


def test_runtime_coordinator_architect_generator_smoke(
    tmp_path: Path, monkeypatch
) -> None:
    from spec2vision_agent_runtime import coordinator as coordinator_module

    monkeypatch.setattr(
        coordinator_module,
        "ordered_roles",
        lambda override=None: (
            AgentRole.ARCHITECT,
            AgentRole.GENERATOR,
        ),
    )

    coordinator = RuntimeCoordinator(
        llm_client=DeterministicMockLLMClient(),
        max_rounds=4,
        max_role_retries=1,
        retry_backoff_ms=0,
        halt_on_contract_violation=True,
        enable_trace_logging=False,
    )
    run_root = tmp_path / "runs" / "run-smoke-001"
    result = coordinator.run_execution(
        run_id="run-smoke-001",
        task_id="task-smoke-001",
        spec=_minimal_spec(),
        artifact_root=run_root,
        run_history=[],
        failure_patterns=[],
    )

    assert result.halted is False
    assert len(result.steps) == 2
    assert [step.role for step in result.steps] == ["architect", "generator"]
    assert [step.attempt_index for step in result.steps] == [0, 0]
    for step in result.steps:
        assert step.started_at is not None
        assert step.ended_at is not None
        assert step.duration_ms >= 0.0
        assert step.ended_at >= step.started_at
        if step.log is not None:
            assert len(step.log) <= 50000
        assert step.prompt_chars > 0
        assert step.context_chars > 0
        assert step.output_chars >= 0
        assert step.estimated_tokens_prompt > 0
        assert step.estimated_tokens_output > 0
        assert step.estimated_tokens_prompt > 0

    assert result.produced_artifacts
    for relative_path in result.produced_artifacts:
        assert (run_root / relative_path).exists()
    assert "roles/architect/trace.json" in result.produced_artifacts
    assert "roles/generator/trace.json" in result.produced_artifacts

    assert "context/context.txt" in result.produced_artifacts
    assert "context/context_manifest.json" in result.produced_artifacts
    context_text = (run_root / "context/context.txt").read_text(encoding="utf-8")
    context_manifest = json.loads(
        (run_root / "context/context_manifest.json").read_text(encoding="utf-8")
    )
    assert context_manifest["run_id"] == "run-smoke-001"
    assert context_manifest["role"] == "generator"
    assert context_manifest["prompt_template_id"] == "spec2vision.prompts.generator"
    assert context_manifest["prompt_template_version"] == "1.0.0"
    assert [item["layer_id"] for item in context_manifest["layers"]] == [
        "task",
        "domain",
        "data",
        "history",
        "known_failure_patterns",
        "role_instructions",
    ]
    expected_sha = hashlib.sha256(context_text.encode("utf-8")).hexdigest()
    assert context_manifest["context_sha256"] == expected_sha
    prompt_manifest_rel = context_manifest.get("prompt_manifest_path")
    assert isinstance(prompt_manifest_rel, str) and prompt_manifest_rel
    assert (run_root / prompt_manifest_rel).exists()

    for role in ("architect", "generator"):
        trace_path = run_root / "roles" / role / "trace.json"
        assert trace_path.exists()
        trace_payload = json.loads(trace_path.read_text(encoding="utf-8"))
        for key in (
            "role",
            "attempt_index",
            "status",
            "started_at",
            "ended_at",
            "duration_ms",
            "prompt_manifest_path",
            "context_manifest_path",
            "prompt_chars",
            "context_chars",
            "output_chars",
            "estimated_tokens_prompt",
            "estimated_tokens_output",
            "stdout_excerpt",
            "stderr_excerpt",
        ):
            assert key in trace_payload
        assert trace_payload["role"] == role
        assert int(trace_payload["prompt_chars"]) >= int(trace_payload["context_chars"])
        assert len(trace_payload["stdout_excerpt"]) <= 4000
        assert len(trace_payload["stderr_excerpt"]) <= 4000


def test_runtime_coordinator_injects_failure_context_on_retry(
    tmp_path: Path, monkeypatch
) -> None:
    from spec2vision_agent_runtime import coordinator as coordinator_module

    monkeypatch.setattr(
        coordinator_module,
        "ordered_roles",
        lambda override=None: (
            AgentRole.ARCHITECT,
            AgentRole.GENERATOR,
        ),
    )

    llm_client = DeterministicMockLLMClient(fail_first_by_role={"generator": 1})
    coordinator = RuntimeCoordinator(
        llm_client=llm_client,
        max_rounds=4,
        max_role_retries=1,
        retry_backoff_ms=0,
        halt_on_contract_violation=True,
        enable_trace_logging=False,
    )
    run_root = tmp_path / "runs" / "run-smoke-retry-context"
    result = coordinator.run_execution(
        run_id="run-smoke-retry-context",
        task_id="task-smoke-001",
        spec=_minimal_spec(),
        artifact_root=run_root,
        run_history=[],
        failure_patterns=[],
    )

    assert result.halted is False
    generator_calls = [
        call
        for call in llm_client.calls
        if str(call.get("metadata", {}).get("role", "")) == "generator"
    ]
    assert generator_calls
    rendered_prompt = str(generator_calls[0].get("rendered_prompt", ""))
    assert "RetryFailureContext:" in rendered_prompt
    assert "latest_failure_code" in rendered_prompt


def test_runtime_coordinator_persists_canonical_context_when_halting_early(
    tmp_path: Path, monkeypatch
) -> None:
    from spec2vision_agent_runtime import coordinator as coordinator_module

    class _FailingGeneratorRole:
        def __init__(self, llm_client) -> None:
            self._llm_client = llm_client

        def execute(self, **kwargs):
            raise ContractViolation("forced generator halt")

    monkeypatch.setattr(
        coordinator_module,
        "ordered_roles",
        lambda override=None: (
            AgentRole.ARCHITECT,
            AgentRole.GENERATOR,
        ),
    )
    monkeypatch.setitem(
        coordinator_module.ROLE_HANDLER_MAP,
        AgentRole.GENERATOR,
        _FailingGeneratorRole,
    )

    coordinator = RuntimeCoordinator(
        llm_client=DeterministicMockLLMClient(),
        max_rounds=4,
        max_role_retries=0,
        retry_backoff_ms=0,
        halt_on_contract_violation=True,
        enable_trace_logging=False,
    )
    run_root = tmp_path / "runs" / "run-smoke-halt-context"
    result = coordinator.run_execution(
        run_id="run-smoke-halt-context",
        task_id="task-smoke-001",
        spec=_minimal_spec(),
        artifact_root=run_root,
        run_history=[],
        failure_patterns=[],
    )

    assert result.halted is True
    assert result.halt_reason == "contract_violation"
    assert "context/context.txt" in result.produced_artifacts
    assert "context/context_manifest.json" in result.produced_artifacts
    context_manifest = json.loads(
        (run_root / "context/context_manifest.json").read_text(encoding="utf-8")
    )
    assert context_manifest["run_id"] == "run-smoke-halt-context"
    assert context_manifest["role"] == "generator"
    assert context_manifest["prompt_template_id"] == "spec2vision.prompts.generator"


def test_runtime_coordinator_filters_disabled_roles(tmp_path: Path) -> None:
    coordinator = RuntimeCoordinator(
        llm_client=DeterministicMockLLMClient(),
        max_rounds=8,
        max_role_retries=1,
        retry_backoff_ms=0,
        halt_on_contract_violation=True,
        enable_trace_logging=False,
    )
    run_root = tmp_path / "runs" / "run-smoke-no-critic"
    result = coordinator.run_execution(
        run_id="run-smoke-no-critic",
        task_id="task-smoke-001",
        spec=_minimal_spec(),
        artifact_root=run_root,
        run_history=[],
        failure_patterns=[],
        disabled_roles=["critic"],
    )

    assert result.halted is False
    executed_roles = [step.role for step in result.steps]
    assert "critic" not in executed_roles
    assert "verification_meta" in executed_roles
    assert not (run_root / "roles" / "critic").exists()
