from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from spec2vision_agent_runtime import DeterministicMockLLMClient
from spec2vision_agent_runtime.llm import LLMResponse, LLMUsage
from spec2vision_agent_runtime.roles.critic import CriticRole


def _failed_run_input() -> dict[str, Any]:
    return {
        "status": "failed",
        "error_message": "pytest smoke test failed",
        "findings": [
            {
                "severity": "error",
                "category": "TEST_FAILURE",
                "message": "pipeline dry run exited non-zero",
                "evidence_refs": ["tester/test_report.json"],
                "source": "tester",
            }
        ],
    }


def _seed_failed_tester_report(artifact_root: Path) -> None:
    (artifact_root / "tester").mkdir(parents=True, exist_ok=True)
    (artifact_root / "tester" / "test_report.json").write_text(
        '{"status":"failed"}\n',
        encoding="utf-8",
    )


def _critic_payload_text(
    *,
    mode: str,
    actions: list[dict[str, str]] | None,
    fenced: bool = False,
) -> str:
    remediation_plan: dict[str, Any] = {"mode": mode}
    if actions is not None:
        remediation_plan["actions"] = actions
    payload = {
        "analysis_md": "# Critic Analysis\n\nDeterministic test payload.\n",
        "remediation_plan": remediation_plan,
        "evidence_index": {
            "evidence": [{"type": "artifact", "path": "tester/test_report.json"}],
            "highlights": ["deterministic highlight"],
        },
    }
    raw = json.dumps(payload, ensure_ascii=True)
    if not fenced:
        return raw
    return f"```json\n{raw}\n```"


def _valid_action() -> dict[str, str]:
    return {
        "action_id": "A-001",
        "target_file": "generator/src/project/main.py",
        "change_type": "logic_fix",
        "rationale": "address observed failure",
    }


class _SequentialMockLLMClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    @property
    def config_snapshot(self) -> dict[str, Any]:
        return {
            "provider": "mock",
            "model": "mock-seq",
            "transport": "mock",
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 1024,
            "seed": 0,
            "timeout_seconds": 1.0,
            "api_key_configured": False,
            "token_estimate_chars_per_token": 4,
        }

    def complete(
        self,
        *,
        messages: list[dict[str, str] | tuple[str, str]],
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        index = len(self.calls)
        if not self._responses:
            text = "{}"
        elif index >= len(self._responses):
            text = self._responses[-1]
        else:
            text = self._responses[index]
        normalized_messages: list[dict[str, str]] = []
        for item in messages:
            if isinstance(item, tuple):
                role, content = item
                normalized_messages.append(
                    {
                        "role": str(role).strip().lower() or "user",
                        "content": str(content),
                    }
                )
                continue
            normalized_messages.append(
                {
                    "role": str(item.get("role", "user")).strip().lower() or "user",
                    "content": str(item.get("content", "")),
                }
            )
        rendered_prompt = "\n".join(
            item["content"] for item in normalized_messages if item["content"]
        )
        prompt_tokens = max(1, (len(rendered_prompt) + 3) // 4)
        completion_tokens = max(1, (len(text) + 3) // 4)
        usage = LLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated=True,
        )
        started_at = datetime.now(tz=UTC).isoformat()
        ended_at = datetime.now(tz=UTC).isoformat()
        call_record = {
            "provider": "mock",
            "model": "mock-seq",
            "transport": "mock",
            "started_at": started_at,
            "ended_at": ended_at,
            "latency_ms": 1.0,
            "messages": normalized_messages,
            "rendered_prompt": rendered_prompt,
            "decoding_params": {
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": 1024,
                "seed": 0,
            },
            "response_text": text,
            "usage": usage.to_dict(),
            "metadata": {} if metadata is None else dict(metadata),
            "raw_response": {"mock": True},
            "error": None,
        }
        self.calls.append(call_record)
        return LLMResponse(
            text=text,
            usage=usage,
            latency_ms=1.0,
            provider="mock",
            model="mock-seq",
            transport="mock",
            call_record=call_record,
        )


def _execute(role: CriticRole, artifact_root: Path, payload: dict[str, Any]):
    return role.execute(
        run_id="run-critic-001",
        task_id="task-critic-001",
        normalized_spec=payload,
        artifact_root=artifact_root,
        context="tester: failed with traceback excerpt ...",
        attempt_index=0,
        max_retries=2,
        spec_version="cv-spec/v0.1",
        prompt="critic prompt",
        context_keys=tuple(sorted(payload.keys())),
        round_index=1,
        incoming_handoff=None,
    )


def test_critic_failed_run_generates_all_artifacts_and_valid_json(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-critic-001" / "roles"
    _seed_failed_tester_report(artifact_root)

    role = CriticRole(llm_client=DeterministicMockLLMClient())
    result = _execute(role, artifact_root, _failed_run_input())

    expected = {
        "critic/llm_calls/attempt-00-call-01.json",
        "critic/failure_analysis.md",
        "critic/remediation_plan.json",
        "critic/evidence_index.json",
    }
    assert expected.issubset(set(result.artifacts))
    for relative_path in expected:
        assert (artifact_root / relative_path).exists()

    remediation = json.loads(
        (artifact_root / "critic/remediation_plan.json").read_text(encoding="utf-8")
    )
    evidence = json.loads(
        (artifact_root / "critic/evidence_index.json").read_text(encoding="utf-8")
    )

    assert remediation["mode"] == "failure"
    assert isinstance(remediation["actions"], list)
    assert remediation["actions"]
    action = remediation["actions"][0]
    assert {"action_id", "target_file", "change_type", "rationale"}.issubset(
        set(action.keys())
    )
    assert isinstance(evidence["evidence"], list)


def test_critic_success_mode_allows_empty_actions(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-critic-success-empty-actions" / "roles"
    payload = _critic_payload_text(mode="success", actions=[])
    role = CriticRole(
        llm_client=DeterministicMockLLMClient(custom_text_by_role={"critic": payload})
    )
    success_payload = {"status": "completed", "findings": []}

    result = _execute(role, artifact_root, success_payload)

    assert result.status == "success"
    remediation = json.loads(
        (artifact_root / "critic/remediation_plan.json").read_text(encoding="utf-8")
    )
    assert remediation["mode"] == "success"
    assert remediation["actions"] == []
    assert result.metadata["json_repair_attempted"] is False
    assert result.metadata["json_repair_succeeded"] is False
    assert result.metadata["initial_parse_error"] == ""
    assert result.metadata["initial_response_had_fences"] is False
    assert result.metadata["llm_call_count"] == 1


def test_critic_failure_missing_actions_triggers_one_repair_retry(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-critic-repair-success" / "roles"
    _seed_failed_tester_report(artifact_root)
    first = _critic_payload_text(mode="failure", actions=None)
    second = _critic_payload_text(mode="failure", actions=[_valid_action()])
    role = CriticRole(llm_client=_SequentialMockLLMClient([first, second]))

    result = _execute(role, artifact_root, _failed_run_input())

    assert result.status == "success"
    assert result.metadata["json_repair_attempted"] is True
    assert result.metadata["json_repair_succeeded"] is True
    assert result.metadata["initial_parse_error"] != ""
    assert result.metadata["llm_call_count"] == 2
    assert "critic/llm_calls/attempt-00-call-01.json" in set(result.artifacts)
    assert "critic/llm_calls/attempt-00-call-02.json" in set(result.artifacts)
    assert "critic/llm_calls/attempt-00-call-03.json" not in set(result.artifacts)
    remediation = json.loads(
        (artifact_root / "critic/remediation_plan.json").read_text(encoding="utf-8")
    )
    assert remediation["mode"] == "failure"
    assert remediation["actions"]

    repair_call = json.loads(
        (artifact_root / "critic/llm_calls/attempt-00-call-02.json").read_text(
            encoding="utf-8"
        )
    )
    rendered_prompt = str(repair_call.get("rendered_prompt", ""))
    assert "Validation error:" in rendered_prompt
    assert "Malformed response:" in rendered_prompt
    assert "Return VALID JSON only." in rendered_prompt


def test_critic_repair_failure_returns_failed(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-critic-repair-failed" / "roles"
    _seed_failed_tester_report(artifact_root)
    first = _critic_payload_text(mode="failure", actions=None)
    second = _critic_payload_text(mode="failure", actions=None)
    role = CriticRole(llm_client=_SequentialMockLLMClient([first, second]))

    result = _execute(role, artifact_root, _failed_run_input())

    assert result.status == "failed"
    assert result.metadata["json_repair_attempted"] is True
    assert result.metadata["json_repair_succeeded"] is False
    assert result.metadata["initial_parse_error"] != ""
    assert result.metadata["llm_call_count"] == 2
    assert int(result.metadata["llm_prompt_tokens"]) > 0
    assert int(result.metadata["llm_completion_tokens"]) > 0
    assert int(result.metadata["llm_total_tokens"]) > 0
    assert float(result.metadata["llm_latency_ms"]) > 0.0
    assert "critic/llm_calls/attempt-00-call-01.json" in set(result.artifacts)
    assert "critic/llm_calls/attempt-00-call-02.json" in set(result.artifacts)
    assert "critic/remediation_plan.json" not in set(result.artifacts)


def test_critic_fenced_json_payload_works(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-critic-fenced-json" / "roles"
    _seed_failed_tester_report(artifact_root)
    payload = _critic_payload_text(
        mode="failure", actions=[_valid_action()], fenced=True
    )
    role = CriticRole(
        llm_client=DeterministicMockLLMClient(custom_text_by_role={"critic": payload})
    )

    result = _execute(role, artifact_root, _failed_run_input())

    assert result.status == "success"
    assert result.metadata["initial_response_had_fences"] is True
    assert result.metadata["json_repair_attempted"] is False
    assert result.metadata["json_repair_succeeded"] is False
    assert result.metadata["llm_call_count"] == 1
