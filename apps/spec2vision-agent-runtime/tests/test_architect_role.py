from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from spec2vision_agent_runtime import DeterministicMockLLMClient
from spec2vision_agent_runtime.llm import LLMClient, LLMConfig
from spec2vision_agent_runtime.roles.architect import ArchitectRole
from spec2vision_agent_runtime.roles.base import (
    ContractViolation,
    LLMCallFailure,
    LLMOutputSchemaInvalid,
)


def _minimal_spec() -> dict[str, Any]:
    return {
        "version": "cv-spec/v0.1",
        "task": {
            "id": "task-arch-001",
            "title": "Architect Runtime Test",
            "type": "detection",
        },
        "domain": {
            "constraints": ["latency_p95_ms <= 50", "no external network access"],
        },
        "data": {
            "modalities": ["image"],
            "datasets": [
                {"name": "demo", "split": "train", "annotation_type": "bbox"},
                {"name": "demo", "split": "val", "annotation_type": "bbox"},
            ],
        },
        "pipeline": {
            "stages": ["ingest", "preprocess", "train", "evaluate"],
        },
    }


def _execute(
    role: ArchitectRole, artifact_root: Path, normalized_spec: Mapping[str, Any]
):
    return role.execute(
        run_id="run-arch-001",
        task_id="task-arch-001",
        normalized_spec=normalized_spec,
        artifact_root=artifact_root,
        context="runtime context",
        attempt_index=0,
        max_retries=2,
        spec_version="cv-spec/v0.1",
        prompt="architect prompt",
        context_keys=tuple(sorted(normalized_spec.keys())),
        round_index=1,
        incoming_handoff=None,
    )


def _endpoint_client() -> LLMClient:
    return LLMClient(
        LLMConfig(
            provider="glm",
            model="glm47",
            base_url="https://example.invalid/v1",
            api_key="test-key",
            transport=None,
            temperature=0.2,
            top_p=0.95,
            max_tokens=128,
            seed=7,
            timeout_seconds=5.0,
            token_estimate_chars_per_token=4,
            retry_max_attempts=3,
            retry_base_delay_seconds=1.0,
            retry_max_delay_seconds=8.0,
            retry_jitter_ratio=0.25,
        )
    )


def _valid_architect_payload() -> dict[str, Any]:
    return {
        "architecture_plan_md": "# Plan\n\nRetry-aware architect payload.\n",
        "module_map": {
            "nodes": [
                {"id": "entrypoint", "kind": "module", "description": "entrypoint"},
                {"id": "data", "kind": "module", "description": "data"},
                {"id": "model", "kind": "module", "description": "model"},
                {"id": "train", "kind": "module", "description": "train"},
                {"id": "eval", "kind": "module", "description": "eval"},
            ],
            "edges": [
                {"from": "entrypoint", "to": "data", "interface": "DatasetConfig"},
                {"from": "data", "to": "model", "interface": "BatchTensor"},
                {"from": "model", "to": "train", "interface": "TrainSpec"},
                {"from": "train", "to": "eval", "interface": "CheckpointRef"},
            ],
        },
        "interfaces_contract": {
            "contracts": {
                "entrypoint": {
                    "inputs": ["run_config"],
                    "outputs": ["pipeline_context"],
                },
                "data": {
                    "inputs": ["dataset_manifest"],
                    "outputs": ["feature_tensors"],
                },
                "model": {"inputs": ["feature_tensors"], "outputs": ["model_state"]},
                "train": {"inputs": ["model_state"], "outputs": ["checkpoint"]},
                "eval": {"inputs": ["checkpoint"], "outputs": ["metric_report"]},
            }
        },
    }


def test_architect_writes_plan_module_map_and_interfaces(tmp_path: Path) -> None:
    role = ArchitectRole(llm_client=DeterministicMockLLMClient())
    artifact_root = tmp_path / "runs" / "run-arch-001"
    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    assert {
        "architect/llm_calls/attempt-00-call-01.json",
        "architect/architecture_plan.md",
        "architect/module_map.json",
        "architect/interfaces.yaml",
        "architect/generator_contract.json",
    }.issubset(set(result.artifacts))

    for relative_path in result.artifacts:
        assert (artifact_root / relative_path).exists()

    module_map = json.loads(
        (artifact_root / "architect/module_map.json").read_text(encoding="utf-8")
    )
    assert isinstance(module_map["nodes"], list)
    assert isinstance(module_map["edges"], list)

    module_names = {str(node.get("id")) for node in module_map["nodes"]}
    required = {"entrypoint", "data", "model", "train", "eval"}
    missing = sorted(required - module_names)
    if missing:
        assert module_map.get("omitted_required_modules_justification")

    interfaces = yaml.safe_load(
        (artifact_root / "architect/interfaces.yaml").read_text(encoding="utf-8")
    )
    assert "contracts" in interfaces
    assert "entrypoint" in interfaces["contracts"]
    generator_contract = json.loads(
        (artifact_root / "architect/generator_contract.json").read_text(
            encoding="utf-8"
        )
    )
    assert generator_contract["canonical_modules"] == [
        "main",
        "data",
        "pipeline",
        "model",
        "eval",
        "train",
    ]


def test_architect_compiles_semantic_modules_to_generator_contract(
    tmp_path: Path,
) -> None:
    semantic_payload = {
        "architecture_plan_md": "# Semantic Plan\n\nUse preprocess/segment/postprocess.\n",
        "module_map": {
            "nodes": [
                {"id": "entrypoint", "kind": "module", "description": "entrypoint"},
                {"id": "data_loader", "kind": "module", "description": "data"},
                {"id": "preprocess", "kind": "module", "description": "pre"},
                {"id": "segment", "kind": "module", "description": "model"},
                {"id": "postprocess", "kind": "module", "description": "post"},
                {"id": "evaluate", "kind": "module", "description": "metrics"},
            ],
            "edges": [
                {
                    "from": "entrypoint",
                    "to": "data_loader",
                    "interface": "DatasetConfig",
                },
                {"from": "data_loader", "to": "preprocess", "interface": "RawImage"},
                {"from": "preprocess", "to": "segment", "interface": "TensorBatch"},
                {"from": "segment", "to": "postprocess", "interface": "RawMask"},
                {"from": "postprocess", "to": "evaluate", "interface": "RefinedMask"},
            ],
        },
        "interfaces_contract": {
            "contracts": {
                "entrypoint": {
                    "inputs": ["run_config"],
                    "outputs": ["pipeline_context"],
                },
                "data_loader": {"inputs": ["dataset_manifest"], "outputs": ["images"]},
                "preprocess": {"inputs": ["images"], "outputs": ["normalized"]},
                "segment": {"inputs": ["normalized"], "outputs": ["predictions"]},
                "postprocess": {"inputs": ["predictions"], "outputs": ["mask"]},
                "evaluate": {"inputs": ["mask"], "outputs": ["metrics"]},
            }
        },
    }
    role = ArchitectRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={
                "architect": json.dumps(semantic_payload, ensure_ascii=True)
            }
        )
    )
    artifact_root = tmp_path / "runs" / "run-arch-semantic"

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    compiled = json.loads(
        (artifact_root / "architect/generator_contract.json").read_text(
            encoding="utf-8"
        )
    )
    aliases = compiled["module_aliases"]
    assert aliases["preprocess"] == "pipeline"
    assert aliases["postprocess"] == "pipeline"
    assert aliases["segment"] == "model"
    assert aliases["data_loader"] == "data"
    assert aliases["evaluate"] == "eval"


def test_architect_compiles_tracker_module_ids_to_model_contract(
    tmp_path: Path,
) -> None:
    tracking_payload = {
        "architecture_plan_md": "# Tracking Plan\n\nUse tracker_engine module.\n",
        "module_map": {
            "nodes": [
                {"id": "entrypoint", "kind": "module", "description": "entrypoint"},
                {"id": "data_loader", "kind": "module", "description": "data"},
                {"id": "preprocessor", "kind": "module", "description": "pre"},
                {"id": "tracker_engine", "kind": "module", "description": "tracker"},
                {"id": "evaluator", "kind": "module", "description": "metrics"},
            ],
            "edges": [
                {
                    "from": "entrypoint",
                    "to": "data_loader",
                    "interface": "DatasetConfig",
                },
                {
                    "from": "data_loader",
                    "to": "preprocessor",
                    "interface": "VideoFrame",
                },
                {
                    "from": "preprocessor",
                    "to": "tracker_engine",
                    "interface": "Detections",
                },
                {
                    "from": "tracker_engine",
                    "to": "evaluator",
                    "interface": "Trajectories",
                },
            ],
        },
        "interfaces_contract": {
            "contracts": {
                "entrypoint": {"inputs": ["run_config"], "outputs": ["report"]},
                "data_loader": {"inputs": ["dataset_manifest"], "outputs": ["frames"]},
                "preprocessor": {"inputs": ["frames"], "outputs": ["detections"]},
                "tracker_engine": {
                    "inputs": ["detections"],
                    "outputs": ["trajectories"],
                },
                "evaluator": {"inputs": ["trajectories"], "outputs": ["metrics"]},
            }
        },
    }
    role = ArchitectRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={
                "architect": json.dumps(tracking_payload, ensure_ascii=True)
            }
        )
    )
    artifact_root = tmp_path / "runs" / "run-arch-tracker-semantic"

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    compiled = json.loads(
        (artifact_root / "architect/generator_contract.json").read_text(
            encoding="utf-8"
        )
    )
    aliases = compiled["module_aliases"]
    assert aliases["tracker_engine"] == "model"
    assert aliases["data_loader"] == "data"
    assert aliases["preprocessor"] == "pipeline"
    assert aliases["evaluator"] == "eval"


def test_architect_rejects_unmappable_modules_for_generator_contract(
    tmp_path: Path,
) -> None:
    invalid_payload = _valid_architect_payload()
    invalid_payload["module_map"]["nodes"].append(  # type: ignore[index]
        {
            "id": "quantum_router",
            "kind": "module",
            "description": "unmappable",
        }
    )
    invalid_payload["module_map"]["edges"].append(  # type: ignore[index]
        {
            "from": "eval",
            "to": "quantum_router",
            "interface": "Mystery",
        }
    )
    invalid_payload["interfaces_contract"]["contracts"]["quantum_router"] = {  # type: ignore[index]
        "inputs": ["mystery"],
        "outputs": ["mystery"],
    }
    mock_client = DeterministicMockLLMClient(
        custom_text_by_role={
            "architect": json.dumps(invalid_payload, ensure_ascii=True)
        }
    )
    role = ArchitectRole(llm_client=mock_client)
    artifact_root = tmp_path / "runs" / "run-arch-unmappable"

    with pytest.raises(LLMOutputSchemaInvalid):
        _execute(role, artifact_root, _minimal_spec())
    architect_calls = [
        call
        for call in mock_client.calls
        if str(call.get("metadata", {}).get("role", "")).lower() == "architect"
    ]
    assert len(architect_calls) == 2
    assert "Validation error:" in str(architect_calls[1].get("rendered_prompt", ""))
    assert "unmappable module ids" in str(architect_calls[1].get("rendered_prompt", ""))


def test_architect_json_repair_success_after_schema_invalid_first_response(
    tmp_path: Path,
) -> None:
    role = ArchitectRole(
        llm_client=DeterministicMockLLMClient(
            schema_invalid_first_by_role={"architect": 1},
        )
    )
    artifact_root = tmp_path / "runs" / "run-arch-json-repair-success"

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    assert result.metadata["json_repair_attempted"] is True
    assert result.metadata["json_repair_succeeded"] is True
    assert result.metadata["initial_parse_error"] != ""
    assert result.metadata["llm_call_count"] == 2
    assert "architect/llm_calls/attempt-00-call-01.json" in set(result.artifacts)
    assert "architect/llm_calls/attempt-00-call-02.json" in set(result.artifacts)

    repair_call = json.loads(
        (
            artifact_root / "architect" / "llm_calls" / "attempt-00-call-02.json"
        ).read_text(encoding="utf-8")
    )
    rendered_prompt = str(repair_call.get("rendered_prompt", ""))
    assert "Validation error:" in rendered_prompt
    assert "Malformed response:" in rendered_prompt
    assert "Return VALID JSON only." in rendered_prompt


def test_architect_bad_spec_returns_failed_with_error_finding(tmp_path: Path) -> None:
    role = ArchitectRole(llm_client=DeterministicMockLLMClient())
    artifact_root = tmp_path / "runs" / "run-arch-bad"
    bad_spec = {
        "version": "cv-spec/v0.1",
        "task": {"id": "task-bad"},
        "data": {"modalities": ["image"], "datasets": []},
    }

    with pytest.raises(ContractViolation):
        _execute(role, artifact_root, bad_spec)


def test_architect_persists_retry_metadata_after_transient_llm_recovery(
    monkeypatch,
    tmp_path: Path,
) -> None:
    from spec2vision_agent_runtime import llm as llm_module

    response_payload = {
        "choices": [{"message": {"content": json.dumps(_valid_architect_payload())}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22},
    }
    attempts = {"count": 0}
    sleep_calls: list[float] = []

    class _FakeHTTPResponse:
        def __enter__(self) -> _FakeHTTPResponse:
            return self

        def __exit__(self, exc_type, exc, traceback) -> bool:
            return False

        def read(self) -> bytes:
            return json.dumps(response_payload, ensure_ascii=True).encode("utf-8")

    def _fake_urlopen(req, timeout):  # noqa: ANN001, ANN202
        del req, timeout
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise llm_module.error.URLError("timed out")
        return _FakeHTTPResponse()

    monkeypatch.setattr(llm_module.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(llm_module.time, "sleep", sleep_calls.append)
    monkeypatch.setattr(llm_module.random, "random", lambda: 0.0)

    role = ArchitectRole(llm_client=_endpoint_client())
    artifact_root = tmp_path / "runs" / "run-arch-retry"

    result = _execute(role, artifact_root, _minimal_spec())

    transcript_path = (
        artifact_root / "architect" / "llm_calls" / "attempt-00-call-01.json"
    )
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))

    assert attempts["count"] == 2
    assert sleep_calls == [1.0]
    assert result.metadata["llm_retry_attempts"] == 1
    assert result.metadata["llm_succeeded_after_retry"] is True
    assert transcript["retry"]["failure_classification"] == "recovered_after_retry"
    assert transcript["retry"]["succeeded_after_retry"] is True


def test_architect_persists_failure_transcript_when_llm_retries_exhaust(
    monkeypatch,
    tmp_path: Path,
) -> None:
    from spec2vision_agent_runtime import llm as llm_module

    def _fake_urlopen(req, timeout):  # noqa: ANN001, ANN202
        del req, timeout
        raise llm_module.error.URLError("service unavailable")

    monkeypatch.setattr(llm_module.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(llm_module.time, "sleep", lambda _: None)
    monkeypatch.setattr(llm_module.random, "random", lambda: 0.0)

    role = ArchitectRole(llm_client=_endpoint_client())
    artifact_root = tmp_path / "runs" / "run-arch-retry-fail"

    with pytest.raises(LLMCallFailure):
        _execute(role, artifact_root, _minimal_spec())

    transcript_path = (
        artifact_root / "architect" / "llm_calls" / "attempt-00-call-01.json"
    )
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))

    assert transcript["status"] == "failed"
    assert transcript["retry"]["retry_exhausted"] is True
    assert transcript["retry"]["retry_attempts"] == 2
