from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

import pytest
import yaml

from spec2vision_agent_runtime import DeterministicMockLLMClient
from spec2vision_agent_runtime.llm import LLMResponse, LLMUsage
from spec2vision_agent_runtime.roles.generator import GeneratorRole
from spec2vision_agent_runtime.roles import tester as tester_module
from spec2vision_agent_runtime.roles.tester import TesterRole
from spec2vision_agent_runtime.roles.base import LLMMissingRequiredArtifacts
from spec2vision_core.contracts import Finding
from spec2vision_core.enums import FindingSeverity
from spec2vision_agent_runtime.roles.base import write_text_artifact


def _minimal_spec() -> dict[str, Any]:
    return {
        "version": "cv-spec/v0.1",
        "task": {
            "id": "task-tester-001",
            "title": "Tester Runtime Test",
            "type": "detection",
        },
        "data": {
            "datasets": [
                {"name": "demo", "split": "train", "annotation_type": "bbox"},
                {"name": "demo", "split": "val", "annotation_type": "bbox"},
            ]
        },
        "pipeline": {"stages": ["ingest", "preprocess", "train", "evaluate"]},
    }


def _execute_generator(artifact_root: Path, spec: dict[str, Any]) -> None:
    role = GeneratorRole(llm_client=DeterministicMockLLMClient())
    (artifact_root / "architect").mkdir(parents=True, exist_ok=True)
    (artifact_root / "architect" / "module_map.json").write_text(
        json.dumps(
            {
                "nodes": [
                    {"id": "entrypoint"},
                    {"id": "data"},
                    {"id": "model"},
                    {"id": "train"},
                    {"id": "eval"},
                ],
                "edges": [
                    {"from": "entrypoint", "to": "data"},
                    {"from": "data", "to": "model"},
                    {"from": "model", "to": "train"},
                    {"from": "train", "to": "eval"},
                ],
            },
            ensure_ascii=True,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    write_text_artifact(
        artifact_root,
        "architect/interfaces.yaml",
        "contracts:\n  model:\n    inputs: []\n    outputs: []\n",
    )
    result = role.execute(
        run_id="run-tester-001",
        task_id="task-tester-001",
        normalized_spec=spec,
        artifact_root=artifact_root,
        context="runtime context",
        attempt_index=0,
        max_retries=2,
        spec_version="cv-spec/v0.1",
        prompt="generator prompt",
        context_keys=tuple(sorted(spec.keys())),
        round_index=1,
        incoming_handoff=None,
    )
    assert result.status == "success"


def _execute_tester(artifact_root: Path, spec: dict[str, Any]):
    role = TesterRole(llm_client=DeterministicMockLLMClient())
    return role.execute(
        run_id="run-tester-001",
        task_id="task-tester-001",
        normalized_spec=spec,
        artifact_root=artifact_root,
        context="runtime context",
        attempt_index=0,
        max_retries=2,
        spec_version="cv-spec/v0.1",
        prompt="tester prompt",
        context_keys=tuple(sorted(spec.keys())),
        round_index=1,
        incoming_handoff=None,
        evaluation_profile="standard",
    )


def _execute_tester_with_client(
    artifact_root: Path,
    spec: dict[str, Any],
    llm_client: Any,
    *,
    max_retries: int = 2,
    evaluation_profile: str = "standard",
):
    role = TesterRole(llm_client=llm_client)
    return role.execute(
        run_id="run-tester-001",
        task_id="task-tester-001",
        normalized_spec=spec,
        artifact_root=artifact_root,
        context="runtime context",
        attempt_index=0,
        max_retries=max_retries,
        spec_version="cv-spec/v0.1",
        prompt="tester prompt",
        context_keys=tuple(sorted(spec.keys())),
        round_index=1,
        incoming_handoff=None,
        evaluation_profile=evaluation_profile,
    )


def _project_name_from_generated(artifact_root: Path) -> str:
    src_root = artifact_root / "generator" / "src"
    candidates = [
        child.name
        for child in sorted(src_root.iterdir())
        if child.is_dir() and (child / "__init__.py").exists()
    ]
    assert candidates
    return candidates[0]


def _tester_payload(
    *,
    project_name: str,
    include_pipeline_smoke: bool = True,
    include_pytest_ini: bool = True,
    include_run_tests: bool = True,
) -> dict[str, Any]:
    files: list[dict[str, str]] = [
        {
            "path": "tester/tests/test_imports.py",
            "content": (
                "from __future__ import annotations\n\n"
                f"import {project_name}.main as main\n\n"
                "def test_imports() -> None:\n"
                "    assert hasattr(main, 'main')\n"
            ),
        }
    ]
    if include_pipeline_smoke:
        files.append(
            {
                "path": "tester/tests/test_pipeline_smoke.py",
                "content": (
                    "from __future__ import annotations\n\n"
                    "def test_pipeline_dry_run() -> None:\n"
                    "    assert True\n"
                ),
            }
        )
    if include_pytest_ini:
        files.append(
            {
                "path": "tester/pytest.ini",
                "content": "[pytest]\ntestpaths = tester/tests\naddopts = -q\n",
            }
        )
    if include_run_tests:
        files.append(
            {
                "path": "tester/run_tests.sh",
                "content": "#!/usr/bin/env sh\nset -eu\npython -m pytest tester/tests -q\n",
            }
        )
    return {
        "test_plan_md": "# Test Plan\n\n- import smoke\n- dry-run smoke\n",
        "files": files,
    }


def _patch_pytest_pass(monkeypatch) -> None:
    from spec2vision_agent_runtime.roles import tester as tester_module

    def _stub_run_pytest(*args, **kwargs):
        return {
            "status": "passed",
            "exit_code": 0,
            "command": [sys.executable, "-m", "pytest", "tester/tests", "-q"],
            "stdout_excerpt": "",
            "stderr_excerpt": "",
            "traceback_excerpt": "",
        }

    monkeypatch.setattr(tester_module, "_run_pytest", _stub_run_pytest)


def _patch_pytest_failed(monkeypatch) -> None:
    from spec2vision_agent_runtime.roles import tester as tester_module

    def _stub_run_pytest(*args, **kwargs):
        return {
            "status": "failed",
            "exit_code": 1,
            "command": [sys.executable, "-m", "pytest", "tester/tests", "-q"],
            "stdout_excerpt": "F",
            "stderr_excerpt": "assertion failed",
            "traceback_excerpt": "Traceback...",
        }

    monkeypatch.setattr(tester_module, "_run_pytest", _stub_run_pytest)


class _SequentialTesterLLMClient:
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
        call_record = {
            "provider": "mock",
            "model": "mock-seq",
            "transport": "mock",
            "started_at": datetime.now(tz=UTC).isoformat(),
            "ended_at": datetime.now(tz=UTC).isoformat(),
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


def _run_generated_tester_stress_contract(
    *,
    tmp_path: Path,
    stress_source: str,
    config_payload: Mapping[str, Any],
    package_name: str = "paper_008",
) -> None:
    root = tmp_path / "stress-fixture"
    test_path = root / "tester" / "tests" / "test_pipeline_stress_contract.py"
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.write_text(stress_source, encoding="utf-8", newline="\n")

    config_path = root / "generator" / "configs" / "default.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(dict(config_payload), sort_keys=False, allow_unicode=False),
        encoding="utf-8",
        newline="\n",
    )

    src_path = root / "generator" / "src" / package_name / "main.py"
    src_path.parent.mkdir(parents=True, exist_ok=True)
    src_path.write_text(
        "from __future__ import annotations\n\n"
        "def main(argv: list[str] | None = None) -> int:\n"
        "    args = list(argv or [])\n"
        "    return 0 if ('--dry-run' in args and '--config' in args) else 1\n",
        encoding="utf-8",
        newline="\n",
    )

    spec = importlib.util.spec_from_file_location(
        "generated_tester_stress_contract", test_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.test_pipeline_stress_contract()


def _run_generated_tester_intent_contract(
    *,
    tmp_path: Path,
    intent_source: str,
    config_payload: Mapping[str, Any],
    package_name: str = "paper_001",
    source_overrides: Mapping[str, str] | None = None,
) -> None:
    root = tmp_path / "intent-fixture"
    test_path = root / "tester" / "tests" / "test_intent_contract.py"
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.write_text(intent_source, encoding="utf-8", newline="\n")

    config_path = root / "generator" / "configs" / "default.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(dict(config_payload), sort_keys=False, allow_unicode=False),
        encoding="utf-8",
        newline="\n",
    )

    source_defaults = {
        "main.py": (
            "from __future__ import annotations\n\n"
            "def main(argv: list[str] | None = None) -> int:\n"
            "    args = list(argv or [])\n"
            "    return 0 if ('--dry-run' in args and '--config' in args) else 1\n"
        ),
        "pipeline.py": (
            "from __future__ import annotations\n\n"
            "def build_pipeline() -> dict[str, str]:\n"
            "    return {'status': 'ok'}\n"
        ),
        "data.py": (
            "from __future__ import annotations\n\n"
            "def load_data() -> list[int]:\n"
            "    return [1, 2, 3]\n"
        ),
        "eval.py": (
            "from __future__ import annotations\n\n"
            "def evaluate() -> dict[str, float]:\n"
            "    return {'mAP@0.5': 0.5}\n"
        ),
    }
    source_payload = dict(source_defaults)
    if source_overrides:
        source_payload.update({str(key): str(value) for key, value in source_overrides.items()})

    package_root = root / "generator" / "src" / package_name
    package_root.mkdir(parents=True, exist_ok=True)
    for filename, content in source_payload.items():
        (package_root / filename).write_text(content, encoding="utf-8", newline="\n")

    spec = importlib.util.spec_from_file_location(
        "generated_tester_intent_contract", test_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.test_pipeline_intent_contract()


def test_tester_generates_files_and_test_report(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-tester-001" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)

    result = _execute_tester(artifact_root, spec)

    expected = {
        "tester/llm_calls/attempt-00-call-01.json",
        "tester/test_plan.md",
        "tester/tests/test_imports.py",
        "tester/tests/test_pipeline_smoke.py",
        "tester/tests/test_intent_contract.py",
        "tester/pytest.ini",
        "tester/run_tests.sh",
        "tester/test_report.json",
    }
    assert expected.issubset(set(result.artifacts))
    for relative_path in expected:
        assert (artifact_root / relative_path).exists()
    assert "canonical_core_test_overrides" in result.metadata
    assert sorted(result.metadata["canonical_core_test_overrides"]) == [
        "tester/tests/test_imports.py",
        "tester/tests/test_intent_contract.py",
        "tester/tests/test_pipeline_smoke.py",
    ]
    assert "tester/core_test_contract.json" in set(result.artifacts)

    report = json.loads(
        (artifact_root / "tester/test_report.json").read_text(encoding="utf-8")
    )
    assert "status" in report
    assert report["status"] in {"passed", "failed", "passed_core_checks"}
    assert "core_checks" in report
    assert "generated_tests" in report


def test_tester_critic_stress_profile_emits_stress_contract(
    tmp_path: Path, monkeypatch
) -> None:
    _patch_pytest_pass(monkeypatch)
    artifact_root = tmp_path / "runs" / "run-tester-stress-profile" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)

    result = _execute_tester_with_client(
        artifact_root,
        spec,
        DeterministicMockLLMClient(),
        evaluation_profile="critic_stress",
    )

    assert result.status == "success"
    assert result.metadata["evaluation_profile"] == "critic_stress"
    stress_test_path = (
        artifact_root / "tester" / "tests" / "test_pipeline_stress_contract.py"
    )
    assert stress_test_path.exists()
    stress_test_source = stress_test_path.read_text(encoding="utf-8")
    assert "def test_pipeline_stress_contract() -> None:" in stress_test_source
    assert "task_id must match declared task context" in stress_test_source

    core_contract = json.loads(
        (artifact_root / "tester" / "core_test_contract.json").read_text(
            encoding="utf-8"
        )
    )
    assert (
        "tester/tests/test_pipeline_stress_contract.py"
        in core_contract["canonical_core_test_overrides"]
    )
    assert core_contract["evaluation_profile"] == "critic_stress"


def test_tester_stress_contract_accepts_separator_only_task_id_variants(
    tmp_path: Path,
) -> None:
    stress_source = tester_module._canonical_stress_contract_test_content(
        expectations={
            "expected_task_id": "paper-008",
            "expected_task_type": "segmentation",
            "expected_metric_values": ["mIoU"],
        }
    )
    _run_generated_tester_stress_contract(
        tmp_path=tmp_path,
        stress_source=stress_source,
        config_payload={
            "task_id": "paper_008",
            "task": {"type": "segmentation"},
            "eval": {"metrics": ["mIoU"]},
        },
    )


def test_tester_stress_contract_rejects_genuinely_wrong_task_id(tmp_path: Path) -> None:
    stress_source = tester_module._canonical_stress_contract_test_content(
        expectations={
            "expected_task_id": "paper-008",
            "expected_task_type": "segmentation",
            "expected_metric_values": ["mIoU"],
        }
    )
    with pytest.raises(
        AssertionError, match="task_id must match declared task context"
    ):
        _run_generated_tester_stress_contract(
            tmp_path=tmp_path,
            stress_source=stress_source,
            config_payload={
                "task_id": "paper-999",
                "task": {"type": "segmentation"},
                "eval": {"metrics": ["mIoU"]},
            },
        )


def test_tester_intent_contract_rejects_mock_marker_text(tmp_path: Path) -> None:
    intent_source = tester_module._canonical_intent_contract_test_content(
        expectations={
            "require_dataset_signal": True,
            "require_eval_signal": True,
            "minimum_metric_count": 1,
            "expected_task_type": "detection",
            "expected_metric_values": ["mAP@0.5"],
            "expected_modalities": ["image"],
        }
    )
    with pytest.raises(
        AssertionError,
        match="source code should not include mock/simulated evaluation markers",
    ):
        _run_generated_tester_intent_contract(
            tmp_path=tmp_path,
            intent_source=intent_source,
            config_payload={
                "task_id": "paper-001",
                "runtime": {"dry_run_only": True},
                "task": {"type": "detection"},
                "data": {"datasets": [{"path": "data/train"}]},
                "eval": {"enabled": True, "metrics": ["mAP@0.5"]},
            },
            source_overrides={
                "eval.py": (
                    "from __future__ import annotations\n\n"
                    "def evaluate() -> dict[str, float]:\n"
                    "    # mock evaluation metrics for dry run\n"
                    "    return {'mAP@0.5': 0.1}\n"
                )
            },
        )


def test_tester_intent_contract_rejects_video_task_without_video_signal(
    tmp_path: Path,
) -> None:
    intent_source = tester_module._canonical_intent_contract_test_content(
        expectations={
            "require_dataset_signal": True,
            "require_eval_signal": True,
            "minimum_metric_count": 1,
            "expected_task_type": "temporal-action-recognition",
            "expected_metric_values": ["top1_accuracy"],
            "expected_modalities": ["video"],
        }
    )
    with pytest.raises(
        AssertionError,
        match="video tasks must expose video/frame/clip processing intent in source paths",
    ):
        _run_generated_tester_intent_contract(
            tmp_path=tmp_path,
            intent_source=intent_source,
            config_payload={
                "task_id": "paper-010",
                "runtime": {"dry_run_only": True},
                "task": {"type": "temporal-action-recognition"},
                "data": {"datasets": [{"path": "clips/train"}]},
                "eval": {"enabled": True, "metrics": ["top1_accuracy"]},
            },
        )


def test_tester_intent_contract_accepts_point_cloud_task_with_lidar_signal(
    tmp_path: Path,
) -> None:
    intent_source = tester_module._canonical_intent_contract_test_content(
        expectations={
            "require_dataset_signal": True,
            "require_eval_signal": True,
            "minimum_metric_count": 1,
            "expected_task_type": "3d-detection",
            "expected_metric_values": ["ap_3d"],
            "expected_modalities": ["point-cloud"],
        }
    )
    _run_generated_tester_intent_contract(
        tmp_path=tmp_path,
        intent_source=intent_source,
        config_payload={
            "task_id": "paper-016",
            "runtime": {"dry_run_only": True},
            "task": {"type": "3d-detection"},
            "data": {"datasets": [{"path": "pointcloud/train"}]},
            "eval": {"enabled": True, "metrics": ["ap_3d", "ap_bev"]},
        },
        package_name="paper_016",
        source_overrides={
            "pipeline.py": (
                "from __future__ import annotations\n\n"
                "def build_point_cloud_pipeline() -> dict[str, str]:\n"
                "    lidar_scan = 'pointcloud'\n"
                "    bev_tensor = 'bev'\n"
                "    return {'scan': lidar_scan, 'repr': bev_tensor}\n"
            ),
            "eval.py": (
                "from __future__ import annotations\n\n"
                "def evaluate() -> dict[str, float]:\n"
                "    return {'ap_3d': 0.5, 'ap_bev': 0.6}\n"
            ),
        },
    )


def test_tester_core_checks_pass_with_relative_artifact_root(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    artifact_root = Path("runs") / "run-tester-relative" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)

    result = _execute_tester(artifact_root, spec)

    assert result.metadata["core_checks_passed"] is True
    static_checks = json.loads(
        (artifact_root / "generator" / "static_checks.json").read_text(encoding="utf-8")
    )
    assert static_checks["runtime_entrypoint_contract_status"] == "passed"
    report = json.loads(
        (artifact_root / "tester" / "test_report.json").read_text(encoding="utf-8")
    )
    assert report["core_checks"]["status"] == "passed"
    assert report["core_checks"]["dry_run_check"]["exit_code"] == 0


def test_tester_core_checks_pass_when_generated_pytest_fails(
    tmp_path: Path, monkeypatch
) -> None:
    _patch_pytest_failed(monkeypatch)
    artifact_root = tmp_path / "runs" / "run-tester-core-pass" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)

    result = _execute_tester(artifact_root, spec)

    assert result.status == "success"
    assert result.metadata["core_checks_passed"] is True
    assert result.metadata["generated_tests_passed"] is False
    assert result.metadata["findings"]
    report = json.loads(
        (artifact_root / "tester/test_report.json").read_text(encoding="utf-8")
    )
    assert report["status"] == "passed_core_checks"
    assert report["core_checks"]["status"] == "passed"
    assert report["generated_tests"]["status"] == "failed"


def test_tester_tool_failure_marks_failed_and_writes_report(
    tmp_path: Path, monkeypatch
) -> None:
    artifact_root = tmp_path / "runs" / "run-tester-fail" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)

    from spec2vision_agent_runtime.roles import tester as tester_module

    def _force_tool_failure(*args, **kwargs):
        raise tester_module.ToolFailure("forced missing dependency")

    monkeypatch.setattr(tester_module, "_run_pytest", _force_tool_failure)

    result = _execute_tester(artifact_root, spec)

    assert result.status == "failed"
    report = json.loads(
        (artifact_root / "tester/test_report.json").read_text(encoding="utf-8")
    )
    assert report["status"] == "failed"
    assert "forced missing dependency" in report["error"]

    findings = result.metadata.get("findings")
    assert isinstance(findings, list)
    assert findings
    finding = findings[0]
    assert isinstance(finding, Finding)
    assert finding.severity == FindingSeverity.ERROR


def test_tester_fallback_synthesizes_missing_boilerplate(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-tester-fallback" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)
    project_name = _project_name_from_generated(artifact_root)
    custom_payload = {
        "test_plan_md": "# Test Plan\n\n- import smoke\n",
        "files": [
            {
                "path": "tester/tests/test_imports.py",
                "content": (
                    "from __future__ import annotations\n\n"
                    f"import {project_name}.main as main\n\n"
                    "def test_imports() -> None:\n"
                    "    assert hasattr(main, 'main')\n"
                ),
            }
        ],
    }
    result = _execute_tester_with_client(
        artifact_root,
        spec,
        DeterministicMockLLMClient(
            custom_text_by_role={
                "tester": json.dumps(custom_payload, ensure_ascii=True)
            }
        ),
    )

    assert result.status in {"success", "failed"}
    assert result.metadata["llm_missing_paths"] == [
        "tester/pytest.ini",
        "tester/run_tests.sh",
        "tester/tests/test_pipeline_smoke.py",
    ]
    assert result.metadata["fallback_files_used"] == [
        "tester/pytest.ini",
        "tester/run_tests.sh",
        "tester/tests/test_pipeline_smoke.py",
    ]
    fallback_pytest = artifact_root / "tester" / "pytest.ini"
    fallback_runner = artifact_root / "tester" / "run_tests.sh"
    fallback_smoke = artifact_root / "tester" / "tests" / "test_pipeline_smoke.py"
    assert fallback_pytest.exists()
    assert fallback_runner.exists()
    assert fallback_smoke.exists()
    assert fallback_pytest.read_text(encoding="utf-8").strip() == (
        "[pytest]\ntestpaths = tester/tests\naddopts = -q"
    )
    assert fallback_runner.read_text(encoding="utf-8").strip() == (
        "#!/usr/bin/env sh\nset -eu\npython -m pytest tester/tests -q"
    )
    assert "deterministic core dry-run smoke check" in fallback_smoke.read_text(
        encoding="utf-8"
    )


def test_tester_canonical_pytest_ini_override_fixes_literal_escape_sequences(
    tmp_path: Path, monkeypatch
) -> None:
    _patch_pytest_pass(monkeypatch)
    artifact_root = tmp_path / "runs" / "run-tester-canonical-pytest-ini" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)
    project_name = _project_name_from_generated(artifact_root)
    payload = _tester_payload(project_name=project_name)
    payload["files"] = [
        entry for entry in payload["files"] if entry["path"] != "tester/pytest.ini"
    ] + [
        {
            "path": "tester/pytest.ini",
            "content": "[pytest]\\npython_files = test_*.py\\naddopts = -v",
        }
    ]

    result = _execute_tester_with_client(
        artifact_root,
        spec,
        DeterministicMockLLMClient(
            custom_text_by_role={"tester": json.dumps(payload, ensure_ascii=True)}
        ),
    )

    assert result.status == "success"
    overrides = set(result.metadata["canonical_core_test_overrides"])
    assert "tester/pytest.ini" in overrides
    rendered_pytest_ini = (artifact_root / "tester" / "pytest.ini").read_text(
        encoding="utf-8"
    )
    assert rendered_pytest_ini == "[pytest]\ntestpaths = tester/tests\naddopts = -q\n"
    assert "\\n" not in rendered_pytest_ini


def test_tester_strips_outer_json_markdown_fences(tmp_path: Path, monkeypatch) -> None:
    _patch_pytest_pass(monkeypatch)
    artifact_root = tmp_path / "runs" / "run-tester-fenced-json" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)
    project_name = _project_name_from_generated(artifact_root)
    payload = _tester_payload(project_name=project_name)
    fenced_payload = f"```json\n{json.dumps(payload, ensure_ascii=True)}\n```"

    result = _execute_tester_with_client(
        artifact_root,
        spec,
        DeterministicMockLLMClient(
            custom_text_by_role={"tester": fenced_payload},
        ),
    )

    assert result.status == "success"
    assert result.metadata["initial_response_had_fences"] is True
    assert result.metadata["json_repair_attempted"] is False
    assert result.metadata["json_repair_succeeded"] is False
    assert result.metadata["initial_parse_error"] == ""
    assert result.metadata["llm_call_count"] == 1
    assert "tester/llm_calls/attempt-00-call-01.json" in set(result.artifacts)
    assert "tester/llm_calls/attempt-00-call-02.json" not in set(result.artifacts)

    first_call = json.loads(
        (artifact_root / "tester" / "llm_calls" / "attempt-00-call-01.json").read_text(
            encoding="utf-8"
        )
    )
    first_prompt = str(first_call.get("rendered_prompt", ""))
    assert "Do NOT use triple quotes" in first_prompt
    assert "Escape newlines using backslash-n sequences" in first_prompt


def test_tester_json_repair_success_preserves_metadata_and_telemetry(
    tmp_path: Path, monkeypatch
) -> None:
    _patch_pytest_pass(monkeypatch)
    artifact_root = tmp_path / "runs" / "run-tester-repair-success" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)
    project_name = _project_name_from_generated(artifact_root)
    payload = _tester_payload(project_name=project_name)

    result = _execute_tester_with_client(
        artifact_root,
        spec,
        DeterministicMockLLMClient(
            schema_invalid_first_by_role={"tester": 1},
            custom_text_by_role={"tester": json.dumps(payload, ensure_ascii=True)},
        ),
    )

    assert result.status == "success"
    assert result.metadata["json_repair_attempted"] is True
    assert result.metadata["json_repair_succeeded"] is True
    assert result.metadata["initial_parse_error"] != ""
    assert result.metadata["initial_response_had_fences"] is False
    assert result.metadata["llm_call_count"] == 2
    assert int(result.metadata["llm_prompt_tokens"]) > 0
    assert int(result.metadata["llm_completion_tokens"]) > 0
    assert int(result.metadata["llm_total_tokens"]) > 0
    assert float(result.metadata["llm_latency_ms"]) > 0.0
    assert "tester/llm_calls/attempt-00-call-01.json" in set(result.artifacts)
    assert "tester/llm_calls/attempt-00-call-02.json" in set(result.artifacts)
    assert "tester/llm_calls/attempt-00-call-03.json" not in set(result.artifacts)

    repair_call = json.loads(
        (artifact_root / "tester" / "llm_calls" / "attempt-00-call-02.json").read_text(
            encoding="utf-8"
        )
    )
    rendered_prompt = str(repair_call.get("rendered_prompt", ""))
    assert "Malformed response:" in rendered_prompt
    assert "Parser error:" in rendered_prompt
    assert "Return VALID JSON only." in rendered_prompt
    assert "Do NOT use triple quotes" in rendered_prompt
    assert "Escape newlines using backslash-n sequences" in rendered_prompt


def test_tester_triple_quoted_content_rejected_then_repaired(
    tmp_path: Path, monkeypatch
) -> None:
    _patch_pytest_pass(monkeypatch)
    artifact_root = tmp_path / "runs" / "run-tester-triple-quoted" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)
    project_name = _project_name_from_generated(artifact_root)

    bad_payload = _tester_payload(project_name=project_name)
    bad_payload["files"][0]["content"] = (
        '"""from __future__ import annotations\\n\\n'
        "def test_imports() -> None:\\n"
        '    assert True\\n"""'
    )
    repaired_payload = _tester_payload(project_name=project_name)

    result = _execute_tester_with_client(
        artifact_root,
        spec,
        _SequentialTesterLLMClient(
            [
                json.dumps(bad_payload, ensure_ascii=True),
                json.dumps(repaired_payload, ensure_ascii=True),
            ]
        ),
    )

    assert result.status == "success"
    assert result.metadata["json_repair_attempted"] is True
    assert result.metadata["json_repair_succeeded"] is True
    assert "triple quotes" in str(result.metadata["initial_parse_error"]).lower()
    assert result.metadata["llm_call_count"] == 2
    assert "tester/llm_calls/attempt-00-call-01.json" in set(result.artifacts)
    assert "tester/llm_calls/attempt-00-call-02.json" in set(result.artifacts)


def test_tester_allows_internal_docstrings_without_schema_failure(
    tmp_path: Path, monkeypatch
) -> None:
    _patch_pytest_pass(monkeypatch)
    artifact_root = tmp_path / "runs" / "run-tester-docstrings-allowed" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)
    project_name = _project_name_from_generated(artifact_root)
    payload = _tester_payload(project_name=project_name)
    payload["files"][0]["content"] = (
        "from __future__ import annotations\n\n"
        "def test_imports() -> None:\n"
        '    """Internal docstring should be allowed."""\n'
        "    assert True\n"
    )

    result = _execute_tester_with_client(
        artifact_root,
        spec,
        DeterministicMockLLMClient(
            custom_text_by_role={"tester": json.dumps(payload, ensure_ascii=True)}
        ),
    )

    assert result.status == "success"
    assert result.metadata["initial_parse_error"] == ""
    assert result.metadata["json_repair_attempted"] is False
    assert result.metadata["llm_call_count"] == 1


def test_tester_json_repair_failure_returns_failed_with_telemetry(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-tester-repair-failure" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)

    result = _execute_tester_with_client(
        artifact_root,
        spec,
        DeterministicMockLLMClient(
            schema_invalid_first_by_role={"tester": 10},
        ),
    )

    assert result.status == "failed"
    assert result.metadata["json_repair_attempted"] is True
    assert result.metadata["json_repair_succeeded"] is False
    assert result.metadata["initial_parse_error"] != ""
    assert result.metadata["initial_response_had_fences"] is False
    assert result.metadata["llm_call_count"] == 6
    assert result.metadata["schema_generation_attempts"] == 3
    assert result.metadata["schema_generation_max_attempts"] == 3
    assert result.metadata["schema_retry_exhausted"] is True
    assert int(result.metadata["llm_prompt_tokens"]) > 0
    assert int(result.metadata["llm_completion_tokens"]) > 0
    assert int(result.metadata["llm_total_tokens"]) > 0
    assert float(result.metadata["llm_latency_ms"]) > 0.0
    assert "tester/llm_calls/attempt-00-call-01.json" in set(result.artifacts)
    assert "tester/llm_calls/attempt-00-call-02.json" in set(result.artifacts)
    assert "tester/llm_calls/attempt-00-call-06.json" in set(result.artifacts)
    assert "tester/test_report.json" not in set(result.artifacts)


def test_tester_bounded_retries_recover_after_multiple_schema_failures(
    tmp_path: Path, monkeypatch
) -> None:
    _patch_pytest_pass(monkeypatch)
    artifact_root = tmp_path / "runs" / "run-tester-bounded-retries" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)
    project_name = _project_name_from_generated(artifact_root)
    payload = _tester_payload(project_name=project_name)

    result = _execute_tester_with_client(
        artifact_root,
        spec,
        DeterministicMockLLMClient(
            schema_invalid_first_by_role={"tester": 4},
            custom_text_by_role={"tester": json.dumps(payload, ensure_ascii=True)},
        ),
        max_retries=2,
    )

    assert result.status == "success"
    assert result.metadata["llm_call_count"] == 5
    assert result.metadata["schema_generation_attempts"] == 3
    assert result.metadata["schema_generation_max_attempts"] == 3
    assert result.metadata["schema_retry_exhausted"] is False
    assert result.metadata["json_repair_attempted"] is True
    third_call = json.loads(
        (artifact_root / "tester" / "llm_calls" / "attempt-00-call-03.json").read_text(
            encoding="utf-8"
        )
    )
    assert "TesterRetryContext:" in str(third_call.get("rendered_prompt", ""))


def test_tester_repair_flow_keeps_fallback_compatibility(
    tmp_path: Path, monkeypatch
) -> None:
    _patch_pytest_pass(monkeypatch)
    artifact_root = tmp_path / "runs" / "run-tester-repair-fallback" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)
    project_name = _project_name_from_generated(artifact_root)
    payload = _tester_payload(
        project_name=project_name,
        include_pipeline_smoke=False,
        include_pytest_ini=False,
        include_run_tests=False,
    )

    result = _execute_tester_with_client(
        artifact_root,
        spec,
        DeterministicMockLLMClient(
            schema_invalid_first_by_role={"tester": 1},
            custom_text_by_role={"tester": json.dumps(payload, ensure_ascii=True)},
        ),
    )

    assert result.status == "success"
    assert result.metadata["json_repair_attempted"] is True
    assert result.metadata["json_repair_succeeded"] is True
    assert result.metadata["llm_missing_paths"] == [
        "tester/pytest.ini",
        "tester/run_tests.sh",
        "tester/tests/test_pipeline_smoke.py",
    ]
    assert result.metadata["fallback_files_used"] == [
        "tester/pytest.ini",
        "tester/run_tests.sh",
        "tester/tests/test_pipeline_smoke.py",
    ]


def test_tester_missing_test_plan_still_fails(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-tester-missing-plan" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)
    payload = {
        "files": [
            {
                "path": "tester/tests/test_imports.py",
                "content": (
                    "from __future__ import annotations\n\n"
                    "def test_imports() -> None:\n"
                    "    assert True\n"
                ),
            }
        ]
    }
    with pytest.raises(LLMMissingRequiredArtifacts):
        _execute_tester_with_client(
            artifact_root,
            spec,
            DeterministicMockLLMClient(
                custom_text_by_role={"tester": json.dumps(payload, ensure_ascii=True)}
            ),
        )


def test_tester_missing_test_imports_still_fails(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-tester-missing-imports" / "roles"
    spec = _minimal_spec()
    _execute_generator(artifact_root, spec)
    payload = {
        "test_plan_md": "# Test Plan\n\n- smoke\n",
        "files": [
            {
                "path": "tester/tests/test_pipeline_smoke.py",
                "content": (
                    "from __future__ import annotations\n\n"
                    "def test_pipeline_dry_run() -> None:\n"
                    "    assert True\n"
                ),
            },
            {
                "path": "tester/pytest.ini",
                "content": "[pytest]\ntestpaths = tester/tests\n",
            },
            {
                "path": "tester/run_tests.sh",
                "content": "#!/usr/bin/env sh\npython -m pytest tester/tests -q\n",
            },
        ],
    }
    with pytest.raises(LLMMissingRequiredArtifacts):
        _execute_tester_with_client(
            artifact_root,
            spec,
            DeterministicMockLLMClient(
                custom_text_by_role={"tester": json.dumps(payload, ensure_ascii=True)}
            ),
        )
