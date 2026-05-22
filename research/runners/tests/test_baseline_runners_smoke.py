from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from spec2vision_agent_runtime import DeterministicMockLLMClient
from spec2vision_agent_runtime.llm import LLMClientError


def _repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("unable to locate repository root")


def _load_module(module_name: str, relative_path: str) -> ModuleType:
    module_path = _repo_root() / relative_path
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _artifact_paths(run_dir: Path) -> set[str]:
    payload = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    return {str(item["relative_path"]) for item in payload.get("artifacts", [])}


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def _run_generated_baseline_stress_test(
    *,
    tmp_path: Path,
    stress_source: str,
    config_payload: dict[str, object],
    package_name: str = "paper_008",
) -> None:
    root = tmp_path / "stress-fixture"
    test_path = root / "tester" / "tests" / "test_pipeline_stress_contract.py"
    _write(test_path, stress_source)

    config_path = root / "generator" / "configs" / "default.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(config_payload, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
        newline="\n",
    )

    src_root = root / "generator" / "src" / package_name
    _write(
        src_root / "main.py",
        "from __future__ import annotations\n\n"
        "def main(argv: list[str] | None = None) -> int:\n"
        "    args = list(argv or [])\n"
        "    return 0 if ('--dry-run' in args and '--config' in args) else 1\n",
    )
    _write(
        src_root / "pipeline.py",
        "from __future__ import annotations\n\n"
        "def build_pipeline() -> dict[str, object]:\n"
        "    return {'status': 'ok'}\n",
    )
    _write(
        src_root / "data.py",
        "from __future__ import annotations\n\n"
        "def load_data() -> list[int]:\n"
        "    return [1, 2, 3]\n",
    )
    _write(
        src_root / "eval.py",
        "from __future__ import annotations\n\n"
        "def evaluate() -> dict[str, float]:\n"
        "    return {'mIoU': 0.5}\n",
    )

    spec = importlib.util.spec_from_file_location(
        "generated_baseline_stress", test_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.test_pipeline_stress_contract()


def _run_generated_baseline_intent_test(
    *,
    tmp_path: Path,
    intent_source: str,
    config_payload: dict[str, object],
    package_name: str = "paper_001",
    source_overrides: dict[str, str] | None = None,
) -> None:
    root = tmp_path / "intent-fixture"
    test_path = root / "tester" / "tests" / "test_intent_contract.py"
    _write(test_path, intent_source)

    config_path = root / "generator" / "configs" / "default.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(config_payload, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
        newline="\n",
    )

    defaults = {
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
    if source_overrides:
        defaults.update(source_overrides)
    src_root = root / "generator" / "src" / package_name
    for filename, content in defaults.items():
        _write(src_root / filename, content)

    spec = importlib.util.spec_from_file_location("generated_baseline_intent", test_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.test_pipeline_intent_contract()


def _coding_baseline_file_map(project_name: str) -> dict[str, str]:
    return {
        "generator/pyproject.toml": (
            "[project]\n"
            f'name = "{project_name}"\n'
            'version = "0.1.0"\n'
            'requires-python = ">=3.11"\n'
            'dependencies = ["pyyaml>=6.0"]\n'
        ),
        "generator/configs/default.yaml": (
            f"task_id: {project_name}\n"
            "runtime:\n"
            "  dry_run_only: true\n"
            "dataset_path: data/dataset\n"
            "train_path: data/train\n"
            "val_path: data/val\n"
            "data:\n"
            "  datasets:\n"
            "    - name: demo\n"
            "      split: train\n"
            "      path: data/train\n"
            "    - name: demo\n"
            "      split: val\n"
            "      path: data/val\n"
            "eval:\n"
            "  enabled: true\n"
            "  metrics:\n"
            "    - mAP@0.5\n"
        ),
        f"generator/src/{project_name}/__init__.py": "__all__ = ['main']\n",
        f"generator/src/{project_name}/main.py": (
            "from __future__ import annotations\n\n"
            "import argparse\n"
            "from pathlib import Path\n\n"
            "import yaml\n\n"
            "def main(argv: list[str] | None = None) -> int:\n"
            "    parser = argparse.ArgumentParser()\n"
            "    parser.add_argument('--dry-run', action='store_true')\n"
            "    parser.add_argument('--config', required=True)\n"
            "    args = parser.parse_args(argv)\n"
            "    if args.dry_run:\n"
            "        with Path(args.config).open('r', encoding='utf-8') as stream:\n"
            "            yaml.safe_load(stream)\n"
            "        return 0\n"
            "    return 0\n"
        ),
        f"generator/src/{project_name}/pipeline.py": (
            "from __future__ import annotations\n\n"
            "def build_pipeline() -> dict[str, str]:\n"
            "    return {'status': 'ok'}\n"
        ),
        f"generator/src/{project_name}/data.py": (
            "from __future__ import annotations\n\n"
            "def load_data() -> list[int]:\n"
            "    # keep image/video-friendly tokens for deterministic intent checks\n"
            "    clip_frame_index = 0\n"
            "    _ = clip_frame_index\n"
            "    return [1, 2, 3]\n"
        ),
        f"generator/src/{project_name}/model.py": (
            "from __future__ import annotations\n\n"
            "def build_model() -> dict[str, str]:\n"
            "    return {'model': 'baseline'}\n"
        ),
        f"generator/src/{project_name}/eval.py": (
            "from __future__ import annotations\n\n"
            "def evaluate() -> dict[str, float]:\n"
            "    return {'mAP@0.5': 0.0, 'top1_accuracy': 0.0, 'f1_macro': 0.0}\n"
        ),
    }


def _coding_baseline_payload(
    *,
    project_name: str,
    files_as_object: bool = False,
    use_file_map_alias: bool = False,
    overrides: dict[str, str] | None = None,
) -> str:
    file_map = _coding_baseline_file_map(project_name)
    for path, content in (overrides or {}).items():
        file_map[path] = content
    payload: dict[str, object] = {"project_name": project_name}
    files_payload: object
    if files_as_object:
        files_payload = {path: content for path, content in sorted(file_map.items())}
    else:
        files_payload = [
            {"path": path, "content": content}
            for path, content in sorted(file_map.items())
        ]
    if use_file_map_alias:
        payload["file_map"] = files_payload
    else:
        payload["files"] = files_payload
    return json.dumps(payload, ensure_ascii=True)


def test_naive_prompt_runner_smoke(tmp_path: Path) -> None:
    module = _load_module(
        "naive_prompt_runner_module",
        "research/runners/naive_prompt_runner.py",
    )
    module._llm_symbols = lambda: (DeterministicMockLLMClient, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_naive_prompt_baseline(
        task_id="paper-001",
        db_path=db_path,
        artifact_root=artifact_root,
    )

    run_dir = artifact_root / "runs" / run_id
    expected = {
        "baselines/naive_prompt/run_notes.md",
        "baselines/naive_prompt/trace.json",
        "baselines/naive_prompt/logs.txt",
        "baselines/naive_prompt/run.json",
        "baselines/naive_prompt/semantic_eval.json",
        "baselines/naive_prompt/prompt.txt",
        "baselines/naive_prompt/response.txt",
        "baselines/naive_prompt/llm_calls/attempt-00-call-01.json",
        "run_outcome.json",
        "failure_summary.json",
        "failure_summary.md",
    }
    for relative_path in expected:
        assert (run_dir / relative_path).exists()

    assert expected.issubset(_artifact_paths(run_dir))


def test_naive_prompt_runner_persists_failed_llm_retry_transcript(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "naive_prompt_runner_failure_module",
        "research/runners/naive_prompt_runner.py",
    )

    class _FailingLLM:
        def complete(self, *, messages, metadata=None):  # noqa: ANN001, ANN202
            del messages, metadata
            raise LLMClientError(
                "retryable LLM call failed after exhausting retries: service unavailable",
                retry_metadata={
                    "attempts_used": 3,
                    "retry_attempts": 2,
                    "retryable": True,
                    "retry_exhausted": True,
                    "succeeded_after_retry": False,
                    "failure_classification": "retry_exhausted",
                    "last_error_type": "URLError",
                    "last_error_message_excerpt": "service unavailable",
                    "delay_schedule_seconds": [1.0, 2.0],
                },
                call_record={
                    "provider": "mock",
                    "model": "mock-qwen",
                    "transport": "mock",
                    "status": "failed",
                    "started_at": "2026-04-03T00:00:00+00:00",
                    "ended_at": "2026-04-03T00:00:01+00:00",
                    "latency_ms": 1.0,
                    "messages": [],
                    "rendered_prompt": "",
                    "decoding_params": {},
                    "response_text": "",
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "estimated": False,
                    },
                    "metadata": {"role": "naive_prompt_baseline"},
                    "raw_response": {},
                    "error": "service unavailable",
                    "retry": {
                        "attempts_used": 3,
                        "retry_attempts": 2,
                        "retryable": True,
                        "retry_exhausted": True,
                        "succeeded_after_retry": False,
                        "failure_classification": "retry_exhausted",
                        "last_error_type": "URLError",
                        "last_error_message_excerpt": "service unavailable",
                        "delay_schedule_seconds": [1.0, 2.0],
                        "attempt_history": [
                            {
                                "attempt_number": 1,
                                "status": "failed",
                                "retryable": True,
                                "error_type": "URLError",
                                "error_message_excerpt": "service unavailable",
                            }
                        ],
                    },
                },
            )

    module._llm_symbols = lambda: (_FailingLLM, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    with pytest.raises(LLMClientError):
        module.run_naive_prompt_baseline(
            task_id="paper-001",
            db_path=db_path,
            artifact_root=artifact_root,
        )

    run_dir = next((artifact_root / "runs").iterdir())
    llm_call_path = (
        run_dir / "baselines" / "naive_prompt" / "llm_calls" / "attempt-00-call-01.json"
    )
    trace_payload = json.loads(
        (run_dir / "baselines" / "naive_prompt" / "trace.json").read_text(
            encoding="utf-8"
        )
    )

    assert llm_call_path.exists()
    assert (
        json.loads(llm_call_path.read_text(encoding="utf-8"))["retry"][
            "failure_classification"
        ]
        == "retry_exhausted"
    )
    assert trace_payload["llm_retry"]["retry_exhausted"] is True


def test_coding_agent_runner_smoke(tmp_path: Path) -> None:
    module = _load_module(
        "coding_agent_runner_module",
        "research/runners/coding_agent_runner.py",
    )
    module._llm_symbols = lambda: (DeterministicMockLLMClient, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_coding_agent_baseline(
        task_id="paper-002",
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=2,
    )

    run_dir = artifact_root / "runs" / run_id
    expected = {
        "baselines/coding_agent/run_notes.md",
        "baselines/coding_agent/trace.json",
        "baselines/coding_agent/logs.txt",
        "baselines/coding_agent/run.json",
        "baselines/coding_agent/semantic_eval.json",
        "baselines/coding_agent/llm_calls/attempt-00-call-01.json",
        "baselines/coding_agent/iterations/attempt-00-plan.md",
        "baselines/coding_agent/iterations/attempt-00-response.txt",
        "baselines/coding_agent/iterations/attempt-00-checks.json",
        "baselines/coding_agent/workspace/generator/src/paper_002/main.py",
        "baselines/coding_agent/workspace/tester/tests/conftest.py",
        "baselines/coding_agent/workspace/tester/tests/test_pipeline_smoke.py",
        "baselines/coding_agent/workspace/tester/tests/test_intent_contract.py",
        "run_outcome.json",
        "failure_summary.json",
        "failure_summary.md",
    }
    for relative_path in expected:
        assert (run_dir / relative_path).exists()

    assert expected.issubset(_artifact_paths(run_dir))
    outcome = json.loads((run_dir / "run_outcome.json").read_text(encoding="utf-8"))
    semantic_eval = json.loads(
        (run_dir / "baselines/coding_agent/semantic_eval.json").read_text(
            encoding="utf-8"
        )
    )
    assert outcome["tests_generated"] is True
    assert isinstance(outcome["tests_executed"], bool)
    assert isinstance(outcome["tests_passed"], bool)
    assert isinstance(outcome["pipeline_runnable"], bool)
    assert semantic_eval["text_source_kind"] == "generator_workspace"
    assert "generator/configs/default.yaml" in "\n".join(
        semantic_eval.get("text_source_artifact_paths", [])
    )


def test_coding_agent_spec_aware_baseline_surfaces_visible_spec_contract(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "coding_agent_spec_aware_module",
        "research/runners/coding_agent_runner.py",
    )
    payload = _coding_baseline_payload(project_name="paper_002")

    class _SpecAwareMockLLM(DeterministicMockLLMClient):
        def __init__(self) -> None:
            super().__init__(
                custom_text_by_role={"coding_agent_spec_aware_baseline": payload}
            )

    module._llm_symbols = lambda: (_SpecAwareMockLLM, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_coding_agent_spec_aware_baseline(
        task_id="paper-002",
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=1,
        max_repairs=0,
    )

    run_dir = artifact_root / "runs" / run_id
    expected = {
        "baselines/coding_agent_spec_aware/run_notes.md",
        "baselines/coding_agent_spec_aware/trace.json",
        "baselines/coding_agent_spec_aware/logs.txt",
        "baselines/coding_agent_spec_aware/run.json",
        "baselines/coding_agent_spec_aware/semantic_eval.json",
        "baselines/coding_agent_spec_aware/normalized_spec.json",
        "baselines/coding_agent_spec_aware/spec_source.yaml",
        "baselines/coding_agent_spec_aware/spec_requirements.json",
        "baselines/coding_agent_spec_aware/task_context.txt",
        "baselines/coding_agent_spec_aware/iterations/attempt-00-plan.md",
        "baselines/coding_agent_spec_aware/workspace/tester/tests/test_intent_contract.py",
        "run_outcome.json",
        "failure_summary.json",
        "failure_summary.md",
    }
    for relative_path in expected:
        assert (run_dir / relative_path).exists()

    assert expected.issubset(_artifact_paths(run_dir))
    run_payload = json.loads(
        (
            run_dir / "baselines/coding_agent_spec_aware/run.json"
        ).read_text(encoding="utf-8")
    )
    assert run_payload["config_snapshot"]["mode"] == "coding_agent_spec_aware"
    assert run_payload["config_snapshot"]["prompt_profile"] == "spec_aware"

    task_context = (
        run_dir / "baselines/coding_agent_spec_aware/task_context.txt"
    ).read_text(encoding="utf-8")
    assert "Canonical task/spec contract" in task_context
    assert "Normalized CV-Spec contract" in task_context
    assert '"expected_task_type"' in task_context
    assert '"expected_metric_values"' in task_context
    assert '"dataset_path_semantics"' in task_context
    assert '"run_history"' not in task_context
    assert '"failure_patterns"' not in task_context
    assert "ContextAssembler" not in task_context

    requirements = json.loads(
        (
            run_dir / "baselines/coding_agent_spec_aware/spec_requirements.json"
        ).read_text(encoding="utf-8")
    )
    downstream = requirements["downstream_expectations"]
    assert downstream["expected_task_id"] == "paper-002"
    assert isinstance(downstream["expected_metric_values"], list)
    assert downstream["minimum_metric_count"] >= 1


def test_single_agent_source_spec_baseline_surfaces_raw_source_spec_without_full_context_artifacts(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "single_agent_source_spec_module",
        "research/runners/coding_agent_runner.py",
    )
    payload = _coding_baseline_payload(project_name="paper_010")

    class _SourceSpecMockLLM(DeterministicMockLLMClient):
        def __init__(self) -> None:
            super().__init__(
                custom_text_by_role={"single_agent_source_spec_baseline": payload}
            )

    module._llm_symbols = lambda: (_SourceSpecMockLLM, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_single_agent_source_spec_baseline(
        task_id="paper-010",
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=1,
        max_repairs=0,
    )

    run_dir = artifact_root / "runs" / run_id
    expected = {
        "baselines/single_agent_source_spec/run_notes.md",
        "baselines/single_agent_source_spec/trace.json",
        "baselines/single_agent_source_spec/logs.txt",
        "baselines/single_agent_source_spec/run.json",
        "baselines/single_agent_source_spec/semantic_eval.json",
        "baselines/single_agent_source_spec/source_spec.yaml",
        "baselines/single_agent_source_spec/prompt.txt",
        "baselines/single_agent_source_spec/prompt_input_manifest.json",
        "baselines/single_agent_source_spec/evaluator_expectations.json",
        "baselines/single_agent_source_spec/iterations/attempt-00-plan.md",
        "baselines/single_agent_source_spec/iterations/attempt-00-response.txt",
        "baselines/single_agent_source_spec/iterations/attempt-00-checks.json",
        "baselines/single_agent_source_spec/workspace/generator/src/paper_010/main.py",
        "baselines/single_agent_source_spec/workspace/tester/tests/test_pipeline_smoke.py",
        "baselines/single_agent_source_spec/workspace/tester/tests/test_intent_contract.py",
        "run_outcome.json",
        "failure_summary.json",
        "failure_summary.md",
    }
    for relative_path in expected:
        assert (run_dir / relative_path).exists()

    assert expected.issubset(_artifact_paths(run_dir))
    forbidden = {
        "baselines/single_agent_source_spec/normalized_spec.json",
        "baselines/single_agent_source_spec/spec_requirements.json",
        "baselines/single_agent_source_spec/task_context.txt",
        "baselines/single_agent_source_spec/context/context.txt",
        "baselines/single_agent_source_spec/context/context_manifest.json",
        "baselines/single_agent_source_spec/prompt_manifest.json",
        "baselines/single_agent_source_spec/validation_findings.json",
    }
    for relative_path in forbidden:
        assert not (run_dir / relative_path).exists()

    run_payload = json.loads(
        (
            run_dir / "baselines/single_agent_source_spec/run.json"
        ).read_text(encoding="utf-8")
    )
    assert run_payload["config_snapshot"]["mode"] == "single_agent_source_spec"
    assert run_payload["config_snapshot"]["prompt_profile"] == "source_spec"

    prompt_text = (
        run_dir / "baselines/single_agent_source_spec/prompt.txt"
    ).read_text(encoding="utf-8")
    assert "Complete catalog-resolved source specification (verbatim)" in prompt_text
    assert "Temporal Action Recognition for CCTV Safety Events" in prompt_text
    assert "dataset_id: hmdb51" in prompt_text
    assert "Normalized CV-Spec contract" not in prompt_text
    assert '"downstream_expectations"' not in prompt_text
    assert '"expected_metric_values"' not in prompt_text
    assert "ContextAssembler" not in prompt_text

    prompt_manifest = json.loads(
        (
            run_dir / "baselines/single_agent_source_spec/prompt_input_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert prompt_manifest["condition"] == "single_agent_source_spec"
    assert prompt_manifest["runner_type"] == "executable single-agent baseline"
    assert prompt_manifest["prompt_profile"] == "source_spec"
    assert prompt_manifest["source_specification_visible_to_model"] is True
    assert prompt_manifest["derived_evaluator_contract_visible_to_model"] is False
    assert prompt_manifest["normalized_cv_spec_visible_to_model"] is False
    assert prompt_manifest["layered_context_used"] is False
    assert prompt_manifest["history_context_used"] is False
    assert prompt_manifest["failure_pattern_context_used"] is False
    assert prompt_manifest["architect_artifacts_used"] is False
    assert prompt_manifest["critic_artifacts_used"] is False
    assert prompt_manifest["verification_artifacts_used"] is False
    assert prompt_manifest["full_context_config_alignment_used"] is False
    assert prompt_manifest["orchestration_service_used"] is False
    assert prompt_manifest["multi_role_runtime_used"] is False

    evaluator_expectations = json.loads(
        (
            run_dir / "baselines/single_agent_source_spec/evaluator_expectations.json"
        ).read_text(encoding="utf-8")
    )
    assert evaluator_expectations["condition"] == "single_agent_source_spec"
    assert evaluator_expectations["prompt_profile"] == "source_spec"
    assert evaluator_expectations["runtime_contract"]["dry_run_required"] is True
    assert (
        "generator/src/paper_010/main.py"
        in evaluator_expectations["required_generator_paths"]
    )

    verifier_module = _load_module(
        "single_agent_source_spec_bundle_verifier",
        "tooling/scripts/spec2vision/verify_single_agent_source_spec_bundle.py",
    )
    verification = verifier_module.verify_single_agent_source_spec_bundle(run_dir)
    assert verification["verified"] is True
    assert verification["missing_required"] == []
    assert verification["unexpected_forbidden"] == {}


def test_fullspec_single_agent_runner_smoke(tmp_path: Path) -> None:
    module = _load_module(
        "fullspec_single_agent_runner_module",
        "research/runners/fullspec_single_agent_runner.py",
    )
    payload = _coding_baseline_payload(project_name="paper_001")

    class _FullspecMockLLM(DeterministicMockLLMClient):
        def __init__(self) -> None:
            super().__init__(
                custom_text_by_role={"single_agent_fullspec_baseline": payload}
            )

    module._llm_symbols = lambda: (_FullspecMockLLM, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_fullspec_single_agent_baseline(
        task_id="paper-001",
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=1,
        max_repairs=0,
    )

    run_dir = artifact_root / "runs" / run_id
    expected = {
        "baselines/single_agent_fullspec/run_notes.md",
        "baselines/single_agent_fullspec/trace.json",
        "baselines/single_agent_fullspec/logs.txt",
        "baselines/single_agent_fullspec/run.json",
        "baselines/single_agent_fullspec/semantic_eval.json",
        "baselines/single_agent_fullspec/normalized_spec.json",
        "baselines/single_agent_fullspec/validation_findings.json",
        "baselines/single_agent_fullspec/spec_source.yaml",
        "baselines/single_agent_fullspec/context/context.txt",
        "baselines/single_agent_fullspec/context/context_manifest.json",
        "baselines/single_agent_fullspec/prompt.txt",
        "baselines/single_agent_fullspec/prompt_manifest.json",
        "baselines/single_agent_fullspec/llm_calls/attempt-00-call-01.json",
        "baselines/single_agent_fullspec/iterations/attempt-00-prompt.txt",
        "baselines/single_agent_fullspec/iterations/attempt-00-checks.json",
        "baselines/single_agent_fullspec/workspace/generator/src/paper_001/main.py",
        "baselines/single_agent_fullspec/workspace/tester/tests/test_pipeline_smoke.py",
        "baselines/single_agent_fullspec/workspace/tester/tests/test_intent_contract.py",
        "run_outcome.json",
        "failure_summary.json",
        "failure_summary.md",
    }
    for relative_path in expected:
        assert (run_dir / relative_path).exists()

    assert expected.issubset(_artifact_paths(run_dir))
    semantic_eval = json.loads(
        (run_dir / "baselines/single_agent_fullspec/semantic_eval.json").read_text(
            encoding="utf-8"
        )
    )
    assert semantic_eval["text_source_kind"] == "generator_workspace"
    assert semantic_eval["status"] in {"aligned", "misaligned", "unavailable"}


def test_coding_agent_runner_critic_stress_profile_emits_stress_contract_test(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "coding_agent_runner_stress_module",
        "research/runners/coding_agent_runner.py",
    )
    module._llm_symbols = lambda: (DeterministicMockLLMClient, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_coding_agent_baseline(
        task_id="paper-002",
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=1,
        max_repairs=0,
        evaluation_profile="critic_stress",
    )

    run_dir = artifact_root / "runs" / run_id
    stress_test = (
        run_dir
        / "baselines"
        / "coding_agent"
        / "workspace"
        / "tester"
        / "tests"
        / "test_pipeline_stress_contract.py"
    )
    assert stress_test.exists()
    run_outcome = json.loads((run_dir / "run_outcome.json").read_text(encoding="utf-8"))
    assert run_outcome["evaluation_profile"] == "critic_stress"


def test_fullspec_single_agent_runner_critic_stress_profile_emits_stress_contract_test(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "fullspec_single_agent_runner_stress_module",
        "research/runners/fullspec_single_agent_runner.py",
    )
    payload = _coding_baseline_payload(project_name="paper_001")

    class _FullspecStressMockLLM(DeterministicMockLLMClient):
        def __init__(self) -> None:
            super().__init__(
                custom_text_by_role={"single_agent_fullspec_baseline": payload}
            )

    module._llm_symbols = lambda: (_FullspecStressMockLLM, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_fullspec_single_agent_baseline(
        task_id="paper-001",
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=1,
        max_repairs=0,
        evaluation_profile="critic_stress",
    )

    run_dir = artifact_root / "runs" / run_id
    stress_test = (
        run_dir
        / "baselines"
        / "single_agent_fullspec"
        / "workspace"
        / "tester"
        / "tests"
        / "test_pipeline_stress_contract.py"
    )
    assert stress_test.exists()
    run_outcome = json.loads((run_dir / "run_outcome.json").read_text(encoding="utf-8"))
    assert run_outcome["evaluation_profile"] == "critic_stress"


def test_coding_baseline_intent_contract_rejects_mock_markers(tmp_path: Path) -> None:
    module = _load_module(
        "coding_agent_runner_intent_module",
        "research/runners/coding_agent_runner.py",
    )
    intent_source = module._intent_contract_test_content(
        expect_requirements={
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
        _run_generated_baseline_intent_test(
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


def test_coding_baseline_intent_contract_accepts_point_cloud_task_signals(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "coding_agent_runner_intent_pointcloud_module",
        "research/runners/coding_agent_runner.py",
    )
    intent_source = module._intent_contract_test_content(
        expect_requirements={
            "require_dataset_signal": True,
            "require_eval_signal": True,
            "minimum_metric_count": 1,
            "expected_task_type": "3d-detection",
            "expected_metric_values": ["ap_3d"],
            "expected_modalities": ["point-cloud"],
        }
    )
    _run_generated_baseline_intent_test(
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
                "    lidar_scan = 'scan'\n"
                "    bev_projection = 'bev'\n"
                "    return {'lidar': lidar_scan, 'repr': bev_projection}\n"
            ),
            "eval.py": (
                "from __future__ import annotations\n\n"
                "def evaluate() -> dict[str, float]:\n"
                "    return {'ap_3d': 0.5, 'ap_bev': 0.6}\n"
            ),
        },
    )


def test_coding_baseline_intent_contract_accepts_temporal_action_task_signals(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "coding_agent_runner_intent_temporal_action_module",
        "research/runners/coding_agent_runner.py",
    )
    intent_source = module._intent_contract_test_content(
        expect_requirements={
            "require_dataset_signal": True,
            "require_eval_signal": True,
            "minimum_metric_count": 1,
            "expected_task_type": "temporal-action-recognition",
            "expected_metric_values": ["top1_accuracy", "f1_macro"],
            "expected_modalities": ["video"],
        }
    )
    _run_generated_baseline_intent_test(
        tmp_path=tmp_path,
        intent_source=intent_source,
        config_payload={
            "task_id": "paper-010",
            "runtime": {"dry_run_only": True},
            "task": {"type": "temporal-action-recognition"},
            "data": {"datasets": [{"path": "clips/train"}]},
            "eval": {
                "enabled": True,
                "metrics": ["top1_accuracy", "f1_macro", "latency_p95_ms"],
            },
        },
        package_name="paper_010",
        source_overrides={
            "pipeline.py": (
                "from __future__ import annotations\n\n"
                "def recognize_actions_from_clip() -> dict[str, str]:\n"
                "    clip_tensor = 'clip'\n"
                "    video_frames = 'frames'\n"
                "    return {'clip': clip_tensor, 'frames': video_frames}\n"
            ),
            "eval.py": (
                "from __future__ import annotations\n\n"
                "def evaluate() -> dict[str, float]:\n"
                "    return {'top1_accuracy': 0.7, 'f1_macro': 0.68}\n"
            ),
        },
    )


def test_coding_stress_contract_accepts_separator_only_task_id_variants(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "coding_agent_runner_stress_separator_module",
        "research/runners/coding_agent_runner.py",
    )
    stress_source = module._stress_intent_contract_test_content(  # noqa: SLF001
        expect_requirements={
            "require_dataset_signal": False,
            "require_eval_signal": False,
            "expected_task_id": "paper-008",
            "expected_task_type": "anomaly-segmentation",
            "expected_metric_values": [],
        }
    )
    _run_generated_baseline_stress_test(
        tmp_path=tmp_path,
        stress_source=stress_source,
        config_payload={
            "task_id": "paper_008",
            "model": {"type": "sparse_anomaly_segmenter"},
            "runtime": {"dry_run_only": True},
        },
    )


def test_coding_stress_contract_accepts_task_dot_type_when_task_type_missing(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "coding_agent_runner_stress_taskdottype_module",
        "research/runners/coding_agent_runner.py",
    )
    stress_source = module._stress_intent_contract_test_content(  # noqa: SLF001
        expect_requirements={
            "require_dataset_signal": False,
            "require_eval_signal": False,
            "expected_task_id": "paper-002",
            "expected_task_type": "segmentation",
            "expected_metric_values": [],
        }
    )
    _run_generated_baseline_stress_test(
        tmp_path=tmp_path,
        stress_source=stress_source,
        config_payload={
            "task_id": "paper-002",
            "task": {"type": "segmentation"},
            "runtime": {"dry_run_only": True},
        },
        package_name="paper_002",
    )


def test_coding_stress_contract_rejects_genuinely_wrong_task_id(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "coding_agent_runner_stress_wrong_task_module",
        "research/runners/coding_agent_runner.py",
    )
    stress_source = module._stress_intent_contract_test_content(  # noqa: SLF001
        expect_requirements={
            "require_dataset_signal": False,
            "require_eval_signal": False,
            "expected_task_id": "paper-008",
            "expected_task_type": "segmentation",
            "expected_metric_values": [],
        }
    )
    with pytest.raises(
        AssertionError, match="task_id must match normalized task.id for stress profile"
    ):
        _run_generated_baseline_stress_test(
            tmp_path=tmp_path,
            stress_source=stress_source,
            config_payload={
                "task_id": "paper-999",
                "task": {"type": "segmentation"},
                "runtime": {"dry_run_only": True},
            },
        )


def test_coding_stress_contract_rejects_missing_task_type_family_signal(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "coding_agent_runner_stress_missing_task_type_module",
        "research/runners/coding_agent_runner.py",
    )
    stress_source = module._stress_intent_contract_test_content(  # noqa: SLF001
        expect_requirements={
            "require_dataset_signal": False,
            "require_eval_signal": False,
            "expected_task_id": "paper-002",
            "expected_task_type": "segmentation",
            "expected_metric_values": [],
        }
    )
    with pytest.raises(
        AssertionError,
        match="task_type/task.type \\(or equivalent task-family signal\\) must be present for stress profile runs",
    ):
        _run_generated_baseline_stress_test(
            tmp_path=tmp_path,
            stress_source=stress_source,
            config_payload={
                "task_id": "paper-002",
                "runtime": {"dry_run_only": True},
            },
            package_name="paper_002",
        )


def test_fullspec_single_agent_runner_normalizes_intent_contract_defaults(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "fullspec_single_agent_runner_contract_defaults_module",
        "research/runners/fullspec_single_agent_runner.py",
    )
    project_name = "paper_010"
    failing_style_config = (
        "task:\n"
        "  id: paper-010\n"
        "  title: Temporal Action Recognition for CCTV Safety Events\n"
        "  type: temporal-action-recognition\n"
        "data:\n"
        "  train_path: artifacts/spec2vision/datasets/hmdb51/v1/train\n"
        "  val_path: artifacts/spec2vision/datasets/hmdb51/v1/val\n"
        "metrics:\n"
        "  targets:\n"
        "    - top1_accuracy\n"
        "    - f1_macro\n"
    )
    payload = _coding_baseline_payload(
        project_name=project_name,
        overrides={"generator/configs/default.yaml": failing_style_config},
    )

    class _FullspecContractDefaultsMockLLM(DeterministicMockLLMClient):
        def __init__(self) -> None:
            super().__init__(
                custom_text_by_role={"single_agent_fullspec_baseline": payload}
            )

    module._llm_symbols = lambda: (_FullspecContractDefaultsMockLLM, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_fullspec_single_agent_baseline(
        task_id="paper-010",
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=1,
        max_repairs=0,
    )

    run_dir = artifact_root / "runs" / run_id
    run_json = json.loads(
        (run_dir / "baselines" / "single_agent_fullspec" / "run.json").read_text(
            encoding="utf-8"
        )
    )
    assert run_json["status"] == "completed"

    checks = json.loads(
        (
            run_dir
            / "baselines"
            / "single_agent_fullspec"
            / "iterations"
            / "attempt-00-checks.json"
        ).read_text(encoding="utf-8")
    )
    assert checks["pytest_passed"] is True
    assert checks["tests_passed"] is True

    config_path = (
        run_dir
        / "baselines"
        / "single_agent_fullspec"
        / "workspace"
        / "generator"
        / "configs"
        / "default.yaml"
    )
    config_payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    assert config_payload.get("task_id") == "paper-010"
    runtime = dict(config_payload.get("runtime") or {})
    assert runtime.get("dry_run_only") is True
    eval_block = dict(config_payload.get("eval") or {})
    assert eval_block.get("enabled") is True
    assert len(list(eval_block.get("metrics") or [])) >= 1

    intent_test = (
        run_dir
        / "baselines"
        / "single_agent_fullspec"
        / "workspace"
        / "tester"
        / "tests"
        / "test_intent_contract.py"
    ).read_text(encoding="utf-8")
    assert "task_id must be a non-placeholder string" in intent_test
    assert "runtime.dry_run_only must be boolean" in intent_test


def test_fullspec_single_agent_runner_enforces_entrypoint_argv_contract(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "fullspec_single_agent_runner_entrypoint_contract_module",
        "research/runners/fullspec_single_agent_runner.py",
    )
    project_name = "paper_004"
    bad_main = (
        "from __future__ import annotations\n\n"
        "import argparse\n"
        "from pathlib import Path\n\n"
        "import yaml\n\n"
        "def main(argv: list[str] | None = None) -> int:\n"
        "    parser = argparse.ArgumentParser()\n"
        "    parser.add_argument('--config', required=True)\n"
        "    parser.add_argument('--dry-run', action='store_true')\n"
        "    args = parser.parse_args()\n"
        "    with Path(args.config).open('r', encoding='utf-8') as stream:\n"
        "        yaml.safe_load(stream)\n"
        "    return 0\n"
    )
    payload = _coding_baseline_payload(
        project_name=project_name,
        overrides={f"generator/src/{project_name}/main.py": bad_main},
    )

    class _FullspecEntrypointMismatchMockLLM(DeterministicMockLLMClient):
        def __init__(self) -> None:
            super().__init__(
                custom_text_by_role={"single_agent_fullspec_baseline": payload}
            )

    module._llm_symbols = lambda: (_FullspecEntrypointMismatchMockLLM, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_fullspec_single_agent_baseline(
        task_id="paper-004",
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=1,
        max_repairs=0,
    )

    run_dir = artifact_root / "runs" / run_id
    checks = json.loads(
        (
            run_dir
            / "baselines"
            / "single_agent_fullspec"
            / "iterations"
            / "attempt-00-checks.json"
        ).read_text(encoding="utf-8")
    )
    assert checks["entrypoint_contract_ok"] is False
    assert (
        "parser.parse_args must consume argv input"
        in checks["entrypoint_contract_error_excerpt"]
    )

    run_json = json.loads(
        (run_dir / "baselines" / "single_agent_fullspec" / "run.json").read_text(
            encoding="utf-8"
        )
    )
    assert run_json["status"] == "failed"
    assert run_json["terminal_failure_code"] == "INTEGRATION_FAILURE"


def test_fullspec_single_agent_runner_uses_catalog_spec_and_layered_context(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "fullspec_single_agent_runner_grounding_module",
        "research/runners/fullspec_single_agent_runner.py",
    )
    spec_path = tmp_path / "specs" / "paper-demo" / "spec.yaml"
    _write(
        spec_path,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-demo\n"
        "  title: Custom Fullspec Task\n"
        "  objective: Detect micro-vehicles from aerial imagery\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: aerial\n"
        "  constraints:\n"
        "    - deterministic execution\n"
        "data:\n"
        "  modalities:\n"
        "    - image\n"
        "  datasets:\n"
        "    - name: demo\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "pipeline:\n"
        "  stages:\n"
        "    - ingest\n"
        "    - detect\n"
        "    - evaluate\n"
        "  model_family: yolo\n"
        "quality:\n"
        "  metrics:\n"
        "    - mAP@0.5\n"
        "deliverables:\n"
        "  required_artifacts:\n"
        "    - model_training_script\n",
    )
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-demo\n"
        "    slug: paper-demo\n"
        f"    spec_path: {spec_path.as_posix()}\n",
    )
    payload = _coding_baseline_payload(project_name="paper_demo")

    class _FullspecGroundedMockLLM(DeterministicMockLLMClient):
        def __init__(self) -> None:
            super().__init__(
                custom_text_by_role={"single_agent_fullspec_baseline": payload}
            )

    module._llm_symbols = lambda: (_FullspecGroundedMockLLM, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_fullspec_single_agent_baseline(
        task_id="paper-demo",
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=1,
        max_repairs=0,
        catalog_path=catalog_path,
    )

    run_dir = artifact_root / "runs" / run_id
    run_summary = json.loads(
        (run_dir / "baselines" / "single_agent_fullspec" / "run.json").read_text(
            encoding="utf-8"
        )
    )
    assert run_summary["catalog_path"] == catalog_path.as_posix()
    assert run_summary["spec_path"] == spec_path.as_posix()

    normalized_spec = json.loads(
        (
            run_dir / "baselines" / "single_agent_fullspec" / "normalized_spec.json"
        ).read_text(encoding="utf-8")
    )
    assert normalized_spec["task"]["id"] == "paper-demo"
    assert (
        normalized_spec["task"]["objective"]
        == "Detect micro-vehicles from aerial imagery"
    )
    assert normalized_spec["domain"]["vertical"] == "aerial"

    prompt_text = (
        run_dir / "baselines" / "single_agent_fullspec" / "prompt.txt"
    ).read_text(encoding="utf-8")
    assert "NormalizedSpec:" in prompt_text
    assert '"objective": "Detect micro-vehicles from aerial imagery"' in prompt_text
    assert '"vertical": "aerial"' in prompt_text
    assert (
        "Canonical task grounding (use this exactly as task intent):" not in prompt_text
    )

    context_text = (
        run_dir / "baselines" / "single_agent_fullspec" / "context" / "context.txt"
    ).read_text(encoding="utf-8")
    assert "## task" in context_text
    assert "## domain" in context_text
    assert "## data" in context_text
    context_manifest = json.loads(
        (
            run_dir
            / "baselines"
            / "single_agent_fullspec"
            / "context"
            / "context_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert [item["layer_id"] for item in context_manifest["layers"]] == [
        "task",
        "domain",
        "data",
        "history",
        "known_failure_patterns",
        "role_instructions",
    ]

    spec_source = (
        run_dir / "baselines" / "single_agent_fullspec" / "spec_source.yaml"
    ).read_text(encoding="utf-8")
    assert "Custom Fullspec Task" in spec_source
    assert "Detect micro-vehicles from aerial imagery" in spec_source


def test_coding_agent_runner_flags_unavailable_runtime_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module(
        "coding_agent_runner_dependency_guard_module",
        "research/runners/coding_agent_runner.py",
    )
    project_name = "paper_002"
    bad_main = (
        "from __future__ import annotations\n\n"
        "import argparse\n"
        "from pathlib import Path\n\n"
        "import torch\n"
        "import yaml\n\n"
        "def main(argv: list[str] | None = None) -> int:\n"
        "    parser = argparse.ArgumentParser()\n"
        "    parser.add_argument('--dry-run', action='store_true')\n"
        "    parser.add_argument('--config', required=True)\n"
        "    parser.parse_args(argv)\n"
        "    return 0\n"
    )
    payload = _coding_baseline_payload(
        project_name=project_name,
        overrides={
            "generator/pyproject.toml": (
                "[project]\n"
                f'name = "{project_name}"\n'
                'version = "0.1.0"\n'
                'requires-python = ">=3.11"\n'
                'dependencies = ["pyyaml>=6.0", "torch>=2.0"]\n'
            ),
            f"generator/src/{project_name}/main.py": bad_main,
        },
    )

    class _DependencyMismatchMockLLM(DeterministicMockLLMClient):
        def __init__(self) -> None:
            super().__init__(custom_text_by_role={"coding_agent_baseline": payload})

    module._llm_symbols = lambda: (_DependencyMismatchMockLLM, LLMClientError)
    monkeypatch.setattr(module, "_runtime_unavailable_modules", lambda: ("torch",))
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_coding_agent_baseline(
        task_id="paper-002",
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=1,
        max_repairs=0,
    )

    run_dir = artifact_root / "runs" / run_id
    run_json = json.loads(
        (run_dir / "baselines/coding_agent/run.json").read_text(encoding="utf-8")
    )
    assert run_json["status"] == "failed"
    assert run_json["terminal_failure_code"] == "RUNTIME_DEPENDENCY_MISSING"

    failure_summary = json.loads(
        (run_dir / "failure_summary.json").read_text(encoding="utf-8")
    )
    assert "RUNTIME_DEPENDENCY_MISSING" in list(
        failure_summary.get("dominant_finding_codes", [])
    )


def test_coding_agent_runner_enforces_entrypoint_contract(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "coding_agent_runner_entrypoint_contract_module",
        "research/runners/coding_agent_runner.py",
    )
    project_name = "paper_003"
    bad_main = (
        "from __future__ import annotations\n\n"
        "import argparse\n"
        "from pathlib import Path\n\n"
        "import yaml\n\n"
        "def main() -> int:\n"
        "    parser = argparse.ArgumentParser()\n"
        "    parser.add_argument('--config', required=True)\n"
        "    args = parser.parse_args([])\n"
        "    with Path(args.config).open('r', encoding='utf-8') as stream:\n"
        "        yaml.safe_load(stream)\n"
        "    return 0\n"
    )
    payload = _coding_baseline_payload(
        project_name=project_name,
        overrides={f"generator/src/{project_name}/main.py": bad_main},
    )

    class _EntrypointMismatchMockLLM(DeterministicMockLLMClient):
        def __init__(self) -> None:
            super().__init__(custom_text_by_role={"coding_agent_baseline": payload})

    module._llm_symbols = lambda: (_EntrypointMismatchMockLLM, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_coding_agent_baseline(
        task_id="paper-003",
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=1,
        max_repairs=0,
    )

    run_dir = artifact_root / "runs" / run_id
    checks = json.loads(
        (
            run_dir / "baselines/coding_agent/iterations/attempt-00-checks.json"
        ).read_text(encoding="utf-8")
    )
    assert checks["entrypoint_contract_ok"] is False
    assert (
        "main must accept argv-style arguments"
        in checks["entrypoint_contract_error_excerpt"]
    )

    run_json = json.loads(
        (run_dir / "baselines/coding_agent/run.json").read_text(encoding="utf-8")
    )
    assert run_json["status"] == "failed"
    assert run_json["terminal_failure_code"] == "INTEGRATION_FAILURE"


def test_coding_agent_runner_blocks_shallow_config_only_passes(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "coding_agent_runner_intent_contract_module",
        "research/runners/coding_agent_runner.py",
    )
    project_name = "paper_004"
    shallow_config = f"task_id: {project_name}\nruntime:\n  dry_run_only: true\n"
    payload = _coding_baseline_payload(
        project_name=project_name,
        overrides={"generator/configs/default.yaml": shallow_config},
    )

    class _ShallowConfigMockLLM(DeterministicMockLLMClient):
        def __init__(self) -> None:
            super().__init__(custom_text_by_role={"coding_agent_baseline": payload})

    module._llm_symbols = lambda: (_ShallowConfigMockLLM, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_coding_agent_baseline(
        task_id="paper-004",
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=1,
        max_repairs=0,
    )

    run_dir = artifact_root / "runs" / run_id
    checks = json.loads(
        (
            run_dir / "baselines/coding_agent/iterations/attempt-00-checks.json"
        ).read_text(encoding="utf-8")
    )
    assert checks["entrypoint_contract_ok"] is True
    assert checks["importable"] is True
    assert checks["dry_run_ok"] is True
    assert checks["pytest_passed"] is False
    combined_pytest_output = (
        f"{checks['pytest_stdout_excerpt']}\n{checks['pytest_stderr_excerpt']}"
    )
    assert "test_pipeline_intent_contract" in combined_pytest_output

    run_json = json.loads(
        (run_dir / "baselines/coding_agent/run.json").read_text(encoding="utf-8")
    )
    assert run_json["status"] == "failed"
    assert run_json["terminal_failure_code"] == "PYTEST_FAILED"
    run_outcome = json.loads((run_dir / "run_outcome.json").read_text(encoding="utf-8"))
    assert run_outcome["tests_passed"] is False


def test_coding_agent_runner_recovers_file_map_schema_for_baseline_json_contract(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "coding_agent_runner_schema_recovery_module",
        "research/runners/coding_agent_runner.py",
    )
    payload = _coding_baseline_payload(
        project_name="paper_001",
        files_as_object=True,
        use_file_map_alias=True,
    )

    class _SchemaRecoveryMockLLM(DeterministicMockLLMClient):
        def __init__(self) -> None:
            super().__init__(custom_text_by_role={"coding_agent_baseline": payload})

    module._llm_symbols = lambda: (_SchemaRecoveryMockLLM, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_coding_agent_baseline(
        task_id="paper-001",
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=1,
        max_repairs=0,
    )

    run_dir = artifact_root / "runs" / run_id
    trace_payload = json.loads(
        (run_dir / "baselines/coding_agent/trace.json").read_text(encoding="utf-8")
    )
    attempts = list(trace_payload.get("attempts", []))
    assert attempts
    assert attempts[0].get("schema_recovery_used") is True

    run_json = json.loads(
        (run_dir / "baselines/coding_agent/run.json").read_text(encoding="utf-8")
    )
    assert run_json["status"] == "completed"

    run_outcome = json.loads((run_dir / "run_outcome.json").read_text(encoding="utf-8"))
    assert run_outcome["pipeline_runnable"] is True
    assert run_outcome["tests_passed"] is True
    conftest_path = (
        run_dir / "baselines/coding_agent/workspace/tester/tests/conftest.py"
    )
    assert conftest_path.exists()
    conftest_text = conftest_path.read_text(encoding="utf-8")
    assert "generator' / 'src" in conftest_text
    assert "sys.path.insert(0, resolved)" in conftest_text


def test_coding_agent_runner_aligns_pytest_pythonpath_with_generated_src(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module(
        "coding_agent_runner_pytest_env_module",
        "research/runners/coding_agent_runner.py",
    )
    workspace = tmp_path / "workspace"
    src_root = workspace / "generator" / "src"
    src_root.mkdir(parents=True, exist_ok=True)
    (workspace / "tester" / "tests").mkdir(parents=True, exist_ok=True)

    captured: dict[str, object] = {}

    def _fake_run(command, **kwargs):
        captured["command"] = list(command)
        captured["cwd"] = kwargs.get("cwd")
        captured["env"] = dict(kwargs.get("env", {}))
        return module.subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="ok",
            stderr="",
        )

    monkeypatch.setattr(module.subprocess, "run", _fake_run)
    payload = module._run_pytest(workspace)  # noqa: SLF001
    assert payload["executed"] is True
    assert payload["passed"] is True
    env = dict(captured["env"])
    expected_src = str(src_root.resolve())
    assert env["SPEC2VISION_BASELINE_SRC_ROOT"] == expected_src
    assert str(env["PYTHONPATH"]).split(module.os.pathsep)[0] == expected_src


def test_coding_agent_runner_preserves_best_attempt_for_terminal_outcome_consistency(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "coding_agent_runner_best_attempt_module",
        "research/runners/coding_agent_runner.py",
    )
    project_name = "paper_002"
    payload_attempt_0 = _coding_baseline_payload(
        project_name=project_name,
        overrides={
            f"generator/src/{project_name}/pipeline.py": (
                "from __future__ import annotations\n\n"
                "def build_pipeline() -> dict[str, str]\n"
                "    return {'status': 'broken'}\n"
            )
        },
    )
    payload_attempt_1 = _coding_baseline_payload(
        project_name=project_name,
        overrides={
            f"generator/src/{project_name}/main.py": (
                "from __future__ import annotations\n\n"
                "import argparse\n\n"
                "def main(argv=None):\n"
                "    parser = argparse.ArgumentParser()\n"
                "    parser.add_argument('--config')\n"
                "    parser.add_argument('--dry-run', action='store_true')\n"
                "    parser.parse_args()\n"
                "    return 0\n"
            )
        },
    )

    class _QueuedMockLLM(DeterministicMockLLMClient):
        def __init__(self) -> None:
            super().__init__()
            self._responses = [payload_attempt_0, payload_attempt_1]
            self._cursor = 0

        def complete(self, *, messages, metadata=None):  # type: ignore[override]
            if self._cursor < len(self._responses):
                self.custom_text_by_role["coding_agent_baseline"] = self._responses[
                    self._cursor
                ]
            else:
                self.custom_text_by_role["coding_agent_baseline"] = self._responses[-1]
            self._cursor += 1
            return super().complete(messages=messages, metadata=metadata)

    module._llm_symbols = lambda: (_QueuedMockLLM, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"

    run_id = module.run_coding_agent_baseline(
        task_id="paper-002",
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=2,
        max_repairs=1,
    )

    run_dir = artifact_root / "runs" / run_id
    run_json = json.loads(
        (run_dir / "baselines/coding_agent/run.json").read_text(encoding="utf-8")
    )
    trace = json.loads(
        (run_dir / "baselines/coding_agent/trace.json").read_text(encoding="utf-8")
    )
    run_outcome = json.loads((run_dir / "run_outcome.json").read_text(encoding="utf-8"))

    assert run_json["status"] == "failed"
    assert run_json["terminal_failure_code"] == "PYTEST_FAILED"
    assert run_json["last_attempt_failure_code"] == "INTEGRATION_FAILURE"
    assert run_json["evaluated_attempt_index"] == 0

    assert trace["terminal_failure_code"] == "PYTEST_FAILED"
    assert trace["last_attempt_failure_code"] == "INTEGRATION_FAILURE"
    assert trace["evaluated_attempt_index"] == 0
    assert trace["final_checks"]["pytest_executed"] is True
    assert trace["final_checks"]["pytest_passed"] is False
    assert trace["final_checks"]["core_checks_passed"] is True

    assert run_outcome["dominant_failure_code"] == "PYTEST_FAILED"
    assert run_outcome["tests_executed"] is True
    assert run_outcome["tests_passed"] is False


def test_naive_prompt_runner_marks_semantic_unavailable_without_comparable_artifacts(
    tmp_path: Path,
) -> None:
    module = _load_module(
        "naive_prompt_runner_mismatch_module",
        "research/runners/naive_prompt_runner.py",
    )

    class _OffTaskMockLLM(DeterministicMockLLMClient):
        def __init__(self) -> None:
            super().__init__(
                custom_text_by_role={
                    "naive_prompt_baseline": (
                        "Detect and classify handwritten text in scanned documents."
                    )
                }
            )

    module._llm_symbols = lambda: (_OffTaskMockLLM, LLMClientError)
    artifact_root = tmp_path / "artifacts"
    db_path = tmp_path / "run_store.sqlite3"
    run_id = module.run_naive_prompt_baseline(
        task_id="paper-001",
        db_path=db_path,
        artifact_root=artifact_root,
    )

    run_dir = artifact_root / "runs" / run_id
    semantic_eval = json.loads(
        (run_dir / "baselines/naive_prompt/semantic_eval.json").read_text(
            encoding="utf-8"
        )
    )
    assert semantic_eval["status"] == "unavailable"
    assert semantic_eval["aligned"] is None
    assert semantic_eval["text_source_kind"] == "llm_response_only"

    run_outcome = json.loads((run_dir / "run_outcome.json").read_text(encoding="utf-8"))
    assert run_outcome["task_semantically_aligned"] is None
    assert run_outcome["semantic_alignment_available"] is False

    failure_summary = json.loads(
        (run_dir / "failure_summary.json").read_text(encoding="utf-8")
    )
    assert "MODEL_TASK_INCOMPATIBLE" not in list(
        failure_summary.get("dominant_finding_codes", [])
    )


def test_naive_prompt_runner_main_runs_all_tasks_from_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module(
        "naive_prompt_runner_main_all_module",
        "research/runners/naive_prompt_runner.py",
    )
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "  - id: paper-002\n"
        "  - id: paper-003\n",
    )

    observed: list[str] = []

    def _fake_run(*, task_id: str, db_path: Path, artifact_root: Path, **kwargs) -> str:
        observed.append(task_id)
        return f"baseline-naive-{task_id}"

    monkeypatch.setattr(module, "run_naive_prompt_baseline", _fake_run)
    exit_code = module.main(
        [
            "--all-tasks",
            "--catalog-path",
            str(catalog_path),
            "--db-path",
            str(tmp_path / "run_store.sqlite3"),
            "--artifact-root",
            str(tmp_path / "artifacts"),
        ]
    )

    assert exit_code == 0
    assert observed == ["paper-001", "paper-002", "paper-003"]


def test_naive_prompt_runner_main_runs_selected_tasks_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module(
        "naive_prompt_runner_main_selected_module",
        "research/runners/naive_prompt_runner.py",
    )

    observed: list[str] = []

    def _fake_run(*, task_id: str, db_path: Path, artifact_root: Path, **kwargs) -> str:
        observed.append(task_id)
        return f"baseline-naive-{task_id}"

    monkeypatch.setattr(module, "run_naive_prompt_baseline", _fake_run)
    exit_code = module.main(
        [
            "--task-id",
            "paper-003",
            "--task-id",
            "paper-001",
            "--task-id",
            "paper-003",
            "--db-path",
            str(tmp_path / "run_store.sqlite3"),
            "--artifact-root",
            str(tmp_path / "artifacts"),
        ]
    )

    assert exit_code == 0
    assert observed == ["paper-003", "paper-001"]


def test_naive_prompt_runner_groups_multi_task_command_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module(
        "naive_prompt_runner_main_group_module",
        "research/runners/naive_prompt_runner.py",
    )
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "  - id: paper-002\n",
    )
    observed_run_ids: list[str] = []

    def _fake_run(*, task_id: str, db_path: Path, artifact_root: Path, **kwargs) -> str:
        run_id = f"baseline-naive-{task_id}"
        observed_run_ids.append(run_id)
        run_dir = artifact_root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
        return run_id

    grouped_payloads: list[dict[str, object]] = []

    class _FakeRunStore:
        def __init__(self, *args, **kwargs):
            pass

        def group_runs(self, run_ids, *, group_id: str, metadata=None):
            grouped_payloads.append(
                {
                    "run_ids": list(run_ids),
                    "group_id": group_id,
                    "metadata": dict(metadata or {}),
                }
            )
            group_dir = tmp_path / "artifacts" / "runs" / group_id
            group_dir.mkdir(parents=True, exist_ok=True)
            return group_dir

    monkeypatch.setattr(module, "run_naive_prompt_baseline", _fake_run)
    monkeypatch.setattr(module, "RunStore", _FakeRunStore)
    exit_code = module.main(
        [
            "--all-tasks",
            "--catalog-path",
            str(catalog_path),
            "--db-path",
            str(tmp_path / "run_store.sqlite3"),
            "--artifact-root",
            str(tmp_path / "artifacts"),
        ]
    )
    assert exit_code == 0
    assert observed_run_ids == ["baseline-naive-paper-001", "baseline-naive-paper-002"]
    assert len(grouped_payloads) == 1
    assert grouped_payloads[0]["run_ids"] == observed_run_ids
