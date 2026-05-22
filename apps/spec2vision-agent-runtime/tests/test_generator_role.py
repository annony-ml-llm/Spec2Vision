from __future__ import annotations

import json
import importlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from spec2vision_agent_runtime import DeterministicMockLLMClient
from spec2vision_agent_runtime.llm import LLMResponse, LLMUsage
from spec2vision_agent_runtime.roles.architect_generator_contract import (
    compile_architect_generator_contract,
)
from spec2vision_agent_runtime.roles.generator import GeneratorRole
from spec2vision_agent_runtime.roles.base import (
    IntegrationFailure,
    LLMMissingRequiredArtifacts,
    write_text_artifact,
)


def _minimal_spec() -> dict[str, Any]:
    return {
        "version": "cv-spec/v0.1",
        "task": {
            "id": "task-gen-001",
            "title": "Generator Runtime Test",
            "type": "detection",
        },
        "data": {
            "datasets": [
                {"name": "demo", "split": "train", "annotation_type": "bbox"},
                {"name": "demo", "split": "val", "annotation_type": "bbox"},
            ]
        },
        "pipeline": {
            "stages": ["ingest", "preprocess", "train", "evaluate"],
        },
    }


def _minimal_spec_without_train_requirements() -> dict[str, Any]:
    spec = _minimal_spec()
    spec["pipeline"] = {
        "stages": ["ingest", "preprocess", "evaluate"],
    }
    return spec


def _execute(
    role: GeneratorRole,
    artifact_root: Path,
    normalized_spec: dict[str, Any],
    *,
    mechanism_switches: dict[str, Any] | None = None,
):
    return role.execute(
        run_id="run-gen-001",
        task_id="task-gen-001",
        normalized_spec=normalized_spec,
        artifact_root=artifact_root,
        context="runtime context",
        attempt_index=0,
        max_retries=2,
        spec_version="cv-spec/v0.1",
        prompt="generator prompt",
        context_keys=tuple(sorted(normalized_spec.keys())),
        round_index=1,
        incoming_handoff=None,
        mechanism_switches=mechanism_switches,
    )


def _execute_and_load_default_scaffold_config(
    tmp_path: Path,
    *,
    run_name: str,
    normalized_spec: dict[str, Any],
) -> tuple[dict[str, Any], Any, Path]:
    import yaml

    role = GeneratorRole(llm_client=DeterministicMockLLMClient())
    artifact_root = tmp_path / "runs" / run_name / "roles"
    _seed_architect_outputs(artifact_root)
    result = _execute(role, artifact_root, normalized_spec)
    assert result.status == "success"
    payload = yaml.safe_load(
        (artifact_root / "generator" / "configs" / "default.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert isinstance(payload, dict)
    return payload, result, artifact_root


def _seed_architect_outputs(artifact_root: Path) -> None:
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


def _seed_semantic_architect_outputs(artifact_root: Path, *, task_id: str) -> None:
    module_map_payload = {
        "task_id": task_id,
        "spec_version": "cv-spec/v0.1",
        "nodes": [
            {"id": "entrypoint"},
            {"id": "data_loader"},
            {"id": "preprocess"},
            {"id": "segment"},
            {"id": "postprocess"},
            {"id": "evaluate"},
        ],
        "edges": [
            {"from": "entrypoint", "to": "data_loader", "interface": "DatasetConfig"},
            {"from": "data_loader", "to": "preprocess", "interface": "ImageBatch"},
            {"from": "preprocess", "to": "segment", "interface": "TensorBatch"},
            {"from": "segment", "to": "postprocess", "interface": "RawMask"},
            {"from": "postprocess", "to": "evaluate", "interface": "Mask"},
        ],
    }
    interfaces_payload = {
        "contracts": {
            "entrypoint": {"inputs": ["run_config"], "outputs": ["context"]},
            "data_loader": {"inputs": ["manifest"], "outputs": ["images"]},
            "preprocess": {"inputs": ["images"], "outputs": ["features"]},
            "segment": {"inputs": ["features"], "outputs": ["raw_masks"]},
            "postprocess": {"inputs": ["raw_masks"], "outputs": ["mask"]},
            "evaluate": {"inputs": ["mask"], "outputs": ["metrics"]},
        }
    }
    compiled = compile_architect_generator_contract(
        task_id=task_id,
        spec_version="cv-spec/v0.1",
        module_map=module_map_payload,
        interfaces=interfaces_payload,
        fail_on_unmappable_modules=True,
    )
    (artifact_root / "architect").mkdir(parents=True, exist_ok=True)
    (artifact_root / "architect" / "module_map.json").write_text(
        json.dumps(module_map_payload, ensure_ascii=True, sort_keys=True),
        encoding="utf-8",
    )
    write_text_artifact(
        artifact_root,
        "architect/interfaces.yaml",
        (
            "contracts:\n"
            "  entrypoint:\n"
            "    inputs: [run_config]\n"
            "    outputs: [context]\n"
            "  data_loader:\n"
            "    inputs: [manifest]\n"
            "    outputs: [images]\n"
            "  preprocess:\n"
            "    inputs: [images]\n"
            "    outputs: [features]\n"
            "  segment:\n"
            "    inputs: [features]\n"
            "    outputs: [raw_masks]\n"
            "  postprocess:\n"
            "    inputs: [raw_masks]\n"
            "    outputs: [mask]\n"
            "  evaluate:\n"
            "    inputs: [mask]\n"
            "    outputs: [metrics]\n"
        ),
    )
    (artifact_root / "architect" / "generator_contract.json").write_text(
        json.dumps(compiled, ensure_ascii=True, sort_keys=True),
        encoding="utf-8",
    )


def _generator_payload(
    *,
    project_name: str,
    main_content: str,
    pipeline_content: str,
    include_train: bool = True,
) -> str:
    files: dict[str, str] = {
        "generator/README.md": "# Generated Project\n",
        "generator/pyproject.toml": (
            "[project]\n"
            f'name = "{project_name}"\n'
            'version = "0.1.0"\n'
            'requires-python = ">=3.11"\n'
            "\n"
            "[build-system]\n"
            'requires = ["setuptools>=69", "wheel"]\n'
            'build-backend = "setuptools.build_meta"\n'
        ),
        "generator/configs/default.yaml": "task_id: demo\nruntime:\n  dry_run_only: true\n",
        "generator/.gitignore": "__pycache__/\n*.pyc\n.venv/\n",
        f"generator/src/{project_name}/__init__.py": "__all__ = ['main']\n",
        f"generator/src/{project_name}/main.py": main_content,
        f"generator/src/{project_name}/pipeline.py": pipeline_content,
        f"generator/src/{project_name}/data.py": (
            "from __future__ import annotations\n\n"
            "def load_data() -> dict[str, object]:\n"
            "    return {'status': 'ok'}\n"
        ),
        f"generator/src/{project_name}/model.py": (
            "from __future__ import annotations\n\n"
            "def build_model() -> dict[str, object]:\n"
            "    return {'model': 'baseline'}\n"
        ),
        f"generator/src/{project_name}/eval.py": (
            "from __future__ import annotations\n\n"
            "def evaluate() -> dict[str, float]:\n"
            "    return {'score': 0.0}\n"
        ),
    }
    if include_train:
        files[f"generator/src/{project_name}/train.py"] = (
            "from __future__ import annotations\n\n"
            "def train() -> dict[str, object]:\n"
            "    return {'trained': False}\n"
        )
    payload = {
        "project_name": project_name,
        "files": [
            {"path": path, "content": content}
            for path, content in sorted(files.items())
        ],
    }
    return json.dumps(payload, ensure_ascii=True)


def _contract_compliant_main_content(*, description: str = "demo") -> str:
    return (
        "from __future__ import annotations\n\n"
        "import argparse\n"
        "from pathlib import Path\n\n"
        "import yaml\n\n"
        "def build_parser() -> argparse.ArgumentParser:\n"
        f"    parser = argparse.ArgumentParser(description={description!r})\n"
        "    parser.add_argument('--config', default='configs/default.yaml')\n"
        "    parser.add_argument('--dry-run', action='store_true')\n"
        "    return parser\n\n"
        "def load_config(path: Path) -> dict[str, object]:\n"
        "    with path.open('r', encoding='utf-8') as stream:\n"
        "        return dict(yaml.safe_load(stream) or {})\n\n"
        "def main(argv: list[str] | None = None) -> int:\n"
        "    args = build_parser().parse_args(argv)\n"
        "    if args.dry_run:\n"
        "        load_config(Path(args.config))\n"
        "        return 0\n"
        "    return 0\n\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"
    )


def _pipeline_ok_content() -> str:
    return (
        "from __future__ import annotations\n\n"
        "def pipeline_graph() -> str:\n"
        "    return 'ok'\n"
    )


class _SequentialGeneratorLLMClient:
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


def test_generator_writes_runnable_project_skeleton(tmp_path: Path) -> None:
    role = GeneratorRole(llm_client=DeterministicMockLLMClient())
    artifact_root = tmp_path / "runs" / "run-gen-001" / "roles"
    _seed_architect_outputs(artifact_root)

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    project_name = str(result.metadata["project_name"])
    expected = {
        "generator/llm_calls/attempt-00-call-01.json",
        "generator/README.md",
        "generator/pyproject.toml",
        "generator/configs/default.yaml",
        "generator/.gitignore",
        f"generator/src/{project_name}/__init__.py",
        f"generator/src/{project_name}/main.py",
        f"generator/src/{project_name}/pipeline.py",
        f"generator/src/{project_name}/data.py",
        f"generator/src/{project_name}/model.py",
        f"generator/src/{project_name}/eval.py",
        f"generator/src/{project_name}/train.py",
    }
    assert expected.issubset(set(result.artifacts))
    for relative_path in expected:
        assert (artifact_root / relative_path).exists()


def test_generator_template_scaffold_recovers_missing_boilerplate(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-template-scaffold" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    payload = json.loads(
        _generator_payload(
            project_name=project_name,
            main_content=_contract_compliant_main_content(),
            pipeline_content=_pipeline_ok_content(),
        )
    )
    payload["files"] = [
        item
        for item in payload["files"]
        if str(item.get("path", "")).startswith(f"generator/src/{project_name}/")
    ]
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": json.dumps(payload, ensure_ascii=True)}
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    assert (artifact_root / "generator" / "README.md").exists()
    assert (artifact_root / "generator" / "pyproject.toml").exists()
    assert (artifact_root / "generator" / "configs" / "default.yaml").exists()
    assert (artifact_root / "generator" / ".gitignore").exists()
    assert (artifact_root / "generator" / "src" / project_name / "__init__.py").exists()
    assert "templated_scaffold_files" in result.metadata
    assert "generator/README.md" in set(result.metadata["templated_scaffold_files"])


def test_generator_scaffold_config_includes_spec_compat_aliases(tmp_path: Path) -> None:
    import yaml

    role = GeneratorRole(llm_client=DeterministicMockLLMClient())
    artifact_root = tmp_path / "runs" / "run-gen-compat-scaffold" / "roles"
    _seed_architect_outputs(artifact_root)
    spec = _minimal_spec()
    spec["data"] = {
        "datasets": [
            {"name": "demo", "split": "train", "path": "datasets/demo/train"},
            {"name": "demo", "split": "val", "path": "datasets/demo/val"},
        ]
    }
    spec["quality"] = {"metrics": ["mAP@0.5"]}

    result = _execute(role, artifact_root, spec)

    assert result.status == "success"
    config_payload = yaml.safe_load(
        (artifact_root / "generator" / "configs" / "default.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert isinstance(config_payload, dict)
    assert config_payload["dataset_path"] == "datasets/demo/train"
    assert config_payload["train_path"] == "datasets/demo/train"
    assert config_payload["val_path"] == "datasets/demo/val"
    assert "dataset" in config_payload
    assert "data" in config_payload
    assert "datasets" in config_payload
    assert "eval" in config_payload
    assert config_payload["data"]["train_path"] == "datasets/demo/train"
    assert config_payload["data"]["val_path"] == "datasets/demo/val"


def test_generator_scaffold_config_can_disable_compatibility_aliases(
    tmp_path: Path,
) -> None:
    import yaml

    role = GeneratorRole(llm_client=DeterministicMockLLMClient())
    artifact_root = tmp_path / "runs" / "run-gen-compat-disabled" / "roles"
    _seed_architect_outputs(artifact_root)
    spec = _minimal_spec()
    spec["data"] = {
        "datasets": [
            {"name": "demo", "split": "train", "path": "datasets/demo/train"},
            {"name": "demo", "split": "val", "path": "datasets/demo/val"},
        ]
    }
    spec["quality"] = {"metrics": ["mAP@0.5"]}

    result = _execute(
        role,
        artifact_root,
        spec,
        mechanism_switches={"compatibility_scaffold_enabled": False},
    )

    assert result.status == "success"
    config_payload = yaml.safe_load(
        (artifact_root / "generator" / "configs" / "default.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert isinstance(config_payload, dict)
    assert config_payload == {
        "task_id": "task_gen_001",
        "runtime": {"dry_run_only": True},
        "dataset_path": "datasets/demo/train",
        "train_path": "datasets/demo/train",
        "val_path": "datasets/demo/val",
        "eval": {
            "enabled": True,
            "metrics": ["mAP@0.5"],
            "report_path": "reports/task_gen_001_evaluation.json",
        },
    }
    assert config_payload["runtime"]["dry_run_only"] is True
    assert "data_path" not in config_payload
    assert "dataset" not in config_payload
    assert "data" not in config_payload
    assert "datasets" not in config_payload
    assert result.metadata["compatibility_scaffold_enabled"] is False


def test_generator_ignores_llm_scaffold_overrides(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-ignore-scaffold-overrides" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    payload = json.loads(
        _generator_payload(
            project_name=project_name,
            main_content=_contract_compliant_main_content(),
            pipeline_content=_pipeline_ok_content(),
        )
    )
    for entry in payload["files"]:
        if entry["path"] == "generator/README.md":
            entry["content"] = "MALICIOUS README OVERRIDE"
        if entry["path"] == "generator/configs/default.yaml":
            entry["content"] = "task_id: malicious_override\n"
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": json.dumps(payload, ensure_ascii=True)}
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    readme_text = (artifact_root / "generator" / "README.md").read_text(
        encoding="utf-8"
    )
    config_text = (artifact_root / "generator" / "configs" / "default.yaml").read_text(
        encoding="utf-8"
    )
    assert "MALICIOUS README OVERRIDE" not in readme_text
    assert "malicious_override" not in config_text
    ignored_paths = set(result.metadata["scaffold_owned_paths_ignored_from_llm"])
    assert "generator/README.md" in ignored_paths
    assert "generator/configs/default.yaml" in ignored_paths


def test_generator_uses_deterministic_project_name_when_llm_differs(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-deterministic-project-name" / "roles"
    _seed_architect_outputs(artifact_root)
    payload = json.loads(
        _generator_payload(
            project_name="task_gen_001",
            main_content=_contract_compliant_main_content(),
            pipeline_content=_pipeline_ok_content(),
        )
    )
    payload["project_name"] = "rogue_model_project"
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": json.dumps(payload, ensure_ascii=True)}
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    assert result.metadata["project_name"] == "task_gen_001"
    assert result.metadata["llm_project_name_mismatch_detected"] is True
    assert "rogue_model_project" in set(result.metadata["llm_reported_project_names"])
    assert (artifact_root / "generator" / "src" / "task_gen_001" / "main.py").exists()


def test_generator_scaffold_config_top_level_train_val_paths_only(
    tmp_path: Path,
) -> None:
    spec = _minimal_spec()
    spec["data"] = {}
    spec["train_path"] = "datasets/top/train"
    spec["val_path"] = "datasets/top/val"

    config_payload, _, _ = _execute_and_load_default_scaffold_config(
        tmp_path,
        run_name="run-gen-config-top-level-train-val",
        normalized_spec=spec,
    )

    assert config_payload["dataset_path"] == "datasets/top/train"
    assert config_payload["train_path"] == "datasets/top/train"
    assert config_payload["val_path"] == "datasets/top/val"
    assert config_payload["data"]["train_path"] == "datasets/top/train"
    assert config_payload["data"]["val_path"] == "datasets/top/val"


def test_generator_scaffold_config_dataset_path_only(tmp_path: Path) -> None:
    spec = _minimal_spec()
    spec["data"] = {"dataset": {"name": "only-dataset-path", "path": "datasets/root"}}

    config_payload, _, _ = _execute_and_load_default_scaffold_config(
        tmp_path,
        run_name="run-gen-config-dataset-path-only",
        normalized_spec=spec,
    )

    assert config_payload["dataset_path"] == "datasets/root"
    assert config_payload["train_path"] == "datasets/root"
    assert config_payload["val_path"] == "datasets/root"
    assert config_payload["dataset"]["path"] == "datasets/root"


def test_generator_scaffold_config_no_explicit_dataset_paths(tmp_path: Path) -> None:
    spec = _minimal_spec()

    config_payload, _, _ = _execute_and_load_default_scaffold_config(
        tmp_path,
        run_name="run-gen-config-no-paths",
        normalized_spec=spec,
    )

    assert config_payload["dataset_path"] == "data/dataset"
    assert config_payload["train_path"] == "data/dataset"
    assert config_payload["val_path"] == "data/dataset"


def test_generator_scaffold_config_preserves_existing_eval_section(
    tmp_path: Path,
) -> None:
    spec = _minimal_spec()
    spec["eval"] = {"enabled": False, "required_metrics": ["mAP@0.5"]}

    config_payload, _, _ = _execute_and_load_default_scaffold_config(
        tmp_path,
        run_name="run-gen-config-eval-present",
        normalized_spec=spec,
    )

    assert config_payload["eval"]["enabled"] is False
    assert config_payload["eval"]["required_metrics"] == ["mAP@0.5"]


def test_generator_scaffold_config_supports_data_dataset_shape(tmp_path: Path) -> None:
    spec = _minimal_spec()
    spec["data"] = {
        "dataset": {
            "name": "nested-shape",
            "path": "datasets/nested/root",
            "train_path": "datasets/nested/train",
            "val_path": "datasets/nested/val",
        }
    }

    config_payload, _, _ = _execute_and_load_default_scaffold_config(
        tmp_path,
        run_name="run-gen-config-data-dataset-shape",
        normalized_spec=spec,
    )

    assert config_payload["dataset_path"] == "datasets/nested/root"
    assert config_payload["train_path"] == "datasets/nested/train"
    assert config_payload["val_path"] == "datasets/nested/val"
    assert config_payload["data"]["dataset"]["path"] == "datasets/nested/root"


def test_generator_scaffold_config_single_dataset_without_split(tmp_path: Path) -> None:
    spec = _minimal_spec()
    spec["data"] = {"datasets": [{"name": "single", "path": "datasets/single/root"}]}

    config_payload, _, _ = _execute_and_load_default_scaffold_config(
        tmp_path,
        run_name="run-gen-config-single-dataset-no-split",
        normalized_spec=spec,
    )

    assert config_payload["dataset_path"] == "datasets/single/root"
    assert config_payload["train_path"] == "datasets/single/root"
    assert config_payload["val_path"] == "datasets/single/root"
    assert len(config_payload["datasets"]) == 1
    assert config_payload["datasets"][0]["path"] == "datasets/single/root"
    assert "split" not in config_payload["datasets"][0]


def test_generator_main_module_import_smoke(tmp_path: Path) -> None:
    role = GeneratorRole(llm_client=DeterministicMockLLMClient())
    artifact_root = tmp_path / "runs" / "run-gen-import" / "roles"
    _seed_architect_outputs(artifact_root)

    result = _execute(role, artifact_root, _minimal_spec())
    project_name = str(result.metadata["project_name"])
    src_root = artifact_root / "generator" / "src"

    import sys

    sys.path.insert(0, str(src_root))
    try:
        module = importlib.import_module(f"{project_name}.main")
        assert hasattr(module, "build_parser")
        parser = module.build_parser()
        help_text = parser.format_help()
        assert "--dry-run" in help_text
        assert "--config" in help_text
    finally:
        sys.path = [entry for entry in sys.path if entry != str(src_root)]
        sys.modules.pop(f"{project_name}.main", None)
        sys.modules.pop(project_name, None)


def test_generator_structural_repair_round_fixes_static_failure(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-structural-repair" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    initial_payload = json.loads(
        _generator_payload(
            project_name=project_name,
            main_content=(
                "from __future__ import annotations\n\ndef main(:\n    return 0\n"
            ),
            pipeline_content=(
                "from __future__ import annotations\n\n"
                "def pipeline_graph() -> str:\n"
                "    return 'ok'\n"
            ),
        )
    )
    initial_payload["files"] = [
        item
        for item in initial_payload["files"]
        if str(item.get("path", "")).startswith(f"generator/src/{project_name}/")
    ]
    repair_payload = {
        "project_name": project_name,
        "files": [
            {
                "path": f"generator/src/{project_name}/main.py",
                "content": _contract_compliant_main_content(),
            }
        ],
    }
    role = GeneratorRole(
        llm_client=_SequentialGeneratorLLMClient(
            [
                json.dumps(initial_payload, ensure_ascii=True),
                json.dumps(repair_payload, ensure_ascii=True),
            ]
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    assert result.metadata["structural_repair_attempted"] is True
    assert result.metadata["structural_repair_succeeded"] is True
    assert "generator/repair_summary.json" in set(result.artifacts)
    repair_summary = json.loads(
        (artifact_root / "generator" / "repair_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert repair_summary["attempted"] is True
    assert repair_summary["succeeded"] is True


def test_generator_repair_summary_written_when_no_repair_triggered(
    tmp_path: Path,
) -> None:
    role = GeneratorRole(llm_client=DeterministicMockLLMClient())
    artifact_root = tmp_path / "runs" / "run-gen-repair-summary-terminal" / "roles"
    _seed_architect_outputs(artifact_root)

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    assert "generator/repair_summary.json" in set(result.artifacts)
    repair_summary = json.loads(
        (artifact_root / "generator" / "repair_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert repair_summary["triggered"] is False
    assert repair_summary["attempted"] is False
    assert repair_summary["terminal_fatal_findings_count"] == 0


def test_generator_structural_repair_can_be_disabled_via_mechanism_switch(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-repair-disabled" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    initial_payload = json.loads(
        _generator_payload(
            project_name=project_name,
            main_content=(
                "from __future__ import annotations\n\ndef main(:\n    return 0\n"
            ),
            pipeline_content=_pipeline_ok_content(),
        )
    )
    initial_payload["files"] = [
        item
        for item in initial_payload["files"]
        if str(item.get("path", "")).startswith(f"generator/src/{project_name}/")
    ]
    llm_client = _SequentialGeneratorLLMClient(
        [json.dumps(initial_payload, ensure_ascii=True)]
    )
    role = GeneratorRole(llm_client=llm_client)

    with pytest.raises(IntegrationFailure):
        _execute(
            role,
            artifact_root,
            _minimal_spec(),
            mechanism_switches={"structural_repair_enabled": False},
        )

    assert len(llm_client.calls) == 1
    repair_summary = json.loads(
        (artifact_root / "generator" / "repair_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert repair_summary["enabled"] is False
    assert repair_summary["attempted"] is False


def test_generator_static_preflight_can_be_disabled_via_mechanism_switch(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-static-preflight-disabled" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    payload = _generator_payload(
        project_name=project_name,
        main_content=_contract_compliant_main_content(),
        pipeline_content=(
            "from __future__ import annotations\n\n"
            "def pipeline_graph(:\n"
            "    return 'broken'\n"
        ),
    )
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": payload}
        )
    )

    result = _execute(
        role,
        artifact_root,
        _minimal_spec(),
        mechanism_switches={"generator_static_preflight_enabled": False},
    )

    assert result.status == "success"
    assert result.metadata["generator_static_preflight_enabled"] is False
    assert result.metadata["generator_static_checks_ran"] is False
    assert result.metadata["structural_repair_triggered"] is False
    static_checks = json.loads(
        (artifact_root / "generator" / "static_checks.json").read_text(encoding="utf-8")
    )
    assert static_checks["enabled"] is False
    assert static_checks["skipped_by_mechanism_switch"] is True
    assert static_checks["generator_importable"] is True
    assert static_checks["runtime_entrypoint_contract_status"] == (
        "passed_post_generation_validation"
    )
    assert not (artifact_root / "generator" / "static_findings.json").exists()


def test_generator_structural_repair_targets_intent_shallow_markers(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-intent-repair" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    initial_payload = json.loads(
        _generator_payload(
            project_name=project_name,
            main_content=_contract_compliant_main_content(),
            pipeline_content=_pipeline_ok_content(),
        )
    )
    for item in initial_payload["files"]:
        if str(item.get("path", "")).endswith("/eval.py"):
            item["content"] = (
                "from __future__ import annotations\n\n"
                "def evaluate() -> dict[str, float]:\n"
                "    # mock evaluation metrics are not allowed by intent checks\n"
                "    return {'mock metric': 0.0}\n"
            )
    initial_payload["files"] = [
        item
        for item in initial_payload["files"]
        if str(item.get("path", "")).startswith(f"generator/src/{project_name}/")
    ]
    repair_payload = {
        "project_name": project_name,
        "files": [
            {
                "path": f"generator/src/{project_name}/eval.py",
                "content": (
                    "from __future__ import annotations\n\n"
                    "def evaluate() -> dict[str, float]:\n"
                    "    return {'score': 0.7}\n"
                ),
            }
        ],
    }
    role = GeneratorRole(
        llm_client=_SequentialGeneratorLLMClient(
            [
                json.dumps(initial_payload, ensure_ascii=True),
                json.dumps(repair_payload, ensure_ascii=True),
            ]
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    assert result.metadata["structural_repair_attempted"] is True
    assert result.metadata["structural_repair_succeeded"] is True
    repair_call = json.loads(
        (
            artifact_root / "generator" / "llm_calls" / "attempt-00-call-02.json"
        ).read_text(encoding="utf-8")
    )
    rendered_prompt = str(repair_call.get("rendered_prompt", ""))
    assert "GENERATOR_INTENT_SHALLOW_EVAL_MARKER" in rendered_prompt
    assert "Intent-specific fatal findings" in rendered_prompt


def test_generator_second_structural_repair_pass_recovers_residual_failure(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-structural-repair-pass2" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    initial_payload = json.loads(
        _generator_payload(
            project_name=project_name,
            main_content=(
                "from __future__ import annotations\n\ndef main(:\n    return 0\n"
            ),
            pipeline_content=(
                "from __future__ import annotations\n\n"
                "def pipeline_graph() -> str:\n"
                "    return 'ok'\n"
            ),
        )
    )
    initial_payload["files"] = [
        item
        for item in initial_payload["files"]
        if str(item.get("path", "")).startswith(f"generator/src/{project_name}/")
    ]
    first_repair_payload = {
        "project_name": project_name,
        "files": [
            {
                "path": f"generator/src/{project_name}/main.py",
                "content": (
                    "from __future__ import annotations\n\ndef main(:\n    return 0\n"
                ),
            }
        ],
    }
    second_repair_payload = {
        "project_name": project_name,
        "files": [
            {
                "path": f"generator/src/{project_name}/main.py",
                "content": _contract_compliant_main_content(),
            }
        ],
    }
    role = GeneratorRole(
        llm_client=_SequentialGeneratorLLMClient(
            [
                json.dumps(initial_payload, ensure_ascii=True),
                json.dumps(first_repair_payload, ensure_ascii=True),
                json.dumps(second_repair_payload, ensure_ascii=True),
            ]
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    assert result.metadata["structural_repair_attempted"] is True
    assert result.metadata["structural_repair_succeeded"] is True
    assert result.metadata["structural_repair_attempt_count"] == 2
    assert result.metadata["structural_repair_max_attempts"] == 2
    assert result.metadata["llm_call_count"] == 3
    repair_summary = json.loads(
        (artifact_root / "generator" / "repair_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert repair_summary["attempt_count"] == 2
    assert repair_summary["max_attempts"] == 2
    assert repair_summary["succeeded"] is True


def test_generator_structural_repair_round_fixes_runtime_contract_failure(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-contract-repair" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    initial_payload = json.loads(
        _generator_payload(
            project_name=project_name,
            main_content=(
                "from __future__ import annotations\n\n"
                "import argparse\n\n"
                "def build_parser() -> argparse.ArgumentParser:\n"
                "    parser = argparse.ArgumentParser(description='demo')\n"
                "    parser.add_argument('--dry-run', action='store_true')\n"
                "    return parser\n\n"
                "def main(argv: list[str] | None = None) -> int:\n"
                "    args = build_parser().parse_args(argv)\n"
                "    if args.dry_run:\n"
                "        return 0\n"
                "    return 0\n\n"
                "if __name__ == '__main__':\n"
                "    raise SystemExit(main())\n"
            ),
            pipeline_content=_pipeline_ok_content(),
        )
    )
    initial_payload["files"] = [
        item
        for item in initial_payload["files"]
        if str(item.get("path", "")).startswith(f"generator/src/{project_name}/")
    ]
    repair_payload = {
        "project_name": project_name,
        "files": [
            {
                "path": f"generator/src/{project_name}/main.py",
                "content": _contract_compliant_main_content(),
            }
        ],
    }
    role = GeneratorRole(
        llm_client=_SequentialGeneratorLLMClient(
            [
                json.dumps(initial_payload, ensure_ascii=True),
                json.dumps(repair_payload, ensure_ascii=True),
            ]
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    assert result.metadata["structural_repair_attempted"] is True
    assert result.metadata["structural_repair_succeeded"] is True
    repair_call = json.loads(
        (
            artifact_root / "generator" / "llm_calls" / "attempt-00-call-02.json"
        ).read_text(encoding="utf-8")
    )
    rendered_prompt = str(repair_call.get("rendered_prompt", ""))
    assert "GENERATOR_RUNTIME_ENTRYPOINT_CONTRACT_FAILED" in rendered_prompt
    assert "unrecognized arguments: --config" in rendered_prompt
    assert "Prefer tolerant config access with defaults" in rendered_prompt


def test_generator_repair_prompt_describes_minimal_scaffold_when_compatibility_disabled(
    tmp_path: Path,
) -> None:
    artifact_root = (
        tmp_path / "runs" / "run-gen-contract-repair-compat-disabled" / "roles"
    )
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    initial_payload = json.loads(
        _generator_payload(
            project_name=project_name,
            main_content=(
                "from __future__ import annotations\n\n"
                "import argparse\n\n"
                "def build_parser() -> argparse.ArgumentParser:\n"
                "    parser = argparse.ArgumentParser(description='demo')\n"
                "    parser.add_argument('--dry-run', action='store_true')\n"
                "    return parser\n\n"
                "def main(argv: list[str] | None = None) -> int:\n"
                "    args = build_parser().parse_args(argv)\n"
                "    if args.dry_run:\n"
                "        return 0\n"
                "    return 0\n\n"
                "if __name__ == '__main__':\n"
                "    raise SystemExit(main())\n"
            ),
            pipeline_content=_pipeline_ok_content(),
        )
    )
    initial_payload["files"] = [
        item
        for item in initial_payload["files"]
        if str(item.get("path", "")).startswith(f"generator/src/{project_name}/")
    ]
    repair_payload = {
        "project_name": project_name,
        "files": [
            {
                "path": f"generator/src/{project_name}/main.py",
                "content": _contract_compliant_main_content(),
            }
        ],
    }
    role = GeneratorRole(
        llm_client=_SequentialGeneratorLLMClient(
            [
                json.dumps(initial_payload, ensure_ascii=True),
                json.dumps(repair_payload, ensure_ascii=True),
            ]
        )
    )

    result = _execute(
        role,
        artifact_root,
        _minimal_spec(),
        mechanism_switches={"compatibility_scaffold_enabled": False},
    )

    assert result.status == "success"
    repair_call = json.loads(
        (
            artifact_root / "generator" / "llm_calls" / "attempt-00-call-02.json"
        ).read_text(encoding="utf-8")
    )
    rendered_prompt = str(repair_call.get("rendered_prompt", ""))
    assert (
        "dataset_path, train_path, val_path, plus eval when spec-signaled"
        in rendered_prompt
    )
    assert "data_path, data, dataset, or datasets" in rendered_prompt


def test_generator_reads_architect_module_map_when_present(tmp_path: Path) -> None:
    role = GeneratorRole(llm_client=DeterministicMockLLMClient())
    artifact_root = tmp_path / "runs" / "run-gen-arch" / "roles"
    (artifact_root / "architect").mkdir(parents=True, exist_ok=True)
    (artifact_root / "architect" / "module_map.json").write_text(
        json.dumps(
            {
                "nodes": [
                    {"id": "entrypoint"},
                    {"id": "data"},
                    {"id": "model"},
                    {"id": "eval"},
                ],
                "edges": [{"from": "entrypoint", "to": "data"}],
                "omitted_required_modules": ["train"],
                "omitted_required_modules_justification": "inference-only flow",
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

    result = _execute(role, artifact_root, _minimal_spec())
    project_name = str(result.metadata["project_name"])

    assert result.status == "success"
    assert f"generator/src/{project_name}/train.py" not in set(result.artifacts)


def test_generator_prompt_uses_compiled_architect_contract(tmp_path: Path) -> None:
    role = GeneratorRole(llm_client=DeterministicMockLLMClient())
    artifact_root = tmp_path / "runs" / "run-gen-compiled-contract" / "roles"
    _seed_semantic_architect_outputs(artifact_root, task_id="task-gen-001")

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    transcript = json.loads(
        (
            artifact_root / "generator" / "llm_calls" / "attempt-00-call-01.json"
        ).read_text(encoding="utf-8")
    )
    rendered_prompt = str(transcript.get("rendered_prompt", ""))
    assert "Compiled architect->generator contract:" in rendered_prompt
    assert "'preprocess': 'pipeline'" in rendered_prompt
    assert "Architect contract source: architect_artifact" in rendered_prompt
    assert "spec-derived scaffold config with compatibility aliases" in rendered_prompt


def test_generator_prompt_describes_minimal_scaffold_when_compatibility_disabled(
    tmp_path: Path,
) -> None:
    role = GeneratorRole(llm_client=DeterministicMockLLMClient())
    artifact_root = (
        tmp_path / "runs" / "run-gen-compiled-contract-compat-disabled" / "roles"
    )
    _seed_semantic_architect_outputs(artifact_root, task_id="task-gen-001")

    result = _execute(
        role,
        artifact_root,
        _minimal_spec(),
        mechanism_switches={"compatibility_scaffold_enabled": False},
    )

    assert result.status == "success"
    transcript = json.loads(
        (
            artifact_root / "generator" / "llm_calls" / "attempt-00-call-01.json"
        ).read_text(encoding="utf-8")
    )
    rendered_prompt = str(transcript.get("rendered_prompt", ""))
    assert "minimal deterministic scaffold config" in rendered_prompt
    assert (
        "dataset_path, train_path, val_path, and eval when spec-signaled"
        in rendered_prompt
    )
    assert "data_path, data, dataset, or datasets" in rendered_prompt


def test_generator_prompt_omits_architect_guidance_when_disabled(
    tmp_path: Path,
) -> None:
    role = GeneratorRole(llm_client=DeterministicMockLLMClient())
    artifact_root = (
        tmp_path / "runs" / "run-gen-compiled-contract-guidance-disabled" / "roles"
    )
    _seed_semantic_architect_outputs(artifact_root, task_id="task-gen-001")

    result = _execute(
        role,
        artifact_root,
        _minimal_spec(),
        mechanism_switches={"architect_contract_guidance_enabled": False},
    )

    assert result.status == "success"
    transcript = json.loads(
        (
            artifact_root / "generator" / "llm_calls" / "attempt-00-call-01.json"
        ).read_text(encoding="utf-8")
    )
    rendered_prompt = str(transcript.get("rendered_prompt", ""))
    assert "architect" not in rendered_prompt.lower()
    assert "Compiled architect->generator contract:" not in rendered_prompt
    assert "'preprocess': 'pipeline'" not in rendered_prompt


def test_generator_no_architect_guidance_uses_spec_only_train_requirement(
    tmp_path: Path, monkeypatch
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-spec-only-train-ablation" / "roles"
    _seed_architect_outputs(artifact_root)
    role = GeneratorRole(llm_client=DeterministicMockLLMClient())
    normalized_spec = _minimal_spec_without_train_requirements()

    from spec2vision_agent_runtime.roles import generator as generator_module

    def _unexpected_contract_compile(*args, **kwargs):
        raise AssertionError(
            "architect contract compilation should not run when guidance is disabled"
        )

    monkeypatch.setattr(
        generator_module,
        "compile_architect_generator_contract",
        _unexpected_contract_compile,
    )

    result = _execute(
        role,
        artifact_root,
        normalized_spec,
        mechanism_switches={"architect_contract_guidance_enabled": False},
    )

    assert result.status == "success"
    project_name = str(result.metadata["project_name"])
    assert f"generator/src/{project_name}/train.py" not in set(result.artifacts)
    transcript = json.loads(
        (
            artifact_root / "generator" / "llm_calls" / "attempt-00-call-01.json"
        ).read_text(encoding="utf-8")
    )
    rendered_prompt = str(transcript.get("rendered_prompt", ""))
    assert "Include train module: False" in rendered_prompt
    assert "architect" not in rendered_prompt.lower()


def test_generator_repair_prompt_omits_architect_guidance_when_disabled(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-repair-guidance-disabled" / "roles"
    _seed_semantic_architect_outputs(artifact_root, task_id="task-gen-001")
    project_name = "task_gen_001"
    initial_payload = json.loads(
        _generator_payload(
            project_name=project_name,
            main_content=(
                "from __future__ import annotations\n\n"
                "import argparse\n\n"
                "def build_parser() -> argparse.ArgumentParser:\n"
                "    parser = argparse.ArgumentParser(description='demo')\n"
                "    parser.add_argument('--dry-run', action='store_true')\n"
                "    return parser\n\n"
                "def main(argv: list[str] | None = None) -> int:\n"
                "    args = build_parser().parse_args(argv)\n"
                "    if args.dry_run:\n"
                "        return 0\n"
                "    return 0\n\n"
                "if __name__ == '__main__':\n"
                "    raise SystemExit(main())\n"
            ),
            pipeline_content=_pipeline_ok_content(),
            include_train=False,
        )
    )
    initial_payload["files"] = [
        item
        for item in initial_payload["files"]
        if str(item.get("path", "")).startswith(f"generator/src/{project_name}/")
    ]
    repair_payload = {
        "project_name": project_name,
        "files": [
            {
                "path": f"generator/src/{project_name}/main.py",
                "content": _contract_compliant_main_content(),
            }
        ],
    }
    role = GeneratorRole(
        llm_client=_SequentialGeneratorLLMClient(
            [
                json.dumps(initial_payload, ensure_ascii=True),
                json.dumps(repair_payload, ensure_ascii=True),
            ]
        )
    )

    result = _execute(
        role,
        artifact_root,
        _minimal_spec_without_train_requirements(),
        mechanism_switches={"architect_contract_guidance_enabled": False},
    )

    assert result.status == "success"
    repair_call = json.loads(
        (
            artifact_root / "generator" / "llm_calls" / "attempt-00-call-02.json"
        ).read_text(encoding="utf-8")
    )
    rendered_prompt = str(repair_call.get("rendered_prompt", ""))
    assert "architect" not in rendered_prompt.lower()
    assert "Compiled architect->generator contract:" not in rendered_prompt
    assert "'preprocess': 'pipeline'" not in rendered_prompt


def test_generator_import_correction_rewrites_semantic_local_import(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-import-correction" / "roles"
    _seed_semantic_architect_outputs(artifact_root, task_id="task-gen-001")
    project_name = "task_gen_001"
    main_content = (
        "from __future__ import annotations\n\n"
        "import argparse\n"
        "from pathlib import Path\n\n"
        "import yaml\n\n"
        f"from {project_name}.preprocess import Preprocessor\n\n"
        "def build_parser() -> argparse.ArgumentParser:\n"
        "    parser = argparse.ArgumentParser(description='import correction test')\n"
        "    parser.add_argument('--config', default='configs/default.yaml')\n"
        "    parser.add_argument('--dry-run', action='store_true')\n"
        "    return parser\n\n"
        "def load_config(path: Path) -> dict[str, object]:\n"
        "    with path.open('r', encoding='utf-8') as stream:\n"
        "        return dict(yaml.safe_load(stream) or {})\n\n"
        "def main(argv: list[str] | None = None) -> int:\n"
        "    args = build_parser().parse_args(argv)\n"
        "    if args.dry_run:\n"
        "        _ = Preprocessor()\n"
        "        load_config(Path(args.config))\n"
        "        return 0\n"
        "    return 0\n\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"
    )
    pipeline_content = (
        "from __future__ import annotations\n\n"
        "class Preprocessor:\n"
        "    def __init__(self) -> None:\n"
        "        self.ready = True\n\n"
        "def pipeline_graph() -> str:\n"
        "    return 'ok'\n"
    )
    payload = _generator_payload(
        project_name=project_name,
        main_content=main_content,
        pipeline_content=pipeline_content,
        include_train=False,
    )
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": payload}
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    rewritten_main = (
        artifact_root / "generator" / "src" / project_name / "main.py"
    ).read_text(encoding="utf-8")
    assert f"from {project_name}.pipeline import Preprocessor" in rewritten_main
    corrections = json.loads(
        (artifact_root / "generator" / "import_path_corrections.json").read_text(
            encoding="utf-8"
        )
    )
    reports = corrections["reports"]
    assert reports
    first_report = reports[0]
    assert first_report["phase"] == "initial_generation"
    assert any(
        rewrite["from"] == f"{project_name}.preprocess"
        and rewrite["to"] == f"{project_name}.pipeline"
        for rewrite in first_report["rewrites_applied"]
    )


def test_generator_architect_import_correction_can_be_disabled_via_mechanism_switch(
    tmp_path: Path,
) -> None:
    artifact_root = (
        tmp_path / "runs" / "run-gen-import-correction-guidance-disabled" / "roles"
    )
    _seed_semantic_architect_outputs(artifact_root, task_id="task-gen-001")
    project_name = "task_gen_001"
    main_content = (
        "from __future__ import annotations\n\n"
        "import argparse\n"
        "from pathlib import Path\n\n"
        "import yaml\n\n"
        f"from {project_name}.preprocess import Preprocessor\n\n"
        "def build_parser() -> argparse.ArgumentParser:\n"
        "    parser = argparse.ArgumentParser(description='import correction test')\n"
        "    parser.add_argument('--config', default='configs/default.yaml')\n"
        "    parser.add_argument('--dry-run', action='store_true')\n"
        "    return parser\n\n"
        "def load_config(path: Path) -> dict[str, object]:\n"
        "    with path.open('r', encoding='utf-8') as stream:\n"
        "        return dict(yaml.safe_load(stream) or {})\n\n"
        "def main(argv: list[str] | None = None) -> int:\n"
        "    args = build_parser().parse_args(argv)\n"
        "    if args.dry_run:\n"
        "        _ = Preprocessor()\n"
        "        load_config(Path(args.config))\n"
        "        return 0\n"
        "    return 0\n\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"
    )
    pipeline_content = (
        "from __future__ import annotations\n\n"
        "class Preprocessor:\n"
        "    def __init__(self) -> None:\n"
        "        self.ready = True\n\n"
        "def pipeline_graph() -> str:\n"
        "    return 'ok'\n"
    )
    payload = _generator_payload(
        project_name=project_name,
        main_content=main_content,
        pipeline_content=pipeline_content,
        include_train=False,
    )
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": payload}
        )
    )

    with pytest.raises(IntegrationFailure):
        _execute(
            role,
            artifact_root,
            _minimal_spec_without_train_requirements(),
            mechanism_switches={"architect_contract_guidance_enabled": False},
        )

    corrections = json.loads(
        (artifact_root / "generator" / "import_path_corrections.json").read_text(
            encoding="utf-8"
        )
    )
    reports = corrections["reports"]
    assert reports
    first_report = reports[0]
    assert first_report["module_aliases"] == {}
    assert not any(
        rewrite["from"] == f"{project_name}.preprocess"
        and rewrite["to"] == f"{project_name}.pipeline"
        for rewrite in first_report["rewrites_applied"]
    )
    assert any(
        reference["module"] == f"{project_name}.preprocess"
        for reference in first_report["unresolved_import_references"]
    )


def test_generator_repair_path_normalization_maps_semantic_path(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-repair-path-normalization" / "roles"
    _seed_semantic_architect_outputs(artifact_root, task_id="task-gen-001")
    project_name = "task_gen_001"
    initial_payload = json.loads(
        _generator_payload(
            project_name=project_name,
            main_content=_contract_compliant_main_content(),
            pipeline_content=(
                "from __future__ import annotations\n\n"
                "def pipeline_graph(:\n"
                "    return 'broken'\n"
            ),
            include_train=False,
        )
    )
    initial_payload["files"] = [
        item
        for item in initial_payload["files"]
        if str(item.get("path", "")).startswith(f"generator/src/{project_name}/")
    ]
    repair_payload = {
        "project_name": project_name,
        "files": [
            {
                "path": f"generator/src/{project_name}/preprocess.py",
                "content": (
                    "from __future__ import annotations\n\n"
                    "def pipeline_graph() -> str:\n"
                    "    return 'ok'\n"
                ),
            }
        ],
    }
    role = GeneratorRole(
        llm_client=_SequentialGeneratorLLMClient(
            [
                json.dumps(initial_payload, ensure_ascii=True),
                json.dumps(repair_payload, ensure_ascii=True),
            ]
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    assert result.metadata["structural_repair_succeeded"] is True
    corrections = json.loads(
        (artifact_root / "generator" / "import_path_corrections.json").read_text(
            encoding="utf-8"
        )
    )
    path_reports = [
        report
        for report in corrections["reports"]
        if "path_normalization" in str(report.get("phase", ""))
    ]
    assert path_reports
    assert any(
        rewrite["from"] == f"generator/src/{project_name}/preprocess.py"
        and rewrite["to"] == f"generator/src/{project_name}/pipeline.py"
        for rewrite in path_reports[0]["path_rewrites_applied"]
    )


def test_generator_repair_path_normalization_rejects_unmappable_path(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-repair-unmappable-path" / "roles"
    _seed_semantic_architect_outputs(artifact_root, task_id="task-gen-001")
    project_name = "task_gen_001"
    initial_payload = json.loads(
        _generator_payload(
            project_name=project_name,
            main_content=_contract_compliant_main_content(),
            pipeline_content=(
                "from __future__ import annotations\n\n"
                "def pipeline_graph(:\n"
                "    return 'broken'\n"
            ),
            include_train=False,
        )
    )
    initial_payload["files"] = [
        item
        for item in initial_payload["files"]
        if str(item.get("path", "")).startswith(f"generator/src/{project_name}/")
    ]
    bad_repair_payload = {
        "project_name": project_name,
        "files": [
            {
                "path": f"generator/src/{project_name}/quantum_router.py",
                "content": "from __future__ import annotations\n",
            }
        ],
    }
    role = GeneratorRole(
        llm_client=_SequentialGeneratorLLMClient(
            [
                json.dumps(initial_payload, ensure_ascii=True),
                json.dumps(bad_repair_payload, ensure_ascii=True),
                json.dumps(bad_repair_payload, ensure_ascii=True),
            ]
        )
    )

    with pytest.raises(IntegrationFailure):
        _execute(role, artifact_root, _minimal_spec())
    repair_summary = json.loads(
        (artifact_root / "generator" / "repair_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert "unresolved unsupported paths" in str(repair_summary["repair_error"])
    corrections = json.loads(
        (artifact_root / "generator" / "import_path_corrections.json").read_text(
            encoding="utf-8"
        )
    )
    path_reports = [
        report
        for report in corrections["reports"]
        if "path_normalization" in str(report.get("phase", ""))
    ]
    assert path_reports
    assert (
        f"generator/src/{project_name}/quantum_router.py"
        in path_reports[0]["unresolved_paths"]
    )


def test_generator_integration_failure_returns_error_finding(
    tmp_path: Path, monkeypatch
) -> None:
    role = GeneratorRole(llm_client=DeterministicMockLLMClient())
    artifact_root = tmp_path / "runs" / "run-gen-fail" / "roles"
    _seed_architect_outputs(artifact_root)

    from spec2vision_agent_runtime.roles import generator as generator_module

    def _force_failure(*args, **kwargs):
        raise generator_module.IntegrationFailure("forced integration failure")

    monkeypatch.setattr(generator_module, "_integration_validate", _force_failure)

    with pytest.raises(generator_module.IntegrationFailure):
        _execute(role, artifact_root, _minimal_spec())


def test_generator_static_checks_fail_on_syntax_invalid_python(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-static-fail" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    payload = _generator_payload(
        project_name=project_name,
        main_content=(
            "from __future__ import annotations\n\ndef main(:\n    return 0\n"
        ),
        pipeline_content=(
            "from __future__ import annotations\n\n"
            "def pipeline_graph() -> str:\n"
            "    return 'ok'\n"
        ),
    )
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": payload}
        )
    )

    with pytest.raises(IntegrationFailure):
        _execute(role, artifact_root, _minimal_spec())

    static_checks_path = artifact_root / "generator" / "static_checks.json"
    static_findings_path = artifact_root / "generator" / "static_findings.json"
    assert static_checks_path.exists()
    assert static_findings_path.exists()
    static_findings = json.loads(static_findings_path.read_text(encoding="utf-8"))
    assert any(
        finding.get("code") == "GENERATOR_PYTHON_SYNTAX_INVALID"
        for finding in static_findings
    )


def test_generator_static_advisories_are_persisted_non_fatal(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-static-advisory" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    payload = _generator_payload(
        project_name=project_name,
        main_content=(
            "from __future__ import annotations\n\n"
            "def main(argv: list[str] | None = None) -> int:\n"
            "    return 0\n\n"
            "if __name__ == '__main__':\n"
            "    raise SystemExit(main())\n"
        ),
        pipeline_content=(
            "from __future__ import annotations\n\n"
            "def pipeline_graph() -> str:\n"
            "    return 'ok'\n"
        ),
    )
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": payload}
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())
    assert result.status == "success"
    assert "generator/static_checks.json" in set(result.artifacts)
    assert "generator/static_findings.json" in set(result.artifacts)

    static_findings = json.loads(
        (artifact_root / "generator" / "static_findings.json").read_text(
            encoding="utf-8"
        )
    )
    finding_codes = {str(item.get("code")) for item in static_findings}
    assert "GENERATOR_DRY_RUN_SIGNAL_WEAK" in finding_codes
    assert "GENERATOR_MODEL_FAMILY_DRIFT_HEURISTIC" not in finding_codes

    metadata_findings = result.metadata.get("findings")
    assert isinstance(metadata_findings, list)
    assert metadata_findings
    assert all(str(item.get("severity")) == "warning" for item in metadata_findings)


def test_generator_static_checks_require_point_cloud_signal_for_3d_tasks(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-pointcloud-intent" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    payload = _generator_payload(
        project_name=project_name,
        main_content=_contract_compliant_main_content(),
        pipeline_content=_pipeline_ok_content(),
    )
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": payload}
        )
    )
    spec = _minimal_spec()
    spec["task"]["type"] = "3d-detection"
    spec["data"] = {
        "modalities": ["point-cloud"],
        "datasets": [
            {
                "name": "demo",
                "split": "train",
                "path": "datasets/lidar/train",
                "annotation_type": "boxes3d",
            },
            {
                "name": "demo",
                "split": "val",
                "path": "datasets/lidar/val",
                "annotation_type": "boxes3d",
            },
        ],
    }
    spec["pipeline"] = {
        "stages": ["ingest", "preprocess", "detect_3d", "evaluate"],
    }
    spec["quality"] = {"metrics": ["ap_3d", "ap_bev", "latency_p95_ms"]}

    with pytest.raises(IntegrationFailure):
        _execute(role, artifact_root, spec)

    static_findings = json.loads(
        (artifact_root / "generator" / "static_findings.json").read_text(
            encoding="utf-8"
        )
    )
    finding_codes = {str(item.get("code")) for item in static_findings}
    assert "GENERATOR_INTENT_POINT_CLOUD_SIGNAL_MISSING" in finding_codes


def test_generator_accepts_triple_quoted_docstrings_in_json_file_content(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-triple-quote-docstring" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    payload = _generator_payload(
        project_name=project_name,
        main_content=(
            '"""Main module docstring."""\n'
            + _contract_compliant_main_content(description="triple quote ok")
        ),
        pipeline_content='"""Pipeline module docstring."""\n' + _pipeline_ok_content(),
    )
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": payload}
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    assert result.metadata["json_repair_attempted"] is False
    assert result.metadata["json_repair_succeeded"] is False
    assert result.metadata["llm_call_count"] == 1
    rendered_main = (
        artifact_root / "generator" / "src" / project_name / "main.py"
    ).read_text(encoding="utf-8")
    assert '"""Main module docstring."""' in rendered_main


def test_generator_strips_outer_json_markdown_fences(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-fenced-json" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    payload = _generator_payload(
        project_name=project_name,
        main_content=_contract_compliant_main_content(),
        pipeline_content=_pipeline_ok_content(),
    )
    fenced_payload = f"```json\n{payload}\n```"
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": fenced_payload}
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    assert result.metadata["initial_response_had_fences"] is True
    assert result.metadata["json_repair_attempted"] is False
    assert result.metadata["json_repair_succeeded"] is False
    assert result.metadata["initial_parse_error"] == ""
    assert result.metadata["llm_call_count"] == 1
    assert "generator/llm_calls/attempt-00-call-01.json" in set(result.artifacts)
    assert "generator/llm_calls/attempt-00-call-02.json" not in set(result.artifacts)


def test_generator_wrapper_noise_uses_tolerant_object_recovery(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-wrapper-noise" / "roles"
    _seed_architect_outputs(artifact_root)
    payload = _generator_payload(
        project_name="task_gen_001",
        main_content=_contract_compliant_main_content(),
        pipeline_content=_pipeline_ok_content(),
    )
    noisy_payload = f"Noise prefix\n{payload}\nNoise suffix"
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": noisy_payload}
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    assert result.metadata["json_repair_attempted"] is False
    assert result.metadata["json_repair_succeeded"] is False
    assert result.metadata["tolerant_json_object_recovery_used"] is True
    assert result.metadata["llm_call_count"] == 1


def test_generator_malformed_json_single_repair_retry_succeeds(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-json-repair-success" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    repaired_payload = _generator_payload(
        project_name=project_name,
        main_content=_contract_compliant_main_content(),
        pipeline_content=_pipeline_ok_content(),
    )
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            schema_invalid_first_by_role={"generator": 1},
            custom_text_by_role={"generator": repaired_payload},
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    assert result.metadata["json_repair_attempted"] is True
    assert result.metadata["json_repair_succeeded"] is True
    assert result.metadata["initial_parse_error"] != ""
    assert result.metadata["llm_call_count"] == 2
    assert "generator/llm_calls/attempt-00-call-01.json" in set(result.artifacts)
    assert "generator/llm_calls/attempt-00-call-02.json" in set(result.artifacts)
    assert "generator/llm_calls/attempt-00-call-03.json" not in set(result.artifacts)

    repair_call = json.loads(
        (
            artifact_root / "generator" / "llm_calls" / "attempt-00-call-02.json"
        ).read_text(encoding="utf-8")
    )
    rendered_prompt = str(repair_call.get("rendered_prompt", ""))
    assert "Malformed response:" in rendered_prompt
    assert "Parser error:" in rendered_prompt
    assert "Return VALID JSON only." in rendered_prompt


def test_generator_json_repair_failure_returns_failed_with_telemetry(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-json-repair-failure" / "roles"
    _seed_architect_outputs(artifact_root)
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            schema_invalid_first_by_role={"generator": 2}
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "failed"
    assert result.metadata["json_repair_attempted"] is True
    assert result.metadata["json_repair_succeeded"] is False
    assert result.metadata["initial_parse_error"] != ""
    assert result.metadata["llm_call_count"] == 2
    assert int(result.metadata["llm_prompt_tokens"]) > 0
    assert int(result.metadata["llm_completion_tokens"]) > 0
    assert int(result.metadata["llm_total_tokens"]) > 0
    assert float(result.metadata["llm_latency_ms"]) > 0.0
    assert "generator/llm_calls/attempt-00-call-01.json" in set(result.artifacts)
    assert "generator/llm_calls/attempt-00-call-02.json" in set(result.artifacts)
    assert "generator/static_checks.json" not in set(result.artifacts)


def test_generator_missing_required_paths_fails(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-missing-required-paths" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    payload = json.loads(
        _generator_payload(
            project_name=project_name,
            main_content=_contract_compliant_main_content(),
            pipeline_content=_pipeline_ok_content(),
        )
    )
    payload["files"] = [
        item
        for item in payload["files"]
        if item["path"] != f"generator/src/{project_name}/eval.py"
    ]
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": json.dumps(payload, ensure_ascii=True)}
        )
    )

    with pytest.raises(LLMMissingRequiredArtifacts):
        _execute(role, artifact_root, _minimal_spec())


def test_generator_unresolved_local_import_fails_early(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-local-import-fail" / "roles"
    _seed_architect_outputs(artifact_root)
    payload = _generator_payload(
        project_name="task_gen_001",
        main_content=_contract_compliant_main_content(),
        pipeline_content=(
            "from __future__ import annotations\n\n"
            "from .missing_local_module import does_not_exist\n\n"
            "def pipeline_graph() -> str:\n"
            "    return 'ok'\n"
        ),
    )
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": payload}
        )
    )

    with pytest.raises(IntegrationFailure):
        _execute(role, artifact_root, _minimal_spec())
    static_findings = json.loads(
        (artifact_root / "generator" / "static_findings.json").read_text(
            encoding="utf-8"
        )
    )
    finding_codes = {str(item.get("code")) for item in static_findings}
    assert "GENERATOR_LOCAL_IMPORT_UNRESOLVED" in finding_codes


def test_generator_bare_local_import_is_rewritten_to_package_import(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-bare-local-import" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    payload = _generator_payload(
        project_name=project_name,
        main_content=_contract_compliant_main_content(),
        pipeline_content=(
            "from __future__ import annotations\n\n"
            "from data import load_data\n\n"
            "def pipeline_graph() -> str:\n"
            "    payload = load_data()\n"
            "    return str(payload['status'])\n"
        ),
    )
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": payload}
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())
    assert result.status == "success"
    rewritten_pipeline = (
        artifact_root / "generator" / "src" / project_name / "pipeline.py"
    ).read_text(encoding="utf-8")
    assert f"from {project_name}.data import load_data" in rewritten_pipeline
    static_checks = json.loads(
        (artifact_root / "generator" / "static_checks.json").read_text(encoding="utf-8")
    )
    assert int(static_checks.get("bare_local_import_fatal_findings_count", 0)) == 0


def test_generator_undeclared_third_party_import_is_fatal(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-third-party-import" / "roles"
    _seed_architect_outputs(artifact_root)
    payload = _generator_payload(
        project_name="task_gen_001",
        main_content=_contract_compliant_main_content(),
        pipeline_content=(
            "from __future__ import annotations\n\n"
            "import numpy as np\n\n"
            "def pipeline_graph() -> str:\n"
            "    return str(np.zeros(1).shape)\n"
        ),
    )
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": payload}
        )
    )

    with pytest.raises(IntegrationFailure):
        _execute(role, artifact_root, _minimal_spec())
    static_findings = json.loads(
        (artifact_root / "generator" / "static_findings.json").read_text(
            encoding="utf-8"
        )
    )
    finding_codes = {str(item.get("code")) for item in static_findings}
    assert "GENERATOR_THIRD_PARTY_IMPORT_UNDECLARED" in finding_codes


def test_generator_local_symbol_check_is_advisory_not_fatal(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-local-symbol-advisory" / "roles"
    _seed_architect_outputs(artifact_root)
    payload = _generator_payload(
        project_name="task_gen_001",
        main_content=_contract_compliant_main_content(),
        pipeline_content=(
            "from __future__ import annotations\n\n"
            "from .eval import missing_symbol\n\n"
            "def pipeline_graph() -> str:\n"
            "    return 'ok'\n"
        ),
    )
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": payload}
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())
    assert result.status == "success"
    static_checks = json.loads(
        (artifact_root / "generator" / "static_checks.json").read_text(encoding="utf-8")
    )
    assert int(static_checks.get("fatal_findings_count", 0)) == 0
    static_findings = json.loads(
        (artifact_root / "generator" / "static_findings.json").read_text(
            encoding="utf-8"
        )
    )
    symbol_findings = [
        item
        for item in static_findings
        if str(item.get("code")) == "GENERATOR_LOCAL_SYMBOL_UNRESOLVED"
    ]
    assert symbol_findings
    assert all(str(item.get("severity")) == "warning" for item in symbol_findings)


def test_generator_package_qualified_local_import_succeeds(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-qualified-local-import" / "roles"
    _seed_architect_outputs(artifact_root)
    project_name = "task_gen_001"
    payload = _generator_payload(
        project_name=project_name,
        main_content=_contract_compliant_main_content(),
        pipeline_content=(
            "from __future__ import annotations\n\n"
            f"from {project_name}.data import load_data\n\n"
            "def pipeline_graph() -> str:\n"
            "    payload = load_data()\n"
            "    return str(payload['status'])\n"
        ),
    )
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": payload}
        )
    )

    result = _execute(role, artifact_root, _minimal_spec())

    assert result.status == "success"
    static_checks = json.loads(
        (artifact_root / "generator" / "static_checks.json").read_text(encoding="utf-8")
    )
    assert int(static_checks.get("bare_local_import_fatal_findings_count", 0)) == 0
    assert int(static_checks.get("third_party_import_fatal_findings_count", 0)) == 0


def test_generator_import_time_breakage_fails_early(tmp_path: Path) -> None:
    artifact_root = tmp_path / "runs" / "run-gen-import-breakage" / "roles"
    _seed_architect_outputs(artifact_root)
    payload = _generator_payload(
        project_name="task_gen_001",
        main_content=(
            "from __future__ import annotations\n\n"
            "raise RuntimeError('boom during import')\n\n"
            "def main(argv: list[str] | None = None) -> int:\n"
            "    return 0\n"
        ),
        pipeline_content=(
            "from __future__ import annotations\n\n"
            "def pipeline_graph() -> str:\n"
            "    return 'ok'\n"
        ),
    )
    role = GeneratorRole(
        llm_client=DeterministicMockLLMClient(
            custom_text_by_role={"generator": payload}
        )
    )

    with pytest.raises(IntegrationFailure):
        _execute(role, artifact_root, _minimal_spec())
    static_findings = json.loads(
        (artifact_root / "generator" / "static_findings.json").read_text(
            encoding="utf-8"
        )
    )
    finding_codes = {str(item.get("code")) for item in static_findings}
    assert "GENERATOR_ENTRYPOINT_IMPORT_FAILED" in finding_codes
