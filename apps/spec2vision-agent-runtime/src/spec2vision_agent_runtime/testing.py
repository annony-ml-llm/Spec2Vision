from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from spec2vision_agent_runtime.llm import LLMClientError, LLMResponse, LLMUsage


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


def _as_bool(value: str, *, default: bool = False) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    return default


def _extract_hint(pattern: str, text: str, *, default: str) -> str:
    match = re.search(pattern, text)
    if match is None:
        return default
    if match.lastindex is None or match.lastindex < 1:
        value = match.group(0).strip()
    else:
        value = match.group(1).strip()
    return value if value else default


def _as_messages(
    payload: list[dict[str, str] | tuple[str, str]],
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for item in payload:
        if isinstance(item, tuple):
            role, content = item
            messages.append(
                {
                    "role": str(role).strip().lower() or "user",
                    "content": str(content),
                }
            )
            continue
        if isinstance(item, dict):
            messages.append(
                {
                    "role": str(item.get("role", "user")).strip().lower() or "user",
                    "content": str(item.get("content", "")),
                }
            )
    return messages


def _joined_content(messages: list[dict[str, str]]) -> str:
    return "\n".join(item["content"] for item in messages if item["content"])


def _generator_files(project_name: str, include_train: bool) -> dict[str, str]:
    files = {
        "generator/README.md": (
            f"# Generated Project Skeleton\n\n- package: {project_name}\n"
        ),
        "generator/pyproject.toml": (
            "[project]\n"
            f'name = "{project_name}"\n'
            'version = "0.1.0"\n'
            'requires-python = ">=3.13"\n'
            'dependencies = ["pyyaml>=6.0"]\n'
            "\n"
            "[build-system]\n"
            'requires = ["setuptools>=69", "wheel"]\n'
            'build-backend = "setuptools.build_meta"\n'
        ),
        "generator/configs/default.yaml": (
            f"task_id: {project_name}\nruntime:\n  dry_run_only: true\n"
        ),
        "generator/.gitignore": "__pycache__/\n*.pyc\n.venv/\ndist/\nbuild/\n",
        f"generator/src/{project_name}/__init__.py": '__all__ = ["main"]\n',
        f"generator/src/{project_name}/pipeline.py": (
            "from __future__ import annotations\n\n"
            "def pipeline_graph() -> str:\n"
            "    return 'entrypoint->data, data->model, model->eval'\n"
        ),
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
        f"generator/src/{project_name}/main.py": (
            "from __future__ import annotations\n\n"
            "import argparse\n"
            "from pathlib import Path\n\n"
            "import yaml\n\n"
            "def build_parser() -> argparse.ArgumentParser:\n"
            "    parser = argparse.ArgumentParser(description='generated entrypoint')\n"
            "    parser.add_argument('--config', default='configs/default.yaml')\n"
            "    parser.add_argument('--dry-run', action='store_true')\n"
            "    return parser\n\n"
            "def load_config(path: Path) -> dict[str, object]:\n"
            "    with path.open('r', encoding='utf-8') as stream:\n"
            "        return dict(yaml.safe_load(stream) or {})\n\n"
            "def main(argv: list[str] | None = None) -> int:\n"
            "    parser = build_parser()\n"
            "    args = parser.parse_args(argv)\n"
            "    if args.dry_run:\n"
            "        load_config(Path(args.config))\n"
            "        return 0\n"
            "    return 0\n\n"
            "if __name__ == '__main__':\n"
            "    raise SystemExit(main())\n"
        ),
    }
    if include_train:
        files[f"generator/src/{project_name}/train.py"] = (
            "from __future__ import annotations\n\n"
            "def train() -> dict[str, object]:\n"
            "    return {'trained': False}\n"
        )
    return files


def _tester_files(project_name: str, include_train: bool) -> dict[str, str]:
    import_lines = [
        f"import {project_name}.main as main",
        f"import {project_name}.pipeline as pipeline",
        f"import {project_name}.data as data",
        f"import {project_name}.model as model",
        f"import {project_name}.eval as eval_mod",
    ]
    assertions = [
        "    assert hasattr(main, 'build_parser')",
        "    assert hasattr(pipeline, 'pipeline_graph')",
        "    assert hasattr(data, 'load_data')",
        "    assert hasattr(model, 'build_model')",
        "    assert hasattr(eval_mod, 'evaluate')",
    ]
    if include_train:
        import_lines.append(f"import {project_name}.train as train_mod")
        assertions.append("    assert hasattr(train_mod, 'train')")
    return {
        "tester/test_plan.md": (
            "# Test Plan\n\n- import validation\n- dry-run execution\n"
        ),
        "tester/tests/test_imports.py": (
            "from __future__ import annotations\n\n" + "\n".join(import_lines) + "\n\n"
            "def test_imports() -> None:\n" + "\n".join(assertions) + "\n"
        ),
        "tester/tests/test_pipeline_smoke.py": (
            "from __future__ import annotations\n\n"
            "from pathlib import Path\n\n"
            f"from {project_name}.main import main\n\n"
            "def test_pipeline_dry_run() -> None:\n"
            "    cfg = Path(__file__).resolve().parents[2] / 'generator' / 'configs' / 'default.yaml'\n"
            "    assert main(['--dry-run', '--config', str(cfg)]) == 0\n"
        ),
        "tester/pytest.ini": "[pytest]\ntestpaths = tester/tests\naddopts = -q\n",
        "tester/run_tests.sh": "#!/usr/bin/env sh\nset -eu\npython -m pytest tester/tests -q\n",
    }


# AI-ANCHOR: runtime-testing: deterministic mock llm client drives role tests and CI without external API dependencies.
class DeterministicMockLLMClient:
    def __init__(
        self,
        *,
        fail_first_by_role: dict[str, int] | None = None,
        schema_invalid_first_by_role: dict[str, int] | None = None,
        custom_text_by_role: dict[str, str] | None = None,
    ) -> None:
        self.fail_first_by_role = dict(fail_first_by_role or {})
        self.schema_invalid_first_by_role = dict(schema_invalid_first_by_role or {})
        self.custom_text_by_role = dict(custom_text_by_role or {})
        self.calls: list[dict[str, Any]] = []
        self._role_counts: dict[str, int] = defaultdict(int)

    @property
    def config_snapshot(self) -> dict[str, Any]:
        return {
            "provider": "mock",
            "model": "mock-qwen",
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
        metadata_payload = {} if metadata is None else dict(metadata)
        normalized_messages = _as_messages(messages)
        role = str(metadata_payload.get("role", "unknown")).strip().lower() or "unknown"
        call_index = self._role_counts[role]
        self._role_counts[role] = call_index + 1
        message_text = _joined_content(normalized_messages)

        fail_budget = int(self.fail_first_by_role.get(role, 0))
        if call_index < fail_budget:
            raise LLMClientError(f"mock llm transient failure for role={role}")

        schema_budget = int(self.schema_invalid_first_by_role.get(role, 0))
        if call_index < schema_budget:
            text = "not-json-response"
        elif role in self.custom_text_by_role:
            text = self.custom_text_by_role[role]
        else:
            text = self._default_text(role=role, message_text=message_text)

        prompt_tokens = max(1, (len(message_text) + 3) // 4)
        completion_tokens = max(1, (len(text) + 3) // 4)
        usage = LLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated=True,
        )
        call_record = {
            "provider": "mock",
            "model": "mock-qwen",
            "transport": "mock",
            "started_at": _utc_now_iso(),
            "ended_at": _utc_now_iso(),
            "latency_ms": 1.0,
            "messages": normalized_messages,
            "rendered_prompt": message_text,
            "decoding_params": {
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": 1024,
                "seed": 0,
            },
            "response_text": text,
            "usage": usage.to_dict(),
            "metadata": metadata_payload,
            "raw_response": {"mock": True},
            "error": None,
        }
        self.calls.append(call_record)
        return LLMResponse(
            text=text,
            usage=usage,
            latency_ms=1.0,
            provider="mock",
            model="mock-qwen",
            transport="mock",
            call_record=call_record,
        )

    def _default_text(self, *, role: str, message_text: str) -> str:
        if role == "architect":
            payload = {
                "architecture_plan_md": "# Architecture Plan\n\nMock architect output.\n",
                "module_map": {
                    "nodes": [
                        {
                            "id": "entrypoint",
                            "kind": "module",
                            "description": "entrypoint",
                        },
                        {"id": "data", "kind": "module", "description": "data"},
                        {"id": "model", "kind": "module", "description": "model"},
                        {"id": "eval", "kind": "module", "description": "eval"},
                        {"id": "train", "kind": "module", "description": "train"},
                    ],
                    "edges": [
                        {
                            "from": "entrypoint",
                            "to": "data",
                            "interface": "DatasetConfig",
                        },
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
                        "model": {
                            "inputs": ["feature_tensors"],
                            "outputs": ["model_state"],
                        },
                        "train": {"inputs": ["model_state"], "outputs": ["checkpoint"]},
                        "eval": {
                            "inputs": ["checkpoint"],
                            "outputs": ["metric_report"],
                        },
                    }
                },
            }
            return json.dumps(payload, ensure_ascii=True)
        if role == "generator":
            project_name = _extract_hint(
                r"Expected project_name:\s*([a-zA-Z0-9_]+)",
                message_text,
                default="generated_project",
            )
            include_train = _as_bool(
                _extract_hint(
                    r"Include train module:\s*(True|False)",
                    message_text,
                    default="True",
                ),
                default=True,
            )
            files = [
                {"path": path, "content": content}
                for path, content in sorted(
                    _generator_files(project_name, include_train).items()
                )
            ]
            return json.dumps(
                {"project_name": project_name, "files": files},
                ensure_ascii=True,
            )
        if role == "tester":
            project_name = _extract_hint(
                r"Generated project package name:\s*([a-zA-Z0-9_]+)",
                message_text,
                default="generated_project",
            )
            include_train = (
                "Include optional import/assertions for train module." in message_text
            )
            files = [
                {"path": path, "content": content}
                for path, content in sorted(
                    _tester_files(project_name, include_train).items()
                )
            ]
            return json.dumps(
                {"test_plan_md": "# Test Plan\n\nMock plan.\n", "files": files},
                ensure_ascii=True,
            )
        if role == "coding_agent_baseline":
            project_name = _extract_hint(
                r"Expected project_name:\s*([a-zA-Z0-9_]+)",
                message_text,
                default="generated_project",
            )
            files = [
                {"path": path, "content": content}
                for path, content in sorted(
                    _generator_files(project_name, include_train=False).items()
                )
                if path.startswith("generator/")
            ]
            return json.dumps(
                {"project_name": project_name, "files": files},
                ensure_ascii=True,
            )
        if role == "critic":
            mode = "success" if "analysis_mode: success" in message_text else "failure"
            return json.dumps(
                {
                    "analysis_md": "# Failure Analysis\n\nMock critic analysis.\n",
                    "remediation_plan": {
                        "mode": mode,
                        "actions": [
                            {
                                "action_id": "A-001" if mode == "failure" else "I-001",
                                "target_file": "generator/src/project/main.py",
                                "change_type": "logic_fix",
                                "rationale": "address observed failure",
                            }
                        ],
                    },
                    "evidence_index": {
                        "evidence": [
                            {"type": "artifact", "path": "tester/test_report.json"}
                        ],
                        "highlights": ["mock highlight"],
                    },
                },
                ensure_ascii=True,
            )
        if role == "verification_meta":
            return json.dumps(
                {
                    "rules_fired": [
                        {
                            "rule_id": "R-001",
                            "category": "VRF_EXAMPLE",
                            "severity": "warning",
                            "message": "mock rule explanation",
                            "evidence_refs": ["spec.pipeline"],
                            "source": "verification_meta",
                        }
                    ],
                    "explanations_md": (
                        "# Verification Meta Explanations\n\nMock advisory output.\n"
                    ),
                },
                ensure_ascii=True,
            )
        if role == "data_validator":
            return "# Data Validator LLM Summary\n\nMock summary.\n"
        return "Mock llm response."
