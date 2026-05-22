from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from spec2vision_agent_kit.handoff import HandoffPayload
from spec2vision_agent_runtime.llm import (
    LLMClient,
    LLMClientError,
    LLMResponse,
    aggregate_llm_retry_summary_from_responses,
)
from spec2vision_agent_runtime.runtime_entrypoint import (
    cleanup_runtime_byproducts,
    extract_traceback_excerpt,
    pythonpath_env,
    run_runtime_entrypoint_contract,
)
from spec2vision_agent_runtime.roles.base import (
    IntegrationFailure,
    LLMCallFailure,
    LLMHallucinatedPaths,
    LLMMissingRequiredArtifacts,
    LLMOutputSchemaInvalid,
    RoleResult,
    ToolFailure,
    bounded_log,
    exception_to_finding,
    llm_call_failure_from_client_error,
    parse_json_object,
    write_json_artifact,
    write_llm_transcript_artifact,
    write_text_artifact,
)
from spec2vision_cv_spec import (
    TASK_TYPE_NORMALIZATION_ORDER,
    normalize_task_type,
    task_type_alias_map_payload,
)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    return []


_INTENT_PLACEHOLDER_TOKENS = {
    "",
    "none",
    "null",
    "n/a",
    "na",
    "todo",
    "tbd",
    "placeholder",
    "dummy",
    "sample",
    "changeme",
}


_EVALUATION_PROFILE_STANDARD = "standard"
_EVALUATION_PROFILE_CRITIC_STRESS = "critic_stress"
_TASK_TYPE_ALIAS_MAP_LITERAL = json.dumps(
    task_type_alias_map_payload(),
    ensure_ascii=True,
    sort_keys=True,
)
_TASK_TYPE_NORMALIZATION_ORDER_LITERAL = json.dumps(
    list(TASK_TYPE_NORMALIZATION_ORDER),
    ensure_ascii=True,
)


def _normalize_evaluation_profile(value: Any) -> str:
    normalized = str(value or "").strip().lower().replace("-", "_")
    if normalized == _EVALUATION_PROFILE_CRITIC_STRESS:
        return _EVALUATION_PROFILE_CRITIC_STRESS
    return _EVALUATION_PROFILE_STANDARD


def _non_empty_text(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    normalized = value.strip()
    if not normalized:
        return False
    lowered = normalized.lower()
    if lowered in _INTENT_PLACEHOLDER_TOKENS:
        return False
    if lowered.startswith("todo"):
        return False
    return True


def _spec_dataset_signal_required(normalized_spec: Mapping[str, Any]) -> bool:
    data = _as_mapping(normalized_spec.get("data"))
    datasets = _as_list(data.get("datasets"))
    if datasets:
        return True
    dataset_mapping = _as_mapping(data.get("dataset"))
    if dataset_mapping:
        return True
    modalities = _as_list(data.get("modalities"))
    return bool(modalities)


def _spec_eval_expectations(normalized_spec: Mapping[str, Any]) -> tuple[bool, int]:
    quality = _as_mapping(normalized_spec.get("quality"))
    explicit_eval = _as_mapping(normalized_spec.get("eval"))
    pipeline = _as_mapping(normalized_spec.get("pipeline"))
    stages = [
        str(item).strip().lower()
        for item in _as_list(pipeline.get("stages"))
        if str(item).strip()
    ]
    metric_values = [
        str(item).strip()
        for item in (
            _as_list(explicit_eval.get("metrics")) or _as_list(quality.get("metrics"))
        )
        if _non_empty_text(str(item))
    ]
    require_eval_signal = (
        bool(explicit_eval) or "evaluate" in stages or bool(metric_values)
    )
    minimum_metric_count = 1 if metric_values else 0
    return require_eval_signal, minimum_metric_count


def _spec_expected_metric_values(normalized_spec: Mapping[str, Any]) -> list[str]:
    quality = _as_mapping(normalized_spec.get("quality"))
    explicit_eval = _as_mapping(normalized_spec.get("eval"))
    metric_values = [
        str(item).strip()
        for item in (
            _as_list(explicit_eval.get("metrics")) or _as_list(quality.get("metrics"))
        )
        if _non_empty_text(str(item))
    ]
    deduped: list[str] = []
    seen: set[str] = set()
    for item in metric_values:
        lowered = item.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        deduped.append(item)
    return deduped[:12]


def _spec_expected_modalities(normalized_spec: Mapping[str, Any]) -> list[str]:
    data = _as_mapping(normalized_spec.get("data"))
    modalities = [
        str(item).strip().lower()
        for item in _as_list(data.get("modalities"))
        if _non_empty_text(item)
    ]
    deduped: list[str] = []
    seen: set[str] = set()
    for item in modalities:
        if item in seen:
            continue
        seen.add(item)
        deduped.append(item)
    return deduped[:8]


def _intent_test_expectations(normalized_spec: Mapping[str, Any]) -> dict[str, Any]:
    require_eval_signal, minimum_metric_count = _spec_eval_expectations(normalized_spec)
    task = _as_mapping(normalized_spec.get("task"))
    return {
        "require_dataset_signal": _spec_dataset_signal_required(normalized_spec),
        "require_eval_signal": require_eval_signal,
        "minimum_metric_count": minimum_metric_count,
        "expected_task_id": str(task.get("id", "")).strip(),
        "expected_task_type": normalize_task_type(task.get("type")),
        "expected_metric_values": _spec_expected_metric_values(normalized_spec),
        "expected_modalities": _spec_expected_modalities(normalized_spec),
    }


def _project_name(
    task_id: str, normalized_spec: Mapping[str, Any], artifact_root: Path
) -> str:
    task = _as_mapping(normalized_spec.get("task"))
    explicit = task.get("id")
    if explicit is not None:
        source = str(explicit).strip().lower().replace("-", "_")
        if source:
            return source
    generated_src = artifact_root / "generator" / "src"
    if generated_src.exists():
        for child in sorted(generated_src.iterdir()):
            if child.is_dir() and (child / "__init__.py").exists():
                return child.name
    return task_id.strip().lower().replace("-", "_") or "generated_project"


def _required_test_files() -> set[str]:
    return {
        "tester/test_plan.md",
        "tester/tests/test_imports.py",
        "tester/tests/test_pipeline_smoke.py",
        "tester/pytest.ini",
        "tester/run_tests.sh",
    }


def _fallback_eligible_paths() -> set[str]:
    return {
        "tester/pytest.ini",
        "tester/run_tests.sh",
        "tester/tests/test_pipeline_smoke.py",
    }


def _build_messages(
    *,
    prompt: str,
    project_name: str,
    include_train: bool,
) -> list[dict[str, str]]:
    required_paths = sorted(_required_test_files())
    train_hint = (
        "Include optional import/assertions for train module."
        if include_train
        else "Do not require train module imports."
    )
    system = (
        "You are the Spec2Vision tester role.\n"
        "Return strict JSON only.\n"
        "Schema:\n"
        "{\n"
        '  "test_plan_md": "markdown plan",\n'
        '  "files": [{"path": "tester/tests/test_imports.py", "content": "..."}]\n'
        "}\n"
        "Rules:\n"
        "- Include all required file paths exactly once.\n"
        "- Paths must stay under tester/.\n"
        "- test_pipeline_smoke.py must run generated package with --dry-run and assert return code 0.\n"
        '- Every file "content" MUST be a valid JSON string.\n'
        "- Escape newlines using backslash-n sequences (\\n).\n"
        "- Do NOT use triple quotes (\"\"\" or ''').\n"
        "- Do NOT output raw multiline strings.\n"
        "- File contents must be single-line JSON strings with escaped characters.\n"
        "- Do not include markdown code fences."
    )
    user = (
        f"{prompt}\n\n"
        f"Generated project package name: {project_name}\n"
        f"{train_hint}\n"
        f"Required test paths: {required_paths}\n"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _build_json_repair_messages(
    *,
    malformed_response: str,
    parse_error: str,
) -> list[dict[str, str]]:
    system = (
        "You are repairing malformed JSON for the Spec2Vision tester role.\n"
        "Return VALID JSON only.\n"
        "No markdown.\n"
        "No explanation.\n"
        "Schema:\n"
        "{\n"
        '  "test_plan_md": "markdown plan",\n'
        '  "files": [{"path": "tester/tests/test_imports.py", "content": "..."}]\n'
        "}\n"
        "Rules:\n"
        '- Every file "content" MUST be a valid JSON string.\n'
        "- Escape newlines using backslash-n sequences (\\n).\n"
        "- Do NOT use triple quotes (\"\"\" or ''').\n"
        "- Do NOT output raw multiline strings.\n"
        "- File contents must be single-line JSON strings with escaped characters.\n"
        "- Do not include markdown code fences."
    )
    user = (
        "The previous tester output failed JSON parsing.\n"
        f"Parser error:\n{parse_error}\n\n"
        "Malformed response:\n"
        f"{malformed_response}\n"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _strip_outer_markdown_fence(payload_text: str) -> tuple[str, bool]:
    stripped = payload_text.strip()
    if not stripped.startswith("```"):
        return stripped, False
    lines = stripped.splitlines()
    if len(lines) < 2:
        return stripped, False
    opening = lines[0].strip().lower()
    closing = lines[-1].strip()
    if not opening.startswith("```"):
        return stripped, False
    if closing != "```":
        return stripped, False
    # AI-ANCHOR: runtime-tester-json-fence-strip: only remove a single outer markdown fence wrapper to preserve inner test content.
    inner = "\n".join(lines[1:-1])
    return inner, True


def _json_parse_error_text(exc: json.JSONDecodeError) -> str:
    return f"{exc.msg} (line {exc.lineno}, col {exc.colno})"


def _contains_disallowed_content_tokens(content: str) -> bool:
    stripped = content.strip()
    if len(stripped) < 6:
        return False
    if stripped.startswith('"""') and stripped.endswith('"""'):
        inner = stripped[3:-3]
        return '"""' not in inner
    if stripped.startswith("'''") and stripped.endswith("'''"):
        inner = stripped[3:-3]
        return "'''" not in inner
    return False


def _build_retry_prompt_suffix(
    *,
    generation_attempt: int,
    max_generation_attempts: int,
    latest_parse_error: str,
) -> str:
    if generation_attempt <= 0 or not latest_parse_error.strip():
        return ""
    # AI-ANCHOR: runtime-tester-bounded-retry-context: carry forward compact
    # schema failure evidence so bounded tester retries stay deterministic.
    return (
        "TesterRetryContext:\n"
        f"- generation_attempt: {generation_attempt + 1}/{max_generation_attempts}\n"
        f"- latest_schema_error: {bounded_log(latest_parse_error, max_chars=1200)}\n"
        "TesterRetryDirective:\n"
        "- Return strict JSON only and satisfy required tester file paths.\n"
        "- Ensure each file content is a direct Python source string, not a wrapper literal.\n"
    )


def _parse_payload(
    payload_text: str,
) -> tuple[str | None, dict[str, str], bool, bool]:
    json_text, had_fences = _strip_outer_markdown_fence(payload_text)
    tolerant_object_recovery_used = False
    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as exc:
        try:
            parsed = parse_json_object(json_text)
            tolerant_object_recovery_used = True
        except Exception as recovery_exc:  # noqa: BLE001
            raise LLMOutputSchemaInvalid(
                "tester llm output schema invalid: unable to parse JSON payload "
                f"({_json_parse_error_text(exc)})"
            ) from recovery_exc
    if not isinstance(parsed, dict):
        raise LLMOutputSchemaInvalid(
            "tester llm output schema invalid: expected JSON object payload"
        )
    raw_test_plan_md = parsed.get("test_plan_md")
    test_plan_md = (
        raw_test_plan_md.strip()
        if isinstance(raw_test_plan_md, str) and raw_test_plan_md.strip()
        else None
    )
    files_raw = _as_list(parsed.get("files"))
    if not files_raw:
        raise LLMOutputSchemaInvalid(
            "tester llm output schema invalid: files array is required"
        )
    file_map: dict[str, str] = {}
    for entry in files_raw:
        mapping = _as_mapping(entry)
        path = str(mapping.get("path", "")).strip().replace("\\", "/")
        raw_content = mapping.get("content")
        if not path:
            raise LLMOutputSchemaInvalid(
                "tester llm output schema invalid: each file entry requires path"
            )
        if not isinstance(raw_content, str):
            raise LLMOutputSchemaInvalid(
                f"tester llm output schema invalid: file content for '{path}' must be a JSON string"
            )
        content = raw_content
        # AI-ANCHOR: runtime-tester-content-encoding-guard: reject triple-quoted content wrappers so malformed JSON/file-string patterns are forced through single-retry repair.
        if _contains_disallowed_content_tokens(content):
            raise LLMOutputSchemaInvalid(
                f"tester llm output schema invalid: file content for '{path}' must not contain triple quotes"
            )
        if path in file_map:
            raise LLMOutputSchemaInvalid(
                f"tester llm output schema invalid: duplicate file path '{path}'"
            )
        file_map[path] = content
    if test_plan_md is not None:
        file_map["tester/test_plan.md"] = test_plan_md
    return test_plan_md, file_map, had_fences, tolerant_object_recovery_used


def _validate_paths(file_map: Mapping[str, str]) -> None:
    bad_paths = [
        path
        for path in file_map
        if not path.startswith("tester/") or ".." in Path(path).parts
    ]
    if bad_paths:
        raise LLMHallucinatedPaths(
            f"tester llm hallucinated paths outside allowed root: {sorted(bad_paths)}"
        )


def _fallback_content_for_path(*, path: str, project_name: str) -> str:
    if path == "tester/pytest.ini":
        return (
            "# Auto-generated fallback for missing tester boilerplate.\n"
            "[pytest]\n"
            "testpaths = tester/tests\n"
            "addopts = -q\n"
        )
    if path == "tester/run_tests.sh":
        return (
            "#!/usr/bin/env sh\n"
            "# Auto-generated fallback for missing tester boilerplate.\n"
            "set -eu\n"
            "python -m pytest tester/tests -q\n"
        )
    if path == "tester/tests/test_pipeline_smoke.py":
        return (
            "from __future__ import annotations\n\n"
            "import subprocess\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            "# Auto-generated fallback smoke test for missing LLM artifact.\n"
            "def test_pipeline_dry_run_entrypoint() -> None:\n"
            "    cfg = (\n"
            "        Path(__file__).resolve().parents[2]\n"
            "        / 'generator'\n"
            "        / 'configs'\n"
            "        / 'default.yaml'\n"
            "    )\n"
            "    completed = subprocess.run(\n"
            "        [\n"
            "            sys.executable,\n"
            "            '-m',\n"
            f"            '{project_name}.main',\n"
            "            '--dry-run',\n"
            "            '--config',\n"
            "            str(cfg),\n"
            "        ],\n"
            "        capture_output=True,\n"
            "        text=True,\n"
            "        check=False,\n"
            "    )\n"
            "    assert completed.returncode == 0, completed.stderr or completed.stdout\n"
        )
    raise ValueError(f"unsupported fallback path: {path}")


def _canonical_imports_test_content(*, project_name: str, include_train: bool) -> str:
    modules = [
        f"{project_name}.main",
        f"{project_name}.pipeline",
        f"{project_name}.data",
        f"{project_name}.model",
        f"{project_name}.eval",
    ]
    if include_train:
        modules.append(f"{project_name}.train")
    module_literal = ",\n        ".join(f"'{item}'" for item in modules)
    return (
        "from __future__ import annotations\n\n"
        "from importlib import import_module\n\n"
        "# Deterministic core import contract check.\n"
        "def test_required_modules_importable() -> None:\n"
        "    required_modules = [\n"
        f"        {module_literal}\n"
        "    ]\n"
        "    for module_name in required_modules:\n"
        "        module = import_module(module_name)\n"
        "        assert module is not None\n"
    )


def _canonical_pipeline_smoke_test_content(*, project_name: str) -> str:
    return (
        "from __future__ import annotations\n\n"
        "import subprocess\n"
        "import sys\n"
        "from pathlib import Path\n\n"
        "# Auto-generated fallback: deterministic core dry-run smoke check.\n"
        "def test_pipeline_dry_run_entrypoint() -> None:\n"
        "    cfg = (\n"
        "        Path(__file__).resolve().parents[2]\n"
        "        / 'generator'\n"
        "        / 'configs'\n"
        "        / 'default.yaml'\n"
        "    )\n"
        "    completed = subprocess.run(\n"
        "        [\n"
        "            sys.executable,\n"
        "            '-m',\n"
        f"            '{project_name}.main',\n"
        "            '--dry-run',\n"
        "            '--config',\n"
        "            str(cfg),\n"
        "        ],\n"
        "        capture_output=True,\n"
        "        text=True,\n"
        "        check=False,\n"
        "    )\n"
        "    assert completed.returncode == 0, completed.stderr or completed.stdout\n"
    )


def _canonical_intent_contract_test_content(
    *,
    expectations: Mapping[str, Any],
) -> str:
    require_dataset_signal = bool(expectations.get("require_dataset_signal"))
    require_eval_signal = bool(expectations.get("require_eval_signal"))
    minimum_metric_count = max(0, int(expectations.get("minimum_metric_count", 0) or 0))
    expected_task_type = str(expectations.get("expected_task_type", "")).strip().lower()
    expected_metric_values = [
        str(item).strip().lower()
        for item in _as_list(expectations.get("expected_metric_values"))
        if _non_empty_text(item)
    ][:12]
    expected_modalities = [
        str(item).strip().lower()
        for item in _as_list(expectations.get("expected_modalities"))
        if _non_empty_text(item)
    ][:8]
    return (
        "from __future__ import annotations\n\n"
        "import re\n"
        "from pathlib import Path\n\n"
        "import yaml\n\n"
        "_PLACEHOLDER_TOKENS = {\n"
        "    '', 'none', 'null', 'n/a', 'na', 'todo', 'tbd',\n"
        "    'placeholder', 'dummy', 'sample', 'changeme'\n"
        "}\n\n"
        "_DISALLOWED_SHALLOW_MARKERS = (\n"
        "    'mock metric',\n"
        "    'mock metrics',\n"
        "    'mock evaluation',\n"
        "    'mock evaluation metrics',\n"
        "    'mocking evaluation',\n"
        "    'mocking evaluation metrics',\n"
        "    'mocking metrics',\n"
        "    'simulated metric',\n"
        "    'placeholder metric',\n"
        "    'dummy metric',\n"
        "    'fake metric',\n"
        "    'hardcoded metric',\n"
        "    'mock data for dry run',\n"
        ")\n\n"
        "def _as_mapping(value: object) -> dict[str, object]:\n"
        "    return dict(value) if isinstance(value, dict) else {}\n\n"
        "def _as_list(value: object) -> list[object]:\n"
        "    return list(value) if isinstance(value, list) else []\n\n"
        "def _nonempty_text(value: object) -> bool:\n"
        "    if not isinstance(value, str):\n"
        "        return False\n"
        "    normalized = value.strip()\n"
        "    if not normalized:\n"
        "        return False\n"
        "    lowered = normalized.lower()\n"
        "    if lowered in _PLACEHOLDER_TOKENS or lowered.startswith('todo'):\n"
        "        return False\n"
        "    return True\n\n"
        "def _tokenize(text: str) -> list[str]:\n"
        "    return [token for token in re.split(r'[^a-z0-9]+', text.lower()) if token]\n\n"
        f"_TASK_TYPE_ALIAS_MAP = {_TASK_TYPE_ALIAS_MAP_LITERAL}\n"
        f"_TASK_TYPE_NORMALIZATION_ORDER = {_TASK_TYPE_NORMALIZATION_ORDER_LITERAL}\n\n"
        "def _normalize_task_type(value: object) -> str:\n"
        "    if not _nonempty_text(value):\n"
        "        return ''\n"
        "    lowered = str(value).strip().lower()\n"
        "    tokens = set(_tokenize(lowered))\n"
        "    alias_map = {label: set(values) for label, values in _TASK_TYPE_ALIAS_MAP.items()}\n"
        "    if lowered in alias_map:\n"
        "        return lowered\n"
        "    for label in _TASK_TYPE_NORMALIZATION_ORDER:\n"
        "        aliases = alias_map.get(label, set())\n"
        "        if label in tokens or aliases & tokens:\n"
        "            return label\n"
        "    return ''\n\n"
        "def _project_sources(root: Path) -> dict[str, str]:\n"
        "    src_root = root / 'generator' / 'src'\n"
        "    if not src_root.exists():\n"
        "        return {}\n"
        "    candidates = [\n"
        "        child for child in sorted(src_root.iterdir())\n"
        "        if child.is_dir() and (child / 'main.py').exists()\n"
        "    ]\n"
        "    assert candidates, 'generator/src must contain at least one package with main.py'\n"
        "    package_root = candidates[0]\n"
        "    payload: dict[str, str] = {}\n"
        "    for relative_name in ('main.py', 'pipeline.py', 'data.py', 'eval.py'):\n"
        "        file_path = package_root / relative_name\n"
        "        assert file_path.exists(), f'missing required source file: {relative_name}'\n"
        "        payload[relative_name] = file_path.read_text(encoding='utf-8').lower()\n"
        "    return payload\n\n"
        "def _dataset_signal_count(payload: dict[str, object]) -> int:\n"
        "    signals: set[str] = set()\n"
        "    for key in ('dataset_path', 'data_path', 'train_path', 'val_path'):\n"
        "        value = payload.get(key)\n"
        "        if _nonempty_text(value):\n"
        "            signals.add(str(value).strip())\n"
        "    dataset_block = _as_mapping(payload.get('dataset'))\n"
        "    for key in ('path', 'root', 'train_path', 'val_path'):\n"
        "        value = dataset_block.get(key)\n"
        "        if _nonempty_text(value):\n"
        "            signals.add(str(value).strip())\n"
        "    data_block = _as_mapping(payload.get('data'))\n"
        "    for key in ('path', 'dataset_path', 'train_path', 'val_path'):\n"
        "        value = data_block.get(key)\n"
        "        if _nonempty_text(value):\n"
        "            signals.add(str(value).strip())\n"
        "    for candidate in (_as_list(payload.get('datasets')), _as_list(data_block.get('datasets'))):\n"
        "        for entry in candidate:\n"
        "            entry_map = _as_mapping(entry)\n"
        "            for key in ('path', 'root', 'train_path', 'val_path'):\n"
        "                value = entry_map.get(key)\n"
        "                if _nonempty_text(value):\n"
        "                    signals.add(str(value).strip())\n"
        "    return len(signals)\n\n"
        "def _metric_values(payload: dict[str, object]) -> list[str]:\n"
        "    values: list[str] = []\n"
        "    seen: set[str] = set()\n"
        "    eval_block = _as_mapping(payload.get('eval'))\n"
        "    quality_block = _as_mapping(payload.get('quality'))\n"
        "    for candidate in (\n"
        "        _as_list(eval_block.get('metrics')),\n"
        "        _as_list(quality_block.get('metrics')),\n"
        "        _as_list(payload.get('metrics')),\n"
        "    ):\n"
        "        for value in candidate:\n"
        "            text = str(value).strip().lower()\n"
        "            if _nonempty_text(text) and text not in seen:\n"
        "                seen.add(text)\n"
        "                values.append(text)\n"
        "    return values\n\n"
        "def _metric_signal_count(payload: dict[str, object]) -> int:\n"
        "    return len(_metric_values(payload))\n\n"
        "def _effective_task_type(payload: dict[str, object]) -> str:\n"
        "    task = _as_mapping(payload.get('task'))\n"
        "    pipeline = _as_mapping(payload.get('pipeline'))\n"
        "    model = _as_mapping(payload.get('model'))\n"
        "    for candidate in (\n"
        "        payload.get('task_type'),\n"
        "        task.get('type'),\n"
        "        pipeline.get('task_type'),\n"
        "        model.get('type'),\n"
        "        pipeline.get('model_family'),\n"
        "    ):\n"
        "        normalized = _normalize_task_type(candidate)\n"
        "        if normalized:\n"
        "            return normalized\n"
        "    for metric_value in _metric_values(payload):\n"
        "        normalized = _normalize_task_type(metric_value)\n"
        "        if normalized:\n"
        "            return normalized\n"
        "    return ''\n\n"
        "def _contains_disallowed_marker(text: str) -> bool:\n"
        "    lowered = text.lower()\n"
        "    return any(marker in lowered for marker in _DISALLOWED_SHALLOW_MARKERS)\n\n"
        "# AI-ANCHOR: runtime-tester-intent-contract: deterministic contract checks\n"
        "# make smoke-only passes insufficient via deterministic task-family,\n"
        "# modality, and evaluation-signal coherence checks.\n"
        "def test_pipeline_intent_contract() -> None:\n"
        "    root = Path(__file__).resolve().parents[2]\n"
        "    cfg = root / 'generator' / 'configs' / 'default.yaml'\n"
        "    with cfg.open('r', encoding='utf-8') as stream:\n"
        "        payload = yaml.safe_load(stream) or {}\n"
        "    assert isinstance(payload, dict), 'default config must deserialize to a mapping'\n"
        "    assert _nonempty_text(payload.get('task_id')), 'task_id must be a non-placeholder string'\n"
        "    runtime = _as_mapping(payload.get('runtime'))\n"
        "    assert isinstance(runtime.get('dry_run_only'), bool), 'runtime.dry_run_only must be boolean'\n"
        "    sources = _project_sources(root)\n"
        "    source_corpus = '\\n'.join(sources.values()).lower()\n"
        "    assert not _contains_disallowed_marker(source_corpus), (\n"
        "        'source code should not include mock/simulated evaluation markers'\n"
        "    )\n"
        "    dataset_signal_count = _dataset_signal_count(payload)\n"
        "    metric_signal_count = _metric_signal_count(payload)\n"
        "    observed_task_type = _effective_task_type(payload)\n"
        f"    require_dataset_signal = {require_dataset_signal!r}\n"
        f"    require_eval_signal = {require_eval_signal!r}\n"
        f"    minimum_metric_count = {minimum_metric_count}\n"
        f"    expected_task_type = _normalize_task_type({expected_task_type!r})\n"
        f"    expected_metric_values = {expected_metric_values!r}\n"
        f"    expected_modalities = {expected_modalities!r}\n"
        "    if expected_task_type:\n"
        "        assert observed_task_type, (\n"
        "            'task_type/task.type (or equivalent task-family signal) must be present'\n"
        "        )\n"
        "        assert observed_task_type == expected_task_type, (\n"
        "            'task type should align with normalized spec task type'\n"
        "        )\n"
        "    if 'video' in expected_modalities:\n"
        "        video_tokens = ('video', 'frame', 'clip', 'sequence', 'temporal')\n"
        "        assert any(token in source_corpus for token in video_tokens), (\n"
        "            'video tasks must expose video/frame/clip processing intent in source paths'\n"
        "        )\n"
        "    if 'point-cloud' in expected_modalities:\n"
        "        point_cloud_tokens = ('point', 'pointcloud', 'point_cloud', 'lidar', 'bev', 'voxel', 'scan')\n"
        "        assert any(token in source_corpus for token in point_cloud_tokens), (\n"
        "            'point-cloud tasks must expose lidar/scan processing intent in source paths'\n"
        "        )\n"
        "    if require_dataset_signal:\n"
        "        assert dataset_signal_count > 0, 'config must declare non-placeholder data/dataset paths'\n"
        "        dataset_tokens = ('dataset', 'dataloader', 'load_data', 'train_path', 'val_path', 'data_path')\n"
        "        assert any(token in source_corpus for token in dataset_tokens), (\n"
        "            'dataset-oriented tasks must expose data-loading intent in source paths'\n"
        "        )\n"
        "    if require_eval_signal:\n"
        "        eval_block = _as_mapping(payload.get('eval'))\n"
        "        assert eval_block, 'config must define eval section when evaluation is required'\n"
        "        assert eval_block.get('enabled', True) is not False, 'eval.enabled cannot be false'\n"
        "        assert (\n"
        "            'def evaluate' in source_corpus\n"
        "            or 'evaluate(' in source_corpus\n"
        "        ), 'evaluation-oriented tasks must expose an evaluation execution path'\n"
        "    if minimum_metric_count > 0:\n"
        "        assert metric_signal_count >= minimum_metric_count, (\n"
        "            f'config must declare at least {minimum_metric_count} non-placeholder metric(s)'\n"
        "        )\n"
        "    if expected_metric_values:\n"
        "        config_metrics = _metric_values(payload)\n"
        "        assert any(metric in config_metrics for metric in expected_metric_values), (\n"
        "            'expected metric names from spec must appear in config metrics'\n"
        "        )\n"
        "        metric_tokens = sorted(\n"
        "            {\n"
        "                token\n"
        "                for metric in expected_metric_values\n"
        "                for token in _tokenize(metric)\n"
        "                if len(token) > 2\n"
        "                and token not in {'metric', 'metrics', 'score', 'value', 'latency', 'ms', 'p95', 'p90'}\n"
        "            }\n"
        "        )\n"
        "        if metric_tokens:\n"
        "            assert any(token in source_corpus for token in metric_tokens), (\n"
        "                'evaluation code should reference at least one expected metric token'\n"
        "            )\n"
    )


def _canonical_stress_contract_test_content(
    *,
    expectations: Mapping[str, Any],
) -> str:
    expected_task_id = str(expectations.get("expected_task_id", "")).strip()
    expected_task_type = str(expectations.get("expected_task_type", "")).strip().lower()
    expected_metric_values = [
        str(item).strip().lower()
        for item in _as_list(expectations.get("expected_metric_values"))
        if _non_empty_text(item)
    ][:12]
    return (
        "from __future__ import annotations\n\n"
        "import re\n"
        "from pathlib import Path\n\n"
        "import yaml\n\n"
        "_PLACEHOLDER_TOKENS = {\n"
        "    '', 'none', 'null', 'n/a', 'na', 'todo', 'tbd',\n"
        "    'placeholder', 'dummy', 'sample', 'changeme'\n"
        "}\n\n"
        "def _as_mapping(value: object) -> dict[str, object]:\n"
        "    return dict(value) if isinstance(value, dict) else {}\n\n"
        "def _as_list(value: object) -> list[object]:\n"
        "    return list(value) if isinstance(value, list) else []\n\n"
        "def _nonempty_text(value: object) -> bool:\n"
        "    if not isinstance(value, str):\n"
        "        return False\n"
        "    normalized = value.strip()\n"
        "    if not normalized:\n"
        "        return False\n"
        "    lowered = normalized.lower()\n"
        "    if lowered in _PLACEHOLDER_TOKENS or lowered.startswith('todo'):\n"
        "        return False\n"
        "    return True\n\n"
        "def _tokenize(text: str) -> list[str]:\n"
        "    return [token for token in re.split(r'[^a-z0-9]+', text.lower()) if token]\n\n"
        f"_TASK_TYPE_ALIAS_MAP = {_TASK_TYPE_ALIAS_MAP_LITERAL}\n"
        f"_TASK_TYPE_NORMALIZATION_ORDER = {_TASK_TYPE_NORMALIZATION_ORDER_LITERAL}\n\n"
        "def _canonical_task_id(value: object) -> str:\n"
        "    if not _nonempty_text(value):\n"
        "        return ''\n"
        "    normalized = re.sub(r'[\\s_-]+', '-', str(value).strip().lower())\n"
        "    normalized = re.sub(r'-+', '-', normalized).strip('-')\n"
        "    return normalized\n\n"
        "def _normalize_task_type(value: object) -> str:\n"
        "    if not _nonempty_text(value):\n"
        "        return ''\n"
        "    lowered = str(value).strip().lower()\n"
        "    tokens = set(_tokenize(lowered))\n"
        "    alias_map = {label: set(values) for label, values in _TASK_TYPE_ALIAS_MAP.items()}\n"
        "    if lowered in alias_map:\n"
        "        return lowered\n"
        "    for label in _TASK_TYPE_NORMALIZATION_ORDER:\n"
        "        aliases = alias_map.get(label, set())\n"
        "        if label in tokens or aliases & tokens:\n"
        "            return label\n"
        "    return ''\n\n"
        "def _read_cfg() -> dict[str, object]:\n"
        "    cfg_path = Path(__file__).resolve().parents[2] / 'generator' / 'configs' / 'default.yaml'\n"
        "    payload = yaml.safe_load(cfg_path.read_text(encoding='utf-8')) or {}\n"
        "    return dict(payload) if isinstance(payload, dict) else {}\n\n"
        "def _find_task_type(payload: dict[str, object]) -> str:\n"
        "    candidates: list[object] = []\n"
        "    top_value = payload.get('task_type')\n"
        "    if _nonempty_text(top_value):\n"
        "        candidates.append(top_value)\n"
        "    task = _as_mapping(payload.get('task'))\n"
        "    nested_value = task.get('type')\n"
        "    if _nonempty_text(nested_value):\n"
        "        candidates.append(nested_value)\n"
        "    pipeline = _as_mapping(payload.get('pipeline'))\n"
        "    model = _as_mapping(payload.get('model'))\n"
        "    for value in (pipeline.get('task_type'), model.get('type'), pipeline.get('model_family')):\n"
        "        if _nonempty_text(value):\n"
        "            candidates.append(value)\n"
        "    eval_block = _as_mapping(payload.get('eval'))\n"
        "    quality_block = _as_mapping(payload.get('quality'))\n"
        "    for metric_source in (_as_list(eval_block.get('metrics')), _as_list(quality_block.get('metrics'))):\n"
        "        for metric_value in metric_source:\n"
        "            if _nonempty_text(metric_value):\n"
        "                candidates.append(metric_value)\n"
        "    for candidate in candidates:\n"
        "        normalized = _normalize_task_type(candidate)\n"
        "        if normalized:\n"
        "            return normalized\n"
        "    return ''\n\n"
        "def _metric_tokens(payload: dict[str, object]) -> set[str]:\n"
        "    tokens: set[str] = set()\n"
        "    eval_block = _as_mapping(payload.get('eval'))\n"
        "    metric_sources = [\n"
        "        payload.get('metrics'),\n"
        "        eval_block.get('metrics'),\n"
        "        _as_mapping(payload.get('quality')).get('metrics'),\n"
        "    ]\n"
        "    for source in metric_sources:\n"
        "        for item in _as_list(source):\n"
        "            if _nonempty_text(item):\n"
        "                tokens.add(str(item).strip().lower())\n"
        "    return tokens\n\n"
        "# AI-ANCHOR: runtime-tester-stress-contract: deterministic stress-only\n"
        "# contract checks enforce task/config coherence without prescribing\n"
        "# a specific model implementation.\n"
        "def test_pipeline_stress_contract() -> None:\n"
        "    payload = _read_cfg()\n"
        "    task_id = payload.get('task_id')\n"
        "    assert _nonempty_text(task_id), 'top-level task_id must be non-placeholder'\n"
        f"    expected_task_id = {expected_task_id!r}\n"
        "    if expected_task_id:\n"
        "        # AI-ANCHOR: runtime-tester-stress-task-id-canonicalization: treat\n"
        "        # separator-only variants (paper-008 vs paper_008) as equivalent while\n"
        "        # preserving hard failure for genuinely different task identities.\n"
        "        assert _canonical_task_id(task_id) == _canonical_task_id(expected_task_id), 'task_id must match declared task context'\n"
        "    nested_task = _as_mapping(payload.get('task'))\n"
        "    nested_task_id = nested_task.get('id')\n"
        "    if _nonempty_text(nested_task_id):\n"
        "        assert _canonical_task_id(nested_task_id) == _canonical_task_id(task_id), 'task.id must match top-level task_id'\n"
        "    observed_task_type = _find_task_type(payload)\n"
        f"    expected_task_type = _normalize_task_type({expected_task_type!r})\n"
        "    if expected_task_type:\n"
        "        # AI-ANCHOR: runtime-tester-stress-task-type-derivation: accept\n"
        "        # equivalent task-family placement (task_type/task.type/model-family)\n"
        "        # but keep strict failure when no meaningful task-family signal exists.\n"
        "        assert observed_task_type, 'task_type/task.type (or equivalent task-family signal) must be present for stress profile runs'\n"
        "        assert observed_task_type == expected_task_type, 'task type should align with normalized spec task type'\n"
        "    main_path = Path(__file__).resolve().parents[2] / 'generator' / 'src'\n"
        "    main_source = '\\n'.join(path.read_text(encoding='utf-8') for path in main_path.rglob('main.py'))\n"
        "    lowered_main = main_source.lower()\n"
        "    assert '--dry-run' in lowered_main or 'dry_run' in lowered_main, 'main.py should expose dry-run path'\n"
        "    assert '--config' in lowered_main or 'config' in lowered_main, 'main.py should expose config path'\n"
        "    metric_tokens = _metric_tokens(payload)\n"
        f"    expected_metric_values = {expected_metric_values!r}\n"
        "    if expected_metric_values:\n"
        "        assert any(token in metric_tokens for token in expected_metric_values), (\n"
        "            'expected metric tokens from spec must appear in config metrics'\n"
        "        )\n"
    )


def _canonical_pytest_ini_content() -> str:
    return "[pytest]\ntestpaths = tester/tests\naddopts = -q\n"


def _canonical_run_tests_sh_content() -> str:
    return "#!/usr/bin/env sh\nset -eu\npython -m pytest tester/tests -q\n"


def _apply_canonical_core_test_overrides(
    *,
    file_map: dict[str, str],
    project_name: str,
    include_train: bool,
    normalized_spec: Mapping[str, Any],
    evaluation_profile: str = _EVALUATION_PROFILE_STANDARD,
) -> list[str]:
    # AI-ANCHOR: runtime-tester-canonical-core-tests: stabilize required
    # smoke/import/harness files to deterministic semantics while preserving
    # optional LLM-authored files as secondary checks.
    overrides = {
        "tester/tests/test_imports.py": _canonical_imports_test_content(
            project_name=project_name,
            include_train=include_train,
        ),
        "tester/tests/test_pipeline_smoke.py": _canonical_pipeline_smoke_test_content(
            project_name=project_name
        ),
        "tester/tests/test_intent_contract.py": _canonical_intent_contract_test_content(
            expectations=_intent_test_expectations(normalized_spec),
        ),
        "tester/pytest.ini": _canonical_pytest_ini_content(),
        "tester/run_tests.sh": _canonical_run_tests_sh_content(),
    }
    normalized_profile = _normalize_evaluation_profile(evaluation_profile)
    canonical_insert_paths = {"tester/tests/test_intent_contract.py"}
    if normalized_profile == _EVALUATION_PROFILE_CRITIC_STRESS:
        overrides["tester/tests/test_pipeline_stress_contract.py"] = (
            _canonical_stress_contract_test_content(
                expectations=_intent_test_expectations(normalized_spec),
            )
        )
        canonical_insert_paths.add("tester/tests/test_pipeline_stress_contract.py")
    applied: list[str] = []
    for path, canonical_content in overrides.items():
        current = file_map.get(path)
        # AI-ANCHOR: runtime-tester-canonical-insertions: keep deterministic
        # intent/stress contract tests present even when LLM payload omits them.
        if current is None and path not in canonical_insert_paths:
            continue
        if current != canonical_content:
            file_map[path] = canonical_content
            applied.append(path)
    return sorted(applied)


def _apply_missing_artifact_fallbacks(
    *,
    file_map: dict[str, str],
    project_name: str,
) -> tuple[list[str], list[str]]:
    missing_paths = sorted(_required_test_files() - set(file_map.keys()))
    if not missing_paths:
        return [], []
    fallback_only = _fallback_eligible_paths()
    non_fallback_missing = sorted(
        path for path in missing_paths if path not in fallback_only
    )
    if non_fallback_missing:
        raise LLMMissingRequiredArtifacts(
            f"tester llm output missing required artifacts: {missing_paths}"
        )
    # AI-ANCHOR: runtime-tester-fallback: synthesize deterministic tester boilerplate only for explicitly allowed missing paths.
    fallback_files_used: list[str] = []
    for path in missing_paths:
        file_map[path] = _fallback_content_for_path(
            path=path, project_name=project_name
        )
        fallback_files_used.append(path)
    return missing_paths, fallback_files_used


def _run_core_runtime_checks(
    *,
    artifact_root: Path,
    project_src: Path,
    project_name: str,
) -> dict[str, Any]:
    return run_runtime_entrypoint_contract(
        artifact_root=artifact_root,
        project_src=project_src,
        project_name=project_name,
    )


def _run_pytest(artifact_root: Path, project_src: Path) -> dict[str, Any]:
    if importlib.util.find_spec("pytest") is None:
        raise ToolFailure("dependency missing: pytest is not installed")

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "tester/tests",
        "-q",
        "-p",
        "no:cacheprovider",
    ]

    try:
        completed = subprocess.run(
            cmd,
            cwd=artifact_root,
            env=pythonpath_env(project_src),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolFailure(f"subprocess timeout while executing pytest: {exc}") from exc
    finally:
        cleanup_runtime_byproducts(artifact_root)
    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    payload = {
        "status": "passed" if completed.returncode == 0 else "failed",
        "exit_code": completed.returncode,
        "command": cmd,
        "stdout_excerpt": bounded_log(stdout, max_chars=4000),
        "stderr_excerpt": bounded_log(stderr, max_chars=4000),
        "traceback_excerpt": extract_traceback_excerpt(stdout, stderr),
    }
    if completed.returncode != 0 and "No module named pytest" in f"{stdout}\n{stderr}":
        raise ToolFailure("dependency missing: pytest module import failed")
    return payload


# AI-ANCHOR: runtime-role: tester generates tests with llm and executes them non-blockingly for downstream critic analysis.
class TesterRole:
    def __init__(self, *, llm_client: LLMClient | None = None) -> None:
        self._llm: LLMClient = llm_client or LLMClient()

    def _call_llm(
        self,
        *,
        run_id: str,
        task_id: str,
        prompt: str,
        attempt_index: int,
        project_name: str,
        include_train: bool,
        artifact_root: Path,
        call_index: int = 1,
        messages_override: list[dict[str, str]] | None = None,
    ) -> tuple[LLMResponse, str]:
        try:
            response = self._llm.complete(
                messages=(
                    messages_override
                    if messages_override is not None
                    else _build_messages(
                        prompt=prompt,
                        project_name=project_name,
                        include_train=include_train,
                    )
                ),
                metadata={
                    "role": "tester",
                    "run_id": run_id,
                    "task_id": task_id,
                    "attempt_index": attempt_index,
                    "call_index": call_index,
                    "response_format": {"type": "json_object"},
                },
            )
        except LLMClientError as exc:
            raise llm_call_failure_from_client_error(
                role="tester",
                artifact_root=artifact_root,
                attempt_index=attempt_index,
                call_index=call_index,
                exc=exc,
            ) from exc
        transcript_path = write_llm_transcript_artifact(
            artifact_root,
            role="tester",
            attempt_index=attempt_index,
            call_index=call_index,
            call_record=response.call_record,
        )
        return response, transcript_path

    def execute(
        self,
        *,
        run_id: str,
        task_id: str,
        normalized_spec: Mapping[str, Any],
        artifact_root: Path,
        context: str,
        attempt_index: int,
        max_retries: int,
        spec_version: str,
        prompt: str,
        context_keys: tuple[str, ...],
        round_index: int,
        incoming_handoff: HandoffPayload | None,
        evaluation_profile: str = _EVALUATION_PROFILE_STANDARD,
    ) -> RoleResult:
        del (
            context,
            spec_version,
            context_keys,
            round_index,
            incoming_handoff,
        )
        normalized_profile = _normalize_evaluation_profile(evaluation_profile)
        max_generation_attempts = max(1, int(max_retries) + 1)
        project_name = _project_name(task_id, normalized_spec, artifact_root)
        include_train = (
            artifact_root / "generator" / "src" / project_name / "train.py"
        ).exists()
        llm_calls: list[LLMResponse] = []
        llm_transcripts: list[str] = []
        call_index = 1
        initial_response_had_fences = False
        first_response_recorded = False
        initial_parse_error = ""
        json_repair_attempted = False
        json_repair_succeeded = False
        tolerant_json_object_recovery_used = False
        generation_attempts_used = 0
        latest_parse_error = ""
        file_map: dict[str, str] = {}
        terminal_failure_exc: Exception | None = None

        def _invoke_tester_llm(
            *,
            prompt_text: str,
            messages_override: list[dict[str, str]] | None = None,
        ) -> LLMResponse:
            nonlocal call_index
            nonlocal initial_response_had_fences
            nonlocal first_response_recorded
            response, transcript = self._call_llm(
                run_id=run_id,
                task_id=task_id,
                prompt=prompt_text,
                attempt_index=attempt_index,
                project_name=project_name,
                include_train=include_train,
                artifact_root=artifact_root,
                call_index=call_index,
                messages_override=messages_override,
            )
            llm_calls.append(response)
            llm_transcripts.append(transcript)
            if not first_response_recorded:
                initial_response_had_fences = _strip_outer_markdown_fence(
                    response.text
                )[1]
                first_response_recorded = True
            call_index += 1
            return response

        for generation_attempt in range(max_generation_attempts):
            generation_attempts_used = generation_attempt + 1
            retry_suffix = _build_retry_prompt_suffix(
                generation_attempt=generation_attempt,
                max_generation_attempts=max_generation_attempts,
                latest_parse_error=latest_parse_error,
            )
            attempt_prompt = (
                prompt if not retry_suffix else f"{prompt}\n\n{retry_suffix}"
            )
            try:
                llm_response = _invoke_tester_llm(prompt_text=attempt_prompt)
            except LLMCallFailure as call_exc:
                terminal_failure_exc = call_exc
                latest_parse_error = str(call_exc)
                continue

            try:
                _, file_map, _, parse_recovery_used = _parse_payload(llm_response.text)
                tolerant_json_object_recovery_used = (
                    tolerant_json_object_recovery_used or parse_recovery_used
                )
                terminal_failure_exc = None
                break
            except LLMOutputSchemaInvalid as parse_exc:
                terminal_failure_exc = parse_exc
                latest_parse_error = str(parse_exc)
                if not initial_parse_error:
                    initial_parse_error = latest_parse_error
                json_repair_attempted = True
                repair_messages = _build_json_repair_messages(
                    malformed_response=llm_response.text,
                    parse_error=latest_parse_error,
                )
                try:
                    repair_response = _invoke_tester_llm(
                        prompt_text=attempt_prompt,
                        messages_override=repair_messages,
                    )
                except LLMCallFailure as repair_call_exc:
                    terminal_failure_exc = repair_call_exc
                    latest_parse_error = str(repair_call_exc)
                    continue
                try:
                    _, file_map, _, parse_recovery_used = _parse_payload(
                        repair_response.text
                    )
                    tolerant_json_object_recovery_used = (
                        tolerant_json_object_recovery_used or parse_recovery_used
                    )
                    json_repair_succeeded = True
                    terminal_failure_exc = None
                    break
                except LLMOutputSchemaInvalid as repair_parse_exc:
                    terminal_failure_exc = repair_parse_exc
                    latest_parse_error = str(repair_parse_exc)
                    continue

        if terminal_failure_exc is not None:
            usage = self._aggregate_llm_usage(llm_calls)
            finding = exception_to_finding(
                terminal_failure_exc,
                run_id=run_id,
                evidence_refs=["roles/tester/llm_calls"],
                source="tester",
            )
            retry_exhausted = generation_attempts_used >= max_generation_attempts
            summary = (
                f"Tester output JSON remained invalid for {task_id} after {generation_attempts_used} generation attempts."
                if isinstance(terminal_failure_exc, LLMOutputSchemaInvalid)
                else f"Tester generation failed for {task_id} after {generation_attempts_used} generation attempts."
            )
            return RoleResult(
                role="tester",
                summary=summary,
                status="failed",
                attempt_index=attempt_index,
                attempt_count=attempt_index + 1,
                started_at=None,
                ended_at=None,
                duration_ms=0.0,
                log=bounded_log(str(terminal_failure_exc), max_chars=2000),
                handoff_to=None,
                artifacts=tuple(llm_transcripts),
                contract_outputs=("test_plan", "test_cases"),
                notes=(
                    "tester JSON parse failed after bounded retries",
                    "tester llm retries are bounded and traceable",
                ),
                metadata={
                    "project_name": project_name,
                    "stdout_excerpt": "",
                    "stderr_excerpt": bounded_log(
                        str(terminal_failure_exc), max_chars=2000
                    ),
                    "findings": [finding],
                    "llm_missing_paths": [],
                    "fallback_files_used": [],
                    "canonical_core_test_overrides": [],
                    "evaluation_profile": normalized_profile,
                    "json_repair_attempted": json_repair_attempted,
                    "json_repair_succeeded": json_repair_succeeded,
                    "initial_parse_error": initial_parse_error,
                    "latest_parse_error": bounded_log(
                        latest_parse_error, max_chars=2000
                    ),
                    "initial_response_had_fences": initial_response_had_fences,
                    "tolerant_json_object_recovery_used": tolerant_json_object_recovery_used,
                    "schema_generation_attempts": generation_attempts_used,
                    "schema_generation_max_attempts": max_generation_attempts,
                    "schema_retry_exhausted": retry_exhausted,
                    **usage,
                    "llm_transcripts": llm_transcripts,
                },
            )

        usage = self._aggregate_llm_usage(llm_calls)
        _validate_paths(file_map)
        llm_missing_paths, fallback_files_used = _apply_missing_artifact_fallbacks(
            file_map=file_map,
            project_name=project_name,
        )
        canonical_overrides = _apply_canonical_core_test_overrides(
            file_map=file_map,
            project_name=project_name,
            include_train=include_train,
            normalized_spec=normalized_spec,
            evaluation_profile=normalized_profile,
        )

        artifacts = [*llm_transcripts]
        for path in sorted(file_map):
            artifacts.append(write_text_artifact(artifact_root, path, file_map[path]))
        if canonical_overrides:
            overrides_path = write_json_artifact(
                artifact_root,
                "tester/core_test_contract.json",
                {
                    "project_name": project_name,
                    "canonical_core_test_overrides": canonical_overrides,
                    "evaluation_profile": normalized_profile,
                    "generated_at_runtime": True,
                },
            )
            artifacts.append(overrides_path)

        project_src = artifact_root / "generator" / "src"
        core_checks_payload: dict[str, Any] | None = None
        try:
            core_checks_payload = _run_core_runtime_checks(
                artifact_root=artifact_root,
                project_src=project_src,
                project_name=project_name,
            )
            core_checks_passed = (
                str(core_checks_payload.get("status", "")).lower() == "passed"
            )
            if not core_checks_passed:
                raise IntegrationFailure("deterministic core runtime checks failed")

            generated_tests_payload = _run_pytest(artifact_root, project_src)
            generated_tests_passed = (
                str(generated_tests_payload.get("status", "")).lower() == "passed"
            )
            report_status = "passed" if generated_tests_passed else "passed_core_checks"
            report_payload = {
                "status": report_status,
                "project_name": project_name,
                "task_id": task_id,
                "core_checks": core_checks_payload,
                "generated_tests": generated_tests_payload,
            }
            report_path = write_json_artifact(
                artifact_root,
                "tester/test_report.json",
                report_payload,
            )
            artifacts.append(report_path)
            notes = [
                "validated deterministic core runtime checks (import/config/dry-run)"
            ]
            if fallback_files_used:
                notes.append(
                    f"used deterministic fallback tester boilerplate: {fallback_files_used}"
                )
            if canonical_overrides:
                notes.append(
                    "applied deterministic canonical core test overrides to required tester smoke/import files"
                )
            metadata_findings: list[dict[str, Any]] = []
            if not generated_tests_passed:
                metadata_findings.append(
                    {
                        "severity": "warning",
                        "code": "PYTEST_FAILED",
                        "message": (
                            "generated pytest checks failed while deterministic core checks passed"
                        ),
                        "evidence_refs": ["roles/tester/test_report.json"],
                        "source": "tester",
                    }
                )
                notes.append(
                    "generated pytest checks failed; marked as secondary failure because deterministic core checks passed"
                )
            return RoleResult(
                role="tester",
                summary=(
                    f"Validated runtime checks and generated tests for {task_id}."
                    if generated_tests_passed
                    else f"Core runtime checks passed for {task_id}; generated pytest checks reported failures."
                ),
                status="success",
                attempt_index=attempt_index,
                attempt_count=attempt_index + 1,
                started_at=None,
                ended_at=None,
                duration_ms=0.0,
                log=(
                    "tester role passed deterministic core checks and generated pytest checks"
                    if generated_tests_passed
                    else "tester role passed deterministic core checks; generated pytest checks failed"
                ),
                handoff_to=None,
                artifacts=tuple(artifacts),
                contract_outputs=("test_plan", "test_cases"),
                notes=tuple(notes),
                metadata={
                    "project_name": project_name,
                    "stdout_excerpt": str(
                        _as_mapping(report_payload.get("generated_tests")).get(
                            "stdout_excerpt",
                            "",
                        )
                    ),
                    "stderr_excerpt": str(
                        _as_mapping(report_payload.get("generated_tests")).get(
                            "stderr_excerpt",
                            "",
                        )
                    ),
                    "core_checks_passed": core_checks_passed,
                    "generated_tests_passed": generated_tests_passed,
                    "llm_missing_paths": llm_missing_paths,
                    "fallback_files_used": fallback_files_used,
                    "canonical_core_test_overrides": canonical_overrides,
                    "evaluation_profile": normalized_profile,
                    "json_repair_attempted": json_repair_attempted,
                    "json_repair_succeeded": json_repair_succeeded,
                    "initial_parse_error": initial_parse_error,
                    "latest_parse_error": bounded_log(
                        latest_parse_error, max_chars=2000
                    ),
                    "initial_response_had_fences": initial_response_had_fences,
                    "tolerant_json_object_recovery_used": tolerant_json_object_recovery_used,
                    "schema_generation_attempts": generation_attempts_used,
                    "schema_generation_max_attempts": max_generation_attempts,
                    "schema_retry_exhausted": False,
                    "findings": metadata_findings,
                    **usage,
                    "llm_transcripts": llm_transcripts,
                },
            )
        except (ToolFailure, IntegrationFailure) as exc:
            finding = exception_to_finding(
                exc,
                run_id=run_id,
                evidence_refs=["roles/tester", str(project_src)],
                source="tester",
            )
            report_path = write_json_artifact(
                artifact_root,
                "tester/test_report.json",
                {
                    "status": "failed",
                    "project_name": project_name,
                    "task_id": task_id,
                    "error": str(exc),
                    "traceback_excerpt": bounded_log(str(exc), max_chars=2000),
                    "core_checks": core_checks_payload,
                },
            )
            artifacts.append(report_path)
            return RoleResult(
                role="tester",
                summary=f"Generated tests but execution failed for {task_id}.",
                status="failed",
                attempt_index=attempt_index,
                attempt_count=attempt_index + 1,
                started_at=None,
                ended_at=None,
                duration_ms=0.0,
                log=bounded_log(str(exc), max_chars=2000),
                handoff_to=None,
                artifacts=tuple(artifacts),
                contract_outputs=("test_plan", "test_cases"),
                notes=("pytest execution failed",),
                metadata={
                    "project_name": project_name,
                    "stdout_excerpt": "",
                    "stderr_excerpt": bounded_log(str(exc), max_chars=2000),
                    "findings": [finding],
                    "llm_missing_paths": llm_missing_paths,
                    "fallback_files_used": fallback_files_used,
                    "canonical_core_test_overrides": canonical_overrides,
                    "evaluation_profile": normalized_profile,
                    "json_repair_attempted": json_repair_attempted,
                    "json_repair_succeeded": json_repair_succeeded,
                    "initial_parse_error": initial_parse_error,
                    "latest_parse_error": bounded_log(
                        latest_parse_error, max_chars=2000
                    ),
                    "initial_response_had_fences": initial_response_had_fences,
                    "tolerant_json_object_recovery_used": tolerant_json_object_recovery_used,
                    "schema_generation_attempts": generation_attempts_used,
                    "schema_generation_max_attempts": max_generation_attempts,
                    "schema_retry_exhausted": False,
                    **usage,
                    "llm_transcripts": llm_transcripts,
                },
            )

    def _aggregate_llm_usage(self, responses: list[LLMResponse]) -> dict[str, Any]:
        if not responses:
            return {
                "llm_call_count": 0,
                "llm_latency_ms": 0.0,
                "llm_prompt_tokens": 0,
                "llm_completion_tokens": 0,
                "llm_total_tokens": 0,
                "llm_tokens_estimated": False,
                **aggregate_llm_retry_summary_from_responses(()),
            }
        return {
            "llm_call_count": len(responses),
            "llm_latency_ms": float(sum(item.latency_ms for item in responses)),
            "llm_prompt_tokens": int(
                sum(item.usage.prompt_tokens for item in responses)
            ),
            "llm_completion_tokens": int(
                sum(item.usage.completion_tokens for item in responses)
            ),
            "llm_total_tokens": int(sum(item.usage.total_tokens for item in responses)),
            "llm_tokens_estimated": bool(
                all(item.usage.estimated for item in responses)
            ),
            **aggregate_llm_retry_summary_from_responses(responses),
        }
