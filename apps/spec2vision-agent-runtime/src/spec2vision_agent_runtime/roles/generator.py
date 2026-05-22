from __future__ import annotations

import ast
import json
import re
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
    local_module_roots,
    run_runtime_entrypoint_contract,
)
from spec2vision_agent_runtime.roles.architect_generator_contract import (
    canonical_generator_module_for_id,
    compile_architect_generator_contract,
    normalize_module_id,
)
from spec2vision_cv_spec import normalize_task_type
from spec2vision_agent_runtime.roles.base import (
    GenerationFailure,
    IntegrationFailure,
    LLMCallFailure,
    LLMHallucinatedPaths,
    LLMMissingRequiredArtifacts,
    LLMOutputSchemaInvalid,
    RoleResult,
    bounded_log,
    exception_to_finding,
    llm_call_failure_from_client_error,
    parse_json_object,
    write_json_artifact,
    write_llm_transcript_artifact,
    write_text_artifact,
)

ALLOWED_RUNTIME_IMPORT_ROOTS = frozenset({"yaml"})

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

_INTENT_DISALLOWED_SHALLOW_MARKERS = (
    "mock metric",
    "mock metrics",
    "mock evaluation",
    "mock evaluation metrics",
    "mocking evaluation",
    "mocking evaluation metrics",
    "mocking metrics",
    "simulated metric",
    "simulated metrics",
    "placeholder metric",
    "dummy metric",
    "fake metric",
    "hardcoded metric",
    "mock data for dry run",
)

_INTENT_GENERIC_METRIC_TOKENS = {
    "metric",
    "metrics",
    "score",
    "value",
    "latency",
    "ms",
    "p95",
    "p90",
}


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    return []


def _coerce_bool(value: Any, *, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return default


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


def _tokenize(text: str) -> list[str]:
    return [token for token in re.split(r"[^a-z0-9]+", text.lower()) if token]


def _normalize_task_type(value: Any) -> str:
    return normalize_task_type(value)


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
        if _non_empty_text(item)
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
        str(item).strip().lower()
        for item in (
            _as_list(explicit_eval.get("metrics")) or _as_list(quality.get("metrics"))
        )
        if _non_empty_text(item)
    ]
    deduped: list[str] = []
    seen: set[str] = set()
    for item in metric_values:
        if item in seen:
            continue
        seen.add(item)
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


def _spec_expected_task_type(normalized_spec: Mapping[str, Any]) -> str:
    task = _as_mapping(normalized_spec.get("task"))
    pipeline = _as_mapping(normalized_spec.get("pipeline"))
    model = _as_mapping(normalized_spec.get("model"))
    for candidate in (
        task.get("type"),
        normalized_spec.get("task_type"),
        pipeline.get("task_type"),
        model.get("type"),
        pipeline.get("model_family"),
    ):
        normalized = _normalize_task_type(candidate)
        if normalized:
            return normalized
    return ""


def _spec_requires_eval_report_path(normalized_spec: Mapping[str, Any]) -> bool:
    deliverables = _as_mapping(normalized_spec.get("deliverables"))
    required_artifacts = [
        str(item).strip().lower()
        for item in _as_list(deliverables.get("required_artifacts"))
        if str(item).strip()
    ]
    return any("report" in item and "eval" in item for item in required_artifacts)


def _spec_requires_train_module(normalized_spec: Mapping[str, Any]) -> bool:
    deliverables = _as_mapping(normalized_spec.get("deliverables"))
    required_artifacts = [
        str(item).strip().lower()
        for item in _as_list(deliverables.get("required_artifacts"))
        if str(item).strip()
    ]
    if any(
        ("train" in artifact or "training" in artifact) and "script" in artifact
        for artifact in required_artifacts
    ):
        return True
    pipeline = _as_mapping(normalized_spec.get("pipeline"))
    stages = [
        str(item).strip().lower()
        for item in _as_list(pipeline.get("stages"))
        if str(item).strip()
    ]
    # AI-ANCHOR: runtime-generator-spec-train-requirement: when architect
    # guidance is ablated, derive the train-module expectation from the
    # normalized spec's own deliverables and pipeline stages instead of any
    # architect-produced contract or module map.
    return any(
        stage in {"train", "training", "fit", "fine_tune", "finetune"}
        or stage.startswith("train_")
        or stage.endswith("_train")
        for stage in stages
    )


def _strip_architect_prompt_lines(prompt: str) -> str:
    filtered_lines: list[str] = []
    for line in prompt.splitlines():
        normalized = " ".join(line.strip().lower().split())
        if "architect output" in normalized or "architect guidance" in normalized:
            continue
        filtered_lines.append(line)
    # AI-ANCHOR: runtime-generator-architect-prompt-scrub: remove residual
    # architect wording from generator-side prompts during the no-architect
    # ablation so the remaining guidance is purely spec/scaffold driven.
    return "\n".join(filtered_lines).strip()


def _project_name(task_id: str, spec: Mapping[str, Any]) -> str:
    task = _as_mapping(spec.get("task"))
    source = str(task.get("id", task_id))
    normalized = re.sub(r"[^a-zA-Z0-9_]+", "_", source).strip("_").lower()
    if not normalized:
        return "generated_project"
    if normalized[0].isdigit():
        normalized = f"project_{normalized}"
    return normalized


def _load_json(path: Path) -> Mapping[str, Any] | None:
    if not path.exists():
        return None
    import json

    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    return _as_mapping(payload)


def _load_yaml(path: Path) -> Mapping[str, Any] | None:
    if not path.exists():
        return None
    import yaml

    with path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    return _as_mapping(payload)


def _load_architect_context(artifact_root: Path) -> dict[str, Any]:
    module_map = _load_json(artifact_root / "architect" / "module_map.json")
    interfaces = _load_yaml(artifact_root / "architect" / "interfaces.yaml")
    if module_map is None or interfaces is None:
        raise GenerationFailure(
            "generator missing architect outputs: module_map.json and interfaces.yaml are required"
        )
    generator_contract = _load_json(
        artifact_root / "architect" / "generator_contract.json"
    )
    contract_source = "architect_artifact"
    if generator_contract is None:
        try:
            generator_contract = compile_architect_generator_contract(
                task_id=str(module_map.get("task_id", "")),
                spec_version=str(module_map.get("spec_version", "")),
                module_map=module_map,
                interfaces=interfaces,
                fail_on_unmappable_modules=True,
            )
            contract_source = "generator_fallback_compile"
        except ValueError as exc:
            raise GenerationFailure(str(exc)) from exc
    include_train = bool(generator_contract.get("include_train"))
    return {
        "module_map": module_map,
        "interfaces": interfaces,
        "generator_contract": generator_contract,
        "contract_source": contract_source,
        "include_train": include_train,
    }


def _generator_architect_guidance_context(
    architect_context: Mapping[str, Any],
    *,
    enabled: bool,
) -> dict[str, Any]:
    if enabled:
        return {
            "module_map": dict(_as_mapping(architect_context.get("module_map"))),
            "interfaces": dict(_as_mapping(architect_context.get("interfaces"))),
            "generator_contract": dict(
                _as_mapping(architect_context.get("generator_contract"))
            ),
            "contract_source": str(architect_context.get("contract_source", "")),
            "include_train": bool(architect_context.get("include_train")),
        }
    # AI-ANCHOR: runtime-generator-architect-guidance-ablation: keep architect
    # execution intact while withholding architect-derived contract/module/
    # interface guidance and alias planning from generator prompts and repairs.
    return {
        "module_map": {},
        "interfaces": {},
        "generator_contract": {},
        "contract_source": "disabled_by_mechanism_switch",
        "include_train": bool(architect_context.get("include_train")),
    }


def _first_non_empty_text(*values: Any) -> str | None:
    for value in values:
        if value is None or isinstance(value, (Mapping, list, tuple, set)):
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _coerce_dataset_entries(value: Any) -> list[Mapping[str, Any]]:
    if isinstance(value, list):
        return [_as_mapping(item) for item in value if isinstance(item, Mapping)]
    if isinstance(value, Mapping):
        return [_as_mapping(value)]
    return []


def _collect_dataset_entries(
    normalized_spec: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    data = _as_mapping(normalized_spec.get("data"))
    collected: list[Mapping[str, Any]] = []
    for candidate in (
        data.get("datasets"),
        data.get("dataset"),
        normalized_spec.get("datasets"),
        normalized_spec.get("dataset"),
    ):
        collected.extend(_coerce_dataset_entries(candidate))
    return collected


def _dataset_path_from_entry(entry: Mapping[str, Any]) -> str | None:
    return _first_non_empty_text(
        entry.get("path"),
        entry.get("dataset_path"),
        entry.get("data_path"),
        entry.get("root"),
        entry.get("uri"),
        entry.get("location"),
    )


def _compat_path_from_spec(normalized_spec: Mapping[str, Any], key: str) -> str | None:
    data = _as_mapping(normalized_spec.get("data"))
    data_dataset = _as_mapping(data.get("dataset"))
    top_dataset = _as_mapping(normalized_spec.get("dataset"))
    return _first_non_empty_text(
        normalized_spec.get(key),
        data.get(key),
        data_dataset.get(key),
        top_dataset.get(key),
    )


def _compat_eval_section(normalized_spec: Mapping[str, Any]) -> dict[str, Any]:
    explicit_eval = _as_mapping(normalized_spec.get("eval"))
    quality = _as_mapping(normalized_spec.get("quality"))
    pipeline = _as_mapping(normalized_spec.get("pipeline"))
    stages = [str(item).strip().lower() for item in _as_list(pipeline.get("stages"))]
    has_eval_signal = (
        bool(explicit_eval)
        or "evaluate" in stages
        or bool(_as_list(quality.get("metrics")))
    )
    if not has_eval_signal:
        return {}
    eval_section = dict(explicit_eval) if explicit_eval else {"enabled": True}
    metrics = _as_list(eval_section.get("metrics")) or _as_list(quality.get("metrics"))
    if metrics and "metrics" not in eval_section:
        eval_section["metrics"] = metrics
    if "enabled" not in eval_section:
        eval_section["enabled"] = True
    return eval_section


def _compatibility_scaffold_config(
    *,
    project_name: str,
    normalized_spec: Mapping[str, Any],
) -> dict[str, Any]:
    # AI-ANCHOR: runtime-generator-compat-scaffold: generate a deterministic
    # spec-derived config scaffold with alias keys (data/dataset/datasets and
    # train/val paths) so dry-run contract checks stay stable across prompt
    # variants that assume different config layouts.
    dataset_entries = _collect_dataset_entries(normalized_spec)
    rendered_datasets: list[dict[str, Any]] = []
    primary_dataset_name = ""
    primary_dataset_path = ""
    split_paths: dict[str, str] = {}
    for index, entry in enumerate(dataset_entries):
        split = str(entry.get("split", "")).strip().lower()
        dataset_name = _first_non_empty_text(
            entry.get("name"),
            entry.get("dataset_id"),
            f"{project_name}_dataset_{index + 1}",
        )
        dataset_path = _dataset_path_from_entry(entry)
        rendered_entry: dict[str, Any] = {}
        if dataset_name:
            rendered_entry["name"] = dataset_name
            if not primary_dataset_name:
                primary_dataset_name = dataset_name
        if split:
            rendered_entry["split"] = split
        if dataset_path:
            rendered_entry["path"] = dataset_path
            if not primary_dataset_path:
                primary_dataset_path = dataset_path
        if rendered_entry:
            rendered_datasets.append(rendered_entry)
        if dataset_path and split:
            if split.startswith("train") and "train" not in split_paths:
                split_paths["train"] = dataset_path
            elif split.startswith("val") and "val" not in split_paths:
                split_paths["val"] = dataset_path

    train_path = _first_non_empty_text(
        split_paths.get("train"),
        _compat_path_from_spec(normalized_spec, "train_path"),
    )
    val_path = _first_non_empty_text(
        split_paths.get("val"),
        _compat_path_from_spec(normalized_spec, "val_path"),
    )
    dataset_path = _first_non_empty_text(
        primary_dataset_path,
        _compat_path_from_spec(normalized_spec, "dataset_path"),
        _compat_path_from_spec(normalized_spec, "data_path"),
        train_path,
        val_path,
        "data/dataset",
    )
    if train_path is None:
        train_path = dataset_path or "data/train"
    if val_path is None:
        val_path = dataset_path or "data/val"
    if not rendered_datasets:
        rendered_datasets = [
            {
                "name": primary_dataset_name or project_name,
                "split": "train",
                "path": train_path,
            },
            {
                "name": primary_dataset_name or project_name,
                "split": "val",
                "path": val_path,
            },
        ]

    dataset_alias = {
        "name": primary_dataset_name or project_name,
        "path": dataset_path,
        "train_path": train_path,
        "val_path": val_path,
    }
    data_alias = {
        "path": dataset_path,
        "dataset_path": dataset_path,
        "train_path": train_path,
        "val_path": val_path,
        "dataset": dict(dataset_alias),
        "datasets": list(rendered_datasets),
    }
    task = _as_mapping(normalized_spec.get("task"))
    expected_task_type = _spec_expected_task_type(normalized_spec)
    config: dict[str, Any] = {
        "task_id": project_name,
        "runtime": {"dry_run_only": True},
        "dataset_path": dataset_path,
        "data_path": dataset_path,
        "train_path": train_path,
        "val_path": val_path,
        "dataset": dataset_alias,
        "data": data_alias,
        "datasets": list(rendered_datasets),
    }
    if expected_task_type:
        # AI-ANCHOR: runtime-generator-task-type-scaffold: stamp the normalized
        # task family into the deterministic config scaffold so native task
        # additions keep a stable explicit family signal even before LLM edits.
        config["task_type"] = expected_task_type
        config["task"] = {
            "id": _first_non_empty_text(task.get("id"), project_name) or project_name,
            "type": expected_task_type,
        }
    eval_section = _compat_eval_section(normalized_spec)
    if eval_section:
        # AI-ANCHOR: runtime-generator-eval-report-path-scaffold: persist a
        # deterministic evaluation report path whenever eval is enabled so
        # preflight intent checks can enforce report-path presence without
        # depending on LLM-authored config mutations.
        if not _non_empty_text(eval_section.get("report_path")):
            eval_section["report_path"] = f"reports/{project_name}_evaluation.json"
        config["eval"] = eval_section
    return config


def _render_default_scaffold_config(
    *,
    project_name: str,
    normalized_spec: Mapping[str, Any],
    compatibility_scaffold_enabled: bool = True,
) -> str:
    import yaml

    compatibility_config = _compatibility_scaffold_config(
        project_name=project_name,
        normalized_spec=normalized_spec,
    )
    if compatibility_scaffold_enabled:
        config = compatibility_config
    else:
        # AI-ANCHOR: runtime-generator-compat-scaffold-ablation: preserve the
        # canonical scaffold contract fields needed for valid dry-run/eval
        # checks while removing alias-rich compatibility keys for the ablation.
        config = {
            "task_id": compatibility_config["task_id"],
            "runtime": dict(_as_mapping(compatibility_config.get("runtime"))),
            "dataset_path": compatibility_config["dataset_path"],
            "train_path": compatibility_config["train_path"],
            "val_path": compatibility_config["val_path"],
        }
        eval_section = _as_mapping(compatibility_config.get("eval"))
        if eval_section:
            config["eval"] = dict(eval_section)
    rendered = yaml.safe_dump(
        config,
        sort_keys=False,
        allow_unicode=False,
    )
    if rendered.endswith("\n"):
        return rendered
    return f"{rendered}\n"


def _templated_scaffold_files(
    project_name: str,
    *,
    normalized_spec: Mapping[str, Any] | None = None,
    compatibility_scaffold_enabled: bool = True,
) -> dict[str, str]:
    # AI-ANCHOR: runtime-generator-template-scaffold: deterministic boilerplate
    # reduces fragile non-task-specific generation variance while leaving core
    # task logic (main/pipeline/data/model/eval/train) LLM-authored.
    normalized_spec_payload = _as_mapping(normalized_spec or {})
    return {
        "generator/README.md": (
            "# Generated Project Skeleton\n\n"
            f"- package: {project_name}\n"
            "- runtime: phase2\n"
        ),
        "generator/pyproject.toml": (
            "[project]\n"
            f'name = "{project_name}"\n'
            'version = "0.1.0"\n'
            'requires-python = ">=3.11"\n'
            'dependencies = ["pyyaml>=6.0"]\n'
            "\n"
            "[build-system]\n"
            'requires = ["setuptools>=69", "wheel"]\n'
            'build-backend = "setuptools.build_meta"\n'
        ),
        "generator/configs/default.yaml": _render_default_scaffold_config(
            project_name=project_name,
            normalized_spec=normalized_spec_payload,
            compatibility_scaffold_enabled=compatibility_scaffold_enabled,
        ),
        "generator/.gitignore": "__pycache__/\n*.pyc\n.pytest_cache/\n.venv/\n",
        f"generator/src/{project_name}/__init__.py": "__all__ = ['main']\n",
    }


def _llm_required_files(project_name: str, *, include_train: bool) -> set[str]:
    files = {
        f"generator/src/{project_name}/main.py",
        f"generator/src/{project_name}/pipeline.py",
        f"generator/src/{project_name}/data.py",
        f"generator/src/{project_name}/model.py",
        f"generator/src/{project_name}/eval.py",
    }
    if include_train:
        files.add(f"generator/src/{project_name}/train.py")
    return files


def _required_files(project_name: str, *, include_train: bool) -> set[str]:
    return {
        *set(_templated_scaffold_files(project_name).keys()),
        *set(_llm_required_files(project_name, include_train=include_train)),
    }


def _build_messages(
    *,
    prompt: str,
    project_name: str,
    include_train: bool,
    architect_context: Mapping[str, Any],
    compatibility_scaffold_enabled: bool,
    architect_contract_guidance_enabled: bool,
) -> list[dict[str, str]]:
    required_paths = sorted(
        _llm_required_files(project_name, include_train=include_train)
    )
    scaffold_paths = sorted(_templated_scaffold_files(project_name).keys())
    scaffold_contract_line = (
        "- Dry-run is executed against a spec-derived scaffold config with compatibility aliases for "
        "dataset/data/datasets, train_path/val_path, and eval metadata."
        if compatibility_scaffold_enabled
        else "- Dry-run is executed against a minimal deterministic scaffold config "
        "(task_id, runtime.dry_run_only, dataset_path, train_path, val_path, and eval when spec-signaled); "
        "do not assume compatibility aliases such as data_path, data, dataset, or datasets."
    )
    architect_guidance_line = (
        "- Treat the compiled architect->generator contract as the source-of-truth module mapping.\n"
        "- Do not import architect semantic module ids (for example preprocess/segment/postprocess) "
        "as Python modules unless they map to canonical generator modules.\n"
        if architect_contract_guidance_enabled
        else ""
    )
    architect_guidance_context = (
        f"Compiled architect->generator contract: {architect_context.get('generator_contract')}\n"
        f"Architect contract source: {architect_context.get('contract_source')}\n"
        f"Architect module map: {architect_context.get('module_map')}\n"
        f"Architect interfaces: {architect_context.get('interfaces')}\n"
        if architect_contract_guidance_enabled
        else ""
    )
    system = (
        "You are the Spec2Vision generator role.\n"
        "Return strict JSON only.\n"
        "Schema:\n"
        "{\n"
        '  "project_name": "snake_case package name",\n'
        '  "files": [\n'
        '    {"path": "generator/src/<project>/main.py", "content": "file body"}\n'
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- Include every required file path exactly once.\n"
        "- Paths must stay under generator/.\n"
        "- main.py must support '--dry-run --config <path>' and return 0 for a valid config.\n"
        "- During dry-run, main.py must read the provided config path instead of ignoring it.\n"
        f"{scaffold_contract_line}\n"
        "- Generated entrypoints and helper modules must tolerate optional config fields using safe "
        "defaults (for example dict.get(...)) and avoid hard failures when optional keys are absent.\n"
        f"{architect_guidance_line}"
        "- Use package-qualified or explicit relative imports for generated local modules.\n"
        "- Do not use bare local imports such as 'import data' or 'from data import ...'.\n"
        "- Do not introduce undeclared third-party imports beyond the Python standard library and yaml.\n"
        "- Generated code must be importable and runnable without external network access.\n"
        "- Do not regenerate scaffold boilerplate paths provided separately.\n"
        '- Every file "content" MUST be a valid JSON string.\n'
        "- Escape newlines using backslash-n sequences (\\n).\n"
        "- Do NOT output raw multiline strings.\n"
        "- File contents must be single-line JSON strings with escaped characters.\n"
        "- Do not use markdown code fences anywhere in the output."
    )
    user = (
        f"{prompt}\n\n"
        f"Expected project_name: {project_name}\n"
        f"Include train module: {include_train}\n"
        f"Required file paths: {required_paths}\n"
        f"Pre-created scaffold paths (do not output these): {scaffold_paths}\n"
        f"{architect_guidance_context}"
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
        "You are repairing malformed JSON for the Spec2Vision generator role.\n"
        "Return VALID JSON only.\n"
        "No markdown.\n"
        "No explanation.\n"
        "Schema:\n"
        "{\n"
        '  "project_name": "...",\n'
        '  "files": [{"path": "...", "content": "..."}]\n'
        "}\n"
        "Rules:\n"
        '- Every file "content" MUST be a valid JSON string.\n'
        "- Escape newlines using backslash-n sequences (\\n).\n"
        "- Do NOT output raw multiline strings.\n"
        "- File contents must be single-line JSON strings with escaped characters.\n"
        "- Do not include markdown code fences."
    )
    user = (
        "The previous generator output failed JSON parsing.\n"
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
    # AI-ANCHOR: runtime-generator-json-fence-strip: only remove a single outer markdown fence wrapper without altering inner content.
    inner = "\n".join(lines[1:-1])
    return inner, True


def _json_parse_error_text(exc: json.JSONDecodeError) -> str:
    return f"{exc.msg} (line {exc.lineno}, col {exc.colno})"


def _try_parse_wrapped_json_object(payload_text: str) -> dict[str, Any] | None:
    # AI-ANCHOR: runtime-generator-json-object-recovery: tolerate wrapper noise
    # by reusing shared deterministic object extraction, while preserving
    # explicit schema validation and single-repair retry behavior.
    try:
        return parse_json_object(payload_text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def _parse_generation_payload(
    payload_text: str,
    *,
    fallback_project_name: str,
) -> tuple[str, dict[str, str], bool, bool]:
    json_text, had_fences = _strip_outer_markdown_fence(payload_text)
    tolerant_object_recovery_used = False
    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as exc:
        recovered = _try_parse_wrapped_json_object(json_text)
        if recovered is None:
            raise LLMOutputSchemaInvalid(
                "generator llm output schema invalid: unable to parse JSON payload "
                f"({_json_parse_error_text(exc)})"
            ) from exc
        parsed = recovered
        tolerant_object_recovery_used = True
    if not isinstance(parsed, dict):
        raise LLMOutputSchemaInvalid(
            "generator llm output schema invalid: expected JSON object payload"
        )

    project_name = str(parsed.get("project_name", fallback_project_name)).strip()
    if not project_name:
        project_name = fallback_project_name
    project_name = re.sub(r"[^a-zA-Z0-9_]+", "_", project_name).strip("_").lower()
    if not project_name:
        project_name = fallback_project_name

    files_raw = _as_list(parsed.get("files"))
    if not files_raw:
        raise LLMOutputSchemaInvalid(
            "generator llm output schema invalid: files array is required"
        )
    rendered: dict[str, str] = {}
    for entry in files_raw:
        mapping = _as_mapping(entry)
        path = str(mapping.get("path", "")).strip().replace("\\", "/")
        raw_content = mapping.get("content")
        if not path:
            raise LLMOutputSchemaInvalid(
                "generator llm output schema invalid: each file entry needs path"
            )
        if not isinstance(raw_content, str):
            raise LLMOutputSchemaInvalid(
                f"generator llm output schema invalid: file content for '{path}' must be a JSON string"
            )
        # AI-ANCHOR: runtime-generator-json-content-strings: accept any valid
        # JSON string payload for file content (including triple-quoted Python
        # docstring literals) and keep schema safety centered on JSON typing.
        content = raw_content
        if path in rendered:
            raise LLMOutputSchemaInvalid(
                f"generator llm output schema invalid: duplicate file path '{path}'"
            )
        rendered[path] = content
    return project_name, rendered, had_fences, tolerant_object_recovery_used


def _drop_scaffold_owned_paths(
    *,
    file_map: Mapping[str, str],
    scaffold_owned_paths: set[str],
) -> tuple[dict[str, str], list[str]]:
    # AI-ANCHOR: runtime-generator-scaffold-ownership: keep deterministic
    # scaffold files authoritative by removing any LLM-emitted scaffold paths
    # before merge/repair application.
    filtered: dict[str, str] = {}
    dropped: list[str] = []
    for path, content in sorted(file_map.items()):
        if path in scaffold_owned_paths:
            dropped.append(path)
            continue
        filtered[path] = content
    return filtered, dropped


def _collect_failing_paths(fatal_findings: list[dict[str, Any]]) -> list[str]:
    failing_paths: set[str] = set()
    for finding in fatal_findings:
        mapping = _as_mapping(finding)
        evidence_refs = _as_list(mapping.get("evidence_refs"))
        for entry in evidence_refs:
            candidate = str(entry).strip().replace("\\", "/")
            if not candidate.startswith("generator/"):
                continue
            if ".." in Path(candidate).parts:
                continue
            failing_paths.add(candidate)
    return sorted(failing_paths)


def _build_structural_repair_messages(
    *,
    prompt: str,
    project_name: str,
    include_train: bool,
    architect_context: Mapping[str, Any],
    fatal_findings: list[dict[str, Any]],
    static_checks: Mapping[str, Any],
    file_map: Mapping[str, str],
    repair_pass_index: int,
    max_repair_passes: int,
    previous_repair_error: str,
    correction_feedback: Mapping[str, Any] | None = None,
    compatibility_scaffold_enabled: bool = True,
    architect_contract_guidance_enabled: bool = True,
) -> list[dict[str, str]]:
    failing_paths = _collect_failing_paths(fatal_findings)
    intent_fatal_findings = [
        _as_mapping(item)
        for item in fatal_findings
        if str(_as_mapping(item).get("code", "")).startswith("GENERATOR_INTENT_")
    ]
    failing_file_payload = {
        path: str(file_map.get(path, "")) for path in failing_paths if path in file_map
    }
    required_paths = sorted(
        _llm_required_files(project_name, include_train=include_train)
    )
    scaffold_contract_line = (
        "- Ensure repaired code succeeds with the spec-derived scaffold config aliases (dataset/data/"
        "datasets plus train_path/val_path and eval metadata).\n"
        if compatibility_scaffold_enabled
        else "- Ensure repaired code succeeds with the minimal deterministic scaffold config "
        "(task_id, runtime.dry_run_only, dataset_path, train_path, val_path, plus eval when spec-signaled) "
        "and does not assume compatibility aliases such as data_path, data, dataset, or datasets.\n"
    )
    architect_guidance_line = (
        "- Treat the compiled architect->generator contract as the source-of-truth module mapping.\n"
        "- Do not create unsupported new module files; repair within canonical required files.\n"
        if architect_contract_guidance_enabled
        else ""
    )
    architect_guidance_context = (
        f"Compiled architect->generator contract: {architect_context.get('generator_contract')}\n"
        f"Architect contract source: {architect_context.get('contract_source')}\n"
        f"Architect module map: {architect_context.get('module_map')}\n"
        f"Architect interfaces: {architect_context.get('interfaces')}\n"
        if architect_contract_guidance_enabled
        else ""
    )
    system = (
        "You are the Spec2Vision generator repair pass.\n"
        "Return strict JSON only.\n"
        "Schema:\n"
        "{\n"
        '  "project_name": "snake_case package name",\n'
        '  "files": [{"path": "generator/src/<project>/main.py", "content": "..."}]\n'
        "}\n"
        "Rules:\n"
        "- Return ONLY files that need replacement.\n"
        "- Focus on failing files and direct dependencies.\n"
        "- Paths must stay under generator/.\n"
        "- Keep project_name unchanged.\n"
        f"{architect_guidance_line}"
        "- main.py must preserve '--dry-run --config <path>' behavior and load the config during dry-run.\n"
        f"{scaffold_contract_line}"
        "- Prefer tolerant config access with defaults and do not hard-fail on optional missing keys.\n"
        "- Resolve generator static finding codes deterministically; if findings include "
        "GENERATOR_INTENT_* then repair eval/config/task-intent coherence directly.\n"
        "- Remove shallow/mock/simulated evaluation markers and replace with concrete, "
        "non-placeholder evaluation logic/metrics where required by spec.\n"
        "- Use package-qualified or explicit relative imports for generated local modules.\n"
        "- Do not use bare local imports such as 'import data' or 'from data import ...'.\n"
        "- Do not introduce undeclared third-party imports beyond the Python standard library and yaml.\n"
        '- Every file "content" MUST be a valid JSON string.\n'
        "- Escape newlines using backslash-n sequences (\\n).\n"
        "- Do not include markdown code fences."
    )
    user = (
        f"{prompt}\n\n"
        f"Repair pass: {repair_pass_index}/{max_repair_passes}\n"
        f"Repair target project_name: {project_name}\n"
        f"Include train module: {include_train}\n"
        f"Required LLM-owned paths: {required_paths}\n"
        f"Static checks summary: {dict(static_checks)}\n"
        f"Fatal findings to fix: {fatal_findings}\n"
        f"Intent-specific fatal findings: {intent_fatal_findings}\n"
        f"Failing file snapshots: {failing_file_payload}\n"
        f"Previous repair error: {bounded_log(previous_repair_error, max_chars=1200)}\n"
        f"Import/path correction feedback: {dict(correction_feedback or {})}\n"
        f"{architect_guidance_context}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _validate_generated_paths(file_map: Mapping[str, str]) -> None:
    bad_paths = [
        path
        for path in file_map
        if not path.startswith("generator/") or ".." in Path(path).parts
    ]
    if bad_paths:
        raise LLMHallucinatedPaths(
            f"generator llm hallucinated paths outside allowed root: {sorted(bad_paths)}"
        )


def _canonical_alias_map(architect_context: Mapping[str, Any]) -> dict[str, str]:
    contract = _as_mapping(architect_context.get("generator_contract"))
    aliases = _as_mapping(contract.get("module_aliases"))
    normalized_aliases: dict[str, str] = {}
    for key, value in sorted(aliases.items()):
        alias = normalize_module_id(str(key))
        target = normalize_module_id(str(value))
        if not alias or not target:
            continue
        normalized_aliases[alias] = target
    return normalized_aliases


def _local_module_roots_from_file_map(
    *,
    file_map: Mapping[str, str],
    project_name: str,
) -> set[str]:
    prefix = f"generator/src/{project_name}/"
    roots: set[str] = set()
    for raw_path in sorted(file_map):
        path = raw_path.replace("\\", "/")
        if not path.startswith(prefix) or not path.endswith(".py"):
            continue
        relative_parts = Path(path[len(prefix) :]).with_suffix("").parts
        if not relative_parts:
            continue
        root = relative_parts[0]
        if root == "__init__":
            continue
        roots.add(normalize_module_id(root))
    return roots


def _map_candidate_path_to_required_path(
    *,
    path: str,
    project_name: str,
    required_paths: set[str],
    module_aliases: Mapping[str, str],
) -> str | None:
    normalized_path = path.replace("\\", "/")
    prefix = f"generator/src/{project_name}/"
    if not normalized_path.startswith(prefix) or not normalized_path.endswith(".py"):
        return None
    relative = Path(normalized_path[len(prefix) :]).with_suffix("")
    parts = list(relative.parts)
    if not parts or parts[0] == "__init__":
        return None
    source_root = normalize_module_id(parts[0])
    mapped_root = normalize_module_id(module_aliases.get(source_root, source_root))
    candidate = f"{prefix}{mapped_root}.py"
    if candidate in required_paths:
        return candidate
    return None


def _normalize_repair_file_map_paths(
    *,
    repair_file_map: Mapping[str, str],
    project_name: str,
    required_paths: set[str],
    module_aliases: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, Any]]:
    # AI-ANCHOR: runtime-generator-repair-path-normalization: deterministically
    # remap architect-semantic module file paths (for example preprocess.py) into
    # canonical allowed generator files before rejecting repair output.
    grouped_by_target: dict[str, list[tuple[str, str]]] = {}
    unsupported_paths: list[str] = []
    unresolved_paths: set[str] = set()
    path_rewrites: list[dict[str, str]] = []
    path_conflicts: list[dict[str, Any]] = []

    for raw_path, content in sorted(repair_file_map.items()):
        path = raw_path.replace("\\", "/")
        if path in required_paths:
            grouped_by_target.setdefault(path, []).append((path, content))
            continue
        unsupported_paths.append(path)
        remapped_path = _map_candidate_path_to_required_path(
            path=path,
            project_name=project_name,
            required_paths=required_paths,
            module_aliases=module_aliases,
        )
        if remapped_path is None:
            unresolved_paths.add(path)
            continue
        path_rewrites.append({"from": path, "to": remapped_path})
        grouped_by_target.setdefault(remapped_path, []).append((path, content))

    normalized_map: dict[str, str] = {}
    for target_path, entries in sorted(grouped_by_target.items()):
        if len(entries) == 1:
            normalized_map[target_path] = entries[0][1]
            continue
        direct_entries = [entry for entry in entries if entry[0] == target_path]
        if len(direct_entries) == 1:
            normalized_map[target_path] = direct_entries[0][1]
            conflicting_sources = sorted(
                source_path for source_path, _ in entries if source_path != target_path
            )
            if conflicting_sources:
                path_conflicts.append(
                    {
                        "target_path": target_path,
                        "source_paths": conflicting_sources,
                        "resolution": "kept_direct_target_content",
                    }
                )
            continue
        source_paths = sorted(source_path for source_path, _ in entries)
        unresolved_paths.update(source_paths)
        path_conflicts.append(
            {
                "target_path": target_path,
                "source_paths": source_paths,
                "resolution": "unresolved_multiple_sources",
            }
        )

    report = {
        "unsupported_paths_found": sorted(set(unsupported_paths)),
        "path_rewrites_applied": path_rewrites,
        "path_conflicts": path_conflicts,
        "unresolved_paths": sorted(unresolved_paths),
    }
    return normalized_map, report


_FROM_IMPORT_RE = re.compile(
    r"^(?P<indent>\s*)from\s+(?P<module>[A-Za-z0-9_\.]+|\.[A-Za-z0-9_\.]+)\s+import\s+(?P<tail>.+)$"
)
_IMPORT_RE = re.compile(r"^(?P<indent>\s*)import\s+(?P<tail>.+)$")


def _rewrite_module_reference(
    *,
    module_ref: str,
    project_name: str,
    module_aliases: Mapping[str, str],
    local_module_roots: set[str],
) -> tuple[str, bool, str | None]:
    trimmed = module_ref.strip()
    if not trimmed:
        return module_ref, False, None

    if trimmed.startswith("."):
        level = len(trimmed) - len(trimmed.lstrip("."))
        body = trimmed[level:]
        if not body:
            return module_ref, False, None
        parts = [part for part in body.split(".") if part]
        if not parts:
            return module_ref, False, None
        root = normalize_module_id(parts[0])
        mapped_root = normalize_module_id(module_aliases.get(root, root))
        if mapped_root not in local_module_roots:
            return module_ref, False, f"relative import root '{root}' is not generated"
        rewritten = "." * level + ".".join([mapped_root, *parts[1:]])
        return rewritten, rewritten != trimmed, None

    if trimmed == project_name:
        return module_ref, False, None
    if trimmed.startswith(f"{project_name}."):
        remainder = trimmed[len(project_name) + 1 :]
        parts = [part for part in remainder.split(".") if part]
        if not parts:
            return module_ref, False, None
        root = normalize_module_id(parts[0])
        mapped_root = normalize_module_id(module_aliases.get(root, root))
        if mapped_root not in local_module_roots:
            return module_ref, False, f"package import root '{root}' is not generated"
        rewritten = ".".join([project_name, mapped_root, *parts[1:]])
        return rewritten, rewritten != trimmed, None

    parts = [part for part in trimmed.split(".") if part]
    if not parts:
        return module_ref, False, None
    root = normalize_module_id(parts[0])
    local_intent = (
        root in local_module_roots
        or root in module_aliases
        or canonical_generator_module_for_id(root) is not None
    )
    if not local_intent:
        return module_ref, False, None
    mapped_root = normalize_module_id(module_aliases.get(root, root))
    if mapped_root not in local_module_roots:
        return module_ref, False, f"bare import root '{root}' is not generated"
    rewritten = ".".join([project_name, mapped_root, *parts[1:]])
    return rewritten, rewritten != trimmed, None


def _rewrite_import_line(
    *,
    line: str,
    project_name: str,
    module_aliases: Mapping[str, str],
    local_module_roots: set[str],
) -> tuple[str, list[dict[str, str]], list[dict[str, str]]]:
    rewritten_entries: list[dict[str, str]] = []
    unresolved_entries: list[dict[str, str]] = []
    from_match = _FROM_IMPORT_RE.match(line)
    if from_match:
        original_module = from_match.group("module")
        rewritten_module, changed, unresolved_reason = _rewrite_module_reference(
            module_ref=original_module,
            project_name=project_name,
            module_aliases=module_aliases,
            local_module_roots=local_module_roots,
        )
        if unresolved_reason is not None:
            unresolved_entries.append(
                {"module": original_module, "reason": unresolved_reason}
            )
            return line, rewritten_entries, unresolved_entries
        if not changed:
            return line, rewritten_entries, unresolved_entries
        rewritten_entries.append({"from": original_module, "to": rewritten_module})
        rewritten_line = (
            f"{from_match.group('indent')}from {rewritten_module} "
            f"import {from_match.group('tail')}"
        )
        return rewritten_line, rewritten_entries, unresolved_entries

    import_match = _IMPORT_RE.match(line)
    if import_match is None:
        return line, rewritten_entries, unresolved_entries

    raw_items = [item.strip() for item in import_match.group("tail").split(",")]
    rewritten_items: list[str] = []
    any_changed = False
    for item in raw_items:
        if not item:
            continue
        alias_name = ""
        module_ref = item
        if " as " in item:
            module_ref, alias_name = item.split(" as ", maxsplit=1)
            module_ref = module_ref.strip()
            alias_name = alias_name.strip()
        rewritten_module, changed, unresolved_reason = _rewrite_module_reference(
            module_ref=module_ref,
            project_name=project_name,
            module_aliases=module_aliases,
            local_module_roots=local_module_roots,
        )
        if unresolved_reason is not None:
            unresolved_entries.append(
                {"module": module_ref, "reason": unresolved_reason}
            )
            rewritten_items.append(item)
            continue
        if changed:
            any_changed = True
            rewritten_entries.append({"from": module_ref, "to": rewritten_module})
        rewritten_items.append(
            (f"{rewritten_module} as {alias_name}" if alias_name else rewritten_module)
        )
    if not any_changed:
        return line, rewritten_entries, unresolved_entries
    rewritten_line = (
        f"{import_match.group('indent')}import {', '.join(rewritten_items)}"
    )
    return rewritten_line, rewritten_entries, unresolved_entries


def _apply_import_path_corrections(
    *,
    file_map: Mapping[str, str],
    project_name: str,
    architect_context: Mapping[str, Any],
    phase: str,
) -> tuple[dict[str, str], dict[str, Any]]:
    # AI-ANCHOR: runtime-generator-import-path-correction: deterministic import
    # normalization maps architect-semantic module references onto generated local
    # module roots and surfaces unresolved references for bounded repair prompts.
    corrected_file_map: dict[str, str] = dict(file_map)
    module_aliases = _canonical_alias_map(architect_context)
    local_roots = _local_module_roots_from_file_map(
        file_map=corrected_file_map,
        project_name=project_name,
    )
    rewrites: list[dict[str, Any]] = []
    unresolved_references: list[dict[str, Any]] = []
    changed_paths: list[str] = []

    prefix = f"generator/src/{project_name}/"
    for path in sorted(corrected_file_map):
        normalized_path = path.replace("\\", "/")
        if not normalized_path.startswith(prefix) or not normalized_path.endswith(
            ".py"
        ):
            continue
        original_content = str(corrected_file_map[path])
        trailing_newline = original_content.endswith("\n")
        lines = original_content.splitlines()
        rewritten_lines: list[str] = []
        file_changed = False
        for line_index, line in enumerate(lines, start=1):
            rewritten_line, line_rewrites, line_unresolved = _rewrite_import_line(
                line=line,
                project_name=project_name,
                module_aliases=module_aliases,
                local_module_roots=local_roots,
            )
            if line_rewrites:
                for item in line_rewrites:
                    rewrites.append(
                        {
                            "path": normalized_path,
                            "line": line_index,
                            "from": item["from"],
                            "to": item["to"],
                        }
                    )
            if line_unresolved:
                for item in line_unresolved:
                    unresolved_references.append(
                        {
                            "path": normalized_path,
                            "line": line_index,
                            "module": item["module"],
                            "reason": item["reason"],
                        }
                    )
            if rewritten_line != line:
                file_changed = True
            rewritten_lines.append(rewritten_line)
        if not file_changed:
            continue
        updated_content = "\n".join(rewritten_lines)
        if trailing_newline:
            updated_content += "\n"
        corrected_file_map[path] = updated_content
        changed_paths.append(normalized_path)

    report = {
        "phase": phase,
        "valid_local_module_roots": sorted(local_roots),
        "module_aliases": dict(sorted(module_aliases.items())),
        "rewrites_applied": rewrites,
        "rewritten_paths": sorted(set(changed_paths)),
        "unresolved_import_references": unresolved_references,
    }
    return corrected_file_map, report


def _correction_feedback_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "phase": str(report.get("phase", "")),
        "rewrites_count": len(_as_list(report.get("rewrites_applied"))),
        "rewritten_paths_count": len(_as_list(report.get("rewritten_paths"))),
        "unresolved_import_references_count": len(
            _as_list(report.get("unresolved_import_references"))
        ),
        "unsupported_paths_found_count": len(
            _as_list(report.get("unsupported_paths_found"))
        ),
        "unresolved_paths_count": len(_as_list(report.get("unresolved_paths"))),
        "path_rewrites_applied_count": len(
            _as_list(report.get("path_rewrites_applied"))
        ),
        "path_conflicts_count": len(_as_list(report.get("path_conflicts"))),
    }


def _artifact_relative(path: Path, artifact_root: Path) -> str:
    try:
        return path.relative_to(artifact_root).as_posix()
    except ValueError:
        return path.as_posix()


def _static_finding(
    *,
    severity: str,
    code: str,
    message: str,
    path: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "severity": severity,
        "code": code,
        "message": message,
        "source": "generator_static_checks",
    }
    if path is not None and path.strip():
        payload["evidence_refs"] = [path]
    return payload


def _module_exists(package_root: Path, module_parts: list[str]) -> bool:
    if not module_parts:
        return (package_root / "__init__.py").exists()
    module_file = package_root.joinpath(*module_parts).with_suffix(".py")
    module_package = package_root.joinpath(*module_parts) / "__init__.py"
    return module_file.exists() or module_package.exists()


def _package_context_parts(package_root: Path, file_path: Path) -> list[str]:
    relative = file_path.relative_to(package_root)
    if str(relative.parent) == ".":
        return []
    return list(relative.parent.parts)


def _assigned_names_from_target(target: ast.AST) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for item in target.elts:
            names.update(_assigned_names_from_target(item))
        return names
    return set()


def _module_key_for_file(package_root: Path, file_path: Path) -> tuple[str, ...]:
    relative = file_path.relative_to(package_root)
    stem_parts = list(relative.with_suffix("").parts)
    if stem_parts and stem_parts[-1] == "__init__":
        stem_parts = stem_parts[:-1]
    return tuple(stem_parts)


def _module_exports(module_ast: ast.AST) -> tuple[set[str], bool]:
    exported: set[str] = set()
    has_dynamic_getattr = False
    body = module_ast.body if isinstance(module_ast, ast.Module) else []
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            exported.add(node.name)
            if node.name == "__getattr__":
                has_dynamic_getattr = True
            continue
        if isinstance(node, ast.ClassDef):
            exported.add(node.name)
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                alias_name = str(alias.asname or alias.name).strip()
                if alias_name:
                    exported.add(alias_name.split(".")[0])
            continue
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    continue
                alias_name = str(alias.asname or alias.name).strip()
                if alias_name:
                    exported.add(alias_name)
            continue
        if isinstance(node, ast.Assign):
            for target in node.targets:
                exported.update(_assigned_names_from_target(target))
            continue
        if isinstance(node, ast.AnnAssign):
            exported.update(_assigned_names_from_target(node.target))
            continue
    return exported, has_dynamic_getattr


def _local_module_export_index(
    *,
    package_root: Path,
    parsed_modules: Mapping[Path, ast.AST],
) -> tuple[dict[tuple[str, ...], set[str]], set[tuple[str, ...]]]:
    exports_by_module: dict[tuple[str, ...], set[str]] = {}
    dynamic_getattr_modules: set[tuple[str, ...]] = set()
    for file_path, module_ast in parsed_modules.items():
        module_key = _module_key_for_file(package_root, file_path)
        exported, has_dynamic_getattr = _module_exports(module_ast)
        exports_by_module[module_key] = exported
        if has_dynamic_getattr:
            dynamic_getattr_modules.add(module_key)
    return exports_by_module, dynamic_getattr_modules


def _local_import_findings(
    *,
    artifact_root: Path,
    package_root: Path,
    project_name: str,
    parsed_modules: Mapping[Path, ast.AST],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    # AI-ANCHOR: runtime-generator-local-import-sanity: keep unresolved local
    # module imports fatal, but treat unresolved local symbol checks as advisory
    # to avoid brittle false failures in phase-2 generation experiments.
    fatal_findings: list[dict[str, Any]] = []
    advisory_findings: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    (
        exports_by_module,
        dynamic_getattr_modules,
    ) = _local_module_export_index(
        package_root=package_root,
        parsed_modules=parsed_modules,
    )
    for file_path, module_ast in sorted(
        parsed_modules.items(), key=lambda item: item[0].as_posix()
    ):
        file_ref = _artifact_relative(file_path, artifact_root)
        package_context = _package_context_parts(package_root, file_path)
        for node in ast.walk(module_ast):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported = str(alias.name)
                    if imported == project_name:
                        target_parts: list[str] = []
                    elif imported.startswith(f"{project_name}."):
                        target_parts = imported.split(".")[1:]
                    else:
                        continue
                    if _module_exists(package_root, target_parts):
                        continue
                    key = ("GENERATOR_LOCAL_IMPORT_UNRESOLVED", file_ref, imported)
                    if key in seen:
                        continue
                    seen.add(key)
                    fatal_findings.append(
                        _static_finding(
                            severity="error",
                            code="GENERATOR_LOCAL_IMPORT_UNRESOLVED",
                            message=(
                                f"Import '{imported}' does not map to a generated local module."
                            ),
                            path=file_ref,
                        )
                    )
            if not isinstance(node, ast.ImportFrom):
                continue
            module_name = str(node.module or "")
            lookup_display = module_name
            target_parts: list[str] | None = None
            if node.level > 0 and module_name:
                trim = max(0, node.level - 1)
                lookup_display = "." * node.level + module_name
                if trim > len(package_context):
                    key = (
                        "GENERATOR_LOCAL_IMPORT_UNRESOLVED",
                        file_ref,
                        lookup_display,
                    )
                    if key not in seen:
                        seen.add(key)
                        fatal_findings.append(
                            _static_finding(
                                severity="error",
                                code="GENERATOR_LOCAL_IMPORT_UNRESOLVED",
                                message=(
                                    f"Relative import '{'.' * node.level}{module_name}' climbs above package root."
                                ),
                                path=file_ref,
                            )
                        )
                    continue
                parent_parts = (
                    package_context
                    if trim == 0
                    else package_context[: len(package_context) - trim]
                )
                target_parts = parent_parts + [
                    segment for segment in module_name.split(".") if segment
                ]
            if node.level == 0 and module_name:
                if module_name == project_name:
                    target_parts = []
                elif module_name.startswith(f"{project_name}."):
                    target_parts = module_name.split(".")[1:]
                else:
                    continue
            if target_parts is None:
                continue
            if not _module_exists(package_root, target_parts):
                key = (
                    "GENERATOR_LOCAL_IMPORT_UNRESOLVED",
                    file_ref,
                    lookup_display,
                )
                if key in seen:
                    continue
                seen.add(key)
                fatal_findings.append(
                    _static_finding(
                        severity="error",
                        code="GENERATOR_LOCAL_IMPORT_UNRESOLVED",
                        message=(
                            f"Import-from '{lookup_display}' does not map to a generated local module."
                        ),
                        path=file_ref,
                    )
                )
                continue
            if any(alias.name == "*" for alias in node.names):
                continue
            target_key = tuple(target_parts)
            if target_key in dynamic_getattr_modules:
                continue
            exported_names = exports_by_module.get(target_key)
            if exported_names is None:
                continue
            for alias in node.names:
                imported_name = str(alias.name).strip()
                if not imported_name:
                    continue
                if imported_name in exported_names:
                    continue
                if _module_exists(package_root, [*target_parts, imported_name]):
                    continue
                key = (
                    "GENERATOR_LOCAL_SYMBOL_UNRESOLVED",
                    file_ref,
                    f"{lookup_display}:{imported_name}",
                )
                if key in seen:
                    continue
                seen.add(key)
                advisory_findings.append(
                    _static_finding(
                        severity="warning",
                        code="GENERATOR_LOCAL_SYMBOL_UNRESOLVED",
                        message=(
                            f"Import-from '{lookup_display}' requests symbol '{imported_name}' "
                            "that is not defined in generated local sources."
                        ),
                        path=file_ref,
                    )
                )
    return fatal_findings, advisory_findings


def _stdlib_module_roots() -> set[str]:
    stdlib = set(getattr(sys, "stdlib_module_names", set()))
    stdlib.update(sys.builtin_module_names)
    stdlib.add("__future__")
    return stdlib


def _looks_like_bare_local_import(
    *,
    package_root: Path,
    package_context: list[str],
    import_root: str,
) -> bool:
    return _module_exists(package_root, [import_root]) or bool(
        package_context
        and _module_exists(package_root, [*package_context, import_root])
    )


def _import_hygiene_findings(
    *,
    artifact_root: Path,
    package_root: Path,
    project_name: str,
    parsed_modules: Mapping[Path, ast.AST],
) -> tuple[list[dict[str, Any]], list[str]]:
    # AI-ANCHOR: runtime-generator-import-hygiene: fail fast on bare local
    # imports and undeclared third-party dependencies so the bounded repair loop
    # sees the same package/runtime contract that the tester later enforces.
    fatal_findings: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    allowed_external_roots = _stdlib_module_roots() | set(ALLOWED_RUNTIME_IMPORT_ROOTS)
    for file_path, module_ast in sorted(
        parsed_modules.items(), key=lambda item: item[0].as_posix()
    ):
        file_ref = _artifact_relative(file_path, artifact_root)
        package_context = _package_context_parts(package_root, file_path)
        for node in ast.walk(module_ast):
            imported_modules: list[str] = []
            if isinstance(node, ast.Import):
                imported_modules = [
                    str(alias.name).strip()
                    for alias in node.names
                    if str(alias.name).strip()
                ]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported_modules = [str(node.module).strip()]
            else:
                continue
            for imported in imported_modules:
                if imported == project_name or imported.startswith(f"{project_name}."):
                    continue
                import_root = imported.split(".")[0]
                if _looks_like_bare_local_import(
                    package_root=package_root,
                    package_context=package_context,
                    import_root=import_root,
                ):
                    key = ("GENERATOR_LOCAL_IMPORT_BARE", file_ref, imported)
                    if key in seen:
                        continue
                    seen.add(key)
                    fatal_findings.append(
                        _static_finding(
                            severity="error",
                            code="GENERATOR_LOCAL_IMPORT_BARE",
                            message=(
                                f"Import '{imported}' uses a bare local module reference. "
                                "Use a package-qualified or explicit relative import."
                            ),
                            path=file_ref,
                        )
                    )
                    continue
                if import_root in allowed_external_roots:
                    continue
                key = ("GENERATOR_THIRD_PARTY_IMPORT_UNDECLARED", file_ref, import_root)
                if key in seen:
                    continue
                seen.add(key)
                fatal_findings.append(
                    _static_finding(
                        severity="error",
                        code="GENERATOR_THIRD_PARTY_IMPORT_UNDECLARED",
                        message=(
                            f"Import '{imported}' references undeclared third-party dependency "
                            f"root '{import_root}'."
                        ),
                        path=file_ref,
                    )
                )
    return fatal_findings, sorted(ALLOWED_RUNTIME_IMPORT_ROOTS)


def _runtime_entrypoint_contract_failure_message(
    contract_payload: Mapping[str, Any],
) -> str:
    failure_parts: list[str] = []
    if not bool(contract_payload.get("config_exists")):
        failure_parts.append("required config file is missing")
    import_check = _as_mapping(contract_payload.get("import_check"))
    if not bool(import_check.get("passed")):
        import_error = str(import_check.get("error", "")).strip()
        if import_error:
            failure_parts.append(f"import probe failed: {import_error}")
    dry_run_check = _as_mapping(contract_payload.get("dry_run_check"))
    if bool(dry_run_check.get("timed_out")):
        failure_parts.append("dry-run command timed out")
    else:
        exit_code = dry_run_check.get("exit_code")
        if exit_code not in (None, 0):
            stderr_excerpt = str(dry_run_check.get("stderr_excerpt", "")).strip()
            stdout_excerpt = str(dry_run_check.get("stdout_excerpt", "")).strip()
            failure_parts.append(
                f"dry-run exited with code {exit_code}: "
                f"{stderr_excerpt or stdout_excerpt or 'no output captured'}"
            )
    return bounded_log("; ".join(failure_parts), max_chars=2000)


def _metric_values_from_config(config_payload: Mapping[str, Any]) -> list[str]:
    values: list[str] = []
    seen: set[str] = set()
    eval_block = _as_mapping(config_payload.get("eval"))
    quality_block = _as_mapping(config_payload.get("quality"))
    for candidate in (
        _as_list(eval_block.get("metrics")),
        _as_list(quality_block.get("metrics")),
        _as_list(config_payload.get("metrics")),
    ):
        for value in candidate:
            text = str(value).strip().lower()
            if not _non_empty_text(text):
                continue
            if text in seen:
                continue
            seen.add(text)
            values.append(text)
    return values


def _effective_task_type_from_config(config_payload: Mapping[str, Any]) -> str:
    task = _as_mapping(config_payload.get("task"))
    pipeline = _as_mapping(config_payload.get("pipeline"))
    model = _as_mapping(config_payload.get("model"))
    for candidate in (
        config_payload.get("task_type"),
        task.get("type"),
        pipeline.get("task_type"),
        model.get("type"),
        pipeline.get("model_family"),
    ):
        normalized = _normalize_task_type(candidate)
        if normalized:
            return normalized
    for metric in _metric_values_from_config(config_payload):
        normalized = _normalize_task_type(metric)
        if normalized:
            return normalized
    return ""


def _intent_preflight_findings(
    *,
    artifact_root: Path,
    package_root: Path,
    normalized_spec: Mapping[str, Any],
    python_files: list[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    # AI-ANCHOR: runtime-generator-intent-preflight: run deterministic
    # pre-tester intent checks (eval/config/metric/shallow markers) inside the
    # generator static-check phase so bounded structural repair can target these
    # failures before tester executes.
    fatal_findings: list[dict[str, Any]] = []
    advisory_findings: list[dict[str, Any]] = []
    config_path = artifact_root / "generator" / "configs" / "default.yaml"
    config_ref = _artifact_relative(config_path, artifact_root)
    config_payload = _load_yaml(config_path) if config_path.exists() else None
    if config_payload is None:
        config_payload = {}

    source_by_path: dict[str, str] = {}
    for file_path in python_files:
        file_ref = _artifact_relative(file_path, artifact_root)
        try:
            source_by_path[file_ref] = file_path.read_text(encoding="utf-8").lower()
        except OSError:
            continue
    source_corpus = "\n".join(source_by_path.values())
    require_eval_signal, minimum_metric_count = _spec_eval_expectations(normalized_spec)
    spec_eval_block = _as_mapping(normalized_spec.get("eval"))
    spec_eval_explicitly_disabled = spec_eval_block.get("enabled") is False
    if spec_eval_explicitly_disabled and minimum_metric_count <= 0:
        require_eval_signal = False
    expected_metric_values = _spec_expected_metric_values(normalized_spec)
    expected_modalities = _spec_expected_modalities(normalized_spec)
    expected_task_type = _spec_expected_task_type(normalized_spec)
    observed_task_type = _effective_task_type_from_config(config_payload)
    config_metrics = _metric_values_from_config(config_payload)
    eval_block = _as_mapping(config_payload.get("eval"))
    eval_enabled = (
        True if "enabled" not in eval_block else eval_block.get("enabled") is not False
    )

    marker_hits: list[dict[str, str]] = []
    for marker in _INTENT_DISALLOWED_SHALLOW_MARKERS:
        for path, source_text in sorted(source_by_path.items()):
            if marker in source_text:
                marker_hits.append({"path": path, "marker": marker})
                break
    if marker_hits:
        first_hit = marker_hits[0]
        fatal_findings.append(
            _static_finding(
                severity="error",
                code="GENERATOR_INTENT_SHALLOW_EVAL_MARKER",
                message=(
                    "Generated sources include mock/simulated evaluation markers; "
                    f"first hit '{first_hit['marker']}' in {first_hit['path']}."
                ),
                path=first_hit["path"],
            )
        )

    if require_eval_signal:
        if eval_block and not eval_enabled and not spec_eval_explicitly_disabled:
            fatal_findings.append(
                _static_finding(
                    severity="error",
                    code="GENERATOR_INTENT_EVAL_DISABLED",
                    message="Config eval.enabled cannot be false when evaluation is required.",
                    path=config_ref,
                )
            )
        if (
            "def evaluate" not in source_corpus
            and "evaluate(" not in source_corpus
            and "def eval" not in source_corpus
        ):
            eval_path = _artifact_relative(package_root / "eval.py", artifact_root)
            fatal_findings.append(
                _static_finding(
                    severity="error",
                    code="GENERATOR_INTENT_EVAL_HOOK_MISSING",
                    message=(
                        "Evaluation-required spec has no deterministic evaluate/eval "
                        "execution signal in generated sources."
                    ),
                    path=eval_path
                    if (package_root / "eval.py").exists()
                    else config_ref,
                )
            )
        if minimum_metric_count > 0 and not eval_block:
            fatal_findings.append(
                _static_finding(
                    severity="error",
                    code="GENERATOR_INTENT_EVAL_SECTION_MISSING",
                    message=(
                        "Config must define an eval section when spec metrics require evaluation."
                    ),
                    path=config_ref,
                )
            )

    if minimum_metric_count > 0 and len(config_metrics) < minimum_metric_count:
        fatal_findings.append(
            _static_finding(
                severity="error",
                code="GENERATOR_INTENT_METRIC_SIGNAL_MISSING",
                message=(
                    "Config declares fewer non-placeholder metrics than required by spec."
                ),
                path=config_ref,
            )
        )

    if expected_metric_values and not any(
        metric in config_metrics for metric in expected_metric_values
    ):
        fatal_findings.append(
            _static_finding(
                severity="error",
                code="GENERATOR_INTENT_EXPECTED_METRIC_MISSING",
                message=("Expected spec metric names are absent from config metrics."),
                path=config_ref,
            )
        )

    if (
        expected_task_type
        and observed_task_type
        and observed_task_type != expected_task_type
    ):
        fatal_findings.append(
            _static_finding(
                severity="error",
                code="GENERATOR_INTENT_TASK_TYPE_MISMATCH",
                message=(
                    "Config/task signals resolve to a task family that mismatches the spec task type."
                ),
                path=config_ref,
            )
        )
    elif expected_task_type and not observed_task_type:
        advisory_findings.append(
            _static_finding(
                severity="warning",
                code="GENERATOR_INTENT_TASK_TYPE_SIGNAL_WEAK",
                message="Task-family signal is weak in config/task metadata.",
                path=config_ref,
            )
        )

    if "video" in expected_modalities:
        video_tokens = ("video", "frame", "clip", "sequence", "temporal")
        if not any(token in source_corpus for token in video_tokens):
            eval_path = _artifact_relative(package_root / "pipeline.py", artifact_root)
            fatal_findings.append(
                _static_finding(
                    severity="error",
                    code="GENERATOR_INTENT_VIDEO_SIGNAL_MISSING",
                    message=(
                        "Video modality tasks must expose video/frame/clip processing intent."
                    ),
                    path=eval_path
                    if (package_root / "pipeline.py").exists()
                    else config_ref,
                )
            )

    if "point-cloud" in expected_modalities:
        point_cloud_tokens = ("point", "pointcloud", "point_cloud", "lidar", "bev", "voxel", "scan")
        if not any(token in source_corpus for token in point_cloud_tokens):
            eval_path = _artifact_relative(package_root / "pipeline.py", artifact_root)
            fatal_findings.append(
                _static_finding(
                    severity="error",
                    code="GENERATOR_INTENT_POINT_CLOUD_SIGNAL_MISSING",
                    message=(
                        "Point-cloud modality tasks must expose LiDAR/scan processing intent."
                    ),
                    path=eval_path
                    if (package_root / "pipeline.py").exists()
                    else config_ref,
                )
            )

    eval_report_required = _spec_requires_eval_report_path(normalized_spec)
    eval_report_signal_present = any(
        _non_empty_text(value)
        for value in (
            eval_block.get("report_path"),
            eval_block.get("output_path"),
            eval_block.get("results_path"),
            eval_block.get("predictions_path"),
            eval_block.get("metrics_path"),
            config_payload.get("evaluation_report_path"),
            config_payload.get("report_path"),
        )
    )
    if eval_report_required and not eval_report_signal_present:
        fatal_findings.append(
            _static_finding(
                severity="error",
                code="GENERATOR_INTENT_EVAL_REPORT_PATH_MISSING",
                message=(
                    "Spec requires evaluation report deliverables but config has no report/output path signal."
                ),
                path=config_ref,
            )
        )

    expected_metric_tokens = sorted(
        {
            token
            for metric in expected_metric_values
            for token in _tokenize(metric)
            if len(token) > 2 and token not in _INTENT_GENERIC_METRIC_TOKENS
        }
    )
    if expected_metric_tokens and not any(
        token in source_corpus for token in expected_metric_tokens
    ):
        advisory_findings.append(
            _static_finding(
                severity="warning",
                code="GENERATOR_INTENT_METRIC_TOKEN_WEAK",
                message=(
                    "Evaluation code does not reference expected metric tokens from spec."
                ),
                path=_artifact_relative(package_root / "eval.py", artifact_root),
            )
        )

    summary = {
        "config_path": config_ref,
        "config_loaded": bool(config_payload),
        "require_eval_signal": require_eval_signal,
        "minimum_metric_count": minimum_metric_count,
        "expected_metric_values": expected_metric_values,
        "config_metric_values": config_metrics,
        "expected_task_type": expected_task_type,
        "observed_task_type": observed_task_type,
        "expected_modalities": expected_modalities,
        "eval_report_required": eval_report_required,
        "eval_report_signal_present": eval_report_signal_present,
        "shallow_marker_hits": marker_hits,
        "expected_metric_tokens": expected_metric_tokens,
    }
    return fatal_findings, advisory_findings, summary


def _run_static_checks(
    *,
    artifact_root: Path,
    project_name: str,
    normalized_spec: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    generator_src_root = artifact_root / "generator" / "src"
    package_root = generator_src_root / project_name
    main_path = package_root / "main.py"
    python_files = (
        sorted(path for path in package_root.rglob("*.py") if path.is_file())
        if package_root.exists()
        else []
    )

    fatal_findings: list[dict[str, Any]] = []
    advisory_findings: list[dict[str, Any]] = []
    parsed_modules: dict[Path, ast.AST] = {}
    local_module_root_names = sorted(local_module_roots(package_root))
    if not main_path.exists():
        fatal_findings.append(
            _static_finding(
                severity="error",
                code="GENERATOR_ENTRYPOINT_MISSING",
                message=f"required entrypoint missing: {_artifact_relative(main_path, artifact_root)}",
                path=_artifact_relative(main_path, artifact_root),
            )
        )

    for file_path in python_files:
        file_ref = _artifact_relative(file_path, artifact_root)
        source = file_path.read_text(encoding="utf-8")
        try:
            parsed_modules[file_path] = ast.parse(source, filename=str(file_path))
        except SyntaxError as exc:
            fatal_findings.append(
                _static_finding(
                    severity="error",
                    code="GENERATOR_PYTHON_SYNTAX_INVALID",
                    message=(
                        f"syntax error in {file_ref}: {exc.msg} (line {exc.lineno}, col {exc.offset})"
                    ),
                    path=file_ref,
                )
            )

    (
        local_import_fatal_findings,
        local_import_advisory_findings,
    ) = _local_import_findings(
        artifact_root=artifact_root,
        package_root=package_root,
        project_name=project_name,
        parsed_modules=parsed_modules,
    )
    fatal_findings.extend(local_import_fatal_findings)
    advisory_findings.extend(local_import_advisory_findings)
    (
        import_hygiene_fatal_findings,
        allowed_runtime_import_roots,
    ) = _import_hygiene_findings(
        artifact_root=artifact_root,
        package_root=package_root,
        project_name=project_name,
        parsed_modules=parsed_modules,
    )
    fatal_findings.extend(import_hygiene_fatal_findings)
    (
        intent_preflight_fatal_findings,
        intent_preflight_advisory_findings,
        intent_preflight_summary,
    ) = _intent_preflight_findings(
        artifact_root=artifact_root,
        package_root=package_root,
        normalized_spec=normalized_spec,
        python_files=python_files,
    )
    fatal_findings.extend(intent_preflight_fatal_findings)
    advisory_findings.extend(intent_preflight_advisory_findings)

    dry_run_signal_detected = False
    if main_path.exists():
        main_text = main_path.read_text(encoding="utf-8")
        lowered_main = main_text.lower()
        dry_run_signal_detected = (
            "--dry-run" in lowered_main or "dry_run" in lowered_main
        )
        if not dry_run_signal_detected:
            advisory_findings.append(
                _static_finding(
                    severity="warning",
                    code="GENERATOR_DRY_RUN_SIGNAL_WEAK",
                    message="main.py does not show a clear '--dry-run' handling signal.",
                    path=_artifact_relative(main_path, artifact_root),
                )
            )

    generator_importable = False
    generator_import_error = ""
    runtime_contract_status = "not_run"
    runtime_contract_dry_run_exit_code: int | None = None
    runtime_contract_failure_excerpt = ""
    if main_path.exists():
        runtime_contract_payload = run_runtime_entrypoint_contract(
            artifact_root=artifact_root,
            project_src=generator_src_root,
            project_name=project_name,
            local_module_roots=local_module_root_names,
        )
        runtime_contract_status = str(runtime_contract_payload.get("status", "failed"))
        import_check = _as_mapping(runtime_contract_payload.get("import_check"))
        dry_run_check = _as_mapping(runtime_contract_payload.get("dry_run_check"))
        generator_importable = bool(import_check.get("passed"))
        generator_import_error = str(import_check.get("error", "")).strip()
        runtime_contract_dry_run_exit_code = dry_run_check.get("exit_code")
        runtime_contract_failure_excerpt = _runtime_entrypoint_contract_failure_message(
            runtime_contract_payload
        )
    if main_path.exists() and not generator_importable and generator_import_error:
        fatal_findings.append(
            _static_finding(
                severity="error",
                code="GENERATOR_ENTRYPOINT_IMPORT_FAILED",
                message=(
                    "generated main module failed import probe: "
                    f"{generator_import_error}"
                ),
                path=_artifact_relative(main_path, artifact_root),
            )
        )
    if main_path.exists() and runtime_contract_status != "passed":
        fatal_findings.append(
            _static_finding(
                severity="error",
                code="GENERATOR_RUNTIME_ENTRYPOINT_CONTRACT_FAILED",
                message=(
                    "generated main module failed the required dry-run/config "
                    f"runtime contract: {runtime_contract_failure_excerpt or 'unknown error'}"
                ),
                path=_artifact_relative(main_path, artifact_root),
            )
        )

    pipeline = _as_mapping(normalized_spec.get("pipeline"))
    spec_model_family = str(pipeline.get("model_family", "")).strip().lower()
    model_family_drift_signal = False
    if spec_model_family:
        model_hints: dict[str, set[str]] = {
            "yolo": {"yolo"},
            "unet": {"unet"},
            "resnet": {"resnet"},
            "vit": {"vit", "vision transformer", "transformer"},
            "transformer": {"transformer", "vit"},
            "maskrcnn": {"maskrcnn", "mask r-cnn"},
            "fasterrcnn": {"fasterrcnn", "faster r-cnn"},
            "detr": {"detr"},
        }
        expected_tokens: set[str] = set()
        for family_key, hints in sorted(model_hints.items()):
            if family_key in spec_model_family:
                expected_tokens.update(hints)
        if not expected_tokens:
            expected_tokens.add(spec_model_family.replace("_", " ").replace("-", " "))

        observed_text = "\n".join(
            path.read_text(encoding="utf-8").lower() for path in python_files
        )
        if expected_tokens and not any(
            token.lower() in observed_text for token in sorted(expected_tokens)
        ):
            model_family_drift_signal = True
            advisory_findings.append(
                _static_finding(
                    severity="warning",
                    code="GENERATOR_MODEL_FAMILY_DRIFT_HEURISTIC",
                    message=(
                        f"Spec pipeline.model_family='{spec_model_family}' has no strong token hint in generated sources."
                    ),
                    path=None,
                )
            )

    # AI-ANCHOR: runtime-generator-static-checks: deterministic post-write checks capture fatal syntax/entrypoint failures and advisory drift/import signals for downstream analysis.
    static_checks = {
        "project_name": project_name,
        "package_root": _artifact_relative(package_root, artifact_root),
        "required_entrypoint_present": main_path.exists(),
        "local_module_roots": local_module_root_names,
        "allowed_runtime_import_roots": sorted(allowed_runtime_import_roots),
        "generator_importable": generator_importable,
        "generator_import_error_excerpt": (
            bounded_log(generator_import_error, max_chars=1000)
            if generator_import_error
            else ""
        ),
        "runtime_entrypoint_contract_status": runtime_contract_status,
        "runtime_entrypoint_dry_run_exit_code": runtime_contract_dry_run_exit_code,
        "runtime_entrypoint_contract_failure_excerpt": runtime_contract_failure_excerpt,
        "dry_run_signal_detected": dry_run_signal_detected,
        "spec_model_family": spec_model_family,
        "model_family_drift_signal": model_family_drift_signal,
        "python_files_checked": [
            _artifact_relative(path, artifact_root) for path in python_files
        ],
        "fatal_findings_count": len(fatal_findings),
        "advisory_findings_count": len(advisory_findings),
        "local_import_fatal_findings_count": len(local_import_fatal_findings),
        "local_import_advisory_findings_count": len(local_import_advisory_findings),
        "import_hygiene_fatal_findings_count": len(import_hygiene_fatal_findings),
        "bare_local_import_fatal_findings_count": sum(
            1
            for item in import_hygiene_fatal_findings
            if item.get("code") == "GENERATOR_LOCAL_IMPORT_BARE"
        ),
        "third_party_import_fatal_findings_count": sum(
            1
            for item in import_hygiene_fatal_findings
            if item.get("code") == "GENERATOR_THIRD_PARTY_IMPORT_UNDECLARED"
        ),
        "intent_preflight_fatal_findings_count": len(intent_preflight_fatal_findings),
        "intent_preflight_advisory_findings_count": len(
            intent_preflight_advisory_findings
        ),
        "intent_preflight_summary": intent_preflight_summary,
        "syntax_valid": not any(
            item.get("code") == "GENERATOR_PYTHON_SYNTAX_INVALID"
            for item in fatal_findings
        ),
    }
    return static_checks, fatal_findings, advisory_findings


def _disabled_static_checks_payload(
    *,
    artifact_root: Path,
    project_name: str,
    normalized_spec: Mapping[str, Any],
) -> dict[str, Any]:
    package_root = artifact_root / "generator" / "src" / project_name
    python_files = (
        sorted(path for path in package_root.rglob("*.py") if path.is_file())
        if package_root.exists()
        else []
    )
    pipeline = _as_mapping(normalized_spec.get("pipeline"))
    # AI-ANCHOR: runtime-generator-static-preflight-ablation: preserve one
    # deterministic audit artifact when generator static preflight is disabled
    # so manifests and run-outcome logic can distinguish "skipped" from missing.
    return {
        "project_name": project_name,
        "package_root": _artifact_relative(package_root, artifact_root),
        "enabled": False,
        "generator_static_preflight_enabled": False,
        "skipped_by_mechanism_switch": True,
        "skip_reason": "generator_static_preflight_enabled=false",
        "required_entrypoint_present": (
            artifact_root / "generator" / "src" / project_name / "main.py"
        ).exists(),
        "local_module_roots": sorted(local_module_roots(package_root)),
        "allowed_runtime_import_roots": [],
        "generator_importable": False,
        "generator_import_error_excerpt": "",
        "runtime_entrypoint_contract_status": "skipped_by_mechanism_switch",
        "runtime_entrypoint_dry_run_exit_code": None,
        "runtime_entrypoint_contract_failure_excerpt": "",
        "dry_run_signal_detected": False,
        "spec_model_family": str(pipeline.get("model_family", "")).strip().lower(),
        "model_family_drift_signal": False,
        "python_files_checked": [
            _artifact_relative(path, artifact_root) for path in python_files
        ],
        "fatal_findings_count": 0,
        "advisory_findings_count": 0,
        "local_import_fatal_findings_count": 0,
        "local_import_advisory_findings_count": 0,
        "import_hygiene_fatal_findings_count": 0,
        "bare_local_import_fatal_findings_count": 0,
        "third_party_import_fatal_findings_count": 0,
        "intent_preflight_fatal_findings_count": 0,
        "intent_preflight_advisory_findings_count": 0,
        "intent_preflight_summary": {},
        "syntax_valid": None,
        "final_integration_validate_passed": False,
    }


def _integration_validate(artifact_root: Path, project_name: str) -> None:
    project_src = artifact_root / "generator" / "src"
    package_root = project_src / project_name
    runtime_contract_payload = run_runtime_entrypoint_contract(
        artifact_root=artifact_root,
        project_src=project_src,
        project_name=project_name,
        local_module_roots=sorted(local_module_roots(package_root)),
    )
    if str(runtime_contract_payload.get("status", "failed")) == "passed":
        return
    failure_excerpt = _runtime_entrypoint_contract_failure_message(
        runtime_contract_payload
    )
    raise IntegrationFailure(
        "generated runtime entrypoint contract failed: "
        f"{failure_excerpt or 'unknown error'}"
    )


# AI-ANCHOR: runtime-role: generator is LLM-driven with schema-validated file emission and path safety checks.
class GeneratorRole:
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
        architect_context: Mapping[str, Any],
        artifact_root: Path,
        call_index: int = 1,
        messages_override: list[dict[str, str]] | None = None,
        compatibility_scaffold_enabled: bool = True,
        architect_contract_guidance_enabled: bool = True,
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
                        architect_context=architect_context,
                        compatibility_scaffold_enabled=compatibility_scaffold_enabled,
                        architect_contract_guidance_enabled=architect_contract_guidance_enabled,
                    )
                ),
                metadata={
                    "role": "generator",
                    "run_id": run_id,
                    "task_id": task_id,
                    "attempt_index": attempt_index,
                    "call_index": call_index,
                    "response_format": {"type": "json_object"},
                },
            )
        except LLMClientError as exc:
            raise llm_call_failure_from_client_error(
                role="generator",
                artifact_root=artifact_root,
                attempt_index=attempt_index,
                call_index=call_index,
                exc=exc,
            ) from exc
        transcript_path = write_llm_transcript_artifact(
            artifact_root,
            role="generator",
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
        mechanism_switches: Mapping[str, Any] | None = None,
    ) -> RoleResult:
        del (
            context,
            max_retries,
            context_keys,
            round_index,
            incoming_handoff,
            spec_version,
        )
        project_name = _project_name(task_id, normalized_spec)
        resolved_mechanism_switches = _as_mapping(mechanism_switches)
        compatibility_scaffold_enabled = _coerce_bool(
            resolved_mechanism_switches.get("compatibility_scaffold_enabled"),
            default=True,
        )
        generator_static_preflight_enabled = _coerce_bool(
            resolved_mechanism_switches.get("generator_static_preflight_enabled"),
            default=True,
        )
        architect_contract_guidance_enabled = _coerce_bool(
            resolved_mechanism_switches.get("architect_contract_guidance_enabled"),
            default=True,
        )
        structural_repair_enabled = _coerce_bool(
            resolved_mechanism_switches.get("structural_repair_enabled"),
            default=True,
        )
        effective_prompt = (
            prompt
            if architect_contract_guidance_enabled
            else _strip_architect_prompt_lines(prompt)
        )
        if architect_contract_guidance_enabled:
            architect_context = _load_architect_context(artifact_root)
            include_train = bool(architect_context["include_train"])
        else:
            include_train = _spec_requires_train_module(normalized_spec)
            architect_context = {"include_train": include_train}
        architect_guidance_context = _generator_architect_guidance_context(
            architect_context,
            enabled=architect_contract_guidance_enabled,
        )

        llm_response, transcript_path = self._call_llm(
            run_id=run_id,
            task_id=task_id,
            prompt=effective_prompt,
            attempt_index=attempt_index,
            project_name=project_name,
            include_train=include_train,
            architect_context=architect_guidance_context,
            artifact_root=artifact_root,
            compatibility_scaffold_enabled=compatibility_scaffold_enabled,
            architect_contract_guidance_enabled=architect_contract_guidance_enabled,
        )
        llm_calls: list[LLMResponse] = [llm_response]
        llm_transcripts = [transcript_path]
        initial_response_had_fences = _strip_outer_markdown_fence(llm_response.text)[1]
        initial_parse_error = ""
        json_repair_attempted = False
        json_repair_succeeded = False
        tolerant_json_object_recovery_used = False
        parsed_project_name = project_name
        llm_reported_project_names: set[str] = set()
        llm_project_name_mismatch_detected = False
        ignored_scaffold_paths_set: set[str] = set()

        try:
            reported_project_name, file_map, _, parse_recovery_used = (
                _parse_generation_payload(
                    llm_response.text,
                    fallback_project_name=project_name,
                )
            )
            llm_reported_project_names.add(reported_project_name)
            if reported_project_name != project_name:
                llm_project_name_mismatch_detected = True
            tolerant_json_object_recovery_used = parse_recovery_used
        except LLMOutputSchemaInvalid as exc:
            initial_parse_error = str(exc)
            # AI-ANCHOR: runtime-generator-json-repair: perform exactly one structured retry for malformed generator JSON without semantic rewriting.
            json_repair_attempted = True
            repair_messages = _build_json_repair_messages(
                malformed_response=llm_response.text,
                parse_error=initial_parse_error,
            )
            try:
                repair_response, repair_transcript = self._call_llm(
                    run_id=run_id,
                    task_id=task_id,
                    prompt=effective_prompt,
                    attempt_index=attempt_index,
                    project_name=project_name,
                    include_train=include_train,
                    architect_context=architect_guidance_context,
                    artifact_root=artifact_root,
                    call_index=2,
                    messages_override=repair_messages,
                    compatibility_scaffold_enabled=compatibility_scaffold_enabled,
                    architect_contract_guidance_enabled=architect_contract_guidance_enabled,
                )
                llm_calls.append(repair_response)
                llm_transcripts.append(repair_transcript)
            except LLMCallFailure as repair_exc:
                usage = self._aggregate_llm_usage(llm_calls)
                finding = exception_to_finding(
                    repair_exc,
                    run_id=run_id,
                    evidence_refs=["roles/generator/llm_calls"],
                    source="generator",
                )
                return RoleResult(
                    role="generator",
                    summary=f"Generator JSON repair call failed for {task_id}.",
                    status="failed",
                    attempt_index=attempt_index,
                    attempt_count=attempt_index + 1,
                    started_at=None,
                    ended_at=None,
                    duration_ms=0.0,
                    log=bounded_log(str(repair_exc), max_chars=2000),
                    handoff_to=None,
                    artifacts=tuple(llm_transcripts),
                    contract_outputs=("implementation_artifacts", "config"),
                    notes=("generator JSON repair retry failed",),
                    metadata={
                        **usage,
                        "json_repair_attempted": True,
                        "json_repair_succeeded": False,
                        "initial_parse_error": initial_parse_error,
                        "initial_response_had_fences": initial_response_had_fences,
                        "tolerant_json_object_recovery_used": tolerant_json_object_recovery_used,
                        "llm_transcripts": llm_transcripts,
                        "findings": [finding],
                    },
                )
            try:
                reported_project_name, file_map, _, parse_recovery_used = (
                    _parse_generation_payload(
                        repair_response.text,
                        fallback_project_name=project_name,
                    )
                )
                llm_reported_project_names.add(reported_project_name)
                if reported_project_name != project_name:
                    llm_project_name_mismatch_detected = True
                tolerant_json_object_recovery_used = (
                    tolerant_json_object_recovery_used or parse_recovery_used
                )
                json_repair_succeeded = True
            except LLMOutputSchemaInvalid as repair_parse_exc:
                usage = self._aggregate_llm_usage(llm_calls)
                finding = exception_to_finding(
                    repair_parse_exc,
                    run_id=run_id,
                    evidence_refs=["roles/generator/llm_calls"],
                    source="generator",
                )
                return RoleResult(
                    role="generator",
                    summary=f"Generator output JSON remained invalid for {task_id}.",
                    status="failed",
                    attempt_index=attempt_index,
                    attempt_count=attempt_index + 1,
                    started_at=None,
                    ended_at=None,
                    duration_ms=0.0,
                    log=bounded_log(str(repair_parse_exc), max_chars=2000),
                    handoff_to=None,
                    artifacts=tuple(llm_transcripts),
                    contract_outputs=("implementation_artifacts", "config"),
                    notes=("generator JSON parse failed after one repair retry",),
                    metadata={
                        **usage,
                        "json_repair_attempted": True,
                        "json_repair_succeeded": False,
                        "initial_parse_error": initial_parse_error,
                        "initial_response_had_fences": initial_response_had_fences,
                        "tolerant_json_object_recovery_used": tolerant_json_object_recovery_used,
                        "llm_transcripts": llm_transcripts,
                        "findings": [finding],
                    },
                )

        _validate_generated_paths(file_map)
        scaffold_file_map = _templated_scaffold_files(
            parsed_project_name,
            normalized_spec=normalized_spec,
            compatibility_scaffold_enabled=compatibility_scaffold_enabled,
        )
        scaffold_owned_paths = set(scaffold_file_map.keys())
        file_map, dropped_scaffold_paths = _drop_scaffold_owned_paths(
            file_map=file_map,
            scaffold_owned_paths=scaffold_owned_paths,
        )
        ignored_scaffold_paths_set.update(dropped_scaffold_paths)

        llm_required_paths = _llm_required_files(
            parsed_project_name, include_train=include_train
        )
        missing_llm_paths = sorted(llm_required_paths - set(file_map.keys()))
        if missing_llm_paths:
            raise LLMMissingRequiredArtifacts(
                f"generator llm output missing required artifacts: {missing_llm_paths}"
            )
        merged_file_map: dict[str, str] = {
            **file_map,
            **scaffold_file_map,
        }
        required_paths = _required_files(
            parsed_project_name, include_train=include_train
        )
        missing_paths = sorted(required_paths - set(merged_file_map.keys()))
        if missing_paths:
            raise LLMMissingRequiredArtifacts(
                f"generator llm output missing required artifacts: {missing_paths}"
            )
        module_aliases = _canonical_alias_map(architect_guidance_context)
        correction_reports: list[dict[str, Any]] = []
        merged_file_map, initial_correction_report = _apply_import_path_corrections(
            file_map=merged_file_map,
            project_name=parsed_project_name,
            architect_context=architect_guidance_context,
            phase="initial_generation",
        )
        correction_reports.append(initial_correction_report)
        latest_correction_feedback: dict[str, Any] = _correction_feedback_summary(
            initial_correction_report
        )

        rendered_paths: list[str] = []
        for path in sorted(merged_file_map):
            rendered_paths.append(
                write_text_artifact(
                    artifact_root,
                    path,
                    merged_file_map[path],
                )
            )

        if generator_static_preflight_enabled:
            static_checks, fatal_findings, advisory_findings = _run_static_checks(
                artifact_root=artifact_root,
                project_name=parsed_project_name,
                normalized_spec=normalized_spec,
            )
        else:
            static_checks = _disabled_static_checks_payload(
                artifact_root=artifact_root,
                project_name=parsed_project_name,
                normalized_spec=normalized_spec,
            )
            fatal_findings = []
            advisory_findings = []
        initial_fatal_codes = sorted(
            {
                str(item.get("code", "GENERATOR_STATIC_CHECK_FAILED"))
                for item in fatal_findings
            }
        )
        structural_repair_triggered = bool(initial_fatal_codes)
        structural_repair_attempted = False
        structural_repair_succeeded = False
        structural_repair_error = ""
        structural_repair_attempt_count = 0
        structural_repair_path: str | None = None
        max_structural_repair_passes = 2
        repair_blocked_by_disabled_setting = bool(
            structural_repair_triggered and not structural_repair_enabled
        )
        if fatal_findings and structural_repair_enabled:
            # AI-ANCHOR: runtime-generator-structural-repair-bounded: allow one
            # additional targeted structural repair pass for residual integration
            # faults while keeping repair loops strictly bounded.
            structural_repair_attempted = True
            for repair_pass_index in range(1, max_structural_repair_passes + 1):
                structural_repair_attempt_count = repair_pass_index
                repair_messages = _build_structural_repair_messages(
                    prompt=effective_prompt,
                    project_name=parsed_project_name,
                    include_train=include_train,
                    architect_context=architect_guidance_context,
                    fatal_findings=fatal_findings,
                    static_checks=static_checks,
                    file_map=merged_file_map,
                    repair_pass_index=repair_pass_index,
                    max_repair_passes=max_structural_repair_passes,
                    previous_repair_error=structural_repair_error,
                    correction_feedback=latest_correction_feedback,
                    compatibility_scaffold_enabled=compatibility_scaffold_enabled,
                    architect_contract_guidance_enabled=architect_contract_guidance_enabled,
                )
                repair_call_index = len(llm_calls) + 1
                try:
                    repair_response, repair_transcript = self._call_llm(
                        run_id=run_id,
                        task_id=task_id,
                        prompt=effective_prompt,
                        attempt_index=attempt_index,
                        project_name=parsed_project_name,
                        include_train=include_train,
                        architect_context=architect_guidance_context,
                        artifact_root=artifact_root,
                        call_index=repair_call_index,
                        messages_override=repair_messages,
                        compatibility_scaffold_enabled=compatibility_scaffold_enabled,
                        architect_contract_guidance_enabled=architect_contract_guidance_enabled,
                    )
                    llm_calls.append(repair_response)
                    llm_transcripts.append(repair_transcript)
                    reported_repair_project_name, repair_file_map, _, _ = (
                        _parse_generation_payload(
                            repair_response.text,
                            fallback_project_name=project_name,
                        )
                    )
                    llm_reported_project_names.add(reported_repair_project_name)
                    if reported_repair_project_name != project_name:
                        llm_project_name_mismatch_detected = True
                    _validate_generated_paths(repair_file_map)
                    repair_file_map, dropped_repair_scaffold_paths = (
                        _drop_scaffold_owned_paths(
                            file_map=repair_file_map,
                            scaffold_owned_paths=scaffold_owned_paths,
                        )
                    )
                    ignored_scaffold_paths_set.update(dropped_repair_scaffold_paths)
                    repair_file_map, repair_path_report = (
                        _normalize_repair_file_map_paths(
                            repair_file_map=repair_file_map,
                            project_name=parsed_project_name,
                            required_paths=required_paths,
                            module_aliases=module_aliases,
                        )
                    )
                    repair_path_report["phase"] = (
                        f"repair_pass_{repair_pass_index}:path_normalization"
                    )
                    correction_reports.append(repair_path_report)
                    latest_correction_feedback = _correction_feedback_summary(
                        repair_path_report
                    )
                    unresolved_repair_paths = _as_list(
                        repair_path_report.get("unresolved_paths")
                    )
                    if unresolved_repair_paths:
                        structural_repair_error = (
                            "generator repair output referenced unresolved unsupported paths: "
                            f"{sorted(set(str(item) for item in unresolved_repair_paths))}"
                        )
                        continue
                    for path, content in sorted(repair_file_map.items()):
                        merged_file_map[path] = content
                    merged_file_map, repair_correction_report = (
                        _apply_import_path_corrections(
                            file_map=merged_file_map,
                            project_name=parsed_project_name,
                            architect_context=architect_guidance_context,
                            phase=f"repair_pass_{repair_pass_index}:import_correction",
                        )
                    )
                    correction_reports.append(repair_correction_report)
                    latest_correction_feedback = _correction_feedback_summary(
                        repair_correction_report
                    )
                    for path in sorted(merged_file_map):
                        rendered_path = write_text_artifact(
                            artifact_root,
                            path,
                            merged_file_map[path],
                        )
                        if rendered_path not in rendered_paths:
                            rendered_paths.append(rendered_path)
                    if generator_static_preflight_enabled:
                        static_checks, fatal_findings, advisory_findings = (
                            _run_static_checks(
                                artifact_root=artifact_root,
                                project_name=parsed_project_name,
                                normalized_spec=normalized_spec,
                            )
                        )
                    else:
                        static_checks = _disabled_static_checks_payload(
                            artifact_root=artifact_root,
                            project_name=parsed_project_name,
                            normalized_spec=normalized_spec,
                        )
                        fatal_findings = []
                        advisory_findings = []
                    if not fatal_findings:
                        structural_repair_succeeded = True
                        structural_repair_error = ""
                        break
                    if repair_pass_index == max_structural_repair_passes:
                        structural_repair_error = (
                            "fatal findings remained after bounded structural repairs"
                        )
                except (
                    LLMCallFailure,
                    LLMOutputSchemaInvalid,
                    LLMHallucinatedPaths,
                ) as exc:
                    structural_repair_error = str(exc)
                    if repair_pass_index >= max_structural_repair_passes:
                        break
        elif fatal_findings:
            structural_repair_error = "structural repair disabled by mechanism switch"
        post_repair_fatal_codes = sorted(
            {
                str(item.get("code", "GENERATOR_STATIC_CHECK_FAILED"))
                for item in fatal_findings
            }
        )
        structural_repair_resolved_fatal_findings = bool(
            structural_repair_attempted
            and initial_fatal_codes
            and not post_repair_fatal_codes
        )
        # AI-ANCHOR: runtime-generator-repair-summary-terminal: always rewrite
        # canonical repair summary for the terminal attempt so run bundles cannot
        # retain stale pre-success repair state from earlier attempts.
        structural_repair_payload = {
            "triggered": structural_repair_triggered,
            "attempted": structural_repair_attempted,
            "succeeded": structural_repair_succeeded,
            "attempt_count": structural_repair_attempt_count,
            "max_attempts": max_structural_repair_passes
            if structural_repair_enabled
            else 0,
            "enabled": structural_repair_enabled,
            "blocked_by_disabled_setting": repair_blocked_by_disabled_setting,
            "resolved_fatal_findings": structural_repair_resolved_fatal_findings,
            "terminal_fatal_findings_count": len(post_repair_fatal_codes),
            "generator_static_preflight_enabled": generator_static_preflight_enabled,
            "architect_contract_guidance_enabled": architect_contract_guidance_enabled,
            "repair_error": bounded_log(structural_repair_error, max_chars=2000),
            "initial_fatal_codes": initial_fatal_codes,
            "post_repair_fatal_codes": post_repair_fatal_codes,
            "latest_import_path_correction_feedback": latest_correction_feedback,
        }
        structural_repair_path = write_json_artifact(
            artifact_root,
            "generator/repair_summary.json",
            structural_repair_payload,
        )
        rendered_paths.append(structural_repair_path)

        import_path_corrections_path = write_json_artifact(
            artifact_root,
            "generator/import_path_corrections.json",
            {"reports": correction_reports},
        )
        rendered_paths.append(import_path_corrections_path)
        static_checks_path = write_json_artifact(
            artifact_root,
            "generator/static_checks.json",
            static_checks,
        )
        rendered_paths.append(static_checks_path)
        static_findings = [*fatal_findings, *advisory_findings]
        static_findings_path: str | None = None
        if static_findings:
            static_findings_path = write_json_artifact(
                artifact_root,
                "generator/static_findings.json",
                static_findings,
            )
            rendered_paths.append(static_findings_path)
        if fatal_findings:
            fatal_codes = sorted(
                {
                    str(item.get("code", "GENERATOR_STATIC_CHECK_FAILED"))
                    for item in fatal_findings
                }
            )
            if structural_repair_attempted and structural_repair_error:
                fatal_codes.append("GENERATOR_REPAIR_PASS_FAILED")
            raise IntegrationFailure(
                f"generator static checks failed: {sorted(set(fatal_codes))}"
            )

        try:
            _integration_validate(artifact_root, parsed_project_name)
            if not generator_static_preflight_enabled:
                static_checks["generator_importable"] = True
                static_checks["runtime_entrypoint_contract_status"] = (
                    "passed_post_generation_validation"
                )
                static_checks["final_integration_validate_passed"] = True
                static_checks["runtime_entrypoint_contract_failure_excerpt"] = ""
                static_checks_path = write_json_artifact(
                    artifact_root,
                    "generator/static_checks.json",
                    static_checks,
                )
        except IntegrationFailure as exc:
            if not generator_static_preflight_enabled:
                static_checks["generator_importable"] = False
                static_checks["runtime_entrypoint_contract_status"] = (
                    "failed_post_generation_validation"
                )
                static_checks["final_integration_validate_passed"] = False
                static_checks["runtime_entrypoint_contract_failure_excerpt"] = (
                    bounded_log(str(exc), max_chars=2000)
                )
                static_checks_path = write_json_artifact(
                    artifact_root,
                    "generator/static_checks.json",
                    static_checks,
                )
            raise
        metadata_findings = [item for item in advisory_findings]
        usage = self._aggregate_llm_usage(llm_calls)
        return RoleResult(
            role="generator",
            summary=f"Generated runnable project skeleton for {task_id}.",
            status="success",
            attempt_index=attempt_index,
            attempt_count=attempt_index + 1,
            started_at=None,
            ended_at=None,
            duration_ms=0.0,
            log="generator role produced llm-driven runnable package scaffold with dry-run entrypoint",
            handoff_to=None,
            artifacts=(*tuple(llm_transcripts), *tuple(rendered_paths)),
            contract_outputs=("implementation_artifacts", "config"),
            notes=(
                (
                    "generated project layout from architect outputs using llm-generated task-specific sources"
                    if architect_contract_guidance_enabled
                    else "generated project layout from normalized-spec file expectations without architect-to-generator guidance"
                ),
                "applied deterministic template scaffold for stable boilerplate files",
            ),
            metadata={
                "project_name": parsed_project_name,
                "templated_scaffold_files": sorted(scaffold_file_map.keys()),
                "json_repair_attempted": json_repair_attempted,
                "json_repair_succeeded": json_repair_succeeded,
                "initial_parse_error": initial_parse_error,
                "initial_response_had_fences": initial_response_had_fences,
                "tolerant_json_object_recovery_used": tolerant_json_object_recovery_used,
                "llm_reported_project_names": sorted(llm_reported_project_names),
                "llm_project_name_mismatch_detected": llm_project_name_mismatch_detected,
                "scaffold_owned_paths_ignored_from_llm": sorted(
                    ignored_scaffold_paths_set
                ),
                "scaffold_owned_paths_ignored_count": len(ignored_scaffold_paths_set),
                "compatibility_scaffold_enabled": compatibility_scaffold_enabled,
                "generator_static_preflight_enabled": (
                    generator_static_preflight_enabled
                ),
                "architect_contract_guidance_enabled": (
                    architect_contract_guidance_enabled
                ),
                "structural_repair_enabled": structural_repair_enabled,
                "structural_repair_triggered": structural_repair_triggered,
                "structural_repair_attempted": structural_repair_attempted,
                "structural_repair_succeeded": structural_repair_succeeded,
                "structural_repair_attempt_count": structural_repair_attempt_count,
                "structural_repair_max_attempts": max_structural_repair_passes,
                "structural_repair_resolved_fatal_findings": (
                    structural_repair_resolved_fatal_findings
                ),
                "repair_blocked_by_disabled_setting": repair_blocked_by_disabled_setting,
                "structural_repair_error": bounded_log(
                    structural_repair_error,
                    max_chars=2000,
                ),
                "structural_repair_summary_path": structural_repair_path,
                "generator_static_checks_ran": generator_static_preflight_enabled,
                "generator_static_checks_path": static_checks_path,
                "generator_static_findings_path": static_findings_path,
                "generator_import_path_corrections_path": import_path_corrections_path,
                "generator_importable": bool(static_checks.get("generator_importable")),
                "generator_dry_run_signal_detected": bool(
                    static_checks.get("dry_run_signal_detected")
                ),
                "generator_model_family_drift_signal": bool(
                    static_checks.get("model_family_drift_signal")
                ),
                "findings": metadata_findings,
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
