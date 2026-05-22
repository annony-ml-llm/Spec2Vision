"""Single-agent coding baseline runner with bounded code generation/repair.

CLI example:
  uv run python research/runners/coding_agent_runner.py --task-id paper-001 --max-steps 3 --max-repairs 2
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

try:
    from research.runners._paper_task_context import (
        load_task_context,
        render_task_context_block,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from research.runners._paper_task_context import (  # type: ignore
        load_task_context,
        render_task_context_block,
    )

try:
    from spec2vision_cv_spec import (
        TASK_TYPE_NORMALIZATION_ORDER,
        evaluate_semantic_alignment_from_spec,
        normalize_cv_spec,
        normalize_task_type,
        task_type_alias_map_payload,
    )
except ModuleNotFoundError:
    sys.path.insert(
        0,
        str(
            Path(__file__).resolve().parents[2]
            / "packages"
            / "python"
            / "spec2vision-cv-spec"
            / "src"
        ),
    )
    from spec2vision_cv_spec import (  # type: ignore
        TASK_TYPE_NORMALIZATION_ORDER,
        evaluate_semantic_alignment_from_spec,
        normalize_cv_spec,
        normalize_task_type,
        task_type_alias_map_payload,
    )


def _bootstrap_import_paths() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    for rel in (
        "apps/spec2vision-api/src",
        "apps/spec2vision-agent-runtime/src",
        "packages/python/spec2vision-core/src",
    ):
        candidate = repo_root / rel
        if candidate.exists():
            sys.path.insert(0, str(candidate))


def _core_symbols() -> tuple[Any, ...]:
    _bootstrap_import_paths()
    from spec2vision_core.contracts import Artifact, RoleStep, RunContract
    from spec2vision_core.enums import (
        AgentRole,
        ArtifactKind,
        RoleStepStatus,
        RunStatus,
    )
    from spec2vision_core.failures import (
        build_failure_summary,
        normalize_finding,
        render_failure_summary_markdown,
    )

    return (
        Artifact,
        RoleStep,
        RunContract,
        AgentRole,
        ArtifactKind,
        RoleStepStatus,
        RunStatus,
        build_failure_summary,
        normalize_finding,
        render_failure_summary_markdown,
    )


def _llm_symbols() -> tuple[Any, Any]:
    _bootstrap_import_paths()
    from spec2vision_agent_runtime import LLMClient, LLMClientError

    return LLMClient, LLMClientError


def _load_run_store_class():
    _bootstrap_import_paths()
    repo_root = Path(__file__).resolve().parents[2]
    # AI-ANCHOR: baseline-runners: load RunStore module directly to avoid service package side effects.
    module_path = (
        repo_root
        / "apps"
        / "spec2vision-api"
        / "src"
        / "spec2vision_api"
        / "services"
        / "run_store.py"
    )
    spec = importlib.util.spec_from_file_location(
        "spec2vision_run_store_module", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load RunStore module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RunStore


RunStore = _load_run_store_class()


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _utc_now_compact() -> str:
    return datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    return []


def _dedupe_ordered(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in values:
        normalized = str(item).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return ordered


def _load_catalog_task_ids(catalog_path: Path) -> list[str]:
    if not catalog_path.exists():
        raise FileNotFoundError(f"paper task catalog not found: {catalog_path}")
    payload = yaml.safe_load(catalog_path.read_text(encoding="utf-8")) or {}
    tasks = _as_list(_as_mapping(payload).get("tasks"))
    task_ids: list[str] = []
    for item in tasks:
        if not isinstance(item, Mapping):
            continue
        task_id = str(item.get("id", "")).strip()
        if task_id:
            task_ids.append(task_id)
    if not task_ids:
        raise ValueError(f"paper task catalog has no task ids: {catalog_path}")
    return task_ids


def _resolve_selected_task_ids(
    *,
    explicit_task_ids: Sequence[str],
    all_tasks: bool,
    task_filter: str | None,
    catalog_path: Path,
) -> list[str]:
    explicit = _dedupe_ordered(explicit_task_ids)
    if explicit:
        if all_tasks:
            raise ValueError("--task-id cannot be combined with --all-tasks")
        if task_filter:
            raise ValueError("--task-id cannot be combined with --task-filter")
        return explicit

    if not all_tasks and not task_filter:
        return ["paper-001"]

    # AI-ANCHOR: baseline-runners-task-selection: deterministic catalog-order
    # selection keeps baseline batch runs reproducible across environments.
    selected = _load_catalog_task_ids(catalog_path)
    if task_filter:
        normalized_filter = str(task_filter).strip().lower()
        selected = [item for item in selected if normalized_filter in item.lower()]
    if not selected:
        raise ValueError("no tasks matched selection")
    return selected


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _artifact(
    *,
    artifact_cls: Any,
    run_id: str,
    role: Any,
    relative_path: str,
    kind: Any,
    description: str,
) -> Any:
    return artifact_cls(
        run_id=run_id,
        producer_role=role,
        kind=kind,
        relative_path=relative_path,
        description=description,
        version="phase2-v1",
    )


def _persist_failure_summary(
    *,
    store: Any,
    artifact_cls: Any,
    artifact_kind: Any,
    run_id: str,
    task_id: str,
    mode: str,
    run_status: str,
    findings: list[Any],
    run_dir: Path,
    role: Any,
    build_failure_summary: Any,
    render_failure_summary_markdown: Any,
) -> None:
    # AI-ANCHOR: baseline-runners-failure-summary: baseline modes emit the same deterministic failure summary artifacts as spec2vision runs.
    summary_payload = build_failure_summary(
        run_id=run_id,
        task_id=task_id,
        mode=mode,
        run_status=run_status,
        findings=findings,
    )
    summary_json_rel = "failure_summary.json"
    summary_md_rel = "failure_summary.md"
    _write_json(run_dir / summary_json_rel, summary_payload)
    _write_text(
        run_dir / summary_md_rel,
        f"{render_failure_summary_markdown(summary_payload)}\n",
    )
    store.add_artifact(
        run_id,
        _artifact(
            artifact_cls=artifact_cls,
            run_id=run_id,
            role=role,
            relative_path=summary_json_rel,
            kind=artifact_kind.JSON,
            description="auto failure summary payload",
        ),
    )
    store.add_artifact(
        run_id,
        _artifact(
            artifact_cls=artifact_cls,
            run_id=run_id,
            role=role,
            relative_path=summary_md_rel,
            kind=artifact_kind.REPORT,
            description="auto failure summary markdown",
        ),
    )


def _persist_run_outcome(
    *,
    store: Any,
    artifact_cls: Any,
    artifact_kind: Any,
    run_id: str,
    run_dir: Path,
    role: Any,
    payload: dict[str, object],
) -> None:
    outcome_rel = "run_outcome.json"
    _write_json(run_dir / outcome_rel, payload)
    store.add_artifact(
        run_id,
        _artifact(
            artifact_cls=artifact_cls,
            run_id=run_id,
            role=role,
            relative_path=outcome_rel,
            kind=artifact_kind.JSON,
            description="baseline deterministic run outcome",
        ),
    )


def _bounded_text(value: str, *, max_chars: int = 2000) -> str:
    text = str(value)
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return f"{text[:head]}\n...<truncated>...\n{text[-tail:]}"


def _safe_project_name(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9_]+", "_", str(value)).strip("_").lower()
    if not normalized:
        normalized = "generated_project"
    if normalized[0].isdigit():
        normalized = f"project_{normalized}"
    return normalized


def _required_llm_paths(project_name: str) -> tuple[str, ...]:
    return (
        "generator/pyproject.toml",
        "generator/configs/default.yaml",
        f"generator/src/{project_name}/__init__.py",
        f"generator/src/{project_name}/main.py",
        f"generator/src/{project_name}/pipeline.py",
        f"generator/src/{project_name}/data.py",
        f"generator/src/{project_name}/model.py",
        f"generator/src/{project_name}/eval.py",
    )


def _core_tester_paths() -> tuple[str, ...]:
    return (
        "tester/tests/conftest.py",
        "tester/tests/test_imports.py",
        "tester/tests/test_pipeline_smoke.py",
        "tester/tests/test_intent_contract.py",
        "tester/pytest.ini",
        "tester/run_tests.sh",
    )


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
_SUPPORTED_EVALUATION_PROFILES = {
    _EVALUATION_PROFILE_STANDARD,
    _EVALUATION_PROFILE_CRITIC_STRESS,
}
_SUPPORTED_BASELINE_PROMPT_PROFILES = {
    "generic",
    "spec_aware",
    "source_spec",
}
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
    if not normalized:
        return _EVALUATION_PROFILE_STANDARD
    if normalized not in _SUPPORTED_EVALUATION_PROFILES:
        raise ValueError(
            "unsupported evaluation profile "
            f"'{value}'. expected one of {sorted(_SUPPORTED_EVALUATION_PROFILES)}"
        )
    return normalized


def _core_tester_paths_for_profile(evaluation_profile: str) -> tuple[str, ...]:
    normalized = _normalize_evaluation_profile(evaluation_profile)
    if normalized == _EVALUATION_PROFILE_CRITIC_STRESS:
        return (
            *_core_tester_paths(),
            "tester/tests/test_pipeline_stress_contract.py",
        )
    return _core_tester_paths()


def _non_placeholder_text(value: Any) -> bool:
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


def _intent_expectations_from_normalized_spec(
    normalized_spec: Mapping[str, Any],
) -> dict[str, Any]:
    data = _as_mapping(normalized_spec.get("data"))
    quality = _as_mapping(normalized_spec.get("quality"))
    explicit_eval = _as_mapping(normalized_spec.get("eval"))
    pipeline = _as_mapping(normalized_spec.get("pipeline"))
    task = _as_mapping(normalized_spec.get("task"))
    stages = [
        str(item).strip().lower()
        for item in _as_list(pipeline.get("stages"))
        if str(item).strip()
    ]
    require_dataset_signal = bool(
        _as_list(data.get("datasets"))
        or _as_mapping(data.get("dataset"))
        or _as_list(data.get("modalities"))
    )
    metric_values = [
        str(item).strip()
        for item in (
            _as_list(explicit_eval.get("metrics")) or _as_list(quality.get("metrics"))
        )
        if _non_placeholder_text(str(item))
    ]
    modality_values = [
        str(item).strip().lower()
        for item in _as_list(data.get("modalities"))
        if _non_placeholder_text(str(item))
    ]
    deduped_modalities: list[str] = []
    seen_modalities: set[str] = set()
    for value in modality_values:
        if value in seen_modalities:
            continue
        seen_modalities.add(value)
        deduped_modalities.append(value)
    require_eval_signal = (
        bool(explicit_eval) or "evaluate" in stages or bool(metric_values)
    )
    minimum_metric_count = 1 if metric_values else 0
    expected_task_id = str(task.get("id", "")).strip() or None
    expected_task_type = normalize_task_type(task.get("type")) or None
    return {
        "require_dataset_signal": require_dataset_signal,
        "require_eval_signal": require_eval_signal,
        "minimum_metric_count": minimum_metric_count,
        "expected_task_id": expected_task_id,
        "expected_task_type": expected_task_type,
        "expected_metric_values": metric_values[:6],
        "expected_modalities": deduped_modalities[:8],
    }


def _intent_expectations_from_task_context(
    task_context: Mapping[str, Any],
) -> dict[str, Any]:
    normalized_spec = _normalized_spec_from_task_context(task_context)
    if normalized_spec is None:
        return {
            "require_dataset_signal": True,
            "require_eval_signal": True,
            "minimum_metric_count": 1,
            "expected_task_id": (str(task_context.get("task_id", "")).strip() or None),
            "expected_task_type": None,
            "expected_metric_values": [],
            "expected_modalities": [],
        }
    return _intent_expectations_from_normalized_spec(normalized_spec)


def _normalized_spec_from_task_context(
    task_context: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    spec_path = str(task_context.get("spec_path", "")).strip()
    if not spec_path:
        return None
    path = Path(spec_path)
    if not path.exists():
        return None
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return None
    mapping = _as_mapping(payload)
    if not mapping:
        return None
    try:
        normalized = normalize_cv_spec(mapping)
    except Exception:  # noqa: BLE001
        return None
    return _as_mapping(normalized)


def _raw_spec_source_from_task_context(
    task_context: Mapping[str, Any],
) -> tuple[str, Mapping[str, Any]]:
    spec_path = str(task_context.get("spec_path", "")).strip()
    if not spec_path:
        raise ValueError(
            "spec-aware coding baseline requires a catalog-resolved spec_path"
        )
    path = Path(spec_path)
    if not path.exists():
        raise FileNotFoundError(
            f"spec-aware coding baseline could not find spec: {path.as_posix()}"
        )
    raw_text = path.read_text(encoding="utf-8")
    payload = yaml.safe_load(raw_text) or {}
    mapping = _as_mapping(payload)
    if not mapping:
        raise ValueError(
            f"spec-aware coding baseline requires mapping spec content: {path.as_posix()}"
        )
    return raw_text, mapping


def _spec_aware_dataset_semantics(
    normalized_spec: Mapping[str, Any],
) -> list[dict[str, str]]:
    data = _as_mapping(normalized_spec.get("data"))
    rows: list[dict[str, str]] = []
    raw_datasets = _as_list(data.get("datasets"))
    if not raw_datasets:
        dataset_mapping = _as_mapping(data.get("dataset"))
        if dataset_mapping:
            raw_datasets = [dataset_mapping]
    for item in raw_datasets:
        mapping = _as_mapping(item)
        if not mapping:
            continue
        row: dict[str, str] = {}
        for key in ("name", "dataset_id", "split", "path", "annotation_type"):
            value = str(mapping.get(key, "")).strip()
            if value:
                row[key] = value
        if row:
            rows.append(row)
    return rows[:8]


def _spec_aware_prompt_bundle_from_task_context(
    task_context: Mapping[str, Any],
) -> dict[str, Any]:
    raw_spec_text, raw_spec = _raw_spec_source_from_task_context(task_context)
    normalized_spec = _as_mapping(normalize_cv_spec(raw_spec))
    if not normalized_spec:
        raise ValueError("spec-aware coding baseline requires a normalized CV-Spec")
    intent_expectations = _intent_expectations_from_normalized_spec(normalized_spec)
    modalities = [
        str(item).strip()
        for item in _as_list(task_context.get("modalities"))
        if str(item).strip()
    ]
    dataset_semantics = _spec_aware_dataset_semantics(normalized_spec)
    expected_task_id = (
        str(intent_expectations.get("expected_task_id", "")).strip()
        or str(task_context.get("task_id", "")).strip()
        or "unknown"
    )
    prompt_contract = {
        "task_id": expected_task_id,
        "objective": str(task_context.get("objective", "")).strip() or None,
        "domain": str(task_context.get("domain", "")).strip() or None,
        "modalities": modalities,
        "spec_source_path": str(task_context.get("spec_path", "")).strip() or None,
        "downstream_expectations": {
            "expected_task_id": expected_task_id,
            "expected_task_type": intent_expectations.get("expected_task_type"),
            "expected_metric_values": list(
                intent_expectations.get("expected_metric_values", [])
            ),
            "expected_modalities": list(
                intent_expectations.get("expected_modalities", [])
            ),
            "dataset_signal_required": bool(
                intent_expectations.get("require_dataset_signal", False)
            ),
            "eval_signal_required": bool(
                intent_expectations.get("require_eval_signal", False)
            ),
            "minimum_metric_count": int(
                intent_expectations.get("minimum_metric_count", 0) or 0
            ),
        },
        "dataset_path_semantics": dataset_semantics,
        "required_config_semantics": {
            "top_level_task_id": expected_task_id,
            "runtime_dry_run_only_required": True,
            "non_placeholder_dataset_paths_required": bool(
                intent_expectations.get("require_dataset_signal", False)
            ),
            "eval_enabled_and_metrics_required": bool(
                intent_expectations.get("require_eval_signal", False)
            ),
        },
    }
    return {
        "raw_spec_text": raw_spec_text,
        "raw_spec": dict(raw_spec),
        "normalized_spec": dict(normalized_spec),
        "prompt_contract": prompt_contract,
    }


def _render_spec_aware_task_context_block(prompt_bundle: Mapping[str, Any]) -> str:
    prompt_contract = _as_mapping(prompt_bundle.get("prompt_contract"))
    normalized_spec = _as_mapping(prompt_bundle.get("normalized_spec"))
    normalized_spec_text = json.dumps(
        normalized_spec,
        ensure_ascii=True,
        indent=2,
        sort_keys=True,
    )
    # AI-ANCHOR: phase2-spec-aware-coding-contract: expose the exact normalized
    # task/spec fields that downstream deterministic checks enforce so the
    # external-style baseline is no longer penalized by hidden evaluator cues.
    sections = [
        "Canonical task/spec contract (the downstream deterministic checks use these visible requirements):",
        json.dumps(prompt_contract, ensure_ascii=True, indent=2, sort_keys=True),
        "",
        "Normalized CV-Spec contract:",
        _bounded_text(normalized_spec_text, max_chars=12000),
        "",
        "Guardrails:",
        "- Use only this single prompt plus the required generator file contract.",
        "- Do not assume multi-agent role handoffs, run history, failure-pattern context, or architect artifacts.",
    ]
    return "\n".join(sections)


def _source_spec_dataset_rows(raw_spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    data = _as_mapping(raw_spec.get("data"))
    rows: list[dict[str, Any]] = []
    raw_datasets = _as_list(data.get("datasets"))
    if not raw_datasets:
        dataset_mapping = _as_mapping(data.get("dataset"))
        if dataset_mapping:
            raw_datasets = [dataset_mapping]
    for item in raw_datasets:
        mapping = _as_mapping(item)
        if not mapping:
            continue
        row: dict[str, Any] = {}
        for key in ("name", "dataset_id", "split", "path", "annotation_type"):
            value = str(mapping.get(key, "")).strip()
            if value:
                row[key] = value
        expected_layout = _as_mapping(mapping.get("expected_layout"))
        required_dirs = [
            str(entry).strip()
            for entry in _as_list(expected_layout.get("required_dirs"))
            if str(entry).strip()
        ]
        if required_dirs:
            row["required_dirs"] = required_dirs
        if row:
            rows.append(row)
    return rows[:8]


def _source_spec_prompt_bundle_from_task_context(
    task_context: Mapping[str, Any],
) -> dict[str, Any]:
    raw_spec_text, raw_spec = _raw_spec_source_from_task_context(task_context)
    task = _as_mapping(raw_spec.get("task"))
    domain = _as_mapping(raw_spec.get("domain"))
    data = _as_mapping(raw_spec.get("data"))
    pipeline = _as_mapping(raw_spec.get("pipeline"))
    quality = _as_mapping(raw_spec.get("quality"))
    deliverables = _as_mapping(raw_spec.get("deliverables"))
    modalities = [
        str(item).strip()
        for item in _as_list(data.get("modalities"))
        if str(item).strip()
    ]
    datasets = _source_spec_dataset_rows(raw_spec)
    structured_outputs: list[dict[str, str]] = []
    for item in _as_list(pipeline.get("structured_outputs"))[:8]:
        mapping = _as_mapping(item)
        if not mapping:
            continue
        row = {
            key: str(mapping.get(key, "")).strip()
            for key in (
                "name",
                "family",
                "structure",
                "temporal_scope",
                "granularity",
            )
            if str(mapping.get(key, "")).strip()
        }
        if row:
            structured_outputs.append(row)
    metric_contracts: list[dict[str, str]] = []
    for item in _as_list(quality.get("metric_contracts"))[:8]:
        mapping = _as_mapping(item)
        if not mapping:
            continue
        row = {
            key: str(mapping.get(key, "")).strip()
            for key in (
                "name",
                "family",
                "role",
                "direction",
                "summary_scope",
                "unit",
            )
            if str(mapping.get(key, "")).strip()
        }
        if row:
            metric_contracts.append(row)
    source_spec_task_type = (
        normalize_task_type(task.get("type")) or str(task.get("type", "")).strip()
    )
    source_spec_summary = {
        "task_id": str(task.get("id", "")).strip()
        or str(task_context.get("task_id", "")).strip()
        or "unknown",
        "title": str(task.get("title", "")).strip() or None,
        "objective": str(task.get("objective", "")).strip()
        or str(task_context.get("objective", "")).strip()
        or None,
        "task_type": (
            str(task_context.get("catalog_task_type", "")).strip()
            or source_spec_task_type
            or None
        ),
        "cv_spec_task_type": (
            str(task_context.get("catalog_cv_spec_task_type", "")).strip()
            or source_spec_task_type
            or None
        ),
        "source_spec_task_type": source_spec_task_type or None,
        "domain": str(domain.get("vertical", "")).strip()
        or str(task_context.get("domain", "")).strip()
        or None,
        "modalities": modalities,
        "dataset_reference": (
            str(task_context.get("dataset_reference", "")).strip() or None
        ),
        "spec_source_path": str(task_context.get("spec_path", "")).strip() or None,
        "input_requirements": {
            "modalities": modalities,
            "datasets": datasets,
        },
        "output_requirements": {
            "pipeline_output_contract": [
                str(item).strip()
                for item in _as_list(pipeline.get("output_contract"))
                if str(item).strip()
            ][:12],
            "structured_outputs": structured_outputs,
        },
        "evaluation_metrics": {
            "metrics": [
                str(item).strip()
                for item in _as_list(quality.get("metrics"))
                if str(item).strip()
            ][:12],
            "business_metrics": [
                str(item).strip()
                for item in _as_list(quality.get("business_metrics"))
                if str(item).strip()
            ][:12],
            "metric_contracts": metric_contracts,
        },
        "constraints": {
            "domain_constraints": [
                str(item).strip()
                for item in _as_list(domain.get("constraints"))
                if str(item).strip()
            ][:12],
            "assumptions": [
                str(item).strip()
                for item in _as_list(domain.get("assumptions"))
                if str(item).strip()
            ][:12],
            "validity_criteria": [
                str(item).strip()
                for item in _as_list(raw_spec.get("x-validity_criteria"))
                if str(item).strip()
            ][:12],
        },
        "deliverable_requirements": [
            str(item).strip()
            for item in _as_list(deliverables.get("required_artifacts"))
            if str(item).strip()
        ][:12],
    }
    return {
        "raw_spec_text": raw_spec_text,
        "raw_spec": dict(raw_spec),
        "source_spec_summary": source_spec_summary,
    }


def _render_source_spec_task_context_block(prompt_bundle: Mapping[str, Any]) -> str:
    source_spec_summary = _as_mapping(prompt_bundle.get("source_spec_summary"))
    raw_spec_text = str(prompt_bundle.get("raw_spec_text", "")).strip()
    # AI-ANCHOR: phase2-source-spec-coding-prompt: the source-spec baseline sees
    # the catalog-resolved spec verbatim plus a compact source-derived summary,
    # while explicitly excluding layered context, history, and role handoffs.
    sections = [
        "Catalog-resolved source-spec task packet (use this directly as the authoritative task description):",
        json.dumps(source_spec_summary, ensure_ascii=True, indent=2, sort_keys=True),
        "",
        "Complete catalog-resolved source specification (verbatim):",
        raw_spec_text,
        "",
        "Guardrails:",
        "- Use the source specification directly together with the fixed file/output contract and runtime instructions in this prompt.",
        "- Do not assume multi-agent role handoffs, layered context, run history, failure-pattern context, architect artifacts, critic artifacts, verification artifacts, or full-context config alignment.",
    ]
    return "\n".join(sections)


def _source_spec_prompt_input_manifest(
    *,
    task_context: Mapping[str, Any],
    prompt_bundle: Mapping[str, Any],
) -> dict[str, Any]:
    raw_spec_text = str(prompt_bundle.get("raw_spec_text", ""))
    return {
        "condition": "single_agent_source_spec",
        "runner_type": "executable single-agent baseline",
        "prompt_profile": "source_spec",
        "source_specification_visible_to_model": True,
        "derived_evaluator_contract_visible_to_model": False,
        "normalized_cv_spec_visible_to_model": False,
        "common_runtime_file_contract_visible_to_model": True,
        "layered_context_used": False,
        "history_context_used": False,
        "failure_pattern_context_used": False,
        "architect_artifacts_used": False,
        "critic_artifacts_used": False,
        "verification_artifacts_used": False,
        "full_context_config_alignment_used": False,
        "orchestration_service_used": False,
        "multi_role_runtime_used": False,
        "source_spec_path": str(task_context.get("spec_path", "")).strip() or None,
        "source_spec_sha256": hashlib.sha256(
            raw_spec_text.encode("utf-8")
        ).hexdigest(),
        "model_visible_summary_fields": _as_mapping(
            prompt_bundle.get("source_spec_summary")
        ),
    }


def _semantic_text_bundle_from_workspace(
    *,
    run_dir: Path,
    workspace_rel_root: str,
    project_name: str,
) -> dict[str, Any]:
    base = f"{workspace_rel_root}/generator"
    candidate_paths = [
        f"{base}/README.md",
        f"{base}/pyproject.toml",
        f"{base}/configs/default.yaml",
    ]
    src_root = run_dir / base / "src" / project_name
    if src_root.exists():
        candidate_paths.extend(
            sorted(
                path.relative_to(run_dir).as_posix()
                for path in src_root.rglob("*.py")
                if path.is_file()
            )
        )
    segments: list[str] = []
    used_paths: list[str] = []
    for relative_path in candidate_paths:
        artifact_path = run_dir / relative_path
        if not artifact_path.exists() or not artifact_path.is_file():
            continue
        try:
            text = artifact_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if not text.strip():
            continue
        used_paths.append(relative_path)
        segments.append(f"FILE: {relative_path}\n{text.strip()}")
    if segments:
        # AI-ANCHOR: baseline-semantic-source-harmonized: baseline semantic proxy
        # reads only persisted generated workspace artifacts so comparisons stay
        # source-equivalent with primary-family semantic evaluation.
        return {
            "source_kind": "generator_workspace",
            "artifact_paths": used_paths,
            "generated_text": "\n\n".join(segments),
        }
    return {
        "source_kind": "none",
        "artifact_paths": [],
        "generated_text": "",
    }


def _intent_contract_test_content(
    *,
    expect_requirements: Mapping[str, Any],
) -> str:
    require_dataset_signal = bool(expect_requirements.get("require_dataset_signal"))
    require_eval_signal = bool(expect_requirements.get("require_eval_signal"))
    minimum_metric_count = max(
        0, int(expect_requirements.get("minimum_metric_count", 0) or 0)
    )
    expected_task_type = (
        str(expect_requirements.get("expected_task_type", "")).strip().lower()
    )
    expected_metrics = [
        str(item).strip().lower()
        for item in _as_list(expect_requirements.get("expected_metric_values"))
        if _non_placeholder_text(str(item))
    ][:12]
    expected_modalities = [
        str(item).strip().lower()
        for item in _as_list(expect_requirements.get("expected_modalities"))
        if _non_placeholder_text(str(item))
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
        "def _discover_project_sources(root: Path) -> dict[str, str]:\n"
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
        "# AI-ANCHOR: baseline-coding-intent-contract: contract checks preserve smoke\n"
        "# tests while preventing shallow passes that only satisfy import/dry-run.\n"
        "def test_pipeline_intent_contract() -> None:\n"
        "    root = Path(__file__).resolve().parents[2]\n"
        "    cfg = root / 'generator' / 'configs' / 'default.yaml'\n"
        "    with cfg.open('r', encoding='utf-8') as stream:\n"
        "        payload = yaml.safe_load(stream) or {}\n"
        "    assert isinstance(payload, dict), 'default config must deserialize to a mapping'\n"
        "    assert _nonempty_text(payload.get('task_id')), 'task_id must be a non-placeholder string'\n"
        "    runtime = _as_mapping(payload.get('runtime'))\n"
        "    assert isinstance(runtime.get('dry_run_only'), bool), 'runtime.dry_run_only must be boolean'\n"
        "    sources = _discover_project_sources(root)\n"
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
        f"    expected_metrics = {expected_metrics!r}\n"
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
        "    if expected_metrics:\n"
        "        config_metrics = _metric_values(payload)\n"
        "        assert any(metric in config_metrics for metric in expected_metrics), (\n"
        "            'expected metric names from spec must appear in config metrics'\n"
        "        )\n"
        "        metric_tokens = sorted(\n"
        "            {\n"
        "                token\n"
        "                for metric in expected_metrics\n"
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


def _stress_intent_contract_test_content(
    *,
    expect_requirements: Mapping[str, Any],
) -> str:
    require_dataset_signal = bool(expect_requirements.get("require_dataset_signal"))
    require_eval_signal = bool(expect_requirements.get("require_eval_signal"))
    expected_task_id = str(expect_requirements.get("expected_task_id", "")).strip()
    expected_task_type = (
        str(expect_requirements.get("expected_task_type", "")).strip().lower()
    )
    expected_metrics = [
        str(item).strip()
        for item in _as_list(expect_requirements.get("expected_metric_values"))
        if _non_placeholder_text(str(item))
    ]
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
        "def _discover_project_sources(root: Path) -> dict[str, str]:\n"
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
        "        payload[relative_name] = file_path.read_text(encoding='utf-8')\n"
        "    return payload\n\n"
        "def _effective_task_type(payload: dict[str, object]) -> str:\n"
        "    task = _as_mapping(payload.get('task'))\n"
        "    pipeline = _as_mapping(payload.get('pipeline'))\n"
        "    model = _as_mapping(payload.get('model'))\n"
        "    quality = _as_mapping(payload.get('quality'))\n"
        "    eval_block = _as_mapping(payload.get('eval'))\n"
        "    candidates: list[object] = [\n"
        "        payload.get('task_type'),\n"
        "        task.get('type'),\n"
        "        pipeline.get('task_type'),\n"
        "        model.get('type'),\n"
        "        pipeline.get('model_family'),\n"
        "    ]\n"
        "    for metric_source in (_as_mapping(payload.get('eval')).get('metrics'), quality.get('metrics'), eval_block.get('metrics')):\n"
        "        for metric_value in (list(metric_source) if isinstance(metric_source, list) else []):\n"
        "            candidates.append(metric_value)\n"
        "    for candidate in candidates:\n"
        "        normalized = _normalize_task_type(candidate)\n"
        "        if normalized:\n"
        "            return normalized\n"
        "    return ''\n\n"
        "# AI-ANCHOR: baseline-coding-stress-contract: critic_stress profile adds\n"
        "# deterministic cross-file coherence checks on top of smoke+intent tests.\n"
        "def test_pipeline_stress_contract() -> None:\n"
        "    root = Path(__file__).resolve().parents[2]\n"
        "    cfg = root / 'generator' / 'configs' / 'default.yaml'\n"
        "    with cfg.open('r', encoding='utf-8') as stream:\n"
        "        payload = yaml.safe_load(stream) or {}\n"
        "    assert isinstance(payload, dict), 'default config must deserialize to a mapping'\n"
        "    task_id = str(payload.get('task_id', '')).strip()\n"
        f"    expected_task_id = {expected_task_id!r}\n"
        "    if expected_task_id:\n"
        "        # AI-ANCHOR: baseline-coding-stress-task-id-canonicalization: accept\n"
        "        # separator-only task-id variants but keep strict failure for true\n"
        "        # identity mismatches.\n"
        "        assert _canonical_task_id(task_id) == _canonical_task_id(expected_task_id), 'task_id must match normalized task.id for stress profile'\n"
        "    nested_task_id = str(_as_mapping(payload.get('task')).get('id', '')).strip()\n"
        "    if _nonempty_text(nested_task_id):\n"
        "        assert _canonical_task_id(task_id) == _canonical_task_id(nested_task_id), 'task_id must mirror task.id when both are present'\n"
        f"    expected_task_type = _normalize_task_type({expected_task_type!r})\n"
        "    if expected_task_type:\n"
        "        # AI-ANCHOR: baseline-coding-stress-task-type-derivation: normalize\n"
        "        # equivalent task-family representations before strict comparison.\n"
        "        observed_task_type = _effective_task_type(payload)\n"
        "        assert observed_task_type, 'task_type/task.type (or equivalent task-family signal) must be present for stress profile runs'\n"
        "        assert observed_task_type == expected_task_type, 'task type fields must stay coherent with normalized task type'\n"
        "    sources = _discover_project_sources(root)\n"
        "    main_text = sources['main.py'].lower()\n"
        "    pipeline_text = sources['pipeline.py'].lower()\n"
        "    data_text = sources['data.py'].lower()\n"
        "    eval_text = sources['eval.py'].lower()\n"
        "    assert ('--dry-run' in main_text) or ('dry_run' in main_text), (\n"
        "        'main entrypoint must implement dry-run path under stress profile'\n"
        "    )\n"
        "    assert ('--config' in main_text) or ('config' in main_text), (\n"
        "        'main entrypoint must consume config path under stress profile'\n"
        "    )\n"
        f"    require_dataset_signal = {require_dataset_signal!r}\n"
        "    if require_dataset_signal:\n"
        "        dataset_tokens = ('dataset', 'dataloader', 'load_data', 'train_path', 'val_path', 'data_path')\n"
        '        dataset_corpus = f"{data_text}\\n{pipeline_text}\\n{main_text}"\n'
        "        assert any(token in dataset_corpus for token in dataset_tokens), (\n"
        "            'dataset-oriented tasks must expose data-loading intent in code paths'\n"
        "        )\n"
        f"    require_eval_signal = {require_eval_signal!r}\n"
        "    if require_eval_signal:\n"
        "        assert (\n"
        "            'def evaluate' in eval_text\n"
        "            or 'evaluate(' in pipeline_text\n"
        "            or 'evaluate(' in main_text\n"
        "        ), 'evaluation-oriented tasks must expose an evaluation execution path'\n"
        f"        expected_metrics = {expected_metrics!r}\n"
        "        metric_tokens = sorted(\n"
        "            {\n"
        "                token\n"
        "                for metric in expected_metrics\n"
        "                for token in _tokenize(metric)\n"
        "                if len(token) > 2 and token not in {'metric', 'score', 'value'}\n"
        "            }\n"
        "        )\n"
        "        if metric_tokens:\n"
        '            eval_corpus = f"{eval_text}\\n{pipeline_text}\\n{main_text}"\n'
        "            assert any(token in eval_corpus for token in metric_tokens), (\n"
        "                'evaluation code should reference at least one expected metric token'\n"
        "            )\n"
    )


def _runtime_unavailable_modules() -> tuple[str, ...]:
    candidates = (
        "torch",
        "torchvision",
        "cv2",
        "numpy",
        "pandas",
        "sklearn",
        "tensorflow",
        "jax",
    )
    unavailable: list[str] = []
    for module_name in candidates:
        try:
            available = importlib.util.find_spec(module_name) is not None
        except (ImportError, ValueError):
            available = False
        if not available:
            unavailable.append(module_name)
    return tuple(sorted(unavailable))


def _dependency_tokens_for_module(module_name: str) -> tuple[str, ...]:
    normalized = str(module_name).strip().lower()
    mapping: dict[str, tuple[str, ...]] = {
        "torch": ("torch",),
        "torchvision": ("torchvision",),
        "cv2": ("opencv-python", "opencv_contrib_python", "cv2"),
        "numpy": ("numpy",),
        "pandas": ("pandas",),
        "sklearn": ("scikit-learn", "sklearn"),
        "tensorflow": ("tensorflow",),
        "jax": ("jax",),
    }
    return mapping.get(normalized, (normalized,))


def _python_import_modules(source: str, *, path: str) -> set[str]:
    try:
        module_ast = ast.parse(source, filename=path)
    except SyntaxError:
        return set()
    imported: set[str] = set()
    for node in ast.walk(module_ast):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = str(alias.name).split(".", 1)[0].strip().lower()
                if root:
                    imported.add(root)
            continue
        if isinstance(node, ast.ImportFrom):
            module_name = str(node.module or "").strip()
            if not module_name:
                continue
            root = module_name.split(".", 1)[0].strip().lower()
            if root:
                imported.add(root)
    return imported


def _runtime_dependency_guard_violations(
    file_map: Mapping[str, str],
    *,
    unavailable_modules: Sequence[str],
) -> list[str]:
    unavailable = {
        str(item).strip().lower() for item in unavailable_modules if str(item).strip()
    }
    if not unavailable:
        return []

    violations: list[str] = []
    for path, content in sorted(file_map.items()):
        normalized_path = str(path).strip().replace("\\", "/")
        lowered_path = normalized_path.lower()
        if lowered_path.endswith(".py"):
            imported = _python_import_modules(content, path=normalized_path)
            blocked = sorted(module for module in imported if module in unavailable)
            if blocked:
                violations.append(
                    f"{normalized_path}: imports unavailable module(s) {blocked}"
                )
            continue
        if lowered_path.endswith("pyproject.toml"):
            normalized_text = content.lower().replace("_", "-")
            for module in sorted(unavailable):
                tokens = _dependency_tokens_for_module(module)
                if any(token in normalized_text for token in tokens):
                    violations.append(
                        f"{normalized_path}: declares dependency for unavailable module '{module}'"
                    )
    return violations


def _strip_outer_markdown_fence(payload_text: str) -> str:
    stripped = payload_text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) < 2:
        return stripped
    if lines[-1].strip() != "```":
        return stripped
    return "\n".join(lines[1:-1]).strip()


def _coerce_files_entries(files_value: Any) -> tuple[list[Any], bool]:
    if isinstance(files_value, list):
        return list(files_value), False
    if isinstance(files_value, Mapping):
        # AI-ANCHOR: baseline-coding-files-object-recovery: tolerate common
        # object-shaped file maps in bounded repair outputs by normalizing to
        # the canonical files[{path,content}] contract.
        entries: list[Any] = []
        for raw_path, raw_payload in sorted(
            files_value.items(), key=lambda item: str(item[0])
        ):
            path = str(raw_path).strip().replace("\\", "/")
            if isinstance(raw_payload, Mapping):
                mapping = _as_mapping(raw_payload)
                content = mapping.get("content", mapping.get("body"))
            else:
                content = raw_payload
            if not isinstance(content, str):
                raise ValueError(
                    f"files object entry for '{path}' must contain string content"
                )
            entries.append({"path": path, "content": content})
        return entries, True
    return [], False


def _parse_generation_payload(
    payload_text: str,
    *,
    fallback_project_name: str,
) -> tuple[str, dict[str, str], bool]:
    # AI-ANCHOR: baseline-coding-json-contract: tolerate wrapper noise while enforcing strict JSON object output for baseline code emission.
    candidate = _strip_outer_markdown_fence(payload_text)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if match is None:
            raise ValueError("unable to parse JSON object payload")
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("expected JSON object payload")

    project_name = _safe_project_name(
        str(parsed.get("project_name", fallback_project_name)).strip()
        or fallback_project_name
    )
    files_source: Any = parsed.get("files")
    files_alias_used = False
    if files_source is None and "file_map" in parsed:
        files_source = parsed.get("file_map")
        files_alias_used = True
    files_raw, files_object_recovery_used = _coerce_files_entries(files_source)
    files_recovery_used = bool(files_alias_used or files_object_recovery_used)
    if not files_raw:
        raise ValueError("files array is required")

    file_map: dict[str, str] = {}
    for entry in files_raw:
        mapping = _as_mapping(entry)
        path = str(mapping.get("path", "")).strip().replace("\\", "/")
        content = mapping.get("content")
        if not path:
            raise ValueError("each file entry requires a non-empty path")
        if not isinstance(content, str):
            raise ValueError(f"file content for '{path}' must be a string")
        if path in file_map:
            raise ValueError(f"duplicate file path '{path}'")
        file_map[path] = content
    return project_name, file_map, files_recovery_used


def _validate_file_map(
    file_map: Mapping[str, str],
    *,
    project_name: str,
    max_files: int,
    unavailable_modules: Sequence[str] = (),
) -> None:
    if len(file_map) > max_files:
        raise ValueError(
            f"files count exceeds max_files budget ({len(file_map)} > {max_files})"
        )

    invalid_paths = [
        path
        for path in file_map
        if (not path.startswith("generator/")) or (".." in Path(path).parts)
    ]
    if invalid_paths:
        raise ValueError(
            f"paths outside allowed generator/ root: {sorted(invalid_paths)}"
        )

    required = _required_llm_paths(project_name)
    missing = [path for path in required if path not in file_map]
    if missing:
        raise ValueError(f"missing required artifacts: {missing}")
    dependency_violations = _runtime_dependency_guard_violations(
        file_map,
        unavailable_modules=unavailable_modules,
    )
    if dependency_violations:
        raise ValueError(
            "runtime dependency guard rejected unavailable modules:\n"
            + "\n".join(f"- {item}" for item in dependency_violations[:8])
        )


def _build_generation_messages(
    *,
    task_id: str,
    project_name: str,
    task_context_block: str,
    max_files: int,
    unavailable_modules: Sequence[str],
) -> list[dict[str, str]]:
    unavailable_text = (
        ", ".join(str(item) for item in unavailable_modules)
        if unavailable_modules
        else "none"
    )
    system = (
        "You are a general-purpose coding agent baseline.\n"
        "Return strict JSON only.\n"
        "Schema:\n"
        "{\n"
        '  "project_name": "snake_case package name",\n'
        '  "files": [{"path": "generator/src/<project>/main.py", "content": "..."}]\n'
        "}\n"
        "Rules:\n"
        "- Include every required path exactly once.\n"
        "- Keep all output paths under generator/.\n"
        "- Runtime compatibility target is minimal: Python stdlib + pyyaml only.\n"
        f"- Treat these modules as unavailable in this runtime: {unavailable_text}.\n"
        "- Do NOT import unavailable modules and do NOT declare them in pyproject dependencies.\n"
        "- main.py must define main(argv) and support --dry-run with --config.\n"
        "- main(argv) must return int 0 for dry-run execution.\n"
        "- default.yaml must include runtime.dry_run_only as boolean and a non-placeholder task_id.\n"
        "- default.yaml must declare non-placeholder data/dataset path signals (dataset_path/data_path/train_path/val_path or datasets entries).\n"
        "- default.yaml should include an eval section with enabled != false and at least one metric whenever evaluation is expected.\n"
        "- Generated code must be importable without network access.\n"
        "- Return files as an ARRAY of objects with path/content fields.\n"
        "- No markdown code fences.\n"
    )
    user = (
        f"Task id: {task_id}\n"
        f"Expected project_name: {project_name}\n"
        f"Max files allowed: {max_files}\n"
        f"Required paths: {list(_required_llm_paths(project_name))}\n\n"
        "Task grounding:\n"
        f"{task_context_block}\n\n"
        "Produce runnable baseline code for this task."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _build_repair_messages(
    *,
    task_id: str,
    project_name: str,
    task_context_block: str,
    max_files: int,
    failure_code: str,
    failure_message: str,
    failure_evidence: Mapping[str, Any],
    unavailable_modules: Sequence[str],
) -> list[dict[str, str]]:
    unavailable_text = (
        ", ".join(str(item) for item in unavailable_modules)
        if unavailable_modules
        else "none"
    )
    system = (
        "You are repairing a failed coding-agent baseline generation.\n"
        "Return strict JSON only using the same schema as before.\n"
        "No markdown and no explanation.\n"
        "Keep all paths under generator/ and include every required path.\n"
        'Return files as an ARRAY of objects: [{"path": "...", "content": "..."}].\n'
        "Do not return files as an object/dictionary.\n"
        "Target minimal runtime compatibility: stdlib + pyyaml only.\n"
        f"Treat these modules as unavailable: {unavailable_text}.\n"
        "Do NOT import unavailable modules and do NOT declare them in pyproject dependencies.\n"
        "Ensure main.py defines main(argv) and supports --dry-run with --config returning int 0.\n"
        "Ensure default.yaml includes runtime.dry_run_only (boolean), non-placeholder task_id, "
        "non-placeholder dataset/data path signals, and eval.enabled plus metrics when evaluation is expected.\n"
    )
    user = (
        f"Task id: {task_id}\n"
        f"Expected project_name: {project_name}\n"
        f"Max files allowed: {max_files}\n"
        f"Required paths: {list(_required_llm_paths(project_name))}\n"
        f"Previous failure code: {failure_code}\n"
        f"Previous failure message: {_bounded_text(failure_message, max_chars=1200)}\n"
        "Failure evidence:\n"
        f"{_bounded_text(json.dumps(dict(failure_evidence), ensure_ascii=True), max_chars=1800)}\n\n"
        "Task grounding:\n"
        f"{task_context_block}\n\n"
        "Regenerate a corrected full file map."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _write_workspace_files(
    *,
    run_dir: Path,
    workspace_rel_root: str,
    file_map: Mapping[str, str],
) -> list[str]:
    written: list[str] = []
    for relative_path in sorted(file_map):
        rel = f"{workspace_rel_root}/{relative_path}"
        _write_text(run_dir / rel, str(file_map[relative_path]))
        written.append(rel)
    return written


def _write_core_test_harness(
    *,
    run_dir: Path,
    workspace_rel_root: str,
    project_name: str,
    intent_expectations: Mapping[str, Any],
    evaluation_profile: str = _EVALUATION_PROFILE_STANDARD,
) -> list[str]:
    # AI-ANCHOR: baseline-coding-core-smoke: deterministic baseline smoke tests keep execution checks reproducible while avoiding verifier-heavy logic.
    normalized_profile = _normalize_evaluation_profile(evaluation_profile)
    conftest_rel = f"{workspace_rel_root}/tester/tests/conftest.py"
    test_imports_rel = f"{workspace_rel_root}/tester/tests/test_imports.py"
    test_smoke_rel = f"{workspace_rel_root}/tester/tests/test_pipeline_smoke.py"
    test_intent_rel = f"{workspace_rel_root}/tester/tests/test_intent_contract.py"
    test_stress_rel = (
        f"{workspace_rel_root}/tester/tests/test_pipeline_stress_contract.py"
    )
    pytest_ini_rel = f"{workspace_rel_root}/tester/pytest.ini"
    run_tests_rel = f"{workspace_rel_root}/tester/run_tests.sh"
    _write_text(
        run_dir / conftest_rel,
        (
            "from __future__ import annotations\n\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            "# AI-ANCHOR: baseline-coding-pytest-import-visibility: keep generated\n"
            "# package import visibility deterministic during pytest collection.\n"
            "src_root = Path(__file__).resolve().parents[2] / 'generator' / 'src'\n"
            "resolved = str(src_root.resolve())\n"
            "if resolved not in sys.path:\n"
            "    sys.path.insert(0, resolved)\n"
        ),
    )
    _write_text(
        run_dir / test_imports_rel,
        (
            "from __future__ import annotations\n\n"
            f"import {project_name}.main as main\n"
            f"import {project_name}.pipeline as pipeline\n"
            f"import {project_name}.data as data\n"
            f"import {project_name}.model as model\n"
            f"import {project_name}.eval as eval_mod\n\n"
            "def test_imports() -> None:\n"
            "    assert hasattr(main, 'main')\n"
            "    assert hasattr(pipeline, '__dict__')\n"
            "    assert hasattr(data, '__dict__')\n"
            "    assert hasattr(model, '__dict__')\n"
            "    assert hasattr(eval_mod, '__dict__')\n"
        ),
    )
    _write_text(
        run_dir / test_smoke_rel,
        (
            "from __future__ import annotations\n\n"
            "from pathlib import Path\n\n"
            f"from {project_name}.main import main\n\n"
            "def test_pipeline_dry_run() -> None:\n"
            "    cfg = Path(__file__).resolve().parents[2] / 'generator' / 'configs' / 'default.yaml'\n"
            "    assert main(['--dry-run', '--config', str(cfg)]) == 0\n"
        ),
    )
    _write_text(
        run_dir / test_intent_rel,
        _intent_contract_test_content(expect_requirements=intent_expectations),
    )
    if normalized_profile == _EVALUATION_PROFILE_CRITIC_STRESS:
        # AI-ANCHOR: baseline-coding-stress-profile: emit deterministic
        # stress-only contract checks without changing standard harness behavior.
        _write_text(
            run_dir / test_stress_rel,
            _stress_intent_contract_test_content(
                expect_requirements=intent_expectations,
            ),
        )
    _write_text(
        run_dir / pytest_ini_rel,
        "[pytest]\ntestpaths = tester/tests\naddopts = -q\n",
    )
    _write_text(
        run_dir / run_tests_rel,
        "#!/usr/bin/env sh\nset -eu\npython -m pytest tester/tests -q\n",
    )
    return [
        conftest_rel,
        test_imports_rel,
        test_smoke_rel,
        test_intent_rel,
        *(
            [test_stress_rel]
            if normalized_profile == _EVALUATION_PROFILE_CRITIC_STRESS
            else []
        ),
        pytest_ini_rel,
        run_tests_rel,
    ]


def _validate_main_entrypoint_contract(
    *,
    workspace_root: Path,
    project_name: str,
) -> tuple[bool, str | None]:
    main_path = workspace_root / "generator" / "src" / project_name / "main.py"
    if not main_path.exists():
        return False, f"entrypoint contract invalid: missing {main_path.as_posix()}"
    source = main_path.read_text(encoding="utf-8")
    lowered = source.lower()
    try:
        module_ast = ast.parse(source, filename=str(main_path))
    except SyntaxError as exc:
        return (
            False,
            f"entrypoint contract invalid: syntax error in main.py ({exc.msg})",
        )
    main_nodes = [
        node
        for node in module_ast.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    ]
    if not main_nodes:
        return False, "entrypoint contract invalid: main(...) function is missing"
    main_node = main_nodes[-1]
    accepts_argv = bool(main_node.args.args or main_node.args.vararg)
    # AI-ANCHOR: baseline-coding-entrypoint-contract: enforce lightweight
    # callable entrypoint shape before execution checks so dry-run expectations
    # are explicit and failures are evidence-rich.
    if not accepts_argv:
        return (
            False,
            "entrypoint contract invalid: main must accept argv-style arguments",
        )
    if "--dry-run" not in lowered and "dry_run" not in lowered:
        return False, "entrypoint contract invalid: main must handle --dry-run"
    if "--config" not in lowered and "config" not in lowered:
        return False, "entrypoint contract invalid: main must handle --config"
    parameter_names = {arg.arg for arg in main_node.args.args}
    if main_node.args.vararg is not None and main_node.args.vararg.arg:
        parameter_names.add(main_node.args.vararg.arg)

    def _references_entrypoint_args(node: ast.AST) -> bool:
        if isinstance(node, ast.Constant):
            return False
        return any(
            isinstance(inner, ast.Name) and inner.id in parameter_names
            for inner in ast.walk(node)
        )

    # AI-ANCHOR: baseline-entrypoint-argv-routing: reject argparse parse calls
    # that ignore main(argv), because they bind to ambient sys.argv under pytest
    # and cause avoidable integration failures in baseline harnesses.
    for call in ast.walk(main_node):
        if not isinstance(call, ast.Call):
            continue
        func = call.func
        if not isinstance(func, ast.Attribute):
            continue
        if func.attr not in {"parse_args", "parse_known_args", "parse_intermixed_args"}:
            continue
        candidate_arg: ast.AST | None = None
        if call.args:
            candidate_arg = call.args[0]
        else:
            for keyword in call.keywords:
                if keyword.arg == "args":
                    candidate_arg = keyword.value
                    break
        if candidate_arg is None:
            return (
                False,
                "entrypoint contract invalid: parser.parse_args must consume argv input",
            )
        if isinstance(candidate_arg, ast.Constant) and candidate_arg.value is None:
            return (
                False,
                "entrypoint contract invalid: parser.parse_args must consume argv input",
            )
        if isinstance(candidate_arg, (ast.List, ast.Tuple)) and not candidate_arg.elts:
            return (
                False,
                "entrypoint contract invalid: parser.parse_args must consume argv input",
            )
        if not _references_entrypoint_args(candidate_arg):
            return (
                False,
                "entrypoint contract invalid: parser.parse_args must consume argv input",
            )
    return True, None


def _probe_import(
    *,
    workspace_root: Path,
    project_name: str,
) -> tuple[bool, str | None]:
    package_src = workspace_root / "generator" / "src"
    package_root = package_src / project_name
    main_path = package_root / "main.py"
    if not main_path.exists():
        return False, f"missing entrypoint file: {main_path.as_posix()}"
    if not (package_root / "__init__.py").exists():
        return (
            False,
            f"missing package init: {(package_root / '__init__.py').as_posix()}",
        )
    module_name = f"{project_name}.main"
    prefix = f"{project_name}."
    import_path = str(package_src.resolve())
    prior_modules = {
        name: module
        for name, module in list(sys.modules.items())
        if name == project_name or name.startswith(prefix)
    }
    try:
        sys.path.insert(0, import_path)
        importlib.invalidate_caches()
        for name in prior_modules:
            sys.modules.pop(name, None)
        importlib.import_module(module_name)
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        loaded_names = [
            name
            for name in list(sys.modules)
            if name == project_name or name.startswith(prefix)
        ]
        for name in loaded_names:
            sys.modules.pop(name, None)
        for name, module in prior_modules.items():
            sys.modules[name] = module
        if sys.path and sys.path[0] == import_path:
            sys.path.pop(0)
        else:
            try:
                sys.path.remove(import_path)
            except ValueError:
                pass


def _probe_dry_run(
    *,
    workspace_root: Path,
    project_name: str,
) -> tuple[bool, str | None]:
    package_src = workspace_root / "generator" / "src"
    config_path = workspace_root / "generator" / "configs" / "default.yaml"
    if not config_path.exists():
        return False, f"missing config file: {config_path.as_posix()}"
    module_name = f"{project_name}.main"
    prefix = f"{project_name}."
    import_path = str(package_src.resolve())
    prior_modules = {
        name: module
        for name, module in list(sys.modules.items())
        if name == project_name or name.startswith(prefix)
    }
    try:
        sys.path.insert(0, import_path)
        importlib.invalidate_caches()
        for name in prior_modules:
            sys.modules.pop(name, None)
        module = importlib.import_module(module_name)
        entrypoint = getattr(module, "main", None)
        if not callable(entrypoint):
            return False, "entrypoint main(...) is missing or not callable"
        result = entrypoint(["--dry-run", "--config", str(config_path)])
        try:
            code = int(result)
        except (TypeError, ValueError):
            return False, f"dry-run returned non-integer result: {result!r}"
        if code != 0:
            return False, f"dry-run returned non-zero exit code: {code}"
        return True, None
    except SystemExit as exc:
        return False, f"SystemExit: {exc}"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        loaded_names = [
            name
            for name in list(sys.modules)
            if name == project_name or name.startswith(prefix)
        ]
        for name in loaded_names:
            sys.modules.pop(name, None)
        for name, module in prior_modules.items():
            sys.modules[name] = module
        if sys.path and sys.path[0] == import_path:
            sys.path.pop(0)
        else:
            try:
                sys.path.remove(import_path)
            except ValueError:
                pass


def _run_pytest(workspace_root: Path) -> dict[str, Any]:
    src_root = workspace_root / "generator" / "src"
    if not src_root.exists():
        return {
            "executed": False,
            "passed": False,
            "returncode": None,
            "stdout_excerpt": "",
            "stderr_excerpt": "",
            "error": f"missing generated source root: {src_root.as_posix()}",
        }
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    resolved_src = str(src_root.resolve())
    existing_pythonpath = str(env.get("PYTHONPATH", "")).strip()
    env["PYTHONPATH"] = (
        f"{resolved_src}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else resolved_src
    )
    # AI-ANCHOR: baseline-coding-pytest-env-alignment: align pytest import
    # environment to the same resolved source root used by import and dry-run probes.
    env["SPEC2VISION_BASELINE_SRC_ROOT"] = resolved_src
    command = [
        sys.executable,
        "-m",
        "pytest",
        "tester/tests",
        "-q",
        "-p",
        "no:cacheprovider",
        "--basetemp",
        str((workspace_root / ".pytest_tmp").resolve()),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(workspace_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "executed": False,
            "passed": False,
            "returncode": None,
            "stdout_excerpt": _bounded_text(str(exc.stdout or ""), max_chars=2000),
            "stderr_excerpt": _bounded_text(str(exc.stderr or ""), max_chars=2000),
            "error": f"pytest timeout: {exc}",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "executed": False,
            "passed": False,
            "returncode": None,
            "stdout_excerpt": "",
            "stderr_excerpt": "",
            "error": f"pytest execution failed: {type(exc).__name__}: {exc}",
        }
    stdout = str(completed.stdout or "")
    stderr = str(completed.stderr or "")
    return {
        "executed": True,
        "passed": completed.returncode == 0,
        "returncode": int(completed.returncode),
        "stdout_excerpt": _bounded_text(stdout, max_chars=3000),
        "stderr_excerpt": _bounded_text(stderr, max_chars=3000),
        "error": ""
        if completed.returncode == 0
        else "pytest returned non-zero exit code",
    }


def _checks_score(
    checks: Mapping[str, Any],
) -> tuple[int, int, int, int, int, int, int]:
    # AI-ANCHOR: baseline-coding-best-attempt-scoring: deterministic ranking
    # keeps bounded repair outcomes comparable so later regressions do not
    # overwrite a stronger earlier checked attempt.
    return (
        int(bool(checks.get("tests_passed"))),
        int(bool(checks.get("pipeline_runnable"))),
        int(bool(checks.get("generated_tests_passed"))),
        int(bool(checks.get("core_checks_passed"))),
        int(bool(checks.get("dry_run_ok"))),
        int(bool(checks.get("importable"))),
        int(bool(checks.get("pytest_executed"))),
    )


def _is_better_checks(
    candidate: Mapping[str, Any], incumbent: Mapping[str, Any]
) -> bool:
    if not candidate:
        return False
    if not incumbent:
        return True
    return _checks_score(candidate) > _checks_score(incumbent)


def _run_core_checks(
    *,
    workspace_root: Path,
    project_name: str,
) -> dict[str, Any]:
    entrypoint_contract_ok, entrypoint_contract_error = (
        _validate_main_entrypoint_contract(
            workspace_root=workspace_root,
            project_name=project_name,
        )
    )
    importable, import_error = _probe_import(
        workspace_root=workspace_root,
        project_name=project_name,
    )
    if entrypoint_contract_ok and importable:
        dry_run_ok, dry_run_error = _probe_dry_run(
            workspace_root=workspace_root,
            project_name=project_name,
        )
    else:
        dry_run_ok = False
        dry_run_error = (
            entrypoint_contract_error
            if entrypoint_contract_error is not None
            else "dry-run skipped because import probe failed"
        )
    pytest_payload = _run_pytest(workspace_root)
    generated_tests_passed = bool(pytest_payload.get("passed"))
    tests_executed = bool(pytest_payload.get("executed"))
    core_checks_passed = bool(importable and dry_run_ok)
    tests_passed = bool(core_checks_passed and generated_tests_passed)
    pipeline_runnable = bool(importable and tests_passed)
    return {
        "project_name": project_name,
        "entrypoint_contract_ok": entrypoint_contract_ok,
        "entrypoint_contract_error_excerpt": (
            ""
            if entrypoint_contract_error is None
            else _bounded_text(entrypoint_contract_error)
        ),
        "importable": importable,
        "import_error_excerpt": ""
        if import_error is None
        else _bounded_text(import_error),
        "dry_run_ok": dry_run_ok,
        "dry_run_error_excerpt": ""
        if dry_run_error is None
        else _bounded_text(dry_run_error),
        "pytest_executed": tests_executed,
        "pytest_passed": generated_tests_passed,
        "pytest_returncode": pytest_payload.get("returncode"),
        "pytest_stdout_excerpt": str(pytest_payload.get("stdout_excerpt", "")),
        "pytest_stderr_excerpt": str(pytest_payload.get("stderr_excerpt", "")),
        "pytest_error": str(pytest_payload.get("error", "")),
        "core_checks_passed": core_checks_passed,
        "generated_tests_passed": generated_tests_passed,
        "tests_passed": tests_passed,
        "pipeline_runnable": pipeline_runnable,
    }


def _failure_from_checks(checks: Mapping[str, Any]) -> tuple[str, str]:
    if not bool(checks.get("importable")):
        return (
            "RUNTIME_IMPORT_ERROR",
            str(checks.get("import_error_excerpt", "generated import probe failed")),
        )
    if not bool(checks.get("entrypoint_contract_ok", True)):
        return (
            "INTEGRATION_FAILURE",
            str(
                checks.get(
                    "entrypoint_contract_error_excerpt",
                    "entrypoint contract invalid",
                )
            ),
        )
    if not bool(checks.get("dry_run_ok")):
        return (
            "INTEGRATION_FAILURE",
            str(checks.get("dry_run_error_excerpt", "dry-run check failed")),
        )
    if bool(checks.get("pytest_executed")) and not bool(checks.get("pytest_passed")):
        return (
            "PYTEST_FAILED",
            str(checks.get("pytest_error", "pytest failed")) or "pytest failed",
        )
    return (
        "ROLE_EXECUTION_FAILED",
        "core checks did not reach runnable/test-passing state",
    )


def _dominant_failure_signal(findings: Sequence[Any]) -> tuple[str | None, str | None]:
    if not findings:
        return None, None
    code_counter: Counter[str] = Counter()
    for finding in findings:
        code = str(getattr(finding, "code", "")).strip()
        if code:
            code_counter[code] += 1
    if not code_counter:
        return None, None
    dominant_code = sorted(code_counter.items(), key=lambda item: (-item[1], item[0]))[
        0
    ][0]
    stage_counter: Counter[str] = Counter()
    for finding in findings:
        if str(getattr(finding, "code", "")).strip() != dominant_code:
            continue
        stage = str(getattr(finding, "stage", "")).strip()
        if stage:
            stage_counter[stage] += 1
    dominant_stage = (
        sorted(stage_counter.items(), key=lambda item: (-item[1], item[0]))[0][0]
        if stage_counter
        else None
    )
    return dominant_code, dominant_stage


def _artifact_kind_from_path(artifact_kind: Any, relative_path: str) -> Any:
    lowered = relative_path.lower()
    if lowered.endswith(".json"):
        return artifact_kind.JSON
    if lowered.endswith(".md"):
        return artifact_kind.REPORT
    if lowered.endswith(".txt") or lowered.endswith(".log"):
        return artifact_kind.LOG
    return artifact_kind.FILE


def _derive_run_outcome(
    *,
    run_dir: Path,
    workspace_rel_root: str,
    project_name: str,
    checks: Mapping[str, Any],
    findings: Sequence[Any],
    semantic_eval: Mapping[str, Any],
    evaluation_profile: str = _EVALUATION_PROFILE_STANDARD,
    terminal_failure_code: str | None = None,
    terminal_failure_stage: str | None = None,
) -> dict[str, Any]:
    required_generator_paths = [
        f"{workspace_rel_root}/{path}" for path in _required_llm_paths(project_name)
    ]
    required_tester_paths = [
        f"{workspace_rel_root}/{path}"
        for path in _core_tester_paths_for_profile(evaluation_profile)
    ]
    required_generator_artifacts_present = all(
        (run_dir / relative_path).exists() for relative_path in required_generator_paths
    )
    required_tester_artifacts_present = all(
        (run_dir / relative_path).exists() for relative_path in required_tester_paths
    )
    generator_static_checks_ran = bool(checks)
    generator_importable = bool(checks.get("importable"))
    tests_generated = required_tester_artifacts_present
    tests_executed = bool(checks.get("pytest_executed"))
    core_checks_passed = bool(checks.get("core_checks_passed"))
    generated_tests_passed = bool(checks.get("generated_tests_passed"))
    tests_passed = bool(checks.get("tests_passed"))
    pipeline_runnable = bool(checks.get("pipeline_runnable"))
    artifact_complete = bool(
        required_generator_artifacts_present
        and required_tester_artifacts_present
        and generator_static_checks_ran
        and tests_generated
    )
    spec_violation_codes = {
        "SPEC_REQUIRED_FIELD_MISSING",
        "SPEC_REQUIRED_ARTIFACT_MISSING",
        "SPEC_VALIDATION_ERROR",
        "CONTRACT_OUTPUT_MISSING",
    }
    spec_constraints_heuristically_satisfied = not any(
        str(getattr(finding, "code", "")).strip() in spec_violation_codes
        for finding in findings
    )
    dominant_diagnostic_code, dominant_diagnostic_stage = _dominant_failure_signal(
        findings
    )
    blocker_code: str | None = None
    blocker_stage: str | None = None
    if terminal_failure_code and str(terminal_failure_code).strip():
        blocker_code = str(terminal_failure_code).strip()
        blocker_stage = (
            str(terminal_failure_stage).strip()
            if terminal_failure_stage and str(terminal_failure_stage).strip()
            else dominant_diagnostic_stage
        )
    elif not tests_passed:
        blocker_code = dominant_diagnostic_code
        blocker_stage = dominant_diagnostic_stage
    semantic_aligned = semantic_eval.get("aligned")
    semantic_available = isinstance(semantic_aligned, bool)
    normalized_profile = _normalize_evaluation_profile(evaluation_profile)
    return {
        "evaluation_profile": normalized_profile,
        "artifact_complete": artifact_complete,
        "required_generator_artifacts_present": required_generator_artifacts_present,
        "required_tester_artifacts_present": required_tester_artifacts_present,
        "generator_static_checks_ran": generator_static_checks_ran,
        "generator_importable": generator_importable,
        "tests_generated": tests_generated,
        "tests_executed": tests_executed,
        "tests_passed": tests_passed,
        "core_checks_passed": core_checks_passed,
        "generated_tests_passed": generated_tests_passed,
        "pipeline_runnable": pipeline_runnable,
        "spec_constraints_heuristically_satisfied": spec_constraints_heuristically_satisfied,
        "dominant_failure_code": blocker_code,
        "dominant_stage": blocker_stage,
        "dominant_diagnostic_code": dominant_diagnostic_code,
        "dominant_diagnostic_stage": dominant_diagnostic_stage,
        "task_semantically_aligned": semantic_aligned,
        "semantic_alignment_available": semantic_available,
        "semantic_alignment_status": str(semantic_eval.get("status", "unavailable")),
    }


def run_coding_agent_baseline(
    *,
    task_id: str,
    db_path: Path,
    artifact_root: Path,
    max_steps: int = 3,
    max_repairs: int = 2,
    max_files: int = 16,
    fail_at_step: int = -1,
    repeat_index: int = 0,
    repeat_count: int = 1,
    repeat_seed: int | str | None = None,
    repeat_group_id: str | None = None,
    evaluation_profile: str = _EVALUATION_PROFILE_STANDARD,
    baseline_mode: str = "coding_agent",
    runner_name: str = "coding_agent_runner",
    llm_role_name: str = "coding_agent_baseline",
    run_id_prefix: str = "baseline-coding",
    spec_aware: bool = False,
    prompt_profile: str | None = None,
) -> str:
    (
        Artifact,
        RoleStep,
        RunContract,
        AgentRole,
        ArtifactKind,
        RoleStepStatus,
        RunStatus,
        build_failure_summary,
        normalize_finding,
        render_failure_summary_markdown,
    ) = _core_symbols()
    LLMClient, LLMClientError = _llm_symbols()

    started_at = _utc_now()
    run_id = f"{run_id_prefix}-{uuid4().hex[:12]}"
    store = RunStore(db_path=db_path, artifact_root=artifact_root)
    run_dir = artifact_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    mode = str(baseline_mode).strip() or "coding_agent"
    role = AgentRole.GENERATOR
    resolved_prompt_profile = (
        str(prompt_profile).strip().lower()
        if prompt_profile is not None
        else ("spec_aware" if spec_aware else "generic")
    )
    if resolved_prompt_profile not in _SUPPORTED_BASELINE_PROMPT_PROFILES:
        raise ValueError(
            "unsupported baseline prompt profile "
            f"{resolved_prompt_profile!r}; expected one of "
            f"{sorted(_SUPPORTED_BASELINE_PROMPT_PROFILES)}"
        )
    if resolved_prompt_profile == "spec_aware":
        condition_title = "Contract-Spec Single-Agent Baseline"
        condition_summary = (
            "This executable single-agent baseline sees a derived visible "
            "task/spec contract plus bounded normalized CV-Spec content, but it "
            "does not receive layered context, history context, role handoffs, "
            "or architect artifacts."
        )
    elif resolved_prompt_profile == "source_spec":
        condition_title = "Source-Spec Single-Agent Baseline"
        condition_summary = (
            "This executable single-agent baseline sees the complete "
            "catalog-resolved source specification directly, shares the same "
            "bounded single-agent execution harness as the other coding "
            "baselines, and does not use layered context, history context, "
            "role handoffs, architect artifacts, critic artifacts, or "
            "full-context config alignment."
        )
    else:
        condition_title = "Lightweight-Task Single-Agent Baseline"
        condition_summary = (
            "This executable single-agent baseline receives lightweight task "
            "grounding only, and it does not receive normalized task/spec "
            "contracts, layered context, history context, role handoffs, or "
            "architect artifacts."
        )

    attempt_limit = max(1, int(max_steps))
    repair_budget = max(0, int(max_repairs))
    file_budget = max(8, int(max_files))
    normalized_evaluation_profile = _normalize_evaluation_profile(evaluation_profile)

    run = RunContract(
        run_id=run_id,
        task_id=task_id,
        status=RunStatus.RUNNING,
        created_at=started_at,
        updated_at=started_at,
        cv_spec_version="baseline/v0",
        logs=[f"{mode} baseline runner started"],
        config_snapshot={
            "runner": runner_name,
            "mode": mode,
            "max_steps": attempt_limit,
            "max_repairs": repair_budget,
            "max_files": file_budget,
            "fail_at_step": int(fail_at_step),
            "llm_client": "spec2vision_agent_runtime.LLMClient",
            "prompt_profile": resolved_prompt_profile,
            "repeat_index": int(repeat_index),
            "repeat_count": int(repeat_count),
            "repeat_seed": repeat_seed,
            "repeat_group_id": repeat_group_id,
            "evaluation_profile": normalized_evaluation_profile,
        },
    )
    store.create_run(run)

    base_rel = f"baselines/{mode}"
    workspace_rel_root = f"{base_rel}/workspace"
    notes_rel = f"{base_rel}/run_notes.md"
    trace_rel = f"{base_rel}/trace.json"
    logs_rel = f"{base_rel}/logs.txt"
    run_json_rel = f"{base_rel}/run.json"
    semantic_eval_rel = f"{base_rel}/semantic_eval.json"
    notes_path = run_dir / notes_rel
    trace_path = run_dir / trace_rel
    logs_path = run_dir / logs_rel
    run_json_path = run_dir / run_json_rel
    workspace_root = run_dir / workspace_rel_root

    repo_root = Path(__file__).resolve().parents[2]
    task_context = load_task_context(task_id=task_id, repo_root=repo_root)
    intent_expectations = _intent_expectations_from_task_context(task_context)
    task_context_block = render_task_context_block(task_context)

    llm_client = LLMClient()
    project_name = _safe_project_name(task_id)
    final_project_name = project_name
    unavailable_modules = _runtime_unavailable_modules()

    attempt_events: list[dict[str, Any]] = []
    llm_artifact_paths: list[str] = []
    visible_contract_artifact_paths: list[str] = []
    registered_artifacts: set[str] = set()
    log_lines = [
        f"{mode} baseline runner started",
        f"task_id={task_id}",
        f"mode={mode}",
        f"prompt_profile={resolved_prompt_profile}",
        f"max_steps={attempt_limit}",
        f"max_repairs={repair_budget}",
        f"max_files={file_budget}",
        f"evaluation_profile={normalized_evaluation_profile}",
        f"runtime_unavailable_modules={list(unavailable_modules)}",
    ]
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_llm_latency_ms = 0.0

    terminal_failure_code: str | None = None
    terminal_failure_message = ""
    terminal_failure_evidence: list[str] = []
    last_checks: dict[str, Any] = {}
    best_checks: dict[str, Any] = {}
    best_checks_attempt_index: int | None = None
    best_checks_rel_path: str | None = None
    best_project_name = final_project_name
    last_attempt_failure_code: str | None = None
    last_attempt_failure_message = ""
    repairs_used = 0
    completed_success = False
    last_failure_payload: dict[str, Any] = {
        "failure_code": "",
        "failure_message": "",
        "failure_evidence": {},
    }

    def _register_artifact(
        *,
        relative_path: str,
        artifact_role: Any,
        kind: Any,
        description: str,
    ) -> Any:
        artifact = _artifact(
            artifact_cls=Artifact,
            run_id=run_id,
            role=artifact_role,
            relative_path=relative_path,
            kind=kind,
            description=description,
        )
        if relative_path not in registered_artifacts:
            store.add_artifact(run_id, artifact)
            registered_artifacts.add(relative_path)
        return artifact

    try:
        if resolved_prompt_profile == "spec_aware":
            prompt_bundle = _spec_aware_prompt_bundle_from_task_context(task_context)
            task_context_block = _render_spec_aware_task_context_block(prompt_bundle)
            spec_source_rel = f"{base_rel}/spec_source.yaml"
            normalized_spec_rel = f"{base_rel}/normalized_spec.json"
            spec_requirements_rel = f"{base_rel}/spec_requirements.json"
            task_context_rel = f"{base_rel}/task_context.txt"
            visible_contract_artifact_paths = [
                spec_source_rel,
                normalized_spec_rel,
                spec_requirements_rel,
                task_context_rel,
            ]
            _write_text(
                run_dir / spec_source_rel,
                str(prompt_bundle.get("raw_spec_text", "")),
            )
            _register_artifact(
                relative_path=spec_source_rel,
                artifact_role=role,
                kind=ArtifactKind.FILE,
                description="spec-aware coding baseline raw task spec source",
            )
            _write_json(
                run_dir / normalized_spec_rel,
                _as_mapping(prompt_bundle.get("normalized_spec")),
            )
            _register_artifact(
                relative_path=normalized_spec_rel,
                artifact_role=role,
                kind=ArtifactKind.JSON,
                description="spec-aware coding baseline normalized spec contract",
            )
            _write_json(
                run_dir / spec_requirements_rel,
                _as_mapping(prompt_bundle.get("prompt_contract")),
            )
            _register_artifact(
                relative_path=spec_requirements_rel,
                artifact_role=role,
                kind=ArtifactKind.JSON,
                description="spec-aware coding baseline visible task/spec requirements",
            )
            _write_text(run_dir / task_context_rel, task_context_block)
            _register_artifact(
                relative_path=task_context_rel,
                artifact_role=role,
                kind=ArtifactKind.FILE,
                description="spec-aware coding baseline rendered task/spec context",
            )
        elif resolved_prompt_profile == "source_spec":
            prompt_bundle = _source_spec_prompt_bundle_from_task_context(task_context)
            task_context_block = _render_source_spec_task_context_block(prompt_bundle)
            spec_source_rel = f"{base_rel}/source_spec.yaml"
            prompt_rel = f"{base_rel}/prompt.txt"
            prompt_manifest_rel = f"{base_rel}/prompt_input_manifest.json"
            evaluator_expectations_rel = f"{base_rel}/evaluator_expectations.json"
            visible_contract_artifact_paths = [
                spec_source_rel,
                prompt_rel,
                prompt_manifest_rel,
                evaluator_expectations_rel,
            ]
            _write_text(
                run_dir / spec_source_rel,
                str(prompt_bundle.get("raw_spec_text", "")),
            )
            _register_artifact(
                relative_path=spec_source_rel,
                artifact_role=role,
                kind=ArtifactKind.FILE,
                description="source-spec baseline catalog-resolved source specification",
            )
            prompt_input_manifest = _source_spec_prompt_input_manifest(
                task_context=task_context,
                prompt_bundle=prompt_bundle,
            )
            _write_json(run_dir / prompt_manifest_rel, prompt_input_manifest)
            _register_artifact(
                relative_path=prompt_manifest_rel,
                artifact_role=role,
                kind=ArtifactKind.JSON,
                description="source-spec baseline prompt input manifest",
            )
            _write_json(
                run_dir / evaluator_expectations_rel,
                {
                    "task_id": task_id,
                    "condition": mode,
                    "prompt_profile": resolved_prompt_profile,
                    "intent_expectations": intent_expectations,
                    "required_generator_paths": list(_required_llm_paths(project_name)),
                    "runtime_contract": {
                        "dry_run_required": True,
                        "config_flag_required": True,
                        "max_files": file_budget,
                    },
                },
            )
            _register_artifact(
                relative_path=evaluator_expectations_rel,
                artifact_role=AgentRole.TESTER,
                kind=ArtifactKind.JSON,
                description="source-spec baseline evaluator expectations",
            )
        # AI-ANCHOR: baseline-coding-bounded-loop: bounded single-agent generation + repair provides a fairer baseline without adopting spec2vision multi-role orchestration.
        for attempt in range(attempt_limit):
            if fail_at_step == attempt:
                raise RuntimeError(f"forced failure at step {attempt}")

            is_repair = attempt > 0
            stage_label = "repair" if is_repair else "plan"
            instruction_rel = (
                f"{base_rel}/iterations/attempt-{attempt:02d}-{stage_label}.md"
            )
            llm_call_rel = f"{base_rel}/llm_calls/attempt-{attempt:02d}-call-01.json"
            response_rel = f"{base_rel}/iterations/attempt-{attempt:02d}-response.txt"
            checks_rel = f"{base_rel}/iterations/attempt-{attempt:02d}-checks.json"
            checks_payload: dict[str, Any] = {}
            step_failure_code: str | None = None
            step_failure_message = ""

            if is_repair:
                messages = _build_repair_messages(
                    task_id=task_id,
                    project_name=project_name,
                    task_context_block=task_context_block,
                    max_files=file_budget,
                    failure_code=str(last_failure_payload.get("failure_code", "")),
                    failure_message=str(
                        last_failure_payload.get("failure_message", "")
                    ),
                    failure_evidence=_as_mapping(
                        last_failure_payload.get("failure_evidence")
                    ),
                    unavailable_modules=unavailable_modules,
                )
            else:
                messages = _build_generation_messages(
                    task_id=task_id,
                    project_name=project_name,
                    task_context_block=task_context_block,
                    max_files=file_budget,
                    unavailable_modules=unavailable_modules,
                )

            instruction_dump = (
                f"SYSTEM\n------\n{messages[0]['content']}\n\n"
                f"USER\n----\n{messages[1]['content']}\n"
            )
            _write_text(run_dir / instruction_rel, instruction_dump)
            if resolved_prompt_profile == "source_spec" and attempt == 0:
                prompt_rel = f"{base_rel}/prompt.txt"
                _write_text(run_dir / prompt_rel, instruction_dump)
                _register_artifact(
                    relative_path=prompt_rel,
                    artifact_role=role,
                    kind=ArtifactKind.REPORT,
                    description="source-spec baseline initial prompt snapshot",
                )

            step_start = _utc_now()
            response_text = ""
            llm_response: Any | None = None
            schema_recovery_used = False
            try:
                llm_response = llm_client.complete(
                    messages=messages,
                    metadata={
                        "role": llm_role_name,
                        "run_id": run_id,
                        "task_id": task_id,
                        "attempt_index": attempt,
                        "stage": stage_label,
                        "response_format": {"type": "json_object"},
                    },
                )
            except LLMClientError as exc:
                step_failure_code = "LLM_CALL_FAILED"
                step_failure_message = str(exc)
                failure_call_record = (
                    dict(exc.call_record)
                    if isinstance(exc.call_record, Mapping)
                    else {}
                )
                if failure_call_record:
                    _write_json(run_dir / llm_call_rel, failure_call_record)
                    llm_artifact_paths.append(llm_call_rel)
            else:
                response_text = llm_response.text
                total_prompt_tokens += llm_response.usage.prompt_tokens
                total_completion_tokens += llm_response.usage.completion_tokens
                total_llm_latency_ms += llm_response.latency_ms
                _write_json(run_dir / llm_call_rel, llm_response.call_record)
                _write_text(
                    run_dir / response_rel,
                    response_text.strip()
                    if response_text.strip()
                    else "(empty response)\n",
                )
                llm_artifact_paths.extend([instruction_rel, llm_call_rel, response_rel])

                try:
                    parsed_project_name, file_map, schema_recovery_used = (
                        _parse_generation_payload(
                            response_text,
                            fallback_project_name=project_name,
                        )
                    )
                    _validate_file_map(
                        file_map,
                        project_name=parsed_project_name,
                        max_files=file_budget,
                        unavailable_modules=unavailable_modules,
                    )
                except ValueError as exc:
                    message = str(exc)
                    if "outside allowed" in message:
                        step_failure_code = "LLM_HALLUCINATED_PATHS"
                    elif "missing required artifacts" in message:
                        step_failure_code = "LLM_MISSING_REQUIRED_ARTIFACTS"
                    elif (
                        "runtime dependency guard rejected unavailable modules"
                        in message
                    ):
                        step_failure_code = "RUNTIME_DEPENDENCY_MISSING"
                    else:
                        step_failure_code = "LLM_OUTPUT_SCHEMA_INVALID"
                    step_failure_message = message
                else:
                    project_name = parsed_project_name
                    final_project_name = parsed_project_name
                    _write_workspace_files(
                        run_dir=run_dir,
                        workspace_rel_root=workspace_rel_root,
                        file_map=file_map,
                    )
                    _write_core_test_harness(
                        run_dir=run_dir,
                        workspace_rel_root=workspace_rel_root,
                        project_name=project_name,
                        intent_expectations=intent_expectations,
                        evaluation_profile=normalized_evaluation_profile,
                    )
                    checks_payload = _run_core_checks(
                        workspace_root=workspace_root,
                        project_name=project_name,
                    )
                    last_checks = dict(checks_payload)
                    _write_json(run_dir / checks_rel, checks_payload)
                    if _is_better_checks(checks_payload, best_checks):
                        best_checks = dict(checks_payload)
                        best_checks_attempt_index = int(attempt)
                        best_checks_rel_path = checks_rel
                        best_project_name = project_name
                    if bool(checks_payload.get("pipeline_runnable")) and bool(
                        checks_payload.get("tests_passed")
                    ):
                        completed_success = True
                    else:
                        step_failure_code, step_failure_message = _failure_from_checks(
                            checks_payload
                        )

            step_end = _utc_now()
            duration_ms = (step_end - step_start).total_seconds() * 1000

            step_artifacts: list[Any] = [
                _register_artifact(
                    relative_path=instruction_rel,
                    artifact_role=role,
                    kind=ArtifactKind.REPORT,
                    description=f"coding baseline attempt {attempt} prompt",
                )
            ]
            if llm_response is not None:
                step_artifacts.append(
                    _register_artifact(
                        relative_path=llm_call_rel,
                        artifact_role=role,
                        kind=ArtifactKind.JSON,
                        description=f"coding baseline llm transcript attempt {attempt}",
                    )
                )
                step_artifacts.append(
                    _register_artifact(
                        relative_path=response_rel,
                        artifact_role=role,
                        kind=ArtifactKind.FILE,
                        description=f"coding baseline llm response attempt {attempt}",
                    )
                )
            if checks_payload:
                step_artifacts.append(
                    _register_artifact(
                        relative_path=checks_rel,
                        artifact_role=AgentRole.TESTER,
                        kind=ArtifactKind.JSON,
                        description=f"coding baseline deterministic checks attempt {attempt}",
                    )
                )

            step_status = (
                RoleStepStatus.SUCCESS
                if step_failure_code is None and completed_success
                else RoleStepStatus.FAILED
            )
            summary = (
                f"coding baseline attempt {attempt + 1} succeeded"
                if step_status == RoleStepStatus.SUCCESS
                else f"coding baseline attempt {attempt + 1} failed ({step_failure_code or 'unknown'})"
            )
            log_lines.append(
                " ".join(
                    [
                        f"attempt={attempt}",
                        f"stage={stage_label}",
                        f"duration_ms={duration_ms:.3f}",
                        f"status={step_status.value}",
                        f"failure_code={step_failure_code or 'none'}",
                        f"schema_recovery={schema_recovery_used}",
                    ]
                )
            )
            store.append_step(
                run_id,
                RoleStep(
                    run_id=run_id,
                    role=role,
                    attempt_index=attempt,
                    status=step_status,
                    started_at=step_start,
                    ended_at=step_end,
                    duration_ms=duration_ms,
                    summary=summary,
                    log=(
                        "single-agent coding baseline attempt"
                        if step_failure_code is None
                        else _bounded_text(step_failure_message, max_chars=1500)
                    ),
                    artifacts=step_artifacts,
                    input_summary={
                        "mode": mode,
                        "stage": stage_label,
                        "repair_attempt": bool(is_repair),
                        "estimated_tokens_prompt": (
                            llm_response.usage.prompt_tokens
                            if llm_response is not None
                            else 0
                        ),
                        "estimated_tokens_output": (
                            llm_response.usage.completion_tokens
                            if llm_response is not None
                            else 0
                        ),
                        "llm_call_count": 1 if llm_response is not None else 0,
                        "llm_latency_ms": llm_response.latency_ms
                        if llm_response is not None
                        else 0.0,
                        "llm_total_tokens": llm_response.usage.total_tokens
                        if llm_response is not None
                        else 0,
                        "llm_tokens_estimated": llm_response.usage.estimated
                        if llm_response is not None
                        else True,
                    },
                ),
            )
            attempt_events.append(
                {
                    "attempt": attempt,
                    "stage": stage_label,
                    "status": step_status.value,
                    "failure_code": step_failure_code,
                    "failure_message": _bounded_text(
                        step_failure_message, max_chars=1500
                    ),
                    "started_at": step_start.isoformat(),
                    "ended_at": step_end.isoformat(),
                    "duration_ms": duration_ms,
                    "checks": checks_payload,
                    "schema_recovery_used": schema_recovery_used,
                }
            )
            if completed_success:
                break

            if step_failure_code is None:
                step_failure_code = "ROLE_EXECUTION_FAILED"
                step_failure_message = "attempt did not produce runnable artifacts"
            last_attempt_failure_code = step_failure_code
            last_attempt_failure_message = step_failure_message
            last_failure_payload = {
                "failure_code": step_failure_code,
                "failure_message": step_failure_message,
                "failure_evidence": {
                    "attempt": attempt,
                    "stage": stage_label,
                    "checks": checks_payload,
                    "llm_response_excerpt": _bounded_text(
                        response_text, max_chars=2000
                    ),
                },
            }
            can_repair = repairs_used < repair_budget and attempt < (attempt_limit - 1)
            if can_repair:
                repairs_used += 1
                continue

            terminal_failure_code = step_failure_code
            terminal_failure_message = step_failure_message
            terminal_failure_evidence = [instruction_rel]
            if llm_response is not None:
                terminal_failure_evidence.extend([llm_call_rel, response_rel])
            if checks_payload:
                terminal_failure_evidence.append(checks_rel)
            break

        ended_at = _utc_now()
        duration_ms_total = (ended_at - started_at).total_seconds() * 1000
        normalized_spec = _normalized_spec_from_task_context(task_context)
        semantic_source_bundle = _semantic_text_bundle_from_workspace(
            run_dir=run_dir,
            workspace_rel_root=workspace_rel_root,
            project_name=final_project_name,
        )
        semantic_generated_text = str(semantic_source_bundle.get("generated_text", ""))
        if normalized_spec is None:
            semantic_eval = {
                "task_id": task_id,
                "anchor_source": "normalized_cv_spec",
                "status": "unavailable",
                "aligned": None,
                "reason": "normalized spec unavailable for semantic proxy evaluation",
                "expected_terms": [],
                "domain_terms": [],
                "matched_terms": [],
                "matched_domain_terms": [],
                "matched_count": 0,
                "expected_count": 0,
                "min_required_matches": 0,
                "score": None,
            }
        elif not semantic_generated_text.strip():
            semantic_eval = {
                "task_id": task_id,
                "anchor_source": "normalized_cv_spec",
                "status": "unavailable",
                "aligned": None,
                "reason": "no comparable persisted workspace text available for semantic evaluation",
                "expected_terms": [],
                "domain_terms": [],
                "matched_terms": [],
                "matched_domain_terms": [],
                "matched_count": 0,
                "expected_count": 0,
                "min_required_matches": 0,
                "score": None,
            }
        else:
            semantic_eval = evaluate_semantic_alignment_from_spec(
                normalized_spec=normalized_spec,
                generated_text=semantic_generated_text,
            )
        semantic_eval = {
            **semantic_eval,
            "condition_label": mode,
            "text_source_kind": str(semantic_source_bundle.get("source_kind", "none")),
            "text_source_artifact_paths": list(
                semantic_source_bundle.get("artifact_paths", [])
            ),
            "generated_text_char_count": len(semantic_generated_text),
            "method_note": (
                "Lightweight task-intent proxy grounded in normalized CV-Spec anchors "
                "and persisted generated workspace artifacts; diagnostic only."
            ),
        }
        _write_json(run_dir / semantic_eval_rel, semantic_eval)

        workspace_files: list[str] = []
        if workspace_root.exists():
            workspace_files = sorted(
                path.relative_to(run_dir).as_posix()
                for path in workspace_root.rglob("*")
                if path.is_file()
            )
            for relative_path in workspace_files:
                _register_artifact(
                    relative_path=relative_path,
                    artifact_role=role,
                    kind=_artifact_kind_from_path(ArtifactKind, relative_path),
                    description="coding baseline generated workspace artifact",
                )

        if not completed_success and terminal_failure_code is None:
            terminal_failure_code = "ROLE_EXECUTION_FAILED"
            terminal_failure_message = (
                "bounded repair budget exhausted before runnable state"
            )

        evaluated_checks = dict(best_checks) if best_checks else dict(last_checks)
        if best_checks:
            final_project_name = _safe_project_name(str(best_project_name))
        if not completed_success and evaluated_checks:
            evaluated_failure_code, evaluated_failure_message = _failure_from_checks(
                evaluated_checks
            )
            terminal_failure_code = evaluated_failure_code
            terminal_failure_message = evaluated_failure_message
            evidence_refs: list[str] = []
            if best_checks_rel_path:
                evidence_refs.append(best_checks_rel_path)
            if not evidence_refs:
                evidence_refs.extend(terminal_failure_evidence)
            terminal_failure_evidence = evidence_refs

        if semantic_eval.get("aligned") is False:
            # AI-ANCHOR: baseline-semantic-signal: keep baseline completion/failure status independent from semantic mismatch while recording deterministic mismatch evidence.
            mismatch_finding = normalize_finding(
                {
                    "severity": "warning",
                    "code": "MODEL_TASK_INCOMPATIBLE",
                    "message": (
                        "coding baseline output appears semantically misaligned with "
                        f"{task_id} objective/domain anchors"
                    ),
                    "evidence_refs": [
                        semantic_eval_rel,
                        *list(semantic_source_bundle.get("artifact_paths", []))[-6:],
                        *llm_artifact_paths[-6:],
                    ],
                    "source": "coding_agent_runner",
                },
                run_id=run_id,
                default_stage=mode,
                default_role=role.value,
                default_source="coding_agent_runner",
            )
            store.add_finding(run_id, mismatch_finding)

        if not completed_success:
            terminal_finding = normalize_finding(
                {
                    "severity": "error",
                    "code": terminal_failure_code or "ROLE_EXECUTION_FAILED",
                    "message": terminal_failure_message or "coding baseline failed",
                    "evidence_refs": terminal_failure_evidence,
                    "source": "coding_agent_runner",
                },
                run_id=run_id,
                default_stage=mode,
                default_role=role.value,
                default_source="coding_agent_runner",
            )
            store.add_finding(run_id, terminal_finding)

        _write_text(
            notes_path,
            "\n".join(
                [
                    f"# {condition_title}",
                    "",
                    f"- run_id: {run_id}",
                    f"- task_id: {task_id}",
                    f"- mode: {mode}",
                    f"- max_steps: {attempt_limit}",
                    f"- max_repairs: {repair_budget}",
                    f"- max_files: {file_budget}",
                    f"- repeat_index: {repeat_index}",
                    f"- repeat_count: {repeat_count}",
                    f"- repeat_seed: {repeat_seed}",
                    f"- repeat_group_id: {repeat_group_id}",
                    f"- evaluation_profile: {normalized_evaluation_profile}",
                    f"- completed_success: {completed_success}",
                    f"- evaluated_attempt_index: {best_checks_attempt_index}",
                    f"- last_attempt_failure_code: {last_attempt_failure_code}",
                    f"- terminal_failure_code: {terminal_failure_code}",
                    "",
                    condition_summary,
                ]
            )
            + "\n",
        )
        _write_text(logs_path, "\n".join(log_lines) + "\n")
        _write_json(
            trace_path,
            {
                "mode": mode,
                "run_id": run_id,
                "task_id": task_id,
                "status": "success" if completed_success else "failed",
                "started_at": started_at.isoformat(),
                "ended_at": ended_at.isoformat(),
                "duration_ms": duration_ms_total,
                "attempt_limit": attempt_limit,
                "repair_budget": repair_budget,
                "repairs_used": repairs_used,
                "workspace_rel_root": workspace_rel_root,
                "project_name": final_project_name,
                "evaluation_profile": normalized_evaluation_profile,
                "attempts": attempt_events,
                "llm_totals": {
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "latency_ms": total_llm_latency_ms,
                },
                "final_checks": evaluated_checks,
                "evaluated_attempt_index": best_checks_attempt_index,
                "last_attempt_failure_code": last_attempt_failure_code,
                "last_attempt_failure_message": _bounded_text(
                    last_attempt_failure_message,
                    max_chars=1500,
                ),
                "terminal_failure_code": terminal_failure_code,
                "terminal_failure_message": _bounded_text(terminal_failure_message),
            },
        )
        _write_json(
            run_json_path,
            {
                "run_id": run_id,
                "task_id": task_id,
                "mode": mode,
                "status": "completed" if completed_success else "failed",
                "step_count": len(attempt_events),
                "repeat_index": int(repeat_index),
                "repeat_count": int(repeat_count),
                "repeat_seed": repeat_seed,
                "repeat_group_id": repeat_group_id,
                "evaluation_profile": normalized_evaluation_profile,
                "max_steps": attempt_limit,
                "max_repairs": repair_budget,
                "max_files": file_budget,
                "workspace_rel_root": workspace_rel_root,
                "project_name": final_project_name,
                "evaluated_attempt_index": best_checks_attempt_index,
                "last_attempt_failure_code": last_attempt_failure_code,
                "terminal_failure_code": terminal_failure_code,
                "config_snapshot": dict(run.config_snapshot),
                "artifacts": sorted(
                    {
                        notes_rel,
                        trace_rel,
                        logs_rel,
                        run_json_rel,
                        semantic_eval_rel,
                        *visible_contract_artifact_paths,
                        *llm_artifact_paths,
                        *workspace_files,
                    }
                ),
            },
        )

        for relative_path, artifact_role, kind, description in (
            (notes_rel, role, ArtifactKind.FILE, "coding baseline notes"),
            (trace_rel, role, ArtifactKind.JSON, "coding baseline trace"),
            (logs_rel, role, ArtifactKind.LOG, "coding baseline logs"),
            (run_json_rel, role, ArtifactKind.JSON, "coding baseline run summary"),
            (
                semantic_eval_rel,
                role,
                ArtifactKind.JSON,
                "coding baseline semantic alignment evaluation",
            ),
        ):
            _register_artifact(
                relative_path=relative_path,
                artifact_role=artifact_role,
                kind=kind,
                description=description,
            )

        if completed_success:
            store.update_status(run_id, RunStatus.COMPLETED)
        else:
            store.update_status(
                run_id,
                RunStatus.FAILED,
                halt_reason=terminal_failure_message or "coding baseline failed",
            )

        persisted = store.get_run(run_id)
        _persist_run_outcome(
            store=store,
            artifact_cls=Artifact,
            artifact_kind=ArtifactKind,
            run_id=run_id,
            run_dir=run_dir,
            role=role,
            payload=_derive_run_outcome(
                run_dir=run_dir,
                workspace_rel_root=workspace_rel_root,
                project_name=final_project_name,
                checks=evaluated_checks,
                findings=list(persisted.validation_findings),
                semantic_eval=semantic_eval,
                evaluation_profile=normalized_evaluation_profile,
                terminal_failure_code=terminal_failure_code,
                terminal_failure_stage=mode,
            ),
        )
        persisted = store.get_run(run_id)
        _persist_failure_summary(
            store=store,
            artifact_cls=Artifact,
            artifact_kind=ArtifactKind,
            run_id=run_id,
            task_id=task_id,
            mode=mode,
            run_status=(
                RunStatus.COMPLETED.value
                if completed_success
                else RunStatus.FAILED.value
            ),
            findings=list(persisted.validation_findings),
            run_dir=run_dir,
            role=role,
            build_failure_summary=build_failure_summary,
            render_failure_summary_markdown=render_failure_summary_markdown,
        )
        return run_id
    except Exception as exc:  # noqa: BLE001
        failure_at = _utc_now()
        log_lines.append(f"error={exc}")
        _write_text(
            notes_path,
            "\n".join(
                [
                    f"# {condition_title}",
                    "",
                    f"- run_id: {run_id}",
                    f"- task_id: {task_id}",
                    f"- mode: {mode}",
                    f"- max_steps: {attempt_limit}",
                    f"- max_repairs: {repair_budget}",
                    f"- max_files: {file_budget}",
                    f"- evaluation_profile: {normalized_evaluation_profile}",
                    "- status: failed",
                    "",
                    condition_summary,
                    "",
                    "## Failure",
                    str(exc),
                ]
            )
            + "\n",
        )
        _write_text(logs_path, "\n".join(log_lines) + "\n")
        _write_json(
            trace_path,
            {
                "mode": mode,
                "run_id": run_id,
                "task_id": task_id,
                "status": "failed",
                "started_at": started_at.isoformat(),
                "ended_at": failure_at.isoformat(),
                "error": str(exc),
                "evaluation_profile": normalized_evaluation_profile,
                "attempts": attempt_events,
            },
        )
        _write_json(
            run_json_path,
            {
                "run_id": run_id,
                "task_id": task_id,
                "mode": mode,
                "status": "failed",
                "step_count": len(attempt_events),
                "repeat_index": int(repeat_index),
                "repeat_count": int(repeat_count),
                "repeat_seed": repeat_seed,
                "repeat_group_id": repeat_group_id,
                "evaluation_profile": normalized_evaluation_profile,
                "max_steps": attempt_limit,
                "max_repairs": repair_budget,
                "max_files": file_budget,
                "artifacts": sorted(
                    {
                        notes_rel,
                        trace_rel,
                        logs_rel,
                        run_json_rel,
                        *visible_contract_artifact_paths,
                        *registered_artifacts,
                    }
                ),
                "config_snapshot": dict(run.config_snapshot),
                "error": str(exc),
            },
        )
        failure_artifacts = [
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=trace_rel,
                kind=ArtifactKind.JSON,
                description="coding baseline failure trace",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=notes_rel,
                kind=ArtifactKind.FILE,
                description="coding baseline failure notes",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=logs_rel,
                kind=ArtifactKind.LOG,
                description="coding baseline failure logs",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=run_json_rel,
                kind=ArtifactKind.JSON,
                description="coding baseline failure run summary",
            ),
        ]
        for artifact in failure_artifacts:
            store.add_artifact(run_id, artifact)
        is_llm_failure = "llm" in str(exc).lower()
        failure_finding = normalize_finding(
            {
                "severity": "error",
                "code": "LLM_CALL_FAILED"
                if is_llm_failure
                else "ROLE_EXECUTION_FAILED",
                "message": str(exc),
                "evidence_refs": [trace_rel, logs_rel, notes_rel],
                "source": "coding_agent_runner",
            },
            run_id=run_id,
            default_stage=mode,
            default_role=role.value,
            default_source="coding_agent_runner",
        )
        store.add_finding(run_id, failure_finding)
        store.append_step(
            run_id,
            RoleStep(
                run_id=run_id,
                role=role,
                attempt_index=len(attempt_events),
                status=RoleStepStatus.FAILED,
                started_at=failure_at,
                ended_at=failure_at,
                duration_ms=0.0,
                summary="coding baseline failed",
                log="\n".join(log_lines),
                artifacts=failure_artifacts,
            ),
        )
        store.update_status(run_id, RunStatus.FAILED, halt_reason=str(exc))
        _persist_run_outcome(
            store=store,
            artifact_cls=Artifact,
            artifact_kind=ArtifactKind,
            run_id=run_id,
            run_dir=run_dir,
            role=role,
            payload={
                "evaluation_profile": normalized_evaluation_profile,
                "artifact_complete": False,
                "required_generator_artifacts_present": False,
                "required_tester_artifacts_present": False,
                "generator_static_checks_ran": False,
                "generator_importable": False,
                "tests_generated": False,
                "tests_executed": False,
                "tests_passed": False,
                "core_checks_passed": False,
                "generated_tests_passed": False,
                "pipeline_runnable": False,
                "spec_constraints_heuristically_satisfied": True,
                "dominant_failure_code": (
                    "LLM_CALL_FAILED" if is_llm_failure else "ROLE_EXECUTION_FAILED"
                ),
                "dominant_stage": mode,
                "dominant_diagnostic_code": (
                    "LLM_CALL_FAILED" if is_llm_failure else "ROLE_EXECUTION_FAILED"
                ),
                "dominant_diagnostic_stage": mode,
                "task_semantically_aligned": None,
                "semantic_alignment_available": False,
                "semantic_alignment_status": "unavailable",
            },
        )
        persisted = store.get_run(run_id)
        _persist_failure_summary(
            store=store,
            artifact_cls=Artifact,
            artifact_kind=ArtifactKind,
            run_id=run_id,
            task_id=task_id,
            mode=mode,
            run_status=RunStatus.FAILED.value,
            findings=list(persisted.validation_findings),
            run_dir=run_dir,
            role=role,
            build_failure_summary=build_failure_summary,
            render_failure_summary_markdown=render_failure_summary_markdown,
        )
        raise


def run_coding_agent_spec_aware_baseline(
    *,
    task_id: str,
    db_path: Path,
    artifact_root: Path,
    max_steps: int = 3,
    max_repairs: int = 2,
    max_files: int = 16,
    fail_at_step: int = -1,
    repeat_index: int = 0,
    repeat_count: int = 1,
    repeat_seed: int | str | None = None,
    repeat_group_id: str | None = None,
    evaluation_profile: str = _EVALUATION_PROFILE_STANDARD,
) -> str:
    # AI-ANCHOR: phase2-spec-aware-coding-runner: reuse the generic coding
    # baseline loop verbatim while swapping only the visible task/spec contract.
    return run_coding_agent_baseline(
        task_id=task_id,
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=max_steps,
        max_repairs=max_repairs,
        max_files=max_files,
        fail_at_step=fail_at_step,
        repeat_index=repeat_index,
        repeat_count=repeat_count,
        repeat_seed=repeat_seed,
        repeat_group_id=repeat_group_id,
        evaluation_profile=evaluation_profile,
        baseline_mode="coding_agent_spec_aware",
        runner_name="coding_agent_spec_aware_runner",
        llm_role_name="coding_agent_spec_aware_baseline",
        run_id_prefix="baseline-coding-spec-aware",
        spec_aware=True,
        prompt_profile="spec_aware",
    )


def run_single_agent_source_spec_baseline(
    *,
    task_id: str,
    db_path: Path,
    artifact_root: Path,
    max_steps: int = 3,
    max_repairs: int = 2,
    max_files: int = 16,
    fail_at_step: int = -1,
    repeat_index: int = 0,
    repeat_count: int = 1,
    repeat_seed: int | str | None = None,
    repeat_group_id: str | None = None,
    evaluation_profile: str = _EVALUATION_PROFILE_STANDARD,
) -> str:
    # AI-ANCHOR: phase2-source-spec-coding-runner: keep the source-spec
    # baseline on the same bounded coding-agent execution loop while swapping
    # only the model-visible task input to the verbatim catalog-resolved source spec.
    return run_coding_agent_baseline(
        task_id=task_id,
        db_path=db_path,
        artifact_root=artifact_root,
        max_steps=max_steps,
        max_repairs=max_repairs,
        max_files=max_files,
        fail_at_step=fail_at_step,
        repeat_index=repeat_index,
        repeat_count=repeat_count,
        repeat_seed=repeat_seed,
        repeat_group_id=repeat_group_id,
        evaluation_profile=evaluation_profile,
        baseline_mode="single_agent_source_spec",
        runner_name="single_agent_source_spec_runner",
        llm_role_name="single_agent_source_spec_baseline",
        run_id_prefix="baseline-source-spec",
        prompt_profile="source_spec",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run coding-agent baseline loop.")
    parser.add_argument(
        "--task-id",
        action="append",
        default=[],
        help=(
            "Task id to run. Repeat flag to run multiple specific tasks in one command."
        ),
    )
    parser.add_argument(
        "--all-tasks",
        action="store_true",
        help="Run all paper tasks from the catalog in deterministic catalog order.",
    )
    parser.add_argument(
        "--task-filter",
        default=None,
        help="Substring filter applied to catalog task ids when selecting tasks.",
    )
    parser.add_argument(
        "--catalog-path",
        default="specs/tasks/paper/catalog.yaml",
        help="Paper task catalog path used by --all-tasks/--task-filter selection.",
    )
    parser.add_argument(
        "--db-path",
        default="artifacts/spec2vision/run_store.sqlite3",
    )
    parser.add_argument(
        "--artifact-root",
        default="artifacts/spec2vision",
    )
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--max-repairs", type=int, default=2)
    parser.add_argument("--max-files", type=int, default=16)
    parser.add_argument("--fail-at-step", type=int, default=-1)
    parser.add_argument(
        "--evaluation-profile",
        default=_EVALUATION_PROFILE_STANDARD,
        help=(
            "Evaluation profile for deterministic harness checks "
            f"({', '.join(sorted(_SUPPORTED_EVALUATION_PROFILES))})."
        ),
    )
    parser.add_argument(
        "--repeat-index",
        type=int,
        default=0,
        help="0-based repeat index for repeated paper experiment runs.",
    )
    parser.add_argument(
        "--repeat-count",
        type=int,
        default=1,
        help="Total repeat count for the current condition.",
    )
    parser.add_argument(
        "--repeat-seed",
        default=None,
        help="Optional repeat seed tag recorded in run metadata.",
    )
    parser.add_argument(
        "--repeat-group-id",
        default=None,
        help="Optional stable repeat-group identifier.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    task_ids = _resolve_selected_task_ids(
        explicit_task_ids=list(args.task_id),
        all_tasks=bool(args.all_tasks),
        task_filter=None if args.task_filter is None else str(args.task_filter),
        catalog_path=Path(str(args.catalog_path)),
    )
    db_path = Path(str(args.db_path))
    artifact_root = Path(str(args.artifact_root))
    repeat_index = int(args.repeat_index)
    repeat_count = int(args.repeat_count)
    if repeat_count < 1:
        raise ValueError("--repeat-count must be >= 1")
    if repeat_index < 0 or repeat_index >= repeat_count:
        raise ValueError("--repeat-index must satisfy 0 <= repeat-index < repeat-count")
    repeat_seed: int | str | None
    if args.repeat_seed is None:
        repeat_seed = None
    else:
        raw_seed = str(args.repeat_seed).strip()
        repeat_seed = int(raw_seed) if raw_seed.lstrip("-").isdigit() else raw_seed
    run_ids: list[str] = []
    for task_id in task_ids:
        run_id = run_coding_agent_baseline(
            task_id=str(task_id),
            db_path=db_path,
            artifact_root=artifact_root,
            max_steps=int(args.max_steps),
            max_repairs=int(args.max_repairs),
            max_files=int(args.max_files),
            fail_at_step=int(args.fail_at_step),
            repeat_index=repeat_index,
            repeat_count=repeat_count,
            repeat_seed=repeat_seed,
            repeat_group_id=(
                None
                if args.repeat_group_id is None
                else str(args.repeat_group_id).strip() or None
            ),
            evaluation_profile=str(args.evaluation_profile),
        )
        run_ids.append(run_id)
        print(f"coding baseline run_id={run_id}")
    if len(task_ids) > 1 and len(run_ids) > 1:
        group_id = (
            f"command-coding-agent-{_utc_now_compact()}-{uuid4().hex[:6].lower()}"
        )
        store = RunStore(db_path=db_path, artifact_root=artifact_root)
        # AI-ANCHOR: baseline-runners-run-grouping: keep multi-task command bundles
        # together under runs/<command-*> so command outputs are easier to audit.
        group_dir = store.group_runs(
            run_ids,
            group_id=group_id,
            metadata={
                "command_name": "coding_agent_runner",
                "task_count": len(task_ids),
                "run_count": len(run_ids),
            },
        )
        if group_dir is not None:
            print(
                "coding baseline run_group="
                f"{group_dir.relative_to(artifact_root).as_posix()}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
