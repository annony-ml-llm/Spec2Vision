"""Full-spec grounded single-agent control runner with bounded code generation/repair.

CLI example:
  uv run python research/runners/fullspec_single_agent_runner.py --task-id paper-001 --max-steps 3 --max-repairs 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

try:
    from research.runners.coding_agent_runner import (
        RunStore,
        _artifact,
        _artifact_kind_from_path,
        _as_list,
        _as_mapping,
        _bounded_text,
        _core_symbols,
        _derive_run_outcome,
        _EVALUATION_PROFILE_STANDARD,
        _failure_from_checks,
        _llm_symbols,
        _normalize_evaluation_profile,
        _parse_generation_payload,
        _persist_failure_summary,
        _persist_run_outcome,
        _resolve_selected_task_ids,
        _run_core_checks,
        _runtime_unavailable_modules,
        _intent_expectations_from_normalized_spec,
        _semantic_text_bundle_from_workspace,
        _safe_project_name,
        _utc_now_compact,
        _validate_file_map,
        _write_core_test_harness,
        _write_json,
        _write_text,
        _write_workspace_files,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from research.runners.coding_agent_runner import (  # type: ignore
        RunStore,
        _artifact,
        _artifact_kind_from_path,
        _as_list,
        _as_mapping,
        _bounded_text,
        _core_symbols,
        _derive_run_outcome,
        _EVALUATION_PROFILE_STANDARD,
        _failure_from_checks,
        _llm_symbols,
        _normalize_evaluation_profile,
        _parse_generation_payload,
        _persist_failure_summary,
        _persist_run_outcome,
        _resolve_selected_task_ids,
        _run_core_checks,
        _runtime_unavailable_modules,
        _intent_expectations_from_normalized_spec,
        _semantic_text_bundle_from_workspace,
        _safe_project_name,
        _utc_now_compact,
        _validate_file_map,
        _write_core_test_harness,
        _write_json,
        _write_text,
        _write_workspace_files,
    )


def _bootstrap_import_paths() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    for rel in (
        "apps/spec2vision-api/src",
        "apps/spec2vision-agent-runtime/src",
        "packages/python/spec2vision-core/src",
        "packages/python/spec2vision-cv-spec/src",
        "packages/python/spec2vision-ctx/src",
    ):
        candidate = repo_root / rel
        if candidate.exists():
            sys.path.insert(0, str(candidate))


_bootstrap_import_paths()

from spec2vision_cv_spec import (
    evaluate_semantic_alignment_from_spec,
    normalize_cv_spec,
    validate_contract,
)
from spec2vision_ctx.assembler import ContextAssembler
from spec2vision_ctx.layers import build_default_layers


_PROMPT_TEMPLATE_ID = "spec2vision.prompts.single_agent_fullspec"
_PROMPT_TEMPLATE_VERSION = "1.1.0"
_PROMPT_TEMPLATE_SOURCE = (
    "You are a single-agent CV pipeline synthesis control.\n"
    "Use the normalized spec and layered context below to generate a bounded runnable project.\n"
    "Return strict JSON only.\n"
)
_GENERIC_TERMS = {
    "computer",
    "vision",
    "pipeline",
    "task",
    "tasks",
    "dataset",
    "data",
    "model",
    "models",
    "system",
    "systems",
    "image",
    "images",
    "video",
    "videos",
    "detection",
    "detect",
    "classification",
    "classify",
    "segmentation",
    "segment",
    "tracking",
    "track",
}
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


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(dict(payload), ensure_ascii=True, sort_keys=True, indent=2)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe_load_yaml(path: Path) -> Mapping[str, Any]:
    if not path.exists():
        return {}
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if isinstance(payload, Mapping):
        return payload
    return {}


def _non_placeholder_text(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    normalized = value.strip()
    if not normalized:
        return False
    lowered = normalized.lower()
    if lowered in _INTENT_PLACEHOLDER_TOKENS or lowered.startswith("todo"):
        return False
    return True


def _dataset_signal_count(payload: Mapping[str, Any]) -> int:
    signals: set[str] = set()
    mapping = _as_mapping(payload)
    for key in ("dataset_path", "data_path", "train_path", "val_path"):
        value = mapping.get(key)
        if _non_placeholder_text(value):
            signals.add(str(value).strip())
    dataset_block = _as_mapping(mapping.get("dataset"))
    for key in ("path", "root", "train_path", "val_path"):
        value = dataset_block.get(key)
        if _non_placeholder_text(value):
            signals.add(str(value).strip())
    data_block = _as_mapping(mapping.get("data"))
    for key in ("path", "dataset_path", "train_path", "val_path"):
        value = data_block.get(key)
        if _non_placeholder_text(value):
            signals.add(str(value).strip())
    for candidate in (
        _as_list(mapping.get("datasets")),
        _as_list(data_block.get("datasets")),
    ):
        for entry in candidate:
            entry_map = _as_mapping(entry)
            for key in ("path", "root", "train_path", "val_path"):
                value = entry_map.get(key)
                if _non_placeholder_text(value):
                    signals.add(str(value).strip())
    return len(signals)


def _collect_metric_candidates(payload: Mapping[str, Any]) -> list[str]:
    ordered: list[str] = []

    def _append(value: Any) -> None:
        text = str(value).strip()
        if _non_placeholder_text(text) and text not in ordered:
            ordered.append(text)

    mapping = _as_mapping(payload)
    eval_block = _as_mapping(mapping.get("eval"))
    quality_block = _as_mapping(mapping.get("quality"))
    for item in _as_list(eval_block.get("metrics")):
        _append(item)
    for item in _as_list(quality_block.get("metrics")):
        _append(item)

    top_level_metrics = mapping.get("metrics")
    if isinstance(top_level_metrics, list):
        for item in top_level_metrics:
            _append(item)
    elif isinstance(top_level_metrics, Mapping):
        for value in top_level_metrics.values():
            if isinstance(value, list):
                for item in value:
                    _append(item)
            else:
                _append(value)
    elif top_level_metrics is not None:
        _append(top_level_metrics)
    return ordered


def _spec_metric_candidates(normalized_spec: Mapping[str, Any]) -> list[str]:
    ordered: list[str] = []
    eval_block = _as_mapping(normalized_spec.get("eval"))
    quality_block = _as_mapping(normalized_spec.get("quality"))
    for item in _as_list(eval_block.get("metrics")):
        text = str(item).strip()
        if _non_placeholder_text(text) and text not in ordered:
            ordered.append(text)
    for item in _as_list(quality_block.get("metrics")):
        text = str(item).strip()
        if _non_placeholder_text(text) and text not in ordered:
            ordered.append(text)
    return ordered


def _spec_dataset_paths(normalized_spec: Mapping[str, Any]) -> list[str]:
    ordered: list[str] = []
    data_block = _as_mapping(normalized_spec.get("data"))
    for entry in _as_list(data_block.get("datasets")):
        mapping = _as_mapping(entry)
        for key in ("path", "root", "train_path", "val_path"):
            text = str(mapping.get(key, "")).strip()
            if _non_placeholder_text(text) and text not in ordered:
                ordered.append(text)
    dataset_block = _as_mapping(data_block.get("dataset"))
    for key in ("path", "root", "train_path", "val_path"):
        text = str(dataset_block.get(key, "")).strip()
        if _non_placeholder_text(text) and text not in ordered:
            ordered.append(text)
    return ordered


def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    if isinstance(value, int):
        if value in {0, 1}:
            return bool(value)
    return None


def _normalize_fullspec_default_config(
    *,
    config_payload: Mapping[str, Any],
    task_id: str,
    normalized_spec: Mapping[str, Any],
    intent_expectations: Mapping[str, Any],
) -> tuple[dict[str, Any], bool]:
    payload = dict(config_payload)
    changed = False

    nested_task = _as_mapping(payload.get("task"))
    nested_task_id = str(nested_task.get("id", "")).strip()
    if not _non_placeholder_text(payload.get("task_id")):
        derived_task_id = (
            nested_task_id if _non_placeholder_text(nested_task_id) else str(task_id)
        )
        payload["task_id"] = derived_task_id
        changed = True

    runtime = dict(_as_mapping(payload.get("runtime")))
    dry_run_only = _coerce_bool(runtime.get("dry_run_only"))
    if dry_run_only is None:
        runtime["dry_run_only"] = True
        changed = True
    elif runtime.get("dry_run_only") is not dry_run_only:
        runtime["dry_run_only"] = dry_run_only
        changed = True
    if payload.get("runtime") != runtime:
        payload["runtime"] = runtime
        changed = True

    require_dataset_signal = bool(
        intent_expectations.get("require_dataset_signal", False)
    )
    if require_dataset_signal and _dataset_signal_count(payload) == 0:
        dataset_paths = _spec_dataset_paths(normalized_spec)
        if dataset_paths:
            data_block = dict(_as_mapping(payload.get("data")))
            data_block["datasets"] = [
                {"path": path} for path in dataset_paths[: min(2, len(dataset_paths))]
            ]
            payload["data"] = data_block
            changed = True

    require_eval_signal = bool(intent_expectations.get("require_eval_signal", False))
    minimum_metric_count = max(
        0, int(intent_expectations.get("minimum_metric_count", 0) or 0)
    )
    if require_eval_signal or minimum_metric_count > 0:
        eval_block = dict(_as_mapping(payload.get("eval")))
        if require_eval_signal and eval_block.get("enabled") is False:
            eval_block["enabled"] = True
            changed = True
        elif require_eval_signal and "enabled" not in eval_block:
            eval_block["enabled"] = True
            changed = True

        metrics = _collect_metric_candidates(payload)
        if len(metrics) < minimum_metric_count:
            for metric in _spec_metric_candidates(normalized_spec):
                if metric not in metrics:
                    metrics.append(metric)
                if len(metrics) >= minimum_metric_count:
                    break
        if metrics and eval_block.get("metrics") != metrics:
            eval_block["metrics"] = metrics
            changed = True
        if payload.get("eval") != eval_block:
            payload["eval"] = eval_block
            changed = True

    return payload, changed


def _apply_fullspec_intent_contract_defaults(
    *,
    file_map: Mapping[str, str],
    task_id: str,
    normalized_spec: Mapping[str, Any],
    intent_expectations: Mapping[str, Any],
) -> dict[str, str]:
    updated = dict(file_map)
    config_path = "generator/configs/default.yaml"
    raw = updated.get(config_path)
    if raw is None:
        return updated
    parsed = yaml.safe_load(raw)
    mapping = _as_mapping(parsed)
    repaired, changed = _normalize_fullspec_default_config(
        config_payload=mapping,
        task_id=task_id,
        normalized_spec=normalized_spec,
        intent_expectations=intent_expectations,
    )
    if not changed:
        return updated
    # AI-ANCHOR: phase2-fullspec-intent-contract-normalization: keep fullspec
    # control comparable under strict intent tests by deterministically mirroring
    # core contract fields from task context/spec (task_id/runtime/eval/data).
    updated[config_path] = yaml.safe_dump(
        repaired,
        sort_keys=False,
        allow_unicode=False,
    )
    return updated


def _resolve_task_spec(
    *,
    task_id: str,
    repo_root: Path,
    catalog_path: Path,
) -> dict[str, Any]:
    payload = _safe_load_yaml(catalog_path)
    tasks = _as_list(_as_mapping(payload).get("tasks"))
    selected: Mapping[str, Any] = {}
    for item in tasks:
        mapping = _as_mapping(item)
        if not mapping:
            continue
        item_id = str(mapping.get("id", "")).strip()
        slug = str(mapping.get("slug", "")).strip()
        if item_id == task_id or slug == task_id:
            selected = mapping
            break
    if not selected:
        raise KeyError(
            f"task '{task_id}' not found in catalog {catalog_path.as_posix()}"
        )

    slug = str(selected.get("slug", task_id)).strip() or task_id
    spec_hint = str(selected.get("spec_path", "")).strip()
    if spec_hint:
        spec_path = Path(spec_hint)
        if not spec_path.is_absolute():
            spec_path = (repo_root / spec_path).resolve()
    else:
        spec_path = (
            repo_root / "specs" / "tasks" / "paper" / slug / "spec.yaml"
        ).resolve()
    if not spec_path.exists():
        raise FileNotFoundError(f"spec not found for {task_id}: {spec_path.as_posix()}")

    spec_payload = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    if not isinstance(spec_payload, Mapping):
        raise ValueError(f"spec must deserialize to a mapping: {spec_path.as_posix()}")
    # AI-ANCHOR: phase2-fullspec-control-task-loading: resolve paper tasks
    # through the same catalog + spec.yaml flow as primary runs so the control
    # receives the same frozen task source rather than baseline-only summaries.
    return {
        "catalog_path": catalog_path.as_posix(),
        "spec_path": spec_path.as_posix(),
        "slug": slug,
        "catalog_entry": dict(selected),
        "raw_spec": dict(spec_payload),
    }


def _load_runtime_context_policy(repo_root: Path) -> dict[str, int]:
    config_path = repo_root / "spec2vision.toml"
    max_chars_per_layer = 12000
    max_total_context_chars = 48000
    if config_path.exists():
        try:
            import tomllib

            with config_path.open("rb") as stream:
                raw = tomllib.load(stream)
            context = _as_mapping(raw.get("context"))
            max_chars_per_layer = int(
                context.get("max_chars_per_layer", max_chars_per_layer)
            )
            max_total_context_chars = int(
                context.get("max_total_context_chars", max_total_context_chars)
            )
        except Exception:  # noqa: BLE001
            pass
    return {
        "max_chars_per_layer": max(1, max_chars_per_layer),
        "max_total_context_chars": max(1, max_total_context_chars),
    }


def _recent_run_history(store: Any, *, limit: int = 10) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    for run in store.list_runs(limit=limit):
        history.append(
            {
                "run_id": run.run_id,
                "task_id": run.task_id,
                "status": run.status.value,
                "updated_at": run.updated_at.isoformat(),
            }
        )
    return history


def _recent_failure_patterns(store: Any, *, limit: int = 10) -> list[dict[str, Any]]:
    patterns: list[dict[str, Any]] = []
    for run in store.list_runs(limit=limit):
        if str(run.status.value) != "failed":
            continue
        verification_report = getattr(run, "verification_report", None)
        findings = (
            []
            if verification_report is None
            else getattr(verification_report, "findings", [])
        )
        for finding in findings:
            patterns.append(
                {
                    "run_id": run.run_id,
                    "code": getattr(finding, "code", ""),
                    "severity": getattr(finding, "severity", ""),
                    "message": getattr(finding, "message", ""),
                }
            )
    return patterns


def _load_history_snapshot(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(f"history snapshot not found: {path.as_posix()}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        return dict(payload)
    return None


def _normalized_history_rows(value: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not isinstance(value, list):
        return rows
    for item in value:
        if not isinstance(item, Mapping):
            continue
        rows.append({str(key): item[key] for key in sorted(item)})
    return rows


def _current_run_history_entry(
    *,
    run_id: str,
    task_id: str,
    updated_at: datetime,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "task_id": task_id,
        "status": "running",
        "updated_at": updated_at.isoformat(),
    }


def _resolve_history_context(
    *,
    run_id: str,
    task_id: str,
    updated_at: datetime,
    store: Any,
    history_snapshot: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    snapshot_payload = _as_mapping(history_snapshot)
    history_limit = max(1, int(snapshot_payload.get("history_limit", 10) or 10))
    if not snapshot_payload:
        return (
            _recent_run_history(store, limit=history_limit),
            _recent_failure_patterns(store, limit=history_limit),
            {
                "source": "live_run_store",
                "snapshot_ref": None,
                "history_limit": history_limit,
            },
        )
    frozen_history = _normalized_history_rows(snapshot_payload.get("run_history"))
    # AI-ANCHOR: phase2-fullspec-frozen-history: prepend a deterministic
    # current-run stub while keeping all sibling in-wave history reads pinned to
    # one immutable pre-wave snapshot.
    run_history = [
        _current_run_history_entry(
            run_id=run_id,
            task_id=task_id,
            updated_at=updated_at,
        ),
        *[
            row
            for row in frozen_history
            if str(row.get("run_id", "")).strip() != run_id
        ][: max(0, history_limit - 1)],
    ]
    return (
        run_history,
        _normalized_history_rows(snapshot_payload.get("failure_patterns")),
        {
            "source": "frozen_wave_snapshot",
            "snapshot_ref": (
                None
                if snapshot_payload.get("snapshot_ref") is None
                else str(snapshot_payload.get("snapshot_ref")).strip() or None
            ),
            "history_limit": history_limit,
        },
    )


def _single_agent_instruction(*, task_id: str) -> str:
    return (
        "You are a single generic CV pipeline synthesis agent.\n"
        f"Produce a runnable, deterministic baseline implementation for task '{task_id}'.\n"
        "Stay within the normalized CV-Spec contract and layered context.\n"
        "Do not assume multi-role handoffs or external orchestration artifacts.\n"
    )


def _build_context_bundle(
    *,
    run_id: str,
    task_id: str,
    normalized_spec: Mapping[str, Any],
    store: Any,
    repo_root: Path,
    run_updated_at: datetime,
    history_snapshot: Mapping[str, Any] | None,
) -> tuple[str, dict[str, Any], dict[str, int], dict[str, Any]]:
    policy = _load_runtime_context_policy(repo_root)
    assembler = ContextAssembler(
        max_chars_per_layer=int(policy["max_chars_per_layer"]),
        max_total_chars=int(policy["max_total_context_chars"]),
    )
    run_history, failure_patterns, history_context = _resolve_history_context(
        run_id=run_id,
        task_id=task_id,
        updated_at=run_updated_at,
        store=store,
        history_snapshot=history_snapshot,
    )
    layers = build_default_layers(
        spec=normalized_spec,
        run_history=run_history,
        failure_patterns=failure_patterns,
        role_instructions=_single_agent_instruction(task_id=task_id),
    )
    # AI-ANCHOR: phase2-fullspec-control-context: reuse the primary layered
    # context assembly components so this control sees the same task/domain/data
    # block structure, budgeting, and context manifest style without role chains.
    assembled = assembler.assemble_with_manifest(
        run_id=run_id,
        role="single_agent_fullspec",
        prompt_template_id=_PROMPT_TEMPLATE_ID,
        prompt_template_version=_PROMPT_TEMPLATE_VERSION,
        layers=layers,
    )
    return (
        assembled.context_text,
        assembled.context_manifest.model_dump(
            mode="json",
            by_alias=True,
            round_trip=True,
            exclude_computed_fields=True,
        ),
        policy,
        history_context,
    )


def _render_prompt(
    *,
    normalized_spec: Mapping[str, Any],
    context_text: str,
    run_metadata: Mapping[str, Any],
    project_name: str,
    max_files: int,
    unavailable_modules: Sequence[str],
    failure_payload: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    unavailable_text = (
        ", ".join(str(item) for item in unavailable_modules)
        if unavailable_modules
        else "none"
    )
    output_schema = {
        "project_name": "snake_case package name",
        "files": [
            {
                "path": f"generator/src/{project_name}/main.py",
                "content": "...",
            }
        ],
    }
    prompt_sections = [
        _PROMPT_TEMPLATE_SOURCE.strip(),
        "",
        "RunMetadata:",
        _canonical_json(run_metadata),
        "",
        "NormalizedSpec:",
        _canonical_json(normalized_spec),
        "",
        "Context:",
        context_text,
    ]
    if failure_payload:
        prompt_sections.extend(
            [
                "",
                "RepairFeedback:",
                _canonical_json(dict(failure_payload)),
            ]
        )
    prompt_sections.extend(
        [
            "",
            "OutputSchema:",
            _canonical_json(output_schema),
            "",
            "Rules:",
            "- Return a single JSON object only.",
            "- Include one project_name and one files array.",
            "- Keep all generated file paths under generator/.",
            "- Do not emit tester/ files; the harness adds deterministic tester artifacts separately.",
            f"- Max files allowed: {int(max_files)}.",
            "- Include required runnable package files and config for the generated project.",
            "- Runtime compatibility target is Python stdlib + pyyaml only.",
            f"- Treat these modules as unavailable in this runtime: {unavailable_text}.",
            "- Do NOT import unavailable modules and do NOT declare them in pyproject dependencies.",
            "- main.py must define main(argv), support --dry-run with --config, and return int 0 for dry-run execution.",
            "- parser.parse_args must consume main(argv) input (for example parser.parse_args(list(argv) if argv is not None else None)); never call parser.parse_args() with implicit sys.argv.",
            "- default.yaml must include top-level non-placeholder task_id and runtime.dry_run_only as a boolean.",
            "- default.yaml must include non-placeholder dataset/data path signals.",
            "- When evaluation is expected, default.yaml must include eval.enabled != false and non-placeholder eval.metrics.",
            "- Generated code must be importable without network access.",
            "- Files must be an ARRAY of {path, content} objects.",
            "- No markdown code fences and no explanatory prose.",
        ]
    )
    prompt_text = "\n".join(prompt_sections).strip() + "\n"
    # AI-ANCHOR: phase2-fullspec-control-prompt-manifest: persist a baseline
    # prompt manifest with the same key trace fields as primary prompts while
    # keeping a distinct single-agent template from role prompts.
    manifest = {
        "template_id": _PROMPT_TEMPLATE_ID,
        "version": _PROMPT_TEMPLATE_VERSION,
        "template_source_sha256": _sha256_text(_PROMPT_TEMPLATE_SOURCE),
        "rendered_prompt_sha256": _sha256_text(prompt_text),
    }
    return prompt_text, manifest


def _dedupe_terms(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in values:
        normalized = str(item).strip().lower()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return ordered


def _keywords(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", str(text).lower())
    return _dedupe_terms(tokens)


def _semantic_context_from_spec(normalized_spec: Mapping[str, Any]) -> dict[str, Any]:
    task = _as_mapping(normalized_spec.get("task"))
    domain = _as_mapping(normalized_spec.get("domain"))
    data = _as_mapping(normalized_spec.get("data"))
    objective_text = " ".join(
        [
            str(task.get("title", "")).strip(),
            str(task.get("objective", "")).strip(),
            str(task.get("type", "")).strip(),
        ]
    ).strip()
    domain_text = " ".join(
        [
            str(domain.get("vertical", "")).strip(),
            " ".join(str(item).strip() for item in _as_list(domain.get("constraints"))),
            " ".join(str(item).strip() for item in _as_list(data.get("modalities"))),
        ]
    ).strip()
    objective_terms = _keywords(objective_text)
    focused_terms = [term for term in objective_terms if term not in _GENERIC_TERMS]
    semantic_terms = focused_terms if focused_terms else objective_terms
    domain_terms = _keywords(domain_text)
    return {
        "semantic_terms": semantic_terms[:12],
        "domain_terms": domain_terms[:6],
    }


def _evaluate_semantic_alignment(
    *,
    normalized_spec: Mapping[str, Any],
    generated_text: str,
) -> dict[str, Any]:
    # AI-ANCHOR: phase2-fullspec-control-semantic-eval: keep heuristic semantic
    # alignment tied to normalized full-spec anchors rather than lightweight
    # baseline-only task summaries.
    return evaluate_semantic_alignment_from_spec(
        normalized_spec=normalized_spec,
        generated_text=generated_text,
    )


def _normalize_validation_findings(
    *,
    raw_findings: Sequence[Any],
    normalize_finding: Any,
    run_id: str,
) -> list[Any]:
    normalized: list[Any] = []
    for finding in raw_findings:
        path = str(getattr(finding, "path", "")).strip()
        normalized.append(
            normalize_finding(
                {
                    "severity": getattr(finding, "severity", "error"),
                    "code": getattr(finding, "code", "SPEC_VALIDATION_ERROR"),
                    "message": getattr(finding, "message", "spec validation finding"),
                    "path": path,
                    "hint": getattr(finding, "hint", None),
                    "source": getattr(finding, "source", "cv-spec-validator"),
                },
                run_id=run_id,
                default_stage="validation",
                default_role="generator",
                default_source="cv-spec-validator",
            )
        )
    return normalized


def run_fullspec_single_agent_baseline(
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
    catalog_path: Path | None = None,
    history_snapshot_path: Path | None = None,
    evaluation_profile: str = _EVALUATION_PROFILE_STANDARD,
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
    run_id = f"baseline-fullspec-{uuid4().hex[:12]}"
    store = RunStore(db_path=db_path, artifact_root=artifact_root)
    run_dir = artifact_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    mode = "single_agent_fullspec"
    role = AgentRole.GENERATOR

    attempt_limit = max(1, int(max_steps))
    repair_budget = max(0, int(max_repairs))
    file_budget = max(8, int(max_files))
    normalized_evaluation_profile = _normalize_evaluation_profile(evaluation_profile)
    repo_root = Path(__file__).resolve().parents[2]
    resolved_catalog_path = (
        catalog_path.resolve()
        if catalog_path is not None
        else (repo_root / "specs" / "tasks" / "paper" / "catalog.yaml").resolve()
    )
    task_bundle = _resolve_task_spec(
        task_id=task_id,
        repo_root=repo_root,
        catalog_path=resolved_catalog_path,
    )
    history_snapshot = _load_history_snapshot(history_snapshot_path)
    history_context = {
        "source": (
            "frozen_wave_snapshot" if history_snapshot is not None else "live_run_store"
        ),
        "snapshot_ref": (
            None
            if history_snapshot_path is None
            else history_snapshot_path.resolve().as_posix()
        ),
        "history_limit": max(
            1,
            int(_as_mapping(history_snapshot).get("history_limit", 10) or 10),
        ),
    }
    normalized_spec = normalize_cv_spec(_as_mapping(task_bundle.get("raw_spec")))
    intent_expectations = _intent_expectations_from_normalized_spec(normalized_spec)
    raw_validation_findings = validate_contract(normalized_spec)
    validation_findings = _normalize_validation_findings(
        raw_findings=raw_validation_findings,
        normalize_finding=normalize_finding,
        run_id=run_id,
    )

    run = RunContract(
        run_id=run_id,
        task_id=task_id,
        status=RunStatus.RUNNING,
        created_at=started_at,
        updated_at=started_at,
        cv_spec_version=str(normalized_spec.get("version", "unknown")),
        logs=["single-agent full-spec baseline runner started"],
        validation_findings=list(validation_findings),
        config_snapshot={
            "runner": "fullspec_single_agent_runner",
            "mode": mode,
            "condition_label": mode,
            "max_steps": attempt_limit,
            "max_repairs": repair_budget,
            "max_files": file_budget,
            "fail_at_step": int(fail_at_step),
            "llm_client": "spec2vision_agent_runtime.LLMClient",
            "catalog_path": resolved_catalog_path.as_posix(),
            "spec_path": str(task_bundle.get("spec_path", "")),
            "repeat_index": int(repeat_index),
            "repeat_count": int(repeat_count),
            "repeat_seed": repeat_seed,
            "repeat_group_id": repeat_group_id,
            "evaluation_profile": normalized_evaluation_profile,
            "history_context": history_context,
        },
    )
    store.create_run(run)
    for finding in validation_findings:
        store.add_finding(run_id, finding)

    base_rel = f"baselines/{mode}"
    workspace_rel_root = f"{base_rel}/workspace"
    notes_rel = f"{base_rel}/run_notes.md"
    trace_rel = f"{base_rel}/trace.json"
    logs_rel = f"{base_rel}/logs.txt"
    run_json_rel = f"{base_rel}/run.json"
    semantic_eval_rel = f"{base_rel}/semantic_eval.json"
    normalized_spec_rel = f"{base_rel}/normalized_spec.json"
    validation_rel = f"{base_rel}/validation_findings.json"
    context_text_rel = f"{base_rel}/context/context.txt"
    context_manifest_rel = f"{base_rel}/context/context_manifest.json"
    prompt_rel = f"{base_rel}/prompt.txt"
    prompt_manifest_rel = f"{base_rel}/prompt_manifest.json"
    spec_snapshot_rel = f"{base_rel}/spec_source.yaml"
    notes_path = run_dir / notes_rel
    trace_path = run_dir / trace_rel
    logs_path = run_dir / logs_rel
    run_json_path = run_dir / run_json_rel
    workspace_root = run_dir / workspace_rel_root

    _write_json(run_dir / normalized_spec_rel, dict(normalized_spec))
    _write_json(
        run_dir / validation_rel,
        {
            "task_id": task_id,
            "finding_count": len(validation_findings),
            "findings": [
                finding.model_dump(
                    mode="json",
                    by_alias=True,
                    round_trip=True,
                    exclude_computed_fields=True,
                )
                for finding in validation_findings
            ],
        },
    )
    _write_text(
        run_dir / spec_snapshot_rel,
        yaml.safe_dump(
            dict(_as_mapping(task_bundle.get("raw_spec"))),
            sort_keys=True,
            allow_unicode=False,
        ),
    )

    validation_failed = any(
        str(getattr(finding, "severity", "")).strip().lower() == "error"
        for finding in raw_validation_findings
    )

    context_text = ""
    context_manifest: dict[str, Any] = {}
    context_policy: dict[str, int] = {}
    resolved_history_context = dict(history_context)
    if not validation_failed:
        (
            context_text,
            context_manifest,
            context_policy,
            resolved_history_context,
        ) = _build_context_bundle(
            run_id=run_id,
            task_id=task_id,
            normalized_spec=normalized_spec,
            store=store,
            repo_root=repo_root,
            run_updated_at=started_at,
            history_snapshot=history_snapshot,
        )
        _write_text(run_dir / context_text_rel, context_text)
        _write_json(run_dir / context_manifest_rel, context_manifest)

    llm_client = LLMClient()
    project_name = _safe_project_name(task_id)
    final_project_name = project_name
    unavailable_modules = _runtime_unavailable_modules()

    attempt_events: list[dict[str, Any]] = []
    llm_artifact_paths: list[str] = []
    registered_artifacts: set[str] = set()
    log_lines = [
        "single-agent full-spec baseline runner started",
        f"task_id={task_id}",
        f"catalog_path={resolved_catalog_path.as_posix()}",
        f"spec_path={task_bundle.get('spec_path', '')}",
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
        if validation_failed:
            terminal_failure_code = "SPEC_VALIDATION_ERROR"
            terminal_failure_message = "normalized CV-Spec validation failed"
            terminal_failure_evidence = [
                validation_rel,
                normalized_spec_rel,
                spec_snapshot_rel,
            ]
        else:
            for relative_path, artifact_role, kind, description in (
                (
                    normalized_spec_rel,
                    role,
                    ArtifactKind.JSON,
                    "full-spec baseline normalized spec",
                ),
                (
                    validation_rel,
                    role,
                    ArtifactKind.JSON,
                    "full-spec baseline validation findings",
                ),
                (
                    context_text_rel,
                    role,
                    ArtifactKind.FILE,
                    "full-spec baseline context text",
                ),
                (
                    context_manifest_rel,
                    role,
                    ArtifactKind.JSON,
                    "full-spec baseline context manifest",
                ),
                (
                    spec_snapshot_rel,
                    role,
                    ArtifactKind.FILE,
                    "full-spec baseline raw spec snapshot",
                ),
            ):
                _register_artifact(
                    relative_path=relative_path,
                    artifact_role=artifact_role,
                    kind=kind,
                    description=description,
                )

            for attempt in range(attempt_limit):
                if fail_at_step == attempt:
                    raise RuntimeError(f"forced failure at step {attempt}")

                is_repair = attempt > 0
                stage_label = "repair" if is_repair else "generate"
                attempt_prompt_rel = (
                    f"{base_rel}/iterations/attempt-{attempt:02d}-prompt.txt"
                )
                attempt_prompt_manifest_rel = (
                    f"{base_rel}/iterations/attempt-{attempt:02d}-prompt_manifest.json"
                )
                llm_call_rel = (
                    f"{base_rel}/llm_calls/attempt-{attempt:02d}-call-01.json"
                )
                response_rel = (
                    f"{base_rel}/iterations/attempt-{attempt:02d}-response.txt"
                )
                checks_rel = f"{base_rel}/iterations/attempt-{attempt:02d}-checks.json"
                checks_payload: dict[str, Any] = {}
                step_failure_code: str | None = None
                step_failure_message = ""

                run_metadata = {
                    "run_id": run_id,
                    "task_id": task_id,
                    "mode": mode,
                    "stage": stage_label,
                    "attempt_index": attempt,
                    "repeat_index": int(repeat_index),
                    "repeat_count": int(repeat_count),
                    "repeat_seed": repeat_seed,
                    "spec_version": str(normalized_spec.get("version", "unknown")),
                    "catalog_path": resolved_catalog_path.as_posix(),
                    "spec_path": str(task_bundle.get("spec_path", "")),
                }
                repair_payload = None
                if is_repair:
                    repair_payload = {
                        "failure_code": str(
                            last_failure_payload.get("failure_code", "")
                        ),
                        "failure_message": _bounded_text(
                            str(last_failure_payload.get("failure_message", "")),
                            max_chars=1200,
                        ),
                        "failure_evidence": _as_mapping(
                            last_failure_payload.get("failure_evidence")
                        ),
                    }
                prompt_text, prompt_manifest = _render_prompt(
                    normalized_spec=normalized_spec,
                    context_text=context_text,
                    run_metadata=run_metadata,
                    project_name=project_name,
                    max_files=file_budget,
                    unavailable_modules=unavailable_modules,
                    failure_payload=repair_payload,
                )
                _write_text(run_dir / attempt_prompt_rel, prompt_text)
                _write_json(run_dir / attempt_prompt_manifest_rel, prompt_manifest)
                if attempt == 0:
                    _write_text(run_dir / prompt_rel, prompt_text)
                    _write_json(run_dir / prompt_manifest_rel, prompt_manifest)

                step_start = _utc_now()
                response_text = ""
                llm_response: Any | None = None
                schema_recovery_used = False
                try:
                    llm_response = llm_client.complete(
                        messages=[{"role": "user", "content": prompt_text}],
                        metadata={
                            "role": "single_agent_fullspec_baseline",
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
                    llm_artifact_paths.extend(
                        [
                            attempt_prompt_rel,
                            attempt_prompt_manifest_rel,
                            llm_call_rel,
                            response_rel,
                        ]
                    )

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
                        file_map = _apply_fullspec_intent_contract_defaults(
                            file_map=file_map,
                            task_id=task_id,
                            normalized_spec=normalized_spec,
                            intent_expectations=intent_expectations,
                        )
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
                        candidate_score = tuple(
                            int(bool(checks_payload.get(key)))
                            for key in (
                                "tests_passed",
                                "pipeline_runnable",
                                "generated_tests_passed",
                                "core_checks_passed",
                                "dry_run_ok",
                                "importable",
                                "pytest_executed",
                            )
                        )
                        best_score = tuple(
                            int(bool(best_checks.get(key)))
                            for key in (
                                "tests_passed",
                                "pipeline_runnable",
                                "generated_tests_passed",
                                "core_checks_passed",
                                "dry_run_ok",
                                "importable",
                                "pytest_executed",
                            )
                        )
                        if not best_checks or candidate_score > best_score:
                            best_checks = dict(checks_payload)
                            best_checks_attempt_index = int(attempt)
                            best_checks_rel_path = checks_rel
                            best_project_name = project_name
                        if bool(checks_payload.get("pipeline_runnable")) and bool(
                            checks_payload.get("tests_passed")
                        ):
                            completed_success = True
                        else:
                            step_failure_code, step_failure_message = (
                                _failure_from_checks(checks_payload)
                            )

                step_end = _utc_now()
                duration_ms = (step_end - step_start).total_seconds() * 1000

                step_artifacts: list[Any] = [
                    _register_artifact(
                        relative_path=attempt_prompt_rel,
                        artifact_role=role,
                        kind=ArtifactKind.FILE,
                        description=f"full-spec baseline attempt {attempt} prompt",
                    ),
                    _register_artifact(
                        relative_path=attempt_prompt_manifest_rel,
                        artifact_role=role,
                        kind=ArtifactKind.JSON,
                        description=f"full-spec baseline attempt {attempt} prompt manifest",
                    ),
                ]
                if attempt == 0:
                    _register_artifact(
                        relative_path=prompt_rel,
                        artifact_role=role,
                        kind=ArtifactKind.FILE,
                        description="full-spec baseline initial prompt",
                    )
                    _register_artifact(
                        relative_path=prompt_manifest_rel,
                        artifact_role=role,
                        kind=ArtifactKind.JSON,
                        description="full-spec baseline initial prompt manifest",
                    )
                if llm_response is not None:
                    step_artifacts.append(
                        _register_artifact(
                            relative_path=llm_call_rel,
                            artifact_role=role,
                            kind=ArtifactKind.JSON,
                            description=f"full-spec baseline llm transcript attempt {attempt}",
                        )
                    )
                    step_artifacts.append(
                        _register_artifact(
                            relative_path=response_rel,
                            artifact_role=role,
                            kind=ArtifactKind.FILE,
                            description=f"full-spec baseline llm response attempt {attempt}",
                        )
                    )
                if checks_payload:
                    step_artifacts.append(
                        _register_artifact(
                            relative_path=checks_rel,
                            artifact_role=AgentRole.TESTER,
                            kind=ArtifactKind.JSON,
                            description=f"full-spec baseline deterministic checks attempt {attempt}",
                        )
                    )

                step_status = (
                    RoleStepStatus.SUCCESS
                    if step_failure_code is None and completed_success
                    else RoleStepStatus.FAILED
                )
                summary = (
                    f"full-spec baseline attempt {attempt + 1} succeeded"
                    if step_status == RoleStepStatus.SUCCESS
                    else f"full-spec baseline attempt {attempt + 1} failed ({step_failure_code or 'unknown'})"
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
                            "single-agent full-spec baseline attempt"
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
                can_repair = repairs_used < repair_budget and attempt < (
                    attempt_limit - 1
                )
                if can_repair:
                    repairs_used += 1
                    continue

                terminal_failure_code = step_failure_code
                terminal_failure_message = step_failure_message
                terminal_failure_evidence = [
                    attempt_prompt_rel,
                    attempt_prompt_manifest_rel,
                ]
                if llm_response is not None:
                    terminal_failure_evidence.extend([llm_call_rel, response_rel])
                if checks_payload:
                    terminal_failure_evidence.append(checks_rel)
                break

        ended_at = _utc_now()
        duration_ms_total = (ended_at - started_at).total_seconds() * 1000
        semantic_source_bundle = _semantic_text_bundle_from_workspace(
            run_dir=run_dir,
            workspace_rel_root=workspace_rel_root,
            project_name=final_project_name,
        )
        semantic_generated_text = str(semantic_source_bundle.get("generated_text", ""))
        if not semantic_generated_text.strip():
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
            semantic_eval = _evaluate_semantic_alignment(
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
                    description="full-spec baseline generated workspace artifact",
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
            mismatch_finding = normalize_finding(
                {
                    "severity": "warning",
                    "code": "MODEL_TASK_INCOMPATIBLE",
                    "message": (
                        "full-spec single-agent baseline output appears semantically "
                        f"misaligned with normalized-spec anchors for {task_id}"
                    ),
                    "evidence_refs": [
                        semantic_eval_rel,
                        *list(semantic_source_bundle.get("artifact_paths", []))[-6:],
                        *llm_artifact_paths[-6:],
                    ],
                    "source": "fullspec_single_agent_runner",
                },
                run_id=run_id,
                default_stage=mode,
                default_role=role.value,
                default_source="fullspec_single_agent_runner",
            )
            store.add_finding(run_id, mismatch_finding)

        if not completed_success:
            terminal_finding = normalize_finding(
                {
                    "severity": "error",
                    "code": terminal_failure_code or "ROLE_EXECUTION_FAILED",
                    "message": terminal_failure_message or "full-spec baseline failed",
                    "evidence_refs": terminal_failure_evidence,
                    "source": "fullspec_single_agent_runner",
                },
                run_id=run_id,
                default_stage=mode,
                default_role=role.value,
                default_source="fullspec_single_agent_runner",
            )
            store.add_finding(run_id, terminal_finding)

        _write_text(
            notes_path,
            "\n".join(
                [
                    "# Full-Spec Single-Agent Baseline",
                    "",
                    f"- run_id: {run_id}",
                    f"- task_id: {task_id}",
                    f"- mode: {mode}",
                    f"- catalog_path: {resolved_catalog_path.as_posix()}",
                    f"- spec_path: {task_bundle.get('spec_path', '')}",
                    f"- max_steps: {attempt_limit}",
                    f"- max_repairs: {repair_budget}",
                    f"- max_files: {file_budget}",
                    f"- evaluation_profile: {normalized_evaluation_profile}",
                    f"- repeat_index: {repeat_index}",
                    f"- repeat_count: {repeat_count}",
                    f"- repeat_seed: {repeat_seed}",
                    f"- repeat_group_id: {repeat_group_id}",
                    f"- validation_failed: {validation_failed}",
                    f"- completed_success: {completed_success}",
                    f"- evaluated_attempt_index: {best_checks_attempt_index}",
                    f"- last_attempt_failure_code: {last_attempt_failure_code}",
                    f"- terminal_failure_code: {terminal_failure_code}",
                    "",
                    "This condition is single-agent, full-spec grounded, non-multi-role, and reuses the shared LLM/run-store/failure-summary family.",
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
                "catalog_path": resolved_catalog_path.as_posix(),
                "spec_path": str(task_bundle.get("spec_path", "")),
                "prompt_template_id": _PROMPT_TEMPLATE_ID,
                "prompt_template_version": _PROMPT_TEMPLATE_VERSION,
                "context_policy": context_policy,
                "history_context": resolved_history_context,
                "context_text_path": context_text_rel if context_text else None,
                "context_manifest_path": context_manifest_rel
                if context_manifest
                else None,
                "normalized_spec_path": normalized_spec_rel,
                "validation_findings_path": validation_rel,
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
                "max_steps": attempt_limit,
                "max_repairs": repair_budget,
                "max_files": file_budget,
                "evaluation_profile": normalized_evaluation_profile,
                "catalog_path": resolved_catalog_path.as_posix(),
                "spec_path": str(task_bundle.get("spec_path", "")),
                "history_context": resolved_history_context,
                "workspace_rel_root": workspace_rel_root,
                "project_name": final_project_name,
                "evaluated_attempt_index": best_checks_attempt_index,
                "last_attempt_failure_code": last_attempt_failure_code,
                "terminal_failure_code": terminal_failure_code,
                "artifacts": sorted(
                    {
                        notes_rel,
                        trace_rel,
                        logs_rel,
                        run_json_rel,
                        semantic_eval_rel,
                        normalized_spec_rel,
                        validation_rel,
                        spec_snapshot_rel,
                        *(
                            [context_text_rel, context_manifest_rel]
                            if context_text
                            else []
                        ),
                        *([prompt_rel, prompt_manifest_rel] if context_text else []),
                        *llm_artifact_paths,
                        *workspace_files,
                    }
                ),
            },
        )

        for relative_path, artifact_role, kind, description in (
            (notes_rel, role, ArtifactKind.FILE, "full-spec baseline notes"),
            (trace_rel, role, ArtifactKind.JSON, "full-spec baseline trace"),
            (logs_rel, role, ArtifactKind.LOG, "full-spec baseline logs"),
            (run_json_rel, role, ArtifactKind.JSON, "full-spec baseline run summary"),
            (
                semantic_eval_rel,
                role,
                ArtifactKind.JSON,
                "full-spec baseline semantic alignment evaluation",
            ),
            (
                normalized_spec_rel,
                role,
                ArtifactKind.JSON,
                "full-spec baseline normalized spec snapshot",
            ),
            (
                validation_rel,
                role,
                ArtifactKind.JSON,
                "full-spec baseline validation findings snapshot",
            ),
            (
                spec_snapshot_rel,
                role,
                ArtifactKind.FILE,
                "full-spec baseline raw spec snapshot",
            ),
        ):
            _register_artifact(
                relative_path=relative_path,
                artifact_role=artifact_role,
                kind=kind,
                description=description,
            )
        if context_text:
            for relative_path in (
                context_text_rel,
                context_manifest_rel,
                prompt_rel,
                prompt_manifest_rel,
            ):
                _register_artifact(
                    relative_path=relative_path,
                    artifact_role=role,
                    kind=_artifact_kind_from_path(ArtifactKind, relative_path),
                    description="full-spec baseline prompt/context artifact",
                )

        if completed_success:
            store.update_status(run_id, RunStatus.COMPLETED)
        else:
            store.update_status(
                run_id,
                RunStatus.FAILED,
                halt_reason=terminal_failure_message or "full-spec baseline failed",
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
                    "# Full-Spec Single-Agent Baseline",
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
                "max_steps": attempt_limit,
                "max_repairs": repair_budget,
                "max_files": file_budget,
                "evaluation_profile": normalized_evaluation_profile,
                "artifacts": [notes_rel, trace_rel, logs_rel, run_json_rel],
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
                description="full-spec baseline failure trace",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=notes_rel,
                kind=ArtifactKind.FILE,
                description="full-spec baseline failure notes",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=logs_rel,
                kind=ArtifactKind.LOG,
                description="full-spec baseline failure logs",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=run_json_rel,
                kind=ArtifactKind.JSON,
                description="full-spec baseline failure run summary",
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
                "source": "fullspec_single_agent_runner",
            },
            run_id=run_id,
            default_stage=mode,
            default_role=role.value,
            default_source="fullspec_single_agent_runner",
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
                summary="full-spec baseline failed",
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
                "spec_constraints_heuristically_satisfied": False,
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run full-spec single-agent baseline loop."
    )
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
        help="Evaluation profile for deterministic harness checks.",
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
    parser.add_argument(
        "--history-snapshot",
        default=None,
        help="Optional immutable pre-wave history snapshot used instead of live run-store recency context.",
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
        run_id = run_fullspec_single_agent_baseline(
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
            catalog_path=Path(str(args.catalog_path)),
            history_snapshot_path=(
                None
                if args.history_snapshot is None
                else Path(str(args.history_snapshot))
            ),
            evaluation_profile=str(args.evaluation_profile),
        )
        run_ids.append(run_id)
        print(f"full-spec baseline run_id={run_id}")
    if len(task_ids) > 1 and len(run_ids) > 1:
        group_id = f"command-single-agent-fullspec-{_utc_now_compact()}-{uuid4().hex[:6].lower()}"
        store = RunStore(db_path=db_path, artifact_root=artifact_root)
        group_dir = store.group_runs(
            run_ids,
            group_id=group_id,
            metadata={
                "command_name": "fullspec_single_agent_runner",
                "task_count": len(task_ids),
                "run_count": len(run_ids),
            },
        )
        if group_dir is not None:
            print(
                "full-spec baseline run_group="
                f"{group_dir.relative_to(artifact_root).as_posix()}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
