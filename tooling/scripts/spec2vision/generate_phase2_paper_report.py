from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from fnmatch import fnmatch
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

try:
    from tooling.scripts.spec2vision._phase2_condition_metadata import (
        condition_metadata,
        ordered_conditions,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from tooling.scripts.spec2vision._phase2_condition_metadata import (  # type: ignore
        condition_metadata,
        ordered_conditions,
    )

try:
    from research.analysis.rate_intervals import (
        aggregate_boolean_rate,
        format_rate_with_interval,
    )
    from research.analysis.run_bundle_metadata import (
        load_bundle_metadata,
        semantic_eval_payload as _shared_semantic_eval_payload,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from research.analysis.rate_intervals import (  # type: ignore
        aggregate_boolean_rate,
        format_rate_with_interval,
    )
    from research.analysis.run_bundle_metadata import (  # type: ignore
        load_bundle_metadata,
        semantic_eval_payload as _shared_semantic_eval_payload,
    )


PHASE2_SMOKE_REQUIRED_PATHS: tuple[str, ...] = (
    "context/context_manifest.json",
    "experiment/experiment_manifest.json",
    "failure_summary.json",
    "failure_summary.md",
    "run_outcome.json",
)

NAIVE_BASELINE_REQUIRED_PATHS: tuple[str, ...] = (
    "baselines/naive_prompt/run_notes.md",
    "baselines/naive_prompt/trace.json",
    "baselines/naive_prompt/logs.txt",
    "baselines/naive_prompt/run.json",
    "baselines/naive_prompt/semantic_eval.json",
    "baselines/naive_prompt/prompt.txt",
    "baselines/naive_prompt/response.txt",
    "run_outcome.json",
    "failure_summary.json",
    "failure_summary.md",
)

CODING_BASELINE_REQUIRED_PATHS: tuple[str, ...] = (
    "baselines/coding_agent/run_notes.md",
    "baselines/coding_agent/trace.json",
    "baselines/coding_agent/logs.txt",
    "baselines/coding_agent/run.json",
    "baselines/coding_agent/semantic_eval.json",
    "run_outcome.json",
    "failure_summary.json",
    "failure_summary.md",
)

CODING_SPEC_AWARE_BASELINE_REQUIRED_PATHS: tuple[str, ...] = (
    "baselines/coding_agent_spec_aware/run_notes.md",
    "baselines/coding_agent_spec_aware/trace.json",
    "baselines/coding_agent_spec_aware/logs.txt",
    "baselines/coding_agent_spec_aware/run.json",
    "baselines/coding_agent_spec_aware/semantic_eval.json",
    "baselines/coding_agent_spec_aware/normalized_spec.json",
    "baselines/coding_agent_spec_aware/spec_source.yaml",
    "baselines/coding_agent_spec_aware/spec_requirements.json",
    "baselines/coding_agent_spec_aware/task_context.txt",
    "run_outcome.json",
    "failure_summary.json",
    "failure_summary.md",
)

SOURCE_SPEC_BASELINE_REQUIRED_PATHS: tuple[str, ...] = (
    "baselines/single_agent_source_spec/run_notes.md",
    "baselines/single_agent_source_spec/trace.json",
    "baselines/single_agent_source_spec/logs.txt",
    "baselines/single_agent_source_spec/run.json",
    "baselines/single_agent_source_spec/semantic_eval.json",
    "baselines/single_agent_source_spec/source_spec.yaml",
    "baselines/single_agent_source_spec/prompt.txt",
    "baselines/single_agent_source_spec/prompt_input_manifest.json",
    "baselines/single_agent_source_spec/evaluator_expectations.json",
    "run_outcome.json",
    "failure_summary.json",
    "failure_summary.md",
)

FULLSPEC_BASELINE_REQUIRED_PATHS: tuple[str, ...] = (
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
    "run_outcome.json",
    "failure_summary.json",
    "failure_summary.md",
)

DEFAULT_MANIFEST_DELTA_EXCLUDES: tuple[str, ...] = (
    "manifest.json",
    "**/__pycache__/*",
    "**/.pytest_cache/*",
    "**/*.pyc",
    "**/*.pyo",
)

SUCCESS_REVIEW_CODES = {
    "CRITIC_SUCCESS_REVIEW",
}


def _repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("unable to locate repository root")


def _resolve_config_relative_path(*, config_path: Path, raw_path: str) -> Path:
    candidate = Path(str(raw_path))
    if candidate.is_absolute():
        return candidate
    repo_root = _repo_root()
    try:
        config_is_in_repo = config_path.resolve().is_relative_to(repo_root)
    except ValueError:
        config_is_in_repo = False
    base = repo_root if config_is_in_repo else config_path.resolve().parent
    return (base / candidate).resolve()


def _load_extract_metrics_module() -> ModuleType:
    module_path = _repo_root() / "research" / "analysis" / "extract_metrics.py"
    spec = importlib.util.spec_from_file_location(
        "spec2vision_extract_metrics_module",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load extract_metrics module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    return []


def _text_value(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if not normalized or normalized.lower() == "none":
        return None
    return normalized


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_read_json(path: Path) -> dict[str, Any]:
    try:
        payload = _read_json(path)
    except (OSError, json.JSONDecodeError):
        return {}
    if isinstance(payload, Mapping):
        return dict(payload)
    return {}


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    return None


def _pct(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round((100.0 * numerator) / float(denominator), 2)


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if isinstance(payload, Mapping):
        return dict(payload)
    return {}


def _load_run_snapshots(artifact_root: Path) -> dict[str, dict[str, Any]]:
    db_path = artifact_root / "run_store.sqlite3"
    if not db_path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        records = connection.execute(
            "SELECT run_id, run_json FROM run_snapshots"
        ).fetchall()
    for record in records:
        run_id = str(record["run_id"])
        try:
            payload = json.loads(str(record["run_json"]))
        except json.JSONDecodeError:
            payload = {}
        rows[run_id] = dict(payload) if isinstance(payload, Mapping) else {}
    return rows


def _task_id_from_bundle(run_dir: Path) -> str | None:
    candidates = (
        run_dir / "failure_summary.json",
        run_dir / "baselines" / "coding_agent_spec_aware" / "run.json",
        run_dir / "baselines" / "single_agent_source_spec" / "run.json",
        run_dir / "baselines" / "single_agent_fullspec" / "run.json",
        run_dir / "baselines" / "naive_prompt" / "run.json",
        run_dir / "baselines" / "coding_agent" / "run.json",
    )
    for candidate in candidates:
        payload = _safe_read_json(candidate)
        task_id = payload.get("task_id")
        if isinstance(task_id, str) and task_id.strip():
            return task_id
    return None


def _discover_run_dirs(runs_root: Path) -> list[Path]:
    discovered: list[Path] = []
    for run_dir in sorted(path for path in runs_root.rglob("*") if path.is_dir()):
        name = run_dir.name
        if not (name.startswith("run-") or name.startswith("baseline-")):
            continue
        if any(
            (
                (run_dir / "manifest.json").exists(),
                (run_dir / "run.json").exists(),
                (run_dir / "run_outcome.json").exists(),
                (run_dir / "failure_summary.json").exists(),
            )
        ):
            discovered.append(run_dir)
    return discovered


def _has_discoverable_runs(runs_root: Path) -> bool:
    return bool(_discover_run_dirs(runs_root))


def _discover_runs_roots_from_parent(
    *,
    runs_parent: Path,
    root_glob: str,
) -> list[Path]:
    roots: list[Path] = []
    if not runs_parent.exists():
        return roots
    if _has_discoverable_runs(runs_parent):
        roots.append(runs_parent)
    for candidate in sorted(path for path in runs_parent.iterdir() if path.is_dir()):
        if root_glob and not fnmatch(candidate.name, root_glob):
            continue
        if _has_discoverable_runs(candidate):
            roots.append(candidate)
    deduped: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        normalized = root.resolve().as_posix()
        if normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(root)
    return deduped


def _resolve_selected_runs_roots(
    *,
    artifact_root: Path,
    runs_root: Path | None,
    runs_roots: Sequence[Path] | None,
) -> list[Path]:
    if runs_roots:
        selected = [Path(item) for item in runs_roots]
    elif runs_root is not None:
        selected = [runs_root]
    else:
        selected = [artifact_root / "runs"]
    deduped: list[Path] = []
    seen: set[str] = set()
    for item in selected:
        normalized = item.resolve().as_posix()
        if normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(item)
    return deduped


def _infer_condition(
    *,
    run_id: str,
    run_payload: Mapping[str, Any],
    run_dir: Path,
) -> str:
    config_snapshot = _as_mapping(run_payload.get("config_snapshot"))
    explicit = str(config_snapshot.get("condition_label", "")).strip()
    if explicit:
        return explicit
    mode = str(config_snapshot.get("mode", "")).strip().lower()
    if mode:
        return mode
    if run_id.startswith("baseline-source-spec-") or run_id.startswith(
        "baseline-single-agent-source-spec-"
    ):
        return "single_agent_source_spec"
    if run_id.startswith("baseline-coding-spec-aware-"):
        return "coding_agent_spec_aware"
    if run_id.startswith("baseline-fullspec-") or run_id.startswith(
        "baseline-single-agent-fullspec-"
    ):
        return "single_agent_fullspec"
    if run_id.startswith("baseline-naive-"):
        return "naive_prompt"
    if run_id.startswith("baseline-coding-"):
        return "coding_agent"
    if (run_dir / "baselines" / "single_agent_source_spec").exists():
        return "single_agent_source_spec"
    if (run_dir / "baselines" / "single_agent_fullspec").exists():
        return "single_agent_fullspec"
    if (run_dir / "baselines" / "naive_prompt").exists():
        return "naive_prompt"
    if (run_dir / "baselines" / "coding_agent_spec_aware").exists():
        return "coding_agent_spec_aware"
    if (run_dir / "baselines" / "coding_agent").exists():
        return "coding_agent"
    # AI-ANCHOR: phase2-report-condition-inference: deterministic fallback order
    # preserves condition labels for historical runs missing explicit metadata.
    return "spec2vision"


def _repeat_metadata(
    *,
    run_payload: Mapping[str, Any],
    run_dir: Path,
) -> dict[str, Any]:
    snapshot = _as_mapping(run_payload.get("config_snapshot"))
    baseline_payload = {}
    for candidate in (
        run_dir / "baselines" / "coding_agent_spec_aware" / "run.json",
        run_dir / "baselines" / "single_agent_source_spec" / "run.json",
        run_dir / "baselines" / "single_agent_fullspec" / "run.json",
        run_dir / "baselines" / "naive_prompt" / "run.json",
        run_dir / "baselines" / "coding_agent" / "run.json",
    ):
        if candidate.exists():
            baseline_payload = _safe_read_json(candidate)
            break
    source = {**baseline_payload, **snapshot}
    return {
        "repeat_index": int(source.get("repeat_index", 0) or 0),
        "repeat_count": int(source.get("repeat_count", 1) or 1),
        "repeat_seed": source.get("repeat_seed"),
        "repeat_group_id": (
            None
            if source.get("repeat_group_id") is None
            else str(source.get("repeat_group_id")).strip() or None
        ),
    }


def _bool_metric(row: Mapping[str, Any], key: str) -> bool | None:
    if key not in row:
        return None
    return _coerce_bool(row.get(key))


def _manifest_artifact_set(run_dir: Path) -> set[str]:
    payload = _safe_read_json(run_dir / "manifest.json")
    artifacts = _as_list(payload.get("artifacts"))
    refs: set[str] = set()
    for item in artifacts:
        mapping = _as_mapping(item)
        rel = str(mapping.get("relative_path", "")).strip()
        if rel:
            refs.add(rel)
    return refs


def _list_disk_files(run_dir: Path) -> set[str]:
    refs: set[str] = set()
    for path in sorted(run_dir.rglob("*")):
        if path.is_file():
            refs.add(path.relative_to(run_dir).as_posix())
    return refs


def _prompt_manifest_count(run_dir: Path) -> int:
    refs: set[str] = set()
    for path in run_dir.glob("prompts/*/prompt_manifest.json"):
        if path.is_file():
            refs.add(path.relative_to(run_dir).as_posix())
    for path in (run_dir / "baselines" / "single_agent_fullspec").rglob(
        "*prompt_manifest.json"
    ):
        if path.is_file():
            refs.add(path.relative_to(run_dir).as_posix())
    return len(refs)


def _matches_any(path: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch(path, pattern) for pattern in patterns)


def _required_paths_for_condition(
    *,
    condition: str,
    config: Mapping[str, Any],
) -> tuple[str, ...]:
    reproducibility = _as_mapping(config.get("reproducibility"))
    configured = tuple(
        str(item).strip()
        for item in _as_list(reproducibility.get("run_bundle_required_artifacts"))
        if str(item).strip()
    )
    if condition == "coding_agent_spec_aware":
        return CODING_SPEC_AWARE_BASELINE_REQUIRED_PATHS
    if condition == "single_agent_source_spec":
        return SOURCE_SPEC_BASELINE_REQUIRED_PATHS
    if condition == "single_agent_fullspec":
        return FULLSPEC_BASELINE_REQUIRED_PATHS
    if condition == "naive_prompt":
        return NAIVE_BASELINE_REQUIRED_PATHS
    if condition == "coding_agent":
        return CODING_BASELINE_REQUIRED_PATHS
    if configured:
        return tuple(sorted(set((*configured, *PHASE2_SMOKE_REQUIRED_PATHS))))
    return PHASE2_SMOKE_REQUIRED_PATHS


def _artifact_hygiene_policy(config: Mapping[str, Any]) -> dict[str, Any]:
    reproducibility = _as_mapping(config.get("reproducibility"))
    hygiene = _as_mapping(reproducibility.get("artifact_hygiene"))
    excludes = [
        str(item).strip()
        for item in _as_list(hygiene.get("manifest_delta_exclude_globs"))
        if str(item).strip()
    ]
    if not excludes:
        excludes = list(DEFAULT_MANIFEST_DELTA_EXCLUDES)
    return {
        "manifest_delta_exclude_globs": excludes,
    }


def _run_window(rows: Sequence[Mapping[str, Any]]) -> tuple[str | None, str | None]:
    created = sorted(
        str(item.get("created_at"))
        for item in rows
        if isinstance(item.get("created_at"), str) and str(item.get("created_at"))
    )
    if not created:
        return None, None
    return created[0], created[-1]


def _observed_repeat_config(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    repeat_indices: set[int] = set()
    cell_repeats: dict[tuple[str, str], set[int]] = defaultdict(set)
    for item in rows:
        task_id = _text_value(item.get("task_id"))
        condition = _text_value(item.get("condition")) or _text_value(item.get("mode"))
        repeat_index = item.get("repeat_index")
        if task_id is None or condition is None:
            continue
        if repeat_index is None:
            continue
        try:
            normalized_index = int(repeat_index)
        except (TypeError, ValueError):
            continue
        repeat_indices.add(normalized_index)
        cell_repeats[(condition, task_id)].add(normalized_index)
    if not cell_repeats:
        return {
            "repeat_indices": [],
            "repeat_index_count": 0,
            "condition_task_cells": 0,
            "observed_repeats_per_cell_min": 0,
            "observed_repeats_per_cell_max": 0,
            "effective_repeat_count": 0,
            "effective_repeat_count_consistent": False,
        }
    observed_counts = sorted(len(indices) for indices in cell_repeats.values())
    min_count = observed_counts[0]
    max_count = observed_counts[-1]
    # AI-ANCHOR: phase2-report-observed-repeats: include observed repeat
    # coverage from analyzed bundles so report readers can distinguish static
    # config defaults from effective repeats in the selected run wave.
    return {
        "repeat_indices": sorted(repeat_indices),
        "repeat_index_count": len(repeat_indices),
        "condition_task_cells": len(cell_repeats),
        "observed_repeats_per_cell_min": min_count,
        "observed_repeats_per_cell_max": max_count,
        "effective_repeat_count": min_count if min_count == max_count else min_count,
        "effective_repeat_count_consistent": min_count == max_count,
    }


def _declared_repeat_config(execution: Mapping[str, Any]) -> dict[str, Any]:
    repeats = _as_mapping(execution.get("repeats"))

    def _safe_int(value: Any, *, default: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return default
        return default if parsed < 1 else parsed

    configured_repeat_count = _safe_int(
        execution.get("repeat_count", repeats.get("count", repeats.get("default", 1))),
        default=1,
    )
    primary_repeat_count = _safe_int(
        execution.get(
            "primary_repeat_count", repeats.get("primary", configured_repeat_count)
        ),
        default=configured_repeat_count,
    )
    baseline_repeat_count = _safe_int(
        execution.get(
            "baseline_repeat_count", repeats.get("baselines", configured_repeat_count)
        ),
        default=configured_repeat_count,
    )
    return {
        "repeat_count": configured_repeat_count,
        "primary_repeat_count": primary_repeat_count,
        "baseline_repeat_count": baseline_repeat_count,
        "legacy_repeats": {str(key): repeats[key] for key in sorted(repeats)},
    }


def _shallow_contract_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_condition: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "run_count": 0,
            "applicable_count": 0,
            "passed_count": 0,
        }
    )
    for item in rows:
        condition = str(item.get("condition", "unknown")).strip() or "unknown"
        bucket = by_condition[condition]
        bucket["run_count"] += 1
        if _coerce_bool(item.get("shallow_contract_applicable")) is True:
            bucket["applicable_count"] += 1
            if _coerce_bool(item.get("shallow_contract_passed")) is True:
                bucket["passed_count"] += 1
    rendered = []
    for condition, payload in sorted(by_condition.items()):
        applicable = int(payload["applicable_count"])
        passed = int(payload["passed_count"])
        rendered.append(
            {
                "condition": condition,
                "run_count": int(payload["run_count"]),
                "applicable_count": applicable,
                "passed_count": passed,
                "strict_pass_rate_pct": _pct(passed, applicable),
            }
        )
    return {
        "run_count": len(rows),
        "applicable_count": sum(
            1
            for item in rows
            if _coerce_bool(item.get("shallow_contract_applicable")) is True
        ),
        "passed_count": sum(
            1
            for item in rows
            if _coerce_bool(item.get("shallow_contract_passed")) is True
        ),
        "by_condition": rendered,
    }


def _strict_contract_success(
    *,
    shallow_contract_applicable: bool | None,
    shallow_contract_passed: bool | None,
) -> bool | None:
    if shallow_contract_applicable is True:
        if shallow_contract_passed is None:
            return None
        return bool(shallow_contract_passed)
    return None


def _strict_delivery_success(
    *,
    full_test_success: bool | None,
    shallow_contract_applicable: bool | None,
    shallow_contract_passed: bool | None,
) -> bool | None:
    if full_test_success is None:
        return None
    if shallow_contract_applicable is True:
        if shallow_contract_passed is None:
            return None
        return bool(full_test_success and shallow_contract_passed)
    # AI-ANCHOR: phase2-report-strict-delivery-gating: keep strict-delivery
    # semantics equivalent to full-test success for non-applicable conditions
    # (for example naive_prompt) while enforcing shallow gate when applicable.
    return bool(full_test_success)


def _aggregate_boolean_rate(
    rows: Sequence[Mapping[str, Any]], key: str
) -> dict[str, Any]:
    return aggregate_boolean_rate(rows, key)


def _format_rate(mapping: Mapping[str, Any]) -> str:
    return format_rate_with_interval(mapping)


def _format_rate_plain(mapping: Mapping[str, Any]) -> str:
    known = int(mapping.get("known", 0) or 0)
    true_count = int(mapping.get("true", 0) or 0)
    if known <= 0:
        return "n/a"
    rate_pct = float(mapping.get("rate_pct", 0.0) or 0.0)
    return f"{true_count}/{known} ({rate_pct:.1f}%)"


def _format_counter(counter: Mapping[str, Any], *, limit: int = 3) -> str:
    items = [
        (str(key), int(value))
        for key, value in counter.items()
        if str(key).strip() and int(value) > 0
    ]
    if not items:
        return "none"
    ordered = sorted(items, key=lambda item: (-item[1], item[0]))
    return ", ".join(f"{key}:{value}" for key, value in ordered[:limit])


def _condition_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    category_counter = Counter(
        value
        for item in rows
        if (value := _text_value(item.get("failure_category"))) is not None
    )
    # AI-ANCHOR: phase2-blocker-diagnostic-separation: condition-level
    # dominant failure codes must come from blocker-only fields so advisory
    # diagnostics never inflate blocker/failure aggregates.
    code_counter = Counter(
        value
        for item in rows
        if (value := _text_value(item.get("dominant_blocker_code"))) is not None
    )
    stage_counter = Counter(
        value
        for item in rows
        if (value := _text_value(item.get("dominant_stage"))) is not None
    )
    blocker_counter = Counter(
        value
        for item in rows
        if (value := _text_value(item.get("dominant_blocker_code"))) is not None
    )
    diagnostic_counter = Counter(
        value
        for item in rows
        if (value := _text_value(item.get("dominant_diagnostic_code"))) is not None
        and value not in SUCCESS_REVIEW_CODES
    )
    success_review_count = sum(
        1
        for item in rows
        if (_text_value(item.get("dominant_diagnostic_code")) or "")
        in SUCCESS_REVIEW_CODES
    )
    semantic_status_counter = Counter(
        value
        for item in rows
        if (value := _text_value(item.get("semantic_alignment_status"))) is not None
    )
    return {
        "run_count": len(rows),
        "status_completed_rate_pct": _pct(
            sum(1 for item in rows if str(item.get("status")) == "completed"),
            len(rows),
        ),
        "executable_code_rate": _aggregate_boolean_rate(
            rows, "executable_code_generated"
        ),
        "transport_completed_rate": _aggregate_boolean_rate(
            rows, "transport_completed"
        ),
        "artifact_complete_rate": _aggregate_boolean_rate(rows, "artifact_complete"),
        "core_runnable_rate": _aggregate_boolean_rate(rows, "core_runnable"),
        "generated_tests_passed_rate": _aggregate_boolean_rate(
            rows, "generated_tests_passed"
        ),
        "full_test_success_rate": _aggregate_boolean_rate(rows, "full_test_success"),
        "strict_contract_success_rate": _aggregate_boolean_rate(
            rows, "strict_contract_success"
        ),
        "strict_delivery_success_rate": _aggregate_boolean_rate(
            rows, "strict_delivery_success"
        ),
        "advisory_warning_rate": _aggregate_boolean_rate(
            rows, "advisory_warning_present"
        ),
        "pipeline_runnable_rate": _aggregate_boolean_rate(rows, "pipeline_runnable"),
        "tests_generated_rate": _aggregate_boolean_rate(rows, "tests_generated"),
        "tests_executed_rate": _aggregate_boolean_rate(rows, "tests_executed"),
        "tests_passed_rate": _aggregate_boolean_rate(rows, "tests_passed"),
        "spec_constraints_rate": _aggregate_boolean_rate(
            rows, "spec_constraints_satisfied"
        ),
        "diagnostic_quality": {
            "canonical_code_rate": _aggregate_boolean_rate(
                rows, "has_canonical_failure_code"
            ),
            "stage_rate": _aggregate_boolean_rate(rows, "has_stage_attribution"),
            "category_rate": _aggregate_boolean_rate(rows, "has_category_attribution"),
            "evidence_rate": _aggregate_boolean_rate(rows, "has_evidence_refs"),
            "remediation_rate": _aggregate_boolean_rate(rows, "has_remediation_hint"),
            "bundle_complete_rate": _aggregate_boolean_rate(
                rows, "persistent_bundle_complete"
            ),
        },
        "failure_categories": dict(category_counter),
        "dominant_failure_codes": dict(code_counter),
        "dominant_stages": dict(stage_counter),
        "dominant_blocker_codes": dict(blocker_counter),
        "dominant_diagnostic_codes": dict(diagnostic_counter),
        "success_review_markers": success_review_count,
        "semantic_alignment_statuses": dict(semantic_status_counter),
    }


def _aggregate_budget_by_condition(
    *,
    budget_rows: Sequence[Mapping[str, Any]],
    condition_summaries: Mapping[str, Any],
) -> list[dict[str, Any]]:
    aggregated: dict[str, dict[str, Any]] = {}
    for row in budget_rows:
        mode = str(row.get("mode", "")).strip()
        if not mode:
            continue
        target = aggregated.setdefault(
            mode,
            {
                "mode": mode,
                "run_count": 0,
                "telemetry_coverage_runs": 0,
                "total_duration_ms": 0.0,
                "total_llm_call_count": 0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_tokens": 0,
            },
        )
        target["run_count"] += _csv_int(row, "run_count")
        target["telemetry_coverage_runs"] += _csv_int(row, "telemetry_coverage_runs")
        target["total_duration_ms"] += _csv_float(row, "total_duration_ms")
        target["total_llm_call_count"] += _csv_int(row, "total_llm_call_count")
        target["total_prompt_tokens"] += _csv_int(row, "total_prompt_tokens")
        target["total_completion_tokens"] += _csv_int(row, "total_completion_tokens")
        target["total_tokens"] += _csv_int(row, "total_tokens")

    rendered: list[dict[str, Any]] = []
    for mode, payload in sorted(aggregated.items()):
        condition_summary = _as_mapping(condition_summaries.get(mode))
        completed_runs = int(
            _as_mapping(condition_summary.get("transport_completed_rate")).get(
                "true", 0
            )
            or 0
        )
        core_runnable_runs = int(
            _as_mapping(condition_summary.get("core_runnable_rate")).get("true", 0) or 0
        )
        total_tokens = int(payload["total_tokens"])
        total_duration_ms = float(payload["total_duration_ms"])
        rendered.append(
            {
                **payload,
                "tokens_per_completed_run": (
                    round(total_tokens / completed_runs, 3)
                    if completed_runs > 0
                    else "n/a"
                ),
                "tokens_per_core_runnable_run": (
                    round(total_tokens / core_runnable_runs, 3)
                    if core_runnable_runs > 0
                    else "n/a"
                ),
                "time_per_core_runnable_run_ms": (
                    round(total_duration_ms / core_runnable_runs, 3)
                    if core_runnable_runs > 0
                    else "n/a"
                ),
            }
        )
    return rendered


def _aggregate_primary_role_budget(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    aggregated: dict[str, dict[str, Any]] = {}
    for row in rows:
        role = str(row.get("role", "")).strip()
        if not role:
            continue
        target = aggregated.setdefault(
            role,
            {
                "role": role,
                "run_count": 0,
                "total_duration_ms": 0.0,
                "total_llm_call_count": 0,
                "total_tokens": 0,
            },
        )
        target["run_count"] += _csv_int(row, "run_count")
        target["total_duration_ms"] += _csv_float(row, "total_duration_ms")
        target["total_llm_call_count"] += _csv_int(row, "total_llm_call_count")
        target["total_tokens"] += _csv_int(row, "total_tokens")
    return [aggregated[key] for key in sorted(aggregated)]


def _wave_aggregate_summary(
    *,
    rows: Sequence[Mapping[str, Any]],
    repeat_stability: Sequence[Mapping[str, Any]],
    condition_summaries: Mapping[str, Any],
) -> dict[str, Any]:
    runs_roots = sorted(
        {
            str(item.get("runs_root", "")).strip()
            for item in rows
            if str(item.get("runs_root", "")).strip()
        }
    )
    if len(runs_roots) <= 1:
        return {"wave_count": len(runs_roots), "waves": []}

    by_wave_condition: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_wave_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        wave = str(row.get("runs_root", "")).strip()
        condition = str(row.get("condition", "")).strip()
        if not wave or not condition:
            continue
        by_wave_condition[(wave, condition)].append(dict(row))
        by_wave_rows[wave].append(dict(row))

    wave_rows: list[dict[str, Any]] = []
    condition_wave_rates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for wave in runs_roots:
        wave_condition_rates: dict[str, dict[str, Any]] = {}
        for (wave_key, condition), group_rows in sorted(by_wave_condition.items()):
            if wave_key != wave:
                continue
            rate = _aggregate_boolean_rate(group_rows, "full_test_success")
            wave_condition_rates[condition] = rate
            condition_wave_rates[condition].append(
                {"runs_root": wave, "rate_pct": float(rate.get("rate_pct", 0.0) or 0.0)}
            )
        start, end = _run_window(by_wave_rows.get(wave, []))
        wave_rows.append(
            {
                "runs_root": wave,
                "run_count": len(by_wave_rows.get(wave, [])),
                "run_window": {"start": start, "end": end},
                "full_test_success_by_condition": wave_condition_rates,
            }
        )

    condition_spread: list[dict[str, Any]] = []
    for condition, entries in sorted(condition_wave_rates.items()):
        rates = [float(item.get("rate_pct", 0.0) or 0.0) for item in entries]
        condition_spread.append(
            {
                "condition": condition,
                "wave_count": len(entries),
                "min_rate_pct": min(rates) if rates else 0.0,
                "max_rate_pct": max(rates) if rates else 0.0,
                "spread_pp": (max(rates) - min(rates)) if rates else 0.0,
                "wave_rates": entries,
                "aggregate_full_test_success_rate": _as_mapping(
                    _as_mapping(condition_summaries.get(condition)).get(
                        "full_test_success_rate"
                    )
                ),
            }
        )

    by_condition_task_wave: dict[tuple[str, str, str], list[dict[str, Any]]] = (
        defaultdict(list)
    )
    for row in rows:
        condition = str(row.get("condition", "")).strip()
        task_id = str(row.get("task_id", "")).strip()
        wave = str(row.get("runs_root", "")).strip()
        if not condition or not task_id or not wave:
            continue
        by_condition_task_wave[(condition, task_id, wave)].append(dict(row))

    by_condition_task: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (condition, task_id, wave), group_rows in sorted(
        by_condition_task_wave.items()
    ):
        rate = _aggregate_boolean_rate(group_rows, "full_test_success")
        by_condition_task[(condition, task_id)].append(
            {
                "runs_root": wave,
                "rate_pct": float(rate.get("rate_pct", 0.0) or 0.0),
                "true": int(rate.get("true", 0) or 0),
                "known": int(rate.get("known", 0) or 0),
            }
        )

    per_task_wave_consistency: list[dict[str, Any]] = []
    condition_task_stability_counter: dict[str, dict[str, int]] = defaultdict(
        lambda: {"stable_tasks": 0, "mixed_tasks": 0}
    )
    for (condition, task_id), entries in sorted(by_condition_task.items()):
        rates = [float(item.get("rate_pct", 0.0) or 0.0) for item in entries]
        spread = (max(rates) - min(rates)) if rates else 0.0
        stable = spread == 0.0
        bucket = condition_task_stability_counter[condition]
        if stable:
            bucket["stable_tasks"] += 1
        else:
            bucket["mixed_tasks"] += 1
        per_task_wave_consistency.append(
            {
                "condition": condition,
                "task_id": task_id,
                "wave_count": len(entries),
                "stable_across_waves": stable,
                "spread_pp": spread,
                "wave_rates": entries,
            }
        )

    repeat_stability_overview: list[dict[str, Any]] = []
    by_condition_repeat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in repeat_stability:
        by_condition_repeat[str(row.get("condition", "unknown"))].append(dict(row))
    for condition, entries in sorted(by_condition_repeat.items()):
        mixed_full = sum(
            1 for item in entries if bool(item.get("full_test_success_variance"))
        )
        mixed_core = sum(
            1 for item in entries if bool(item.get("core_runnable_variance"))
        )
        repeat_stability_overview.append(
            {
                "condition": condition,
                "repeat_groups": len(entries),
                "stable_full_test_groups": len(entries) - mixed_full,
                "mixed_full_test_groups": mixed_full,
                "stable_core_groups": len(entries) - mixed_core,
                "mixed_core_groups": mixed_core,
            }
        )

    paired_rows: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = defaultdict(
        dict
    )
    for row in rows:
        wave = str(row.get("runs_root", "")).strip()
        task_id = str(row.get("task_id", "")).strip()
        repeat_index = int(row.get("repeat_index", 0) or 0)
        condition = str(row.get("condition", "")).strip()
        if not wave or not task_id or not condition:
            continue
        paired_rows[(wave, task_id, repeat_index)][condition] = dict(row)

    paired_comparisons: list[dict[str, Any]] = []
    baseline_conditions = sorted(
        {
            str(item.get("condition", "")).strip()
            for item in rows
            if str(item.get("condition", "")).strip()
            and str(item.get("condition", "")).strip() != "spec2vision"
        }
    )
    for baseline in baseline_conditions:
        wins = 0
        losses = 0
        ties = 0
        comparable = 0
        for pair_payload in paired_rows.values():
            primary = pair_payload.get("spec2vision")
            comparator = pair_payload.get(baseline)
            if primary is None or comparator is None:
                continue
            primary_success = primary.get("full_test_success")
            comparator_success = comparator.get("full_test_success")
            if not isinstance(primary_success, bool) or not isinstance(
                comparator_success, bool
            ):
                continue
            comparable += 1
            if primary_success and not comparator_success:
                wins += 1
            elif comparator_success and not primary_success:
                losses += 1
            else:
                ties += 1
        if comparable <= 0:
            continue
        paired_comparisons.append(
            {
                "primary_condition": "spec2vision",
                "comparator_condition": baseline,
                "comparable_pairs": comparable,
                "wins": wins,
                "losses": losses,
                "ties": ties,
            }
        )

    return {
        "wave_count": len(runs_roots),
        "waves": wave_rows,
        "condition_success_spread": condition_spread,
        "per_task_wave_consistency": per_task_wave_consistency,
        "condition_task_stability": [
            {
                "condition": condition,
                **counts,
            }
            for condition, counts in sorted(condition_task_stability_counter.items())
        ],
        "repeat_stability_overview": repeat_stability_overview,
        "paired_comparisons": paired_comparisons,
    }


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(str(item) for item in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return lines


def _to_json_serializable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _to_json_serializable(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_to_json_serializable(item) for item in value]
    return value


def _csv_int(row: Mapping[str, Any], key: str) -> int:
    value = row.get(key)
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def _csv_float(row: Mapping[str, Any], key: str) -> float:
    value = row.get(key)
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def _analysis_output_paths(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    fallback_output_dir: Path,
    runs_root: Path | None = None,
) -> dict[str, Path]:
    analysis = _as_mapping(config.get("analysis"))
    summary_output_raw = str(
        analysis.get(
            "summary_table_output",
            fallback_output_dir / "summary_tables.csv",
        )
    )
    summary_output = _resolve_config_relative_path(
        config_path=config_path,
        raw_path=summary_output_raw,
    )
    if (
        runs_root is not None
        and runs_root.name.startswith("command-")
        and summary_output.name == "summary_tables.csv"
    ):
        summary_output = summary_output.parent / runs_root.name / summary_output.name
    output_dir = summary_output.parent
    return {
        "summary_tables": summary_output,
        "success_rates": output_dir / "success_rates.csv",
        "failure_frequencies": output_dir / "failure_frequencies.csv",
        "failure_by_stage": output_dir / "failure_by_stage.csv",
        "failure_by_role": output_dir / "failure_by_role.csv",
        "time_token": output_dir / "time_token.csv",
        "dominant_failures": output_dir / "dominant_failures.csv",
        "normalized_outcomes": output_dir / "normalized_outcomes.csv",
        "budget_by_condition": output_dir / "budget_by_condition.csv",
        "headline_rates_by_condition": output_dir / "headline_rates_by_condition.csv",
        "primary_role_budget": output_dir / "primary_role_budget.csv",
        "coding_best_attempts": output_dir / "coding_best_attempts.csv",
        "diagnostic_quality": output_dir / "diagnostic_quality.csv",
        "stress_signals": output_dir / "stress_signals.csv",
        "stress_signals_by_condition": output_dir / "stress_signals_by_condition.csv",
        "critic_paired_stats": output_dir / "critic_paired_stats.csv",
        "critic_value_cases": output_dir / "critic_value_cases.csv",
        "critic_case_studies": output_dir / "critic_case_studies.csv",
    }


def _refresh_analysis_outputs(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    artifact_root: Path,
    runs_root: Path,
    output_json: Path,
) -> tuple[dict[str, Any], dict[str, Path]]:
    paths = _analysis_output_paths(
        config=config,
        config_path=config_path,
        fallback_output_dir=output_json.parent,
        runs_root=runs_root,
    )
    analysis = _as_mapping(config.get("analysis"))
    catalog_raw = str(
        _as_mapping(config.get("tasks")).get("source_catalog", "")
    ).strip()
    annotations_raw = str(
        analysis.get("failure_annotations", "research/annotations/run_failures.jsonl")
    ).strip()
    extract_module = _load_extract_metrics_module()
    summary = extract_module.extract_metrics(
        artifact_root=artifact_root,
        output_path=paths["summary_tables"],
        task_id_filter=None,
        catalog_path=(
            _resolve_config_relative_path(config_path=config_path, raw_path=catalog_raw)
            if catalog_raw
            else None
        ),
        annotations_path=_resolve_config_relative_path(
            config_path=config_path,
            raw_path=annotations_raw,
        ),
        runs_root=runs_root,
    )
    return dict(summary), paths


def _load_analysis_outputs(
    paths: Mapping[str, Path],
) -> dict[str, list[dict[str, str]]]:
    return {
        key: _read_csv_rows(path)
        for key, path in paths.items()
        if key != "summary_tables"
    }


def _load_referenced_runs(summary_path: Path) -> list[dict[str, str]]:
    if not summary_path.exists():
        return []
    payload = _safe_read_json(summary_path)
    refs: list[dict[str, str]] = []
    for section in ("primary_runs", "baseline_runs"):
        for item in _as_list(payload.get(section)):
            mapping = _as_mapping(item)
            run_id = str(mapping.get("run_id", "")).strip()
            if not run_id:
                continue
            refs.append(
                {
                    "section": section,
                    "run_id": run_id,
                    "task_id": str(mapping.get("task_id", "")).strip() or "unknown",
                }
            )
    return refs


def _normalized_semantics_definitions() -> list[dict[str, str]]:
    return [
        {
            "field": "transport_completed",
            "primary": "bundle-local runtime status == completed (with snapshot fallback for legacy runs)",
            "single_agent_source_spec": "bundle-local runtime status == completed (with snapshot fallback for legacy runs)",
            "single_agent_fullspec": "bundle-local runtime status == completed (with snapshot fallback for legacy runs)",
            "coding_agent_spec_aware": "bundle-local runtime status == completed (with snapshot fallback for legacy runs)",
            "coding_agent": "bundle-local runtime status == completed (with snapshot fallback for legacy runs)",
            "naive_prompt": "bundle-local runtime status == completed (with snapshot fallback for legacy runs)",
        },
        {
            "field": "artifact_complete",
            "primary": "run_outcome.artifact_complete",
            "single_agent_source_spec": "run_outcome.artifact_complete",
            "single_agent_fullspec": "run_outcome.artifact_complete",
            "coding_agent_spec_aware": "run_outcome.artifact_complete",
            "coding_agent": "run_outcome.artifact_complete",
            "naive_prompt": "run_outcome.artifact_complete (false in baseline success payload)",
        },
        {
            "field": "core_runnable",
            "primary": "run_outcome.pipeline_runnable (generator_importable AND core_checks_passed)",
            "single_agent_source_spec": "run_outcome.core_checks_passed",
            "single_agent_fullspec": "run_outcome.core_checks_passed",
            "coding_agent_spec_aware": "run_outcome.core_checks_passed",
            "coding_agent": "run_outcome.core_checks_passed",
            "naive_prompt": "not instrumented in this baseline; report leaves reviewer-facing field undefined",
        },
        {
            "field": "generated_tests_passed",
            "primary": "run_outcome.generated_tests_passed",
            "single_agent_source_spec": "run_outcome.generated_tests_passed",
            "single_agent_fullspec": "run_outcome.generated_tests_passed",
            "coding_agent_spec_aware": "run_outcome.generated_tests_passed",
            "coding_agent": "run_outcome.generated_tests_passed",
            "naive_prompt": "not instrumented in this baseline; report leaves reviewer-facing field undefined",
        },
        {
            "field": "full_test_success",
            "primary": "derived: pipeline_runnable AND generated_tests_passed",
            "single_agent_source_spec": "run_outcome.tests_passed",
            "single_agent_fullspec": "run_outcome.tests_passed",
            "coding_agent_spec_aware": "run_outcome.tests_passed",
            "coding_agent": "run_outcome.tests_passed",
            "naive_prompt": "not instrumented in this baseline; report leaves reviewer-facing field undefined",
        },
        {
            "field": "strict_delivery_success",
            "primary": "derived: full_test_success AND shallow_contract_passed (when shallow gate is applicable)",
            "single_agent_source_spec": "derived: full_test_success AND shallow_contract_passed (when shallow gate is applicable)",
            "single_agent_fullspec": "derived: full_test_success AND shallow_contract_passed (when shallow gate is applicable)",
            "coding_agent_spec_aware": "derived: full_test_success AND shallow_contract_passed (when shallow gate is applicable)",
            "coding_agent": "derived: full_test_success AND shallow_contract_passed (when shallow gate is applicable)",
            "naive_prompt": "derived: equals full_test_success for non-applicable shallow gate conditions",
        },
        {
            "field": "advisory_warning_present",
            "primary": "completed run with warning/error findings but no terminal blocker",
            "single_agent_source_spec": "completed run with warning/error findings but no terminal blocker",
            "single_agent_fullspec": "completed run with warning/error findings but no terminal blocker",
            "coding_agent_spec_aware": "completed run with warning/error findings but no terminal blocker",
            "coding_agent": "completed run with warning/error findings but no terminal blocker",
            "naive_prompt": "completed run with warning/error findings but no terminal blocker",
        },
        {
            "field": "dominant_blocker_code",
            "primary": "failed runs only; terminal blocker when present",
            "single_agent_source_spec": "terminal_failure_code from baseline trace/run summary when present",
            "single_agent_fullspec": "terminal_failure_code from baseline trace/run summary when present",
            "coding_agent_spec_aware": "terminal_failure_code from baseline trace/run summary when present",
            "coding_agent": "terminal_failure_code from baseline trace/run summary when present",
            "naive_prompt": "failed runs only; transport failure code when present",
        },
        {
            "field": "dominant_diagnostic_code",
            "primary": "failure_summary dominant signal; may be advisory",
            "single_agent_source_spec": "failure_summary/run_outcome dominant signal",
            "single_agent_fullspec": "failure_summary/run_outcome dominant signal",
            "coding_agent_spec_aware": "failure_summary/run_outcome dominant signal",
            "coding_agent": "failure_summary/run_outcome dominant signal",
            "naive_prompt": "failure_summary dominant signal",
        },
    ]


def _fairness_summary() -> dict[str, list[str] | str]:
    return {
        "shared": [
            "All conditions persist root-level run bundles with run-store-backed artifact metadata and deterministic failure_summary/run_outcome artifacts.",
            "Primary, prompt-only floor, the three executable single-agent baselines, and the full-context internal single-agent control use the same LLM client family/path: spec2vision_agent_runtime.LLMClient.",
            "The lightweight-task, contract-spec, and source-spec executable baselines together with the full-context internal single-agent control share bounded generation/repair attempts and deterministic import/dry-run/pytest harnessing.",
            "The experiment driver groups runs, freezes repeat metadata, and routes all conditions through the same artifact/report infrastructure.",
        ],
        "not_shared": [
            "The lightweight-task single-agent baseline does not receive the same full CV-Spec contract, role prompts, or per-role context manifests as the primary system.",
            "The contract-spec single-agent baseline receives a derived visible contract plus bounded normalized CV-Spec content, but it still does not receive layered context, history context, role handoffs, or architect artifacts.",
            "The source-spec single-agent baseline receives the catalog-resolved source specification directly, but it does not receive layered context, history context, architect handoffs, critic artifacts, or full-context config alignment.",
            "The full-context internal single-agent control reuses normalized-spec and layered-context machinery, but it remains one agent and does not use multi-role handoffs or RuntimeCoordinator execution.",
            "The prompt-only floor is a transport-completion control and does not expose matched runnable/test semantics.",
            "Semantic alignment remains a lightweight task-intent proxy and must not be interpreted as proof of runnable correctness or task correctness.",
        ],
        "limitations": [
            "The full-context internal single-agent control improves fairness, but it still omits the primary method's multi-role decomposition, inter-role artifacts, and verification-stage execution semantics.",
            "Primary-family runs now emit matched semantic proxy artifacts when present, but older historical bundles may still show unavailable coverage.",
            "Critic-vs-no-critic remains a secondary diagnosability-focused analysis and is not treated as the main delivery ablation unless paired no-critic bundles are explicitly present.",
            "Shared infrastructure reduces strawman risk, but the comparison remains descriptive rather than causal.",
        ],
        "lightweight_task_baseline_note": "The lightweight-task single-agent baseline is non-trivial: it uses the shared LLM path, bounded repair, deterministic import/dry-run/pytest checks, persisted attempt traces, and the shared failure-summary pipeline.",
        "contract_spec_baseline_note": "The contract-spec single-agent baseline reuses the same bounded single-agent runner as the lightweight-task baseline, but it additionally sees the normalized CV-Spec contract and explicit evaluator/test expectations that downstream deterministic checks enforce.",
        "source_spec_baseline_note": "The source-spec single-agent baseline reuses the same bounded single-agent runner as the other executable baselines, but it exposes the complete catalog-resolved source specification directly while remaining isolated from layered context, history, architect artifacts, critic artifacts, and full-context alignment logic.",
        "full_context_control_note": "The full-context internal single-agent control is the fairest internal comparator: it uses the same paper-task spec loading, normalized CV-Spec shape, and layered context style as the primary path while staying non-multi-role.",
        "prompt_only_floor_note": "The prompt-only floor shares transport and bundle reporting but intentionally omits executable project generation and runnable/tested delivery instrumentation.",
    }


def _primary_condition_labels(config: Mapping[str, Any]) -> set[str]:
    execution = _as_mapping(config.get("execution"))
    primary_mode = _as_mapping(execution.get("primary_mode"))
    default_label = (
        str(primary_mode.get("condition_label", "")).strip() or "spec2vision"
    )
    configured = _as_list(execution.get("primary_conditions"))
    if not configured:
        return {default_label}
    labels: set[str] = set()
    for item in configured:
        mapping = _as_mapping(item)
        label = str(mapping.get("condition_label", "")).strip() or default_label
        labels.add(label)
    return labels or {default_label}


def _ablation_summary(
    condition_summaries: Mapping[str, Any],
) -> dict[str, Any]:
    base_condition_label = "spec2vision"
    primary = _as_mapping(condition_summaries.get(base_condition_label))
    variant_profiles: dict[str, dict[str, Any]] = {
        "spec2vision_no_structural_repair": {
            "question": (
                "How much does deterministic generator structural repair contribute "
                "to delivery robustness and strict success?"
            ),
            "removed": [
                "generator structural repair passes",
            ],
        },
        "spec2vision_no_history_context": {
            "question": (
                "How much do historical run/failure-pattern context layers improve "
                "delivery and spec-compliance robustness?"
            ),
            "removed": [
                "history context layer in role prompts",
                "known_failure_patterns context layer in role prompts",
            ],
        },
        "spec2vision_no_compatibility_scaffold": {
            "question": (
                "How much does deterministic compatibility scaffolding contribute "
                "to runnable and testable outputs?"
            ),
            "removed": [
                "generator compatibility scaffold synthesis",
            ],
        },
        "spec2vision_no_generator_static_preflight": {
            "question": (
                "How much does generator static preflight contribute to delivery "
                "robustness before downstream testing?"
            ),
            "removed": [
                "generator static preflight gate",
                "generator preflight-driven fatal finding detection before bounded repair",
            ],
        },
        "spec2vision_no_architect_contract_guidance": {
            "question": (
                "How much does architect-to-generator contract guidance contribute "
                "to runnable and testable outputs?"
            ),
            "removed": [
                "architect contract/module-map/interface guidance in generator prompts",
                "architect-derived generator alias/path normalization",
            ],
        },
        "spec2vision_no_critic": {
            "question": (
                "Does removing the critic stage mainly reduce diagnosability, "
                "and does it also affect delivery outcomes?"
            ),
            "removed": [
                "critic role execution",
                "critic remediation-plan artifacts and remediation hints",
            ],
        },
    }
    shared = [
        "same normalized CV-Spec input path",
        "same coordinator/runtime and run-store plumbing",
        "same failure_summary/run_outcome/report derivation",
    ]
    metric_keys = (
        "transport_completed_rate",
        "core_runnable_rate",
        "full_test_success_rate",
        "strict_delivery_success_rate",
    )
    present_variant_labels = {
        label
        for label in condition_summaries
        if isinstance(label, str)
        and label.startswith("spec2vision_no_")
        and label != base_condition_label
    }
    # AI-ANCHOR: phase2-report-ablation-ordering: keep primary-family ablation
    # rows in a stable reviewer-facing sequence that matches intended component
    # emphasis, while preserving deterministic fallback ordering for unknown
    # future ablation labels.
    preferred_variant_order = [
        "spec2vision_no_compatibility_scaffold",
        "spec2vision_no_generator_static_preflight",
        "spec2vision_no_architect_contract_guidance",
        "spec2vision_no_structural_repair",
        "spec2vision_no_history_context",
        "spec2vision_no_critic",
    ]
    variant_labels = [
        *[
            label
            for label in preferred_variant_order
            if label in present_variant_labels
        ],
        *sorted(
            label
            for label in present_variant_labels
            if label not in set(preferred_variant_order)
        ),
    ]
    comparator_rows: list[dict[str, Any]] = []
    for condition_label in variant_labels:
        ablation = _as_mapping(condition_summaries.get(condition_label))
        profile = _as_mapping(variant_profiles.get(condition_label))
        question = str(
            profile.get(
                "question",
                "How does this primary-variant ablation differ from spec2vision "
                "on delivery and diagnosability outcomes?",
            )
        )
        removed = [str(item) for item in _as_list(profile.get("removed")) if str(item)]
        if not removed:
            removed = ["condition-specific component toggles (see config manifest)"]
        comparison_rows = [
            {
                "metric": metric,
                "base_value": _format_rate(_as_mapping(primary.get(metric))),
                "variant_value": _format_rate(_as_mapping(ablation.get(metric))),
                base_condition_label: _format_rate(_as_mapping(primary.get(metric))),
                condition_label: _format_rate(_as_mapping(ablation.get(metric))),
            }
            for metric in metric_keys
        ]
        comparison_rows.append(
            {
                "metric": "diagnostic_quality.remediation_rate",
                "base_value": _format_rate(
                    _as_mapping(
                        _as_mapping(primary.get("diagnostic_quality")).get(
                            "remediation_rate"
                        )
                    )
                ),
                "variant_value": _format_rate(
                    _as_mapping(
                        _as_mapping(ablation.get("diagnostic_quality")).get(
                            "remediation_rate"
                        )
                    )
                ),
                base_condition_label: _format_rate(
                    _as_mapping(
                        _as_mapping(primary.get("diagnostic_quality")).get(
                            "remediation_rate"
                        )
                    )
                ),
                condition_label: _format_rate(
                    _as_mapping(
                        _as_mapping(ablation.get("diagnostic_quality")).get(
                            "remediation_rate"
                        )
                    )
                ),
            }
        )
        comparator_rows.append(
            {
                "condition_label": condition_label,
                "present": bool(ablation),
                "question": question,
                "removed": removed,
                "shared": list(shared),
                "comparison_rows": comparison_rows,
            }
        )

    present_comparator = next(
        (item for item in comparator_rows if bool(item.get("present"))),
        None,
    )
    fallback = {
        "condition_label": "",
        "question": "No primary ablation variants were detected in analyzed bundles.",
        "removed": [],
        "comparison_rows": [],
    }
    selected = _as_mapping(present_comparator or fallback)
    return {
        "base_condition_label": base_condition_label,
        "present": bool(present_comparator),
        "condition_label": str(selected.get("condition_label", "")),
        "question": str(selected.get("question", "")),
        "removed": [
            str(item) for item in _as_list(selected.get("removed")) if str(item)
        ],
        "shared": [str(item) for item in _as_list(selected.get("shared")) if str(item)],
        "comparison_rows": _as_list(selected.get("comparison_rows")),
        "comparators": comparator_rows,
        "caveat": (
            "Ablation comparisons are descriptive component-removal diagnostics and "
            "must not be interpreted as causal proof."
        ),
    }


def _render_markdown(
    *,
    summary: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# Phase 2 Paper Experiment Report")
    lines.append("")
    lines.append(f"- Generated at: `{summary.get('generated_at')}`")
    lines.append(f"- Artifact root: `{summary.get('artifact_root')}`")
    lines.append(f"- Runs root: `{summary.get('runs_root')}`")
    runs_roots = _as_list(summary.get("runs_roots"))
    if len(runs_roots) > 1:
        lines.append(f"- Runs roots aggregated: `{len(runs_roots)}`")
    lines.append(f"- Config path: `{summary.get('config_path')}`")
    lines.append(f"- Run count analyzed: `{summary.get('run_count', 0)}`")
    scope = _as_mapping(summary.get("experiment_scope"))
    lines.append(
        "- Analyzed task count: "
        f"`{scope.get('analyzed_task_count', summary.get('analyzed_task_count', 0))}`"
    )
    lines.append(
        "- Analyzed condition-task cells: "
        f"`{scope.get('analyzed_condition_task_cells', summary.get('analyzed_condition_task_cells', 0))}`"
    )
    expected_task_ids = [
        str(item).strip()
        for item in _as_list(scope.get("expected_task_ids"))
        if str(item).strip()
    ]
    analyzed_task_ids = [
        str(item).strip()
        for item in _as_list(scope.get("analyzed_task_ids"))
        if str(item).strip()
    ]
    if expected_task_ids:
        # AI-ANCHOR: phase2-report-task-coverage: surface expected-vs-analyzed
        # task coverage directly in the markdown summary so partial reruns do
        # not quietly read like full-benchmark reports.
        missing_task_ids = [
            task_id for task_id in expected_task_ids if task_id not in analyzed_task_ids
        ]
        lines.append(f"- Expected task count from config: `{len(expected_task_ids)}`")
        lines.append(
            "- Missing analyzed task ids relative to config: "
            + (
                ", ".join(f"`{task_id}`" for task_id in missing_task_ids)
                if missing_task_ids
                else "`none`"
            )
        )
    declared_repeats = _as_mapping(
        scope.get("repeat_config_declared") or scope.get("repeat_config")
    )
    observed_repeats = _as_mapping(scope.get("repeat_config_observed"))
    observed_repeat_min = int(
        observed_repeats.get("observed_repeats_per_cell_min", 0) or 0
    )
    observed_repeat_max = int(
        observed_repeats.get("observed_repeats_per_cell_max", 0) or 0
    )
    if observed_repeat_min > 0:
        if observed_repeat_min == observed_repeat_max:
            repeat_cell_phrase = (
                f"{observed_repeat_min} repeats per task-condition cell"
            )
            repeat_brief = f"{observed_repeat_min}-repeat"
        else:
            repeat_cell_phrase = f"{observed_repeat_min}-{observed_repeat_max} repeats per task-condition cell"
            repeat_brief = f"{observed_repeat_min}-{observed_repeat_max}-repeat"
    else:
        repeat_cell_phrase = "unknown repeat coverage per task-condition cell"
        repeat_brief = "unknown-repeat"
    analyzed_task_count = int(
        scope.get("analyzed_task_count", summary.get("analyzed_task_count", 0)) or 0
    )
    if declared_repeats:
        lines.append(
            f"- Repeat config (declared): `{json.dumps(declared_repeats, sort_keys=True)}`"
        )
    if observed_repeats:
        lines.append(
            "- Repeat config (observed): "
            f"`{json.dumps(observed_repeats, sort_keys=True)}`"
        )
    window = _as_mapping(summary.get("run_window"))
    lines.append(
        f"- Run window (created_at): `{window.get('start')}` to `{window.get('end')}`"
    )
    lines.append("")

    lines.append("## Inventory")
    lines.append("")
    inventory = _as_mapping(summary.get("inventory"))
    lines.append(f"- Total bundles: `{inventory.get('total_bundles', 0)}`")
    lines.append(f"- Primary-family bundles: `{inventory.get('primary_runs', 0)}`")
    lines.append(
        f"- Base primary bundles (`spec2vision`): `{inventory.get('primary_base_runs', 0)}`"
    )
    lines.append(
        f"- Primary ablation bundles: `{inventory.get('primary_variant_runs', 0)}`"
    )
    lines.append(
        f"- Source-spec single-agent baseline bundles: `{inventory.get('source_spec_baseline_runs', 0)}`"
    )
    lines.append(
        f"- Full-context internal single-agent control bundles: `{inventory.get('fullspec_baseline_runs', 0)}`"
    )
    lines.append(
        f"- Contract-spec single-agent baseline bundles: `{inventory.get('coding_spec_aware_baseline_runs', 0)}`"
    )
    lines.append(
        f"- Prompt-only floor bundles: `{inventory.get('naive_baseline_runs', 0)}`"
    )
    lines.append(
        f"- Lightweight-task single-agent baseline bundles: `{inventory.get('coding_baseline_runs', 0)}`"
    )
    lines.append("")

    lines.append("## Reviewer-Facing Outcome Semantics")
    lines.append("")
    lines.append(
        "- Raw `run_outcome.json` fields remain unchanged; the table below adds reviewer-facing derived fields for cross-condition comparison."
    )
    semantics_rows = []
    for item in _as_list(summary.get("normalized_semantics")):
        mapping = _as_mapping(item)
        semantics_rows.append(
            (
                mapping.get("field", "unknown"),
                mapping.get("primary", "n/a"),
                mapping.get("single_agent_source_spec", "n/a"),
                mapping.get("single_agent_fullspec", "n/a"),
                mapping.get("coding_agent_spec_aware", "n/a"),
                mapping.get("coding_agent", "n/a"),
                mapping.get("naive_prompt", "n/a"),
            )
        )
    lines.extend(
        _table(
            (
                "Derived Field",
                "Primary",
                "Source-Spec Baseline",
                "Full-Context Control",
                "Contract-Spec Baseline",
                "Lightweight-Task Baseline",
                "Prompt-Only Floor",
            ),
            semantics_rows,
        )
    )
    lines.append("")

    lines.append("## Condition Outcomes")
    lines.append("")
    condition_rows = []
    condition_payloads = _as_mapping(summary.get("conditions"))
    condition_metadata_payload = _as_mapping(summary.get("condition_metadata"))
    for condition in ordered_conditions(condition_payloads):
        payload = condition_payloads.get(condition)
        mapping = _as_mapping(payload)
        metadata = _as_mapping(condition_metadata_payload.get(condition))
        condition_rows.append(
            (
                condition,
                metadata.get("display_label", condition),
                metadata.get("category", "Condition"),
                mapping.get("run_count", 0),
                _format_rate(_as_mapping(mapping.get("transport_completed_rate"))),
                _format_rate(_as_mapping(mapping.get("artifact_complete_rate"))),
                _format_rate(_as_mapping(mapping.get("core_runnable_rate"))),
                _format_rate(_as_mapping(mapping.get("generated_tests_passed_rate"))),
                _format_rate(_as_mapping(mapping.get("full_test_success_rate"))),
                _format_rate(_as_mapping(mapping.get("strict_delivery_success_rate"))),
                _format_rate(_as_mapping(mapping.get("advisory_warning_rate"))),
            )
        )
    lines.extend(
        _table(
            (
                "Condition",
                "Display Label",
                "Category",
                "Runs",
                "transport_completed",
                "artifact_complete",
                "core_runnable",
                "generated_tests_passed",
                "full_test_success",
                "strict_delivery_success",
                "advisory_warning_present",
            ),
            condition_rows,
        )
    )
    lines.append("")

    lines.append("## Shallow-Contract Gate")
    lines.append("")
    shallow = _as_mapping(summary.get("shallow_contract"))
    lines.append(
        "- Strict contract pass count: "
        f"`{shallow.get('passed_count', 0)}/{shallow.get('applicable_count', 0)}` "
        f"({_pct(int(shallow.get('passed_count', 0) or 0), int(shallow.get('applicable_count', 0) or 0))}%)."
    )
    shallow_rows = []
    condition_mappings = _as_mapping(summary.get("conditions"))
    for item in _as_list(shallow.get("by_condition")):
        row = _as_mapping(item)
        condition = str(row.get("condition", "unknown"))
        condition_summary = _as_mapping(condition_mappings.get(condition))
        shallow_rows.append(
            (
                condition,
                row.get("run_count", 0),
                row.get("applicable_count", 0),
                row.get("passed_count", 0),
                f"{row.get('strict_pass_rate_pct', 0.0)}%",
                _format_rate(
                    _as_mapping(condition_summary.get("strict_delivery_success_rate"))
                ),
            )
        )
    lines.extend(
        _table(
            (
                "Condition",
                "Runs",
                "Applicable",
                "Strict Pass",
                "Strict Pass %",
                "Strict Delivery",
            ),
            shallow_rows or [("none", 0, 0, 0, "0.0%", "n/a")],
        )
    )
    lines.append("")

    lines.append("## Blocker vs Diagnostic Signals")
    lines.append("")
    blocker_rows = []
    for condition, payload in sorted(_as_mapping(summary.get("conditions")).items()):
        mapping = _as_mapping(payload)
        blocker_codes = _as_mapping(mapping.get("dominant_blocker_codes"))
        advisory_codes = _as_mapping(mapping.get("dominant_diagnostic_codes"))
        blocker_count = sum(int(value) for value in blocker_codes.values())
        blocker_rows.append(
            (
                condition,
                f"{blocker_count}/{mapping.get('run_count', 0)} ({_pct(blocker_count, int(mapping.get('run_count', 0) or 0))}%)",
                _format_counter(blocker_codes),
                _format_rate(_as_mapping(mapping.get("advisory_warning_rate"))),
                _format_counter(advisory_codes),
                mapping.get("success_review_markers", 0),
            )
        )
    lines.extend(
        _table(
            (
                "Condition",
                "Blocker Runs",
                "Top Blocker Codes",
                "Advisory-Warning Runs",
                "Top Advisory Diagnostic Codes",
                "CRITIC_SUCCESS_REVIEW Markers",
            ),
            blocker_rows or [("none", "0/0 (0.0%)", "none", "n/a", "none", 0)],
        )
    )
    lines.append("")

    lines.append("## Baseline Fairness")
    lines.append("")
    fairness = _as_mapping(summary.get("fairness_summary"))
    lines.append(
        f"- Lightweight-task baseline note: {fairness.get('lightweight_task_baseline_note', 'n/a')}"
    )
    lines.append(
        f"- Contract-spec baseline note: {fairness.get('contract_spec_baseline_note', 'n/a')}"
    )
    lines.append(
        f"- Source-spec baseline note: {fairness.get('source_spec_baseline_note', 'n/a')}"
    )
    lines.append(
        f"- Full-context internal control note: {fairness.get('full_context_control_note', 'n/a')}"
    )
    lines.append(
        f"- Prompt-only floor note: {fairness.get('prompt_only_floor_note', 'n/a')}"
    )
    lines.append("- Shared infrastructure:")
    for item in _as_list(fairness.get("shared")):
        lines.append(f"  - {item}")
    lines.append("- Not shared:")
    for item in _as_list(fairness.get("not_shared")):
        lines.append(f"  - {item}")
    lines.append("- Remaining limitations:")
    for item in _as_list(fairness.get("limitations")):
        lines.append(f"  - {item}")
    semantic_rows = []
    for condition, payload in sorted(
        _as_mapping(summary.get("semantic_alignment_coverage")).items()
    ):
        mapping = _as_mapping(payload)
        semantic_rows.append(
            (
                condition,
                mapping.get("aligned", 0),
                mapping.get("misaligned", 0),
                mapping.get("unavailable", 0),
            )
        )
    lines.extend(
        _table(
            ("Condition", "aligned", "misaligned", "unavailable"),
            semantic_rows or [("none", 0, 0, 0)],
        )
    )
    lines.append("")

    lines.append("## Compact Ablation")
    lines.append("")
    ablation = _as_mapping(summary.get("ablation_summary"))
    base_condition_label = (
        str(ablation.get("base_condition_label", "")).strip() or "spec2vision"
    )
    comparators = _as_list(ablation.get("comparators"))
    lines.append(f"- Base condition: `{base_condition_label}`")
    if not comparators:
        lines.append("- No primary ablation conditions detected in this report scope.")
    for item in comparators:
        comparator = _as_mapping(item)
        condition_label = (
            str(comparator.get("condition_label", "")).strip() or "unknown_condition"
        )
        lines.append(f"- Condition: `{condition_label}`")
        lines.append(f"- Question: {comparator.get('question', 'n/a')}")
        lines.append("- Removed:")
        for removed_item in _as_list(comparator.get("removed")):
            lines.append(f"  - {removed_item}")
        lines.append("- Shared:")
        for shared_item in _as_list(comparator.get("shared")):
            lines.append(f"  - {shared_item}")
        comparison_rows = [
            (
                _as_mapping(row).get("metric", "unknown"),
                _as_mapping(row).get("base_value", "n/a"),
                _as_mapping(row).get("variant_value", "n/a"),
            )
            for row in _as_list(comparator.get("comparison_rows"))
        ]
        if comparison_rows:
            lines.extend(
                _table(
                    ("Metric", base_condition_label, condition_label),
                    comparison_rows,
                )
            )
    lines.append(f"- Caveat: {ablation.get('caveat', 'n/a')}")
    lines.append("")

    lines.append("## Budget and Latency")
    lines.append("")
    budget_rows = []
    for item in _as_list(
        _as_mapping(summary.get("budget_summary")).get("by_condition")
    ):
        row = _as_mapping(item)
        budget_rows.append(
            (
                row.get("mode", "unknown"),
                row.get("run_count", 0),
                row.get("telemetry_coverage_runs", 0),
                row.get("total_duration_ms", 0.0),
                row.get("total_llm_call_count", 0),
                row.get("total_prompt_tokens", 0),
                row.get("total_completion_tokens", 0),
                row.get("total_tokens", 0),
                row.get("tokens_per_completed_run", "n/a") or "n/a",
                row.get("tokens_per_core_runnable_run", "n/a") or "n/a",
                row.get("time_per_core_runnable_run_ms", "n/a") or "n/a",
            )
        )
    lines.extend(
        _table(
            (
                "Condition",
                "Runs",
                "Telemetry Runs",
                "Total Time ms",
                "LLM Calls",
                "Prompt Tokens",
                "Completion Tokens",
                "Total Tokens",
                "Tokens/Completed",
                "Tokens/Core Runnable",
                "Time/Core Runnable ms",
            ),
            budget_rows or [("none", 0, 0, 0.0, 0, 0, 0, 0, "n/a", "n/a", "n/a")],
        )
    )
    lines.append("")

    role_rows = []
    for item in _as_list(
        _as_mapping(summary.get("budget_summary")).get("primary_role_budget")
    ):
        row = _as_mapping(item)
        role_rows.append(
            (
                row.get("role", "unknown"),
                row.get("run_count", 0),
                row.get("total_duration_ms", 0.0),
                row.get("total_llm_call_count", 0),
                row.get("total_tokens", 0),
            )
        )
    if role_rows:
        lines.append("### Primary Role Budget")
        lines.append("")
        lines.extend(
            _table(
                ("Role", "Trace Rows", "Total Time ms", "LLM Calls", "Total Tokens"),
                role_rows,
            )
        )
        lines.append("")

    lines.append("## Coding Best-Attempt Analysis")
    lines.append("")
    best_attempt = _as_mapping(summary.get("coding_best_attempt"))
    lines.append(
        f"- Coding runs analyzed: `{best_attempt.get('run_count', 0)}`; regressions after a better earlier attempt: `{best_attempt.get('regressed_after_best_attempt_count', 0)}`."
    )
    best_attempt_rows = [
        (
            "best_attempt_importable",
            best_attempt.get("best_attempt_importable_count", 0),
        ),
        (
            "best_attempt_core_runnable",
            best_attempt.get("best_attempt_core_runnable_count", 0),
        ),
        (
            "best_attempt_generated_tests_passed",
            best_attempt.get("best_attempt_generated_tests_passed_count", 0),
        ),
        (
            "best_attempt_full_test_success",
            best_attempt.get("best_attempt_full_test_success_count", 0),
        ),
        (
            "best_attempt_pipeline_runnable",
            best_attempt.get("best_attempt_pipeline_runnable_count", 0),
        ),
    ]
    lines.extend(_table(("Best-Attempt Metric", "Runs"), best_attempt_rows))
    lines.append("")

    lines.append("## Diagnostic Quality")
    lines.append("")
    diagnostic_rows = []
    for condition, payload in sorted(_as_mapping(summary.get("conditions")).items()):
        diagnostic = _as_mapping(_as_mapping(payload).get("diagnostic_quality"))
        diagnostic_rows.append(
            (
                condition,
                _format_rate(_as_mapping(diagnostic.get("canonical_code_rate"))),
                _format_rate(_as_mapping(diagnostic.get("stage_rate"))),
                _format_rate(_as_mapping(diagnostic.get("category_rate"))),
                _format_rate(_as_mapping(diagnostic.get("evidence_rate"))),
                _format_rate(_as_mapping(diagnostic.get("remediation_rate"))),
                _format_rate(_as_mapping(diagnostic.get("bundle_complete_rate"))),
            )
        )
    lines.extend(
        _table(
            (
                "Condition",
                "Canonical Code",
                "Stage",
                "Category",
                "Evidence Refs",
                "Remediation Hint",
                "Bundle Complete",
            ),
            diagnostic_rows or [("none", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a")],
        )
    )
    lines.append("")

    lines.append("## Critic-Sensitive Stress Signals")
    lines.append("")
    lines.append(
        "- `repair_needed` / `mean_retry_count` are legacy retry-derived stress signals."
    )
    lines.append(
        "- Structural-repair fields below come from `run_outcome` telemetry and separate generator structural repair from generic coordinator retries."
    )
    stress_rows = []
    for item in _as_list(
        _as_mapping(summary.get("stress_signals")).get("by_condition")
    ):
        row = _as_mapping(item)
        stress_rows.append(
            (
                row.get("mode", "unknown"),
                row.get("evaluation_profile", "standard"),
                row.get("run_count", 0),
                row.get("first_pass_success_rate_pct", 0.0),
                row.get("repair_needed_rate_pct", 0.0),
                row.get("structural_repair_triggered_rate_pct", 0.0),
                row.get("structural_repair_resolved_rate_pct", 0.0),
                row.get("repair_blocked_by_disabled_setting_rate_pct", 0.0),
                row.get("repair_success_after_first_failure_rate_pct", 0.0),
                row.get("mean_structural_repair_attempt_count", 0.0),
                row.get("mean_generator_retry_count", 0.0),
                row.get("mean_role_retry_count", 0.0),
                row.get("mean_retry_count", 0.0),
                row.get("contract_violation_rate_pct", 0.0),
                row.get("critic_detected_issue_rate_pct", 0.0),
                row.get("remediation_hint_rate_pct", 0.0),
                row.get("runs_root", ""),
            )
        )
    lines.extend(
        _table(
            (
                "Condition",
                "Eval Profile",
                "Runs",
                "First-Pass Success %",
                "Repair Needed %",
                "Structural Repair Triggered %",
                "Structural Repair Resolved/Triggered %",
                "Repair Blocked By Disabled %",
                "Repair Success/Repair Needed %",
                "Mean Structural Repair Attempts",
                "Mean Generator Retries",
                "Mean Role Retries",
                "Mean Retries",
                "Contract Violation %",
                "Critic-Detected Issue %",
                "Remediation Hint %",
                "Runs Root",
            ),
            stress_rows
            or [
                (
                    "none",
                    "standard",
                    0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    "",
                )
            ],
        )
    )
    lines.append("")

    critic_value = _as_mapping(summary.get("critic_value_analysis"))
    paired_stats_rows = []
    for item in _as_list(critic_value.get("paired_stats")):
        row = _as_mapping(item)
        paired_stats_rows.append(
            (
                row.get("metric", "unknown"),
                row.get("metric_type", "unknown"),
                row.get("pair_count", 0),
                row.get("spec2vision_value", "n/a"),
                row.get("spec2vision_no_critic_value", "n/a"),
                row.get("absolute_delta", "n/a"),
                row.get("wins", 0),
                row.get("losses", 0),
                row.get("ties", 0),
                row.get("mcnemar_exact_p", ""),
                row.get("delta_ci_low", "n/a"),
                row.get("delta_ci_high", "n/a"),
                row.get("runs_root", ""),
            )
        )
    case_type_counts = _as_mapping(critic_value.get("case_type_counts"))
    critic_case_rows = []
    for item in _as_list(critic_value.get("cases")):
        row = _as_mapping(item)
        critic_case_rows.append(
            (
                row.get("case_type", "unknown"),
                row.get("confidence", "low"),
                row.get("task_id", "unknown"),
                row.get("spec2vision_run_id", ""),
                row.get("spec2vision_no_critic_run_id", ""),
                row.get("final_outcome_delta", 0),
                row.get("retry_delta", 0),
                row.get("failed_checks_delta", 0),
                row.get("remediation_delta", 0),
                row.get("critic_detected_issue_delta", 0),
                row.get("short_case_summary", ""),
            )
        )
    case_study_rows = []
    for item in _as_list(critic_value.get("case_studies")):
        row = _as_mapping(item)
        case_study_rows.append(
            (
                row.get("task_id", "unknown"),
                row.get("case_type", "unknown"),
                row.get("confidence", "low"),
                row.get("spec2vision_run_id", ""),
                row.get("spec2vision_no_critic_run_id", ""),
                row.get("delivery_delta", 0),
                row.get("summary", ""),
                row.get("evidence_paths", ""),
            )
        )
    has_secondary_critic_analysis = bool(
        paired_stats_rows or critic_case_rows or case_study_rows
    )
    lines.append("## Secondary Critic-vs-No-Critic Analysis (Optional)")
    lines.append("")
    if not has_secondary_critic_analysis:
        lines.append(
            "- No paired `spec2vision` vs `spec2vision_no_critic` runs were detected in the analyzed bundle roots; this secondary analysis is omitted from primary claims."
        )
        lines.append("")
    else:
        lines.append("### Paired Critic vs No-Critic Comparison")
        lines.append("")
        lines.append(
            "- Exploratory paired analysis over matched `(task_id, repeat_index, repeat metadata)` bundles; results are descriptive and not causal proof."
        )
        lines.extend(
            _table(
                (
                    "Metric",
                    "Type",
                    "Pairs",
                    "Spec2Vision",
                    "No-Critic",
                    "Delta",
                    "Wins",
                    "Losses",
                    "Ties",
                    "McNemar p",
                    "Delta CI Low",
                    "Delta CI High",
                    "Runs Root",
                ),
                paired_stats_rows
                or [
                    (
                        "none",
                        "n/a",
                        0,
                        "n/a",
                        "n/a",
                        "n/a",
                        0,
                        0,
                        0,
                        "",
                        "n/a",
                        "n/a",
                        "",
                    )
                ],
            )
        )
        lines.append("")

        lines.append("### Critic Prevented Error Cases")
        lines.append("")
        if case_type_counts:
            lines.extend(
                _table(
                    ("Case Type", "Count"),
                    [(key, case_type_counts[key]) for key in sorted(case_type_counts)],
                )
            )
            lines.append("")
        lines.extend(
            _table(
                (
                    "Case Type",
                    "Confidence",
                    "Task",
                    "Spec2Vision Run",
                    "No-Critic Run",
                    "Final Delta",
                    "Retry Delta",
                    "Failed Checks Delta",
                    "Remediation Delta",
                    "Critic-Issue Delta",
                    "Summary",
                ),
                critic_case_rows[:5]
                or [("none", "n/a", "none", "", "", 0, 0, 0, 0, 0, "none detected")],
            )
        )
        lines.append("")

        lines.append("### Qualitative Critic Case Studies")
        lines.append("")
        lines.extend(
            _table(
                (
                    "Task",
                    "Case Type",
                    "Confidence",
                    "Spec2Vision Run",
                    "No-Critic Run",
                    "Delivery Delta",
                    "Narrative Summary",
                    "Evidence Paths",
                ),
                case_study_rows[:5]
                or [("none", "n/a", "n/a", "", "", 0, "none", "n/a")],
            )
        )
        lines.append("")

    lines.append("## Per-Task Breakdown")
    lines.append("")
    lines.append(
        "- Per-task rows remain descriptive because the benchmark has "
        f"{repeat_cell_phrase}; confidence intervals are shown only in "
        "condition-level headline tables."
    )
    task_rows = []
    for item in _as_list(summary.get("per_task")):
        row = _as_mapping(item)
        task_rows.append(
            (
                row.get("condition", "unknown"),
                row.get("task_id", "unknown"),
                row.get("run_count", 0),
                _format_rate_plain(_as_mapping(row.get("transport_completed_rate"))),
                _format_rate_plain(_as_mapping(row.get("core_runnable_rate"))),
                _format_rate_plain(_as_mapping(row.get("full_test_success_rate"))),
                _format_rate_plain(
                    _as_mapping(row.get("strict_delivery_success_rate"))
                ),
                _format_rate_plain(_as_mapping(row.get("advisory_warning_rate"))),
                row.get("most_common_blocker_code", "none"),
            )
        )
    lines.extend(
        _table(
            (
                "Condition",
                "Task",
                "Runs",
                "transport_completed %",
                "core_runnable %",
                "full_test_success %",
                "strict_delivery_success %",
                "advisory_warning %",
                "Top Blocker",
            ),
            task_rows
            or [("none", "none", 0, "n/a", "n/a", "n/a", "n/a", "n/a", "none")],
        )
    )
    lines.append("")

    lines.append("## Repeat Stability")
    lines.append("")
    repeat_rows = []
    for item in _as_list(summary.get("repeat_stability")):
        row = _as_mapping(item)
        repeat_rows.append(
            (
                row.get("condition", "unknown"),
                row.get("task_id", "unknown"),
                row.get("repeat_group_id", "none"),
                row.get("run_count", 0),
                row.get("core_runnable_variance", False),
                row.get("full_test_success_variance", False),
                ", ".join(str(code) for code in _as_list(row.get("dominant_codes"))[:3])
                or "none",
            )
        )
    lines.extend(
        _table(
            (
                "Condition",
                "Task",
                "Repeat Group",
                "Runs",
                "Core Variance",
                "Full-Test Variance",
                "Top Diagnostic Codes",
            ),
            repeat_rows or [("none", "none", "none", 0, False, False, "none")],
        )
    )
    lines.append("")

    wave_aggregate = _as_mapping(summary.get("wave_aggregate"))
    if int(wave_aggregate.get("wave_count", 0) or 0) > 1:
        lines.append("## Wave Aggregate Summary")
        lines.append("")
        lines.append(
            f"- Aggregate mode: `{summary.get('aggregation_mode', 'single_runs_root')}`"
        )
        lines.append(f"- Wave count: `{wave_aggregate.get('wave_count', 0)}`")
        lines.append("")

        spread_rows = []
        for item in _as_list(wave_aggregate.get("condition_success_spread")):
            row = _as_mapping(item)
            aggregate_rate = _format_rate(
                _as_mapping(row.get("aggregate_full_test_success_rate"))
            )
            spread_rows.append(
                (
                    row.get("condition", "unknown"),
                    row.get("wave_count", 0),
                    round(float(row.get("min_rate_pct", 0.0) or 0.0), 1),
                    round(float(row.get("max_rate_pct", 0.0) or 0.0), 1),
                    round(float(row.get("spread_pp", 0.0) or 0.0), 1),
                    aggregate_rate,
                )
            )
        lines.extend(
            _table(
                (
                    "Condition",
                    "Waves",
                    "Min Full-Test %",
                    "Max Full-Test %",
                    "Spread pp",
                    "Aggregate Full-Test Rate",
                ),
                spread_rows or [("none", 0, 0.0, 0.0, 0.0, "n/a")],
            )
        )
        lines.append("")

        condition_task_rows = []
        for item in _as_list(wave_aggregate.get("condition_task_stability")):
            row = _as_mapping(item)
            condition_task_rows.append(
                (
                    row.get("condition", "unknown"),
                    row.get("stable_tasks", 0),
                    row.get("mixed_tasks", 0),
                )
            )
        lines.extend(
            _table(
                ("Condition", "Stable Tasks", "Mixed Tasks"),
                condition_task_rows or [("none", 0, 0)],
            )
        )
        lines.append("")

        repeat_overview_rows = []
        for item in _as_list(wave_aggregate.get("repeat_stability_overview")):
            row = _as_mapping(item)
            repeat_overview_rows.append(
                (
                    row.get("condition", "unknown"),
                    row.get("repeat_groups", 0),
                    row.get("stable_full_test_groups", 0),
                    row.get("mixed_full_test_groups", 0),
                    row.get("stable_core_groups", 0),
                    row.get("mixed_core_groups", 0),
                )
            )
        lines.extend(
            _table(
                (
                    "Condition",
                    "Repeat Groups",
                    "Stable Full-Test Groups",
                    "Mixed Full-Test Groups",
                    "Stable Core Groups",
                    "Mixed Core Groups",
                ),
                repeat_overview_rows or [("none", 0, 0, 0, 0, 0)],
            )
        )
        lines.append("")

        paired_rows = []
        for item in _as_list(wave_aggregate.get("paired_comparisons")):
            row = _as_mapping(item)
            paired_rows.append(
                (
                    row.get("primary_condition", "spec2vision"),
                    row.get("comparator_condition", "unknown"),
                    row.get("comparable_pairs", 0),
                    row.get("wins", 0),
                    row.get("losses", 0),
                    row.get("ties", 0),
                )
            )
        if paired_rows:
            lines.extend(
                _table(
                    (
                        "Primary",
                        "Comparator",
                        "Comparable Pairs",
                        "Wins",
                        "Losses",
                        "Ties",
                    ),
                    paired_rows,
                )
            )
            lines.append("")

    lines.append("## Artifact Completeness and Contract Deviations")
    lines.append("")
    contract_rows = []
    for item in _as_list(summary.get("run_contract_checks")):
        row = _as_mapping(item)
        contract_rows.append(
            (
                row.get("run_id", "unknown"),
                row.get("condition", "unknown"),
                row.get("task_id", "unknown"),
                len(_as_list(row.get("missing_required_paths"))),
                len(_as_list(row.get("manifest_missing_required_paths"))),
                len(_as_list(row.get("manifest_disk_extras_filtered"))),
                row.get("prompt_manifest_count", 0),
                row.get("role_trace_count", 0),
            )
        )
    lines.extend(
        _table(
            (
                "Run ID",
                "Condition",
                "Task",
                "Missing Required Files",
                "Manifest Missing Required",
                "Disk Extras (Filtered)",
                "Prompt Manifests",
                "Role Traces",
            ),
            contract_rows,
        )
    )
    lines.append("")

    stale = _as_mapping(summary.get("stale_summary_check"))
    stale_rows = _as_list(stale.get("stale_references"))
    lines.append("## Summary Snapshot Consistency")
    lines.append("")
    lines.append(f"- Stale summary path checked: `{stale.get('stale_summary_path')}`")
    lines.append(f"- Stale reference count: `{len(stale_rows)}`")
    if stale_rows:
        lines.extend(
            _table(
                ("Section", "Run ID", "Task"),
                [
                    (
                        _as_mapping(item).get("section", "unknown"),
                        _as_mapping(item).get("run_id", "unknown"),
                        _as_mapping(item).get("task_id", "unknown"),
                    )
                    for item in stale_rows
                ],
            )
        )
    lines.append("")

    lines.append("## Phase 2 Limitations")
    lines.append("")
    lines.append(
        "- Verification and evaluation remain advisory in Phase 2; this report does not reinterpret them as blocking gates."
    )
    lines.append(
        "- The coding baseline shares substantial infrastructure but still does not receive the full CV-Spec/contract input."
    )
    lines.append(
        "- The spec-aware coding baseline closes that task/spec visibility gap, but it still omits layered context, history context, multi-role handoffs, and verification-stage execution semantics."
    )
    lines.append(
        "- The full-spec single-agent baseline improves input fairness, but it still omits the primary method's multi-role decomposition, handoffs, and verification-stage execution semantics."
    )
    lines.append(
        "- Semantic alignment is now available for primary-family runs when the analyzed bundles include the new proxy artifact, but it remains a lightweight task-intent heuristic rather than a correctness proof."
    )
    lines.append(
        "- The benchmark remains descriptive at this stage "
        f"({analyzed_task_count}-task, {repeat_brief}); inferential claims remain out of scope."
    )
    lines.append(
        "- Condition-level headline rates now include Wilson 95% confidence intervals; per-task repeat cells remain descriptive."
    )
    lines.append(
        "- `CRITIC_SUCCESS_REVIEW` is reported separately from blocker codes and should not be read as proof of no warnings."
    )
    lines.append("")
    return "\n".join(lines)


def build_phase2_paper_report(
    *,
    config_path: Path,
    artifact_root: Path,
    run_summary_path: Path,
    stale_summary_path: Path,
    output_markdown: Path,
    output_json: Path,
    runs_root: Path | None = None,
    runs_roots: Sequence[Path] | None = None,
    refresh_run_summary: bool = False,
) -> dict[str, Any]:
    config = _load_yaml(config_path)
    selected_runs_roots = _resolve_selected_runs_roots(
        artifact_root=artifact_root,
        runs_root=runs_root,
        runs_roots=runs_roots,
    )
    for root in selected_runs_roots:
        root.mkdir(parents=True, exist_ok=True)
    selected_runs_root = selected_runs_roots[0]
    aggregate_mode = (
        "multi_runs_root" if len(selected_runs_roots) > 1 else "single_runs_root"
    )
    run_snapshots = _load_run_snapshots(artifact_root)
    hygiene_policy = _artifact_hygiene_policy(config)
    delta_excludes = tuple(
        str(item)
        for item in _as_list(hygiene_policy.get("manifest_delta_exclude_globs"))
        if str(item)
    )
    # AI-ANCHOR: phase2-report-analysis-refresh: rebuild normalized analysis tables
    # from the same runs root so markdown/json summaries stay synchronized with CSVs.
    analysis_by_root: list[dict[str, Any]] = []
    normalized_by_run: dict[tuple[str, str], dict[str, Any]] = {}
    diagnostic_by_run: dict[tuple[str, str], dict[str, Any]] = {}
    budget_rows_all: list[dict[str, str]] = []
    primary_role_budget_rows_all: list[dict[str, str]] = []
    coding_best_attempt_rows_all: list[dict[str, str]] = []
    stress_signal_rows_all: list[dict[str, str]] = []
    stress_signal_condition_rows_all: list[dict[str, str]] = []
    critic_paired_stats_rows_all: list[dict[str, str]] = []
    critic_value_case_rows_all: list[dict[str, str]] = []
    critic_case_study_rows_all: list[dict[str, str]] = []
    for current_runs_root in selected_runs_roots:
        analysis_summary_row, analysis_paths = _refresh_analysis_outputs(
            config=config,
            config_path=config_path,
            artifact_root=artifact_root,
            runs_root=current_runs_root,
            output_json=output_json,
        )
        analysis_outputs = _load_analysis_outputs(analysis_paths)
        runs_root_key = current_runs_root.resolve().as_posix()
        analysis_by_root.append(
            {
                "runs_root": runs_root_key,
                "summary_row": analysis_summary_row,
                "paths": {key: path.as_posix() for key, path in analysis_paths.items()},
            }
        )
        for row in analysis_outputs.get("normalized_outcomes", []):
            run_id = str(row.get("run_id", "")).strip()
            if not run_id:
                continue
            normalized_by_run[(runs_root_key, run_id)] = row
        for row in analysis_outputs.get("diagnostic_quality", []):
            run_id = str(row.get("run_id", "")).strip()
            if not run_id:
                continue
            diagnostic_by_run[(runs_root_key, run_id)] = row
        for row in analysis_outputs.get("budget_by_condition", []):
            row_mapping = {str(key): str(row[key]) for key in row}
            row_mapping["runs_root"] = runs_root_key
            budget_rows_all.append(row_mapping)
        for row in analysis_outputs.get("primary_role_budget", []):
            row_mapping = {str(key): str(row[key]) for key in row}
            row_mapping["runs_root"] = runs_root_key
            primary_role_budget_rows_all.append(row_mapping)
        for row in analysis_outputs.get("coding_best_attempts", []):
            row_mapping = {str(key): str(row[key]) for key in row}
            row_mapping["runs_root"] = runs_root_key
            coding_best_attempt_rows_all.append(row_mapping)
        for row in analysis_outputs.get("stress_signals", []):
            row_mapping = {str(key): str(row[key]) for key in row}
            row_mapping["runs_root"] = runs_root_key
            stress_signal_rows_all.append(row_mapping)
        for row in analysis_outputs.get("stress_signals_by_condition", []):
            row_mapping = {str(key): str(row[key]) for key in row}
            row_mapping["runs_root"] = runs_root_key
            stress_signal_condition_rows_all.append(row_mapping)
        for row in analysis_outputs.get("critic_paired_stats", []):
            row_mapping = {str(key): str(row[key]) for key in row}
            row_mapping["runs_root"] = runs_root_key
            critic_paired_stats_rows_all.append(row_mapping)
        for row in analysis_outputs.get("critic_value_cases", []):
            row_mapping = {str(key): str(row[key]) for key in row}
            row_mapping["runs_root"] = runs_root_key
            critic_value_case_rows_all.append(row_mapping)
        for row in analysis_outputs.get("critic_case_studies", []):
            row_mapping = {str(key): str(row[key]) for key in row}
            row_mapping["runs_root"] = runs_root_key
            critic_case_study_rows_all.append(row_mapping)

    rows: list[dict[str, Any]] = []
    contract_checks: list[dict[str, Any]] = []

    # AI-ANCHOR: phase2-report-run-discovery: support both flat runs/<run_id>
    # and grouped runs/<command-*>/<run_id> layouts with deterministic ordering.
    for current_runs_root in selected_runs_roots:
        current_runs_root_key = current_runs_root.resolve().as_posix()
        for run_dir in _discover_run_dirs(current_runs_root):
            run_id = run_dir.name
            sqlite_payload = run_snapshots.get(run_id, {})
            bundle_metadata = load_bundle_metadata(
                run_dir=run_dir,
                sqlite_payload=sqlite_payload,
            )
            task_id = str(bundle_metadata.get("task_id") or "").strip() or "unknown"
            condition = (
                str(bundle_metadata.get("condition", "spec2vision")).strip()
                or "spec2vision"
            )
            repeat = {
                "repeat_index": int(bundle_metadata.get("repeat_index", 0) or 0),
                "repeat_count": int(bundle_metadata.get("repeat_count", 1) or 1),
                "repeat_seed": bundle_metadata.get("repeat_seed"),
                "repeat_group_id": bundle_metadata.get("repeat_group_id"),
            }
            run_outcome = _as_mapping(bundle_metadata.get("run_outcome"))
            failure_summary = _as_mapping(bundle_metadata.get("failure_summary"))
            semantic_payload = _shared_semantic_eval_payload(run_dir)
            shallow_contract = _safe_read_json(run_dir / "shallow_contract_report.json")
            normalized_row = _as_mapping(
                normalized_by_run.get((current_runs_root_key, run_id))
            )
            diagnostic_row = _as_mapping(
                diagnostic_by_run.get((current_runs_root_key, run_id))
            )
            dominant_codes = _as_list(failure_summary.get("dominant_finding_codes"))
            dominant_code = _text_value(dominant_codes[0]) if dominant_codes else None
            dominant_stage = _text_value(failure_summary.get("dominant_stage"))
            failure_category = _text_value(failure_summary.get("auto_primary_category"))
            status = (
                str(bundle_metadata.get("status", "unknown")).strip().lower()
                or "unknown"
            )
            created_at = bundle_metadata.get("created_at")
            updated_at = bundle_metadata.get("updated_at")

            executable_code_generated = _coerce_bool(
                run_outcome.get("generator_importable")
                if "generator_importable" in run_outcome
                else run_outcome.get("required_generator_artifacts_present")
            )
            if executable_code_generated is None:
                executable_code_generated = _coerce_bool(
                    run_outcome.get("pipeline_runnable")
                )
            semantic_alignment_status = (
                _text_value(normalized_row.get("semantic_alignment_status"))
                or _text_value(run_outcome.get("semantic_alignment_status"))
                or _text_value(semantic_payload.get("status"))
                or "unavailable"
            )
            full_test_success = _coerce_bool(normalized_row.get("full_test_success"))
            shallow_contract_applicable = _coerce_bool(
                shallow_contract.get("applicable")
            )
            shallow_contract_passed = _coerce_bool(shallow_contract.get("passed"))

            row = {
                "run_id": run_id,
                "task_id": task_id,
                "condition": condition,
                "status": status,
                "created_at": created_at,
                "updated_at": updated_at,
                "runs_root": current_runs_root_key,
                "repeat_index": int(repeat.get("repeat_index", 0)),
                "repeat_count": int(repeat.get("repeat_count", 1)),
                "repeat_seed": repeat.get("repeat_seed"),
                "repeat_group_id": repeat.get("repeat_group_id"),
                "wave_id": bundle_metadata.get("wave_id"),
                "mechanism_switches": _as_mapping(
                    bundle_metadata.get("mechanism_switches")
                ),
                "failure_category": failure_category,
                "dominant_failure_code": (
                    _text_value(run_outcome.get("dominant_failure_code"))
                    or dominant_code
                ),
                "dominant_stage": (
                    _text_value(run_outcome.get("dominant_stage")) or dominant_stage
                ),
                "artifact_complete": _bool_metric(run_outcome, "artifact_complete"),
                "executable_code_generated": executable_code_generated,
                "pipeline_runnable": _bool_metric(run_outcome, "pipeline_runnable"),
                "tests_generated": _bool_metric(run_outcome, "tests_generated"),
                "tests_executed": _bool_metric(run_outcome, "tests_executed"),
                "tests_passed": _bool_metric(run_outcome, "tests_passed"),
                "spec_constraints_satisfied": _bool_metric(
                    run_outcome, "spec_constraints_heuristically_satisfied"
                ),
                "transport_completed": _coerce_bool(
                    normalized_row.get("transport_completed")
                ),
                "core_runnable": _coerce_bool(normalized_row.get("core_runnable")),
                "generated_tests_passed": _coerce_bool(
                    normalized_row.get("generated_tests_passed")
                ),
                "full_test_success": full_test_success,
                "strict_contract_success": _strict_contract_success(
                    shallow_contract_applicable=shallow_contract_applicable,
                    shallow_contract_passed=shallow_contract_passed,
                ),
                "strict_delivery_success": _strict_delivery_success(
                    full_test_success=full_test_success,
                    shallow_contract_applicable=shallow_contract_applicable,
                    shallow_contract_passed=shallow_contract_passed,
                ),
                "advisory_warning_present": _coerce_bool(
                    normalized_row.get("advisory_warning_present")
                ),
                "dominant_blocker_code": (
                    _text_value(normalized_row.get("dominant_blocker_code"))
                ),
                "dominant_blocker_stage": (
                    _text_value(normalized_row.get("dominant_blocker_stage"))
                ),
                "dominant_diagnostic_code": (
                    _text_value(normalized_row.get("dominant_diagnostic_code"))
                ),
                "dominant_diagnostic_stage": (
                    _text_value(normalized_row.get("dominant_diagnostic_stage"))
                ),
                "has_canonical_failure_code": _coerce_bool(
                    diagnostic_row.get("has_canonical_failure_code")
                ),
                "has_stage_attribution": _coerce_bool(
                    diagnostic_row.get("has_stage_attribution")
                ),
                "has_category_attribution": _coerce_bool(
                    diagnostic_row.get("has_category_attribution")
                ),
                "has_evidence_refs": _coerce_bool(
                    diagnostic_row.get("has_evidence_refs")
                ),
                "has_remediation_hint": _coerce_bool(
                    diagnostic_row.get("has_remediation_hint")
                ),
                "persistent_bundle_complete": _coerce_bool(
                    diagnostic_row.get("persistent_bundle_complete")
                ),
                "semantic_alignment_status": semantic_alignment_status,
                "shallow_contract_applicable": shallow_contract_applicable,
                "shallow_contract_passed": shallow_contract_passed,
                "shallow_contract_finding_codes": [
                    str(_as_mapping(item).get("code", "")).strip()
                    for item in _as_list(shallow_contract.get("findings"))
                    if str(_as_mapping(item).get("code", "")).strip()
                ],
            }
            rows.append(row)

            manifest_refs = _manifest_artifact_set(run_dir)
            disk_refs = _list_disk_files(run_dir)
            required_paths = _required_paths_for_condition(
                condition=condition,
                config=config,
            )
            missing_required_paths = [
                rel for rel in required_paths if not (run_dir / rel).exists()
            ]
            # AI-ANCHOR: phase2-report-manifest-policy: manifest.json is a bundle-level
            # control file and is intentionally excluded from manifest artifact entries.
            manifest_missing_required_paths = [
                rel
                for rel in required_paths
                if rel != "manifest.json" and rel not in manifest_refs
            ]
            extras = sorted(
                rel
                for rel in (disk_refs - manifest_refs)
                if not _matches_any(rel, delta_excludes)
            )
            contract_checks.append(
                {
                    "run_id": run_id,
                    "condition": condition,
                    "task_id": task_id,
                    "runs_root": current_runs_root_key,
                    "missing_required_paths": missing_required_paths,
                    "manifest_missing_required_paths": manifest_missing_required_paths,
                    "manifest_disk_extras_filtered": extras,
                    "prompt_manifest_count": _prompt_manifest_count(run_dir),
                    "role_trace_count": len(sorted(run_dir.glob("roles/*/trace.json"))),
                }
            )

    window_start, window_end = _run_window(rows)
    overall = _condition_summary(rows)

    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task_condition: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    repeat_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_condition[str(row["condition"])].append(row)
        by_task_condition[(str(row["condition"]), str(row["task_id"]))].append(row)
        repeat_group_id = (
            str(row["repeat_group_id"]).strip()
            if isinstance(row.get("repeat_group_id"), str)
            and str(row.get("repeat_group_id")).strip()
            else f"{row['condition']}:{row['task_id']}"
        )
        # AI-ANCHOR: phase2-report-repeat-stability: fallback repeat group key keeps
        # stability summaries available even for older runs without repeat metadata.
        repeat_groups[
            (str(row["condition"]), str(row["task_id"]), repeat_group_id)
        ].append(row)

    condition_summaries = {
        condition: _condition_summary(group_rows)
        for condition, group_rows in sorted(by_condition.items())
    }

    per_task: list[dict[str, Any]] = []
    for (condition, task_id), task_rows in sorted(by_task_condition.items()):
        category_counter = Counter(
            str(item.get("failure_category"))
            for item in task_rows
            if isinstance(item.get("failure_category"), str)
            and str(item.get("failure_category")).strip()
        )
        top_category = (
            sorted(category_counter.items(), key=lambda item: (-item[1], item[0]))[0][0]
            if category_counter
            else "none"
        )
        per_task.append(
            {
                "condition": condition,
                "task_id": task_id,
                "run_count": len(task_rows),
                "transport_completed_rate": _aggregate_boolean_rate(
                    task_rows, "transport_completed"
                ),
                "core_runnable_rate": _aggregate_boolean_rate(
                    task_rows, "core_runnable"
                ),
                "full_test_success_rate": _aggregate_boolean_rate(
                    task_rows, "full_test_success"
                ),
                "strict_delivery_success_rate": _aggregate_boolean_rate(
                    task_rows, "strict_delivery_success"
                ),
                "advisory_warning_rate": _aggregate_boolean_rate(
                    task_rows, "advisory_warning_present"
                ),
                "most_common_failure_category": top_category,
                "most_common_blocker_code": _format_counter(
                    Counter(
                        str(item.get("dominant_blocker_code"))
                        for item in task_rows
                        if isinstance(item.get("dominant_blocker_code"), str)
                        and str(item.get("dominant_blocker_code")).strip()
                    ),
                    limit=1,
                ),
            }
        )

    repeat_stability: list[dict[str, Any]] = []
    for (condition, task_id, group_id), group_rows in sorted(repeat_groups.items()):
        core_values = {
            bool(item["core_runnable"])
            for item in group_rows
            if item.get("core_runnable") is not None
        }
        full_test_values = {
            bool(item["full_test_success"])
            for item in group_rows
            if item.get("full_test_success") is not None
        }
        dominant_codes = sorted(
            {
                str(item.get("dominant_diagnostic_code")).strip()
                for item in group_rows
                if isinstance(item.get("dominant_diagnostic_code"), str)
                and str(item.get("dominant_diagnostic_code")).strip()
            }
        )
        repeat_stability.append(
            {
                "condition": condition,
                "task_id": task_id,
                "repeat_group_id": group_id,
                "run_count": len(group_rows),
                "core_runnable_variance": len(core_values) > 1,
                "full_test_success_variance": len(full_test_values) > 1,
                "dominant_codes": dominant_codes,
            }
        )

    current_run_ids = {str(item["run_id"]) for item in rows}
    stale_refs = _load_referenced_runs(stale_summary_path)
    stale_references = [
        item for item in stale_refs if str(item["run_id"]) not in current_run_ids
    ]

    task_config = _as_mapping(config.get("tasks"))
    execution = _as_mapping(config.get("execution"))
    fairness_summary = _fairness_summary()
    primary_condition_labels = _primary_condition_labels(config)
    primary_variant_labels = {
        label for label in primary_condition_labels if label != "spec2vision"
    }
    budget_by_condition_rows = _aggregate_budget_by_condition(
        budget_rows=budget_rows_all,
        condition_summaries=condition_summaries,
    )
    primary_role_budget_rows = _aggregate_primary_role_budget(
        primary_role_budget_rows_all
    )
    coding_best_attempt_rows = list(coding_best_attempt_rows_all)
    coding_best_attempt_summary = {
        "run_count": len(coding_best_attempt_rows),
        "regressed_after_best_attempt_count": sum(
            1
            for row in coding_best_attempt_rows
            if _coerce_bool(row.get("regressed_after_best_attempt")) is True
        ),
        "best_attempt_importable_count": sum(
            1
            for row in coding_best_attempt_rows
            if _coerce_bool(row.get("best_attempt_importable")) is True
        ),
        "best_attempt_core_runnable_count": sum(
            1
            for row in coding_best_attempt_rows
            if _coerce_bool(row.get("best_attempt_core_runnable")) is True
        ),
        "best_attempt_generated_tests_passed_count": sum(
            1
            for row in coding_best_attempt_rows
            if _coerce_bool(row.get("best_attempt_generated_tests_passed")) is True
        ),
        "best_attempt_full_test_success_count": sum(
            1
            for row in coding_best_attempt_rows
            if _coerce_bool(row.get("best_attempt_full_test_success")) is True
        ),
        "best_attempt_pipeline_runnable_count": sum(
            1
            for row in coding_best_attempt_rows
            if _coerce_bool(row.get("best_attempt_pipeline_runnable")) is True
        ),
        "rows": coding_best_attempt_rows,
    }
    semantic_alignment_coverage: dict[str, dict[str, int]] = {}
    for condition, group_rows in sorted(by_condition.items()):
        counter = Counter(
            _text_value(item.get("semantic_alignment_status")) or "unavailable"
            for item in group_rows
        )
        semantic_alignment_coverage[condition] = dict(counter)
    wave_aggregate = _wave_aggregate_summary(
        rows=rows,
        repeat_stability=repeat_stability,
        condition_summaries=condition_summaries,
    )
    analyzed_task_ids = sorted(
        {
            str(item.get("task_id", "")).strip()
            for item in rows
            if str(item.get("task_id", "")).strip()
        }
    )
    analyzed_condition_task_cells = len(
        {
            (
                str(item.get("condition", "")).strip(),
                str(item.get("task_id", "")).strip(),
            )
            for item in rows
            if str(item.get("condition", "")).strip()
            and str(item.get("task_id", "")).strip()
        }
    )

    condition_inventory = {
        "total_bundles": len(rows),
        "primary_runs": sum(
            1 for item in rows if str(item.get("condition")) in primary_condition_labels
        ),
        "primary_base_runs": sum(
            1 for item in rows if str(item.get("condition")) == "spec2vision"
        ),
        "primary_variant_runs": sum(
            1 for item in rows if str(item.get("condition")) in primary_variant_labels
        ),
        "source_spec_baseline_runs": sum(
            1
            for item in rows
            if str(item.get("condition")) == "single_agent_source_spec"
        ),
        "fullspec_baseline_runs": sum(
            1 for item in rows if str(item.get("condition")) == "single_agent_fullspec"
        ),
        "coding_spec_aware_baseline_runs": sum(
            1
            for item in rows
            if str(item.get("condition")) == "coding_agent_spec_aware"
        ),
        "naive_baseline_runs": sum(
            1 for item in rows if str(item.get("condition")) == "naive_prompt"
        ),
        "coding_baseline_runs": sum(
            1 for item in rows if str(item.get("condition")) == "coding_agent"
        ),
    }
    report_summary: dict[str, Any] = {
        "generated_at": _utc_now_iso(),
        "config_path": config_path.as_posix(),
        "artifact_root": artifact_root.as_posix(),
        "runs_root": selected_runs_root.as_posix(),
        "runs_roots": [item.resolve().as_posix() for item in selected_runs_roots],
        "aggregation_mode": aggregate_mode,
        "run_summary_path": run_summary_path.as_posix(),
        "run_count": len(rows),
        "analyzed_task_count": len(analyzed_task_ids),
        "analyzed_condition_task_cells": analyzed_condition_task_cells,
        "run_window": {"start": window_start, "end": window_end},
        "inventory": condition_inventory,
        "condition_metadata": {
            condition: condition_metadata(condition)
            for condition in ordered_conditions(condition_summaries)
        },
        "experiment_scope": {
            "experiment_id": str(config.get("experiment_id", "unknown")),
            "expected_task_ids": [
                str(item).strip()
                for item in _as_list(task_config.get("task_ids"))
                if str(item).strip()
            ],
            "baseline_runners": [
                str(item).strip()
                for item in _as_list(execution.get("baseline_runners"))
                if str(item).strip()
            ],
            "primary_conditions": sorted(primary_condition_labels),
            "repeat_config": _declared_repeat_config(execution),
            "repeat_config_declared": _declared_repeat_config(execution),
            "repeat_config_observed": _observed_repeat_config(rows),
            "analyzed_task_ids": analyzed_task_ids,
            "analyzed_task_count": len(analyzed_task_ids),
            "analyzed_condition_task_cells": analyzed_condition_task_cells,
            "artifact_hygiene_policy": hygiene_policy,
        },
        "analysis_outputs": {
            "summary_row": _as_mapping(analysis_by_root[0]).get("summary_row", {}),
            "paths": _as_mapping(analysis_by_root[0]).get("paths", {}),
            "by_runs_root": analysis_by_root,
        },
        "normalized_semantics": _normalized_semantics_definitions(),
        "fairness_summary": fairness_summary,
        "ablation_summary": _ablation_summary(condition_summaries),
        "overall": overall,
        "conditions": condition_summaries,
        "per_task": per_task,
        "repeat_stability": repeat_stability,
        "wave_aggregate": wave_aggregate,
        "budget_summary": {
            "by_condition": budget_by_condition_rows,
            "primary_role_budget": primary_role_budget_rows,
        },
        "coding_best_attempt": coding_best_attempt_summary,
        "stress_signals": {
            "by_run": stress_signal_rows_all,
            "by_condition": stress_signal_condition_rows_all,
        },
        "shallow_contract": _shallow_contract_summary(rows),
        # AI-ANCHOR: phase2-report-critic-value: preserve explicit paired/case
        # artifacts so critic-value narratives remain evidence-linked and do not
        # depend on ad-hoc manual interpretation.
        "critic_value_analysis": {
            "available": bool(
                critic_paired_stats_rows_all
                or critic_value_case_rows_all
                or critic_case_study_rows_all
            ),
            "paired_stats": critic_paired_stats_rows_all,
            "cases": critic_value_case_rows_all,
            "case_type_counts": dict(
                Counter(
                    str(item.get("case_type", "")).strip() or "unknown"
                    for item in critic_value_case_rows_all
                )
            ),
            "case_studies": critic_case_study_rows_all,
        },
        "semantic_alignment_coverage": semantic_alignment_coverage,
        "run_contract_checks": contract_checks,
        "stale_summary_check": {
            "stale_summary_path": stale_summary_path.as_posix(),
            "reference_count": len(stale_refs),
            "stale_references": stale_references,
        },
    }

    if refresh_run_summary:
        primary_runs = [
            {
                "task_id": str(item["task_id"]),
                "run_id": str(item["run_id"]),
                "status": str(item["status"]),
                "condition_label": str(item["condition"]),
                "repeat_index": int(item["repeat_index"]),
                "repeat_count": int(item["repeat_count"]),
                "repeat_seed": item["repeat_seed"],
                "repeat_group_id": item["repeat_group_id"],
                "wave_id": item.get("wave_id"),
                "mechanism_switches": _as_mapping(item.get("mechanism_switches")),
            }
            for item in rows
            if str(item["condition"]) in primary_condition_labels
        ]
        baseline_runs = [
            {
                "task_id": str(item["task_id"]),
                "run_id": str(item["run_id"]),
                "status": str(item["status"]),
                "condition_label": str(item["condition"]),
                "repeat_index": int(item["repeat_index"]),
                "repeat_count": int(item["repeat_count"]),
                "repeat_seed": item["repeat_seed"],
                "repeat_group_id": item["repeat_group_id"],
                "wave_id": item.get("wave_id"),
                "mechanism_switches": _as_mapping(item.get("mechanism_switches")),
            }
            for item in rows
            if str(item["condition"]) not in primary_condition_labels
        ]
        # AI-ANCHOR: phase2-report-summary-refresh: snapshot refresh mode rewrites
        # run summary references to the current artifact store without rerunning tasks.
        refreshed_summary = {
            "experiment_id": str(config.get("experiment_id", "unknown")),
            "config_path": config_path.as_posix(),
            "artifact_root": artifact_root.as_posix(),
            "generated_at": _utc_now_iso(),
            "source": "snapshot_refresh",
            "primary_runs": primary_runs,
            "baseline_runs": baseline_runs,
            "pipeline": {
                "dataset_prepare": False,
                "primary_runs": False,
                "baselines": False,
                "metrics": False,
                "report": True,
            },
        }
        run_summary_path.parent.mkdir(parents=True, exist_ok=True)
        run_summary_path.write_text(
            json.dumps(refreshed_summary, ensure_ascii=True, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        report_summary["run_summary_refresh"] = {
            "enabled": True,
            "path": run_summary_path.as_posix(),
            "primary_runs_written": len(primary_runs),
            "baseline_runs_written": len(baseline_runs),
        }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(_to_json_serializable(report_summary), ensure_ascii=True, indent=2)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    markdown = _render_markdown(summary=report_summary)
    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.write_text(markdown + "\n", encoding="utf-8", newline="\n")
    return report_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a Phase 2 paper-oriented markdown/json report from run bundles."
    )
    parser.add_argument(
        "--config",
        default="research/cv-bench/experiments/paper_experiment.yaml",
        help="Experiment config path.",
    )
    parser.add_argument(
        "--artifact-root",
        default="artifacts/spec2vision",
        help="Artifact root containing runs/<run_id> bundles.",
    )
    parser.add_argument(
        "--runs-root",
        action="append",
        default=None,
        help="Optional runs root (repeat to aggregate multiple grouped command folders).",
    )
    parser.add_argument(
        "--runs-parent",
        default=None,
        help="Optional parent directory containing multiple grouped runs roots for aggregate-wave reporting.",
    )
    parser.add_argument(
        "--runs-root-glob",
        default="command-*",
        help="Glob for selecting runs roots under --runs-parent.",
    )
    parser.add_argument(
        "--run-summary",
        default="research/cv-bench/experiments/paper_experiment_run_summary.json",
        help="Current experiment execution summary path.",
    )
    parser.add_argument(
        "--stale-summary",
        default="research/cv-bench/experiments/paper_experiment_run_summary.json",
        help="Summary JSON to cross-check for stale run references.",
    )
    parser.add_argument(
        "--output-markdown",
        default="docs/spec2vision/phase2_paper_experiment_report.md",
        help="Markdown report output path.",
    )
    parser.add_argument(
        "--output-json",
        default="research/cv-bench/experiments/phase2_paper_experiment_report.json",
        help="JSON report output path.",
    )
    parser.add_argument(
        "--refresh-run-summary",
        action="store_true",
        help="Rewrite --run-summary with run references from current artifact snapshot.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    explicit_runs_roots = (
        [Path(item) for item in _as_list(args.runs_root)]
        if args.runs_root is not None
        else []
    )
    parent_runs_roots: list[Path] = []
    if args.runs_parent is not None and str(args.runs_parent).strip():
        parent_runs_roots = _discover_runs_roots_from_parent(
            runs_parent=Path(str(args.runs_parent)),
            root_glob=str(args.runs_root_glob or "").strip(),
        )
    all_runs_roots = _resolve_selected_runs_roots(
        artifact_root=Path(args.artifact_root),
        runs_root=None,
        runs_roots=[*explicit_runs_roots, *parent_runs_roots],
    )
    selected_single_runs_root = all_runs_roots[0] if len(all_runs_roots) == 1 else None
    selected_multiple_runs_roots = all_runs_roots if len(all_runs_roots) > 1 else None

    summary = build_phase2_paper_report(
        config_path=Path(args.config),
        artifact_root=Path(args.artifact_root),
        run_summary_path=Path(args.run_summary),
        stale_summary_path=Path(args.stale_summary),
        output_markdown=Path(args.output_markdown),
        output_json=Path(args.output_json),
        runs_root=selected_single_runs_root,
        runs_roots=selected_multiple_runs_roots,
        refresh_run_summary=bool(args.refresh_run_summary),
    )
    print(json.dumps(_to_json_serializable(summary), ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
