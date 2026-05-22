from __future__ import annotations

import argparse
import os
import json
import importlib.util
import logging
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO
from uuid import uuid4

import yaml

# AI-ANCHOR: phase2-paper-experiment: single config-driven runner coordinates
# pinned datasets, primary orchestration runs, baseline runs, and metrics export.

LOGGER = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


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


def _safe_int(value: Any, *, default: int, minimum: int = 0) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    if parsed < minimum:
        return default
    return parsed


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


def _observed_repeat_summary(
    *,
    primary_runs: Sequence[Mapping[str, Any]],
    baseline_runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    # AI-ANCHOR: phase2-observed-repeat-summary: derive effective repeat
    # coverage from persisted run rows so summaries can distinguish configured
    # defaults from repeats actually executed in a run wave.
    cell_repeats: dict[tuple[str, str], set[int]] = {}
    repeat_indices: set[int] = set()
    for row in [*primary_runs, *baseline_runs]:
        task_id = str(row.get("task_id", "")).strip()
        condition = (
            str(row.get("condition", "")).strip()
            or str(row.get("condition_label", "")).strip()
            or str(row.get("mode", "")).strip()
        )
        if not task_id or not condition:
            continue
        try:
            repeat_index = int(row.get("repeat_index", 0) or 0)
        except (TypeError, ValueError):
            continue
        repeat_indices.add(repeat_index)
        key = (condition, task_id)
        if key not in cell_repeats:
            cell_repeats[key] = set()
        cell_repeats[key].add(repeat_index)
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
    per_cell_counts = sorted(len(indexes) for indexes in cell_repeats.values())
    min_count = per_cell_counts[0]
    max_count = per_cell_counts[-1]
    return {
        "repeat_indices": sorted(repeat_indices),
        "repeat_index_count": len(repeat_indices),
        "condition_task_cells": len(cell_repeats),
        "observed_repeats_per_cell_min": min_count,
        "observed_repeats_per_cell_max": max_count,
        "effective_repeat_count": min_count if min_count == max_count else min_count,
        "effective_repeat_count_consistent": min_count == max_count,
    }


def _coerce_seed(value: Any) -> int | str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        normalized = value.strip()
        if not normalized:
            return None
        if normalized.lstrip("-").isdigit():
            return int(normalized)
        return normalized
    return None


def _slugify(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", value.strip().lower())
    return normalized.strip("_") or "condition"


def _baseline_condition_label(runner: str) -> str:
    runner_name = Path(runner).stem.lower()
    explicit_labels = {
        "single_agent_source_spec_runner": "single_agent_source_spec",
        "source_spec_single_agent_runner": "single_agent_source_spec",
        "fullspec_single_agent_runner": "single_agent_fullspec",
        "coding_agent_spec_aware_runner": "coding_agent_spec_aware",
        "coding_agent_runner": "coding_agent",
        "naive_prompt_runner": "naive_prompt",
    }
    if runner_name in explicit_labels:
        return explicit_labels[runner_name]
    if (
        "source" in runner_name
        and "spec" in runner_name
        and "single" in runner_name
        and "agent" in runner_name
    ):
        return "single_agent_source_spec"
    if "fullspec" in runner_name and "single" in runner_name:
        return "single_agent_fullspec"
    if "naive" in runner_name and "prompt" in runner_name:
        return "naive_prompt"
    if (
        "coding" in runner_name
        and "agent" in runner_name
        and "spec" in runner_name
        and "aware" in runner_name
    ):
        return "coding_agent_spec_aware"
    if "coding" in runner_name and "agent" in runner_name:
        return "coding_agent"
    return f"baseline_{_slugify(runner_name)}"


def _runner_supports_repeat_args(runner_path: Path) -> bool:
    try:
        text = runner_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    return "--repeat-index" in text and "--repeat-count" in text


def _resolve_repeat_plan(
    *,
    execution: Mapping[str, Any],
    condition: str,
    runner: str | None = None,
) -> list[dict[str, Any]]:
    repeats = _as_mapping(execution.get("repeats"))
    # AI-ANCHOR: phase2-paper-experiment-repeat-parameter: support first-class
    # repeat configuration at execution scope while preserving legacy nested
    # repeats.* keys for backward-compatible manifests.
    first_class_repeat_count = _safe_int(
        _first_present_value((execution, repeats), ("repeat_count", "count")),
        default=1,
        minimum=1,
    )
    default_count = _safe_int(
        repeats.get("default", first_class_repeat_count),
        default=first_class_repeat_count,
        minimum=1,
    )
    if condition == "primary":
        repeat_count = _safe_int(
            _first_present_value(
                (execution, repeats), ("primary_repeat_count", "primary")
            ),
            default=default_count,
            minimum=1,
        )
    else:
        repeat_count = _safe_int(
            _first_present_value(
                (execution, repeats), ("baseline_repeat_count", "baselines")
            ),
            default=default_count,
            minimum=1,
        )
        overrides = _as_mapping(repeats.get("baseline_overrides"))
        if runner is not None and runner in overrides:
            repeat_count = _safe_int(
                overrides.get(runner),
                default=repeat_count,
                minimum=1,
            )

    seeds = _as_list(repeats.get("seeds"))
    seed_start = _coerce_seed(repeats.get("seed_start"))
    seed_stride = _safe_int(repeats.get("seed_stride", 1), default=1, minimum=1)
    rows: list[dict[str, Any]] = []
    # AI-ANCHOR: phase2-paper-experiment-repeats: deterministic repeat planning keeps
    # condition/task order stable and records explicit repeat metadata for paper audits.
    for repeat_index in range(repeat_count):
        seed = None
        if repeat_index < len(seeds):
            seed = _coerce_seed(seeds[repeat_index])
        elif isinstance(seed_start, int):
            seed = seed_start + (repeat_index * seed_stride)
        elif isinstance(seed_start, str):
            seed = f"{seed_start}-{repeat_index:02d}"
        rows.append(
            {
                "repeat_index": repeat_index,
                "repeat_count": repeat_count,
                "repeat_seed": seed,
            }
        )
    return rows


def _declared_repeat_config(execution: Mapping[str, Any]) -> dict[str, Any]:
    repeats = _as_mapping(execution.get("repeats"))
    primary_repeat_count = _safe_int(
        _first_present_value((execution, repeats), ("primary_repeat_count", "primary")),
        default=_safe_int(
            _first_present_value((execution, repeats), ("repeat_count", "count")),
            default=1,
            minimum=1,
        ),
        minimum=1,
    )
    baseline_repeat_count = _safe_int(
        _first_present_value(
            (execution, repeats), ("baseline_repeat_count", "baselines")
        ),
        default=_safe_int(
            _first_present_value((execution, repeats), ("repeat_count", "count")),
            default=1,
            minimum=1,
        ),
        minimum=1,
    )
    default_repeat_count = _safe_int(
        repeats.get(
            "default",
            _first_present_value((execution, repeats), ("repeat_count", "count")),
        ),
        default=1,
        minimum=1,
    )
    # AI-ANCHOR: phase2-repeat-config-declared: summarize first-class repeat keys
    # plus legacy nested repeat settings to prevent stale metadata in run/report
    # snapshots when users mix old and new experiment YAML styles.
    return {
        "repeat_count": _safe_int(
            _first_present_value((execution, repeats), ("repeat_count", "count")),
            default=default_repeat_count,
            minimum=1,
        ),
        "primary_repeat_count": primary_repeat_count,
        "baseline_repeat_count": baseline_repeat_count,
        "default_repeat_count": default_repeat_count,
        "legacy_repeats": {str(key): repeats[key] for key in sorted(repeats)},
    }


def _resolve_primary_conditions(execution: Mapping[str, Any]) -> list[dict[str, Any]]:
    primary_mode = dict(_as_mapping(execution.get("primary_mode")))
    default_label = (
        str(primary_mode.get("condition_label", "")).strip() or "spec2vision"
    )
    primary_mode_switches = _as_mapping(primary_mode.get("mechanism_switches"))
    primary_mode_generator_switches = _as_mapping(
        primary_mode.get("generator_mechanism_switches")
    )
    default_mechanism_switches = {
        "compatibility_scaffold_enabled": _coerce_bool(
            _first_present_value(
                (
                    primary_mode_switches,
                    primary_mode_generator_switches,
                    primary_mode,
                ),
                ("compatibility_scaffold_enabled",),
            ),
            default=True,
        ),
        "generator_static_preflight_enabled": _coerce_bool(
            _first_present_value(
                (
                    primary_mode_switches,
                    primary_mode_generator_switches,
                    primary_mode,
                ),
                ("generator_static_preflight_enabled",),
            ),
            default=True,
        ),
        "architect_contract_guidance_enabled": _coerce_bool(
            _first_present_value(
                (
                    primary_mode_switches,
                    primary_mode_generator_switches,
                    primary_mode,
                ),
                ("architect_contract_guidance_enabled",),
            ),
            default=True,
        ),
        "structural_repair_enabled": _coerce_bool(
            _first_present_value(
                (
                    primary_mode_switches,
                    primary_mode_generator_switches,
                    primary_mode,
                ),
                ("structural_repair_enabled",),
            ),
            default=True,
        ),
        "history_context_enabled": _coerce_bool(
            _first_present_value(
                (
                    primary_mode_switches,
                    primary_mode_generator_switches,
                    primary_mode,
                ),
                ("history_context_enabled",),
            ),
            default=True,
        ),
    }
    configured = _as_list(execution.get("primary_conditions"))
    if not configured:
        return [
            {
                **primary_mode,
                "condition_label": default_label,
                "disabled_roles": [],
                "mechanism_switches": dict(default_mechanism_switches),
            }
        ]
    rows: list[dict[str, Any]] = []
    # AI-ANCHOR: phase2-paper-experiment-primary-variants: keep primary and
    # component-removal conditions in one deterministic manifest-driven path.
    for item in configured:
        mapping = _as_mapping(item)
        disabled_roles = [
            str(role).strip().lower()
            for role in _as_list(mapping.get("disabled_roles"))
            if str(role).strip()
        ]
        merged = {
            **primary_mode,
            **mapping,
            "condition_label": (
                str(mapping.get("condition_label", "")).strip() or default_label
            ),
            "disabled_roles": disabled_roles,
        }
        mapping_switches = _as_mapping(mapping.get("mechanism_switches"))
        mapping_generator_switches = _as_mapping(
            mapping.get("generator_mechanism_switches")
        )
        # AI-ANCHOR: phase2-paper-experiment-mechanism-switches: primary conditions
        # carry explicit generator mechanism toggles so ablation variants are
        # reproducible and inspectable from the run summary and manifests.
        mechanism_switches = {
            "compatibility_scaffold_enabled": _coerce_bool(
                _first_present_value(
                    (
                        mapping_switches,
                        mapping_generator_switches,
                        mapping,
                    ),
                    ("compatibility_scaffold_enabled",),
                ),
                default=bool(
                    default_mechanism_switches["compatibility_scaffold_enabled"]
                ),
            ),
            "generator_static_preflight_enabled": _coerce_bool(
                _first_present_value(
                    (
                        mapping_switches,
                        mapping_generator_switches,
                        mapping,
                    ),
                    ("generator_static_preflight_enabled",),
                ),
                default=bool(
                    default_mechanism_switches["generator_static_preflight_enabled"]
                ),
            ),
            "architect_contract_guidance_enabled": _coerce_bool(
                _first_present_value(
                    (
                        mapping_switches,
                        mapping_generator_switches,
                        mapping,
                    ),
                    ("architect_contract_guidance_enabled",),
                ),
                default=bool(
                    default_mechanism_switches["architect_contract_guidance_enabled"]
                ),
            ),
            "structural_repair_enabled": _coerce_bool(
                _first_present_value(
                    (
                        mapping_switches,
                        mapping_generator_switches,
                        mapping,
                    ),
                    ("structural_repair_enabled",),
                ),
                default=bool(default_mechanism_switches["structural_repair_enabled"]),
            ),
            "history_context_enabled": _coerce_bool(
                _first_present_value(
                    (
                        mapping_switches,
                        mapping_generator_switches,
                        mapping,
                    ),
                    ("history_context_enabled",),
                ),
                default=bool(default_mechanism_switches["history_context_enabled"]),
            ),
        }
        merged["mechanism_switches"] = mechanism_switches
        rows.append(merged)
    return rows


def _first_present_value(
    mappings: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
) -> Any:
    for mapping in mappings:
        if not mapping:
            continue
        for key in keys:
            if key in mapping:
                return mapping.get(key)
    return None


def _primary_mechanism_switches(condition: Mapping[str, Any]) -> dict[str, bool]:
    nested = _as_mapping(condition.get("mechanism_switches"))
    return {
        "compatibility_scaffold_enabled": _coerce_bool(
            _first_present_value(
                (nested, condition),
                ("compatibility_scaffold_enabled",),
            ),
            default=True,
        ),
        "generator_static_preflight_enabled": _coerce_bool(
            _first_present_value(
                (nested, condition),
                ("generator_static_preflight_enabled",),
            ),
            default=True,
        ),
        "architect_contract_guidance_enabled": _coerce_bool(
            _first_present_value(
                (nested, condition),
                ("architect_contract_guidance_enabled",),
            ),
            default=True,
        ),
        "structural_repair_enabled": _coerce_bool(
            _first_present_value(
                (nested, condition),
                ("structural_repair_enabled",),
            ),
            default=True,
        ),
        "history_context_enabled": _coerce_bool(
            _first_present_value(
                (nested, condition),
                ("history_context_enabled",),
            ),
            default=True,
        ),
    }


def _primary_evaluation_profile(
    *,
    condition: Mapping[str, Any],
    primary_mode: Mapping[str, Any],
) -> str:
    raw_value = _first_present_value(
        (condition, primary_mode),
        ("evaluation_profile",),
    )
    normalized = str(raw_value or "standard").strip().lower().replace("-", "_")
    if normalized in {"standard", "critic_stress"}:
        return normalized
    # AI-ANCHOR: phase2-paper-experiment-evaluation-profile: unknown profile
    # values deterministically fall back to standard so legacy manifests keep
    # behavior while explicit stress manifests remain opt-in and auditable.
    return "standard"


def _resolve_path(root: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (root / candidate).resolve()


def _load_env_file_values(env_path: Path) -> dict[str, str]:
    if not env_path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", maxsplit=1)
        normalized_key = key.strip()
        if not normalized_key:
            continue
        normalized_value = value.strip()
        if (
            len(normalized_value) >= 2
            and normalized_value[0] == normalized_value[-1]
            and normalized_value[0] in {'"', "'"}
        ):
            normalized_value = normalized_value[1:-1]
        values[normalized_key] = normalized_value
    return values


def _resolve_max_workers(
    *,
    root: Path,
    cli_value: int | None,
) -> tuple[int, str]:
    if cli_value is not None:
        return _safe_int(cli_value, default=1, minimum=1), "cli"
    env_value = os.getenv("SPEC2VISION_EXPERIMENT_MAX_WORKERS")
    if env_value is not None and str(env_value).strip():
        return _safe_int(env_value, default=1, minimum=1), "env"
    dotenv_value = _load_env_file_values(root / ".env").get(
        "SPEC2VISION_EXPERIMENT_MAX_WORKERS"
    )
    if dotenv_value is not None and str(dotenv_value).strip():
        return _safe_int(dotenv_value, default=1, minimum=1), ".env"
    return 1, "default"


def _runner_supports_history_snapshot_arg(runner_path: Path) -> bool:
    try:
        text = runner_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    return "--history-snapshot" in text


def _primary_worker_script(root: Path) -> Path:
    return root / "tooling" / "scripts" / "spec2vision" / "execute_primary_run.py"


def _worker_config_token(value: str, *, fallback: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).strip()).strip("-")
    return normalized or fallback


def _materialize_primary_worker_config(
    *,
    history_snapshot_path: Path,
    job_index: int,
    task_id: str,
    spec_path: Path,
    artifact_root: Path,
    db_path: Path,
    dry_run: bool,
    require_reports: bool,
    repeat_index: int,
    repeat_count: int,
    repeat_seed: Any,
    repeat_group_id: str,
    condition_label: str,
    evaluation_profile: str,
    disabled_roles: Sequence[str],
    mechanism_switches: Mapping[str, Any],
    wave_id: str | None,
) -> Path:
    config_dir = history_snapshot_path.parent / "primary_worker_configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_name = (
        f"{job_index:04d}-"
        f"{_worker_config_token(condition_label, fallback='condition')}-"
        f"{_worker_config_token(task_id, fallback='task')}-"
        f"repeat-{repeat_index:02d}.yaml"
    )
    config_path = config_dir / config_name
    rendered_config = {
        "task_id": str(task_id).strip(),
        "spec_path": spec_path.resolve().as_posix(),
        "artifact_root": artifact_root.resolve().as_posix(),
        "db_path": db_path.resolve().as_posix(),
        "dry_run": bool(dry_run),
        "require_reports": bool(require_reports),
        "repeat_index": int(repeat_index),
        "repeat_count": int(repeat_count),
        "repeat_seed": repeat_seed,
        "repeat_group_id": str(repeat_group_id).strip() or None,
        "condition_label": str(condition_label).strip() or "spec2vision",
        "evaluation_profile": str(evaluation_profile).strip() or "standard",
        "disabled_roles": [
            str(role).strip().lower() for role in disabled_roles if str(role).strip()
        ],
        "history_snapshot_path": history_snapshot_path.resolve().as_posix(),
        "mechanism_switches": {
            "compatibility_scaffold_enabled": bool(
                mechanism_switches.get("compatibility_scaffold_enabled", True)
            ),
            "generator_static_preflight_enabled": bool(
                mechanism_switches.get("generator_static_preflight_enabled", True)
            ),
            "architect_contract_guidance_enabled": bool(
                mechanism_switches.get("architect_contract_guidance_enabled", True)
            ),
            "structural_repair_enabled": bool(
                mechanism_switches.get("structural_repair_enabled", True)
            ),
            "history_context_enabled": bool(
                mechanism_switches.get("history_context_enabled", True)
            ),
        },
        "wave_id": None if wave_id is None else str(wave_id).strip() or None,
    }
    # AI-ANCHOR: phase2-paper-primary-worker-config: frozen-history primary jobs
    # persist one deterministic per-run worker config so the subprocess contract
    # stays explicit, debuggable, and independent from ad-hoc argv assembly.
    config_path.write_text(
        yaml.safe_dump(rendered_config, sort_keys=True),
        encoding="utf-8",
        newline="\n",
    )
    if not config_path.exists() or config_path.stat().st_size <= 0:
        raise RuntimeError(
            "primary worker config materialization failed for "
            f"{condition_label}:{task_id} repeat={repeat_index} seed={repeat_seed}; "
            f"expected config at {config_path.as_posix()}"
        )
    LOGGER.debug(
        "materialized primary worker config for %s:%s repeat=%s seed=%s at %s",
        condition_label,
        task_id,
        repeat_index,
        repeat_seed,
        config_path.as_posix(),
    )
    return config_path


def _run_python_script(
    *,
    script_path: Path,
    args: Sequence[str],
) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(script_path), *[str(item) for item in args]]
    return subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )


def _parse_json_object_stdout(
    *,
    stdout: str,
    context: str,
) -> dict[str, Any]:
    payload = stdout.strip()
    if not payload:
        raise RuntimeError(f"{context} returned empty stdout")
    parsed = json.loads(payload)
    if not isinstance(parsed, Mapping):
        raise RuntimeError(f"{context} must return a JSON object")
    return {str(key): parsed[key] for key in sorted(parsed)}


class _RunProgressReporter:
    def __init__(
        self,
        *,
        total_runs: int,
        stream: TextIO | None = None,
        label: str = "paper experiment progress",
    ) -> None:
        self.total_runs = max(0, int(total_runs))
        self.completed_runs = 0
        self.stream = sys.stderr if stream is None else stream
        self.label = str(label).strip() or "paper experiment progress"
        self._interactive = bool(getattr(self.stream, "isatty", lambda: False)())
        self._last_render_length = 0
        self._closed = False
        if self.total_runs > 0:
            self._emit(phase="planned", latest=None)

    def advance(self, *, phase: str, row: Mapping[str, Any]) -> None:
        if self.total_runs <= 0 or self._closed:
            return
        self.completed_runs = min(self.total_runs, self.completed_runs + 1)
        latest = {
            "condition_label": str(row.get("condition_label", "")).strip() or "unknown",
            "task_id": str(row.get("task_id", "")).strip() or "unknown",
            "repeat_index": int(row.get("repeat_index", 0) or 0),
            "run_id": str(row.get("run_id", "")).strip() or None,
        }
        self._emit(phase=phase, latest=latest)

    def fail(self, *, reason: str) -> None:
        if self.total_runs <= 0 or self._closed:
            return
        message = (
            f"{self.label}: aborted at {self.completed_runs}/{self.total_runs} runs"
        )
        normalized_reason = str(reason).strip()
        if normalized_reason:
            message += f" | reason={normalized_reason}"
        self._write(message, final=True)
        self._closed = True

    def close(self) -> None:
        if self.total_runs <= 0 or self._closed:
            return
        self._write("", final=True)
        self._closed = True

    def _emit(
        self,
        *,
        phase: str,
        latest: Mapping[str, Any] | None,
    ) -> None:
        ratio = (
            float(self.completed_runs) / float(self.total_runs)
            if self.total_runs > 0
            else 0.0
        )
        filled = min(24, max(0, int(round(ratio * 24))))
        bar = f"{'#' * filled}{'-' * (24 - filled)}"
        message = (
            f"{self.label}: [{bar}] {self.completed_runs}/{self.total_runs} "
            f"runs completed ({ratio * 100.0:.1f}%)"
        )
        normalized_phase = str(phase).strip()
        if normalized_phase:
            message += f" | phase={normalized_phase}"
        if latest:
            message += (
                " | latest="
                f"{str(latest.get('condition_label', 'unknown'))}:"
                f"{str(latest.get('task_id', 'unknown'))}:"
                f"r{int(latest.get('repeat_index', 0) or 0)}"
            )
        self._write(message, final=False)

    def _write(self, message: str, *, final: bool) -> None:
        if self._interactive:
            rendered = message.ljust(self._last_render_length)
            if message:
                self.stream.write(f"\r{rendered}")
                self._last_render_length = max(self._last_render_length, len(message))
            if final:
                self.stream.write("\n")
        else:
            if message:
                self.stream.write(f"{message}\n")
        self.stream.flush()


def _execute_indexed_jobs(
    *,
    jobs: Sequence[dict[str, Any]],
    max_workers: int,
    on_result: Callable[[Any], None] | None = None,
) -> list[Any]:
    if not jobs:
        return []
    if max_workers <= 1 or len(jobs) <= 1:
        ordered_results: list[Any] = []
        for job in jobs:
            result = job["callable"]()
            if on_result is not None:
                on_result(result)
            ordered_results.append(result)
        return ordered_results
    ordered_results: list[Any] = [None] * len(jobs)
    with ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="paper-experiment",
    ) as executor:
        future_to_job = {executor.submit(job["callable"]): job for job in jobs}
        try:
            for future in as_completed(future_to_job):
                job = future_to_job[future]
                result = future.result()
                ordered_results[int(job["index"])] = result
                if on_result is not None:
                    on_result(result)
        except Exception:
            for future in future_to_job:
                future.cancel()
            raise
    return ordered_results


def _baseline_extra_args(*, execution: Mapping[str, Any], runner: str) -> list[str]:
    overrides = _as_mapping(execution.get("baseline_runner_args"))
    runner_payload = _as_mapping(overrides.get(runner))
    forwarded: list[str] = []
    # AI-ANCHOR: phase2-paper-experiment-baseline-args: deterministic forwarding of frozen baseline budgets keeps comparisons reproducible and auditable.
    for key in sorted(runner_payload):
        cli_key = f"--{str(key).strip().replace('_', '-')}"
        value = runner_payload.get(key)
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                forwarded.append(cli_key)
            continue
        if isinstance(value, list):
            for item in value:
                forwarded.extend([cli_key, str(item)])
            continue
        forwarded.extend([cli_key, str(value)])
    return forwarded


def _extract_run_id(stdout: str) -> str | None:
    match = re.search(r"run_id=([A-Za-z0-9-]+)", stdout)
    if match is None:
        return None
    return str(match.group(1))


def _load_catalog(catalog_path: Path) -> dict[str, dict[str, Any]]:
    payload = yaml.safe_load(catalog_path.read_text(encoding="utf-8")) or {}
    tasks = _as_list(_as_mapping(payload).get("tasks"))
    by_id: dict[str, dict[str, Any]] = {}
    for item in tasks:
        if not isinstance(item, Mapping):
            continue
        task_id = str(item.get("id", "")).strip()
        if not task_id:
            continue
        by_id[task_id] = dict(item)
    return by_id


def _task_spec_payloads_from_catalog(
    *,
    root: Path,
    config: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    task_config = _as_mapping(config.get("tasks"))
    catalog_hint = str(task_config.get("source_catalog", "")).strip()
    if not catalog_hint:
        return {}
    catalog_path = _resolve_path(root, catalog_hint)
    if not catalog_path.exists():
        return {}
    catalog = _load_catalog(catalog_path)
    specs: dict[str, dict[str, Any]] = {}
    for task_id, entry in sorted(catalog.items()):
        spec_hint = str(_as_mapping(entry).get("spec_path", "")).strip()
        if not spec_hint:
            slug = str(_as_mapping(entry).get("slug", task_id)).strip() or task_id
            spec_hint = f"specs/tasks/paper/{slug}/spec.yaml"
        spec_path = _resolve_path(root, spec_hint)
        if not spec_path.exists():
            continue
        payload = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
        if isinstance(payload, Mapping):
            specs[task_id] = dict(payload)
    return specs


def _index_run_dirs(runs_root: Path) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    if not runs_root.exists():
        return indexed
    for candidate in sorted(path for path in runs_root.rglob("*") if path.is_dir()):
        name = candidate.name
        if not (name.startswith("run-") or name.startswith("baseline-")):
            continue
        if not any(
            (
                (candidate / "manifest.json").exists(),
                (candidate / "run.json").exists(),
                (candidate / "run_outcome.json").exists(),
                (candidate / "failure_summary.json").exists(),
            )
        ):
            continue
        indexed[name] = candidate
    return indexed


def _load_shallow_contract_evaluator() -> Any:
    try:
        from shallow_contract import evaluate_shallow_contract

        return evaluate_shallow_contract
    except ModuleNotFoundError:
        module_path = Path(__file__).resolve().with_name("shallow_contract.py")
        spec = importlib.util.spec_from_file_location(
            "spec2vision_shallow_contract_module",
            module_path,
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"unable to load shallow contract module: {module_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.evaluate_shallow_contract


def _run_shallow_contract_checks(
    *,
    root: Path,
    config: Mapping[str, Any],
    runs_root: Path,
    primary_runs: Sequence[Mapping[str, Any]],
    baseline_runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    evaluator = _load_shallow_contract_evaluator()
    spec_payloads = _task_spec_payloads_from_catalog(root=root, config=config)
    indexed_run_dirs = _index_run_dirs(runs_root)
    target_rows = [
        *[
            {
                "run_id": str(item.get("run_id", "")).strip(),
                "task_id": str(item.get("task_id", "")).strip(),
                "condition_label": str(item.get("condition_label", "")).strip()
                or "spec2vision",
            }
            for item in primary_runs
            if str(item.get("run_id", "")).strip()
        ],
        *[
            {
                "run_id": str(item.get("run_id", "")).strip(),
                "task_id": str(item.get("task_id", "")).strip(),
                "condition_label": str(item.get("condition_label", "")).strip()
                or _baseline_condition_label(str(item.get("runner", ""))),
            }
            for item in baseline_runs
            if str(item.get("run_id", "")).strip()
        ],
    ]
    reports: list[dict[str, Any]] = []
    for row in target_rows:
        run_id = str(row["run_id"])
        run_dir = indexed_run_dirs.get(run_id)
        if run_dir is None:
            reports.append(
                {
                    "run_id": run_id,
                    "task_id": str(row["task_id"]),
                    "condition_label": str(row["condition_label"]),
                    "bundle_found": False,
                    "report_path": "",
                    "applicable": False,
                    "passed": False,
                    "finding_codes": ["SHALLOW_CONTRACT_RUN_BUNDLE_MISSING"],
                }
            )
            continue
        task_id = str(row["task_id"])
        task_spec = _as_mapping(spec_payloads.get(task_id))
        report = evaluator(
            run_dir=run_dir,
            task_spec=task_spec,
        )
        report_path = run_dir / "shallow_contract_report.json"
        report_path.write_text(
            json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        reports.append(
            {
                "run_id": run_id,
                "task_id": task_id,
                "condition_label": str(row["condition_label"]),
                "bundle_found": True,
                "report_path": report_path.as_posix(),
                "applicable": bool(report.get("applicable")),
                "passed": bool(report.get("passed")),
                "finding_codes": [
                    str(_as_mapping(item).get("code", "")).strip()
                    for item in _as_list(report.get("findings"))
                    if str(_as_mapping(item).get("code", "")).strip()
                ],
            }
        )

    by_condition: dict[str, dict[str, Any]] = {}
    for row in reports:
        condition = str(row.get("condition_label", "")).strip() or "unknown"
        bucket = by_condition.setdefault(
            condition,
            {
                "run_count": 0,
                "bundle_found_count": 0,
                "applicable_count": 0,
                "passed_count": 0,
            },
        )
        bucket["run_count"] += 1
        if bool(row.get("bundle_found")):
            bucket["bundle_found_count"] += 1
        if bool(row.get("applicable")):
            bucket["applicable_count"] += 1
            if bool(row.get("passed")):
                bucket["passed_count"] += 1

    return {
        "run_count": len(reports),
        "bundle_found_count": sum(
            1 for row in reports if bool(row.get("bundle_found"))
        ),
        "applicable_count": sum(1 for row in reports if bool(row.get("applicable"))),
        "passed_count": sum(1 for row in reports if bool(row.get("passed"))),
        "by_condition": by_condition,
        "runs": reports,
    }


def _resolve_task_ids(
    *,
    task_config: Mapping[str, Any],
    catalog: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    configured_ids = [
        str(item).strip() for item in _as_list(task_config.get("task_ids"))
    ]
    if configured_ids:
        selected_ids = [task_id for task_id in configured_ids if task_id in catalog]
    else:
        selected_ids = [str(task_id) for task_id in catalog.keys()]

    subset_raw = _as_list(task_config.get("task_subset"))
    subset_ids = [str(item).strip() for item in subset_raw if str(item).strip()]
    if subset_ids:
        subset_set = set(subset_ids)
        selected_ids = [task_id for task_id in selected_ids if task_id in subset_set]

    groups_map = _as_mapping(task_config.get("task_groups"))
    selected_group_names_raw = task_config.get("task_group")
    selected_group_names: list[str] = []
    if isinstance(selected_group_names_raw, str):
        normalized = selected_group_names_raw.strip()
        if normalized:
            selected_group_names = [normalized]
    elif isinstance(selected_group_names_raw, list):
        selected_group_names = [
            str(item).strip() for item in selected_group_names_raw if str(item).strip()
        ]
    if selected_group_names:
        group_task_ids: list[str] = []
        # AI-ANCHOR: phase2-paper-experiment-task-groups: group selection is
        # explicit, deterministic, and applied as a filter over configured task
        # ids so scaled reruns stay reproducible and pairing-compatible.
        for group_name in selected_group_names:
            for task_id in _as_list(groups_map.get(group_name)):
                normalized_id = str(task_id).strip()
                if normalized_id and normalized_id not in group_task_ids:
                    group_task_ids.append(normalized_id)
        group_task_set = set(group_task_ids)
        selected_ids = [
            task_id for task_id in selected_ids if task_id in group_task_set
        ]

    return selected_ids


def _prepare_pinned_datasets(
    *,
    root: Path,
    manifest_path: Path,
    dataset_root: Path | None,
) -> dict[str, Any]:
    script_path = (
        root / "tooling" / "scripts" / "spec2vision" / "fetch_pinned_datasets.py"
    )
    args = ["--manifest", str(manifest_path)]
    if dataset_root is not None:
        args.extend(["--dataset-root", str(dataset_root)])
    completed = _run_python_script(
        script_path=script_path,
        args=args,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "dataset preparation failed:\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    payload = completed.stdout.strip()
    if not payload:
        return {}
    return json.loads(payload)


def _resolve_primary_execution_plan(
    *,
    root: Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    task_config = _as_mapping(config.get("tasks"))
    execution = _as_mapping(config.get("execution"))
    primary_mode = _as_mapping(execution.get("primary_mode"))
    primary_conditions = _resolve_primary_conditions(execution)

    catalog_path = _resolve_path(root, str(task_config.get("source_catalog", "")))
    if not catalog_path.exists():
        raise FileNotFoundError(f"task catalog not found: {catalog_path}")
    catalog = _load_catalog(catalog_path)

    selected_ids = _resolve_task_ids(task_config=task_config, catalog=catalog)
    if not selected_ids:
        raise ValueError(
            "no configured task_ids matched catalog entries after selection filters"
        )
    task_limit = int(primary_mode.get("task_limit", len(selected_ids)))
    if task_limit > 0:
        selected_ids = selected_ids[:task_limit]

    return {
        "catalog": catalog,
        "catalog_path": catalog_path,
        "execution": execution,
        "primary_mode": primary_mode,
        "primary_conditions": primary_conditions,
        "selected_ids": selected_ids,
        "repeat_plan": _resolve_repeat_plan(
            execution=execution,
            condition="primary",
        ),
    }


def _primary_condition_task_ids(
    *,
    condition: Mapping[str, Any],
    primary_mode: Mapping[str, Any],
    selected_ids: Sequence[str],
) -> list[str]:
    condition_task_limit = int(
        condition.get("task_limit", primary_mode.get("task_limit", len(selected_ids)))
    )
    condition_task_ids = [str(item) for item in selected_ids]
    if condition_task_limit > 0:
        condition_task_ids = condition_task_ids[:condition_task_limit]
    return condition_task_ids


def _planned_primary_scope(
    *,
    root: Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    execution_plan = _resolve_primary_execution_plan(root=root, config=config)
    primary_mode = _as_mapping(execution_plan.get("primary_mode"))
    primary_conditions = _as_list(execution_plan.get("primary_conditions"))
    selected_ids = [str(item) for item in _as_list(execution_plan.get("selected_ids"))]
    repeat_plan = _as_list(execution_plan.get("repeat_plan"))
    task_ids: list[str] = []
    seen: set[str] = set()
    run_count = 0
    # AI-ANCHOR: phase2-paper-experiment-progress-plan: derive the exact
    # primary-condition task scope from the same manifest/task-limit logic used
    # at execution time so progress totals stay aligned with planned runs.
    for raw_condition in primary_conditions:
        condition = _as_mapping(raw_condition)
        condition_task_ids = _primary_condition_task_ids(
            condition=condition,
            primary_mode=primary_mode,
            selected_ids=selected_ids,
        )
        run_count += len(condition_task_ids) * len(repeat_plan)
        for task_id in condition_task_ids:
            if task_id in seen:
                continue
            seen.add(task_id)
            task_ids.append(task_id)
    return {
        "task_ids": task_ids,
        "run_count": run_count,
    }


def _planned_baseline_run_count(
    *,
    config: Mapping[str, Any],
    task_ids: Sequence[str],
) -> int:
    execution = _as_mapping(config.get("execution"))
    baseline_runners = [
        str(item).strip()
        for item in _as_list(execution.get("baseline_runners"))
        if str(item).strip()
    ]
    if not task_ids or not baseline_runners:
        return 0
    run_count = 0
    for runner in baseline_runners:
        repeat_plan = _resolve_repeat_plan(
            execution=execution,
            condition="baseline",
            runner=runner,
        )
        run_count += len(task_ids) * len(repeat_plan)
    return run_count


def _mutable_config_copy(config: Mapping[str, Any]) -> dict[str, Any]:
    try:
        rendered = json.loads(json.dumps(dict(config)))
    except Exception:  # noqa: BLE001
        rendered = dict(config)
    return rendered if isinstance(rendered, dict) else dict(config)


def _apply_execution_overrides(
    *,
    config: Mapping[str, Any],
    repeat_count: int | None,
    primary_repeat_count: int | None,
    baseline_repeat_count: int | None,
    task_subset: Sequence[str] | None,
    task_groups: Sequence[str] | None,
    task_ids: Sequence[str] | None,
) -> dict[str, Any]:
    patched = _mutable_config_copy(config)
    execution = dict(_as_mapping(patched.get("execution")))
    task_config = dict(_as_mapping(patched.get("tasks")))
    repeats = dict(_as_mapping(execution.get("repeats")))
    if repeat_count is not None:
        execution["repeat_count"] = int(repeat_count)
        repeats["default"] = int(repeat_count)
    if primary_repeat_count is not None:
        execution["primary_repeat_count"] = int(primary_repeat_count)
        repeats["primary"] = int(primary_repeat_count)
    if baseline_repeat_count is not None:
        execution["baseline_repeat_count"] = int(baseline_repeat_count)
        repeats["baselines"] = int(baseline_repeat_count)
    if repeats:
        execution["repeats"] = repeats
    if task_subset:
        task_config["task_subset"] = [
            str(item).strip() for item in task_subset if str(item).strip()
        ]
    if task_groups:
        task_config["task_group"] = [
            str(item).strip() for item in task_groups if str(item).strip()
        ]
    if task_ids:
        task_config["task_ids"] = [
            str(item).strip() for item in task_ids if str(item).strip()
        ]
    patched["execution"] = execution
    patched["tasks"] = task_config
    return patched


def _freeze_wave_history_snapshot(
    *,
    artifact_root: Path,
    db_path: Path,
    experiment_id: str,
    reset_store: bool,
) -> dict[str, Any]:
    from spec2vision_api.services.orchestration_service import OrchestrationService

    service = OrchestrationService(db_path=db_path, artifact_root=artifact_root)
    if reset_store:
        service.reset()
    snapshot_payload = service.build_history_snapshot()
    wave_id = f"{experiment_id}-{_utc_now_compact()}-{uuid4().hex[:6].lower()}"
    snapshot_dir = artifact_root / "experiment_waves" / wave_id
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_dir / "history_snapshot.json"
    snapshot_ref = snapshot_path.resolve().as_posix()
    rendered_payload = {
        **snapshot_payload,
        "experiment_id": experiment_id,
        "wave_id": wave_id,
        "snapshot_ref": snapshot_ref,
        "reset_store_applied": bool(reset_store),
    }
    # AI-ANCHOR: phase2-paper-experiment-frozen-history: write one immutable
    # pre-wave history artifact so paper-safe workers never consult sibling
    # in-wave outputs through the live run store.
    snapshot_path.write_text(
        json.dumps(rendered_payload, ensure_ascii=True, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        "enabled": True,
        "mode": "frozen_wave_snapshot",
        "wave_id": wave_id,
        "snapshot_path": snapshot_path.as_posix(),
        "snapshot_ref": snapshot_ref,
        "history_limit": int(rendered_payload.get("history_limit", 10) or 10),
        "run_history_count": len(_as_list(rendered_payload.get("run_history"))),
        "failure_pattern_count": len(
            _as_list(rendered_payload.get("failure_patterns"))
        ),
        "reset_store_applied": bool(reset_store),
    }


def _create_primary_runs(
    *,
    root: Path,
    experiment_id: str,
    config: Mapping[str, Any],
    artifact_root: Path,
    db_path: Path,
    reset_store: bool,
    max_workers: int,
    history_snapshot_path: Path | None = None,
    wave_id: str | None = None,
    progress_reporter: _RunProgressReporter | None = None,
) -> list[dict[str, Any]]:
    execution_plan = _resolve_primary_execution_plan(root=root, config=config)
    catalog = {
        str(key): value
        for key, value in _as_mapping(execution_plan.get("catalog")).items()
    }
    primary_mode = _as_mapping(execution_plan.get("primary_mode"))
    primary_conditions = _as_list(execution_plan.get("primary_conditions"))
    selected_ids = [str(item) for item in _as_list(execution_plan.get("selected_ids"))]
    repeat_plan = _as_list(execution_plan.get("repeat_plan"))

    if history_snapshot_path is None:
        from spec2vision_api.services.orchestration_service import OrchestrationService

        service = OrchestrationService(db_path=db_path, artifact_root=artifact_root)
        if reset_store:
            service.reset()

        rows: list[dict[str, Any]] = []
        for raw_condition in primary_conditions:
            condition = _as_mapping(raw_condition)
            dry_run = bool(condition.get("dry", primary_mode.get("dry", False)))
            require_reports = bool(
                condition.get(
                    "require_reports",
                    primary_mode.get("require_reports", False),
                )
            )
            primary_condition_label = (
                str(condition.get("condition_label", "")).strip() or "spec2vision"
            )
            disabled_roles = [
                str(role).strip().lower()
                for role in _as_list(condition.get("disabled_roles"))
                if str(role).strip()
            ]
            mechanism_switches = _primary_mechanism_switches(condition)
            primary_evaluation_profile = _primary_evaluation_profile(
                condition=condition,
                primary_mode=primary_mode,
            )
            condition_task_ids = _primary_condition_task_ids(
                condition=condition,
                primary_mode=primary_mode,
                selected_ids=selected_ids,
            )
            for task_id in condition_task_ids:
                entry = _as_mapping(catalog.get(task_id))
                spec_hint = str(entry.get("spec_path", "")).strip()
                if not spec_hint:
                    slug = str(entry.get("slug", task_id)).strip()
                    spec_hint = f"specs/tasks/paper/{slug}/spec.yaml"
                spec_path = _resolve_path(root, spec_hint)
                if not spec_path.exists():
                    raise FileNotFoundError(
                        f"spec not found for {task_id}: {spec_path}"
                    )
                spec_payload = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
                if not isinstance(spec_payload, Mapping):
                    raise ValueError(f"spec must be mapping: {spec_path}")
                repeat_group_id = f"{experiment_id}:{primary_condition_label}:{task_id}"
                for repeat in repeat_plan:
                    run = service.create_run(
                        task_id=task_id,
                        spec=dict(spec_payload),
                        spec_text=None,
                        source_format="auto",
                        dry_run=dry_run,
                        repeat_index=int(repeat["repeat_index"]),
                        repeat_count=int(repeat["repeat_count"]),
                        repeat_seed=repeat.get("repeat_seed"),
                        repeat_group_id=repeat_group_id,
                        condition_label=primary_condition_label,
                        disabled_roles=disabled_roles,
                        mechanism_switches=mechanism_switches,
                        evaluation_profile=primary_evaluation_profile,
                        wave_id=wave_id,
                    )
                    if require_reports and (
                        run.verification_report is None or run.evaluation_report is None
                    ):
                        raise RuntimeError(
                            f"required reports missing for run {run.run_id}"
                        )
                    rows.append(
                        {
                            "task_id": task_id,
                            "run_id": run.run_id,
                            "status": run.status.value,
                            "artifact_count": len(run.artifacts),
                            "finding_count": len(run.validation_findings),
                            "condition_label": primary_condition_label,
                            "disabled_roles": list(disabled_roles),
                            "repeat_index": int(repeat["repeat_index"]),
                            "repeat_count": int(repeat["repeat_count"]),
                            "repeat_seed": repeat.get("repeat_seed"),
                            "repeat_group_id": repeat_group_id,
                            "mechanism_switches": dict(mechanism_switches),
                            "evaluation_profile": primary_evaluation_profile,
                            "wave_id": wave_id,
                        }
                    )
                    if progress_reporter is not None:
                        progress_reporter.advance(
                            phase="primary",
                            row=rows[-1],
                        )
        return rows

    worker_script = _primary_worker_script(root)
    if not worker_script.exists():
        raise FileNotFoundError(f"primary worker script not found: {worker_script}")

    jobs: list[dict[str, Any]] = []
    job_index = 0
    for raw_condition in primary_conditions:
        condition = _as_mapping(raw_condition)
        dry_run = bool(condition.get("dry", primary_mode.get("dry", False)))
        require_reports = bool(
            condition.get(
                "require_reports",
                primary_mode.get("require_reports", False),
            )
        )
        primary_condition_label = (
            str(condition.get("condition_label", "")).strip() or "spec2vision"
        )
        disabled_roles = [
            str(role).strip().lower()
            for role in _as_list(condition.get("disabled_roles"))
            if str(role).strip()
        ]
        mechanism_switches = _primary_mechanism_switches(condition)
        primary_evaluation_profile = _primary_evaluation_profile(
            condition=condition,
            primary_mode=primary_mode,
        )
        condition_task_ids = _primary_condition_task_ids(
            condition=condition,
            primary_mode=primary_mode,
            selected_ids=selected_ids,
        )
        for task_id in condition_task_ids:
            entry = _as_mapping(catalog.get(task_id))
            spec_hint = str(entry.get("spec_path", "")).strip()
            if not spec_hint:
                slug = str(entry.get("slug", task_id)).strip()
                spec_hint = f"specs/tasks/paper/{slug}/spec.yaml"
            spec_path = _resolve_path(root, spec_hint)
            if not spec_path.exists():
                raise FileNotFoundError(f"spec not found for {task_id}: {spec_path}")
            repeat_group_id = f"{experiment_id}:{primary_condition_label}:{task_id}"
            for repeat in repeat_plan:
                repeat_index = int(repeat["repeat_index"])
                repeat_count = int(repeat["repeat_count"])
                repeat_seed = repeat.get("repeat_seed")
                worker_config_path = _materialize_primary_worker_config(
                    history_snapshot_path=history_snapshot_path,
                    job_index=job_index,
                    task_id=task_id,
                    spec_path=spec_path,
                    artifact_root=artifact_root,
                    db_path=db_path,
                    dry_run=dry_run,
                    require_reports=require_reports,
                    repeat_index=repeat_index,
                    repeat_count=repeat_count,
                    repeat_seed=repeat_seed,
                    repeat_group_id=repeat_group_id,
                    condition_label=primary_condition_label,
                    evaluation_profile=primary_evaluation_profile,
                    disabled_roles=disabled_roles,
                    mechanism_switches=mechanism_switches,
                    wave_id=wave_id,
                )
                args = ["--config", worker_config_path.as_posix()]

                def _job(
                    *,
                    task_name: str = task_id,
                    condition_name: str = primary_condition_label,
                    repeat_group: str = repeat_group_id,
                    repeat_index_value: int = repeat_index,
                    repeat_count_value: int = repeat_count,
                    repeat_seed_value: Any = repeat_seed,
                    disabled_roles_value: list[str] = list(disabled_roles),
                    mechanism_switches_value: dict[str, bool] = dict(
                        mechanism_switches
                    ),
                    evaluation_profile_value: str = primary_evaluation_profile,
                    script_args: list[str] = list(args),
                    worker_config_path_value: Path = worker_config_path,
                ) -> dict[str, Any]:
                    resolved_config = str(worker_config_path_value).strip()
                    if not resolved_config:
                        raise RuntimeError(
                            "primary worker launch missing config path for "
                            f"{condition_name}:{task_name} repeat={repeat_index_value} "
                            f"seed={repeat_seed_value}"
                        )
                    if (
                        not worker_config_path_value.exists()
                        or worker_config_path_value.stat().st_size <= 0
                    ):
                        raise RuntimeError(
                            "primary worker config missing before launch for "
                            f"{condition_name}:{task_name} repeat={repeat_index_value} "
                            f"seed={repeat_seed_value}; expected {resolved_config}"
                        )
                    command = [
                        sys.executable,
                        str(worker_script),
                        *[str(item) for item in script_args],
                    ]
                    LOGGER.debug(
                        "launching primary worker subprocess for %s:%s repeat=%s "
                        "seed=%s config=%s command=%s",
                        condition_name,
                        task_name,
                        repeat_index_value,
                        repeat_seed_value,
                        resolved_config,
                        command,
                    )
                    completed = _run_python_script(
                        script_path=worker_script,
                        args=script_args,
                    )
                    if completed.returncode != 0:
                        raise RuntimeError(
                            "primary worker failed for "
                            f"{condition_name}:{task_name}\n"
                            f"stdout:\n{completed.stdout}\n"
                            f"stderr:\n{completed.stderr}"
                        )
                    row = _parse_json_object_stdout(
                        stdout=completed.stdout,
                        context="primary worker",
                    )
                    row.update(
                        {
                            "task_id": task_name,
                            "condition_label": condition_name,
                            "disabled_roles": disabled_roles_value,
                            "repeat_index": repeat_index_value,
                            "repeat_count": repeat_count_value,
                            "repeat_seed": repeat_seed_value,
                            "repeat_group_id": repeat_group,
                            "mechanism_switches": mechanism_switches_value,
                            "evaluation_profile": evaluation_profile_value,
                            "wave_id": wave_id,
                            "parallel_workers_used": int(max_workers),
                            "parallel_execution_used": int(max_workers) > 1,
                        }
                    )
                    return row

                jobs.append({"index": job_index, "callable": _job})
                job_index += 1
    return _execute_indexed_jobs(
        jobs=jobs,
        max_workers=max_workers,
        on_result=(
            None
            if progress_reporter is None
            else lambda row: progress_reporter.advance(phase="primary", row=row)
        ),
    )


def _baseline_runner_parallel_policy(
    runner_path: Path,
    *,
    frozen_history_enabled: bool,
) -> dict[str, Any]:
    try:
        text = runner_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {
            "parallel_safe": False,
            "reason": "unable to inspect baseline runner source for shared-state access",
        }
    uses_live_history = bool(
        "_recent_run_history(" in text
        or "_recent_failure_patterns(" in text
        or "store.list_runs(" in text
    )
    if uses_live_history and frozen_history_enabled:
        if _runner_supports_history_snapshot_arg(runner_path):
            return {
                "parallel_safe": True,
                "reason": "runner consumes immutable frozen-wave history snapshot",
            }
        return {
            "parallel_safe": False,
            "reason": (
                "runner reads shared run-store history/failure patterns and does "
                "not support --history-snapshot override"
            ),
        }
    # AI-ANCHOR: phase2-paper-experiment-parallel-safety: baseline runners that
    # consult shared run-store recency context are kept serial because parallel
    # execution would change prompt context, not just timing.
    if uses_live_history:
        return {
            "parallel_safe": False,
            "reason": "runner reads shared run-store history/failure patterns",
        }
    return {
        "parallel_safe": True,
        "reason": "runner is isolated to per-run subprocess state and unique run bundles",
    }


def _run_baselines(
    *,
    root: Path,
    experiment_id: str,
    config: Mapping[str, Any],
    task_ids: Sequence[str],
    artifact_root: Path,
    db_path: Path,
    max_workers: int,
    history_snapshot_path: Path | None = None,
    progress_reporter: _RunProgressReporter | None = None,
) -> list[dict[str, Any]]:
    execution = _as_mapping(config.get("execution"))
    baseline_runners = [
        str(item) for item in _as_list(execution.get("baseline_runners"))
    ]
    rows: list[dict[str, Any]] = []
    # AI-ANCHOR: phase2-paper-experiment: baseline execution order is stable by
    # manifest runner order, then by primary run task order.
    for runner in baseline_runners:
        runner_path = _resolve_path(root, runner)
        if not runner_path.exists():
            raise FileNotFoundError(f"baseline runner not found: {runner_path}")
        condition_label = _baseline_condition_label(runner)
        extra_args = _baseline_extra_args(execution=execution, runner=runner)
        repeat_plan = _resolve_repeat_plan(
            execution=execution,
            condition="baseline",
            runner=runner,
        )
        supports_repeat_args = _runner_supports_repeat_args(runner_path)
        supports_history_snapshot = _runner_supports_history_snapshot_arg(runner_path)
        parallel_policy = _baseline_runner_parallel_policy(
            runner_path,
            frozen_history_enabled=history_snapshot_path is not None,
        )
        runner_parallel_workers = (
            max_workers if bool(parallel_policy.get("parallel_safe")) else 1
        )
        jobs: list[dict[str, Any]] = []
        job_index = 0
        for task_id in task_ids:
            repeat_group_id = f"{experiment_id}:{condition_label}:{task_id}"
            for repeat in repeat_plan:
                repeat_index = int(repeat["repeat_index"])
                repeat_count = int(repeat["repeat_count"])
                repeat_seed = repeat.get("repeat_seed")
                args = [
                    "--task-id",
                    task_id,
                    "--db-path",
                    str(db_path),
                    "--artifact-root",
                    str(artifact_root),
                ]
                if supports_repeat_args:
                    args.extend(
                        [
                            "--repeat-index",
                            str(repeat_index),
                            "--repeat-count",
                            str(repeat_count),
                            "--repeat-group-id",
                            repeat_group_id,
                        ]
                    )
                    if repeat_seed is not None:
                        args.extend(["--repeat-seed", str(repeat_seed)])
                if history_snapshot_path is not None and supports_history_snapshot:
                    args.extend(["--history-snapshot", str(history_snapshot_path)])
                args.extend(extra_args)

                def _job(
                    *,
                    runner_name: str = runner,
                    task_name: str = task_id,
                    condition_name: str = condition_label,
                    repeat_group: str = repeat_group_id,
                    repeat_index_value: int = repeat_index,
                    repeat_count_value: int = repeat_count,
                    repeat_seed_value: Any = repeat_seed,
                    forwarded_extra_args: list[str] = list(extra_args),
                    forwarded_repeat_args: bool = supports_repeat_args,
                    script_path: Path = runner_path,
                    script_args: list[str] = list(args),
                ) -> dict[str, Any]:
                    completed = _run_python_script(
                        script_path=script_path,
                        args=script_args,
                    )
                    if completed.returncode != 0:
                        raise RuntimeError(
                            f"baseline runner failed for task {task_name}: {runner_name}\n"
                            f"stdout:\n{completed.stdout}\n"
                            f"stderr:\n{completed.stderr}"
                        )
                    return {
                        "runner": runner_name,
                        "condition_label": condition_name,
                        "task_id": task_name,
                        "run_id": _extract_run_id(completed.stdout),
                        "stdout": completed.stdout.strip(),
                        "repeat_index": repeat_index_value,
                        "repeat_count": repeat_count_value,
                        "repeat_seed": repeat_seed_value,
                        "repeat_group_id": repeat_group,
                        "repeat_args_forwarded": forwarded_repeat_args,
                        "history_snapshot_forwarded": bool(
                            history_snapshot_path is not None
                            and supports_history_snapshot
                        ),
                        "extra_args_forwarded": forwarded_extra_args,
                        "parallel_workers_used": runner_parallel_workers,
                        "parallel_execution_used": runner_parallel_workers > 1,
                    }

                jobs.append({"index": job_index, "callable": _job})
                job_index += 1
        rows.extend(
            _execute_indexed_jobs(
                jobs=jobs,
                max_workers=runner_parallel_workers,
                on_result=(
                    None
                    if progress_reporter is None
                    else lambda row: progress_reporter.advance(
                        phase="baseline",
                        row=row,
                    )
                ),
            )
        )
    return rows


def _parallelism_summary(
    *,
    root: Path,
    config: Mapping[str, Any],
    max_workers: int,
    max_workers_source: str,
    frozen_history: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    execution = _as_mapping(config.get("execution"))
    baseline_runners = [
        str(item) for item in _as_list(execution.get("baseline_runners"))
    ]
    baseline_rows: list[dict[str, Any]] = []
    frozen_history_payload = _as_mapping(frozen_history)
    frozen_history_enabled = bool(frozen_history_payload.get("enabled"))
    for runner in baseline_runners:
        runner_path = _resolve_path(root, runner)
        policy = _baseline_runner_parallel_policy(
            runner_path,
            frozen_history_enabled=frozen_history_enabled,
        )
        baseline_rows.append(
            {
                "runner": runner,
                "condition_label": _baseline_condition_label(runner),
                "parallel_safe": bool(policy.get("parallel_safe")),
                "reason": str(policy.get("reason", "")),
            }
        )
    return {
        "max_workers": int(max_workers),
        "max_workers_source": max_workers_source,
        "frozen_history": (
            {}
            if not frozen_history_enabled
            else {
                str(key): frozen_history_payload[key]
                for key in sorted(frozen_history_payload)
            }
        ),
        "primary_parallel_safe": bool(frozen_history_enabled),
        "primary_execution_isolation": (
            "per-run subprocess"
            if frozen_history_enabled
            else "single in-process orchestration service"
        ),
        "primary_parallel_reason": (
            "primary workers consume one immutable frozen-wave history snapshot and run in isolated subprocesses"
            if frozen_history_enabled
            else (
                "primary orchestration reads shared recent run history and failure patterns "
                "from the run store, so parallel execution would change prompt context"
            )
        ),
        "baseline_runners": baseline_rows,
    }


def _run_metrics_extractor(
    *,
    root: Path,
    config: Mapping[str, Any],
    artifact_root: Path,
    runs_root: Path | None = None,
) -> dict[str, Any]:
    analysis = _as_mapping(config.get("analysis"))
    extractor_path = _resolve_path(root, str(analysis.get("metrics_extractor", "")))
    output_path = _resolve_path(root, str(analysis.get("summary_table_output", "")))
    catalog_path = _resolve_path(
        root,
        str(_as_mapping(config.get("tasks")).get("source_catalog", "")),
    )
    annotations_path = _resolve_path(root, str(analysis.get("failure_annotations", "")))

    if not extractor_path.exists():
        raise FileNotFoundError(f"metrics extractor not found: {extractor_path}")

    completed = _run_python_script(
        script_path=extractor_path,
        args=[
            "--artifact-root",
            str(artifact_root),
            *(["--runs-root", str(runs_root)] if runs_root is not None else []),
            "--output",
            str(output_path),
            "--catalog",
            str(catalog_path),
            "--annotations",
            str(annotations_path),
        ],
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "metrics extraction failed:\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    payload = completed.stdout.strip()
    return {} if not payload else json.loads(payload)


def _collect_artifact_snapshot(artifact_root: Path) -> dict[str, Any]:
    runs_root = artifact_root / "runs"
    return _collect_artifact_snapshot_for_runs_root(runs_root)


def _collect_artifact_snapshot_for_runs_root(runs_root: Path) -> dict[str, Any]:
    if not runs_root.exists():
        return {"run_count": 0, "run_ids": []}
    run_ids: list[str] = []
    for run_dir in sorted(path for path in runs_root.rglob("*") if path.is_dir()):
        if not (run_dir / "manifest.json").exists():
            continue
        run_ids.append(run_dir.name)
    return {"run_count": len(run_ids), "run_ids": run_ids}


def _group_command_runs(
    *,
    artifact_root: Path,
    db_path: Path,
    run_ids: Sequence[str],
    task_count: int,
    command_name: str,
) -> dict[str, Any] | None:
    unique_ids: list[str] = []
    seen: set[str] = set()
    for item in run_ids:
        normalized = str(item).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        unique_ids.append(normalized)
    if len(unique_ids) < 2 or task_count < 2:
        return None

    from spec2vision_api.services.run_store import RunStore

    group_id = f"command-{command_name}-{_utc_now_compact()}-{uuid4().hex[:6].lower()}"
    store = RunStore(db_path=db_path, artifact_root=artifact_root)
    # AI-ANCHOR: phase2-paper-experiment-run-grouping: multi-task command runs are
    # grouped under one runs/<command-*> folder for command-level traceability.
    group_dir = store.group_runs(
        unique_ids,
        group_id=group_id,
        metadata={
            "command_name": command_name,
            "task_count": task_count,
            "run_count": len(unique_ids),
        },
    )
    if group_dir is None:
        return None
    return {
        "group_id": group_id,
        "relative_path": group_dir.relative_to(artifact_root).as_posix(),
        "run_ids": unique_ids,
    }


def _run_report_generator(
    *,
    root: Path,
    config: Mapping[str, Any],
    config_path: Path,
    artifact_root: Path,
    run_summary_path: Path,
    runs_root: Path | None = None,
) -> dict[str, Any] | None:
    analysis = _as_mapping(config.get("analysis"))
    report_generator_hint = str(analysis.get("report_generator", "")).strip()
    if not report_generator_hint:
        return None

    # AI-ANCHOR: phase2-paper-experiment-report-hook: optional report generator
    # runs after summary persistence so markdown/json snapshots always align with
    # the current artifact-root state.
    report_generator_path = _resolve_path(root, report_generator_hint)
    if not report_generator_path.exists():
        raise FileNotFoundError(f"report generator not found: {report_generator_path}")
    report_markdown_output = _resolve_path(
        root,
        str(
            analysis.get(
                "report_markdown_output",
                "docs/spec2vision/phase2_paper_experiment_report.md",
            )
        ),
    )
    report_json_output = _resolve_path(
        root,
        str(
            analysis.get(
                "report_json_output",
                "research/cv-bench/experiments/paper_experiment_report.json",
            )
        ),
    )
    stale_summary_path = _resolve_path(
        root,
        str(
            analysis.get(
                "stale_summary_input",
                "research/cv-bench/experiments/paper_experiment_run_summary.json",
            )
        ),
    )
    completed = _run_python_script(
        script_path=report_generator_path,
        args=[
            "--config",
            str(config_path),
            "--artifact-root",
            str(artifact_root),
            *(["--runs-root", str(runs_root)] if runs_root is not None else []),
            "--run-summary",
            str(run_summary_path),
            "--stale-summary",
            str(stale_summary_path),
            "--output-markdown",
            str(report_markdown_output),
            "--output-json",
            str(report_json_output),
        ],
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "report generation failed:\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    payload = completed.stdout.strip()
    if not payload:
        return {
            "report_markdown_output": report_markdown_output.as_posix(),
            "report_json_output": report_json_output.as_posix(),
        }
    parsed = json.loads(payload)
    if isinstance(parsed, Mapping):
        return dict(parsed)
    return {
        "report_markdown_output": report_markdown_output.as_posix(),
        "report_json_output": report_json_output.as_posix(),
    }


def run_paper_experiment(
    *,
    config_path: Path,
    artifact_root: Path,
    db_path: Path,
    dataset_root: Path | None,
    summary_output: Path,
    reset_store: bool,
    skip_baselines: bool,
    skip_metrics: bool,
    skip_dataset_prepare: bool,
    skip_report: bool,
    max_workers: int = 1,
    max_workers_source: str = "default",
    frozen_history_wave: bool = False,
    repeat_count_override: int | None = None,
    primary_repeat_count_override: int | None = None,
    baseline_repeat_count_override: int | None = None,
    task_subset_override: Sequence[str] | None = None,
    task_groups_override: Sequence[str] | None = None,
    task_ids_override: Sequence[str] | None = None,
    skip_shallow_contract_checks: bool = False,
) -> dict[str, Any]:
    root = Path.cwd().resolve()
    config_payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    config = _apply_execution_overrides(
        config=_as_mapping(config_payload),
        repeat_count=repeat_count_override,
        primary_repeat_count=primary_repeat_count_override,
        baseline_repeat_count=baseline_repeat_count_override,
        task_subset=task_subset_override,
        task_groups=task_groups_override,
        task_ids=task_ids_override,
    )
    experiment_id = str(config.get("experiment_id", "paper-experiment")).strip()
    try:
        planned_primary_scope = _planned_primary_scope(root=root, config=config)
    except Exception:  # noqa: BLE001
        # AI-ANCHOR: phase2-paper-experiment-progress-fallback: progress totals
        # should never become a new hard dependency; if pre-planning cannot
        # resolve the catalog/config, execution keeps its original behavior and
        # later runtime validation still raises from the actual run path.
        planned_primary_scope = {"task_ids": [], "run_count": 0}
    planned_primary_task_ids = [
        str(item) for item in _as_list(planned_primary_scope.get("task_ids"))
    ]
    planned_primary_run_count = int(planned_primary_scope.get("run_count", 0) or 0)
    planned_baseline_run_count = (
        0
        if skip_baselines
        else _planned_baseline_run_count(
            config=config,
            task_ids=planned_primary_task_ids,
        )
    )
    progress_reporter = _RunProgressReporter(
        total_runs=planned_primary_run_count + planned_baseline_run_count,
    )

    try:
        dataset_summary: dict[str, Any] | None = None
        if not skip_dataset_prepare:
            dataset_config = _as_mapping(config.get("datasets"))
            manifest_hint = str(
                dataset_config.get(
                    "pinned_manifest",
                    "platform/cv-data/manifests/paper_datasets.yaml",
                )
            )
            manifest_path = _resolve_path(root, manifest_hint)
            dataset_summary = _prepare_pinned_datasets(
                root=root,
                manifest_path=manifest_path,
                dataset_root=dataset_root,
            )

        frozen_history_summary: dict[str, Any] | None = None
        primary_reset_store = reset_store
        primary_max_workers = 1
        frozen_history_path: Path | None = None
        wave_id: str | None = None
        if frozen_history_wave:
            frozen_history_summary = _freeze_wave_history_snapshot(
                artifact_root=artifact_root,
                db_path=db_path,
                experiment_id=experiment_id,
                reset_store=reset_store,
            )
            primary_reset_store = False
            primary_max_workers = max_workers
            frozen_history_path = Path(str(frozen_history_summary["snapshot_path"]))
            wave_id = str(frozen_history_summary.get("wave_id", "")).strip() or None

        primary_runs = _create_primary_runs(
            root=root,
            experiment_id=experiment_id,
            config=config,
            artifact_root=artifact_root,
            db_path=db_path,
            reset_store=primary_reset_store,
            max_workers=primary_max_workers,
            history_snapshot_path=frozen_history_path,
            wave_id=wave_id,
            progress_reporter=progress_reporter,
        )
        executed_task_ids = list(
            dict.fromkeys(str(item["task_id"]) for item in primary_runs)
        )

        baseline_runs: list[dict[str, Any]] = []
        if not skip_baselines:
            baseline_runs = _run_baselines(
                root=root,
                experiment_id=experiment_id,
                config=config,
                task_ids=executed_task_ids,
                artifact_root=artifact_root,
                db_path=db_path,
                max_workers=max_workers,
                history_snapshot_path=frozen_history_path,
                progress_reporter=progress_reporter,
            )

        run_group = _group_command_runs(
            artifact_root=artifact_root,
            db_path=db_path,
            run_ids=[
                *[
                    str(item.get("run_id", "")).strip()
                    for item in primary_runs
                    if str(item.get("run_id", "")).strip()
                ],
                *[
                    str(item.get("run_id", "")).strip()
                    for item in baseline_runs
                    if str(item.get("run_id", "")).strip()
                ],
            ],
            task_count=len(executed_task_ids),
            command_name="paper-experiment",
        )
        scoped_runs_root = (
            artifact_root / str(run_group["relative_path"])
            if isinstance(run_group, Mapping)
            and str(run_group.get("relative_path", "")).strip()
            else artifact_root / "runs"
        )
        shallow_contract_summary: dict[str, Any] | None = None
        if not skip_shallow_contract_checks:
            shallow_contract_summary = _run_shallow_contract_checks(
                root=root,
                config=config,
                runs_root=scoped_runs_root,
                primary_runs=primary_runs,
                baseline_runs=baseline_runs,
            )

        metrics_summary: dict[str, Any] | None = None
        if not skip_metrics:
            metrics_summary = _run_metrics_extractor(
                root=root,
                config=config,
                artifact_root=artifact_root,
                runs_root=scoped_runs_root,
            )

        artifact_snapshot = _collect_artifact_snapshot_for_runs_root(scoped_runs_root)

        summary: dict[str, Any] = {
            "experiment_id": experiment_id,
            "config_path": config_path.as_posix(),
            "artifact_root": artifact_root.as_posix(),
            "db_path": db_path.as_posix(),
            "generated_at": _utc_now_iso(),
            "primary_runs": primary_runs,
            "baseline_runs": baseline_runs,
            "metrics_summary": metrics_summary,
            "dataset_prepare_summary": dataset_summary,
            "artifact_snapshot": artifact_snapshot,
            "repeat_config": _declared_repeat_config(
                _as_mapping(config.get("execution"))
            ),
            "repeat_config_declared": _declared_repeat_config(
                _as_mapping(config.get("execution"))
            ),
            "repeat_config_observed": _observed_repeat_summary(
                primary_runs=primary_runs,
                baseline_runs=baseline_runs,
            ),
            "task_scope": {
                "executed_task_ids": executed_task_ids,
                "executed_task_count": len(executed_task_ids),
                "observed_condition_task_cells": len(
                    {
                        (
                            str(item.get("condition_label", "")).strip(),
                            str(item.get("task_id", "")).strip(),
                        )
                        for item in [*primary_runs, *baseline_runs]
                        if str(item.get("task_id", "")).strip()
                        and str(item.get("condition_label", "")).strip()
                    }
                ),
                "declared_task_ids": [
                    str(item).strip()
                    for item in _as_list(
                        _as_mapping(config.get("tasks")).get("task_ids")
                    )
                    if str(item).strip()
                ],
                "task_subset": [
                    str(item).strip()
                    for item in _as_list(
                        _as_mapping(config.get("tasks")).get("task_subset")
                    )
                    if str(item).strip()
                ],
                "task_group": _as_mapping(config.get("tasks")).get("task_group"),
            },
            "execution_overrides": {
                "repeat_count_override": repeat_count_override,
                "primary_repeat_count_override": primary_repeat_count_override,
                "baseline_repeat_count_override": baseline_repeat_count_override,
                "task_subset_override": list(task_subset_override or []),
                "task_groups_override": list(task_groups_override or []),
                "task_ids_override": list(task_ids_override or []),
            },
            "shallow_contract": shallow_contract_summary,
            "frozen_history": frozen_history_summary,
            "execution_concurrency": _parallelism_summary(
                root=root,
                config=config,
                max_workers=max_workers,
                max_workers_source=max_workers_source,
                frozen_history=frozen_history_summary,
            ),
            "run_group": run_group,
            "pipeline": {
                "dataset_prepare": not skip_dataset_prepare,
                "primary_runs": True,
                "baselines": not skip_baselines,
                "metrics": not skip_metrics,
                "report": not skip_report,
            },
        }
        summary_output.parent.mkdir(parents=True, exist_ok=True)
        summary_output.write_text(
            json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        if not skip_report:
            report_summary = _run_report_generator(
                root=root,
                config=config,
                config_path=config_path,
                artifact_root=artifact_root,
                run_summary_path=summary_output,
                runs_root=scoped_runs_root,
            )
            summary["report_summary"] = report_summary
            summary_output.write_text(
                json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
                newline="\n",
            )
        progress_reporter.close()
        return summary
    except Exception as exc:
        progress_reporter.fail(reason=str(exc))
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the paper experiment pipeline from paper_experiment.yaml end-to-end."
    )
    parser.add_argument(
        "--config",
        default="research/cv-bench/experiments/paper_experiment.yaml",
        help="Paper experiment YAML configuration.",
    )
    parser.add_argument(
        "--artifact-root",
        default="artifacts/spec2vision",
        help="Artifact root used by orchestration, baselines, and metrics extraction.",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Optional run-store sqlite path (defaults to <artifact-root>/run_store.sqlite3).",
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Optional dataset root override passed to pinned dataset materializer.",
    )
    parser.add_argument(
        "--summary-output",
        default="research/cv-bench/experiments/paper_experiment_run_summary.json",
        help="Where to write experiment execution summary JSON.",
    )
    parser.add_argument(
        "--no-reset-store",
        action="store_true",
        help="Do not clear run store before primary runs.",
    )
    parser.add_argument(
        "--skip-baselines",
        action="store_true",
        help="Skip baseline runner execution.",
    )
    parser.add_argument(
        "--skip-metrics",
        action="store_true",
        help="Skip metrics extraction step.",
    )
    parser.add_argument(
        "--skip-dataset-prepare",
        action="store_true",
        help="Skip pinned dataset preparation step.",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Skip markdown/json paper report generation step.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Maximum worker count for parallel-safe paper experiment jobs.",
    )
    parser.add_argument(
        "--frozen-history-wave",
        action="store_true",
        help="Freeze one immutable pre-wave history snapshot and execute paper-safe workers against it.",
    )
    parser.add_argument(
        "--repeat-count",
        type=int,
        default=None,
        help="Optional override for global repeat count.",
    )
    parser.add_argument(
        "--primary-repeat-count",
        type=int,
        default=None,
        help="Optional override for primary condition repeat count.",
    )
    parser.add_argument(
        "--baseline-repeat-count",
        type=int,
        default=None,
        help="Optional override for baseline repeat count.",
    )
    parser.add_argument(
        "--task-id",
        action="append",
        default=[],
        help="Optional task id override (repeat flag for multiple task ids).",
    )
    parser.add_argument(
        "--task-subset",
        action="append",
        default=[],
        help="Optional task subset filter override (repeat flag for multiple ids).",
    )
    parser.add_argument(
        "--task-group",
        action="append",
        default=[],
        help="Optional task group override (repeat flag for multiple groups).",
    )
    parser.add_argument(
        "--skip-shallow-contract-checks",
        action="store_true",
        help="Skip deterministic shallow-contract checks over generated run bundles.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    artifact_root = Path(args.artifact_root)
    db_path = (
        Path(args.db_path)
        if args.db_path is not None
        else artifact_root / "run_store.sqlite3"
    )
    root = Path.cwd().resolve()
    max_workers, max_workers_source = _resolve_max_workers(
        root=root,
        cli_value=args.max_workers,
    )
    print(
        (
            "paper experiment concurrency: "
            f"max_workers={max_workers} source={max_workers_source} "
            f"frozen_history_wave={bool(args.frozen_history_wave)}"
        ),
        file=sys.stderr,
    )
    try:
        summary = run_paper_experiment(
            config_path=Path(args.config),
            artifact_root=artifact_root,
            db_path=db_path,
            dataset_root=None if args.dataset_root is None else Path(args.dataset_root),
            summary_output=Path(args.summary_output),
            reset_store=not bool(args.no_reset_store),
            skip_baselines=bool(args.skip_baselines),
            skip_metrics=bool(args.skip_metrics),
            skip_dataset_prepare=bool(args.skip_dataset_prepare),
            skip_report=bool(args.skip_report),
            max_workers=max_workers,
            max_workers_source=max_workers_source,
            frozen_history_wave=bool(args.frozen_history_wave),
            repeat_count_override=args.repeat_count,
            primary_repeat_count_override=args.primary_repeat_count,
            baseline_repeat_count_override=args.baseline_repeat_count,
            task_subset_override=list(args.task_subset),
            task_groups_override=list(args.task_group),
            task_ids_override=list(args.task_id),
            skip_shallow_contract_checks=bool(args.skip_shallow_contract_checks),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"paper experiment failed: {exc}")
        return 1

    print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
