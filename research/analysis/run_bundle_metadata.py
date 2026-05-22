from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    return []


def coerce_bool(value: Any) -> bool | None:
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


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = read_json(path)
    except (OSError, json.JSONDecodeError):
        return {}
    if isinstance(payload, Mapping):
        return dict(payload)
    return {}


def root_run_payload(run_dir: Path) -> dict[str, Any]:
    return safe_read_json(run_dir / "run.json")


def experiment_manifest_payload(run_dir: Path) -> dict[str, Any]:
    return safe_read_json(run_dir / "experiment" / "experiment_manifest.json")


def manifest_payload(run_dir: Path) -> dict[str, Any]:
    return safe_read_json(run_dir / "manifest.json")


def failure_summary_payload(run_dir: Path) -> dict[str, Any]:
    return safe_read_json(run_dir / "failure_summary.json")


def run_outcome_payload(run_dir: Path) -> dict[str, Any]:
    return safe_read_json(run_dir / "run_outcome.json")


# AI-ANCHOR: bundle-metadata-baseline-discovery: centralize executable
# baseline bundle lookup order so report/analysis helpers recognize the
# source-spec baseline exactly like the other persisted single-agent bundles.
BASELINE_DISCOVERY_ORDER = (
    "coding_agent_spec_aware",
    "single_agent_source_spec",
    "single_agent_fullspec",
    "coding_agent",
    "naive_prompt",
)
BASELINE_MODE_BY_RUNNER = {
    "coding_agent_runner": "coding_agent",
    "coding_agent_spec_aware_runner": "coding_agent_spec_aware",
    "single_agent_source_spec_runner": "single_agent_source_spec",
    "fullspec_single_agent_runner": "single_agent_fullspec",
    "naive_prompt_runner": "naive_prompt",
}
BASELINE_MODE_BY_RUN_ID_PREFIX = (
    ("baseline-source-spec-", "single_agent_source_spec"),
    ("baseline-coding-spec-aware-", "coding_agent_spec_aware"),
    ("baseline-fullspec-", "single_agent_fullspec"),
    ("baseline-single-agent-fullspec-", "single_agent_fullspec"),
    ("baseline-naive-", "naive_prompt"),
    ("baseline-coding-", "coding_agent"),
)


def baseline_run_payload(run_dir: Path) -> dict[str, Any]:
    for baseline_dir in BASELINE_DISCOVERY_ORDER:
        candidate = run_dir / "baselines" / baseline_dir / "run.json"
        payload = safe_read_json(candidate)
        if payload:
            return payload
    return {}


def baseline_trace_payload(run_dir: Path) -> dict[str, Any]:
    for baseline_dir in BASELINE_DISCOVERY_ORDER:
        candidate = run_dir / "baselines" / baseline_dir / "trace.json"
        payload = safe_read_json(candidate)
        if payload:
            return payload
    return {}


def semantic_eval_payload(run_dir: Path) -> dict[str, Any]:
    candidates = [run_dir / "semantic_eval.json"]
    candidates.extend(
        run_dir / "baselines" / baseline_dir / "semantic_eval.json"
        for baseline_dir in BASELINE_DISCOVERY_ORDER
    )
    for candidate in candidates:
        payload = safe_read_json(candidate)
        if payload:
            return payload
    return {}


def _payload_condition(payload: Mapping[str, Any]) -> str | None:
    config_snapshot = as_mapping(payload.get("config_snapshot"))
    for mapping in (config_snapshot, payload):
        for key in ("condition_label", "mode"):
            value = str(mapping.get(key, "")).strip()
            if value:
                return value
    runner = str(config_snapshot.get("runner", "")).strip().lower()
    if runner in BASELINE_MODE_BY_RUNNER:
        return BASELINE_MODE_BY_RUNNER[runner]
    return None


def _path_condition(run_dir: Path, run_id: str) -> str | None:
    for prefix, mode in BASELINE_MODE_BY_RUN_ID_PREFIX:
        if run_id.startswith(prefix):
            return mode
    for baseline_dir in BASELINE_DISCOVERY_ORDER:
        if (run_dir / "baselines" / baseline_dir).exists():
            return baseline_dir
    return None


def _first_present_value(
    mappings: Sequence[Mapping[str, Any]], keys: Sequence[str]
) -> Any:
    for mapping in mappings:
        if not mapping:
            continue
        for key in keys:
            if key in mapping:
                return mapping.get(key)
    return None


def _normalize_mechanism_switches(value: Any) -> dict[str, bool]:
    mapping = as_mapping(value)

    def _coerce_bool(raw: Any, *, default: bool) -> bool:
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, int):
            return bool(raw)
        if isinstance(raw, str):
            normalized = raw.strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                return True
            if normalized in {"0", "false", "no", "off"}:
                return False
        return default

    return {
        "compatibility_scaffold_enabled": _coerce_bool(
            mapping.get("compatibility_scaffold_enabled"),
            default=True,
        ),
        "generator_static_preflight_enabled": _coerce_bool(
            mapping.get("generator_static_preflight_enabled"),
            default=True,
        ),
        "architect_contract_guidance_enabled": _coerce_bool(
            mapping.get("architect_contract_guidance_enabled"),
            default=True,
        ),
        "structural_repair_enabled": _coerce_bool(
            mapping.get("structural_repair_enabled"),
            default=True,
        ),
        "history_context_enabled": _coerce_bool(
            mapping.get("history_context_enabled"),
            default=True,
        ),
    }


def _experiment_repeat_payload(
    experiment_manifest: Mapping[str, Any],
) -> Mapping[str, Any]:
    return as_mapping(experiment_manifest.get("experiment_repeat"))


def _orchestration_variant_payload(
    experiment_manifest: Mapping[str, Any],
) -> Mapping[str, Any]:
    return as_mapping(experiment_manifest.get("orchestration_variant"))


def load_bundle_metadata(
    *,
    run_dir: Path,
    sqlite_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    sqlite_mapping = as_mapping(sqlite_payload)
    root_payload = root_run_payload(run_dir)
    baseline_payload = baseline_run_payload(run_dir)
    experiment_manifest = experiment_manifest_payload(run_dir)
    failure_summary = failure_summary_payload(run_dir)
    run_outcome = run_outcome_payload(run_dir)
    manifest = manifest_payload(run_dir)
    repeat_payload = _experiment_repeat_payload(experiment_manifest)
    orchestration_payload = _orchestration_variant_payload(experiment_manifest)
    root_snapshot = as_mapping(root_payload.get("config_snapshot"))
    sqlite_snapshot = as_mapping(sqlite_mapping.get("config_snapshot"))

    run_id = (
        str(
            _first_present_value(
                (root_payload, baseline_payload, experiment_manifest, sqlite_mapping),
                ("run_id",),
            )
            or run_dir.name
        ).strip()
        or run_dir.name
    )

    task_id = _first_present_value(
        (
            root_payload,
            baseline_payload,
            failure_summary,
            experiment_manifest,
            safe_read_json(run_dir / "roles" / "tester" / "test_report.json"),
            sqlite_mapping,
        ),
        ("task_id",),
    )
    task_id_value = str(task_id).strip() or None if task_id is not None else None

    # AI-ANCHOR: bundle-metadata-precedence: grouped paper bundles can outlive their
    # sqlite snapshots, so analysis must resolve condition/status/timestamps from
    # bundle-local manifests first and only then fall back to older runtime records.
    condition_candidates = [
        _payload_condition(root_payload),
        _payload_condition(baseline_payload),
        str(repeat_payload.get("condition_label", "")).strip() or None,
        str(orchestration_payload.get("condition_label", "")).strip() or None,
        _payload_condition(sqlite_mapping),
        _path_condition(run_dir, run_id),
        "spec2vision",
    ]
    condition = next(
        candidate
        for candidate in condition_candidates
        if isinstance(candidate, str) and candidate
    )

    status_value = _first_present_value(
        (root_payload, baseline_payload, failure_summary, run_outcome, sqlite_mapping),
        ("status", "run_status"),
    )
    status = str(status_value or "unknown").strip().lower() or "unknown"

    manifest_timestamps = as_mapping(manifest.get("timestamps"))
    created_at_value = _first_present_value(
        (root_payload, baseline_payload, manifest_timestamps, sqlite_mapping),
        ("created_at", "run_created_at"),
    )
    updated_at_value = _first_present_value(
        (root_payload, baseline_payload, manifest_timestamps, sqlite_mapping),
        ("updated_at", "run_updated_at"),
    )
    created_at = (
        str(created_at_value).strip() or None if created_at_value is not None else None
    )
    updated_at = (
        str(updated_at_value).strip() or None if updated_at_value is not None else None
    )

    repeat_index_value = _first_present_value(
        (root_payload, baseline_payload, repeat_payload, sqlite_mapping),
        ("repeat_index",),
    )
    repeat_count_value = _first_present_value(
        (root_payload, baseline_payload, repeat_payload, sqlite_mapping),
        ("repeat_count",),
    )
    repeat_seed = _first_present_value(
        (root_payload, baseline_payload, repeat_payload, sqlite_mapping),
        ("repeat_seed",),
    )
    repeat_group_id_value = _first_present_value(
        (root_payload, baseline_payload, repeat_payload, sqlite_mapping),
        ("repeat_group_id",),
    )
    repeat_group_id = (
        str(repeat_group_id_value).strip() or None
        if repeat_group_id_value is not None
        else None
    )

    disabled_roles = [
        str(item).strip().lower()
        for item in as_list(
            _first_present_value(
                (root_payload, root_snapshot, orchestration_payload, sqlite_mapping),
                ("disabled_roles",),
            )
        )
        if str(item).strip()
    ]
    mechanism_switches = _normalize_mechanism_switches(
        _first_present_value(
            (
                root_snapshot,
                root_payload,
                orchestration_payload,
                sqlite_snapshot,
                sqlite_mapping,
            ),
            ("mechanism_switches",),
        )
    )
    wave_id_value = _first_present_value(
        (
            root_snapshot,
            root_payload,
            as_mapping(experiment_manifest.get("experiment_wave")),
            sqlite_snapshot,
            sqlite_mapping,
        ),
        ("wave_id",),
    )
    wave_id = str(wave_id_value).strip() or None if wave_id_value is not None else None

    return {
        "run_id": run_id,
        "task_id": task_id_value,
        "condition": condition,
        "status": status,
        "created_at": created_at,
        "updated_at": updated_at,
        "repeat_index": int(repeat_index_value or 0),
        "repeat_count": int(repeat_count_value or 1),
        "repeat_seed": repeat_seed,
        "repeat_group_id": repeat_group_id,
        "disabled_roles": disabled_roles,
        "mechanism_switches": mechanism_switches,
        "wave_id": wave_id,
        "root_run_payload": root_payload,
        "baseline_run_payload": baseline_payload,
        "experiment_manifest": experiment_manifest,
        "failure_summary": failure_summary,
        "run_outcome": run_outcome,
        "manifest": manifest,
    }
