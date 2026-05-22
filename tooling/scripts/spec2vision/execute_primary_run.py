from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml


def _bootstrap_import_paths() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    for rel in (
        "apps/spec2vision-api/src",
        "apps/spec2vision-agent-runtime/src",
        "packages/python/spec2vision-agent-kit/src",
        "packages/python/spec2vision-core/src",
        "packages/python/spec2vision-cv-spec/src",
        "packages/python/spec2vision-ctx/src",
        "packages/python/spec2vision-verifier/src",
    ):
        candidate = repo_root / rel
        if candidate.exists():
            sys.path.insert(0, str(candidate))


_bootstrap_import_paths()

from spec2vision_api.services.orchestration_service import (  # noqa: E402
    OrchestrationService,
)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _coerce_seed(value: Any) -> int | str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    normalized = str(value).strip()
    if not normalized:
        return None
    if normalized.lstrip("-").isdigit():
        return int(normalized)
    return normalized


def _coerce_bool(value: Any, *, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _load_history_snapshot(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(f"history snapshot not found: {path.as_posix()}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("history snapshot must deserialize to a JSON object")
    return {str(key): payload[key] for key in sorted(payload)}


def _required_text(config: Mapping[str, Any], key: str, *, context: str) -> str:
    value = str(config.get(key, "")).strip()
    if not value:
        raise ValueError(f"{context} missing required '{key}'")
    return value


def _required_path(config: Mapping[str, Any], key: str, *, context: str) -> Path:
    value = _required_text(config, key, context=context)
    path = Path(value)
    if not path.exists():
        raise FileNotFoundError(f"{context} path for '{key}' not found: {path.as_posix()}")
    return path


def _load_worker_config(path: Path) -> dict[str, Any]:
    if not str(path).strip():
        raise ValueError("primary worker requires non-empty --config path")
    if not path.exists():
        raise FileNotFoundError(
            f"primary worker config not found: {path.as_posix()}"
        )
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"primary worker config must deserialize to a mapping: {path.as_posix()}"
        )
    return {str(key): payload[key] for key in sorted(payload)}


def run_primary_worker(
    *,
    task_id: str,
    spec_path: Path,
    artifact_root: Path,
    db_path: Path,
    dry_run: bool,
    require_reports: bool,
    repeat_index: int,
    repeat_count: int,
    repeat_seed: int | str | None,
    repeat_group_id: str | None,
    condition_label: str,
    evaluation_profile: str,
    disabled_roles: Sequence[str],
    history_snapshot_path: Path | None,
    compatibility_scaffold_enabled: bool,
    generator_static_preflight_enabled: bool,
    architect_contract_guidance_enabled: bool,
    structural_repair_enabled: bool,
    history_context_enabled: bool,
    wave_id: str | None,
) -> dict[str, Any]:
    spec_payload = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    if not isinstance(spec_payload, Mapping):
        raise ValueError(f"spec must deserialize to a mapping: {spec_path.as_posix()}")
    history_snapshot = _load_history_snapshot(history_snapshot_path)
    # AI-ANCHOR: phase2-paper-primary-worker: per-run subprocess execution keeps
    # frozen-history primary jobs isolated from process-global import probes while
    # preserving the normal OrchestrationService bundle semantics.
    service = OrchestrationService(db_path=db_path, artifact_root=artifact_root)
    run = service.create_run(
        task_id=task_id,
        spec=dict(spec_payload),
        spec_text=None,
        source_format="auto",
        dry_run=dry_run,
        repeat_index=repeat_index,
        repeat_count=repeat_count,
        repeat_seed=repeat_seed,
        repeat_group_id=repeat_group_id,
        condition_label=condition_label,
        evaluation_profile=evaluation_profile,
        disabled_roles=disabled_roles,
        mechanism_switches={
            "compatibility_scaffold_enabled": bool(compatibility_scaffold_enabled),
            "generator_static_preflight_enabled": bool(
                generator_static_preflight_enabled
            ),
            "architect_contract_guidance_enabled": bool(
                architect_contract_guidance_enabled
            ),
            "structural_repair_enabled": bool(structural_repair_enabled),
            "history_context_enabled": bool(history_context_enabled),
        },
        wave_id=wave_id,
        history_snapshot=history_snapshot,
        history_snapshot_ref=(
            None
            if history_snapshot_path is None
            else history_snapshot_path.resolve().as_posix()
        ),
    )
    if require_reports and (
        run.verification_report is None or run.evaluation_report is None
    ):
        raise RuntimeError(f"required reports missing for run {run.run_id}")
    return {
        "task_id": task_id,
        "run_id": run.run_id,
        "status": run.status.value,
        "artifact_count": len(run.artifacts),
        "finding_count": len(run.validation_findings),
        "condition_label": condition_label,
        "evaluation_profile": evaluation_profile,
        "disabled_roles": list(disabled_roles),
        "repeat_index": repeat_index,
        "repeat_count": repeat_count,
        "repeat_seed": repeat_seed,
        "repeat_group_id": repeat_group_id,
        "mechanism_switches": {
            "compatibility_scaffold_enabled": bool(compatibility_scaffold_enabled),
            "generator_static_preflight_enabled": bool(
                generator_static_preflight_enabled
            ),
            "architect_contract_guidance_enabled": bool(
                architect_contract_guidance_enabled
            ),
            "structural_repair_enabled": bool(structural_repair_enabled),
            "history_context_enabled": bool(history_context_enabled),
        },
        "wave_id": wave_id,
        "history_context": (
            dict(_as_mapping(run.config_snapshot).get("history_context", {}))
            if isinstance(run.config_snapshot, Mapping)
            else {}
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Execute one primary Spec2Vision paper run in an isolated subprocess."
    )
    parser.add_argument("--config", required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)
    worker_config_path = Path(str(args.config))
    worker_config = _load_worker_config(worker_config_path)
    context = f"primary worker config {worker_config_path.as_posix()}"
    mechanism_switches = _as_mapping(worker_config.get("mechanism_switches"))

    payload = run_primary_worker(
        task_id=_required_text(worker_config, "task_id", context=context),
        spec_path=_required_path(worker_config, "spec_path", context=context),
        artifact_root=_required_path(worker_config, "artifact_root", context=context),
        db_path=Path(_required_text(worker_config, "db_path", context=context)),
        dry_run=_coerce_bool(worker_config.get("dry_run"), default=False),
        require_reports=_coerce_bool(worker_config.get("require_reports"), default=False),
        repeat_index=int(worker_config.get("repeat_index", 0) or 0),
        repeat_count=int(worker_config.get("repeat_count", 1) or 1),
        repeat_seed=_coerce_seed(worker_config.get("repeat_seed")),
        repeat_group_id=(
            None
            if worker_config.get("repeat_group_id") is None
            else str(worker_config.get("repeat_group_id")).strip() or None
        ),
        condition_label=(
            str(worker_config.get("condition_label", "")).strip() or "spec2vision"
        ),
        evaluation_profile=(
            str(worker_config.get("evaluation_profile", "")).strip() or "standard"
        ),
        disabled_roles=[
            str(item).strip().lower()
            for item in list(worker_config.get("disabled_roles", []))
            if str(item).strip()
        ],
        compatibility_scaffold_enabled=_coerce_bool(
            mechanism_switches.get("compatibility_scaffold_enabled"),
            default=True,
        ),
        generator_static_preflight_enabled=_coerce_bool(
            mechanism_switches.get("generator_static_preflight_enabled"),
            default=True,
        ),
        architect_contract_guidance_enabled=_coerce_bool(
            mechanism_switches.get("architect_contract_guidance_enabled"),
            default=True,
        ),
        structural_repair_enabled=_coerce_bool(
            mechanism_switches.get("structural_repair_enabled"),
            default=True,
        ),
        history_context_enabled=_coerce_bool(
            mechanism_switches.get("history_context_enabled"),
            default=True,
        ),
        wave_id=(
            None if worker_config.get("wave_id") is None else str(worker_config.get("wave_id")).strip() or None
        ),
        history_snapshot_path=(
            None
            if worker_config.get("history_snapshot_path") is None
            else Path(str(worker_config.get("history_snapshot_path")))
        ),
    )
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
