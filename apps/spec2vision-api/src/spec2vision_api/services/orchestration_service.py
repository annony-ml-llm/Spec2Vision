from __future__ import annotations

import json
import hashlib
import subprocess
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from spec2vision_agent_kit.prompts import get_role_prompt_template, prompt_manifest
from spec2vision_agent_runtime import LLMClient, RuntimeCoordinator
from spec2vision_agent_runtime.roles.base import (
    bounded_log,
    write_json_artifact,
    write_text_artifact,
)
from spec2vision_bench.metrics import ScoreCard
from spec2vision_core.contracts import (
    ArtifactPointer,
    EvaluationReport,
    FindingContract,
    RoleExecutionStep,
    RunContract,
    VerificationReport,
)
from spec2vision_core.enums import (
    AgentRole,
    ArtifactKind,
    FindingSeverity,
    RoleStepStatus,
    RunStatus,
)
from spec2vision_core.failures import (
    build_failure_summary,
    normalize_finding,
    render_failure_summary_markdown,
)
from spec2vision_cv_spec import (
    CVSpecParseError,
    ValidationFinding,
    evaluate_semantic_alignment_from_spec,
    normalize_cv_spec,
    parse_cv_spec,
    validate_contract,
)
from spec2vision_verifier import analyze_logic, run_verification_checks

from spec2vision_api.services.run_store import RunStore


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _to_contract_finding(
    finding: ValidationFinding | dict[str, Any],
    *,
    run_id: str = "unknown",
    stage: str | None = None,
    role: str | None = None,
    attempt_index: int | None = None,
    timestamp: datetime | None = None,
    source: str | None = None,
) -> FindingContract:
    if isinstance(finding, ValidationFinding):
        payload = finding.model_dump()
    else:
        payload = dict(finding)
    return normalize_finding(
        payload,
        run_id=run_id,
        default_stage=stage,
        default_role=role,
        default_attempt_index=attempt_index,
        default_timestamp=timestamp,
        default_source=source,
    )


def _to_agent_role(role: str) -> AgentRole:
    return AgentRole(role.strip().lower())


def _normalize_disabled_roles(
    disabled_roles: Sequence[str | AgentRole] | None,
) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for role in disabled_roles or ():
        value = (
            role.value.strip().lower()
            if isinstance(role, AgentRole)
            else str(role).strip().lower()
        )
        if not value:
            continue
        canonical = _to_agent_role(value).value
        if canonical in seen:
            continue
        seen.add(canonical)
        normalized.append(canonical)
    return normalized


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
    status: str,
    updated_at: datetime,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "task_id": task_id,
        "status": status,
        "updated_at": updated_at.isoformat(),
    }


def _prepend_current_run_history(
    *,
    run_id: str,
    task_id: str,
    status: str,
    updated_at: datetime,
    frozen_history_rows: Sequence[Mapping[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    normalized_limit = max(1, int(limit))
    current_entry = _current_run_history_entry(
        run_id=run_id,
        task_id=task_id,
        status=status,
        updated_at=updated_at,
    )
    # AI-ANCHOR: api-experiment-frozen-history: preserve the current run's own
    # status row while blocking sibling in-wave leakage by prepending a local
    # stub to the immutable pre-wave history snapshot.
    remaining = [
        {str(key): row[key] for key in sorted(row)}
        for row in frozen_history_rows
        if str(row.get("run_id", "")).strip() != run_id
    ]
    return [current_entry, *remaining[: max(0, normalized_limit - 1)]]


def _to_role_step_status(status: str) -> RoleStepStatus:
    # AI-ANCHOR: api: normalize runtime legacy statuses to canonical role-step status.
    normalized = status.strip().lower()
    status_map = {
        "completed": RoleStepStatus.SUCCESS,
        "success": RoleStepStatus.SUCCESS,
        "succeeded": RoleStepStatus.SUCCESS,
        "failed": RoleStepStatus.FAILED,
        "halted": RoleStepStatus.HALTED,
        "skipped": RoleStepStatus.SKIPPED,
    }
    return status_map[normalized]


def _normalize_snapshot_value(value: Any) -> Any:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {
            str(key): _normalize_snapshot_value(value[key]) for key in sorted(value)
        }
    if isinstance(value, (tuple, list)):
        return [_normalize_snapshot_value(item) for item in value]
    return value


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _nested_lookup(payload: Mapping[str, Any], dotted_path: str) -> Any:
    current: Any = payload
    for segment in dotted_path.split("."):
        if not isinstance(current, Mapping):
            return None
        if segment not in current:
            return None
        current = current[segment]
    return current


def _coerce_seed(value: Any) -> int | str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        normalized = value.strip()
        if not normalized:
            return None
        if normalized[0] == "-" and normalized[1:].isdigit():
            return int(normalized)
        if normalized.isdigit():
            return int(normalized)
        return normalized
    return None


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


def _normalize_mechanism_switches(
    mechanism_switches: Mapping[str, Any] | None,
) -> dict[str, bool]:
    switches = _as_mapping(mechanism_switches)
    # AI-ANCHOR: api-experiment-mechanism-switches: normalize ablation toggles
    # once so config snapshot, experiment manifest, and runtime execution use
    # the same deterministic mechanism-switch values.
    return {
        "compatibility_scaffold_enabled": _coerce_bool(
            switches.get("compatibility_scaffold_enabled"),
            default=True,
        ),
        "generator_static_preflight_enabled": _coerce_bool(
            switches.get("generator_static_preflight_enabled"),
            default=True,
        ),
        "architect_contract_guidance_enabled": _coerce_bool(
            switches.get("architect_contract_guidance_enabled"),
            default=True,
        ),
        "structural_repair_enabled": _coerce_bool(
            switches.get("structural_repair_enabled"),
            default=True,
        ),
        "history_context_enabled": _coerce_bool(
            switches.get("history_context_enabled"),
            default=True,
        ),
    }


def _normalize_evaluation_profile(value: Any) -> str:
    normalized = str(value or "").strip().lower().replace("-", "_")
    if normalized in {"standard", "critic_stress"}:
        return normalized
    return "standard"


def _extract_seed(
    *,
    normalized_spec: Mapping[str, Any] | None,
    runtime_snapshot: Mapping[str, Any],
) -> int | str | None:
    # AI-ANCHOR: api-experiment-freeze: resolve reproducibility seed from spec first, then runtime config.
    seed_paths = (
        "seed",
        "experiment.seed",
        "runtime.seed",
        "pipeline.seed",
        "training.seed",
        "model.seed",
    )
    if normalized_spec is not None:
        for path in seed_paths:
            seed = _coerce_seed(_nested_lookup(normalized_spec, path))
            if seed is not None:
                return seed

    raw_config = runtime_snapshot.get("spec2vision_toml", {})
    if isinstance(raw_config, Mapping):
        for path in seed_paths:
            seed = _coerce_seed(_nested_lookup(raw_config, path))
            if seed is not None:
                return seed
    return None


def _extract_model_identifiers(
    normalized_spec: Mapping[str, Any] | None,
) -> dict[str, str]:
    if normalized_spec is None:
        return {}
    # AI-ANCHOR: api-experiment-freeze: record model identifiers by canonical dotted paths for deterministic traceability.
    identifiers: dict[str, str] = {}
    candidate_paths = (
        "pipeline.model_family",
        "pipeline.model_id",
        "pipeline.model_identifier",
        "pipeline.model_name",
        "pipeline.backbone",
        "pipeline.checkpoint",
        "model.id",
        "model.identifier",
        "model.name",
        "model.family",
    )
    for path in candidate_paths:
        value = _nested_lookup(normalized_spec, path)
        if value is None:
            continue
        normalized = str(value).strip()
        if not normalized:
            continue
        identifiers[path] = normalized
    return identifiers


def _extract_dataset_descriptors(
    normalized_spec: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if normalized_spec is None:
        return []
    data = _as_mapping(normalized_spec.get("data"))
    datasets_raw = data.get("datasets")
    datasets = datasets_raw if isinstance(datasets_raw, list) else []
    descriptors: list[dict[str, Any]] = []
    for index, dataset in enumerate(datasets):
        if not isinstance(dataset, Mapping):
            continue
        descriptor: dict[str, Any] = {
            "index": index,
            "name": str(dataset.get("name", "")).strip() or None,
            "dataset_id": str(dataset.get("dataset_id", "")).strip() or None,
            "dataset_version": str(dataset.get("version", "")).strip() or None,
            "split": str(dataset.get("split", "")).strip() or None,
            "path": str(dataset.get("path", "")).strip() or None,
            "root": str(dataset.get("root", "")).strip() or None,
            "annotation_type": str(dataset.get("annotation_type", "")).strip() or None,
        }
        expected_layout = dataset.get("expected_layout")
        if isinstance(expected_layout, Mapping):
            descriptor["expected_layout"] = _normalize_snapshot_value(
                dict(expected_layout)
            )
        descriptors.append(descriptor)
    return descriptors


def _normalize_repeat_metadata(
    *,
    repeat_index: int,
    repeat_count: int,
    repeat_seed: int | str | None,
    repeat_group_id: str | None,
    condition_label: str | None,
) -> dict[str, Any]:
    if repeat_count < 1:
        raise ValueError("repeat_count must be >= 1")
    if repeat_index < 0 or repeat_index >= repeat_count:
        raise ValueError("repeat_index must satisfy 0 <= repeat_index < repeat_count")
    normalized_group_id = (
        None if repeat_group_id is None else str(repeat_group_id).strip() or None
    )
    # AI-ANCHOR: api-experiment-repeat: normalize repeat metadata once so run snapshots,
    # manifests, and downstream paper analysis share the same deterministic fields.
    return {
        "condition_label": (
            str(condition_label).strip() if condition_label else "spec2vision_primary"
        ),
        "repeat_index": int(repeat_index),
        "repeat_count": int(repeat_count),
        "repeat_seed": repeat_seed,
        "repeat_group_id": normalized_group_id,
    }


def _resolve_artifact_producer_role(source_role: str) -> AgentRole | str:
    normalized = source_role.strip().lower()
    try:
        return _to_agent_role(normalized)
    except ValueError:
        return normalized


def _git_commit_hash() -> str | None:
    try:
        process = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    value = process.stdout.strip()
    return value or None


def _prompt_template_versions() -> dict[str, dict[str, str]]:
    templates = prompt_manifest()["templates"]
    if not isinstance(templates, Mapping):
        return {}
    rows: dict[str, dict[str, str]] = {}
    for role, details in sorted(templates.items()):
        if not isinstance(details, Mapping):
            continue
        role_name = str(role)
        source = get_role_prompt_template(role_name)
        rows[role_name] = {
            "template_id": str(details["template_id"]),
            "version": str(details["version"]),
            "template_source_sha256": hashlib.sha256(
                source.encode("utf-8")
            ).hexdigest(),
        }
    return rows


def _score_from_findings(findings: list[FindingContract]) -> ScoreCard:
    error_count = sum(
        1 for finding in findings if finding.severity == FindingSeverity.ERROR
    )
    warning_count = sum(
        1 for finding in findings if finding.severity == FindingSeverity.WARNING
    )
    info_count = sum(
        1 for finding in findings if finding.severity == FindingSeverity.INFO
    )
    penalty = (error_count * 0.2) + (warning_count * 0.05) + (info_count * 0.01)
    bounded = max(0.0, min(1.0, 1.0 - penalty))
    return ScoreCard(
        task_success=bounded,
        spec_compliance=max(0.0, bounded - 0.05),
        maintainability=max(0.0, bounded - 0.1),
        time_to_solution=max(0.0, bounded - 0.03),
    )


def _verification_report(findings: list[FindingContract]) -> VerificationReport:
    error_count = sum(
        1 for finding in findings if finding.severity == FindingSeverity.ERROR
    )
    warning_count = sum(
        1 for finding in findings if finding.severity == FindingSeverity.WARNING
    )
    info_count = sum(
        1 for finding in findings if finding.severity == FindingSeverity.INFO
    )
    return VerificationReport(
        findings=findings,
        error_count=error_count,
        warning_count=warning_count,
        info_count=info_count,
        passed=error_count == 0,
    )


def _load_runtime_config() -> dict[str, Any]:
    config_path = Path("spec2vision.toml")
    config_exists = config_path.exists()
    raw: dict[str, Any] = {}
    if config_exists:
        with config_path.open("rb") as stream:
            raw = tomllib.load(stream)

    paths = raw.get("paths", {})
    context = raw.get("context", {})
    agent_loops = raw.get("agent_loops", {})
    runtime = raw.get("runtime", {})
    artifact_root = Path(paths.get("artifacts", "artifacts/spec2vision"))
    return {
        "config_source_path": config_path.as_posix(),
        "config_source_exists": config_exists,
        "spec2vision_toml": raw,
        "artifact_root": artifact_root,
        "run_store_path": Path(
            runtime.get(
                "run_store_path",
                str(artifact_root / "run_store.sqlite3"),
            )
        ),
        "artifact_version": str(runtime.get("artifact_version", "phase2-v1")),
        "max_rounds": int(agent_loops.get("max_rounds", 8)),
        "max_role_retries": int(agent_loops.get("max_role_retries", 2)),
        "retry_backoff_ms": int(agent_loops.get("retry_backoff_ms", 0)),
        "halt_on_contract_violation": bool(
            agent_loops.get("halt_on_contract_violation", True)
        ),
        "max_chars_per_layer": int(context.get("max_chars_per_layer", 12000)),
        "max_total_context_chars": int(context.get("max_total_context_chars", 48000)),
        "enable_trace_logging": bool(runtime.get("enable_trace_logging", True)),
        "token_estimate_chars_per_token": int(
            runtime.get("token_estimate_chars_per_token", 4)
        ),
        "trace_capture_max_chars": int(runtime.get("trace_capture_max_chars", 4000)),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


# AI-ANCHOR: api: orchestration service with persistent run store
class OrchestrationService:
    """Coordinates API validation, runtime execution, verification, and evaluation."""

    def __init__(
        self,
        *,
        db_path: Path | None = None,
        artifact_root: Path | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        config = _load_runtime_config()
        self._artifact_root = artifact_root or Path(config["artifact_root"])
        self._artifact_root.mkdir(parents=True, exist_ok=True)
        self._artifact_version = str(config["artifact_version"])
        self._git_commit_hash = _git_commit_hash()
        runtime_overrides: dict[str, str] = {}
        if artifact_root is not None:
            runtime_overrides["paths.artifacts"] = self._artifact_root.as_posix()
        run_store_path = db_path or Path(config["run_store_path"])
        if db_path is not None:
            runtime_overrides["runtime.run_store_path"] = run_store_path.as_posix()
        # AI-ANCHOR: api: freeze runtime config as deterministic reproducibility snapshot.
        self._runtime_config_snapshot = {
            "source": {
                "path": str(config["config_source_path"]),
                "exists": bool(config["config_source_exists"]),
            },
            "spec2vision_toml": _normalize_snapshot_value(
                config.get("spec2vision_toml", {})
            ),
            "overrides": _normalize_snapshot_value(runtime_overrides),
            "effective": _normalize_snapshot_value(
                {
                    "paths": {
                        "artifacts": self._artifact_root,
                    },
                    "agent_loops": {
                        "max_rounds": int(config["max_rounds"]),
                        "max_role_retries": int(config["max_role_retries"]),
                        "retry_backoff_ms": int(config["retry_backoff_ms"]),
                        "halt_on_contract_violation": bool(
                            config["halt_on_contract_violation"]
                        ),
                    },
                    "context": {
                        "max_chars_per_layer": int(config["max_chars_per_layer"]),
                        "max_total_context_chars": int(
                            config["max_total_context_chars"]
                        ),
                    },
                    "runtime": {
                        "run_store_path": run_store_path,
                        "artifact_version": str(config["artifact_version"]),
                        "enable_trace_logging": bool(config["enable_trace_logging"]),
                        "token_estimate_chars_per_token": int(
                            config["token_estimate_chars_per_token"]
                        ),
                        "trace_capture_max_chars": int(
                            config["trace_capture_max_chars"]
                        ),
                    },
                }
            ),
        }
        self._store = RunStore(
            run_store_path,
            artifact_root=self._artifact_root,
        )
        self._runtime = RuntimeCoordinator(
            llm_client=llm_client,
            max_rounds=int(config["max_rounds"]),
            max_role_retries=int(config["max_role_retries"]),
            retry_backoff_ms=int(config["retry_backoff_ms"]),
            halt_on_contract_violation=bool(config["halt_on_contract_violation"]),
            max_chars_per_layer=int(config["max_chars_per_layer"]),
            max_total_context_chars=int(config["max_total_context_chars"]),
            enable_trace_logging=bool(config["enable_trace_logging"]),
            token_estimate_chars_per_token=int(
                config["token_estimate_chars_per_token"]
            ),
            trace_capture_max_chars=int(config["trace_capture_max_chars"]),
        )
        runtime_effective = dict(
            _as_mapping(self._runtime_config_snapshot.get("effective"))
        )
        runtime_block = dict(_as_mapping(runtime_effective.get("runtime")))
        runtime_block["llm"] = _normalize_snapshot_value(
            self._runtime.llm_config_snapshot()
        )
        runtime_effective["runtime"] = runtime_block
        self._runtime_config_snapshot["effective"] = runtime_effective

    @property
    def db_path(self) -> Path:
        return self._store.db_path

    def parse_and_validate(
        self,
        *,
        spec: Mapping[str, Any] | None,
        spec_text: str | None,
        source_format: str,
        run_id: str = "unknown",
    ) -> tuple[dict[str, Any] | None, list[FindingContract], str | None]:
        try:
            if spec_text:
                normalized_spec = parse_cv_spec(spec_text, source_format=source_format)
            elif spec is not None:
                normalized_spec = normalize_cv_spec(spec)
            else:
                return (
                    None,
                    [
                        normalize_finding(
                            {
                                "severity": "error",
                                "code": "SPEC_REQUIRED_FIELD_MISSING",
                                "message": "either spec or spec_text must be provided",
                                "evidence_refs": ["request"],
                                "hint": "Provide a CV-Spec object or serialized payload.",
                                "source": "api-parse",
                            },
                            run_id=run_id,
                            default_stage="validation",
                            default_timestamp=_utc_now(),
                            default_source="api-parse",
                        )
                    ],
                    None,
                )
        except CVSpecParseError as exc:
            return (
                None,
                [
                    normalize_finding(
                        {
                            "severity": "error",
                            "code": "SPEC_VALIDATION_ERROR",
                            "message": str(exc),
                            "evidence_refs": ["request.spec_text"],
                            "hint": "Fix payload syntax and retry.",
                            "source": "api-parse",
                        },
                        run_id=run_id,
                        default_stage="validation",
                        default_timestamp=_utc_now(),
                        default_source="api-parse",
                    )
                ],
                None,
            )

        findings = [
            _to_contract_finding(
                finding,
                run_id=run_id,
                stage="validation",
                timestamp=_utc_now(),
                source="cv-spec-validator",
            )
            for finding in validate_contract(normalized_spec)
        ]
        spec_version = str(normalized_spec.get("version", "unknown"))
        return normalized_spec, findings, spec_version

    def _persist_run(self, run: RunContract) -> None:
        run.updated_at = _utc_now()
        self._store.upsert_run(run)

    def _artifact_pointer(
        self,
        *,
        run_id: str,
        run_dir: Path,
        relative_path: str,
        source_role: str,
        kind: ArtifactKind = ArtifactKind.GENERATED,
        description: str = "phase2 generated artifact",
    ) -> ArtifactPointer:
        file_path = run_dir / relative_path
        checksum = _sha256_file(file_path) if file_path.exists() else None
        file_size = file_path.stat().st_size if file_path.exists() else None
        return ArtifactPointer(
            run_id=run_id,
            producer_role=_resolve_artifact_producer_role(source_role),
            kind=kind,
            relative_path=relative_path,
            checksum=checksum,
            size_bytes=file_size,
            version=self._artifact_version,
            description=description,
        )

    def _freeze_experiment_manifest(
        self,
        *,
        run: RunContract,
        run_dir: Path,
        normalized_spec: Mapping[str, Any] | None,
        disabled_roles: Sequence[str] | None = None,
        mechanism_switches: Mapping[str, Any] | None = None,
    ) -> str:
        config_snapshot = (
            _as_mapping(run.config_snapshot)
            if isinstance(run.config_snapshot, Mapping)
            else {}
        )
        repeat_snapshot = _normalize_repeat_metadata(
            repeat_index=int(config_snapshot.get("repeat_index", 0) or 0),
            repeat_count=max(1, int(config_snapshot.get("repeat_count", 1) or 1)),
            repeat_seed=_coerce_seed(config_snapshot.get("repeat_seed")),
            repeat_group_id=(
                None
                if config_snapshot.get("repeat_group_id") is None
                else str(config_snapshot.get("repeat_group_id")).strip() or None
            ),
            condition_label=(
                str(config_snapshot.get("condition_label", "")).strip() or None
            ),
        )
        # AI-ANCHOR: api-experiment-freeze: persist a deterministic per-run experiment manifest for reproducibility audits.
        payload: dict[str, Any] = {
            "cv_spec_version": run.cv_spec_version,
            "model_identifiers": _extract_model_identifiers(normalized_spec),
            "datasets": _extract_dataset_descriptors(normalized_spec),
            "experiment_repeat": repeat_snapshot,
            "llm": _normalize_snapshot_value(self._runtime.llm_config_snapshot()),
            "prompt_template_versions": _prompt_template_versions(),
            "run_id": run.run_id,
            "runtime_config_snapshot": _normalize_snapshot_value(
                self._runtime_config_snapshot
            ),
        }
        evaluation_profile = _normalize_evaluation_profile(
            _as_mapping(run.config_snapshot).get("evaluation_profile")
        )
        seed = _extract_seed(
            normalized_spec=normalized_spec,
            runtime_snapshot=self._runtime_config_snapshot,
        )
        if seed is not None:
            payload["seed"] = seed
        if self._git_commit_hash is not None:
            payload["git_commit_hash"] = self._git_commit_hash
        payload["orchestration_variant"] = {
            "condition_label": (
                str(config_snapshot.get("condition_label", "")).strip() or "spec2vision"
            ),
            "disabled_roles": list(disabled_roles or []),
            "mechanism_switches": _normalize_snapshot_value(
                dict(_as_mapping(mechanism_switches))
            ),
            "evaluation_profile": evaluation_profile,
            "planned_roles": self._runtime.plan_execution(
                disabled_roles=disabled_roles
            ),
        }
        wave_id = str(config_snapshot.get("wave_id", "")).strip()
        if wave_id:
            payload["experiment_wave"] = {"wave_id": wave_id}
        history_context = _as_mapping(config_snapshot.get("history_context"))
        if history_context:
            payload["history_context"] = _normalize_snapshot_value(
                dict(history_context)
            )

        return write_json_artifact(
            run_dir,
            "experiment/experiment_manifest.json",
            payload,
        )

    def build_history_snapshot(self, *, limit: int = 10) -> dict[str, Any]:
        normalized_limit = max(1, int(limit))
        # AI-ANCHOR: api-experiment-frozen-history: capture one immutable,
        # pre-wave history snapshot so paper-safe parallel runs stop consulting
        # sibling outputs from the live run store.
        return {
            "version": "spec2vision-history-snapshot/v0.1",
            "generated_at": _utc_now().isoformat(),
            "history_limit": normalized_limit,
            "run_history": _normalize_snapshot_value(
                self._recent_run_history(limit=normalized_limit)
            ),
            "failure_patterns": _normalize_snapshot_value(
                self._recent_failure_patterns(limit=normalized_limit)
            ),
        }

    def _recent_run_history(self, *, limit: int = 10) -> list[dict[str, Any]]:
        history = []
        for run in self._store.list_runs(limit=limit):
            history.append(
                {
                    "run_id": run.run_id,
                    "task_id": run.task_id,
                    "status": run.status.value,
                    "updated_at": run.updated_at.isoformat(),
                }
            )
        return history

    def _recent_failure_patterns(self, *, limit: int = 10) -> list[dict[str, Any]]:
        patterns: list[dict[str, Any]] = []
        for run in self._store.list_runs(limit=limit):
            if run.status != RunStatus.FAILED:
                continue
            if run.verification_report is None:
                continue
            for finding in run.verification_report.findings:
                patterns.append(
                    {
                        "run_id": run.run_id,
                        "code": finding.code,
                        "severity": finding.severity,
                        "message": finding.message,
                    }
                )
        return patterns

    def _finding_signature(self, finding: FindingContract) -> tuple[Any, ...]:
        return (
            finding.severity.value,
            finding.code,
            finding.stage,
            finding.role,
            finding.attempt_index,
            None if finding.timestamp is None else finding.timestamp.isoformat(),
            finding.message,
            tuple(finding.evidence_refs),
            finding.source,
        )

    def _ingest_findings(
        self,
        *,
        run: RunContract,
        findings: list[FindingContract],
    ) -> None:
        # AI-ANCHOR: api-findings-ingestion: merge all finding producers into one canonical run findings log with deterministic dedupe keys.
        existing = {self._finding_signature(item) for item in run.validation_findings}
        for finding in findings:
            signature = self._finding_signature(finding)
            if signature in existing:
                continue
            existing.add(signature)
            self._store.add_finding(run.run_id, finding)
            run.validation_findings.append(finding)

    def _extract_role_findings(
        self,
        *,
        run_id: str,
        step: Any,
    ) -> list[FindingContract]:
        # AI-ANCHOR: api-findings-ingestion: role metadata findings are normalized with role/stage/attempt/timestamp so replay metrics remain analyzable.
        metadata = step.metadata if isinstance(step.metadata, Mapping) else {}
        raw_findings = metadata.get("findings")
        findings: list[FindingContract] = []
        if isinstance(raw_findings, list):
            for item in raw_findings:
                if isinstance(item, Mapping):
                    findings.append(
                        normalize_finding(
                            item,
                            run_id=run_id,
                            default_stage=step.role,
                            default_role=step.role,
                            default_attempt_index=step.attempt_index,
                            default_timestamp=step.ended_at,
                            default_source=step.role,
                        )
                    )
                elif hasattr(item, "model_dump"):
                    payload = item.model_dump(
                        mode="json",
                        by_alias=True,
                        round_trip=True,
                        exclude_computed_fields=True,
                    )
                    if isinstance(payload, Mapping):
                        findings.append(
                            normalize_finding(
                                payload,
                                run_id=run_id,
                                default_stage=step.role,
                                default_role=step.role,
                                default_attempt_index=step.attempt_index,
                                default_timestamp=step.ended_at,
                                default_source=step.role,
                            )
                        )
        if findings:
            return findings
        if str(step.status).lower() in {"failed", "halted"}:
            message = (
                str(step.log)
                if step.log is not None and str(step.log).strip()
                else str(step.summary)
            )
            return [
                normalize_finding(
                    {
                        "severity": "error",
                        "code": "ROLE_EXECUTION_FAILED",
                        "message": message,
                        "evidence_refs": list(step.artifacts),
                    },
                    run_id=run_id,
                    default_stage=step.role,
                    default_role=step.role,
                    default_attempt_index=step.attempt_index,
                    default_timestamp=step.ended_at,
                    default_source=step.role,
                )
            ]
        return []

    def _classification_findings_for_failure_summary(
        self,
        *,
        run: RunContract,
    ) -> tuple[list[FindingContract], dict[str, Any]]:
        failed_steps = [
            step
            for step in run.role_progression
            if step.status in {RoleStepStatus.FAILED, RoleStepStatus.HALTED}
        ]
        if not failed_steps:
            return list(run.validation_findings), {
                "classification_scope": "all_findings",
                "classification_scope_reason": "no_failed_runtime_steps",
            }

        failed_role_attempts: dict[str, int] = {
            step.role.value: int(step.attempt_index) for step in failed_steps
        }
        terminal_runtime_findings: list[FindingContract] = []
        for finding in run.validation_findings:
            stage_value = (
                str(finding.stage).strip().lower()
                if finding.stage is not None and str(finding.stage).strip()
                else (
                    str(finding.role).strip().lower()
                    if finding.role is not None and str(finding.role).strip()
                    else ""
                )
            )
            if stage_value not in failed_role_attempts:
                continue
            if finding.severity not in {
                FindingSeverity.ERROR,
                FindingSeverity.CRITICAL,
            }:
                continue
            failed_attempt = failed_role_attempts[stage_value]
            if (
                finding.attempt_index is not None
                and int(finding.attempt_index) > failed_attempt
            ):
                continue
            terminal_runtime_findings.append(finding)

        if terminal_runtime_findings:
            # AI-ANCHOR: api-failure-summary-terminal-scope: prioritize findings
            # emitted by terminal failed runtime roles so dominant codes reflect
            # true end-state blockers instead of non-terminal retry noise.
            return terminal_runtime_findings, {
                "classification_scope": "terminal_runtime_findings",
                "classification_scope_failed_roles": sorted(
                    failed_role_attempts.keys()
                ),
                "classification_scope_filtered_out_count": max(
                    0,
                    len(run.validation_findings) - len(terminal_runtime_findings),
                ),
            }
        return list(run.validation_findings), {
            "classification_scope": "all_findings",
            "classification_scope_reason": "terminal_runtime_findings_unavailable",
            "classification_scope_failed_roles": sorted(failed_role_attempts.keys()),
        }

    def _finalize_failure_summary(
        self,
        *,
        run: RunContract,
        run_dir: Path,
        normalized_spec: Mapping[str, Any] | None,
        mode: str,
    ) -> None:
        # AI-ANCHOR: api-failure-summary: deterministic per-run taxonomy artifact generation for spec2vision and baseline comparability.
        model_identifiers = _extract_model_identifiers(normalized_spec)
        (
            classification_findings,
            classification_scope_metadata,
        ) = self._classification_findings_for_failure_summary(run=run)
        summary_payload = build_failure_summary(
            run_id=run.run_id,
            task_id=run.task_id,
            mode=mode,
            run_status=run.status.value,
            findings=classification_findings,
            model_identifiers=model_identifiers,
            generated_at=run.updated_at,
        )
        summary_payload.update(classification_scope_metadata)
        evidence_refs = sorted(
            {
                *[
                    ref
                    for finding in run.validation_findings
                    for ref in finding.evidence_refs
                    if isinstance(ref, str) and ref.strip()
                ],
                *[
                    artifact.relative_path
                    for artifact in run.artifacts
                    if "llm_calls/" in artifact.relative_path
                ],
            }
        )
        summary_payload["evidence_refs"] = evidence_refs
        summary_json_path = write_json_artifact(
            run_dir,
            "failure_summary.json",
            summary_payload,
        )
        summary_md_path = write_text_artifact(
            run_dir,
            "failure_summary.md",
            render_failure_summary_markdown(summary_payload),
        )
        known_paths = {artifact.relative_path for artifact in run.artifacts}
        if summary_json_path not in known_paths:
            artifact = self._artifact_pointer(
                run_id=run.run_id,
                run_dir=run_dir,
                relative_path=summary_json_path,
                source_role="orchestration_service",
                kind=ArtifactKind.JSON,
                description="auto failure summary payload",
            )
            run.artifacts.append(self._store.add_artifact(run.run_id, artifact))
        if summary_md_path not in known_paths:
            artifact = self._artifact_pointer(
                run_id=run.run_id,
                run_dir=run_dir,
                relative_path=summary_md_path,
                source_role="orchestration_service",
                kind=ArtifactKind.REPORT,
                description="auto failure summary markdown",
            )
            run.artifacts.append(self._store.add_artifact(run.run_id, artifact))
        self._persist_run(run)

    def _detect_generator_project_name(self, *, run_dir: Path) -> str | None:
        src_root = run_dir / "roles" / "generator" / "src"
        if not src_root.exists():
            return None
        for child in sorted(src_root.iterdir()):
            if not child.is_dir():
                continue
            if (child / "__init__.py").exists() and (child / "main.py").exists():
                return child.name
        return None

    def _primary_semantic_text_bundle(self, *, run_dir: Path) -> dict[str, Any]:
        project_name = self._detect_generator_project_name(run_dir=run_dir)
        generator_paths: list[str] = []
        if project_name is not None:
            generator_paths.extend(
                [
                    "roles/generator/README.md",
                    "roles/generator/pyproject.toml",
                    "roles/generator/configs/default.yaml",
                ]
            )
            src_root = run_dir / "roles" / "generator" / "src" / project_name
            if src_root.exists():
                generator_paths.extend(
                    sorted(
                        path.relative_to(run_dir).as_posix()
                        for path in src_root.rglob("*.py")
                    )
                )
        segments: list[str] = []
        used_paths: list[str] = []
        for relative_path in generator_paths:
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
            # AI-ANCHOR: api-primary-semantic-source: semantic alignment for primary
            # runs reads only persisted generator workspace artifacts so condition
            # comparisons use a source-equivalent evidence base.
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

    def _persist_primary_semantic_eval(
        self,
        *,
        run: RunContract,
        run_dir: Path,
        normalized_spec: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        source_bundle = self._primary_semantic_text_bundle(run_dir=run_dir)
        generated_text = str(source_bundle.get("generated_text", ""))
        if normalized_spec is None:
            semantic_eval = {
                "task_id": run.task_id,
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
        else:
            semantic_eval = evaluate_semantic_alignment_from_spec(
                normalized_spec=normalized_spec,
                generated_text=generated_text,
            )
        semantic_eval = {
            **semantic_eval,
            "condition_label": (
                str(_as_mapping(run.config_snapshot).get("condition_label", "")).strip()
                or "spec2vision"
            ),
            "text_source_kind": str(source_bundle.get("source_kind", "none")),
            "text_source_artifact_paths": list(source_bundle.get("artifact_paths", [])),
            "generated_text_char_count": len(generated_text),
            "generated_text_sha256": (
                hashlib.sha256(generated_text.encode("utf-8")).hexdigest()
                if generated_text
                else None
            ),
            "method_note": (
                "Lightweight task-intent proxy grounded in normalized CV-Spec anchors "
                "and persisted primary generation artifacts; diagnostic only."
            ),
        }
        semantic_eval_path = write_json_artifact(
            run_dir, "semantic_eval.json", semantic_eval
        )
        known_paths = {artifact.relative_path for artifact in run.artifacts}
        if semantic_eval_path not in known_paths:
            artifact = self._artifact_pointer(
                run_id=run.run_id,
                run_dir=run_dir,
                relative_path=semantic_eval_path,
                source_role="orchestration_service",
                kind=ArtifactKind.JSON,
                description="deterministic task-intent proxy evaluation",
            )
            run.artifacts.append(self._store.add_artifact(run.run_id, artifact))
        self._persist_run(run)
        return semantic_eval

    def _dominant_diagnostic_signal(
        self,
        *,
        run: RunContract,
        run_dir: Path,
    ) -> tuple[str | None, str | None]:
        summary_path = run_dir / "failure_summary.json"
        if summary_path.exists():
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = {}
            if isinstance(payload, Mapping):
                codes = payload.get("dominant_finding_codes")
                dominant_code = (
                    str(codes[0]).strip()
                    if isinstance(codes, list) and codes and str(codes[0]).strip()
                    else None
                )
                stage = payload.get("dominant_stage")
                dominant_stage = (
                    str(stage).strip()
                    if isinstance(stage, str) and stage.strip()
                    else None
                )
                if dominant_code is not None or dominant_stage is not None:
                    return dominant_code, dominant_stage

        if not run.validation_findings:
            return None, None
        code_counter: Counter[str] = Counter()
        for finding in run.validation_findings:
            code = str(finding.code).strip()
            if code:
                code_counter[code] += 1
        if not code_counter:
            return None, None
        dominant_code = sorted(
            code_counter.items(),
            key=lambda item: (-item[1], item[0]),
        )[0][0]
        stage_counter: Counter[str] = Counter()
        for finding in run.validation_findings:
            if str(finding.code).strip() != dominant_code:
                continue
            stage = (
                str(finding.stage).strip()
                if finding.stage is not None and str(finding.stage).strip()
                else None
            )
            if stage is not None:
                stage_counter[stage] += 1
        dominant_stage = (
            sorted(stage_counter.items(), key=lambda item: (-item[1], item[0]))[0][0]
            if stage_counter
            else None
        )
        return dominant_code, dominant_stage

    def _derive_run_outcome(
        self,
        *,
        run: RunContract,
        run_dir: Path,
        semantic_eval: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        evaluation_profile = _normalize_evaluation_profile(
            _as_mapping(run.config_snapshot).get("evaluation_profile")
        )
        project_name = self._detect_generator_project_name(run_dir=run_dir)
        required_generator_paths = []
        if project_name is not None:
            required_generator_paths = [
                "roles/generator/README.md",
                "roles/generator/pyproject.toml",
                "roles/generator/configs/default.yaml",
                "roles/generator/.gitignore",
                f"roles/generator/src/{project_name}/__init__.py",
                f"roles/generator/src/{project_name}/main.py",
                f"roles/generator/src/{project_name}/pipeline.py",
                f"roles/generator/src/{project_name}/data.py",
                f"roles/generator/src/{project_name}/model.py",
                f"roles/generator/src/{project_name}/eval.py",
            ]
        required_generator_artifacts_present = bool(required_generator_paths) and all(
            (run_dir / relative_path).exists()
            for relative_path in required_generator_paths
        )

        required_tester_paths = [
            "roles/tester/test_plan.md",
            "roles/tester/tests/test_imports.py",
            "roles/tester/tests/test_pipeline_smoke.py",
            "roles/tester/tests/test_intent_contract.py",
            "roles/tester/pytest.ini",
            "roles/tester/run_tests.sh",
        ]
        if evaluation_profile == "critic_stress":
            # AI-ANCHOR: api-run-outcome-stress-contract: stress profile requires
            # the extra deterministic stress-contract test artifact in tester
            # bundles while standard profile semantics remain unchanged.
            required_tester_paths.append(
                "roles/tester/tests/test_pipeline_stress_contract.py"
            )
        required_tester_artifacts_present = all(
            (run_dir / relative_path).exists()
            for relative_path in required_tester_paths
        )

        static_checks_path = run_dir / "roles" / "generator" / "static_checks.json"
        static_checks_payload: Mapping[str, Any] = {}
        if static_checks_path.exists():
            try:
                loaded = json.loads(static_checks_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                loaded = {}
            if isinstance(loaded, Mapping):
                static_checks_payload = loaded
        config_mechanism_switches = _as_mapping(
            _as_mapping(run.config_snapshot).get("mechanism_switches")
        )
        generator_static_preflight_enabled = bool(
            static_checks_payload.get(
                "generator_static_preflight_enabled",
                config_mechanism_switches.get(
                    "generator_static_preflight_enabled",
                    True,
                ),
            )
        )
        generator_static_checks_ran = bool(
            static_checks_payload.get("enabled", bool(static_checks_payload))
        )
        generator_importable = bool(static_checks_payload.get("generator_importable"))
        repair_summary_path = run_dir / "roles" / "generator" / "repair_summary.json"
        repair_summary_payload: Mapping[str, Any] = {}
        if repair_summary_path.exists():
            try:
                loaded = json.loads(repair_summary_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                loaded = {}
            if isinstance(loaded, Mapping):
                repair_summary_payload = loaded
        structural_repair_triggered = bool(
            repair_summary_payload.get(
                "triggered",
                repair_summary_payload.get(
                    "attempted", bool(repair_summary_payload.get("initial_fatal_codes"))
                ),
            )
        )
        structural_repair_attempt_count = int(
            repair_summary_payload.get("attempt_count", 0) or 0
        )
        repair_blocked_by_disabled_setting = bool(
            repair_summary_payload.get("blocked_by_disabled_setting", False)
        )
        post_repair_fatal_codes = repair_summary_payload.get("post_repair_fatal_codes")
        if isinstance(post_repair_fatal_codes, list):
            resolved_fatal_findings_fallback = (
                structural_repair_triggered and len(post_repair_fatal_codes) == 0
            )
        else:
            resolved_fatal_findings_fallback = bool(
                repair_summary_payload.get("succeeded", False)
            )
        structural_repair_resolved_fatal_findings = bool(
            repair_summary_payload.get(
                "resolved_fatal_findings",
                resolved_fatal_findings_fallback,
            )
        )
        generator_retry_count = 0
        role_retry_count = 0
        for step in run.role_progression:
            try:
                step_retry_count = max(0, int(step.attempt_index or 0))
            except (TypeError, ValueError):
                step_retry_count = 0
            role_retry_count += step_retry_count
            if step.role == AgentRole.GENERATOR:
                generator_retry_count = max(generator_retry_count, step_retry_count)

        tests_generated = all(
            (run_dir / relative_path).exists()
            for relative_path in (
                "roles/tester/tests/test_imports.py",
                "roles/tester/tests/test_pipeline_smoke.py",
                "roles/tester/tests/test_intent_contract.py",
                *(
                    ("roles/tester/tests/test_pipeline_stress_contract.py",)
                    if evaluation_profile == "critic_stress"
                    else ()
                ),
            )
        )
        tests_executed = False
        tests_passed = False
        core_checks_passed = False
        generated_tests_passed = False
        test_report_path = run_dir / "roles" / "tester" / "test_report.json"
        if test_report_path.exists():
            try:
                report_payload = json.loads(
                    test_report_path.read_text(encoding="utf-8")
                )
            except json.JSONDecodeError:
                report_payload = {}
            status = (
                str(report_payload.get("status", "")).strip().lower()
                if isinstance(report_payload, Mapping)
                else ""
            )
            tests_executed = status in {"passed", "failed", "passed_core_checks"}
            core_checks_payload = (
                _as_mapping(report_payload.get("core_checks"))
                if isinstance(report_payload, Mapping)
                else {}
            )
            generated_tests_payload = (
                _as_mapping(report_payload.get("generated_tests"))
                if isinstance(report_payload, Mapping)
                else {}
            )
            core_status = str(core_checks_payload.get("status", "")).strip().lower()
            generated_status = (
                str(generated_tests_payload.get("status", status)).strip().lower()
            )
            if core_status in {"passed", "failed"}:
                core_checks_passed = core_status == "passed"
            else:
                core_checks_passed = status in {"passed", "passed_core_checks"}
            generated_tests_passed = generated_status == "passed"
            tests_passed = core_checks_passed
            tests_executed = tests_executed or generated_status in {"passed", "failed"}

        pipeline_runnable = bool(generator_importable and core_checks_passed)
        spec_violation_codes = {
            "SPEC_REQUIRED_FIELD_MISSING",
            "SPEC_REQUIRED_ARTIFACT_MISSING",
            "SPEC_VALIDATION_ERROR",
            "CONTRACT_OUTPUT_MISSING",
        }
        spec_constraints_heuristically_satisfied = not any(
            str(finding.code).strip() in spec_violation_codes
            for finding in run.validation_findings
        )
        dominant_diagnostic_code, dominant_diagnostic_stage = (
            self._dominant_diagnostic_signal(
                run=run,
                run_dir=run_dir,
            )
        )
        blocker_code: str | None = None
        blocker_stage: str | None = None
        # AI-ANCHOR: api-outcome-blocker-vs-diagnostic: keep reviewer-facing
        # blocker fields reserved for terminal/non-passing outcomes while
        # preserving dominant diagnostics for successful advisory analysis.
        if run.status == RunStatus.FAILED:
            blocker_code = dominant_diagnostic_code or "ROLE_EXECUTION_FAILED"
            blocker_stage = dominant_diagnostic_stage
        elif not tests_passed:
            blocker_code = dominant_diagnostic_code
            blocker_stage = dominant_diagnostic_stage
        artifact_complete = bool(
            required_generator_artifacts_present
            and required_tester_artifacts_present
            and (generator_static_checks_ran or not generator_static_preflight_enabled)
            and tests_generated
        )
        semantic_aligned = (
            None if semantic_eval is None else semantic_eval.get("aligned")
        )
        semantic_available = isinstance(semantic_aligned, bool)
        return {
            "evaluation_profile": evaluation_profile,
            "artifact_complete": artifact_complete,
            "required_generator_artifacts_present": required_generator_artifacts_present,
            "required_tester_artifacts_present": required_tester_artifacts_present,
            "generator_static_preflight_enabled": (generator_static_preflight_enabled),
            "generator_static_checks_ran": generator_static_checks_ran,
            "generator_importable": generator_importable,
            "tests_generated": tests_generated,
            "tests_executed": tests_executed,
            "tests_passed": tests_passed,
            "core_checks_passed": core_checks_passed,
            "generated_tests_passed": generated_tests_passed,
            "structural_repair_triggered": structural_repair_triggered,
            "structural_repair_attempt_count": structural_repair_attempt_count,
            "structural_repair_resolved_fatal_findings": (
                structural_repair_resolved_fatal_findings
            ),
            "repair_blocked_by_disabled_setting": repair_blocked_by_disabled_setting,
            "generator_retry_count": generator_retry_count,
            "role_retry_count": role_retry_count,
            "pipeline_runnable": pipeline_runnable,
            "spec_constraints_heuristically_satisfied": spec_constraints_heuristically_satisfied,
            "dominant_failure_code": blocker_code,
            "dominant_stage": blocker_stage,
            "dominant_diagnostic_code": dominant_diagnostic_code,
            "dominant_diagnostic_stage": dominant_diagnostic_stage,
            "task_semantically_aligned": semantic_aligned,
            "semantic_alignment_available": semantic_available,
            "semantic_alignment_status": (
                "unavailable"
                if semantic_eval is None
                else str(semantic_eval.get("status", "unavailable"))
            ),
        }

    def _emit_run_outcome(
        self,
        *,
        run: RunContract,
        run_dir: Path,
        normalized_spec: Mapping[str, Any] | None,
    ) -> None:
        # AI-ANCHOR: api-run-outcome: emit deterministic lightweight phase-2 run-level outcome signals from persisted artifacts and findings.
        semantic_eval = self._persist_primary_semantic_eval(
            run=run,
            run_dir=run_dir,
            normalized_spec=normalized_spec,
        )
        outcome_payload = self._derive_run_outcome(
            run=run,
            run_dir=run_dir,
            semantic_eval=semantic_eval,
        )
        outcome_path = write_json_artifact(run_dir, "run_outcome.json", outcome_payload)
        known_paths = {artifact.relative_path for artifact in run.artifacts}
        if outcome_path not in known_paths:
            artifact = self._artifact_pointer(
                run_id=run.run_id,
                run_dir=run_dir,
                relative_path=outcome_path,
                source_role="orchestration_service",
                kind=ArtifactKind.JSON,
                description="deterministic run-level outcome summary",
            )
            run.artifacts.append(self._store.add_artifact(run.run_id, artifact))
        self._persist_run(run)

    def create_run(
        self,
        *,
        task_id: str,
        spec: Mapping[str, Any] | None,
        spec_text: str | None,
        source_format: str,
        dry_run: bool,
        repeat_index: int = 0,
        repeat_count: int = 1,
        repeat_seed: int | str | None = None,
        repeat_group_id: str | None = None,
        condition_label: str | None = None,
        evaluation_profile: str | None = None,
        disabled_roles: Sequence[str | AgentRole] | None = None,
        mechanism_switches: Mapping[str, Any] | None = None,
        wave_id: str | None = None,
        history_snapshot: Mapping[str, Any] | None = None,
        history_snapshot_ref: str | None = None,
    ) -> RunContract:
        now = _utc_now()
        run_id = f"run-{uuid4().hex[:12]}"
        run_dir = self._artifact_root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        normalized_disabled_roles = _normalize_disabled_roles(disabled_roles)
        normalized_mechanism_switches = _normalize_mechanism_switches(
            mechanism_switches
        )
        resolved_condition_label = (
            str(condition_label).strip() if condition_label else "spec2vision"
        ) or "spec2vision"
        resolved_evaluation_profile = _normalize_evaluation_profile(evaluation_profile)
        normalized_wave_id = None if wave_id is None else str(wave_id).strip() or None
        history_snapshot_payload = _as_mapping(history_snapshot)
        history_limit = max(
            1,
            int(history_snapshot_payload.get("history_limit", 10) or 10),
        )
        history_context = {
            "source": (
                "frozen_wave_snapshot" if history_snapshot_payload else "live_run_store"
            ),
            "snapshot_ref": (
                None
                if history_snapshot_ref is None
                else str(history_snapshot_ref).strip() or None
            ),
            "history_limit": history_limit,
            "history_context_enabled": bool(
                normalized_mechanism_switches.get("history_context_enabled", True)
            ),
        }

        normalized_spec, validation_findings, spec_version = self.parse_and_validate(
            spec=spec,
            spec_text=spec_text,
            source_format=source_format,
            run_id=run_id,
        )
        normalized_runtime_snapshot = _normalize_snapshot_value(
            self._runtime_config_snapshot
        )
        run_config_snapshot: dict[str, Any]
        if isinstance(normalized_runtime_snapshot, Mapping):
            run_config_snapshot = {
                str(key): normalized_runtime_snapshot[key]
                for key in sorted(normalized_runtime_snapshot)
            }
        else:
            run_config_snapshot = {
                "runtime_config_snapshot": normalized_runtime_snapshot,
            }
        run_config_snapshot.update(
            _normalize_repeat_metadata(
                repeat_index=repeat_index,
                repeat_count=repeat_count,
                repeat_seed=repeat_seed,
                repeat_group_id=repeat_group_id,
                condition_label=resolved_condition_label,
            )
        )
        run_config_snapshot.update(
            {
                "mode": resolved_condition_label,
                "condition_label": resolved_condition_label,
                "evaluation_profile": resolved_evaluation_profile,
                "disabled_roles": normalized_disabled_roles,
                "planned_roles": self._runtime.plan_execution(
                    disabled_roles=normalized_disabled_roles
                ),
                "mechanism_switches": normalized_mechanism_switches,
                "wave_id": normalized_wave_id,
                "history_context": history_context,
            }
        )
        run = RunContract(
            run_id=run_id,
            task_id=task_id,
            status=RunStatus.VALIDATING,
            cv_spec_version=spec_version or "unknown",
            config_snapshot=run_config_snapshot,
            created_at=now,
            updated_at=now,
            validation_findings=validation_findings,
        )
        self._persist_run(run)
        experiment_manifest_path = self._freeze_experiment_manifest(
            run=run,
            run_dir=run_dir,
            normalized_spec=normalized_spec,
            disabled_roles=normalized_disabled_roles,
            mechanism_switches=normalized_mechanism_switches,
        )
        run.artifacts.append(
            self._artifact_pointer(
                run_id=run_id,
                run_dir=run_dir,
                relative_path=experiment_manifest_path,
                source_role="orchestration_service",
                kind=ArtifactKind.JSON,
                description="per-run reproducibility experiment manifest",
            )
        )
        self._persist_run(run)

        if normalized_spec is None or any(
            finding.severity == FindingSeverity.ERROR for finding in validation_findings
        ):
            run.status = RunStatus.FAILED
            run.error_message = "spec validation failed"
            self._persist_run(run)
            self._finalize_failure_summary(
                run=run,
                run_dir=run_dir,
                normalized_spec=normalized_spec,
                mode=resolved_condition_label,
            )
            self._emit_run_outcome(
                run=run,
                run_dir=run_dir,
                normalized_spec=normalized_spec,
            )
            return run

        run.status = RunStatus.PLANNING
        if dry_run:
            run.logs.append(
                "dry_run flag provided; phase2 still executes real artifact generation."
            )
        self._persist_run(run)

        run.status = RunStatus.RUNNING
        self._persist_run(run)
        if history_snapshot_payload:
            resolved_run_history = _prepend_current_run_history(
                run_id=run_id,
                task_id=task_id,
                status=run.status.value,
                updated_at=run.updated_at,
                frozen_history_rows=_normalized_history_rows(
                    history_snapshot_payload.get("run_history")
                ),
                limit=history_limit,
            )
            resolved_failure_patterns = _normalized_history_rows(
                history_snapshot_payload.get("failure_patterns")
            )
        else:
            resolved_run_history = self._recent_run_history(limit=history_limit)
            resolved_failure_patterns = self._recent_failure_patterns(
                limit=history_limit
            )
        # AI-ANCHOR: api-history-context-ablation: primary ablation variants can
        # disable historical/failure-pattern context while preserving the same
        # role spine and runtime implementation for fair component-isolation.
        if not bool(normalized_mechanism_switches.get("history_context_enabled", True)):
            resolved_run_history = []
            resolved_failure_patterns = []
        execution_result = self._runtime.run_execution(
            run_id=run_id,
            task_id=task_id,
            spec=normalized_spec,
            artifact_root=run_dir,
            run_history=resolved_run_history,
            failure_patterns=resolved_failure_patterns,
            disabled_roles=normalized_disabled_roles,
            mechanism_switches=normalized_mechanism_switches,
            evaluation_profile=resolved_evaluation_profile,
        )
        run.logs.extend(
            [
                bounded_log(str(line), max_chars=50000)
                for line in execution_result.log_lines
            ]
        )
        run.role_progression = []
        seen_paths: set[str] = {artifact.relative_path for artifact in run.artifacts}
        for step in execution_result.steps:
            step_metadata = (
                dict(step.metadata) if isinstance(step.metadata, Mapping) else {}
            )
            step_artifacts = [
                self._artifact_pointer(
                    run_id=run_id,
                    run_dir=run_dir,
                    relative_path=artifact_path,
                    source_role=step.role,
                )
                for artifact_path in step.artifacts
            ]
            role_step = RoleExecutionStep(
                role=_to_agent_role(step.role),
                summary=step.summary,
                artifacts=step_artifacts,
                handoff_to=step.handoff_to,
                log=(
                    None
                    if step.log is None
                    else bounded_log(str(step.log), max_chars=50000)
                ),
                status=_to_role_step_status(step.status),
                attempt_index=step.attempt_index,
                attempt_count=step.attempt_count,
                duration_ms=step.duration_ms,
                started_at=step.started_at,
                ended_at=step.ended_at,
                input_summary={
                    "prompt_chars": step.prompt_chars,
                    "context_chars": step.context_chars,
                    "output_chars": step.output_chars,
                    "estimated_tokens_prompt": step.estimated_tokens_prompt,
                    "estimated_tokens_output": step.estimated_tokens_output,
                    "llm_call_count": int(step_metadata.get("llm_call_count") or 0),
                    "llm_latency_ms": float(step_metadata.get("llm_latency_ms") or 0.0),
                    "llm_prompt_tokens": int(
                        step_metadata.get("llm_prompt_tokens") or 0
                    ),
                    "llm_completion_tokens": int(
                        step_metadata.get("llm_completion_tokens") or 0
                    ),
                    "llm_total_tokens": int(step_metadata.get("llm_total_tokens") or 0),
                    "llm_tokens_estimated": bool(
                        step_metadata.get("llm_tokens_estimated") or False
                    ),
                    "llm_retry_attempts": int(
                        step_metadata.get("llm_retry_attempts") or 0
                    ),
                    "llm_retryable": bool(step_metadata.get("llm_retryable") or False),
                    "llm_retry_exhausted": bool(
                        step_metadata.get("llm_retry_exhausted") or False
                    ),
                    "llm_succeeded_after_retry": bool(
                        step_metadata.get("llm_succeeded_after_retry") or False
                    ),
                    "llm_failure_classification": str(
                        step_metadata.get("llm_failure_classification") or "none"
                    ),
                    "llm_last_error_type": str(
                        step_metadata.get("llm_last_error_type") or ""
                    ),
                    "llm_last_error_message_excerpt": str(
                        step_metadata.get("llm_last_error_message_excerpt") or ""
                    ),
                    "llm_retry_delay_schedule_used": (
                        [
                            float(item)
                            for item in step_metadata.get(
                                "llm_retry_delay_schedule_used",
                                [],
                            )
                            if isinstance(item, int | float)
                        ]
                        if isinstance(
                            step_metadata.get("llm_retry_delay_schedule_used"),
                            list,
                        )
                        else []
                    ),
                },
            )
            self._store.append_step(run_id, role_step)
            run.role_progression.append(role_step)
            step_findings = self._extract_role_findings(run_id=run_id, step=step)
            if step_findings:
                self._ingest_findings(run=run, findings=step_findings)
            for artifact in step_artifacts:
                if artifact.path in seen_paths:
                    continue
                seen_paths.add(artifact.path)
                persisted_artifact = self._store.add_artifact(run_id, artifact)
                run.artifacts.append(persisted_artifact)
        self._persist_run(run)

        if execution_result.halted:
            run.status = RunStatus.FAILED
            run.error_message = execution_result.halt_reason or "runtime halted"
            self._persist_run(run)
            self._finalize_failure_summary(
                run=run,
                run_dir=run_dir,
                normalized_spec=normalized_spec,
                mode=resolved_condition_label,
            )
            self._emit_run_outcome(
                run=run,
                run_dir=run_dir,
                normalized_spec=normalized_spec,
            )
            return run

        run.status = RunStatus.VERIFYING
        self._persist_run(run)
        verifier_findings = run_verification_checks(normalized_spec)
        meta_findings = analyze_logic(
            spec_text or str(normalized_spec), spec=normalized_spec
        )
        contract_findings = [
            _to_contract_finding(
                finding.as_dict(),
                run_id=run_id,
                stage="verification",
                role="verification_meta",
                timestamp=_utc_now(),
                source=finding.source,
            )
            for finding in [*verifier_findings, *meta_findings]
        ]
        self._ingest_findings(run=run, findings=contract_findings)
        run.verification_report = _verification_report(contract_findings)
        self._persist_run(run)

        run.status = RunStatus.EVALUATING
        self._persist_run(run)
        score_card = _score_from_findings(run.validation_findings)
        scorecard_payload = score_card.model_dump()
        heuristic_passed = (
            scorecard_payload["task_success"] >= 0.7
            and scorecard_payload["spec_compliance"] >= 0.7
        )
        run.evaluation_report = EvaluationReport(
            scorecard=scorecard_payload,
            passed=heuristic_passed,
            gate_results={
                "functional_success": scorecard_payload["task_success"] >= 0.7,
                "spec_compliance": scorecard_payload["spec_compliance"] >= 0.7,
                "maintainability": scorecard_payload["maintainability"] >= 0.65,
            },
            notes=[
                "Phase 2 evaluation uses deterministic heuristic scoring.",
                "Heuristic gate signals are advisory only in Phase 2 and do not block run completion.",
            ],
            generated_at=_utc_now(),
        )
        runtime_step_failed = any(
            step.status in {RoleStepStatus.FAILED, RoleStepStatus.HALTED}
            for step in run.role_progression
        )
        run.status = RunStatus.FAILED if runtime_step_failed else RunStatus.COMPLETED
        if runtime_step_failed and not run.error_message:
            run.error_message = "runtime contained failed role steps"
        self._persist_run(run)
        self._finalize_failure_summary(
            run=run,
            run_dir=run_dir,
            normalized_spec=normalized_spec,
            mode=resolved_condition_label,
        )
        self._emit_run_outcome(
            run=run,
            run_dir=run_dir,
            normalized_spec=normalized_spec,
        )
        return run

    def get_run(self, run_id: str) -> RunContract | None:
        try:
            return self._store.get_run(run_id)
        except KeyError:
            return None

    def list_runs(self, limit: int = 25) -> list[RunContract]:
        return self._store.list_runs(limit=limit)

    def get_evaluation(self, run_id: str) -> EvaluationReport | None:
        try:
            run = self._store.get_run(run_id)
        except KeyError:
            return None
        return run.evaluation_report

    def reset(self) -> None:
        self._store.clear()


_SERVICE = OrchestrationService()


def get_orchestration_service() -> OrchestrationService:
    return _SERVICE
