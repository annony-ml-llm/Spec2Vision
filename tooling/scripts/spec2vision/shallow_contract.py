from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

try:
    from spec2vision_cv_spec import normalize_task_type
except ModuleNotFoundError:
    sys.path.insert(
        0,
        str(
            Path(__file__).resolve().parents[3]
            / "packages"
            / "python"
            / "spec2vision-cv-spec"
            / "src"
        ),
    )
    from spec2vision_cv_spec import normalize_task_type  # type: ignore


_DISALLOWED_SHALLOW_MARKERS = (
    "mock metric",
    "mock metrics",
    "mock evaluation",
    "mock evaluation metrics",
    "mocking evaluation",
    "mocking evaluation metrics",
    "mocking metrics",
    "simulated metric",
    "placeholder metric",
    "dummy metric",
    "fake metric",
    "hardcoded metric",
    "mock data for dry run",
)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    return []


def _nonempty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _safe_load_yaml(path: Path) -> Mapping[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return {}
    if isinstance(payload, Mapping):
        return payload
    return {}


def _normalize_task_type(value: Any) -> str:
    # AI-ANCHOR: phase2-shallow-contract-task-family-normalization: reuse the
    # shared CV-Spec task taxonomy so shallow checks stay aligned with native
    # task-family extensions instead of preserving a stale local alias map.
    return normalize_task_type(value)


def _expected_metrics(task_spec: Mapping[str, Any]) -> list[str]:
    quality = _as_mapping(task_spec.get("quality"))
    eval_block = _as_mapping(task_spec.get("eval"))
    metrics = _as_list(eval_block.get("metrics")) or _as_list(quality.get("metrics"))
    deduped: list[str] = []
    seen: set[str] = set()
    for item in metrics:
        text = str(item).strip().lower()
        if not text or text in seen:
            continue
        seen.add(text)
        deduped.append(text)
    return deduped


def _observed_metrics(config_payload: Mapping[str, Any]) -> list[str]:
    eval_block = _as_mapping(config_payload.get("eval"))
    quality = _as_mapping(config_payload.get("quality"))
    observed: list[str] = []
    seen: set[str] = set()
    for candidate in (
        _as_list(eval_block.get("metrics")),
        _as_list(quality.get("metrics")),
        _as_list(config_payload.get("metrics")),
    ):
        for item in candidate:
            text = str(item).strip().lower()
            if not text or text in seen:
                continue
            seen.add(text)
            observed.append(text)
    return observed


def _dataset_signal_count(config_payload: Mapping[str, Any]) -> int:
    signals: set[str] = set()
    for key in ("dataset_path", "data_path", "train_path", "val_path"):
        value = config_payload.get(key)
        if _nonempty_text(value):
            signals.add(str(value).strip())
    dataset = _as_mapping(config_payload.get("dataset"))
    data = _as_mapping(config_payload.get("data"))
    for mapping in (dataset, data):
        for key in ("path", "root", "dataset_path", "train_path", "val_path"):
            value = mapping.get(key)
            if _nonempty_text(value):
                signals.add(str(value).strip())
    for collection in (
        _as_list(config_payload.get("datasets")),
        _as_list(data.get("datasets")),
    ):
        for entry in collection:
            entry_map = _as_mapping(entry)
            for key in ("path", "root", "train_path", "val_path"):
                value = entry_map.get(key)
                if _nonempty_text(value):
                    signals.add(str(value).strip())
    return len(signals)


def _baseline_generator_workspace_roots(run_dir: Path) -> tuple[Path, ...]:
    # AI-ANCHOR: phase2-shallow-contract-baseline-workspaces: keep baseline
    # generator workspace discovery centralized so new executable single-agent
    # baselines do not silently miss config/source checks in the shallow gate.
    return (
        run_dir / "baselines" / "coding_agent_spec_aware" / "workspace" / "generator",
        run_dir / "baselines" / "coding_agent" / "workspace" / "generator",
        run_dir
        / "baselines"
        / "single_agent_source_spec"
        / "workspace"
        / "generator",
        run_dir / "baselines" / "single_agent_fullspec" / "workspace" / "generator",
    )


def _discover_config_path(run_dir: Path) -> Path | None:
    candidates = (run_dir / "roles" / "generator" / "configs" / "default.yaml",) + tuple(
        workspace_root / "configs" / "default.yaml"
        for workspace_root in _baseline_generator_workspace_roots(run_dir)
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _source_root(run_dir: Path) -> Path | None:
    candidates = (run_dir / "roles" / "generator" / "src",) + tuple(
        workspace_root / "src"
        for workspace_root in _baseline_generator_workspace_roots(run_dir)
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _source_corpus(source_root: Path | None) -> tuple[str, list[str]]:
    if source_root is None or not source_root.exists():
        return "", []
    snippets: list[str] = []
    refs: list[str] = []
    for path in sorted(source_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".py":
            continue
        if path.name not in {"main.py", "eval.py", "pipeline.py"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        refs.append(path.as_posix())
        snippets.append(text.lower())
    return "\n".join(snippets), refs


def _observed_task_type(config_payload: Mapping[str, Any]) -> str:
    task = _as_mapping(config_payload.get("task"))
    pipeline = _as_mapping(config_payload.get("pipeline"))
    model = _as_mapping(config_payload.get("model"))
    for value in (
        config_payload.get("task_type"),
        task.get("type"),
        pipeline.get("task_type"),
        model.get("type"),
        pipeline.get("model_family"),
    ):
        normalized = _normalize_task_type(value)
        if normalized:
            return normalized
    # AI-ANCHOR: phase2-shallow-contract-task-family-inference: infer task
    # family from declared metric vocabulary when explicit task_type signals
    # are missing so checks stay deterministic for legacy bundles.
    for metric in _observed_metrics(config_payload):
        normalized = _normalize_task_type(metric)
        if normalized:
            return normalized
    return ""


def _minimum_metric_overlap(expected_metrics: Sequence[str]) -> int:
    if not expected_metrics:
        return 0
    if len(expected_metrics) == 1:
        return 1
    return min(2, len(expected_metrics))


def _condition_from_run(run_dir: Path) -> str:
    experiment_manifest = run_dir / "experiment" / "experiment_manifest.json"
    if experiment_manifest.exists():
        try:
            manifest_payload = json.loads(experiment_manifest.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            manifest_payload = {}
        manifest_mapping = _as_mapping(manifest_payload)
        experiment_repeat = _as_mapping(manifest_mapping.get("experiment_repeat"))
        orchestration_variant = _as_mapping(
            manifest_mapping.get("orchestration_variant")
        )
        # AI-ANCHOR: phase2-shallow-contract-condition-detection: prefer the
        # frozen experiment manifest condition label for primary runs because
        # run-* bundles may not include run.json and fallback names hide
        # spec2vision_no_critic as spec2vision.
        for candidate in (
            experiment_repeat.get("condition_label"),
            orchestration_variant.get("condition_label"),
        ):
            explicit = str(candidate or "").strip()
            if explicit:
                return explicit

    run_payload = {}
    for candidate in (
        run_dir / "run.json",
        run_dir / "baselines" / "coding_agent_spec_aware" / "run.json",
        run_dir / "baselines" / "coding_agent" / "run.json",
        run_dir / "baselines" / "single_agent_source_spec" / "run.json",
        run_dir / "baselines" / "single_agent_fullspec" / "run.json",
        run_dir / "baselines" / "naive_prompt" / "run.json",
    ):
        if not candidate.exists():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            payload = {}
        if isinstance(payload, Mapping):
            run_payload = dict(payload)
            break
    snapshot = _as_mapping(_as_mapping(run_payload).get("config_snapshot"))
    explicit = str(snapshot.get("condition_label", "")).strip()
    if explicit:
        return explicit
    mode = str(snapshot.get("mode", "")).strip()
    if mode:
        return mode
    run_id = run_dir.name
    if run_id.startswith("baseline-coding-spec-aware-"):
        return "coding_agent_spec_aware"
    if run_id.startswith("baseline-coding-"):
        return "coding_agent"
    if run_id.startswith("baseline-source-spec-") or run_id.startswith(
        "baseline-single-agent-source-spec-"
    ):
        return "single_agent_source_spec"
    if run_id.startswith("baseline-fullspec-") or run_id.startswith(
        "baseline-single-agent-fullspec-"
    ):
        return "single_agent_fullspec"
    if run_id.startswith("baseline-naive-"):
        return "naive_prompt"
    return "spec2vision"


def evaluate_shallow_contract(
    *,
    run_dir: Path,
    task_spec: Mapping[str, Any] | None,
) -> dict[str, Any]:
    condition = _condition_from_run(run_dir)
    applicable = condition != "naive_prompt"
    if not applicable:
        return {
            "run_id": run_dir.name,
            "condition": condition,
            "applicable": False,
            "passed": True,
            "findings": [],
            "checks": {},
            "evidence_paths": [],
        }

    findings: list[dict[str, Any]] = []
    evidence_paths: list[str] = []
    config_path = _discover_config_path(run_dir)
    if config_path is None:
        findings.append(
            {
                "code": "SHALLOW_CONTRACT_CONFIG_MISSING",
                "severity": "error",
                "message": "default.yaml not found in expected generator workspace paths",
            }
        )
        return {
            "run_id": run_dir.name,
            "condition": condition,
            "applicable": True,
            "passed": False,
            "findings": findings,
            "checks": {
                "config_present": False,
            },
            "evidence_paths": evidence_paths,
        }

    evidence_paths.append(config_path.as_posix())
    config_payload = _safe_load_yaml(config_path)
    expected = _as_mapping(task_spec)
    expected_metrics = _expected_metrics(expected)
    observed_metrics = _observed_metrics(config_payload)
    overlap = sorted(set(expected_metrics).intersection(set(observed_metrics)))
    minimum_overlap = _minimum_metric_overlap(expected_metrics)

    dataset_signal_count = _dataset_signal_count(config_payload)
    if dataset_signal_count <= 0:
        findings.append(
            {
                "code": "SHALLOW_CONTRACT_DATASET_SIGNAL_MISSING",
                "severity": "error",
                "message": "config does not declare non-placeholder dataset/data paths",
            }
        )
    if expected_metrics and not observed_metrics:
        findings.append(
            {
                "code": "SHALLOW_CONTRACT_EVAL_METRICS_MISSING",
                "severity": "error",
                "message": "config does not declare eval metrics required by task spec",
            }
        )
    if len(overlap) < minimum_overlap:
        findings.append(
            {
                "code": "SHALLOW_CONTRACT_EXPECTED_METRIC_OVERLAP_LOW",
                "severity": "error",
                "message": (
                    "config eval metrics overlap with spec metrics below deterministic "
                    f"minimum ({len(overlap)} < {minimum_overlap})"
                ),
                "details": {
                    "expected_metrics": expected_metrics,
                    "observed_metrics": observed_metrics,
                    "overlap": overlap,
                },
            }
        )

    expected_task_type = _normalize_task_type(
        _as_mapping(expected.get("task")).get("type")
    )
    observed_task_type = _observed_task_type(config_payload)
    if (
        expected_task_type
        and observed_task_type
        and expected_task_type != observed_task_type
    ):
        findings.append(
            {
                "code": "SHALLOW_CONTRACT_TASK_FAMILY_MISMATCH",
                "severity": "error",
                "message": (
                    "observed task-family signal does not match spec task type "
                    f"({observed_task_type} != {expected_task_type})"
                ),
            }
        )

    source_root = _source_root(run_dir)
    source_corpus, source_refs = _source_corpus(source_root)
    evidence_paths.extend(source_refs)
    marker_hits = sorted(
        marker for marker in _DISALLOWED_SHALLOW_MARKERS if marker in source_corpus
    )
    if marker_hits:
        findings.append(
            {
                "code": "SHALLOW_CONTRACT_MOCK_OR_SIMULATION_MARKERS",
                "severity": "error",
                "message": "source contains mock/simulated placeholder markers",
                "details": {"markers": marker_hits},
            }
        )

    # AI-ANCHOR: phase2-shallow-contract-gate: this deterministic gate is
    # reported as an additional quality signal and does not mutate legacy
    # run_outcome success semantics.
    passed = not findings
    return {
        "run_id": run_dir.name,
        "condition": condition,
        "applicable": True,
        "passed": passed,
        "findings": findings,
        "checks": {
            "config_present": True,
            "dataset_signal_count": dataset_signal_count,
            "expected_metric_count": len(expected_metrics),
            "observed_metric_count": len(observed_metrics),
            "expected_metric_overlap_count": len(overlap),
            "expected_metric_overlap_minimum": minimum_overlap,
            "expected_metrics": expected_metrics,
            "observed_metrics": observed_metrics,
            "metric_overlap": overlap,
            "expected_task_type": expected_task_type,
            "observed_task_type": observed_task_type,
            "shallow_marker_hits": marker_hits,
        },
        "evidence_paths": sorted(set(evidence_paths)),
    }
