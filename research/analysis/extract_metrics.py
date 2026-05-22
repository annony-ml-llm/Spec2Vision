from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from spec2vision_core.failures import (
    FAILURE_CATEGORIES,
    classify_failure,
    normalize_findings,
)

try:
    from research.analysis.rate_intervals import aggregate_boolean_rate
    from research.analysis.run_bundle_metadata import (
        load_bundle_metadata,
        semantic_eval_payload as _shared_semantic_eval_payload,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from research.analysis.rate_intervals import aggregate_boolean_rate  # type: ignore
    from research.analysis.run_bundle_metadata import (  # type: ignore
        load_bundle_metadata,
        semantic_eval_payload as _shared_semantic_eval_payload,
    )

SUCCESS_RATES_COLUMNS = (
    "mode",
    "task_id",
    "total_runs",
    "completed_runs",
    "failed_runs",
    "success_rate_pct",
)

FAILURE_FREQUENCIES_COLUMNS = (
    "mode",
    "task_id",
    "failure_category",
    "count",
    "pct_of_failed_runs",
)

FAILURE_BY_STAGE_COLUMNS = (
    "mode",
    "task_id",
    "dominant_stage",
    "count",
)

FAILURE_BY_ROLE_COLUMNS = (
    "mode",
    "task_id",
    "dominant_role",
    "count",
)

TIME_TOKEN_COLUMNS = (
    "mode",
    "task_id",
    "run_count",
    "telemetry_coverage_runs",
    "total_duration_ms",
    "mean_duration_ms",
    "total_llm_call_count",
    "mean_llm_call_count",
    "total_estimated_tokens_prompt",
    "total_estimated_tokens_output",
    "total_estimated_tokens",
    "mean_estimated_tokens",
    "tokens_per_completed_run",
    "tokens_per_core_runnable_run",
    "time_per_core_runnable_run_ms",
    "tokens_are_estimated",
)

DOMINANT_FAILURE_COLUMNS = (
    "mode",
    "task_id",
    "dominant_finding_code",
    "count",
)

NORMALIZED_OUTCOME_COLUMNS = (
    "mode",
    "condition",
    "task_id",
    "run_id",
    "repeat_index",
    "repeat_seed",
    "repeat_group_id",
    "wave_id",
    "evaluation_profile",
    "status",
    "label_category",
    "label_source",
    "label_confidence",
    "semantic_alignment_status",
    "semantic_alignment_passed",
    "transport_completed",
    "artifact_complete",
    "core_runnable",
    "generated_tests_passed",
    "full_test_success",
    "strict_contract_success",
    "strict_delivery_success",
    "advisory_warning_present",
    "dominant_blocker_code",
    "dominant_blocker_stage",
    "dominant_diagnostic_code",
    "dominant_diagnostic_stage",
    "raw_pipeline_runnable",
    "raw_tests_passed",
    "raw_generated_tests_passed",
    "raw_core_checks_passed",
    "raw_structural_repair_triggered",
    "raw_structural_repair_attempt_count",
    "raw_structural_repair_resolved_fatal_findings",
    "raw_repair_blocked_by_disabled_setting",
    "raw_generator_retry_count",
    "raw_role_retry_count",
    "run_outcome_path",
    "failure_summary_path",
    "stress_trace_path",
)

BUDGET_BY_CONDITION_COLUMNS = (
    "mode",
    "run_count",
    "telemetry_coverage_runs",
    "total_duration_ms",
    "mean_duration_ms",
    "total_llm_call_count",
    "mean_llm_call_count",
    "total_prompt_tokens",
    "total_completion_tokens",
    "total_tokens",
    "mean_total_tokens",
    "tokens_per_completed_run",
    "tokens_per_core_runnable_run",
    "time_per_core_runnable_run_ms",
    "tokens_are_estimated",
)

PRIMARY_ROLE_BUDGET_COLUMNS = (
    "role",
    "run_count",
    "total_duration_ms",
    "mean_duration_ms",
    "total_llm_call_count",
    "total_prompt_tokens",
    "total_completion_tokens",
    "total_tokens",
    "tokens_are_estimated",
)

BEST_ATTEMPT_COLUMNS = (
    "mode",
    "run_id",
    "task_id",
    "status",
    "evaluated_attempt_index",
    "terminal_failure_code",
    "last_attempt_failure_code",
    "best_attempt_failure_code",
    "best_attempt_importable",
    "best_attempt_core_runnable",
    "best_attempt_generated_tests_passed",
    "best_attempt_full_test_success",
    "best_attempt_pipeline_runnable",
    "terminal_importable",
    "terminal_core_runnable",
    "terminal_generated_tests_passed",
    "terminal_full_test_success",
    "terminal_pipeline_runnable",
    "regressed_after_best_attempt",
)

# AI-ANCHOR: analysis-shared-baseline-mode-map: keep executable baseline
# routing centralized so new coding-agent-family conditions inherit the same
# trace lookup, outcome derivation, and best-attempt analysis behavior.
BASELINE_SUBDIR_BY_MODE = {
    "coding_agent": "coding_agent",
    "coding_agent_spec_aware": "coding_agent_spec_aware",
    "single_agent_source_spec": "single_agent_source_spec",
    "single_agent_fullspec": "single_agent_fullspec",
    "naive_prompt": "naive_prompt",
}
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
BASELINE_DISCOVERY_ORDER = (
    "coding_agent_spec_aware",
    "single_agent_source_spec",
    "single_agent_fullspec",
    "coding_agent",
    "naive_prompt",
)
CODING_STYLE_BASELINE_MODES = frozenset(
    {"coding_agent", "coding_agent_spec_aware", "single_agent_source_spec"}
)
RUNNABLE_SINGLE_AGENT_BASELINE_MODES = frozenset(
    {*CODING_STYLE_BASELINE_MODES, "single_agent_fullspec"}
)

DIAGNOSTIC_QUALITY_COLUMNS = (
    "mode",
    "task_id",
    "run_id",
    "status",
    "has_canonical_failure_code",
    "has_stage_attribution",
    "has_category_attribution",
    "has_evidence_refs",
    "has_remediation_hint",
    "persistent_bundle_complete",
)

HEADLINE_RATE_COLUMNS = (
    "mode",
    "metric",
    "known_runs",
    "true_runs",
    "false_runs",
    "rate_pct",
    "confidence_level_pct",
    "ci_method",
    "ci_low_pct",
    "ci_high_pct",
)

STRESS_SIGNALS_COLUMNS = (
    "mode",
    "task_id",
    "run_id",
    "repeat_index",
    "repeat_seed",
    "repeat_group_id",
    "wave_id",
    "evaluation_profile",
    "status",
    "first_pass_success",
    "repair_needed",
    "retry_count",
    "structural_repair_triggered",
    "structural_repair_attempt_count",
    "structural_repair_resolved_fatal_findings",
    "repair_blocked_by_disabled_setting",
    "generator_retry_count",
    "role_retry_count",
    "failed_checks_before_success",
    "repair_success_after_first_failure",
    "contract_violation_present",
    "contract_violation_count",
    "critic_finding_count",
    "critic_error_count",
    "critic_warning_count",
    "critic_detected_issue_count",
    "remediation_hint_present",
    "remediation_hint_count",
)

STRESS_SIGNALS_BY_CONDITION_COLUMNS = (
    "mode",
    "evaluation_profile",
    "run_count",
    "first_pass_success_runs",
    "first_pass_success_rate_pct",
    "repair_needed_runs",
    "repair_needed_rate_pct",
    "structural_repair_triggered_runs",
    "structural_repair_triggered_rate_pct",
    "structural_repair_resolved_runs",
    "structural_repair_resolved_rate_pct",
    "repair_blocked_by_disabled_setting_runs",
    "repair_blocked_by_disabled_setting_rate_pct",
    "repair_success_after_first_failure_runs",
    "repair_success_after_first_failure_rate_pct",
    "mean_structural_repair_attempt_count",
    "mean_generator_retry_count",
    "mean_role_retry_count",
    "mean_retry_count",
    "mean_failed_checks_before_success",
    "contract_violation_runs",
    "contract_violation_rate_pct",
    "critic_detected_issue_runs",
    "critic_detected_issue_rate_pct",
    "mean_critic_detected_issue_count",
    "remediation_hint_runs",
    "remediation_hint_rate_pct",
)

CRITIC_PAIRED_STATS_COLUMNS = (
    "metric",
    "metric_type",
    "pair_count",
    "spec2vision_value",
    "spec2vision_no_critic_value",
    "absolute_delta",
    "wins",
    "losses",
    "ties",
    "discordant_pairs",
    "mcnemar_exact_p",
    "delta_ci_low",
    "delta_ci_high",
    "notes",
)

CRITIC_VALUE_CASE_COLUMNS = (
    "runs_root",
    "task_id",
    "repeat_group_id",
    "repeat_index",
    "repeat_seed",
    "spec2vision_run_id",
    "spec2vision_no_critic_run_id",
    "case_type",
    "confidence",
    "final_outcome_delta",
    "retry_delta",
    "failed_checks_delta",
    "remediation_delta",
    "critic_detected_issue_delta",
    "blocker_code_no_critic",
    "blocker_code_with_critic",
    "dominant_diagnostic_with_critic",
    "dominant_diagnostic_no_critic",
    "short_case_summary",
    "evidence_paths",
)

CRITIC_CASE_STUDY_COLUMNS = (
    "runs_root",
    "task_id",
    "repeat_group_id",
    "repeat_index",
    "case_type",
    "confidence",
    "spec2vision_run_id",
    "spec2vision_no_critic_run_id",
    "delivery_delta",
    "no_critic_blocker_code",
    "critic_diagnostic_code",
    "summary",
    "evidence_paths",
)


SPEC_VIOLATION_CODES = {
    "SPEC_REQUIRED_FIELD_MISSING",
    "SPEC_REQUIRED_ARTIFACT_MISSING",
    "SPEC_VALIDATION_ERROR",
    "CONTRACT_OUTPUT_MISSING",
}

SUCCESS_REVIEW_CODES = {
    "CRITIC_SUCCESS_REVIEW",
}

CONTRACT_VIOLATION_CODES = SPEC_VIOLATION_CODES.union(
    {
        "LLM_OUTPUT_SCHEMA_INVALID",
        "LLM_MISSING_REQUIRED_ARTIFACTS",
        "LLM_HALLUCINATED_PATHS",
        "CONTRACT_OUTPUT_MISSING",
    }
)


def _pct(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round((100.0 * numerator) / float(denominator), 2)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def _load_catalog_tokens(catalog_path: Path | None) -> set[str]:
    if catalog_path is None or not catalog_path.exists():
        return set()
    if catalog_path.suffix.lower() == ".json":
        payload = _read_json(catalog_path)
        tasks = _as_list(payload.get("tasks"))
        return {
            str(item[key]).strip()
            for item in tasks
            if isinstance(item, Mapping)
            for key in ("id", "slug")
            if key in item and str(item[key]).strip()
        }
    try:
        import yaml  # type: ignore

        payload = yaml.safe_load(catalog_path.read_text(encoding="utf-8")) or {}
        tasks = _as_list(_as_mapping(payload).get("tasks"))
        return {
            str(item[key]).strip()
            for item in tasks
            if isinstance(item, Mapping)
            for key in ("id", "slug")
            if key in item and str(item[key]).strip()
        }
    except Exception:  # noqa: BLE001
        tokens: set[str] = set()
        for raw in catalog_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line.startswith("id:"):
                value = line.split(":", 1)[1].strip()
                if value:
                    tokens.add(value)
            if line.startswith("slug:"):
                value = line.split(":", 1)[1].strip()
                if value:
                    tokens.add(value)
        return tokens


def _load_manual_labels(annotations_path: Path) -> dict[str, dict[str, Any]]:
    if not annotations_path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for line in annotations_path.read_text(encoding="utf-8").splitlines():
        payload = line.strip()
        if not payload:
            continue
        try:
            item = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, Mapping):
            continue
        run_id = item.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip():
            continue
        rows[run_id] = dict(item)
    return rows


def _task_id_from_bundle(run_dir: Path) -> str | None:
    candidates = (
        run_dir / "failure_summary.json",
        run_dir / "baselines" / "coding_agent_spec_aware" / "run.json",
        run_dir / "baselines" / "single_agent_fullspec" / "run.json",
        run_dir / "baselines" / "naive_prompt" / "run.json",
        run_dir / "baselines" / "coding_agent" / "run.json",
        run_dir / "roles" / "tester" / "test_report.json",
    )
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            payload = _read_json(candidate)
        except json.JSONDecodeError:
            continue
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


def _baseline_subdir_for_mode(mode: str) -> str | None:
    return BASELINE_SUBDIR_BY_MODE.get(str(mode).strip())


def _infer_mode(run_id: str, payload: Mapping[str, Any]) -> str:
    config_snapshot = _as_mapping(payload.get("config_snapshot"))
    explicit_condition = config_snapshot.get("condition_label")
    if isinstance(explicit_condition, str) and explicit_condition.strip():
        return explicit_condition.strip()
    explicit_mode = config_snapshot.get("mode")
    if isinstance(explicit_mode, str) and explicit_mode.strip():
        return explicit_mode.strip()
    runner = str(config_snapshot.get("runner", "")).strip().lower()
    if runner in BASELINE_MODE_BY_RUNNER:
        return BASELINE_MODE_BY_RUNNER[runner]
    for prefix, mode in BASELINE_MODE_BY_RUN_ID_PREFIX:
        if run_id.startswith(prefix):
            return mode
    return "spec2vision"


def _is_primary_family_mode(mode: str) -> bool:
    normalized = str(mode).strip().lower()
    return normalized == "spec2vision" or normalized.startswith("spec2vision_")


def _load_runs_from_sqlite(artifact_root: Path) -> dict[str, dict[str, Any]]:
    db_path = artifact_root / "run_store.sqlite3"
    if not db_path.exists():
        return {}
    results: dict[str, dict[str, Any]] = {}
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT run_id, run_json FROM run_snapshots"
        ).fetchall()
    for row in rows:
        run_id = str(row["run_id"])
        try:
            payload = json.loads(str(row["run_json"]))
        except json.JSONDecodeError:
            payload = {}
        if not isinstance(payload, Mapping):
            payload = {}
        results[run_id] = dict(payload)
    return results


def _load_failure_summary(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "failure_summary.json"
    if not path.exists():
        return None
    try:
        payload = _read_json(path)
    except json.JSONDecodeError:
        return None
    return payload


def _load_run_outcome(run_dir: Path) -> Mapping[str, Any] | None:
    path = run_dir / "run_outcome.json"
    if not path.exists():
        return None
    try:
        payload = _read_json(path)
    except json.JSONDecodeError:
        return None
    if isinstance(payload, Mapping):
        return payload
    return None


def _load_semantic_eval(run_dir: Path) -> Mapping[str, Any] | None:
    payload = _shared_semantic_eval_payload(run_dir)
    if payload:
        return payload
    return None


def _resolve_runs_root(*, artifact_root: Path, runs_root: Path | None) -> Path:
    if runs_root is not None:
        return runs_root
    return artifact_root / "runs"


def _safe_read_mapping(path: Path) -> Mapping[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = _read_json(path)
    except json.JSONDecodeError:
        return {}
    if isinstance(payload, Mapping):
        return payload
    return {}


def _baseline_summary_payload(run_dir: Path) -> Mapping[str, Any]:
    for mode in BASELINE_DISCOVERY_ORDER:
        baseline_dir = _baseline_subdir_for_mode(mode)
        if baseline_dir is None:
            continue
        candidate = run_dir / "baselines" / baseline_dir / "run.json"
        payload = _safe_read_mapping(candidate)
        if payload:
            return payload
    return {}


def _baseline_trace_payload(run_dir: Path) -> Mapping[str, Any]:
    for mode in BASELINE_DISCOVERY_ORDER:
        baseline_dir = _baseline_subdir_for_mode(mode)
        if baseline_dir is None:
            continue
        candidate = run_dir / "baselines" / baseline_dir / "trace.json"
        payload = _safe_read_mapping(candidate)
        if payload:
            return payload
    return {}


def _role_trace_payloads(run_dir: Path) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for trace_path in sorted(run_dir.glob("roles/*/trace.json")):
        payload = _safe_read_mapping(trace_path)
        if payload:
            payloads.append(dict(payload))
    return payloads


def _standardize_step_payloads(steps: Sequence[Any]) -> list[dict[str, Any]]:
    standardized: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, Mapping):
            continue
        input_summary = _as_mapping(step.get("input_summary"))
        prompt_tokens = int(
            input_summary.get(
                "estimated_tokens_prompt",
                input_summary.get("llm_prompt_tokens", 0),
            )
            or 0
        )
        completion_tokens = int(
            input_summary.get(
                "estimated_tokens_output",
                input_summary.get("llm_completion_tokens", 0),
            )
            or 0
        )
        total_tokens = int(
            input_summary.get("llm_total_tokens", prompt_tokens + completion_tokens)
            or 0
        )
        standardized.append(
            {
                "role": str(step.get("role", "unknown")).strip() or "unknown",
                "duration_ms": float(step.get("duration_ms", 0.0) or 0.0),
                "llm_call_count": int(input_summary.get("llm_call_count", 0) or 0),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "tokens_estimated": bool(
                    input_summary.get(
                        "llm_tokens_estimated",
                        input_summary.get("estimated_tokens_prompt", 0)
                        or input_summary.get("estimated_tokens_output", 0),
                    )
                ),
            }
        )
    return standardized


def _fallback_step_payloads(
    *,
    run_dir: Path,
    mode: str,
) -> list[dict[str, Any]]:
    if _is_primary_family_mode(mode):
        traces = _role_trace_payloads(run_dir)
        if traces:
            return [
                {
                    "role": str(payload.get("role", "unknown")).strip() or "unknown",
                    "duration_ms": float(payload.get("duration_ms", 0.0) or 0.0),
                    "llm_call_count": int(payload.get("llm_call_count", 0) or 0),
                    "prompt_tokens": int(payload.get("llm_prompt_tokens", 0) or 0),
                    "completion_tokens": int(
                        payload.get("llm_completion_tokens", 0) or 0
                    ),
                    "total_tokens": int(payload.get("llm_total_tokens", 0) or 0),
                    "tokens_estimated": bool(
                        payload.get("llm_tokens_estimated", False) or False
                    ),
                }
                for payload in traces
            ]

    trace_payload = _baseline_trace_payload(run_dir)
    if not trace_payload:
        return []

    if mode in RUNNABLE_SINGLE_AGENT_BASELINE_MODES:
        attempts = _as_list(trace_payload.get("attempts"))
        total_prompt_tokens = int(
            _as_mapping(trace_payload.get("llm_totals")).get("prompt_tokens", 0) or 0
        )
        total_completion_tokens = int(
            _as_mapping(trace_payload.get("llm_totals")).get("completion_tokens", 0)
            or 0
        )
        llm_call_count = max(
            0,
            len(
                [
                    attempt
                    for attempt in attempts
                    if isinstance(attempt, Mapping)
                    and str(attempt.get("status", "")).strip()
                ]
            ),
        )
        return [
            {
                "role": mode,
                "duration_ms": float(trace_payload.get("duration_ms", 0.0) or 0.0),
                "llm_call_count": llm_call_count,
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
                "tokens_estimated": False,
            }
        ]

    llm_usage = _as_mapping(trace_payload.get("llm_usage"))
    prompt_tokens = int(llm_usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(llm_usage.get("completion_tokens", 0) or 0)
    llm_call_count = 1 if llm_usage else 0
    return [
        {
            "role": mode,
            "duration_ms": float(trace_payload.get("duration_ms", 0.0) or 0.0),
            "llm_call_count": llm_call_count,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": int(llm_usage.get("total_tokens", 0) or 0),
            "tokens_estimated": bool(llm_usage.get("estimated", False) or False),
        }
    ]


def _step_payloads_for_run(
    *,
    run_dir: Path,
    mode: str,
    payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    steps = _as_list(payload.get("steps", payload.get("role_progression", [])))
    standardized = _standardize_step_payloads(steps)
    if standardized:
        return standardized
    # AI-ANCHOR: analysis-telemetry-fallbacks: historical bundles sometimes rely
    # on persisted trace files instead of sqlite step snapshots; preserve both.
    return _fallback_step_payloads(run_dir=run_dir, mode=mode)


def _telemetry_totals(step_payloads: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not step_payloads:
        return {
            "coverage": 0,
            "duration_ms": 0.0,
            "llm_call_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "tokens_estimated": False,
        }
    return {
        "coverage": len(step_payloads),
        "duration_ms": round(
            sum(float(item.get("duration_ms", 0.0) or 0.0) for item in step_payloads),
            3,
        ),
        "llm_call_count": sum(
            int(item.get("llm_call_count", 0) or 0) for item in step_payloads
        ),
        "prompt_tokens": sum(
            int(item.get("prompt_tokens", 0) or 0) for item in step_payloads
        ),
        "completion_tokens": sum(
            int(item.get("completion_tokens", 0) or 0) for item in step_payloads
        ),
        "total_tokens": sum(
            int(item.get("total_tokens", 0) or 0) for item in step_payloads
        ),
        "tokens_estimated": any(
            bool(item.get("tokens_estimated", False)) for item in step_payloads
        ),
    }


def _bundle_complete(run_dir: Path) -> bool:
    required = (
        run_dir / "manifest.json",
        run_dir / "run_outcome.json",
        run_dir / "failure_summary.json",
        run_dir / "failure_summary.md",
    )
    return all(path.exists() for path in required)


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


def _coerce_nonnegative_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return max(0, parsed)


def _resolve_outcome_bool(
    *,
    outcome: Mapping[str, Any] | None,
    keys: tuple[str, ...],
    fallback: bool,
) -> bool:
    if outcome is None:
        return fallback
    for key in keys:
        if key not in outcome:
            continue
        coerced = _coerce_bool(outcome.get(key))
        if coerced is not None:
            return coerced
    return fallback


def _resolve_semantic_alignment(
    *,
    outcome: Mapping[str, Any] | None,
    findings: list[Any],
    semantic_payload: Mapping[str, Any] | None = None,
) -> bool | None:
    if outcome is not None:
        for key in ("task_semantically_aligned", "semantic_alignment_passed"):
            if key not in outcome:
                continue
            coerced = _coerce_bool(outcome.get(key))
            if coerced is not None:
                return coerced
    if semantic_payload is not None:
        for key in (
            "aligned",
            "task_semantically_aligned",
            "semantic_alignment_passed",
        ):
            if key not in semantic_payload:
                continue
            coerced = _coerce_bool(semantic_payload.get(key))
            if coerced is not None:
                return coerced
        raw_status = (_text_value(semantic_payload.get("status")) or "").lower()
        if raw_status == "aligned":
            return True
        if raw_status == "misaligned":
            return False
    for finding in findings:
        if str(getattr(finding, "code", "")).strip() == "MODEL_TASK_INCOMPATIBLE":
            return False
    return None


def _semantic_alignment_status(
    *,
    outcome: Mapping[str, Any] | None,
    findings: list[Any],
    semantic_payload: Mapping[str, Any] | None = None,
) -> str:
    if outcome is not None:
        raw = _text_value(outcome.get("semantic_alignment_status"))
        if raw is not None:
            return raw
    if semantic_payload is not None:
        raw = _text_value(semantic_payload.get("status"))
        if raw is not None:
            return raw
    aligned = _resolve_semantic_alignment(
        outcome=outcome,
        findings=findings,
        semantic_payload=semantic_payload,
    )
    if aligned is True:
        return "aligned"
    if aligned is False:
        return "misaligned"
    return "unavailable"


def _finding_code(finding: Any) -> str:
    for attribute in ("code", "category"):
        value = getattr(finding, attribute, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _finding_severity(finding: Any) -> str:
    value = getattr(finding, "severity", None)
    if isinstance(value, str) and value.strip():
        return value.strip().lower()
    return ""


def _has_warning_like_finding(findings: Sequence[Any]) -> bool:
    for finding in findings:
        severity = _finding_severity(finding)
        code = _finding_code(finding)
        if code in SUCCESS_REVIEW_CODES:
            continue
        if severity in {"warning", "error"}:
            return True
    return False


def _summary_has_advisory_signal(
    *,
    summary_payload: Mapping[str, Any] | None,
    outcome: Mapping[str, Any] | None,
) -> bool:
    summary_codes = _as_list(_as_mapping(summary_payload).get("dominant_finding_codes"))
    for code in summary_codes:
        normalized = _text_value(code)
        if normalized is not None and normalized not in SUCCESS_REVIEW_CODES:
            return True
    if outcome is None:
        return False
    outcome_code = _text_value(
        outcome.get("dominant_diagnostic_code") or outcome.get("dominant_failure_code")
    )
    return bool(outcome_code is not None and outcome_code not in SUCCESS_REVIEW_CODES)


def _first_nonempty_code(codes: Sequence[Any]) -> str | None:
    for item in codes:
        value = _text_value(item)
        if value is not None:
            return value
    return None


def _dominant_diagnostic_signal(
    *,
    outcome: Mapping[str, Any] | None,
    summary_payload: Mapping[str, Any] | None,
    label: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    # AI-ANCHOR: analysis-diagnostic-precedence: prefer explicit run_outcome
    # diagnostic fields when present, then summary-derived codes, while keeping
    # blocker-only fields separate for failed-terminal attribution.
    summary_codes = _as_list(_as_mapping(summary_payload).get("dominant_finding_codes"))
    summary_stage = _text_value(_as_mapping(summary_payload).get("dominant_stage"))
    outcome_code = (
        None
        if outcome is None
        else _text_value(
            outcome.get("dominant_diagnostic_code")
            or outcome.get("dominant_failure_code")
        )
    )
    diagnostic_code = outcome_code or _first_nonempty_code(summary_codes)
    diagnostic_stage = (
        None
        if outcome is None
        else _text_value(
            outcome.get("dominant_diagnostic_stage") or outcome.get("dominant_stage")
        )
    )
    if diagnostic_stage is None:
        diagnostic_stage = summary_stage
    if diagnostic_stage is None:
        diagnostic_stage = _text_value(label.get("dominant_stage"))
    return diagnostic_code, diagnostic_stage


def _dominant_blocker_signal(
    *,
    run_dir: Path,
    status: str,
    outcome: Mapping[str, Any] | None,
    diagnostic_code: str | None,
    diagnostic_stage: str | None,
) -> tuple[str | None, str | None]:
    if status != "failed":
        return None, None
    baseline_payload = _baseline_summary_payload(run_dir)
    blocker_code = _text_value(baseline_payload.get("terminal_failure_code"))
    if blocker_code is None and outcome is not None:
        blocker_code = _text_value(outcome.get("dominant_failure_code"))
    blocker_stage = None
    if blocker_code is not None and outcome is not None:
        blocker_stage = _text_value(outcome.get("dominant_stage"))
    if blocker_stage is None:
        blocker_stage = diagnostic_stage
    if blocker_code is None:
        blocker_code = diagnostic_code
        blocker_stage = diagnostic_stage
    return blocker_code, blocker_stage


def _derived_core_runnable(
    *,
    mode: str,
    outcome: Mapping[str, Any] | None,
) -> bool | None:
    if _is_primary_family_mode(mode):
        return _coerce_bool(_as_mapping(outcome).get("pipeline_runnable"))
    if mode in RUNNABLE_SINGLE_AGENT_BASELINE_MODES:
        for key in ("core_checks_passed",):
            coerced = _coerce_bool(_as_mapping(outcome).get(key))
            if coerced is not None:
                return coerced
        pipeline_runnable = _coerce_bool(_as_mapping(outcome).get("pipeline_runnable"))
        if pipeline_runnable is True:
            return True
        return None
    return None


def _derived_generated_tests_passed(
    *,
    mode: str,
    outcome: Mapping[str, Any] | None,
) -> bool | None:
    if not (
        _is_primary_family_mode(mode)
        or mode in RUNNABLE_SINGLE_AGENT_BASELINE_MODES
    ):
        return None
    return _coerce_bool(_as_mapping(outcome).get("generated_tests_passed"))


def _derived_full_test_success(
    *,
    mode: str,
    outcome: Mapping[str, Any] | None,
    core_runnable: bool | None,
    generated_tests_passed: bool | None,
) -> bool | None:
    if _is_primary_family_mode(mode):
        if core_runnable is None or generated_tests_passed is None:
            return None
        return bool(core_runnable and generated_tests_passed)
    if mode in RUNNABLE_SINGLE_AGENT_BASELINE_MODES:
        return _coerce_bool(_as_mapping(outcome).get("tests_passed"))
    return None


def _strict_contract_success_from_shallow(
    shallow_contract_payload: Mapping[str, Any] | None,
) -> bool | None:
    payload = _as_mapping(shallow_contract_payload)
    applicable = _coerce_bool(payload.get("applicable"))
    passed = _coerce_bool(payload.get("passed"))
    if applicable is not True:
        return None
    return passed


def _strict_delivery_success_from_shallow(
    *,
    full_test_success: bool | None,
    shallow_contract_payload: Mapping[str, Any] | None,
) -> bool | None:
    if full_test_success is None:
        return None
    payload = _as_mapping(shallow_contract_payload)
    applicable = _coerce_bool(payload.get("applicable"))
    passed = _coerce_bool(payload.get("passed"))
    # AI-ANCHOR: analysis-strict-delivery: keep strict delivery additive and
    # deterministic by applying shallow-contract gating only when the gate is
    # applicable for the current condition.
    if applicable is not True:
        return bool(full_test_success)
    if passed is None:
        return None
    return bool(full_test_success and passed)


def _normalize_finding_payloads(
    *,
    run_id: str,
    run_status: str,
    payload: Mapping[str, Any],
) -> list[Any]:
    findings_payload = payload.get("validation_findings")
    findings_list = _as_list(findings_payload)
    if not findings_list and run_status == "failed":
        findings_list = [
            {
                "severity": "error",
                "code": "ROLE_EXECUTION_FAILED",
                "message": str(payload.get("error_message", "run failed")),
                "source": "extract_metrics_fallback",
            }
        ]
    return normalize_findings(
        findings_list,
        run_id=run_id,
        default_source="extract_metrics_fallback",
    )


def _resolve_label(
    *,
    run_id: str,
    run_status: str,
    findings: list[Any],
    run_summary: Mapping[str, Any] | None,
    manual_labels: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    # AI-ANCHOR: analysis-label-precedence: manual final overrides beat auto summary labels, which beat deterministic fallback classification.
    manual = manual_labels.get(run_id)
    if manual is not None:
        category = manual.get("final_label", manual.get("category"))
        if isinstance(category, str) and category in FAILURE_CATEGORIES:
            return {
                "category": category,
                "label_source": "final",
                "confidence": (
                    float(manual["confidence"])
                    if isinstance(manual.get("confidence"), (int, float))
                    else 1.0
                ),
                "dominant_stage": (_text_value(manual.get("dominant_stage"))),
                "dominant_finding_codes": (
                    [
                        value
                        for item in manual["dominant_finding_codes"]
                        if (value := _text_value(item)) is not None
                    ]
                    if isinstance(manual.get("dominant_finding_codes"), list)
                    else []
                ),
            }
    if run_summary is not None:
        category = run_summary.get("auto_primary_category")
        if isinstance(category, str) and category in FAILURE_CATEGORIES:
            return {
                "category": category,
                "label_source": "auto",
                "confidence": float(run_summary.get("confidence", 0.0)),
                "dominant_stage": (_text_value(run_summary.get("dominant_stage"))),
                "dominant_finding_codes": (
                    [
                        value
                        for item in run_summary["dominant_finding_codes"]
                        if (value := _text_value(item)) is not None
                    ]
                    if isinstance(run_summary.get("dominant_finding_codes"), list)
                    else []
                ),
            }
    fallback = classify_failure(run_status=run_status, findings=findings)
    return {
        "category": fallback.get("auto_primary_category"),
        "label_source": "fallback",
        "confidence": float(fallback.get("confidence", 0.0)),
        "dominant_stage": fallback.get("dominant_stage"),
        "dominant_finding_codes": list(fallback.get("dominant_finding_codes", [])),
    }


def _diagnostic_quality_flags(
    *,
    run_dir: Path,
    findings: Sequence[Any],
    summary_payload: Mapping[str, Any] | None,
    outcome: Mapping[str, Any] | None,
) -> dict[str, bool]:
    evidence_present = False
    remediation_present = False
    for finding in findings:
        evidence_refs = getattr(finding, "evidence_refs", [])
        if isinstance(evidence_refs, list) and any(
            str(item).strip() for item in evidence_refs
        ):
            evidence_present = True
        remediation_hint = getattr(finding, "remediation_hint", None)
        if isinstance(remediation_hint, str) and remediation_hint.strip():
            remediation_present = True
    summary_mapping = _as_mapping(summary_payload)
    summary_codes = _as_list(summary_mapping.get("dominant_finding_codes"))
    outcome_mapping = _as_mapping(outcome)
    return {
        "has_canonical_failure_code": bool(
            _first_nonempty_code(summary_codes)
            or (
                _text_value(
                    outcome_mapping.get("dominant_diagnostic_code")
                    or outcome_mapping.get("dominant_failure_code")
                )
                or ""
            )
        ),
        "has_stage_attribution": bool(
            (_text_value(summary_mapping.get("dominant_stage")) or "")
            or (
                _text_value(
                    outcome_mapping.get("dominant_diagnostic_stage")
                    or outcome_mapping.get("dominant_stage")
                )
                or ""
            )
        ),
        "has_category_attribution": bool(
            _text_value(summary_mapping.get("auto_primary_category"))
        ),
        "has_evidence_refs": evidence_present
        or bool(
            [
                item
                for item in _as_list(summary_mapping.get("evidence_refs"))
                if str(item).strip()
            ]
        ),
        "has_remediation_hint": remediation_present,
        "persistent_bundle_complete": _bundle_complete(run_dir),
    }


def _resolve_evaluation_profile(
    *,
    bundle_metadata: Mapping[str, Any],
    outcome: Mapping[str, Any] | None,
) -> str:
    if outcome is not None:
        value = _text_value(_as_mapping(outcome).get("evaluation_profile"))
        if value is not None:
            normalized = value.lower().replace("-", "_")
            if normalized in {"standard", "critic_stress"}:
                return normalized
    for key in ("root_run_payload", "baseline_run_payload"):
        config_snapshot = _as_mapping(
            _as_mapping(bundle_metadata.get(key)).get("config_snapshot")
        )
        value = _text_value(config_snapshot.get("evaluation_profile"))
        if value is None:
            continue
        normalized = value.lower().replace("-", "_")
        if normalized in {"standard", "critic_stress"}:
            return normalized
    return "standard"


def _baseline_attempts_for_mode(*, run_dir: Path, mode: str) -> list[dict[str, Any]]:
    trace_candidates = []
    baseline_dir = _baseline_subdir_for_mode(mode)
    if baseline_dir is not None:
        trace_candidates.append(run_dir / "baselines" / baseline_dir / "trace.json")
    for path in trace_candidates:
        payload = _safe_read_mapping(path)
        attempts = [
            dict(item)
            for item in _as_list(payload.get("attempts"))
            if isinstance(item, Mapping)
        ]
        if attempts:
            return attempts
    return []


def _existing_path_or_empty(path: Path) -> str:
    return path.as_posix() if path.exists() else ""


def _stress_trace_path_for_mode(*, run_dir: Path, mode: str) -> str:
    baseline_dir = _baseline_subdir_for_mode(mode)
    if baseline_dir is not None and mode in RUNNABLE_SINGLE_AGENT_BASELINE_MODES:
        return _existing_path_or_empty(
            run_dir / "baselines" / baseline_dir / "trace.json"
        )
    # AI-ANCHOR: analysis-evidence-path-safety: resolve stress trace refs from
    # existing role traces so paired exports never point to non-existent
    # critic traces in no-critic runs.
    for rel in (
        Path("roles/critic/trace.json"),
        Path("roles/tester/trace.json"),
        Path("roles/generator/trace.json"),
        Path("roles/verification_meta/trace.json"),
        Path("roles/architect/trace.json"),
    ):
        candidate = run_dir / rel
        if candidate.exists():
            return candidate.as_posix()
    return ""


def _attempt_passed(attempt: Mapping[str, Any]) -> bool:
    checks = _as_mapping(attempt.get("checks"))
    passed = _coerce_bool(checks.get("tests_passed"))
    return bool(passed is True)


def _stress_signal_row(
    *,
    run_dir: Path,
    run_id: str,
    task_id: str,
    mode: str,
    status: str,
    payload: Mapping[str, Any],
    run_outcome: Mapping[str, Any] | None,
    findings: Sequence[Any],
    full_test_success: bool | None,
    evaluation_profile: str,
    repeat_index: int,
    repeat_seed: Any,
    repeat_group_id: Any,
    wave_id: Any,
) -> dict[str, Any]:
    # AI-ANCHOR: analysis-stress-signals: derive deterministic repair/contract/
    # critic-sensitivity metrics from persisted attempts and findings so stress
    # protocol comparisons remain auditable and reproducible.
    retry_count = 0
    failed_checks_before_success = 0
    first_pass_success = False
    generator_retry_count = 0
    role_retry_count = 0
    structural_repair_triggered = False
    structural_repair_attempt_count = 0
    structural_repair_resolved_fatal_findings = False
    repair_blocked_by_disabled_setting = False

    if mode in RUNNABLE_SINGLE_AGENT_BASELINE_MODES:
        attempts = _baseline_attempts_for_mode(run_dir=run_dir, mode=mode)
        if attempts:
            retry_count = max(0, len(attempts) - 1)
            generator_retry_count = retry_count
            role_retry_count = retry_count
            first_pass_success = _attempt_passed(attempts[0])
            for attempt in attempts:
                if _attempt_passed(attempt):
                    break
                failed_checks_before_success += 1
            if bool(full_test_success) and failed_checks_before_success == len(
                attempts
            ):
                failed_checks_before_success = max(0, len(attempts) - 1)
        else:
            first_pass_success = bool(
                full_test_success is True and status == "completed"
            )
    else:
        steps = _as_list(payload.get("steps", payload.get("role_progression", [])))
        for step in steps:
            if not isinstance(step, Mapping):
                continue
            try:
                attempt_index = int(step.get("attempt_index", 0) or 0)
            except (TypeError, ValueError):
                attempt_index = 0
            retry_count += max(0, attempt_index)
        # AI-ANCHOR: analysis-repair-vs-retry-separation: prefer explicit
        # run_outcome retry/repair telemetry when present; retain deterministic
        # legacy fallback from role attempt indices for older run bundles.
        outcome = _as_mapping(run_outcome)
        generator_retry_count = _coerce_nonnegative_int(
            outcome.get("generator_retry_count")
        ) or 0
        role_retry_count = _coerce_nonnegative_int(outcome.get("role_retry_count")) or 0
        if role_retry_count <= 0 and retry_count > 0:
            role_retry_count = retry_count
        if generator_retry_count > role_retry_count:
            role_retry_count = generator_retry_count
        if retry_count <= 0 and role_retry_count > 0:
            retry_count = role_retry_count
        structural_repair_triggered = bool(
            _coerce_bool(outcome.get("structural_repair_triggered")) is True
        )
        structural_repair_attempt_count = _coerce_nonnegative_int(
            outcome.get("structural_repair_attempt_count")
        ) or 0
        structural_repair_resolved_fatal_findings = bool(
            _coerce_bool(outcome.get("structural_repair_resolved_fatal_findings"))
            is True
        )
        repair_blocked_by_disabled_setting = bool(
            _coerce_bool(outcome.get("repair_blocked_by_disabled_setting")) is True
        )
        failed_checks_before_success = retry_count
        first_pass_success = bool(full_test_success is True and retry_count == 0)

    repair_needed = retry_count > 0
    repair_success_after_first_failure = bool(
        full_test_success is True and repair_needed and failed_checks_before_success > 0
    )

    contract_violation_count = sum(
        1
        for finding in findings
        if str(getattr(finding, "code", "")).strip() in CONTRACT_VIOLATION_CODES
    )
    contract_violation_present = contract_violation_count > 0

    critic_finding_count = 0
    critic_error_count = 0
    critic_warning_count = 0
    critic_detected_issue_count = 0
    remediation_hint_count = 0
    for finding in findings:
        remediation_hint = getattr(finding, "remediation_hint", None)
        if isinstance(remediation_hint, str) and remediation_hint.strip():
            remediation_hint_count += 1
        role = str(getattr(finding, "role", "") or "").strip().lower()
        stage = str(getattr(finding, "stage", "") or "").strip().lower()
        if role != "critic" and stage != "critic":
            continue
        critic_finding_count += 1
        severity = _finding_severity(finding)
        code = _finding_code(finding)
        if severity in {"error", "critical"}:
            critic_error_count += 1
        elif severity == "warning":
            critic_warning_count += 1
        if (
            severity in {"warning", "error", "critical"}
            and code not in SUCCESS_REVIEW_CODES
        ):
            critic_detected_issue_count += 1

    return {
        "mode": mode,
        "task_id": task_id,
        "run_id": run_id,
        "repeat_index": int(repeat_index),
        "repeat_seed": "" if repeat_seed is None else str(repeat_seed),
        "repeat_group_id": "" if repeat_group_id is None else str(repeat_group_id),
        "wave_id": "" if wave_id is None else str(wave_id),
        "evaluation_profile": evaluation_profile,
        "status": status,
        "first_pass_success": first_pass_success,
        "repair_needed": repair_needed,
        "retry_count": retry_count,
        "structural_repair_triggered": structural_repair_triggered,
        "structural_repair_attempt_count": structural_repair_attempt_count,
        "structural_repair_resolved_fatal_findings": structural_repair_resolved_fatal_findings,
        "repair_blocked_by_disabled_setting": repair_blocked_by_disabled_setting,
        "generator_retry_count": generator_retry_count,
        "role_retry_count": role_retry_count,
        "failed_checks_before_success": failed_checks_before_success,
        "repair_success_after_first_failure": repair_success_after_first_failure,
        "contract_violation_present": contract_violation_present,
        "contract_violation_count": contract_violation_count,
        "critic_finding_count": critic_finding_count,
        "critic_error_count": critic_error_count,
        "critic_warning_count": critic_warning_count,
        "critic_detected_issue_count": critic_detected_issue_count,
        "remediation_hint_present": remediation_hint_count > 0,
        "remediation_hint_count": remediation_hint_count,
    }


def _normalized_pair_group_id(
    *,
    repeat_group_id: str | None,
    task_id: str,
) -> str | None:
    if repeat_group_id is None:
        return None
    normalized = repeat_group_id.strip()
    if not normalized:
        return None
    parts = [item.strip() for item in normalized.split(":") if item.strip()]
    if len(parts) >= 3:
        # AI-ANCHOR: analysis-paired-group-normalization: paper experiment repeat
        # groups are condition-scoped (`experiment:condition:task`); removing the
        # middle condition segment gives a stable critic/no-critic pairing key.
        return f"{parts[0]}:{parts[-1]}"
    if len(parts) == 2:
        return f"{parts[0]}:{parts[1]}"
    return f"{parts[0]}:{task_id}"


def _pairing_key(row: Mapping[str, Any]) -> tuple[str, ...]:
    task_id = str(row.get("task_id", "")).strip() or "unknown"
    repeat_index = int(row.get("repeat_index", 0) or 0)
    repeat_seed = (
        "" if row.get("repeat_seed") is None else str(row.get("repeat_seed")).strip()
    )
    wave_id = "" if row.get("wave_id") is None else str(row.get("wave_id")).strip()
    normalized_group = _normalized_pair_group_id(
        repeat_group_id=(
            None
            if row.get("repeat_group_id") is None
            else str(row.get("repeat_group_id")).strip()
        ),
        task_id=task_id,
    )
    if normalized_group is not None:
        return ("group", normalized_group, str(repeat_index), repeat_seed, wave_id)
    if wave_id:
        return ("wave", wave_id, task_id, str(repeat_index), repeat_seed)
    return ("task", task_id, str(repeat_index), repeat_seed)


def _bool_to_int(value: Any) -> int | None:
    coerced = _coerce_bool(value)
    if coerced is None:
        return None
    return 1 if coerced else 0


def _percent_true(values: Sequence[int]) -> float:
    if not values:
        return 0.0
    return round((100.0 * float(sum(values))) / float(len(values)), 3)


def _paired_delta_ci(
    differences: Sequence[float],
    *,
    seed: int = 7,
    iterations: int = 2000,
) -> tuple[float, float]:
    if not differences:
        return (0.0, 0.0)
    if len(differences) == 1:
        value = float(differences[0])
        return (round(value, 3), round(value, 3))
    rnd = random.Random(seed)
    samples: list[float] = []
    count = len(differences)
    for _ in range(iterations):
        draw = [differences[rnd.randrange(0, count)] for _ in range(count)]
        samples.append(sum(draw) / float(count))
    ordered = sorted(samples)
    low_index = max(0, int(math.floor(0.025 * (len(ordered) - 1))))
    high_index = min(len(ordered) - 1, int(math.ceil(0.975 * (len(ordered) - 1))))
    return (round(float(ordered[low_index]), 3), round(float(ordered[high_index]), 3))


def _mcnemar_exact_pvalue(*, wins: int, losses: int) -> float | None:
    discordant = wins + losses
    if discordant <= 0:
        return None
    k = min(wins, losses)
    cumulative = 0.0
    for i in range(0, k + 1):
        cumulative += math.comb(discordant, i) * (0.5**discordant)
    p_two_sided = min(1.0, 2.0 * cumulative)
    return round(p_two_sided, 6)


def _diagnostic_strength_score(row: Mapping[str, Any]) -> int:
    keys = (
        "has_canonical_failure_code",
        "has_stage_attribution",
        "has_category_attribution",
        "has_evidence_refs",
        "has_remediation_hint",
    )
    return sum(1 for key in keys if _coerce_bool(row.get(key)) is True)


def _pair_evidence_paths(
    *,
    with_row: Mapping[str, Any],
    no_row: Mapping[str, Any],
) -> str:
    refs = [
        str(with_row.get("run_outcome_path", "")).strip(),
        str(with_row.get("failure_summary_path", "")).strip(),
        str(with_row.get("stress_trace_path", "")).strip(),
        str(no_row.get("run_outcome_path", "")).strip(),
        str(no_row.get("failure_summary_path", "")).strip(),
        str(no_row.get("stress_trace_path", "")).strip(),
    ]
    return "; ".join(item for item in refs if item)


def _critic_value_case_rows(
    *,
    pairs: Sequence[Mapping[str, Any]],
    runs_root: str,
) -> list[dict[str, Any]]:
    # AI-ANCHOR: analysis-critic-value-cases: classify paired critic/no-critic
    # outcomes into evidence-backed categories (A1-A4) without rewriting run
    # semantics so paper claims stay auditable and conservative.
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        with_row = _as_mapping(pair.get("with"))
        no_row = _as_mapping(pair.get("without"))
        with_stress = _as_mapping(pair.get("with_stress"))
        no_stress = _as_mapping(pair.get("without_stress"))
        task_id = str(with_row.get("task_id", no_row.get("task_id", "unknown"))).strip()
        repeat_index = int(
            with_row.get("repeat_index", no_row.get("repeat_index", 0)) or 0
        )
        repeat_seed = with_row.get("repeat_seed", no_row.get("repeat_seed"))
        repeat_group_id = (
            _normalized_pair_group_id(
                repeat_group_id=(
                    None
                    if with_row.get("repeat_group_id") is None
                    else str(with_row.get("repeat_group_id")).strip()
                ),
                task_id=task_id,
            )
            or _normalized_pair_group_id(
                repeat_group_id=(
                    None
                    if no_row.get("repeat_group_id") is None
                    else str(no_row.get("repeat_group_id")).strip()
                ),
                task_id=task_id,
            )
            or f"{task_id}:{repeat_index}"
        )
        with_success = _coerce_bool(with_row.get("full_test_success")) is True
        without_success = _coerce_bool(no_row.get("full_test_success")) is True
        with_retry = int(with_stress.get("retry_count", 0) or 0)
        without_retry = int(no_stress.get("retry_count", 0) or 0)
        with_failed_checks = int(
            with_stress.get("failed_checks_before_success", 0) or 0
        )
        without_failed_checks = int(
            no_stress.get("failed_checks_before_success", 0) or 0
        )
        retry_delta = without_retry - with_retry
        failed_checks_delta = without_failed_checks - with_failed_checks
        with_remediation = _coerce_bool(with_row.get("has_remediation_hint")) is True
        without_remediation = _coerce_bool(no_row.get("has_remediation_hint")) is True
        remediation_delta = int(with_remediation) - int(without_remediation)
        with_diagnostic_code = _text_value(with_row.get("dominant_diagnostic_code"))
        without_diagnostic_code = _text_value(no_row.get("dominant_diagnostic_code"))
        with_actionable_diagnostic = bool(
            with_diagnostic_code is not None
            and with_diagnostic_code not in SUCCESS_REVIEW_CODES
        )
        without_actionable_diagnostic = bool(
            without_diagnostic_code is not None
            and without_diagnostic_code not in SUCCESS_REVIEW_CODES
        )
        evidence_gain = (
            _coerce_bool(with_row.get("has_evidence_refs")) is True
            and _coerce_bool(no_row.get("has_evidence_refs")) is False
        )
        with_critic_issue_count = int(
            with_stress.get("critic_detected_issue_count", 0) or 0
        )
        without_critic_issue_count = int(
            no_stress.get("critic_detected_issue_count", 0) or 0
        )
        critic_issue_delta = with_critic_issue_count - without_critic_issue_count
        with_diagnostic_strength = _diagnostic_strength_score(with_row)
        without_diagnostic_strength = _diagnostic_strength_score(no_row)
        diagnostic_gain = with_diagnostic_strength - without_diagnostic_strength
        evidence_paths = _pair_evidence_paths(with_row=with_row, no_row=no_row)
        final_outcome_delta = int(with_success) - int(without_success)

        case_rows_for_pair: list[dict[str, Any]] = []
        if with_success and not without_success:
            case_rows_for_pair.append(
                {
                    "case_type": "A1_critic_prevented_final_failure",
                    "confidence": "high",
                    "short_case_summary": (
                        "Critic-enabled run passed full-test checks while paired "
                        "no-critic run failed."
                    ),
                }
            )
        if (
            with_success
            and without_success
            and (
                retry_delta > 0
                or failed_checks_delta > 0
                or (
                    _coerce_bool(no_stress.get("repair_needed")) is True
                    and _coerce_bool(with_stress.get("repair_needed")) is False
                )
            )
        ):
            case_rows_for_pair.append(
                {
                    "case_type": "A2_critic_reduced_repair_path",
                    "confidence": (
                        "high"
                        if retry_delta >= 2 or failed_checks_delta >= 2
                        else "medium"
                    ),
                    "short_case_summary": (
                        "Both runs finished successfully, but the critic-enabled path "
                        "required fewer retries/failed checks."
                    ),
                }
            )
        if (
            with_success
            and without_success
            and with_actionable_diagnostic
            and (
                # AI-ANCHOR: analysis-critic-a3-strictness: require actionable
                # diagnosability gain (issue-coded), not only success-review
                # annotations or extra text, so A3 remains conservative and
                # publication-auditable.
                remediation_delta > 0
                or diagnostic_gain >= 1
                or not without_actionable_diagnostic
                or (evidence_gain and diagnostic_gain >= 2)
            )
        ):
            case_rows_for_pair.append(
                {
                    "case_type": "A3_critic_improved_diagnosability",
                    "confidence": "high" if with_actionable_diagnostic else "medium",
                    "short_case_summary": (
                        "Delivery parity, but critic-enabled artifacts provide stronger "
                        "diagnostic/remediation coverage."
                    ),
                }
            )
        if critic_issue_delta > 0 and without_critic_issue_count == 0:
            case_rows_for_pair.append(
                {
                    "case_type": "A4_critic_caught_issue_missed_by_no_critic",
                    "confidence": "medium",
                    "short_case_summary": (
                        "Critic-generated findings surfaced an issue class not present in "
                        "the paired no-critic run."
                    ),
                }
            )
        if not case_rows_for_pair:
            continue

        for case_payload in case_rows_for_pair:
            rows.append(
                {
                    "runs_root": runs_root,
                    "task_id": task_id,
                    "repeat_group_id": repeat_group_id,
                    "repeat_index": repeat_index,
                    "repeat_seed": "" if repeat_seed is None else str(repeat_seed),
                    "spec2vision_run_id": str(with_row.get("run_id", "")).strip(),
                    "spec2vision_no_critic_run_id": str(
                        no_row.get("run_id", "")
                    ).strip(),
                    "case_type": case_payload["case_type"],
                    "confidence": case_payload["confidence"],
                    "final_outcome_delta": final_outcome_delta,
                    "retry_delta": retry_delta,
                    "failed_checks_delta": failed_checks_delta,
                    "remediation_delta": remediation_delta,
                    "critic_detected_issue_delta": critic_issue_delta,
                    "blocker_code_no_critic": _text_value(
                        no_row.get("dominant_blocker_code")
                    )
                    or "none",
                    "blocker_code_with_critic": _text_value(
                        with_row.get("dominant_blocker_code")
                    )
                    or "none",
                    "dominant_diagnostic_with_critic": _text_value(
                        with_row.get("dominant_diagnostic_code")
                    )
                    or "none",
                    "dominant_diagnostic_no_critic": _text_value(
                        no_row.get("dominant_diagnostic_code")
                    )
                    or "none",
                    "short_case_summary": case_payload["short_case_summary"],
                    "evidence_paths": evidence_paths,
                }
            )
    return rows


def _critic_case_studies(
    *,
    case_rows: Sequence[Mapping[str, Any]],
    limit: int = 5,
) -> list[dict[str, Any]]:
    confidence_rank = {"high": 0, "medium": 1, "low": 2}
    ranked = sorted(
        (dict(item) for item in case_rows),
        key=lambda item: (
            confidence_rank.get(str(item.get("confidence", "low")), 3),
            -abs(int(item.get("final_outcome_delta", 0) or 0)),
            -abs(int(item.get("retry_delta", 0) or 0)),
            str(item.get("task_id", "")),
            str(item.get("spec2vision_run_id", "")),
        ),
    )
    selected: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    for row in ranked:
        key = (
            str(row.get("task_id", "")),
            str(row.get("spec2vision_run_id", "")),
            str(row.get("spec2vision_no_critic_run_id", "")),
        )
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        selected.append(
            {
                "runs_root": str(row.get("runs_root", "")),
                "task_id": str(row.get("task_id", "")),
                "repeat_group_id": str(row.get("repeat_group_id", "")),
                "repeat_index": int(row.get("repeat_index", 0) or 0),
                "case_type": str(row.get("case_type", "")),
                "confidence": str(row.get("confidence", "")),
                "spec2vision_run_id": str(row.get("spec2vision_run_id", "")),
                "spec2vision_no_critic_run_id": str(
                    row.get("spec2vision_no_critic_run_id", "")
                ),
                "delivery_delta": int(row.get("final_outcome_delta", 0) or 0),
                "no_critic_blocker_code": str(
                    row.get("blocker_code_no_critic", "none")
                ),
                "critic_diagnostic_code": str(
                    row.get("dominant_diagnostic_with_critic", "none")
                ),
                "summary": str(row.get("short_case_summary", "")),
                "evidence_paths": str(row.get("evidence_paths", "")),
            }
        )
        if len(selected) >= limit:
            break
    return selected


def _render_case_studies_markdown(studies: Sequence[Mapping[str, Any]]) -> str:
    lines = ["# Critic Case Studies", ""]
    if not studies:
        lines.append(
            "- No paired critic-value case studies detected in this runs root."
        )
        lines.append("")
        return "\n".join(lines)
    for index, item in enumerate(studies, start=1):
        lines.append(
            f"## Case {index}: {item.get('task_id', 'unknown')} ({item.get('case_type', 'n/a')})"
        )
        lines.append("")
        lines.append(f"- Confidence: `{item.get('confidence', 'low')}`")
        lines.append(
            f"- Paired runs: `{item.get('spec2vision_run_id', '')}` vs `{item.get('spec2vision_no_critic_run_id', '')}`"
        )
        lines.append(f"- Summary: {item.get('summary', '')}")
        lines.append(f"- Evidence paths: {item.get('evidence_paths', 'n/a')}")
        lines.append("")
    return "\n".join(lines)


def _critic_paired_stats_rows(
    *,
    pairs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    # AI-ANCHOR: analysis-critic-paired-stats: compute exploratory paired
    # deltas/win-loss summaries (with exact McNemar for binary outcomes) over
    # matched critic/no-critic runs for publication-ready comparison tables.
    binary_metric_specs = [
        ("transport_completed", "transport_completed", "run", True),
        ("core_runnable", "core_runnable", "run", True),
        ("generated_tests_passed", "generated_tests_passed", "run", True),
        ("full_test_success", "full_test_success", "run", True),
        ("advisory_warning_present", "advisory_warning_present", "run", False),
        ("remediation_rate", "has_remediation_hint", "run", True),
        (
            "critic_detected_issue_rate",
            "critic_detected_issue_count",
            "stress_count",
            True,
        ),
        ("repair_needed_rate", "repair_needed", "stress", False),
        (
            "repair_success_after_failure_rate",
            "repair_success_after_first_failure",
            "stress",
            True,
        ),
        ("contract_violation_rate", "contract_violation_present", "stress", False),
    ]
    continuous_metric_specs = [
        ("mean_retry_count", "retry_count", "stress", True),
        (
            "mean_failed_checks_before_success",
            "failed_checks_before_success",
            "stress",
            True,
        ),
    ]

    rows: list[dict[str, Any]] = []

    def _lookup(pair: Mapping[str, Any], *, key: str, source: str) -> Any:
        if source == "run":
            return _as_mapping(pair.get("with")).get(key), _as_mapping(
                pair.get("without")
            ).get(key)
        if source == "stress":
            return _as_mapping(pair.get("with_stress")).get(key), _as_mapping(
                pair.get("without_stress")
            ).get(key)
        if source == "stress_count":
            with_count = int(_as_mapping(pair.get("with_stress")).get(key, 0) or 0)
            without_count = int(
                _as_mapping(pair.get("without_stress")).get(key, 0) or 0
            )
            return with_count > 0, without_count > 0
        return None, None

    for metric_name, key, source, higher_is_better in binary_metric_specs:
        with_values: list[int] = []
        without_values: list[int] = []
        wins = 0
        losses = 0
        ties = 0
        for pair in pairs:
            with_raw, without_raw = _lookup(pair, key=key, source=source)
            with_value = _bool_to_int(with_raw)
            without_value = _bool_to_int(without_raw)
            if with_value is None or without_value is None:
                continue
            with_values.append(with_value)
            without_values.append(without_value)
            if with_value == without_value:
                ties += 1
                continue
            if higher_is_better:
                if with_value > without_value:
                    wins += 1
                else:
                    losses += 1
            else:
                if with_value < without_value:
                    wins += 1
                else:
                    losses += 1
        pair_count = len(with_values)
        if pair_count <= 0:
            continue
        differences = [
            (float(with_values[index]) - float(without_values[index])) * 100.0
            for index in range(pair_count)
        ]
        ci_low, ci_high = _paired_delta_ci(differences)
        mcnemar_p = _mcnemar_exact_pvalue(wins=wins, losses=losses)
        rows.append(
            {
                "metric": metric_name,
                "metric_type": "binary_rate",
                "pair_count": pair_count,
                "spec2vision_value": _percent_true(with_values),
                "spec2vision_no_critic_value": _percent_true(without_values),
                "absolute_delta": round(
                    _percent_true(with_values) - _percent_true(without_values),
                    3,
                ),
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "discordant_pairs": wins + losses,
                "mcnemar_exact_p": "" if mcnemar_p is None else mcnemar_p,
                "delta_ci_low": ci_low,
                "delta_ci_high": ci_high,
                "notes": (
                    "paired binary rate delta (percentage points); McNemar exact "
                    "two-sided p-value shown when discordant pairs > 0"
                ),
            }
        )

    for metric_name, key, source, lower_is_better in continuous_metric_specs:
        with_values: list[float] = []
        without_values: list[float] = []
        wins = 0
        losses = 0
        ties = 0
        for pair in pairs:
            with_raw, without_raw = _lookup(pair, key=key, source=source)
            try:
                with_value = float(with_raw)
                without_value = float(without_raw)
            except (TypeError, ValueError):
                continue
            with_values.append(with_value)
            without_values.append(without_value)
            if math.isclose(with_value, without_value, rel_tol=0.0, abs_tol=1e-9):
                ties += 1
            elif lower_is_better and with_value < without_value:
                wins += 1
            elif lower_is_better and with_value > without_value:
                losses += 1
            elif not lower_is_better and with_value > without_value:
                wins += 1
            else:
                losses += 1
        pair_count = len(with_values)
        if pair_count <= 0:
            continue
        differences = [
            float(with_values[index]) - float(without_values[index])
            for index in range(pair_count)
        ]
        ci_low, ci_high = _paired_delta_ci(differences)
        rows.append(
            {
                "metric": metric_name,
                "metric_type": "paired_mean",
                "pair_count": pair_count,
                "spec2vision_value": round(
                    sum(with_values) / float(pair_count),
                    3,
                ),
                "spec2vision_no_critic_value": round(
                    sum(without_values) / float(pair_count),
                    3,
                ),
                "absolute_delta": round(
                    (sum(with_values) - sum(without_values)) / float(pair_count),
                    3,
                ),
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "discordant_pairs": wins + losses,
                "mcnemar_exact_p": "",
                "delta_ci_low": ci_low,
                "delta_ci_high": ci_high,
                "notes": "paired mean delta (spec2vision - spec2vision_no_critic); lower is better",
            }
        )
    return rows


def _pair_primary_rows(
    *,
    run_rows: Sequence[Mapping[str, Any]],
    stress_rows_by_run: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    by_condition: dict[str, dict[tuple[str, ...], list[Mapping[str, Any]]]] = {
        "spec2vision": defaultdict(list),
        "spec2vision_no_critic": defaultdict(list),
    }
    for row in run_rows:
        mode = str(row.get("mode", "")).strip()
        if mode not in by_condition:
            continue
        key = _pairing_key(row)
        by_condition[mode][key].append(row)

    pairs: list[dict[str, Any]] = []
    for key in sorted(
        set(by_condition["spec2vision"]).intersection(
            set(by_condition["spec2vision_no_critic"])
        )
    ):
        with_rows = sorted(
            by_condition["spec2vision"][key],
            key=lambda item: str(item.get("run_id", "")),
        )
        without_rows = sorted(
            by_condition["spec2vision_no_critic"][key],
            key=lambda item: str(item.get("run_id", "")),
        )
        pair_count = min(len(with_rows), len(without_rows))
        for index in range(pair_count):
            with_row = with_rows[index]
            without_row = without_rows[index]
            with_run_id = str(with_row.get("run_id", "")).strip()
            without_run_id = str(without_row.get("run_id", "")).strip()
            pairs.append(
                {
                    "pairing_key": key,
                    "with": dict(with_row),
                    "without": dict(without_row),
                    "with_stress": dict(stress_rows_by_run.get(with_run_id, {})),
                    "without_stress": dict(stress_rows_by_run.get(without_run_id, {})),
                }
            )
    return pairs


def _run_matches_filters(
    *,
    run_id: str,
    task_id: str | None,
    task_id_filter: str | None,
    catalog_tokens: set[str],
) -> bool:
    if task_id_filter:
        needle = task_id_filter.lower()
        haystacks = [run_id.lower()]
        if task_id is not None:
            haystacks.append(task_id.lower())
        if not any(needle in item for item in haystacks):
            return False
    if catalog_tokens:
        if task_id is None or task_id not in catalog_tokens:
            return False
    return True


def _to_bool_completed(status: str) -> bool:
    return status.strip().lower() == "completed"


def _dominant_role_from_findings(findings: list[Any]) -> str:
    counter: Counter[str] = Counter()
    for finding in findings:
        role = getattr(finding, "role", None)
        stage = getattr(finding, "stage", None)
        candidate = role or stage
        if candidate is None:
            continue
        value = str(candidate).strip()
        if not value:
            continue
        counter[value] += 1
    if not counter:
        return "unknown"
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _has_executable_code_artifacts(run_dir: Path) -> bool:
    # AI-ANCHOR: analysis-run-outcome-fallbacks: probe canonical role artifact paths first, with legacy compatibility for early phase-2 bundles.
    for generator_root in (
        run_dir / "roles" / "generator" / "src",
        run_dir / "roles" / "generator" / "generator" / "src",
    ):
        if not generator_root.exists():
            continue
        for candidate in generator_root.rglob("main.py"):
            if candidate.is_file():
                return True
    return False


def _tests_executed(run_dir: Path, *, mode: str) -> bool:
    for report_path in (
        run_dir / "roles" / "tester" / "test_report.json",
        run_dir / "roles" / "tester" / "tester" / "test_report.json",
    ):
        if report_path.exists():
            return True
    baseline_dir = _baseline_subdir_for_mode(mode)
    if baseline_dir is None:
        return False
    trace_payload = _safe_read_mapping(
        run_dir / "baselines" / baseline_dir / "trace.json"
    )
    for attempt in _as_list(trace_payload.get("attempts")):
        checks = _as_mapping(_as_mapping(attempt).get("checks"))
        for key in ("tests_executed", "tests_passed", "generated_tests_passed"):
            if _coerce_bool(checks.get(key)) is not None:
                return True
    return False


def _coding_best_attempt_row(run_dir: Path, *, mode: str) -> dict[str, Any] | None:
    baseline_dir = _baseline_subdir_for_mode(mode)
    if baseline_dir is None:
        return None
    trace_payload = _safe_read_mapping(
        run_dir / "baselines" / baseline_dir / "trace.json"
    )
    run_payload = _safe_read_mapping(run_dir / "baselines" / baseline_dir / "run.json")
    if not trace_payload and not run_payload:
        return None

    attempts = [
        dict(item)
        for item in _as_list(trace_payload.get("attempts"))
        if isinstance(item, Mapping)
    ]
    evaluated_attempt_index_raw = trace_payload.get(
        "evaluated_attempt_index", run_payload.get("evaluated_attempt_index")
    )
    evaluated_attempt_index = (
        int(evaluated_attempt_index_raw)
        if isinstance(evaluated_attempt_index_raw, int)
        else None
    )

    best_attempt_checks = {}
    if (
        evaluated_attempt_index is not None
        and 0 <= evaluated_attempt_index < len(attempts)
        and isinstance(attempts[evaluated_attempt_index].get("checks"), Mapping)
    ):
        best_attempt_checks = dict(
            _as_mapping(attempts[evaluated_attempt_index].get("checks"))
        )
    if not best_attempt_checks:
        best_attempt_checks = dict(_as_mapping(trace_payload.get("final_checks")))

    terminal_attempt_checks = {}
    if attempts and isinstance(attempts[-1].get("checks"), Mapping):
        terminal_attempt_checks = dict(_as_mapping(attempts[-1].get("checks")))

    best_failure_code = (
        _text_value(attempts[evaluated_attempt_index].get("failure_code")) or ""
        if evaluated_attempt_index is not None
        and 0 <= evaluated_attempt_index < len(attempts)
        else ""
    )
    terminal_failure_code = _text_value(
        run_payload.get("terminal_failure_code")
    ) or _text_value(trace_payload.get("terminal_failure_code"))
    last_attempt_failure_code = _text_value(
        run_payload.get("last_attempt_failure_code")
    ) or _text_value(trace_payload.get("last_attempt_failure_code"))
    best_pipeline_runnable = _coerce_bool(best_attempt_checks.get("pipeline_runnable"))
    terminal_pipeline_runnable = _coerce_bool(
        terminal_attempt_checks.get("pipeline_runnable")
    )
    best_core_runnable = _coerce_bool(best_attempt_checks.get("core_checks_passed"))
    terminal_core_runnable = _coerce_bool(
        terminal_attempt_checks.get("core_checks_passed")
    )
    best_generated_tests = _coerce_bool(
        best_attempt_checks.get("generated_tests_passed")
    )
    terminal_generated_tests = _coerce_bool(
        terminal_attempt_checks.get("generated_tests_passed")
    )
    best_full_success = _coerce_bool(best_attempt_checks.get("tests_passed"))
    terminal_full_success = _coerce_bool(terminal_attempt_checks.get("tests_passed"))
    regressed_after_best_attempt = bool(
        best_pipeline_runnable is True and terminal_pipeline_runnable is not True
    ) or bool(best_full_success is True and terminal_full_success is not True)
    return {
        "mode": mode,
        "run_id": str(run_payload.get("run_id", run_dir.name)).strip() or run_dir.name,
        "task_id": str(run_payload.get("task_id", "unknown")).strip() or "unknown",
        "status": str(run_payload.get("status", "unknown")).strip().lower()
        or "unknown",
        "evaluated_attempt_index": evaluated_attempt_index,
        "terminal_failure_code": terminal_failure_code,
        "last_attempt_failure_code": last_attempt_failure_code,
        "best_attempt_failure_code": best_failure_code or None,
        "best_attempt_importable": _coerce_bool(best_attempt_checks.get("importable")),
        "best_attempt_core_runnable": best_core_runnable,
        "best_attempt_generated_tests_passed": best_generated_tests,
        "best_attempt_full_test_success": best_full_success,
        "best_attempt_pipeline_runnable": best_pipeline_runnable,
        "terminal_importable": _coerce_bool(terminal_attempt_checks.get("importable")),
        "terminal_core_runnable": terminal_core_runnable,
        "terminal_generated_tests_passed": terminal_generated_tests,
        "terminal_full_test_success": terminal_full_success,
        "terminal_pipeline_runnable": terminal_pipeline_runnable,
        "regressed_after_best_attempt": regressed_after_best_attempt,
    }


def _write_table(
    path: Path, *, columns: tuple[str, ...], rows: list[dict[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def extract_metrics(
    *,
    artifact_root: Path,
    output_path: Path,
    task_id_filter: str | None = None,
    catalog_path: Path | None = None,
    annotations_path: Path | None = None,
    runs_root: Path | None = None,
) -> dict[str, Any]:
    selected_runs_root = _resolve_runs_root(
        artifact_root=artifact_root,
        runs_root=runs_root,
    )
    selected_runs_root.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    annotations_file = (
        annotations_path
        if annotations_path is not None
        else Path("research/annotations/run_failures.jsonl")
    )
    manual_labels = _load_manual_labels(annotations_file)
    catalog_tokens = _load_catalog_tokens(catalog_path)
    sqlite_runs = _load_runs_from_sqlite(artifact_root)

    run_rows: list[dict[str, Any]] = []
    normalized_rows: list[dict[str, Any]] = []
    diagnostic_quality_rows: list[dict[str, Any]] = []
    coding_best_attempt_rows: list[dict[str, Any]] = []
    primary_role_budget_rows: list[dict[str, Any]] = []
    stress_signal_rows: list[dict[str, Any]] = []
    # AI-ANCHOR: metrics-run-discovery: support both flat runs/<run_id> and
    # grouped runs/<command-*>/<run_id> layouts with deterministic ordering.
    for run_dir in _discover_run_dirs(selected_runs_root):
        run_id = run_dir.name
        sqlite_payload = sqlite_runs.get(run_id, {})
        bundle_metadata = load_bundle_metadata(
            run_dir=run_dir,
            sqlite_payload=sqlite_payload,
        )
        payload = dict(
            _as_mapping(bundle_metadata.get("root_run_payload")) or sqlite_payload
        )
        task_id = str(bundle_metadata.get("task_id") or "").strip() or "unknown"
        status = str(bundle_metadata.get("status", "unknown")).strip().lower()
        mode = (
            str(bundle_metadata.get("condition", "spec2vision")).strip()
            or "spec2vision"
        )
        if not _run_matches_filters(
            run_id=run_id,
            task_id=task_id,
            task_id_filter=task_id_filter,
            catalog_tokens=catalog_tokens,
        ):
            continue

        findings = _normalize_finding_payloads(
            run_id=run_id,
            run_status=status,
            payload=payload,
        )
        summary_payload = _as_mapping(bundle_metadata.get("failure_summary"))
        run_outcome = _as_mapping(bundle_metadata.get("run_outcome"))
        shallow_contract_payload = _safe_read_mapping(
            run_dir / "shallow_contract_report.json"
        )
        repeat_index = int(bundle_metadata.get("repeat_index", 0) or 0)
        repeat_seed = bundle_metadata.get("repeat_seed")
        repeat_group_id = bundle_metadata.get("repeat_group_id")
        wave_id = bundle_metadata.get("wave_id")
        evaluation_profile = _resolve_evaluation_profile(
            bundle_metadata=bundle_metadata,
            outcome=run_outcome,
        )
        semantic_payload = _load_semantic_eval(run_dir)
        label = _resolve_label(
            run_id=run_id,
            run_status=status,
            findings=findings,
            run_summary=summary_payload,
            manual_labels=manual_labels,
        )
        fallback_spec_constraints_satisfied = not any(
            getattr(finding, "code", "") in SPEC_VIOLATION_CODES for finding in findings
        )
        tests_executed = _resolve_outcome_bool(
            outcome=run_outcome,
            keys=("tests_executed",),
            fallback=_tests_executed(run_dir, mode=mode),
        )
        tests_passed = _resolve_outcome_bool(
            outcome=run_outcome,
            keys=("tests_passed",),
            fallback=False,
        )
        tests_generated = _resolve_outcome_bool(
            outcome=run_outcome,
            keys=("tests_generated",),
            fallback=(
                run_dir / "roles" / "tester" / "tests" / "test_imports.py"
            ).exists(),
        )
        pipeline_runnable = _resolve_outcome_bool(
            outcome=run_outcome,
            keys=("pipeline_runnable",),
            fallback=bool(_has_executable_code_artifacts(run_dir) and tests_executed),
        )
        executable_code_generated = _resolve_outcome_bool(
            outcome=run_outcome,
            keys=(
                "pipeline_runnable",
                "generator_importable",
                "required_generator_artifacts_present",
            ),
            fallback=_has_executable_code_artifacts(run_dir),
        )
        spec_constraints_satisfied = _resolve_outcome_bool(
            outcome=run_outcome,
            keys=("spec_constraints_heuristically_satisfied",),
            fallback=fallback_spec_constraints_satisfied,
        )
        semantic_alignment_passed = _resolve_semantic_alignment(
            outcome=run_outcome,
            findings=findings,
            semantic_payload=semantic_payload,
        )
        semantic_alignment_status = _semantic_alignment_status(
            outcome=run_outcome,
            findings=findings,
            semantic_payload=semantic_payload,
        )
        step_payloads = _step_payloads_for_run(
            run_dir=run_dir,
            mode=mode,
            payload=payload,
        )
        telemetry = _telemetry_totals(step_payloads)
        duration_total = float(telemetry["duration_ms"])
        estimated_tokens_prompt = int(telemetry["prompt_tokens"])
        estimated_tokens_output = int(telemetry["completion_tokens"])
        estimated_tokens_total = int(telemetry["total_tokens"])
        llm_call_count = int(telemetry["llm_call_count"])
        tokens_estimated = bool(telemetry["tokens_estimated"])
        artifact_complete = _coerce_bool(
            _as_mapping(run_outcome).get("artifact_complete")
        )
        transport_completed = _to_bool_completed(status)
        raw_generated_tests_passed = _coerce_bool(
            _as_mapping(run_outcome).get("generated_tests_passed")
        )
        raw_core_checks_passed = _coerce_bool(
            _as_mapping(run_outcome).get("core_checks_passed")
        )
        raw_structural_repair_triggered = _coerce_bool(
            _as_mapping(run_outcome).get("structural_repair_triggered")
        )
        raw_structural_repair_attempt_count = _coerce_nonnegative_int(
            _as_mapping(run_outcome).get("structural_repair_attempt_count")
        )
        raw_structural_repair_resolved_fatal_findings = _coerce_bool(
            _as_mapping(run_outcome).get("structural_repair_resolved_fatal_findings")
        )
        raw_repair_blocked_by_disabled_setting = _coerce_bool(
            _as_mapping(run_outcome).get("repair_blocked_by_disabled_setting")
        )
        raw_generator_retry_count = _coerce_nonnegative_int(
            _as_mapping(run_outcome).get("generator_retry_count")
        )
        raw_role_retry_count = _coerce_nonnegative_int(
            _as_mapping(run_outcome).get("role_retry_count")
        )
        core_runnable = _derived_core_runnable(
            mode=mode,
            outcome=run_outcome,
        )
        generated_tests_passed = _derived_generated_tests_passed(
            mode=mode,
            outcome=run_outcome,
        )
        full_test_success = _derived_full_test_success(
            mode=mode,
            outcome=run_outcome,
            core_runnable=core_runnable,
            generated_tests_passed=generated_tests_passed,
        )
        strict_contract_success = _strict_contract_success_from_shallow(
            shallow_contract_payload
        )
        strict_delivery_success = _strict_delivery_success_from_shallow(
            full_test_success=full_test_success,
            shallow_contract_payload=shallow_contract_payload,
        )
        diagnostic_code, diagnostic_stage = _dominant_diagnostic_signal(
            outcome=run_outcome,
            summary_payload=summary_payload,
            label=label,
        )
        blocker_code, blocker_stage = _dominant_blocker_signal(
            run_dir=run_dir,
            status=status,
            outcome=run_outcome,
            diagnostic_code=diagnostic_code,
            diagnostic_stage=diagnostic_stage,
        )
        advisory_warning_present = bool(
            status == "completed"
            and blocker_code is None
            and (
                _has_warning_like_finding(findings)
                or _summary_has_advisory_signal(
                    summary_payload=summary_payload,
                    outcome=run_outcome,
                )
            )
        )
        diagnostic_quality = _diagnostic_quality_flags(
            run_dir=run_dir,
            findings=findings,
            summary_payload=summary_payload,
            outcome=run_outcome,
        )

        run_rows.append(
            {
                "run_id": run_id,
                "task_id": task_id,
                "repeat_index": repeat_index,
                "repeat_seed": repeat_seed,
                "repeat_group_id": repeat_group_id,
                "wave_id": wave_id,
                "status": status,
                "mode": mode,
                "label_category": label.get("category"),
                "label_source": label.get("label_source"),
                "label_confidence": float(label.get("confidence", 0.0)),
                "dominant_stage": label.get("dominant_stage"),
                "dominant_role": _dominant_role_from_findings(findings),
                "dominant_finding_codes": list(label.get("dominant_finding_codes", [])),
                "duration_total_ms": duration_total,
                "estimated_tokens_prompt": estimated_tokens_prompt,
                "estimated_tokens_output": estimated_tokens_output,
                "estimated_tokens_total": estimated_tokens_total,
                "llm_call_count": llm_call_count,
                "tokens_estimated": tokens_estimated,
                "executable_code_generated": executable_code_generated,
                "pipeline_runnable": pipeline_runnable,
                "tests_generated": tests_generated,
                "tests_executed": tests_executed,
                "tests_passed": tests_passed,
                "spec_constraints_satisfied": spec_constraints_satisfied,
                "semantic_alignment_passed": semantic_alignment_passed,
                "semantic_alignment_status": semantic_alignment_status,
                "transport_completed": transport_completed,
                "artifact_complete": artifact_complete,
                "core_runnable": core_runnable,
                "generated_tests_passed": generated_tests_passed,
                "full_test_success": full_test_success,
                "strict_contract_success": strict_contract_success,
                "strict_delivery_success": strict_delivery_success,
                "advisory_warning_present": advisory_warning_present,
                "dominant_blocker_code": blocker_code,
                "dominant_blocker_stage": blocker_stage,
                "dominant_diagnostic_code": diagnostic_code,
                "dominant_diagnostic_stage": diagnostic_stage,
                "run_dir_path": run_dir.as_posix(),
                "run_outcome_path": (run_dir / "run_outcome.json").as_posix(),
                "failure_summary_path": (run_dir / "failure_summary.json").as_posix(),
                "stress_trace_path": _stress_trace_path_for_mode(
                    run_dir=run_dir,
                    mode=mode,
                ),
                **diagnostic_quality,
            }
        )
        normalized_rows.append(
            {
                "mode": mode,
                "condition": mode,
                "task_id": task_id,
                "run_id": run_id,
                "repeat_index": repeat_index,
                "repeat_seed": "" if repeat_seed is None else str(repeat_seed),
                "repeat_group_id": (
                    "" if repeat_group_id is None else str(repeat_group_id)
                ),
                "wave_id": "" if wave_id is None else str(wave_id),
                "evaluation_profile": evaluation_profile,
                "status": status,
                "label_category": label.get("category"),
                "label_source": label.get("label_source"),
                "label_confidence": float(label.get("confidence", 0.0)),
                "semantic_alignment_status": semantic_alignment_status,
                "semantic_alignment_passed": semantic_alignment_passed,
                "transport_completed": transport_completed,
                "artifact_complete": artifact_complete,
                "core_runnable": core_runnable,
                "generated_tests_passed": generated_tests_passed,
                "full_test_success": full_test_success,
                "strict_contract_success": strict_contract_success,
                "strict_delivery_success": strict_delivery_success,
                "advisory_warning_present": advisory_warning_present,
                "dominant_blocker_code": blocker_code,
                "dominant_blocker_stage": blocker_stage,
                "dominant_diagnostic_code": diagnostic_code,
                "dominant_diagnostic_stage": diagnostic_stage,
                "raw_pipeline_runnable": pipeline_runnable,
                "raw_tests_passed": tests_passed,
                "raw_generated_tests_passed": raw_generated_tests_passed,
                "raw_core_checks_passed": raw_core_checks_passed,
                "raw_structural_repair_triggered": raw_structural_repair_triggered,
                "raw_structural_repair_attempt_count": raw_structural_repair_attempt_count,
                "raw_structural_repair_resolved_fatal_findings": (
                    raw_structural_repair_resolved_fatal_findings
                ),
                "raw_repair_blocked_by_disabled_setting": (
                    raw_repair_blocked_by_disabled_setting
                ),
                "raw_generator_retry_count": raw_generator_retry_count,
                "raw_role_retry_count": raw_role_retry_count,
                "run_outcome_path": (run_dir / "run_outcome.json").as_posix(),
                "failure_summary_path": (run_dir / "failure_summary.json").as_posix(),
                "stress_trace_path": _stress_trace_path_for_mode(
                    run_dir=run_dir,
                    mode=mode,
                ),
            }
        )
        diagnostic_quality_rows.append(
            {
                "mode": mode,
                "task_id": task_id,
                "run_id": run_id,
                "status": status,
                **diagnostic_quality,
            }
        )
        stress_signal_rows.append(
            _stress_signal_row(
                run_dir=run_dir,
                run_id=run_id,
                task_id=task_id,
                mode=mode,
                status=status,
                payload=payload,
                run_outcome=run_outcome,
                findings=findings,
                full_test_success=full_test_success,
                evaluation_profile=evaluation_profile,
                repeat_index=repeat_index,
                repeat_seed=repeat_seed,
                repeat_group_id=repeat_group_id,
                wave_id=wave_id,
            )
        )
        if mode in CODING_STYLE_BASELINE_MODES:
            best_attempt_row = _coding_best_attempt_row(run_dir, mode=mode)
            if best_attempt_row is not None:
                coding_best_attempt_rows.append(best_attempt_row)
        if mode == "spec2vision":
            for step_payload in step_payloads:
                primary_role_budget_rows.append(
                    {
                        "role": str(step_payload.get("role", "unknown")).strip()
                        or "unknown",
                        "duration_ms": float(
                            step_payload.get("duration_ms", 0.0) or 0.0
                        ),
                        "llm_call_count": int(
                            step_payload.get("llm_call_count", 0) or 0
                        ),
                        "prompt_tokens": int(step_payload.get("prompt_tokens", 0) or 0),
                        "completion_tokens": int(
                            step_payload.get("completion_tokens", 0) or 0
                        ),
                        "total_tokens": int(step_payload.get("total_tokens", 0) or 0),
                        "tokens_estimated": bool(
                            step_payload.get("tokens_estimated", False)
                        ),
                    }
                )

    run_rows = sorted(
        run_rows,
        key=lambda item: (str(item["mode"]), str(item["task_id"]), str(item["run_id"])),
    )

    success_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        success_group[(str(row["mode"]), str(row["task_id"]))].append(row)
    success_rows: list[dict[str, Any]] = []
    for mode, task_id in sorted(success_group):
        entries = success_group[(mode, task_id)]
        total_runs = len(entries)
        completed_runs = sum(
            1 for item in entries if _to_bool_completed(str(item["status"]))
        )
        failed_runs = sum(1 for item in entries if str(item["status"]) == "failed")
        success_rows.append(
            {
                "mode": mode,
                "task_id": task_id,
                "total_runs": total_runs,
                "completed_runs": completed_runs,
                "failed_runs": failed_runs,
                "success_rate_pct": _pct(completed_runs, total_runs),
            }
        )

    failed_rows = [item for item in run_rows if str(item["status"]) == "failed"]
    failed_group_count: dict[tuple[str, str], int] = defaultdict(int)
    for row in failed_rows:
        failed_group_count[(str(row["mode"]), str(row["task_id"]))] += 1

    failure_category_counter: Counter[tuple[str, str, str]] = Counter()
    for row in failed_rows:
        category = row.get("label_category")
        if not isinstance(category, str) or category not in FAILURE_CATEGORIES:
            continue
        failure_category_counter[(str(row["mode"]), str(row["task_id"]), category)] += 1
    failure_frequency_rows: list[dict[str, Any]] = []
    for mode, task_id, category in sorted(failure_category_counter):
        count = failure_category_counter[(mode, task_id, category)]
        failed_total = failed_group_count[(mode, task_id)]
        failure_frequency_rows.append(
            {
                "mode": mode,
                "task_id": task_id,
                "failure_category": category,
                "count": count,
                "pct_of_failed_runs": _pct(count, failed_total),
            }
        )

    stage_counter: Counter[tuple[str, str, str]] = Counter()
    for row in failed_rows:
        stage = row.get("dominant_stage")
        stage_value = "unknown" if not isinstance(stage, str) or not stage else stage
        stage_counter[(str(row["mode"]), str(row["task_id"]), stage_value)] += 1
    failure_by_stage_rows = [
        {
            "mode": mode,
            "task_id": task_id,
            "dominant_stage": stage,
            "count": count,
        }
        for mode, task_id, stage in sorted(stage_counter)
        for count in [stage_counter[(mode, task_id, stage)]]
    ]

    role_counter: Counter[tuple[str, str, str]] = Counter()
    for row in failed_rows:
        role = row.get("dominant_role")
        role_value = "unknown" if not isinstance(role, str) or not role else role
        role_counter[(str(row["mode"]), str(row["task_id"]), role_value)] += 1
    failure_by_role_rows = [
        {
            "mode": mode,
            "task_id": task_id,
            "dominant_role": role,
            "count": count,
        }
        for mode, task_id, role in sorted(role_counter)
        for count in [role_counter[(mode, task_id, role)]]
    ]

    time_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        time_group[(str(row["mode"]), str(row["task_id"]))].append(row)
    time_rows: list[dict[str, Any]] = []
    for mode, task_id in sorted(time_group):
        entries = time_group[(mode, task_id)]
        run_count = len(entries)
        telemetry_coverage_runs = sum(
            1
            for item in entries
            if float(item.get("duration_total_ms", 0.0) or 0.0) > 0.0
        )
        total_duration = round(
            sum(float(item["duration_total_ms"]) for item in entries), 3
        )
        total_prompt_tokens = sum(
            int(item["estimated_tokens_prompt"]) for item in entries
        )
        total_output_tokens = sum(
            int(item["estimated_tokens_output"]) for item in entries
        )
        total_tokens = sum(int(item["estimated_tokens_total"]) for item in entries)
        total_llm_calls = sum(int(item["llm_call_count"]) for item in entries)
        mean_duration = (
            round(total_duration / float(run_count), 3) if run_count else 0.0
        )
        mean_total_tokens = (
            round(total_tokens / float(run_count), 3) if run_count else 0.0
        )
        mean_llm_calls = (
            round(total_llm_calls / float(run_count), 3) if run_count else 0.0
        )
        completed_count = sum(
            1 for item in entries if item.get("transport_completed") is True
        )
        core_runnable_count = sum(
            1 for item in entries if item.get("core_runnable") is True
        )
        time_rows.append(
            {
                "mode": mode,
                "task_id": task_id,
                "run_count": run_count,
                "telemetry_coverage_runs": telemetry_coverage_runs,
                "total_duration_ms": total_duration,
                "mean_duration_ms": mean_duration,
                "total_llm_call_count": total_llm_calls,
                "mean_llm_call_count": mean_llm_calls,
                "total_estimated_tokens_prompt": total_prompt_tokens,
                "total_estimated_tokens_output": total_output_tokens,
                "total_estimated_tokens": total_tokens,
                "mean_estimated_tokens": mean_total_tokens,
                "tokens_per_completed_run": (
                    round(total_tokens / float(completed_count), 3)
                    if completed_count
                    else ""
                ),
                "tokens_per_core_runnable_run": (
                    round(total_tokens / float(core_runnable_count), 3)
                    if core_runnable_count
                    else ""
                ),
                "time_per_core_runnable_run_ms": (
                    round(total_duration / float(core_runnable_count), 3)
                    if core_runnable_count
                    else ""
                ),
                "tokens_are_estimated": str(
                    any(bool(item.get("tokens_estimated")) for item in entries)
                ).lower(),
            }
        )

    dominant_code_counter: Counter[tuple[str, str, str]] = Counter()
    for row in failed_rows:
        codes = row.get("dominant_finding_codes")
        if isinstance(codes, list) and codes:
            dominant_code = str(codes[0])
        else:
            dominant_code = "none"
        dominant_code_counter[
            (str(row["mode"]), str(row["task_id"]), dominant_code)
        ] += 1
    dominant_rows = [
        {
            "mode": mode,
            "task_id": task_id,
            "dominant_finding_code": code,
            "count": count,
        }
        for mode, task_id, code in sorted(dominant_code_counter)
        for count in [dominant_code_counter[(mode, task_id, code)]]
    ]

    budget_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        budget_group[str(row["mode"])].append(row)
    budget_rows: list[dict[str, Any]] = []
    for mode, entries in sorted(budget_group.items()):
        run_count = len(entries)
        telemetry_coverage_runs = sum(
            1
            for item in entries
            if float(item.get("duration_total_ms", 0.0) or 0.0) > 0.0
        )
        total_duration = round(
            sum(float(item.get("duration_total_ms", 0.0) or 0.0) for item in entries),
            3,
        )
        total_llm_calls = sum(
            int(item.get("llm_call_count", 0) or 0) for item in entries
        )
        total_prompt_tokens = sum(
            int(item.get("estimated_tokens_prompt", 0) or 0) for item in entries
        )
        total_completion_tokens = sum(
            int(item.get("estimated_tokens_output", 0) or 0) for item in entries
        )
        total_tokens = sum(
            int(item.get("estimated_tokens_total", 0) or 0) for item in entries
        )
        completed_count = sum(
            1 for item in entries if item.get("transport_completed") is True
        )
        core_runnable_count = sum(
            1 for item in entries if item.get("core_runnable") is True
        )
        budget_rows.append(
            {
                "mode": mode,
                "run_count": run_count,
                "telemetry_coverage_runs": telemetry_coverage_runs,
                "total_duration_ms": total_duration,
                "mean_duration_ms": (
                    round(total_duration / float(run_count), 3) if run_count else 0.0
                ),
                "total_llm_call_count": total_llm_calls,
                "mean_llm_call_count": (
                    round(total_llm_calls / float(run_count), 3) if run_count else 0.0
                ),
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "total_tokens": total_tokens,
                "mean_total_tokens": (
                    round(total_tokens / float(run_count), 3) if run_count else 0.0
                ),
                "tokens_per_completed_run": (
                    round(total_tokens / float(completed_count), 3)
                    if completed_count
                    else ""
                ),
                "tokens_per_core_runnable_run": (
                    round(total_tokens / float(core_runnable_count), 3)
                    if core_runnable_count
                    else ""
                ),
                "time_per_core_runnable_run_ms": (
                    round(total_duration / float(core_runnable_count), 3)
                    if core_runnable_count
                    else ""
                ),
                "tokens_are_estimated": str(
                    any(bool(item.get("tokens_estimated")) for item in entries)
                ).lower(),
            }
        )

    stress_signal_rows = sorted(
        stress_signal_rows,
        key=lambda item: (
            str(item["mode"]),
            str(item["task_id"]),
            str(item["run_id"]),
        ),
    )
    stress_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in stress_signal_rows:
        stress_group[
            (
                str(row.get("mode", "unknown")),
                str(row.get("evaluation_profile", "standard")),
            )
        ].append(row)
    stress_by_condition_rows: list[dict[str, Any]] = []
    for (mode, evaluation_profile), entries in sorted(stress_group.items()):
        run_count = len(entries)
        first_pass_success_runs = sum(
            1 for item in entries if bool(item.get("first_pass_success"))
        )
        repair_needed_runs = sum(
            1 for item in entries if bool(item.get("repair_needed"))
        )
        structural_repair_triggered_runs = sum(
            1 for item in entries if bool(item.get("structural_repair_triggered"))
        )
        structural_repair_resolved_runs = sum(
            1
            for item in entries
            if bool(item.get("structural_repair_resolved_fatal_findings"))
        )
        repair_blocked_by_disabled_setting_runs = sum(
            1 for item in entries if bool(item.get("repair_blocked_by_disabled_setting"))
        )
        repair_success_runs = sum(
            1
            for item in entries
            if bool(item.get("repair_success_after_first_failure"))
        )
        contract_violation_runs = sum(
            1 for item in entries if bool(item.get("contract_violation_present"))
        )
        critic_detected_issue_runs = sum(
            1
            for item in entries
            if int(item.get("critic_detected_issue_count", 0) or 0) > 0
        )
        remediation_hint_runs = sum(
            1 for item in entries if bool(item.get("remediation_hint_present"))
        )
        total_retry_count = sum(
            int(item.get("retry_count", 0) or 0) for item in entries
        )
        total_structural_repair_attempt_count = sum(
            int(item.get("structural_repair_attempt_count", 0) or 0)
            for item in entries
        )
        total_generator_retry_count = sum(
            int(item.get("generator_retry_count", 0) or 0) for item in entries
        )
        total_role_retry_count = sum(
            int(item.get("role_retry_count", 0) or 0) for item in entries
        )
        total_failed_checks_before_success = sum(
            int(item.get("failed_checks_before_success", 0) or 0) for item in entries
        )
        total_critic_detected_issue_count = sum(
            int(item.get("critic_detected_issue_count", 0) or 0) for item in entries
        )
        stress_by_condition_rows.append(
            {
                "mode": mode,
                "evaluation_profile": evaluation_profile,
                "run_count": run_count,
                "first_pass_success_runs": first_pass_success_runs,
                "first_pass_success_rate_pct": _pct(first_pass_success_runs, run_count),
                "repair_needed_runs": repair_needed_runs,
                "repair_needed_rate_pct": _pct(repair_needed_runs, run_count),
                "structural_repair_triggered_runs": structural_repair_triggered_runs,
                "structural_repair_triggered_rate_pct": _pct(
                    structural_repair_triggered_runs,
                    run_count,
                ),
                "structural_repair_resolved_runs": structural_repair_resolved_runs,
                "structural_repair_resolved_rate_pct": _pct(
                    structural_repair_resolved_runs,
                    structural_repair_triggered_runs,
                ),
                "repair_blocked_by_disabled_setting_runs": (
                    repair_blocked_by_disabled_setting_runs
                ),
                "repair_blocked_by_disabled_setting_rate_pct": _pct(
                    repair_blocked_by_disabled_setting_runs,
                    run_count,
                ),
                "repair_success_after_first_failure_runs": repair_success_runs,
                "repair_success_after_first_failure_rate_pct": _pct(
                    repair_success_runs,
                    repair_needed_runs,
                ),
                "mean_structural_repair_attempt_count": (
                    round(total_structural_repair_attempt_count / float(run_count), 3)
                    if run_count
                    else 0.0
                ),
                "mean_generator_retry_count": (
                    round(total_generator_retry_count / float(run_count), 3)
                    if run_count
                    else 0.0
                ),
                "mean_role_retry_count": (
                    round(total_role_retry_count / float(run_count), 3)
                    if run_count
                    else 0.0
                ),
                "mean_retry_count": (
                    round(total_retry_count / float(run_count), 3) if run_count else 0.0
                ),
                "mean_failed_checks_before_success": (
                    round(total_failed_checks_before_success / float(run_count), 3)
                    if run_count
                    else 0.0
                ),
                "contract_violation_runs": contract_violation_runs,
                "contract_violation_rate_pct": _pct(contract_violation_runs, run_count),
                "critic_detected_issue_runs": critic_detected_issue_runs,
                "critic_detected_issue_rate_pct": _pct(
                    critic_detected_issue_runs,
                    run_count,
                ),
                "mean_critic_detected_issue_count": (
                    round(total_critic_detected_issue_count / float(run_count), 3)
                    if run_count
                    else 0.0
                ),
                "remediation_hint_runs": remediation_hint_runs,
                "remediation_hint_rate_pct": _pct(remediation_hint_runs, run_count),
            }
        )

    stress_rows_by_run = {
        str(item.get("run_id", "")).strip(): item
        for item in stress_signal_rows
        if str(item.get("run_id", "")).strip()
    }
    paired_primary_rows = _pair_primary_rows(
        run_rows=run_rows,
        stress_rows_by_run=stress_rows_by_run,
    )
    critic_paired_stats_rows = _critic_paired_stats_rows(pairs=paired_primary_rows)
    critic_value_case_rows = _critic_value_case_rows(
        pairs=paired_primary_rows,
        runs_root=selected_runs_root.as_posix(),
    )
    critic_case_study_rows = _critic_case_studies(case_rows=critic_value_case_rows)

    # AI-ANCHOR: analysis-headline-rates: emit condition-level Wilson intervals
    # for reviewer-facing delivery metrics without changing raw run semantics.
    headline_metric_keys = (
        "transport_completed",
        "artifact_complete",
        "core_runnable",
        "generated_tests_passed",
        "full_test_success",
        "strict_delivery_success",
        "advisory_warning_present",
    )
    headline_rate_rows: list[dict[str, Any]] = []
    for mode, entries in sorted(budget_group.items()):
        for metric in headline_metric_keys:
            rate = aggregate_boolean_rate(entries, metric)
            headline_rate_rows.append(
                {
                    "mode": mode,
                    "metric": metric,
                    "known_runs": int(rate.get("known", 0) or 0),
                    "true_runs": int(rate.get("true", 0) or 0),
                    "false_runs": int(rate.get("false", 0) or 0),
                    "rate_pct": rate.get("rate_pct", 0.0),
                    "confidence_level_pct": rate.get("confidence_level_pct", 95.0),
                    "ci_method": rate.get("ci_method", "wilson"),
                    "ci_low_pct": rate.get("ci_low_pct"),
                    "ci_high_pct": rate.get("ci_high_pct"),
                }
            )

    primary_role_rows: list[dict[str, Any]] = []
    role_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in primary_role_budget_rows:
        role_group[str(row["role"])].append(row)
    for role, entries in sorted(role_group.items()):
        run_count = len(entries)
        total_duration = round(
            sum(float(item.get("duration_ms", 0.0) or 0.0) for item in entries), 3
        )
        total_llm_calls = sum(
            int(item.get("llm_call_count", 0) or 0) for item in entries
        )
        total_prompt_tokens = sum(
            int(item.get("prompt_tokens", 0) or 0) for item in entries
        )
        total_completion_tokens = sum(
            int(item.get("completion_tokens", 0) or 0) for item in entries
        )
        total_tokens = sum(int(item.get("total_tokens", 0) or 0) for item in entries)
        primary_role_rows.append(
            {
                "role": role,
                "run_count": run_count,
                "total_duration_ms": total_duration,
                "mean_duration_ms": (
                    round(total_duration / float(run_count), 3) if run_count else 0.0
                ),
                "total_llm_call_count": total_llm_calls,
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "total_tokens": total_tokens,
                "tokens_are_estimated": str(
                    any(bool(item.get("tokens_estimated")) for item in entries)
                ).lower(),
            }
        )

    # AI-ANCHOR: analysis-paper-tables: emit deterministic phase-2 paper tables from normalized per-run labels and runtime telemetry.
    output_dir = output_path.parent
    success_rates_path = output_dir / "success_rates.csv"
    failure_frequencies_path = output_dir / "failure_frequencies.csv"
    failure_by_stage_path = output_dir / "failure_by_stage.csv"
    failure_by_role_path = output_dir / "failure_by_role.csv"
    time_token_path = output_dir / "time_token.csv"
    dominant_failures_path = output_dir / "dominant_failures.csv"
    normalized_outcomes_path = output_dir / "normalized_outcomes.csv"
    budget_by_condition_path = output_dir / "budget_by_condition.csv"
    headline_rates_path = output_dir / "headline_rates_by_condition.csv"
    primary_role_budget_path = output_dir / "primary_role_budget.csv"
    best_attempt_path = output_dir / "coding_best_attempts.csv"
    diagnostic_quality_path = output_dir / "diagnostic_quality.csv"
    stress_signals_path = output_dir / "stress_signals.csv"
    stress_signals_by_condition_path = output_dir / "stress_signals_by_condition.csv"
    critic_paired_stats_path = output_dir / "critic_paired_stats.csv"
    critic_value_cases_path = output_dir / "critic_value_cases.csv"
    critic_value_cases_json_path = output_dir / "critic_value_cases.json"
    critic_case_studies_path = output_dir / "critic_case_studies.csv"
    critic_case_studies_json_path = output_dir / "critic_case_studies.json"
    critic_case_studies_md_path = output_dir / "critic_case_studies.md"

    _write_table(success_rates_path, columns=SUCCESS_RATES_COLUMNS, rows=success_rows)
    _write_table(
        failure_frequencies_path,
        columns=FAILURE_FREQUENCIES_COLUMNS,
        rows=failure_frequency_rows,
    )
    _write_table(
        failure_by_stage_path,
        columns=FAILURE_BY_STAGE_COLUMNS,
        rows=failure_by_stage_rows,
    )
    _write_table(
        failure_by_role_path,
        columns=FAILURE_BY_ROLE_COLUMNS,
        rows=failure_by_role_rows,
    )
    _write_table(time_token_path, columns=TIME_TOKEN_COLUMNS, rows=time_rows)
    _write_table(
        dominant_failures_path,
        columns=DOMINANT_FAILURE_COLUMNS,
        rows=dominant_rows,
    )
    _write_table(
        normalized_outcomes_path,
        columns=NORMALIZED_OUTCOME_COLUMNS,
        rows=normalized_rows,
    )
    _write_table(
        budget_by_condition_path,
        columns=BUDGET_BY_CONDITION_COLUMNS,
        rows=budget_rows,
    )
    _write_table(
        headline_rates_path,
        columns=HEADLINE_RATE_COLUMNS,
        rows=headline_rate_rows,
    )
    _write_table(
        primary_role_budget_path,
        columns=PRIMARY_ROLE_BUDGET_COLUMNS,
        rows=primary_role_rows,
    )
    _write_table(
        best_attempt_path,
        columns=BEST_ATTEMPT_COLUMNS,
        rows=coding_best_attempt_rows,
    )
    _write_table(
        diagnostic_quality_path,
        columns=DIAGNOSTIC_QUALITY_COLUMNS,
        rows=diagnostic_quality_rows,
    )
    _write_table(
        stress_signals_path,
        columns=STRESS_SIGNALS_COLUMNS,
        rows=stress_signal_rows,
    )
    _write_table(
        stress_signals_by_condition_path,
        columns=STRESS_SIGNALS_BY_CONDITION_COLUMNS,
        rows=stress_by_condition_rows,
    )
    _write_table(
        critic_paired_stats_path,
        columns=CRITIC_PAIRED_STATS_COLUMNS,
        rows=critic_paired_stats_rows,
    )
    _write_table(
        critic_value_cases_path,
        columns=CRITIC_VALUE_CASE_COLUMNS,
        rows=critic_value_case_rows,
    )
    _write_table(
        critic_case_studies_path,
        columns=CRITIC_CASE_STUDY_COLUMNS,
        rows=critic_case_study_rows,
    )
    critic_value_cases_json_path.write_text(
        json.dumps(
            {
                "runs_root": selected_runs_root.as_posix(),
                "pair_count": len(paired_primary_rows),
                "case_count": len(critic_value_case_rows),
                "case_type_counts": dict(
                    Counter(
                        str(item.get("case_type", ""))
                        for item in critic_value_case_rows
                    )
                ),
                "cases": critic_value_case_rows,
            },
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    critic_case_studies_json_path.write_text(
        json.dumps(
            {
                "runs_root": selected_runs_root.as_posix(),
                "count": len(critic_case_study_rows),
                "cases": critic_case_study_rows,
            },
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    critic_case_studies_md_path.write_text(
        _render_case_studies_markdown(critic_case_study_rows) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    label_source_counts = Counter(
        str(item.get("label_source", "unknown")) for item in run_rows
    )
    total_runs = len(run_rows)
    semantic_known_runs = sum(
        1
        for item in run_rows
        if isinstance(item.get("semantic_alignment_passed"), bool)
    )
    semantic_aligned_runs = sum(
        1 for item in run_rows if item.get("semantic_alignment_passed") is True
    )
    summary_row = {
        "artifact_root": artifact_root.as_posix(),
        "runs_root": selected_runs_root.as_posix(),
        "task_id_filter": "" if task_id_filter is None else task_id_filter,
        "catalog_path": "" if catalog_path is None else catalog_path.as_posix(),
        "annotations_path": annotations_file.as_posix(),
        "total_runs": total_runs,
        "failed_runs": len(failed_rows),
        "success_rates_csv": success_rates_path.as_posix(),
        "failure_frequencies_csv": failure_frequencies_path.as_posix(),
        "failure_by_stage_csv": failure_by_stage_path.as_posix(),
        "failure_by_role_csv": failure_by_role_path.as_posix(),
        "time_token_csv": time_token_path.as_posix(),
        "dominant_failures_csv": dominant_failures_path.as_posix(),
        "normalized_outcomes_csv": normalized_outcomes_path.as_posix(),
        "budget_by_condition_csv": budget_by_condition_path.as_posix(),
        "headline_rates_by_condition_csv": headline_rates_path.as_posix(),
        "primary_role_budget_csv": primary_role_budget_path.as_posix(),
        "coding_best_attempts_csv": best_attempt_path.as_posix(),
        "diagnostic_quality_csv": diagnostic_quality_path.as_posix(),
        "stress_signals_csv": stress_signals_path.as_posix(),
        "stress_signals_by_condition_csv": stress_signals_by_condition_path.as_posix(),
        "critic_paired_stats_csv": critic_paired_stats_path.as_posix(),
        "critic_value_cases_csv": critic_value_cases_path.as_posix(),
        "critic_value_cases_json": critic_value_cases_json_path.as_posix(),
        "critic_case_studies_csv": critic_case_studies_path.as_posix(),
        "critic_case_studies_json": critic_case_studies_json_path.as_posix(),
        "critic_case_studies_md": critic_case_studies_md_path.as_posix(),
        "critic_pair_count": len(paired_primary_rows),
        "critic_value_case_count": len(critic_value_case_rows),
        "label_source_final": label_source_counts.get("final", 0),
        "label_source_auto": label_source_counts.get("auto", 0),
        "label_source_fallback": label_source_counts.get("fallback", 0),
        "pct_runs_executable_code": _pct(
            sum(1 for item in run_rows if bool(item.get("executable_code_generated"))),
            total_runs,
        ),
        "pct_runs_tests_executed": _pct(
            sum(1 for item in run_rows if bool(item.get("tests_executed"))),
            total_runs,
        ),
        "pct_runs_spec_constraints_satisfied": _pct(
            sum(1 for item in run_rows if bool(item.get("spec_constraints_satisfied"))),
            total_runs,
        ),
        "semantic_alignment_known_runs": semantic_known_runs,
        "pct_known_runs_semantically_aligned": _pct(
            semantic_aligned_runs,
            semantic_known_runs,
        ),
        "pct_runs_transport_completed": _pct(
            sum(1 for item in run_rows if item.get("transport_completed") is True),
            total_runs,
        ),
        "pct_runs_core_runnable": _pct(
            sum(1 for item in run_rows if item.get("core_runnable") is True),
            total_runs,
        ),
        "pct_runs_full_test_success": _pct(
            sum(1 for item in run_rows if item.get("full_test_success") is True),
            total_runs,
        ),
        "pct_runs_strict_delivery_success": _pct(
            sum(1 for item in run_rows if item.get("strict_delivery_success") is True),
            total_runs,
        ),
    }
    _write_table(
        output_path,
        columns=tuple(summary_row.keys()),
        rows=[summary_row],
    )
    return summary_row


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract deterministic paper-ready failure/success tables from run bundles."
    )
    parser.add_argument(
        "--artifact-root",
        default="artifacts/spec2vision",
        help="Artifact root folder containing runs/<run_id>/ bundles.",
    )
    parser.add_argument(
        "--runs-root",
        default=None,
        help="Optional explicit runs root (for example a grouped command artifact folder).",
    )
    parser.add_argument(
        "--output",
        default="research/analysis/summary_tables.csv",
        help="CSV output path for extractor summary metadata.",
    )
    parser.add_argument(
        "--task-id",
        default=None,
        help="Optional substring filter over task_id/run_id.",
    )
    parser.add_argument(
        "--catalog",
        default=None,
        help="Optional task catalog path (YAML/JSON).",
    )
    parser.add_argument(
        "--annotations",
        default="research/annotations/run_failures.jsonl",
        help="Optional manual final labels JSONL file.",
    )
    args = parser.parse_args()

    row = extract_metrics(
        artifact_root=Path(args.artifact_root),
        output_path=Path(args.output),
        task_id_filter=args.task_id,
        catalog_path=None if args.catalog is None else Path(args.catalog),
        annotations_path=Path(args.annotations),
        runs_root=None if args.runs_root is None else Path(args.runs_root),
    )
    print(json.dumps(row, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
