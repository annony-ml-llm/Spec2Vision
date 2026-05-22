"""Naive baseline runner using the shared RunStore/artifact schema.

CLI example:
  uv run python research/runners/naive_prompt_runner.py --task-id paper-001
  uv run python research/runners/naive_prompt_runner.py --all-tasks
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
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


def run_naive_prompt_baseline(
    *,
    task_id: str,
    db_path: Path,
    artifact_root: Path,
    repeat_index: int = 0,
    repeat_count: int = 1,
    repeat_seed: int | str | None = None,
    repeat_group_id: str | None = None,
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
    run_id = f"baseline-naive-{uuid4().hex[:12]}"
    store = RunStore(db_path=db_path, artifact_root=artifact_root)
    run_dir = artifact_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    mode = "naive_prompt"
    role = AgentRole.ARCHITECT

    run = RunContract(
        run_id=run_id,
        task_id=task_id,
        status=RunStatus.RUNNING,
        created_at=started_at,
        updated_at=started_at,
        cv_spec_version="baseline/v0",
        logs=["naive prompt runner started"],
        config_snapshot={
            "runner": "naive_prompt_runner",
            "mode": mode,
            "llm_client": "spec2vision_agent_runtime.LLMClient",
            "repeat_index": int(repeat_index),
            "repeat_count": int(repeat_count),
            "repeat_seed": repeat_seed,
            "repeat_group_id": repeat_group_id,
        },
    )
    store.create_run(run)

    notes_rel = f"baselines/{mode}/run_notes.md"
    trace_rel = f"baselines/{mode}/trace.json"
    logs_rel = f"baselines/{mode}/logs.txt"
    run_json_rel = f"baselines/{mode}/run.json"
    prompt_rel = f"baselines/{mode}/prompt.txt"
    response_rel = f"baselines/{mode}/response.txt"
    llm_call_rel = f"baselines/{mode}/llm_calls/attempt-00-call-01.json"
    semantic_eval_rel = f"baselines/{mode}/semantic_eval.json"
    notes_path = run_dir / notes_rel
    trace_path = run_dir / trace_rel
    logs_path = run_dir / logs_rel
    run_json_path = run_dir / run_json_rel
    prompt_path = run_dir / prompt_rel
    response_path = run_dir / response_rel
    llm_call_path = run_dir / llm_call_rel

    repo_root = Path(__file__).resolve().parents[2]
    task_context = load_task_context(task_id=task_id, repo_root=repo_root)
    task_context_block = render_task_context_block(task_context)
    prompt = (
        "Build a full computer vision pipeline for task "
        f"{task_id} in one pass. Include architecture, implementation details, tests, and failure analysis.\n\n"
        f"{task_context_block}"
    )
    log_lines = [
        "naive prompt runner started",
        f"task_id={task_id}",
        f"prompt_chars={len(prompt)}",
    ]

    try:
        llm_client = LLMClient()
        llm_response = llm_client.complete(
            messages=[{"role": "user", "content": prompt}],
            metadata={
                "role": "naive_prompt_baseline",
                "run_id": run_id,
                "task_id": task_id,
                "attempt_index": 0,
            },
        )
        output_text = llm_response.text
        ended_at = _utc_now()
        duration_ms = (ended_at - started_at).total_seconds() * 1000
        log_lines.extend(
            [
                f"llm_latency_ms={llm_response.latency_ms:.3f}",
                f"llm_prompt_tokens={llm_response.usage.prompt_tokens}",
                f"llm_completion_tokens={llm_response.usage.completion_tokens}",
            ]
        )

        _write_text(prompt_path, f"{prompt}\n")
        _write_text(response_path, f"{output_text}\n")
        _write_json(llm_call_path, llm_response.call_record)
        # AI-ANCHOR: baseline-naive-semantic-unavailable: naive baseline produces
        # only raw response text (no comparable persisted generator workspace), so
        # semantic alignment is marked unavailable for fair cross-condition scoring.
        semantic_eval = {
            "task_id": task_id,
            "anchor_source": "normalized_cv_spec",
            "status": "unavailable",
            "aligned": None,
            "reason": (
                "comparable persisted generator artifacts are unavailable for "
                "naive_prompt baseline semantic evaluation"
            ),
            "expected_terms": [],
            "domain_terms": [],
            "matched_terms": [],
            "matched_domain_terms": [],
            "matched_count": 0,
            "expected_count": 0,
            "min_required_matches": 0,
            "score": None,
            "condition_label": mode,
            "text_source_kind": "llm_response_only",
            "text_source_artifact_paths": [response_rel],
            "generated_text_char_count": len(output_text),
            "method_note": (
                "Semantic alignment unavailable: baseline has no persisted code/workspace "
                "artifact source comparable to other conditions."
            ),
        }
        _write_json(run_dir / semantic_eval_rel, semantic_eval)
        _write_text(
            notes_path,
            "\n".join(
                [
                    "# Naive Prompt Baseline",
                    "",
                    f"- run_id: {run_id}",
                    f"- task_id: {task_id}",
                    f"- mode: {mode}",
                    f"- repeat_index: {repeat_index}",
                    f"- repeat_count: {repeat_count}",
                    f"- repeat_seed: {repeat_seed}",
                    f"- repeat_group_id: {repeat_group_id}",
                    "",
                    "## Prompt",
                    prompt,
                    "",
                    "## Output",
                    output_text.strip() if output_text.strip() else "(empty response)",
                ]
            )
            + "\n",
        )
        _write_text(logs_path, "\n".join(log_lines) + "\n")
        _write_json(
            trace_path,
            {
                "mode": mode,
                "role": role.value,
                "run_id": run_id,
                "task_id": task_id,
                "status": "success",
                "started_at": started_at.isoformat(),
                "ended_at": ended_at.isoformat(),
                "duration_ms": duration_ms,
                "prompt_chars": len(prompt),
                "output_chars": len(output_text),
                "llm_latency_ms": llm_response.latency_ms,
                "llm_usage": llm_response.usage.to_dict(),
                "events": ["render_unstructured_prompt", "single_pass_llm_complete"],
            },
        )
        _write_json(
            run_json_path,
            {
                "run_id": run_id,
                "task_id": task_id,
                "mode": mode,
                "status": "completed",
                "repeat_index": int(repeat_index),
                "repeat_count": int(repeat_count),
                "repeat_seed": repeat_seed,
                "repeat_group_id": repeat_group_id,
                "artifacts": [
                    notes_rel,
                    trace_rel,
                    logs_rel,
                    prompt_rel,
                    response_rel,
                    llm_call_rel,
                    semantic_eval_rel,
                ],
            },
        )

        artifacts = [
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=notes_rel,
                kind=ArtifactKind.FILE,
                description="naive baseline notes",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=trace_rel,
                kind=ArtifactKind.JSON,
                description="naive baseline trace",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=logs_rel,
                kind=ArtifactKind.LOG,
                description="naive baseline logs",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=prompt_rel,
                kind=ArtifactKind.FILE,
                description="naive baseline prompt",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=response_rel,
                kind=ArtifactKind.FILE,
                description="naive baseline raw llm response",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=llm_call_rel,
                kind=ArtifactKind.JSON,
                description="naive baseline llm call transcript",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=semantic_eval_rel,
                kind=ArtifactKind.JSON,
                description="naive baseline semantic alignment evaluation",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=run_json_rel,
                kind=ArtifactKind.JSON,
                description="naive baseline run summary",
            ),
        ]
        for artifact in artifacts:
            store.add_artifact(run_id, artifact)

        step = RoleStep(
            run_id=run_id,
            role=role,
            attempt_index=0,
            status=RoleStepStatus.SUCCESS,
            started_at=started_at,
            ended_at=ended_at,
            duration_ms=duration_ms,
            summary="naive single-pass llm baseline completed",
            log="\n".join(log_lines),
            artifacts=artifacts,
            input_summary={
                "mode": mode,
                "prompt_chars": len(prompt),
                "estimated_tokens_prompt": llm_response.usage.prompt_tokens,
                "estimated_tokens_output": llm_response.usage.completion_tokens,
                "llm_call_count": 1,
                "llm_latency_ms": llm_response.latency_ms,
                "llm_total_tokens": llm_response.usage.total_tokens,
                "llm_tokens_estimated": llm_response.usage.estimated,
            },
        )
        store.append_step(run_id, step)
        store.update_status(run_id, RunStatus.COMPLETED)
        _persist_run_outcome(
            store=store,
            artifact_cls=Artifact,
            artifact_kind=ArtifactKind,
            run_id=run_id,
            run_dir=run_dir,
            role=role,
            payload={
                "artifact_complete": False,
                "required_generator_artifacts_present": False,
                "required_tester_artifacts_present": False,
                "generator_static_checks_ran": False,
                "generator_importable": False,
                "tests_generated": False,
                "tests_executed": False,
                "tests_passed": False,
                "pipeline_runnable": False,
                "spec_constraints_heuristically_satisfied": False,
                "dominant_failure_code": None,
                "dominant_stage": None,
                "dominant_diagnostic_code": None,
                "dominant_diagnostic_stage": None,
                "task_semantically_aligned": semantic_eval.get("aligned"),
                "semantic_alignment_available": semantic_eval.get("aligned")
                is not None,
                "semantic_alignment_status": str(
                    semantic_eval.get("status", "unavailable")
                ),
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
            run_status=RunStatus.COMPLETED.value,
            findings=list(persisted.validation_findings),
            run_dir=run_dir,
            role=role,
            build_failure_summary=build_failure_summary,
            render_failure_summary_markdown=render_failure_summary_markdown,
        )
        return run_id
    except Exception as exc:  # noqa: BLE001
        failure_at = _utc_now()
        llm_failure = isinstance(exc, LLMClientError)
        failure_call_record = (
            dict(exc.call_record)
            if llm_failure and isinstance(exc.call_record, Mapping)
            else {}
        )
        failure_retry_payload = (
            failure_call_record.get("retry", {})
            if isinstance(failure_call_record.get("retry"), Mapping)
            else {}
        )
        failure_artifact_paths = [notes_rel, trace_rel, logs_rel]
        if failure_call_record:
            _write_json(llm_call_path, failure_call_record)
            failure_artifact_paths.append(llm_call_rel)
        log_lines.append(f"error={exc}")
        _write_text(
            notes_path,
            "\n".join(
                [
                    "# Naive Prompt Baseline",
                    "",
                    f"- run_id: {run_id}",
                    f"- task_id: {task_id}",
                    f"- mode: {mode}",
                    f"- repeat_index: {repeat_index}",
                    f"- repeat_count: {repeat_count}",
                    f"- repeat_seed: {repeat_seed}",
                    f"- repeat_group_id: {repeat_group_id}",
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
                "role": role.value,
                "run_id": run_id,
                "task_id": task_id,
                "status": "failed",
                "started_at": started_at.isoformat(),
                "ended_at": failure_at.isoformat(),
                "error": str(exc),
                "llm_retry": failure_retry_payload,
            },
        )
        _write_json(
            run_json_path,
            {
                "run_id": run_id,
                "task_id": task_id,
                "mode": mode,
                "status": "failed",
                "repeat_index": int(repeat_index),
                "repeat_count": int(repeat_count),
                "repeat_seed": repeat_seed,
                "repeat_group_id": repeat_group_id,
                "artifacts": failure_artifact_paths,
                "error": str(exc),
            },
        )
        # AI-ANCHOR: baseline-runners: persist failure bundle artifacts so baseline regressions remain inspectable.
        failure_artifacts = [
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=trace_rel,
                kind=ArtifactKind.JSON,
                description="naive baseline failure trace",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=notes_rel,
                kind=ArtifactKind.FILE,
                description="naive baseline failure notes",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=logs_rel,
                kind=ArtifactKind.LOG,
                description="naive baseline failure logs",
            ),
            _artifact(
                artifact_cls=Artifact,
                run_id=run_id,
                role=role,
                relative_path=run_json_rel,
                kind=ArtifactKind.JSON,
                description="naive baseline failure run summary",
            ),
        ]
        if failure_call_record:
            failure_artifacts.append(
                _artifact(
                    artifact_cls=Artifact,
                    run_id=run_id,
                    role=role,
                    relative_path=llm_call_rel,
                    kind=ArtifactKind.JSON,
                    description="naive baseline failed llm call transcript",
                )
            )
        for artifact in failure_artifacts:
            store.add_artifact(run_id, artifact)
        failure_finding = normalize_finding(
            {
                "severity": "error",
                "code": "LLM_CALL_FAILED",
                "message": str(exc),
                "evidence_refs": [*failure_artifact_paths, trace_rel],
                "source": "naive_prompt_runner",
            },
            run_id=run_id,
            default_stage=mode,
            default_role=role.value,
            default_source="naive_prompt_runner",
        )
        store.add_finding(run_id, failure_finding)
        store.append_step(
            run_id,
            RoleStep(
                run_id=run_id,
                role=role,
                attempt_index=0,
                status=RoleStepStatus.FAILED,
                started_at=started_at,
                ended_at=failure_at,
                duration_ms=(failure_at - started_at).total_seconds() * 1000,
                summary="naive single-pass baseline failed",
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
                "artifact_complete": False,
                "required_generator_artifacts_present": False,
                "required_tester_artifacts_present": False,
                "generator_static_checks_ran": False,
                "generator_importable": False,
                "tests_generated": False,
                "tests_executed": False,
                "tests_passed": False,
                "pipeline_runnable": False,
                "spec_constraints_heuristically_satisfied": False,
                "dominant_failure_code": "LLM_CALL_FAILED",
                "dominant_stage": mode,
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
    parser = argparse.ArgumentParser(description="Run naive prompt baseline.")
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
        run_id = run_naive_prompt_baseline(
            task_id=str(task_id),
            db_path=db_path,
            artifact_root=artifact_root,
            repeat_index=repeat_index,
            repeat_count=repeat_count,
            repeat_seed=repeat_seed,
            repeat_group_id=(
                None
                if args.repeat_group_id is None
                else str(args.repeat_group_id).strip() or None
            ),
        )
        run_ids.append(run_id)
        print(f"naive baseline run_id={run_id}")
    if len(task_ids) > 1 and len(run_ids) > 1:
        group_id = (
            f"command-naive-prompt-{_utc_now_compact()}-{uuid4().hex[:6].lower()}"
        )
        store = RunStore(db_path=db_path, artifact_root=artifact_root)
        # AI-ANCHOR: baseline-runners-run-grouping: keep multi-task command bundles
        # together under runs/<command-*> so command outputs are easier to audit.
        group_dir = store.group_runs(
            run_ids,
            group_id=group_id,
            metadata={
                "command_name": "naive_prompt_runner",
                "task_count": len(task_ids),
                "run_count": len(run_ids),
            },
        )
        if group_dir is not None:
            print(
                "naive baseline run_group="
                f"{group_dir.relative_to(artifact_root).as_posix()}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
