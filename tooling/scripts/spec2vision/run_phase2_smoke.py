import argparse
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

from spec2vision_core.contracts import RunContract


@dataclass(frozen=True, slots=True)
class PaperTask:
    task_id: str
    slug: str
    spec_path: Path


@dataclass(frozen=True, slots=True)
class SmokeTaskSummary:
    task_id: str
    slug: str
    run_id: str
    status: str
    artifact_count: int
    checks_passed: bool
    errors: tuple[str, ...]


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


def _utc_now_compact() -> str:
    return datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _default_service_factory(db_path: Path, artifact_root: Path) -> Any:
    from spec2vision_api.services.orchestration_service import OrchestrationService

    return OrchestrationService(db_path=db_path, artifact_root=artifact_root)


def _collect_catalog_tasks(tasks_root: Path) -> list[PaperTask]:
    catalog_path = tasks_root / "catalog.yaml"
    if not catalog_path.exists():
        return []
    payload = yaml.safe_load(catalog_path.read_text(encoding="utf-8")) or {}
    raw_tasks = payload.get("tasks", [])
    if not isinstance(raw_tasks, list):
        return []

    results: list[PaperTask] = []
    for item in raw_tasks:
        if not isinstance(item, Mapping):
            continue
        task_id = str(item.get("id", "")).strip()
        slug = str(item.get("slug", "")).strip()
        spec_hint = str(item.get("spec_path", "")).strip()
        if not task_id or not slug:
            continue
        spec_path = Path(spec_hint) if spec_hint else (tasks_root / slug / "spec.yaml")
        if not spec_path.is_absolute():
            spec_path = (Path.cwd() / spec_path).resolve()
        if not spec_path.exists():
            fallback = (tasks_root / slug / "spec.yaml").resolve()
            spec_path = fallback
        if spec_path.exists():
            results.append(PaperTask(task_id=task_id, slug=slug, spec_path=spec_path))
    return sorted(results, key=lambda item: (item.task_id, item.slug))


def _collect_directory_tasks(tasks_root: Path) -> list[PaperTask]:
    results: list[PaperTask] = []
    for task_dir in sorted(path for path in tasks_root.iterdir() if path.is_dir()):
        if not task_dir.name.startswith("paper-"):
            continue
        spec_path = task_dir / "spec.yaml"
        if not spec_path.exists():
            continue
        task_id = task_dir.name.split("-", maxsplit=3)[0:2]
        normalized_id = "-".join(task_id) if len(task_id) == 2 else task_dir.name
        results.append(
            PaperTask(
                task_id=normalized_id,
                slug=task_dir.name,
                spec_path=spec_path.resolve(),
            )
        )
    return sorted(results, key=lambda item: (item.task_id, item.slug))


def _collect_paper_tasks(
    tasks_root: Path,
    *,
    task_filter: str | None,
    task_limit: int,
) -> list[PaperTask]:
    if not tasks_root.exists():
        raise FileNotFoundError(f"tasks root does not exist: {tasks_root}")
    if not tasks_root.is_dir():
        raise NotADirectoryError(f"tasks root must be a directory: {tasks_root}")

    tasks = _collect_catalog_tasks(tasks_root)
    if not tasks:
        tasks = _collect_directory_tasks(tasks_root)

    if task_filter:
        normalized = task_filter.strip().lower()
        tasks = [
            task
            for task in tasks
            if normalized in task.task_id.lower() or normalized in task.slug.lower()
        ]

    if not tasks:
        return []
    return tasks[:task_limit]


def _manifest_artifact_map(
    manifest_payload: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    artifacts = manifest_payload.get("artifacts", [])
    if not isinstance(artifacts, list):
        return {}

    manifest_map: dict[str, dict[str, Any]] = {}
    for item in artifacts:
        if not isinstance(item, Mapping):
            continue
        relative_path = str(item.get("relative_path", "")).strip()
        if not relative_path:
            continue
        manifest_map[relative_path] = dict(item)
    return manifest_map


def _validate_manifest_checksums(
    *,
    run_dir: Path,
    manifest_map: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    errors: list[str] = []
    # AI-ANCHOR: phase2-smoke: checksum replay binds each manifest entry
    # to exact on-disk bytes.
    for relative_path in sorted(manifest_map):
        artifact_path = run_dir / relative_path
        if not artifact_path.exists():
            errors.append(
                f"missing artifact file declared in manifest: {relative_path}"
            )
            continue
        entry = manifest_map[relative_path]
        recorded_checksum = entry.get("checksum")
        if not isinstance(recorded_checksum, str) or len(recorded_checksum) != 64:
            errors.append(f"invalid checksum in manifest for {relative_path}")
            continue
        actual_checksum = _sha256_file(artifact_path)
        if actual_checksum != recorded_checksum:
            errors.append(f"checksum mismatch for {relative_path}")
        recorded_size = entry.get("size_bytes")
        if not isinstance(recorded_size, int):
            errors.append(f"invalid size_bytes in manifest for {relative_path}")
        elif recorded_size != artifact_path.stat().st_size:
            errors.append(f"size mismatch for {relative_path}")
    return errors


def _run_checks_for_task(
    *,
    task: PaperTask,
    run: RunContract,
    replayed: RunContract | None,
    artifact_root: Path,
    require_reports: bool,
) -> SmokeTaskSummary:
    errors: list[str] = []
    run_dir = artifact_root / "runs" / run.run_id
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        errors.append("missing run manifest.json")
        return SmokeTaskSummary(
            task_id=task.task_id,
            slug=task.slug,
            run_id=run.run_id,
            status=run.status.value,
            artifact_count=len(run.artifacts),
            checks_passed=False,
            errors=tuple(errors),
        )

    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_map = _manifest_artifact_map(manifest_payload)
    if not manifest_map:
        errors.append("manifest has no artifacts")

    if replayed is None:
        errors.append("run replay failed: get_run returned None")
    else:
        if replayed.run_id != run.run_id:
            errors.append("run replay mismatch on run_id")
        if len(replayed.artifacts) != len(run.artifacts):
            errors.append("run replay mismatch on artifact count")

    # AI-ANCHOR: phase2-smoke: replay and manifest must include each
    # registered artifact pointer.
    for artifact in replayed.artifacts if replayed is not None else run.artifacts:
        rel = artifact.relative_path
        if rel not in manifest_map:
            errors.append(f"manifest missing artifact entry: {rel}")
            continue
        if not (run_dir / rel).exists():
            errors.append(f"artifact file missing on disk: {rel}")

    required_paths = (
        "context/context_manifest.json",
        "experiment/experiment_manifest.json",
        "failure_summary.json",
        "failure_summary.md",
    )
    for relative_path in required_paths:
        if not (run_dir / relative_path).exists():
            errors.append(f"missing required phase2 artifact: {relative_path}")
        if relative_path not in manifest_map:
            errors.append(f"manifest missing required phase2 artifact: {relative_path}")

    prompt_manifests = sorted(run_dir.glob("prompts/*/prompt_manifest.json"))
    if not prompt_manifests:
        errors.append(
            "missing role prompt manifests under prompts/*/prompt_manifest.json"
        )

    trace_files = sorted(run_dir.glob("roles/*/trace.json"))
    if not trace_files:
        errors.append("missing role trace files under roles/*/trace.json")

    errors.extend(
        _validate_manifest_checksums(
            run_dir=run_dir,
            manifest_map=manifest_map,
        )
    )

    if require_reports:
        if replayed is None or replayed.verification_report is None:
            errors.append("verification report missing during required report check")
        if replayed is None or replayed.evaluation_report is None:
            errors.append("evaluation report missing during required report check")

    return SmokeTaskSummary(
        task_id=task.task_id,
        slug=task.slug,
        run_id=run.run_id,
        status=run.status.value,
        artifact_count=len(run.artifacts),
        checks_passed=not errors,
        errors=tuple(sorted(set(errors))),
    )


def run_phase2_smoke(
    *,
    tasks_root: Path,
    task_limit: int,
    task_filter: str | None,
    dry: bool,
    artifact_root: Path,
    db_path: Path,
    require_reports: bool,
    service_factory: Callable[[Path, Path], Any] | None = None,
) -> dict[str, Any]:
    if task_limit < 1 or task_limit > 2:
        raise ValueError("task_limit must be between 1 and 2")

    selected_tasks = _collect_paper_tasks(
        tasks_root,
        task_filter=task_filter,
        task_limit=task_limit,
    )
    if not selected_tasks:
        raise ValueError("no paper tasks matched selection")

    resolved_factory = service_factory or _default_service_factory
    artifact_root.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    service = resolved_factory(db_path, artifact_root)
    if hasattr(service, "reset"):
        service.reset()

    summaries: list[SmokeTaskSummary] = []
    for task in selected_tasks:
        spec_payload = yaml.safe_load(task.spec_path.read_text(encoding="utf-8"))
        if not isinstance(spec_payload, Mapping):
            raise ValueError(f"spec payload must be mapping: {task.spec_path}")
        run = service.create_run(
            task_id=task.task_id,
            spec=dict(spec_payload),
            spec_text=None,
            source_format="auto",
            dry_run=dry,
        )
        replay_service = resolved_factory(db_path, artifact_root)
        try:
            replayed = replay_service.get_run(run.run_id)
        except KeyError:
            replayed = None
        summaries.append(
            _run_checks_for_task(
                task=task,
                run=run,
                replayed=replayed,
                artifact_root=artifact_root,
                require_reports=require_reports,
            )
        )

    run_group: dict[str, Any] | None = None
    if len(selected_tasks) > 1:
        from spec2vision_api.services.run_store import RunStore

        run_ids = [summary.run_id for summary in summaries if summary.run_id]
        if len(run_ids) > 1:
            group_id = (
                f"command-phase2-smoke-{_utc_now_compact()}-{uuid4().hex[:6].lower()}"
            )
            store = RunStore(db_path=db_path, artifact_root=artifact_root)
            # AI-ANCHOR: phase2-smoke-run-grouping: when one command executes
            # multiple tasks, move those run bundles under one parent folder.
            group_dir = store.group_runs(
                run_ids,
                group_id=group_id,
                metadata={
                    "command_name": "phase2-smoke",
                    "task_count": len(selected_tasks),
                    "run_count": len(run_ids),
                },
            )
            if group_dir is not None:
                run_group = {
                    "group_id": group_id,
                    "relative_path": group_dir.relative_to(artifact_root).as_posix(),
                    "run_ids": run_ids,
                }

    passed = all(item.checks_passed for item in summaries)
    return {
        "checked_at": _utc_now_iso(),
        "mode": "dry" if dry else "full",
        "task_count": len(summaries),
        "passed": passed,
        "run_group": run_group,
        "tasks": [
            {
                "task_id": summary.task_id,
                "slug": summary.slug,
                "run_id": summary.run_id,
                "status": summary.status,
                "artifact_count": summary.artifact_count,
                "checks_passed": summary.checks_passed,
                "errors": list(summary.errors),
            }
            for summary in summaries
        ],
    }


def _print_summary(payload: Mapping[str, Any]) -> None:
    mode = str(payload.get("mode", "unknown"))
    task_count = int(payload.get("task_count", 0))
    passed = bool(payload.get("passed", False))
    print(f"Phase2 smoke ({mode}): tasks={task_count} passed={passed}")
    tasks = payload.get("tasks", [])
    if not isinstance(tasks, list):
        return
    for item in tasks:
        if not isinstance(item, Mapping):
            continue
        task_id = str(item.get("task_id", "unknown"))
        run_id = str(item.get("run_id", "unknown"))
        checks_passed = bool(item.get("checks_passed", False))
        status = str(item.get("status", "unknown"))
        error_count = len(item.get("errors", []))
        print(
            f"- {task_id}: run={run_id} status={status} "
            f"checks_passed={checks_passed} errors={error_count}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 end-to-end smoke validation across paper tasks."
    )
    parser.add_argument(
        "--tasks-root",
        default="specs/tasks/paper",
        help="Paper task root containing catalog.yaml and paper-* task folders.",
    )
    parser.add_argument(
        "--task-limit",
        type=int,
        default=1,
        choices=(1, 2),
        help="Number of paper tasks to run (1-2).",
    )
    parser.add_argument(
        "--task-filter",
        default=None,
        help="Optional substring filter applied to task id/slug.",
    )
    parser.add_argument(
        "--artifact-root",
        default="artifacts/spec2vision",
        help="Artifact root used for smoke runs.",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help=(
            "Optional run-store sqlite path "
            "(defaults to <artifact-root>/run_store_phase2_smoke.sqlite3)."
        ),
    )
    parser.add_argument(
        "--dry",
        action="store_true",
        help="Run in dry mode (sets orchestration dry_run=true).",
    )
    parser.add_argument(
        "--require-reports",
        action="store_true",
        help="Require verification and evaluation reports in replayed run records.",
    )
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Optional path to write summary JSON.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    tasks_root = Path(args.tasks_root)
    artifact_root = Path(args.artifact_root)
    db_path = (
        Path(args.db_path)
        if args.db_path is not None
        else artifact_root / "run_store_phase2_smoke.sqlite3"
    )

    try:
        summary = run_phase2_smoke(
            tasks_root=tasks_root,
            task_limit=int(args.task_limit),
            task_filter=args.task_filter,
            dry=bool(args.dry),
            artifact_root=artifact_root,
            db_path=db_path,
            require_reports=bool(args.require_reports),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Phase2 smoke failed: {exc}")
        return 1

    if args.summary_output:
        output_path = Path(args.summary_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    _print_summary(summary)
    return 0 if bool(summary.get("passed", False)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
