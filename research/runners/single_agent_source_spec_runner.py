"""Source-spec executable single-agent baseline runner.

CLI example:
  uv run python research/runners/single_agent_source_spec_runner.py --task-id paper-001 --max-steps 3 --max-repairs 2
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

try:
    from research.runners.coding_agent_runner import (
        RunStore,
        _EVALUATION_PROFILE_STANDARD,
        _SUPPORTED_EVALUATION_PROFILES,
        _resolve_selected_task_ids,
        _utc_now_compact,
        run_single_agent_source_spec_baseline,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from research.runners.coding_agent_runner import (  # type: ignore
        RunStore,
        _EVALUATION_PROFILE_STANDARD,
        _SUPPORTED_EVALUATION_PROFILES,
        _resolve_selected_task_ids,
        _utc_now_compact,
        run_single_agent_source_spec_baseline,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run source-spec single-agent baseline loop."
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
        help=(
            "Evaluation profile for deterministic harness checks "
            f"({', '.join(sorted(_SUPPORTED_EVALUATION_PROFILES))})."
        ),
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
        run_id = run_single_agent_source_spec_baseline(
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
            evaluation_profile=str(args.evaluation_profile),
        )
        run_ids.append(run_id)
        print(f"source-spec single-agent baseline run_id={run_id}")
    if len(task_ids) > 1 and len(run_ids) > 1:
        group_id = (
            "command-single-agent-source-spec-"
            f"{_utc_now_compact()}-{uuid4().hex[:6].lower()}"
        )
        store = RunStore(db_path=db_path, artifact_root=artifact_root)
        # AI-ANCHOR: phase2-source-spec-coding-grouping: preserve the same
        # grouped command-bundle semantics as the other executable single-agent
        # baselines while keeping this runner isolated from full-context history.
        group_dir = store.group_runs(
            run_ids,
            group_id=group_id,
            metadata={
                "command_name": "single_agent_source_spec_runner",
                "task_count": len(task_ids),
                "run_count": len(run_ids),
            },
        )
        if group_dir is not None:
            print(
                "source-spec single-agent baseline run_group="
                f"{group_dir.relative_to(artifact_root).as_posix()}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
