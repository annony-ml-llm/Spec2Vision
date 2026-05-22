from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


def _collect_evidence_refs(artifact_root: Path, run_id: str) -> list[str]:
    run_dir = artifact_root / "runs" / run_id
    if not run_dir.exists():
        return []

    refs: set[str] = set()

    # AI-ANCHOR: failure-capture: deterministic evidence selection for reproducible annotations.
    direct_candidates = (
        run_dir / "manifest.json",
        run_dir / "run.json",
        run_dir / "logs.txt",
    )
    for candidate in direct_candidates:
        if candidate.exists() and candidate.is_file():
            refs.add(candidate.relative_to(artifact_root).as_posix())

    recursive_patterns = (
        "**/*trace.json",
        "**/*run_notes.md",
        "**/*run.json",
        "**/*logs.txt",
        "**/*test_report.json",
        "**/*.log",
    )
    for pattern in recursive_patterns:
        for path in run_dir.glob(pattern):
            if path.is_file():
                refs.add(path.relative_to(artifact_root).as_posix())

    return sorted(refs)


def _load_auto_failure_summary(artifact_root: Path, run_id: str) -> dict[str, Any]:
    run_dir = artifact_root / "runs" / run_id
    summary_path = run_dir / "failure_summary.json"
    if not summary_path.exists():
        return {}
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if isinstance(payload, dict):
        return payload
    return {}


def build_failure_annotation(
    *,
    run_id: str,
    category: str,
    notes: str,
    artifact_root: Path,
    final_label: str | None = None,
    dominant_stage: str | None = None,
    dominant_finding_codes: list[str] | None = None,
    extra_evidence_refs: list[str] | None = None,
) -> dict[str, Any]:
    auto_summary = _load_auto_failure_summary(artifact_root, run_id)
    auto_codes = auto_summary.get("dominant_finding_codes")
    auto_dominant_codes = (
        [str(item).strip() for item in auto_codes if str(item).strip()]
        if isinstance(auto_codes, list)
        else []
    )
    auto_dominant_stage = str(auto_summary.get("dominant_stage", "")).strip() or None
    manual_dominant_codes = [
        str(item).strip()
        for item in (dominant_finding_codes or [])
        if str(item).strip()
    ]
    evidence_refs = _collect_evidence_refs(artifact_root, run_id)
    if extra_evidence_refs:
        evidence_refs = sorted(
            {
                *evidence_refs,
                *[
                    str(item).strip()
                    for item in extra_evidence_refs
                    if str(item).strip()
                ],
            }
        )
    # AI-ANCHOR: failure-capture-schema: keep manual annotation payloads aligned
    # with auto failure summary fields so benchmark reviews can track overrides.
    return {
        "version": "failure-annotation/v0.3",
        "captured_at": _utc_now_iso(),
        "run_id": run_id,
        "category": category,
        "final_label": final_label,
        "dominant_stage": dominant_stage or auto_dominant_stage,
        "dominant_finding_codes": (
            manual_dominant_codes if manual_dominant_codes else auto_dominant_codes
        ),
        "notes": notes,
        "evidence_refs": evidence_refs,
        "auto_summary": {
            "auto_primary_category": (
                str(auto_summary.get("auto_primary_category", "")).strip() or None
            ),
            "dominant_stage": auto_dominant_stage,
            "dominant_finding_codes": auto_dominant_codes,
        },
    }


def append_failure_annotation(
    *,
    output_path: Path,
    run_id: str,
    category: str,
    notes: str,
    artifact_root: Path,
    final_label: str | None = None,
    dominant_stage: str | None = None,
    dominant_finding_codes: list[str] | None = None,
    extra_evidence_refs: list[str] | None = None,
) -> dict[str, Any]:
    record = build_failure_annotation(
        run_id=run_id,
        category=category,
        notes=notes,
        artifact_root=artifact_root,
        final_label=final_label,
        dominant_stage=dominant_stage,
        dominant_finding_codes=dominant_finding_codes,
        extra_evidence_refs=extra_evidence_refs,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture one failure annotation into JSONL."
    )
    parser.add_argument("--run-id", required=True, help="Run identifier.")
    parser.add_argument("--category", required=True, help="Failure taxonomy category.")
    parser.add_argument("--notes", required=True, help="Human annotation notes.")
    parser.add_argument(
        "--final-label",
        default=None,
        help="Optional final category override used for paper tables.",
    )
    parser.add_argument(
        "--dominant-stage",
        default=None,
        help="Optional manual dominant stage override.",
    )
    parser.add_argument(
        "--dominant-finding-code",
        action="append",
        default=[],
        help="Optional dominant finding code; repeat flag for multiple values.",
    )
    parser.add_argument(
        "--evidence-ref",
        action="append",
        default=[],
        help="Optional additional evidence ref(s) relative to artifact root.",
    )
    parser.add_argument(
        "--artifact-root",
        default="artifacts/spec2vision",
        help="Artifact root folder containing runs/<run_id>/...",
    )
    parser.add_argument(
        "--output",
        default="research/annotations/run_failures.jsonl",
        help="JSONL file to append failure annotations to.",
    )
    args = parser.parse_args()

    record = append_failure_annotation(
        output_path=Path(args.output),
        run_id=args.run_id,
        category=args.category,
        notes=args.notes,
        artifact_root=Path(args.artifact_root),
        final_label=None
        if args.final_label is None
        else str(args.final_label).strip() or None,
        dominant_stage=(
            None
            if args.dominant_stage is None
            else str(args.dominant_stage).strip() or None
        ),
        dominant_finding_codes=[str(item) for item in args.dominant_finding_code],
        extra_evidence_refs=[str(item) for item in args.evidence_ref],
    )
    print(json.dumps(record, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
