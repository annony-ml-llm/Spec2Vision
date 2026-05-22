"""Generate paper table row snippets from a Phase 2 report JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from tooling.scripts.spec2vision._phase2_condition_metadata import (
        ordered_conditions,
    )
except ModuleNotFoundError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from tooling.scripts.spec2vision._phase2_condition_metadata import (  # type: ignore
        ordered_conditions,
    )


def _as_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _as_count(rate_payload: dict[str, Any]) -> str:
    known = rate_payload.get("known")
    true_count = rate_payload.get("true")
    if not isinstance(known, int) or not isinstance(true_count, int) or known <= 0:
        return "--"
    return f"{true_count}/{known}"


def _as_count_pct(rate_payload: dict[str, Any]) -> str:
    known = rate_payload.get("known")
    true_count = rate_payload.get("true")
    rate_pct = rate_payload.get("rate_pct")
    if not isinstance(known, int) or not isinstance(true_count, int) or known <= 0:
        return "--"
    if isinstance(rate_pct, (int, float)):
        return f"{true_count}/{known} ({float(rate_pct):.1f}\\%)"
    return f"{true_count}/{known}"


def _format_condition(mode: str) -> str:
    return mode.replace("_", "\\_")


def _sorted_code_items(counter_payload: dict[str, Any]) -> list[tuple[str, int]]:
    items: list[tuple[str, int]] = []
    for key, value in counter_payload.items():
        if not isinstance(key, str):
            continue
        if isinstance(value, bool):
            continue
        if not isinstance(value, int):
            continue
        if value <= 0:
            continue
        items.append((key, value))
    items.sort(key=lambda item: (-item[1], item[0]))
    return items


def _format_code_counter(counter_payload: dict[str, Any]) -> str:
    items = _sorted_code_items(counter_payload)
    if not items:
        return "none"
    formatted: list[str] = []
    for key, value in items:
        escaped_key = key.replace("_", "\\_")
        formatted.append(f"\\texttt{{{escaped_key}}}:{value}")
    return ", ".join(formatted)


def _outcome_rows(report_payload: dict[str, Any]) -> list[str]:
    conditions = _as_mapping(report_payload.get("conditions"))
    rows: list[str] = []
    for mode in ordered_conditions(conditions):
        condition_payload = _as_mapping(conditions.get(mode))
        if not condition_payload:
            continue
        transport = _as_count(
            _as_mapping(condition_payload.get("transport_completed_rate"))
        )
        artifact = _as_count(
            _as_mapping(condition_payload.get("artifact_complete_rate"))
        )
        core = _as_count(_as_mapping(condition_payload.get("core_runnable_rate")))
        generated = _as_count(
            _as_mapping(condition_payload.get("generated_tests_passed_rate"))
        )
        full = _as_count(_as_mapping(condition_payload.get("full_test_success_rate")))
        advisory = _as_count(
            _as_mapping(condition_payload.get("advisory_warning_rate"))
        )
        rows.append(
            f"\\texttt{{{_format_condition(mode)}}} & {transport} & {artifact} & {core} & {generated} & {full} & {advisory} \\\\"
        )
    return rows


def _ablation_rows(report_payload: dict[str, Any]) -> list[str]:
    ablation_summary = _as_mapping(report_payload.get("ablation_summary"))
    comparators = _as_list(ablation_summary.get("comparators"))
    if not comparators:
        return []
    rows: list[str] = []
    for item in comparators:
        comparator = _as_mapping(item)
        comparator_label = (
            str(comparator.get("condition_label", "")).strip() or "unknown_condition"
        )
        for comparison in _as_list(comparator.get("comparison_rows")):
            row = _as_mapping(comparison)
            rows.append(
                "\\texttt{"
                + _format_condition(comparator_label)
                + "}: "
                + str(row.get("metric", "unknown"))
                + " & "
                + str(row.get("base_value", "n/a"))
                + " & "
                + str(row.get("variant_value", "n/a"))
                + " \\\\"
            )
    return rows


def _signal_rows(report_payload: dict[str, Any]) -> list[str]:
    conditions = _as_mapping(report_payload.get("conditions"))
    rows: list[str] = []
    for mode in ordered_conditions(conditions):
        condition_payload = _as_mapping(conditions.get(mode))
        if not condition_payload:
            continue
        run_count = condition_payload.get("run_count", 0)
        if not isinstance(run_count, int) or run_count < 0:
            run_count = 0
        full_success = _as_mapping(condition_payload.get("full_test_success_rate"))
        blocker_false = full_success.get("false", 0)
        if not isinstance(blocker_false, int):
            blocker_false = 0
        blocker_runs = f"{blocker_false}/{run_count}" if run_count > 0 else "--"
        blocker_codes = _format_code_counter(
            _as_mapping(condition_payload.get("dominant_failure_codes"))
        )
        advisory_rate = _as_mapping(condition_payload.get("advisory_warning_rate"))
        advisory_runs = _as_count(advisory_rate)
        advisory_codes = _format_code_counter(
            _as_mapping(condition_payload.get("dominant_diagnostic_codes"))
        )
        success_markers = condition_payload.get("success_review_markers", 0)
        if not isinstance(success_markers, int):
            success_markers = 0
        rows.append(
            f"\\texttt{{{_format_condition(mode)}}} & {blocker_runs}; {blocker_codes} & {advisory_runs} & {advisory_codes}; \\texttt{{CRITIC\\_SUCCESS\\_REVIEW}} markers: {success_markers} \\\\"
        )
    return rows


def _alignment_rows(report_payload: dict[str, Any]) -> list[str]:
    conditions = _as_mapping(report_payload.get("conditions"))
    rows: list[str] = []
    for mode in ordered_conditions(conditions):
        condition_payload = _as_mapping(conditions.get(mode))
        if not condition_payload:
            continue
        status_payload = _as_mapping(
            condition_payload.get("semantic_alignment_statuses")
        )
        aligned = status_payload.get("aligned")
        misaligned = status_payload.get("misaligned")
        aligned_text = str(aligned) if isinstance(aligned, int) else "--"
        misaligned_text = str(misaligned) if isinstance(misaligned, int) else "--"
        rows.append(
            f"\\texttt{{{_format_condition(mode)}}} & {aligned_text} & {misaligned_text} \\\\"
        )
    return rows


def _budget_rows(report_payload: dict[str, Any]) -> list[str]:
    budget_items = _as_mapping(report_payload.get("budget_summary")).get("by_condition")
    by_condition = {}
    if isinstance(budget_items, list):
        for item in budget_items:
            mapping = _as_mapping(item)
            mode = mapping.get("mode")
            if isinstance(mode, str) and mode.strip():
                by_condition[mode] = mapping
    rows: list[str] = []
    for mode in ordered_conditions(by_condition):
        payload = _as_mapping(by_condition.get(mode))
        if not payload:
            continue
        duration_ms = payload.get("total_duration_ms")
        llm_calls = payload.get("total_llm_call_count")
        total_tokens = payload.get("total_tokens")
        tokens_per_completed = payload.get("tokens_per_completed_run")
        if not isinstance(duration_ms, (int, float)):
            continue
        if not isinstance(llm_calls, int):
            llm_calls = 0
        if not isinstance(total_tokens, int):
            total_tokens = 0
        tokens_per_completed_text = (
            f"{float(tokens_per_completed):,.2f}"
            if isinstance(tokens_per_completed, (int, float))
            else "--"
        )
        rows.append(
            f"\\texttt{{{_format_condition(mode)}}} & {int(round(float(duration_ms))):,} & {llm_calls:,} & {total_tokens:,} & {tokens_per_completed_text} \\\\"
        )
    return rows


def generate_tables(
    *,
    report_json_path: Path,
    output_dir: Path,
) -> dict[str, str]:
    payload = _as_mapping(json.loads(report_json_path.read_text(encoding="utf-8")))
    output_dir.mkdir(parents=True, exist_ok=True)

    outcomes_rows_path = output_dir / "outcomes_rows.tex"
    ablation_rows_path = output_dir / "ablation_rows.tex"
    signals_rows_path = output_dir / "signals_rows.tex"
    alignment_rows_path = output_dir / "alignment_rows.tex"
    budget_rows_path = output_dir / "budget_rows.tex"

    outcomes_rows = _outcome_rows(payload)
    ablation_rows = _ablation_rows(payload)
    signals_rows = _signal_rows(payload)
    alignment_rows = _alignment_rows(payload)
    budget_rows = _budget_rows(payload)

    outcomes_rows_path.write_text(
        "\n".join(outcomes_rows) + ("\n" if outcomes_rows else ""),
        encoding="utf-8",
        newline="\n",
    )
    ablation_rows_path.write_text(
        "\n".join(ablation_rows) + ("\n" if ablation_rows else ""),
        encoding="utf-8",
        newline="\n",
    )
    signals_rows_path.write_text(
        "\n".join(signals_rows) + ("\n" if signals_rows else ""),
        encoding="utf-8",
        newline="\n",
    )
    alignment_rows_path.write_text(
        "\n".join(alignment_rows) + ("\n" if alignment_rows else ""),
        encoding="utf-8",
        newline="\n",
    )
    budget_rows_path.write_text(
        "\n".join(budget_rows) + ("\n" if budget_rows else ""),
        encoding="utf-8",
        newline="\n",
    )
    return {
        "outcomes_rows_tex": outcomes_rows_path.as_posix(),
        "ablation_rows_tex": ablation_rows_path.as_posix(),
        "signals_rows_tex": signals_rows_path.as_posix(),
        "alignment_rows_tex": alignment_rows_path.as_posix(),
        "budget_rows_tex": budget_rows_path.as_posix(),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate paper table rows from Phase 2 report JSON."
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=Path(
            "research/cv-bench/experiments/phase2_paper_experiment_report.json"
        ),
        help="Path to phase2_paper_experiment_report.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/spec2vision/phase2_paper/generated"),
        help="Output directory for .tex row snippets.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    # AI-ANCHOR: phase2-paper-table-sync: generate deterministic LaTeX row
    # snippets directly from report JSON so paper numeric tables cannot drift
    # from the analyzed artifact snapshot.
    outputs = generate_tables(
        report_json_path=args.report_json, output_dir=args.output_dir
    )
    print(json.dumps(outputs, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
