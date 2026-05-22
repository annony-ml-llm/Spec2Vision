from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


def _read_payload(path: Path) -> dict[str, Any] | None:
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix.lower() in {".yaml", ".yml"}:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize failure taxonomy labels.")
    parser.add_argument(
        "--input-dir",
        default="research/cv-bench/failure-dataset",
        help="Folder containing failure annotation files.",
    )
    parser.add_argument(
        "--output",
        default="research/cv-bench/failure-dataset/summary.md",
        help="Markdown summary output path.",
    )
    args = parser.parse_args()

    root = Path(args.input_dir)
    files = sorted(
        path
        for path in root.glob("**/*")
        if path.is_file() and path.suffix.lower() in {".json", ".yaml", ".yml"}
    )
    if not files:
        summary = "# Failure Summary\n\nNo failure annotations found.\n"
        Path(args.output).write_text(summary, encoding="utf-8")
        print(f"Wrote empty summary to {args.output}")
        return 0

    counter: Counter[str] = Counter()
    for path in files:
        payload = _read_payload(path)
        if not isinstance(payload, dict):
            continue
        root_cause = str(payload.get("root_cause", "unknown"))
        counter[root_cause] += 1

    lines = ["# Failure Summary", "", "| Root Cause | Count |", "|---|---|"]
    for root_cause, count in counter.most_common():
        lines.append(f"| {root_cause} | {count} |")
    lines.append("")
    Path(args.output).write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote failure summary to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
