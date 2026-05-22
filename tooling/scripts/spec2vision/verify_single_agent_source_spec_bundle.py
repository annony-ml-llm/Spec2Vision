"""Verify expected present/absent artifacts for source-spec single-agent bundles."""

from __future__ import annotations

import argparse
import json
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

EXPECTED_PRESENT_GLOBS: tuple[str, ...] = (
    "baselines/single_agent_source_spec/source_spec.yaml",
    "baselines/single_agent_source_spec/prompt.txt",
    "baselines/single_agent_source_spec/prompt_input_manifest.json",
    "baselines/single_agent_source_spec/evaluator_expectations.json",
    "baselines/single_agent_source_spec/workspace/generator/**",
    "baselines/single_agent_source_spec/workspace/tester/tests/test_pipeline_smoke.py",
    "baselines/single_agent_source_spec/workspace/tester/tests/test_intent_contract.py",
    "run_outcome.json",
    "failure_summary.json",
)

EXPECTED_ABSENT_GLOBS: tuple[str, ...] = (
    "baselines/single_agent_source_spec/context/context.txt",
    "baselines/single_agent_source_spec/context/context_manifest.json",
    "baselines/single_agent_source_spec/context_manifest.json",
    "baselines/single_agent_source_spec/**/history*.json",
    "baselines/single_agent_source_spec/**/failure_pattern*.json",
    "baselines/single_agent_source_spec/**/architect*",
    "baselines/single_agent_source_spec/**/critic*",
    "baselines/single_agent_source_spec/**/verification*",
    "baselines/single_agent_source_spec/**/normalized_spec.json",
    "baselines/single_agent_source_spec/**/spec_requirements.json",
    "baselines/single_agent_source_spec/**/validation_findings.json",
    "baselines/single_agent_source_spec/**/prompt_manifest.json",
)


def _disk_files(run_dir: Path) -> set[str]:
    return {
        path.relative_to(run_dir).as_posix()
        for path in run_dir.rglob("*")
        if path.is_file()
    }


def _matches(paths: set[str], pattern: str) -> list[str]:
    return sorted(path for path in paths if fnmatch(path, pattern))


def verify_single_agent_source_spec_bundle(run_dir: Path) -> dict[str, Any]:
    paths = _disk_files(run_dir)
    present_matches = {
        pattern: _matches(paths, pattern) for pattern in EXPECTED_PRESENT_GLOBS
    }
    absent_matches = {
        pattern: _matches(paths, pattern) for pattern in EXPECTED_ABSENT_GLOBS
    }
    missing_required = [
        pattern for pattern, matches in present_matches.items() if not matches
    ]
    unexpected_forbidden = {
        pattern: matches for pattern, matches in absent_matches.items() if matches
    }
    # AI-ANCHOR: phase2-source-spec-bundle-verifier: keep a lightweight
    # condition-specific artifact audit so reviewers can confirm the source-spec
    # baseline stays on the executable single-agent path without full-context residue.
    return {
        "condition": "single_agent_source_spec",
        "run_dir": run_dir.as_posix(),
        "verified": not missing_required and not unexpected_forbidden,
        "expected_present_globs": present_matches,
        "expected_absent_globs": absent_matches,
        "missing_required": missing_required,
        "unexpected_forbidden": unexpected_forbidden,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify present/absent bundle artifacts for single_agent_source_spec runs."
    )
    parser.add_argument("run_dir", type=Path, help="Run bundle directory to verify.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    payload = verify_single_agent_source_spec_bundle(args.run_dir)
    print(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if payload["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
