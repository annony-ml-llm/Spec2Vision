from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_capture_module():
    module_path = Path(__file__).resolve().parents[1] / "capture_failure_annotation.py"
    spec = importlib.util.spec_from_file_location(
        "capture_failure_annotation_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_append_failure_annotation_appends_parseable_jsonl(tmp_path: Path) -> None:
    module = _load_capture_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_dir = artifact_root / "runs" / "run-failure-001"
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "failure_summary.json").write_text(
        json.dumps(
            {
                "auto_primary_category": "integration_failure",
                "dominant_stage": "generator",
                "dominant_finding_codes": ["RUNTIME_IMPORT_ERROR"],
            },
            ensure_ascii=True,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / "baselines" / "naive_prompt").mkdir(parents=True, exist_ok=True)
    (run_dir / "baselines" / "naive_prompt" / "trace.json").write_text(
        "{}",
        encoding="utf-8",
    )
    (run_dir / "baselines" / "naive_prompt" / "logs.txt").write_text(
        "example log line\n",
        encoding="utf-8",
    )

    output_path = tmp_path / "run_failures.jsonl"
    module.append_failure_annotation(
        output_path=output_path,
        run_id="run-failure-001",
        category="integration_composition_failure",
        notes="smoke annotation",
        artifact_root=artifact_root,
        final_label="integration_failure",
        dominant_stage="tester",
        dominant_finding_codes=["PYTEST_FAILED"],
        extra_evidence_refs=["runs/run-failure-001/custom/manual_note.md"],
    )

    lines = [
        line.strip()
        for line in output_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 1

    payload = json.loads(lines[0])
    assert payload["run_id"] == "run-failure-001"
    assert payload["category"] == "integration_composition_failure"
    assert payload["final_label"] == "integration_failure"
    assert payload["dominant_stage"] == "tester"
    assert payload["dominant_finding_codes"] == ["PYTEST_FAILED"]
    assert payload["notes"] == "smoke annotation"
    assert "runs/run-failure-001/manifest.json" in payload["evidence_refs"]
    assert "runs/run-failure-001/custom/manual_note.md" in payload["evidence_refs"]
    assert (
        "runs/run-failure-001/baselines/naive_prompt/trace.json"
        in payload["evidence_refs"]
    )
    assert (
        "runs/run-failure-001/baselines/naive_prompt/logs.txt"
        in payload["evidence_refs"]
    )
    auto_summary = payload["auto_summary"]
    assert auto_summary["auto_primary_category"] == "integration_failure"
    assert auto_summary["dominant_stage"] == "generator"
    assert auto_summary["dominant_finding_codes"] == ["RUNTIME_IMPORT_ERROR"]
