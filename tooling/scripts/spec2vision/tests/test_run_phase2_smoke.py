from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from spec2vision_agent_runtime import DeterministicMockLLMClient
from spec2vision_api.services.orchestration_service import OrchestrationService


def _load_smoke_module():
    module_path = Path(__file__).resolve().parents[1] / "run_phase2_smoke.py"
    spec = importlib.util.spec_from_file_location(
        "run_phase2_smoke_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_minimal_paper_spec(spec_path: Path, *, task_id: str = "paper-001") -> None:
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(
        "version: cv-spec/v0.1\n"
        "task:\n"
        f"  id: {task_id}\n"
        "  title: Smoke Task\n"
        "  objective: Validate smoke execution\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: industrial-inspection\n"
        "  constraints:\n"
        "    - fixed camera\n"
        "  assumptions:\n"
        "    - stable lighting\n"
        "data:\n"
        "  modalities:\n"
        "    - image\n"
        "  datasets:\n"
        "    - name: demo\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "    - name: demo\n"
        "      split: val\n"
        "      annotation_type: bbox\n"
        "pipeline:\n"
        "  stages:\n"
        "    - ingest\n"
        "    - preprocess\n"
        "    - detect\n"
        "    - postprocess\n"
        "    - evaluate\n"
        "  model_family: yolo\n"
        "  output_contract:\n"
        "    - detections_json\n"
        "quality:\n"
        "  metrics:\n"
        "    - mAP@0.5\n"
        "  business_metrics:\n"
        "    - missed_defect_rate\n"
        "deliverables:\n"
        "  required_artifacts:\n"
        "    - model_training_script\n",
        encoding="utf-8",
        newline="\n",
    )


def test_phase2_smoke_script_runs_in_dry_mode(tmp_path: Path, monkeypatch) -> None:
    module = _load_smoke_module()
    monkeypatch.setattr(
        module,
        "_default_service_factory",
        lambda db_path, artifact_root: OrchestrationService(
            db_path=db_path,
            artifact_root=artifact_root,
            llm_client=DeterministicMockLLMClient(),
        ),
    )
    tasks_root = tmp_path / "specs" / "tasks" / "paper"
    spec_path = tasks_root / "paper-001-smoke" / "spec.yaml"
    _write_minimal_paper_spec(spec_path)

    artifact_root = tmp_path / "artifacts" / "spec2vision"
    db_path = artifact_root / "run_store_phase2_smoke.sqlite3"
    summary_path = tmp_path / "phase2_smoke_summary.json"

    exit_code = module.main(
        [
            "--tasks-root",
            str(tasks_root),
            "--task-limit",
            "1",
            "--dry",
            "--artifact-root",
            str(artifact_root),
            "--db-path",
            str(db_path),
            "--summary-output",
            str(summary_path),
        ]
    )
    assert exit_code == 0
    assert summary_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["mode"] == "dry"
    assert summary["task_count"] == 1
    assert summary["passed"] is True
    assert len(summary["tasks"]) == 1
    assert summary["tasks"][0]["checks_passed"] is True

    run_id = summary["tasks"][0]["run_id"]
    run_dir = artifact_root / "runs" / run_id
    assert (run_dir / "context/context_manifest.json").exists()
    assert (run_dir / "experiment/experiment_manifest.json").exists()
    assert (run_dir / "failure_summary.json").exists()
    assert (run_dir / "failure_summary.md").exists()

    manifest_payload = json.loads(
        (run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    manifest_artifacts = {
        item["relative_path"]: item for item in manifest_payload["artifacts"]
    }
    assert "context/context_manifest.json" in manifest_artifacts
    assert "experiment/experiment_manifest.json" in manifest_artifacts
    assert "failure_summary.json" in manifest_artifacts
    assert "failure_summary.md" in manifest_artifacts
    assert manifest_artifacts["experiment/experiment_manifest.json"]["checksum"]


def test_phase2_smoke_groups_runs_when_multiple_tasks_are_selected(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_smoke_module()
    monkeypatch.setattr(
        module,
        "_default_service_factory",
        lambda db_path, artifact_root: OrchestrationService(
            db_path=db_path,
            artifact_root=artifact_root,
            llm_client=DeterministicMockLLMClient(),
        ),
    )
    tasks_root = tmp_path / "specs" / "tasks" / "paper"
    _write_minimal_paper_spec(
        tasks_root / "paper-001-smoke" / "spec.yaml",
        task_id="paper-001",
    )
    _write_minimal_paper_spec(
        tasks_root / "paper-002-smoke" / "spec.yaml",
        task_id="paper-002",
    )

    artifact_root = tmp_path / "artifacts" / "spec2vision"
    db_path = artifact_root / "run_store_phase2_smoke.sqlite3"
    summary_path = tmp_path / "phase2_smoke_summary_multi.json"
    exit_code = module.main(
        [
            "--tasks-root",
            str(tasks_root),
            "--task-limit",
            "2",
            "--dry",
            "--artifact-root",
            str(artifact_root),
            "--db-path",
            str(db_path),
            "--summary-output",
            str(summary_path),
        ]
    )
    assert exit_code == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["task_count"] == 2
    run_group = summary.get("run_group")
    assert isinstance(run_group, dict)
    run_group_path = artifact_root / str(run_group["relative_path"])
    assert run_group_path.exists()
    for task in summary["tasks"]:
        run_id = str(task["run_id"])
        assert (run_group_path / run_id).exists()
