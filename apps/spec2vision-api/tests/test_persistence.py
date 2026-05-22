import json
import hashlib
from pathlib import Path

from spec2vision_agent_kit.roles import AgentRole
from spec2vision_agent_runtime import DeterministicMockLLMClient
from spec2vision_agent_runtime.roles.base import ContractViolation
from spec2vision_api.services.orchestration_service import OrchestrationService
from spec2vision_api.services.run_store import RunStore


def _valid_spec_payload() -> dict[str, object]:
    return {
        "version": "cv-spec/v0.1",
        "task": {
            "id": "task-persist",
            "title": "Persistence Demo",
            "objective": "Detect and classify defects in real-time",
            "type": "detection",
        },
        "domain": {
            "vertical": "industrial-inspection",
            "constraints": ["real-time operation", "fixed camera"],
            "assumptions": ["clean lens"],
        },
        "data": {
            "modalities": ["image"],
            "datasets": [
                {"name": "demo", "split": "train", "annotation_type": "bbox"},
                {"name": "demo", "split": "val", "annotation_type": "bbox"},
            ],
        },
        "pipeline": {
            "stages": ["ingest", "preprocess", "detect", "postprocess", "evaluate"],
            "model_family": "yolo",
            "output_contract": ["detections_json"],
        },
        "quality": {
            "metrics": ["mAP@0.5", "latency_p95_ms"],
            "business_metrics": ["missed_defect_rate"],
        },
        "deliverables": {
            "required_artifacts": [
                "model_training_script",
                "inference_service",
                "test_suite",
                "evaluation_report",
            ]
        },
    }


def test_run_history_persists_across_service_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "run_store.sqlite3"
    artifact_root = tmp_path / "artifacts"
    service = OrchestrationService(
        db_path=db_path,
        artifact_root=artifact_root,
        llm_client=DeterministicMockLLMClient(),
    )
    service.reset()

    run = service.create_run(
        task_id="task-persist",
        spec=_valid_spec_payload(),
        spec_text=None,
        source_format="auto",
        dry_run=False,
    )
    assert run.run_id
    assert run.artifacts

    restarted = OrchestrationService(
        db_path=db_path,
        artifact_root=artifact_root,
        llm_client=DeterministicMockLLMClient(),
    )
    restored = restarted.get_run(run.run_id)
    assert restored is not None
    assert restored.run_id == run.run_id
    assert restored.role_progression
    assert restored.artifacts
    history = restarted.list_runs(limit=10)
    assert any(item.run_id == run.run_id for item in history)
    for artifact in restored.artifacts:
        assert artifact.version == "phase2-v1"
        assert artifact.checksum_sha256 is not None
        assert artifact.bytes_size is not None
        assert artifact.mime_type is not None
    for step in restored.role_progression:
        assert step.attempt_index >= 0
        if step.log is not None:
            assert len(step.log) <= 50000
    assert restored.validation_findings
    assert any(item.stage is not None for item in restored.validation_findings)
    assert any(item.timestamp is not None for item in restored.validation_findings)
    assert any(item.attempt_index is not None for item in restored.validation_findings)

    ordered = sorted(
        restored.role_progression,
        key=lambda step: (
            "" if step.started_at is None else step.started_at.isoformat(),
            step.attempt_index,
        ),
    )
    assert [step.step_id for step in restored.role_progression] == [
        step.step_id for step in ordered
    ]

    run_dir = artifact_root / "runs" / run.run_id
    assert run_dir.exists()
    assert any(run_dir.glob("roles/architect/*"))
    assert any(run_dir.glob("roles/generator/*"))
    experiment_manifest_path = run_dir / "experiment/experiment_manifest.json"
    assert experiment_manifest_path.exists()
    failure_summary_json = run_dir / "failure_summary.json"
    failure_summary_md = run_dir / "failure_summary.md"
    assert failure_summary_json.exists()
    assert failure_summary_md.exists()
    experiment_manifest = json.loads(
        experiment_manifest_path.read_text(encoding="utf-8")
    )
    assert experiment_manifest["run_id"] == run.run_id
    assert experiment_manifest["cv_spec_version"] == "cv-spec/v0.1"
    assert "runtime_config_snapshot" in experiment_manifest
    assert "prompt_template_versions" in experiment_manifest
    assert experiment_manifest["model_identifiers"]["pipeline.model_family"] == "yolo"

    manifest_payload = json.loads(
        (run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest_payload["run_id"] == run.run_id
    assert manifest_payload["artifacts"]
    manifest_artifacts = {
        item["relative_path"]: item for item in manifest_payload["artifacts"]
    }
    assert "context/context.txt" in manifest_artifacts
    assert "context/context_manifest.json" in manifest_artifacts
    assert "experiment/experiment_manifest.json" in manifest_artifacts
    assert "failure_summary.json" in manifest_artifacts
    assert "failure_summary.md" in manifest_artifacts
    assert "semantic_eval.json" in manifest_artifacts
    context_bytes = (run_dir / "context/context.txt").read_bytes()
    assert (
        manifest_artifacts["context/context.txt"]["checksum"]
        == hashlib.sha256(context_bytes).hexdigest()
    )
    for item in manifest_payload["artifacts"]:
        assert item["checksum"]
        assert item["size_bytes"] is not None
        assert item["mime_type"]

    first_manifest_render = (run_dir / "manifest.json").read_text(encoding="utf-8")
    first_experiment_render = experiment_manifest_path.read_text(encoding="utf-8")
    RunStore(db_path, artifact_root=artifact_root).write_manifest(run.run_id)
    second_manifest_render = (run_dir / "manifest.json").read_text(encoding="utf-8")
    second_experiment_render = experiment_manifest_path.read_text(encoding="utf-8")
    assert second_manifest_render == first_manifest_render
    assert second_experiment_render == first_experiment_render


def test_role_emitted_findings_persist_and_replay(tmp_path: Path) -> None:
    train_root = tmp_path / "datasets" / "train"
    val_root = tmp_path / "datasets" / "val"
    (train_root / "images").mkdir(parents=True, exist_ok=True)
    (train_root / "labels").mkdir(parents=True, exist_ok=True)
    (val_root / "images").mkdir(parents=True, exist_ok=True)
    (val_root / "labels").mkdir(parents=True, exist_ok=True)
    (train_root / "images" / "sample_train.jpg").write_bytes(b"train-image\n")
    (val_root / "images" / "sample_val.jpg").write_bytes(b"val-image\n")

    spec = _valid_spec_payload()
    datasets = spec["data"]["datasets"]  # type: ignore[index]
    datasets[0]["path"] = str(train_root)  # type: ignore[index]
    datasets[1]["path"] = str(val_root)  # type: ignore[index]
    datasets[0]["dataset_id"] = "demo-pinned"  # type: ignore[index]
    datasets[1]["dataset_id"] = "demo-pinned"  # type: ignore[index]
    datasets[0]["expected_layout"] = {"required_dirs": ["images", "labels"]}  # type: ignore[index]
    datasets[1]["expected_layout"] = {"required_dirs": ["images", "labels"]}  # type: ignore[index]

    db_path = tmp_path / "run_store.sqlite3"
    artifact_root = tmp_path / "artifacts"
    service = OrchestrationService(
        db_path=db_path,
        artifact_root=artifact_root,
        llm_client=DeterministicMockLLMClient(),
    )
    service.reset()
    run = service.create_run(
        task_id="task-findings-replay",
        spec=spec,
        spec_text=None,
        source_format="auto",
        dry_run=False,
    )

    restarted = OrchestrationService(
        db_path=db_path,
        artifact_root=artifact_root,
        llm_client=DeterministicMockLLMClient(),
    )
    replayed = restarted.get_run(run.run_id)
    assert replayed is not None
    assert replayed.validation_findings
    critic_findings = [
        item for item in replayed.validation_findings if item.source == "critic"
    ]
    assert critic_findings
    for finding in critic_findings:
        assert finding.stage == "critic"
        assert finding.attempt_index is not None
        assert finding.timestamp is not None


def test_create_run_uses_frozen_history_snapshot_without_live_lookup(
    tmp_path: Path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "run_store.sqlite3"
    artifact_root = tmp_path / "artifacts"
    service = OrchestrationService(
        db_path=db_path,
        artifact_root=artifact_root,
        llm_client=DeterministicMockLLMClient(),
    )
    service.reset()

    def _unexpected_history(*args, **kwargs):
        raise AssertionError("live run history should not be read in frozen mode")

    def _unexpected_failures(*args, **kwargs):
        raise AssertionError("live failure patterns should not be read in frozen mode")

    captured: dict[str, object] = {}

    class _FakeExecutionResult:
        def __init__(self) -> None:
            self.steps = []
            self.produced_artifacts = []
            self.log_lines = []
            self.halted = False
            self.halt_reason = None

    def _fake_run_execution(**kwargs):
        captured["run_history"] = kwargs["run_history"]
        captured["failure_patterns"] = kwargs["failure_patterns"]
        return _FakeExecutionResult()

    monkeypatch.setattr(service, "_recent_run_history", _unexpected_history)
    monkeypatch.setattr(service, "_recent_failure_patterns", _unexpected_failures)
    monkeypatch.setattr(service._runtime, "run_execution", _fake_run_execution)

    history_snapshot = {
        "history_limit": 10,
        "run_history": [
            {
                "run_id": "historical-001",
                "task_id": "task-old",
                "status": "completed",
                "updated_at": "2026-03-01T00:00:00+00:00",
            }
        ],
        "failure_patterns": [
            {
                "run_id": "historical-failed-001",
                "code": "PRIOR_FAILURE",
                "severity": "error",
                "message": "frozen snapshot failure",
            }
        ],
    }

    run = service.create_run(
        task_id="task-frozen",
        spec=_valid_spec_payload(),
        spec_text=None,
        source_format="auto",
        dry_run=False,
        condition_label="spec2vision",
        history_snapshot=history_snapshot,
        history_snapshot_ref="artifact-root/experiment_waves/demo/history_snapshot.json",
    )

    run_history = list(captured["run_history"])
    assert run_history[0]["run_id"] == run.run_id
    assert run_history[0]["task_id"] == "task-frozen"
    assert run_history[0]["status"] == "running"
    assert run_history[1:] == history_snapshot["run_history"]
    assert captured["failure_patterns"] == history_snapshot["failure_patterns"]
    assert run.config_snapshot["history_context"]["source"] == "frozen_wave_snapshot"
    assert (
        run.config_snapshot["history_context"]["snapshot_ref"]
        == "artifact-root/experiment_waves/demo/history_snapshot.json"
    )


def test_failed_run_persists_canonical_root_context_in_manifest(
    tmp_path: Path, monkeypatch
) -> None:
    from spec2vision_agent_runtime import coordinator as coordinator_module

    class _FailingGeneratorRole:
        def __init__(self, llm_client) -> None:
            self._llm_client = llm_client

        def execute(self, **kwargs):
            raise ContractViolation("forced generator halt")

    monkeypatch.setattr(
        coordinator_module,
        "ordered_roles",
        lambda override=None: (
            AgentRole.ARCHITECT,
            AgentRole.GENERATOR,
        ),
    )
    monkeypatch.setitem(
        coordinator_module.ROLE_HANDLER_MAP,
        AgentRole.GENERATOR,
        _FailingGeneratorRole,
    )

    db_path = tmp_path / "run_store.sqlite3"
    artifact_root = tmp_path / "artifacts"
    service = OrchestrationService(
        db_path=db_path,
        artifact_root=artifact_root,
        llm_client=DeterministicMockLLMClient(),
    )
    service.reset()

    run = service.create_run(
        task_id="task-failed-context-persist",
        spec=_valid_spec_payload(),
        spec_text=None,
        source_format="auto",
        dry_run=False,
    )

    assert run.status.value == "failed"
    run_dir = artifact_root / "runs" / run.run_id
    assert (run_dir / "context/context.txt").exists()
    assert (run_dir / "context/context_manifest.json").exists()
    manifest_payload = json.loads(
        (run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    manifest_artifacts = {
        item["relative_path"]: item for item in manifest_payload["artifacts"]
    }
    assert "context/context.txt" in manifest_artifacts
    assert "context/context_manifest.json" in manifest_artifacts
