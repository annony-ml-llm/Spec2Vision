from datetime import UTC, datetime, timedelta
from pathlib import Path

from spec2vision_api.services.run_store import RunStore
from spec2vision_core.contracts import Artifact, Finding, Report, RoleStep, RunContract
from spec2vision_core.enums import (
    AgentRole,
    ArtifactKind,
    FindingSeverity,
    ReportType,
    RoleStepStatus,
    RunStatus,
)


def _base_run(run_id: str) -> RunContract:
    now = datetime(2026, 2, 16, 12, 0, tzinfo=UTC)
    return RunContract(
        run_id=run_id,
        task_id="task-store",
        status=RunStatus.DRAFT,
        created_at=now,
        updated_at=now,
        cv_spec_version="cv-spec/v0.1",
        future_field={"schema_revision": "next"},
    )


def test_event_log_snapshot_roundtrip_survives_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "run_store.sqlite3"
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    store = RunStore(db_path, artifact_root=artifact_root)

    run = _base_run("run-store-001")
    store.create_run(run)

    step = RoleStep(
        run_id=run.run_id,
        role=AgentRole.ARCHITECT,
        attempt_index=0,
        status=RoleStepStatus.SUCCESS,
        started_at=datetime(2026, 2, 16, 12, 1, tzinfo=UTC),
        ended_at=datetime(2026, 2, 16, 12, 2, tzinfo=UTC),
        summary="plan architecture",
        future_step_field={"note": "forward-compatible"},
    )
    artifact = Artifact(
        run_id=run.run_id,
        producer_role=AgentRole.GENERATOR,
        kind=ArtifactKind.FILE,
        relative_path="roles/generator/app.py",
        mime_type="text/x-python",
        future_artifact_field=True,
    )
    finding = Finding(
        run_id=run.run_id,
        severity=FindingSeverity.WARNING,
        category="VALIDATION_WARN",
        message="non-blocking validation issue",
        evidence_refs=["spec.task"],
        remediation_hint="review constraints",
        source="validation",
        future_finding_field=7,
    )
    report = Report(
        run_id=run.run_id,
        report_type=ReportType.RUNTIME,
        summary="runtime summary",
        details={"trace": "ok"},
        future_report_field={"schema": "0.3.0"},
    )

    artifact_file = artifact_root / "runs" / run.run_id / "roles/generator/app.py"
    artifact_file.parent.mkdir(parents=True, exist_ok=True)
    artifact_file.write_text("print('ok')\n", encoding="utf-8")

    store.append_step(run.run_id, step)
    store.add_artifact(run.run_id, artifact)
    store.add_finding(run.run_id, finding)
    store.add_report(run.run_id, report)
    store.update_status(run.run_id, RunStatus.COMPLETED)

    before_restart = store.get_run(run.run_id)
    restarted = RunStore(db_path)
    after_restart = restarted.get_run(run.run_id)

    assert after_restart.to_canonical_dict() == before_restart.to_canonical_dict()


def test_steps_are_ordered_by_timestamp_then_attempt_index(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "run_store.sqlite3")
    run = _base_run("run-store-ordering")
    store.create_run(run)

    started_at = datetime(2026, 2, 16, 13, 0, tzinfo=UTC)
    late_step = RoleStep(
        run_id=run.run_id,
        role=AgentRole.ARCHITECT,
        attempt_index=0,
        status=RoleStepStatus.SUCCESS,
        started_at=started_at + timedelta(minutes=5),
        summary="later step",
    )
    retry_step = RoleStep(
        run_id=run.run_id,
        role=AgentRole.GENERATOR,
        attempt_index=1,
        status=RoleStepStatus.SUCCESS,
        started_at=started_at,
        summary="retry attempt",
    )
    first_step = RoleStep(
        run_id=run.run_id,
        role=AgentRole.GENERATOR,
        attempt_index=0,
        status=RoleStepStatus.SUCCESS,
        started_at=started_at,
        summary="first attempt",
    )

    store.append_step(run.run_id, late_step)
    store.append_step(run.run_id, retry_step)
    store.append_step(run.run_id, first_step)

    ordered_steps = store.get_steps(run.run_id)
    assert [step.summary for step in ordered_steps] == [
        "first attempt",
        "retry attempt",
        "later step",
    ]

    hydrated = store.get_run(run.run_id)
    assert [step.summary for step in hydrated.steps] == [
        "first attempt",
        "retry attempt",
        "later step",
    ]


def test_unknown_future_fields_survive_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "run_store.sqlite3"
    store = RunStore(db_path)

    run = _base_run("run-store-extra")
    step = RoleStep.model_validate(
        {
            "run_id": run.run_id,
            "role": AgentRole.ARCHITECT.value,
            "attempt_index": 0,
            "status": RoleStepStatus.SUCCESS.value,
            "summary": "forward fields",
            "future_nested": {"alpha": 1, "beta": ["x", "y"]},
        }
    )
    store.create_run(run)
    store.append_step(run.run_id, step)

    restarted = RunStore(db_path)
    restored = restarted.get_run(run.run_id)

    assert restored.model_extra is not None
    assert restored.model_extra["future_field"] == {"schema_revision": "next"}
    assert restored.steps[0].model_extra is not None
    assert restored.steps[0].model_extra["future_nested"] == {
        "alpha": 1,
        "beta": ["x", "y"],
    }
