import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from spec2vision_api.services.run_store import RunStore
from spec2vision_core.contracts import Artifact, RunContract
from spec2vision_core.enums import AgentRole, ArtifactKind, RunStatus


def _base_run(run_id: str) -> RunContract:
    now = datetime(2026, 2, 16, 15, 0, tzinfo=UTC)
    return RunContract(
        run_id=run_id,
        task_id="task-manifest",
        status=RunStatus.DRAFT,
        created_at=now,
        updated_at=now,
        cv_spec_version="cv-spec/v0.1",
    )


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def test_add_artifacts_writes_manifest_with_checksums(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    db_path = tmp_path / "run_store.sqlite3"
    store = RunStore(db_path, artifact_root=artifact_root)

    run = _base_run("run-manifest-001")
    store.create_run(run)

    run_dir = artifact_root / "runs" / run.run_id
    first_rel = "roles/generator/main.py"
    second_rel = "reports/evaluation.json"

    first_content = b"print('manifest check')\n"
    second_content = b'{"score": 0.91}\n'

    first_path = run_dir / first_rel
    first_path.parent.mkdir(parents=True, exist_ok=True)
    first_path.write_bytes(first_content)

    second_path = run_dir / second_rel
    second_path.parent.mkdir(parents=True, exist_ok=True)
    second_path.write_bytes(second_content)

    store.add_artifact(
        run.run_id,
        Artifact(
            run_id=run.run_id,
            producer_role=AgentRole.GENERATOR,
            kind=ArtifactKind.FILE,
            relative_path=first_rel,
        ),
    )
    store.add_artifact(
        run.run_id,
        Artifact(
            run_id=run.run_id,
            producer_role=AgentRole.TESTER,
            kind=ArtifactKind.JSON,
            relative_path=second_rel,
        ),
    )

    manifest_path = run_dir / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["run_id"] == run.run_id
    assert "contract_versions" in manifest
    artifacts = {item["relative_path"]: item for item in manifest["artifacts"]}

    assert artifacts[first_rel]["checksum"] == _sha256_bytes(first_content)
    assert artifacts[second_rel]["checksum"] == _sha256_bytes(second_content)
    assert artifacts[first_rel]["size_bytes"] == len(first_content)
    assert artifacts[second_rel]["size_bytes"] == len(second_content)


def test_manifest_regeneration_is_deterministic(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    db_path = tmp_path / "run_store.sqlite3"
    store = RunStore(db_path, artifact_root=artifact_root)

    run = _base_run("run-manifest-002")
    store.create_run(run)

    run_dir = artifact_root / "runs" / run.run_id
    rel_path = "roles/architect/plan.txt"
    file_path = run_dir / rel_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text("architecture plan\n", encoding="utf-8")

    store.add_artifact(
        run.run_id,
        Artifact(
            run_id=run.run_id,
            producer_role=AgentRole.ARCHITECT,
            kind=ArtifactKind.FILE,
            relative_path=rel_path,
        ),
    )

    manifest_path = run_dir / "manifest.json"
    first_render = manifest_path.read_text(encoding="utf-8")

    store.write_manifest(run.run_id)

    second_render = manifest_path.read_text(encoding="utf-8")
    assert second_render == first_render
