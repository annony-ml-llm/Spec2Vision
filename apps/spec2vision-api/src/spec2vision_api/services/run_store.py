from __future__ import annotations

import hashlib
import json
import mimetypes
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from spec2vision_core.contracts import (
    Artifact,
    EvaluationReport,
    Finding,
    Report,
    RoleStep,
    RunContract,
    VerificationReport,
)
from spec2vision_core.enums import ReportType, RunStatus


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _to_json_payload(
    contract: RunContract | RoleStep | Finding | Artifact | Report,
) -> str:
    return json.dumps(
        contract.model_dump(
            mode="json",
            by_alias=True,
            round_trip=True,
            exclude_computed_fields=True,
        ),
        ensure_ascii=True,
        sort_keys=True,
    )


def _as_run_contract_payload(run: RunContract) -> dict[str, object]:
    return run.model_dump(
        mode="json",
        by_alias=True,
        round_trip=True,
        exclude_computed_fields=True,
    )


# AI-ANCHOR: api-storage: durable sqlite run store
class RunStore:
    def __init__(self, db_path: Path, artifact_root: Path | None = None) -> None:
        self._db_path = db_path
        self._artifact_root = artifact_root or db_path.parent
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._artifact_root.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def artifact_root(self) -> Path:
        return self._artifact_root

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _run_dir(self, run_id: str) -> Path:
        runs_root = self._artifact_root / "runs"
        direct = runs_root / run_id
        if direct.exists():
            return direct
        for candidate in sorted(runs_root.glob(f"*/{run_id}")):
            if candidate.is_dir():
                return candidate
        return direct

    def _artifact_file_path(self, run_id: str, relative_path: str) -> Path:
        return self._run_dir(run_id) / relative_path

    def _sha256_file(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while True:
                chunk = stream.read(8192)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()

    def _mime_type(self, path: Path) -> str:
        guessed, _ = mimetypes.guess_type(path.as_posix())
        if guessed is None:
            return "application/octet-stream"
        return guessed

    def _enrich_artifact(self, run_id: str, artifact: Artifact) -> Artifact:
        artifact_file = self._artifact_file_path(run_id, artifact.relative_path)
        if not artifact_file.exists():
            raise FileNotFoundError(
                f"artifact file not found for run {run_id}: {artifact.relative_path}"
            )
        artifact.checksum = self._sha256_file(artifact_file)
        artifact.size_bytes = artifact_file.stat().st_size
        artifact.mime_type = self._mime_type(artifact_file)
        return artifact

    def _manifest_payload(self, run: RunContract) -> dict[str, object]:
        # AI-ANCHOR: api-storage: deterministic manifest ordering for reproducible bundles.
        artifacts = sorted(
            run.artifacts,
            key=lambda item: (
                item.relative_path,
                "" if item.artifact_id is None else item.artifact_id,
            ),
        )
        artifact_contract_versions = sorted(
            {artifact.contract_version for artifact in artifacts}
        )
        return {
            "run_id": run.run_id,
            "contract_versions": {
                "run_contract": run.contract_version,
                "artifact": artifact_contract_versions,
            },
            "timestamps": {
                "run_created_at": run.created_at.isoformat(),
                "run_updated_at": run.updated_at.isoformat(),
            },
            "artifacts": [
                {
                    "artifact_id": artifact.artifact_id,
                    "relative_path": artifact.relative_path,
                    "checksum": artifact.checksum,
                    "size_bytes": artifact.size_bytes,
                    "mime_type": artifact.mime_type,
                }
                for artifact in artifacts
            ],
        }

    def _write_manifest_for_run(self, run: RunContract) -> Path:
        manifest_path = self._run_dir(run.run_id) / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._manifest_payload(run)
        manifest_path.write_text(
            json.dumps(
                payload,
                ensure_ascii=True,
                indent=2,
                separators=(",", ": "),
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return manifest_path

    def group_runs(
        self,
        run_ids: Sequence[str],
        *,
        group_id: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path | None:
        normalized_group_id = str(group_id).strip().replace("\\", "/")
        if (
            not normalized_group_id
            or "/" in normalized_group_id
            or normalized_group_id in {".", ".."}
        ):
            raise ValueError("group_id must be a non-empty single path segment")
        ordered_ids: list[str] = []
        seen: set[str] = set()
        for item in run_ids:
            run_id = str(item).strip()
            if not run_id or run_id in seen:
                continue
            seen.add(run_id)
            ordered_ids.append(run_id)
        if len(ordered_ids) < 2:
            return None

        runs_root = self._artifact_root / "runs"
        group_dir = runs_root / normalized_group_id
        moved_run_ids: list[str] = []
        missing_run_ids: list[str] = []
        # AI-ANCHOR: api-storage-run-grouping: move completed multi-task command
        # runs under one stable batch directory for easier command-level traceability.
        for run_id in ordered_ids:
            source_dir = runs_root / run_id
            target_dir = group_dir / run_id
            if target_dir.exists():
                continue
            if not source_dir.exists():
                missing_run_ids.append(run_id)
                continue
            group_dir.mkdir(parents=True, exist_ok=True)
            source_dir.rename(target_dir)
            moved_run_ids.append(run_id)

        if not moved_run_ids:
            return None
        manifest_payload: dict[str, Any] = {
            "group_id": normalized_group_id,
            "created_at": _utc_now().isoformat(),
            "run_ids": ordered_ids,
            "moved_run_ids": moved_run_ids,
            "missing_run_ids": missing_run_ids,
        }
        if metadata:
            manifest_payload["metadata"] = {
                str(k): metadata[k] for k in sorted(metadata)
            }
        manifest_path = group_dir / "command_group_manifest.json"
        manifest_path.write_text(
            json.dumps(
                manifest_payload,
                ensure_ascii=True,
                indent=2,
                separators=(",", ": "),
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return group_dir

    def _initialize_schema(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                PRAGMA journal_mode=WAL;

                CREATE TABLE IF NOT EXISTS run_snapshots (
                    run_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    halt_reason TEXT,
                    run_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS run_steps_log (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step_id TEXT,
                    attempt_index INTEGER NOT NULL,
                    started_at TEXT,
                    step_json TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES run_snapshots(run_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS run_findings_log (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    finding_id TEXT,
                    finding_json TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES run_snapshots(run_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS run_artifacts_log (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    artifact_id TEXT,
                    artifact_path TEXT NOT NULL,
                    artifact_json TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES run_snapshots(run_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS run_reports_log (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    report_id TEXT,
                    report_type TEXT NOT NULL,
                    generated_at TEXT,
                    report_json TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES run_snapshots(run_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_run_snapshots_updated_at
                    ON run_snapshots(updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_run_snapshots_status
                    ON run_snapshots(status);

                CREATE INDEX IF NOT EXISTS idx_steps_run_order
                    ON run_steps_log(run_id, started_at, attempt_index, event_id);
                CREATE INDEX IF NOT EXISTS idx_findings_run_order
                    ON run_findings_log(run_id, event_id);
                CREATE INDEX IF NOT EXISTS idx_artifacts_run_order
                    ON run_artifacts_log(run_id, event_id);
                CREATE INDEX IF NOT EXISTS idx_reports_run_order
                    ON run_reports_log(run_id, generated_at, event_id);
                """
            )

    def _write_snapshot(
        self,
        connection: sqlite3.Connection,
        run: RunContract,
        *,
        require_existing: bool,
    ) -> None:
        run_record = RunContract.model_validate(_as_run_contract_payload(run))
        run_json = _to_json_payload(run_record)
        run.updated_at = run_record.updated_at
        run.halt_reason = run_record.halt_reason
        if require_existing:
            cursor = connection.execute(
                """
                UPDATE run_snapshots
                SET status = ?,
                    task_id = ?,
                    created_at = ?,
                    updated_at = ?,
                    halt_reason = ?,
                    run_json = ?
                WHERE run_id = ?
                """,
                (
                    run_record.status.value,
                    run_record.task_id,
                    run_record.created_at.isoformat(),
                    run_record.updated_at.isoformat(),
                    (
                        None
                        if run_record.halt_reason is None
                        else str(run_record.halt_reason)
                    ),
                    run_json,
                    run_record.run_id,
                ),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"run not found: {run_record.run_id}")
            return

        connection.execute(
            """
            INSERT INTO run_snapshots (
                run_id, status, task_id, created_at, updated_at, halt_reason, run_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_record.run_id,
                run_record.status.value,
                run_record.task_id,
                run_record.created_at.isoformat(),
                run_record.updated_at.isoformat(),
                (
                    None
                    if run_record.halt_reason is None
                    else str(run_record.halt_reason)
                ),
                run_json,
            ),
        )

    def _load_snapshot(
        self, connection: sqlite3.Connection, run_id: str
    ) -> RunContract:
        row = connection.execute(
            "SELECT run_json FROM run_snapshots WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"run not found: {run_id}")
        return RunContract.model_validate_json(row["run_json"])

    def _append_step_event(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        step: RoleStep,
    ) -> None:
        connection.execute(
            """
            INSERT INTO run_steps_log (run_id, step_id, attempt_index, started_at, step_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                run_id,
                step.step_id,
                step.attempt_index,
                None if step.started_at is None else step.started_at.isoformat(),
                _to_json_payload(step),
            ),
        )

    def _append_finding_event(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        finding: Finding,
    ) -> None:
        connection.execute(
            """
            INSERT INTO run_findings_log (run_id, finding_id, finding_json)
            VALUES (?, ?, ?)
            """,
            (
                run_id,
                finding.finding_id,
                _to_json_payload(finding),
            ),
        )

    def _append_artifact_event(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        artifact: Artifact,
    ) -> None:
        connection.execute(
            """
            INSERT INTO run_artifacts_log (run_id, artifact_id, artifact_path, artifact_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                run_id,
                artifact.artifact_id,
                artifact.relative_path,
                _to_json_payload(artifact),
            ),
        )

    def _append_report_event(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        report: Report,
    ) -> None:
        connection.execute(
            """
            INSERT INTO run_reports_log (
                run_id, report_id, report_type, generated_at, report_json
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                run_id,
                report.report_id,
                report.report_type.value,
                report.generated_at.isoformat(),
                _to_json_payload(report),
            ),
        )

    def _get_steps(self, connection: sqlite3.Connection, run_id: str) -> list[RoleStep]:
        rows = connection.execute(
            """
            SELECT step_json
            FROM run_steps_log
            WHERE run_id = ?
            ORDER BY
                CASE WHEN started_at IS NULL THEN 1 ELSE 0 END ASC,
                started_at ASC,
                attempt_index ASC,
                event_id ASC
            """,
            (run_id,),
        ).fetchall()
        return [RoleStep.model_validate_json(row["step_json"]) for row in rows]

    def _get_findings(
        self, connection: sqlite3.Connection, run_id: str
    ) -> list[Finding]:
        rows = connection.execute(
            """
            SELECT finding_json
            FROM run_findings_log
            WHERE run_id = ?
            ORDER BY event_id ASC
            """,
            (run_id,),
        ).fetchall()
        return [Finding.model_validate_json(row["finding_json"]) for row in rows]

    def _get_artifacts(
        self,
        connection: sqlite3.Connection,
        run_id: str,
    ) -> list[Artifact]:
        rows = connection.execute(
            """
            SELECT artifact_json
            FROM run_artifacts_log
            WHERE run_id = ?
            ORDER BY event_id ASC
            """,
            (run_id,),
        ).fetchall()
        return [Artifact.model_validate_json(row["artifact_json"]) for row in rows]

    def _get_reports(self, connection: sqlite3.Connection, run_id: str) -> list[Report]:
        rows = connection.execute(
            """
            SELECT report_json
            FROM run_reports_log
            WHERE run_id = ?
            ORDER BY
                CASE WHEN generated_at IS NULL THEN 1 ELSE 0 END ASC,
                generated_at ASC,
                event_id ASC
            """,
            (run_id,),
        ).fetchall()
        return [Report.model_validate_json(row["report_json"]) for row in rows]

    def _hydrate_run(self, connection: sqlite3.Connection, run_id: str) -> RunContract:
        run = self._load_snapshot(connection, run_id)
        run.steps = self._get_steps(connection, run_id)
        run.artifacts = self._get_artifacts(connection, run_id)
        run.validation_findings = self._get_findings(connection, run_id)
        run.reports = self._get_reports(connection, run_id)
        return RunContract.model_validate(_as_run_contract_payload(run))

    def _reports_from_run(self, run: RunContract) -> list[Report]:
        reports = list(run.reports)
        if run.verification_report is not None and not any(
            item.report_type == ReportType.VERIFICATION for item in reports
        ):
            reports.append(run.verification_report)
        if run.evaluation_report is not None and not any(
            item.report_type == ReportType.EVALUATION for item in reports
        ):
            reports.append(run.evaluation_report)
        return reports

    def create_run(self, run: RunContract) -> None:
        with self._connect() as connection:
            self._write_snapshot(connection, run, require_existing=False)
            artifact_records: list[Artifact] = []
            for step in run.steps:
                self._append_step_event(connection, run.run_id, step)
            for finding in run.validation_findings:
                self._append_finding_event(connection, run.run_id, finding)
            # AI-ANCHOR: api-storage: normalize artifact metadata before first manifest render.
            for artifact in run.artifacts:
                artifact_payload = artifact.model_dump(
                    mode="json",
                    by_alias=True,
                    round_trip=True,
                    exclude_computed_fields=True,
                )
                artifact_record = Artifact.model_validate(artifact_payload)
                if artifact_record.run_id == "unknown":
                    artifact_record.run_id = run.run_id
                artifact_record = self._enrich_artifact(run.run_id, artifact_record)
                artifact_records.append(artifact_record)
                self._append_artifact_event(connection, run.run_id, artifact_record)
            run.artifacts = artifact_records
            for report in self._reports_from_run(run):
                self._append_report_event(connection, run.run_id, report)
            self._write_snapshot(connection, run, require_existing=True)
            self._write_manifest_for_run(run)

    def append_step(self, run_id: str, step: RoleStep) -> None:
        with self._connect() as connection:
            run = self._load_snapshot(connection, run_id)
            step_payload = step.model_dump(
                mode="json",
                by_alias=True,
                round_trip=True,
                exclude_computed_fields=True,
            )
            step_record = RoleStep.model_validate(step_payload)
            if step_record.run_id == "unknown":
                step_record.run_id = run_id
            self._append_step_event(connection, run_id, step_record)
            run.steps.append(step_record)
            run.updated_at = _utc_now()
            self._write_snapshot(connection, run, require_existing=True)

    def add_finding(self, run_id: str, finding: Finding) -> None:
        with self._connect() as connection:
            run = self._load_snapshot(connection, run_id)
            finding_payload = finding.model_dump(
                mode="json",
                by_alias=True,
                round_trip=True,
                exclude_computed_fields=True,
            )
            finding_record = Finding.model_validate(finding_payload)
            if finding_record.run_id == "unknown":
                finding_record.run_id = run_id
            self._append_finding_event(connection, run_id, finding_record)
            run.validation_findings.append(finding_record)
            run.updated_at = _utc_now()
            self._write_snapshot(connection, run, require_existing=True)

    def add_artifact(self, run_id: str, artifact: Artifact) -> Artifact:
        with self._connect() as connection:
            run = self._load_snapshot(connection, run_id)
            artifact_payload = artifact.model_dump(
                mode="json",
                by_alias=True,
                round_trip=True,
                exclude_computed_fields=True,
            )
            artifact_record = Artifact.model_validate(artifact_payload)
            if artifact_record.run_id == "unknown":
                artifact_record.run_id = run_id
            artifact_record = self._enrich_artifact(run_id, artifact_record)
            self._append_artifact_event(connection, run_id, artifact_record)
            run.artifacts.append(artifact_record)
            run.updated_at = _utc_now()
            self._write_snapshot(connection, run, require_existing=True)
            self._write_manifest_for_run(run)
            return artifact_record

    def add_report(self, run_id: str, report: Report) -> None:
        with self._connect() as connection:
            run = self._load_snapshot(connection, run_id)
            report_payload = report.model_dump(
                mode="json",
                by_alias=True,
                round_trip=True,
                exclude_computed_fields=True,
            )
            report_record = Report.model_validate(report_payload)
            if report_record.run_id == "unknown":
                report_record.run_id = run_id
            self._append_report_event(connection, run_id, report_record)
            run.reports.append(report_record)
            if report_record.report_type == ReportType.VERIFICATION:
                run.verification_report = VerificationReport.model_validate(
                    report_payload
                )
            elif report_record.report_type == ReportType.EVALUATION:
                run.evaluation_report = EvaluationReport.model_validate(report_payload)
            run.updated_at = _utc_now()
            self._write_snapshot(connection, run, require_existing=True)

    def update_status(
        self,
        run_id: str,
        status: RunStatus,
        halt_reason: str | None = None,
    ) -> None:
        with self._connect() as connection:
            run = self._load_snapshot(connection, run_id)
            run.status = status
            run.updated_at = _utc_now()
            if halt_reason is not None:
                run.halt_reason = halt_reason
                run.error_message = halt_reason
            self._write_snapshot(connection, run, require_existing=True)
            self._write_manifest_for_run(run)

    def write_manifest(self, run_id: str) -> Path:
        with self._connect() as connection:
            run = self._hydrate_run(connection, run_id)
        return self._write_manifest_for_run(run)

    def get_run(self, run_id: str) -> RunContract:
        with self._connect() as connection:
            return self._hydrate_run(connection, run_id)

    def list_runs(
        self,
        limit: int = 25,
        offset: int = 0,
        status: RunStatus | None = None,
    ) -> list[RunContract]:
        with self._connect() as connection:
            if status is None:
                rows = connection.execute(
                    """
                    SELECT run_id
                    FROM run_snapshots
                    ORDER BY updated_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT run_id
                    FROM run_snapshots
                    WHERE status = ?
                    ORDER BY updated_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    (status.value, limit, offset),
                ).fetchall()
            run_ids = [str(row["run_id"]) for row in rows]
            return [self._hydrate_run(connection, run_id) for run_id in run_ids]

    def get_steps(self, run_id: str) -> list[RoleStep]:
        with self._connect() as connection:
            self._load_snapshot(connection, run_id)
            return self._get_steps(connection, run_id)

    def get_artifacts(self, run_id: str) -> list[Artifact]:
        with self._connect() as connection:
            self._load_snapshot(connection, run_id)
            return self._get_artifacts(connection, run_id)

    def upsert_run(self, run: RunContract) -> None:
        """
        Compatibility method for existing orchestration code paths.

        It preserves append-only event tables by only appending the observed delta
        since the last persisted snapshot.
        """
        try:
            persisted = self.get_run(run.run_id)
        except KeyError:
            self.create_run(run)
            return

        steps = list(run.steps)
        artifacts = list(run.artifacts)
        findings = list(run.validation_findings)
        reports = self._reports_from_run(run)

        for step in steps[len(persisted.steps) :]:
            self.append_step(run.run_id, step)
        for artifact in artifacts[len(persisted.artifacts) :]:
            self.add_artifact(run.run_id, artifact)
        for finding in findings[len(persisted.validation_findings) :]:
            self.add_finding(run.run_id, finding)
        for report in reports[len(persisted.reports) :]:
            self.add_report(run.run_id, report)

        # AI-ANCHOR: api-storage: keep snapshot rich while event tables remain append-only.
        rewritten = RunContract.model_validate(_as_run_contract_payload(run))
        # AI-ANCHOR: api-storage: preserve canonical event-log hydration when
        # in-memory snapshots contain stale metadata with equal-length collections.
        if len(rewritten.steps) <= len(persisted.steps):
            rewritten.steps = persisted.steps
        if len(rewritten.artifacts) <= len(persisted.artifacts):
            rewritten.artifacts = persisted.artifacts
        if len(rewritten.validation_findings) <= len(persisted.validation_findings):
            rewritten.validation_findings = persisted.validation_findings
        if len(self._reports_from_run(rewritten)) <= len(persisted.reports):
            rewritten.reports = persisted.reports

        with self._connect() as connection:
            self._write_snapshot(connection, rewritten, require_existing=True)
        self._write_manifest_for_run(rewritten)

    def clear(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM run_reports_log")
            connection.execute("DELETE FROM run_artifacts_log")
            connection.execute("DELETE FROM run_findings_log")
            connection.execute("DELETE FROM run_steps_log")
            connection.execute("DELETE FROM run_snapshots")
