from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, Self

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

from spec2vision_core.enums import (
    AgentRole,
    ArtifactKind,
    FindingSeverity,
    HaltReason,
    ReportType,
    RoleStepStatus,
    RunStatus,
)


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _normalize_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


# AI-ANCHOR: core-contracts: canonical contract model with deterministic JSON methods.
class ContractModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    contract_version: str

    def to_canonical_dict(self) -> dict[str, Any]:
        return self.model_dump(
            mode="json",
            by_alias=True,
            round_trip=True,
            exclude_computed_fields=True,
        )

    def to_canonical_json(self) -> str:
        return json.dumps(
            self.to_canonical_dict(),
            ensure_ascii=True,
            indent=2,
            separators=(",", ": "),
            sort_keys=True,
        )

    @classmethod
    def from_canonical_json(cls, payload: str | bytes | bytearray) -> Self:
        return cls.model_validate_json(payload)


class Artifact(ContractModel):
    """
    Canonical materialized runtime artifact.

    `contract_version` is the migration hook; the model intentionally allows unknown
    fields so newer producers do not break older consumers.
    """

    contract_version: str = "artifact@0.2.0"
    artifact_id: str | None = None
    run_id: str = "unknown"
    producer_role: AgentRole | str = Field(
        default=AgentRole.GENERATOR,
        validation_alias=AliasChoices("producer_role", "source_role"),
    )
    kind: ArtifactKind = ArtifactKind.FILE
    relative_path: str = Field(
        validation_alias=AliasChoices("relative_path", "path"),
    )
    checksum: str | None = Field(
        default=None,
        validation_alias=AliasChoices("checksum", "checksum_sha256"),
    )
    size_bytes: int | None = Field(
        default=None,
        validation_alias=AliasChoices("size_bytes", "bytes_size"),
    )
    mime_type: str = "application/octet-stream"
    created_at: datetime = Field(default_factory=_utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)
    version: str = "phase2-v1"
    description: str | None = None

    @field_validator("producer_role", mode="before")
    @classmethod
    def _normalize_role(cls, value: Any) -> Any:
        if isinstance(value, AgentRole):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            try:
                return AgentRole(normalized)
            except ValueError:
                return normalized
        return value

    @field_validator("created_at", mode="after")
    @classmethod
    def _normalize_created_at(cls, value: datetime) -> datetime:
        return _normalize_datetime(value)

    @model_validator(mode="after")
    def _sync_legacy_fields(self) -> Self:
        if self.artifact_id is None:
            self.artifact_id = f"{self.run_id}:{self.kind.value}:{self.relative_path}"
        return self

    @property
    def path(self) -> str:
        return self.relative_path

    @path.setter
    def path(self, value: str) -> None:
        self.relative_path = value

    @property
    def source_role(self) -> str:
        if isinstance(self.producer_role, AgentRole):
            return self.producer_role.value
        return str(self.producer_role)

    @source_role.setter
    def source_role(self, value: str) -> None:
        self.producer_role = value

    @property
    def checksum_sha256(self) -> str | None:
        return self.checksum

    @checksum_sha256.setter
    def checksum_sha256(self, value: str | None) -> None:
        self.checksum = value

    @property
    def bytes_size(self) -> int | None:
        return self.size_bytes

    @bytes_size.setter
    def bytes_size(self, value: int | None) -> None:
        self.size_bytes = value


class Finding(ContractModel):
    """
    Canonical validation/verification/evaluation finding.

    `contract_version` is the migration hook; unknown fields are preserved to support
    forward-compatible replay payloads.
    """

    contract_version: str = "finding@0.2.0"
    finding_id: str | None = None
    run_id: str = "unknown"
    severity: FindingSeverity
    category: str = Field(validation_alias=AliasChoices("category", "code"))
    message: str
    evidence_refs: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("evidence_refs", "path"),
    )
    remediation_hint: str | None = Field(
        default=None,
        validation_alias=AliasChoices("remediation_hint", "hint"),
    )
    stage: str | None = None
    role: str | None = None
    attempt_index: int | None = None
    timestamp: datetime | None = Field(
        default=None,
        validation_alias=AliasChoices("timestamp", "occurred_at", "created_at"),
    )
    source: str = "contract"

    @field_validator("evidence_refs", mode="before")
    @classmethod
    def _normalize_evidence_refs(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [str(item) for item in value]
        raise TypeError("evidence_refs must be a string or list of strings")

    @model_validator(mode="after")
    def _sync_legacy_fields(self) -> Self:
        if self.finding_id is None:
            self.finding_id = f"{self.run_id}:{self.severity.value}:{self.category}"
        if self.stage is not None:
            normalized_stage = str(self.stage).strip().lower()
            self.stage = normalized_stage or None
        if self.role is not None:
            normalized_role = str(self.role).strip().lower()
            self.role = normalized_role or None
        if self.stage is None and self.role is not None:
            self.stage = self.role
        if self.attempt_index is not None and self.attempt_index < 0:
            raise ValueError("attempt_index must be >= 0 when provided")
        if self.timestamp is not None:
            self.timestamp = _normalize_datetime(self.timestamp)
        return self

    @property
    def code(self) -> str:
        return self.category

    @code.setter
    def code(self, value: str) -> None:
        self.category = value

    @property
    def path(self) -> str:
        if not self.evidence_refs:
            return ""
        return self.evidence_refs[0]

    @path.setter
    def path(self, value: str) -> None:
        self.evidence_refs = [value]

    @property
    def hint(self) -> str | None:
        return self.remediation_hint

    @hint.setter
    def hint(self, value: str | None) -> None:
        self.remediation_hint = value


class RoleStep(ContractModel):
    """
    Canonical single role execution attempt.

    `contract_version` is the migration hook; this model accepts legacy fields so
    older persisted runs can still be replayed without dedicated migrations.
    """

    contract_version: str = "role_step@0.2.0"
    step_id: str | None = None
    run_id: str = "unknown"
    role: AgentRole
    attempt_index: int = 0
    status: RoleStepStatus = RoleStepStatus.SUCCESS
    started_at: datetime | None = None
    ended_at: datetime | None = None
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_ref: dict[str, Any] | str | None = None
    error: dict[str, Any] | None = None

    summary: str = ""
    artifacts: list[Artifact] = Field(default_factory=list)
    handoff_to: str | None = None
    log: str | None = None
    attempt_count: int = 1
    duration_ms: float = 0.0

    @field_validator("role", mode="before")
    @classmethod
    def _normalize_role(cls, value: Any) -> Any:
        if isinstance(value, AgentRole):
            return value
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("status", mode="before")
    @classmethod
    def _normalize_status(cls, value: Any) -> Any:
        if isinstance(value, RoleStepStatus):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            legacy_map = {
                "completed": RoleStepStatus.SUCCESS.value,
                "succeeded": RoleStepStatus.SUCCESS.value,
                "success": RoleStepStatus.SUCCESS.value,
                "failed": RoleStepStatus.FAILED.value,
                "halted": RoleStepStatus.HALTED.value,
            }
            return legacy_map.get(normalized, normalized)
        return value

    @field_validator("started_at", "ended_at", mode="after")
    @classmethod
    def _normalize_step_timestamps(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _normalize_datetime(value)

    @field_validator("input_summary", mode="before")
    @classmethod
    def _normalize_input_summary(cls, value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        if isinstance(value, Mapping):
            return dict(value)
        raise TypeError("input_summary must be a mapping")

    @model_validator(mode="after")
    def _sync_legacy_fields(self) -> Self:
        if self.attempt_count < 1:
            raise ValueError("attempt_count must be >= 1")
        if self.attempt_index < 0:
            raise ValueError("attempt_index must be >= 0")
        if self.attempt_index == 0 and self.attempt_count > 1:
            self.attempt_index = self.attempt_count - 1
        self.attempt_count = self.attempt_index + 1

        if not self.input_summary and self.summary:
            self.input_summary = {"summary": self.summary}
        if not self.summary and self.input_summary:
            summary_value = self.input_summary.get("summary")
            if summary_value is not None:
                self.summary = str(summary_value)

        if self.output_ref is None and self.artifacts:
            self.output_ref = {
                "artifact_ids": [artifact.artifact_id for artifact in self.artifacts],
                "relative_paths": [
                    artifact.relative_path for artifact in self.artifacts
                ],
            }

        if self.step_id is None:
            self.step_id = f"{self.run_id}:{self.role.value}:{self.attempt_index}"

        if (
            self.started_at is not None
            and self.ended_at is not None
            and self.ended_at < self.started_at
        ):
            raise ValueError("ended_at must be greater than or equal to started_at")
        return self


class Report(ContractModel):
    """
    Canonical report base contract (extensible by report_type + details payload).

    `contract_version` is the migration hook; unknown fields are accepted for
    forward-compatible report extensions across verification/evaluation layers.
    """

    contract_version: str = "report@0.2.0"
    report_id: str | None = None
    run_id: str = "unknown"
    report_type: ReportType = ReportType.RUNTIME
    generated_at: datetime = Field(default_factory=_utc_now)
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("report_type", mode="before")
    @classmethod
    def _normalize_report_type(cls, value: Any) -> Any:
        if isinstance(value, ReportType):
            return value
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("generated_at", mode="after")
    @classmethod
    def _normalize_generated_at(cls, value: datetime) -> datetime:
        return _normalize_datetime(value)

    @model_validator(mode="after")
    def _sync_report_fields(self) -> Self:
        if self.report_id is None:
            self.report_id = f"{self.run_id}:{self.report_type.value}"
        if not self.summary:
            self.summary = f"{self.report_type.value} report"
        return self


class VerificationReport(Report):
    contract_version: str = "verification_report@0.2.0"
    report_type: ReportType = ReportType.VERIFICATION
    findings: list[Finding] = Field(default_factory=list)
    error_count: int = 0
    warning_count: int = 0
    info_count: int = 0
    passed: bool = False
    summary: str = "verification report"

    @model_validator(mode="after")
    def _sync_legacy_report_fields(self) -> Self:
        raw_findings = self.details.get("findings", [])
        if not self.findings and isinstance(raw_findings, list):
            self.findings = [Finding.model_validate(item) for item in raw_findings]

        self.error_count = sum(
            1 for finding in self.findings if finding.severity == FindingSeverity.ERROR
        )
        self.warning_count = sum(
            1
            for finding in self.findings
            if finding.severity == FindingSeverity.WARNING
        )
        self.info_count = sum(
            1 for finding in self.findings if finding.severity == FindingSeverity.INFO
        )
        self.passed = self.error_count == 0
        self.summary = (
            f"verification findings: errors={self.error_count}, "
            f"warnings={self.warning_count}, info={self.info_count}"
        )
        self.details = {
            "findings": [finding.to_canonical_dict() for finding in self.findings],
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "info_count": self.info_count,
            "passed": self.passed,
        }
        return self


class EvaluationReport(Report):
    contract_version: str = "evaluation_report@0.2.0"
    report_type: ReportType = ReportType.EVALUATION
    scorecard: dict[str, float] = Field(default_factory=dict)
    passed: bool = False
    gate_results: dict[str, bool] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    summary: str = "evaluation report"

    @model_validator(mode="after")
    def _sync_legacy_report_fields(self) -> Self:
        if not self.scorecard and isinstance(self.details.get("scorecard"), Mapping):
            self.scorecard = {
                str(key): float(value)
                for key, value in dict(self.details["scorecard"]).items()
            }
        if not self.gate_results and isinstance(
            self.details.get("gate_results"), Mapping
        ):
            self.gate_results = {
                str(key): bool(value)
                for key, value in dict(self.details["gate_results"]).items()
            }
        if not self.notes and isinstance(self.details.get("notes"), list):
            self.notes = [str(note) for note in self.details["notes"]]
        if "passed" in self.details and not self.passed:
            self.passed = bool(self.details["passed"])

        self.details = {
            "scorecard": self.scorecard,
            "passed": self.passed,
            "gate_results": self.gate_results,
            "notes": self.notes,
        }
        self.summary = (
            f"evaluation passed={self.passed}, "
            f"task_success={self.scorecard.get('task_success', 0.0):.3f}"
        )
        return self


def _coerce_report_payload(report: Any) -> Report:
    if isinstance(report, VerificationReport | EvaluationReport | Report):
        return report
    if not isinstance(report, Mapping):
        raise TypeError("reports entries must be report objects or mappings")
    payload = dict(report)
    report_type = str(payload.get("report_type", ReportType.RUNTIME.value)).lower()
    if report_type == ReportType.VERIFICATION.value:
        return VerificationReport.model_validate(payload)
    if report_type == ReportType.EVALUATION.value:
        return EvaluationReport.model_validate(payload)
    return Report.model_validate(payload)


class RunContract(ContractModel):
    """
    Canonical run contract shared by API, runtime, verifier, and evaluator layers.

    `contract_version` is the migration hook; unknown fields are accepted to keep
    deserialization forward-compatible while preserving replay payloads.
    """

    contract_version: str = "run_contract@0.2.0"
    run_id: str
    created_at: datetime
    updated_at: datetime
    status: RunStatus = RunStatus.DRAFT
    cv_spec_version: str = Field(
        default="unknown",
        validation_alias=AliasChoices("cv_spec_version", "spec_version"),
    )
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    steps: list[RoleStep] = Field(
        default_factory=list,
        validation_alias=AliasChoices("steps", "role_progression"),
    )
    artifacts: list[Artifact] = Field(default_factory=list)
    reports: list[Report] = Field(default_factory=list)
    halt_reason: HaltReason | str | None = None

    task_id: str = "unknown"
    validation_findings: list[Finding] = Field(default_factory=list)
    verification_report: VerificationReport | None = None
    evaluation_report: EvaluationReport | None = None
    logs: list[str] = Field(default_factory=list)
    error_message: str | None = None

    @field_validator("created_at", "updated_at", mode="after")
    @classmethod
    def _normalize_run_timestamps(cls, value: datetime) -> datetime:
        return _normalize_datetime(value)

    @field_validator("status", mode="before")
    @classmethod
    def _normalize_status(cls, value: Any) -> Any:
        if isinstance(value, RunStatus):
            return value
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("reports", mode="before")
    @classmethod
    def _normalize_reports(cls, value: Any) -> list[Report]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise TypeError("reports must be a list")
        return [_coerce_report_payload(report) for report in value]

    @model_validator(mode="after")
    def _sync_run_contract_fields(self) -> Self:
        # AI-ANCHOR: core-contracts: synchronize canonical and legacy report layouts.
        if not self.reports:
            if self.verification_report is not None:
                self.reports.append(self.verification_report)
            if self.evaluation_report is not None:
                self.reports.append(self.evaluation_report)

        if self.verification_report is None:
            for report in self.reports:
                if report.report_type == ReportType.VERIFICATION:
                    self.verification_report = VerificationReport.model_validate(
                        report.to_canonical_dict()
                    )
                    break

        if self.evaluation_report is None:
            for report in self.reports:
                if report.report_type == ReportType.EVALUATION:
                    self.evaluation_report = EvaluationReport.model_validate(
                        report.to_canonical_dict()
                    )
                    break

        for step in self.steps:
            if step.run_id == "unknown":
                step.run_id = self.run_id

        for artifact in self.artifacts:
            if artifact.run_id == "unknown":
                artifact.run_id = self.run_id

        for finding in self.validation_findings:
            if finding.run_id == "unknown":
                finding.run_id = self.run_id

        for report in self.reports:
            if report.run_id == "unknown":
                report.run_id = self.run_id

        if self.halt_reason is None and self.error_message:
            self.halt_reason = self.error_message
        if self.error_message is None and self.halt_reason is not None:
            self.error_message = str(self.halt_reason)

        if self.updated_at < self.created_at:
            self.updated_at = self.created_at
        return self

    @computed_field
    @property
    def spec_version(self) -> str:
        return self.cv_spec_version

    @spec_version.setter
    def spec_version(self, value: str) -> None:
        self.cv_spec_version = value

    @computed_field
    @property
    def role_progression(self) -> list[RoleStep]:
        return self.steps

    @role_progression.setter
    def role_progression(self, value: list[RoleStep]) -> None:
        self.steps = value


ArtifactPointer = Artifact
FindingContract = Finding
RoleExecutionStep = RoleStep
