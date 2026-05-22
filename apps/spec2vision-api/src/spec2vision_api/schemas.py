from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from spec2vision_core.contracts import RunContract


# AI-ANCHOR: api: public schema models
class ValidateSpecRequest(BaseModel):
    spec: dict[str, Any] | None = None
    spec_text: str | None = None
    source_format: Literal["auto", "yaml", "json"] = "auto"
    include_normalized: bool = False


class ValidateSpecResponse(BaseModel):
    schema_version: str = "cv-spec/v0.1"
    valid: bool
    findings: list[dict[str, Any]] = Field(default_factory=list)
    normalized_spec: dict[str, Any] | None = None


class CreateRunRequest(BaseModel):
    task_id: str
    spec: dict[str, Any] | None = None
    spec_text: str | None = None
    source_format: Literal["auto", "yaml", "json"] = "auto"
    dry_run: bool = True


class CreateRunResponse(BaseModel):
    run_id: str
    status: str
    has_errors: bool = False


class RunResponse(BaseModel):
    run: RunContract


class RunListResponse(BaseModel):
    runs: list[RunContract] = Field(default_factory=list)


class EvaluationResponse(BaseModel):
    run_id: str
    status: str
    evaluation_report: dict[str, Any] | None = None
