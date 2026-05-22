from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from spec2vision_agent_kit.handoff import HandoffPayload
from spec2vision_agent_runtime.llm import (
    LLMClient,
    LLMClientError,
    llm_retry_summary_from_call_record,
)
from spec2vision_agent_runtime.roles.base import (
    GenerationFailure,
    LLMCallFailure,
    RoleResult,
    bounded_log,
    exception_to_finding,
    llm_call_failure_from_client_error,
    write_json_artifact,
    write_llm_transcript_artifact,
    write_text_artifact,
)
from spec2vision_core.contracts import Finding
from spec2vision_core.enums import FindingSeverity

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
POINT_CLOUD_SUFFIXES = {".bin", ".pcd", ".ply", ".npy", ".npz", ".las", ".laz"}


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def _bool_env(name: str, *, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_dataset_path(
    dataset: Mapping[str, Any], data_root: Mapping[str, Any]
) -> Path | None:
    candidate = (
        dataset.get("path")
        or dataset.get("root")
        or data_root.get("path")
        or data_root.get("root")
    )
    if candidate is None:
        return None
    return Path(str(candidate)).expanduser().resolve()


def _list_files_with_suffixes(path: Path, suffixes: set[str]) -> list[Path]:
    return sorted(
        entry
        for entry in path.rglob("*")
        if entry.is_file() and entry.suffix.lower() in suffixes
    )


def _list_image_files(path: Path) -> list[Path]:
    return _list_files_with_suffixes(path, IMAGE_SUFFIXES)


def _list_video_files(path: Path) -> list[Path]:
    return _list_files_with_suffixes(path, VIDEO_SUFFIXES)


def _list_point_cloud_files(path: Path) -> list[Path]:
    return _list_files_with_suffixes(path, POINT_CLOUD_SUFFIXES)


def _normalized_modalities(data_root: Mapping[str, Any]) -> list[str]:
    modalities = []
    for item in _as_str_list(data_root.get("modalities")):
        normalized = item.strip().lower()
        if normalized:
            modalities.append(normalized)
    return modalities


def _sample_description(modalities: list[str]) -> str:
    if "point-cloud" in modalities:
        return "point-cloud samples"
    if "video" in modalities and "image" not in modalities:
        return "video clips or frame images"
    return "image files"


def _list_modality_samples(path: Path, modalities: list[str]) -> list[Path]:
    # AI-ANCHOR: runtime-role-data-validator-modality-samples: dataset
    # reachability checks must follow declared modalities so point-cloud and
    # clip-oriented tasks are not rejected by image-only assumptions.
    samples: list[Path] = []
    seen: set[Path] = set()

    def _extend(entries: list[Path]) -> None:
        for entry in entries:
            if entry in seen:
                continue
            seen.add(entry)
            samples.append(entry)

    if not modalities or "image" in modalities:
        _extend(_list_image_files(path))
    if "video" in modalities:
        _extend(_list_video_files(path))
        _extend(_list_image_files(path))
    if "point-cloud" in modalities:
        _extend(_list_point_cloud_files(path))
    return sorted(samples)


def _detect_format(path: Path) -> str:
    if (path / "annotations.json").exists():
        return "coco"
    if _list_point_cloud_files(path):
        return "pointcloud"
    if _list_video_files(path):
        return "video_clips"
    class_dirs = [item for item in path.iterdir() if item.is_dir()]
    if class_dirs:
        has_class_images = any(_list_image_files(class_dir) for class_dir in class_dirs)
        if has_class_images:
            return "imagefolder"
        if any(item.name.lower() in {"frames", "clips"} for item in class_dirs):
            if _list_image_files(path):
                return "video_frames"
    if _list_image_files(path):
        return "flat_images"
    return "unknown"


def _imagefolder_label_stats(path: Path) -> dict[str, int]:
    stats: dict[str, int] = {}
    for class_dir in sorted(item for item in path.iterdir() if item.is_dir()):
        stats[class_dir.name] = len(_list_image_files(class_dir))
    return stats


def _findings_markdown(findings: list[Finding]) -> str:
    if not findings:
        return "# Data Validator Warnings\n\nNo warnings or errors detected.\n"
    lines = ["# Data Validator Warnings", ""]
    for finding in findings:
        level = finding.severity.value.upper()
        lines.append(f"- [{level}] {finding.category}: {finding.message}")
        if finding.evidence_refs:
            lines.append(f"  - evidence: {', '.join(finding.evidence_refs)}")
        if finding.remediation_hint:
            lines.append(f"  - remediation: {finding.remediation_hint}")
    lines.append("")
    return "\n".join(lines)


def _schema_findings(
    *,
    run_id: str,
    datasets: list[Mapping[str, Any]],
    seen_splits: set[str],
) -> list[Finding]:
    findings: list[Finding] = []
    if "train" not in seen_splits:
        findings.append(
            Finding(
                run_id=run_id,
                severity=FindingSeverity.ERROR,
                category="DATASET_LAYOUT_INVALID",
                message="required train split is missing from data.datasets",
                evidence_refs=["spec.data.datasets"],
                remediation_hint="Add at least one dataset entry with split=train.",
                source="data_validator",
            )
        )
    if "val" not in seen_splits:
        findings.append(
            Finding(
                run_id=run_id,
                severity=FindingSeverity.WARNING,
                category="DATASET_LAYOUT_INVALID",
                message="validation split is missing from data.datasets",
                evidence_refs=["spec.data.datasets"],
                remediation_hint="Add a validation split for deterministic evaluation.",
                source="data_validator",
            )
        )

    for index, dataset in enumerate(datasets):
        if "annotation_type" not in dataset:
            findings.append(
                Finding(
                    run_id=run_id,
                    severity=FindingSeverity.WARNING,
                    category="SPEC_REQUIRED_FIELD_MISSING",
                    message="dataset entry missing annotation_type",
                    evidence_refs=[f"spec.data.datasets[{index}]"],
                    remediation_hint="Set annotation_type explicitly to clarify label schema.",
                    source="data_validator",
                )
            )
        if "dataset_id" not in dataset:
            findings.append(
                Finding(
                    run_id=run_id,
                    severity=FindingSeverity.WARNING,
                    category="SPEC_REQUIRED_FIELD_MISSING",
                    message="dataset entry missing dataset_id",
                    evidence_refs=[f"spec.data.datasets[{index}]"],
                    remediation_hint="Declare dataset_id so pinned datasets can be reproduced deterministically.",
                    source="data_validator",
                )
            )
    return findings


def _expected_layout_findings(
    *,
    run_id: str,
    dataset_index: int,
    dataset_path: Path,
    expected_layout: Mapping[str, Any],
) -> list[Finding]:
    # AI-ANCHOR: runtime-role-data-validator: enforce declared expected dataset layout for pinned paper-task reproducibility.
    findings: list[Finding] = []
    required_dirs = _as_str_list(expected_layout.get("required_dirs"))
    required_files = _as_str_list(expected_layout.get("required_files"))
    for relative_dir in required_dirs:
        candidate = dataset_path / relative_dir
        if candidate.is_dir():
            continue
        findings.append(
            Finding(
                run_id=run_id,
                severity=FindingSeverity.ERROR,
                category="DATASET_LAYOUT_INVALID",
                message=f"required dataset directory is missing: {relative_dir}",
                evidence_refs=[f"spec.data.datasets[{dataset_index}].expected_layout"],
                remediation_hint="Run pinned dataset preparation to materialize expected layout.",
                source="data_validator",
            )
        )
    for relative_file in required_files:
        candidate = dataset_path / relative_file
        if candidate.is_file():
            continue
        findings.append(
            Finding(
                run_id=run_id,
                severity=FindingSeverity.ERROR,
                category="DATASET_LAYOUT_INVALID",
                message=f"required dataset file is missing: {relative_file}",
                evidence_refs=[f"spec.data.datasets[{dataset_index}].expected_layout"],
                remediation_hint="Run pinned dataset preparation to materialize expected layout.",
                source="data_validator",
            )
        )
    return findings


def _summary_messages(
    *,
    prompt: str,
    report_payload: Mapping[str, Any],
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are the Spec2Vision data validator assistant.\n"
                "Summarize deterministic dataset validation risks in markdown.\n"
                "Do not invent checks beyond the provided report payload."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{prompt}\n\n"
                "Dataset report payload:\n"
                f"{json.dumps(report_payload, ensure_ascii=True, sort_keys=True, indent=2)}"
            ),
        },
    ]


# AI-ANCHOR: runtime-role: data validator remains deterministic while supporting optional llm risk summarization.
class DataValidatorRole:
    def __init__(
        self,
        *,
        llm_client: LLMClient | None = None,
        enable_llm_summary: bool | None = None,
    ) -> None:
        self._llm: LLMClient = llm_client or LLMClient()
        self._enable_llm_summary = (
            _bool_env("DATA_VALIDATOR_LLM_SUMMARY", default=False)
            if enable_llm_summary is None
            else bool(enable_llm_summary)
        )

    def execute(
        self,
        *,
        run_id: str,
        task_id: str,
        normalized_spec: Mapping[str, Any],
        artifact_root: Path,
        context: str,
        attempt_index: int,
        max_retries: int,
        spec_version: str,
        prompt: str,
        context_keys: tuple[str, ...],
        round_index: int,
        incoming_handoff: HandoffPayload | None,
    ) -> RoleResult:
        del (
            context,
            max_retries,
            spec_version,
            context_keys,
            round_index,
            incoming_handoff,
        )
        findings: list[Finding] = []
        llm_call_count = 0
        llm_latency_ms = 0.0
        llm_prompt_tokens = 0
        llm_completion_tokens = 0
        llm_total_tokens = 0
        llm_tokens_estimated = False
        llm_retry_summary = llm_retry_summary_from_call_record({})
        llm_artifacts: list[str] = []
        try:
            data = _as_mapping(normalized_spec.get("data"))
            modalities = _normalized_modalities(data)
            datasets_raw = data.get("datasets")
            datasets = (
                [item for item in datasets_raw if isinstance(item, Mapping)]
                if isinstance(datasets_raw, list)
                else []
            )
            sample_entries: list[dict[str, str]] = []
            dataset_rows: list[dict[str, Any]] = []
            seen_splits: set[str] = set()

            for index, dataset in enumerate(datasets):
                split = (
                    str(dataset.get("split", "unknown")).strip().lower() or "unknown"
                )
                seen_splits.add(split)
                dataset_path = _resolve_dataset_path(dataset, data)
                if dataset_path is None:
                    findings.append(
                        Finding(
                            run_id=run_id,
                            severity=FindingSeverity.ERROR,
                            category="DATASET_MISSING",
                            message="dataset entry missing path/root reference",
                            evidence_refs=[f"spec.data.datasets[{index}]"],
                            remediation_hint="Set dataset path or root in the spec.",
                            source="data_validator",
                        )
                    )
                    dataset_rows.append(
                        {
                            "index": index,
                            "split": split,
                            "path": None,
                            "reachable": False,
                            "format": "unknown",
                            "image_count": 0,
                            "sample_count": 0,
                            "label_stats": {},
                            "schema_results": {
                                "status": "error",
                                "reason": "missing path",
                            },
                        }
                    )
                    continue

                if not dataset_path.exists():
                    findings.append(
                        Finding(
                            run_id=run_id,
                            severity=FindingSeverity.ERROR,
                            category="DATASET_MISSING",
                            message="dataset path does not exist",
                            evidence_refs=[str(dataset_path)],
                            remediation_hint="Create the dataset path or fix spec.data.datasets path.",
                            source="data_validator",
                        )
                    )
                    dataset_rows.append(
                        {
                            "index": index,
                            "split": split,
                            "path": str(dataset_path),
                            "reachable": False,
                            "format": "unknown",
                            "image_count": 0,
                            "sample_count": 0,
                            "label_stats": {},
                            "schema_results": {
                                "status": "error",
                                "reason": "path missing",
                            },
                        }
                    )
                    continue

                fmt = _detect_format(dataset_path)
                image_files = _list_image_files(dataset_path)
                sample_files = _list_modality_samples(dataset_path, modalities)
                if not sample_files:
                    findings.append(
                        Finding(
                            run_id=run_id,
                            severity=FindingSeverity.ERROR,
                            category="DATASET_LAYOUT_INVALID",
                            message=(
                                "dataset path contains no "
                                f"{_sample_description(modalities)}"
                            ),
                            evidence_refs=[str(dataset_path)],
                            remediation_hint=(
                                "Add modality-compatible sample files or correct dataset path."
                            ),
                            source="data_validator",
                        )
                    )
                expected_layout = _as_mapping(dataset.get("expected_layout"))
                findings.extend(
                    _expected_layout_findings(
                        run_id=run_id,
                        dataset_index=index,
                        dataset_path=dataset_path,
                        expected_layout=expected_layout,
                    )
                )

                label_stats: dict[str, int] = {}
                if fmt == "imagefolder":
                    label_stats = _imagefolder_label_stats(dataset_path)
                    if not label_stats:
                        findings.append(
                            Finding(
                                run_id=run_id,
                                severity=FindingSeverity.WARNING,
                                category="DATASET_LAYOUT_INVALID",
                                message="imagefolder format detected but class directories are empty",
                                evidence_refs=[str(dataset_path)],
                                remediation_hint="Populate class subfolders with labeled samples.",
                                source="data_validator",
                            )
                        )
                elif fmt == "unknown":
                    findings.append(
                        Finding(
                            run_id=run_id,
                            severity=FindingSeverity.WARNING,
                            category="DATASET_LAYOUT_INVALID",
                            message="unable to detect dataset format",
                            evidence_refs=[str(dataset_path)],
                            remediation_hint="Use structured dataset layout or provide annotations.",
                            source="data_validator",
                        )
                    )

                for sample in sample_files[:20]:
                    sample_entries.append(
                        {"split": split, "path": str(sample.resolve())}
                    )

                dataset_rows.append(
                    {
                        "index": index,
                        "split": split,
                        "path": str(dataset_path),
                        "reachable": True,
                        "format": fmt,
                        "image_count": len(image_files),
                        "sample_count": len(sample_files),
                        "label_stats": label_stats,
                        "schema_results": {
                            "status": "ok" if sample_files else "error",
                            "notes": (
                                []
                                if sample_files
                                else [f"no {_sample_description(modalities)} found"]
                            ),
                        },
                    }
                )

            findings.extend(
                _schema_findings(
                    run_id=run_id, datasets=datasets, seen_splits=seen_splits
                )
            )
            error_count = sum(
                1 for item in findings if item.severity == FindingSeverity.ERROR
            )
            warning_count = sum(
                1 for item in findings if item.severity == FindingSeverity.WARNING
            )

            report_payload = {
                "task_id": task_id,
                "dataset_count": len(datasets),
                "detected_splits": sorted(seen_splits),
                "missing_splits": [
                    split for split in ("train", "val") if split not in seen_splits
                ],
                "datasets": dataset_rows,
                "schema_results": {
                    "error_count": error_count,
                    "warning_count": warning_count,
                },
            }
            report_path = write_json_artifact(
                artifact_root,
                "data_validator/dataset_report.json",
                report_payload,
            )
            sample_lines = "\n".join(
                json.dumps(entry, ensure_ascii=True, sort_keys=True)
                for entry in sample_entries
            )
            sample_index_path = write_text_artifact(
                artifact_root,
                "data_validator/sample_index.jsonl",
                f"{sample_lines}\n" if sample_lines else "",
            )
            warnings_path = write_text_artifact(
                artifact_root,
                "data_validator/warnings.md",
                _findings_markdown(findings),
            )
            artifacts = [report_path, sample_index_path, warnings_path]

            if self._enable_llm_summary:
                try:
                    llm_response = self._llm.complete(
                        messages=_summary_messages(
                            prompt=prompt,
                            report_payload=report_payload,
                        ),
                        metadata={
                            "role": "data_validator",
                            "run_id": run_id,
                            "task_id": task_id,
                            "attempt_index": attempt_index,
                        },
                    )
                    llm_call_count = 1
                    llm_latency_ms = llm_response.latency_ms
                    llm_prompt_tokens = llm_response.usage.prompt_tokens
                    llm_completion_tokens = llm_response.usage.completion_tokens
                    llm_total_tokens = llm_response.usage.total_tokens
                    llm_tokens_estimated = llm_response.usage.estimated
                    llm_retry_summary = llm_retry_summary_from_call_record(
                        llm_response.call_record
                    )
                    transcript_path = write_llm_transcript_artifact(
                        artifact_root,
                        role="data_validator",
                        attempt_index=attempt_index,
                        call_index=1,
                        call_record=llm_response.call_record,
                    )
                    summary_path = write_text_artifact(
                        artifact_root,
                        "data_validator/llm_risk_summary.md",
                        (
                            llm_response.text.strip()
                            if llm_response.text.strip()
                            else "# Data Validator LLM Summary\n\nNo additional risk summary provided.\n"
                        ),
                    )
                    llm_artifacts.extend([transcript_path, summary_path])
                    artifacts.extend([transcript_path, summary_path])
                except LLMClientError as exc:
                    wrapped = llm_call_failure_from_client_error(
                        role="data_validator",
                        artifact_root=artifact_root,
                        attempt_index=attempt_index,
                        call_index=1,
                        exc=exc,
                    )
                    llm_retry_summary = llm_retry_summary_from_call_record(
                        exc.call_record
                    )
                    if wrapped.artifacts:
                        llm_artifacts.extend(list(wrapped.artifacts))
                        artifacts.extend(list(wrapped.artifacts))
                    findings.append(
                        Finding(
                            run_id=run_id,
                            severity=FindingSeverity.WARNING,
                            category="LLM_CALL_FAILED",
                            message=str(wrapped),
                            evidence_refs=[report_path],
                            remediation_hint=(
                                "Retry with a configured LLM provider or disable "
                                "DATA_VALIDATOR_LLM_SUMMARY."
                            ),
                            source="data_validator",
                        )
                    )
                    warnings_path = write_text_artifact(
                        artifact_root,
                        "data_validator/warnings.md",
                        _findings_markdown(findings),
                    )
                    artifacts[2] = warnings_path

            status = "failed" if error_count > 0 else "success"
            return RoleResult(
                role="data_validator",
                summary=f"Validated dataset layout for {task_id} ({len(datasets)} dataset entries).",
                status=status,
                attempt_index=attempt_index,
                attempt_count=attempt_index + 1,
                started_at=None,
                ended_at=None,
                duration_ms=0.0,
                log=(
                    "data validator detected blocking dataset issues"
                    if error_count > 0
                    else "data validator completed dataset checks"
                ),
                handoff_to=None,
                artifacts=tuple(artifacts),
                contract_outputs=("data_validation_report",),
                notes=("validated dataset paths, splits, and schema assumptions",),
                metadata={
                    "findings": findings,
                    "llm_call_count": llm_call_count,
                    "llm_latency_ms": llm_latency_ms,
                    "llm_prompt_tokens": llm_prompt_tokens,
                    "llm_completion_tokens": llm_completion_tokens,
                    "llm_total_tokens": llm_total_tokens,
                    "llm_tokens_estimated": llm_tokens_estimated,
                    **llm_retry_summary,
                    "llm_transcripts": llm_artifacts,
                },
            )
        except Exception as exc:  # noqa: BLE001
            wrapped = GenerationFailure(f"data validator failed unexpectedly: {exc}")
            finding = exception_to_finding(
                wrapped,
                run_id=run_id,
                evidence_refs=["roles/data_validator"],
                source="data_validator",
            )
            warnings_path = write_text_artifact(
                artifact_root,
                "data_validator/warnings.md",
                _findings_markdown([finding]),
            )
            return RoleResult(
                role="data_validator",
                summary=f"Data validation failed for {task_id}.",
                status="failed",
                attempt_index=attempt_index,
                attempt_count=attempt_index + 1,
                started_at=None,
                ended_at=None,
                duration_ms=0.0,
                log=bounded_log(str(wrapped), max_chars=2000),
                handoff_to=None,
                artifacts=(warnings_path,),
                contract_outputs=(),
                notes=("data validation runtime failure",),
                metadata={"findings": [finding]},
            )
