from __future__ import annotations

import json
from pathlib import Path

from spec2vision_agent_runtime import DeterministicMockLLMClient
from spec2vision_api.services.orchestration_service import OrchestrationService


def _valid_spec_payload() -> dict[str, object]:
    return {
        "version": "cv-spec/v0.1",
        "task": {
            "id": "task-llm-001",
            "title": "LLM Pipeline Test",
            "objective": "Generate cv pipeline with llm roles",
            "type": "detection",
        },
        "domain": {
            "vertical": "industrial-inspection",
            "constraints": ["real-time operation"],
            "assumptions": ["stable camera"],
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


def _valid_spec_payload_with_dataset_roots(tmp_path: Path) -> dict[str, object]:
    spec = _valid_spec_payload()
    train_root = tmp_path / "datasets" / "train"
    val_root = tmp_path / "datasets" / "val"
    train_root.mkdir(parents=True, exist_ok=True)
    val_root.mkdir(parents=True, exist_ok=True)
    (train_root / "sample.jpg").write_bytes(b"train")
    (val_root / "sample.jpg").write_bytes(b"val")

    data = spec.get("data")
    if isinstance(data, dict):
        datasets = data.get("datasets")
        if isinstance(datasets, list):
            for dataset in datasets:
                if not isinstance(dataset, dict):
                    continue
                split = str(dataset.get("split", "")).strip().lower()
                if split == "train":
                    dataset["root"] = str(train_root)
                elif split in {"val", "validation"}:
                    dataset["root"] = str(val_root)
    return spec


def test_llm_roles_persist_transcripts_and_failure_summary(tmp_path: Path) -> None:
    llm_client = DeterministicMockLLMClient()
    service = OrchestrationService(
        db_path=tmp_path / "run_store.sqlite3",
        artifact_root=tmp_path / "artifacts",
        llm_client=llm_client,
    )
    service.reset()
    run = service.create_run(
        task_id="task-llm-001",
        spec=_valid_spec_payload_with_dataset_roots(tmp_path),
        spec_text=None,
        source_format="auto",
        dry_run=False,
    )
    assert run.status.value == "completed"

    run_dir = tmp_path / "artifacts" / "runs" / run.run_id
    assert (run_dir / "failure_summary.json").exists()
    assert (run_dir / "failure_summary.md").exists()
    run_outcome_path = run_dir / "run_outcome.json"
    assert run_outcome_path.exists()
    run_outcome = json.loads(run_outcome_path.read_text(encoding="utf-8"))
    semantic_eval_path = run_dir / "semantic_eval.json"
    assert semantic_eval_path.exists()
    semantic_eval = json.loads(semantic_eval_path.read_text(encoding="utf-8"))
    for key in (
        "artifact_complete",
        "required_generator_artifacts_present",
        "required_tester_artifacts_present",
        "generator_static_preflight_enabled",
        "generator_static_checks_ran",
        "generator_importable",
        "tests_generated",
        "tests_executed",
        "tests_passed",
        "pipeline_runnable",
        "structural_repair_triggered",
        "structural_repair_attempt_count",
        "structural_repair_resolved_fatal_findings",
        "repair_blocked_by_disabled_setting",
        "generator_retry_count",
        "role_retry_count",
        "spec_constraints_heuristically_satisfied",
        "dominant_failure_code",
        "dominant_stage",
        "dominant_diagnostic_code",
        "dominant_diagnostic_stage",
        "task_semantically_aligned",
        "semantic_alignment_available",
        "semantic_alignment_status",
    ):
        assert key in run_outcome
    assert semantic_eval["task_id"] == "task-llm-001"
    assert semantic_eval["anchor_source"] == "normalized_cv_spec"
    assert semantic_eval["text_source_kind"] in {
        "generator_workspace",
        "none",
    }
    assert run_outcome["semantic_alignment_status"] == semantic_eval["status"]
    # AI-ANCHOR: api-runtime-noise-guard: successful deterministic runs should
    # not emit synthetic runtime-execution failures in validation findings.
    assert not any(
        finding.code == "ROLE_EXECUTION_FAILED" for finding in run.validation_findings
    )
    summary_payload = json.loads(
        (run_dir / "failure_summary.json").read_text(encoding="utf-8")
    )
    assert "ROLE_EXECUTION_FAILED" not in summary_payload.get(
        "dominant_finding_codes", []
    )
    assert run_outcome["dominant_failure_code"] is None
    assert run_outcome["dominant_diagnostic_code"] != "ROLE_EXECUTION_FAILED"
    for role in ("architect", "generator", "tester", "critic", "verification_meta"):
        transcript = run_dir / "roles" / role / "llm_calls" / "attempt-00-call-01.json"
        assert transcript.exists()
    called_roles = {
        str(call.get("metadata", {}).get("role", "")) for call in llm_client.calls
    }
    assert {"architect", "generator", "tester", "critic", "verification_meta"}.issubset(
        called_roles
    )
    assert run.validation_findings


def test_run_outcome_remains_artifact_complete_when_static_preflight_is_disabled(
    tmp_path: Path,
) -> None:
    llm_client = DeterministicMockLLMClient()
    service = OrchestrationService(
        db_path=tmp_path / "run_store.sqlite3",
        artifact_root=tmp_path / "artifacts",
        llm_client=llm_client,
    )
    service.reset()
    run = service.create_run(
        task_id="task-llm-static-preflight-ablation",
        spec=_valid_spec_payload_with_dataset_roots(tmp_path),
        spec_text=None,
        source_format="auto",
        dry_run=False,
        condition_label="spec2vision_no_generator_static_preflight",
        mechanism_switches={"generator_static_preflight_enabled": False},
    )

    assert run.status.value == "completed"
    run_outcome = json.loads(
        (tmp_path / "artifacts" / "runs" / run.run_id / "run_outcome.json").read_text(
            encoding="utf-8"
        )
    )
    assert run_outcome["generator_static_preflight_enabled"] is False
    assert run_outcome["generator_static_checks_ran"] is False
    assert run_outcome["artifact_complete"] is True


def test_schema_invalid_output_records_finding_without_coordinator_retry_noise(
    tmp_path: Path,
) -> None:
    llm_client = DeterministicMockLLMClient(
        schema_invalid_first_by_role={"architect": 1}
    )
    service = OrchestrationService(
        db_path=tmp_path / "run_store.sqlite3",
        artifact_root=tmp_path / "artifacts",
        llm_client=llm_client,
    )
    service.reset()
    run = service.create_run(
        task_id="task-llm-retry",
        spec=_valid_spec_payload(),
        spec_text=None,
        source_format="auto",
        dry_run=False,
    )

    architect_step = next(
        step for step in run.role_progression if step.role.value == "architect"
    )
    # AI-ANCHOR: api-schema-recovery-without-coordinator-retry: architect role
    # should recover schema-invalid model text internally without requiring
    # coordinator-level retry attempts.
    assert architect_step.attempt_index == 0
    assert not any(
        finding.code == "ROLE_EXECUTION_FAILED" for finding in run.validation_findings
    )
    run_dir = tmp_path / "artifacts" / "runs" / run.run_id
    assert (run_dir / "failure_summary.json").exists()
    assert (run_dir / "failure_summary.md").exists()


def test_runtime_role_progression_persists_llm_retry_summary(tmp_path: Path) -> None:
    class _RetryDecoratedMockLLM(DeterministicMockLLMClient):
        def complete(self, *, messages, metadata=None):  # noqa: ANN001, ANN202
            response = super().complete(messages=messages, metadata=metadata)
            response.call_record["retry"] = {
                "attempts_used": 2,
                "retry_attempts": 1,
                "retryable": True,
                "retry_exhausted": False,
                "succeeded_after_retry": True,
                "failure_classification": "recovered_after_retry",
                "last_error_type": "URLError",
                "last_error_message_excerpt": "timed out",
                "delay_schedule_seconds": [1.0],
                "attempt_history": [
                    {
                        "attempt_number": 1,
                        "status": "failed",
                        "retryable": True,
                        "error_type": "URLError",
                        "error_message_excerpt": "timed out",
                    },
                    {"attempt_number": 2, "status": "success", "retryable": False},
                ],
            }
            return response

    service = OrchestrationService(
        db_path=tmp_path / "run_store.sqlite3",
        artifact_root=tmp_path / "artifacts",
        llm_client=_RetryDecoratedMockLLM(),
    )
    service.reset()
    run = service.create_run(
        task_id="task-llm-retry-persisted",
        spec=_valid_spec_payload(),
        spec_text=None,
        source_format="auto",
        dry_run=False,
    )

    architect_step = next(
        step for step in run.role_progression if step.role.value == "architect"
    )
    assert architect_step.input_summary["llm_retry_attempts"] == 1
    assert architect_step.input_summary["llm_succeeded_after_retry"] is True
    assert (
        architect_step.input_summary["llm_failure_classification"]
        == "recovered_after_retry"
    )


def test_failure_summary_prefers_terminal_failed_role_findings(tmp_path: Path) -> None:
    llm_client = DeterministicMockLLMClient(
        fail_first_by_role={"generator": 1},
        schema_invalid_first_by_role={"tester": 20},
    )
    service = OrchestrationService(
        db_path=tmp_path / "run_store.sqlite3",
        artifact_root=tmp_path / "artifacts",
        llm_client=llm_client,
    )
    service.reset()
    run = service.create_run(
        task_id="task-llm-terminal-scope",
        spec=_valid_spec_payload_with_dataset_roots(tmp_path),
        spec_text=None,
        source_format="auto",
        dry_run=False,
    )

    run_dir = tmp_path / "artifacts" / "runs" / run.run_id
    summary = json.loads((run_dir / "failure_summary.json").read_text(encoding="utf-8"))
    run_outcome = json.loads((run_dir / "run_outcome.json").read_text(encoding="utf-8"))

    assert summary["classification_scope"] == "terminal_runtime_findings"
    assert summary["dominant_stage"] == "tester"
    assert summary["dominant_finding_codes"][0] == "LLM_OUTPUT_SCHEMA_INVALID"
    assert run_outcome["dominant_stage"] == "tester"
    assert run_outcome["dominant_failure_code"] == "LLM_OUTPUT_SCHEMA_INVALID"
    assert run_outcome["dominant_diagnostic_code"] == "LLM_OUTPUT_SCHEMA_INVALID"


def test_primary_condition_can_disable_critic_as_compact_ablation(
    tmp_path: Path,
) -> None:
    llm_client = DeterministicMockLLMClient()
    service = OrchestrationService(
        db_path=tmp_path / "run_store.sqlite3",
        artifact_root=tmp_path / "artifacts",
        llm_client=llm_client,
    )
    service.reset()
    run = service.create_run(
        task_id="task-llm-no-critic",
        spec=_valid_spec_payload(),
        spec_text=None,
        source_format="auto",
        dry_run=False,
        condition_label="spec2vision_no_critic",
        disabled_roles=["critic"],
    )

    run_dir = tmp_path / "artifacts" / "runs" / run.run_id
    executed_roles = [step.role.value for step in run.role_progression]
    assert "critic" not in executed_roles
    assert "verification_meta" in executed_roles
    assert not (run_dir / "roles" / "critic").exists()
    assert (run_dir / "semantic_eval.json").exists()
    assert json.loads((run_dir / "run_outcome.json").read_text(encoding="utf-8"))[
        "semantic_alignment_status"
    ] in {"aligned", "misaligned", "unavailable"}
    assert run.config_snapshot["condition_label"] == "spec2vision_no_critic"
    assert run.config_snapshot["disabled_roles"] == ["critic"]
    assert "critic" not in run.config_snapshot["planned_roles"]


def test_primary_condition_persists_mechanism_switches_and_wave_metadata(
    tmp_path: Path,
) -> None:
    llm_client = DeterministicMockLLMClient()
    service = OrchestrationService(
        db_path=tmp_path / "run_store.sqlite3",
        artifact_root=tmp_path / "artifacts",
        llm_client=llm_client,
    )
    service.reset()
    run = service.create_run(
        task_id="task-llm-mechanism-switches",
        spec=_valid_spec_payload(),
        spec_text=None,
        source_format="auto",
        dry_run=False,
        condition_label="spec2vision_no_scaffold_no_repair",
        mechanism_switches={
            "compatibility_scaffold_enabled": False,
            "generator_static_preflight_enabled": False,
            "architect_contract_guidance_enabled": False,
            "structural_repair_enabled": False,
            "history_context_enabled": False,
        },
        wave_id="wave-phase2-001",
    )

    assert run.config_snapshot["condition_label"] == "spec2vision_no_scaffold_no_repair"
    assert run.config_snapshot["wave_id"] == "wave-phase2-001"
    switches = run.config_snapshot["mechanism_switches"]
    assert switches["compatibility_scaffold_enabled"] is False
    assert switches["generator_static_preflight_enabled"] is False
    assert switches["architect_contract_guidance_enabled"] is False
    assert switches["structural_repair_enabled"] is False
    assert switches["history_context_enabled"] is False

    run_dir = tmp_path / "artifacts" / "runs" / run.run_id
    experiment_manifest = json.loads(
        (run_dir / "experiment" / "experiment_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    orchestration_variant = experiment_manifest["orchestration_variant"]
    assert (
        orchestration_variant["mechanism_switches"]["compatibility_scaffold_enabled"]
        is False
    )
    assert (
        orchestration_variant["mechanism_switches"][
            "generator_static_preflight_enabled"
        ]
        is False
    )
    assert (
        orchestration_variant["mechanism_switches"][
            "architect_contract_guidance_enabled"
        ]
        is False
    )
    assert (
        orchestration_variant["mechanism_switches"]["structural_repair_enabled"]
        is False
    )
    assert (
        orchestration_variant["mechanism_switches"]["history_context_enabled"] is False
    )
    assert experiment_manifest["experiment_wave"]["wave_id"] == "wave-phase2-001"
