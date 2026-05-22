from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_module():
    module_path = (
        Path(__file__).resolve().parents[1] / "generate_phase2_paper_report.py"
    )
    spec = importlib.util.spec_from_file_location(
        "generate_phase2_paper_report_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def test_ablation_summary_includes_compatibility_scaffold_profile() -> None:
    module = _load_module()
    summary = module._ablation_summary(
        {
            "spec2vision": {},
            "spec2vision_no_compatibility_scaffold": {},
            "spec2vision_no_generator_static_preflight": {},
            "spec2vision_no_architect_contract_guidance": {},
            "spec2vision_no_structural_repair": {},
            "spec2vision_no_history_context": {},
        }
    )
    comparators = module._as_list(summary.get("comparators"))
    by_label = {str(item.get("condition_label", "")): item for item in comparators}
    assert "spec2vision_no_compatibility_scaffold" in by_label
    assert "spec2vision_no_generator_static_preflight" in by_label
    assert "spec2vision_no_architect_contract_guidance" in by_label
    compatibility = module._as_mapping(
        by_label["spec2vision_no_compatibility_scaffold"]
    )
    static_preflight = module._as_mapping(
        by_label["spec2vision_no_generator_static_preflight"]
    )
    architect_guidance = module._as_mapping(
        by_label["spec2vision_no_architect_contract_guidance"]
    )
    assert "compatibility scaffold" in str(compatibility.get("question", "")).lower()
    assert "static preflight" in str(static_preflight.get("question", "")).lower()
    assert "architect" in str(architect_guidance.get("question", "")).lower()
    labels = [str(item.get("condition_label", "")) for item in comparators]
    assert labels[:5] == [
        "spec2vision_no_compatibility_scaffold",
        "spec2vision_no_generator_static_preflight",
        "spec2vision_no_architect_contract_guidance",
        "spec2vision_no_structural_repair",
        "spec2vision_no_history_context",
    ]


def test_generate_phase2_report_reads_current_snapshot(tmp_path: Path) -> None:
    module = _load_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_group = artifact_root / "runs" / "command-paper-experiment-test"
    run_spec = run_group / "run-aaa111bbb222"
    run_baseline = run_group / "baseline-naive-abc123def456"
    run_coding = run_group / "baseline-coding-abc123def456"

    _write_json(
        run_spec / "run.json",
        {
            "run_id": "run-aaa111bbb222",
            "task_id": "paper-001",
            "status": "failed",
            "created_at": "2026-03-23T00:00:00+00:00",
            "updated_at": "2026-03-23T00:10:00+00:00",
            "config_snapshot": {"condition_label": "spec2vision"},
            "validation_findings": [
                {
                    "severity": "error",
                    "code": "RUNTIME_IMPORT_ERROR",
                    "message": "import failed",
                    "source": "generator",
                    "stage": "generator",
                    "evidence_refs": ["roles/generator/trace.json"],
                    "remediation_hint": "Repair imports.",
                }
            ],
            "steps": [
                {
                    "role": "generator",
                    "duration_ms": 1000.0,
                    "input_summary": {
                        "estimated_tokens_prompt": 100,
                        "estimated_tokens_output": 50,
                        "llm_call_count": 1,
                        "llm_total_tokens": 150,
                        "llm_tokens_estimated": False,
                    },
                }
            ],
        },
    )
    _write_json(
        run_spec / "failure_summary.json",
        {
            "auto_primary_category": "integration_failure",
            "dominant_stage": "generator",
            "dominant_finding_codes": ["RUNTIME_IMPORT_ERROR"],
            "task_id": "paper-001",
        },
    )
    _write(run_spec / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        run_spec / "run_outcome.json",
        {
            "pipeline_runnable": False,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": False,
            "generator_importable": False,
            "spec_constraints_heuristically_satisfied": True,
        },
    )
    _write_json(
        run_spec / "manifest.json",
        {
            "artifacts": [
                {"relative_path": "failure_summary.json"},
                {"relative_path": "run_outcome.json"},
            ]
        },
    )
    _write_json(
        run_baseline / "baselines" / "naive_prompt" / "run.json",
        {
            "run_id": "baseline-naive-abc123def456",
            "task_id": "paper-001",
            "status": "completed",
            "config_snapshot": {"mode": "naive_prompt"},
            "validation_findings": [
                {
                    "severity": "warning",
                    "code": "MODEL_TASK_INCOMPATIBLE",
                    "message": "semantic mismatch",
                    "source": "naive_prompt_runner",
                    "stage": "naive_prompt",
                }
            ],
            "steps": [
                {
                    "role": "naive_prompt",
                    "duration_ms": 2000.0,
                    "input_summary": {
                        "estimated_tokens_prompt": 30,
                        "estimated_tokens_output": 90,
                        "llm_call_count": 1,
                        "llm_total_tokens": 120,
                        "llm_tokens_estimated": False,
                    },
                }
            ],
        },
    )
    _write_json(
        run_baseline / "baselines" / "naive_prompt" / "run.json",
        {
            "run_id": "baseline-naive-abc123def456",
            "task_id": "paper-001",
            "status": "completed",
            "repeat_index": 0,
            "repeat_count": 1,
        },
    )
    _write_json(
        run_baseline / "failure_summary.json",
        {
            "auto_primary_category": "domain_mismatch",
            "dominant_stage": "naive_prompt",
            "dominant_finding_codes": ["MODEL_TASK_INCOMPATIBLE"],
            "task_id": "paper-001",
        },
    )
    _write(run_baseline / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        run_baseline / "run_outcome.json",
        {
            "pipeline_runnable": False,
            "tests_generated": False,
            "tests_executed": False,
            "tests_passed": False,
            "spec_constraints_heuristically_satisfied": False,
        },
    )
    _write(run_baseline / "baselines" / "naive_prompt" / "run_notes.md", "notes\n")
    _write_json(
        run_baseline / "baselines" / "naive_prompt" / "trace.json",
        {
            "mode": "naive_prompt",
            "run_id": "baseline-naive-abc123def456",
            "task_id": "paper-001",
            "status": "success",
            "duration_ms": 2000.0,
            "llm_usage": {
                "prompt_tokens": 30,
                "completion_tokens": 90,
                "total_tokens": 120,
                "estimated": False,
            },
        },
    )
    _write_json(
        run_baseline / "manifest.json",
        {
            "artifacts": [
                {"relative_path": "failure_summary.json"},
                {"relative_path": "run_outcome.json"},
                {"relative_path": "baselines/naive_prompt/run.json"},
            ]
        },
    )

    _write_json(
        run_coding / "run.json",
        {
            "run_id": "baseline-coding-abc123def456",
            "task_id": "paper-001",
            "status": "failed",
            "config_snapshot": {"mode": "coding_agent"},
            "validation_findings": [
                {
                    "severity": "error",
                    "code": "PYTEST_FAILED",
                    "message": "pytest failed",
                    "source": "coding_agent_runner",
                    "stage": "coding_agent",
                }
            ],
            "steps": [
                {
                    "role": "coding_agent",
                    "duration_ms": 500.0,
                    "input_summary": {
                        "estimated_tokens_prompt": 40,
                        "estimated_tokens_output": 20,
                        "llm_call_count": 1,
                        "llm_total_tokens": 60,
                        "llm_tokens_estimated": False,
                    },
                },
                {
                    "role": "coding_agent",
                    "duration_ms": 700.0,
                    "input_summary": {
                        "estimated_tokens_prompt": 45,
                        "estimated_tokens_output": 25,
                        "llm_call_count": 1,
                        "llm_total_tokens": 70,
                        "llm_tokens_estimated": False,
                    },
                },
            ],
        },
    )
    _write_json(
        run_coding / "baselines" / "coding_agent" / "run.json",
        {
            "run_id": "baseline-coding-abc123def456",
            "task_id": "paper-001",
            "status": "failed",
            "evaluated_attempt_index": 0,
            "last_attempt_failure_code": "PYTEST_FAILED",
            "terminal_failure_code": "PYTEST_FAILED",
        },
    )
    _write_json(
        run_coding / "baselines" / "coding_agent" / "trace.json",
        {
            "run_id": "baseline-coding-abc123def456",
            "task_id": "paper-001",
            "evaluated_attempt_index": 0,
            "last_attempt_failure_code": "PYTEST_FAILED",
            "terminal_failure_code": "PYTEST_FAILED",
            "final_checks": {
                "importable": True,
                "core_checks_passed": True,
                "generated_tests_passed": True,
                "tests_passed": True,
                "pipeline_runnable": True,
            },
            "attempts": [
                {
                    "attempt": 0,
                    "failure_code": "",
                    "checks": {
                        "importable": True,
                        "core_checks_passed": True,
                        "generated_tests_passed": True,
                        "tests_passed": True,
                        "pipeline_runnable": True,
                    },
                },
                {
                    "attempt": 1,
                    "failure_code": "PYTEST_FAILED",
                    "checks": {
                        "importable": True,
                        "core_checks_passed": True,
                        "generated_tests_passed": False,
                        "tests_passed": False,
                        "pipeline_runnable": False,
                    },
                },
            ],
        },
    )
    _write_json(
        run_coding / "failure_summary.json",
        {
            "auto_primary_category": "execution_failure",
            "dominant_stage": "coding_agent",
            "dominant_finding_codes": ["PYTEST_FAILED"],
            "task_id": "paper-001",
        },
    )
    _write(run_coding / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        run_coding / "run_outcome.json",
        {
            "artifact_complete": True,
            "core_checks_passed": True,
            "generated_tests_passed": False,
            "tests_passed": False,
            "pipeline_runnable": False,
            "dominant_failure_code": "PYTEST_FAILED",
            "dominant_stage": "coding_agent",
        },
    )
    _write(run_coding / "baselines" / "coding_agent" / "run_notes.md", "notes\n")
    _write_json(
        run_coding / "manifest.json",
        {
            "artifacts": [
                {"relative_path": "failure_summary.json"},
                {"relative_path": "run_outcome.json"},
                {"relative_path": "baselines/coding_agent/run.json"},
            ]
        },
    )

    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: report-test\n"
        "tasks:\n"
        "  source_catalog: specs/tasks/paper/catalog.yaml\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  baseline_runners:\n"
        "    - research/runners/naive_prompt_runner.py\n"
        "reproducibility:\n"
        "  run_bundle_required_artifacts:\n"
        "    - manifest.json\n"
        "    - context/context_manifest.json\n"
        "    - experiment/experiment_manifest.json\n",
    )
    stale_summary = tmp_path / "stale_summary.json"
    _write_json(
        stale_summary,
        {
            "primary_runs": [{"run_id": "run-old-001", "task_id": "paper-001"}],
            "baseline_runs": [],
        },
    )
    output_markdown = tmp_path / "report.md"
    output_json = tmp_path / "report.json"
    summary = module.build_phase2_paper_report(
        config_path=config_path,
        artifact_root=artifact_root,
        run_summary_path=tmp_path / "current_summary.json",
        stale_summary_path=stale_summary,
        output_markdown=output_markdown,
        output_json=output_json,
        runs_root=run_group,
    )

    assert summary["run_count"] == 3
    assert "spec2vision" in summary["conditions"]
    assert "naive_prompt" in summary["conditions"]
    assert "coding_agent" in summary["conditions"]
    assert summary["stale_summary_check"]["reference_count"] == 1
    assert len(summary["stale_summary_check"]["stale_references"]) == 1
    assert summary["coding_best_attempt"]["run_count"] == 1
    assert summary["coding_best_attempt"]["regressed_after_best_attempt_count"] == 1
    assert "fairness_summary" in summary
    assert "stress_signals" in summary
    assert "by_condition" in summary["stress_signals"]
    markdown = output_markdown.read_text(encoding="utf-8")
    assert "Reviewer-Facing Outcome Semantics" in markdown
    assert "Baseline Fairness" in markdown
    assert "Budget and Latency" in markdown
    assert "Coding Best-Attempt Analysis" in markdown
    assert "Critic-Sensitive Stress Signals" in markdown
    assert "Structural Repair Triggered %" in markdown
    assert "Structural Repair Resolved/Triggered %" in markdown
    assert "Mean Generator Retries" in markdown
    assert "95% CI" in markdown
    assert output_markdown.exists()
    assert output_json.exists()


def test_generate_phase2_report_includes_single_agent_fullspec_condition(
    tmp_path: Path,
) -> None:
    module = _load_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_group = artifact_root / "runs" / "command-paper-experiment-test"
    run_fullspec = run_group / "baseline-fullspec-001"

    _write_json(
        run_fullspec / "run.json",
        {
            "run_id": "baseline-fullspec-001",
            "task_id": "paper-020",
            "status": "completed",
            "created_at": "2026-03-29T00:00:00+00:00",
            "updated_at": "2026-03-29T00:05:00+00:00",
            "config_snapshot": {"mode": "single_agent_fullspec"},
            "validation_findings": [],
        },
    )
    _write_json(
        run_fullspec / "baselines" / "single_agent_fullspec" / "run.json",
        {
            "run_id": "baseline-fullspec-001",
            "task_id": "paper-020",
            "status": "completed",
            "repeat_index": 0,
            "repeat_count": 1,
            "catalog_path": "specs/tasks/paper/catalog.yaml",
            "spec_path": "specs/tasks/paper/paper-020/spec.yaml",
        },
    )
    _write_json(
        run_fullspec / "baselines" / "single_agent_fullspec" / "trace.json",
        {
            "run_id": "baseline-fullspec-001",
            "task_id": "paper-020",
            "mode": "single_agent_fullspec",
            "status": "success",
            "duration_ms": 850.0,
            "llm_totals": {
                "prompt_tokens": 120,
                "completion_tokens": 60,
            },
            "attempts": [
                {
                    "attempt": 0,
                    "status": "success",
                    "checks": {
                        "importable": True,
                        "core_checks_passed": True,
                        "generated_tests_passed": True,
                        "tests_passed": True,
                        "pipeline_runnable": True,
                    },
                }
            ],
        },
    )
    _write(
        run_fullspec / "baselines" / "single_agent_fullspec" / "run_notes.md", "notes\n"
    )
    _write(run_fullspec / "baselines" / "single_agent_fullspec" / "logs.txt", "logs\n")
    _write_json(
        run_fullspec / "baselines" / "single_agent_fullspec" / "semantic_eval.json",
        {"status": "aligned", "aligned": True},
    )
    _write_json(
        run_fullspec / "baselines" / "single_agent_fullspec" / "normalized_spec.json",
        {
            "version": "cv-spec/v0.1",
            "task": {
                "id": "paper-020",
                "title": "Fullspec Report Test",
                "objective": "Validate report inclusion",
            },
            "domain": {"vertical": "industrial"},
            "data": {"modalities": ["image"]},
        },
    )
    _write_json(
        run_fullspec
        / "baselines"
        / "single_agent_fullspec"
        / "validation_findings.json",
        {"finding_count": 0, "findings": []},
    )
    _write(
        run_fullspec / "baselines" / "single_agent_fullspec" / "spec_source.yaml",
        "version: cv-spec/v0.1\n",
    )
    _write(
        run_fullspec
        / "baselines"
        / "single_agent_fullspec"
        / "context"
        / "context.txt",
        "## task\n{}\n",
    )
    _write_json(
        run_fullspec
        / "baselines"
        / "single_agent_fullspec"
        / "context"
        / "context_manifest.json",
        {
            "run_id": "baseline-fullspec-001",
            "role": "single_agent_fullspec",
            "prompt_template_id": "spec2vision.prompts.single_agent_fullspec",
            "prompt_template_version": "1.0.0",
            "layers": [
                {"layer_id": "task", "char_count_before": 2, "char_count_after": 2}
            ],
            "total_char_count_before": 2,
            "total_char_count_after": 2,
            "max_chars_per_layer": 12000,
            "max_total_chars": 48000,
            "context_sha256": "abc123",
        },
    )
    _write(
        run_fullspec / "baselines" / "single_agent_fullspec" / "prompt.txt",
        "RunMetadata:\n{}\n",
    )
    _write_json(
        run_fullspec / "baselines" / "single_agent_fullspec" / "prompt_manifest.json",
        {
            "template_id": "spec2vision.prompts.single_agent_fullspec",
            "version": "1.0.0",
            "template_source_sha256": "abc123",
            "rendered_prompt_sha256": "def456",
        },
    )
    _write_json(
        run_fullspec / "run_outcome.json",
        {
            "artifact_complete": True,
            "core_checks_passed": True,
            "generated_tests_passed": True,
            "tests_passed": True,
            "pipeline_runnable": True,
            "dominant_stage": "single_agent_fullspec",
            "task_semantically_aligned": True,
            "semantic_alignment_status": "aligned",
        },
    )
    _write_json(
        run_fullspec / "failure_summary.json",
        {
            "dominant_stage": "single_agent_fullspec",
            "dominant_finding_codes": [],
            "task_id": "paper-020",
        },
    )
    _write(run_fullspec / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        run_fullspec / "manifest.json",
        {
            "artifacts": [
                {"relative_path": "run_outcome.json"},
                {"relative_path": "failure_summary.json"},
                {"relative_path": "failure_summary.md"},
                {"relative_path": "baselines/single_agent_fullspec/run_notes.md"},
                {"relative_path": "baselines/single_agent_fullspec/trace.json"},
                {"relative_path": "baselines/single_agent_fullspec/logs.txt"},
                {"relative_path": "baselines/single_agent_fullspec/run.json"},
                {"relative_path": "baselines/single_agent_fullspec/semantic_eval.json"},
                {
                    "relative_path": "baselines/single_agent_fullspec/normalized_spec.json"
                },
                {
                    "relative_path": "baselines/single_agent_fullspec/validation_findings.json"
                },
                {"relative_path": "baselines/single_agent_fullspec/spec_source.yaml"},
                {
                    "relative_path": "baselines/single_agent_fullspec/context/context.txt"
                },
                {
                    "relative_path": "baselines/single_agent_fullspec/context/context_manifest.json"
                },
                {"relative_path": "baselines/single_agent_fullspec/prompt.txt"},
                {
                    "relative_path": "baselines/single_agent_fullspec/prompt_manifest.json"
                },
            ]
        },
    )

    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: fullspec-report-test\n"
        "tasks:\n"
        "  source_catalog: specs/tasks/paper/catalog.yaml\n"
        "  task_ids:\n"
        "    - paper-020\n"
        "execution:\n"
        "  baseline_runners:\n"
        "    - research/runners/fullspec_single_agent_runner.py\n",
    )
    current_summary = tmp_path / "current_summary.json"
    _write_json(
        current_summary,
        {
            "primary_runs": [],
            "baseline_runs": [
                {
                    "run_id": "baseline-fullspec-001",
                    "task_id": "paper-020",
                    "condition_label": "single_agent_fullspec",
                }
            ],
        },
    )
    stale_summary = tmp_path / "stale_summary.json"
    _write_json(stale_summary, {"primary_runs": [], "baseline_runs": []})
    output_markdown = tmp_path / "report.md"
    output_json = tmp_path / "report.json"

    summary = module.build_phase2_paper_report(
        config_path=config_path,
        artifact_root=artifact_root,
        run_summary_path=current_summary,
        stale_summary_path=stale_summary,
        output_markdown=output_markdown,
        output_json=output_json,
        runs_root=run_group,
    )

    assert "single_agent_fullspec" in summary["conditions"]
    assert summary["inventory"]["fullspec_baseline_runs"] == 1
    contract_row = next(
        item
        for item in summary["run_contract_checks"]
        if item["condition"] == "single_agent_fullspec"
    )
    assert contract_row["missing_required_paths"] == []
    assert contract_row["manifest_missing_required_paths"] == []
    assert contract_row["prompt_manifest_count"] == 1
    assert (
        "normalized CV-Spec shape"
        in summary["fairness_summary"]["full_context_control_note"]
    )
    assert (
        summary["condition_metadata"]["single_agent_fullspec"]["display_label"]
        == "Full-context internal single-agent control"
    )
    assert (
        summary["condition_metadata"]["single_agent_fullspec"]["category"]
        == "Internal control"
    )
    markdown = output_markdown.read_text(encoding="utf-8")
    assert "Full-Context Control" in markdown
    assert "Full-context internal control note" in markdown


def test_generate_phase2_report_includes_spec_aware_coding_condition(
    tmp_path: Path,
) -> None:
    module = _load_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_group = artifact_root / "runs" / "command-spec-aware-report-test"
    run_dir = run_group / "baseline-coding-spec-aware-001"

    _write_json(
        run_dir / "run.json",
        {
            "run_id": "baseline-coding-spec-aware-001",
            "task_id": "paper-021",
            "status": "completed",
            "created_at": "2026-04-26T00:00:00+00:00",
            "updated_at": "2026-04-26T00:05:00+00:00",
            "config_snapshot": {"mode": "coding_agent_spec_aware"},
            "validation_findings": [],
        },
    )
    _write_json(
        run_dir / "baselines" / "coding_agent_spec_aware" / "run.json",
        {
            "run_id": "baseline-coding-spec-aware-001",
            "task_id": "paper-021",
            "status": "completed",
            "repeat_index": 0,
            "repeat_count": 1,
        },
    )
    _write_json(
        run_dir / "baselines" / "coding_agent_spec_aware" / "trace.json",
        {
            "run_id": "baseline-coding-spec-aware-001",
            "task_id": "paper-021",
            "mode": "coding_agent_spec_aware",
            "status": "success",
            "duration_ms": 640.0,
            "llm_totals": {
                "prompt_tokens": 90,
                "completion_tokens": 40,
            },
            "attempts": [
                {
                    "attempt": 0,
                    "status": "success",
                    "checks": {
                        "importable": True,
                        "core_checks_passed": True,
                        "generated_tests_passed": True,
                        "tests_passed": True,
                        "pipeline_runnable": True,
                    },
                }
            ],
        },
    )
    _write(run_dir / "baselines" / "coding_agent_spec_aware" / "run_notes.md", "notes\n")
    _write(run_dir / "baselines" / "coding_agent_spec_aware" / "logs.txt", "logs\n")
    _write_json(
        run_dir / "baselines" / "coding_agent_spec_aware" / "semantic_eval.json",
        {"status": "aligned", "aligned": True},
    )
    _write_json(
        run_dir / "baselines" / "coding_agent_spec_aware" / "normalized_spec.json",
        {
            "task": {"id": "paper-021", "type": "detection"},
            "quality": {"metrics": ["mAP@0.5"]},
        },
    )
    _write(
        run_dir / "baselines" / "coding_agent_spec_aware" / "spec_source.yaml",
        "version: cv-spec/v0.1\n",
    )
    _write_json(
        run_dir / "baselines" / "coding_agent_spec_aware" / "spec_requirements.json",
        {
            "task_id": "paper-021",
            "downstream_expectations": {
                "expected_task_type": "detection",
                "expected_metric_values": ["mAP@0.5"],
            },
        },
    )
    _write(
        run_dir / "baselines" / "coding_agent_spec_aware" / "task_context.txt",
        "Canonical task/spec contract\n",
    )
    _write_json(
        run_dir / "run_outcome.json",
        {
            "artifact_complete": True,
            "core_checks_passed": True,
            "generated_tests_passed": True,
            "tests_passed": True,
            "pipeline_runnable": True,
            "dominant_failure_code": None,
            "dominant_stage": "coding_agent_spec_aware",
        },
    )
    _write_json(
        run_dir / "failure_summary.json",
        {
            "auto_primary_category": None,
            "dominant_stage": "coding_agent_spec_aware",
            "dominant_finding_codes": [],
            "task_id": "paper-021",
        },
    )
    _write(run_dir / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        run_dir / "manifest.json",
        {
            "artifacts": [
                {"relative_path": "run_outcome.json"},
                {"relative_path": "failure_summary.json"},
                {"relative_path": "failure_summary.md"},
                {
                    "relative_path": "baselines/coding_agent_spec_aware/run_notes.md"
                },
                {"relative_path": "baselines/coding_agent_spec_aware/trace.json"},
                {"relative_path": "baselines/coding_agent_spec_aware/logs.txt"},
                {"relative_path": "baselines/coding_agent_spec_aware/run.json"},
                {
                    "relative_path": "baselines/coding_agent_spec_aware/semantic_eval.json"
                },
                {
                    "relative_path": "baselines/coding_agent_spec_aware/normalized_spec.json"
                },
                {
                    "relative_path": "baselines/coding_agent_spec_aware/spec_source.yaml"
                },
                {
                    "relative_path": "baselines/coding_agent_spec_aware/spec_requirements.json"
                },
                {
                    "relative_path": "baselines/coding_agent_spec_aware/task_context.txt"
                },
            ]
        },
    )

    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: spec-aware-report-test\n"
        "tasks:\n"
        "  source_catalog: specs/tasks/paper/catalog.yaml\n"
        "  task_ids:\n"
        "    - paper-021\n"
        "execution:\n"
        "  baseline_runners:\n"
        "    - research/runners/coding_agent_spec_aware_runner.py\n",
    )
    output_markdown = tmp_path / "report.md"
    output_json = tmp_path / "report.json"
    summary = module.build_phase2_paper_report(
        config_path=config_path,
        artifact_root=artifact_root,
        run_summary_path=tmp_path / "current_summary.json",
        stale_summary_path=tmp_path / "stale_summary.json",
        output_markdown=output_markdown,
        output_json=output_json,
        runs_root=run_group,
    )

    assert "coding_agent_spec_aware" in summary["conditions"]
    assert summary["inventory"]["coding_spec_aware_baseline_runs"] == 1
    contract_row = next(
        item
        for item in summary["run_contract_checks"]
        if item["condition"] == "coding_agent_spec_aware"
    )
    assert contract_row["missing_required_paths"] == []
    assert (
        summary["condition_metadata"]["coding_agent_spec_aware"]["display_label"]
        == "Contract-spec single-agent baseline"
    )
    assert (
        summary["condition_metadata"]["coding_agent_spec_aware"]["category"]
        == "Executable baseline"
    )
    markdown = output_markdown.read_text(encoding="utf-8")
    assert "Contract-Spec Baseline" in markdown
    assert "Contract-spec baseline note" in markdown


def test_generate_phase2_report_includes_source_spec_single_agent_condition(
    tmp_path: Path,
) -> None:
    module = _load_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_group = artifact_root / "runs" / "command-source-spec-report-test"
    run_dir = run_group / "baseline-source-spec-001"

    _write_json(
        run_dir / "run.json",
        {
            "run_id": "baseline-source-spec-001",
            "task_id": "paper-010",
            "status": "completed",
            "created_at": "2026-05-02T00:00:00+00:00",
            "updated_at": "2026-05-02T00:05:00+00:00",
            "config_snapshot": {"mode": "single_agent_source_spec"},
            "validation_findings": [],
        },
    )
    _write_json(
        run_dir / "baselines" / "single_agent_source_spec" / "run.json",
        {
            "run_id": "baseline-source-spec-001",
            "task_id": "paper-010",
            "status": "completed",
            "repeat_index": 0,
            "repeat_count": 1,
            "config_snapshot": {"prompt_profile": "source_spec"},
        },
    )
    _write_json(
        run_dir / "baselines" / "single_agent_source_spec" / "trace.json",
        {
            "run_id": "baseline-source-spec-001",
            "task_id": "paper-010",
            "mode": "single_agent_source_spec",
            "status": "success",
            "duration_ms": 700.0,
            "llm_totals": {
                "prompt_tokens": 110,
                "completion_tokens": 55,
            },
            "attempts": [
                {
                    "attempt": 0,
                    "status": "success",
                    "checks": {
                        "importable": True,
                        "core_checks_passed": True,
                        "generated_tests_passed": True,
                        "tests_passed": True,
                        "pipeline_runnable": True,
                    },
                }
            ],
        },
    )
    _write(run_dir / "baselines" / "single_agent_source_spec" / "run_notes.md", "notes\n")
    _write(run_dir / "baselines" / "single_agent_source_spec" / "logs.txt", "logs\n")
    _write_json(
        run_dir / "baselines" / "single_agent_source_spec" / "semantic_eval.json",
        {"status": "aligned", "aligned": True},
    )
    _write(
        run_dir / "baselines" / "single_agent_source_spec" / "source_spec.yaml",
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-010\n"
        "  title: Temporal Action Recognition for CCTV Safety Events\n",
    )
    _write(
        run_dir / "baselines" / "single_agent_source_spec" / "prompt.txt",
        "Complete catalog-resolved source specification (verbatim)\n",
    )
    _write_json(
        run_dir
        / "baselines"
        / "single_agent_source_spec"
        / "prompt_input_manifest.json",
        {
            "condition": "single_agent_source_spec",
            "runner_type": "executable single-agent baseline",
            "prompt_profile": "source_spec",
            "source_specification_visible_to_model": True,
            "derived_evaluator_contract_visible_to_model": False,
            "normalized_cv_spec_visible_to_model": False,
            "layered_context_used": False,
            "history_context_used": False,
            "failure_pattern_context_used": False,
            "architect_artifacts_used": False,
            "critic_artifacts_used": False,
            "verification_artifacts_used": False,
            "full_context_config_alignment_used": False,
            "orchestration_service_used": False,
            "multi_role_runtime_used": False,
        },
    )
    _write_json(
        run_dir
        / "baselines"
        / "single_agent_source_spec"
        / "evaluator_expectations.json",
        {
            "condition": "single_agent_source_spec",
            "prompt_profile": "source_spec",
            "runtime_contract": {"dry_run_required": True},
            "required_generator_paths": ["generator/src/paper_010/main.py"],
        },
    )
    _write_json(
        run_dir / "run_outcome.json",
        {
            "artifact_complete": True,
            "core_checks_passed": True,
            "tests_generated": True,
            "tests_executed": True,
            "generated_tests_passed": True,
            "tests_passed": True,
            "pipeline_runnable": True,
            "dominant_stage": "single_agent_source_spec",
            "task_semantically_aligned": True,
            "semantic_alignment_status": "aligned",
        },
    )
    _write_json(
        run_dir / "shallow_contract_report.json",
        {
            "applicable": True,
            "passed": True,
            "findings": [],
        },
    )
    _write_json(
        run_dir / "failure_summary.json",
        {
            "dominant_stage": "single_agent_source_spec",
            "dominant_finding_codes": [],
            "task_id": "paper-010",
        },
    )
    _write(run_dir / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        run_dir / "manifest.json",
        {
            "artifacts": [
                {"relative_path": "run_outcome.json"},
                {"relative_path": "failure_summary.json"},
                {"relative_path": "failure_summary.md"},
                {
                    "relative_path": "baselines/single_agent_source_spec/run_notes.md"
                },
                {"relative_path": "baselines/single_agent_source_spec/trace.json"},
                {"relative_path": "baselines/single_agent_source_spec/logs.txt"},
                {"relative_path": "baselines/single_agent_source_spec/run.json"},
                {
                    "relative_path": "baselines/single_agent_source_spec/semantic_eval.json"
                },
                {
                    "relative_path": "baselines/single_agent_source_spec/source_spec.yaml"
                },
                {"relative_path": "baselines/single_agent_source_spec/prompt.txt"},
                {
                    "relative_path": "baselines/single_agent_source_spec/prompt_input_manifest.json"
                },
                {
                    "relative_path": "baselines/single_agent_source_spec/evaluator_expectations.json"
                },
            ]
        },
    )

    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: source-spec-report-test\n"
        "tasks:\n"
        "  source_catalog: specs/tasks/paper/catalog.yaml\n"
        "  task_ids:\n"
        "    - paper-010\n"
        "execution:\n"
        "  baseline_runners:\n"
        "    - research/runners/single_agent_source_spec_runner.py\n",
    )
    output_markdown = tmp_path / "report.md"
    output_json = tmp_path / "report.json"
    summary = module.build_phase2_paper_report(
        config_path=config_path,
        artifact_root=artifact_root,
        run_summary_path=tmp_path / "current_summary.json",
        stale_summary_path=tmp_path / "stale_summary.json",
        output_markdown=output_markdown,
        output_json=output_json,
        runs_root=run_group,
    )

    assert "single_agent_source_spec" in summary["conditions"]
    assert summary["inventory"]["source_spec_baseline_runs"] == 1
    contract_row = next(
        item
        for item in summary["run_contract_checks"]
        if item["condition"] == "single_agent_source_spec"
    )
    assert contract_row["missing_required_paths"] == []
    assert contract_row["manifest_missing_required_paths"] == []
    assert (
        summary["condition_metadata"]["single_agent_source_spec"]["display_label"]
        == "Source-spec single-agent baseline"
    )
    assert (
        summary["condition_metadata"]["single_agent_source_spec"]["category"]
        == "Executable baseline"
    )
    source_spec_summary = summary["conditions"]["single_agent_source_spec"]
    assert source_spec_summary["generated_tests_passed_rate"]["known"] == 1
    assert source_spec_summary["generated_tests_passed_rate"]["true"] == 1
    assert source_spec_summary["full_test_success_rate"]["known"] == 1
    assert source_spec_summary["full_test_success_rate"]["true"] == 1
    assert source_spec_summary["strict_contract_success_rate"]["known"] == 1
    assert source_spec_summary["strict_contract_success_rate"]["true"] == 1
    assert source_spec_summary["strict_delivery_success_rate"]["known"] == 1
    assert source_spec_summary["strict_delivery_success_rate"]["true"] == 1
    assert (
        "catalog-resolved source specification directly"
        in summary["fairness_summary"]["source_spec_baseline_note"]
    )
    assert module.condition_metadata("naive_prompt")["category"] == "Prompt-only floor"
    markdown = output_markdown.read_text(encoding="utf-8")
    assert "Source-Spec Baseline" in markdown
    assert "Source-spec baseline note" in markdown


def test_generate_phase2_report_supports_primary_semantic_alignment_and_ablation(
    tmp_path: Path,
) -> None:
    module = _load_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_group = artifact_root / "runs" / "command-paper-experiment-test"
    run_primary = run_group / "run-spec2vision-001"
    run_ablation = run_group / "run-spec2vision-002"

    for run_dir, condition, disabled_roles in (
        (run_primary, "spec2vision", []),
        (run_ablation, "spec2vision_no_critic", ["critic"]),
    ):
        _write_json(
            run_dir / "run.json",
            {
                "run_id": run_dir.name,
                "task_id": "paper-001",
                "status": "completed",
                "created_at": "2026-03-30T00:00:00+00:00",
                "updated_at": "2026-03-30T00:05:00+00:00",
                "config_snapshot": {
                    "condition_label": condition,
                    "disabled_roles": disabled_roles,
                },
                "validation_findings": [],
            },
        )
        _write_json(
            run_dir / "run_outcome.json",
            {
                "artifact_complete": True,
                "generator_importable": True,
                "pipeline_runnable": True,
                "generated_tests_passed": True,
                "tests_passed": True,
                "task_semantically_aligned": True,
                "semantic_alignment_status": "aligned",
            },
        )
        _write_json(
            run_dir / "failure_summary.json",
            {
                "dominant_stage": "verification_meta",
                "dominant_finding_codes": [],
                "task_id": "paper-001",
            },
        )
        _write(run_dir / "failure_summary.md", "# Failure Summary\n")
        _write_json(
            run_dir / "semantic_eval.json",
            {
                "task_id": "paper-001",
                "status": "aligned",
                "aligned": True,
                "text_source_kind": "generator_workspace",
            },
        )
        _write_json(
            run_dir / "manifest.json",
            {
                "artifacts": [
                    {"relative_path": "run_outcome.json"},
                    {"relative_path": "failure_summary.json"},
                    {"relative_path": "failure_summary.md"},
                    {"relative_path": "semantic_eval.json"},
                ]
            },
        )

    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: primary-semantic-report-test\n"
        "tasks:\n"
        "  source_catalog: specs/tasks/paper/catalog.yaml\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  primary_mode:\n"
        "    condition_label: spec2vision\n"
        "  primary_conditions:\n"
        "    - condition_label: spec2vision\n"
        "    - condition_label: spec2vision_no_critic\n"
        "      disabled_roles:\n"
        "        - critic\n",
    )
    output_markdown = tmp_path / "report.md"
    output_json = tmp_path / "report.json"
    summary = module.build_phase2_paper_report(
        config_path=config_path,
        artifact_root=artifact_root,
        run_summary_path=tmp_path / "current_summary.json",
        stale_summary_path=tmp_path / "stale_summary.json",
        output_markdown=output_markdown,
        output_json=output_json,
        runs_root=run_group,
    )

    assert summary["semantic_alignment_coverage"]["spec2vision"]["aligned"] == 1
    assert summary["inventory"]["primary_variant_runs"] == 1
    assert summary["ablation_summary"]["present"] is True
    markdown = output_markdown.read_text(encoding="utf-8")
    assert "Compact Ablation" in markdown
    assert "spec2vision_no_critic" in markdown


def test_generate_phase2_report_uses_preserved_bundle_metadata_for_window_and_inventory(
    tmp_path: Path,
) -> None:
    module = _load_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_group = artifact_root / "runs" / "command-paper-experiment-test"
    run_primary = run_group / "run-preserved-001"
    run_ablation = run_group / "run-preserved-002"

    _write_json(
        run_primary / "manifest.json",
        {
            "run_id": "run-preserved-001",
            "timestamps": {
                "run_created_at": "2026-03-31T00:00:00+00:00",
                "run_updated_at": "2026-03-31T00:05:00+00:00",
            },
            "artifacts": [{"relative_path": "semantic_eval.json"}],
        },
    )
    _write_json(
        run_primary / "experiment" / "experiment_manifest.json",
        {
            "run_id": "run-preserved-001",
            "experiment_repeat": {
                "condition_label": "spec2vision_no_critic",
                "repeat_index": 1,
                "repeat_count": 2,
                "repeat_seed": 102,
                "repeat_group_id": "phase2-paper-bundle:spec2vision_no_critic:paper-001",
            },
            "orchestration_variant": {
                "condition_label": "spec2vision_no_critic",
                "disabled_roles": ["critic"],
            },
        },
    )
    _write_json(
        run_primary / "run_outcome.json",
        {
            "artifact_complete": True,
            "pipeline_runnable": True,
            "generated_tests_passed": True,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": True,
            "dominant_failure_code": None,
            "dominant_stage": None,
        },
    )
    _write_json(
        run_primary / "failure_summary.json",
        {
            "run_id": "run-preserved-001",
            "task_id": "paper-001",
            "run_status": "completed",
            "dominant_stage": None,
            "dominant_finding_codes": [],
            "auto_primary_category": None,
        },
    )
    _write(run_primary / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        run_primary / "semantic_eval.json",
        {
            "task_id": "paper-001",
            "status": "aligned",
            "aligned": True,
        },
    )

    _write_json(
        run_ablation / "manifest.json",
        {
            "run_id": "run-preserved-002",
            "timestamps": {
                "run_created_at": "2026-03-31T00:10:00+00:00",
                "run_updated_at": "2026-03-31T00:15:00+00:00",
            },
            "artifacts": [{"relative_path": "semantic_eval.json"}],
        },
    )
    _write_json(
        run_ablation / "experiment" / "experiment_manifest.json",
        {
            "run_id": "run-preserved-002",
            "experiment_repeat": {
                "condition_label": "spec2vision",
                "repeat_index": 0,
                "repeat_count": 2,
                "repeat_seed": 101,
                "repeat_group_id": "phase2-paper-bundle:spec2vision:paper-001",
            },
            "orchestration_variant": {
                "condition_label": "spec2vision",
                "disabled_roles": [],
            },
        },
    )
    _write_json(
        run_ablation / "run_outcome.json",
        {
            "artifact_complete": False,
            "pipeline_runnable": False,
            "generated_tests_passed": False,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": False,
            "dominant_failure_code": "INTEGRATION_FAILURE",
            "dominant_stage": "tester",
        },
    )
    _write_json(
        run_ablation / "failure_summary.json",
        {
            "run_id": "run-preserved-002",
            "task_id": "paper-001",
            "run_status": "failed",
            "dominant_stage": "tester",
            "dominant_finding_codes": ["INTEGRATION_FAILURE"],
            "auto_primary_category": "integration_failure",
        },
    )
    _write(run_ablation / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        run_ablation / "semantic_eval.json",
        {
            "task_id": "paper-001",
            "status": "misaligned",
            "aligned": False,
        },
    )

    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: preserved-bundle-report-test\n"
        "tasks:\n"
        "  source_catalog: specs/tasks/paper/catalog.yaml\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  primary_mode:\n"
        "    condition_label: spec2vision\n"
        "  primary_conditions:\n"
        "    - condition_label: spec2vision\n"
        "    - condition_label: spec2vision_no_critic\n"
        "      disabled_roles:\n"
        "        - critic\n"
        "analysis:\n"
        "  summary_table_output: research/analysis/summary_tables.csv\n",
    )
    output_markdown = tmp_path / "report.md"
    output_json = tmp_path / "report.json"
    summary = module.build_phase2_paper_report(
        config_path=config_path,
        artifact_root=artifact_root,
        run_summary_path=tmp_path / "current_summary.json",
        stale_summary_path=tmp_path / "stale_summary.json",
        output_markdown=output_markdown,
        output_json=output_json,
        runs_root=run_group,
    )

    assert summary["run_window"]["start"] == "2026-03-31T00:00:00+00:00"
    assert summary["run_window"]["end"] == "2026-03-31T00:10:00+00:00"
    assert summary["inventory"]["primary_base_runs"] == 1
    assert summary["inventory"]["primary_variant_runs"] == 1
    assert summary["analysis_outputs"]["summary_row"]["failed_runs"] == 1
    assert (
        "command-paper-experiment-test"
        in summary["analysis_outputs"]["paths"]["normalized_outcomes"]
    )
    assert (
        summary["conditions"]["spec2vision_no_critic"]["dominant_failure_codes"] == {}
    )
    assert (
        summary["conditions"]["spec2vision_no_critic"]["advisory_warning_rate"]["true"]
        == 0
    )
    assert (
        summary["semantic_alignment_coverage"]["spec2vision_no_critic"]["aligned"] == 1
    )
    markdown = output_markdown.read_text(encoding="utf-8")
    assert "Run window (created_at)" in markdown
    assert "spec2vision_no_critic" in markdown


def test_generate_phase2_report_supports_multi_runs_root_aggregation(
    tmp_path: Path,
) -> None:
    module = _load_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    wave_one = artifact_root / "runs" / "command-wave-001"
    wave_two = artifact_root / "runs" / "command-wave-002"
    run_one = wave_one / "run-wave-one-001"
    run_two = wave_two / "run-wave-two-001"

    _write_json(
        run_one / "run.json",
        {
            "run_id": "run-wave-one-001",
            "task_id": "paper-001",
            "status": "completed",
            "created_at": "2026-04-06T09:00:00+00:00",
            "updated_at": "2026-04-06T09:05:00+00:00",
            "config_snapshot": {
                "condition_label": "spec2vision",
                "repeat_index": 0,
                "repeat_count": 2,
            },
            "validation_findings": [],
        },
    )
    _write_json(
        run_one / "run_outcome.json",
        {
            "artifact_complete": True,
            "pipeline_runnable": True,
            "generated_tests_passed": True,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": True,
        },
    )
    _write_json(
        run_one / "failure_summary.json",
        {
            "task_id": "paper-001",
            "run_status": "completed",
            "dominant_stage": None,
            "dominant_finding_codes": [],
        },
    )
    _write(run_one / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        run_one / "manifest.json",
        {
            "artifacts": [
                {"relative_path": "run_outcome.json"},
                {"relative_path": "failure_summary.json"},
                {"relative_path": "failure_summary.md"},
            ]
        },
    )

    _write_json(
        run_two / "run.json",
        {
            "run_id": "run-wave-two-001",
            "task_id": "paper-001",
            "status": "failed",
            "created_at": "2026-04-07T09:00:00+00:00",
            "updated_at": "2026-04-07T09:05:00+00:00",
            "config_snapshot": {
                "condition_label": "spec2vision",
                "repeat_index": 1,
                "repeat_count": 2,
            },
            "validation_findings": [
                {
                    "severity": "error",
                    "code": "INTEGRATION_FAILURE",
                    "message": "integration failure",
                    "stage": "generator",
                }
            ],
        },
    )
    _write_json(
        run_two / "run_outcome.json",
        {
            "artifact_complete": False,
            "pipeline_runnable": False,
            "generated_tests_passed": False,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": False,
            "dominant_failure_code": "INTEGRATION_FAILURE",
            "dominant_stage": "generator",
        },
    )
    _write_json(
        run_two / "failure_summary.json",
        {
            "task_id": "paper-001",
            "run_status": "failed",
            "dominant_stage": "generator",
            "dominant_finding_codes": ["INTEGRATION_FAILURE"],
            "auto_primary_category": "integration_failure",
        },
    )
    _write(run_two / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        run_two / "manifest.json",
        {
            "artifacts": [
                {"relative_path": "run_outcome.json"},
                {"relative_path": "failure_summary.json"},
                {"relative_path": "failure_summary.md"},
            ]
        },
    )

    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: multi-wave-report-test\n"
        "tasks:\n"
        "  source_catalog: specs/tasks/paper/catalog.yaml\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  primary_mode:\n"
        "    condition_label: spec2vision\n",
    )
    output_markdown = tmp_path / "report.md"
    output_json = tmp_path / "report.json"
    summary = module.build_phase2_paper_report(
        config_path=config_path,
        artifact_root=artifact_root,
        run_summary_path=tmp_path / "current_summary.json",
        stale_summary_path=tmp_path / "stale_summary.json",
        output_markdown=output_markdown,
        output_json=output_json,
        runs_roots=[wave_one, wave_two],
    )

    assert summary["aggregation_mode"] == "multi_runs_root"
    assert summary["run_count"] == 2
    assert summary["wave_aggregate"]["wave_count"] == 2
    spread_row = next(
        item
        for item in summary["wave_aggregate"]["condition_success_spread"]
        if item["condition"] == "spec2vision"
    )
    assert float(spread_row["spread_pp"]) > 0.0
    task_consistency = summary["wave_aggregate"]["per_task_wave_consistency"]
    assert len(task_consistency) == 1
    assert task_consistency[0]["task_id"] == "paper-001"
    assert bool(task_consistency[0]["stable_across_waves"]) is False
    condition_stability = summary["wave_aggregate"]["condition_task_stability"]
    assert len(condition_stability) == 1
    assert condition_stability[0]["condition"] == "spec2vision"
    assert int(condition_stability[0]["mixed_tasks"]) == 1
    markdown = output_markdown.read_text(encoding="utf-8")
    assert "Wave Aggregate Summary" in markdown


def test_discover_runs_roots_from_parent_finds_grouped_children(tmp_path: Path) -> None:
    module = _load_module()
    runs_parent = tmp_path / "artifacts" / "spec2vision" / "runs"
    wave_one = runs_parent / "command-wave-001"
    wave_two = runs_parent / "command-wave-002"
    _write_json(wave_one / "run-001" / "manifest.json", {"artifacts": []})
    _write_json(wave_two / "run-002" / "manifest.json", {"artifacts": []})

    discovered = module._discover_runs_roots_from_parent(
        runs_parent=runs_parent,
        root_glob="command-*",
    )
    discovered_paths = {item.resolve().as_posix() for item in discovered}
    assert wave_one.resolve().as_posix() in discovered_paths
    assert wave_two.resolve().as_posix() in discovered_paths


def test_generate_phase2_report_includes_critic_value_sections(tmp_path: Path) -> None:
    module = _load_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_group = artifact_root / "runs" / "command-critic-value-test"
    run_with = run_group / "run-critic-with-001"
    run_without = run_group / "run-critic-without-001"

    _write_json(
        run_with / "run.json",
        {
            "run_id": "run-critic-with-001",
            "task_id": "paper-040",
            "status": "completed",
            "repeat_index": 0,
            "repeat_count": 1,
            "repeat_seed": 999,
            "repeat_group_id": "paper-wave:spec2vision:paper-040",
            "config_snapshot": {
                "condition_label": "spec2vision",
                "evaluation_profile": "critic_stress",
            },
            "validation_findings": [
                {
                    "severity": "warning",
                    "code": "INTEGRATION_FAILURE",
                    "source": "critic",
                    "stage": "critic",
                    "message": "critic surfaced issue and remediation",
                    "remediation_hint": "align config/output contract",
                }
            ],
            "steps": [{"role": "tester", "attempt_index": 0}],
        },
    )
    _write_json(
        run_with / "run_outcome.json",
        {
            "evaluation_profile": "critic_stress",
            "artifact_complete": True,
            "core_checks_passed": True,
            "generated_tests_passed": True,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": True,
            "pipeline_runnable": True,
            "dominant_failure_code": None,
            "dominant_stage": "critic",
        },
    )
    _write_json(
        run_with / "failure_summary.json",
        {
            "task_id": "paper-040",
            "auto_primary_category": None,
            "dominant_stage": "critic",
            "dominant_finding_codes": ["INTEGRATION_FAILURE"],
        },
    )
    _write(run_with / "failure_summary.md", "# Failure Summary\n")
    _write_json(run_with / "manifest.json", {"artifacts": []})

    _write_json(
        run_without / "run.json",
        {
            "run_id": "run-critic-without-001",
            "task_id": "paper-040",
            "status": "failed",
            "repeat_index": 0,
            "repeat_count": 1,
            "repeat_seed": 999,
            "repeat_group_id": "paper-wave:spec2vision_no_critic:paper-040",
            "config_snapshot": {
                "condition_label": "spec2vision_no_critic",
                "evaluation_profile": "critic_stress",
            },
            "validation_findings": [
                {
                    "severity": "error",
                    "code": "INTEGRATION_FAILURE",
                    "source": "tester",
                    "stage": "tester",
                    "message": "issue remained uncorrected",
                }
            ],
        },
    )
    _write_json(
        run_without / "run_outcome.json",
        {
            "evaluation_profile": "critic_stress",
            "artifact_complete": True,
            "core_checks_passed": False,
            "generated_tests_passed": False,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": False,
            "pipeline_runnable": False,
            "dominant_failure_code": "INTEGRATION_FAILURE",
            "dominant_stage": "tester",
        },
    )
    _write_json(
        run_without / "failure_summary.json",
        {
            "task_id": "paper-040",
            "auto_primary_category": "integration_failure",
            "dominant_stage": "tester",
            "dominant_finding_codes": ["INTEGRATION_FAILURE"],
        },
    )
    _write(run_without / "failure_summary.md", "# Failure Summary\n")
    _write_json(run_without / "manifest.json", {"artifacts": []})

    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: critic-value-report-test\n"
        "tasks:\n"
        "  source_catalog: specs/tasks/paper/catalog.yaml\n"
        "  task_ids:\n"
        "    - paper-040\n"
        "execution:\n"
        "  primary_mode:\n"
        "    condition_label: spec2vision\n",
    )
    output_markdown = tmp_path / "report.md"
    output_json = tmp_path / "report.json"
    summary = module.build_phase2_paper_report(
        config_path=config_path,
        artifact_root=artifact_root,
        run_summary_path=tmp_path / "current_summary.json",
        stale_summary_path=tmp_path / "stale_summary.json",
        output_markdown=output_markdown,
        output_json=output_json,
        runs_root=run_group,
    )

    critic_value = summary["critic_value_analysis"]
    assert len(critic_value["paired_stats"]) > 0
    assert len(critic_value["cases"]) > 0
    markdown = output_markdown.read_text(encoding="utf-8")
    assert "Paired Critic vs No-Critic Comparison" in markdown
    assert "Critic Prevented Error Cases" in markdown


def test_condition_summary_excludes_success_review_from_failure_codes() -> None:
    module = _load_module()
    rows = [
        {
            "status": "completed",
            "dominant_failure_code": "CRITIC_SUCCESS_REVIEW",
            "dominant_diagnostic_code": "CRITIC_SUCCESS_REVIEW",
            "transport_completed": True,
            "artifact_complete": True,
            "core_runnable": True,
            "generated_tests_passed": True,
            "full_test_success": True,
            "advisory_warning_present": False,
            "pipeline_runnable": True,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": True,
            "spec_constraints_satisfied": True,
            "persistent_bundle_complete": True,
            "semantic_alignment_status": "aligned",
        }
    ]

    summary = module._condition_summary(rows)
    assert summary["dominant_failure_codes"] == {}
    assert summary["success_review_markers"] == 1


def test_condition_summary_uses_blocker_codes_for_failure_aggregation() -> None:
    module = _load_module()
    rows = [
        {
            "status": "completed",
            "dominant_blocker_code": "",
            "dominant_failure_code": "CVSPEC_LATENCY_METRIC_RECOMMENDED",
            "dominant_diagnostic_code": "CVSPEC_LATENCY_METRIC_RECOMMENDED",
            "transport_completed": True,
            "artifact_complete": True,
            "core_runnable": True,
            "generated_tests_passed": True,
            "full_test_success": True,
            "advisory_warning_present": True,
            "pipeline_runnable": True,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": True,
            "spec_constraints_satisfied": True,
            "persistent_bundle_complete": True,
            "semantic_alignment_status": "aligned",
        },
        {
            "status": "failed",
            "dominant_blocker_code": "INTEGRATION_FAILURE",
            "dominant_failure_code": "INTEGRATION_FAILURE",
            "dominant_diagnostic_code": "INTEGRATION_FAILURE",
            "transport_completed": False,
            "artifact_complete": False,
            "core_runnable": False,
            "generated_tests_passed": False,
            "full_test_success": False,
            "advisory_warning_present": True,
            "pipeline_runnable": False,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": False,
            "spec_constraints_satisfied": False,
            "persistent_bundle_complete": True,
            "semantic_alignment_status": "aligned",
        },
    ]

    summary = module._condition_summary(rows)
    assert summary["dominant_failure_codes"] == {"INTEGRATION_FAILURE": 1}
    assert summary["dominant_diagnostic_codes"] == {
        "CVSPEC_LATENCY_METRIC_RECOMMENDED": 1,
        "INTEGRATION_FAILURE": 1,
    }


def test_observed_repeat_config_reports_effective_repeat_count() -> None:
    module = _load_module()
    rows = [
        {
            "condition": "spec2vision",
            "mode": "spec2vision",
            "task_id": "paper-001",
            "repeat_index": 0,
        },
        {
            "condition": "spec2vision",
            "mode": "spec2vision",
            "task_id": "paper-001",
            "repeat_index": 1,
        },
        {
            "condition": "spec2vision_no_critic",
            "mode": "spec2vision_no_critic",
            "task_id": "paper-001",
            "repeat_index": 0,
        },
        {
            "condition": "spec2vision_no_critic",
            "mode": "spec2vision_no_critic",
            "task_id": "paper-001",
            "repeat_index": 1,
        },
    ]

    observed = module._observed_repeat_config(rows)
    assert observed["repeat_index_count"] == 2
    assert observed["observed_repeats_per_cell_min"] == 2
    assert observed["observed_repeats_per_cell_max"] == 2
    assert observed["effective_repeat_count"] == 2
    assert observed["effective_repeat_count_consistent"] is True


def test_declared_repeat_config_prefers_first_class_execution_keys() -> None:
    module = _load_module()
    declared = module._declared_repeat_config(
        {
            "repeat_count": 8,
            "primary_repeat_count": 10,
            "baseline_repeat_count": 5,
            "repeats": {"default": 6, "primary": 4, "baselines": 3},
        }
    )
    assert declared["repeat_count"] == 8
    assert declared["primary_repeat_count"] == 10
    assert declared["baseline_repeat_count"] == 5
    assert declared["legacy_repeats"]["default"] == 6


def test_shallow_contract_summary_aggregates_by_condition() -> None:
    module = _load_module()
    rows = [
        {
            "condition": "spec2vision",
            "shallow_contract_applicable": True,
            "shallow_contract_passed": True,
        },
        {
            "condition": "spec2vision",
            "shallow_contract_applicable": True,
            "shallow_contract_passed": False,
        },
        {
            "condition": "spec2vision_no_critic",
            "shallow_contract_applicable": True,
            "shallow_contract_passed": False,
        },
    ]
    summary = module._shallow_contract_summary(rows)
    assert summary["run_count"] == 3
    assert summary["applicable_count"] == 3
    assert summary["passed_count"] == 1
    by_condition = {row["condition"]: row for row in summary["by_condition"]}
    assert by_condition["spec2vision"]["passed_count"] == 1
    assert by_condition["spec2vision"]["strict_pass_rate_pct"] == 50.0
    assert by_condition["spec2vision_no_critic"]["strict_pass_rate_pct"] == 0.0


def test_render_markdown_includes_scope_and_shallow_contract_sections() -> None:
    module = _load_module()
    markdown = module._render_markdown(
        summary={
            "generated_at": "2026-04-13T00:00:00+00:00",
            "artifact_root": "artifacts/spec2vision",
            "runs_root": "artifacts/spec2vision/runs/demo",
            "runs_roots": ["artifacts/spec2vision/runs/demo"],
            "config_path": "research/cv-bench/experiments/paper_experiment.yaml",
            "run_count": 2,
            "run_window": {
                "start": "2026-04-13T00:00:00+00:00",
                "end": "2026-04-13T01:00:00+00:00",
            },
            "experiment_scope": {
                "analyzed_task_count": 1,
                "analyzed_condition_task_cells": 2,
                "expected_task_ids": ["paper-001", "paper-002"],
                "analyzed_task_ids": ["paper-001"],
                "repeat_config_declared": {"repeat_count": 2},
                "repeat_config_observed": {
                    "effective_repeat_count": 5,
                    "observed_repeats_per_cell_min": 5,
                    "observed_repeats_per_cell_max": 5,
                },
            },
            "inventory": {},
            "normalized_semantics": [],
            "conditions": {
                "spec2vision": {
                    "run_count": 1,
                    "transport_completed_rate": {
                        "known": 1,
                        "true": 1,
                        "false": 0,
                        "rate_pct": 100.0,
                        "ci_low_pct": 20.0,
                        "ci_high_pct": 100.0,
                    },
                    "artifact_complete_rate": {
                        "known": 1,
                        "true": 1,
                        "false": 0,
                        "rate_pct": 100.0,
                        "ci_low_pct": 20.0,
                        "ci_high_pct": 100.0,
                    },
                    "core_runnable_rate": {
                        "known": 1,
                        "true": 1,
                        "false": 0,
                        "rate_pct": 100.0,
                        "ci_low_pct": 20.0,
                        "ci_high_pct": 100.0,
                    },
                    "generated_tests_passed_rate": {
                        "known": 1,
                        "true": 1,
                        "false": 0,
                        "rate_pct": 100.0,
                        "ci_low_pct": 20.0,
                        "ci_high_pct": 100.0,
                    },
                    "full_test_success_rate": {
                        "known": 1,
                        "true": 1,
                        "false": 0,
                        "rate_pct": 100.0,
                        "ci_low_pct": 20.0,
                        "ci_high_pct": 100.0,
                    },
                    "strict_delivery_success_rate": {
                        "known": 1,
                        "true": 1,
                        "false": 0,
                        "rate_pct": 100.0,
                        "ci_low_pct": 20.0,
                        "ci_high_pct": 100.0,
                    },
                    "advisory_warning_rate": {
                        "known": 1,
                        "true": 0,
                        "false": 1,
                        "rate_pct": 0.0,
                        "ci_low_pct": 0.0,
                        "ci_high_pct": 80.0,
                    },
                    "dominant_blocker_codes": {},
                    "dominant_diagnostic_codes": {},
                    "success_review_markers": 0,
                }
            },
            "shallow_contract": {
                "passed_count": 1,
                "applicable_count": 2,
                "by_condition": [
                    {
                        "condition": "spec2vision",
                        "run_count": 1,
                        "applicable_count": 1,
                        "passed_count": 1,
                        "strict_pass_rate_pct": 100.0,
                    },
                ],
            },
            "fairness_summary": {"shared": [], "not_shared": []},
            "ablation_summary": {
                "present": False,
                "condition_label": "spec2vision_no_critic",
                "comparison_rows": [],
            },
            "per_task": [],
            "repeat_stability": [],
            "wave_aggregate": {"wave_count": 0, "waves": []},
            "budget_summary": {"by_condition": [], "primary_role_budget": []},
            "coding_best_attempt": {
                "run_count": 0,
                "regressed_after_best_attempt_count": 0,
            },
            "stress_signals": {"by_run": [], "by_condition": []},
            "critic_value_analysis": {
                "paired_stats": [],
                "cases": [],
                "case_studies": [],
            },
            "semantic_alignment_coverage": {},
            "run_contract_checks": [],
            "stale_summary_check": {"stale_references": [], "reference_count": 0},
        }
    )
    assert "Analyzed task count" in markdown
    assert "Analyzed condition-task cells" in markdown
    assert "Expected task count from config" in markdown
    assert "Missing analyzed task ids relative to config: `paper-002`" in markdown
    assert "## Shallow-Contract Gate" in markdown
    assert "strict_delivery_success" in markdown
    assert "5 repeats per task-condition cell" in markdown
