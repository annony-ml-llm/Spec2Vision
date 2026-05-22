from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from types import ModuleType


def _repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("unable to locate repository root")


def _load_extract_module() -> ModuleType:
    module_path = _repo_root() / "research" / "analysis" / "extract_metrics.py"
    spec = importlib.util.spec_from_file_location("extract_metrics_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_extract_metrics_writes_paper_tables_without_annotations(
    tmp_path: Path,
) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    runs_root = artifact_root / "runs"

    run_success = runs_root / "run-success-001"
    run_failed = runs_root / "run-failed-001"
    _write_json(
        run_success / "run.json",
        {
            "run_id": "run-success-001",
            "task_id": "paper-001",
            "status": "completed",
            "config_snapshot": {"mode": "spec2vision"},
            "steps": [
                {
                    "duration_ms": 1200.0,
                    "input_summary": {
                        "estimated_tokens_prompt": 200,
                        "estimated_tokens_output": 100,
                    },
                }
            ],
            "validation_findings": [],
        },
    )
    _write_json(
        run_failed / "run.json",
        {
            "run_id": "run-failed-001",
            "task_id": "paper-001",
            "status": "failed",
            "config_snapshot": {"mode": "spec2vision"},
            "steps": [
                {
                    "duration_ms": 1000.0,
                    "input_summary": {
                        "estimated_tokens_prompt": 150,
                        "estimated_tokens_output": 80,
                    },
                }
            ],
            "validation_findings": [
                {
                    "severity": "error",
                    "category": "EVAL_REQUIRED_METRIC_MISSING",
                    "message": "required metric missing",
                    "source": "verification",
                }
            ],
        },
    )
    _write_json(
        run_failed / "failure_summary.json",
        {
            "auto_primary_category": "evaluation_misalignment",
            "auto_secondary_categories": ["execution_failure"],
            "confidence": 0.88,
            "dominant_stage": "verification",
            "dominant_finding_codes": ["EVAL_REQUIRED_METRIC_MISSING"],
        },
    )

    output_path = tmp_path / "research" / "analysis" / "summary_tables.csv"
    row = module.extract_metrics(
        artifact_root=artifact_root,
        output_path=output_path,
        task_id_filter="paper-001",
        catalog_path=None,
        annotations_path=tmp_path / "missing_annotations.jsonl",
    )

    assert row["total_runs"] == 2
    assert row["failed_runs"] == 1
    for key in (
        "success_rates_csv",
        "failure_frequencies_csv",
        "failure_by_stage_csv",
        "time_token_csv",
        "dominant_failures_csv",
        "headline_rates_by_condition_csv",
    ):
        assert Path(str(row[key])).exists()

    success_rows = _read_csv_rows(Path(str(row["success_rates_csv"])))
    assert len(success_rows) == 1
    assert success_rows[0]["success_rate_pct"] == "50.0"

    failure_rows = _read_csv_rows(Path(str(row["failure_frequencies_csv"])))
    assert len(failure_rows) == 1
    assert failure_rows[0]["failure_category"] == "evaluation_misalignment"
    assert row["semantic_alignment_known_runs"] == 0
    assert row["pct_known_runs_semantically_aligned"] == 0.0


def test_label_precedence_prefers_manual_final_label(tmp_path: Path) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_dir = artifact_root / "runs" / "run-precedence-001"
    _write_json(
        run_dir / "run.json",
        {
            "run_id": "run-precedence-001",
            "task_id": "paper-002",
            "status": "failed",
            "config_snapshot": {"mode": "spec2vision"},
            "validation_findings": [
                {
                    "severity": "error",
                    "category": "RUNTIME_IMPORT_ERROR",
                    "message": "import failed",
                    "source": "tester",
                }
            ],
        },
    )
    _write_json(
        run_dir / "failure_summary.json",
        {
            "auto_primary_category": "integration_failure",
            "confidence": 0.72,
            "dominant_stage": "tester",
            "dominant_finding_codes": ["RUNTIME_IMPORT_ERROR"],
        },
    )
    annotations_path = tmp_path / "run_failures.jsonl"
    annotations_path.write_text(
        json.dumps(
            {
                "run_id": "run-precedence-001",
                "category": "spec_violation",
                "confidence": 0.95,
            },
            ensure_ascii=True,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    output_path = tmp_path / "research" / "analysis" / "summary_tables.csv"
    row = module.extract_metrics(
        artifact_root=artifact_root,
        output_path=output_path,
        task_id_filter=None,
        catalog_path=None,
        annotations_path=annotations_path,
    )
    assert row["label_source_final"] == 1
    assert row["label_source_auto"] == 0

    failure_rows = _read_csv_rows(Path(str(row["failure_frequencies_csv"])))
    assert len(failure_rows) == 1
    assert failure_rows[0]["failure_category"] == "spec_violation"


def test_no_annotations_uses_fallback_deterministically(tmp_path: Path) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_dir = artifact_root / "runs" / "run-fallback-001"
    _write_json(
        run_dir / "run.json",
        {
            "run_id": "run-fallback-001",
            "task_id": "paper-003",
            "status": "failed",
            "config_snapshot": {"mode": "naive_prompt"},
            "validation_findings": [
                {
                    "severity": "error",
                    "category": "PYTEST_FAILED",
                    "message": "pytest failed",
                    "source": "tester",
                }
            ],
        },
    )
    output_path = tmp_path / "research" / "analysis" / "summary_tables.csv"
    first = module.extract_metrics(
        artifact_root=artifact_root,
        output_path=output_path,
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "none.jsonl",
    )
    second = module.extract_metrics(
        artifact_root=artifact_root,
        output_path=output_path,
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "none.jsonl",
    )
    assert first == second
    assert first["label_source_fallback"] == 1

    first_rows = _read_csv_rows(Path(str(first["failure_frequencies_csv"])))
    second_rows = _read_csv_rows(Path(str(second["failure_frequencies_csv"])))
    assert first_rows == second_rows


def test_extract_metrics_prefers_run_outcome_when_present(tmp_path: Path) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_dir = artifact_root / "runs" / "run-outcome-001"
    _write_json(
        run_dir / "run.json",
        {
            "run_id": "run-outcome-001",
            "task_id": "paper-004",
            "status": "completed",
            "config_snapshot": {"mode": "spec2vision"},
            "validation_findings": [],
        },
    )
    generator_main = (
        run_dir / "roles" / "generator" / "generator" / "src" / "project" / "main.py"
    )
    generator_main.parent.mkdir(parents=True, exist_ok=True)
    generator_main.write_text("print('ok')\n", encoding="utf-8", newline="\n")
    tester_report = run_dir / "roles" / "tester" / "tester" / "test_report.json"
    _write_json(tester_report, {"status": "passed"})
    _write_json(
        run_dir / "run_outcome.json",
        {
            "artifact_complete": False,
            "required_generator_artifacts_present": False,
            "required_tester_artifacts_present": False,
            "generator_static_checks_ran": False,
            "generator_importable": False,
            "tests_generated": False,
            "tests_executed": False,
            "tests_passed": False,
            "pipeline_runnable": False,
            "spec_constraints_heuristically_satisfied": False,
            "dominant_failure_code": None,
            "dominant_stage": None,
            "task_semantically_aligned": False,
        },
    )

    row = module.extract_metrics(
        artifact_root=artifact_root,
        output_path=tmp_path / "research" / "analysis" / "summary_tables.csv",
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "missing.jsonl",
    )
    assert row["pct_runs_executable_code"] == 0.0
    assert row["pct_runs_tests_executed"] == 0.0
    assert row["pct_runs_spec_constraints_satisfied"] == 0.0
    assert row["semantic_alignment_known_runs"] == 1
    assert row["pct_known_runs_semantically_aligned"] == 0.0


def test_extract_metrics_keeps_legacy_fallback_without_run_outcome(
    tmp_path: Path,
) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_dir = artifact_root / "runs" / "run-legacy-001"
    _write_json(
        run_dir / "run.json",
        {
            "run_id": "run-legacy-001",
            "task_id": "paper-005",
            "status": "completed",
            "config_snapshot": {"mode": "spec2vision"},
            "validation_findings": [],
        },
    )
    generator_main = (
        run_dir / "roles" / "generator" / "generator" / "src" / "project" / "main.py"
    )
    generator_main.parent.mkdir(parents=True, exist_ok=True)
    generator_main.write_text("print('ok')\n", encoding="utf-8", newline="\n")
    tester_report = run_dir / "roles" / "tester" / "tester" / "test_report.json"
    _write_json(tester_report, {"status": "passed"})

    row = module.extract_metrics(
        artifact_root=artifact_root,
        output_path=tmp_path / "research" / "analysis" / "summary_tables.csv",
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "missing.jsonl",
    )
    assert row["pct_runs_executable_code"] == 100.0
    assert row["pct_runs_tests_executed"] == 100.0
    assert row["pct_runs_spec_constraints_satisfied"] == 100.0


def test_extract_metrics_supports_canonical_phase2_fallback_paths(
    tmp_path: Path,
) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_dir = artifact_root / "runs" / "run-canonical-001"
    _write_json(
        run_dir / "run.json",
        {
            "run_id": "run-canonical-001",
            "task_id": "paper-006",
            "status": "completed",
            "config_snapshot": {"mode": "spec2vision"},
            "validation_findings": [],
        },
    )
    generator_main = run_dir / "roles" / "generator" / "src" / "project" / "main.py"
    generator_main.parent.mkdir(parents=True, exist_ok=True)
    generator_main.write_text("print('ok')\n", encoding="utf-8", newline="\n")
    tester_report = run_dir / "roles" / "tester" / "test_report.json"
    _write_json(tester_report, {"status": "passed"})

    row = module.extract_metrics(
        artifact_root=artifact_root,
        output_path=tmp_path / "research" / "analysis" / "summary_tables.csv",
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "missing.jsonl",
    )
    assert row["pct_runs_executable_code"] == 100.0
    assert row["pct_runs_tests_executed"] == 100.0


def test_extract_metrics_tracks_semantic_alignment_from_run_outcome(
    tmp_path: Path,
) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_aligned = artifact_root / "runs" / "run-semantic-001"
    run_misaligned = artifact_root / "runs" / "run-semantic-002"
    _write_json(
        run_aligned / "run.json",
        {
            "run_id": "run-semantic-001",
            "task_id": "paper-001",
            "status": "completed",
            "config_snapshot": {"mode": "naive_prompt"},
            "validation_findings": [],
        },
    )
    _write_json(
        run_aligned / "run_outcome.json",
        {
            "task_semantically_aligned": True,
        },
    )
    _write_json(
        run_misaligned / "run.json",
        {
            "run_id": "run-semantic-002",
            "task_id": "paper-001",
            "status": "completed",
            "config_snapshot": {"mode": "naive_prompt"},
            "validation_findings": [],
        },
    )
    _write_json(
        run_misaligned / "run_outcome.json",
        {
            "task_semantically_aligned": False,
        },
    )

    row = module.extract_metrics(
        artifact_root=artifact_root,
        output_path=tmp_path / "research" / "analysis" / "summary_tables.csv",
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "missing.jsonl",
    )
    assert row["semantic_alignment_known_runs"] == 2
    assert row["pct_known_runs_semantically_aligned"] == 50.0


def test_extract_metrics_preserves_primary_variant_condition_labels_and_intervals(
    tmp_path: Path,
) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_dir = artifact_root / "runs" / "run-primary-variant-001"
    _write_json(
        run_dir / "run.json",
        {
            "run_id": "run-primary-variant-001",
            "task_id": "paper-010",
            "status": "completed",
            "config_snapshot": {
                "condition_label": "spec2vision_no_critic",
            },
            "validation_findings": [],
        },
    )
    _write_json(
        run_dir / "run_outcome.json",
        {
            "artifact_complete": True,
            "pipeline_runnable": True,
            "generated_tests_passed": True,
            "task_semantically_aligned": True,
            "semantic_alignment_status": "aligned",
        },
    )
    _write_json(
        run_dir / "failure_summary.json",
        {
            "auto_primary_category": "none",
            "dominant_stage": "verification_meta",
            "dominant_finding_codes": [],
        },
    )

    row = module.extract_metrics(
        artifact_root=artifact_root,
        output_path=tmp_path / "research" / "analysis" / "summary_tables.csv",
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "missing.jsonl",
    )

    normalized_rows = _read_csv_rows(Path(str(row["normalized_outcomes_csv"])))
    assert normalized_rows[0]["mode"] == "spec2vision_no_critic"
    headline_rows = _read_csv_rows(Path(str(row["headline_rates_by_condition_csv"])))
    core_row = next(
        item
        for item in headline_rows
        if item["mode"] == "spec2vision_no_critic" and item["metric"] == "core_runnable"
    )
    assert core_row["true_runs"] == "1"
    assert core_row["known_runs"] == "1"
    assert core_row["ci_method"] == "wilson"


def test_extract_metrics_uses_bundle_local_metadata_for_preserved_grouped_runs(
    tmp_path: Path,
) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    runs_root = artifact_root / "runs" / "command-paper-experiment-test"
    run_completed = runs_root / "run-preserved-001"
    run_failed = runs_root / "run-preserved-002"

    _write_json(
        run_completed / "manifest.json",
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
        run_completed / "experiment" / "experiment_manifest.json",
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
        run_completed / "run_outcome.json",
        {
            "artifact_complete": True,
            "pipeline_runnable": True,
            "generated_tests_passed": True,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": True,
            "dominant_failure_code": None,
            "dominant_stage": None,
            "dominant_diagnostic_code": "RUNTIME_IMPORT_ERROR",
            "dominant_diagnostic_stage": "tester",
        },
    )
    _write_json(
        run_completed / "failure_summary.json",
        {
            "run_id": "run-preserved-001",
            "task_id": "paper-001",
            "run_status": "completed",
            "dominant_stage": "tester",
            "dominant_finding_codes": ["RUNTIME_IMPORT_ERROR"],
            "auto_primary_category": None,
        },
    )
    _write_text(run_completed / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        run_completed / "semantic_eval.json",
        {
            "task_id": "paper-001",
            "status": "aligned",
            "aligned": True,
        },
    )

    _write_json(
        run_failed / "manifest.json",
        {
            "run_id": "run-preserved-002",
            "timestamps": {
                "run_created_at": "2026-03-31T00:10:00+00:00",
                "run_updated_at": "2026-03-31T00:15:00+00:00",
            },
            "artifacts": [],
        },
    )
    _write_json(
        run_failed / "experiment" / "experiment_manifest.json",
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
        run_failed / "run_outcome.json",
        {
            "artifact_complete": False,
            "pipeline_runnable": False,
            "generated_tests_passed": False,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": False,
            "dominant_failure_code": "INTEGRATION_FAILURE",
            "dominant_stage": "tester",
            "dominant_diagnostic_code": "INTEGRATION_FAILURE",
            "dominant_diagnostic_stage": "tester",
        },
    )
    _write_json(
        run_failed / "failure_summary.json",
        {
            "run_id": "run-preserved-002",
            "task_id": "paper-001",
            "run_status": "failed",
            "dominant_stage": "tester",
            "dominant_finding_codes": ["INTEGRATION_FAILURE"],
            "auto_primary_category": "integration_failure",
        },
    )
    _write_text(run_failed / "failure_summary.md", "# Failure Summary\n")

    row = module.extract_metrics(
        artifact_root=artifact_root,
        runs_root=runs_root,
        output_path=tmp_path / "research" / "analysis" / "summary_tables.csv",
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "missing.jsonl",
    )

    assert row["total_runs"] == 2
    assert row["failed_runs"] == 1
    assert row["semantic_alignment_known_runs"] == 1
    assert row["pct_known_runs_semantically_aligned"] == 100.0
    assert row["pct_runs_transport_completed"] == 50.0

    normalized_rows = _read_csv_rows(Path(str(row["normalized_outcomes_csv"])))
    completed_row = next(
        item for item in normalized_rows if item["run_id"] == "run-preserved-001"
    )
    failed_row = next(
        item for item in normalized_rows if item["run_id"] == "run-preserved-002"
    )

    assert completed_row["mode"] == "spec2vision_no_critic"
    assert completed_row["status"] == "completed"
    assert completed_row["transport_completed"] == "True"
    assert completed_row["advisory_warning_present"] == "True"
    assert completed_row["dominant_blocker_code"] == ""
    assert completed_row["dominant_diagnostic_code"] == "RUNTIME_IMPORT_ERROR"

    assert failed_row["mode"] == "spec2vision"
    assert failed_row["status"] == "failed"
    assert failed_row["transport_completed"] == "False"
    assert failed_row["dominant_blocker_code"] == "INTEGRATION_FAILURE"
    assert failed_row["dominant_diagnostic_code"] == "INTEGRATION_FAILURE"


def test_extract_metrics_discovers_grouped_run_directories(tmp_path: Path) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_dir = (
        artifact_root
        / "runs"
        / "command-paper-experiment-20260324t000000z-ab12cd"
        / "run-grouped-001"
    )
    _write_json(
        run_dir / "run.json",
        {
            "run_id": "run-grouped-001",
            "task_id": "paper-010",
            "status": "completed",
            "config_snapshot": {"mode": "spec2vision"},
            "validation_findings": [],
        },
    )
    _write_json(
        run_dir / "run_outcome.json",
        {
            "pipeline_runnable": True,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": True,
            "spec_constraints_heuristically_satisfied": True,
        },
    )

    row = module.extract_metrics(
        artifact_root=artifact_root,
        output_path=tmp_path / "research" / "analysis" / "summary_tables.csv",
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "missing.jsonl",
    )
    assert row["total_runs"] == 1
    assert row["failed_runs"] == 0


def test_extract_metrics_emits_normalized_budget_and_best_attempt_tables(
    tmp_path: Path,
) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    runs_root = artifact_root / "runs" / "command-paper-experiment-test"

    primary_dir = runs_root / "run-primary-001"
    _write_json(
        primary_dir / "run.json",
        {
            "run_id": "run-primary-001",
            "task_id": "paper-011",
            "status": "completed",
            "config_snapshot": {"mode": "spec2vision"},
            "validation_findings": [
                {
                    "severity": "error",
                    "code": "PYTEST_FAILED",
                    "message": "generated pytest failed",
                    "source": "tester",
                    "stage": "tester",
                    "evidence_refs": ["roles/tester/test_report.json"],
                    "remediation_hint": "Tighten generated smoke tests.",
                }
            ],
            "steps": [
                {
                    "role": "tester",
                    "duration_ms": 1500.0,
                    "input_summary": {
                        "estimated_tokens_prompt": 120,
                        "estimated_tokens_output": 30,
                        "llm_call_count": 1,
                        "llm_total_tokens": 150,
                        "llm_tokens_estimated": False,
                    },
                }
            ],
        },
    )
    _write_json(
        primary_dir / "run_outcome.json",
        {
            "artifact_complete": True,
            "pipeline_runnable": True,
            "core_checks_passed": True,
            "generated_tests_passed": False,
            "tests_passed": True,
            "tests_generated": True,
            "tests_executed": True,
            "dominant_failure_code": "PYTEST_FAILED",
            "dominant_stage": "tester",
        },
    )
    _write_json(
        primary_dir / "failure_summary.json",
        {
            "auto_primary_category": "execution_failure",
            "dominant_stage": "tester",
            "dominant_finding_codes": ["PYTEST_FAILED"],
            "task_id": "paper-011",
            "evidence_refs": ["roles/tester/test_report.json"],
        },
    )
    _write_json(primary_dir / "manifest.json", {"artifacts": []})
    _write_text(primary_dir / "failure_summary.md", "# Failure Summary\n")

    coding_dir = runs_root / "baseline-coding-001"
    _write_json(
        coding_dir / "run.json",
        {
            "run_id": "baseline-coding-001",
            "task_id": "paper-012",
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
                        "estimated_tokens_output": 10,
                        "llm_call_count": 1,
                        "llm_total_tokens": 50,
                        "llm_tokens_estimated": False,
                    },
                },
                {
                    "role": "coding_agent",
                    "duration_ms": 700.0,
                    "input_summary": {
                        "estimated_tokens_prompt": 45,
                        "estimated_tokens_output": 15,
                        "llm_call_count": 1,
                        "llm_total_tokens": 60,
                        "llm_tokens_estimated": False,
                    },
                },
            ],
        },
    )
    _write_json(
        coding_dir / "run_outcome.json",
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
    _write_json(
        coding_dir / "failure_summary.json",
        {
            "auto_primary_category": "execution_failure",
            "dominant_stage": "coding_agent",
            "dominant_finding_codes": ["PYTEST_FAILED"],
            "task_id": "paper-012",
        },
    )
    _write_json(coding_dir / "manifest.json", {"artifacts": []})
    _write_text(coding_dir / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        coding_dir / "baselines" / "coding_agent" / "run.json",
        {
            "run_id": "baseline-coding-001",
            "task_id": "paper-012",
            "status": "failed",
            "evaluated_attempt_index": 0,
            "last_attempt_failure_code": "PYTEST_FAILED",
            "terminal_failure_code": "PYTEST_FAILED",
        },
    )
    _write_json(
        coding_dir / "baselines" / "coding_agent" / "trace.json",
        {
            "run_id": "baseline-coding-001",
            "task_id": "paper-012",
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

    row = module.extract_metrics(
        artifact_root=artifact_root,
        runs_root=runs_root,
        output_path=tmp_path / "research" / "analysis" / "summary_tables.csv",
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "missing.jsonl",
    )

    normalized_rows = _read_csv_rows(Path(str(row["normalized_outcomes_csv"])))
    primary_row = next(
        item for item in normalized_rows if item["run_id"] == "run-primary-001"
    )
    assert primary_row["transport_completed"] == "True"
    assert primary_row["core_runnable"] == "True"
    assert primary_row["generated_tests_passed"] == "False"
    assert primary_row["full_test_success"] == "False"
    assert primary_row["dominant_blocker_code"] == ""
    assert primary_row["dominant_diagnostic_code"] == "PYTEST_FAILED"

    budget_rows = _read_csv_rows(Path(str(row["budget_by_condition_csv"])))
    coding_budget = next(item for item in budget_rows if item["mode"] == "coding_agent")
    assert coding_budget["total_tokens"] == "110"
    assert coding_budget["tokens_per_completed_run"] == ""
    assert coding_budget["tokens_per_core_runnable_run"] == "110.0"

    best_attempt_rows = _read_csv_rows(Path(str(row["coding_best_attempts_csv"])))
    assert len(best_attempt_rows) == 1
    assert best_attempt_rows[0]["best_attempt_full_test_success"] == "True"
    assert best_attempt_rows[0]["terminal_full_test_success"] == "False"
    assert best_attempt_rows[0]["regressed_after_best_attempt"] == "True"

    diagnostic_rows = _read_csv_rows(Path(str(row["diagnostic_quality_csv"])))
    primary_diagnostic = next(
        item for item in diagnostic_rows if item["run_id"] == "run-primary-001"
    )
    assert primary_diagnostic["has_evidence_refs"] == "True"
    assert primary_diagnostic["has_remediation_hint"] == "True"


def test_extract_metrics_includes_single_agent_fullspec_in_budget_and_outcomes(
    tmp_path: Path,
) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_dir = artifact_root / "runs" / "baseline-fullspec-001"

    _write_json(
        run_dir / "run.json",
        {
            "run_id": "baseline-fullspec-001",
            "task_id": "paper-013",
            "status": "completed",
            "config_snapshot": {"mode": "single_agent_fullspec"},
            "validation_findings": [],
        },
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
            "dominant_stage": "single_agent_fullspec",
            "task_semantically_aligned": True,
            "semantic_alignment_status": "aligned",
        },
    )
    _write_json(
        run_dir / "failure_summary.json",
        {
            "dominant_stage": "single_agent_fullspec",
            "dominant_finding_codes": [],
            "task_id": "paper-013",
        },
    )
    _write_text(run_dir / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        run_dir / "manifest.json",
        {
            "artifacts": [
                {"relative_path": "run_outcome.json"},
                {"relative_path": "failure_summary.json"},
                {"relative_path": "baselines/single_agent_fullspec/run.json"},
                {"relative_path": "baselines/single_agent_fullspec/trace.json"},
            ]
        },
    )
    _write_json(
        run_dir / "baselines" / "single_agent_fullspec" / "run.json",
        {
            "run_id": "baseline-fullspec-001",
            "task_id": "paper-013",
            "status": "completed",
            "evaluated_attempt_index": 0,
            "last_attempt_failure_code": None,
            "terminal_failure_code": None,
        },
    )
    _write_json(
        run_dir / "baselines" / "single_agent_fullspec" / "trace.json",
        {
            "run_id": "baseline-fullspec-001",
            "task_id": "paper-013",
            "mode": "single_agent_fullspec",
            "status": "success",
            "duration_ms": 900.0,
            "llm_totals": {
                "prompt_tokens": 70,
                "completion_tokens": 30,
            },
            "attempts": [
                {
                    "attempt": 0,
                    "status": "success",
                    "failure_code": None,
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

    row = module.extract_metrics(
        artifact_root=artifact_root,
        output_path=tmp_path / "research" / "analysis" / "summary_tables.csv",
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "missing.jsonl",
    )

    normalized_rows = _read_csv_rows(Path(str(row["normalized_outcomes_csv"])))
    fullspec_row = next(
        item for item in normalized_rows if item["run_id"] == "baseline-fullspec-001"
    )
    assert fullspec_row["mode"] == "single_agent_fullspec"
    assert fullspec_row["core_runnable"] == "True"
    assert fullspec_row["generated_tests_passed"] == "True"
    assert fullspec_row["full_test_success"] == "True"
    assert fullspec_row["advisory_warning_present"] == "False"
    assert fullspec_row["dominant_blocker_code"] == ""
    assert fullspec_row["dominant_diagnostic_code"] == ""

    budget_rows = _read_csv_rows(Path(str(row["budget_by_condition_csv"])))
    fullspec_budget = next(
        item for item in budget_rows if item["mode"] == "single_agent_fullspec"
    )
    assert fullspec_budget["total_tokens"] == "100"
    assert fullspec_budget["tokens_per_completed_run"] == "100.0"


def test_extract_metrics_includes_spec_aware_coding_baseline_in_outputs(
    tmp_path: Path,
) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_dir = artifact_root / "runs" / "baseline-coding-spec-aware-001"

    _write_json(
        run_dir / "run.json",
        {
            "run_id": "baseline-coding-spec-aware-001",
            "task_id": "paper-014",
            "status": "completed",
            "config_snapshot": {"mode": "coding_agent_spec_aware"},
            "validation_findings": [],
        },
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
            "task_semantically_aligned": True,
            "semantic_alignment_status": "aligned",
        },
    )
    _write_json(
        run_dir / "failure_summary.json",
        {
            "dominant_stage": "coding_agent_spec_aware",
            "dominant_finding_codes": [],
            "task_id": "paper-014",
        },
    )
    _write_text(run_dir / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        run_dir / "manifest.json",
        {
            "artifacts": [
                {"relative_path": "run_outcome.json"},
                {"relative_path": "failure_summary.json"},
                {"relative_path": "baselines/coding_agent_spec_aware/run.json"},
                {"relative_path": "baselines/coding_agent_spec_aware/trace.json"},
            ]
        },
    )
    _write_json(
        run_dir / "baselines" / "coding_agent_spec_aware" / "run.json",
        {
            "run_id": "baseline-coding-spec-aware-001",
            "task_id": "paper-014",
            "status": "completed",
            "evaluated_attempt_index": 0,
            "last_attempt_failure_code": None,
            "terminal_failure_code": None,
        },
    )
    _write_json(
        run_dir / "baselines" / "coding_agent_spec_aware" / "trace.json",
        {
            "run_id": "baseline-coding-spec-aware-001",
            "task_id": "paper-014",
            "mode": "coding_agent_spec_aware",
            "status": "success",
            "duration_ms": 750.0,
            "llm_totals": {
                "prompt_tokens": 90,
                "completion_tokens": 40,
            },
            "attempts": [
                {
                    "attempt": 0,
                    "status": "success",
                    "failure_code": None,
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

    row = module.extract_metrics(
        artifact_root=artifact_root,
        output_path=tmp_path / "research" / "analysis" / "summary_tables.csv",
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "missing.jsonl",
    )

    normalized_rows = _read_csv_rows(Path(str(row["normalized_outcomes_csv"])))
    spec_aware_row = next(
        item
        for item in normalized_rows
        if item["run_id"] == "baseline-coding-spec-aware-001"
    )
    assert spec_aware_row["mode"] == "coding_agent_spec_aware"
    assert spec_aware_row["core_runnable"] == "True"
    assert spec_aware_row["generated_tests_passed"] == "True"
    assert spec_aware_row["full_test_success"] == "True"

    budget_rows = _read_csv_rows(Path(str(row["budget_by_condition_csv"])))
    budget_row = next(
        item for item in budget_rows if item["mode"] == "coding_agent_spec_aware"
    )
    assert budget_row["total_tokens"] == "130"
    best_attempt_rows = _read_csv_rows(Path(str(row["coding_best_attempts_csv"])))
    best_attempt_row = next(
        item
        for item in best_attempt_rows
        if item["run_id"] == "baseline-coding-spec-aware-001"
    )
    assert best_attempt_row["mode"] == "coding_agent_spec_aware"


def test_extract_metrics_includes_source_spec_baseline_in_outputs(
    tmp_path: Path,
) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    run_dir = artifact_root / "runs" / "baseline-source-spec-001"

    _write_json(
        run_dir / "run.json",
        {
            "run_id": "baseline-source-spec-001",
            "task_id": "paper-015",
            "status": "completed",
            "config_snapshot": {"mode": "single_agent_source_spec"},
            "validation_findings": [],
        },
    )
    _write_json(
        run_dir / "run_outcome.json",
        {
            "artifact_complete": True,
            "core_checks_passed": True,
            "generated_tests_passed": True,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": True,
            "pipeline_runnable": True,
            "dominant_failure_code": None,
            "dominant_stage": "single_agent_source_spec",
            "task_semantically_aligned": True,
            "semantic_alignment_status": "aligned",
        },
    )
    _write_json(
        run_dir / "shallow_contract_report.json",
        {
            "applicable": True,
            "passed": False,
            "findings": [{"code": "OUTPUT_FORMAT_MISMATCH"}],
        },
    )
    _write_json(
        run_dir / "failure_summary.json",
        {
            "dominant_stage": "single_agent_source_spec",
            "dominant_finding_codes": [],
            "task_id": "paper-015",
        },
    )
    _write_text(run_dir / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        run_dir / "manifest.json",
        {
            "artifacts": [
                {"relative_path": "run_outcome.json"},
                {"relative_path": "failure_summary.json"},
                {"relative_path": "baselines/single_agent_source_spec/run.json"},
                {"relative_path": "baselines/single_agent_source_spec/trace.json"},
            ]
        },
    )
    _write_json(
        run_dir / "baselines" / "single_agent_source_spec" / "run.json",
        {
            "run_id": "baseline-source-spec-001",
            "task_id": "paper-015",
            "status": "completed",
            "evaluated_attempt_index": 0,
            "last_attempt_failure_code": None,
            "terminal_failure_code": None,
        },
    )
    _write_json(
        run_dir / "baselines" / "single_agent_source_spec" / "trace.json",
        {
            "run_id": "baseline-source-spec-001",
            "task_id": "paper-015",
            "mode": "single_agent_source_spec",
            "status": "success",
            "duration_ms": 820.0,
            "llm_totals": {
                "prompt_tokens": 95,
                "completion_tokens": 45,
            },
            "attempts": [
                {
                    "attempt": 0,
                    "status": "success",
                    "failure_code": None,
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

    row = module.extract_metrics(
        artifact_root=artifact_root,
        output_path=tmp_path / "research" / "analysis" / "summary_tables.csv",
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "missing.jsonl",
    )

    normalized_rows = _read_csv_rows(Path(str(row["normalized_outcomes_csv"])))
    source_spec_row = next(
        item for item in normalized_rows if item["run_id"] == "baseline-source-spec-001"
    )
    assert source_spec_row["mode"] == "single_agent_source_spec"
    assert source_spec_row["core_runnable"] == "True"
    assert source_spec_row["generated_tests_passed"] == "True"
    assert source_spec_row["full_test_success"] == "True"
    assert source_spec_row["strict_contract_success"] == "False"
    assert source_spec_row["strict_delivery_success"] == "False"
    assert source_spec_row["raw_tests_passed"] == "True"

    headline_rows = _read_csv_rows(Path(str(row["headline_rates_by_condition_csv"])))
    full_success_row = next(
        item
        for item in headline_rows
        if item["mode"] == "single_agent_source_spec"
        and item["metric"] == "full_test_success"
    )
    strict_delivery_row = next(
        item
        for item in headline_rows
        if item["mode"] == "single_agent_source_spec"
        and item["metric"] == "strict_delivery_success"
    )
    assert full_success_row["known_runs"] == "1"
    assert full_success_row["true_runs"] == "1"
    assert strict_delivery_row["known_runs"] == "1"
    assert strict_delivery_row["true_runs"] == "0"

    budget_rows = _read_csv_rows(Path(str(row["budget_by_condition_csv"])))
    budget_row = next(
        item for item in budget_rows if item["mode"] == "single_agent_source_spec"
    )
    assert budget_row["total_tokens"] == "140"
    best_attempt_rows = _read_csv_rows(Path(str(row["coding_best_attempts_csv"])))
    best_attempt_row = next(
        item
        for item in best_attempt_rows
        if item["run_id"] == "baseline-source-spec-001"
    )
    assert best_attempt_row["mode"] == "single_agent_source_spec"


def test_extract_metrics_emits_stress_signal_tables_with_profile_aware_fields(
    tmp_path: Path,
) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    runs_root = artifact_root / "runs"

    primary_dir = runs_root / "run-stress-primary-001"
    _write_json(
        primary_dir / "run.json",
        {
            "run_id": "run-stress-primary-001",
            "task_id": "paper-021",
            "status": "completed",
            "config_snapshot": {
                "condition_label": "spec2vision",
                "evaluation_profile": "critic_stress",
            },
            "validation_findings": [
                {
                    "severity": "warning",
                    "code": "INTEGRATION_FAILURE",
                    "message": "critic found mismatch",
                    "source": "critic",
                    "stage": "critic",
                    "remediation_hint": "Align evaluator output contract fields.",
                }
            ],
            "steps": [
                {
                    "role": "tester",
                    "attempt_index": 1,
                    "duration_ms": 800.0,
                    "input_summary": {
                        "estimated_tokens_prompt": 70,
                        "estimated_tokens_output": 30,
                    },
                }
            ],
        },
    )
    _write_json(
        primary_dir / "run_outcome.json",
        {
            "evaluation_profile": "critic_stress",
            "artifact_complete": True,
            "core_checks_passed": True,
            "generated_tests_passed": True,
            "tests_generated": True,
            "tests_executed": True,
            "tests_passed": True,
            "pipeline_runnable": True,
            "structural_repair_triggered": True,
            "structural_repair_attempt_count": 1,
            "structural_repair_resolved_fatal_findings": True,
            "repair_blocked_by_disabled_setting": False,
            "generator_retry_count": 1,
            "role_retry_count": 1,
            "dominant_failure_code": None,
            "dominant_stage": "verification_meta",
        },
    )
    _write_json(
        primary_dir / "failure_summary.json",
        {
            "auto_primary_category": None,
            "dominant_stage": "critic",
            "dominant_finding_codes": ["INTEGRATION_FAILURE"],
            "task_id": "paper-021",
        },
    )
    _write_text(primary_dir / "failure_summary.md", "# Failure Summary\n")

    coding_dir = runs_root / "baseline-coding-stress-001"
    _write_json(
        coding_dir / "run.json",
        {
            "run_id": "baseline-coding-stress-001",
            "task_id": "paper-022",
            "status": "completed",
            "config_snapshot": {
                "mode": "coding_agent",
                "evaluation_profile": "critic_stress",
            },
            "validation_findings": [
                {
                    "severity": "error",
                    "code": "LLM_OUTPUT_SCHEMA_INVALID",
                    "message": "schema contract violation on first attempt",
                    "source": "coding_agent_runner",
                    "stage": "coding_agent",
                }
            ],
            "steps": [],
        },
    )
    _write_json(
        coding_dir / "run_outcome.json",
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
            "dominant_stage": "coding_agent",
        },
    )
    _write_json(
        coding_dir / "failure_summary.json",
        {
            "auto_primary_category": None,
            "dominant_stage": "coding_agent",
            "dominant_finding_codes": [],
            "task_id": "paper-022",
        },
    )
    _write_text(coding_dir / "failure_summary.md", "# Failure Summary\n")
    _write_json(
        coding_dir / "baselines" / "coding_agent" / "trace.json",
        {
            "run_id": "baseline-coding-stress-001",
            "task_id": "paper-022",
            "attempts": [
                {
                    "attempt": 0,
                    "checks": {"tests_passed": False},
                },
                {
                    "attempt": 1,
                    "checks": {"tests_passed": True},
                },
            ],
        },
    )
    _write_json(
        coding_dir / "baselines" / "coding_agent" / "run.json",
        {
            "run_id": "baseline-coding-stress-001",
            "task_id": "paper-022",
            "status": "completed",
            "evaluated_attempt_index": 1,
        },
    )

    row = module.extract_metrics(
        artifact_root=artifact_root,
        runs_root=runs_root,
        output_path=tmp_path / "research" / "analysis" / "summary_tables.csv",
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "missing.jsonl",
    )

    stress_rows = _read_csv_rows(Path(str(row["stress_signals_csv"])))
    coding_stress_row = next(
        item for item in stress_rows if item["run_id"] == "baseline-coding-stress-001"
    )
    assert coding_stress_row["evaluation_profile"] == "critic_stress"
    assert coding_stress_row["first_pass_success"] == "False"
    assert coding_stress_row["repair_needed"] == "True"
    assert coding_stress_row["repair_success_after_first_failure"] == "True"
    assert coding_stress_row["structural_repair_triggered"] == "False"
    assert coding_stress_row["contract_violation_present"] == "True"

    stress_by_condition = _read_csv_rows(
        Path(str(row["stress_signals_by_condition_csv"]))
    )
    coding_condition = next(
        item
        for item in stress_by_condition
        if item["mode"] == "coding_agent"
        and item["evaluation_profile"] == "critic_stress"
    )
    assert coding_condition["repair_needed_rate_pct"] == "100.0"
    assert coding_condition["contract_violation_rate_pct"] == "100.0"
    assert coding_condition["structural_repair_triggered_rate_pct"] == "0.0"

    primary_condition = next(
        item
        for item in stress_by_condition
        if item["mode"] == "spec2vision"
        and item["evaluation_profile"] == "critic_stress"
    )
    assert primary_condition["structural_repair_triggered_rate_pct"] == "100.0"
    assert primary_condition["structural_repair_resolved_rate_pct"] == "100.0"
    assert primary_condition["mean_structural_repair_attempt_count"] == "1.0"
    assert primary_condition["mean_generator_retry_count"] == "1.0"
    assert primary_condition["mean_role_retry_count"] == "1.0"
    assert primary_condition["critic_detected_issue_rate_pct"] == "100.0"
    assert primary_condition["remediation_hint_rate_pct"] == "100.0"


def test_extract_metrics_emits_paired_critic_value_artifacts(tmp_path: Path) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    runs_root = artifact_root / "runs"

    with_critic = runs_root / "run-spec2vision-pair-001"
    _write_json(
        with_critic / "run.json",
        {
            "run_id": "run-spec2vision-pair-001",
            "task_id": "paper-030",
            "status": "completed",
            "repeat_index": 0,
            "repeat_count": 1,
            "repeat_seed": 111,
            "repeat_group_id": "phase2-paper:spec2vision:paper-030",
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
                    "message": "critic caught contract mismatch",
                    "remediation_hint": "fix contract fields",
                }
            ],
            "steps": [
                {
                    "role": "tester",
                    "attempt_index": 0,
                    "duration_ms": 10.0,
                    "input_summary": {
                        "estimated_tokens_prompt": 10,
                        "estimated_tokens_output": 5,
                    },
                }
            ],
        },
    )
    _write_json(
        with_critic / "run_outcome.json",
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
        with_critic / "failure_summary.json",
        {
            "auto_primary_category": None,
            "dominant_stage": "critic",
            "dominant_finding_codes": ["INTEGRATION_FAILURE"],
            "task_id": "paper-030",
        },
    )
    _write_text(with_critic / "failure_summary.md", "# Failure Summary\n")

    without_critic = runs_root / "run-spec2vision-no-critic-pair-001"
    _write_json(
        without_critic / "run.json",
        {
            "run_id": "run-spec2vision-no-critic-pair-001",
            "task_id": "paper-030",
            "status": "failed",
            "repeat_index": 0,
            "repeat_count": 1,
            "repeat_seed": 111,
            "repeat_group_id": "phase2-paper:spec2vision_no_critic:paper-030",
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
                    "message": "contract mismatch propagated",
                }
            ],
            "steps": [],
        },
    )
    _write_json(
        without_critic / "run_outcome.json",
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
        without_critic / "failure_summary.json",
        {
            "auto_primary_category": "integration_failure",
            "dominant_stage": "tester",
            "dominant_finding_codes": ["INTEGRATION_FAILURE"],
            "task_id": "paper-030",
        },
    )
    _write_text(without_critic / "failure_summary.md", "# Failure Summary\n")

    row = module.extract_metrics(
        artifact_root=artifact_root,
        runs_root=runs_root,
        output_path=tmp_path / "research" / "analysis" / "summary_tables.csv",
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "missing.jsonl",
    )

    assert Path(str(row["critic_paired_stats_csv"])).exists()
    assert Path(str(row["critic_value_cases_csv"])).exists()
    assert Path(str(row["critic_case_studies_md"])).exists()

    paired_rows = _read_csv_rows(Path(str(row["critic_paired_stats_csv"])))
    full_test_metric = next(
        item for item in paired_rows if item["metric"] == "full_test_success"
    )
    assert full_test_metric["pair_count"] == "1"
    assert full_test_metric["wins"] == "1"
    assert full_test_metric["losses"] == "0"

    case_rows = _read_csv_rows(Path(str(row["critic_value_cases_csv"])))
    assert any(
        item["case_type"] == "A1_critic_prevented_final_failure" for item in case_rows
    )
    assert case_rows[0]["task_id"] == "paper-030"
    for item in case_rows:
        refs = [
            ref.strip()
            for ref in item.get("evidence_paths", "").split(";")
            if ref.strip()
        ]
        assert refs
        for ref in refs:
            assert Path(ref).exists(), f"missing evidence ref: {ref}"

    normalized_rows = _read_csv_rows(Path(str(row["normalized_outcomes_csv"])))
    sample = normalized_rows[0]
    for key in (
        "condition",
        "evaluation_profile",
        "semantic_alignment_status",
        "semantic_alignment_passed",
        "label_source",
        "label_category",
        "label_confidence",
        "run_outcome_path",
        "failure_summary_path",
        "stress_trace_path",
    ):
        assert key in sample

    markdown = Path(str(row["critic_case_studies_md"])).read_text(encoding="utf-8")
    assert "Critic Case Studies" in markdown


def test_extract_metrics_a3_requires_actionable_diagnostic_evidence(
    tmp_path: Path,
) -> None:
    module = _load_extract_module()
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    runs_root = artifact_root / "runs"

    with_critic = runs_root / "run-spec2vision-a3-noise-001"
    _write_json(
        with_critic / "run.json",
        {
            "run_id": "run-spec2vision-a3-noise-001",
            "task_id": "paper-031",
            "status": "completed",
            "repeat_index": 0,
            "repeat_count": 1,
            "repeat_seed": 201,
            "repeat_group_id": "phase2-paper:spec2vision:paper-031",
            "config_snapshot": {
                "condition_label": "spec2vision",
                "evaluation_profile": "critic_stress",
            },
            "validation_findings": [
                {
                    "severity": "warning",
                    "code": "CRITIC_SUCCESS_REVIEW",
                    "source": "critic",
                    "stage": "critic",
                    "message": "review completed",
                    "remediation_hint": "Optional readability tweak.",
                }
            ],
            "steps": [],
        },
    )
    _write_json(
        with_critic / "run_outcome.json",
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
            "dominant_diagnostic_code": "CRITIC_SUCCESS_REVIEW",
            "dominant_diagnostic_stage": "critic",
        },
    )
    _write_json(
        with_critic / "failure_summary.json",
        {
            "auto_primary_category": None,
            "dominant_stage": "critic",
            "dominant_finding_codes": ["CRITIC_SUCCESS_REVIEW"],
            "task_id": "paper-031",
        },
    )
    _write_text(with_critic / "failure_summary.md", "# Failure Summary\n")

    without_critic = runs_root / "run-spec2vision-no-critic-a3-noise-001"
    _write_json(
        without_critic / "run.json",
        {
            "run_id": "run-spec2vision-no-critic-a3-noise-001",
            "task_id": "paper-031",
            "status": "completed",
            "repeat_index": 0,
            "repeat_count": 1,
            "repeat_seed": 201,
            "repeat_group_id": "phase2-paper:spec2vision_no_critic:paper-031",
            "config_snapshot": {
                "condition_label": "spec2vision_no_critic",
                "evaluation_profile": "critic_stress",
            },
            "validation_findings": [],
            "steps": [],
        },
    )
    _write_json(
        without_critic / "run_outcome.json",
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
            "dominant_stage": "tester",
            "dominant_diagnostic_code": None,
            "dominant_diagnostic_stage": None,
        },
    )
    _write_json(
        without_critic / "failure_summary.json",
        {
            "auto_primary_category": None,
            "dominant_stage": "tester",
            "dominant_finding_codes": [],
            "task_id": "paper-031",
        },
    )
    _write_text(without_critic / "failure_summary.md", "# Failure Summary\n")

    row = module.extract_metrics(
        artifact_root=artifact_root,
        runs_root=runs_root,
        output_path=tmp_path / "research" / "analysis" / "summary_tables.csv",
        task_id_filter=None,
        catalog_path=None,
        annotations_path=tmp_path / "missing.jsonl",
    )

    case_rows = _read_csv_rows(Path(str(row["critic_value_cases_csv"])))
    assert case_rows == []
