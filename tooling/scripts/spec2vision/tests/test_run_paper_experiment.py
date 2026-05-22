from __future__ import annotations

import io
import importlib.util
import json
from pathlib import Path

import yaml

from spec2vision_agent_runtime import DeterministicMockLLMClient
from spec2vision_api.services import orchestration_service as orchestration_module


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "run_paper_experiment.py"
    spec = importlib.util.spec_from_file_location(
        "run_paper_experiment_module",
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


def _load_worker_config_from_args(args: list[str]) -> tuple[Path, dict[str, object]]:
    assert args[0] == "--config"
    assert len(args) == 2
    config_path = Path(args[1])
    assert str(args[1]).strip()
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    assert isinstance(payload, dict)
    return config_path, payload


def test_run_paper_experiment_minimal_end_to_end(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    module = _load_module()

    class _MockedOrchestrationService(orchestration_module.OrchestrationService):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("llm_client", DeterministicMockLLMClient())
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(
        orchestration_module,
        "OrchestrationService",
        _MockedOrchestrationService,
    )

    manifest_path = tmp_path / "paper_datasets.yaml"
    _write(
        manifest_path,
        "version: pinned-datasets/v0.1\n"
        "dataset_root: ignored\n"
        "datasets:\n"
        "  demo-dataset:\n"
        "    version: v1\n"
        "    layout:\n"
        "      train:\n"
        "        relative_path: demo-dataset/v1/train\n"
        "        required_dirs: [images, labels]\n"
        "      val:\n"
        "        relative_path: demo-dataset/v1/val\n"
        "        required_dirs: [images, labels]\n",
    )

    dataset_root = tmp_path / "datasets"
    spec_path = tmp_path / "specs" / "paper-001" / "spec.yaml"
    _write(
        spec_path,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-001\n"
        "  title: Paper E2E\n"
        "  objective: Validate paper experiment runner\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: industrial\n"
        "  constraints:\n"
        "    - deterministic run\n"
        "data:\n"
        "  modalities:\n"
        "    - image\n"
        "  datasets:\n"
        "    - name: demo\n"
        "      dataset_id: demo-dataset\n"
        f"      path: {dataset_root.as_posix()}/demo-dataset/v1/train\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "      expected_layout:\n"
        "        required_dirs: [images, labels]\n"
        "    - name: demo\n"
        "      dataset_id: demo-dataset\n"
        f"      path: {dataset_root.as_posix()}/demo-dataset/v1/val\n"
        "      split: val\n"
        "      annotation_type: bbox\n"
        "      expected_layout:\n"
        "        required_dirs: [images, labels]\n"
        "pipeline:\n"
        "  stages:\n"
        "    - ingest\n"
        "    - preprocess\n"
        "    - detect\n"
        "    - evaluate\n"
        "  model_family: yolo\n"
        "  output_contract:\n"
        "    - detections_json\n"
        "quality:\n"
        "  metrics:\n"
        "    - mAP@0.5\n"
        "deliverables:\n"
        "  required_artifacts:\n"
        "    - model_training_script\n"
        "    - inference_service\n"
        "    - test_suite\n"
        "    - evaluation_report\n",
    )

    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "    slug: paper-001\n"
        f"    spec_path: {spec_path.as_posix()}\n",
    )

    annotations_path = tmp_path / "run_failures.jsonl"
    _write(annotations_path, "")
    summary_csv_path = tmp_path / "research" / "analysis" / "summary_tables.csv"
    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: test-paper-runner\n"
        "tasks:\n"
        f"  source_catalog: {catalog_path.as_posix()}\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  primary_runner: tooling/scripts/spec2vision/run_phase2_smoke.py\n"
        "  primary_mode:\n"
        "    dry: false\n"
        "    task_limit: 1\n"
        "    require_reports: false\n"
        "  baseline_runners: []\n"
        "analysis:\n"
        "  failure_taxonomy: research/failure_taxonomy.yaml\n"
        f"  failure_annotations: {annotations_path.as_posix()}\n"
        "  metrics_extractor: research/analysis/extract_metrics.py\n"
        f"  summary_table_output: {summary_csv_path.as_posix()}\n"
        "datasets:\n"
        f"  pinned_manifest: {manifest_path.as_posix()}\n",
    )

    artifact_root = tmp_path / "artifacts" / "spec2vision"
    db_path = tmp_path / "run_store.sqlite3"
    summary_output = tmp_path / "paper_experiment_run_summary.json"
    exit_code = module.main(
        [
            "--config",
            str(config_path),
            "--artifact-root",
            str(artifact_root),
            "--db-path",
            str(db_path),
            "--dataset-root",
            str(dataset_root),
            "--summary-output",
            str(summary_output),
        ]
    )
    assert exit_code == 0
    assert summary_output.exists()

    summary = json.loads(summary_output.read_text(encoding="utf-8"))
    assert summary["experiment_id"] == "test-paper-runner"
    assert len(summary["primary_runs"]) == 1
    assert summary["primary_runs"][0]["task_id"] == "paper-001"
    assert summary["pipeline"]["baselines"] is True
    assert summary["metrics_summary"] is not None
    lockfile = dataset_root / "pinned_manifest_lock.json"
    assert lockfile.exists()
    assert summary_csv_path.exists()
    stderr = capsys.readouterr().err
    assert "paper experiment progress:" in stderr
    assert "0/1 runs completed" in stderr
    assert "1/1 runs completed" in stderr


def test_run_paper_experiment_repeats_forward_to_baselines(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_module()

    class _MockedOrchestrationService(orchestration_module.OrchestrationService):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("llm_client", DeterministicMockLLMClient())
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(
        orchestration_module,
        "OrchestrationService",
        _MockedOrchestrationService,
    )

    spec_path = tmp_path / "specs" / "paper-001" / "spec.yaml"
    _write(
        spec_path,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-001\n"
        "  title: Repeat Test\n"
        "  objective: Validate repeat orchestration\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: industrial\n"
        "data:\n"
        "  modalities:\n"
        "    - image\n"
        "  datasets:\n"
        "    - name: demo\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "pipeline:\n"
        "  stages:\n"
        "    - ingest\n"
        "    - detect\n"
        "    - evaluate\n"
        "  model_family: yolo\n"
        "quality:\n"
        "  metrics:\n"
        "    - mAP@0.5\n"
        "deliverables:\n"
        "  required_artifacts:\n"
        "    - model_training_script\n",
    )
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "    slug: paper-001\n"
        f"    spec_path: {spec_path.as_posix()}\n",
    )
    baseline_runner = tmp_path / "fake_baseline_runner.py"
    _write(
        baseline_runner,
        "import argparse\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('--task-id', required=True)\n"
        "p.add_argument('--db-path', required=True)\n"
        "p.add_argument('--artifact-root', required=True)\n"
        "p.add_argument('--repeat-index', type=int, default=0)\n"
        "p.add_argument('--repeat-count', type=int, default=1)\n"
        "p.add_argument('--repeat-seed', default=None)\n"
        "p.add_argument('--repeat-group-id', default=None)\n"
        "a=p.parse_args()\n"
        "print(f'run_id=baseline-fake-{a.task_id}-{a.repeat_index}')\n",
    )
    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: repeat-test\n"
        "tasks:\n"
        f"  source_catalog: {catalog_path.as_posix()}\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  primary_mode:\n"
        "    dry: false\n"
        "    task_limit: 1\n"
        "  baseline_runners:\n"
        f"    - {baseline_runner.as_posix()}\n"
        "  repeats:\n"
        "    primary: 2\n"
        "    baselines: 2\n"
        "analysis:\n"
        "  failure_taxonomy: research/failure_taxonomy.yaml\n"
        "  failure_annotations: research/annotations/run_failures.jsonl\n"
        "  metrics_extractor: research/analysis/extract_metrics.py\n"
        "  summary_table_output: research/analysis/summary_tables.csv\n",
    )
    summary_output = tmp_path / "paper_experiment_run_summary.json"
    exit_code = module.main(
        [
            "--config",
            str(config_path),
            "--artifact-root",
            str(tmp_path / "artifacts" / "spec2vision"),
            "--db-path",
            str(tmp_path / "run_store.sqlite3"),
            "--summary-output",
            str(summary_output),
            "--skip-metrics",
            "--skip-dataset-prepare",
            "--skip-report",
        ]
    )
    assert exit_code == 0

    summary = json.loads(summary_output.read_text(encoding="utf-8"))
    assert len(summary["primary_runs"]) == 2
    assert len(summary["baseline_runs"]) == 2
    assert {row["repeat_index"] for row in summary["baseline_runs"]} == {0, 1}
    assert all(bool(row["repeat_args_forwarded"]) for row in summary["baseline_runs"])
    observed = summary["repeat_config_observed"]
    assert observed["repeat_index_count"] == 2
    assert observed["effective_repeat_count"] == 2
    assert observed["effective_repeat_count_consistent"] is True


def test_run_paper_experiment_forwards_baseline_runner_args(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_module()

    class _MockedOrchestrationService(orchestration_module.OrchestrationService):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("llm_client", DeterministicMockLLMClient())
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(
        orchestration_module,
        "OrchestrationService",
        _MockedOrchestrationService,
    )

    spec_path = tmp_path / "specs" / "paper-001" / "spec.yaml"
    _write(
        spec_path,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-001\n"
        "  title: Baseline Arg Test\n"
        "  objective: Validate baseline arg forwarding\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: industrial\n"
        "data:\n"
        "  modalities:\n"
        "    - image\n"
        "  datasets:\n"
        "    - name: demo\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "pipeline:\n"
        "  stages:\n"
        "    - ingest\n"
        "    - detect\n"
        "    - evaluate\n"
        "  model_family: yolo\n"
        "quality:\n"
        "  metrics:\n"
        "    - mAP@0.5\n"
        "deliverables:\n"
        "  required_artifacts:\n"
        "    - model_training_script\n",
    )
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "    slug: paper-001\n"
        f"    spec_path: {spec_path.as_posix()}\n",
    )

    baseline_runner = tmp_path / "fake_baseline_runner.py"
    _write(
        baseline_runner,
        "import argparse\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('--task-id', required=True)\n"
        "p.add_argument('--db-path', required=True)\n"
        "p.add_argument('--artifact-root', required=True)\n"
        "p.add_argument('--repeat-index', type=int, default=0)\n"
        "p.add_argument('--repeat-count', type=int, default=1)\n"
        "p.add_argument('--repeat-seed', default=None)\n"
        "p.add_argument('--repeat-group-id', default=None)\n"
        "p.add_argument('--max-steps', type=int, default=0)\n"
        "p.add_argument('--max-repairs', type=int, default=0)\n"
        "p.add_argument('--max-files', type=int, default=0)\n"
        "a=p.parse_args()\n"
        "print(f'run_id=baseline-fake-{a.task_id}-{a.repeat_index}')\n",
    )

    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: baseline-arg-test\n"
        "tasks:\n"
        f"  source_catalog: {catalog_path.as_posix()}\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  primary_mode:\n"
        "    dry: false\n"
        "    task_limit: 1\n"
        "  baseline_runners:\n"
        f"    - {baseline_runner.as_posix()}\n"
        "  baseline_runner_args:\n"
        f"    {baseline_runner.as_posix()}:\n"
        "      max_steps: 4\n"
        "      max_repairs: 1\n"
        "      max_files: 11\n"
        "analysis:\n"
        "  failure_taxonomy: research/failure_taxonomy.yaml\n"
        "  failure_annotations: research/annotations/run_failures.jsonl\n"
        "  metrics_extractor: research/analysis/extract_metrics.py\n"
        "  summary_table_output: research/analysis/summary_tables.csv\n",
    )

    summary_output = tmp_path / "paper_experiment_run_summary.json"
    exit_code = module.main(
        [
            "--config",
            str(config_path),
            "--artifact-root",
            str(tmp_path / "artifacts" / "spec2vision"),
            "--db-path",
            str(tmp_path / "run_store.sqlite3"),
            "--summary-output",
            str(summary_output),
            "--skip-metrics",
            "--skip-dataset-prepare",
            "--skip-report",
        ]
    )
    assert exit_code == 0

    summary = json.loads(summary_output.read_text(encoding="utf-8"))
    assert len(summary["baseline_runs"]) == 1
    row = summary["baseline_runs"][0]
    assert row["extra_args_forwarded"] == [
        "--max-files",
        "11",
        "--max-repairs",
        "1",
        "--max-steps",
        "4",
    ]


def test_run_paper_experiment_routes_fullspec_runner_to_single_agent_fullspec(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_module()

    class _MockedOrchestrationService(orchestration_module.OrchestrationService):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("llm_client", DeterministicMockLLMClient())
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(
        orchestration_module,
        "OrchestrationService",
        _MockedOrchestrationService,
    )

    spec_path = tmp_path / "specs" / "paper-001" / "spec.yaml"
    _write(
        spec_path,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-001\n"
        "  title: Fullspec Routing Test\n"
        "  objective: Validate fullspec condition routing\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: industrial\n"
        "data:\n"
        "  modalities:\n"
        "    - image\n"
        "  datasets:\n"
        "    - name: demo\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "pipeline:\n"
        "  stages:\n"
        "    - ingest\n"
        "    - detect\n"
        "    - evaluate\n"
        "  model_family: yolo\n"
        "quality:\n"
        "  metrics:\n"
        "    - mAP@0.5\n"
        "deliverables:\n"
        "  required_artifacts:\n"
        "    - model_training_script\n",
    )
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "    slug: paper-001\n"
        f"    spec_path: {spec_path.as_posix()}\n",
    )

    baseline_runner = tmp_path / "fullspec_single_agent_runner.py"
    _write(
        baseline_runner,
        "import argparse\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('--task-id', required=True)\n"
        "p.add_argument('--db-path', required=True)\n"
        "p.add_argument('--artifact-root', required=True)\n"
        "p.add_argument('--repeat-index', type=int, default=0)\n"
        "p.add_argument('--repeat-count', type=int, default=1)\n"
        "p.add_argument('--repeat-seed', default=None)\n"
        "p.add_argument('--repeat-group-id', default=None)\n"
        "a=p.parse_args()\n"
        "print(f'run_id=baseline-fullspec-{a.task_id}-{a.repeat_index}')\n",
    )

    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: fullspec-routing-test\n"
        "tasks:\n"
        f"  source_catalog: {catalog_path.as_posix()}\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  primary_mode:\n"
        "    dry: false\n"
        "    task_limit: 1\n"
        "  baseline_runners:\n"
        f"    - {baseline_runner.as_posix()}\n"
        "analysis:\n"
        "  failure_taxonomy: research/failure_taxonomy.yaml\n"
        "  failure_annotations: research/annotations/run_failures.jsonl\n"
        "  metrics_extractor: research/analysis/extract_metrics.py\n"
        "  summary_table_output: research/analysis/summary_tables.csv\n",
    )

    summary_output = tmp_path / "paper_experiment_run_summary.json"
    exit_code = module.main(
        [
            "--config",
            str(config_path),
            "--artifact-root",
            str(tmp_path / "artifacts" / "spec2vision"),
            "--db-path",
            str(tmp_path / "run_store.sqlite3"),
            "--summary-output",
            str(summary_output),
            "--skip-metrics",
            "--skip-dataset-prepare",
            "--skip-report",
        ]
    )
    assert exit_code == 0

    summary = json.loads(summary_output.read_text(encoding="utf-8"))
    assert len(summary["baseline_runs"]) == 1
    row = summary["baseline_runs"][0]
    assert row["condition_label"] == "single_agent_fullspec"
    assert row["run_id"] == "baseline-fullspec-paper-001-0"


def test_run_paper_experiment_routes_spec_aware_coding_runner_to_condition_label(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_module()

    class _MockedOrchestrationService(orchestration_module.OrchestrationService):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("llm_client", DeterministicMockLLMClient())
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(
        orchestration_module,
        "OrchestrationService",
        _MockedOrchestrationService,
    )

    spec_path = tmp_path / "specs" / "paper-001" / "spec.yaml"
    _write(
        spec_path,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-001\n"
        "  title: Spec-Aware Coding Routing Test\n"
        "  objective: Validate spec-aware coding condition routing\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: industrial\n"
        "data:\n"
        "  modalities:\n"
        "    - image\n"
        "  datasets:\n"
        "    - name: demo\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "pipeline:\n"
        "  stages:\n"
        "    - ingest\n"
        "    - detect\n"
        "    - evaluate\n"
        "quality:\n"
        "  metrics:\n"
        "    - mAP@0.5\n"
        "deliverables:\n"
        "  required_artifacts:\n"
        "    - model_training_script\n",
    )
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "    slug: paper-001\n"
        f"    spec_path: {spec_path.as_posix()}\n",
    )

    baseline_runner = tmp_path / "coding_agent_spec_aware_runner.py"
    _write(
        baseline_runner,
        "import argparse\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('--task-id', required=True)\n"
        "p.add_argument('--db-path', required=True)\n"
        "p.add_argument('--artifact-root', required=True)\n"
        "p.add_argument('--repeat-index', type=int, default=0)\n"
        "p.add_argument('--repeat-count', type=int, default=1)\n"
        "p.add_argument('--repeat-seed', default=None)\n"
        "p.add_argument('--repeat-group-id', default=None)\n"
        "a=p.parse_args()\n"
        "print(f'run_id=baseline-coding-spec-aware-{a.task_id}-{a.repeat_index}')\n",
    )

    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: spec-aware-routing-test\n"
        "tasks:\n"
        f"  source_catalog: {catalog_path.as_posix()}\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  primary_mode:\n"
        "    dry: false\n"
        "    task_limit: 1\n"
        "  baseline_runners:\n"
        f"    - {baseline_runner.as_posix()}\n"
        "analysis:\n"
        "  failure_taxonomy: research/failure_taxonomy.yaml\n"
        "  failure_annotations: research/annotations/run_failures.jsonl\n"
        "  metrics_extractor: research/analysis/extract_metrics.py\n"
        "  summary_table_output: research/analysis/summary_tables.csv\n",
    )

    summary_output = tmp_path / "paper_experiment_run_summary.json"
    exit_code = module.main(
        [
            "--config",
            str(config_path),
            "--artifact-root",
            str(tmp_path / "artifacts" / "spec2vision"),
            "--db-path",
            str(tmp_path / "run_store.sqlite3"),
            "--summary-output",
            str(summary_output),
            "--skip-metrics",
            "--skip-dataset-prepare",
            "--skip-report",
        ]
    )
    assert exit_code == 0

    summary = json.loads(summary_output.read_text(encoding="utf-8"))
    assert len(summary["baseline_runs"]) == 1
    row = summary["baseline_runs"][0]
    assert row["condition_label"] == "coding_agent_spec_aware"
    assert row["run_id"] == "baseline-coding-spec-aware-paper-001-0"


def test_run_paper_experiment_routes_source_spec_runner_to_condition_label(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_module()

    class _MockedOrchestrationService(orchestration_module.OrchestrationService):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("llm_client", DeterministicMockLLMClient())
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(
        orchestration_module,
        "OrchestrationService",
        _MockedOrchestrationService,
    )

    spec_path = tmp_path / "specs" / "paper-001" / "spec.yaml"
    _write(
        spec_path,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-001\n"
        "  title: Source-Spec Routing Test\n"
        "  objective: Validate source-spec coding condition routing\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: industrial\n"
        "data:\n"
        "  modalities:\n"
        "    - image\n"
        "  datasets:\n"
        "    - name: demo\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "pipeline:\n"
        "  stages:\n"
        "    - ingest\n"
        "    - detect\n"
        "    - evaluate\n"
        "quality:\n"
        "  metrics:\n"
        "    - mAP@0.5\n"
        "deliverables:\n"
        "  required_artifacts:\n"
        "    - model_training_script\n",
    )
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "    slug: paper-001\n"
        f"    spec_path: {spec_path.as_posix()}\n",
    )

    baseline_runner = tmp_path / "single_agent_source_spec_runner.py"
    _write(
        baseline_runner,
        "import argparse\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('--task-id', required=True)\n"
        "p.add_argument('--db-path', required=True)\n"
        "p.add_argument('--artifact-root', required=True)\n"
        "p.add_argument('--repeat-index', type=int, default=0)\n"
        "p.add_argument('--repeat-count', type=int, default=1)\n"
        "p.add_argument('--repeat-seed', default=None)\n"
        "p.add_argument('--repeat-group-id', default=None)\n"
        "a=p.parse_args()\n"
        "print(f'run_id=baseline-source-spec-{a.task_id}-{a.repeat_index}')\n",
    )

    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: source-spec-routing-test\n"
        "tasks:\n"
        f"  source_catalog: {catalog_path.as_posix()}\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  primary_mode:\n"
        "    dry: false\n"
        "    task_limit: 1\n"
        "  baseline_runners:\n"
        f"    - {baseline_runner.as_posix()}\n"
        "analysis:\n"
        "  failure_taxonomy: research/failure_taxonomy.yaml\n"
        "  failure_annotations: research/annotations/run_failures.jsonl\n"
        "  metrics_extractor: research/analysis/extract_metrics.py\n"
        "  summary_table_output: research/analysis/summary_tables.csv\n",
    )

    summary_output = tmp_path / "paper_experiment_run_summary.json"
    exit_code = module.main(
        [
            "--config",
            str(config_path),
            "--artifact-root",
            str(tmp_path / "artifacts" / "spec2vision"),
            "--db-path",
            str(tmp_path / "run_store.sqlite3"),
            "--summary-output",
            str(summary_output),
            "--skip-metrics",
            "--skip-dataset-prepare",
            "--skip-report",
        ]
    )
    assert exit_code == 0

    summary = json.loads(summary_output.read_text(encoding="utf-8"))
    assert len(summary["baseline_runs"]) == 1
    row = summary["baseline_runs"][0]
    assert row["condition_label"] == "single_agent_source_spec"
    assert row["condition_label"] != "single_agent_fullspec"
    assert row["run_id"] == "baseline-source-spec-paper-001-0"


def test_main_paper_manifest_uses_source_spec_baseline_instead_of_naive_prompt() -> None:
    config_path = (
        Path(__file__).resolve().parents[4]
        / "research"
        / "cv-bench"
        / "experiments"
        / "paper_experiment.yaml"
    )
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    assert isinstance(payload, dict)
    execution = payload.get("execution", {})
    assert isinstance(execution, dict)
    baseline_runners = execution.get("baseline_runners", [])
    assert isinstance(baseline_runners, list)
    assert "research/runners/single_agent_source_spec_runner.py" in baseline_runners
    assert "research/runners/naive_prompt_runner.py" not in baseline_runners


def test_run_paper_experiment_groups_multi_task_runs(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_module()

    class _MockedOrchestrationService(orchestration_module.OrchestrationService):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("llm_client", DeterministicMockLLMClient())
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(
        orchestration_module,
        "OrchestrationService",
        _MockedOrchestrationService,
    )

    spec_path_1 = tmp_path / "specs" / "paper-001" / "spec.yaml"
    spec_path_2 = tmp_path / "specs" / "paper-002" / "spec.yaml"
    _write(
        spec_path_1,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-001\n"
        "  title: Group Task 1\n"
        "  objective: Validate grouping behavior 1\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: industrial\n"
        "data:\n"
        "  modalities:\n"
        "    - image\n"
        "  datasets:\n"
        "    - name: demo\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "pipeline:\n"
        "  stages:\n"
        "    - ingest\n"
        "    - detect\n"
        "    - evaluate\n"
        "  model_family: yolo\n"
        "quality:\n"
        "  metrics:\n"
        "    - mAP@0.5\n"
        "deliverables:\n"
        "  required_artifacts:\n"
        "    - model_training_script\n",
    )
    _write(
        spec_path_2,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-002\n"
        "  title: Group Task 2\n"
        "  objective: Validate grouping behavior 2\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: industrial\n"
        "data:\n"
        "  modalities:\n"
        "    - image\n"
        "  datasets:\n"
        "    - name: demo\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "pipeline:\n"
        "  stages:\n"
        "    - ingest\n"
        "    - detect\n"
        "    - evaluate\n"
        "  model_family: yolo\n"
        "quality:\n"
        "  metrics:\n"
        "    - mAP@0.5\n"
        "deliverables:\n"
        "  required_artifacts:\n"
        "    - model_training_script\n",
    )
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "    slug: paper-001\n"
        f"    spec_path: {spec_path_1.as_posix()}\n"
        "  - id: paper-002\n"
        "    slug: paper-002\n"
        f"    spec_path: {spec_path_2.as_posix()}\n",
    )
    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: group-test\n"
        "tasks:\n"
        f"  source_catalog: {catalog_path.as_posix()}\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "    - paper-002\n"
        "execution:\n"
        "  primary_mode:\n"
        "    dry: false\n"
        "    task_limit: 2\n"
        "  baseline_runners: []\n"
        "analysis:\n"
        "  failure_taxonomy: research/failure_taxonomy.yaml\n"
        "  failure_annotations: research/annotations/run_failures.jsonl\n"
        "  metrics_extractor: research/analysis/extract_metrics.py\n"
        "  summary_table_output: research/analysis/summary_tables.csv\n",
    )
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    summary_output = tmp_path / "paper_experiment_run_summary.json"
    exit_code = module.main(
        [
            "--config",
            str(config_path),
            "--artifact-root",
            str(artifact_root),
            "--db-path",
            str(tmp_path / "run_store.sqlite3"),
            "--summary-output",
            str(summary_output),
            "--skip-metrics",
            "--skip-dataset-prepare",
            "--skip-report",
        ]
    )
    assert exit_code == 0

    summary = json.loads(summary_output.read_text(encoding="utf-8"))
    assert len(summary["primary_runs"]) == 2
    group = summary["run_group"]
    assert isinstance(group, dict)
    group_rel = str(group["relative_path"])
    group_dir = artifact_root / group_rel
    assert group_dir.exists()
    for row in summary["primary_runs"]:
        run_id = str(row["run_id"])
        assert not (artifact_root / "runs" / run_id).exists()
        assert (group_dir / run_id).exists()


def test_run_paper_experiment_supports_primary_ablation_conditions(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_module()

    class _MockedOrchestrationService(orchestration_module.OrchestrationService):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("llm_client", DeterministicMockLLMClient())
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(
        orchestration_module,
        "OrchestrationService",
        _MockedOrchestrationService,
    )

    spec_path = tmp_path / "specs" / "paper-001" / "spec.yaml"
    _write(
        spec_path,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-001\n"
        "  title: Primary Variant Test\n"
        "  objective: Validate primary condition expansion\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: industrial\n"
        "data:\n"
        "  modalities:\n"
        "    - image\n"
        "  datasets:\n"
        "    - name: demo\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "pipeline:\n"
        "  stages:\n"
        "    - ingest\n"
        "    - detect\n"
        "    - evaluate\n"
        "  model_family: yolo\n"
        "quality:\n"
        "  metrics:\n"
        "    - mAP@0.5\n"
        "deliverables:\n"
        "  required_artifacts:\n"
        "    - model_training_script\n",
    )
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "    slug: paper-001\n"
        f"    spec_path: {spec_path.as_posix()}\n",
    )
    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: primary-variant-test\n"
        "tasks:\n"
        f"  source_catalog: {catalog_path.as_posix()}\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  primary_mode:\n"
        "    dry: false\n"
        "    task_limit: 1\n"
        "    require_reports: false\n"
        "    condition_label: spec2vision\n"
        "  primary_conditions:\n"
        "    - condition_label: spec2vision\n"
        "    - condition_label: spec2vision_no_critic\n"
        "      disabled_roles:\n"
        "        - critic\n"
        "  baseline_runners: []\n"
        "analysis:\n"
        "  failure_taxonomy: research/failure_taxonomy.yaml\n"
        "  failure_annotations: research/annotations/run_failures.jsonl\n"
        "  metrics_extractor: research/analysis/extract_metrics.py\n"
        "  summary_table_output: research/analysis/summary_tables.csv\n",
    )
    summary_output = tmp_path / "paper_experiment_run_summary.json"
    exit_code = module.main(
        [
            "--config",
            str(config_path),
            "--artifact-root",
            str(tmp_path / "artifacts" / "spec2vision"),
            "--db-path",
            str(tmp_path / "run_store.sqlite3"),
            "--summary-output",
            str(summary_output),
            "--skip-metrics",
            "--skip-dataset-prepare",
            "--skip-report",
        ]
    )
    assert exit_code == 0

    summary = json.loads(summary_output.read_text(encoding="utf-8"))
    assert len(summary["primary_runs"]) == 2
    assert {row["condition_label"] for row in summary["primary_runs"]} == {
        "spec2vision",
        "spec2vision_no_critic",
    }


def test_run_paper_experiment_scopes_metrics_and_report_to_grouped_runs_root(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_module()
    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: scoped-group-test\n"
        "tasks:\n"
        "  source_catalog: specs/tasks/paper/catalog.yaml\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  baseline_runners: []\n",
    )

    artifact_root = tmp_path / "artifacts" / "spec2vision"
    group_runs_root = artifact_root / "runs" / "command-paper-experiment-test"
    group_runs_root.mkdir(parents=True, exist_ok=True)
    summary_output = tmp_path / "paper_experiment_run_summary.json"
    captured: dict[str, Path] = {}

    monkeypatch.setattr(module, "_prepare_pinned_datasets", lambda **_: {})
    monkeypatch.setattr(
        module,
        "_create_primary_runs",
        lambda **_: [
            {
                "task_id": "paper-001",
                "run_id": "run-001",
                "status": "completed",
                "condition_label": "spec2vision",
            }
        ],
    )
    monkeypatch.setattr(
        module,
        "_run_baselines",
        lambda **_: [
            {
                "task_id": "paper-001",
                "run_id": "baseline-naive-001",
                "condition_label": "naive_prompt",
            }
        ],
    )
    monkeypatch.setattr(
        module,
        "_group_command_runs",
        lambda **_: {
            "group_id": "command-paper-experiment-test",
            "relative_path": "runs/command-paper-experiment-test",
            "run_ids": ["run-001", "baseline-naive-001"],
        },
    )

    def _fake_metrics_extractor(
        *, runs_root: Path | None = None, **_: object
    ) -> dict[str, object]:
        assert runs_root is not None
        captured["metrics_runs_root"] = runs_root
        return {"total_runs": 2}

    def _fake_report_generator(
        *, runs_root: Path | None = None, **_: object
    ) -> dict[str, object]:
        assert runs_root is not None
        captured["report_runs_root"] = runs_root
        return {"runs_root": runs_root.as_posix()}

    monkeypatch.setattr(module, "_run_metrics_extractor", _fake_metrics_extractor)
    monkeypatch.setattr(module, "_run_report_generator", _fake_report_generator)
    monkeypatch.setattr(
        module,
        "_collect_artifact_snapshot_for_runs_root",
        lambda runs_root: {
            "run_count": 2,
            "run_ids": ["run-001", "baseline-naive-001"],
            "runs_root": runs_root.as_posix(),
        },
    )

    summary = module.run_paper_experiment(
        config_path=config_path,
        artifact_root=artifact_root,
        db_path=tmp_path / "run_store.sqlite3",
        dataset_root=None,
        summary_output=summary_output,
        reset_store=False,
        skip_baselines=False,
        skip_metrics=False,
        skip_dataset_prepare=True,
        skip_report=False,
    )

    assert captured["metrics_runs_root"] == group_runs_root
    assert captured["report_runs_root"] == group_runs_root
    assert summary["artifact_snapshot"]["runs_root"] == group_runs_root.as_posix()


def test_run_paper_experiment_parallel_baselines_preserve_separate_outputs(
    tmp_path: Path,
) -> None:
    module = _load_module()

    baseline_runner = tmp_path / "fake_parallel_baseline_runner.py"
    _write(
        baseline_runner,
        "import argparse\n"
        "import json\n"
        "from pathlib import Path\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('--task-id', required=True)\n"
        "p.add_argument('--db-path', required=True)\n"
        "p.add_argument('--artifact-root', required=True)\n"
        "p.add_argument('--repeat-index', type=int, default=0)\n"
        "p.add_argument('--repeat-count', type=int, default=1)\n"
        "p.add_argument('--repeat-seed', default=None)\n"
        "p.add_argument('--repeat-group-id', default=None)\n"
        "a=p.parse_args()\n"
        "run_id = f'baseline-fake-{a.task_id}-{a.repeat_index}'\n"
        "run_dir = Path(a.artifact_root) / 'runs' / run_id\n"
        "run_dir.mkdir(parents=True, exist_ok=True)\n"
        "(run_dir / 'manifest.json').write_text(json.dumps({'run_id': run_id}) + '\\n', encoding='utf-8')\n"
        "print(f'run_id={run_id}')\n",
    )

    config = {
        "execution": {
            "baseline_runners": [baseline_runner.as_posix()],
            "repeats": {"baselines": 2},
        }
    }
    artifact_root = tmp_path / "artifacts" / "spec2vision"
    rows = module._run_baselines(
        root=tmp_path,
        experiment_id="parallel-baseline-test",
        config=config,
        task_ids=["paper-001", "paper-002"],
        artifact_root=artifact_root,
        db_path=tmp_path / "run_store.sqlite3",
        max_workers=2,
    )

    assert len(rows) == 4
    assert all(bool(row["parallel_execution_used"]) for row in rows)
    observed_run_ids = {str(row["run_id"]) for row in rows}
    assert observed_run_ids == {
        "baseline-fake-paper-001-0",
        "baseline-fake-paper-001-1",
        "baseline-fake-paper-002-0",
        "baseline-fake-paper-002-1",
    }
    for run_id in observed_run_ids:
        assert (artifact_root / "runs" / run_id / "manifest.json").exists()


def test_run_baselines_updates_progress_reporter(tmp_path: Path) -> None:
    module = _load_module()

    baseline_runner = tmp_path / "fake_progress_baseline_runner.py"
    _write(
        baseline_runner,
        "import argparse\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('--task-id', required=True)\n"
        "p.add_argument('--db-path', required=True)\n"
        "p.add_argument('--artifact-root', required=True)\n"
        "p.add_argument('--repeat-index', type=int, default=0)\n"
        "p.add_argument('--repeat-count', type=int, default=1)\n"
        "p.add_argument('--repeat-seed', default=None)\n"
        "p.add_argument('--repeat-group-id', default=None)\n"
        "a=p.parse_args()\n"
        "print(f'run_id=baseline-fake-{a.task_id}-{a.repeat_index}')\n",
    )

    config = {
        "execution": {
            "baseline_runners": [baseline_runner.as_posix()],
            "repeats": {"baselines": 2},
        }
    }
    progress_stream = io.StringIO()
    progress_reporter = module._RunProgressReporter(
        total_runs=2,
        stream=progress_stream,
    )
    rows = module._run_baselines(
        root=tmp_path,
        experiment_id="baseline-progress-test",
        config=config,
        task_ids=["paper-001"],
        artifact_root=tmp_path / "artifacts" / "spec2vision",
        db_path=tmp_path / "run_store.sqlite3",
        max_workers=1,
        progress_reporter=progress_reporter,
    )
    progress_reporter.close()

    assert len(rows) == 2
    progress_text = progress_stream.getvalue()
    assert "paper experiment progress:" in progress_text
    assert "1/2 runs completed" in progress_text
    assert "2/2 runs completed" in progress_text
    assert "phase=baseline" in progress_text


def test_run_paper_experiment_context_coupled_runner_stays_serial(
    tmp_path: Path,
) -> None:
    module = _load_module()

    baseline_runner = tmp_path / "fake_fullspec_runner.py"
    _write(
        baseline_runner,
        "def _recent_run_history(store, *, limit=10):\n"
        "    return []\n"
        "import argparse\n"
        "import json\n"
        "from pathlib import Path\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('--task-id', required=True)\n"
        "p.add_argument('--db-path', required=True)\n"
        "p.add_argument('--artifact-root', required=True)\n"
        "p.add_argument('--repeat-index', type=int, default=0)\n"
        "p.add_argument('--repeat-count', type=int, default=1)\n"
        "p.add_argument('--repeat-seed', default=None)\n"
        "p.add_argument('--repeat-group-id', default=None)\n"
        "a=p.parse_args()\n"
        "run_id = f'baseline-fullspec-{a.task_id}-{a.repeat_index}'\n"
        "run_dir = Path(a.artifact_root) / 'runs' / run_id\n"
        "run_dir.mkdir(parents=True, exist_ok=True)\n"
        "(run_dir / 'manifest.json').write_text(json.dumps({'run_id': run_id}) + '\\n', encoding='utf-8')\n"
        "print(f'run_id={run_id}')\n",
    )

    config = {
        "execution": {
            "baseline_runners": [baseline_runner.as_posix()],
            "repeats": {"baselines": 2},
        }
    }
    rows = module._run_baselines(
        root=tmp_path,
        experiment_id="serial-fallback-test",
        config=config,
        task_ids=["paper-001"],
        artifact_root=tmp_path / "artifacts" / "spec2vision",
        db_path=tmp_path / "run_store.sqlite3",
        max_workers=4,
    )

    assert len(rows) == 2
    assert all(not bool(row["parallel_execution_used"]) for row in rows)
    assert all(int(row["parallel_workers_used"]) == 1 for row in rows)


def test_run_paper_experiment_reads_max_workers_from_dotenv(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_module()
    monkeypatch.chdir(tmp_path)
    _write(
        tmp_path / ".env",
        "SPEC2VISION_EXPERIMENT_MAX_WORKERS=3\n",
    )
    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: dotenv-workers-test\n"
        "tasks:\n"
        "  source_catalog: specs/tasks/paper/catalog.yaml\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  baseline_runners: []\n",
    )
    summary_output = tmp_path / "paper_experiment_run_summary.json"
    captured: dict[str, int] = {}

    monkeypatch.setattr(module, "_prepare_pinned_datasets", lambda **_: {})
    monkeypatch.setattr(module, "_create_primary_runs", lambda **_: [])

    def _capture_run_baselines(**kwargs):
        captured["max_workers"] = int(kwargs["max_workers"])
        return []

    monkeypatch.setattr(module, "_run_baselines", _capture_run_baselines)
    monkeypatch.setattr(module, "_run_metrics_extractor", lambda **_: {})
    monkeypatch.setattr(
        module,
        "_collect_artifact_snapshot_for_runs_root",
        lambda runs_root: {
            "run_count": 0,
            "run_ids": [],
            "runs_root": runs_root.as_posix(),
        },
    )

    exit_code = module.main(
        [
            "--config",
            str(config_path),
            "--artifact-root",
            str(tmp_path / "artifacts" / "spec2vision"),
            "--db-path",
            str(tmp_path / "run_store.sqlite3"),
            "--summary-output",
            str(summary_output),
            "--skip-metrics",
            "--skip-dataset-prepare",
            "--skip-report",
        ]
    )
    assert exit_code == 0
    assert captured["max_workers"] == 3
    summary = json.loads(summary_output.read_text(encoding="utf-8"))
    assert summary["execution_concurrency"]["max_workers"] == 3
    assert summary["execution_concurrency"]["max_workers_source"] == ".env"


def test_run_paper_experiment_cli_max_workers_overrides_env(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SPEC2VISION_EXPERIMENT_MAX_WORKERS", "4")
    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: cli-workers-test\n"
        "tasks:\n"
        "  source_catalog: specs/tasks/paper/catalog.yaml\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  baseline_runners: []\n",
    )
    summary_output = tmp_path / "paper_experiment_run_summary.json"
    captured: dict[str, int] = {}

    monkeypatch.setattr(module, "_prepare_pinned_datasets", lambda **_: {})
    monkeypatch.setattr(module, "_create_primary_runs", lambda **_: [])

    def _capture_run_baselines(**kwargs):
        captured["max_workers"] = int(kwargs["max_workers"])
        return []

    monkeypatch.setattr(module, "_run_baselines", _capture_run_baselines)
    monkeypatch.setattr(module, "_run_metrics_extractor", lambda **_: {})
    monkeypatch.setattr(
        module,
        "_collect_artifact_snapshot_for_runs_root",
        lambda runs_root: {
            "run_count": 0,
            "run_ids": [],
            "runs_root": runs_root.as_posix(),
        },
    )

    exit_code = module.main(
        [
            "--config",
            str(config_path),
            "--artifact-root",
            str(tmp_path / "artifacts" / "spec2vision"),
            "--db-path",
            str(tmp_path / "run_store.sqlite3"),
            "--summary-output",
            str(summary_output),
            "--skip-metrics",
            "--skip-dataset-prepare",
            "--skip-report",
            "--max-workers",
            "5",
        ]
    )
    assert exit_code == 0
    assert captured["max_workers"] == 5
    summary = json.loads(summary_output.read_text(encoding="utf-8"))
    assert summary["execution_concurrency"]["max_workers"] == 5
    assert summary["execution_concurrency"]["max_workers_source"] == "cli"


def test_run_paper_experiment_frozen_history_primary_workers_share_one_snapshot(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_module()
    spec_path = tmp_path / "specs" / "paper-001" / "spec.yaml"
    _write(
        spec_path,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-001\n"
        "  title: Frozen Primary Test\n"
        "  objective: Validate frozen primary worker wiring\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: industrial\n"
        "data:\n"
        "  modalities:\n"
        "    - image\n"
        "  datasets:\n"
        "    - name: demo\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "pipeline:\n"
        "  stages:\n"
        "    - ingest\n"
        "    - detect\n"
        "    - evaluate\n"
        "  model_family: yolo\n"
        "quality:\n"
        "  metrics:\n"
        "    - mAP@0.5\n"
        "deliverables:\n"
        "  required_artifacts:\n"
        "    - model_training_script\n",
    )
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "    slug: paper-001\n"
        f"    spec_path: {spec_path.as_posix()}\n",
    )
    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: frozen-primary-test\n"
        "tasks:\n"
        f"  source_catalog: {catalog_path.as_posix()}\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  primary_mode:\n"
        "    dry: false\n"
        "    task_limit: 1\n"
        "  primary_conditions:\n"
        "    - condition_label: spec2vision\n"
        "    - condition_label: spec2vision_no_critic\n"
        "      disabled_roles:\n"
        "        - critic\n"
        "  repeats:\n"
        "    primary: 2\n"
        "  baseline_runners: []\n",
    )

    artifact_root = tmp_path / "artifacts" / "spec2vision"
    snapshot_path = (
        artifact_root / "experiment_waves" / "wave-001" / "history_snapshot.json"
    )
    _write(
        snapshot_path,
        json.dumps(
            {
                "version": "spec2vision-history-snapshot/v0.1",
                "history_limit": 10,
                "run_history": [{"run_id": "historical-001"}],
                "failure_patterns": [],
                "snapshot_ref": snapshot_path.as_posix(),
            },
            ensure_ascii=True,
            sort_keys=True,
            indent=2,
        )
        + "\n",
    )

    captured_calls: list[dict[str, object]] = []

    def _fake_run_python_script(*, script_path: Path, args: list[str]):
        if script_path.name == "execute_primary_run.py":
            _, worker_config = _load_worker_config_from_args(args)
            call = {
                "task_id": str(worker_config["task_id"]),
                "condition_label": str(worker_config["condition_label"]),
                "repeat_index": int(worker_config["repeat_index"]),
                "history_snapshot": str(worker_config["history_snapshot_path"]),
            }
            captured_calls.append(call)
            payload = {
                "task_id": call["task_id"],
                "run_id": (
                    f"{call['condition_label']}-{call['task_id']}-"
                    f"{call['repeat_index']}"
                ),
                "status": "completed",
                "artifact_count": 3,
                "finding_count": 0,
                "condition_label": call["condition_label"],
                "disabled_roles": (
                    ["critic"]
                    if call["condition_label"] == "spec2vision_no_critic"
                    else []
                ),
                "repeat_index": call["repeat_index"],
                "repeat_count": 2,
                "repeat_seed": None,
                "repeat_group_id": (
                    f"frozen-primary-test:{call['condition_label']}:{call['task_id']}"
                ),
                "history_context": {
                    "source": "frozen_wave_snapshot",
                    "snapshot_ref": str(worker_config["history_snapshot_path"]),
                    "history_limit": 10,
                },
            }
            return module.subprocess.CompletedProcess(
                [str(script_path), *args],
                0,
                json.dumps(payload, ensure_ascii=True, sort_keys=True),
                "",
            )
        raise AssertionError(f"unexpected script path: {script_path}")

    monkeypatch.setattr(module, "_prepare_pinned_datasets", lambda **_: {})
    monkeypatch.setattr(module, "_run_python_script", _fake_run_python_script)
    monkeypatch.setattr(
        module,
        "_freeze_wave_history_snapshot",
        lambda **_: {
            "enabled": True,
            "mode": "frozen_wave_snapshot",
            "wave_id": "wave-001",
            "snapshot_path": snapshot_path.as_posix(),
            "snapshot_ref": snapshot_path.as_posix(),
            "history_limit": 10,
            "run_history_count": 1,
            "failure_pattern_count": 0,
            "reset_store_applied": True,
        },
    )
    monkeypatch.setattr(
        module,
        "_group_command_runs",
        lambda **kwargs: {
            "group_id": "command-paper-experiment-test",
            "relative_path": "runs/command-paper-experiment-test",
            "run_ids": list(kwargs["run_ids"]),
        },
    )
    monkeypatch.setattr(
        module,
        "_collect_artifact_snapshot_for_runs_root",
        lambda runs_root: {
            "run_count": 4,
            "run_ids": [],
            "runs_root": runs_root.as_posix(),
        },
    )

    summary = module.run_paper_experiment(
        config_path=config_path,
        artifact_root=artifact_root,
        db_path=tmp_path / "run_store.sqlite3",
        dataset_root=None,
        summary_output=tmp_path / "paper_experiment_run_summary.json",
        reset_store=True,
        skip_baselines=True,
        skip_metrics=True,
        skip_dataset_prepare=True,
        skip_report=True,
        max_workers=4,
        max_workers_source="cli",
        frozen_history_wave=True,
    )

    assert len(summary["primary_runs"]) == 4
    assert all(bool(row["parallel_execution_used"]) for row in summary["primary_runs"])
    assert all(
        int(row["parallel_workers_used"]) == 4 for row in summary["primary_runs"]
    )
    assert len(captured_calls) == 4
    assert {
        Path(str(call["history_snapshot"])).resolve().as_posix()
        for call in captured_calls
    } == {snapshot_path.resolve().as_posix()}


def test_run_paper_experiment_frozen_primary_workers_fail_before_launch_when_config_missing(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_module()

    spec_path = tmp_path / "paper-001" / "spec.yaml"
    _write(
        spec_path,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-001\n"
        "  title: Missing Worker Config Guard\n"
        "  objective: Ensure frozen primary workers validate config presence.\n"
        "  type: object-detection\n"
        "data:\n"
        "  modalities: [image]\n"
        "  datasets: []\n"
        "pipeline:\n"
        "  stages: [ingest, detect, evaluate]\n"
        "quality:\n"
        "  metrics: [mAP@0.5]\n"
        "deliverables:\n"
        "  required_artifacts: [model_training_script]\n",
    )
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "    slug: paper-001\n"
        f"    spec_path: {spec_path.as_posix()}\n",
    )
    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: frozen-missing-config-test\n"
        "tasks:\n"
        f"  source_catalog: {catalog_path.as_posix()}\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  primary_mode:\n"
        "    dry: false\n"
        "    task_limit: 1\n"
        "  primary_conditions:\n"
        "    - condition_label: spec2vision\n"
        "  repeats:\n"
        "    primary: 1\n"
        "  baseline_runners: []\n",
    )

    artifact_root = tmp_path / "artifacts" / "spec2vision"
    snapshot_path = (
        artifact_root / "experiment_waves" / "wave-001" / "history_snapshot.json"
    )
    _write(
        snapshot_path,
        json.dumps(
            {
                "version": "spec2vision-history-snapshot/v0.1",
                "history_limit": 10,
                "run_history": [],
                "failure_patterns": [],
                "snapshot_ref": snapshot_path.as_posix(),
            },
            ensure_ascii=True,
            sort_keys=True,
            indent=2,
        )
        + "\n",
    )

    monkeypatch.setattr(module, "_prepare_pinned_datasets", lambda **_: {})
    monkeypatch.setattr(
        module,
        "_materialize_primary_worker_config",
        lambda **_: tmp_path / "missing-primary-worker-config.yaml",
    )
    monkeypatch.setattr(
        module,
        "_run_python_script",
        lambda **_: (_ for _ in ()).throw(
            AssertionError("primary worker subprocess should not launch")
        ),
    )
    monkeypatch.setattr(
        module,
        "_freeze_wave_history_snapshot",
        lambda **_: {
            "enabled": True,
            "mode": "frozen_wave_snapshot",
            "wave_id": "wave-001",
            "snapshot_path": snapshot_path.as_posix(),
            "snapshot_ref": snapshot_path.as_posix(),
            "history_limit": 10,
            "run_history_count": 0,
            "failure_pattern_count": 0,
            "reset_store_applied": False,
        },
    )
    monkeypatch.setattr(
        module,
        "_group_command_runs",
        lambda **kwargs: {
            "group_id": "command-paper-experiment-test",
            "relative_path": "runs/command-paper-experiment-test",
            "run_ids": list(kwargs["run_ids"]),
        },
    )
    monkeypatch.setattr(
        module,
        "_collect_artifact_snapshot_for_runs_root",
        lambda runs_root: {
            "run_count": 0,
            "run_ids": [],
            "runs_root": runs_root.as_posix(),
        },
    )

    try:
        module.run_paper_experiment(
            config_path=config_path,
            artifact_root=artifact_root,
            db_path=tmp_path / "run_store.sqlite3",
            dataset_root=None,
            summary_output=tmp_path / "summary.json",
            reset_store=False,
            skip_baselines=True,
            skip_metrics=True,
            skip_dataset_prepare=True,
            skip_report=True,
            max_workers=2,
            max_workers_source="cli",
            frozen_history_wave=True,
        )
    except RuntimeError as exc:
        message = str(exc)
    else:
        raise AssertionError("expected missing worker config guard to raise")

    assert "primary worker config missing before launch" in message
    assert "spec2vision:paper-001" in message
    assert "repeat=0" in message
    assert "missing-primary-worker-config.yaml" in message


def test_run_paper_experiment_frozen_history_makes_context_coupled_runner_parallel_safe(
    tmp_path: Path,
) -> None:
    module = _load_module()

    snapshot_path = tmp_path / "history_snapshot.json"
    _write(
        snapshot_path,
        json.dumps(
            {
                "version": "spec2vision-history-snapshot/v0.1",
                "history_limit": 10,
                "run_history": [],
                "failure_patterns": [],
                "snapshot_ref": snapshot_path.as_posix(),
            },
            ensure_ascii=True,
            sort_keys=True,
            indent=2,
        )
        + "\n",
    )

    baseline_runner = tmp_path / "fake_fullspec_runner.py"
    _write(
        baseline_runner,
        "def _recent_run_history(store, *, limit=10):\n"
        "    return []\n"
        "import argparse\n"
        "import json\n"
        "from pathlib import Path\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('--task-id', required=True)\n"
        "p.add_argument('--db-path', required=True)\n"
        "p.add_argument('--artifact-root', required=True)\n"
        "p.add_argument('--repeat-index', type=int, default=0)\n"
        "p.add_argument('--repeat-count', type=int, default=1)\n"
        "p.add_argument('--repeat-seed', default=None)\n"
        "p.add_argument('--repeat-group-id', default=None)\n"
        "p.add_argument('--history-snapshot', default=None)\n"
        "a=p.parse_args()\n"
        "run_id = f'baseline-fullspec-{a.task_id}-{a.repeat_index}'\n"
        "run_dir = Path(a.artifact_root) / 'runs' / run_id\n"
        "run_dir.mkdir(parents=True, exist_ok=True)\n"
        "(run_dir / 'manifest.json').write_text(json.dumps({'run_id': run_id}) + '\\n', encoding='utf-8')\n"
        "print(f'run_id={run_id}')\n",
    )

    config = {
        "execution": {
            "baseline_runners": [baseline_runner.as_posix()],
            "repeats": {"baselines": 2},
        }
    }
    rows = module._run_baselines(
        root=tmp_path,
        experiment_id="frozen-baseline-test",
        config=config,
        task_ids=["paper-001"],
        artifact_root=tmp_path / "artifacts" / "spec2vision",
        db_path=tmp_path / "run_store.sqlite3",
        max_workers=4,
        history_snapshot_path=snapshot_path,
    )

    assert len(rows) == 2
    assert all(bool(row["parallel_execution_used"]) for row in rows)
    assert all(bool(row["history_snapshot_forwarded"]) for row in rows)
    assert all(int(row["parallel_workers_used"]) == 4 for row in rows)


def test_run_paper_experiment_frozen_history_serial_and_parallel_share_metadata(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = _load_module()
    spec_path = tmp_path / "specs" / "paper-001" / "spec.yaml"
    _write(
        spec_path,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-001\n"
        "  title: Frozen Equivalence Test\n"
        "  objective: Validate frozen serial/parallel equivalence\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: industrial\n"
        "data:\n"
        "  modalities:\n"
        "    - image\n"
        "  datasets:\n"
        "    - name: demo\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "pipeline:\n"
        "  stages:\n"
        "    - ingest\n"
        "    - detect\n"
        "    - evaluate\n"
        "  model_family: yolo\n"
        "quality:\n"
        "  metrics:\n"
        "    - mAP@0.5\n"
        "deliverables:\n"
        "  required_artifacts:\n"
        "    - model_training_script\n",
    )
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "    slug: paper-001\n"
        f"    spec_path: {spec_path.as_posix()}\n",
    )
    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: frozen-equivalence-test\n"
        "tasks:\n"
        f"  source_catalog: {catalog_path.as_posix()}\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  primary_mode:\n"
        "    dry: false\n"
        "    task_limit: 1\n"
        "  primary_conditions:\n"
        "    - condition_label: spec2vision\n"
        "    - condition_label: spec2vision_no_critic\n"
        "      disabled_roles:\n"
        "        - critic\n"
        "  repeats:\n"
        "    primary: 2\n"
        "  baseline_runners: []\n",
    )

    artifact_root = tmp_path / "artifacts" / "spec2vision"
    snapshot_path = (
        artifact_root / "experiment_waves" / "wave-001" / "history_snapshot.json"
    )
    _write(
        snapshot_path,
        json.dumps(
            {
                "version": "spec2vision-history-snapshot/v0.1",
                "history_limit": 10,
                "run_history": [],
                "failure_patterns": [],
                "snapshot_ref": snapshot_path.as_posix(),
            },
            ensure_ascii=True,
            sort_keys=True,
            indent=2,
        )
        + "\n",
    )

    def _fake_group_command_runs(**kwargs):
        return {
            "group_id": "command-paper-experiment-test",
            "relative_path": "runs/command-paper-experiment-test",
            "run_ids": list(kwargs["run_ids"]),
        }

    def _fake_run_python_script(*, script_path: Path, args: list[str]):
        if script_path.name != "execute_primary_run.py":
            raise AssertionError(f"unexpected script path: {script_path}")
        _, worker_config = _load_worker_config_from_args(args)
        task_id = str(worker_config["task_id"])
        condition_label = str(worker_config["condition_label"])
        repeat_index = int(worker_config["repeat_index"])
        payload = {
            "task_id": task_id,
            "run_id": f"{condition_label}-{task_id}-{repeat_index}",
            "status": "completed",
            "artifact_count": 2,
            "finding_count": 0,
            "condition_label": condition_label,
            "disabled_roles": (
                ["critic"] if condition_label == "spec2vision_no_critic" else []
            ),
            "repeat_index": repeat_index,
            "repeat_count": 2,
            "repeat_seed": None,
            "repeat_group_id": (f"frozen-equivalence-test:{condition_label}:{task_id}"),
            "history_context": {
                "source": "frozen_wave_snapshot",
                "snapshot_ref": str(worker_config["history_snapshot_path"]),
                "history_limit": 10,
            },
        }
        return module.subprocess.CompletedProcess(
            [str(script_path), *args],
            0,
            json.dumps(payload, ensure_ascii=True, sort_keys=True),
            "",
        )

    monkeypatch.setattr(module, "_prepare_pinned_datasets", lambda **_: {})
    monkeypatch.setattr(module, "_run_python_script", _fake_run_python_script)
    monkeypatch.setattr(
        module,
        "_freeze_wave_history_snapshot",
        lambda **_: {
            "enabled": True,
            "mode": "frozen_wave_snapshot",
            "wave_id": "wave-001",
            "snapshot_path": snapshot_path.as_posix(),
            "snapshot_ref": snapshot_path.as_posix(),
            "history_limit": 10,
            "run_history_count": 0,
            "failure_pattern_count": 0,
            "reset_store_applied": True,
        },
    )
    monkeypatch.setattr(module, "_group_command_runs", _fake_group_command_runs)
    monkeypatch.setattr(
        module,
        "_collect_artifact_snapshot_for_runs_root",
        lambda runs_root: {
            "run_count": 4,
            "run_ids": [],
            "runs_root": runs_root.as_posix(),
        },
    )

    serial_summary = module.run_paper_experiment(
        config_path=config_path,
        artifact_root=artifact_root,
        db_path=tmp_path / "run_store.sqlite3",
        dataset_root=None,
        summary_output=tmp_path / "serial_summary.json",
        reset_store=True,
        skip_baselines=True,
        skip_metrics=True,
        skip_dataset_prepare=True,
        skip_report=True,
        max_workers=1,
        max_workers_source="cli",
        frozen_history_wave=True,
    )
    parallel_summary = module.run_paper_experiment(
        config_path=config_path,
        artifact_root=artifact_root,
        db_path=tmp_path / "run_store.sqlite3",
        dataset_root=None,
        summary_output=tmp_path / "parallel_summary.json",
        reset_store=True,
        skip_baselines=True,
        skip_metrics=True,
        skip_dataset_prepare=True,
        skip_report=True,
        max_workers=3,
        max_workers_source="cli",
        frozen_history_wave=True,
    )

    def _normalized(rows: list[dict[str, object]]) -> list[dict[str, object]]:
        return [
            {
                "task_id": row["task_id"],
                "run_id": row["run_id"],
                "status": row["status"],
                "condition_label": row["condition_label"],
                "disabled_roles": row["disabled_roles"],
                "repeat_index": row["repeat_index"],
                "repeat_count": row["repeat_count"],
                "repeat_seed": row["repeat_seed"],
                "repeat_group_id": row["repeat_group_id"],
                "history_context": row["history_context"],
            }
            for row in rows
        ]

    assert _normalized(serial_summary["primary_runs"]) == _normalized(
        parallel_summary["primary_runs"]
    )
    assert serial_summary["run_group"] == parallel_summary["run_group"]


def test_resolve_repeat_plan_supports_large_repeat_counts_deterministically(
    tmp_path: Path,
) -> None:
    del tmp_path
    module = _load_module()
    execution = {
        "repeats": {
            "primary": 10,
            "seed_start": 101,
            "seed_stride": 3,
        }
    }
    plan = module._resolve_repeat_plan(execution=execution, condition="primary")
    assert len(plan) == 10
    assert [int(item["repeat_index"]) for item in plan] == list(range(10))
    assert all(int(item["repeat_count"]) == 10 for item in plan)
    assert [int(item["repeat_seed"]) for item in plan] == [
        101,
        104,
        107,
        110,
        113,
        116,
        119,
        122,
        125,
        128,
    ]


def test_resolve_repeat_plan_supports_first_class_execution_repeat_keys(
    tmp_path: Path,
) -> None:
    del tmp_path
    module = _load_module()
    execution = {
        "repeat_count": 8,
        "primary_repeat_count": 10,
        "baseline_repeat_count": 5,
        "repeats": {
            "seed_start": 200,
            "seed_stride": 2,
        },
    }
    primary_plan = module._resolve_repeat_plan(execution=execution, condition="primary")
    baseline_plan = module._resolve_repeat_plan(
        execution=execution,
        condition="baseline",
    )
    assert len(primary_plan) == 10
    assert all(int(item["repeat_count"]) == 10 for item in primary_plan)
    assert [int(item["repeat_seed"]) for item in primary_plan[:4]] == [
        200,
        202,
        204,
        206,
    ]
    assert len(baseline_plan) == 5
    assert all(int(item["repeat_count"]) == 5 for item in baseline_plan)
    assert [int(item["repeat_seed"]) for item in baseline_plan] == [
        200,
        202,
        204,
        206,
        208,
    ]


def test_resolve_primary_execution_plan_supports_task_group_and_subset_filters(
    tmp_path: Path,
) -> None:
    module = _load_module()
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "    slug: paper-001\n"
        "  - id: paper-002\n"
        "    slug: paper-002\n"
        "  - id: paper-003\n"
        "    slug: paper-003\n",
    )
    config = {
        "tasks": {
            "source_catalog": str(catalog_path),
            "task_ids": ["paper-001", "paper-002", "paper-003"],
            "task_subset": ["paper-002", "paper-003"],
            "task_groups": {"stress_subset": ["paper-001", "paper-003"]},
            "task_group": "stress_subset",
        },
        "execution": {
            "primary_mode": {"task_limit": 10},
            "baseline_runners": [],
        },
    }
    plan = module._resolve_primary_execution_plan(root=tmp_path, config=config)
    assert plan["selected_ids"] == ["paper-003"]


def test_resolve_primary_conditions_supports_generator_mechanism_switches(
    tmp_path: Path,
) -> None:
    del tmp_path
    module = _load_module()
    execution = {
        "primary_mode": {
            "condition_label": "spec2vision",
            "mechanism_switches": {
                "compatibility_scaffold_enabled": True,
                "generator_static_preflight_enabled": True,
                "architect_contract_guidance_enabled": True,
                "structural_repair_enabled": True,
                "history_context_enabled": True,
            },
        },
        "primary_conditions": [
            {"condition_label": "spec2vision"},
            {
                "condition_label": "spec2vision_no_compatibility_scaffold",
                "mechanism_switches": {"compatibility_scaffold_enabled": False},
            },
            {
                "condition_label": "spec2vision_no_generator_static_preflight",
                "mechanism_switches": {"generator_static_preflight_enabled": False},
            },
            {
                "condition_label": "spec2vision_no_architect_contract_guidance",
                "mechanism_switches": {"architect_contract_guidance_enabled": False},
            },
            {
                "condition_label": "spec2vision_no_structural_repair",
                "mechanism_switches": {"structural_repair_enabled": False},
            },
            {
                "condition_label": "spec2vision_no_history_context",
                "mechanism_switches": {"history_context_enabled": False},
            },
        ],
    }
    resolved = module._resolve_primary_conditions(execution)
    by_label = {str(item["condition_label"]): item for item in resolved}
    assert (
        by_label["spec2vision"]["mechanism_switches"]["compatibility_scaffold_enabled"]
        is True
    )
    assert (
        by_label["spec2vision"]["mechanism_switches"][
            "generator_static_preflight_enabled"
        ]
        is True
    )
    assert (
        by_label["spec2vision"]["mechanism_switches"][
            "architect_contract_guidance_enabled"
        ]
        is True
    )
    assert (
        by_label["spec2vision"]["mechanism_switches"]["structural_repair_enabled"]
        is True
    )
    assert (
        by_label["spec2vision"]["mechanism_switches"]["history_context_enabled"] is True
    )
    assert (
        by_label["spec2vision_no_compatibility_scaffold"]["mechanism_switches"][
            "compatibility_scaffold_enabled"
        ]
        is False
    )
    assert (
        by_label["spec2vision_no_compatibility_scaffold"]["mechanism_switches"][
            "generator_static_preflight_enabled"
        ]
        is True
    )
    assert (
        by_label["spec2vision_no_compatibility_scaffold"]["mechanism_switches"][
            "architect_contract_guidance_enabled"
        ]
        is True
    )
    assert (
        by_label["spec2vision_no_compatibility_scaffold"]["mechanism_switches"][
            "structural_repair_enabled"
        ]
        is True
    )
    assert (
        by_label["spec2vision_no_generator_static_preflight"]["mechanism_switches"][
            "generator_static_preflight_enabled"
        ]
        is False
    )
    assert (
        by_label["spec2vision_no_generator_static_preflight"]["mechanism_switches"][
            "architect_contract_guidance_enabled"
        ]
        is True
    )
    assert (
        by_label["spec2vision_no_architect_contract_guidance"]["mechanism_switches"][
            "architect_contract_guidance_enabled"
        ]
        is False
    )
    assert (
        by_label["spec2vision_no_architect_contract_guidance"]["mechanism_switches"][
            "generator_static_preflight_enabled"
        ]
        is True
    )
    assert (
        by_label["spec2vision_no_structural_repair"]["mechanism_switches"][
            "compatibility_scaffold_enabled"
        ]
        is True
    )
    assert (
        by_label["spec2vision_no_structural_repair"]["mechanism_switches"][
            "structural_repair_enabled"
        ]
        is False
    )
    assert (
        by_label["spec2vision_no_history_context"]["mechanism_switches"][
            "history_context_enabled"
        ]
        is False
    )


def test_paper_experiment_main_conditions_include_no_compatibility_scaffold() -> None:
    module = _load_module()
    root = Path(__file__).resolve().parents[4]
    config_path = (
        root / "research" / "cv-bench" / "experiments" / "paper_experiment.yaml"
    )
    config_payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    execution = module._as_mapping(module._as_mapping(config_payload).get("execution"))
    resolved = module._resolve_primary_conditions(execution)
    by_label = {str(item["condition_label"]): item for item in resolved}

    assert "spec2vision" in by_label
    assert "spec2vision_no_compatibility_scaffold" in by_label
    assert "spec2vision_no_generator_static_preflight" in by_label
    assert "spec2vision_no_architect_contract_guidance" in by_label
    assert (
        by_label["spec2vision"]["mechanism_switches"]["compatibility_scaffold_enabled"]
        is True
    )
    assert (
        by_label["spec2vision"]["mechanism_switches"][
            "generator_static_preflight_enabled"
        ]
        is True
    )
    assert (
        by_label["spec2vision"]["mechanism_switches"][
            "architect_contract_guidance_enabled"
        ]
        is True
    )
    assert (
        by_label["spec2vision_no_compatibility_scaffold"]["mechanism_switches"][
            "compatibility_scaffold_enabled"
        ]
        is False
    )
    assert (
        by_label["spec2vision_no_generator_static_preflight"]["mechanism_switches"][
            "generator_static_preflight_enabled"
        ]
        is False
    )
    assert (
        by_label["spec2vision_no_architect_contract_guidance"]["mechanism_switches"][
            "architect_contract_guidance_enabled"
        ]
        is False
    )


def test_primary_evaluation_profile_resolution_is_explicit_and_stable(
    tmp_path: Path,
) -> None:
    del tmp_path
    module = _load_module()

    assert (
        module._primary_evaluation_profile(
            condition={"evaluation_profile": "critic_stress"},
            primary_mode={},
        )
        == "critic_stress"
    )
    assert (
        module._primary_evaluation_profile(
            condition={},
            primary_mode={"evaluation_profile": "critic-stress"},
        )
        == "critic_stress"
    )
    assert (
        module._primary_evaluation_profile(
            condition={"evaluation_profile": "unknown-profile"},
            primary_mode={},
        )
        == "standard"
    )


def test_primary_worker_args_include_mechanism_switches(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_module()
    spec_path = tmp_path / "specs" / "paper-001" / "spec.yaml"
    _write(
        spec_path,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: paper-001\n"
        "  title: Mechanism Switch Forwarding Test\n"
        "  objective: Validate forwarding\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: industrial\n"
        "data:\n"
        "  modalities: [image]\n"
        "  datasets:\n"
        "    - name: demo\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "pipeline:\n"
        "  stages: [ingest, detect, evaluate]\n"
        "  model_family: yolo\n"
        "quality:\n"
        "  metrics: [mAP@0.5]\n"
        "deliverables:\n"
        "  required_artifacts: [model_training_script]\n",
    )
    catalog_path = tmp_path / "catalog.yaml"
    _write(
        catalog_path,
        "version: paper-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: paper-001\n"
        "    slug: paper-001\n"
        f"    spec_path: {spec_path.as_posix()}\n",
    )
    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: mechanism-forwarding-test\n"
        "tasks:\n"
        f"  source_catalog: {catalog_path.as_posix()}\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  primary_mode:\n"
        "    dry: false\n"
        "    task_limit: 1\n"
        "    condition_label: spec2vision\n"
        "    evaluation_profile: critic_stress\n"
        "  primary_conditions:\n"
        "    - condition_label: spec2vision_no_compat_no_repair\n"
        "      mechanism_switches:\n"
        "        compatibility_scaffold_enabled: false\n"
        "        generator_static_preflight_enabled: false\n"
        "        architect_contract_guidance_enabled: false\n"
        "        structural_repair_enabled: false\n"
        "        history_context_enabled: false\n"
        "  repeats:\n"
        "    primary: 1\n"
        "  baseline_runners: []\n",
    )

    artifact_root = tmp_path / "artifacts" / "spec2vision"
    snapshot_path = (
        artifact_root / "experiment_waves" / "wave-001" / "history_snapshot.json"
    )
    _write(
        snapshot_path,
        json.dumps(
            {
                "version": "spec2vision-history-snapshot/v0.1",
                "history_limit": 10,
                "run_history": [],
                "failure_patterns": [],
                "snapshot_ref": snapshot_path.as_posix(),
            },
            ensure_ascii=True,
            sort_keys=True,
            indent=2,
        )
        + "\n",
    )
    captured_config: dict[str, object] = {}

    def _fake_run_python_script(*, script_path: Path, args: list[str]):
        assert script_path.name == "execute_primary_run.py"
        _, worker_config = _load_worker_config_from_args(args)
        captured_config.update(worker_config)
        payload = {
            "task_id": "paper-001",
            "run_id": "spec2vision_no_compat_no_repair-paper-001-0",
            "status": "completed",
            "artifact_count": 1,
            "finding_count": 0,
            "condition_label": "spec2vision_no_compat_no_repair",
            "disabled_roles": [],
            "repeat_index": 0,
            "repeat_count": 1,
            "repeat_seed": None,
            "repeat_group_id": "mechanism-forwarding-test:spec2vision_no_compat_no_repair:paper-001",
            "mechanism_switches": {
                "compatibility_scaffold_enabled": False,
                "generator_static_preflight_enabled": False,
                "architect_contract_guidance_enabled": False,
                "structural_repair_enabled": False,
                "history_context_enabled": False,
            },
            "evaluation_profile": "critic_stress",
            "wave_id": "wave-001",
        }
        return module.subprocess.CompletedProcess(
            [str(script_path), *args],
            0,
            json.dumps(payload, ensure_ascii=True, sort_keys=True),
            "",
        )

    monkeypatch.setattr(module, "_prepare_pinned_datasets", lambda **_: {})
    monkeypatch.setattr(module, "_run_python_script", _fake_run_python_script)
    monkeypatch.setattr(
        module,
        "_freeze_wave_history_snapshot",
        lambda **_: {
            "enabled": True,
            "mode": "frozen_wave_snapshot",
            "wave_id": "wave-001",
            "snapshot_path": snapshot_path.as_posix(),
            "snapshot_ref": snapshot_path.as_posix(),
            "history_limit": 10,
            "run_history_count": 0,
            "failure_pattern_count": 0,
            "reset_store_applied": True,
        },
    )
    monkeypatch.setattr(
        module,
        "_group_command_runs",
        lambda **kwargs: {
            "group_id": "command-paper-experiment-test",
            "relative_path": "runs/command-paper-experiment-test",
            "run_ids": list(kwargs["run_ids"]),
        },
    )
    monkeypatch.setattr(
        module,
        "_collect_artifact_snapshot_for_runs_root",
        lambda runs_root: {
            "run_count": 1,
            "run_ids": [],
            "runs_root": runs_root.as_posix(),
        },
    )

    summary = module.run_paper_experiment(
        config_path=config_path,
        artifact_root=artifact_root,
        db_path=tmp_path / "run_store.sqlite3",
        dataset_root=None,
        summary_output=tmp_path / "summary.json",
        reset_store=True,
        skip_baselines=True,
        skip_metrics=True,
        skip_dataset_prepare=True,
        skip_report=True,
        max_workers=2,
        max_workers_source="cli",
        frozen_history_wave=True,
    )

    assert captured_config["evaluation_profile"] == "critic_stress"
    assert captured_config["history_snapshot_path"] == snapshot_path.as_posix()
    assert captured_config["wave_id"] == "wave-001"
    assert captured_config["mechanism_switches"] == {
        "compatibility_scaffold_enabled": False,
        "generator_static_preflight_enabled": False,
        "architect_contract_guidance_enabled": False,
        "structural_repair_enabled": False,
        "history_context_enabled": False,
    }
    assert summary["primary_runs"][0]["mechanism_switches"] == {
        "compatibility_scaffold_enabled": False,
        "generator_static_preflight_enabled": False,
        "architect_contract_guidance_enabled": False,
        "structural_repair_enabled": False,
        "history_context_enabled": False,
    }
    assert summary["primary_runs"][0]["evaluation_profile"] == "critic_stress"


def test_apply_execution_overrides_updates_repeat_and_task_filters(
    tmp_path: Path,
) -> None:
    del tmp_path
    module = _load_module()
    config = {
        "tasks": {
            "task_ids": ["paper-001", "paper-002"],
            "task_groups": {"stress": ["paper-001"]},
        },
        "execution": {
            "repeat_count": 2,
            "primary_repeat_count": 2,
            "baseline_repeat_count": 2,
            "repeats": {
                "default": 2,
            },
        },
    }
    patched = module._apply_execution_overrides(
        config=config,
        repeat_count=5,
        primary_repeat_count=5,
        baseline_repeat_count=5,
        task_subset=["paper-002"],
        task_groups=["stress"],
        task_ids=["paper-002", "paper-003"],
    )
    execution = patched["execution"]
    tasks = patched["tasks"]
    assert int(execution["repeat_count"]) == 5
    assert int(execution["primary_repeat_count"]) == 5
    assert int(execution["baseline_repeat_count"]) == 5
    assert int(execution["repeats"]["default"]) == 5
    assert int(execution["repeats"]["primary"]) == 5
    assert int(execution["repeats"]["baselines"]) == 5
    assert tasks["task_subset"] == ["paper-002"]
    assert tasks["task_group"] == ["stress"]
    assert tasks["task_ids"] == ["paper-002", "paper-003"]


def test_run_paper_experiment_summary_uses_declared_repeat_config(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_module()
    config_path = tmp_path / "paper_experiment.yaml"
    _write(
        config_path,
        "version: paper-experiment/v0.1\n"
        "experiment_id: declared-repeat-summary\n"
        "tasks:\n"
        "  source_catalog: specs/tasks/paper/catalog.yaml\n"
        "  task_ids:\n"
        "    - paper-001\n"
        "execution:\n"
        "  repeat_count: 2\n"
        "  primary_repeat_count: 2\n"
        "  baseline_repeat_count: 2\n"
        "  repeats:\n"
        "    default: 2\n"
        "  baseline_runners: []\n",
    )
    monkeypatch.setattr(module, "_create_primary_runs", lambda **_: [])
    monkeypatch.setattr(
        module,
        "_collect_artifact_snapshot_for_runs_root",
        lambda *_: {"run_count": 0, "run_ids": []},
    )
    monkeypatch.setattr(
        module,
        "_run_shallow_contract_checks",
        lambda **_: {
            "run_count": 0,
            "passed_count": 0,
            "applicable_count": 0,
            "by_condition": {},
            "runs": [],
        },
    )
    summary = module.run_paper_experiment(
        config_path=config_path,
        artifact_root=tmp_path / "artifacts" / "spec2vision",
        db_path=tmp_path / "run_store.sqlite3",
        dataset_root=None,
        summary_output=tmp_path / "summary.json",
        reset_store=True,
        skip_baselines=True,
        skip_metrics=True,
        skip_dataset_prepare=True,
        skip_report=True,
        repeat_count_override=5,
        primary_repeat_count_override=5,
        baseline_repeat_count_override=5,
    )
    assert int(summary["repeat_config"]["repeat_count"]) == 5
    assert int(summary["repeat_config"]["primary_repeat_count"]) == 5
    assert int(summary["repeat_config"]["baseline_repeat_count"]) == 5
    assert summary["execution_overrides"]["repeat_count_override"] == 5
    assert summary["shallow_contract"]["run_count"] == 0


def test_resolve_primary_execution_plan_supports_public_catalog_slice(
    tmp_path: Path,
) -> None:
    module = _load_module()
    spec_path = tmp_path / "specs" / "public-coco-001" / "spec.yaml"
    _write(
        spec_path,
        "version: cv-spec/v0.1\n"
        "task:\n"
        "  id: public-coco-001\n"
        "  title: Public Validation Slice\n"
        "  objective: Run external public task through same pipeline\n"
        "  type: detection\n"
        "domain:\n"
        "  vertical: general-vision\n"
        "data:\n"
        "  modalities: [image]\n"
        "  datasets:\n"
        "    - name: COCO2017\n"
        "      split: train\n"
        "      annotation_type: bbox\n"
        "pipeline:\n"
        "  stages: [ingest, detect, evaluate]\n"
        "  model_family: yolo\n"
        "quality:\n"
        "  metrics: [mAP@0.5]\n"
        "deliverables:\n"
        "  required_artifacts: [model_training_script]\n",
    )
    catalog_path = tmp_path / "public_catalog.yaml"
    _write(
        catalog_path,
        "version: public-task-catalog/v0.1\n"
        "tasks:\n"
        "  - id: public-coco-001\n"
        "    slug: public-coco-001\n"
        f"    spec_path: {spec_path.as_posix()}\n",
    )
    config = {
        "tasks": {
            "source_catalog": catalog_path.as_posix(),
            "task_ids": ["public-coco-001"],
        },
        "execution": {
            "primary_mode": {
                "task_limit": 1,
                "dry": False,
            },
            "baseline_runners": [],
            "repeats": {"primary": 2},
        },
    }
    plan = module._resolve_primary_execution_plan(root=Path.cwd(), config=config)
    assert plan["selected_ids"] == ["public-coco-001"]
    repeat_plan = plan["repeat_plan"]
    assert len(repeat_plan) == 2
    assert all(int(item["repeat_count"]) == 2 for item in repeat_plan)
