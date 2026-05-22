from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "shallow_contract.py"
    spec = importlib.util.spec_from_file_location(
        "shallow_contract_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def test_evaluate_shallow_contract_flags_metric_overlap_and_mock_markers(
    tmp_path: Path,
) -> None:
    module = _load_module()
    run_dir = tmp_path / "run-001"
    _write(
        run_dir / "run.json",
        json.dumps(
            {
                "run_id": "run-001",
                "task_id": "paper-001",
                "config_snapshot": {"condition_label": "spec2vision"},
            },
            ensure_ascii=True,
            sort_keys=True,
            indent=2,
        )
        + "\n",
    )
    _write(
        run_dir / "roles" / "generator" / "configs" / "default.yaml",
        "task_id: paper-001\n"
        "runtime:\n"
        "  dry_run_only: true\n"
        "data_path: demo/train\n"
        "eval:\n"
        "  enabled: true\n"
        "  metrics: [mAP]\n",
    )
    _write(
        run_dir / "roles" / "generator" / "src" / "paper_001" / "eval.py",
        "def evaluate():\n    # Mock metrics for dry run\n    return {'mAP': 0.5}\n",
    )
    report = module.evaluate_shallow_contract(
        run_dir=run_dir,
        task_spec={
            "task": {"type": "detection"},
            "quality": {
                "metrics": ["mAP@0.5", "recall_small_objects", "latency_p95_ms"]
            },
        },
    )
    assert report["applicable"] is True
    assert report["passed"] is False
    finding_codes = {
        str(item["code"]) for item in report["findings"] if isinstance(item, dict)
    }
    assert "SHALLOW_CONTRACT_EXPECTED_METRIC_OVERLAP_LOW" in finding_codes
    assert "SHALLOW_CONTRACT_MOCK_OR_SIMULATION_MARKERS" in finding_codes


def test_evaluate_shallow_contract_skips_naive_prompt_condition(tmp_path: Path) -> None:
    module = _load_module()
    run_dir = tmp_path / "baseline-naive-001"
    _write(
        run_dir / "run.json",
        json.dumps(
            {
                "run_id": "baseline-naive-001",
                "task_id": "paper-001",
                "config_snapshot": {"condition_label": "naive_prompt"},
            },
            ensure_ascii=True,
            sort_keys=True,
            indent=2,
        )
        + "\n",
    )
    report = module.evaluate_shallow_contract(run_dir=run_dir, task_spec={})
    assert report["applicable"] is False
    assert report["passed"] is True


def test_shallow_contract_temporal_action_family_tracks_explicit_native_type(
    tmp_path: Path,
) -> None:
    module = _load_module()
    run_dir = tmp_path / "run-002"
    _write(
        run_dir / "run.json",
        json.dumps(
            {
                "run_id": "run-002",
                "task_id": "paper-010",
                "config_snapshot": {"condition_label": "spec2vision"},
            },
            ensure_ascii=True,
            sort_keys=True,
            indent=2,
        )
        + "\n",
    )
    _write(
        run_dir / "roles" / "generator" / "configs" / "default.yaml",
        "task_id: paper-010\n"
        "runtime:\n"
        "  dry_run_only: true\n"
        "task:\n"
        "  type: temporal-action-recognition\n"
        "data:\n"
        "  datasets:\n"
        "    - path: clips/train\n"
        "eval:\n"
        "  enabled: true\n"
        "  metrics: [top1_accuracy, f1_macro, latency_p95_ms]\n",
    )
    _write(
        run_dir / "roles" / "generator" / "src" / "paper_010" / "main.py",
        "def main(argv=None):\n    return 0\n",
    )
    report = module.evaluate_shallow_contract(
        run_dir=run_dir,
        task_spec={
            "task": {"type": "temporal-action-recognition"},
            "quality": {"metrics": ["top1_accuracy", "f1_macro"]},
        },
    )
    codes = {str(item["code"]) for item in report["findings"] if isinstance(item, dict)}
    assert "SHALLOW_CONTRACT_TASK_FAMILY_MISMATCH" not in codes


def test_shallow_contract_understands_native_depth_metric_aliases(
    tmp_path: Path,
) -> None:
    module = _load_module()
    run_dir = tmp_path / "run-depth-001"
    _write(
        run_dir / "run.json",
        json.dumps(
            {
                "run_id": "run-depth-001",
                "task_id": "paper-011",
                "config_snapshot": {"condition_label": "spec2vision"},
            },
            ensure_ascii=True,
            sort_keys=True,
            indent=2,
        )
        + "\n",
    )
    _write(
        run_dir / "roles" / "generator" / "configs" / "default.yaml",
        "task_id: paper-011\n"
        "runtime:\n"
        "  dry_run_only: true\n"
        "eval:\n"
        "  enabled: true\n"
        "  metrics: [abs_rel, rmse, latency_p95_ms]\n",
    )
    _write(
        run_dir / "roles" / "generator" / "src" / "paper_011" / "eval.py",
        "def evaluate():\n    return {'abs_rel': 0.1, 'rmse': 1.0}\n",
    )
    report = module.evaluate_shallow_contract(
        run_dir=run_dir,
        task_spec={
            "task": {"type": "depth-estimation"},
            "quality": {"metrics": ["abs_rel", "rmse", "delta1"]},
        },
    )
    codes = {str(item["code"]) for item in report["findings"] if isinstance(item, dict)}
    assert "SHALLOW_CONTRACT_TASK_FAMILY_MISMATCH" not in codes


def test_shallow_contract_understands_native_3d_metric_aliases(
    tmp_path: Path,
) -> None:
    module = _load_module()
    run_dir = tmp_path / "run-3d-001"
    _write(
        run_dir / "run.json",
        json.dumps(
            {
                "run_id": "run-3d-001",
                "task_id": "paper-016",
                "config_snapshot": {"condition_label": "spec2vision"},
            },
            ensure_ascii=True,
            sort_keys=True,
            indent=2,
        )
        + "\n",
    )
    _write(
        run_dir / "roles" / "generator" / "configs" / "default.yaml",
        "task_id: paper-016\n"
        "runtime:\n"
        "  dry_run_only: true\n"
        "data:\n"
        "  datasets:\n"
        "    - path: scans/train\n"
        "eval:\n"
        "  enabled: true\n"
        "  metrics: [ap_3d, ap_bev, latency_p95_ms]\n",
    )
    _write(
        run_dir / "roles" / "generator" / "src" / "paper_016" / "eval.py",
        "def evaluate():\n    return {'ap_3d': 0.1, 'ap_bev': 0.2}\n",
    )
    report = module.evaluate_shallow_contract(
        run_dir=run_dir,
        task_spec={
            "task": {"type": "3d-detection"},
            "quality": {"metrics": ["ap_3d", "ap_bev", "orientation_score"]},
        },
    )
    codes = {str(item["code"]) for item in report["findings"] if isinstance(item, dict)}
    assert "SHALLOW_CONTRACT_TASK_FAMILY_MISMATCH" not in codes


def test_evaluate_shallow_contract_uses_experiment_manifest_condition_label(
    tmp_path: Path,
) -> None:
    module = _load_module()
    run_dir = tmp_path / "run-no-critic-001"
    _write(
        run_dir / "experiment" / "experiment_manifest.json",
        json.dumps(
            {
                "experiment_repeat": {"condition_label": "spec2vision_no_critic"},
                "orchestration_variant": {"condition_label": "spec2vision_no_critic"},
            },
            ensure_ascii=True,
            sort_keys=True,
            indent=2,
        )
        + "\n",
    )
    _write(
        run_dir / "roles" / "generator" / "configs" / "default.yaml",
        "task_id: paper-001\n"
        "runtime:\n"
        "  dry_run_only: true\n"
        "task:\n"
        "  type: detection\n"
        "data:\n"
        "  datasets:\n"
        "    - path: data/train\n"
        "eval:\n"
        "  enabled: true\n"
        "  metrics: [mAP@0.5, recall_small_objects]\n",
    )
    _write(
        run_dir / "roles" / "generator" / "src" / "paper_001" / "eval.py",
        "def evaluate():\n    return {'mAP@0.5': 0.5, 'recall_small_objects': 0.3}\n",
    )
    report = module.evaluate_shallow_contract(
        run_dir=run_dir,
        task_spec={
            "task": {"type": "detection"},
            "quality": {"metrics": ["mAP@0.5", "recall_small_objects"]},
        },
    )
    assert report["condition"] == "spec2vision_no_critic"


def test_evaluate_shallow_contract_supports_spec_aware_coding_baseline(
    tmp_path: Path,
) -> None:
    module = _load_module()
    run_dir = tmp_path / "baseline-coding-spec-aware-001"
    _write(
        run_dir / "baselines" / "coding_agent_spec_aware" / "run.json",
        json.dumps(
            {
                "run_id": "baseline-coding-spec-aware-001",
                "task_id": "paper-002",
                "config_snapshot": {"mode": "coding_agent_spec_aware"},
            },
            ensure_ascii=True,
            sort_keys=True,
            indent=2,
        )
        + "\n",
    )
    _write(
        run_dir
        / "baselines"
        / "coding_agent_spec_aware"
        / "workspace"
        / "generator"
        / "configs"
        / "default.yaml",
        "task_id: paper-002\n"
        "runtime:\n"
        "  dry_run_only: true\n"
        "task:\n"
        "  type: detection\n"
        "data:\n"
        "  datasets:\n"
        "    - path: data/train\n"
        "eval:\n"
        "  enabled: true\n"
        "  metrics: [mAP@0.5, recall_small_objects]\n",
    )
    _write(
        run_dir
        / "baselines"
        / "coding_agent_spec_aware"
        / "workspace"
        / "generator"
        / "src"
        / "paper_002"
        / "eval.py",
        "def evaluate():\n    return {'mAP@0.5': 0.5, 'recall_small_objects': 0.3}\n",
    )
    _write(
        run_dir
        / "baselines"
        / "coding_agent_spec_aware"
        / "workspace"
        / "generator"
        / "src"
        / "paper_002"
        / "main.py",
        "def main(argv=None):\n    return 0\n",
    )
    report = module.evaluate_shallow_contract(
        run_dir=run_dir,
        task_spec={
            "task": {"type": "detection"},
            "quality": {"metrics": ["mAP@0.5", "recall_small_objects"]},
        },
    )
    assert report["condition"] == "coding_agent_spec_aware"
    assert report["applicable"] is True


def test_evaluate_shallow_contract_supports_source_spec_single_agent_baseline(
    tmp_path: Path,
) -> None:
    module = _load_module()
    run_dir = tmp_path / "baseline-source-spec-001"
    _write(
        run_dir / "baselines" / "single_agent_source_spec" / "run.json",
        json.dumps(
            {
                "run_id": "baseline-source-spec-001",
                "task_id": "paper-001",
                "config_snapshot": {"mode": "single_agent_source_spec"},
            },
            ensure_ascii=True,
            sort_keys=True,
            indent=2,
        )
        + "\n",
    )
    config_path = (
        run_dir
        / "baselines"
        / "single_agent_source_spec"
        / "workspace"
        / "generator"
        / "configs"
        / "default.yaml"
    )
    _write(
        config_path,
        "task_id: paper-001\n"
        "runtime:\n"
        "  dry_run_only: true\n"
        "task:\n"
        "  type: detection\n"
        "data:\n"
        "  datasets:\n"
        "    - path: data/train\n"
        "eval:\n"
        "  enabled: true\n"
        "  metrics: [mAP@0.5, recall_small_objects]\n",
    )
    _write(
        run_dir
        / "baselines"
        / "single_agent_source_spec"
        / "workspace"
        / "generator"
        / "src"
        / "paper_001"
        / "eval.py",
        "def evaluate():\n    return {'mAP@0.5': 0.5, 'recall_small_objects': 0.3}\n",
    )
    report = module.evaluate_shallow_contract(
        run_dir=run_dir,
        task_spec={
            "task": {"type": "detection"},
            "quality": {"metrics": ["mAP@0.5", "recall_small_objects"]},
        },
    )
    assert report["condition"] == "single_agent_source_spec"
    assert report["applicable"] is True
    assert report["checks"]["config_present"] is True
    assert "SHALLOW_CONTRACT_CONFIG_MISSING" not in {
        str(item["code"]) for item in report["findings"] if isinstance(item, dict)
    }
    assert config_path.as_posix() in report["evidence_paths"]
