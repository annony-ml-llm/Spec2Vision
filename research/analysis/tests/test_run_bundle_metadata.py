from __future__ import annotations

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


def _load_module() -> ModuleType:
    module_path = _repo_root() / "research" / "analysis" / "run_bundle_metadata.py"
    spec = importlib.util.spec_from_file_location(
        "run_bundle_metadata_module",
        module_path,
    )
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


def test_load_bundle_metadata_extracts_repeat_wave_and_mechanism_switches(
    tmp_path: Path,
) -> None:
    module = _load_module()
    run_dir = tmp_path / "runs" / "run-001"
    _write_json(
        run_dir / "run.json",
        {
            "run_id": "run-001",
            "task_id": "paper-001",
            "status": "completed",
            "config_snapshot": {
                "condition_label": "spec2vision",
                "repeat_index": 2,
                "repeat_count": 10,
                "repeat_seed": 109,
                "repeat_group_id": "phase2-paper-bundle:spec2vision:paper-001",
                "mechanism_switches": {
                    "compatibility_scaffold_enabled": False,
                    "generator_static_preflight_enabled": False,
                    "architect_contract_guidance_enabled": False,
                    "structural_repair_enabled": True,
                    "history_context_enabled": False,
                },
                "wave_id": "wave-phase2-002",
            },
        },
    )
    _write_json(
        run_dir / "experiment" / "experiment_manifest.json",
        {
            "experiment_repeat": {
                "condition_label": "spec2vision",
                "repeat_index": 2,
                "repeat_count": 10,
                "repeat_seed": 109,
                "repeat_group_id": "phase2-paper-bundle:spec2vision:paper-001",
            },
            "orchestration_variant": {
                "condition_label": "spec2vision",
                "disabled_roles": [],
                "mechanism_switches": {
                    "compatibility_scaffold_enabled": False,
                    "generator_static_preflight_enabled": False,
                    "architect_contract_guidance_enabled": False,
                    "structural_repair_enabled": True,
                    "history_context_enabled": False,
                },
            },
            "experiment_wave": {"wave_id": "wave-phase2-002"},
        },
    )

    payload = module.load_bundle_metadata(run_dir=run_dir)

    assert payload["condition"] == "spec2vision"
    assert int(payload["repeat_index"]) == 2
    assert int(payload["repeat_count"]) == 10
    assert payload["repeat_seed"] == 109
    assert payload["repeat_group_id"] == "phase2-paper-bundle:spec2vision:paper-001"
    assert payload["wave_id"] == "wave-phase2-002"
    assert payload["mechanism_switches"] == {
        "compatibility_scaffold_enabled": False,
        "generator_static_preflight_enabled": False,
        "architect_contract_guidance_enabled": False,
        "structural_repair_enabled": True,
        "history_context_enabled": False,
    }


def test_load_bundle_metadata_defaults_mechanism_switches_to_enabled(
    tmp_path: Path,
) -> None:
    module = _load_module()
    run_dir = tmp_path / "runs" / "run-002"
    _write_json(
        run_dir / "run.json",
        {
            "run_id": "run-002",
            "task_id": "paper-001",
            "status": "failed",
            "config_snapshot": {"condition_label": "spec2vision"},
        },
    )

    payload = module.load_bundle_metadata(run_dir=run_dir)
    assert payload["mechanism_switches"] == {
        "compatibility_scaffold_enabled": True,
        "generator_static_preflight_enabled": True,
        "architect_contract_guidance_enabled": True,
        "structural_repair_enabled": True,
        "history_context_enabled": True,
    }
    assert payload["wave_id"] is None


def test_load_bundle_metadata_detects_spec_aware_coding_baseline(
    tmp_path: Path,
) -> None:
    module = _load_module()
    run_dir = tmp_path / "runs" / "baseline-coding-spec-aware-001"
    _write_json(
        run_dir / "baselines" / "coding_agent_spec_aware" / "run.json",
        {
            "run_id": "baseline-coding-spec-aware-001",
            "task_id": "paper-002",
            "status": "completed",
            "repeat_index": 1,
            "repeat_count": 3,
            "repeat_seed": 777,
            "repeat_group_id": "phase2-paper-bundle:coding_agent_spec_aware:paper-002",
            "config_snapshot": {
                "runner": "coding_agent_spec_aware_runner",
                "mode": "coding_agent_spec_aware",
            },
        },
    )

    payload = module.load_bundle_metadata(run_dir=run_dir)
    assert payload["condition"] == "coding_agent_spec_aware"
    assert payload["task_id"] == "paper-002"
    assert int(payload["repeat_index"]) == 1


def test_load_bundle_metadata_detects_source_spec_baseline(
    tmp_path: Path,
) -> None:
    module = _load_module()
    run_dir = tmp_path / "runs" / "baseline-source-spec-001"
    _write_json(
        run_dir / "baselines" / "single_agent_source_spec" / "run.json",
        {
            "run_id": "baseline-source-spec-001",
            "task_id": "paper-003",
            "status": "completed",
            "repeat_index": 2,
            "repeat_count": 3,
            "repeat_seed": 778,
            "repeat_group_id": "phase2-paper-bundle:single_agent_source_spec:paper-003",
            "config_snapshot": {
                "runner": "single_agent_source_spec_runner",
                "mode": "single_agent_source_spec",
            },
        },
    )

    payload = module.load_bundle_metadata(run_dir=run_dir)
    assert payload["condition"] == "single_agent_source_spec"
    assert payload["task_id"] == "paper-003"
    assert int(payload["repeat_index"]) == 2
