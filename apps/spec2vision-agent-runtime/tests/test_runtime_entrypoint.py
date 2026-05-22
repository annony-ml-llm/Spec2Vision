from __future__ import annotations

import sys
import types
from pathlib import Path

from spec2vision_agent_runtime.runtime_entrypoint import (
    local_module_roots,
    probe_generated_entrypoint_import,
    run_runtime_entrypoint_contract,
)


def _config_aware_main_content() -> str:
    return (
        "from __future__ import annotations\n\n"
        "import argparse\n"
        "from pathlib import Path\n\n"
        "import yaml\n\n"
        "def build_parser() -> argparse.ArgumentParser:\n"
        "    parser = argparse.ArgumentParser(description='demo')\n"
        "    parser.add_argument('--config', default='configs/default.yaml')\n"
        "    parser.add_argument('--dry-run', action='store_true')\n"
        "    return parser\n\n"
        "def main(argv: list[str] | None = None) -> int:\n"
        "    args = build_parser().parse_args(argv)\n"
        "    if args.dry_run:\n"
        "        with Path(args.config).open('r', encoding='utf-8') as stream:\n"
        "            yaml.safe_load(stream)\n"
        "        return 0\n"
        "    return 0\n\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"
    )


def _write_runtime_project(
    *,
    artifact_root: Path,
    project_name: str,
    main_content: str,
    local_module_name: str | None = None,
    local_module_content: str | None = None,
) -> Path:
    project_src = artifact_root / "generator" / "src"
    package_root = project_src / project_name
    package_root.mkdir(parents=True, exist_ok=True)
    (artifact_root / "generator" / "configs").mkdir(parents=True, exist_ok=True)
    (artifact_root / "generator" / "configs" / "default.yaml").write_text(
        "task_id: demo\nruntime:\n  dry_run_only: true\n",
        encoding="utf-8",
    )
    (package_root / "__init__.py").write_text("__all__ = ['main']\n", encoding="utf-8")
    (package_root / "main.py").write_text(main_content, encoding="utf-8")
    if local_module_name and local_module_content is not None:
        (package_root / f"{local_module_name}.py").write_text(
            local_module_content,
            encoding="utf-8",
        )
    return project_src


def test_runtime_entrypoint_contract_passes_for_config_aware_entrypoint_with_absolute_artifact_root(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-contract-pass" / "roles"
    project_name = "demo_project"
    project_src = _write_runtime_project(
        artifact_root=artifact_root,
        project_name=project_name,
        main_content=_config_aware_main_content(),
    )

    payload = run_runtime_entrypoint_contract(
        artifact_root=artifact_root,
        project_src=project_src,
        project_name=project_name,
    )

    assert payload["status"] == "passed"
    assert payload["import_check"]["passed"] is True
    assert payload["dry_run_check"]["exit_code"] == 0


def test_runtime_entrypoint_contract_passes_for_config_aware_entrypoint_with_relative_artifact_root(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    artifact_root = Path("runs") / "run-contract-pass-relative" / "roles"
    project_name = "demo_project"
    project_src = _write_runtime_project(
        artifact_root=artifact_root,
        project_name=project_name,
        main_content=_config_aware_main_content(),
    )

    payload = run_runtime_entrypoint_contract(
        artifact_root=artifact_root,
        project_src=project_src,
        project_name=project_name,
    )

    assert payload["status"] == "passed"
    assert payload["import_check"]["passed"] is True
    assert payload["dry_run_check"]["exit_code"] == 0


def test_runtime_entrypoint_contract_fails_when_entrypoint_rejects_config(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-contract-fail" / "roles"
    project_name = "demo_project"
    project_src = _write_runtime_project(
        artifact_root=artifact_root,
        project_name=project_name,
        main_content=(
            "from __future__ import annotations\n\n"
            "import argparse\n\n"
            "def build_parser() -> argparse.ArgumentParser:\n"
            "    parser = argparse.ArgumentParser(description='demo')\n"
            "    parser.add_argument('--dry-run', action='store_true')\n"
            "    return parser\n\n"
            "def main(argv: list[str] | None = None) -> int:\n"
            "    args = build_parser().parse_args(argv)\n"
            "    if args.dry_run:\n"
            "        return 0\n"
            "    return 0\n\n"
            "if __name__ == '__main__':\n"
            "    raise SystemExit(main())\n"
        ),
    )

    payload = run_runtime_entrypoint_contract(
        artifact_root=artifact_root,
        project_src=project_src,
        project_name=project_name,
    )

    assert payload["status"] == "failed"
    assert payload["import_check"]["passed"] is True
    assert payload["dry_run_check"]["exit_code"] == 2
    assert "unrecognized arguments: --config" in str(
        payload["dry_run_check"]["stderr_excerpt"]
    )


def test_runtime_entrypoint_contract_fails_when_required_config_is_missing(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-contract-missing-config" / "roles"
    project_name = "demo_project"
    project_src = _write_runtime_project(
        artifact_root=artifact_root,
        project_name=project_name,
        main_content=_config_aware_main_content(),
    )
    (artifact_root / "generator" / "configs" / "default.yaml").unlink()

    payload = run_runtime_entrypoint_contract(
        artifact_root=artifact_root,
        project_src=project_src,
        project_name=project_name,
    )

    assert payload["status"] == "failed"
    assert payload["config_exists"] is False
    assert payload["dry_run_check"]["exit_code"] is None


def test_probe_generated_entrypoint_import_isolates_stale_local_module_roots(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "runs" / "run-import-isolation" / "roles"
    project_name = "demo_project"
    local_module_name = "shadow_local_module"
    project_src = _write_runtime_project(
        artifact_root=artifact_root,
        project_name=project_name,
        main_content=(
            "from __future__ import annotations\n\n"
            f"from {local_module_name} import load_data\n\n"
            "def main(argv: list[str] | None = None) -> int:\n"
            "    return int(load_data()['status'] == 'ok')\n"
        ),
        local_module_name=local_module_name,
        local_module_content=(
            "from __future__ import annotations\n\n"
            "def load_data() -> dict[str, str]:\n"
            "    return {'status': 'ok'}\n"
        ),
    )
    stale_module = types.ModuleType(local_module_name)
    stale_module.load_data = lambda: {"status": "stale"}
    previous_module = sys.modules.get(local_module_name)
    sys.modules[local_module_name] = stale_module
    try:
        importable, import_error = probe_generated_entrypoint_import(
            project_src=project_src,
            project_name=project_name,
            local_module_roots=sorted(local_module_roots(project_src / project_name)),
        )
    finally:
        if previous_module is None:
            sys.modules.pop(local_module_name, None)
        else:
            sys.modules[local_module_name] = previous_module

    assert importable is False
    assert f"No module named '{local_module_name}'" in import_error
