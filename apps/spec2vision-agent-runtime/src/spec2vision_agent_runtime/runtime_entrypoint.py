from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from spec2vision_agent_runtime.roles.base import bounded_log

RUNTIME_CONFIG_RELATIVE_PATH = Path("generator") / "configs" / "default.yaml"


def runtime_config_path(artifact_root: Path) -> Path:
    return artifact_root / RUNTIME_CONFIG_RELATIVE_PATH


def runtime_entrypoint_command(*, project_name: str, config_path: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        f"{project_name}.main",
        "--dry-run",
        "--config",
        str(config_path),
    ]


def runtime_config_argument(*, artifact_root: Path, config_path: Path) -> Path:
    working_root = artifact_root.resolve()
    resolved_config_path = config_path.resolve()
    # AI-ANCHOR: runtime-entrypoint-config-path: keep the subprocess CLI argument
    # relative to the role cwd when possible so `--config` resolves correctly for
    # both relative and absolute artifact roots.
    try:
        return resolved_config_path.relative_to(working_root)
    except ValueError:
        return resolved_config_path


def pythonpath_env(project_src: Path) -> dict[str, str]:
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    src_path = str(project_src.resolve())
    env["PYTHONPATH"] = (
        src_path
        if not existing_pythonpath
        else f"{src_path}{os.pathsep}{existing_pythonpath}"
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def cleanup_runtime_byproducts(artifact_root: Path) -> None:
    for path in sorted(artifact_root.rglob("__pycache__")):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
    for path in sorted(artifact_root.rglob("*.pyc")):
        if path.is_file():
            path.unlink(missing_ok=True)
    pytest_cache = artifact_root / ".pytest_cache"
    if pytest_cache.exists():
        shutil.rmtree(pytest_cache, ignore_errors=True)


def extract_traceback_excerpt(stdout: str, stderr: str) -> str:
    combined = f"{stdout}\n{stderr}".strip()
    if not combined:
        return ""
    if "Traceback" in combined:
        tail = combined.split("Traceback", maxsplit=1)[1]
        return bounded_log(f"Traceback{tail}", max_chars=2000)
    return bounded_log(combined, max_chars=2000)


def local_module_roots(package_root: Path) -> set[str]:
    roots: set[str] = set()
    if not package_root.exists():
        return roots
    for path in sorted(package_root.rglob("*.py")):
        if not path.is_file():
            continue
        relative = path.relative_to(package_root)
        module_parts = list(relative.with_suffix("").parts)
        if module_parts and module_parts[-1] == "__init__":
            module_parts = module_parts[:-1]
        if module_parts:
            roots.add(module_parts[0])
    return roots


def _matches_scoped_module(
    module_name: str,
    *,
    project_name: str,
    scoped_module_roots: set[str],
) -> bool:
    if module_name == project_name or module_name.startswith(f"{project_name}."):
        return True
    return any(
        module_name == root or module_name.startswith(f"{root}.")
        for root in scoped_module_roots
    )


def probe_generated_entrypoint_import(
    *,
    project_src: Path,
    project_name: str,
    local_module_roots: Iterable[str] = (),
) -> tuple[bool, str]:
    module_name = f"{project_name}.main"
    import_path = str(project_src.resolve())
    scoped_module_roots = {
        str(item).strip()
        for item in local_module_roots
        if str(item).strip() and str(item).strip() != project_name
    }
    prior_modules = {
        name: module
        for name, module in list(sys.modules.items())
        if _matches_scoped_module(
            name,
            project_name=project_name,
            scoped_module_roots=scoped_module_roots,
        )
    }
    # AI-ANCHOR: runtime-entrypoint-import-isolation: scrub current-package and
    # generated local-module roots from sys.modules so import probes cannot pass
    # because of stale modules left behind by earlier runs in the same process.
    try:
        sys.path.insert(0, import_path)
        importlib.invalidate_caches()
        for name in prior_modules:
            sys.modules.pop(name, None)
        importlib.import_module(module_name)
        return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        loaded_names = [
            name
            for name in list(sys.modules)
            if _matches_scoped_module(
                name,
                project_name=project_name,
                scoped_module_roots=scoped_module_roots,
            )
        ]
        for name in loaded_names:
            sys.modules.pop(name, None)
        for name, module in prior_modules.items():
            sys.modules[name] = module
        if sys.path and sys.path[0] == import_path:
            sys.path.pop(0)
        else:
            try:
                sys.path.remove(import_path)
            except ValueError:
                pass


def run_runtime_entrypoint_contract(
    *,
    artifact_root: Path,
    project_src: Path,
    project_name: str,
    local_module_roots: Iterable[str] = (),
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    working_root = artifact_root.resolve()
    config_path = runtime_config_path(working_root)
    config_argument = runtime_config_argument(
        artifact_root=working_root,
        config_path=config_path,
    )
    config_exists = config_path.exists()
    import_passed, import_error = probe_generated_entrypoint_import(
        project_src=project_src,
        project_name=project_name,
        local_module_roots=local_module_roots,
    )
    dry_run_cmd = runtime_entrypoint_command(
        project_name=project_name,
        config_path=config_argument,
    )
    dry_run_stdout = ""
    dry_run_stderr = ""
    dry_run_exit_code: int | None = None
    dry_run_timeout = False
    if config_exists:
        try:
            completed = subprocess.run(
                dry_run_cmd,
                cwd=working_root,
                env=pythonpath_env(project_src),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            dry_run_stdout = completed.stdout or ""
            dry_run_stderr = completed.stderr or ""
            dry_run_exit_code = int(completed.returncode)
        except subprocess.TimeoutExpired as exc:
            dry_run_timeout = True
            dry_run_stderr = str(exc)
        finally:
            cleanup_runtime_byproducts(working_root)
    contract_passed = bool(
        config_exists
        and import_passed
        and not dry_run_timeout
        and dry_run_exit_code == 0
    )
    return {
        "status": "passed" if contract_passed else "failed",
        "config_path": str(config_path),
        "config_exists": config_exists,
        "import_check": {
            "passed": import_passed,
            "error": bounded_log(import_error, max_chars=2000),
        },
        "dry_run_check": {
            "command": dry_run_cmd,
            "timed_out": dry_run_timeout,
            "exit_code": dry_run_exit_code,
            "stdout_excerpt": bounded_log(dry_run_stdout, max_chars=4000),
            "stderr_excerpt": bounded_log(dry_run_stderr, max_chars=4000),
            "traceback_excerpt": extract_traceback_excerpt(
                dry_run_stdout, dry_run_stderr
            ),
        },
    }
