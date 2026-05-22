from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
DEFAULT_ENV_VALUES = {
    "LLM_PROVIDER": "qwen",
    "LLM_MODEL": DEFAULT_MODEL,
    "LLM_BASE_URL": "",
    "LLM_ENDPOINT": "",
    "TEMPERATURE": "0.2",
    "TOP_P": "0.95",
    "MAX_TOKENS": "1024",
    "SEED": "42",
}

TORCH_INDEX_URL = {
    "cpu": "https://download.pytorch.org/whl/cpu",
    "cuda": "https://download.pytorch.org/whl/cu124",
    "rocm": "https://download.pytorch.org/whl/rocm6.1",
}


def detect_device() -> str:
    # AI-ANCHOR: qwen-setup-device-detect: deterministic local install device heuristic for cpu/cuda/rocm bootstrap.
    if shutil.which("nvidia-smi"):
        return "cuda"
    if shutil.which("rocminfo"):
        return "rocm"
    return "cpu"


def resolve_device(device: str) -> str:
    normalized = device.strip().lower()
    if normalized == "auto":
        return detect_device()
    if normalized not in {"cpu", "cuda", "rocm"}:
        raise ValueError(f"unsupported device '{device}'")
    return normalized


def _python_pip_available() -> bool:
    completed = subprocess.run(
        [sys.executable, "-m", "pip", "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0


def _ensure_python_pip() -> bool:
    if _python_pip_available():
        return True
    completed = subprocess.run(
        [sys.executable, "-m", "ensurepip", "--upgrade"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return False
    return _python_pip_available()


def _install_base_command() -> list[str]:
    # AI-ANCHOR: qwen-setup-installer: prefer uv pip for uv-managed envs; fallback to python pip (ensurepip bootstrap) when uv is unavailable.
    uv_path = shutil.which("uv")
    if uv_path:
        return [uv_path, "pip", "install", "--python", sys.executable]
    if _ensure_python_pip():
        return [sys.executable, "-m", "pip", "install"]
    raise RuntimeError(
        "unable to find an installer backend: uv not found and pip bootstrap failed"
    )


def build_install_plan(
    *,
    device: str,
    upgrade: bool,
    include_torch: bool,
) -> list[list[str]]:
    base_command = _install_base_command()
    plan: list[list[str]] = []
    if include_torch:
        torch_cmd = list(base_command)
        if upgrade:
            torch_cmd.append("--upgrade")
        torch_cmd.extend(["--index-url", TORCH_INDEX_URL[device], "torch"])
        plan.append(torch_cmd)

    package_cmd = list(base_command)
    if upgrade:
        package_cmd.append("--upgrade")
    package_cmd.extend(
        [
            "transformers>=4.44.0",
            "huggingface-hub>=0.24.0",
            "accelerate>=0.33.0",
            "safetensors>=0.4.0",
            "sentencepiece>=0.2.0",
        ]
    )
    plan.append(package_cmd)
    return plan


def run_install_plan(plan: list[list[str]], *, dry_run: bool) -> None:
    for command in plan:
        print("+", " ".join(command))
        if dry_run:
            continue
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "pip install failed\n"
                f"command: {' '.join(command)}\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}"
            )
        if completed.stdout.strip():
            print(completed.stdout.strip())


def predownload_model(
    *,
    model: str,
    cache_dir: Path | None,
    hf_token: str | None,
    dry_run: bool,
) -> str:
    if dry_run:
        hint = "default HF cache" if cache_dir is None else cache_dir.as_posix()
        print(f"[dry-run] would download {model} into {hint}")
        return ""
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "unable to import huggingface_hub after install; rerun without --download-model or check install logs"
        ) from exc

    kwargs: dict[str, object] = {"repo_id": model}
    if cache_dir is not None:
        kwargs["cache_dir"] = cache_dir.as_posix()
    if hf_token:
        kwargs["token"] = hf_token
    local_path = snapshot_download(**kwargs)
    return str(local_path)


def _upsert_env_lines(lines: list[str], values: dict[str, str]) -> list[str]:
    # AI-ANCHOR: qwen-setup-env-upsert: mutate .env key-values in place while preserving unrelated lines and comments.
    value_by_key = dict(values)
    output = list(lines)
    consumed: set[str] = set()
    for index, raw_line in enumerate(output):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or "=" not in raw_line:
            continue
        key = raw_line.split("=", maxsplit=1)[0].strip()
        if key not in value_by_key:
            continue
        output[index] = f"{key}={value_by_key[key]}"
        consumed.add(key)

    for key in value_by_key:
        if key in consumed:
            continue
        output.append(f"{key}={value_by_key[key]}")
    return output


def write_env_file(*, env_path: Path, values: dict[str, str], dry_run: bool) -> None:
    existing_lines = []
    if env_path.exists():
        existing_lines = env_path.read_text(encoding="utf-8").splitlines()
    rendered_lines = _upsert_env_lines(existing_lines, values)
    rendered = "\n".join(rendered_lines).rstrip() + "\n"
    if dry_run:
        print(f"[dry-run] would write env values to {env_path}")
        return
    env_path.write_text(rendered, encoding="utf-8", newline="\n")


def _arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Install local Qwen HF runtime dependencies for Spec2Vision."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="HuggingFace model id (default: Qwen/Qwen2.5-Coder-7B-Instruct).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda", "rocm"),
        help="Torch wheel target device. auto uses local hardware detection.",
    )
    parser.add_argument(
        "--skip-torch",
        action="store_true",
        help="Do not install torch (use this if torch is already installed).",
    )
    parser.add_argument(
        "--upgrade",
        action="store_true",
        help="Pass --upgrade to pip install commands.",
    )
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Pre-download model weights into cache after installing dependencies.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional HuggingFace cache dir for --download-model.",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Optional HuggingFace token for gated/private models.",
    )
    parser.add_argument(
        "--write-env",
        default=None,
        help="Optional .env path to upsert Qwen local runtime variables.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print actions without running pip/download/file writes.",
    )
    return parser


def main() -> int:
    args = _arg_parser().parse_args()
    resolved_device = resolve_device(str(args.device))
    install_plan = build_install_plan(
        device=resolved_device,
        upgrade=bool(args.upgrade),
        include_torch=not bool(args.skip_torch),
    )

    print(
        f"Spec2Vision Qwen local setup: model={args.model} device={resolved_device} dry_run={bool(args.dry_run)}"
    )
    run_install_plan(install_plan, dry_run=bool(args.dry_run))

    if bool(args.download_model):
        token = (
            str(args.hf_token).strip()
            if args.hf_token is not None and str(args.hf_token).strip()
            else os.getenv("HF_TOKEN", "").strip() or None
        )
        cache_dir = None if args.cache_dir is None else Path(str(args.cache_dir))
        local_path = predownload_model(
            model=str(args.model),
            cache_dir=cache_dir,
            hf_token=token,
            dry_run=bool(args.dry_run),
        )
        if local_path:
            print(f"model downloaded to: {local_path}")

    if args.write_env is not None:
        env_path = Path(str(args.write_env))
        env_values = dict(DEFAULT_ENV_VALUES)
        env_values["LLM_MODEL"] = str(args.model)
        write_env_file(
            env_path=env_path,
            values=env_values,
            dry_run=bool(args.dry_run),
        )

    print("qwen local setup complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
