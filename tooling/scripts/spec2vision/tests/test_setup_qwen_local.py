from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "setup_qwen_local.py"
    spec = importlib.util.spec_from_file_location(
        "setup_qwen_local_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resolve_device_auto_prefers_nvidia(monkeypatch) -> None:
    module = _load_module()

    def _fake_which(name: str):
        if name == "nvidia-smi":
            return "C:/Windows/System32/nvidia-smi.exe"
        return None

    monkeypatch.setattr(module.shutil, "which", _fake_which)
    assert module.resolve_device("auto") == "cuda"


def test_resolve_device_auto_defaults_cpu(monkeypatch) -> None:
    module = _load_module()
    monkeypatch.setattr(module.shutil, "which", lambda _: None)
    assert module.resolve_device("auto") == "cpu"


def test_install_base_command_prefers_uv(monkeypatch) -> None:
    module = _load_module()
    monkeypatch.setattr(
        module.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None
    )
    command = module._install_base_command()
    assert command[0] == "/usr/bin/uv"
    assert command[1:4] == ["pip", "install", "--python"]
    assert command[4] == module.sys.executable


def test_install_base_command_falls_back_to_python_pip(monkeypatch) -> None:
    module = _load_module()
    monkeypatch.setattr(module.shutil, "which", lambda _: None)
    monkeypatch.setattr(module, "_ensure_python_pip", lambda: True)
    command = module._install_base_command()
    assert command[:4] == [module.sys.executable, "-m", "pip", "install"]


def test_build_install_plan_cpu_contains_expected_commands(monkeypatch) -> None:
    module = _load_module()
    monkeypatch.setattr(
        module.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None
    )
    plan = module.build_install_plan(device="cpu", upgrade=False, include_torch=True)
    assert len(plan) == 2
    assert "--index-url" in plan[0]
    assert "https://download.pytorch.org/whl/cpu" in plan[0]
    assert "torch" in plan[0]
    assert any("transformers" in token for token in plan[1])


def test_upsert_env_lines_updates_and_appends() -> None:
    module = _load_module()
    source_lines = [
        "OPENAI_API_KEY=",
        "LLM_PROVIDER=",
        "# comment",
        "TEMPERATURE=0.8",
    ]
    values = {
        "LLM_PROVIDER": "qwen",
        "LLM_MODEL": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "TEMPERATURE": "0.2",
    }
    rendered = module._upsert_env_lines(source_lines, values)
    assert "LLM_PROVIDER=qwen" in rendered
    assert "LLM_MODEL=Qwen/Qwen2.5-Coder-7B-Instruct" in rendered
    assert "TEMPERATURE=0.2" in rendered
    assert "# comment" in rendered


def test_write_env_file_writes_lf_newlines(tmp_path: Path) -> None:
    module = _load_module()
    env_path = tmp_path / ".env"
    module.write_env_file(
        env_path=env_path,
        values={
            "LLM_PROVIDER": "qwen",
            "LLM_MODEL": "Qwen/Qwen2.5-Coder-7B-Instruct",
        },
        dry_run=False,
    )
    text = env_path.read_text(encoding="utf-8")
    assert "LLM_PROVIDER=qwen\n" in text
    assert "LLM_MODEL=Qwen/Qwen2.5-Coder-7B-Instruct\n" in text
