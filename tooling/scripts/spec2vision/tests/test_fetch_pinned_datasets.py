from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "fetch_pinned_datasets.py"
    spec = importlib.util.spec_from_file_location(
        "fetch_pinned_datasets_module",
        module_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_prepare_datasets_is_idempotent_and_deterministic(tmp_path: Path) -> None:
    module = _load_module()
    manifest_path = tmp_path / "paper_manifest.yaml"
    manifest_path.write_text(
        "version: pinned-datasets/v0.1\n"
        "dataset_root: ignored-by-test\n"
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
        encoding="utf-8",
        newline="\n",
    )
    dataset_root = tmp_path / "datasets"

    first = module.prepare_datasets(
        manifest_path=manifest_path,
        dataset_root=dataset_root,
    )
    lock_path = dataset_root / "pinned_manifest_lock.json"
    assert lock_path.exists()
    lock_hash_one = _sha(lock_path)
    train_image = dataset_root / "demo-dataset/v1/train/images/sample_0001.jpg"
    val_image = dataset_root / "demo-dataset/v1/val/images/sample_0001.jpg"
    assert train_image.exists()
    assert val_image.exists()

    second = module.prepare_datasets(
        manifest_path=manifest_path,
        dataset_root=dataset_root,
    )
    lock_hash_two = _sha(lock_path)

    assert first == second
    assert lock_hash_one == lock_hash_two
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    assert payload["dataset_root"] == dataset_root.as_posix()
    assert payload["datasets"][0]["dataset_id"] == "demo-dataset"
