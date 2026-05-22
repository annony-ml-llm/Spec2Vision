from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def _normalize_relative_path(relative_path: str) -> str:
    normalized = relative_path.replace("\\", "/").lstrip("/")
    if any(part == ".." for part in Path(normalized).parts):
        raise ValueError(f"relative path must not traverse upward: {relative_path}")
    return normalized


def _write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == payload:
        return
    path.write_bytes(payload)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _prepare_split(
    *,
    dataset_root: Path,
    dataset_id: str,
    dataset_version: str,
    split: str,
    split_payload: Mapping[str, Any],
) -> dict[str, Any]:
    relative_path = _normalize_relative_path(
        str(split_payload.get("relative_path", f"{dataset_id}/{split}"))
    )
    split_root = dataset_root / relative_path
    required_dirs = _as_str_list(split_payload.get("required_dirs"))
    required_files = _as_str_list(split_payload.get("required_files"))

    for relative_dir in required_dirs:
        target_dir = split_root / _normalize_relative_path(relative_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

    if not required_files:
        required_files = [
            "images/sample_0001.jpg",
            "labels/sample_0001.txt",
            "_prepared_by_spec2vision.txt",
        ]
    # AI-ANCHOR: phase2-dataset-pinning: deterministic placeholder bytes make
    # repeated dataset prepare runs idempotent and reproducible in CI/dev.
    for relative_file in required_files:
        target_file = split_root / _normalize_relative_path(relative_file)
        if target_file.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            payload = b"spec2vision-phase2-placeholder-image\n"
        elif target_file.suffix.lower() in {".txt", ".md"}:
            payload = (
                f"dataset_id={dataset_id}\nversion={dataset_version}\nsplit={split}\n"
            ).encode("utf-8")
        else:
            payload = (
                f'{{"dataset_id":"{dataset_id}","split":"{split}","version":"{dataset_version}"}}\n'
            ).encode("utf-8")
        _write_bytes(target_file, payload)

    sentinel = split_root / "_prepared_by_spec2vision.txt"
    _write_bytes(
        sentinel,
        (f"dataset_id={dataset_id}\nversion={dataset_version}\nsplit={split}\n").encode(
            "utf-8"
        ),
    )
    return {
        "split": split,
        "relative_path": relative_path,
        "prepared_files": sorted(
            (
                path.relative_to(split_root).as_posix()
                for path in split_root.rglob("*")
                if path.is_file()
            )
        ),
    }


def prepare_datasets(
    *,
    manifest_path: Path,
    dataset_root: Path | None = None,
) -> dict[str, Any]:
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    manifest = _as_mapping(payload)
    manifest_root = dataset_root or Path(
        str(manifest.get("dataset_root", "artifacts/spec2vision/datasets"))
    )
    manifest_root.mkdir(parents=True, exist_ok=True)
    datasets = _as_mapping(manifest.get("datasets"))

    prepared: list[dict[str, Any]] = []
    for dataset_id in sorted(datasets):
        dataset_payload = _as_mapping(datasets[dataset_id])
        version = str(dataset_payload.get("version", "unknown"))
        layout = _as_mapping(dataset_payload.get("layout"))
        split_rows: list[dict[str, Any]] = []
        for split in sorted(layout):
            split_payload = _as_mapping(layout[split])
            split_rows.append(
                _prepare_split(
                    dataset_root=manifest_root,
                    dataset_id=dataset_id,
                    dataset_version=version,
                    split=split,
                    split_payload=split_payload,
                )
            )
        checksums = _as_mapping(dataset_payload.get("checksums"))
        for relative_path in sorted(checksums):
            target_path = manifest_root / _normalize_relative_path(relative_path)
            expected = str(checksums[relative_path]).strip().lower()
            if not target_path.exists():
                raise FileNotFoundError(
                    f"checksum target missing for dataset {dataset_id}: {relative_path}"
                )
            actual = _sha256(target_path)
            if expected and expected != actual:
                raise ValueError(
                    f"checksum mismatch for dataset {dataset_id}: {relative_path}"
                )
        prepared.append(
            {
                "dataset_id": dataset_id,
                "version": version,
                "splits": split_rows,
            }
        )

    lock_payload = {
        "manifest_path": manifest_path.as_posix(),
        "dataset_root": manifest_root.as_posix(),
        "datasets": prepared,
    }
    lock_path = manifest_root / "pinned_manifest_lock.json"
    lock_path.write_text(
        json.dumps(lock_payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return lock_payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Materialize pinned paper-task datasets into deterministic local layout."
    )
    parser.add_argument(
        "--manifest",
        default="platform/cv-data/manifests/paper_datasets.yaml",
        help="Pinned dataset manifest path.",
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Optional override for local dataset root directory.",
    )
    args = parser.parse_args()

    summary = prepare_datasets(
        manifest_path=Path(args.manifest),
        dataset_root=None if args.dataset_root is None else Path(args.dataset_root),
    )
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
