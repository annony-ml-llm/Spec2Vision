from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any


_GENERIC_TERMS = {
    "computer",
    "vision",
    "pipeline",
    "task",
    "tasks",
    "dataset",
    "data",
    "model",
    "models",
    "system",
    "systems",
    "image",
    "images",
    "video",
    "videos",
    "detection",
    "detect",
    "classification",
    "classify",
    "segmentation",
    "segment",
    "tracking",
    "track",
}


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    return []


def _dedupe_ordered(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in values:
        key = item.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        ordered.append(key)
    return ordered


def _keywords(text: str) -> list[str]:
    # AI-ANCHOR: phase2-paper-task-grounding: deterministic keyword extraction for lightweight semantic-alignment scoring without phase-3 verification engines.
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", text.lower())
    return _dedupe_ordered(tokens)


def _safe_load_yaml(path: Path) -> Mapping[str, Any]:
    if not path.exists():
        return {}
    try:
        import yaml  # type: ignore

        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return {}
    if isinstance(payload, Mapping):
        return payload
    return {}


def load_task_context(*, task_id: str, repo_root: Path) -> dict[str, Any]:
    catalog_path = repo_root / "specs" / "tasks" / "paper" / "catalog.yaml"
    profile: dict[str, Any] = {
        "task_id": task_id,
        "slug": "",
        "domain": "",
        "title": "",
        "objective": "",
        "modalities": [],
        "spec_path": "",
        "catalog_task_type": "",
        "catalog_cv_spec_task_type": "",
        "dataset_reference": "",
        "available": False,
        "semantic_terms": [],
        "domain_terms": [],
    }

    catalog_payload = _safe_load_yaml(catalog_path)
    tasks = _as_list(_as_mapping(catalog_payload).get("tasks"))
    selected: Mapping[str, Any] = {}
    for item in tasks:
        mapping = _as_mapping(item)
        if not mapping:
            continue
        item_id = str(mapping.get("id", "")).strip()
        slug = str(mapping.get("slug", "")).strip()
        if item_id == task_id or slug == task_id:
            selected = mapping
            break
    if selected:
        profile["slug"] = str(selected.get("slug", "")).strip()
        profile["domain"] = str(selected.get("domain", "")).strip()
        profile["catalog_task_type"] = str(selected.get("task_type", "")).strip()
        profile["catalog_cv_spec_task_type"] = str(
            selected.get("cv_spec_task_type", "")
        ).strip()
        profile["dataset_reference"] = str(
            selected.get("dataset_reference", "")
        ).strip()
        raw_spec_path = str(selected.get("spec_path", "")).strip()
        if raw_spec_path:
            spec_path = Path(raw_spec_path)
            if not spec_path.is_absolute():
                spec_path = (repo_root / spec_path).resolve()
            profile["spec_path"] = spec_path.as_posix()
    if not profile["spec_path"] and profile["slug"]:
        fallback = (
            repo_root / "specs" / "tasks" / "paper" / str(profile["slug"]) / "spec.yaml"
        )
        if fallback.exists():
            profile["spec_path"] = fallback.as_posix()

    spec_path_value = str(profile["spec_path"]).strip()
    if spec_path_value:
        spec_payload = _safe_load_yaml(Path(spec_path_value))
        task_block = _as_mapping(spec_payload.get("task"))
        if task_block:
            objective = str(task_block.get("objective", "")).strip()
            title = str(task_block.get("title", "")).strip()
            vertical = str(task_block.get("vertical", "")).strip()
            modalities = [
                str(item).strip()
                for item in _as_list(task_block.get("modalities"))
                if str(item).strip()
            ]
            if objective:
                profile["objective"] = objective
            if title:
                profile["title"] = title
            if vertical and not profile["domain"]:
                profile["domain"] = vertical
            if modalities:
                profile["modalities"] = modalities

    objective_terms = _keywords(str(profile.get("objective", "")))
    focused_terms = [term for term in objective_terms if term not in _GENERIC_TERMS]
    semantic_terms = focused_terms if focused_terms else objective_terms
    domain_terms = _keywords(str(profile.get("domain", "")))
    profile["semantic_terms"] = semantic_terms[:10]
    profile["domain_terms"] = domain_terms[:4]
    profile["available"] = bool(
        str(profile.get("objective", "")).strip() or profile["semantic_terms"]
    )
    return profile


def render_task_context_block(task_context: Mapping[str, Any]) -> str:
    task_id = str(task_context.get("task_id", "unknown")).strip() or "unknown"
    objective = str(task_context.get("objective", "")).strip()
    domain = str(task_context.get("domain", "")).strip()
    modalities = [
        str(item).strip()
        for item in _as_list(task_context.get("modalities"))
        if str(item).strip()
    ]
    lines = [
        "Canonical task grounding (use this exactly as task intent):",
        f"- task_id: {task_id}",
    ]
    if objective:
        lines.append(f"- objective: {objective}")
    if domain:
        lines.append(f"- domain: {domain}")
    if modalities:
        lines.append(f"- modalities: {', '.join(modalities)}")
    return "\n".join(lines)


def evaluate_semantic_alignment(
    *,
    task_context: Mapping[str, Any],
    generated_text: str,
) -> dict[str, Any]:
    expected_terms = [
        str(item).strip().lower()
        for item in _as_list(task_context.get("semantic_terms"))
        if str(item).strip()
    ]
    domain_terms = [
        str(item).strip().lower()
        for item in _as_list(task_context.get("domain_terms"))
        if str(item).strip()
    ]
    if not generated_text.strip() or not expected_terms:
        return {
            "task_id": str(task_context.get("task_id", "unknown")).strip() or "unknown",
            "status": "unavailable",
            "aligned": None,
            "reason": "insufficient ground-truth anchors or empty generated text",
            "expected_terms": expected_terms,
            "domain_terms": domain_terms,
            "matched_terms": [],
            "matched_domain_terms": [],
            "matched_count": 0,
            "expected_count": len(expected_terms),
            "min_required_matches": 0,
            "score": None,
        }
    output_terms = set(_keywords(generated_text))
    matched_terms = [term for term in expected_terms if term in output_terms]
    matched_domain_terms = [term for term in domain_terms if term in output_terms]
    min_required_matches = 1 if len(expected_terms) == 1 else 2
    overlap_ok = len(matched_terms) >= min_required_matches
    domain_ok = not domain_terms or bool(matched_domain_terms)
    aligned = bool(overlap_ok and domain_ok)
    return {
        "task_id": str(task_context.get("task_id", "unknown")).strip() or "unknown",
        "status": "aligned" if aligned else "misaligned",
        "aligned": aligned,
        "reason": (
            "matched objective/domain anchors"
            if aligned
            else "missing objective/domain anchors in generated output"
        ),
        "expected_terms": expected_terms,
        "domain_terms": domain_terms,
        "matched_terms": matched_terms,
        "matched_domain_terms": matched_domain_terms,
        "matched_count": len(matched_terms),
        "expected_count": len(expected_terms),
        "min_required_matches": min_required_matches,
        "score": round(len(matched_terms) / float(len(expected_terms)), 3),
    }
