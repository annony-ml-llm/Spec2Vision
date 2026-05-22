from __future__ import annotations

import re
from collections.abc import Mapping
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
    "domain",
    "objective",
    "vertical",
    "constraints",
    "constraint",
    "modality",
    "modalities",
}

_DOMAIN_STOPWORDS = {
    "and",
    "for",
    "with",
    "from",
    "under",
    "into",
    "using",
    "across",
    "real",
    "time",
    "operation",
    "operations",
    "deterministic",
    "execution",
    "inference",
    "offline",
    "online",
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
    # AI-ANCHOR: phase2-semantic-anchors: keep the task-intent proxy deterministic
    # and dependency-light by extracting ordered lexical anchors from normalized CV-Spec text.
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", text.lower())
    return _dedupe_ordered(tokens)


def _filtered_terms(values: list[str], *, blocked: set[str]) -> list[str]:
    return [value for value in values if value not in blocked]


def semantic_anchor_context_from_spec(
    normalized_spec: Mapping[str, Any],
) -> dict[str, Any]:
    task = _as_mapping(normalized_spec.get("task"))
    domain = _as_mapping(normalized_spec.get("domain"))
    data = _as_mapping(normalized_spec.get("data"))
    objective_text = " ".join(
        [
            str(task.get("title", "")).strip(),
            str(task.get("objective", "")).strip(),
            str(task.get("type", "")).strip(),
        ]
    ).strip()
    domain_text = " ".join(
        [
            str(domain.get("vertical", "")).strip(),
            " ".join(str(item).strip() for item in _as_list(domain.get("constraints"))),
            " ".join(str(item).strip() for item in _as_list(data.get("modalities"))),
        ]
    ).strip()
    objective_terms = _keywords(objective_text)
    focused_terms = _filtered_terms(objective_terms, blocked=_GENERIC_TERMS)
    semantic_terms = focused_terms if focused_terms else objective_terms
    domain_terms = _filtered_terms(
        _keywords(domain_text),
        blocked=_GENERIC_TERMS | _DOMAIN_STOPWORDS,
    )
    return {
        "task_id": str(task.get("id", "unknown")).strip() or "unknown",
        "semantic_terms": semantic_terms[:12],
        "domain_terms": domain_terms[:6],
    }


def evaluate_semantic_alignment_from_spec(
    *,
    normalized_spec: Mapping[str, Any],
    generated_text: str,
) -> dict[str, Any]:
    semantic_context = semantic_anchor_context_from_spec(normalized_spec)
    task_id = str(semantic_context.get("task_id", "unknown")).strip() or "unknown"
    expected_terms = [
        str(item).strip().lower()
        for item in _as_list(semantic_context.get("semantic_terms"))
        if str(item).strip()
    ]
    domain_terms = [
        str(item).strip().lower()
        for item in _as_list(semantic_context.get("domain_terms"))
        if str(item).strip()
    ]
    if not generated_text.strip() or not expected_terms:
        return {
            "task_id": task_id,
            "anchor_source": "normalized_cv_spec",
            "status": "unavailable",
            "aligned": None,
            "reason": "insufficient normalized-spec anchors or empty generated text",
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
    min_required_matches = 1 if len(expected_terms) <= 2 else 2
    overlap_ok = len(matched_terms) >= min_required_matches
    objective_overlap_ratio = (
        len(matched_terms) / float(len(expected_terms)) if expected_terms else 0.0
    )
    domain_relaxed_due_to_objective_overlap = bool(
        domain_terms and objective_overlap_ratio >= 0.5
    )
    domain_ok = (
        not domain_terms
        or bool(matched_domain_terms)
        or domain_relaxed_due_to_objective_overlap
    )
    aligned = bool(overlap_ok and domain_ok)
    return {
        "task_id": task_id,
        "anchor_source": "normalized_cv_spec",
        "status": "aligned" if aligned else "misaligned",
        "aligned": aligned,
        "reason": (
            "matched normalized-spec objective/domain anchors"
            if aligned
            else "missing normalized-spec objective/domain anchors in generated output"
        ),
        "expected_terms": expected_terms,
        "domain_terms": domain_terms,
        "matched_terms": matched_terms,
        "matched_domain_terms": matched_domain_terms,
        "matched_count": len(matched_terms),
        "expected_count": len(expected_terms),
        "min_required_matches": min_required_matches,
        "objective_overlap_ratio": round(objective_overlap_ratio, 3),
        "domain_requirement_relaxed": domain_relaxed_due_to_objective_overlap,
        "score": round(len(matched_terms) / float(len(expected_terms)), 3),
    }
