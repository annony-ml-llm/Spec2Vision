from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


_WILSON_Z_95 = 1.959963984540054


def coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    return None


def wilson_interval(
    *,
    success_count: int,
    total_count: int,
    confidence_level: float = 0.95,
) -> tuple[float | None, float | None]:
    if total_count <= 0:
        return None, None
    z = _WILSON_Z_95 if confidence_level == 0.95 else _WILSON_Z_95
    proportion = success_count / float(total_count)
    denominator = 1.0 + ((z * z) / float(total_count))
    center = (proportion + ((z * z) / (2.0 * float(total_count)))) / denominator
    margin = (
        z
        * math.sqrt(
            ((proportion * (1.0 - proportion)) + ((z * z) / (4.0 * float(total_count))))
            / float(total_count)
        )
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def aggregate_boolean_rate(
    rows: Sequence[Mapping[str, Any]],
    key: str,
    *,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    known = [
        coerce_bool(item.get(key))
        for item in rows
        if coerce_bool(item.get(key)) is not None
    ]
    if not known:
        return {
            "known": 0,
            "true": 0,
            "false": 0,
            "rate_pct": 0.0,
            "confidence_level_pct": round(confidence_level * 100.0, 1),
            "ci_method": "wilson",
            "ci_low_pct": None,
            "ci_high_pct": None,
        }
    true_count = sum(1 for value in known if value is True)
    false_count = sum(1 for value in known if value is False)
    ci_low, ci_high = wilson_interval(
        success_count=true_count,
        total_count=len(known),
        confidence_level=confidence_level,
    )
    return {
        "known": len(known),
        "true": true_count,
        "false": false_count,
        "rate_pct": round((100.0 * true_count) / float(len(known)), 2),
        "confidence_level_pct": round(confidence_level * 100.0, 1),
        "ci_method": "wilson",
        "ci_low_pct": None if ci_low is None else round(ci_low * 100.0, 1),
        "ci_high_pct": None if ci_high is None else round(ci_high * 100.0, 1),
    }


def format_rate_with_interval(mapping: Mapping[str, Any]) -> str:
    known = int(mapping.get("known", 0) or 0)
    true_count = int(mapping.get("true", 0) or 0)
    if known <= 0:
        return "n/a"
    rate_pct = float(mapping.get("rate_pct", 0.0) or 0.0)
    ci_low = mapping.get("ci_low_pct")
    ci_high = mapping.get("ci_high_pct")
    confidence = float(mapping.get("confidence_level_pct", 95.0) or 95.0)
    if ci_low is None or ci_high is None:
        return f"{true_count}/{known} ({rate_pct:.1f}%)"
    return (
        f"{true_count}/{known} ({rate_pct:.1f}%, "
        f"{confidence:.0f}% CI [{float(ci_low):.1f}, {float(ci_high):.1f}])"
    )
