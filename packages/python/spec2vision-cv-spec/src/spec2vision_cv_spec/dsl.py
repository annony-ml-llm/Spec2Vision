from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import yaml


class CVSpecParseError(ValueError):
    """Raised when a CV-Spec payload cannot be parsed into an object."""


def _normalize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _normalize(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    return value


def _parse_json_or_yaml(text: str, source_format: str) -> Any:
    if source_format == "json":
        return json.loads(text)
    if source_format == "yaml":
        return yaml.safe_load(text)
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        return json.loads(text)
    return yaml.safe_load(text)


# AI-ANCHOR: cv-spec: deterministic parser entry
def parse_cv_spec(text: str, source_format: str = "auto") -> dict[str, Any]:
    if not text or not text.strip():
        raise CVSpecParseError("spec payload is empty")

    if source_format not in {"auto", "yaml", "json"}:
        raise CVSpecParseError(f"unsupported source_format: {source_format}")

    try:
        parsed = _parse_json_or_yaml(text, source_format)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise CVSpecParseError(f"unable to parse spec payload: {exc}") from exc

    if not isinstance(parsed, Mapping):
        raise CVSpecParseError("spec payload must deserialize into an object")

    return _normalize(dict(parsed))


def normalize_cv_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize(dict(spec))
