from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field


# AI-ANCHOR: ctx: context layer model
class ContextLayer(BaseModel):
    name: str
    content: str
    priority: int = Field(default=100, ge=1, le=999)
    source: str = "runtime"


def sort_layers(layers: list[ContextLayer]) -> list[ContextLayer]:
    return sorted(layers, key=lambda layer: (layer.priority, layer.name))


def _json_block(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2)


# AI-ANCHOR: ctx: deterministic layer construction
def build_default_layers(
    *,
    spec: Mapping[str, Any],
    run_history: list[dict[str, Any]] | None,
    failure_patterns: list[dict[str, Any]] | None,
    role_instructions: str | None = None,
) -> list[ContextLayer]:
    history_payload = run_history or []
    failure_payload = failure_patterns or []
    role_payload = "" if role_instructions is None else str(role_instructions)
    return sort_layers(
        [
            ContextLayer(
                name="task",
                priority=10,
                source="spec",
                content=_json_block(spec.get("task", {})),
            ),
            ContextLayer(
                name="domain",
                priority=20,
                source="spec",
                content=_json_block(spec.get("domain", {})),
            ),
            ContextLayer(
                name="data",
                priority=30,
                source="spec",
                content=_json_block(spec.get("data", {})),
            ),
            ContextLayer(
                name="history",
                priority=50,
                source="runtime",
                content=_json_block(history_payload),
            ),
            ContextLayer(
                name="known_failure_patterns",
                priority=60,
                source="runtime",
                content=_json_block(failure_payload),
            ),
            ContextLayer(
                name="role_instructions",
                priority=70,
                source="prompt",
                content=role_payload,
            ),
        ]
    )
