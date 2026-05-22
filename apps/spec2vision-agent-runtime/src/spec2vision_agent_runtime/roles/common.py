"""Compatibility re-exports for shared role helpers."""

from spec2vision_agent_runtime.roles.base import (
    write_json_artifact,
    write_text_artifact,
    write_yaml_artifact,
)

__all__ = ["write_json_artifact", "write_text_artifact", "write_yaml_artifact"]
