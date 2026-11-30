"""Load and parse the YAML workflow and agent configuration."""

from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from .models import (
    ConfiguredAgentNodeDefinition,
    ConfiguredFamilyDefinition,
    ConfiguredToolNodeDefinition,
)

CONFIG_PATH = Path(__file__).parents[1] / "agents" / "config.yaml"


def load_config() -> dict[str, Any]:
    """Load the YAML workflow configuration."""
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Agent config must be a YAML mapping.")
    return raw


def parse_node_definitions(raw: dict[str, Any]) -> dict[str, ConfiguredAgentNodeDefinition | ConfiguredToolNodeDefinition]:
    """Parse configured agent and tool nodes."""
    nodes_raw = raw.get("nodes")
    if not isinstance(nodes_raw, dict):
        raise ValueError("Agent config must contain a 'nodes' mapping.")
    definitions: dict[str, ConfiguredAgentNodeDefinition | ConfiguredToolNodeDefinition] = {}
    for name, node_raw in nodes_raw.items():
        if not isinstance(name, str) or not isinstance(node_raw, dict):
            raise ValueError("Each configured node must be a mapping.")
        kind = node_raw.get("kind")
        if kind not in {"agent", "tool"}:
            raise ValueError(f"Unsupported node kind for {name!r}: {kind!r}")
        args = {
            "name": name,
            "family": str(node_raw["family"]),
            "prompt": str(node_raw["prompt"]),
            "description": str(node_raw["description"]),
            "status_label": str(node_raw.get("status_label", name)),
            "model": str(node_raw["model"])
        }
        definitions[name] = (
            ConfiguredAgentNodeDefinition(
                **args,
                tools=tuple(str(tool) for tool in node_raw.get("tools", ())),
                widget_tools=tuple(
                    str(tool) for tool in node_raw.get("widget_tools", ())
                ),
            )
            if kind == "agent"
            else ConfiguredToolNodeDefinition(
                **args,
                tools=tuple(str(tool) for tool in node_raw.get("tools", ())),
            )
        )
    return definitions


def parse_family_definitions(raw: dict[str, Any]) -> dict[str, ConfiguredFamilyDefinition]:
    """Parse family primary nodes and allowed family transitions."""
    families_raw = raw.get("family", {})
    if not isinstance(families_raw, dict):
        raise ValueError("Agent config 'family' must be a mapping.")
    definitions: dict[str, ConfiguredFamilyDefinition] = {}
    for family, entries in families_raw.items():
        if not isinstance(family, str) or not isinstance(entries, list):
            raise ValueError("Each family must map to a list of settings.")
        values: dict[str, Any] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Family {family!r} entries must be mappings.")
            values.update(entry)
        primary_node = values.get("primary_node")
        transitions = values.get("transitions", [])
        if entries and (not isinstance(primary_node, str) or not primary_node):
            raise ValueError(f"Family {family!r} requires a primary_node.")
        if not isinstance(transitions, list) or not all(isinstance(target, str) for target in transitions):
            raise ValueError(f"Family {family!r} transitions must contain strings.")
        definitions[family] = ConfiguredFamilyDefinition(
            name=family, primary_node=primary_node, transitions=tuple(transitions)
        )
    return definitions


RAW_CONFIG: dict[str, Any] = load_config()
NODE_DEFINITIONS: dict[str, ConfiguredAgentNodeDefinition | ConfiguredToolNodeDefinition] = parse_node_definitions(RAW_CONFIG)
FAMILY_DEFINITIONS: dict[str, ConfiguredFamilyDefinition] = parse_family_definitions(RAW_CONFIG)


def switchable_families(family: str) -> tuple[str, ...]:
    """Return families that the given family may transition to."""
    definition: ConfiguredFamilyDefinition | None = FAMILY_DEFINITIONS.get(family)
    return definition.transitions if definition else ()


def primary_node_for_family(family: str) -> str | None:
    """Return the primary node configured for a family."""
    definition: ConfiguredFamilyDefinition | None = FAMILY_DEFINITIONS.get(family)
    return definition.primary_node if definition else None
