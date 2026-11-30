"""Typed models for configured workflow agents, tools, and families."""

from dataclasses import dataclass, field
from typing import Literal

NodeKind = Literal["agent", "tool"]

@dataclass(frozen=True)
class ConfiguredNodeDefinition:
    """Shared configuration for an LLM-backed agent or tool node."""

    name: str
    node_kind: NodeKind = field(init=False)
    family: str
    prompt: str
    description: str
    status_label: str
    model: str

@dataclass(frozen=True)
class ConfiguredAgentNodeDefinition(ConfiguredNodeDefinition):
    """Configuration for one user-facing LLM agent node."""

    tools: tuple[str, ...] = ()
    widget_tools: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Set the definition kind for an agent node."""
        object.__setattr__(self, "node_kind", "agent")

@dataclass(frozen=True)
class ConfiguredToolNodeDefinition(ConfiguredNodeDefinition):
    """Configuration for one internal LLM tool node."""

    tools: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Set the definition kind for a tool node."""
        object.__setattr__(self, "node_kind", "tool")

@dataclass(frozen=True)
class ConfiguredFamilyDefinition:
    """Configuration for a workflow family and its allowed transitions."""

    name: str
    primary_node: str | None
    transitions: tuple[str, ...] = ()
