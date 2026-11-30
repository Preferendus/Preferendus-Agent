"""Shared scaffolding and routing helpers for concrete agents."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any, Literal

from src.services.workflow import NodeOutput, WorkflowState

AGENT_ROUTE_ACTION = "agent_route"


class Agent(ABC):
    """Contract implemented by every workflow agent."""

    @property
    def kind(self) -> Literal["agent", "tool"]:
        """Return whether this node is user-facing agent logic or a tool."""
        return "agent"

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the route name used to invoke this agent."""

    @abstractmethod
    def description(self) -> str:
        """Describe this agent's capability for the interviewer prompt."""

    @abstractmethod
    def status_label(self) -> str:
        """Return a short user-facing label shown while this agent is running."""

    @abstractmethod
    def run(self, state: WorkflowState) -> AsyncIterator[NodeOutput]:
        """Run the agent and yield public events or workflow transitions."""


def extract_agent_route(
    chunk: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """Extract a private target node and arguments from an LLM event."""
    action: Any = None
    if chunk.get("type") == "copilot_action":
        action = chunk.get("action")
    elif chunk.get("type") == "llm_response":
        response = chunk.get("response")
        if isinstance(response, dict):
            action = response.get("action")

    if not isinstance(action, dict) or action.get("type") != AGENT_ROUTE_ACTION:
        return None

    node = action.get("node")
    arguments = action.get("arguments", {})
    return (
        node if isinstance(node, str) else "",
        arguments if isinstance(arguments, dict) else {},
    )


def unknown_route_event(node: str) -> dict[str, str]:
    """Build a public error event for an unavailable agent route."""
    if not node:
        return {
            "type": "error",
            "message": "agent_route requires a non-empty node name.",
        }
    return {"type": "error", "message": f"Unknown agent route: {node}"}
