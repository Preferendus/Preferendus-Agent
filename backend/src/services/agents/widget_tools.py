"""AI-controlled widget tools exposed to configured agents."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.services.workflow import WorkflowContext


class WidgetTool(ABC):
    """Contract for a tool that controls a frontend widget."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the model-visible function name."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Return the model-visible function description."""

    @property
    @abstractmethod
    def parameters(self) -> dict[str, Any]:
        """Return the model-visible JSON schema."""

    def prepare_arguments(self, arguments: dict[str, Any], workflow_state: "WorkflowContext") -> dict[str, Any]:
        """Prepare tool arguments using the current workflow state.

        Overloaded if the arguments should be adjusted according to the workflow state
        """
        return arguments

    @abstractmethod
    def action(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Convert validated model arguments into a frontend action."""

    def definition(self) -> dict[str, Any]:
        """Build the function-tool definition sent to the model."""
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class CreateGraphWidgetTool(WidgetTool):
    """Create or replace a graph widget in the frontend workspace."""

    name = "create_graph_widget"
    description = (
        "Create or update a graph widget immediately in the user interface. "
        "Use a stable id so the same graph can be updated later."
    )
    parameters = {
        "type": "object",
        "properties": {
            "payload": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "x_axis": {
                        "type": "string",
                        "description": "Name shown along the horizontal axis.",
                    },
                    "x_min": {
                        "type": ["number", "null"],
                        "description": "Optional value at the left of the horizontal axis. Omit to fit the points.",
                    },
                    "x_max": {
                        "type": ["number", "null"],
                        "description": "Optional value at the right of the horizontal axis. Omit to fit the points.",
                    },
                    "y_axis": {
                        "type": "string",
                        "description": "Name shown along the vertical axis.",
                    },
                    "y_min": {
                        "type": ["number", "null"],
                        "description": "Optional value at the bottom of the vertical axis. Omit to fit the points.",
                    },
                    "y_max": {
                        "type": ["number", "null"],
                        "description": "Optional value at the top of the vertical axis. Omit to fit the points.",
                    },
                    "points": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "x": {"type": "number"},
                                "y": {"type": "number"},
                            },
                            "required": ["x", "y"],
                            "additionalProperties": False,
                        },
                    },
                    "interpretation": {"type": "string"},
                },
                "required": ["id", "points", "y_axis", "x_axis"],
                "additionalProperties": False,
            }
        },
        "required": ["payload"],
        "additionalProperties": False,
    }

    def action(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Build the create-graph-widget frontend action."""
        return {"type": self.name, "payload": arguments.get("payload", {})}

class UpdateGraphWithMarkerTool(WidgetTool):
    """Add a marker point to the current graph line."""

    name = "update_graph_marker_on_line_widget"
    description = (
        "Add a marker on the currently plotted line at an x location. "
        "Can be used to plot an initial point or update an point"
    )
    parameters = {
        "type": "object",
        "properties": {
            "payload": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "provide the id value of the objective to plot"},
                    "x_axis": {"type": "string", "description": "Outcome axis label, including units when known."},
                    "marker_on_trace":
                        {
                            "type": "object",
                            "properties": {
                                "x": {"type": "number", "description": "The x value on the line at which to plot a dot."}
                            },
                            "required": ["x"],
                            "additionalProperties": False,
                        }
                },
                "required": ["id"],
                "additionalProperties": False,
            }
        },
        "required": ["payload"],
        "additionalProperties": False,
    }

    def prepare_arguments(
        self, arguments: dict[str, Any], workflow_state: "WorkflowContext"
    ) -> dict[str, Any]:
        """Build raw graph arguments from the objective identified by the payload."""
        payload = arguments.get("payload")
        if not isinstance(payload, dict) or not isinstance(payload.get("id"), str):
            raise ValueError("A graph payload with an objective id is required.")
        preference_state = workflow_state.preference_state
        if preference_state is None:
            raise ValueError("No preference state is available to plot.")
        objective = next(
            (
                objective
                for objective in preference_state.objectives
                if objective.id == payload["id"]
            ),
            None,
        )
        if objective is None:
            raise ValueError(f"Objective {payload['id']!r} was not found.")
        if objective.curve_points is None or len(objective.curve_points) < 2:
            raise ValueError("The objective must contain at least two curve points.")
        marker = payload.get("marker_on_trace")
        marker_x = marker.get("x") if isinstance(marker, dict) else None
        if not isinstance(marker_x, (int, float)) or isinstance(marker_x, bool):
            raise ValueError("marker_on_trace.x must be a number.")
        graph_payload: dict[str, Any] = {
            "id": objective.id,
            "title": payload.get("title", objective.name),
            "x_axis": payload.get("x_axis", objective.name),
            "x_min": objective.minimum,
            "x_max": objective.maximum,
            "y_axis": "Preference",
            "y_min": 0.0,
            "y_max": 100.0,
            "points": [point.model_dump() for point in objective.curve_points],
            "interpretation": payload.get("interpretation", ""),
            "marker_on_trace": {"x": marker_x},
        }
        return {"payload": graph_payload}

    def action(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Build the create-graph-widget frontend action."""
        return CreateGraphWidgetTool().action(arguments)

class CreateGraphFromStateWidgetTool(WidgetTool):
    """Create or replace a graph widget in the frontend workspace."""

    name = "create_graph_from_state_widget"
    description = (
        "Create or update a graph widget immediately in the user interface. "
        "Should be used when displaying an curve that is present in the state."
    )
    parameters = {
        "type": "object",
        "properties": {
            "payload": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "provide the id value of the objective to plot"},
                    "title": {"type": "string"},
                    "x_axis": {"type": "string", "description": "Outcome axis label, including units when known."},
                    "interpretation": {"type": "string"},
                },
                "required": ["id"],
                "additionalProperties": False,
            }
        },
        "required": ["payload"],
        "additionalProperties": False,
    }

    def prepare_arguments(
        self, arguments: dict[str, Any], workflow_state: "WorkflowContext"
    ) -> dict[str, Any]:
        """Build raw graph arguments from the objective identified by the payload."""
        payload = arguments.get("payload")
        if not isinstance(payload, dict) or not isinstance(payload.get("id"), str):
            raise ValueError("A graph payload with an objective id is required.")
        preference_state = workflow_state.preference_state
        if preference_state is None:
            raise ValueError("No preference state is available to plot.")
        objective = next(
            (
                objective
                for objective in preference_state.objectives
                if objective.id == payload["id"]
            ),
            None,
        )
        if objective is None:
            raise ValueError(f"Objective {payload['id']!r} was not found.")
        if objective.curve_points is None or len(objective.curve_points) < 2:
            raise ValueError("The objective must contain at least two curve points.")
        graph_payload = {
                "id": objective.id,
                "title": payload.get("title", objective.name),
                "x_axis": payload.get("x_axis", objective.name),
                "x_min": objective.minimum,
                "x_max": objective.maximum,
                "y_axis": "Preference",
                "y_min": 0.0,
                "y_max": 100.0,
                "points": [point.model_dump() for point in objective.curve_points],
                "interpretation": payload.get("interpretation", ""),
            }

        return {"payload": graph_payload}

    def action(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Build the create-graph-widget frontend action."""
        return CreateGraphWidgetTool().action(arguments)

class FocusWidgetTool(WidgetTool):
    """Focus on one widget in the frontend."""

    name = "focus_widget"
    description = (
        "Focus an already present widget through its stable id"
    )
    parameters = {
        "type": "object",
        "properties": {
            "payload": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                },
                "required": ["id"],
                "additionalProperties": False,
            }
        },
        "required": ["payload"],
        "additionalProperties": False,
    }

    def action(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Build the create-graph-widget frontend action."""
        return {"type": self.name, "payload": arguments.get("payload", {})}


class RemoveGraphWidgetTool(WidgetTool):
    """Remove an AI-created graph widget from the frontend workspace."""

    name = "remove_graph_widget"
    description = "Remove an AI-created graph widget from the user interface by id."
    parameters = {
        "type": "object",
        "properties": {
            "payload": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
                "additionalProperties": False,
            }
        },
        "required": ["payload"],
        "additionalProperties": False,
    }

    def action(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Build the remove-graph-widget frontend action."""
        return {"type": self.name, "payload": arguments.get("payload", {})}


WIDGET_TOOLS: tuple[WidgetTool, ...] = (
    CreateGraphWidgetTool(),
    CreateGraphFromStateWidgetTool(),
    UpdateGraphWithMarkerTool(),
    RemoveGraphWidgetTool(),
    FocusWidgetTool()
)
WIDGET_TOOL_REGISTRY = {tool.name: tool for tool in WIDGET_TOOLS}
