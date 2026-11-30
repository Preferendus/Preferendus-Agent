"""Agent that turns interview context into frontend-approved PFM actions."""

import json
from collections.abc import AsyncIterator

from src.services.agents.configured import ConfiguredNodeAgent
from src.services.configuration import ConfiguredAgentNodeDefinition
from src.services.llm import _load_registry_prompt
from src.services.workflow import NodeOutput, WorkflowState

REFLECTIVE_GRAPH_BUILDER_NODE = "reflective_graph_builder"


class ReflectiveGraphBuilderAgent(ConfiguredNodeAgent[ConfiguredAgentNodeDefinition]):
    """Build structured PFM actions from the completed interview context."""

    definition: ConfiguredAgentNodeDefinition

    async def run(self, state: WorkflowState) -> AsyncIterator[NodeOutput]:
        """Stream a PFM action proposal using the action-builder prompt."""
        messages = [
            {
                "role": "system",
                "content": _load_registry_prompt(self.definition.prompt),
            },
            {
                "role": "system",
                "content": (
                    "Prepared context:\n"
                    + json.dumps(state.context.prepared_context, separators=(",", ":"))
                ),
            },
            {
                "role": "system",
                "content": (
                    "available objectives:\n"
                    + json.dumps([
                        curve.model_dump(mode="json")
                        for curve in state.context.preference_state.objectives
                    ]) if state.context.preference_state else " There are not states currently."
                ),
            },
            *state.history.messages("trimmed"),
        ]
        graph_state_message = state.context.graph_state_message
        if graph_state_message is not None:
            messages.append(graph_state_message)
        async for output in self.run_with_native_tools(
            messages,
            state,
        ):
            yield output
