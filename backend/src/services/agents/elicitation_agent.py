"""Stakeholder elicitation with current application state on each model request."""

import json
from collections.abc import AsyncIterator

from src.services.agents.configured import ConfiguredNodeAgent
from src.services.configuration import ConfiguredAgentNodeDefinition
from src.services.llm import _load_registry_prompt
from src.services.workflow import Message, NodeOutput, WorkflowState

_GENERAL_AGENT_PROMPT = "ODSYS_general_agent"
_PREFERENCE_DICTIONARY_PROMPT = "preference_dictionary"


class ElicitationAgent(ConfiguredNodeAgent[ConfiguredAgentNodeDefinition]):
    """Interview stakeholders to discover and record decision preferences."""

    definition: ConfiguredAgentNodeDefinition

    def load_prompt(self) -> str:
        """Load the shared general optimization prompt followed by the preference interview prompt."""
        return (
            f"{_load_registry_prompt(_GENERAL_AGENT_PROMPT)}\n\n---\n\n"
            f"{_load_registry_prompt(_PREFERENCE_DICTIONARY_PROMPT)}\n\n---\n\n"
            f"{super().load_prompt()}"
        )

    def request_context_messages(self, state: WorkflowState) -> list[Message]:
        """Serialize the latest workflow snapshot, including after tool updates."""
        return [
            {
                "role": "system",
                "content": "Current workflow state:\n"
                + json.dumps(
                    {
                        "prepared_context": state.context.prepared_context,
                        "preference_state": (
                            state.context.preference_state.model_dump(mode="json")
                            if state.context.preference_state is not None
                            else None
                        ),
                        "arguments": state.runner_context.arguments,
                    },
                    separators=(",", ":"),
                ),
            }
        ]

    async def run(self, state: WorkflowState) -> AsyncIterator[NodeOutput]:
        """Run the preference interview with current model and prepared context."""
        messages = [
            {"role": "system", "content": self.load_prompt()},
            *state.history.messages("trimmed"),
        ]
        if state.context.graph_state_message is not None:
            messages.append(state.context.graph_state_message)

        async for output in self.run_with_native_tools(messages, state):
            yield output
