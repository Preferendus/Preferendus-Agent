"""User-facing ODESYS feasibility agent."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from src.services.agents.configured import ConfiguredNodeAgent
from src.services.configuration import ConfiguredAgentNodeDefinition
from src.services.llm import _load_registry_prompt
from src.services.workflow import NodeOutput, WorkflowState

_GENERAL_AGENT_PROMPT = "ODSYS_general_agent"
_PREFERENCE_DICTIONARY_PROMPT = "preference_dictionary"


class FeasibilityAgent(ConfiguredNodeAgent[ConfiguredAgentNodeDefinition]):
    """User-facing ODESYS feasibility agent."""

    definition: ConfiguredAgentNodeDefinition

    def load_prompt(self) -> str:
        """Load the shared ODESYS default prompt followed by the feasibility prompt."""
        return (
            f"{_load_registry_prompt(_GENERAL_AGENT_PROMPT)}\n\n---\n\n"
            f"{_load_registry_prompt(_PREFERENCE_DICTIONARY_PROMPT)}\n\n---\n\n"
            f"{super().load_prompt()}"
        )

    async def run(self, state: WorkflowState) -> AsyncIterator[NodeOutput]:
        """Run feasibility interviewing and route only when needed."""
        messages = [
            {"role": "system", "content": self.load_prompt()},
            *state.history.messages("trimmed"),
        ]
        if state.context.prepared_context is not None:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Prepared context:\n"
                        + json.dumps(state.context.prepared_context, separators=(",", ":"))
                    ),
                }
            )

        async for output in self.run_with_native_tools(messages, state):
            yield output
