"""Agent that can be called for expert IMAP grading."""

import json
from collections.abc import AsyncIterator
from typing import Any

from src.configuration import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_ENDPOINT,
    COPILOT_ENABLED,
)
from src.services.agents.configured import ConfiguredNodeAgent
from src.services.configuration import ConfiguredToolNodeDefinition
from src.services.llm import _load_registry_prompt, stream_chat, stream_chat_stub
from src.services.workflow import NodeOutput, WorkflowState

IMAP_EXPERT_NODE = "imap_expert"


class IMAPExpertAgentBuilder(ConfiguredNodeAgent[ConfiguredToolNodeDefinition]):
    """Provide expert IMAP grading based on the completed interview context."""

    definition: ConfiguredToolNodeDefinition

    async def run(self, state: WorkflowState) -> AsyncIterator[NodeOutput]:
        """Assess IMAP readiness and hand the feedback back to the interviewer.

        The assessment is never streamed to the stakeholder directly; it is
        recorded as a system message so the interviewer's next turn can read
        it and decide what, if anything, to relay to the stakeholder.
        """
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
            *state.history.messages("all"),
        ]
        graph_state_message = state.context.graph_state_message
        if graph_state_message is not None:
            messages.append(graph_state_message)
        if COPILOT_ENABLED:
            generator = stream_chat(
                messages,
                endpoint=AZURE_OPENAI_ENDPOINT,
                api_key=AZURE_OPENAI_API_KEY,
                deployment=AZURE_OPENAI_DEPLOYMENT,
                api_version=AZURE_OPENAI_API_VERSION,
            )
        else:
            generator = stream_chat_stub(messages)

        collected_text: list[str] = []
        response_message: str | None = None
        async for chunk in generator:
            if chunk.get("type") == "error":
                yield NodeOutput(event=chunk)
                return
            if chunk.get("type") == "token":
                collected_text.append(chunk.get("text", ""))
            elif chunk.get("type") == "llm_response":
                response: Any = chunk.get("response")
                if isinstance(response, dict) and isinstance(response.get("message"), str):
                    response_message = response["message"]

        feedback = response_message if response_message is not None else "".join(collected_text)
        state.history.add_system(
            "IMAP expert feedback for the interviewer (not the stakeholder's words; "
            f"relay only what is useful to the stakeholder): {feedback}"
        )
        yield NodeOutput()

