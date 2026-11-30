"""Internal feasibility context-builder tool."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from src.services.agents.configured import ConfiguredNodeAgent
from src.services.configuration import ConfiguredToolNodeDefinition
from src.services.workflow import NodeOutput, WorkflowContext, WorkflowState


class FeasibilityContextBuilderTool(
    ConfiguredNodeAgent[ConfiguredToolNodeDefinition]
):
    """Internal tool that prepares structured feasibility context."""

    definition: ConfiguredToolNodeDefinition

    async def run(self, state: WorkflowState) -> AsyncIterator[NodeOutput]:
        """Build feasibility context from selected history and state inputs."""
        messages = [
            {"role": "system", "content": self.load_prompt()},
            {
                "role": "system",
                "content": "Current workflow state:\n"
                + json.dumps(
                    {
                        "prepared_context": state.context.prepared_context,
                        "arguments": state.runner_context.arguments,
                    },
                    separators=(",", ":"),
                ),
            },
            *state.history.messages("trimmed"),
        ]
        collected: list[str] = []
        response_message: str | None = None
        async for chunk in self.stream(messages):
            if chunk.get("type") == "error":
                yield NodeOutput(event=chunk)
                return
            if chunk.get("type") == "token":
                collected.append(chunk.get("text", ""))
            elif chunk.get("type") == "llm_response":
                response = chunk.get("response")
                if isinstance(response, dict) and isinstance(
                    response.get("message"), str
                ):
                    response_message = response["message"]

        raw_context = response_message if response_message is not None else "".join(
            collected
        )
        try:
            parsed_context = json.loads(raw_context)
        except json.JSONDecodeError:
            parsed_context = {"recent_summary": raw_context}

        yield NodeOutput(
            context_updates=WorkflowContext(
                prepared_context=parsed_context,
                prepared_context_message_count=state.history.total_message_count,
            )
        )
