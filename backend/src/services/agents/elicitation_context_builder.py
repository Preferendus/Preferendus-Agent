"""Internal preference elicitation context-builder tool."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from src.domain.optimization_problem import PreferenceState
from src.domain.preference_update_response import (
    PreferencesUpdateCurvesResponse,
    PreferenceUpdateResponse,
)
from src.domain.project_context import ProjectContext
from src.services.agents.configured import ConfiguredNodeAgent
from src.services.configuration import ConfiguredToolNodeDefinition
from src.services.llm import _load_registry_prompt
from src.services.workflow import NodeOutput, WorkflowContext, WorkflowState

logger: logging.Logger = logging.getLogger(__name__)


class ElicitationContextBuilderTool(ConfiguredNodeAgent[ConfiguredToolNodeDefinition]):
    """Prepare structured preference context from the interview and model state."""

    definition: ConfiguredToolNodeDefinition

    async def run(self, state: WorkflowState) -> AsyncIterator[NodeOutput]:
        """Build structured preference context from history and current state."""
        messages: list[dict[str, str] | dict[str, Any]] = [
            {"role": "system", "content": self.load_prompt()},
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
            },
            *state.history.messages("trimmed"),
        ]

        update_state_messages: list[dict[str, str] | dict[str, Any]] = [
            {
                "role": "system",
                "content": _load_registry_prompt("ODSYS_general_agent"),
            },
            {
                "role": "system",
                "content": _load_registry_prompt("extract_preference_state"),
            },
            *messages[1:],  # Get all prompts from messages var, from the current workflow state + history
        ]

        update_curves_messages: list[dict[str, str] | dict[str, Any]] = [
            {
                "role": "system",
                "content": _load_registry_prompt("ODSYS_general_agent"),
            },
            {
                "role": "system",
                "content": _load_registry_prompt("extract_preference_curves"),
            },
            *messages[1:],  # Get all prompts from messages var, from the current workflow state + history
        ]
        project_context, preference_update, curves_update = await asyncio.gather(
            self.block(messages, text_format=ProjectContext),
            self.block(update_state_messages, text_format=PreferenceUpdateResponse),
            self.block(update_curves_messages, text_format=PreferencesUpdateCurvesResponse),
        )
        if not isinstance(project_context, ProjectContext):
            raise TypeError("Expected a ProjectContext response.")
        if not isinstance(preference_update, PreferenceUpdateResponse):
            raise TypeError("Expected a PreferenceUpdateResponse response.")
        if not isinstance(curves_update, PreferencesUpdateCurvesResponse):
            raise TypeError("Expected a PreferencesUpdateCurvesResponse response.")

        context_updates = WorkflowContext(
            prepared_context=project_context.model_dump(mode="json"),
            prepared_context_message_count=state.history.total_message_count,
        )
        try:
            updates: dict[str, Any] = {
                key: value
                for key, value in dict(preference_update.to_preference_update(curves_update)).items()
                if value is not None
            }
        except Exception:
            logger.exception(
                "Failed to convert preference update; changes were not saved."
            )
            yield NodeOutput(
                event={
                    "type": "error",
                    "message": "Preference update conversion failed; changes were not saved.",
                },
                warnings=[*preference_update.warnings, *curves_update.warnings],
            )
            return
        current_state: PreferenceState | None = state.context.preference_state
        if updates:
            state_data: dict[str, Any] = dict(current_state) if current_state is not None else {}
            preference_state: PreferenceState = PreferenceState.model_validate({**state_data, **updates})
            context_updates.preference_state = preference_state
            context_updates.graph_state_message = {
                "role": "system",
                "content": (
                    "Current preference state (authoritative backend snapshot). "
                    "Use this as the latest values for all suggestions.\n"
                    + preference_state.model_dump_json()
                ),
            }

        # TODO: Key debug point in development, when config available put it under debug flag.
        # print(vars(context_updates).keys())
        # print(context_updates.prepared_context is not None)
        # print(len(str(context_updates.prepared_context)))
        # print("#####################################################################################")
        # print(project_context.model_dump_json())
        # print("#####################################################################################")
        # print(context_updates.preference_state)
        # print("#####################################################################################")
        # print(context_updates.graph_state_message)

        yield NodeOutput(
            context_updates=context_updates,
            warnings=[*preference_update.warnings, *curves_update.warnings],
        )
