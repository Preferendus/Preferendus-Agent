"""Internal specialist for preliminary objective and performance formulas."""

import json
from collections.abc import AsyncIterator

from src.services.agents.configured import ConfiguredNodeAgent
from src.services.configuration import ConfiguredToolNodeDefinition
from src.services.workflow import NodeOutput, WorkflowState
from src.utils.latex_to_funciton import ParsedFormula


class Level1ObjectiveFunctionsTool(
    ConfiguredNodeAgent[ConfiguredToolNodeDefinition]
):
    """Build approximate outcome formulas for the calling interviewer."""

    async def run(self, state: WorkflowState) -> AsyncIterator[NodeOutput]:
        """Return a structured model privately without modifying model state."""
        arguments = state.runner_context.arguments or {}
        outcome = arguments.get("outcome")
        if not isinstance(outcome, str) or not outcome.strip():
            yield NodeOutput(
                event={
                    "type": "error",
                    "message": (
                        "level_1_objective_functions requires an outcome argument "
                        "describing what the function should calculate."
                    ),
                }
            )
            return

        preference_state = state.context.preference_state
        declared_symbols = (
            {
                variable.abbreviation
                for variable in (
                    *preference_state.decision_variables,
                    *preference_state.static_variables,
                )
            }
            if preference_state is not None
            else set()
        )
        if not declared_symbols:
            declared_symbols = {
                symbol
                for collection in ("decision_variables", "fixed_inputs")
                for variable in (arguments.get(collection) or [])
                if isinstance(variable, dict)
                if isinstance(
                    symbol := variable.get("abbreviation") or variable.get("symbol"),
                    str,
                )
            }

        messages = [
            {
                "role": "system",
                "content": self.load_prompt() + (
                    "\nReturn the requested structured response: use status "
                    "model_proposed with latex and a reason explaining the model, "
                    "or needs_clarification or unsupported with empty latex and a "
                    "reason explaining what prevents a defensible model. Identify "
                    "missing information in the reason when applicable."
                ),
            },
            {
                "role": "system",
                "content": "Objective-function request and current state:\n"
                + json.dumps(
                    {
                        "arguments": arguments,
                        "allowed_input_symbols": sorted(declared_symbols),
                        "prepared_context": state.context.prepared_context,
                        "preference_state": (
                            state.context.preference_state.model_dump(mode="json")
                            if state.context.preference_state is not None
                            else None
                        ),
                    },
                    separators=(",", ":"),
                ),
            },
            *state.history.messages("trimmed"),
        ]
        # collected: list[str] = []
        # response_message: str | None = None
        # async for chunk in self.stream(messages):
        #     if chunk.get("type") == "error":
        #         yield NodeOutput(event=chunk)
        #         return
        #     if chunk.get("type") == "token":
        #         collected.append(chunk.get("text", ""))
        #     elif chunk.get("type") == "llm_response":
        #         response = chunk.get("response")
        #         if isinstance(response, dict) and isinstance(
        #             response.get("message"), str
        #         ):
        #             response_message = response["message"]

        # raw_result = (
        #     response_message
        #     if response_message is not None
        #     else "".join(collected)
        # )

        validation_error = "Unable to generate a valid objective function."
        for attempt in range(3):
            try:
                raw_result = await self.block(messages, text_format=ParsedFormula)
                if not isinstance(raw_result, ParsedFormula):
                    raise ValueError("The response must be a structured formula.")
                if raw_result.status != "model_proposed":
                    break
                if not raw_result.latex.strip():
                    raise ValueError("The response must contain a nonempty LaTeX formula.")
                unknown_symbols = (
                    {str(symbol) for symbol in raw_result.variables} - declared_symbols
                    if declared_symbols
                    else set()
                )
                if unknown_symbols:
                    raise ValueError(
                        "Undeclared input symbols: "
                        + ", ".join(sorted(unknown_symbols))
                        + ". Allowed abbreviations: "
                        + ", ".join(sorted(declared_symbols))
                        + r". Write multi-letter inputs as \mathit{ABC}, not ABC."
                    )
                break
            except ValueError as error:
                validation_error = str(error)
                if attempt < 2:
                    messages.append(
                        {
                            "role": "system",
                            "content": (
                                "Formula validation failed: " + validation_error
                                + ". Regenerate the formula using explicit \\cdot "
                                "multiplication and the exact declared abbreviations. "
                                "allowed_input_symbols is authoritative when nonempty. "
                                "Do not invent, remove, or guess an input to pass validation. "
                                "Use needs_clarification or unsupported with a reason "
                                "when a defensible formula cannot be supplied."
                            ),
                        }
                    )
        else:
            state.history.add_system(
                "level_1_objective_functions could not produce a validated formula "
                "for the interviewer: "
                + json.dumps(
                    {
                        "status": "needs_clarification",
                        "outcome": outcome,
                        "validation_error": validation_error,
                        "allowed_input_symbols": sorted(declared_symbols),
                    },
                    separators=(",", ":"),
                )
                + " Do not present an unvalidated formula or ask the stakeholder "
                "to fix internal notation. Ask one targeted question only if the "
                "model genuinely needs missing information"
            )
            yield NodeOutput()
            return

        result = raw_result.model_dump(mode="json")

        state.history.add_system(
            "level_1_objective_functions result for the interviewer "
            "(specialist proposal, not confirmed stakeholder input; preserve "
            "assumptions and limitations): "
            + json.dumps(result, separators=(",", ":"))
            + (
                " No formula was proposed. Use the reason to ask one targeted "
                "question if genuinely missing information can resolve it; "
                "otherwise explain the limitation without inventing a formula."
                if raw_result.status != "model_proposed"
                else ""
            )
        )
        yield NodeOutput()
