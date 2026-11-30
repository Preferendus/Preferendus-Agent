"""Internal solver tool with deterministic readiness and naming validation."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from src.domain.optimization_problem import PreferenceState
from src.services.agents.configured import ConfiguredNodeAgent
from src.services.configuration import ConfiguredToolNodeDefinition
from src.services.solver.random_search.a_fine_aggregator import a_fine_aggregator
from src.services.solver.state_solver import (
    PreparedProblem,
    SolverNameMapping,
    SolverParameters,
    SolverResult,
    naming_gaps,
    prepare_problem,
    solve_problem,
)
from src.services.workflow import NodeOutput, WorkflowState
from src.services.workflow.runner import run_step_with_retries
from src.services.workflow.update_receipt import execute_context_builder

logger = logging.getLogger(__name__)
MAX_REPAIR_ATTEMPTS = 3
MAX_REPAIR_TOOL_TURNS = 6


class SolverAgentTool(ConfiguredNodeAgent[ConfiguredToolNodeDefinition]):
    """Prepare collected state, reconcile names, and print ranked solver results."""

    async def run(self, state: WorkflowState) -> AsyncIterator[NodeOutput]:
        """Solve current state, allowing bounded tool-assisted repairs on failure."""
        # arguments = state.runner_context.arguments or {}
        # parameters = SolverParameters.model_validate(arguments)
        parameters = SolverParameters(n_samples=1000, seed=42)
        attempted_states: set[str] = set()
        for attempt in range(MAX_REPAIR_ATTEMPTS + 1):
            attempted_states.add(self._state_signature(state))
            try:
                problem, mapping, result = await self._solve_once(state, parameters)
                break
            except (ValueError, TypeError, ArithmeticError, NameError, KeyError) as exc:
                error = str(exc)
                logger.warning("Solver attempt %s failed: %s", attempt + 1, error)
                state.history.add_system(
                    "solver_agent execution error:\n"
                    + json.dumps({"attempt": attempt + 1, "error": error})
                )
                if attempt == MAX_REPAIR_ATTEMPTS:
                    yield self._failure(
                        error, "Repair limit reached after 4 solve attempts."
                    )
                    return
                yield NodeOutput(
                    event={
                        "type": "agent_status",
                        "node": self.name,
                        "label": f"Debugging solver model ({attempt + 1}/{MAX_REPAIR_ATTEMPTS})",
                    }
                )
                try:
                    async for output in self._repair_state(state, error):
                        yield output
                except Exception:
                    logger.exception("Solver repair failed")
                    yield self._failure(
                        error, "The repair request failed; check backend logs."
                    )
                    return
                if self._state_signature(state) in attempted_states:
                    yield self._failure(
                        error,
                        "Repair did not produce a new preference state. Stakeholder clarification may be required.",
                    )
                    return
            except Exception:
                logger.exception("Solver preparation or execution failed")
                yield self._failure(
                    "Solver preparation or execution failed; check backend logs."
                )
                return
        else:
            yield self._failure("Solver retry limit exhausted.")
            return

        top_candidates: list[dict[str, float]] = result.rows[:3]
        best_per_objective: dict[str, dict[str, float]] = self._best_per_objective(result)
        preference_weights = {
            f"preference:{curve.id}": curve.weight for curve in problem.curves
        }

        ranked_candidates = self._rank_combined_best_rows(
            top_candidates, best_per_objective, preference_weights
        )



        print(result.table())
        state.history.add_system(
            "solver_agent result (computed, best-to-worst sampled designs; "
            "sampled_count is the number of distinct designs evaluated; feasible_count "
            "is the number retained after model checks; "
            "the generated population includes each decision variable's bounds, "
            "but boundary designs can be excluded by model checks; "
            "only finite, in-range designs satisfying the supplied constraints are retained; "
            "not proof of a global optimum; displayed aggregate scores are relative "
            "to the reranked candidate set, not the full sampled population)."
            "See the best rows for the ranked output, some rows contain `selected_for_objectives` list, "
            "that list indicates if that row is also best for a single objective: "
            + json.dumps(
                {
                    "parameters": parameters.model_dump(),
                    "name_mapping": mapping.model_dump(),
                    "sampled_count": result.sampled_count,
                    "feasible_count": result.feasible_count,
                    "columns": result.labels,
                    "best_rows": ranked_candidates,
                    "printed_rows": len(result.rows),
                    "constraints_applied": bool(problem.constraints),
                    "curve_domain_policy": "Exclude outcomes outside the supplied preference points; do not extrapolate.",
                },
                allow_nan=False,
            )
        )
        yield NodeOutput(
            event={
                "type": "solver_result",
                "result": {
                    "rows": result.rows,
                    "columns": result.labels,
                    "sampled_count": result.sampled_count,
                    "feasible_count": result.feasible_count,
                    "constraints_applied": bool(problem.constraints),
                    "name_mapping": mapping.model_dump(),
                },
            }
        )

    @staticmethod
    def _best_per_objective(result: SolverResult) -> dict[str, dict[str, float]]:
        """Return the highest-ranked row with the top preference score for each objective."""
        return {
            result.labels[key].removesuffix(" preference"): max(
                result.rows, key=lambda row, key=key: (row[key], -row["rank"])
            )
            for key in result.labels
            if key.startswith("preference:") and result.rows
        }

    @staticmethod
    def _rank_combined_best_rows(
        best_rows: list[dict[str, float]],
        best_per_objective: dict[str, dict[str, float]],
        preference_weights: dict[str, float],
    ) -> list[dict[str, Any]]:
        """Merge winners, attach A-fine scores in order, and rank the scored rows."""
        candidates: dict[float, dict[str, Any]] = {}
        for row in best_rows:
            candidates.setdefault(
                row["rank"], {**row, "selected_for_objectives": []}
            )
        for objective_name, row in best_per_objective.items():
            candidate = candidates.setdefault(
                row["rank"], {**row, "selected_for_objectives": []}
            )
            candidate["selected_for_objectives"].append(objective_name)

        if not candidates:
            return []

        candidate_rows: list[dict[str, Any]] = list(candidates.values())
        preference_names: list[str] = list(preference_weights)
        preference_values: list[list[Any]] = [
            [row[preference] for row in candidate_rows]
            for preference in preference_names
        ]

        aggregate_scores = -a_fine_aggregator(
            list(preference_weights.values()), preference_values
        )

        scored_candidates = [
            {**row, "aggregate": float(score)}
            for row, score in zip(candidate_rows, aggregate_scores, strict=True)
        ]
        ranked = sorted(
            scored_candidates,
            key=lambda row: row["aggregate"],
            reverse=True,
        )
        rank = 0
        previous_score: float | None = None
        for position, row in enumerate(ranked, start=1):
            score = row["aggregate"]
            if score != previous_score:
                rank = position
            row["rank"] = rank
            previous_score = score

        return ranked


    async def _solve_once(
        self, state: WorkflowState, parameters: SolverParameters
    ) -> tuple[PreparedProblem, SolverNameMapping, SolverResult]:
        """Resolve names and execute a fresh private copy of current model state."""
        if state.context.preference_state is None:
            raise ValueError("No preference state is available to solve.")
        snapshot = state.context.preference_state.model_copy(deep=True)
        gaps = naming_gaps(snapshot)
        mapping = SolverNameMapping()
        if gaps:
            response = await self.block(
                [
                    {"role": "system", "content": self.load_prompt()},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "operation": "resolve_names",
                                "naming_gaps": gaps,
                                **self._workflow_snapshot(state),
                            }
                        ),
                    },
                ],
                text_format=SolverNameMapping,
            )
            if not isinstance(response, SolverNameMapping):
                raise ValueError("The naming resolver returned an invalid response.")
            mapping = response
        problem = prepare_problem(snapshot, mapping)
        result = await asyncio.to_thread(solve_problem, problem, parameters)
        return problem, mapping, result

    def linked_routes(self, state: WorkflowState) -> tuple[str, ...]:
        """Expose only repair tools explicitly linked in this node's config."""
        return self.definition.tools

    def native_tools(
        self, state: WorkflowState, *, public_actions: tuple[str, ...] = ()
    ) -> list[dict[str, Any]]:
        """Expose repair tools and require specific context-builder corrections."""
        tools = super().native_tools(state)
        context_tool = next(
            (tool for tool in tools if tool["name"] == "elicitation_context_builder"),
            None,
        )
        if context_tool is None:
            return tools
        context_tool["parameters"] = {
            "type": "object",
            "properties": {
                "arguments": {
                    "type": "object",
                    "properties": {
                        "requested_updates": {
                            "type": "array",
                            "minItems": 1,
                            "items": {"type": "string"},
                            "description": "For each correction specify the exact state field path, intended change, reason, and supporting evidence.",
                        }
                    },
                    "required": ["requested_updates"],
                    "additionalProperties": False,
                }
            },
            "required": ["arguments"],
            "additionalProperties": False,
        }
        return tools

    async def _repair_state(
        self, state: WorkflowState, error: str
    ) -> AsyncIterator[NodeOutput]:
        """Let the model inspect failures and execute narrowly scoped repair tools."""
        previous_response_id: str | None = None
        next_input = [
            {"role": "system", "content": self.load_prompt()},
            *state.history.messages("trimmed"),
        ]
        original_signature = self._state_signature(state)
        for _ in range(MAX_REPAIR_TOOL_TURNS):
            calls: list[dict[str, Any]] = []
            response_id = None
            explanation: list[str] = []
            messages = [
                *next_input,
                {
                    "role": "system",
                    "content": "Solver debugging request:\n"
                    + json.dumps(
                        {
                            "operation": "repair_state",
                            "error": error,
                            **self._workflow_snapshot(state),
                        }
                    ),
                },
            ]
            async for chunk in self.stream(
                messages,
                tools=self.native_tools(state),
                previous_response_id=previous_response_id,
            ):
                if chunk.get("type") == "tool_call":
                    calls.append(chunk["tool_call"])
                elif chunk.get("type") == "llm_response":
                    response_id = chunk.get("response", {}).get("response_id")
                elif chunk.get("type") == "token":
                    explanation.append(chunk.get("text", ""))
                elif chunk.get("type") == "error":
                    raise ValueError(
                        chunk.get("message", "Solver debugging request failed.")
                    )
            if not calls:
                if explanation:
                    state.history.add_system(
                        "solver_agent repair assessment: " + "".join(explanation)
                    )
                return

            function_outputs: list[dict[str, Any]] = []
            for call in calls:
                name, call_id = call.get("name"), call.get("id")
                arguments = call.get("arguments", {})
                if (
                    not isinstance(name, str)
                    or not isinstance(call_id, str)
                    or not isinstance(arguments, dict)
                ):
                    raise ValueError("Invalid solver repair function call.")
                yield NodeOutput(
                    event={
                        "type": "agent_status",
                        "node": self.name,
                        "label": f"Solver repair: {name}",
                    }
                )
                output = await self._execute_repair_tool(state, name, arguments, error)
                serialized = json.dumps(output, separators=(",", ":"))
                state.history.add_tool_interaction(
                    call_id=call_id, name=name, arguments=arguments, output=serialized
                )
                function_outputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": serialized,
                    }
                )
            if self._state_signature(state) != original_signature:
                return
            previous_response_id = response_id
            next_input = (
                function_outputs
                if response_id is not None
                else [
                    {"role": "system", "content": self.load_prompt()},
                    *state.history.messages("trimmed"),
                ]
            )

    async def _execute_repair_tool(
        self, state: WorkflowState, name: str, arguments: dict[str, Any], error: str
    ) -> dict[str, Any]:
        """Apply tool state updates and return results or errors to the debug model."""
        if name not in self.linked_routes(state) or name not in self.node_registry:
            return {"ok": False, "error": f"Unavailable solver repair tool: {name}"}
        tool_arguments = arguments.get("arguments", arguments)
        if not isinstance(tool_arguments, dict):
            return {"ok": False, "error": "Tool arguments must be an object."}
        if name == "elicitation_context_builder":
            updates = tool_arguments.get("requested_updates")
            if (
                not isinstance(updates, list)
                or not updates
                or any(
                    not isinstance(update, str) or not update.strip()
                    for update in updates
                )
            ):
                return {
                    "ok": False,
                    "error": "Provide requested_updates with specific field paths, changes, reasons, and evidence.",
                }
        original_arguments = state.runner_context.arguments
        history_count = state.history.total_message_count
        try:
            state.runner_context.arguments = {**tool_arguments, "solver_error": error}
            if name == "elicitation_context_builder":
                return await execute_context_builder(
                    state,
                    self.node_registry[name].run,
                    state.runner_context.arguments,
                )
            outputs = await run_step_with_retries(
                self.node_registry[name].run, state, label=name
            )
            for output in outputs:
                if output.event and output.event.get("type") == "error":
                    return {
                        "ok": False,
                        "error": output.event.get("message", "Repair tool failed."),
                    }
            return {
                "ok": True,
                "messages": state.history.all_messages()[history_count:],
                **self._workflow_snapshot(state),
            }
        except (ValueError, TypeError, ArithmeticError, NameError, KeyError) as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            state.runner_context.arguments = original_arguments

    @staticmethod
    def _workflow_snapshot(state: WorkflowState) -> dict[str, Any]:
        """Serialize current state for each naming and repair model request."""
        return {
            "preference_state": (
                state.context.preference_state.model_dump(mode="json")
                if state.context.preference_state is not None
                else None
            ),
            "prepared_context": state.context.prepared_context,
            "arguments": state.runner_context.arguments,
        }

    @staticmethod
    def _state_signature(state: WorkflowState) -> str:
        """Detect real model changes and stop repeated repair cycles."""
        preference_state: PreferenceState | None = state.context.preference_state
        return json.dumps(
            preference_state.model_dump(
                mode="json", exclude={"created_at", "updated_at"}
            )
            if preference_state is not None
            else None,
            sort_keys=True,
        )

    @staticmethod
    def _failure(error: str, detail: str = "") -> NodeOutput:
        """Create one terminal error retaining the original solver failure."""
        return NodeOutput(
            event={
                "type": "error",
                "message": f"Solver cannot run: {error}. {detail}".strip(),
            }
        )
