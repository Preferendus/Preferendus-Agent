"""Tests for the lightweight agent workflow runner."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
from openai.lib._pydantic import to_strict_json_schema

import src.services.agents.configured as configured_module
import src.services.workflow.runner as runner_module
from src.domain.optimization_problem import (
    ObjectiveFunction,
    PreferenceState,
    PreferenceUpdate,
)
from src.domain.preference_update_response import PreferenceUpdateResponse
from src.domain.project_context import ProjectContext
from src.services.agents.configured import ConfiguredNodeAgent
from src.services.agents.elicitation_context_builder import (
    ElicitationContextBuilderTool,
)
from src.services.configuration import (
    ConfiguredAgentNodeDefinition,
    ConfiguredFamilyDefinition,
    ConfiguredToolNodeDefinition,
)
from src.services.workflow import (
    AgentWorkflow,
    ConversationHistory,
    NodeOutput,
    WorkflowContext,
    WorkflowRunnerContext,
    WorkflowState,
)

NodeDefinition = ConfiguredAgentNodeDefinition | ConfiguredToolNodeDefinition
NodeHandler = Callable[[WorkflowState], AsyncIterator[NodeOutput]]


@pytest.mark.parametrize("response_model", [PreferenceUpdateResponse, ProjectContext])
def test_context_builder_response_schemas_are_strict(response_model) -> None:
    """Every nested LLM schema has a type and every object has fixed properties."""

    def check_schema(schema: dict[str, Any]) -> None:
        assert any(key in schema for key in ("type", "$ref", "anyOf", "allOf"))
        if schema.get("type") == "object":
            assert schema.get("additionalProperties") is False
            assert set(schema.get("required", [])) == set(schema.get("properties", {}))
        for key in ("properties", "$defs"):
            for child in schema.get(key, {}).values():
                check_schema(child)
        for key in ("anyOf", "allOf"):
            for child in schema.get(key, []):
                check_schema(child)
        if "items" in schema:
            check_schema(schema["items"])

    check_schema(to_strict_json_schema(response_model))


def test_preference_update_response_decodes_flexible_values() -> None:
    """JSON transport preserves scalar, null, nested values, and numeric bounds."""
    response = PreferenceUpdateResponse(
        constraints_json='{"budget": 100, "options": [true, null]}',
        static_variables=[
            {"name": "Material", "abbreviation": "m", "value_json": '"steel"'},
            {
                "name": "Configuration",
                "abbreviation": "c",
                "value_json": '{"enabled": true}',
            },
            {"name": "Empty", "abbreviation": "e", "value_json": "null"},
        ],
        objective_functions=[
            {
                "name": "Cost",
                "inputs": [
                    {
                        "symbol": "width",
                        "value_json": "10",
                        "bounds": {"min": 1, "max": 20},
                    }
                ],
            }
        ],
    )
    update = response.to_preference_update()
    assert update.constraints == {"budget": 100, "options": [True, None]}
    assert update.static_variables is not None
    assert [variable.value for variable in update.static_variables] == [
        "steel",
        {"enabled": True},
        None,
    ]
    assert update.objective_functions is not None
    model_input = update.objective_functions[0].inputs[0]
    assert model_input.value == 10
    assert model_input.bounds == {"min": 1, "max": 20}
    assert PreferenceUpdateResponse().to_preference_update() == PreferenceUpdate()
    assert (
        PreferenceUpdateResponse(constraints_json="{}")
        .to_preference_update()
        .constraints
        == {}
    )


@pytest.mark.parametrize(
    ("constraints_json", "error"),
    [("invalid JSON", json.JSONDecodeError), ("[]", ValueError), ("null", ValueError)],
)
def test_preference_update_response_rejects_invalid_constraints(
    constraints_json: str,
    error: type[ValueError],
) -> None:
    """Invalid transport data cannot be applied as a domain constraints object."""
    with pytest.raises(error):
        PreferenceUpdateResponse(
            constraints_json=constraints_json
        ).to_preference_update()


def test_project_context_json_round_trip() -> None:
    """Nested context serializes to JSON without losing evidence or provenance."""
    context = ProjectContext(
        objectives=[
            {
                "name": "Cost",
                "preference": {
                    "quantitative_evidence": [
                        {
                            "description": "Budget is 100 EUR",
                            "source": "stakeholder",
                        }
                    ],
                    "schematic_anchors": [
                        {
                            "description": "Illustrative endpoint",
                            "source": "schematic_anchor",
                            "x": 100,
                            "y": 0,
                        }
                    ],
                },
            }
        ],
    )
    assert ProjectContext.model_validate_json(context.model_dump_json()) == context
    assert json.loads(context.model_dump_json()) == context.model_dump(mode="json")
    assert "preference_state" not in context.model_dump()


@pytest.mark.parametrize(
    ("has_state", "update", "expected_name"),
    [
        (True, PreferenceUpdate(), None),
        (True, PreferenceUpdate(name="Updated decision"), "Updated decision"),
        (True, PreferenceUpdate(constraints={}), "Original decision"),
        (
            True,
            PreferenceUpdate(
                static_variables=[
                    {"name": "Unknown", "abbreviation": "u", "value": None}
                ]
            ),
            "Original decision",
        ),
        (False, PreferenceUpdate(), None),
        (False, PreferenceUpdate(name="Incomplete model"), None),
        (
            False,
            PreferenceUpdate(id="new", name="New decision", description="New context"),
            "New decision",
        ),
    ],
)
@pytest.mark.parametrize("conversion_error", [None, ValueError, RuntimeError])
def test_elicitation_context_builder_concurrent_json_output(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    has_state: bool,
    update: PreferenceUpdate,
    expected_name: str | None,
    conversion_error: type[Exception] | None,
) -> None:
    """Both calls overlap, store JSON context, and apply only populated updates."""

    async def exercise() -> None:
        if conversion_error is not None:

            def fail_conversion(self) -> PreferenceUpdate:
                raise conversion_error("Invalid preference update")

            monkeypatch.setattr(
                PreferenceUpdateResponse, "to_preference_update", fail_conversion
            )

        calls = []
        both_started = asyncio.Event()
        project_context = ProjectContext(recent_summary="Discussed project cost.")
        original = PreferenceState(
            id="original",
            name="Original decision",
            description="Original context",
            constraints={"budget": 100},
            objective_functions=[ObjectiveFunction(name="Existing model")],
        )

        async def fake_block(self, messages, *, text_format):
            calls.append((messages, text_format))
            if len(calls) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=1)
            if text_format is ProjectContext:
                return project_context
            payload = update.model_dump(exclude_none=True)
            for variable, domain_variable in zip(
                payload.get("static_variables", []),
                update.static_variables or [],
                strict=True,
            ):
                variable.pop("value", None)
                variable["value_json"] = json.dumps(domain_variable.value)
            if "constraints" in payload:
                payload["constraints_json"] = json.dumps(payload.pop("constraints"))
            return PreferenceUpdateResponse.model_validate(payload)

        monkeypatch.setattr(ElicitationContextBuilderTool, "block", fake_block)
        monkeypatch.setattr(
            ElicitationContextBuilderTool, "load_prompt", lambda self: "Build context."
        )
        tool = ElicitationContextBuilderTool(
            ConfiguredToolNodeDefinition(
                name="context_builder",
                family="test_family",
                prompt="test_prompt",
                description="Build context",
                status_label="Context",
                model="test-model",
            )
        )
        state = WorkflowState(
            history=ConversationHistory(),
            context=WorkflowContext(preference_state=original if has_state else None),
        )
        outputs = [output async for output in tool.run(state)]
        result = outputs[0].context_updates
        assert result.prepared_context == project_context.model_dump(mode="json")
        assert (
            result.prepared_context_message_count == state.history.total_message_count
        )
        assert {call[1] for call in calls} == {ProjectContext, PreferenceUpdateResponse}
        assert calls[0][0][1:] == calls[1][0][1:]
        assert calls[0][0][0] != calls[1][0][0]
        if conversion_error is not None or expected_name is None:
            assert result.preference_state is None
            assert result.graph_state_message is None
        else:
            assert result.preference_state is not None
            assert result.graph_state_message is not None
            assert result.preference_state.name == expected_name
            snapshot = json.loads(
                result.graph_state_message["content"].split("\n", 1)[1]
            )
            assert snapshot == result.preference_state.model_dump(mode="json")
            if has_state:
                assert result.preference_state.id == original.id
                assert result.preference_state.description == original.description
                assert (
                    result.preference_state.objective_functions
                    == original.objective_functions
                )
                if update.static_variables is not None:
                    assert (
                        result.preference_state.static_variables
                        == update.static_variables
                    )
                expected_constraints = (
                    {} if update.constraints == {} else {"budget": 100}
                )
                assert result.preference_state.constraints == expected_constraints
        assert original.name == "Original decision"
        assert original.constraints == {"budget": 100}

    asyncio.run(exercise())
    if conversion_error is not None:
        assert (
            "Failed to convert preference update; using an empty update." in caplog.text
        )
        assert any(record.exc_info for record in caplog.records)


class StubConfiguredNodeAgent(ConfiguredNodeAgent[NodeDefinition]):
    """Configured-node test double that delegates execution to a handler."""

    def __init__(self, definition: NodeDefinition, handler: NodeHandler) -> None:
        """Initialize the configured test node with its execution handler."""
        super().__init__(definition)
        self.handler = handler

    async def run(self, state: WorkflowState) -> AsyncIterator[NodeOutput]:
        """Run the test handler and yield its workflow outputs."""
        async for output in self.handler(state):
            yield output


def _make_node(
    name: str,
    handler: NodeHandler,
    *,
    kind: str = "agent",
) -> StubConfiguredNodeAgent:
    definition_args = {
        "name": name,
        "family": "test_family",
        "prompt": "test_prompt",
        "description": f"{name} description",
        "status_label": name,
        "model": "test-model",
    }
    definition = (
        ConfiguredAgentNodeDefinition(**definition_args)
        if kind == "agent"
        else ConfiguredToolNodeDefinition(**definition_args)
    )
    return StubConfiguredNodeAgent(definition, handler)


def _configure_family(
    monkeypatch: pytest.MonkeyPatch,
    nodes: tuple[StubConfiguredNodeAgent, ...],
    *,
    primary_node: str,
) -> WorkflowState:
    """Configure a test family and return its initial workflow state."""
    monkeypatch.setattr(
        runner_module,
        "NODE_DEFINITIONS",
        {node.name: node.definition for node in nodes},
    )
    monkeypatch.setattr(
        runner_module,
        "FAMILY_DEFINITIONS",
        {
            "test_family": ConfiguredFamilyDefinition(
                name="test_family", primary_node=primary_node
            )
        },
    )
    return WorkflowState(
        history=ConversationHistory(),
        context=WorkflowContext(active_family="test_family"),
    )


@pytest.mark.anyio
async def test_configured_node_block_uses_its_configured_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocking LLM requests use the model selected by the node definition."""
    request: dict[str, object] = {}

    async def fake_block_chat(
        messages: list[dict[str, object]], **kwargs: object
    ) -> str:
        request["messages"] = messages
        request.update(kwargs)
        return "completed"

    monkeypatch.setattr(configured_module, "block_chat", fake_block_chat)

    async def handler(_state: WorkflowState):
        yield NodeOutput(event={"type": "unused"})

    node = _make_node("interviewer", handler)
    result = await node.block(
        [{"role": "user", "content": "Respond."}],
        previous_response_id="response-123",
    )

    assert result == "completed"
    assert request["deployment"] == "test-model"
    assert request["previous_response_id"] == "response-123"


@pytest.mark.anyio
async def test_workflow_routes_to_next_registered_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A node transition invokes the requested node and preserves context."""

    async def interviewer(state: WorkflowState):
        yield NodeOutput(
            event={"type": "token", "text": "Interview complete."},
            next_node="graph_builder",
            runner_context_updates=WorkflowRunnerContext(
                arguments={"objective_id": "cost"},
            ),
        )

    async def graph_builder(state: WorkflowState):
        yield NodeOutput(
            event={
                "type": "copilot_action",
                "action": {
                    "type": "objective_updated",
                    "payload": state.runner_context.arguments or {},
                },
            }
        )

    interviewer_node = _make_node("interviewer", interviewer)
    graph_builder_node = _make_node("graph_builder", graph_builder)
    state = _configure_family(
        monkeypatch,
        (interviewer_node, graph_builder_node),
        primary_node="interviewer",
    )
    workflow = AgentWorkflow()
    workflow.register_agent(interviewer_node)
    workflow.register_agent(graph_builder_node)

    assert workflow.node_names == ("interviewer", "graph_builder")
    assert workflow.node_status_labels == {
        "interviewer": "interviewer",
        "graph_builder": "graph_builder",
    }
    events = [event async for event in workflow.run(state)]

    assert [event["type"] for event in events] == [
        "agent_status",
        "token",
        "agent_status",
        "copilot_action",
    ]
    assert events[3]["action"]["payload"]["objective_id"] == "cost"


@pytest.mark.anyio
async def test_workflow_rejects_unknown_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown configured primary routes fail instead of being skipped."""
    state = _configure_family(monkeypatch, (), primary_node="missing")
    workflow = AgentWorkflow()

    with pytest.raises(ValueError, match="Unknown workflow node"):
        _ = [event async for event in workflow.run(state)]


@pytest.mark.anyio
async def test_tool_node_returns_to_calling_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tool nodes update runner context and return to their caller."""

    async def agent(state: WorkflowState):
        if state.runner_context.arguments is None:
            yield NodeOutput(next_node="context_tool")
            return
        yield NodeOutput(
            event={
                "type": "copilot_action",
                "action": {
                    "type": "objective_updated",
                    "payload": state.runner_context.arguments,
                },
            }
        )

    async def context_tool(state: WorkflowState):  # noqa: ARG001
        yield NodeOutput(
            runner_context_updates=WorkflowRunnerContext(
                arguments={"objective_id": "objective_1"},
            )
        )

    agent_node = _make_node("agent", agent)
    tool_node = _make_node("context_tool", context_tool, kind="tool")
    state = _configure_family(
        monkeypatch, (agent_node, tool_node), primary_node="agent"
    )
    workflow = AgentWorkflow()
    workflow.register_agent(agent_node)
    workflow.register_agent(tool_node)

    events = [event async for event in workflow.run(state)]

    assert [event["type"] for event in events] == [
        "agent_status",
        "agent_status",
        "agent_status",
        "copilot_action",
    ]
    assert events[-1]["action"]["payload"] == {"objective_id": "objective_1"}


@pytest.mark.anyio
async def test_workflow_limits_agent_chains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The maximum step count prevents accidental routing loops."""

    async def looping_node(state: WorkflowState):  # noqa: ARG001
        yield NodeOutput(next_node="loop")

    loop_node = _make_node("loop", looping_node)
    state = _configure_family(monkeypatch, (loop_node,), primary_node="loop")
    workflow = AgentWorkflow(max_steps=2)
    workflow.register_agent(loop_node)

    with pytest.raises(RuntimeError, match="maximum of 2 steps"):
        _ = [event async for event in workflow.run(state)]
