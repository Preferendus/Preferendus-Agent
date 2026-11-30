"""Tests for agent orchestration using Responses API function tools."""

import json
import logging
from dataclasses import replace
from typing import Any, Literal

import pytest
from openai.lib._pydantic import to_strict_json_schema

from src.domain.optimization_problem import PreferenceState
from src.domain.preference_update_response import (
    PreferencesUpdateCurvesResponse,
    PreferenceUpdateResponse,
)
from src.domain.project_context import ProjectContext
from src.services.agents.registry import _build_configured_nodes
from src.services.agents.solver_agent import SolverAgentTool
from src.services.agents.widget_tools import (
    CreateGraphFromStateWidgetTool,
    UpdateGraphWithMarkerTool,
)
from src.services.configuration import NODE_DEFINITIONS
from src.services.workflow import (
    ConversationHistory,
    NodeOutput,
    WorkflowContext,
    WorkflowRunnerContext,
    WorkflowState,
)
from src.services.workflow.update_receipt import build_update_receipt


def _state_for_family(family: str) -> WorkflowState:
    routes = tuple(
        name for name, definition in NODE_DEFINITIONS.items()
        if definition.family == family
    )
    descriptions = {
        name: NODE_DEFINITIONS[name].description for name in routes
    }
    return WorkflowState(
        history=ConversationHistory(),
        context=WorkflowContext(active_family=family),
        runner_context=WorkflowRunnerContext(
            available_agent_routes=routes,
            available_agent_descriptions=descriptions,
        ),
    )


@pytest.fixture
def graph_context() -> WorkflowContext:
    """Provide an objective with a complete preference curve for graph tests."""
    return WorkflowContext(
        preference_state=PreferenceState.model_validate(
            {
                "id": "project",
                "name": "Project",
                "description": "",
                "objectives": [
                    {
                        "id": "cost",
                        "name": "Cost",
                        "weight": 1.0,
                        "minimum": 10.0,
                        "maximum": 30.0,
                        "curve_type": "custom",
                        "curve_points": [
                            {"x": 10.0, "y": 100.0},
                            {"x": 20.0, "y": 60.0},
                            {"x": 30.0, "y": 0.0},
                        ],
                        "preset_lower": 10.0,
                        "preset_mode": 20.0,
                        "preset_upper": 30.0,
                        "draw_minimum": 10.0,
                        "draw_maximum": 30.0,
                    }
                ],
            }
        )
    )


def test_graph_from_state_prepares_raw_graph_arguments(
    graph_context: WorkflowContext,
) -> None:
    """Resolve the requested objective without mutating supplied arguments."""
    tool = CreateGraphFromStateWidgetTool()
    arguments = {"payload": {"id": "cost"}}
    prepared = tool.prepare_arguments(arguments, graph_context)
    assert arguments == {"payload": {"id": "cost"}}
    assert prepared == {
        "payload": {
            "id": "cost",
            "title": "Cost",
            "x_axis": "Cost",
            "x_min": 10.0,
            "x_max": 30.0,
            "y_axis": "Preference",
            "y_min": 0.0,
            "y_max": 100.0,
            "points": [
                {"x": 10.0, "y": 100.0},
                {"x": 20.0, "y": 60.0},
                {"x": 30.0, "y": 0.0},
            ],
            "interpretation": "",
        }
    }
    assert tool.action(prepared) == {
        "type": "create_graph_widget", "payload": prepared["payload"]
    }
    arguments["payload"].update(
        title="Cost curve", x_axis="Cost (EUR)", interpretation="Lower is better."
    )
    payload = tool.prepare_arguments(arguments, graph_context)["payload"]
    assert payload["title"] == "Cost curve"
    assert payload["x_axis"] == "Cost (EUR)"
    assert payload["interpretation"] == "Lower is better."
    schema = tool.parameters["properties"]["payload"]
    assert schema["required"] == ["id"]


def test_graph_marker_preserves_requested_axis_label(
    graph_context: WorkflowContext,
) -> None:
    """Use the same descriptive axis when marking a stored curve."""
    payload = UpdateGraphWithMarkerTool().prepare_arguments(
        {"payload": {"id": "cost", "x_axis": "Cost (EUR)", "marker_on_trace": {"x": 20}}},
        graph_context,
    )["payload"]
    assert payload["x_axis"] == "Cost (EUR)"
    assert payload["marker_on_trace"] == {"x": 20}
    assert payload["points"] == [
        {"x": 10.0, "y": 100.0},
        {"x": 20.0, "y": 60.0},
        {"x": 30.0, "y": 0.0},
    ]


@pytest.mark.parametrize(
    "failure", ["missing_state", "unknown_id", "missing_id", "empty_curve", "null_curve"]
)
def test_graph_from_state_rejects_unavailable_objectives(
    graph_context: WorkflowContext, failure: str
) -> None:
    """Reject invalid requests instead of dispatching an incomplete graph."""
    arguments = {"payload": {"id": "cost"}}
    if failure == "missing_state":
        graph_context.preference_state = None
    elif failure == "unknown_id":
        arguments["payload"]["id"] = "missing"
    elif failure == "missing_id":
        arguments = {"payload": {}}
    else:
        assert graph_context.preference_state is not None
        graph_context.preference_state.objectives[0].curve_points = (
            None if failure == "null_curve" else []
        )
    with pytest.raises(ValueError):
        CreateGraphFromStateWidgetTool().prepare_arguments(arguments, graph_context)


@pytest.mark.anyio
async def test_graph_from_state_dispatch_prepares_arguments(
    monkeypatch: pytest.MonkeyPatch, graph_context: WorkflowContext
) -> None:
    """Prepare state-derived arguments before emitting the raw frontend action."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    agent = nodes["reflective_graph_builder"]
    monkeypatch.setattr(
        agent, "definition",
        replace(agent.definition, widget_tools=("create_graph_from_state_widget",)),
    )
    state = _state_for_family("odesys_collector")
    state.context = graph_context

    async def fake_stream(
        _messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        previous_response_id: str | None = None,
    ):
        if previous_response_id is None:
            yield {
                "type": "tool_call",
                "tool_call": {
                    "id": "call_graph",
                    "name": "create_graph_from_state_widget",
                    "arguments": {"payload": {"id": "cost"}},
                },
            }
            yield {"type": "llm_response", "response": {"response_id": "resp_graph"}}
        else:
            yield {"type": "llm_response", "response": {"response_id": "resp_done"}}

    monkeypatch.setattr(agent, "stream", fake_stream)
    outputs = [output async for output in agent.run_with_native_tools([], state)]
    actions = [
        output.event["action"] for output in outputs
        if output.event and output.event["type"] == "copilot_action"
    ]
    expected = CreateGraphFromStateWidgetTool().prepare_arguments(
        {"payload": {"id": "cost"}}, graph_context
    )
    assert actions == [{"type": "create_graph_widget", "payload": expected["payload"]}]


def test_elicitation_agent_is_default_and_has_preference_tools() -> None:
    """The default interview agent can refresh context and consult specialists."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    state = _state_for_family("odesys_collector")
    agent = nodes["elicitation_agent"]

    prompt = agent.load_prompt()
    assert "Stakeholder Decision Framing and Preference Elicitation" in prompt
    assert "Start each new decision problem in story mode" in prompt
    assert "do not proactively ask for numerical bounds" in prompt
    assert "Move to normal mode once you have a useful working understanding" in prompt
    assert "continue listening to the story" in prompt
    assert "Do not delay the request to finish story mode" in prompt
    assert "call `level_1_objective_functions`" in prompt
    assert "required, nonempty `outcome`" in prompt
    assert "after a couple of meaningful additions or corrections" in prompt
    assert "immediately before handing work to `reflective_graph_builder`" in prompt
    assert "Do not automatically hide graphs on topic changes" in prompt
    assert "Restore a graph using the same id" in prompt
    assert "decision variables: choices the stakeholder can change" in prompt
    action_builder = nodes["reflective_graph_builder"]
    action_builder_prompt = action_builder.load_prompt()
    assert "focus_widget" in action_builder_prompt
    assert "native tool calls" in action_builder_prompt
    assert "```action" not in action_builder_prompt
    assert "not enabled for this agent yet" in action_builder_prompt
    assert "focus_widget" in [
        tool["name"] for tool in action_builder.native_tools(state)
    ]
    assert [tool["name"] for tool in agent.native_tools(state)] == [
        "elicitation_context_builder",
        "level_1_objective_functions",
        "solver_agent",
        "reflective_graph_builder",
    ]


@pytest.mark.anyio
async def test_objective_tool_receives_brief_and_returns_to_interviewer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Formula requests carry specific inputs and return private model proposals."""
    from src.services.agents.registry import build_agent_workflow
    from src.utils.latex_to_funciton import ParsedFormula

    workflow = build_agent_workflow()
    state = _state_for_family("odesys_collector")
    state.context.prepared_context = {"project": "bridge"}
    state.history.add_user("Compare stress for spans of 10 m and 20 m.")
    brief = {
        "outcome": "elastic extreme-fiber bending stress",
        "output_unit": "MPa",
        "decision_variables": [{"symbol": "L", "unit": "m", "cases": [10, 20]}],
        "fixed_inputs": [],
        "requested_use": "preliminary comparison, not structural design",
        "assumption_policy": "Keep unknown section and loading inputs symbolic.",
    }
    nodes = workflow._nodes
    tool = nodes["level_1_objective_functions"]
    interviewer = nodes["elicitation_agent"]

    async def fake_tool_block(messages: list[dict[str, Any]], *, text_format):
        assert text_format is ParsedFormula
        supplied = json.loads(messages[1]["content"].split("\n", 1)[1])
        assert supplied["arguments"] == brief
        assert supplied["prepared_context"] == {"project": "bridge"}
        return ParsedFormula(latex="L", reason="An illustrative model.")

    async def fake_interviewer_stream(
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        previous_response_id: str | None = None,
    ):
        assert previous_response_id is None
        assert tools is not None
        assert "level_1_objective_functions" in [tool["name"] for tool in tools]
        if any(
            "level_1_objective_functions result for the interviewer"
            in message.get("content", "")
            for message in messages
        ):
            yield {"type": "token", "text": "Here is the preliminary stress model."}
            yield {
                "type": "llm_response",
                "response": {"response_id": "resp_summary"},
            }
        else:
            yield {
                "type": "tool_call",
                "tool_call": {
                    "id": "call_objective",
                    "name": "level_1_objective_functions",
                    "arguments": {"arguments": brief},
                },
            }
            yield {
                "type": "llm_response",
                "response": {"response_id": "resp_request"},
            }

    monkeypatch.setattr(tool, "block", fake_tool_block)
    monkeypatch.setattr(interviewer, "stream", fake_interviewer_stream)
    events = [event async for event in workflow.run(state)]

    assert [event["node"] for event in events if event["type"] == "agent_status"] == [
        "elicitation_agent",
        "level_1_objective_functions",
        "elicitation_agent",
    ]
    assert [event["text"] for event in events if event["type"] == "token"] == [
        "Here is the preliminary stress model."
    ]
    assert state.context.prepared_context == {"project": "bridge"}
    assert state.context.preference_state is None
    assert state.context.graph_state_message is None
    assert state.runner_context.arguments == brief
    assert state.runner_context.tool_return_stack == ()


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["missing_outcome", "invalid_json", "llm_error"])
async def test_objective_tool_rejects_invalid_requests_and_results(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Missing briefs, invalid output, and model errors do not publish proposals."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    tool = nodes["level_1_objective_functions"]
    state = _state_for_family("odesys_collector")
    state.runner_context.arguments = (
        {} if failure == "missing_outcome" else {"outcome": "construction cost"}
    )

    async def fake_block(_messages, *, text_format):
        assert failure != "missing_outcome"
        if failure == "llm_error":
            raise RuntimeError("Model unavailable.")
        raise ValueError("Invalid structured response.")

    monkeypatch.setattr(tool, "block", fake_block)
    if failure == "llm_error":
        with pytest.raises(RuntimeError, match="Model unavailable"):
            _ = [output async for output in tool.run(state)]
        assert state.history.all_messages() == []
        return

    outputs = [output async for output in tool.run(state)]

    assert len(outputs) == 1
    if failure == "missing_outcome":
        assert outputs[0].event is not None
        assert outputs[0].event["type"] == "error"
        assert state.history.all_messages() == []
    else:
        assert outputs[0].event is None
        assert "Invalid structured response" in state.history.all_messages()[-1]["content"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "invalid_latex",
    [r"D(1-\exp(-H/s))", r"D \cdot (1-\exp(-H/s))", "DEM"],
)
@pytest.mark.parametrize("recover", [True, False])
async def test_objective_formula_validation_and_regeneration(
    monkeypatch: pytest.MonkeyPatch, invalid_latex: str, recover: bool,
) -> None:
    """Invalid calls and alternate identifiers are repaired or rejected safely."""
    from src.utils.latex_to_funciton import ParsedFormula

    nodes = {node.name: node for node in _build_configured_nodes()}
    tool = nodes["level_1_objective_functions"]
    state = _state_for_family("odesys_collector")
    state.runner_context.arguments = {"outcome": "Vessel passage"}
    state.context.preference_state = PreferenceState.model_validate(
        {
            "decision_variables": [{"name": "Clearance", "abbreviation": "CLR"}],
            "static_variables": [
                {"name": "Demand", "abbreviation": "DEM", "value": 100},
                {"name": "Scale", "abbreviation": "SCL", "value": 12},
            ],
        }
    )
    original_state = state.context.preference_state.model_dump(mode="json")
    attempts = 0
    valid_latex = r"\mathit{DEM} \cdot (1-\exp(-\mathit{CLR}/\mathit{SCL}))"

    async def fake_block(messages, *, text_format):
        nonlocal attempts
        attempts += 1
        assert text_format is ParsedFormula
        supplied = json.loads(messages[1]["content"].split("\n", 1)[1])
        assert supplied["allowed_input_symbols"] == ["CLR", "DEM", "SCL"]
        if attempts > 1:
            assert "Formula validation failed:" in messages[-1]["content"]
        return ParsedFormula(latex=valid_latex if recover and attempts > 1 else invalid_latex)

    monkeypatch.setattr(tool, "block", fake_block)
    outputs = [output async for output in tool.run(state)]

    assert attempts == (2 if recover else 3)
    assert state.context.preference_state.model_dump(mode="json") == original_state
    if recover:
        assert outputs[0].event is None
        assert valid_latex in json.loads(
            state.history.all_messages()[-1]["content"].split(": ", 1)[1]
        )["latex"]
    else:
        assert outputs[0].event is None
        content = state.history.all_messages()[-1]["content"]
        assert '"status":"needs_clarification"' in content
        assert '"outcome":"Vessel passage"' in content
        assert '"validation_error":' in content
        assert '"allowed_input_symbols":["CLR","DEM","SCL"]' in content
        assert "Ask one targeted question" in content


@pytest.mark.anyio
@pytest.mark.parametrize("declined", [False, True])
async def test_objective_validation_failure_returns_to_elicitor(
    monkeypatch: pytest.MonkeyPatch, declined: bool,
) -> None:
    """Validation failures and non-proposals return to the elicitor."""
    from src.services.agents.registry import build_agent_workflow
    from src.utils.latex_to_funciton import ParsedFormula

    workflow = build_agent_workflow()
    state = _state_for_family("odesys_collector")
    state.history.add_user("How much will the project cost?")
    state.context.preference_state = PreferenceState.model_validate(
        {"decision_variables": [{"name": "Fleet size", "abbreviation": "FLT"}]}
    )
    original_state = state.context.preference_state.model_dump(mode="json")
    attempts = 0

    async def fake_block(_messages, *, text_format):
        nonlocal attempts
        attempts += 1
        assert text_format is ParsedFormula
        if declined:
            return ParsedFormula(
                status="needs_clarification", reason="The vessel cost is unknown."
            )
        return ParsedFormula(latex=r"\mathit{FLT} \cdot \mathit{COST}")

    async def fake_stream(messages, *, tools=None, previous_response_id=None):
        assert tools is not None
        assert previous_response_id is None
        failure = next(
            (
                message["content"]
                for message in messages
                if (
                    "could not produce a validated formula" in message.get("content", "")
                    or "level_1_objective_functions result for the interviewer"
                    in message.get("content", "")
                )
            ),
            None,
        )
        if failure is None:
            yield {
                "type": "tool_call",
                "tool_call": {
                    "id": "call_objective",
                    "name": "level_1_objective_functions",
                    "arguments": {"arguments": {"outcome": "project cost"}},
                },
            }
        else:
            if declined:
                assert '"reason":"The vessel cost is unknown."' in failure
            else:
                assert "Undeclared input symbols: COST" in failure
                assert '"outcome":"project cost"' in failure
            yield {"type": "token", "text": "How does fleet size affect project cost?"}
        yield {"type": "llm_response", "response": {"response_id": "response"}}

    monkeypatch.setattr(workflow._nodes["level_1_objective_functions"], "block", fake_block)
    monkeypatch.setattr(workflow._nodes["elicitation_agent"], "stream", fake_stream)
    events = [event async for event in workflow.run(state)]

    assert attempts == (1 if declined else 3)
    assert not any(event["type"] == "error" for event in events)
    assert [event["text"] for event in events if event["type"] == "token"] == [
        "How does fleet size affect project cost?"
    ]
    assert state.context.preference_state.model_dump(mode="json") == original_state
    assert state.runner_context.tool_return_stack == ()


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["needs_clarification", "unsupported"])
async def test_objective_tool_returns_reason_when_model_cannot_be_proposed(
    monkeypatch: pytest.MonkeyPatch,
    status: Literal["needs_clarification", "unsupported"],
) -> None:
    """The specialist returns its reason privately without retrying or failing."""
    from src.utils.latex_to_funciton import ParsedFormula

    tool = {node.name: node for node in _build_configured_nodes()}[
        "level_1_objective_functions"
    ]
    state = _state_for_family("odesys_collector")
    state.runner_context.arguments = {"outcome": "construction cost"}
    attempts = 0

    async def fake_block(_messages, *, text_format):
        nonlocal attempts
        attempts += 1
        assert text_format is ParsedFormula
        return ParsedFormula(status=status, reason="The cost per vessel is unknown.")

    monkeypatch.setattr(tool, "block", fake_block)
    outputs = [output async for output in tool.run(state)]

    assert attempts == 1
    assert outputs[0].event is None
    content = state.history.all_messages()[-1]["content"]
    assert f'"status":"{status}"' in content
    assert '"reason":"The cost per vessel is unknown."' in content
    assert "No formula was proposed" in content
    assert state.context.preference_state is None


@pytest.mark.anyio
async def test_elicitation_context_builder_emits_prepared_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preference context is returned as a workflow context update."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    builder = nodes["elicitation_context_builder"]
    state = _state_for_family("odesys_collector")

    async def fake_block(_messages, *, text_format):
        if text_format is ProjectContext:
            return ProjectContext(recent_summary="Discussed project cost.")
        return text_format()

    monkeypatch.setattr(builder, "block", fake_block)
    outputs = [output async for output in builder.run(state)]

    assert outputs[0].context_updates.prepared_context == ProjectContext(
        recent_summary="Discussed project cost."
    ).model_dump(mode="json")
    outputs[0].context_updates.apply_to(state.context)
    assert state.context.prepared_context == outputs[0].context_updates.prepared_context


@pytest.mark.anyio
async def test_elicitation_context_builder_creates_preference_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit preference-state response is installed in workflow context."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    builder = nodes["elicitation_context_builder"]
    state = _state_for_family("odesys_collector")
    preference_state = {
        "id": "harbor-expansion",
        "name": "Harbor expansion",
        "description": "Balance delivery time against environmental impact.",
        "objectives": [],
        "constraints": {},
    }

    async def fake_block(_messages, *, text_format):
        if text_format is PreferenceUpdateResponse:
            return PreferenceUpdateResponse.model_validate(preference_state)
        return text_format()

    monkeypatch.setattr(builder, "block", fake_block)
    outputs = [output async for output in builder.run(state)]
    context_updates = outputs[0].context_updates

    assert context_updates.preference_state is not None
    context_updates.apply_to(state.context)
    assert state.context.preference_state is not None
    assert state.context.preference_state.id == "harbor-expansion"
    assert state.context.preference_state.name == "Harbor expansion"
    assert state.context.preference_state.objectives == []
    assert state.context.graph_state_message is not None
    assert "harbor-expansion" in state.context.graph_state_message["content"]


@pytest.mark.anyio
async def test_context_tool_continues_responses_turn_with_builder_result(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The model chooses context refresh and receives its result as tool output."""
    caplog.set_level(logging.INFO)
    nodes = {node.name: node for node in _build_configured_nodes()}
    agent = nodes["elicitation_agent"]
    context_tool = nodes["elicitation_context_builder"]
    state = _state_for_family("odesys_collector")
    calls: list[tuple[list[dict[str, Any]], str | None]] = []
    state.context.preference_state = PreferenceState(
        name="Initial model", constraints={"budget": {"value": 100}}
    )
    state.runner_context.arguments = {"reason": "Refresh constraints"}
    expected_receipt = {
        "status": "saved",
        "state_revision": 2,
        "changed_records": [{"id": None, "changed_fields": ["constraints", "name"]}],
        "warnings": [],
    }

    async def fake_builder_run(_state: WorkflowState):
        yield NodeOutput(
            context_updates=WorkflowContext(
                prepared_context={"recent_summary": "The vessel was changed."},
                prepared_context_message_count=2,
                preference_state=PreferenceState(
                    name="Updated model", constraints={"budget": {"value": 120}}
                ),
            )
        )

    async def fake_stream(
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        previous_response_id: str | None = None,
    ):
        calls.append((messages, previous_response_id))
        if previous_response_id is None:
            assert tools is not None
            assert tools[0]["name"] == "elicitation_context_builder"
            yield {
                "type": "tool_call",
                "tool_call": {
                    "id": "call_context",
                    "name": "elicitation_context_builder",
                    "arguments": {},
                },
            }
            yield {
                "type": "llm_response",
                "response": {"response_id": "resp_context"},
            }
            return

        assert previous_response_id == "resp_context"
        assert len(messages) == 1
        assert messages[0]["type"] == "function_call_output"
        assert json.loads(messages[0]["output"]) == expected_receipt
        assert state.context.preference_state is not None
        assert state.context.preference_state.name == "Updated model"
        yield {"type": "token", "text": "Thanks, I have updated context."}
        yield {
            "type": "llm_response",
            "response": {"response_id": "resp_final"},
        }

    monkeypatch.setattr(context_tool, "run", fake_builder_run)
    monkeypatch.setattr(agent, "stream", fake_stream)
    events = [output async for output in agent.run_with_native_tools([], state)]

    assert len(calls) == 2
    assert state.context.prepared_context == {
        "recent_summary": "The vessel was changed."
    }
    assert [output.event["type"] for output in events if output.event] == [
        "agent_status",
        "token",
        "llm_response",
    ]
    assert "Agent elicitation_agent called tool elicitation_context_builder" in caplog.text
    assert "WorkflowState" not in caplog.text
    assert state.history.all_messages()[-2:] == [
        {
            "type": "function_call",
            "call_id": "call_context",
            "name": "elicitation_context_builder",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": "call_context",
            "output": json.dumps(expected_receipt, separators=(",", ":")),
        },
    ]

    async def fake_next_turn_stream(
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,  # noqa: ARG001
        previous_response_id: str | None = None,
    ):
        assert previous_response_id is None
        expected_history = state.history.all_messages()
        assert messages[:len(expected_history)] == expected_history
        yield {"type": "token", "text": "I can see the previous context result."}
        yield {"type": "llm_response", "response": {"response_id": "resp_next"}}

    monkeypatch.setattr(agent, "stream", fake_next_turn_stream)
    _ = [
        output
        async for output in agent.run_with_native_tools(
            state.history.messages(), state
        )
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "outcome", ["saved", "unchanged", "partial", "conversion_error", "exception"]
)
async def test_context_receipt_reports_committed_curve_changes(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """Deliver a minimal receipt after the real builder saves or rejects updates."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    agent = nodes["elicitation_agent"]
    builder = nodes["elicitation_context_builder"]
    state = _state_for_family("odesys_collector")
    points = [{"x": float(index), "y": float(index * 25)} for index in range(5)]
    original_points = points if outcome == "unchanged" else points[:2]
    state.context.preference_state = PreferenceState.model_validate(
        {"id": "project", "objectives": [
            {"id": "plotting-test", "name": "Plotting Test", "curve_points": original_points}
        ]}
    )
    original = state.context.preference_state.model_dump(mode="json")
    original_arguments = {"reason": "interview"}
    state.runner_context.arguments = original_arguments
    requested = {"requested_updates": ["Set plotting-test.curve_points to five confirmed points."]}
    receipts = []

    async def fake_block(messages, *, text_format):
        assert state.runner_context.arguments == requested
        if outcome == "exception":
            raise RuntimeError("Extraction service unavailable")
        if text_format is ProjectContext:
            return ProjectContext(recent_summary="Private project context")
        if text_format is PreferenceUpdateResponse:
            return PreferenceUpdateResponse(
                constraints_json="invalid JSON" if outcome == "conversion_error" else None
            )
        assert text_format is PreferencesUpdateCurvesResponse
        return PreferencesUpdateCurvesResponse(
            objectives=[{"id": "plotting-test", "name": "Plotting Test", "curve_points": points}],
            warnings=["Requested weight was not saved: stakeholder confirmation is missing."]
            if outcome == "partial" else [],
        )

    async def fake_stream(messages, *, tools=None, previous_response_id=None):
        if previous_response_id is None:
            yield {"type": "tool_call", "tool_call": {
                "id": "save_curve", "name": "elicitation_context_builder",
                "arguments": {"arguments": requested},
            }}
            yield {"type": "llm_response", "response": {"response_id": "curve_response"}}
            return
        assert previous_response_id == "curve_response"
        assert len(messages) == 1
        assert messages[0]["type"] == "function_call_output"
        receipt = json.loads(messages[0]["output"])
        receipts.append(receipt)
        assert set(receipt) == {"status", "state_revision", "changed_records", "warnings"}
        assert state.context.preference_state is not None
        if outcome in {"saved", "partial"}:
            assert receipt["status"] == "saved"
            assert receipt["state_revision"] == 2
            assert receipt["changed_records"] == [
                {"id": "plotting-test", "changed_fields": ["curve_points"]}
            ]
            stored = state.context.preference_state.objectives[0].curve_points
            assert stored is not None
            assert [point.model_dump() for point in stored] == points
        else:
            assert receipt["status"] == (
                "unchanged" if outcome == "unchanged" else "failed"
            )
            assert receipt["state_revision"] == 1
            assert receipt["changed_records"] == []
            assert state.context.preference_state.model_dump(mode="json") == original
        assert bool(receipt["warnings"]) == (outcome != "saved")
        if outcome == "partial":
            assert "weight was not saved" in receipt["warnings"][0]
        yield {"type": "llm_response", "response": {"response_id": "finished"}}

    monkeypatch.setattr(builder, "block", fake_block)
    monkeypatch.setattr(agent, "stream", fake_stream)
    _ = [output async for output in agent.run_with_native_tools([], state)]
    assert len(receipts) == 1
    assert json.loads(state.history.all_messages()[-1]["output"]) == receipts[0]
    assert state.runner_context.arguments is original_arguments


@pytest.mark.parametrize(
    "response_model", [PreferenceUpdateResponse, PreferencesUpdateCurvesResponse]
)
def test_context_warning_schema_is_strict(response_model) -> None:
    """Expose unsaved requests through strict extraction schemas, not model state."""
    schema = to_strict_json_schema(response_model)
    assert schema["additionalProperties"] is False
    assert "warnings" in schema["required"]
    assert schema["properties"]["warnings"]["type"] == "array"
    assert schema["properties"]["warnings"]["items"]["type"] == "string"
    update = PreferenceUpdateResponse(warnings=["Not saved"]).to_preference_update(
        PreferencesUpdateCurvesResponse(warnings=["Also not saved"])
    )
    assert "warnings" not in update.model_dump()


def test_receipt_revisions_and_removed_records() -> None:
    """Keep no-op revisions stable and detect committed removals and UI edits."""
    state = _state_for_family("odesys_collector")
    assert build_update_receipt(state, None) == {
        "status": "unchanged", "state_revision": 0,
        "changed_records": [], "warnings": [],
    }
    state.context.preference_state = PreferenceState.model_validate(
        {"id": "project", "objectives": [{"id": "plotting-test", "weight": 1}]}
    )
    created = build_update_receipt(state, None)
    assert created["status"] == "saved"
    assert created["state_revision"] == 1
    before = state.preference_snapshot()
    assert build_update_receipt(state, before)["state_revision"] == 1
    state.context.preference_state.objectives[0].weight = 2
    edited = build_update_receipt(state, before)
    assert edited["state_revision"] == 2
    assert edited["changed_records"] == [
        {"id": "plotting-test", "changed_fields": ["weight"]}
    ]
    before = state.preference_snapshot()
    state.context.preference_state.objectives = []
    removed = build_update_receipt(state, before)
    assert removed["state_revision"] == 3
    assert removed["changed_records"][0]["id"] == "plotting-test"
    assert "weight" in removed["changed_records"][0]["changed_fields"]
    before = state.preference_snapshot()
    assert build_update_receipt(state, before)["status"] == "unchanged"
    assert build_update_receipt(state, before)["state_revision"] == 3


@pytest.mark.anyio
@pytest.mark.parametrize("failed", [False, True])
async def test_solver_context_builder_returns_same_compact_receipt(
    monkeypatch: pytest.MonkeyPatch, failed: bool
) -> None:
    """Solver repair receives a receipt rather than a full workflow snapshot."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    state = _state_for_family("odesys_collector")
    state.context.preference_state = PreferenceState(id="project", name="Original")

    async def fake_builder(tool_state):
        assert tool_state.runner_context.arguments["solver_error"] == "Missing model"
        if failed:
            yield NodeOutput(event={"type": "error", "message": "Not confirmed"})
        else:
            yield NodeOutput(context_updates=WorkflowContext(
                preference_state=PreferenceState(id="project", name="Updated")
            ))

    monkeypatch.setattr(nodes["elicitation_context_builder"], "run", fake_builder)
    solver = nodes["solver_agent"]
    assert isinstance(solver, SolverAgentTool)
    receipt = await solver._execute_repair_tool(
        state, "elicitation_context_builder",
        {"requested_updates": ["Update project name from confirmed evidence."]},
        "Missing model",
    )
    assert set(receipt) == {"status", "state_revision", "changed_records", "warnings"}
    assert receipt["status"] == ("failed" if failed else "saved")
    assert receipt["state_revision"] == (1 if failed else 2)
    assert receipt["changed_records"] == (
        [] if failed else [{"id": "project", "changed_fields": ["name"]}]
    )
    assert receipt["warnings"] == (["Not confirmed"] if failed else [])
    assert state.runner_context.arguments is None


@pytest.mark.anyio
@pytest.mark.parametrize("failure_stage", ["initial", "continuation"])
async def test_model_request_retries_same_input_without_replaying_tool(
    monkeypatch: pytest.MonkeyPatch, failure_stage: str
) -> None:
    """Retry only the failed model request, not already successful tool calls."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    agent = nodes["elicitation_agent"]
    state = _state_for_family("odesys_collector")
    requests = {"initial": [], "continuation": []}
    builder_calls = []

    async def fake_builder(candidate):
        builder_calls.append(candidate.runner_context.arguments)
        yield NodeOutput(context_updates=WorkflowContext(
            preference_state=PreferenceState(id="project", name="Saved once")
        ))

    async def fake_stream(messages, *, tools=None, previous_response_id=None):
        stage = "initial" if previous_response_id is None else "continuation"
        requests[stage].append(json.loads(json.dumps(messages)))
        if stage == failure_stage and len(requests[stage]) == 1:
            yield {"type": "token", "text": "Must not leak"}
            if stage == "initial":
                yield {"type": "tool_call", "tool_call": {
                    "id": "discarded", "name": "elicitation_context_builder",
                    "arguments": {"arguments": {"reason": "save"}},
                }}
            yield {"type": "error", "message": "Transient request failure"}
            return
        if stage == "initial":
            yield {"type": "tool_call", "tool_call": {
                "id": "save", "name": "elicitation_context_builder",
                "arguments": {"arguments": {"reason": "save"}},
            }}
            yield {"type": "llm_response", "response": {"response_id": "saved_response"}}
        else:
            assert previous_response_id == "saved_response"
            assert messages[0]["call_id"] == "save"
            assert json.loads(messages[0]["output"])["status"] == "saved"
            yield {"type": "token", "text": "Saved successfully"}
            yield {"type": "llm_response", "response": {"response_id": "finished"}}

    monkeypatch.setattr(nodes["elicitation_context_builder"], "run", fake_builder)
    monkeypatch.setattr(agent, "stream", fake_stream)
    outputs = [output async for output in agent.run_with_native_tools([], state)]
    assert len(requests[failure_stage]) == 2
    assert requests[failure_stage][0] == requests[failure_stage][1]
    assert builder_calls == [{"reason": "save"}]
    assert len(state.history.all_messages()) == 2
    assert [output.event["text"] for output in outputs
            if output.event and output.event["type"] == "token"] == ["Saved successfully"]


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["agent", "tool"])
@pytest.mark.parametrize("exhausted", [False, True])
async def test_workflow_retries_routed_steps(
    monkeypatch: pytest.MonkeyPatch, kind: str, exhausted: bool
) -> None:
    """The workflow retries both routed agents and tools without leaking attempts."""
    from src.services.agents.registry import build_agent_workflow

    workflow = build_agent_workflow()
    state = _state_for_family("odesys_collector")
    state.history.add_user("Keep this input")
    attempts = []
    step = workflow._nodes[
        "elicitation_agent" if kind == "agent" else "level_1_objective_functions"
    ]

    async def run(candidate):
        assert candidate.history.all_messages() == [
            {"role": "user", "content": "Keep this input"}
        ]
        assert candidate.context.prepared_context is None
        attempts.append(candidate)
        candidate.history.add_system("Do not duplicate this")
        yield NodeOutput(context_updates=WorkflowContext(prepared_context={"saved": True}))
        if exhausted or len(attempts) == 1:
            yield NodeOutput(event={"type": "token", "text": "Discard failed attempt"})
            raise RuntimeError("Transient step failure")
        yield NodeOutput(event={"type": "token", "text": "One successful result"})

    async def caller(candidate):
        if candidate.context.prepared_context is None:
            yield NodeOutput(next_node="level_1_objective_functions")

    monkeypatch.setattr(step, "run", run)
    if kind == "tool":
        monkeypatch.setattr(workflow._nodes["elicitation_agent"], "run", caller)
    events = [event async for event in workflow.run(state)]
    assert len(attempts) == (3 if exhausted else 2)
    assert not any(event.get("text") == "Discard failed attempt" for event in events)
    if exhausted:
        assert events[-1]["type"] == "error"
        assert events[-1]["attempts"] == 3
        assert state.context.prepared_context is None
        assert len(state.history.all_messages()) == 1
    else:
        assert [event["text"] for event in events if event["type"] == "token"] == [
            "One successful result"
        ]
        assert state.context.prepared_context == {"saved": True}
        assert len(state.history.all_messages()) == 2


@pytest.mark.anyio
def test_family_switch_tool_is_omitted_without_configured_transitions() -> None:
    """Agents do not expose family switching when their family has no transitions."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    agent = nodes["elicitation_agent"]
    state = _state_for_family("odesys_collector")

    assert "switch_agent_family" not in [
        tool["name"] for tool in agent.native_tools(state)
    ]


@pytest.mark.anyio
async def test_pfm_native_action_tool_preserves_frontend_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Objective function calls become the existing approval action event."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    agent = nodes["reflective_graph_builder"]
    state = _state_for_family("odesys_collector")

    async def fake_stream(
        _messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        previous_response_id: str | None = None,
    ):
        assert tools is not None
        tool_names = [tool["name"] for tool in tools]
        assert "objective_updated" in tool_names
        if previous_response_id is None:
            yield {
                "type": "tool_call",
                "tool_call": {
                    "id": "call_action",
                    "name": "objective_updated",
                    "arguments": {"payload": {"objective_id": "speed"}},
                },
            }
            yield {"type": "llm_response", "response": {"response_id": "resp_action"}}
            return
        assert previous_response_id == "resp_action"
        yield {"type": "token", "text": "Proposed the objective update."}
        yield {"type": "llm_response", "response": {"response_id": "resp_done"}}

    monkeypatch.setattr(agent, "stream", fake_stream)
    outputs = [
        output
        async for output in agent.run_with_native_tools(
            [],
            state,
            public_actions=("objective_updated",),
        )
    ]

    action_event = next(
        output.event for output in outputs
        if output.event and output.event["type"] == "copilot_action"
    )
    assert action_event["action"] == {
        "type": "objective_updated",
        "payload": {"objective_id": "speed"},
    }
