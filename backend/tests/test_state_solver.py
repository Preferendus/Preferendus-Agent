"""Contract and execution tests for the collected-state solver tool."""

import json
from dataclasses import replace
from typing import Any

import pytest

from src.domain.optimization_problem import (
    CurvePoint,
    DecisionVariable,
    ObjectiveFunction,
    PreferenceCurve,
    PreferenceState,
    StaticVariable,
)
from src.services.agents.registry import _build_configured_nodes
from src.services.agents.solver_agent import SolverAgentTool
from src.services.configuration import (
    NODE_DEFINITIONS,
    ConfiguredToolNodeDefinition,
    load_config,
    parse_node_definitions,
)
from src.services.solver.state_solver import (
    ObjectiveAlias,
    SolverNameMapping,
    SolverParameters,
    VariableAlias,
    naming_gaps,
    prepare_problem,
    solve_problem,
)
from src.services.workflow import (
    ConversationHistory,
    NodeOutput,
    WorkflowContext,
    WorkflowState,
)
from src.utils.latex_to_funciton import ParsedFormula


@pytest.fixture
def problem_state() -> PreferenceState:
    """Use readable names that intentionally differ from formula abbreviations."""
    return PreferenceState(
        decision_variables=[
            DecisionVariable(
                name="Bridge width",
                abbreviation="W",
                minimum=1,
                maximum=3,
            )
        ],
        static_variables=[
            StaticVariable(name="Span length", abbreviation="L", value=2)
        ],
        objective_functions=[
            ObjectiveFunction(name="Cost", function=ParsedFormula(latex="W L"))
        ],
        objectives=[
            PreferenceCurve(
                id="cost-id",
                name="Cost",
                weight=1,
                curve_points=[CurvePoint(x=2, y=100), CurvePoint(x=6, y=0)],
            )
        ],
    )


def test_solver_matches_abbreviations_and_ranks_concrete_rows(
    problem_state: PreferenceState,
) -> None:
    """Resolve symbols, preserve output ids, and print a best-to-worst table."""
    parameters = SolverParameters(n_samples=20, seed=5)
    assert naming_gaps(problem_state) == []
    result = solve_problem(prepare_problem(problem_state), parameters)
    assert len(result.rows) == 20
    assert [row["aggregate"] for row in result.rows] == sorted(
        [row["aggregate"] for row in result.rows],
        reverse=True,
    )
    for row in result.rows:
        assert row["output:cost-id"] == pytest.approx(row["input:W"] * row["input:L"])
        assert row["preference:cost-id"] == pytest.approx(
            100 * (6 - row["output:cost-id"]) / 4
        )
    assert "Cost preference" in result.table()
    assert "Aggregate score" in result.table()
    assert result.rows == solve_problem(prepare_problem(problem_state), parameters).rows
    json.dumps(result.rows, allow_nan=False)


def test_solver_returns_distinct_integer_designs(
    problem_state: PreferenceState,
) -> None:
    """Repeated samples do not occupy multiple ranked result positions."""
    problem_state.decision_variables[0].integer = True
    result = solve_problem(
        prepare_problem(problem_state), SolverParameters(n_samples=20, seed=5)
    )

    assert result.sampled_count == result.feasible_count == 3
    assert len(result.rows) == 3
    assert [row["input:W"] for row in result.rows] == [1, 2, 3]
    assert [row["rank"] for row in result.rows] == [1, 2, 3]


def test_equal_outcomes_do_not_merge_distinct_designs(
    problem_state: PreferenceState,
) -> None:
    """Identify designs by every decision variable, not by their outcomes."""
    problem_state.decision_variables[0].integer = True
    problem_state.decision_variables.append(
        DecisionVariable(name="Height", abbreviation="H", minimum=1, maximum=2, integer=True)
    )
    problem_state.objective_functions[0].function = ParsedFormula(latex="2")
    result = solve_problem(
        prepare_problem(problem_state), SolverParameters(n_samples=100, seed=5)
    )

    designs = {(row["input:W"], row["input:H"]) for row in result.rows}
    assert len(result.rows) == len(designs) == 6
    assert all(row["output:cost-id"] == 2 for row in result.rows)
    assert result.sampled_count == result.feasible_count == 6


@pytest.mark.parametrize(
    "failure",
    [
        "bounds",
        "static",
        "duplicate",
        "formula",
        "symbol",
        "objective",
        "points",
        "point_null",
        "score",
        "point_order",
        "weight",
    ],
)
def test_solver_blocks_incomplete_or_ambiguous_data(
    problem_state: PreferenceState, failure: str
) -> None:
    """Missing data must never be replaced with guessed solver values."""
    curve = problem_state.objectives[0]
    if failure == "bounds":
        problem_state.decision_variables[0].minimum = None
    elif failure == "static":
        problem_state.static_variables[0] = problem_state.static_variables[
            0
        ].model_copy(update={"value": None})
    elif failure == "duplicate":
        problem_state.static_variables[0].abbreviation = "W"
    elif failure == "formula":
        problem_state.objective_functions[0].function = ParsedFormula()
    elif failure == "symbol":
        problem_state.decision_variables[0].abbreviation = "width"
    elif failure == "objective":
        curve.name = "Unknown outcome"
    elif failure == "points":
        curve.curve_points = None
    elif failure == "point_null":
        curve.curve_points = [CurvePoint(), CurvePoint(x=6, y=0)]
    elif failure == "score":
        curve.curve_points = [CurvePoint(x=2, y=101), CurvePoint(x=6, y=0)]
    elif failure == "point_order":
        curve.curve_points = [CurvePoint(x=6, y=0), CurvePoint(x=2, y=100)]
    elif failure == "weight":
        curve.weight = 0.5
    with pytest.raises(ValueError):
        prepare_problem(problem_state)


def test_naming_repair_is_validated_without_mutating_state(
    problem_state: PreferenceState,
) -> None:
    """Use existing entries for aliases while preserving the stakeholder snapshot."""
    problem_state.decision_variables[0].abbreviation = "width"
    problem_state.objective_functions[0].name = "Construction expense"
    mapping = SolverNameMapping(
        variables=[VariableAlias(symbol="W", abbreviation="width")],
        objectives=[
            ObjectiveAlias(function_name="Construction expense", curve_id="cost-id")
        ],
    )
    result = solve_problem(
        prepare_problem(problem_state, mapping), SolverParameters(n_samples=3)
    )
    assert len(result.rows) == 3
    assert "input:width" in result.rows[0]
    assert problem_state.objective_functions[0].name == "Construction expense"
    assert problem_state.decision_variables[0].abbreviation == "width"
    mapping.variables[0].abbreviation = "invented"
    with pytest.raises(ValueError, match="existing"):
        prepare_problem(problem_state, mapping)


def test_constraints_filter_the_population(problem_state: PreferenceState) -> None:
    """The class applies recorded objective limits and handles no retained designs."""
    problem_state.constraints = {
        "budget": {"objective": "Cost", "operator": "<=", "value": "4"},
    }
    problem_state.objective_functions[0].applicable_constraints = ["budget"]
    result = solve_problem(prepare_problem(problem_state))
    assert 0 < result.feasible_count < result.sampled_count
    assert all(row["output:cost-id"] <= 4 for row in result.rows)
    problem_state.constraints["budget"]["value"] = 0
    result = solve_problem(prepare_problem(problem_state))
    assert result.rows == []
    assert result.feasible_count == 0
    assert "No feasible designs" in result.table()


def test_curve_range_filters_the_population(problem_state: PreferenceState) -> None:
    """Retain only designs covered by the supplied preference points."""
    problem_state.objectives[0].curve_points = [
        CurvePoint(x=3, y=100),
        CurvePoint(x=4, y=0),
    ]
    result = solve_problem(prepare_problem(problem_state))
    assert 0 < len(result.rows) < result.sampled_count
    assert all(3 <= row["output:cost-id"] <= 4 for row in result.rows)
    assert all(0 <= row["preference:cost-id"] <= 100 for row in result.rows)


def test_constraint_only_objective_is_evaluated(problem_state: PreferenceState) -> None:
    """A restriction may target a performance function without a preference curve."""
    problem_state.objective_functions.append(
        ObjectiveFunction(name="Demand", function=ParsedFormula(latex="2 W"))
    )
    problem_state.constraints = {
        "demand_limit": {"objective": "Demand", "operator": "<=", "value": 4}
    }
    result = solve_problem(prepare_problem(problem_state))

    assert 0 < result.feasible_count < result.sampled_count
    assert all(row["input:W"] <= 2 for row in result.rows)


def test_constraint_uses_resolved_objective_name(
    problem_state: PreferenceState,
) -> None:
    """Objective aliases update executable references on the private state copy."""
    problem_state.objective_functions[0].name = "Construction expense"
    problem_state.constraints = {
        "budget": {"objective": "Construction expense", "operator": "<=", "value": 4}
    }
    mapping = SolverNameMapping(
        objectives=[
            ObjectiveAlias(function_name="Construction expense", curve_id="cost-id")
        ]
    )
    result = solve_problem(prepare_problem(problem_state, mapping))

    assert 0 < result.feasible_count < result.sampled_count
    assert all(row["output:cost-id"] <= 4 for row in result.rows)
    assert problem_state.constraints["budget"]["objective"] == "Construction expense"


def test_constant_function_broadcasts_and_ties(problem_state: PreferenceState) -> None:
    """Constant performance functions produce one value per design and tied ranks."""
    problem_state.objective_functions[0].function = ParsedFormula(latex="2")
    result = solve_problem(
        prepare_problem(problem_state), SolverParameters(n_samples=3)
    )
    assert [row["output:cost-id"] for row in result.rows] == [2, 2, 2]
    assert [row["aggregate"] for row in result.rows] == [50, 50, 50]


@pytest.mark.parametrize("value", [0, 1, 100001, True, "100"])
def test_solver_sample_budget_is_bounded(value: Any) -> None:
    """Reject requests that are unbounded or not explicit integer budgets."""
    with pytest.raises(ValueError):
        SolverParameters(n_samples=value)


@pytest.mark.anyio
@pytest.mark.parametrize("repair", [False, True])
async def test_solver_tool_executes_and_prints(
    problem_state: PreferenceState,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    repair: bool,
) -> None:
    """Call the LLM only for a mismatch and emit concrete, sorted solver results."""
    agent = {node.name: node for node in _build_configured_nodes()}["solver_agent"]
    calls = []
    problem_state.constraints = {
        "budget": {"objective": "Cost", "operator": "<=", "value": 4}
    }
    if repair:
        problem_state.decision_variables[0].abbreviation = "width"

    async def fake_block(messages: Any, **kwargs: Any) -> SolverNameMapping:
        calls.append(messages)
        assert kwargs["text_format"] is SolverNameMapping
        return SolverNameMapping(
            variables=[VariableAlias(symbol="W", abbreviation="width")]
        )

    monkeypatch.setattr(agent, "block", fake_block)
    state = WorkflowState(
        history=ConversationHistory(),
        context=WorkflowContext(preference_state=problem_state),
    )
    state.runner_context.arguments = {"n_samples": 5}
    outputs = [output async for output in agent.run(state)]
    assert len(calls) == int(repair)
    event = outputs[0].event
    assert event is not None
    assert event["type"] == "solver_result"
    assert 0 < len(event["result"]["rows"]) < 1000
    assert event["result"]["constraints_applied"] is True
    assert all(row["output:cost-id"] <= 4 for row in event["result"]["rows"])
    assert "Aggregate score" in capsys.readouterr().out
    assert "solver_agent result" in state.history.all_messages()[-1]["content"]


@pytest.mark.anyio
async def test_solver_tool_selects_distinct_best_designs(
    problem_state: PreferenceState,
) -> None:
    """Return ranked candidates with objective winners marked in the same list."""
    problem_state.decision_variables[0].integer = True
    problem_state.decision_variables[0].maximum = 12
    problem_state.objectives[0].curve_points = [
        CurvePoint(x=2, y=100), CurvePoint(x=24, y=0)
    ]
    problem_state.objectives[0].weight = 0.75
    problem_state.objective_functions.append(
        ObjectiveFunction(name="Capacity", function=ParsedFormula(latex="W"))
    )
    problem_state.objectives.append(
        PreferenceCurve(
            id="capacity-id",
            name="Capacity",
            weight=0.25,
            curve_points=[CurvePoint(x=1, y=0), CurvePoint(x=12, y=100)],
        )
    )
    agent = {node.name: node for node in _build_configured_nodes()}["solver_agent"]
    state = WorkflowState(
        history=ConversationHistory(),
        context=WorkflowContext(preference_state=problem_state),
    )

    outputs = [output async for output in agent.run(state)]
    event = outputs[-1].event
    assert event is not None
    result = event["result"]
    assert len(result["rows"]) == 12
    assert result["sampled_count"] == result["feasible_count"] == 12
    assert "distinct_sampled_count" not in result
    message = state.history.all_messages()[-1]["content"]
    selected = json.loads(message[message.index("{") :])
    expected = SolverAgentTool._rank_combined_best_rows(
        result["rows"][:3],
        {"Cost": result["rows"][0], "Capacity": result["rows"][-1]},
        {"preference:cost-id": 0.75, "preference:capacity-id": 0.25},
    )
    assert selected["best_rows"] == expected
    assert "best_per_objective" not in selected
    assert len({row["input:W"] for row in selected["best_rows"][:3]}) == 3
    for objective in ("Cost", "Capacity"):
        winner = next(
            row
            for row in selected["best_rows"]
            if objective in row["selected_for_objectives"]
        )
        assert winner == next(
            row for row in expected if objective in row["selected_for_objectives"]
        )


@pytest.mark.anyio
async def test_solver_tool_is_callable_from_interviewer(
    problem_state: PreferenceState,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Route through the real workflow and return to the calling interviewer."""
    from src.services.agents.registry import build_agent_workflow

    workflow = build_agent_workflow()
    interviewer = workflow._nodes["elicitation_agent"]
    calls = []

    async def fake_stream(messages: Any, **kwargs: Any):
        calls.append(messages)
        if len(calls) == 1:
            assert "solver_agent" in [tool["name"] for tool in kwargs["tools"]]
            yield {
                "type": "tool_call",
                "tool_call": {
                    "id": "call_solver",
                    "name": "solver_agent",
                    "arguments": {"arguments": {"n_samples": 4}},
                },
            }
        else:
            assert any(
                "solver_agent result" in message.get("content", "")
                for message in messages
            )
            yield {"type": "token", "text": "Computed ranked sampled designs."}
        yield {"type": "llm_response", "response": {"response_id": "response_solver"}}

    monkeypatch.setattr(interviewer, "stream", fake_stream)
    state = WorkflowState(
        history=ConversationHistory(),
        context=WorkflowContext(
            preference_state=problem_state, active_family="odesys_collector"
        ),
    )
    events = [event async for event in workflow.run(state)]
    result = next(
        event["result"] for event in events if event["type"] == "solver_result"
    )
    assert len(result["rows"]) == 1000
    assert result["constraints_applied"] is False
    assert len(calls) == 2
    assert "Aggregate score" in capsys.readouterr().out


def test_solver_refuses_unresolved_aliases(problem_state: PreferenceState) -> None:
    """A resolver reporting uncertainty must not permit numerical execution."""
    with pytest.raises(ValueError, match="Unresolved"):
        prepare_problem(
            problem_state, SolverNameMapping(unresolved=["Ambiguous width"])
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "configured_tools",
    [
        ("level_1_objective_functions", "elicitation_context_builder"),
        ("level_1_objective_functions",),
        ("elicitation_context_builder",),
        (),
    ],
)
async def test_solver_repair_tools_follow_config(
    configured_tools: tuple[str, ...],
) -> None:
    """YAML controls exposure and dispatch independently of tool order."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    agent = nodes["solver_agent"]
    assert isinstance(agent, SolverAgentTool)
    config = load_config()
    config["nodes"]["solver_agent"]["tools"] = list(configured_tools)
    definition = parse_node_definitions(config)["solver_agent"]
    assert isinstance(definition, ConfiguredToolNodeDefinition)
    agent.definition = definition
    state = WorkflowState(history=ConversationHistory())

    assert agent.definition.tools == configured_tools
    assert agent.linked_routes(state) == configured_tools
    tools = agent.native_tools(state)
    assert tuple(tool["name"] for tool in tools) == configured_tools
    for tool in tools:
        arguments = tool["parameters"]["properties"]["arguments"]
        if tool["name"] == "elicitation_context_builder":
            assert arguments["required"] == ["requested_updates"]
        else:
            assert "requested_updates" not in arguments.get("properties", {})
    for disabled in {
        "elicitation_context_builder",
        "level_1_objective_functions",
    } - set(configured_tools):
        result = await agent._execute_repair_tool(state, disabled, {}, "Failure")
        assert result == {
            "ok": False,
            "error": f"Unavailable solver repair tool: {disabled}",
        }
    assert state.history.all_messages() == []


@pytest.mark.parametrize("tool_name", ["missing_tool", "elicitation_agent"])
def test_solver_repair_tool_config_is_validated(
    monkeypatch: pytest.MonkeyPatch,
    tool_name: str,
) -> None:
    """Tool nodes reject missing links and links to non-tool nodes at startup."""
    monkeypatch.setitem(
        NODE_DEFINITIONS,
        "solver_agent",
        replace(NODE_DEFINITIONS["solver_agent"], tools=(tool_name,)),
    )
    with pytest.raises(ValueError, match="missing or non-tool"):
        _build_configured_nodes()


@pytest.mark.anyio
async def test_solver_repairs_state_and_retries(
    problem_state: PreferenceState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass the exact failure to repair tools and retry the updated stored model."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    agent = nodes["solver_agent"]
    problem_state.decision_variables[0].minimum = None
    state = WorkflowState(
        history=ConversationHistory(),
        context=WorkflowContext(preference_state=problem_state),
    )
    original_arguments = {"reason": "optimize"}
    state.runner_context.arguments = original_arguments
    calls = []

    async def fake_stream(messages, **kwargs):
        request = json.loads(messages[-1]["content"].split("\n", 1)[1])
        assert "W minimum" in request["error"]
        assert request["preference_state"]["decision_variables"][0]["minimum"] is None
        assert {tool["name"] for tool in kwargs["tools"]} == {
            "elicitation_context_builder",
            "level_1_objective_functions",
        }
        yield {
            "type": "tool_call",
            "tool_call": {
                "id": "repair_bounds",
                "name": "elicitation_context_builder",
                "arguments": {
                    "arguments": {
                        "requested_updates": [
                            "decision_variables[abbreviation=W].minimum: restore 1 from confirmed interview bounds."
                        ]
                    }
                },
            },
        }
        yield {"type": "llm_response", "response": {"response_id": "repair_response"}}

    async def fake_builder(tool_state):
        calls.append(tool_state.runner_context.arguments)
        repaired = problem_state.model_copy(deep=True)
        repaired.decision_variables[0].minimum = 1
        yield NodeOutput(context_updates=WorkflowContext(preference_state=repaired))

    monkeypatch.setattr(agent, "stream", fake_stream)
    monkeypatch.setattr(nodes["elicitation_context_builder"], "run", fake_builder)
    outputs = [output async for output in agent.run(state)]

    assert len(calls) == 1
    assert "W minimum" in calls[0]["solver_error"]
    assert state.runner_context.arguments is original_arguments
    assert state.context.preference_state is not None
    assert state.context.preference_state.decision_variables[0].minimum == 1
    assert outputs[-1].event is not None
    assert outputs[-1].event["type"] == "solver_result"
    assert not any(
        output.event and output.event["type"] == "error" for output in outputs
    )


@pytest.mark.anyio
async def test_solver_stops_without_a_state_repair(
    problem_state: PreferenceState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not repeat numerical execution if no justified correction is possible."""
    agent = {node.name: node for node in _build_configured_nodes()}["solver_agent"]
    problem_state.decision_variables[0].minimum = None
    state = WorkflowState(
        history=ConversationHistory(),
        context=WorkflowContext(preference_state=problem_state),
    )
    calls = []

    async def fake_stream(messages, **kwargs):
        calls.append(messages)
        yield {
            "type": "token",
            "text": "The lower bound needs stakeholder clarification.",
        }
        yield {"type": "llm_response", "response": {"response_id": "no_repair"}}

    monkeypatch.setattr(agent, "stream", fake_stream)
    outputs = [output async for output in agent.run(state)]

    assert len(calls) == 1
    assert outputs[-1].event is not None
    assert outputs[-1].event["type"] == "error"
    assert "W minimum" in outputs[-1].event["message"]
    assert "did not produce a new preference state" in outputs[-1].event["message"]


@pytest.mark.anyio
async def test_solver_applies_formula_proposal_before_retry(
    problem_state: PreferenceState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A formula proposal must pass through context building before execution."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    agent = nodes["solver_agent"]
    problem_state.objective_functions[0].function = ParsedFormula(latex="Z L")
    state = WorkflowState(
        history=ConversationHistory(),
        context=WorkflowContext(preference_state=problem_state),
    )
    original_arguments = {"reason": "optimize"}
    state.runner_context.arguments = original_arguments
    stages = []

    async def fake_mapping(messages, **kwargs):
        return SolverNameMapping(unresolved=["Z is not a declared width input."])

    async def fake_stream(messages, **kwargs):
        request = json.loads(messages[-1]["content"].split("\n", 1)[1])
        assert "Unresolved names" in request["error"]
        if not stages:
            name = "level_1_objective_functions"
            arguments = {"outcome": "Cost", "validation_error": request["error"]}
        else:
            assert stages == ["formula"]
            assert (
                kwargs["previous_response_id"] == "response_level_1_objective_functions"
            )
            tool_result = json.loads(messages[0]["output"])
            assert tool_result["ok"] is True
            assert (
                "specialist formula proposal" in tool_result["messages"][0]["content"]
            )
            assert (
                request["preference_state"]["objective_functions"][0]["function"][
                    "latex"
                ]
                == "Z L"
            )
            name = "elicitation_context_builder"
            arguments = {
                "requested_updates": [
                    "objective_functions[name=Cost].function: apply specialist W * L proposal using the confirmed W and L inputs."
                ]
            }
        yield {
            "type": "tool_call",
            "tool_call": {
                "id": f"call_{name}",
                "name": name,
                "arguments": {"arguments": arguments},
            },
        }
        yield {"type": "llm_response", "response": {"response_id": f"response_{name}"}}

    async def fake_formula(tool_state):
        assert tool_state.runner_context.arguments["outcome"] == "Cost"
        assert "Unresolved names" in tool_state.runner_context.arguments["solver_error"]
        stages.append("formula")
        tool_state.history.add_system("specialist formula proposal: W * L")
        yield NodeOutput()

    async def fake_builder(tool_state):
        assert stages == ["formula"]
        assert "W * L" in tool_state.runner_context.arguments["requested_updates"][0]
        stages.append("context")
        repaired = problem_state.model_copy(deep=True)
        repaired.objective_functions[0].function = ParsedFormula(latex="W * L")
        yield NodeOutput(context_updates=WorkflowContext(preference_state=repaired))

    monkeypatch.setattr(agent, "block", fake_mapping)
    monkeypatch.setattr(agent, "stream", fake_stream)
    monkeypatch.setattr(nodes["level_1_objective_functions"], "run", fake_formula)
    monkeypatch.setattr(nodes["elicitation_context_builder"], "run", fake_builder)
    outputs = [output async for output in agent.run(state)]

    assert stages == ["formula", "context"]
    assert state.runner_context.arguments is original_arguments
    assert outputs[-1].event is not None
    assert outputs[-1].event["type"] == "solver_result"


@pytest.mark.anyio
async def test_solver_limits_repair_attempts(
    problem_state: PreferenceState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing but still-invalid repairs cannot create an unbounded retry loop."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    agent = nodes["solver_agent"]
    problem_state.decision_variables[0].minimum = 4
    state = WorkflowState(
        history=ConversationHistory(),
        context=WorkflowContext(preference_state=problem_state),
    )
    repairs = []

    async def fake_stream(messages, **kwargs):
        yield {
            "type": "tool_call",
            "tool_call": {
                "id": f"repair_{len(repairs)}",
                "name": "elicitation_context_builder",
                "arguments": {
                    "arguments": {
                        "requested_updates": [
                            "Update W minimum using supplied evidence."
                        ]
                    }
                },
            },
        }
        yield {
            "type": "llm_response",
            "response": {"response_id": f"response_{len(repairs)}"},
        }

    async def fake_builder(tool_state):
        assert tool_state.context.preference_state is not None
        repaired = tool_state.context.preference_state.model_copy(deep=True)
        assert repaired.decision_variables[0].minimum is not None
        repaired.decision_variables[0].minimum += 1
        repairs.append(repaired)
        yield NodeOutput(context_updates=WorkflowContext(preference_state=repaired))

    monkeypatch.setattr(agent, "stream", fake_stream)
    monkeypatch.setattr(nodes["elicitation_context_builder"], "run", fake_builder)
    outputs = [output async for output in agent.run(state)]

    assert len(repairs) == 3
    assert outputs[-1].event is not None
    assert "Repair limit reached after 4 solve attempts" in outputs[-1].event["message"]
    failures = [
        message
        for message in state.history.all_messages()
        if message.get("content", "").startswith("solver_agent execution error:")
    ]
    assert len(failures) == 4


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["missing_updates", "exception", "error_event"])
async def test_solver_returns_repair_tool_errors_to_model(
    problem_state: PreferenceState,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Correct failed repair requests using function output feedback before retrying."""
    nodes = {node.name: node for node in _build_configured_nodes()}
    agent = nodes["solver_agent"]
    problem_state.decision_variables[0].minimum = None
    state = WorkflowState(
        history=ConversationHistory(),
        context=WorkflowContext(preference_state=problem_state),
    )
    requests = []

    async def fake_stream(messages, **kwargs):
        if requests:
            feedback = json.loads(messages[0]["output"])
            if failure == "missing_updates":
                assert feedback["ok"] is False
                assert feedback["error"]
            else:
                assert feedback["status"] == "failed"
                assert feedback["warnings"]
                assert feedback["changed_records"] == []
        requests.append(messages)
        arguments = (
            {}
            if failure == "missing_updates" and len(requests) == 1
            else {
                "requested_updates": [
                    "decision_variables[W].minimum: restore the confirmed value 1."
                ]
            }
        )
        yield {
            "type": "tool_call",
            "tool_call": {
                "id": f"repair_{len(requests)}",
                "name": "elicitation_context_builder",
                "arguments": {"arguments": arguments},
            },
        }
        yield {
            "type": "llm_response",
            "response": {"response_id": f"response_{len(requests)}"},
        }

    async def fake_builder(tool_state):
        if len(requests) == 1:
            if failure == "exception":
                raise ValueError("The requested correction needs better evidence.")
            yield NodeOutput(
                event={"type": "error", "message": "Unable to apply that correction."}
            )
            return
        repaired = problem_state.model_copy(deep=True)
        repaired.decision_variables[0].minimum = 1
        yield NodeOutput(context_updates=WorkflowContext(preference_state=repaired))

    monkeypatch.setattr(agent, "stream", fake_stream)
    monkeypatch.setattr(nodes["elicitation_context_builder"], "run", fake_builder)
    outputs = [output async for output in agent.run(state)]

    assert len(requests) == 2
    assert outputs[-1].event is not None
    assert outputs[-1].event["type"] == "solver_result"
