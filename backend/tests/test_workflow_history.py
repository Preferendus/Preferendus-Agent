"""Tests for agent-selected conversation history views."""

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

import src.services.workflow.runner as runner_module
from src.domain.optimization_problem import PreferenceState
from src.services.agents.configured import ConfiguredNodeAgent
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
from src.services.workflow.runner import run_step_with_retries

NodeDefinition = ConfiguredAgentNodeDefinition | ConfiguredToolNodeDefinition
NodeHandler = Callable[[WorkflowState], AsyncIterator[NodeOutput]]


class StubConfiguredNodeAgent(ConfiguredNodeAgent[Any]):
    """Configured workflow node that delegates to a test handler."""

    def __init__(self, definition: NodeDefinition, handler: NodeHandler) -> None:
        """Initialize a test node with its configured definition and handler."""
        super().__init__(definition)
        self.handler = handler

    async def run(self, state: WorkflowState) -> AsyncIterator[NodeOutput]:
        """Yield the outputs produced by the configured test handler."""
        async for output in self.handler(state):
            yield output


def _make_node(
    name: str,
    handler: NodeHandler,
    *,
    kind: str = "agent",
) -> StubConfiguredNodeAgent:
    """Create a configured test agent or tool node."""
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
    """Set up a workflow family and return its initial state."""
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
@pytest.mark.parametrize("failure", ["exception", "error"])
async def test_step_retries_original_input_without_partial_state(failure: str) -> None:
    """Failed attempts cannot leak state, history, tokens, or widget actions."""
    state = WorkflowState(
        history=ConversationHistory(),
        context=WorkflowContext(preference_state=PreferenceState(name="Original")),
    )
    state.history.add_user("Original input")
    state.runner_context.arguments = {"requested_updates": ["original"]}
    attempts = []

    async def run(candidate):
        assert candidate.history.all_messages() == [
            {"role": "user", "content": "Original input"}
        ]
        assert candidate.context.preference_state.name == "Original"
        assert candidate.runner_context.arguments == {"requested_updates": ["original"]}
        attempts.append(candidate)
        candidate.history.add_system("Attempt result")
        candidate.context.preference_state.name = "Changed"
        candidate.runner_context.arguments["requested_updates"].append("mutation")
        yield NodeOutput(event={"type": "token", "text": "Only once"})
        if len(attempts) < 3:
            if failure == "exception":
                raise RuntimeError("Transient failure")
            yield NodeOutput(event={"type": "error", "message": "Transient failure"})

    outputs = await run_step_with_retries(run, state, label="test-step")
    assert len(attempts) == 3
    assert [output.event for output in outputs] == [{"type": "token", "text": "Only once"}]
    assert state.context.preference_state is not None
    assert state.context.preference_state.name == "Changed"
    assert len(state.history.all_messages()) == 2
    assert state.runner_context.arguments["requested_updates"] == ["original", "mutation"]


@pytest.mark.anyio
async def test_step_reports_error_after_bounded_retries() -> None:
    """Exhausted attempts retain the original state and expose one terminal error."""
    state = WorkflowState(history=ConversationHistory())
    attempts = []

    async def run(candidate):
        attempts.append(candidate)
        candidate.history.add_system("Must be discarded")
        yield NodeOutput(context_updates=WorkflowContext(prepared_context={"partial": True}))
        yield NodeOutput(event={"type": "error", "message": "Still failing"})

    outputs = await run_step_with_retries(run, state, label="test-step")
    assert len(attempts) == 3
    assert len(outputs) == 1
    assert outputs[0].event == {
        "type": "error", "message": "Still failing", "node": "test-step",
        "attempts": 3, "retry_exhausted": True,
    }
    assert state.context.prepared_context is None
    assert state.history.all_messages() == []


@pytest.mark.anyio
async def test_repeated_call_including_primary_routes_to_primary_agent(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The primary node participates in patterns that route back to it."""
    primary_calls = 0
    tool_calls = 0

    async def primary(state: WorkflowState):
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls <= 2:
            yield NodeOutput(
                next_node="context_tool",
                runner_context_updates=WorkflowRunnerContext(
                    arguments={"outcome": "comfort"}
                ),
            )
            return
        assert any(
            "repeated internal workflow call pattern" in message["content"]
            for message in state.history.all_messages()
            if message["role"] == "system"
        )
        yield NodeOutput(event={"type": "token", "text": "Recovered."})

    async def context_tool(_state: WorkflowState):
        nonlocal tool_calls
        tool_calls += 1
        yield NodeOutput()

    primary_node = _make_node("interviewer", primary)
    tool_node = _make_node("context_tool", context_tool, kind="tool")
    state = _configure_family(
        monkeypatch, (primary_node, tool_node), primary_node="interviewer"
    )
    workflow = AgentWorkflow()
    workflow.register_agent(primary_node)
    workflow.register_agent(tool_node)

    events = [event async for event in workflow.run(state)]

    assert tool_calls == 1
    assert primary_calls == 3
    assert events[-1] == {"type": "token", "text": "Recovered."}
    assert "interviewer -> context_tool" in caplog.text
    assert state.runner_context.arguments is None
    assert state.runner_context.tool_return_stack == ()


@pytest.mark.anyio
async def test_repeated_worker_route_is_detected_with_distinct_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Different calls to the same worker remain valid distinct operations."""
    primary_calls = 0
    tool_arguments: list[dict[str, Any] | None] = []

    async def primary(_state: WorkflowState):
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls <= 2:
            yield NodeOutput(
                next_node="context_tool",
                runner_context_updates=WorkflowRunnerContext(
                    arguments={"outcome": f"objective_{primary_calls}"}
                ),
            )
            return
        yield NodeOutput(event={"type": "token", "text": "Completed."})

    async def context_tool(state: WorkflowState):
        tool_arguments.append(state.runner_context.arguments)
        yield NodeOutput()

    primary_node = _make_node("interviewer", primary)
    tool_node = _make_node("context_tool", context_tool, kind="tool")
    state = _configure_family(
        monkeypatch, (primary_node, tool_node), primary_node="interviewer"
    )
    workflow = AgentWorkflow()
    workflow.register_agent(primary_node)
    workflow.register_agent(tool_node)

    events = [event async for event in workflow.run(state)]

    assert tool_arguments == [{"outcome": "objective_1"}]
    assert primary_calls == 3
    assert events[-1] == {"type": "token", "text": "Completed."}


@pytest.mark.anyio
async def test_sliding_window_detects_pattern_across_primary_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated worker suffixes are detected across calls to the primary agent."""
    primary_calls = 0
    graph_calls = 0
    summary_calls = 0
    level1_calls = 0

    async def primary(state: WorkflowState):
        nonlocal primary_calls
        primary_calls += 1
        if primary_calls == 1:
            yield NodeOutput(next_node="graph")
            return
        if primary_calls == 2:
            yield NodeOutput(next_node="summary")
            return
        if primary_calls == 3:
            yield NodeOutput(next_node="summary")
            return
        assert any(
            "repeated internal workflow call pattern" in message["content"]
            for message in state.history.all_messages()
            if message["role"] == "system"
        )
        yield NodeOutput(event={"type": "token", "text": "Recovered."})

    async def graph(_state: WorkflowState):
        nonlocal graph_calls
        graph_calls += 1
        yield NodeOutput(next_node="interviewer")

    async def summary(_state: WorkflowState):
        nonlocal summary_calls
        summary_calls += 1
        yield NodeOutput(next_node="level1")

    async def level1(_state: WorkflowState):
        nonlocal level1_calls
        level1_calls += 1
        yield NodeOutput(next_node="summary")

    nodes = (
        _make_node("interviewer", primary),
        _make_node("graph", graph),
        _make_node("summary", summary),
        _make_node("level1", level1),
    )
    state = _configure_family(monkeypatch, nodes, primary_node="interviewer")
    workflow = AgentWorkflow(pattern_window=8)
    for node in nodes:
        workflow.register_agent(node)

    events = [event async for event in workflow.run(state)]

    assert (primary_calls, graph_calls, summary_calls, level1_calls) == (4, 1, 4, 2)
    assert events[-1] == {"type": "token", "text": "Recovered."}


@pytest.mark.anyio
async def test_exhausted_inner_step_does_not_restart_parent() -> None:
    """Nested retries stop at the failing boundary rather than multiplying attempts."""
    state = WorkflowState(history=ConversationHistory())
    attempts = []

    async def inner(candidate):
        attempts.append(candidate)
        yield NodeOutput(event={"type": "error", "message": "Persistent failure"})

    async def outer(candidate):
        outputs = await run_step_with_retries(inner, candidate, label="inner")
        for output in outputs:
            yield output

    outputs = await run_step_with_retries(outer, state, label="outer")
    assert len(attempts) == 3
    assert outputs[0].event is not None
    assert outputs[0].event["retry_exhausted"] is True
    assert outputs[0].event["node"] == "inner"
    assert outputs[0].event["attempts"] == 3


@pytest.mark.anyio
async def test_retry_does_not_swallow_cancellation() -> None:
    """Cancellation stops immediately and closes the attempt without committing."""
    state = WorkflowState(history=ConversationHistory())
    attempts = []
    closed = []

    async def run(candidate):
        attempts.append(candidate)
        try:
            candidate.history.add_system("Discard this")
            yield NodeOutput(event={"type": "token", "text": "Discard this"})
            raise asyncio.CancelledError
        finally:
            closed.append(True)

    with pytest.raises(asyncio.CancelledError):
        await run_step_with_retries(run, state, label="cancelled")
    assert len(attempts) == 1
    assert closed == [True]
    assert state.history.all_messages() == []


def test_history_adds_role_specific_messages_without_trimming_storage() -> None:
    """Adding messages preserves the full history regardless of the view limit."""
    history = ConversationHistory(max_messages=2)
    history.add_system("system")
    history.add_user("user")
    history.add_assistant("assistant")

    assert history.all_messages() == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
        {"role": "assistant", "content": "assistant"},
    ]
    assert [message["content"] for message in history.messages("trimmed")] == [
        "user",
        "assistant",
    ]


def test_history_all_and_trimmed_views_are_selected_at_call_time() -> None:
    """Agents can request all retained messages or a smaller recent window."""
    history = ConversationHistory(max_messages=5)
    for index in range(4):
        history.add_user(str(index))

    assert [message["content"] for message in history.messages("all")] == [
        "0",
        "1",
        "2",
        "3",
    ]
    assert [
        message["content"] for message in history.trimmed_messages(max_messages=2)
    ] == ["2", "3"]


def test_history_rejects_invalid_limits() -> None:
    """History and view limits must be positive."""
    with pytest.raises(ValueError):
        ConversationHistory(max_messages=0)

    with pytest.raises(ValueError):
        ConversationHistory().trimmed_messages(max_messages=0)


def test_history_tracks_all_messages_and_trims_only_the_requested_view() -> None:
    """The stored history stays complete while its trimmed view respects the limit."""
    history = ConversationHistory(max_messages=2)

    for index in range(5):
        history.add_user(str(index))

    assert history.total_message_count == 5
    assert [message["content"] for message in history.all_messages()] == [
        "0", "1", "2", "3", "4"
    ]
    assert [message["content"] for message in history.messages("trimmed")] == [
        "3", "4"
    ]


def test_tool_call_and_output_are_ordered_history_items() -> None:
    """Responses tool calls and results are retained as paired API items."""
    history = ConversationHistory(max_messages=5)
    history.add_user("What changed?")
    history.add_tool_interaction(
        call_id="call_1",
        name="capability_context_builder",
        arguments={"arguments": {"reason": "new information"}},
        output='{"summary":"The vessel changed."}',
    )
    history.add_assistant("The vessel changed.")

    assert history.all_messages() == [
        {"role": "user", "content": "What changed?"},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "capability_context_builder",
            "arguments": '{"arguments":{"reason":"new information"}}',
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": '{"summary":"The vessel changed."}',
        },
        {"role": "assistant", "content": "The vessel changed."},
    ]
    assert history.total_message_count == 4


def test_trimmed_view_keeps_tool_calls_and_outputs_together() -> None:
    """A trimmed view widens at its boundary rather than splitting a tool pair."""
    history = ConversationHistory(max_messages=3)
    history.add_user("First question")
    history.add_tool_interaction(
        call_id="call_1",
        name="capability_context_builder",
        arguments={},
        output="Context result",
    )
    history.add_assistant("First answer")
    history.add_user("Second question")

    assert len(history) == 5
    retained = history.messages("trimmed")
    assert [message.get("content") for message in retained[-2:]] == [
        "First answer", "Second question"
    ]
    assert [message.get("type") for message in retained[:2]] == [
        "function_call", "function_call_output"
    ]
    assert history.total_message_count == 5


def test_trimmed_history_steps_back_to_include_tool_call() -> None:
    """A narrow recent view includes the call when its output is at the boundary."""
    history = ConversationHistory(max_messages=4)
    history.add_tool_interaction(
        call_id="call_1",
        name="capability_context_builder",
        arguments={},
        output="Context result",
    )

    trimmed = history.trimmed_messages(max_messages=1)
    assert [message["type"] for message in trimmed] == [
        "function_call", "function_call_output"
    ]
