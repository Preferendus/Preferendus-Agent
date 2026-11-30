"""Small async workflow runner for routing between application agents."""

from src.services.configuration.models import ConfiguredFamilyDefinition
import typing
import json
import logging
from collections import deque
from collections.abc import AsyncIterator, Callable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from src.services.configuration import FAMILY_DEFINITIONS, NODE_DEFINITIONS

from .history import ConversationHistory, Message

if TYPE_CHECKING:
    from src.domain.optimization_problem import PreferenceState
    from src.services.agents.configured import ConfiguredNodeAgent

AgentEvent = dict[str, Any]
NodeKind = Literal["agent", "tool"]


logger: logging.Logger = logging.getLogger(__name__)

CallSignature = str


def _repeated_suffix_pattern(
    calls: list[CallSignature], candidate: CallSignature
) -> tuple[CallSignature, ...] | None:
    """Return a repeated trailing call pattern, if one is present."""
    recent_calls: list[CallSignature] = [*calls, candidate]
    for pattern_length in range(1, len(recent_calls) // 2 + 1):
        previous: list[str] = recent_calls[-2 * pattern_length : -pattern_length]
        repeated: list[str] = recent_calls[-pattern_length:]
        if previous == repeated:
            return tuple(repeated)
    return None


@dataclass
class WorkflowContext:
    """Application/session context shared by workflow agents.

    Fields:
        preference_state: Current elicited preference model, when one exists.
        active_family: Current agent family that is running
        graph_state_message: Optional LLM-facing system message rendered from
            ``preference_state``. Agents decide whether to include it in their
            LLM call.
        prepared_context: Optional structured context prepared by a tool agent
            for the next capability/user-facing agent call.
        prepared_context_message_count: Total message count used to produce
            ``prepared_context``; prevents repeated refreshes at the same point.
    """

    preference_state: "PreferenceState | None" = None
    active_family: str | None = None
    graph_state_message: Message | None = None
    # Elicitation context must contain only ProjectContext.model_dump(mode="json"). Not typed due to flexibly when error occurs
    prepared_context: dict[str, Any] | None = None
    prepared_context_message_count: int | None = None

    def apply_to(self, target: "WorkflowContext") -> None:
        """Apply populated fields to another context in place."""
        if self.preference_state is not None:
            target.preference_state = self.preference_state
        if self.active_family is not None:
            target.active_family = self.active_family
        if self.graph_state_message is not None:
            target.graph_state_message = self.graph_state_message
        if self.prepared_context is not None:
            target.prepared_context = self.prepared_context
        if self.prepared_context_message_count is not None:
            target.prepared_context_message_count = self.prepared_context_message_count


@dataclass
class WorkflowRunnerContext:
    """Runner-owned context for routing and agent handoff mechanics.

    Fields:
        arguments: Arguments passed from one routed agent to the next. ``None``
            means no arguments have been supplied yet; ``{}`` resets them.
        available_agent_routes: Registered route names available in the runner.
        available_agent_descriptions: Human-readable descriptions for routes.
        tool_return_stack: Stack of caller nodes to resume after a tool node
            finishes without explicitly routing elsewhere.
    """

    arguments: dict[str, Any] | None = None
    available_agent_routes: tuple[str, ...] | None = None
    available_agent_descriptions: dict[str, str] | None = None
    tool_return_stack: tuple[str, ...] | None = None

    def apply_to(self, target: "WorkflowRunnerContext") -> None:
        """Apply populated fields to another runner context in place."""
        if self.arguments is not None:
            target.arguments = self.arguments
        if self.available_agent_routes is not None:
            target.available_agent_routes = self.available_agent_routes
        if self.available_agent_descriptions is not None:
            target.available_agent_descriptions = self.available_agent_descriptions
        if self.tool_return_stack is not None:
            target.tool_return_stack = self.tool_return_stack


@dataclass
class WorkflowState:
    """Mutable session state shared by workflow agents.

    ``history`` stores retained chat messages. ``context`` stores app/session
    state supplied by the caller. ``runner_context`` stores routing mechanics
    owned by :class:`AgentWorkflow`. Context objects on ``NodeOutput`` are used
    as patches: ``None`` leaves a field unchanged, while empty values reset it.
    """

    history: ConversationHistory
    context: WorkflowContext = field(default_factory=WorkflowContext)
    runner_context: WorkflowRunnerContext = field(default_factory=WorkflowRunnerContext)
    state_revision: int = 0
    _revision_snapshot: str = field(default="null", repr=False)

    def preference_snapshot(self) -> dict[str, Any] | None:
        """Read authoritative session state and track its content revision."""
        snapshot: dict[str, Any] | None = (
            self.context.preference_state.model_dump(
                mode="json", exclude={"created_at", "updated_at"}
            )
            if self.context.preference_state is not None
            else None
        )
        signature = json.dumps(snapshot, sort_keys=True)
        if signature != self._revision_snapshot:
            self.state_revision += 1
            self._revision_snapshot = signature
        return snapshot


@dataclass
class NodeOutput:
    """A public event, state update, or transition emitted by a node."""

    event: AgentEvent | None = None
    next_node: str | None = None
    context_updates: WorkflowContext = field(default_factory=WorkflowContext)
    runner_context_updates: WorkflowRunnerContext = field(default_factory=WorkflowRunnerContext)
    warnings: list[str] = field(default_factory=list)


AgentNode = Callable[[WorkflowState], AsyncIterator[NodeOutput]]


async def run_step_with_retries(
    run: AgentNode,
    state: WorkflowState,
    *,
    label: str,
    max_attempts: int = 3,
) -> list[NodeOutput]:
    """Retry isolated node attempts with identical input, committing only success."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    baseline: WorkflowState = deepcopy(state)
    error: AgentEvent = {"type": "error", "message": "Step failed."}
    for attempt in range(1, max_attempts + 1):
        candidate: WorkflowState = deepcopy(baseline)
        outputs: list[NodeOutput] = []
        try:
            failed = False
            iterator: typing.AsyncIterator[NodeOutput] = run(candidate)
            try:
                async for output in iterator:
                    if output.event and output.event.get("type") == "error":
                        error = output.event
                        failed = True
                        break
                    output.context_updates.apply_to(candidate.context)
                    output.runner_context_updates.apply_to(candidate.runner_context)
                    outputs.append(output)
            finally:
                close = getattr(iterator, "aclose", None)
                if close is not None:
                    await close()
            if not failed:
                for target, updated, original in (
                    (state.history, candidate.history, baseline.history),
                    (state.context, candidate.context, baseline.context),
                    (state.runner_context, candidate.runner_context, baseline.runner_context),
                ):
                    for key, value in vars(updated).items():
                        if value != getattr(original, key):
                            setattr(target, key, value)
                state.state_revision = candidate.state_revision
                state._revision_snapshot = candidate._revision_snapshot
                return outputs
        except Exception as exc:
            logger.exception("Step %s failed on attempt %s", label, attempt)
            error = {"type": "error", "message": str(exc) or type(exc).__name__}
        logger.warning("Step %s failed on attempt %s/%s", label, attempt, max_attempts)
        if error.get("retry_exhausted"):
            return [NodeOutput(event=error)]
    return [NodeOutput(event={
        **error, "node": label, "attempts": attempt, "retry_exhausted": True,
    })]


class AgentWorkflow:
    """Register named async nodes and execute bounded node chains."""

    def __init__(self, *, max_steps: int = 100, pattern_window: int = 8) -> None:
        """Initialize an empty workflow with a bounded chain length."""
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if pattern_window < 2:
            raise ValueError("pattern_window must be at least 2")
        self._max_steps = max_steps
        self._pattern_window = pattern_window
        self._nodes: dict[str, "ConfiguredNodeAgent[Any]"] = {}

    def register_agent(self, agent: "ConfiguredNodeAgent[Any]") -> None:
        """Register a config-defined agent or tool node."""
        if not agent.name:
            raise ValueError("Node name cannot be empty")
        if agent.name in self._nodes:
            raise ValueError(f"Node already registered: {agent.name}")
        self._nodes[agent.name] = agent

    @property
    def node_descriptions(self) -> dict[str, str]:
        """Return descriptions for registered nodes."""
        return {name: node.description() for name, node in self._nodes.items()}

    @property
    def node_status_labels(self) -> dict[str, str]:
        """Return user-facing status labels for registered nodes."""
        return {name: node.status_label() for name, node in self._nodes.items()}

    @property
    def node_names(self) -> tuple[str, ...]:
        """Return registered route names for capability prompts and diagnostics."""
        return tuple(self._nodes)

    @property
    def agent_node_names(self) -> tuple[str, ...]:
        """Return registered agent route names, excluding internal tools."""
        return tuple(
            name for name, node in self._nodes.items() if node.kind == "agent"
        )

    @property
    def agent_node_descriptions(self) -> dict[str, str]:
        """Return descriptions for user-facing agent routes only."""
        return {
            name: node.description()
            for name, node in self._nodes.items()
            if node.kind == "agent"
        }

    async def run(
        self,
        state: WorkflowState,
    ) -> AsyncIterator[AgentEvent]:
        """Run nodes until no transition is requested, yielding public events."""
        active_family: str | None = state.context.active_family
        family_definition: ConfiguredFamilyDefinition | None = (
            FAMILY_DEFINITIONS.get(active_family) if active_family is not None else None
        )
        family_routes: tuple[str, ...] = tuple(
            name
            for name, definition in NODE_DEFINITIONS.items()
            if active_family is not None and definition.family == active_family
        )
        state.runner_context.available_agent_routes = family_routes
        state.runner_context.available_agent_descriptions = {
            name: self._nodes[name].description()
            for name in family_routes
            if name in self._nodes
        }
        current_node: str | None = (
            family_definition.primary_node if family_definition is not None else None
        )
        primary_node = current_node
        recent_calls: deque[CallSignature] = deque(maxlen=self._pattern_window)
        steps = 0

        while current_node is not None:
            if steps >= self._max_steps:
                raise RuntimeError(
                    f"Workflow exceeded the maximum of {self._max_steps} steps"
                )

            current = self._nodes.get(current_node)
            if current is None:
                raise ValueError(f"Unknown workflow node: {current_node}")

            recent_calls.append(current_node)
            pattern_calls = list(recent_calls)
            repeated_pattern = _repeated_suffix_pattern(
                pattern_calls[:-1], pattern_calls[-1]
            )
            if repeated_pattern is not None:
                logger.warning(
                    "Repeated workflow call pattern detected: %s",
                    " -> ".join(repeated_pattern),
                )
                state.history.add_system(
                    "A repeated internal workflow call pattern was detected "
                    "and interrupted. Do not retry that same pattern. Use "
                    "the available information to answer, or ask one "
                    "targeted clarification if needed."
                )
                state.runner_context.arguments = None
                state.runner_context.tool_return_stack = ()
                if current_node != primary_node:
                    current_node = primary_node
                    continue

            next_node: str | None = None
            current_kind = current.kind
            node_label = "tool" if current_kind == "tool" else "agent"
            logger.info("Calling %s: %s", node_label, current_node)
            yield {
                "type": "agent_status",
                "node": current_node,
                "label": current.status_label(),
            }
            outputs = await run_step_with_retries(
                current.run, state, label=current_node
            )
            for output in outputs:
                if output.next_node is not None:
                    if next_node is not None and next_node != output.next_node:
                        raise RuntimeError(
                            f"Node {current_node!r} requested multiple transitions"
                        )
                    next_node = output.next_node
                if output.event is not None:
                    yield output.event
                    if output.event.get("type") == "error":
                        return

            next_node_object = (
                self._nodes.get(next_node) if next_node is not None else None
            )
            if next_node_object is not None and next_node_object.kind == "tool":
                stack = state.runner_context.tool_return_stack or ()
                state.runner_context.tool_return_stack = (*stack, current_node)

            if next_node is None and current_kind == "tool":
                stack = state.runner_context.tool_return_stack or ()
                if stack:
                    next_node = stack[-1]
                    state.runner_context.tool_return_stack = stack[:-1]

            current_node = next_node
            steps += 1
