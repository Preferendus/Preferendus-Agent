"""Definitions and shared behavior for config-driven workflow nodes."""

import json
import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Generic, Literal, TypeVar

from src.configuration import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_ENDPOINT,
    COPILOT_ENABLED,
)
from src.services.agents.base import Agent, extract_agent_route, unknown_route_event
from src.services.agents.widget_tools import WIDGET_TOOL_REGISTRY, WidgetTool
from src.services.configuration import (
    FAMILY_DEFINITIONS,
    NODE_DEFINITIONS,
    ConfiguredAgentNodeDefinition,
    ConfiguredNodeDefinition,
)
from src.services.llm import (
    ResponseModel,
    _load_registry_prompt,
    block_chat,
    stream_chat,
    stream_chat_stub,
)
from src.services.workflow import (
    Message,
    NodeOutput,
    WorkflowContext,
    WorkflowRunnerContext,
    WorkflowState,
)
from src.services.workflow.runner import run_step_with_retries
from src.services.workflow.update_receipt import execute_context_builder

NodeKind = Literal["agent", "tool"]
RouteKind = Literal["none", "route", "family"]
DefinitionT = TypeVar("DefinitionT", bound="ConfiguredNodeDefinition")
logger = logging.getLogger(__name__)

MAX_MODEL_TOOL_INTERACTIONS = 20

def _llm_stream_events(
    messages: list[dict[str, str]],
    *,
    tools: list[dict[str, Any]] | None = None,
    previous_response_id: str | None = None,
    deployment_name: str = AZURE_OPENAI_DEPLOYMENT
) -> AsyncGenerator[dict[str, Any]]:
    """Return the configured LLM stream or the local stub stream."""
    if COPILOT_ENABLED:
        return stream_chat(
            messages,
            endpoint=AZURE_OPENAI_ENDPOINT,
            api_key=AZURE_OPENAI_API_KEY,
            deployment=deployment_name,
            api_version=AZURE_OPENAI_API_VERSION,
            tools=tools,
            previous_response_id=previous_response_id,
        )
    return stream_chat_stub(messages)


@dataclass
class ConfiguredNodeAgent(Agent, Generic[DefinitionT]):
    """Shared base for config-defined agents and tools.

    Subclasses own their prompts, history/context selection, and output
    handling. This base only provides identity, LLM streaming, and route
    message construction.
    """

    definition: DefinitionT
    node_registry: dict[str, "ConfiguredNodeAgent[Any]"] = field(
        default_factory=dict, repr=False
    )

    @property
    def kind(self) -> NodeKind:
        """Return the configured node kind."""
        return self.definition.node_kind

    @property
    def name(self) -> str:
        """Return the configured route name."""
        return self.definition.name

    def description(self) -> str:
        """Describe this configured node to routing prompts."""
        return self.definition.description

    def status_label(self) -> str:
        """Return the configured status label."""
        return self.definition.status_label

    def load_prompt(self) -> str:
        """Load this node's configured prompt from the prompt registry."""
        return _load_registry_prompt(self.definition.prompt)

    def linked_routes(self, state: WorkflowState) -> tuple[str, ...]:
        """Return configured family routes plus this node's declared tools."""
        current_family = self.definition.family
        linked_routes = tuple(
            route
            for route in (state.runner_context.available_agent_routes or ())
            if route != self.name
            and (definition := NODE_DEFINITIONS.get(route)) is not None
            and definition.family == current_family
        )
        declared_tools = tuple(
            tool_name
            for tool_name in (
                self.definition.tools
                if isinstance(self.definition, ConfiguredAgentNodeDefinition)
                else ()
            )
            if (
                (tool_definition := NODE_DEFINITIONS.get(tool_name)) is not None
                and tool_definition.family == current_family
            )
        )
        return tuple(dict.fromkeys((*declared_tools, *linked_routes)))

    @staticmethod
    def switchable_families(family: str) -> tuple[str, ...]:
        """Return families that the configured family may transition to."""
        definition = FAMILY_DEFINITIONS.get(family)
        return definition.transitions if definition is not None else ()

    def configure_node_registry(
        self, nodes: dict[str, "ConfiguredNodeAgent[Any]"]
    ) -> None:
        """Attach registered workflow nodes for native tool dispatch."""
        self.node_registry = nodes

    async def stream(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        previous_response_id: str | None = None,
    ):
        """Stream the configured LLM response for subclass-owned messages."""
        async for chunk in _llm_stream_events(
            messages,
            tools=tools,
            previous_response_id=previous_response_id,
            deployment_name=self.definition.model
        ):
            yield chunk

    async def block(
        self,
        messages: list[Message],
        *,
        text_format: type[ResponseModel] | None = None,
        previous_response_id: str | None = None,
    ) -> ResponseModel | str:
        """Return a non-streaming response using this node's configured model."""
        return await block_chat(
            messages,
            endpoint=AZURE_OPENAI_ENDPOINT,
            api_key=AZURE_OPENAI_API_KEY,
            deployment=self.definition.model,
            api_version=AZURE_OPENAI_API_VERSION,
            text_format=text_format,
            previous_response_id=previous_response_id,
        )

    def native_tools(
        self,
        state: WorkflowState,
        *,
        public_actions: tuple[str, ...] = (),
    ) -> list[dict[str, Any]]:
        """Build this agent's available route and action function tools."""
        tools: list[dict[str, Any]] = []
        for route in self.linked_routes(state):
            definition = NODE_DEFINITIONS[route]
            description = definition.description
            tools.append(
                {
                    "type": "function",
                    "name": route,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "arguments": {
                                "type": "object",
                                "additionalProperties": True,
                            }
                        },
                        "additionalProperties": False,
                    },
                }
            )
        families = self.switchable_families(self.definition.family)
        if families:
            tools.append(
                {
                    "type": "function",
                    "name": "switch_agent_family",
                    "description": "Switch to another configured agent family.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "family": {"type": "string", "enum": list(families)}
                        },
                        "required": ["family"],
                        "additionalProperties": False,
                    },
                }
            )
        configured_widget_tools = (
            self.definition.widget_tools
            if isinstance(self.definition, ConfiguredAgentNodeDefinition)
            else ()
        )
        for widget_name in configured_widget_tools:
            widget_tool = WIDGET_TOOL_REGISTRY.get(widget_name)
            if widget_tool is None:
                logger.warning("Unknown widget tool configured: %s", widget_name)
                continue
            tools.append(widget_tool.definition())
        for action in public_actions:
            tools.append(
                {
                    "type": "function",
                    "name": action,
                    "description": f"Propose a {action} for user approval.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "payload": {
                                "type": "object",
                                "additionalProperties": True,
                            }
                        },
                        "required": ["payload"],
                        "additionalProperties": False,
                    },
                }
            )
        return tools

    async def run_with_native_tools(
        self,
        messages: list[Message],
        state: WorkflowState,
        *,
        public_actions: tuple[str, ...] = (),
    ):
        """Run one Responses API turn, executing tools and routing as needed."""
        linked_routes = self.linked_routes(state)
        switchable_families = self.switchable_families(self.definition.family)
        tools = self.native_tools(state, public_actions=public_actions)
        messages = [
            *messages,
            {
                "role": "system",
                "content": (
                    "Use the supplied function tools for internal actions and "
                    "structured updates. Do not emit fenced JSON to request a tool."
                ),
            },
        ]
        previous_response_id: str | None = None
        next_input = messages
        collected_text: list[str] = []

        for _ in range(MAX_MODEL_TOOL_INTERACTIONS):
            calls: list[dict[str, Any]] = []
            response_id: str | None = None
            request_input = deepcopy(next_input)

            async def request(
                _state: WorkflowState,
                request_input: list[Message] = request_input,
                previous_response_id: str | None = previous_response_id,
            ):
                """Replay this specific request without changing its continuation."""
                async for chunk in self.stream(
                    deepcopy(request_input),
                    tools=deepcopy(tools),
                    previous_response_id=previous_response_id,
                ):
                    yield NodeOutput(event=chunk)

            response_outputs = await run_step_with_retries(
                request, state, label=f"{self.name} model request"
            )
            for response_output in response_outputs:
                chunk = response_output.event or {}
                if chunk.get("type") == "token":
                    text = chunk.get("text", "")
                    collected_text.append(text)
                    yield NodeOutput(event=chunk)
                elif chunk.get("type") == "tool_call":
                    tool_call = chunk.get("tool_call")
                    if isinstance(tool_call, dict):
                        calls.append(tool_call)
                elif chunk.get("type") == "llm_response":
                    response = chunk.get("response")
                    if isinstance(response, dict):
                        response_id = response.get("response_id")
                elif chunk.get("type") == "error":
                    yield NodeOutput(event=chunk)
                    return

            if not calls:
                yield NodeOutput(
                    event={
                        "type": "llm_response",
                        "response": {
                            "message": "".join(collected_text),
                            "tool_calls": [],
                        },
                    }
                )
                return

            function_outputs: list[dict[str, Any]] = []
            for call in calls:
                name = call.get("name")
                arguments = call.get("arguments")
                call_id = call.get("id")
                if (
                    not isinstance(name, str)
                    or not isinstance(arguments, dict)
                    or not isinstance(call_id, str)
                ):
                    yield NodeOutput(
                        event={"type": "error", "message": "Invalid function call."}
                    )
                    return

                configured_widget_tools = (
                    self.definition.widget_tools
                    if isinstance(self.definition, ConfiguredAgentNodeDefinition)
                    else ()
                )
                if name in configured_widget_tools and name in WIDGET_TOOL_REGISTRY:
                    widget_tool: WidgetTool = WIDGET_TOOL_REGISTRY[name]
                    logger.info("Agent %s called widget tool %s", self.name, name)
                    try:
                        prepared_arguments = widget_tool.prepare_arguments(
                            arguments, state.context
                        )
                    except ValueError as exc:
                        yield NodeOutput(
                            event={"type": "error", "message": str(exc)}
                        )
                        return
                    yield NodeOutput(
                        event={
                            "type": "copilot_action",
                            "action": widget_tool.action(prepared_arguments),
                        }
                    )
                    output = "Widget action dispatched to the user interface."
                    state.history.add_tool_interaction(
                        call_id=call_id,
                        name=name,
                        arguments=arguments,
                        output=output,
                    )
                elif name in public_actions:
                    logger.info("Agent %s called action tool %s", self.name, name)
                    yield NodeOutput(
                        event={
                            "type": "copilot_action",
                            "action": {
                                "type": name,
                                "payload": arguments.get("payload", {}),
                            },
                        }
                    )
                    output = "Action proposal submitted for user review."
                    state.history.add_tool_interaction(
                        call_id=call_id,
                        name=name,
                        arguments=arguments,
                        output=output,
                    )
                elif name == "switch_agent_family":
                    logger.info(
                        "Agent %s called family-switch tool for %s",
                        self.name,
                        arguments.get("family"),
                    )
                    route_chunk = {
                        "type": "copilot_action",
                        "action": {
                            "type": "agent_route",
                            "node": "",
                            "family": arguments.get("family"),
                            "arguments": {},
                        },
                    }
                    route_output, _, _ = self.route_output(
                        route_chunk,
                        linked_routes,
                        switchable_families=switchable_families,
                    )
                    if route_output is None or route_output.next_node is None:
                        output = "Family switch could not be completed."
                        state.history.add_tool_interaction(
                            call_id=call_id,
                            name=name,
                            arguments=arguments,
                            output=output,
                        )
                        if route_output is not None:
                            yield route_output
                        return
                    output = (
                        f"Switched to family {arguments.get('family')} "
                        f"using agent {route_output.next_node}."
                    )
                    state.history.add_tool_interaction(
                        call_id=call_id,
                        name=name,
                        arguments=arguments,
                        output=output,
                    )
                    yield route_output
                    return
                elif name in linked_routes:
                    target_kind = (
                        "tool"
                        if NODE_DEFINITIONS[name].node_kind == "tool"
                        else "agent"
                    )
                    logger.info("Agent %s called %s %s", self.name, target_kind, name)
                    route_arguments = arguments.get("arguments", arguments)
                    if not isinstance(route_arguments, dict):
                        yield NodeOutput(
                            event={
                                "type": "error",
                                "message": "Tool arguments must be an object.",
                            }
                        )
                        return
                    route_chunk = {
                        "type": "copilot_action",
                        "action": {
                            "type": "agent_route",
                            "node": name,
                            "arguments": route_arguments,
                        },
                    }
                    route_output, _, _ = self.route_output(
                        route_chunk,
                        linked_routes,
                        switchable_families=switchable_families,
                    )
                    if route_output is None or route_output.next_node is None:
                        output = f"Could not route to {name}."
                        state.history.add_tool_interaction(
                            call_id=call_id,
                            name=name,
                            arguments=arguments,
                            output=output,
                        )
                        if route_output is not None:
                            yield route_output
                        return
                    if name.endswith("_context_builder"):
                        tool_node = self.node_registry.get(name)
                        if tool_node is None:
                            yield NodeOutput(
                                event={
                                    "type": "error",
                                    "message": f"Context tool is unavailable: {name}",
                                }
                            )
                            return
                        yield NodeOutput(
                            event={
                                "type": "agent_status",
                                "node": name,
                                "label": tool_node.status_label(),
                            }
                        )
                        receipt = await execute_context_builder(
                            state, tool_node.run, route_arguments
                        )
                        output = json.dumps(
                            receipt,
                            separators=(",", ":"),
                        )
                        state.history.add_tool_interaction(
                            call_id=call_id,
                            name=name,
                            arguments=arguments,
                            output=output,
                        )
                    else:
                        output = f"Handed off to agent {route_output.next_node}."
                        state.history.add_tool_interaction(
                            call_id=call_id,
                            name=name,
                            arguments=arguments,
                            output=output,
                        )
                        yield route_output
                        return
                else:
                    yield NodeOutput(
                        event={"type": "error", "message": f"Unknown tool: {name}"}
                    )
                    return

                function_outputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": call.get("id"),
                        "output": output,
                    }
                )

            if not response_id:
                yield NodeOutput(
                    event={
                        "type": "error",
                        "message": "Responses API did not return an id for tool continuation.",
                    }
                )
                return
            previous_response_id = response_id
            next_input = function_outputs

        yield NodeOutput(
            event={
                "type": "error",
                "message": "The model exceeded the tool-call limit for one turn.",
            }
        )

    def route_output(
        self,
        chunk: dict[str, Any],
        linked_routes: tuple[str, ...],
        switchable_families: tuple[str, ...] = (),
    ) -> tuple[NodeOutput | None, RouteKind, str | None]:
        """Resolve a private node or family choice into a typed transition."""
        route = extract_agent_route(chunk)
        if route is None:
            return None, "none", None
        node, arguments = route

        requested_family = self._route_family(chunk)
        if requested_family is not None:
            if requested_family not in switchable_families:
                return NodeOutput(event=unknown_route_event(requested_family)), "family", requested_family
            family_definition = FAMILY_DEFINITIONS.get(requested_family)
            if family_definition is None or family_definition.primary_node is None:
                return NodeOutput(event=unknown_route_event(requested_family)), "family", requested_family
            node = family_definition.primary_node

        if not node:
            return NodeOutput(event=unknown_route_event(node)), "route", None
        if requested_family is None and node not in linked_routes:
            return NodeOutput(event=unknown_route_event(node)), "route", None

        output = NodeOutput(
            next_node=node,
            runner_context_updates=WorkflowRunnerContext(arguments=arguments),
        )
        route_kind: RouteKind = "family" if requested_family is not None else "route"
        if requested_family is not None:
            output.context_updates = WorkflowContext(active_family=requested_family)
        if chunk.get("type") == "llm_response":
            response = dict(chunk["response"])
            response["action"] = None
            output.event = {**chunk, "response": response}
        return output, route_kind, requested_family

    @staticmethod
    def _route_family(chunk: dict[str, Any]) -> str | None:
        """Read an optional family field from a structured route action."""
        action: Any = None
        if chunk.get("type") == "copilot_action":
            action = chunk.get("action")
        elif chunk.get("type") == "llm_response":
            response = chunk.get("response")
            if isinstance(response, dict):
                action = response.get("action")
        family = action.get("family") if isinstance(action, dict) else None
        return family if isinstance(family, str) and family else None
