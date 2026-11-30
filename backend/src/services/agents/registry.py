"""Application agent registration."""

from src.services.agents.capability_agent import CapabilityAgent
from src.services.agents.capability_context_builder import CapabilityContextBuilderTool
from src.services.agents.configured import ConfiguredNodeAgent
from src.services.agents.elicitation_agent import ElicitationAgent
from src.services.agents.elicitation_context_builder import (
    ElicitationContextBuilderTool,
)
from src.services.agents.feasibility_agent import FeasibilityAgent
from src.services.agents.feasibility_context_builder import (
    FeasibilityContextBuilderTool,
)
from src.services.agents.imap_expert import IMAPExpertAgentBuilder
from src.services.agents.level_1_objective_functions import (
    Level1ObjectiveFunctionsTool,
)
from src.services.agents.reflective_graph_builder import ReflectiveGraphBuilderAgent
from src.services.agents.solver_agent import SolverAgentTool
from src.services.configuration import (
    NODE_DEFINITIONS,
    ConfiguredAgentNodeDefinition,
    ConfiguredNodeDefinition,
    ConfiguredToolNodeDefinition,
)
from src.services.workflow import AgentWorkflow

_CONFIGURED_AGENT_TYPES: dict[str, type[ConfiguredNodeAgent]] = {
    "capability_agent": CapabilityAgent,
    "elicitation_agent": ElicitationAgent,
    "feasibility_agent": FeasibilityAgent,
    "reflective_graph_builder": ReflectiveGraphBuilderAgent,
}
_CONFIGURED_TOOL_TYPES: dict[str, type[ConfiguredNodeAgent]] = {
    "solver_agent": SolverAgentTool,
    "imap_expert": IMAPExpertAgentBuilder,
    "level_1_objective_functions": Level1ObjectiveFunctionsTool,
    "elicitation_context_builder": ElicitationContextBuilderTool,
    "capability_context_builder": CapabilityContextBuilderTool,
    "feasibility_context_builder": FeasibilityContextBuilderTool,
}


def _validate_node_definitions() -> None:
    """Validate every configured node and every agent-to-tool link."""
    for name, definition in NODE_DEFINITIONS.items():
        if not isinstance(definition, ConfiguredNodeDefinition):
            raise TypeError(f"Invalid definition for configured node {name!r}")
        if definition.node_kind == "agent":
            if name not in _CONFIGURED_AGENT_TYPES:
                raise ValueError(f"No agent class registered for configured node {name!r}")
        elif name not in _CONFIGURED_TOOL_TYPES:
            raise ValueError(f"No tool class registered for configured node {name!r}")
        if isinstance(definition, (ConfiguredAgentNodeDefinition, ConfiguredToolNodeDefinition)):
            for tool_name in definition.tools:
                tool = NODE_DEFINITIONS.get(tool_name)
                if not isinstance(tool, ConfiguredToolNodeDefinition):
                    raise ValueError(
                        f"Node {name!r} references missing or non-tool {tool_name!r}"
                    )


def _build_configured_nodes() -> list[ConfiguredNodeAgent]:
    """Validate config and construct every configured agent/tool node."""
    _validate_node_definitions()
    nodes: list[ConfiguredNodeAgent] = []
    for name, definition in NODE_DEFINITIONS.items():
        node_type = (
            _CONFIGURED_AGENT_TYPES[name]
            if definition.node_kind == "agent"
            else _CONFIGURED_TOOL_TYPES[name]
        )
        nodes.append(node_type(definition))
    nodes_by_name = {node.name: node for node in nodes}
    for node in nodes:
        node.configure_node_registry(nodes_by_name)
    return nodes


def build_agent_workflow() -> AgentWorkflow:
    """Create the application workflow and register its concrete agents."""
    workflow = AgentWorkflow(max_steps=100)
    for node in _build_configured_nodes():
        workflow.register_agent(node)
    return workflow


agent_workflow = build_agent_workflow()
