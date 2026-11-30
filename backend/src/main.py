"""FastAPI routes and local development entry point for the IMAP showcase."""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.domain.optimization_problem import (
    PreferenceState,
)
from src.services.agents import agent_workflow
from src.services.llm import LLMResponse, Message, _load_registry_prompt
from src.services.workflow import (
    ConversationHistory,
    WorkflowContext,
    WorkflowState,
)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="EllicitorChat")
allowed_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

@app.get("/health")
def health() -> dict[str, str]:
    """Return the lightweight startup-probe response."""
    return {"status": "ok"}


def _preference_state_to_state_synced(
    preference_state: PreferenceState | None,
) -> dict[str, Any]:
    """Serialize the optional preference state as a websocket sync event."""
    return {
        "type": "state_synced",
        "state": (
            preference_state.model_dump(mode="json")
            if preference_state is not None
            else None
        ),
    }


async def ws_send(websocket: WebSocket, event: dict[str, Any]) -> None:
    """Serialize and send a single event envelope over the WebSocket."""
    await websocket.send_text(json.dumps(event))


async def ws_receive_envelope(websocket: WebSocket) -> dict[str, Any] | None:
    """Receive one text frame and parse it; returns None and sends an error on bad JSON."""
    raw = await websocket.receive_text()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        await ws_send(websocket, {"type": "error", "message": "Invalid JSON envelope."})
        return None


async def init_websocket(websocket: WebSocket) -> None:
    """Accept the WebSocket connection."""
    await websocket.accept()


def _build_graph_state_message(
    preference_state: PreferenceState | None,
) -> Message | None:
    """Build an LLM message when a preference state has been created."""
    if preference_state is None:
        return None
    state_payload = preference_state.model_dump(mode="json")
    return {
        "role": "system",
        "content": (
            "Current preference state (authoritative backend snapshot). "
            "Use this as the latest values for all suggestions.\n"
            f"{json.dumps(state_payload, separators=(',', ':'))}"
        ),
    }


def _applied_action_message(action_type: str, payload: dict[str, Any]) -> str:
    """Build a human-readable summary of a just-applied action."""
    if action_type == "objective_updated":
        objective_id = payload.get("objective_id", "objective")
        changes: list[str] = []
        if "weight" in payload:
            changes.append(f"weight={payload['weight']}")
        if "input_range" in payload and isinstance(payload["input_range"], dict):
            range_min = payload["input_range"].get("min")
            range_max = payload["input_range"].get("max")
            changes.append(f"range=[{range_min}, {range_max}]")
        if (
            "preference_curve" in payload
            and isinstance(payload["preference_curve"], dict)
            and isinstance(payload["preference_curve"].get("points"), list)
        ):
            changes.append(
                f"curve_points={len(payload['preference_curve']['points'])}"
            )
        if not changes:
            changes.append("payload accepted")
        return (
            f"Applied change to {objective_id}: "
            + ", ".join(changes)
            + "."
        )

    if action_type == "objective_added":
        name = payload.get("name", payload.get("objective_id", "objective"))
        return f"Added objective: {name}."

    if action_type == "objective_removed":
        objective_id = payload.get("objective_id", payload.get("id", "objective"))
        return f"Removed objective: {objective_id}."

    return "Applied suggested change."


async def _handle_chat_message(
    content: str,
    workflow_state: WorkflowState,
    send: Any,
) -> None:
    """Process a chat_message event: stream LLM tokens and route actions.

    Widget actions are forwarded immediately as ``copilot_action`` events. The
    frontend applies those actions to its AI-controlled widget store without an
    approval round-trip.
    """
    workflow_state.history.add_user(content)
    preference_state = workflow_state.context.preference_state
    WorkflowContext(
        preference_state=preference_state,
        graph_state_message=_build_graph_state_message(preference_state),
    ).apply_to(workflow_state.context)

    assistant_text: list[str] = []
    async for chunk in agent_workflow.run(workflow_state):
        chunk_type: Any | None = chunk.get("type")
        if chunk_type == "agent_status":
            await send(chunk)
        elif chunk_type == "token":
            await send(chunk)
            assistant_text.append(chunk.get("text", ""))
        elif chunk_type == "copilot_action":
            await send(chunk)
        elif chunk_type == "llm_response":
            response_data = chunk.get("response", {})
            llm_response = LLMResponse.model_validate(response_data)
            await send(
                {
                    "type": "llm_response",
                    "message": llm_response.message,
                    "action": llm_response.action,
                }
            )
        elif chunk_type == "error":
            await send(chunk)

    workflow_state.history.add_assistant("".join(assistant_text))
    await send({"type": "done"})


async def setup_workflow_agent(
    workflow_state: WorkflowState,
    send: Any,
) -> None:
    """Configure start agent and sync preference state."""
    WorkflowContext(
        active_family="odesys_collector",
    ).apply_to(workflow_state.context)

    # Reset the workspace when a new workflow is setup to prevent any widgets to linger around.
    await send(
        {"type": "copilot_action", "action": { "type": "reset_workspace" }}
    )

    # Publish the initial empty preference state as the backend is leading.
    await send(
        _preference_state_to_state_synced(workflow_state.context.preference_state)
    )
    await send({"type": "done"})



@app.websocket("/ws")
async def copilot_ws(websocket: WebSocket) -> None:
    """Stream LLM responses and structured actions to the Copilot panel.

    Inbound event envelope (JSON):
        ``{"type": "session_hello", "chat_id": "<previous id>|null"}``
        ``{"type": "chat_message",  "content": "<user text>"}``
        ``{"type": "state_update",  "state": {<partial PreferenceState>}}``
        ``{"type": "apply_action",  "action": {...}}``
        ``{"type": "start_optimization"}``

    Outbound event envelope (JSON):
        ``{"type": "session_ack", "chat_id": "<id>", "resumed": false}``
        ``{"type": "request_state_sync"}``
        ``{"type": "agent_status",   "node": "<route>", "label": "<display text>"}``
        ``{"type": "token",          "text": "<chunk>"}``
        ``{"type": "copilot_action", "action": {...}}``
        ``{"type": "state_synced",   "state": {<PreferenceState>|null}``}
        ``{"type": "llm_response",   "message": "...", "action": ...}``
        ``{"type": "error",          "message": "<description>"}``
        ``{"type": "done"}``
    """
    await init_websocket(websocket)
    workflow_state = WorkflowState(history=ConversationHistory(max_messages=100))
    chat_id = str(uuid4())
    handshake_completed = False

    async def send(event: dict[str, Any]) -> None:
        await ws_send(websocket, event)

    # Main chat loop
    try:
        while True:
            envelope: dict[str, Any] | None = await ws_receive_envelope(websocket)
            if envelope is None:
                continue

            event_type: str = envelope.get("type", "")

            if not handshake_completed:
                if event_type != "session_hello":
                    await send(
                        {
                            "type": "error",
                            "message": "Expected session_hello before other events.",
                        }
                    )
                    continue

                client_chat_id = envelope.get("chat_id")
                resumed = bool(client_chat_id) and str(client_chat_id) == chat_id
                await send(
                    {
                        "type": "session_ack",
                        "chat_id": chat_id,
                        "resumed": resumed,
                    }
                )
                await send({"type": "request_state_sync"})

                project_intake_prompt_name = "project_intake_question"
                intake_prompt: str = _load_registry_prompt(project_intake_prompt_name)
                workflow_state.history.add_system(intake_prompt)
                await setup_workflow_agent(workflow_state, send)
                handshake_completed = True
                continue

            if event_type == "chat_message":
                content: str = str(envelope.get("content", ""))
                if not content.strip():
                    await send({"type": "error", "message": "Empty message."})
                    continue
                await _handle_chat_message(content, workflow_state, send)

            elif event_type == "state_update":
                # The frontend pushes its current state whenever the user
                # changes curves, weights, or GA params.
                patch = envelope.get("state", {})
                if isinstance(patch, dict):
                    preference_state = workflow_state.context.preference_state
                    if preference_state is not None:
                        try:
                            preference_state.apply_state_patch(patch)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("state_update apply error: %s", exc)
                    await send(
                        _preference_state_to_state_synced(preference_state)
                    )
                else:
                    await send(
                        {"type": "error", "message": "state_update requires a state object."}
                    )

            elif event_type == "apply_action":
                # After accepting an public change in the frontend it will end up here
                action = envelope.get("action", {})
                action_type = action.get("type", "")
                payload = action.get("payload", {})
                preference_state = workflow_state.context.preference_state
                if preference_state is not None:
                    if action_type == "objective_updated":
                        preference_state.apply_objective_action(payload)
                    elif action_type == "objective_added":
                        preference_state.apply_objective_added_action(payload)
                    elif action_type == "objective_removed":
                        preference_state.apply_objective_removed_action(payload)
                await send(
                    _preference_state_to_state_synced(preference_state)
                )
                await send(
                    {
                        "type": "token",
                        "text": _applied_action_message(action_type, payload),
                    }
                )
                await send({"type": "done"})

            elif event_type == "reject_action":
                # state is not accepted
                action = envelope.get("action", {})
                payload = action.get("payload", {})
                objective_id = payload.get("objective_id", "unknown")
                message = f"user rejected the action on objective_id: {objective_id}, please ask why and improve the state"
                await _handle_chat_message(message, workflow_state, send)

            elif event_type == "start_optimization":
                await send(
                    {
                        "type": "token",
                        "text": (
                            "Optimization runs are disabled while objectives are "
                            "dynamically managed."
                        ),
                    }
                )
                await send({"type": "done"})

            else:
                await send(
                    {
                        "type": "error",
                        "message": f"Unknown event type: {event_type!r}",
                    }
                )

    except WebSocketDisconnect:
        logger.debug("Copilot WebSocket disconnected")
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error in Copilot WebSocket")


if __name__ == "__main__":
    import uvicorn

    debug_enabled = os.getenv("FASTAPI_DEBUG", "").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    uvicorn.run(
        "main:app",
        host="0.0.0.0",  # noqa: S104
        port=8000,
        reload=debug_enabled,
    )

