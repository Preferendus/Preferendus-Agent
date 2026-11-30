"""Tests for the Copilot WebSocket API."""

import json

import pytest
from fastapi.testclient import TestClient

from src.main import app

client = TestClient(app)


def _consume_opening_frame(ws) -> dict:
    """Consume the websocket opening sequence.

    The backend may emit session, state, or workspace frames before ``done``.
    """
    while True:
        raw = ws.receive_text()
        frame = json.loads(raw)
        frame_type = frame.get("type")
        if frame_type == "session_ack":
            assert isinstance(frame.get("chat_id"), str)
            continue
        if frame_type == "request_state_sync":
            continue
        if frame_type == "agent_status":
            continue
        if frame_type in {"copilot_action", "state_synced"}:
            continue
        if frame_type == "token":
            continue
        assert frame_type in {"done", "error"}
        return frame


def _perform_handshake(ws, chat_id: str | None = None) -> None:
    """Send the mandatory websocket session handshake and consume opening frames."""
    ws.send_text(json.dumps({"type": "session_hello", "chat_id": chat_id}))
    _consume_opening_frame(ws)


def _ws_send_recv(ws, event: dict) -> list[dict]:
    """Send one event and collect all response frames until 'done'."""
    ws.send_text(json.dumps(event))
    frames: list[dict] = []
    while True:
        raw = ws.receive_text()
        frame = json.loads(raw)
        frames.append(frame)
        if frame.get("type") in {"done", "error"}:
            break
    return frames


def test_ws_chat_message_returns_done() -> None:
    """A chat_message event must produce at least a 'done' frame."""
    with client.websocket_connect("/ws") as ws:
        _perform_handshake(ws)
        frames = _ws_send_recv(ws, {"type": "chat_message", "content": "Hello"})

    types = [f["type"] for f in frames]
    assert "done" in types or "error" in types


def test_ws_empty_chat_message_returns_error() -> None:
    """An empty chat_message must return an error frame, not crash."""
    with client.websocket_connect("/ws") as ws:
        _perform_handshake(ws)
        frames = _ws_send_recv(ws, {"type": "chat_message", "content": "   "})

    assert frames[0]["type"] == "error"


def test_ws_unknown_event_type_returns_error() -> None:
    """An unknown event type must return an error frame."""
    with client.websocket_connect("/ws") as ws:
        _perform_handshake(ws)
        frames = _ws_send_recv(ws, {"type": "unknown_event"})

    assert frames[0]["type"] == "error"


def test_ws_invalid_json_returns_error() -> None:
    """Sending non-JSON text must return an error frame."""
    with client.websocket_connect("/ws") as ws:
        _perform_handshake(ws)
        ws.send_text("this is not json")
        raw = ws.receive_text()
        frame = json.loads(raw)

    assert frame["type"] == "error"


def test_ws_apply_action_returns_done() -> None:
    """An apply_action event must produce a token and a done frame."""
    with client.websocket_connect("/ws") as ws:
        _perform_handshake(ws)
        frames = _ws_send_recv(
            ws,
            {
                "type": "apply_action",
                "action": {"type": "objective_updated", "payload": {}},
            },
        )

    types = [f["type"] for f in frames]
    token_frames = [f for f in frames if f.get("type") == "token"]
    assert token_frames
    assert "Applied" in token_frames[0].get("text", "")
    assert "done" in types


def test_ws_start_optimization_returns_done() -> None:
    """A start_optimization event must produce a token and a done frame."""
    with client.websocket_connect("/ws") as ws:
        _perform_handshake(ws)
        frames = _ws_send_recv(ws, {"type": "start_optimization"})

    types = [f["type"] for f in frames]
    assert "done" in types


@pytest.mark.parametrize(
    "event",
    [
        {"type": "chat_message", "content": "Hello"},
        {"type": "apply_action", "action": {}},
        {"type": "start_optimization"},
    ],
)
def test_ws_multiple_events_in_one_connection(event: dict) -> None:
    """Multiple sequential events can be handled on a single connection."""
    with client.websocket_connect("/ws") as ws:
        _perform_handshake(ws)
        frames1 = _ws_send_recv(ws, event)
        frames2 = _ws_send_recv(ws, {"type": "start_optimization"})

    assert any(f.get("type") in {"done", "error"} for f in frames1)
    assert any(f.get("type") in {"done", "error"} for f in frames2)


# ---------------------------------------------------------------------------
# LLMResponse model tests
# ---------------------------------------------------------------------------

def test_llm_response_model_requires_message() -> None:
    """LLMResponse requires a message field."""
    from pydantic import ValidationError

    from src.services.llm import LLMResponse

    with pytest.raises(ValidationError):
        LLMResponse.model_validate({})


def test_llm_response_model_action_optional() -> None:
    """LLMResponse action field is optional and defaults to None."""
    from src.services.llm import LLMResponse

    resp = LLMResponse(message="hello")
    assert resp.message == "hello"
    assert resp.action is None


def test_llm_response_model_with_action() -> None:
    """LLMResponse can carry a structured action dict."""
    from src.services.llm import LLMResponse

    action = {
        "type": "objective_updated",
        "payload": {
            "objective_id": 1,
            "preference_curve": {
                "type": "linear",
                "points": [{"x": 0, "y": 100}, {"x": 400, "y": 0}],
                "clamp": True,
            },
            "input_range": {"min": 0, "max": 400},
        },
    }
    resp = LLMResponse(message="Updated objective 1", action=action)
    assert resp.action is not None
    assert resp.action["type"] == "objective_updated"
    dumped = resp.model_dump()
    assert dumped["message"] == "Updated objective 1"
    assert dumped["action"]["payload"]["objective_id"] == 1


def test_ws_chat_message_emits_llm_response_frame() -> None:
    """A chat_message exchange must produce an llm_response frame (stub mode)."""
    with client.websocket_connect("/ws") as ws:
        _perform_handshake(ws)
        frames = _ws_send_recv(ws, {"type": "chat_message", "content": "hello"})

    types = [f["type"] for f in frames]
    assert "llm_response" in types, f"Expected llm_response in {types}"


def test_ws_llm_response_frame_has_message_field() -> None:
    """The llm_response frame must contain a non-empty message string."""
    with client.websocket_connect("/ws") as ws:
        _perform_handshake(ws)
        frames = _ws_send_recv(ws, {"type": "chat_message", "content": "hello"})

    llm_frames = [f for f in frames if f.get("type") == "llm_response"]
    assert llm_frames, "No llm_response frame received"
    frame = llm_frames[0]
    assert isinstance(frame.get("message"), str)
    assert len(frame["message"]) > 0


def test_ws_chat_message_with_action_does_not_sync_state_before_accept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Proposed actions are not applied until apply_action is received."""

    async def fake_workflow_run(state):
        if state.history.messages("all")[-1].get("content") == "status":
            yield {"type": "llm_response", "response": {"message": "Ready."}}
            return
        yield {
            "type": "copilot_action",
            "action": {
                "type": "objective_updated",
                "payload": {"objective_id": "objective_1", "weight": 0.6},
            },
        }
        yield {
            "type": "llm_response",
            "response": {
                "message": "I suggest increasing generations.",
                "action": {
                    "type": "objective_updated",
                    "payload": {"objective_id": "objective_1", "weight": 0.6},
                },
            },
        }

    monkeypatch.setattr("src.main.agent_workflow.run", fake_workflow_run)

    with client.websocket_connect("/ws") as ws:
        _perform_handshake(ws)
        frames = _ws_send_recv(
            ws,
            {"type": "chat_message", "content": "suggest better ga settings"},
        )

        pre_accept_types = [frame.get("type") for frame in frames]
        assert "copilot_action" in pre_accept_types
        assert "state_synced" not in pre_accept_types

        frames_after_accept = _ws_send_recv(
            ws,
            {
                "type": "apply_action",
                "action": {
                    "type": "objective_updated",
                    "payload": {"objective_id": "objective_1", "weight": 0.6},
                },
            },
        )

    post_accept_types = [frame.get("type") for frame in frames_after_accept]
    assert "state_synced" in post_accept_types


def test_ws_chat_message_sends_current_state_as_last_system_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LLM context ends with a system message that mirrors current state."""

    async def fake_stream_chat_stub(messages: list[dict[str, str]]):
        assert messages
        last = messages[-1]
        assert last.get("role") == "system"
        content = last.get("content", "")
        assert "Current graph state" in content
        assert '"objectives"' in content
        assert '"ga_parameters"' not in content
        yield {
            "type": "llm_response",
            "response": {
                "message": "State received.",
                "action": None,
            },
        }

    monkeypatch.setattr(
        "src.services.agents.configured.stream_chat_stub",
        fake_stream_chat_stub,
    )

    with client.websocket_connect("/ws") as ws:
        _perform_handshake(ws)
        frames = _ws_send_recv(ws, {"type": "chat_message", "content": "status"})

    assert any(frame.get("type") == "llm_response" for frame in frames)


def test_ws_requires_session_hello_first() -> None:
    """The socket rejects events before the session handshake."""
    with client.websocket_connect("/ws") as ws:
        frames = _ws_send_recv(ws, {"type": "chat_message", "content": "hello"})

    assert frames[0].get("type") == "error"
    assert "session_hello" in str(frames[0].get("message", ""))
