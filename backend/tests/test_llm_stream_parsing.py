"""Tests for native Responses API function-call parsing."""

import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, ValidationError

from src.services.llm import (
    _completion_with_retry,
    _function_call_from_item,
    block_chat,
    stream_chat,
)
from src.utils.latex_to_funciton import ParsedFormula


def test_function_call_item_decodes_structured_arguments() -> None:
    """A completed function-call item exposes its name, id, and arguments."""
    item = SimpleNamespace(
        type="function_call",
        call_id="call_123",
        name="capability_context_builder",
        arguments='{"reason":"new information"}',
    )

    assert _function_call_from_item(item) == {
        "id": "call_123",
        "name": "capability_context_builder",
        "arguments": {"reason": "new information"},
    }


def test_non_function_output_item_is_ignored() -> None:
    """Text and other Responses output items are not treated as tool calls."""
    assert _function_call_from_item(SimpleNamespace(type="message")) is None


def test_function_call_requires_object_arguments() -> None:
    """Tool arguments must decode to an object before dispatch."""
    item = SimpleNamespace(
        type="function_call",
        call_id="call_123",
        name="capability_context_builder",
        arguments='["not", "an", "object"]',
    )

    with pytest.raises(ValueError, match="JSON object"):
        _function_call_from_item(item)


@pytest.mark.anyio
async def test_block_chat_uses_schema_parse_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-streaming chat sends the Pydantic model to the Responses parse API."""
    requests: list[dict[str, Any]] = []

    class CalendarEvent(BaseModel):
        name: str

    class FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.responses = SimpleNamespace(parse=self.parse)

        async def parse(self, **kwargs: Any) -> Any:
            requests.append(kwargs)
            return SimpleNamespace(output_parsed=CalendarEvent(name="Science fair"))

    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(AsyncAzureOpenAI=FakeClient),
    )

    result = await block_chat(
        [{"role": "user", "content": "Alice is going to a science fair."}],
        endpoint="https://example.test",
        api_key="test-key",
        deployment="deployment",
        api_version="2025-04-01-preview",
        text_format=CalendarEvent,
        previous_response_id="resp_previous",
    )

    assert requests[0]["text_format"] is CalendarEvent
    assert requests[0]["previous_response_id"] == "resp_previous"
    assert result == CalendarEvent(name="Science fair")


@pytest.mark.anyio
async def test_block_chat_returns_text_without_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a schema, non-streaming chat returns the plain response text."""
    requests: list[dict[str, Any]] = []

    class FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.responses = SimpleNamespace(create=self.create)

        async def create(self, **kwargs: Any) -> Any:
            requests.append(kwargs)
            return SimpleNamespace(output_text="A plain-text answer.")

    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(AsyncAzureOpenAI=FakeClient),
    )

    result = await block_chat(
        [{"role": "user", "content": "Answer in plain text."}],
        endpoint="https://example.test",
        api_key="test-key",
        deployment="deployment",
        api_version="2025-04-01-preview",
    )

    assert result == "A plain-text answer."
    assert "text_format" not in requests[0]


@pytest.mark.anyio
@pytest.mark.parametrize("structured", [False, True])
async def test_completion_retry_recovers_from_transient_failure(
    monkeypatch: pytest.MonkeyPatch, structured: bool
) -> None:
    """Retry the same text or structured request after a temporary failure."""
    class Result(BaseModel):
        message: str

    result = Result(message="Recovered")
    completion = AsyncMock(
        side_effect=[
            TimeoutError("Temporary failure"),
            SimpleNamespace(output_text=result.message, output_parsed=result),
        ]
    )
    client = SimpleNamespace(
        responses=SimpleNamespace(create=completion, parse=completion)
    )
    sleep = AsyncMock()
    monkeypatch.setattr("src.services.llm.asyncio.sleep", sleep)
    request = {"model": "deployment", "input": [], "previous_response_id": "resp_1"}

    response = await _completion_with_retry(
        client, request, Result if structured else None
    )

    assert response == (result if structured else result.message)
    assert completion.await_count == 2
    expected = {**request, "text_format": Result} if structured else request
    assert all(call.kwargs == expected for call in completion.await_args_list)
    sleep.assert_awaited_once_with(1)


@pytest.mark.anyio
@pytest.mark.parametrize("missing_output", [False, True])
async def test_completion_retry_stops_after_three_attempts(
    monkeypatch: pytest.MonkeyPatch, missing_output: bool
) -> None:
    """Raise after three failures, including responses without parsed output."""
    error = ValueError("Invalid structured output")
    completion = (
        AsyncMock(return_value=SimpleNamespace(output_parsed=None))
        if missing_output else AsyncMock(side_effect=error)
    )
    client = SimpleNamespace(responses=SimpleNamespace(parse=completion))
    sleep = AsyncMock()
    monkeypatch.setattr("src.services.llm.asyncio.sleep", sleep)

    with pytest.raises(ValueError) as caught:
        await _completion_with_retry(client, {"model": "deployment"}, BaseModel)

    if not missing_output:
        assert caught.value is error
    assert completion.await_count == 3
    assert [call.args for call in sleep.await_args_list] == [(1,), (2,)]


@pytest.mark.anyio
async def test_completion_retry_skips_permanent_http_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a bad HTTP request without retrying or waiting."""
    class BadRequestError(Exception):
        status_code = 400

    error = BadRequestError("Invalid schema")
    completion = AsyncMock(side_effect=error)
    client = SimpleNamespace(responses=SimpleNamespace(create=completion))
    sleep = AsyncMock()
    monkeypatch.setattr("src.services.llm.asyncio.sleep", sleep)

    with pytest.raises(BadRequestError) as caught:
        await _completion_with_retry(client, {}, None)

    assert caught.value is error
    assert completion.await_count == 1
    sleep.assert_not_awaited()


@pytest.mark.anyio
async def test_validation_retry_includes_formula_error_without_mutating_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Give the next completion actionable validation feedback, not the same input."""

    class Result(BaseModel):
        message: str

    result = Result(message="Corrected")
    with pytest.raises(ValidationError) as caught:
        ParsedFormula(latex=r"\mathit{L0}+\frac{30-Y}{")
    error = caught.value
    completion = AsyncMock(side_effect=[error, SimpleNamespace(output_parsed=result)])
    client = SimpleNamespace(responses=SimpleNamespace(parse=completion))
    monkeypatch.setattr("src.services.llm.asyncio.sleep", AsyncMock())
    original_input = [{"role": "user", "content": "Preserve the crane model."}]
    request = {"model": "deployment", "input": original_input}

    assert await _completion_with_retry(client, request, Result) == result

    first_input = completion.await_args_list[0].kwargs["input"]
    retry_input = completion.await_args_list[1].kwargs["input"]
    assert first_input == original_input
    assert retry_input[:-1] == original_input
    assert retry_input[-1]["role"] == "developer"
    assert str(error) in retry_input[-1]["content"]
    assert len(original_input) == 1


@pytest.mark.anyio
async def test_stream_chat_uses_responses_api_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming submits native tools and returns function calls without text parsing."""
    requests: list[dict[str, Any]] = []

    class FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.responses = SimpleNamespace(create=self.create)

        async def create(self, **kwargs: Any):
            requests.append(kwargs)

            async def events():
                yield SimpleNamespace(
                    type="response.output_item.done",
                    item=SimpleNamespace(
                        type="function_call",
                        call_id="call_456",
                        name="capability_context_builder",
                        arguments='{"arguments":{}}',
                    ),
                )
                yield SimpleNamespace(
                    type="response.completed",
                    response=SimpleNamespace(id="resp_123"),
                )

            return events()

    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(AsyncAzureOpenAI=FakeClient),
    )
    tools = [{
        "type": "function",
        "name": "capability_context_builder",
        "parameters": {"type": "object", "properties": {}},
    }]
    events = [
        event
        async for event in stream_chat(
            [{"role": "user", "content": "Refresh context."}],
            endpoint="https://example.test",
            api_key="test-key",
            deployment="deployment",
            api_version="2025-04-01-preview",
            tools=tools,
        )
    ]

    assert requests[0]["tools"] == tools
    assert requests[0]["stream"] is True
    assert [event["type"] for event in events] == ["tool_call", "llm_response"]
    assert events[0]["tool_call"]["name"] == "capability_context_builder"
    assert events[-1]["response"]["response_id"] == "resp_123"
