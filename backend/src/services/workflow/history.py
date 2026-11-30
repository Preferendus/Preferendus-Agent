"""Conversation history storage and context views for workflow agents."""

import json
from dataclasses import dataclass, field
from typing import Any, Literal

MessageRole = Literal["user", "assistant", "system"]
Message = dict[str, Any]


@dataclass
class ConversationHistory:
    """Store a bounded conversation and expose agent-selected context views."""

    max_messages: int = 100
    _messages: list[Message] = field(default_factory=list)
    total_message_count: int = 0

    def __post_init__(self) -> None:
        """Validate the history limit."""
        if self.max_messages < 1:
            raise ValueError("max_messages must be at least 1")
        if self.total_message_count < len(self._messages):
            raise ValueError("total_message_count cannot be below retained message count")

    def add(self, role: MessageRole, content: str) -> None:
        """Append one message without discarding older history."""
        self._messages.append({"role": role, "content": content})
        self.total_message_count += 1

    def add_tool_interaction(
        self,
        *,
        call_id: str,
        name: str,
        arguments: dict[str, Any],
        output: str,
    ) -> None:
        """Append a Responses function call and its matching output atomically."""
        self._messages.extend(
            [
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": json.dumps(arguments, separators=(",", ":")),
                },
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output,
                },
            ]
        )
        self.total_message_count += 2

    def add_user(self, content: str) -> None:
        """Append a user message."""
        self.add("user", content)

    def add_assistant(self, content: str) -> None:
        """Append an assistant message."""
        self.add("assistant", content)

    def add_system(self, content: str) -> None:
        """Append a system message."""
        self.add("system", content)

    def all_messages(self) -> list[Message]:
        """Return a copy of all currently retained messages."""
        return [message.copy() for message in self._messages]

    def trimmed_messages(self, max_messages: int | None = None) -> list[Message]:
        """Return only the newest messages requested by an agent."""
        limit = self.max_messages if max_messages is None else max_messages
        if limit < 1:
            raise ValueError("max_messages must be at least 1")
        start = max(0, len(self._messages) - limit)
        if start > 0:
            first = self._messages[start]
            previous = self._messages[start - 1]
            if (
                first.get("type") == "function_call_output"
                and previous.get("type") == "function_call"
                and first.get("call_id") == previous.get("call_id")
            ):
                start -= 1
        return [message.copy() for message in self._messages[start:]]

    def messages(self, view: Literal["all", "trimmed"] = "trimmed") -> list[Message]:
        """Return the context view selected by an agent at execution time."""
        if view == "all":
            return self.all_messages()
        return self.trimmed_messages()

    def __len__(self) -> int:
        """Return the number of retained messages."""
        return len(self._messages)
