from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Literal

from jinja2 import Environment, StrictUndefined


@dataclass(frozen=True)
class PromptVersion:
    """Metadata for a single version of a prompt."""

    version: str
    status: Literal["active", "archived", "deprecated"]
    notes: str = ""


@dataclass(frozen=True)
class PromptMetadata:
    """Parsed prompt configuration."""

    name: str
    description: str
    owner: str
    tags: tuple[str, ...] = field(default_factory=tuple)
    created_at: date | None = None
    versions: tuple[PromptVersion, ...] = field(default_factory=tuple)
    # Extended fields (populated by Azure provider; optional for local)
    model: str | None = None
    created_by: str | None = None
    # env -> version mapping populated by providers that support deployments
    environments: dict[str, str] = field(default_factory=dict, hash=False, compare=False)


@dataclass(frozen=True)
class PromptDefinition:
    """A fully resolved prompt: metadata + raw Jinja2 template text."""

    metadata: PromptMetadata
    version: str
    template_text: str

    def render(self, **kwargs: Any) -> str:
        """Render the Jinja2 template synchronously.

        Raises:
            jinja2.UndefinedError: If a required template variable is missing.

        """
        env = Environment(undefined=StrictUndefined, autoescape=False)  # noqa: S701
        return env.from_string(self.template_text).render(**kwargs)

    async def arender(self, **kwargs: Any) -> str:
        """Render the Jinja2 template on a thread pool to avoid blocking the event loop."""
        return await asyncio.to_thread(self.render, **kwargs)


@dataclass(frozen=True)
class AuditEntry:
    """Structured record emitted for every prompt retrieval."""

    prompt: str
    version: str
    environment: str
    user: str | None
    timestamp: datetime
    model: str | None = None
    provider: str = "unknown"
