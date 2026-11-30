from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod

from .._models import PromptMetadata


class PromptProvider(ABC):
    """Abstract interface for prompt storage backends.

    All public methods come in sync and async pairs.  The default async
    implementations delegate to the sync variants via ``asyncio.to_thread``
    so that simple providers (e.g. :class:`LocalPromptProvider`) get async
    support for free.  High-throughput providers (e.g.
    :class:`AzurePromptProvider`) override the async methods with native
    SDK calls.
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short identifier for this backend (e.g. ``'local'``, ``'azure'``)."""

    @abstractmethod
    def list_prompts(self) -> list[str]:
        """Return the names of all available prompts."""

    @abstractmethod
    def get_metadata(self, prompt_name: str) -> PromptMetadata:
        """Return metadata for *prompt_name*.

        Raises:
            PromptNotFoundError: If the prompt does not exist.
            PromptValidationError: If the config is structurally invalid.

        """

    @abstractmethod
    def load_template(self, prompt_name: str, version: str) -> str:
        """Return the raw Jinja2 template text for the given version.

        Raises:
            PromptNotFoundError: If the prompt does not exist.
            VersionNotFoundError: If the version does not exist.

        """

    @abstractmethod
    def resolve_version(self, prompt_name: str, environment: str) -> str:
        """Return the version deployed to *environment* for *prompt_name*.

        Implementations must raise when no explicit deployment mapping exists
        for the requested environment.

        Raises:
            PromptNotFoundError: If the prompt does not exist.

        """

    async def alist_prompts(self) -> list[str]:  # noqa: D102
        return await asyncio.to_thread(self.list_prompts)

    async def aget_metadata(self, prompt_name: str) -> PromptMetadata:  # noqa: D102
        return await asyncio.to_thread(self.get_metadata, prompt_name)

    async def aload_template(self, prompt_name: str, version: str) -> str:  # noqa: D102
        return await asyncio.to_thread(self.load_template, prompt_name, version)

    async def aresolve_version(self, prompt_name: str, environment: str) -> str:  # noqa: D102
        return await asyncio.to_thread(self.resolve_version, prompt_name, environment)
