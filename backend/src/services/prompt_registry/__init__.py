"""Prompt management system for LLM applications.

Public API — import everything from here::

    from src.services.prompt_registry import (
        PromptRegistry,
        PromptHandle,
        LocalPromptProvider,
        PromptProvider,
        PromptMetadata,
        PromptDefinition,
        AuditEntry,
        set_log_level,
    )

The ``AzurePromptProvider`` is not imported by default to keep Azure SDK
dependencies optional.  Import it explicitly when needed::

    from src.services.prompt_registry.providers.azure import AzurePromptProvider
"""

from ._exceptions import PromptNotFoundError, PromptValidationError, VersionNotFoundError
from ._models import AuditEntry, PromptDefinition, PromptMetadata, PromptVersion
from ._registry import PromptHandle, PromptRegistry, set_log_level
from .providers.base import PromptProvider
from .providers.local import LocalPromptProvider

__all__ = [
    "AuditEntry",
    "LocalPromptProvider",
    "PromptDefinition",
    "PromptHandle",
    "PromptMetadata",
    "PromptNotFoundError",
    "PromptProvider",
    "PromptRegistry",
    "PromptValidationError",
    "PromptVersion",
    "VersionNotFoundError",
    "set_log_level",
]
