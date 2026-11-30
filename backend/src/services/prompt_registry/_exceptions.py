from __future__ import annotations


class PromptNotFoundError(KeyError):
    """Raised when a requested prompt name does not exist in the registry."""

    def __init__(self, prompt_name: str, provider: str) -> None:
        self.prompt_name = prompt_name
        self.provider = provider
        super().__init__(
            f"Prompt '{prompt_name}' not found via provider '{provider}'. "
            f"Ensure the prompt directory and config.yaml exist."
        )


class VersionNotFoundError(KeyError):
    """Raised when a requested version does not exist for a prompt."""

    def __init__(self, prompt_name: str, version: str, available: list[str]) -> None:
        self.prompt_name = prompt_name
        self.version = version
        self.available = available
        super().__init__(
            f"Version '{version}' not found for prompt '{prompt_name}'. "
            f"Available: {available}"
        )


class PromptValidationError(ValueError):
    """Raised when a prompt's folder structure or config.yaml fails validation."""

    def __init__(self, prompt_name: str, reason: str) -> None:
        self.prompt_name = prompt_name
        self.reason = reason
        super().__init__(f"Validation failed for prompt '{prompt_name}': {reason}")
