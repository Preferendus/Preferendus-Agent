"""PromptRegistry, PromptHandle, and the module-level logger helpers."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Literal

from ._cache import PromptCache
from ._exceptions import VersionNotFoundError
from ._models import AuditEntry, PromptDefinition, PromptMetadata
from .providers.base import PromptProvider

logger: logging.Logger = logging.getLogger("prompt_registry")


def set_log_level(level: int | str) -> None:
    """Set the log level for the entire ``prompt_registry`` logger hierarchy.

    This covers the registry, all providers, and the cache.

    Args:
        level: A :mod:`logging` level constant (e.g. ``logging.DEBUG``)
               or its string equivalent (``"DEBUG"``, ``"INFO"`` …).

    Example::

        from src.services.prompt_registry import set_log_level
        set_log_level("DEBUG")

    """
    logging.getLogger("prompt_registry").setLevel(level)


class PromptRegistry:
    """Prompt registry with pluggable storage backend, TTL caching, and audit logging.

    Wraps a :class:`~providers.base.PromptProvider` and adds:

    - **In-memory caching** with configurable TTL (default 5 min).
    - **Audit logging** on every render (prompt, version, environment, user, timestamp).
    - **Environment-based version resolution** delegated to the provider.
    - **Sync + async API** with identical semantics.

    Args:
        provider: A :class:`PromptProvider` instance, or one of the string
                  shortcuts ``"local"`` / ``"azure"``.
        prompts_root: Root directory for the local provider (default ``"prompts"``).
        account_url: Azure Storage account URL (used with ``provider="azure"``).
        connection_string: Azure Storage connection string (used with ``provider="azure"``).
        environment: Default deployment environment for version resolution
                     (default ``"production"``).
        cache_ttl_seconds: TTL for cached metadata and templates (default 3600 s).
        user: Optional caller identity included in every audit log entry.

    Examples:
        # Local filesystem
        registry = PromptRegistry(provider="local", prompts_root="prompts")
        registry = PromptRegistry(provider=LocalPromptProvider("prompts"))

        # Azure (connection string or managed identity)
        registry = PromptRegistry(provider="azure", account_url="https://...")
        registry = PromptRegistry(provider=AzurePromptProvider(account_url="https://..."))

    """

    def __init__(
        self,
        provider: PromptProvider | Literal["local", "azure"] = "local",
        *,
        prompts_root: str | None = None,
        account_url: str | None = None,
        connection_string: str | None = None,
        environment: str = "production",
        cache_ttl_seconds: int = 3600,
        user: str | None = None,
    ) -> None:
        if isinstance(provider, str):
            provider = self._build_provider(
                provider,
                prompts_root=prompts_root,
                account_url=account_url,
                connection_string=connection_string,
            )
        self._provider = provider
        self._environment = environment
        self._cache = PromptCache(ttl_seconds=cache_ttl_seconds)
        self._user = user
        logger.info(
            "PromptRegistry ready",
            extra={
                "provider": provider.provider_name,
                "environment": environment,
                "cache_ttl_seconds": cache_ttl_seconds,
            },
        )

    @property
    def provider(self) -> PromptProvider:
        """The underlying storage backend."""
        return self._provider

    @property
    def environment(self) -> str:
        """The default deployment environment used for version resolution."""
        return self._environment



    def list_prompts(self) -> list[str]:
        """Return the names of all registered prompts."""
        return self._provider.list_prompts()

    def get_metadata(self, prompt_name: str) -> PromptMetadata:
        """Return :class:`~._models.PromptMetadata` for *prompt_name* (cached).

        Raises:
            PromptNotFoundError: If the prompt does not exist.

        """
        cache_key = f"meta:{prompt_name}"
        if (hit := self._cache.get(cache_key)) is not None:
            return hit
        meta = self._provider.get_metadata(prompt_name)
        self._cache.set(cache_key, meta)
        return meta

    def get_prompt(
        self,
        prompt_name: str,
        version: str | None = None,
        environment: str | None = None,
    ) -> PromptDefinition:
        """Load and return a :class:`~._models.PromptDefinition` (cached).

        Args:
            prompt_name: Name of the prompt.
            version: Explicit version override. When omitted, the version is
                     resolved from the environment mapping.
            environment: Deployment environment for version resolution.
                         Falls back to the registry default when omitted.

        Raises:
            PromptNotFoundError, VersionNotFoundError

        """
        if environment is not None:
            logger.warning(
                "Explicit environment passed to get_prompt; environment mapping is bypassed.",
                extra={"prompt_name": prompt_name, "provided env": environment, "environment": self._environment},
            )
        env: str = environment or self._environment

        if version is not None:
            logger.warning(
                "Explicit version passed to get_prompt; environment mapping is bypassed.",
                extra={"prompt_name": prompt_name, "version": version, "environment": env},
            )

        meta = self.get_metadata(prompt_name)
        resolved_version = version or self._resolve_version(prompt_name, env)
        cache_key = f"tpl:{prompt_name}:{resolved_version}"
        if (hit := self._cache.get(cache_key)) is not None:
            return hit
        text = self._provider.load_template(prompt_name, resolved_version)
        prompt_def = PromptDefinition(metadata=meta, version=resolved_version, template_text=text)
        self._cache.set(cache_key, prompt_def)
        logger.info("Loaded prompt", extra={"prompt_name": prompt_name, "version": resolved_version})
        return prompt_def

    def render(
        self,
        prompt_name: str,
        version: str | None = None,
        environment: str | None = None,
        user: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Render a prompt template and emit an audit log entry.

        Args:
            prompt_name: Name of the prompt.
            version: Explicit version override (skips environment lookup).
            environment: Deployment environment for version resolution.
                         Falls back to the registry's default environment.
            user: Caller identity for the audit entry.
            **kwargs: Jinja2 template variables.

        Raises:
            PromptNotFoundError, VersionNotFoundError, jinja2.UndefinedError

        """
        env: str = environment or self._environment
        resolved: str = version or self._resolve_version(prompt_name, env)
        defn: PromptDefinition = self.get_prompt(
            prompt_name, version=version, environment=environment
        )
        result = defn.render(**kwargs)
        self._write_audit(prompt_name, resolved, env, user or self._user, defn.metadata.model)
        return result

    def get(
        self,
        prompt_name: str,
        version: str | None = None,
        environment: str | None = None,
    ) -> PromptHandle:
        """Return a :class:`PromptHandle` scoped to *prompt_name*.

        Args:
            prompt_name: Name of the prompt.
            version: Pin the handle to a specific version.  Every call that
                     does not supply its own version will use this value and
                     a warning is emitted at creation time.
            environment: Override the deployment environment used for version
                         resolution on this handle.

        Raises:
            PromptNotFoundError: If the prompt does not exist.
            VersionNotFoundError: If *version* is supplied but does not exist.

        """
        meta: PromptMetadata = self.get_metadata(prompt_name)  # validates existence + caches
        if environment is not None:
            logger.warning(
                "Explicit environment passed to get_prompt; environment mapping is bypassed.",
                extra={"prompt_name": prompt_name, "provided env": environment, "environment": self._environment},
            )
        effective_environment = environment or self._environment
        if version is not None:
            logger.warning(
                "Pinned version passed to get(); environment mapping is bypassed for default resolution.",
                extra={
                    "prompt_name": prompt_name,
                    "version": version,
                    "environment": effective_environment,
                },
            )
            available: list[str] = [v.version for v in meta.versions]
            if version not in available:
                raise VersionNotFoundError(prompt_name, version, available)
        else:
            # Validate that the target environment has an explicit mapping.
            self._resolve_version(prompt_name, effective_environment)
        return PromptHandle(
            prompt_name, self, default_version=version, environment=environment
        )

    def invalidate_cache(self, prompt_name: str | None = None) -> None:
        """Invalidate cached entries.

        Args:
            prompt_name: When given, only invalidates entries for that prompt.
                         Pass ``None`` to clear the entire cache.

        """
        if prompt_name:
            self._cache.invalidate(f"meta:{prompt_name}")
            self._cache.invalidate(f"tpl:{prompt_name}:")
        else:
            self._cache.invalidate()
        logger.debug("Cache invalidated", extra={"prompt_name": prompt_name})

    # ------------------------------------------------------------------
    # Async public API
    # ------------------------------------------------------------------

    async def aget_metadata(self, prompt_name: str) -> PromptMetadata:
        """Async version of :meth:`get_metadata`."""
        cache_key: str = f"meta:{prompt_name}"
        if (hit := self._cache.get(cache_key)) is not None:
            return hit
        meta: PromptMetadata = await self._provider.aget_metadata(prompt_name)
        self._cache.set(cache_key, meta)
        return meta

    async def aget_prompt(
        self,
        prompt_name: str,
        version: str | None = None,
        environment: str | None = None,
    ) -> PromptDefinition:
        """Async version of :meth:`get_prompt`."""
        meta: PromptMetadata = await self.aget_metadata(prompt_name)
        if environment is not None:
            logger.warning(
                "Explicit environment passed to get_prompt; environment mapping is bypassed.",
                extra={"prompt_name": prompt_name, "provided env": environment, "environment": self._environment},
            )
        env: str = environment or self._environment
        if version is not None:
            logger.warning(
                "Explicit version passed to aget_prompt; environment mapping is bypassed.",
                extra={"prompt_name": prompt_name, "version": version, "environment": env},
            )
        resolved: str = version or await self._aresolve_version(prompt_name, env)
        cache_key = f"tpl:{prompt_name}:{resolved}"
        if (hit := self._cache.get(cache_key)) is not None:
            return hit
        text: str = await self._provider.aload_template(prompt_name, resolved)
        defn = PromptDefinition(metadata=meta, version=resolved, template_text=text)
        self._cache.set(cache_key, defn)
        logger.info(
            "Loaded prompt (async)", extra={"prompt_name": prompt_name, "version": resolved}
        )
        return defn

    async def arender(
        self,
        prompt_name: str,
        version: str | None = None,
        environment: str | None = None,
        user: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Async version of :meth:`render`."""
        env = environment or self._environment
        resolved = version or await self._aresolve_version(prompt_name, env)
        defn: PromptDefinition = await self.aget_prompt(prompt_name, resolved)
        result: str = await defn.arender(**kwargs)
        self._write_audit(prompt_name, resolved, env, user or self._user, defn.metadata.model)
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_version(self, prompt_name: str, environment: str) -> str:
        return self._provider.resolve_version(prompt_name, environment)

    async def _aresolve_version(self, prompt_name: str, environment: str) -> str:
        return await self._provider.aresolve_version(prompt_name, environment)

    def _write_audit(
        self,
        prompt_name: str,
        version: str,
        environment: str,
        user: str | None,
        model: str | None,
    ) -> None:
        entry = AuditEntry(
            prompt=prompt_name,
            version=version,
            environment=environment,
            user=user,
            timestamp=datetime.now(tz=timezone.utc),
            model=model,
            provider=self._provider.provider_name,
        )
        logger.info(
            "Prompt audit",
            extra={
                "prompt": entry.prompt,
                "version": entry.version,
                "environment": entry.environment,
                "user": entry.user,
                "timestamp": entry.timestamp.isoformat(),
                "model": entry.model,
                "provider": entry.provider,
            },
        )

    @staticmethod
    def _build_provider(
        name: str,
        *,
        prompts_root: str | None,
        account_url: str | None,
        connection_string: str | None,
    ) -> PromptProvider:
        if name == "local":
            from .providers.local import LocalPromptProvider

            return LocalPromptProvider(prompts_root or "prompts")
        if name == "azure":
            from .providers.azure import AzurePromptProvider

            return AzurePromptProvider(
                account_url=account_url,
                connection_string=connection_string,
            )
        raise ValueError(f"Unknown provider '{name}'. Choose 'local' or 'azure'.")


# ---------------------------------------------------------------------------
# Single-prompt handle
# ---------------------------------------------------------------------------


class PromptHandle:
    """A focused interface for a single registered prompt.

    Obtain instances via :meth:`PromptRegistry.get` rather than constructing
    directly.  All operations delegate to the shared registry so there is no
    duplication of I/O, caching, or audit logic.

    Version resolution order (highest priority first):

    1. Per-call ``version=`` argument.
    2. ``default_version`` set on this handle (emits a warning at creation).
    3. Environment-based lookup via the provider (handle or registry environment).

    Example::

        registry = PromptRegistry(provider="local", prompts_root="prompts")

        # Unpinned — always resolves through the environment
        borehole = registry.get("borehole_extraction")

        # Pinned — locked to v1.0.0 (warning emitted)
        pinned = registry.get("borehole_extraction", version="v1.0.0")

        text = borehole.render(document_text="…")
        defn = borehole.get()
        meta = borehole.metadata
    """

    def __init__(
        self,
        name: str,
        registry: PromptRegistry,
        default_version: str | None = None,
        environment: str | None = None,
    ) -> None:
        self._name = name
        self._registry = registry
        self._default_version = default_version
        self._environment = environment
        if default_version is not None:
            logger.warning(
                "PromptHandle created with a pinned version; "
                "environment mapping updates will be ignored for this handle.",
                extra={"prompt_name": name, "pinned_version": default_version},
            )

    # -- identity ------------------------------------------------------------

    @property
    def name(self) -> str:
        """The prompt name this handle is scoped to."""
        return self._name

    @property
    def default_version(self) -> str | None:
        """The version this handle is pinned to, or ``None`` for environment-based resolution."""
        return self._default_version

    @property
    def metadata(self) -> PromptMetadata:
        """Live metadata from the registry (cached)."""
        return self._registry.get_metadata(self._name)

    # -- primary sync API ----------------------------------------------------

    def get(self, version: str | None = None) -> PromptDefinition:
        """Return a :class:`~._models.PromptDefinition`.

        Args:
            version: Per-call override.  Falls back to ``default_version``,
                     then to environment-based resolution.

        """
        return self._registry.get_prompt(self._name, self._resolve(version))

    def render(self, version: str | None = None, user: str | None = None, **kwargs: Any) -> str:
        """Render the prompt template and emit an audit entry.

        Args:
            version: Per-call version override.
            user: Caller identity for the audit log.
            **kwargs: Jinja2 template variables.

        """
        resolved = self._resolve(version)
        return self._registry.render(
            self._name,
            version=resolved,
            environment=self._effective_env(),
            user=user,
            **kwargs,
        )

    # -- async API -----------------------------------------------------------

    async def aget(self, version: str | None = None) -> PromptDefinition:
        """Async version of :meth:`get`."""
        return await self._registry.aget_prompt(self._name, self._resolve(version))

    async def arender(
        self, version: str | None = None, user: str | None = None, **kwargs: Any
    ) -> str:
        """Async version of :meth:`render`."""
        resolved: str | None = self._resolve(version)
        return await self._registry.arender(
            self._name,
            version=resolved,
            environment=self._effective_env(),
            user=user,
            **kwargs,
        )

    # -- helpers -------------------------------------------------------------

    def _effective_env(self) -> str:
        return self._environment or self._registry.environment

    def _resolve(self, per_call_version: str | None) -> str | None:
        """Return the version to use, or None to let the registry resolve by environment."""
        if per_call_version is not None:
            return per_call_version
        if self._default_version is not None:
            return self._default_version
        # Let the registry resolve via environment
        return self._registry._resolve_version(self._name, self._effective_env())

    def __repr__(self) -> str:
        parts = [f"name={self._name!r}"]
        if self._default_version:
            parts.append(f"pinned={self._default_version!r}")
        if self._environment:
            parts.append(f"env={self._environment!r}")
        return f"PromptHandle({', '.join(parts)})"
