from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from .._exceptions import PromptNotFoundError, PromptValidationError, VersionNotFoundError
from .._models import PromptMetadata, PromptVersion
from .base import PromptProvider

logger = logging.getLogger("prompt_registry.providers.local")


class LocalPromptProvider(PromptProvider):
    """Filesystem-backed prompt provider.

    Reads metadata from ``config.yaml`` and templates from ``prompt.jinja2``
    files.  Validates the full directory structure eagerly on instantiation
    so misconfigured prompts are caught at startup rather than at call time.

    Directory layout::

        <prompts_root>/
        └── <prompt_name>/
            ├── config.yaml
            ├── v1.0.0/
            │   └── prompt.jinja2
            └── v1.1.0/
                └── prompt.jinja2

    Args:
        prompts_root: Path to the root directory that contains one
                      subdirectory per prompt.
    """

    def __init__(self, prompts_root: str | Path) -> None:
        self._root = Path(prompts_root).resolve()
        if not self._root.is_dir():
            raise PromptValidationError(
                "<root>", f"Prompts root '{self._root}' does not exist."
            )
        self._eager_scan()

    @property
    def provider_name(self) -> str:
        return "local"

    # ------------------------------------------------------------------
    # PromptProvider implementation
    # ------------------------------------------------------------------

    def list_prompts(self) -> list[str]:
        return [
            child.name
            for child in sorted(self._root.iterdir())
            if child.is_dir() and (child / "config.yaml").exists()
        ]

    def get_metadata(self, prompt_name: str) -> PromptMetadata:
        config_path = self._root / prompt_name / "config.yaml"
        if not config_path.exists():
            raise PromptNotFoundError(prompt_name, self.provider_name)
        metadata = self._parse_config(prompt_name, config_path)
        self._validate_structure(prompt_name, self._root / prompt_name, metadata)
        return metadata

    def load_template(self, prompt_name: str, version: str) -> str:
        prompt_dir = self._root / prompt_name
        if not prompt_dir.is_dir():
            raise PromptNotFoundError(prompt_name, self.provider_name)
        template_path = prompt_dir / version / "prompt.jinja2"
        if not template_path.exists():
            available = [v.version for v in self.get_metadata(prompt_name).versions]
            raise VersionNotFoundError(prompt_name, version, available)
        logger.debug(
            "Loading template",
            extra={"prompt_name": prompt_name, "version": version},
        )
        return template_path.read_text(encoding="utf-8")

    def resolve_version(self, prompt_name: str, environment: str) -> str:
        """Return the version mapped to *environment*."""
        metadata = self.get_metadata(prompt_name)
        if environment in metadata.environments:
            return metadata.environments[environment]
        raise PromptValidationError(
            prompt_name,
            f"No version mapped for environment '{environment}'. "
            "Add an environments.<environment>: <version> mapping in config.yaml.",
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _eager_scan(self) -> None:
        """Validate every prompt directory on startup and log each one."""
        for child in sorted(self._root.iterdir()):
            if not child.is_dir():
                continue
            config_path = child / "config.yaml"
            if not config_path.exists():
                logger.debug(
                    "Skipping directory without config.yaml",
                    extra={"path": str(child)},
                )
                continue
            metadata = self._parse_config(child.name, config_path)
            self._validate_structure(child.name, child, metadata)
            logger.info(
                "Registered prompt",
                extra={
                    "prompt_name": child.name,
                    "mapped_environments": sorted(metadata.environments.keys()),
                },
            )

    @staticmethod
    def _parse_config(prompt_name: str, config_path: Path) -> PromptMetadata:
        try:
            raw: Any = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise PromptValidationError(prompt_name, f"YAML parse error: {exc}") from exc

        if not isinstance(raw, dict):
            raise PromptValidationError(prompt_name, "config.yaml must be a YAML mapping.")

        required = {"name", "description", "owner", "environments"}
        missing = required - raw.keys()
        if missing:
            raise PromptValidationError(
                prompt_name, f"config.yaml missing required keys: {sorted(missing)}"
            )

        environments_raw = raw.get("environments")
        if not isinstance(environments_raw, dict) or not environments_raw:
            raise PromptValidationError(
                prompt_name,
                "config.yaml 'environments' must be a non-empty mapping of environment to version.",
            )

        environments = {
            str(env): str(version) for env, version in environments_raw.items()
        }

        versions = tuple(
            PromptVersion(
                version=v["version"],
                status=v.get("status", "unknown"),
                notes=v.get("notes", ""),
            )
            for v in raw.get("versions", [])
        )

        created_raw = raw.get("created_at")
        created_at: date | None = created_raw if isinstance(created_raw, date) else None

        return PromptMetadata(
            name=raw["name"],
            description=raw["description"],
            owner=raw["owner"],
            tags=tuple(raw.get("tags", [])),
            created_at=created_at,
            versions=versions,
            model=raw.get("model"),
            created_by=raw.get("created_by"),
            environments=environments,
        )

    @staticmethod
    def _validate_structure(
        prompt_name: str, prompt_dir: Path, metadata: PromptMetadata
    ) -> None:
        for v in metadata.versions:
            version_dir = prompt_dir / v.version
            if not version_dir.is_dir():
                raise PromptValidationError(
                    prompt_name,
                    f"Version directory '{version_dir}' declared in config.yaml does not exist.",
                )
            if not (version_dir / "prompt.jinja2").exists():
                raise PromptValidationError(
                    prompt_name,
                    f"Template file '{version_dir / 'prompt.jinja2'}' is missing.",
                )
        declared_versions = {v.version for v in metadata.versions}
        for env, version in metadata.environments.items():
            if version not in declared_versions:
                raise PromptValidationError(
                    prompt_name,
                    f"Environment '{env}' maps to '{version}', which is not declared in versions.",
                )
            if not (prompt_dir / version).is_dir():
                raise PromptValidationError(
                    prompt_name,
                    f"Environment '{env}' maps to '{version}', but directory '{prompt_dir / version}' does not exist.",
                )
