"""Unit tests for the PromptRegistry package."""

from __future__ import annotations

import logging
import textwrap
import time
from pathlib import Path

import pytest
import yaml

from src.services.prompt_registry import (
    AuditEntry,
    LocalPromptProvider,
    PromptDefinition,
    PromptHandle,
    PromptMetadata,
    PromptNotFoundError,
    PromptProvider,
    PromptRegistry,
    PromptValidationError,
    VersionNotFoundError,
    set_log_level,
)
from src.services.prompt_registry._cache import PromptCache

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

BOREHOLE_V1 = textwrap.dedent("""\
    Extract boreholes from: {{ document_text }}
    {% if project_name is defined %}Project: {{ project_name }}{% endif %}
""")

BOREHOLE_V2 = textwrap.dedent("""\
    [v1.1.0] Extract boreholes from: {{ document_text }}
""")

SOIL_TEMPLATE = textwrap.dedent("""\
    Classify soil: {{ soil_description }}
""")


def _write_template(version_dir: Path, content: str) -> None:
    version_dir.mkdir(parents=True, exist_ok=True)
    (version_dir / "prompt.jinja2").write_text(content, encoding="utf-8")


def _write_config(prompt_dir: Path, data: dict) -> None:
    (prompt_dir / "config.yaml").write_text(yaml.dump(data), encoding="utf-8")


@pytest.fixture()
def prompts_root(tmp_path: Path) -> Path:
    """A valid prompts root with two prompts."""
    bh = tmp_path / "borehole_extraction"
    bh.mkdir()
    _write_config(
        bh,
        {
            "name": "borehole_extraction",
            "description": "Extract boreholes.",
            "owner": "DS Team",
            "tags": ["geo"],
            "versions": [
                {"version": "v1.0.0", "status": "archived", "notes": "First version."},
                {"version": "v1.1.0", "status": "active", "notes": "Improved."},
            ],
            "environments": {"production": "v1.1.0", "staging": "v1.0.0"},
        },
    )
    _write_template(bh / "v1.0.0", BOREHOLE_V1)
    _write_template(bh / "v1.1.0", BOREHOLE_V2)

    sc = tmp_path / "soil_classification"
    sc.mkdir()
    _write_config(
        sc,
        {
            "name": "soil_classification",
            "description": "Classify soil.",
            "owner": "DS Team",
            "versions": [{"version": "v1.0.0", "status": "active", "notes": ""}],
            "environments": {"production": "v1.0.0"},
        },
    )
    _write_template(sc / "v1.0.0", SOIL_TEMPLATE)

    return tmp_path


@pytest.fixture()
def provider(prompts_root: Path) -> LocalPromptProvider:
    return LocalPromptProvider(prompts_root)


@pytest.fixture()
def registry(provider: LocalPromptProvider) -> PromptRegistry:
    return PromptRegistry(provider=provider)


# ---------------------------------------------------------------------------
# Provider interface
# ---------------------------------------------------------------------------


class TestLocalPromptProvider:
    def test_implements_provider_interface(self, provider: LocalPromptProvider) -> None:
        assert isinstance(provider, PromptProvider)

    def test_provider_name(self, provider: LocalPromptProvider) -> None:
        assert provider.provider_name == "local"

    def test_list_prompts(self, provider: LocalPromptProvider) -> None:
        assert sorted(provider.list_prompts()) == ["borehole_extraction", "soil_classification"]

    def test_get_metadata_returns_metadata(self, provider: LocalPromptProvider) -> None:
        assert isinstance(provider.get_metadata("borehole_extraction"), PromptMetadata)

    def test_load_template_returns_text(self, provider: LocalPromptProvider) -> None:
        assert "{{ document_text }}" in provider.load_template("borehole_extraction", "v1.0.0")

    def test_resolve_version_from_environment(self, provider: LocalPromptProvider) -> None:
        assert provider.resolve_version("borehole_extraction", "staging") == "v1.0.0"

    def test_resolve_version_missing_environment_raises(
        self, provider: LocalPromptProvider
    ) -> None:
        with pytest.raises(PromptValidationError, match="No version mapped for environment"):
            provider.resolve_version("borehole_extraction", "qa")

    def test_nonexistent_root_raises(self, tmp_path: Path) -> None:
        with pytest.raises(PromptValidationError):
            LocalPromptProvider(tmp_path / "does_not_exist")

    def test_missing_config_dir_skipped(self, tmp_path: Path) -> None:
        (tmp_path / "orphan").mkdir()
        assert "orphan" not in LocalPromptProvider(tmp_path).list_prompts()

    def test_invalid_config_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad_prompt"
        bad.mkdir()
        (bad / "config.yaml").write_text("name: bad_prompt\n", encoding="utf-8")
        with pytest.raises(PromptValidationError, match="missing required keys"):
            LocalPromptProvider(tmp_path)

    def test_missing_version_dir_raises(self, tmp_path: Path) -> None:
        ghost = tmp_path / "ghost_prompt"
        ghost.mkdir()
        _write_config(
            ghost,
            {
                "name": "ghost_prompt",
                "description": "Ghost.",
                "owner": "Nobody",
                "versions": [{"version": "v1.0.0", "status": "active", "notes": ""}],
                "environments": {"production": "v1.0.0"},
            },
        )
        with pytest.raises(PromptValidationError, match="does not exist"):
            LocalPromptProvider(tmp_path)


# ---------------------------------------------------------------------------
# PromptRegistry — string shortcut
# ---------------------------------------------------------------------------


class TestRegistryStringProvider:
    def test_provider_local_shortcut(self, prompts_root: Path) -> None:
        r = PromptRegistry(provider="local", prompts_root=str(prompts_root))
        assert r.provider.provider_name == "local"

    def test_invalid_provider_string_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown provider"):
            PromptRegistry(provider="s3")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Metadata loading
# ---------------------------------------------------------------------------


class TestMetadataLoading:
    def test_lists_all_prompts(self, registry: PromptRegistry) -> None:
        assert sorted(registry.list_prompts()) == ["borehole_extraction", "soil_classification"]

    def test_metadata_name(self, registry: PromptRegistry) -> None:
        assert registry.get_metadata("borehole_extraction").name == "borehole_extraction"

    def test_metadata_environment_mapping(self, registry: PromptRegistry) -> None:
        assert registry.get_metadata("borehole_extraction").environments["production"] == "v1.1.0"

    def test_metadata_versions_count(self, registry: PromptRegistry) -> None:
        assert len(registry.get_metadata("borehole_extraction").versions) == 2

    def test_metadata_tags(self, registry: PromptRegistry) -> None:
        assert "geo" in registry.get_metadata("borehole_extraction").tags

    def test_metadata_environments(self, registry: PromptRegistry) -> None:
        envs = registry.get_metadata("borehole_extraction").environments
        assert envs["production"] == "v1.1.0"
        assert envs["staging"] == "v1.0.0"

    def test_metadata_is_frozen(self, registry: PromptRegistry) -> None:
        meta = registry.get_metadata("borehole_extraction")
        with pytest.raises((AttributeError, TypeError)):
            meta.name = "changed"  # type: ignore[misc]

    def test_metadata_is_cached(self, registry: PromptRegistry) -> None:
        m1 = registry.get_metadata("borehole_extraction")
        m2 = registry.get_metadata("borehole_extraction")
        assert m1 is m2


# ---------------------------------------------------------------------------
# Active / specific version loading
# ---------------------------------------------------------------------------


class TestVersionLoading:
    def test_get_prompt_returns_definition(self, registry: PromptRegistry) -> None:
        assert isinstance(registry.get_prompt("borehole_extraction"), PromptDefinition)

    def test_get_prompt_uses_default_environment_mapping(self, registry: PromptRegistry) -> None:
        assert registry.get_prompt("borehole_extraction").version == "v1.1.0"

    def test_get_prompt_uses_explicit_environment_mapping(self, registry: PromptRegistry) -> None:
        assert registry.get_prompt("borehole_extraction", environment="staging").version == "v1.0.0"

    def test_get_prompt_is_cached(self, registry: PromptRegistry) -> None:
        assert registry.get_prompt("borehole_extraction") is registry.get_prompt("borehole_extraction")

    def test_load_archived_version(self, registry: PromptRegistry) -> None:
        assert registry.get_prompt("borehole_extraction", version="v1.0.0").version == "v1.0.0"

    def test_get_prompt_explicit_version_warns(
        self, registry: PromptRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="prompt_registry"):
            registry.get_prompt("borehole_extraction", version="v1.0.0")
        assert any("bypassed" in msg.lower() for msg in caplog.messages)


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


class TestErrorCases:
    def test_prompt_not_found_raises(self, registry: PromptRegistry) -> None:
        with pytest.raises(PromptNotFoundError):
            registry.get_prompt("nonexistent")

    def test_prompt_not_found_error_attributes(self, registry: PromptRegistry) -> None:
        with pytest.raises(PromptNotFoundError) as exc_info:
            registry.get_prompt("nonexistent")
        assert exc_info.value.prompt_name == "nonexistent"
        assert exc_info.value.provider == "local"

    def test_unknown_version_raises(self, registry: PromptRegistry) -> None:
        with pytest.raises(VersionNotFoundError):
            registry.get_prompt("borehole_extraction", version="v9.9.9")

    def test_version_not_found_error_attributes(self, registry: PromptRegistry) -> None:
        with pytest.raises(VersionNotFoundError) as exc_info:
            registry.get_prompt("borehole_extraction", version="v9.9.9")
        assert exc_info.value.version == "v9.9.9"
        assert "v1.0.0" in exc_info.value.available


# ---------------------------------------------------------------------------
# Jinja2 rendering
# ---------------------------------------------------------------------------


class TestJinja2Rendering:
    def test_render_substitutes_variable(self, registry: PromptRegistry) -> None:
        assert "Sample text." in registry.render("borehole_extraction", document_text="Sample text.")

    def test_render_optional_variable_included(self, registry: PromptRegistry) -> None:
        result = registry.render(
            "borehole_extraction", version="v1.0.0", document_text="R.", project_name="Alpha"
        )
        assert "Alpha" in result

    def test_render_optional_variable_omitted(self, registry: PromptRegistry) -> None:
        result = registry.render("borehole_extraction", version="v1.0.0", document_text="R.")
        assert "project_name" not in result

    def test_render_undefined_required_variable_raises(self, registry: PromptRegistry) -> None:
        from jinja2 import UndefinedError

        with pytest.raises(UndefinedError):
            registry.render("borehole_extraction")

    def test_definition_render_method(self, registry: PromptRegistry) -> None:
        defn = registry.get_prompt("soil_classification")
        assert "Dense clay." in defn.render(soil_description="Dense clay.")


# ---------------------------------------------------------------------------
# PromptHandle
# ---------------------------------------------------------------------------


class TestPromptHandle:
    def test_get_returns_handle(self, registry: PromptRegistry) -> None:
        assert isinstance(registry.get("borehole_extraction"), PromptHandle)

    def test_handle_name(self, registry: PromptRegistry) -> None:
        assert registry.get("borehole_extraction").name == "borehole_extraction"

    def test_handle_metadata(self, registry: PromptRegistry) -> None:
        assert registry.get("borehole_extraction").metadata.environments["production"] == "v1.1.0"

    def test_handle_get_environment_mapped_version(self, registry: PromptRegistry) -> None:
        assert registry.get("borehole_extraction").get().version == "v1.1.0"

    def test_handle_get_specific_version(self, registry: PromptRegistry) -> None:
        assert registry.get("borehole_extraction").get(version="v1.0.0").version == "v1.0.0"

    def test_handle_render(self, registry: PromptRegistry) -> None:
        assert "Test." in registry.get("borehole_extraction").render(document_text="Test.")

    def test_handle_unknown_prompt_raises(self, registry: PromptRegistry) -> None:
        with pytest.raises(PromptNotFoundError):
            registry.get("nonexistent")

    def test_handle_repr_contains_name(self, registry: PromptRegistry) -> None:
        assert "borehole_extraction" in repr(registry.get("borehole_extraction"))

    # -- default_version / pinning -------------------------------------------

    def test_pinned_handle_default_version(self, registry: PromptRegistry) -> None:
        assert registry.get("borehole_extraction", version="v1.0.0").default_version == "v1.0.0"

    def test_pinned_handle_uses_default_version(self, registry: PromptRegistry) -> None:
        assert registry.get("borehole_extraction", version="v1.0.0").get().version == "v1.0.0"

    def test_per_call_version_overrides_default(self, registry: PromptRegistry) -> None:
        handle = registry.get("borehole_extraction", version="v1.0.0")
        assert handle.get(version="v1.1.0").version == "v1.1.0"

    def test_default_version_none_for_unpinned(self, registry: PromptRegistry) -> None:
        assert registry.get("borehole_extraction").default_version is None

    def test_invalid_default_version_raises(self, registry: PromptRegistry) -> None:
        with pytest.raises(VersionNotFoundError):
            registry.get("borehole_extraction", version="v9.9.9")

    def test_pinned_handle_warns(
        self, registry: PromptRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="prompt_registry"):
            registry.get("borehole_extraction", version="v1.0.0")
        assert any("pinned" in msg.lower() for msg in caplog.messages)

    def test_get_with_explicit_version_warns(
        self, registry: PromptRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="prompt_registry"):
            registry.get("borehole_extraction", version="v1.0.0")
        assert any("bypassed" in msg.lower() for msg in caplog.messages)

    def test_unpinned_handle_no_warning(
        self, registry: PromptRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="prompt_registry"):
            registry.get("borehole_extraction")
        assert not any("pinned" in msg.lower() for msg in caplog.messages)

    def test_pinned_repr_includes_version(self, registry: PromptRegistry) -> None:
        assert "pinned='v1.0.0'" in repr(registry.get("borehole_extraction", version="v1.0.0"))

    # -- environment override ------------------------------------------------

    def test_handle_environment_override(self, registry: PromptRegistry) -> None:
        # staging maps to v1.0.0 in the test config.yaml environments section
        assert registry.get("borehole_extraction", environment="staging").get().version == "v1.0.0"

    def test_handle_env_repr(self, registry: PromptRegistry) -> None:
        assert "env='staging'" in repr(registry.get("borehole_extraction", environment="staging"))


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


class TestPromptCache:
    def test_cache_hit(self) -> None:
        cache = PromptCache(ttl_seconds=60)
        cache.set("key", "value")
        assert cache.get("key") == "value"

    def test_cache_miss(self) -> None:
        assert PromptCache(ttl_seconds=60).get("missing") is None

    def test_cache_expiry(self) -> None:
        cache = PromptCache(ttl_seconds=0)
        cache.set("key", "value")
        time.sleep(0.01)
        assert cache.get("key") is None

    def test_cache_invalidate_prefix(self) -> None:
        cache = PromptCache(ttl_seconds=60)
        cache.set("meta:foo", "meta")
        cache.set("tpl:foo:v1", "tpl")
        cache.set("meta:bar", "other")
        cache.invalidate("meta:foo")
        assert cache.get("meta:foo") is None
        assert cache.get("meta:bar") == "other"

    def test_cache_invalidate_all(self) -> None:
        cache = PromptCache(ttl_seconds=60)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.invalidate()
        assert len(cache) == 0

    def test_registry_invalidate_prompt(self, registry: PromptRegistry) -> None:
        m1 = registry.get_metadata("borehole_extraction")
        registry.invalidate_cache("borehole_extraction")
        m2 = registry.get_metadata("borehole_extraction")
        assert m1 is not m2  # fresh load after invalidation

    def test_registry_invalidate_all(self, registry: PromptRegistry) -> None:
        registry.get_metadata("borehole_extraction")
        registry.invalidate_cache()
        assert len(registry._cache) == 0


# ---------------------------------------------------------------------------
# Audit logging
# ---------------------------------------------------------------------------


class TestAuditLogging:
    def test_render_emits_audit_log(
        self, registry: PromptRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger="prompt_registry"):
            registry.render("borehole_extraction", document_text="Report.")
        assert any("Prompt audit" in msg for msg in caplog.messages)

    def test_audit_record_contains_prompt_name(
        self, registry: PromptRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger="prompt_registry"):
            registry.render("borehole_extraction", document_text="R.")
        records = [r for r in caplog.records if "Prompt audit" in r.getMessage()]
        assert records[0].__dict__["prompt"] == "borehole_extraction"

    def test_audit_record_contains_environment(
        self, registry: PromptRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger="prompt_registry"):
            registry.render("borehole_extraction", document_text="R.", environment="staging")
        records = [r for r in caplog.records if "Prompt audit" in r.getMessage()]
        assert records[0].__dict__["environment"] == "staging"

    def test_audit_record_contains_user(
        self, registry: PromptRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger="prompt_registry"):
            registry.render("borehole_extraction", document_text="R.", user="wietse.ten.dam")
        records = [r for r in caplog.records if "Prompt audit" in r.getMessage()]
        assert records[0].__dict__["user"] == "wietse.ten.dam"

    def test_registry_level_user_propagates(self, prompts_root: Path) -> None:
        r = PromptRegistry(provider=LocalPromptProvider(prompts_root), user="system")
        r.render("borehole_extraction", document_text="R.")  # must not raise


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------


class TestLogger:
    def test_set_log_level_int(self) -> None:
        set_log_level(logging.DEBUG)
        assert logging.getLogger("prompt_registry").level == logging.DEBUG

    def test_set_log_level_string(self) -> None:
        set_log_level("WARNING")
        assert logging.getLogger("prompt_registry").level == logging.WARNING

    def test_registry_logs_ready(
        self, prompts_root: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        set_log_level(logging.INFO)
        with caplog.at_level(logging.INFO, logger="prompt_registry"):
            PromptRegistry(provider=LocalPromptProvider(prompts_root))
        assert any("PromptRegistry ready" in msg for msg in caplog.messages)

    def test_local_provider_logs_registered_prompt(
        self, prompts_root: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        set_log_level(logging.INFO)
        with caplog.at_level(logging.INFO, logger="prompt_registry"):
            LocalPromptProvider(prompts_root)
        assert any("Registered prompt" in msg for msg in caplog.messages)
