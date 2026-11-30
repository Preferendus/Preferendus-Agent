# Prompt Registry

A file-system-backed prompt management system for LLM applications.  
Designed for LLMOps environments and extensible to database-backed storage, experimentation, and A/B testing.

---

## Architecture Overview

```
backend/
├── prompts/                        ← prompts root (configurable path)
│   ├── ellicitor_chat/
│   │   ├── config.yaml             ← prompt metadata & version registry
│   │   ├── v1.0.0/
│   │   │   └── prompt.jinja2       ← Jinja2 template
│   │   └── v1.1.0/
│   │       └── prompt.jinja2
│   └── ...
└── src/services/
    └── prompt_registry.py          ← PromptRegistry + dataclasses + exceptions
```

### Key components

| Component | Responsibility |
|---|---|
| `PromptRegistry` | Discovery, validation, loading, caching |
| `PromptMetadata` | Parsed `config.yaml` (frozen dataclass) |
| `PromptVersion` | Single version entry (frozen dataclass) |
| `PromptDefinition` | Resolved template + `render()` method |
| `PromptNotFoundError` | Unknown prompt name |
| `VersionNotFoundError` | Unknown version string |
| `PromptValidationError` | Structural / YAML errors at startup |

---

## Adding a New Prompt

1. Create a directory under `prompts/` with the prompt name (snake_case):

   ```
   prompts/my_new_prompt/
   ```

2. Create `config.yaml`:

   ```yaml
   name: my_new_prompt
   description: What this prompt does.
   owner: Your Team
    environments:
       production: v1.0.0
   tags:
     - your-tag
   created_at: 2026-08-10

   versions:
     - version: v1.0.0
       status: active
       notes: First version.
   ```

3. Create the template:

   ```
   prompts/my_new_prompt/v1.0.0/prompt.jinja2
   ```

4. The registry will discover it automatically on next initialisation — no code changes required.

---

## Versioning Strategy

- Versions follow **semantic versioning** prefixed with `v` (e.g. `v1.2.0`).
- Bump the **minor** version for improvements that stay backward-compatible with existing callers.
- Bump the **major** version for breaking changes to the expected output schema.
- Set `status: archived` on old versions; never delete them — this preserves audit trails.
- Configure explicit deployment mappings under `environments` (for example `production`, `staging`).
- Every environment used by callers must be mapped to a declared version.

---

## Usage Examples

```python
from pathlib import Path
from services.prompt_registry import PromptRegistry, set_log_level
import logging

# Adjust log verbosity for this module
set_log_level(logging.DEBUG)

registry = PromptRegistry(Path("prompts"))

# Load the version mapped to the default environment ("production" by default)
prompt = registry.get_prompt("ellicitor_chat")
print(prompt.version)        # "v1.1.0"
print(prompt.template_text)  # raw Jinja2 text

# Render with variables
rendered = registry.render(
    "ellicitor_chat",
    document_text="currently in stage 1",
    project_name="bridge optimization",
)

# Load a specific (archived) version
old_prompt = registry.get_prompt("ellicitor_chat", version="v1.0.0")

# Inspect metadata
meta = registry.get_metadata("ellicitor_chat")
print(meta.environments)     # {"production": "v1.1.0", "staging": "v1.0.0"}
print(meta.tags)             # ("geotechnical", "extraction", "pdf")

# List all registered prompts
print(registry.list_prompts())  # ["ellicitor_chat", "cpt_extraction", ...]
```

---

## Logger Configuration

The module exposes a standard `logging.Logger` under the name `prompt_registry`.
Use `set_log_level()` for quick module-level control, or configure it via your application's logging setup:

```python
# Quick module-level override
from services.prompt_registry import set_log_level
set_log_level("DEBUG")   # or logging.DEBUG

# Application-wide via dictConfig / logging.ini
logging.getLogger("prompt_registry").setLevel(logging.INFO)
```

---

## Best Practices

- **Never hardcode prompt text** in application code; always load from the registry.
- **Pin the version** in production callers (`version="v1.1.0"`) to avoid unexpected changes when the active version is updated.
- **Prefer environment mappings** (`production`, `staging`, etc.) and keep them explicit in `config.yaml`.
- **Validate templates locally** before deploying: call `registry.render(...)` with representative inputs in CI.
- **Tag prompts** descriptively so they are easy to filter when the registry grows.
- **Keep `config.yaml` in version control** — it is the authoritative record of what prompts exist and how each environment is mapped.

---

## Extending to Database-Backed Storage

`PromptRegistry` is designed for easy extension:

1. Create a `DatabasePromptRegistry` subclass that overrides `_discover()`, `_load_metadata()`, and `_load_prompt()`.
2. All public API (`get_prompt`, `render`, `list_prompts`, `get_metadata`) remains identical, so callers need no changes.
3. The `PromptDefinition.render()` method is pure-Python and requires no changes.

This makes A/B testing, prompt experimentation pipelines, and evaluation frameworks straightforward to layer on top.
