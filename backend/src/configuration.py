"""Configuration defaults for the two-objective IMAP showcase."""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


AZURE_OPENAI_ENDPOINT: str = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_KEY: str = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_DEPLOYMENT: str = os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
AZURE_OPENAI_API_VERSION: str = os.getenv(
    "AZURE_OPENAI_API_VERSION", ""
)

# Copilot is disabled when credentials are absent; the WS endpoint still
# works but returns a clear error message instead of calling the LLM.
COPILOT_ENABLED: bool = bool(
    AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY and AZURE_OPENAI_DEPLOYMENT and AZURE_OPENAI_API_VERSION
)

if not COPILOT_ENABLED:
    logger.info(
        "Azure OpenAI credentials not configured – Copilot panel will run "
        "in stub mode (no LLM calls)."
    )
