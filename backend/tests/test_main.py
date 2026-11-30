"""Tests for the IMAP showcase FastAPI routes."""

import os
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from src.main import app

client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    """The /health endpoint returns status ok."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_main_file_imports_when_run_directly() -> None:
    """The entry file resolves the src package root when run as a script."""
    project_root = Path(__file__).resolve().parents[1]
    main_file = project_root / "src" / "main.py"
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    command = (
        "import runpy, sys; "
        "runpy.run_path(sys.argv[1], run_name='direct_main_import')"
    )

    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            command,
            str(main_file),
        ],
        capture_output=True,
        check=False,
        cwd=main_file.parent,
        env=environment,
        text=True,
    )

    assert result.returncode == 0, result.stderr
