"""
Shared pytest fixtures.

Key idea: we override `get_settings` so tests never need a real .env file
or a running llama-server.
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Ensure project root is importable no matter where pytest is invoked from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings, get_settings
from app.main import app

TEST_SETTINGS = Settings(
    llama_server_url="http://mock-llama:8080/v1/chat/completions",
    llama_model="qwen3-8b-test",
    llama_http_timeout=5.0,
)


@pytest.fixture()
def client() -> TestClient:
    """TestClient with settings overridden to avoid real env vars."""
    app.dependency_overrides[get_settings] = lambda: TEST_SETTINGS
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()