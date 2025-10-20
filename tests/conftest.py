"""Pytest configuration and fixtures."""

import pytest
import os


@pytest.fixture(scope="session")
def api_key():
    """Get OpenAI API key from environment or use test key."""
    return os.getenv("OPENAI_API_KEY", "test-api-key")


@pytest.fixture
def mock_openai_client(monkeypatch):
    """Mock OpenAI client for testing without API calls."""
    class MockClient:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr("openai.OpenAI", MockClient)
    return MockClient
