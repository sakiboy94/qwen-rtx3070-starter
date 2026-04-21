"""
Tests for the /chat endpoint.

The actual HTTP call to llama-server is mocked so these tests run
without any GPU or running service.
"""
from unittest.mock import AsyncMock, patch

import pytest


MOCK_REPLY = "This is a mock response from Qwen."


@pytest.fixture()
def mock_inference(monkeypatch):
    """Patch call_inference_backend so no real HTTP call is made."""
    async_mock = AsyncMock(return_value=(MOCK_REPLY, "qwen3-8b-test"))
    with patch("app.main.call_inference_backend", async_mock) as m:
        yield m


def test_chat_returns_200(client, mock_inference):
    resp = client.post("/chat", json={"message": "Hello"})
    assert resp.status_code == 200


def test_chat_body_shape(client, mock_inference):
    body = client.post("/chat", json={"message": "Hello"}).json()
    assert "reply" in body
    assert "model" in body


def test_chat_returns_mocked_reply(client, mock_inference):
    body = client.post("/chat", json={"message": "Hello"}).json()
    assert body["reply"] == MOCK_REPLY


def test_chat_validates_empty_message(client, mock_inference):
    resp = client.post("/chat", json={"message": ""})
    assert resp.status_code == 422


def test_chat_validates_temperature_range(client, mock_inference):
    resp = client.post("/chat", json={"message": "Hi", "temperature": 5.0})
    assert resp.status_code == 422


def test_chat_custom_system_prompt(client, mock_inference):
    resp = client.post(
        "/chat",
        json={"message": "Hi", "system_prompt": "You are a pirate."},
    )
    assert resp.status_code == 200
    _, kwargs = mock_inference.call_args
    # system_prompt override is passed through via ChatRequest
    request_arg = mock_inference.call_args.args[0]
    assert request_arg.system_prompt == "You are a pirate."
