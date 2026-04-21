"""Tests for the /health endpoint – no GPU or real inference backend needed."""


def test_health_returns_200(client):
    resp = client.get("/health")
    assert resp.status_code == 200


def test_health_body_shape(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert "backend_url" in body
    assert "model" in body
    assert "env" in body


def test_health_reflects_test_settings(client):
    body = client.get("/health").json()
    assert "mock-llama" in body["backend_url"]
    assert body["model"] == "qwen3-8b-test"