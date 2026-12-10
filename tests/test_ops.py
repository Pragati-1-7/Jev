"""Tests for the production layer: rate limits, metrics, probes and response headers."""

from __future__ import annotations

from collections import defaultdict, deque

import pytest

from jev_cot.lab.ops import Metrics, RateLimiter, Settings

fastapi_testclient = pytest.importorskip("fastapi.testclient")


def test_rate_limiter_blocks_then_recovers():
    rl = RateLimiter(limit=2, window_s=60)
    assert rl.check("a", now=0) == 0
    assert rl.check("a", now=1) == 0
    retry = rl.check("a", now=2)
    assert 57 < retry <= 58
    assert rl.check("b", now=2) == 0  # other clients unaffected
    assert rl.check("a", now=61) == 0  # window slid past the first hit


def test_rate_limiter_disabled_at_zero():
    rl = RateLimiter(limit=0)
    assert all(rl.check("a") == 0 for _ in range(100))


def test_metrics_prometheus_format():
    m = Metrics()
    m.observe("GET", "/api/health", 200, 0.01)
    m.ask_gate["jev"] += 1
    text = m.prometheus()
    assert 'jev_http_requests_total{method="GET",route="/api/health",status="200"} 1' in text
    assert 'jev_ask_runs_total{gate="jev"} 1' in text


def test_settings_read_environment(monkeypatch):
    monkeypatch.setenv("JEV_LAB_PORT", "9123")
    monkeypatch.setenv("JEV_CORS_ORIGINS", "https://a.example, https://b.example")
    s = Settings()
    assert s.port == 9123
    assert s.cors_origins == ("https://a.example", "https://b.example")


@pytest.fixture(scope="module")
def client():
    from jev_cot.lab import server

    return fastapi_testclient.TestClient(server.app)


def test_probes_version_and_headers(client):
    r = client.get("/api/health/live")
    assert r.status_code == 200 and r.json() == {"status": "alive"}
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert len(r.headers["X-Request-ID"]) == 16
    assert client.get("/api/health/ready").status_code in (200, 503)
    v = client.get("/api/version").json()
    assert v["service"] == "jev-lab" and v["version"]


def test_request_id_is_echoed(client):
    r = client.get("/api/health/live", headers={"X-Request-ID": "trace-123"})
    assert r.headers["X-Request-ID"] == "trace-123"


def test_metrics_endpoint(client):
    client.get("/api/health/live")
    body = client.get("/metrics").text
    assert "jev_uptime_seconds" in body
    assert 'route="/api/health/live"' in body


def test_ask_validation_rejects_bad_gate(client):
    r = client.post("/api/ask", json={"question": "What is ORS?", "gate": "gpt"})
    assert r.status_code == 422


def test_expensive_endpoints_are_rate_limited(client, monkeypatch):
    from jev_cot.lab import server

    monkeypatch.setattr(server.LIMITER, "limit", 1)
    monkeypatch.setattr(server.LIMITER, "_hits", defaultdict(deque))
    body = {"question": "x", "gate": "bad"}  # rejected by validation, but counted first
    assert client.post("/api/ask", json=body).status_code == 422
    r = client.post("/api/ask", json=body)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
