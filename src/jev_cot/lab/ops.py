"""
jev_cot.lab.ops
===============
Production plumbing for the JEV Lab API: settings from the environment, request IDs,
structured access logs, security headers, per-client rate limits, an optional admin key
and Prometheus-style metrics.

Everything is configured with environment variables so the same image runs on a laptop,
in Docker or behind a reverse proxy:

    JEV_LAB_HOST            bind address                       (default 127.0.0.1)
    JEV_LAB_PORT            port                               (default 8000)
    JEV_CORS_ORIGINS        comma-separated allowed origins    (default *)
    JEV_RATE_LIMIT_PER_MIN  LLM-backed requests per client/min (default 30, 0 = off)
    JEV_ADMIN_KEY           if set, required as X-Admin-Key to re-run the experiment
    JEV_LOG_FORMAT          "json" or "text"                   (default text)
    OLLAMA_HOST             local LLM server                   (default http://localhost:11434)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from fastapi import Request
from fastapi.responses import JSONResponse, Response

log = logging.getLogger("jev_lab")

#: Endpoints that call the LLM or run long jobs; these are rate limited.
EXPENSIVE = (
    "/api/ask",
    "/api/decide",
    "/api/race",
    "/api/experiment/run",
    "/api/speedtest",
    "/api/quick",
)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    host: str = field(default_factory=lambda: os.environ.get("JEV_LAB_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("JEV_LAB_PORT", 8000))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip() for o in os.environ.get("JEV_CORS_ORIGINS", "*").split(",") if o.strip()
        )
    )
    rate_limit_per_min: int = field(default_factory=lambda: _env_int("JEV_RATE_LIMIT_PER_MIN", 30))
    admin_key: str | None = field(default_factory=lambda: os.environ.get("JEV_ADMIN_KEY") or None)
    log_format: str = field(default_factory=lambda: os.environ.get("JEV_LOG_FORMAT", "text"))
    ollama_host: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    )


class RateLimiter:
    """Sliding-window limiter: at most ``limit`` requests per client in any 60 s window."""

    def __init__(self, limit: int, window_s: float = 60.0) -> None:
        self.limit = limit
        self.window_s = window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client: str, now: float | None = None) -> float:
        """Record a hit. Returns 0 if allowed, else seconds until the client may retry."""
        if self.limit <= 0:
            return 0.0
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._hits[client]
            while q and now - q[0] >= self.window_s:
                q.popleft()
            if len(q) >= self.limit:
                return max(self.window_s - (now - q[0]), 0.1)
            q.append(now)
            return 0.0


class Metrics:
    """Request counters and latency sums, exposed in Prometheus text format."""

    def __init__(self) -> None:
        self.started = time.time()
        self.count: dict[tuple[str, str, int], int] = defaultdict(int)
        self.latency_sum: dict[str, float] = defaultdict(float)
        self.latency_n: dict[str, int] = defaultdict(int)
        self.ask_gate: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    def observe(self, method: str, route: str, status: int, seconds: float) -> None:
        with self._lock:
            self.count[(method, route, status)] += 1
            self.latency_sum[route] += seconds
            self.latency_n[route] += 1

    def prometheus(self) -> str:
        lines = [
            "# HELP jev_uptime_seconds Seconds since the API started.",
            "# TYPE jev_uptime_seconds gauge",
            f"jev_uptime_seconds {time.time() - self.started:.1f}",
            "# HELP jev_http_requests_total HTTP requests by method, route and status.",
            "# TYPE jev_http_requests_total counter",
        ]
        with self._lock:
            for (m, r, s), n in sorted(self.count.items()):
                lines.append(
                    f'jev_http_requests_total{{method="{m}",route="{r}",status="{s}"}} {n}'
                )
            lines += [
                "# HELP jev_http_request_seconds Total request latency by route.",
                "# TYPE jev_http_request_seconds summary",
            ]
            for r in sorted(self.latency_n):
                lines.append(
                    f'jev_http_request_seconds_sum{{route="{r}"}} {self.latency_sum[r]:.4f}'
                )
                lines.append(f'jev_http_request_seconds_count{{route="{r}"}} {self.latency_n[r]}')
            lines += [
                "# HELP jev_ask_runs_total Ask JEV runs by deciding gate.",
                "# TYPE jev_ask_runs_total counter",
            ]
            for g, n in sorted(self.ask_gate.items()):
                lines.append(f'jev_ask_runs_total{{gate="{g}"}} {n}')
        return "\n".join(lines) + "\n"


def _route_label(path: str) -> str:
    """Keep metric cardinality bounded: API paths as-is, everything else is the UI."""
    return path if path.startswith("/api/") or path == "/metrics" else "/ui"


def configure_logging(settings: Settings) -> None:
    if log.handlers:
        return
    handler = logging.StreamHandler()
    if settings.log_format == "json":
        handler.setFormatter(logging.Formatter("%(message)s"))
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def make_middleware(
    settings: Settings, limiter: RateLimiter, metrics: Metrics
) -> Callable[[Request, Callable[[Request], Awaitable[Response]]], Awaitable[Response]]:
    async def middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        path = request.url.path
        client = request.client.host if request.client else "unknown"
        t0 = time.perf_counter()

        response: Response
        if request.method == "POST" and path in EXPENSIVE:
            retry = limiter.check(client)
            if retry:
                response = JSONResponse(
                    {"detail": "Too many requests. Please wait and try again."},
                    status_code=429,
                    headers={"Retry-After": str(int(retry) + 1)},
                )
            elif (
                path == "/api/experiment/run"
                and settings.admin_key
                and request.headers.get("x-admin-key") != settings.admin_key
            ):
                response = JSONResponse({"detail": "Admin key required."}, status_code=401)
            else:
                response = await call_next(request)
        else:
            response = await call_next(request)

        elapsed = time.perf_counter() - t0
        response.headers["X-Request-ID"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Server-Timing"] = f"app;dur={elapsed * 1000:.1f}"
        metrics.observe(request.method, _route_label(path), response.status_code, elapsed)
        if path.startswith("/api/") or path == "/metrics":
            record = {
                "request_id": rid,
                "method": request.method,
                "path": path,
                "status": response.status_code,
                "ms": round(elapsed * 1000, 1),
                "client": client,
            }
            if settings.log_format == "json":
                log.info(json.dumps(record))
            else:
                log.info(
                    "%s %s %s %.1fms rid=%s",
                    request.method,
                    path,
                    response.status_code,
                    elapsed * 1000,
                    rid,
                )
        return response

    return middleware
