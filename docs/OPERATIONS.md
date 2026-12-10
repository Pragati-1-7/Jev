# Operations guide

## Run options

| Where | Command |
|---|---|
| Laptop (Windows) | `.\start.ps1` |
| Laptop (any OS) | `uv sync && uv run jev-lab` |
| Docker | `docker build -t jev-lab . && docker run -p 8000:8000 -e OLLAMA_HOST=http://host.docker.internal:11434 jev-lab` |
| Docker Compose (with Ollama) | `docker compose up -d && docker compose exec ollama ollama pull llama3.2:3b` |

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `JEV_LAB_HOST` | `127.0.0.1` (`0.0.0.0` in Docker) | bind address |
| `JEV_LAB_PORT` | `8000` | port |
| `JEV_CORS_ORIGINS` | `*` | comma-separated allowed origins |
| `JEV_RATE_LIMIT_PER_MIN` | `30` | LLM-backed requests per client per minute (`0` disables) |
| `JEV_ADMIN_KEY` | unset | if set, required as `X-Admin-Key` to re-run the experiment |
| `JEV_LOG_FORMAT` | `text` (`json` in Docker) | access-log format |
| `JEV_LAB_ROOT` | repository root | where `artifacts/` and `web/dist` are found |
| `OLLAMA_HOST` | `http://localhost:11434` | local LLM server |

## Health and monitoring

* Liveness: `GET /api/health/live`. Readiness: `GET /api/health/ready` (503 until the model and results load).
* Metrics: `GET /metrics` in Prometheus format. Useful alerts:
  * `rate(jev_http_requests_total{status=~"5.."}[5m]) > 0` (LLM backend failing)
  * `rate(jev_http_requests_total{status="429"}[5m])` rising (abuse or limit too low)
  * mean latency of `/api/ask` = `jev_http_request_seconds_sum / jev_http_request_seconds_count`
* Logs: one line per API request with `request_id`, method, path, status, latency and client.
  Set `JEV_LOG_FORMAT=json` to ship them to a log pipeline.

## Scaling

The service is stateless: the model and results are read-only artifacts loaded at start-up. Run several
replicas behind a load balancer; point them at a shared Ollama (or GPU inference) endpoint. The JEV gate
itself needs well under 1 ms of CPU per decision, so the LLM is always the capacity bottleneck. Rate limits
are per replica (in memory); use a gateway limit if you need a global one.

## Re-producing results

| Artifact | Command | Time (laptop CPU) |
|---|---|---|
| `artifacts/lab/results.json`, `jev_model/` | `uv run jev-lab --rerun` | ≈3 min |
| `artifacts/lab/real_llm.json` | `uv run jev-lab-real` | ≈1 h with llama3.2:3b |
| `artifacts/lab/ask_eval.json` | `uv run jev-lab-ask-eval` | ≈10 min with llama3.2:3b |
