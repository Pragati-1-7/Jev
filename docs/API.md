# API reference

Base URL: `http://localhost:8000`. Interactive OpenAPI docs: `/docs`. All bodies are JSON.
Every response carries `X-Request-ID` (send your own to trace a call end to end) and `Server-Timing`.

## Service

| Method | Path | Response |
|---|---|---|
| GET | `/api/health` | results/model status, Ollama status and models, version |
| GET | `/api/health/live` | `{"status": "alive"}` (liveness probe) |
| GET | `/api/health/ready` | 200 when model and results are loaded, else 503 (readiness probe) |
| GET | `/api/version` | service version, model size, classes, calibration method, results timestamp |
| GET | `/metrics` | Prometheus text: request counts by route/status, latency sums, Ask JEV runs by gate |

## Experiment

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/api/results` | – | full experiment results (conditions, CIs, hypotheses, calibration, ablations, real-LLM run) |
| GET | `/api/tasks` | – | held-out test tasks |
| POST | `/api/race` | `{task_id, seed=7, tau=0..1, llm="sim"\|<ollama model>}` | step-by-step traces for self-gate, JEV and oracle |
| POST | `/api/predict` | `{features: {name: value}}` | JEV action, calibrated probabilities, TreeSHAP per action |
| POST | `/api/experiment/run` | `{quick=false}` (+ `X-Admin-Key` if configured) | starts a background re-run |
| GET | `/api/experiment/status` | – | progress log of that run |

## Ask JEV

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/api/domains` | – | the five domains with blurbs, passage counts and reference questions |
| POST | `/api/ask` | `{question (3–500 chars), domain="auto", gate="jev"\|"llm", model="llama3.2:3b", tau=0}` | answer, steps, evidence, calculator notes, metrics, reference match |

`/api/ask` response (abridged):

```json
{
  "gate": "jev", "domain": "agriculture", "domain_label": "Agriculture",
  "signals": {"kind": "Calculation", "numeric": true, "complexity": 2},
  "steps": [{"action": "RETRIEVE", "source": "jev", "confidence": 0.97, "decide_ms": 0.7,
             "why": [{"feature": "evidence_count", "value": 1, "contribution": 1.42}],
             "note": "Found a relevant passage", "productive": true}],
  "calculator": ["120 / 0.46 = 260.87"],
  "answer": "About 261 kg of urea per hectare ...",
  "reference": {"answer": "...", "matched": 1, "total": 1, "score": 1.0},
  "metrics": {"wall_ms": 8420, "decision_ms": 2.1, "llm_calls": 2, "gate_llm_calls": 0,
              "tokens_in": 416, "tokens_out": 96, "est_cost_usd": 0.00036,
              "unproductive": 0, "coverage": 0.96}
}
```

## Errors

| Status | When |
|---|---|
| 401 | admin key required for `/api/experiment/run` |
| 409 | model or results not ready; experiment already running |
| 422 | invalid body (Pydantic) or unusable question |
| 429 | rate limit exceeded (see `Retry-After`) |
| 502 | the LLM call failed |
| 503 | Ollama is not running |
