# Architecture

## System view

```mermaid
flowchart LR
    U[Browser: React dashboard] -->|HTTPS JSON| API
    subgraph Service [jev-lab service]
      API[FastAPI app] --> MW[ops middleware<br/>request id · rate limit · headers · metrics]
      MW --> R[/results, race, predict/]
      MW --> A[/ask/]
      MW --> D[/decide/]
      R --> JEV[(JEV model<br/>XGBoost + calibration + TreeSHAP)]
      A --> CTRL[Controller loop]
      CTRL -->|decide| JEV
      CTRL -->|decide, LLM gate only| LLM
      CTRL --> T[Tools: BM25 retrieve · branch · safe calculator]
      T --> KB[(Domain knowledge bases<br/>5 domains, 59 passages)]
      CTRL -->|write answer| LLM[Ollama local LLM]
    end
    P[Experiment pipeline<br/>jev-lab --rerun] --> ART[(artifacts/lab<br/>results.json · jev_model · real_llm.json · ask_eval.json)]
    ART --> API
    Prom[Prometheus / monitoring] -->|scrape /metrics| API
```

## The controller loop (shared by every condition)

```
question ─► state features (15, no raw text) ─► GATE ─► RETRIEVE | COMPUTE | BRANCH | STOP
                 ▲                                         │
                 └───────────── tool result ◄──────────────┘
STOP ─► answer writer (LLM) ─► grounded answer with passage citations
```

The **gate** is the only thing that changes between conditions:

| Gate | How a decision is made | Cost of one decision |
|---|---|---|
| LLM self-gate | prompt the LLM with the question, evidence and history; parse one action word | one LLM call (≈0.7 s simulated API, ≈3–5 s local 3B model) |
| JEV gate | calibrated XGBoost over 15 features; TreeSHAP explains the choice | ≈0.6 ms on a laptop CPU, no LLM call |
| JEV + escalation | JEV; if its confidence is below τ the LLM decides instead | JEV cost + LLM call on low-confidence steps |

Guards common to all gates: at most 8 decisions per question in Ask JEV (15 in the benchmark), and a stop after
3 consecutive decisions that add no evidence.

## Modules

| Module | Responsibility |
|---|---|
| `lab/tasks.py` | FinTrace benchmark: 480 tasks, 12 companies, company-level train/calibration/test split |
| `lab/env.py` | Environment dynamics, LLM cost and latency model (Gemini 2.5 Flash list prices), answer scoring |
| `lab/policies.py` | Vanilla RAG, simulated and real (Ollama) self-gates, JEV, JEV + escalation, oracle |
| `lab/training.py` | Hindsight relabeling and DAgger |
| `lab/jev.py` | `LabJEV`: XGBoost, temperature or isotonic calibration (chosen out-of-fold), TreeSHAP |
| `lab/stats.py` | Paired bootstrap CIs, Wilcoxon tests, ECE/Brier/NLL, confusion matrices |
| `lab/pipeline.py` | End-to-end experiment, writes `artifacts/lab/results.json` |
| `lab/realllm.py` | Re-runs the comparison with a real local LLM as the gate |
| `lab/domains.py` | Ask JEV knowledge bases and reference questions |
| `lab/ask.py` | Ask JEV engine: routing, BM25, live features, tools, both gates, metrics |
| `lab/askeval.py` | Benchmark of Ask JEV on all reference questions |
| `lab/ops.py` | Settings, rate limiting, request IDs, logs, security headers, metrics |
| `lab/server.py` | FastAPI app and static dashboard |
| `web/` | React 19, Vite, Tailwind 4, Recharts, Framer Motion |

## Design decisions

* **Structured state, not raw chain-of-thought.** The gate sees 15 numeric features. This makes it fast, cheap,
  explainable and independent of which LLM writes the answer.
* **Same loop, same tools, same answer writer.** Every comparison changes only the gate, so differences are
  attributable to the decision-maker.
* **Hindsight labels instead of imitation.** Imitating the LLM would copy its waste; labels come from the
  action that turned out to be optimal, and DAgger corrects for the states JEV itself visits.
* **Calibration chosen on a separate split.** Temperature vs isotonic is selected by out-of-fold NLL on the
  calibration companies; the test companies are never consulted.
* **Stateless service.** All state is in versioned artifacts, so the API scales horizontally behind a load
  balancer; the only external dependency is the Ollama endpoint.
