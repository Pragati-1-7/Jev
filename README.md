# JEV Lab: calibrated control for adaptive reasoning

[![CI](https://github.com/Pragati-1-7/Jev/actions/workflows/ci.yml/badge.svg)](https://github.com/Pragati-1-7/Jev/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![Tests](https://img.shields.io/badge/tests-209%20passing-brightgreen)
![Docker](https://img.shields.io/badge/docker-ready-2496ED)

> **Stop paying an LLM to decide what to do next.**
> Adaptive chain-of-thought agents ask a frontier LLM, at *every* step, whether to retrieve, calculate,
> branch or stop. **JEV** is a 320-tree calibrated classifier that makes that call in **0.6 ms**, explains
> every decision with exact Shapley values, and hands control back to the LLM only when it is unsure.

| | LLM Self-Gate | **JEV-Gate** | Change |
|---|---:|---:|---:|
| Cost per query | $0.0120 | **$0.0026** | **−79%** |
| End-to-end latency | 12.72 s | **5.38 s** | **−58%** |
| Answer quality (0–1) | 0.815 | **0.921** | **+13%** |
| Evidence recall | 0.911 | **0.972** | +7% |
| Wasted operations / query | 1.99 | **0.12** | **−94%** |
| LLM calls spent on control | 7.25 | **0** | −100% |

<sub>480 episodes per condition (160 held-out tasks × 3 seeds) on companies never seen in training.
All six pre-registered hypotheses are supported (paired Wilcoxon, p < 1e-4, 4,000-sample bootstrap CIs).
Decision ECE = 0.032. Reproduce with one command, below.</sub>

**On real questions, with a real LLM.** In **Ask JEV** the same local model (`llama3.2:3b`) answers each of
20 reference questions across five domains twice, once controlling itself and once with JEV in control:

| | LLM decides | **JEV decides** |
|---|---:|---:|
| Time per question | 23.9 s | **10.2 s** (faster on 20/20) |
| LLM calls per question | 5.3 | **1.3** |
| Time spent deciding | 14.6 s | **7.4 ms** |
| Calculator used on calculation questions | 0 / 6 | **6 / 6** |
| Fully correct answers | 70% | **90%** |

**Three deciders, one laptop CPU (Speed Test page, `uv run jev-lab-speed --jevos --llm llama3.2:3b`).**
Our JEV is compared with **Jev OS**, a local decision model that speaks Jev's `/v1/systemone` API
(see [docs/JEVOS.md](docs/JEVOS.md)), and with an LLM:

| Decision | **JEV (ours)** | Jev OS | llama3.2:3b |
|---|---:|---:|---:|
| Agent's next step (held-out states) | **0.43 ms · 96% correct** | 0.75 s · 10% | 5.3 s · 0% |
| Ask JEV routing: domain + needs calculator (20 q.) | — | **0.4 s · 95%** | 3.2 s · 60% |

A general decision model beats a general LLM on quick text decisions; for the control decision the
agent needs, the model trained for it is ~1,700× faster than Jev OS and ~12,000× faster than the LLM.

---

## The idea in one picture

```
                 ┌────────────────────────── loop ──────────────────────────┐
question ──► State extractor ──► JEV gate ──► RETRIEVE / COMPUTE / BRANCH ──┘
            (15 structured       (XGBoost,        (tools)
             features, no         calibrated,
             raw CoT)             0.6 ms)  ──── confidence < τ ? ──► LLM gate (escalation)
                                     │
                                     └── STOP ──► Synthesizer ──► grounded answer
```

The experiment is a controlled comparison. All conditions share **the same loop, tools, environment and
synthesizer**. The gate is the only variable.

| Condition | Who decides the next step |
|---|---|
| **A** Vanilla RAG | Nobody: one retrieval, then answer |
| **B** LLM Self-Gate | The LLM, one priced call per decision |
| **C** JEV-Gate | JEV alone |
| **C+** JEV + Escalation | JEV, with calls below τ = 0.8 handed to the LLM |
| **★** Oracle | Perfect information: the upper bound and the labeller |

## What's novel here

1. **Hindsight relabeling + DAgger.** The original design trained JEV to *imitate* the LLM, which caps it at
   the LLM's own waste. JEV v2 labels every visited state with the action that turned out to be optimal, then
   runs DAgger rounds on its own rollouts. Ablation: oracle agreement goes from 79% (imitation) to 93%, and wasted ops per
   query drop from 0.95 to 0.12.
2. **Calibration you can trust, chosen honestly.** Temperature scaling vs isotonic regression is chosen by
   out-of-fold NLL on a held-out *calibration* split (isotonic overfits and loses). The test set is never consulted.
3. **Glass-box control.** Exact TreeSHAP attributions for every decision, a live What-If playground, and
   learned policy maps.
4. **Confidence-aware cascade.** A τ-sweep traces the full cost–quality frontier. The finding: a JEV trained on
   hindsight is a *better* judge than the LLM it would defer to, so escalation mostly buys auditability, not quality.
5. **Real-LLM mode.** The Live Race can swap the simulated gate for a real local model via Ollama. With a
   fair prompt, `llama3.2:3b` makes a degenerate controller (it stops with no evidence or loops on one tool),
   while JEV answers the same question in 7 s.

## The dashboard

`uv run jev-lab` serves a React dashboard on http://localhost:8000:

| Page | What it shows |
|---|---|
| **Overview** | Headline metrics, hypothesis scoreboard, animated architecture, projection to 1M queries/day |
| **Live Race** | Self-gate vs JEV on the same question in real time, with step timelines, cost odometers, and a click-to-explain inspector (probabilities + TreeSHAP + raw state) |
| **Results** | Five conditions with 95% CIs, latency/cost distributions, action mix, breakdown by question type, full statistics table |
| **Escalation Frontier** | Interactive τ slider on the cost–quality frontier, with threshold selection on the calibration split |
| **Calibration** | Reliability diagram (raw vs calibrated), confidence histogram, confusion matrix, per-action P/R/F1 |
| **Explainability** | What-If playground (drag features, the real model re-decides with SHAP), global importance, learned policy maps |
| **Ablations** | Imitation vs hindsight vs DAgger, model size S/M/L, feature-group ablation, learning curve, cross-sector transfer |
| **Ask JEV** | Ask anything in Education, Healthcare, Agriculture, Finance or Climate; the same LLM answers twice (LLM in control vs JEV in control) with a side-by-side analysis of time, calls, tokens, cost, wasted steps and reference-answer match |
| **Decision Lab** | The earlier logprob-based decision assistant, running on a local Ollama model |
| **Methodology** | Benchmark composition, cost model, pipeline timings, limitations, one-click re-run with live logs |

## Quick start

Prerequisites: Python ≥ 3.11 with [uv](https://docs.astral.sh/uv/), Node.js ≥ 18. Ollama is optional (only for the
real-LLM race and the Decision Lab).

```powershell
.\start.ps1              # installs, builds the UI, runs the experiment if needed, opens the dashboard
.\start.ps1 -Rerun       # also re-runs the full experiment (~3 min on a laptop CPU)
```

Or step by step:

```powershell
uv sync --extra dev
uv run python -m jev_cot.lab.pipeline        # full experiment -> artifacts/lab/results.json
cd web; npm install; npm run build; cd ..    # dashboard
uv run jev-lab                               # API + UI on http://localhost:8000
uv run pytest tests/test_lab.py              # engine tests
```

With Docker (dashboard + local LLM in one command):

```bash
docker compose up -d
docker compose exec ollama ollama pull llama3.2:3b   # then open http://localhost:8000
```

Reproduce every number: `uv run jev-lab --rerun` (main experiment), `uv run jev-lab-real` (real-LLM gate),
`uv run jev-lab-ask-eval` (Ask JEV benchmark).

Frontend development with hot reload: `uv run jev-lab --no-browser` in one terminal, `cd web; npm run dev` in
another (Vite proxies `/api` to port 8000).

## Repository layout

```
src/jev_cot/lab/          ← JEV Lab (new)
  tasks.py                  FinTrace benchmark: 480 tasks, hidden ground truth, company-level splits
  env.py                    environment dynamics, LLM cost/latency model, answer scoring
  policies.py               vanilla, simulated self-gate, real Ollama self-gate, JEV (+escalation), oracle
  jev.py                    JEV v2: XGBoost + temperature/isotonic calibration + TreeSHAP
  training.py               hindsight relabeling + DAgger
  stats.py                  paired bootstrap, Wilcoxon, ECE/Brier/NLL, confusion matrices
  pipeline.py               the end-to-end experiment → artifacts/lab/results.json
  realllm.py                real-LLM validation (jev-lab-real)
  domains.py, ask.py        Ask JEV: 5 domain knowledge bases, routing, live features, tools, both gates
  askeval.py                Ask JEV benchmark (jev-lab-ask-eval)
  ops.py                    production layer: settings, rate limits, request IDs, metrics, headers
  server.py                 FastAPI backend (results, race, what-if, ask, decide, probes, metrics)
web/                      ← React 19 + Vite + Tailwind 4 + Recharts + Framer Motion dashboard
src/jev_cot/{controller,retrieval,models,decision,...}  ← original research scaffold (FAISS retrieval, Gemini client, decision assistant)
tests/                    ← 216 tests (engine, Ask JEV, production layer, original scaffold)
Dockerfile, docker-compose.yml, .github/  ← container, CI (lint, types, tests, dashboard, image smoke test)
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Artifact status and Ollama models |
| GET | `/api/results` | The full experiment results |
| POST | `/api/race` | `{task_id, seed, tau, llm}` → step-by-step traces for both gates + oracle |
| POST | `/api/predict` | `{features}` → JEV decision, calibrated probabilities, SHAP per action |
| POST | `/api/decide` | `{question, model}` → decision assistant via local Ollama |
| GET | `/api/domains` | Ask JEV domains and reference questions |
| POST | `/api/ask` | `{question, domain, gate: jev\|llm, model}` → answer, steps, evidence, metrics |
| POST | `/api/experiment/run` | Re-run the experiment in the background; poll `/api/experiment/status` |
| GET | `/api/health/live`, `/api/health/ready`, `/api/version`, `/metrics` | Probes, version, Prometheus metrics |

Full reference: [docs/API.md](docs/API.md).

## Production readiness

| Concern | How it is handled |
|---|---|
| Configuration | Environment variables only (`JEV_LAB_HOST`, `JEV_LAB_PORT`, `JEV_CORS_ORIGINS`, `JEV_RATE_LIMIT_PER_MIN`, `JEV_ADMIN_KEY`, `JEV_LOG_FORMAT`, `OLLAMA_HOST`) |
| Abuse | Per-client rate limit on every LLM-backed endpoint (429 + `Retry-After`); optional admin key for re-runs; Pydantic validation; no `eval` anywhere |
| Observability | `X-Request-ID` on every response and log line, JSON access logs, `Server-Timing`, Prometheus `/metrics` |
| Health | Liveness and readiness probes; Docker `HEALTHCHECK` |
| Security | Non-root container, security headers, configurable CORS, `SECURITY.md`, secret scanning in pre-commit |
| Quality gates | CI on Python 3.11–3.13: Ruff, mypy, 209 tests, dashboard build, image build + container smoke test |
| Supply chain | Locked dependencies (`uv.lock`, `package-lock.json`), Dependabot for pip, npm, Actions and Docker |
| Stateless scaling | Model and results are read-only artifacts; run N replicas behind a load balancer |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/OPERATIONS.md](docs/OPERATIONS.md).

## Methodology and honest limitations

* **Simulated environment, real model.** Retrieval outcomes and the LLM self-gate's behaviour come from an
  explicit, seeded model of well-documented LLM control habits (a deliberation habit, noisy self-assessment,
  "double-check" over-retrieval, occasionally skipped calculations). JEV itself is a real trained model, and its
  latency is measured, not modeled. The real-LLM race mode exists so nobody has to take the simulator on faith.
* **Synthetic corpus.** Passages are generated and labelled as such. Next step: point the pipeline at SEC EDGAR
  filings using the FAISS retrieval layer already in `src/jev_cot/retrieval/`.
* **Oracle = hidden state.** It labels and bounds; it is never deployable. JEV only sees 15 observable features.
* **Cost model.** LLM calls are priced at Gemini 2.5 Flash list price ($0.30 / $2.50 per 1M in/out tokens);
  latency = TTFT + prefill + decode.
* **Known weakness.** BRANCH recall is the lowest of the four actions (JEV sometimes retrieves where branching
  would resolve ambiguity faster). An entailment-based contradiction feature is the obvious v3.

## Related docs

* [Architecture](docs/ARCHITECTURE.md) · [API](docs/API.md) · [Operations](docs/OPERATIONS.md) · [Pitch](docs/PITCH.md)
* [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)
* [Decision Assistant (logprob option scoring)](docs/DECISION-ASSISTANT.md)
* [Original research design](docs/PROJECT-OVERVIEW.md) · [Intro](docs/INTRO.md) · [Testing guide](docs/TESTING-GUIDE.md)
