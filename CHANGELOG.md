# Changelog

All notable changes to this project. Format: [Keep a Changelog](https://keepachangelog.com/).

## [1.2.0] — 2026-12-11

### Added
- **Speed Test** page and `jev-lab-speed` CLI: times 1,000 single JEV decisions on real held-out agent
  states (median, p95, histogram, batch throughput), with no LLM, GPU or network involved, and
  optionally the same decisions by Jev OS and a local LLM, side by side with accuracy against the oracle.
- **Jev OS** integration (`jevos.py`): client for a local decision model speaking Jev's
  `POST /v1/systemone` format, a next-step gate on top of it, `/api/health` status, the sidebar status
  row, `scripts/start-jevos.ps1` and `docs/JEVOS.md`.
- **Quick decisions** benchmark (`quick.py`, `POST /api/quick`): domain and needs-calculator decisions
  on the 20 Ask JEV questions, Jev OS vs an LLM.

### Changed
- Ask JEV benchmark re-run after the 1.1.1 fixes: 10.2 s vs 23.9 s per question, 90% vs 70% fully
  correct, faster on 20/20.

## [1.1.1] — 2026-12-11

### Fixed
- **Loan and interest arithmetic.** The calculator now has fixed, tested formulas — `emi`, `compound`,
  `simple_interest`, `bmi` — and a rule-based parser that turns standard EMI / compound / simple-interest
  questions into a call with the stated principal, annual rate and duration, with no LLM call. Before
  this the 3B model wrote its own EMI expression and used the annual rate as a monthly rate
  (₹5 lakh at 10% for 2 years gave ₹55,650 instead of ₹23,072).
- Amounts written as `5 lakh`, `2.5 crore` or `Rs 1,00,000` are normalised before calculation.
- The answer writer is told the calculator result is final and must be stated; if the reply is empty or
  only citations it retries once, and a computed figure missing from the reply is added at the top.
- Answer length limit raised from 220 to 320 tokens, so worked answers are no longer cut off.
- Ask JEV page: a clear "cannot reach the server" message instead of `TypeError: Failed to fetch`,
  the reason the Ask button is disabled, a placeholder and "Clear and type your own" for custom
  questions, and Ctrl+Enter to submit.

## [1.1.0] — 2026-12-11

### Added
- **Ask JEV**: a five-domain question-answering playground (Education, Healthcare, Agriculture, Finance,
  Climate & Environment) with automatic domain routing, 59 curated passages and 20 reference questions with
  key facts. Every question runs twice on the same local LLM, once with the LLM choosing each step and once
  with JEV choosing, followed by a side-by-side analysis (time, decision time, LLM calls, tokens, cost,
  wasted steps, evidence coverage, reference-answer match).
- Safe calculator tool: the LLM writes an arithmetic expression, Python evaluates it via an AST whitelist.
- `jev-lab-ask-eval`: benchmark of all reference questions under both gates with paired statistics
  (`artifacts/lab/ask_eval.json`).
- Production layer (`jev_cot.lab.ops`): environment-based settings, per-client rate limiting, optional admin
  key, request IDs, structured JSON access logs, security headers, Prometheus `/metrics`, liveness and
  readiness probes, `/api/version`.
- Dockerfile (multi-stage, non-root, health check), `docker-compose.yml` with Ollama, `.dockerignore`.
- CI: dashboard build job and Docker build plus container smoke test; Dependabot; pre-commit; issue and pull
  request templates; `SECURITY.md`, `CONTRIBUTING.md`, architecture, API and operations docs.

### Fixed
- Type errors flagged by mypy in `lab/jev.py`, `lab/pipeline.py`; formatting drift that failed CI.

## [1.0.1] — 2026-12-08

### Added
- Real-LLM validation (`jev-lab-real`): the headline comparison re-run with `llama3.2:3b` as the gate on all
  160 held-out questions.

## [1.0.0] — 2026-12-07

### Added
- JEV Lab: FinTrace benchmark, hindsight + DAgger training, calibrated XGBoost gate with TreeSHAP, five-way
  controlled experiment with pre-registered hypotheses, escalation frontier, ablations, React dashboard.
