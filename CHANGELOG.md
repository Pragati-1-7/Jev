# Changelog

All notable changes to this project. Format: [Keep a Changelog](https://keepachangelog.com/).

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
