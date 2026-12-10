"""
jev_cot.lab.server
==================
FastAPI backend for the JEV Lab dashboard.

    uv run jev-lab            # runs the experiment if needed, serves UI on :8000

Endpoints (all JSON):
    GET  /api/health              service, artifact and Ollama status
    GET  /api/results             the full experiment results
    GET  /api/tasks               held-out test tasks for the Live Race
    POST /api/speedtest           time JEV decisions (optionally Jev OS and an LLM) on test states
    POST /api/quick               quick text decisions (domain, needs calculator): Jev OS vs LLM
    POST /api/race                run Self-Gate vs JEV on one task, step-by-step traces
    POST /api/predict             What-If: JEV's decision + SHAP for an arbitrary state
    POST /api/decide              Decision Assistant (local Ollama logprob scorer)
    POST /api/experiment/run      re-run the whole experiment in the background
    GET  /api/experiment/status   progress log of that run
    GET  /api/domains             Ask JEV knowledge bases and reference questions
    POST /api/ask                 Ask JEV: answer a question under the JEV or LLM gate
    GET  /api/health/live         liveness probe (process is up)
    GET  /api/health/ready        readiness probe (model and results loaded)
    GET  /api/version             build and model metadata
    GET  /metrics                 Prometheus metrics

Configuration comes from environment variables; see ``jev_cot.lab.ops``.
"""

from __future__ import annotations

import json
import threading
import time
import webbrowser
from dataclasses import asdict
from typing import Any

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from jev_cot.lab import pipeline
from jev_cot.lab.env import FEATURES, Episode
from jev_cot.lab.jev import LabJEV
from jev_cot.lab.ops import Metrics, RateLimiter, Settings, configure_logging, make_middleware
from jev_cot.lab.policies import (
    JEVPolicy,
    OllamaSelfGate,
    OraclePolicy,
    SelfGateSim,
    run_episode,
)
from jev_cot.lab.tasks import Task, generate_tasks

ROOT = pipeline.ROOT
ARTIFACTS = pipeline.ARTIFACTS
WEB_DIST = ROOT / "web" / "dist"
SETTINGS = Settings()
OLLAMA_HOST = SETTINGS.ollama_host
VERSION = "1.2.0"


class _State:
    results: dict[str, Any] | None = None
    model: LabJEV | None = None
    tasks: dict[str, Task] = {}
    run_log: list[str] = []
    running: bool = False
    run_error: str | None = None


S = _State()


def load_artifacts() -> None:
    res = ARTIFACTS / "results.json"
    if res.exists():
        S.results = json.loads(res.read_text(encoding="utf-8"))
        seed = S.results["meta"]["seed"]
        per_company = 16 if S.results["meta"].get("quick") else 40
        S.tasks = {t.id: t for t in generate_tasks(seed=seed, per_company=per_company)}
        real = ARTIFACTS / "real_llm.json"
        if real.exists():  # optional: written by `jev-lab-real`
            S.results["real_llm"] = json.loads(real.read_text(encoding="utf-8"))
    if (ARTIFACTS / "jev_model" / "meta.json").exists():
        S.model = LabJEV.load(ARTIFACTS / "jev_model")
        S.model.decide({f: 0.0 for f in S.model.features})  # warm up: first call is slow


configure_logging(SETTINGS)
METRICS = Metrics()
LIMITER = RateLimiter(SETTINGS.rate_limit_per_min)

app = FastAPI(
    title="JEV Lab API",
    version=VERSION,
    description="Calibrated control for adaptive LLM reasoning: experiment results, "
    "live comparisons and the Ask JEV domain assistant.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(SETTINGS.cors_origins),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.middleware("http")(make_middleware(SETTINGS, LIMITER, METRICS))


def ollama_status() -> dict[str, Any]:
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        return {"up": True, "host": OLLAMA_HOST, "models": models}
    except (requests.RequestException, ValueError, KeyError):
        return {"up": False, "host": OLLAMA_HOST, "models": []}


def _jevos_up() -> dict[str, Any]:
    from jev_cot.lab.jevos import JEVOS_HOST, jevos_status

    st = jevos_status(JEVOS_HOST, timeout=0.8)
    return {"up": st["up"], "host": st["host"]}


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "results_ready": S.results is not None,
        "model_ready": S.model is not None,
        "generated_at": S.results["meta"]["generated_at"] if S.results else None,
        "ollama": ollama_status(),
        "jevos": _jevos_up(),
        "experiment_running": S.running,
        "version": VERSION,
    }


@app.get("/api/health/live")
def live() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/api/health/ready", response_model=None)
def ready() -> dict[str, Any] | JSONResponse:
    body = {"results_ready": S.results is not None, "model_ready": S.model is not None}
    if all(body.values()):
        return {"status": "ready", **body}
    return JSONResponse({"status": "not_ready", **body}, status_code=503)


@app.get("/api/version")
def version() -> dict[str, Any]:
    m = S.model
    model = (
        None
        if m is None
        else {
            "size": m.size,
            "features": len(m.features),
            "classes": list(m.classes),
            "calibration": m.calibration_method,
            "temperature": m.temperature,
        }
    )
    return {
        "service": "jev-lab",
        "version": VERSION,
        "model": model,
        "experiment_generated_at": S.results["meta"]["generated_at"] if S.results else None,
    }


@app.get("/metrics", include_in_schema=False)
def metrics() -> PlainTextResponse:
    return PlainTextResponse(METRICS.prometheus(), media_type="text/plain; version=0.0.4")


def _need_results() -> dict[str, Any]:
    if S.results is None or S.model is None:
        raise HTTPException(
            503, "No experiment results yet. Run: uv run python -m jev_cot.lab.pipeline"
        )
    return S.results


@app.get("/api/results")
def results() -> dict[str, Any]:
    return _need_results()


@app.get("/api/tasks")
def tasks() -> list[dict[str, Any]]:
    return list(_need_results()["test_tasks"])


def _trace(ep: Episode) -> dict[str, Any]:
    return {
        "steps": [asdict(s) for s in ep.log],
        "result": ep.result,
        "final_answer": ep.final_answer_text(),
        "evidence": ep.evidence,
    }


class RaceRequest(BaseModel):
    task_id: str
    seed: int = 7
    tau: float = Field(0.0, ge=0.0, le=1.0)
    llm: str = "sim"  # "sim" or an Ollama model name


@app.post("/api/race")
def race(req: RaceRequest) -> dict[str, Any]:
    _need_results()
    assert S.model is not None
    task = S.tasks.get(req.task_id)
    if task is None:
        raise HTTPException(404, f"unknown task {req.task_id}")
    if req.llm == "sim":
        llm_gate: Any = SelfGateSim()
    else:
        if not ollama_status()["up"]:
            raise HTTPException(503, "Ollama is not running. Start it with `ollama serve`.")
        llm_gate = OllamaSelfGate(model=req.llm, host=OLLAMA_HOST)
    t0 = time.perf_counter()
    try:
        llm_ep = run_episode(task, req.seed, llm_gate, trace=True)
        jev_ep = run_episode(
            task,
            req.seed,
            JEVPolicy(S.model, tau=req.tau, fallback=llm_gate, explain=True),
            trace=True,
        )
    except requests.RequestException as exc:
        raise HTTPException(502, f"Ollama call failed: {exc}") from exc
    oracle_ep = run_episode(task, req.seed, OraclePolicy())
    return {
        "task": task.public(),
        "llm_backend": req.llm,
        "parse_failures": getattr(llm_gate, "parse_failures", 0),
        "selfgate": _trace(llm_ep),
        "jev": _trace(jev_ep),
        "oracle": {"result": oracle_ep.result, "actions": [s.action for s in oracle_ep.log]},
        "wall_ms": (time.perf_counter() - t0) * 1000,
    }


class PredictRequest(BaseModel):
    features: dict[str, float]


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    _need_results()
    assert S.model is not None
    missing = [f for f in S.model.features if f not in req.features]
    if missing:
        raise HTTPException(422, f"missing features: {missing}")
    action, conf, probs, ms = S.model.decide(req.features)
    raw = S.model.predict_proba_rows([req.features], calibrated=False)[0]
    return {
        "action": action,
        "confidence": conf,
        "probs": probs,
        "raw_probs": {c: float(p) for c, p in zip(S.model.classes, raw, strict=True)},
        "latency_ms": ms,
        "explanations": {
            c: S.model.explain(req.features, c, top=len(FEATURES)) for c in S.model.classes
        },
    }


class DecideRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    model: str = "llama3.2:3b"
    n_permutations: int = Field(3, ge=1, le=6)


@app.post("/api/decide")
def decide(req: DecideRequest) -> dict[str, Any]:
    from jev_cot.decision.jev_local import LocalJev
    from jev_cot.decision.pipeline import answer
    from jev_cot.errors import JevCotError
    from jev_cot.models.llm.client import LLMClient

    t0 = time.perf_counter()
    try:
        jev = LocalJev(model=req.model, host=OLLAMA_HOST, n_permutations=req.n_permutations)
        res = answer(req.question, LLMClient(f"ollama/{req.model}", max_tokens=400), jev)
    except JevCotError as exc:
        raise HTTPException(502, str(exc)) from exc
    d = res.decision
    return {
        "routed_to_jev": res.routed_to_jev,
        "answer": res.answer,
        "decision": None
        if d is None
        else {
            "options": list(d.options),
            "probabilities": d.probabilities,
            "choice": d.choice,
            "confidence": d.confidence,
            "model": d.model,
            "latency_ms": d.latency_ms,
            "n_samples": d.n_samples,
        },
        "wall_ms": (time.perf_counter() - t0) * 1000,
    }


class SpeedRequest(BaseModel):
    n: int = Field(1000, ge=10, le=20000)
    llm_model: str | None = None
    llm_runs: int = Field(5, ge=1, le=10)
    jevos: bool = False
    jevos_runs: int = Field(20, ge=1, le=100)


@app.post("/api/speedtest")
def speedtest(req: SpeedRequest) -> dict[str, Any]:
    """Time JEV decisions on real test states, optionally next to an Ollama model's decisions."""
    from jev_cot.lab.speed import collect_states, run_speedtest

    _need_results()
    assert S.model is not None
    if req.llm_model and not ollama_status()["up"]:
        raise HTTPException(503, "Ollama is not running. Start it, or run the test for JEV only.")
    if req.jevos and not _jevos_up()["up"]:
        raise HTTPException(503, "Jev OS is not running. Start it with .\\scripts\\start-jevos.ps1")
    tasks = [t for t in S.tasks.values() if t.split == "test"]
    states = collect_states(tasks, limit=400)
    try:
        return run_speedtest(
            S.model,
            states,
            n_jev=req.n,
            llm_model=req.llm_model,
            llm_runs=req.llm_runs,
            host=OLLAMA_HOST,
            jevos_runs=req.jevos_runs if req.jevos else 0,
            jevos_host=_jevos_up()["host"],
        ) | {"n_states": len(states)}
    except requests.RequestException as exc:
        raise HTTPException(502, f"Ollama call failed: {exc}") from exc


class QuickRequest(BaseModel):
    jevos: bool = True
    llm_model: str | None = None


@app.post("/api/quick")
def quick(req: QuickRequest) -> dict[str, Any]:
    """Two typed decisions per Ask JEV sample question, by Jev OS and/or an LLM."""
    from jev_cot.lab.quick import run_quick

    js = _jevos_up()
    if req.jevos and not js["up"]:
        raise HTTPException(503, "Jev OS is not running. Start it with .\\scripts\\start-jevos.ps1")
    if req.llm_model and not ollama_status()["up"]:
        raise HTTPException(503, "Ollama is not running.")
    try:
        return run_quick(
            jevos_host=js["host"] if req.jevos else None,
            llm_model=req.llm_model,
            ollama_host=OLLAMA_HOST,
        )
    except requests.RequestException as exc:
        raise HTTPException(502, f"Decision call failed: {exc}") from exc


@app.get("/api/domains")
def domains() -> list[dict[str, Any]]:
    from jev_cot.lab.domains import public_domains

    return public_domains()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    domain: str = "auto"
    gate: str = Field("jev", pattern="^(jev|llm)$")
    model: str = "llama3.2:3b"
    tau: float = Field(0.0, ge=0.0, le=1.0)


@app.post("/api/ask")
def ask_endpoint(req: AskRequest) -> dict[str, Any]:
    """Answer a domain question under one controller (JEV or the LLM itself)."""
    from jev_cot.lab.ask import ask

    if req.gate == "jev" and S.model is None:
        raise HTTPException(409, "The JEV model is not trained yet. Run the experiment first.")
    METRICS.ask_gate[req.gate] += 1
    try:
        return ask(
            req.question,
            gate=req.gate,
            jev=S.model,
            model=req.model,
            host=OLLAMA_HOST,
            domain=req.domain,
            tau=req.tau,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except requests.ConnectionError as exc:
        raise HTTPException(503, "Ollama is not running. Start it with `ollama serve`.") from exc
    except requests.RequestException as exc:
        raise HTTPException(502, f"Ollama call failed: {exc}") from exc


def _run_experiment(quick: bool) -> None:
    S.running, S.run_error = True, None
    S.run_log = []
    sink = S.run_log.append
    pipeline.LOG_SINKS.append(sink)
    try:
        pipeline.run(quick=quick)
        load_artifacts()
    except Exception as exc:  # surfaced to the UI, never swallowed
        S.run_error = f"{type(exc).__name__}: {exc}"
        S.run_log.append(f"ERROR {S.run_error}")
    finally:
        pipeline.LOG_SINKS.remove(sink)
        S.running = False


class RunRequest(BaseModel):
    quick: bool = False


@app.post("/api/experiment/run")
def run_experiment(req: RunRequest) -> dict[str, Any]:
    if S.running:
        raise HTTPException(409, "an experiment is already running")
    threading.Thread(target=_run_experiment, args=(req.quick,), daemon=True).start()
    return {"started": True}


@app.get("/api/experiment/status")
def experiment_status() -> dict[str, Any]:
    return {"running": S.running, "log": S.run_log, "error": S.run_error}


# ── Static frontend (built by `npm run build` in web/) ──────────────────────
if (WEB_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")


@app.get("/{path:path}", include_in_schema=False)
def spa(path: str) -> Any:
    target = WEB_DIST / path
    if path and target.is_file():
        return FileResponse(target)
    index = WEB_DIST / "index.html"
    if index.exists():
        return FileResponse(index)
    return {
        "message": "JEV Lab API is running. Build the UI with: cd web && npm install && npm run build"  # noqa: E501
    }


load_artifacts()


def main() -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="JEV Lab: experiment + dashboard server")
    ap.add_argument("--host", default=SETTINGS.host)
    ap.add_argument("--port", type=int, default=SETTINGS.port)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--rerun", action="store_true", help="re-run the experiment before serving")
    args = ap.parse_args()
    if args.rerun or not (ARTIFACTS / "results.json").exists():
        pipeline.run()
        load_artifacts()
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{args.port}")).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
