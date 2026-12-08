"""
jev_cot.lab.server
==================
FastAPI backend for the JEV Lab dashboard.

    uv run jev-lab            # runs the experiment if needed, serves UI on :8000

Endpoints (all JSON):
    GET  /api/health              service, artifact and Ollama status
    GET  /api/results             the full experiment results
    GET  /api/tasks               held-out test tasks for the Live Race
    POST /api/race                run Self-Gate vs JEV on one task, step-by-step traces
    POST /api/predict             What-If: JEV's decision + SHAP for an arbitrary state
    POST /api/decide              Decision Assistant (local Ollama logprob scorer)
    POST /api/experiment/run      re-run the whole experiment in the background
    GET  /api/experiment/status   progress log of that run
"""

from __future__ import annotations

import json
import os
import threading
import time
import webbrowser
from dataclasses import asdict
from typing import Any

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from jev_cot.lab import pipeline
from jev_cot.lab.env import FEATURES, Episode
from jev_cot.lab.jev import LabJEV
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
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")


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


app = FastAPI(title="JEV Lab API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def ollama_status() -> dict[str, Any]:
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=1.5)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        return {"up": True, "host": OLLAMA_HOST, "models": models}
    except (requests.RequestException, ValueError, KeyError):
        return {"up": False, "host": OLLAMA_HOST, "models": []}


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "results_ready": S.results is not None,
        "model_ready": S.model is not None,
        "generated_at": S.results["meta"]["generated_at"] if S.results else None,
        "ollama": ollama_status(),
        "experiment_running": S.running,
    }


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
    question: str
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
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--rerun", action="store_true", help="re-run the experiment before serving")
    args = ap.parse_args()
    if args.rerun or not (ARTIFACTS / "results.json").exists():
        pipeline.run()
        load_artifacts()
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{args.port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
