"""
jev_cot.lab.realllm
===================
Real-LLM validation: the headline comparison re-run with a *real* LLM as the
self-gate (Condition B), on every held-out test question.

The main experiment uses ``SelfGateSim``, a behaviour model of an LLM gate. A
fair objection is that we wrote that opponent ourselves. This run replaces it
with a local Ollama model that reads the same structured state (plus its own
action history) and names the next action. Everything else is unchanged:

* same 160 test questions (held-out companies), same environment seed;
* every gate call, real or simulated, is priced with the same API cost and
  latency model, so the conditions differ *only in the decisions taken*;
* the real model's measured local wall-clock time is reported separately.

Results stream to ``artifacts/lab/real_llm_progress.jsonl`` (one line per
question and condition) so an interrupted run resumes where it stopped, and the
final report is written to ``artifacts/lab/real_llm.json``.

    uv run jev-lab-real --model llama3.2:3b
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np

from jev_cot.lab.jev import LabJEV
from jev_cot.lab.pipeline import (
    ARTIFACTS,
    EVAL_SEEDS,
    SAFETY_TAU,
    _log,
    per_task,
    summarize,
)
from jev_cot.lab.policies import JEVPolicy, OllamaSelfGate, SelfGateSim, run_episode
from jev_cot.lab.stats import paired_test
from jev_cot.lab.tasks import by_split, generate_tasks

OUT = ARTIFACTS / "real_llm.json"
PROGRESS = ARTIFACTS / "real_llm_progress.jsonl"
MARGIN = 0.05


def _load_progress(model: str, seed: int) -> dict[tuple[str, str], dict[str, Any]]:
    done: dict[tuple[str, str], dict[str, Any]] = {}
    if PROGRESS.exists():
        for line in PROGRESS.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec["model"] == model and rec["seed"] == seed:
                done[(rec["condition"], rec["task_id"])] = rec["result"]
    return done


def hypotheses(B: list[dict[str, Any]], C: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """H1-H5 exactly as in the main experiment, with the real LLM as B."""
    spec = [
        ("H1", "Fewer unnecessary operations", "unnecessary_ops", "less"),
        ("H2", "Lower end-to-end latency", "latency_ms", "less"),
        ("H3", "Lower cost per query", "cost_usd", "less"),
        ("H4", "Grounding holds (non-inferior)", "grounding_recall", "two-sided"),
        ("H5", "Answer quality holds (non-inferior)", "quality", "two-sided"),
    ]
    out = []
    for hid, title, metric, alt in spec:
        r = paired_test(per_task(B, metric), per_task(C, metric), alternative=alt)
        if alt == "less":
            ok = r["p_value"] < 0.05 and r["ci_high"] < 0
        else:
            ok = r["ci_low"] > -MARGIN
        out.append({"id": hid, "title": title, "metric": metric, "result": r, "supported": ok})
    return out


def run(model: str = "llama3.2:3b", host: str = "http://localhost:11434", limit: int = 0) -> None:
    res_path = ARTIFACTS / "results.json"
    if not res_path.exists():
        raise SystemExit("Run the main experiment first (jev-lab --rerun).")
    meta = json.loads(res_path.read_text(encoding="utf-8"))["meta"]
    seed = EVAL_SEEDS[0]
    per_company = 16 if meta.get("quick") else 40
    test_t = by_split(generate_tasks(seed=meta["seed"], per_company=per_company), "test")
    if limit:
        test_t = test_t[:limit]
    jev = LabJEV.load(ARTIFACTS / "jev_model")

    real_gate = OllamaSelfGate(model=model, host=host, timeout=120.0, charge="api")
    esc_gate = OllamaSelfGate(model=model, host=host, timeout=120.0, charge="api")
    policies: dict[str, Any] = {
        "selfgate_real": real_gate,
        "selfgate_sim": SelfGateSim(),
        "jevgate": JEVPolicy(jev),
        "jev_escalate_real": JEVPolicy(jev, tau=SAFETY_TAU, fallback=esc_gate),
    }

    done = _load_progress(model, seed)
    if done:
        _log(f"Resuming: {len(done)} episodes already recorded")
    results: dict[str, list[dict[str, Any]]] = {k: [] for k in policies}
    t_start = time.perf_counter()
    with PROGRESS.open("a", encoding="utf-8") as fh:
        for i, task in enumerate(test_t, 1):
            for name, pol in policies.items():
                key = (name, task.id)
                if key in done:
                    r = done[key]
                else:
                    ep = run_episode(task, seed, pol)
                    r = dict(ep.result)
                    r["seed"] = seed
                    fh.write(
                        json.dumps(
                            {
                                "model": model,
                                "seed": seed,
                                "condition": name,
                                "task_id": task.id,
                                "result": r,
                            }
                        )
                        + "\n"
                    )
                    fh.flush()
                results[name].append(r)
            if i % 5 == 0 or i == len(test_t):
                el = time.perf_counter() - t_start
                _log(f"{i}/{len(test_t)} questions  ({el / 60:.1f} min elapsed)")

    B, C = results["selfgate_real"], results["jevgate"]
    hyps = hypotheses(B, C)
    sim_vs_real = {
        m: paired_test(per_task(results["selfgate_sim"], m), per_task(B, m))
        for m in ("quality", "correct", "unnecessary_ops", "steps", "cost_usd")
    }
    measured = real_gate.measured_ms + esc_gate.measured_ms
    report = {
        "meta": {
            "generated_at": datetime.now(UTC).isoformat(),
            "model": model,
            "eval_seed": seed,
            "n_tasks": len(test_t),
            "pricing": "every gate call priced with the shared API cost/latency model",
            "tau": SAFETY_TAU,
            "prompt": "structured state + the agent's own action history",
            "complete": not limit,
        },
        "conditions": {
            "selfgate_real": {"label": f"LLM Self-Gate (real: {model})", "short": "B"},
            "selfgate_sim": {"label": "LLM Self-Gate (simulated)", "short": "B-sim"},
            "jevgate": {"label": "JEV-Gate", "short": "C"},
            "jev_escalate_real": {"label": f"JEV + Escalation to {model}", "short": "C+"},
        },
        "summary": {k: summarize(v) for k, v in results.items()},
        "hypotheses": hyps,
        "sim_vs_real": sim_vs_real,
        "llm_calls": {
            "measured_calls_this_run": len(measured),
            "measured_ms_mean": float(np.mean(measured)) if measured else None,
            "measured_ms_p95": float(np.percentile(measured, 95)) if measured else None,
            "parse_failures": real_gate.parse_failures + esc_gate.parse_failures,
            "escalated_calls": int(sum(r["escalations"] for r in results["jev_escalate_real"])),
        },
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"Wrote {OUT}")
    for h in hyps:
        r = h["result"]
        _log(
            f"{h['id']} {h['metric']}: B={r['mean_a']:.4g} C={r['mean_b']:.4g} "
            f"p={r['p_value']:.2g} -> {'SUPPORTED' if h['supported'] else 'not supported'}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-run the main comparison with a real LLM gate.")
    ap.add_argument("--model", default="llama3.2:3b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--limit", type=int, default=0, help="only the first N test questions")
    args = ap.parse_args()
    run(model=args.model, host=args.host, limit=args.limit)


if __name__ == "__main__":
    main()
