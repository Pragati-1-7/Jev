"""
jev_cot.lab.pipeline
====================
The full JEV Lab experiment, end to end and reproducible:

    benchmark -> JEV training (hindsight + DAgger) -> calibration ->
    5-condition evaluation -> hypothesis tests -> escalation frontier ->
    ablations -> generalization -> explainability -> results.json

Run:  uv run python -m jev_cot.lab.pipeline   (about 1-3 minutes on a laptop CPU)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from jev_cot.lab import ARTIFACT_VERSION
from jev_cot.lab.env import (
    FEATURE_DESCRIPTIONS,
    FEATURE_GROUPS,
    FEATURES,
    GATE_OUTPUT_TOKENS,
    GATE_PROMPT_TOKENS,
    LLM_DECODE_MS_PER_TOKEN,
    LLM_PREFILL_MS_PER_TOKEN,
    LLM_TTFT_MS,
    MAX_STEPS,
    PRICE_IN_PER_TOKEN,
    PRICE_OUT_PER_TOKEN,
    RETRIEVAL_MS,
)
from jev_cot.lab.jev import SIZE_PARAMS, LabJEV
from jev_cot.lab.policies import (
    JEVPolicy,
    OraclePolicy,
    SelfGateSim,
    VanillaPolicy,
    run_episode,
)
from jev_cot.lab.stats import calibration_report, classification_report, mean_ci, paired_test
from jev_cot.lab.tasks import COMPANIES, QUESTION_TYPES, SPLITS, Task, by_split, generate_tasks
from jev_cot.lab.training import collect, train_jev

ROOT = Path(os.environ.get("JEV_LAB_ROOT") or Path(__file__).resolve().parents[3])
ARTIFACTS = ROOT / "artifacts" / "lab"
EVAL_SEEDS = [1000, 1001, 1002]
SAFETY_TAU = 0.8  # pre-declared conservative escalation setting for condition C+
METRICS = (
    "cost_usd",
    "latency_ms",
    "steps",
    "llm_calls",
    "gate_llm_calls",
    "unnecessary_ops",
    "grounding_recall",
    "grounding_precision",
    "quality",
    "correct",
    "unsupported_claims",
    "in_tokens",
    "escalations",
)
CONDITION_META = {
    "vanilla": {"label": "Vanilla RAG", "short": "A", "desc": "One retrieval, then answer"},
    "selfgate": {"label": "LLM Self-Gate", "short": "B", "desc": "The LLM decides every step"},
    "jevgate": {"label": "JEV-Gate", "short": "C", "desc": "Calibrated classifier decides"},
    "jev_escalate": {
        "label": "JEV + Escalation",
        "short": "C+",
        "desc": f"JEV decides; calls below {SAFETY_TAU:.0%} confidence go to the LLM",
    },
    "oracle": {"label": "Oracle", "short": "★", "desc": "Perfect information upper bound"},
}


LOG_SINKS: list[Any] = []  # callables(str); the server uses this to stream progress


def _log(msg: str) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    line = f"[jev-lab {datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    for sink in LOG_SINKS:
        sink(line)


def evaluate(policy: Any, tasks: list[Task], seeds: list[int]) -> list[dict[str, Any]]:
    out = []
    for t in tasks:
        for s in seeds:
            ep = run_episode(t, s, policy)
            r = dict(ep.result)
            r["seed"] = s
            out.append(r)
    return out


def per_task(results: list[dict[str, Any]], metric: str) -> np.ndarray:
    agg: dict[str, list[float]] = defaultdict(list)
    for r in results:
        agg[r["task_id"]].append(float(r[metric]))
    return np.array([np.mean(agg[k]) for k in sorted(agg)])


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    s: dict[str, Any] = {}
    for m in METRICS:
        s[m] = mean_ci(per_task(results, m))
    lat = np.array([r["latency_ms"] for r in results])
    s["latency_p50"] = float(np.percentile(lat, 50))
    s["latency_p95"] = float(np.percentile(lat, 95))
    s["n_episodes"] = len(results)
    return s


def distribution(results: list[dict[str, Any]], metric: str, bins: np.ndarray) -> list[int]:
    h, _ = np.histogram([r[metric] for r in results], bins=bins)
    return [int(x) for x in h]


def breakdown(results: list[dict[str, Any]], key: str) -> dict[str, dict[str, float]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        groups[r[key]].append(r)
    return {
        g: {
            m: float(np.mean([r[m] for r in rs]))
            for m in ("cost_usd", "latency_ms", "steps", "quality", "grounding_recall", "correct")
        }
        for g, rs in groups.items()
    }


def choose_tau(model: LabJEV, calib_tasks: list[Task]) -> dict[str, Any]:
    """Pick the escalation threshold on the calibration split (never on test)."""
    base = evaluate(SelfGateSim(), calib_tasks, [500])
    target_q = float(np.mean([r["quality"] for r in base]))
    best: dict[str, Any] | None = None
    tried = []
    for tau in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9):
        res = evaluate(JEVPolicy(model, tau=tau), calib_tasks, [500])
        q = float(np.mean([r["quality"] for r in res]))
        c = float(np.mean([r["cost_usd"] for r in res]))
        tried.append({"tau": tau, "quality": q, "cost_usd": c})
        if q >= target_q - 0.005 and (best is None or c < best["cost_usd"]):
            best = {"tau": tau, "quality": q, "cost_usd": c}
    if best is None:
        best = max(tried, key=lambda d: d["quality"])
    return {"tau": best["tau"], "target_quality": target_q, "candidates": tried}


def policy_maps(model: LabJEV) -> list[dict[str, Any]]:
    archetypes = {
        "Numeric question, not yet computed": {
            "question_complexity": 2.0,
            "numeric_question": 1.0,
            "ambiguity_signal": 0.15,
            "has_computed": 0.0,
            "has_branched": 0.0,
        },
        "Ambiguous causal question, not yet branched": {
            "question_complexity": 2.5,
            "numeric_question": 0.0,
            "ambiguity_signal": 0.75,
            "has_computed": 0.0,
            "has_branched": 0.0,
        },
        "Simple factual lookup": {
            "question_complexity": 1.0,
            "numeric_question": 0.0,
            "ambiguity_signal": 0.08,
            "has_computed": 0.0,
            "has_branched": 0.0,
        },
    }
    xs = [round(x, 2) for x in np.linspace(0, 1, 21)]
    ys = list(range(0, 13))
    maps = []
    for name, base in archetypes.items():
        rows = []
        for st in ys:
            for cov in xs:
                retr = round(st * 0.75)
                rows.append(
                    {
                        **base,
                        "num_steps_taken": float(st),
                        "num_retrievals": float(retr),
                        "num_computations": 0.0,
                        "num_branches": 0.0,
                        "evidence_count": float(retr),
                        "coverage_signal": float(cov),
                        "last_retrieval_gain": 1.0 if cov > 0 else 0.0,
                        "distinct_documents_seen": float(min(retr, 2)),
                        "steps_since_progress": 0.0,
                        "context_ktokens": 0.9 + 0.55 * retr,
                    }
                )
        proba = model.predict_proba_rows(rows)
        cells = [
            {
                "steps": int(r["num_steps_taken"]),
                "coverage": r["coverage_signal"],
                "action": model.classes[int(p.argmax())],
                "confidence": float(p.max()),
            }
            for r, p in zip(rows, proba, strict=True)
        ]
        maps.append({"name": name, "base": base, "x": xs, "y": ys, "cells": cells})
    return maps


def latency_bench(model: LabJEV, rows: list[dict[str, float]]) -> dict[str, float]:
    times = []
    for i in range(400):
        _, _, _, ms = model.decide(rows[i % len(rows)])
        times.append(ms)
    arr = np.array(times[20:])
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(arr.mean()),
    }


def run(seed: int = 42, quick: bool = False) -> dict[str, Any]:
    t_start = time.perf_counter()
    stages: list[dict[str, Any]] = []

    def stage(name: str, t0: float) -> None:
        stages.append({"stage": name, "seconds": round(time.perf_counter() - t0, 2)})
        _log(f"OK {name} ({stages[-1]['seconds']}s)")

    # ── 1. Benchmark ────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    tasks = generate_tasks(seed=seed, per_company=16 if quick else 40)
    train_t, calib_t, test_t = (
        by_split(tasks, "train"),
        by_split(tasks, "calib"),
        by_split(tasks, "test"),
    )
    eval_seeds = EVAL_SEEDS[:1] if quick else EVAL_SEEDS
    stage("Generate FinTrace benchmark", t0)

    # ── 2. Train JEV (hindsight relabeling + DAgger) ───────────────────────
    t0 = time.perf_counter()
    trained = train_jev(train_t, calib_t, size="M", dagger_rounds=2 if quick else 3, log=_log)
    jev = trained.model
    stage("Train JEV (hindsight + DAgger)", t0)

    # ── 3. Calibrate on held-out companies ─────────────────────────────────
    t0 = time.perf_counter()
    cal_rec = collect(calib_t, [200, 201, 202, 203], JEVPolicy(jev))
    jev.calibrate(cal_rec.rows, cal_rec.oracle)
    test_rec = collect(test_t, [300], JEVPolicy(jev))
    y_idx = np.array([jev.classes.index(y) if y in jev.classes else 0 for y in test_rec.oracle])
    raw_p = jev.predict_proba_rows(test_rec.rows, calibrated=False)
    cal_p = jev.predict_proba_rows(test_rec.rows, calibrated=True)
    calib_raw = calibration_report(raw_p, y_idx)
    calib_cal = calibration_report(cal_p, y_idx)
    preds = [jev.classes[i] for i in cal_p.argmax(axis=1)]
    cls_report = classification_report(test_rec.oracle, preds, jev.classes)
    stage("Calibrate JEV (isotonic)", t0)

    # ── 4. Main experiment ─────────────────────────────────────────────────
    t0 = time.perf_counter()
    tau_info = choose_tau(jev, calib_t)
    tau = tau_info["tau"]
    policies: dict[str, Any] = {
        "vanilla": VanillaPolicy(),
        "selfgate": SelfGateSim(),
        "jevgate": JEVPolicy(jev),
        "jev_escalate": JEVPolicy(jev, tau=SAFETY_TAU),
        "oracle": OraclePolicy(),
    }
    results = {name: evaluate(p, test_t, eval_seeds) for name, p in policies.items()}
    summaries = {name: summarize(r) for name, r in results.items()}
    stage("Run 5-condition experiment", t0)

    # ── 5. Hypotheses (B = self-gate vs C = JEV-gate, paired by task) ──────
    t0 = time.perf_counter()
    B, C = results["selfgate"], results["jevgate"]
    margin = 0.05
    h1 = paired_test(
        per_task(B, "unnecessary_ops"), per_task(C, "unnecessary_ops"), alternative="less"
    )
    h2 = paired_test(per_task(B, "latency_ms"), per_task(C, "latency_ms"), alternative="less")
    h3 = paired_test(per_task(B, "cost_usd"), per_task(C, "cost_usd"), alternative="less")
    h4 = paired_test(per_task(B, "grounding_recall"), per_task(C, "grounding_recall"))
    h5 = paired_test(per_task(B, "quality"), per_task(C, "quality"))
    hypotheses = [
        {
            "id": "H1",
            "title": "Fewer unnecessary operations",
            "claim": "JEV performs fewer wasted actions than the LLM self-gate",
            "metric": "unnecessary_ops",
            "test": "Wilcoxon signed-rank (one-sided) + paired bootstrap CI",
            "result": h1,
            "supported": h1["p_value"] < 0.05 and h1["ci_high"] < 0,
        },
        {
            "id": "H2",
            "title": "Lower end-to-end latency",
            "claim": "JEV lowers latency per query, including JEV's own inference time",
            "metric": "latency_ms",
            "test": "Wilcoxon signed-rank (one-sided) + paired bootstrap CI",
            "result": h2,
            "supported": h2["p_value"] < 0.05 and h2["ci_high"] < 0,
        },
        {
            "id": "H3",
            "title": "Lower cost per query",
            "claim": "JEV lowers USD cost per completed query",
            "metric": "cost_usd",
            "test": "Wilcoxon signed-rank (one-sided) + paired bootstrap CI",
            "result": h3,
            "supported": h3["p_value"] < 0.05 and h3["ci_high"] < 0,
        },
        {
            "id": "H4",
            "title": "Grounding holds",
            "claim": f"Evidence recall is non-inferior (margin −{margin})",
            "metric": "grounding_recall",
            "test": f"Non-inferiority: 95% CI lower bound of Δ > −{margin}",
            "result": h4,
            "supported": h4["ci_low"] > -margin,
        },
        {
            "id": "H5",
            "title": "Answer quality holds",
            "claim": f"Answer quality is non-inferior (margin −{margin})",
            "metric": "quality",
            "test": f"Non-inferiority: 95% CI lower bound of Δ > −{margin}",
            "result": h5,
            "supported": h5["ci_low"] > -margin,
        },
        {
            "id": "H6",
            "title": "Confidence is calibrated",
            "claim": "JEV's confidence matches its accuracy (ECE ≤ 0.05)",
            "method": jev.calibration_method,
            "metric": "ece",
            "test": "Expected Calibration Error, 10 bins, held-out companies",
            "result": {
                "ece": calib_cal["ece"],
                "ece_raw": calib_raw["ece"],
                "brier": calib_cal["brier"],
            },
            "supported": calib_cal["ece"] <= 0.05,
        },
    ]
    esc_vs_self = {
        m: paired_test(per_task(B, m), per_task(results["jev_escalate"], m))
        for m in ("cost_usd", "latency_ms", "quality", "grounding_recall")
    }
    stage("Hypothesis tests", t0)

    # ── 6. Escalation frontier ──────────────────────────────────────────────
    t0 = time.perf_counter()
    frontier = []
    for t in [0.0, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.01]:
        res = evaluate(JEVPolicy(jev, tau=t), test_t, eval_seeds[:1])
        steps_total = sum(r["steps"] for r in res)
        frontier.append(
            {
                "tau": min(t, 1.0),
                "cost_usd": float(np.mean([r["cost_usd"] for r in res])),
                "latency_ms": float(np.mean([r["latency_ms"] for r in res])),
                "quality": float(np.mean([r["quality"] for r in res])),
                "correct": float(np.mean([r["correct"] for r in res])),
                "escalation_rate": float(sum(r["escalations"] for r in res) / max(steps_total, 1)),
            }
        )
    stage("Escalation frontier sweep", t0)

    # ── 7. Ablations ────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    abl_seeds = eval_seeds[:1]

    def env_eval(model: LabJEV) -> dict[str, float]:
        res = evaluate(JEVPolicy(model), test_t, abl_seeds)
        return {
            "quality": float(np.mean([r["quality"] for r in res])),
            "cost_usd": float(np.mean([r["cost_usd"] for r in res])),
            "unnecessary_ops": float(np.mean([r["unnecessary_ops"] for r in res])),
            "steps": float(np.mean([r["steps"] for r in res])),
        }

    def state_acc(model: LabJEV) -> float:
        p = model.predict_proba_rows(test_rec.rows, calibrated=False)
        pr = [model.classes[i] for i in p.argmax(axis=1)]
        return float(np.mean([a == b for a, b in zip(pr, test_rec.oracle, strict=True)]))

    label_ablation = [
        {
            "variant": "Imitation of LLM (original design)",
            "key": "imitation",
            **env_eval(trained.imitation),
            "oracle_agreement": state_acc(trained.imitation),
        },
        {
            "variant": "Hindsight relabeling",
            "key": "hindsight",
            **env_eval(trained.hindsight_round0),
            "oracle_agreement": state_acc(trained.hindsight_round0),
        },
        {
            "variant": "Hindsight + DAgger (JEV v2)",
            "key": "dagger",
            **env_eval(jev),
            "oracle_agreement": state_acc(jev),
        },
    ]

    size_ablation = []
    for size in ("S", "M", "L"):
        m = jev if size == "M" else train_jev(train_t, calib_t, size=size, dagger_rounds=2).model
        if m.calibrator is None:
            m.calibrate(cal_rec.rows, cal_rec.oracle)
        cp = m.predict_proba_rows(test_rec.rows)
        ece = calibration_report(
            cp, np.array([m.classes.index(y) if y in m.classes else 0 for y in test_rec.oracle])
        )["ece"]
        size_ablation.append(
            {
                "size": size,
                "trees": m.n_trees(),
                "leaves": m.n_leaves(),
                "params": SIZE_PARAMS[size],
                "accuracy": state_acc(m),
                "ece": ece,
                "latency": latency_bench(m, test_rec.rows),
                **env_eval(m),
            }
        )

    feature_ablation = [{"group": "All features", "accuracy": state_acc(jev), **env_eval(jev)}]
    for group, feats in FEATURE_GROUPS.items():
        keep = tuple(f for f in FEATURES if f not in feats)
        m = train_jev(train_t, calib_t, features=keep, dagger_rounds=1).model
        feature_ablation.append(
            {"group": f"− {group}", "removed": list(feats), "accuracy": state_acc(m), **env_eval(m)}
        )

    learning_curve = []
    rng = np.random.default_rng(seed)
    n_all = len(trained.train_rows)
    for frac in (0.01, 0.03, 0.1, 0.25, 0.5, 1.0):
        n = max(60, int(n_all * frac))
        idx = rng.choice(n_all, size=min(n, n_all), replace=False)
        labs = [trained.train_labels[i] for i in idx]
        m = LabJEV(size="M").fit([trained.train_rows[i] for i in idx], labs)
        learning_curve.append(
            {"fraction": frac, "n_states": int(len(idx)), "accuracy": state_acc(m), **env_eval(m)}
        )
    stage("Ablations (labels, size, features, data)", t0)

    # ── 8. Generalization: sector shift ─────────────────────────────────────
    t0 = time.perf_counter()
    tech_train = [t for t in train_t if t.sector == "Technology"]
    ind_train = [t for t in train_t if t.sector == "Industrials"]
    ind_test = [t for t in test_t if t.sector == "Industrials"]
    tech_test = [t for t in test_t if t.sector == "Technology"]
    gen = []
    for train_name, tr in (("Technology", tech_train), ("Industrials", ind_train)):
        m = train_jev(tr, calib_t, dagger_rounds=2).model
        for test_name, te in (("Technology", tech_test), ("Industrials", ind_test)):
            rec = collect(te, [300], JEVPolicy(m))
            p = m.predict_proba_rows(rec.rows, calibrated=False)
            pr = [m.classes[i] for i in p.argmax(axis=1)]
            res = evaluate(JEVPolicy(m), te, abl_seeds)
            gen.append(
                {
                    "train": train_name,
                    "test": test_name,
                    "in_domain": train_name == test_name,
                    "accuracy": float(
                        np.mean([a == b for a, b in zip(pr, rec.oracle, strict=True)])
                    ),
                    "quality": float(np.mean([r["quality"] for r in res])),
                    "cost_usd": float(np.mean([r["cost_usd"] for r in res])),
                }
            )
    stage("Cross-sector generalization", t0)

    # ── 9. Explainability ───────────────────────────────────────────────────
    t0 = time.perf_counter()
    importance = jev.global_importance(test_rec.rows)
    pmaps = policy_maps(jev)
    jev_latency = latency_bench(jev, test_rec.rows)
    self_gate_ms = float(
        np.mean(
            [
                LLM_TTFT_MS
                + LLM_PREFILL_MS_PER_TOKEN
                * (r["features"]["context_ktokens"] * 1000 + GATE_PROMPT_TOKENS)
                + LLM_DECODE_MS_PER_TOKEN * GATE_OUTPUT_TOKENS
                for r in [{"features": f} for f in test_rec.rows]
            ]
        )
    )
    stage("Explainability (TreeSHAP, policy maps)", t0)

    # ── 10. Save ────────────────────────────────────────────────────────────
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    jev.save(ARTIFACTS / "jev_model")

    action_mix: dict[str, dict[str, int]] = {}
    for name in ("selfgate", "jevgate", "jev_escalate", "oracle"):
        mix: dict[str, int] = defaultdict(int)
        for task in test_t[:: max(1, len(test_t) // 60)]:
            ep = run_episode(task, eval_seeds[0], policies[name])
            for s in ep.log:
                mix[s.action] += 1
        action_mix[name] = dict(mix)

    sb, sc = summaries["selfgate"], summaries["jevgate"]
    per_query_saving = sb["cost_usd"]["mean"] - sc["cost_usd"]["mean"]
    lat_bins = np.linspace(0, max(r["latency_ms"] for r in results["selfgate"]) * 1.05, 26)
    cost_bins = np.linspace(0, max(r["cost_usd"] for r in results["selfgate"]) * 1.05, 26)

    out: dict[str, Any] = {
        "meta": {
            "version": ARTIFACT_VERSION,
            "generated_at": datetime.now(UTC).isoformat(),
            "seed": seed,
            "quick": quick,
            "eval_seeds": eval_seeds,
            "python": platform.python_version(),
            "machine": platform.processor() or platform.machine(),
            "runtime_seconds": round(time.perf_counter() - t_start, 1),
            "stages": stages,
        },
        "benchmark": {
            "n_tasks": len(tasks),
            "companies": {k: {"name": v[0], "sector": v[1]} for k, v in COMPANIES.items()},
            "splits": {k: list(v) for k, v in SPLITS.items()},
            "split_sizes": {"train": len(train_t), "calib": len(calib_t), "test": len(test_t)},
            "question_types": {
                q: {
                    "count": sum(t.qtype == q for t in tasks),
                    "avg_required": float(
                        np.mean([t.hidden_n_required for t in tasks if t.qtype == q])
                    ),
                    "compute_rate": float(
                        np.mean([t.hidden_needs_compute for t in tasks if t.qtype == q])
                    ),
                    "avg_ambiguity": float(
                        np.mean([t.hidden_ambiguity for t in tasks if t.qtype == q])
                    ),
                    "avg_precision": float(
                        np.mean([t.hidden_precision for t in tasks if t.qtype == q])
                    ),
                }
                for q in QUESTION_TYPES
            },
            "training_states": len(trained.train_rows),
            "calibration_states": len(cal_rec.rows),
            "test_states": len(test_rec.rows),
        },
        "cost_model": {
            "price_in_per_mtok": PRICE_IN_PER_TOKEN * 1e6,
            "price_out_per_mtok": PRICE_OUT_PER_TOKEN * 1e6,
            "ttft_ms": LLM_TTFT_MS,
            "prefill_ms_per_token": LLM_PREFILL_MS_PER_TOKEN,
            "decode_ms_per_token": LLM_DECODE_MS_PER_TOKEN,
            "retrieval_ms": RETRIEVAL_MS,
            "max_steps": MAX_STEPS,
            "pricing_reference": "Gemini 2.5 Flash list price",
        },
        "conditions": CONDITION_META,
        "summary": summaries,
        "distributions": {
            "latency_bins": lat_bins.tolist(),
            "cost_bins": cost_bins.tolist(),
            "latency": {n: distribution(r, "latency_ms", lat_bins) for n, r in results.items()},
            "cost": {n: distribution(r, "cost_usd", cost_bins) for n, r in results.items()},
        },
        "by_qtype": {n: breakdown(r, "qtype") for n, r in results.items()},
        "by_sector": {n: breakdown(r, "sector") for n, r in results.items()},
        "action_mix": action_mix,
        "hypotheses": hypotheses,
        "escalation": {
            "tau": SAFETY_TAU,
            "tau_star": tau,
            "selection": tau_info,
            "vs_selfgate": esc_vs_self,
            "frontier": frontier,
        },
        "calibration": {
            "raw": calib_raw,
            "calibrated": calib_cal,
            "method": jev.calibration_method,
            "selection": jev.calibration_selection,
        },
        "classification": cls_report,
        "training": {"dagger": trained.history, "size": "M", "params": SIZE_PARAMS["M"]},
        "ablations": {
            "labels": label_ablation,
            "size": size_ablation,
            "features": feature_ablation,
            "learning_curve": learning_curve,
        },
        "generalization": gen,
        "explainability": {
            "features": list(FEATURES),
            "descriptions": FEATURE_DESCRIPTIONS,
            "groups": {k: list(v) for k, v in FEATURE_GROUPS.items()},
            "importance": importance,
            "policy_maps": pmaps,
        },
        "efficiency": {
            "jev_decision_latency": jev_latency,
            "llm_gate_decision_ms": self_gate_ms,
            "speedup_per_decision": self_gate_ms / max(jev_latency["p50_ms"], 1e-6),
            "model_leaves": jev.n_leaves(),
            "model_trees": jev.n_trees(),
            "saving_per_query_usd": per_query_saving,
            "saving_per_million_usd": per_query_saving * 1e6,
            "latency_saved_hours_per_million": (sb["latency_ms"]["mean"] - sc["latency_ms"]["mean"])
            * 1e6
            / 3.6e6,
        },
        "test_tasks": [
            {
                "id": t.id,
                "company": t.company,
                "company_name": t.company_name,
                "sector": t.sector,
                "qtype": t.qtype,
                "question": t.question,
                "period": t.period,
            }
            for t in test_t
        ],
    }
    (ARTIFACTS / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    _log(f"Done in {out['meta']['runtime_seconds']}s → {ARTIFACTS / 'results.json'}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the full JEV Lab experiment.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true", help="smaller benchmark, one eval seed")
    args = ap.parse_args()
    run(seed=args.seed, quick=args.quick)


if __name__ == "__main__":
    main()
