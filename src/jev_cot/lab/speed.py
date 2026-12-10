"""
Speed test: how long one next-step decision takes for JEV versus an LLM.

JEV is the trained XGBoost gate in ``artifacts/lab/jev_model``. It runs inside this Python
process on the CPU: no LLM, no GPU, no network. The LLM decision uses the same prompt as the
real-LLM self-gate (``OllamaSelfGate``) on a local Ollama model, so the comparison is "who
decides the next step", with everything else equal.

States are real agent states: the steps of held-out test tasks under the oracle policy.

CLI::

    uv run jev-lab-speed                         # JEV only (works with Ollama switched off)
    uv run jev-lab-speed --llm llama3.2:3b       # JEV vs one LLM, side by side
"""

from __future__ import annotations

import argparse
import platform
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from jev_cot.lab.jev import LabJEV
from jev_cot.lab.pipeline import ARTIFACTS
from jev_cot.lab.policies import OllamaSelfGate, OraclePolicy, run_episode
from jev_cot.lab.tasks import Task, generate_tasks


def collect_states(tasks: list[Task], limit: int = 400) -> list[dict[str, Any]]:
    """Real agent states (features + context) from oracle runs of the given tasks."""
    out: list[dict[str, Any]] = []
    for i, task in enumerate(tasks):
        ep = run_episode(task, seed=i, policy=OraclePolicy())
        for k, s in enumerate(ep.log):
            out.append(
                {
                    "task": task,
                    "history": [x.action for x in ep.log[:k]],
                    "features": s.features,
                    "oracle": s.oracle_action,
                }
            )
            if len(out) >= limit:
                return out
    return out


def _stats(ms: list[float]) -> dict[str, float]:
    a = np.asarray(ms, dtype=float)
    return {
        "n": int(a.size),
        "p50_ms": float(np.median(a)),
        "mean_ms": float(a.mean()),
        "p95_ms": float(np.percentile(a, 95)),
        "min_ms": float(a.min()),
        "max_ms": float(a.max()),
    }


def run_speedtest(
    model: LabJEV,
    states: list[dict[str, Any]],
    *,
    n_jev: int = 1000,
    llm_model: str | None = None,
    llm_runs: int = 5,
    host: str = "http://localhost:11434",
    jevos_runs: int = 0,
    jevos_host: str = "http://127.0.0.1:8017",
) -> dict[str, Any]:
    """Time ``n_jev`` single JEV decisions and (optionally) ``llm_runs`` LLM decisions."""
    if not states:
        raise ValueError("no states to decide on")
    for s in states[:20]:  # warm-up, excluded (first call builds XGBoost caches)
        model.decide(s["features"])
    jev_ms: list[float] = []
    for i in range(n_jev):
        jev_ms.append(model.decide(states[i % len(states)]["features"])[3])
    X = model._matrix([s["features"] for s in states] * max(1, 10000 // len(states)))
    t0 = time.perf_counter()
    model.predict_proba_matrix(X)
    batch_ms = (time.perf_counter() - t0) * 1000
    edges = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0, float("inf")]
    hist = [
        {"bin": f"{lo:g}-{hi:g} ms" if hi != float("inf") else f">{lo:g} ms", "n": int(c)}
        for lo, hi, c in zip(
            edges[:-1], edges[1:], np.histogram(jev_ms, bins=edges)[0], strict=True
        )
    ]
    out: dict[str, Any] = {
        "machine": {
            "cpu": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "os": f"{platform.system()} {platform.release()}",
        },
        "jev": _stats(jev_ms)
        | {
            "what": "Trained XGBoost gate (320 trees, 15 features), in-process on the CPU",
            "uses_llm": False,
            "batch": {
                "n": int(X.shape[0]),
                "total_ms": batch_ms,
                "per_decision_ms": batch_ms / X.shape[0],
            },
            "histogram": hist,
        },
        "llm": None,
        "samples": [],
    }
    out["jev"]["accuracy"] = float(
        np.mean([model.decide(s["features"])[0] == s["oracle"] for s in states])
    )
    out["jev"]["accuracy_n"] = len(states)
    picks = states[:: max(1, len(states) // llm_runs)][:llm_runs]
    rows = {id(s): _row(s) for s in picks}
    for s in picks:
        j_action, j_conf, _, j_ms = model.decide(s["features"])
        rows[id(s)]["jev"] = {"action": j_action, "confidence": j_conf, "ms": j_ms}
    out["jevos"] = None
    if jevos_runs:
        from jev_cot.lab.jevos import JevOSClient, JevOSGate

        jg = JevOSGate(JevOSClient(host=jevos_host))
        jg.decide(_ep(states[0]), states[0]["features"])  # warm-up, excluded
        jg.measured_ms.clear()
        sample = states[:: max(1, len(states) // jevos_runs)][:jevos_runs]
        hits = []
        for s in sample:
            d = jg.decide(_ep(s), s["features"])
            hits.append(d["action"] == s["oracle"])
        for s in picks:
            d = jg.decide(_ep(s), s["features"])
            rows[id(s)]["jevos"] = {
                "action": d["action"],
                "confidence": d["confidence"],
                "ms": jg.measured_ms[-1],
            }
        out["jevos"] = _stats(jg.measured_ms[: len(sample)]) | {
            "what": "Jev OS decision model via its local /v1/systemone server (CPU)",
            "uses_llm": False,
            "accuracy": float(np.mean(hits)),
            "accuracy_n": len(hits),
        }
    if llm_model:
        gate = OllamaSelfGate(model=llm_model, host=host, timeout=120)
        t0 = time.perf_counter()
        gate.decide(_ep(picks[0]), picks[0]["features"])  # first call loads the model
        cold_ms = (time.perf_counter() - t0) * 1000
        llm_ms: list[float] = []
        for s in picks:
            d = gate.decide(_ep(s), s["features"])
            llm_ms.append(gate.measured_ms[-1])
            rows[id(s)]["llm"] = {"action": d["action"], "ms": gate.measured_ms[-1]}
        out["llm"] = _stats(llm_ms) | {
            "model": llm_model,
            "what": f"{llm_model} via Ollama, same decision prompt as the LLM self-gate",
            "uses_llm": True,
            "first_call_ms": cold_ms,
            "accuracy": float(
                np.mean([rows[id(s)]["llm"]["action"] == s["oracle"] for s in picks])
            ),
            "accuracy_n": len(picks),
        }
        out["speedup"] = out["llm"]["p50_ms"] / out["jev"]["p50_ms"]
    if out["jevos"] or out["llm"]:
        out["samples"] = [rows[id(s)] for s in picks]
    return out


def _row(s: dict[str, Any]) -> dict[str, Any]:
    return {"question": s["task"].question, "step": len(s["history"]) + 1, "oracle": s["oracle"]}


def _ep(s: dict[str, Any]) -> Any:
    """The parts of an episode that OllamaSelfGate reads and updates."""
    return SimpleNamespace(
        task=s["task"],
        log=[SimpleNamespace(action=a) for a in s["history"]],
        latency_ms=0.0,  # counters OllamaSelfGate.decide adds to; unused here
        cost_usd=0.0,
        in_tokens=0,
        out_tokens=0,
        llm_calls=0,
        gate_llm_calls=0,
    )


def held_out_states(
    seed: int = 42, per_company: int = 40, limit: int = 400
) -> list[dict[str, Any]]:
    tasks = [t for t in generate_tasks(seed=seed, per_company=per_company) if t.split == "test"]
    return collect_states(tasks, limit)


def _ms(v: float) -> str:
    return f"{v:.3f} ms" if v < 10 else f"{v:,.0f} ms"


def main() -> None:
    ap = argparse.ArgumentParser(description="Time JEV decisions next to Jev OS and/or an LLM.")
    ap.add_argument("--n", type=int, default=1000, help="number of JEV decisions to time")
    ap.add_argument("--jevos", action="store_true", help="also time Jev OS (jev.exe serve)")
    ap.add_argument("--jevos-runs", type=int, default=40)
    ap.add_argument("--jevos-host", default="http://127.0.0.1:8017")
    ap.add_argument("--llm", default=None, help="also time an Ollama model, e.g. llama3.2:3b")
    ap.add_argument("--llm-runs", type=int, default=5)
    ap.add_argument("--host", default="http://localhost:11434")
    args = ap.parse_args()

    model = LabJEV.load(ARTIFACTS / "jev_model")
    states = held_out_states()
    r = run_speedtest(
        model,
        states,
        n_jev=args.n,
        llm_model=args.llm,
        llm_runs=args.llm_runs,
        host=args.host,
        jevos_runs=args.jevos_runs if args.jevos else 0,
        jevos_host=args.jevos_host,
    )
    j = r["jev"]
    print(
        f"\nMachine: {r['machine']['cpu']} | {r['machine']['os']} | Python {r['machine']['python']}"
    )
    print(f"States : {len(states)} real agent states from held-out test companies\n")
    print("JEV (our trained model, in-process, NO LLM, NO GPU, NO network)")
    print(
        f"  {j['n']} single decisions: median {j['p50_ms']:.3f} ms | mean {j['mean_ms']:.3f} ms"
        f" | p95 {j['p95_ms']:.3f} ms | fastest {j['min_ms']:.3f} ms"
    )
    b = j["batch"]
    print(
        f"  batch of {b['n']:,} decisions: {b['total_ms']:.1f} ms total"
        f" ({b['per_decision_ms'] * 1000:.1f} microseconds each)"
    )
    print(f"  matched the best action on {j['accuracy']:.0%} of {j['accuracy_n']} states")
    if r["jevos"]:
        o = r["jevos"]
        print("\nJev OS (decision model, local server on the CPU, NO LLM)")
        print(
            f"  {o['n']} decisions: median {_ms(o['p50_ms'])} | mean {_ms(o['mean_ms'])}"
            f" | fastest {_ms(o['min_ms'])}"
        )
        print(f"  matched the best action on {o['accuracy']:.0%} of {o['accuracy_n']} states")
    if r["llm"]:
        m = r["llm"]
        print(f"\nLLM decision ({m['model']} via Ollama, same job: pick the next step)")
        print(f"  first call (loads the model): {m['first_call_ms']:,.0f} ms")
        print(
            f"  {m['n']} decisions: median {m['p50_ms']:,.0f} ms | mean {m['mean_ms']:,.0f} ms"
            f" | fastest {m['min_ms']:,.0f} ms"
        )
        print(f"  matched the best action on {m['accuracy']:.0%} of {m['accuracy_n']} states")
    for key, label in (("jevos", "Jev OS"), ("llm", "the LLM")):
        if r[key]:
            print(f"\nJEV decides {r[key]['p50_ms'] / j['p50_ms']:,.0f}x faster than {label}.")
    if r["samples"]:
        cols = [c for c in ("jev", "jevos", "llm") if r[c]]
        names = {"jev": "JEV", "jevos": "Jev OS", "llm": "LLM"}
        print("\n  " + f"{'step':>4}  {'best':10}" + "".join(f"{names[c]:24}" for c in cols))
        for s in r["samples"]:
            cells = "".join(f"{s[c]['action'] + ' (' + _ms(s[c]['ms']) + ')':24}" for c in cols)
            print(f"  {s['step']:>4}  {s['oracle']:10}{cells}")
    print()


if __name__ == "__main__":
    main()
