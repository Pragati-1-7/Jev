"""
jev_cot.lab.askeval
===================
Benchmark Ask JEV: run every reference question of every domain under both gates
(the LLM deciding each step vs JEV deciding each step) with a real local LLM, and
write per-question records plus paired statistics to ``artifacts/lab/ask_eval.json``.

    uv run jev-lab-ask-eval                  # all 20 reference questions, llama3.2:3b
    uv run jev-lab-ask-eval --model qwen2.5:3b --repeats 2
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np

from jev_cot.lab.ask import ask, score_reference
from jev_cot.lab.domains import DOMAINS
from jev_cot.lab.jev import LabJEV
from jev_cot.lab.pipeline import ARTIFACTS
from jev_cot.lab.stats import paired_test

METRICS = (
    "wall_ms",
    "decision_ms",
    "llm_calls",
    "gate_llm_calls",
    "tokens",
    "est_cost_usd",
    "unproductive",
    "decisions",
    "coverage",
)


def _record(r: dict[str, Any]) -> dict[str, Any]:
    m = r["metrics"]
    out = {k: m[k] for k in METRICS if k in m}
    out["tokens"] = m["tokens_in"] + m["tokens_out"]
    out["actions"] = [s["action"] for s in r["steps"]]
    out["used_calculator"] = bool(r["calculator"])
    ref = r.get("reference") or {}
    out["ref_matched"] = ref.get("matched", 0)
    out["ref_total"] = ref.get("total", 0)
    out["ref_score"] = ref.get("score", 0.0)
    out["fully_correct"] = bool(ref) and ref.get("matched") == ref.get("total")
    out["answer"] = r["answer"]
    return out


def run(model: str, host: str, repeats: int = 1) -> dict[str, Any]:
    jev = LabJEV.load(ARTIFACTS / "jev_model")
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for dom_id, dom in DOMAINS.items():
        for i, s in enumerate(dom["samples"]):
            for rep in range(repeats):
                row: dict[str, Any] = {
                    "domain": dom_id,
                    "kind": s["kind"],
                    "question": s["q"],
                    "repeat": rep,
                }
                for gate in ("jev", "llm"):
                    r = ask(s["q"], gate=gate, jev=jev, model=model, host=host, domain="auto")
                    row[gate] = _record(r)
                    row["detected_domain"] = r["domain"]
                rows.append(row)
                print(
                    f"[{len(rows):>2}] {dom_id}:{i} {s['kind']:<11} "
                    f"JEV {row['jev']['wall_ms'] / 1000:5.1f}s ref {row['jev']['ref_matched']}/"
                    f"{row['jev']['ref_total']} | LLM {row['llm']['wall_ms'] / 1000:5.1f}s ref "
                    f"{row['llm']['ref_matched']}/{row['llm']['ref_total']}",
                    flush=True,
                )
    meta = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model": model,
        "n_questions": len(rows),
        "repeats": repeats,
        "runtime_s": round(time.time() - t0, 1),
        "pricing": "tokens priced at Gemini 2.5 Flash list price ($0.30/$2.50 per 1M in/out)",
    }
    return summarise(rows, meta)


def summarise(rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    """Aggregate per-question rows into summary statistics and paired tests."""

    def col(gate: str, key: str) -> list[float]:
        return [float(r[gate][key]) for r in rows]

    summary = {
        gate: {
            **{k: statistics.fmean(col(gate, k)) for k in METRICS},
            "ref_score": statistics.fmean(col(gate, "ref_score")),
            "fully_correct": statistics.fmean(col(gate, "fully_correct")),
            "calc_used_on_calc_qs": statistics.fmean(
                [float(r[gate]["used_calculator"]) for r in rows if r["kind"] == "Calculation"]
            ),
            "wall_ms_p50": statistics.median(col(gate, "wall_ms")),
        }
        for gate in ("jev", "llm")
    }
    tests = {
        k: paired_test(np.array(col("llm", k)), np.array(col("jev", k)))
        for k in ("wall_ms", "decision_ms", "llm_calls", "tokens", "est_cost_usd", "unproductive")
    }
    tests["ref_score"] = paired_test(
        np.array(col("llm", "ref_score")), np.array(col("jev", "ref_score"))
    )
    by_kind: dict[str, dict[str, Any]] = {}
    for kind in sorted({r["kind"] for r in rows}):
        sub = [r for r in rows if r["kind"] == kind]
        by_kind[kind] = {
            "n": len(sub),
            **{
                f"{g}_{k}": statistics.fmean(float(r[g][k]) for r in sub)
                for g in ("jev", "llm")
                for k in ("wall_ms", "llm_calls", "est_cost_usd", "ref_score")
            },
        }
    routed = sum(r["detected_domain"] == r["domain"] for r in rows) / len(rows)
    return {
        "meta": meta,
        "summary": summary,
        "tests": tests,
        "by_kind": by_kind,
        "domain_routing_accuracy": routed,
        "rows": rows,
    }


def rescore(prev: dict[str, Any]) -> dict[str, Any]:
    """Re-grade stored answers with the current key facts; timings and calls are unchanged."""
    facts = {s["q"]: s["key_facts"] for d in DOMAINS.values() for s in d["samples"]}
    for row in prev["rows"]:
        for gate in ("jev", "llm"):
            rec = row[gate]
            ref = score_reference(rec["answer"], facts[row["question"]])
            rec["ref_matched"], rec["ref_total"] = ref["matched"], ref["total"]
            rec["ref_score"] = ref["score"]
            rec["fully_correct"] = ref["matched"] == ref["total"]
    meta = prev["meta"] | {"rescored_at": datetime.now(UTC).isoformat()}
    return summarise(prev["rows"], meta)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Ask JEV on all reference questions")
    ap.add_argument("--model", default="llama3.2:3b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument(
        "--rescore",
        action="store_true",
        help="re-grade the stored answers against the current key facts (no LLM calls)",
    )
    args = ap.parse_args()
    path = ARTIFACTS / "ask_eval.json"
    if args.rescore:
        out = rescore(json.loads(path.read_text(encoding="utf-8")))
    else:
        out = run(args.model, args.host, args.repeats)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    s = out["summary"]
    print(f"\nwrote {path}")
    for g in ("llm", "jev"):
        print(
            f"{g:>4}: {s[g]['wall_ms'] / 1000:.1f}s  calls {s[g]['llm_calls']:.2f}  "
            f"${s[g]['est_cost_usd']:.5f}  ref {s[g]['ref_score']:.3f}  "
            f"correct {s[g]['fully_correct']:.0%}"
        )


if __name__ == "__main__":
    main()
