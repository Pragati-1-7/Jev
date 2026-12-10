"""
Quick decisions: two typed decisions per Ask JEV question, answered by Jev OS and by an LLM.

The 20 labelled sample questions of the five Ask JEV domains each carry two ground-truth labels:
which domain the question is about, and whether it needs the calculator (``kind ==
"Calculation"``). Jev OS answers both in one ``/v1/systemone`` call (a ``choice`` and a
``noul``); the LLM gets the same two questions in one prompt and must reply in a fixed format.
This is the kind of fast routing decision Jev-style models are built for, unlike the agent's
next-step control decision, which our trained JEV gate handles (see :mod:`jev_cot.lab.speed`).
"""

from __future__ import annotations

import re
import statistics
import time
from typing import Any

import requests

from jev_cot.lab.domains import DOMAINS

DOMAIN_CRITERIA = {
    "education": "Studying, exams, grades, CGPA, learning methods, school or university policy",
    "healthcare": "Health, medicine, disease, vaccines, BMI, blood pressure, nutrition",
    "agriculture": "Farming, crops, seasons, fertiliser, irrigation, soil",
    "finance": "Money, loans, EMI, interest, investment, savings, tax",
    "climate": "Climate change, emissions, energy use, carbon, climate agreements",
}
CALC_Q = (
    "Does answering this question require doing arithmetic on numbers (a calculation), "
    "rather than only looking up or explaining facts?"
)


def labelled_questions() -> list[dict[str, Any]]:
    return [
        {"question": s["q"], "domain": dom_id, "needs_calc": s["kind"] == "Calculation"}
        for dom_id, dom in DOMAINS.items()
        for s in dom["samples"]
    ]


def jevos_decide(client: Any, question: str) -> dict[str, Any]:
    answers, ms = client.systemone(
        question,
        {
            "domain": {
                "type": "choice",
                "instructions": "Which subject area is this question about?",
                "criteria": DOMAIN_CRITERIA,
            },
            "needs_calc": {"type": "noul", "instructions": CALC_Q},
        },
    )
    d = answers.get("domain", {})
    p_calc = float(answers.get("needs_calc", {}).get("noul", 0.0))
    return {
        "domain": str(d.get("choice", "")),
        "domain_conf": float(d.get("confidence", 0.0)),
        "needs_calc": p_calc >= 0.5,
        "p_calc": p_calc,
        "ms": ms,
    }


def llm_decide(model: str, host: str, question: str, timeout: float = 120) -> dict[str, Any]:
    prompt = (
        "Answer two questions about the user question below.\n"
        f"1. Domain: one of {', '.join(DOMAIN_CRITERIA)}.\n"
        f"2. Calculation: {CALC_Q} Answer yes or no.\n"
        "Reply exactly in this format and nothing else:\n"
        "DOMAIN: <domain>\nCALCULATION: <yes|no>\n\n"
        f"User question: {question}"
    )
    t0 = time.perf_counter()
    r = requests.post(
        f"{host.rstrip('/')}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "num_predict": 20},
        },
        timeout=timeout,
    )
    ms = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    text = str(r.json().get("response", "")).lower()
    dom = next((d for d in DOMAIN_CRITERIA if d in text), "")
    m = re.search(r"calculation:\s*(yes|no)", text)
    return {"domain": dom, "needs_calc": bool(m and m.group(1) == "yes"), "ms": ms}


def _score(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    got = [r[key] for r in rows]
    ms = [g["ms"] for g in got]
    return {
        "domain_acc": statistics.mean(g["domain"] == r["domain"] for g, r in zip(got, rows)),
        "calc_acc": statistics.mean(g["needs_calc"] == r["needs_calc"] for g, r in zip(got, rows)),
        "both_acc": statistics.mean(
            g["domain"] == r["domain"] and g["needs_calc"] == r["needs_calc"]
            for g, r in zip(got, rows)
        ),
        "p50_ms": statistics.median(ms),
        "mean_ms": statistics.mean(ms),
        "n": len(rows),
    }


def run_quick(
    *, jevos_host: str | None, llm_model: str | None, ollama_host: str = "http://localhost:11434"
) -> dict[str, Any]:
    rows = labelled_questions()
    out: dict[str, Any] = {"jevos": None, "llm": None}
    if jevos_host:
        from jev_cot.lab.jevos import JevOSClient

        c = JevOSClient(host=jevos_host)
        jevos_decide(c, "warm-up question")
        for r in rows:
            r["jevos"] = jevos_decide(c, r["question"])
        out["jevos"] = _score(rows, "jevos")
    if llm_model:
        llm_decide(llm_model, ollama_host, "warm-up question")
        for r in rows:
            r["llm"] = llm_decide(llm_model, ollama_host, r["question"])
        out["llm"] = _score(rows, "llm") | {"model": llm_model}
    out["rows"] = rows
    return out
