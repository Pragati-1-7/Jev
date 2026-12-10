"""
Jev OS: a local decision model served with ``jev.exe serve`` (default http://127.0.0.1:8017).

It speaks Jev's ``POST /v1/systemone`` wire format: a ``state`` (text) plus typed questions
(``noul`` = probability of yes, ``choice`` = one of K described options, ``score``). It reads the
text once and returns probabilities without generating any tokens.

:class:`JevOSGate` asks it the same "which step next?" question the LLM self-gate answers, as a
``choice`` over the agent's actions, so the three deciders (JEV, Jev OS, an LLM) can be compared
on identical states.

Set up (once)::

    vendor/jevos/jev/jev.exe serve      # see scripts/start-jevos.ps1
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests

JEVOS_HOST = os.environ.get("JEVOS_HOST", "http://127.0.0.1:8017")

ACTION_CRITERIA = {
    "RETRIEVE": "Required evidence is still missing, so fetch another passage from the filings.",
    "COMPUTE": "The figures needed are already retrieved and the question asks for a growth rate, "
    "percentage or other calculation that has not been done yet.",
    "BRANCH": "The question is ambiguous or asks why something happened, and the two readings "
    "have not been explored yet.",
    "STOP": "All required evidence has been found (coverage is near 1.0) and any needed "
    "calculation is done, so write the final answer now.",
}


INSTRUCTIONS = (
    "Which action should the research agent take next? Rules: while the evidence found is "
    "below 100%, RETRIEVE. Choose COMPUTE only when all evidence is found, a calculation is "
    "needed and not done yet. Choose BRANCH only for an ambiguous question whose readings are "
    "not explored yet. Otherwise STOP."
)


def jevos_status(host: str = JEVOS_HOST, timeout: float = 1.5) -> dict[str, Any]:
    try:
        r = requests.get(f"{host.rstrip('/')}/health", timeout=timeout)
        r.raise_for_status()
        data = r.json() if r.content else {}
        return {"up": True, "host": host, "health": data}
    except (requests.RequestException, ValueError):
        return {"up": False, "host": host}


class JevOSClient:
    def __init__(self, host: str = JEVOS_HOST, timeout: float = 30.0):
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        key = os.environ.get("JEV_API_KEY")
        if key:
            self.session.headers["Authorization"] = f"Bearer {key}"

    def systemone(self, state: str, questions: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """Return (answers, wall-clock ms of the HTTP call)."""
        t0 = time.perf_counter()
        r = self.session.post(
            f"{self.host}/v1/systemone",
            json={"model": "jev-latest", "state": state, "questions": questions},
            timeout=self.timeout,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        r.raise_for_status()
        return dict(r.json().get("answers", {})), ms

    def choice(
        self, state: str, instructions: str, criteria: dict[str, str]
    ) -> tuple[str, float, dict[str, float], float]:
        """(choice, confidence, probabilities, ms) for one choice question."""
        answers, ms = self.systemone(
            state, {"q": {"type": "choice", "instructions": instructions, "criteria": criteria}}
        )
        a = answers.get("q", {})
        probs = {str(k): float(v) for k, v in (a.get("probabilities") or {}).items()}
        pick = str(a.get("choice") or (max(probs, key=probs.__getitem__) if probs else ""))
        conf = float(a.get("confidence", probs.get(pick, 0.0)))
        return pick, conf, probs, ms


def state_text(question: str, history: list[str], feats: dict[str, float]) -> str:
    """The agent state as a few short plain-English facts (a text model reads these far better
    than a JSON block of numbers, and fewer tokens keep it fast)."""

    def yes(k: str) -> str:
        return "yes" if feats.get(k, 0) >= 0.5 else "no"

    cov = feats.get("coverage_signal", 0.0)
    return (
        f"Question: {question}\n"
        f"Steps so far: {', '.join(history) or 'none'}.\n"
        f"Evidence found: {cov:.0%} of what the answer needs.\n"
        f"Last retrieval added new evidence: {yes('last_retrieval_gain')}.\n"
        f"Needs a calculation: {yes('numeric_question')}; "
        f"calculation done: {yes('has_computed')}.\n"
        f"Question is ambiguous: {'yes' if feats.get('ambiguity_signal', 0) >= 0.5 else 'no'}; "
        f"both readings explored: {yes('has_branched')}."
    )


class JevOSGate:
    """A gate policy that asks Jev OS for the next action. Same interface as the other gates."""

    name = "jevos"

    def __init__(self, client: JevOSClient | None = None):
        self.client = client or JevOSClient()
        self.calls = 0
        self.measured_ms: list[float] = []

    def decide(self, ep: Any, feats: dict[str, float]) -> dict[str, Any]:
        text = state_text(ep.task.question, [s.action for s in ep.log], feats)
        action, conf, probs, ms = self.client.choice(text, INSTRUCTIONS, ACTION_CRITERIA)
        self.calls += 1
        self.measured_ms.append(ms)
        return {
            "action": action if action in ACTION_CRITERIA else "STOP",
            "source": "jevos",
            "confidence": conf,
            "probs": probs,
            "gate_ms": ms,
        }
