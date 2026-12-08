"""
jev_cot.lab.policies
====================
The gates under comparison. Every policy is driven by the same controller
(:func:`run_episode`) over the same environment: the gate is the only variable.

* ``VanillaPolicy``   (Condition A) - single-pass RAG: retrieve once, answer
* ``SelfGateSim``     (Condition B) - an LLM deciding its own next step (behaviour model)
* ``OllamaSelfGate``  (Condition B, live) - a real local LLM deciding via Ollama
* ``JEVPolicy``       (Condition C) - JEV, optionally escalating low-confidence calls to the LLM
* ``OraclePolicy``    (upper bound) - knows the hidden state; also the labeller
"""

from __future__ import annotations

import json
import re
import time
import zlib
from typing import Any, Protocol

import numpy as np

from jev_cot.lab.env import ACTIONS, Episode
from jev_cot.lab.jev import LabJEV
from jev_cot.lab.tasks import Task


class Policy(Protocol):
    name: str

    def decide(self, ep: Episode, feats: dict[str, float]) -> dict[str, Any]: ...


class VanillaPolicy:
    """Condition A: one retrieval, then answer. No adaptive control at all."""

    name = "vanilla"

    def decide(self, ep: Episode, feats: dict[str, float]) -> dict[str, Any]:
        return {"action": "RETRIEVE" if ep.retrievals == 0 else "STOP", "source": "rule"}


class OraclePolicy:
    """Perfect-information policy: the upper bound and the hindsight labeller."""

    name = "oracle"

    def decide(self, ep: Episode, feats: dict[str, float]) -> dict[str, Any]:
        return {"action": ep.oracle_action(), "source": "oracle", "confidence": 1.0}


class SelfGateSim:
    """
    Behaviour model of an LLM self-gate. Each decision is one priced LLM call
    at the current context size. Encodes well-documented LLM control habits:
    a deliberation habit (extra "let me think" steps), noisy self-assessment
    of evidence sufficiency, a "double-check" over-retrieval bias,
    occasionally forgetting to run a needed calculation, and occasional
    overconfident early stops.
    """

    name = "selfgate"

    def __init__(
        self,
        continue_rate: float = 0.10,
        perception_noise: float = 0.15,
        double_check: float = 0.30,
        forget_compute: float = 0.10,
        early_stop: float = 0.03,
        epsilon: float = 0.0,
    ) -> None:
        self.continue_rate = continue_rate
        self.perception_noise = perception_noise
        self.double_check = double_check
        self.forget_compute = forget_compute
        self.early_stop = early_stop
        self.epsilon = epsilon

    def _rng(self, ep: Episode) -> np.random.Generator:
        if not hasattr(ep, "_llm_rng"):
            h = zlib.crc32(f"llm|{ep.task.id}|{ep.seed}".encode()) % (2**31)
            ep._llm_rng = np.random.default_rng(h)  # type: ignore[attr-defined]
        return ep._llm_rng  # type: ignore[attr-defined,no-any-return]

    def choose(self, ep: Episode, feats: dict[str, float]) -> str:
        rng = self._rng(ep)
        if self.epsilon and rng.random() < self.epsilon:
            return str(rng.choice(["CONTINUE", "RETRIEVE", "COMPUTE", "BRANCH", "STOP"]))
        amb = feats["ambiguity_signal"]
        if rng.random() < self.continue_rate + (0.08 if amb > 0.5 else 0.0):
            return "CONTINUE"
        if feats["num_steps_taken"] >= 2 and rng.random() < self.early_stop:
            return "STOP"
        perceived = ep.coverage + rng.normal(0, self.perception_noise)
        if perceived < 0.9:
            if amb > 0.3 and feats["has_branched"] < 1 and rng.random() < 0.35:
                return "BRANCH"
            return "RETRIEVE"
        if feats["numeric_question"] > 0.5 and feats["has_computed"] < 1:
            return "STOP" if rng.random() < self.forget_compute else "COMPUTE"
        if rng.random() < self.double_check:
            return "RETRIEVE"
        return "STOP"

    def decide(self, ep: Episode, feats: dict[str, float]) -> dict[str, Any]:
        action = self.choose(ep, feats)
        ms, usd, in_t, out_t = ep.gate_llm_charge()
        return {
            "action": action,
            "source": "llm",
            "gate_ms": ms,
            "gate_cost": usd,
            "gate_in": in_t,
            "gate_out": out_t,
        }


class OllamaSelfGate:
    """
    Condition B with a *real* LLM: a local Ollama model reads the structured
    state and names the next action. Latency and token counts are measured;
    cost is priced at the same API rate as the simulator so numbers compare.
    """

    name = "ollama"

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        timeout: float = 60.0,
        charge: str = "measured",
    ):
        """
        ``charge="measured"`` books the wall-clock time of the local call (Live Race).
        ``charge="api"`` books the same priced API call as :class:`SelfGateSim`, so a
        benchmark run differs from the simulator only in the decisions taken; the
        measured local time is still recorded in ``measured_ms``.
        """
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.charge = charge
        self.parse_failures = 0
        self.calls = 0
        self.measured_ms: list[float] = []

    def prompt(self, ep: Episode, feats: dict[str, float]) -> str:
        state = {k: feats[k] for k in feats if k != "context_ktokens"}
        history = ", ".join(s.action for s in ep.log) or "none yet"
        return (
            "You control an equity-research agent that answers a question from company filings.\n"
            "Choose the single best next action:\n"
            "- RETRIEVE: fetch another passage (use when required evidence is still missing)\n"
            "- COMPUTE: run a calculator on figures already retrieved (for growth/percentage questions)\n"  # noqa: E501
            "- BRANCH: investigate two interpretations in parallel (for ambiguous or causal questions)\n"  # noqa: E501
            "- CONTINUE: think more without gathering any new information\n"
            "- STOP: write the final answer now (when the evidence is sufficient)\n"
            f"Question: {ep.task.question}\n"
            f"Actions taken so far: {history}\n"
            f"Current state: {json.dumps(state)}\n"
            "coverage_signal estimates the fraction of required evidence already found (1.0 = all).\n"  # noqa: E501
            "Answer with one word: RETRIEVE, COMPUTE, BRANCH, CONTINUE or STOP."
        )

    def decide(self, ep: Episode, feats: dict[str, float]) -> dict[str, Any]:
        import requests

        prompt = self.prompt(ep, feats)
        t0 = time.perf_counter()
        resp = requests.post(
            f"{self.host}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0, "num_predict": 6},
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        ms = (time.perf_counter() - t0) * 1000.0
        self.calls += 1
        self.measured_ms.append(ms)
        text = str(data.get("response", "")).upper()
        match = re.search(r"\b(RETRIEVE|COMPUTE|BRANCH|CONTINUE|STOP)\b", text)
        if match:
            action = match.group(1)
        else:
            self.parse_failures += 1
            action = "CONTINUE"
        if self.charge == "api":
            api_ms, api_usd, api_in, api_out = ep.gate_llm_charge()
            return {
                "action": action,
                "source": "ollama",
                "gate_ms": api_ms,
                "gate_cost": api_usd,
                "gate_in": api_in,
                "gate_out": api_out,
                "raw": text.strip()[:40],
            }
        in_t = int(data.get("prompt_eval_count") or len(prompt) // 4)
        out_t = int(data.get("eval_count") or 4)
        from jev_cot.lab.env import PRICE_IN_PER_TOKEN, PRICE_OUT_PER_TOKEN

        usd = in_t * PRICE_IN_PER_TOKEN + out_t * PRICE_OUT_PER_TOKEN
        ep.latency_ms += ms
        ep.cost_usd += usd
        ep.in_tokens += in_t
        ep.out_tokens += out_t
        ep.llm_calls += 1
        ep.gate_llm_calls += 1
        return {
            "action": action,
            "source": "ollama",
            "gate_ms": ms,
            "gate_cost": usd,
            "gate_in": in_t,
            "gate_out": out_t,
            "raw": text.strip()[:40],
        }


class JEVPolicy:
    """Condition C. With ``tau > 0``, decisions below confidence tau escalate to the LLM gate."""

    name = "jevgate"

    def __init__(
        self,
        model: LabJEV,
        tau: float = 0.0,
        fallback: Any = None,
        explain: bool = False,
    ) -> None:
        self.model = model
        self.tau = tau
        self.fallback = fallback or SelfGateSim()
        self.explain = explain

    def decide(self, ep: Episode, feats: dict[str, float]) -> dict[str, Any]:
        action, conf, probs, ms = self.model.decide(feats)
        ep.latency_ms += ms
        out: dict[str, Any] = {
            "action": action,
            "source": "jev",
            "confidence": conf,
            "probs": probs,
            "gate_ms": ms,
        }
        if self.explain:
            out["explanation"] = self.model.explain(feats, action)
        if self.tau > 0 and conf < self.tau:
            fb = self.fallback.decide(ep, feats)
            ep.escalations += 1
            out.update(
                {
                    "action": fb["action"],
                    "source": "escalated",
                    "gate_ms": ms + fb.get("gate_ms", 0.0),
                    "gate_cost": fb.get("gate_cost", 0.0),
                    "gate_in": fb.get("gate_in", 0),
                    "gate_out": fb.get("gate_out", 0),
                    "jev_action": action,
                }
            )
        return out


def run_episode(task: Task, seed: int, policy: Any, *, trace: bool = False) -> Episode:
    """The shared controller loop: observe -> gate -> act, until STOP or a limit."""
    ep = Episode(task=task, seed=seed)
    while not ep.done:
        feats = ep.observe()
        d = policy.decide(ep, feats)
        action = d["action"] if d["action"] in ACTIONS else "STOP"
        entry = ep.step(
            action,
            source=d.get("source", policy.name),
            confidence=d.get("confidence"),
            probs=d.get("probs") if trace else None,
            features=feats,
            gate_ms=d.get("gate_ms", 0.0),
            gate_cost=d.get("gate_cost", 0.0),
            gate_in=d.get("gate_in", 0),
            gate_out=d.get("gate_out", 0),
            explanation=d.get("explanation"),
        )
        if trace and "jev_action" in d:
            entry.narration = f"[JEV unsure → asked LLM] {entry.narration}"
    return ep
