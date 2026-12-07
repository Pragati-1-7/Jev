"""
jev_cot.lab.env
===============
FinTrace environment: what each controller action does, what it costs, and
how good the final answer is.

Cost model: LLM calls are priced per token at Gemini 2.5 Flash list price
($0.30 / 1M input, $2.50 / 1M output). LLM latency = time-to-first-token +
prefill + decode. Retrieval and calculator latencies are fixed tool costs.
JEV latency is NOT simulated: it is the real, measured wall-clock time of the
classifier's predict call on this machine.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from jev_cot.lab.tasks import Task

ACTIONS: tuple[str, ...] = ("CONTINUE", "RETRIEVE", "COMPUTE", "BRANCH", "STOP", "ESCALATE")

PRICE_IN_PER_TOKEN = 0.30 / 1_000_000
PRICE_OUT_PER_TOKEN = 2.50 / 1_000_000
LLM_TTFT_MS = 250.0
LLM_PREFILL_MS_PER_TOKEN = 0.04
LLM_DECODE_MS_PER_TOKEN = 9.0
RETRIEVAL_MS = 140.0
CALCULATOR_MS = 12.0
GATE_PROMPT_TOKENS = 450  # instructions + JSON state the self-gate reads
GATE_OUTPUT_TOKENS = 40
SYNTH_PROMPT_TOKENS = 600
SYNTH_OUTPUT_TOKENS = 350
AMBIGUITY_THRESHOLD = 0.35

MAX_STEPS = 15
MAX_RETRIEVALS = 10
MAX_BRANCHES = 3
MAX_COMPUTE = 5

FEATURES: tuple[str, ...] = (
    "num_steps_taken",
    "num_retrievals",
    "num_computations",
    "num_branches",
    "evidence_count",
    "coverage_signal",
    "last_retrieval_gain",
    "distinct_documents_seen",
    "steps_since_progress",
    "context_ktokens",
    "has_computed",
    "has_branched",
    "question_complexity",
    "numeric_question",
    "ambiguity_signal",
)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "Progress counters": ("num_steps_taken", "num_retrievals", "num_computations", "num_branches"),
    "Evidence signals": (
        "evidence_count",
        "coverage_signal",
        "last_retrieval_gain",
        "distinct_documents_seen",
    ),
    "Tool state": ("has_computed", "has_branched", "steps_since_progress", "context_ktokens"),
    "Question priors": ("question_complexity", "numeric_question", "ambiguity_signal"),
}

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "num_steps_taken": "Controller steps executed so far",
    "num_retrievals": "RETRIEVE calls so far",
    "num_computations": "Calculator calls so far",
    "num_branches": "Parallel sub-investigations so far",
    "evidence_count": "Passages in the evidence buffer (relevant + noise)",
    "coverage_signal": "Cheap verifier's estimate of how much required evidence is in hand (noisy)",
    "last_retrieval_gain": "1 if the most recent retrieval added a new relevant passage",
    "distinct_documents_seen": "Distinct filings touched",
    "steps_since_progress": "Steps since the evidence buffer last gained a relevant passage",
    "context_ktokens": "Context window size, thousands of tokens",
    "has_computed": "A calculation has been performed",
    "has_branched": "A branch/merge has been performed",
    "question_complexity": "Entities/metrics the question names (parsed from text)",
    "numeric_question": "Question phrasing asks for a number/percentage",
    "ambiguity_signal": "Hedge/causal cue strength in the question text",
}


def llm_latency_ms(in_tokens: int, out_tokens: int) -> float:
    return LLM_TTFT_MS + LLM_PREFILL_MS_PER_TOKEN * in_tokens + LLM_DECODE_MS_PER_TOKEN * out_tokens


def llm_cost(in_tokens: int, out_tokens: int) -> float:
    return in_tokens * PRICE_IN_PER_TOKEN + out_tokens * PRICE_OUT_PER_TOKEN


@dataclass
class StepLog:
    index: int
    action: str
    source: str  # jev | llm | escalated | oracle | rule | limit | ollama
    confidence: float | None
    probs: dict[str, float] | None
    features: dict[str, float]
    gate_ms: float
    action_ms: float
    cost_usd: float
    in_tokens: int
    out_tokens: int
    gained_relevant: bool
    unnecessary: bool
    oracle_action: str
    narration: str
    explanation: list[dict[str, Any]] | None = None


@dataclass
class Episode:
    """One run of one task under one policy. Mutable; drive it with :meth:`step`."""

    task: Task
    seed: int
    found: int = 0
    noise: int = 0
    computed: bool = False
    branched: bool = False
    resolved: bool = False
    steps: int = 0
    retrievals: int = 0
    computations: int = 0
    branches: int = 0
    context_tokens: int = 900
    docs_seen: set[str] = field(default_factory=set)
    last_gain: float = 0.0
    steps_since_progress: int = 0
    evidence: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    in_tokens: int = 0
    out_tokens: int = 0
    llm_calls: int = 0
    gate_llm_calls: int = 0
    unnecessary_ops: int = 0
    escalations: int = 0
    log: list[StepLog] = field(default_factory=list)
    done: bool = False
    stop_reason: str = ""
    result: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # crc32, not hash(): str hashing is salted per process and would break reproducibility.
        h = zlib.crc32(f"{self.task.id}|{self.seed}".encode()) % (2**31)
        self.rng = np.random.default_rng(h)  # environment dynamics
        self.obs_rng = np.random.default_rng(h + 1)  # verifier noise
        self.final_rng = np.random.default_rng(h + 2)  # answer correctness draw

    # ── Hidden-state helpers ────────────────────────────────────────────────
    @property
    def needed(self) -> int:
        return self.task.hidden_n_required

    @property
    def coverage(self) -> float:
        return min(1.0, self.found / self.needed)

    @property
    def ambiguous(self) -> bool:
        return self.task.hidden_ambiguity >= AMBIGUITY_THRESHOLD

    def oracle_action(self) -> str:
        """Optimal next action given the hidden state (used for labels and scoring)."""
        t = self.task
        if self.found < self.needed and self.retrievals < MAX_RETRIEVALS:
            if self.ambiguous and not self.resolved and self.branches < MAX_BRANCHES:
                return "BRANCH"
            return "RETRIEVE"
        if t.hidden_needs_compute and not self.computed and self.found > 0:
            return "COMPUTE"
        if self.ambiguous and not self.resolved and self.branches < MAX_BRANCHES:
            return "BRANCH"
        return "STOP"

    # ── Observation ─────────────────────────────────────────────────────────
    def observe(self) -> dict[str, float]:
        """The structured state a gate sees. No hidden ground truth leaks in."""
        t = self.task
        cov_sig = float(np.clip(self.coverage + self.obs_rng.normal(0, 0.09), 0.0, 1.0))
        return {
            "num_steps_taken": float(self.steps),
            "num_retrievals": float(self.retrievals),
            "num_computations": float(self.computations),
            "num_branches": float(self.branches),
            "evidence_count": float(len(self.evidence)),
            "coverage_signal": round(cov_sig, 4),
            "last_retrieval_gain": float(self.last_gain),
            "distinct_documents_seen": float(len(self.docs_seen)),
            "steps_since_progress": float(self.steps_since_progress),
            "context_ktokens": round(self.context_tokens / 1000.0, 3),
            "has_computed": float(self.computed),
            "has_branched": float(self.branched),
            "question_complexity": float(t.obs_complexity),
            "numeric_question": float(t.obs_numeric),
            "ambiguity_signal": float(t.obs_ambiguity),
        }

    # ── Accounting ──────────────────────────────────────────────────────────
    def charge_llm(self, in_tokens: int, out_tokens: int) -> tuple[float, float]:
        ms = llm_latency_ms(in_tokens, out_tokens)
        usd = llm_cost(in_tokens, out_tokens)
        self.latency_ms += ms
        self.cost_usd += usd
        self.in_tokens += in_tokens
        self.out_tokens += out_tokens
        self.llm_calls += 1
        return ms, usd

    def gate_llm_charge(self) -> tuple[float, float, int, int]:
        """Cost of one LLM self-gate decision at the current context size."""
        in_t = self.context_tokens + GATE_PROMPT_TOKENS
        ms, usd = self.charge_llm(in_t, GATE_OUTPUT_TOKENS)
        self.gate_llm_calls += 1
        return ms, usd, in_t, GATE_OUTPUT_TOKENS

    def is_unnecessary(self, action: str) -> bool:
        t = self.task
        if action == "CONTINUE":
            return True
        if action == "RETRIEVE":
            return self.found >= self.needed
        if action == "COMPUTE":
            return (not t.hidden_needs_compute) or self.computed
        if action == "BRANCH":
            return (not self.ambiguous) or self.resolved
        return False

    def forced_stop_reason(self) -> str | None:
        if self.steps >= MAX_STEPS:
            return "max_steps"
        return None

    # ── Dynamics ────────────────────────────────────────────────────────────
    def step(
        self,
        action: str,
        *,
        source: str,
        confidence: float | None = None,
        probs: dict[str, float] | None = None,
        features: dict[str, float] | None = None,
        gate_ms: float = 0.0,
        gate_cost: float = 0.0,
        gate_in: int = 0,
        gate_out: int = 0,
        explanation: list[dict[str, Any]] | None = None,
    ) -> StepLog:
        """Apply *action*. The gate's own cost must already be charged by the caller."""
        if self.done:
            raise RuntimeError("episode already finished")
        t = self.task
        feats = features if features is not None else self.observe()
        oracle = self.oracle_action()

        # Tool limits turn an over-budget request into a STOP.
        if (
            (action == "RETRIEVE" and self.retrievals >= MAX_RETRIEVALS)
            or (action == "BRANCH" and self.branches >= MAX_BRANCHES)
            or (action == "COMPUTE" and self.computations >= MAX_COMPUTE)
        ):
            action, source = "STOP", "limit"
        if action == "ESCALATE":
            action = "STOP"

        unnecessary = self.is_unnecessary(action)
        before_found = self.found
        action_ms = 0.0
        cost = 0.0
        in_t = out_t = 0
        narration = ""

        if action == "RETRIEVE":
            self.retrievals += 1
            action_ms = RETRIEVAL_MS
            self.latency_ms += action_ms
            self.context_tokens += 550
            p_hit = (
                t.hidden_precision * (1 - 0.25 * self.found / self.needed)
                if self.found < self.needed
                else 0.0
            )
            doc = str(self.rng.choice(t.documents))
            self.docs_seen.add(doc)
            if self.rng.random() < p_hit:
                passage = t.required_evidence[self.found]
                self.found += 1
                narration = f"Retrieved a relevant passage from {doc}."
            else:
                passage = t.distractors[self.noise % len(t.distractors)]
                self.noise += 1
                narration = f"Retrieved from {doc}, but the passage was off-target."
            self.evidence.append(passage)
        elif action == "COMPUTE":
            self.computations += 1
            action_ms = CALCULATOR_MS
            self.latency_ms += action_ms
            if t.hidden_needs_compute and self.found > 0:
                self.computed = True
                narration = "Calculator: computed year-over-year change from retrieved figures."
            else:
                narration = "Calculator ran, but no calculation was needed or possible."
        elif action == "BRANCH":
            self.branches += 1
            self.branched = True
            in_t = self.context_tokens + 300
            out_t = 250
            ms, cost = self.charge_llm(in_t, out_t)
            action_ms = ms + RETRIEVAL_MS
            self.latency_ms += RETRIEVAL_MS
            self.context_tokens += 700
            if self.ambiguous:
                self.resolved = True
            if self.found < self.needed and self.rng.random() < t.hidden_precision * 0.8:
                self.evidence.append(t.required_evidence[self.found])
                self.found += 1
            narration = "Branched into two sub-investigations and merged them" + (
                ": the ambiguity was resolved." if self.ambiguous else ": nothing new."
            )
        elif action == "CONTINUE":
            in_t = self.context_tokens + 200
            out_t = 180
            ms, cost = self.charge_llm(in_t, out_t)
            action_ms = ms
            self.context_tokens += 180
            if self.ambiguous and not self.resolved and self.rng.random() < 0.2:
                self.resolved = True
                narration = "Reasoned further and talked itself through the ambiguity."
            else:
                narration = "Reasoned further over the existing evidence (no new information)."
        else:  # STOP
            narration = "Decided the evidence is sufficient and stopped."

        gained = self.found > before_found
        if action in ("RETRIEVE", "BRANCH"):
            self.last_gain = 1.0 if gained else 0.0
        self.steps_since_progress = 0 if gained else self.steps_since_progress + 1
        if unnecessary:
            self.unnecessary_ops += 1
        self.steps += 1

        entry = StepLog(
            index=len(self.log),
            action=action,
            source=source,
            confidence=confidence,
            probs=probs,
            features=feats,
            gate_ms=round(gate_ms, 3),
            action_ms=round(action_ms, 3),
            cost_usd=gate_cost + cost,
            in_tokens=gate_in + in_t,
            out_tokens=gate_out + out_t,
            gained_relevant=gained,
            unnecessary=unnecessary,
            oracle_action=oracle,
            narration=narration,
            explanation=explanation,
        )
        self.log.append(entry)
        if action == "STOP":
            self.finish("policy_stop" if source != "limit" else "tool_limit")
        elif self.forced_stop_reason():
            self.finish(self.forced_stop_reason() or "")
        return entry

    def finish(self, reason: str) -> dict[str, Any]:
        """Synthesize the answer (one LLM call) and score it against hidden ground truth."""
        if self.done:
            return self.result
        self.done = True
        self.stop_reason = reason
        t = self.task
        self.charge_llm(self.context_tokens + SYNTH_PROMPT_TOKENS, SYNTH_OUTPUT_TOKENS)

        coverage = self.coverage
        compute_factor = 1.0 if (not t.hidden_needs_compute or self.computed) else 0.45
        amb_factor = 1.0 if (not self.ambiguous or self.resolved) else 1 - 0.5 * t.hidden_ambiguity
        noise_penalty = max(0.6, 1 - 0.03 * max(0, self.noise - 2))
        quality = float(np.clip(coverage**1.3 * compute_factor * amb_factor * noise_penalty, 0, 1))
        correct = bool(self.final_rng.random() < quality)
        total_ev = self.found + self.noise
        self.result = {
            "task_id": t.id,
            "qtype": t.qtype,
            "sector": t.sector,
            "steps": self.steps,
            "llm_calls": self.llm_calls,
            "gate_llm_calls": self.gate_llm_calls,
            "in_tokens": self.in_tokens,
            "out_tokens": self.out_tokens,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "unnecessary_ops": self.unnecessary_ops,
            "escalations": self.escalations,
            "grounding_recall": coverage,
            "grounding_precision": (self.found / total_ev) if total_ev else 0.0,
            "unsupported_claims": max(0, self.needed - self.found),
            "quality": quality,
            "correct": correct,
            "computed_when_needed": (not t.hidden_needs_compute) or self.computed,
            "stop_reason": reason,
        }
        return self.result

    def final_answer_text(self) -> str:
        t = self.task
        r = self.result
        lines = [
            f"{t.company_name} ({t.period}) — synthesized from {len(self.evidence)} passage(s)."
        ]
        for ev in self.evidence[:4]:
            if ev in t.required_evidence:
                lines.append(f"• {ev}")
        if t.hidden_needs_compute:
            lines.append(
                "• Year-over-year change computed with the calculator tool."
                if self.computed
                else "• (No calculation performed: figure is approximate.)"
            )
        if r.get("unsupported_claims"):
            lines.append(
                f"⚠ {r['unsupported_claims']} claim(s) lack supporting evidence (risk of hallucination)."  # noqa: E501
            )
        return "\n".join(lines)
