"""
jev_cot.lab.ask
===============
"Ask JEV": answer a real question from one of five domain knowledge bases and
compare two controllers on the same question.

* **LLM gate**: the local LLM (Ollama) reads the question, the evidence so far
  and its own previous actions, and names the next action at every step.
* **JEV gate**: the trained JEV model picks each action from 15 features
  measured on the live state (evidence found, keyword coverage, question cues),
  in well under a millisecond, with no LLM call.

Both run the same loop over the same tools, then the same LLM writes the final
answer from the evidence each controller gathered:

* ``RETRIEVE``: BM25 search of the domain's passages, next best unseen passage.
* ``BRANCH``: split the question into two sub-questions and search each.
* ``COMPUTE``: the LLM writes one arithmetic expression; Python evaluates it.
* ``CONTINUE``: think without new information (counted as unproductive).
* ``STOP``: write the answer.

The same guards apply to both: at most 8 decisions, and a forced stop after 3
steps in a row that add nothing.
"""

from __future__ import annotations

import ast
import math
import operator
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import requests

from jev_cot.lab.domains import DOMAINS
from jev_cot.lab.env import PRICE_IN_PER_TOKEN, PRICE_OUT_PER_TOKEN
from jev_cot.lab.jev import LabJEV

MAX_DECISIONS = 8
MAX_NO_PROGRESS = 3
ACTIONS = ("RETRIEVE", "COMPUTE", "BRANCH", "CONTINUE", "STOP")

STOP_WORDS = set(
    """a an the is are was were be been being of in on at to for from by with and or not no
    what which who whom whose when where why how does do did can could should would will shall
    may might must this that these those it its i me my we our you your they them their he she
    his her as about into than then so if but also there here per much many more most less
    under over between up down out off very just only same other such each any all some""".split()
)
_CALC = re.compile(
    r"\b(calculate|compute|how much|how many|how long|percentage|percent|bmi|total|average|"
    r"convert|double|doubles|interest|emi|per year|per hectare|rule of)\b|%"
)
_COMPARE = re.compile(
    r"\b(compare|compared|comparison|versus|vs|difference|differ|differs|better|between|which)\b"
)
_CAUSAL = re.compile(r"\b(why|cause|causes|because|impact|effect|affect|affects|lead to|reason)\b")
_MULTI = re.compile(r"\b(list|factors|stages|steps|overall|summari[sz]e|what are|targets|goals)\b")


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    for suf in ("ing", "ed", "ly"):
        if len(w) > len(suf) + 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def toks(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [_stem(w) for w in words if w not in STOP_WORDS]


# ── Knowledge base and BM25 ─────────────────────────────────────────────────
@dataclass
class Passage:
    pid: str
    domain: str
    doc: str
    text: str
    toks: list[str]

    def public(self) -> dict[str, str]:
        return {"id": self.pid, "domain": self.domain, "doc": self.doc, "text": self.text}


class BM25:
    def __init__(self, passages: list[Passage], k1: float = 1.4, b: float = 0.75) -> None:
        self.passages = passages
        self.k1, self.b = k1, b
        self.avgdl = sum(len(p.toks) for p in passages) / max(len(passages), 1)
        df: Counter[str] = Counter()
        for p in passages:
            df.update(set(p.toks))
        n = len(passages)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(p.toks) for p in passages]

    def score(self, q: list[str], i: int) -> float:
        p, tf = self.passages[i], self.tf[i]
        s = 0.0
        for t in set(q):
            f = tf.get(t, 0)
            if f:
                norm = 1 - self.b + self.b * len(p.toks) / self.avgdl
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (f + self.k1 * norm)
        return s

    def search(
        self, q: list[str], domain: str | None = None, exclude: set[str] | None = None
    ) -> list[tuple[float, Passage]]:
        exclude = exclude or set()
        out = [
            (self.score(q, i), p)
            for i, p in enumerate(self.passages)
            if (domain is None or p.domain == domain) and p.pid not in exclude
        ]
        out = [x for x in out if x[0] > 0]
        out.sort(key=lambda x: -x[0])
        return out


def _build() -> BM25:
    ps = []
    for dom, d in DOMAINS.items():
        for di, (doc, texts) in enumerate(d["docs"].items()):
            for j, t in enumerate(texts):
                ps.append(Passage(f"{dom}-{di}-{j}", dom, doc, t, toks(f"{doc} {t}")))
    return BM25(ps)


INDEX = _build()


def detect_domain(question: str) -> tuple[str | None, dict[str, float]]:
    """Pick the domain whose top-3 passages match the question best."""
    q = toks(question)
    scores = {}
    for dom in DOMAINS:
        hits = INDEX.search(q, dom)[:3]
        scores[dom] = round(sum(s for s, _ in hits), 3)
    best = max(scores, key=lambda k: scores[k])
    return (best if scores[best] > 0 else None), scores


def signals(question: str) -> dict[str, Any]:
    """Observable question priors, the same three JEV was trained on."""
    ql = question.lower()
    numeric = bool(_CALC.search(ql)) and (bool(re.search(r"\d", ql)) or "rule of" in ql)
    compare = bool(_COMPARE.search(ql))
    causal = bool(_CAUSAL.search(ql))
    multi = bool(_MULTI.search(ql))
    complexity = 1.0
    if multi:
        complexity = 2.0
    if numeric:
        complexity = max(complexity, 2.0)
    if causal:
        complexity = max(complexity, 2.4)
    if compare:
        complexity = max(complexity, 2.6)
    if compare and multi:
        complexity = 3.2
    complexity = min(5.0, complexity + 0.3 * max(0, ql.count(" and ") - 1))
    if causal:
        amb = 0.55
    elif compare:
        amb = 0.45
    elif re.search(r"\b(should|best)\b", ql):
        amb = 0.4
    else:
        amb = 0.15
    kind = "Calculation" if numeric else "Comparison" if compare else "Why" if causal else "Factual"
    return {
        "numeric": float(numeric),
        "complexity": round(complexity, 2),
        "ambiguity": amb,
        "needed": int(min(4, max(1, round(complexity)))),
        "kind": kind,
    }


# ── Calculator ──────────────────────────────────────────────────────────────
_OPS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _emi(principal: float, annual_rate_pct: float, years: float) -> float:
    """Monthly instalment of a loan: P r (1+r)^n / ((1+r)^n - 1), r monthly, n months."""
    r = annual_rate_pct / 1200
    n = max(1, round(years * 12))
    if r == 0:
        return principal / n
    return principal * r * (1 + r) ** n / ((1 + r) ** n - 1)


def _compound(principal: float, annual_rate_pct: float, years: float, per_year: float = 1) -> float:
    """Amount after compound interest: P (1 + r/k)^(k t)."""
    return float(principal * (1 + annual_rate_pct / 100 / per_year) ** (per_year * years))


def _simple_interest(principal: float, annual_rate_pct: float, years: float) -> float:
    """Simple interest earned: P r t."""
    return principal * annual_rate_pct / 100 * years


def _bmi(weight_kg: float, height_m: float) -> float:
    if height_m > 3:  # given in centimetres
        height_m /= 100
    return weight_kg / height_m**2


# Named formulas the calculator may call. The model (or the rule-based parser) only has to
# supply the numbers; the formula itself is fixed and tested, which removes the most common
# small-model error (for example using an annual rate as a monthly rate in an EMI).
FUNCS: dict[str, Callable[..., float]] = {
    "emi": _emi,
    "compound": _compound,
    "simple_interest": _simple_interest,
    "bmi": _bmi,
    "sqrt": math.sqrt,
}


def safe_eval(expr: str) -> float:
    """Evaluate arithmetic only: numbers, + - * / ** , parentheses and the FUNCS formulas."""

    def ev(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 600:
                raise ValueError("exponent too large")
            return float(_OPS[type(n.op)](a, b))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return float(_OPS[type(n.op)](ev(n.operand)))
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in FUNCS
            and not n.keywords
            and 1 <= len(n.args) <= 4
        ):
            return float(FUNCS[n.func.id](*(ev(a) for a in n.args)))
        raise ValueError("not plain arithmetic")

    return ev(ast.parse(expr, mode="eval"))


_INDIAN_GROUPING = re.compile(r"\b\d{1,3}(?:,\d{2})*,\d{3}(?:,\d{3})*\b")
_SCALE = {
    "lakh": 1e5,
    "lakhs": 1e5,
    "lac": 1e5,
    "lacs": 1e5,
    "crore": 1e7,
    "crores": 1e7,
    "cr": 1e7,
    "thousand": 1e3,
    "k": 1e3,
    "million": 1e6,
}


def _plain(x: float) -> str:
    return str(int(x)) if x == int(x) else f"{x:g}"


def normalise_amounts(text: str) -> str:
    """'Rs 1,00,000' -> 'Rs 100000' and '5 lakh' -> '500000' so numbers are unambiguous."""
    t = _INDIAN_GROUPING.sub(lambda m: m.group(0).replace(",", ""), text)
    return re.sub(
        r"(\d+(?:\.\d+)?)\s*(lakhs?|lacs?|crores?|cr|thousand|million|k)\b",
        lambda m: _plain(float(m.group(1)) * _SCALE[m.group(2).lower()]),
        t,
        flags=re.IGNORECASE,
    )


def finance_formula(question: str) -> str | None:
    """Rule-based expression for standard loan / interest questions, or None.

    Handles EMI, compound interest and simple interest when the principal, the annual rate
    and the duration are all stated. Deterministic, so no LLM call is needed.
    """
    q = normalise_amounts(question).lower()
    rate = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent)", q)
    dur = re.search(r"(\d+(?:\.\d+)?)\s*(years?|yrs?|months?)\b", q)
    if not rate or not dur:
        return None
    years = float(dur.group(1)) / (12 if dur.group(2).startswith("month") else 1)
    used = {rate.span(), dur.span()}
    amounts = [
        float(m.group(1))
        for m in re.finditer(r"(\d+(?:\.\d+)?)", q)
        if not any(a <= m.start() < b for a, b in used)
    ]
    if not amounts or max(amounts) < 100:
        return None
    p, r, y = _plain(max(amounts)), _plain(float(rate.group(1))), _plain(round(years, 4))
    if re.search(r"\b(emi|instal+ments?|monthly payment)\b", q):
        return f"emi({p}, {r}, {y})"
    if "simple interest" in q:
        return f"simple_interest({p}, {r}, {y})"
    if "compound" in q or re.search(r"\b(invest|deposit|grow|fd|fixed deposit)\b", q):
        k = 12 if "monthly" in q else 4 if "quarterly" in q else 2 if "half-year" in q else 1
        return f"compound({p}, {r}, {y}{'' if k == 1 else f', {k}'})"
    return None


def extract_expression(text: str) -> str | None:
    t = text.replace("×", "*").replace("^", "**").replace("`", "").replace("python", "")
    for line in t.splitlines():
        line = line.split("=")[0].strip().rstrip(".")
        line = _INDIAN_GROUPING.sub(lambda m: m.group(0).replace(",", ""), line)
        names = set(re.findall(r"[a-z_]+", line))
        if (
            names <= {*FUNCS, "e"}
            and re.fullmatch(r"[0-9a-z_.+\-*/(), ]+", line)
            and re.search(r"\d", line)
        ):
            return line
    return None


# ── One controlled run ──────────────────────────────────────────────────────
@dataclass
class Run:
    question: str
    domain: str | None
    model: str
    host: str
    gate: str
    sig: dict[str, Any]
    q_toks: list[str]
    top_score: float
    available: int = 0
    evidence: list[Passage] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    retrievals: int = 0
    computations: int = 0
    branches: int = 0
    computed: bool = False
    since_progress: int = 0
    last_gain: float = 0.0
    llm_calls: int = 0
    gate_llm_calls: int = 0
    tok_in: int = 0
    tok_out: int = 0
    decision_ms: float = 0.0
    tool_ms: float = 0.0
    answer_ms: float = 0.0

    # ── state the gates see ──
    @property
    def given_figures(self) -> int:
        return int(self.sig["numeric"] > 0 and bool(re.search(r"\d", self.question)))

    @property
    def seen(self) -> set[str]:
        return {p.pid for p in self.evidence}

    def relevant(self, score: float) -> bool:
        return score > 0 and score >= 0.4 * self.top_score

    def coverage(self) -> float:
        """
        Cheap verifier: relevant passages found over relevant passages needed, where
        "needed" is capped by how many relevant passages the knowledge base holds,
        scaled a little by how many question keywords the evidence mentions.
        """
        kw = set(self.q_toks)
        ev: set[str] = set()
        for p in self.evidence:
            ev.update(p.toks)
        kw_cov = len(kw & ev) / len(kw) if kw else 1.0
        if self.available == 0:
            return round(0.3 * kw_cov, 4)
        rel = sum(1 for p in self.evidence if self.relevant(self.scores.get(p.pid, 0.0)))
        need = max(1, min(int(self.sig["needed"]), self.available))
        return float(round(min(1.0, rel / need) * (0.85 + 0.15 * kw_cov), 4))

    def features(self) -> dict[str, float]:
        # Same context accounting as the training environment (env.py): a 900-token
        # base, 550 tokens per retrieved passage, 700 per branch.
        ctx = 900 + 550 * self.retrievals + 700 * self.branches
        return {
            "num_steps_taken": float(len(self.steps)),
            "num_retrievals": float(self.retrievals),
            "num_computations": float(self.computations),
            "num_branches": float(self.branches),
            # Figures stated in a calculation question are one piece of evidence the
            # calculator uses, just like a retrieved passage.
            "evidence_count": float(len(self.evidence) + self.given_figures),
            "coverage_signal": self.coverage(),
            "last_retrieval_gain": self.last_gain,
            "distinct_documents_seen": float(len({p.doc for p in self.evidence})),
            "steps_since_progress": float(self.since_progress),
            "context_ktokens": round(ctx / 1000, 3),
            "has_computed": float(self.computed),
            "has_branched": float(self.branches > 0),
            "question_complexity": self.sig["complexity"],
            "numeric_question": self.sig["numeric"],
            "ambiguity_signal": self.sig["ambiguity"],
        }

    # ── LLM access ──
    def llm(self, prompt: str, num_predict: int) -> tuple[str, float]:
        t0 = time.perf_counter()
        r = requests.post(
            f"{self.host}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0, "num_predict": num_predict},
            },
            timeout=180,
        )
        r.raise_for_status()
        data = r.json()
        ms = (time.perf_counter() - t0) * 1000
        self.llm_calls += 1
        self.tok_in += int(data.get("prompt_eval_count") or len(prompt) // 4)
        self.tok_out += int(data.get("eval_count") or 0)
        return str(data.get("response", "")).strip(), ms

    def evidence_block(self, chars: int = 400) -> str:
        lines = [f"[{i + 1}] {p.text[:chars]}" for i, p in enumerate(self.evidence)]
        lines += [f"Calculator: {n}" for n in self.notes]
        return "\n".join(lines) or "(nothing yet)"

    # ── tools ──
    def _add(self, hits: list[tuple[float, Passage]]) -> tuple[bool, list[dict[str, Any]]]:
        before = self.coverage()
        added: list[dict[str, Any]] = []
        progress = False
        for s, p in hits:
            self.evidence.append(p)
            self.scores[p.pid] = s
            added.append(p.public() | {"score": round(s, 2), "relevant": self.relevant(s)})
            progress = progress or self.relevant(s)
        progress = progress or self.coverage() > before + 1e-9
        return progress, added

    def retrieve(self) -> tuple[bool, str, list[dict[str, str]]]:
        self.retrievals += 1
        hits = INDEX.search(self.q_toks, self.domain, self.seen)[:1]
        if not hits:
            self.last_gain = 0.0
            return False, "Search found no new passage", []
        progress, added = self._add(hits)
        self.last_gain = 1.0 if progress else 0.0
        note = "Found a relevant passage" if progress else "Found a passage, but it was off-target"
        return progress, note, added

    def branch(self) -> tuple[bool, str, list[dict[str, str]]]:
        self.branches += 1
        splitter = r"\b(?:and|vs|versus|compared with|or|than)\b|,"
        parts = re.split(splitter, self.question, flags=re.I)
        parts = [p for p in parts if len(toks(p)) >= 1]
        if len(parts) < 2:
            mid = max(1, len(self.q_toks) // 2)
            subqs = [self.q_toks[:mid], self.q_toks[mid:]]
        else:
            subqs = [toks(parts[0]), toks(" ".join(parts[1:]))]
        hits: list[tuple[float, Passage]] = []
        for sq in subqs:
            found = INDEX.search(sq, self.domain, self.seen | {p.pid for _, p in hits})[:1]
            for _, p in found:  # rescore against the whole question for relevance
                hits.append((INDEX.score(self.q_toks, INDEX.passages.index(p)), p))
        if not hits:
            self.last_gain = 0.0
            return False, "Both sub-questions found nothing new", []
        progress, added = self._add(hits)
        self.last_gain = 1.0 if progress else 0.0
        note = f"Split into {len(subqs)} sub-questions, added {len(added)} passages"
        return progress, note, added

    def compute(self) -> tuple[bool, str]:
        self.computations += 1
        expr = finance_formula(self.question)
        if expr is None:
            prompt = (
                "Write ONE arithmetic expression whose value is exactly the number the question "
                "asks for, using numbers from the question and the facts. Use + - * / ** and "
                "parentheses; write percentages as decimals. For loans and interest use these "
                "functions (rate in percent per year, time in years): emi(principal, rate, years), "
                "compound(principal, rate, years), simple_interest(principal, rate, years). "
                "Reply with the expression only.\n"
                "Example: 'How much flour gives 30 g of protein if flour is 12% protein?' "
                "-> 30 / 0.12\n"
                "Example: 'A pump uses 40 litres a day and each litre costs Rs 2. What is the cost "
                "over 30 days?' -> 40 * 2 * 30\n"
                "Example: 'EMI on 300000 at 9% for 3 years?' -> emi(300000, 9, 3)\n\n"
                f"Facts:\n{self.evidence_block(300)}\n\n"
                f"Question: {normalise_amounts(self.question)}\nExpression:"
            )
            text, ms = self.llm(prompt, 40)
            self.tool_ms += ms
            expr = extract_expression(text)
            if not expr:
                return False, f"Calculator: could not read an expression from '{text[:40]}'"
        try:
            val = safe_eval(expr)
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, TypeError) as exc:
            return False, f"Calculator error on {expr}: {exc}"
        if abs(val - round(val)) < 1e-9:
            shown = f"{round(val):,}"
        elif abs(val) >= 100:
            shown = f"{val:,.2f}"
        else:
            shown = f"{val:.4g}"
        note = f"{expr} = {shown}"
        self.notes.append(note)
        self.computed = True
        return True, f"Calculator: {note}"

    # ── controllers ──
    def llm_decide(self) -> tuple[str, float, str]:
        prompt = (
            "You control a research assistant answering a question from a small knowledge base.\n"
            "Choose the single best next action:\n"
            "- RETRIEVE: search the knowledge base for another passage\n"
            "- COMPUTE: use the calculator (only when the answer needs arithmetic)\n"
            "- BRANCH: search two sub-questions separately (comparisons, two-part questions)\n"
            "- CONTINUE: think more without new information\n"
            "- STOP: the evidence is enough; write the answer\n\n"
            f"Question: {self.question}\n"
            f"Evidence so far:\n{self.evidence_block(220)}\n"
            f"Actions taken so far: {', '.join(s['action'] for s in self.steps) or 'none yet'}\n"
            "Answer with one word: RETRIEVE, COMPUTE, BRANCH, CONTINUE or STOP."
        )
        text, ms = self.llm(prompt, 6)
        self.gate_llm_calls += 1
        m = re.search(r"\b(RETRIEVE|COMPUTE|BRANCH|CONTINUE|STOP)\b", text.upper())
        return (m.group(1) if m else "CONTINUE"), ms, text[:30]

    def step(self, action: str, meta: dict[str, Any]) -> None:
        progress, note = False, ""
        added: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        if action == "RETRIEVE":
            progress, note, added = self.retrieve()
        elif action == "BRANCH":
            progress, note, added = self.branch()
        elif action == "COMPUTE":
            if self.computed or not self.sig["numeric"]:
                self.computations += 1
                note = "Calculator not needed here"
            else:
                progress, note = self.compute()
        elif action == "CONTINUE":
            note = "Thought again without new information"
        self.tool_ms += (time.perf_counter() - t0) * 1000 if action != "COMPUTE" else 0.0
        self.since_progress = 0 if progress else self.since_progress + 1
        self.steps.append(
            meta
            | {
                "action": action,
                "note": note,
                "passages": added,
                "productive": progress,
                "coverage_after": self.coverage(),
            }
        )

    def answer(self) -> str:
        label = DOMAINS[self.domain]["label"] if self.domain else "general knowledge"
        extra = (
            " Give general information only, not personal medical advice."
            if (self.domain == "healthcare")
            else ""
        )
        passages = "\n".join(f"[{i + 1}] {p.text[:400]}" for i, p in enumerate(self.evidence))
        calc = ""
        if self.notes:
            calc = (
                "\nCalculator result (already correct, use this exact number and do not redo "
                f"the arithmetic): {self.notes[-1]}\n"
            )
        prompt = (
            f"You are a careful assistant for {label}.\n\n"
            f"Question: {self.question}\n\n"
            f"Passages:\n{passages or '(none)'}\n{calc}\n"
            "Write a clear answer in 2 to 4 full sentences. Start with the direct answer to the "
            "question" + (", stating the calculator result" if self.notes else "") + ". Cite the "
            "passages you use like [1] at the end of a sentence. If the passages do not contain "
            "the answer, say 'The knowledge base does not cover this' and then give a brief "
            f"general answer.{extra}\n\nAnswer:"
        )
        text, ms = self.llm(prompt, 320)
        self.answer_ms = ms
        if len(re.sub(r"\[\d+\]|\W", "", text)) < 15:  # empty or citation-only reply: retry once
            retry = (
                f"Question: {self.question}\n{calc}\nFacts:\n{passages or '(none)'}\n\n"
                "Answer the question in 2 or 3 plain sentences."
                + (" Begin with the calculator result." if self.notes else "")
                + "\nAnswer:"
            )
            text, ms = self.llm(retry, 320)
            self.answer_ms += ms
        if self.notes:
            # Make sure the computed figure is stated even if the writer paraphrased it away.
            value = self.notes[-1].rsplit("= ", 1)[-1]
            if value.replace(",", "") not in text.replace(",", ""):
                text = f"Calculated result: {value} ({self.notes[-1]}).\n\n{text}"
        return text


def score_reference(answer: str, key_facts: list[str]) -> dict[str, Any]:
    def norm(text: str) -> str:  # "2,100" and "1,00,000" -> "2100", "100000"
        return re.sub(r"(?<=\d),(?=\d)", "", text.lower())

    a = norm(answer)
    hits = [k for k in key_facts if any(norm(alt) in a for alt in k.split("|"))]
    return {
        "matched": len(hits),
        "total": len(key_facts),
        "score": len(hits) / len(key_facts) if key_facts else None,
        "missing": [k.split("|")[0] for k in key_facts if k not in hits],
    }


def evidence_overlap(answer: str, run: Run) -> float | None:
    """Share of the answer's content words that appear in the gathered evidence."""
    words = [w for w in toks(re.sub(r"\[\d+\]", " ", answer)) if len(w) > 2]
    if not words:
        return None
    ev: set[str] = set(toks(run.question))
    for p in run.evidence:
        ev.update(p.toks)
    for n in run.notes:
        ev.update(toks(n))
    return round(sum(w in ev for w in words) / len(words), 3)


def ask(
    question: str,
    *,
    gate: str,
    jev: LabJEV | None,
    model: str,
    host: str,
    domain: str = "auto",
    tau: float = 0.0,
) -> dict[str, Any]:
    """Answer *question* under one controller (``gate`` = "jev" or "llm")."""
    if gate not in ("jev", "llm"):
        raise ValueError("gate must be 'jev' or 'llm'")
    if gate == "jev" and jev is None:
        raise ValueError("JEV model is not loaded")
    detected, dom_scores = detect_domain(question)
    dom = detected if domain == "auto" else domain
    if dom is not None and dom not in DOMAINS:
        raise ValueError(f"unknown domain {dom}")
    q_toks = toks(question)
    hits = INDEX.search(q_toks, dom)
    top = hits[:1]
    run = Run(
        question=question,
        domain=dom,
        model=model,
        host=host,
        gate=gate,
        sig=signals(question),
        q_toks=q_toks,
        top_score=top[0][0] if top else 0.0,
    )
    run.available = sum(1 for sc, _ in hits if run.relevant(sc))
    t_start = time.perf_counter()
    while True:
        if len(run.steps) >= MAX_DECISIONS or run.since_progress >= MAX_NO_PROGRESS:
            run.steps.append(
                {
                    "action": "STOP",
                    "source": "guard",
                    "note": "Stopped by the step limit"
                    if len(run.steps) >= MAX_DECISIONS
                    else f"Stopped after {MAX_NO_PROGRESS} steps without progress",
                    "passages": [],
                    "productive": True,
                    "coverage_after": run.coverage(),
                    "decide_ms": 0.0,
                }
            )
            break
        feats = run.features()
        if gate == "jev":
            assert jev is not None
            action, conf, probs, ms = jev.decide(feats)
            meta: dict[str, Any] = {
                "source": "jev",
                "confidence": round(conf, 4),
                "probs": probs,
                "decide_ms": ms,
                "why": jev.explain(feats, action, top=3),
                "features": feats,
            }
            if tau > 0 and conf < tau:
                llm_action, lms, raw = run.llm_decide()
                meta.update({"source": "escalated", "jev_action": action, "raw": raw})
                action, ms = llm_action, ms + lms
                meta["decide_ms"] = ms
        else:
            action, ms, raw = run.llm_decide()
            meta = {"source": "llm", "decide_ms": ms, "raw": raw, "features": feats}
        run.decision_ms += ms
        if action == "STOP":
            run.steps.append(
                meta
                | {
                    "action": "STOP",
                    "note": "Enough evidence: write the answer",
                    "passages": [],
                    "productive": True,
                    "coverage_after": run.coverage(),
                }
            )
            break
        run.step(action, meta)
    answer = run.answer()
    wall = (time.perf_counter() - t_start) * 1000
    decisions = [s for s in run.steps if s.get("source") != "guard"]
    unproductive = sum(1 for s in run.steps if not s["productive"])
    sample = next(
        (
            x
            for d in DOMAINS.values()
            for x in d["samples"]
            if x["q"].strip().lower() == question.strip().lower()
        ),
        None,
    )
    reference = (
        None
        if sample is None
        else {"answer": sample["reference"]} | score_reference(answer, sample["key_facts"])
    )
    return {
        "gate": gate,
        "model": model,
        "reference": reference,
        "question": question,
        "domain": dom,
        "domain_label": DOMAINS[dom]["label"] if dom else None,
        "detected_domain": detected,
        "domain_scores": dom_scores,
        "signals": run.sig,
        "steps": run.steps,
        "evidence": [
            p.public() | {"score": round(run.scores.get(p.pid, 0), 2)} for p in run.evidence
        ],
        "calculator": run.notes,
        "answer": answer,
        "metrics": {
            "wall_ms": wall,
            "decision_ms": run.decision_ms,
            "answer_ms": run.answer_ms,
            "decisions": len(decisions),
            "unproductive": unproductive,
            "retrievals": run.retrievals,
            "passages": len(run.evidence),
            "llm_calls": run.llm_calls,
            "gate_llm_calls": run.gate_llm_calls,
            "tokens_in": run.tok_in,
            "tokens_out": run.tok_out,
            "est_cost_usd": run.tok_in * PRICE_IN_PER_TOKEN + run.tok_out * PRICE_OUT_PER_TOKEN,
            "coverage": run.coverage(),
            "evidence_overlap": evidence_overlap(answer, run),
        },
    }
