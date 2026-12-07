"""
jev_cot.lab.tasks
=================
FinTrace benchmark generator.

Each task is an equity-research question with a *hidden* ground-truth profile
(how many evidence passages it really needs, whether a calculation is needed,
how ambiguous it is, how hard its evidence is to retrieve) and *observable*
priors that a real system could read off the question text (complexity,
numeric phrasing, ambiguity cues). Gates only ever see observables; the oracle
and the scorer see the hidden profile.

The corpus is synthetic and labelled as such. Generation is fully seeded, so
the same seed always produces the same 480 tasks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

COMPANIES: dict[str, tuple[str, str]] = {
    "MSFT": ("Microsoft", "Technology"),
    "CRM": ("Salesforce", "Technology"),
    "ORCL": ("Oracle", "Technology"),
    "ADBE": ("Adobe", "Technology"),
    "NOW": ("ServiceNow", "Technology"),
    "INTU": ("Intuit", "Technology"),
    "CAT": ("Caterpillar", "Industrials"),
    "HON": ("Honeywell", "Industrials"),
    "DE": ("Deere", "Industrials"),
    "MMM": ("3M", "Industrials"),
    "GE": ("GE Aerospace", "Industrials"),
    "EMR": ("Emerson", "Industrials"),
}

# Company-level split: no company appears in more than one split (prevents leakage).
SPLITS: dict[str, tuple[str, ...]] = {
    "train": ("MSFT", "CRM", "ORCL", "CAT", "HON", "DE"),
    "calib": ("ADBE", "MMM"),
    "test": ("NOW", "INTU", "GE", "EMR"),
}

SEGMENTS: dict[str, tuple[str, ...]] = {
    "Technology": ("Cloud", "Subscription", "Professional Services", "Platform", "Enterprise"),
    "Industrials": ("Aerospace", "Construction", "Energy Transition", "Automation", "Services"),
}
METRICS = (
    "total revenue",
    "operating margin",
    "free cash flow",
    "R&D expense",
    "gross margin",
    "backlog",
    "operating income",
)
PERIODS = ("FY2022", "FY2023", "FY2024")

QUESTION_TYPES: dict[str, dict[str, Any]] = {
    # n_required, P(compute), ambiguity range, retrieval precision range
    "factual_retrieval": {"n": (1, 1), "compute": 0.0, "amb": (0.0, 0.2), "prec": (0.70, 0.92)},
    "calculation": {"n": (2, 2), "compute": 1.0, "amb": (0.0, 0.3), "prec": (0.55, 0.80)},
    "comparison": {"n": (2, 3), "compute": 0.6, "amb": (0.1, 0.45), "prec": (0.50, 0.75)},
    "multi_document_synthesis": {
        "n": (3, 4),
        "compute": 0.3,
        "amb": (0.3, 0.7),
        "prec": (0.38, 0.60),
    },
    "causal_analysis": {"n": (2, 3), "compute": 0.0, "amb": (0.5, 0.9), "prec": (0.35, 0.55)},
}

TEMPLATES: dict[str, tuple[str, ...]] = {
    "factual_retrieval": (
        "What was {name}'s {metric} in {period}?",
        "What did {name} report as {metric} for {period}?",
    ),
    "calculation": (
        "By what percentage did {name}'s {metric} change from {prev} to {period}?",
        "Compute {name}'s year-over-year growth in {metric} for {period}.",
    ),
    "comparison": (
        "Did {name}'s {seg} segment grow faster than its {seg2} segment in {period}?",
        "Compare {name}'s {metric} against {metric2} trends in {period}.",
    ),
    "multi_document_synthesis": (
        "Synthesize the drivers of {name}'s {metric} across the {period} 10-K and Q4 release.",
        "How do management's {period} guidance and reported {metric} for {name} reconcile?",
    ),
    "causal_analysis": (
        "Why did {name}'s {metric} change in {period}, and which segment drove it?",
        "What explains the shift in {name}'s {seg} profitability during {period}?",
    ),
}


@dataclass
class Task:
    """One FinTrace task. ``hidden_*`` fields are ground truth; ``obs_*`` are observable."""

    id: str
    company: str
    company_name: str
    sector: str
    period: str
    split: str
    qtype: str
    question: str
    documents: list[str]
    required_evidence: list[str]
    distractors: list[str]
    gold_answer: str
    # Hidden ground truth
    hidden_n_required: int
    hidden_needs_compute: bool
    hidden_ambiguity: float
    hidden_precision: float
    # Observable priors
    obs_complexity: float
    obs_numeric: float
    obs_ambiguity: float
    extra: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        """Serializable view for the UI (hidden fields included, but clearly named)."""
        return asdict(self)


def _money(rng: np.random.Generator, sector: str) -> float:
    return float(np.round(rng.uniform(4, 240 if sector == "Technology" else 90), 1))


def _evidence(
    rng: np.random.Generator,
    name: str,
    ticker: str,
    period: str,
    metric: str,
    doc: str,
    seg: str,
    sector: str,
) -> str:
    val = _money(rng, sector)
    pct = float(np.round(rng.uniform(-6, 24), 1))
    direction = "an increase" if pct >= 0 else "a decrease"
    section = rng.choice(["Item 7 MD&A", "Segment Results", "Note 2 Revenue", "Item 1A Risk"])
    return (
        f"[{doc} · {section}] {name}'s {metric} in the {seg} segment was ${val}B in {period}, "
        f"{direction} of {abs(pct)}% year over year."
    )


def generate_tasks(seed: int = 42, per_company: int = 40) -> list[Task]:
    """Generate the FinTrace benchmark (12 companies x ``per_company`` tasks)."""
    rng = np.random.default_rng(seed)
    split_of = {c: s for s, cs in SPLITS.items() for c in cs}
    qtypes = list(QUESTION_TYPES)
    tasks: list[Task] = []
    for ticker, (name, sector) in COMPANIES.items():
        for i in range(per_company):
            qtype = qtypes[i % len(qtypes)]
            spec = QUESTION_TYPES[qtype]
            period = str(rng.choice(PERIODS))
            prev = f"FY{int(period[2:]) - 1}"
            segs = rng.choice(SEGMENTS[sector], size=2, replace=False)
            metric, metric2 = rng.choice(METRICS, size=2, replace=False)
            template = str(rng.choice(TEMPLATES[qtype]))
            question = template.format(
                name=name,
                metric=metric,
                metric2=metric2,
                period=period,
                prev=prev,
                seg=segs[0],
                seg2=segs[1],
            )
            n_req = int(rng.integers(spec["n"][0], spec["n"][1] + 1))
            needs_compute = bool(rng.random() < spec["compute"])
            amb = float(rng.uniform(*spec["amb"]))
            prec = float(rng.uniform(*spec["prec"]))

            docs = [f"{ticker}_10K_{period}"]
            if n_req >= 2:
                docs.append(f"{ticker}_Q4_Earnings_{period}")
            if n_req >= 3:
                docs.append(f"{ticker}_10Q_Q3_{period}")
            if n_req >= 4:
                docs.append(f"{ticker}_Investor_Day_{period}")

            required = [
                _evidence(
                    rng, name, ticker, period, metric, docs[k % len(docs)], str(segs[k % 2]), sector
                )
                for k in range(n_req)
            ]
            distractors = [
                _evidence(
                    rng,
                    name,
                    ticker,
                    str(rng.choice(PERIODS)),
                    str(rng.choice(METRICS)),
                    docs[k % len(docs)],
                    str(rng.choice(SEGMENTS[sector])),
                    sector,
                )
                for k in range(8)
            ]

            # Observable priors: noisy, but informative, readings of the hidden profile.
            obs_complexity = float(np.clip(n_req + rng.normal(0, 0.45), 0.5, 5.0))
            numeric_cue = needs_compute if rng.random() < 0.9 else not needs_compute
            obs_numeric = float(numeric_cue)
            obs_amb = float(np.clip(amb + rng.normal(0, 0.12), 0.0, 1.0))

            gold = (
                f"{name}: answer requires {n_req} evidence passage(s)"
                + (", a year-over-year calculation" if needs_compute else "")
                + (", and reconciling ambiguous segment disclosures" if amb >= 0.35 else "")
                + "."
            )
            tasks.append(
                Task(
                    id=f"FT_{ticker}_{i:03d}",
                    company=ticker,
                    company_name=name,
                    sector=sector,
                    period=period,
                    split=split_of[ticker],
                    qtype=qtype,
                    question=question,
                    documents=docs,
                    required_evidence=required,
                    distractors=distractors,
                    gold_answer=gold,
                    hidden_n_required=n_req,
                    hidden_needs_compute=needs_compute,
                    hidden_ambiguity=round(amb, 3),
                    hidden_precision=round(prec, 3),
                    obs_complexity=round(obs_complexity, 3),
                    obs_numeric=obs_numeric,
                    obs_ambiguity=round(obs_amb, 3),
                )
            )
    return tasks


def by_split(tasks: list[Task], split: str) -> list[Task]:
    return [t for t in tasks if t.split == split]
