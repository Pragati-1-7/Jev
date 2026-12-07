"""
jev_cot.lab.training
====================
How JEV learns.

The original design trained JEV to *imitate* the LLM self-gate, which caps
JEV at the LLM's own (wasteful) behaviour. JEV v2 instead uses:

1. **Hindsight relabeling**: every visited state is labelled with the action
   that was optimal given what the episode later revealed (the oracle on the
   hidden state), not with what the LLM happened to do.
2. **DAgger** (Ross et al., 2011): after each round, JEV rolls out its *own*
   policy, the states it actually visits are relabelled, aggregated, and the
   model is retrained. This fixes compounding errors on states that a
   teacher-only dataset never contains.

The imitation-only model is kept as an ablation baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from jev_cot.lab.env import Episode
from jev_cot.lab.jev import LabJEV
from jev_cot.lab.policies import JEVPolicy, SelfGateSim, run_episode
from jev_cot.lab.tasks import Task


class Recorder:
    """Wraps a policy; records (state, oracle label, behaviour label) at every step."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.name = getattr(inner, "name", "recorder")
        self.rows: list[dict[str, float]] = []
        self.oracle: list[str] = []
        self.behaviour: list[str] = []
        self.meta: list[dict[str, Any]] = []

    def decide(self, ep: Episode, feats: dict[str, float]) -> dict[str, Any]:
        d = self.inner.decide(ep, feats)
        self.rows.append(dict(feats))
        self.oracle.append(ep.oracle_action())
        self.behaviour.append(d["action"])
        self.meta.append({"task_id": ep.task.id, "sector": ep.task.sector, "qtype": ep.task.qtype})
        return d  # type: ignore[no-any-return]


def collect(tasks: list[Task], seeds: list[int], policy: Any) -> Recorder:
    rec = Recorder(policy)
    for t in tasks:
        for s in seeds:
            run_episode(t, s, rec)
    return rec


@dataclass
class TrainedJEV:
    model: LabJEV
    imitation: LabJEV
    hindsight_round0: LabJEV
    history: list[dict[str, Any]] = field(default_factory=list)
    train_rows: list[dict[str, float]] = field(default_factory=list)
    train_labels: list[str] = field(default_factory=list)
    train_meta: list[dict[str, Any]] = field(default_factory=list)


def _acc(model: LabJEV, rows: list[dict[str, float]], labels: list[str]) -> float:
    if not rows:
        return 0.0
    proba = model.predict_proba_rows(rows, calibrated=False)
    pred = [model.classes[i] for i in proba.argmax(axis=1)]
    return float(np.mean([p == y for p, y in zip(pred, labels, strict=True)]))


def train_jev(
    train_tasks: list[Task],
    val_tasks: list[Task],
    *,
    size: str = "M",
    features: tuple[str, ...] | None = None,
    dagger_rounds: int = 3,
    seeds: tuple[int, ...] = (0, 1, 2),
    log: Any = None,
) -> TrainedJEV:
    """Full JEV v2 training: exploratory teacher data, hindsight labels, then DAgger."""
    kw: dict[str, Any] = {"size": size}
    if features is not None:
        kw["features"] = features

    # Round 0: an exploratory LLM-like behaviour policy visits a broad state distribution.
    explore = collect(train_tasks, list(seeds), SelfGateSim(epsilon=0.3))
    rows, labels, meta = list(explore.rows), list(explore.oracle), list(explore.meta)

    # Imitation baseline: same kind of states, but labels = what the LLM chose.
    imit_rec = collect(train_tasks, list(seeds), SelfGateSim())
    imitation = LabJEV(**kw).fit(imit_rec.rows, imit_rec.behaviour)

    model = LabJEV(**kw).fit(rows, labels)
    round0 = model
    val = collect(val_tasks, [100], JEVPolicy(model))
    history = [
        {
            "round": 0,
            "dataset_size": len(rows),
            "train_acc": _acc(model, rows, labels),
            "onpolicy_val_acc": _acc(model, val.rows, val.oracle),
        }
    ]
    if log:
        log(
            f"DAgger round 0: {len(rows)} states, on-policy val acc {history[-1]['onpolicy_val_acc']:.3f}"  # noqa: E501
        )

    for r in range(1, dagger_rounds + 1):
        onpolicy = collect(train_tasks, [10 * r + s for s in seeds], JEVPolicy(model))
        rows += onpolicy.rows
        labels += onpolicy.oracle
        meta += onpolicy.meta
        model = LabJEV(**kw).fit(rows, labels)
        val = collect(val_tasks, [100], JEVPolicy(model))
        history.append(
            {
                "round": r,
                "dataset_size": len(rows),
                "train_acc": _acc(model, rows, labels),
                "onpolicy_val_acc": _acc(model, val.rows, val.oracle),
            }
        )
        if log:
            log(
                f"DAgger round {r}: {len(rows)} states, "
                f"on-policy val acc {history[-1]['onpolicy_val_acc']:.3f}"
            )

    return TrainedJEV(
        model=model,
        imitation=imitation,
        hindsight_round0=round0,
        history=history,
        train_rows=rows,
        train_labels=labels,
        train_meta=meta,
    )
