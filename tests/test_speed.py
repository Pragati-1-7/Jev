from jev_cot.lab.jev import LabJEV
from jev_cot.lab.pipeline import ARTIFACTS
from jev_cot.lab.speed import held_out_states, run_speedtest


def test_jev_speedtest_runs_without_an_llm():
    model = LabJEV.load(ARTIFACTS / "jev_model")
    states = held_out_states(limit=60)
    assert states and all("features" in s for s in states)
    r = run_speedtest(model, states, n_jev=50)
    assert r["llm"] is None and r["jev"]["n"] == 50
    assert 0 < r["jev"]["p50_ms"] < 50  # well under an LLM call, even on a slow CI box
    assert sum(b["n"] for b in r["jev"]["histogram"]) == 50


class _FakeJevOS:
    """Stands in for JevOSClient: answers like /v1/systemone without a server."""

    def __init__(self) -> None:
        self.states: list[str] = []

    def systemone(self, state, questions):
        self.states.append(state)
        out = {}
        for name, q in questions.items():
            if q["type"] == "choice":
                opts = list(q["criteria"])
                out[name] = {"choice": opts[0], "confidence": 0.9, "probabilities": {opts[0]: 0.9}}
            else:
                out[name] = {"noul": 0.8 if any(c.isdigit() for c in state) else 0.1}
        return out, 1.0

    def choice(self, state, instructions, criteria):
        a, ms = self.systemone(
            state, {"q": {"type": "choice", "instructions": instructions, "criteria": criteria}}
        )
        return a["q"]["choice"], a["q"]["confidence"], a["q"]["probabilities"], ms


def test_jevos_gate_sends_a_plain_english_state_and_returns_an_action():
    from jev_cot.lab.jevos import JevOSGate
    from jev_cot.lab.speed import _ep

    fake = _FakeJevOS()
    gate = JevOSGate(fake)  # type: ignore[arg-type]
    s = held_out_states(limit=5)[0]
    d = gate.decide(_ep(s), s["features"])
    assert d["action"] == "RETRIEVE" and d["source"] == "jevos" and gate.calls == 1
    assert "Evidence found:" in fake.states[0] and "{" not in fake.states[0]


def test_quick_decisions_are_scored_against_labels():
    from jev_cot.lab import quick

    rows = quick.labelled_questions()
    assert len(rows) == 20 and sum(r["needs_calc"] for r in rows) == 6
    fake = _FakeJevOS()
    d = quick.jevos_decide(fake, "What is 5% of 200?")
    assert d["domain"] == "education" and d["needs_calc"] is True
