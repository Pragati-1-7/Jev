"""Tests for Ask JEV: domain knowledge bases, question signals, calculator, controller loop.

The LLM is replaced by a stub, so these run without Ollama.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cot.lab import ask as qa
from jev_cot.lab.domains import DOMAINS, public_domains
from jev_cot.lab.jev import LabJEV

MODEL = Path(__file__).resolve().parents[1] / "artifacts" / "lab" / "jev_model"


@pytest.fixture(scope="module")
def jev():
    if not (MODEL / "meta.json").exists():
        pytest.skip("trained JEV model not present")
    return LabJEV.load(MODEL)


@pytest.fixture
def stub_llm(monkeypatch):
    calls = []

    def fake(self, prompt, num_predict):
        calls.append(prompt)
        if "Expression:" in prompt:
            return "8.2 * 9.5", 1.0
        if "one word" in prompt:
            return "STOP", 1.0
        return "Stub answer 77.9 [1].", 1.0

    monkeypatch.setattr(qa.Run, "llm", fake)
    return calls


def test_five_domains_with_samples():
    doms = public_domains()
    assert len(doms) == 5
    for d in doms:
        assert d["n_passages"] >= 8
        assert len(d["samples"]) >= 4
        assert all(s["key_facts"] for s in d["samples"])


def test_every_sample_is_routed_to_its_own_domain():
    for dom, d in DOMAINS.items():
        for s in d["samples"]:
            assert qa.detect_domain(s["q"])[0] == dom, s["q"]


def test_signals_classify_question_types():
    assert qa.signals("My CGPA is 8.2. What percentage is that?")["kind"] == "Calculation"
    assert qa.signals("Compare spaced practice with cramming")["kind"] == "Comparison"
    assert qa.signals("Why do legumes add nitrogen?")["kind"] == "Why"
    assert qa.signals("What does ORS contain?")["kind"] == "Factual"


def test_safe_eval_only_allows_arithmetic():
    assert qa.safe_eval("100000 * (1 + 0.08) ** 5") == pytest.approx(146932.8077)
    for bad in ("__import__('os')", "open('x')", "2 ** 1000", "a + 1"):
        with pytest.raises((ValueError, SyntaxError)):
            qa.safe_eval(bad)


def test_extract_expression_handles_llm_formatting():
    assert qa.extract_expression("`120 / 0.46`") == "120 / 0.46"
    assert qa.extract_expression("1,00,000 * 1.08^5 = ?") == "100000 * 1.08**5"
    assert qa.extract_expression("I cannot compute this") is None


def test_reference_scoring_accepts_alternatives():
    r = qa.score_reference("You need about 260.87 kg (roughly 2,130 g).", ["260|261", "213"])
    assert r["matched"] == 2


def test_jev_run_uses_calculator_and_no_gate_llm_calls(jev, stub_llm):
    r = qa.ask(
        "My CGPA is 8.2. What percentage is that under the CBSE conversion?",
        gate="jev",
        jev=jev,
        model="stub",
        host="http://stub",
    )
    actions = [s["action"] for s in r["steps"]]
    assert "COMPUTE" in actions and actions[-1] == "STOP"
    assert r["calculator"] == ["8.2 * 9.5 = 77.9"]
    assert r["metrics"]["gate_llm_calls"] == 0
    assert r["reference"]["matched"] == 1
    assert len(r["steps"]) <= qa.MAX_DECISIONS + 1


def test_llm_run_spends_a_call_per_decision(stub_llm):
    r = qa.ask("What does WHO ORS contain per litre?", gate="llm", jev=None, model="s", host="h")
    assert r["metrics"]["gate_llm_calls"] == len([s for s in r["steps"] if s["source"] == "llm"])
    assert r["domain"] == "healthcare"


def test_guard_stops_a_run_that_makes_no_progress(jev, stub_llm):
    r = qa.ask("What is the capital of Australia?", gate="jev", jev=jev, model="s", host="h")
    assert r["steps"][-1]["action"] == "STOP"
    assert len(r["steps"]) <= qa.MAX_DECISIONS + 1


def test_reference_scoring_ignores_thousands_separators():
    for answer in ("about 2100 kg of CO2", "about 2,100 kg of CO2", "roughly 2.1 tonnes"):
        assert qa.score_reference(answer, ["2100|2130|2.1 t|2.13 t"])["matched"] == 1
    assert qa.score_reference("Rs 1,46,933", ["146|1.46"])["matched"] == 1


def test_finance_formulas_match_known_values():
    assert qa.safe_eval("emi(500000, 10, 2)") == pytest.approx(23072.46, abs=0.01)
    assert qa.safe_eval("emi(5000000, 8.5, 20)") == pytest.approx(43391.16, abs=0.01)
    assert qa.safe_eval("emi(120000, 0, 1)") == pytest.approx(10000)
    assert qa.safe_eval("compound(100000, 8, 5)") == pytest.approx(146932.81, abs=0.01)
    assert qa.safe_eval("compound(100000, 12, 1, 12)") == pytest.approx(112682.50, abs=0.01)
    assert qa.safe_eval("simple_interest(20000, 6, 1.5)") == pytest.approx(1800)
    assert qa.safe_eval("bmi(70, 175)") == pytest.approx(22.857, abs=0.001)


def test_calculator_rejects_anything_but_whitelisted_formulas():
    for bad in (
        "__import__('os')",
        "open('x')",
        "emi(1, 2, 3, 4, 5)",
        "emi(p=1, r=2, y=3)",
        "2 ** 1000",
    ):
        with pytest.raises((ValueError, SyntaxError, TypeError)):
            qa.safe_eval(bad)


def test_amounts_and_finance_questions_are_normalised():
    assert (
        qa.normalise_amounts("Rs 1,00,000 or 5 lakh or 2.5 crore")
        == "Rs 100000 or 500000 or 25000000"
    )
    cases = {
        "What is the EMI on a 5 lakh loan at 10% for 2 years?": "emi(500000, 10, 2)",
        "EMI for a loan of Rs 3,00,000 at 9 percent for 36 months": "emi(300000, 9, 3)",
        "Invest Rs 1,00,000 at 8% compounded annually for 5 years": "compound(100000, 8, 5)",
        "Rs 50,000 at 6% compounded quarterly for 2 years": "compound(50000, 6, 2, 4)",
        "Simple interest on Rs 20,000 at 6% for 18 months?": "simple_interest(20000, 6, 1.5)",
        "How much urea is needed to supply 120 kg of nitrogen per hectare?": None,
    }
    for q, want in cases.items():
        assert qa.finance_formula(q) == want
    assert qa.extract_expression("emi(500000, 10, 2)") == "emi(500000, 10, 2)"
    assert qa.extract_expression("1,00,000 * 1.08**5") == "100000 * 1.08**5"
    assert qa.extract_expression("import os") is None


def test_emi_question_is_computed_with_the_correct_formula(jev, stub_llm):
    r = qa.ask(
        "What is the EMI on a 5 lakh loan at 10% for 2 years?",
        gate="jev",
        jev=jev,
        model="s",
        host="h",
    )
    assert any(n.startswith("emi(500000, 10, 2) = 23,072.46") for n in r["calculator"])
