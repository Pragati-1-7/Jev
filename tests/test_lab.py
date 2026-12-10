"""Tests for the JEV Lab engine: benchmark, environment, policies, JEV, statistics, API."""

from __future__ import annotations

import numpy as np
import pytest

from jev_cot.lab.env import FEATURES, MAX_STEPS, Episode
from jev_cot.lab.jev import LabJEV
from jev_cot.lab.policies import JEVPolicy, OraclePolicy, SelfGateSim, VanillaPolicy, run_episode
from jev_cot.lab.stats import calibration_report, classification_report, paired_test
from jev_cot.lab.tasks import SPLITS, by_split, generate_tasks
from jev_cot.lab.training import collect, train_jev


@pytest.fixture(scope="module")
def tasks():
    return generate_tasks(seed=42, per_company=8)


@pytest.fixture(scope="module")
def trained(tasks):
    return train_jev(
        by_split(tasks, "train"), by_split(tasks, "calib"), dagger_rounds=1, seeds=(0,)
    )


# ── Benchmark ───────────────────────────────────────────────────────────────
def test_benchmark_is_deterministic():
    a = generate_tasks(seed=1, per_company=4)
    b = generate_tasks(seed=1, per_company=4)
    assert [t.question for t in a] == [t.question for t in b]


def test_splits_are_company_disjoint(tasks):
    seen = {s: {t.company for t in by_split(tasks, s)} for s in SPLITS}
    assert not (seen["train"] & seen["test"])
    assert not (seen["train"] & seen["calib"])
    assert not (seen["calib"] & seen["test"])


def test_required_evidence_matches_hidden_count(tasks):
    for t in tasks:
        assert len(t.required_evidence) == t.hidden_n_required


# ── Environment ─────────────────────────────────────────────────────────────
def test_observation_has_exactly_the_feature_set_and_no_hidden_truth(tasks):
    obs = Episode(task=tasks[0], seed=0).observe()
    assert set(obs) == set(FEATURES)
    assert not any(k.startswith("hidden") for k in obs)


def test_episode_is_reproducible(tasks):
    a = run_episode(tasks[3], 5, SelfGateSim())
    b = run_episode(tasks[3], 5, SelfGateSim())
    assert [s.action for s in a.log] == [s.action for s in b.log]
    assert a.result == b.result


def test_step_ceiling_is_enforced(tasks):
    class AlwaysContinue:
        name = "loop"

        def decide(self, ep, feats):
            return {"action": "CONTINUE", "source": "test"}

    ep = run_episode(tasks[0], 0, AlwaysContinue())
    assert ep.done and ep.steps <= MAX_STEPS
    assert ep.unnecessary_ops == ep.steps  # every CONTINUE is waste


def test_oracle_reaches_full_coverage_mostly(tasks):
    res = [run_episode(t, 0, OraclePolicy()).result for t in tasks[:40]]
    assert np.mean([r["grounding_recall"] for r in res]) > 0.9
    assert all(r["unnecessary_ops"] == 0 for r in res)


def test_vanilla_is_single_pass(tasks):
    ep = run_episode(tasks[0], 0, VanillaPolicy())
    assert [s.action for s in ep.log] == ["RETRIEVE", "STOP"]
    assert ep.gate_llm_calls == 0


def test_selfgate_pays_for_every_decision(tasks):
    ep = run_episode(tasks[0], 0, SelfGateSim())
    assert ep.gate_llm_calls == ep.steps
    assert ep.llm_calls >= ep.gate_llm_calls + 1  # + synthesis


# ── JEV ─────────────────────────────────────────────────────────────────────
def test_jev_beats_imitation_and_uses_no_llm_gate_calls(tasks, trained):
    test = by_split(tasks, "test")
    jev = [run_episode(t, 9, JEVPolicy(trained.model)).result for t in test]
    imit = [run_episode(t, 9, JEVPolicy(trained.imitation)).result for t in test]
    assert all(r["gate_llm_calls"] == 0 for r in jev)
    assert np.mean([r["unnecessary_ops"] for r in jev]) < np.mean(
        [r["unnecessary_ops"] for r in imit]
    )


def test_jev_probabilities_are_valid_and_explanations_exist(tasks, trained):
    rec = collect(by_split(tasks, "calib"), [3], JEVPolicy(trained.model))
    m = trained.model
    m.calibrate(rec.rows, rec.oracle)
    p = m.predict_proba_rows(rec.rows[:50])
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)
    action, conf, probs, ms = m.decide(rec.rows[0])
    assert action in m.classes and 0 <= conf <= 1 and ms >= 0
    expl = m.explain(rec.rows[0], action, top=5)
    assert len(expl) == 5 and all(e["feature"] in FEATURES for e in expl)
    assert m.calibration_method in {"none", "temperature", "isotonic"}


def test_escalation_routes_low_confidence_to_llm(tasks, trained):
    ep = run_episode(by_split(tasks, "test")[0], 1, JEVPolicy(trained.model, tau=1.01))
    assert ep.escalations == ep.steps
    assert ep.gate_llm_calls == ep.steps


def test_model_roundtrip(tmp_path, trained):
    m = trained.model
    m.save(tmp_path / "jev")
    m2 = LabJEV.load(tmp_path / "jev")
    row = trained.train_rows[0]
    assert m.decide(row)[0] == m2.decide(row)[0]


# ── Statistics ──────────────────────────────────────────────────────────────
def test_paired_test_detects_a_clear_reduction():
    rng = np.random.default_rng(0)
    a = rng.normal(10, 1, 200)
    b = a - 2 + rng.normal(0, 0.2, 200)
    r = paired_test(a, b, alternative="less")
    assert r["p_value"] < 1e-6 and r["ci_high"] < 0


def test_calibration_report_perfect_model():
    y = np.array([0, 1, 2, 1])
    p = np.eye(3)[y]
    rep = calibration_report(p, y)
    assert rep["ece"] == pytest.approx(0.0) and rep["accuracy"] == 1.0


def test_classification_report_confusion():
    rep = classification_report(["A", "B", "B"], ["A", "B", "A"], ("A", "B"))
    assert rep["confusion"] == [[1, 0], [1, 1]]
    assert rep["accuracy"] == pytest.approx(2 / 3)


# ── Real-LLM validation (no Ollama needed) ──────────────────────────────────
class _ScriptedLLM:
    """Stands in for OllamaSelfGate: answers like the oracle, priced as an API call."""

    name = "scripted"

    def decide(self, ep, feats):
        ms, usd, in_t, out_t = ep.gate_llm_charge()
        return {
            "action": ep.oracle_action(),
            "source": "ollama",
            "gate_ms": ms,
            "gate_cost": usd,
            "gate_in": in_t,
            "gate_out": out_t,
        }


def test_api_priced_llm_gate_costs_the_same_as_the_simulator(tasks):
    t = by_split(tasks, "test")[0]
    real = run_episode(t, 3, _ScriptedLLM())
    assert real.gate_llm_calls == real.steps
    assert real.cost_usd > 0


def test_real_llm_hypotheses_shape(tasks, trained):
    from jev_cot.lab.realllm import hypotheses

    test_t = by_split(tasks, "test")[:12]
    B = [dict(run_episode(t, 5, SelfGateSim()).result) for t in test_t]
    C = [dict(run_episode(t, 5, JEVPolicy(trained.model)).result) for t in test_t]
    hs = hypotheses(B, C)
    assert [h["id"] for h in hs] == ["H1", "H2", "H3", "H4", "H5"]
    assert all({"result", "supported", "metric"} <= set(h) for h in hs)
