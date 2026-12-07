"""
jev_cot.lab
===========
JEV Lab: the end-to-end, reproducible research system.

* ``tasks``     - FinTrace benchmark: 480 equity-research tasks with hidden ground truth
* ``env``       - FinTrace environment: action dynamics, LLM cost/latency model, answer scoring
* ``policies``  - vanilla, LLM self-gate (simulated or live Ollama), oracle, JEV (+escalation)
* ``jev``       - JEV v2: calibrated XGBoost gate with SHAP explanations
* ``training``  - hindsight relabeling + DAgger training loop
* ``stats``     - paired bootstrap, Wilcoxon, calibration metrics
* ``pipeline``  - the full experiment, which writes ``artifacts/lab/results.json``
* ``server``    - FastAPI backend for the dashboard
"""

ARTIFACT_VERSION = "jev-lab-1.0"
