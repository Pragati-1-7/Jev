# JEV — pitch points

## One line
**Stop paying an LLM to decide what to do next.** JEV is a 0.6 ms, calibrated, explainable controller
that tells an AI agent when to search, calculate, split the question or stop, and does it better than the
LLM itself.

## The problem (30 seconds)
* Every "agentic" AI system today asks the LLM, at **every step**, what to do next. That is one full model
  call per decision.
* In our benchmark the LLM spends **7.2 calls per question just on control**, takes **12.7 s**, and wastes
  **2 useless operations per question** (re-searching what it already has, skipping calculations).
* LLM decisions come with **no calibrated confidence and no explanation**: a problem for any regulated
  user (finance, health, government).

## The solution
* JEV reads **15 numbers** describing the agent's state (how much evidence is in hand, whether the last
  search helped, whether a calculation is pending, how ambiguous the question is) and picks the next action.
* A gradient-boosted tree model: **0.6 ms per decision on a laptop CPU, no GPU, no LLM call.**
* Trained on **what turned out to be optimal** (hindsight labels + DAgger), not on copying the LLM, so it
  is better than its teacher.
* Every decision has a **calibrated confidence** (ECE 0.032) and an **exact explanation** (TreeSHAP).
* Below a confidence threshold it can **escalate** to the LLM, so you keep a human-auditable fallback.

## Proof (numbers judges remember)
| | LLM decides | JEV decides | |
|---|---:|---:|---|
| Cost per question | $0.0120 | $0.0026 | **79% cheaper** |
| Latency | 12.7 s | 5.4 s | **58% faster** |
| Answer quality | 0.815 | 0.921 | **+13%, better, not just cheaper** |
| Wasted operations | 1.99 | 0.12 | **94% less waste** |

* Controlled experiment: the controller is the **only** thing that changes. 480 episodes per condition,
  6 pre-registered hypotheses, **all supported** (p < 10⁻⁷), on companies never seen in training.
* **Real LLM, real questions (Ask JEV):** same local model, 20 questions, 5 domains: JEV was **faster on
  20 of 20**, used **76% fewer LLM calls**, and was fully correct **90% vs 70%**.
* **Three deciders, same laptop:** JEV 0.43 ms and 96% correct on the next-step decision, against
  Jev OS (a local Jev-compatible decision model) at 0.75 s and an LLM at 5.3 s.
* A real 3B open model used as the controller collapses to **0.14 quality**: small LLMs cannot control
  agents; JEV can.

## Why it matters (scale)
* At **1 million questions/day** JEV saves about **$9,470 per day (~$3.4 M per year)** and **2,039 hours of
  user waiting time per day**, at Gemini 2.5 Flash prices. The saving grows with pricier models.
* Works in front of **any** LLM (hosted or local) **without retraining it**: a drop-in control layer.
* Runs on a laptop: suitable for **low-connectivity India** use cases (schools, PHCs, farmers) with a local model.

## What makes it different (USP)
1. **Separates control from generation.** Others (ReAct, Self-RAG, FLARE) make the LLM its own controller;
   routers (FrugalGPT, RouteLLM, Adaptive-RAG) decide once per query. JEV decides **every step**, in < 1 ms.
2. **Better than its teacher** thanks to hindsight labels; imitation only reaches 79% agreement, JEV 93%.
3. **Glass box:** calibrated confidence + exact Shapley explanation for every single decision.
4. **Scientifically honest:** pre-registered hypotheses, paired tests, confidence intervals, a real-LLM
   check, and published limitations.
5. **Production-grade, not a notebook:** API with rate limits, tracing and metrics; Docker; CI; 209 tests.

## Demo script (3 minutes)
1. **Overview page:** the four headline numbers and the hypothesis scoreboard.
2. **Live Race:** pick a question, press Race: watch the LLM deliberate while JEV finishes; click any JEV
   step to see *why* (probabilities + SHAP).
3. **Ask JEV:** choose Agriculture → "How much urea is needed to supply 120 kg of nitrogen per hectare?" →
   Ask both. Point at: JEV is typically 2–4× faster with fewer LLM calls, JEV used the calculator, the LLM wasted steps.
4. **Explainability → What-If:** drag "coverage" up and watch JEV switch from RETRIEVE to STOP.

## Business model / adoption path
* **Open-core SDK:** free library + paid hosted control plane (dashboards, drift monitoring, audit logs).
* **Target users:** teams running RAG/agents at volume (customer support, financial research, ed-tech,
  health information lines) where LLM spend and latency are the top two complaints.
* **Pricing anchor:** a fraction of the saving (e.g. 20% of measured LLM spend reduction).

## Likely questions and answers
* **"Isn't the benchmark simulated?"** Yes, deliberately, so every condition sees identical tasks with
  known ground truth. We then removed the simulator twice: a real LLM as controller (160 questions) and
  Ask JEV with a real LLM end to end (20 questions). The advantage held both times.
* **"Why not just use a bigger LLM as controller?"** It is still one paid, slow call per step; JEV is
  ~1,200× faster per decision and already beats the LLM's decisions on quality.
* **"What if JEV is unsure?"** It knows when it is unsure (calibrated) and can escalate to the LLM above a
  chosen threshold; the frontier plot shows the cost/quality trade-off.
* **"Does it generalise?"** Tested on companies never seen in training; trained on one sector and tested
  on another it keeps 89–93% decision accuracy; in Ask JEV it works on five unrelated domains unchanged.
* **"Weakness?"** BRANCH (splitting ambiguous questions) has the lowest recall (0.66); our next feature
  (an entailment-based contradiction signal) targets it.
