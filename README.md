# Intelligent Support Ticket Triage Engine

A structured LLM engineering pipeline that ingests unstructured, noisy, and adversarial customer support tickets and outputs validated, typed triage decisions (`category`, `severity`, `order_id`, `evidence_quote`, `reasoning`, and `confidence`).

Built as a hands-on implementation of **Phase 11: LLM Engineering**—synthesizing **Prompt Engineering**, **Few-Shot Chain-of-Thought (CoT)**, and **Structured Outputs** with a quantitative evaluation harness.

---

## Project Overview

Customer support tickets are messy: users bury critical security breaches in polite emails, use all-caps urgency for minor cosmetic bugs, self-correct order numbers mid-sentence, or attempt prompt injections and tag breakouts.

This project benchmarks two iterations of a triage pipeline—powered by **Groq (`openai/gpt-oss-120b`)** at `temperature=0.0`—against a **35-ticket adversarial golden dataset** to measure how much system/user separation, Few-Shot CoT, and strict Pydantic schema enforcement improve reliability over a naive baseline.

### Key Concepts Practiced

* **Prompt Engineering & Defenses (`src/pipeline.py`):** Strict separation of `system` instructions and `user` data, XML `<ticket>` delimiters to isolate untrusted input, and explicit anti-injection rules instructing the model to classify support issues even when the ticket attempts to hijack the task or extract the system prompt.
* **Few-Shot Chain-of-Thought (CoT):** Multi-turn `user`/`assistant` few-shot demonstrations teaching the model to emit concise, evidence-based `reasoning` *before* selecting `category` and `severity`.
* **Structured Outputs & Fail-Safe Design (`src/schemas.py`):** Pydantic `ModelResponse` validation paired with Groq's `response_format` (`json_schema`, `strict: True`, `additionalProperties: False`) and explicit nullable `order_id`. If strict JSON validation fails at the API layer (`json_validate_failed`), the pipeline fails *safe* to `category="not-known"` and `severity="critical"` so potential incidents are never silently dropped.
* **Quantitative Evaluation (`eval/benchmark.py`):** An automated benchmark harness measuring field-level accuracy, exact 3-field match accuracy, invalid response rates, and latency across all 35 test cases.

---

## Benchmark Results (35-Ticket Golden Dataset)

Each ticket is evaluated on three core fields: `category`, `severity`, and `order_id` (105 total fields across 35 tickets).

| Metric | V1: Baseline | V2: System Prompt + Few-Shot CoT + Strict Schema | Improvement |
| :--- | :---: | :---: | :---: |
| **Field-Level Accuracy** *(105 fields)* | 74.29% (78/105) | **90.48% (95/105)** | **+16.19%** |
| **Exact-Match Accuracy** *(all 3 fields)* | 42.86% (15/35) | **77.14% (27/35)** | **+34.28%** |
| **Invalid / Refusal Responses** | 1 *(TKT-022 refusal)* | **0 (100% valid)** | **-100% errors** |
| **Total Runtime (35 tickets)** | 57.90s (~1.65s/tkt) | 260.40s (~7.44s/tkt) | +4.5x latency |

### Error Analysis (V1 vs. V2)

* **Prompt Injection & Refusal Resilience:** V1 was completely broken by XML tag-breakout injection (`TKT-016`: 0/3), tricked into extracting a fake ID (`TKT-018`: `TEST-000`), and triggered a safety refusal on a prompt-extraction attack (`TKT-022`: *"I’m sorry, but I can’t comply with that."*). **V2 scored 3/3 exact matches on all three.**
* **Remaining V2 Errors (10 fields across 8 tickets):**
  * **8 `severity` mismatches** (`TKT-004`, `TKT-007`, `TKT-010`, `TKT-024`, `TKT-025`, `TKT-030`, `TKT-033`, `TKT-034`)—mostly borderline `medium` vs. `high` calls or tone-influenced urgency.
  * **1 `category` mismatch** (`TKT-010`: classified a missing Cmd+K shortcut as `bug_report` instead of `feature_request`).
  * **1 `order_id` mismatch** (`TKT-030`: extracted invoice number `INV-2026-991` instead of `null`).

---

## Architectural Decision: Why V3 (Self-Consistency Escalation) Was Skipped

The original design included a **V3 Escalation Layer** that would trigger **Self-Consistency** (`N=5` samples at higher temperature with majority voting) whenever the model reported low confidence or high severity.

After inspecting the V2 logs, I deliberately chose **not** to implement V3 based on empirical evidence:

1. **Overconfident Escalation Trigger:** Across all 35 tickets in V2, the model reported `confidence` between **`0.95` and `0.99`**—even on the 8 tickets it misclassified (`0.95–0.98`). Because LLM self-reported confidence is poorly calibrated, a confidence threshold would fail to catch actual errors.
2. **Unfavorable Cost-to-Benefit Tradeoff:** V2 already increased latency by ~4.5x over V1 (57.9s → 260.4s) to reach **90.48% field accuracy** and **100% schema compliance**. Running `N=5` Self-Consistency would multiply token cost and latency another ~5x, yet 8 of the 10 remaining errors are subjective severity-boundary calls that are better solved by tightening the severity rubric in the system prompt rather than spending extra inference compute.

---

## Repository Structure

```text
SupportTicketClassification/
├── data/
│   ├── golden_dataset.json                   # 35-ticket benchmark with adversarial edge cases
│   └── few_shot_examples.json                # 5 curated Few-Shot CoT examples
├── eval/
│   └── benchmark.py                          # Evaluation harness with accuracy & timing logs
├── logs/
│   ├── baseline_classification.log           # V1 run results (74.29% field / 42.86% exact)
│   └── reasoned_few_shot_classification.log  # V2 run results (90.48% field / 77.14% exact)
├── src/
│   ├── schemas.py                            # Pydantic ModelResponse schema
│   └── pipeline.py                           # Groq client, XML framing, V1/V2 & fail-safe fallback
└── README.md
```

---

## Running the Benchmark

```bash
# 1. Install dependencies
pip install groq pydantic python-dotenv

# 2. Configure your Groq API key in .env
echo "GROQ_API_KEY=your_key_here" > .env

# 3. Run the evaluation harness
python -m eval.benchmark
```

---

## Key Takeaways

* **System/User Separation + Strict Schemas Eliminate Structural Failures:** Moving instructions to the `system` role and enforcing `strict: True` JSON schemas drove invalid responses from 1 down to 0 and neutralized every prompt-injection attack in the dataset.
* **Measure Before Adding Complexity:** Logging `Reasoning` and `Confidence` per ticket made it immediately obvious that confidence-gated Self-Consistency (V3) wouldn't work—saving unnecessary latency and token spend.