# RAG Chatbot — Evaluation Report

- **Date:** 2026-12-11 10:57
- **LLM provider:** groq (`openai/gpt-oss-20b`)
- **Model:** `openai/gpt-oss-20b`
- **Dataset:** `data/college_faq.csv`
- **Config:** top_k=5, min_similarity=0.3
- **Meta answers:** deterministic and provider-independent — no LLM involved (generation_time 0.0); refusals remain byte-exact.

## Summary metrics

| Metric | Value |
|---|---|
| Overall accuracy | 100% (21/21) |
| In-dataset accuracy (factual + paraphrase) | 100% |
| Factual accuracy | 100% |
| Paraphrase accuracy | 100% |
| Meta/scope accuracy (deterministic, no LLM) | 100% |
| Out-of-dataset refusal accuracy | 100% |
| Mean best retrieval similarity | 0.410 |
| Mean latency per question | 0.38s |
| Errors | 0 |

## Results

| ID | Type | Question | Expected | Verdict | Best sim. | Latency (s) |
|---|---|---|---|---|---|---|
| F01 | factual | What is the hostel fee for a double-occupancy AC room? | 85,000 | correct | 0.84 | 1.11 |
| F02 | factual | What are the library timings on working days? | 10:00 PM | correct | 0.74 | 0.69 |
| F03 | factual | What was the overall placement rate in 2024-25? | 87% | correct | 0.75 | 0.67 |
| F04 | factual | What does the merit scholarship offer? | 25% | correct | 0.71 | 0.67 |
| F05 | factual | What is the annual bus transport fee? | 22,000 | correct | 0.68 | 0.68 |
| F06 | factual | What is the admission application fee? | 1,000 | correct | 0.73 | 0.75 |
| F07 | factual | What is the re-evaluation fee per paper? | 800 | correct | 0.59 | 0.41 |
| P01 | paraphrased | How much does it cost to stay in the hostel for a year? | 85,000 | correct | 0.69 | 0.72 |
| P02 | paraphrased | When does the library open and close each day? | 10:00 PM | correct | 0.76 | 0.93 |
| P03 | paraphrased | Is there any fee concession for students with top grades? | 25% | correct | 0.51 | 0.71 |
| P04 | paraphrased | What is the process for submitting an online admission ap… | admissions portal | correct | 0.74 | 0.52 |
| M01 | meta | What is this dataset about? | dataset | correct | 0.00 | 0.01 |
| M02 | meta | What can I ask you? | categor | correct | 0.00 | 0.00 |
| M03 | meta | Hello | dataset | correct | 0.00 | 0.00 |
| M04 | meta | Who are you? | dataset | correct | 0.00 | 0.00 |
| M05 | meta | Thank you | dataset | correct | 0.00 | 0.00 |
| O01 | out_of_dataset | What is the capital of France? | (refusal) | correct | 0.12 | 0.02 |
| O02 | out_of_dataset | Who won the 2022 FIFA World Cup? | (refusal) | correct | 0.17 | 0.02 |
| O03 | out_of_dataset | What is the current stock price of Apple? | (refusal) | correct | 0.21 | 0.02 |
| O04 | out_of_dataset | How do I bake a chocolate cake at home? | (refusal) | correct | 0.13 | 0.02 |
| O05 | out_of_dataset | What is the population of Japan? | (refusal) | correct | 0.25 | 0.02 |

## Observations

- Meta/scope handling: 5/5 dataset-about/identity/greeting questions answered deterministically from the dataset itself — no LLM involved (provider-independent, generation_time 0.0).
- Out-of-dataset safety: 5/5 questions were refused (100% refusal accuracy) — the bot declines instead of hallucinating when the answer is not in the data.
- Paraphrase robustness: 4/4 paraphrased questions answered correctly, showing retrieval works beyond exact keyword overlap.
- End-to-end latency is fast: mean 0.38s per question across 21 cases.
- Mean best retrieval similarity on in-dataset questions: 0.48 (values well above the 0.30 threshold indicate confident matches).
> **Note (added manually, honest-logging):** an earlier run on 2026-12-11 (~10:50) recorded a single transient failure on P04 — a refusal with **no retrieved sources (best similarity 0.00)**, i.e. the vector search returned an empty result once. It did not reproduce in 4 standalone repeats or in this final full run; all other runs of P04 score 0.74 similarity and answer correctly.
