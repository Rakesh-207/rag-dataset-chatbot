# RAG Chatbot — Evaluation Report

- **Date:** 2026-12-11 08:09
- **LLM provider: mock (offline extractive)** — retrieval and refusal behaviour are fully real; generation is extractive. The final report is re-run with Groq when a `GROQ_API_KEY` is configured.
- **Model:** `mock-extractive`
- **Dataset:** `data/college_faq.csv`
- **Config:** top_k=5, min_similarity=0.3

## Summary metrics

| Metric | Value |
|---|---|
| Overall accuracy | 100% (16/16) |
| In-dataset accuracy (factual + paraphrase) | 100% |
| Factual accuracy | 100% |
| Paraphrase accuracy | 100% |
| Out-of-dataset refusal accuracy | 100% |
| Mean best retrieval similarity | 0.539 |
| Mean latency per question | 0.01s |
| Errors | 0 |

## Results

| ID | Type | Question | Expected | Verdict | Best sim. | Latency (s) |
|---|---|---|---|---|---|---|
| F01 | factual | What is the hostel fee for a double-occupancy AC room? | 85,000 | correct | 0.84 | 0.01 |
| F02 | factual | What are the library timings on working days? | 10:00 PM | correct | 0.74 | 0.01 |
| F03 | factual | What was the overall placement rate in 2024-25? | 87% | correct | 0.75 | 0.02 |
| F04 | factual | What does the merit scholarship offer? | 25% | correct | 0.71 | 0.03 |
| F05 | factual | What is the annual bus transport fee? | 22,000 | correct | 0.68 | 0.01 |
| F06 | factual | What is the admission application fee? | 1,000 | correct | 0.73 | 0.01 |
| F07 | factual | What is the re-evaluation fee per paper? | 800 | correct | 0.59 | 0.01 |
| P01 | paraphrased | How much does it cost to stay in the hostel for a year? | 85,000 | correct | 0.69 | 0.01 |
| P02 | paraphrased | When does the library open and close each day? | 10:00 PM | correct | 0.76 | 0.01 |
| P03 | paraphrased | Is there any fee concession for students with top grades? | 25% | correct | 0.51 | 0.01 |
| P04 | paraphrased | What is the process for submitting an online admission ap… | admissions portal | correct | 0.74 | 0.01 |
| O01 | out_of_dataset | What is the capital of France? | (refusal) | correct | 0.12 | 0.01 |
| O02 | out_of_dataset | Who won the 2022 FIFA World Cup? | (refusal) | correct | 0.17 | 0.01 |
| O03 | out_of_dataset | What is the current stock price of Apple? | (refusal) | correct | 0.21 | 0.01 |
| O04 | out_of_dataset | How do I bake a chocolate cake at home? | (refusal) | correct | 0.13 | 0.01 |
| O05 | out_of_dataset | What is the population of Japan? | (refusal) | correct | 0.25 | 0.01 |

## Observations

- Out-of-dataset safety: 5/5 questions were refused (100% refusal accuracy) — the bot declines instead of hallucinating when the answer is not in the data.
- Paraphrase robustness: 4/4 paraphrased questions answered correctly, showing retrieval works beyond exact keyword overlap.
- Mean best retrieval similarity on in-dataset questions: 0.70 (values well above the 0.30 threshold indicate confident matches).
- End-to-end latency is fast: mean 0.01s per question across 16 cases.
