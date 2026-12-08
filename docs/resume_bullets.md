# Turning this project into resume lines (only after you have the numbers)

Rule: a bullet goes on the resume only when it is true and you can defend it in an interview. Run `make eval`, then fill the gaps.

## Template (action + what + tools + measured result)

- Built a Smart Meter Data Copilot (LLM tool-calling via OpenRouter, FastAPI, DuckDB) that answers utility operations questions in plain English;
  **[MEASURE]%** accuracy on a **[N]**-question gold-SQL eval set, p95 latency **[MEASURE]** s.
- Enforced consumer-data privacy (DPDPA 2023) with a SQL guard, PII-free views and an audit log; **[N]/[N]** guardrail tests and evals
  passed, including prompt-injection and write-request attempts.
- Generated a synthetic 1.3M-row AMI dataset with planted theft, comm-blackout and transformer-overload scenarios to measure detection
  accuracy without using confidential utility data.

## Project entry for the resume (fits the one-page format)

```
Smart Meter Data Copilot            Python, FastAPI, DuckDB, OpenRouter API, pytest        2026
GitHub: <your repo URL>    Demo: <your demo URL>
- (bullet 1)
- (bullet 2)
```

## Where it goes in the CDO / CXO story
Summary line: "...built and evaluated an LLM copilot for AMI data with privacy-by-design controls" (only once true).
Pair it with your real, existing numbers (10M+ smart meters, 99% meter communication). The project proves you can lead AI delivery, not that you replaced engineers.

## Do not claim
- Production use, pilots or customers (there are none).
- Results on real utility data (it is synthetic).
- RAG, LangChain or LangGraph as features *of this project*: the copilot uses tool-calling, evals and guardrails only. Your RAG / LangChain / LangGraph experience is real elsewhere on the resume, so do not attribute it here unless you add and measure it in this repo.
- Anything from your employer's systems or data.
